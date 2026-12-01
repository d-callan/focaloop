"""Content-hashed atomic native C99/OpenMP binary builder for `focaloop.assemblyloop`."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid


CSRC_DIR = Path(__file__).resolve().parent / "csrc"
ASM_BINS = ("asm_hic_core", "asm_trim_core", "asm_decon_core", "asm_logan_yak_core")


def _default_native_cache() -> Path:
    for env_key in ("FOCALOOP_BUILD_NATIVE_DIR", "FOCALOOP_NATIVE_CACHE", "FOCALOOP_BIN_CACHE", "FOCALOOP_NATIVE_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return Path(raw)
    prefix_cache = Path(sys.prefix) / "share" / "focaloop" / "native_cache"
    if prefix_cache.is_dir():
        return prefix_cache
    base_tmp = os.environ.get("TMPDIR") or tempfile.gettempdir()
    return Path(base_tmp) / f"focaloop_asm_native_{os.getuid()}"


def _source_digest(src: Path, flags: list[str]) -> str:
    h = hashlib.sha256()
    h.update(src.read_bytes())
    h.update(b"\0")
    h.update(" ".join(flags).encode("utf-8"))
    return h.hexdigest()[:16]


def ensure_asm_native_bins(
    *,
    force: bool = False,
    extra_cflags: list[str] | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Locate prebuilt BioContainer binaries or atomically compile content-hashed C99 binaries."""
    cache = Path(cache_dir) if cache_dir is not None else _default_native_cache()
    prefix_cache = Path(sys.prefix) / "share" / "focaloop" / "native_cache"
    is_prefix_cache = cache.resolve() == prefix_cache.resolve() if cache.exists() and prefix_cache.exists() else False
    cache_writable = False
    if cache.is_dir():
        cache_writable = os.access(cache, os.W_OK)
    elif not is_prefix_cache:
        try:
            cache.mkdir(parents=True, exist_ok=True)
            cache_writable = os.access(cache, os.W_OK)
        except OSError:
            cache_writable = False
    out: dict[str, Path] = {}

    raw_cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    cc_toks = shlex.split(raw_cc) if raw_cc else []
    cc_usable = bool(cc_toks and (shutil.which(cc_toks[0]) or Path(cc_toks[0]).is_file()))

    arch = platform.machine().lower()
    is_darwin = sys.platform == "darwin"
    portable = os.environ.get("FOCALOOP_PORTABLE_ISA", "1") != "0"
    isa = ["-msse4.2", "-mpopcnt"] if (portable and arch in ("x86_64", "amd64")) else []
    cflags = ["-O3", "-std=c99", *isa, *(extra_cflags or [])]

    for name in ASM_BINS:
        cand = cache / name
        src = CSRC_DIR / f"{name}.c"

        # BioContainer / Apptainer SIF / conda-prefix prebuilt mode
        if (
            not force
            and not extra_cflags
            and cand.is_file()
            and os.access(cand, os.X_OK)
            and (
                not cache_writable
                or (
                    is_prefix_cache
                    and (not cc_usable or not src.is_file() or cand.stat().st_mtime >= src.stat().st_mtime)
                )
            )
        ):
            out[name] = cand
            continue

        if not cc_usable and not force:
            if cand.is_file() and os.access(cand, os.X_OK):
                out[name] = cand
                continue
            in_path = shutil.which(name)
            if in_path:
                out[name] = Path(in_path)
                continue
            raise RuntimeError(f"Cannot locate or compile {name}: no usable C compiler found")

        target_cache = cache
        if not cache_writable:
            base_tmp = os.environ.get("TMPDIR") or tempfile.gettempdir()
            target_cache = Path(base_tmp) / f"focaloop_asm_native_{os.getuid()}"
            target_cache.mkdir(parents=True, exist_ok=True)
            cand = target_cache / name
        else:
            target_cache.mkdir(parents=True, exist_ok=True)

        digest = _source_digest(src, cflags) if src.is_file() else ""
        stamp = target_cache / f".{name}.sha256"
        up_to_date = (
            not force
            and cand.is_file()
            and os.access(cand, os.X_OK)
            and stamp.is_file()
            and stamp.read_text(encoding="ascii").strip() == digest
        )
        if up_to_date:
            out[name] = cand
            continue

        if not cc_usable:
            raise RuntimeError(f"Cannot compile {name}: no C compiler (gcc/clang/cc) found")

        use_omp = name == "asm_decon_core"
        omp_attempts: list[list[str]] = [[]]
        if use_omp:
            omp_attempts = [["-Xpreprocessor", "-fopenmp", "-lomp"], ["-fopenmp"], []] if is_darwin else [["-fopenmp"], []]
        libs = ["-lpthread", "-lm"] if name == "asm_hic_core" else ["-lm"]

        tmp_bin = target_cache / f".{name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        tmp_stamp = target_cache / f".{name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.sha256.tmp"
        last_err = ""
        compiled_ok = False
        for omp in omp_attempts:
            cmd = [
                *cc_toks,
                *cflags,
                *(f for f in omp if not f.startswith("-l")),
                str(src),
                *(f for f in omp if f.startswith("-l")),
                *libs,
                "-o",
                str(tmp_bin),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0 and tmp_bin.is_file():
                compiled_ok = True
                break
            tmp_bin.unlink(missing_ok=True)
            last_err = res.stderr
        if not compiled_ok:
            raise RuntimeError(f"Failed compiling {name}:\n{last_err}")
        os.chmod(tmp_bin, 0o755)
        tmp_stamp.write_text(f"{digest}\n", encoding="ascii")
        os.replace(tmp_bin, cand)
        os.replace(tmp_stamp, stamp)
        out[name] = cand
    return out
