"""Content-hashed atomic native C99/OpenMP binary builder for `focaloop.assemblyloop`."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading

from .._native_cache import (
    _ensure_private_dir,
    compute_artifact_key,
    find_prebuilt_artifact,
    pick_c_compiler,
    portable_isa_flags,
    resolve_user_cache_dir,
    use_portable_isa,
    verify_safe_artifact,
    write_artifact_stamp,
)

CSRC_DIR = Path(__file__).resolve().parent / "csrc"
ASM_BINS = ("asm_hic_core", "asm_trim_core", "asm_decon_core", "asm_logan_yak_core")
_ASM_BUILD_LOCK = threading.Lock()


def _default_native_cache() -> Path:
    """Resolve verified `0700` per-user runtime cache directory."""
    return resolve_user_cache_dir("asm_native")


def _source_digest(src: Path, flags: list[str], name: str = "") -> str:
    return compute_artifact_key([src] if src.is_file() else (), flags=flags, extra=name or src.stem)


def ensure_asm_native_bins(
    *,
    force: bool = False,
    extra_cflags: list[str] | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Locate verified prebuilt binaries or atomically compile content-hashed `0700` C99 binaries."""
    is_darwin = sys.platform == "darwin"
    portable = use_portable_isa()
    isa = portable_isa_flags(is_darwin=is_darwin, portable=portable)
    cflags_env = shlex.split(os.environ.get("CFLAGS", ""))
    ldflags_env = shlex.split(os.environ.get("LDFLAGS", ""))
    cflags = ["-O3", "-std=c99", *isa, *cflags_env, *(extra_cflags or [])]

    explicit_build_dir = os.environ.get("FOCALOOP_BUILD_NATIVE_DIR", "").strip()
    out: dict[str, Path] = {}
    missing: list[tuple[str, Path, str]] = []

    for name in ASM_BINS:
        src = CSRC_DIR / f"{name}.c"
        use_omp = name == "asm_decon_core"
        libs = ["-lpthread", "-lm"] if name == "asm_hic_core" else ["-lm"]
        digest = compute_artifact_key(
            [src] if src.is_file() else (),
            flags=[*cflags, *(["openmp"] if use_omp else []), *ldflags_env, *libs],
            extra=name,
        )

        if cache_dir is None and not force and not extra_cflags and not explicit_build_dir:
            hashed_name = f"{name}_{digest}"
            lookup_names = [hashed_name, name] if portable else [hashed_name]
            min_mt = src.stat().st_mtime if src.is_file() else None
            pre = find_prebuilt_artifact(
                lookup_names,
                require_exec=True,
                extra_dirs=(Path(sys.prefix) / "bin",) if portable else (),
                expected_sha256=digest,
                min_mtime=min_mt,
                hashed_names=(hashed_name,),
            )
            if pre is not None:
                out[name] = pre
                continue

        missing.append((name, src, digest))

    if not missing:
        return out

    target_cache = (
        _ensure_private_dir(Path(cache_dir))
        if cache_dir is not None
        else resolve_user_cache_dir("asm_native")
    )

    with _ASM_BUILD_LOCK:
        cc_toks: list[str] | None = None
        for name, src, digest in missing:
            bin_fname = name if (explicit_build_dir and not extra_cflags and cache_dir is None) else f"{name}_{digest}"
            cand = target_cache / bin_fname
            if not force and (cand.exists() or cand.is_symlink()):
                out[name] = verify_safe_artifact(
                    cand,
                    require_per_user_mode=True,
                    require_exec=True,
                    expected_sha256=digest,
                )
                continue

            if not src.is_file():
                raise FileNotFoundError(f"Missing C source file for {name}: {src}")
            if cc_toks is None:
                cc_toks = pick_c_compiler()

            use_omp = name == "asm_decon_core"
            omp_attempts: list[list[str]] = [[]]
            if use_omp:
                omp_attempts = (
                    [["-Xpreprocessor", "-fopenmp", "-lomp"], ["-fopenmp"], []]
                    if is_darwin
                    else [["-fopenmp"], []]
                )
            libs = ["-lpthread", "-lm"] if name == "asm_hic_core" else ["-lm"]

            stamp_id = f"{os.getpid()}.{threading.get_ident()}.{os.urandom(4).hex()}"
            tmp_bin = target_cache / f".{bin_fname}.{stamp_id}.tmp"
            last_err = ""
            compiled_ok = False
            try:
                for omp in omp_attempts:
                    cmd = [
                        *cc_toks,
                        *cflags,
                        *(f for f in omp if not f.startswith("-l")),
                        str(src),
                        *ldflags_env,
                        *(f for f in omp if f.startswith("-l")),
                        *libs,
                        "-o",
                        str(tmp_bin),
                    ]
                    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                    if res.returncode == 0 and tmp_bin.is_file() and not tmp_bin.is_symlink():
                        compiled_ok = True
                        break
                    tmp_bin.unlink(missing_ok=True)
                    last_err = res.stderr.strip()
                if not compiled_ok:
                    raise RuntimeError(f"Failed compiling {name}:\n{last_err}")
                os.chmod(tmp_bin, 0o700)
                os.replace(tmp_bin, cand)
                write_artifact_stamp(cand, digest, per_user_only=True)
                out[name] = verify_safe_artifact(
                    cand,
                    require_per_user_mode=True,
                    require_exec=True,
                    expected_sha256=digest,
                )
            finally:
                tmp_bin.unlink(missing_ok=True)

    return out
