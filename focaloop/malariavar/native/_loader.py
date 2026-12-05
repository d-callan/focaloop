"""Auto-compile and load native C shared libraries with portable ISA defaults and verified per-user cache."""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading

from ..._native_cache import (
    _ensure_private_dir,
    _is_under_container_root,
    _is_under_sys_prefix,
    has_artifact_stamp,
    load_verified_cdll,
    prebuilt_search_dirs,
    resolve_user_cache_dir,
    use_portable_isa,
    verify_safe_artifact,
    write_artifact_stamp,
)

NATIVE_DIR = Path(__file__).resolve().parent
_BUILD_LOCK = threading.Lock()

_EXPECTED_SYMBOLS: dict[str, str] = {
    "libpla_sieve": "gl_extract_open_syncmers",
    "libdothash": "dothash_init",
    "libisland_pc": "ipc_build_index",
    "libust": "ust_extract_canon_kmers",
    "varloop_core": "vl_acc_consume_sam_fd",
}


def _detect_cc() -> str:
    env_cc = os.environ.get("CC")
    if env_cc:
        found_env = shutil.which(env_cc)
        if found_env:
            return found_env
        p = Path(env_cc)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        raise RuntimeError(f"Configured C compiler CC={env_cc!r} not found or not executable")
    for cand in ("gcc", "clang", "cc"):
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("No C compiler (gcc/clang/cc) found in PATH")


def _is_portable_isa() -> bool:
    """Default to portable baseline ISA unless FOCALOOP_PORTABLE_ISA is explicitly '0'."""
    return use_portable_isa()


def _isa_flags(portable: bool) -> list[str]:
    arch = platform.machine().lower()
    if portable:
        if arch in ("x86_64", "amd64"):
            return ["-msse4.2", "-mpopcnt"]
        return []
    if arch in ("x86_64", "amd64"):
        return ["-march=native", "-mpopcnt"]
    if arch in ("aarch64", "arm64"):
        if sys.platform == "darwin":
            return ["-mcpu=apple-m1"]
        return ["-march=native"]
    return []


def _omp_flags(cc: str) -> list[str]:
    if sys.platform == "darwin" and "clang" in os.path.basename(cc):
        for prefix in ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"):
            if os.path.isdir(prefix):
                return [
                    "-Xpreprocessor",
                    "-fopenmp",
                    f"-I{prefix}/include",
                    f"-L{prefix}/lib",
                    "-lomp",
                ]
        return []
    return ["-fopenmp"]


def _compute_build_hash(c_paths: list[Path], hdr_paths: list[Path], flags: list[str]) -> str:
    h = hashlib.sha256()
    h.update(b"focaloop-mv-native-v2\0")
    h.update(" ".join(flags).encode("utf-8") + b"\0")
    seen: set[Path] = set()
    for p in [*c_paths, *hdr_paths]:
        rp = p.resolve()
        if rp in seen or not rp.is_file():
            continue
        seen.add(rp)
        h.update(rp.name.encode("utf-8") + b"\0")
        h.update(rp.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def _ensure_private_user_cache_dir() -> Path:
    return resolve_user_cache_dir("")


def _prebuilt_search_dirs() -> list[Path]:
    return prebuilt_search_dirs()


def _has_expected_symbol(path: Path, lib_stem: str) -> bool:
    sym = _EXPECTED_SYMBOLS.get(lib_stem)
    try:
        lib = ctypes.CDLL(str(path))
        if sym and not hasattr(lib, sym):
            return False
        return True
    except OSError:
        return False


def ensure_shared_lib(
    lib_stem: str,
    sources: list[str],
    headers: list[str] | None = None,
    use_openmp: bool = True,
    extra_cflags: list[str] | None = None,
) -> Path:
    """Compile a shared library if missing from verified portable prebuilt cache or per-user `0700` cache."""
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    arch = platform.machine().lower()
    portable = _is_portable_isa()
    unhashed_fname = f"{lib_stem}_{sys.platform}_{arch}{ext}"

    c_paths = [NATIVE_DIR / s for s in sources]
    hdr_paths = [NATIVE_DIR / h for h in (headers or [])] + sorted(NATIVE_DIR.glob("*.h"))
    base_flags = ["-O3", "-fPIC", "-shared", "-Wall", "-Wno-unused-function", *_isa_flags(portable)]
    if extra_cflags:
        base_flags.extend(extra_cflags)
    if use_openmp:
        base_flags.append("OPENMP=1")
    digest = _compute_build_hash(c_paths, hdr_paths, base_flags)
    hashed_fname = f"{lib_stem}_{sys.platform}_{arch}_{digest}{ext}"

    src_mtimes = [p.stat().st_mtime for p in [*c_paths, *hdr_paths] if p.is_file()]
    min_mtime = max(src_mtimes) if src_mtimes else None

    explicit_build_dir = os.environ.get("FOCALOOP_BUILD_NATIVE_DIR", "").strip()
    if not explicit_build_dir and portable and not extra_cflags:
        for pre_dir in _prebuilt_search_dirs():
            for cand_name in (hashed_fname, unhashed_fname):
                cand = pre_dir / cand_name
                try:
                    if not (cand.exists() or cand.is_symlink()):
                        continue
                    verify_safe_artifact(
                        cand,
                        require_per_user_mode=False,
                        require_exec=False,
                        expected_sha256=digest,
                    )
                    if cand_name == unhashed_fname and not has_artifact_stamp(cand):
                        rparent = cand.resolve().parent
                        if min_mtime is not None and cand.stat().st_mtime < min_mtime and not _is_under_container_root(rparent):
                            try:
                                _detect_cc()
                                continue
                            except RuntimeError:
                                pass
                        if (
                            not _is_under_sys_prefix(rparent)
                            and not _is_under_container_root(rparent)
                            and os.access(rparent, os.W_OK)
                        ):
                            try:
                                _detect_cc()
                                continue
                            except RuntimeError:
                                pass
                    if not _has_expected_symbol(cand, lib_stem):
                        continue
                    return cand
                except (PermissionError, FileNotFoundError, OSError):
                    continue

    with _BUILD_LOCK:
        if explicit_build_dir:
            out_dir = _ensure_private_dir(Path(explicit_build_dir))
            lib_path = out_dir / (hashed_fname if extra_cflags else unhashed_fname)
        else:
            out_dir = _ensure_private_user_cache_dir()
            lib_path = out_dir / hashed_fname
            if lib_path.exists() or lib_path.is_symlink():
                return verify_safe_artifact(
                    lib_path,
                    require_per_user_mode=True,
                    require_exec=False,
                    expected_sha256=digest,
                )

        cc = _detect_cc()
        cmd_prefix = [
            cc,
            "-O3",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wno-unused-function",
            "-I",
            str(NATIVE_DIR),
            *_isa_flags(portable),
        ]
        if sys.platform == "darwin":
            cmd_prefix.extend([
                "-Wl,-headerpad_max_install_names",
                f"-Wl,-install_name,@rpath/{lib_path.name}",
            ])
        if extra_cflags:
            cmd_prefix.extend(extra_cflags)

        omp = _omp_flags(cc) if use_openmp else []
        attempts = [omp, []] if omp else [[]]
        tmp_out = out_dir / f".{lib_path.name}.{os.getpid()}.{threading.get_ident()}.{os.urandom(4).hex()}.tmp"
        last_err = ""
        try:
            for omp_try in attempts:
                omp_compile = [f for f in omp_try if not f.startswith(("-l", "-L"))]
                omp_link = [f for f in omp_try if f.startswith(("-l", "-L"))]
                cmd = [
                    *cmd_prefix,
                    *omp_compile,
                    *(str(p) for p in c_paths),
                    *omp_link,
                    "-lpthread",
                    "-lm",
                    "-o",
                    str(tmp_out),
                ]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode == 0 and tmp_out.is_file() and not tmp_out.is_symlink():
                    os.chmod(tmp_out, 0o700)
                    os.replace(tmp_out, lib_path)
                    write_artifact_stamp(lib_path, digest, per_user_only=True)
                    return verify_safe_artifact(
                        lib_path,
                        require_per_user_mode=True,
                        require_exec=False,
                        expected_sha256=digest,
                    )
                last_err = res.stderr
        finally:
            tmp_out.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to compile {lib_path.name} with {cc}: {last_err}")


def load_shared_lib(
    lib_stem: str,
    sources: list[str],
    headers: list[str] | None = None,
    use_openmp: bool = True,
    extra_cflags: list[str] | None = None,
) -> ctypes.CDLL:
    """Ensure shared library is verified and open via `load_verified_cdll`."""
    path = ensure_shared_lib(
        lib_stem, sources, headers=headers, use_openmp=use_openmp, extra_cflags=extra_cflags
    )
    return load_verified_cdll(path, require_per_user_mode=False)


load_cdll = load_shared_lib
