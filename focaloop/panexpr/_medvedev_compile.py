"""Cross-platform on-demand C99 shared-library compiler for Medvedev extensions.

Checks pre-compiled container/prefix cache (``FOCALOOP_NATIVE_CACHE``,
``sys.prefix/share/focaloop/native_cache``, ``/opt/focaloop/native_cache``) first
so read-only environments load immediately with zero runtime compiler calls,
falling back to an owner-verified ``0700`` user-scoped cache directory.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import threading

from .._native_cache import (
    _effective_tempdir,
    _ensure_build_dir,
    _ensure_private_dir,
    compute_artifact_key,
    load_verified_cdll,
    prebuilt_search_dirs,
    use_portable_isa,
    verify_safe_artifact,
    write_artifact_stamp,
)

_LOCK = threading.Lock()
_LOADED: dict[str, ctypes.CDLL] = {}

_EXPECTED_SYMBOLS: dict[str, str] = {
    "dothash": "dothash_init",
    "island_pc": "ipc_build_index",
    "ust": "ust_extract_canon_kmers",
    "sam_unordered": "sam_parse_fd",
}


def find_c_compiler() -> str | None:
    """Return a working C compiler executable path, or None."""
    env_cc = os.environ.get("CC")
    candidates = [env_cc] if env_cc else []
    candidates.extend(["clang", "gcc", "cc"])
    for cand in candidates:
        if cand:
            exe = shutil.which(cand)
            if exe:
                return exe
    return None


def _sanitize_isa_flags(flags: list[str] | None) -> list[str]:
    out = [f for f in (flags or []) if not f.startswith("-march=")]
    arch = platform.machine().lower()
    if use_portable_isa():
        if sys.platform != "darwin" and arch in ("x86_64", "amd64"):
            out.extend(["-msse4.2", "-mpopcnt"])
    elif flags:
        return list(flags)
    return out


def prebuilt_native_dirs() -> tuple[Path, ...]:
    """Return trusted prebuilt native cache directories in lookup priority order."""
    return tuple(prebuilt_search_dirs())


def verify_native_artifact(
    path: Path,
    *,
    require_current_uid: bool,
    expected_sha256: str | None = None,
) -> bool:
    """Verify a cached shared library or binary via `_native_cache.verify_safe_artifact`."""
    try:
        verify_safe_artifact(
            path,
            require_per_user_mode=require_current_uid,
            require_exec=False,
            expected_sha256=expected_sha256,
        )
        return True
    except (FileNotFoundError, PermissionError, OSError):
        return False


def ensure_user_native_cache_dir(
    explicit_build_dir: str | Path | None = None,
    explicit_cache_root: str | Path | None = None,
    subdir_stem: str = "focaloop_panexpr_native",
) -> tuple[Path, bool]:
    """Return ``(cache_dir, is_build_dir)`` enforcing ``0700`` and ``st_uid == getuid()`` on user caches."""
    if explicit_build_dir:
        bdir = _ensure_build_dir(Path(explicit_build_dir))
        return bdir, True

    if explicit_cache_root:
        root = Path(explicit_cache_root)
        try:
            rp = root.resolve()
        except OSError:
            rp = root
        from .._native_cache import _is_under_container_root
        if not _is_under_container_root(rp):
            cache_dir = root / f"{subdir_stem}_{os.getuid()}"
        else:
            base = Path(os.environ.get("XDG_CACHE_HOME") or _effective_tempdir())
            cache_dir = base / f"{subdir_stem}_{os.getuid()}"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or _effective_tempdir())
        cache_dir = base / f"{subdir_stem}_{os.getuid()}"

    verified = _ensure_private_dir(cache_dir)
    return verified, False


def compile_c_lib(name: str, c_path: str | Path, extra_flags: list[str] | None = None) -> ctypes.CDLL:
    """Compile (if not cached by SHA-256) and load a verified C99 shared library cleanly."""
    src = Path(c_path)
    src_bytes = src.read_bytes()
    src_digest = hashlib.sha256(src_bytes).hexdigest()[:16]
    flags = _sanitize_isa_flags(extra_flags)
    portable = use_portable_isa()
    rt_digest = (
        src_digest
        if (portable and not extra_flags)
        else compute_artifact_key([src], flags=["-O3", "-fPIC", "-shared", *flags, "-lm"], extra=name)
    )
    key = f"{name}:{rt_digest}"

    with _LOCK:
        cached = _LOADED.get(key)
        if cached is not None:
            return cached
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        prebuilt_name = f"lib{name}_{src_digest}{ext}"
        rt_name = f"lib{name}_{rt_digest}{ext}"
        expected_sym = _EXPECTED_SYMBOLS.get(name)

        explicit_build = os.environ.get("FOCALOOP_BUILD_NATIVE_DIR", "").strip()
        if not explicit_build and portable and not extra_flags:
            for pre_dir in prebuilt_native_dirs():
                cand = pre_dir / prebuilt_name
                try:
                    if not (cand.exists() or cand.is_symlink()):
                        continue
                    lib = load_verified_cdll(cand, require_per_user_mode=False, expected_sha256=src_digest)
                    if expected_sym and not hasattr(lib, expected_sym):
                        continue
                    _LOADED[key] = lib
                    return lib
                except (FileNotFoundError, PermissionError, OSError):
                    continue

        cache_dir, is_build_dir = ensure_user_native_cache_dir(
            explicit_build_dir=explicit_build or None,
            explicit_cache_root=os.environ.get("PANEXPR_CACHE_DIR") or os.environ.get("PANEXPR_C_CACHE"),
            subdir_stem="panexpr_medvedev",
        )
        out_path = cache_dir / (prebuilt_name if (is_build_dir and not extra_flags) else rt_name)
        exp_stamp = src_digest if out_path.name == prebuilt_name else rt_digest

        if (out_path.exists() or out_path.is_symlink()) and not verify_native_artifact(
            out_path, require_current_uid=not is_build_dir, expected_sha256=exp_stamp
        ):
            lst = os.lstat(out_path)
            if not stat.S_ISLNK(lst.st_mode) and stat.S_ISREG(lst.st_mode) and lst.st_uid in (os.getuid(), os.geteuid()):
                out_path.unlink(missing_ok=True)
            else:
                raise PermissionError(f"Refusing untrusted cached shared library {out_path}")

        if not out_path.exists():
            cc = find_c_compiler()
            if not cc:
                raise RuntimeError(f"No C compiler found to build {src.name}")
            tmp_path = cache_dir / f".{out_path.name}_{os.getpid()}_{threading.get_ident()}_{os.urandom(4).hex()}"
            darwin_flags = (
                ["-Wl,-headerpad_max_install_names", f"-Wl,-install_name,@rpath/{out_path.name}"]
                if sys.platform == "darwin"
                else []
            )
            cmd = [cc, "-O3", "-fPIC", "-shared", *darwin_flags, *flags, str(src), "-lm", "-o", str(tmp_path)]
            try:
                res = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=60)
                if res.returncode != 0:
                    raise RuntimeError(f"Failed compiling {src.name}: {res.stderr.strip()}")
                os.chmod(tmp_path, 0o755 if is_build_dir else 0o700)
                os.replace(tmp_path, out_path)
                write_artifact_stamp(out_path, exp_stamp, per_user_only=not is_build_dir)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

        lib = load_verified_cdll(out_path, require_per_user_mode=not is_build_dir, expected_sha256=exp_stamp)
        _LOADED[key] = lib
        return lib
