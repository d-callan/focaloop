"""Locate or compile portable C99/OpenMP ChromatinLoop binaries (`chrom_core` and `asm_hic_core`)."""

from __future__ import annotations

import errno
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import tempfile

from .._native_cache import (
    _ensure_private_dir,
    _is_under_container_root,
    _is_under_sys_prefix,
    compute_artifact_key,
    has_artifact_stamp,
    pick_c_compiler,
    portable_isa_flags,
    prebuilt_search_dirs,
    use_portable_isa,
    verify_safe_artifact,
    write_artifact_stamp,
)

CSRC_DIR = Path(__file__).resolve().parent / "csrc"

_ELF_OR_MACHO_MAGICS = (
    b"\x7fELF",
    b"\xcf\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
)


def _candidate_prebuilt_dirs() -> list[Path]:
    return prebuilt_search_dirs(extra_dirs=(Path(sys.prefix) / "bin",))


def _is_native_object_file(bin_path: Path) -> bool:
    """Verify ``bin_path`` begins with an ELF or Mach-O header (rejecting shell scripts)."""
    try:
        with open(bin_path, "rb") as fh:
            hdr = fh.read(4)
        return hdr in _ELF_OR_MACHO_MAGICS
    except OSError:
        return False


def _can_execute_binary(bin_path: Path) -> bool:
    """Verify binary is regular, native ELF/Mach-O, executable, and passes `--help` signature check."""
    try:
        st = os.lstat(bin_path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        try:
            rst = os.stat(bin_path)
        except OSError:
            return False
        if not stat.S_ISREG(rst.st_mode):
            return False
    elif not stat.S_ISREG(st.st_mode):
        return False
    if not os.access(bin_path, os.X_OK):
        return False
    if not _is_native_object_file(bin_path):
        return False
    expected_stem = ""
    if bin_path.name.startswith("chrom_core"):
        expected_stem = "chrom_core"
    elif bin_path.name.startswith("asm_hic_core"):
        expected_stem = "asm_hic_core"
    try:
        res = subprocess.run([str(bin_path), "--help"], capture_output=True, text=True, timeout=5)
        if res.returncode != 0:
            return False
        if expected_stem:
            combined = f"{res.stdout}\n{res.stderr}"
            if f"Usage: {expected_stem}" not in combined:
                return False
        return True
    except PermissionError:
        return False
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EPERM, errno.ENOEXEC):
            return False
        return False
    except subprocess.SubprocessError:
        return False


def _ensure_secure_user_dir(cache_dir: Path) -> Path:
    """Create or validate a private `0o700` per-user directory, rejecting symlinks, `0777`, or foreign UIDs."""
    return _ensure_private_dir(cache_dir)


def _validate_cached_user_binary(bin_path: Path, *, expected_sha256: str | None = None) -> bool:
    """Verify a user-cached binary via `verify_safe_artifact` (`0700`, current UID, no symlinks) and execution probe."""
    try:
        verify_safe_artifact(
            bin_path,
            require_per_user_mode=True,
            require_exec=True,
            expected_sha256=expected_sha256,
        )
    except FileNotFoundError:
        return False
    return _can_execute_binary(bin_path)


def _compile_c_binary(src: Path, out_bin: Path, *, use_openmp: bool, digest: str = "") -> Path:
    cc_cmd = pick_c_compiler()
    is_darwin = sys.platform == "darwin"
    portable = use_portable_isa()
    isa_flags = portable_isa_flags(is_darwin=is_darwin, portable=portable)
    cflags_env = shlex.split(os.environ.get("CFLAGS", ""))
    ldflags_env = shlex.split(os.environ.get("LDFLAGS", ""))

    omp_attempts: list[list[str]] = [[]]
    if use_openmp:
        omp_attempts = [["-Xpreprocessor", "-fopenmp", "-lomp"], ["-fopenmp"], []] if is_darwin else [["-fopenmp"], []]

    _ensure_secure_user_dir(out_bin.parent)
    tmp_out = out_bin.with_name(f".{out_bin.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp")
    try:
        tst = os.lstat(tmp_out)
        if stat.S_ISLNK(tst.st_mode) or tst.st_uid != os.getuid():
            raise PermissionError(f"Insecure temporary build target: {tmp_out}")
        tmp_out.unlink()
    except FileNotFoundError:
        pass

    last_err = ""
    for omp in omp_attempts:
        cmd = [
            *cc_cmd,
            *cflags_env,
            "-std=c99",
            "-O3",
            *isa_flags,
            *(f for f in omp if not f.startswith("-l")),
            str(src),
            *ldflags_env,
            *(f for f in omp if f.startswith("-l")),
            "-lpthread",
            "-lm",
            "-o",
            str(tmp_out),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            try:
                tst = os.lstat(tmp_out)
            except FileNotFoundError:
                tst = None
            if tst is not None and not stat.S_ISLNK(tst.st_mode) and stat.S_ISREG(tst.st_mode) and tst.st_uid == os.getuid():
                os.chmod(tmp_out, 0o700)
                os.replace(tmp_out, out_bin)
                if digest:
                    write_artifact_stamp(out_bin, digest, per_user_only=True)
                return out_bin
        tmp_out.unlink(missing_ok=True)
        last_err = res.stderr.strip()
    raise RuntimeError(f"Failed compiling {src.name}:\n{last_err}")


def _candidate_user_cache_dirs() -> list[Path]:
    """Ordered per-user `0o700` cache directories with automatic `noexec` fallback (never `cwd` or `site-packages`)."""
    uid = os.getuid()
    tag = f"focaloop_chrom_native_{uid}"
    cands: list[Path] = []
    explicit_build = os.environ.get("FOCALOOP_BUILD_NATIVE_DIR", "").strip()
    if explicit_build:
        cands.append(Path(explicit_build))
    cands.append(Path(tempfile.gettempdir()) / tag)
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        cands.append(Path(xdg) / tag)
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK | os.X_OK):
        cands.append(shm / tag)
    try:
        home_d = Path.home()
        if home_d.is_dir() and os.access(home_d, os.W_OK | os.X_OK):
            cands.append(home_d / ".cache" / tag)
    except RuntimeError:
        pass

    dedup: list[Path] = []
    seen: set[str] = set()
    for p in cands:
        key = str(p)
        if key not in seen:
            seen.add(key)
            dedup.append(p)
    return dedup


def ensure_chrom_bin(name: str, *, use_openmp: bool = True) -> Path:
    """Resolve verified prebuilt ``chrom_core`` or ``asm_hic_core``, compiling into a `0o700` dir with `noexec` fallback."""
    src = CSRC_DIR / f"{name}.c"
    is_darwin = sys.platform == "darwin"
    portable = use_portable_isa()
    isa_flags = portable_isa_flags(is_darwin=is_darwin, portable=portable)
    cflags_env = shlex.split(os.environ.get("CFLAGS", ""))
    ldflags_env = shlex.split(os.environ.get("LDFLAGS", ""))
    digest = compute_artifact_key(
        [src] if src.is_file() else (),
        flags=["-O3", "-std=c99", *isa_flags, *cflags_env, *(["openmp"] if use_openmp else []), *ldflags_env, "-lpthread", "-lm"],
        extra=name,
    )
    src_mtime = src.stat().st_mtime if src.is_file() else None

    env_override = os.environ.get(f"{name.upper()}_BIN", "").strip()
    if env_override:
        env_p = Path(env_override)
        try:
            verify_safe_artifact(env_p, require_per_user_mode=False, require_exec=True)
            if _can_execute_binary(env_p):
                return env_p
        except (PermissionError, FileNotFoundError, OSError):
            pass

    explicit_build = os.environ.get("FOCALOOP_BUILD_NATIVE_DIR", "").strip()
    if not explicit_build:
        hashed_name = f"{name}_{digest}"
        cand_names = (hashed_name, name) if portable else (hashed_name,)
        for d in _candidate_prebuilt_dirs():
            for cname in cand_names:
                cand = d / cname
                try:
                    if not (cand.exists() or cand.is_symlink()):
                        continue
                    verify_safe_artifact(
                        cand,
                        require_per_user_mode=False,
                        require_exec=True,
                        expected_sha256=digest,
                    )
                    if cname == name and src_mtime is not None and not has_artifact_stamp(cand):
                        if cand.stat().st_mtime < src_mtime:
                            try:
                                pick_c_compiler()
                                continue
                            except RuntimeError:
                                pass
                        rparent = cand.resolve().parent
                        if (
                            not _is_under_sys_prefix(rparent)
                            and not _is_under_container_root(rparent)
                            and os.access(rparent, os.W_OK)
                            and cand.stat().st_mtime < src_mtime
                        ):
                            continue
                    if _can_execute_binary(cand):
                        return cand
                except (PermissionError, FileNotFoundError, OSError):
                    continue

    # Never fall back to arbitrary $PATH lookups (`shutil.which`) to prevent binary shadowing.
    last_exc: Exception | None = None
    for idx, cache_root in enumerate(_candidate_user_cache_dirs()):
        try:
            _ensure_secure_user_dir(cache_root)
        except PermissionError:
            if idx == 0 and (cache_root.exists() or os.path.islink(cache_root)):
                try:
                    st0 = os.lstat(cache_root)
                    if (
                        stat.S_ISLNK(st0.st_mode)
                        or st0.st_uid != os.getuid()
                        or not stat.S_ISDIR(st0.st_mode)
                        or (st0.st_mode & 0o002) != 0
                    ):
                        raise
                except FileNotFoundError:
                    pass
            last_exc = sys.exc_info()[1]  # type: ignore[assignment]
            continue
        except OSError as exc:
            last_exc = exc
            continue

        out_bin = cache_root / (name if explicit_build else f"{name}_{digest}")
        if os.path.lexists(out_bin):
            if _validate_cached_user_binary(out_bin, expected_sha256=digest):
                return out_bin
            last_exc = PermissionError(f"Compiled binary in {cache_root} is not executable (possible noexec mount)")
            continue

        try:
            compiled = _compile_c_binary(src, out_bin, use_openmp=use_openmp, digest=digest)
        except OSError as exc:
            last_exc = exc
            continue

        if _validate_cached_user_binary(compiled, expected_sha256=digest):
            return compiled
        compiled.unlink(missing_ok=True)
        last_exc = PermissionError(f"Compiled binary in {cache_root} failed execution probe (possible noexec mount)")

    raise RuntimeError(f"Unable to locate or execute {name} across candidate cache directories: {last_exc}")


def ensure_chromatinloop_bins() -> tuple[Path, Path]:
    return ensure_chrom_bin("chrom_core", use_openmp=True), ensure_chrom_bin("asm_hic_core", use_openmp=False)
