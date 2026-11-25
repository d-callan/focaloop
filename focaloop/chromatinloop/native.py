"""Locate or compile portable C99/OpenMP ChromatinLoop binaries (`chrom_core` and `asm_hic_core`)."""

from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path
import platform
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile

CSRC_DIR = Path(__file__).resolve().parent / "csrc"


def _candidate_prebuilt_dirs() -> list[Path]:
    dirs: list[Path] = []
    for env_key in ("FOCALOOP_NATIVE_CACHE", "FOCALOOP_NATIVE_DIR", "FOCALOOP_BIN_CACHE", "FOCALOOP_BUILD_NATIVE_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            dirs.append(Path(raw))
    sp = Path(sys.prefix)
    dirs.append(sp / "share" / "focaloop" / "native_cache")
    dirs.append(sp / "bin")
    return dirs


def _can_execute_binary(bin_path: Path) -> bool:
    """Verify binary is regular, executable, and not on a `noexec`-mounted filesystem."""
    try:
        st = os.lstat(bin_path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        # Allow symlinks only in trusted prebuilt dirs when target is a regular executable file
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
    try:
        res = subprocess.run([str(bin_path), "--help"], capture_output=True, timeout=5)
        return res.returncode == 0
    except PermissionError:
        return False
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EPERM, errno.ENOEXEC):
            return False
        return False
    except subprocess.SubprocessError:
        return False


def _ensure_secure_user_dir(cache_dir: Path) -> Path:
    """Create or validate a private `0o700` per-user directory, rejecting symlinks or foreign UIDs."""
    uid = os.getuid()
    parent = cache_dir.parent
    if not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)
    try:
        st = os.lstat(cache_dir)
    except FileNotFoundError:
        os.mkdir(cache_dir, 0o700)
        st = os.lstat(cache_dir)

    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"Refusing symlinked native cache directory: {cache_dir}")
    if not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"Native cache path is not a directory: {cache_dir}")
    if st.st_uid != uid:
        raise PermissionError(f"Native cache directory {cache_dir} owned by uid {st.st_uid}, expected {uid}")
    if (st.st_mode & 0o777) != 0o700:
        os.chmod(cache_dir, 0o700)
        st = os.lstat(cache_dir)
        if (st.st_mode & 0o077) != 0:
            raise PermissionError(f"Native cache directory {cache_dir} has insecure permissions {oct(st.st_mode & 0o777)}")
    return cache_dir


def _validate_cached_user_binary(bin_path: Path) -> bool:
    """Verify a user-cached binary is a non-symlink regular file owned by current UID without group/world write."""
    uid = os.getuid()
    try:
        st = os.lstat(bin_path)
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise PermissionError(f"Refusing non-regular or symlinked cached binary: {bin_path}")
    if st.st_uid != uid:
        raise PermissionError(f"Refusing cached binary {bin_path} owned by uid {st.st_uid} (expected {uid})")
    if (st.st_mode & 0o022) != 0:
        os.chmod(bin_path, 0o700)
        st = os.lstat(bin_path)
        if (st.st_mode & 0o022) != 0:
            raise PermissionError(f"Cached binary {bin_path} remains group/world writable: {oct(st.st_mode & 0o777)}")
    return _can_execute_binary(bin_path)


def _compile_c_binary(src: Path, out_bin: Path, *, use_openmp: bool) -> Path:
    cc_raw = ""
    for cand in (os.environ.get("CC"), "gcc", "clang", "cc"):
        if cand:
            toks = shlex.split(cand)
            if toks and (shutil.which(toks[0]) or Path(toks[0]).is_file()):
                cc_raw = cand
                break
    if not cc_raw:
        raise RuntimeError(f"Cannot locate prebuilt {out_bin.name} and no C compiler (CC/gcc/clang) is installed")

    cc_cmd = shlex.split(cc_raw)
    arch = platform.machine().lower()
    is_darwin = sys.platform == "darwin"
    isa_flags = ["-msse4.2", "-mpopcnt"] if (arch in ("x86_64", "amd64") and os.environ.get("FOCALOOP_PORTABLE_ISA", "1") != "0") else []

    omp_attempts: list[list[str]] = [[]]
    if use_openmp:
        omp_attempts = [["-Xpreprocessor", "-fopenmp", "-lomp"], ["-fopenmp"], []] if is_darwin else [["-fopenmp"], []]

    _ensure_secure_user_dir(out_bin.parent)
    tmp_out = out_bin.with_name(f".{out_bin.name}.{os.getpid()}.tmp")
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
            "-std=c99",
            "-O3",
            *isa_flags,
            *(f for f in omp if not f.startswith("-l")),
            str(src),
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
                return out_bin
        tmp_out.unlink(missing_ok=True)
        last_err = res.stderr.strip()
    raise RuntimeError(f"Failed compiling {src.name}:\n{last_err}")


def _candidate_user_cache_dirs() -> list[Path]:
    """Ordered per-user `0o700` cache directories with automatic `noexec` fallback."""
    uid = os.getuid()
    tag = f"focaloop_chrom_native_{uid}"
    cands: list[Path] = [Path(tempfile.gettempdir()) / tag]
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        cands.append(Path(xdg) / tag)
    cands.append(Path.cwd() / f".{tag}")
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
    """Resolve prebuilt ``chrom_core`` or ``asm_hic_core``, compiling into a `0o700` dir with `noexec` fallback."""
    env_override = os.environ.get(f"{name.upper()}_BIN", "").strip()
    if env_override:
        env_p = Path(env_override)
        if _can_execute_binary(env_p):
            return env_p

    for d in _candidate_prebuilt_dirs():
        cand = d / name
        if _can_execute_binary(cand):
            return cand

    which_hit = shutil.which(name)
    if which_hit and _can_execute_binary(Path(which_hit)):
        return Path(which_hit)

    src = CSRC_DIR / f"{name}.c"
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    last_exc: Exception | None = None

    for idx, cache_root in enumerate(_candidate_user_cache_dirs()):
        try:
            _ensure_secure_user_dir(cache_root)
        except PermissionError:
            # Propagate active symlink / UID tampering on the primary cache root immediately
            if idx == 0 and cache_root.exists() or os.path.islink(cache_root):
                try:
                    st0 = os.lstat(cache_root)
                    if stat.S_ISLNK(st0.st_mode) or st0.st_uid != os.getuid() or not stat.S_ISDIR(st0.st_mode):
                        raise
                except FileNotFoundError:
                    pass
            last_exc = sys.exc_info()[1]  # type: ignore[assignment]
            continue
        except OSError as exc:
            last_exc = exc
            continue

        out_bin = cache_root / f"{name}_{digest}"
        if os.path.lexists(out_bin):
            if _validate_cached_user_binary(out_bin):
                return out_bin
            # Binary exists and is valid-owned, but mount is `noexec`: try next fallback directory
            last_exc = PermissionError(f"Compiled binary in {cache_root} is not executable (possible noexec mount)")
            continue

        try:
            compiled = _compile_c_binary(src, out_bin, use_openmp=use_openmp)
        except OSError as exc:
            last_exc = exc
            continue

        if _validate_cached_user_binary(compiled):
            return compiled
        compiled.unlink(missing_ok=True)
        last_exc = PermissionError(f"Compiled binary in {cache_root} failed execution probe (possible noexec mount)")

    raise RuntimeError(f"Unable to locate or execute {name} across candidate cache directories: {last_exc}")


def ensure_chromatinloop_bins() -> tuple[Path, Path]:
    return ensure_chrom_bin("chrom_core", use_openmp=True), ensure_chrom_bin("asm_hic_core", use_openmp=False)
