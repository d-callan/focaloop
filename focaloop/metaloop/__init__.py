"""Focaloop MetaLoop: unified amplicon, shotgun metagenomics, and MAG engine."""

from __future__ import annotations

import os
from pathlib import Path
import stat
import tempfile


def secure_user_cache_dir(stem: str) -> Path:
    """Create or verify a user-private (0o700, non-symlink, UID-owned) runtime cache directory."""
    uid = os.getuid()
    cand = Path(tempfile.gettempdir()) / f"{stem}_{uid}"
    try:
        cand.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = os.lstat(cand)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode) or st.st_uid != uid:
            raise PermissionError(f"Unsafe ownership or symlink on {cand}")
        if (st.st_mode & 0o077) != 0:
            os.chmod(cand, 0o700)
            st2 = os.lstat(cand)
            if (st2.st_mode & 0o077) != 0:
                raise PermissionError(f"Could not restrict permissions on {cand}")
        return cand
    except OSError:
        d = Path(tempfile.mkdtemp(prefix=f"{stem}_"))
        os.chmod(d, 0o700)
        return d


def _ensure_writable_runtime_caches() -> None:
    """Redirect XDG/Matplotlib/Numba caches to a private 0o700 temp directory when $HOME is read-only."""
    home = os.environ.get("HOME", "")
    need_redirect = (not home) or (not os.access(home, os.W_OK))
    if not need_redirect:
        return
    base = secure_user_cache_dir("focaloop_cache")
    for k, sub in (("XDG_CACHE_HOME", "xdg"), ("MPLCONFIGDIR", "mpl"), ("NUMBA_CACHE_DIR", "numba")):
        p = base / sub
        p.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.environ.setdefault(k, str(p))


_ensure_writable_runtime_caches()
