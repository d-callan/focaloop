"""Vendored MalariaVar production streaming & surveillance engine."""
from __future__ import annotations

import os
from pathlib import Path

from .._native_cache import _effective_tempdir, _ensure_private_dir


def _init_numba_cache_dir() -> str:
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) / f"focaloop_{os.geteuid()}" if xdg else Path(_effective_tempdir()) / f"focaloop_native_{os.geteuid()}"
    root = _ensure_private_dir(base)
    return str(_ensure_private_dir(root / "numba"))


if "NUMBA_CACHE_DIR" not in os.environ:
    os.environ["NUMBA_CACHE_DIR"] = _init_numba_cache_dir()
