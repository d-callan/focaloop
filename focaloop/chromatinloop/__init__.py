"""Focaloop ChromatinLoop: unified 1D (ATAC/ChIP/CUT&RUN) and 3D (Hi-C) streaming chromatin engine."""

from __future__ import annotations

import os
from pathlib import Path

from .._native_cache import _effective_tempdir, _ensure_private_dir


def _init_runtime_cache_env() -> None:
    """Initialize private ``0700`` cache directories before numba/matplotlib imports (never raw ``/tmp``)."""
    import tempfile

    def _safe_private_subdir(candidates: list[Path], fallback_prefix: str) -> str:
        for cand in candidates:
            try:
                return str(_ensure_private_dir(cand))
            except OSError:
                continue
        return tempfile.mkdtemp(prefix=fallback_prefix, dir=_effective_tempdir())

    home = os.path.expanduser("~")
    home_writable = os.path.isdir(home) and os.access(home, os.W_OK)
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    euid = os.geteuid()
    tmp_root = Path(_effective_tempdir())

    if not home_writable:
        if not xdg:
            xdg = _safe_private_subdir([tmp_root / f"focaloop_native_{euid}" / "xdg"], "focaloop_xdg_")
            os.environ["XDG_CACHE_HOME"] = xdg
        if "MPLCONFIGDIR" not in os.environ:
            os.environ["MPLCONFIGDIR"] = _safe_private_subdir(
                [tmp_root / f"focaloop_native_{euid}" / "mpl"], "focaloop_mpl_"
            )

    if "NUMBA_CACHE_DIR" not in os.environ:
        numba_cands: list[Path] = []
        if xdg:
            numba_cands.append(Path(xdg) / f"focaloop_{euid}" / "numba")
        numba_cands.append(tmp_root / f"focaloop_native_{euid}" / "numba")
        os.environ["NUMBA_CACHE_DIR"] = _safe_private_subdir(numba_cands, "focaloop_numba_")


_init_runtime_cache_env()

from .runner import prebuild_chromatinloop_native_bins, run_chromatinloop_galaxy

__all__ = ["run_chromatinloop_galaxy", "prebuild_chromatinloop_native_bins"]
