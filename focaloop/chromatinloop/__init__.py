"""Focaloop ChromatinLoop: unified 1D (ATAC/ChIP/CUT&RUN) and 3D (Hi-C) streaming chromatin engine."""

from __future__ import annotations

import os
import tempfile

# Guard Singularity/Apptainer & Galaxy jobs where $HOME is read-only before third-party imports (numba/matplotlib/fissix)
try:
    _home = os.path.expanduser("~")
    if not os.path.isdir(_home) or not os.access(_home, os.W_OK):
        _tmp = tempfile.gettempdir()
        os.environ.setdefault("XDG_CACHE_HOME", _tmp)
        os.environ.setdefault("MPLCONFIGDIR", _tmp)
        os.environ.setdefault("NUMBA_CACHE_DIR", _tmp)
except Exception:
    pass

from .runner import prebuild_chromatinloop_native_bins, run_chromatinloop_galaxy

__all__ = ["run_chromatinloop_galaxy", "prebuild_chromatinloop_native_bins"]
