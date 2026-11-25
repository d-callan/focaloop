"""ctypes loader and portable C99/OpenMP compiler for MetaLoop native kernels."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import threading

from . import secure_user_cache_dir

CSRC_DIR = Path(__file__).resolve().parent / "csrc"
LIB_SOURCES = (
    "meta_sensor_core.c",
    "meta_asv_core.c",
    "meta_host_core.c",
    "meta_amr_strain_core.c",
    "meta_depth_core.c",
)
STREAM_BIN_SOURCES = (
    "meta_depth_core.c",
    "meta_amr_strain_core.c",
    "meta_depth_stream_main.c",
)


class MetaSensorConfigC(ctypes.Structure):
    _fields_ = [
        ("max_reads", ctypes.c_uint32),
        ("seed", ctypes.c_uint32),
        ("host_syncmers", ctypes.POINTER(ctypes.c_uint64)),
        ("n_host_syncmers", ctypes.c_size_t),
    ]


class MetaSensorReportC(ctypes.Structure):
    _fields_ = [
        ("modality", ctypes.c_int32),
        ("chemistry", ctypes.c_int32),
        ("reads_sampled", ctypes.c_uint64),
        ("bases_sampled", ctypes.c_uint64),
        ("mean_len", ctypes.c_double),
        ("median_len", ctypes.c_double),
        ("iqr_len", ctypes.c_double),
        ("max_len", ctypes.c_uint32),
        ("mean_phred", ctypes.c_double),
        ("entropy_5p", ctypes.c_double),
        ("entropy_mid", ctypes.c_double),
        ("primer_match_frac", ctypes.c_double),
        ("top_primer_id", ctypes.c_int32),
        ("unique_syncmer_ratio", ctypes.c_double),
        ("hll_cardinality", ctypes.c_double),
        ("pe_overlap_frac", ctypes.c_double),
        ("rrna_hit_frac", ctypes.c_double),
        ("host_hit_frac", ctypes.c_double),
    ]


class MetaFilterConfigC(ctypes.Structure):
    _fields_ = [
        ("trim_left_f", ctypes.c_int32),
        ("trim_left_r", ctypes.c_int32),
        ("trunc_len_f", ctypes.c_int32),
        ("trunc_len_r", ctypes.c_int32),
        ("min_len", ctypes.c_int32),
        ("max_n", ctypes.c_int32),
        ("max_ee_f", ctypes.c_double),
        ("max_ee_r", ctypes.c_double),
        ("trunc_q", ctypes.c_int32),
        ("min_overlap", ctypes.c_int32),
        ("max_mismatch_frac", ctypes.c_double),
        ("fwd_primer", ctypes.c_char_p),
        ("rev_primer", ctypes.c_char_p),
    ]


class MetaFilterStatsC(ctypes.Structure):
    _fields_ = [
        ("input_reads", ctypes.c_uint64),
        ("primer_matched", ctypes.c_uint64),
        ("filtered_reads", ctypes.c_uint64),
        ("merged_reads", ctypes.c_uint64),
    ]


class MetaDenoiseConfigC(ctypes.Structure):
    _fields_ = [
        ("omega_a", ctypes.c_double),
        ("min_abundance", ctypes.c_uint32),
        ("max_candidates", ctypes.c_uint32),
        ("band_size", ctypes.c_int32),
        ("run_chimera", ctypes.c_int32),
        ("min_fold_parent", ctypes.c_double),
        ("threads", ctypes.c_int32),
    ]


class MetaHostStatsC(ctypes.Structure):
    _fields_ = [
        ("total_reads", ctypes.c_uint64),
        ("host_reads", ctypes.c_uint64),
        ("retained_reads", ctypes.c_uint64),
        ("total_bases", ctypes.c_uint64),
        ("retained_bases", ctypes.c_uint64),
        ("max_len", ctypes.c_uint32),
        ("n50_len", ctypes.c_uint32),
        ("mean_len", ctypes.c_double),
        ("mean_phred", ctypes.c_double),
    ]


class MetaDepthStatsC(ctypes.Structure):
    _fields_ = [
        ("total_alignments", ctypes.c_uint64),
        ("accepted_alignments", ctypes.c_uint64),
        ("unmapped_alignments", ctypes.c_uint64),
        ("n_contigs", ctypes.c_uint32),
    ]


_LIB_LOCK = threading.Lock()
_LIB_CACHE: ctypes.CDLL | None = None
_LIB_PATH_CACHE: Path | None = None


def native_lib_filename() -> str:
    plat = sys.platform.lower()
    arch = platform.machine().lower()
    ext = "dylib" if plat == "darwin" else "so"
    return f"libmeta_core_{plat}_{arch}.{ext}"


def _is_safe_owned_dir(p: Path) -> bool:
    try:
        st = os.lstat(p)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            return False
        if p.as_posix().startswith(tempfile.gettempdir()):
            return st.st_uid == os.getuid() and (st.st_mode & 0o077) == 0
        return True
    except OSError:
        return False


def _fallback_exec_dirs() -> list[Path]:
    out: list[Path] = []
    d_tmp = secure_user_cache_dir("focaloop_native")
    out.append(d_tmp)
    home = os.environ.get("HOME", "").strip()
    if home and os.access(home, os.W_OK):
        out.append(Path(home) / ".cache" / "focaloop" / "native")
    pkg_local = Path(__file__).resolve().parent / ".native_cache"
    if os.access(Path(__file__).resolve().parent, os.W_OK):
        out.append(pkg_local)
    return out


def _candidate_cache_dirs() -> list[Path]:
    dirs: list[Path] = []
    for env_k in ("FOCALOOP_NATIVE_CACHE", "FOCALOOP_NATIVE_DIR", "FOCALOOP_BUILD_NATIVE_DIR"):
        raw = os.environ.get(env_k, "").strip()
        if raw:
            p = Path(raw)
            if _is_safe_owned_dir(p):
                dirs.append(p)
    sys_c = Path(sys.prefix) / "share" / "focaloop" / "native_cache"
    if sys_c.is_dir():
        dirs.append(sys_c)
    for fb in _fallback_exec_dirs():
        if _is_safe_owned_dir(fb):
            dirs.append(fb)
    return dirs


def find_meta_depth_stream_bin() -> Path | None:
    newest_src = max((CSRC_DIR / s).stat().st_mtime for s in ("meta_core.h", *STREAM_BIN_SOURCES))
    env_bin = os.environ.get("META_DEPTH_STREAM_BIN", "").strip()
    if env_bin and Path(env_bin).is_file() and os.access(env_bin, os.X_OK):
        return Path(env_bin)
    cand_sys = Path(sys.prefix) / "bin" / "meta_depth_stream"
    if cand_sys.is_file() and os.access(cand_sys, os.X_OK) and cand_sys.stat().st_mtime >= newest_src:
        return cand_sys
    for d in _candidate_cache_dirs():
        p = d / "meta_depth_stream"
        if p.is_file() and os.access(p, os.X_OK) and p.stat().st_mtime >= newest_src:
            return p
    return None


def _compile_into(target_path: Path, srcs: list[str], *, shared: bool, use_omp: bool, portable_isa: bool) -> Path:
    target_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    cc = os.environ.get("CC", "gcc")
    arch = platform.machine().lower()
    isa_flags: list[str] = []
    if not portable_isa:
        isa_flags.append("-march=native")
    elif arch in ("x86_64", "amd64"):
        isa_flags.append("-msse4.2")

    tid = threading.get_ident()
    tmp_out = target_path.with_name(f".{target_path.name}.{os.getpid()}.{tid}.tmp")
    sh_flags = ["-fPIC", "-shared"] if shared else []
    if shared and sys.platform == "darwin":
        sh_flags.append(f"-Wl,-install_name,@rpath/{target_path.name}")
    cmd = [
        cc,
        "-std=c99",
        "-O3",
        *isa_flags,
        *(["-fopenmp"] if use_omp else []),
        *sh_flags,
        f"-I{CSRC_DIR}",
        *[str(CSRC_DIR / s) for s in srcs],
        "-lm",
        "-o",
        str(tmp_out),
    ]
    subprocess.run(cmd, check=True)
    tmp_out.chmod(0o755)
    os.replace(tmp_out, target_path)
    return target_path


def compile_meta_core_lib(out_path: Path | None = None, portable_isa: bool = True) -> Path:
    fname = native_lib_filename()
    newest_src = max(p.stat().st_mtime for p in CSRC_DIR.glob("*.[ch]"))
    if out_path is not None:
        return _compile_into(out_path, list(LIB_SOURCES), shared=True, use_omp=True, portable_isa=portable_isa)

    for d in _candidate_cache_dirs():
        cand = d / fname
        if cand.is_file() and cand.stat().st_mtime >= newest_src:
            return cand

    for fb_dir in _fallback_exec_dirs():
        try:
            built = _compile_into(fb_dir / fname, list(LIB_SOURCES), shared=True, use_omp=True, portable_isa=portable_isa)
            ctypes.CDLL(str(built))
            return built
        except OSError:
            continue
    raise RuntimeError("Unable to compile and dlopen libmeta_core in any executable cache directory (check noexec mounts)")


def compile_meta_depth_stream_bin(out_path: Path | None = None, portable_isa: bool = True) -> Path:
    if out_path is not None:
        return _compile_into(out_path, list(STREAM_BIN_SOURCES), shared=False, use_omp=False, portable_isa=portable_isa)

    found = find_meta_depth_stream_bin()
    if found is not None:
        return found

    for fb_dir in _fallback_exec_dirs():
        try:
            built = _compile_into(fb_dir / "meta_depth_stream", list(STREAM_BIN_SOURCES), shared=False, use_omp=False, portable_isa=portable_isa)
            res = subprocess.run([str(built)], capture_output=True)
            if res.returncode in (0, 2):
                return built
        except OSError:
            continue
    raise RuntimeError("Unable to compile executable meta_depth_stream in any writable directory (check noexec mounts)")


def _bind_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.meta_sense_fastq.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(MetaSensorConfigC),
        ctypes.POINTER(MetaSensorReportC),
    ]
    lib.meta_sense_fastq.restype = ctypes.c_int

    lib.meta_demux_emp.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.meta_demux_emp.restype = ctypes.c_int

    lib.meta_filter_se.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(MetaFilterConfigC),
        ctypes.POINTER(MetaFilterStatsC),
    ]
    lib.meta_filter_se.restype = ctypes.c_int

    lib.meta_filter_and_merge_pe.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(MetaFilterConfigC),
        ctypes.POINTER(MetaFilterStatsC),
    ]
    lib.meta_filter_and_merge_pe.restype = ctypes.c_int

    lib.meta_denoise_fastq.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(MetaDenoiseConfigC),
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.meta_denoise_fastq.restype = ctypes.c_int

    lib.meta_classify_8mer_nb.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.meta_classify_8mer_nb.restype = ctypes.c_int

    lib.meta_build_syncmer_sketch.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.meta_build_syncmer_sketch.restype = ctypes.c_int

    lib.meta_build_host_bloom_sketch.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.meta_build_host_bloom_sketch.restype = ctypes.c_int

    lib.meta_free_buffer.argtypes = [ctypes.c_void_p]
    lib.meta_free_buffer.restype = None

    lib.meta_save_syncmer_sketch.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
    ]
    lib.meta_save_syncmer_sketch.restype = ctypes.c_int

    lib.meta_load_syncmer_sketch.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.meta_load_syncmer_sketch.restype = ctypes.c_int

    lib.meta_deplete_host_fastq.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.POINTER(MetaHostStatsC),
    ]
    lib.meta_deplete_host_fastq.restype = ctypes.c_int

    lib.meta_split_fastq_holdout.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.meta_split_fastq_holdout.restype = ctypes.c_int

    lib.meta_scan_amr_baits.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_char_p,
    ]
    lib.meta_scan_amr_baits.restype = ctypes.c_int

    lib.meta_pileup_strain_sam.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_char_p,
    ]
    lib.meta_pileup_strain_sam.restype = ctypes.c_int

    lib.meta_compute_contig_tnf.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
    ]
    lib.meta_compute_contig_tnf.restype = ctypes.c_int

    lib.meta_depth_from_sam.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.POINTER(MetaDepthStatsC),
    ]
    lib.meta_depth_from_sam.restype = ctypes.c_int
    return lib


def load_meta_core() -> tuple[ctypes.CDLL, Path]:
    global _LIB_CACHE, _LIB_PATH_CACHE
    with _LIB_LOCK:
        if _LIB_CACHE is not None and _LIB_PATH_CACHE is not None and _LIB_PATH_CACHE.is_file():
            return _LIB_CACHE, _LIB_PATH_CACHE
        portable = os.environ.get("FOCALOOP_PORTABLE_ISA", "1") != "0"
        so_path = compile_meta_core_lib(portable_isa=portable)
        try:
            lib = _bind_signatures(ctypes.CDLL(str(so_path)))
        except OSError:
            # Handle pre-existing non-executable cache mount by recompiling into fallback dir
            for fb_dir in _fallback_exec_dirs():
                cand = fb_dir / native_lib_filename()
                if cand != so_path:
                    try:
                        built = _compile_into(cand, list(LIB_SOURCES), shared=True, use_omp=True, portable_isa=portable)
                        lib = _bind_signatures(ctypes.CDLL(str(built)))
                        so_path = built
                        break
                    except OSError:
                        continue
            else:
                raise
        _LIB_CACHE = lib
        _LIB_PATH_CACHE = so_path
        return lib, so_path
