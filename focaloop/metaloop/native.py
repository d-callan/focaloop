"""ctypes loader and portable C99/OpenMP compiler for MetaLoop native kernels."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import threading

from .._native_cache import (
    _ensure_private_dir,
    candidate_user_cache_dirs,
    compute_artifact_key,
    find_prebuilt_artifact,
    load_verified_cdll,
    pick_c_compiler,
    portable_isa_flags,
    use_portable_isa,
    verify_safe_artifact,
    write_artifact_stamp,
)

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


def _fallback_exec_dirs() -> list[Path]:
    """Ordered per-user `0700` runtime cache candidates (never writes into `site-packages`)."""
    return candidate_user_cache_dirs("metaloop")


def _meta_artifact_digest(srcs: tuple[str, ...], *, shared: bool, use_omp: bool, portable_isa: bool) -> str:
    is_darwin = sys.platform == "darwin"
    isa_flags = portable_isa_flags(is_darwin=is_darwin, portable=portable_isa)
    cflags_env = shlex.split(os.environ.get("CFLAGS", ""))
    ldflags_env = shlex.split(os.environ.get("LDFLAGS", ""))
    src_paths = [CSRC_DIR / "meta_core.h", *(CSRC_DIR / s for s in srcs)]
    return compute_artifact_key(
        src_paths,
        flags=[
            "-std=c99",
            "-O3",
            *isa_flags,
            *cflags_env,
            *(["-fPIC", "-shared"] if shared else []),
            *(["openmp"] if use_omp else []),
            *ldflags_env,
            "-lm",
        ],
        extra="libmeta_core" if shared else "meta_depth_stream",
    )


def find_meta_depth_stream_bin(*, portable_isa: bool | None = None) -> Path | None:
    eff_portable = use_portable_isa() if portable_isa is None else bool(portable_isa)
    digest = _meta_artifact_digest(STREAM_BIN_SOURCES, shared=False, use_omp=False, portable_isa=eff_portable)
    newest_src = max((CSRC_DIR / s).stat().st_mtime for s in ("meta_core.h", *STREAM_BIN_SOURCES))

    env_bin = os.environ.get("META_DEPTH_STREAM_BIN", "").strip()
    if env_bin:
        try:
            return verify_safe_artifact(Path(env_bin), require_per_user_mode=False, require_exec=True)
        except (PermissionError, FileNotFoundError, OSError):
            pass

    hashed_name = f"meta_depth_stream_{digest}"
    lookup = [hashed_name, "meta_depth_stream"] if eff_portable else [hashed_name]
    pre = find_prebuilt_artifact(
        lookup,
        require_exec=True,
        extra_dirs=(Path(sys.prefix) / "bin",) if eff_portable else (),
        expected_sha256=digest,
        min_mtime=newest_src,
        hashed_names=(hashed_name,),
    )
    if pre is not None:
        return pre

    for d in _fallback_exec_dirs():
        cand = d / hashed_name
        try:
            if cand.exists() or cand.is_symlink():
                return verify_safe_artifact(cand, require_per_user_mode=True, require_exec=True, expected_sha256=digest)
        except (PermissionError, FileNotFoundError, OSError):
            continue
    return None


def _compile_into(
    target_path: Path,
    srcs: list[str],
    *,
    shared: bool,
    use_omp: bool,
    portable_isa: bool,
    digest: str = "",
    per_user_cache: bool = True,
) -> Path:
    if per_user_cache:
        _ensure_private_dir(target_path.parent)
    else:
        target_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    cc_cmd = pick_c_compiler()
    is_darwin = sys.platform == "darwin"
    isa_flags = portable_isa_flags(is_darwin=is_darwin, portable=portable_isa)
    cflags_env = shlex.split(os.environ.get("CFLAGS", ""))
    ldflags_env = shlex.split(os.environ.get("LDFLAGS", ""))

    omp_attempts: list[list[str]] = [[]]
    if use_omp:
        omp_attempts = (
            [["-Xpreprocessor", "-fopenmp", "-lomp"], ["-fopenmp"], []]
            if is_darwin
            else [["-fopenmp"], []]
        )

    sh_flags = ["-fPIC", "-shared"] if shared else []
    if is_darwin:
        sh_flags.append("-Wl,-headerpad_max_install_names")
        if shared:
            sh_flags.append(f"-Wl,-install_name,@rpath/{target_path.name}")

    tid = threading.get_ident()
    tmp_out = target_path.with_name(f".{target_path.name}.{os.getpid()}.{tid}.{os.urandom(4).hex()}.tmp")
    last_err = ""
    try:
        for omp in omp_attempts:
            cmd = [
                *cc_cmd,
                *cflags_env,
                "-std=c99",
                "-O3",
                *isa_flags,
                *(f for f in omp if not f.startswith("-l")),
                *sh_flags,
                f"-I{CSRC_DIR}",
                *[str(CSRC_DIR / s) for s in srcs],
                *ldflags_env,
                *(f for f in omp if f.startswith("-l")),
                "-lm",
                "-o",
                str(tmp_out),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
            if res.returncode == 0 and tmp_out.is_file() and not tmp_out.is_symlink():
                os.chmod(tmp_out, 0o700 if per_user_cache else 0o755)
                os.replace(tmp_out, target_path)
                if digest:
                    write_artifact_stamp(target_path, digest, per_user_only=per_user_cache)
                if per_user_cache:
                    return verify_safe_artifact(
                        target_path,
                        require_per_user_mode=True,
                        require_exec=not shared,
                        expected_sha256=digest or None,
                    )
                return target_path
            tmp_out.unlink(missing_ok=True)
            last_err = res.stderr.strip()
        raise RuntimeError(f"Failed compiling {target_path.name} with {cc_cmd[0]}: {last_err}")
    finally:
        tmp_out.unlink(missing_ok=True)


def compile_meta_core_lib(out_path: Path | None = None, portable_isa: bool | None = None) -> Path:
    eff_portable = use_portable_isa() if portable_isa is None else bool(portable_isa)
    digest = _meta_artifact_digest(LIB_SOURCES, shared=True, use_omp=True, portable_isa=eff_portable)
    plat = sys.platform.lower()
    arch = platform.machine().lower()
    ext = "dylib" if plat == "darwin" else "so"
    unhashed = native_lib_filename()
    hashed = f"libmeta_core_{plat}_{arch}_{digest}.{ext}"

    if out_path is not None:
        return _compile_into(
            out_path,
            list(LIB_SOURCES),
            shared=True,
            use_omp=True,
            portable_isa=eff_portable,
            digest=digest,
            per_user_cache=False,
        )

    explicit_build_dir = os.environ.get("FOCALOOP_BUILD_NATIVE_DIR", "").strip()
    newest_src = max(p.stat().st_mtime for p in CSRC_DIR.glob("*.[ch]"))
    if not explicit_build_dir:
        lookup = [hashed, unhashed] if eff_portable else [hashed]
        pre = find_prebuilt_artifact(
            lookup,
            require_exec=False,
            expected_sha256=digest,
            min_mtime=newest_src,
            hashed_names=(hashed,),
        )
        if pre is not None:
            try:
                probe = load_verified_cdll(pre, require_per_user_mode=False, expected_sha256=digest)
                if hasattr(probe, "meta_sense_fastq"):
                    return pre
            except OSError:
                pass

    last_exc: Exception | None = None
    for idx, fb_dir in enumerate(_fallback_exec_dirs()):
        target_name = unhashed if explicit_build_dir else hashed
        cand = fb_dir / target_name
        try:
            _ensure_private_dir(fb_dir)
            if not explicit_build_dir and (cand.exists() or cand.is_symlink()):
                verified = verify_safe_artifact(cand, require_per_user_mode=True, require_exec=False, expected_sha256=digest)
                probe = ctypes.CDLL(str(verified))
                if hasattr(probe, "meta_sense_fastq"):
                    return verified
            built = _compile_into(
                cand,
                list(LIB_SOURCES),
                shared=True,
                use_omp=True,
                portable_isa=eff_portable,
                digest=digest,
                per_user_cache=True,
            )
            probe = ctypes.CDLL(str(built))
            if hasattr(probe, "meta_sense_fastq"):
                return built
        except PermissionError as exc:
            if idx == 0 and explicit_build_dir:
                raise
            last_exc = exc
            continue
        except (OSError, RuntimeError) as exc:
            last_exc = exc
            continue
    raise RuntimeError(
        f"Unable to compile and dlopen libmeta_core in any executable cache directory (check noexec mounts): {last_exc}"
    )


def compile_meta_depth_stream_bin(out_path: Path | None = None, portable_isa: bool | None = None) -> Path:
    eff_portable = use_portable_isa() if portable_isa is None else bool(portable_isa)
    digest = _meta_artifact_digest(STREAM_BIN_SOURCES, shared=False, use_omp=False, portable_isa=eff_portable)
    if out_path is not None:
        return _compile_into(
            out_path,
            list(STREAM_BIN_SOURCES),
            shared=False,
            use_omp=False,
            portable_isa=eff_portable,
            digest=digest,
            per_user_cache=False,
        )

    explicit_build_dir = os.environ.get("FOCALOOP_BUILD_NATIVE_DIR", "").strip()
    if not explicit_build_dir:
        found = find_meta_depth_stream_bin(portable_isa=eff_portable)
        if found is not None:
            return found

    hashed_name = "meta_depth_stream" if explicit_build_dir else f"meta_depth_stream_{digest}"
    last_exc: Exception | None = None
    for idx, fb_dir in enumerate(_fallback_exec_dirs()):
        try:
            _ensure_private_dir(fb_dir)
            built = _compile_into(
                fb_dir / hashed_name,
                list(STREAM_BIN_SOURCES),
                shared=False,
                use_omp=False,
                portable_isa=eff_portable,
                digest=digest,
                per_user_cache=True,
            )
            res = subprocess.run([str(built)], capture_output=True, timeout=10)
            if res.returncode in (0, 2):
                return built
        except PermissionError as exc:
            if idx == 0 and explicit_build_dir:
                raise
            last_exc = exc
            continue
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            last_exc = exc
            continue
    raise RuntimeError(
        f"Unable to compile executable meta_depth_stream in any writable directory (check noexec mounts): {last_exc}"
    )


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
        portable = use_portable_isa()
        so_path = compile_meta_core_lib(portable_isa=portable)
        lib = _bind_signatures(load_verified_cdll(so_path, require_per_user_mode=False))
        _LIB_CACHE = lib
        _LIB_PATH_CACHE = so_path
        return lib, so_path
