"""MetaLoop Shotgun Metagenomics Engine (Stages B1-B5):

  - B1: Streaming C99 (k=31, s=15) open-syncmer + short-read k-mer host depletion + read QC (0 B BAMs)
  - B2: Taxonomic profiling via Sylph FracMinHash, Kraken2, or marker-normalized best-hit containment + ANI
  - B3: Conserved marker-gene category and gene-family profiling (marker_gene_category_cpm, RPK + CPM)
  - B4: Single-best-allele colored 27-mer AMR & Virulence Factor read baiting + argNorm-style ARO harmonization
  - B5: Zero-SAM/Zero-BAM piped minimap2 -> C99 4-allele strain pileup & SameStr-style shared-strain detection
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
import pandas as pd

from .db_resolver import (
    DATA_DIR,
    ResolvedReference,
    get_db_cache_dir,
    resolve_amr_vf_db,
    resolve_host_genome_fasta,
    resolve_shotgun_sketch_db,
)
from .io_ingest import SampleReadInput, open_text_any, sanitize_identifier
from .native import MetaHostStatsC, compile_meta_depth_stream_bin, load_meta_core


# ---------------------------------------------------------------------------
# Stage B1: Streaming Host Depletion & Read QC
# ---------------------------------------------------------------------------

def _load_or_build_host_syncmers(
    lib: ctypes.CDLL,
    host_fasta: Path | None,
    host_dbkey: str = "",
) -> tuple[ctypes.POINTER(ctypes.c_uint64), int, str]:
    cache_dir = get_db_cache_dir() / "host_sketches"
    cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    if host_fasta is not None:
        hf_p = Path(host_fasta)
        if not hf_p.is_file():
            raise ValueError(f"Requested host reference FASTA file not found: {hf_p}")

    clean_dbk = (host_dbkey or "").strip()
    explicit_dbk = bool(clean_dbk) and clean_dbk.lower() not in (
        "auto",
        "default",
        "bundled",
        "phix_human",
        "phix_human_compact",
    )

    resolved_fa = resolve_host_genome_fasta(host_fasta, clean_dbk)
    if resolved_fa is not None and resolved_fa.is_file():
        st = resolved_fa.stat()
        sk_file = cache_dir / f"{sanitize_identifier(resolved_fa.stem)}_{st.st_size}.msync"
        ptr = ctypes.POINTER(ctypes.c_uint64)()
        cnt = ctypes.c_size_t()
        if sk_file.is_file() and lib.meta_load_syncmer_sketch(str(sk_file).encode("utf-8"), ctypes.byref(ptr), ctypes.byref(cnt)) == 0:
            return ptr, int(cnt.value), f"reference:{resolved_fa.name}"
        if lib.meta_build_syncmer_sketch(str(resolved_fa).encode("utf-8"), ctypes.byref(ptr), ctypes.byref(cnt)) == 0:
            lib.meta_save_syncmer_sketch(str(sk_file).encode("utf-8"), ptr, cnt.value)
            return ptr, int(cnt.value), f"reference:{resolved_fa.name}"
        if host_fasta is not None or explicit_dbk:
            raise ValueError(f"Failed to build host syncmer sketch from resolved reference {resolved_fa}")

    if explicit_dbk:
        raise ValueError(
            f"Requested host genome dbkey {clean_dbk!r} could not be resolved to a local FASTA reference. "
            "Provide --host-fasta or set FOCALOOP_GENOME_CACHE rather than substituting the human+PhiX sketch."
        )

    bundled_sk = DATA_DIR / "host_phix_human_compact.msync"
    if bundled_sk.is_file():
        ptr = ctypes.POINTER(ctypes.c_uint64)()
        cnt = ctypes.c_size_t()
        if lib.meta_load_syncmer_sketch(str(bundled_sk).encode("utf-8"), ctypes.byref(ptr), ctypes.byref(cnt)) == 0:
            return ptr, int(cnt.value), "bundled:phix_human_compact"

    return ctypes.POINTER(ctypes.c_uint64)(), 0, "none"


def deplete_host_cohort(
    samples: list[SampleReadInput],
    work_dir: Path,
    *,
    host_fasta: Path | None = None,
    host_dbkey: str = "",
    min_syncmer_hits: int = 2,
    min_len: int = 30,
    min_mean_q: float = 7.0,
    emit_clean_fastqs: bool = True,
) -> tuple[list[SampleReadInput], pd.DataFrame, str]:
    """Stream-filter host/PhiX reads across all samples with 0 B BAMs written to disk."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)
    sync_ptr, sync_n, host_label = _load_or_build_host_syncmers(lib, host_fasta, host_dbkey)

    cleaned_samples: list[SampleReadInput] = []
    qc_rows: list[dict[str, Any]] = []
    try:
        for idx, s in enumerate(samples):
            safe_id = f"{idx}_{sanitize_identifier(s.sample_id)}"
            out_r1 = (work_dir / f"{safe_id}_clean_R1.fastq.gz") if emit_clean_fastqs else None
            out_r2 = (work_dir / f"{safe_id}_clean_R2.fastq.gz") if (emit_clean_fastqs and s.r2) else None
            hst = MetaHostStatsC()
            rc = lib.meta_deplete_host_fastq(
                str(s.r1).encode("utf-8"),
                str(s.r2).encode("utf-8") if s.r2 else None,
                str(out_r1).encode("utf-8") if out_r1 else None,
                str(out_r2).encode("utf-8") if out_r2 else None,
                sync_ptr if sync_n > 0 else None,
                sync_n,
                int(min_syncmer_hits),
                int(min_len),
                float(min_mean_q),
                ctypes.byref(hst),
            )
            if rc != 0:
                raise RuntimeError(f"Host depletion failed on sample {s.sample_id}")

            tot_r = max(1, int(hst.total_reads))
            host_pct = 100.0 * float(hst.host_reads) / float(tot_r)
            qc_rows.append(
                {
                    "sample_id": s.sample_id,
                    "total_reads": int(hst.total_reads),
                    "host_reads": int(hst.host_reads),
                    "retained_reads": int(hst.retained_reads),
                    "host_pct": round(host_pct, 4),
                    "total_bases": int(hst.total_bases),
                    "retained_bases": int(hst.retained_bases),
                    "mean_read_len": round(float(hst.mean_len), 2),
                    "read_n50": int(hst.n50_len),
                    "max_read_len": int(hst.max_len),
                    "mean_phred": round(float(hst.mean_phred), 2),
                }
            )
            if emit_clean_fastqs and out_r1 and out_r1.is_file() and hst.retained_reads > 0:
                cleaned_samples.append(
                    SampleReadInput(
                        sample_id=s.sample_id,
                        r1=out_r1,
                        r2=out_r2 if (out_r2 and out_r2.is_file()) else None,
                        group=s.group,
                    )
                )
            else:
                cleaned_samples.append(s)
    finally:
        if sync_n > 0 and bool(sync_ptr):
            lib.meta_free_buffer(sync_ptr)

    return cleaned_samples, pd.DataFrame(qc_rows), host_label


# ---------------------------------------------------------------------------
# Stage B2: Taxonomic Profiling (Sylph / Kraken2 / Multi-Marker Containment)
# ---------------------------------------------------------------------------

def _parse_marker_headers(marker_fasta: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    cur_id: str | None = None
    cur_len = 0
    with open_text_any(marker_fasta) as fh:
        for ln in fh:
            if ln.startswith(">"):
                if cur_id is not None and cur_id in meta:
                    meta[cur_id]["marker_len"] = max(1, cur_len)
                raw = ln[1:].strip().split()[0]
                parts = raw.split("|")
                clade = parts[1] if len(parts) >= 2 else parts[0]
                taxid = parts[2] if len(parts) >= 3 else "2"
                sgb = parts[3] if len(parts) >= 4 else ""
                meta[raw] = {"clade_name": clade, "ncbi_taxid": taxid, "sgb_id": sgb, "marker_len": 0}
                cur_id = raw
                cur_len = 0
            elif cur_id is not None:
                cur_len += len(ln.strip())
        if cur_id is not None and cur_id in meta:
            meta[cur_id]["marker_len"] = max(1, cur_len)
    return meta


def profile_shotgun_taxonomy(
    samples: list[SampleReadInput],
    work_dir: Path,
    *,
    explicit_db: str | Path | None = None,
    loc_key: str = "",
    threads: int = 4,
    kraken2_confidence: float = 0.05,
    kraken2_min_reads: int = 3,
    min_marker_breadth: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Profile microbial clade relative abundances AND marker-normalized integer read counts across shotgun samples."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)
    explicit_requested = bool(explicit_db) or (
        bool(loc_key) and str(loc_key).strip().lower() not in ("", "auto", "default")
    )
    resolved = resolve_shotgun_sketch_db(explicit_db, loc_key)
    sids = [s.sample_id for s in samples]

    def _bundled_markers_ref() -> ResolvedReference:
        return ResolvedReference(
            role="shotgun_taxonomy",
            tier="bundled_compact",
            label="bundled:compact_refseq_markers_73sp",
            path=DATA_DIR / "shotgun_species_markers.fasta.gz",
        )

    # 1. CVMFS / explicit Kraken2 database directory
    is_k2_dir = resolved.path.is_dir() and (resolved.path / "hash.k2d").is_file()
    kraken2_bin = shutil.which("kraken2")
    if is_k2_dir and not kraken2_bin:
        if explicit_requested:
            raise RuntimeError(
                f"Kraken2 database {resolved.path} was explicitly requested, but the 'kraken2' executable is not installed on PATH"
            )
        resolved = _bundled_markers_ref()
        is_k2_dir = False

    if is_k2_dir and kraken2_bin:
        long_rows_k: list[dict[str, Any]] = []
        rel_map_k: dict[str, dict[str, float]] = {}
        cnt_map_k: dict[str, dict[str, int]] = {}
        k2_ok = True
        eff_min_k2_reads = max(1, int(kraken2_min_reads))
        for idx, s in enumerate(samples):
            rep_p = work_dir / f"k2_{idx}.report"
            cmd = [
                kraken2_bin,
                "--db",
                str(resolved.path),
                "--threads",
                str(max(1, threads)),
                "--confidence",
                f"{max(0.0, float(kraken2_confidence)):.4f}",
                "--report",
                str(rep_p),
                "--output",
                "-",
            ]
            if s.r2:
                cmd.extend(["--paired", str(s.r1), str(s.r2)])
            else:
                cmd.append(str(s.r1))
            res_k2 = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if res_k2.returncode != 0:
                if explicit_requested:
                    raise RuntimeError(
                        f"Kraken2 failed on sample {s.sample_id!r} (rc={res_k2.returncode}): {res_k2.stderr.strip()}"
                    )
                k2_ok = False
                break
            if rep_p.is_file():
                sample_sp: list[tuple[str, float, int]] = []
                for ln in rep_p.read_text(encoding="utf-8", errors="replace").splitlines():
                    cols = ln.split("\t")
                    if len(cols) >= 6 and cols[3].strip() == "S":
                        pct = float(cols[0].strip())
                        rcnt = int(cols[1].strip())
                        sp_name = "s__" + "_".join(cols[5].strip().split())
                        if rcnt >= eff_min_k2_reads and (rcnt >= 3 or pct >= 0.01):
                            sample_sp.append((sp_name, pct, rcnt))
                tot_sp_reads = sum(rc for _, _, rc in sample_sp)
                for sp_name, raw_pct, rcnt in sample_sp:
                    rel_pct = (100.0 * rcnt / float(tot_sp_reads)) if tot_sp_reads > 0 else raw_pct
                    rel_map_k.setdefault(sp_name, {})[s.sample_id] = round(rel_pct, 5)
                    cnt_map_k.setdefault(sp_name, {})[s.sample_id] = rcnt
                    long_rows_k.append(
                        {
                            "sample_id": s.sample_id,
                            "clade_name": sp_name,
                            "Taxonomic_abundance": round(rel_pct, 5),
                            "Sequence_abundance": round(raw_pct, 5),
                            "Adjusted_ANI": np.nan,
                            "Eff_cov": np.nan,
                            "hit_reads": rcnt,
                        }
                    )
        if k2_ok:
            abund_df = pd.DataFrame.from_dict(rel_map_k, orient="index").reindex(columns=sids, fill_value=0.0).fillna(0.0) if rel_map_k else pd.DataFrame(0.0, index=["Unclassified"], columns=sids)
            cnt_df = pd.DataFrame.from_dict(cnt_map_k, orient="index").reindex(columns=sids, fill_value=0).fillna(0).astype(int) if cnt_map_k else pd.DataFrame(0, index=["Unclassified"], columns=sids)
            return abund_df, cnt_df, pd.DataFrame(long_rows_k), f"{resolved.tier}:{resolved.label}"
        resolved = _bundled_markers_ref()

    # 2. CVMFS / explicit Sylph sketch database (.syldb / .sylsp)
    is_sylph_db = resolved.path.is_file() and resolved.path.suffix in (".syldb", ".sylsp")
    sylph_bin = shutil.which("sylph")
    if is_sylph_db and not sylph_bin:
        if explicit_requested:
            raise RuntimeError(
                f"Sylph sketch database {resolved.path} was explicitly requested, but the 'sylph' executable is not installed on PATH"
            )
        resolved = _bundled_markers_ref()
        is_sylph_db = False

    if is_sylph_db and sylph_bin:
        out_tsv = work_dir / "sylph_profile.tsv"
        cmd = [sylph_bin, "profile", str(resolved.path), "-t", str(max(1, threads)), "-o", str(out_tsv)]
        path_to_sid: dict[str, str] = {}
        for s in samples:
            path_to_sid[str(s.r1)] = s.sample_id
            path_to_sid[s.r1.name] = s.sample_id
            if s.r2:
                cmd.extend(["-1", str(s.r1), "-2", str(s.r2)])
            else:
                cmd.extend(["-r", str(s.r1)])
        res_sy = subprocess.run(cmd, capture_output=True, text=True)
        if res_sy.returncode != 0:
            if explicit_requested:
                raise RuntimeError(f"Sylph profiling failed (rc={res_sy.returncode}): {res_sy.stderr.strip()}")
            resolved = _bundled_markers_ref()
        elif out_tsv.is_file() and out_tsv.stat().st_size > 0:
            sdf = pd.read_csv(out_tsv, sep="\t")
            if not sdf.empty and "Contig_name" in sdf.columns and "Sample_file" in sdf.columns:
                sdf["sample_id"] = sdf["Sample_file"].map(lambda v: path_to_sid.get(str(v), path_to_sid.get(Path(str(v)).name, str(v))))
                piv = sdf.pivot_table(index="Contig_name", columns="sample_id", values="Taxonomic_abundance", aggfunc="sum", fill_value=0.0).reindex(columns=sids, fill_value=0.0)
                seq_col = "Sequence_abundance" if "Sequence_abundance" in sdf.columns else "Taxonomic_abundance"
                seq_pct = sdf.pivot_table(index="Contig_name", columns="sample_id", values=seq_col, aggfunc="sum", fill_value=0.0).reindex(columns=sids, fill_value=0.0)
                tot_reads_by_sid: dict[str, int] = {}
                for s in samples:
                    hst_c = MetaHostStatsC()
                    if s.r1.is_file() and lib.meta_deplete_host_fastq(
                        str(s.r1).encode("utf-8"),
                        str(s.r2).encode("utf-8") if s.r2 else None,
                        None,
                        None,
                        None,
                        0,
                        0,
                        0,
                        0.0,
                        ctypes.byref(hst_c),
                    ) == 0:
                        tot_reads_by_sid[s.sample_id] = int(hst_c.total_reads)
                    else:
                        tot_reads_by_sid[s.sample_id] = 0
                tot_vec = np.array([tot_reads_by_sid.get(sid, 0) for sid in sids], dtype=float)
                cnt_df = pd.DataFrame(
                    np.maximum(np.rint((seq_pct.to_numpy(dtype=float) / 100.0) * tot_vec[None, :]), 0).astype(int),
                    index=seq_pct.index,
                    columns=sids,
                )
                return piv, cnt_df, sdf, f"{resolved.tier}:{resolved.label}"

    # 3. Marker-Normalized Single-Best-Hit Containment & ANI Profiling via C99 meta_scan_amr_baits
    if resolved.path.is_file() and resolved.path.suffix not in (".syldb", ".sylsp"):
        marker_fa = resolved.path
    else:
        resolved = _bundled_markers_ref()
        marker_fa = resolved.path

    hdr_meta = _parse_marker_headers(marker_fa)
    clade_markers: dict[str, list[tuple[str, int]]] = {}
    for gid, m_info in hdr_meta.items():
        cn0 = (
            f"{m_info['clade_name']}|{m_info['sgb_id']}"
            if (m_info["sgb_id"] and m_info["sgb_id"] not in m_info["clade_name"])
            else str(m_info["clade_name"])
        )
        clade_markers.setdefault(cn0, []).append((gid, int(m_info.get("marker_len", 1000))))

    long_rows: list[dict[str, Any]] = []
    clade_sample_abund: dict[str, dict[str, float]] = {}
    clade_sample_reads: dict[str, dict[str, int]] = {}

    for idx, s in enumerate(samples):
        if not s.r1.is_file() or s.r1.stat().st_size == 0:
            continue
        hit_tsv = work_dir / f"tax_hits_{idx}_{sanitize_identifier(s.sample_id)}.tsv"
        rc = lib.meta_scan_amr_baits(
            str(marker_fa).encode("utf-8"),
            str(s.r1).encode("utf-8"),
            str(s.r2).encode("utf-8") if s.r2 else None,
            21,
            3,
            str(hit_tsv).encode("utf-8"),
        )
        if rc != 0:
            hit_tsv.unlink(missing_ok=True)
            raise RuntimeError(f"Shotgun marker scan failed on sample {s.sample_id!r} (rc={rc})")
        if not hit_tsv.is_file():
            continue
        hdf = pd.read_csv(hit_tsv, sep="\t")
        hit_tsv.unlink(missing_ok=True)
        hdf = hdf[
            (hdf["hit_reads"] >= 1)
            & ((hdf["coverage_frac"] >= 0.20) | (hdf["covered_bases"] >= 100))
            & (hdf["est_identity"] >= 0.85)
        ].copy()
        if hdf.empty:
            continue

        marker_depth_hit: dict[str, float] = {}
        clade_ani: dict[str, float] = {}
        clade_raw_reads: dict[str, int] = {}
        clade_hit_markers: dict[str, int] = {}
        for row in hdf.itertuples(index=False):
            gid = str(row.gene_id)
            m_info = hdr_meta.get(gid, {"clade_name": gid, "ncbi_taxid": "2", "sgb_id": "", "marker_len": int(row.gene_len)})
            cname = str(m_info["clade_name"])
            if m_info["sgb_id"] and m_info["sgb_id"] not in cname:
                cname = f"{cname}|{m_info['sgb_id']}"
            marker_depth_hit[gid] = float(row.mean_depth)
            clade_ani[cname] = max(clade_ani.get(cname, 0.0), 100.0 * float(row.est_identity))
            clade_raw_reads[cname] = clade_raw_reads.get(cname, 0) + int(row.hit_reads)
            clade_hit_markers[cname] = clade_hit_markers.get(cname, 0) + 1

        # MetaPhlAn-style species normalization:
        #   (a) require >= min_marker_breadth (default 20%) of species markers hit (and >= min(3, total_m))
        #   (b) compute 10%-90% trimmed-mean per-marker depth across ALL markers of that species in the panel
        clade_depths: dict[str, float] = {}
        for cname, n_hit_m in clade_hit_markers.items():
            m_list = clade_markers.get(cname, [])
            total_m = max(1, len(m_list))
            min_req_m = max(min(3, total_m), int(math.ceil(float(min_marker_breadth) * total_m)))
            if n_hit_m < min_req_m:
                continue
            all_d = np.sort(np.array([marker_depth_hit.get(gid, 0.0) for gid, _ in m_list], dtype=float))
            lo = int(0.10 * total_m)
            hi = max(lo + 1, int(math.ceil(0.90 * total_m)))
            trimmed_d = float(np.mean(all_d[lo:hi]))
            if trimmed_d <= 0.0:
                trimmed_d = float(np.mean(all_d))
            if trimmed_d > 0.0:
                clade_depths[cname] = trimmed_d

        if not clade_depths:
            continue

        tot_depth = max(sum(clade_depths.values()), 1e-9)
        tot_raw_reads = sum(clade_raw_reads.get(cn, 0) for cn in clade_depths)
        for cname, dval in sorted(clade_depths.items(), key=lambda kv: -kv[1]):
            rel_frac = dval / tot_depth
            rel_pct = 100.0 * rel_frac
            norm_reads = max(1, int(round(rel_frac * tot_raw_reads))) if tot_raw_reads > 0 else 1
            clade_sample_abund.setdefault(cname, {})[s.sample_id] = round(rel_pct, 5)
            clade_sample_reads.setdefault(cname, {})[s.sample_id] = norm_reads
            long_rows.append(
                {
                    "sample_id": s.sample_id,
                    "clade_name": cname,
                    "Taxonomic_abundance": round(rel_pct, 5),
                    "Sequence_abundance": round(rel_pct, 5),
                    "Adjusted_ANI": round(clade_ani[cname], 3),
                    "Eff_cov": round(dval, 4),
                    "hit_reads": norm_reads,
                    "raw_marker_reads": int(clade_raw_reads[cname]),
                    "markers_hit": int(clade_hit_markers[cname]),
                    "markers_total": int(len(clade_markers.get(cname, []))),
                }
            )

    if clade_sample_abund:
        abund_df = pd.DataFrame.from_dict(clade_sample_abund, orient="index").reindex(columns=sids, fill_value=0.0).fillna(0.0)
        reads_df = pd.DataFrame.from_dict(clade_sample_reads, orient="index").reindex(columns=sids, fill_value=0).fillna(0).astype(int)
    else:
        abund_df = pd.DataFrame(0.0, index=["Unclassified"], columns=sids)
        reads_df = pd.DataFrame(0, index=["Unclassified"], columns=sids)

    return abund_df, reads_df, pd.DataFrame(long_rows), f"{resolved.tier}:{resolved.label}"


# ---------------------------------------------------------------------------
# Stage B3: Conserved Marker-Gene Category & Gene-Family Profiling (CPM)
# ---------------------------------------------------------------------------

def profile_shotgun_pathways(
    samples: list[SampleReadInput],
    work_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify conserved marker-gene category abundance (`marker_gene_category_cpm`) and gene-family RPK/CPM across shotgun samples."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)
    func_ref = resolve_amr_vf_db(None, panel="functional")
    sids = [s.sample_id for s in samples]
    empty_cat = pd.DataFrame(columns=["category_id", "category_name", "metric", *sids])
    empty_gf = pd.DataFrame(columns=["gene_family", "category_id", *sids])
    if not func_ref.path.is_file() or func_ref.path.stat().st_size < 100:
        return empty_cat, empty_gf

    hdr_map: dict[str, tuple[str, str, str]] = {}
    with open_text_any(func_ref.path) as fh:
        for ln in fh:
            if ln.startswith(">"):
                raw = ln[1:].strip().split()[0]
                parts = raw.split("|")
                gfam = parts[0].split("_")[0]
                cat_id = parts[1] if len(parts) > 1 else "CAT_UNCLASSIFIED"
                cat_name = parts[2] if len(parts) > 2 else cat_id
                hdr_map[raw] = (gfam, cat_id, cat_name)

    gfam_rpk: dict[str, dict[str, float]] = {}
    gfam_to_cat: dict[str, tuple[str, str]] = {}
    cat_rpk: dict[str, dict[str, float]] = {}
    cat_names: dict[str, str] = {}

    for idx, s in enumerate(samples):
        if not s.r1.is_file() or s.r1.stat().st_size == 0:
            continue
        tsv_p = work_dir / f"func_{idx}_{sanitize_identifier(s.sample_id)}.tsv"
        rc = lib.meta_scan_amr_baits(
            str(func_ref.path).encode("utf-8"),
            str(s.r1).encode("utf-8"),
            str(s.r2).encode("utf-8") if s.r2 else None,
            21,
            3,
            str(tsv_p).encode("utf-8"),
        )
        if rc != 0:
            tsv_p.unlink(missing_ok=True)
            raise RuntimeError(f"Marker-gene category bait scan failed on sample {s.sample_id!r} (rc={rc})")
        if not tsv_p.is_file():
            continue
        df = pd.read_csv(tsv_p, sep="\t")
        tsv_p.unlink(missing_ok=True)
        for row in df.itertuples(index=False):
            if int(row.hit_reads) < 1 or float(row.covered_bases) < 60:
                continue
            gfam, cat_id, cat_name = hdr_map.get(str(row.gene_id), (str(row.gene_id), "CAT_CORE", "Conserved_housekeeping"))
            rpk = float(row.hit_reads) / max(0.1, float(row.gene_len) / 1000.0)
            gfam_to_cat[gfam] = (cat_id, cat_name)
            cat_names[cat_id] = cat_name
            gfam_rpk.setdefault(gfam, {})[s.sample_id] = gfam_rpk.get(gfam, {}).get(s.sample_id, 0.0) + rpk
            cat_rpk.setdefault(cat_id, {})[s.sample_id] = cat_rpk.get(cat_id, {}).get(s.sample_id, 0.0) + rpk

    if not cat_rpk:
        return empty_cat, empty_gf

    cat_mat = pd.DataFrame.from_dict(cat_rpk, orient="index").reindex(columns=sids, fill_value=0.0).fillna(0.0)
    col_tot = cat_mat.sum(axis=0).replace(0.0, 1.0)
    cat_cpm = (cat_mat.div(col_tot, axis=1) * 1_000_000.0).round(3)
    cat_cpm.insert(0, "metric", "marker_gene_category_cpm")
    cat_cpm.insert(0, "category_name", [cat_names.get(cid, cid) for cid in cat_cpm.index])
    cat_cpm = cat_cpm.reset_index(names="category_id")

    gf_mat = pd.DataFrame.from_dict(gfam_rpk, orient="index").reindex(columns=sids, fill_value=0.0).fillna(0.0)
    gf_tot = gf_mat.sum(axis=0).replace(0.0, 1.0)
    gf_cpm = (gf_mat.div(gf_tot, axis=1) * 1_000_000.0).round(3)
    gf_cpm.insert(0, "category_id", [gfam_to_cat.get(g, ("CAT_CORE", ""))[0] for g in gf_cpm.index])
    gf_cpm = gf_cpm.reset_index(names="gene_family")

    return cat_cpm, gf_cpm


# ---------------------------------------------------------------------------
# Stage B4: Single-Best-Allele Colored AMR & VF Profiling + ARO Harmonization
# ---------------------------------------------------------------------------

def profile_amr_and_vf(
    samples: list[SampleReadInput],
    work_dir: Path,
    *,
    explicit_amr_fa: str | Path | None = None,
    min_coverage_frac: float = 0.60,
    min_identity: float = 0.80,
) -> pd.DataFrame:
    """Detect AMR and Virulence Factor genes from shotgun reads via single-best-allele 27-mer baiting + breadth/identity gates."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)

    panels = [
        ("amr", resolve_amr_vf_db(explicit_amr_fa, panel="amr")),
        ("vfdb", resolve_amr_vf_db(None, panel="vfdb")),
    ]

    all_hits: list[dict[str, Any]] = []
    for panel_name, ref in panels:
        if not ref.path.is_file():
            continue
        hdr_map: dict[str, dict[str, str]] = {}
        with open_text_any(ref.path) as fh:
            for ln in fh:
                if ln.startswith(">"):
                    raw_id = ln[1:].strip().split()[0]
                    parts = raw_id.split("|")
                    hdr_map[raw_id] = {
                        "gene_symbol": parts[0],
                        "aro_id": parts[1] if len(parts) > 1 else "ARO:3000000",
                        "drug_class": parts[2] if len(parts) > 2 else panel_name,
                        "mechanism": parts[3] if len(parts) > 3 else panel_name,
                    }

        for idx, s in enumerate(samples):
            if not s.r1.is_file() or s.r1.stat().st_size == 0:
                continue
            tsv_p = work_dir / f"{panel_name}_{idx}_{sanitize_identifier(s.sample_id)}.tsv"
            rc = lib.meta_scan_amr_baits(
                str(ref.path).encode("utf-8"),
                str(s.r1).encode("utf-8"),
                str(s.r2).encode("utf-8") if s.r2 else None,
                27,
                3,
                str(tsv_p).encode("utf-8"),
            )
            if rc != 0:
                tsv_p.unlink(missing_ok=True)
                raise RuntimeError(f"AMR/VF bait scan failed on sample {s.sample_id!r} (rc={rc})")
            if not tsv_p.is_file():
                continue
            df = pd.read_csv(tsv_p, sep="\t")
            tsv_p.unlink(missing_ok=True)
            for row in df.itertuples(index=False):
                # Require BOTH gene breadth coverage >= min_coverage_frac AND alignment/k-mer identity >= min_identity!
                if int(row.hit_reads) < 2:
                    continue
                if float(row.coverage_frac) < float(min_coverage_frac):
                    continue
                if float(row.est_identity) < float(min_identity):
                    continue
                info = hdr_map.get(
                    str(row.gene_id),
                    {"gene_symbol": str(row.gene_id), "aro_id": "ARO:3000000", "drug_class": panel_name, "mechanism": panel_name},
                )
                all_hits.append(
                    {
                        "sample_id": s.sample_id,
                        "panel": panel_name,
                        "gene_id": info["gene_symbol"],
                        "aro_id": info["aro_id"],
                        "drug_class": info["drug_class"],
                        "mechanism": info["mechanism"],
                        "gene_len": int(row.gene_len),
                        "hit_reads": int(row.hit_reads),
                        "covered_bases": int(row.covered_bases),
                        "coverage_pct": round(100.0 * float(row.coverage_frac), 2),
                        "mean_depth": round(float(row.mean_depth), 3),
                        "identity_pct": round(100.0 * float(row.est_identity), 2),
                    }
                )

    if not all_hits:
        return pd.DataFrame(
            columns=["sample_id", "panel", "gene_id", "aro_id", "drug_class", "mechanism", "gene_len", "hit_reads", "covered_bases", "coverage_pct", "mean_depth", "identity_pct"]
        )
    return pd.DataFrame(all_hits)


# ---------------------------------------------------------------------------
# Stage B5: Zero-SAM/Zero-BAM Piped SameStr-style Shared-Strain Allele Comparison
# ---------------------------------------------------------------------------

def detect_shared_strains(
    samples: list[SampleReadInput],
    work_dir: Path,
    *,
    marker_fasta: Path | None = None,
    min_ident: float = 0.95,
    min_alen: int = 50,
    min_bq: int = 20,
    min_mapq: int = 5,
    min_pos_cov: int = 2,
    min_var_cov: int = 2,
    min_var_frac: float = 0.05,
    min_overlap_bp: int = 200,
    min_similarity: float = 0.999,
    threads: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pipe minimap2 SAM directly into C99 meta_depth_stream --strain-pileup (0 B SAM and 0 B BAM on disk!)."""
    events_cols = ["sample_a", "sample_b", "clade", "similarity", "overlap_bp", "resolution", "sufficient_overlap", "shared", "event"]
    if len(samples) < 2:
        return pd.DataFrame(columns=events_cols), pd.DataFrame()

    mm2 = shutil.which("minimap2")
    if not mm2:
        return pd.DataFrame(columns=events_cols), pd.DataFrame()

    stream_bin = compile_meta_depth_stream_bin()
    work_dir.mkdir(parents=True, exist_ok=True)
    m_fa = marker_fasta if (marker_fasta and marker_fasta.is_file()) else (DATA_DIR / "shotgun_species_markers.fasta.gz")
    if not m_fa.is_file():
        return pd.DataFrame(columns=events_cols), pd.DataFrame()

    plain_m = work_dir / "strain_markers.fa"
    contig_to_clade: dict[str, str] = {}
    with open_text_any(m_fa) as fi, open(plain_m, "w", encoding="utf-8") as fo:
        for ln in fi:
            if ln.startswith(">"):
                raw = ln[1:].strip().split()[0]
                parts = raw.split("|")
                sgb = parts[3] if len(parts) >= 4 and parts[3] else (parts[1] if len(parts) >= 2 else raw)
                contig_to_clade[raw] = sgb
                fo.write(f">{raw}\n")
            else:
                fo.write(ln)

    sample_alleles: dict[str, dict[str, dict[tuple[str, int], tuple[int, int]]]] = {}
    snv_stat_rows: list[dict[str, Any]] = []

    for idx, s in enumerate(samples):
        if not s.r1.is_file() or s.r1.stat().st_size == 0:
            continue
        pile_tsv = work_dir / f"pile_{idx}_{sanitize_identifier(s.sample_id)}.tsv"
        aln_err_log = work_dir / f"mm2_strain_{idx}.log"

        aln_cmd = [mm2, "-a", "-x", "sr", "-t", str(max(1, threads)), "--secondary=no", str(plain_m), str(s.r1)]
        if s.r2 and s.r2.is_file():
            aln_cmd.append(str(s.r2))
        pile_cmd = [
            str(stream_bin),
            "--strain-pileup",
            str(plain_m),
            str(pile_tsv),
            "-",
            f"{float(min_ident):.4f}",
            str(int(min_alen)),
            str(int(min_bq)),
            str(max(0, int(min_mapq))),
        ]

        with open(aln_err_log, "w", encoding="utf-8") as ferr:
            p_aln = subprocess.Popen(aln_cmd, stdout=subprocess.PIPE, stderr=ferr)
            p_pile = subprocess.Popen(pile_cmd, stdin=p_aln.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            assert p_aln.stdout is not None
            p_aln.stdout.close()
            _, pile_err = p_pile.communicate()
            rc_aln = p_aln.wait()

        aln_err_log.unlink(missing_ok=True)
        if rc_aln != 0 or p_pile.returncode != 0:
            pile_tsv.unlink(missing_ok=True)
            raise RuntimeError(
                f"Strain pileup pipeline failed on {s.sample_id} (mm2={rc_aln}, pile={p_pile.returncode}): "
                f"{pile_err.decode('utf-8', errors='replace')}"
            )

        if not pile_tsv.is_file():
            continue
        pdf = pd.read_csv(pile_tsv, sep="\t")
        pile_tsv.unlink(missing_ok=True)
        if pdf.empty:
            continue

        by_clade: dict[str, dict[tuple[str, int], tuple[int, int]]] = {}
        poly_by_clade: dict[str, int] = {}
        eff_min_pos = max(1, int(min_pos_cov))
        for row in pdf.itertuples(index=False):
            c4 = (int(row.A), int(row.C), int(row.G), int(row.T))
            tot = sum(c4)
            if tot < eff_min_pos:
                continue
            mask = 0
            n_alleles = 0
            max_i = int(np.argmax(c4))
            for b_i, cnt in enumerate(c4):
                if (cnt >= min_var_cov and cnt / float(tot) >= min_var_frac) or (tot < min_var_cov and b_i == max_i):
                    mask |= (1 << b_i)
                    n_alleles += 1
            if mask == 0:
                mask = (1 << max_i)
            clade = contig_to_clade.get(str(row.marker_id), str(row.marker_id))
            by_clade.setdefault(clade, {})[(str(row.marker_id), int(row.pos0))] = (mask, max_i)
            if n_alleles >= 2:
                poly_by_clade[clade] = poly_by_clade.get(clade, 0) + 1

        sample_alleles[s.sample_id] = by_clade
        for cld, pos_map in by_clade.items():
            snv_stat_rows.append(
                {
                    "sample_id": s.sample_id,
                    "clade": cld,
                    "covered_positions": len(pos_map),
                    "polymorphic_sites": poly_by_clade.get(cld, 0),
                }
            )

    plain_m.unlink(missing_ok=True)

    all_clades = sorted({c for sm in sample_alleles.values() for c in sm.keys()})
    sids = [s.sample_id for s in samples]
    events: list[dict[str, Any]] = []
    for cld in all_clades:
        for i in range(len(sids)):
            for j in range(i + 1, len(sids)):
                sa, sb = sids[i], sids[j]
                ma = sample_alleles.get(sa, {}).get(cld)
                mb = sample_alleles.get(sb, {}).get(cld)
                if not ma or not mb:
                    continue
                shared_keys = set(ma.keys()) & set(mb.keys())
                ov = len(shared_keys)
                if ov < min_overlap_bp:
                    continue
                agree = 0
                for k in shared_keys:
                    mask_a, maj_a = ma[k]
                    mask_b, maj_b = mb[k]
                    mono_a = (mask_a & (mask_a - 1)) == 0
                    mono_b = (mask_b & (mask_b - 1)) == 0
                    if mono_a or mono_b:
                        if (mask_a & mask_b) != 0:
                            agree += 1
                    elif maj_a == maj_b:
                        agree += 1
                sim = agree / float(ov)
                is_shared = bool(sim >= min_similarity)
                events.append(
                    {
                        "sample_a": sa,
                        "sample_b": sb,
                        "clade": cld,
                        "similarity": round(sim, 6),
                        "overlap_bp": ov,
                        "resolution": "strain-level" if ov >= 1000 else "marker-snv",
                        "sufficient_overlap": True,
                        "shared": is_shared,
                        "event": "shared_strain" if is_shared else "distinct_strain",
                    }
                )

    return pd.DataFrame(events, columns=events_cols), pd.DataFrame(snv_stat_rows)
