"""Unified Galaxy and CLI orchestrator for Focaloop MetaLoop."""

from __future__ import annotations

import ctypes
import gzip
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .. import __version__
from ..archive import pack_state
from ..engine import STATE_META, write_json
from ..hooks import HypothesisLedger
from ..state import FocaloopStateStore
from .amplicon import (
    agglomerate_by_rank,
    build_amplicon_phylogeny,
    classify_sequences_8mer_nb,
    compute_diversity_suite,
    demux_emp_multiplexed,
    denoise_amplicon_cohort,
    load_taxonomy_reference_table,
    pack_qza_demux_archive,
    permanova_test,
    quantify_holdout_reads_on_asvs,
    run_decontam_prevalence,
    run_maaslin3_models,
    run_mmuphin_batch_adjust,
)
from .db_resolver import resolve_amplicon_taxonomy_db
from .io_ingest import (
    SampleReadInput,
    clean_sample_id,
    deduplicate_identifiers,
    extract_qza_demux_reads,
    merge_otu_table_collection,
    open_text_any,
    read_feature_table_any,
    read_sample_metadata_tsv,
    resolve_sra_accession_list,
    sanitize_identifier,
    sniff_file_kind,
)
from .mag import (
    annotate_mag_and_gene_catalog,
    assemble_metagenome_unit,
    classify_mags_gtdb_ncbi,
    compute_coverm_relative_abundance,
    dereplicate_mags_skani,
    ensemble_bin_and_refine,
    evaluate_amber_biobox,
    stream_jgi_depth_matrix,
)
from .native import MetaSensorConfigC, MetaSensorReportC, load_meta_core
from .report_html import render_metaloop_report
from .shotgun import (
    deplete_host_cohort,
    detect_shared_strains,
    profile_amr_and_vf,
    profile_shotgun_pathways,
    profile_shotgun_taxonomy,
)

MODALITY_NAMES = {0: "amplicon", 1: "shotgun", 2: "mag"}
CHEM_NAMES = {0: "illumina", 1: "hifi", 2: "ont_hq", 3: "ont_legacy", 4: "fasta"}


def _sense_first_sample(r1: Path, r2: Path | None = None) -> dict[str, Any]:
    lib, _ = load_meta_core()
    cfg = MetaSensorConfigC(max_reads=25000, seed=42, host_syncmers=None, n_host_syncmers=0)
    rep = MetaSensorReportC()
    rc = lib.meta_sense_fastq(
        str(r1).encode("utf-8"),
        str(r2).encode("utf-8") if r2 else None,
        ctypes.byref(cfg),
        ctypes.byref(rep),
    )
    if rc != 0:
        return {"modality": "shotgun", "chemistry": "illumina", "reads_sampled": 0}
    return {
        "modality": MODALITY_NAMES.get(int(rep.modality), "shotgun"),
        "chemistry": CHEM_NAMES.get(int(rep.chemistry), "illumina"),
        "reads_sampled": int(rep.reads_sampled),
        "mean_len": round(float(rep.mean_len), 1),
        "median_len": round(float(rep.median_len), 1),
        "mean_phred": round(float(rep.mean_phred), 2),
        "entropy_5p": round(float(rep.entropy_5p), 3),
        "primer_match_frac": round(float(rep.primer_match_frac), 4),
        "unique_syncmer_ratio": round(float(rep.unique_syncmer_ratio), 4),
        "rrna_hit_frac": round(float(rep.rrna_hit_frac), 4),
    }


def _collect_samples(
    *,
    reads: Sequence[str | Path] | None = None,
    reads_r1: Sequence[str | Path] | None = None,
    reads_r2: Sequence[str | Path] | None = None,
    read_ids: Sequence[str] | None = None,
    single_read_ids: Sequence[str] | None = None,
    sra_accession_list: str | Path | None = None,
    manifest_path: str | Path | None = None,
    demux_qza: str | Path | None = None,
    mux_r1: str | Path | None = None,
    mux_r2: str | Path | None = None,
    barcodes_fq: str | Path | None = None,
    barcode_col: str = "barcode-sequence",
    revcomp_barcodes: bool | None = None,
    max_barcode_mismatches: int = 1,
    include_empty_demux: bool = False,
    out_demux_qza: str | Path | None = None,
    disallow_local_manifest_paths: bool = False,
    work_dir: Path,
) -> tuple[list[SampleReadInput], pd.DataFrame | None, dict[str, Any]]:
    meta_df = read_sample_metadata_tsv(manifest_path) if (manifest_path and Path(manifest_path).is_file()) else None
    demux_info: dict[str, Any] = {}

    if barcodes_fq and mux_r1 and meta_df is not None:
        samples, demux_info = demux_emp_multiplexed(
            Path(barcodes_fq),
            Path(mux_r1),
            Path(mux_r2) if mux_r2 else None,
            meta_df,
            barcode_col,
            work_dir / "emp_demux",
            revcomp_barcodes=revcomp_barcodes,
            max_mismatches=max_barcode_mismatches,
            include_empty_samples=include_empty_demux,
        )
        if out_demux_qza:
            pack_qza_demux_archive(samples, Path(out_demux_qza), paired=bool(mux_r2))
        return samples, meta_df, demux_info

    if demux_qza and Path(demux_qza).is_file():
        samples = extract_qza_demux_reads(demux_qza, work_dir / "qza_demux")
        return samples, meta_df, demux_info

    samples: list[SampleReadInput] = []
    if sra_accession_list and Path(sra_accession_list).is_file():
        pe_sra, se_sra = resolve_sra_accession_list(sra_accession_list, work_dir / "sra_ingest")
        samples.extend(pe_sra)
        samples.extend(se_sra)

    if reads_r1 and reads_r2:
        if len(reads_r1) != len(reads_r2):
            raise ValueError(f"Mismatched --reads-r1 ({len(reads_r1)}) and --reads-r2 ({len(reads_r2)}) lengths")
        for idx, (p1, p2) in enumerate(zip(reads_r1, reads_r2)):
            sid = clean_sample_id(read_ids[idx]) if (read_ids and idx < len(read_ids)) else clean_sample_id(str(p1))
            grp = str(meta_df.loc[sid].iloc[1]) if (meta_df is not None and sid in meta_df.index and meta_df.shape[1] > 1) else "cohort"
            samples.append(SampleReadInput(sample_id=sid, r1=Path(p1), r2=Path(p2), group=grp))

    if reads:
        if not samples and len(reads) == 1 and sniff_file_kind(reads[0]) == "qza":
            samples = extract_qza_demux_reads(reads[0], work_dir / "qza_demux")
            return samples, meta_df, demux_info

        offset = len(samples)
        raw_ids: list[str] = []
        for i, p in enumerate(reads):
            if single_read_ids and i < len(single_read_ids):
                raw_ids.append(single_read_ids[i])
            elif read_ids and (offset + i) < len(read_ids):
                raw_ids.append(read_ids[offset + i])
            else:
                raw_ids.append(Path(p).name)

        if not samples:
            r1_map: dict[str, Path] = {}
            r2_map: dict[str, Path] = {}
            has_pairs = any("_R2" in x or "_reverse" in x.lower() for x in raw_ids)
            if has_pairs and len(reads) % 2 == 0:
                for p, rid in zip(reads, raw_ids):
                    sid = clean_sample_id(rid.split("_L001_")[0] if "_L001_" in rid else rid)
                    if "_R2" in rid or "_reverse" in rid.lower():
                        r2_map[sid] = Path(p)
                    else:
                        r1_map[sid] = Path(p)
                if r1_map and set(r1_map.keys()) == set(r2_map.keys()):
                    for sid in r1_map:
                        grp = str(meta_df.loc[sid].iloc[1]) if (meta_df is not None and sid in meta_df.index and meta_df.shape[1] > 1) else "cohort"
                        samples.append(SampleReadInput(sample_id=sid, r1=r1_map[sid], r2=r2_map[sid], group=grp))
                    dedup = deduplicate_identifiers([s.sample_id for s in samples])
                    for s_obj, d_id in zip(samples, dedup):
                        s_obj.sample_id = d_id
                    if out_demux_qza:
                        pack_qza_demux_archive(samples, Path(out_demux_qza), paired=True)
                    return samples, meta_df, demux_info

        for idx, p in enumerate(reads):
            sid = clean_sample_id(raw_ids[idx])
            grp = str(meta_df.loc[sid].iloc[1]) if (meta_df is not None and sid in meta_df.index and meta_df.shape[1] > 1) else "cohort"
            samples.append(SampleReadInput(sample_id=sid, r1=Path(p), group=grp))

    if samples:
        dedup = deduplicate_identifiers([s.sample_id for s in samples])
        for s_obj, d_id in zip(samples, dedup):
            s_obj.sample_id = d_id
        if out_demux_qza:
            pack_qza_demux_archive(samples, Path(out_demux_qza), paired=any(s.r2 is not None for s in samples))
        return samples, meta_df, demux_info

    # Local manifest path resolution (strictly blocked when --disallow-local-manifest-paths is active)
    if meta_df is not None and not meta_df.empty:
        cols_low = {c.lower(): c for c in meta_df.columns}
        r1_c = next((cols_low[k] for k in ("r1", "forward", "run_or_url", "filepath") if k in cols_low), None)
        r2_c = next((cols_low[k] for k in ("r2", "reverse") if k in cols_low), None)
        grp_c = next((cols_low[k] for k in ("condition", "group", "site", "valley", "treatment") if k in cols_low), None)
        if r1_c:
            if disallow_local_manifest_paths:
                raise PermissionError(
                    f"Manifest column {r1_c!r} references filesystem paths, which is disallowed under --disallow-local-manifest-paths"
                )
            mdir = Path(manifest_path).parent if manifest_path else Path(".")
            for sid, row in meta_df.iterrows():
                v1 = str(row[r1_c]).strip()
                if not v1:
                    continue
                p1 = Path(v1) if Path(v1).is_file() else (mdir / v1)
                if not p1.is_file():
                    continue
                p2 = None
                if r2_c and str(row[r2_c]).strip():
                    v2 = str(row[r2_c]).strip()
                    cand2 = Path(v2) if Path(v2).is_file() else (mdir / v2)
                    if cand2.is_file():
                        p2 = cand2
                grp = sanitize_identifier(str(row[grp_c]), default="cohort") if grp_c else "cohort"
                samples.append(SampleReadInput(sample_id=sanitize_identifier(str(sid)), r1=p1, r2=p2, group=grp))
            if samples:
                dedup = deduplicate_identifiers([s.sample_id for s in samples])
                for s_obj, d_id in zip(samples, dedup):
                    s_obj.sample_id = d_id

    return samples, meta_df, demux_info


def _split_fastq_cohort_holdout(
    samples: list[SampleReadInput],
    split_dir: Path,
    holdout_per_mille: int = 100,
    seed: int = 42,
) -> tuple[list[SampleReadInput], list[SampleReadInput]]:
    """Deterministically partition raw FASTQ reads into 90% discovery and 10% holdout BEFORE any downstream step."""
    lib, _ = load_meta_core()
    split_dir.mkdir(parents=True, exist_ok=True)
    disc_list: list[SampleReadInput] = []
    hold_list: list[SampleReadInput] = []

    for idx, s in enumerate(samples):
        if not s.r1.is_file() or s.r1.stat().st_size == 0:
            disc_list.append(s)
            empty_fq = split_dir / f"empty_hold_{idx}.fastq.gz"
            empty_fq.write_bytes(b"")
            hold_list.append(SampleReadInput(sample_id=s.sample_id, r1=empty_fq, r2=None, group=s.group))
            continue

        safe_s = f"{idx}_{sanitize_identifier(s.sample_id)}"
        d_r1 = split_dir / f"{safe_s}_disc_R1.fastq.gz"
        d_r2 = (split_dir / f"{safe_s}_disc_R2.fastq.gz") if s.r2 else None
        h_r1 = split_dir / f"{safe_s}_hold_R1.fastq.gz"
        h_r2 = (split_dir / f"{safe_s}_hold_R2.fastq.gz") if s.r2 else None

        n_disc = ctypes.c_uint64()
        n_hold = ctypes.c_uint64()
        rc = lib.meta_split_fastq_holdout(
            str(s.r1).encode("utf-8"),
            str(s.r2).encode("utf-8") if s.r2 else None,
            str(d_r1).encode("utf-8"),
            str(d_r2).encode("utf-8") if d_r2 else None,
            str(h_r1).encode("utf-8"),
            str(h_r2).encode("utf-8") if h_r2 else None,
            int(holdout_per_mille),
            int(seed + idx),
            ctypes.byref(n_disc),
            ctypes.byref(n_hold),
        )
        if rc == 0 and int(n_disc.value) > 0:
            disc_list.append(SampleReadInput(sample_id=s.sample_id, r1=d_r1, r2=d_r2, long_read=s.long_read, group=s.group))
            hold_list.append(SampleReadInput(sample_id=s.sample_id, r1=h_r1, r2=h_r2, long_read=None, group=s.group))
        else:
            # Ultra-tiny (<2 read) input edge case: keep original in discovery and empty holdout
            disc_list.append(s)
            h_r1.write_bytes(b"")
            hold_list.append(SampleReadInput(sample_id=s.sample_id, r1=h_r1, r2=None, group=s.group))

    return disc_list, hold_list


def _split_precomputed_counts_holdout(counts_df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically split raw precomputed integer counts (when no raw FASTQs exist) prior to decontam/MMUPHin/MaAsLin3."""
    rng = np.random.default_rng(seed)
    mat = np.maximum(np.rint(counts_df.to_numpy(dtype=float)), 0).astype(np.int64)
    hold = rng.binomial(mat, 0.10)
    disc = mat - hold
    return (
        pd.DataFrame(disc, index=counts_df.index, columns=counts_df.columns),
        pd.DataFrame(hold, index=counts_df.index, columns=counts_df.columns),
    )


def _align_metadata_to_sample_ids(meta_df: pd.DataFrame | None, sample_cols: Sequence[str]) -> pd.DataFrame | None:
    """Align QIIME2 / Qiita sample metadata when feature tables prepend a numeric Qiita study prefix (<study_id>.<sample_name>)."""
    if meta_df is None or meta_df.empty or not sample_cols:
        return meta_df
    direct_hits = sum(1 for c in sample_cols if str(c) in meta_df.index)
    if direct_hits >= max(1, len(sample_cols) // 2):
        return meta_df
    stripped_map = {str(c): re.sub(r"^[0-9]+\.", "", str(c)) for c in sample_cols}
    strip_hits = sum(1 for s_val in stripped_map.values() if s_val in meta_df.index)
    if strip_hits > direct_hits and strip_hits >= max(1, len(sample_cols) // 2):
        rows = []
        for col_id, base_id in stripped_map.items():
            if base_id in meta_df.index:
                r = meta_df.loc[base_id].copy()
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[0].copy()
                r["sample_id"] = col_id
                r.name = col_id
                rows.append(r)
        if rows:
            return pd.DataFrame(rows)
    return meta_df


def _record_initial_ledger_query(
    store: FocaloopStateStore,
    disc_counts: pd.DataFrame,
    hold_counts: pd.DataFrame,
    meta_df: pd.DataFrame | None,
    formula: str,
    reference_levels: str,
    contrast: str,
) -> dict[str, Any] | None:
    """Evaluate and persist primary q0001 hypothesis into HypothesisLedger using independent discovery and holdout counts."""
    ledger = HypothesisLedger.from_store(store, alpha_budget=0.05)
    if meta_df is None or meta_df.empty or (not formula and not contrast):
        return None
    if disc_counts.empty or disc_counts.shape[1] < 3:
        return None

    d_all, _ = run_maaslin3_models(
        disc_counts, meta_df, formula=formula, reference_levels=reference_levels, max_qval=1.0
    )
    if d_all.empty:
        return None

    h_all, _ = (
        run_maaslin3_models(hold_counts, meta_df, formula=formula, reference_levels=reference_levels, max_qval=1.0)
        if (not hold_counts.empty and hold_counts.to_numpy(dtype=float).sum() > 0)
        else (pd.DataFrame(), pd.DataFrame())
    )

    top_r = d_all.iloc[0]
    f_name = str(top_r["feature"])
    m_kind = str(top_r.get("model", "abundance"))
    d_est = float(top_r["coef"])
    d_p = float(top_r["pval_individual"])

    h_match = (
        h_all[(h_all["feature"].astype(str) == f_name) & (h_all.get("model", "abundance") == m_kind)]
        if not h_all.empty
        else pd.DataFrame()
    )
    if not h_match.empty and np.isfinite(float(h_match.iloc[0]["pval_individual"])):
        h_est = float(h_match.iloc[0]["coef"])
        h_p = float(h_match.iloc[0]["pval_individual"])
    else:
        h_est = 0.0
        h_p = 1.0

    spec = f"meta_assoc({contrast or formula}:{f_name})"
    qv = ledger.evaluate_query("q0001", "metaloop_init", spec, d_est, d_p, h_est, h_p, store=store)
    return qv.__dict__


def run_metaloop_galaxy(
    *,
    mode: str = "auto",  # "auto" | "amplicon" | "shotgun" | "mag"
    reads: Sequence[str | Path] | None = None,
    reads_r1: Sequence[str | Path] | None = None,
    reads_r2: Sequence[str | Path] | None = None,
    read_ids: Sequence[str] | None = None,
    single_read_ids: Sequence[str] | None = None,
    sra_accession_list: str | Path | None = None,
    long_reads: Sequence[str | Path] | None = None,
    long_read_ids: Sequence[str] | None = None,
    manifest_path: str | Path | None = None,
    disallow_local_manifest_paths: bool = False,
    feature_table_path: str | Path | None = None,
    otu_tables: Sequence[str | Path] | None = None,
    otu_table_ids: Sequence[str] | None = None,
    rep_seqs_path: str | Path | None = None,
    tree_in_path: str | Path | None = None,
    demux_qza: str | Path | None = None,
    mux_r1: str | Path | None = None,
    mux_r2: str | Path | None = None,
    barcodes_fq: str | Path | None = None,
    barcode_col: str = "barcode-sequence",
    revcomp_barcodes: bool | None = None,
    max_barcode_mismatches: int = 1,
    include_empty_demux: bool = False,
    out_demux_qza: str | Path | None = None,
    assemblies: Sequence[str | Path] | None = None,
    assembly_ids: Sequence[str] | None = None,
    biobox_path: str | Path | None = None,
    host_fasta: str | Path | None = None,
    host_dbkey: str = "",
    host_ncbi_accession: str | None = None,
    taxonomy_db: str | Path | None = None,
    taxonomy_loc_key: str = "",
    marker_type: str = "ssu",
    amr_db: str | Path | None = None,
    # Amplicon parameters
    trim_left_f: int = 0,
    trim_left_r: int = 0,
    trunc_len_f: int = 0,
    trunc_len_r: int = 0,
    fwd_primer: str = "",
    rev_primer: str = "",
    sampling_depth: int | None = None,
    beta_group_col: str = "",
    neg_control_col: str = "",
    pos_control_col: str = "",
    decontam_threshold: float = 0.1,
    batch_col: str = "",
    formula: str = "",
    reference_levels: str = "",
    contrast: str = "",
    agglom_rank: str = "",
    maaslin_normalization: str = "TSS",
    maaslin_transform: str = "LOG",
    max_qval: float = 0.25,
    # Shotgun / Strain parameters
    run_strain_sharing: bool = True,
    min_strain_overlap: int = 200,
    min_strain_similarity: float = 0.999,
    # MAG parameters
    assembler: str = "megahit",
    group_col: str = "",
    binning_strategy: str = "single",  # "single" | "multi" | "both"
    min_contig_len: int = 200,
    min_mag_completeness: float = 40.0,
    max_mag_contamination: float = 10.0,
    contamination_weight: float = 2.0,
    ani_threshold: float = 0.95,
    build_gene_catalog: bool = False,
    # Outputs & state
    out_abundance: str | Path | None = None,
    out_taxonomy: str | Path | None = None,
    out_assoc: str | Path | None = None,
    out_pathways: str | Path | None = None,
    out_amr: str | Path | None = None,
    out_mag_summary: str | Path | None = None,
    out_gene_catalog: str | Path | None = None,
    out_host_depleted_dir: str | Path | None = None,
    out_mags_dir: str | Path | None = None,
    out_tree: str | Path | None = None,
    out_report: str | Path,
    state_dir: str | Path,
    state_archive: str | Path | None = None,
    threads: int = 4,
) -> dict[str, Any]:
    """Execute Focaloop MetaLoop across amplicon, shotgun, or mag modes and emit a queryable state archive."""
    t0 = time.time()
    sdir = Path(state_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    tmp_parent = (
        Path(os.environ["TMPDIR"])
        if (os.environ.get("TMPDIR") and Path(os.environ["TMPDIR"]).is_dir())
        else sdir.resolve().parent
    )
    work_dir = Path(tempfile.mkdtemp(prefix=".metaloop_work_", dir=str(tmp_parent)))

    try:
        samples, meta_df, demux_info = _collect_samples(
            reads=reads,
            reads_r1=reads_r1,
            reads_r2=reads_r2,
            read_ids=read_ids,
            single_read_ids=single_read_ids,
            sra_accession_list=sra_accession_list,
            manifest_path=manifest_path,
            demux_qza=demux_qza,
            mux_r1=mux_r1,
            mux_r2=mux_r2,
            barcodes_fq=barcodes_fq,
            barcode_col=barcode_col,
            revcomp_barcodes=revcomp_barcodes,
            max_barcode_mismatches=max_barcode_mismatches,
            include_empty_demux=include_empty_demux,
            out_demux_qza=out_demux_qza,
            disallow_local_manifest_paths=disallow_local_manifest_paths,
            work_dir=work_dir,
        )

        # Infer contrast -> formula if formula not explicitly set
        if contrast and not formula:
            c_parts = contrast.replace("=", ":").split(":")
            if len(c_parts) == 3:
                formula = c_parts[0]
                reference_levels = f"{c_parts[0]},{c_parts[2]}"
            elif len(c_parts) == 2 and meta_df is not None:
                for col in meta_df.columns:
                    vals_s = set(meta_df[col].astype(str))
                    if c_parts[0] in vals_s and c_parts[1] in vals_s:
                        formula = col
                        reference_levels = f"{col},{c_parts[1]}"
                        break

        sensor_info: dict[str, Any] = {}
        eff_mode = mode.strip().lower()
        if eff_mode not in ("amplicon", "shotgun", "mag"):
            if feature_table_path or otu_tables:
                eff_mode = "amplicon"
            elif assemblies:
                eff_mode = "mag"
            elif samples:
                sensor_info = _sense_first_sample(samples[0].r1, samples[0].r2)
                eff_mode = str(sensor_info.get("modality", "shotgun"))
            else:
                eff_mode = "amplicon"
        elif samples:
            sensor_info = _sense_first_sample(samples[0].r1, samples[0].r2)

        abund_df = pd.DataFrame()
        disc_state_df = pd.DataFrame()
        hold_state_df = pd.DataFrame()
        full_state_df = pd.DataFrame()
        tax_df = pd.DataFrame()
        alpha_df = pd.DataFrame()
        beta_dict: dict[str, pd.DataFrame] = {}
        assoc_df = pd.DataFrame()
        pathway_df = pd.DataFrame()
        amr_df = pd.DataFrame()
        strain_df = pd.DataFrame()
        strain_hold_df = pd.DataFrame()
        mag_df = pd.DataFrame()
        quast_df = pd.DataFrame()
        tree_nwk = ""
        db_tier_label = "bundled_compact"
        extra_meta: dict[str, Any] = {"demux": demux_info}

        # ===================================================================
        # MODE 1: AMPLICON
        # ===================================================================
        if eff_mode == "amplicon":
            if otu_tables:
                bundle = merge_otu_table_collection(otu_tables, otu_table_ids)
                if meta_df is None and bundle.sample_metadata is not None:
                    meta_df = bundle.sample_metadata
                disc_raw, hold_raw = _split_precomputed_counts_holdout(bundle.counts_df)
                full_raw = bundle.counts_df.copy()
            elif feature_table_path and Path(feature_table_path).is_file():
                bundle = read_feature_table_any(
                    feature_table_path,
                    rep_seqs_path=rep_seqs_path,
                    tree_path=tree_in_path,
                    metadata_path=manifest_path,
                )
                if meta_df is None and bundle.sample_metadata is not None:
                    meta_df = bundle.sample_metadata
                disc_raw, hold_raw = _split_precomputed_counts_holdout(bundle.counts_df)
                full_raw = bundle.counts_df.copy()
            else:
                if not samples:
                    raise ValueError("Amplicon mode requires FASTQ reads, multiplexed EMP files, or a feature table")
                # Pre-discovery 90% / 10% read-level split BEFORE ASV denoising!
                if len(samples) >= 2:
                    disc_samples, hold_samples = _split_fastq_cohort_holdout(samples, work_dir / "split_amp")
                else:
                    disc_samples = samples
                    hold_samples = []

                bundle, stats_df = denoise_amplicon_cohort(
                    disc_samples,
                    work_dir / "asv_disc",
                    trim_left_f=trim_left_f,
                    trim_left_r=trim_left_r,
                    trunc_len_f=trunc_len_f,
                    trunc_len_r=trunc_len_r,
                    fwd_primer=fwd_primer,
                    rev_primer=rev_primer,
                    threads=threads,
                )
                disc_raw = bundle.counts_df
                if hold_samples and bundle.sequences:
                    hold_raw = quantify_holdout_reads_on_asvs(
                        hold_samples,
                        bundle.sequences,
                        work_dir / "asv_hold",
                        trim_left_f=trim_left_f,
                        trim_left_r=trim_left_r,
                        trunc_len_f=trunc_len_f,
                        trunc_len_r=trunc_len_r,
                        fwd_primer=fwd_primer,
                        rev_primer=rev_primer,
                    )
                else:
                    hold_raw = pd.DataFrame(0, index=disc_raw.index, columns=disc_raw.columns, dtype=np.int64)

                full_raw = disc_raw.add(hold_raw, fill_value=0).astype(np.int64)
                extra_meta["denoise_stats"] = stats_df.to_dict(orient="records")
                stats_df.to_csv(sdir / "denoise_stats.tsv", sep="\t", index=False)

            abund_df = full_raw.copy()
            disc_state_df = disc_raw.copy()
            hold_state_df = hold_raw.copy()
            meta_df = _align_metadata_to_sample_ids(meta_df, list(abund_df.columns))
            tax_df = bundle.taxonomy_df if bundle.taxonomy_df is not None else pd.DataFrame()

            # Taxonomic classification across single or multi-marker reference catalogs (ssu, lsu, its_unite, its_itsonedb)
            if tax_df.empty and bundle.sequences:
                raw_mtypes = [m.strip().lower() for m in str(marker_type or "ssu").split(",") if m.strip()]
                if not raw_mtypes or "all" in raw_mtypes:
                    mtypes = ["ssu", "lsu", "its_unite", "its_itsonedb"]
                else:
                    mtypes = []
                    for m in raw_mtypes:
                        if m == "its":
                            for sub_m in ("its_unite", "its_itsonedb"):
                                if sub_m not in mtypes:
                                    mtypes.append(sub_m)
                        elif m in ("ssu", "lsu", "its_unite", "its_itsonedb") and m not in mtypes:
                            mtypes.append(m)
                    if not mtypes:
                        mtypes = ["ssu"]

                per_marker_tax: dict[str, pd.DataFrame] = {}
                tier_labels: list[str] = []
                for m_fam in mtypes:
                    ref_db = resolve_amplicon_taxonomy_db(
                        taxonomy_db if len(mtypes) == 1 else None, taxonomy_loc_key, marker_type=m_fam
                    )
                    tier_labels.append(f"{ref_db.tier}:{ref_db.label}")
                    ref_df = load_taxonomy_reference_table(ref_db)
                    t_m = classify_sequences_8mer_nb(bundle.sequences, ref_df, threads=threads)
                    t_m.to_csv(sdir / f"taxonomy_{m_fam}.tsv", sep="\t", index_label="feature_id")
                    per_marker_tax[m_fam] = t_m

                db_tier_label = ",".join(tier_labels)
                if len(mtypes) == 1:
                    tax_df = per_marker_tax[mtypes[0]]
                else:
                    best_rows = []
                    best_idx = []
                    for fid in bundle.sequences:
                        best_m = mtypes[0]
                        best_conf = -1.0
                        best_depth = -1
                        for m_fam in mtypes:
                            t_m = per_marker_tax[m_fam]
                            if fid in t_m.index:
                                r_m = t_m.loc[fid]
                                conf_v = float(r_m.get("Confidence", 0.0))
                                depth_v = sum(
                                    1
                                    for rk_c in ("Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species")
                                    if rk_c in r_m and str(r_m[rk_c]).strip() not in ("", "Unclassified")
                                )
                                if (depth_v, conf_v) > (best_depth, best_conf):
                                    best_depth = depth_v
                                    best_conf = conf_v
                                    best_m = m_fam
                        row_d = per_marker_tax[best_m].loc[fid].to_dict()
                        row_d["Marker"] = best_m
                        best_rows.append(row_d)
                        best_idx.append(fid)
                    tax_df = pd.DataFrame(best_rows, index=best_idx)
                    extra_meta["classified_markers"] = mtypes

            # Decontamination strictly discovered on discovery partition (and applied out-of-sample to holdout)
            if meta_df is not None and (neg_control_col or pos_control_col):
                disc_clean, decontam_df = run_decontam_prevalence(
                    disc_state_df, meta_df, neg_control_col or None, pos_control_col or None, threshold=decontam_threshold
                )
                decontam_df.to_csv(sdir / "decontam_results.tsv", sep="\t", index=False)
                keep_f = [f for f in disc_clean.index if f in abund_df.index]
                keep_s = [s for s in disc_clean.columns if s in abund_df.columns]
                disc_state_df = disc_clean
                hold_state_df = hold_state_df.reindex(index=keep_f, columns=keep_s, fill_value=0)
                abund_df = abund_df.reindex(index=keep_f, columns=keep_s, fill_value=0)

            # Zero-aware MMUPHin empirical-Bayes batch shrinkage (fit separately so discovery never peeks at holdout)
            if meta_df is not None and batch_col and batch_col in meta_df.columns:
                covs = [t.strip() for t in re.split(r"[+*~]", formula) if t.strip()]
                disc_state_df = run_mmuphin_batch_adjust(disc_state_df, meta_df, batch_col, covar_cols=covs)
                if not hold_state_df.empty and hold_state_df.to_numpy(dtype=float).sum() > 0:
                    hold_state_df = run_mmuphin_batch_adjust(hold_state_df, meta_df, batch_col, covar_cols=covs)
                abund_df = run_mmuphin_batch_adjust(abund_df, meta_df, batch_col, covar_cols=covs)
                abund_df.to_csv(sdir / "mmuphin_batch_adjusted.tsv", sep="\t")

            full_state_df = abund_df.copy()

            # Midpoint-rooted phylogeny & alpha/beta diversity
            tree_nwk = bundle.tree_newick or ""
            if not tree_nwk and bundle.sequences and (out_tree is not None or sampling_depth is not None or len(bundle.sequences) <= 350):
                keep_seqs = {k: v for k, v in bundle.sequences.items() if k in abund_df.index}
                tree_nwk = build_amplicon_phylogeny(keep_seqs, work_dir / "phylo", threads=threads)

            if abund_df.shape[1] >= 1 and abund_df.shape[0] >= 1:
                div_res = compute_diversity_suite(abund_df, tree_nwk or None, sampling_depth=sampling_depth)
                alpha_df = div_res["alpha"]
                beta_dict = div_res["beta"]
                alpha_df.to_csv(sdir / "alpha_diversity.tsv", sep="\t", index=False)
                for b_name, b_df in beta_dict.items():
                    b_df.to_csv(sdir / f"beta_{b_name}.tsv", sep="\t")
                if beta_group_col and meta_df is not None and beta_group_col in meta_df.columns:
                    pm_rows = []
                    for b_name, b_df in beta_dict.items():
                        pm = permanova_test(b_df, meta_df[beta_group_col], n_perm=199)
                        pm_rows.append({"metric": b_name, **pm})
                    pd.DataFrame(pm_rows).to_csv(sdir / "permanova_results.tsv", sep="\t", index=False)

            # Two-part MaAsLin3 multivariable association (feature-level AND optional rank-agglomerated)
            if meta_df is not None and (formula or contrast):
                asv_all, asv_sig = run_maaslin3_models(
                    abund_df,
                    meta_df,
                    formula=formula,
                    reference_levels=reference_levels,
                    normalization=maaslin_normalization,
                    transform=maaslin_transform,
                    max_qval=max_qval,
                )
                asv_all.to_csv(sdir / "maaslin3_all.tsv", sep="\t", index=False)
                asv_sig.to_csv(sdir / "maaslin3_significant.tsv", sep="\t", index=False)
                assoc_df = asv_all

                if agglom_rank:
                    rank_mat = agglomerate_by_rank(abund_df, tax_df, agglom_rank)
                    rk_all, rk_sig = run_maaslin3_models(
                        rank_mat,
                        meta_df,
                        formula=formula,
                        reference_levels=reference_levels,
                        normalization=maaslin_normalization,
                        transform=maaslin_transform,
                        max_qval=max_qval,
                    )
                    rk_all.to_csv(sdir / "maaslin3_taxrank_all.tsv", sep="\t", index=False)
                    rk_sig.to_csv(sdir / "maaslin3_taxrank_significant.tsv", sep="\t", index=False)
                    assoc_df = rk_all

        # ===================================================================
        # MODE 2: SHOTGUN METAGENOMICS
        # ===================================================================
        elif eff_mode == "shotgun":
            if not samples:
                raise ValueError("Shotgun mode requires at least one FASTQ sample")

            # Pre-discovery 90% / 10% read-level split BEFORE host depletion, profiling, pathways, and strain pileup!
            if len(samples) >= 2:
                disc_samples, hold_samples = _split_fastq_cohort_holdout(samples, work_dir / "split_shotgun")
            else:
                disc_samples = samples
                hold_samples = []

            if not host_fasta and host_ncbi_accession and str(host_ncbi_accession).strip():
                from ..ncbi_ref import fetch_ncbi_assembly

                fetched_host = fetch_ncbi_assembly(
                    str(host_ncbi_accession).strip(),
                    work_dir / "ncbi_host",
                    need_annotation=False,
                )
                host_fasta = Path(fetched_host["fasta"])
                if not host_dbkey:
                    host_dbkey = str(fetched_host.get("accession") or host_ncbi_accession).strip()

            clean_disc, qc_disc_df, host_lbl = deplete_host_cohort(
                disc_samples,
                work_dir / "host_clean_disc",
                host_fasta=Path(host_fasta) if host_fasta else None,
                host_dbkey=host_dbkey,
            )
            if hold_samples:
                clean_hold, qc_hold_df, _ = deplete_host_cohort(
                    hold_samples,
                    work_dir / "host_clean_hold",
                    host_fasta=Path(host_fasta) if host_fasta else None,
                    host_dbkey=host_dbkey,
                )
                host_qc_df = qc_disc_df.copy()
                for c_sum in ("total_reads", "host_reads", "retained_reads", "total_bases", "retained_bases"):
                    host_qc_df[c_sum] = qc_disc_df[c_sum].to_numpy(dtype=np.int64) + qc_hold_df[c_sum].to_numpy(dtype=np.int64)
                host_qc_df["host_pct"] = (100.0 * host_qc_df["host_reads"] / np.maximum(1, host_qc_df["total_reads"])).round(4)
            else:
                clean_hold = []
                host_qc_df = qc_disc_df

            host_qc_df.to_csv(sdir / "host_qc_stats.tsv", sep="\t", index=False)
            extra_meta["host_qc"] = host_qc_df.to_dict(orient="records")
            extra_meta["host_reference"] = host_lbl

            if out_host_depleted_dir:
                hd_dir = Path(out_host_depleted_dir)
                hd_dir.mkdir(parents=True, exist_ok=True)
                for idx_s, s_orig in enumerate(samples):
                    safe_id = f"{idx_s}_{sanitize_identifier(s_orig.sample_id)}"
                    sid_clean = sanitize_identifier(s_orig.sample_id)
                    d1_p = work_dir / "host_clean_disc" / f"{safe_id}_clean_R1.fastq.gz"
                    h1_p = work_dir / "host_clean_hold" / f"{safe_id}_clean_R1.fastq.gz"
                    if s_orig.r2 is not None:
                        d2_p = work_dir / "host_clean_disc" / f"{safe_id}_clean_R2.fastq.gz"
                        h2_p = work_dir / "host_clean_hold" / f"{safe_id}_clean_R2.fastq.gz"
                        dst1 = hd_dir / f"{sid_clean}_R1.fastqsanger.gz"
                        dst2 = hd_dir / f"{sid_clean}_R2.fastqsanger.gz"
                        with open(dst1, "wb") as fo1:
                            for src_p in (d1_p, h1_p):
                                if src_p.is_file() and src_p.stat().st_size > 0:
                                    with open(src_p, "rb") as fi1:
                                        shutil.copyfileobj(fi1, fo1)
                            if dst1.stat().st_size == 0:
                                fo1.write(gzip.compress(b""))
                        with open(dst2, "wb") as fo2:
                            for src_p in (d2_p, h2_p):
                                if src_p.is_file() and src_p.stat().st_size > 0:
                                    with open(src_p, "rb") as fi2:
                                        shutil.copyfileobj(fi2, fo2)
                            if dst2.stat().st_size == 0:
                                fo2.write(gzip.compress(b""))
                    else:
                        dst1 = hd_dir / f"{sid_clean}.fastqsanger.gz"
                        with open(dst1, "wb") as fo1:
                            for src_p in (d1_p, h1_p):
                                if src_p.is_file() and src_p.stat().st_size > 0:
                                    with open(src_p, "rb") as fi1:
                                        shutil.copyfileobj(fi1, fo1)
                            if dst1.stat().st_size == 0:
                                fo1.write(gzip.compress(b""))

            abund_df, reads_disc, sylph_long_df, db_tier_label = profile_shotgun_taxonomy(
                clean_disc,
                work_dir / "shotgun_tax_disc",
                explicit_db=taxonomy_db,
                loc_key=taxonomy_loc_key,
                threads=threads,
            )
            if clean_hold:
                _, reads_hold, _, _ = profile_shotgun_taxonomy(
                    clean_hold,
                    work_dir / "shotgun_tax_hold",
                    explicit_db=taxonomy_db,
                    loc_key=taxonomy_loc_key,
                    threads=threads,
                )
            else:
                reads_hold = pd.DataFrame(0, index=reads_disc.index, columns=reads_disc.columns, dtype=int)

            sylph_long_df.to_csv(sdir / "shotgun_taxonomy_long.tsv", sep="\t", index=False)
            tax_df = pd.DataFrame({"clade_name": list(abund_df.index)}, index=abund_df.index)

            # Genuine integer read counts for diversity, MaAsLin3, and state holdout (ZERO x100.0 pseudo-count fabrication!)
            real_clades = [c for c in reads_disc.index if c != "Unclassified"]
            if real_clades:
                disc_state_df = reads_disc.loc[real_clades].astype(int)
                hold_state_df = reads_hold.reindex(index=real_clades, columns=reads_disc.columns, fill_value=0).astype(int)
            else:
                disc_state_df = reads_disc.astype(int)
                hold_state_df = reads_hold.reindex(index=reads_disc.index, columns=reads_disc.columns, fill_value=0).astype(int)
            full_state_df = disc_state_df + hold_state_df

            # Stage B3: Functional metabolic pathway and gene-family profiling (CPM)
            pathway_df, genefam_df = profile_shotgun_pathways(clean_disc, work_dir / "shotgun_pathways")
            pathway_df.to_csv(sdir / "pathway_abundance.tsv", sep="\t", index=False)
            genefam_df.to_csv(sdir / "genefamily_abundance.tsv", sep="\t", index=False)

            amr_df = profile_amr_and_vf(clean_disc, work_dir / "amr_vf", explicit_amr_fa=amr_db)

            if run_strain_sharing and len(clean_disc) >= 2:
                strain_df, snv_stats_df = detect_shared_strains(
                    clean_disc,
                    work_dir / "samestr_disc",
                    min_overlap_bp=min_strain_overlap,
                    min_similarity=min_strain_similarity,
                    threads=threads,
                )
                strain_df.to_csv(sdir / "strain_events.tsv", sep="\t", index=False)
                snv_stats_df.to_csv(sdir / "strain_snv_stats.tsv", sep="\t", index=False)
                if len(clean_hold) >= 2:
                    strain_hold_df, _ = detect_shared_strains(
                        clean_hold,
                        work_dir / "samestr_hold",
                        min_overlap_bp=max(25, min_strain_overlap // 4),
                        min_similarity=min_strain_similarity,
                        threads=threads,
                    )

            if full_state_df.shape[1] >= 1 and full_state_df.to_numpy(dtype=float).sum() > 0:
                div_res = compute_diversity_suite(full_state_df)
                alpha_df = div_res["alpha"]
                beta_dict = div_res["beta"]
                if meta_df is not None and (formula or contrast):
                    assoc_df, _ = run_maaslin3_models(
                        disc_state_df,
                        meta_df,
                        formula=formula,
                        reference_levels=reference_levels,
                        normalization=maaslin_normalization,
                        transform=maaslin_transform,
                        max_qval=max_qval,
                    )

        # ===================================================================
        # MODE 3: METAGENOME-ASSEMBLED GENOMES (MAG)
        # ===================================================================
        elif eff_mode == "mag":
            asm_map: dict[str, Path] = {}
            if assemblies:
                raw_aids = [
                    clean_sample_id(assembly_ids[idx], strip_mate_suffix=False)
                    if (assembly_ids and idx < len(assembly_ids))
                    else clean_sample_id(str(ap), strip_mate_suffix=False)
                    for idx, ap in enumerate(assemblies)
                ]
                for aid, ap in zip(deduplicate_identifiers(raw_aids), assemblies):
                    asm_map[aid] = Path(ap)

            lr_map: dict[str, Path] = {}
            if long_reads:
                raw_lids = [
                    clean_sample_id(long_read_ids[idx], strip_mate_suffix=False)
                    if (long_read_ids and idx < len(long_read_ids))
                    else clean_sample_id(str(lp), strip_mate_suffix=False)
                    for idx, lp in enumerate(long_reads)
                ]
                for lid, lp in zip(deduplicate_identifiers(raw_lids), long_reads):
                    lr_map[lid] = Path(lp)

            # Assembly-only annotation / taxonomy fast-path when no reads are passed
            if asm_map and not samples:
                tax_df = classify_mags_gtdb_ncbi(asm_map, work_dir / "mag_tax", loc_key=taxonomy_loc_key, threads=threads)
                ann_res = annotate_mag_and_gene_catalog(asm_map, work_dir / "mag_ann", cluster_catalog=build_gene_catalog, threads=threads)
                mag_df = ann_res["mag_annotation_df"].merge(tax_df, left_on="genome", right_on="user_genome", how="left")
                amr_df = ann_res["amr_vf_df"]
                ann_res["plasmid_df"].to_csv(sdir / "plasmidfinder_summary.tsv", sep="\t", index=False)
                amr_df.to_csv(sdir / "amr_vf_summary.tsv", sep="\t", index=False)
                tax_df.to_csv(sdir / "gtdb_ncbi_summary.tsv", sep="\t", index=False)
                abund_df = pd.DataFrame({"assembly_bp": [int(r) for r in mag_df["length_bp"]]}, index=mag_df["genome"])
                if build_gene_catalog or out_gene_catalog:
                    shutil.copy2(ann_res["rep_cds_fasta"], sdir / "nonredundant_genes_95.fna")
                    if out_gene_catalog:
                        Path(out_gene_catalog).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(ann_res["rep_cds_fasta"], out_gene_catalog)
                if out_mags_dir:
                    md_dir = Path(out_mags_dir)
                    md_dir.mkdir(parents=True, exist_ok=True)
                    for aid, a_fa in sorted(asm_map.items()):
                        dst_fa = md_dir / f"{sanitize_identifier(aid)}.fasta"
                        with open_text_any(a_fa) as fi, open(dst_fa, "w", encoding="utf-8") as fo:
                            shutil.copyfileobj(fi, fo)
            else:
                # Pre-discovery 90% / 10% read-level split when cohort has >= 2 samples
                if len(samples) >= 2:
                    disc_samples, hold_samples = _split_fastq_cohort_holdout(samples, work_dir / "split_mag")
                else:
                    disc_samples = samples
                    hold_samples = []

                units: dict[str, list[SampleReadInput]] = {}
                if group_col and meta_df is not None and group_col in meta_df.columns:
                    for s in disc_samples:
                        raw_g = str(meta_df.loc[s.sample_id, group_col]) if s.sample_id in meta_df.index else s.sample_id
                        gval = sanitize_identifier(raw_g, default=s.sample_id)
                        units.setdefault(gval, []).append(s)
                elif asm_map and len(asm_map) == 1 and len(disc_samples) > 1 and next(iter(asm_map.keys())) not in {s.sample_id for s in disc_samples}:
                    only_u = next(iter(asm_map.keys()))
                    units[only_u] = list(disc_samples)
                else:
                    for s in disc_samples:
                        units.setdefault(s.sample_id, []).append(s)

                built_assemblies: dict[str, Path] = {}
                quast_rows: list[dict[str, Any]] = []
                jgi_by_unit: dict[str, pd.DataFrame] = {}
                all_refined_mags: dict[str, Path] = {}
                mag_qual_rows: list[pd.DataFrame] = []
                mag_scores: dict[str, float] = {}
                tot_reads_map: dict[str, int] = {}
                mapped_reads_map: dict[str, int] = {}

                for uid, u_samples in units.items():
                    safe_uid = sanitize_identifier(uid, default="unit")
                    cust_fa = asm_map.get(uid) or asm_map.get(safe_uid)
                    lr_fa = lr_map.get(uid) or lr_map.get(safe_uid) or (lr_map.get(u_samples[0].sample_id) if len(u_samples) == 1 else None)
                    asm_fa, q_metrics = assemble_metagenome_unit(
                        safe_uid,
                        u_samples,
                        work_dir / "assemblies",
                        assembler="custom" if cust_fa else assembler,
                        custom_fasta=cust_fa,
                        nanopore_fastq=lr_fa,
                        min_contig_len=min_contig_len,
                        threads=threads,
                    )
                    built_assemblies[safe_uid] = asm_fa
                    quast_rows.append(q_metrics)
                    shutil.copy2(asm_fa, sdir / f"{safe_uid}.final_contigs.fasta")

                    depth_samples = disc_samples if binning_strategy in ("multi", "both") and len(disc_samples) > 1 else u_samples
                    jgi_tsv = sdir / f"{safe_uid}.jgi_depth.tsv"
                    jgi_df, m_reads, t_reads = stream_jgi_depth_matrix(
                        asm_fa, depth_samples, jgi_tsv, work_dir / f"depth_{safe_uid}", threads=threads
                    )
                    jgi_by_unit[safe_uid] = jgi_df
                    for k_s, v_m in m_reads.items():
                        mapped_reads_map[k_s] = mapped_reads_map.get(k_s, 0) + v_m
                    for k_s, v_t in t_reads.items():
                        tot_reads_map[k_s] = max(tot_reads_map.get(k_s, 0), v_t)

                    if binning_strategy == "both":
                        jgi_single_tsv = sdir / f"{safe_uid}.jgi_single_depth.tsv"
                        u_bcols = [f"{s.sample_id}.bam" for s in u_samples if f"{s.sample_id}.bam" in jgi_df.columns]
                        u_vcols = [f"{s.sample_id}.bam-var" for s in u_samples if f"{s.sample_id}.bam-var" in jgi_df.columns]
                        sing_df = jgi_df[["contigName", "contigLen"]].copy()
                        sing_mean = jgi_df[u_bcols].sum(axis=1).round(6) if u_bcols else jgi_df["totalAvgDepth"]
                        sing_var = jgi_df[u_vcols].mean(axis=1).round(6) if u_vcols else 0.0
                        sing_df["totalAvgDepth"] = sing_mean
                        sing_df[f"{safe_uid}.bam"] = sing_mean
                        sing_df[f"{safe_uid}.bam-var"] = sing_var
                        sing_df.to_csv(jgi_single_tsv, sep="\t", index=False)

                    bin_res = ensemble_bin_and_refine(
                        safe_uid,
                        asm_fa,
                        jgi_tsv,
                        work_dir / f"bins_{safe_uid}",
                        min_contig_len=max(500, min_contig_len),
                        min_completeness=min_mag_completeness,
                        max_contamination=max_mag_contamination,
                        contamination_weight=contamination_weight,
                        threads=threads,
                    )
                    bin_res["contigs2bin_df"].to_csv(sdir / f"{safe_uid}.contigs2bin.tsv", sep="\t", index=False, header=False)
                    bin_res["input_quality_df"].to_csv(sdir / f"{safe_uid}.input_bins_quality.tsv", sep="\t", index=False)
                    if not bin_res["refined_quality_df"].empty:
                        mag_qual_rows.append(bin_res["refined_quality_df"])
                        for row in bin_res["refined_quality_df"].itertuples(index=False):
                            g_key = f"{safe_uid}:{row.bin_id}"
                            all_refined_mags[g_key] = bin_res["refined_bins"][row.bin_id]
                            mag_scores[g_key] = float(row.score)

                    if biobox_path and Path(biobox_path).is_file():
                        from .mag import _read_fasta_dict

                        amber_res = evaluate_amber_biobox(
                            Path(biobox_path), _read_fasta_dict(asm_fa), bin_res["binner_sets"], bin_res["refined_bins"]
                        )
                        amber_res["summary"].to_csv(sdir / "amber_summary.tsv", sep="\t", index=False)
                        amber_res["bin_metrics"].to_csv(sdir / "amber_bin_metrics.tsv", sep="\t", index=False)
                        amber_res["genome_metrics"].to_csv(sdir / "amber_genome_metrics.tsv", sep="\t", index=False)

                quast_df = pd.DataFrame(quast_rows)
                quast_df.to_csv(sdir / "quast_summary.tsv", sep="\t", index=False)

                if mag_qual_rows:
                    mag_df = pd.concat(mag_qual_rows, ignore_index=True)
                    mag_df["genome"] = mag_df["unit_id"].astype(str) + ":" + mag_df["bin_id"].astype(str)
                    derep_df = dereplicate_mags_skani(
                        all_refined_mags, work_dir / "skani", ani_threshold=ani_threshold, quality_scores=mag_scores, threads=threads
                    )
                    derep_df.to_csv(sdir / "cluster_assignment.tsv", sep="\t", index=False)
                    mag_df = mag_df.merge(derep_df[["genome", "primary_cluster", "is_representative"]], on="genome", how="left")

                    rep_mags = {
                        r.genome: all_refined_mags[r.genome]
                        for r in derep_df.itertuples(index=False)
                        if r.is_representative and r.genome in all_refined_mags
                    }
                    if not rep_mags:
                        rep_mags = all_refined_mags
                    coverm_df, mag_counts_disc = compute_coverm_relative_abundance(
                        rep_mags, jgi_by_unit, tot_reads_map, mapped_reads_map
                    )
                    coverm_df.to_csv(sdir / "coverm_abundance.tsv", sep="\t", index=False)
                    abund_df = coverm_df.set_index("Genome")
                    disc_state_df = mag_counts_disc

                    # Stream 10% holdout reads against representative MAGs for independent holdout confirmation
                    if hold_samples and rep_mags:
                        rep_concat_fa = work_dir / "rep_mags_holdout.fa"
                        with open(rep_concat_fa, "w", encoding="utf-8") as fo:
                            for gname, gfa in rep_mags.items():
                                with open(gfa, "r", encoding="utf-8") as fi:
                                    for ln in fi:
                                        fo.write(ln)
                        hold_jgi_df, hold_m_reads, hold_t_reads = stream_jgi_depth_matrix(
                            rep_concat_fa, hold_samples, work_dir / "hold_jgi.tsv", work_dir / "depth_hold", threads=threads
                        )
                        _, hold_state_df = compute_coverm_relative_abundance(
                            rep_mags, {"hold": hold_jgi_df}, hold_t_reads, hold_m_reads
                        )
                    else:
                        hold_state_df = pd.DataFrame(0, index=disc_state_df.index, columns=disc_state_df.columns, dtype=int)
                    full_state_df = disc_state_df.add(hold_state_df, fill_value=0).astype(int)

                    tax_df = classify_mags_gtdb_ncbi(rep_mags, work_dir / "mag_tax", loc_key=taxonomy_loc_key, threads=threads)
                    tax_df.to_csv(sdir / "gtdb_ncbi_summary.tsv", sep="\t", index=False)
                    mag_df = mag_df.merge(
                        tax_df[["user_genome", "gtdb_taxonomy", "ncbi_taxid", "fastani_ani"]],
                        left_on="genome",
                        right_on="user_genome",
                        how="left",
                    )
                    if out_mags_dir:
                        md_dir = Path(out_mags_dir)
                        md_dir.mkdir(parents=True, exist_ok=True)
                        for g_key, g_fa in sorted(all_refined_mags.items()):
                            shutil.copy2(g_fa, md_dir / f"{sanitize_identifier(g_key.replace(':', '_'))}.fasta")

                if (build_gene_catalog or out_gene_catalog) and built_assemblies:
                    cat_res = annotate_mag_and_gene_catalog(built_assemblies, work_dir / "gene_cat", cluster_catalog=True, threads=threads)
                    amr_df = cat_res["amr_vf_df"]
                    extra_meta["gene_catalog"] = {
                        "total_predicted_cds": cat_res["total_predicted_cds"],
                        "nonredundant_genes_95": cat_res["nonredundant_genes_95"],
                    }
                    shutil.copy2(cat_res["rep_cds_fasta"], sdir / "nonredundant_genes_95.fna")
                    if out_gene_catalog:
                        Path(out_gene_catalog).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(cat_res["rep_cds_fasta"], out_gene_catalog)

        # ===================================================================
        # Persist Parquet State Bundle (Strictly Real Counts, Zero unmapped, Genuine Holdout)
        # ===================================================================
        if not full_state_df.empty:
            # Never include synthetic "unmapped" row in feature_counts.parquet
            clean_idx = [i for i in full_state_df.index if str(i).lower() != "unmapped"]
            full_clean = full_state_df.loc[clean_idx]
            disc_clean_p = disc_state_df.reindex(index=clean_idx, columns=full_clean.columns, fill_value=0)
            hold_clean_p = hold_state_df.reindex(index=clean_idx, columns=full_clean.columns, fill_value=0)
            full_clean.reset_index(names="feature_id").to_parquet(sdir / "feature_counts.parquet", index=False)
            disc_clean_p.reset_index(names="feature_id").to_parquet(sdir / "feature_counts_discovery.parquet", index=False)
            hold_clean_p.reset_index(names="feature_id").to_parquet(sdir / "feature_counts_holdout.parquet", index=False)

        if not tax_df.empty:
            tax_df.reset_index(names="feature_id").to_parquet(sdir / "taxonomy.parquet", index=False)
        if meta_df is not None and not meta_df.empty:
            meta_df.reset_index(drop=True).to_parquet(sdir / "sample_metadata.parquet", index=False)
        elif samples:
            pd.DataFrame([{"sample_id": s.sample_id, "group": s.group} for s in samples]).to_parquet(sdir / "sample_metadata.parquet", index=False)
        if not pathway_df.empty:
            pathway_df.to_parquet(sdir / "pathway_abundance.parquet", index=False)
        if not amr_df.empty:
            amr_df.to_parquet(sdir / "amr_hits.parquet", index=False)
        if not strain_df.empty:
            strain_df.to_parquet(sdir / "strain_events.parquet", index=False)
            strain_df.to_parquet(sdir / "strain_events_discovery.parquet", index=False)
        if not strain_hold_df.empty:
            strain_hold_df.to_parquet(sdir / "strain_events_holdout.parquet", index=False)
        if not mag_df.empty:
            mag_df.to_parquet(sdir / "mag_summary.parquet", index=False)
        if tree_nwk:
            (sdir / "phylo_tree.nwk").write_text(tree_nwk + "\n", encoding="utf-8")

        # Persist initial HypothesisLedger state (q0001 when primary contrast/formula supplied)
        store = FocaloopStateStore(sdir)
        q0_verdict = _record_initial_ledger_query(
            store, disc_state_df, hold_state_df, meta_df, formula, reference_levels, contrast
        )
        if q0_verdict is not None:
            extra_meta["initial_query_verdict"] = q0_verdict

        # Write requested Galaxy/CLI TSV & Newick outputs
        if out_abundance:
            Path(out_abundance).parent.mkdir(parents=True, exist_ok=True)
            abund_df.to_csv(out_abundance, sep="\t", index_label="feature_id")
        if out_taxonomy:
            Path(out_taxonomy).parent.mkdir(parents=True, exist_ok=True)
            tax_df.to_csv(out_taxonomy, sep="\t", index_label="feature_id")
        if out_assoc:
            Path(out_assoc).parent.mkdir(parents=True, exist_ok=True)
            (assoc_df if not assoc_df.empty else alpha_df).to_csv(out_assoc, sep="\t", index=False)
        if out_pathways:
            Path(out_pathways).parent.mkdir(parents=True, exist_ok=True)
            pathway_df.to_csv(out_pathways, sep="\t", index=False)
        if out_amr:
            Path(out_amr).parent.mkdir(parents=True, exist_ok=True)
            (amr_df if not amr_df.empty else strain_df).to_csv(out_amr, sep="\t", index=False)
        if out_mag_summary:
            Path(out_mag_summary).parent.mkdir(parents=True, exist_ok=True)
            (mag_df if not mag_df.empty else quast_df).to_csv(out_mag_summary, sep="\t", index=False)
        if out_tree:
            Path(out_tree).parent.mkdir(parents=True, exist_ok=True)
            Path(out_tree).write_text((tree_nwk or "();") + "\n", encoding="utf-8")

        wall_s = round(time.time() - t0, 3)
        n_s_out = abund_df.shape[1] if not abund_df.empty else len(samples)
        n_f_out = len(mag_df) if (eff_mode == "mag" and not mag_df.empty) else len(abund_df)
        summary = {
            "effective_mode": eff_mode,
            "n_samples": int(n_s_out),
            "n_features": int(n_f_out),
            "n_pathways": int(len(pathway_df)),
            "n_amr_hits": int(len(amr_df)),
            "n_strain_events": int(len(strain_df)),
            "n_mags": int(len(mag_df)),
            "intermediate_bam_bytes": 0,
            "db_tier": db_tier_label,
            "wall_seconds": wall_s,
        }

        state_doc = {
            "tool": "focaloop",
            "version": __version__,
            "engine": "metaloop",
            "blueprint_id": "metaloop",
            "modality": eff_mode,
            "summary": summary,
            "sensor": sensor_info,
            "extra": extra_meta,
        }
        write_json(sdir / STATE_META, state_doc)

        render_metaloop_report(
            out_report,
            summary=summary,
            sensor_info=sensor_info,
            abund_df=abund_df,
            tax_df=tax_df,
            alpha_df=alpha_df,
            assoc_df=assoc_df,
            pathway_df=pathway_df,
            amr_df=amr_df,
            strain_df=strain_df,
            mag_df=mag_df,
            quast_df=quast_df,
        )

        if state_archive:
            pack_state(sdir, state_archive)

        return state_doc
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
