"""MetaLoop Amplicon Engine (Stages A1-A6):

  - A1: Multiplexed EMP / inline barcode demultiplexing (C99 meta_demux_emp)
  - A2: Primer/EE filtering, dovetail-aware PE overlap merging, 3' read-through clipping
  - A3: Exact C99 division-partitioning ASV denoising + unequal-length consensus Uchime3 bimera removal
        + out-of-sample holdout read quantification onto discovered ASVs
  - A4: OpenMP 8-mer Naive Bayes taxonomic classification (SILVA SSU/LSU, UNITE ITS, ITSoneDB)
  - A5: MAFFT + FastTree midpoint-rooted phylogeny (with k-mer UPGMA midpoint-rooted fallback),
        multivariate-hypergeometric rarefaction, Faith's PD, Shannon, Pielou, Bray-Curtis, Jaccard,
        Weighted & Unweighted UniFrac, Aitchison, and Anderson PERMANOVA
  - A6: decontam negative/positive control decontamination, zero-aware MMUPHin empirical-Bayes batch
        adjustment, and two-part MaAsLin3 multivariable abundance (median-centered) + prevalence
        (sequencing-depth-adjusted logistic) models
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import gzip
import hashlib
import math
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any
import uuid
import zipfile

import numpy as np
import pandas as pd
from scipy import cluster, spatial, stats

from .db_resolver import ResolvedReference
from .io_ingest import (
    FeatureTableBundle,
    SampleReadInput,
    deduplicate_identifiers,
    open_text_any,
    sanitize_identifier,
)
from .native import (
    MetaDenoiseConfigC,
    MetaFilterConfigC,
    MetaFilterStatsC,
    load_meta_core,
)
from .resources import detect_memory_budget_bytes

RANKS_7 = ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"]


# ---------------------------------------------------------------------------
# Stage A1: Multiplexed EMP Barcode Demultiplexing
# ---------------------------------------------------------------------------

def demux_emp_multiplexed(
    barcodes_fq: Path,
    r1_fq: Path,
    r2_fq: Path | None,
    metadata_df: pd.DataFrame,
    barcode_col: str,
    out_dir: Path,
    revcomp_barcodes: bool | None = None,
    max_mismatches: int = 1,
    include_empty_samples: bool = False,
) -> tuple[list[SampleReadInput], dict[str, Any]]:
    """Stream-demultiplex single-end or paired-end EMP reads via C99 meta_demux_emp."""
    lib, _ = load_meta_core()
    out_dir.mkdir(parents=True, exist_ok=True)
    if barcode_col not in metadata_df.columns:
        cand = next((c for c in metadata_df.columns if "barcode" in c.lower()), None)
        if not cand:
            raise ValueError(f"Barcode column {barcode_col!r} not found in metadata columns {list(metadata_df.columns)}")
        barcode_col = cand

    sub = metadata_df[metadata_df[barcode_col].astype(str).str.len() > 0].copy()
    sids = deduplicate_identifiers([str(x) for x in sub.index])
    bcs = [re.sub(r"[^ACGTN]", "", str(x).strip().upper()) for x in sub[barcode_col]]
    n = len(sids)
    if n == 0:
        raise ValueError("Zero non-empty barcodes found in sample metadata")

    c_bcs = (ctypes.c_char_p * n)(*[b.encode("ascii") for b in bcs])
    c_sids = (ctypes.c_char_p * n)(*[s.encode("utf-8") for s in sids])
    counts_out = (ctypes.c_uint64 * n)()
    tot_reads = ctypes.c_uint64()
    used_rc = ctypes.c_int32()
    rc_mode = 2 if revcomp_barcodes is None else (1 if revcomp_barcodes else 0)

    rc = lib.meta_demux_emp(
        str(barcodes_fq).encode("utf-8"),
        str(r1_fq).encode("utf-8"),
        str(r2_fq).encode("utf-8") if r2_fq else None,
        c_bcs,
        c_sids,
        n,
        rc_mode,
        int(max_mismatches),
        str(out_dir).encode("utf-8"),
        counts_out,
        ctypes.byref(tot_reads),
        ctypes.byref(used_rc),
    )
    if rc != 0:
        raise RuntimeError(f"meta_demux_emp failed with code {rc}")

    samples: list[SampleReadInput] = []
    per_sample_counts: dict[str, int] = {}
    for i, sid in enumerate(sids):
        cnt = int(counts_out[i])
        per_sample_counts[sid] = cnt
        p1 = out_dir / f"{sid}_{i}_L001_R1_001.fastq.gz"
        p2 = (out_dir / f"{sid}_{i}_L001_R2_001.fastq.gz") if r2_fq else None
        if cnt == 0 and include_empty_samples:
            with gzip.open(p1, "wb"):
                pass
            if p2 is not None:
                with gzip.open(p2, "wb"):
                    pass
        if (cnt > 0 or include_empty_samples) and p1.is_file():
            samples.append(SampleReadInput(sample_id=sid, r1=p1, r2=p2 if (p2 and p2.is_file()) else None))

    info = {
        "total_multiplexed_reads": int(tot_reads.value),
        "assigned_reads": int(sum(per_sample_counts.values())),
        "n_samples_with_reads": sum(1 for v in per_sample_counts.values() if v > 0),
        "n_samples_emitted": len(samples),
        "used_revcomp": bool(used_rc.value),
        "per_sample_counts": per_sample_counts,
    }
    return samples, info


def pack_qza_demux_archive(samples: list[SampleReadInput], out_qza: Path, paired: bool) -> Path:
    """Package demultiplexed FASTQ.gz files into a standards-compliant QIIME2 .qza archive."""
    uid = str(uuid.uuid4())
    qtype = "SampleData[PairedEndSequencesWithQuality]" if paired else "SampleData[SequencesWithQuality]"
    qfmt = "SingleLanePerSamplePairedEndFastqDirFmt" if paired else "SingleLanePerSampleSingleEndFastqDirFmt"
    out_qza.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_qza, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(f"{uid}/metadata.yaml", f"uuid: {uid}\ntype: {qtype}\nformat: {qfmt}\n")
        manifest_lines = ["sample-id,filename,direction"]
        for i, s in enumerate(samples):
            sid = sanitize_identifier(s.sample_id)
            bn1 = f"{sid}_{i}_L001_R1_001.fastq.gz"
            zf.write(s.r1, arcname=f"{uid}/data/{bn1}")
            manifest_lines.append(f"{sid},{bn1},forward")
            if paired and s.r2 and s.r2.is_file():
                bn2 = f"{sid}_{i}_L001_R2_001.fastq.gz"
                zf.write(s.r2, arcname=f"{uid}/data/{bn2}")
                manifest_lines.append(f"{sid},{bn2},reverse")
        zf.writestr(f"{uid}/data/MANIFEST", "\n".join(manifest_lines) + "\n")
        zf.writestr(f"{uid}/data/metadata.yml", "{phred-offset: 33}\n")
    return out_qza


# ---------------------------------------------------------------------------
# Stage A2 & A3: Exact C99 ASV Denoising + Out-of-Sample Holdout Quantification
# ---------------------------------------------------------------------------

def _consensus_chimera_filter(sample_asvs: dict[str, pd.DataFrame]) -> set[str]:
    chim_votes: dict[str, int] = {}
    pres_votes: dict[str, int] = {}
    for df in sample_asvs.values():
        for row in df.itertuples(index=False):
            seq = str(row.sequence)
            pres_votes[seq] = pres_votes.get(seq, 0) + 1
            if int(row.is_chimera) != 0:
                chim_votes[seq] = chim_votes.get(seq, 0) + 1

    flagged: set[str] = set()
    for seq, pv in pres_votes.items():
        cv = chim_votes.get(seq, 0)
        if pv == 1 and cv == 1:
            flagged.add(seq)
        elif pv >= 2 and cv / pv >= 0.9:
            flagged.add(seq)
    return flagged


def denoise_amplicon_cohort(
    samples: list[SampleReadInput],
    work_dir: Path,
    *,
    trim_left_f: int = 0,
    trim_left_r: int = 0,
    trunc_len_f: int = 0,
    trunc_len_r: int = 0,
    min_len: int = 40,
    max_ee_f: float = 2.0,
    max_ee_r: float = 2.0,
    trunc_q: int = 2,
    min_overlap: int = 12,
    fwd_primer: str = "",
    rev_primer: str = "",
    omega_a: float = 1e-40,
    min_abundance: int = 2,
    use_md5_ids: bool = False,
    threads: int = 4,
) -> tuple[FeatureTableBundle, pd.DataFrame]:
    """Run C99 filtering, dovetail-aware PE consensus merging, division-partitioning ASV inference, and consensus chimera removal."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)

    def _process_one(idx_and_sample: tuple[int, SampleReadInput]) -> tuple[str, pd.DataFrame, dict[str, int]]:
        idx, s = idx_and_sample
        sdir = work_dir / f"asv_{idx}_{sanitize_identifier(s.sample_id)}"
        sdir.mkdir(parents=True, exist_ok=True)
        filt_fq = sdir / "filtered.fastq.gz"
        asv_tsv = sdir / "asvs.tsv"

        if not s.r1.is_file() or s.r1.stat().st_size == 0:
            empty_df = pd.DataFrame(columns=["sequence", "abundance", "is_chimera"])
            return s.sample_id, empty_df, {
                "sample_id": s.sample_id, "input": 0, "filtered": 0,
                "denoisedF": 0, "denoisedR": 0, "merged": 0, "nonchim": 0,
            }

        fcfg = MetaFilterConfigC(
            trim_left_f=int(trim_left_f),
            trim_left_r=int(trim_left_r),
            trunc_len_f=int(trunc_len_f),
            trunc_len_r=int(trunc_len_r),
            min_len=int(min_len),
            max_n=0,
            max_ee_f=float(max_ee_f),
            max_ee_r=float(max_ee_r),
            trunc_q=int(trunc_q),
            min_overlap=int(min_overlap),
            max_mismatch_frac=0.0,
            fwd_primer=fwd_primer.encode("ascii") if fwd_primer else None,
            rev_primer=rev_primer.encode("ascii") if rev_primer else None,
        )
        fst = MetaFilterStatsC()
        if s.r2 is not None and s.r2.is_file():
            rc = lib.meta_filter_and_merge_pe(
                str(s.r1).encode("utf-8"),
                str(s.r2).encode("utf-8"),
                str(filt_fq).encode("utf-8"),
                ctypes.byref(fcfg),
                ctypes.byref(fst),
            )
        else:
            rc = lib.meta_filter_se(
                str(s.r1).encode("utf-8"),
                str(filt_fq).encode("utf-8"),
                ctypes.byref(fcfg),
                ctypes.byref(fst),
            )
        if rc != 0:
            raise RuntimeError(f"Amplicon read filtering failed on sample {s.sample_id}")

        eff_min_abund = 1 if int(fst.filtered_reads) < 100 else int(min_abundance)
        dcfg = MetaDenoiseConfigC(
            omega_a=float(omega_a),
            min_abundance=eff_min_abund,
            max_candidates=8192,
            band_size=16,
            run_chimera=1,
            min_fold_parent=1.5,
            threads=1,
        )
        den_r = ctypes.c_uint64()
        nc_r = ctypes.c_uint64()
        n_asvs = ctypes.c_uint32()
        rc_d = lib.meta_denoise_fastq(
            str(filt_fq).encode("utf-8"),
            ctypes.byref(dcfg),
            str(asv_tsv).encode("utf-8"),
            ctypes.byref(den_r),
            ctypes.byref(nc_r),
            ctypes.byref(n_asvs),
        )
        if rc_d != 0:
            raise RuntimeError(f"ASV denoising failed on sample {s.sample_id}")
        filt_fq.unlink(missing_ok=True)

        df = pd.read_csv(asv_tsv, sep="\t") if asv_tsv.is_file() else pd.DataFrame(columns=["sequence", "abundance", "is_chimera"])
        st_row = {
            "sample_id": s.sample_id,
            "input": int(fst.input_reads),
            "filtered": int(fst.filtered_reads),
            "denoisedF": int(den_r.value if s.r2 is None else fst.filtered_reads),
            "denoisedR": int(den_r.value if s.r2 is None else fst.filtered_reads),
            "merged": int(fst.merged_reads),
            "nonchim": int(nc_r.value),
        }
        return s.sample_id, df, st_row

    # Bound concurrent dereplication workers by available cgroup RAM (512 MiB per worker)
    mem_cap_workers = max(1, detect_memory_budget_bytes() // (512 * 1024 * 1024))
    max_w = max(1, min(int(threads), len(samples), int(mem_cap_workers)))

    sample_asvs: dict[str, pd.DataFrame] = {}
    stat_rows: list[dict[str, int]] = []
    with ThreadPoolExecutor(max_workers=max_w) as ex:
        for sid, df, st_row in ex.map(_process_one, enumerate(samples)):
            sample_asvs[sid] = df
            stat_rows.append(st_row)

    chimeras = _consensus_chimera_filter(sample_asvs)

    seq_totals: dict[str, int] = {}
    per_sample_map: dict[str, dict[str, int]] = {}
    for sid, df in sample_asvs.items():
        smap: dict[str, int] = {}
        nonchim_sum = 0
        for row in df.itertuples(index=False):
            seq = str(row.sequence)
            if seq in chimeras:
                continue
            cnt = int(row.abundance)
            smap[seq] = smap.get(seq, 0) + cnt
            seq_totals[seq] = seq_totals.get(seq, 0) + cnt
            nonchim_sum += cnt
        per_sample_map[sid] = smap
        for r in stat_rows:
            if r["sample_id"] == sid:
                r["nonchim"] = nonchim_sum

    ordered_seqs = [sq for sq, _ in sorted(seq_totals.items(), key=lambda kv: (-kv[1], kv[0]))]
    sids_ordered = [s.sample_id for s in samples]
    mat = np.zeros((len(ordered_seqs), len(sids_ordered)), dtype=np.int64)
    feat_ids: list[str] = []
    seq_dict: dict[str, str] = {}
    for i, sq in enumerate(ordered_seqs):
        fid = hashlib.md5(sq.encode("ascii")).hexdigest() if use_md5_ids else sq
        feat_ids.append(fid)
        seq_dict[fid] = sq
        for j, sid in enumerate(sids_ordered):
            mat[i, j] = per_sample_map[sid].get(sq, 0)

    counts_df = pd.DataFrame(mat, index=feat_ids, columns=sids_ordered)
    stats_df = pd.DataFrame(stat_rows).set_index("sample_id", drop=False)
    bundle = FeatureTableBundle(counts_df=counts_df, sequences=seq_dict, source_format="metaloop_asv")
    return bundle, stats_df


def quantify_holdout_reads_on_asvs(
    hold_samples: list[SampleReadInput],
    asv_sequences: dict[str, str],
    work_dir: Path,
    *,
    trim_left_f: int = 0,
    trim_left_r: int = 0,
    trunc_len_f: int = 0,
    trunc_len_r: int = 0,
    min_len: int = 40,
    max_ee_f: float = 2.0,
    max_ee_r: float = 2.0,
    trunc_q: int = 2,
    min_overlap: int = 12,
    fwd_primer: str = "",
    rev_primer: str = "",
) -> pd.DataFrame:
    """Quantify pre-partitioned 10% holdout reads strictly against the 90%-discovered ASV catalog (exact + 1-mismatch nearest center)."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)
    fids = list(asv_sequences.keys())
    sids = [s.sample_id for s in hold_samples]
    mat = np.zeros((len(fids), len(sids)), dtype=np.int64)
    if not fids or not hold_samples:
        return pd.DataFrame(mat, index=fids, columns=sids)

    seq_to_row = {asv_sequences[fid]: i for i, fid in enumerate(fids)}
    # Also index 21-mer seed -> candidate ASV rows for 1-2 substitution error rescue in holdout reads
    seed_index: dict[str, list[int]] = {}
    for i, fid in enumerate(fids):
        sq = asv_sequences[fid]
        for off in (0, max(0, len(sq) // 2 - 10), max(0, len(sq) - 21)):
            if off + 21 <= len(sq):
                seed_index.setdefault(sq[off : off + 21], []).append(i)

    fcfg = MetaFilterConfigC(
        trim_left_f=int(trim_left_f),
        trim_left_r=int(trim_left_r),
        trunc_len_f=int(trunc_len_f),
        trunc_len_r=int(trunc_len_r),
        min_len=int(min_len),
        max_n=0,
        max_ee_f=float(max_ee_f),
        max_ee_r=float(max_ee_r),
        trunc_q=int(trunc_q),
        min_overlap=int(min_overlap),
        max_mismatch_frac=0.0,
        fwd_primer=fwd_primer.encode("ascii") if fwd_primer else None,
        rev_primer=rev_primer.encode("ascii") if rev_primer else None,
    )

    for j, s in enumerate(hold_samples):
        if not s.r1.is_file() or s.r1.stat().st_size == 0:
            continue
        filt_fq = work_dir / f"hold_{j}_{sanitize_identifier(s.sample_id)}.fastq.gz"
        fst = MetaFilterStatsC()
        if s.r2 is not None and s.r2.is_file():
            rc = lib.meta_filter_and_merge_pe(str(s.r1).encode("utf-8"), str(s.r2).encode("utf-8"), str(filt_fq).encode("utf-8"), ctypes.byref(fcfg), ctypes.byref(fst))
        else:
            rc = lib.meta_filter_se(str(s.r1).encode("utf-8"), str(filt_fq).encode("utf-8"), ctypes.byref(fcfg), ctypes.byref(fst))
        if rc != 0 or not filt_fq.is_file():
            continue

        with open_text_any(filt_fq) as fh:
            ln_idx = 0
            for ln in fh:
                if ln_idx % 4 == 1:
                    sq = ln.strip().upper()
                    r_i = seq_to_row.get(sq)
                    if r_i is not None:
                        mat[r_i, j] += 1
                    elif len(sq) >= 21:
                        cands: set[int] = set()
                        for off in (0, max(0, len(sq) // 2 - 10), max(0, len(sq) - 21)):
                            cands.update(seed_index.get(sq[off : off + 21], ()))
                        best_i = -1
                        best_mm = 3
                        for ci in cands:
                            ref_sq = asv_sequences[fids[ci]]
                            if len(ref_sq) == len(sq):
                                mm = sum(1 for a, b in zip(ref_sq, sq) if a != b)
                                if mm < best_mm:
                                    best_mm = mm
                                    best_i = ci
                        if best_i >= 0:
                            mat[best_i, j] += 1
                ln_idx += 1
        filt_fq.unlink(missing_ok=True)

    return pd.DataFrame(mat, index=fids, columns=sids)


# ---------------------------------------------------------------------------
# Stage A4: OpenMP 8-mer Naive Bayes Taxonomic Classification
# ---------------------------------------------------------------------------

def load_taxonomy_reference_table(ref: ResolvedReference) -> pd.DataFrame:
    """Load tabular or FASTA amplicon reference database into [taxon_id, Kingdom..Species, sequence]."""
    p = ref.path
    if not p.is_file():
        raise FileNotFoundError(f"Amplicon reference database not found: {p}")

    if p.name.endswith((".tsv", ".tsv.gz", ".tabular")):
        df = pd.read_csv(p, sep="\t")
        for r in RANKS_7:
            if r not in df.columns:
                df[r] = ""
        return df

    def _parse_fasta_tax_header(raw_hdr: str) -> list[str]:
        h = raw_hdr.strip()
        if ";" in h:
            first_semi = h.find(";")
            prefix = h[:first_semi]
            if " " in prefix or "\t" in prefix:
                # Strip leading sequence ID before lineage (e.g. '>AB001.1.1500 Bacteria;Firmicutes;...')
                cand = prefix.split(None, 1)[1] + h[first_semi:]
                if cand.split(";", 1)[0].strip().lower() in ("bacteria", "archaea", "eukaryota", "k__bacteria", "d__bacteria", "k__archaea", "d__archaea", "k__fungi", "k__eukaryota", "d__eukaryota"):
                    h = cand
            toks = [re.sub(r"^[a-z]+__", "", t.strip()) for t in h.split(";") if t.strip()]
            return (toks + [""] * 7)[:7]
        # DADA2 species-only header fallback ('>ID Genus species')
        parts = h.split()
        if len(parts) >= 3:
            return ["Bacteria", "", "", "", "", parts[1], f"{parts[1]}_{parts[2]}"]
        return [""] * 7

    rows: list[dict[str, str]] = []
    with open_text_any(p) as fh:
        hdr: str | None = None
        chunks: list[str] = []
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            if s.startswith(">"):
                if hdr is not None and chunks:
                    toks = _parse_fasta_tax_header(hdr)
                    row = {r: toks[i] for i, r in enumerate(RANKS_7)}
                    row["sequence"] = "".join(chunks)
                    rows.append(row)
                hdr = s[1:]
                chunks = []
            else:
                chunks.append(s.upper().replace("U", "T"))
        if hdr is not None and chunks:
            toks = _parse_fasta_tax_header(hdr)
            row = {r: toks[i] for i, r in enumerate(RANKS_7)}
            row["sequence"] = "".join(chunks)
            rows.append(row)
    return pd.DataFrame(rows)


def classify_sequences_8mer_nb(
    sequences: dict[str, str],
    ref_df: pd.DataFrame,
    *,
    min_boot: int = 50,
    n_bootstraps: int = 100,
    threads: int = 4,
) -> pd.DataFrame:
    """Classify ASV/OTU sequences via OpenMP C99 8-mer Naive Bayes classifier."""
    if not sequences or ref_df.empty:
        return pd.DataFrame(columns=RANKS_7 + ["Confidence"])

    lib, _ = load_meta_core()
    q_ids = list(sequences.keys())
    q_seqs = [sequences[k].upper().replace("U", "T") for k in q_ids]
    r_seqs = [str(s).upper().replace("U", "T") for s in ref_df["sequence"]]
    nq = len(q_seqs)
    nr = len(r_seqs)

    n_ranks = len(RANKS_7)
    rank_int = np.zeros((nr, n_ranks), dtype=np.int32)
    for k, rcol in enumerate(RANKS_7):
        vocab: dict[str, int] = {"": 0}
        vals = ref_df[rcol].fillna("").astype(str).tolist()
        for i, v in enumerate(vals):
            if v not in vocab:
                vocab[v] = len(vocab)
            rank_int[i, k] = vocab[v]

    c_q = (ctypes.c_char_p * nq)(*[s.encode("ascii", errors="ignore") for s in q_seqs])
    c_r = (ctypes.c_char_p * nr)(*[s.encode("ascii", errors="ignore") for s in r_seqs])
    best_ref = (ctypes.c_int32 * nq)()
    boot_hits = (ctypes.c_int32 * nq)()
    flat_ranks = rank_int.ravel().ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    rank_conf = np.zeros((nq, n_ranks), dtype=np.int32)
    rank_conf_ptr = rank_conf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

    rc = lib.meta_classify_8mer_nb(
        c_q, nq, c_r, nr, int(n_bootstraps), 42, int(threads),
        best_ref, boot_hits, flat_ranks, n_ranks, rank_conf_ptr,
    )
    if rc != 0:
        raise RuntimeError("meta_classify_8mer_nb failed")

    out_rows: list[dict[str, Any]] = []
    for i, fid in enumerate(q_ids):
        ridx = int(best_ref[i])
        row_d: dict[str, Any] = {}
        deepest_conf = 0.0
        for k, rcol in enumerate(RANKS_7):
            c_pct = int(rank_conf[i, k])
            val = str(ref_df.iloc[ridx][rcol]) if c_pct >= min_boot else ""
            row_d[rcol] = val
            if val:
                deepest_conf = c_pct / float(n_bootstraps)
        row_d["Confidence"] = round(deepest_conf, 4)
        out_rows.append(row_d)

    return pd.DataFrame(out_rows, index=q_ids)


# ---------------------------------------------------------------------------
# Stage A5: Midpoint-Rooted Phylogeny, Alpha/Beta Diversity, UniFrac, PERMANOVA
# ---------------------------------------------------------------------------

@dataclass
class NewickNode:
    name: str = ""
    length: float = 0.0
    children: list["NewickNode"] | None = None


def parse_newick(nwk: str) -> NewickNode:
    s = nwk.strip().rstrip(";")
    pos = 0
    n = len(s)

    def _skip_ws() -> None:
        nonlocal pos
        while pos < n and s[pos].isspace():
            pos += 1

    def _read_label() -> str:
        nonlocal pos
        _skip_ws()
        if pos < n and s[pos] in ("'", '"'):
            q = s[pos]
            pos += 1
            st = pos
            while pos < n and s[pos] != q:
                pos += 1
            lbl = s[st:pos]
            if pos < n:
                pos += 1
            return lbl
        st = pos
        while pos < n and s[pos] not in (",", ")", "(", ":", ";"):
            pos += 1
        return s[st:pos].strip()

    def _read_length() -> float:
        nonlocal pos
        _skip_ws()
        if pos < n and s[pos] == ":":
            pos += 1
            st = pos
            while pos < n and s[pos] not in (",", ")", ";") and not s[pos].isspace():
                pos += 1
            raw = s[st:pos].strip()
            try:
                return max(0.0, float(raw))
            except ValueError:
                return 0.0
        return 0.0

    def _parse_sub() -> NewickNode:
        nonlocal pos
        _skip_ws()
        if pos < n and s[pos] == "(":
            pos += 1
            kids: list[NewickNode] = []
            while True:
                kids.append(_parse_sub())
                _skip_ws()
                if pos < n and s[pos] == ",":
                    pos += 1
                    continue
                if pos < n and s[pos] == ")":
                    pos += 1
                    break
                break
            nm = _read_label()
            ln = _read_length()
            return NewickNode(name=nm, length=ln, children=kids)
        nm = _read_label()
        ln = _read_length()
        return NewickNode(name=nm, length=ln, children=None)

    return _parse_sub()


def _format_newick(node: NewickNode, is_root: bool = True) -> str:
    if not node.children:
        lbl = node.name
        return f"{lbl}:{node.length:.6f}" if not is_root else f"({lbl}:{max(0.001, node.length):.6f});"
    inner = ",".join(_format_newick(ch, is_root=False) for ch in node.children)
    if is_root:
        return f"({inner});"
    return f"({inner}){node.name}:{node.length:.6f}"


def midpoint_root_newick(nwk: str) -> str:
    """Re-root an unrooted Newick tree at the exact midpoint of its longest leaf-to-leaf path (QIIME2/scikit-bio parity)."""
    root = parse_newick(nwk)
    if not root.children or len(root.children) < 2:
        return nwk

    # Build undirected adjacency list over object IDs
    nodes: dict[int, NewickNode] = {}
    adj: dict[int, list[tuple[int, float]]] = {}

    def _collect(nd: NewickNode) -> None:
        nid = id(nd)
        nodes[nid] = nd
        adj.setdefault(nid, [])
        for ch in nd.children or ():
            cid = id(ch)
            _collect(ch)
            w = max(0.0, float(ch.length))
            adj[nid].append((cid, w))
            adj[cid].append((nid, w))

    _collect(root)
    leaves = [nid for nid, nd in nodes.items() if not nd.children]
    if len(leaves) < 3:
        return _format_newick(root, is_root=True)

    def _farthest(start_id: int) -> tuple[int, float, dict[int, tuple[int | None, float]]]:
        parent_map: dict[int, tuple[int | None, float]] = {start_id: (None, 0.0)}
        stack = [(start_id, 0.0)]
        far_id = start_id
        far_d = -1.0
        while stack:
            u, d = stack.pop()
            if not nodes[u].children and d > far_d:
                far_d = d
                far_id = u
            for v, w in adj[u]:
                if v not in parent_map:
                    parent_map[v] = (u, w)
                    stack.append((v, d + w))
        return far_id, far_d, parent_map

    leaf_a, _, _ = _farthest(leaves[0])
    leaf_b, diameter, pmap = _farthest(leaf_a)
    if diameter <= 0.0:
        return _format_newick(root, is_root=True)

    # Trace path from leaf_b back to leaf_a and locate the edge containing diameter / 2
    path_edges: list[tuple[int, int, float]] = []
    cur = leaf_b
    while pmap[cur][0] is not None:
        prev_u, w = pmap[cur]
        assert prev_u is not None
        path_edges.append((prev_u, cur, w))
        cur = prev_u
    path_edges.reverse()

    half = diameter / 2.0
    acc = 0.0
    split_u, split_v, split_w, rem = path_edges[0][0], path_edges[0][1], path_edges[0][2], half
    for u, v, w in path_edges:
        if acc + w >= half:
            split_u, split_v, split_w = u, v, w
            rem = half - acc
            break
        acc += w

    def _build_directed(u_id: int, blocked_id: int, edge_len: float) -> NewickNode:
        orig = nodes[u_id]
        kids = [_build_directed(nb_id, u_id, nb_w) for nb_id, nb_w in adj[u_id] if nb_id != blocked_id]
        if not kids:
            return NewickNode(name=orig.name, length=max(0.0, edge_len), children=None)
        return NewickNode(name=orig.name, length=max(0.0, edge_len), children=kids)

    left_sub = _build_directed(split_u, split_v, max(1e-6, rem))
    right_sub = _build_directed(split_v, split_u, max(1e-6, split_w - rem))
    new_root = NewickNode(name="root", length=0.0, children=[left_sub, right_sub])
    return _format_newick(new_root, is_root=True)


def _upgma_kmer_newick(sequences: dict[str, str]) -> str:
    """Construct a midpoint-rooted hierarchical UPGMA Newick tree from 6-mer Jaccard distances when MAFFT/FastTree are absent."""
    ids = [re.sub(r"[:(),;\s]+", "_", str(k)) for k in sequences.keys()]
    seqs = list(sequences.values())
    n = len(ids)
    if n == 2:
        return f"({ids[0]}:0.05,{ids[1]}:0.05);"

    ksets = []
    for s in seqs:
        su = s.upper()
        ksets.append({su[i : i + 6] for i in range(max(0, len(su) - 5))})
    condensed: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            un = len(ksets[i] | ksets[j])
            inter = len(ksets[i] & ksets[j])
            d = 1.0 - (inter / float(un)) if un > 0 else 0.5
            condensed.append(max(1e-4, d))

    Z = cluster.hierarchy.average(np.asarray(condensed, dtype=float))
    sub_nodes: dict[int, tuple[str, float]] = {i: (ids[i], 0.0) for i in range(n)}
    for idx_m, row in enumerate(Z):
        a, b = int(row[0]), int(row[1])
        h = float(row[2]) / 2.0
        na, ha = sub_nodes[a]
        nb, hb = sub_nodes[b]
        la = max(1e-5, h - ha)
        lb = max(1e-5, h - hb)
        sub_nodes[n + idx_m] = (f"({na}:{la:.6f},{nb}:{lb:.6f})", h)
    root_str, _ = sub_nodes[2 * n - 2]
    return f"{root_str};"


def build_amplicon_phylogeny(sequences: dict[str, str], work_dir: Path, threads: int = 4) -> str:
    """Build midpoint-rooted Newick tree from ASV sequences via MAFFT + FastTree (with 6-mer UPGMA fallback)."""
    if not sequences:
        return ""
    if len(sequences) == 1:
        only = re.sub(r"[:(),;\s]+", "_", str(next(iter(sequences.keys()))))
        return f"({only}:0.01);"

    work_dir.mkdir(parents=True, exist_ok=True)
    in_fa = work_dir / "rep_seqs.fasta"
    aln_fa = work_dir / "aligned_seqs.fasta"
    with open(in_fa, "w", encoding="utf-8") as fh:
        for fid, seq in sequences.items():
            safe_id = re.sub(r"[:(),;\s]+", "_", str(fid))
            fh.write(f">{safe_id}\n{seq}\n")

    mafft_bin = shutil.which("mafft")
    ft_bin = shutil.which("FastTree") or shutil.which("fasttree")
    if mafft_bin and ft_bin and len(sequences) >= 3:
        try:
            mafft_args = [mafft_bin, "--retree", "1", "--thread", str(max(1, threads)), "--quiet"]
            if len(sequences) > 500:
                mafft_args.append("--parttree")
            mafft_args.append(str(in_fa))
            with open(aln_fa, "w", encoding="utf-8") as fo:
                subprocess.run(mafft_args, stdout=fo, stderr=subprocess.DEVNULL, check=True, timeout=180)
            res = subprocess.run(
                [ft_bin, "-fastest", "-nt", "-gtr", "-quiet", str(aln_fa)],
                capture_output=True, text=True, check=True, timeout=180,
            )
            nwk = res.stdout.strip()
            if nwk.endswith(";"):
                return midpoint_root_newick(nwk)
        except Exception:
            pass

    return _upgma_kmer_newick(sequences)


def compute_diversity_suite(
    counts_df: pd.DataFrame,
    tree_newick: str | None = None,
    sampling_depth: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute alpha (Shannon, Pielou, Observed, Faith's PD) and beta (Bray-Curtis, Jaccard, Aitchison, UniFrac) diversity."""
    mat_df = counts_df.copy()
    if sampling_depth is not None and sampling_depth > 0:
        keep_cols = [c for c in mat_df.columns if mat_df[c].sum() >= sampling_depth]
        if keep_cols:
            rng = np.random.default_rng(seed)
            rare = np.zeros((mat_df.shape[0], len(keep_cols)), dtype=float)
            for j, c in enumerate(keep_cols):
                vec = np.maximum(np.rint(mat_df[c].to_numpy(dtype=float)), 0).astype(np.int64)
                # O(G) memory multivariate hypergeometric subsampling without replacement
                rare[:, j] = rng.multivariate_hypergeometric(vec, int(sampling_depth))
            mat_df = pd.DataFrame(rare, index=mat_df.index, columns=keep_cols)

    samples = list(mat_df.columns)
    n_s = len(samples)
    X = mat_df.to_numpy(dtype=float).T  # [n_samples x n_features]
    row_sums = np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    P = X / row_sums

    observed = (X > 0).sum(axis=1).astype(float)
    shannon = np.zeros(n_s, dtype=float)
    pielou = np.zeros(n_s, dtype=float)
    for i in range(n_s):
        nz = P[i][P[i] > 0]
        if nz.size > 0:
            h_bits = float(-np.sum(nz * np.log2(nz)))
            shannon[i] = h_bits
            pielou[i] = h_bits / np.log2(nz.size) if nz.size > 1 else 1.0

    # Faith's PD is strictly NaN when no phylogenetic tree is available (never fabricated from richness!)
    faith_pd = np.full(n_s, np.nan, dtype=float)
    unw_unifrac: np.ndarray | None = None
    w_unifrac: np.ndarray | None = None

    if tree_newick and "(" in tree_newick and tree_newick.strip() != "();":
        root = parse_newick(tree_newick)
        feat_to_row = {re.sub(r"[:(),;\s]+", "_", str(f)): idx for idx, f in enumerate(mat_df.index)}
        feat_to_row.update({str(f): idx for idx, f in enumerate(mat_df.index)})
        branch_lengths: list[float] = []
        branch_props: list[np.ndarray] = []

        def _postorder(node: NewickNode) -> np.ndarray:
            if not node.children:
                vec = np.zeros(n_s, dtype=float)
                ridx = feat_to_row.get(node.name)
                if ridx is not None:
                    vec = P[:, ridx].copy()
            else:
                vec = np.zeros(n_s, dtype=float)
                for ch in node.children:
                    vec += _postorder(ch)
            if node.length > 0.0 and np.any(vec > 0):
                branch_lengths.append(node.length)
                branch_props.append(vec)
            return vec

        _postorder(root)
        if branch_lengths:
            bl = np.asarray(branch_lengths, dtype=float)
            bp = np.vstack(branch_props)
            pres = (bp > 0).astype(float)
            faith_pd = (bl[:, None] * pres).sum(axis=0)

            unw_unifrac = np.zeros((n_s, n_s), dtype=float)
            w_unifrac = np.zeros((n_s, n_s), dtype=float)
            for i in range(n_s):
                for j in range(i + 1, n_s):
                    union_b = (pres[:, i] > 0) | (pres[:, j] > 0)
                    xor_b = (pres[:, i] > 0) ^ (pres[:, j] > 0)
                    denom_u = float(bl[union_b].sum())
                    u_ij = float(bl[xor_b].sum() / denom_u) if denom_u > 0 else 0.0
                    unw_unifrac[i, j] = unw_unifrac[j, i] = u_ij

                    denom_w = float(np.sum(bl * (bp[:, i] + bp[:, j])))
                    num_w = float(np.sum(bl * np.abs(bp[:, i] - bp[:, j])))
                    w_ij = (num_w / denom_w) if denom_w > 0 else 0.0
                    w_unifrac[i, j] = w_unifrac[j, i] = w_ij

    alpha_df = pd.DataFrame(
        {
            "sample_id": samples,
            "shannon_entropy": shannon,
            "pielou_evenness": pielou,
            "observed_features": observed,
            "faith_pd": faith_pd,
        },
        index=samples,
    )

    bc_mat = spatial.distance.squareform(spatial.distance.pdist(P, metric="braycurtis")) if n_s > 1 else np.zeros((n_s, n_s))
    jac_mat = spatial.distance.squareform(spatial.distance.pdist((X > 0).astype(float), metric="jaccard")) if n_s > 1 else np.zeros((n_s, n_s))
    clr_X = np.log(P + 1e-6)
    clr_X -= clr_X.mean(axis=1, keepdims=True)
    ait_mat = spatial.distance.squareform(spatial.distance.pdist(clr_X, metric="euclidean")) if n_s > 1 else np.zeros((n_s, n_s))
    np.fill_diagonal(bc_mat, 0.0)
    np.fill_diagonal(jac_mat, 0.0)
    np.fill_diagonal(ait_mat, 0.0)

    beta = {
        "bray_curtis": pd.DataFrame(np.nan_to_num(bc_mat, nan=0.0), index=samples, columns=samples),
        "jaccard": pd.DataFrame(np.nan_to_num(jac_mat, nan=0.0), index=samples, columns=samples),
        "aitchison": pd.DataFrame(np.nan_to_num(ait_mat, nan=0.0), index=samples, columns=samples),
    }
    if unw_unifrac is not None:
        beta["unweighted_unifrac"] = pd.DataFrame(unw_unifrac, index=samples, columns=samples)
    if w_unifrac is not None:
        beta["weighted_unifrac"] = pd.DataFrame(w_unifrac, index=samples, columns=samples)

    return {"alpha": alpha_df, "beta": beta, "rarefied_counts": mat_df}


def permanova_test(dist_df: pd.DataFrame, groups: pd.Series, n_perm: int = 499, seed: int = 42) -> dict[str, float]:
    """Non-parametric Anderson (2001) PERMANOVA pseudo-F test on a symmetric distance matrix."""
    common = [s for s in dist_df.index if s in groups.index and str(groups.loc[s]).strip() not in ("", "NA", "nan", "None")]
    if len(common) < 4:
        return {"pseudo_f": 0.0, "r2": 0.0, "pvalue": 1.0, "n_samples": len(common)}
    D = dist_df.loc[common, common].to_numpy(dtype=float)
    labels = groups.loc[common].astype(str).to_numpy()
    uniq_g = np.unique(labels)
    k = len(uniq_g)
    N = len(common)
    if k < 2 or k >= N:
        return {"pseudo_f": 0.0, "r2": 0.0, "pvalue": 1.0, "n_samples": N}

    D2 = D ** 2
    ss_tot = float(D2.sum()) / (2.0 * N)

    def _calc_ssw(lbl: np.ndarray) -> float:
        ssw = 0.0
        for g in uniq_g:
            idx = np.where(lbl == g)[0]
            if idx.size > 1:
                ssw += float(D2[np.ix_(idx, idx)].sum()) / (2.0 * idx.size)
        return ssw

    ss_w = _calc_ssw(labels)
    ss_a = max(0.0, ss_tot - ss_w)
    denom = ss_w / max(1, N - k)
    obs_f = (ss_a / max(1, k - 1)) / denom if denom > 1e-12 else 0.0
    r2 = (ss_a / ss_tot) if ss_tot > 1e-12 else 0.0

    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        pl = rng.permutation(labels)
        pw = _calc_ssw(pl)
        pa = max(0.0, ss_tot - pw)
        pf = (pa / max(1, k - 1)) / (pw / max(1, N - k)) if pw > 1e-12 else 0.0
        if pf >= obs_f - 1e-12:
            ge += 1
    pval = float((ge + 1) / (n_perm + 1))
    return {"pseudo_f": round(obs_f, 5), "r2": round(r2, 5), "pvalue": round(pval, 6), "n_samples": N}


# ---------------------------------------------------------------------------
# Stage A6: Decontam + Zero-Aware MMUPHin + Two-Part MaAsLin3
# ---------------------------------------------------------------------------

def _is_truthy_neg_control(val: Any) -> bool:
    return str(val).strip().lower() in ("true", "t", "1", "yes", "control", "neg", "negative", "blank", "ntc")


def _is_truthy_pos_control(val: Any) -> bool:
    return str(val).strip().lower() in ("true", "t", "1", "yes", "pos", "positive", "mock")


def run_decontam_prevalence(
    counts_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    neg_col: str | None = None,
    pos_col: str | None = None,
    threshold: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Davis et al. (2018) prevalence-based negative/positive control decontamination."""
    common = [s for s in counts_df.columns if s in metadata_df.index]
    if not common:
        return counts_df.copy(), pd.DataFrame()
    mat = counts_df[common].copy()
    meta = metadata_df.loc[common]

    neg_mask = meta[neg_col].map(_is_truthy_neg_control).to_numpy() if (neg_col and neg_col in meta.columns) else np.zeros(len(common), dtype=bool)
    pos_mask = meta[pos_col].map(_is_truthy_pos_control).to_numpy() if (pos_col and pos_col in meta.columns) else np.zeros(len(common), dtype=bool)
    bio_mask = ~(neg_mask | pos_mask)

    decontam_rows: list[dict[str, Any]] = []
    contaminant_ids: set[str] = set()

    if neg_mask.sum() >= 1 and bio_mask.sum() >= 1:
        X = (mat.to_numpy(dtype=float) > 0)
        for i, fid in enumerate(mat.index):
            neg_pres = int(X[i, neg_mask].sum())
            neg_abs = int((~X[i, neg_mask]).sum())
            bio_pres = int(X[i, bio_mask].sum())
            bio_abs = int((~X[i, bio_mask]).sum())
            if neg_pres > 0:
                _, p_greater = stats.fisher_exact([[neg_pres, neg_abs], [bio_pres, bio_abs]], alternative="greater")
            else:
                p_greater = 1.0
            is_contam = bool(p_greater < threshold)
            if is_contam:
                contaminant_ids.add(str(fid))
            decontam_rows.append(
                {
                    "feature": str(fid),
                    "prev_neg": neg_pres,
                    "prev_bio": bio_pres,
                    "p_prevalence": float(p_greater),
                    "contaminant": is_contam,
                }
            )

    keep_samples = [s for s, b in zip(common, bio_mask) if b]
    keep_feats = [f for f in mat.index if str(f) not in contaminant_ids]
    cleaned = mat.loc[keep_feats, keep_samples]
    cleaned = cleaned.loc[cleaned.sum(axis=1) > 0]
    return cleaned, pd.DataFrame(decontam_rows)


def run_mmuphin_batch_adjust(
    counts_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    batch_col: str,
    covar_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Zero-inflated empirical-Bayes batch shrinkage (MMUPHin adjust_batch): estimates batch shifts strictly on non-zero observations."""
    common = [s for s in counts_df.columns if s in metadata_df.index]
    if not common or batch_col not in metadata_df.columns:
        return counts_df.copy()

    sub_meta = metadata_df.loc[common]
    batches = sub_meta[batch_col].astype(str).to_numpy()
    uniq_b = np.unique(batches)
    if uniq_b.size < 2:
        return counts_df[common].copy()

    raw = counts_df[common].to_numpy(dtype=float)  # [G x N]
    G, n_s = raw.shape
    lib_sizes = np.maximum(raw.sum(axis=0, keepdims=True), 1.0)
    tss = raw / lib_sizes
    zero_mask = raw <= 0.0

    X_cov = np.ones((n_s, 1), dtype=float)
    for col in covar_cols or []:
        if col in sub_meta.columns and col != batch_col:
            s_col = sub_meta[col]
            num = pd.to_numeric(s_col, errors="coerce")
            if num.notna().all():
                v = num.to_numpy(dtype=float)
                X_cov = np.column_stack([X_cov, (v - v.mean()) / (v.std() + 1e-8)])
            else:
                dummies = pd.get_dummies(s_col.astype(str), drop_first=True, dtype=float)
                if not dummies.empty:
                    X_cov = np.column_stack([X_cov, dummies.to_numpy()])

    # Estimate covariate-adjusted residuals STRICTLY on non-zero entries of each feature
    log_tss = np.where(zero_mask, 0.0, np.log(np.where(zero_mask, 1.0, tss)))
    resid = np.zeros_like(log_tss)
    for g in range(G):
        obs = ~zero_mask[g]
        if int(obs.sum()) >= X_cov.shape[1] + 2:
            bg, _, _, _ = np.linalg.lstsq(X_cov[obs], log_tss[g, obs], rcond=None)
            resid[g, obs] = log_tss[g, obs] - (X_cov[obs] @ bg)
        elif int(obs.sum()) >= 2:
            resid[g, obs] = log_tss[g, obs] - float(log_tss[g, obs].mean())

    # Empirical-Bayes batch shrinkage across features using only non-zero batch observations
    Y_adj = log_tss.copy()
    for b in uniq_b:
        b_mask = (batches == b)
        gamma_hat = np.zeros(G, dtype=float)
        s2_g = np.ones(G, dtype=float)
        elig = np.zeros(G, dtype=bool)
        for g in range(G):
            ob_b = b_mask & (~zero_mask[g])
            nb_obs = int(ob_b.sum())
            if nb_obs >= 2:
                vals = resid[g, ob_b]
                gamma_hat[g] = float(vals.mean())
                s2_g[g] = max(float(vals.var(ddof=1)) / nb_obs, 1e-6)
                elig[g] = True
        if int(elig.sum()) >= 2:
            tau2 = max(float(np.var(gamma_hat[elig])), 1e-6)
        else:
            tau2 = 1e-4
        for g in np.where(elig)[0]:
            gamma_star = (tau2 / (tau2 + s2_g[g])) * gamma_hat[g]
            ob_b = b_mask & (~zero_mask[g])
            Y_adj[g, ob_b] -= gamma_star

    prop_adj = np.where(zero_mask, 0.0, np.exp(Y_adj))
    col_norm = np.maximum(prop_adj.sum(axis=0, keepdims=True), 1e-12)
    counts_adj = np.rint((prop_adj / col_norm) * lib_sizes)
    counts_adj[zero_mask] = 0.0
    return pd.DataFrame(counts_adj.astype(int), index=counts_df.index, columns=common)


def agglomerate_by_rank(counts_df: pd.DataFrame, tax_df: pd.DataFrame | None, rank: str) -> pd.DataFrame:
    """Agglomerate ASV counts to a target taxonomic rank (e.g., Genus or Family)."""
    if tax_df is None or tax_df.empty:
        return counts_df.copy()
    col_match = next((c for c in tax_df.columns if c.lower() == rank.lower()), None)
    if col_match is None:
        return counts_df.copy()
    aligned = tax_df.reindex(counts_df.index)
    labels: list[str] = []
    for fid, row in aligned.iterrows():
        val = str(row[col_match]).strip() if pd.notna(row[col_match]) else ""
        if not val or val in ("NA", "Unclassified", "unclassified"):
            val = f"Unclassified_{fid}"
        labels.append(val)
    grouped = counts_df.copy()
    grouped.index = labels
    return grouped.groupby(grouped.index).sum()


def run_maaslin3_models(
    counts_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    formula: str,
    *,
    reference_levels: str = "",
    normalization: str = "TSS",
    transform: str = "LOG",
    max_qval: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit two-part MaAsLin3 abundance (median-centered log-linear on non-zeros) + prevalence (read-depth-adjusted penalized logistic) models."""
    from statsmodels.stats.multitest import multipletests

    empty = pd.DataFrame(
        columns=["feature", "metadata", "value", "name", "coef", "stderr", "pval_individual", "qval_individual", "model", "N", "N_not_zero"]
    )
    common = [s for s in counts_df.columns if s in metadata_df.index]
    if len(common) < 3:
        return empty, empty.copy()

    sub_counts = counts_df[common].copy()
    sub_meta = metadata_df.loc[common].copy()

    _NA_TOKENS = {"", "NA", "na", "N/A", "n/a", "nan", "NaN", "None", "null", "NULL", "<NA>"}

    def _valid_covar_series(s: pd.Series) -> pd.Series:
        return ~s.isna() & ~s.astype(str).str.strip().isin(_NA_TOKENS)

    clean_f = formula.lstrip("~").strip()
    if clean_f:
        raw_terms = [t.strip() for t in re.split(r"[+*]", clean_f) if t.strip()]
        missing_t = [t for t in raw_terms if t not in sub_meta.columns]
        if missing_t:
            raise ValueError(f"Formula terms {missing_t} not found in sample metadata columns {list(sub_meta.columns)}")
        terms = [t for t in raw_terms if sub_meta.loc[_valid_covar_series(sub_meta[t]), t].astype(str).str.strip().nunique() >= 2]
    else:
        terms = []
        for c in sub_meta.columns:
            if c != "sample_id":
                vc = sub_meta.loc[_valid_covar_series(sub_meta[c]), c].astype(str).str.strip()
                if vc.nunique() >= 2:
                    terms = [c]
                    break
    if not terms:
        return empty, empty.copy()

    # Exclude samples with missing/NA sentinel values in active formula covariates (preventing "NA"/"" dummy levels)
    keep_mask = pd.Series(True, index=sub_meta.index)
    for t in terms:
        keep_mask &= _valid_covar_series(sub_meta[t])
    sub_meta = sub_meta.loc[keep_mask].copy()
    sub_counts = sub_counts[list(sub_meta.index)].copy()
    common = list(sub_meta.index)
    if len(common) < 3:
        return empty, empty.copy()

    ref_map: dict[str, str] = {}
    for pair in re.split(r"[;|]", reference_levels or ""):
        parts = [x.strip() for x in pair.split(",") if x.strip()]
        if len(parts) == 2:
            ref_map[parts[0]] = parts[1]

    N = len(common)
    design_cols = [np.ones(N, dtype=float)]
    col_specs: list[tuple[str, str, str]] = []
    for term in terms:
        ser = sub_meta[term]
        num = pd.to_numeric(ser, errors="coerce")
        if num.notna().all() and ser.nunique() > 2 and term not in ref_map:
            design_cols.append(num.to_numpy(dtype=float))
            col_specs.append((term, term, term))
        else:
            vals = ser.astype(str).str.strip()
            levels = sorted(lv for lv in vals.unique() if lv not in _NA_TOKENS)
            if len(levels) < 2:
                continue
            ref_lvl = ref_map.get(term, levels[0])
            if ref_lvl not in levels:
                ref_lvl = levels[0]
            for lv in levels:
                if lv == ref_lvl:
                    continue
                design_cols.append((vals == lv).astype(float).to_numpy())
                col_specs.append((term, lv, f"{term}{lv}"))

    if not col_specs:
        return empty, empty.copy()

    X_abund = np.column_stack(design_cols)

    raw = sub_counts.to_numpy(dtype=float)  # [G x N]
    sample_depths = np.maximum(raw.sum(axis=0), 1.0)
    log_depth = np.log2(sample_depths)
    depth_std = float(log_depth.std())
    # Include standardized log2(read_depth) nuisance covariate in prevalence logistic model when read depth varies across samples
    has_depth_cov = depth_std > 1e-3 and (X_abund.shape[1] + 1 < N)
    if has_depth_cov:
        z_depth = (log_depth - float(log_depth.mean())) / depth_std
        X_prev = np.column_stack([X_abund, z_depth])
    else:
        X_prev = X_abund

    if normalization.upper() == "CLR":
        p_mat = (raw + 0.5) / np.maximum(raw.sum(axis=0, keepdims=True) + 0.5 * raw.shape[0], 1.0)
        Y_norm = np.log2(p_mat) - np.mean(np.log2(p_mat), axis=0, keepdims=True)
        do_median_shift = False
    else:
        lib = sample_depths[None, :]
        tss = raw / lib
        if transform.upper() == "NONE":
            Y_norm = tss
            do_median_shift = False
        else:
            Y_norm = np.log2(np.where(raw > 0, tss, 1e-9))
            do_median_shift = True

    abund_rows: list[dict[str, Any]] = []
    prev_rows: list[dict[str, Any]] = []

    for gi, feat in enumerate(sub_counts.index):
        r_vec = raw[gi]
        nz_mask = r_vec > 0
        n_nz = int(nz_mask.sum())
        if n_nz < 2:
            continue

        if n_nz >= X_abund.shape[1] + 2:
            Xa = X_abund[nz_mask]
            ya = Y_norm[gi, nz_mask]
            xtx = Xa.T @ Xa
            if np.linalg.cond(xtx) < 1e10:
                xtx_inv = np.linalg.pinv(xtx)
                beta = xtx_inv @ (Xa.T @ ya)
                df_res = max(1, n_nz - Xa.shape[1])
                s2 = float(np.sum((ya - Xa @ beta) ** 2)) / df_res
                se = np.sqrt(np.maximum(np.diag(xtx_inv) * s2, 1e-12))
                for k_idx, (mcol, mval, mname) in enumerate(col_specs, start=1):
                    abund_rows.append(
                        {
                            "feature": str(feat),
                            "metadata": mcol,
                            "value": mval,
                            "name": mname,
                            "_k_idx": k_idx,
                            "_df_res": df_res,
                            "coef": float(beta[k_idx]),
                            "stderr": float(se[k_idx]),
                            "model": "abundance",
                            "N": N,
                            "N_not_zero": n_nz,
                        }
                    )

        if 2 <= n_nz <= N - 2:
            yp = nz_mask.astype(float)
            bp = np.zeros(X_prev.shape[1], dtype=float)
            bp[0] = math.log((n_nz + 0.5) / (N - n_nz + 0.5))
            pen = np.diag([0.0] + [0.1] * (X_prev.shape[1] - 1))
            for _ in range(15):
                eta = np.clip(X_prev @ bp, -18.0, 18.0)
                mu = 1.0 / (1.0 + np.exp(-eta))
                w = np.maximum(mu * (1.0 - mu), 1e-6)
                grad = X_prev.T @ (yp - mu) - pen @ bp
                hess = (X_prev.T * w) @ X_prev + pen
                step = np.linalg.solve(hess, grad)
                bp += step
                if float(np.max(np.abs(step))) < 1e-5:
                    break
            eta = np.clip(X_prev @ bp, -18.0, 18.0)
            mu = 1.0 / (1.0 + np.exp(-eta))
            w = np.maximum(mu * (1.0 - mu), 1e-6)
            cov_p = np.linalg.pinv((X_prev.T * w) @ X_prev + pen)
            se_p = np.sqrt(np.maximum(np.diag(cov_p), 1e-12))
            for k_idx, (mcol, mval, mname) in enumerate(col_specs, start=1):
                z_stat = float(bp[k_idx] / se_p[k_idx])
                pval_p = float(2.0 * stats.norm.sf(abs(z_stat)))
                prev_rows.append(
                    {
                        "feature": str(feat),
                        "metadata": mcol,
                        "value": mval,
                        "name": mname,
                        "coef": round(float(bp[k_idx]), 6),
                        "stderr": round(float(se_p[k_idx]), 6),
                        "pval_individual": pval_p,
                        "model": "prevalence",
                        "N": N,
                        "N_not_zero": n_nz,
                    }
                )

    # Apply MaAsLin3 compositional median-shift centering per predictor across features (>= 10 features)
    results: list[dict[str, Any]] = []
    if abund_rows:
        med_by_k: dict[int, float] = {}
        if do_median_shift:
            for k_idx in range(1, len(col_specs) + 1):
                vals_k = [r["coef"] for r in abund_rows if r["_k_idx"] == k_idx]
                med_by_k[k_idx] = float(np.median(vals_k)) if len(vals_k) >= 10 else 0.0
        for r in abund_rows:
            c_adj = r["coef"] - med_by_k.get(r["_k_idx"], 0.0)
            t_stat = float(c_adj / r["stderr"])
            pval = float(2.0 * stats.t.sf(abs(t_stat), df=r["_df_res"]))
            results.append(
                {
                    "feature": r["feature"],
                    "metadata": r["metadata"],
                    "value": r["value"],
                    "name": r["name"],
                    "coef": round(c_adj, 6),
                    "stderr": round(r["stderr"], 6),
                    "pval_individual": pval,
                    "model": "abundance",
                    "N": r["N"],
                    "N_not_zero": r["N_not_zero"],
                }
            )
    results.extend(prev_rows)

    all_df = pd.DataFrame(results)
    if all_df.empty:
        return empty, empty.copy()

    _, qvals, _, _ = multipletests(all_df["pval_individual"].to_numpy(dtype=float), method="fdr_bh")
    all_df["qval_individual"] = qvals
    all_df = all_df.sort_values(["qval_individual", "pval_individual"], kind="mergesort").reset_index(drop=True)
    sig_df = all_df[all_df["qval_individual"] <= float(max_qval)].reset_index(drop=True)
    return all_df, sig_df
