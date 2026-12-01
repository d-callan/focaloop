"""MetaLoop Amplicon Engine (Stages A1-A6):

  - A1: Multiplexed EMP / inline barcode demultiplexing (C99 meta_demux_emp)
  - A2: Primer/EE filtering, quality-aware dovetail PE overlap merging, 3' read-through clipping
  - A3: DADA2-style C99 division-partitioning ASV denoising + ONT long-read centroid consensus polishing
        + unequal-length Uchime-style bimera removal + out-of-sample holdout read quantification
  - A4: OpenMP 8-mer weighted k-NN bootstrap taxonomic classification with hierarchical truncation
  - A5: MAFFT + FastTree midpoint-rooted phylogeny (with flagged 6-mer UPGMA fallback),
        multivariate-hypergeometric rarefaction, Faith's PD, Shannon, Pielou, Bray-Curtis, Jaccard,
        Weighted & Unweighted UniFrac, pseudocount-CLR Aitchison, and Anderson PERMANOVA
  - A6: decontam-style negative/positive control decontamination, zero-aware MMUPHin-style empirical-Bayes
        batch adjustment, and two-part MaAsLin3-like OLS abundance + logistic prevalence models
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import difflib
import gzip
import hashlib
import math
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Sequence
import uuid
import warnings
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


_DNA_COMP = str.maketrans("ACGTacgtUuNn", "TGCAtgcaAaNn")


def _revcomp_py(s: str) -> str:
    return s.translate(_DNA_COMP)[::-1]


_BASE_LUT = np.full(256, -1, dtype=np.int8)
for _ch, _val in ((b"A", 0), (b"C", 1), (b"G", 2), (b"T", 3), (b"U", 3), (b"a", 0), (b"c", 1), (b"g", 2), (b"t", 3), (b"u", 3)):
    _BASE_LUT[_ch[0]] = _val


def _canonical_minimizer_sketch(
    seq: str,
    k: int = 11,
    w: int = 5,
    *,
    stride: int | None = None,
    hpc: bool = True,
) -> np.ndarray:
    """Encode homopolymer-compressed canonical (k, w) windowed minimizers into a sorted unique uint64 array."""
    raw = np.frombuffer(seq.encode("ascii", errors="ignore"), dtype=np.uint8)
    if raw.size < k:
        return np.empty(0, dtype=np.uint64)
    b = _BASE_LUT[raw]
    b_valid = b[b >= 0]
    if hpc and b_valid.size > 1:
        keep = np.empty(b_valid.size, dtype=bool)
        keep[0] = True
        keep[1:] = b_valid[1:] != b_valid[:-1]
        b_seq = b_valid[keep]
    else:
        b_seq = b_valid
    n = int(b_seq.size)
    if n < k:
        return np.empty(0, dtype=np.uint64)

    n_km = n - k + 1
    idx = np.arange(n_km, dtype=np.int64)
    fk = np.zeros(n_km, dtype=np.uint64)
    rk = np.zeros(n_km, dtype=np.uint64)
    for j in range(k):
        ub = b_seq[idx + j].astype(np.uint64)
        fk = (fk << np.uint64(2)) | ub
        rk = rk | ((np.uint64(3) - ub) << np.uint64(2 * j))
    ck = np.minimum(fk, rk)

    eff_w = max(1, int(stride if stride is not None else w))
    if eff_w <= 1:
        return np.unique(ck)

    # Bijective 64-bit SplitMix64 hash so minimizer selection has zero lexicographic poly-A bias
    h = ck ^ (ck >> np.uint64(30))
    h = h * np.uint64(0xBF58476D1CE4E5B9)
    h = h ^ (h >> np.uint64(27))
    h = h * np.uint64(0x94D049BB133111EB)
    h = h ^ (h >> np.uint64(31))

    if n_km <= eff_w:
        return np.array([ck[int(np.argmin(h))]], dtype=np.uint64)

    n_win = n_km - eff_w + 1
    win_h = np.lib.stride_tricks.sliding_window_view(h, eff_w)
    min_off = np.argmin(win_h, axis=1)
    sel_idx = np.arange(n_win, dtype=np.int64) + min_off
    return np.unique(ck[sel_idx])


def _sketch_overlap(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    inter = int(np.intersect1d(a, b, assume_unique=True).size)
    return inter / float(max(1, min(int(a.size), int(b.size))))


def _build_unique_kmer_index(ref: str, k: int = 9) -> dict[str, int]:
    """Index unique k-mers in ref -> 0-based position for sub-millisecond anchored ONT alignment."""
    n = len(ref)
    if n < k:
        return {}
    seen: dict[str, int] = {}
    dup: set[str] = set()
    for p in range(n - k + 1):
        km = ref[p : p + k]
        if km in dup:
            continue
        if km in seen:
            del seen[km]
            dup.add(km)
        else:
            seen[km] = p
    return seen


def _anchored_ont_opcodes(
    ref: str,
    qry: str,
    ref_idx: dict[str, int] | None = None,
    k: int = 9,
) -> list[tuple[str, int, int, int, int]]:
    """Compute exact collinear alignment opcodes by DP-chaining unique k-mer anchors and running DP on inter-anchor gaps."""
    lr = len(ref)
    lq = len(qry)
    if lr < 120 or lq < 120:
        return difflib.SequenceMatcher(None, ref, qry, autojunk=False).get_opcodes()
    if ref_idx is None:
        ref_idx = _build_unique_kmer_index(ref, k=k)
    max_diag_drift = max(120, int(0.14 * max(lr, lq)))
    raw_hits: list[tuple[int, int]] = []
    end_j = lq - k
    j = 0
    while j <= end_j:
        i = ref_idx.get(qry[j : j + k], -1)
        if i >= 0 and abs(i - j) <= max_diag_drift:
            raw_hits.append((i, j))
            j += max(1, k // 2)
        else:
            j += 1

    anchors: list[tuple[int, int]] = []
    if len(raw_hits) >= 3:
        if len(raw_hits) > 450:
            step_h = max(1, len(raw_hits) // 450)
            raw_hits = raw_hits[::step_h]
        m_h = len(raw_hits)
        dp_sc = [k] * m_h
        dp_prv = [-1] * m_h
        best_end = 0
        for u in range(m_h):
            iu, ju = raw_hits[u]
            lo_v = max(0, u - 28)
            for v in range(u - 1, lo_v - 1, -1):
                iv, jv = raw_hits[v]
                di = iu - iv
                dj = ju - jv
                if di < k or dj < k:
                    continue
                drift = abs(di - dj)
                span_max = max(di, dj)
                if drift > max(28, int(0.25 * span_max)):
                    continue
                cand = dp_sc[v] + k - (drift >> 1)
                if cand > dp_sc[u]:
                    dp_sc[u] = cand
                    dp_prv[u] = v
            if dp_sc[u] > dp_sc[best_end]:
                best_end = u
        cur = best_end
        while cur >= 0:
            anchors.append(raw_hits[cur])
            cur = dp_prv[cur]
        anchors.reverse()

    if len(anchors) < 3:
        return difflib.SequenceMatcher(None, ref, qry, autojunk=False).get_opcodes()

    ops: list[tuple[str, int, int, int, int]] = []

    def _emit_gap(gi1: int, gi2: int, gj1: int, gj2: int) -> None:
        if gi1 == gi2 and gj1 == gj2:
            return
        if gi1 == gi2:
            ops.append(("insert", gi1, gi1, gj1, gj2))
            return
        if gj1 == gj2:
            ops.append(("delete", gi1, gi2, gj1, gj1))
            return
        if (gi2 - gi1) == (gj2 - gj1):
            if ref[gi1:gi2] == qry[gj1:gj2]:
                ops.append(("equal", gi1, gi2, gj1, gj2))
            else:
                ops.append(("replace", gi1, gi2, gj1, gj2))
            return
        for t_g, a1, a2, b1, b2 in difflib.SequenceMatcher(
            None, ref[gi1:gi2], qry[gj1:gj2], autojunk=False
        ).get_opcodes():
            ops.append((t_g, gi1 + a1, gi1 + a2, gj1 + b1, gj1 + b2))

    ci = 0
    cj = 0
    for ai, aj in anchors:
        _emit_gap(ci, ai, cj, aj)
        ops.append(("equal", ai, ai + k, aj, aj + k))
        ci = ai + k
        cj = aj + k
    _emit_gap(ci, lr, cj, lq)
    return ops


def _fast_ont_seq_identity(a: str, b: str, a_idx: dict[str, int] | None = None) -> float:
    """Compute pairwise nucleotide identity 2*M / (len(a)+len(b)) via anchored gap alignment."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    matches = 0
    for tag, i1, i2, j1, j2 in _anchored_ont_opcodes(a, b, ref_idx=a_idx):
        if tag == "equal":
            matches += i2 - i1
        elif tag == "replace":
            cl = min(i2 - i1, j2 - j1)
            sa = a[i1 : i1 + cl]
            sb = b[j1 : j1 + cl]
            for ca, cb in zip(sa, sb):
                if ca == cb:
                    matches += 1
    return (2.0 * matches) / float(len(a) + len(b))


def _polish_against_backbone(backbone: str, subset_reads_q: list[tuple[str, str]]) -> str:
    """Single Phred-weighted column + left-normalized homopolymer indel consensus pass against backbone."""
    L = len(backbone)
    if L == 0:
        return ""
    bb_idx = _build_unique_kmer_index(backbone, k=9)
    base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    col_w = np.zeros((L, 5), dtype=float)  # A, C, G, T, del
    ins_votes: dict[int, dict[str, float]] = {}

    def _record_ins(pos_b: int, ins_s: str, ins_w: float) -> None:
        if not ins_s:
            return
        # Left-normalize homopolymer insertions so votes across a homopolymer run never split
        if len(set(ins_s)) == 1:
            ch = ins_s[0]
            while pos_b > 0 and backbone[pos_b - 1] == ch:
                pos_b -= 1
        bucket = ins_votes.setdefault(pos_b, {})
        bucket[ins_s] = bucket.get(ins_s, 0.0) + ins_w

    tot_read_w = 0.0
    for sq, ql in subset_reads_q:
        q_arr = [max(2, min(40, ord(c) - 33)) for c in ql]
        mean_w = float(np.mean(q_arr)) if q_arr else 15.0
        tot_read_w += mean_w
        for tag, i1, i2, j1, j2 in _anchored_ont_opcodes(backbone, sq, ref_idx=bb_idx):
            if tag == "equal":
                for off in range(i2 - i1):
                    bi = base_map.get(sq[j1 + off], -1)
                    if bi >= 0:
                        col_w[i1 + off, bi] += float(q_arr[j1 + off])
            elif tag == "replace":
                span_b = i2 - i1
                span_q = j2 - j1
                common_l = min(span_b, span_q)
                for off in range(common_l):
                    bi = base_map.get(sq[j1 + off], -1)
                    if bi >= 0:
                        col_w[i1 + off, bi] += float(q_arr[j1 + off])
                for off in range(common_l, span_b):
                    col_w[i1 + off, 4] += mean_w
                if span_q > common_l:
                    ins_s = sq[j1 + common_l : j2]
                    ins_w = float(np.mean(q_arr[j1 + common_l : j2]))
                    _record_ins(i2, ins_s, ins_w)
            elif tag == "delete":
                for pos in range(i1, i2):
                    col_w[pos, 4] += mean_w
            elif tag == "insert":
                ins_s = sq[j1:j2]
                ins_w = float(np.mean(q_arr[j1:j2])) if j2 > j1 else mean_w
                _record_ins(i1, ins_s, ins_w)

    bases = "ACGT"
    out_chars: list[str] = []
    for pos in range(L):
        if pos in ins_votes:
            best_ins, best_iw = max(ins_votes[pos].items(), key=lambda kv: (round(kv[1], 6), kv[0]))
            if best_iw > 0.48 * tot_read_w:
                out_chars.append(best_ins)
        acgt_sum = float(col_w[pos, :4].sum())
        if acgt_sum >= col_w[pos, 4] and acgt_sum > 0.0:
            out_chars.append(bases[int(np.argmax(col_w[pos, :4]))])
    if L in ins_votes:
        best_ins, best_iw = max(ins_votes[L].items(), key=lambda kv: (round(kv[1], 6), kv[0]))
        if best_iw > 0.48 * tot_read_w:
            out_chars.append(best_ins)
    return "".join(out_chars)


def _polish_ont_cluster(reads_q: list[tuple[str, str]], max_align_reads: int = 64) -> str:
    """Two-pass iterative Phred-weighted column + indel consensus across noisy ONT long-read amplicons."""
    if not reads_q:
        return ""
    if len(reads_q) == 1:
        return reads_q[0][0]

    lens = np.array([len(s) for s, _ in reads_q], dtype=float)
    med_l = float(np.median(lens))
    scored: list[tuple[float, bytes, int]] = []
    for idx_r, (sq, ql) in enumerate(reads_q):
        mq = sum(max(2, ord(c) - 33) for c in ql) / float(max(1, len(ql)))
        len_pen = abs(len(sq) - med_l) / max(100.0, med_l)
        tie_h = hashlib.blake2b(sq.encode("ascii", errors="ignore"), digest_size=8).digest()
        scored.append((round(mq - 12.0 * len_pen, 6), tie_h, idx_r))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    subset_reads = [reads_q[idx_r] for _, _, idx_r in scored[:max_align_reads]]
    backbone = subset_reads[0][0]
    pass1 = _polish_against_backbone(backbone, subset_reads)
    if not pass1 or pass1 == backbone or len(subset_reads) < 3:
        return pass1 or backbone
    pass2 = _polish_against_backbone(pass1, subset_reads)
    return pass2 or pass1


def _is_homopolymer_flank(backbone: str, pos: int, base_char: str) -> bool:
    """Return True when pos sits inside or adjacent to a >=3-base homopolymer run of base_char."""
    n = len(backbone)
    lo = max(0, pos - 3)
    hi = min(n, pos + 4)
    window = backbone[lo:hi]
    return (base_char * 3) in window


def _split_ont_cluster_by_linked_snps(
    reads_q: list[tuple[str, str]],
    min_abundance: int,
    depth: int = 0,
) -> list[tuple[str, int]]:
    """Iteratively split coarse ONT clusters when >=1% co-segregating multi-site SNPs indicate distinct congeneric templates."""
    cons = _polish_ont_cluster(reads_q)
    if not cons:
        return []
    n_reads = len(reads_q)
    min_child = max(int(min_abundance), 4)
    L = len(cons)
    if depth >= 3 or n_reads < 2 * min_child or L < 200:
        return [(cons, n_reads)]

    # Sample up to 160 reads uniformly via sequence hash so input file sorting never biases subsampling
    order_idx = sorted(
        range(n_reads),
        key=lambda i: hashlib.blake2b(reads_q[i][0].encode("ascii", errors="ignore"), digest_size=8).digest(),
    )
    sub_idx = order_idx[: min(n_reads, 160)]
    m_sub = len(sub_idx)
    base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    bases_str = "ACGT"
    allele_mat = np.full((m_sub, L), -1, dtype=np.int8)
    cons_idx = _build_unique_kmer_index(cons, k=9)

    for r_row, orig_i in enumerate(sub_idx):
        sq = reads_q[orig_i][0]
        for tag, i1, i2, j1, j2 in _anchored_ont_opcodes(cons, sq, ref_idx=cons_idx):
            if tag == "equal":
                for off in range(i2 - i1):
                    allele_mat[r_row, i1 + off] = base_map.get(sq[j1 + off], -1)
            elif tag == "replace" and (i2 - i1) == (j2 - j1):
                for off in range(i2 - i1):
                    allele_mat[r_row, i1 + off] = base_map.get(sq[j1 + off], -1)

    cand_cols: list[tuple[int, int, int]] = []
    for pos in range(L):
        col = allele_mat[:, pos]
        valid = col[col >= 0]
        n_cov = int(valid.size)
        if n_cov < max(8, int(0.50 * m_sub)):
            continue
        cnts = np.bincount(valid, minlength=4)
        order_b = np.argsort(-cnts)
        b1, b2 = int(order_b[0]), int(order_b[1])
        c2 = int(cnts[b2])
        if c2 < max(3, int(0.10 * n_cov)):
            continue
        if _is_homopolymer_flank(cons, pos, bases_str[b1]) or _is_homopolymer_flank(cons, pos, bases_str[b2]):
            continue
        pval = float(stats.binomtest(c2, n_cov, p=0.035, alternative="greater").pvalue)
        if pval < 2e-3:
            cand_cols.append((pos, b1, b2))

    min_coseg = max(5, int(0.006 * L))
    if len(cand_cols) < min_coseg:
        return [(cons, n_reads)]

    n_sites = len(cand_cols)
    Z = np.zeros((m_sub, n_sites), dtype=np.float64)
    for s_i, (pos, b1, b2) in enumerate(cand_cols):
        col = allele_mat[:, pos]
        Z[col == b2, s_i] = 1.0
        Z[col == b1, s_i] = -1.0

    Z_centered = Z - Z.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Z_centered, full_matrices=False)
    proj = Z_centered @ vt[0]
    grp = (proj > 0.0).astype(np.int8)
    for _ in range(3):
        if int((grp == 0).sum()) < 2 or int((grp == 1).sum()) < 2:
            break
        mu0 = Z[grp == 0].mean(axis=0)
        mu1 = Z[grp == 1].mean(axis=0)
        d0 = np.sum((Z - mu0) ** 2, axis=1)
        d1 = np.sum((Z - mu1) ** 2, axis=1)
        grp = (d1 < d0).astype(np.int8)

    n0 = int((grp == 0).sum())
    n1 = int((grp == 1).sum())
    if n0 < min_child or n1 < min_child:
        return [(cons, n_reads)]

    coseg = 0
    for s_i in range(n_sites):
        col_z = Z[:, s_i]
        m0 = col_z[grp == 0]
        m1 = col_z[grp == 1]
        obs0 = m0[m0 != 0.0]
        obs1 = m1[m1 != 0.0]
        if obs0.size >= 3 and obs1.size >= 3:
            f0 = float((obs0 > 0.0).mean())
            f1 = float((obs1 > 0.0).mean())
            if abs(f1 - f0) >= 0.50:
                coseg += 1

    if coseg < min_coseg:
        return [(cons, n_reads)]

    seed0 = [reads_q[sub_idx[r]] for r in range(m_sub) if grp[r] == 0]
    seed1 = [reads_q[sub_idx[r]] for r in range(m_sub) if grp[r] == 1]
    cons0 = _polish_ont_cluster(seed0)
    cons1 = _polish_ont_cluster(seed1)
    if not cons0 or not cons1:
        return [(cons, n_reads)]
    c0_idx = _build_unique_kmer_index(cons0, k=9)
    if _fast_ont_seq_identity(cons0, cons1, a_idx=c0_idx) > 0.993:
        return [(cons, n_reads)]
    if cons1 < cons0:
        cons0, cons1 = cons1, cons0
        c0_idx = _build_unique_kmer_index(cons0, k=9)
    c1_idx = _build_unique_kmer_index(cons1, k=9)

    # Assign all reads to the closer polished template via discriminating 13-mers with anchored identity tie-breaker
    km0 = {cons0[p : p + 13] for p in range(max(0, len(cons0) - 12))}
    km1 = {cons1[p : p + 13] for p in range(max(0, len(cons1) - 12))}
    only0 = km0 - km1
    only1 = km1 - km0

    child0: list[tuple[str, str]] = []
    child1: list[tuple[str, str]] = []
    for sq, ql in reads_q:
        h0 = 0
        h1 = 0
        for p in range(0, max(0, len(sq) - 12), 2):
            km = sq[p : p + 13]
            if km in only0:
                h0 += 1
            elif km in only1:
                h1 += 1
        if h0 > h1:
            child0.append((sq, ql))
        elif h1 > h0:
            child1.append((sq, ql))
        else:
            s0 = _fast_ont_seq_identity(cons0, sq, a_idx=c0_idx)
            s1 = _fast_ont_seq_identity(cons1, sq, a_idx=c1_idx)
            if s0 >= s1:
                child0.append((sq, ql))
            else:
                child1.append((sq, ql))

    if len(child0) < min_child or len(child1) < min_child:
        return [(cons, n_reads)]

    return (
        _split_ont_cluster_by_linked_snps(child0, min_abundance=min_abundance, depth=depth + 1)
        + _split_ont_cluster_by_linked_snps(child1, min_abundance=min_abundance, depth=depth + 1)
    )


def _probe_filtered_chemistry(filt_fq: Path, max_probe: int = 250) -> tuple[float, float]:
    """Return (median_len, mean_phred) on up to max_probe filtered FASTQ records."""
    lens: list[int] = []
    q_sum = 0
    q_cnt = 0
    with open_text_any(filt_fq) as fh:
        for l_idx, ln in enumerate(fh):
            mod = l_idx & 3
            if mod == 1:
                s = ln.strip()
                lens.append(len(s))
            elif mod == 3:
                q = ln.strip()
                q_sum += sum(max(0, ord(c) - 33) for c in q)
                q_cnt += len(q)
                if len(lens) >= max_probe:
                    break
    if not lens:
        return 0.0, 40.0
    return float(np.median(lens)), (q_sum / float(max(1, q_cnt)))


def _denoise_ont_long_read_fastq(filt_fq: Path, min_abundance: int = 2) -> tuple[pd.DataFrame, int, int]:
    """Cluster and consensus-polish ONT long-read amplicons via HPC (k=11, w=5) windowed minimizers."""
    reads_q: list[tuple[str, str]] = []
    with open_text_any(filt_fq) as fh:
        cur_s = ""
        for l_idx, ln in enumerate(fh):
            mod = l_idx & 3
            if mod == 1:
                cur_s = ln.strip().upper().replace("U", "T")
            elif mod == 3:
                cur_q = ln.strip()
                if cur_s and len(cur_q) == len(cur_s):
                    reads_q.append((cur_s, cur_q))

    n_tot = len(reads_q)
    if n_tot == 0:
        return pd.DataFrame(columns=["sequence", "abundance", "is_chimera"]), 0, 0

    sketches = [_canonical_minimizer_sketch(s, k=11, w=5) for s, _ in reads_q]
    n_probe = min(n_tot, 400)
    # Sample probe indices uniformly via sequence hash rather than file position
    probe_order = sorted(
        range(n_tot),
        key=lambda i: hashlib.blake2b(reads_q[i][0].encode("ascii", errors="ignore"), digest_size=8).digest(),
    )
    probe_idx = probe_order[:n_probe]

    # Estimate neighborhood density so true biological templates seed centroids before outlier reads
    densities = np.zeros(len(probe_idx), dtype=int)
    for a_i, r_a in enumerate(probe_idx):
        ka = sketches[r_a]
        if ka.size == 0:
            continue
        for b_i in range(a_i + 1, len(probe_idx)):
            kb = sketches[probe_idx[b_i]]
            if kb.size == 0:
                continue
            if _sketch_overlap(ka, kb) >= 0.25:
                densities[a_i] += 1
                densities[b_i] += 1

    seed_order = [
        probe_idx[i]
        for i in sorted(
            range(len(probe_idx)),
            key=lambda i: (-int(densities[i]), reads_q[probe_idx[i]][0]),
        )
        if int(densities[i]) >= 1
    ]
    if not seed_order:
        seed_order = [
            probe_idx[i]
            for i in sorted(
                range(len(probe_idx)),
                key=lambda i: (-int(densities[i]), reads_q[probe_idx[i]][0]),
            )
        ]

    centroid_sketches: list[np.ndarray] = []
    for r_i in seed_order:
        kr = sketches[r_i]
        if kr.size == 0:
            continue
        if any(_sketch_overlap(kr, ck) >= 0.28 for ck in centroid_sketches):
            continue
        centroid_sketches.append(kr)
        if len(centroid_sketches) >= 128:
            break
    if not centroid_sketches:
        centroid_sketches.append(sketches[0])

    # Round 1: assign reads to noisy medoid centroids, then polish initial cluster consensuses
    clusters_r1: list[list[tuple[str, str]]] = [[] for _ in centroid_sketches]
    for (sq, ql), kr in zip(reads_q, sketches):
        if kr.size == 0:
            continue
        best_c = -1
        best_sim = 0.16
        for c_i, ck in enumerate(centroid_sketches):
            sim = _sketch_overlap(kr, ck)
            if sim > best_sim:
                best_sim = sim
                best_c = c_i
        if best_c >= 0:
            clusters_r1[best_c].append((sq, ql))

    refined_sketches: list[np.ndarray] = []
    for cl in clusters_r1:
        if len(cl) < max(2, min_abundance // 2):
            continue
        pre_cons = _polish_ont_cluster(cl, max_align_reads=32)
        if not pre_cons:
            continue
        pk = _canonical_minimizer_sketch(pre_cons, k=11, w=5)
        if pk.size == 0:
            continue
        if any(_sketch_overlap(pk, rk) >= 0.85 for rk in refined_sketches):
            continue
        refined_sketches.append(pk)

    active_sketches = refined_sketches if refined_sketches else centroid_sketches
    clusters: list[list[tuple[str, str]]] = [[] for _ in active_sketches]
    min_assign_sim = 0.20 if refined_sketches else 0.16
    for (sq, ql), kr in zip(reads_q, sketches):
        if kr.size == 0:
            continue
        best_c = -1
        best_sim = min_assign_sim
        for c_i, ck in enumerate(active_sketches):
            sim = _sketch_overlap(kr, ck)
            if sim > best_sim:
                best_sim = sim
                best_c = c_i
        if best_c >= 0:
            clusters[best_c].append((sq, ql))

    polished: list[tuple[str, int]] = []
    for cl in clusters:
        if len(cl) < min_abundance:
            continue
        for sub_cons, sub_cnt in _split_ont_cluster_by_linked_snps(cl, min_abundance=min_abundance):
            if sub_cons and sub_cnt >= min_abundance:
                polished.append((sub_cons, sub_cnt))
    polished.sort(key=lambda kv: (-kv[1], kv[0]))

    # Merge polished centroids only when pairwise alignment identity is >= 99.3% (preserving 1-2% congeneric species)
    merged: list[list[Any]] = []
    for sq, cnt in polished:
        sq_sk = _canonical_minimizer_sketch(sq, k=11, w=5)
        matched_m = None
        for m_entry in merged:
            ref_s = m_entry[0]
            if abs(len(sq) - len(ref_s)) <= 0.03 * max(len(sq), len(ref_s)):
                if _sketch_overlap(sq_sk, m_entry[2]) >= 0.70:
                    if _fast_ont_seq_identity(ref_s, sq, a_idx=m_entry[3]) >= 0.993:
                        matched_m = m_entry
                        break
        if matched_m is not None:
            matched_m[1] += cnt
        else:
            merged.append([sq, cnt, sq_sk, _build_unique_kmer_index(sq, k=9)])

    rows = [{"sequence": m[0], "abundance": int(m[1]), "is_chimera": 0} for m in merged]
    tot_assigned = sum(r["abundance"] for r in rows)
    return pd.DataFrame(rows, columns=["sequence", "abundance", "is_chimera"]), tot_assigned, tot_assigned


def filter_amplicon_sample_to_fastq(
    sample: SampleReadInput,
    out_filt_fq: Path,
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
    max_mismatch_frac: float = 0.08,
    chemistry: str = "auto",
    fwd_primer: str = "",
    rev_primer: str = "",
) -> tuple[dict[str, int], bool]:
    """Filter/merge a single amplicon sample (or wave delta) to out_filt_fq and return (stats_dict, is_ont_sample)."""
    lib, _ = load_meta_core()
    out_filt_fq.parent.mkdir(parents=True, exist_ok=True)
    force_ont = str(chemistry or "").strip().lower() in ("ont", "ont_hq", "ont_legacy")
    if not sample.r1.is_file() or sample.r1.stat().st_size == 0:
        return {"input": 0, "filtered": 0, "merged": 0}, force_ont

    eff_trunc_q = 0 if force_ont else int(trunc_q)
    eff_ee_f = -0.12 if force_ont else float(max_ee_f)
    fcfg = MetaFilterConfigC(
        trim_left_f=int(trim_left_f),
        trim_left_r=int(trim_left_r),
        trunc_len_f=int(trunc_len_f),
        trunc_len_r=int(trunc_len_r),
        min_len=int(min_len),
        max_n=0,
        max_ee_f=eff_ee_f,
        max_ee_r=float(max_ee_r),
        trunc_q=eff_trunc_q,
        min_overlap=int(min_overlap),
        max_mismatch_frac=float(max_mismatch_frac),
        fwd_primer=fwd_primer.encode("ascii") if fwd_primer else None,
        rev_primer=rev_primer.encode("ascii") if rev_primer else None,
    )
    fst = MetaFilterStatsC()
    is_pe = sample.r2 is not None and sample.r2.is_file()
    if is_pe:
        rc = lib.meta_filter_and_merge_pe(
            str(sample.r1).encode("utf-8"),
            str(sample.r2).encode("utf-8"),
            str(out_filt_fq).encode("utf-8"),
            ctypes.byref(fcfg),
            ctypes.byref(fst),
        )
    else:
        rc = lib.meta_filter_se(
            str(sample.r1).encode("utf-8"),
            str(out_filt_fq).encode("utf-8"),
            ctypes.byref(fcfg),
            ctypes.byref(fst),
        )
        if rc == 0 and not force_ont and int(fst.input_reads) >= 20 and int(fst.filtered_reads) < int(fst.input_reads) // 5:
            med_raw, mq_raw = _probe_filtered_chemistry(sample.r1, max_probe=100)
            if med_raw >= 600.0 and mq_raw < 22.0:
                fcfg.trunc_q = 0
                fcfg.max_ee_f = -0.12
                rc = lib.meta_filter_se(
                    str(sample.r1).encode("utf-8"),
                    str(out_filt_fq).encode("utf-8"),
                    ctypes.byref(fcfg),
                    ctypes.byref(fst),
                )
    if rc != 0:
        raise RuntimeError(f"Amplicon read filtering or paired-end check failed on sample {sample.sample_id}")

    is_ont_sample = force_ont
    if not is_pe and not is_ont_sample and out_filt_fq.is_file() and int(fst.merged_reads) > 0:
        med_l, mq_l = _probe_filtered_chemistry(out_filt_fq, max_probe=200)
        if med_l >= 600.0 and mq_l < 22.0:
            is_ont_sample = True
    return {
        "input": int(fst.input_reads),
        "filtered": int(fst.filtered_reads),
        "merged": int(fst.merged_reads),
    }, is_ont_sample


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
    max_mismatch_frac: float = 0.08,
    chemistry: str = "auto",
    fwd_primer: str = "",
    rev_primer: str = "",
    omega_a: float = 1e-40,
    min_abundance: int = 2,
    use_md5_ids: bool = False,
    threads: int = 4,
    prebuilt_filtered: dict[str, tuple[Path, dict[str, int], bool]] | None = None,
) -> tuple[FeatureTableBundle, pd.DataFrame]:
    """Run C99 filtering, quality-aware PE merging, DADA2-style ASV inference (or ONT consensus clustering), and chimera removal."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)
    force_ont = str(chemistry or "").strip().lower() in ("ont", "ont_hq", "ont_legacy")

    def _process_one(idx_and_sample: tuple[int, SampleReadInput]) -> tuple[str, pd.DataFrame, dict[str, int], bool]:
        idx, s = idx_and_sample
        sdir = work_dir / f"asv_{idx}_{sanitize_identifier(s.sample_id)}"
        sdir.mkdir(parents=True, exist_ok=True)
        asv_tsv = sdir / "asvs.tsv"

        pre_entry = prebuilt_filtered.get(s.sample_id) if prebuilt_filtered is not None else None
        keep_filt = pre_entry is not None
        if pre_entry is not None:
            filt_fq, fstats_d, pre_ont = pre_entry
            in_cnt = int(fstats_d.get("input", 0))
            fl_cnt = int(fstats_d.get("filtered", 0))
            mg_cnt = int(fstats_d.get("merged", 0))
            if mg_cnt == 0 or not filt_fq.is_file() or filt_fq.stat().st_size == 0:
                empty_df = pd.DataFrame(columns=["sequence", "abundance", "is_chimera"])
                return s.sample_id, empty_df, {
                    "sample_id": s.sample_id, "input": in_cnt, "filtered": fl_cnt, "denoised": 0,
                    "denoisedF": 0, "denoisedR": 0, "merged": mg_cnt, "nonchim": 0,
                }, bool(pre_ont or force_ont)
            is_ont_sample = bool(pre_ont or force_ont)
        else:
            filt_fq = sdir / "filtered.fastq.gz"
            if not s.r1.is_file() or s.r1.stat().st_size == 0:
                empty_df = pd.DataFrame(columns=["sequence", "abundance", "is_chimera"])
                return s.sample_id, empty_df, {
                    "sample_id": s.sample_id, "input": 0, "filtered": 0, "denoised": 0,
                    "denoisedF": 0, "denoisedR": 0, "merged": 0, "nonchim": 0,
                }, False
            fstats_d, is_ont_sample = filter_amplicon_sample_to_fastq(
                s,
                filt_fq,
                trim_left_f=trim_left_f,
                trim_left_r=trim_left_r,
                trunc_len_f=trunc_len_f,
                trunc_len_r=trunc_len_r,
                min_len=min_len,
                max_ee_f=max_ee_f,
                max_ee_r=max_ee_r,
                trunc_q=trunc_q,
                min_overlap=min_overlap,
                max_mismatch_frac=max_mismatch_frac,
                chemistry=chemistry,
                fwd_primer=fwd_primer,
                rev_primer=rev_primer,
            )
            in_cnt = int(fstats_d["input"])
            fl_cnt = int(fstats_d["filtered"])
            mg_cnt = int(fstats_d["merged"])

        eff_min_abund = 1 if mg_cnt < 100 else int(min_abundance)
        if is_ont_sample:
            df, den_val, nc_val = _denoise_ont_long_read_fastq(filt_fq, min_abundance=max(2, eff_min_abund))
            if not keep_filt:
                filt_fq.unlink(missing_ok=True)
        else:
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
            if not keep_filt:
                filt_fq.unlink(missing_ok=True)
            df = pd.read_csv(asv_tsv, sep="\t") if asv_tsv.is_file() else pd.DataFrame(columns=["sequence", "abundance", "is_chimera"])
            den_val = int(den_r.value)
            nc_val = int(nc_r.value)

        st_row = {
            "sample_id": s.sample_id,
            "input": in_cnt,
            "filtered": fl_cnt,
            "merged": mg_cnt,
            "denoised": int(den_val),
            "denoisedF": int(den_val),
            "denoisedR": int(den_val),
            "nonchim": int(nc_val),
        }
        return s.sample_id, df, st_row, is_ont_sample

    # Bound concurrent dereplication workers by available cgroup RAM (512 MiB per worker)
    mem_cap_workers = max(1, detect_memory_budget_bytes() // (512 * 1024 * 1024))
    max_w = max(1, min(int(threads), len(samples), int(mem_cap_workers)))

    sample_asvs: dict[str, pd.DataFrame] = {}
    stat_rows: list[dict[str, int]] = []
    any_ont = False
    with ThreadPoolExecutor(max_workers=max_w) as ex:
        for sid, df, st_row, was_ont in ex.map(_process_one, enumerate(samples)):
            sample_asvs[sid] = df
            stat_rows.append(st_row)
            if was_ont:
                any_ont = True

    if any_ont and len(samples) > 1:
        # Harmonize ONT polished consensus sequences across samples at >= 99.3% identity
        raw_tot: dict[str, int] = {}
        for df in sample_asvs.values():
            for row in df.itertuples(index=False):
                sq = str(row.sequence)
                raw_tot[sq] = raw_tot.get(sq, 0) + int(row.abundance)
        reps: list[tuple[str, np.ndarray, dict[str, int]]] = []
        seq_remap: dict[str, str] = {}
        for sq, _ in sorted(raw_tot.items(), key=lambda kv: (-kv[1], kv[0])):
            sq_sk = _canonical_minimizer_sketch(sq, k=11, w=5)
            hit_rep = None
            for rp, rp_sk, rp_idx in reps:
                if abs(len(sq) - len(rp)) <= 0.03 * max(len(sq), len(rp)):
                    if _sketch_overlap(sq_sk, rp_sk) >= 0.70 and _fast_ont_seq_identity(rp, sq, a_idx=rp_idx) >= 0.993:
                        hit_rep = rp
                        break
            if hit_rep is not None:
                seq_remap[sq] = hit_rep
            else:
                reps.append((sq, sq_sk, _build_unique_kmer_index(sq, k=9)))
                seq_remap[sq] = sq
        for sid, df in list(sample_asvs.items()):
            if not df.empty:
                df2 = df.copy()
                df2["sequence"] = df2["sequence"].map(lambda x: seq_remap.get(str(x), str(x)))
                sample_asvs[sid] = df2.groupby("sequence", as_index=False).agg({"abundance": "sum", "is_chimera": "min"})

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
    max_mismatch_frac: float = 0.08,
    fwd_primer: str = "",
    rev_primer: str = "",
) -> pd.DataFrame:
    """Quantify pre-partitioned holdout reads strictly against the discovered ASV catalog."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)
    fids = list(asv_sequences.keys())
    sids = [s.sample_id for s in hold_samples]
    mat = np.zeros((len(fids), len(sids)), dtype=np.int64)
    if not fids or not hold_samples:
        return pd.DataFrame(mat, index=fids, columns=sids)

    asv_lens = [len(s) for s in asv_sequences.values()]
    is_long_asv = bool(asv_lens and float(np.median(asv_lens)) >= 600.0)

    seq_to_row = {asv_sequences[fid]: i for i, fid in enumerate(fids)}
    seed_k = 17
    seed_index: dict[str, list[int]] = {}
    long_sketches: list[np.ndarray] = []
    for i, fid in enumerate(fids):
        sq = asv_sequences[fid]
        if len(sq) >= seed_k:
            span = max(0, len(sq) - seed_k)
            for off in {0, span // 4, span // 2, (3 * span) // 4, span}:
                seed_index.setdefault(sq[off : off + seed_k], []).append(i)
        if is_long_asv:
            long_sketches.append(_canonical_minimizer_sketch(sq, k=11, w=5))

    eff_ee_f = -0.12 if (is_long_asv and max_ee_f <= 5.0) else float(max_ee_f)
    eff_ee_r = -0.12 if (is_long_asv and max_ee_r <= 5.0) else float(max_ee_r)

    fcfg = MetaFilterConfigC(
        trim_left_f=int(trim_left_f),
        trim_left_r=int(trim_left_r),
        trunc_len_f=int(trunc_len_f),
        trunc_len_r=int(trunc_len_r),
        min_len=int(min_len),
        max_n=0,
        max_ee_f=eff_ee_f,
        max_ee_r=eff_ee_r,
        trunc_q=0 if is_long_asv else int(trunc_q),
        min_overlap=int(min_overlap),
        max_mismatch_frac=float(max_mismatch_frac),
        fwd_primer=fwd_primer.encode("ascii") if fwd_primer else None,
        rev_primer=rev_primer.encode("ascii") if rev_primer else None,
    )

    for j, s in enumerate(hold_samples):
        if not s.r1.is_file() or s.r1.stat().st_size == 0:
            continue
        filt_fq = work_dir / f"hold_{j}_{sanitize_identifier(s.sample_id)}.fastq.gz"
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
            filt_fq.unlink(missing_ok=True)
            raise RuntimeError(f"Holdout amplicon read filtering/merging failed for sample {s.sample_id!r} (rc={rc})")
        if not filt_fq.is_file():
            continue

        with open_text_any(filt_fq) as fh:
            ln_idx = 0
            for ln in fh:
                if ln_idx % 4 == 1:
                    sq = ln.strip().upper()
                    r_i = seq_to_row.get(sq)
                    if r_i is not None:
                        mat[r_i, j] += 1
                    elif is_long_asv and len(sq) >= 400 and long_sketches:
                        ks = _canonical_minimizer_sketch(sq, k=11, w=5)
                        if ks.size > 0:
                            best_i = -1
                            best_sim = 0.0
                            for ci, ref_ks in enumerate(long_sketches):
                                if ref_ks.size == 0:
                                    continue
                                sim = _sketch_overlap(ks, ref_ks)
                                if sim > best_sim:
                                    best_sim = sim
                                    best_i = ci
                            if best_i >= 0 and best_sim >= 0.32:
                                mat[best_i, j] += 1
                    elif len(sq) >= seed_k:
                        cands: set[int] = set()
                        span = max(0, len(sq) - seed_k)
                        for off in (0, span // 4, span // 2, (3 * span) // 4, span):
                            cands.update(seed_index.get(sq[off : off + seed_k], ()))
                        max_mm = max(3, int(len(sq) * 0.025))
                        best_i = -1
                        best_mm = max_mm + 1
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
# Stage A4: OpenMP 8-mer Weighted Bootstrap Taxonomic Classification
# ---------------------------------------------------------------------------

def parse_fasta_tax_header(raw_hdr: str) -> list[str]:
    """Parse SILVA, UNITE (`|`-delimited prefix before `k__`), Greengenes, or DADA2 FASTA headers into 7 ranks."""
    h = raw_hdr.strip().lstrip(">").strip()
    if not h:
        return [""] * 7
    if ";" in h:
        first_semi = h.find(";")
        prefix = h[:first_semi]
        if "|" in prefix:
            after_pipe = prefix.rsplit("|", 1)[-1].strip()
            if " " in after_pipe or "\t" in after_pipe:
                for idx_w, tok_w in enumerate(after_pipe.split()):
                    if idx_w > 0 and (
                        re.match(r"^[a-z]{1,3}__", tok_w, flags=re.I)
                        or tok_w.lower() in ("bacteria", "archaea", "eukaryota", "fungi")
                    ):
                        after_pipe = " ".join(after_pipe.split()[idx_w:])
                        break
            if after_pipe:
                h = after_pipe + h[first_semi:]
                first_semi = h.find(";")
                prefix = h[:first_semi]
        elif " " in prefix or "\t" in prefix:
            ws_parts = prefix.split()
            for idx_w, tok_w in enumerate(ws_parts):
                if idx_w > 0 and (
                    re.match(r"^[a-z]{1,3}__", tok_w, flags=re.I)
                    or tok_w.lower() in ("bacteria", "archaea", "eukaryota", "fungi", "viridiplantae", "metazoa")
                ):
                    h = " ".join(ws_parts[idx_w:]) + h[first_semi:]
                    break

        raw_toks = [t.strip() for t in h.split(";") if t.strip()]
        cleaned_toks: list[str] = []
        for idx_t, tok in enumerate(raw_toks):
            if idx_t == 1 and tok in ("k__", "k__Bacteria", "k__Archaea") and raw_toks[0].startswith("sk__"):
                continue
            if re.fullmatch(r"[a-z]{1,3}__", tok, flags=re.I):
                cleaned_toks.append("")
            else:
                cleaned_toks.append(tok)
        return (cleaned_toks + [""] * 7)[:7]

    if "|" in h:
        tail = h.rsplit("|", 1)[-1].strip()
        if re.match(r"^[a-z]{1,3}__.+", tail, flags=re.I):
            return [tail, "", "", "", "", "", ""]

    # DADA2 species-only header fallback ('>ID Genus species')
    parts = h.split()
    if len(parts) >= 3:
        return ["Bacteria", "", "", "", "", parts[1], f"{parts[1]}_{parts[2]}"]
    return [""] * 7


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
                    toks = parse_fasta_tax_header(hdr)
                    row = {r: toks[i] for i, r in enumerate(RANKS_7)}
                    row["sequence"] = "".join(chunks)
                    rows.append(row)
                hdr = s[1:]
                chunks = []
            else:
                chunks.append(s.upper().replace("U", "T"))
        if hdr is not None and chunks:
            toks = parse_fasta_tax_header(hdr)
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
    """Classify ASV/OTU sequences via OpenMP C99 8-mer weighted k-NN bootstrap classifier with hierarchical truncation."""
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
        truncated = False
        for k, rcol in enumerate(RANKS_7):
            if truncated:
                row_d[rcol] = ""
                continue
            c_pct = int(rank_conf[i, k])
            raw_val = str(ref_df.iloc[ridx][rcol]).strip() if pd.notna(ref_df.iloc[ridx][rcol]) else ""
            if c_pct >= min_boot and raw_val:
                row_d[rcol] = raw_val
                deepest_conf = c_pct / float(max(1, n_bootstraps))
            else:
                row_d[rcol] = ""
                truncated = True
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


def build_amplicon_phylogeny_with_method(sequences: dict[str, str], work_dir: Path, threads: int = 4) -> tuple[str, str]:
    """Build midpoint-rooted Newick tree from ASV sequences via MAFFT + FastTree (with flagged 6-mer UPGMA fallback)."""
    if not sequences:
        return "", "none"
    if len(sequences) == 1:
        only = re.sub(r"[:(),;\s]+", "_", str(next(iter(sequences.keys()))))
        return f"({only}:0.01);", "single_taxon"
    if len(sequences) == 2:
        return _upgma_kmer_newick(sequences), "pair_midpoint"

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
                return midpoint_root_newick(nwk), "mafft_fasttree"
        except Exception:
            pass

    warnings.warn(
        "MAFFT or FastTree unavailable or timed out — using approximate 6-mer Jaccard UPGMA tree fallback for phylogenetic diversity.",
        RuntimeWarning,
        stacklevel=2,
    )
    return _upgma_kmer_newick(sequences), "kmer6_upgma_fallback"


def build_amplicon_phylogeny(sequences: dict[str, str], work_dir: Path, threads: int = 4) -> str:
    """Build midpoint-rooted Newick tree from ASV sequences via MAFFT + FastTree (with 6-mer UPGMA fallback)."""
    nwk, _ = build_amplicon_phylogeny_with_method(sequences, work_dir, threads=threads)
    return nwk


def compute_diversity_suite(
    counts_df: pd.DataFrame,
    tree_newick: str | None = None,
    sampling_depth: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute alpha (Shannon, Pielou, Observed, Faith's PD) and beta (Bray-Curtis, Jaccard, Aitchison, UniFrac) diversity."""
    mat_df = counts_df.copy()
    eff_depth: int | None = None
    if sampling_depth is not None:
        req_d = int(sampling_depth)
        if req_d == 0:
            col_depths = [
                int(np.maximum(np.rint(mat_df[c].to_numpy(dtype=float)), 0).sum())
                for c in mat_df.columns
            ]
            ge_1k = [d for d in col_depths if d >= 1000]
            if ge_1k:
                eff_depth = min(ge_1k)
            else:
                gt_0 = [d for d in col_depths if d > 0]
                eff_depth = min(gt_0) if gt_0 else None
        elif req_d > 0:
            eff_depth = req_d

    dropped_samples: list[str] = []
    if eff_depth is not None and eff_depth > 0:
        keep_cols = [
            c
            for c in mat_df.columns
            if int(np.maximum(np.rint(mat_df[c].to_numpy(dtype=float)), 0).sum()) >= eff_depth
        ]
        if keep_cols:
            keep_set = set(keep_cols)
            dropped_samples = [str(c) for c in mat_df.columns if c not in keep_set]
            if dropped_samples:
                warnings.warn(
                    f"Rarefaction at depth {int(eff_depth)} excluded {len(dropped_samples)} low-depth sample(s): "
                    + ", ".join(dropped_samples[:10]),
                    RuntimeWarning,
                    stacklevel=2,
                )
            rng = np.random.default_rng(seed)
            rare = np.zeros((mat_df.shape[0], len(keep_cols)), dtype=float)
            for j, c in enumerate(keep_cols):
                vec = np.maximum(np.rint(mat_df[c].to_numpy(dtype=float)), 0).astype(np.int64)
                # O(G) memory multivariate hypergeometric subsampling without replacement
                rare[:, j] = rng.multivariate_hypergeometric(vec, int(eff_depth))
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
    clr_X = np.log(np.maximum(X, 0.0) + 0.5)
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

    return {
        "alpha": alpha_df,
        "beta": beta,
        "rarefied_counts": mat_df,
        "effective_sampling_depth": int(eff_depth) if eff_depth is not None else 0,
        "rarefaction_depth": int(eff_depth) if eff_depth is not None else None,
        "dropped_samples": dropped_samples,
    }


def permanova_test(
    dist_df: pd.DataFrame,
    groups: pd.Series,
    n_perm: int = 499,
    seed: int = 42,
    strata: pd.Series | Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Non-parametric Anderson (2001) PERMANOVA pseudo-F test with optional subject/block strata."""
    common = [s for s in dist_df.index if s in groups.index and str(groups.loc[s]).strip() not in ("", "NA", "nan", "None")]
    if len(common) < 4:
        return {"pseudo_f": 0.0, "r2": 0.0, "pvalue": 1.0, "n_samples": len(common), "permutation_scheme": "unrestricted"}
    D = dist_df.loc[common, common].to_numpy(dtype=float)
    labels = groups.loc[common].astype(str).to_numpy()
    uniq_g = np.unique(labels)
    k = len(uniq_g)
    N = len(common)
    if k < 2 or k >= N:
        return {"pseudo_f": 0.0, "r2": 0.0, "pvalue": 1.0, "n_samples": N, "permutation_scheme": "unrestricted"}

    blocks: list[np.ndarray] = []
    perm_scheme = "unrestricted"
    varies_within_stratum = False
    if strata is not None:
        if isinstance(strata, pd.Series):
            s_aligned = strata.reindex(common)
        else:
            s_seq = list(strata)
            if len(s_seq) == len(dist_df.index):
                s_aligned = pd.Series(s_seq, index=dist_df.index).reindex(common)
            elif len(s_seq) == len(groups.index):
                s_aligned = pd.Series(s_seq, index=groups.index).reindex(common)
            elif len(s_seq) == N:
                s_aligned = pd.Series(s_seq, index=common)
            else:
                s_aligned = None
        if s_aligned is not None:
            s_vals = [str(v).strip() if pd.notna(v) else "" for v in s_aligned.tolist()]
            if all(v not in ("", "NA", "nan", "None") for v in s_vals):
                uniq_s = list(dict.fromkeys(s_vals))
                if 1 < len(uniq_s) < N:
                    s_arr = np.asarray(s_vals, dtype=object)
                    blocks = [np.where(s_arr == sv)[0] for sv in uniq_s]
                    varies_within_stratum = any(len(np.unique(labels[blk])) > 1 for blk in blocks)
                    perm_scheme = "within_strata" if varies_within_stratum else "between_strata_blocks"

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

    if perm_scheme == "between_strata_blocks" and len(blocks) < 4:
        return {
            "pseudo_f": round(obs_f, 5),
            "r2": round(r2, 5),
            "pvalue": 1.0,
            "n_samples": N,
            "permutation_scheme": perm_scheme,
        }

    rng = np.random.default_rng(seed)
    ge = 0
    subj_labels = np.array([labels[blk[0]] for blk in blocks], dtype=labels.dtype) if blocks else np.empty(0, dtype=labels.dtype)
    for _ in range(n_perm):
        if perm_scheme == "within_strata":
            pl = labels.copy()
            for blk in blocks:
                if blk.size > 1:
                    pl[blk] = rng.permutation(labels[blk])
        elif perm_scheme == "between_strata_blocks":
            pl = labels.copy()
            p_subj = rng.permutation(subj_labels)
            for blk, slbl in zip(blocks, p_subj):
                pl[blk] = slbl
        else:
            pl = rng.permutation(labels)
        pw = _calc_ssw(pl)
        pa = max(0.0, ss_tot - pw)
        pf = (pa / max(1, k - 1)) / (pw / max(1, N - k)) if pw > 1e-12 else 0.0
        if pf >= obs_f - 1e-12:
            ge += 1
    pval = float((ge + 1) / (n_perm + 1))
    return {
        "pseudo_f": round(obs_f, 5),
        "r2": round(r2, 5),
        "pvalue": round(pval, 6),
        "n_samples": N,
        "permutation_scheme": perm_scheme,
    }


# ---------------------------------------------------------------------------
# Stage A6: decontam-style + Zero-Aware MMUPHin-style + Two-Part MaAsLin3-like OLS
# ---------------------------------------------------------------------------

def _is_truthy_neg_control(val: Any) -> bool:
    s = re.sub(r"[\s\-]+", "_", str(val).strip().lower())
    return s in (
        "true",
        "t",
        "1",
        "yes",
        "y",
        "control",
        "neg",
        "negative",
        "neg_control",
        "negative_control",
        "neg_ctrl",
        "blank",
        "extraction_blank",
        "pcr_blank",
        "field_blank",
        "reagent_blank",
        "ntc",
        "no_template",
        "no_template_control",
        "water",
        "buffer",
    ) or s.startswith(("neg_control", "negative_control", "extraction_blank", "pcr_blank", "ntc_"))


def _is_truthy_pos_control(val: Any) -> bool:
    s = re.sub(r"[\s\-]+", "_", str(val).strip().lower())
    return s in (
        "true",
        "t",
        "1",
        "yes",
        "y",
        "pos",
        "positive",
        "pos_control",
        "positive_control",
        "pos_ctrl",
        "mock",
        "mock_community",
        "zymo",
        "zymobiomics",
        "spike_in",
        "standard",
    ) or s.startswith(("pos_control", "positive_control", "mock_"))


def run_decontam_prevalence(
    counts_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    neg_col: str | None = None,
    pos_col: str | None = None,
    threshold: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """decontam-style (Davis et al., 2018) prevalence-based negative/positive control decontamination."""
    common = [s for s in counts_df.columns if s in metadata_df.index]
    if not common:
        return counts_df.copy(), pd.DataFrame()
    mat = counts_df[common].copy()
    meta = metadata_df.loc[common]

    if neg_col:
        if neg_col not in meta.columns:
            warnings.warn(
                f"Negative control column {neg_col!r} not found in metadata columns {list(meta.columns)}",
                RuntimeWarning,
                stacklevel=2,
            )
            neg_mask = np.zeros(len(common), dtype=bool)
        else:
            neg_mask = meta[neg_col].map(_is_truthy_neg_control).to_numpy()
            if int(neg_mask.sum()) == 0:
                obs_v = sorted({str(v).strip() for v in meta[neg_col].tolist()})[:8]
                warnings.warn(
                    f"Negative control column {neg_col!r} matched 0 control samples in metadata (observed values: {obs_v})",
                    RuntimeWarning,
                    stacklevel=2,
                )
    else:
        neg_mask = np.zeros(len(common), dtype=bool)

    if pos_col:
        if pos_col not in meta.columns:
            warnings.warn(
                f"Positive control column {pos_col!r} not found in metadata columns {list(meta.columns)}",
                RuntimeWarning,
                stacklevel=2,
            )
            pos_mask = np.zeros(len(common), dtype=bool)
        else:
            pos_mask = meta[pos_col].map(_is_truthy_pos_control).to_numpy()
            if int(pos_mask.sum()) == 0:
                obs_p = sorted({str(v).strip() for v in meta[pos_col].tolist()})[:8]
                warnings.warn(
                    f"Positive control column {pos_col!r} matched 0 positive-control samples in metadata (observed values: {obs_p})",
                    RuntimeWarning,
                    stacklevel=2,
                )
    else:
        pos_mask = np.zeros(len(common), dtype=bool)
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


def extract_formula_variables(formula: str) -> list[str]:
    """Extract metadata variable names referenced in a patsy/Wilkinson right-hand-side formula."""
    import patsy

    raw = (formula or "").strip()
    if re.search(r"\([^)]*\|[^)]*\)", raw):
        raise ValueError(
            f"Random-effects formula terms are not supported in MaAsLin3-like fixed-effects OLS/logistic models: {formula!r}"
        )
    clean_f = raw.lstrip("~").strip()
    if not clean_f:
        return []
    desc = patsy.ModelDesc.from_formula(f"~ {clean_f}")
    seen: list[str] = []
    for term in desc.rhs_termlist:
        for fac in term.factors:
            code = getattr(fac, "code", "")
            if not code:
                continue
            try:
                tree = ast.parse(code, mode="eval")
            except SyntaxError as exc:
                raise ValueError(f"Invalid model formula expression {code!r} in {formula!r}") from exc
            call_funcs: set[int] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    call_funcs.add(id(node.func))
                    if isinstance(node.func, ast.Name) and node.func.id == "Q" and node.args:
                        arg0 = node.args[0]
                        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                            if arg0.value not in seen:
                                seen.append(arg0.value)
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and id(node) not in call_funcs:
                    if node.id not in ("True", "False", "None", "np", "math") and node.id not in seen:
                        seen.append(node.id)
    return seen


def _parse_patsy_col_spec(cname: str) -> tuple[str, str, str]:
    """Map a patsy design-matrix column name into `(metadata, value, name)`."""
    def _single_part(part: str) -> tuple[str, str]:
        p = part.strip()
        m_q = re.match(r'^Q\(["\'](.+?)["\']\)(?:\[(?:T\.)?(.+)\])?$', p)
        if m_q:
            col_q = m_q.group(1).strip()
            val_q = (m_q.group(2) or col_q).strip()
            return col_q, val_q
        m_c = re.match(r"^C\(\s*([^,)]+)[^)]*\)\[(?:T\.)?(.+)\]$", p)
        if m_c:
            col_c = m_c.group(1).strip().strip("\"'")
            return col_c, m_c.group(2).strip()
        m_b = re.match(r"^([^[]+)\[(?:T\.)?(.+)\]$", p)
        if m_b:
            return m_b.group(1).strip(), m_b.group(2).strip()
        return p, p

    if ":" not in cname:
        mcol, mval = _single_part(cname)
        mname = cname if mcol == mval else f"{mcol}{mval}"
        return mcol, mval, mname

    parts = [_single_part(tok) for tok in cname.split(":")]
    mcol = ":".join(c for c, _ in parts)
    mval = ":".join(v for _, v in parts)
    return mcol, mval, cname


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
    """Fit two-part MaAsLin3-like OLS abundance (median-centered log-linear on non-zeros) + penalized logistic prevalence models."""
    import patsy
    from statsmodels.stats.multitest import multipletests

    empty = pd.DataFrame(
        columns=["feature", "metadata", "value", "name", "coef", "stderr", "pval_individual", "qval_individual", "model", "N", "N_not_zero"]
    )
    if re.search(r"\([^)]*\|[^)]*\)", formula or ""):
        raise ValueError(
            f"Random-effects formula terms are not supported in MaAsLin3-like fixed-effects OLS/logistic models: {formula!r}"
        )

    common = [s for s in counts_df.columns if s in metadata_df.index]
    if len(common) < 3:
        return empty, empty.copy()

    sub_counts = counts_df[common].copy()
    sub_meta = metadata_df.loc[common].copy()

    _NA_TOKENS = {"", "NA", "na", "N/A", "n/a", "nan", "NaN", "None", "null", "NULL", "<NA>"}

    def _valid_covar_series(s: pd.Series) -> pd.Series:
        return ~s.isna() & ~s.astype(str).str.strip().isin(_NA_TOKENS)

    clean_f = (formula or "").lstrip("~").strip()
    if clean_f:
        raw_terms = extract_formula_variables(clean_f)
        missing_t = [t for t in raw_terms if t not in sub_meta.columns]
        if missing_t:
            raise ValueError(f"Formula terms {missing_t} not found in sample metadata columns {list(sub_meta.columns)}")
        ref_cols = list(raw_terms)
        patsy_rhs = clean_f
    else:
        ref_cols = []
        for c in sub_meta.columns:
            if c != "sample_id":
                vc = sub_meta.loc[_valid_covar_series(sub_meta[c]), c].astype(str).str.strip()
                if vc.nunique() >= 2:
                    ref_cols = [c]
                    break
        if not ref_cols:
            return empty, empty.copy()
        col0 = ref_cols[0]
        patsy_rhs = col0 if col0.isidentifier() else f'Q("{col0}")'

    if not ref_cols:
        return empty, empty.copy()

    # Exclude samples with missing/NA sentinel values in active formula covariates (preventing "NA"/"" dummy levels)
    keep_mask = pd.Series(True, index=sub_meta.index)
    for t in ref_cols:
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
    design_df = pd.DataFrame(index=sub_meta.index)
    for col in ref_cols:
        ser = sub_meta[col]
        num = pd.to_numeric(ser, errors="coerce")
        forced_cat = bool(re.search(rf"\bC\(\s*{re.escape(col)}\b", patsy_rhs))
        if num.notna().all() and ser.nunique() > 2 and col not in ref_map and not forced_cat:
            design_df[col] = num.to_numpy(dtype=float)
        else:
            vals = ser.astype(str).str.strip()
            levels = sorted(lv for lv in vals.unique() if lv not in _NA_TOKENS)
            if not levels:
                return empty, empty.copy()
            ref_lvl = ref_map.get(col, levels[0])
            if ref_lvl not in levels:
                ref_lvl = levels[0]
            ordered_cats = [ref_lvl] + [lv for lv in levels if lv != ref_lvl]
            design_df[col] = pd.Categorical(vals, categories=ordered_cats, ordered=False)

    dm = patsy.dmatrix(f"~ {patsy_rhs}", design_df, return_type="dataframe")
    design_cols: list[np.ndarray] = [np.ones(N, dtype=float)]
    col_specs: list[tuple[str, str, str]] = []
    for cname in dm.columns:
        if cname == "Intercept":
            continue
        vec = dm[cname].to_numpy(dtype=float)
        if float(np.std(vec)) <= 1e-12:
            continue
        cand_mat = np.column_stack(design_cols + [vec])
        if np.linalg.matrix_rank(cand_mat) <= len(design_cols):
            continue
        design_cols.append(vec)
        col_specs.append(_parse_patsy_col_spec(str(cname)))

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
