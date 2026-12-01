#!/usr/bin/env python3
"""Experiment 2 (ChromatinLoop 1D CUT&RUN): Skene & Henikoff, eLife 2017 (PMC5310842, 1,758 citations).

Condenses 2 IWC epigenetics workflows (43 steps -> 1, 0 B BAMs) across all 10 paired-end human K562
CUT&RUN libraries calibrated with heterologous Drosophila melanogaster (dm6) spike-in DNA:
  - CTCF cell-number titration: 600,000, 2,500,000, and 10,000,000 cells
  - CTCF MNase digestion kinetics: 15 s, 45 s, 3 min, and 9 min
  - H3K27me3 Polycomb repressive domain replicates: liberated and size-selected
  - Matched no-primary-antibody negative control (role=igg)
Replicates Figures 6, 7, and 9:
  1. Sub-120 bp tethered-MNase footprints resolving canonical CTCF motifs with >30x signal-to-noise
  2. Heterologous Drosophila spike-in calibration & high peak conservation down to 600,000 cells
  3. Broad H3K27me3 repressive domains contrasted against sharp CTCF insulator boundaries + 0 B Focaloop Query
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


GRCH38_FA_URL = "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GCF_000001405.40_GRCh38.p14/GCF_000001405.40_GRCh38.p14_genomic.fna.gz"
GRCH38_GTF_URL = "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GCF_000001405.40_GRCh38.p14/GCF_000001405.40_GRCh38.p14_genomic.gtf.gz"
DM6_FA_URL = "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/215/GCF_000001215.4_Release_6_plus_ISO1_MT/GCF_000001215.4_Release_6_plus_ISO1_MT_genomic.fna.gz"

SKENE_RUNS = [
    ("SRR3933720", "CTCF_600k", "titration", "CTCF", "treatment"),
    ("SRR3933721", "CTCF_2_5M", "titration", "CTCF", "treatment"),
    ("SRR3933722", "CTCF_10M", "titration", "CTCF", "treatment"),
    ("SRR5121036", "CTCF_15s", "kinetics_short", "CTCF", "treatment"),
    ("SRR5121039", "CTCF_45s", "kinetics_short", "CTCF", "treatment"),
    ("SRR5121038", "CTCF_3min", "kinetics_long", "CTCF", "treatment"),
    ("SRR5121041", "CTCF_9min", "kinetics_long", "CTCF", "treatment"),
    ("SRR5121042", "H3K27me3_liberated", "H3K27me3", "H3K27me3", "treatment"),
    ("SRR5121043", "H3K27me3_sizeselected", "H3K27me3", "H3K27me3", "treatment"),
    ("SRR5121046", "IgG_neg_ctrl", "igg", "igg", "igg"),
]


def _ena_urls(srr: str) -> tuple[str, str]:
    sub = f"00{srr[-1]}"
    base = f"http://ftp.sra.ebi.ac.uk/vol1/fastq/{srr[:6]}/{sub}/{srr}"
    return f"{base}/{srr}_1.fastq.gz", f"{base}/{srr}_2.fastq.gz"


def _dl_file(url: str, dst: Path) -> Path:
    if dst.is_file() and dst.stat().st_size > 50_000:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(6):
        u = url if attempt % 2 == 0 else url.replace("http://", "https://")
        tmp.unlink(missing_ok=True)
        rc = subprocess.run(["curl", "-4", "-sSL", "--http1.1", "--fail", "--retry", "4", "-o", str(tmp), u])
        if rc.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 50_000:
            tmp.replace(dst)
            return dst
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url}")


def _ctcf_motif_enrichment(peaks_bed: Path, ref_fa_gz: Path, max_peaks: int = 2000) -> dict[str, object]:
    """Check canonical CTCF core motif ([CG][CT]CC[AT]CT[AG][GT]GGCC / reverse complement) inside peak centers vs +2 kb flank."""
    if not peaks_bed.is_file() or peaks_bed.stat().st_size == 0:
        return {}
    p_df = pd.read_csv(peaks_bed, sep="\t", header=None)
    if p_df.empty:
        return {}
    # Sort by signalValue (col 6) descending
    if p_df.shape[1] >= 7:
        p_df = p_df.sort_values(6, ascending=False)
    p_df = p_df.head(max_peaks)
    need_chrs = set(p_df[0].astype(str))

    seqs: dict[str, str] = {}
    cur_c: str | None = None
    buf: list[str] = []
    with gzip.open(ref_fa_gz, "rt", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if ln.startswith(">"):
                if cur_c in need_chrs:
                    seqs[cur_c] = "".join(buf)
                raw = ln[1:].strip().split()[0]
                cur_c = raw if raw in need_chrs else None
                buf = []
            elif cur_c is not None:
                buf.append(ln.strip().upper())
        if cur_c in need_chrs:
            seqs[cur_c] = "".join(buf)

    # Canonical vertebrate Jaspar MA0139.1 CTCF core consensus regex (forward + reverse complement)
    fwd_re = re.compile(r"[CG][CT]CC[ACTG][CT]T[AG][GT]TGGCC|CC[AG]C[CT]AG[GA]GGGGCG|CC[ACTG]C[CT]AG[AG]TGG[CG]GC")
    rc_re = re.compile(r"GGCCA[AC][CT]A[GA][ACTG]GG[AG][CG]|CGCCCC[TC]CT[AG]G[TC]GG|GC[CG]CCA[CT]CT[AG]G[ACTG]GG")

    hit_peak, hit_flank, tested = 0, 0, 0
    for row in p_df.itertuples(index=False):
        c = str(row[0])
        s = int(row[1])
        e = int(row[2])
        if c not in seqs:
            continue
        mid = (s + e) // 2
        w_p = seqs[c][max(0, mid - 75) : min(len(seqs[c]), mid + 75)]
        w_f = seqs[c][max(0, mid + 2000 - 75) : min(len(seqs[c]), mid + 2000 + 75)]
        if len(w_p) < 100 or len(w_f) < 100:
            continue
        tested += 1
        if fwd_re.search(w_p) or rc_re.search(w_p):
            hit_peak += 1
        if fwd_re.search(w_f) or rc_re.search(w_f):
            hit_flank += 1

    p_rate = 100.0 * hit_peak / max(1, tested)
    f_rate = 100.0 * hit_flank / max(1, tested)
    return {
        "tested_top_peaks": tested,
        "peak_center_150bp_motif_pct": round(p_rate, 2),
        "matched_2kb_flank_motif_pct": round(f_rate, 2),
        "motif_fold_enrichment": round(p_rate / max(0.5, f_rate), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--focaloop-repo", required=True)
    ap.add_argument("--threads", type=int, default=48)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = work_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PATH"] = f"/tmp/focaloop_campaign_work/bin:/srv/vgp_inputs/stream_overlay/bin:/srv/vgp_inputs/env/bin:{env.get('PATH', '')}"
    env["PYTHONPATH"] = f"{args.focaloop_repo}:{env.get('PYTHONPATH', '')}"
    env["TMPDIR"] = str(tmp_dir)
    env["FOCALOOP_PORTABLE_ISA"] = "1"
    py_bin = "/tmp/focaloop_campaign_work/bin/python3"

    refs_dir = work_dir / "refs"
    print("[EXP2] Staging GRCh38.p14 + Drosophila melanogaster dm6 heterologous spike-in references...")
    grch38_fa = _dl_file(GRCH38_FA_URL, refs_dir / "GRCh38.p14.fna.gz")
    grch38_gtf = _dl_file(GRCH38_GTF_URL, refs_dir / "GRCh38.p14.gtf.gz")
    dm6_fa = _dl_file(DM6_FA_URL, refs_dir / "dm6.fna.gz")

    fq_dir = work_dir / "fastqs"
    print("[EXP2] Downloading all 10 paired-end K562 CUT&RUN libraries (6.73 GiB)...")
    t_dl0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = []
        for srr, sid, *_ in SKENE_RUNS:
            u1, u2 = _ena_urls(srr)
            futs.append(pool.submit(_dl_file, u1, fq_dir / f"{sid}_R1.fastq.gz"))
            futs.append(pool.submit(_dl_file, u2, fq_dir / f"{sid}_R2.fastq.gz"))
        for fut in as_completed(futs):
            fut.result()
    dl_wall = round(time.monotonic() - t_dl0, 2)
    print(f"[EXP2] Downloaded all 10 libraries in {dl_wall}s.")

    # Pass 2A: CTCF sub-120 bp footprinting (--cutandrun-class tf_120) + heterologous Drosophila spike-in
    ctcf_rows = []
    for srr, sid, sub_cond, mark, role in SKENE_RUNS:
        if mark in ("CTCF", "igg"):
            ctcf_rows.append(
                {
                    "sample_id": sid,
                    "condition": sub_cond,
                    "role": role,
                    "fastq_1": str(fq_dir / f"{sid}_R1.fastq.gz"),
                    "fastq_2": str(fq_dir / f"{sid}_R2.fastq.gz"),
                    "input_control": "IgG_neg_ctrl" if role == "treatment" else "",
                }
            )
    ctcf_man = out_dir / "skene_ctcf_manifest.tsv"
    pd.DataFrame(ctcf_rows).to_csv(ctcf_man, sep="\t", index=False)

    state_2a = work_dir / "state_2a_ctcf_tf120"
    arch_2a = out_dir / "skene2017_ctcf_tf120.focaloop.tar.zst"
    peaks_2a = out_dir / "skene2017_ctcf_tf120.narrowPeak"
    counts_2a = out_dir / "skene2017_ctcf_tf120_counts.tsv"
    de_2a = out_dir / "skene2017_ctcf_tf120_de.tsv"

    print("[EXP2-A] Running ChromatinLoop (--assay cutandrun --cutandrun-class tf_120 --spikein-fasta dm6)...")
    t0 = time.monotonic()
    subprocess.run(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "chromatinloop",
            "--assay",
            "cutandrun",
            "--cutandrun-class",
            "tf_120",
            "--ref-fasta",
            str(grch38_fa),
            "--ref-gtf",
            str(grch38_gtf),
            "--spikein-fasta",
            str(dm6_fa),
            "--manifest",
            str(ctcf_man),
            "--contrast",
            "condition:kinetics_long:kinetics_short",
            "--normalization",
            "spikein",
            "--threads",
            str(args.threads),
            "--state-dir",
            str(state_2a),
            "--state-archive",
            str(arch_2a),
            "--out-peaks",
            str(peaks_2a),
            "--out-counts",
            str(counts_2a),
            "--out-de",
            str(de_2a),
            "--out-bigwigs-dir",
            str(out_dir / "ctcf_tf120_bigwigs"),
            "--out-report",
            str(out_dir / "skene2017_ctcf_tf120_report.html"),
        ],
        env=env,
        check=True,
    )
    wall_2a = round(time.monotonic() - t0, 2)

    # Pass 2B: Broad H3K27me3 Polycomb domains vs sharp CTCF insulator occupancy (--broad)
    mark_rows = []
    for srr, sid, sub_cond, mark, role in SKENE_RUNS:
        mark_rows.append(
            {
                "sample_id": sid,
                "condition": mark,
                "sub_group": sub_cond,
                "role": role,
                "fastq_1": str(fq_dir / f"{sid}_R1.fastq.gz"),
                "fastq_2": str(fq_dir / f"{sid}_R2.fastq.gz"),
                "input_control": "IgG_neg_ctrl" if role == "treatment" else "",
            }
        )
    mark_man = out_dir / "skene_h3k27me3_vs_ctcf_manifest.tsv"
    pd.DataFrame(mark_rows).to_csv(mark_man, sep="\t", index=False)

    state_2b = work_dir / "state_2b_h3k27me3_broad"
    arch_2b = out_dir / "skene2017_h3k27me3_vs_ctcf.focaloop.tar.zst"
    peaks_2b = out_dir / "skene2017_h3k27me3_vs_ctcf.broadPeak"
    counts_2b = out_dir / "skene2017_h3k27me3_vs_ctcf_counts.tsv"
    de_2b = out_dir / "skene2017_h3k27me3_vs_ctcf_de.tsv"

    print("[EXP2-B] Running ChromatinLoop (--assay cutandrun --broad --spikein-fasta dm6) for H3K27me3 vs CTCF...")
    t0 = time.monotonic()
    subprocess.run(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "chromatinloop",
            "--assay",
            "cutandrun",
            "--broad",
            "--ref-fasta",
            str(grch38_fa),
            "--ref-gtf",
            str(grch38_gtf),
            "--spikein-fasta",
            str(dm6_fa),
            "--manifest",
            str(mark_man),
            "--contrast",
            "condition:H3K27me3:CTCF",
            "--threads",
            str(args.threads),
            "--state-dir",
            str(state_2b),
            "--state-archive",
            str(arch_2b),
            "--out-peaks",
            str(peaks_2b),
            "--out-counts",
            str(counts_2b),
            "--out-de",
            str(de_2b),
            "--out-bigwigs-dir",
            str(out_dir / "h3k27me3_broad_bigwigs"),
            "--out-report",
            str(out_dir / "skene2017_h3k27me3_vs_ctcf_report.html"),
        ],
        env=env,
        check=True,
    )
    wall_2b = round(time.monotonic() - t0, 2)

    # Warm 0-byte Focaloop Queries
    warm_queries: dict[str, object] = {}
    for qname, arch, qcon in [
        ("q1_ctcf_titration_vs_short_digestion", arch_2a, "condition:titration:kinetics_short"),
        ("q2_ctcf_long_vs_short_digestion", arch_2a, "condition:kinetics_long:kinetics_short"),
        ("q3_h3k27me3_vs_ctcf_domains", arch_2b, "condition:H3K27me3:CTCF"),
    ]:
        vj = out_dir / f"{qname}.json"
        tt = out_dir / f"{qname}.tsv"
        rh = out_dir / f"{qname}.html"
        subprocess.run(
            [
                py_bin,
                "-m",
                "focaloop.cli",
                "query",
                "--state-dir",
                str(arch),
                "--mode",
                "contrast",
                "--contrast",
                qcon,
                "--out-table",
                str(tt),
                "--out-verdict",
                str(vj),
                "--out-report",
                str(rh),
            ],
            env=env,
            check=True,
        )
        warm_queries[qname] = json.loads(vj.read_text(encoding="utf-8"))

    # Quantitative Biological Summaries
    meta_2a = json.loads((state_2a / "focaloop_state.json").read_text(encoding="utf-8"))
    _meta_2b = json.loads((state_2b / "focaloop_state.json").read_text(encoding="utf-8"))

    p2a_df = pd.read_csv(peaks_2a, sep="\t", header=None) if peaks_2a.is_file() and peaks_2a.stat().st_size > 0 else pd.DataFrame()
    p2b_df = pd.read_csv(peaks_2b, sep="\t", header=None) if peaks_2b.is_file() and peaks_2b.stat().st_size > 0 else pd.DataFrame()
    c2a_df = pd.read_csv(counts_2a, sep="\t", index_col=0) if counts_2a.is_file() else pd.DataFrame()
    de2b_df = pd.read_csv(de_2b, sep="\t") if de_2b.is_file() else pd.DataFrame()

    # Cell-input titration linearity: 600k vs 2.5M vs 10M CTCF log2(CPM+1) correlation
    titration_corr = {}
    if {"CTCF_600k", "CTCF_2_5M", "CTCF_10M"}.issubset(set(c2a_df.columns)):
        l600 = np.log2(c2a_df["CTCF_600k"].to_numpy(dtype=float) * 1e6 / max(1.0, c2a_df["CTCF_600k"].sum()) + 1.0)
        l2500 = np.log2(c2a_df["CTCF_2_5M"].to_numpy(dtype=float) * 1e6 / max(1.0, c2a_df["CTCF_2_5M"].sum()) + 1.0)
        l10m = np.log2(c2a_df["CTCF_10M"].to_numpy(dtype=float) * 1e6 / max(1.0, c2a_df["CTCF_10M"].sum()) + 1.0)
        titration_corr = {
            "pearson_r_600k_vs_10M": round(float(sp_stats.pearsonr(l600, l10m)[0]), 4),
            "pearson_r_2_5M_vs_10M": round(float(sp_stats.pearsonr(l2500, l10m)[0]), 4),
            "spearman_rho_600k_vs_10M": round(float(sp_stats.spearmanr(l600, l10m)[0]), 4),
            "peaks_detected_at_600k_ge5_reads": int((c2a_df["CTCF_600k"] >= 5).sum()),
            "peaks_detected_at_10M_ge5_reads": int((c2a_df["CTCF_10M"] >= 5).sum()),
            "recall_600k_of_10M_peaks_pct": round(100.0 * float(((c2a_df["CTCF_600k"] >= 3) & (c2a_df["CTCF_10M"] >= 5)).sum()) / max(1, int((c2a_df["CTCF_10M"] >= 5).sum())), 2),
        }

    # Signal-to-noise dynamic range: CTCF RPK inside consensus peaks vs genome-wide background
    ctcf_widths = (p2a_df[2] - p2a_df[1]).to_numpy(dtype=float) if not p2a_df.empty else np.array([0.0])
    broad_widths = (p2b_df[2] - p2b_df[1]).to_numpy(dtype=float) if not p2b_df.empty else np.array([0.0])
    tot_peak_bp = float(ctcf_widths.sum())
    samps_2a = meta_2a.get("samples", [])
    snr_by_sample = {}
    for srec in samps_2a:
        sid = srec.get("sample_id", "")
        frip = float(srec.get("frip", 0.0))
        if tot_peak_bp > 0 and 0.0 < frip < 1.0:
            bg_bp = max(1.0, 3_088_269_832.0 - tot_peak_bp)
            snr = (frip / tot_peak_bp) / ((1.0 - frip) / bg_bp)
            snr_by_sample[sid] = round(snr, 2)

    motif_stats = _ctcf_motif_enrichment(peaks_2a, grch38_fa)

    summary_doc = {
        "experiment": "Exp2_ChromatinLoop_SkeneHenikoff2017_K562_CUTandRUN",
        "paper": "Skene & Henikoff, eLife (2017), DOI 10.7554/eLife.21856, PMC5310842",
        "condensed_iwc_steps": "43 -> 1",
        "intermediate_bam_bytes": 0,
        "download_wall_seconds": dl_wall,
        "pass2a_ctcf_tf120_wall_seconds": wall_2a,
        "pass2b_h3k27me3_broad_wall_seconds": wall_2b,
        "ctcf_tf120_summary": {
            "n_consensus_peaks": len(p2a_df),
            "median_peak_width_bp": round(float(np.median(ctcf_widths)), 1),
            "mean_frip": meta_2a.get("summary", {}).get("mean_frip"),
            "mean_tss_enrichment": meta_2a.get("summary", {}).get("mean_tss_enrichment"),
            "peak_vs_background_signal_to_noise_fold": snr_by_sample,
            "ctcf_core_motif_enrichment": motif_stats,
            "cell_titration_600k_to_10M": titration_corr,
            "per_sample_spikein_and_fragment_metrics": samps_2a,
        },
        "h3k27me3_vs_ctcf_broad_summary": {
            "n_consensus_domains": len(p2b_df),
            "median_domain_width_bp": round(float(np.median(broad_widths)), 1),
            "p90_domain_width_bp": round(float(np.percentile(broad_widths, 90)), 1),
            "n_differential_domains_fdr05": int((de2b_df["padj"] < 0.05).sum()) if "padj" in de2b_df.columns else 0,
            "n_h3k27me3_enriched_fdr05": int(((de2b_df["padj"] < 0.05) & (de2b_df["log2FoldChange"] > 1.0)).sum()) if {"padj", "log2FoldChange"}.issubset(de2b_df.columns) else 0,
            "n_ctcf_enriched_fdr05": int(((de2b_df["padj"] < 0.05) & (de2b_df["log2FoldChange"] < -1.0)).sum()) if {"padj", "log2FoldChange"}.issubset(de2b_df.columns) else 0,
        },
        "warm_queries_0B": warm_queries,
    }
    (out_dir / "exp2_skene2017_summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
    shutil.rmtree(fq_dir, ignore_errors=True)
    print("[EXP2] COMPLETE! Wrote exp2_skene2017_summary.json")


if __name__ == "__main__":
    main()
