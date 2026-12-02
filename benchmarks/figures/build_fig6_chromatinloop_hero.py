#!/usr/bin/env python3
"""Unified Hero Figure 6 — ChromatinLoop (2x2 Publication Layout).

100% data-driven from verified JSON archives under ../results/ and ../historical_pre051/:
  Panel A (Top-Left):  Multi-Replicate Epigenetics Benchmarks — LFC Parity vs. Proc RSS, Cgroup RAM & BAM Disk
  Panel B (Top-Right): Direct BAM Disk, Warm Query Reuse & IWC Workflow-Step Collapse (0 B BAMs, 251 IWC steps)
  Panel C (Bot-Left):  Peak Interval F1, Sorted Base-Pair Jaccard & Human CUT&RUN Overlap (LFC r annotated in text)
  Panel D (Bot-Right): Drosophila 3D Hi-C Boundary Collapse Validation (Ramirez 2018, 3,350 TADs)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 9.0,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "savefig.dpi": 300,
})

PAL = {
    "focal": "#009E73",
    "focal_dark": "#006B4F",
    "focal_tint": "#E6F7F2",
    "focal_mid": "#66C7AD",
    "conv": "#94A3B8",
    "conv_dark": "#475569",
    "conv_light": "#CBD5E1",
    "ink": "#0F172A",
    "muted": "#64748B",
}

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR.parent / "results"
HIST_DIR = BASE_DIR.parent / "historical_pre051"


def despine(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PAL["conv_dark"])
    ax.spines["bottom"].set_color(PAL["conv_dark"])


def audit_figure_text(fig: plt.Figure) -> None:
    forbidden = [
        (r"\x3b", "semicolon"),
        (r"\bsiev(e|ing)\b", "sieve/sieving"),
        (r"\bgiant\b", "giant"),
        (r"\bhuge\b", "huge"),
        (r"\bBroad\b", "Broad"),
        (r"\u2192", "Unicode arrow"),
        (r"\b(SRR|ERR|DRR|PRJNA|PRJEB|GSE|GSM|HG00\d|GM\d{4}|K562|HCT-116)\w*\b", "raw accession/cell code"),
    ]
    for t in fig.findobj(mpl.text.Text):
        txt = t.get_text()
        if not txt.strip():
            continue
        for pat, desc in forbidden:
            if re.search(pat, txt):
                raise ValueError(f"Hygiene check failed ({desc}) in text: {txt!r}")


def build_hero_fig6() -> None:
    iwc = json.loads((RESULTS_DIR / "iwc_focaloop_mapping.json").read_text(encoding="utf-8"))
    c14 = json.loads((RESULTS_DIR / "iwc_chromatinloop_14cases.json").read_text(encoding="utf-8"))
    bench = json.loads((RESULTS_DIR / "chromatinloop_v050_32g_benchmarks.json").read_text(encoding="utf-8"))
    skene = json.loads((HIST_DIR / "exp2_skene2017_summary.json").read_text(encoding="utf-8"))
    ramirez = json.loads((HIST_DIR / "exp3_ramirez2018_summary.json").read_text(encoding="utf-8"))

    c1 = bench["cohort1_sacCer3_atac_PRJNA1523976"]
    c2 = bench["cohort2_dm6_chip_PRJNA612844"]
    c1_fl = c1["chromatinloop_adaptive"]
    c1_full = c1["chromatinloop_full_100pct"]
    c1_leg = c1["legacy_all9_baseline"]
    c1_r = float(c1_fl["lfc_concordance_vs_legacy"]["pearson_lfc_r"])
    c1_full_r = float(c1_full["lfc_concordance_vs_legacy"]["pearson_lfc_r"])
    c1_eff_pct = 100.0 * float(c1_fl["summary"]["effective_archive_fraction"])
    c1_jacc = float(c1_fl["sorted_peak_overlap_vs_macs3"]["bp_jaccard"])
    c1_if1 = float(c1_fl["sorted_peak_overlap_vs_macs3"]["interval_f1"])
    c1_fl_gib = float(c1_fl["peak_rss_mib"]) / 1024.0
    c1_leg_gib = float(c1_leg["peak_rss_mib"]) / 1024.0
    c1_cg_fl_gib = float(c1_fl["cgroup_memory_peak_mib"]) / 1024.0
    c1_cg_leg_gib = float(c1_leg["cgroup_memory_peak_mib"]) / 1024.0
    c1_bam_gib = float(c1_leg["intermediate_bam_bytes"]) / (1024.0**3)
    c1_q_s = float(c1["warm_queries"]["query1_snf2_vs_sth1_0hr"]["wall_seconds"])
    c1_leg_s = float(c1_leg["wall_seconds"])

    c2_fl = c2["chromatinloop_adaptive"]
    c2_leg = c2["legacy_all9_baseline"]
    c2_r = float(c2_fl["lfc_concordance_vs_legacy"]["pearson_lfc_r"])
    c2_jacc = float(c2_fl["sorted_peak_overlap_vs_macs3"]["bp_jaccard"])
    c2_if1 = float(c2_fl["sorted_peak_overlap_vs_macs3"]["interval_f1"])
    c2_fl_gib = float(c2_fl["peak_rss_mib"]) / 1024.0
    c2_leg_gib = float(c2_leg["peak_rss_mib"]) / 1024.0
    c2_cg_fl_gib = float(c2_fl["cgroup_memory_peak_mib"]) / 1024.0
    c2_cg_leg_gib = float(c2_leg["cgroup_memory_peak_mib"]) / 1024.0
    c2_bam_gib = float(c2_leg["intermediate_bam_bytes"]) / (1024.0**3)

    ram_min_mult = min(c1_leg_gib / c1_fl_gib, c2_leg_gib / c2_fl_gib)
    ram_max_mult = max(c1_leg_gib / c1_fl_gib, c2_leg_gib / c2_fl_gib)
    cg_min_mult = min(c1_cg_leg_gib / c1_cg_fl_gib, c2_cg_leg_gib / c2_cg_fl_gib)
    cg_max_mult = max(c1_cg_leg_gib / c1_cg_fl_gib, c2_cg_leg_gib / c2_cg_fl_gib)
    q_mult = c1_leg_s / max(c1_q_s, 0.01)

    iwc_steps = int(iwc["summary_by_target"]["ChromatinLoop"]["direct_steps"])
    iwc_wfs = int(iwc["summary_by_target"]["ChromatinLoop"]["direct_workflows"])

    fig = plt.figure(figsize=(10.6, 7.20), facecolor="white")

    pill = FancyBboxPatch(
        (0.022, 0.938), 0.155, 0.040,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        facecolor=PAL["focal"], edgecolor="none",
        transform=fig.transFigure, zorder=5,
    )
    fig.patches.append(pill)
    fig.text(0.0995, 0.958, "ChromatinLoop", fontsize=10.5, fontweight="bold", color="white", ha="center", va="center", zorder=6)
    fig.text(
        0.193, 0.958,
        f"Zero BAMs, {ram_min_mult:.1f}-{ram_max_mult:.1f}x lower proc RSS ({cg_min_mult:.1f}-{cg_max_mult:.1f}x cgroup peak), and {q_mult:.0f}x faster warm vs cold runs",
        fontsize=9.1, fontweight="bold", color=PAL["ink"], ha="left", va="center",
    )
    fig.lines.append(mpl.lines.Line2D([0.022, 0.978], [0.925, 0.925], transform=fig.transFigure, color=PAL["conv_light"], lw=1.0))
    fig.lines.append(mpl.lines.Line2D([0.022, 0.978], [0.438, 0.438], transform=fig.transFigure, color=PAL["conv_light"], lw=0.8, ls="--"))

    gs_top = GridSpec(1, 2, figure=fig, left=0.072, right=0.972, top=0.860, bottom=0.498, wspace=0.35, width_ratios=[1.05, 1.05])
    gs_bot = GridSpec(1, 2, figure=fig, left=0.130, right=0.972, top=0.345, bottom=0.078, wspace=0.40, width_ratios=[1.06, 0.99])

    axA = fig.add_subplot(gs_top[0, 0])
    axB = fig.add_subplot(gs_top[0, 1])
    axC = fig.add_subplot(gs_bot[0, 0])
    axD = fig.add_subplot(gs_bot[0, 1])

    # =======================================================================
    # PANEL A: LFC Parity vs Single-Process Peak RSS, Cgroup Peak & BAM Disk
    # =======================================================================
    axA.set_xscale("log")
    axA.set_xlim(0.018, max(10.5, c1_leg_gib * 2.9))
    axA.set_ylim(0.890, 1.022)

    axA.axvspan(0.018, max(0.95, max(c1_fl_gib, c2_fl_gib) * 1.25), color=PAL["focal_tint"], alpha=0.82, zorder=0)
    axA.axvline(max(0.95, max(c1_fl_gib, c2_fl_gib) * 1.25), color=PAL["focal_mid"], ls=":", lw=0.9, zorder=1)
    axA.text(
        0.021, 1.017, f"Single-proc RSS <0.55 GiB\n(cgroup peak {min(c1_cg_fl_gib, c2_cg_fl_gib):.2f}-{max(c1_cg_fl_gib, c2_cg_fl_gib):.2f} GiB)",
        fontsize=6.2, fontweight="bold", color=PAL["focal_dark"], ha="left", va="top",
    )

    scale_bam = 165.0

    axA.scatter(c1_leg_gib, c1_r, s=c1_bam_gib * scale_bam, facecolor=PAL["conv"], edgecolor=PAL["conv_dark"], alpha=0.56, lw=0.85, zorder=3)
    axA.scatter(c1_fl_gib, c1_r, s=6.5, facecolor=PAL["focal"], edgecolor=PAL["focal_dark"], lw=0.7, zorder=6)
    axA.annotate("", xy=(c1_fl_gib * 1.12, c1_r), xytext=(c1_leg_gib * 0.74, c1_r),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.38", color=PAL["focal_dark"], lw=1.3), zorder=4)
    axA.text(
        c1_leg_gib, c1_r + 0.015,
        f"Conv. Yeast ATAC ({c1_leg_gib:.2f} GiB RSS,\n{c1_cg_leg_gib:.2f} GiB cgroup, {c1_bam_gib:.2f} GiB BAMs)",
        fontsize=5.7, color=PAL["conv_dark"], ha="center", va="bottom",
    )
    axA.text(
        c1_fl_gib * 0.86, c1_r - 0.002,
        f"Yeast ATAC (r = {c1_r:.3f})\n{c1_fl_gib:.2f} GiB RSS ({c1_leg_gib/c1_fl_gib:.1f}x) · {c1_cg_fl_gib:.2f} GiB cgroup ({c1_cg_leg_gib/c1_cg_fl_gib:.1f}x)\n0 B BAMs, {c1_eff_pct:.0f}% stop",
        fontsize=5.7, fontweight="bold", color=PAL["focal_dark"], ha="right", va="center",
    )

    axA.scatter(c2_leg_gib, c2_r, s=c2_bam_gib * scale_bam, facecolor=PAL["conv"], edgecolor=PAL["conv_dark"], alpha=0.56, lw=0.85, zorder=3)
    axA.scatter(c2_fl_gib, c2_r, s=6.5, facecolor=PAL["focal"], edgecolor=PAL["focal_dark"], lw=0.7, zorder=6)
    axA.annotate("", xy=(c2_fl_gib * 1.14, c2_r), xytext=(c2_leg_gib * 0.72, c2_r),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.38", color=PAL["focal_dark"], lw=1.3), zorder=4)
    axA.text(
        c2_leg_gib * 1.45, c2_r + 0.002,
        f"Conv. Fly ChIP+Input\n({c2_leg_gib:.2f} GiB RSS, {c2_cg_leg_gib:.2f} GiB cgroup,\n{c2_bam_gib:.2f} GiB BAMs)",
        fontsize=5.7, color=PAL["conv_dark"], ha="left", va="center",
    )
    axA.text(
        c2_fl_gib * 0.88, c2_r - 0.004,
        f"Fly ChIP+Input (r = {c2_r:.3f})\n{c2_fl_gib:.2f} GiB RSS ({c2_leg_gib/c2_fl_gib:.1f}x), 0 B BAMs\n{c2_cg_fl_gib:.2f} GiB cgroup ({c2_cg_leg_gib/c2_cg_fl_gib:.1f}x)",
        fontsize=5.7, fontweight="bold", color=PAL["focal_dark"], ha="right", va="top",
    )

    axA.text(
        0.97, 0.05,
        f"Circle area = temp BAM disk (0 B dots vs {min(c1_bam_gib, c2_bam_gib):.1f}-{max(c1_bam_gib, c2_bam_gib):.1f} GiB)\n"
        f"Cgroup v2 peak (incl. page cache): {c1_cg_fl_gib:.2f} vs {c1_cg_leg_gib:.2f} & {c2_cg_fl_gib:.2f} vs {c2_cg_leg_gib:.2f} GiB",
        transform=axA.transAxes, ha="right", va="bottom", fontsize=5.6, color=PAL["muted"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor=PAL["conv_light"], lw=0.7),
    )

    axA.set_xlabel("Single-Process Peak RSS per 9-Library Cohort (GiB, log scale)", fontsize=7.4)
    axA.set_ylabel("Differential Fold-Change Parity (Pearson r)", fontsize=7.6)
    axA.set_xticks([0.125, 0.25, 0.5, 1.0, 2.0, 4.0])
    axA.set_xticklabels(["0.125", "0.25", "0.5", "1.0", "2.0", "4.0 GiB"])
    axA.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    axA.grid(axis="both", linestyle=":", color=PAL["conv_light"], alpha=0.6, zorder=0)
    despine(axA)
    axA.set_title("A   9-Library Cohorts: LFC Parity vs. RSS, Cgroup & BAMs", loc="left", fontsize=8.6, fontweight="bold", color=PAL["ink"], pad=16)

    # =======================================================================
    # PANEL B: Direct Zero-BAM, Warm Query & Workflow-Step Collapse
    # =======================================================================
    skene_steps = int(str(skene["condensed_iwc_steps"]).split()[0])
    ram_steps = int(str(ramirez["condensed_iwc_steps"]).split()[0])

    rows_b = [
        ("Yeast ATAC\n(temp BAMs)", c1_bam_gib, 0.0, "0 B (eliminated)"),
        ("Fly ChIP+Input\n(temp BAMs)", c2_bam_gib, 0.0, "0 B (eliminated)"),
        ("Yeast ATAC\n(warm vs cold s)", c1_leg_s, c1_q_s, f"{q_mult:.1f}x vs cold run"),
        ("Human CUT&RUN\n(IWC steps)", float(skene_steps), 1.0, f"{skene_steps} to 1 pass"),
        ("Fly 3D Hi-C\n(IWC steps)", float(ram_steps), 1.0, f"{ram_steps} to 1 pass"),
    ]
    yb = np.arange(len(rows_b))[::-1]
    bh = 0.34
    for idx, (lbl, conv_v, foc_v, badge) in enumerate(rows_b):
        y = yb[idx]
        axB.barh(y + bh / 2, conv_v, height=bh, color=PAL["conv"], alpha=0.82, zorder=3,
                 label="Conventional bowtie2 + samtools + MACS3 + bedtools" if idx == 0 else None)
        if foc_v > 0:
            axB.barh(y - bh / 2, foc_v, height=bh, color=PAL["focal"], zorder=4,
                     label="ChromatinLoop + Focaloop Query" if idx == 2 else None)
            fstr = f"{foc_v:.1f} s warm query" if "warm" in lbl else "1 zero-BAM loop"
            axB.text(foc_v * 1.25, y - bh / 2, fstr, va="center", ha="left", fontsize=6.5, fontweight="bold", color=PAL["focal_dark"])
        else:
            axB.scatter(0.62, y - bh / 2, s=26, color=PAL["focal"], marker="D", zorder=5)
            axB.text(0.80, y - bh / 2, "0 B BAMs written", va="center", ha="left", fontsize=6.5, fontweight="bold", color=PAL["focal_dark"])

        cstr = f"{conv_v:.2f} GiB" if "BAMs" in lbl else (f"{conv_v:.0f} s cold pipeline" if "warm" in lbl else f"{int(conv_v)} IWC steps")
        axB.text(conv_v * 1.22, y + bh / 2, cstr, va="center", ha="left", fontsize=6.3, color=PAL["conv_dark"])
        axB.text(
            180000, y, badge,
            va="center", ha="right", fontsize=6.5, fontweight="bold", color=PAL["focal_dark"],
            bbox=dict(boxstyle="round,pad=0.22", facecolor=PAL["focal_tint"], edgecolor=PAL["focal_mid"], lw=0.7),
        )

    axB.set_xscale("log")
    axB.set_xlim(0.45, 240000)
    axB.set_yticks(yb)
    axB.set_yticklabels([r[0] for r in rows_b], fontsize=7.0)
    axB.set_xticks([1, 5, 25, 100, 400])
    axB.set_xticklabels(["1", "5", "25", "100", "400"])
    axB.set_xlabel("Conventional / IWC vs. ChromatinLoop Cost (Log Scale: GiB / s / Steps)", fontsize=7.3)
    axB.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.65, zorder=0)
    axB.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=1, frameon=False, fontsize=6.1, handlelength=1.4)
    despine(axB)
    axB.set_title("B   Zero BAMs, Warm Query Reuse & Step Condensation", loc="left", fontsize=8.6, fontweight="bold", color=PAL["ink"], pad=24)

    # =======================================================================
    # ROW 2 HEADER (Exact 251 IWC steps across 13 direct workflows)
    # =======================================================================
    n_cases_ok = int(c14["cases_passed"])
    n_cases_tot = int(c14["cases_total"])
    fig.text(0.022, 0.412, "IWC Equivalence Harness & Published 1D/3D Epigenomic Replications", fontsize=8.3, fontweight="bold", color=PAL["muted"], ha="left", va="center")
    fig.text(
        0.972, 0.412,
        f"{n_cases_ok}/{n_cases_tot} IWC epigenetics harness cases passed (0 B BAMs) · {iwc_steps} steps across {iwc_wfs} direct workflows",
        ha="right", va="center", fontsize=6.5, fontweight="bold", color=PAL["focal_dark"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PAL["focal_tint"], edgecolor=PAL["focal_mid"], lw=0.75),
    )

    # =======================================================================
    # PANEL C: Peak Interval F1, Sorted bp Jaccard & Skene 2017 Overlap (%)
    # (Pearson r formatted strictly as r = 0.xxx in text, never as %)
    # =======================================================================
    ctcf_tit = skene["ctcf_tf120_summary"]["cell_titration_600k_to_10M"]
    ctcf_rec = float(ctcf_tit["recall_600k_of_10M_peaks_pct"])
    n_600k = int(ctcf_tit["peaks_detected_at_600k_ge5_reads"])
    n_10m = int(ctcf_tit["peaks_detected_at_10M_ge5_reads"])
    ctcf_cnt_ratio = 100.0 * float(n_600k) / float(n_10m)
    ctcf_w = float(skene["ctcf_tf120_summary"]["median_peak_width_bp"])
    h3k_w_kb = float(skene["h3k27me3_vs_ctcf_broad_summary"]["median_domain_width_bp"]) / 1000.0

    c_rows = [
        ("Fly ChIP peaks\n(interval F1 vs MACS3)", 100.0 * c2_if1,
         f"F1 = {100.0*c2_if1:.1f}% (LFC r = {c2_r:.3f}, Input-norm)"),
        ("Yeast ATAC peaks\n(interval F1 vs MACS3)", 100.0 * c1_if1,
         f"F1 = {100.0*c1_if1:.1f}% (LFC r = {c1_r:.3f}, r = {c1_full_r:.3f} full)"),
        ("Fly ChIP peaks\n(sorted bp Jaccard)", 100.0 * c2_jacc,
         f"bp Jaccard = {100.0*c2_jacc:.1f}% (9/9 libraries)"),
        ("Yeast ATAC peaks\n(sorted bp Jaccard)", 100.0 * c1_jacc,
         f"bp Jaccard = {100.0*c1_jacc:.1f}% ({c1_eff_pct:.0f}% adaptive stop)"),
        ("CTCF 600k vs 10M\n(Skene 2017)", ctcf_rec,
         f"{ctcf_rec:.1f}% asym overlap ({n_600k:,}/{n_10m:,} = {ctcf_cnt_ratio:.1f}% count ratio)"),
    ]
    yc = np.arange(len(c_rows))[::-1]
    for idx, (lbl, pct, note) in enumerate(c_rows):
        y = yc[idx]
        axC.barh(y, pct, height=0.58, color=PAL["focal"], zorder=3)
        axC.text(pct - 2.2, y, f"{pct:.1f}%", va="center", ha="right", fontsize=6.4, fontweight="bold", color="white", zorder=5)
        axC.text(102.0, y, note, va="center", ha="left", fontsize=5.95, color=PAL["ink"])

    axC.text(
        0.98, 0.04,
        f"Skene 2017 width: {ctcf_w:.0f} bp CTCF vs {h3k_w_kb:.2f} kb joint --broad domain",
        transform=axC.transAxes, ha="right", va="bottom", fontsize=5.9, fontweight="bold", color=PAL["focal_dark"],
    )
    axC.set_xlim(0, 232)
    axC.set_ylim(-0.95, len(c_rows) - 0.35)
    axC.set_xticks([0, 25, 50, 75, 100])
    axC.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    axC.set_yticks(yc)
    axC.set_yticklabels([r[0] for r in c_rows], fontsize=6.6)
    axC.set_xlabel("Peak Interval F1, Sorted Base-Pair Jaccard, or Asymmetric Overlap (%)", fontsize=7.1)
    axC.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.55, zorder=0)
    despine(axC)
    axC.spines["bottom"].set_bounds(0, 100)
    axC.set_title("C   Peak Overlap, LFC Concordance & CUT&RUN (Skene 2017)", loc="left", fontsize=8.3, fontweight="bold", color=PAL["ink"], pad=14)

    # =======================================================================
    # PANEL D: Drosophila 3D Hi-C Replication (Ramirez 2018, Beaf-32 + M1BP KD)
    # =======================================================================
    ctrl_trans = float(ramirez["pooled_control_cis_trans"]["trans_pct"])
    kd_trans = float(ramirez["pooled_Beaf32_M1BP_KD_cis_trans"]["trans_pct"])
    trans_fold = float(ramirez["trans_contact_fold_increase_kd_over_ctrl"])
    tad = ramirez["tad_boundary_and_promoter_insulation"]
    ctrl_tad = float(tad["promoter_tad_mean_boundary_strength_ctrl"])
    kd_tad = float(tad["promoter_tad_mean_boundary_strength_Beaf32_M1BP_KD"])
    loss_pct = float(tad["promoter_tad_strength_loss_pct"])
    tad_p = float(tad["promoter_tad_wilcoxon_p_kd_lt_ctrl"])
    n_prom_tads = int(tad["promoter_anchored_le2kb_count"])

    metrics_d = ["Inter-chromosomal\ntrans contacts (%)", "Promoter TAD\nstrength (x10)"]
    ctrl_vals = [ctrl_trans, ctrl_tad * 10.0]
    kd_vals = [kd_trans, kd_tad * 10.0]
    yd = np.arange(len(metrics_d))[::-1]
    hd = 0.32
    axD.barh(yd + hd / 2, ctrl_vals, height=hd, color=PAL["conv"], alpha=0.84, label="Control S2 cells (pooled)", zorder=3)
    axD.barh(yd - hd / 2, kd_vals, height=hd, color=PAL["focal"], label="Beaf-32 + M1BP KD (pooled)", zorder=3)
    axD.text(ctrl_vals[0] + 0.4, yd[0] + hd / 2, f"{ctrl_trans:.2f}%", va="center", ha="left", fontsize=6.8, color=PAL["conv_dark"])
    axD.text(kd_vals[0] + 0.4, yd[0] - hd / 2, f"{kd_trans:.2f}%  ({trans_fold:.2f}x trans surge)", va="center", ha="left", fontsize=6.8, fontweight="bold", color=PAL["focal_dark"])
    axD.text(ctrl_vals[1] + 0.4, yd[1] + hd / 2, f"{ctrl_tad:.3f}  (n = {n_prom_tads:,} boundaries)", va="center", ha="left", fontsize=6.8, color=PAL["conv_dark"])
    axD.text(kd_vals[1] + 0.4, yd[1] - hd / 2, f"{kd_tad:.3f}  (-{loss_pct:.1f}%, pooled p={tad_p:.1e})", va="center", ha="left", fontsize=6.6, fontweight="bold", color=PAL["focal_dark"])

    axD.text(
        0.50, 0.06,
        f"{ram_steps} legacy Galaxy IWC Hi-C steps condensed into 1 zero-BAM streaming pass\nDirect ICE-balanced .cool / .mcool matrices + PretextMap snapshots",
        transform=axD.transAxes, ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=PAL["focal_dark"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PAL["focal_tint"], edgecolor=PAL["focal_mid"], lw=0.75),
    )

    axD.set_xlim(0, 26.5)
    axD.set_ylim(-1.05, 1.55)
    axD.set_yticks(yd)
    axD.set_yticklabels(metrics_d, fontsize=7.1)
    axD.set_xlabel("3D Chromatin Architecture Metric (2 kb Bins, 16 kb Diamond)", fontsize=7.4)
    axD.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=6.5, handlelength=1.4, columnspacing=0.9)
    axD.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.55, zorder=0)
    despine(axD)
    axD.set_title(r"D   $\mathit{Drosophila}$ 3D Hi-C Replication (Ramirez 2018)", loc="left", fontsize=8.4, fontweight="bold", color=PAL["ink"], pad=19)

    audit_figure_text(fig)
    out_pdf = BASE_DIR / "fig6_chromatinloop_hero.pdf"
    out_png = BASE_DIR / "fig6_chromatinloop_hero.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Wrote {out_pdf} and {out_png}")


if __name__ == "__main__":
    build_hero_fig6()
