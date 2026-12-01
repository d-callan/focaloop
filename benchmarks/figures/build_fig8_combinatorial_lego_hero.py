#!/usr/bin/env python3
"""Unified Capstone Figure 8 — Combining Focaloops as Modular Building Blocks.

100% data-driven from verified multi-loop synthesis JSONs in ../historical_pre051/:
  - Column A (syn1_songbird_summary.json): Songbird 2026 T2T Dark Chromosomes
    (ExpressionLoop + ChromatinLoop + VariationLoop, 172 analysed runs = 92 RNA + 40 chromatin + 40 WGS) —
    5.8x G4 quadruplex enrichment in active Dot A-compartments (56.1% vs 9.7% macro-A), 16.4M polymorphic
    loci across 40 WGS genomes, and singing Dot DEGs (NR4A1, FOSB) + explicitly labeled chrW female DEGs
    (_012600 ATP5F1A-like, _012865 PC4-like, _012618 SPINW-like, _012644 SMAD2W-like).
  - Column B (syn4_insulator_summary.json): Cross-Species 3D Insulator Perturbations
    (ChromatinLoop + ExpressionLoop, 37 RNA/PRO-seq of 79 runs) — canonical DEG counts across all 4 cohorts
    and downstream 5-kb border readthrough across disrupted Q1 vs least-disrupted Q4 (including negative
    human colon log2FC values).
  - Column C (syn2_progress.json): Human FMT In Vivo Bacterial Strain Tracking
    (MetaLoop + VariationLoop, 12/14 donor batches, 109 metagenomes) — 9.0x clonal donor strain engraftment
    (1.89% to 17.07%) and purifying selection (pN/pS = 0.438, 49N/35S) with exact (N=.../S=...) counts on every bar.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.6,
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
    "accent": "#0072B2",
    "ink": "#0F172A",
    "muted": "#64748B",
}

HERE = Path(__file__).resolve().parent
HIST_DIR = HERE.parent / "historical_pre051"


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
        (r"\b(SRR|ERR|DRR|PRJNA|PRJEB|GSE|GSM|HG00\d|GM\d{4}|K562|HCT-116|bTaeGut|mMelMel|klBraLanc)\w*\b", "raw accession/cell code"),
    ]
    for t in fig.findobj(mpl.text.Text):
        txt = t.get_text()
        if not txt.strip():
            continue
        for pat, desc in forbidden:
            if re.search(pat, txt):
                raise ValueError(f"Hygiene check failed ({desc}) in text: {txt!r}")


def build_hero_fig8() -> None:
    syn1 = json.loads((HIST_DIR / "syn1_songbird_summary.json").read_text(encoding="utf-8"))
    syn2 = json.loads((HIST_DIR / "syn2_progress.json").read_text(encoding="utf-8"))
    syn4 = json.loads((HIST_DIR / "syn4_insulator_summary.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(11.0, 6.35), facecolor="white")

    pill = FancyBboxPatch(
        (0.020, 0.928), 0.195, 0.046,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        facecolor=PAL["focal"], edgecolor="none",
        transform=fig.transFigure, zorder=5,
    )
    fig.patches.append(pill)
    fig.text(0.1175, 0.951, "Multi-Loop Composition", fontsize=10.2, fontweight="bold", color="white", ha="center", va="center", zorder=6)
    fig.text(
        0.230, 0.951,
        "Composing Focaloops as modular zero-BAM building blocks across chromatin, expression, and variation space",
        fontsize=9.1, fontweight="bold", color=PAL["ink"], ha="left", va="center",
    )
    fig.lines.append(mpl.lines.Line2D([0.020, 0.980], [0.912, 0.912], transform=fig.transFigure, color=PAL["conv_light"], lw=1.0))

    s1_rna = sum(int(c["n_samples"]) for c in syn1["expressionloop_cohorts"].values())
    s1_chr = sum(int(c["n_samples"]) for c in syn1["chromatinloop_cohorts"].values())
    s1_wgs = int(syn1["variationloop_popgen"]["n_genomes_analyzed"])
    s1_tot = s1_rna + s1_chr + s1_wgs

    s2_batches = int(syn2["batches_done"])
    s2_samples = int(syn2["samples_done"])

    s4_samples = sum(
        int(b["rnaseq_leakage"]["n_samples"])
        for b in syn4["batches"].values()
        if "rnaseq_leakage" in b and b["rnaseq_leakage"]["n_samples"] is not None
    )
    s4_tot_runs = int(syn4["total_manifest_runs"])

    col_specs = [
        (0.185, "A   Songbird T2T Dark Chromosomes", f"Expr + Chrom + Var ({s1_tot} runs: {s1_rna} RNA, {s1_chr} chrom, {s1_wgs} WGS)"),
        (0.515, "B   Cross-Species 3D Insulator Perturbations", f"Chromatin + Expression ({s4_samples} RNA/PRO-seq of {s4_tot_runs} runs)"),
        (0.835, "C   Human FMT In Vivo Strain Tracking", f"Meta + Variation ({s2_batches}/14 batches, {s2_samples} runs)"),
    ]
    for cx, title, chain in col_specs:
        fig.text(cx, 0.875, title, fontsize=8.4, fontweight="bold", color=PAL["ink"], ha="center", va="center")
        fig.text(
            cx, 0.838, chain, fontsize=6.1, fontweight="bold", color=PAL["focal_dark"],
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=PAL["focal_tint"], edgecolor=PAL["focal_mid"], lw=0.7),
        )

    fig.lines.append(mpl.lines.Line2D([0.352, 0.352], [0.06, 0.89], transform=fig.transFigure, color=PAL["conv_light"], lw=0.75, ls="--"))
    fig.lines.append(mpl.lines.Line2D([0.678, 0.678], [0.06, 0.89], transform=fig.transFigure, color=PAL["conv_light"], lw=0.75, ls="--"))

    axA1 = fig.add_axes([0.118, 0.505, 0.212, 0.265])
    axA2 = fig.add_axes([0.118, 0.115, 0.212, 0.295])
    axB1 = fig.add_axes([0.448, 0.505, 0.210, 0.265])
    axB2 = fig.add_axes([0.448, 0.115, 0.210, 0.295])
    axC1 = fig.add_axes([0.775, 0.550, 0.195, 0.220])
    axC2 = fig.add_axes([0.775, 0.150, 0.195, 0.285])

    # =======================================================================
    # COLUMN A: Songbird 2026 T2T Dark Chromosomes (from syn1_songbird_summary.json)
    # =======================================================================
    g4_block = syn1["chromatinloop_cohorts"]["chrom_PRJNA269549_Singing_H3K27ac"]["g4_and_compartment_coupling"]
    comp_map = g4_block["by_chrom_class_and_compartment"]
    g4_fold = float(g4_block["dot_A_over_macro_A_g4_fold_enrichment"])
    pg = syn1["variationloop_popgen"]
    pg_cls = pg["popgen_by_bTaeGut7_chromosome_class"]
    poly_m = float(pg["n_polymorphic_loci"]) / 1e6
    pi_macro = float(pg_cls["Macro"]["mean_pi_per_kb"])
    pi_dot = float(pg_cls["Dot_Strict"]["mean_pi_per_kb"])
    pi_w = float(pg_cls["chrW_nonPAR"]["mean_pi_per_kb"])

    g4_rows = [
        ("11 Strict Dot\n(A-compart.)", float(comp_map["Dot_Strict:A"]["mean_g4_pct"]), f"{comp_map['Dot_Strict:A']['mean_g4_pct']:.1f}% ({g4_fold:.1f}x)", PAL["focal"]),
        ("11 Strict Dot\n(B-compart.)", float(comp_map["Dot_Strict:B"]["mean_g4_pct"]), f"{comp_map['Dot_Strict:B']['mean_g4_pct']:.1f}%", PAL["focal_mid"]),
        ("Relaxed micro\n(A-compart.)", float(comp_map["Relaxed_Micro:A"]["mean_g4_pct"]), f"{comp_map['Relaxed_Micro:A']['mean_g4_pct']:.1f}%", PAL["conv"]),
        ("Macrochr.\n(A-compart.)", float(comp_map["Macro:A"]["mean_g4_pct"]), f"{comp_map['Macro:A']['mean_g4_pct']:.1f}%", PAL["conv_dark"]),
    ]
    ya1 = np.arange(len(g4_rows))[::-1]
    for yi, (lbl, val, note, col) in zip(ya1, g4_rows):
        axA1.barh(yi, val, height=0.56, color=col, zorder=3)
        axA1.text(
            val + 1.4, yi, note, va="center", ha="left", fontsize=6.0,
            fontweight="bold" if col == PAL["focal"] else "normal",
            color=PAL["focal_dark"] if col == PAL["focal"] else PAL["conv_dark"],
        )
    axA1.text(
        0.03, 0.03,
        f"{s1_wgs} WGS ({poly_m:.1f}M poly): pi = {pi_macro:.1f} macro / {pi_dot:.1f} Dot / {pi_w:.2f} chrW /kb",
        transform=axA1.transAxes, ha="left", va="bottom", fontsize=5.2, fontweight="bold", color=PAL["focal_dark"],
    )
    axA1.set_xlim(0, 92.0)
    axA1.set_ylim(-0.85, len(g4_rows) - 0.35)
    axA1.set_xticks([0, 20, 40, 60])
    axA1.set_xticklabels(["0%", "20%", "40%", "60%"])
    axA1.set_yticks(ya1)
    axA1.set_yticklabels([r[0] for r in g4_rows], fontsize=6.3)
    axA1.set_xlabel("G4 Quadruplex Motif Coverage (%)", fontsize=6.9)
    axA1.set_title("Active Dot Compartments Are G4-Rich", loc="left", fontsize=7.4, fontweight="bold", color=PAL["ink"], pad=5)
    axA1.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.55, zorder=0)
    despine(axA1)
    axA1.spines["bottom"].set_bounds(0, 60)

    b1 = syn1["expressionloop_cohorts"]["B1_HVC_RA_Singing_vs_Silent"]
    b2a = syn1["expressionloop_cohorts"]["B2a_RA_SexDimorphic_20d_50d_Regression"]
    dot_by_sym = {d["symbol"]: d for d in b1["top_rescued_dot_chromosome_degs"]}
    chrw_by_suffix = {d["gene_id"].split("_")[-1]: d for d in b2a["top_rescued_chrW_female_degs"]}

    w_012600 = chrw_by_suffix["012600"]
    w_012865 = chrw_by_suffix["012865"]
    w_012618 = chrw_by_suffix["012618"]
    w_012644 = chrw_by_suffix["012644"]

    gene_rows = [
        ("NR4A1 (chr29 Dot)", float(dot_by_sym["NR4A1"]["log2FoldChange"]), f"+{dot_by_sym['NR4A1']['log2FoldChange']:.2f} singing", True),
        ("FOSB (chr34 Dot)", float(dot_by_sym["FOSB"]["log2FoldChange"]), f"+{dot_by_sym['FOSB']['log2FoldChange']:.2f} singing", True),
        ("ATP5F1A-like (W _012600)", float(w_012600["log2FoldChange"]), f"+{w_012600['log2FoldChange']:.2f} female", False),
        ("PC4-like (W _012865)", float(w_012865["log2FoldChange"]), f"+{w_012865['log2FoldChange']:.2f} female", False),
        ("SPINW-like (W _012618)", float(w_012618["log2FoldChange"]), f"+{w_012618['log2FoldChange']:.2f} female", False),
        ("SMAD2W-like (W _012644)", float(w_012644["log2FoldChange"]), f"+{w_012644['log2FoldChange']:.2f} female", False),
    ]
    ya2 = np.arange(len(gene_rows))[::-1]
    n_dot_expr = int(b1["expressed_genes_by_class"]["Dot_Strict"])
    n_w_degs = int(b2a["sig_deg_fdr05_by_class"]["chrW_nonPAR"])
    for yi, (lbl, lfc, note, is_dot) in zip(ya2, gene_rows):
        col = PAL["focal"] if is_dot else PAL["accent"]
        axA2.plot([0, lfc], [yi, yi], color=col, lw=2.0, zorder=3)
        axA2.scatter(lfc, yi, s=30, color=col, zorder=4)
        axA2.text(lfc + 0.40, yi, note, va="center", ha="left", fontsize=5.8, fontweight="bold", color=PAL["focal_dark"] if is_dot else PAL["accent"])
    axA2.set_xlim(0, 21.0)
    axA2.set_xticks([0, 4, 8, 12])
    axA2.set_yticks(ya2)
    axA2.set_yticklabels([r[0] for r in gene_rows], fontsize=5.8)
    axA2.set_xlabel("Differential Expression (log2FC)", fontsize=6.9)
    axA2.set_title(f"{n_dot_expr:,} Dot Expr. & {n_w_degs} Female chrW DEGs", loc="left", fontsize=7.2, fontweight="bold", color=PAL["ink"], pad=5)
    axA2.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.55, zorder=0)
    despine(axA2)
    axA2.spines["bottom"].set_bounds(0, 13)

    # =======================================================================
    # COLUMN B: Cross-Species 3D Insulator Perturbations (from syn4_insulator_summary.json)
    # =======================================================================
    b_s2 = syn4["batches"]["B2_dm6_S2_RNAi"]["rnaseq_leakage"]
    b_bg3 = syn4["batches"]["B3_dm6_BG3_HiC_RNA"]["rnaseq_leakage"]
    b_mm = syn4["batches"]["B5_mm39_Nora_CTCF_AID"]["rnaseq_leakage"]
    b_hs = syn4["batches"]["B6_hg38_Rao_RAD21_mAC"]["rnaseq_leakage"]

    deg_rows = [
        ("Fruit fly S2\n(pooled 6-factor KD)", int(b_s2["canonical_deg_fdr05"]), f"{int(b_s2['canonical_deg_fdr05'])} DEGs", PAL["focal"]),
        ("Mouse ESC\n(CTCF degron)", int(b_mm["canonical_deg_fdr05"]), f"{int(b_mm['canonical_deg_fdr05']):,} DEGs", PAL["conv"]),
        ("Fruit fly BG3\n(neuronal KD)", int(b_bg3["canonical_deg_fdr05"]), f"{int(b_bg3['canonical_deg_fdr05']):,} DEGs", PAL["accent"]),
        ("Human colon\n(RAD21 PRO-seq)", int(b_hs["canonical_deg_fdr05"]), f"{int(b_hs['canonical_deg_fdr05']):,} DEGs", PAL["conv_dark"]),
    ]
    yb1 = np.arange(len(deg_rows))[::-1]
    for yi, (lbl, val, note, col) in zip(yb1, deg_rows):
        axB1.barh(yi, val, height=0.56, color=col, zorder=3)
        axB1.text(
            val * 1.28, yi, note, va="center", ha="left", fontsize=6.1,
            fontweight="bold" if col in (PAL["focal"], PAL["accent"]) else "normal",
            color=PAL["focal_dark"] if col == PAL["focal"] else (PAL["accent"] if col == PAL["accent"] else PAL["conv_dark"]),
        )
    axB1.set_xscale("log")
    axB1.set_xlim(1.0, 220000)
    axB1.set_xticks([1, 10, 100, 1000, 5000])
    axB1.set_xticklabels(["1", "10", "100", "1k", "5k"])
    axB1.xaxis.set_minor_locator(mpl.ticker.FixedLocator([2, 3, 5, 20, 30, 50, 200, 300, 500, 2000, 3000]))
    axB1.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    axB1.set_yticks(yb1)
    axB1.set_yticklabels([r[0] for r in deg_rows], fontsize=6.2)
    axB1.set_xlabel("Canonical DEGs (mRNA or PRO-seq, FDR < 0.05)", fontsize=6.8)
    axB1.set_title("Context-Specific Transcriptional Shift", loc="left", fontsize=7.4, fontweight="bold", color=PAL["ink"], pad=5)
    axB1.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.55, zorder=0)
    despine(axB1)
    axB1.spines["bottom"].set_bounds(1.0, 5000.0)

    # Bottom B: Disrupted Q1 vs Least-Disrupted Q4 5-kb border readthrough (xlim includes negative values!)
    rt_cohorts = [
        ("Fly S2", b_s2["comparative_boundary_leakage"]["downstream_5kb_readthrough"]),
        ("Fly BG3", b_bg3["comparative_boundary_leakage"]["downstream_5kb_readthrough"]),
        ("Mouse ESC", b_mm["comparative_boundary_leakage"]["downstream_5kb_readthrough"]),
        ("Human colon", b_hs["comparative_boundary_leakage"]["downstream_5kb_readthrough"]),
    ]
    yb2 = np.arange(len(rt_cohorts))[::-1]
    bh = 0.30
    axB2.axvline(0.0, color=PAL["conv_dark"], lw=0.75, ls=":", zorder=2)
    for idx, (lbl, rt) in enumerate(rt_cohorts):
        yi = yb2[idx]
        q1 = float(rt["mean_log2fc_collapsed_Q1"])
        q4 = float(rt["mean_log2fc_intact_Q4"])
        pv = float(rt["mannwhitney_p_collapsed_gt_intact"])
        axB2.barh(yi + bh / 2, q1, height=bh, color=PAL["focal"], zorder=3, label="Disrupted Q1" if idx == 0 else None)
        axB2.barh(yi - bh / 2, q4, height=bh, color=PAL["conv"], zorder=3, label="Least-disrupted Q4" if idx == 0 else None)
        txt_x = max(q1, q4, 0.0) + 0.035
        note_rt = f"{q1:+.3f} / {q4:+.3f} (p={pv:.2f})" if q1 < 0.01 else f"p = {pv:.2f} (null)"
        axB2.text(txt_x, yi, note_rt, va="center", ha="left", fontsize=5.65, color=PAL["conv_dark"])
    axB2.set_xlim(-0.15, 0.98)
    axB2.set_xticks([-0.15, 0.0, 0.2, 0.4, 0.6])
    axB2.set_xticklabels(["-0.15", "0", "0.2", "0.4", "0.6"])
    axB2.set_yticks(yb2)
    axB2.set_yticklabels([r[0] for r in rt_cohorts], fontsize=6.3)
    axB2.set_xlabel("Downstream 5-kb Readthrough (mean log2FC)", fontsize=6.8)
    axB2.legend(loc="center right", bbox_to_anchor=(1.01, 0.37), frameon=True, facecolor="white", edgecolor=PAL["conv_light"], fontsize=5.5)
    axB2.set_title("No Local 5-kb Border Readthrough Shift", loc="left", fontsize=7.3, fontweight="bold", color=PAL["ink"], pad=5)
    axB2.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.55, zorder=0)
    despine(axB2)
    axB2.spines["bottom"].set_bounds(-0.15, 0.6)

    # =======================================================================
    # COLUMN C: Human FMT In Vivo Strain Tracking (from syn2_progress.json)
    # =======================================================================
    eng = syn2["samestr_clonal_engraftment"]
    pre_pct = float(eng["donor_to_pre_fmt_rate_pct"])
    post_pct = float(eng["donor_to_post_fmt_rate_pct"])
    eng_fold = post_pct / pre_pct
    eng_rows = [
        ("Pre-FMT\nbaseline", pre_pct, f"{pre_pct:.2f}% ({eng['donor_to_pre_fmt_shared']}/{eng['donor_to_pre_fmt_comparable']})", PAL["conv"]),
        ("Post-FMT\nrecipients", post_pct, f"{post_pct:.1f}% ({eng_fold:.1f}x)", PAL["focal"]),
    ]
    yc1 = np.arange(len(eng_rows))[::-1]
    for yi, (lbl, val, note, col) in zip(yc1, eng_rows):
        axC1.barh(yi, val, height=0.54, color=col, zorder=3)
        axC1.text(
            val + 0.5, yi, note, va="center", ha="left", fontsize=6.1,
            fontweight="bold" if col == PAL["focal"] else "normal",
            color=PAL["focal_dark"] if col == PAL["focal"] else PAL["conv_dark"],
        )
    axC1.set_xlim(0, 29.5)
    axC1.set_xticks([0, 5, 10, 15, 20])
    axC1.set_xticklabels(["0%", "5%", "10%", "15%", "20%"])
    axC1.set_yticks(yc1)
    axC1.set_yticklabels([r[0] for r in eng_rows], fontsize=6.4)
    axC1.set_xlabel("Clonal Donor Strain Sharing (%)", fontsize=6.9)
    axC1.set_title("Donor Strain Engraftment Surge", loc="left", fontsize=7.4, fontweight="bold", color=PAL["ink"], pad=5)
    axC1.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.55, zorder=0)
    despine(axC1)
    axC1.spines["bottom"].set_bounds(0, 20)

    g_pnps = syn2["global_de_novo_pn_ps"]
    m_pnps = syn2["major_clonal_sweeps_wsaf50_pn_ps"]
    scg_pnps = syn2["functional_category_pn_ps"]["core_housekeeping_SCG"]
    bg_pnps = syn2["functional_category_pn_ps"]["other_ORF"]

    pnps_rows = [
        ("Neutral\nexpectation", 1.00, "1.00 (neutral)", PAL["conv"]),
        ("Background\nORFs", float(bg_pnps["pn_ps"]), f"{bg_pnps['pn_ps']:.3f} ({bg_pnps['n_obs']}N/{bg_pnps['s_obs']}S)", PAL["focal_mid"]),
        (f"All {syn2['total_de_novo_adaptive_sweeps']} allele\nshifts (>=15 pp)", float(g_pnps["pn_ps"]), f"{g_pnps['pn_ps']:.3f} ({g_pnps['n_obs']}N/{g_pnps['s_obs']}S)", PAL["focal"]),
        ("Major clonal\n(WSAF >= 0.5)", float(m_pnps["pn_ps"]), f"{m_pnps['pn_ps']:.3f} ({m_pnps['n_obs']}N/{m_pnps['s_obs']}S)", PAL["focal"]),
        ("Core SCG\nhousekeeping", float(scg_pnps["pn_ps"]), f"{scg_pnps['pn_ps']:.3f} ({scg_pnps['n_obs']}N/{scg_pnps['s_obs']}S)", PAL["accent"]),
    ]
    yc2 = np.arange(len(pnps_rows))[::-1]
    axC2.axvline(1.0, color=PAL["conv_dark"], ls="--", lw=0.8, zorder=1)
    for yi, (lbl, val, note, col) in zip(yc2, pnps_rows):
        axC2.barh(yi, val, height=0.58, color=col, zorder=3)
        axC2.text(
            val + 0.03, yi, note, va="center", ha="left", fontsize=5.65,
            fontweight="bold" if col != PAL["conv"] else "normal",
            color=PAL["focal_dark"] if col in (PAL["focal"], PAL["focal_mid"]) else (PAL["accent"] if col == PAL["accent"] else PAL["conv_dark"]),
            bbox=dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.92),
            zorder=5,
        )
    axC2.set_xlim(0.0, 1.80)
    axC2.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axC2.set_yticks(yc2)
    axC2.set_yticklabels([r[0] for r in pnps_rows], fontsize=6.1)
    axC2.set_xlabel("Nonsynonymous / Synonymous Ratio (pN/pS)", fontsize=6.8)
    axC2.set_title("Purifying Selection In Vivo (pN/pS < 1)", loc="left", fontsize=7.4, fontweight="bold", color=PAL["ink"], pad=5)
    axC2.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.55, zorder=0)
    despine(axC2)
    axC2.spines["bottom"].set_bounds(0.0, 1.0)

    fig.text(
        0.50, 0.028,
        f"All three multi-loop syntheses streamed directly from public archives with {syn1['intermediate_bam_bytes']} B intermediate BAMs",
        ha="center", va="center", fontsize=6.7, color=PAL["muted"],
    )

    audit_figure_text(fig)
    out_pdf = HERE / "fig8_combinatorial_lego_hero.pdf"
    out_png = HERE / "fig8_combinatorial_lego_hero.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Wrote {out_pdf} and {out_png}")


if __name__ == "__main__":
    build_hero_fig8()
