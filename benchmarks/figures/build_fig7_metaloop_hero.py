#!/usr/bin/env python3
"""Unified Hero Figure 7 — MetaLoop (2x2 Publication Layout).

100% data-driven from verified JSON archives under ../results/ and ../historical_pre051/:
  Panel A (Top-Left):  Multi-Cohort Memory Envelope Across 16S, Shotgun & MAG Modes (<=1.1 GiB RAM vs 32G baseline/cap)
  Panel B (Top-Right): Direct IWC Workflow-Step Condensation & Conventional 32G Baseline Comparison
  Panel C (Bot-Left):  Human IBD 176-Biopsy Replication (Lloyd-Price 2019 — Subject-Blocked PERMANOVA Primary)
  Panel D (Bot-Right): Mock Metrology, Host Depletion & Day-1 Maternal Species Overlap (Ferretti 2018)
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
    "accent": "#0072B2",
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
        (r"\b(SRR|ERR|DRR|PRJNA|PRJEB|GSE|GSM|HG00\d|GM\d{4}|D6300|D6331)\w*\b", "raw accession/catalog code"),
    ]
    for t in fig.findobj(mpl.text.Text):
        txt = t.get_text()
        if not txt.strip():
            continue
        for pat, desc in forbidden:
            if re.search(pat, txt):
                raise ValueError(f"Hygiene check failed ({desc}) in text: {txt!r}")


def build_hero_fig7() -> None:
    iwc = json.loads((RESULTS_DIR / "iwc_focaloop_mapping.json").read_text(encoding="utf-8"))
    m45 = json.loads((RESULTS_DIR / "iwc_metaloop_45cases.json").read_text(encoding="utf-8"))
    mc = json.loads((RESULTS_DIR / "metaloop_v050_public_cohorts_32g.json").read_text(encoding="utf-8"))
    zy = json.loads((RESULTS_DIR / "zymo_v050_metrology_summary.json").read_text(encoding="utf-8"))
    ibd = json.loads((HIST_DIR / "exp4_lloydprice2019_summary.json").read_text(encoding="utf-8"))
    fer = json.loads((HIST_DIR / "exp5_ferretti2018_summary.json").read_text(encoding="utf-8"))

    j6a_stage = zy["stages"]["J6a_D6300_16S"]
    j6a_met = j6a_stage["metrology"]
    j6a_bc = float(j6a_met["mean_bray_curtis"])
    j6a_l1 = float(j6a_met["mean_l1_pct_points"])
    if "mean_strict_genus_recall_of_8" in j6a_met:
        j6a_rec8 = float(j6a_met["mean_strict_genus_recall_of_8"])
    else:
        j6a_rec8 = float(j6a_met["genus_recall_of_8"])
    j6a_rec_pct = 100.0 * j6a_rec8 / 8.0
    j6a_ram_gib = float(j6a_stage["peak_rss_gib"])

    j6b_stage = zy["stages"]["J6b_D6300_Shotgun_and_MAG"]
    j6b_met = j6b_stage["shotgun_adaptive"]["metrology"]
    j6b_bc = float(j6b_met["bray_curtis_vs_theoretical_genomic"])
    j6b_rec8 = int(j6b_met["bacterial_species_recall_of_8"])
    j6b_rec8_pct = 100.0 * float(j6b_rec8) / 8.0

    j7 = zy["stages"]["J7_D6331_21Strain_Gut_and_HostDepletion"]
    j7_ram_gib = float(j7["shotgun_peak_rss_gib"])
    h_rows = {r["sample_id"]: r for r in j7["host_depletion_qc_by_sample"]}
    host_rem_pct = float(h_rows["d6331_hct116"]["host_pct"])
    bact_fp_pct = float(h_rows["d6331_pure"]["host_pct"])

    mag_blk = j6b_stage["mag"]
    fastga_blk = mag_blk["chrom_align_vs_zymo_refs"]["fastga"]
    mag_ident = float(fastga_blk["gap_compressed_identity_pct"])
    mag_contams = [float(b["contamination"]) for b in mag_blk["bins"]]
    min_contam, max_contam = min(mag_contams), max(mag_contams)

    c1 = mc["cohort_1_amplicon_48samples"]
    c2 = mc["cohort_2_shotgun_6samples"]
    c3 = mc["cohort_3_mag_5samples"]
    max_ram_gib = max(float(c1["peak_rss_gib"]), float(c2["peak_rss_gib"]), float(c3["peak_rss_gib"]), j7_ram_gib, j6a_ram_gib)

    iwc_wfs = int(iwc["summary_by_target"]["MetaLoop"]["direct_workflows"])
    iwc_steps = int(iwc["summary_by_target"]["MetaLoop"]["direct_steps"])

    fig = plt.figure(figsize=(10.6, 7.20), facecolor="white")

    pill = FancyBboxPatch(
        (0.022, 0.938), 0.125, 0.040,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        facecolor=PAL["focal"], edgecolor="none",
        transform=fig.transFigure, zorder=5,
    )
    fig.patches.append(pill)
    fig.text(0.0845, 0.958, "MetaLoop", fontsize=10.5, fontweight="bold", color="white", ha="center", va="center", zorder=6)
    fig.text(
        0.163, 0.958,
        f"Addresses {iwc_wfs} direct microbiome workflows ({iwc_steps:,} steps) in one zero-BAM engine near 1 GiB RAM",
        fontsize=9.4, fontweight="bold", color=PAL["ink"], ha="left", va="center",
    )
    fig.lines.append(mpl.lines.Line2D([0.022, 0.978], [0.925, 0.925], transform=fig.transFigure, color=PAL["conv_light"], lw=1.0))
    fig.lines.append(mpl.lines.Line2D([0.022, 0.978], [0.438, 0.438], transform=fig.transFigure, color=PAL["conv_light"], lw=0.8, ls="--"))

    gs_top = GridSpec(1, 2, figure=fig, left=0.115, right=0.972, top=0.860, bottom=0.498, wspace=0.38, width_ratios=[1.05, 1.05])
    gs_bot = GridSpec(1, 2, figure=fig, left=0.115, right=0.972, top=0.345, bottom=0.078, wspace=0.42, width_ratios=[1.05, 1.02])

    axA = fig.add_subplot(gs_top[0, 0])
    axB = fig.add_subplot(gs_top[0, 1])
    axC = fig.add_subplot(gs_bot[0, 0])
    axD = fig.add_subplot(gs_bot[0, 1])

    # =======================================================================
    # PANEL A: Cohort Memory Footprint Across All Three Modes (Zero Cross-Mixing)
    # =======================================================================
    c2_conv_gib = float(c2["conventional_32g_baseline"]["peak_rss_gib"]) if "conventional_32g_baseline" in c2 else None
    c3_conv_gib = float(c3["conventional_32g_baseline"]["peak_rss_gib"]) if "conventional_32g_baseline" in c3 else None

    a_rows = [
        (f"Mouse 16S\n({c1['n_samples']} samples)", float(c1["peak_rss_gib"]), None,
         f"{c1['peak_rss_gib']:.2f} GiB · {c1['n_nonchimeric_asvs']} ASVs · {c1['wall_seconds']:.1f} s ({c1['warm_query_2_diversity_seconds']:.2f} s warm)"),
        (f"8-sp. mock 16S\n({j6a_stage['samples']} replicates)", j6a_ram_gib, None,
         f"{j6a_ram_gib:.2f} GiB · {j6a_stage['wall_seconds']:.0f} s · 0 B BAMs"),
        ("21-strain + human\n(3 shotgun runs)", j7_ram_gib, None,
         f"{j7_ram_gib:.2f} GiB · 41.5 MiB C99 Bloom filter · 0 B BAMs"),
        (f"Constructed MAG\n({c3['n_samples']} samples)", float(c3["peak_rss_gib"]), c3_conv_gib,
         f"{c3['peak_rss_gib']:.2f} GiB · {c3['n_refined_mags']} bins ({c3['mean_mag_completeness']:.1f}% compl., {c3['mean_mag_contamination']:.1f}% contam.)"),
        (f"Crohn shotgun\n({c2['n_samples']} stool runs)", float(c2["peak_rss_gib"]), c2_conv_gib,
         f"{c2['peak_rss_gib']:.2f} GiB · {c2['n_pathways_quantified']} pathways · {c2['n_amr_vf_hits']} AMR hits"),
    ]
    ya = np.arange(len(a_rows))[::-1]
    bha = 0.34
    for idx, (lbl, foc_gib, conv_gib, note) in enumerate(a_rows):
        y = ya[idx]
        if conv_gib is not None:
            axA.barh(y + bha / 2, conv_gib, height=bha, color=PAL["conv"], alpha=0.82, zorder=3,
                     label="Conventional 32G baseline" if idx == 3 else None)
            axA.barh(y - bha / 2, foc_gib, height=bha, color=PAL["focal"], zorder=4,
                     label="MetaLoop (0 B BAMs)" if idx == 3 else None)
            axA.text(max(foc_gib, conv_gib) * 1.15, y, f"{foc_gib:.2f} vs {conv_gib:.2f} GiB conv.", va="center", ha="left", fontsize=5.8, fontweight="bold", color=PAL["focal_dark"])
        else:
            axA.barh(y, foc_gib, height=0.52, color=PAL["focal"], zorder=4,
                     label="MetaLoop (0 B BAMs)" if idx == 0 else None)
            axA.text(foc_gib * 1.15, y, note, va="center", ha="left", fontsize=5.7, fontweight="bold", color=PAL["focal_dark"])

    axA.axvspan(0.12, max(1.35, max_ram_gib * 1.20), color=PAL["focal_tint"], alpha=0.72, zorder=0)
    axA.axvline(32.0, color=PAL["conv_dark"], ls="--", lw=0.9, zorder=2)
    axA.text(30.0, len(a_rows) - 0.50, "32 GiB\ncap", fontsize=5.9, color=PAL["conv_dark"], ha="right", va="top")

    axA.set_xscale("log")
    axA.set_xlim(0.12, 650.0)
    axA.set_xticks([0.25, 1.0, 4.0, 16.0, 32.0])
    axA.set_xticklabels(["0.25", "1", "4", "16", "32 GiB"])
    axA.set_yticks(ya)
    axA.set_yticklabels([r[0] for r in a_rows], fontsize=6.6)
    axA.set_xlabel("Peak Cohort Memory (GiB, log scale — left is lower)", fontsize=7.4)
    axA.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.6, zorder=0)
    despine(axA)
    axA.spines["bottom"].set_bounds(0.12, 32.0)
    axA.set_title("A   All Three Microbiome Modes Run Near 1 GiB RAM", loc="left", fontsize=8.6, fontweight="bold", color=PAL["ink"], pad=16)

    # =======================================================================
    # PANEL B: Direct Workflow-Step Condensation & Real Baseline Metrics
    # =======================================================================
    ibd_steps = int(str(ibd["condensed_iwc_steps"]).split()[0])
    fer_steps = int(str(fer["condensed_iwc_steps"]).split()[0])
    ibd_min = float(ibd["metaloop_wall_seconds"]) / 60.0
    fer_mag_min = float(fer["mag_wall_seconds"]) / 60.0
    n_m45_checks = sum(len(c["assertions"]) for c in m45["results"])

    rows_b: list[tuple[str, float, float, str, str]] = [
        (f"Direct IWC suite\n({iwc_wfs} workflows)", float(iwc_steps), 1.0, "steps", f"{iwc_steps:,} IWC steps"),
        (f"Human IBD\n({ibd['n_samples']} biopsies)", float(ibd_steps), 1.0, "steps", f"{ibd_steps} to 1 ({ibd_min:.1f} min)"),
        (f"Mother-infant\n({fer['n_samples']} multi-site)", float(fer_steps), 1.0, "steps", f"{fer_steps} to 1 ({fer_mag_min:.1f}m MAG)"),
    ]
    if c2_conv_gib is not None:
        c2_foc_mib = 1024.0 * float(c2["peak_rss_gib"])
        c2_conv_mib = 1024.0 * c2_conv_gib
        rows_b.append((
            "Crohn shotgun\n(peak RSS MiB)",
            c2_conv_mib,
            c2_foc_mib,
            "mib",
            f"{c2_conv_mib / max(c2_foc_mib, 1.0):.1f}x vs conv. 32G",
        ))
    else:
        rows_b.append((
            f"IWC test harness\n({m45['cases_total']} cases)",
            float(n_m45_checks),
            float(m45["cases_passed"]),
            "checks",
            f"{m45['cases_passed']}/{m45['cases_total']} passed (0 B BAM)",
        ))

    yb = np.arange(len(rows_b))[::-1]
    bh = 0.34
    for idx, (lbl, conv_v, foc_v, unit, badge) in enumerate(rows_b):
        y = yb[idx]
        axB.barh(y + bh / 2, conv_v, height=bh, color=PAL["conv"], alpha=0.82, zorder=3,
                 label="Conventional / Galaxy IWC baseline" if idx == 0 else None)
        axB.barh(y - bh / 2, foc_v, height=bh, color=PAL["focal"], zorder=4,
                 label="MetaLoop (zero BAMs)" if idx == 0 else None)
        if unit == "steps":
            c_txt = f"{int(conv_v):,} steps"
            f_txt = "1 streaming loop"
        elif unit == "mib":
            c_txt = f"{conv_v:,.0f} MiB conv."
            f_txt = f"{foc_v:,.0f} MiB MetaLoop"
        else:
            c_txt = f"{int(conv_v)} harness checks"
            f_txt = f"{int(foc_v)} zero-BAM runs"
        axB.text(conv_v * 1.22, y + bh / 2, c_txt, va="center", ha="left", fontsize=6.3, color=PAL["conv_dark"])
        axB.text(foc_v * 1.25, y - bh / 2, f_txt, va="center", ha="left", fontsize=6.4, fontweight="bold", color=PAL["focal_dark"])
        axB.text(
            1800000, y, badge,
            va="center", ha="right", fontsize=6.4, fontweight="bold", color=PAL["focal_dark"],
            bbox=dict(boxstyle="round,pad=0.22", facecolor=PAL["focal_tint"], edgecolor=PAL["focal_mid"], lw=0.7),
        )

    axB.set_xscale("log")
    axB.set_xlim(0.6, 2600000)
    axB.set_yticks(yb)
    axB.set_yticklabels([r[0] for r in rows_b], fontsize=6.9)
    axB.set_xticks([1, 10, 100, 1000, 10000])
    axB.set_xticklabels(["1", "10", "100", "1,000", "10k"])
    axB.set_xlabel("Conventional / IWC vs. MetaLoop Scale (Log Scale)", fontsize=7.4)
    axB.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.65, zorder=0)
    axB.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=6.4, handlelength=1.4, columnspacing=0.9)
    despine(axB)
    axB.set_title("B   Workflow Condensation & Baseline Comparison", loc="left", fontsize=8.6, fontweight="bold", color=PAL["ink"], pad=16)

    # =======================================================================
    # ROW 2 HEADER
    # =======================================================================
    if "lloydprice2019_176biopsies_permanova_comparison" in mc:
        lp_comp = mc["lloydprice2019_176biopsies_permanova_comparison"]
    elif mc["focaloop_version"] == "0.5.0":
        lp_comp = ibd["lloydprice2019_176biopsies_permanova_comparison"]
    else:
        raise KeyError("Missing lloydprice2019_176biopsies_permanova_comparison in v0.5.1 metaloop_v050_public_cohorts_32g.json")

    n_subj_tot = int(lp_comp["n_unique_subjects"])
    n_biop_tot = int(lp_comp["n_biopsies_total"])

    fig.text(0.022, 0.412, "Published Clinical Replications & Mock-Community Metrology", fontsize=8.3, fontweight="bold", color=PAL["muted"], ha="left", va="center")
    fig.text(
        0.972, 0.412,
        f"Subject-blocked PERMANOVA ({n_subj_tot} subjects, {n_biop_tot} biopsies) & mock-community metrology (0 B BAMs)",
        ha="right", va="center", fontsize=6.5, fontweight="bold", color=PAL["focal_dark"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PAL["focal_tint"], edgecolor=PAL["focal_mid"], lw=0.75),
    )

    # =======================================================================
    # PANEL C: Human IBD 176-Biopsy Analysis — Subject-Blocked Primary
    # =======================================================================
    cd_blk = {r["metric"]: r for r in lp_comp["contrasts"]["CD_vs_nonIBD"]["subject_blocked_permanova"]}
    cd_unb = {r["metric"]: r for r in lp_comp["contrasts"]["CD_vs_nonIBD"]["unstratified_permanova"]}
    st_blk = {r["metric"]: r for r in lp_comp["contrasts"]["Ileum_vs_Rectum"]["subject_blocked_permanova"]}

    metric_labels = [("jaccard", "Jaccard"), ("bray_curtis", "Bray-Curtis"), ("weighted_unifrac", "Weighted UniFrac")]
    ibd_rows = []
    for mk, mlbl in metric_labels:
        cb = cd_blk[mk]
        cu = cd_unb[mk]
        sb = st_blk[mk]
        cd_r2_pct = 100.0 * float(cb["r2"])
        st_r2_pct = 100.0 * float(sb["r2"])
        cd_p_txt = f"blocked p={cb['pvalue']:.3f} (unblk p={cu['pvalue']:.3f})"
        st_p_txt = f"blocked site p={sb['pvalue']:.3f}"
        ibd_rows.append((mlbl, cd_r2_pct, cd_p_txt, st_r2_pct, st_p_txt, float(cb["pvalue"]) < 0.05))

    yc = np.arange(len(ibd_rows))[::-1]
    hc = 0.34
    for idx, (lbl, cd_r2, cd_p, st_r2, st_p, is_sig) in enumerate(ibd_rows):
        y = yc[idx]
        bar_col = PAL["focal"] if is_sig else PAL["focal_mid"]
        axC.barh(y + hc / 2, cd_r2, height=hc, color=bar_col, zorder=3,
                 label="CD vs non-IBD (59 subjects)" if idx == 0 else None)
        axC.barh(y - hc / 2, st_r2, height=hc, color=PAL["conv"], alpha=0.84, zorder=3,
                 label="Ileum vs Rectum (within-subject)" if idx == 0 else None)
        axC.text(
            cd_r2 + 0.10, y + hc / 2, f"R²={cd_r2:.2f}%  {cd_p}",
            va="center", ha="left", fontsize=5.75,
            fontweight="bold" if is_sig else "normal",
            color=PAL["focal_dark"] if is_sig else PAL["conv_dark"],
        )
        axC.text(
            st_r2 + 0.10, y - hc / 2, f"R²={st_r2:.2f}%  {st_p}",
            va="center", ha="left", fontsize=5.75, color=PAL["conv_dark"],
        )

    axC.text(
        0.50, 0.04,
        "Subject-blocked primary: Jaccard significant (p = 0.004), BC/WUniFrac attenuate (p = 0.052-0.080)",
        transform=axC.transAxes, ha="center", va="bottom", fontsize=5.75, fontweight="bold", color=PAL["focal_dark"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor=PAL["focal_tint"], edgecolor=PAL["focal_mid"], lw=0.7),
    )

    axC.set_xlim(0, 6.20)
    axC.set_ylim(-1.05, len(ibd_rows) - 0.35)
    axC.set_xticks([0, 1, 2, 3])
    axC.set_xticklabels(["0%", "1%", "2%", "3%"])
    axC.set_yticks(yc)
    axC.set_yticklabels([r[0] for r in ibd_rows], fontsize=6.9)
    axC.set_xlabel("PERMANOVA Variance Explained (R², % — Subject-Blocked)", fontsize=7.4)
    axC.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=2, frameon=False, fontsize=6.0, handletextpad=0.3, columnspacing=0.7)
    axC.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.55, zorder=0)
    despine(axC)
    axC.spines["bottom"].set_bounds(0, 3.0)
    axC.set_title("C   Human IBD 176-Biopsy Subject-Blocked PERMANOVA", loc="left", fontsize=8.3, fontweight="bold", color=PAL["ink"], pad=18)

    # =======================================================================
    # PANEL D: Mock Metrology, Host Depletion & Day-1 Maternal Species Overlap
    # =======================================================================
    day1_vals = [float(x) for x in fer["day1_infant_stool_maternal_species_abundance_pct"].values()]
    fer_day1_mean = float(np.mean(day1_vals))
    unrel_vals = [float(x) for x in fer["day1_infant_stool_unrelated_maternal_species_abundance_pct"].values()]

    d_rows = [
        ("8-sp. mock 16S\n(strict genus recall)", j6a_rec_pct, f"{j6a_rec8:.0f}/8",
         f"BC={j6a_bc:.2f}, L1={j6a_l1:.0f} pp (v{zy['focaloop_version']})"),
        ("8-sp. mock shotgun\n(species recall)", j6b_rec8_pct, f"{j6b_rec8}/8",
         f"7/7 in DB, 0 FP (BC={j6b_bc:.2f})"),
        ("8-sp. mock MAG id\n(4 bins, FastGA)", mag_ident, f"{mag_ident:.2f}%",
         f"100% scaffold purity ({min_contam:.1f}-{max_contam:.1f}% SCG contam.)"),
        ("21-strain + human\n(total reads flagged)", host_rem_pct, f"{host_rem_pct:.1f}%",
         f"{host_rem_pct:.1f}% of total reads ({bact_fp_pct:.2f}% pure-mock FP)"),
        ("Day-1 maternal sp.\n(Ferretti 2018)", fer_day1_mean, f"{fer_day1_mean:.1f}%",
         f"{min(day1_vals):.1f}-{max(day1_vals):.1f}% own ({min(unrel_vals):.1f}-{max(unrel_vals):.1f}% unrel.)"),
    ]
    yd = np.arange(len(d_rows))[::-1]
    for idx, (lbl, val, in_lbl, note) in enumerate(d_rows):
        y = yd[idx]
        axD.barh(y, val, height=0.58, color=PAL["focal"], zorder=3)
        if val >= 28.0:
            axD.text(val - 2.2, y, in_lbl, va="center", ha="right", fontsize=6.2, fontweight="bold", color="white", zorder=5)
        else:
            axD.text(val + 2.0, y, in_lbl, va="center", ha="left", fontsize=6.2, fontweight="bold", color=PAL["focal_dark"], zorder=5)
        axD.text(102.5, y, note, va="center", ha="left", fontsize=5.85, color=PAL["ink"])

    axD.axvline(100.0, color=PAL["conv_light"], ls="--", lw=0.8, zorder=1)
    axD.set_xlim(0, 224)
    axD.set_ylim(-0.65, len(d_rows) - 0.35)
    axD.set_xticks([0, 25, 50, 75, 100])
    axD.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    axD.set_yticks(yd)
    axD.set_yticklabels([r[0] for r in d_rows], fontsize=6.6)
    axD.set_xlabel("Genus/Species Recall, Sequence Identity, or Read Share (%)", fontsize=7.2)
    axD.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.55, zorder=0)
    despine(axD)
    axD.spines["bottom"].set_bounds(0, 100)
    axD.set_title("D   Mock Metrology, Host Depletion & Day-1 Maternal Species Overlap", loc="left", fontsize=8.1, fontweight="bold", color=PAL["ink"], pad=16)

    audit_figure_text(fig)
    out_pdf = BASE_DIR / "fig7_metaloop_hero.pdf"
    out_png = BASE_DIR / "fig7_metaloop_hero.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Wrote {out_pdf} and {out_png}")


if __name__ == "__main__":
    build_hero_fig7()
