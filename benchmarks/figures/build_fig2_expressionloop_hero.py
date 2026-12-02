#!/usr/bin/env python3
"""Unified Hero Figure 2 — ExpressionLoop (2x2 Publication Layout).

100% data-driven from verified JSON archives under ../results/ and ../historical_pre051/:
  Panel A (Top-Left):  Human Benchmarks — Accuracy vs. Compute & True-to-Scale Temp Disk
  Panel B (Top-Right): Direct Disk & Network Transfer Collapse Across All Studies
  Panel C (Bot-Left):  P. aeruginosa CRISPRi Screen (Romano 2024, 18 targets)
  Panel D (Bot-Right): GoPhAST-R Clinical MIC Split (Bhattacharyya 2019, all 10 ESKAPE cohorts incl. 32-bp Ec_Cip)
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
    "font.size": 8.2,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 7.0,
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
        (r";", "semicolon"),
        (r"\bsiev(e|ing)\b", "sieve/sieving"),
        (r"\bgiant\b", "giant"),
        (r"\bhuge\b", "huge"),
        (r"\bBroad\b", "Broad"),
        (r"\u2192", "Unicode arrow"),
        (r"\b(SRR|ERR|DRR|PRJNA|PRJEB|GSE|GSM|HG00\d|GM\d{4})\w*\b", "raw accession ID"),
    ]
    for t in fig.findobj(mpl.text.Text):
        txt = t.get_text()
        if not txt.strip():
            continue
        for pat, desc in forbidden:
            if re.search(pat, txt):
                raise ValueError(f"Hygiene check failed ({desc}) in text: {txt!r}")


def build_hero_fig2() -> None:
    sa = json.loads((HIST_DIR / "standard_a_human_titration_results.json").read_text(encoding="utf-8"))
    sb = json.loads((HIST_DIR / "standard_b_giab_3state_results.json").read_text(encoding="utf-8"))
    p1 = json.loads((HIST_DIR / "mac_recovered" / "livny_phase1_eval.json").read_text(encoding="utf-8"))
    p2 = json.loads((HIST_DIR / "mac_recovered" / "livny_phase2_eval.json").read_text(encoding="utf-8"))
    p24_js2 = json.loads((HIST_DIR / "panexpr_v24_js2_20papers_summary.json").read_text(encoding="utf-8"))
    v050_expr = json.loads((RESULTS_DIR / "expressionloop_v050_13cohorts_79queries.json").read_text(encoding="utf-8"))

    v050_by_cid = {c["cohort_id"]: c for c in v050_expr["cohorts"]}

    fig = plt.figure(figsize=(10.6, 7.35), facecolor="white")

    pill = FancyBboxPatch(
        (0.022, 0.938), 0.145, 0.040,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        facecolor=PAL["focal"], edgecolor="none",
        transform=fig.transFigure, zorder=5,
    )
    fig.patches.append(pill)
    fig.text(0.0945, 0.958, "ExpressionLoop", fontsize=10.5, fontweight="bold", color="white", ha="center", va="center", zorder=6)

    min_salmon_cpu_ratio = min(
        float(sa["performance"]["salmon_100pct"]["cpu_hours_64t"]) / float(sa["performance"]["panexpr_v24"]["cpu_hours_64t"]),
        float(sb["performance"]["salmon_100pct"]["cpu_hours_64t"]) / float(sb["performance"]["panexpr_v24"]["cpu_hours_64t"]),
    )
    max_salmon_cpu_ratio = max(
        float(sa["performance"]["salmon_100pct"]["cpu_hours_64t"]) / float(sa["performance"]["panexpr_v24"]["cpu_hours_64t"]),
        float(sb["performance"]["salmon_100pct"]["cpu_hours_64t"]) / float(sb["performance"]["panexpr_v24"]["cpu_hours_64t"]),
    )
    min_align_cpu_ratio = min(
        float(sa["performance"]["star_100pct"]["cpu_hours_64t"]) / float(sa["performance"]["panexpr_v24"]["cpu_hours_64t"]),
        float(sb["performance"]["star_100pct"]["cpu_hours_64t"]) / float(sb["performance"]["panexpr_v24"]["cpu_hours_64t"]),
    )
    max_align_cpu_ratio = max(
        float(sa["performance"]["hisat2_100pct"]["cpu_hours_64t"]) / float(sa["performance"]["panexpr_v24"]["cpu_hours_64t"]),
        float(sb["performance"]["hisat2_100pct"]["cpu_hours_64t"]) / float(sb["performance"]["panexpr_v24"]["cpu_hours_64t"]),
    )
    min_disk_ratio = min(
        float(sa["performance"][k]["cumulative_scratch_gb"]) / float(sa["performance"]["panexpr_v24"]["cumulative_scratch_gb"])
        for k in ("salmon_100pct", "star_100pct", "hisat2_100pct")
    )

    fig.text(
        0.183, 0.958,
        f"Human truth parity at {min_salmon_cpu_ratio:.1f}-{max_salmon_cpu_ratio:.1f}x less CPU vs Salmon ({min_align_cpu_ratio:.1f}-{round(max_align_cpu_ratio):,}x vs aligners, >{round(min_disk_ratio):,}x less disk)",
        fontsize=9.1, fontweight="bold", color=PAL["ink"], ha="left", va="center",
    )
    fig.lines.append(mpl.lines.Line2D([0.022, 0.978], [0.925, 0.925], transform=fig.transFigure, color=PAL["conv_light"], lw=1.0))
    fig.lines.append(mpl.lines.Line2D([0.022, 0.978], [0.438, 0.438], transform=fig.transFigure, color=PAL["conv_light"], lw=0.8, ls="--"))

    gs_top = GridSpec(1, 2, figure=fig, left=0.070, right=0.972, top=0.862, bottom=0.498, wspace=0.33, width_ratios=[1.05, 1.05])
    gs_bot = GridSpec(1, 2, figure=fig, left=0.070, right=0.972, top=0.345, bottom=0.078, wspace=0.42, width_ratios=[0.92, 1.18])

    axA = fig.add_subplot(gs_top[0, 0])
    axB = fig.add_subplot(gs_top[0, 1])
    axC = fig.add_subplot(gs_bot[0, 0])
    axD = fig.add_subplot(gs_bot[0, 1])

    # =======================================================================
    # PANEL A: Accuracy vs. Compute & True-to-Scale Temp-Disk Bubbles
    # =======================================================================
    axA.set_xscale("log")
    axA.set_xlim(2.2, 3400)
    axA.set_ylim(0.51, 1.055)

    axA.axvspan(2.2, 20.0, color=PAL["focal_tint"], alpha=0.82, zorder=0)
    axA.axvline(20.0, color=PAL["focal_mid"], ls=":", lw=0.9, zorder=1)
    axA.text(2.55, 1.040, "Focaloop sweet spot\n(low CPU, <1 GB disk)", fontsize=6.9, fontweight="bold", color=PAL["focal_dark"], ha="left", va="top")

    scale_area = 1.15

    seqc_offsets = {
        "salmon_100pct": ("Salmon", (-12, 24)),
        "star_100pct": ("STAR", (30, -28)),
        "hisat2_100pct": ("HISAT2", (0, 28)),
    }
    seqc_x_conv = []
    seqc_conv_acc = []
    for key, (tool_lbl, (dx, dy)) in seqc_offsets.items():
        cpu = float(sa["performance"][key]["cpu_hours_64t"])
        gb = float(sa["performance"][key]["cumulative_scratch_gb"])
        acc = float(sa["truth_benchmarks"][key]["taqman_qpcr"]["sample_A_vs_sample_B"]["pearson_r"])
        seqc_x_conv.append(cpu)
        seqc_conv_acc.append(acc)
        axA.scatter(cpu, acc, s=gb * scale_area, facecolor=PAL["conv"], edgecolor=PAL["conv_dark"], alpha=0.56, lw=0.85, zorder=3)
        axA.annotate(f"{tool_lbl}\n({gb:,.0f} GB)", xy=(cpu, acc), xytext=(dx, dy), textcoords="offset points",
                     ha="center", va="center", fontsize=6.4, color=PAL["conv_dark"], zorder=5)

    el_sa_cpu = float(sa["performance"]["panexpr_v24"]["cpu_hours_64t"])
    el_sa_gb = float(sa["performance"]["panexpr_v24"]["cumulative_scratch_gb"])
    el_sa_acc = float(sa["truth_benchmarks"]["panexpr_v24"]["taqman_qpcr"]["sample_A_vs_sample_B"]["pearson_r"])
    sa_rank = 1 + sum(1 for a in seqc_conv_acc if a > el_sa_acc)
    axA.scatter(el_sa_cpu, el_sa_acc, s=max(2.2, el_sa_gb * scale_area), facecolor=PAL["focal"], edgecolor=PAL["focal_dark"], lw=0.6, zorder=6)
    axA.annotate("", xy=(el_sa_cpu * 1.16, el_sa_acc), xytext=(min(seqc_x_conv) * 0.66, el_sa_acc),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.38", color=PAL["focal_dark"], lw=1.35), zorder=4)
    axA.text(2.55, el_sa_acc - 0.036, f"SEQC RT-qPCR (r = {el_sa_acc:.3f}, rank {sa_rank}/4)\n{el_sa_cpu:.1f} CPUh, {el_sa_gb:.2f} GB disk",
             fontsize=6.6, fontweight="bold", color=PAL["focal_dark"], ha="left", va="top")

    giab_offsets = {
        "salmon_100pct": ("Salmon", (0, 23)),
        "star_100pct": ("STAR", (0, -27)),
        "hisat2_100pct": ("HISAT2", (0, -27)),
    }
    giab_x_conv = []
    giab_conv_acc = []
    for key, (tool_lbl, (dx, dy)) in giab_offsets.items():
        cpu = float(sb["performance"][key]["cpu_hours_64t"])
        gb = float(sb["performance"][key]["cumulative_scratch_gb"])
        acc = float(sb["longread_pacbio_masseq_gene_concordance"][key]["mean_log2_tpm_pearson_r"])
        giab_x_conv.append(cpu)
        giab_conv_acc.append(acc)
        axA.scatter(cpu, acc, s=gb * scale_area, facecolor=PAL["conv"], edgecolor=PAL["conv_dark"], alpha=0.56, lw=0.85, zorder=3)
        axA.annotate(f"{tool_lbl}\n({gb:,.0f} GB)", xy=(cpu, acc), xytext=(dx, dy), textcoords="offset points",
                     ha="center", va="center", fontsize=6.4, color=PAL["conv_dark"], zorder=5)

    el_sb_cpu = float(sb["performance"]["panexpr_v24"]["cpu_hours_64t"])
    el_sb_gb = float(sb["performance"]["panexpr_v24"]["cumulative_scratch_gb"])
    el_sb_acc = float(sb["longread_pacbio_masseq_gene_concordance"]["panexpr_v24"]["mean_log2_tpm_pearson_r"])
    sb_rank = 1 + sum(1 for a in giab_conv_acc if a > el_sb_acc)
    axA.scatter(el_sb_cpu, el_sb_acc, s=max(2.0, el_sb_gb * scale_area), facecolor=PAL["focal"], edgecolor=PAL["focal_dark"], lw=0.6, zorder=6)
    axA.annotate("", xy=(el_sb_cpu * 1.18, el_sb_acc), xytext=(min(giab_x_conv) * 0.66, el_sb_acc),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.38", color=PAL["focal_dark"], lw=1.35), zorder=4)
    axA.text(2.55, el_sb_acc + 0.028, f"GIAB vs. PacBio cDNA (rank {sb_rank}/4)\nr = {el_sb_acc:.3f}, {el_sb_cpu:.1f} CPUh, {el_sb_gb:.2f} GB",
             fontsize=6.5, fontweight="bold", color=PAL["focal_dark"], ha="left", va="bottom")

    axA.text(
        0.97, 0.52,
        f"Circle area = temp disk written\n(shared scale: {el_sb_gb:.2f}-{el_sa_gb:.2f} GB dots\nvs {float(sa['performance']['salmon_100pct']['cumulative_scratch_gb']):.0f}-{float(sb['performance']['star_100pct']['cumulative_scratch_gb']):,.0f} GB circles)",
        transform=axA.transAxes, ha="right", va="center", fontsize=6.1, color=PAL["muted"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor=PAL["conv_light"], lw=0.7),
    )

    axA.set_xlabel("Total Compute (CPU-hours, log scale — left is faster)", fontsize=7.8)
    axA.set_ylabel("Accuracy vs. Physical Truth (Pearson r)", fontsize=7.8)
    axA.set_xticks([5, 10, 50, 100, 500, 1000])
    axA.set_xticklabels(["5", "10", "50", "100", "500", "1,000"])
    axA.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    axA.grid(axis="both", linestyle=":", color=PAL["conv_light"], alpha=0.6, zorder=0)
    despine(axA)
    axA.set_title("A   Human Benchmarks: Accuracy vs. CPU & Temp Disk", loc="left", fontsize=9.0, fontweight="bold", color=PAL["ink"], pad=16)

    # =======================================================================
    # PANEL B: Direct Disk & Transfer Collapse Across Studies (panexpr_v24_js2 17-study matched scratch)
    # =======================================================================
    sb_star_gb = float(sb["performance"]["star_100pct"]["cumulative_scratch_gb"])
    sa_hisat_gb = float(sa["performance"]["hisat2_100pct"]["cumulative_scratch_gb"])
    pa_tel = p2["phase2a_pa14_crispri_170"]["telemetry"]
    pa_raw_gb = float(pa_tel["total_archive_bytes"]) / 1e9
    pa_wire_gb = float(pa_tel["bytes_streamed"]) / 1e9
    w2_raw_gb = sum(float(r["raw_gb"]) for r in p2["phase2b_wave2_clinical_cohorts"])
    w2_wire_gb = sum(float(r["logan_gb"]) for r in p2["phase2b_wave2_clinical_cohorts"])

    m17 = p24_js2["matched_17_medians"]
    js2_align_scratch = float(m17["align_peak_scratch_gb"])
    js2_focal_scratch = float(m17["focaloop_peak_scratch_gb"])
    js2_scratch_fold = round(js2_align_scratch / js2_focal_scratch)

    rows_b = [
        ("GIAB human\n(temp disk)", sb_star_gb, el_sb_gb, f"{round(sb_star_gb/el_sb_gb):,}x less"),
        ("SEQC human\n(temp disk)", sa_hisat_gb, el_sa_gb, f"{round(sa_hisat_gb/el_sa_gb):,}x less"),
        ("CRISPRi screen\n(Logan wire)", pa_raw_gb, pa_wire_gb, f"{pa_raw_gb/pa_wire_gb:.1f}x less"),
        ("Wave-2 ESKAPE\n(Logan wire)", w2_raw_gb, w2_wire_gb, f"{w2_raw_gb/w2_wire_gb:.1f}x less"),
        ("17 matched RNA\n(median peak disk)", js2_align_scratch, js2_focal_scratch, f"{js2_scratch_fold}x less"),
    ]
    y_pos = np.arange(len(rows_b))[::-1]
    bar_h = 0.34

    for idx, (lbl, conv_gb, foc_gb, badge) in enumerate(rows_b):
        y = y_pos[idx]
        axB.barh(y + bar_h / 2, conv_gb, height=bar_h, color=PAL["conv"], edgecolor="none", alpha=0.82, zorder=3,
                 label="Conventional full-archive workflow" if idx == 0 else None)
        axB.barh(y - bar_h / 2, foc_gb, height=bar_h, color=PAL["focal"], edgecolor="none", zorder=4,
                 label="ExpressionLoop" if idx == 0 else None)
        conv_str = f"{conv_gb:,.0f} GB" if conv_gb >= 100 else f"{conv_gb:.1f} GB"
        foc_str = f"{foc_gb:.2f} GB" if foc_gb < 1 else f"{foc_gb:.1f} GB"
        axB.text(conv_gb * 1.22, y + bar_h / 2, conv_str, va="center", ha="left", fontsize=6.7, color=PAL["conv_dark"])
        axB.text(foc_gb * 1.22, y - bar_h / 2, foc_str, va="center", ha="left", fontsize=6.9, fontweight="bold", color=PAL["focal_dark"])
        axB.text(
            135000, y, badge,
            va="center", ha="right", fontsize=7.0, fontweight="bold", color=PAL["focal_dark"],
            bbox=dict(boxstyle="round,pad=0.22", facecolor=PAL["focal_tint"], edgecolor=PAL["focal_mid"], lw=0.7),
        )

    axB.set_xscale("log")
    axB.set_xlim(0.05, 165000)
    axB.set_yticks(y_pos)
    axB.set_yticklabels([r[0] for r in rows_b], fontsize=7.2)
    axB.set_xticks([0.1, 1, 10, 100, 1000])
    axB.set_xticklabels(["0.1 GB", "1 GB", "10 GB", "100 GB", "1 TB"])
    axB.set_xlabel("Storage or Network Footprint (GB, log scale)", fontsize=7.8)
    axB.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.65, zorder=0)
    axB.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=6.8, handlelength=1.4, columnspacing=1.2)
    despine(axB)
    axB.set_title("B   Temporary Disk & Transfer Collapse Across Studies", loc="left", fontsize=9.0, fontweight="bold", color=PAL["ink"], pad=16)

    # =======================================================================
    # ROW 2 HEADER: Exact Ingestion & Query Reuse Counts
    # =======================================================================
    n_ing = int(v050_expr["n_cohorts"])
    n_qry = int(v050_expr["n_queries"])

    fig.text(0.022, 0.412, "Published Multi-Arm Validation & Reusable Galaxy Queries", fontsize=8.3, fontweight="bold", color=PAL["muted"], ha="left", va="center")
    fig.text(
        0.972, 0.412,
        f"Bacterial cohort reuse: {n_ing} ExpressionLoop ingestions powered {n_qry} zero-byte Focaloop Queries",
        ha="right", va="center", fontsize=7.0, fontweight="bold", color=PAL["focal_dark"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PAL["focal_tint"], edgecolor=PAL["focal_mid"], lw=0.75),
    )

    # =======================================================================
    # PANEL C: P. aeruginosa CRISPRi Screen (Romano 2024, 18 Targets — Strict Live Values)
    # =======================================================================
    pa_obj = p2["phase2a_pa14_crispri_170"]
    guides = pa_obj["guide_contrasts_ara0p5"]
    pa_live = v050_by_cid["Pa_PA14_CRISPRi_170"]
    pa_min = float(pa_live["wall_seconds"]) / 60.0
    n_pa_samps = int(pa_obj["n_samples_quantified"])

    live_by_contrast: dict[str, dict] = {q["contrast"]: q for q in pa_live["queries"]}
    prim_otg = pa_live["primary_on_target_gene"]
    live_by_contrast[pa_live["primary_contrast"]] = {
        "target_log2FC": prim_otg["log2fc"],
        "target_padj": prim_otg["padj"],
        "target_rank_by_padj": prim_otg["rank_by_padj"],
        "target_sig_kd_fdr05": prim_otg["sig_kd_fdr05"],
    }

    act_x, act_y, inact_x, inact_y = [], [], [], []
    all_pub_x, all_live_y = [], []
    live_guide_meta: dict[str, tuple[float, float, int]] = {}
    n_act_sig = 0
    n_act_tot = 0
    n_inact_fp = 0
    n_inact_tot = 0
    n_rank1 = 0

    for g in guides:
        st = str(g["strain"])
        px = float(g["published_target_log2FC"])
        cstr = f"condition:{st}_ara0p5:CRISPRi-C26_ara0p5"
        lq = live_by_contrast[cstr]
        fy = float(lq["target_log2FC"])
        rk = int(lq["target_rank_by_padj"])
        is_sig = bool(lq["target_sig_kd_fdr05"])
        all_pub_x.append(px)
        all_live_y.append(fy)
        live_guide_meta[st] = (px, fy, rk)
        if g["paper_role"] in ("active_ref", "active_nonref"):
            act_x.append(px)
            act_y.append(fy)
            n_act_tot += 1
            if is_sig:
                n_act_sig += 1
            if rk == 1:
                n_rank1 += 1
        else:
            inact_x.append(px)
            inact_y.append(fy)
            n_inact_tot += 1
            if is_sig:
                n_inact_fp += 1

    r_all = float(np.corrcoef(all_pub_x, all_live_y)[0, 1])
    act_rec = f"{n_act_sig}/{n_act_tot}"
    inact_fp = f"{n_inact_fp}/{n_inact_tot}"

    axC.plot([-5.3, 1.3], [-5.3, 1.3], ls="--", color=PAL["conv"], lw=0.95, zorder=1)
    axC.axhline(0, color=PAL["conv_light"], lw=0.7, zorder=1)
    axC.axvline(0, color=PAL["conv_light"], lw=0.7, zorder=1)

    axC.scatter(act_x, act_y, s=48, color=PAL["focal"], edgecolor="white", lw=0.65,
                label=f"Active guides ({act_rec} FDR < 0.05)", zorder=4)
    axC.scatter(inact_x, inact_y, s=46, facecolor="white", edgecolor=PAL["conv_dark"], lw=1.2,
                marker="^", label=f"Inactive guides ({inact_fp} FP)", zorder=4)

    top_label_offsets = {
        "CRISPRi-lpxC": ("lpxC", (8, -7)),
        "CRISPRi-murA": ("murA", (-44, 7)),
        "CRISPRi-mreB": ("mreB", (-46, 3)),
        "CRISPRi-leuS": ("leuS", (8, -9)),
        "CRISPRi-gyrB": ("gyrB", (9, -10)),
        "CRISPRi-lptD-2": ("lptD", (7, 4)),
    }
    for st, (sym, (dx, dy)) in top_label_offsets.items():
        px, fy, rk = live_guide_meta[st]
        lbl_txt = f"{sym} (#1)" if rk == 1 else sym
        axC.annotate(lbl_txt, xy=(px, fy),
                     xytext=(dx, dy), textcoords="offset points",
                     fontsize=6.8, fontweight="bold" if rk == 1 else "normal",
                     color=PAL["focal_dark"], zorder=5)

    r_deg = float(pa_obj["median_sig_lfc_pearson_active13"])
    axC.text(
        0.04, 0.96,
        f"18 guide arms (13 active, 5 control)\nOn-target r = {r_all:.3f}, DEG r = {r_deg:.3f}\n{n_rank1} targets ranked #1 by padj\n{inact_fp} control target false positives",
        transform=axC.transAxes, va="top", ha="left", fontsize=6.7, color=PAL["ink"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PAL["focal_tint"], edgecolor=PAL["focal_mid"], lw=0.7),
    )
    axC.set_xlim(-5.3, 1.3)
    axC.set_ylim(-5.0, 1.3)
    axC.set_xlabel("Published On-Target log2 Fold Change (Romano 2024)", fontsize=7.8)
    axC.set_ylabel("ExpressionLoop On-Target log2FC", fontsize=7.8)
    axC.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=6.6, handletextpad=0.3, columnspacing=0.9)
    axC.grid(linestyle=":", color=PAL["conv_light"], alpha=0.55, zorder=0)
    despine(axC)
    axC.set_title(rf"C   $\mathit{{P.\ aeruginosa}}$ CRISPRi ({n_pa_samps} Samples, {pa_min:.1f} min)", loc="left", fontsize=8.7, fontweight="bold", color=PAL["ink"], pad=16)

    # =======================================================================
    # PANEL D: GoPhAST-R Clinical MIC Split (ALL 10 Cohorts — Strict Live DEG Counts)
    # =======================================================================
    short_sp = {
        "Escherichia coli": "E. coli",
        "Klebsiella pneumoniae": "K. pneumoniae",
        "Acinetobacter baumannii": "A. baumannii",
        "Pseudomonas aeruginosa": "P. aeruginosa",
        "Staphylococcus aureus": "S. aureus",
    }
    drug_short = {"Mero": "Meropenem", "Cip": "Ciprofloxacin", "Gent": "Gentamicin", "Levo": "Levofloxacin"}
    amr_notes = {
        "Kp_Gent": "aac(6')-Ib", "Ab_Gent": "blaOXA-23", "Pa_Cip": "chromosomal",
        "Ec_Mero": "blaNDM-1, blaCMY-2", "Kp_Cip": "aac(6')-Ib", "Sa_Levo": "SOS + mecA",
        "Kp_Mero": "blaKPC-2", "Ab_Cip": "chromosomal", "Ab_Mero": "blaTEM-1",
    }

    def _strict_live_cohort_degs(cid: str) -> tuple[int, int]:
        cobj = v050_by_cid[cid]
        prim_s = int(cobj["primary_degs_fdr05"])
        s_peaks = [
            int(q["n_degs_fdr05"]) for q in cobj["queries"]
            if q["contrast"].startswith("condition:S_plus_")
        ]
        r_peaks = [
            int(q["n_degs_fdr05"]) for q in cobj["queries"]
            if q["contrast"].startswith("condition:R_plus_")
        ]
        return max([prim_s, *s_peaks]), max(r_peaks)

    cohorts = []
    for row in p1["phase1b"]:
        cid = row["cohort_id"]
        sv, rv = _strict_live_cohort_degs(cid)
        cohorts.append((f"{short_sp[row['species']]} ({drug_short[row['drug']]})", sv, rv, amr_notes[cid], True))
    for row in p2["phase2b_wave2_clinical_cohorts"]:
        cid = row["cohort_id"]
        sv, rv = _strict_live_cohort_degs(cid)
        cohorts.append((f"{short_sp[row['species']]} ({drug_short[row['drug']]})", sv, rv, amr_notes[cid], True))
    cohorts.sort(key=lambda r: r[1])

    ec_cip = p2["phase2b_ec_cip_32bp_head_to_head"]["logan"]
    ec_sv, ec_rv = _strict_live_cohort_degs("Ec_Cip_32bp_Logan")
    cohorts.insert(0, ("E. coli (Cip, 32-bp SE)", ec_sv, ec_rv,
                       f"32-bp k=31 limit ({100*float(ec_cip['rrna_read_fraction']):.0f}% rRNA)", False))

    yd = np.arange(len(cohorts))
    s_vals = [c[1] for c in cohorts]
    r_vals = [c[2] for c in cohorts]
    max_r_deg = max(r_vals)
    r_leg = "MIC-resistant ctrl (0/10 DEGs)" if max_r_deg == 0 else f"MIC-resistant ctrl (<= {max_r_deg} DEG)"

    axD.barh(yd, s_vals, height=0.62, color=PAL["focal"], edgecolor="none", zorder=3, label="MIC-susceptible (S+ vs S-)")
    axD.scatter(r_vals, yd, s=26, color=PAL["conv_dark"], edgecolor="white", lw=0.6, marker="o", zorder=5, label=r_leg)

    for i, (_, sv, _, amr, ok) in enumerate(cohorts):
        if ok:
            axD.text(sv + 45, i, f"{sv:,}  [{amr}]", va="center", ha="left", fontsize=6.4, color=PAL["ink"])
        else:
            axD.text(65, i, f"{sv} DEGs [{amr}]", va="center", ha="left", fontsize=6.1, style="italic", color=PAL["muted"])

    axD.set_xlim(-75, max(3550, int(max(s_vals) * 1.48)))
    axD.set_ylim(-0.65, len(cohorts) - 0.35)
    axD.set_yticks(yd)
    axD.set_yticklabels([c[0] for c in cohorts], fontsize=6.6)
    axD.set_xlabel("Significant Drug-Response Genes (FDR < 0.05) + Expressed AMR", fontsize=7.8)
    axD.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.55, zorder=0)
    axD.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=6.6, handletextpad=0.35, columnspacing=0.9)
    despine(axD)
    axD.set_title("D   GoPhAST-R Clinical MIC Split (9/10 Cohorts >=38 bp)", loc="left", fontsize=8.7, fontweight="bold", color=PAL["ink"], pad=16)

    audit_figure_text(fig)
    out_pdf = BASE_DIR / "fig2_expressionloop_hero.pdf"
    out_png = BASE_DIR / "fig2_expressionloop_hero.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Wrote {out_pdf} and {out_png}")


if __name__ == "__main__":
    build_hero_fig2()
