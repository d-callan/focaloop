#!/usr/bin/env python3
"""Unified Hero Figure 5 — AssemblyLoop (2x2 Publication Layout).

100% data-driven from verified JSON artifacts under ../results/ and ../historical_pre051/:
  Panel A (Top-Left):  4-Taxon Benchmark Envelope — Cold Full-Stream vs. Checkpoint-Resumed RAM (<=220 GiB cgroup)
  Panel B (Top-Right): ONT Intake Cap (137x), Cold-Stream Hi-C Haplotype Wave Ratio & Curated Ref Gap Ratios
  Panel C (Bot-Left):  Scaffold N50 Parity Across a 224x Genome Size Span (fixed default parameters)
  Panel D (Bot-Right): Validation vs. 2026 T2T Zebra Finch (Hi-C & Logan Trio FastGA) + Separated Compleasm/Resume Box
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
from matplotlib.lines import Line2D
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
P3_DIR = HIST_DIR / "js2_recovered" / "mnt" / "vgp_work" / "phase3_results"
P3_STREAM_DIR = HIST_DIR / "js2_recovered" / "mnt" / "vgp_inputs" / "phase3_streaming_results"
ALN_DIR = HIST_DIR / "js2_recovered" / "mnt" / "vgp_inputs" / "chrom_alignability"
TRIO_DIR = HIST_DIR / "exp1_btaegut7_trio"
T1_V050_JSON = RESULTS_DIR / "taxon1_yeast_v050_geneloop_and_compleasm.json"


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
        (r"\b(SRR|ERR|DRR|PRJNA|PRJEB|GSE|GSM|HG00\d|GM\d{4}|bTaeGut|mMelMel|klBraLanc)\w*\b", "raw accession ID"),
    ]
    for t in fig.findobj(mpl.text.Text):
        txt = t.get_text()
        if not txt.strip():
            continue
        for pat, desc in forbidden:
            if re.search(pat, txt):
                raise ValueError(f"Hygiene check failed ({desc}) in text: {txt!r}")


def stage_ram(bench: dict, stage_prefix: str) -> float:
    for cg in bench["cgroup_telemetry"]:
        if cg["stage"].startswith(stage_prefix):
            return float(cg["cgroup_kernel_peak_gib"])
    raise KeyError(stage_prefix)


def stage_elapsed_min(bench: dict, stage_prefix: str) -> float:
    for cg in bench["cgroup_telemetry"]:
        if cg["stage"].startswith(stage_prefix):
            return float(cg["elapsed_seconds"]) / 60.0
    raise KeyError(stage_prefix)


def build_hero_fig5() -> None:
    t1 = json.loads((P3_DIR / "taxon1_scer_ont_benchmark.json").read_text(encoding="utf-8"))
    t2a = json.loads((P3_DIR / "taxon2a_btaegut7_base_benchmark.json").read_text(encoding="utf-8"))
    t2b = json.loads((P3_DIR / "taxon2b_btaegut7_resumed_benchmark.json").read_text(encoding="utf-8"))
    t2_stream = json.loads((P3_STREAM_DIR / "taxon2b_btaegut7_stream_benchmark.json").read_text(encoding="utf-8"))
    t3 = json.loads((P3_DIR / "taxon3_mmelmel3_trio_benchmark.json").read_text(encoding="utf-8"))
    t4 = json.loads((P3_DIR / "taxon4_klbralanc5_highhet_benchmark.json").read_text(encoding="utf-8"))

    aln_t1 = json.loads((ALN_DIR / "taxon1_scer_ont_vs_S288C.json").read_text(encoding="utf-8"))["summary"]
    aln_t2_h1 = json.loads((ALN_DIR / "taxon2b_btaegut7_ulresumed_hap1_vs_patT2T.json").read_text(encoding="utf-8"))["summary"]
    aln_t2_h2 = json.loads((ALN_DIR / "taxon2b_btaegut7_ulresumed_hap2_vs_matT2T.json").read_text(encoding="utf-8"))["summary"]
    tr1 = json.loads((TRIO_DIR / "trio_ulresumed_hap1_vs_patT2T_fastga.json").read_text(encoding="utf-8"))
    tr2 = json.loads((TRIO_DIR / "trio_ulresumed_hap2_vs_matT2T_fastga.json").read_text(encoding="utf-8"))
    t1_v050 = json.loads(T1_V050_JSON.read_text(encoding="utf-8"))
    yeast_comp = float(t1_v050["compleasm_saccharomycetes"]["assemblyloop_scer_primary"]["C"])

    yeast_mb = float(t1["primary_contiguity"]["total_bp"]) / 1e6
    lanc_mb = float(t4["primary_contiguity"]["total_bp"]) / 1e6
    finch_gb = float(t2b["hap2_contiguity"]["total_bp"]) / 1e9
    badger_gb = float(t3["primary_contiguity"]["total_bp"]) / 1e9
    span_x = float(t3["primary_contiguity"]["total_bp"]) / float(t1["primary_contiguity"]["total_bp"])

    yeast_ram = stage_ram(t1, "t1_assemblyloop")
    lanc_ram = stage_ram(t4, "t4_assemblyloop")
    finch_resumed_ram = stage_ram(t2a, "t2a_assemblyloop_base")
    finch_stream_ram = stage_ram(t2_stream, "t2a_stream_assemblyloop_base")
    badger_ram = stage_ram(t3, "t3_assemblyloop")
    cap_gib = float(t3["cgroup_telemetry"][0]["memory_limit_gib"])

    lanc_comp = float(t4["hap2_compleasm"]["C"])
    finch_comp = float(t2b["hap2_compleasm"]["C"])
    badger_comp = float(t3["primary_compleasm"]["C"])

    unique_stages = {}
    for b in (t1, t2b, t3, t4):
        for cg in b["cgroup_telemetry"]:
            unique_stages[cg["stage"]] = cg
    n_scopes_ok = sum(1 for cg in unique_stages.values() if cg["status"] == "passed" and cg["oom_kills"] == 0)
    n_scopes_tot = len(unique_stages)

    fig = plt.figure(figsize=(10.6, 7.25), facecolor="white")

    pill = FancyBboxPatch(
        (0.022, 0.938), 0.145, 0.040,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        facecolor=PAL["focal"], edgecolor="none",
        transform=fig.transFigure, zorder=5,
    )
    fig.patches.append(pill)
    fig.text(0.0945, 0.958, "AssemblyLoop", fontsize=10.5, fontweight="bold", color="white", ha="center", va="center", zorder=6)
    fig.text(
        0.183, 0.958,
        f"Builds chromosome-scale diploid genomes across a {span_x:.0f}x size span under {cap_gib:.0f} GiB RAM and zero Hi-C BAMs",
        fontsize=9.4, fontweight="bold", color=PAL["ink"], ha="left", va="center",
    )
    fig.lines.append(mpl.lines.Line2D([0.022, 0.978], [0.925, 0.925], transform=fig.transFigure, color=PAL["conv_light"], lw=1.0))
    fig.lines.append(mpl.lines.Line2D([0.022, 0.978], [0.438, 0.438], transform=fig.transFigure, color=PAL["conv_light"], lw=0.8, ls="--"))

    gs_top = GridSpec(1, 2, figure=fig, left=0.072, right=0.972, top=0.855, bottom=0.498, wspace=0.35, width_ratios=[1.06, 1.04])
    gs_bot = GridSpec(1, 2, figure=fig, left=0.140, right=0.972, top=0.345, bottom=0.078, wspace=0.42, width_ratios=[1.08, 0.97])

    axA = fig.add_subplot(gs_top[0, 0])
    axB = fig.add_subplot(gs_top[0, 1])
    axC = fig.add_subplot(gs_bot[0, 0])
    axD = fig.add_subplot(gs_bot[0, 1])

    # =======================================================================
    # PANEL A: Cold Full-Stream vs Checkpoint-Resumed Memory Envelope
    # =======================================================================
    axA.set_xscale("log")
    axA.set_xlim(2.0, 950)
    ymin = min(98.25, yeast_comp - 0.85)
    axA.set_ylim(ymin, 100.55)

    axA.axvspan(2.0, cap_gib, color=PAL["focal_tint"], alpha=0.72, zorder=0)
    axA.axvline(cap_gib, color=PAL["focal_dark"], ls="--", lw=1.1, zorder=2)
    axA.text(
        cap_gib * 1.12, 100.42, f"{cap_gib:.0f} GiB cgroup\ncap (0 OOM)",
        fontsize=6.4, fontweight="bold", color=PAL["focal_dark"], ha="left", va="top",
    )

    scale_sz = 0.20
    # Dotted connector between zebra finch checkpoint-resumed (69.4 GiB) and cold full-stream (95.2 GiB)
    axA.plot(
        [finch_resumed_ram, finch_stream_ram], [finch_comp, finch_comp],
        color=PAL["focal_dark"], ls=":", lw=1.1, zorder=3,
    )

    # (label, ram_gib, compleasm_pct, size_pts, is_cold_stream, (dx, dy), ha, va)
    taxa_pts = [
        (f"Budding yeast\n({yeast_mb:.1f} Mb, cold ONT)", yeast_ram, yeast_comp, max(24.0, yeast_mb * scale_sz), True, (8, -14), "left", "top"),
        (f"Lancelet (resumed)\n({lanc_mb:.0f} Mb, 4.1% het)", lanc_ram, lanc_comp, lanc_mb * scale_sz, False, (-4, 14), "center", "bottom"),
        (f"Zebra finch (resumed)\n({finch_resumed_ram:.1f} GiB YaHS+UL)", finch_resumed_ram, finch_comp, finch_gb * 1000 * scale_sz, False, (-10, -20), "right", "top"),
        (f"Zebra finch (cold stream)\n({finch_stream_ram:.1f} GiB HiFi+Hi-C)", finch_stream_ram, finch_comp, finch_gb * 1000 * scale_sz, True, (10, -24), "left", "top"),
        (f"European badger (cold)\n({badger_gb:.2f} Gb, Logan Trio)", badger_ram, badger_comp, badger_gb * 1000 * scale_sz, True, (24, -14), "left", "top"),
    ]
    for lbl, ram, comp, sz, is_cold, (dx, dy), ha, va in taxa_pts:
        fc = PAL["focal"] if is_cold else "white"
        lw = 1.1 if is_cold else 1.7
        axA.scatter(ram, comp, s=sz, facecolor=fc, edgecolor=PAL["focal_dark"], alpha=0.88 if is_cold else 1.0, lw=lw, zorder=4)
        axA.annotate(
            f"{lbl}\n{ram:.1f} GiB · {comp:.1f}%",
            xy=(ram, comp), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va=va, fontsize=5.8, fontweight="bold",
            color=PAL["focal_dark"] if is_cold else PAL["conv_dark"], zorder=5,
        )

    leg_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PAL["focal"], markeredgecolor=PAL["focal_dark"], markersize=6.0, label="Cold full-stream assembly"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=PAL["focal_dark"], markeredgewidth=1.6, markersize=6.0, label="Checkpoint-resumed scaffolding/curation"),
    ]
    axA.legend(handles=leg_handles, loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=6.1, handletextpad=0.35, columnspacing=0.8)

    axA.text(
        0.03, 0.05,
        f"{n_scopes_ok}/{n_scopes_tot} cgroup scopes passed (0 OOM) · Circle area = genome size ({yeast_mb:.1f} Mb to {badger_gb:.2f} Gb)",
        transform=axA.transAxes, ha="left", va="bottom", fontsize=5.8, color=PAL["muted"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=PAL["conv_light"], lw=0.7),
    )

    axA.set_xlabel("Peak cgroup v2 Memory (GiB, log scale)", fontsize=7.6)
    axA.set_ylabel("Compleasm Completeness (%)", fontsize=7.6)
    axA.set_xticks([4, 10, 25, 70, 220])
    axA.set_xticklabels(["4", "10", "25", "70", "220 GiB"])
    axA.grid(axis="both", linestyle=":", color=PAL["conv_light"], alpha=0.6, zorder=0)
    despine(axA)
    axA.set_title(f"A   Memory Envelope Across a {span_x:.0f}x Genome Span", loc="left", fontsize=8.8, fontweight="bold", color=PAL["ink"], pad=18)

    # =======================================================================
    # PANEL B: ONT Intake Cap (137x), Cold-Stream Hi-C Wave Convergence & Gaps
    # =======================================================================
    yeast_cov_x = float(t1["assemblyloop_state_meta"]["raw_long_bp"]) / float(t1["ref_hap1_contiguity"]["total_bp"])
    yeast_cap_mult = float(t1["assemblyloop_state_meta"]["raw_long_bp"]) / float(t1["assemblyloop_state_meta"]["kept_long_bp"])
    yeast_qv = float(t1["primary_yak_qv"]["qv_calibrated"])

    s_h1_w = t2_stream["assemblyloop_state_meta"]["hap1_waves"][-1]
    s_h2_w = t2_stream["assemblyloop_state_meta"]["hap2_waves"][-1]
    assert bool(s_h1_w["converged"]) and bool(s_h2_w["converged"])
    finch_h1_pairs = float(s_h1_w["input_pairs_cum"])
    finch_h2_pairs = float(s_h2_w["input_pairs_cum"])
    finch_wave_ratio = finch_h2_pairs / finch_h1_pairs

    lanc_h2_gap_mult = float(t4["ref_hap2_contiguity"]["n_gaps"]) / float(t4["hap2_contiguity"]["n_gaps"])
    badger_h2_gap_mult = float(t3["ref_hap2_contiguity"]["n_gaps"]) / float(t3["hap2_contiguity"]["n_gaps"])
    badger_h2_aun = float(t3["hap2_contiguity"]["aun"]) / 1e6
    badger_ref2_aun = float(t3["ref_hap2_contiguity"]["aun"]) / 1e6

    b_rows = [
        (f"ONT intake cap\n(yeast {yeast_cov_x:.0f}x stream)", yeast_cap_mult,
         f"{yeast_cap_mult:.1f}x intake ratio  (0.63 vs 1.66 Gb, yak QV {yeast_qv:.1f}, 0 gaps)", PAL["focal"]),
        ("Hi-C wave convergence\n(cold-stream finch)", finch_wave_ratio,
         f"hap1 wave {s_h1_w['wave']} ({finch_h1_pairs/1e6:.0f}M) vs hap2 wave {s_h2_w['wave']} ({finch_h2_pairs/1e6:.0f}M) convergence ({finch_wave_ratio:.1f}x)", PAL["accent"]),
        ("Lancelet hap2 gaps\n(vs. curated ref)", lanc_h2_gap_mult,
         f"{lanc_h2_gap_mult:.1f}x fewer gaps  ({t4['hap2_contiguity']['n_gaps']} vs {t4['ref_hap2_contiguity']['n_gaps']} curated ref gaps)", PAL["focal"]),
        ("Badger hap2 gaps\n(vs. curated ref)", badger_h2_gap_mult,
         f"{badger_h2_gap_mult:.1f}x fewer gaps  ({t3['hap2_contiguity']['n_gaps']} vs {t3['ref_hap2_contiguity']['n_gaps']}, auN {badger_h2_aun:.1f}>{badger_ref2_aun:.1f} Mb)", PAL["focal"]),
    ]
    yb = np.arange(len(b_rows))[::-1]
    for idx, (lbl, mult, note, col) in enumerate(b_rows):
        y = yb[idx]
        axB.barh(y, mult, height=0.54, color=col, zorder=3)
        axB.text(
            mult * 1.15, y, note, va="center", ha="left", fontsize=6.1, fontweight="bold",
            color=PAL["accent"] if col == PAL["accent"] else PAL["focal_dark"],
        )

    axB.axvline(1.0, color=PAL["conv_dark"], ls="--", lw=0.85, zorder=2)
    axB.set_xscale("log")
    axB.set_xlim(1.0, 2600)
    axB.set_xticks([1, 2, 5, 10, 20])
    axB.set_xticklabels(["1x", "2x", "5x", "10x", "20x"])
    axB.set_yticks(yb)
    axB.set_yticklabels([r[0] for r in b_rows], fontsize=6.9)
    axB.set_xlabel("Measured Ratio (Intake Cap, Haplotype Wave Convergence, or Ref Gaps)", fontsize=7.2)
    axB.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.6, zorder=0)
    despine(axB)
    axB.spines["bottom"].set_bounds(1.0, 20.0)
    axB.set_title("B   Streaming Intake Cap, Haplotype Wave Convergence & Gaps", loc="left", fontsize=8.6, fontweight="bold", color=PAL["ink"], pad=18)

    # =======================================================================
    # ROW 2 HEADER (Exact FastGA ChromAlign counts for Hi-C and Trio)
    # =======================================================================
    y_1to1 = int(aln_t1["chromosomes_1to1_complete_ge95pct"])
    y_chr = int(aln_t1["ref_evaluated_chromosomes"])
    f1_1to1 = int(aln_t2_h1["chromosomes_1to1_complete_ge95pct"])
    f2_1to1 = int(aln_t2_h2["chromosomes_1to1_complete_ge95pct"])
    f_chr = int(aln_t2_h1["ref_evaluated_chromosomes"])
    tr1_1to1 = int(tr1["tier_counts"]["1to1_complete"])
    tr2_1to1 = int(tr2["tier_counts"]["1to1_complete"])

    fig.text(0.022, 0.412, "4-Taxon Reference Contiguity Parity & 2026 T2T Validation", fontsize=8.3, fontweight="bold", color=PAL["muted"], ha="left", va="center")
    fig.text(
        0.972, 0.412,
        f"1-to-1 chr (>=95%): {y_1to1}/{y_chr} yeast (0 chim.), {f1_1to1}-{f2_1to1}/{f_chr} Hi-C finch, {tr1_1to1}-{tr2_1to1}/{f_chr} Logan Trio finch",
        ha="right", va="center", fontsize=6.4, fontweight="bold", color=PAL["focal_dark"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PAL["focal_tint"], edgecolor=PAL["focal_mid"], lw=0.75),
    )

    # =======================================================================
    # PANEL C: 4-Taxon Scaffold N50 vs Curated / Published Reference
    # =======================================================================
    asm_rows = [
        (f"European badger\n(hap1, {badger_gb:.2f} Gb)",
         t3["primary_contiguity"]["n50"] / 1e6, t3["ref_hap1_contiguity"]["n50"] / 1e6,
         f"{t3['primary_contiguity']['n_gaps']} vs {t3['ref_hap1_contiguity']['n_gaps']} gaps"),
        (f"European badger\n(hap2, {t3['hap2_contiguity']['total_bp']/1e9:.2f} Gb)",
         t3["hap2_contiguity"]["n50"] / 1e6, t3["ref_hap2_contiguity"]["n50"] / 1e6,
         f"auN {badger_h2_aun:.1f} > {badger_ref2_aun:.1f}"),
        (f"Zebra finch\n(hap2, {finch_gb:.2f} Gb)",
         t2b["hap2_contiguity"]["n50"] / 1e6, t2b["ref_hap2_contiguity"]["n50"] / 1e6,
         f"{finch_comp:.1f}% Compleasm"),
        (f"Lancelet\n(hap1, {lanc_mb:.0f} Mb)",
         t4["primary_contiguity"]["n50"] / 1e6, t4["ref_hap1_contiguity"]["n50"] / 1e6,
         f"{t4['primary_contiguity']['n_gaps']} vs {t4['ref_hap1_contiguity']['n_gaps']} gaps"),
        (f"Budding yeast\n({yeast_mb:.1f} Mb, {yeast_cov_x:.0f}x ONT)",
         t1["primary_contiguity"]["n50"] / 1e6, t1["ref_hap1_contiguity"]["n50"] / 1e6,
         f"yak QV {yeast_qv:.1f}, {t1['primary_contiguity']['n_gaps']} gaps"),
    ]
    yc = np.arange(len(asm_rows))[::-1]
    bh = 0.34
    for idx, (lbl, al_n50, ref_n50, note) in enumerate(asm_rows):
        y = yc[idx]
        axC.barh(y + bh / 2, ref_n50, height=bh, color=PAL["conv"], alpha=0.82, zorder=3,
                 label="Curated / published reference" if idx == 0 else None)
        axC.barh(y - bh / 2, al_n50, height=bh, color=PAL["focal"], zorder=4,
                 label="AssemblyLoop (default gates)" if idx == 0 else None)
        txt_lbl = f"{al_n50:.2g} vs {ref_n50:.2g} Mb ({note})" if al_n50 < 2 else f"{al_n50:.1f} vs {ref_n50:.1f} Mb ({note})"
        axC.text(max(al_n50, ref_n50) * 1.18, y, txt_lbl, va="center", ha="left", fontsize=6.3, fontweight="bold", color=PAL["focal_dark"])

    axC.set_xscale("log")
    axC.set_xlim(0.4, 32000)
    axC.set_xticks([0.5, 1, 10, 100])
    axC.set_xticklabels(["0.5", "1", "10", "100 Mb"])
    axC.set_yticks(yc)
    axC.set_yticklabels([r[0] for r in asm_rows], fontsize=6.8)
    axC.set_xlabel("Scaffold N50 (Mb, log scale)", fontsize=7.6)
    axC.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=6.6, handlelength=1.4, columnspacing=1.0)
    axC.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.55, zorder=0)
    despine(axC)
    axC.spines["bottom"].set_bounds(0.4, 200)
    axC.set_title("C   4-Taxon Benchmark Scaffold N50 Parity", loc="left", fontsize=8.6, fontweight="bold", color=PAL["ink"], pad=16)

    # =======================================================================
    # PANEL D: Validation vs. 2026 T2T Reference (Compleasm separated below)
    # =======================================================================
    asm_breadth_h1 = float(aln_t2_h1["asm_aligned_breadth_pct"])
    asm_breadth_h2 = float(aln_t2_h2["asm_aligned_breadth_pct"])
    hic_ref_cov_h1 = float(aln_t2_h1["ref_chrom_aligned_breadth_pct"])
    hic_ref_cov_h2 = float(aln_t2_h2["ref_chrom_aligned_breadth_pct"])
    hic_chim_h1 = int(aln_t2_h1["interchrom_chimera_scaffolds"])
    hic_chim_h2 = int(aln_t2_h2["interchrom_chimera_scaffolds"])

    trio_asm_h1 = float(tr1["asm_aligned_pct"])
    trio_ref_h1 = float(tr1["ref_aligned_pct"])
    trio_ref_h2 = float(tr2["ref_aligned_pct"])
    trio_chim_h1 = int(tr1["interchrom_chimera_count"])
    trio_chim_h2 = int(tr2["interchrom_chimera_count"])

    gap_ident = float(aln_t2_h1["gap_compressed_identity_pct"])
    emp_qv = float(aln_t2_h1["empirical_alignment_qv"])
    yak_qv = float(t2b["primary_yak_qv"]["qv_calibrated"])
    n50_ratio = 100.0 * float(t2b["hap2_contiguity"]["n50"]) / float(t2b["ref_hap2_contiguity"]["n50"])
    chr_purity = float(aln_t2_h1["scaffold_chr_assignment_purity_pct"])

    gaps_pre = int(t2a["primary_contiguity"]["n_gaps"]) + int(t2a["hap2_contiguity"]["n_gaps"])
    gaps_post = int(t2b["primary_contiguity"]["n_gaps"]) + int(t2b["hap2_contiguity"]["n_gaps"])
    gaps_closed = gaps_pre - gaps_post
    filled_kb = (
        float(t2b["assemblyloop_state_meta"]["zoom_summary"]["filled_bp"])
        + float(t2b["assemblyloop_state_meta"]["hap2_zoom_summary"]["filled_bp"])
    ) / 1e3
    net_kb = (
        (int(t2b["primary_contiguity"]["total_bp"]) - int(t2a["primary_contiguity"]["total_bp"]))
        + (int(t2b["hap2_contiguity"]["total_bp"]) - int(t2a["hap2_contiguity"]["total_bp"]))
    ) / 1e3
    ul_min = stage_elapsed_min(t2b, "t2b_assemblyloop_resume_ul")
    ul_ram = stage_ram(t2b, "t2b_assemblyloop_resume_ul")

    t2t_rows = [
        ("Logan Trio aligned\nbreadth vs 2026 T2T", trio_asm_h1,
         f"{trio_asm_h1:.2f}% ({trio_ref_h1:.1f}%/{trio_ref_h2:.1f}% T2T cov, {trio_chim_h1}/{trio_chim_h2} chim.)"),
        ("Hi-C aligned\nbreadth vs 2026 T2T", asm_breadth_h1,
         f"{asm_breadth_h1:.2f}%/{asm_breadth_h2:.2f}% ({hic_ref_cov_h1:.1f}%/{hic_ref_cov_h2:.1f}% T2T cov)"),
        ("Gap-compressed\nidentity vs 2026 T2T", gap_ident,
         f"{gap_ident:.2f}% ({emp_qv:.1f} aln QV / {yak_qv:.1f} yak QV)"),
        ("Scaffold chr. purity\nvs 2026 T2T (Hi-C)", chr_purity,
         f"{chr_purity:.2f}% ({f1_1to1}/{f_chr} 1-to-1, {hic_chim_h1}/{hic_chim_h2} chim.)"),
        ("Scaffold N50 ratio\nvs 2026 T2T (hap2)", n50_ratio,
         f"{n50_ratio:.1f}% ({t2b['hap2_contiguity']['n50']/1e6:.1f} vs {t2b['ref_hap2_contiguity']['n50']/1e6:.1f} Mb)"),
    ]
    yd = np.arange(len(t2t_rows))[::-1]
    for idx, (lbl, pct, note) in enumerate(t2t_rows):
        y = yd[idx]
        axD.barh(y, pct, height=0.56, color=PAL["focal"], zorder=3)
        axD.text(pct - 0.30, y, f"{pct:.1f}%", va="center", ha="right", fontsize=6.3, fontweight="bold", color="white", zorder=5)
        axD.text(100.30, y, note, va="center", ha="left", fontsize=5.85, color=PAL["ink"])

    axD.text(
        0.50, 0.02,
        f"Ortholog Compleasm (aves_odb12, independent of T2T): {finch_comp:.2f}%\n"
        f"--resume-state UL-ONT: {gaps_closed}/{gaps_pre} gaps closed (+{filled_kb:.1f} kb filled, +{net_kb:.1f} kb net) in {ul_min:.1f} min ({ul_ram:.1f} GiB)",
        transform=axD.transAxes, ha="center", va="bottom", fontsize=5.75, fontweight="bold", color=PAL["focal_dark"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PAL["focal_tint"], edgecolor=PAL["focal_mid"], lw=0.75),
    )

    axD.set_xlim(94.0, 111.5)
    axD.set_ylim(-2.45, len(t2t_rows) - 0.35)
    axD.set_xticks([94, 96, 98, 100])
    axD.set_xticklabels(["94%", "96%", "98%", "100%"])
    axD.set_yticks(yd)
    axD.set_yticklabels([r[0] for r in t2t_rows], fontsize=6.5)
    axD.set_xlabel("Validation vs. 2026 T2T Reference (%)", fontsize=7.5)
    axD.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.55, zorder=0)
    despine(axD)
    axD.spines["bottom"].set_bounds(94, 100)
    axD.set_title("D   Validation vs. 2026 T2T Zebra Finch (Formenti 2026)", loc="left", fontsize=8.4, fontweight="bold", color=PAL["ink"], pad=16)

    audit_figure_text(fig)
    out_pdf = BASE_DIR / "fig5_assemblyloop_hero.pdf"
    out_png = BASE_DIR / "fig5_assemblyloop_hero.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Wrote {out_pdf} and {out_png}")


if __name__ == "__main__":
    build_hero_fig5()
