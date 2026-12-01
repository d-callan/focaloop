#!/usr/bin/env python3
"""Unified Hero Figure 4 — GeneLoop (2x2 Publication Layout).

100% data-driven from verified JSON and Nextflow trace artifacts under ../results/ and ../historical_pre051/:
  Panel A (Top-Left):  VGP Benchmarks — EGAPx Reference Coding Locus Coverage vs. CPU-hours & Disk
  Panel B (Top-Right): Single-Node Peak Work+Scratch vs. Distributed Nextflow Cumulative Task Writes + Same-Node Human Gate
  Panel C (Bot-Left):  Agreement With Galaxy EGAPx & RefSeq Overlap Across 7 Species
  Panel D (Bot-Right): Logan-First & Unannotated VGP Vertebrates + Same-Commit Sister-Taxon Logan Lift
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
GENE_JSON = HIST_DIR / "mac_recovered" / "d416ec0_coldstart_vgp_and_cal.json"
STAGE2_JSON = HIST_DIR / "mac_recovered" / "logan_stage2_results.json"
GAR_TRACE = HIST_DIR / "mac_recovered" / "egapx_gar_run.trace.txt"
TUR_TRACE = HIST_DIR / "mac_recovered" / "egapx_turtle_run.trace.txt"
DISK_JSON = HIST_DIR / "vgp_disk_telemetry.json"
HSAP_HIST_JSON = HIST_DIR / "human_chr1_19_22_ceae485_vs_egapx101.json"
HSAP_LIVE_JSON = RESULTS_DIR / "geneloop_human_chr1_19_22_v051.json"


def despine(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PAL["conv_dark"])
    ax.spines["bottom"].set_color(PAL["conv_dark"])


def parse_trace_metrics(trace_path: Path) -> tuple[float, float]:
    def _gib(s: str) -> float:
        s = s.strip()
        m = re.match(r"([0-9.]+)\s*(B|KB|MB|GB|TB)", s)
        if not m:
            return 0.0
        mult = {"B": 1.0, "KB": 1024.0, "MB": 1024.0**2, "GB": 1024.0**3, "TB": 1024.0**4}[m.group(2)]
        return float(m.group(1)) * mult / (1024.0**3)

    def _sec(s: str) -> float:
        tot = 0.0
        for v, u in re.findall(r"([0-9.]+)\s*(ms|s|m|h|d)", s.strip()):
            tot += float(v) * {"ms": 1e-3, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}[u]
        return tot

    rows = trace_path.read_text(encoding="utf-8").splitlines()
    hdr = rows[0].split("\t")
    tot_gib = 0.0
    tot_cpuh = 0.0
    for r in rows[1:]:
        cols = r.split("\t")
        if len(cols) < len(hdr):
            continue
        rec = dict(zip(hdr, cols))
        if rec["status"] not in ("COMPLETED", "CACHED"):
            continue
        tot_gib += _gib(rec["wchar"])
        rt = _sec(rec["realtime"])
        pcpu = float(rec["%cpu"].rstrip("%")) / 100.0 if rec["%cpu"].endswith("%") else float(rec["cpus"])
        tot_cpuh += rt * pcpu / 3600.0
    return tot_gib, tot_cpuh


def audit_figure_text(fig: plt.Figure) -> None:
    forbidden = [
        (r";", "semicolon"),
        (r"\bsiev(e|ing)\b", "sieve/sieving"),
        (r"\bgiant\b", "giant"),
        (r"\bhuge\b", "huge"),
        (r"\bBroad\b", "Broad"),
        (r"\u2192", "Unicode arrow"),
        (r"\bpure[- ]Logan\b", "pure Logan mislabel"),
        (r"\b(SRR|ERR|DRR|PRJNA|PRJEB|GSE|GSM|HG00\d|GM\d{4})\w*\b", "raw accession ID"),
    ]
    for t in fig.findobj(mpl.text.Text):
        txt = t.get_text()
        if not txt.strip():
            continue
        for pat, desc in forbidden:
            if re.search(pat, txt, flags=re.I if "Logan" in desc else 0):
                raise ValueError(f"Hygiene check failed ({desc}) in text: {txt!r}")


def coding_cov_pct(run_obj: dict) -> float:
    ml = run_obj["truth_eval_full"]["cds"]["missed_loci"]
    return 100.0 * (ml[1] - ml[0]) / ml[1]


def build_hero_fig4() -> None:
    d = json.loads(GENE_JSON.read_text(encoding="utf-8"))
    s2 = json.loads(STAGE2_JSON.read_text(encoding="utf-8"))
    disk = json.loads(DISK_JSON.read_text(encoding="utf-8"))
    hsap = json.loads(HSAP_HIST_JSON.read_text(encoding="utf-8"))
    gar_eg_gib, gar_eg_cpu = parse_trace_metrics(GAR_TRACE)
    tur_eg_gib, tur_eg_cpu = parse_trace_metrics(TUR_TRACE)

    hsap_eg_gb = float(hsap["ncbi_egapx_1_0_1"]["work_plus_output_disk_gb"])
    hsap_gl_gb = float(hsap["geneloop_ceae485"]["work_plus_output_disk_gb"])
    if HSAP_LIVE_JSON.is_file():
        hsap_live = json.loads(HSAP_LIVE_JSON.read_text(encoding="utf-8"))
        hsap_gl_gb = float(hsap_live["geneloop"]["peak_work_plus_output_disk_gb"])
    hsap_disk_fold = hsap_eg_gb / hsap_gl_gb

    runs = {}
    runs.update(d["vgp_4taxa_coldstart"])
    runs.update(d["calibration_5taxa_coldstart"])

    gar = runs["vgp_fatrspa1_1183mb"]
    tur = runs["vgp_rplameg1_2209mb"]
    mer = runs["vgp_bmerser1_1375mb"]
    dor = runs["vgp_mgligli1_2474mb"]

    gar_gl_cpu = float(gar["stage_log_cpu_h"])
    tur_gl_cpu = float(tur["stage_log_cpu_h"])
    gar_gl_gib = float(disk["vgp_fatrspa1_1183mb"]["single_node_peak_gib"])
    tur_gl_gib = float(disk["vgp_rplameg1_2209mb"]["single_node_peak_gib"])

    gar_busco = float(gar["busco"]["busco_vertebrata_odb10"]["C"])
    tur_busco = float(tur["busco"]["busco_vertebrata_odb10"]["C"])
    gar_cov = coding_cov_pct(gar)
    tur_cov = coding_cov_pct(tur)

    gar_logan_rec = s2["gar_summary_table"]["Gar_Logan_Contigs_26plus2"]
    gar_raw_rec = s2["gar_summary_table"]["Baseline_f38a575_HISAT2_plus_Long"]
    gar_logan_cpuh = float(gar_logan_rec["rna_cpuh"])
    gar_raw_cpuh = float(gar_raw_rec["rna_cpuh"])
    gar_rna_speedup = float(gar_logan_rec["rna_speedup_vs_hisat2_x"])

    fig = plt.figure(figsize=(10.6, 7.20), facecolor="white")

    pill = FancyBboxPatch(
        (0.022, 0.938), 0.125, 0.040,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        facecolor=PAL["focal"], edgecolor="none",
        transform=fig.transFigure, zorder=5,
    )
    fig.patches.append(pill)
    fig.text(0.0845, 0.958, "GeneLoop", fontsize=10.5, fontweight="bold", color="white", ha="center", va="center", zorder=6)
    fig.text(
        0.163, 0.958,
        f"Annotates gigabase vertebrates on one CPU node ({hsap_disk_fold:.1f}x lower same-node human work+output disk, zero GPUs)",
        fontsize=9.3, fontweight="bold", color=PAL["ink"], ha="left", va="center",
    )
    fig.lines.append(mpl.lines.Line2D([0.022, 0.978], [0.925, 0.925], transform=fig.transFigure, color=PAL["conv_light"], lw=1.0))
    fig.lines.append(mpl.lines.Line2D([0.022, 0.978], [0.438, 0.438], transform=fig.transFigure, color=PAL["conv_light"], lw=0.8, ls="--"))

    gs_top = GridSpec(1, 2, figure=fig, left=0.072, right=0.972, top=0.860, bottom=0.498, wspace=0.34, width_ratios=[1.05, 1.05])
    gs_bot = GridSpec(1, 2, figure=fig, left=0.145, right=0.972, top=0.345, bottom=0.078, wspace=0.40, width_ratios=[1.08, 0.96])

    axA = fig.add_subplot(gs_top[0, 0])
    axB = fig.add_subplot(gs_top[0, 1])
    axC = fig.add_subplot(gs_bot[0, 0])
    axD = fig.add_subplot(gs_bot[0, 1])

    # =======================================================================
    # PANEL A: EGAPx Reference Coding Locus Coverage vs. Compute & Footprint
    # =======================================================================
    axA.set_xscale("log")
    axA.set_xlim(46, 1050)
    axA.set_ylim(93.4, 102.3)

    axA.axvspan(46, 205, color=PAL["focal_tint"], alpha=0.82, zorder=0)
    axA.axvline(205, color=PAL["focal_mid"], ls=":", lw=0.9, zorder=1)
    axA.text(51, 101.9, f"Single-node envelope\n(1 CPU node, <={gar_gl_gib:.1f} GiB peak)",
             fontsize=6.6, fontweight="bold", color=PAL["focal_dark"], ha="left", va="top")

    scale_area = 0.38

    axA.scatter(gar_eg_cpu, 100.0, s=gar_eg_gib * scale_area, facecolor=PAL["conv"], edgecolor=PAL["conv_dark"], alpha=0.55, lw=0.85, zorder=3)
    axA.scatter(gar_gl_cpu, gar_cov, s=max(3.2, gar_gl_gib * scale_area), facecolor=PAL["focal"], edgecolor=PAL["focal_dark"], lw=0.6, zorder=6)
    axA.annotate("", xy=(gar_gl_cpu * 1.08, gar_cov + 0.12), xytext=(gar_eg_cpu * 0.72, 100.0 - 0.15),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.38", color=PAL["focal_dark"], lw=1.3), zorder=4)
    axA.text(gar_eg_cpu * 1.02, 100.0 - 1.75, f"EGAPx Gar ref (100%)\n({gar_eg_gib/1024:.2f} TiB cumul. wchar, {gar_eg_cpu:.0f} CPUh)",
             fontsize=5.8, color=PAL["conv_dark"], ha="center", va="top")
    axA.text(51, gar_cov + 1.05,
             f"Gar ({gar_cov:.1f}% loci, {gar_busco:.1f}% BUSCO)\n{gar_gl_cpu:.0f} CPUh, {gar_gl_gib:.1f} GiB node peak",
             fontsize=6.0, fontweight="bold", color=PAL["focal_dark"], ha="left", va="bottom")

    axA.scatter(tur_eg_cpu, 100.0, s=tur_eg_gib * scale_area, facecolor=PAL["conv"], edgecolor=PAL["conv_dark"], alpha=0.58, lw=0.85, zorder=3)
    axA.scatter(tur_gl_cpu, tur_cov, s=max(3.2, tur_gl_gib * scale_area), facecolor=PAL["focal"], edgecolor=PAL["focal_dark"], lw=0.6, zorder=6)
    axA.annotate("", xy=(tur_gl_cpu * 1.07, tur_cov + 0.12), xytext=(tur_eg_cpu * 0.86, 100.0 - 0.18),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.38", color=PAL["focal_dark"], lw=1.3), zorder=4)
    axA.text(tur_eg_cpu * 0.90, 100.0 - 1.15, f"EGAPx Turtle ref\n({tur_eg_gib:.0f} GiB cumul. wchar,\n{tur_eg_cpu:.0f} CPUh)",
             fontsize=5.8, color=PAL["conv_dark"], ha="center", va="top")
    axA.text(51, tur_cov + 0.15,
             f"Turtle ({tur_cov:.1f}% loci, {tur_busco:.1f}% BUSCO)\n{tur_gl_cpu:.0f} CPUh, {tur_gl_gib:.1f} GiB node peak",
             fontsize=6.0, fontweight="bold", color=PAL["focal_dark"], ha="left", va="bottom")

    axA.text(
        0.97, 0.05,
        f"Circle area = GiB (GeneLoop single-node peak\n{tur_gl_gib:.1f}-{gar_gl_gib:.1f} GiB vs distributed EGAPx\ncumulative task wchar {tur_eg_gib:.0f}-{gar_eg_gib:.0f} GiB)",
        transform=axA.transAxes, ha="right", va="bottom", fontsize=5.6, color=PAL["muted"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F8FAFC", edgecolor=PAL["conv_light"], lw=0.7),
    )

    axA.set_xlabel("Total Compute (CPU-hours, log scale — left is faster)", fontsize=7.6)
    axA.set_ylabel("EGAPx Reference Coding Loci Covered (%)", fontsize=7.6)
    axA.set_xticks([60, 150, 300, 600])
    axA.set_xticklabels(["60", "150", "300", "600"])
    axA.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    axA.set_yticks([94, 96, 98, 100])
    axA.grid(axis="both", linestyle=":", color=PAL["conv_light"], alpha=0.6, zorder=0)
    despine(axA)
    axA.set_title("A   VGP Vertebrates: Coding Locus Overlap vs. CPU & Disk", loc="left", fontsize=8.8, fontweight="bold", color=PAL["ink"], pad=16)

    # =======================================================================
    # PANEL B: Same-Node Work+Output Disk (80.1x) + Single-Node Peak vs Cumulative Task Writes
    # =======================================================================
    mer_h = float(mer["total_wall_s"]) / 3600.0
    dor_h = float(dor["total_wall_s"]) / 3600.0
    rows_b = [
        ("Human chr1+19+22\n(same-node disk GB)", hsap_eg_gb, hsap_gl_gb, f"{hsap_disk_fold:.1f}x less work+output GB"),
        ("Alligator gar\n(peak vs task wchar)", gar_eg_gib, gar_gl_gib, f"{gar_gl_gib:.1f} GiB peak vs {gar_eg_gib/1024:.2f} TiB wchar"),
        ("Big-headed turtle\n(peak vs task wchar)", tur_eg_gib, tur_gl_gib, f"{tur_gl_gib:.1f} GiB peak vs {tur_eg_gib:.0f} GiB wchar"),
        ("Alligator gar\n(compute CPUh)", gar_eg_cpu, gar_gl_cpu, f"{gar_eg_cpu/gar_gl_cpu:.1f}x less CPU"),
        ("Big-headed turtle\n(compute CPUh)", tur_eg_cpu, tur_gl_cpu, f"{tur_eg_cpu/tur_gl_cpu:.1f}x less CPU"),
    ]
    yb = np.arange(len(rows_b))[::-1]
    bh = 0.34

    for idx, (lbl, conv_v, foc_v, badge) in enumerate(rows_b):
        y = yb[idx]
        axB.barh(y + bh / 2, conv_v, height=bh, color=PAL["conv"], alpha=0.82, zorder=3,
                 label="EGAPx (same-node GB / cumul. wchar / CPUh)" if idx == 0 else None)
        if idx == 0:
            cstr = f"{conv_v:.0f} GB"
            fstr = f"{foc_v:.2f} GB"
        elif "wchar" in lbl:
            cstr = f"{conv_v/1024:.2f} TiB" if conv_v > 3000 else f"{conv_v:.0f} GiB"
            fstr = f"{foc_v:.1f} GiB"
        else:
            cstr = f"{conv_v:.0f} CPUh"
            fstr = f"{foc_v:.1f} CPUh"
        axB.text(conv_v * 1.22, y + bh / 2, cstr, va="center", ha="left", fontsize=6.3, color=PAL["conv_dark"])
        axB.barh(y - bh / 2, foc_v, height=bh, color=PAL["focal"], zorder=4,
                 label="GeneLoop (single-node peak / CPUh)" if idx == 0 else None)
        axB.text(foc_v * 1.22, y - bh / 2, fstr, va="center", ha="left", fontsize=6.5, fontweight="bold", color=PAL["focal_dark"])
        axB.text(
            18000000, y, badge,
            va="center", ha="right", fontsize=5.9, fontweight="bold", color=PAL["focal_dark"],
            bbox=dict(boxstyle="round,pad=0.20", facecolor=PAL["focal_tint"], edgecolor=PAL["focal_mid"], lw=0.7),
        )

    axB.set_xscale("log")
    axB.set_xlim(0.7, 25000000)
    axB.set_yticks(yb)
    axB.set_yticklabels([r[0] for r in rows_b], fontsize=6.8)
    axB.set_xticks([1, 10, 100, 1000, 10000])
    axB.set_xticklabels(["1", "10", "100", "1,000", "10,000"])
    axB.set_xlabel("Single-Node Peak Work+Scratch vs. Nextflow Cumulative Writes / CPUh", fontsize=7.2)
    axB.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.65, zorder=0)
    axB.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=1, frameon=False, fontsize=6.1, handlelength=1.3)
    despine(axB)
    axB.set_title("B   Single-Node Peak Work+Scratch vs. Distributed Task Writes", loc="left", fontsize=8.4, fontweight="bold", color=PAL["ink"], pad=22)

    # =======================================================================
    # ROW 2 HEADER
    # =======================================================================
    fig.text(0.022, 0.412, "Coding & Non-Coding Recovery Across Nine Eukaryotic Genomes", fontsize=8.3, fontweight="bold", color=PAL["muted"], ha="left", va="center")
    fig.text(
        0.972, 0.412,
        f"Zero GPUs · Gar contig-align+StringTie {gar_logan_cpuh:.2f} vs {gar_raw_cpuh:.2f} CPUh all-raw RNA ({gar_rna_speedup:.0f}x)",
        ha="right", va="center", fontsize=6.4, fontweight="bold", color=PAL["focal_dark"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PAL["focal_tint"], edgecolor=PAL["focal_mid"], lw=0.75),
    )

    # =======================================================================
    # PANEL C: Agreement With Galaxy EGAPx & RefSeq Overlap (7 Species)
    # =======================================================================
    taxa = [
        ("vgp_fatrspa1_1183mb", "Alligator gar [EGAPx]"),
        ("vgp_rplameg1_2209mb", "Big-headed turtle [EGAPx]"),
        ("gate3_hrus_vgp_1110mb", "Barn swallow [RefSeq]"),
        ("gate2_ggal_1050mb", "Chicken [RefSeq]"),
        ("gate4a_hsap_chr19_chr22_110mb", "Human chr19+22 [RefSeq]"),
        ("gate1_dmel_144mb", "Fruit fly [RefSeq]"),
        ("gate0_atha_120mb", "Arabidopsis [RefSeq]"),
    ]
    yc = np.arange(len(taxa))[::-1]
    biotypes = ["tRNA", "rRNA", "snRNA", "snoRNA"]
    for yi, (k, lbl) in zip(yc, taxa):
        tf = runs[k]["truth_eval_full"]
        ml = tf["cds"]["missed_loci"]
        gene_cov = 100.0 * (ml[1] - ml[0]) / ml[1]
        nc = tf["ncrna_by_biotype"]
        sc = sum(nc[b]["missed_loci"][1] - nc[b]["missed_loci"][0] for b in biotypes)
        st = sum(nc[b]["missed_loci"][1] for b in biotypes)
        ncrna_cov = 100.0 * sc / st
        axC.plot([50, gene_cov], [yi + 0.18, yi + 0.18], color=PAL["focal"], lw=2.3, zorder=3)
        axC.plot([50, ncrna_cov], [yi - 0.18, yi - 0.18], color=PAL["conv"], lw=1.6, ls="--", zorder=2)
        axC.scatter(gene_cov, yi + 0.18, color=PAL["focal"], s=44, marker="o", zorder=4, label="Coding genes" if yi == 6 else None)
        axC.scatter(ncrna_cov, yi - 0.18, facecolor="white", edgecolor=PAL["conv_dark"], lw=1.3, s=38, marker="D", zorder=4, label="Structural ncRNA" if yi == 6 else None)
        axC.text(gene_cov + 1.2, yi + 0.20, f"{gene_cov:.1f}%", va="center", ha="left", fontsize=6.5, fontweight="bold", color=PAL["focal_dark"])
        axC.text(ncrna_cov + 1.2, yi - 0.20, f"{ncrna_cov:.1f}%", va="center", ha="left", fontsize=6.2, color=PAL["conv_dark"])

    axC.set_xlim(50, 108)
    axC.set_yticks(yc)
    axC.set_yticklabels([t[1] for t in taxa], fontsize=7.0)
    axC.set_xlabel("Reference Locus Overlap (%)", fontsize=7.6)
    axC.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=6.7, handletextpad=0.35, columnspacing=1.0)
    axC.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.55, zorder=0)
    despine(axC)
    axC.set_title("C   Agreement With Galaxy EGAPx & RefSeq Overlap", loc="left", fontsize=8.4, fontweight="bold", color=PAL["ink"], pad=16)

    # =======================================================================
    # PANEL D: Logan-First & Unannotated VGP Vertebrates + Same-Commit Dormouse Lift
    # =======================================================================
    gar_logan_busco = float(gar_logan_rec["busco_vertebrata_C"])
    mer_busco = float(mer["busco"]["busco_vertebrata_odb10"]["C"])
    mer_coding = int(mer["armC_structure"]["n_coding_genes"])
    dor_busco = float(dor["busco"]["busco_vertebrata_odb10"]["C"])
    dor_coding = int(dor["armC_structure"]["n_coding_genes"])
    # Same-commit f38a575 Dormouse Glires BUSCO contrast (93.54% -> 97.92%)
    dor_glires_pre = float(s2["dormouse_summary_table"]["Baseline_f38a575_HISAT2"]["busco_glires_C"])
    dor_glires_post = float(s2["dormouse_summary_table"]["Dormouse_Logan_Contigs_k14"]["busco_glires_C"])
    dor_lift = dor_glires_post - dor_glires_pre

    vgp_rows = [
        ("Alligator gar\nLogan-first (26 contig + 2 raw)", gar_busco, f"{gar_busco:.1f}% · {float(gar['total_wall_s'])/3600:.1f} h ({gar_logan_busco:.1f}% 26+2 stage)", PAL["focal"]),
        ("Big-headed turtle\n(3 Logan contig runs)", tur_busco, f"{tur_busco:.1f}% · {float(tur['total_wall_s'])/3600:.1f} h, {tur_gl_cpu:.0f} CPUh", PAL["focal"]),
        ("Red-breasted merganser\n(unannotated, 1.38 Gb)", mer_busco, f"{mer_busco:.1f}% · {mer_coding:,} coding, {mer_h:.1f} h", PAL["focal"]),
        ("Fat dormouse (2.47 Gb)\n+ sister-species Logan", dor_busco, f"{dor_busco:.1f}% · {dor_coding:,} coding, {dor_h:.1f} h", PAL["focal"]),
        ("Fat dormouse Glires\n(same-commit +sister)", dor_glires_post, f"{dor_glires_pre:.1f}% to {dor_glires_post:.1f}% (+{dor_lift:.1f}% lift)", PAL["focal_dark"]),
    ]
    yd = np.arange(len(vgp_rows))[::-1]
    for idx, (lbl, val, note, col) in enumerate(vgp_rows):
        y = yd[idx]
        if idx == 4:
            axD.barh(y, dor_glires_post, height=0.56, color=PAL["focal"], zorder=3, label="With Logan RNA contigs")
            axD.barh(y, dor_glires_pre, height=0.56, color=PAL["conv"], alpha=0.80, zorder=4, label="Pre-Logan baseline")
        else:
            axD.barh(y, val, height=0.56, color=col, zorder=3)
        axD.text(val + 0.5, y, note, va="center", ha="left", fontsize=6.3, fontweight="bold", color=PAL["focal_dark"])

    axD.set_xlim(85, 122)
    axD.set_xticks([85, 90, 95, 100])
    axD.set_xticklabels(["85%", "90%", "95%", "100%"])
    axD.set_yticks(yd)
    axD.set_yticklabels([r[0] for r in vgp_rows], fontsize=6.6)
    axD.set_xlabel("BUSCO Completeness (% Vertebrata / Glires)", fontsize=7.6)
    axD.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=6.6, handletextpad=0.35, columnspacing=0.9)
    axD.grid(axis="x", linestyle=":", color=PAL["conv_light"], alpha=0.55, zorder=0)
    despine(axD)
    axD.spines["bottom"].set_bounds(85, 100)
    axD.set_title("D   Logan-First & Unannotated VGP Vertebrates", loc="left", fontsize=8.6, fontweight="bold", color=PAL["ink"], pad=16)

    audit_figure_text(fig)
    out_pdf = BASE_DIR / "fig4_geneloop_hero.pdf"
    out_png = BASE_DIR / "fig4_geneloop_hero.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Wrote {out_pdf} and {out_png}")


if __name__ == "__main__":
    build_hero_fig4()
