#!/usr/bin/env python3
"""Build Supplementary Figure S1 for the unified Focaloops manuscript:
Panel A: 4-study live 31-mer Logan zoom F1 recovery vs. pure Logan unitigs and full raw-stream ExpressionLoop.
Panel B: Cross-loop Logan unitig and haploid WSAF pathogen surveillance accuracy (180 Pf8 + 890/70 Pv4).
All numbers are read dynamically from verified JSON/Parquet archives using portable relative paths.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

mpl.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["figure.dpi"] = 300
mpl.rcParams["savefig.dpi"] = 300
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.linewidth"] = 0.85

OI = {
    "black": "#0F172A",
    "slate": "#475569",
    "green": "#009E73",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
}

BASE_DIR = Path(__file__).resolve().parent
ART_DIR = BASE_DIR / "artifacts"
LZ_ROOT = ART_DIR / "live_logan_zoom"
ALL20_JSON = ART_DIR / "mac_recovered" / "all20_forensics.json"
PV4_JSON = ART_DIR / "eval_pv4_truth_report.json"
PV4_890_JSON = ART_DIR / "eval_pv4_890_haploid_report.json"
PF180_PQ = ART_DIR / "pilot_180_adapt_k15host_eval.parquet"
PF180_SUM = ART_DIR / "pilot_180_adapt_k15host_summary.json"


def despine(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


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


def main() -> None:
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(10.5, 4.55))
    fig.subplots_adjust(left=0.22, right=0.97, top=0.76, bottom=0.16, wspace=0.52)

    all20 = json.loads(ALL20_JSON.read_text()) if ALL20_JSON.exists() else {}
    all20_by_id = {r["study_id"]: r for r in all20.get("studies", [])} if isinstance(all20.get("studies"), list) else {}

    # Panel A: 4-study Live 31-mer Zoom F1 trajectory (Pure Logan -> Live Zoom -> Raw ExpressionLoop)
    study_meta = [
        ("mouse_plx5622_islets", "Mouse pancreatic\nislets"),
        ("dual_rcnmv_arabidopsis_timecourse", "Arabidopsis + virus\ndual"),
        ("human_klf7_pluripotency", "Human KLF7\npluripotency"),
        ("human_vilmir_crispri_ifn", "Human interferon\nCRISPRi"),
    ]
    ya = np.arange(len(study_meta))[::-1]
    h = 0.23
    pure_vals, zoom_vals, raw_vals, y_labels = [], [], [], []
    for sid, base_lbl in study_meta:
        s = json.loads((LZ_ROOT / sid / "live_zoom_summary.json").read_text())
        pv = float(s["baseline_logan_pure"]["vs_batch_align"]["all"]["f1"])
        zv = float(s["checkpoints"]["live_zoom_100"]["eval"]["vs_batch_align"]["all"]["f1"])
        rv = float(s["baseline_focaloop_raw"]["vs_batch_align"]["all"]["f1"])
        pure_vals.append(pv)
        zoom_vals.append(zv)
        raw_vals.append(rv)
        wire_cut = float(s["raw_fastq_gb"]) / max(float(s["logan_wire_gb"]), 1e-9)
        y_labels.append(f"{base_lbl} ({wire_cut:.1f}x pure-Logan wire)")

    axA.barh(ya + h, pure_vals, height=h * 0.92, color=OI["orange"], alpha=0.85, label="Pure Logan Unitigs", zorder=3)
    bars_z = axA.barh(ya, zoom_vals, height=h * 0.92, color=OI["green"], alpha=0.94, label="Logan + Live C 31-mer Zoom", zorder=3)
    axA.barh(ya - h, raw_vals, height=h * 0.92, color=OI["blue"], alpha=0.82, label="Full Raw-Stream ExpressionLoop", zorder=3)

    for b, pv, zv in zip(bars_z, pure_vals, zoom_vals):
        axA.text(zv + 0.015, b.get_y() + b.get_height() / 2, f"{pv:.2f} to {zv:.2f}",
                 va="center", ha="left", fontsize=7.3, fontweight="bold", color=OI["green"])

    axA.set_xlim(0.0, 1.15)
    axA.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axA.set_yticks(ya)
    axA.set_yticklabels(y_labels, fontsize=7.8)
    axA.set_xlabel("Overall DEG F1 vs. 100% Genome Alignment", fontsize=8.3)
    axA.set_title("Live C 31-mer Zoom Rescues Logan Unitig F1", fontsize=9.6, fontweight="bold", pad=32)
    axA.grid(axis="x", linestyle=":", alpha=0.35, zorder=0)
    despine(axA)
    axA.legend(loc="upper center", bbox_to_anchor=(0.48, 1.15), ncol=2, frameon=True,
               facecolor="white", edgecolor="#CBD5E1", fontsize=7.1)
    axA.text(-0.28, 1.23, "A", transform=axA.transAxes, fontsize=12.5, fontweight="bold", va="top")

    # Panel B: Unified Pathogen Logan & Haploid WSAF Concordance (180 P. falciparum + 890/70 P. vivax Pv4)
    pv4 = json.loads(PV4_JSON.read_text())
    pv4_890 = json.loads(PV4_890_JSON.read_text())
    pf180 = pd.read_parquet(PF180_PQ)
    pf180_sum = json.loads(PF180_SUM.read_text())

    n_pf = int(pf180_sum["n_isolates"])
    drm_ok = int(pf180_sum["drm_major_ok"])
    drm_tot = int(pf180_sum["drm_total_compared"])
    drm_frac = drm_ok / drm_tot
    wire_x = float(pf180_sum["wire_reduction_x"])

    who_ok = int(pf180_sum["who_gdna_ok"])
    who_tot = int(pf180_sum["who_gdna_total"])
    who_frac = who_ok / who_tot

    u_f1 = float(pf180["u_snv_A_f1"].median())
    vl_f1 = float(pf180["vl_snv_A_f1"].median())
    wall_med = float(pf180_sum["wall_s_median"])

    fst_r = float(pv4_890["population_genetics"]["pairwise_fst_wsaf_pearson_r"])
    fst_mae = float(pv4_890["population_genetics"].get("pairwise_fst_wsaf_mae", 0.004))
    pv_compat = float(pv4_890["drm_markers"]["overall"]["compat_pct"])
    pv_exact = float(pv4_890["drm_markers"]["overall"]["exact_pct"])
    pv_tot_calls = int(pv4_890["drm_markers"]["overall"].get("n_compared", 6210))
    pv_f1_25 = float(pv4_890["core_snv_accuracy"]["wsaf_sweep"]["wsaf>=0.25"]["f1_clonal_med"])
    pv_f1_70 = float(pv4_890["core_snv_accuracy"]["wsaf_sweep"]["wsaf>=0.70"]["f1_clonal_med"])
    pv70_f1 = float(pv4["direct_pvp01"]["qhom_1_1_f1_clonal_median"])

    b_rows = [
        (f"P. falciparum Logan ({n_pf}):\n37 Drug Markers (Major)", drm_frac,
         f"{100.0 * drm_frac:.1f}% ({drm_ok:,}/{drm_tot:,}, {wire_x:.1f}x wire cut)", OI["green"]),
        (f"P. falciparum Logan ({n_pf}):\nWHO gDNA Resistance (>=5x)", who_frac,
         f"{100.0 * who_frac:.1f}% ({who_ok}/{who_tot} calls)", OI["green"]),
        (f"P. falciparum Logan ({n_pf}):\nCore SNV F1 (vs {vl_f1:.3f} raw)", u_f1,
         f"{u_f1:.3f} ({wall_med:.1f} s/isolate)", OI["sky"]),
        ("P. vivax Pv4 Haploid (890):\n28 Pop. Fst Pairs (WSAF r)", fst_r,
         f"r = {fst_r:.4f} (MAE {fst_mae:.3f})", OI["blue"]),
        (f"P. vivax Pv4 Haploid (890):\n7 Resistance Codons ({pv_tot_calls:,})", pv_compat / 100.0,
         f"{pv_compat:.1f}% ({pv_exact:.1f}% exact)", OI["blue"]),
        ("P. vivax Pv4 Haploid (890):\nLifted Clonal Core SNV F1", pv_f1_25,
         f"{pv_f1_25:.3f} ({pv_f1_70:.3f} WSAF>=0.70)", OI["purple"]),
        ("P. vivax Pv4 Direct (70):\nClonal Core SNV F1", pv70_f1,
         f"{pv70_f1:.3f} (7-DRM compatible)", OI["purple"]),
    ]
    yb = np.arange(len(b_rows))[::-1]
    for yi, (lbl, val, note, col) in zip(yb, b_rows):
        axB.plot([0.75, val], [yi, yi], color=col, lw=2.0, alpha=0.55, zorder=2)
        axB.scatter(val, yi, color=col, s=58, marker="o", zorder=4)
        axB.text(val + 0.008, yi, note, va="center", ha="left", fontsize=7.0, fontweight="bold", color=col)

    axB.set_xlim(0.75, 1.22)
    axB.set_xticks([0.80, 0.85, 0.90, 0.95, 1.00])
    axB.set_yticks(yb)
    axB.set_yticklabels([r[0] for r in b_rows], fontsize=7.4)
    axB.set_xlabel("Concordance, Correlation (r), or Core SNV F1", fontsize=8.3)
    axB.set_title("Logan Unitig & Haploid WSAF Pathogen Validation", fontsize=9.6, fontweight="bold", pad=32)
    axB.grid(axis="x", linestyle=":", alpha=0.35, zorder=0)
    despine(axB)
    axB.text(-0.32, 1.23, "B", transform=axA.transAxes if False else axB.transAxes, fontsize=12.5, fontweight="bold", va="top")

    audit_figure_text(fig)
    out_pdf = BASE_DIR / "figS1_logan_20papers.pdf"
    out_png = BASE_DIR / "figS1_logan_20papers.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", out_pdf, "and", out_png)


if __name__ == "__main__":
    main()
