#!/usr/bin/env python3
"""Build Figure 1 (Google Drawings SVG -> vector PDF + high-DPI PNG) matching Results 2.1 and 2.2."""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = HERE.parent / "results"
MAN_DIR = HERE.parent / "manifests"
sys.path.insert(0, str(HERE))
from diagram_template import GDRAW_PALETTE, GDrawCanvas, audit_svg_string  # noqa: E402


BANNED_TERMS = [
    (r";", "semicolon"),
    (r"\bsiev(?:e|ing|es|ed)\b", "sieve/sieving"),
    (r"\bgiant\b", "giant"),
    (r"\b(?:PRJ[A-Z]{2}\d+|[ES]RR\d+|[ES]RP\d+|GSE\d+|GCF_\d+|GCA_\d+|HG00\d|GM\d{5})\b", "accession ID"),
]


def check_hygiene(svg_str: str) -> list[str]:
    """Verify manuscript hygiene across all text nodes and aria-label."""
    issues: list[str] = []
    texts = re.findall(r"<text\b[^>]*>(.*?)</text>", svg_str, flags=re.S)
    aria = re.findall(r'aria-label="([^"]*)"', svg_str)
    for snippet in texts + aria:
        clean = snippet.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        for pat, desc in BANNED_TERMS:
            if re.search(pat, clean, flags=re.I):
                issues.append(f"Banned {desc} in '{clean}'")
    return issues


def main() -> None:
    out_dir = HERE
    insdc = json.loads((RESULTS_DIR / "insdc_archive_census.json").read_text(encoding="utf-8"))
    iwc = json.loads((RESULTS_DIR / "iwc_focaloop_mapping.json").read_text(encoding="utf-8"))
    vgp = json.loads((MAN_DIR / "iwc_vgp_14workflows.json").read_text(encoding="utf-8"))

    ic = insdc["counts"]
    total_insdc = int(ic["total_all_runs"])
    four_pillar_all = (
        int(ic["pillar1_bulk_rnaseq"])
        + int(ic["pillar2_genomic_variation_all"])
        + int(ic["pillar3_bulk_chromatin_all"])
        + int(ic["pillar4_microbiome_all"])
    )
    insdc_nonviral_runs = four_pillar_all - int(ic["pillar2_sub_viral_amplicon"])
    insdc_excl_amp_runs = four_pillar_all - int(ic["pillar2_sub_amplicon_all"])
    nonviral_genomic_amp_m = (int(ic["pillar2_sub_amplicon_all"]) - int(ic["pillar2_sub_viral_amplicon"])) / 1e6
    insdc_nonviral_pct = 100.0 * insdc_nonviral_runs / float(total_insdc)
    insdc_excl_amp_pct = 100.0 * insdc_excl_amp_runs / float(total_insdc)

    # Compute IWC workflow & step counts strictly from in-scope rows ONLY (excluding all 10 viral workflows!)
    non_vgp_rows = iwc["workflows"]
    inscope_direct_rows = [
        w for w in non_vgp_rows
        if w["support_tier"] == "direct" and w["category"] not in ("sars-cov-2-variant-calling", "virology")
    ]
    inscope_partial_rows = [
        w for w in non_vgp_rows
        if w["support_tier"] == "partial_extension" and w["category"] not in ("sars-cov-2-variant-calling", "virology")
    ]
    viral_oos_rows = [w for w in non_vgp_rows if w["category"] in ("sars-cov-2-variant-calling", "virology")]
    other_oos_rows = [
        w for w in non_vgp_rows
        if w["support_tier"] not in ("direct", "partial_extension")
        and w["category"] not in ("sars-cov-2-variant-calling", "virology")
    ]

    vgp_wf_count = int(vgp["n_workflows"])
    vgp_step_count = int(vgp["total_steps"])
    direct_wf_count = len(inscope_direct_rows) + vgp_wf_count
    direct_step_count = sum(int(w["n_steps_total"]) for w in inscope_direct_rows) + vgp_step_count
    partial_wf_count = len(inscope_partial_rows)
    partial_step_count = sum(int(w["n_steps_total"]) for w in inscope_partial_rows)
    oos_wf_count = len(viral_oos_rows) + len(other_oos_rows)
    total_iwc_wf = direct_wf_count + partial_wf_count + oos_wf_count

    direct_pct = 100.0 * direct_wf_count / float(total_iwc_wf)
    partial_pct = 100.0 * partial_wf_count / float(total_iwc_wf)
    oos_pct = 100.0 * oos_wf_count / float(total_iwc_wf)

    c = GDrawCanvas(
        width=1360,
        height=776,
        prefix="f1",
        aria_label="Conventional multi-step workflow contrasted with the Focaloop stateful streaming architecture and IWC workflow support tiers",
    )

    coral = GDRAW_PALETTE["coral"]
    sky = GDRAW_PALETTE["sky"]
    sage = GDRAW_PALETTE["sage"]
    peach = GDRAW_PALETTE["peach"]
    cream = GDRAW_PALETTE["cream"]

    # =========================================================================
    # Panel A: Conventional multi-tool workflow (y = 20..202)
    # =========================================================================
    c.panel_letter(34, 52, "A", size=30.0)
    c.label(
        74,
        30,
        "Conventional multi-tool workflow (materializes full FASTQ and BAM intermediates at every stage)",
        size=16.0,
        weight=700,
        anchor="start",
    )

    panel_a_boxes = [
        (
            "1. Stage Full Raw Archives",
            "Download 100% of raw files",
            "Materialize archives on local disk",
        ),
        (
            "2. Align Everything",
            "Aligns host DNA & rRNA background",
            "Writes & coordinate-sorts BAMs",
        ),
        (
            "3. Fixed Multi-Step Chain",
            f"{direct_step_count:,} steps in {direct_wf_count} direct IWC workflows",
            "No live sufficiency check",
        ),
        (
            "4. Static File Handoffs",
            "Multi-gigabyte intermediate files",
            "Materializes full BAMs before testing",
        ),
    ]

    ax = 74.0
    box_w = 283.0
    box_h = 158.0
    box_y = 44.0
    gap_a = 40.0
    for idx, (title, p1, p2) in enumerate(panel_a_boxes):
        c.container(ax, box_y, box_w, box_h, coral["outer"])
        c.label(ax + box_w / 2.0, box_y + 29.0, title, size=14.8, weight=700)
        c.pill(ax + 16.0, box_y + 44.0, box_w - 32.0, 44.0, coral["inner"], p1, size1=12.0, weight1=500)
        c.pill(ax + 16.0, box_y + 98.0, box_w - 32.0, 44.0, coral["inner"], p2, size1=12.4, weight1=500)
        if idx < len(panel_a_boxes) - 1:
            c.arrow(ax + box_w + 4.0, box_y + box_h / 2.0, ax + box_w + gap_a - 4.0, box_y + box_h / 2.0)
        ax += box_w + gap_a

    # =========================================================================
    # Panel B: Focaloop stateful streaming architecture (y = 244..622)
    # =========================================================================
    c.panel_letter(34, 268, "B", size=30.0)
    c.label(
        74,
        244,
        (
            f"Focaloop: 8 Galaxy tools ({insdc_nonviral_pct:.1f}% non-viral INSDC runs, "
            f"{insdc_excl_amp_pct:.1f}% excl. {nonviral_genomic_amp_m:.2f}M genomic amplicons)"
        ),
        size=15.0,
        weight=700,
        anchor="start",
    )

    b_top = 260.0
    b_h = 362.0

    # Left Block: Inputs & Automatic Routing (x = 74..422, w = 348)
    lx = 74.0
    lw = 348.0
    c.container(lx, b_top, lw, b_h, sky["outer"])
    c.label(lx + lw / 2.0, b_top + 28.0, "Inputs & Automatic Routing", size=15.5, weight=700)

    c.pill(
        90.0, 304.0, 150.0, 58.0, sky["inner"],
        "Lab Uploads", "Galaxy collections",
        size1=13.0, weight1=600, size2=11.6,
    )
    c.pill(
        256.0, 304.0, 150.0, 58.0, sky["inner"],
        "Public SRA / ENA", "Accession manifest",
        size1=13.0, weight1=600, size2=11.6,
    )
    c.pill(
        162.0, 442.0, 244.0, 62.0, cream["inner"],
        "Logan Pre-Assembled", "Unitigs/contigs (10–35× smaller)",
        size1=13.0, weight1=600, size2=11.4, weight2=500,
    )
    c.pill(
        90.0, 542.0, 316.0, 62.0, sky["inner"],
        "Raw-Read / CRAM Slice Stream", "Streams slices or full libraries",
        size1=12.8, weight1=600, size2=11.5,
    )

    c.arrow(112.0, 362.0, 112.0, 540.0, sw=2.1)
    c.arrow(324.0, 362.0, 324.0, 440.0, sw=2.1)
    c.label(333.0, 408.0, "if indexed", size=11.0, weight=600, anchor="start")

    d_fallback = (
        "M 276.0,362.0 "
        "L 276.0,390.0 "
        "Q 276.0,400.0 266.0,400.0 "
        "L 148.0,400.0 "
        "Q 138.0,400.0 138.0,410.0 "
        "L 138.0,540.0"
    )
    c.elements.append(
        f'<path d="{d_fallback}" fill="none" stroke="#000000" stroke-width="2.1" '
        f'marker-end="url(#{c.prefix}Arrow)"/>'
    )
    c.label(208.0, 391.0, "raw / unindexed", size=10.8, weight=500, anchor="middle")
    c.arrow(425.0, 441.0, 455.0, 441.0, sw=2.4)

    # Middle Block: Five-Step Streaming Engine (x = 458..878, w = 420)
    mx = 458.0
    mw = 420.0
    c.container(mx, b_top, mw, b_h, sage["outer"])
    c.label(
        mx + mw / 2.0,
        b_top + 28.0,
        "Stateful Streaming Engine (0 BAMs in 5 of 6 loops)",
        size=14.4,
        weight=700,
    )

    steps = [
        (
            "1. Probe Pilot Slice & Configure",
            "Detect layout, strandedness & reference index",
        ),
        (
            "2. Stream Waves & Filter in RAM",
            "Deplete host DNA, rRNA & off-target reads",
        ),
        (
            "3. Accumulate Sufficient Statistics",
            "Update counts, pileups, peaks, pairs, or bins",
        ),
        (
            "4. Check Sufficiency (or Complete Pass)",
            "Stop early on deep libraries or finish stream",
        ),
        (
            "5. Refine Hard Loci & Archive State",
            "Targeted local assembly & .focaloop.tar.zst",
        ),
    ]

    pill_x = mx + 18.0
    pill_w = mw - 36.0
    pill_h = 52.0
    pill_gap = 10.0
    sy = 304.0
    for l1, l2 in steps:
        c.pill(
            pill_x, sy, pill_w, pill_h, sage["inner"],
            l1, l2, size1=12.6, weight1=600, size2=11.3, weight2=400,
        )
        sy += pill_h + pill_gap

    # Right Column (x = 936..1326, w = 390, y = 260..622)
    rx = 936.0
    rw = 390.0

    c.container(rx, 260.0, rw, 82.0, sage["outer"])
    c.label(
        rx + rw / 2.0, 292.0,
        "Eliminates Multi-GB BAM Scratch Disk",
        size=14.0, weight=700,
    )
    c.label(
        rx + rw / 2.0, 318.0,
        "GeneLoop caps temp splice BAMs per junction",
        size=11.8, weight=500,
    )

    c.container(rx, 356.0, rw, 112.0, peach["outer"])
    c.label(rx + rw / 2.0, 383.0, "Depth-Aware Wave Stopping", size=14.8, weight=700)
    c.pill(
        rx + 18.0, 397.0, rw - 36.0, 54.0, peach["inner"],
        "Early stop where library depth permits",
        "Otherwise stream next wave in memory",
        size1=12.4, weight1=600, size2=11.3,
    )

    d_bracket = (
        "M 860.0,454.0 "
        "L 877.0,454.0 "
        "Q 885.0,454.0 885.0,462.0 "
        "L 885.0,508.0 "
        "Q 885.0,516.0 877.0,516.0 "
        "L 860.0,516.0"
    )
    c.elements.append(f'<path d="{d_bracket}" fill="none" stroke="#000000" stroke-width="2.2"/>')
    c.s_curve_h(885.0, 485.0, 934.0, 442.0, sw=2.3)
    c.arrow(936.0, 392.0, 862.0, 392.0, sw=2.3)

    c.container(rx, 484.0, rw, 138.0, cream["outer"])
    c.label(rx + rw / 2.0, 510.0, "Standard Outputs + Focaloop Query", size=14.6, weight=700)
    c.pill(
        rx + 18.0, 522.0, rw - 36.0, 40.0, cream["inner"],
        "DE, VCF, GFF3, scaffolds, peaks, or MAGs",
        size1=12.2, weight1=500,
    )
    c.pill(
        rx + 18.0, 571.0, rw - 36.0, 40.0, cream["inner"],
        "0 B warm queries + opt-in holdout ledger",
        size1=11.9, weight1=500,
    )
    c.arrow(860.0, 578.0, 934.0, 578.0, sw=2.3)

    # =========================================================================
    # Panel C: Disjoint IWC Workflow Support Breakdown Across All 135 Workflows
    # =========================================================================
    c.panel_letter(34, 668, "C", size=30.0)
    c.label(
        74,
        646,
        (
            f"Official Galaxy IWC Workflow Coverage ({total_iwc_wf} workflows total, "
            "Bionano VGP7 & MitoHiFi VGP0 noted as external VGP steps)"
        ),
        size=14.8,
        weight=700,
        anchor="start",
    )

    bar_x = 74.0
    bar_y = 660.0
    bar_h = 96.0
    total_bar_w = 1252.0
    gap_c = 14.0
    usable_w = total_bar_w - 2.0 * gap_c

    w_direct = round(usable_w * (direct_wf_count / float(total_iwc_wf)), 1)
    w_partial = round(usable_w * (partial_wf_count / float(total_iwc_wf)), 1)
    w_oos = round(usable_w - w_direct - w_partial, 1)

    x1 = bar_x
    x2 = x1 + w_direct + gap_c
    x3 = x2 + w_partial + gap_c

    c.container(x1, bar_y, w_direct, bar_h, sage["outer"])
    c.pill(
        x1 + 14.0,
        bar_y + 16.0,
        w_direct - 28.0,
        64.0,
        sage["inner"],
        f"{direct_wf_count} Directly Supported ({direct_pct:.1f}% of {total_iwc_wf}, {direct_step_count:,} steps)",
        "7 Expression + 13 Chromatin + 33 Meta + 14 VGP (VGP0 MitoHiFi & VGP7 Bionano external)",
        size1=13.2,
        weight1=700,
        size2=11.2,
        weight2=500,
    )

    c.container(x2, bar_y, w_partial, bar_h, peach["outer"])
    c.pill(
        x2 + 10.0,
        bar_y + 16.0,
        w_partial - 20.0,
        64.0,
        peach["inner"],
        f"{partial_wf_count} Partial / Needs Extension",
        f"{partial_pct:.1f}% ({partial_step_count} steps, separate)",
        size1=11.8,
        weight1=700,
        size2=10.8,
        weight2=500,
    )

    c.container(x3, bar_y, w_oos, bar_h, coral["outer"])
    c.pill(
        x3 + 14.0,
        bar_y + 16.0,
        w_oos - 28.0,
        64.0,
        coral["inner"],
        f"{oos_wf_count} Out of Scope ({oos_pct:.1f}% of {total_iwc_wf})",
        f"{len(viral_oos_rows)} viral genomics + 8 single-cell + 27 non-sequencing workflows",
        size1=12.6,
        weight1=700,
        size2=11.2,
        weight2=500,
    )

    svg_str = c.render()
    issues = audit_svg_string(svg_str, label="fig1_focal_loop_architecture.svg")
    issues.extend(check_hygiene(svg_str))

    svg_path = out_dir / "fig1_focal_loop_architecture.svg"
    pdf_path = out_dir / "fig1_focal_loop_architecture.pdf"
    png_path = out_dir / "fig1_focal_loop_architecture.png"

    svg_path.write_text(svg_str + "\n", encoding="utf-8")
    print(f"Wrote {svg_path} (audit + hygiene issues: {len(issues)})")
    for iss in issues:
        print("  ISSUE:", iss)
    if issues:
        raise SystemExit(1)

    if "--svg-only" in sys.argv:
        return

    import shutil as _shutil

    if _shutil.which("rsvg-convert"):
        subprocess.run(["rsvg-convert", "-f", "pdf", str(svg_path), "-o", str(pdf_path)], check=True)
        subprocess.run(["rsvg-convert", "-w", "2720", str(svg_path), "-o", str(png_path)], check=True)
    else:
        import cairosvg  # type: ignore[import-untyped]

        cairosvg.svg2pdf(url=str(svg_path), write_to=str(pdf_path))
        cairosvg.svg2png(url=str(svg_path), write_to=str(png_path), output_width=2720)
    print(f"Rendered {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
