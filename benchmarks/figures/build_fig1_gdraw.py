#!/usr/bin/env python3
"""Build Figure 1 (Google Drawings SVG -> vector PDF + high-DPI PNG) matching Results 2.1 and 2.2."""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "artifacts" / "mac_recovered"))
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
    insdc = json.loads((HERE / "artifacts" / "insdc_archive_census.json").read_text(encoding="utf-8"))
    facts = json.loads((HERE / "artifacts" / "manuscript_verified_facts.json").read_text(encoding="utf-8"))

    ic = insdc["counts"]
    insdc_cov_pct = 100.0 * (
        ic["pillar1_bulk_rnaseq"]
        + ic["pillar2_genomic_variation_all"]
        + ic["pillar3_bulk_chromatin_all"]
        + ic["pillar4_microbiome_all"]
    ) / ic["total_all_runs"]
    iwc_map = facts["iwc_summary_by_target"]
    impl_loops = ("ExpressionLoop", "VariationLoop", "GeneLoop", "AssemblyLoop", "ChromatinLoop", "MetaLoop")
    iwc_wf_count = sum(int(iwc_map[k]["workflows"]) for k in impl_loops)
    iwc_step_count = sum(int(iwc_map[k]["total_steps"]) for k in impl_loops)

    c = GDrawCanvas(
        width=1360,
        height=648,
        prefix="f1",
        aria_label="Conventional multi-step workflow contrasted with the Focaloop stateful streaming architecture",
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
            f"Up to {iwc_step_count:,} steps across {iwc_wf_count} workflows",
            "No live sufficiency check",
        ),
        (
            "4. Static File Handoffs",
            "Multi-gigabyte intermediate files",
            "Re-run upstream tools per contrast",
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
        c.pill(ax + 16.0, box_y + 44.0, box_w - 32.0, 44.0, coral["inner"], p1, size1=12.4, weight1=500)
        c.pill(ax + 16.0, box_y + 98.0, box_w - 32.0, 44.0, coral["inner"], p2, size1=12.4, weight1=500)
        if idx < len(panel_a_boxes) - 1:
            c.arrow(ax + box_w + 4.0, box_y + box_h / 2.0, ax + box_w + gap_a - 4.0, box_y + box_h / 2.0)
        ax += box_w + gap_a

    # =========================================================================
    # Panel B: Focaloop stateful streaming architecture (y = 248..626)
    # =========================================================================
    c.panel_letter(34, 272, "B", size=30.0)
    c.label(
        74,
        248,
        f"Focaloop: stateful streaming engines + warm Query (8 Galaxy tools covering {insdc_cov_pct:.1f}% of INSDC runs)",
        size=15.8,
        weight=700,
        anchor="start",
    )

    b_top = 264.0
    b_h = 362.0

    # Left Block: Inputs & Automatic Routing (x = 74..422, w = 348)
    lx = 74.0
    lw = 348.0
    c.container(lx, b_top, lw, b_h, sky["outer"])
    c.label(lx + lw / 2.0, b_top + 28.0, "Inputs & Automatic Routing", size=15.5, weight=700)

    c.pill(
        90.0, 308.0, 150.0, 58.0, sky["inner"],
        "Lab Uploads", "Galaxy collections",
        size1=13.0, weight1=600, size2=11.6,
    )
    c.pill(
        256.0, 308.0, 150.0, 58.0, sky["inner"],
        "Public SRA / ENA", "Accession manifest",
        size1=13.0, weight1=600, size2=11.6,
    )
    c.pill(
        162.0, 446.0, 244.0, 62.0, cream["inner"],
        "Logan Pre-Assembled", "Unitigs/contigs (10–35× smaller)",
        size1=13.0, weight1=600, size2=11.4, weight2=500,
    )
    c.pill(
        90.0, 546.0, 316.0, 62.0, sky["inner"],
        "Raw-Read / CRAM Slice Stream", "Streams slices or full libraries",
        size1=12.8, weight1=600, size2=11.5,
    )

    c.arrow(112.0, 366.0, 112.0, 544.0, sw=2.1)
    c.arrow(324.0, 366.0, 324.0, 444.0, sw=2.1)
    c.label(333.0, 412.0, "if indexed", size=11.0, weight=600, anchor="start")

    d_fallback = (
        "M 276.0,366.0 "
        "L 276.0,394.0 "
        "Q 276.0,404.0 266.0,404.0 "
        "L 148.0,404.0 "
        "Q 138.0,404.0 138.0,414.0 "
        "L 138.0,544.0"
    )
    c.elements.append(
        f'<path d="{d_fallback}" fill="none" stroke="#000000" stroke-width="2.1" '
        f'marker-end="url(#{c.prefix}Arrow)"/>'
    )
    c.label(208.0, 395.0, "raw / unindexed", size=10.8, weight=500, anchor="middle")
    c.arrow(425.0, 445.0, 455.0, 445.0, sw=2.4)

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
    sy = 308.0
    for l1, l2 in steps:
        c.pill(
            pill_x, sy, pill_w, pill_h, sage["inner"],
            l1, l2, size1=12.6, weight1=600, size2=11.3, weight2=400,
        )
        sy += pill_h + pill_gap

    # Right Column (x = 936..1326, w = 390, y = 264..626)
    rx = 936.0
    rw = 390.0

    c.container(rx, 264.0, rw, 82.0, sage["outer"])
    c.label(
        rx + rw / 2.0, 296.0,
        "Eliminates Multi-GB BAM Scratch Disk",
        size=14.0, weight=700,
    )
    c.label(
        rx + rw / 2.0, 322.0,
        "GeneLoop caps temp splice BAMs per junction",
        size=11.8, weight=500,
    )

    c.container(rx, 360.0, rw, 112.0, peach["outer"])
    c.label(rx + rw / 2.0, 387.0, "Depth-Aware Wave Stopping", size=14.8, weight=700)
    c.pill(
        rx + 18.0, 401.0, rw - 36.0, 54.0, peach["inner"],
        "Early stop where library depth permits",
        "Otherwise stream next wave in memory",
        size1=12.4, weight1=600, size2=11.3,
    )

    d_bracket = (
        "M 860.0,458.0 "
        "L 877.0,458.0 "
        "Q 885.0,458.0 885.0,466.0 "
        "L 885.0,512.0 "
        "Q 885.0,520.0 877.0,520.0 "
        "L 860.0,520.0"
    )
    c.elements.append(f'<path d="{d_bracket}" fill="none" stroke="#000000" stroke-width="2.2"/>')
    c.s_curve_h(885.0, 489.0, 934.0, 446.0, sw=2.3)
    c.arrow(936.0, 396.0, 862.0, 396.0, sw=2.3)

    c.container(rx, 488.0, rw, 138.0, cream["outer"])
    c.label(rx + rw / 2.0, 514.0, "Standard Outputs + Focaloop Query", size=14.6, weight=700)
    c.pill(
        rx + 18.0, 526.0, rw - 36.0, 40.0, cream["inner"],
        "DE, VCF, GFF3, scaffolds, peaks, or MAGs",
        size1=12.2, weight1=500,
    )
    c.pill(
        rx + 18.0, 575.0, rw - 36.0, 40.0, cream["inner"],
        "0 B warm queries + sample holdout ledger",
        size1=11.9, weight1=500,
    )
    c.arrow(860.0, 582.0, 934.0, 582.0, sw=2.3)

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
