"""HTML report post-processing for PanExpr and ExpressionLoop."""

from __future__ import annotations

import html
from pathlib import Path
import re
from typing import Any


def postprocess_panexpr_report_html(report_path: str | Path, loop_summary: dict[str, Any]) -> None:
    """Refine stop-reason labels, reading-budget-cap notices, biological holdout notices, and Logan labels."""
    rp = Path(report_path)
    if not rp.is_file():
        return
    raw_html = rp.read_text(encoding="utf-8")
    head_part, sep, body_part = raw_html.partition("</head>")
    if not sep:
        body_part = raw_html
        head_part = ""

    stop_raw = str(loop_summary.get("stop_reason") or "")
    stop_low = stop_raw.lower()
    is_logan = str(loop_summary.get("source_mode") or "") == "logan_unitigs"
    converged = bool(loop_summary.get("converged", False))
    floors_met = bool(loop_summary.get("floors_met", True))

    if stop_low == "converged_at_exhaustion":
        body_part = body_part.replace(
            '<div class="label">Loop Stopping</div><div class="val val-sm">Converged</div>',
            '<div class="label">Loop Stopping</div><div class="val val-sm">Converged at full archive</div>',
            1,
        )
    elif stop_low == "converged_at_budget_cap":
        body_part = body_part.replace(
            '<div class="label">Loop Stopping</div><div class="val val-sm">Converged</div>',
            '<div class="label">Loop Stopping</div><div class="val val-sm">Stopped at budget cap</div>',
            1,
        )
    elif stop_low == "budget_cap_reached":
        body_part = body_part.replace(
            '<div class="label">Loop Stopping</div><div class="val val-sm">Budget cap reached</div>',
            '<div class="label">Loop Stopping</div><div class="val val-sm">Reached reading budget cap</div>',
            1,
        )

    if is_logan:
        wire_x = float(loop_summary.get("wire_reduction_x", 1.0) or 1.0)
        unitig_mb = float(loop_summary.get("bytes_streamed_total", 0)) / 1e6
        raw_mb = float(loop_summary.get("total_archive_bytes", 0)) / 1e6
        body_part = re.sub(
            r'<div class="kpi"><div class="label">Archive Streamed</div>.*?</div></div>',
            (
                f'<div class="kpi"><div class="label">Logan Unitigs</div>'
                f'<div class="val">100.00%</div>'
                f'<div class="sub">100% of Logan unitigs streamed ({unitig_mb:.1f} MB unitigs vs {raw_mb:.1f} MB raw FASTQ, {wire_x:.1f}x compression)</div></div>'
            ),
            body_part,
            count=1,
        )
        body_part = body_part.replace('<th class="num">% Skipped</th>', '<th class="num">Unitigs Skipped</th>', 1)

    banners: list[str] = []
    holdout_kind = str(loop_summary.get("holdout_kind") or "").strip().lower()
    holdout_samples = [str(s) for s in (loop_summary.get("holdout_samples") or []) if str(s)]
    discovery_samples = [str(s) for s in (loop_summary.get("discovery_samples") or []) if str(s)]
    if holdout_kind == "biological_sample" and holdout_samples:
        hold_esc = ", ".join(html.escape(s) for s in holdout_samples)
        disc_esc = ", ".join(html.escape(s) for s in discovery_samples)
        banners.append(
            '  <div class="section">'
            '<p><span class="badge b-amber">Biological Holdout Partition Active</span> '
            f'Reserved {len(holdout_samples)} biological replicate(s) exclusively for independent follow-up Query confirmation '
            f'(excluded from primary DE: <code>{hold_esc}</code>). '
            f'Primary differential expression used {len(discovery_samples)} discovery sample(s) '
            f'(<code>{disc_esc}</code>).</p>'
            '</div>\n'
        )

    if not is_logan:
        pct_s = float(loop_summary.get("pct_archive_streamed", 0.0))
        if stop_low in ("budget_cap_reached", "converged_at_budget_cap", "max_bytes_pct_cap"):
            banners.append(
                '  <div class="section">'
                '<p><span class="badge b-amber">Reading Budget Cap Notice</span> '
                f'Streaming stopped at {pct_s:.2f}% of the archive ({html.escape(stop_raw)}) because the reading budget cap was reached. '
                'Low-abundance transcripts may have reduced statistical power — increase max_byte_fraction if deeper sensitivity is needed.</p>'
                '</div>\n'
            )
        elif not converged and not floors_met and stop_low not in ("archive_exhausted", "converged_at_exhaustion"):
            banners.append(
                '  <div class="section">'
                '<p><span class="badge b-amber">Depth Floors Not Met Notice</span> '
                f'Streaming stopped at {pct_s:.2f}% of the archive ({html.escape(stop_raw)}) before per-sample mapped-depth floors were met. '
                'Low-abundance transcripts may have reduced statistical power — increase max_iterations or max_byte_fraction if deeper sensitivity is needed.</p>'
                '</div>\n'
            )

    if banners:
        body_part = body_part.replace('  <div class="kpis">', "".join(banners) + '  <div class="kpis">', 1)

    rp.write_text(head_part + sep + body_part, encoding="utf-8")
