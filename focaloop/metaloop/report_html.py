"""Self-contained interactive HTML report renderer for Focaloop MetaLoop."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd


def _esc(val: Any) -> str:
    return html.escape(str(val))


def _df_to_html_table(df: pd.DataFrame | None, max_rows: int = 25) -> str:
    if df is None or df.empty:
        return "<p class='muted'>No records generated for this section.</p>"
    sub = df.head(max_rows)
    ths = "".join(f"<th>{_esc(c)}</th>" for c in sub.columns)
    trs: list[str] = []
    for _, row in sub.iterrows():
        tds = []
        for v in row:
            if isinstance(v, float):
                s = f"{v:.4g}"
            else:
                s = str(v)
            if len(s) > 72:
                s = s[:69] + "..."
            tds.append(f"<td>{_esc(s)}</td>")
        trs.append(f"<tr>{''.join(tds)}</tr>")
    more = f"<p class='muted'>Showing top {len(sub)} of {len(df)} rows.</p>" if len(df) > max_rows else ""
    return f"<div class='tbl-wrap'><table><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>{more}"


def _render_top_taxa_svg(abund_df: pd.DataFrame | None, tax_df: pd.DataFrame | None) -> str:
    if abund_df is None or abund_df.empty:
        return ""
    mat = abund_df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    col_sums = mat.sum(axis=0).replace(0.0, 1.0)
    rel = mat.div(col_sums, axis=1) * 100.0

    if tax_df is not None and not tax_df.empty:
        rank_c = next((c for c in ("Genus", "Family", "Phylum") if c in tax_df.columns), None)
        if rank_c:
            labels = []
            for fid in rel.index:
                val = str(tax_df.loc[fid, rank_c]).strip() if fid in tax_df.index else ""
                labels.append(val if val else str(fid)[:24])
            rel = rel.copy()
            rel.index = labels
            rel = rel.groupby(rel.index).sum()

    means = rel.mean(axis=1).sort_values(ascending=False).head(10)
    if means.empty:
        return ""
    max_v = max(float(means.max()), 1.0)
    bars: list[str] = []
    h = 44 + 28 * len(means)
    for i, (lbl, val) in enumerate(means.items()):
        y = 28 + i * 28
        w = int(380.0 * float(val) / max_v)
        bars.append(
            f"<text x='185' y='{y+14}' text-anchor='end' font-size='12' fill='#1e293b'>{_esc(str(lbl)[:26])}</text>"
            f"<rect x='195' y='{y}' width='{max(2, w)}' height='18' rx='3' fill='#0f766e'/>"
            f"<text x='{202 + max(2, w)}' y='{y+14}' font-size='11' fill='#334155'>{float(val):.1f}%</text>"
        )
    return (
        f"<svg viewBox='0 0 660 {h}' width='100%' style='max-width:680px'>"
        f"<text x='195' y='16' font-size='12' font-weight='600' fill='#0f172a'>Mean Relative Abundance Across Samples (%)</text>"
        f"{''.join(bars)}</svg>"
    )


def render_metaloop_report(
    out_html: str | Path,
    *,
    summary: dict[str, Any],
    sensor_info: dict[str, Any] | None = None,
    abund_df: pd.DataFrame | None = None,
    tax_df: pd.DataFrame | None = None,
    alpha_df: pd.DataFrame | None = None,
    assoc_df: pd.DataFrame | None = None,
    pathway_df: pd.DataFrame | None = None,
    amr_df: pd.DataFrame | None = None,
    strain_df: pd.DataFrame | None = None,
    mag_df: pd.DataFrame | None = None,
    quast_df: pd.DataFrame | None = None,
    wave_df: pd.DataFrame | None = None,
) -> Path:
    out_p = Path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    mode = str(summary.get("effective_mode", "auto")).upper()
    n_s = int(summary.get("n_samples", 0))
    n_f = int(summary.get("n_features", 0))
    wall_s = float(summary.get("wall_seconds", 0.0))
    db_tier = str(summary.get("db_tier", "bundled_compact"))
    stop_reason = str(summary.get("stop_reason", "full_stream"))
    waves_exec = int(summary.get("waves_executed", 1))
    pct_streamed = float(summary.get("pct_streamed", 100.0))
    holdout_kind = str(summary.get("holdout_kind", "technical_split"))

    cards = [
        ("Active Engine Mode", mode),
        ("Samples Processed", f"{n_s:,}"),
        ("Features / Taxa / MAGs", f"{n_f:,}"),
        ("Intermediate BAMs", "0 B (Zero-BAM)"),
        ("Reference Tier", db_tier),
        ("Holdout Partition", holdout_kind),
        ("Waves Executed", f"{waves_exec}"),
        ("Streamed (%)", f"{pct_streamed:.1f}%"),
        ("Stop Reason", stop_reason),
        ("Wall Time", f"{wall_s:.2f} s"),
    ]
    card_html = "".join(
        f"<div class='card'><div class='k'>{_esc(k)}</div><div class='v'>{_esc(v)}</div></div>"
        for k, v in cards
    )

    compact_notice = ""
    if "bundled_compact" in db_tier or "compact_" in db_tier:
        compact_notice = (
            "<section><h2>Compact Reference Catalog Notice</h2>"
            f"<p class='muted'>This analysis used a compact bundled reference catalog ({_esc(db_tier)}). "
            "Supply an explicit database or mount CVMFS for comprehensive production taxonomy and resistome breadth.</p></section>"
        )

    holdout_sids = list(summary.get("holdout_sample_ids") or [])
    n_disc_s = int(summary.get("n_discovery_samples", n_s))
    holdout_notice = ""
    if holdout_sids:
        sids_joined = ", ".join(_esc(str(x)) for x in holdout_sids)
        holdout_notice = (
            "<section><h2>Biological Holdout Sample Partition Disclosure</h2>"
            f"<p>Primary multivariable association modeling used <b>{n_disc_s}</b> discovery samples while reserving "
            f"<b>{len(holdout_sids)}</b> held-out biological samples for independent confirmation: "
            f"<b>{sids_joined}</b>. Abundance, taxonomy, and diversity tables include all {n_s} samples.</p></section>"
        )

    warn_items = list(summary.get("warnings") or [])
    warn_notice = ""
    if warn_items:
        w_li = "".join(f"<li>{_esc(w)}</li>" for w in warn_items)
        warn_notice = f"<section><h2>Run Warnings and Diagnostics</h2><ul>{w_li}</ul></section>"

    sensor_block = ""
    if sensor_info:
        s_items = "".join(f"<li><b>{_esc(k)}:</b> {_esc(v)}</li>" for k, v in sensor_info.items())
        sensor_block = f"<section><h2>Wave-0 Modality and Chemistry Sensor</h2><ul>{s_items}</ul></section>"

    svg_taxa = _render_top_taxa_svg(abund_df, tax_df)

    sections: list[str] = []
    if wave_df is not None and not wave_df.empty:
        sections.append(
            f"<section><h2>Adaptive Wave Saturation Telemetry</h2>{_df_to_html_table(wave_df)}</section>"
        )
    if svg_taxa:
        sections.append(f"<section><h2>Community Taxonomic Profile</h2>{svg_taxa}</section>")
    if alpha_df is not None and not alpha_df.empty:
        sections.append(f"<section><h2>Alpha Diversity Summary</h2>{_df_to_html_table(alpha_df)}</section>")
    if assoc_df is not None and not assoc_df.empty:
        sections.append(
            "<section><h2>Multivariable Differential Association (MaAsLin3-like OLS and Logistic Model)</h2>"
            f"{_df_to_html_table(assoc_df)}</section>"
        )
    if pathway_df is not None and not pathway_df.empty:
        sections.append(
            "<section><h2>Conserved Marker-Gene Category Abundance (CPM)</h2>"
            f"{_df_to_html_table(pathway_df)}</section>"
        )
    if amr_df is not None and not amr_df.empty:
        sections.append(
            "<section><h2>Antimicrobial Resistance and Virulence Hits (Single-Best-Allele ARO Harmonization)</h2>"
            f"{_df_to_html_table(amr_df)}</section>"
        )
    if strain_df is not None and not strain_df.empty:
        sections.append(
            "<section><h2>Within-Species Shared-Strain Events (SameStr-style Core-Marker Pileup)</h2>"
            f"{_df_to_html_table(strain_df)}</section>"
        )
    if quast_df is not None and not quast_df.empty:
        sections.append(
            f"<section><h2>Metagenomic Assembly Contig QC Metrics (QUAST-style)</h2>{_df_to_html_table(quast_df)}</section>"
        )
    if mag_df is not None and not mag_df.empty:
        sections.append(
            "<section><h2>Consensus Refined MAG Quality, Taxonomy, and CoverM-style Abundance</h2>"
            f"{_df_to_html_table(mag_df)}</section>"
        )

    footer_txt = (
        f"Focaloop MetaLoop unified streaming microbiome engine | active mode: {_esc(mode)} | "
        f"reference tier: {_esc(db_tier)} | streamed: {pct_streamed:.1f}% ({_esc(stop_reason)})"
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Focaloop MetaLoop Report</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }}
header {{ background: linear-gradient(135deg, #0f766e, #115e59); color: #fff; padding: 24px 32px; }}
header h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
header p {{ margin: 0; opacity: 0.9; font-size: 13px; }}
main {{ max-width: 1180px; margin: 20px auto; padding: 0 24px 40px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 22px; }}
.card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
.card .k {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: #64748b; }}
.card .v {{ font-size: 18px; font-weight: 700; margin-top: 4px; color: #0f172a; }}
section {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 18px 20px; margin-bottom: 18px; }}
h2 {{ margin: 0 0 12px 0; font-size: 16px; color: #0f172a; }}
.tbl-wrap {{ overflow-x: auto; }}
table {{ border-collapse: collapse; width: 100%; font-size: 12px; }}
th, td {{ border-bottom: 1px solid #e2e8f0; padding: 7px 10px; text-align: left; white-space: nowrap; }}
th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
.muted {{ color: #64748b; font-size: 12px; }}
footer {{ font-size: 11px; color: #64748b; margin-top: 24px; }}
</style>
</head>
<body>
<header>
  <h1>Focaloop MetaLoop Report</h1>
  <p>Unified Streaming Amplicon, Shotgun Metagenomics, and Metagenome-Assembled Genome Engine</p>
</header>
<main>
  <div class="grid">{card_html}</div>
  {holdout_notice}
  {warn_notice}
  {compact_notice}
  {sensor_block}
  {''.join(sections)}
  <footer>{footer_txt}</footer>
</main>
</body>
</html>
"""
    out_p.write_text(doc, encoding="utf-8")
    return out_p
