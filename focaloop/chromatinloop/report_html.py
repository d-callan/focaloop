"""Self-contained HTML + inline SVG report renderer for Focaloop ChromatinLoop (1D & 3D modes)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..reports import _BASE_CSS, _esc, _fmt_int_commas, _fmt_num, _pretty_stop_reason, _svg_volcano


def _svg_frag_hist(frag_hist: dict[int, int]) -> str:
    pts_raw = sorted((int(k), int(v)) for k, v in frag_hist.items() if 10 <= int(k) <= 700 and int(v) > 0)
    if not pts_raw:
        return "<p>Single-end library or no paired fragment insert distribution recorded.</p>"
    w, h = 500, 210
    pad_l, pad_r, pad_t, pad_b = 48, 18, 18, 34
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    bins = np.zeros(70, dtype=np.float64)
    for ln, cnt in pts_raw:
        b = min(69, ln // 10)
        bins[b] += cnt
    tot = max(1.0, float(bins.sum()))
    yvals = 100.0 * bins / tot
    ymax = max(float(yvals.max()) * 1.12, 1.0)
    poly = " ".join(
        f"{pad_l + (i / 69.0) * pw:.1f},{pad_t + ph - (yvals[i] / ymax) * ph:.1f}"
        for i in range(70)
    )
    x_nfr = pad_l + (12.0 / 69.0) * pw
    return f"""
    <svg viewBox="0 0 {w} {h}" width="100%" height="{h}" role="img" aria-label="Fragment length distribution">
      <rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>
      <line x1="{x_nfr:.1f}" y1="{pad_t}" x2="{x_nfr:.1f}" y2="{pad_t + ph}" stroke="#0f766e" stroke-dasharray="4,3"/>
      <text x="{x_nfr + 4:.1f}" y="{pad_t + 13}" font-size="10" fill="#0f766e">NFR (&lt;120 bp)</text>
      <polyline fill="none" stroke="#1d4ed8" stroke-width="2.2" points="{poly}"/>
      <text x="{pad_l + pw / 2:.1f}" y="{h - 6}" text-anchor="middle" font-size="11" fill="#334155">Fragment Length (0 to 700 bp, 10-bp bins)</text>
      <text x="14" y="{pad_t + ph / 2:.1f}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 14 {pad_t + ph / 2:.1f})">% of Fragments</text>
    </svg>
    """


def _svg_wave_frip(telemetry: list[dict[str, Any]]) -> str:
    if not telemetry:
        return "<p>Single-wave execution completed.</p>"
    w, h = 500, 210
    pad_l, pad_r, pad_t, pad_b = 48, 18, 18, 34
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    xs = [float(t.get("pct_streamed", 100.0)) for t in telemetry]
    ys = [float(t.get("mean_frip", t.get("jaccard", 0.0)) or 0.0) for t in telemetry]
    jacc = [float(t.get("jaccard", 0.0) or 0.0) for t in telemetry]
    xmax = max(max(xs), 1.0) * 1.05
    ymax = max(max(ys + jacc + [0.5]), 0.1) * 1.1

    def px(x: float) -> float:
        return pad_l + (x / xmax) * pw

    def py(y: float) -> float:
        return pad_t + ph - (min(max(y, 0.0), ymax) / ymax) * ph

    pts_f = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, ys))
    pts_j = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, jacc))
    dots_f = "".join(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="3.5" fill="#0f766e"/>' for x, y in zip(xs, ys))
    return f"""
    <svg viewBox="0 0 {w} {h}" width="100%" height="{h}" role="img" aria-label="ChromatinLoop wave convergence">
      <rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>
      <polyline fill="none" stroke="#0f766e" stroke-width="2.2" points="{pts_f}"/>
      <polyline fill="none" stroke="#b45309" stroke-width="2.0" stroke-dasharray="3,2" points="{pts_j}"/>
      {dots_f}
      <text x="{pad_l + pw / 2:.1f}" y="{h - 6}" text-anchor="middle" font-size="11" fill="#334155">% of Read Stream Processed</text>
      <rect x="{pad_l + 8}" y="{pad_t + 6}" width="10" height="3" fill="#0f766e"/>
      <text x="{pad_l + 22}" y="{pad_t + 10}" font-size="10.5" fill="#0f172a">Mean FRiP</text>
      <rect x="{pad_l + 8}" y="{pad_t + 20}" width="10" height="3" fill="#b45309"/>
      <text x="{pad_l + 22}" y="{pad_t + 24}" font-size="10.5" fill="#0f172a">Peak Set Jaccard</text>
    </svg>
    """


def render_chromatinloop_report(
    out_path: str | Path,
    *,
    assay: str,
    summary: dict[str, Any],
    sample_rows: list[dict[str, Any]],
    de_df: pd.DataFrame | None = None,
    frag_hist: dict[int, int] | None = None,
    corr_df: pd.DataFrame | None = None,
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    assay_upper = {"atac": "ATAC-seq", "chip": "ChIP-seq", "cutandrun": "CUT&RUN / CUT&Tag", "hic": "3D Hi-C / Capture Hi-C"}.get(assay, assay.upper())
    stop_pretty = _pretty_stop_reason(summary.get("stop_reason"))
    aln_str = str(summary.get("aligner") or "unknown")
    aln_ver = str(summary.get("aligner_version") or "").strip()
    aln_disp = f"{aln_str} ({aln_ver})" if (aln_ver and aln_ver not in ("none", "unknown")) else aln_str

    if assay == "hic":
        tot_p = int(summary.get("total_pairs", 0))
        val_p = int(summary.get("dedup_valid_pairs", 0))
        cis_p = int(summary.get("cis_pairs", 0))
        cis_pct = (100.0 * cis_p / max(1, val_p)) if val_p > 0 else 0.0
        cs = summary.get("cool_stats", {}).get("cool", {})
        res_rows = []
        for r in summary.get("cool_stats", {}).get("mcool_resolutions", []) or [cs]:
            if not r:
                continue
            res_rows.append(
                f"<tr><td class='num'>{_fmt_int_commas(r.get('bin_size'))} bp</td>"
                f"<td class='num'>{_fmt_int_commas(r.get('nbins'))}</td>"
                f"<td class='num'>{_fmt_int_commas(r.get('nnz'))}</td>"
                f"<td class='num'>{_fmt_int_commas(r.get('sum'))}</td>"
                f"<td class='num'>{_fmt_int_commas(r.get('balanced_bins'))}</td></tr>"
            )
        doc = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>Focaloop ChromatinLoop Report — {_esc(assay_upper)}</title>{_BASE_CSS}</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>Focaloop ChromatinLoop — Zero-BAM 3D Contact Architecture Report</h1>
    <p>Assay: <strong>{_esc(assay_upper)}</strong> · Chemistry: <code>{_esc(summary.get('chemistry'))}</code> · Aligner: <code>{_esc(aln_disp)}</code> · Intermediate BAMs: <code>0 B</code></p>
  </div>
  <div class="kpis">
    <div class="kpi"><div class="label">Valid Dedup Pairs</div><div class="val">{val_p:,}</div><div class="sub">From {tot_p:,} streamed pairs (dup {100.0 * float(summary.get('dup_rate', 0.0)):.1f}%)</div></div>
    <div class="kpi"><div class="label">Cis Contact Rate</div><div class="val">{cis_pct:.1f}%</div><div class="sub">{cis_p:,} cis / {int(summary.get('trans_pairs', 0)):,} trans</div></div>
    <div class="kpi"><div class="label">Balanced Cooler</div><div class="val">{_fmt_int_commas(cs.get('bin_size'))} bp</div><div class="sub">{_fmt_int_commas(cs.get('nnz'))} non-zero pixels (ICE balanced)</div></div>
    <div class="kpi"><div class="label">Intermediate BAMs</div><div class="val">0 B</div><div class="sub">Direct SAM to C99 5-prime walk &amp; SplitMix64 dedup</div></div>
    <div class="kpi"><div class="label">Loop Stopping</div><div class="val val-sm">{_esc(stop_pretty)}</div><div class="sub">{int(summary.get('waves', 1))} wave(s) · {float(summary.get('wall_seconds', 0.0)):.1f}s</div></div>
  </div>
  <div class="section">
    <h2>Multi-Resolution ICE-Balanced Contact Matrices (.cool / .mcool)</h2>
    <table>
      <thead><tr><th class="num">Resolution</th><th class="num">Total Bins</th><th class="num">Non-Zero Pixels</th><th class="num">Contact Sum</th><th class="num">ICE Balanced Bins</th></tr></thead>
      <tbody>{''.join(res_rows)}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
        out.write_text(doc, encoding="utf-8")
        return out

    n_cons = int(summary.get("n_consensus_peaks", 0))
    n_dar = int(summary.get("n_dar_fdr05", 0))
    mean_frip = float(summary.get("mean_frip", 0.0))
    mean_tsse = float(summary.get("mean_tss_enrichment", 0.0))
    peak_set_kind = str(
        summary.get("peak_set_kind")
        or ("single_sample_peaks" if int(summary.get("n_samples", 0)) == 1 else "replicate_consensus_peaks")
    )
    is_single_peak_set = peak_set_kind == "single_sample_peaks"
    peak_kpi_label = "Single-Sample Peaks" if is_single_peak_set else "Consensus Peaks"
    peak_table_heading = (
        "Top Single-Sample / Differential Chromatin Peaks"
        if is_single_peak_set
        else "Top Consensus / Differential Chromatin Peaks"
    )
    contrast_str = str(
        summary.get("contrast_pretty")
        or ("Single-sample peak profiling" if is_single_peak_set else "Single-group consensus peak profiling")
    )
    diff_method = str(summary.get("diff_method") or ("PyDESeq2" if summary.get("contrast") else "None"))
    sf_mode = str(summary.get("size_factor_mode") or summary.get("normalization") or "auto")
    holdout_kind = str(summary.get("holdout_kind") or "technical_split")
    pct_used = summary.get("effective_archive_pct")

    if diff_method == "descriptive_lfc_no_replicates":
        dar_val_html = "Descriptive"
        diff_sub_html = "Descriptive log2FC only (&lt;2 replicates/arm)"
    elif diff_method != "None":
        dar_val_html = f"{n_dar:,}"
        diff_sub_html = f"{_esc(diff_method)} FDR &lt; 0.05 ({_esc(sf_mode)})"
    else:
        dar_val_html = "0"
        diff_sub_html = "Single-group cohort"

    small_n_banner = ""
    if diff_method == "descriptive_lfc_no_replicates":
        small_n_banner = (
            '<div class="section"><h2>Statistical Notice — Descriptive Fold Change Only</h2>'
            "<p>At least one contrast arm has fewer than 2 biological replicates. "
            "Inferential p-values and adjusted p-values are set to NaN to prevent false-positive differential calls.</p></div>"
        )

    s_rows_html = []
    for r in sample_rows:
        s_rows_html.append(
            f"<tr><td><strong>{_esc(r.get('sample_id'))}</strong></td>"
            f"<td><span class='badge b-blue'>{_esc(r.get('condition'))}</span></td>"
            f"<td class='num'>{_fmt_int_commas(r.get('dedup_fragments'))}</td>"
            f"<td class='num'>{100.0 * float(r.get('dup_rate', 0.0)):.1f}%</td>"
            f"<td class='num'>{100.0 * float(r.get('mt_fraction', 0.0)):.1f}%</td>"
            f"<td class='num'>{_fmt_num(r.get('median_fragment_length'), 0)} bp</td>"
            f"<td class='num'>{_fmt_int_commas(r.get('called_peaks'))}</td>"
            f"<td class='num'>{100.0 * float(r.get('frip', 0.0)):.1f}%</td>"
            f"<td class='num'>{_fmt_num(r.get('tss_enrichment'), 2) if float(r.get('tss_enrichment', 0.0)) > 0 else '—'}</td></tr>"
        )

    top_html = []
    if de_df is not None and not de_df.empty:
        for _, row in de_df.head(25).iterrows():
            top_html.append(
                f"<tr><td><code>{_esc(row.get('peak_id'))}</code></td>"
                f"<td>{_esc(row.get('chrom'))}:{int(row.get('start', 0)):,}-{int(row.get('end', 0)):,}</td>"
                f"<td>{_esc(row.get('nearest_gene') or '—')}</td>"
                f"<td class='num'>{_fmt_num(row.get('baseMean'), 1)}</td>"
                f"<td class='num'><strong>{_fmt_num(row.get('log2FoldChange'), 3)}</strong></td>"
                f"<td class='num'>{_fmt_num(row.get('padj'), 3)}</td>"
                f"<td class='num'>{_fmt_num(row.get('mean_cpm_a'), 1)}</td>"
                f"<td class='num'>{_fmt_num(row.get('mean_cpm_b'), 1)}</td></tr>"
            )

    corr_html = ""
    if corr_df is not None and not corr_df.empty and len(corr_df) >= 2:
        hdrs = "".join(f"<th class='num'>{_esc(c)}</th>" for c in corr_df.columns)
        b_rows = []
        for idx_lbl, rvals in corr_df.iterrows():
            tds = "".join(f"<td class='num'>{float(v):.3f}</td>" for v in rvals.to_numpy())
            b_rows.append(f"<tr><td><strong>{_esc(idx_lbl)}</strong></td>{tds}</tr>")
        corr_html = f"""
  <div class="section">
    <h2>Sample Correlation on Peaks (Spearman r)</h2>
    <table><thead><tr><th>Sample</th>{hdrs}</tr></thead><tbody>{''.join(b_rows)}</tbody></table>
  </div>"""

    volc_or_conv = (
        _svg_volcano(de_df)
        if (de_df is not None and not de_df.empty and de_df["padj"].notna().any())
        else _svg_wave_frip(summary.get("telemetry", []))
    )

    stream_sub = f"{int(summary.get('waves', 1))} wave(s)"
    if pct_used is not None:
        stream_sub += f" · {float(pct_used):.1f}% read"
    stream_sub += f" · {float(summary.get('wall_seconds', 0.0)):.1f}s"

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>Focaloop ChromatinLoop Report — {_esc(assay_upper)}</title>{_BASE_CSS}</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>Focaloop ChromatinLoop — Adaptive Zero-BAM Chromatin Profiling Report</h1>
    <p>Assay: <strong>{_esc(assay_upper)}</strong> · Contrast: <strong>{_esc(contrast_str)}</strong> · Aligner: <code>{_esc(aln_disp)}</code> · Normalization: <code>{_esc(summary.get('normalization'))}</code> (size-factor mode: <code>{_esc(sf_mode)}</code>) · Holdout: <code>{_esc(holdout_kind)}</code> · Peak set: <code>{_esc(peak_set_kind)}</code></p>
  </div>
  <div class="kpis">
    <div class="kpi"><div class="label">{_esc(peak_kpi_label)}</div><div class="val">{n_cons:,}</div><div class="sub">{'broadPeak domains' if summary.get('broad_domains') else 'narrowPeak summits'} (FDR &le; {float(summary.get('qval', 0.05)):.2g})</div></div>
    <div class="kpi"><div class="label">Differential Peaks</div><div class="val">{dar_val_html}</div><div class="sub">{diff_sub_html}</div></div>
    <div class="kpi"><div class="label">Mean FRiP</div><div class="val">{100.0 * mean_frip:.1f}%</div><div class="sub">{'Mean TSSE: ' + f'{mean_tsse:.2f}' if mean_tsse > 0 else 'In-peak fragment enrichment'}</div></div>
    <div class="kpi"><div class="label">Intermediate BAMs</div><div class="val">0 B</div><div class="sub">Streaming C99 RLE pileup &amp; SplitMix64 dedup</div></div>
    <div class="kpi"><div class="label">Loop Stopping</div><div class="val val-sm">{_esc(stop_pretty)}</div><div class="sub">{stream_sub}</div></div>
  </div>
  {small_n_banner}
  <div class="section">
    <h2>Per-Sample Chromatin Quality &amp; Fragment Telemetry</h2>
    <table>
      <thead><tr><th>Sample</th><th>Group</th><th class="num">Dedup Fragments</th><th class="num">Dup Rate</th><th class="num">% Organelle</th><th class="num">Median Insert</th><th class="num">Sample Peaks</th><th class="num">FRiP</th><th class="num">TSSE</th></tr></thead>
      <tbody>{''.join(s_rows_html)}</tbody>
    </table>
  </div>

  <div class="section">
    <h2>Fragment Physics &amp; Differential Chromatin Landscape</h2>
    <div class="grid2">
      <div>{_svg_frag_hist(frag_hist or {})}</div>
      <div>{volc_or_conv}</div>
    </div>
  </div>
  {corr_html}
  <div class="section">
    <h2>{_esc(peak_table_heading)}</h2>
    <table>
      <thead><tr><th>Peak ID</th><th>Coordinates</th><th>Nearest Gene</th><th class="num">baseMean</th><th class="num">log2FC</th><th class="num">padj</th><th class="num">Mean CPM (A)</th><th class="num">Mean CPM (B)</th></tr></thead>
      <tbody>{''.join(top_html) or '<tr><td colspan="8">No peaks called at current threshold.</td></tr>'}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
    out.write_text(doc, encoding="utf-8")
    return out
