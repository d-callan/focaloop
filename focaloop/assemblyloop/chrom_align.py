"""Chromosome-to-chromosome reference alignability engine for `focaloop.assemblyloop`.

Aligns assembly scaffolds against a chromosome-scale or draft reference genome using
`FastGA` (with automatic `minimap2` fallback), selects a primary non-overlapping
query alignment chain, computes exact interval-union coverage on both reference
chromosomes and assembly scaffolds, evaluates gap-compressed and BLAST sequence
identity, empirical alignment QV, NGA50/NGA90/LGA50, Spearman syntenic collinearity,
intra-scaffold inversions, scaffold chromosomal purity, inter-chromosomal chimeras,
and renders a self-contained vector SVG Oxford synteny dotplot.
"""

from __future__ import annotations

import csv
import gzip
import html
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

from scipy import stats as sp_stats


_CIGAR_OP_RE = re.compile(r"(\d+)([MIDNSHP=X])")

CHROM_ALIGN_COLUMNS = (
    "ref_chrom",
    "ref_length_bp",
    "primary_asm_scaffold",
    "primary_asm_scaffold_bp",
    "dominant_strand",
    "scaffolds_ge5pct",
    "ref_aligned_bp",
    "ref_aligned_pct",
    "primary_scaffold_ref_pct",
    "gap_compressed_identity_pct",
    "blast_identity_pct",
    "chr_nga50_bp",
    "collinearity_spearman_rho",
    "inversions_ge10kb",
    "inverted_bp",
    "reliability_tier",
    "minimap2_preset",
)


def _is_gzip_file(path: Path) -> bool:
    with open(path, "rb") as fh:
        return fh.read(2) == b"\x1f\x8b"


def _scan_fasta_lengths(path: Path) -> list[tuple[str, int]]:
    """Stream FASTA(.gz) headers and sequence lengths without holding full sequences in memory."""
    opener = gzip.open if _is_gzip_file(path) else open
    records: list[tuple[str, int]] = []
    cur_id: str | None = None
    cur_len = 0
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    records.append((cur_id, cur_len))
                header = line[1:].strip()
                cur_id = header.lstrip(">").split()[0] if header else f"seq_{len(records) + 1}"
                cur_len = 0
            else:
                cur_len += len(line)
    if cur_id is not None:
        records.append((cur_id, cur_len))
    return records


def _stage_fasta_input(src: Path, work_dir: Path, stem: str) -> Path:
    """Stage `.fa` or `.fa.gz` link/copy so tools like `FastGA` see a valid FASTA extension on `.dat` inputs."""
    is_gz = _is_gzip_file(src)
    ext = ".fa.gz" if is_gz else ".fa"
    dst = work_dir / f"{stem}{ext}"
    resolved = src.resolve()
    try:
        dst.symlink_to(resolved)
    except OSError:
        shutil.copy2(resolved, dst)
    return dst


def _find_fastga_binary() -> Path | None:
    """Locate `FastGA` from environment overrides, `PATH`, or workspace-relative `scratch_work/src/FastGA`."""
    env_bin = os.environ.get("FASTGA_BIN", "").strip()
    if env_bin:
        cand = Path(env_bin)
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    env_dir = os.environ.get("FOCALOOP_FASTGA_DIR", "").strip()
    if env_dir:
        cand = Path(env_dir) / "FastGA"
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    on_path = shutil.which("FastGA")
    if on_path:
        return Path(on_path)
    for anc in Path(__file__).resolve().parents:
        for rel in (
            Path("scratch_work") / "src" / "FastGA" / "FastGA",
            Path("FastGA") / "FastGA",
        ):
            cand = anc / rel
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
    return None


def _parse_cigar_stats(cg: str) -> tuple[int, int, int, int, int]:
    """Return `(eq_bp, x_bp, ins_bp, del_bp, indel_events)` from an extended PAF `cg:Z:` string."""
    eq_bp = 0
    x_bp = 0
    ins_bp = 0
    del_bp = 0
    indel_events = 0
    for count_s, op in _CIGAR_OP_RE.findall(cg):
        n = int(count_s)
        if op == "=":
            eq_bp += n
        elif op == "X":
            x_bp += n
        elif op == "I":
            ins_bp += n
            indel_events += 1
        elif op == "D":
            del_bp += n
            indel_events += 1
    return eq_bp, x_bp, ins_bp, del_bp, indel_events


def _clean_seq_name(raw: str, known: dict[str, int]) -> str:
    if raw in known:
        return raw
    stripped = raw.lstrip(">").split()[0] if raw.strip() else raw
    if stripped in known:
        return stripped
    return stripped


def _parse_paf_lines(
    paf_text: str,
    asm_lens: dict[str, int],
    ref_lens: dict[str, int],
) -> list[dict[str, Any]]:
    """Parse PAF lines into normalized alignment dictionaries (`q*` = assembly, `t*` = reference)."""
    blocks: list[dict[str, Any]] = []
    for raw_line in paf_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        try:
            qname_raw = cols[0]
            qlen = int(cols[1])
            qstart = int(cols[2])
            qend = int(cols[3])
            strand = cols[4]
            tname_raw = cols[5]
            tlen = int(cols[6])
            tstart = int(cols[7])
            tend = int(cols[8])
            matches = int(cols[9])
            blen = int(cols[10])
            mapq = int(cols[11])
        except ValueError:
            continue

        if strand not in ("+", "-"):
            continue

        qname = _clean_seq_name(qname_raw, asm_lens)
        tname = _clean_seq_name(tname_raw, ref_lens)
        swapped = False
        if qname not in asm_lens and tname not in ref_lens:
            q_alt = _clean_seq_name(qname_raw, ref_lens)
            t_alt = _clean_seq_name(tname_raw, asm_lens)
            if q_alt in ref_lens and t_alt in asm_lens:
                qname, qlen, qstart, qend, tname, tlen, tstart, tend = (
                    t_alt,
                    tlen,
                    tstart,
                    tend,
                    q_alt,
                    qlen,
                    qstart,
                    qend,
                )
                swapped = True

        if qname not in asm_lens or tname not in ref_lens:
            continue
        qlen = asm_lens[qname]
        tlen = ref_lens[tname]
        qstart = max(0, min(qstart, qlen))
        qend = max(qstart, min(qend, qlen))
        tstart = max(0, min(tstart, tlen))
        tend = max(tstart, min(tend, tlen))
        if qend <= qstart or tend <= tstart or blen <= 0:
            continue

        cg_str = ""
        de_val: float | None = None
        for tag in cols[12:]:
            if tag.startswith("cg:Z:"):
                cg_str = tag[5:]
            elif tag.startswith("de:f:"):
                try:
                    de_val = float(tag[5:])
                except ValueError:
                    pass
            elif tag.startswith("dv:f:") and de_val is None:
                try:
                    de_val = float(tag[5:])
                except ValueError:
                    pass

        eq_bp, x_bp, ins_bp, del_bp, indel_events = _parse_cigar_stats(cg_str) if cg_str else (0, 0, 0, 0, 0)
        if swapped:
            ins_bp, del_bp = del_bp, ins_bp
        if eq_bp + x_bp > 0:
            matches_eff = eq_bp
            blen_eff = max(blen, eq_bp + x_bp + ins_bp + del_bp)
        else:
            matches_eff = min(matches, blen)
            blen_eff = blen

        blocks.append(
            {
                "qname": qname,
                "qlen": qlen,
                "qstart": qstart,
                "qend": qend,
                "strand": strand,
                "tname": tname,
                "tlen": tlen,
                "tstart": tstart,
                "tend": tend,
                "matches": matches_eff,
                "blen": blen_eff,
                "mapq": mapq,
                "eq_bp": eq_bp,
                "x_bp": x_bp,
                "ins_bp": ins_bp,
                "del_bp": del_bp,
                "indel_events": indel_events,
                "de": de_val,
            }
        )
    return blocks


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        if e <= s:
            continue
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _interval_union_bp(intervals: list[tuple[int, int]]) -> int:
    return sum(e - s for s, e in _merge_intervals(intervals))


def _overlap_with_merged(merged: list[tuple[int, int]], start: int, end: int) -> int:
    if end <= start or not merged:
        return 0
    ov = 0
    for s, e in merged:
        if e <= start:
            continue
        if s >= end:
            break
        ov += min(end, e) - max(start, s)
    return ov


def _run_fastga_paf(
    asm_stage: Path,
    ref_stage: Path,
    work_dir: Path,
    threads: int,
    asm_lens: dict[str, int],
    ref_lens: dict[str, int],
    *,
    strict: bool,
) -> list[dict[str, Any]] | None:
    fastga_bin = _find_fastga_binary()
    if fastga_bin is None:
        if strict:
            raise RuntimeError("FastGA binary was requested (--aligner fastga) but FastGA was not found on PATH")
        return None

    fga_tmp = work_dir / "fastga_scratch"
    fga_tmp.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PATH"] = f"{fastga_bin.parent}:{env.get('PATH', '')}"
    cmd = [
        str(fastga_bin),
        f"-T{min(32, max(1, int(threads)))}",
        f"-P{fga_tmp}",
        "-pafx",
        str(asm_stage),
        str(ref_stage),
    ]
    res = subprocess.run(cmd, cwd=str(work_dir), env=env, capture_output=True, text=True)
    if res.returncode != 0:
        if strict:
            raise RuntimeError(f"FastGA failed with exit code {res.returncode}: {res.stderr.strip()}")
        return None
    parsed = _parse_paf_lines(res.stdout, asm_lens, ref_lens)
    if not parsed and not strict:
        return None
    return parsed


def _run_minimap2_preset(
    asm_stage: Path,
    ref_stage: Path,
    preset: str,
    threads: int,
    asm_lens: dict[str, int],
    ref_lens: dict[str, int],
) -> list[dict[str, Any]]:
    mm2_bin = shutil.which("minimap2")
    if mm2_bin:
        cmd = [
            mm2_bin,
            "-cx",
            preset,
            "--secondary=no",
            "--eqx",
            "-t",
            str(max(1, int(threads))),
            str(ref_stage),
            str(asm_stage),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"minimap2 ({preset}) failed with exit code {res.returncode}: {res.stderr.strip()}")
        return _parse_paf_lines(res.stdout, asm_lens, ref_lens)

    # Pure-Python mappy fallback when minimap2 CLI is absent in minimal test environments
    import mappy as mp

    aln = mp.Aligner(str(ref_stage), preset=preset, n_threads=max(1, int(threads)))
    if not aln:
        raise RuntimeError(f"Failed building mappy index on {ref_stage}")
    paf_lines: list[str] = []
    for qname, qseq, _ in mp.fastx_read(str(asm_stage)):
        qlen = len(qseq)
        for hit in aln.map(qseq, cs=True):
            if not hit.is_primary:
                continue
            strand = "+" if hit.strand >= 0 else "-"
            # Convert cs tag into =/X/I/D CIGAR so gap-compressed identity is exact
            cg_parts: list[str] = []
            if getattr(hit, "cs", ""):
                cs_s = hit.cs
                i = 0
                n_cs = len(cs_s)
                while i < n_cs:
                    ch = cs_s[i]
                    if ch == ":":
                        j = i + 1
                        while j < n_cs and cs_s[j].isdigit():
                            j += 1
                        cg_parts.append(f"{cs_s[i + 1:j]}=")
                        i = j
                    elif ch == "*":
                        x_cnt = 0
                        while i < n_cs and cs_s[i] == "*":
                            x_cnt += 1
                            i += 3
                        cg_parts.append(f"{x_cnt}X")
                    elif ch in ("+", "-"):
                        j = i + 1
                        while j < n_cs and cs_s[j] not in (":", "*", "+", "-", "~"):
                            j += 1
                        op = "I" if ch == "+" else "D"
                        cg_parts.append(f"{j - (i + 1)}{op}")
                        i = j
                    else:
                        i += 1
            cg_tag = f"\tcg:Z:{''.join(cg_parts)}" if cg_parts else f"\tcg:Z:{hit.cigar_str}"
            paf_lines.append(
                f"{qname}\t{qlen}\t{hit.q_st}\t{hit.q_en}\t{strand}\t"
                f"{hit.ctg}\t{hit.ctg_len}\t{hit.r_st}\t{hit.r_en}\t"
                f"{hit.mlen}\t{hit.blen}\t{hit.mapq}{cg_tag}"
            )
    return _parse_paf_lines("\n".join(paf_lines), asm_lens, ref_lens)


def _select_primary_query_chain(blocks: list[dict[str, Any]], max_query_overlap: float = 0.50) -> list[dict[str, Any]]:
    """Select primary non-overlapping query chain sorted by descending `matches`."""
    ordered = sorted(
        blocks,
        key=lambda b: (int(b["matches"]), int(b["blen"]), int(b["qend"]) - int(b["qstart"]), int(b["mapq"])),
        reverse=True,
    )
    accepted_by_q: dict[str, list[tuple[int, int]]] = {}
    selected: list[dict[str, Any]] = []
    for b in ordered:
        qname = str(b["qname"])
        qs = int(b["qstart"])
        qe = int(b["qend"])
        qspan = max(1, qe - qs)
        cur_merged = accepted_by_q.get(qname, [])
        ov = _overlap_with_merged(cur_merged, qs, qe)
        if ov / float(qspan) > max_query_overlap:
            continue
        selected.append(b)
        accepted_by_q[qname] = _merge_intervals([*cur_merged, (qs, qe)])
    return selected


def _select_nonredundant_ref_blocks(blocks: list[dict[str, Any]], max_ref_overlap: float = 0.50) -> list[dict[str, Any]]:
    """Filter blocks that redundantly cover already-aligned reference spans (>50%) for NGA50/LGA50."""
    ordered = sorted(
        blocks,
        key=lambda b: (int(b["matches"]), int(b["tend"]) - int(b["tstart"]), int(b["blen"])),
        reverse=True,
    )
    accepted_by_t: dict[str, list[tuple[int, int]]] = {}
    kept: list[dict[str, Any]] = []
    for b in ordered:
        tname = str(b["tname"])
        ts = int(b["tstart"])
        te = int(b["tend"])
        tspan = max(1, te - ts)
        cur_merged = accepted_by_t.get(tname, [])
        ov = _overlap_with_merged(cur_merged, ts, te)
        if ov / float(tspan) > max_ref_overlap:
            continue
        kept.append(b)
        accepted_by_t[tname] = _merge_intervals([*cur_merged, (ts, te)])
    return kept


def _compute_nga_metrics(block_lengths: list[int], ref_total_bp: int) -> tuple[int, int, int]:
    """Compute `(nga50_bp, nga90_bp, lga50)` from descending aligned block lengths against `ref_total_bp`."""
    if ref_total_bp <= 0 or not block_lengths:
        return 0, 0, 0
    desc = sorted((int(x) for x in block_lengths if x > 0), reverse=True)
    if not desc:
        return 0, 0, 0
    target50 = 0.50 * float(ref_total_bp)
    target90 = 0.90 * float(ref_total_bp)
    nga50 = 0
    nga90 = 0
    lga50 = 0
    cum = 0
    for idx, length in enumerate(desc, 1):
        cum += length
        if nga50 == 0 and cum >= target50:
            nga50 = length
            lga50 = idx
        if nga90 == 0 and cum >= target90:
            nga90 = length
            break
    return nga50, nga90, lga50


def _identity_from_blocks(blocks: list[dict[str, Any]]) -> tuple[float, float, float]:
    """Return `(gap_compressed_identity_pct, blast_identity_pct, empirical_alignment_qv)`."""
    if not blocks:
        return 0.0, 0.0, 0.0
    gc_num = 0.0
    gc_den = 0.0
    blast_matches = 0.0
    blast_blen = 0.0
    for b in blocks:
        eq_bp = int(b["eq_bp"])
        x_bp = int(b["x_bp"])
        indel_events = int(b["indel_events"])
        matches = int(b["matches"])
        blen = max(1, int(b["blen"]))
        blast_matches += float(matches)
        blast_blen += float(blen)
        if eq_bp + x_bp > 0:
            gc_num += float(eq_bp)
            gc_den += float(eq_bp + x_bp + indel_events)
        elif b["de"] is not None:
            de_clamped = max(0.0, min(1.0, float(b["de"])))
            gc_num += (1.0 - de_clamped) * float(blen)
            gc_den += float(blen)
        else:
            gc_num += float(matches)
            gc_den += float(blen)

    gc_frac = max(0.0, min(1.0, gc_num / gc_den)) if gc_den > 0.0 else 0.0
    blast_frac = max(0.0, min(1.0, blast_matches / blast_blen)) if blast_blen > 0.0 else 0.0
    qv = -10.0 * math.log10(max(1e-6, 1.0 - gc_frac)) if gc_den > 0.0 else 0.0
    return round(100.0 * gc_frac, 4), round(100.0 * blast_frac, 4), round(qv, 2)


def _collinearity_spearman(
    prim_blocks: list[dict[str, Any]],
    prim_scaf_len: int,
    dominant_strand: str,
    ref_len: int,
) -> float:
    """Compute Spearman syntenic collinearity `rho` along `primary_asm_scaffold` (oriented by `dominant_strand`)."""
    if not prim_blocks or prim_scaf_len <= 0:
        return 0.0
    step = max(500, min(10_000, max(500, ref_len // 50)))
    anchors: list[tuple[float, float]] = []
    for b in sorted(prim_blocks, key=lambda x: (int(x["tstart"]), int(x["tend"]))):
        ts = float(b["tstart"])
        te = float(b["tend"])
        qs = float(b["qstart"])
        qe = float(b["qend"])
        tspan = max(1.0, te - ts)
        qspan = max(1.0, qe - qs)
        n_pts = max(2, int(tspan // step) + 1)
        for idx in range(n_pts):
            frac = idx / float(n_pts - 1) if n_pts > 1 else 0.5
            t_pos = ts + frac * tspan
            q_raw = (qs + frac * qspan) if b["strand"] == "+" else (qe - frac * qspan)
            q_oriented = (float(prim_scaf_len) - q_raw) if dominant_strand == "-" else q_raw
            anchors.append((t_pos, q_oriented))

    if len(anchors) < 2:
        return 1.0
    xs = [a[0] for a in anchors]
    ys = [a[1] for a in anchors]
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return 1.0
    res = sp_stats.spearmanr(xs, ys)
    rho = float(res.statistic)
    if math.isnan(rho):
        return 0.0
    return round(max(-1.0, min(1.0, rho)), 4)


def render_synteny_svg(
    *,
    eval_ref_chroms: list[tuple[str, int]],
    asm_lens: dict[str, int],
    chain_blocks: list[dict[str, Any]],
    sample_label: str = "assembly",
    ref_label: str = "reference",
) -> str:
    """Render a self-contained vector SVG Oxford synteny dotplot without CSS semicolons."""
    width = 920
    height = 600
    pad_l = 135
    pad_r = 35
    pad_t = 52
    pad_b = 95
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    ref_order = [r[0] for r in eval_ref_chroms]
    ref_idx_map = {r: i for i, r in enumerate(ref_order)}
    ref_Set = set(ref_order)
    total_ref_bp = max(1, sum(r[1] for r in eval_ref_chroms))

    # Order homologous assembly scaffolds along Y-axis by assigned reference chromosome and reference midpoint
    scaf_by_chr_bp: dict[str, dict[str, int]] = {}
    scaf_weighted_tmid: dict[str, float] = {}
    scaf_weight_sum: dict[str, float] = {}
    for b in chain_blocks:
        tname = str(b["tname"])
        if tname not in ref_Set:
            continue
        qname = str(b["qname"])
        span = max(1, int(b["tend"]) - int(b["tstart"]))
        scaf_by_chr_bp.setdefault(qname, {})[tname] = scaf_by_chr_bp.get(qname, {}).get(tname, 0) + span
        tmid = 0.5 * (float(b["tstart"]) + float(b["tend"]))
        scaf_weighted_tmid[qname] = scaf_weighted_tmid.get(qname, 0.0) + span * tmid
        scaf_weight_sum[qname] = scaf_weight_sum.get(qname, 0.0) + float(span)

    if scaf_by_chr_bp:
        ordered_scafs = sorted(
            scaf_by_chr_bp.keys(),
            key=lambda q: (
                ref_idx_map[max(scaf_by_chr_bp[q].items(), key=lambda kv: kv[1])[0]],
                scaf_weighted_tmid[q] / max(1.0, scaf_weight_sum[q]),
                -asm_lens.get(q, 0),
                q,
            ),
        )
    else:
        ordered_scafs = sorted(asm_lens.keys(), key=lambda q: (-asm_lens[q], q))[:25]

    total_asm_plot_bp = max(1, sum(asm_lens.get(q, 0) for q in ordered_scafs))

    ref_offsets: dict[str, int] = {}
    acc_x = 0
    for rname, rlen in eval_ref_chroms:
        ref_offsets[rname] = acc_x
        acc_x += rlen

    scaf_offsets: dict[str, int] = {}
    acc_y = 0
    for qname in ordered_scafs:
        scaf_offsets[qname] = acc_y
        acc_y += asm_lens.get(qname, 0)

    def _x_px(bp_val: float) -> float:
        return pad_l + (bp_val / float(total_ref_bp)) * plot_w

    def _y_px(bp_val: float) -> float:
        return pad_t + plot_h - (bp_val / float(total_asm_plot_bp)) * plot_h

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Oxford synteny dotplot">',
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        f'  <text x="{pad_l}" y="26" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="700" fill="#0f172a">Chromosome-to-Chromosome Synteny: {html.escape(sample_label)} vs {html.escape(ref_label)}</text>',
        f'  <line x1="{width - 235}" y1="21" x2="{width - 213}" y2="21" stroke="#2563eb" stroke-width="3" stroke-linecap="round"/>',
        f'  <text x="{width - 207}" y="25" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="#334155">Forward (+)</text>',
        f'  <line x1="{width - 130}" y1="21" x2="{width - 108}" y2="21" stroke="#dc2626" stroke-width="3" stroke-linecap="round"/>',
        f'  <text x="{width - 102}" y="25" font-family="system-ui, -apple-system, sans-serif" font-size="11" fill="#334155">Reverse (-)</text>',
        f'  <rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
    ]

    # Reference chromosome vertical grid lines and X-axis labels
    max_x_labels = 32
    label_stride_x = max(1, (len(eval_ref_chroms) + max_x_labels - 1) // max_x_labels)
    for idx, (rname, rlen) in enumerate(eval_ref_chroms):
        x0 = _x_px(ref_offsets[rname])
        x1 = _x_px(ref_offsets[rname] + rlen)
        svg_parts.append(
            f'  <line x1="{x1:.2f}" y1="{pad_t}" x2="{x1:.2f}" y2="{pad_t + plot_h}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        if idx % label_stride_x == 0 or rlen >= 0.04 * total_ref_bp:
            xm = 0.5 * (x0 + x1)
            short_r = rname if len(rname) <= 14 else rname[:12] + ".."
            svg_parts.append(
                f'  <text x="{xm:.2f}" y="{pad_t + plot_h + 16}" transform="rotate(35 {xm:.2f} {pad_t + plot_h + 16})" '
                f'font-family="system-ui, -apple-system, sans-serif" font-size="10" fill="#334155">{html.escape(short_r)}</text>'
            )

    # Assembly scaffold horizontal grid lines and Y-axis labels
    max_y_labels = 26
    label_stride_y = max(1, (len(ordered_scafs) + max_y_labels - 1) // max_y_labels)
    for idx, qname in enumerate(ordered_scafs):
        qlen = asm_lens.get(qname, 0)
        y0 = _y_px(scaf_offsets[qname])
        y1 = _y_px(scaf_offsets[qname] + qlen)
        svg_parts.append(
            f'  <line x1="{pad_l}" y1="{y1:.2f}" x2="{pad_l + plot_w}" y2="{y1:.2f}" stroke="#e2e8f0" stroke-width="0.8"/>'
        )
        if idx % label_stride_y == 0 or qlen >= 0.04 * total_asm_plot_bp:
            ym = 0.5 * (y0 + y1) + 3.0
            short_q = qname if len(qname) <= 18 else qname[:16] + ".."
            svg_parts.append(
                f'  <text x="{pad_l - 6}" y="{ym:.2f}" text-anchor="end" '
                f'font-family="system-ui, -apple-system, sans-serif" font-size="10" fill="#334155">{html.escape(short_q)}</text>'
            )

    # Synteny alignment segments
    for b in chain_blocks:
        tname = str(b["tname"])
        qname = str(b["qname"])
        if tname not in ref_offsets or qname not in scaf_offsets:
            continue
        x0 = _x_px(ref_offsets[tname] + int(b["tstart"]))
        x1 = _x_px(ref_offsets[tname] + int(b["tend"]))
        if b["strand"] == "+":
            y0 = _y_px(scaf_offsets[qname] + int(b["qstart"]))
            y1 = _y_px(scaf_offsets[qname] + int(b["qend"]))
            color = "#2563eb"
        else:
            y0 = _y_px(scaf_offsets[qname] + int(b["qend"]))
            y1 = _y_px(scaf_offsets[qname] + int(b["qstart"]))
            color = "#dc2626"
        svg_parts.append(
            f'  <line x1="{x0:.2f}" y1="{y0:.2f}" x2="{x1:.2f}" y2="{y1:.2f}" '
            f'stroke="{color}" stroke-width="2.4" stroke-linecap="round"/>'
        )

    svg_parts.append(
        f'  <text x="{pad_l + plot_w * 0.5:.1f}" y="{height - 14}" text-anchor="middle" '
        f'font-family="system-ui, -apple-system, sans-serif" font-size="11" font-weight="600" fill="#1e293b">'
        f'Reference chromosomes ({html.escape(ref_label)})</text>'
    )
    svg_parts.append(
        f'  <text x="18" y="{pad_t + plot_h * 0.5:.1f}" transform="rotate(-90 18 {pad_t + plot_h * 0.5:.1f})" '
        f'text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="11" font-weight="600" fill="#1e293b">'
        f'Assembly scaffolds ({html.escape(sample_label)})</text>'
    )
    svg_parts.append("</svg>\n")
    return "\n".join(svg_parts)


def run_chrom_to_chrom_alignability(
    asm_fasta: str | Path,
    ref_fasta: str | Path,
    out_tsv: str | Path,
    out_json: str | Path | None = None,
    out_svg: str | Path | None = None,
    aligner: str = "auto",
    threads: int = 8,
    min_ref_chr_bp: int = 0,
    sample_label: str = "assembly",
    ref_label: str = "reference",
) -> dict[str, Any]:
    """Compute chromosome-to-chromosome alignability, identity, empirical QV, collinearity, and synteny SVG."""
    aligner_norm = (aligner or "auto").strip().lower()
    if aligner_norm not in ("auto", "fastga", "minimap2"):
        raise ValueError(f"Unsupported aligner {aligner!r} (expected 'auto', 'fastga', or 'minimap2')")

    asm_p = Path(asm_fasta)
    ref_p = Path(ref_fasta)
    if not asm_p.is_file():
        raise FileNotFoundError(f"Assembly FASTA not found: {asm_p}")
    if not ref_p.is_file():
        raise FileNotFoundError(f"Reference FASTA not found: {ref_p}")

    asm_records = _scan_fasta_lengths(asm_p)
    ref_records = _scan_fasta_lengths(ref_p)
    if not asm_records:
        raise ValueError(f"Assembly FASTA {asm_p} contains zero sequences")
    if not ref_records:
        raise ValueError(f"Reference FASTA {ref_p} contains zero sequences")

    asm_lens = {name: length for name, length in asm_records}
    ref_lens = {name: length for name, length in ref_records}
    asm_total_bp = sum(asm_lens.values())
    ref_total_bp = sum(ref_lens.values())

    if min_ref_chr_bp > 0:
        eff_min_chr_bp = int(min_ref_chr_bp)
        eval_ref_chroms = [(n, l) for n, l in ref_records if l >= eff_min_chr_bp]
        if not eval_ref_chroms:
            eval_ref_chroms = list(ref_records)
            eff_min_chr_bp = 0
    else:
        auto_thr = 500_000 if ref_total_bp >= 50_000_000 else 50_000
        cand_chroms = [(n, l) for n, l in ref_records if l >= auto_thr]
        if cand_chroms:
            eval_ref_chroms = cand_chroms
            eff_min_chr_bp = auto_thr
        else:
            eval_ref_chroms = list(ref_records)
            eff_min_chr_bp = 0

    eval_ref_set = {n for n, _ in eval_ref_chroms}
    ref_eval_bp = sum(l for _, l in eval_ref_chroms)

    with tempfile.TemporaryDirectory(prefix="focaloop_chrom_align_") as td:
        work_dir = Path(td)
        asm_stage = _stage_fasta_input(asm_p, work_dir, "assembly")
        ref_stage = _stage_fasta_input(ref_p, work_dir, "reference")

        raw_blocks: list[dict[str, Any]] | None = None
        aligner_used = aligner_norm
        minimap2_preset = "none"
        has_tiny_eval_chr = any(length < 10_000 for _, length in eval_ref_chroms)
        if aligner_norm in ("auto", "fastga"):
            fga_blocks = _run_fastga_paf(
                asm_stage,
                ref_stage,
                work_dir,
                threads=threads,
                asm_lens=asm_lens,
                ref_lens=ref_lens,
                strict=(aligner_norm == "fastga"),
            )
            if fga_blocks is not None:
                if aligner_norm == "auto" and has_tiny_eval_chr and ref_eval_bp > 0:
                    fga_cov = sum(
                        _interval_union_bp([(int(b["tstart"]), int(b["tend"])) for b in fga_blocks if b["tname"] == rname])
                        for rname, _ in eval_ref_chroms
                    )
                    if (fga_cov / float(ref_eval_bp)) >= 0.85:
                        raw_blocks = fga_blocks
                        aligner_used = "fastga"
                else:
                    raw_blocks = fga_blocks
                    aligner_used = "fastga"

        if raw_blocks is None:
            aligner_used = "minimap2"
            blocks_asm5 = _run_minimap2_preset(asm_stage, ref_stage, "asm5", threads, asm_lens, ref_lens)
            cov_asm5 = sum(
                _interval_union_bp([(int(b["tstart"]), int(b["tend"])) for b in blocks_asm5 if b["tname"] == rname])
                for rname, _ in eval_ref_chroms
            )
            best_preset = "asm5"
            best_blocks = blocks_asm5
            best_cov = cov_asm5
            if ref_eval_bp > 0 and (cov_asm5 / float(ref_eval_bp)) < 0.70:
                blocks_asm10 = _run_minimap2_preset(asm_stage, ref_stage, "asm10", threads, asm_lens, ref_lens)
                cov_asm10 = sum(
                    _interval_union_bp([(int(b["tstart"]), int(b["tend"])) for b in blocks_asm10 if b["tname"] == rname])
                    for rname, _ in eval_ref_chroms
                )
                if cov_asm10 > best_cov:
                    best_preset = "asm10"
                    best_blocks = blocks_asm10
                    best_cov = cov_asm10
                if (best_cov / float(ref_eval_bp)) < 0.50:
                    blocks_asm20 = _run_minimap2_preset(asm_stage, ref_stage, "asm20", threads, asm_lens, ref_lens)
                    cov_asm20 = sum(
                        _interval_union_bp([(int(b["tstart"]), int(b["tend"])) for b in blocks_asm20 if b["tname"] == rname])
                        for rname, _ in eval_ref_chroms
                    )
                    if cov_asm20 > best_cov:
                        best_preset = "asm20"
                        best_blocks = blocks_asm20
                        best_cov = cov_asm20
            raw_blocks = best_blocks
            minimap2_preset = best_preset

    chain_all = _select_primary_query_chain(raw_blocks)
    chain_eval = [b for b in chain_all if str(b["tname"]) in eval_ref_set]
    nonred_eval = _select_nonredundant_ref_blocks(chain_eval)

    # Global coverage on assembly scaffolds (across all reference contigs) and evaluated reference chromosomes
    asm_intervals_by_q: dict[str, list[tuple[int, int]]] = {}
    for b in chain_all:
        asm_intervals_by_q.setdefault(str(b["qname"]), []).append((int(b["qstart"]), int(b["qend"])))
    asm_aligned_bp = sum(_interval_union_bp(ivs) for ivs in asm_intervals_by_q.values())
    asm_aligned_pct = round(100.0 * asm_aligned_bp / float(max(1, asm_total_bp)), 4)

    # Scaffold -> evaluated nuclear chromosome non-overlapping query-span & ref-span coverage for purity and chimeras
    scaf_chr_q_ivs: dict[str, dict[str, list[tuple[int, int]]]] = {}
    scaf_chr_t_ivs: dict[str, dict[str, list[tuple[int, int]]]] = {}
    blocks_by_ref: dict[str, list[dict[str, Any]]] = {rname: [] for rname, _ in eval_ref_chroms}
    nonred_by_ref: dict[str, list[dict[str, Any]]] = {rname: [] for rname, _ in eval_ref_chroms}

    for b in chain_eval:
        qname = str(b["qname"])
        tname = str(b["tname"])
        blocks_by_ref[tname].append(b)
        scaf_chr_q_ivs.setdefault(qname, {}).setdefault(tname, []).append((int(b["qstart"]), int(b["qend"])))
        scaf_chr_t_ivs.setdefault(qname, {}).setdefault(tname, []).append((int(b["tstart"]), int(b["tend"])))

    for b in nonred_eval:
        nonred_by_ref[str(b["tname"])].append(b)

    purity_num = 0
    purity_den = 0
    interchrom_chimera_count = 0
    for qname, chr_q_map in scaf_chr_q_ivs.items():
        chr_q_bp = {tname: _interval_union_bp(ivs) for tname, ivs in chr_q_map.items()}
        ranked = sorted(chr_q_bp.items(), key=lambda kv: kv[1], reverse=True)
        if not ranked:
            continue
        purity_num += ranked[0][1]
        purity_den += sum(chr_q_bp.values())
        if len(ranked) >= 2:
            prim_chr = ranked[0][0]
            has_chimera = False
            for sec_chr, _ in ranked[1:]:
                sec_ref_bp = _interval_union_bp(scaf_chr_t_ivs[qname][sec_chr])
                sec_q_bp = chr_q_bp[sec_chr]
                thr = max(100_000, int(0.05 * ref_lens[sec_chr]))
                if sec_chr != prim_chr and max(sec_ref_bp, sec_q_bp) >= thr:
                    has_chimera = True
                    break
            if has_chimera:
                interchrom_chimera_count += 1

    scaffold_chr_purity_pct = round(100.0 * purity_num / float(purity_den), 4) if purity_den > 0 else 0.0

    # Per-reference-chromosome metrics
    per_chrom_rows: list[dict[str, Any]] = []
    ref_aligned_bp_total = 0
    tier_counts: dict[str, int] = {
        "1to1_complete": 0,
        "chromosome_scale": 0,
        "multi_scaffold": 0,
        "partial": 0,
    }

    for rname, rlen in eval_ref_chroms:
        c_blocks = blocks_by_ref[rname]
        c_nonred = nonred_by_ref[rname]
        ref_cov_bp = _interval_union_bp([(int(b["tstart"]), int(b["tend"])) for b in c_blocks])
        ref_aligned_bp_total += ref_cov_bp
        ref_cov_pct = round(100.0 * ref_cov_bp / float(max(1, rlen)), 4)

        by_scaf_t_ivs: dict[str, list[tuple[int, int]]] = {}
        by_scaf_blocks: dict[str, list[dict[str, Any]]] = {}
        for b in c_blocks:
            qn = str(b["qname"])
            by_scaf_t_ivs.setdefault(qn, []).append((int(b["tstart"]), int(b["tend"])))
            by_scaf_blocks.setdefault(qn, []).append(b)

        scaf_cov_bp = {qn: _interval_union_bp(ivs) for qn, ivs in by_scaf_t_ivs.items()}
        scaffolds_ge5pct = sum(1 for cov in scaf_cov_bp.values() if cov >= 0.05 * float(rlen))

        if scaf_cov_bp:
            prim_scaf = max(scaf_cov_bp.items(), key=lambda kv: (kv[1], asm_lens.get(kv[0], 0), kv[0]))[0]
            prim_scaf_bp = asm_lens.get(prim_scaf, 0)
            prim_ref_cov_bp = scaf_cov_bp[prim_scaf]
            prim_ref_pct = round(100.0 * prim_ref_cov_bp / float(max(1, rlen)), 4)

            p_blocks = by_scaf_blocks[prim_scaf]
            plus_bp = sum(int(b["tend"]) - int(b["tstart"]) for b in p_blocks if b["strand"] == "+")
            minus_bp = sum(int(b["tend"]) - int(b["tstart"]) for b in p_blocks if b["strand"] == "-")
            dominant_strand = "+" if plus_bp >= minus_bp else "-"
            rho = _collinearity_spearman(p_blocks, prim_scaf_bp, dominant_strand, rlen)
        else:
            prim_scaf = "none"
            prim_scaf_bp = 0
            prim_ref_pct = 0.0
            dominant_strand = "."
            rho = 0.0

        # Intra-scaffold inversions: blocks whose strand opposes that scaffold's dominant orientation on `rname`
        inv_intervals: list[tuple[int, int]] = []
        for qn, s_blocks in by_scaf_blocks.items():
            s_plus = sum(int(b["tend"]) - int(b["tstart"]) for b in s_blocks if b["strand"] == "+")
            s_minus = sum(int(b["tend"]) - int(b["tstart"]) for b in s_blocks if b["strand"] == "-")
            if s_plus == 0 or s_minus == 0:
                continue
            s_dom = "+" if s_plus >= s_minus else "-"
            s_opp_ivs = _merge_intervals(
                [(int(b["tstart"]), int(b["tend"])) for b in s_blocks if b["strand"] != s_dom]
            )
            inv_intervals.extend(s_opp_ivs)

        merged_inv = _merge_intervals(inv_intervals)
        inverted_bp = sum(e - s for s, e in merged_inv)
        inversions_ge10kb = sum(1 for s, e in merged_inv if (e - s) >= 10_000)

        chr_gc_id, chr_blast_id, _ = _identity_from_blocks(c_blocks)
        chr_nga50, _, _ = _compute_nga_metrics(
            [int(b["tend"]) - int(b["tstart"]) for b in c_nonred],
            rlen,
        )

        if prim_ref_pct >= 95.0:
            tier = "1to1_complete"
        elif prim_ref_pct >= 85.0:
            tier = "chromosome_scale"
        elif ref_cov_pct >= 85.0:
            tier = "multi_scaffold"
        else:
            tier = "partial"
        tier_counts[tier] += 1

        per_chrom_rows.append(
            {
                "ref_chrom": rname,
                "ref_length_bp": rlen,
                "primary_asm_scaffold": prim_scaf,
                "primary_asm_scaffold_bp": prim_scaf_bp,
                "dominant_strand": dominant_strand,
                "scaffolds_ge5pct": scaffolds_ge5pct,
                "ref_aligned_bp": ref_cov_bp,
                "ref_aligned_pct": ref_cov_pct,
                "primary_scaffold_ref_pct": prim_ref_pct,
                "gap_compressed_identity_pct": chr_gc_id,
                "blast_identity_pct": chr_blast_id,
                "chr_nga50_bp": chr_nga50,
                "collinearity_spearman_rho": rho,
                "inversions_ge10kb": inversions_ge10kb,
                "inverted_bp": inverted_bp,
                "reliability_tier": tier,
                "minimap2_preset": minimap2_preset,
            }
        )

    global_gc_id, global_blast_id, global_qv = _identity_from_blocks(chain_eval or chain_all)
    nga50_bp, nga90_bp, lga50 = _compute_nga_metrics(
        [int(b["tend"]) - int(b["tstart"]) for b in nonred_eval],
        ref_eval_bp,
    )
    ref_aligned_pct = round(100.0 * ref_aligned_bp_total / float(max(1, ref_eval_bp)), 4)

    out_tsv_p = Path(out_tsv)
    out_tsv_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_tsv_p, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CHROM_ALIGN_COLUMNS), delimiter="\t")
        writer.writeheader()
        for row in per_chrom_rows:
            writer.writerow(row)

    svg_str = render_synteny_svg(
        eval_ref_chroms=eval_ref_chroms,
        asm_lens=asm_lens,
        chain_blocks=chain_eval,
        sample_label=sample_label,
        ref_label=ref_label,
    )
    if out_svg is not None:
        out_svg_p = Path(out_svg)
        out_svg_p.parent.mkdir(parents=True, exist_ok=True)
        out_svg_p.write_text(svg_str, encoding="utf-8")

    result: dict[str, Any] = {
        "sample_label": sample_label,
        "ref_label": ref_label,
        "aligner_requested": aligner_norm,
        "aligner_used": aligner_used,
        "minimap2_preset": minimap2_preset,
        "min_ref_chr_bp": eff_min_chr_bp,
        "n_ref_chroms": len(eval_ref_chroms),
        "n_asm_scaffolds": len(asm_records),
        "ref_total_bp": ref_total_bp,
        "ref_eval_bp": ref_eval_bp,
        "asm_total_bp": asm_total_bp,
        "ref_aligned_bp": ref_aligned_bp_total,
        "ref_aligned_pct": ref_aligned_pct,
        "asm_aligned_bp": asm_aligned_bp,
        "asm_aligned_pct": asm_aligned_pct,
        "nga50_bp": nga50_bp,
        "nga90_bp": nga90_bp,
        "lga50": lga50,
        "gap_compressed_identity_pct": global_gc_id,
        "blast_identity_pct": global_blast_id,
        "ref_alignment_identity_qv": global_qv,
        "empirical_alignment_qv": global_qv,
        "ref_alignment_identity_qv_note": (
            "Ref Alignment Identity (QV-scale) = -10*log10(1 - gap_compressed_identity) reflects both "
            "sequence divergence from the reference genome and assembly error"
        ),
        "scaffold_chr_purity_pct": scaffold_chr_purity_pct,
        "interchrom_chimera_or_fusion_count": interchrom_chimera_count,
        "interchrom_chimera_count": interchrom_chimera_count,
        "tier_counts": tier_counts,
        "chromosomes": per_chrom_rows,
    }
    if out_json is not None:
        out_json_p = Path(out_json)
        out_json_p.parent.mkdir(parents=True, exist_ok=True)
        out_json_p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    result["synteny_svg"] = svg_str
    return result
