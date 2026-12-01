"""Stage-4 Whole-Assembly Consensus Gap Closer & `--resume-state` Engine.

Maps long reads against the entire assembly with base-level CIGAR (`-c --eqx`) so
paralogous reads align to their true source locus (or receive low MAPQ) instead of
falsely bridging gaps, enforces ``>= min_support`` concordant spanning reads and
insert-size consistency (``CV <= max_span_cv``), and builds an indel-aware multi-read
base-level consensus across spanning slices before patching verified ``N``-runs.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import tempfile
from typing import Any, Sequence

import pyarrow as pa

from ..hooks import build_kmer_bait, encode_canonical_kmers
from ..state import FocaloopStateStore, RESIDUAL_SPANS_SCHEMA
from ..streamer import read_fasta
from .contig import iter_fastx_records
from .scout import build_magic_stream_shell_cmd
from .state_ops import parse_agp_rows, write_agp_rows

_CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")
_REV_TBL = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


@dataclass(frozen=True)
class ResidualGapTarget:
    gap_id: str
    scaffold: str
    scaf_start0: int
    scaf_end0: int
    left_flank_seq: str
    right_flank_seq: str
    kind: str  # "yahs_gap" | "lowq_tangle"
    part_number: int = 0


def _is_pure_n_run(seq_slice: str) -> bool:
    return bool(seq_slice) and set(seq_slice.upper()) <= {"N"}


def extract_residual_targets(
    scaffolds_fasta: str | Path,
    agp_path: str | Path | None = None,
    lowq_bed: str | Path | None = None,
    *,
    flank_bp: int = 25_000,
    store: FocaloopStateStore | None = None,
    assembly_label: str = "hap1",
) -> tuple[list[ResidualGapTarget], object]:
    """Identify verified scaffold `N`-gaps and `lowQ.bed` intervals, extract flanks, and build 31-mer bait array."""
    seqs = {sid: seq for sid, seq, _ in read_fasta(scaffolds_fasta)}
    targets: list[ResidualGapTarget] = []
    agp_valid = False

    if agp_path and Path(agp_path).is_file():
        agp_valid = True
        for row in parse_agp_rows(agp_path):
            if row["part_type"] in ("N", "U"):
                scaf = str(row["object"])
                sseq = seqs.get(scaf, "")
                if not sseq:
                    continue
                g_beg = max(0, int(row["object_beg"]) - 1)
                g_end = min(len(sseq), int(row["object_end"]))
                if g_end <= g_beg or not _is_pure_n_run(sseq[g_beg:g_end]):
                    agp_valid = False
                    targets.clear()
                    break
                lseq = sseq[max(0, g_beg - flank_bp) : g_beg]
                rseq = sseq[g_end : min(len(sseq), g_end + flank_bp)]
                if len(lseq) >= 200 and len(rseq) >= 200:
                    targets.append(
                        ResidualGapTarget(
                            gap_id=f"{assembly_label}:{scaf}:{g_beg}-{g_end}",
                            scaffold=scaf,
                            scaf_start0=g_beg,
                            scaf_end0=g_end,
                            left_flank_seq=lseq,
                            right_flank_seq=rseq,
                            kind="yahs_gap",
                            part_number=int(row["part_number"]),
                        )
                    )

    if not agp_valid:
        for scaf, sseq in seqs.items():
            for m in re.finditer(r"[Nn]{10,}", sseq):
                g_beg, g_end = m.start(), m.end()
                lseq = sseq[max(0, g_beg - flank_bp) : g_beg]
                rseq = sseq[g_end : min(len(sseq), g_end + flank_bp)]
                if len(lseq) >= 200 and len(rseq) >= 200:
                    targets.append(
                        ResidualGapTarget(
                            gap_id=f"{assembly_label}:{scaf}:{g_beg}-{g_end}",
                            scaffold=scaf,
                            scaf_start0=g_beg,
                            scaf_end0=g_end,
                            left_flank_seq=lseq,
                            right_flank_seq=rseq,
                            kind="yahs_gap",
                        )
                    )

    if lowq_bed and Path(lowq_bed).is_file():
        for idx, ln in enumerate(Path(lowq_bed).read_text(encoding="utf-8", errors="replace").splitlines()):
            if not ln or ln.startswith("#"):
                continue
            p = ln.split("\t")
            if len(p) < 3 or p[0] not in seqs:
                continue
            sseq = seqs[p[0]]
            beg, end = max(0, int(p[1])), min(len(sseq), int(p[2]))
            lseq = sseq[max(0, beg - flank_bp) : beg]
            rseq = sseq[end : min(len(sseq), end + flank_bp)]
            if len(lseq) >= 200 and len(rseq) >= 200:
                targets.append(
                    ResidualGapTarget(
                        gap_id=f"{assembly_label}:lowq{idx}:{p[0]}:{beg}-{end}",
                        scaffold=p[0],
                        scaf_start0=beg,
                        scaf_end0=end,
                        left_flank_seq=lseq,
                        right_flank_seq=rseq,
                        kind="lowq_tangle",
                    )
                )

    flank_seqs = []
    for t in targets:
        flank_seqs.append(t.left_flank_seq)
        flank_seqs.append(t.right_flank_seq)
    bait_u64 = build_kmer_bait(flank_seqs, k=31)

    if store is not None and targets:
        rows = {
            "run_id": [t.gap_id for t in targets],
            "stream_tier": ["assembly_residual"] * len(targets),
            "byte_start": [int(t.scaf_start0) for t in targets],
            "byte_end": [int(t.scaf_end0) for t in targets],
            "residual_kind": [t.kind for t in targets],
            "n_reads": [0] * len(targets),
            "kmer_sketch_u64": [
                build_kmer_bait([t.left_flank_seq[-2000:], t.right_flank_seq[:2000]], k=31)[:64].tolist()
                for t in targets
            ],
        }
        store.write("residual_spans", pa.Table.from_pydict(rows, schema=RESIDUAL_SPANS_SCHEMA), schema=RESIDUAL_SPANS_SCHEMA)

    return targets, bait_u64


def _locate_verified_n_gap(
    cur_seq: str,
    beg: int,
    end: int,
    left_flank: str,
    right_flank: str,
) -> tuple[int, int] | None:
    """Verify `cur_seq[beg:end]` is a pure `N`-run, or relocate the exact `N`-run via unique 60-bp flank anchors."""
    if 0 <= beg < end <= len(cur_seq) and _is_pure_n_run(cur_seq[beg:end]):
        return beg, end
    la = left_flank[-min(60, len(left_flank)) :].upper()
    ra = right_flank[: min(60, len(right_flank))].upper()
    if len(la) < 31 or len(ra) < 31:
        return None
    u = cur_seq.upper()
    matches: list[tuple[int, int]] = []
    pos = 0
    while True:
        li = u.find(la, pos)
        if li < 0:
            break
        nbeg = li + len(la)
        nend = nbeg
        while nend < len(u) and u[nend] == "N":
            nend += 1
        if nend > nbeg and u.startswith(ra, nend):
            matches.append((nbeg, nend))
        pos = li + 1
    return matches[0] if len(matches) == 1 else None


def _revcomp(seq: str) -> str:
    return seq.translate(_REV_TBL)[::-1]


def _cigar_q_after_target_pos(cg_ops: list[tuple[int, str]], tstart: int, qs_or: int, target_pos: int) -> int | None:
    """Return oriented query index immediately after consuming ``target_pos`` (before any ``I`` at ``target_pos + 1``)."""
    t_cur = tstart
    q_cur = qs_or
    for n, op in cg_ops:
        if op in ("M", "=", "X"):
            if t_cur <= target_pos < t_cur + n:
                return q_cur + (target_pos - t_cur + 1)
            t_cur += n
            q_cur += n
        elif op in ("D", "N"):
            if t_cur <= target_pos < t_cur + n:
                return q_cur
            t_cur += n
        elif op == "I":
            q_cur += n
    return None


def _cigar_q_at_target_pos(cg_ops: list[tuple[int, str]], tstart: int, qs_or: int, target_pos: int) -> int | None:
    """Return oriented query index when entering ``target_pos`` (after any ``I`` preceding ``target_pos``)."""
    t_cur = tstart
    q_cur = qs_or
    for n, op in cg_ops:
        if op in ("M", "=", "X"):
            if t_cur <= target_pos < t_cur + n:
                return q_cur + (target_pos - t_cur)
            t_cur += n
            q_cur += n
        elif op in ("D", "N"):
            if t_cur <= target_pos < t_cur + n:
                return q_cur
            t_cur += n
        elif op == "I":
            q_cur += n
    return None


def _flank_window_identity(
    cg_ops: list[tuple[int, str]],
    tstart: int,
    win_beg: int,
    win_end: int,
) -> tuple[int, float]:
    """Compute ``(aligned_target_bp, gap_compressed_identity)`` of a CIGAR alignment inside ``[win_beg, win_end)``."""
    if win_end <= win_beg:
        return 0, 0.0
    t_cur = tstart
    eq_bp = 0
    x_bp = 0
    m_bp = 0
    indel_events = 0
    for n, op in cg_ops:
        if op in ("M", "=", "X"):
            ov = max(0, min(t_cur + n, win_end) - max(t_cur, win_beg))
            if ov > 0:
                if op == "=":
                    eq_bp += ov
                elif op == "X":
                    x_bp += ov
                else:
                    m_bp += ov
            t_cur += n
        elif op in ("D", "N"):
            ov = max(0, min(t_cur + n, win_end) - max(t_cur, win_beg))
            if ov > 0:
                indel_events += 1
            t_cur += n
        elif op == "I":
            if win_beg <= t_cur <= win_end:
                indel_events += 1
    aligned_t = eq_bp + x_bp + m_bp
    if aligned_t <= 0:
        return 0, 0.0
    if eq_bp + x_bp > 0:
        ident = eq_bp / float(max(1, eq_bp + x_bp + indel_events))
    else:
        ident = m_bp / float(max(1, m_bp + indel_events))
    return aligned_t, ident


def _nw_global_ops(a: str, b: str) -> list[tuple[str, int, int]]:
    """Fallback exact Needleman-Wunsch alignment returning ``(op, a_idx, b_idx)`` when mappy is unavailable."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = -2 * i
    for j in range(1, m + 1):
        dp[0][j] = -2 * j
    for i in range(1, n + 1):
        ai = a[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, m + 1):
            sc = 2 if ai == b[j - 1] else -1
            v_diag = prev[j - 1] + sc
            v_up = prev[j] - 2
            v_left = row[j - 1] - 2
            row[j] = v_diag if (v_diag >= v_up and v_diag >= v_left) else (v_up if v_up >= v_left else v_left)
    ops: list[tuple[str, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (2 if a[i - 1] == b[j - 1] else -1):
            ops.append(("M", i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] - 2:
            ops.append(("D", i - 1, j))
            i -= 1
        else:
            ops.append(("I", i, j - 1))
            j -= 1
    ops.reverse()
    return ops


def _polish_anchored_round(backbone: str, anchored_reads: list[str], left_fixed: int, right_fixed: int) -> str:
    """One round of indel-aware CIGAR/cs pileup consensus keeping ``backbone[:left_fixed]`` and ``backbone[-right_fixed:]`` fixed."""
    L = len(backbone)
    mid_beg = min(left_fixed, L)
    mid_end = max(mid_beg, L - right_fixed)
    col_votes: list[Counter[str]] = [Counter() for _ in range(L)]
    ins_votes: list[Counter[str]] = [Counter() for _ in range(L + 1)]

    mp_mod: Any = None
    try:
        import mappy as _mp
        mp_mod = _mp
    except ImportError:
        mp_mod = None

    aln = mp_mod.Aligner(seq=backbone, preset="map-ont", best_n=1) if mp_mod is not None else None
    aligned_n = 0

    for r in anchored_reads:
        if r == backbone:
            aligned_n += 1
            for pos in range(mid_beg, mid_end):
                col_votes[pos][backbone[pos]] += 1
            continue

        if aln is not None:
            hits = [h for h in aln.map(r, cs=True) if h.is_primary and h.strand == 1]
            if not hits:
                continue
            h = hits[0]
            aligned_n += 1
            t_cur = int(h.r_st)
            cs = h.cs or ""
            idx = 0
            n_cs = len(cs)
            while idx < n_cs:
                op = cs[idx]
                if op == ":":
                    j = idx + 1
                    while j < n_cs and cs[j].isdigit():
                        j += 1
                    cnt = int(cs[idx + 1 : j])
                    b_lo = max(mid_beg, t_cur)
                    b_hi = min(mid_end, t_cur + cnt)
                    for pos in range(b_lo, b_hi):
                        col_votes[pos][backbone[pos]] += 1
                    t_cur += cnt
                    idx = j
                elif op == "*":
                    if mid_beg <= t_cur < mid_end and idx + 2 < n_cs:
                        col_votes[t_cur][cs[idx + 2].upper()] += 1
                    t_cur += 1
                    idx += 3
                elif op == "+":
                    j = idx + 1
                    while j < n_cs and cs[j] not in ":*+-~":
                        j += 1
                    if mid_beg <= t_cur <= mid_end:
                        ins_votes[t_cur][cs[idx + 1 : j].upper()] += 1
                    idx = j
                elif op == "-":
                    j = idx + 1
                    while j < n_cs and cs[j] not in ":*+-~":
                        j += 1
                    cnt = j - (idx + 1)
                    b_lo = max(mid_beg, t_cur)
                    b_hi = min(mid_end, t_cur + cnt)
                    for pos in range(b_lo, b_hi):
                        col_votes[pos]["-"] += 1
                    t_cur += cnt
                    idx = j
                else:
                    idx += 1
        elif len(backbone) <= 2500 and len(r) <= 2500:
            aligned_n += 1
            cur_ins: list[str] = []
            ins_slot = 0
            for op_c, ai, bi in _nw_global_ops(backbone, r):
                if op_c == "M":
                    if cur_ins and mid_beg <= ins_slot <= mid_end:
                        ins_votes[ins_slot]["".join(cur_ins)] += 1
                    cur_ins = []
                    if mid_beg <= ai < mid_end:
                        col_votes[ai][r[bi]] += 1
                    ins_slot = ai + 1
                elif op_c == "D":
                    if cur_ins and mid_beg <= ins_slot <= mid_end:
                        ins_votes[ins_slot]["".join(cur_ins)] += 1
                    cur_ins = []
                    if mid_beg <= ai < mid_end:
                        col_votes[ai]["-"] += 1
                    ins_slot = ai + 1
                else:
                    ins_slot = ai
                    cur_ins.append(r[bi])
            if cur_ins and mid_beg <= ins_slot <= mid_end:
                ins_votes[ins_slot]["".join(cur_ins)] += 1

    if aligned_n == 0:
        return backbone

    pieces = [backbone[:mid_beg]]
    for pos in range(mid_beg, mid_end + 1):
        if ins_votes[pos] and sum(ins_votes[pos].values()) > aligned_n / 2.0:
            best_ins, _ = ins_votes[pos].most_common(1)[0]
            pieces.append(best_ins)
        if pos < mid_end:
            if col_votes[pos]:
                best_ch, _ = col_votes[pos].most_common(1)[0]
                if best_ch != "-":
                    pieces.append(best_ch)
            else:
                pieces.append(backbone[pos])
    pieces.append(backbone[mid_end:])
    return "".join(pieces)


def build_spanning_consensus(
    fills: Sequence[str],
    left_flank: str,
    right_flank: str,
    *,
    max_reads: int = 15,
) -> str:
    """Build a 2-round flank-anchored indel-aware base-level consensus across spanning read slices."""
    if not fills:
        return ""
    norm = [f.upper() for f in fills[:max_reads]]
    if len(set(norm)) == 1:
        return norm[0]

    anc_l = left_flank[-min(200, len(left_flank)) :].upper()
    anc_r = right_flank[: min(200, len(right_flank))].upper()
    anchored = [anc_l + f + anc_r for f in norm]

    # Select medoid read closest to median length and highest k-mer agreement with peers
    med_len = sorted(len(x) for x in anchored)[len(anchored) // 2]
    kmer_sets = [
        {s[i : i + 15] for i in range(0, max(0, len(s) - 14), 4)}
        for s in anchored
    ]
    best_idx = max(
        range(len(anchored)),
        key=lambda i: (
            sum(len(kmer_sets[i] & kmer_sets[j]) for j in range(len(anchored)) if j != i),
            -abs(len(anchored[i]) - med_len),
        ),
    )
    c1 = _polish_anchored_round(anchored[best_idx], anchored, len(anc_l), len(anc_r))
    c2 = _polish_anchored_round(c1, anchored, len(anc_l), len(anc_r))
    end_idx = len(c2) - len(anc_r) if len(anc_r) > 0 else len(c2)
    return c2[len(anc_l) : max(len(anc_l), end_idx)]


def _span_length_consistent(lengths: Sequence[int], max_span_cv: float) -> tuple[bool, float]:
    if not lengths:
        return False, 0.0
    if len(lengths) == 1:
        return True, 0.0
    mean_l = sum(lengths) / float(len(lengths))
    if mean_l <= 0.0:
        return True, 0.0
    sd_l = statistics.stdev(lengths)
    cv = sd_l / mean_l
    if mean_l < 20.0 and sd_l <= 5.0:
        return True, round(cv, 4)
    return (cv <= max_span_cv), round(cv, 4)


def close_gaps_with_long_reads(
    scaffolds_fasta: str | Path,
    long_read_files: Sequence[str | Path],
    out_fasta: str | Path,
    *,
    agp_path: str | Path | None = None,
    out_agp: str | Path | None = None,
    contigs_fasta_append: str | Path | None = None,
    lowq_bed: str | Path | None = None,
    flank_bp: int = 20_000,
    min_kmer_hits: int = 3,
    min_support: int = 3,
    max_span_cv: float = 0.25,
    min_mapq: int = 20,
    min_flank_aln_bp: int = 200,
    min_flank_identity: float = 0.85,
    read_preset: str = "map-ont",
    threads: int = 8,
    store: FocaloopStateStore | None = None,
    assembly_label: str = "hap1",
    extra_ref_fastas: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """Align long reads against the WHOLE assembly (`-c --eqx`), require ``>= min_support`` concordant reads, and polish consensus."""
    import numpy as np

    eff_min_support = max(1, int(min_support))
    targets, bait_u64 = extract_residual_targets(
        scaffolds_fasta,
        agp_path=agp_path,
        lowq_bed=lowq_bed,
        flank_bp=flank_bp,
        store=store,
        assembly_label=assembly_label,
    )
    gap_targets = [t for t in targets if t.kind == "yahs_gap"]
    if not gap_targets or bait_u64.size == 0 or not long_read_files:
        if Path(scaffolds_fasta).resolve() != Path(out_fasta).resolve():
            shutil.copy2(scaffolds_fasta, out_fasta)
        if out_agp and agp_path and Path(agp_path).is_file() and Path(agp_path).resolve() != Path(out_agp).resolve():
            shutil.copy2(agp_path, out_agp)
        return {
            "n_gaps_total": len(gap_targets),
            "n_baited_reads": 0,
            "n_gaps_closed": 0,
            "filled_bp": 0,
            "min_support": eff_min_support,
            "gap_details": [],
        }

    minimap2 = shutil.which("minimap2")
    spanning_by_gap: dict[int, list[tuple[int, str, str]]] = {idx: [] for idx in range(len(gap_targets))}
    baited_count = 0
    total_scanned = 0

    gaps_by_scaf: dict[str, list[tuple[int, ResidualGapTarget]]] = {}
    for idx, gt in enumerate(gap_targets):
        gaps_by_scaf.setdefault(gt.scaffold, []).append((idx, gt))

    if minimap2:
        with tempfile.TemporaryDirectory(prefix="focaloop_zoom_") as td_s:
            td = Path(td_s)
            ref_fa = Path(scaffolds_fasta)
            if extra_ref_fastas:
                combined_ref = td / "whole_assembly_ref.fa"
                with open(combined_ref, "w", encoding="utf-8") as fref:
                    fref.write(Path(scaffolds_fasta).read_text(encoding="utf-8"))
                    for ex_idx, ex_p in enumerate(extra_ref_fastas):
                        ep = Path(ex_p)
                        if ep.is_file() and ep.stat().st_size > 0:
                            for sid, sseq, _ in read_fasta(ep):
                                fref.write(f">__extra{ex_idx}_{sid}\n{sseq}\n")
                ref_fa = combined_ref

            paf_p = td / "whole_asm.paf"
            stream_cmd = build_magic_stream_shell_cmd(long_read_files, threads=min(8, max(1, threads)))
            mm2_cmd = (
                f"set -eo pipefail && {stream_cmd} | "
                f"{shlex.quote(minimap2)} -c --eqx -x {shlex.quote(read_preset)} -t {int(max(1, threads))} -N 10 "
                f"{shlex.quote(str(ref_fa))} - > {shlex.quote(str(paf_p))}"
            )
            subprocess.run(["bash", "-c", mm2_cmd], stderr=subprocess.DEVNULL, check=True)

            # Parse ALL whole-assembly alignments per read (including secondary hits for paralog detection!)
            all_alns_by_read: dict[str, list[dict[str, Any]]] = {}
            for ln in paf_p.read_text(encoding="ascii", errors="replace").splitlines():
                p = ln.split("\t")
                if len(p) < 12:
                    continue
                qname, qlen, qbeg, qend, strand, tname, tlen, tbeg, tend, matches, blen, mapq = (
                    p[0], int(p[1]), int(p[2]), int(p[3]), p[4], p[5],
                    int(p[6]), int(p[7]), int(p[8]), int(p[9]), int(p[10]), int(p[11]),
                )
                tp = "P"
                cg_str = ""
                as_score = matches
                for tag in p[12:]:
                    if tag.startswith("tp:A:"):
                        tp = tag[5:6]
                    elif tag.startswith("cg:Z:"):
                        cg_str = tag[5:]
                    elif tag.startswith("AS:i:"):
                        try:
                            as_score = int(tag[5:])
                        except ValueError:
                            pass
                all_alns_by_read.setdefault(qname, []).append(
                    {
                        "qlen": qlen,
                        "qbeg": qbeg,
                        "qend": qend,
                        "strand": strand,
                        "tname": tname,
                        "tlen": tlen,
                        "tbeg": tbeg,
                        "tend": tend,
                        "matches": matches,
                        "blen": blen,
                        "mapq": mapq,
                        "tp": tp,
                        "cg": cg_str,
                        "as_score": as_score,
                    }
                )

            baited_count = len(all_alns_by_read)
            candidate_extractions: dict[str, list[tuple[int, str, int, int, int]]] = {}

            for qname, alns in all_alns_by_read.items():
                best_as = max(int(a["as_score"]) for a in alns)
                primary_alns = [
                    a for a in alns
                    if a["blen"] >= min_flank_aln_bp
                    and (
                        (a["tp"] == "P" and a["mapq"] >= min_mapq)
                        or (
                            int(a["as_score"]) == best_as
                            and all(
                                int(a["as_score"]) >= int(1.15 * max(1, int(o["as_score"])))
                                for o in alns
                                if o is not a
                            )
                        )
                    )
                ]
                if not primary_alns:
                    continue

                by_tname: dict[str, list[dict[str, Any]]] = {}
                for a in primary_alns:
                    if a["tname"] in gaps_by_scaf:
                        by_tname.setdefault(a["tname"], []).append(a)
                if not by_tname:
                    continue

                for scaf, scaf_alns in by_tname.items():
                    for g_idx, gt in gaps_by_scaf[scaf]:
                        g_beg = gt.scaf_start0
                        g_end = gt.scaf_end0

                        # Helper to verify no competing paralogous alignment elsewhere in the genome covers the same query span
                        def _has_competing_paralog(q_lo: int, q_hi: int, bridge_as: int) -> bool:
                            q_span = max(1, q_hi - q_lo)
                            for other in alns:
                                same_locus = (
                                    other["tname"] == scaf
                                    and other["tbeg"] < g_end + flank_bp
                                    and other["tend"] > g_beg - flank_bp
                                )
                                if same_locus:
                                    continue
                                ov = max(0, min(q_hi, int(other["qend"])) - max(q_lo, int(other["qbeg"])))
                                if (ov / float(q_span)) >= 0.45 and int(other["as_score"]) >= int(0.90 * bridge_as):
                                    return True
                            return False

                        matched_this_gap = False
                        # Case A: Single CIGAR alignment chaining directly across [g_beg, g_end)
                        for a in scaf_alns:
                            if a["tbeg"] <= g_beg - min_flank_aln_bp and a["tend"] >= g_end + min_flank_aln_bp and a["cg"]:
                                cg_ops = [(int(n_s), op_c) for n_s, op_c in _CIGAR_RE.findall(a["cg"])]
                                l_bp, l_id = _flank_window_identity(
                                    cg_ops, a["tbeg"], max(a["tbeg"], g_beg - 4000), g_beg
                                )
                                r_bp, r_id = _flank_window_identity(
                                    cg_ops, a["tbeg"], g_end, min(a["tend"], g_end + 4000)
                                )
                                if l_bp < min_flank_aln_bp or r_bp < min_flank_aln_bp:
                                    continue
                                if l_id < min_flank_identity or r_id < min_flank_identity:
                                    continue
                                if _has_competing_paralog(a["qbeg"], a["qend"], a["as_score"]):
                                    continue
                                qs_or = a["qbeg"] if a["strand"] == "+" else (a["qlen"] - a["qend"])
                                q_fb = _cigar_q_after_target_pos(cg_ops, a["tbeg"], qs_or, g_beg - 1)
                                q_fe = _cigar_q_at_target_pos(cg_ops, a["tbeg"], qs_or, g_end)
                                if q_fb is not None and q_fe is not None and 0 <= q_fb <= q_fe <= a["qlen"]:
                                    candidate_extractions.setdefault(qname, []).append(
                                        (g_idx, a["strand"], q_fb, q_fe, l_bp + r_bp)
                                    )
                                    matched_this_gap = True
                                    break

                        if matched_this_gap:
                            continue

                        # Case B: Collinear split primary + supplementary flank alignments on the same strand
                        for st_dir in ("+", "-"):
                            st_alns = [a for a in scaf_alns if a["strand"] == st_dir and a["cg"]]
                            if len(st_alns) < 2:
                                continue
                            left_cands = [
                                a for a in st_alns
                                if (g_beg - 250) <= a["tend"] <= (g_beg + 50)
                                and (min(a["tend"], g_beg) - a["tbeg"]) >= min_flank_aln_bp
                            ]
                            right_cands = [
                                a for a in st_alns
                                if (g_end - 50) <= a["tbeg"] <= (g_end + 250)
                                and (a["tend"] - max(a["tbeg"], g_end)) >= min_flank_aln_bp
                            ]
                            if not left_cands or not right_cands:
                                continue
                            best_l = max(left_cands, key=lambda x: x["matches"])
                            best_r = max(right_cands, key=lambda x: x["matches"])
                            if best_l is best_r:
                                continue
                            cg_l = [(int(n_s), op_c) for n_s, op_c in _CIGAR_RE.findall(best_l["cg"])]
                            cg_r = [(int(n_s), op_c) for n_s, op_c in _CIGAR_RE.findall(best_r["cg"])]
                            l_bp, l_id = _flank_window_identity(
                                cg_l, best_l["tbeg"], max(best_l["tbeg"], g_beg - 4000), min(best_l["tend"], g_beg)
                            )
                            r_bp, r_id = _flank_window_identity(
                                cg_r, best_r["tbeg"], max(best_r["tbeg"], g_end), min(best_r["tend"], g_end + 4000)
                            )
                            if l_bp < min_flank_aln_bp or r_bp < min_flank_aln_bp:
                                continue
                            if l_id < min_flank_identity or r_id < min_flank_identity:
                                continue
                            q_lo = min(best_l["qbeg"], best_r["qbeg"])
                            q_hi = max(best_l["qend"], best_r["qend"])
                            if _has_competing_paralog(q_lo, q_hi, best_l["as_score"] + best_r["as_score"]):
                                continue

                            qlen = best_l["qlen"]
                            qs_l = best_l["qbeg"] if st_dir == "+" else (qlen - best_l["qend"])
                            qe_l = best_l["qend"] if st_dir == "+" else (qlen - best_l["qbeg"])
                            qs_r = best_r["qbeg"] if st_dir == "+" else (qlen - best_r["qend"])

                            if best_l["tend"] <= g_beg:
                                q_fb = qe_l + (g_beg - best_l["tend"])
                            else:
                                q_fb_opt = _cigar_q_after_target_pos(cg_l, best_l["tbeg"], qs_l, g_beg - 1)
                                if q_fb_opt is None:
                                    continue
                                q_fb = q_fb_opt

                            if best_r["tbeg"] >= g_end:
                                q_fe = qs_r - (best_r["tbeg"] - g_end)
                            else:
                                q_fe_opt = _cigar_q_at_target_pos(cg_r, best_r["tbeg"], qs_r, g_end)
                                if q_fe_opt is None:
                                    continue
                                q_fe = q_fe_opt

                            if 0 <= q_fb <= q_fe <= qlen:
                                candidate_extractions.setdefault(qname, []).append(
                                    (g_idx, st_dir, q_fb, q_fe, l_bp + r_bp)
                                )
                                break

            read_dict: dict[str, str] = {}
            if candidate_extractions:
                wanted_ids = set(candidate_extractions.keys())
                seqkit = shutil.which("seqkit")
                if seqkit:
                    ids_txt = td / "wanted_ids.txt"
                    sub_fa = td / "wanted_reads.fa"
                    ids_txt.write_text("\n".join(sorted(wanted_ids)) + "\n", encoding="utf-8")
                    fetch_cmd = (
                        f"set -eo pipefail && {stream_cmd} | "
                        f"{shlex.quote(seqkit)} fq2fa | "
                        f"{shlex.quote(seqkit)} grep -f {shlex.quote(str(ids_txt))} -o {shlex.quote(str(sub_fa))}"
                    )
                    fres = subprocess.run(["bash", "-c", fetch_cmd], stderr=subprocess.DEVNULL)
                    if fres.returncode == 0 and sub_fa.is_file():
                        for sid, sseq, _ in read_fasta(sub_fa):
                            read_dict[sid] = sseq
                if len(read_dict) < len(wanted_ids):
                    for rf in long_read_files:
                        for rid, rseq in iter_fastx_records(rf):
                            if rid in wanted_ids:
                                read_dict[rid] = rseq
                                if len(read_dict) == len(wanted_ids):
                                    break
                        if len(read_dict) == len(wanted_ids):
                            break

            flank_aligners: dict[int, tuple[Any, Any]] = {}
            mp_boundary: Any = None
            try:
                import mappy as _mp_b
                mp_boundary = _mp_b
            except ImportError:
                mp_boundary = None

            for qname, extr_list in candidate_extractions.items():
                rseq = read_dict.get(qname)
                if not rseq:
                    continue
                for g_idx, st_dir, q_fb, q_fe, score in extr_list:
                    q_oriented = rseq if st_dir == "+" else _revcomp(rseq)
                    eff_fb, eff_fe = q_fb, q_fe
                    # Refine exact N-free flank cut coordinates on whole-assembly-validated reads so
                    # bases in the fill matching the flank tip never shift across the N-run in CIGAR.
                    if mp_boundary is not None:
                        gt = gap_targets[g_idx]
                        if g_idx not in flank_aligners:
                            mm_preset = "map-hifi" if "hifi" in read_preset else "map-ont"
                            flank_aligners[g_idx] = (
                                mp_boundary.Aligner(seq=gt.left_flank_seq, preset=mm_preset, best_n=1),
                                mp_boundary.Aligner(seq=gt.right_flank_seq, preset=mm_preset, best_n=1),
                            )
                        aln_l, aln_r = flank_aligners[g_idx]
                        hl_list = [h for h in aln_l.map(q_oriented) if h.is_primary and h.strand == 1]
                        hr_list = [h for h in aln_r.map(q_oriented) if h.is_primary and h.strand == 1]
                        if hl_list and hr_list:
                            hl = max(hl_list, key=lambda h: h.mlen)
                            hr = max(hr_list, key=lambda h: h.mlen)
                            cand_fb = int(hl.q_en) + (len(gt.left_flank_seq) - int(hl.r_en))
                            cand_fe = int(hr.q_st) - int(hr.r_st)
                            if 0 <= cand_fb <= cand_fe <= len(q_oriented):
                                eff_fb, eff_fe = cand_fb, cand_fe
                    if 0 <= eff_fb <= eff_fe <= len(q_oriented):
                        spanning_by_gap[g_idx].append((score, qname, q_oriented[eff_fb:eff_fe].upper()))
    else:
        # Pure-Python whole-assembly k-mer fallback when minimap2 CLI is absent
        scaf_records = list(read_fasta(scaffolds_fasta))
        baited_reads: list[tuple[str, str]] = []
        for rf in long_read_files:
            for rid, rseq in iter_fastx_records(rf):
                total_scanned += 1
                if len(rseq) < 31:
                    continue
                codes, ok = encode_canonical_kmers([rseq], k=31)
                hits = int(np.count_nonzero(np.isin(codes[ok], bait_u64)))
                if hits >= min_kmer_hits:
                    baited_reads.append((rid, rseq))
        baited_count = len(baited_reads)

        non_flank_kmers_by_gap: dict[int, np.ndarray] = {}
        for idx, gt in enumerate(gap_targets):
            other_pieces: list[str] = []
            for sid, sseq, _ in scaf_records:
                if sid != gt.scaffold:
                    other_pieces.append(sseq)
                else:
                    lo = max(0, gt.scaf_start0 - flank_bp)
                    hi = min(len(sseq), gt.scaf_end0 + flank_bp)
                    if lo > 0:
                        other_pieces.append(sseq[:lo])
                    if hi < len(sseq):
                        other_pieces.append(sseq[hi:])
            non_flank_kmers_by_gap[idx] = build_kmer_bait(other_pieces, k=31) if other_pieces else np.empty(0, dtype=np.uint64)

        for idx, gt in enumerate(gap_targets):
            l_anchor = gt.left_flank_seq[-31:].upper()
            r_anchor = gt.right_flank_seq[:31].upper()
            other_bait = non_flank_kmers_by_gap[idx]
            flank_bait = build_kmer_bait([gt.left_flank_seq, gt.right_flank_seq], k=31)
            for rid, rseq in baited_reads:
                if other_bait.size > 0:
                    rcodes, rok = encode_canonical_kmers([rseq], k=31)
                    rvalid = rcodes[rok]
                    if rvalid.size > 0:
                        other_hits = int(np.count_nonzero(np.isin(rvalid, other_bait)))
                        flank_hits = int(np.count_nonzero(np.isin(rvalid, flank_bait)))
                        if other_hits > flank_hits:
                            continue
                for cand in (rseq.upper(), _revcomp(rseq).upper()):
                    li = cand.find(l_anchor)
                    if li < 0:
                        continue
                    ri = cand.find(r_anchor, li + 31)
                    if ri >= li + 31:
                        fill = cand[li + 31 : ri]
                        spanning_by_gap[idx].append((len(gt.left_flank_seq) + len(gt.right_flank_seq), rid, fill))
                        break

    best_patch: dict[int, str] = {}
    gap_details: list[dict[str, Any]] = []
    for g_idx, gt in enumerate(gap_targets):
        # Deduplicate by read name keeping highest-scoring extraction per read
        by_rname: dict[str, tuple[int, str]] = {}
        for sc, rname, fseq in spanning_by_gap.get(g_idx, []):
            prev = by_rname.get(rname)
            if prev is None or sc > prev[0]:
                by_rname[rname] = (sc, fseq)
        ordered = sorted(by_rname.values(), key=lambda x: x[0], reverse=True)
        n_sup = len(ordered)
        if n_sup < eff_min_support:
            gap_details.append({
                "gap_id": gt.gap_id,
                "n_spanning_reads": n_sup,
                "span_cv": None,
                "consensus_bp": None,
                "status": f"REJECTED_LOW_SUPPORT({n_sup}<{eff_min_support})",
            })
            continue

        fills_sorted = [f for _, f in ordered]
        ok_cv, cv_val = _span_length_consistent([len(f) for f in fills_sorted], max_span_cv)
        if not ok_cv:
            gap_details.append({
                "gap_id": gt.gap_id,
                "n_spanning_reads": n_sup,
                "span_cv": cv_val,
                "consensus_bp": None,
                "status": f"REJECTED_DISCORDANT_SPAN_CV({cv_val:.3f}>{max_span_cv:.3f})",
            })
            continue

        consensus_fill = build_spanning_consensus(fills_sorted, gt.left_flank_seq, gt.right_flank_seq)
        best_patch[g_idx] = consensus_fill
        gap_details.append({
            "gap_id": gt.gap_id,
            "n_spanning_reads": n_sup,
            "span_cv": cv_val,
            "consensus_bp": len(consensus_fill),
            "status": "CLOSED_CONSENSUS",
        })

    seqs = {sid: seq for sid, seq, _ in read_fasta(scaffolds_fasta)}
    patches_by_scaf: dict[str, list[tuple[int, ResidualGapTarget, str]]] = {}
    for g_idx, fill_seq in best_patch.items():
        gt = gap_targets[g_idx]
        patches_by_scaf.setdefault(gt.scaffold, []).append((g_idx, gt, fill_seq))

    applied_by_gap_idx: dict[int, tuple[str, str]] = {}
    applied_bridges: list[tuple[str, str]] = []
    filled_bp = 0
    closed_count = 0

    Path(out_fasta).parent.mkdir(parents=True, exist_ok=True)
    with open(out_fasta, "w", encoding="utf-8") as fo:
        for sid, orig_seq in seqs.items():
            cur = orig_seq
            if sid in patches_by_scaf:
                for g_idx, gt, fill_seq in sorted(patches_by_scaf[sid], key=lambda x: x[1].scaf_start0, reverse=True):
                    verified = _locate_verified_n_gap(cur, gt.scaf_start0, gt.scaf_end0, gt.left_flank_seq, gt.right_flank_seq)
                    if verified is None:
                        continue
                    vbeg, vend = verified
                    cur = cur[:vbeg] + fill_seq + cur[vend:]
                    closed_count += 1
                    filled_bp += len(fill_seq)
                    bridge_id = f"gapfill_{assembly_label}_{sid}_g{g_idx}"
                    applied_by_gap_idx[g_idx] = (bridge_id, fill_seq)
                    if fill_seq:
                        applied_bridges.append((bridge_id, fill_seq))
            fo.write(f">{sid}\n{cur}\n")

    if contigs_fasta_append and applied_bridges and Path(contigs_fasta_append).is_file():
        with open(contigs_fasta_append, "a", encoding="utf-8") as fc:
            for bid, bseq in applied_bridges:
                fc.write(f">{bid}\n{bseq}\n")

    target_agp_out = Path(out_agp) if out_agp else (Path(agp_path) if agp_path and Path(agp_path).is_file() else None)
    if target_agp_out and agp_path and Path(agp_path).is_file():
        patch_by_scaf_part: dict[tuple[str, int], tuple[str, str]] = {}
        patch_by_scaf_coord: dict[tuple[str, int, int], tuple[str, str]] = {}
        for g_idx, binfo in applied_by_gap_idx.items():
            gt = gap_targets[g_idx]
            if gt.part_number > 0:
                patch_by_scaf_part[(gt.scaffold, gt.part_number)] = binfo
            patch_by_scaf_coord[(gt.scaffold, gt.scaf_start0 + 1, gt.scaf_end0)] = binfo

        new_agp_rows: list[dict[str, Any]] = []
        for r in parse_agp_rows(agp_path):
            scaf = str(r["object"])
            pno = int(r["part_number"])
            obeg, oend = int(r["object_beg"]), int(r["object_end"])
            binfo = patch_by_scaf_part.get((scaf, pno)) or patch_by_scaf_coord.get((scaf, obeg, oend))
            if r["part_type"] in ("N", "U") and binfo is not None:
                bid, fseq = binfo
                if fseq:
                    new_agp_rows.append({
                        "object": scaf,
                        "object_beg": 1,
                        "object_end": len(fseq),
                        "part_number": pno,
                        "part_type": "W",
                        "component_id": bid,
                        "component_beg": 1,
                        "component_end": len(fseq),
                        "orientation": "+",
                    })
                # When len(fseq) == 0 (abutting overlap), omitting the N row joins the flanking components seamlessly!
            else:
                new_agp_rows.append(dict(r))
        write_agp_rows(new_agp_rows, target_agp_out)

    # Refresh residual_spans store after gap closure so remaining open gaps stay accurate
    if store is not None and closed_count > 0:
        extract_residual_targets(
            out_fasta,
            agp_path=target_agp_out if target_agp_out and target_agp_out.is_file() else None,
            lowq_bed=lowq_bed,
            flank_bp=flank_bp,
            store=store,
            assembly_label=assembly_label,
        )

    return {
        "n_gaps_total": len(gap_targets),
        "n_scanned_reads": total_scanned,
        "n_baited_reads": baited_count,
        "n_gaps_closed": closed_count,
        "filled_bp": filled_bp,
        "min_support": eff_min_support,
        "gap_details": gap_details,
    }
