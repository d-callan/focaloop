"""Stage-4 Residual-Span `BaitPrefilter` Gap Closer & `--resume-state` Engine (`D3` & `D8`).

Extracts canonical 31-mer baits solely from the flanks of unresolved assembly spans
(`YaHS` scaffold `N`-gaps + lifted `hifiasm` `lowQ.bed` intervals), streams matching
UL-ONT or reserve HiFi reads in linear `O(N)` time, verifies target intervals are pure
`N`-runs before splicing, and updates post-patch AGPs + bridge contigs losslessly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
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
    read_preset: str = "map-ont",
    threads: int = 8,
    store: FocaloopStateStore | None = None,
    assembly_label: str = "hap1",
) -> dict[str, int]:
    """Stream UL-ONT / reserve HiFi reads in `O(N)` through 31-mer flank baits, patch verified `N`-gaps, and update AGP."""
    import numpy as np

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
        return {"n_gaps_total": len(gap_targets), "n_baited_reads": 0, "n_gaps_closed": 0, "filled_bp": 0}

    minimap2 = shutil.which("minimap2")
    best_patch: dict[int, tuple[int, str]] = {}
    rev_tbl = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")
    baited_count = 0
    total_scanned = 0

    if minimap2:
        import shlex

        with tempfile.TemporaryDirectory(prefix="focaloop_zoom_") as td_s:
            td = Path(td_s)
            flanks_fa = td / "flanks.fa"
            paf_p = td / "bridge.paf"
            with open(flanks_fa, "w") as ff:
                for idx, gt in enumerate(gap_targets):
                    ff.write(f">G{idx}__L\n{gt.left_flank_seq}\n>G{idx}__R\n{gt.right_flank_seq}\n")

            stream_cmd = build_magic_stream_shell_cmd(long_read_files, threads=min(8, max(1, threads)))
            mm2_cmd = (
                f"set -eo pipefail && {stream_cmd} | "
                f"{shlex.quote(minimap2)} -x {shlex.quote(read_preset)} -t {int(max(1, threads))} -N 20 "
                f"{shlex.quote(str(flanks_fa))} - > {shlex.quote(str(paf_p))}"
            )
            subprocess.run(["bash", "-c", mm2_cmd], stderr=subprocess.DEVNULL, check=True)

            hits_by_read: dict[str, list[tuple[int, str, int, int, str, int, int, int, int]]] = {}
            for ln in paf_p.read_text(encoding="ascii", errors="replace").splitlines():
                p = ln.split("\t")
                if len(p) < 12:
                    continue
                qname, qlen, qbeg, qend, strand, tname, tlen, tbeg, tend, matches, blen, mapq = (
                    p[0], int(p[1]), int(p[2]), int(p[3]), p[4], p[5],
                    int(p[6]), int(p[7]), int(p[8]), int(p[9]), int(p[10]), int(p[11]),
                )
                if blen < 200 or mapq < 5 or (matches / max(blen, 1)) < 0.80:
                    continue
                g_str, side = tname.split("__", 1)
                g_idx = int(g_str[1:])
                hits_by_read.setdefault(qname, []).append((g_idx, side, qbeg, qend, strand, tlen, tbeg, tend, matches))

            baited_count = len(hits_by_read)
            bridging_candidates: dict[str, dict[int, dict[str, tuple[int, int, str, int, int, int, int]]]] = {}
            for qname, alns in hits_by_read.items():
                by_gap: dict[int, dict[str, tuple[int, int, str, int, int, int, int]]] = {}
                for g_idx, side, qbeg, qend, strand, tlen, tbeg, tend, matches in alns:
                    prev = by_gap.setdefault(g_idx, {}).get(side)
                    if prev is None or matches > prev[6]:
                        by_gap[g_idx][side] = (qbeg, qend, strand, tlen, tbeg, tend, matches)
                valid_gaps = {
                    g_idx: sides
                    for g_idx, sides in by_gap.items()
                    if "L" in sides and "R" in sides and sides["L"][2] == sides["R"][2]
                }
                if valid_gaps:
                    bridging_candidates[qname] = valid_gaps

            read_dict: dict[str, str] = {}
            if bridging_candidates:
                wanted_ids = set(bridging_candidates.keys())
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

            for qname, valid_gaps in bridging_candidates.items():
                rseq = read_dict.get(qname)
                if not rseq:
                    continue
                for g_idx, sides in valid_gaps.items():
                    l_qb, l_qe, l_st, l_tl, _, l_te, l_m = sides["L"]
                    r_qb, r_qe, r_st, r_tl, r_tb, r_te, r_m = sides["R"]
                    _ = (r_st, r_tl, r_te)
                    if l_st == "+":
                        bridge_beg = l_qe + (l_tl - l_te)
                        bridge_end = r_qb - r_tb
                        if 0 <= bridge_beg <= bridge_end <= len(rseq):
                            fill = rseq[bridge_beg:bridge_end]
                        else:
                            continue
                    else:
                        rc = rseq.translate(rev_tbl)[::-1]
                        lq_rc_end = len(rseq) - l_qb
                        rq_rc_beg = len(rseq) - r_qe
                        bridge_beg = lq_rc_end + (l_tl - l_te)
                        bridge_end = rq_rc_beg - r_tb
                        if 0 <= bridge_beg <= bridge_end <= len(rc):
                            fill = rc[bridge_beg:bridge_end]
                        else:
                            continue
                    score = l_m + r_m
                    if g_idx not in best_patch or score > best_patch[g_idx][0]:
                        best_patch[g_idx] = (score, fill.upper())
    else:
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
        for idx, gt in enumerate(gap_targets):
            l_anchor = gt.left_flank_seq[-31:].upper()
            r_anchor = gt.right_flank_seq[:31].upper()
            for _, rseq in baited_reads:
                for cand in (rseq.upper(), rseq.translate(rev_tbl)[::-1].upper()):
                    li = cand.find(l_anchor)
                    if li < 0:
                        continue
                    ri = cand.find(r_anchor, li + 31)
                    if ri >= li + 31:
                        fill = cand[li + 31 : ri]
                        score = len(gt.left_flank_seq) + len(gt.right_flank_seq)
                        if idx not in best_patch or score > best_patch[idx][0]:
                            best_patch[idx] = (score, fill)

    seqs = {sid: seq for sid, seq, _ in read_fasta(scaffolds_fasta)}
    patches_by_scaf: dict[str, list[tuple[int, ResidualGapTarget, str]]] = {}
    for g_idx, (_, fill_seq) in best_patch.items():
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
    }
