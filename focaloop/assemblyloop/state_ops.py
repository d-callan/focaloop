"""Actionable `.focaloop.tar.zst` Warm State, AGP Coordinate Lifters, & Zero-Byte `focaloop query` Curation.

Supports:
  1. Contig-to-scaffold coordinate lifting (`project_pairs_to_scaffolds`,
     `lift_contig_contacts_to_scaffolds`, `lift_contig_counts_to_scaffolds`,
     `lift_compleasm_table_to_scaffolds`, `lift_contig_bed_to_scaffolds`).
  2. Zero-network-byte post-assembly inspection and stateful curation via `focaloop query`:
     - `agp:summary` / `gaps:all` / `decon:all`
     - `agp:break:<scaffold>:<part_number>` (splits misjoin and rebuilds nuclear FASTA)
     - `agp:invert:<scaffold>:<part_number>` (flips orientation and rebuilds nuclear FASTA)
     - `agp:join:<scaffold_a>:<scaffold_b>[:+|-]` (joins scaffolds and rebuilds nuclear FASTA)
     - `decon:promote_cobiont:<scaffold>` / `decon:rescue_host:<scaffold>` (moves sequence
       between nuclear and cobiont FASTAs and updates AGP + audit table).
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Mapping

import pandas as pd

from ..archive import pack_state
from ..engine import STATE_META, write_json
from ..hooks import HypothesisLedger
from ..state import FocaloopStateStore
from ..streamer import read_fasta
from .contig import fasta_contiguity_stats
from .hic_loop import parse_agp_metrics
from .native import ensure_asm_native_bins

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _safe_state_member_path(state_dir: Path, raw_name: str | None, default_name: str) -> Path:
    """Resolve a state-bundle member strictly inside ``state_dir``, rejecting traversal, absolute paths, and symlinks."""
    root = Path(state_dir).resolve()
    if raw_name is None or (isinstance(raw_name, str) and raw_name == ""):
        rel = default_name
    elif not isinstance(raw_name, str):
        raise ValueError(f"Invalid state bundle member path {raw_name!r}: expected relative filename string")
    else:
        rel = raw_name

    if "\x00" in rel or "\\" in rel or rel.startswith(("/", "~")) or ":" in rel or Path(rel).is_absolute():
        raise ValueError(f"Unsafe state bundle member path {rel!r}: absolute or non-POSIX paths are forbidden")

    segs = rel.split("/")
    if not segs or len(segs) > 2 or any(s in ("", ".", "..") or not _SAFE_SEGMENT_RE.match(s) for s in segs):
        raise ValueError(
            f"Unsafe state bundle member path {rel!r}: path traversal and multi-level paths are forbidden"
        )

    cur = root
    for seg in segs:
        cur = cur / seg
        if cur.is_symlink():
            raise ValueError(f"Unsafe state bundle member path {rel!r}: symbolic links are forbidden")

    resolved = cur.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f"Unsafe state bundle member path {rel!r}: resolved path escapes state directory")
    return resolved


def _validate_state_meta_paths(state_dir: Path, meta: Mapping[str, Any]) -> dict[str, Path]:
    """Validate all meta-derived paths in a state bundle up front before any file read or write."""
    specs = (
        ("primary_fasta_in_state", "hap1_nuclear.fa"),
        ("primary_agp", "hap1.agp"),
        ("hap2_fasta_in_state", "hap2_nuclear.fa"),
        ("hap2_agp", "hap2.agp"),
        ("decon_audit", "decon_audit.tsv"),
        ("hap2_decon_audit", "hap2_decon_audit.tsv"),
        ("organelle_fasta_in_state", "organelle.fa"),
        ("alternate_fasta_in_state", "alternate.fa"),
        ("purged_haplotigs_in_state", "purged_haplotigs.fa"),
    )
    resolved_map: dict[str, Path] = {}
    for key, default_name in specs:
        raw_val = meta.get(key)
        resolved_map[key] = _safe_state_member_path(state_dir, raw_val, default_name)
    return resolved_map


def parse_agp_rows(agp_path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ln in Path(agp_path).read_text(encoding="utf-8").splitlines():
        if not ln or ln.startswith("#"):
            continue
        p = ln.split("\t")
        if len(p) < 8:
            continue
        part_type = p[4]
        rec: dict[str, Any] = {
            "object": p[0],
            "object_beg": int(p[1]),
            "object_end": int(p[2]),
            "part_number": int(p[3]),
            "part_type": part_type,
        }
        if part_type in ("N", "U"):
            rec["gap_length"] = int(p[5])
            rec["gap_type"] = p[6]
            rec["linkage"] = p[7]
            rec["linkage_evidence"] = p[8] if len(p) > 8 else "proximity_ligation"
        else:
            rec["component_id"] = p[5]
            rec["component_beg"] = int(p[6])
            rec["component_end"] = int(p[7])
            rec["orientation"] = p[8] if len(p) > 8 else "+"
        rows.append(rec)
    return rows


def write_agp_rows(rows: list[dict[str, Any]], out_agp: str | Path) -> Path:
    """Re-normalize 1-based coordinates & part numbers per scaffold object and write AGP v2.1."""
    by_obj: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_obj.setdefault(str(r["object"]), []).append(dict(r))

    out_p = Path(out_agp)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        f.write("##agp-version\t2.1\n")
        for obj, parts in by_obj.items():
            while parts and parts[0]["part_type"] in ("N", "U"):
                parts.pop(0)
            while parts and parts[-1]["part_type"] in ("N", "U"):
                parts.pop()
            if not parts:
                continue
            cursor = 1
            for pnum, r in enumerate(parts, 1):
                if r["part_type"] in ("N", "U"):
                    glen = int(r["gap_length"])
                    end = cursor + glen - 1
                    f.write(
                        f"{obj}\t{cursor}\t{end}\t{pnum}\t{r['part_type']}\t{glen}\t"
                        f"{r.get('gap_type', 'scaffold')}\t{r.get('linkage', 'yes')}\t"
                        f"{r.get('linkage_evidence', 'proximity_ligation')}\n"
                    )
                else:
                    clen = int(r["component_end"]) - int(r["component_beg"]) + 1
                    end = cursor + clen - 1
                    f.write(
                        f"{obj}\t{cursor}\t{end}\t{pnum}\t{r['part_type']}\t{r['component_id']}\t"
                        f"{r['component_beg']}\t{r['component_end']}\t{r.get('orientation', '+')}\n"
                    )
                cursor = end + 1
    return out_p


def rebuild_fasta_from_agp(contigs_fasta: str | Path, agp_path: str | Path, out_fasta: str | Path) -> Path:
    """Materialize scaffold FASTA from component contigs + AGP v2.1."""
    ctg_seqs = {cid: seq for cid, seq, _ in read_fasta(contigs_fasta)}
    rev_tbl = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")
    by_obj: dict[str, list[dict[str, Any]]] = {}
    for r in parse_agp_rows(agp_path):
        by_obj.setdefault(r["object"], []).append(r)

    out_p = Path(out_fasta)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as fo:
        for obj, parts in by_obj.items():
            pieces: list[str] = []
            for r in parts:
                if r["part_type"] in ("N", "U"):
                    pieces.append("N" * int(r["gap_length"]))
                else:
                    cseq = ctg_seqs[r["component_id"]][int(r["component_beg"]) - 1 : int(r["component_end"])]
                    if r.get("orientation") == "-":
                        cseq = cseq.translate(rev_tbl)[::-1]
                    pieces.append(cseq)
            fo.write(f">{obj}\n{''.join(pieces)}\n")
    return out_p


def build_contig_to_scaffold_index(
    agp_path: str | Path,
) -> tuple[dict[str, list[tuple[int, int, str, int, int, str]]], dict[str, int]]:
    """Return `(ctg_to_slices, scaf_lengths)` from an AGP v2.1 file (1-based inclusive coordinates)."""
    ctg_to_slices: dict[str, list[tuple[int, int, str, int, int, str]]] = {}
    scaf_lengths: dict[str, int] = {}
    for r in parse_agp_rows(agp_path):
        scaf = str(r["object"])
        send = int(r["object_end"])
        if send > scaf_lengths.get(scaf, 0):
            scaf_lengths[scaf] = send
        if r["part_type"] not in ("N", "U"):
            cid = str(r["component_id"])
            ctg_to_slices.setdefault(cid, []).append(
                (
                    int(r["component_beg"]),
                    int(r["component_end"]),
                    scaf,
                    int(r["object_beg"]),
                    send,
                    str(r.get("orientation", "+")),
                )
            )
    return ctg_to_slices, scaf_lengths


def lift_contig_contacts_to_scaffolds(
    ctg_contacts: Mapping[str, float] | str | Path,
    agp_path: str | Path,
) -> dict[str, float]:
    """Lift contig-keyed `trans_macro_per_kb` density (dict or `contacts.tsv`) onto `scaffold_N` names."""
    per_ctg_rate: dict[str, float] = {}
    if isinstance(ctg_contacts, (str, Path)):
        p = Path(ctg_contacts)
        if p.is_file():
            for row in csv.DictReader(p.read_text(encoding="utf-8").splitlines(), delimiter="\t"):
                per_ctg_rate[row["contig"]] = float(row.get("trans_macro_per_kb") or 0.0)
    else:
        per_ctg_rate = {str(k): float(v) for k, v in ctg_contacts.items()}

    scaf_est_contacts: dict[str, float] = {}
    scaf_seq_bp: dict[str, int] = {}
    for r in parse_agp_rows(agp_path):
        scaf = str(r["object"])
        scaf_est_contacts.setdefault(scaf, 0.0)
        scaf_seq_bp.setdefault(scaf, 0)
        if r["part_type"] not in ("N", "U"):
            cid = str(r["component_id"])
            clen = int(r["component_end"]) - int(r["component_beg"]) + 1
            rate = per_ctg_rate.get(cid, per_ctg_rate.get(scaf, 0.0))
            scaf_est_contacts[scaf] += rate * (clen / 1000.0)
            scaf_seq_bp[scaf] += clen

    return {
        scaf: round(scaf_est_contacts[scaf] / max(scaf_seq_bp[scaf] / 1000.0, 1e-6), 4)
        for scaf in scaf_est_contacts
    }


def lift_contig_counts_to_scaffolds(
    ctg_counts: Mapping[str, int],
    agp_path: str | Path,
) -> dict[str, int]:
    """Lift contig-keyed gene/BUSCO counts onto `scaffold_N` names (proportional on split contigs)."""
    ctg_slices, scaf_lens = build_contig_to_scaffold_index(agp_path)
    out: dict[str, int] = {s: 0 for s in scaf_lens}
    for key, count in ctg_counts.items():
        if count <= 0:
            continue
        if key in out and key not in ctg_slices:
            out[key] += int(count)
            continue
        slices = ctg_slices.get(key, [])
        if not slices:
            continue
        if len(slices) == 1:
            scaf = slices[0][2]
            out[scaf] = out.get(scaf, 0) + int(count)
        else:
            best = max(slices, key=lambda sl: sl[1] - sl[0] + 1)
            out[best[2]] = out.get(best[2], 0) + int(count)
    return out


def lift_compleasm_table_to_scaffolds(full_table_tsv: str | Path, agp_path: str | Path) -> dict[str, int]:
    """Lift `Compleasm` `full_table.tsv` locus coordinates directly onto `scaffold_N` names."""
    p = Path(full_table_tsv)
    if not p.is_file():
        return {}
    ctg_slices, scaf_lens = build_contig_to_scaffold_index(agp_path)
    out: dict[str, int] = {s: 0 for s in scaf_lens}
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in lines[1:]:
        cols = ln.split("\t")
        if len(cols) < 3 or cols[1] not in ("Single", "Duplicated"):
            continue
        seq_id = cols[2]
        if seq_id in out and seq_id not in ctg_slices:
            out[seq_id] += 1
            continue
        slices = ctg_slices.get(seq_id, [])
        if not slices:
            continue
        if len(cols) >= 5 and cols[3].isdigit() and cols[4].isdigit():
            mid = (int(cols[3]) + int(cols[4])) // 2
            placed = False
            for cbeg, cend, scaf, _, _, _ in slices:
                if cbeg <= mid <= cend:
                    out[scaf] = out.get(scaf, 0) + 1
                    placed = True
                    break
            if not placed:
                out[slices[0][2]] = out.get(slices[0][2], 0) + 1
        else:
            out[slices[0][2]] = out.get(slices[0][2], 0) + 1
    return out


def lift_contig_bed_to_scaffolds(
    ctg_bed: str | Path,
    agp_path: str | Path,
    out_scaf_bed: str | Path,
) -> Path:
    """Lift 0-based half-open contig BED intervals (`lowQ.bed`) through an AGP onto `scaffold_N` coordinates."""
    ctg_slices, scaf_lens = build_contig_to_scaffold_index(agp_path)
    out_p = Path(out_scaf_bed)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lifted_rows: list[tuple[str, int, int, str]] = []

    for ln in Path(ctg_bed).read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        if len(cols) < 3:
            continue
        cname = cols[0]
        beg0, end0 = int(cols[1]), int(cols[2])
        rest = "\t".join(cols[3:]) if len(cols) > 3 else ""
        if end0 <= beg0:
            continue
        if cname in scaf_lens and cname not in ctg_slices:
            lifted_rows.append((cname, max(0, beg0), min(scaf_lens[cname], end0), rest))
            continue
        q_beg1, q_end1 = beg0 + 1, end0
        for cbeg1, cend1, scaf, sbeg1, send1, orient in ctg_slices.get(cname, []):
            ov_beg1 = max(q_beg1, cbeg1)
            ov_end1 = min(q_end1, cend1)
            if ov_beg1 > ov_end1:
                continue
            if orient == "-":
                s_beg1 = send1 - (ov_end1 - cbeg1)
                s_end1 = send1 - (ov_beg1 - cbeg1)
            else:
                s_beg1 = sbeg1 + (ov_beg1 - cbeg1)
                s_end1 = sbeg1 + (ov_end1 - cbeg1)
            lifted_rows.append((scaf, s_beg1 - 1, s_end1, rest))

    with open(out_p, "w", encoding="utf-8") as fo:
        for scaf, b0, e0, rest in lifted_rows:
            if rest:
                fo.write(f"{scaf}\t{b0}\t{e0}\t{rest}\n")
            else:
                fo.write(f"{scaf}\t{b0}\t{e0}\n")
    return out_p


def project_pairs_to_scaffolds(
    in_ctg_pairs: str | Path,
    agp_path: str | Path,
    out_scaf_pairs: str | Path,
    *,
    out_scaf_contacts: str | Path | None = None,
    macro_min_bp: int = 5_000_000,
) -> dict[str, float]:
    """Project contig-keyed `.pairs` into scaffold coordinates via C99 `asm_hic_core --lift-agp` and return `contacts_map`."""
    bins = ensure_asm_native_bins()
    asm_hic = bins["asm_hic_core"]
    out_p = Path(out_scaf_pairs)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    contacts_p = Path(out_scaf_contacts) if out_scaf_contacts is not None else out_p.with_suffix(".scaf_contacts.tsv")
    cmd = [
        str(asm_hic),
        "--lift-agp",
        str(agp_path),
        "--in-pairs",
        str(in_ctg_pairs),
        "--out-pairs",
        str(out_p),
        "--out-contacts",
        str(contacts_p),
        "--macro-min-bp",
        str(int(macro_min_bp)),
    ]
    subprocess.run(cmd, check=True)
    out_map: dict[str, float] = {}
    if contacts_p.is_file():
        for row in csv.DictReader(contacts_p.read_text(encoding="utf-8").splitlines(), delimiter="\t"):
            out_map[row["contig"]] = float(row.get("trans_macro_per_kb") or 0.0)
        if out_scaf_contacts is None:
            contacts_p.unlink(missing_ok=True)
    return out_map


def trim_agp_scaffold_intervals(
    rows: list[dict[str, Any]],
    keep_spans_0based: Mapping[str, tuple[int, int]],
) -> list[dict[str, Any]]:
    """Trim terminal coordinates of AGP rows according to 0-based ``(keep_beg0, keep_end0)`` scaffold slices."""
    if not keep_spans_0based:
        return [dict(r) for r in rows]
    out: list[dict[str, Any]] = []
    for r in rows:
        scaf = str(r["object"])
        if scaf not in keep_spans_0based:
            out.append(dict(r))
            continue
        kb0, ke0 = keep_spans_0based[scaf]
        if ke0 <= kb0:
            continue
        kb1, ke1 = kb0 + 1, ke0
        obeg, oend = int(r["object_beg"]), int(r["object_end"])
        ov_beg = max(obeg, kb1)
        ov_end = min(oend, ke1)
        if ov_beg > ov_end:
            continue
        cut_l = ov_beg - obeg
        cut_r = oend - ov_end
        nr = dict(r)
        if nr["part_type"] in ("N", "U"):
            nr["gap_length"] = ov_end - ov_beg + 1
        else:
            cbeg, cend = int(nr["component_beg"]), int(nr["component_end"])
            if nr.get("orientation", "+") == "-":
                nr["component_cend_tmp"] = cend - cut_l
                nr["component_beg"] = cbeg + cut_r
                nr["component_end"] = nr.pop("component_cend_tmp")
            else:
                nr["component_beg"] = cbeg + cut_l
                nr["component_end"] = cend - cut_r
        out.append(nr)
    return out


def apply_agp_edit(rows: list[dict[str, Any]], action: str, args: list[str]) -> tuple[list[dict[str, Any]], str]:
    """Apply zero-byte AGP curation edit (`break`, `invert`, `join`) in memory."""
    if action == "break":
        if len(args) < 2:
            raise ValueError("agp:break requires <scaffold>:<part_number>")
        target_obj, part_no = args[0], int(args[1])
        new_rows: list[dict[str, Any]] = []
        found = False
        for r in rows:
            if r["object"] == target_obj:
                if int(r["part_number"]) < part_no:
                    new_rows.append(dict(r, object=f"{target_obj}_a"))
                elif int(r["part_number"]) == part_no and r["part_type"] in ("N", "U"):
                    found = True
                    continue
                else:
                    found = True
                    new_rows.append(dict(r, object=f"{target_obj}_b"))
            else:
                new_rows.append(dict(r))
        if not found:
            raise ValueError(f"Scaffold {target_obj!r} part {part_no} not found in AGP")
        return new_rows, f"broke {target_obj} at part {part_no} -> {target_obj}_a, {target_obj}_b"

    if action == "invert":
        if len(args) < 2:
            raise ValueError("agp:invert requires <scaffold>:<part_number>")
        if len(args) >= 3 and args[2] not in ("+", "-"):
            raise ValueError(f"Invalid orientation {args[2]!r} for agp:invert (expected '+' or '-')")
        target_obj, part_no = args[0], int(args[1])
        explicit_orient = args[2] if len(args) >= 3 else None
        new_rows = []
        found = False
        for r in rows:
            nr = dict(r)
            if nr["object"] == target_obj and int(nr["part_number"]) == part_no and nr["part_type"] not in ("N", "U"):
                cur_or = str(nr.get("orientation", "+"))
                if cur_or not in ("+", "-"):
                    raise ValueError(f"Invalid component orientation {cur_or!r} in AGP for {target_obj!r} part {part_no}")
                nr["orientation"] = explicit_orient if explicit_orient is not None else ("-" if cur_or == "+" else "+")
                found = True
            new_rows.append(nr)
        if not found:
            raise ValueError(f"Component scaffold={target_obj!r} part={part_no} not found")
        return new_rows, f"inverted orientation of {target_obj} part {part_no}"

    if action == "join":
        if len(args) < 2:
            raise ValueError("agp:join requires <scaffold_a>:<scaffold_b>[:+|-]")
        if len(args) > 3:
            raise ValueError(f"Too many arguments for agp:join: {args!r}")
        obj_a, obj_b = args[0], args[1]
        if obj_a == obj_b:
            raise ValueError(f"Self-join rejected: cannot join scaffold {obj_a!r} with itself")
        orient_b = args[2] if len(args) >= 3 else "+"
        if orient_b not in ("+", "-"):
            raise ValueError(f"Invalid orientation {orient_b!r} for agp:join (expected '+' or '-')")
        parts_a = [dict(r) for r in rows if r["object"] == obj_a]
        parts_b = [dict(r) for r in rows if r["object"] == obj_b]
        if not parts_a or not parts_b:
            raise ValueError(f"Both {obj_a!r} and {obj_b!r} must exist in AGP")
        merged_name = f"{obj_a}_{obj_b}"
        existing_objs = {str(r["object"]) for r in rows}
        if merged_name in existing_objs:
            raise ValueError(f"Duplicate join rejected: merged scaffold {merged_name!r} already exists in AGP")
        for ra in parts_a:
            if ra["part_type"] in ("N", "U"):
                continue
            for rb in parts_b:
                if rb["part_type"] in ("N", "U"):
                    continue
                if str(ra["component_id"]) == str(rb["component_id"]):
                    ab, ae = int(ra["component_beg"]), int(ra["component_end"])
                    bb, be = int(rb["component_beg"]), int(rb["component_end"])
                    if max(ab, bb) <= min(ae, be):
                        raise ValueError(
                            f"Duplicate join rejected: {obj_a!r} and {obj_b!r} share component {ra['component_id']!r}"
                        )
        if orient_b == "-":
            parts_b = list(reversed(parts_b))
            for r in parts_b:
                if r["part_type"] not in ("N", "U"):
                    cur_or = str(r.get("orientation", "+"))
                    if cur_or not in ("+", "-"):
                        raise ValueError(f"Invalid component orientation {cur_or!r} in AGP for {obj_b!r}")
                    r["orientation"] = "-" if cur_or == "+" else "+"
        gap_rec = {
            "object": merged_name, "object_beg": 1, "object_end": 200, "part_number": 0,
            "part_type": "N", "gap_length": 200, "gap_type": "scaffold",
            "linkage": "yes", "linkage_evidence": "curation_join",
        }
        joined = [dict(r, object=merged_name) for r in parts_a] + [gap_rec] + [dict(r, object=merged_name) for r in parts_b]
        others = [dict(r) for r in rows if r["object"] not in (obj_a, obj_b)]
        return joined + others, f"joined {obj_a} + {obj_b}({orient_b}) -> {merged_name}"

    raise ValueError(f"Unsupported AGP action {action!r} (expected break, invert, or join)")


def _normalize_assemblyloop_query(contrast: str | None, mode: str = "auto") -> tuple[str, str, list[str], str]:
    raw = (contrast or "").strip()
    m = (mode or "auto").strip().lower()
    if not raw:
        if m == "decon":
            raw = "decon:all"
        elif m == "gaps":
            raw = "gaps:all"
        else:
            raw = "agp:summary"
    toks = [t.strip() for t in raw.split(":") if t.strip()]
    if m == "curate" and toks[0].lower() != "agp":
        toks = ["agp", *toks]
    elif m == "decon" and toks[0].lower() != "decon":
        toks = ["decon", *toks]
    elif m == "gaps" and toks[0].lower() != "gaps":
        toks = ["gaps", *toks]
    domain = toks[0].lower() if toks else "agp"
    subcmd = toks[1].lower() if len(toks) >= 2 else ("all" if domain in ("decon", "gaps") else "summary")
    rest = toks[2:]
    return domain, subcmd, rest, ":".join([domain, subcmd, *rest])


def _write_fasta_dict(records: list[tuple[str, str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fo:
        for sid, seq in records:
            fo.write(f">{sid}\n{seq}\n")


def _sync_decon_fasta_move(
    *,
    state_dir: Path,
    meta: dict[str, Any],
    hkey: str,
    target_scaf: str,
    to_cobiont: bool,
) -> None:
    if hkey not in ("hap1", "hap2"):
        raise ValueError(f"Unsupported haplotype key {hkey!r}")
    validated = _validate_state_meta_paths(state_dir, meta)
    nuc_fa = validated["primary_fasta_in_state"] if hkey == "hap1" else validated["hap2_fasta_in_state"]
    cob_fa = _safe_state_member_path(state_dir, f"{hkey}_cobionts.fa", f"{hkey}_cobionts.fa")
    agp_p = validated["primary_agp"] if hkey == "hap1" else validated["hap2_agp"]
    all_agp_p = _safe_state_member_path(state_dir, f"{hkey}_all.agp", f"{hkey}_all.agp")
    ctg_fa = _safe_state_member_path(state_dir, f"{hkey}_contigs.fa", f"{hkey}_contigs.fa")

    nuc_recs = [(sid, seq) for sid, seq, _ in read_fasta(nuc_fa)] if nuc_fa.is_file() and nuc_fa.stat().st_size > 0 else []
    cob_recs = [(sid, seq) for sid, seq, _ in read_fasta(cob_fa)] if cob_fa.is_file() and cob_fa.stat().st_size > 0 else []

    if to_cobiont:
        moved = [r for r in nuc_recs if r[0] == target_scaf]
        nuc_keep = [r for r in nuc_recs if r[0] != target_scaf]
        cob_keep = [r for r in cob_recs if r[0] != target_scaf] + moved
        _write_fasta_dict(nuc_keep, nuc_fa)
        _write_fasta_dict(cob_keep, cob_fa)
        if agp_p.is_file():
            rows = [r for r in parse_agp_rows(agp_p) if str(r["object"]) != target_scaf]
            write_agp_rows(rows, agp_p)
    else:
        moved = [r for r in cob_recs if r[0] == target_scaf]
        if not moved and all_agp_p.is_file() and ctg_fa.is_file():
            sub_rows = [r for r in parse_agp_rows(all_agp_p) if str(r["object"]) == target_scaf]
            if sub_rows:
                tag = hashlib.sha256(target_scaf.encode("utf-8", errors="replace")).hexdigest()[:12]
                tmp_agp = _safe_state_member_path(state_dir, f".rescue_{tag}.agp", f".rescue_{tag}.agp")
                tmp_fa = _safe_state_member_path(state_dir, f".rescue_{tag}.fa", f".rescue_{tag}.fa")
                write_agp_rows(sub_rows, tmp_agp)
                rebuild_fasta_from_agp(ctg_fa, tmp_agp, tmp_fa)
                moved = [(sid, seq) for sid, seq, _ in read_fasta(tmp_fa)]
                tmp_agp.unlink(missing_ok=True)
                tmp_fa.unlink(missing_ok=True)
        cob_keep = [r for r in cob_recs if r[0] != target_scaf]
        nuc_keep = [r for r in nuc_recs if r[0] != target_scaf] + moved
        _write_fasta_dict(nuc_keep, nuc_fa)
        _write_fasta_dict(cob_keep, cob_fa)
        if agp_p.is_file() and all_agp_p.is_file():
            cur_rows = [r for r in parse_agp_rows(agp_p) if str(r["object"]) != target_scaf]
            rescued_rows = [r for r in parse_agp_rows(all_agp_p) if str(r["object"]) == target_scaf]
            if rescued_rows:
                write_agp_rows(cur_rows + rescued_rows, agp_p)


def run_assemblyloop_warm_query(
    *,
    state_dir: Path,
    meta: dict[str, Any],
    contrast: str | None,
    actor: str,
    out_table: str | Path,
    out_verdict: str | Path,
    mode: str = "auto",
    hypothesis: str | None = None,
    alpha_budget: float = 0.05,
    out_report: str | Path | None = None,
    out_state_archive: str | Path | None = None,
    out_fasta: str | Path | None = None,
) -> dict[str, Any]:
    """Execute zero-network-byte warm inspection or stateful AGP/decon curation on an AssemblyLoop bundle."""
    t0 = time.time()
    validated = _validate_state_meta_paths(state_dir, meta)
    agp1_path = validated["primary_agp"]
    agp2_path = validated["hap2_agp"]
    decon1_path = validated["decon_audit"]
    decon2_path = validated["hap2_decon_audit"]
    nuc1_path = validated["primary_fasta_in_state"]
    nuc2_path = validated["hap2_fasta_in_state"]

    store = FocaloopStateStore(state_dir)
    ledger = HypothesisLedger.from_store(store, alpha_budget=alpha_budget)
    gsize = int(meta.get("genome_size_bp") or 0)

    domain, subcmd, rest, norm_contrast = _normalize_assemblyloop_query(contrast, mode=mode)

    detail = norm_contrast
    state_mutated = False

    if domain == "decon" and decon1_path.is_file():
        active_hkey = "hap1"
        active_decon = decon1_path
        df = pd.read_csv(active_decon, sep="\t")
        if subcmd in ("promote_cobiont", "rescue_host") and rest:
            target = rest[0]
            mask = df["contig"].astype(str) == target
            if not mask.any() and decon2_path.is_file():
                df2 = pd.read_csv(decon2_path, sep="\t")
                mask2 = df2["contig"].astype(str) == target
                if mask2.any():
                    active_hkey = "hap2"
                    active_decon = decon2_path
                    df = df2
                    mask = mask2
            if not mask.any():
                raise ValueError(f"Contig or scaffold {target!r} not found in decon_audit.tsv")
            new_v = "CONFIRMED_COBIONT" if subcmd == "promote_cobiont" else "HOST_RESCUED"
            df.loc[mask, "verdict"] = new_v
            df.loc[mask, "reason"] = f"manual_query_{subcmd}_by_{actor}"
            df.to_csv(active_decon, sep="\t", index=False)
            _sync_decon_fasta_move(
                state_dir=state_dir,
                meta=meta,
                hkey=active_hkey,
                target_scaf=target,
                to_cobiont=(subcmd == "promote_cobiont"),
            )
            if active_hkey == "hap1":
                meta["decon_counts"] = df["verdict"].value_counts().to_dict()
            state_mutated = True
            detail = f"{subcmd}:{target}->{new_v}"
        table = df
        est = float((table["verdict"] == "HOST_RESCUED").sum() + (table["verdict"] == "HOST_NUCLEAR").sum())
    elif domain == "gaps":
        if store.exists("residual_spans"):
            table = store.read("residual_spans").to_pandas().drop(columns=["kmer_sketch_u64"], errors="ignore")
        else:
            table = pd.DataFrame(columns=["run_id", "stream_tier", "byte_start", "byte_end", "residual_kind", "n_reads"])
        est = float(len(table))
    elif domain == "agp" and agp1_path.is_file():
        active_hkey = "hap1"
        active_agp = agp1_path
        if subcmd in ("break", "invert", "join") and rest:
            objs1 = {str(r["object"]) for r in parse_agp_rows(agp1_path)}
            if rest[0] not in objs1 and agp2_path.is_file():
                objs2 = {str(r["object"]) for r in parse_agp_rows(agp2_path)}
                if rest[0] in objs2:
                    active_hkey = "hap2"
                    active_agp = agp2_path
        rows = parse_agp_rows(active_agp)
        before_m = parse_agp_metrics(active_agp, gsize)
        if subcmd in ("break", "invert", "join"):
            rows, detail = apply_agp_edit(rows, subcmd, rest)
            write_agp_rows(rows, active_agp)
            all_agp = _safe_state_member_path(state_dir, f"{active_hkey}_all.agp", f"{active_hkey}_all.agp")
            if all_agp.is_file():
                all_rows, _ = apply_agp_edit(parse_agp_rows(all_agp), subcmd, rest)
                write_agp_rows(all_rows, all_agp)
            ctg_fa = _safe_state_member_path(state_dir, f"{active_hkey}_contigs.fa", f"{active_hkey}_contigs.fa")
            nuc_fa = nuc1_path if active_hkey == "hap1" else nuc2_path
            if ctg_fa.is_file():
                rebuild_fasta_from_agp(ctg_fa, active_agp, nuc_fa)
            state_mutated = True
        after_m = parse_agp_metrics(active_agp, gsize)
        table = pd.DataFrame([
            {"state": "before", **before_m},
            {"state": "after", **after_m},
        ])
        est = float(after_m["aun"])
    else:
        raise ValueError(
            f"Unsupported AssemblyLoop query {norm_contrast!r}. Use 'agp:summary', 'agp:break:<scaf>:<part>', "
            f"'agp:invert:<scaf>:<part>', 'agp:join:<scafA>:<scafB>', 'decon:all', "
            f"'decon:promote_cobiont:<scaf>', 'decon:rescue_host:<scaf>', or 'gaps:all'."
        )

    if state_mutated:
        if nuc1_path.is_file():
            meta["primary_stats"] = fasta_contiguity_stats(nuc1_path, gsize)
        if nuc2_path.is_file():
            meta["hap2_stats"] = fasta_contiguity_stats(nuc2_path, gsize)
        state_meta_p = _safe_state_member_path(state_dir, STATE_META, STATE_META)
        write_json(state_meta_p, meta)

    qid = f"q{(ledger._query_index + 1):04d}"
    spec = hypothesis or detail
    verdict = ledger.evaluate_query(
        qid,
        actor,
        spec,
        est,
        None,
        None,
        None,
        store=store,
        holdout_available=False,
        allow_reward=False,
        holdout_kind="non_inferential",
    )
    Path(out_table).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_table, sep="\t", index=False)

    out = {
        "tool": "focaloop",
        "command": "query",
        "engine": "assemblyloop",
        "mode": f"{domain}:{subcmd}",
        "detail": detail,
        "new_bytes": 0,
        "wall_seconds": round(time.time() - t0, 3),
        "verdict": verdict.__dict__,
    }
    write_json(out_verdict, out)

    if out_report:
        from ..reports import render_query_report

        vdict = {
            **verdict.__dict__,
            "wealth_after": verdict.alpha_wealth_after,
            "alpha_spent": verdict.alpha_allocated,
            "wall_seconds": out["wall_seconds"],
            "headline_metric": f"{domain}:{subcmd} ({est:,.1f})",
            "headline_detail": detail,
        }
        render_query_report(out_report, engine="AssemblyLoop", contrast_str=norm_contrast, verdict=vdict, table_df=table)

    if out_fasta:
        import shutil as _shutil

        out_fa_p = Path(out_fasta)
        out_fa_p.parent.mkdir(parents=True, exist_ok=True)
        if nuc1_path.is_file():
            _shutil.copy2(nuc1_path, out_fa_p)
        else:
            out_fa_p.write_text("", encoding="utf-8")

    if out_state_archive:
        pack_state(state_dir, out_state_archive)
    return out
