"""First-class architectural hooks for the 5 next-horizon Focaloop capabilities:

  1. BaitPrefilter        — Stage-0 pan-repository 31-mer bait pre-screening
  2. EqClassBackendProtocol & HolobiontLocusRegistry
                          — Pangenome graph / colored de Bruijn / holobiont support
  3. coalesce_residual_spans & apply_external_priors
                          — Retroactive cross-modal fusion + <2% residual re-streaming
  4. SteeringMask         — Real-time instrument ReadUntil / acquisition steering
  5. HypothesisLedger     — Reusable holdout + online alpha-investing for AI/human loops
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import threading
from typing import Any, Iterable, Iterator, Literal, Mapping, Protocol, Sequence, runtime_checkable
import warnings

import numpy as np
import pyarrow as pa

from . import blueprint as _blueprint_mod
from ._native_cache import _ensure_private_dir, resolve_user_cache_dir
from .state import (
    BAIT_PREFILTER_SCHEMA,
    FocaloopStateStore,
    GRAPH_LOCUS_MAP_SCHEMA,
    HYPOTHESIS_LEDGER_SCHEMA,
    RESIDUAL_SPANS_SCHEMA,
    STEERING_DECISION_SCHEMA,
)


def _install_packaged_blueprint_search_hook() -> None:
    """Ensure ``blueprint_search_path`` checks packaged ``focaloop/blueprints`` and ``sys.prefix`` installs."""
    if getattr(_blueprint_mod, "_packaged_search_installed", False):
        return
    orig_search = _blueprint_mod.blueprint_search_path

    def _extended_blueprint_search_path() -> list[Path]:
        paths = list(orig_search())
        pkg_bp = Path(_blueprint_mod.__file__).resolve().parent / "blueprints"
        prefix_bp = Path(sys.prefix) / "share" / "focaloop" / "blueprints"
        for extra in (pkg_bp, prefix_bp):
            if extra not in paths:
                paths.append(extra)
        return paths

    _blueprint_mod.blueprint_search_path = _extended_blueprint_search_path  # type: ignore[assignment]
    _blueprint_mod._packaged_search_installed = True  # type: ignore[attr-defined]


_install_packaged_blueprint_search_hook()

K_DEFAULT = 31
_LUT = np.full(256, 255, dtype=np.uint8)
for _ch, _v in (("A", 0), ("C", 1), ("G", 2), ("T", 3), ("a", 0), ("c", 1), ("g", 2), ("t", 3)):
    _LUT[ord(_ch)] = _v


def encode_canonical_kmers(seqs: Sequence[str], k: int = K_DEFAULT) -> tuple[np.ndarray, np.ndarray]:
    """Encode equal-padded sequence batch into canonical 2-bit uint64 k-mers (k <= 31)."""
    if k < 1 or k > 31:
        raise ValueError(f"k must be in [1, 31], got {k}")
    if not seqs:
        return np.zeros((0, 0), dtype=np.uint64), np.zeros((0, 0), dtype=bool)
    max_len = max(len(s) for s in seqs)
    n_win = max_len - k + 1
    if n_win <= 0:
        return np.zeros((len(seqs), 0), dtype=np.uint64), np.zeros((len(seqs), 0), dtype=bool)
    mask = np.uint64((1 << (2 * k)) - 1)
    buf = np.full((len(seqs), max_len), ord("N"), dtype=np.uint8)
    for i, s in enumerate(seqs):
        raw = np.frombuffer(s.encode("ascii", "replace"), dtype=np.uint8)
        buf[i, : raw.size] = raw
    codes = _LUT[buf]
    bad = codes == 255
    clean = np.where(bad, 0, codes).astype(np.uint64)
    fwd = np.zeros((len(seqs), n_win), dtype=np.uint64)
    rev = np.zeros((len(seqs), n_win), dtype=np.uint64)
    invalid = np.zeros((len(seqs), n_win), dtype=bool)
    for j in range(k):
        col = clean[:, j : j + n_win]
        fwd = (fwd << np.uint64(2)) | col
        rev = rev | ((np.uint64(3) - col) << np.uint64(2 * j))
        invalid |= bad[:, j : j + n_win]
    return np.minimum(fwd & mask, rev & mask), ~invalid


def build_kmer_bait(seqs: Iterable[str], k: int = K_DEFAULT) -> np.ndarray:
    """Sorted deduplicated canonical k-mer array from query or target sequences."""
    chunks: list[np.ndarray] = []
    for s in seqs:
        if len(s) >= k:
            codes, ok = encode_canonical_kmers([s], k=k)
            chunks.append(codes[ok])
    if not chunks:
        return np.zeros(0, dtype=np.uint64)
    return np.unique(np.concatenate(chunks))


# ============================================================================
# Hook 1: Stage-0 Live Pan-Repository Discovery Bait Pre-Filter
# ============================================================================


def _wilson_lower_95(hits: int, total: int) -> float:
    if total <= 0 or hits <= 0:
        return 0.0
    z = 1.959963984540054
    p = hits / total
    denom = 1.0 + (z * z) / total
    center = p + (z * z) / (2.0 * total)
    rad = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return max(0.0, (center - rad) / denom)


@dataclass(frozen=True)
class BaitHitSummary:
    query_name: str
    run_id: str
    stream_tier: str
    probe_bytes: int
    probe_reads: int
    hit_reads: int
    hit_rate: float
    wilson_ci95_low: float
    pass_gate: bool


class BaitPrefilter:
    """Stage-0 k-mer bait scanner for screening 1,000+ public SRA/ENA runs before alignment."""

    def __init__(
        self,
        query_name: str,
        bait_sequences: Sequence[str],
        k: int = K_DEFAULT,
        min_kmer_hits_per_read: int = 2,
        min_hit_reads: int = 2,
    ) -> None:
        self.query_name = query_name
        self.k = k
        self.min_kmer_hits_per_read = min_kmer_hits_per_read
        self.min_hit_reads = min_hit_reads
        self.bait = build_kmer_bait(bait_sequences, k=k)

    def screen_reads(
        self,
        run_id: str,
        reads: Sequence[str],
        probe_bytes: int,
        stream_tier: str = "ena_https_range",
        store: FocaloopStateStore | None = None,
    ) -> BaitHitSummary:
        n_reads = len(reads)
        if n_reads == 0 or self.bait.size == 0:
            summary = BaitHitSummary(self.query_name, run_id, stream_tier, probe_bytes, n_reads, 0, 0.0, 0.0, False)
        else:
            codes, ok = encode_canonical_kmers(reads, k=self.k)
            if codes.shape[1] == 0:
                hit_reads = 0
            else:
                matches = np.isin(codes, self.bait, assume_unique=False) & ok
                hit_reads = int(np.count_nonzero(matches.sum(axis=1) >= self.min_kmer_hits_per_read))
            rate = hit_reads / n_reads
            ci_low = _wilson_lower_95(hit_reads, n_reads)
            summary = BaitHitSummary(
                query_name=self.query_name,
                run_id=run_id,
                stream_tier=stream_tier,
                probe_bytes=probe_bytes,
                probe_reads=n_reads,
                hit_reads=hit_reads,
                hit_rate=rate,
                wilson_ci95_low=ci_low,
                pass_gate=hit_reads >= self.min_hit_reads,
            )
        if store is not None:
            store.append(
                "bait_prefilter",
                {
                    "query_name": [summary.query_name],
                    "run_id": [summary.run_id],
                    "stream_tier": [summary.stream_tier],
                    "probe_bytes": [summary.probe_bytes],
                    "probe_reads": [summary.probe_reads],
                    "hit_reads": [summary.hit_reads],
                    "hit_rate": [summary.hit_rate],
                    "wilson_ci95_low": [summary.wilson_ci95_low],
                    "pass_gate": [summary.pass_gate],
                },
                schema=BAIT_PREFILTER_SCHEMA,
            )
        return summary


# ============================================================================
# Hook 2: Reference-Free Pangenome Graph & Holobiont Equivalence-Class Backend
# ============================================================================


@dataclass(frozen=True)
class EqClassRecord:
    candidate_units: tuple[str, ...]
    candidate_orientations: tuple[bool, ...]
    aln_loglik: tuple[float, ...]
    fragment_count: int


@runtime_checkable
class EqClassBackendProtocol(Protocol):
    """Unified Stage-2 backend protocol across linear SAM/PAF, cDBG, and pangenome graphs."""

    backend_kind: Literal["linear_sam", "transcriptome_cdbg", "colored_dbg", "pangenome_graph"]

    def map_slice_to_eq_classes(
        self,
        r1_seqs: Sequence[str],
        r2_seqs: Sequence[str] | None = None,
    ) -> tuple[list[EqClassRecord], list[int]]:
        """Return `(eq_classes, residual_read_indices)` without collapsing sequence ties."""
        ...


class HolobiontLocusRegistry:
    """Tracks multi-strain, graph-snarl, plasmid, and cross-kingdom holobiont loci."""

    def __init__(self) -> None:
        self._rows: list[tuple[str, str, str, str, str, bool, int]] = []

    def register(
        self,
        unit_id: str,
        unit_kind: Literal["transcript", "gene_body", "cdbg_color", "vg_snarl", "plasmid_contig"],
        group_id: str,
        assembly_id: str,
        kingdom: Literal["host", "bacteria", "fungi", "virus", "protist", "archaea"],
        length_bp: int,
        hgt_mobile_flag: bool = False,
    ) -> None:
        self._rows.append((unit_id, unit_kind, group_id, assembly_id, kingdom, hgt_mobile_flag, length_bp))

    def to_arrow(self) -> pa.Table:
        cols = list(zip(*self._rows)) if self._rows else [(), (), (), (), (), (), ()]
        return pa.Table.from_pydict(
            {
                "unit_id": list(cols[0]),
                "unit_kind": list(cols[1]),
                "group_id": list(cols[2]),
                "assembly_id": list(cols[3]),
                "kingdom": list(cols[4]),
                "hgt_mobile_flag": list(cols[5]),
                "length_bp": list(cols[6]),
            },
            schema=GRAPH_LOCUS_MAP_SCHEMA,
        )

    def persist(self, store: FocaloopStateStore) -> Path:
        return store.write("graph_locus_map", self.to_arrow(), schema=GRAPH_LOCUS_MAP_SCHEMA)


# ============================================================================
# Hook 3: Retroactive Cross-Modal Fusion & Residual Unmapped Byte-Range Index
# ============================================================================


def _splitmix64(x: np.ndarray) -> np.ndarray:
    z = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return z ^ (z >> np.uint64(31))


def sketch_residual_kmers(seqs: Sequence[str], max_sketch: int = 32, k: int = K_DEFAULT) -> list[int]:
    """Bottom-k canonical 31-mer sketch so retroactive novel-locus queries match residual spans."""
    kmers = build_kmer_bait(seqs, k=k)
    if kmers.size == 0:
        return []
    hashes = _splitmix64(kmers)
    order = np.argsort(hashes)[:max_sketch]
    return [int(v) for v in np.sort(kmers[order])]


@dataclass(frozen=True)
class ResidualSpan:
    run_id: str
    stream_tier: str
    byte_start: int
    byte_end: int
    residual_kind: Literal["unmapped", "soft_clipped", "chimeric_split"]
    n_reads: int
    kmer_sketch_u64: tuple[int, ...]


def coalesce_residual_spans(
    run_id: str,
    stream_tier: str,
    read_offsets: Sequence[tuple[int, int, str]],
    residual_kind: Literal["unmapped", "soft_clipped", "chimeric_split"] = "unmapped",
    merge_gap_bytes: int = 65536,
    max_sketch: int = 32,
    store: FocaloopStateStore | None = None,
) -> list[ResidualSpan]:
    """Coalesce nearby unmapped/clipped read byte intervals (default 64 KiB bgzf block gap)."""
    if not read_offsets:
        return []
    ordered = sorted(read_offsets, key=lambda item: (item[0], item[1]))
    spans: list[ResidualSpan] = []
    cur_start, cur_end, first_seq = ordered[0]
    cur_seqs = [first_seq]
    for start, end, seq in ordered[1:]:
        if start - cur_end <= merge_gap_bytes:
            cur_end = max(cur_end, end)
            cur_seqs.append(seq)
        else:
            spans.append(
                ResidualSpan(
                    run_id=run_id,
                    stream_tier=stream_tier,
                    byte_start=cur_start,
                    byte_end=cur_end,
                    residual_kind=residual_kind,
                    n_reads=len(cur_seqs),
                    kmer_sketch_u64=tuple(sketch_residual_kmers(cur_seqs, max_sketch=max_sketch)),
                )
            )
            cur_start, cur_end, cur_seqs = start, end, [seq]
    spans.append(
        ResidualSpan(
            run_id=run_id,
            stream_tier=stream_tier,
            byte_start=cur_start,
            byte_end=cur_end,
            residual_kind=residual_kind,
            n_reads=len(cur_seqs),
            kmer_sketch_u64=tuple(sketch_residual_kmers(cur_seqs, max_sketch=max_sketch)),
        )
    )
    if store is not None:
        store.append(
            "residual_spans",
            {
                "run_id": [s.run_id for s in spans],
                "stream_tier": [s.stream_tier for s in spans],
                "byte_start": [s.byte_start for s in spans],
                "byte_end": [s.byte_end for s in spans],
                "residual_kind": [s.residual_kind for s in spans],
                "n_reads": [s.n_reads for s in spans],
                "kmer_sketch_u64": [list(s.kmer_sketch_u64) for s in spans],
            },
            schema=RESIDUAL_SPANS_SCHEMA,
        )
    return spans


def apply_external_priors(
    candidate_targets: Sequence[str],
    aln_loglik: Sequence[float],
    prior_log_weights: dict[str, float],
) -> np.ndarray:
    """Condition saved equivalence-class alignment log-likelihoods on cross-modal priors in log space."""
    if len(candidate_targets) != len(aln_loglik):
        raise ValueError("candidate_targets and aln_loglik must have identical length")
    if not candidate_targets:
        return np.zeros(0, dtype=np.float64)
    combined = np.array(
        [ll + prior_log_weights.get(t, 0.0) for t, ll in zip(candidate_targets, aln_loglik)],
        dtype=np.float64,
    )
    shift = np.max(combined)
    weights = np.exp(combined - shift)
    total = float(weights.sum())
    return weights / total if total > 0.0 else np.full(len(candidate_targets), 1.0 / len(candidate_targets))


# ============================================================================
# Hook 4: Real-Time Instrument Steering (ONT ReadUntil / Adaptive Acquisition)
# ============================================================================


class SteeringMask:
    """Compiles Stage-4/5 target sufficiency states into live ReadUntil masks and BED intervals."""

    def __init__(
        self,
        enrich_sequences: dict[str, str],
        deplete_sequences: dict[str, str],
        k: int = K_DEFAULT,
        min_hits: int = 2,
    ) -> None:
        self.k = k
        self.min_hits = min_hits
        self.enrich_targets = tuple(sorted(enrich_sequences))
        self.deplete_targets = tuple(sorted(deplete_sequences))
        self.enrich_kmers = build_kmer_bait(enrich_sequences.values(), k=k)
        raw_deplete = build_kmer_bait(deplete_sequences.values(), k=k)
        # Never eject a read sharing k-mers with an unsettled enrichment target
        self.deplete_kmers = np.setdiff1d(raw_deplete, self.enrich_kmers, assume_unique=True)
        self.halt_run = len(self.enrich_targets) == 0

    def decide_read_until(self, prefix_seq: str) -> Literal["accept", "unblock_eject", "neutral"]:
        if self.halt_run:
            return "unblock_eject"
        if len(prefix_seq) < self.k:
            return "neutral"
        codes, ok = encode_canonical_kmers([prefix_seq], k=self.k)
        valid = codes[ok]
        if valid.size == 0:
            return "neutral"
        if self.enrich_kmers.size > 0 and int(np.count_nonzero(np.isin(valid, self.enrich_kmers))) >= self.min_hits:
            return "accept"
        if self.deplete_kmers.size > 0 and int(np.count_nonzero(np.isin(valid, self.deplete_kmers))) >= self.min_hits:
            return "unblock_eject"
        return "neutral"

    def export_read_until_bed(
        self,
        coords: dict[str, tuple[str, int, int]],
        out_bed: str | Path,
    ) -> Path:
        path = Path(out_bed)
        lines: list[str] = []
        for tid in self.enrich_targets:
            if tid in coords:
                chrom, start, end = coords[tid]
                lines.append(f"{chrom}\t{start}\t{end}\t{tid}\tenrich\n")
        for tid in self.deplete_targets:
            if tid in coords:
                chrom, start, end = coords[tid]
                lines.append(f"{chrom}\t{start}\t{end}\t{tid}\tdeplete\n")
        path.write_text("".join(lines), encoding="utf-8")
        return path

    def record_telemetry(self, store: FocaloopStateStore, iteration: int, reason: str) -> Path:
        return store.append(
            "steering_decisions",
            {
                "iteration": [iteration],
                "n_enrich_targets": [len(self.enrich_targets)],
                "n_deplete_targets": [len(self.deplete_targets)],
                "n_enrich_kmers": [int(self.enrich_kmers.size)],
                "n_deplete_kmers": [int(self.deplete_kmers.size)],
                "halt_run": [self.halt_run],
                "reason": [reason],
            },
            schema=STEERING_DECISION_SCHEMA,
        )


# ============================================================================
# Hook 5: Interactive Hypothesis Search Ledger (Reusable Holdout + Alpha-Investing)
# ============================================================================


HoldoutKind = Literal[
    "biological_sample",
    "site_panel",
    "technical_split",
    "non_inferential",
    "primary_seed",
]


def is_holdout_block(run_id: str, block_index: int, holdout_fraction: float = 0.10, salt: str = "focaloop-v1") -> bool:
    """Deterministic block-level technical split keeping `holdout_fraction` of blocks out of discovery.

    Note: Block/read splits of the same biological libraries measure technical counting stability only
    (`holdout_kind='technical_split'`) and do not constitute independent biological replication.
    """
    if holdout_fraction <= 0.0:
        return False
    if holdout_fraction >= 1.0:
        return True
    digest = hashlib.blake2b(f"{salt}:{run_id}:{block_index}".encode("utf-8"), digest_size=8).digest()
    u = int.from_bytes(digest, "little") / float(1 << 64)
    return u < holdout_fraction


def partition_biological_holdout(
    samples_by_group: dict[str, Sequence[str]],
    *,
    min_per_arm: int = 6,
    holdout_fraction: float = 0.34,
    salt: str = "focaloop-bio-v1",
    sample_strata: Mapping[str, str] | None = None,
) -> tuple[dict[str, list[str]], dict[str, list[str]], str]:
    """Deterministically partition biological replicates per condition into discovery and biological holdout.

    When every condition in `samples_by_group` has at least `min_per_arm` (default 6, minimum 6) distinct
    biological samples, holds out at least 2 biological samples per arm while leaving at least 3 (and >=4 at
    6 per arm) discovery samples per arm and returns `holdout_kind='biological_sample'`.
    When `sample_strata` (e.g. batch or categorical covariate labels) has >=2 strata within an arm,
    stratifies holdout selection proportionally across strata so holdout and discovery preserve batch balance.
    When any arm has fewer than 6 biological samples, keeps all samples in discovery and returns
    `holdout_kind='technical_split'`.
    """
    cleaned: dict[str, list[str]] = {}
    for grp, sids in samples_by_group.items():
        uniq = [str(s) for s in dict.fromkeys(sids) if str(s)]
        if uniq:
            cleaned[str(grp)] = uniq
    eff_min = max(6, int(min_per_arm))
    if len(cleaned) < 2 or any(len(v) < eff_min for v in cleaned.values()):
        return (
            {g: list(v) for g, v in cleaned.items()},
            {g: [] for g in cleaned},
            "technical_split",
        )
    disc_out: dict[str, list[str]] = {}
    hold_out: dict[str, list[str]] = {}
    for grp, sids in cleaned.items():
        n_hold = max(2, min(len(sids) - 3, int(round(len(sids) * float(holdout_fraction)))))
        ranked = sorted(
            sids,
            key=lambda sid: hashlib.blake2b(f"{salt}:{grp}:{sid}".encode("utf-8"), digest_size=8).digest(),
        )
        by_stratum: dict[str, list[str]] = {}
        if sample_strata:
            for sid in ranked:
                st_lbl = str(sample_strata.get(sid, "") or "").strip()
                by_stratum.setdefault(st_lbl, []).append(sid)
        non_empty_strata = [k for k in by_stratum if k]
        if sample_strata and len(by_stratum) >= 2 and len(non_empty_strata) >= 1:
            ordered_st = sorted(by_stratum.keys())
            n_tot = len(sids)
            # Maximum holdout from each stratum leaves >=1 discovery sample whenever the stratum has >=2 samples
            caps = {st: (len(by_stratum[st]) - 1 if len(by_stratum[st]) >= 2 else 1) for st in ordered_st}
            quotas = {st: (len(by_stratum[st]) * n_hold) / float(n_tot) for st in ordered_st}
            alloc = {st: min(caps[st], int(math.floor(quotas[st]))) for st in ordered_st}
            rem_need = n_hold - sum(alloc.values())
            if rem_need > 0:
                rem_order = sorted(
                    ordered_st,
                    key=lambda st: (
                        -(quotas[st] - alloc[st]),
                        -len(by_stratum[st]),
                        hashlib.blake2b(f"{salt}:{grp}:stratum:{st}".encode("utf-8"), digest_size=8).digest(),
                    ),
                )
                for st in rem_order:
                    if rem_need <= 0:
                        break
                    if alloc[st] < caps[st]:
                        alloc[st] += 1
                        rem_need -= 1
            if rem_need > 0:
                for st in ordered_st:
                    while rem_need > 0 and alloc[st] < len(by_stratum[st]):
                        alloc[st] += 1
                        rem_need -= 1
            hold_set: set[str] = set()
            for st in ordered_st:
                hold_set.update(by_stratum[st][: alloc[st]])
        else:
            hold_set = set(ranked[:n_hold])
        hold_out[grp] = [s for s in sids if s in hold_set]
        disc_out[grp] = [s for s in sids if s not in hold_set]
    return disc_out, hold_out, "biological_sample"


def _canon_level_side(side: str) -> str:
    toks = sorted({t.strip() for t in str(side).split(",") if t.strip()})
    return ",".join(toks) if toks else str(side).strip()


def canonicalize_hypothesis_spec(spec: str) -> str:
    """Canonicalize contrast level order, subset clauses, and additive design terms for reward tracking.

    Ensures reversing ``treated:control`` to ``control:treated`` or permuting ``subset`` / ``design``
    clauses maps to the exact same canonical hypothesis key and cannot re-earn ``discovery_reward``.
    """
    raw = str(spec or "").strip()
    if not raw or raw.endswith((":primary_discovery", ":logan_primary")):
        return raw

    parts = [p.strip() for p in raw.split("|") if p.strip()]
    if not parts:
        return ""
    head = parts[0]
    focal_fac = ""
    raw_mods: list[str] = list(parts[1:])

    # Form 1: FUNC(inner) [tail], e.g. F_ST(site: Ghana vs Mali) > 0, meta_assoc(cond:A_vs_B:feat)
    m_fn = re.match(r"^([A-Za-z0-9_]+)\((.+)\)(.*)$", head)
    if m_fn:
        fn_name, inner, fn_tail = m_fn.group(1).strip(), m_fn.group(2).strip(), m_fn.group(3).strip()
        if ":" in inner:
            fac_part, rest_in = inner.split(":", 1)
            focal_fac = fac_part.strip()
            if "_vs_" in rest_in:
                pair_part, *extra_in = rest_in.split(":")
                sa, sb = pair_part.split("_vs_", 1)
                c_pair = "_vs_".join(sorted((_canon_level_side(sa), _canon_level_side(sb))))
                inner_c = ":".join([focal_fac, c_pair, *[e.strip() for e in extra_in if e.strip()]])
                head = f"{fn_name}({inner_c}){(' ' + fn_tail) if fn_tail else ''}".strip()
            elif " vs " in rest_in:
                sa, sb = rest_in.split(" vs ", 1)
                c_pair = " vs ".join(sorted((_canon_level_side(sa), _canon_level_side(sb))))
                head = f"{fn_name}({focal_fac}: {c_pair}){(' ' + fn_tail) if fn_tail else ''}".strip()
    elif ":" in head:
        # Form 2a: fac=A:B[:target...] or Form 2b: fac:A_vs_B[:target...] or Form 2c: A:B[:target...]
        h_toks = [t.strip() for t in head.split(":") if t.strip()]
        canon_h: list[str] = []
        idx_t = 0
        if len(h_toks) >= 2 and "=" in h_toks[0] and not h_toks[0].startswith(("subset=", "design=", "hypothesis=", "group=", "target=")):
            fac_raw, sa = h_toks[0].split("=", 1)
            sb = h_toks[1]
            focal_fac = fac_raw.strip()
            canon_h.append(focal_fac)
            canon_h.append("_vs_".join(sorted((_canon_level_side(sa), _canon_level_side(sb)))))
            idx_t = 2
        elif len(h_toks) >= 2 and "_vs_" in h_toks[1]:
            focal_fac = h_toks[0]
            sa, sb = h_toks[1].split("_vs_", 1)
            canon_h.append(focal_fac)
            canon_h.append("_vs_".join(sorted((_canon_level_side(sa), _canon_level_side(sb)))))
            idx_t = 2
        elif len(h_toks) >= 1 and "_vs_" in h_toks[0]:
            sa, sb = h_toks[0].split("_vs_", 1)
            canon_h.append("_vs_".join(sorted((_canon_level_side(sa), _canon_level_side(sb)))))
            idx_t = 1
        elif (
            len(h_toks) >= 2
            and "=" not in h_toks[0]
            and "=" not in h_toks[1]
            and len(h_toks) >= 3
            and h_toks[2].startswith(("group=", "target=", "subset=", "design=", "hypothesis=", "log2fc"))
        ):
            sa, sb = h_toks[0], h_toks[1]
            canon_h.append("_vs_".join(sorted((_canon_level_side(sa), _canon_level_side(sb)))))
            idx_t = 2

        for ht_s in h_toks[idx_t:]:
            if ht_s.startswith(("subset=", "design=", "hypothesis=")):
                raw_mods.append(ht_s)
            else:
                canon_h.append(ht_s)
        head = ":".join(canon_h)

    mod_out: list[str] = []
    for mod in raw_mods:
        if mod.startswith("subset="):
            sub_body = mod[len("subset=") :].strip()
            by_col: dict[str, set[str]] = {}
            for clause in re.split(r"[\s&]+", sub_body):
                if "=" not in clause:
                    continue
                ck, cv = clause.split("=", 1)
                ck_s = ck.strip()
                vals_s = {v.strip() for v in cv.split(",") if v.strip()}
                if ck_s and vals_s:
                    by_col.setdefault(ck_s, set()).update(vals_s)
            if by_col:
                mod_out.append("subset=" + "&".join(f"{k}={','.join(sorted(by_col[k]))}" for k in sorted(by_col)))
        elif mod.startswith("design="):
            d_body = mod[len("design=") :].strip()
            if d_body.startswith("~") and "*" not in d_body and ":" not in d_body:
                d_terms = sorted({re.sub(r"\s+", "", t) for t in d_body[1:].split("+") if t.strip()})
                if d_terms and not (len(d_terms) == 1 and focal_fac and d_terms[0] == focal_fac):
                    mod_out.append("design=~" + "+".join(d_terms))
            elif d_body:
                mod_out.append("design=" + re.sub(r"\s+", "", d_body))
        elif mod.startswith("hypothesis="):
            h_val = mod[len("hypothesis=") :].strip()
            if h_val:
                mod_out.append(f"hypothesis={h_val}")
        else:
            mod_out.append(mod)

    mod_out.sort()
    return "|".join([head, *mod_out])


_LINEAGE_LOCK = threading.Lock()


def _is_inside_tmpdir(cand: Path) -> bool:
    raw_tmp = os.environ.get("TMPDIR", "").strip()
    if not raw_tmp:
        return False
    try:
        tmp_r = Path(raw_tmp).resolve()
        cand_r = cand.resolve()
        return cand_r == tmp_r or tmp_r in cand_r.parents
    except OSError:
        return False


def _lineage_registry_path() -> Path | None:
    """Resolve a durable per-user 0700 lineage directory unaffected by per-job ``TMPDIR`` overrides."""
    explicit = os.environ.get("FOCALOOP_LEDGER_LINEAGE_DIR", "").strip()
    if explicit:
        try:
            return _ensure_private_dir(Path(explicit)) / "ledger_lineage.json"
        except OSError:
            return None

    uid = os.geteuid()
    candidates: list[Path] = []
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        xdg_p = Path(xdg) / "focaloop" / "ledger_lineage"
        if not _is_inside_tmpdir(xdg_p):
            candidates.append(xdg_p)
    try:
        home_p = Path.home() / ".cache" / "focaloop" / "ledger_lineage"
        if not _is_inside_tmpdir(home_p):
            candidates.append(home_p)
    except (RuntimeError, OSError):
        pass
    candidates.append(Path(f"/var/tmp/focaloop_lineage_{uid}"))

    for cand in candidates:
        try:
            return _ensure_private_dir(cand) / "ledger_lineage.json"
        except OSError:
            continue

    try:
        reg_dir = resolve_user_cache_dir("ledger_lineage", env_vars=("FOCALOOP_LEDGER_LINEAGE_DIR",))
        return reg_dir / "ledger_lineage.json"
    except OSError:
        return None


@contextmanager
def _locked_lineage_registry(reg_path: Path) -> Iterator[None]:
    """Serialize lineage registry access across both threads and OS processes via ``fcntl.flock``."""
    lock_path = reg_path.parent / ".ledger_lineage.lock"
    with _LINEAGE_LOCK:
        lock_fd: int | None = None
        try:
            flags = os.O_RDWR | os.O_CREAT
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            lock_fd = os.open(str(lock_path), flags, 0o600)
            os.fchmod(lock_fd, 0o600)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
        except OSError:
            if lock_fd is not None:
                try:
                    os.close(lock_fd)
                except OSError:
                    pass
                lock_fd = None
        try:
            yield
        finally:
            if lock_fd is not None:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(lock_fd)
                except OSError:
                    pass


def _read_lineage_registry(reg_path: Path) -> dict[str, dict[str, Any]]:
    try:
        lst = reg_path.lstat()
    except FileNotFoundError:
        return {}
    except OSError:
        return {}
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        return {}
    if lst.st_uid not in (os.geteuid(), os.getuid()) or (lst.st_mode & 0o077) != 0:
        return {}
    try:
        raw = json.loads(reg_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_lineage_registry(reg_path: Path, data: dict[str, dict[str, Any]]) -> None:
    tmp_path = reg_path.parent / f".ledger_lineage.{os.getpid()}.{threading.get_ident()}.json.tmp"
    try:
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, sort_keys=True)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, reg_path)
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _collect_ancestor_chain(
    parent_sha: str,
    prior_shas: Sequence[str],
    reg_data: dict[str, dict[str, Any]],
) -> list[str]:
    """Collect deduplicated ordered chain of ``parent_sha`` and all known ancestor archive SHAs."""
    chain: list[str] = []
    seen: set[str] = set()

    def _push(s: str) -> None:
        if s and s not in seen:
            seen.add(s)
            chain.append(s)

    _push(parent_sha)
    for anc in reversed(list(prior_shas)):
        _push(str(anc).strip())
    idx = 0
    while idx < len(chain) and len(chain) < 1024:
        cur = chain[idx]
        idx += 1
        ent = reg_data.get(cur)
        if isinstance(ent, dict):
            up = str(ent.get("parent_sha") or "").strip()
            if up:
                _push(up)
    return chain


@dataclass(frozen=True)
class QueryVerdict:
    query_index: int
    query_id: str
    actor: str
    hypothesis_spec: str
    discovery_estimate: float
    discovery_pvalue: float | None
    holdout_estimate: float | None
    holdout_pvalue: float | None
    alpha_allocated: float
    alpha_wealth_after: float
    confirmed: bool | None
    holdout_available: bool = True
    holdout_kind: str = "technical_split"
    technical_concordant: bool = False
    n_candidates_selected_from: int = 1
    selection_adjusted_pvalue: float | None = None
    parent_bundle_sha256: str = ""
    fork_detected: bool = False


class HypothesisLedger:
    """Online Generalized Alpha-Investing + Reusable Holdout guard for human/AI hypothesis loops."""

    def __init__(
        self,
        alpha_budget: float = 0.05,
        spend_fraction: float = 0.10,
        discovery_reward: float | None = None,
        holdout_alpha: float = 0.05,
    ) -> None:
        if not (0.0 < alpha_budget < 1.0):
            raise ValueError("alpha_budget must be in (0, 1)")
        self.alpha_budget = float(alpha_budget)
        self.wealth = float(alpha_budget)
        self.spend_fraction = float(spend_fraction)
        if discovery_reward is None:
            raw_reward = 0.04 * (self.alpha_budget / 0.05) if self.alpha_budget < 0.05 else 0.04
        else:
            raw_reward = float(discovery_reward)
            if raw_reward < 0.0:
                raise ValueError("discovery_reward must be >= 0")
        self.discovery_reward = min(raw_reward, self.alpha_budget)
        self.holdout_alpha = float(holdout_alpha)
        self._query_index = 0
        self._seen_specs: set[str] = set()
        self._seen_parent_hashes: set[str] = set()
        self._ancestor_shas: list[str] = []
        self.last_parent_bundle_sha256: str = ""

    @classmethod
    def from_store(cls, store: FocaloopStateStore, **kwargs: float) -> "HypothesisLedger":
        """Resume alpha-wealth, query index, and previously evaluated specs from ``hypothesis_ledger``."""
        ledger = cls(**kwargs)
        if store.exists("hypothesis_ledger"):
            tbl = store.read("hypothesis_ledger")
            if tbl.num_rows:
                w_last = tbl.column("alpha_wealth_after")[-1].as_py()
                if w_last is not None:
                    ledger.wealth = float(w_last)
                q_last = tbl.column("query_index")[-1].as_py()
                if q_last is not None:
                    ledger._query_index = int(q_last)
                for s in tbl.column("hypothesis_spec").to_pylist():
                    if s:
                        s_raw = str(s).strip()
                        if s_raw and not s_raw.endswith((":primary_discovery", ":logan_primary")):
                            ledger._seen_specs.add(canonicalize_hypothesis_spec(s_raw))
                if "parent_bundle_sha256" in tbl.column_names:
                    for p_val in tbl.column("parent_bundle_sha256").to_pylist():
                        if p_val:
                            p_s = str(p_val).strip()
                            if p_s:
                                if p_s not in ledger._seen_parent_hashes:
                                    ledger._ancestor_shas.append(p_s)
                                ledger._seen_parent_hashes.add(p_s)
                                ledger.last_parent_bundle_sha256 = p_s
        return ledger

    def evaluate_query(
        self,
        query_id: str,
        actor: str,
        hypothesis_spec: str,
        discovery_estimate: float,
        discovery_pvalue: float | None,
        holdout_estimate: float | None = None,
        holdout_pvalue: float | None = None,
        store: FocaloopStateStore | None = None,
        *,
        holdout_available: bool = True,
        allow_reward: bool = True,
        holdout_kind: str = "technical_split",
        holdout_non_inferential: bool = False,
        n_candidates_selected_from: int = 1,
        parent_bundle_sha256: str = "",
    ) -> QueryVerdict:
        self._query_index += 1
        spec_norm = str(hypothesis_spec or "").strip()
        spec_canon = canonicalize_hypothesis_spec(spec_norm)
        parent_sha = str(parent_bundle_sha256 or "").strip()
        prev_last_parent = self.last_parent_bundle_sha256
        is_primary_seed = (
            str(query_id) == "q0001"
            and str(actor).startswith("focaloop-")
            and spec_norm.endswith((":primary_discovery", ":logan_primary"))
        )
        eff_kind = str(holdout_kind or "technical_split").strip().lower()
        n_cand = max(1, int(n_candidates_selected_from or 1))

        d_est = (
            float(discovery_estimate)
            if discovery_estimate is not None and math.isfinite(float(discovery_estimate))
            else 0.0
        )

        if eff_kind == "non_inferential":
            if spec_canon:
                self._seen_specs.add(spec_canon)
            verdict = QueryVerdict(
                query_index=self._query_index,
                query_id=query_id,
                actor=actor,
                hypothesis_spec=hypothesis_spec,
                discovery_estimate=d_est,
                discovery_pvalue=None,
                holdout_estimate=None,
                holdout_pvalue=None,
                alpha_allocated=0.0,
                alpha_wealth_after=self.wealth,
                confirmed=None,
                holdout_available=False,
                holdout_kind="non_inferential",
                technical_concordant=False,
                n_candidates_selected_from=1,
                selection_adjusted_pvalue=None,
                parent_bundle_sha256=parent_sha,
                fork_detected=False,
            )
            if store is not None:
                store.append(
                    "hypothesis_ledger",
                    {
                        "query_index": [verdict.query_index],
                        "query_id": [verdict.query_id],
                        "actor": [verdict.actor],
                        "hypothesis_spec": [verdict.hypothesis_spec],
                        "discovery_estimate": [verdict.discovery_estimate],
                        "discovery_pvalue": [None],
                        "holdout_estimate": [None],
                        "holdout_pvalue": [None],
                        "alpha_allocated": [0.0],
                        "alpha_wealth_after": [verdict.alpha_wealth_after],
                        "confirmed": [None],
                        "holdout_kind": [verdict.holdout_kind],
                        "technical_concordant": [False],
                        "n_candidates_selected_from": [1],
                        "selection_adjusted_pvalue": [None],
                        "parent_bundle_sha256": [verdict.parent_bundle_sha256],
                        "fork_detected": [False],
                    },
                    schema=HYPOTHESIS_LEDGER_SCHEMA,
                )
            return verdict

        fork_detected = False
        reg_path: Path | None = None
        if parent_sha and not is_primary_seed:
            if parent_sha in self._seen_parent_hashes:
                fork_detected = True
            reg_path = _lineage_registry_path()
            if reg_path is not None:
                with _locked_lineage_registry(reg_path):
                    reg_data = _read_lineage_registry(reg_path)
                    prev_entry = reg_data.get(parent_sha)
                    if isinstance(prev_entry, dict):
                        if int(prev_entry.get("count", 0)) >= 1:
                            fork_detected = True
                        prev_w = prev_entry.get("min_wealth_after")
                        if isinstance(prev_w, (int, float)) and math.isfinite(float(prev_w)):
                            self.wealth = min(self.wealth, max(0.0, float(prev_w)))
                        for s_prev in prev_entry.get("seen_specs") or ():
                            if s_prev:
                                self._seen_specs.add(str(s_prev))
            if fork_detected:
                warnings.warn(
                    f"State archive sha256={parent_sha[:16]}... was already queried previously. "
                    "Re-querying an ancestor archive forks the alpha-wealth lineage, so discovery rewards are "
                    "suppressed and remaining wealth carries forward from the prior spend. Pass each query's "
                    "--out-state-archive into the next query instead.",
                    UserWarning,
                    stacklevel=2,
                )

        is_repeat_spec = bool(spec_canon and spec_canon in self._seen_specs)

        d_p = (
            float(discovery_pvalue)
            if discovery_pvalue is not None and math.isfinite(float(discovery_pvalue))
            else 1.0
        )
        d_p_adj = min(1.0, max(0.0, d_p) * float(n_cand))

        eff_holdout_avail = bool(
            holdout_available
            and not holdout_non_inferential
            and not is_primary_seed
            and holdout_estimate is not None
            and holdout_pvalue is not None
            and math.isfinite(float(holdout_estimate))
            and math.isfinite(float(holdout_pvalue))
        )

        if is_primary_seed:
            alpha_j = 0.0
            confirmed: bool | None = False
            tech_conc = False
            reward = 0.0
            h_est_out: float | None = None
            h_p_out: float | None = None
            eff_kind = "primary_seed"
        elif holdout_non_inferential:
            alpha_j = self.wealth * self.spend_fraction
            confirmed = False
            tech_conc = False
            reward = 0.0
            h_est_out = (
                float(holdout_estimate)
                if holdout_estimate is not None and math.isfinite(float(holdout_estimate))
                else None
            )
            h_p_out = None
            eff_kind = "non_inferential"
        else:
            alpha_j = self.wealth * self.spend_fraction
            if eff_holdout_avail:
                h_est_f = float(holdout_estimate)  # type: ignore[arg-type]
                h_p_f = float(holdout_pvalue)  # type: ignore[arg-type]
                same_sign = (d_est > 0.0 and h_est_f > 0.0) or (d_est < 0.0 and h_est_f < 0.0)
                is_bio_holdout = eff_kind in ("biological_sample",)
                if is_bio_holdout:
                    # One-sided directional holdout test at budgeted alpha_j:
                    # P(same_sign and two_sided_p <= 2 * alpha_j | D) = alpha_j under independent symmetric null.
                    h_alpha_eff = min(self.holdout_alpha, 2.0 * alpha_j)
                    confirmed = bool((d_p <= 0.05) and (h_p_f <= h_alpha_eff) and same_sign)
                    tech_conc = bool(confirmed or ((d_p_adj <= alpha_j) and (h_p_f <= self.holdout_alpha) and same_sign))
                else:
                    confirmed = False
                    tech_conc = bool((d_p_adj <= alpha_j) and (h_p_f <= self.holdout_alpha) and same_sign)
                reward = (
                    self.discovery_reward
                    if (confirmed and allow_reward and not is_repeat_spec and not fork_detected)
                    else 0.0
                )
                h_est_out = h_est_f
                h_p_out = h_p_f
            else:
                confirmed = False
                tech_conc = False
                reward = 0.0
                h_est_out = None
                h_p_out = None

        if spec_canon and not is_primary_seed:
            self._seen_specs.add(spec_canon)
        self.wealth = max(0.0, self.wealth - alpha_j + reward)

        if parent_sha and not is_primary_seed:
            prior_ancs = list(self._ancestor_shas)
            if parent_sha not in self._seen_parent_hashes:
                self._ancestor_shas.append(parent_sha)
            self._seen_parent_hashes.add(parent_sha)
            self.last_parent_bundle_sha256 = parent_sha
            if reg_path is not None:
                with _locked_lineage_registry(reg_path):
                    reg_data = _read_lineage_registry(reg_path)
                    cur_ent = dict(reg_data.get(parent_sha)) if isinstance(reg_data.get(parent_sha), dict) else {}
                    if prev_last_parent and prev_last_parent != parent_sha and not cur_ent.get("parent_sha"):
                        cur_ent["parent_sha"] = prev_last_parent
                    cur_ent["count"] = int(cur_ent.get("count", 0)) + 1
                    reg_data[parent_sha] = cur_ent

                    anc_chain = _collect_ancestor_chain(parent_sha, prior_ancs, reg_data)
                    for anc_sha in anc_chain:
                        ent_a = dict(reg_data.get(anc_sha)) if isinstance(reg_data.get(anc_sha), dict) else {}
                        prev_min_w = ent_a.get("min_wealth_after")
                        new_min_w = (
                            min(float(prev_min_w), self.wealth)
                            if isinstance(prev_min_w, (int, float)) and math.isfinite(float(prev_min_w))
                            else self.wealth
                        )
                        ent_a["min_wealth_after"] = float(new_min_w)
                        ent_a["count"] = int(ent_a.get("count", 0))
                        seen_a = set(ent_a.get("seen_specs") or ())
                        seen_a.update(self._seen_specs)
                        if len(seen_a) <= 2048:
                            ent_a["seen_specs"] = sorted(seen_a)
                        reg_data[anc_sha] = ent_a
                    _write_lineage_registry(reg_path, reg_data)

        verdict = QueryVerdict(
            query_index=self._query_index,
            query_id=query_id,
            actor=actor,
            hypothesis_spec=hypothesis_spec,
            discovery_estimate=d_est,
            discovery_pvalue=d_p,
            holdout_estimate=h_est_out,
            holdout_pvalue=h_p_out,
            alpha_allocated=alpha_j,
            alpha_wealth_after=self.wealth,
            confirmed=confirmed,
            holdout_available=eff_holdout_avail,
            holdout_kind=eff_kind,
            technical_concordant=tech_conc,
            n_candidates_selected_from=n_cand,
            selection_adjusted_pvalue=d_p_adj,
            parent_bundle_sha256=parent_sha,
            fork_detected=fork_detected,
        )
        if store is not None:
            store.append(
                "hypothesis_ledger",
                {
                    "query_index": [verdict.query_index],
                    "query_id": [verdict.query_id],
                    "actor": [verdict.actor],
                    "hypothesis_spec": [verdict.hypothesis_spec],
                    "discovery_estimate": [verdict.discovery_estimate],
                    "discovery_pvalue": [verdict.discovery_pvalue],
                    "holdout_estimate": [verdict.holdout_estimate],
                    "holdout_pvalue": [verdict.holdout_pvalue],
                    "alpha_allocated": [verdict.alpha_allocated],
                    "alpha_wealth_after": [verdict.alpha_wealth_after],
                    "confirmed": [verdict.confirmed],
                    "holdout_kind": [verdict.holdout_kind],
                    "technical_concordant": [verdict.technical_concordant],
                    "n_candidates_selected_from": [verdict.n_candidates_selected_from],
                    "selection_adjusted_pvalue": [verdict.selection_adjusted_pvalue],
                    "parent_bundle_sha256": [verdict.parent_bundle_sha256],
                    "fork_detected": [verdict.fork_detected],
                },
                schema=HYPOTHESIS_LEDGER_SCHEMA,
            )
        return verdict
