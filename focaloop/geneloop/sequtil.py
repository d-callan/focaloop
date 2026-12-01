"""Genome sequence access, translation and ORF utilities."""

from __future__ import annotations

from pathlib import Path
import threading

from .locus_zoom import _CODON_TABLE, STOP_CODONS

_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
_CANONICAL_SPLICE = {"GT-AG", "GC-AG", "AT-AC"}


def _cds_introns_canonical(
    genome: Genome,
    contig: str,
    strand: str,
    cds: list[tuple[int, int]] | tuple[tuple[int, int], ...],
) -> bool:
    """True when all internal introns of ``cds`` carry canonical splice motifs on ``strand``."""
    blocks = sorted(cds)
    for ( _, a), (b, _) in zip(blocks, blocks[1:]):
        if b - a < 4:
            return False
        d = genome.fetch(contig, a, a + 2).upper()
        ac = genome.fetch(contig, b - 2, b).upper()
        motif = f"{d}-{ac}" if strand != "-" else f"{revcomp(ac)}-{revcomp(d)}"
        if motif not in _CANONICAL_SPLICE:
            return False
    return True


def _edge_trunc_flags(
    genome: Genome,
    contig: str,
    strand: str,
    blocks: list[tuple[int, int]],
    edge_margin: int,
) -> tuple[bool, bool]:
    """Return ``(trunc_5p, trunc_3p)`` indicating whether ``blocks`` reach contig boundaries within ``edge_margin``."""
    L = genome.lengths.get(contig, 0)
    at_left = blocks[0][0] <= edge_margin
    at_right = L > 0 and blocks[-1][1] >= L - edge_margin
    return (at_left, at_right) if strand != "-" else (at_right, at_left)


def _both_trunc_open_span(u: str, min_cds_bp: int) -> tuple[int, int] | None:
    """Return ``(off, end_i)`` of the first valid open frame across a both-truncated spliced CDS, or None."""
    n = len(u)
    if n % 3 == 0 and n >= min_cds_bp and orf_status(u)["internal_stops"] == 0:
        return 0, n
    for off in range(3):
        end_i = n - ((n - off) % 3)
        sub = u[off:end_i]
        if len(sub) >= min_cds_bp and all(sub[i : i + 3] not in STOP_CODONS for i in range(0, len(sub), 3)):
            return off, end_i
    return None


def is_scaffold_edge_partial_cds(
    genome: Genome,
    contig: str,
    strand: str,
    cds: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    min_cds_bp: int = 150,
    min_exons: int = 2,
    cds_phase: int = 0,
) -> bool:
    """True for clean multi-exon coding models truncated directly at contig boundaries (start<=3 or end>=L-3)."""
    blocks = sorted(cds)
    if len(blocks) < min_exons:
        return False
    if sum(b - a for a, b in blocks) < min_cds_bp:
        return False
    u = genome.spliced(contig, strand, blocks).upper()
    rem = len(u) % 3
    edge_margin = 5 if rem == 0 else 3
    trunc_5p, trunc_3p = _edge_trunc_flags(genome, contig, strand, blocks, edge_margin)
    if not (trunc_5p or trunc_3p):
        return False
    if not _cds_introns_canonical(genome, contig, strand, blocks):
        return False
    ph = int(cds_phase or 0) % 3
    if ph != 0:
        if not trunc_5p:
            return False
        u_ph = u[ph:]
        rem_ph = len(u_ph) % 3
        if not trunc_3p:
            return (
                rem_ph == 0
                and len(u_ph) >= min_cds_bp
                and u_ph[-3:] in STOP_CODONS
                and all(u_ph[i : i + 3] not in STOP_CODONS for i in range(0, len(u_ph) - 3, 3))
            )
        if rem_ph == 0 and len(u_ph) >= min_cds_bp and orf_status(u_ph)["internal_stops"] == 0:
            return True
        sub = u_ph[: len(u_ph) - rem_ph]
        return len(sub) >= min_cds_bp and all(sub[i : i + 3] not in STOP_CODONS for i in range(0, len(sub), 3))
    if trunc_5p and trunc_3p:
        return _both_trunc_open_span(u, min_cds_bp) is not None
    if rem == 0:
        st = orf_status(u)
        return (
            st["internal_stops"] == 0
            and (st["has_start"] or trunc_5p)
            and (st["has_stop"] or trunc_3p)
        )
    if trunc_3p and not trunc_5p:
        sub = u[: len(u) - rem]
        if len(sub) < min_cds_bp or sub[:3] != "ATG":
            return False
        return all(sub[i : i + 3] not in STOP_CODONS for i in range(0, len(sub), 3))
    sub = u[rem:]
    if len(sub) < min_cds_bp or sub[-3:] not in STOP_CODONS:
        return False
    return all(sub[i : i + 3] not in STOP_CODONS for i in range(0, len(sub) - 3, 3))


def trim_partial_edge_cds(
    genome: Genome,
    contig: str,
    strand: str,
    cds: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    cds_phase: int = 0,
    min_cds_bp: int = 150,
    min_exons: int = 2,
) -> list[tuple[int, int]] | None:
    """Trim partial-codon overhang (and non-zero GTF phase) from a valid scaffold-edge partial CDS to frame=0."""
    blocks = sorted(cds)
    if not is_scaffold_edge_partial_cds(
        genome, contig, strand, blocks, min_cds_bp=min_cds_bp, min_exons=min_exons, cds_phase=cds_phase
    ):
        return None
    u = genome.spliced(contig, strand, blocks).upper()
    n = len(u)
    rem = n % 3
    ph = int(cds_phase or 0) % 3
    edge_margin = 5 if rem == 0 else 3
    trunc_5p, trunc_3p = _edge_trunc_flags(genome, contig, strand, blocks, edge_margin)
    if ph != 0:
        end_i = n - ((n - ph) % 3)
        out = project_tx_interval(blocks, strand, ph, end_i)
    elif trunc_5p and trunc_3p:
        span = _both_trunc_open_span(u, min_cds_bp)
        if span is None:
            return None
        out = blocks if span == (0, n) else project_tx_interval(blocks, strand, span[0], span[1])
    elif rem == 0:
        out = blocks
    elif trunc_3p and not trunc_5p:
        out = project_tx_interval(blocks, strand, 0, n - rem)
    else:
        out = project_tx_interval(blocks, strand, rem, n)
    if len(out) < min_exons:
        return None
    return out if is_scaffold_edge_partial_cds(
        genome, contig, strand, out, min_cds_bp=min_cds_bp, min_exons=min_exons, cds_phase=0
    ) else None


def revcomp(s: str) -> str:
    return s.translate(_COMP)[::-1]


def translate(nt: str) -> str:
    u = nt.upper()
    return "".join(_CODON_TABLE.get(u[i : i + 3], "X") for i in range(0, len(u) - 2, 3))


class Genome:
    """Indexed FASTA (pysam.FastaFile) with a tiny per-contig cache for synthetic tests."""

    def __init__(self, fasta: str | Path | None = None, seqs: dict[str, str] | None = None):
        self._seqs = seqs
        self._fa = None
        self._lock = threading.Lock()
        if fasta is not None:
            import pysam

            self._fa = pysam.FastaFile(str(fasta))
            self.lengths = dict(zip(self._fa.references, self._fa.lengths))
        else:
            self.lengths = {k: len(v) for k, v in (seqs or {}).items()}

    def fetch(self, contig: str, a: int, b: int) -> str:
        a = max(0, a)
        b = min(self.lengths.get(contig, b), b)
        if b <= a:
            return ""
        if self._seqs is not None:
            return self._seqs[contig][a:b]
        with self._lock:
            return self._fa.fetch(contig, a, b)

    def spliced(self, contig: str, strand: str, blocks: list[tuple[int, int]]) -> str:
        s = "".join(self.fetch(contig, a, b) for a, b in sorted(blocks))
        return revcomp(s) if strand == "-" else s


def orf_status(cds_nt: str) -> dict:
    """Validity of a CDS that should include its stop codon."""
    u = cds_nt.upper()
    n = len(u)
    has_start = u[:3] == "ATG"
    has_stop = n >= 3 and u[-3:] in STOP_CODONS
    internal = 0
    for i in range(0, n - 3, 3):
        if u[i : i + 3] in STOP_CODONS:
            internal += 1
    return {
        "len": n,
        "frame_ok": n % 3 == 0,
        "has_start": has_start,
        "has_stop": has_stop,
        "internal_stops": internal,
        "valid": has_start and has_stop and internal == 0 and n % 3 == 0 and n >= 6,
    }


def longest_orf(nt: str, min_aa: int = 50, require_atg: bool = True) -> tuple[int, int] | None:
    """Longest ATG..stop ORF on the given strand of ``nt``; returns (start, end incl stop) or None."""
    u = nt.upper()
    n = len(u)
    best = None
    best_len = 0
    for frame in range(3):
        start = None
        i = frame
        while i + 3 <= n:
            cod = u[i : i + 3]
            if start is None:
                if cod == "ATG" or (not require_atg and i == frame):
                    start = i
            if cod in STOP_CODONS:
                if start is not None:
                    ln = i + 3 - start
                    if ln > best_len:
                        best_len = ln
                        best = (start, i + 3)
                start = None
            i += 3
    if best is None or best_len // 3 - 1 < min_aa:
        return None
    return best


def best_open_orf(nt: str) -> tuple[int, int, int, int]:
    """Longest contiguous non-stop codon run across frames 0..2 (open 5'/3' ends) -> (aa_len, frame, tx_start, tx_end)."""
    u = nt.upper()
    n = len(u)
    best_aa = 0
    best_frame = 0
    best_s = 0
    best_e = 0
    for frame in range(3):
        run = 0
        run_s = frame
        i = frame
        while i + 3 <= n:
            if u[i : i + 3] in STOP_CODONS:
                if run > best_aa:
                    best_aa, best_frame, best_s, best_e = run, frame, run_s, i
                run = 0
                run_s = i + 3
            else:
                run += 1
            i += 3
        if run > best_aa:
            best_aa, best_frame, best_s, best_e = run, frame, run_s, run_s + 3 * run
    return best_aa, best_frame, best_s, best_e


def max_open_orf_aa(nt: str) -> int:
    """Maximum contiguous non-stop codon run across frames 0..2, allowing open 5' and 3' ends."""
    return best_open_orf(nt)[0]


def project_tx_interval(blocks: list[tuple[int, int]], strand: str, t0: int, t1: int) -> list[tuple[int, int]]:
    """Map transcript-coordinate interval [t0, t1) (5'->3' of the transcript) to genomic blocks."""
    segs = sorted(blocks)
    order = segs if strand != "-" else list(reversed(segs))
    out = []
    pos = 0
    for a, b in order:
        ln = b - a
        s0, s1 = max(t0, pos), min(t1, pos + ln)
        if s0 < s1:
            if strand != "-":
                out.append((a + (s0 - pos), a + (s1 - pos)))
            else:
                out.append((b - (s1 - pos), b - (s0 - pos)))
        pos += ln
    return sorted(out)


def genomic_to_tx(blocks: list[tuple[int, int]], strand: str, g: int) -> int | None:
    """Transcript offset of genomic base g (None if g not in blocks)."""
    segs = sorted(blocks)
    order = segs if strand != "-" else list(reversed(segs))
    pos = 0
    for a, b in order:
        if a <= g < b:
            return pos + (g - a if strand != "-" else b - 1 - g)
        pos += b - a
    return None


MAX_LOCAL_ORF_EXT_BP = 90  # Strict <= 90 nt splice-safe local ORF start/stop repair ceiling


def _get_junction_splice_index(
    junctions, min_support: int = 1
) -> tuple[dict[tuple[str, str], frozenset[int]], dict[tuple[str, str], frozenset[int]], frozenset[str]]:
    """Return cached `(acceptors_by_cs, donors_by_cs, contigs_with_juncs)` on `junctions` for O(1) splice checks."""
    if junctions is None:
        return {}, {}, frozenset()
    ua_obj = getattr(junctions, "ua", ())
    tot_obj = getattr(junctions, "total", ())
    rev_id = int(getattr(junctions, "_rev", 0))
    key = (int(min_support), len(ua_obj), len(tot_obj), len(getattr(junctions, "run_ids", ())), rev_id)
    cache = getattr(junctions, "_cached_splice_index_v2", None)
    if isinstance(cache, dict) and key in cache:
        return cache[key]
    acc_raw: dict[tuple[str, str], set[int]] = {}
    don_raw: dict[tuple[str, str], set[int]] = {}
    by_ctg = junctions.by_contig(min_support=min_support, canonical_only=True)
    ctg_set = frozenset(c for c, rows in by_ctg.items() if rows)
    for ctg, rows in by_ctg.items():
        for ja, jb, _jsup, jst in rows:
            if jst in ("+", "."):
                acc_raw.setdefault((ctg, "+"), set()).add(int(jb))
                don_raw.setdefault((ctg, "+"), set()).add(int(ja))
            if jst in ("-", "."):
                acc_raw.setdefault((ctg, "-"), set()).add(int(ja))
                don_raw.setdefault((ctg, "-"), set()).add(int(jb))
    res = (
        {k: frozenset(v) for k, v in acc_raw.items()},
        {k: frozenset(v) for k, v in don_raw.items()},
        ctg_set,
    )
    if not isinstance(cache, dict):
        cache = {}
        try:
            setattr(junctions, "_cached_splice_index_v2", cache)
        except Exception:
            return res
    cache[key] = res
    return res


def _junc_has_5p_acceptor(junctions, contig: str, strand: str, pos: int, min_support: int = 1) -> bool:
    """True when an empirical canonical RNA junction ends at 5' exon boundary ``pos``."""
    if junctions is None:
        return False
    acc_map, _don_map, _ctgs = _get_junction_splice_index(junctions, min_support=min_support)
    st_key = "-" if strand == "-" else "+"
    return int(pos) in acc_map.get((contig, st_key), ())


def _junc_has_3p_donor(junctions, contig: str, strand: str, pos: int, min_support: int = 1) -> bool:
    """True when an empirical canonical RNA junction begins at 3' exon boundary ``pos``."""
    if junctions is None:
        return False
    _acc_map, don_map, _ctgs = _get_junction_splice_index(junctions, min_support=min_support)
    st_key = "-" if strand == "-" else "+"
    return int(pos) in don_map.get((contig, st_key), ())


def _has_5p_splice_acceptor_motif(genome: Genome, contig: str, strand: str, pos: int) -> bool:
    """True when ``pos`` sits immediately downstream of a canonical '...AG' + polypyrimidine 3' splice acceptor."""
    L = genome.lengths.get(contig, 0)
    if strand != "-":
        if pos < 6 or genome.fetch(contig, pos - 2, pos).upper() != "AG":
            return False
        if genome.fetch(contig, pos - 3, pos).upper() == "ATG":
            return False
        tract = genome.fetch(contig, max(0, pos - 18), pos - 2).upper()
    else:
        if (L > 0 and pos + 6 > L) or revcomp(genome.fetch(contig, pos, pos + 2)).upper() != "AG":
            return False
        if revcomp(genome.fetch(contig, pos, pos + 3)).upper() == "ATG":
            return False
        tract = revcomp(genome.fetch(contig, pos + 2, min(L, pos + 18) if L > 0 else pos + 18)).upper()
    if len(tract) < 6:
        return False
    ct = sum(1 for b in tract if b in ("C", "T"))
    return (ct / float(len(tract))) >= 0.60


_CANONICAL_5P_DONOR_HEXAMERS = frozenset(
    {
        "GTAAGT",
        "GTGAGT",
        "GTATGT",
        "GTAAGA",
        "GTGAGA",
        "GTAAGC",
        "GTGAGC",
    }
)


def _has_strict_5p_donor_6bp(genome: Genome, contig: str, strand: str, pos: int) -> bool:
    """True when ``pos`` starts a canonical U2 or fungal ('GTATGT') 5' splice donor consensus."""
    L = genome.lengths.get(contig, 0)
    if strand != "-":
        if L > 0 and pos + 6 > L:
            return False
        hex6 = genome.fetch(contig, pos, pos + 6).upper()
    else:
        if pos < 6:
            return False
        hex6 = revcomp(genome.fetch(contig, pos - 6, pos)).upper()
    if len(hex6) < 6:
        return False
    return hex6 in _CANONICAL_5P_DONOR_HEXAMERS


def _extend_to_stop(
    genome: Genome,
    contig: str,
    strand: str,
    blocks: list[list[int]],
    max_ext: int,
    lo_bound: int,
    hi_bound: int,
    junctions=None,
) -> bool:
    """Extend ``blocks`` downstream <= 90 nt in-frame unless an empirical or canonical 5' splice donor intervenes."""
    eff_ext = max(0, min(int(max_ext), MAX_LOCAL_ORF_EXT_BP))
    if eff_ext < 3:
        return False
    st_key = "-" if strand == "-" else "+"
    _acc_map, don_map, _j_ctgs = _get_junction_splice_index(junctions, min_support=1)
    don_set = don_map.get((contig, st_key), frozenset())
    orig_end = blocks[-1][1] if strand != "-" else blocks[0][0]
    saved = orig_end

    # Guard phase-0/1/2 canonical 5' splice donors at the exon boundary (unless orig_end is already a stop codon)
    first_cod = (
        genome.fetch(contig, orig_end, orig_end + 3).upper()
        if strand != "-"
        else revcomp(genome.fetch(contig, max(0, orig_end - 3), orig_end)).upper()
    )
    if first_cod not in STOP_CODONS:
        b_pts = (orig_end, orig_end + 1, orig_end + 2) if strand != "-" else (orig_end, orig_end - 1, orig_end - 2)
        if any(_has_strict_5p_donor_6bp(genome, contig, strand, bp) for bp in b_pts):
            return False

    for _step in range(0, eff_ext, 3):
        if strand != "-":
            a = blocks[-1][1]
            if a + 3 > hi_bound:
                blocks[-1][1] = saved
                return False
            if don_set and ((a in don_set) or ((a + 1) in don_set) or ((a + 2) in don_set)):
                blocks[-1][1] = saved
                return False
            cod = genome.fetch(contig, a, a + 3).upper()
            if len(cod) < 3:
                blocks[-1][1] = saved
                return False
            if cod in STOP_CODONS:
                blocks[-1][1] = a + 3
                return True
            nxt_cod = genome.fetch(contig, a + 3, a + 6).upper()
            if _step > 0 and nxt_cod not in STOP_CODONS and any(
                _has_strict_5p_donor_6bp(genome, contig, strand, bp) for bp in (a, a + 1, a + 2)
            ):
                blocks[-1][1] = saved
                return False
            blocks[-1][1] = a + 3
        else:
            a = blocks[0][0]
            if a - 3 < lo_bound:
                blocks[0][0] = saved
                return False
            if don_set and ((a in don_set) or ((a - 1) in don_set) or ((a - 2) in don_set)):
                blocks[0][0] = saved
                return False
            cod = revcomp(genome.fetch(contig, a - 3, a)).upper()
            if len(cod) < 3:
                blocks[0][0] = saved
                return False
            if cod in STOP_CODONS:
                blocks[0][0] = a - 3
                return True
            nxt_cod = revcomp(genome.fetch(contig, max(0, a - 6), a - 3)).upper() if a >= 6 else ""
            if _step > 0 and nxt_cod not in STOP_CODONS and any(
                _has_strict_5p_donor_6bp(genome, contig, strand, bp) for bp in (a, a - 1, a - 2)
            ):
                blocks[0][0] = saved
                return False
            blocks[0][0] = a - 3
    if strand != "-":
        blocks[-1][1] = saved
    else:
        blocks[0][0] = saved
    return False


def _repair_start(
    genome: Genome,
    contig: str,
    strand: str,
    blocks: list[list[int]],
    seq: str,
    max_ext: int,
    lo_bound: int,
    hi_bound: int,
    partial_edge: bool = False,
    junctions=None,
) -> list[list[int]] | None:
    """Ensure ``blocks`` begins with an in-frame ATG by splice-safe upstream extension or <=15 bp trim."""
    if seq[:3].upper() == "ATG":
        return blocks
    eff_ext = max(0, min(int(max_ext), MAX_LOCAL_ORF_EXT_BP))
    found = False
    hit_open_edge = False
    L = genome.lengths.get(contig, 0)
    st_key = "-" if strand == "-" else "+"
    acc_map, _don_map, _j_ctgs = _get_junction_splice_index(junctions, min_support=1)
    acc_set = acc_map.get((contig, st_key), frozenset())
    p5_pos = blocks[0][0] if strand != "-" else blocks[-1][1]
    splice_blocked_5p = False
    b5_pts = (p5_pos, p5_pos - 1, p5_pos - 2) if strand != "-" else (p5_pos, p5_pos + 1, p5_pos + 2)
    if any(_has_5p_splice_acceptor_motif(genome, contig, strand, bp) for bp in b5_pts):
        splice_blocked_5p = True

    if not splice_blocked_5p and eff_ext >= 3:
        if strand != "-":
            a = blocks[0][0]
            for step in range(3, eff_ext + 3, 3):
                if a - step < lo_bound:
                    if lo_bound <= 3:
                        hit_open_edge = True
                    break
                cur_p = a - step
                if acc_set and (((cur_p + 3) in acc_set) or ((cur_p + 2) in acc_set) or ((cur_p + 1) in acc_set)):
                    splice_blocked_5p = True
                    break
                if any(_has_5p_splice_acceptor_motif(genome, contig, strand, bp) for bp in (cur_p + 3, cur_p + 2, cur_p + 1)):
                    splice_blocked_5p = True
                    break
                cod = genome.fetch(contig, cur_p, cur_p + 3).upper()
                if len(cod) < 3 or cod in STOP_CODONS:
                    break
                if cod == "ATG":
                    blocks[0][0] = cur_p
                    found = True
                    break
        else:
            b = blocks[-1][1]
            for step in range(3, eff_ext + 3, 3):
                if b + step > hi_bound:
                    if L > 0 and hi_bound >= L - 3:
                        hit_open_edge = True
                    break
                cur_p = b + step
                if acc_set and (((cur_p - 3) in acc_set) or ((cur_p - 2) in acc_set) or ((cur_p - 1) in acc_set)):
                    splice_blocked_5p = True
                    break
                if any(_has_5p_splice_acceptor_motif(genome, contig, strand, bp) for bp in (cur_p - 3, cur_p - 2, cur_p - 1)):
                    splice_blocked_5p = True
                    break
                cod = revcomp(genome.fetch(contig, cur_p - 3, cur_p)).upper()
                if len(cod) < 3 or cod in STOP_CODONS:
                    break
                if cod == "ATG":
                    blocks[-1][1] = cur_p
                    found = True
                    break
    if found:
        return blocks
    if splice_blocked_5p:
        return None
    s = seq.upper()
    pos = None
    max_trim = min(len(s) - 3, 18)  # <= 5 codons local 5' overhang trim only (never chop missing exons)
    for i in range(3, max_trim, 3):
        if s[i : i + 3] == "ATG":
            pos = i
            break
    if pos is None:
        return None
    at_5p_edge = (blocks[0][0] <= 3) if strand != "-" else (L > 0 and blocks[-1][1] >= L - 3)
    if partial_edge and hit_open_edge and at_5p_edge and pos > 3:
        return None
    tx_blocks = [tuple(b) for b in blocks]
    return [list(b) for b in project_tx_interval(tx_blocks, strand, pos, len(s))]


def prepare_partial_cds(
    genome: Genome,
    contig: str,
    strand: str,
    cds: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    min_cds_bp: int = 150,
    junctions=None,
    allow_3p_ext: bool = True,
) -> tuple[list[tuple[int, int]], int, bool, bool] | None:
    """Prepare a clean in-frame partial CDS ``(blocks, cds_phase, partial_5p, partial_3p)`` without fabricating intronic CDS."""
    blocks = sorted(cds)
    if not blocks or sum(b - a for a, b in blocks) < min_cds_bp:
        return None
    if len(blocks) >= 2 and not _cds_introns_canonical(genome, contig, strand, blocks):
        return None
    raw = genome.spliced(contig, strand, blocks).upper()
    n = len(raw)
    if n < min_cds_bp:
        return None

    # Try minimal 5' frame offset (0, 1, 2) + 3' remainder trim producing zero internal stops
    best_choice: tuple[int, int, int] | None = None  # (usable_bp, off_5p, end_tx)
    for off in (0, 1, 2):
        end_i = n - ((n - off) % 3)
        if end_i - off < min_cds_bp:
            continue
        sub = raw[off:end_i]
        has_internal = any(sub[i : i + 3] in STOP_CODONS for i in range(0, len(sub) - 3, 3))
        if has_internal:
            continue
        cand = (end_i - off, -off, off, end_i)
        if best_choice is None or cand > (best_choice[0], -best_choice[1], best_choice[1], best_choice[2]):
            best_choice = (end_i - off, off, end_i)
        if off == 0:
            break
    if best_choice is None:
        return None
    _usable, off_5p, end_tx = best_choice
    proj = project_tx_interval(blocks, strand, 0, end_tx) if end_tx < n else list(blocks)
    if len(proj) < len(blocks):
        return None

    # Attempt strict <= 45 bp splice-safe stop extension ONLY when allowed (not 3'-truncated missing exon)
    mut = [list(b) for b in proj]
    L = genome.lengths.get(contig, 0)
    hi_b = L if L > 0 else mut[-1][1] + MAX_LOCAL_ORF_EXT_BP
    cur_phased = genome.spliced(contig, strand, [tuple(b) for b in mut])[off_5p:].upper()
    if allow_3p_ext and cur_phased[-3:] not in STOP_CODONS:
        _extend_to_stop(genome, contig, strand, mut, 45, 0, hi_b, junctions=junctions)
    if off_5p == 0:
        cur_seq = genome.spliced(contig, strand, [tuple(b) for b in mut])
        if cur_seq[:3].upper() != "ATG":
            rep_s = _repair_start(
                genome, contig, strand, mut, cur_seq, 45, 0, hi_b, junctions=junctions
            )
            if rep_s is not None:
                mut = rep_s

    out_blocks = [tuple(b) for b in mut]
    spliced_ph = genome.spliced(contig, strand, out_blocks)[off_5p:].upper()
    if len(spliced_ph) < min_cds_bp or len(spliced_ph) % 3 != 0:
        return None
    if any(spliced_ph[i : i + 3] in STOP_CODONS for i in range(0, len(spliced_ph) - 3, 3)):
        return None
    p5 = off_5p != 0 or spliced_ph[:3] != "ATG"
    p3 = spliced_ph[-3:] not in STOP_CODONS
    return out_blocks, off_5p, p5, p3


def _repair_edge_partial_orf(
    genome: Genome,
    contig: str,
    strand: str,
    orig_blocks: list[list[int]],
    max_ext: int,
    lo_bound: int,
    hi_bound: int,
    junctions=None,
) -> list[tuple[int, int]] | None:
    """Validate/repair a multi-exon partial coding chain truncated directly at contig boundary."""
    blocks = [list(b) for b in orig_blocks]
    if len(blocks) < 2 or sum(b - a for a, b in blocks) < 150:
        return None
    L = genome.lengths.get(contig, 0)
    at_left = blocks[0][0] <= 3 and lo_bound <= 3
    at_right = L > 0 and blocks[-1][1] >= L - 3 and hi_bound >= L - 3
    trunc_5p = at_left if strand != "-" else at_right
    trunc_3p = at_right if strand != "-" else at_left
    if not (trunc_5p or trunc_3p):
        return None
    if not _cds_introns_canonical(genome, contig, strand, [tuple(b) for b in blocks]):
        return None

    seq = genome.spliced(contig, strand, [tuple(b) for b in blocks])
    rem = len(seq) % 3
    if trunc_3p and not trunc_5p:
        if rem:
            if strand != "-":
                if blocks[-1][1] - rem <= blocks[-1][0]:
                    return None
                blocks[-1][1] -= rem
            else:
                if blocks[0][0] + rem >= blocks[0][1]:
                    return None
                blocks[0][0] += rem
            seq = genome.spliced(contig, strand, [tuple(b) for b in blocks])
        repaired = _repair_start(
            genome, contig, strand, blocks, seq, max_ext, lo_bound, hi_bound, junctions=junctions
        )
        if repaired is None:
            return None
        blocks = repaired
    elif trunc_5p and not trunc_3p:
        if rem:
            if strand != "-":
                if blocks[0][0] + rem >= blocks[0][1]:
                    return None
                blocks[0][0] += rem
            else:
                if blocks[-1][1] - rem <= blocks[-1][0]:
                    return None
                blocks[-1][1] -= rem
            seq = genome.spliced(contig, strand, [tuple(b) for b in blocks])
        if seq[-3:].upper() not in STOP_CODONS:
            if not _extend_to_stop(
                genome, contig, strand, blocks, max_ext, lo_bound, hi_bound, junctions=junctions
            ):
                return None
    else:
        span = _both_trunc_open_span(seq.upper(), 150)
        if span is None:
            return None
        chosen = (
            [tuple(b) for b in blocks]
            if span == (0, len(seq))
            else project_tx_interval([tuple(b) for b in blocks], strand, span[0], span[1])
        )
        blocks = [list(b) for b in chosen]

    out = [tuple(b) for b in blocks]
    if len(out) < 2 or out[0][0] < lo_bound or (hi_bound > 0 and out[-1][1] > hi_bound):
        return None
    return out if is_scaffold_edge_partial_cds(genome, contig, strand, out) else None


def repair_orf(
    genome: Genome,
    contig: str,
    strand: str,
    cds: list[tuple[int, int]],
    max_ext: int = MAX_LOCAL_ORF_EXT_BP,
    bounds: tuple[int, int] | None = None,
    partial_edge: bool = False,
    junctions=None,
) -> list[tuple[int, int]] | None:
    """Extend a CDS chain within a local splice-safe window (<=45 bp) to an in-frame ATG and stop codon."""
    blocks = [list(b) for b in sorted(cds)]
    if not blocks:
        return None
    eff_ext = max(0, min(int(max_ext), MAX_LOCAL_ORF_EXT_BP))
    L = genome.lengths.get(contig, 0)
    lo_bound = 0 if bounds is None else max(0, int(bounds[0]))
    hi_bound = L if bounds is None else (min(L, int(bounds[1])) if L > 0 else int(bounds[1]))
    if bounds is not None and (blocks[0][0] < lo_bound or blocks[-1][1] > hi_bound):
        return None
    orig_blocks = [list(b) for b in blocks]
    seq = genome.spliced(contig, strand, [tuple(b) for b in blocks])
    if len(seq) % 3:
        return (
            _repair_edge_partial_orf(
                genome, contig, strand, orig_blocks, eff_ext, lo_bound, hi_bound, junctions=junctions
            )
            if partial_edge
            else None
        )
    if seq[-3:].upper() not in STOP_CODONS:
        if not _extend_to_stop(
            genome, contig, strand, blocks, eff_ext, lo_bound, hi_bound, junctions=junctions
        ):
            return (
                _repair_edge_partial_orf(
                    genome, contig, strand, orig_blocks, eff_ext, lo_bound, hi_bound, junctions=junctions
                )
                if partial_edge
                else None
            )
    seq = genome.spliced(contig, strand, [tuple(b) for b in blocks])
    repaired_start = _repair_start(
        genome,
        contig,
        strand,
        blocks,
        seq,
        eff_ext,
        lo_bound,
        hi_bound,
        partial_edge=partial_edge,
        junctions=junctions,
    )
    if repaired_start is None:
        return (
            _repair_edge_partial_orf(
                genome, contig, strand, orig_blocks, eff_ext, lo_bound, hi_bound, junctions=junctions
            )
            if partial_edge
            else None
        )
    out = [tuple(b) for b in repaired_start]
    if bounds is not None and (not out or out[0][0] < lo_bound or out[-1][1] > hi_bound):
        return None
    st = orf_status(genome.spliced(contig, strand, out))
    if st["valid"]:
        return out
    return (
        _repair_edge_partial_orf(
            genome, contig, strand, orig_blocks, eff_ext, lo_bound, hi_bound, junctions=junctions
        )
        if partial_edge
        else None
    )
