"""Unified target catalog: multi-strain prokaryotic CDS + decoys, or spliced eukaryotic cDNA + decoys.

Targets carry an ``assembly_id`` (strain / assembly of origin), a ``gene_id``, a
``transcript_id`` and a cross-assembly ``group_id`` (ortholog group, the
``tx2gene`` generalisation).  Grouping is done by exact sequence identity first,
then by reciprocal-best-hit alignment (libminimap2 ``asm20``), or from a
user-supplied TSV.  Decoys (intergenic, intron, genomic) absorb reads that do
not come from annotated transcripts so they cannot inflate gene counts.

Also provides the Soneson et al. 2015 ``tximport`` gene-level effective-length
offsets used by the DESeq2 adapters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Iterable, Iterator, Sequence
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

_GTF_ATTR_RE = re.compile(r'(\S+)\s+"([^"]*)"')
_COMP = str.maketrans("ACGTNacgtnRYKMSWBDHV", "TGCANtgcanYRMKSWVHDB")
DECOY_BIOTYPES = ("decoy_intergenic", "decoy_intron", "decoy_genomic")


def revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def _open_text(path: str | Path):
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path)


def _open_bytes(path: str | Path):
    p = str(path)
    return gzip.open(p, "rb") if p.endswith(".gz") else open(p, "rb")


def load_fasta(path: str | Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur: str | None = None
    buf = bytearray()
    with _open_bytes(path) as fh:
        for raw in fh:
            if raw.startswith(b">"):
                if cur is not None:
                    seqs[cur] = bytes(buf).upper().decode("latin-1")
                    buf.clear()
                hdr = raw[1:].strip()
                cur = hdr.split(None, 1)[0].decode("latin-1") if hdr else ""
            elif cur is not None:
                s = raw.strip()
                if s:
                    buf.extend(s)
        if cur is not None:
            seqs[cur] = bytes(buf).upper().decode("latin-1")
    return seqs


def write_fasta(path: str | Path, records: Iterable[tuple[str, str]], width: int = 0) -> None:
    with open(path, "w") as fh:
        for name, seq in records:
            fh.write(f">{name}\n")
            if width and width > 0:
                for i in range(0, len(seq), width):
                    fh.write(seq[i:i + width] + "\n")
            else:
                fh.write(seq + "\n")


@dataclass
class Feature:
    contig: str
    ftype: str
    start: int      # 1-based inclusive
    end: int
    strand: str
    attrs: dict[str, str]


def _parse_attrs(attr_s: str, is_gff3: bool) -> dict[str, str]:
    if is_gff3:
        out: dict[str, str] = {}
        for part in attr_s.split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                out[k.strip()] = v.strip()
        return out
    return dict(_GTF_ATTR_RE.findall(attr_s))


def iter_features(path: str | Path) -> Iterator[Feature]:
    """Iterate GTF or GFF3 features (gz-aware). Format is sniffed from the attribute column."""
    is_gff3 = str(path).endswith((".gff", ".gff3", ".gff.gz", ".gff3.gz"))
    with _open_text(path) as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            attrs = _parse_attrs(parts[8], is_gff3 or ("=" in parts[8] and '"' not in parts[8]))
            yield Feature(parts[0], parts[2], int(parts[3]), int(parts[4]), parts[6], attrs)


@dataclass
class Target:
    target_id: str
    assembly_id: str
    gene_id: str
    transcript_id: str
    group_id: str
    symbol: str
    biotype: str
    contig: str
    start_1b: int
    end_1b: int
    strand: str
    seq: str
    product: str = ""
    exons: list[tuple[int, int]] = field(default_factory=list)
    _seq_len: int = 0
    _cds_seq: str = ""
    _has_cds: bool = False

    def __post_init__(self) -> None:
        if self._seq_len <= 0 and self.seq:
            self._seq_len = len(self.seq)

    @property
    def length(self) -> int:
        return len(self.seq) if self.seq else self._seq_len

    @property
    def coding_seq(self) -> str:
        return self._cds_seq if self._cds_seq else self.seq

    @property
    def is_decoy(self) -> bool:
        return self.biotype in DECOY_BIOTYPES


@dataclass
class AssemblySpec:
    assembly_id: str
    fasta: str | Path
    annotation: str | Path
    only_genes: set[str] | None = None
    symbol_overrides: dict[str, str] = field(default_factory=dict)
    id_attr: tuple[str, ...] = ("locus_tag", "gene_id", "ID", "Name")


@dataclass
class ExtraWindow:
    """An explicit genomic window target (e.g. an operon intergenic junction)."""
    assembly_id: str
    contig: str
    start_1b: int
    end_1b: int
    strand: str
    target_name: str
    symbol: str
    biotype: str = "window"
    product: str = ""


def _strip_feature_prefix(val: str) -> str:
    if val.startswith(("gene:", "rna:", "transcript:", "CDS:")):
        return val.split(":", 1)[1]
    return val


def _gene_id_from(attrs: dict[str, str], id_attr: tuple[str, ...]) -> str:
    for k in id_attr:
        v = attrs.get(k)
        if v:
            return _strip_feature_prefix(v) if k == "ID" else v
    return ""


_GENE_CONTAINER_FTYPES = frozenset({"gene", "protein_coding_gene", "ncRNA_gene", "pseudogene"})
_SPECIFIC_NCRNA_FTYPES = frozenset({
    "rRNA", "tRNA", "snoRNA", "snRNA", "SRP_RNA", "RNase_P_RNA", "tmRNA",
    "miRNA", "lnc_RNA", "lncRNA", "scRNA", "piRNA", "ribozyme", "antisense_RNA",
    "vault_RNA", "Y_RNA",
})
_NON_GENE_FTYPES = frozenset({
    "region", "chromosome", "supercontig", "scaffold", "contig", "biological_region",
    "repeat_region", "cDNA_match", "match", "EST_match", "protein_match", "STS", "gap",
    "sequence_feature", "origin_of_replication", "mobile_genetic_element", "telomere",
    "centromere", "five_prime_UTR", "three_prime_UTR", "UTR", "start_codon", "stop_codon",
    "intron", "splice_site", "polyA_site", "promoter", "enhancer", "TF_binding_site",
})


def _extract_biotype(attrs: dict[str, str], ftype: str, parent_biotype: str = "") -> str:
    explicit = (
        attrs.get("transcript_biotype")
        or attrs.get("transcript_type")
        or attrs.get("gene_biotype")
        or attrs.get("gene_type")
        or attrs.get("biotype")
        or attrs.get("ebi_biotype")
        or ""
    ).strip()
    fl = ftype.lower()
    pl = parent_biotype.lower()
    is_pseudo = (
        attrs.get("pseudo", "").strip().lower() == "true"
        or "pseudogene" in fl
        or "pseudogenic" in fl
        or "pseudogene" in pl
    )
    if explicit:
        if is_pseudo and "pseudogene" not in explicit.lower() and explicit.lower() in ("protein_coding", "mrna"):
            return "pseudogene"
        return "lncRNA" if explicit == "lnc_RNA" else explicit
    if is_pseudo:
        if "rrna" in fl or "rrna" in pl:
            return "rRNA_pseudogene"
        if "trna" in fl or "trna" in pl:
            return "tRNA_pseudogene"
        if "snorna" in fl or "snorna" in pl:
            return "snoRNA_pseudogene"
        if "snrna" in fl or "snrna" in pl:
            return "snRNA_pseudogene"
        return "pseudogene"
    if ftype in _SPECIFIC_NCRNA_FTYPES:
        if not parent_biotype or pl in ("ncrna", "ncrna_gene", "non_coding", "rna", "protein_coding"):
            return "lncRNA" if ftype == "lnc_RNA" else ftype
    if parent_biotype:
        return "lncRNA" if parent_biotype == "lnc_RNA" else parent_biotype
    if ftype == "ncRNA_gene":
        return "ncRNA"
    if ftype == "protein_coding_gene":
        return "protein_coding"
    if ftype not in ("gene", "mRNA", "transcript", "CDS", "exon"):
        return "lncRNA" if ftype == "lnc_RNA" else ftype
    return "protein_coding"


# ---------------------------------------------------------------------------
# Prokaryotic mode
# ---------------------------------------------------------------------------

_PROK_TARGET_FTYPES = ("CDS", "rRNA", "tRNA", "tmRNA", "ncRNA", "lnc_RNA", "miRNA", "snoRNA", "snRNA", "SRP_RNA", "RNase_P_RNA", "pseudogenic_transcript", "pseudogenic_tRNA", "pseudogenic_rRNA")
_PROK_NONCODING_FTYPES = ("rRNA", "tRNA", "tmRNA", "ncRNA", "lnc_RNA", "miRNA", "snoRNA", "snRNA", "SRP_RNA", "RNase_P_RNA")
_PROK_PRODUCT_FTYPES = ("CDS", "transcript", "exon", "mRNA", "pseudogenic_transcript", "rRNA", "tRNA", "tmRNA", "ncRNA", "lnc_RNA", "miRNA", "snoRNA", "snRNA", "SRP_RNA", "RNase_P_RNA")


def _is_origin_wrap_pair(s0: int, e0: int, s1: int, e1: int, ctg_len: int) -> bool:
    if ctg_len < 200:
        return False
    lo_s, lo_e = (s0, e0) if s0 <= s1 else (s1, e1)
    hi_s, hi_e = (s1, e1) if s0 <= s1 else (s0, e0)
    return (
        lo_s <= 50
        and hi_e >= max(1, ctg_len - 50)
        and hi_s > lo_e + 50
        and (hi_s - lo_e) > min(5_000, ctg_len // 3)
    )


def _extract_prok_locus_seq(
    ctg: str,
    s_span: int,
    e_span: int,
    segs: list[tuple[int, int]],
    ex_by_tx: dict[str, list[tuple[int, int]]],
) -> tuple[str, int, int, list[tuple[int, int]]]:
    ctg_len = len(ctg)
    single_ex_span: tuple[int, int] | None = None
    if ex_by_tx:
        # Pick the longest distinct transcript exon chain rather than concatenating alternative TSS transcripts
        best_chain: list[tuple[int, int]] = []
        best_bp = -1
        for raw_chain in ex_by_tx.values():
            srt = sorted(set(raw_chain))
            merged_c: list[tuple[int, int]] = []
            for a, b in srt:
                if merged_c and a <= merged_c[-1][1] + 1:
                    merged_c[-1] = (merged_c[-1][0], max(merged_c[-1][1], b))
                else:
                    merged_c.append((a, b))
            bp = sum(
                (min(ctg_len, b) - max(0, a - 1)) if b <= ctg_len else ((ctg_len - max(0, a - 1)) + min(ctg_len, b - ctg_len))
                for a, b in merged_c
            )
            if bp > best_bp:
                best_bp = bp
                best_chain = merged_c
        if len(best_chain) >= 2:
            if len(best_chain) == 2 and _is_origin_wrap_pair(
                best_chain[0][0], best_chain[0][1], best_chain[1][0], best_chain[1][1], ctg_len
            ):
                ordered = [best_chain[1], best_chain[0]]
            else:
                ordered = best_chain
            pieces_ex: list[str] = []
            norm_ex: list[tuple[int, int]] = []
            for a, b in ordered:
                if b > ctg_len and ctg_len > 0:
                    wrap_e = min(ctg_len, b - ctg_len)
                    pieces_ex.append(ctg[max(0, a - 1) : ctg_len] + ctg[:wrap_e])
                    norm_ex.extend([(a, ctg_len), (1, wrap_e)])
                else:
                    pieces_ex.append(ctg[max(0, a - 1) : min(ctg_len, b)])
                    norm_ex.append((a, min(ctg_len, b)))
            raw = "".join(pieces_ex)
            return raw, norm_ex[0][0], norm_ex[-1][1], norm_ex
        if len(best_chain) == 1:
            single_ex_span = best_chain[0]
            s_span, e_span = best_chain[0]

    uniq_segs = sorted(set(segs)) if segs else [(s_span, e_span)]
    if len(uniq_segs) == 1:
        a, b = uniq_segs[0]
        if single_ex_span is not None:
            ex_a, ex_b = single_ex_span
            if not _is_origin_wrap_pair(a, b, ex_a, ex_b, ctg_len):
                a, b = min(a, ex_a), max(b, ex_b)
        elif (
            s_span > 0
            and e_span <= ctg_len
            and b <= ctg_len
            and s_span <= a
            and b <= e_span
            and (e_span - s_span) - (b - a) <= 10_000
        ):
            a, b = s_span, e_span
        if b > ctg_len and ctg_len > 0:
            wrap_end = min(ctg_len, b - ctg_len)
            raw = ctg[max(0, a - 1) : ctg_len] + ctg[:wrap_end]
            return raw, a, min(b, ctg_len + wrap_end), [(a, ctg_len), (1, wrap_end)]
        return ctg[max(0, a - 1) : min(ctg_len, b)], a, min(ctg_len, b), []

    if len(uniq_segs) == 2 and _is_origin_wrap_pair(
        uniq_segs[0][0], uniq_segs[0][1], uniq_segs[1][0], uniq_segs[1][1], ctg_len
    ):
        tail_seg, head_seg = uniq_segs[1], uniq_segs[0]
        raw = ctg[max(0, tail_seg[0] - 1) : min(ctg_len, tail_seg[1])] + ctg[max(0, head_seg[0] - 1) : min(ctg_len, head_seg[1])]
        return raw, tail_seg[0], head_seg[1], [tail_seg, head_seg]

    # Programmed frameshift or multi-segment prokaryotic CDS within the same local locus
    merged_s: list[tuple[int, int]] = []
    for a, b in uniq_segs:
        if merged_s and a <= merged_s[-1][1] + 1:
            merged_s[-1] = (merged_s[-1][0], max(merged_s[-1][1], b))
        else:
            merged_s.append((a, b))
    if len(merged_s) >= 2:
        raw = "".join(ctg[max(0, a - 1) : min(ctg_len, b)] for a, b in merged_s)
        return raw, merged_s[0][0], merged_s[-1][1], merged_s
    a0, b0 = merged_s[0]
    return ctg[max(0, a0 - 1) : min(ctg_len, b0)], a0, min(ctg_len, b0), []


def build_prokaryotic_targets(spec: AssemblySpec, genome: dict[str, str] | None = None) -> list[Target]:
    """One target per annotated prokaryotic locus (splicing intron-bearing tRNAs and origin-wrapping CDS)."""
    if genome is None:
        genome = load_fasta(spec.fasta)
    feats = list(iter_features(spec.annotation))
    genes: dict[str, Feature] = {}
    gene_span: dict[str, tuple[int, int]] = {}
    locus_meta: dict[str, tuple[str, str, int, int]] = {}
    cds_segs_by_gid: dict[str, list[tuple[int, int]]] = {}
    exon_ivs_by_tx: dict[str, dict[str, list[tuple[int, int]]]] = {}
    locus_group_keys: dict[str, set[str]] = {}
    gid_variants: dict[str, list[str]] = {}
    products: dict[str, str] = {}
    child_ftype: dict[str, str] = {}
    child_biotype: dict[str, str] = {}
    child_pseudo: set[str] = set()
    raw_id_to_gid: dict[str, str] = {}
    parent_of: dict[str, str] = {}

    def _alloc_unique_gid(base: str) -> str:
        if base not in locus_meta and base not in genes:
            return base
        k_dup = 2
        while f"{base}_dup{k_dup}" in locus_meta or f"{base}_dup{k_dup}" in genes:
            k_dup += 1
        return f"{base}_dup{k_dup}"

    for f in feats:
        if f.ftype in _NON_GENE_FTYPES:
            continue
        fid = f.attrs.get("ID", "")
        if fid and "Parent" in f.attrs:
            p0 = f.attrs["Parent"].split(",")[0].strip()
            if p0:
                parent_of[fid] = p0
        if f.ftype in _GENE_CONTAINER_FTYPES:
            base_gid = _gene_id_from(f.attrs, spec.id_attr)
            if not base_gid:
                continue
            if spec.only_genes is not None and base_gid not in spec.only_genes:
                continue
            ctg_len = len(genome.get(f.contig, ""))
            chosen_gid = ""
            for cand_g in gid_variants.get(base_gid, []):
                if cand_g not in locus_meta:
                    continue
                c_ctg, c_str, s0, e0 = locus_meta[cand_g]
                same_id = bool(fid and fid in locus_group_keys.get(cand_g, set()))
                if same_id or (
                    c_ctg == f.contig
                    and c_str == f.strand
                    and (
                        (max(s0, f.start) - min(e0, f.end) <= 5_000)
                        or _is_origin_wrap_pair(s0, e0, f.start, f.end, ctg_len)
                    )
                ):
                    chosen_gid = cand_g
                    break
            if not chosen_gid:
                chosen_gid = _alloc_unique_gid(base_gid)
                gid_variants.setdefault(base_gid, []).append(chosen_gid)
                genes[chosen_gid] = f
                gene_span[chosen_gid] = (f.start, f.end)
                locus_meta[chosen_gid] = (f.contig, f.strand, f.start, f.end)
            else:
                s0, e0 = gene_span[chosen_gid]
                new_s, new_e = (min(s0, f.start), max(e0, f.end))
                gene_span[chosen_gid] = (new_s, new_e)
                locus_meta[chosen_gid] = (f.contig, f.strand, new_s, new_e)
            if fid:
                raw_id_to_gid[fid] = chosen_gid
                locus_group_keys.setdefault(chosen_gid, set()).add(fid)
            raw_id_to_gid.setdefault(base_gid, chosen_gid)

    def _resolve_prok_gid(feat: Feature) -> tuple[str, bool]:
        cur = feat.attrs.get("Parent", "").split(",")[0].strip()
        seen_p: set[str] = set()
        last_anc = ""
        while cur and cur not in seen_p:
            seen_p.add(cur)
            last_anc = cur
            if cur in raw_id_to_gid:
                return raw_id_to_gid[cur], True
            stripped = _strip_feature_prefix(cur)
            if stripped in locus_meta or stripped in genes:
                return stripped, True
            cur = parent_of.get(cur, "")
        gid_direct = _gene_id_from(feat.attrs, spec.id_attr)
        if gid_direct:
            return gid_direct, False
        return (_strip_feature_prefix(last_anc) if last_anc else ""), False

    for f in feats:
        if f.ftype in _GENE_CONTAINER_FTYPES or f.ftype in _NON_GENE_FTYPES:
            continue
        base_gid, via_parent = _resolve_prok_gid(f)
        if not base_gid:
            continue
        if spec.only_genes is not None and base_gid not in spec.only_genes:
            continue
        fid = f.attrs.get("ID", "").strip()
        p_raw = f.attrs.get("Parent", "").split(",")[0].strip()
        tx_id_attr = f.attrs.get("transcript_id", "").strip()
        grp_tokens = {tok for tok in (fid, p_raw, tx_id_attr) if tok}
        ctg_len = len(genome.get(f.contig, ""))

        if via_parent and base_gid in locus_meta:
            gid = base_gid
        else:
            gid = ""
            for cand_g in gid_variants.get(base_gid, [base_gid] if base_gid in locus_meta else []):
                if cand_g not in locus_meta:
                    continue
                c_ctg, c_str, s0, e0 = locus_meta[cand_g]
                shared_tok = bool(grp_tokens & locus_group_keys.get(cand_g, set()))
                if c_ctg == f.contig and c_str == f.strand:
                    if shared_tok or (max(s0, f.start) - min(e0, f.end) <= 5_000) or _is_origin_wrap_pair(
                        s0, e0, f.start, f.end, ctg_len
                    ):
                        gid = cand_g
                        break
            if not gid:
                gid = _alloc_unique_gid(base_gid)
                gid_variants.setdefault(base_gid, []).append(gid)
                locus_meta[gid] = (f.contig, f.strand, f.start, f.end)

        locus_group_keys.setdefault(gid, set()).update(grp_tokens)
        if fid:
            raw_id_to_gid.setdefault(fid, gid)
        if tx_id_attr:
            raw_id_to_gid.setdefault(tx_id_attr, gid)
        raw_id_to_gid.setdefault(base_gid, gid)
        if f.attrs.get("pseudo", "").strip().lower() == "true" or "pseudogene" in f.ftype.lower() or "pseudogenic" in f.ftype.lower():
            child_pseudo.add(gid)
        cbt = (
            f.attrs.get("gene_biotype")
            or f.attrs.get("gene_type")
            or f.attrs.get("transcript_biotype")
            or f.attrs.get("transcript_type")
            or f.attrs.get("biotype")
            or f.attrs.get("ebi_biotype")
        )
        if cbt and gid not in child_biotype:
            child_biotype[gid] = cbt
        if f.ftype in _PROK_PRODUCT_FTYPES and "product" in f.attrs and gid not in products:
            products[gid] = f.attrs["product"]
        if f.ftype in _PROK_NONCODING_FTYPES and gid not in child_ftype:
            child_ftype[gid] = f.ftype
        if f.ftype == "exon":
            tx_k = tx_id_attr or p_raw or fid or gid
            exon_ivs_by_tx.setdefault(gid, {}).setdefault(tx_k, []).append((f.start, f.end))
        if f.ftype in _PROK_TARGET_FTYPES or f.ftype == "exon":
            if f.ftype in _PROK_TARGET_FTYPES:
                cds_segs_by_gid.setdefault(gid, []).append((f.start, f.end))
            if gid not in genes:
                genes[gid] = f
                gene_span[gid] = (f.start, f.end)
                c_ctg0, c_str0, ls0, le0 = locus_meta.get(gid, (f.contig, f.strand, f.start, f.end))
                if not _is_origin_wrap_pair(ls0, le0, f.start, f.end, ctg_len):
                    locus_meta[gid] = (c_ctg0, c_str0, min(ls0, f.start), max(le0, f.end))
            else:
                if genes[gid].ftype == "exon" and f.ftype in _PROK_TARGET_FTYPES:
                    genes[gid] = f
                if gid in gene_span and genes[gid].ftype not in _GENE_CONTAINER_FTYPES and f.contig == genes[gid].contig:
                    s0, e0 = gene_span[gid]
                    if not _is_origin_wrap_pair(s0, e0, f.start, f.end, ctg_len):
                        new_s, new_e = min(s0, f.start), max(e0, f.end)
                        gene_span[gid] = (new_s, new_e)
                        locus_meta[gid] = (f.contig, f.strand, new_s, new_e)

    out: list[Target] = []
    for gid, f in genes.items():
        ctg = genome.get(f.contig)
        if not ctg:
            continue
        s_span, e_span = gene_span.get(gid, (f.start, f.end))
        cds_segs_g = cds_segs_by_gid.get(gid, [])
        raw, s_span, e_span, used_exons = _extract_prok_locus_seq(
            ctg,
            s_span,
            e_span,
            cds_segs_g,
            exon_ivs_by_tx.get(gid, {}),
        )
        if not raw:
            continue
        seq = revcomp(raw) if f.strand == "-" else raw
        cds_only_seq = ""
        has_cds_flag = bool(cds_segs_g)
        if cds_segs_g:
            raw_cds, _, _, _ = _extract_prok_locus_seq(ctg, s_span, e_span, cds_segs_g, {})
            if raw_cds and len(raw_cds) != len(raw):
                cds_only_seq = revcomp(raw_cds) if f.strand == "-" else raw_cds
        p_bt = child_biotype.get(gid, "")
        if not p_bt and gid in child_ftype:
            p_bt = child_ftype[gid]
        attrs_merged = dict(f.attrs)
        if gid in child_pseudo:
            attrs_merged["pseudo"] = "true"
        eff_ftype = child_ftype.get(gid, f.ftype) if f.ftype in _GENE_CONTAINER_FTYPES else f.ftype
        biotype = _extract_biotype(attrs_merged, eff_ftype, parent_biotype=p_bt)
        sym = (
            spec.symbol_overrides.get(gid)
            or f.attrs.get("gene")
            or f.attrs.get("gene_name")
            or f.attrs.get("Name")
            or gid
        )
        out.append(Target(
            target_id=f"{spec.assembly_id}|{gid}", assembly_id=spec.assembly_id, gene_id=gid, transcript_id=gid,
            group_id="", symbol=sym, biotype=biotype, contig=f.contig, start_1b=s_span, end_1b=e_span,
            strand=f.strand, seq=seq, product=products.get(gid, ""), exons=used_exons,
            _cds_seq=cds_only_seq, _has_cds=has_cds_flag,
        ))
    return out


def build_intergenic_decoys(
    spec: AssemblySpec,
    gene_targets: list[Target],
    min_len: int = 150,
    chunk: int = 1500,
    use_ust_decoys: bool = False,
    genome: dict[str, str] | None = None,
) -> list[Target]:
    """Intergenic windows of the assembly (both strands implicit) as decoy targets."""
    if genome is None:
        genome = load_fasta(spec.fasta)
    by_ctg: dict[str, list[tuple[int, int]]] = {}
    tx_seqs: list[str] = []
    for t in gene_targets:
        if t.assembly_id == spec.assembly_id:
            by_ctg.setdefault(t.contig, []).append((t.start_1b, t.end_1b))
            tx_seqs.append(t.seq)
    if use_ust_decoys:
        from .ust_simplitigs import build_ust_decoy_simplitigs_chunked, pack_n_spacer_super_decoys

        raw_gaps: list[str] = []
        for ctg, seq in genome.items():
            ivs = sorted(by_ctg.get(ctg, []))
            cur = 1
            for s, e in ivs:
                if s - cur >= 31:
                    raw_gaps.append(seq[cur - 1:s - 1])
                cur = max(cur, e + 1)
            if len(seq) - cur + 1 >= 31:
                raw_gaps.append(seq[cur - 1:])
        simplitigs, _ = build_ust_decoy_simplitigs_chunked(raw_gaps, tx_seqs, k=31)
        super_seqs = pack_n_spacer_super_decoys(simplitigs, spacer_len=64, super_chunk_bp=262_144)
        out_ust: list[Target] = []
        for idx, s in enumerate(super_seqs):
            name = f"DECOY_UST_IG_{idx}"
            out_ust.append(Target(
                target_id=f"{spec.assembly_id}|{name}", assembly_id=spec.assembly_id, gene_id=name, transcript_id=name,
                group_id=f"DECOY_{spec.assembly_id}_{name}", symbol=name, biotype="decoy_intergenic", contig="UST",
                start_1b=1, end_1b=len(s), strand="+", seq=s,
            ))
        return out_ust
    out: list[Target] = []
    for ctg, seq in genome.items():
        ivs = sorted(by_ctg.get(ctg, []))
        cur = 1
        gaps: list[tuple[int, int]] = []
        for s, e in ivs:
            if s - cur >= min_len:
                gaps.append((cur, s - 1))
            cur = max(cur, e + 1)
        if len(seq) - cur + 1 >= min_len:
            gaps.append((cur, len(seq)))
        for gs, ge in gaps:
            for cs in range(gs, ge + 1, chunk):
                ce = min(ge, cs + chunk - 1)
                if ce - cs + 1 < min_len:
                    continue
                name = f"DECOY_IG_{ctg}_{cs}_{ce}"
                out.append(Target(
                    target_id=f"{spec.assembly_id}|{name}", assembly_id=spec.assembly_id, gene_id=name, transcript_id=name,
                    group_id=f"DECOY_{spec.assembly_id}_{name}", symbol=name, biotype="decoy_intergenic", contig=ctg,
                    start_1b=cs, end_1b=ce, strand="+", seq=seq[cs - 1:ce],
                ))
    return out


# ---------------------------------------------------------------------------
# Spliced eukaryotic mode
# ---------------------------------------------------------------------------

def _tx_keys(attrs: dict[str, str], alias_map: dict[str, str] | None = None) -> list[str]:
    # In GFF3, Parent links exon and CDS rows unambiguously to the parent mRNA/ncRNA ID
    parent = attrs.get("Parent", "")
    if parent:
        ps = [p.strip() for p in parent.split(",") if p.strip()]
        if ps:
            return [alias_map.get(p, p) if alias_map else p for p in ps]
    if attrs.get("transcript_id"):
        tid = attrs["transcript_id"].strip()
        if tid:
            return [alias_map.get(tid, tid) if alias_map else tid]
    return []


def _tx_key(attrs: dict[str, str]) -> str:
    ks = _tx_keys(attrs)
    return ks[0] if ks else ""


def build_spliced_transcripts(
    spec: AssemblySpec,
    min_exon_total: int = 30,
    genome: dict[str, str] | None = None,
) -> list[Target]:
    """Mature spliced cDNA for every transcript (exon chains when present, per-transcript CDS fallback)."""
    if genome is None:
        genome = load_fasta(spec.fasta)
    feats = list(iter_features(spec.annotation))
    exons: dict[str, list[tuple[int, int]]] = {}
    cds_ivs: dict[str, list[tuple[int, int]]] = {}
    tx_contig: dict[str, str] = {}
    tx_strand: dict[str, str] = {}
    tx_gene: dict[str, str] = {}
    tx_ftype: dict[str, str] = {}
    tx_attrs: dict[str, dict[str, str]] = {}
    tx_sym: dict[str, str] = {}
    tx_alias_to_canon: dict[str, str] = {}
    tx_display_id: dict[str, str] = {}
    gene_sym: dict[str, str] = {}
    gene_biotype: dict[str, str] = {}
    gene_pseudo: set[str] = set()
    gene_product: dict[str, str] = {}
    parent_of: dict[str, str] = {}
    gff3_gene_ids: dict[str, str] = {}
    standalone_loci: dict[str, Feature] = {}
    has_child_ids: set[str] = set()

    for f in feats:
        if f.ftype in _NON_GENE_FTYPES:
            continue
        a = f.attrs
        fid = a.get("ID", "").strip()
        parents = [p.strip() for p in a.get("Parent", "").split(",") if p.strip()]
        for p in parents:
            has_child_ids.add(p)
        if fid and parents:
            parent_of[fid] = parents[0]
        if f.ftype in _GENE_CONTAINER_FTYPES:
            gid = _gene_id_from(a, spec.id_attr)
            if gid:
                sym_val = spec.symbol_overrides.get(gid) or a.get("gene") or a.get("gene_name") or a.get("Name") or gid
                gene_sym[gid] = sym_val
                gbt = _extract_biotype(a, f.ftype)
                if gbt:
                    gene_biotype[gid] = gbt
                if a.get("pseudo", "").strip().lower() == "true" or "pseudogene" in f.ftype.lower() or "pseudogene" in gbt.lower():
                    gene_pseudo.add(gid)
                if fid:
                    gff3_gene_ids[fid] = gid
                gff3_gene_ids[gid] = gid
                if f.ftype in ("pseudogene", "ncRNA_gene") or a.get("pseudo", "").strip().lower() == "true":
                    standalone_loci[fid or gid] = f
        elif f.ftype not in ("exon", "CDS") and fid:
            tx_ftype[fid] = f.ftype
            tx_attrs[fid] = a
            tx_alias_to_canon[fid] = fid
            tid_attr = a.get("transcript_id", "").strip()
            if tid_attr:
                tx_alias_to_canon.setdefault(tid_attr, fid)
                tx_display_id[fid] = tid_attr
            tsym = a.get("gene") or a.get("gene_name") or a.get("Name") or ""
            if tsym and tsym != fid and not tsym.startswith(("transcript:", "rna:", "rna-")):
                tx_sym[fid] = tsym
            if f.ftype in _PROK_NONCODING_FTYPES or "pseudogen" in f.ftype.lower():
                standalone_loci.setdefault(fid, f)

    def _resolve_gid_from_raw(raw_tk: str) -> str:
        cur = tx_alias_to_canon.get(raw_tk, raw_tk)
        seen_c: set[str] = set()
        last_id = cur
        while cur and cur not in seen_c:
            seen_c.add(cur)
            last_id = cur
            if cur in gff3_gene_ids:
                return gff3_gene_ids[cur]
            stripped = _strip_feature_prefix(cur)
            if stripped in gene_sym or stripped in gene_biotype:
                return stripped
            nxt = parent_of.get(cur, "")
            if not nxt:
                break
            cur = nxt
        return _strip_feature_prefix(last_id)

    for fid_tx, attrs_tx in tx_attrs.items():
        gid_tx = attrs_tx.get("gene_id", "").strip() or _resolve_gid_from_raw(fid_tx)
        if gid_tx:
            tx_gene[fid_tx] = _strip_feature_prefix(gid_tx)

    for f in feats:
        if f.ftype in _NON_GENE_FTYPES or f.ftype in _GENE_CONTAINER_FTYPES:
            continue
        a = f.attrs
        if f.ftype not in ("exon", "CDS") and "ID" in a and "product" in a:
            rg = _resolve_gid_from_raw(a["ID"])
            if rg:
                gene_product.setdefault(rg, a["product"])
        elif f.ftype == "exon":
            tks = _tx_keys(a, tx_alias_to_canon)
            if not tks and a.get("gene_id"):
                tks = [a["gene_id"]]
            if not tks:
                continue
            gid = a.get("gene_id") or ""
            gbt = a.get("gene_biotype") or a.get("gene_type") or a.get("biotype") or a.get("ebi_biotype")
            if gid:
                if "gene_name" in a and gid not in gene_sym:
                    gene_sym[gid] = spec.symbol_overrides.get(gid) or a["gene_name"]
                if gbt and gid not in gene_biotype:
                    gene_biotype[gid] = gbt
            for tk in tks:
                exons.setdefault(tk, []).append((f.start, f.end))
                tx_contig.setdefault(tk, f.contig)
                tx_strand.setdefault(tk, f.strand)
                if gid:
                    tx_gene[tk] = gid
                elif tk not in tx_gene:
                    rg_ex = _resolve_gid_from_raw(tk)
                    if rg_ex:
                        tx_gene[tk] = _strip_feature_prefix(rg_ex)
                if tk not in tx_attrs:
                    tx_attrs[tk] = a
                else:
                    tx_attrs[tk] = {**a, **tx_attrs[tk]}
        elif f.ftype == "CDS":
            tks = _tx_keys(a, tx_alias_to_canon)
            if not tks:
                ck = a.get("gene_id") or a.get("locus_tag") or a.get("ID") or ""
                if ck:
                    tks = [tx_alias_to_canon.get(ck, ck)]
            gid = a.get("gene_id") or ""
            if gid and "gene_name" in a and gid not in gene_sym:
                gene_sym[gid] = spec.symbol_overrides.get(gid) or a["gene_name"]
            gbt = a.get("gene_biotype") or a.get("gene_type") or a.get("biotype") or a.get("ebi_biotype")
            if gid and gbt and gid not in gene_biotype:
                gene_biotype[gid] = gbt
            if "product" in a:
                if gid:
                    gene_product.setdefault(gid, a["product"])
                for tk in tks:
                    rg = _resolve_gid_from_raw(tk)
                    if rg:
                        gene_product.setdefault(rg, a["product"])
            for tk in tks:
                cds_ivs.setdefault(tk, []).append((f.start, f.end))
                tx_contig.setdefault(tk, f.contig)
                tx_strand.setdefault(tk, f.strand)
                if gid:
                    tx_gene.setdefault(tk, gid)
                elif tk not in tx_gene:
                    rg_cds = _resolve_gid_from_raw(tk)
                    if rg_cds:
                        tx_gene.setdefault(tk, _strip_feature_prefix(rg_cds))
                if tk not in tx_attrs:
                    tx_attrs[tk] = a

    genes_with_exons: set[str] = set()
    for tk in exons:
        rg = tx_gene.get(tk) or _resolve_gid_from_raw(tk)
        genes_with_exons.add(_strip_feature_prefix(rg))

    merged_tx_ivs: dict[str, list[tuple[int, int]]] = dict(exons)
    genes_covered: set[str] = set(genes_with_exons)
    for tk, civs in cds_ivs.items():
        if tk in merged_tx_ivs:
            continue
        rg = _strip_feature_prefix(tx_gene.get(tk) or _resolve_gid_from_raw(tk))
        if rg in genes_with_exons:
            continue
        merged_tx_ivs[tk] = civs
        genes_covered.add(rg)

    for raw_fid, sf in standalone_loci.items():
        if raw_fid in has_child_ids or raw_fid in merged_tx_ivs:
            continue
        rg = _strip_feature_prefix(_resolve_gid_from_raw(raw_fid) or _gene_id_from(sf.attrs, spec.id_attr) or raw_fid)
        if rg in genes_covered:
            continue
        merged_tx_ivs[raw_fid] = [(sf.start, sf.end)]
        tx_contig.setdefault(raw_fid, sf.contig)
        tx_strand.setdefault(raw_fid, sf.strand)
        tx_ftype.setdefault(raw_fid, sf.ftype)
        tx_attrs.setdefault(raw_fid, sf.attrs)
        genes_covered.add(rg)

    out: list[Target] = []
    seen_target_ids: set[str] = set()
    for tk, raw_ivs in merged_tx_ivs.items():
        gid = tx_gene.get(tk) or _resolve_gid_from_raw(tk)
        gid = _strip_feature_prefix(gid) or _strip_feature_prefix(tk)
        if spec.only_genes is not None and gid not in spec.only_genes:
            continue
        ctg_name = tx_contig[tk]
        ctg_seq = genome.get(ctg_name)
        if not ctg_seq:
            continue
        strand = tx_strand[tk]
        ivs = sorted(set(raw_ivs))
        pieces = [ctg_seq[max(0, s - 1):e] for s, e in ivs]
        cdna = "".join(pieces)
        if len(cdna) < min_exon_total:
            continue
        if strand == "-":
            cdna = revcomp(cdna)
        tid = tx_display_id.get(tk) or _strip_feature_prefix(tk)
        if tid.startswith("rna-") and len(tid) > 4:
            tid = tid[4:]
        safe_tid = tid.replace("|", "_").replace(" ", "_")
        full_tid = f"{spec.assembly_id}|{safe_tid}"
        if full_tid in seen_target_ids:
            idx_dup = 2
            while f"{full_tid}_{idx_dup}" in seen_target_ids:
                idx_dup += 1
            safe_tid = f"{safe_tid}_{idx_dup}"
            full_tid = f"{spec.assembly_id}|{safe_tid}"
        seen_target_ids.add(full_tid)

        ta = dict(tx_attrs.get(tk, {}))
        if gid in gene_pseudo:
            ta["pseudo"] = "true"
        p_bt = gene_biotype.get(gid, "")
        biotype = _extract_biotype(ta, tx_ftype.get(tk, "mRNA"), parent_biotype=p_bt)
        sym = spec.symbol_overrides.get(gid) or gene_sym.get(gid) or tx_sym.get(tk) or gid
        prod = gene_product.get(gid) or gene_product.get(parent_of.get(tk, ""), "")
        raw_cds_ivs = cds_ivs.get(tk)
        has_cds_flag = bool(raw_cds_ivs)
        cds_only_seq = ""
        if raw_cds_ivs:
            civs_s = sorted(set(raw_cds_ivs))
            if civs_s != ivs:
                c_pieces = [ctg_seq[max(0, s - 1):e] for s, e in civs_s]
                c_seq = "".join(c_pieces)
                if strand == "-":
                    c_seq = revcomp(c_seq)
                if c_seq and len(c_seq) != len(cdna):
                    cds_only_seq = c_seq
        out.append(Target(
            target_id=full_tid, assembly_id=spec.assembly_id, gene_id=gid, transcript_id=safe_tid,
            group_id="", symbol=sym, biotype=biotype,
            contig=ctg_name, start_1b=ivs[0][0], end_1b=ivs[-1][1], strand=strand, seq=cdna,
            product=prod, exons=ivs, _cds_seq=cds_only_seq, _has_cds=has_cds_flag,
        ))
    return out


def build_intron_decoys(
    spec: AssemblySpec,
    transcripts: list[Target],
    min_len: int = 60,
    chunk: int = 2000,
    flank: int = 0,
    genome: dict[str, str] | None = None,
) -> list[Target]:
    """Exon-subtracted, deduplicated intron decoys: all exonic spans across isoforms and nested genes are removed."""
    if genome is None:
        genome = load_fasta(spec.fasta)
    raw_introns: dict[str, list[tuple[int, int]]] = {}
    raw_exons: dict[str, list[tuple[int, int]]] = {}
    for t in transcripts:
        if t.assembly_id != spec.assembly_id or t.is_decoy:
            continue
        if t.exons:
            raw_exons.setdefault(t.contig, []).extend(t.exons)
        elif t.start_1b > 0 and t.end_1b >= t.start_1b:
            raw_exons.setdefault(t.contig, []).append((t.start_1b, t.end_1b))
        if len(t.exons) < 2:
            continue
        for (_s1, e1), (s2, _e2) in zip(t.exons[:-1], t.exons[1:]):
            istart, iend = e1 + 1, s2 - 1
            if iend - istart + 1 >= min_len:
                raw_introns.setdefault(t.contig, []).append((istart, iend))

    out: list[Target] = []
    for ctg in sorted(raw_introns):
        ctg_seq = genome.get(ctg)
        if not ctg_seq:
            continue
        ctg_len = len(ctg_seq)
        clamped_int = [(max(1, a), min(ctg_len, b)) for a, b in raw_introns[ctg] if a <= ctg_len]
        merged_int = _merge_intervals(clamped_int)
        merged_ex = _merge_intervals([(max(1, a), min(ctg_len, b)) for a, b in raw_exons.get(ctg, []) if a <= ctg_len])
        pure_int = [
            (a, b)
            for a, b in _subtract_intervals(merged_int, merged_ex)
            if b - a + 1 >= min_len
        ]
        for ws, we in pure_int:
            for cs in range(ws, we + 1, chunk):
                ce = min(we, cs + chunk - 1)
                if ce - cs + 1 < min_len:
                    continue
                name = f"DECOY_INTRON_{ctg}_{cs}_{ce}"
                out.append(Target(
                    target_id=f"{spec.assembly_id}|{name}", assembly_id=spec.assembly_id, gene_id=name, transcript_id=name,
                    group_id=f"DECOY_{spec.assembly_id}_{name}", symbol=name, biotype="decoy_intron", contig=ctg,
                    start_1b=cs, end_1b=ce, strand="+", seq=ctg_seq[cs - 1:ce],
                ))
    return out


def _merge_intervals(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ivs:
        return []
    s_ivs = sorted(ivs)
    merged = [s_ivs[0]]
    for a, b in s_ivs[1:]:
        if a <= merged[-1][1] + 1:
            if b > merged[-1][1]:
                merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def _subtract_intervals(spans: list[tuple[int, int]], masks: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans or not masks:
        return list(spans)
    out: list[tuple[int, int]] = []
    j = 0
    n_m = len(masks)
    for a, b in spans:
        cur = a
        while j < n_m and masks[j][1] < cur:
            j += 1
        k = j
        while k < n_m and masks[k][0] <= b:
            ma, mb = masks[k]
            if ma > cur:
                out.append((cur, min(b, ma - 1)))
            cur = max(cur, mb + 1)
            if cur > b:
                break
            k += 1
        if cur <= b:
            out.append((cur, b))
    return out


def build_merged_intron_decoys(
    spec: AssemblySpec,
    transcripts: list[Target],
    min_len: int = 60,
    super_chunk_bp: int = 262_144,
    flank: int = 20,
    spacer_len: int = 64,
    use_ust_decoys: bool = False,
    genome: dict[str, str] | None = None,
) -> list[Target]:
    """v2.1 compact exon-subtracted intronic super-decoys.

    Overlapping isoform introns on each contig are merged, strictly internal annotated exonic cores
    (shrunk by ``flank`` bp so splice-junction overhangs remain in the decoy) are subtracted so
    alternatively spliced exons never collide with decoys, and adjacent intronic spans are packed
    into ``super_chunk_bp`` super-targets separated by ``spacer_len`` Ns (> k=31).  Exact 1-based
    genomic intervals are recorded in ``Target.exons`` for genome-projection kernels.

    When ``use_ust_decoys=True``, subtracts 100% of canonical transcript 31-mers (zero leaked
    exonic 31-mers) and compacts surviving intronic/flank 31-mers into minimal bidirected
    Rahman-Medvedev UST simplitigs before packing into N-spacer super-targets.
    """
    if genome is None:
        genome = load_fasta(spec.fasta)
    raw_introns: dict[str, list[tuple[int, int]]] = {}
    raw_exons: dict[str, list[tuple[int, int]]] = {}
    tx_seqs: list[str] = []
    for t in transcripts:
        if t.assembly_id != spec.assembly_id or t.is_decoy:
            continue
        tx_seqs.append(t.seq)
        if t.exons:
            raw_exons.setdefault(t.contig, []).extend(t.exons)
        elif t.start_1b > 0 and t.end_1b >= t.start_1b:
            raw_exons.setdefault(t.contig, []).append((t.start_1b, t.end_1b))
        if len(t.exons) < 2:
            continue
        for (_s1, e1), (s2, _e2) in zip(t.exons[:-1], t.exons[1:]):
            istart, iend = e1 + 1, s2 - 1
            if iend - istart + 1 >= min_len:
                raw_introns.setdefault(t.contig, []).append((istart, iend))
    if use_ust_decoys:
        from .ust_simplitigs import build_ust_decoy_simplitigs_chunked, pack_n_spacer_super_decoys

        intron_frags: list[str] = []
        for ctg in sorted(raw_introns):
            seq = genome.get(ctg)
            if not seq:
                continue
            ctg_len = len(seq)
            clamped = [(max(1, a), min(ctg_len, b)) for a, b in raw_introns[ctg] if a <= ctg_len]
            for a, b in _merge_intervals(clamped):
                if b - a + 1 >= 31:
                    intron_frags.append(seq[a - 1:b])
        simplitigs, _ = build_ust_decoy_simplitigs_chunked(intron_frags, tx_seqs, k=31)
        super_seqs = pack_n_spacer_super_decoys(simplitigs, spacer_len=spacer_len, super_chunk_bp=super_chunk_bp)
        out_ust: list[Target] = []
        for idx, s in enumerate(super_seqs):
            name = f"DECOY_UST_INTRON_{idx}"
            out_ust.append(Target(
                target_id=f"{spec.assembly_id}|{name}", assembly_id=spec.assembly_id,
                gene_id=name, transcript_id=name, group_id=f"DECOY_{spec.assembly_id}_{name}",
                symbol=name, biotype="decoy_intron", contig="UST",
                start_1b=1, end_1b=len(s), strand="+", seq=s,
            ))
        return out_ust
    spacer = "N" * spacer_len
    out: list[Target] = []
    for ctg in sorted(raw_introns):
        seq = genome.get(ctg)
        if not seq:
            continue
        ctg_len = len(seq)
        clamped = [(max(1, a), min(ctg_len, b)) for a, b in raw_introns[ctg] if a <= ctg_len]
        merged_int = _merge_intervals(clamped)
        merged_ex = _merge_intervals([(max(1, a), min(ctg_len, b)) for a, b in raw_exons.get(ctg, []) if a <= ctg_len])
        pure_int = [
            (a, b)
            for a, b in _subtract_intervals(merged_int, merged_ex)
            if b - a + 1 >= min_len
        ]
        pieces: list[tuple[int, int]] = []
        for a, b in pure_int:
            if b - a + 1 <= super_chunk_bp:
                pieces.append((a, b))
            else:
                for cs in range(a, b + 1, super_chunk_bp):
                    ce = min(b, cs + super_chunk_bp - 1)
                    if ce - cs + 1 >= min_len:
                        pieces.append((cs, ce))
        cur_ivs: list[tuple[int, int]] = []
        cur_bp = 0
        idx = 0

        def _flush(ivs: list[tuple[int, int]], chunk_idx: int) -> None:
            if not ivs:
                return
            s0, e1 = ivs[0][0], ivs[-1][1]
            name = f"DECOY_INTRON_{ctg}_{s0}_{e1}_{chunk_idx}"
            cat_seq = spacer.join(seq[a - 1:b] for a, b in ivs)
            out.append(Target(
                target_id=f"{spec.assembly_id}|{name}", assembly_id=spec.assembly_id,
                gene_id=name, transcript_id=name, group_id=f"DECOY_{spec.assembly_id}_{name}",
                symbol=name, biotype="decoy_intron", contig=ctg,
                start_1b=s0, end_1b=e1, strand="+", seq=cat_seq, exons=list(ivs),
            ))

        for a, b in pieces:
            seg_len = b - a + 1
            add_len = seg_len + (spacer_len if cur_ivs else 0)
            if cur_ivs and cur_bp + add_len > super_chunk_bp:
                _flush(cur_ivs, idx)
                idx += 1
                cur_ivs = [(a, b)]
                cur_bp = seg_len
            else:
                cur_ivs.append((a, b))
                cur_bp += add_len
        if cur_ivs:
            _flush(cur_ivs, idx)
    return out


def build_window_targets(
    windows: list[ExtraWindow],
    fasta_by_assembly: dict[str, str | Path],
    preloaded_genomes: dict[str, dict[str, str]] | None = None,
) -> list[Target]:
    genomes: dict[str, dict[str, str]] = dict(preloaded_genomes or {})
    out: list[Target] = []
    for w in windows:
        if w.assembly_id not in genomes:
            genomes[w.assembly_id] = load_fasta(fasta_by_assembly[w.assembly_id])
        ctg = genomes[w.assembly_id][w.contig]
        raw = ctg[w.start_1b - 1:w.end_1b]
        seq = revcomp(raw) if w.strand == "-" else raw
        out.append(Target(
            target_id=f"{w.assembly_id}|{w.target_name}", assembly_id=w.assembly_id, gene_id=w.target_name,
            transcript_id=w.target_name, group_id=f"OG_WINDOW_{w.target_name}", symbol=w.symbol, biotype=w.biotype,
            contig=w.contig, start_1b=w.start_1b, end_1b=w.end_1b, strand=w.strand, seq=seq, product=w.product,
        ))
    return out


# ---------------------------------------------------------------------------
# Cross-assembly ortholog grouping
# ---------------------------------------------------------------------------

def _gene_representatives(targets: list[Target]) -> dict[str, Target]:
    """Longest coding (then longest total) non-decoy target per (assembly, gene)."""
    rep: dict[str, Target] = {}
    for t in targets:
        if t.is_decoy or t.biotype == "window":
            continue
        key = f"{t.assembly_id}|{t.gene_id}"
        if key not in rep:
            rep[key] = t
        else:
            cur = rep[key]
            t_cds_len = len(t.coding_seq) if t._has_cds else 0
            c_cds_len = len(cur.coding_seq) if cur._has_cds else 0
            if (t_cds_len, t.length) > (c_cds_len, cur.length):
                rep[key] = t
    return rep


def _rbh_pairs(
    a: list[Target],
    b: list[Target],
    tmp_dir: Path,
    min_frac: float = 0.70,
    min_ident: float = 0.85,
    *,
    return_metrics: bool = False,
) -> dict[str, str] | tuple[dict[str, str], dict[str, tuple[float, float]]]:
    """Reciprocal best hits a.gene -> b.gene over coding sequence (or UTR-tolerant span when CDS is unannotated)."""
    if not a or not b:
        return ({}, {}) if return_metrics else {}
    import mappy

    exact_pairs: dict[str, str] = {}
    exact_metrics: dict[str, tuple[float, float]] = {}
    b_by_cseq: dict[str, list[str]] = {}
    for tb in b:
        cseq_b = tb.coding_seq
        if cseq_b:
            b_by_cseq.setdefault(cseq_b, []).append(tb.gene_id)
    claimed_b_exact: set[str] = set()
    rem_a: list[Target] = []
    for ta in a:
        cseq_a = ta.coding_seq
        cands_b = b_by_cseq.get(cseq_a)
        hit_b = next((gb for gb in cands_b if gb not in claimed_b_exact), None) if cands_b else None
        if hit_b is not None:
            exact_pairs[ta.gene_id] = hit_b
            exact_metrics[ta.gene_id] = (1.0, 1.0)
            claimed_b_exact.add(hit_b)
        else:
            rem_a.append(ta)

    rem_b = [tb for tb in b if tb.gene_id not in claimed_b_exact]
    if not rem_a or not rem_b:
        return (exact_pairs, exact_metrics) if return_metrics else exact_pairs

    tmp_dir.mkdir(parents=True, exist_ok=True)
    fa_a = tmp_dir / "_rbh_a.fna"
    fa_b = tmp_dir / "_rbh_b.fna"
    write_fasta(fa_a, ((t.gene_id, t.coding_seq) for t in rem_a))
    write_fasta(fa_b, ((t.gene_id, t.coding_seq) for t in rem_b))
    idx_b = mappy.Aligner(str(fa_b), preset="asm20")
    idx_a = mappy.Aligner(str(fa_a), preset="asm20")
    has_cds_a = {t.gene_id: bool(t._has_cds) for t in rem_a}
    has_cds_b = {t.gene_id: bool(t._has_cds) for t in rem_b}

    def best(idx, recs: list[Target], ref_has_cds: dict[str, bool]) -> dict[str, tuple[str, int, float, float]]:
        out: dict[str, tuple[str, int, float, float]] = {}
        for t in recs:
            bc, bm, b_id, b_cov = "", 0, 0.0, 0.0
            q_seq = t.coding_seq
            q_len = max(1, len(q_seq))
            for h in idx.map(q_seq):
                if h.strand != 1 or h.mlen <= bm:
                    continue
                r_len = max(1, h.ctg_len)
                q_cov = float(h.q_en - h.q_st) / float(q_len)
                r_cov = float(h.r_en - h.r_st) / float(r_len)
                ident = float(h.mlen) / float(max(1, h.blen))
                if ident < min_ident:
                    continue
                both_cds = bool(t._has_cds and ref_has_cds.get(h.ctg, False))
                cov_ok = q_cov >= min_frac and r_cov >= min_frac
                eff_cov = min(q_cov, r_cov)
                if not cov_ok and not both_cds:
                    shorter_len = min(q_len, r_len)
                    shorter_cov = float(min(h.q_en - h.q_st, h.r_en - h.r_st)) / float(shorter_len)
                    longer_cov = min(q_cov, r_cov)
                    if shorter_len >= 450 and shorter_cov >= 0.85 and longer_cov >= 0.25 and ident >= max(min_ident, 0.90):
                        cov_ok = True
                        eff_cov = shorter_cov
                if cov_ok:
                    bc, bm, b_id, b_cov = h.ctg, h.mlen, ident, eff_cov
            if bc:
                out[t.gene_id] = (bc, bm, b_id, b_cov)
        return out

    a2b = best(idx_b, rem_a, has_cds_b)
    b2a = best(idx_a, rem_b, has_cds_a)
    fa_a.unlink(missing_ok=True)
    fa_b.unlink(missing_ok=True)
    for ga, (gb, _, gid_f, gcov_f) in a2b.items():
        if b2a.get(gb, ("", 0, 0.0, 0.0))[0] == ga:
            exact_pairs[ga] = gb
            exact_metrics[ga] = (gid_f, gcov_f)
    return (exact_pairs, exact_metrics) if return_metrics else exact_pairs


def link_orthologs(
    targets: list[Target],
    primary_assembly: str,
    tmp_dir: str | Path,
    provided_map: dict[str, str] | None = None,
) -> dict[str, dict]:
    """Assign 1-to-1 ``group_id`` across assemblies and cluster shared non-primary accessory genes.

    Order of evidence against primary (strictly 1-to-1 per secondary assembly):
      1. provided map ``"{assembly}|{gene}" -> primary gene``,
      2. exact sequence hash identity against unclaimed primary representatives,
      3. reciprocal-best-hit alignment of remaining secondary representatives against
         unclaimed primary representatives (preventing many-to-one paralog collapse).
    Remaining unlinked accessory genes across >=2 secondary assemblies are clustered
    into shared ``OG_ACC_*`` groups (1-to-1 per assembly).
    """
    tmp_dir = Path(tmp_dir)
    reps = _gene_representatives(targets)
    assemblies = sorted({t.assembly_id for t in targets if not t.is_decoy and t.biotype != "window"})
    if primary_assembly not in assemblies and any(t.assembly_id == primary_assembly for t in targets):
        assemblies = sorted(set(assemblies) | {primary_assembly})
    prim = sorted(
        [t for t in reps.values() if t.assembly_id == primary_assembly],
        key=lambda t: (t.contig, t.start_1b, t.gene_id),
    )
    prim_by_hash: dict[str, list[str]] = {}
    for t in prim:
        h = hashlib.sha1(t.seq.encode()).hexdigest()
        prim_by_hash.setdefault(h, []).append(t.gene_id)

    gene_to_group: dict[str, str] = {f"{primary_assembly}|{t.gene_id}": f"OG_{t.gene_id}" for t in prim}
    stats: dict[str, dict] = {
        primary_assembly: {
            "n_genes": len(prim),
            "linked_provided": 0,
            "linked_identical": 0,
            "linked_rbh": 0,
            "linked_accessory": 0,
            "unlinked": 0,
        }
    }
    unlinked_by_asm: dict[str, list[Target]] = {}

    for asm in assemblies:
        if asm == primary_assembly:
            continue
        others = sorted(
            [t for t in reps.values() if t.assembly_id == asm],
            key=lambda t: (t.contig, t.start_1b, t.gene_id),
        )
        st = {
            "n_genes": len(others),
            "linked_provided": 0,
            "linked_identical": 0,
            "linked_rbh": 0,
            "linked_accessory": 0,
            "unlinked": 0,
        }
        claimed_prim_in_asm: set[str] = set()
        after_prov: list[Target] = []
        for t in others:
            key = f"{asm}|{t.gene_id}"
            if provided_map and key in provided_map:
                gp = provided_map[key]
                if f"{primary_assembly}|{gp}" in gene_to_group and gp not in claimed_prim_in_asm:
                    gene_to_group[key] = gene_to_group[f"{primary_assembly}|{gp}"]
                    claimed_prim_in_asm.add(gp)
                    st["linked_provided"] += 1
                    continue
            after_prov.append(t)

        remaining: list[Target] = []
        for t in after_prov:
            key = f"{asm}|{t.gene_id}"
            h = hashlib.sha1(t.seq.encode()).hexdigest()
            cands_h = prim_by_hash.get(h)
            matched_gp = next((gp for gp in cands_h if gp not in claimed_prim_in_asm), None) if cands_h else None
            if matched_gp is not None:
                gene_to_group[key] = f"OG_{matched_gp}"
                claimed_prim_in_asm.add(matched_gp)
                st["linked_identical"] += 1
                continue
            remaining.append(t)

        avail_prim = [t for t in prim if t.gene_id not in claimed_prim_in_asm]
        rbh_idents: list[float] = []
        rbh_covs: list[float] = []
        if remaining and avail_prim:
            pairs_res = _rbh_pairs(remaining, avail_prim, tmp_dir, return_metrics=True)
            assert isinstance(pairs_res, tuple)
            pairs, pair_metrics = pairs_res
            for ga, gp in pairs.items():
                if gp in claimed_prim_in_asm:
                    continue
                gene_to_group[f"{asm}|{ga}"] = f"OG_{gp}"
                claimed_prim_in_asm.add(gp)
                st["linked_rbh"] += 1
                id_v, cov_v = pair_metrics.get(ga, (1.0, 1.0))
                rbh_idents.append(id_v)
                rbh_covs.append(cov_v)
        st["mean_rbh_identity"] = round(float(np.mean(rbh_idents)), 4) if rbh_idents else None
        st["mean_rbh_coverage"] = round(float(np.mean(rbh_covs)), 4) if rbh_covs else None

        still_unlinked = [t for t in others if f"{asm}|{t.gene_id}" not in gene_to_group]
        unlinked_by_asm[asm] = still_unlinked
        stats[asm] = st

    # Cluster unlinked non-primary accessory genes across secondary strains (1-to-1 per strain)
    sec_asms = [a for a in assemblies if a != primary_assembly]
    if len(sec_asms) >= 2:
        acc_clusters: list[dict[str, Any]] = []
        acc_by_hash: dict[str, list[int]] = {}
        for asm in sec_asms:
            ulist = unlinked_by_asm.get(asm, [])
            rem_u: list[Target] = []
            for t in ulist:
                h = hashlib.sha1(t.seq.encode()).hexdigest()
                hit_idx = next(
                    (ci for ci in acc_by_hash.get(h, []) if asm not in acc_clusters[ci]["asms"]),
                    None,
                )
                if hit_idx is not None:
                    acc_clusters[hit_idx]["members"].append((asm, t))
                    acc_clusters[hit_idx]["asms"].add(asm)
                else:
                    rem_u.append(t)

            avail_c_indices = [ci for ci, c in enumerate(acc_clusters) if asm not in c["asms"]]
            matched_rem: set[str] = set()
            if rem_u and avail_c_indices:
                rep_targets = [
                    Target(
                        target_id=f"ACC|{ci}",
                        assembly_id="ACC",
                        gene_id=f"__ACC_{ci}__",
                        transcript_id=f"__ACC_{ci}__",
                        group_id="",
                        symbol="",
                        biotype="protein_coding",
                        contig="",
                        start_1b=1,
                        end_1b=acc_clusters[ci]["rep"].length,
                        strand="+",
                        seq=acc_clusters[ci]["rep"].seq,
                        _cds_seq=acc_clusters[ci]["rep"]._cds_seq,
                        _has_cds=acc_clusters[ci]["rep"]._has_cds,
                    )
                    for ci in avail_c_indices
                ]
                rbh_acc = _rbh_pairs(rem_u, rep_targets, tmp_dir)
                t_by_gid = {t.gene_id: t for t in rem_u}
                for ga, g_acc in rbh_acc.items():
                    ci = int(g_acc.replace("__ACC_", "").rstrip("_"))
                    if asm not in acc_clusters[ci]["asms"]:
                        acc_clusters[ci]["members"].append((asm, t_by_gid[ga]))
                        acc_clusters[ci]["asms"].add(asm)
                        matched_rem.add(ga)

            for t in rem_u:
                if t.gene_id in matched_rem:
                    continue
                ci_new = len(acc_clusters)
                acc_clusters.append({"rep": t, "members": [(asm, t)], "asms": {asm}})
                h_new = hashlib.sha1(t.seq.encode()).hexdigest()
                acc_by_hash.setdefault(h_new, []).append(ci_new)

        used_acc_names: set[str] = set()
        for cl in acc_clusters:
            members: list[tuple[str, Target]] = cl["members"]
            if len(members) >= 2:
                base_gid = f"OG_ACC_{members[0][1].gene_id}"
                grp_name = base_gid
                k_dup = 2
                while grp_name in used_acc_names:
                    grp_name = f"{base_gid}_{k_dup}"
                    k_dup += 1
                used_acc_names.add(grp_name)
                for asm_m, t_m in members:
                    gene_to_group[f"{asm_m}|{t_m.gene_id}"] = grp_name
                    stats[asm_m]["linked_accessory"] += 1
            else:
                asm_m, t_m = members[0]
                gene_to_group[f"{asm_m}|{t_m.gene_id}"] = f"OG_{asm_m}_ONLY_{t_m.gene_id}"
                stats[asm_m]["unlinked"] += 1
    else:
        for asm, ulist in unlinked_by_asm.items():
            for t in ulist:
                gene_to_group[f"{asm}|{t.gene_id}"] = f"OG_{asm}_ONLY_{t.gene_id}"
                stats[asm]["unlinked"] += 1

    for t in targets:
        if t.is_decoy or t.group_id:
            continue
        t.group_id = gene_to_group.get(f"{t.assembly_id}|{t.gene_id}", f"OG_{t.assembly_id}_ONLY_{t.gene_id}")

    # Harmonise symbols within a group, strictly preserving primary-assembly symbols when informative
    sym_by_group: dict[str, str] = {}
    for t in targets:
        if not t.is_decoy and t.assembly_id == primary_assembly and t.symbol != t.gene_id:
            sym_by_group.setdefault(t.group_id, t.symbol)
    for t in targets:
        if not t.is_decoy and t.assembly_id != primary_assembly and t.symbol != t.gene_id:
            sym_by_group.setdefault(t.group_id, t.symbol)
    for t in targets:
        if not t.is_decoy and t.symbol == t.gene_id and t.group_id in sym_by_group:
            t.symbol = sym_by_group[t.group_id]

    # Record core vs assembly-absent ortholog group summary
    asms_by_grp: dict[str, set[str]] = {}
    for t in targets:
        if not t.is_decoy and t.biotype != "window":
            asms_by_grp.setdefault(t.group_id, set()).add(t.assembly_id)
    n_asms = max(1, len(assemblies))
    n_core = sum(1 for s in asms_by_grp.values() if len(s) == n_asms)
    n_acc = sum(1 for s in asms_by_grp.values() if len(s) < n_asms)
    stats["_summary"] = {
        "n_assemblies": n_asms,
        "n_core_groups": n_core,
        "n_accessory_groups": n_acc,
    }
    return stats


# ---------------------------------------------------------------------------
# Catalog container
# ---------------------------------------------------------------------------

def _parse_exons(s: str | None) -> list[tuple[int, int]]:
    if not s:
        return []
    out = []
    for iv in s.split(","):
        a, b = iv.split("-")
        out.append((int(a), int(b)))
    return out


def restore_exons_from_annotation(catalog: "Catalog", annotation: str | Path, assembly_id: str | None = None) -> int:
    """Re-attach genomic exon (or spliced CDS fallback) intervals to spliced targets."""
    ex: dict[str, set[tuple[int, int]]] = {}
    cds: dict[str, set[tuple[int, int]]] = {}
    for f in iter_features(annotation):
        if f.ftype not in ("exon", "CDS"):
            continue
        tks = _tx_keys(f.attrs)
        if not tks and f.ftype == "CDS":
            ck = f.attrs.get("gene_id") or f.attrs.get("locus_tag") or f.attrs.get("ID") or ""
            if ck:
                tks = [ck]
        bucket = ex if f.ftype == "exon" else cds
        for tk in tks:
            tid = _strip_feature_prefix(tk)
            bucket.setdefault(tid.replace("|", "_").replace(" ", "_"), set()).add((f.start, f.end))
    n = 0
    for t in catalog.gene_targets:
        if assembly_id is not None and t.assembly_id != assembly_id:
            continue
        e = ex.get(t.transcript_id) or cds.get(t.transcript_id)
        if e and sum(b - a + 1 for a, b in e) == t.length:
            t.exons = sorted(e)
            n += 1
    return n


class Catalog:
    def __init__(self, targets: list[Target], primary_assembly: str, mode: str) -> None:
        self.targets: dict[str, Target] = {t.target_id: t for t in targets}
        self.primary_assembly = primary_assembly
        self.mode = mode
        self.assemblies = sorted({t.assembly_id for t in targets})
        self.link_stats: dict = {}
        self._gene_targets: list[Target] = [t for t in self.targets.values() if not t.is_decoy]
        self._decoy_ids: frozenset[str] = frozenset(t.target_id for t in self.targets.values() if t.is_decoy)
        self._groups_cache: dict[str, list[Target]] | None = None
        self._primary_gene_cache: dict[str, str] | None = None

    def invalidate_caches(self) -> None:
        self._gene_targets = [t for t in self.targets.values() if not t.is_decoy]
        self._decoy_ids = frozenset(t.target_id for t in self.targets.values() if t.is_decoy)
        self._groups_cache = None
        self._primary_gene_cache = None

    def __len__(self) -> int:
        return len(self.targets)

    @property
    def decoy_ids(self) -> frozenset[str]:
        if len(self._gene_targets) + len(self._decoy_ids) != len(self.targets):
            self.invalidate_caches()
        return self._decoy_ids

    @property
    def gene_targets(self) -> list[Target]:
        if len(self._gene_targets) + len(self._decoy_ids) != len(self.targets):
            self.invalidate_caches()
        return self._gene_targets

    @property
    def groups(self) -> dict[str, list[Target]]:
        gt = self.gene_targets
        if self._groups_cache is not None:
            return self._groups_cache
        g: dict[str, list[Target]] = {}
        all_grouped = True
        for t in gt:
            if not t.group_id:
                all_grouped = False
            g.setdefault(t.group_id, []).append(t)
        if all_grouped:
            self._groups_cache = g
        return g

    def primary_gene_of_group(self) -> dict[str, str]:
        if self._primary_gene_cache is not None and self._groups_cache is not None:
            return self._primary_gene_cache
        out: dict[str, str] = {}
        for gid, ts in self.groups.items():
            prim = [t for t in ts if t.assembly_id == self.primary_assembly]
            out[gid] = prim[0].gene_id if prim else ts[0].gene_id
        if self._groups_cache is not None:
            self._primary_gene_cache = out
        return out

    def group_symbols(self) -> dict[str, str]:
        """Return group_id -> display symbol, preferring primary-assembly symbols over secondary strains."""
        out: dict[str, str] = {}
        for gid, ts in self.groups.items():
            prim = [t for t in ts if t.assembly_id == self.primary_assembly]
            if prim:
                prim_inf = [t for t in prim if t.symbol and t.symbol != t.gene_id]
                if prim_inf:
                    out[gid] = prim_inf[0].symbol
                else:
                    sec_inf = [t for t in ts if t.symbol and t.symbol != t.gene_id]
                    out[gid] = sec_inf[0].symbol if sec_inf else prim[0].symbol
            else:
                sec_inf = [t for t in ts if t.symbol and t.symbol != t.gene_id]
                out[gid] = sec_inf[0].symbol if sec_inf else ts[0].symbol
        return out

    @property
    def present_in_all_strains(self) -> dict[str, bool]:
        """Return group_id -> True when the ortholog group has >=1 member in every catalog assembly."""
        non_decoy_asms = {t.assembly_id for t in self.gene_targets if t.biotype != "window"}
        n_asms = max(1, len(non_decoy_asms) if non_decoy_asms else len(self.assemblies))
        if n_asms <= 1:
            return {gid: True for gid in self.groups}
        return {
            gid: (len({t.assembly_id for t in ts}) >= n_asms)
            for gid, ts in self.groups.items()
        }

    def write_fasta(self, path: str | Path) -> Path:
        write_fasta(path, ((t.target_id, t.seq) for t in self.targets.values()))
        return Path(path)

    def release_decoy_sequences(self) -> int:
        """Drop resident decoy sequences after FASTA export while preserving cached target lengths and gene sequences."""
        freed = 0
        for t in self.targets.values():
            if t.is_decoy and t.seq:
                t._seq_len = len(t.seq)
                freed += t._seq_len
                t.seq = ""
        return freed

    def write_gentrome(self, path: str | Path, genome_fastas: list[str | Path]) -> tuple[Path, Path]:
        """Salmon-style gentrome: targets followed by whole-genome decoy contigs + decoys.txt."""
        path = Path(path)
        decoys_txt = path.with_suffix(".decoys.txt")
        names: list[str] = []
        with open(path, "w") as fh:
            for t in self.targets.values():
                fh.write(f">{t.target_id}\n{t.seq}\n")
            for gf in genome_fastas:
                for ctg, seq in load_fasta(gf).items():
                    nm = f"DECOY_GENOME_{ctg}"
                    names.append(nm)
                    fh.write(f">{nm}\n{seq}\n")
        decoys_txt.write_text("\n".join(names) + "\n")
        return path, decoys_txt

    def to_table(self) -> pa.Table:
        ts = list(self.targets.values())
        return pa.table({
            "target_id": [t.target_id for t in ts],
            "assembly_id": [t.assembly_id for t in ts],
            "gene_id": [t.gene_id for t in ts],
            "transcript_id": [t.transcript_id for t in ts],
            "group_id": [t.group_id for t in ts],
            "symbol": [t.symbol for t in ts],
            "biotype": [t.biotype for t in ts],
            "contig": [t.contig for t in ts],
            "start_1b": pa.array([t.start_1b for t in ts], pa.int64()),
            "end_1b": pa.array([t.end_1b for t in ts], pa.int64()),
            "strand": [t.strand for t in ts],
            "length_bp": pa.array([t.length for t in ts], pa.int32()),
            "product": [t.product for t in ts],
            "is_decoy": [t.is_decoy for t in ts],
            # genomic exon intervals "s-e,s-e" (empty for unspliced targets); older catalogs lack the column
            "exons": [",".join(f"{a}-{b}" for a, b in t.exons) for t in ts],
        })

    def save(self, out_dir: str | Path) -> dict[str, Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fna = self.write_fasta(out_dir / "targets.fna")
        meta = out_dir / "catalog.parquet"
        pq.write_table(self.to_table(), meta, compression="zstd")
        (out_dir / "catalog_info.txt").write_text(f"primary_assembly={self.primary_assembly}\nmode={self.mode}\n")
        return {"fasta": fna, "parquet": meta}

    @classmethod
    def load(cls, out_dir: str | Path) -> "Catalog":
        out_dir = Path(out_dir)
        info = dict(line.split("=", 1) for line in (out_dir / "catalog_info.txt").read_text().splitlines() if "=" in line)
        seqs = load_fasta(out_dir / "targets.fna")
        df = pq.read_table(out_dir / "catalog.parquet").to_pandas()
        has_exons = "exons" in df.columns
        ts = [
            Target(r.target_id, r.assembly_id, r.gene_id, r.transcript_id, r.group_id, r.symbol, r.biotype, r.contig,
                   int(r.start_1b), int(r.end_1b), r.strand, seqs[r.target_id], r.product,
                   _parse_exons(r.exons) if has_exons else [])
            for r in df.itertuples(index=False)
        ]
        return cls(ts, info["primary_assembly"], info["mode"])

    def tx2gene(self) -> pd.DataFrame:
        rows = [(t.target_id, t.group_id, t.gene_id, t.assembly_id) for t in self.gene_targets]
        return pd.DataFrame(rows, columns=["target_id", "group_id", "gene_id", "assembly_id"])

    def ensure_island_pc_index(self, out_dir: str | Path, compute_dense_d1: bool = False):
        """Load or offline-build and pre-serialize ``island_pc.idx`` alongside the catalog."""
        from .island_pc_router import ReferenceIslandPCIndex

        idx_path = Path(out_dir) / "island_pc.idx"
        if idx_path.exists():
            return ReferenceIslandPCIndex.load(idx_path)
        seqs = [t.seq for t in self.gene_targets if len(t.seq) >= 31]
        if not seqs:
            seqs = [t.seq for t in self.targets.values() if len(t.seq) >= 31]
        idx = ReferenceIslandPCIndex(seqs, compute_dense_d1=compute_dense_d1)
        idx.save(idx_path)
        return idx


def _audit_annotation_genes(spec: AssemblySpec, genome: dict[str, str]) -> tuple[set[str], set[str], list[str]]:
    """Return (annotated_genes, matched_seqid_genes, sample_missing_seqids) for an AssemblySpec."""
    parent_of: dict[str, str] = {}
    gene_id_map: dict[str, str] = {}
    feats = list(iter_features(spec.annotation))
    for f in feats:
        if f.ftype in _NON_GENE_FTYPES:
            continue
        fid = f.attrs.get("ID", "").strip()
        if fid and "Parent" in f.attrs:
            p0 = f.attrs["Parent"].split(",")[0].strip()
            if p0:
                parent_of[fid] = p0
        if f.ftype in _GENE_CONTAINER_FTYPES:
            gid = _gene_id_from(f.attrs, spec.id_attr)
            if gid:
                if fid:
                    gene_id_map[fid] = gid
                gene_id_map[gid] = gid

    def _root_gid(f: Feature) -> str:
        if f.ftype in _GENE_CONTAINER_FTYPES:
            return _gene_id_from(f.attrs, spec.id_attr)
        if f.attrs.get("gene_id"):
            return f.attrs["gene_id"]
        cur = f.attrs.get("Parent", "").split(",")[0].strip()
        seen_c: set[str] = set()
        last_c = cur
        while cur and cur not in seen_c:
            seen_c.add(cur)
            last_c = cur
            if cur in gene_id_map:
                return gene_id_map[cur]
            nxt = parent_of.get(cur, "")
            if not nxt:
                break
            cur = nxt
        if last_c:
            return _strip_feature_prefix(last_c)
        return _gene_id_from(f.attrs, spec.id_attr)

    annot_genes: set[str] = set()
    matched_genes: set[str] = set()
    missing_ctgs: list[str] = []
    seen_missing_ctgs: set[str] = set()
    for f in feats:
        if f.ftype in _NON_GENE_FTYPES:
            continue
        if f.ftype not in _GENE_CONTAINER_FTYPES and f.ftype not in ("exon", "CDS") and f.ftype not in _PROK_TARGET_FTYPES:
            continue
        gid = _strip_feature_prefix(_root_gid(f))
        if not gid:
            continue
        if spec.only_genes is not None and gid not in spec.only_genes:
            continue
        annot_genes.add(gid)
        if f.contig in genome:
            matched_genes.add(gid)
        elif f.contig not in seen_missing_ctgs:
            seen_missing_ctgs.add(f.contig)
            if len(missing_ctgs) < 5:
                missing_ctgs.append(f.contig)
    return annot_genes, matched_genes, missing_ctgs


def build_catalog(
    assemblies: list[AssemblySpec],
    mode: str,
    primary_assembly: str | None = None,
    tmp_dir: str | Path = "/tmp",
    decoys: str = "auto",
    extra_windows: list[ExtraWindow] | None = None,
    provided_ortholog_map: dict[str, str] | None = None,
    use_ust_decoys: bool = False,
) -> Catalog:
    """Build a Catalog in ``mode`` = "prokaryotic" or "eukaryotic".

    decoys: "auto" (intergenic for prokaryotic or intronless annotations, exon-subtracted intron for eukaryotic), "none".
    """
    if mode not in ("prokaryotic", "eukaryotic"):
        raise ValueError(mode)
    if decoys not in ("auto", "intergenic", "intron", "merged_intron", "none"):
        raise ValueError(f"unknown decoys={decoys!r}")
    primary_assembly = primary_assembly or assemblies[0].assembly_id
    targets: list[Target] = []
    preloaded_genomes: dict[str, dict[str, str]] = {}
    audit_by_asm: dict[str, dict[str, Any]] = {}
    for spec in assemblies:
        asm_genome = load_fasta(spec.fasta)
        annot_genes, matched_seqid_genes, missing_ctgs = _audit_annotation_genes(spec, asm_genome)
        if extra_windows:
            preloaded_genomes[spec.assembly_id] = asm_genome
        if mode == "prokaryotic":
            asm_genes = build_prokaryotic_targets(spec, genome=asm_genome)
            targets.extend(asm_genes)
            if decoys in ("auto", "intergenic") and spec.assembly_id == primary_assembly:
                targets.extend(build_intergenic_decoys(spec, asm_genes, use_ust_decoys=use_ust_decoys, genome=asm_genome))
            extracted_non_decoy = asm_genes
        else:
            txs = build_spliced_transcripts(spec, genome=asm_genome)
            targets.extend(txs)
            if spec.assembly_id == primary_assembly and decoys != "none":
                if decoys == "intergenic":
                    targets.extend(build_intergenic_decoys(spec, txs, use_ust_decoys=use_ust_decoys, genome=asm_genome))
                elif use_ust_decoys or decoys == "merged_intron" or (decoys == "auto" and len(txs) >= 25_000):
                    idcs = build_merged_intron_decoys(spec, txs, use_ust_decoys=use_ust_decoys, genome=asm_genome)
                    if not idcs and decoys == "auto" and sum(1 for t in txs if len(t.exons) >= 2) == 0:
                        idcs = build_intergenic_decoys(spec, txs, use_ust_decoys=use_ust_decoys, genome=asm_genome)
                    targets.extend(idcs)
                elif decoys in ("auto", "intron"):
                    idcs = build_intron_decoys(spec, txs, genome=asm_genome)
                    if not idcs and decoys == "auto" and sum(1 for t in txs if len(t.exons) >= 2) == 0:
                        idcs = build_intergenic_decoys(spec, txs, use_ust_decoys=use_ust_decoys, genome=asm_genome)
                    targets.extend(idcs)
            extracted_non_decoy = txs

        n_annot = len(annot_genes)
        extracted_gene_set = {t.gene_id for t in extracted_non_decoy}
        n_extracted = len(extracted_gene_set)
        n_missing_seqid = len(annot_genes - matched_seqid_genes)
        if not extracted_non_decoy:
            role_lbl = "primary assembly" if spec.assembly_id == primary_assembly else "assembly"
            seqid_hint = f" Missing annotation seqids: {missing_ctgs}." if missing_ctgs else ""
            raise ValueError(
                f"Catalog build produced 0 non-decoy targets for {role_lbl} {spec.assembly_id!r} in {mode} mode "
                f"(0/{n_annot} annotated genes extracted).{seqid_hint} "
                "Verify that FASTA contig names match annotation seqids and that the annotation contains gene/CDS/exon features."
            )
        dropped_frac = max(0.0, (n_annot - n_extracted) / n_annot) if n_annot > 0 else 0.0
        missing_frac = (n_missing_seqid / n_annot) if n_annot > 0 else 0.0
        if n_annot >= 5 and missing_frac > 0.20:
            raise ValueError(
                f"Catalog build for assembly {spec.assembly_id!r} lost {n_missing_seqid}/{n_annot} "
                f"({missing_frac:.1%}) annotated genes due to FASTA/annotation seqid mismatch "
                f"(unmatched seqids: {missing_ctgs})."
            )
        if n_missing_seqid > 0 or (n_annot >= 5 and dropped_frac > 0.20):
            warnings.warn(
                f"Catalog build for assembly {spec.assembly_id!r} extracted {n_extracted}/{n_annot} annotated genes "
                f"({dropped_frac:.1%} dropped, {n_missing_seqid} missing FASTA seqids: {missing_ctgs}).",
                RuntimeWarning,
                stacklevel=2,
            )
        audit_by_asm[spec.assembly_id] = {
            "n_annotated_genes": n_annot,
            "n_extracted_genes": n_extracted,
            "n_missing_seqid_genes": n_missing_seqid,
            "dropped_gene_fraction": round(dropped_frac, 4),
        }
        del asm_genome
    if extra_windows:
        targets.extend(build_window_targets(extra_windows, {s.assembly_id: s.fasta for s in assemblies}, preloaded_genomes=preloaded_genomes))
        preloaded_genomes.clear()
    prim_non_decoy = [t for t in targets if t.assembly_id == primary_assembly and not t.is_decoy]
    if not prim_non_decoy:
        raise ValueError(
            f"Catalog build produced 0 non-decoy targets for primary assembly {primary_assembly!r} in {mode} mode "
            "(verify that FASTA contig names match annotation seqids and that the annotation contains gene/CDS/exon features)."
        )
    cat = Catalog(targets, primary_assembly, mode)
    cat.link_stats = link_orthologs(targets, primary_assembly, tmp_dir, provided_ortholog_map)
    for asm_id, audit_info in audit_by_asm.items():
        cat.link_stats.setdefault(asm_id, {}).update(audit_info)
    cat.invalidate_caches()
    return cat


# ---------------------------------------------------------------------------
# Effective lengths & tximport offsets (Soneson et al. 2015)
# ---------------------------------------------------------------------------

def effective_length(length: int, frag_mean: float = 200.0, frag_sd: float = 80.0) -> float:
    """Salmon/kallisto style continuous effective length via truncated normal FLD on [1, length]."""
    L = int(round(float(length)))
    if L <= 1:
        return 1.0
    sd = float(frag_sd) if float(frag_sd) > 0.0 else max(20.0, 0.25 * max(1.0, float(frag_mean)))
    mu = float(frag_mean)
    k_max = min(L, max(2, int(math.ceil(mu + 10.0 * sd)) + 16))
    xs = np.arange(1, k_max + 1, dtype=np.float64)
    z = (xs - mu) / sd
    z -= float(np.min(z ** 2)) * 0.0  # keep exact exponent scale within range
    log_w = -0.5 * (z ** 2)
    log_w -= float(np.max(log_w))
    w = np.exp(log_w)
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return 1.0
    cond_mean = float((xs * w).sum() / w_sum)
    return max(1.0, float(L) - cond_mean + 1.0)


def effective_lengths_array(
    lengths: np.ndarray | Sequence[float],
    frag_mean: float = 200.0,
    frag_sd: float = 80.0,
) -> np.ndarray:
    """Vectorized exact truncated-normal FLD effective lengths matching ``effective_length``."""
    arr = np.asarray(lengths, dtype=np.float64)
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    L_int = np.maximum(1, np.rint(arr).astype(np.int64))
    sd = float(frag_sd) if float(frag_sd) > 0.0 else max(20.0, 0.25 * max(1.0, float(frag_mean)))
    mu = float(frag_mean)
    max_l = int(L_int.max())
    if max_l <= 1:
        return np.ones_like(arr, dtype=np.float64)
    k_max = min(max_l, max(2, int(math.ceil(mu + 10.0 * sd)) + 16))
    xs = np.arange(1, k_max + 1, dtype=np.float64)
    log_w = -0.5 * (((xs - mu) / sd) ** 2)
    log_w -= float(np.max(log_w))
    w = np.exp(log_w)
    w_cum = np.cumsum(w)
    xw_cum = np.cumsum(xs * w)
    cond_means = np.where(w_cum > 0.0, xw_cum / np.where(w_cum > 0.0, w_cum, 1.0), 1.0)
    idx = np.minimum(L_int, k_max) - 1
    cm = cond_means[idx]
    out = np.maximum(1.0, L_int.astype(np.float64) - cm + 1.0)
    out[L_int <= 1] = 1.0
    return out


def tximport_gene_level(
    tx_counts: pd.DataFrame,
    tx_lengths: pd.DataFrame,
    tx2gene: pd.Series | dict[str, str],
) -> dict[str, pd.DataFrame]:
    """Gene-level aggregation with per-sample effective-length offsets.

    tx_counts, tx_lengths: transcript x sample.  Returns dict with
    ``counts`` (summed), ``length`` (abundance-weighted gene effective length),
    ``norm_mat`` (length offsets: L / exp(rowMeans(log L)), the DESeq2 normalizationFactors
    numerator), ``abundance`` (gene TPM) and ``counts_length_scaled`` (tximport
    countsFromAbundance = "lengthScaledTPM", for tools without offset support).
    """
    t2g = pd.Series(tx2gene) if not isinstance(tx2gene, pd.Series) else tx2gene
    tx_idx = tx_counts.index
    cols = tx_counts.columns
    cnt_mat = tx_counts.to_numpy(dtype=np.float64, copy=False)
    len_raw_mat = tx_lengths.reindex(tx_idx).to_numpy(dtype=np.float64, copy=False)
    genes = t2g.reindex(tx_idx).fillna("NA")
    g_codes, g_uniques = pd.factorize(genes, sort=True)
    n_g = len(g_uniques)
    n_s = len(cols)
    g_cnt_mat = np.zeros((n_g, n_s), dtype=np.float64)
    g_ab_mat = np.zeros((n_g, n_s), dtype=np.float64)
    w_len_mat = np.zeros((n_g, n_s), dtype=np.float64)
    mean_len_mat = np.zeros((n_g, n_s), dtype=np.float64)
    tx_per_g = np.maximum(1, np.bincount(g_codes, minlength=n_g)).astype(np.float64)
    for j in range(n_s):
        cnt_j = cnt_mat[:, j]
        len_j = np.clip(len_raw_mat[:, j], 1.0, None)
        rate_j = cnt_j / len_j
        rsum = float(rate_j.sum())
        tpm_j = (rate_j * (1e6 / rsum)) if rsum > 0.0 else np.zeros_like(rate_j)
        w_tx_j = tpm_j * len_j
        g_cnt_mat[:, j] = np.bincount(g_codes, weights=cnt_j, minlength=n_g)
        g_ab_mat[:, j] = np.bincount(g_codes, weights=tpm_j, minlength=n_g)
        w_len_mat[:, j] = np.bincount(g_codes, weights=w_tx_j, minlength=n_g)
        mean_len_mat[:, j] = np.bincount(g_codes, weights=len_j, minlength=n_g) / tx_per_g
    with np.errstate(divide="ignore", invalid="ignore"):
        g_len_mat = np.where(g_ab_mat > 0.0, w_len_mat / np.where(g_ab_mat > 0.0, g_ab_mat, 1.0), mean_len_mat)
    log_l = np.log(np.clip(g_len_mat, 1.0, None))
    norm_mat_arr = np.exp(log_l - log_l.mean(axis=1, keepdims=True))
    lib = g_cnt_mat.sum(axis=0)
    mean_gene_len = g_len_mat.mean(axis=1)
    scaled_raw = g_ab_mat * mean_gene_len[:, None]
    scaled_sum = scaled_raw.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled_arr = np.where(scaled_sum[None, :] > 0.0, scaled_raw / np.where(scaled_sum[None, :] > 0.0, scaled_sum[None, :], 1.0) * lib[None, :], 0.0)
    g_idx = pd.Index(g_uniques, name=genes.name)
    return {
        "counts": pd.DataFrame(g_cnt_mat, index=g_idx, columns=cols),
        "length": pd.DataFrame(g_len_mat, index=g_idx, columns=cols),
        "norm_mat": pd.DataFrame(norm_mat_arr, index=g_idx, columns=cols),
        "abundance": pd.DataFrame(g_ab_mat, index=g_idx, columns=cols),
        "counts_length_scaled": pd.DataFrame(scaled_arr, index=g_idx, columns=cols),
    }
