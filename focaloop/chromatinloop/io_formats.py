"""Magic-byte `.dat` sniffing, streaming BigWig v4 reader/writer, and Cooler v3 HDF5 + ICE balancer."""

from __future__ import annotations

import bz2
import gzip
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
from typing import Any, Iterator
import zlib

import numpy as np
import pandas as pd


def sniff_compression_and_kind(path: str | Path) -> tuple[str, str]:
    """Inspect magic bytes of a file (including Galaxy `.dat` datasets) -> `(compression, format_kind)`."""
    p = Path(path)
    with open(p, "rb") as fh:
        head = fh.read(512)
    if head.startswith(b"\x26\xfc\x8f\x88") or head.startswith(b"\x88\x8f\xfc\x26"):
        return "none", "bigwig"
    if head.startswith(b"\x89HDF\r\n\x1a\n"):
        return "none", "hdf5"
    if head.startswith(b"\x28\xb5\x2f\xfd"):
        import zstandard as zstd

        with open(p, "rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                sample = reader.read(4096)
        return "zstd", _classify_text_payload(sample)
    if head.startswith(b"\x1f\x8b"):
        try:
            with gzip.open(p, "rb") as gzf:
                sample = gzf.read(4096)
            if sample.startswith(b"BAM\x01"):
                return "none", "bam"
            return "gzip", _classify_text_payload(sample)
        except Exception:
            return "gzip", "fastq"
    if head.startswith(b"BZh"):
        with bz2.open(p, "rb") as bzf:
            sample = bzf.read(4096)
        return "bzip2", _classify_text_payload(sample)
    if head.startswith(b"BAM\x01"):
        return "none", "bam"
    return "none", _classify_text_payload(head)


_CIGAR_TOKEN_RE = re.compile(r"^(?:\*|(?:[0-9]+[MIDNSHP=X])+)$")


def _is_juicer_strand(tok: str) -> bool:
    return tok in ("+", "-") or (bool(tok) and tok.lstrip("-").isdigit())


def _is_cigar_token(tok: str) -> bool:
    return bool(tok and _CIGAR_TOKEN_RE.match(tok))


def _norm_juicer_strand(tok: str) -> str:
    return "+" if tok in ("0", "+") else "-"


def parse_hic_pair_record(
    line: str,
    *,
    allow_minimal_5col: bool = True,
    valid_chroms: set[str] | None = None,
    columns_spec: list[str] | tuple[str, ...] | None = None,
) -> tuple[str, str, int, str, int, str, str, int, int] | None:
    """Parse 4DN `.pairs` or Juicer long (16-col `merged_nodups`), medium (9/11-col), or short (8/10-col) pair row."""
    f = line.split()
    if len(f) < 5:
        return None

    # 0. Explicit `#columns:` header specification when present in 4DN `.pairs`
    if columns_spec and len(f) >= len(columns_spec):
        cmap = {col_name: idx for idx, col_name in enumerate(columns_spec)}
        req_k = ("chrom1", "pos1", "chrom2", "pos2")
        if all(k in cmap for k in req_k):
            p1_s, p2_s = f[cmap["pos1"]], f[cmap["pos2"]]
            if p1_s.isdigit() and p2_s.isdigit():
                pos1, pos2 = int(p1_s), int(p2_s)
                if pos1 <= 0 or pos2 <= 0:
                    return None
                rid = f[cmap["readID"]] if "readID" in cmap else "."
                st1_raw = f[cmap["strand1"]] if "strand1" in cmap else "+"
                st2_raw = f[cmap["strand2"]] if "strand2" in cmap else "+"
                st1 = "-" if st1_raw == "-" else "+"
                st2 = "-" if st2_raw == "-" else "+"
                mq1 = int(f[cmap["mapq1"]]) if ("mapq1" in cmap and f[cmap["mapq1"]].lstrip("-").isdigit()) else 30
                mq2 = int(f[cmap["mapq2"]]) if ("mapq2" in cmap and f[cmap["mapq2"]].lstrip("-").isdigit()) else 30
                return (rid, f[cmap["chrom1"]], pos1, f[cmap["chrom2"]], pos2, st1, st2, mq1, mq2)

    # 1. Juicer `merged_nodups` 14-16 col long format:
    #    <str1> <chr1> <pos1> <frag1> <str2> <chr2> <pos2> <frag2> <mapq1> <cigar1> <seq1> <mapq2> <cigar2> <seq2> [rname1 rname2]
    if (
        len(f) >= 14
        and _is_juicer_strand(f[0])
        and f[2].isdigit()
        and f[3].lstrip("-").isdigit()
        and _is_juicer_strand(f[4])
        and f[6].isdigit()
        and f[7].lstrip("-").isdigit()
        and f[8].lstrip("-").isdigit()
        and _is_cigar_token(f[9])
        and f[11].lstrip("-").isdigit()
        and _is_cigar_token(f[12])
    ):
        pos1, pos2 = int(f[2]), int(f[6])
        if pos1 <= 0 or pos2 <= 0:
            return None
        rid = f[14] if len(f) >= 15 else "."
        return (rid, f[1], pos1, f[5], pos2, _norm_juicer_strand(f[0]), _norm_juicer_strand(f[4]), int(f[8]), int(f[11]))

    # 2. 4DN .pairs: <readID> <chr1> <pos1> <chr2> <pos2> <strand1> <strand2> [pair_type] [mapq1 mapq2]
    #    Checked BEFORE Juicer medium so numeric contigs ('1', '2') with +/- strands never misparse as Juicer strands.
    if (
        len(f) >= 7
        and f[2].isdigit()
        and f[4].isdigit()
        and f[5] in ("+", "-", ".")
        and f[6] in ("+", "-", ".")
    ):
        pos1, pos2 = int(f[2]), int(f[4])
        if pos1 <= 0 or pos2 <= 0:
            return None
        st1 = "-" if f[5] == "-" else "+"
        st2 = "-" if f[6] == "-" else "+"
        if len(f) >= 10 and f[8].lstrip("-").isdigit() and f[9].lstrip("-").isdigit():
            mq1, mq2 = int(f[8]), int(f[9])
        elif len(f) >= 9 and f[7].lstrip("-").isdigit() and f[8].lstrip("-").isdigit():
            mq1, mq2 = int(f[7]), int(f[8])
        else:
            mq1, mq2 = 30, 30
        return (f[0], f[1], pos1, f[3], pos2, st1, st2, mq1, mq2)

    is_med_shape = (
        len(f) >= 9
        and _is_juicer_strand(f[1])
        and f[2] not in ("+", "-", ".")
        and f[3].isdigit()
        and f[4].lstrip("-").isdigit()
        and _is_juicer_strand(f[5])
        and f[6] not in ("+", "-", ".")
        and f[7].isdigit()
        and f[8].lstrip("-").isdigit()
    )
    is_short_shape = (
        len(f) >= 8
        and _is_juicer_strand(f[0])
        and f[1] not in ("+", "-", ".")
        and f[2].isdigit()
        and f[3].lstrip("-").isdigit()
        and _is_juicer_strand(f[4])
        and f[5] not in ("+", "-", ".")
        and f[6].isdigit()
        and f[7].lstrip("-").isdigit()
    )

    if is_med_shape and is_short_shape:
        if valid_chroms:
            med_in = f[2] in valid_chroms and f[6] in valid_chroms
            short_in = f[1] in valid_chroms and f[5] in valid_chroms
            if short_in and not med_in:
                is_med_shape = False
            elif med_in and not short_in:
                is_short_shape = False
            elif len(f) in (8, 10):
                is_med_shape = False
        elif len(f) in (8, 10):
            is_med_shape = False
        elif f[0] in ("0", "16", "+", "-"):
            is_med_shape = False

    # 3. Juicer medium with readID: <readID> <str1> <chr1> <pos1> <frag1> <str2> <chr2> <pos2> <frag2> [mapq1 mapq2 ...]
    if is_med_shape:
        pos1, pos2 = int(f[3]), int(f[7])
        if pos1 <= 0 or pos2 <= 0:
            return None
        mq1 = int(f[9]) if (len(f) >= 11 and f[9].lstrip("-").isdigit()) else 30
        mq2 = int(f[10]) if (len(f) >= 11 and f[10].lstrip("-").isdigit()) else 30
        return (f[0], f[2], pos1, f[6], pos2, _norm_juicer_strand(f[1]), _norm_juicer_strand(f[5]), mq1, mq2)

    # 4. Juicer short without readID: <str1> <chr1> <pos1> <frag1> <str2> <chr2> <pos2> <frag2> [mapq1 mapq2]
    if is_short_shape:
        pos1, pos2 = int(f[2]), int(f[6])
        if pos1 <= 0 or pos2 <= 0:
            return None
        mq1 = int(f[8]) if (len(f) >= 10 and f[8].lstrip("-").isdigit()) else 30
        mq2 = int(f[9]) if (len(f) >= 10 and f[9].lstrip("-").isdigit()) else 30
        return (".", f[1], pos1, f[5], pos2, _norm_juicer_strand(f[0]), _norm_juicer_strand(f[4]), mq1, mq2)

    # 5. Minimal 5-6 col pairs: <readID> <chr1> <pos1> <chr2> <pos2>
    if allow_minimal_5col and 5 <= len(f) <= 6 and f[2].isdigit() and f[4].isdigit():
        pos1, pos2 = int(f[2]), int(f[4])
        if pos1 <= 0 or pos2 <= 0:
            return None
        return (f[0], f[1], pos1, f[3], pos2, "+", "+", 30, 30)

    return None


def _classify_text_payload(sample: bytes) -> str:
    txt = sample.decode("utf-8", errors="replace").lstrip()
    if not txt:
        return "tabular"
    if txt.startswith("## pairs format"):
        return "pairs"
    if txt.startswith("##gff-version"):
        return "gff3"
    if txt.startswith(">"):
        return "fasta"
    if txt.startswith("@") and "\n+\n" in txt[:2000] or ("\n+" in txt[:2000] and not txt.startswith("@HD\t") and not txt.startswith("@SQ\t")):
        return "fastq"
    lines = [ln for ln in txt.splitlines() if ln.strip() and not ln.startswith("#")]
    if lines:
        cols = lines[0].split("\t")
        if len(cols) >= 9 and ('gene_id "' in cols[8] or 'transcript_id "' in cols[8]):
            return "gtf"
        if len(cols) >= 9 and ("ID=" in cols[8] or "Parent=" in cols[8]):
            return "gff3"
        if parse_hic_pair_record(lines[0], allow_minimal_5col=False) is not None:
            return "pairs"
    return "tabular"


def open_text_auto(path: str | Path):
    comp, _ = sniff_compression_and_kind(path)
    if comp == "gzip":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    if comp == "bzip2":
        return bz2.open(path, "rt", encoding="utf-8", errors="replace")
    if comp == "zstd":
        import io
        import zstandard as zstd

        fh = open(path, "rb")
        dctx = zstd.ZstdDecompressor()
        return io.TextIOWrapper(dctx.stream_reader(fh), encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def iter_fastq_records(path: str | Path, max_bytes: int | None = None) -> Iterator[tuple[str, str, str]]:
    """Stream `(name, seq, qual)` records from uncompressed, gzip, bzip2, or zstd FASTQ up to `max_bytes` compressed."""
    import io

    p = Path(path)
    comp, _ = sniff_compression_and_kind(p)
    raw_fh = open(p, "rb")
    try:
        if comp == "gzip" and max_bytes is not None:
            # Decompress in small 4 KiB chunks so raw_fh.tell() tracks compressed byte offsets accurately
            dobj = zlib.decompressobj(16 + zlib.MAX_WBITS)
            rem = bytearray()
            quad: list[bytes] = []
            eof = False
            while not eof:
                if raw_fh.tell() >= max_bytes and not rem:
                    break
                blk = raw_fh.read(min(4096, max(512, max_bytes - raw_fh.tell())) if raw_fh.tell() < max_bytes else 0)
                if not blk:
                    try:
                        rem.extend(dobj.flush())
                    except zlib.error:
                        pass
                    eof = True
                else:
                    try:
                        rem.extend(dobj.decompress(blk))
                        while dobj.unused_data:
                            un = dobj.unused_data
                            dobj = zlib.decompressobj(16 + zlib.MAX_WBITS)
                            rem.extend(dobj.decompress(un))
                    except zlib.error:
                        eof = True
                if b"\n" in rem or eof:
                    lines = rem.split(b"\n")
                    rem = bytearray() if eof else bytearray(lines.pop())
                    for raw_ln in lines:
                        if eof and not raw_ln and not quad:
                            continue
                        ln_b = raw_ln[:-1] if raw_ln.endswith(b"\r") else raw_ln
                        quad.append(ln_b)
                        if len(quad) == 4:
                            hb, sb, pb, qb = quad
                            if hb.startswith(b"@") and pb.startswith(b"+") and len(sb) == len(qb) and len(sb) > 0:
                                qname = hb[1:].decode("ascii", errors="replace").strip().split()[0]
                                yield qname, sb.decode("ascii", errors="replace"), qb.decode("ascii", errors="replace")
                                quad.clear()
                            else:
                                quad.pop(0)
            return

        if comp == "gzip":
            stream = gzip.GzipFile(fileobj=raw_fh, mode="rb")
        elif comp == "bzip2":
            stream = bz2.BZ2File(raw_fh, mode="rb")
        elif comp == "zstd":
            import zstandard as zstd

            stream = zstd.ZstdDecompressor().stream_reader(raw_fh)
        else:
            stream = raw_fh  # type: ignore[assignment]

        reader = io.BufferedReader(stream, buffer_size=4096 if max_bytes is not None else 65536)  # type: ignore[arg-type]
        while True:
            if max_bytes is not None and raw_fh.tell() >= max_bytes and comp != "none":
                break
            if max_bytes is not None and comp == "none" and reader.tell() >= max_bytes:
                break
            h = reader.readline()
            if not h:
                break
            s = reader.readline()
            pl = reader.readline()
            q = reader.readline()
            if not s or not pl or not q:
                break
            h_str = h.decode("ascii", errors="replace").strip()
            if not h_str.startswith("@"):
                continue
            qname = h_str[1:].split()[0]
            seq = s.decode("ascii", errors="replace").rstrip("\r\n")
            qual = q.decode("ascii", errors="replace").rstrip("\r\n")
            if len(seq) == len(qual) and len(seq) > 0:
                yield qname, seq, qual
    finally:
        raw_fh.close()


def _parse_attr_value(attrs: str, keys: tuple[str, ...]) -> str:
    for key in keys:
        qpat = f'{key} "'
        idx = attrs.find(qpat)
        if idx >= 0:
            sub = attrs[idx + len(qpat) :]
            end = sub.find('"')
            if end > 0:
                return sub[:end]
        epat = f"{key}="
        for tok in attrs.split("\x3b"):
            tok = tok.strip()
            if tok.startswith(epat):
                val = tok[len(epat) :].strip('"')
                if val.startswith("gene-"):
                    val = val[5:]
                return val
    return ""


def _parse_gene_label(attrs: str) -> str:
    return _parse_attr_value(attrs, ("gene_name", "Name", "gene", "locus_tag", "gene_id", "ID"))


def _parse_transcript_id(attrs: str) -> str:
    return _parse_attr_value(attrs, ("transcript_id", "Parent", "gene_id", "ID"))


def extract_tss_bed_from_annotation(annot_path: str | Path, out_bed: str | Path) -> int:
    """Extract unique 1-bp 5' TSS coordinates from GTF or GFF3 (with `exon`/`CDS`-only fallback)."""
    seen: set[tuple[str, int, str]] = set()
    rows: list[tuple[str, int, str, str]] = []
    exon_tx_spans: dict[tuple[str, str, str], tuple[int, int, str]] = {}

    with open_text_auto(annot_path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 9:
                continue
            ftype = parts[2]
            try:
                s1 = int(parts[3])
                e1 = int(parts[4])
            except ValueError:
                continue
            strand = "-" if parts[6] == "-" else "+"

            if ftype in ("transcript", "mRNA", "gene"):
                tss0 = max(0, (e1 - 1) if strand == "-" else (s1 - 1))
                key = (parts[0], tss0, strand)
                if key not in seen:
                    seen.add(key)
                    gname = _parse_gene_label(parts[8]) or f"tss_{len(rows) + 1}"
                    rows.append((parts[0], tss0, gname, strand))
            elif ftype in ("exon", "CDS"):
                tx_id = _parse_transcript_id(parts[8]) or _parse_gene_label(parts[8]) or f"{parts[0]}:{s1}"
                gname = _parse_gene_label(parts[8]) or tx_id
                tkey = (parts[0], tx_id, strand)
                if tkey in exon_tx_spans:
                    old_s, old_e, old_g = exon_tx_spans[tkey]
                    exon_tx_spans[tkey] = (min(old_s, s1), max(old_e, e1), old_g or gname)
                else:
                    exon_tx_spans[tkey] = (s1, e1, gname)

    if not rows and exon_tx_spans:
        for (ch, _, strand), (min_s1, max_e1, gname) in exon_tx_spans.items():
            tss0 = max(0, (max_e1 - 1) if strand == "-" else (min_s1 - 1))
            key = (ch, tss0, strand)
            if key not in seen:
                seen.add(key)
                rows.append((ch, tss0, gname or f"tss_{len(rows) + 1}", strand))

    out_p = Path(out_bed)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as fo:
        for ch, pos0, nm, st in rows:
            fo.write(f"{ch}\t{pos0}\t{pos0 + 1}\t{nm}\t0\t{st}\n")
    return len(rows)


def load_tss_lookup(annot_path: str | Path | None) -> dict[str, tuple[np.ndarray, list[str]]]:
    """Build `{chrom: (sorted_tss_pos, gene_names)}` for fast nearest-TSS annotation (`exon`-only GTF safe)."""
    if not annot_path or not Path(annot_path).is_file():
        return {}
    by_chr: dict[str, list[tuple[int, str]]] = {}
    seen: set[tuple[str, str]] = set()
    exon_gene_spans: dict[tuple[str, str, str], tuple[int, int]] = {}

    with open_text_auto(annot_path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 9:
                continue
            ftype = parts[2]
            try:
                s1, e1 = int(parts[3]), int(parts[4])
            except ValueError:
                continue
            strand = "-" if parts[6] == "-" else "+"

            if ftype in ("gene", "mRNA", "transcript"):
                glabel = _parse_gene_label(parts[8])
                if not glabel or (parts[0], glabel) in seen:
                    continue
                seen.add((parts[0], glabel))
                tss0 = max(0, (e1 - 1) if strand == "-" else (s1 - 1))
                by_chr.setdefault(parts[0], []).append((tss0, glabel))
            elif ftype in ("exon", "CDS"):
                glabel = _parse_gene_label(parts[8]) or _parse_transcript_id(parts[8])
                if glabel:
                    gkey = (parts[0], glabel, strand)
                    if gkey in exon_gene_spans:
                        os1, oe1 = exon_gene_spans[gkey]
                        exon_gene_spans[gkey] = (min(os1, s1), max(oe1, e1))
                    else:
                        exon_gene_spans[gkey] = (s1, e1)

    if not by_chr and exon_gene_spans:
        for (ch, glabel, strand), (min_s1, max_e1) in exon_gene_spans.items():
            if (ch, glabel) not in seen:
                seen.add((ch, glabel))
                tss0 = max(0, (max_e1 - 1) if strand == "-" else (min_s1 - 1))
                by_chr.setdefault(ch, []).append((tss0, glabel))

    out: dict[str, tuple[np.ndarray, list[str]]] = {}
    for ch, items in by_chr.items():
        items.sort(key=lambda x: x[0])
        out[ch] = (np.array([x[0] for x in items], dtype=np.int64), [x[1] for x in items])
    return out


def annotate_peaks_nearest_tss(
    peaks_df: pd.DataFrame,
    tss_lookup: dict[str, tuple[np.ndarray, list[str]]],
) -> tuple[list[str], list[float]]:
    genes: list[str] = []
    dists: list[float] = []
    for ch, s0, e0 in zip(peaks_df["chrom"], peaks_df["start"], peaks_df["end"]):
        mid = int((int(s0) + int(e0)) // 2)
        entry = tss_lookup.get(str(ch))
        if not entry or entry[0].size == 0:
            genes.append("")
            dists.append(np.nan)
            continue
        pos_arr, gnames = entry
        idx = int(np.searchsorted(pos_arr, mid))
        if idx <= 0:
            best_i = 0
        elif idx >= len(pos_arr):
            best_i = len(pos_arr) - 1
        else:
            best_i = (idx - 1) if abs(mid - int(pos_arr[idx - 1])) <= abs(int(pos_arr[idx]) - mid) else idx
        genes.append(gnames[best_i])
        dists.append(float(mid - int(pos_arr[best_i])))
    return genes, dists


def write_bigwig(bedgraph_path: str | Path, chrom_sizes_path: str | Path, out_bw_path: str | Path) -> Path:
    """Convert sorted `bedGraph` + `chrom.sizes` into UCSC BigWig v4."""
    out_p = Path(out_bw_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bg_p = Path(bedgraph_path)
    cs_p = Path(chrom_sizes_path)

    exe = shutil.which("bedGraphToBigWig")
    if exe and bg_p.is_file() and bg_p.stat().st_size > 0:
        res = subprocess.run([exe, str(bg_p), str(cs_p), str(out_p)], capture_output=True, text=True)
        if res.returncode == 0 and out_p.is_file() and out_p.stat().st_size > 0:
            return out_p

    return _write_bigwig_pure_python(bg_p, cs_p, out_p)


def _build_cirtree_bytes(
    block_offsets: list[tuple[int, int, int, int, int]],
    full_index_offset: int,
    block_size_rt: int = 256,
) -> tuple[bytes, int]:
    """Build valid arbitrary-depth multi-level UCSC BigWig R+ `cirTree` (`<= block_size_rt` children per node)."""
    if not block_offsets:
        leaf_hdr = struct.pack("<BBH", 1, 0, 0)
        return leaf_hdr, full_index_offset + 48 + len(leaf_hdr)

    # Level 0: leaf nodes (each <= block_size_rt blocks)
    leaves: list[tuple[int, int, int, int, bytes]] = []
    for k in range(0, len(block_offsets), block_size_rt):
        grp = block_offsets[k : k + block_size_rt]
        lh = struct.pack("<BBH", 1, 0, len(grp))
        lb = b"".join(struct.pack("<IIIIQQ", c0, sb, c0, eb, off, sz) for c0, sb, eb, off, sz in grp)
        leaves.append((grp[0][0], grp[0][1], grp[-1][0], grp[-1][2], lh + lb))

    if len(leaves) == 1:
        blob = leaves[0][4]
        return blob, full_index_offset + 48 + len(blob)

    # Build bottom-up internal node hierarchy so EVERY internal node has <= block_size_rt children
    # Each internal node entry is `(sc, sb, ec, eb, child_indices_in_lower_level)`
    levels_children: list[list[tuple[int, int, int, int, list[int]]]] = []
    cur_bounds = [(sc, sb, ec, eb) for sc, sb, ec, eb, _ in leaves]
    while len(cur_bounds) > 1:
        parent_level: list[tuple[int, int, int, int, list[int]]] = []
        for k in range(0, len(cur_bounds), block_size_rt):
            c_idxs = list(range(k, min(len(cur_bounds), k + block_size_rt)))
            sc, sb = cur_bounds[c_idxs[0]][0], cur_bounds[c_idxs[0]][1]
            ec, eb = cur_bounds[c_idxs[-1]][2], cur_bounds[c_idxs[-1]][3]
            parent_level.append((sc, sb, ec, eb, c_idxs))
        levels_children.append(parent_level)
        cur_bounds = [(sc, sb, ec, eb) for sc, sb, ec, eb, _ in parent_level]

    # Reverse so levels_top_down[0] is the single root internal node and levels_top_down[-1] points to `leaves`
    levels_top_down = list(reversed(levels_children))

    # Compute exact file offsets starting at full_index_offset + 48
    cur_off = full_index_offset + 48
    level_node_offsets: list[list[int]] = []
    for lvl in levels_top_down:
        offs: list[int] = []
        for _, _, _, _, c_idxs in lvl:
            offs.append(cur_off)
            cur_off += 4 + 24 * len(c_idxs)
        level_node_offsets.append(offs)

    leaf_offsets: list[int] = []
    for _, _, _, _, blob in leaves:
        leaf_offsets.append(cur_off)
        cur_off += len(blob)
    end_file_offset = cur_off

    # Serialize internal levels top-down, then all leaf blobs
    out_chunks: list[bytes] = []
    for lvl_i, lvl in enumerate(levels_top_down):
        child_offs = level_node_offsets[lvl_i + 1] if (lvl_i + 1 < len(levels_top_down)) else leaf_offsets
        next_bounds = (
            [(x[0], x[1], x[2], x[3]) for x in levels_top_down[lvl_i + 1]]
            if (lvl_i + 1 < len(levels_top_down))
            else [(x[0], x[1], x[2], x[3]) for x in leaves]
        )
        for _, _, _, _, c_idxs in lvl:
            nh = struct.pack("<BBH", 0, 0, len(c_idxs))
            entries = b"".join(
                struct.pack("<IIIIQ", next_bounds[ci][0], next_bounds[ci][1], next_bounds[ci][2], next_bounds[ci][3], child_offs[ci])
                for ci in c_idxs
            )
            out_chunks.append(nh + entries)

    for _, _, _, _, blob in leaves:
        out_chunks.append(blob)

    return b"".join(out_chunks), end_file_offset


def _is_bedgraph_sorted(bg_path: Path, chr_to_id: dict[str, int]) -> bool:
    if not bg_path.is_file():
        return True
    prev_cid = -1
    prev_end = 0
    with open(bg_path, "r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip() or ln.startswith(("#", "track", "browser")):
                continue
            p = ln.rstrip("\r\n").split("\t")
            if len(p) < 4 or p[0] not in chr_to_id:
                continue
            cid = chr_to_id[p[0]]
            s0 = int(p[1])
            e0 = int(p[2])
            if e0 <= s0:
                continue
            if cid < prev_cid or (cid == prev_cid and s0 < prev_end):
                return False
            prev_cid = cid
            prev_end = e0
    return True


def _write_bigwig_pure_python(bg_path: Path, chrom_sizes_path: Path, out_bw: Path) -> Path:
    """Streaming pure-Python UCSC BigWig v4 writer (`0x888FFC26`, disk-spooled zlib blocks + multi-level `cirTree`)."""
    chroms: list[tuple[str, int]] = []
    with open(chrom_sizes_path, "r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                parts = ln.strip().split("\t")
                if len(parts) >= 2 and int(parts[1]) > 0:
                    chroms.append((parts[0], int(parts[1])))
    if not chroms:
        chroms = [("chr1", 1000)]
    chroms.sort(key=lambda x: x[0])
    chr_to_id = {c: i for i, (c, _) in enumerate(chroms)}

    bases_cov = 0
    min_val = math.inf
    max_val = -math.inf
    sum_data = 0.0
    sum_sq = 0.0
    uncompress_buf_size = 0
    block_meta: list[tuple[int, int, int, int]] = []  # (cid0, s_min, e_max, comp_len)

    def _iter_sorted_records() -> Iterator[tuple[int, int, int, float]]:
        if not bg_path.is_file():
            return
        if _is_bedgraph_sorted(bg_path, chr_to_id):
            with open(bg_path, "r", encoding="utf-8") as fh:
                for ln in fh:
                    if not ln.strip() or ln.startswith(("#", "track", "browser")):
                        continue
                    p = ln.rstrip("\r\n").split("\t")
                    if len(p) < 4 or p[0] not in chr_to_id:
                        continue
                    cid = chr_to_id[p[0]]
                    s0, e0 = max(0, int(p[1])), min(chroms[cid][1], int(p[2]))
                    if e0 > s0:
                        yield cid, s0, e0, float(p[3])
        else:
            # Fallback sort for external unsorted bedGraph inputs using compact numpy structured array
            c_arr: list[int] = []
            s_arr: list[int] = []
            e_arr: list[int] = []
            v_arr: list[float] = []
            with open(bg_path, "r", encoding="utf-8") as fh:
                for ln in fh:
                    if not ln.strip() or ln.startswith(("#", "track", "browser")):
                        continue
                    p = ln.rstrip("\r\n").split("\t")
                    if len(p) < 4 or p[0] not in chr_to_id:
                        continue
                    cid = chr_to_id[p[0]]
                    s0, e0 = max(0, int(p[1])), min(chroms[cid][1], int(p[2]))
                    if e0 > s0:
                        c_arr.append(cid)
                        s_arr.append(s0)
                        e_arr.append(e0)
                        v_arr.append(float(p[3]))
            if c_arr:
                ca = np.asarray(c_arr, dtype=np.int32)
                sa = np.asarray(s_arr, dtype=np.uint32)
                ea = np.asarray(e_arr, dtype=np.uint32)
                va = np.asarray(v_arr, dtype=np.float32)
                order = np.lexsort((ea, sa, ca))
                for idx in order:
                    yield int(ca[idx]), int(sa[idx]), int(ea[idx]), float(va[idx])

    with tempfile.TemporaryFile(dir=out_bw.parent) as tmp_blocks_fh:
        chunk: list[tuple[int, int, int, float]] = []

        def _flush_chunk() -> None:
            nonlocal uncompress_buf_size
            if not chunk:
                return
            cid0 = chunk[0][0]
            s_min = chunk[0][1]
            e_max = chunk[-1][2]
            sec_hdr = struct.pack("<IIIIIBBH", cid0, s_min, e_max, 0, 0, 1, 0, len(chunk))
            items_bin = b"".join(struct.pack("<IIf", s, e, v) for _, s, e, v in chunk)
            raw_sec = sec_hdr + items_bin
            if len(raw_sec) > uncompress_buf_size:
                uncompress_buf_size = len(raw_sec)
            comp_sec = zlib.compress(raw_sec, 6)
            tmp_blocks_fh.write(comp_sec)
            block_meta.append((cid0, s_min, e_max, len(comp_sec)))
            chunk.clear()

        for cid, s0, e0, val in _iter_sorted_records():
            if chunk and (chunk[-1][0] != cid or len(chunk) >= 512):
                _flush_chunk()
            chunk.append((cid, s0, e0, val))
            span = e0 - s0
            bases_cov += span
            if val < min_val:
                min_val = val
            if val > max_val:
                max_val = val
            sum_data += val * span
            sum_sq += (val * val) * span
        _flush_chunk()

        if bases_cov == 0:
            min_val = 0.0
            max_val = 0.0
        if uncompress_buf_size < 32768:
            uncompress_buf_size = 32768

        max_key_size = max(1, max(len(c.encode("utf-8")) for c, _ in chroms))
        bpt_hdr = struct.pack("<IIIIQQ", 0x78CA8C91, max(1, len(chroms)), max_key_size, 8, len(chroms), 0)
        bpt_leaf_hdr = struct.pack("<BBH", 1, 0, len(chroms))
        bpt_items = b"".join(
            c.encode("utf-8").ljust(max_key_size, b"\x00") + struct.pack("<II", i, clen)
            for i, (c, clen) in enumerate(chroms)
        )
        chrom_tree_bytes = bpt_hdr + bpt_leaf_hdr + bpt_items

        total_summary_offset = 64
        chrom_tree_offset = 104
        full_data_offset = chrom_tree_offset + len(chrom_tree_bytes)

        block_offsets: list[tuple[int, int, int, int, int]] = []
        cur_off = full_data_offset + 8
        for cid0, s_min, e_max, comp_len in block_meta:
            block_offsets.append((cid0, s_min, e_max, cur_off, comp_len))
            cur_off += comp_len
        full_index_offset = cur_off

        if not block_offsets:
            s_chr, s_base, e_chr, e_base = 0, 0, 0, 0
        else:
            s_chr, s_base = block_offsets[0][0], block_offsets[0][1]
            e_chr, e_base = block_offsets[-1][0], block_offsets[-1][2]

        block_size_rt = 256
        rt_nodes, end_file_offset = _build_cirtree_bytes(block_offsets, full_index_offset, block_size_rt=block_size_rt)
        rt_hdr = struct.pack(
            "<IIQIIIIQII",
            0x2468ACE0,
            block_size_rt,
            len(block_offsets),
            s_chr,
            s_base,
            e_chr,
            e_base,
            end_file_offset,
            1,
            0,
        )

        bw_hdr = struct.pack(
            "<IHHQQQHHQQIQ",
            0x888FFC26,
            4,
            0,
            chrom_tree_offset,
            full_data_offset,
            full_index_offset,
            0,
            0,
            0,
            total_summary_offset,
            uncompress_buf_size,
            0,
        )
        summary_bytes = struct.pack("<Qdddd", bases_cov, min_val, max_val, sum_data, sum_sq)

        tmp_blocks_fh.seek(0)
        with open(out_bw, "wb") as fo:
            fo.write(bw_hdr)
            fo.write(summary_bytes)
            fo.write(chrom_tree_bytes)
            fo.write(struct.pack("<Q", len(block_meta)))
            shutil.copyfileobj(tmp_blocks_fh, fo, length=1 << 20)
            fo.write(rt_hdr)
            fo.write(rt_nodes)

    return out_bw


def _read_bigwig_chrom_map_binary(bp: Path) -> tuple[dict[str, int], dict[int, str]]:
    """Read `({chrom: length}, {chrom_id: chrom})` directly from UCSC BigWig v4 B+ tree."""
    sizes: dict[str, int] = {}
    id_to_name: dict[int, str] = {}
    with open(bp, "rb") as fh:
        hdr = fh.read(64)
        if len(hdr) < 64:
            return sizes, id_to_name
        magic = struct.unpack("<I", hdr[:4])[0]
        if magic == 0x888FFC26:
            endian = "<"
        elif magic == 0x26FC8F88:
            endian = ">"
        else:
            return sizes, id_to_name
        ctree_off = struct.unpack(f"{endian}Q", hdr[8:16])[0]
        fh.seek(ctree_off)
        bpt = fh.read(32)
        if len(bpt) < 32:
            return sizes, id_to_name
        _, _, key_sz, val_sz, _, _ = struct.unpack(f"{endian}IIIIQQ", bpt)
        if val_sz != 8 or key_sz <= 0:
            return sizes, id_to_name

        def _walk_node(node_off: int) -> None:
            fh.seek(node_off)
            nh = fh.read(4)
            if len(nh) < 4:
                return
            is_leaf, _, cnt = struct.unpack(f"{endian}BBH", nh)
            step = key_sz + 8
            raw = fh.read(cnt * step)
            if is_leaf:
                for i in range(cnt):
                    chunk = raw[i * step : (i + 1) * step]
                    if len(chunk) < step:
                        break
                    cname = chunk[:key_sz].rstrip(b"\x00").decode("utf-8", errors="replace")
                    cid, clen = struct.unpack(f"{endian}II", chunk[key_sz:])
                    if cname and clen > 0:
                        sizes[cname] = max(sizes.get(cname, 0), int(clen))
                        id_to_name[int(cid)] = cname
            else:
                child_offs = [
                    struct.unpack(f"{endian}Q", raw[i * step + key_sz : (i + 1) * step])[0]
                    for i in range(cnt)
                    if len(raw[i * step : (i + 1) * step]) == step
                ]
                for coff in child_offs:
                    _walk_node(coff)

        _walk_node(ctree_off + 32)
    return sizes, id_to_name


def _read_bigwig_chrom_sizes_binary(bp: Path) -> dict[str, int]:
    sizes, _ = _read_bigwig_chrom_map_binary(bp)
    return sizes


def _convert_bigwig_to_wig_pure_python(bw_path: Path, out_wig: Path) -> None:
    """Pure-Python streaming BigWig v4 -> WIG/bedGraph decoder (handles type 1 bedGraph, 2 variableStep, 3 fixedStep)."""
    _, id_to_name = _read_bigwig_chrom_map_binary(bw_path)
    with open(bw_path, "rb") as fh:
        hdr = fh.read(64)
        if len(hdr) < 64:
            raise ValueError(f"Truncated BigWig header in {bw_path}")
        magic = struct.unpack("<I", hdr[:4])[0]
        if magic == 0x888FFC26:
            endian = "<"
        elif magic == 0x26FC8F88:
            endian = ">"
        else:
            raise ValueError(f"Invalid BigWig magic in {bw_path}")

        full_index_off = struct.unpack(f"{endian}Q", hdr[24:32])[0]
        uncomp_buf_sz = struct.unpack(f"{endian}I", hdr[52:56])[0]
        is_compressed = uncomp_buf_sz > 0

        fh.seek(full_index_off)
        rt_hdr = fh.read(48)
        if len(rt_hdr) < 48:
            raise ValueError(f"Truncated BigWig R-tree header in {bw_path}")

        leaf_blocks: list[tuple[int, int]] = []

        def _collect_leaves(node_off: int) -> None:
            fh.seek(node_off)
            nh = fh.read(4)
            if len(nh) < 4:
                return
            is_leaf, _, cnt = struct.unpack(f"{endian}BBH", nh)
            if is_leaf:
                raw = fh.read(cnt * 32)
                for i in range(cnt):
                    rec = raw[i * 32 : (i + 1) * 32]
                    if len(rec) < 32:
                        break
                    _, _, _, _, doff, dsz = struct.unpack(f"{endian}IIIIQQ", rec)
                    leaf_blocks.append((int(doff), int(dsz)))
            else:
                raw = fh.read(cnt * 24)
                coffs = [
                    struct.unpack(f"{endian}Q", raw[i * 24 + 16 : (i + 1) * 24])[0]
                    for i in range(cnt)
                    if len(raw[i * 24 : (i + 1) * 24]) == 24
                ]
                for coff in coffs:
                    _collect_leaves(coff)

        _collect_leaves(full_index_off + 48)

        with open(out_wig, "w", encoding="utf-8") as fo:
            for doff, dsz in leaf_blocks:
                if dsz <= 0:
                    continue
                fh.seek(doff)
                comp = fh.read(dsz)
                raw_sec = zlib.decompress(comp) if is_compressed else comp
                if len(raw_sec) < 24:
                    continue
                cid, s_start, _, item_step, item_span, sec_type, _, item_cnt = struct.unpack(
                    f"{endian}IIIIIBBH", raw_sec[:24]
                )
                cname = id_to_name.get(int(cid))
                if not cname or item_cnt == 0:
                    continue
                body = raw_sec[24:]
                if sec_type == 1:
                    # bedGraph: (start0: uint32, end0: uint32, val: float32) * item_cnt
                    dt = np.dtype([( "s", f"{endian}u4"), ("e", f"{endian}u4"), ("v", f"{endian}f4")])
                    arr = np.frombuffer(body, dtype=dt, count=min(item_cnt, len(body) // 12))
                    lines = [f"{cname}\t{int(r['s'])}\t{int(r['e'])}\t{float(r['v']):.6g}\n" for r in arr]
                    fo.writelines(lines)
                elif sec_type == 2:
                    # variableStep: (start0: uint32, val: float32) * item_cnt
                    span_eff = max(1, int(item_span))
                    fo.write(f"variableStep chrom={cname} span={span_eff}\n")
                    dt = np.dtype([("s", f"{endian}u4"), ("v", f"{endian}f4")])
                    arr = np.frombuffer(body, dtype=dt, count=min(item_cnt, len(body) // 8))
                    lines = [f"{int(r['s']) + 1}\t{float(r['v']):.6g}\n" for r in arr]
                    fo.writelines(lines)
                elif sec_type == 3:
                    # fixedStep: (val: float32) * item_cnt
                    step_eff = max(1, int(item_step))
                    span_eff = max(1, int(item_span))
                    fo.write(f"fixedStep chrom={cname} start={int(s_start) + 1} step={step_eff} span={span_eff}\n")
                    vals = np.frombuffer(body, dtype=f"{endian}f4", count=min(item_cnt, len(body) // 4))
                    lines = [f"{float(v):.6g}\n" for v in vals]
                    fo.writelines(lines)


def _sanitize_bw_group_label(raw: str) -> str:
    base = Path(str(raw).strip().replace("\\", "/")).name
    clean = re.sub(r"\.(bigwig|bw)$", "", base, flags=re.IGNORECASE)
    grp = re.sub(r"([_.-]?(rep|r|replicate)[_.-]?\d+)$", "", clean, flags=re.IGNORECASE) or clean
    grp = re.sub(r"[^A-Za-z0-9_.-]+", "_", grp)
    grp = re.sub(r"\.{2,}", "_", grp).lstrip(".-_").rstrip("._")
    return grp or "group"


def average_bigwig_replicates(
    bw_paths: list[Path],
    bw_ids: list[str],
    out_dir: Path,
    *,
    bin_size: int = 50,
    work_dir: Path | None = None,
) -> tuple[dict[str, Path], list[tuple[str, int]]]:
    """Average replicate BigWig tracks grouped by sanitized condition stem (`<group>_rep<N>` -> `<group>.bw`)."""
    from .native import ensure_chrom_bin

    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir_resolved = out_dir.resolve()
    created_tmp = work_dir is None
    tmp_d = work_dir if work_dir is not None else Path(tempfile.mkdtemp(prefix="focaloop_bw_avg_"))
    tmp_d.mkdir(parents=True, exist_ok=True)

    try:
        groups: dict[str, list[Path]] = {}
        for bp, bid in zip(bw_paths, bw_ids):
            grp = _sanitize_bw_group_label(bid)
            groups.setdefault(grp, []).append(Path(bp))

        try:
            import pyBigWig  # type: ignore

            has_pybw = True
        except ImportError:
            has_pybw = False

        b2w_exe = shutil.which("bigWigToWig")
        chroms_dict: dict[str, int] = {}

        for bp in bw_paths:
            for ch, ln in _read_bigwig_chrom_sizes_binary(Path(bp)).items():
                chroms_dict[ch] = max(chroms_dict.get(ch, 0), int(ln))

        if not chroms_dict and has_pybw:
            import pyBigWig  # type: ignore

            for bp in bw_paths:
                with pyBigWig.open(str(bp)) as bw_h:
                    for ch, ln in (bw_h.chroms() or {}).items():
                        chroms_dict[ch] = max(chroms_dict.get(ch, 0), int(ln))

        chroms = sorted(chroms_dict.items(), key=lambda x: x[0])
        cs_path = tmp_d / "avg.chrom.sizes"
        with open(cs_path, "w", encoding="utf-8") as fcs:
            for ch, ln in chroms:
                fcs.write(f"{ch}\t{ln}\n")

        emitted: dict[str, Path] = {}
        eff_bin = max(10, int(bin_size))
        chrom_core_bin = ensure_chrom_bin("chrom_core", use_openmp=True)

        for grp, g_files in groups.items():
            bg_out = tmp_d / f"{grp}.bdg"
            if b2w_exe:
                wig_files: list[Path] = []
                procs: list[subprocess.Popen[bytes]] = []
                for idx_w, p in enumerate(g_files):
                    w_p = tmp_d / f"conv_{grp}_{idx_w}.wig"
                    wig_files.append(w_p)
                    procs.append(subprocess.Popen([b2w_exe, str(p), str(w_p)], stdout=subprocess.PIPE, stderr=subprocess.PIPE))
                for pr in procs:
                    _, perr = pr.communicate()
                    if pr.returncode != 0:
                        raise RuntimeError(f"bigWigToWig failed: {perr.decode('utf-8', errors='replace')[:300]}")
                subprocess.run(
                    [
                        str(chrom_core_bin),
                        "avg-wig",
                        "--chrom-sizes",
                        str(cs_path),
                        "--bin-size",
                        str(eff_bin),
                        "--wigs",
                        *[str(w) for w in wig_files],
                        "--out-bedgraph",
                        str(bg_out),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                for w_p in wig_files:
                    w_p.unlink(missing_ok=True)
            elif has_pybw:
                import pyBigWig  # type: ignore

                handles = [pyBigWig.open(str(p)) for p in g_files]
                try:
                    with open(bg_out, "w", encoding="utf-8") as fo:
                        for ch, clen in chroms:
                            n_bins = (clen + eff_bin - 1) // eff_bin
                            if n_bins <= 0:
                                continue
                            acc = np.zeros(n_bins, dtype=np.float64)
                            n_valid_h = 0
                            for h in handles:
                                if ch not in (h.chroms() or {}):
                                    continue
                                vals = np.array(h.stats(ch, 0, clen, type="mean", nBins=n_bins), dtype=np.float64)
                                vals = np.nan_to_num(vals, nan=0.0)
                                acc += vals
                                n_valid_h += 1
                            if n_valid_h > 0:
                                acc /= float(n_valid_h)
                            nz = np.nonzero(np.abs(acc) > 1e-9)[0]
                            for bi in nz:
                                s0 = int(bi) * eff_bin
                                e0 = min(clen, s0 + eff_bin)
                                fo.write(f"{ch}\t{s0}\t{e0}\t{acc[bi]:.6g}\n")
                finally:
                    for h in handles:
                        h.close()
            else:
                # Pure-Python BigWig v4 streaming block decoder + C99 chrom_core avg-wig
                wig_files = []
                for idx_w, p in enumerate(g_files):
                    w_p = tmp_d / f"pyconv_{grp}_{idx_w}.wig"
                    _convert_bigwig_to_wig_pure_python(p, w_p)
                    wig_files.append(w_p)
                subprocess.run(
                    [
                        str(chrom_core_bin),
                        "avg-wig",
                        "--chrom-sizes",
                        str(cs_path),
                        "--bin-size",
                        str(eff_bin),
                        "--wigs",
                        *[str(w) for w in wig_files],
                        "--out-bedgraph",
                        str(bg_out),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                for w_p in wig_files:
                    w_p.unlink(missing_ok=True)

            out_bw = (out_dir / f"{grp}.bw").resolve()
            if out_bw.parent != out_dir_resolved:
                raise ValueError(f"Refusing unsafe BigWig output path {out_bw}")
            write_bigwig(bg_out, cs_path, out_bw)
            bg_out.unlink(missing_ok=True)
            emitted[grp] = out_bw
        return emitted, chroms
    finally:
        if created_tmp:
            shutil.rmtree(tmp_d, ignore_errors=True)


def _ice_balance_coo(
    n_bins: int,
    bin1: np.ndarray,
    bin2: np.ndarray,
    count: np.ndarray,
    *,
    cis_only: bool = False,
    bin_chrom: np.ndarray | None = None,
    ignore_diags: int = 2,
    mad_max: float = 5.0,
    min_nnz: int = 10,
    max_iters: int = 200,
    tol: float = 1e-5,
) -> np.ndarray:
    """Iterative Correction (Sinkhorn-Knopp / Cooler `balance` parity, including `--cis-only`)."""
    weights = np.full(n_bins, np.nan, dtype=np.float64)
    if n_bins == 0 or count.size == 0:
        return weights

    cis_mask = (
        (bin_chrom[bin1] == bin_chrom[bin2])
        if (cis_only and bin_chrom is not None and bin_chrom.size == n_bins)
        else np.ones_like(count, dtype=bool)
    )
    diag_mask = (bin2 - bin1) >= ignore_diags
    mask = cis_mask & diag_mask
    if not np.any(mask):
        mask = cis_mask
    if not np.any(mask):
        return weights

    b1 = bin1[mask]
    b2 = bin2[mask]
    c = count[mask].astype(np.float64)
    diag_same = b1 == b2

    nnz = np.bincount(b1, minlength=n_bins) + np.bincount(b2[~diag_same], minlength=n_bins)
    marg0 = np.bincount(b1, weights=c, minlength=n_bins) + np.bincount(b2[~diag_same], weights=c[~diag_same], minlength=n_bins)

    eff_min_nnz = min(min_nnz, max(1, int(np.percentile(nnz[nnz > 0], 10)))) if np.any(nnz > 0) else 1
    valid = (nnz >= eff_min_nnz) & (marg0 > 0)
    nz_m = marg0[valid]
    if nz_m.size >= 10 and mad_max > 0:
        log_m = np.log(nz_m)
        med = float(np.median(log_m))
        mad = float(np.median(np.abs(log_m - med))) * 1.4826
        if mad > 1e-9:
            valid &= np.abs(np.log(np.maximum(marg0, 1e-30)) - med) <= mad_max * mad

    if not np.any(valid):
        return weights

    bias = np.where(valid, 1.0, 0.0)
    keep = valid[b1] & valid[b2]
    kb1 = b1[keep]
    kb2 = b2[keep]
    kc = c[keep]
    kdiag = kb1 == kb2
    if kc.size == 0:
        return weights

    for _ in range(max_iters):
        w_prod = kc * bias[kb1] * bias[kb2]
        marg = np.bincount(kb1, weights=w_prod, minlength=n_bins) + np.bincount(
            kb2[~kdiag], weights=w_prod[~kdiag], minlength=n_bins
        )
        active = valid & (marg > 0)
        if not np.any(active):
            break
        mean_m = float(np.mean(marg[active]))
        rel = marg[active] / mean_m
        bias[active] /= np.sqrt(rel)
        if float(np.var(rel)) < tol:
            break

    active = valid & (bias > 0)
    if np.any(active):
        w_prod = kc * bias[kb1] * bias[kb2]
        marg = np.bincount(kb1, weights=w_prod, minlength=n_bins) + np.bincount(
            kb2[~kdiag], weights=w_prod[~kdiag], minlength=n_bins
        )
        scale = math.sqrt(float(np.mean(marg[active]))) if np.mean(marg[active]) > 0 else 1.0
        if scale > 0:
            bias[active] /= scale
        weights[active] = bias[active]
    return weights


def _merge_key_counts(
    acc_keys: np.ndarray,
    acc_counts: np.ndarray,
    new_keys: np.ndarray,
    new_counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if new_keys.size == 0:
        return acc_keys, acc_counts
    if acc_keys.size == 0:
        return new_keys, new_counts
    cat_k = np.concatenate([acc_keys, new_keys])
    cat_c = np.concatenate([acc_counts, new_counts])
    order = np.argsort(cat_k, kind="mergesort")
    sk = cat_k[order]
    sc = cat_c[order]
    uniq_k, first_idx = np.unique(sk, return_index=True)
    summed_c = np.add.reduceat(sc, first_idx)
    return uniq_k, summed_c


def _build_chrom_bins(chroms: list[tuple[str, int]], bin_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b_chr_parts: list[np.ndarray] = []
    b_st_parts: list[np.ndarray] = []
    b_en_parts: list[np.ndarray] = []
    chrom_offset = [0]
    coord_dtype = np.int64 if max((ln for _, ln in chroms), default=0) > np.iinfo(np.int32).max else np.int32
    for cid, (_, clen) in enumerate(chroms):
        starts = np.arange(0, max(1, clen), bin_size, dtype=np.int64)
        ends = np.minimum(starts + bin_size, clen)
        b_chr_parts.append(np.full(starts.size, cid, dtype=np.int32))
        b_st_parts.append(starts.astype(coord_dtype))
        b_en_parts.append(ends.astype(coord_dtype))
        chrom_offset.append(chrom_offset[-1] + int(starts.size))
    if not b_chr_parts:
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=coord_dtype),
            np.zeros(0, dtype=coord_dtype),
            np.array([0], dtype=np.int64),
        )
    return (
        np.concatenate(b_chr_parts),
        np.concatenate(b_st_parts),
        np.concatenate(b_en_parts),
        np.array(chrom_offset, dtype=np.int64),
    )


def _write_cooler_v3_from_pixels(
    grp: Any,
    chroms: list[tuple[str, int]],
    bin_size: int,
    bin_chrom: np.ndarray,
    bin_start: np.ndarray,
    bin_end: np.ndarray,
    coff: np.ndarray,
    pix_b1: np.ndarray,
    pix_b2: np.ndarray,
    pix_cnt_i64: np.ndarray,
    cis_sum: int,
    assembly: str,
    *,
    cis_only: bool = False,
) -> dict[str, Any]:
    import datetime as dt
    import h5py

    n_bins = int(bin_chrom.size)
    weights = _ice_balance_coo(n_bins, pix_b1, pix_b2, pix_cnt_i64, cis_only=cis_only, bin_chrom=bin_chrom)
    bin1_offset = np.searchsorted(pix_b1, np.arange(n_bins + 1, dtype=np.int64), side="left").astype(np.int64)

    all_ascii = all(all(ord(ch) < 128 for ch in c) for c, _ in chroms)
    enc_name = "ascii" if all_ascii else "utf-8"
    max_cname = max(8, max((len(c.encode(enc_name, errors="replace")) for c, _ in chroms), default=8))
    str_dt = h5py.string_dtype(encoding=enc_name, length=max_cname)
    enum_dt = h5py.enum_dtype({c: i for i, (c, _) in enumerate(chroms)}, basetype=np.int32)

    coord_dtype = np.int64 if max((ln for _, ln in chroms), default=0) > np.iinfo(np.int32).max else np.int32
    cnt_dtype = np.int64 if (pix_cnt_i64.size > 0 and int(pix_cnt_i64.max()) > np.iinfo(np.int32).max) else np.int32
    pix_cnt = pix_cnt_i64.astype(cnt_dtype)
    tot_sum = int(pix_cnt_i64.sum(dtype=np.int64))

    g_chr = grp.create_group("chroms")
    g_chr.create_dataset(
        "name",
        data=np.array([c.encode(enc_name, errors="replace") for c, _ in chroms], dtype=str_dt),
        compression="gzip",
    )
    g_chr.create_dataset("length", data=np.array([ln for _, ln in chroms], dtype=coord_dtype), compression="gzip")

    g_bins = grp.create_group("bins")
    g_bins.create_dataset("chrom", data=bin_chrom, dtype=enum_dt, compression="gzip")
    g_bins.create_dataset("start", data=bin_start.astype(coord_dtype), compression="gzip")
    g_bins.create_dataset("end", data=bin_end.astype(coord_dtype), compression="gzip")
    ds_w = g_bins.create_dataset("weight", data=weights, dtype=np.float64, compression="gzip")
    ds_w.attrs["cis_only"] = bool(cis_only)
    ds_w.attrs["ignore_diags"] = 2
    ds_w.attrs["mad_max"] = 5
    ds_w.attrs["min_nnz"] = 10
    ds_w.attrs["tol"] = 1e-5

    g_pix = grp.create_group("pixels")
    g_pix.create_dataset("bin1_id", data=pix_b1, dtype=np.int64, compression="gzip")
    g_pix.create_dataset("bin2_id", data=pix_b2, dtype=np.int64, compression="gzip")
    g_pix.create_dataset("count", data=pix_cnt, dtype=cnt_dtype, compression="gzip")

    g_idx = grp.create_group("indexes")
    g_idx.create_dataset("chrom_offset", data=coff, dtype=np.int64, compression="gzip")
    g_idx.create_dataset("bin1_offset", data=bin1_offset, dtype=np.int64, compression="gzip")

    grp.attrs["format"] = "HDF5::Cooler"
    grp.attrs["format-version"] = 3
    grp.attrs["format-url"] = "https://github.com/open2c/cooler"
    grp.attrs["bin-type"] = "fixed"
    grp.attrs["bin-size"] = int(bin_size)
    grp.attrs["storage-mode"] = "symmetric-upper"
    grp.attrs["genome-assembly"] = assembly
    grp.attrs["generated-by"] = "focaloop-chromatinloop"
    grp.attrs["creation-date"] = dt.datetime.now(dt.timezone.utc).isoformat()
    grp.attrs["nbins"] = int(n_bins)
    grp.attrs["nchroms"] = int(len(chroms))
    grp.attrs["nnz"] = int(pix_cnt.size)
    grp.attrs["sum"] = tot_sum
    grp.attrs["cis"] = int(cis_sum)

    return {
        "bin_size": int(bin_size),
        "nbins": int(n_bins),
        "nnz": int(pix_cnt.size),
        "sum": tot_sum,
        "cis": int(cis_sum),
        "balanced_bins": int(np.isfinite(weights).sum()),
    }


def write_balanced_cool_and_mcool(
    pairs_path: str | Path | None,
    chroms: list[tuple[str, int]],
    out_cool: str | Path,
    out_mcool: str | Path | None = None,
    *,
    base_bin_size: int = 10_000,
    resolutions: list[int] | None = None,
    assembly: str = "unknown",
    cis_only: bool = False,
    chunk_pairs: int = 1_000_000,
) -> dict[str, Any]:
    """Stream `.pairs` / Juicer medium in bounded numpy chunks into ICE-balanced `.cool` and `.mcool`."""
    import h5py

    tot_bp = sum(ln for _, ln in chroms)
    eff_resolutions: list[int] = []
    if out_mcool:
        if resolutions:
            eff_resolutions = sorted({int(r) for r in resolutions if int(r) > 0})
        elif tot_bp < 5_000_000:
            eff_resolutions = sorted({base_bin_size, max(1000, base_bin_size * 2), max(5000, base_bin_size * 5)})
        else:
            eff_resolutions = sorted({base_bin_size, 50_000, 100_000, 500_000, 1_000_000})

    all_res = sorted({int(base_bin_size), *eff_resolutions})
    res_meta: dict[int, dict[str, Any]] = {}
    for r in all_res:
        b_chr, b_st, b_en, coff = _build_chrom_bins(chroms, r)
        res_meta[r] = {
            "bin_chrom": b_chr,
            "bin_start": b_st,
            "bin_end": b_en,
            "coff": coff,
            "nbins": max(1, int(b_chr.size)),
            "keys": np.zeros(0, dtype=np.int64),
            "counts": np.zeros(0, dtype=np.int64),
        }

    chr_map = {c: i for i, (c, _) in enumerate(chroms)}
    cap = max(4096, int(chunk_pairs))
    buf_c1 = np.empty(cap, dtype=np.int32)
    buf_p1 = np.empty(cap, dtype=np.int64)
    buf_c2 = np.empty(cap, dtype=np.int32)
    buf_p2 = np.empty(cap, dtype=np.int64)
    n_buf = 0
    n_pairs_loaded = 0
    cis_sum = 0

    def _flush_pair_chunk(m: int) -> None:
        nonlocal cis_sum
        if m <= 0:
            return
        c1 = buf_c1[:m]
        p1 = buf_p1[:m]
        c2 = buf_c2[:m]
        p2 = buf_p2[:m]
        cis_sum += int(np.sum(c1 == c2))
        for r, rm in res_meta.items():
            coff = rm["coff"]
            nb = rm["nbins"]
            b1_raw = np.clip(coff[c1] + (p1 // r), coff[c1], coff[c1 + 1] - 1)
            b2_raw = np.clip(coff[c2] + (p2 // r), coff[c2], coff[c2 + 1] - 1)
            lo = np.minimum(b1_raw, b2_raw)
            hi = np.maximum(b1_raw, b2_raw)
            keys = lo.astype(np.int64) * np.int64(nb) + hi.astype(np.int64)
            uk, uc = np.unique(keys, return_counts=True)
            rm["keys"], rm["counts"] = _merge_key_counts(rm["keys"], rm["counts"], uk, uc.astype(np.int64))

    if pairs_path is not None and Path(pairs_path).is_file():
        with open_text_auto(pairs_path) as fh:
            for line in fh:
                if not line or not line.strip() or line.startswith("#"):
                    continue
                parsed = parse_hic_pair_record(line, allow_minimal_5col=True)
                if parsed is None:
                    continue
                _, ch1, pos1_i, ch2, pos2_i, _, _, _, _ = parsed
                i1 = chr_map.get(ch1)
                i2 = chr_map.get(ch2)
                if i1 is None or i2 is None:
                    continue
                buf_c1[n_buf] = i1
                buf_p1[n_buf] = max(0, pos1_i - 1)
                buf_c2[n_buf] = i2
                buf_p2[n_buf] = max(0, pos2_i - 1)
                n_buf += 1
                n_pairs_loaded += 1
                if n_buf >= cap:
                    _flush_pair_chunk(n_buf)
                    n_buf = 0
        if n_buf > 0:
            _flush_pair_chunk(n_buf)

    def _emit_res(grp: Any, r: int) -> dict[str, Any]:
        rm = res_meta[r]
        nb = rm["nbins"]
        uk = rm["keys"]
        uc = rm["counts"]
        pix_b1 = (uk // nb).astype(np.int64) if uk.size > 0 else np.zeros(0, dtype=np.int64)
        pix_b2 = (uk % nb).astype(np.int64) if uk.size > 0 else np.zeros(0, dtype=np.int64)
        return _write_cooler_v3_from_pixels(
            grp,
            chroms,
            r,
            rm["bin_chrom"],
            rm["bin_start"],
            rm["bin_end"],
            rm["coff"],
            pix_b1,
            pix_b2,
            uc,
            cis_sum,
            assembly,
            cis_only=cis_only,
        )

    out_c = Path(out_cool)
    out_c.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_c, "w") as h5f:
        base_info = _emit_res(h5f, int(base_bin_size))

    mcool_info: list[dict[str, Any]] = []
    if out_mcool:
        out_m = Path(out_mcool)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(out_m, "w") as h5m:
            h5m.attrs["format"] = "HDF5::MCOOL"
            h5m.attrs["format-version"] = 2
            g_res = h5m.create_group("resolutions")
            for r in eff_resolutions:
                gr = g_res.create_group(str(int(r)))
                mcool_info.append(_emit_res(gr, int(r)))

    return {"cool": base_info, "mcool_resolutions": mcool_info, "n_pairs_loaded": int(n_pairs_loaded)}
