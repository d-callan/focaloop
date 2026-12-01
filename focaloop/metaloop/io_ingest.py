"""Universal biological input reader, identifier sanitizer, and format sniffer for MetaLoop.

Supports:
  - Raw / compressed SE & PE FASTQ / FASTA (.fastq, .fq.gz, .fastqsanger, .bz2, .zst, .dat)
  - QIIME2 .qza archives (demultiplexed FASTQs with Zip-Slip protection, BIOM v2 tables, sequences, Newick trees)
  - BIOM v1 JSON and BIOM v2.1 HDF5 feature tables (lazy-loaded so core queries require zero optional packages)
  - R .phyloseq S4 RDS archives (parsed in pure Python via lazy-loaded rdata without invoking R)
  - Single or multi-sample collections of MGnify / MAPseq / DADA2 tabular OTU and ASV matrices
"""

from __future__ import annotations

import bz2
from dataclasses import dataclass, field
import gzip
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Sequence
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import zstandard as zstd


@dataclass
class SampleReadInput:
    sample_id: str
    r1: Path
    r2: Path | None = None
    long_read: Path | None = None
    group: str = "cohort"


@dataclass
class FeatureTableBundle:
    counts_df: pd.DataFrame  # rows = features (ASVs/OTUs), cols = sample_ids
    taxonomy_df: pd.DataFrame | None = None  # index = feature_id, cols = Kingdom..Species
    sequences: dict[str, str] = field(default_factory=dict)
    tree_newick: str | None = None
    sample_metadata: pd.DataFrame | None = None
    source_format: str = "tabular"


def sanitize_identifier(raw: str, default: str = "sample") -> str:
    """Sanitize any user-supplied sample, assembly, or group identifier against traversal and CLI flag injection."""
    s = str(raw or "").strip()
    s = Path(s).name if ("/" in s or "\\" in s) else s
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", s)
    s = re.sub(r"\.\.+", "_", s)
    s = re.sub(r"^[-._]+", "", s)
    s = s.rstrip("._")
    return s[:128] if s else default


def deduplicate_identifiers(ids: Sequence[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for raw in ids:
        base = sanitize_identifier(raw)
        cnt = seen.get(base, 0) + 1
        seen[base] = cnt
        out.append(base if cnt == 1 else f"{base}_{cnt}")
    return out


def clean_sample_id(raw_id: str, strip_mate_suffix: bool = True) -> str:
    s = Path(str(raw_id)).name
    for suf in (
        ".fastqsanger.gz", ".fastqsanger", ".fastq.gz", ".fastq",
        ".fq.gz", ".fq", ".fasta.gz", ".fasta", ".fa.gz", ".fa",
        ".tabular", ".tsv", ".txt", ".qza", ".dat",
    ):
        if s.lower().endswith(suf):
            s = s[: -len(suf)]
            break
    if strip_mate_suffix:
        s = re.sub(r"_(R[12]|forward|reverse)(_001)?$", "", s, flags=re.IGNORECASE)
    return sanitize_identifier(s, default="sample")


def sniff_file_kind(path: str | Path) -> str:
    """Sniff biological container format from magic bytes rather than filename suffix."""
    p = Path(path)
    with open(p, "rb") as fh:
        head = fh.read(512)
    if len(head) >= 4 and head[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(p) as zf:
                names = zf.namelist()
                if any(n.endswith("/metadata.yaml") for n in names):
                    return "qza"
        except Exception:
            pass
        return "zip"
    if len(head) >= 8 and head[:8] == b"\x89HDF\r\n\x1a\n":
        return "biom_hdf5"
    if len(head) >= 2 and head[:2] == b"\x1f\x8b":
        try:
            with gzip.open(p, "rb") as gz:
                inner = gz.read(256)
            if inner.startswith((b"X\n", b"A\n", b"B\n")):
                return "rds"
            s_in = inner.lstrip()
            if s_in.startswith(b"@"):
                return "fastq_gz"
            if s_in.startswith(b">"):
                return "fasta_gz"
        except Exception:
            pass
        return "gzip"
    if head.startswith((b"X\n", b"A\n", b"B\n")):
        return "rds"
    if len(head) >= 3 and head[:3] == b"BZh":
        return "bzip2"
    if len(head) >= 4 and head[:4] == b"\x28\xb5\x2f\xfd":
        return "zst"
    stripped = head.lstrip()
    if stripped.startswith(b"{") and b'"rows"' in head and b'"columns"' in head:
        return "biom_json"
    if stripped.startswith(b"@"):
        return "fastq"
    if stripped.startswith(b">"):
        return "fasta"
    return "tabular"


def open_text_any(path: str | Path):
    p = Path(path)
    with open(p, "rb") as fh:
        mg = fh.read(4)
    if mg[:2] == b"\x1f\x8b":
        return gzip.open(p, "rt", encoding="utf-8", errors="replace")
    if mg[:3] == b"BZh":
        return bz2.open(p, "rt", encoding="utf-8", errors="replace")
    if mg[:4] == b"\x28\xb5\x2f\xfd":
        dctx = zstd.ZstdDecompressor()
        raw_fh = open(p, "rb")
        return io.TextIOWrapper(dctx.stream_reader(raw_fh, closefd=True), encoding="utf-8", errors="replace")
    return open(p, "r", encoding="utf-8", errors="replace")


def _safe_extract_zip_member(zf: zipfile.ZipFile, member: str, dst_dir: Path, dst_name: str) -> Path:
    out_root = dst_dir.resolve()
    clean_bn = Path(dst_name).name
    if not clean_bn or clean_bn in (".", ".."):
        raise ValueError(f"Invalid archive member filename {dst_name!r}")
    dst = (dst_dir / clean_bn).resolve()
    if not dst.is_relative_to(out_root):
        raise ValueError(f"Blocked Zip-Slip path traversal in archive member {member!r}")
    if not dst.is_file():
        with zf.open(member) as fi, open(dst, "wb") as fo:
            shutil.copyfileobj(fi, fo)
    return dst


def extract_qza_demux_reads(qza_path: str | Path, out_dir: Path) -> list[SampleReadInput]:
    """Extract per-sample SE or PE FASTQ.gz files from a QIIME2 demux .qza archive with Zip-Slip protection."""
    out_dir.mkdir(parents=True, exist_ok=True)
    samples: list[SampleReadInput] = []
    with zipfile.ZipFile(qza_path) as zf:
        names = zf.namelist()
        manifest_member = next((n for n in names if n.endswith("/data/MANIFEST")), None)
        if manifest_member:
            data_prefix = manifest_member[: -len("MANIFEST")]
            m_txt = zf.read(manifest_member).decode("utf-8", errors="replace")
            by_sid: dict[str, dict[str, Path]] = {}
            order_sids: list[str] = []
            for ln in m_txt.splitlines():
                s = ln.strip()
                if not s or s.startswith("#") or s.lower().startswith("sample-id"):
                    continue
                parts = [x.strip() for x in s.split(",")]
                if len(parts) < 3:
                    continue
                sid = sanitize_identifier(parts[0])
                fname = Path(parts[1]).name
                direction = parts[2].lower()
                member = f"{data_prefix}{fname}"
                if member not in names:
                    continue
                dst = _safe_extract_zip_member(zf, member, out_dir, fname)
                if sid not in by_sid:
                    by_sid[sid] = {}
                    order_sids.append(sid)
                by_sid[sid][direction] = dst
            for sid in order_sids:
                d = by_sid[sid]
                if "forward" in d:
                    samples.append(SampleReadInput(sample_id=sid, r1=d["forward"], r2=d.get("reverse")))
            if samples:
                return samples

        fqs = sorted(n for n in names if "/data/" in n and n.endswith((".fastq.gz", ".fastq")) and not Path(n).name.startswith("."))
        by_casava: dict[str, dict[str, Path]] = {}
        for m in fqs:
            bn = Path(m).name
            dst = _safe_extract_zip_member(zf, m, out_dir, bn)
            sid = sanitize_identifier(bn.split("_")[0])
            by_casava.setdefault(sid, {})
            if "_R2_" in bn:
                by_casava[sid]["reverse"] = dst
            else:
                by_casava[sid]["forward"] = dst
        for sid, d in by_casava.items():
            if "forward" in d:
                samples.append(SampleReadInput(sample_id=sid, r1=d["forward"], r2=d.get("reverse")))
    return samples


def _biom_to_dense_df(biom_path: Path) -> pd.DataFrame:
    import biom

    bt = biom.load_table(str(biom_path))
    n_obs, n_samp = bt.shape
    if n_obs * n_samp > 200_000_000:
        raise ValueError(f"BIOM matrix ({n_obs} x {n_samp}) exceeds safe in-memory dense threshold")
    mat = bt.matrix_data.toarray()
    obs_ids = [str(x) for x in bt.ids(axis="observation")]
    samp_ids = deduplicate_identifiers([str(x) for x in bt.ids(axis="sample")])
    return pd.DataFrame(mat, index=obs_ids, columns=samp_ids)


def read_qza_artifact(qza_path: str | Path) -> dict[str, Any]:
    """Read a QIIME2 .qza FeatureTable, FeatureData[Sequence], FeatureData[Taxonomy], or Phylogeny."""
    out: dict[str, Any] = {}
    with zipfile.ZipFile(qza_path) as zf:
        names = zf.namelist()
        biom_m = next((n for n in names if n.endswith("/data/feature-table.biom")), None)
        if biom_m:
            with tempfile.NamedTemporaryFile(suffix=".biom", delete=False) as tf:
                tf.write(zf.read(biom_m))
                tmp_b = Path(tf.name)
            try:
                out["counts_df"] = _biom_to_dense_df(tmp_b)
            finally:
                tmp_b.unlink(missing_ok=True)

        fa_m = next((n for n in names if n.endswith("/data/dna-sequences.fasta")), None)
        if fa_m:
            txt = zf.read(fa_m).decode("utf-8", errors="replace")
            seqs: dict[str, str] = {}
            cur_id: str | None = None
            chunks: list[str] = []
            for ln in txt.splitlines():
                s = ln.strip()
                if not s:
                    continue
                if s.startswith(">"):
                    if cur_id is not None:
                        seqs[cur_id] = "".join(chunks)
                    cur_id = s[1:].split()[0]
                    chunks = []
                else:
                    chunks.append(s.upper())
            if cur_id is not None:
                seqs[cur_id] = "".join(chunks)
            out["sequences"] = seqs

        nwk_m = next((n for n in names if n.endswith("/data/tree.nwk")), None)
        if nwk_m:
            out["tree_newick"] = zf.read(nwk_m).decode("utf-8", errors="replace").strip()

        tax_m = next((n for n in names if n.endswith("/data/taxonomy.tsv")), None)
        if tax_m:
            out["taxonomy_raw"] = pd.read_csv(io.BytesIO(zf.read(tax_m)), sep="\t")
    return out


def read_phyloseq_rds(rds_path: str | Path) -> FeatureTableBundle:
    """Parse an R S4 phyloseq RDS file in pure Python via lazy-loaded rdata."""
    import warnings
    import rdata

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ps = rdata.read_rds(Path(rds_path))

    otu = getattr(ps, "otu_table", None)
    if otu is None:
        raise ValueError(f"RDS object {rds_path} has no otu_table slot")

    if hasattr(otu, "values") and hasattr(otu, "coords"):
        arr = np.asarray(otu.values, dtype=float)
        dims = list(otu.dims)
        r_names = [str(x) for x in otu.coords[dims[0]].values]
        c_names = [str(x) for x in otu.coords[dims[1]].values]
        counts_df = pd.DataFrame(arr, index=r_names, columns=c_names)
    else:
        counts_df = pd.DataFrame(np.asarray(otu, dtype=float))

    tax_df: pd.DataFrame | None = None
    tax_raw = getattr(ps, "tax_table", None)
    if tax_raw is not None:
        if hasattr(tax_raw, "values") and hasattr(tax_raw, "coords") and len(getattr(tax_raw, "dims", ())) == 2:
            t_arr = np.asarray(tax_raw.values, dtype=object)
            tdims = list(tax_raw.dims)
            tr_names = [str(x) for x in tax_raw.coords[tdims[0]].values]
            tc_names = [str(x) for x in tax_raw.coords[tdims[1]].values]
            tax_df = pd.DataFrame(t_arr, index=tr_names, columns=tc_names)
        else:
            flat = np.asarray(tax_raw, dtype=object).ravel()
            n_r0, n_r1 = counts_df.shape
            rank_cols = ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"]
            if n_r0 > 0 and flat.size % n_r0 == 0:
                ncol = flat.size // n_r0
                mat = flat.reshape((n_r0, ncol), order="F")
                cols = rank_cols[:ncol] if ncol <= len(rank_cols) else [f"Rank_{i+1}" for i in range(ncol)]
                tax_df = pd.DataFrame(mat, index=counts_df.index, columns=cols)
            elif n_r1 > 0 and flat.size % n_r1 == 0:
                counts_df = counts_df.T
                ncol = flat.size // n_r1
                mat = flat.reshape((n_r1, ncol), order="F")
                cols = rank_cols[:ncol] if ncol <= len(rank_cols) else [f"Rank_{i+1}" for i in range(ncol)]
                tax_df = pd.DataFrame(mat, index=counts_df.index, columns=cols)

    if tax_df is not None:
        for col in tax_df.columns:
            tax_df[col] = tax_df[col].map(
                lambda v: "" if (v is None or (isinstance(v, float) and np.isnan(v)) or str(v) in ("NA", "nan", "None")) else str(v)
            )

    sam_df: pd.DataFrame | None = None
    sam_raw = getattr(ps, "sam_data", None)
    if isinstance(sam_raw, pd.DataFrame):
        sam_df = sam_raw.copy()
        if sam_df.shape[0] == counts_df.shape[0] and sam_df.shape[0] != counts_df.shape[1]:
            counts_df = counts_df.T

    counts_df.columns = deduplicate_identifiers([str(c) for c in counts_df.columns])
    return FeatureTableBundle(
        counts_df=counts_df,
        taxonomy_df=tax_df,
        sample_metadata=sam_df,
        source_format="phyloseq_rds",
    )


def merge_otu_table_collection(
    paths: Sequence[str | Path],
    sample_ids: Sequence[str] | None = None,
) -> FeatureTableBundle:
    """Natively merge a collection of per-sample MAPseq / MGnify OTU tables (#OTU ID, count, taxonomy) into a FeatureTableBundle."""
    if not paths:
        raise ValueError("No OTU table paths supplied")
    raw_sids = [
        clean_sample_id(sample_ids[i], strip_mate_suffix=False) if (sample_ids and i < len(sample_ids)) else clean_sample_id(str(p), strip_mate_suffix=False)
        for i, p in enumerate(paths)
    ]
    sids = deduplicate_identifiers(raw_sids)

    counts_by_s: dict[str, dict[str, float]] = {}
    lineage_by_otu: dict[str, str] = {}
    for sid, p in zip(sids, paths):
        smap: dict[str, float] = {}
        saw_data_line = False
        with open_text_any(p) as fh:
            for line_no, ln in enumerate(fh, 1):
                s = ln.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split("\t")
                if len(parts) < 2:
                    continue
                oid = parts[0].strip()
                raw_cnt = parts[1].strip()
                if not saw_data_line and (
                    raw_cnt.lower() in ("count", "counts", "abundance", "reads", "value")
                    or oid.lower() in ("otu", "otu_id", "feature", "feature_id", "taxon", "id")
                ):
                    saw_data_line = True
                    continue
                saw_data_line = True
                try:
                    val = float(raw_cnt)
                except ValueError as exc:
                    raise ValueError(f"Non-numeric count {raw_cnt!r} at {p}:{line_no} for feature {oid!r}") from exc
                if not np.isfinite(val) or val < 0.0:
                    raise ValueError(f"Invalid negative or non-finite count {val!r} at {p}:{line_no} for feature {oid!r}")
                smap[oid] = smap.get(oid, 0.0) + val
                if len(parts) >= 3 and parts[2].strip() and oid not in lineage_by_otu:
                    lineage_by_otu[oid] = parts[2].strip()
        counts_by_s[sid] = smap

    all_otus = sorted({o for m in counts_by_s.values() for o in m.keys()})
    mat = np.zeros((len(all_otus), len(sids)), dtype=float)
    for j, sid in enumerate(sids):
        m = counts_by_s[sid]
        for i, oid in enumerate(all_otus):
            mat[i, j] = m.get(oid, 0.0)

    counts_df = pd.DataFrame(mat, index=all_otus, columns=sids)
    ranks = ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"]
    tax_rows = []
    for oid in all_otus:
        lin = lineage_by_otu.get(oid, "")
        toks_raw = [x.strip() for x in re.split(r"[;|]", lin) if x.strip()]
        # Handle MGnify sk__Bacteria;k__;p__Firmicutes (8-slot superkingdom+kingdom) cleanly!
        cleaned: list[str] = []
        for idx_t, tok in enumerate(toks_raw):
            if idx_t == 1 and tok in ("k__", "k__Bacteria", "k__Archaea") and toks_raw[0].startswith("sk__"):
                continue
            cleaned.append(re.sub(r"^[a-z]+__", "", tok))
        cleaned = (cleaned + [""] * 7)[:7]
        tax_rows.append(cleaned)
    tax_df = pd.DataFrame(tax_rows, index=all_otus, columns=ranks) if all_otus else pd.DataFrame(columns=ranks)
    return FeatureTableBundle(counts_df=counts_df, taxonomy_df=tax_df, source_format="mapseq_collection")


def read_feature_table_any(
    table_path: str | Path,
    rep_seqs_path: str | Path | None = None,
    tree_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> FeatureTableBundle:
    """Load any supported feature table (.qza, .biom, .phyloseq RDS, DADA2/MAPseq TSV, including sample-by-sequence tables)."""
    p = Path(table_path)
    kind = sniff_file_kind(p)
    bundle: FeatureTableBundle

    if kind == "rds":
        bundle = read_phyloseq_rds(p)
    elif kind == "qza":
        q_out = read_qza_artifact(p)
        if "counts_df" not in q_out:
            raise ValueError(f"QIIME2 archive {p} does not contain a feature-table.biom")
        bundle = FeatureTableBundle(counts_df=q_out["counts_df"], source_format="qza")
    elif kind in ("biom_hdf5", "biom_json"):
        bundle = FeatureTableBundle(counts_df=_biom_to_dense_df(p), source_format=kind)
    else:
        with open_text_any(p) as fh:
            lines = [ln.rstrip("\r\n") for ln in fh if ln.strip()]
        if not lines:
            raise ValueError(f"Tabular feature table {p} is empty")
        header_idx = 0
        saw_hdr = False
        for idx, ln in enumerate(lines):
            if ln.startswith("# Constructed from biom"):
                continue
            if ln.startswith("#OTU ID") or ln.startswith("# OTU ID") or not ln.startswith("#"):
                header_idx = idx
                saw_hdr = True
                break
        if not saw_hdr:
            raise ValueError(f"Tabular feature table {p} contains only comments and zero data rows")

        hdr = lines[header_idx].lstrip("# ").split("\t")
        rows = [ln.split("\t") for ln in lines[header_idx + 1 :] if not ln.startswith("#")]
        if not rows:
            counts_df = pd.DataFrame(columns=deduplicate_identifiers(hdr[1:]))
            bundle = FeatureTableBundle(counts_df=counts_df, source_format="tabular_empty")
        else:
            raw_df = pd.DataFrame(rows)
            if len(hdr) == raw_df.shape[1] - 1:
                hdr = ["feature_id"] + hdr
            raw_df.columns = hdr[: raw_df.shape[1]]
            raw_df = raw_df.set_index(raw_df.columns[0])

            tax_col = next((c for c in raw_df.columns if c.lower() in ("taxonomy", "consensus.lineage", "lineage")), None)
            tax_df = None
            if tax_col is not None:
                lin_ser = raw_df.pop(tax_col)
                ranks = ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"]
                parsed_t = []
                for v in lin_ser.astype(str):
                    toks_raw = [x.strip() for x in re.split(r"[;|]", v)]
                    cleaned = []
                    for idx_t, tok in enumerate(toks_raw):
                        if idx_t == 1 and tok in ("k__", "k__Bacteria", "k__Archaea") and toks_raw[0].startswith("sk__"):
                            continue
                        cleaned.append(re.sub(r"^[a-z]+__", "", tok))
                    cleaned = (cleaned + [""] * 7)[:7]
                    parsed_t.append(cleaned)
                tax_df = pd.DataFrame(parsed_t, index=raw_df.index, columns=ranks)

            if raw_df.shape[1] == 0:
                raise ValueError(f"Tabular feature table {p} has zero sample columns")
            counts_df = raw_df.apply(pd.to_numeric, errors="coerce")
            if counts_df.isna().any().any():
                bad_locs = np.argwhere(counts_df.isna().to_numpy())
                r0, c0 = int(bad_locs[0][0]), int(bad_locs[0][1])
                bad_val = raw_df.iloc[r0, c0]
                raise ValueError(
                    f"Tabular feature table {p} contains non-numeric value {bad_val!r} "
                    f"at feature {raw_df.index[r0]!r}, column {raw_df.columns[c0]!r}"
                )
            arr_chk = counts_df.to_numpy(dtype=float)
            if not np.all(np.isfinite(arr_chk)):
                raise ValueError(f"Tabular feature table {p} contains non-finite (NaN or Inf) count values")
            if np.any(arr_chk < 0.0):
                bad_neg = np.argwhere(arr_chk < 0.0)[0]
                r0, c0 = int(bad_neg[0]), int(bad_neg[1])
                raise ValueError(
                    f"Tabular feature table {p} contains negative count {arr_chk[r0, c0]} "
                    f"at feature {counts_df.index[r0]!r}, sample {counts_df.columns[c0]!r}"
                )
            # Detect R dada2::makeSequenceTable sample-by-sequence orientation (columns are DNA sequences >= 30 nt, rows are sample IDs)
            col_dna = sum(1 for c in counts_df.columns if re.fullmatch(r"[ACGTUacgtu]{30,}", str(c)))
            row_dna = sum(1 for r in counts_df.index if re.fullmatch(r"[ACGTUacgtu]{30,}", str(r)))
            if col_dna >= max(1, len(counts_df.columns) // 2) and row_dna == 0:
                counts_df = counts_df.T

            counts_df.columns = deduplicate_identifiers([str(c) for c in counts_df.columns])
            seqs = {str(idx_s): str(idx_s).upper().replace("U", "T") for idx_s in counts_df.index if re.fullmatch(r"[ACGTUacgtu]{30,}", str(idx_s))}
            bundle = FeatureTableBundle(counts_df=counts_df, taxonomy_df=tax_df, sequences=seqs, source_format="tabular")

    if not bundle.counts_df.empty:
        b_arr = bundle.counts_df.to_numpy(dtype=float)
        if not np.all(np.isfinite(b_arr)) or np.any(b_arr < 0.0):
            raise ValueError(f"Feature table {p} contains negative or non-finite abundance values")

    if rep_seqs_path and Path(rep_seqs_path).is_file():
        rk = sniff_file_kind(rep_seqs_path)
        if rk == "qza":
            bundle.sequences.update(read_qza_artifact(rep_seqs_path).get("sequences", {}))
        else:
            with open_text_any(rep_seqs_path) as fh:
                cid = None
                ch: list[str] = []
                for ln in fh:
                    s = ln.strip()
                    if not s:
                        continue
                    if s.startswith(">"):
                        if cid is not None:
                            bundle.sequences[cid] = "".join(ch)
                        cid = s[1:].split()[0]
                        ch = []
                    else:
                        ch.append(s.upper())
                if cid is not None:
                    bundle.sequences[cid] = "".join(ch)

    if tree_path and Path(tree_path).is_file():
        tk = sniff_file_kind(tree_path)
        if tk == "qza":
            bundle.tree_newick = read_qza_artifact(tree_path).get("tree_newick")
        else:
            bundle.tree_newick = Path(tree_path).read_text(encoding="utf-8", errors="replace").strip()

    if metadata_path and Path(metadata_path).is_file():
        bundle.sample_metadata = read_sample_metadata_tsv(metadata_path)

    return bundle


def read_sample_metadata_tsv(path: str | Path) -> pd.DataFrame:
    """Read sample metadata TSV/CSV (including QIIME2 #q2:types second-line comments)."""
    with open_text_any(path) as fh:
        lines = [ln.rstrip("\r\n") for ln in fh if ln.strip()]
    if not lines:
        return pd.DataFrame()
    sep = "\t" if "\t" in lines[0] else ","
    hdr_raw = lines[0]
    if hdr_raw.startswith("#"):
        hdr_raw = hdr_raw.lstrip("#").strip()
    cols = [c.strip() for c in hdr_raw.split(sep)]
    data_rows: list[list[str]] = []
    for ln in lines[1:]:
        if ln.startswith("#q2:") or ln.startswith("#"):
            continue
        vals = [v.strip() for v in ln.split(sep)]
        if len(vals) < len(cols):
            vals.extend([""] * (len(cols) - len(vals)))
        data_rows.append(vals[: len(cols)])
    df = pd.DataFrame(data_rows, columns=cols)
    if len(df.columns) > 0 and not df.empty:
        id_col = df.columns[0]
        raw_ids = [str(x) for x in df[id_col]]
        clean_ids = deduplicate_identifiers(raw_ids)
        df["sample_id"] = clean_ids
        df = df.set_index("sample_id", drop=False)
    return df


def resolve_sra_accession_list(
    acc_list_path: str | Path,
    work_dir: Path,
) -> tuple[list[SampleReadInput], list[SampleReadInput]]:
    """Parse an INSDC run accession list (SRR/ERR/DRR) and stage paired-end and single-end FASTQs via local cache, xsra, or ENA."""
    p = Path(acc_list_path)
    if not p.is_file():
        raise FileNotFoundError(f"SRA accession list not found: {p}")

    accessions: list[str] = []
    seen_acc: set[str] = set()
    with open_text_any(p) as fh:
        for ln in fh:
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            for m in re.finditer(r"\b([SED]RR[0-9]{5,12})\b", s):
                acc = m.group(1)
                if acc not in seen_acc:
                    seen_acc.add(acc)
                    accessions.append(acc)

    if not accessions:
        raise ValueError(f"No valid SRR/ERR/DRR run accessions found in {p}")

    cache_dirs: list[Path] = []
    for env_key in ("FOCALOOP_SRA_CACHE_DIR", "FOCALOOP_DB_CACHE_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            for part in raw.split(os.pathsep):
                cp = Path(part)
                if cp.is_dir():
                    cache_dirs.append(cp)

    cached_files: list[Path] = []
    for cdir in cache_dirs:
        cached_files.extend(sorted(f for f in cdir.iterdir() if f.is_file()))

    work_dir.mkdir(parents=True, exist_ok=True)
    paired_out: list[SampleReadInput] = []
    single_out: list[SampleReadInput] = []

    for acc in accessions:
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(acc)}(?![A-Za-z0-9])")
        hits = [
            f for f in cached_files
            if pat.search(f.name) and f.name.lower().endswith((".fastq.gz", ".fq.gz", ".fastqsanger.gz", ".fastq", ".fq", ".fastqsanger"))
        ]
        if hits:
            fwd = next((f for f in hits if re.search(r"(_forward|_R1|_1)(_001)?\.", f.name, flags=re.IGNORECASE)), None)
            rev = next((f for f in hits if re.search(r"(_reverse|_R2|_2)(_001)?\.", f.name, flags=re.IGNORECASE)), None)
            if fwd is not None and rev is not None:
                paired_out.append(SampleReadInput(sample_id=acc, r1=fwd, r2=rev))
                continue
            single_cand = next(
                (f for f in hits if not re.search(r"(_forward|_reverse|_R[12]|_[12])(_001)?\.", f.name, flags=re.IGNORECASE)),
                hits[0],
            )
            single_out.append(SampleReadInput(sample_id=acc, r1=single_cand))
            continue

        stage_sub = work_dir / acc
        stage_sub.mkdir(parents=True, exist_ok=True)
        xsra_bin = shutil.which("xsra")
        if xsra_bin:
            rc = subprocess.run([xsra_bin, "dump", acc, "-s", "-g", "-o", str(stage_sub)], capture_output=True)
            if rc.returncode == 0:
                dumped = sorted(stage_sub.glob("*.fq.gz")) + sorted(stage_sub.glob("*.fastq.gz"))
                if len(dumped) >= 2:
                    paired_out.append(SampleReadInput(sample_id=acc, r1=dumped[0], r2=dumped[1]))
                    continue
                if len(dumped) == 1:
                    single_out.append(SampleReadInput(sample_id=acc, r1=dumped[0]))
                    continue

        ena_url = f"https://www.ebi.ac.uk/ena/portal/api/filereport?accession={acc}&result=read_run&fields=fastq_ftp&format=tsv"
        with urllib.request.urlopen(ena_url, timeout=60) as resp:
            txt = resp.read().decode("utf-8", errors="replace").splitlines()
        ftp_field = ""
        for row in txt[1:]:
            cols = row.split("\t")
            if cols and cols[-1].strip():
                ftp_field = cols[-1].strip()
                break
        if not ftp_field:
            raise RuntimeError(f"Unable to resolve FASTQ files for {acc} in cache or ENA")
        urls = [u if u.startswith("http") else f"https://{u}" for u in ftp_field.split(";") if u.strip()]
        dl_files: list[Path] = []
        for idx_u, u in enumerate(urls):
            dst = stage_sub / f"{acc}_{idx_u + 1}.fastq.gz"
            with urllib.request.urlopen(u, timeout=180) as r_in, open(dst, "wb") as f_out:
                shutil.copyfileobj(r_in, f_out)
            dl_files.append(dst)
        if len(dl_files) >= 2:
            paired_out.append(SampleReadInput(sample_id=acc, r1=dl_files[0], r2=dl_files[1]))
        elif len(dl_files) == 1:
            single_out.append(SampleReadInput(sample_id=acc, r1=dl_files[0]))

    return paired_out, single_out
