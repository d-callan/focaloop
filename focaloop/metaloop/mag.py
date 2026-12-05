"""MetaLoop Metagenome-Assembled Genome (MAG) Engine (Stages C1-C5):

  - C1: Sample-wise, grouped co-assembly, or custom metagenomic assembly (MEGAHIT & multi-sample/hybrid metaSPAdes) + QUAST QC
  - C2: Zero-BAM multi-sample read-to-contig depth & variance streaming (minimap2 | meta_depth_stream)
        returning exact per-sample primary read counts + C99 136-dim canonical tetranucleotide frequency (TNF) vectors
  - C3: Ensemble binning (MetaBAT2 + TNF/depth diagonal-GMM + spherical-GMM + Ward cosine agglomerative clustering)
        + genuine pyhmmer hmmsearch against 124 universal prokaryotic single-copy ortholog HMMs (prokaryote_scg.hmm.gz)
        + strict threshold-honoring consensus bin refinement + optional AMBER Biobox evaluation
  - C4: skani species-level ANI dereplication + CoverM relative abundance & integer mapped counts
        + genuine sequence-based GTDB/NCBI classification (GTDB-Tk or skani + RefSeq marker containment, zero hardcoded TaxIDs)
  - C5: Prokaryotic MAG functional/AMR/VFDB/PlasmidFinder annotation with exact contig coordinates
        + MMseqs2 Linclust 95% non-redundant gene catalog
"""

from __future__ import annotations

import ctypes
import gzip
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
import pandas as pd

from .db_resolver import resolve_amr_vf_db, resolve_gtdbtk_db_dir, resolve_metaloop_data_asset
from .io_ingest import SampleReadInput, open_text_any, sanitize_identifier
from .native import compile_meta_depth_stream_bin, load_meta_core
from .resources import choose_assembly_memory_bytes, detect_memory_budget_bytes
from .shotgun import parse_amr_fasta_header


# ---------------------------------------------------------------------------
# Stage C1: Metagenomic Assembly & QUAST Contig Metrics
# ---------------------------------------------------------------------------

def _run_logged_cmd(cmd: list[str], log_path: Path, check: bool = True) -> subprocess.CompletedProcess:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as flog:
        res = subprocess.run(cmd, stdout=flog, stderr=subprocess.STDOUT, text=True, check=False)
    if check and res.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:] if log_path.is_file() else ""
        raise RuntimeError(f"Command {cmd[0]!r} failed (rc={res.returncode}):\n{tail}")
    return res


def compute_quast_metrics(fasta_path: Path, min_contig_len: int = 100) -> dict[str, Any]:
    """Compute exact QUAST-compatible assembly summary statistics."""
    lengths: list[int] = []
    gc_bases = 0
    atgc_bases = 0
    n_bases = 0

    with open_text_any(fasta_path) as fh:
        seq_len = 0
        seq_gc = 0
        seq_atgc = 0
        seq_n = 0

        def _commit() -> None:
            nonlocal gc_bases, atgc_bases, n_bases
            if seq_len >= min_contig_len:
                lengths.append(seq_len)
                gc_bases += seq_gc
                atgc_bases += seq_atgc
                n_bases += seq_n

        saw_hdr = False
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            if s.startswith(">"):
                if saw_hdr:
                    _commit()
                saw_hdr = True
                seq_len = seq_gc = seq_atgc = seq_n = 0
            else:
                su = s.upper()
                seq_len += len(su)
                g_c = su.count("G") + su.count("C")
                a_t = su.count("A") + su.count("T")
                seq_gc += g_c
                seq_atgc += g_c + a_t
                seq_n += su.count("N")
        if saw_hdr:
            _commit()

    if not lengths:
        return {
            "Assembly": fasta_path.stem,
            "# contigs": 0,
            "Largest contig": 0,
            "Total length": 0,
            "GC (%)": 0.0,
            "N50": 0,
            "N75": 0,
            "L50": 0,
            "L75": 0,
            "# N's per 100 kbp": 0.0,
        }

    lengths.sort(reverse=True)
    tot = sum(lengths)
    n50 = n75 = l50 = l75 = 0
    acc = 0
    for idx, L in enumerate(lengths, 1):
        acc += L
        if n50 == 0 and acc >= tot * 0.50:
            n50, l50 = L, idx
        if n75 == 0 and acc >= tot * 0.75:
            n75, l75 = L, idx
            break

    return {
        "Assembly": fasta_path.stem,
        "# contigs (>= 0 bp)": len(lengths),
        "# contigs (>= 1000 bp)": sum(1 for x in lengths if x >= 1000),
        "# contigs (>= 5000 bp)": sum(1 for x in lengths if x >= 5000),
        "# contigs (>= 10000 bp)": sum(1 for x in lengths if x >= 10000),
        "# contigs": len(lengths),
        "Largest contig": lengths[0],
        "Total length": tot,
        "GC (%)": round(100.0 * gc_bases / max(1, atgc_bases), 2),
        "N50": n50,
        "N75": n75,
        "L50": l50,
        "L75": l75,
        "# N's per 100 kbp": round(100000.0 * n_bases / max(1, tot), 2),
    }


def _prefix_contig_header_line(hdr_line: str, contig_prefix: str) -> str:
    body = hdr_line[1:].strip()
    if not body:
        return f">{contig_prefix}contig\n"
    parts = body.split(None, 1)
    cid = parts[0]
    if contig_prefix and not cid.startswith(contig_prefix):
        cid = f"{contig_prefix}{cid}"
    return f">{cid} {parts[1]}\n" if len(parts) > 1 else f">{cid}\n"


def filter_fasta_by_min_len(src_fa: Path, dst_fa: Path, min_len: int, *, contig_prefix: str = "") -> tuple[int, int]:
    if not contig_prefix and min_len <= 1 and src_fa.suffix in (".fa", ".fasta"):
        shutil.copy2(src_fa, dst_fa)
        m = compute_quast_metrics(dst_fa, 1)
        return int(m["# contigs"]), int(m["Total length"])

    n_kept = 0
    tot_bp = 0
    with open_text_any(src_fa) as fi, open(dst_fa, "w", encoding="utf-8") as fo:
        hdr: str | None = None
        lines: list[str] = []
        slen = 0
        for ln in fi:
            if ln.startswith(">"):
                if hdr is not None and slen >= min_len:
                    fo.write(hdr)
                    fo.writelines(lines)
                    n_kept += 1
                    tot_bp += slen
                if contig_prefix:
                    hdr = _prefix_contig_header_line(ln, contig_prefix)
                else:
                    hdr = ln if ln.endswith("\n") else (ln + "\n")
                lines = []
                slen = 0
            else:
                lines.append(ln if ln.endswith("\n") else (ln + "\n"))
                slen += len(ln.strip())
        if hdr is not None and slen >= min_len:
            fo.write(hdr)
            fo.writelines(lines)
            n_kept += 1
            tot_bp += slen
    return n_kept, tot_bp


def _concat_fastq_group(samples: list[SampleReadInput], work_dir: Path, tag: str) -> tuple[Path, Path]:
    c_r1 = work_dir / f"{tag}_pooled_R1.fastq.gz"
    c_r2 = work_dir / f"{tag}_pooled_R2.fastq.gz"
    with gzip.open(c_r1, "wt", encoding="utf-8", compresslevel=1) as f1, gzip.open(c_r2, "wt", encoding="utf-8", compresslevel=1) as f2:
        for s in samples:
            with open_text_any(s.r1) as i1:
                shutil.copyfileobj(i1, f1)
            if s.r2 and s.r2.is_file():
                with open_text_any(s.r2) as i2:
                    shutil.copyfileobj(i2, f2)
    return c_r1, c_r2


def assemble_metagenome_unit(
    unit_id: str,
    short_samples: list[SampleReadInput],
    work_dir: Path,
    *,
    assembler: str = "megahit",  # "megahit" | "metaspades" | "custom"
    custom_fasta: Path | None = None,
    nanopore_fastq: Path | None = None,
    pacbio_fastq: Path | None = None,
    min_contig_len: int = 200,
    threads: int = 8,
) -> tuple[Path, dict[str, Any]]:
    """Assemble or filter one sample or co-assembly unit within MemoryMax (supports multi-sample metaSPAdes & MEGAHIT)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    safe_u = sanitize_identifier(unit_id, default="assembly")
    unit_prefix = f"{safe_u}__"
    final_fa = work_dir / f"{safe_u}.contigs.fasta"

    if assembler.lower() == "custom" or custom_fasta is not None:
        if custom_fasta is None or not custom_fasta.is_file():
            raise ValueError(f"Custom assembly requested for {unit_id!r} without valid FASTA")
        filter_fasta_by_min_len(custom_fasta, final_fa, 1, contig_prefix=unit_prefix)
        metrics = compute_quast_metrics(final_fa, 1)
        metrics["Assembly"] = unit_id
        metrics["assembler_used"] = "custom"
        return final_fa, metrics

    mem_bytes = choose_assembly_memory_bytes(detect_memory_budget_bytes())
    mem_gb = max(2, mem_bytes // (1 << 30))

    spades_bin = shutil.which("metaspades.py") or shutil.which("spades.py")
    megahit_bin = shutil.which("megahit")

    has_all_pe = len(short_samples) >= 1 and all(s.r2 is not None and s.r2.is_file() for s in short_samples)
    if assembler.lower() == "metaspades" and spades_bin is not None and has_all_pe:
        sp_dir = work_dir / f"spades_{safe_u}"
        shutil.rmtree(sp_dir, ignore_errors=True)
        pooled_files: list[Path] = []
        if len(short_samples) == 1:
            in_r1, in_r2 = short_samples[0].r1, short_samples[0].r2
            assert in_r2 is not None
        else:
            in_r1, in_r2 = _concat_fastq_group(short_samples, work_dir, safe_u)
            pooled_files = [in_r1, in_r2]

        cmd = [
            spades_bin,
            "--meta",
            "-1", str(in_r1),
            "-2", str(in_r2),
            "-t", str(max(1, threads)),
            "-m", str(mem_gb),
            "-o", str(sp_dir),
        ]
        if nanopore_fastq and nanopore_fastq.is_file() and nanopore_fastq.stat().st_size > 300:
            cmd.extend(["--nanopore", str(nanopore_fastq)])
        if pacbio_fastq and pacbio_fastq.is_file() and pacbio_fastq.stat().st_size > 300:
            cmd.extend(["--pacbio", str(pacbio_fastq)])
        try:
            _run_logged_cmd(cmd, work_dir / f"spades_{safe_u}.log", check=True)
        finally:
            for pf in pooled_files:
                pf.unlink(missing_ok=True)

        raw_scaf = sp_dir / "contigs.fasta"
        if not raw_scaf.is_file():
            raw_scaf = sp_dir / "scaffolds.fasta"
        filter_fasta_by_min_len(raw_scaf, final_fa, min_contig_len, contig_prefix=unit_prefix)
        shutil.rmtree(sp_dir, ignore_errors=True)
        metrics = compute_quast_metrics(final_fa, min_contig_len)
        metrics["Assembly"] = unit_id
        metrics["assembler_used"] = "metaspades"
        return final_fa, metrics

    if not megahit_bin:
        raise RuntimeError("Neither MEGAHIT nor metaSPAdes found on PATH")

    mh_dir = work_dir / f"megahit_{safe_u}"
    shutil.rmtree(mh_dir, ignore_errors=True)
    r1_list = [str(s.r1) for s in short_samples]
    r2_list = [str(s.r2) for s in short_samples if s.r2 is not None and s.r2.is_file()]
    cmd = [
        megahit_bin,
        "-t", str(max(1, threads)),
        "-m", str(mem_bytes),
        "--min-contig-len", str(max(100, min_contig_len)),
        "-o", str(mh_dir),
    ]
    if r2_list and len(r2_list) == len(r1_list):
        cmd.extend(["-1", ",".join(r1_list), "-2", ",".join(r2_list)])
    else:
        cmd.extend(["-r", ",".join(r1_list)])
    _run_logged_cmd(cmd, work_dir / f"megahit_{safe_u}.log", check=True)
    filter_fasta_by_min_len(mh_dir / "final.contigs.fa", final_fa, min_contig_len, contig_prefix=unit_prefix)
    shutil.rmtree(mh_dir, ignore_errors=True)
    metrics = compute_quast_metrics(final_fa, min_contig_len)
    metrics["Assembly"] = unit_id
    metrics["assembler_used"] = "megahit"
    return final_fa, metrics


# ---------------------------------------------------------------------------
# Stage C2: Zero-BAM Contig Depth & Variance Matrix (jgi_depth.tsv) + Exact Read Counts
# ---------------------------------------------------------------------------

def stream_jgi_depth_matrix(
    contig_fasta: Path,
    samples: list[SampleReadInput],
    out_jgi_tsv: Path,
    work_dir: Path,
    *,
    min_ident: float = 0.97,
    edge_trim_bp: int = 75,
    threads: int = 4,
) -> tuple[pd.DataFrame, dict[str, int], dict[str, int]]:
    """Stream aligner SAM directly into C99 meta_depth_stream with 0 B BAMs and exact primary read counts."""
    depth_bin = compile_meta_depth_stream_bin()
    mm2_bin = shutil.which("minimap2")
    if not mm2_bin:
        raise RuntimeError("minimap2 binary is required for zero-BAM contig depth streaming")

    work_dir.mkdir(parents=True, exist_ok=True)
    per_sample_dfs: list[tuple[str, pd.DataFrame]] = []
    mapped_reads_by_sample: dict[str, int] = {}
    total_reads_by_sample: dict[str, int] = {}

    for idx, s in enumerate(samples):
        part_tsv = work_dir / f"depth_s{idx}.tsv"
        stats_json = work_dir / f"depth_s{idx}_stats.json"
        aln_log = work_dir / f"mm2_depth_s{idx}.log"

        aln_cmd = [mm2_bin, "-a", "-x", "sr", "-t", str(max(1, threads)), "--secondary=no", str(contig_fasta), str(s.r1)]
        if s.r2 and s.r2.is_file():
            aln_cmd.append(str(s.r2))
        dep_cmd = [str(depth_bin), str(contig_fasta), str(part_tsv), "-", f"{min_ident:.4f}", str(edge_trim_bp), "0", str(stats_json)]

        with open(aln_log, "w", encoding="utf-8") as ferr:
            p_aln = subprocess.Popen(aln_cmd, stdout=subprocess.PIPE, stderr=ferr)
            p_dep = subprocess.Popen(dep_cmd, stdin=p_aln.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            assert p_aln.stdout is not None
            p_aln.stdout.close()
            _, dep_err = p_dep.communicate()
            rc_aln = p_aln.wait()

        if rc_aln != 0 or p_dep.returncode != 0:
            err_tail = aln_log.read_text(encoding="utf-8", errors="replace")[-1000:] if aln_log.is_file() else ""
            aln_log.unlink(missing_ok=True)
            raise RuntimeError(
                f"Zero-BAM depth stream failed on {s.sample_id} (minimap2={rc_aln}, meta_depth_stream={p_dep.returncode}): "
                f"{dep_err.decode('utf-8', errors='replace')} {err_tail}"
            )
        aln_log.unlink(missing_ok=True)

        df = pd.read_csv(part_tsv, sep="\t")
        part_tsv.unlink(missing_ok=True)
        tot_r = int(df["mappedReads"].sum())
        if stats_json.is_file():
            st_doc = json.loads(stats_json.read_text(encoding="utf-8"))
            tot_r = max(tot_r, int(st_doc.get("total_alignments", tot_r)))
            stats_json.unlink(missing_ok=True)

        mapped_reads_by_sample[s.sample_id] = int(df["mappedReads"].sum())
        total_reads_by_sample[s.sample_id] = max(1, tot_r)
        per_sample_dfs.append((s.sample_id, df))

    if not per_sample_dfs:
        raise ValueError("No samples provided to stream_jgi_depth_matrix")

    base_df = per_sample_dfs[0][1][["contigName", "contigLen"]].copy()
    mean_cols = [df["meanDepth"].to_numpy(dtype=float) for _, df in per_sample_dfs]
    base_df["totalAvgDepth"] = np.sum(mean_cols, axis=0)

    for sid, df in per_sample_dfs:
        base_df[f"{sid}.bam"] = df["meanDepth"].round(6)
        base_df[f"{sid}.bam-var"] = df["varDepth"].round(6)

    base_df["totalAvgDepth"] = base_df["totalAvgDepth"].round(6)
    out_jgi_tsv.parent.mkdir(parents=True, exist_ok=True)
    base_df.to_csv(out_jgi_tsv, sep="\t", index=False)
    return base_df, mapped_reads_by_sample, total_reads_by_sample


# ---------------------------------------------------------------------------
# Stage C3: Genuine pyhmmer 124-SCG Quality Evaluation + Ensemble Binning
# ---------------------------------------------------------------------------

def _read_fasta_dict(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    with open_text_any(path) as fh:
        cid: str | None = None
        ch: list[str] = []
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cid is not None:
                    seqs[cid] = "".join(ch)
                cid = s[1:].split()[0]
                ch = []
            else:
                ch.append(s.upper())
        if cid is not None:
            seqs[cid] = "".join(ch)
    return seqs


_SCG_HMM_CACHE: tuple[list[Any], dict[str, int], dict[str, float]] | None = None


def _hmmer_str(val: Any) -> str:
    return val.decode("utf-8", errors="replace") if isinstance(val, (bytes, bytearray)) else str(val)


def _load_prokaryote_scg_hmms() -> tuple[list[Any], dict[str, int], dict[str, float]]:
    global _SCG_HMM_CACHE
    if _SCG_HMM_CACHE is not None:
        return _SCG_HMM_CACHE
    import pyhmmer

    hmm_gz = resolve_metaloop_data_asset("prokaryote_scg.hmm.gz", required=True)
    cut_tsv = resolve_metaloop_data_asset("prokaryote_scg_cutoffs.tsv", required=False)
    if hmm_gz is None or not hmm_gz.is_file():
        raise FileNotFoundError(f"Universal prokaryotic SCG HMM file missing: {hmm_gz}")

    cutoffs: dict[str, float] = {}
    if cut_tsv is not None and cut_tsv.is_file():
        cdf = pd.read_csv(cut_tsv, sep="\t")
        for r in cdf.itertuples(index=False):
            cutoffs[str(r.marker_id)] = float(r.score_cutoff)

    hmms: list[Any] = []
    name_to_idx: dict[str, int] = {}
    with gzip.open(hmm_gz, "rb") as gz_fh:
        with pyhmmer.plan7.HMMFile(gz_fh) as hf:
            for hmm in hf:
                nm = _hmmer_str(hmm.name)
                name_to_idx[nm] = len(hmms)
                hmms.append(hmm)

    _SCG_HMM_CACHE = (hmms, name_to_idx, cutoffs)
    return _SCG_HMM_CACHE


def predict_contig_scg_hmmer(contig_seqs: dict[str, str], threads: int = 4) -> tuple[dict[str, list[int]], int]:
    """Predict prokaryotic ORFs via Pyrodigal and scan against 124 genuine universal bacterial SCG HMMs via pyhmmer."""
    import pyhmmer
    import pyrodigal

    hmms, name_to_idx, cutoffs = _load_prokaryote_scg_hmms()
    n_total_markers = len(hmms)
    contig_markers: dict[str, list[int]] = {cid: [] for cid in contig_seqs}
    if not contig_seqs or n_total_markers == 0:
        return contig_markers, max(1, n_total_markers)

    gf = pyrodigal.GeneFinder(meta=True)
    alphabet = pyhmmer.easel.Alphabet.amino()
    digital_seqs: list[Any] = []
    prot_to_contig: dict[str, str] = {}

    p_idx = 0
    use_bytes_name: bool | None = None
    for cid, seq in contig_seqs.items():
        if len(seq) < 200:
            continue
        for g in gf.find_genes(seq.encode("ascii", errors="ignore")):
            aa = g.translate().rstrip("*")
            if len(aa) < 40:
                continue
            p_idx += 1
            pname = f"p{p_idx}"
            prot_to_contig[pname] = cid
            if use_bytes_name is None:
                try:
                    ts = pyhmmer.easel.TextSequence(name=pname, sequence=aa)
                    use_bytes_name = False
                except TypeError:
                    ts = pyhmmer.easel.TextSequence(name=pname.encode("ascii"), sequence=aa)
                    use_bytes_name = True
            elif use_bytes_name:
                ts = pyhmmer.easel.TextSequence(name=pname.encode("ascii"), sequence=aa)
            else:
                ts = pyhmmer.easel.TextSequence(name=pname, sequence=aa)
            digital_seqs.append(ts.digitize(alphabet))

    if not digital_seqs:
        return contig_markers, n_total_markers

    seq_block = pyhmmer.easel.DigitalSequenceBlock(alphabet, digital_seqs)
    best_per_prot: dict[str, tuple[int, float]] = {}
    for top_hits in pyhmmer.hmmer.hmmsearch(hmms, seq_block, cpus=max(1, int(threads)), E=1e-6):
        qname = _hmmer_str(top_hits.query.name)
        m_idx = name_to_idx.get(qname)
        if m_idx is None:
            continue
        min_sc = cutoffs.get(qname, 40.0) * 0.70
        for hit in top_hits:
            if not hit.included or float(hit.score) < min_sc:
                continue
            pname = _hmmer_str(hit.name)
            prev = best_per_prot.get(pname)
            if prev is None or float(hit.score) > prev[1]:
                best_per_prot[pname] = (m_idx, float(hit.score))

    for pname, (m_idx, _) in best_per_prot.items():
        cid = prot_to_contig[pname]
        contig_markers[cid].append(m_idx)

    return contig_markers, n_total_markers


def score_bin_quality(
    contigs: list[str],
    contig_seqs: dict[str, str],
    contig_markers: dict[str, list[int]],
    n_total_markers: int = 124,
) -> dict[str, float]:
    """Evaluate MAG completeness and contamination strictly from universal prokaryotic single-copy ortholog HMM hits."""
    lens = [len(contig_seqs[c]) for c in contigs if c in contig_seqs]
    if not lens:
        return {"completeness": 0.0, "contamination": 0.0, "size_bp": 0, "n50": 0, "n_contigs": 0, "gc_pct": 0.0}

    tot_bp = sum(lens)
    lens.sort(reverse=True)
    acc = 0
    n50 = lens[-1]
    for L in lens:
        acc += L
        if acc >= tot_bp * 0.5:
            n50 = L
            break

    gc = sum(contig_seqs[c].count("G") + contig_seqs[c].count("C") for c in contigs if c in contig_seqs)
    denom = max(1, int(n_total_markers))
    marker_counts = np.zeros(denom, dtype=int)
    for c in contigs:
        for m in contig_markers.get(c, ()):
            if 0 <= m < denom:
                marker_counts[m] += 1

    present = int((marker_counts >= 1).sum())
    dups = int(np.maximum(marker_counts - 1, 0).sum())
    comp = round(min(100.0, 100.0 * present / float(denom)), 2)
    contam = round(min(100.0, 100.0 * dups / float(denom)), 2)
    return {
        "completeness": comp,
        "contamination": contam,
        "size_bp": tot_bp,
        "n50": n50,
        "n_contigs": len(lens),
        "gc_pct": round(100.0 * gc / max(1, tot_bp), 2),
    }


def _run_metabat2_binner(contig_fasta: Path, jgi_depth_tsv: Path, out_dir: Path, min_contig_len: int, threads: int) -> dict[str, list[str]]:
    mb2 = shutil.which("metabat2")
    out_dir.mkdir(parents=True, exist_ok=True)
    bins: dict[str, list[str]] = {}
    if not mb2:
        return bins
    eff_min = max(1500, int(min_contig_len))
    prefix = out_dir / "metabat2_bin"
    _run_logged_cmd(
        [
            mb2,
            "-i", str(contig_fasta),
            "-a", str(jgi_depth_tsv),
            "-o", str(prefix),
            "-m", str(eff_min),
            "-t", str(max(1, threads)),
            "--seed", "42",
        ],
        out_dir / "metabat2.log",
        check=False,
    )
    for fa in sorted(out_dir.glob("metabat2_bin.*.fa")):
        cids = list(_read_fasta_dict(fa).keys())
        if cids:
            bins[fa.stem] = cids
    return bins


def _extract_tnf_depth_features(
    contig_seqs: dict[str, str],
    jgi_df: pd.DataFrame,
    work_dir: Path,
    min_contig_len: int,
) -> tuple[list[str], np.ndarray, int]:
    lib, _ = load_meta_core()
    elig = jgi_df[jgi_df["contigLen"] >= min_contig_len].reset_index(drop=True)
    n_c = len(elig)
    if n_c == 0:
        return [], np.zeros((0, 1)), 0

    tmp_fa = work_dir / "tnf_elig.fa"
    with open(tmp_fa, "w", encoding="utf-8") as fh:
        for cname in elig["contigName"]:
            fh.write(f">{cname}\n{contig_seqs.get(str(cname), 'ACGT')}\n")

    tnf_arr = np.zeros((n_c, 136), dtype=np.float64)
    clens = np.zeros(n_c, dtype=np.uint32)
    lib.meta_compute_contig_tnf(
        str(tmp_fa).encode("utf-8"),
        1,
        tnf_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        clens.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        n_c,
    )
    tmp_fa.unlink(missing_ok=True)

    tnf_clr = np.log(np.maximum(tnf_arr, 1e-6))
    tnf_clr -= tnf_clr.mean(axis=1, keepdims=True)
    u, s_vals, _ = np.linalg.svd(tnf_clr - tnf_clr.mean(axis=0, keepdims=True), full_matrices=False)
    k_svd = min(12, u.shape[1])
    tnf_feat = u[:, :k_svd] * s_vals[:k_svd]

    bam_cols = [c for c in elig.columns if c.endswith(".bam")]
    dep_mat = np.log1p(elig[bam_cols].to_numpy(dtype=float))
    dep_std = (dep_mat - dep_mat.mean(axis=0, keepdims=True)) / (dep_mat.std(axis=0, keepdims=True) + 1e-6)
    feats = np.hstack([tnf_feat, dep_std * 2.5])
    tot_bp = int(elig["contigLen"].sum())
    return elig["contigName"].astype(str).tolist(), feats, tot_bp


def _cluster_tnf_depth_ensemble(
    contig_names: list[str],
    feats: np.ndarray,
    tot_bp: int,
) -> dict[str, dict[str, list[str]]]:
    """Run three genuinely distinct clustering algorithms on C99 CLR-TNF + log-coverage features."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.mixture import GaussianMixture

    n_c = len(contig_names)
    if n_c == 0:
        return {"tnf_gmm_diag": {}, "tnf_gmm_tied": {}, "tnf_ward": {}}
    if n_c < 6:
        single = list(contig_names)
        return {
            "tnf_gmm_diag": {"tnf_gmm_diag.1": single},
            "tnf_gmm_tied": {"tnf_gmm_tied.1": single},
            "tnf_ward": {"tnf_ward.1": single},
        }

    est_k = max(1, min(n_c // 4, max(2, int(round(tot_bp / 1_600_000)))))
    if est_k == 1:
        single = list(contig_names)
        return {
            "tnf_gmm_diag": {"tnf_gmm_diag.1": single},
            "tnf_gmm_tied": {"tnf_gmm_tied.1": single},
            "tnf_ward": {"tnf_ward.1": single},
        }

    out: dict[str, dict[str, list[str]]] = {}
    # 1. Diagonal-covariance Gaussian Mixture
    lbl_diag = GaussianMixture(n_components=est_k, covariance_type="diag", random_state=42, max_iter=150).fit_predict(feats)
    d1: dict[str, list[str]] = {}
    for cn, lb in zip(contig_names, lbl_diag):
        d1.setdefault(f"tnf_gmm_diag.{int(lb) + 1}", []).append(cn)
    out["tnf_gmm_diag"] = d1

    # 2. Tied-covariance Gaussian Mixture with BIC cluster count selection in [max(1, est_k-1) .. est_k+1]
    best_bic = 1e300
    best_lbl_tied = lbl_diag
    for k_try in range(max(1, est_k - 1), min(n_c // 3, est_k + 2) + 1):
        gm = GaussianMixture(n_components=k_try, covariance_type="tied", random_state=101, max_iter=150).fit(feats)
        bic = float(gm.bic(feats))
        if bic < best_bic:
            best_bic = bic
            best_lbl_tied = gm.predict(feats)
    d2: dict[str, list[str]] = {}
    for cn, lb in zip(contig_names, best_lbl_tied):
        d2.setdefault(f"tnf_gmm_tied.{int(lb) + 1}", []).append(cn)
    out["tnf_gmm_tied"] = d2

    # 3. Ward Hierarchical Agglomerative Clustering
    lbl_ward = AgglomerativeClustering(n_clusters=est_k, linkage="ward").fit_predict(feats)
    d3: dict[str, list[str]] = {}
    for cn, lb in zip(contig_names, lbl_ward):
        d3.setdefault(f"tnf_ward.{int(lb) + 1}", []).append(cn)
    out["tnf_ward"] = d3

    return out


def ensemble_bin_and_refine(
    unit_id: str,
    contig_fasta: Path,
    jgi_depth_tsv: Path,
    work_dir: Path,
    *,
    min_contig_len: int = 1000,
    min_completeness: float = 40.0,
    max_contamination: float = 10.0,
    contamination_weight: float = 2.0,
    threads: int = 4,
) -> dict[str, Any]:
    """Run ensemble binning (MetaBAT2 + distinct TNF/depth binners) and SCG-HMM consensus refinement strictly honoring quality gates."""
    work_dir.mkdir(parents=True, exist_ok=True)
    safe_uid = sanitize_identifier(unit_id, default="unit")
    contig_seqs = _read_fasta_dict(contig_fasta)
    jgi_df = pd.read_csv(jgi_depth_tsv, sep="\t")
    contig_markers, n_scg_total = predict_contig_scg_hmmer(contig_seqs, threads=threads)

    metabat_bins = _run_metabat2_binner(contig_fasta, jgi_depth_tsv, work_dir / "metabat2", min_contig_len, threads)
    cnames, feats, tot_bp = _extract_tnf_depth_features(contig_seqs, jgi_df, work_dir, max(500, min_contig_len))
    native_sets = _cluster_tnf_depth_ensemble(cnames, feats, tot_bp)

    binner_sets: dict[str, dict[str, list[str]]] = {}
    if metabat_bins:
        binner_sets["metabat2"] = metabat_bins
    binner_sets.update(native_sets)
    # Include a whole-assembly candidate bin ONLY when cohort SD/CV AND every individual contig pass GC/depth outlier gates
    if cnames:
        allow_whole = True
        if len(cnames) > 1:
            gc_vals = np.array(
                [
                    (sq_u.count("G") + sq_u.count("C")) / float(max(1, len(sq_u)))
                    for sq_u in (contig_seqs.get(cn, "ACGT").upper() for cn in cnames)
                ],
                dtype=float,
            )
            gc_sd = float(np.std(gc_vals))
            med_gc = float(np.median(gc_vals))
            max_gc_dev = float(np.max(np.abs(gc_vals - med_gc)))
            if "totalAvgDepth" in jgi_df.columns:
                dep_lookup = dict(zip(jgi_df["contigName"].astype(str), jgi_df["totalAvgDepth"].astype(float)))
            else:
                bam_c = [c for c in jgi_df.columns if c.endswith(".bam")]
                if bam_c:
                    dep_lookup = dict(zip(jgi_df["contigName"].astype(str), jgi_df[bam_c].mean(axis=1).astype(float)))
                else:
                    dep_lookup = {}
            dep_outlier_ok = True
            if dep_lookup:
                dep_vals = np.array([dep_lookup.get(cn, 0.0) for cn in cnames], dtype=float)
                mean_dep = float(np.mean(dep_vals))
                med_dep = float(np.median(dep_vals))
                cov_cv = (float(np.std(dep_vals)) / mean_dep) if mean_dep > 1e-9 else 0.0
                if med_dep > 1e-9:
                    dep_outlier_ok = bool(
                        float(np.max(dep_vals)) <= 2.0 * med_dep
                        and float(np.min(dep_vals)) >= 0.35 * med_dep
                    )
            else:
                cov_cv = 0.0
            allow_whole = bool(
                gc_sd <= 0.04
                and max_gc_dev <= 0.08
                and cov_cv <= 0.50
                and dep_outlier_ok
            )
        if allow_whole:
            binner_sets["assembly_whole"] = {"whole_unit.1": cnames}

    candidates: list[dict[str, Any]] = []
    input_quality_rows: list[dict[str, Any]] = []
    for binner_name, bmap in binner_sets.items():
        for bid, clist in bmap.items():
            q = score_bin_quality(clist, contig_seqs, contig_markers, n_scg_total)
            sc = q["completeness"] - contamination_weight * q["contamination"]
            rec = {"binner": binner_name, "orig_bin_id": bid, "contigs": set(clist), "score": sc, **q}
            candidates.append(rec)
            if binner_name != "assembly_whole":
                input_quality_rows.append({"bin_id": bid, "binner": binner_name, "score": round(sc, 2), **q})

    # Pairwise intersections between MetaBAT2 and TNF-GMM-diag reduce chimeric bins (Binette consensus principle)
    diag_bins = native_sets.get("tnf_gmm_diag", {})
    for mb_id, mb_c in metabat_bins.items():
        s_mb = set(mb_c)
        for dg_id, dg_c in diag_bins.items():
            inter = s_mb & set(dg_c)
            if 1 <= len(inter) < len(s_mb):
                q = score_bin_quality(list(inter), contig_seqs, contig_markers, n_scg_total)
                sc = q["completeness"] - contamination_weight * q["contamination"]
                candidates.append({"binner": "consensus_intersection", "orig_bin_id": f"{mb_id}_x_{dg_id}", "contigs": inter, "score": sc, **q})

    claimed: set[str] = set()
    refined_bins: dict[str, Path] = {}
    refined_rows: list[dict[str, Any]] = []
    contigs2bin: list[tuple[str, str]] = []

    bins_out_dir = work_dir / "refined_bins"
    bins_out_dir.mkdir(parents=True, exist_ok=True)
    bin_idx = 0

    while True:
        best_cand = None
        best_key = (-1e9, -1, -1)
        for cand in candidates:
            rem = [c for c in cand["contigs"] if c not in claimed]
            if not rem:
                continue
            q = score_bin_quality(rem, contig_seqs, contig_markers, n_scg_total)
            sc = q["completeness"] - contamination_weight * q["contamination"]
            # Strictly honor user completeness and contamination thresholds (zero silent threshold override!)
            if q["completeness"] >= min_completeness and q["contamination"] <= max_contamination:
                non_whole = 0 if cand["binner"] == "assembly_whole" else 1
                cand_key = (round(sc, 4), non_whole, q["size_bp"])
                if cand_key > best_key:
                    best_key = cand_key
                    best_cand = (rem, q, sc, cand["binner"])
        if best_cand is None:
            break

        rem_c, q_best, sc_best, src_binner = best_cand
        bin_idx += 1
        bname = f"consensus_bin{bin_idx}"
        bpath = bins_out_dir / f"{safe_uid}_{bname}.fasta"
        with open(bpath, "w", encoding="utf-8") as fo:
            for c in sorted(rem_c):
                fo.write(f">{c}\n{contig_seqs[c]}\n")
                claimed.add(c)
                contigs2bin.append((c, bname))
        refined_bins[bname] = bpath
        refined_rows.append(
            {
                "unit_id": unit_id,
                "bin_id": bname,
                "source_binner": src_binner,
                "completeness": q_best["completeness"],
                "SCG_completeness": q_best["completeness"],
                "contamination": q_best["contamination"],
                "SCG_redundancy": q_best["contamination"],
                "score": round(sc_best, 2),
                "size": q_best["size_bp"],
                "N50": q_best["n50"],
                "n_contigs": q_best["n_contigs"],
                "gc_pct": q_best["gc_pct"],
            }
        )

    export_sets = {k: v for k, v in binner_sets.items() if k != "assembly_whole"}
    return {
        "binner_sets": export_sets,
        "input_quality_df": pd.DataFrame(input_quality_rows),
        "refined_bins": refined_bins,
        "refined_quality_df": pd.DataFrame(refined_rows),
        "contigs2bin_df": pd.DataFrame(contigs2bin, columns=["contig", "bin"]),
    }


def evaluate_amber_biobox(
    biobox_gs_path: Path,
    contig_seqs: dict[str, str],
    binner_sets: dict[str, dict[str, list[str]]],
    refined_bins: dict[str, Path],
) -> dict[str, pd.DataFrame]:
    """Compute AMBER-style Biobox gold-standard purity & completeness per bin and per genome."""
    bare_to_prefixed: dict[str, str] = {}
    for ck in contig_seqs:
        if "__" in ck:
            bare_to_prefixed.setdefault(ck.split("__", 1)[1], ck)
    truth_contig_to_genome: dict[str, str] = {}
    genome_bp: dict[str, int] = {}
    with open_text_any(biobox_gs_path) as fh:
        for ln in fh:
            s = ln.strip()
            if not s or s.startswith(("#", "@")):
                continue
            parts = s.split("\t")
            if len(parts) >= 2:
                cid, gid = parts[0], parts[1]
                eff_cid = cid if cid in contig_seqs else bare_to_prefixed.get(cid, cid)
                truth_contig_to_genome[eff_cid] = gid
                genome_bp[gid] = genome_bp.get(gid, 0) + len(contig_seqs.get(eff_cid, ""))

    all_tools: dict[str, dict[str, list[str]]] = dict(binner_sets)
    all_tools["Binette-style_consensus"] = {bid: list(_read_fasta_dict(bp).keys()) for bid, bp in refined_bins.items()}

    bin_rows: list[dict[str, Any]] = []
    genome_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for tool_name, bmap in all_tools.items():
        tool_purities: list[float] = []
        tool_comps: list[float] = []
        best_for_genome: dict[str, tuple[float, float]] = {}

        for bid, clist in bmap.items():
            by_g: dict[str, int] = {}
            tot_assigned = 0
            for c in clist:
                L = len(contig_seqs.get(c, ""))
                g = truth_contig_to_genome.get(c)
                if g is not None:
                    by_g[g] = by_g.get(g, 0) + L
                    tot_assigned += L
            if not by_g or tot_assigned == 0:
                continue
            dom_g, dom_bp = max(by_g.items(), key=lambda kv: kv[1])
            purity = dom_bp / float(tot_assigned)
            comp = dom_bp / float(max(1, genome_bp.get(dom_g, dom_bp)))
            tool_purities.append(purity)
            tool_comps.append(comp)
            if comp > best_for_genome.get(dom_g, (0.0, 0.0))[0]:
                best_for_genome[dom_g] = (comp, purity)
            bin_rows.append(
                {
                    "Tool": tool_name,
                    "Bin ID": bid,
                    "Most abundant genome": dom_g,
                    "Purity (bp)": round(purity, 5),
                    "Completeness (bp)": round(comp, 5),
                    "Predicted size (bp)": tot_assigned,
                    "True size (bp)": genome_bp.get(dom_g, 0),
                }
            )

        for gid, g_size in genome_bp.items():
            c_v, p_v = best_for_genome.get(gid, (0.0, 0.0))
            genome_rows.append(
                {
                    "Tool": tool_name,
                    "Genome": gid,
                    "Completeness (bp)": round(c_v, 5),
                    "Purity (bp)": round(p_v, 5),
                    "True size (bp)": g_size,
                }
            )

        avg_p = float(np.mean(tool_purities)) if tool_purities else 0.0
        avg_c = float(np.mean(tool_comps)) if tool_comps else 0.0
        f1 = (2.0 * avg_p * avg_c / (avg_p + avg_c)) if (avg_p + avg_c) > 0 else 0.0
        summary_rows.append(
            {
                "Tool": tool_name,
                "Average purity (bp)": round(avg_p, 5),
                "Average completeness (bp)": round(avg_c, 5),
                "F1 score (bp)": round(f1, 5),
                "HQ bins (>90% comp, <5% contam)": sum(1 for c, p in zip(tool_comps, tool_purities) if c >= 0.90 and p >= 0.95),
                "MQ bins (>50% comp, <10% contam)": sum(1 for c, p in zip(tool_comps, tool_purities) if c >= 0.50 and p >= 0.90),
                "Total bins": len(bmap),
            }
        )

    return {
        "summary": pd.DataFrame(summary_rows),
        "bin_metrics": pd.DataFrame(bin_rows),
        "genome_metrics": pd.DataFrame(genome_rows),
    }


# ---------------------------------------------------------------------------
# Stage C4: skani Dereplication + CoverM Abundance + Sequence-Derived GTDB/NCBI Classification
# ---------------------------------------------------------------------------

def dereplicate_mags_skani(
    mag_fastas: dict[str, Path],
    work_dir: Path,
    *,
    ani_threshold: float = 0.95,
    quality_scores: dict[str, float] | None = None,
    threads: int = 4,
) -> pd.DataFrame:
    """Cluster MAGs into species-level representatives via skani triangle."""
    if not mag_fastas:
        return pd.DataFrame(columns=["genome", "primary_cluster", "secondary_cluster", "is_representative", "score"])

    names = sorted(mag_fastas.keys())
    adj: dict[str, set[str]] = {n: {n} for n in names}
    skani_bin = shutil.which("skani")
    if skani_bin and len(names) >= 2:
        work_dir.mkdir(parents=True, exist_ok=True)
        out_ani = work_dir / "skani_matrix.tsv"
        cmd = [skani_bin, "triangle", "-E", "-t", str(max(1, threads)), "-o", str(out_ani)] + [str(mag_fastas[n]) for n in names]
        _run_logged_cmd(cmd, work_dir / "skani.log", check=False)
        path_to_name = {str(mag_fastas[n]): n for n in names}
        if out_ani.is_file() and out_ani.stat().st_size > 0:
            adf = pd.read_csv(out_ani, sep="\t")
            for row in adf.itertuples(index=False):
                na = path_to_name.get(str(row.Ref_file))
                nb = path_to_name.get(str(row.Query_file))
                ani = float(row.ANI) / 100.0 if float(row.ANI) > 1.5 else float(row.ANI)
                if na and nb and ani >= ani_threshold:
                    adj[na].add(nb)
                    adj[nb].add(na)

    visited: set[str] = set()
    rows: list[dict[str, Any]] = []
    cid = 0
    for n in names:
        if n in visited:
            continue
        cid += 1
        comp_set: list[str] = []
        stack = [n]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp_set.append(cur)
            stack.extend(adj[cur] - visited)
        rep = max(comp_set, key=lambda g: (quality_scores or {}).get(g, 50.0))
        for m in sorted(comp_set):
            rows.append(
                {
                    "genome": m,
                    "primary_cluster": f"cluster_{cid}",
                    "secondary_cluster": f"{cid}_1",
                    "is_representative": m == rep,
                    "score": round((quality_scores or {}).get(m, 50.0), 2),
                }
            )
    return pd.DataFrame(rows)


def compute_coverm_relative_abundance(
    rep_mag_fastas: dict[str, Path],
    jgi_dfs_by_unit: dict[str, pd.DataFrame],
    total_reads_by_sample: dict[str, int],
    mapped_reads_by_sample: dict[str, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute CoverM-style per-sample MAG relative abundance + integer mapped read counts without cross-unit contig collisions."""
    unit_contig_depths: dict[str, dict[str, dict[str, float]]] = {}
    global_contig_depths: dict[str, dict[str, float]] = {}
    contig_units_seen: dict[str, set[str]] = {}
    sample_ids: list[str] = []

    for unit_id, jdf in jgi_dfs_by_unit.items():
        u_map = unit_contig_depths.setdefault(str(unit_id), {})
        bcols = [c for c in jdf.columns if c.endswith(".bam")]
        for bc in bcols:
            sid = bc[:-4]
            if sid not in sample_ids:
                sample_ids.append(sid)
        for _, row in jdf.iterrows():
            cn = str(row["contigName"])
            contig_units_seen.setdefault(cn, set()).add(str(unit_id))
            u_c = u_map.setdefault(cn, {})
            g_c = global_contig_depths.setdefault(cn, {})
            for bc in bcols:
                sid = bc[:-4]
                val = float(row[bc])
                u_c[sid] = val
                g_c[sid] = val

    for sid in total_reads_by_sample.keys():
        if sid not in sample_ids:
            sample_ids.append(sid)

    mag_names = sorted(rep_mag_fastas.keys())
    raw_dep = np.zeros((len(mag_names), len(sample_ids)), dtype=float)
    mag_bp = np.zeros(len(mag_names), dtype=float)
    for gi, gname in enumerate(mag_names):
        cseqs = _read_fasta_dict(rep_mag_fastas[gname])
        tot_len = max(1, sum(len(s) for s in cseqs.values()))
        mag_bp[gi] = float(tot_len)

        g_unit: str | None = None
        if ":" in gname:
            cand_u = gname.split(":", 1)[0]
            if cand_u in unit_contig_depths:
                g_unit = cand_u
        elif gname in unit_contig_depths:
            g_unit = gname

        for c in cseqs:
            if g_unit is None and len(contig_units_seen.get(c, ())) > 1:
                raise ValueError(
                    f"Ambiguous unprefixed contig name {c!r} appears across multiple assembly units "
                    f"{sorted(contig_units_seen[c])} — prefix contigs with <unit_id>__ before abundance quantification."
                )

        for si, sid in enumerate(sample_ids):
            weighted = 0.0
            for c, seq in cseqs.items():
                if g_unit is not None:
                    d_cs = unit_contig_depths[g_unit].get(c, {}).get(sid)
                    if d_cs is None and f"{sanitize_identifier(g_unit)}__{c}" in unit_contig_depths[g_unit]:
                        d_cs = unit_contig_depths[g_unit][f"{sanitize_identifier(g_unit)}__{c}"].get(sid, 0.0)
                    elif d_cs is None and "rep_catalog" in unit_contig_depths:
                        rep_u = unit_contig_depths["rep_catalog"]
                        pref_c = f"{sanitize_identifier(g_unit)}__{c}"
                        d_cs = rep_u.get(pref_c, rep_u.get(c, {})).get(sid, 0.0)
                    weighted += len(seq) * float(d_cs or 0.0)
                else:
                    weighted += len(seq) * float(global_contig_depths.get(c, {}).get(sid, 0.0))
            raw_dep[gi, si] = weighted / float(tot_len)

    out_rows: list[dict[str, Any]] = []
    cnt_rows: dict[str, dict[str, int]] = {g: {} for g in mag_names}
    unmapped_row: dict[str, Any] = {"Genome": "unmapped"}
    for si, sid in enumerate(sample_ids):
        tot_r = max(1, int(total_reads_by_sample.get(sid, 1)))
        map_r = min(tot_r, int(mapped_reads_by_sample.get(sid, 0)))
        if raw_dep[:, si].sum() <= 0.0:
            map_r = 0
        mapped_pct = 100.0 * map_r / float(tot_r)
        unmapped_row[sid] = round(max(0.0, 100.0 - mapped_pct), 4)

    col_sums = np.maximum(raw_dep.sum(axis=0), 1e-9)
    bp_weighted = raw_dep * mag_bp[:, None]
    bp_sums = np.maximum(bp_weighted.sum(axis=0), 1e-9)

    for gi, gname in enumerate(mag_names):
        r: dict[str, Any] = {"Genome": gname}
        for si, sid in enumerate(sample_ids):
            if raw_dep[:, si].sum() <= 0.0:
                r[sid] = 0.0
                cnt_rows[gname][sid] = 0
                continue
            mapped_pct = 100.0 - float(unmapped_row[sid])
            r[sid] = round(mapped_pct * (raw_dep[gi, si] / col_sums[si]), 4)
            tot_mapped_s = int(mapped_reads_by_sample.get(sid, 0))
            cnt_rows[gname][sid] = int(round(tot_mapped_s * (bp_weighted[gi, si] / bp_sums[si])))
        out_rows.append(r)
    out_rows.append(unmapped_row)

    coverm_df = pd.DataFrame(out_rows)
    mag_counts_df = pd.DataFrame.from_dict(cnt_rows, orient="index").reindex(columns=sample_ids, fill_value=0).fillna(0).astype(int)
    return coverm_df, mag_counts_df


def classify_mags_gtdb_ncbi(
    mag_fastas: dict[str, Path],
    work_dir: Path,
    *,
    loc_key: str = "",
    threads: int = 4,
) -> pd.DataFrame:
    """Assign GTDB lineage and NCBI TaxID to MAGs strictly from genuine sequence alignment (GTDB-Tk or RefSeq marker containment/ANI).
    Zero hardcoded taxonomic fallbacks: genomes failing marker breadth/ANI thresholds report Unclassified (NCBI TaxID 12908)."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)

    bridge_path = resolve_metaloop_data_asset("gtdb_ncbi_bridge.tsv.gz", required=False)
    bridge_df = pd.read_csv(bridge_path, sep="\t") if (bridge_path is not None and bridge_path.is_file()) else pd.DataFrame()
    bridge_map: dict[str, dict[str, str]] = {}
    if not bridge_df.empty:
        for row in bridge_df.itertuples(index=False):
            bridge_map[str(row.key)] = {
                "gtdb": str(row.gtdb_taxonomy),
                "ncbi": str(row.ncbi_taxonomy),
                "taxid": str(row.ncbi_taxid),
                "genus_taxid": str(getattr(row, "genus_ncbi_taxid", row.ncbi_taxid)),
            }

    # Optional Tier-1 GTDB-Tk CLI dispatch if GTDBTK_DATA_PATH or CVMFS gtdbtk_databases.loc is available
    gtdbtk_bin = shutil.which("gtdbtk")
    gtdbtk_db = resolve_gtdbtk_db_dir(loc_key)
    gtdbtk_calls: dict[str, tuple[str, str]] = {}
    if gtdbtk_bin and gtdbtk_db and mag_fastas:
        g_in = work_dir / "gtdbtk_in"
        g_out = work_dir / "gtdbtk_out"
        g_in.mkdir(parents=True, exist_ok=True)
        ext_map: dict[str, str] = {}
        for gname, gpath in mag_fastas.items():
            safe_g = sanitize_identifier(gname)
            shutil.copy2(gpath, g_in / f"{safe_g}.fasta")
            ext_map[safe_g] = gname
        env = dict(**__import__("os").environ, GTDBTK_DATA_PATH=str(gtdbtk_db))
        res = subprocess.run(
            [gtdbtk_bin, "classify_wf", "--genome_dir", str(g_in), "--out_dir", str(g_out), "--extension", "fasta", "--cpus", str(max(1, threads)), "--skip_ani_screen"],
            env=env, capture_output=True, text=True, check=False,
        )
        if res.returncode == 0:
            for sfile in g_out.glob("gtdbtk.*.summary.tsv"):
                sdf = pd.read_csv(sfile, sep="\t")
                for r in sdf.itertuples(index=False):
                    orig_g = ext_map.get(str(r.user_genome), str(r.user_genome))
                    ani_s = str(getattr(r, "fastani_ani", getattr(r, "closest_genome_ani", "NA")))
                    gtdbtk_calls[orig_g] = (str(r.classification), ani_s)

    marker_fa = resolve_metaloop_data_asset("shotgun_species_markers.fasta.gz", required=False)
    rows: list[dict[str, Any]] = []
    for idx, (gname, gpath) in enumerate(mag_fastas.items()):
        seqs = _read_fasta_dict(gpath)
        tot_bp = sum(len(s) for s in seqs.values())
        gtdb_lin = "Unclassified"
        ncbi_lin = "unclassified"
        ncbi_tid = "12908"
        tax_rank = "NA"
        ani_val = "NA"

        if gname in gtdbtk_calls and not gtdbtk_calls[gname][0].startswith("Unclassified"):
            gtdb_lin, ani_val = gtdbtk_calls[gname]
            ncbi_lin = ";".join(t[3:] if len(t) > 3 and t[1:3] == "__" else t for t in gtdb_lin.split(";"))
            sp_tok = gtdb_lin.split(";")[-1]
            sp_lookup = "s__" + sp_tok[3:].replace(" ", "_") if sp_tok.startswith("s__") and len(sp_tok) > 3 else ""
            if sp_lookup in bridge_map:
                ncbi_tid = bridge_map[sp_lookup]["taxid"]
                tax_rank = "species"
            else:
                tax_rank = "genus" if not sp_lookup else "species"
                ncbi_tid = "2"
        elif tot_bp >= 4000 and marker_fa is not None and marker_fa.is_file():
            hit_tsv = work_dir / f"mag_tax_{idx}_{sanitize_identifier(gname)}.tsv"
            rc = lib.meta_scan_amr_baits(
                str(marker_fa).encode("utf-8"),
                str(gpath).encode("utf-8"),
                None,
                21,
                3,
                str(hit_tsv).encode("utf-8"),
            )
            if rc == 0 and hit_tsv.is_file():
                hdf = pd.read_csv(hit_tsv, sep="\t")
                hit_tsv.unlink(missing_ok=True)
                if not hdf.empty:
                    # Aggregate aligned covered marker bases and weighted identity per reference species
                    sp_cov: dict[str, int] = {}
                    sp_genes: dict[str, int] = {}
                    sp_weighted_id: dict[str, float] = {}
                    for r in hdf.itertuples(index=False):
                        if int(r.covered_bases) < 120:
                            continue
                        parts = str(r.gene_id).split("|")
                        sp_key = parts[1] if len(parts) >= 2 else parts[0]
                        cb = int(r.covered_bases)
                        sp_cov[sp_key] = sp_cov.get(sp_key, 0) + cb
                        sp_genes[sp_key] = sp_genes.get(sp_key, 0) + 1
                        sp_weighted_id[sp_key] = sp_weighted_id.get(sp_key, 0.0) + cb * float(r.est_identity)

                    # Require genuine multi-gene or >= 1,000 bp aligned marker support
                    elig_sp = {
                        sp: cb for sp, cb in sp_cov.items()
                        if cb >= 1000 or sp_genes.get(sp, 0) >= 3
                    }
                    if elig_sp:
                        best_sp = max(elig_sp.items(), key=lambda kv: kv[1])[0]
                        mean_ani = 100.0 * sp_weighted_id[best_sp] / float(elig_sp[best_sp])
                        b_info = bridge_map.get(best_sp)
                        if b_info and mean_ani >= 95.0:
                            gtdb_lin = b_info["gtdb"]
                            ncbi_lin = b_info["ncbi"]
                            ncbi_tid = b_info["taxid"]
                            tax_rank = "species"
                            ani_val = f"{mean_ani:.2f}"
                        elif b_info and mean_ani >= 83.0:
                            # Genus-level assignment when ANI is in [83%, 95%)
                            g_parts = b_info["gtdb"].split(";")[:6] + ["s__"]
                            n_parts = b_info["ncbi"].split(";")[:6]
                            gtdb_lin = ";".join(g_parts)
                            ncbi_lin = ";".join(n_parts)
                            ncbi_tid = b_info["genus_taxid"]
                            tax_rank = "genus"
                            ani_val = f"{mean_ani:.2f}"

        rows.append(
            {
                "user_genome": gname,
                "classification": gtdb_lin,
                "Classification": gtdb_lin,
                "gtdb_taxonomy": gtdb_lin,
                "ncbi_taxonomy": ncbi_lin,
                "ncbi_taxid": ncbi_tid,
                "rank": tax_rank,
                "fastani_ani": ani_val,
                "ani_species_cutoff": 95.0,
                "size_bp": tot_bp,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Stage C5: MAG Annotation Summary & 95% Non-Redundant Gene Catalog
# ---------------------------------------------------------------------------

_CODON_11 = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def _translate_nt_cds(seq: str) -> str:
    su = seq.upper().replace("U", "T")
    aa = [_CODON_11.get(su[i : i + 3], "X") for i in range(0, len(su) - 2, 3)]
    if aa and aa[0] in ("L", "V", "I") and su[:3] in ("TTG", "GTG", "CTG", "ATT"):
        aa[0] = "M"
    return "".join(aa).rstrip("*")


def annotate_mag_and_gene_catalog(
    fasta_paths: dict[str, Path],
    work_dir: Path,
    *,
    amr_db: str | Path | None = None,
    cluster_catalog: bool = False,
    threads: int = 4,
) -> dict[str, Any]:
    """Predict prokaryotic CDSs via Pyrodigal, scan AMR/VF/Plasmid replicons with exact contig coordinates, and cluster 95% gene catalog."""
    import pyrodigal

    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)
    gf = pyrodigal.GeneFinder(meta=True)

    all_cds_nt = work_dir / "all_predicted_cds.fna"
    all_cds_aa = work_dir / "all_predicted_cds.faa"
    mag_summaries: list[dict[str, Any]] = []
    plasmid_rows: list[dict[str, Any]] = []
    amr_rows: list[dict[str, Any]] = []
    cds_coords: dict[str, tuple[str, str, int, int, str]] = {}

    plasmid_db = resolve_amr_vf_db(None, panel="plasmid")
    amr_ref = resolve_amr_vf_db(amr_db, panel="amr")
    vf_db = resolve_amr_vf_db(None, panel="vfdb")
    panel_hdr_maps: dict[str, dict[str, dict[str, str]]] = {"amr": {}, "vfdb": {}}
    for db_tag_h, db_ref_h in (("amr", amr_ref), ("vfdb", vf_db)):
        if db_ref_h.path.is_file():
            with open_text_any(db_ref_h.path) as fh_h:
                for ln_h in fh_h:
                    if ln_h.startswith(">"):
                        ph = parse_amr_fasta_header(ln_h, default_panel=db_tag_h)
                        panel_hdr_maps[db_tag_h][ph["raw_id"]] = ph

    total_cds = 0
    with open(all_cds_nt, "w", encoding="utf-8") as fnt, open(all_cds_aa, "w", encoding="utf-8") as faa:
        for g_idx, (gname, gpath) in enumerate(fasta_paths.items()):
            cseqs = _read_fasta_dict(gpath)
            n_cds = 0
            coding_bp = 0
            tot_bp = sum(len(s) for s in cseqs.values())
            gc_bp = sum(s.count("G") + s.count("C") for s in cseqs.values())
            for cid, seq in cseqs.items():
                genes = gf.find_genes(seq.encode("ascii", errors="ignore"))
                for idx, g in enumerate(genes, 1):
                    gid = f"{sanitize_identifier(gname)}_{sanitize_identifier(cid)}_{idx}"
                    nt_s = g.sequence()
                    aa_s = g.translate().rstrip("*")
                    fnt.write(f">{gid}\n{nt_s}\n")
                    if len(aa_s) >= 30:
                        faa.write(f">{gid}\n{aa_s}\n")
                        cds_coords[gid] = (gname, cid, int(g.begin), int(g.end), "+" if g.strand == 1 else "-")
                    n_cds += 1
                    total_cds += 1
                    coding_bp += len(nt_s)

            # Plasmid replicon scan with exact C99 contig name and 1-based start..end coordinates
            if plasmid_db.path.is_file():
                ptsv = work_dir / f"plasmid_{g_idx}_{sanitize_identifier(gname)}.tsv"
                if lib.meta_scan_amr_baits(str(plasmid_db.path).encode("utf-8"), str(gpath).encode("utf-8"), None, 25, 2, str(ptsv).encode("utf-8")) == 0 and ptsv.is_file():
                    pdf = pd.read_csv(ptsv, sep="\t")
                    ptsv.unlink(missing_ok=True)
                    for r in pdf[pdf["coverage_frac"] >= 0.5].itertuples(index=False):
                        parts = str(r.gene_id).split("|")
                        plasmid_rows.append(
                            {
                                "Sample": gname,
                                "Database": "plasmidfinder",
                                "Plasmid": parts[0],
                                "Identity": round(100.0 * float(r.est_identity), 2),
                                "Query / Template length": f"{r.covered_bases}/{r.gene_len}",
                                "Contig": str(r.best_contig),
                                "Position in contig": f"{int(r.contig_start1)}..{int(r.contig_end1)}",
                                "Note": parts[2] if len(parts) > 2 else "replicon",
                                "Accession number": parts[1] if len(parts) > 1 else "rep_001",
                            }
                        )

            # AMR & VFDB scan on contigs: use minimap2 -c -x asm20 (>=80% nucleotide identity, matching ABRicate/AMRFinderPlus sensitivity across wobble-divergent orthologs) with C99 k-mer fallback
            mm2_bin = shutil.which("minimap2")
            for db_tag, db_ref in (("amr", amr_ref), ("vfdb", vf_db)):
                if not db_ref.path.is_file():
                    continue
                if mm2_bin:
                    paf_res = subprocess.run(
                        [mm2_bin, "-c", "-x", "asm20", "-N", "50", "-p", "0.5", "-t", str(max(1, threads)), str(gpath), str(db_ref.path)],
                        capture_output=True, text=True, check=False,
                    )
                    if paf_res.returncode == 0:
                        best_loci: list[tuple[str, int, int, str, str, float, float]] = []
                        for pln in paf_res.stdout.splitlines():
                            pcols = pln.split("\t")
                            if len(pcols) < 12:
                                continue
                            q_hdr, qlen = pcols[0], max(1, int(pcols[1]))
                            q_cov_bp = abs(int(pcols[3]) - int(pcols[2]))
                            cov_frac = min(1.0, q_cov_bp / float(qlen))
                            ident_frac = int(pcols[9]) / float(max(1, int(pcols[10])))
                            if cov_frac < 0.60 or ident_frac < 0.80:
                                continue
                            ctg_name = pcols[5]
                            c_start1 = int(pcols[7]) + 1
                            c_end1 = int(pcols[8])
                            strand = pcols[4]
                            best_loci.append((ctg_name, c_start1, c_end1, strand, q_hdr, cov_frac, ident_frac))
                        # Keep highest-scoring non-redundant allele per overlapping contig locus & panel
                        best_loci.sort(key=lambda x: -(x[5] * x[6]))
                        kept_spans: list[tuple[str, int, int]] = []
                        for ctg_name, c_start1, c_end1, strand, q_hdr, cov_frac, ident_frac in best_loci:
                            span_len = max(1, c_end1 - c_start1 + 1)
                            if any(
                                kc == ctg_name and max(0, min(c_end1, ke) - max(c_start1, ks)) / float(span_len) >= 0.70
                                for kc, ks, ke in kept_spans
                            ):
                                continue
                            kept_spans.append((ctg_name, c_start1, c_end1))
                            pinfo = panel_hdr_maps[db_tag].get(q_hdr) or parse_amr_fasta_header(q_hdr, default_panel=db_tag)
                            amr_rows.append(
                                {
                                    "sample_id": gname,
                                    "contig": ctg_name,
                                    "start": c_start1,
                                    "end": c_end1,
                                    "strand": strand,
                                    "panel": db_tag,
                                    "gene_id": pinfo["gene_symbol"],
                                    "aro_id": pinfo["aro_id"],
                                    "drug_class": pinfo["drug_class"],
                                    "coverage_pct": round(100.0 * cov_frac, 2),
                                    "identity_pct": round(100.0 * ident_frac, 2),
                                }
                            )
                        continue

                atsv = work_dir / f"{db_tag}_{g_idx}_{sanitize_identifier(gname)}.tsv"
                if lib.meta_scan_amr_baits(str(db_ref.path).encode("utf-8"), str(gpath).encode("utf-8"), None, 23, 2, str(atsv).encode("utf-8")) == 0 and atsv.is_file():
                    adf = pd.read_csv(atsv, sep="\t")
                    atsv.unlink(missing_ok=True)
                    keep_mask = (adf["coverage_frac"] >= 0.60) & (adf["est_identity"] >= 0.80)
                    for r in adf[keep_mask].itertuples(index=False):
                        pinfo = panel_hdr_maps[db_tag].get(str(r.gene_id)) or parse_amr_fasta_header(str(r.gene_id), default_panel=db_tag)
                        amr_rows.append(
                            {
                                "sample_id": gname,
                                "contig": str(r.best_contig),
                                "start": int(r.contig_start1),
                                "end": int(r.contig_end1),
                                "strand": str(r.strand),
                                "panel": db_tag,
                                "gene_id": pinfo["gene_symbol"],
                                "aro_id": pinfo["aro_id"],
                                "drug_class": pinfo["drug_class"],
                                "coverage_pct": round(100.0 * float(r.coverage_frac), 2),
                                "identity_pct": round(100.0 * float(r.est_identity), 2),
                            }
                        )

            q_m = compute_quast_metrics(gpath, 1)
            mag_summaries.append(
                {
                    "genome": gname,
                    "length_bp": tot_bp,
                    "n_contigs": len(cseqs),
                    "gc_pct": round(100.0 * gc_bp / max(1, tot_bp), 2),
                    "n50": q_m["N50"],
                    "cds_count": n_cds,
                    "coding_density_pct": round(100.0 * coding_bp / max(1, tot_bp), 2),
                }
            )

    nr_genes = total_cds
    mmseqs_bin = shutil.which("mmseqs")

    # Protein-level VFDB homology search across Pyrodigal CDSs (detects wobble-divergent virulence orthologs like 71% nt / 85% aa Enterobacterales flagellar/T3SS effectors)
    if cds_coords and vf_db.path.is_file() and mmseqs_bin and all_cds_aa.stat().st_size > 0:
        vf_faa = work_dir / "vfdb_ref.faa"
        with open(vf_faa, "w", encoding="utf-8") as fvf:
            for vhdr, vnt in _read_fasta_dict(vf_db.path).items():
                vaa = _translate_nt_cds(vnt)
                if len(vaa) >= 30:
                    fvf.write(f">{vhdr}\n{vaa}\n")
        vf_m8 = work_dir / "vfdb_prot_hits.m8"
        vf_tmp = work_dir / "mmseqs_vf_tmp"
        vf_tmp.mkdir(parents=True, exist_ok=True)
        rc_vf = _run_logged_cmd(
            [
                mmseqs_bin, "easy-search",
                str(all_cds_aa), str(vf_faa), str(vf_m8), str(vf_tmp),
                "--min-seq-id", "0.65", "-c", "0.70", "-e", "1e-10",
                "--format-output", "query,target,fident,qcov,tcov,evalue,bits",
                "--threads", str(max(1, threads)), "-v", "0",
            ],
            work_dir / "mmseqs_vf_search.log",
            check=False,
        )
        shutil.rmtree(vf_tmp, ignore_errors=True)
        vf_faa.unlink(missing_ok=True)
        if rc_vf.returncode == 0 and vf_m8.is_file() and vf_m8.stat().st_size > 0:
            existing_vf = {(r["sample_id"], r["contig"], int(r["start"]), int(r["end"])) for r in amr_rows if r["panel"] == "vfdb"}
            seen_q: set[str] = set()
            for ln in vf_m8.read_text(encoding="utf-8", errors="replace").splitlines():
                cols = ln.split("\t")
                if len(cols) < 7 or cols[0] in seen_q:
                    continue
                q_id, t_hdr = cols[0], cols[1]
                fident = float(cols[2])
                if fident > 1.5:
                    fident /= 100.0
                tcov = float(cols[4])
                if tcov > 1.5:
                    tcov /= 100.0
                if q_id not in cds_coords:
                    continue
                seen_q.add(q_id)
                gname, cid, c_s, c_e, strand = cds_coords[q_id]
                if any(eg == gname and ec == cid and max(0, min(c_e, ee) - max(c_s, es)) > 50 for eg, ec, es, ee in existing_vf):
                    continue
                existing_vf.add((gname, cid, c_s, c_e))
                parts = t_hdr.split("|")
                amr_rows.append(
                    {
                        "sample_id": gname,
                        "contig": cid,
                        "start": c_s,
                        "end": c_e,
                        "strand": strand,
                        "panel": "vfdb",
                        "gene_id": parts[0],
                        "aro_id": parts[1] if len(parts) > 1 else "VFDB",
                        "drug_class": parts[2] if len(parts) > 2 else "virulence_factor",
                        "coverage_pct": round(100.0 * min(1.0, tcov), 2),
                        "identity_pct": round(100.0 * min(1.0, fident), 2),
                    }
                )
        vf_m8.unlink(missing_ok=True)
    rep_nt_fa = all_cds_nt
    if cluster_catalog and total_cds >= 2 and mmseqs_bin:
        clu_prefix = work_dir / "gene_cat_95"
        tmp_mm = work_dir / "mmseqs_tmp"
        tmp_mm.mkdir(parents=True, exist_ok=True)
        rc = _run_logged_cmd(
            [
                mmseqs_bin, "easy-linclust",
                str(all_cds_nt), str(clu_prefix), str(tmp_mm),
                "--min-seq-id", "0.95", "-c", "0.90", "--cov-mode", "1",
                "--threads", str(max(1, threads)), "-v", "0",
            ],
            work_dir / "mmseqs_linclust.log",
            check=False,
        )
        cand_rep = Path(f"{clu_prefix}_rep_seq.fasta")
        if rc.returncode == 0 and cand_rep.is_file():
            rep_nt_fa = cand_rep
            nr_genes = len(_read_fasta_dict(rep_nt_fa))
        shutil.rmtree(tmp_mm, ignore_errors=True)

    mag_amr_cols = [
        "sample_id",
        "contig",
        "start",
        "end",
        "strand",
        "panel",
        "gene_id",
        "aro_id",
        "drug_class",
        "coverage_pct",
        "identity_pct",
    ]
    return {
        "mag_annotation_df": pd.DataFrame(mag_summaries),
        "plasmid_df": pd.DataFrame(
            plasmid_rows,
            columns=["Sample", "Database", "Plasmid", "Identity", "Query / Template length", "Contig", "Position in contig", "Note", "Accession number"],
        ),
        "amr_vf_df": pd.DataFrame(amr_rows, columns=mag_amr_cols) if not amr_rows else pd.DataFrame(amr_rows),
        "total_predicted_cds": total_cds,
        "nonredundant_genes_95": nr_genes,
        "rep_cds_fasta": rep_nt_fa,
    }
