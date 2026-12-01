#!/usr/bin/env python3
"""Synthesis 2 — Post-Engraftment In Vivo Bacterial Evolution Inside Human FMT Recipients Across Clinical Diseases.

Fault-isolated, batch-checkpointed cross-engine Focaloop 0.5.0 driver chaining:
  1. Strict paired-end 4-line FASTQ streaming & read-pair synchronization (quarantining broken remote runs)
  2. Step A1 (`MetaLoop --mode shotgun`): Zero-BAM GRCh38 syncmer host removal + SameStr (>=99.9% core-SNV) clonal engraftment
  3. Step A2 (Pure Ancestral Donor MEGAHIT + `MetaLoop --mode mag`): Multi-sample differential-coverage ensemble binning
     onto pure Donor contigs (zero recipient chimeric consensus bias), 124-SCG pyhmmer QC, skani 95% ANI dereplication,
     GTDB/NCBI classification, Pyrodigal CDS prediction, and 33-Pfam + 124-SCG + AMR/VFDB functional annotation
  4. Step B (`VariationLoop --ploidy haploid --min-wsaf 0.08` + exact C99 4-base donor/pre-FMT pileup verification):
     Calls post-engraftment intra-recipient sweeps (<2% in Donor & Pre-FMT baseline -> >=15% WSAF & >=+0.15 shift at >=10x
     depth in Post-FMT timepoints), separates isolated de novo mutations from multi-SNV conspecific recombination tracts,
     computes exact Nei-Gojobori pN/pS (dN/dS) across Pyrodigal ORFs, and tests parallel gene/domain sweeps plus
     PD-1/UC Responder vs Non-Responder and Inflamed/Immune-Activated vs rCDI selection contrasts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


GRCH38_URL = (
    "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/"
    "GCF_000001405.40_GRCh38.p14/GCF_000001405.40_GRCh38.p14_genomic.fna.gz"
)

CODON_TABLE_11: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
REVCOMP_TRANS = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _precompute_codon_ns_sites() -> dict[str, tuple[float, float]]:
    """Exact Nei-Gojobori potential nonsynonymous (N) and synonymous (S) sites per sense codon (N + S = 3.0)."""
    out: dict[str, tuple[float, float]] = {}
    bases = ("A", "C", "G", "T")
    for cod, aa in CODON_TABLE_11.items():
        if aa == "*":
            out[cod] = (0.0, 0.0)
            continue
        s_cnt = 0.0
        n_cnt = 0.0
        for pos in range(3):
            syn_here = 0
            tot_here = 0
            for b in bases:
                if b == cod[pos]:
                    continue
                mut = cod[:pos] + b + cod[pos + 1 :]
                mut_aa = CODON_TABLE_11[mut]
                if mut_aa == "*":
                    continue  # Exclude nonsense mutations from neutral S/N denominator per Nei & Gojobori (1986)
                tot_here += 1
                if mut_aa == aa:
                    syn_here += 1
            if tot_here > 0:
                s_frac = syn_here / float(tot_here)
                s_cnt += s_frac
                n_cnt += 1.0 - s_frac
            else:
                n_cnt += 1.0
        out[cod] = (n_cnt, s_cnt)
    return out


CODON_NS_SITES = _precompute_codon_ns_sites()


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [SYN2-FMT] {msg}", flush=True)


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def disk_used_pct(path: Path) -> tuple[float, float, float]:
    st = os.statvfs(str(path))
    tot = st.f_blocks * st.f_frsize
    avail = st.f_bavail * st.f_frsize
    used = max(0, tot - avail)
    pct = 100.0 * used / max(1, tot)
    return round(pct, 2), round(used / (1024**3), 2), round(avail / (1024**3), 2)


def revcomp(seq: str) -> str:
    return seq.translate(REVCOMP_TRANS)[::-1]


def count_valid_fastq_records(gz_path: Path) -> tuple[int, int]:
    """Return (valid_4line_records, total_lines), stopping at the first truncated or malformed record."""
    valid = 0
    total_lines = 0
    try:
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
            while True:
                h = fh.readline()
                if not h:
                    break
                s = fh.readline()
                p = fh.readline()
                q = fh.readline()
                chunk = sum(1 for x in (h, s, p, q) if x)
                total_lines += chunk
                if chunk < 4:
                    break
                hs, ss, ps, qs = h.rstrip("\r\n"), s.rstrip("\r\n"), p.rstrip("\r\n"), q.rstrip("\r\n")
                if not hs.startswith("@") or not ps.startswith("+") or len(ss) == 0 or len(ss) != len(qs):
                    for _ in fh:
                        total_lines += 1
                    break
                valid += 1
    except Exception:
        pass
    return valid, total_lines


def sync_fastq_pair(f1: Path, f2: Path, env: dict[str, str], min_pairs: int = 25_000) -> int:
    v1, tot1 = count_valid_fastq_records(f1)
    v2, tot2 = count_valid_fastq_records(f2)
    n_sync = min(v1, v2)
    if n_sync < min_pairs:
        raise RuntimeError(f"Insufficient valid synchronized read pairs ({n_sync} < {min_pairs}) in {f1.name}/{f2.name}")
    target_lines = n_sync * 4
    for dst, tot in ((f1, tot1), (f2, tot2)):
        if tot != target_lines:
            sync_tmp = dst.with_suffix(".sync.gz")
            cmd = f"pigz -dc '{dst}' 2>/dev/null | head -n {target_lines} | pigz -p 4 -1 > '{sync_tmp}'"
            subprocess.run(["bash", "-c", cmd], env=env, check=True)
            sync_tmp.replace(dst)
    return n_sync


def stream_verified_pair(
    run_acc: str,
    sample_id: str,
    u1: str,
    u2: str,
    fq_dir: Path,
    max_reads: int,
    env: dict[str, str],
) -> tuple[Path, Path, int]:
    """Stream up to `max_reads` paired reads from ENA HTTPS/HTTP with strict 4-line validation and mate sync."""
    fq_dir.mkdir(parents=True, exist_ok=True)
    f1 = fq_dir / f"{sample_id}_R1.fastq.gz"
    f2 = fq_dir / f"{sample_id}_R2.fastq.gz"
    if f1.is_file() and f2.is_file() and f1.stat().st_size > 50_000 and f2.stat().st_size > 50_000:
        n_sync = sync_fastq_pair(f1, f2, env=env)
        return f1, f2, n_sync

    max_lines = int(max_reads) * 4

    def _download_one_mate(raw_u: str, dst: Path) -> None:
        tmp = dst.with_suffix(".tmp.gz")
        last_err = ""
        for attempt in range(5):
            if attempt % 2 == 0:
                uu = raw_u.replace("http://", "https://") if raw_u.startswith("http://") else raw_u
            else:
                uu = raw_u.replace("https://", "http://")
            tmp.unlink(missing_ok=True)
            cmd = (
                f"curl -4 -sSL --http1.1 --connect-timeout 25 --max-time 2400 --retry 4 '{uu}' "
                f"| gzip -dc 2>/dev/null | head -n {max_lines} | pigz -p 4 -1 > '{tmp}'"
            )
            res = subprocess.run(["bash", "-c", cmd], env=env, capture_output=True, text=True, check=False)
            if tmp.is_file() and tmp.stat().st_size > 50_000:
                vr, _ = count_valid_fastq_records(tmp)
                if vr >= 25_000:
                    tmp.replace(dst)
                    return
                last_err = f"only {vr} valid records"
            else:
                last_err = (res.stderr or f"rc={res.returncode}")[-200:]
            time.sleep(2 * (attempt + 1))
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Failed streaming {run_acc} ({raw_u}): {last_err}")

    try:
        with ThreadPoolExecutor(max_workers=2) as mpool:
            mf1 = mpool.submit(_download_one_mate, u1, f1)
            mf2 = mpool.submit(_download_one_mate, u2, f2)
            mf1.result()
            mf2.result()
    except Exception:
        f1.unlink(missing_ok=True)
        f2.unlink(missing_ok=True)
        raise

    n_sync = sync_fastq_pair(f1, f2, env=env)
    return f1, f2, n_sync


def ensure_grch38_fasta(refs_dir: Path, env: dict[str, str]) -> Path:
    candidates = [
        Path("/tmp/focaloop_campaign_work/refs/GRCh38.p14.fna.gz"),
        Path("/mnt/vgp_inputs/metrology_giab_results/refs/GRCh38.p14.fna.gz"),
        refs_dir / "GRCh38.p14.fna.gz",
    ]
    for c in candidates:
        if c.is_file() and c.stat().st_size > 500_000_000:
            return c
    dst = refs_dir / "GRCh38.p14.fna.gz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.gz")
    log("Downloading GRCh38.p14 human host reference FASTA once to scratch refs...")
    subprocess.run(
        ["curl", "-4", "-sSL", "--fail", "--retry", "5", GRCH38_URL, "-o", str(tmp)],
        env=env,
        check=True,
    )
    tmp.replace(dst)
    return dst


def read_fasta_dict(fa_path: Path) -> dict[str, str]:
    opener = gzip.open if str(fa_path).endswith(".gz") else open
    seqs: dict[str, str] = {}
    cid: str | None = None
    chunks: list[str] = []
    with opener(fa_path, "rt", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cid is not None:
                    seqs[cid] = "".join(chunks)
                cid = s[1:].split()[0]
                chunks = []
            else:
                chunks.append(s.upper())
        if cid is not None:
            seqs[cid] = "".join(chunks)
    return seqs


def predict_and_annotate_mag_orfs(
    mag_ref_fasta: Path,
    contig_to_mag: dict[str, str],
    pfam_hmm_gz: Path,
    pfam_meta: dict[str, dict[str, str]],
    focaloop_repo: Path,
    work_dir: Path,
    threads: int = 32,
) -> tuple[pd.DataFrame, dict[str, list[tuple[int, int, dict[str, Any]]]]]:
    """Predict Pyrodigal ORFs across all Donor MAGs, compute exact L_N/L_S sites, and annotate via Pfam + 124-SCG + AMR/VFDB."""
    import pyhmmer
    import pyrodigal

    work_dir.mkdir(parents=True, exist_ok=True)
    cseqs = read_fasta_dict(mag_ref_fasta)
    gf = pyrodigal.GeneFinder(meta=True)
    alphabet = pyhmmer.easel.Alphabet.amino()

    orf_rows: list[dict[str, Any]] = []
    digital_seqs: list[Any] = []
    faa_path = work_dir / "donor_mag_orfs.faa"
    use_bytes_name: bool | None = None

    with open(faa_path, "w", encoding="utf-8") as faa_fh:
        for chrom, seq in cseqs.items():
            mag_id = contig_to_mag.get(chrom, chrom.split("__")[0])
            genes = gf.find_genes(seq.encode("ascii", errors="ignore"))
            for idx, g in enumerate(genes, 1):
                orf_id = f"{chrom}_orf{idx}"
                start1 = int(g.begin)
                end1 = int(g.end)
                strand = "+" if g.strand == 1 else "-"
                nt_seq = g.sequence().upper()
                aa_seq = g.translate().rstrip("*")

                l_n = 0.0
                l_s = 0.0
                n_codons = len(nt_seq) // 3
                for c_i in range(n_codons):
                    cod = nt_seq[c_i * 3 : c_i * 3 + 3]
                    cn, cs = CODON_NS_SITES.get(cod, (0.0, 0.0))
                    l_n += cn
                    l_s += cs

                orf_rows.append(
                    {
                        "orf_id": orf_id,
                        "mag_id": mag_id,
                        "chrom": chrom,
                        "start": start1,
                        "end": end1,
                        "strand": strand,
                        "nt_len": len(nt_seq),
                        "aa_len": len(aa_seq),
                        "l_n_sites": round(l_n, 4),
                        "l_s_sites": round(l_s, 4),
                        "nt_seq": nt_seq,
                        "aa_seq": aa_seq,
                        "func_category": "other_ORF",
                        "func_label": "unannotated_ORF",
                        "pfam_id": "",
                        "hmmer_evalue": np.nan,
                        "hmmer_bitscore": np.nan,
                    }
                )
                if len(aa_seq) >= 30:
                    faa_fh.write(f">{orf_id}\n{aa_seq}\n")
                    clean_aa = "".join(ch if ch in "ACDEFGHIKLMNPQRSTVWYBXZJUO" else "X" for ch in aa_seq)
                    if use_bytes_name is None:
                        try:
                            ts = pyhmmer.easel.TextSequence(name=orf_id.encode("utf-8"), sequence=clean_aa)
                            use_bytes_name = True
                        except TypeError:
                            ts = pyhmmer.easel.TextSequence(name=orf_id, sequence=clean_aa)
                            use_bytes_name = False
                    else:
                        nm_arg = orf_id.encode("utf-8") if use_bytes_name else orf_id
                        ts = pyhmmer.easel.TextSequence(name=nm_arg, sequence=clean_aa)
                    digital_seqs.append(ts.digitize(alphabet))

    orf_df = pd.DataFrame(orf_rows)
    if orf_df.empty:
        return orf_df, {}

    orf_idx_map = {oid: i for i, oid in enumerate(orf_df["orf_id"])}

    def _hmmer_str(v: Any) -> str:
        return v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else str(v)

    # 1. Scan 124 universal prokaryotic single-copy housekeeping HMMs (prokaryote_scg.hmm.gz)
    scg_hmm_gz = focaloop_repo / "focaloop" / "metaloop" / "data" / "prokaryote_scg.hmm.gz"
    scg_cut_tsv = focaloop_repo / "focaloop" / "metaloop" / "data" / "prokaryote_scg_cutoffs.tsv"
    if scg_hmm_gz.is_file() and digital_seqs:
        cutoffs: dict[str, float] = {}
        if scg_cut_tsv.is_file():
            for r in pd.read_csv(scg_cut_tsv, sep="\t").itertuples(index=False):
                cutoffs[str(r.marker_id)] = float(r.score_cutoff)
        scg_hmms = []
        with gzip.open(scg_hmm_gz, "rb") as gzf:
            with pyhmmer.plan7.HMMFile(gzf) as hf:
                for hmm in hf:
                    scg_hmms.append(hmm)
        for hits in pyhmmer.hmmsearch(scg_hmms, digital_seqs, cpus=max(1, min(16, threads)), E=1e-10):
            qname = _hmmer_str(hits.query.name)
            min_sc = cutoffs.get(qname, 40.0)
            for hit in hits:
                if not hit.included or float(hit.score) < min_sc:
                    continue
                tname = _hmmer_str(hit.name)
                row_i = orf_idx_map.get(tname)
                if row_i is not None:
                    prev = orf_df.at[row_i, "hmmer_bitscore"]
                    if pd.isna(prev) or float(hit.score) > float(prev):
                        orf_df.at[row_i, "func_category"] = "core_housekeeping_SCG"
                        orf_df.at[row_i, "func_label"] = f"SCG:{qname}"
                        orf_df.at[row_i, "pfam_id"] = qname
                        orf_df.at[row_i, "hmmer_evalue"] = float(hit.evalue)
                        orf_df.at[row_i, "hmmer_bitscore"] = float(hit.score)

    # 2. Scan 33 official Pfam-A Gut Adaptation HMMs (SusC/SusD/TonB, capsule/LPS, BSH, efflux/AMR, phage defense, HTCS)
    if pfam_hmm_gz.is_file() and digital_seqs:
        pf_hmms = []
        with gzip.open(pfam_hmm_gz, "rb") as gzf:
            with pyhmmer.plan7.HMMFile(gzf) as hf:
                for hmm in hf:
                    pf_hmms.append(hmm)
        best_pf_score: dict[int, float] = {}
        for hits in pyhmmer.hmmsearch(pf_hmms, digital_seqs, cpus=max(1, min(16, threads)), E=1e-5):
            qname = _hmmer_str(hits.query.name)
            qacc = _hmmer_str(getattr(hits.query, "accession", "") or "").split(".")[0]
            info = pfam_meta.get(qacc) or pfam_meta.get(qname) or {"pfam_id": qacc or qname, "category": "gut_adaptation", "label": qname}
            # Respect Pfam gathering threshold if defined in HMM, else >= 25.0 bits
            ga_cut = 25.0
            try:
                if hits.query.cutoffs.gathering_available():
                    ga_cut = max(20.0, float(hits.query.cutoffs.gathering1))
            except Exception:
                pass
            for hit in hits:
                if not hit.included or float(hit.score) < ga_cut:
                    continue
                tname = _hmmer_str(hit.name)
                row_i = orf_idx_map.get(tname)
                if row_i is not None and float(hit.score) > best_pf_score.get(row_i, -1.0):
                    best_pf_score[row_i] = float(hit.score)
                    orf_df.at[row_i, "func_category"] = info["category"]
                    orf_df.at[row_i, "func_label"] = info["label"]
                    orf_df.at[row_i, "pfam_id"] = info["pfam_id"]
                    orf_df.at[row_i, "hmmer_evalue"] = float(hit.evalue)
                    orf_df.at[row_i, "hmmer_bitscore"] = float(hit.score)

    # 3. Also scan bundled AMR & VFDB compact protein sequences via mmseqs easy-search for specific resistance/virulence symbols
    mmseqs_bin = shutil.which("mmseqs") or "/tmp/focaloop_campaign_work/bin/mmseqs"
    amr_fa = focaloop_repo / "focaloop" / "metaloop" / "data" / "amr_argnorm_compact.fasta.gz"
    vf_fa = focaloop_repo / "focaloop" / "metaloop" / "data" / "vfdb_core_compact.fasta.gz"
    if Path(mmseqs_bin).is_file() and faa_path.is_file() and faa_path.stat().st_size > 0:
        ref_faa = work_dir / "amr_vf_ref.faa"
        with open(ref_faa, "w", encoding="utf-8") as fo:
            for tag, p_gz in (("AMR", amr_fa), ("VFDB", vf_fa)):
                if not p_gz.is_file():
                    continue
                for hdr, nt in read_fasta_dict(p_gz).items():
                    aa = [CODON_TABLE_11.get(nt[i : i + 3], "X") for i in range(0, len(nt) - 2, 3)]
                    aa_s = "".join(aa).rstrip("*")
                    if len(aa_s) >= 40:
                        fo.write(f">{tag}|{hdr}\n{aa_s}\n")
        if ref_faa.stat().st_size > 0:
            m8_out = work_dir / "amr_vf_hits.m8"
            mm_tmp = work_dir / "mm_tmp"
            mm_tmp.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    mmseqs_bin, "easy-search", str(faa_path), str(ref_faa), str(m8_out), str(mm_tmp),
                    "--min-seq-id", "0.60", "-c", "0.70", "-e", "1e-12",
                    "--format-output", "query,target,fident,evalue,bits",
                    "--threads", str(max(1, min(16, threads))), "-v", "0",
                ],
                check=False,
            )
            shutil.rmtree(mm_tmp, ignore_errors=True)
            if m8_out.is_file() and m8_out.stat().st_size > 0:
                seen_q: set[str] = set()
                for ln in m8_out.read_text(encoding="utf-8", errors="replace").splitlines():
                    cols = ln.split("\t")
                    if len(cols) < 5 or cols[0] in seen_q:
                        continue
                    seen_q.add(cols[0])
                    row_i = orf_idx_map.get(cols[0])
                    if row_i is not None and orf_df.at[row_i, "func_category"] == "other_ORF":
                        tparts = cols[1].split("|")
                        panel_t = tparts[0]
                        gsym = tparts[1] if len(tparts) > 1 else cols[1]
                        orf_df.at[row_i, "func_category"] = "efflux_AMR" if panel_t == "AMR" else "capsule_LPS_surface"
                        orf_df.at[row_i, "func_label"] = f"{panel_t}:{gsym}"
                        orf_df.at[row_i, "pfam_id"] = gsym
                        orf_df.at[row_i, "hmmer_evalue"] = float(cols[3])
                        orf_df.at[row_i, "hmmer_bitscore"] = float(cols[4])

    # 4. Cluster predicted ORFs at 80% amino acid identity via mmseqs easy-linclust for cross-MAG ortholog family IDs
    orf_df["ortholog_cluster"] = orf_df["pfam_id"].where(orf_df["pfam_id"] != "", orf_df["orf_id"])
    if Path(mmseqs_bin).is_file() and faa_path.is_file() and len(orf_df) >= 2:
        clu_pref = work_dir / "orf_clu80"
        clu_tmp = work_dir / "clu_tmp"
        clu_tmp.mkdir(parents=True, exist_ok=True)
        rc_c = subprocess.run(
            [
                mmseqs_bin, "easy-linclust", str(faa_path), str(clu_pref), str(clu_tmp),
                "--min-seq-id", "0.80", "-c", "0.80", "--threads", str(max(1, min(16, threads))), "-v", "0",
            ],
            check=False,
        ).returncode
        shutil.rmtree(clu_tmp, ignore_errors=True)
        tsv_c = Path(f"{clu_pref}_cluster.tsv")
        if rc_c == 0 and tsv_c.is_file():
            rep_to_members: dict[str, str] = {}
            for ln in tsv_c.read_text(encoding="utf-8", errors="replace").splitlines():
                ab = ln.split("\t")
                if len(ab) >= 2:
                    rep_to_members[ab[1]] = ab[0]
            orf_df["ortholog_cluster"] = [
                orf_df.at[i, "pfam_id"] if orf_df.at[i, "pfam_id"] else f"CLU80:{rep_to_members.get(oid, oid)}"
                for i, oid in enumerate(orf_df["orf_id"])
            ]

    # Build fast per-contig coordinate lookup list: chrom -> sorted [(start1, end1, row_dict)]
    by_chrom: dict[str, list[tuple[int, int, dict[str, Any]]]] = {}
    for rec in orf_df.to_dict(orient="records"):
        by_chrom.setdefault(rec["chrom"], []).append((int(rec["start"]), int(rec["end"]), rec))
    for ch in by_chrom:
        by_chrom[ch].sort(key=lambda x: x[0])

    return orf_df, by_chrom


def classify_variant_coding_effect(
    chrom: str,
    pos1: int,
    ref: str,
    alt: str,
    kind: str,
    orfs_by_chrom: dict[str, list[tuple[int, int, dict[str, Any]]]],
) -> dict[str, Any]:
    """Classify SNV/Indel coding consequence (missense, nonsense, synonymous, frameshift, inframe, promoter, intergenic)."""
    cand_orfs = orfs_by_chrom.get(chrom, [])
    hit_orf: dict[str, Any] | None = None
    for s1, e1, rec in cand_orfs:
        if s1 <= pos1 <= e1:
            hit_orf = rec
            break

    if hit_orf is None:
        # Check if within <= 150 bp upstream promoter of any ORF start codon!
        for s1, e1, rec in cand_orfs:
            if rec["strand"] == "+" and (s1 - 150) <= pos1 < s1:
                return {
                    "consequence": "intergenic_promoter",
                    "ns_class": "intergenic",
                    "aa_change": f"upstream_-{s1 - pos1}bp",
                    "orf_id": rec["orf_id"],
                    "func_category": rec["func_category"],
                    "func_label": rec["func_label"],
                    "pfam_id": rec["pfam_id"],
                    "ortholog_cluster": rec["ortholog_cluster"],
                }
            if rec["strand"] == "-" and e1 < pos1 <= (e1 + 150):
                return {
                    "consequence": "intergenic_promoter",
                    "ns_class": "intergenic",
                    "aa_change": f"upstream_-{pos1 - e1}bp",
                    "orf_id": rec["orf_id"],
                    "func_category": rec["func_category"],
                    "func_label": rec["func_label"],
                    "pfam_id": rec["pfam_id"],
                    "ortholog_cluster": rec["ortholog_cluster"],
                }
        return {
            "consequence": "intergenic",
            "ns_class": "intergenic",
            "aa_change": "",
            "orf_id": "",
            "func_category": "intergenic",
            "func_label": "intergenic",
            "pfam_id": "",
            "ortholog_cluster": "",
        }

    s1 = int(hit_orf["start"])
    e1 = int(hit_orf["end"])
    strand = str(hit_orf["strand"])
    nt_seq = str(hit_orf["nt_seq"])

    if len(ref) == len(alt) and len(ref) > 1:
        end_pos1 = pos1 + len(ref) - 1
        if pos1 < s1 or end_pos1 > e1:
            return {
                "consequence": "coding_boundary",
                "ns_class": "other",
                "aa_change": "",
                "orf_id": hit_orf["orf_id"],
                "func_category": hit_orf["func_category"],
                "func_label": hit_orf["func_label"],
                "pfam_id": hit_orf["pfam_id"],
                "ortholog_cluster": hit_orf["ortholog_cluster"],
            }
        if strand == "+":
            sl_start = pos1 - s1
            sl_end = sl_start + len(ref)
            sub_nt = alt.upper()
        else:
            sl_start = e1 - end_pos1
            sl_end = e1 - pos1 + 1
            sub_nt = revcomp(alt.upper())
        mut_nt = nt_seq[:sl_start] + sub_nt + nt_seq[sl_end:]
        c_first = sl_start // 3
        c_last = max(c_first, (sl_end - 1) // 3)
        aa_diffs: list[str] = []
        has_nonsyn = False
        for ci in range(c_first, c_last + 1):
            if ci * 3 + 3 > len(nt_seq):
                continue
            rcod = nt_seq[ci * 3 : ci * 3 + 3]
            acod = mut_nt[ci * 3 : ci * 3 + 3]
            raa = CODON_TABLE_11.get(rcod, "X")
            aaa = CODON_TABLE_11.get(acod, "X")
            if raa != aaa:
                has_nonsyn = True
                aa_diffs.append(f"p.{raa}{ci + 1}{aaa}")
            elif rcod != acod:
                aa_diffs.append(f"p.{raa}{ci + 1}{aaa}")
        return {
            "consequence": "MNP_nonsynonymous" if has_nonsyn else "MNP_synonymous",
            "ns_class": "MNP_coding",
            "aa_change": ";".join(aa_diffs),
            "orf_id": hit_orf["orf_id"],
            "func_category": hit_orf["func_category"],
            "func_label": hit_orf["func_label"],
            "pfam_id": hit_orf["pfam_id"],
            "ortholog_cluster": hit_orf["ortholog_cluster"],
        }

    if kind != "SNV" or len(ref) != 1 or len(alt) != 1:
        delta = len(alt) - len(ref)
        is_fs = (abs(delta) % 3) != 0
        return {
            "consequence": "coding_frameshift" if is_fs else "coding_inframe_indel",
            "ns_class": "indel_coding",
            "aa_change": f"indel_{delta:+d}bp",
            "orf_id": hit_orf["orf_id"],
            "func_category": hit_orf["func_category"],
            "func_label": hit_orf["func_label"],
            "pfam_id": hit_orf["pfam_id"],
            "ortholog_cluster": hit_orf["ortholog_cluster"],
        }

    if strand == "+":
        cds_off0 = pos1 - s1
        mut_base = alt.upper()
    else:
        cds_off0 = e1 - pos1
        mut_base = revcomp(alt.upper())

    codon_idx = cds_off0 // 3
    in_codon = cds_off0 % 3
    if codon_idx < 0 or (codon_idx * 3 + 3) > len(nt_seq):
        return {
            "consequence": "coding_boundary",
            "ns_class": "other",
            "aa_change": "",
            "orf_id": hit_orf["orf_id"],
            "func_category": hit_orf["func_category"],
            "func_label": hit_orf["func_label"],
            "pfam_id": hit_orf["pfam_id"],
            "ortholog_cluster": hit_orf["ortholog_cluster"],
        }

    ref_cod = nt_seq[codon_idx * 3 : codon_idx * 3 + 3]
    alt_cod = ref_cod[:in_codon] + mut_base + ref_cod[in_codon + 1 :]
    ref_aa = CODON_TABLE_11.get(ref_cod, "X")
    alt_aa = CODON_TABLE_11.get(alt_cod, "X")
    aa_pos1 = codon_idx + 1

    if ref_aa == alt_aa:
        conseq = "synonymous"
        ns_cls = "S"
    elif alt_aa == "*" or ref_aa == "*":
        conseq = "nonsynonymous_nonsense"
        ns_cls = "N"
    else:
        conseq = "nonsynonymous_missense"
        ns_cls = "N"

    return {
        "consequence": conseq,
        "ns_class": ns_cls,
        "aa_change": f"p.{ref_aa}{aa_pos1}{alt_aa} ({ref_cod}>{alt_cod})",
        "orf_id": hit_orf["orf_id"],
        "func_category": hit_orf["func_category"],
        "func_label": hit_orf["func_label"],
        "pfam_id": hit_orf["pfam_id"],
        "ortholog_cluster": hit_orf["ortholog_cluster"],
    }


def query_exact_4base_pileup_on_sites(
    target_contigs_fasta: Path,
    sample_fastqs: dict[str, tuple[Path, Path]],
    target_sites_by_chrom: dict[str, set[int]],
    focaloop_repo: Path,
    work_dir: Path,
    env: dict[str, str],
    threads: int = 32,
) -> dict[tuple[str, str, int], tuple[int, int, int, int]]:
    """Use Focaloop's zero-BAM C99 `meta_depth_stream --strain-pileup` to obtain exact (A, C, G, T) counts at candidate sites."""
    if not target_sites_by_chrom or not sample_fastqs:
        return {}

    sys.path.insert(0, str(focaloop_repo))
    from focaloop.metaloop.native import compile_meta_depth_stream_bin

    stream_bin = compile_meta_depth_stream_bin()
    mm2_bin = shutil.which("minimap2", path=env.get("PATH")) or "/tmp/focaloop_campaign_work/bin/minimap2"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Write subset FASTA containing only contigs with candidate variants for rapid streaming verification
    sub_fa = work_dir / "cand_contigs.fa"
    all_seqs = read_fasta_dict(target_contigs_fasta)
    kept = 0
    with open(sub_fa, "w", encoding="utf-8") as fo:
        for ch in sorted(target_sites_by_chrom.keys()):
            if ch in all_seqs:
                fo.write(f">{ch}\n{all_seqs[ch]}\n")
                kept += 1
    if kept == 0:
        return {}

    # Pre-write exact 0-based target coordinates so awk filters multi-million-row pileups in C speed (<0.2s, 0 MB Python RAM)
    target_tsv = work_dir / "target_pos0.tsv"
    with open(target_tsv, "w", encoding="utf-8") as f_t:
        for ch_k, pset in target_sites_by_chrom.items():
            for p1 in sorted(pset):
                f_t.write(f"{ch_k}\t{p1 - 1}\n")

    counts_map: dict[tuple[str, str, int], tuple[int, int, int, int]] = {}
    for sid, (r1, r2) in sample_fastqs.items():
        pile_tsv = work_dir / f"pile_{sid}.tsv"
        filt_tsv = work_dir / f"filt_{sid}.tsv"
        aln_cmd = [mm2_bin, "-a", "-x", "sr", "-t", str(max(1, threads)), "--secondary=no", str(sub_fa), str(r1), str(r2)]
        pile_cmd = [str(stream_bin), "--strain-pileup", str(sub_fa), str(pile_tsv), "-", "0.9500", "50", "20", "0"]
        p_aln = subprocess.Popen(aln_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
        p_pile = subprocess.Popen(pile_cmd, stdin=p_aln.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        assert p_aln.stdout is not None
        p_aln.stdout.close()
        p_pile.communicate()
        p_aln.wait()

        if pile_tsv.is_file() and pile_tsv.stat().st_size > 0:
            subprocess.run(
                [
                    "gawk",
                    "-F\t",
                    'NR==FNR{w[$1"\\t"$2]=1; next} FNR==1 || (($1"\\t"$2) in w)',
                    str(target_tsv),
                    str(pile_tsv),
                ],
                stdout=open(filt_tsv, "w", encoding="utf-8"),
                env=env,
                check=False,
            )
            pile_tsv.unlink(missing_ok=True)
            if filt_tsv.is_file() and filt_tsv.stat().st_size > 0:
                pdf = pd.read_csv(filt_tsv, sep="\t")
                filt_tsv.unlink(missing_ok=True)
                for r in pdf.itertuples(index=False):
                    counts_map[(sid, str(r.marker_id), int(r.pos0) + 1)] = (int(r.A), int(r.C), int(r.G), int(r.T))
            else:
                filt_tsv.unlink(missing_ok=True)
        else:
            pile_tsv.unlink(missing_ok=True)

    target_tsv.unlink(missing_ok=True)
    sub_fa.unlink(missing_ok=True)
    return counts_map


def compute_pn_ps_stats(n_obs: int, s_obs: int, l_n: float, l_s: float) -> dict[str, Any]:
    if l_n <= 0 or l_s <= 0:
        return {"n_obs": int(n_obs), "s_obs": int(s_obs), "l_n": round(l_n, 1), "l_s": round(l_s, 1), "pn_ps": None, "pn_ps_haldane": None, "binom_p_pos_selection": None}
    pn = n_obs / l_n
    ps = s_obs / l_s
    pn_ps = round(pn / ps, 4) if ps > 0 else None
    # Haldane continuity-corrected ratio ((N + 0.5)/L_N) / ((S + 0.5)/L_S) so S=0 categories still have finite point estimate
    pn_ps_h = round(((n_obs + 0.5) / l_n) / ((s_obs + 0.5) / l_s), 4)
    tot_ns = n_obs + s_obs
    p_neutral_n = l_n / (l_n + l_s)
    binom_p = float(sp_stats.binomtest(n_obs, tot_ns, p_neutral_n, alternative="greater").pvalue) if tot_ns > 0 else 1.0
    binom_p_pur = float(sp_stats.binomtest(n_obs, tot_ns, p_neutral_n, alternative="less").pvalue) if tot_ns > 0 else 1.0
    binom_p_two = float(sp_stats.binomtest(n_obs, tot_ns, p_neutral_n, alternative="two-sided").pvalue) if tot_ns > 0 else 1.0
    return {
        "n_obs": int(n_obs),
        "s_obs": int(s_obs),
        "l_n": round(l_n, 1),
        "l_s": round(l_s, 1),
        "pn_per_mb": round(1e6 * pn, 3),
        "ps_per_mb": round(1e6 * ps, 3),
        "pn_ps": pn_ps,
        "pn_ps_haldane": pn_ps_h,
        "binom_p_pos_selection": round(binom_p, 6),
        "binom_p_purifying_selection": round(binom_p_pur, 6),
        "binom_p_two_sided": round(binom_p_two, 6),
    }


def aggregate_live_campaign_results(out_dir: Path, manifest_df: pd.DataFrame, quarantined: dict[str, str], started_t0: float) -> dict[str, Any]:
    """Rebuild live cross-cohort tables & statistical tests after every completed donor-group checkpoint."""
    batch_dir = out_dir / "batches"
    ckpts = sorted(batch_dir.glob("*_checkpoint.json"))
    all_groups = list(dict.fromkeys(manifest_df["donor_group_id"].tolist()))

    done_groups: list[str] = []
    sweep_dfs: list[pd.DataFrame] = []
    mag_dfs: list[pd.DataFrame] = []
    orf_cat_totals: dict[str, list[float]] = {}  # category -> [l_n, l_s, cds_bp]
    samestr_matched_shared, samestr_matched_tot = 0, 0
    samestr_pre_shared, samestr_pre_tot = 0, 0
    batch_summaries: list[dict[str, Any]] = []
    samples_completed = 0

    for cp in ckpts:
        doc = json.loads(cp.read_text(encoding="utf-8"))
        dgid = doc["donor_group_id"]
        done_groups.append(dgid)
        samples_completed += int(doc.get("n_valid_samples", 0))
        samestr_matched_shared += int(doc.get("samestr_donor_post_shared_events", 0))
        samestr_matched_tot += int(doc.get("samestr_donor_post_comparable_pairs", 0))
        samestr_pre_shared += int(doc.get("samestr_donor_pre_shared_events", 0))
        samestr_pre_tot += int(doc.get("samestr_donor_pre_comparable_pairs", 0))
        for cat, vals in doc.get("engrafted_orf_sites_by_category", {}).items():
            cur = orf_cat_totals.setdefault(cat, [0.0, 0.0, 0.0])
            cur[0] += float(vals.get("l_n", 0.0))
            cur[1] += float(vals.get("l_s", 0.0))
            cur[2] += float(vals.get("cds_bp", 0.0))
        batch_summaries.append(
            {
                "donor_group_id": dgid,
                "cohort": doc.get("cohort"),
                "disease": doc.get("disease"),
                "n_valid_samples": doc.get("n_valid_samples"),
                "donor_mags_total": doc.get("donor_mags_total"),
                "engrafted_mag_recipient_pairs": doc.get("engrafted_mag_recipient_pairs"),
                "de_novo_sweeps": doc.get("de_novo_sweeps_count"),
                "total_sweeps": doc.get("total_sweeps_count"),
                "wall_seconds": doc.get("wall_seconds"),
            }
        )
        sw_p = batch_dir / f"{dgid}_sweeps.tsv"
        if sw_p.is_file() and sw_p.stat().st_size > 0:
            df_s = pd.read_csv(sw_p, sep="\t")
            if not df_s.empty:
                sweep_dfs.append(df_s)
        mg_p = batch_dir / f"{dgid}_engrafted_mags.tsv"
        if mg_p.is_file() and mg_p.stat().st_size > 0:
            df_m = pd.read_csv(mg_p, sep="\t")
            if not df_m.empty:
                mag_dfs.append(df_m)

    all_sweeps = pd.concat(sweep_dfs, ignore_index=True) if sweep_dfs else pd.DataFrame()
    all_mags = pd.concat(mag_dfs, ignore_index=True) if mag_dfs else pd.DataFrame()

    all_sweeps.to_csv(out_dir / "syn2_sweeps_live.tsv", sep="\t", index=False)
    all_mags.to_csv(out_dir / "syn2_engrafted_mags_live.tsv", sep="\t", index=False)

    clonal_mags = (
        all_mags[all_mags["engraftment_status"] == "clonal_donor_engraftment"].copy()
        if (not all_mags.empty and "engraftment_status" in all_mags.columns)
        else all_mags.copy()
    )
    denovo_df = all_sweeps[all_sweeps["event_class"] == "de_novo_mutation"].copy() if not all_sweeps.empty else pd.DataFrame()
    major_dn_df = denovo_df[denovo_df["max_post_wsaf"] >= 0.50].copy() if not denovo_df.empty else pd.DataFrame()

    # 1. Global & Functional-Category pN/pS on clonal de novo sweeps (all >=0.15 WSAF and major >=0.50 WSAF)
    tot_ln = sum(v[0] for v in orf_cat_totals.values())
    tot_ls = sum(v[1] for v in orf_cat_totals.values())
    n_global = int((denovo_df["ns_class"] == "N").sum()) if not denovo_df.empty else 0
    s_global = int((denovo_df["ns_class"] == "S").sum()) if not denovo_df.empty else 0
    global_pnps = compute_pn_ps_stats(n_global, s_global, tot_ln, tot_ls)

    n_major = int((major_dn_df["ns_class"] == "N").sum()) if not major_dn_df.empty else 0
    s_major = int((major_dn_df["ns_class"] == "S").sum()) if not major_dn_df.empty else 0
    major_wsaf50_pnps = compute_pn_ps_stats(n_major, s_major, tot_ln, tot_ls)

    by_category_stats: dict[str, Any] = {}
    for cat, (cln, cls, cbp) in sorted(orf_cat_totals.items()):
        sub_c = denovo_df[denovo_df["func_category"] == cat] if not denovo_df.empty else pd.DataFrame()
        nc = int((sub_c["ns_class"] == "N").sum()) if not sub_c.empty else 0
        sc = int((sub_c["ns_class"] == "S").sum()) if not sub_c.empty else 0
        tot_cat_sweeps = int(len(sub_c))
        st_c = compute_pn_ps_stats(nc, sc, cln, cls)
        st_c["total_de_novo_sweeps"] = tot_cat_sweeps
        st_c["major_wsaf50_sweeps"] = int((sub_c["max_post_wsaf"] >= 0.50).sum()) if not sub_c.empty else 0
        st_c["sweeps_per_mb_cds"] = round(1e6 * tot_cat_sweeps / max(1.0, cbp), 3)
        by_category_stats[cat] = st_c

    # 2. Parallel / Convergent Ortholog & Pfam Gene Sweeps Across Independent Recipients
    conv_rows: list[dict[str, Any]] = []
    if not denovo_df.empty:
        coding_dn = denovo_df[denovo_df["ortholog_cluster"].astype(str) != ""].copy()
        for clu_id, g in coding_dn.groupby("ortholog_cluster"):
            n_recips = int(g["subject_id"].nunique())
            if n_recips >= 2 or len(g) >= 2:
                conv_rows.append(
                    {
                        "ortholog_cluster": str(clu_id),
                        "func_category": str(g["func_category"].iloc[0]),
                        "func_label": str(g["func_label"].iloc[0]),
                        "n_independent_recipients": n_recips,
                        "n_cohorts": int(g["cohort"].nunique()),
                        "n_diseases": int(g["disease"].nunique()),
                        "total_sweep_mutations": int(len(g)),
                        "nonsynonymous_N": int((g["ns_class"] == "N").sum()),
                        "synonymous_S": int((g["ns_class"] == "S").sum()),
                        "coding_indels": int((g["ns_class"] == "indel_coding").sum()),
                        "mean_max_wsaf": round(float(g["max_post_wsaf"].mean()), 4),
                        "recipients": ",".join(sorted(g["subject_id"].astype(str).unique())),
                        "diseases": ",".join(sorted(g["disease"].astype(str).unique())),
                        "example_taxa": ";".join(sorted(set(str(x).split(";")[-1] for x in g["gtdb_taxonomy"].dropna()))[:4]),
                    }
                )
    conv_df = pd.DataFrame(conv_rows).sort_values(
        ["n_independent_recipients", "total_sweep_mutations"], ascending=[False, False]
    ) if conv_rows else pd.DataFrame()
    conv_df.to_csv(out_dir / "syn2_convergent_genes_live.tsv", sep="\t", index=False)

    # 3. Disease, Inflammation & Responder vs Non-Responder Contrasts (normalized per clonally engrafted MAG-recipient pair!)
    clinical_contrasts: dict[str, Any] = {}
    if not clonal_mags.empty:
        sweeps_per_pair = (
            denovo_df.groupby(["donor_group_id", "subject_id", "mag_id"]).size().rename("n_denovo_sweeps")
            if not denovo_df.empty
            else pd.Series(dtype=int, name="n_denovo_sweeps")
        )
        m_pairs = clonal_mags.merge(
            sweeps_per_pair.reset_index(), on=["donor_group_id", "subject_id", "mag_id"], how="left"
        )
        m_pairs["n_denovo_sweeps"] = m_pairs["n_denovo_sweeps"].fillna(0).astype(int)
        m_pairs["sweeps_per_callable_mb"] = 1e6 * m_pairs["n_denovo_sweeps"] / m_pairs["mag_size_bp"].clip(lower=100_000)

        # (a) Inflamed / Immune-Activated (Melanoma PD-1 + UC + IBD) vs Non-Inflamed rCDI
        inf_v = m_pairs[m_pairs["inflammation_class"].isin(["pd1_immunotherapy", "inflamed_mucosa"])]["sweeps_per_callable_mb"]
        rcdi_v = m_pairs[m_pairs["inflammation_class"] == "non_inflamed_rcdi"]["sweeps_per_callable_mb"]
        if len(inf_v) >= 2 and len(rcdi_v) >= 2:
            _, mw_p = sp_stats.mannwhitneyu(inf_v, rcdi_v, alternative="two-sided")
        else:
            mw_p = None
        clinical_contrasts["inflamed_or_pd1_vs_rcdi"] = {
            "inflamed_pd1_mag_recipient_pairs": int(len(inf_v)),
            "inflamed_pd1_mean_sweeps_per_mb": round(float(inf_v.mean()), 4) if len(inf_v) else None,
            "rcdi_mag_recipient_pairs": int(len(rcdi_v)),
            "rcdi_mean_sweeps_per_mb": round(float(rcdi_v.mean()), 4) if len(rcdi_v) else None,
            "mannwhitney_p": round(float(mw_p), 6) if mw_p is not None and np.isfinite(mw_p) else None,
        }

        # (b) Anti-PD-1 Melanoma Responders vs Non-Responders
        mel_r = m_pairs[(m_pairs["disease"] == "melanoma_pd1") & (m_pairs["clinical_response"] == "Responder")]["sweeps_per_callable_mb"]
        mel_nr = m_pairs[(m_pairs["disease"] == "melanoma_pd1") & (m_pairs["clinical_response"] == "Non_Responder")]["sweeps_per_callable_mb"]
        mel_p = sp_stats.mannwhitneyu(mel_r, mel_nr, alternative="two-sided")[1] if (len(mel_r) >= 2 and len(mel_nr) >= 2) else None
        clinical_contrasts["melanoma_pd1_responder_vs_nonresponder"] = {
            "responder_mag_pairs": int(len(mel_r)),
            "responder_mean_sweeps_per_mb": round(float(mel_r.mean()), 4) if len(mel_r) else None,
            "nonresponder_mag_pairs": int(len(mel_nr)),
            "nonresponder_mean_sweeps_per_mb": round(float(mel_nr.mean()), 4) if len(mel_nr) else None,
            "mannwhitney_p": round(float(mel_p), 6) if mel_p is not None and np.isfinite(mel_p) else None,
        }

        # (c) Ulcerative Colitis Remission Responders vs Active Colitis Non-Responders
        uc_r = m_pairs[(m_pairs["disease"] == "ulcerative_colitis") & (m_pairs["clinical_response"] == "Responder")]["sweeps_per_callable_mb"]
        uc_nr = m_pairs[(m_pairs["disease"] == "ulcerative_colitis") & (m_pairs["clinical_response"] == "Non_Responder")]["sweeps_per_callable_mb"]
        uc_p = sp_stats.mannwhitneyu(uc_r, uc_nr, alternative="two-sided")[1] if (len(uc_r) >= 2 and len(uc_nr) >= 2) else None
        clinical_contrasts["uc_remission_vs_active_colitis"] = {
            "remission_mag_pairs": int(len(uc_r)),
            "remission_mean_sweeps_per_mb": round(float(uc_r.mean()), 4) if len(uc_r) else None,
            "active_colitis_mag_pairs": int(len(uc_nr)),
            "active_colitis_mean_sweeps_per_mb": round(float(uc_nr.mean()), 4) if len(uc_nr) else None,
            "mannwhitney_p": round(float(uc_p), 6) if uc_p is not None and np.isfinite(uc_p) else None,
        }

    # SameStr donor->post-FMT vs donor->pre-FMT engraftment Fisher exact test
    samestr_fisher_p = None
    if samestr_matched_tot > 0 and samestr_pre_tot > 0:
        _, samestr_fisher_p = sp_stats.fisher_exact(
            [
                [samestr_matched_shared, max(0, samestr_matched_tot - samestr_matched_shared)],
                [samestr_pre_shared, max(0, samestr_pre_tot - samestr_pre_shared)],
            ]
        )

    progress_doc = {
        "synthesis_id": "syn2_fmt_in_vivo_evolution",
        "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_hours": round((time.monotonic() - started_t0) / 3600.0, 3),
        "batches_done": len(done_groups),
        "batches_total": len(all_groups),
        "completed_donor_groups": done_groups,
        "samples_done": samples_completed,
        "samples_total": int(len(manifest_df)),
        "quarantined_runs": quarantined,
        "samestr_clonal_engraftment": {
            "donor_to_post_fmt_shared": samestr_matched_shared,
            "donor_to_post_fmt_comparable": samestr_matched_tot,
            "donor_to_post_fmt_rate_pct": round(100.0 * samestr_matched_shared / max(1, samestr_matched_tot), 2),
            "donor_to_pre_fmt_shared": samestr_pre_shared,
            "donor_to_pre_fmt_comparable": samestr_pre_tot,
            "donor_to_pre_fmt_rate_pct": round(100.0 * samestr_pre_shared / max(1, samestr_pre_tot), 2),
            "fisher_p_post_vs_pre_engraftment": round(float(samestr_fisher_p), 8) if samestr_fisher_p is not None else None,
        },
        "total_covered_mag_recipient_pairs": int(len(all_mags)),
        "total_engrafted_mag_recipient_pairs": int(len(clonal_mags)),
        "total_post_fmt_sweeps_all": int(len(all_sweeps)),
        "total_de_novo_adaptive_sweeps": int(len(denovo_df)),
        "total_major_clonal_sweeps_wsaf50": int(len(major_dn_df)),
        "global_de_novo_pn_ps": global_pnps,
        "major_clonal_sweeps_wsaf50_pn_ps": major_wsaf50_pnps,
        "functional_category_pn_ps": by_category_stats,
        "convergent_multi_recipient_loci_count": int(len(conv_df[conv_df["n_independent_recipients"] >= 2])) if not conv_df.empty else 0,
        "top_convergent_loci": conv_df.head(20).to_dict(orient="records") if not conv_df.empty else [],
        "clinical_selection_contrasts": clinical_contrasts,
        "batch_summaries": batch_summaries,
    }
    atomic_write_json(out_dir / "syn2_progress.json", progress_doc)
    return progress_doc


def run_one_donor_group(
    dgid: str,
    gdf: pd.DataFrame,
    work_root: Path,
    out_dir: Path,
    refs_dir: Path,
    pfam_hmm_gz: Path,
    pfam_meta: dict[str, dict[str, str]],
    focaloop_repo: Path,
    py_bin: str,
    env: dict[str, str],
    threads: int,
    max_reads_per_sample: int,
    quarantined: dict[str, str],
) -> None:
    batch_out_dir = out_dir / "batches"
    batch_out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_json = batch_out_dir / f"{dgid}_checkpoint.json"
    if ckpt_json.is_file():
        log(f"[{dgid}] Checkpoint already exists, skipping completed batch.")
        return

    t0 = time.monotonic()
    bwork = work_root / dgid
    bwork.mkdir(parents=True, exist_ok=True)

    pct_u, used_g, avail_g = disk_used_pct(work_root)
    log(f"[{dgid}] Starting batch ({len(gdf)} runs, cohort={gdf['cohort'].iloc[0]}, disease={gdf['disease'].iloc[0]}). Scratch used={pct_u}% ({used_g}G used, {avail_g}G free).")
    if pct_u > 35.0:
        raise RuntimeError(f"Scratch disk {work_root} exceeded 35% safety ceiling ({pct_u}%) before starting {dgid}!")

    try:
        host_fa = ensure_grch38_fasta(refs_dir, env)
        fq_dir = bwork / "raw_fastqs"
        clean_fq_dir = bwork / "host_depleted_fastqs"
        shotgun_state = bwork / "state_shotgun"
        valid_rows: list[dict[str, Any]] = []
        staged_fqs: dict[str, tuple[Path, Path, int]] = {}

        # Reuse already host-depleted FASTQs if resuming an interrupted batch
        to_download = []
        for r in gdf.itertuples(index=False):
            sid_r = str(r.sample_id)
            c1 = sorted(clean_fq_dir.glob(f"*{sid_r}*R1*.fast*q*.gz")) if clean_fq_dir.is_dir() else []
            c2 = sorted(clean_fq_dir.glob(f"*{sid_r}*R2*.fast*q*.gz")) if clean_fq_dir.is_dir() else []
            if c1 and c2 and c1[0].stat().st_size > 10_000 and c2[0].stat().st_size > 10_000:
                staged_fqs[sid_r] = (c1[0], c2[0], -1)
                rd = r._asdict()
                rd["synced_pairs"] = -1
                valid_rows.append(rd)
            else:
                to_download.append(r)

        # 1. Parallel fault-isolated download + 4-line FASTQ mate synchronization
        donor_cap = max_reads_per_sample if max_reads_per_sample <= 5_000_000 else min(10_000_000, int(max_reads_per_sample * 1.25))
        if to_download:
            with ThreadPoolExecutor(max_workers=min(6, len(to_download))) as pool:
                futs = {
                    pool.submit(
                        stream_verified_pair,
                        str(r.run_accession),
                        str(r.sample_id),
                        str(r.fastq_r1_url),
                        str(r.fastq_r2_url),
                        fq_dir,
                        max_reads_per_sample if r.sample_role != "donor" else donor_cap,
                        env,
                    ): r
                    for r in to_download
                }
                for fut in as_completed(futs):
                    row_nt = futs[fut]
                    try:
                        f1, f2, n_sync = fut.result()
                        staged_fqs[str(row_nt.sample_id)] = (f1, f2, n_sync)
                        rd = row_nt._asdict()
                        rd["synced_pairs"] = n_sync
                        valid_rows.append(rd)
                    except Exception as exc:
                        quarantined[str(row_nt.run_accession)] = str(exc)
                        log(f"[{dgid}] QUARANTINED run {row_nt.run_accession} ({row_nt.sample_id}): {exc}")

        vdf = pd.DataFrame(valid_rows)
        if vdf.empty or (vdf["sample_role"] == "donor").sum() == 0 or (vdf["sample_role"] == "post_fmt").sum() == 0:
            raise RuntimeError(f"[{dgid}] Missing valid donor or post_fmt samples after download filtering.")

        # Order deterministically: donor -> pre_fmt -> post_fmt
        role_rank = {"donor": 0, "pre_fmt": 1, "post_fmt": 2}
        vdf["_rk"] = vdf["sample_role"].map(lambda x: role_rank.get(str(x), 3))
        vdf = vdf.sort_values(["_rk", "subject_id", "days_post_fmt"]).drop(columns=["_rk"]).reset_index(drop=True)

        pct_u2, used_g2, _ = disk_used_pct(work_root)
        log(f"[{dgid}] Staged {len(vdf)}/{len(gdf)} synchronized paired libraries. Scratch used={pct_u2}% ({used_g2}G).")

        # 2. Step A1: MetaLoop --mode shotgun (Zero-BAM GRCh38 syncmer host removal + SameStr >=99.9% clonal engraftment)
        meta_tsv = bwork / "shotgun_manifest.tsv"
        vdf[["sample_id", "sample_role", "subject_id", "days_post_fmt", "clinical_response", "disease"]].to_csv(meta_tsv, sep="\t", index=False)

        r1_args = [str(staged_fqs[sid][0]) for sid in vdf["sample_id"]]
        r2_args = [str(staged_fqs[sid][1]) for sid in vdf["sample_id"]]
        id_args = list(vdf["sample_id"])

        par_cli = str(Path(__file__).resolve().parent / "focaloop_parallel_cli.py")
        if not (batch_out_dir / f"{dgid}_shotgun_abundance.tsv").is_file() or not shotgun_state.is_dir():
            log(f"[{dgid}] Step A1: Running MetaLoop (--mode shotgun) host depletion + SameStr strain sharing...")
            subprocess.run(
                [
                    py_bin, par_cli, "metaloop",
                    "--mode", "shotgun",
                    "--reads-r1", *r1_args,
                    "--reads-r2", *r2_args,
                    "--read-ids", *id_args,
                    "--manifest", str(meta_tsv),
                    "--host-fasta", str(host_fa),
                    "--min-strain-overlap", "200",
                    "--min-strain-similarity", "0.999",
                    "--threads", str(threads),
                    "--state-dir", str(shotgun_state),
                    "--out-abundance", str(batch_out_dir / f"{dgid}_shotgun_abundance.tsv"),
                    "--out-taxonomy", str(bwork / "shotgun_tax.tsv"),
                    "--out-pathways", str(batch_out_dir / f"{dgid}_shotgun_pathways.tsv"),
                    "--out-amr", str(batch_out_dir / f"{dgid}_shotgun_amr.tsv"),
                    "--out-host-depleted-dir", str(clean_fq_dir),
                    "--out-report", str(bwork / "shotgun_report.html"),
                ],
                env=env,
                check=True,
            )
        else:
            log(f"[{dgid}] Step A1: Reusing completed MetaLoop (--mode shotgun) state.")

        # Resolve host-depleted FASTQ pairs and immediately delete raw FASTQs to keep zram disk tiny!
        clean_pairs: dict[str, tuple[Path, Path]] = {}
        for sid in vdf["sample_id"]:
            c1 = sorted(clean_fq_dir.glob(f"*{sid}*R1*.fast*q*.gz"))
            c2 = sorted(clean_fq_dir.glob(f"*{sid}*R2*.fast*q*.gz"))
            if c1 and c2 and c1[0].stat().st_size > 10_000 and c2[0].stat().st_size > 10_000:
                clean_pairs[sid] = (c1[0], c2[0])
            else:
                clean_pairs[sid] = (staged_fqs[sid][0], staged_fqs[sid][1])
        # Unlink raw fastqs that were superseded by host-depleted fastqs
        for sid, (raw1, raw2, _) in staged_fqs.items():
            if clean_pairs[sid][0] != raw1:
                raw1.unlink(missing_ok=True)
                raw2.unlink(missing_ok=True)

        # Quantify SameStr clonal donor->post-FMT vs donor->pre-FMT sharing
        st_pq = shotgun_state / "strain_events_discovery.parquet"
        if not st_pq.is_file():
            st_pq = shotgun_state / "strain_events.parquet"
        donor_post_sh, donor_post_tot = 0, 0
        donor_pre_sh, donor_pre_tot = 0, 0
        if st_pq.is_file():
            st_df = pd.read_parquet(st_pq)
            st_df.to_csv(batch_out_dir / f"{dgid}_samestr_pairs.tsv", sep="\t", index=False)
            role_by_sid = dict(zip(vdf["sample_id"], vdf["sample_role"]))
            for sr in st_df.itertuples(index=False):
                ra = role_by_sid.get(str(sr.sample_a), "")
                rb = role_by_sid.get(str(sr.sample_b), "")
                roles_pair = {ra, rb}
                if roles_pair == {"donor", "post_fmt"}:
                    donor_post_tot += 1
                    donor_post_sh += int(bool(sr.shared))
                elif roles_pair == {"donor", "pre_fmt"}:
                    donor_pre_tot += 1
                    donor_pre_sh += int(bool(sr.shared))

        # 3. Step A2: Pure Ancestral Donor MEGAHIT Assembly -> MetaLoop (--mode mag --binning-strategy both)
        donor_sids = vdf[vdf["sample_role"] == "donor"]["sample_id"].tolist()
        donor_r1_csv = ",".join(str(clean_pairs[s][0]) for s in donor_sids)
        donor_r2_csv = ",".join(str(clean_pairs[s][1]) for s in donor_sids)
        mh_dir = bwork / "donor_megahit"
        megahit_bin = shutil.which("megahit", path=env.get("PATH")) or "/tmp/focaloop_campaign_work/bin/megahit"

        donor_contigs_fa = bwork / f"{dgid}_donor_ancestral.contigs.fasta"
        if not donor_contigs_fa.is_file() or donor_contigs_fa.stat().st_size < 10_000:
            log(f"[{dgid}] Step A2a: Assembling pure ancestral Donor contigs via MEGAHIT ({len(donor_sids)} donor library/libraries)...")
            shutil.rmtree(mh_dir, ignore_errors=True)
            subprocess.run(
                [
                    megahit_bin,
                    "-1", donor_r1_csv,
                    "-2", donor_r2_csv,
                    "-t", str(threads),
                    "--min-contig-len", "1000",
                    "-o", str(mh_dir),
                ],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            shutil.copy2(mh_dir / "final.contigs.fa", donor_contigs_fa)
            shutil.rmtree(mh_dir, ignore_errors=True)
        else:
            log(f"[{dgid}] Step A2a: Reusing completed MEGAHIT Donor assembly.")

        mag_state = bwork / "state_mag"
        mags_dir = bwork / "donor_mags"
        mag_sum_tsv = batch_out_dir / f"{dgid}_mag_summary.tsv"
        clean_r1_all = [str(clean_pairs[s][0]) for s in vdf["sample_id"]]
        clean_r2_all = [str(clean_pairs[s][1]) for s in vdf["sample_id"]]

        if not mag_sum_tsv.is_file() or not mags_dir.is_dir():
            log(f"[{dgid}] Step A2b: Running MetaLoop (--mode mag --binning-strategy both) multi-sample coverage binning on pure Donor contigs...")
            subprocess.run(
                [
                    py_bin, par_cli, "metaloop",
                    "--mode", "mag",
                    "--assemblies", str(donor_contigs_fa),
                    "--assembly-ids", f"UNIT_{dgid}",
                    "--reads-r1", *clean_r1_all,
                    "--reads-r2", *clean_r2_all,
                    "--read-ids", *id_args,
                    "--manifest", str(meta_tsv),
                    "--binning-strategy", "both",
                    "--min-contig-len", "1000",
                    "--min-mag-completeness", "50.0",
                    "--max-mag-contamination", "10.0",
                    "--build-gene-catalog",
                    "--threads", str(threads),
                    "--state-dir", str(mag_state),
                    "--out-abundance", str(batch_out_dir / f"{dgid}_mag_abundance.tsv"),
                    "--out-taxonomy", str(batch_out_dir / f"{dgid}_mag_taxonomy.tsv"),
                    "--out-mag-summary", str(mag_sum_tsv),
                    "--out-gene-catalog", str(bwork / "gene_catalog_95.fna"),
                    "--out-mags-dir", str(mags_dir),
                    "--out-report", str(bwork / "mag_report.html"),
                ],
                env=env,
                check=True,
            )
        else:
            log(f"[{dgid}] Step A2b: Reusing completed MetaLoop (--mode mag) bins.")

        mag_sum_df = pd.read_csv(mag_sum_tsv, sep="\t") if mag_sum_tsv.is_file() and mag_sum_tsv.stat().st_size > 0 else pd.DataFrame()
        if mag_sum_df.empty or not mags_dir.is_dir():
            log(f"[{dgid}] WARNING: 0 refined Donor MAGs >=50% completeness recovered. Recording empty checkpoint.")
            atomic_write_json(
                ckpt_json,
                {
                    "donor_group_id": dgid,
                    "cohort": str(vdf["cohort"].iloc[0]),
                    "disease": str(vdf["disease"].iloc[0]),
                    "n_valid_samples": int(len(vdf)),
                    "donor_mags_total": 0,
                    "engrafted_mag_recipient_pairs": 0,
                    "de_novo_sweeps_count": 0,
                    "total_sweeps_count": 0,
                    "samestr_donor_post_shared_events": donor_post_sh,
                    "samestr_donor_post_comparable_pairs": donor_post_tot,
                    "samestr_donor_pre_shared_events": donor_pre_sh,
                    "samestr_donor_pre_comparable_pairs": donor_pre_tot,
                    "engrafted_orf_sites_by_category": {},
                    "wall_seconds": round(time.monotonic() - t0, 2),
                },
            )
            return

        rep_df = mag_sum_df[mag_sum_df["is_representative"].astype(str).str.lower() == "true"].copy()
        if rep_df.empty:
            rep_df = mag_sum_df.copy()

        # Build unified Donor MAG reference FASTA (`>{mag_id}__{contig}`) & map per-sample MAG mean depths from jgi_depth.tsv
        jgi_files = sorted(mag_state.glob("*.jgi_depth.tsv"))
        jgi_df = pd.read_csv(jgi_files[0], sep="\t").set_index("contigName") if jgi_files else pd.DataFrame()

        mag_ref_fa = bwork / "donor_mags_ref.fasta"
        contig_to_mag: dict[str, str] = {}
        contig_len_map: dict[str, int] = {}
        mag_meta_by_id: dict[str, dict[str, Any]] = {}
        mag_contigs_raw: dict[str, list[str]] = {}

        with open(mag_ref_fa, "w", encoding="utf-8") as fo:
            for mr in rep_df.itertuples(index=False):
                g_key = str(mr.genome)
                safe_m = re.sub(r"[^A-Za-z0-9_.-]+", "_", g_key.replace(":", "_"))
                cand_fa = mags_dir / f"{safe_m}.fasta"
                if not cand_fa.is_file():
                    matches = sorted(mags_dir.glob(f"*{mr.bin_id}.fasta"))
                    if not matches:
                        continue
                    cand_fa = matches[0]
                cdict = read_fasta_dict(cand_fa)
                if not cdict:
                    continue
                mag_id = f"{dgid}_{mr.bin_id}"
                mag_contigs_raw[mag_id] = list(cdict.keys())
                mag_meta_by_id[mag_id] = {
                    "mag_id": mag_id,
                    "completeness": float(mr.completeness),
                    "contamination": float(mr.contamination),
                    "size_bp": int(mr.size),
                    "gtdb_taxonomy": str(getattr(mr, "gtdb_taxonomy", "Unclassified") or "Unclassified"),
                }
                for raw_cid, seq in cdict.items():
                    pref_cid = f"{mag_id}__{raw_cid}"
                    contig_to_mag[pref_cid] = mag_id
                    contig_len_map[pref_cid] = len(seq)
                    fo.write(f">{pref_cid}\n{seq}\n")

        # Determine engrafted (MAG, recipient) pairs from length-weighted contig depths in jgi_depth.tsv
        engrafted_pairs: list[dict[str, Any]] = []
        engrafted_pair_set: set[tuple[str, str]] = set()  # (subject_id, mag_id)
        for mag_id, raw_cids in mag_contigs_raw.items():
            present_cids = [c for c in raw_cids if not jgi_df.empty and c in jgi_df.index]
            if not present_cids:
                continue
            sub_jgi = jgi_df.loc[present_cids]
            lens = sub_jgi["contigLen"].to_numpy(dtype=float)
            tot_l = max(1.0, float(lens.sum()))

            def _mag_depth_for_sids(sids: list[str]) -> float:
                vals = []
                for s in sids:
                    col = f"{s}.bam"
                    if col in sub_jgi.columns:
                        # MetaLoop splits 90% discovery in jgi_depth.tsv, scale by 1/0.90 for true sample depth
                        d_val = float(np.sum(sub_jgi[col].to_numpy(dtype=float) * lens) / tot_l) / 0.90
                        vals.append(d_val)
                return max(vals) if vals else 0.0

            d_depth = _mag_depth_for_sids(donor_sids)
            if d_depth < 3.0:
                continue

            for sbj, sg in vdf[vdf["sample_role"] != "donor"].groupby("subject_id"):
                pre_sids = sg[sg["sample_role"] == "pre_fmt"]["sample_id"].tolist()
                post_sids = sg[sg["sample_role"] == "post_fmt"]["sample_id"].tolist()
                pre_depth = _mag_depth_for_sids(pre_sids)
                post_depth = _mag_depth_for_sids(post_sids)
                # Engrafted in recipient: >= 5.0x depth in at least one post-FMT timepoint
                if post_depth >= 5.0:
                    engrafted_pair_set.add((str(sbj), mag_id))
                    engrafted_pairs.append(
                        {
                            "donor_group_id": dgid,
                            "cohort": str(sg["cohort"].iloc[0]),
                            "disease": str(sg["disease"].iloc[0]),
                            "inflammation_class": str(sg["inflammation_class"].iloc[0]),
                            "subject_id": str(sbj),
                            "clinical_response": str(sg["clinical_response"].iloc[0]),
                            "mag_id": mag_id,
                            "gtdb_taxonomy": mag_meta_by_id[mag_id]["gtdb_taxonomy"],
                            "mag_completeness": mag_meta_by_id[mag_id]["completeness"],
                            "mag_contamination": mag_meta_by_id[mag_id]["contamination"],
                            "mag_size_bp": mag_meta_by_id[mag_id]["size_bp"],
                            "donor_depth_x": round(d_depth, 2),
                            "pre_fmt_depth_x": round(pre_depth, 2),
                            "max_post_fmt_depth_x": round(post_depth, 2),
                            "colonization_mode": "de_novo_engraftment" if pre_depth < 1.5 else "conspecific_or_boosted",
                        }
                    )

        eng_df = pd.DataFrame(engrafted_pairs)
        log(f"[{dgid}] Recovered {len(mag_meta_by_id)} representative Donor MAGs and {len(eng_df)} post-FMT covered (MAG, recipient) pairs.")

        # Predict Pyrodigal ORFs & run 33-Pfam + 124-SCG + AMR/VFDB functional annotation
        log(f"[{dgid}] Predicting Pyrodigal CDSs and running pyhmmer Pfam-A + 124-SCG functional annotation...")
        orf_df, orfs_by_chrom = predict_and_annotate_mag_orfs(
            mag_ref_fa, contig_to_mag, pfam_hmm_gz, pfam_meta, focaloop_repo, bwork / "orf_annot", threads=threads
        )
        if not orf_df.empty:
            orf_df.drop(columns=["nt_seq", "aa_seq"]).to_csv(batch_out_dir / f"{dgid}_mag_orfs.tsv", sep="\t", index=False)

        # 4. Step B: VariationLoop (--ploidy haploid --min-wsaf 0.08) across Donor + Pre-FMT + Post-FMT!
        var_state = bwork / "state_varloop"
        var_tsv = bwork / "varloop_variants.tsv"
        if not var_tsv.is_file() or not (var_state / "site_nocalls.parquet").is_file():
            log(f"[{dgid}] Step B: Streaming {len(vdf)} libraries into VariationLoop (--ploidy haploid --min-wsaf 0.08)...")
            subprocess.run(
                [
                    py_bin, "-m", "focaloop.cli", "variationloop",
                    "--ploidy", "haploid",
                    "--min-wsaf", "0.08",
                    "--no-host-depletion",
                    "--logan-mode", "off",
                    "--mapper", "minimap2",
                    "--ref-fasta", str(mag_ref_fa),
                    "--reads-r1", *clean_r1_all,
                    "--reads-r2", *clean_r2_all,
                    "--read-ids", *id_args,
                    "--threads", str(threads),
                    "--state-dir", str(var_state),
                    "--out-variants", str(var_tsv),
                    "--out-report", str(bwork / "varloop_report.html"),
                ],
                env=env,
                check=True,
            )
        else:
            log(f"[{dgid}] Step B: Reusing completed VariationLoop haploid calls.")

        vcalls = pd.read_csv(var_tsv, sep="\t") if var_tsv.is_file() and var_tsv.stat().st_size > 0 else pd.DataFrame()
        nocalls_pq = var_state / "site_nocalls.parquet"
        nocall_set: set[tuple[str, int, str]] = set()
        if nocalls_pq.is_file():
            nc_df = pd.read_parquet(nocalls_pq)
            nocall_set = set(zip(nc_df["chrom"].astype(str), nc_df["pos"].astype(int), nc_df["sample_id"].astype(str)))

        sweeps_out: list[dict[str, Any]] = []
        donor_called: set[tuple[str, int, str]] = set()
        if not vcalls.empty and not eng_df.empty:
            vcalls["pos"] = pd.to_numeric(vcalls["pos"], errors="coerce").fillna(0).astype(int)
            vcalls["dp"] = pd.to_numeric(vcalls["dp"], errors="coerce").fillna(0.0)
            vcalls["wsaf"] = pd.to_numeric(vcalls["wsaf"], errors="coerce").fillna(0.0)
            vcalls["mag_id"] = vcalls["chrom"].map(lambda c: contig_to_mag.get(str(c), str(c).split("__")[0]))

            meta_by_sid = vdf.set_index("sample_id").to_dict(orient="index")
            post_sids_set = set(vdf[vdf["sample_role"] == "post_fmt"]["sample_id"])

            # Candidate post-FMT variants: dp >= 10, wsaf >= 0.15, on an engrafted (subject_id, mag_id) pair
            cand_post = vcalls[
                (vcalls["sample_id"].isin(post_sids_set))
                & (vcalls["dp"] >= 10.0)
                & (vcalls["wsaf"] >= 0.15)
            ].copy()
            cand_post["subject_id"] = cand_post["sample_id"].map(lambda s: str(meta_by_sid[s]["subject_id"]))
            cand_post = cand_post[
                [
                    (str(sbj), str(mid)) in engrafted_pair_set
                    for sbj, mid in zip(cand_post["subject_id"], cand_post["mag_id"])
                ]
            ].copy()

            # Build O(1) lookup maps for Donor calls, Pre-FMT calls, and all Post-FMT calls (>=0.08 WSAF)
            vcalls["subject_id"] = vcalls["sample_id"].map(lambda s: str(meta_by_sid[s]["subject_id"]))
            vcalls["sample_role"] = vcalls["sample_id"].map(lambda s: str(meta_by_sid[s]["sample_role"]))
            vcalls["days"] = vcalls["sample_id"].map(lambda s: int(meta_by_sid[s]["days_post_fmt"]))

            donor_called = set(
                zip(
                    vcalls[vcalls["sample_role"] == "donor"]["chrom"].astype(str),
                    vcalls[vcalls["sample_role"] == "donor"]["pos"].astype(int),
                    vcalls[vcalls["sample_role"] == "donor"]["alt"].astype(str),
                )
            )
            pre_max_wsaf_map: dict[tuple[str, str, int, str], float] = {}
            for r_pre in vcalls[vcalls["sample_role"] == "pre_fmt"].itertuples(index=False):
                k_pre = (str(r_pre.subject_id), str(r_pre.chrom), int(r_pre.pos), str(r_pre.alt))
                w_pre = float(r_pre.wsaf)
                if w_pre > pre_max_wsaf_map.get(k_pre, 0.0):
                    pre_max_wsaf_map[k_pre] = w_pre

            post_traj_map: dict[tuple[str, str, int, str], list[tuple[int, float, float]]] = {}
            for r_po in vcalls[vcalls["sample_role"] == "post_fmt"].itertuples(index=False):
                k_po = (str(r_po.subject_id), str(r_po.chrom), int(r_po.pos), str(r_po.alt))
                post_traj_map.setdefault(k_po, []).append((int(r_po.days), float(r_po.wsaf), float(r_po.dp)))

            cand_post = cand_post[
                [
                    ((str(c), int(p), str(a)) not in donor_called)
                    and (pre_max_wsaf_map.get((str(sbj), str(c), int(p), str(a)), 0.0) < 0.02)
                    for sbj, c, p, a in zip(
                        cand_post["subject_id"], cand_post["chrom"], cand_post["pos"], cand_post["alt"]
                    )
                ]
            ]

            if not cand_post.empty:
                # Exact 4-base C99 pileup check across Donor & Pre-FMT samples on candidate contigs so even 2%..8% standing variants are caught!
                target_sites: dict[str, set[int]] = {}
                for ch_s, pos_i, ref_r, alt_r in zip(
                    cand_post["chrom"].astype(str),
                    cand_post["pos"].astype(int),
                    cand_post["ref"].astype(str),
                    cand_post["alt"].astype(str),
                ):
                    rs_u, as_u = ref_r.upper(), alt_r.upper()
                    if len(rs_u) == len(as_u) and len(rs_u) >= 1:
                        for off_k in range(len(rs_u)):
                            if rs_u[off_k] != as_u[off_k]:
                                target_sites.setdefault(ch_s, set()).add(pos_i + off_k)
                    else:
                        target_sites.setdefault(ch_s, set()).add(pos_i)

                baseline_sids = vdf[vdf["sample_role"].isin(["donor", "pre_fmt"])]["sample_id"].tolist()
                baseline_fq_map = {s: clean_pairs[s] for s in baseline_sids}
                pile_counts = query_exact_4base_pileup_on_sites(
                    mag_ref_fa, baseline_fq_map, target_sites, focaloop_repo, bwork / "pile_verify", env, threads=threads
                )

                base_idx_map = {"A": 0, "C": 1, "G": 2, "T": 3}
                pre_sids_by_sbj = {
                    str(sbj): sg[sg["sample_role"] == "pre_fmt"]["sample_id"].tolist()
                    for sbj, sg in vdf.groupby("subject_id")
                }
                eng_lookup = {(r["subject_id"], r["mag_id"]): r for r in engrafted_pairs}

                # Group candidate post-FMT calls by (subject_id, mag_id, chrom, pos, ref, alt, kind) across longitudinal timepoints
                for (sbj, mag_id, ch, pos1, ref_a, alt_a, kind_s), grp in cand_post.groupby(
                    ["subject_id", "mag_id", "chrom", "pos", "ref", "alt", "kind"], sort=False
                ):
                    pos_i = int(pos1)
                    ref_s = str(ref_a).upper()
                    alt_s = str(alt_a).upper()
                    is_sub = (
                        len(ref_s) == len(alt_s)
                        and len(ref_s) >= 1
                        and any(ref_s[k] != alt_s[k] for k in range(len(ref_s)))
                        and all(alt_s[k] in base_idx_map for k in range(len(ref_s)) if ref_s[k] != alt_s[k])
                    )
                    eff_kind = "MNP" if (len(ref_s) == len(alt_s) and len(ref_s) > 1) else ("SNV" if len(ref_s) == 1 and len(alt_s) == 1 else "INDEL")

                    # Verify Donor < 2% WSAF & depth >= 8x across every substituted nucleotide (SNV or MNP)
                    if is_sub:
                        sub_offs = [k for k in range(len(ref_s)) if ref_s[k] != alt_s[k]]
                        d_tots_sub: list[int] = []
                        d_wsafs_sub: list[float] = []
                        donor_fail = False
                        for off_k in sub_offs:
                            ai = base_idx_map[alt_s[off_k]]
                            dt_k, da_k = 0, 0
                            for ds in donor_sids:
                                c4 = pile_counts.get((ds, str(ch), pos_i + off_k), (0, 0, 0, 0))
                                dt_k += sum(c4)
                                da_k += c4[ai]
                            if dt_k < 8 or (da_k / float(dt_k)) >= 0.02:
                                donor_fail = True
                                break
                            d_tots_sub.append(dt_k)
                            d_wsafs_sub.append(da_k / float(dt_k))
                        if donor_fail:
                            continue
                        d_tot = min(d_tots_sub)
                        donor_wsaf = max(d_wsafs_sub)
                    else:
                        # True length-changing Indel: ensure Donor covered (not in site_nocalls) and not called in Donor
                        if all((str(ch), pos_i, ds) in nocall_set for ds in donor_sids):
                            continue
                        d_tot = int(round(eng_lookup[(str(sbj), str(mag_id))]["donor_depth_x"]))
                        if d_tot < 8:
                            continue
                        donor_wsaf = 0.0

                    # Verify Recipient Pre-FMT < 2% WSAF
                    pre_sids = pre_sids_by_sbj.get(str(sbj), [])
                    if pre_max_wsaf_map.get((str(sbj), str(ch), pos_i, str(alt_a)), 0.0) >= 0.02:
                        continue

                    pre_tot, pre_wsaf = 0, 0.0
                    if is_sub:
                        sub_offs = [k for k in range(len(ref_s)) if ref_s[k] != alt_s[k]]
                        pre_fail = False
                        pre_tots_sub: list[int] = []
                        pre_wsafs_sub: list[float] = []
                        for off_k in sub_offs:
                            ai = base_idx_map[alt_s[off_k]]
                            pt_k, pa_k = 0, 0
                            for ps in pre_sids:
                                c4 = pile_counts.get((ps, str(ch), pos_i + off_k), (0, 0, 0, 0))
                                pt_k += sum(c4)
                                pa_k += c4[ai]
                            if pt_k >= 3 and (pa_k / float(pt_k)) >= 0.02:
                                pre_fail = True
                                break
                            if pt_k < 3 and pa_k >= 1:
                                pre_fail = True
                                break
                            pre_tots_sub.append(pt_k)
                            pre_wsafs_sub.append((pa_k / float(pt_k)) if pt_k >= 3 else 0.0)
                        if pre_fail:
                            continue
                        pre_tot = max(pre_tots_sub) if pre_tots_sub else 0
                        pre_wsaf = max(pre_wsafs_sub) if pre_wsafs_sub else 0.0

                    # Longitudinal post-FMT trajectory & max WSAF shift >= +0.15 (O(1) lookup!)
                    traj_pts = sorted(post_traj_map.get((str(sbj), str(ch), pos_i, str(alt_a)), []), key=lambda t: t[0])
                    max_row = grp.sort_values(["wsaf", "dp"], ascending=[False, False]).iloc[0]
                    max_wsaf = float(max_row["wsaf"])
                    max_dp = float(max_row["dp"])
                    peak_day = int(meta_by_sid[str(max_row["sample_id"])]["days_post_fmt"])
                    wsaf_shift = max_wsaf - max(donor_wsaf, pre_wsaf)
                    if wsaf_shift < 0.15 or max_dp < 10.0:
                        continue

                    traj_str = ";".join(f"d{d_v}:{w_v:.3f}({int(round(dp_v))}x)" for d_v, w_v, dp_v in traj_pts)
                    eff_info = classify_variant_coding_effect(str(ch), pos_i, ref_s, alt_s, eff_kind, orfs_by_chrom)
                    ep_info = eng_lookup[(str(sbj), str(mag_id))]

                    sweeps_out.append(
                        {
                            "donor_group_id": dgid,
                            "cohort": ep_info["cohort"],
                            "disease": ep_info["disease"],
                            "inflammation_class": ep_info["inflammation_class"],
                            "donor_id": str(vdf["donor_id"].iloc[0]),
                            "subject_id": str(sbj),
                            "clinical_response": ep_info["clinical_response"],
                            "mag_id": str(mag_id),
                            "gtdb_taxonomy": ep_info["gtdb_taxonomy"],
                            "colonization_mode": ep_info["colonization_mode"],
                            "chrom": str(ch),
                            "pos": pos_i,
                            "ref": ref_s,
                            "alt": alt_s,
                            "kind": eff_kind,
                            "donor_dp": d_tot,
                            "donor_wsaf": round(donor_wsaf, 5),
                            "pre_fmt_dp": pre_tot,
                            "pre_fmt_wsaf": round(pre_wsaf, 5),
                            "peak_post_day": peak_day,
                            "max_post_dp": int(round(max_dp)),
                            "max_post_wsaf": round(max_wsaf, 4),
                            "wsaf_shift": round(wsaf_shift, 4),
                            "n_post_timepoints_detected": len(traj_pts),
                            "post_trajectory": traj_str,
                            "consequence": eff_info["consequence"],
                            "ns_class": eff_info["ns_class"],
                            "aa_change": eff_info["aa_change"],
                            "orf_id": eff_info["orf_id"],
                            "func_category": eff_info["func_category"],
                            "func_label": eff_info["func_label"],
                            "pfam_id": eff_info["pfam_id"],
                            "ortholog_cluster": eff_info["ortholog_cluster"],
                            "event_class": "de_novo_mutation",
                        }
                    )

        sw_df = pd.DataFrame(sweeps_out)
        if not sw_df.empty:
            # 1. Separate isolated point mutations/indels from localized HGT/micro-recombination tracts:
            #    - > 2 substituted bases/events within +-1,000 bp (catches >=3-bp MNP micro-conversions & tight SNP clusters)
            #    - >= 4 sweep events within +-5,000 bp
            #    - >= 3 sweep events on a contig with > 0.5 events/kb (< 99.95% contig identity)
            sw_df = sw_df.sort_values(["subject_id", "chrom", "pos"]).reset_index(drop=True)
            ev_classes = ["de_novo_mutation"] * len(sw_df)
            for (_, ch_k), g_ctg in sw_df.groupby(["subject_id", "chrom"], sort=False):
                pos_arr = g_ctg["pos"].to_numpy(dtype=np.int64)
                weights = np.array(
                    [
                        sum(1 for a, b in zip(str(r_s), str(a_s)) if a != b)
                        if len(str(r_s)) == len(str(a_s))
                        else 1
                        for r_s, a_s in zip(g_ctg["ref"], g_ctg["alt"])
                    ],
                    dtype=np.int64,
                )
                csum = np.concatenate(([0], np.cumsum(weights)))
                lo1 = np.searchsorted(pos_arr, pos_arr - 1000, side="left")
                hi1 = np.searchsorted(pos_arr, pos_arr + 1000, side="right")
                w_1kb = csum[hi1] - csum[lo1]
                lo5 = np.searchsorted(pos_arr, pos_arr - 5000, side="left")
                hi5 = np.searchsorted(pos_arr, pos_arr + 5000, side="right")
                cnt_5kb = hi5 - lo5
                ctg_len = max(1000, contig_len_map.get(str(ch_k), 5000))
                ctg_dense = len(g_ctg) >= 3 and (len(g_ctg) / float(ctg_len)) > 0.0005
                for r_idx, w1, c5 in zip(g_ctg.index, w_1kb, cnt_5kb):
                    if int(w1) > 2 or int(c5) >= 4 or ctg_dense:
                        ev_classes[int(r_idx)] = "recombination_or_conspecific_tract"
            sw_df["event_class"] = ev_classes

        # 2. Clonal Donor Backbone Gate per (subject_id, mag_id):
        #    Distinguish genuine SameStr clonal Donor engraftment (>=80% clean clonal MAG backbone & <=20 isolated sweeps/Mb
        #    & FMT expansion over pre-FMT baseline) from preexisting resident strains or divergent conspecific cross-mapping!
        clonal_pair_set: set[tuple[str, str]] = set()
        if not eng_df.empty:
            # Count all non-donor post-FMT variant sites (dp>=8, wsaf>=0.15) per (subject_id, chrom) from VariationLoop calls
            nondonor_ctg_counts: dict[tuple[str, str], int] = {}
            if not vcalls.empty:
                nd_post = vcalls[
                    (vcalls["sample_role"] == "post_fmt")
                    & (vcalls["dp"] >= 8.0)
                    & (vcalls["wsaf"] >= 0.15)
                ]
                seen_nd: set[tuple[str, str, int]] = set()
                for r_nd in nd_post.itertuples(index=False):
                    if (str(r_nd.chrom), int(r_nd.pos), str(r_nd.alt)) in donor_called:
                        continue
                    k3 = (str(r_nd.subject_id), str(r_nd.chrom), int(r_nd.pos))
                    if k3 not in seen_nd:
                        seen_nd.add(k3)
                        k2 = (str(r_nd.subject_id), str(r_nd.chrom))
                        nondonor_ctg_counts[k2] = nondonor_ctg_counts.get(k2, 0) + 1

            iso_counts_by_pair: dict[tuple[str, str], int] = {}
            if not sw_df.empty:
                iso_counts_by_pair = (
                    sw_df[sw_df["event_class"] == "de_novo_mutation"]
                    .groupby(["subject_id", "mag_id"])
                    .size()
                    .to_dict()
                )

            statuses: list[str] = []
            clean_fracs: list[float] = []
            iso_per_mbs: list[float] = []
            for er in eng_df.itertuples(index=False):
                sbj_s = str(er.subject_id)
                mid_s = str(er.mag_id)
                pre_x = float(er.pre_fmt_depth_x)
                post_x = float(er.max_post_fmt_depth_x)
                size_bp = max(1, int(er.mag_size_bp))

                clean_bp = 0
                tot_bp_m = 0
                for raw_cid in mag_contigs_raw.get(mid_s, []):
                    pref_cid = f"{mid_s}__{raw_cid}"
                    clen = contig_len_map.get(pref_cid, 0)
                    tot_bp_m += clen
                    nd_cnt = nondonor_ctg_counts.get((sbj_s, pref_cid), 0)
                    if nd_cnt <= 2 and (nd_cnt / max(1000.0, float(clen))) <= 0.0005:
                        clean_bp += clen
                c_frac = clean_bp / float(max(1, tot_bp_m))
                iso_n = iso_counts_by_pair.get((sbj_s, mid_s), 0)
                iso_mb = 1e6 * iso_n / float(size_bp)

                if pre_x >= 2.0 and post_x < 3.0 * pre_x:
                    st_label = "preexisting_resident"
                elif c_frac >= 0.80 and iso_mb <= 20.0:
                    st_label = "clonal_donor_engraftment"
                    clonal_pair_set.add((sbj_s, mid_s))
                else:
                    st_label = "conspecific_nonclonal"
                statuses.append(st_label)
                clean_fracs.append(round(c_frac, 4))
                iso_per_mbs.append(round(iso_mb, 3))

            eng_df["clonal_backbone_frac"] = clean_fracs
            eng_df["isolated_sweeps_per_mb"] = iso_per_mbs
            eng_df["engraftment_status"] = statuses

        eng_df.to_csv(batch_out_dir / f"{dgid}_engrafted_mags.tsv", sep="\t", index=False)

        # Relabel sweeps occurring on non-clonal / resident MAG-recipient pairs so conspecific divergence never pollutes de_novo_mutation!
        if not sw_df.empty:
            status_lookup = {
                (str(r.subject_id), str(r.mag_id)): str(r.engraftment_status)
                for r in eng_df.itertuples(index=False)
            }
            sw_df["engraftment_status"] = [
                status_lookup.get((str(s), str(m)), "conspecific_nonclonal")
                for s, m in zip(sw_df["subject_id"], sw_df["mag_id"])
            ]
            sw_df.loc[sw_df["engraftment_status"] != "clonal_donor_engraftment", "event_class"] = "conspecific_strain_divergence"

        # Compute callable L_N / L_S exposure strictly across verified clonal_donor_engraftment (MAG, recipient) pairs!
        clonal_eng_df = eng_df[eng_df["engraftment_status"] == "clonal_donor_engraftment"] if not eng_df.empty else pd.DataFrame()
        eng_orf_exposure: dict[str, dict[str, float]] = {}
        if not orf_df.empty and not clonal_eng_df.empty:
            pair_counts_by_mag = clonal_eng_df.groupby("mag_id").size().to_dict()
            for mag_id, n_rec in pair_counts_by_mag.items():
                sub_o = orf_df[orf_df["mag_id"] == mag_id]
                for cat, cg in sub_o.groupby("func_category"):
                    slot = eng_orf_exposure.setdefault(str(cat), {"l_n": 0.0, "l_s": 0.0, "cds_bp": 0.0})
                    slot["l_n"] += float(cg["l_n_sites"].sum()) * n_rec
                    slot["l_s"] += float(cg["l_s_sites"].sum()) * n_rec
                    slot["cds_bp"] += float(cg["nt_len"].sum()) * n_rec

        sw_df.to_csv(batch_out_dir / f"{dgid}_sweeps.tsv", sep="\t", index=False)
        n_denovo = int((sw_df["event_class"] == "de_novo_mutation").sum()) if not sw_df.empty else 0
        n_clonal_pairs = int(len(clonal_eng_df))
        wall_s = round(time.monotonic() - t0, 2)

        ckpt_doc = {
            "donor_group_id": dgid,
            "cohort": str(vdf["cohort"].iloc[0]),
            "disease": str(vdf["disease"].iloc[0]),
            "n_valid_samples": int(len(vdf)),
            "donor_mags_total": int(len(mag_meta_by_id)),
            "covered_mag_recipient_pairs": int(len(eng_df)),
            "engrafted_mag_recipient_pairs": n_clonal_pairs,
            "de_novo_sweeps_count": n_denovo,
            "total_sweeps_count": int(len(sw_df)),
            "samestr_donor_post_shared_events": donor_post_sh,
            "samestr_donor_post_comparable_pairs": donor_post_tot,
            "samestr_donor_pre_shared_events": donor_pre_sh,
            "samestr_donor_pre_comparable_pairs": donor_pre_tot,
            "engrafted_orf_sites_by_category": eng_orf_exposure,
            "wall_seconds": wall_s,
        }
        atomic_write_json(ckpt_json, ckpt_doc)
        log(
            f"[{dgid}] COMPLETED in {wall_s}s: {len(mag_meta_by_id)} Donor MAGs, "
            f"{n_clonal_pairs}/{len(eng_df)} clonal Donor-engrafted pairs, {n_denovo} clonal de novo sweeps ({len(sw_df)} total variants)."
        )
    finally:
        # Strictly wipe batch work_dir (raw FASTQs, host-depleted FASTQs, assemblies, state dirs) so zram stays < 20%!
        shutil.rmtree(bwork, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, help="Verified syn2_fmt_verified_manifest.tsv")
    ap.add_argument("--pfam-hmm", required=True, help="Official Pfam-A HMM panel (.hmm.gz)")
    ap.add_argument("--pfam-meta", required=True, help="JSON mapping Pfam IDs/names to categories")
    ap.add_argument("--work-root", default="/mnt/local_tmp_t3/syn2_fmt/work")
    ap.add_argument("--refs-dir", default="/mnt/local_tmp_t3/syn2_fmt/refs")
    ap.add_argument("--out-dir", default="/tmp/focaloop_campaign_work/results")
    ap.add_argument("--focaloop-repo", default="/mnt/vgp_inputs/stream_overlay/src/focaloop")
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--max-reads-per-sample", type=int, default=8_000_000)
    ap.add_argument("--canary", action="store_true", help="Run 1-triad end-to-end canary check only")
    ap.add_argument("--only-groups", nargs="*", help="Optional subset of donor_group_id batches to run")
    args = ap.parse_args()

    work_root = Path(args.work_root).resolve()
    refs_dir = Path(args.refs_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    tmp_dir = work_root.parent / "tmp"
    native_cache_dir = refs_dir / "native_cache"
    numba_cache_dir = refs_dir / "numba_cache"
    for d in (work_root, refs_dir, out_dir, tmp_dir, native_cache_dir, numba_cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    import tempfile
    os.environ["TMPDIR"] = str(tmp_dir)
    os.environ["FOCALOOP_NATIVE_CACHE_DIR"] = str(native_cache_dir)
    os.environ["FOCALOOP_DB_CACHE_DIR"] = str(refs_dir / "focaloop_db_cache")
    os.environ["NUMBA_CACHE_DIR"] = str(numba_cache_dir)
    tempfile.tempdir = str(tmp_dir)

    env = os.environ.copy()
    env["PATH"] = f"/tmp/focaloop_campaign_work/bin:/mnt/vgp_inputs/stream_overlay/bin:/mnt/vgp_inputs/env/bin:{env.get('PATH', '')}"
    env["PYTHONPATH"] = f"{args.focaloop_repo}:{env.get('PYTHONPATH', '')}"
    env["TMPDIR"] = str(tmp_dir)
    env["FOCALOOP_NATIVE_CACHE_DIR"] = str(native_cache_dir)
    env["FOCALOOP_DB_CACHE_DIR"] = str(refs_dir / "focaloop_db_cache")
    env["NUMBA_CACHE_DIR"] = str(numba_cache_dir)
    env["FOCALOOP_PORTABLE_ISA"] = "1"
    py_bin = "/tmp/focaloop_campaign_work/bin/python3"

    manifest_df = pd.read_csv(args.manifest, sep="\t")
    pfam_meta = json.loads(Path(args.pfam_meta).read_text(encoding="utf-8"))
    pfam_hmm_gz = Path(args.pfam_hmm).resolve()
    focaloop_repo = Path(args.focaloop_repo).resolve()

    if args.canary:
        first_grp = str(manifest_df.sort_values("batch_order")["donor_group_id"].iloc[0])
        target_df = manifest_df[manifest_df["donor_group_id"] == first_grp].copy()
        log(f"CANARY MODE: executing 1 complete Donor + Pre-FMT + Post-FMT triad ({first_grp}, {len(target_df)} runs)...")
    elif args.only_groups:
        target_df = manifest_df[manifest_df["donor_group_id"].isin(args.only_groups)].copy()
    else:
        target_df = manifest_df.copy()

    quarantined_path = out_dir / "quarantined_runs.json"
    quarantined: dict[str, str] = (
        json.loads(quarantined_path.read_text(encoding="utf-8")) if quarantined_path.is_file() else {}
    )

    started_t0 = time.monotonic()
    ordered_groups = list(dict.fromkeys(target_df.sort_values("batch_order")["donor_group_id"].tolist()))
    failed_batches: dict[str, str] = {}

    for idx_g, dgid in enumerate(ordered_groups, 1):
        gdf = target_df[target_df["donor_group_id"] == dgid].copy()
        log(f"=== Batch {idx_g}/{len(ordered_groups)}: {dgid} ({len(gdf)} runs) ===")
        try:
            run_one_donor_group(
                dgid=dgid,
                gdf=gdf,
                work_root=work_root,
                out_dir=out_dir,
                refs_dir=refs_dir,
                pfam_hmm_gz=pfam_hmm_gz,
                pfam_meta=pfam_meta,
                focaloop_repo=focaloop_repo,
                py_bin=py_bin,
                env=env,
                threads=args.threads,
                max_reads_per_sample=args.max_reads_per_sample,
                quarantined=quarantined,
            )
        except Exception as exc:
            failed_batches[dgid] = f"{type(exc).__name__}: {exc}"
            log(f"ERROR in batch {dgid}: {failed_batches[dgid]}")
            if args.canary:
                raise
        finally:
            atomic_write_json(quarantined_path, quarantined)
            prog = aggregate_live_campaign_results(
                out_dir=out_dir,
                manifest_df=target_df if args.canary else manifest_df,
                quarantined=quarantined,
                started_t0=started_t0,
            )
            if failed_batches:
                prog["failed_batches"] = failed_batches
                atomic_write_json(out_dir / "syn2_progress.json", prog)

    log(f"ALL {len(ordered_groups)} TARGET BATCHES PROCESSED! Failed batches: {len(failed_batches)}")
    if failed_batches:
        sys.exit(2)


if __name__ == "__main__":
    main()
