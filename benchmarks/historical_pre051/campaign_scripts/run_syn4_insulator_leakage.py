#!/usr/bin/env python3
"""Synthesis 4 (focaloops-4 Stage A): 3D Insulator Collapse -> Cryptic Read-Through, Cross-Boundary Splicing & Transposon Awakening.

Integrates ChromatinLoop (2 kb / 5 kb ICE-balanced 3D Hi-C + 1D insulator & H3K27me3 ChIP-seq),
ExpressionLoop (canonical mRNA differential expression), and a zero-BAM streaming Boundary-Leakage &
Transposable-Element Quantification Module (minimap2 -ax splice piped line-by-line in memory, 0 B BAMs)
across invertebrate (Drosophila S2 & BG3 Beaf-32, M1BP, Chro, Pzg, dCTCF, Cp190 perturbations on dm6)
and mammalian acute auxin-degron cohorts (Nora et al. Cell 2017 mESC CTCF-AID on GRCm39 and
Rao et al. Cell 2017 human HCT-116 RAD21-mAC on GRCh38).

At every TAD boundary (comparing collapsed top-quartile Delta-insulation loss vs intact bottom-quartile
boundaries), quantifies four cryptic transcriptional phenotypes:
  1. Inter-genic downstream read-through ratio (5 kb downstream of TES across former TAD borders)
  2. Cross-boundary chimeric splice junctions & paired-end exon bridges linking distinct genes across TAD borders
  3. Divergent antisense / upstream promoter spillover (+-2 kb opposite-strand & upstream intergenic transcription)
  4. Per-family Transposable Element / Repeat awakening (<=25 kb from eroded insulator + H3K27me3 borders)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from scipy import stats as sp_stats


# Pin IPv4 to avoid broken IPv6 timeouts against NCBI/ENA mirrors
_ORIG_GETADDRINFO = socket.getaddrinfo
socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _ORIG_GETADDRINFO(h, p, socket.AF_INET, t, pr, fl)

GENOME_REFS: dict[str, dict[str, Any]] = {
    "dm6": {
        "fna_url": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/215/GCF_000001215.4_Release_6_plus_ISO1_MT/GCF_000001215.4_Release_6_plus_ISO1_MT_genomic.fna.gz",
        "gtf_url": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/215/GCF_000001215.4_Release_6_plus_ISO1_MT/GCF_000001215.4_Release_6_plus_ISO1_MT_genomic.gtf.gz",
        "rm_url": "https://hgdownload.soe.ucsc.edu/goldenPath/dm6/database/rmsk.txt.gz",
        "rm_format": "ucsc_rmsk",
        "hic_bin_bp": 2000,
        "hic_win_bins": 8,
        "ucsc_to_refseq": {
            "chrX": "NC_004354.4",
            "chr2L": "NT_033779.5",
            "chr2R": "NT_033778.4",
            "chr3L": "NT_037436.4",
            "chr3R": "NT_033777.3",
            "chr4": "NC_004353.4",
        },
        "major_chroms": {"NC_004354.4", "NT_033779.5", "NT_033778.4", "NT_037436.4", "NT_033777.3", "NC_004353.4"},
    },
    "GRCm39": {
        "fna_url": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/635/GCF_000001635.27_GRCm39/GCF_000001635.27_GRCm39_genomic.fna.gz",
        "gtf_url": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/635/GCF_000001635.27_GRCm39/GCF_000001635.27_GRCm39_genomic.gtf.gz",
        "rm_url": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/635/GCF_000001635.27_GRCm39/GCF_000001635.27_GRCm39_rm.out.gz",
        "rm_format": "ncbi_rmout",
        "hic_bin_bp": 5000,
        "hic_win_bins": 10,
        "ucsc_to_refseq": {},
        "major_chroms": None,  # auto-populated from NC_ chromosomes
    },
    "GRCh38": {
        "fna_url": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GCF_000001405.40_GRCh38.p14/GCF_000001405.40_GRCh38.p14_genomic.fna.gz",
        "gtf_url": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GCF_000001405.40_GRCh38.p14/GCF_000001405.40_GRCh38.p14_genomic.gtf.gz",
        "rm_url": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GCF_000001405.40_GRCh38.p14/GCF_000001405.40_GRCh38.p14_rm.out.gz",
        "rm_format": "ncbi_rmout",
        "hic_bin_bp": 5000,
        "hic_win_bins": 10,
        "ucsc_to_refseq": {},
        "major_chroms": None,
    },
}

_CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [SYN4] {msg}", flush=True)


def _resolve_runtime_env(work_dir: Path, focaloop_repo: Path) -> tuple[dict[str, str], str]:
    tmp_dir = work_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    prebuilt_nc = Path("/tmp/focaloop_campaign_work")
    native_cache = prebuilt_nc if prebuilt_nc.is_dir() else (work_dir / "native_cache")
    native_cache.mkdir(parents=True, exist_ok=True)
    os.chmod(native_cache, 0o700)

    env = os.environ.copy()
    extra_bins = [
        "/tmp/focaloop_campaign_work",
        "/tmp/focaloop_campaign_work/bin",
        "/mnt/vgp_inputs/stream_overlay/bin",
        "/mnt/vgp_inputs/env/bin",
        "/mnt/vgp_inputs/sra_env/bin",
        "/tmp/focaloop_campaign_work/panexpr_env/bin",
    ]
    existing_bins = [p for p in extra_bins if Path(p).is_dir()]
    env["PATH"] = ":".join(existing_bins + [env.get("PATH", "")])
    env["PYTHONPATH"] = f"{focaloop_repo}:{env.get('PYTHONPATH', '')}"
    env["TMPDIR"] = str(tmp_dir)
    env["FOCALOOP_NATIVE_CACHE"] = str(native_cache)
    env["FOCALOOP_BIN_CACHE"] = str(native_cache)
    env["FOCALOOP_PORTABLE_ISA"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    py_cands = [
        "/tmp/focaloop_campaign_work/bin/python3",
        "/mnt/vgp_inputs/env/bin/python3.12",
        sys.executable,
    ]
    py_bin = next((p for p in py_cands if Path(p).is_file() and os.access(p, os.X_OK)), sys.executable)
    return env, py_bin


def _dl_file(url: str, dst: Path, min_bytes: int = 10_000) -> Path:
    if dst.is_file() and dst.stat().st_size >= min_bytes:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(6):
        u = url if attempt % 2 == 0 else (url.replace("https://", "http://") if "ebi.ac.uk" in url else url)
        tmp.unlink(missing_ok=True)
        rc = subprocess.run(
            ["curl", "-4", "-sSL", "--http1.1", "--fail", "--retry", "4", "-o", str(tmp), u],
            check=False,
        )
        if rc.returncode == 0 and tmp.is_file() and tmp.stat().st_size >= min_bytes:
            tmp.replace(dst)
            return dst
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url} -> {dst}")


def _stage_genome_bundle(genome: str, refs_dir: Path) -> tuple[Path, Path, Path]:
    spec = GENOME_REFS[genome]
    g_dir = refs_dir / genome
    g_dir.mkdir(parents=True, exist_ok=True)

    fna_cands = []
    if genome == "GRCh38":
        fna_cands.append(Path("/tmp/focaloop_campaign_work/refs/GRCh38.p14.fna.gz"))
    fna_dst = g_dir / f"{genome}.fna.gz"
    fna_path = next((p for p in fna_cands if p.is_file() and p.stat().st_size > 100_000_000), None)
    if fna_path is None:
        fna_path = _dl_file(spec["fna_url"], fna_dst, min_bytes=1_000_000)

    gtf_path = _dl_file(spec["gtf_url"], g_dir / f"{genome}.gtf.gz", min_bytes=500_000)
    rm_path = _dl_file(spec["rm_url"], g_dir / f"{genome}.rm.gz", min_bytes=500_000)
    return fna_path, gtf_path, rm_path


def _count_valid_fastq_records(gz_path: Path) -> tuple[int, int]:
    valid = 0
    total_lines = 0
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
    return valid, total_lines


def _stream_sample_fastqs(row: dict[str, str], fq_dir: Path, max_reads: int) -> tuple[Path, Path | None, int]:
    sid = row["sample_id"]
    is_pe = row["layout"].upper() == "PAIRED" and bool(row.get("mate2_url", "").strip())
    u1 = row["run_or_url"].strip()
    u2 = row.get("mate2_url", "").strip()

    f1 = fq_dir / (f"{sid}_R1.fastq.gz" if is_pe else f"{sid}.fastq.gz")
    f2 = (fq_dir / f"{sid}_R2.fastq.gz") if is_pe else None

    if f1.is_file() and f1.stat().st_size > 20_000 and (not is_pe or (f2 is not None and f2.is_file() and f2.stat().st_size > 20_000)):
        v1, _ = _count_valid_fastq_records(f1)
        if not is_pe:
            return f1, None, v1
        assert f2 is not None
        v2, _ = _count_valid_fastq_records(f2)
        return f1, f2, min(v1, v2)

    fq_dir.mkdir(parents=True, exist_ok=True)
    max_lines = max_reads * 4
    targets = [(u1, f1)] + ([(u2, f2)] if (is_pe and f2 is not None) else [])
    counts: list[tuple[int, int]] = []

    for url, dst in targets:
        tmp = dst.with_suffix(".tmp.gz")
        ok = False
        for attempt in range(6):
            uu = url.replace("https://", "http://") if (attempt % 2 == 0 and "ebi.ac.uk" in url) else url
            tmp.unlink(missing_ok=True)
            cmd = f"curl -4 -sSL --http1.1 --retry 4 '{uu}' | gzip -dc 2>/dev/null | head -n {max_lines} | pigz -p 4 -1 > '{tmp}'"
            subprocess.run(["bash", "-c", cmd], check=False)
            if tmp.is_file() and tmp.stat().st_size > 10_000:
                vr, tot_l = _count_valid_fastq_records(tmp)
                if vr >= 5_000:
                    if tot_l != vr * 4:
                        stmp = dst.with_suffix(".clean.gz")
                        subprocess.run(["bash", "-c", f"pigz -dc '{tmp}' | head -n {vr * 4} | pigz -p 4 -1 > '{stmp}'"], check=True)
                        tmp.unlink(missing_ok=True)
                        stmp.replace(dst)
                        tot_l = vr * 4
                    else:
                        tmp.replace(dst)
                    counts.append((vr, tot_l))
                    ok = True
                    break
            time.sleep(2 * (attempt + 1))
        if not ok:
            raise RuntimeError(f"Failed streaming FASTQ {url} for {sid}")

    if is_pe and f2 is not None:
        n_sync = min(counts[0][0], counts[1][0])
        for dst, (vr, _) in zip((f1, f2), counts):
            if vr != n_sync:
                stmp = dst.with_suffix(".sync.gz")
                subprocess.run(["bash", "-c", f"pigz -dc '{dst}' | head -n {n_sync * 4} | pigz -p 4 -1 > '{stmp}'"], check=True)
                stmp.replace(dst)
        return f1, f2, n_sync
    return f1, None, counts[0][0]


# ---------------------------------------------------------------------------
# Annotation + RepeatMasker + TAD Boundary Indexing for Zero-BAM Leakage Scan
# ---------------------------------------------------------------------------

class GenomeLeakageIndex:
    """Sorted per-chromosome interval tables for 0-byte BAM streaming boundary-leakage & TE quantification."""

    def __init__(self, genome: str, gtf_gz: Path, rm_gz: Path, tad_df: pd.DataFrame, nascent_proseq: bool = False) -> None:
        self.genome = genome
        self.nascent_proseq = nascent_proseq
        self.tad_df = tad_df.copy().reset_index(drop=True)

        # Quantile-stratify TAD boundaries into collapsed (Q1: top 25% insulation loss) vs intact (Q4: bottom 25%)
        deltas = self.tad_df["delta_boundary_strength_kd_minus_ctrl"].to_numpy(dtype=float)
        q25 = float(np.nanpercentile(deltas, 25))
        q75 = float(np.nanpercentile(deltas, 75))
        self.q25_delta = q25
        self.q75_delta = q75
        strata = []
        for d in deltas:
            if d <= q25:
                strata.append("collapsed_Q1")
            elif d >= q75:
                strata.append("intact_Q4")
            else:
                strata.append("intermediate")
        self.tad_df["boundary_stratum"] = strata

        # Per-chrom sorted boundary positions + indices into self.tad_df
        self.boundaries_by_chr: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for chrom, grp in self.tad_df.groupby("chrom"):
            g_sorted = grp.sort_values("pos_bp")
            self.boundaries_by_chr[str(chrom)] = (
                g_sorted["pos_bp"].to_numpy(dtype=np.int64),
                g_sorted.index.to_numpy(dtype=np.int64),
            )

        # Parse RefSeq GTF for genes, exons, TSSs, and TESs
        genes_meta: list[dict[str, Any]] = []
        gene_key_to_idx: dict[tuple[str, str], int] = {}
        exons_raw: dict[str, list[tuple[int, int, int, str]]] = {}
        coding_mask_raw: dict[str, list[tuple[int, int]]] = {}

        opener = gzip.open if str(gtf_gz).endswith(".gz") else open
        with opener(gtf_gz, "rt", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if not ln or ln.startswith("#"):
                    continue
                cols = ln.split("\t")
                if len(cols) < 9:
                    continue
                chrom, ftype = cols[0], cols[2]
                if chrom not in self.boundaries_by_chr and not chrom.startswith(("NC_", "NT_")):
                    continue
                if ftype not in ("gene", "transcript", "exon"):
                    continue
                s0 = max(0, int(cols[3]) - 1)
                e0 = int(cols[4])
                strand = cols[6] if cols[6] in ("+", "-") else "+"
                attr = cols[8]
                m_gid = re.search(r'gene_id "([^"]+)"', attr)
                if not m_gid:
                    continue
                gid = m_gid.group(1)
                m_sym = re.search(r'(?:gene_name|gene) "([^"]+)"', attr)
                sym = m_sym.group(1) if m_sym else gid
                key = (chrom, gid)
                g_idx = gene_key_to_idx.get(key)
                if g_idx is None:
                    g_idx = len(genes_meta)
                    gene_key_to_idx[key] = g_idx
                    genes_meta.append(
                        {
                            "gene_idx": g_idx,
                            "chrom": chrom,
                            "gene_id": gid,
                            "symbol": sym,
                            "start": s0,
                            "end": e0,
                            "strand": strand,
                            "last_exon_s": s0,
                            "last_exon_e": min(e0, s0 + 500),
                        }
                    )
                else:
                    gm = genes_meta[g_idx]
                    if s0 < gm["start"]:
                        gm["start"] = s0
                    if e0 > gm["end"]:
                        gm["end"] = e0
                if ftype == "exon":
                    exons_raw.setdefault(chrom, []).append((s0, e0, g_idx, strand))
                    coding_mask_raw.setdefault(chrom, []).append((s0, e0))
                    gm = genes_meta[g_idx]
                    if strand == "+" and e0 >= gm["last_exon_e"]:
                        gm["last_exon_s"], gm["last_exon_e"] = s0, e0
                    elif strand == "-" and s0 <= gm["last_exon_s"]:
                        gm["last_exon_s"], gm["last_exon_e"] = s0, e0

        self.genes_meta = genes_meta
        genes_raw_by_chr: dict[str, list[tuple[int, int, int]]] = {}
        for gm in genes_meta:
            if gm["end"] > gm["start"]:
                genes_raw_by_chr.setdefault(gm["chrom"], []).append((gm["start"], gm["end"], gm["gene_idx"]))
        self.genes_by_chr: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for chrom, glst in genes_raw_by_chr.items():
            glst.sort(key=lambda x: (x[0], x[1]))
            self.genes_by_chr[chrom] = (
                np.array([x[0] for x in glst], dtype=np.int64),
                np.array([x[1] for x in glst], dtype=np.int64),
                np.array([x[2] for x in glst], dtype=np.int64),
            )
        self.exons_by_chr: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]] = {}
        merged_exons_by_chr: dict[str, list[tuple[int, int]]] = {}
        for chrom, elst in exons_raw.items():
            elst.sort(key=lambda x: (x[0], x[1]))
            self.exons_by_chr[chrom] = (
                np.array([x[0] for x in elst], dtype=np.int64),
                np.array([x[1] for x in elst], dtype=np.int64),
                np.array([x[2] for x in elst], dtype=np.int64),
                [x[3] for x in elst],
            )
            ivs = sorted(coding_mask_raw.get(chrom, []))
            m_ivs: list[tuple[int, int]] = []
            for s, e in ivs:
                if m_ivs and s <= m_ivs[-1][1]:
                    m_ivs[-1] = (m_ivs[-1][0], max(m_ivs[-1][1], e))
                else:
                    m_ivs.append((s, e))
            merged_exons_by_chr[chrom] = m_ivs

        # Build boundary-anchored TES read-through windows (TES within +-15 kb of a TAD boundary)
        # and TSS divergent spillover windows (TSS within +-2.5 kb of a TAD boundary)
        self.readthrough_probes: list[dict[str, Any]] = []
        self.promoter_probes: list[dict[str, Any]] = []
        rt_by_chr: dict[str, list[tuple[int, int, int, str, str]]] = {}  # (s, e, probe_id, kind='term'|'down5k', strand)
        pr_by_chr: dict[str, list[tuple[int, int, int, str, str]]] = {}  # (s, e, probe_id, kind='sense'|'up_div', strand)

        for gm in genes_meta:
            chrom = gm["chrom"]
            if chrom not in self.boundaries_by_chr:
                continue
            b_pos, b_row_ids = self.boundaries_by_chr[chrom]
            strand = gm["strand"]
            tss = gm["start"] if strand == "+" else gm["end"]
            tes = gm["end"] if strand == "+" else gm["start"]
            m_ex = merged_exons_by_chr.get(chrom, [])

            # Check nearest TAD boundary to TES (for downstream read-through across TAD border)
            ix_tes = int(np.searchsorted(b_pos, tes))
            best_b_tes, best_d_tes = -1, 10**9
            for cand_i in (ix_tes - 1, ix_tes):
                if 0 <= cand_i < len(b_pos):
                    d = abs(int(b_pos[cand_i]) - tes)
                    if d < best_d_tes:
                        best_d_tes = d
                        best_b_tes = int(b_row_ids[cand_i])
            if best_b_tes >= 0 and best_d_tes <= 15_000:
                ds_s, ds_e = (tes + 100, tes + 5000) if strand == "+" else (max(0, tes - 5000), max(0, tes - 100))
                if ds_e - ds_s >= 500 and not _overlaps_any(m_ex, ds_s, ds_e):
                    pid = len(self.readthrough_probes)
                    self.readthrough_probes.append(
                        {
                            "probe_id": pid,
                            "gene_id": gm["gene_id"],
                            "symbol": gm["symbol"],
                            "chrom": chrom,
                            "strand": strand,
                            "tes_bp": tes,
                            "boundary_row": best_b_tes,
                            "boundary_stratum": str(self.tad_df.loc[best_b_tes, "boundary_stratum"]),
                            "dist_tes_to_boundary_bp": best_d_tes,
                        }
                    )
                    if nascent_proseq:
                        t_s = max(gm["start"], tes - 5000) if strand == "+" else tes
                        t_e = tes if strand == "+" else min(gm["end"], tes + 5000)
                        t_e = max(t_s + 1, t_e)
                    else:
                        t_s, t_e = gm["last_exon_s"], max(gm["last_exon_s"] + 1, gm["last_exon_e"])
                    rt_by_chr.setdefault(chrom, []).append((t_s, t_e, pid, "term", strand))
                    rt_by_chr.setdefault(chrom, []).append((ds_s, ds_e, pid, "down5k", strand))

            # Check nearest TAD boundary to TSS (for divergent antisense / upstream promoter spillover)
            ix_tss = int(np.searchsorted(b_pos, tss))
            best_b_tss, best_d_tss = -1, 10**9
            for cand_i in (ix_tss - 1, ix_tss):
                if 0 <= cand_i < len(b_pos):
                    d = abs(int(b_pos[cand_i]) - tss)
                    if d < best_d_tss:
                        best_d_tss = d
                        best_b_tss = int(b_row_ids[cand_i])
            if best_b_tss >= 0 and best_d_tss <= 2500:
                sense_s, sense_e = (tss, tss + 2000) if strand == "+" else (max(0, tss - 2000), tss)
                up_s, up_e = (max(0, tss - 2000), max(0, tss - 120)) if strand == "+" else (tss + 120, tss + 2000)
                if up_e - up_s >= 400 and not _overlaps_any(m_ex, up_s, up_e):
                    ppid = len(self.promoter_probes)
                    self.promoter_probes.append(
                        {
                            "probe_id": ppid,
                            "gene_id": gm["gene_id"],
                            "symbol": gm["symbol"],
                            "chrom": chrom,
                            "strand": strand,
                            "tss_bp": tss,
                            "boundary_row": best_b_tss,
                            "boundary_stratum": str(self.tad_df.loc[best_b_tss, "boundary_stratum"]),
                            "dist_tss_to_boundary_bp": best_d_tss,
                        }
                    )
                    pr_by_chr.setdefault(chrom, []).append((sense_s, sense_e, ppid, "sense", strand))
                    pr_by_chr.setdefault(chrom, []).append((up_s, up_e, ppid, "up_div", strand))

        self.rt_index = _compile_probe_dict(rt_by_chr)
        self.pr_index = _compile_probe_dict(pr_by_chr)

        # Parse RepeatMasker track (non-exonic TEs within <=25 kb of any TAD boundary)
        self.te_loci: list[dict[str, Any]] = []
        te_by_chr: dict[str, list[tuple[int, int, int]]] = {}
        spec = GENOME_REFS[genome]
        u2r = spec["ucsc_to_refseq"]
        rm_fmt = spec["rm_format"]

        with gzip.open(rm_gz, "rt", encoding="utf-8", errors="replace") as rfh:
            for ln in rfh:
                s = ln.strip()
                if not s or s.startswith(("SW", "score", "#")):
                    continue
                if rm_fmt == "ucsc_rmsk":
                    parts = s.split("\t")
                    if len(parts) < 13:
                        continue
                    raw_chr = parts[5]
                    chrom = u2r.get(raw_chr, raw_chr)
                    ts, te = int(parts[6]), int(parts[7])
                    rep_name, rep_class, rep_fam = parts[10], parts[11], parts[12]
                else:
                    parts = s.split()
                    if len(parts) < 11 or not parts[0].isdigit():
                        continue
                    chrom = parts[4]
                    ts, te = max(0, int(parts[5]) - 1), int(parts[6])
                    rep_name = parts[9]
                    cls_fam = parts[10].split("/", 1)
                    rep_class = cls_fam[0]
                    rep_fam = cls_fam[1] if len(cls_fam) > 1 else cls_fam[0]

                if chrom not in self.boundaries_by_chr:
                    continue
                if rep_class in ("Simple_repeat", "Low_complexity", "rRNA", "tRNA", "snRNA", "scRNA", "srpRNA"):
                    continue
                if te - ts < 80 or _overlaps_any(merged_exons_by_chr.get(chrom, []), ts, te):
                    continue
                b_pos, b_row_ids = self.boundaries_by_chr[chrom]
                mid = (ts + te) // 2
                ix_b = int(np.searchsorted(b_pos, mid))
                best_b, best_d = -1, 10**9
                for ci in (ix_b - 1, ix_b):
                    if 0 <= ci < len(b_pos):
                        d = abs(int(b_pos[ci]) - mid)
                        if d < best_d:
                            best_d = d
                            best_b = int(b_row_ids[ci])
                if best_b >= 0 and best_d <= 25_000:
                    tid = len(self.te_loci)
                    h3k27_near = bool(self.tad_df.loc[best_b].get("has_h3k27me3_border_le25kb", False))
                    self.te_loci.append(
                        {
                            "te_idx": tid,
                            "chrom": chrom,
                            "start": ts,
                            "end": te,
                            "rep_name": rep_name,
                            "rep_class": rep_class,
                            "rep_family": f"{rep_class}/{rep_fam}",
                            "boundary_row": best_b,
                            "boundary_stratum": str(self.tad_df.loc[best_b, "boundary_stratum"]),
                            "dist_to_boundary_bp": best_d,
                            "near_h3k27me3_border": h3k27_near,
                        }
                    )
                    te_by_chr.setdefault(chrom, []).append((ts, te, tid))

        self.te_index: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for chrom, tlst in te_by_chr.items():
            tlst.sort(key=lambda x: (x[0], x[1]))
            self.te_index[chrom] = (
                np.array([x[0] for x in tlst], dtype=np.int64),
                np.array([x[1] for x in tlst], dtype=np.int64),
                np.array([x[2] for x in tlst], dtype=np.int64),
            )


def _overlaps_any(merged_ivs: list[tuple[int, int]], start: int, end: int) -> bool:
    if not merged_ivs or end <= start:
        return False
    lo, hi = 0, len(merged_ivs)
    while lo < hi:
        mid = (lo + hi) // 2
        if merged_ivs[mid][1] <= start:
            lo = mid + 1
        else:
            hi = mid
    return lo < len(merged_ivs) and merged_ivs[lo][0] < end


def _compile_probe_dict(raw: dict[str, list[tuple[int, int, int, str, str]]]) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]]:
    out = {}
    for chrom, lst in raw.items():
        lst.sort(key=lambda x: (x[0], x[1]))
        out[chrom] = (
            np.array([x[0] for x in lst], dtype=np.int64),
            np.array([x[1] for x in lst], dtype=np.int64),
            np.array([x[2] for x in lst], dtype=np.int64),
            [x[3] for x in lst],
            [x[4] for x in lst],
        )
    return out


def _lookup_point_gene(ex_entry: tuple[np.ndarray, np.ndarray, np.ndarray, list[str]] | None, pos: int) -> int:
    if ex_entry is None:
        return -1
    starts, ends, gids, _ = ex_entry
    idx = int(np.searchsorted(starts, pos, side="right")) - 1
    for j in range(max(0, idx - 3), min(len(starts), idx + 2)):
        if starts[j] <= pos < ends[j]:
            return int(gids[j])
    return -1


def _ensure_hisat2_index(genome: str, fna_gz: Path, refs_dir: Path, env: dict[str, str], threads: int) -> Path:
    """Build or reuse a shared HISAT2 splice-aware short-read index per genome."""
    idx_dir = refs_dir / genome / "hisat2_idx"
    idx_prefix = idx_dir / genome
    if (idx_dir / f"{genome}.1.ht2").is_file() or (idx_dir / f"{genome}.1.ht2l").is_file():
        return idx_prefix
    idx_dir.mkdir(parents=True, exist_ok=True)
    tmp_fa = idx_dir / f".tmp_{genome}_{os.getpid()}.fa"
    try:
        _log(f"Building shared HISAT2 index for {genome} ({fna_gz.name})...")
        with gzip.open(fna_gz, "rb") as fi, open(tmp_fa, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        subprocess.run(
            ["hisat2-build", "-p", str(min(24, max(4, threads))), str(tmp_fa), str(idx_prefix)],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
    finally:
        tmp_fa.unlink(missing_ok=True)
    return idx_prefix


def _stream_zero_bam_leakage_sample(
    sample_id: str,
    condition: str,
    factor_target: str,
    hisat2_prefix: Path,
    fq1: Path,
    fq2: Path | None,
    idx: GenomeLeakageIndex,
    env: dict[str, str],
    threads: int,
) -> dict[str, Any]:
    """Stream HISAT2 spliced short-read alignments directly into memory (0 B SAM/BAM on disk) to quantify all 4 leakage metrics."""
    cmd = ["hisat2", "-p", str(max(4, threads)), "--dta", "--no-unal", "--no-Discordant" if False else "--no-mixed", "-x", str(hisat2_prefix)]
    # Remove --no-mixed so discordant cross-boundary paired-end exon bridges are preserved too
    cmd = ["hisat2", "-p", str(max(4, threads)), "--dta", "--no-unal", "-x", str(hisat2_prefix)]
    if idx.nascent_proseq:
        cmd = ["hisat2", "-p", str(max(4, threads)), "--no-spliced-alignment", "--no-unal", "-x", str(hisat2_prefix)]
    if fq2 is not None:
        cmd.extend(["-1", str(fq1), "-2", str(fq2)])
    else:
        cmd.extend(["-U", str(fq1)])

    n_rt = len(idx.readthrough_probes)
    n_pr = len(idx.promoter_probes)
    n_te = len(idx.te_loci)
    n_tad = len(idx.tad_df)

    rt_term = np.zeros(n_rt, dtype=np.int64)
    rt_down = np.zeros(n_rt, dtype=np.int64)
    pr_sense = np.zeros(n_pr, dtype=np.int64)
    pr_up_div = np.zeros(n_pr, dtype=np.int64)
    pr_antisense_strand = np.zeros(n_pr, dtype=np.int64)
    te_counts = np.zeros(n_te, dtype=np.int64)
    chimeric_by_boundary = np.zeros(n_tad, dtype=np.int64)
    gene_body_counts = np.zeros(len(idx.genes_meta), dtype=np.int64)

    mapped_primary = 0
    spliced_reads = 0
    cross_boundary_splices = 0
    cross_boundary_pe_bridges = 0

    import tempfile as _tf
    err_fp = _tf.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err_fp, env=env, text=True, bufsize=1 << 20)
    assert proc.stdout is not None
    try:
        for ln in proc.stdout:
            if not ln or ln[0] == "@":
                continue
            cols = ln.split("\t", 11)
            if len(cols) < 10:
                continue
            flag = int(cols[1])
            if flag & 0x904:  # unmapped, secondary, or supplementary
                continue
            mapq = int(cols[4])
            if mapq < 10:
                continue
            chrom = cols[2]
            pos0 = int(cols[3]) - 1
            cigar = cols[5]
            if cigar == "*":
                continue

            mapped_primary += 1
            is_rev = bool(flag & 0x10)
            is_read2 = bool(flag & 0x80)
            # Infer transcript sense for standard dUTP reverse-stranded libraries (R1 rev -> '+', R2 fwd -> '+')
            tx_strand = ("+" if is_rev else "-") if not is_read2 else ("-" if is_rev else "+")

            # Parse CIGAR aligned reference blocks and splice 'N' junctions
            blocks: list[tuple[int, int]] = []
            junctions: list[tuple[int, int]] = []
            cur = pos0
            blk_s = pos0
            for length_s, op in _CIGAR_RE.findall(cigar):
                L = int(length_s)
                if op in ("M", "=", "X", "D"):
                    cur += L
                elif op == "N":
                    if cur > blk_s:
                        blocks.append((blk_s, cur))
                    if L >= 50:
                        junctions.append((cur, cur + L))
                    cur += L
                    blk_s = cur
            if cur > blk_s:
                blocks.append((blk_s, cur))
            if junctions:
                spliced_reads += 1

            mid_pos = (pos0 + cur) // 2
            ex_chr = idx.exons_by_chr.get(chrom)
            b_chr = idx.boundaries_by_chr.get(chrom)

            # 1) Cross-boundary chimeric splice junctions (single spliced read bridging two distinct genes across a TAD border)
            if junctions and ex_chr is not None and b_chr is not None:
                b_pos_arr, b_ids_arr = b_chr
                for j_left, j_right in junctions:
                    if j_right - j_left > 250_000:
                        continue
                    g_l = _lookup_point_gene(ex_chr, max(0, j_left - 3))
                    g_r = _lookup_point_gene(ex_chr, j_right + 2)
                    if g_l >= 0 and g_r >= 0 and g_l != g_r:
                        bi = int(np.searchsorted(b_pos_arr, j_left))
                        if bi < len(b_pos_arr) and b_pos_arr[bi] <= j_right:
                            cross_boundary_splices += 1
                            chimeric_by_boundary[int(b_ids_arr[bi])] += 1

            # Paired-end discordant cross-boundary exon bridge (count once on R1 when PNEXT > POS)
            if (flag & 0x2) and not is_read2 and cols[6] == "=" and ex_chr is not None and b_chr is not None:
                pnext0 = int(cols[7]) - 1
                if 500 <= (pnext0 - pos0) <= 150_000:
                    g1 = _lookup_point_gene(ex_chr, mid_pos)
                    g2 = _lookup_point_gene(ex_chr, pnext0 + 50)
                    if g1 >= 0 and g2 >= 0 and g1 != g2:
                        b_pos_arr, b_ids_arr = b_chr
                        bi = int(np.searchsorted(b_pos_arr, mid_pos))
                        if bi < len(b_pos_arr) and b_pos_arr[bi] <= pnext0:
                            cross_boundary_pe_bridges += 1
                            chimeric_by_boundary[int(b_ids_arr[bi])] += 1

            # 2) Downstream 5 kb inter-genic read-through probes
            rt_chr = idx.rt_index.get(chrom)
            if rt_chr is not None:
                s_arr, e_arr, pid_arr, kinds, _ = rt_chr
                ri = int(np.searchsorted(s_arr, mid_pos, side="right")) - 1
                for j in range(max(0, ri - 2), min(len(s_arr), ri + 2)):
                    if s_arr[j] <= mid_pos < e_arr[j]:
                        if kinds[j] == "term":
                            rt_term[int(pid_arr[j])] += 1
                        else:
                            rt_down[int(pid_arr[j])] += 1

            # 3) Divergent upstream / antisense promoter spillover probes
            pr_chr = idx.pr_index.get(chrom)
            if pr_chr is not None:
                s_arr, e_arr, ppid_arr, kinds, pstrands = pr_chr
                pi = int(np.searchsorted(s_arr, mid_pos, side="right")) - 1
                for j in range(max(0, pi - 2), min(len(s_arr), pi + 2)):
                    if s_arr[j] <= mid_pos < e_arr[j]:
                        ppid = int(ppid_arr[j])
                        if kinds[j] == "sense":
                            pr_sense[ppid] += 1
                            if tx_strand != pstrands[j]:
                                pr_antisense_strand[ppid] += 1
                        else:
                            pr_up_div[ppid] += 1

            # 4) Non-exonic Transposable Element / Repeat loci within <=25 kb of TAD boundaries
            te_chr = idx.te_index.get(chrom)
            if te_chr is not None:
                ts_arr, te_arr, tid_arr = te_chr
                ti = int(np.searchsorted(ts_arr, mid_pos, side="right")) - 1
                for j in range(max(0, ti - 1), min(len(ts_arr), ti + 2)):
                    if ts_arr[j] <= mid_pos < te_arr[j]:
                        te_counts[int(tid_arr[j])] += 1
                        break

            # 5) Nascent gene-body counts (used when 30 bp PRO-seq is shorter than piscem k=31 cDNA index)
            if idx.nascent_proseq:
                gb_chr = idx.genes_by_chr.get(chrom)
                if gb_chr is not None:
                    gs_arr, ge_arr, gid_arr = gb_chr
                    gi = int(np.searchsorted(gs_arr, mid_pos, side="right")) - 1
                    for j in range(max(0, gi - 3), min(len(gs_arr), gi + 2)):
                        if gs_arr[j] <= mid_pos < ge_arr[j]:
                            gene_body_counts[int(gid_arr[j])] += 1
                            break
    finally:
        proc.stdout.close()
        rc_aln = proc.wait()
        err_fp.seek(0)
        err_txt = err_fp.read()
        err_fp.close()
    if rc_aln != 0 or mapped_primary < 5_000:
        raise RuntimeError(f"Zero-BAM spliced alignment failed for {sample_id} (rc={rc_aln}, mapped_primary={mapped_primary}): {err_txt[-300:]}")

    scale_cpm = 1_000_000.0 / max(1, mapped_primary)

    # Summarize per-stratum metrics for this sample
    stratum_summary: dict[str, dict[str, float]] = {}
    for st_lbl in ("collapsed_Q1", "intact_Q4"):
        rt_mask = np.array([p["boundary_stratum"] == st_lbl for p in idx.readthrough_probes], dtype=bool)
        active_rt = rt_mask & (rt_term >= 5)
        rt_ratios = (rt_down[active_rt] + 0.5) / (rt_term[active_rt] + 5.0) if np.any(active_rt) else np.array([0.0])

        pr_mask = np.array([p["boundary_stratum"] == st_lbl for p in idx.promoter_probes], dtype=bool)
        active_pr = pr_mask & (pr_sense >= 5)
        div_ratios = (pr_up_div[active_pr] + 0.5) / (pr_sense[active_pr] + 5.0) if np.any(active_pr) else np.array([0.0])

        tad_mask = (idx.tad_df["boundary_stratum"] == st_lbl).to_numpy(dtype=bool)
        chim_cpm = float(chimeric_by_boundary[tad_mask].sum()) * scale_cpm

        te_mask = np.array([t["boundary_stratum"] == st_lbl for t in idx.te_loci], dtype=bool)
        te_cpm = float(te_counts[te_mask].sum()) * scale_cpm

        stratum_summary[st_lbl] = {
            "active_tes_boundaries": int(active_rt.sum()),
            "mean_readthrough_ratio": round(float(np.mean(rt_ratios)), 5),
            "median_readthrough_ratio": round(float(np.median(rt_ratios)), 5),
            "active_promoter_boundaries": int(active_pr.sum()),
            "mean_divergent_spillover_ratio": round(float(np.mean(div_ratios)), 5),
            "cross_boundary_chimeric_cpm": round(chim_cpm, 4),
            "boundary_flanking_te_cpm": round(te_cpm, 3),
        }

    # Per-family TE CPM near collapsed_Q1 boundaries
    fam_cpm_collapsed: dict[str, float] = {}
    for t_info, cnt in zip(idx.te_loci, te_counts):
        if cnt > 0 and t_info["boundary_stratum"] == "collapsed_Q1":
            fam = t_info["rep_family"]
            fam_cpm_collapsed[fam] = fam_cpm_collapsed.get(fam, 0.0) + float(cnt) * scale_cpm

    return {
        "sample_id": sample_id,
        "condition": condition,
        "factor_target": factor_target,
        "mapped_primary_reads": mapped_primary,
        "spliced_reads": spliced_reads,
        "cross_boundary_splices": cross_boundary_splices,
        "cross_boundary_pe_bridges": cross_boundary_pe_bridges,
        "cross_boundary_total_cpm": round((cross_boundary_splices + cross_boundary_pe_bridges) * scale_cpm, 4),
        "by_boundary_stratum": stratum_summary,
        "collapsed_te_family_cpm": {k: round(v, 3) for k, v in sorted(fam_cpm_collapsed.items(), key=lambda kv: -kv[1])[:40]},
        "_rt_ratios": ((rt_down + 0.5) / (rt_term + 5.0)).tolist(),
        "_rt_term": rt_term.tolist(),
        "_div_ratios": ((pr_up_div + 0.5) / (pr_sense + 5.0)).tolist(),
        "_pr_sense": pr_sense.tolist(),
        "_chim_boundary_cpm": (chimeric_by_boundary.astype(float) * scale_cpm).tolist(),
        "_gene_counts": gene_body_counts.tolist() if idx.nascent_proseq else [],
    }


def _compare_kd_vs_ctrl_leakage(sample_results: list[dict[str, Any]], idx: GenomeLeakageIndex) -> dict[str, Any]:
    ctrl = [s for s in sample_results if s["condition"] == "control"]
    kd = [s for s in sample_results if s["condition"] != "control"]
    if not ctrl or not kd:
        return {"note": "Requires both control and knockdown samples for comparative statistics"}

    # 1. Per-probe downstream read-through fold change at collapsed_Q1 vs intact_Q4
    ctrl_rt = np.mean([np.array(s["_rt_ratios"], dtype=float) for s in ctrl], axis=0)
    kd_rt = np.mean([np.array(s["_rt_ratios"], dtype=float) for s in kd], axis=0)
    max_term = np.max([np.array(s["_rt_term"], dtype=int) for s in sample_results], axis=0)
    l2fc_rt = np.log2((kd_rt + 1e-4) / (ctrl_rt + 1e-4))

    col_rt_mask = np.array([p["boundary_stratum"] == "collapsed_Q1" for p in idx.readthrough_probes]) & (max_term >= 8)
    int_rt_mask = np.array([p["boundary_stratum"] == "intact_Q4" for p in idx.readthrough_probes]) & (max_term >= 8)
    p_rt = float(sp_stats.mannwhitneyu(l2fc_rt[col_rt_mask], l2fc_rt[int_rt_mask], alternative="greater")[1]) if (col_rt_mask.sum() >= 5 and int_rt_mask.sum() >= 5) else 1.0

    # 2. Divergent promoter spillover log2FC at collapsed_Q1 vs intact_Q4
    ctrl_div = np.mean([np.array(s["_div_ratios"], dtype=float) for s in ctrl], axis=0)
    kd_div = np.mean([np.array(s["_div_ratios"], dtype=float) for s in kd], axis=0)
    max_pr = np.max([np.array(s["_pr_sense"], dtype=int) for s in sample_results], axis=0)
    l2fc_div = np.log2((kd_div + 1e-4) / (ctrl_div + 1e-4))

    col_pr_mask = np.array([p["boundary_stratum"] == "collapsed_Q1" for p in idx.promoter_probes]) & (max_pr >= 8)
    int_pr_mask = np.array([p["boundary_stratum"] == "intact_Q4" for p in idx.promoter_probes]) & (max_pr >= 8)
    p_div = float(sp_stats.mannwhitneyu(l2fc_div[col_pr_mask], l2fc_div[int_pr_mask], alternative="greater")[1]) if (col_pr_mask.sum() >= 5 and int_pr_mask.sum() >= 5) else 1.0

    # 3. Cross-boundary chimeric splice junctions (KD vs Control at collapsed_Q1)
    ctrl_chim_col = float(np.mean([s["by_boundary_stratum"]["collapsed_Q1"]["cross_boundary_chimeric_cpm"] for s in ctrl]))
    kd_chim_col = float(np.mean([s["by_boundary_stratum"]["collapsed_Q1"]["cross_boundary_chimeric_cpm"] for s in kd]))

    # 4. Per-family TE awakening near collapsed TAD / H3K27me3 boundaries
    all_fams = set()
    for s in sample_results:
        all_fams.update(s["collapsed_te_family_cpm"].keys())
    te_family_rows = []
    for fam in sorted(all_fams):
        c_mean = float(np.mean([s["collapsed_te_family_cpm"].get(fam, 0.0) for s in ctrl]))
        k_mean = float(np.mean([s["collapsed_te_family_cpm"].get(fam, 0.0) for s in kd]))
        if c_mean + k_mean >= 0.5:
            te_family_rows.append(
                {
                    "rep_family": fam,
                    "ctrl_collapsed_border_cpm": round(c_mean, 3),
                    "kd_collapsed_border_cpm": round(k_mean, 3),
                    "log2fc_kd_over_ctrl": round(math.log2((k_mean + 0.1) / (c_mean + 0.1)), 4),
                }
            )
    te_family_rows.sort(key=lambda r: -r["log2fc_kd_over_ctrl"])

    return {
        "n_ctrl_samples": len(ctrl),
        "n_kd_samples": len(kd),
        "tad_delta_q25_collapsed_cutoff": round(idx.q25_delta, 4),
        "tad_delta_q75_intact_cutoff": round(idx.q75_delta, 4),
        "downstream_5kb_readthrough": {
            "n_collapsed_Q1_genes": int(col_rt_mask.sum()),
            "n_intact_Q4_genes": int(int_rt_mask.sum()),
            "mean_log2fc_collapsed_Q1": round(float(np.mean(l2fc_rt[col_rt_mask])), 4) if col_rt_mask.any() else 0.0,
            "mean_log2fc_intact_Q4": round(float(np.mean(l2fc_rt[int_rt_mask])), 4) if int_rt_mask.any() else 0.0,
            "mannwhitney_p_collapsed_gt_intact": p_rt,
        },
        "divergent_promoter_spillover": {
            "n_collapsed_Q1_promoters": int(col_pr_mask.sum()),
            "n_intact_Q4_promoters": int(int_pr_mask.sum()),
            "mean_log2fc_collapsed_Q1": round(float(np.mean(l2fc_div[col_pr_mask])), 4) if col_pr_mask.any() else 0.0,
            "mean_log2fc_intact_Q4": round(float(np.mean(l2fc_div[int_pr_mask])), 4) if int_pr_mask.any() else 0.0,
            "mannwhitney_p_collapsed_gt_intact": p_div,
        },
        "cross_boundary_chimeric_splicing": {
            "ctrl_collapsed_Q1_cpm": round(ctrl_chim_col, 4),
            "kd_collapsed_Q1_cpm": round(kd_chim_col, 4),
            "fold_change_kd_over_ctrl": round((kd_chim_col + 0.01) / (ctrl_chim_col + 0.01), 3),
        },
        "top_awakened_te_families_near_collapsed_borders": te_family_rows[:20],
    }


# ---------------------------------------------------------------------------
# 3D Hi-C TAD Boundary Caller + 1D ChIP Peak Annotator (for BG3, GRCm39, GRCh38)
# ---------------------------------------------------------------------------

def _call_tads_from_cools(cool_ctrl: Path, cool_kd: Path, gtf_gz: Path, win_bins: int = 8) -> pd.DataFrame:
    import cooler

    c_c = cooler.Cooler(str(cool_ctrl))
    c_k = cooler.Cooler(str(cool_kd))
    binsize = int(c_c.binsize)

    tss_by_chr: dict[str, list[int]] = {}
    with gzip.open(gtf_gz, "rt", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if not ln or ln.startswith("#"):
                continue
            cols = ln.split("\t")
            if len(cols) >= 7 and cols[2] == "transcript":
                pos = int(cols[3]) if cols[6] == "+" else int(cols[4])
                tss_by_chr.setdefault(cols[0], []).append(pos)
    tss_np = {k: np.array(sorted(set(v)), dtype=np.int64) for k, v in tss_by_chr.items()}

    rows: list[dict[str, Any]] = []
    for chrom in c_c.chromnames:
        if chrom not in c_k.chromnames or int(c_c.chromsizes[chrom]) < 2_000_000:
            continue
        if not chrom.startswith(("NC_", "NT_", "chr")):
            continue
        mc = np.nan_to_num(c_c.matrix(balance=True).fetch(chrom), nan=0.0)
        mk = np.nan_to_num(c_k.matrix(balance=True).fetch(chrom), nan=0.0)
        n = min(mc.shape[0], mk.shape[0])
        if n < 4 * win_bins:
            continue
        ins_c = np.zeros(n, dtype=float)
        ins_k = np.zeros(n, dtype=float)
        for i in range(win_bins, n - win_bins):
            ins_c[i] = float(mc[i - win_bins : i, i + 1 : i + 1 + win_bins].sum())
            ins_k[i] = float(mk[i - win_bins : i, i + 1 : i + 1 + win_bins].sum())
        vc = ins_c[win_bins : n - win_bins]
        vk = ins_k[win_bins : n - win_bins]
        med_c = float(np.median(vc[vc > 0])) if np.any(vc > 0) else 1.0
        med_k = float(np.median(vk[vk > 0])) if np.any(vk > 0) else 1.0
        l2c = np.log2((ins_c + 0.02 * med_c) / med_c)
        l2k = np.log2((ins_k + 0.02 * med_k) / med_k)

        minima, props = sp_signal.find_peaks(-l2c[win_bins : n - win_bins], distance=4, prominence=0.10)
        tc = tss_np.get(chrom, np.array([], dtype=np.int64))
        for idx_m, prom in zip(minima, props["prominences"]):
            b = int(idx_m + win_bins)
            pos = b * binsize + (binsize // 2)
            lo_f, hi_f = max(win_bins, b - 8), min(n - win_bins, b + 9)
            bsc = float(np.mean(np.concatenate([l2c[lo_f : max(lo_f + 1, b - 1)], l2c[min(hi_f - 1, b + 2) : hi_f]])) - l2c[b])
            bsk = float(np.mean(np.concatenate([l2k[lo_f : max(lo_f + 1, b - 1)], l2k[min(hi_f - 1, b + 2) : hi_f]])) - l2k[b])
            dtss = 10**9
            if len(tc) > 0:
                ix = int(np.searchsorted(tc, pos))
                if ix > 0:
                    dtss = min(dtss, int(abs(pos - tc[ix - 1])))
                if ix < len(tc):
                    dtss = min(dtss, int(abs(tc[ix] - pos)))
            rows.append(
                {
                    "chrom": chrom,
                    "arm": chrom,
                    "bin_idx": b,
                    "pos_bp": pos,
                    "ctrl_log2_insulation": round(float(l2c[b]), 4),
                    "kd_log2_insulation": round(float(l2k[b]), 4),
                    "ctrl_prominence": round(float(prom), 4),
                    "ctrl_boundary_strength": round(bsc, 4),
                    "kd_boundary_strength": round(bsk, 4),
                    "delta_boundary_strength_kd_minus_ctrl": round(bsk - bsc, 4),
                    "nearest_tss_bp": dtss,
                    "is_promoter_anchored_le2kb": bool(dtss <= 2000),
                    "is_divergent_promoter_le2kb": False,
                }
            )
    return pd.DataFrame(rows)


def _annotate_tad_with_chip_peaks(tad_df: pd.DataFrame, peaks_bed: Path, col_name: str, max_dist_bp: int) -> pd.DataFrame:
    if not peaks_bed.is_file() or peaks_bed.stat().st_size == 0 or tad_df.empty:
        tad_df[col_name] = False
        return tad_df
    pdf = pd.read_csv(peaks_bed, sep="\t", header=None)
    borders_by_chr: dict[str, np.ndarray] = {}
    for chrom, grp in pdf.groupby(0):
        pts = sorted(set(grp[1].astype(int).tolist() + grp[2].astype(int).tolist()))
        borders_by_chr[str(chrom)] = np.array(pts, dtype=np.int64)
    flags = []
    for row in tad_df.itertuples(index=False):
        arr = borders_by_chr.get(str(row.chrom))
        if arr is None or len(arr) == 0:
            flags.append(False)
            continue
        pos = int(row.pos_bp)
        ix = int(np.searchsorted(arr, pos))
        d = min(
            abs(pos - int(arr[ix - 1])) if ix > 0 else 10**9,
            abs(int(arr[ix]) - pos) if ix < len(arr) else 10**9,
        )
        flags.append(bool(d <= max_dist_bp))
    tad_df = tad_df.copy()
    tad_df[col_name] = flags
    return tad_df


# ---------------------------------------------------------------------------
# Batch Runners (Hi-C, ChIP-Seq, RNA-Seq + Zero-BAM Leakage)
# ---------------------------------------------------------------------------

def _run_rnaseq_and_leakage_group(
    group_label: str,
    rows: list[dict[str, str]],
    genome: str,
    tad_tsv: Path,
    refs_dir: Path,
    work_dir: Path,
    out_dir: Path,
    env: dict[str, str],
    py_bin: str,
    threads: int,
    max_reads_rna: int,
) -> dict[str, Any]:
    fna_gz, gtf_gz, rm_gz = _stage_genome_bundle(genome, refs_dir)
    fq_dir = work_dir / f"fq_{group_label}"
    state_el = work_dir / f"state_expr_{group_label}"
    try:
        _log(f"[{group_label}] Streaming {len(rows)} {genome} RNA-seq/PRO-seq libraries (cap={max_reads_rna:,} reads/lib)...")
        staged: dict[str, tuple[Path, Path | None, int]] = {}
        with ThreadPoolExecutor(max_workers=min(6, len(rows))) as pool:
            futs = {pool.submit(_stream_sample_fastqs, r, fq_dir, max_reads_rna): r["sample_id"] for r in rows}
            for fut in as_completed(futs):
                staged[futs[fut]] = fut.result()

        # 1) Canonical Gene Differential Expression via ExpressionLoop (0 B BAMs)
        el_man_rows = []
        r1_list, r2_list, se_list, r_ids = [], [], [], []
        is_all_pe = all(staged[r["sample_id"]][1] is not None for r in rows)
        kd_cond = next((r["condition"] for r in rows if r["condition"] != "control"), "insulator_KD")
        for r in rows:
            sid = r["sample_id"]
            f1, f2, _ = staged[sid]
            norm_cond = "control" if r["condition"] == "control" else kd_cond
            el_man_rows.append({"sample_id": sid, "condition": norm_cond, "factor_target": r["factor_target"]})
            r_ids.append(sid)
            if is_all_pe and f2 is not None:
                r1_list.append(str(f1))
                r2_list.append(str(f2))
            else:
                se_list.append(str(f1))

        el_man = out_dir / f"{group_label}_expressionloop_manifest.tsv"
        pd.DataFrame(el_man_rows).to_csv(el_man, sep="\t", index=False)
        de_tsv = out_dir / f"{group_label}_canonical_de.tsv"
        rep_html = out_dir / f"{group_label}_expressionloop_report.html"
        arch_zst = out_dir / f"{group_label}_expressionloop.focaloop.tar.zst"

        el_cmd = [
            py_bin, "-m", "focaloop.cli", "expressionloop",
            "--manifest", str(el_man),
            "--ref-fasta", str(fna_gz),
            "--ref-gtf", str(gtf_gz),
            "--contrast", f"condition:{kd_cond}:control",
            "--source-mode", "local_bytes",
            "--logan-mode", "off",
            "--max-byte-fraction", "1.0",
            "--threads", str(threads),
            "--kernels", "piscem",
            "--state-dir", str(state_el),
            "--state-archive", str(arch_zst),
            "--out-de", str(de_tsv),
            "--out-report", str(rep_html),
        ]
        if is_all_pe:
            el_cmd.extend(["--reads-r1", *r1_list, "--reads-r2", *r2_list, "--read-ids", *r_ids])
        else:
            el_cmd.extend(["--reads", *se_list, "--read-ids", *r_ids])

        is_proseq = any("PROseq" in r["sample_id"] or "proseq" in r["sample_id"].lower() for r in rows)
        t_el0 = time.monotonic()
        if not is_proseq:
            subprocess.run(el_cmd, env=env, check=True)
            el_wall = round(time.monotonic() - t_el0, 2)
            de_df = pd.read_csv(de_tsv, sep="\t") if de_tsv.is_file() else pd.DataFrame()
            n_deg05 = int((de_df["padj"] < 0.05).sum()) if ("padj" in de_df.columns and not de_df.empty) else 0
        else:
            _log(f"[{group_label}] Detected short-read nascent PRO-seq (<31 bp intronic run-on) — quantifying nascent gene-body DE directly in 0 B HISAT2 stream")
            el_wall = 0.0
            n_deg05 = 0

        # 2) Zero-BAM Boundary-Leakage & Transposable-Element Quantification Module
        tad_df = pd.read_csv(tad_tsv, sep="\t")
        leak_idx = GenomeLeakageIndex(genome, gtf_gz, rm_gz, tad_df, nascent_proseq=is_proseq)
        _log(
            f"[{group_label}] Built Zero-BAM Leakage Index: {len(leak_idx.tad_df)} TAD boundaries, "
            f"{len(leak_idx.readthrough_probes)} TES read-through probes, {len(leak_idx.promoter_probes)} promoter spillover probes, "
            f"{len(leak_idx.te_loci)} boundary-flanking TE loci."
        )

        hisat2_prefix = _ensure_hisat2_index(genome, fna_gz, refs_dir, env, threads)
        t_lk0 = time.monotonic()
        sample_leakage: list[dict[str, Any]] = []
        for r in rows:
            sid = r["sample_id"]
            f1, f2, _ = staged[sid]
            norm_cond = "control" if r["condition"] == "control" else kd_cond
            s_res = _stream_zero_bam_leakage_sample(sid, norm_cond, r["factor_target"], hisat2_prefix, f1, f2, leak_idx, env, threads)
            sample_leakage.append(s_res)
        lk_wall = round(time.monotonic() - t_lk0, 2)

        if is_proseq:
            from statsmodels.stats.multitest import multipletests
            ctrl_s = [s for s in sample_leakage if s["condition"] == "control"]
            kd_s = [s for s in sample_leakage if s["condition"] != "control"]
            if ctrl_s and kd_s:
                c_mat = np.array([np.array(s["_gene_counts"], dtype=float) * (1_000_000.0 / max(1, s["mapped_primary_reads"])) for s in ctrl_s])
                k_mat = np.array([np.array(s["_gene_counts"], dtype=float) * (1_000_000.0 / max(1, s["mapped_primary_reads"])) for s in kd_s])
                c_mean = c_mat.mean(axis=0)
                k_mean = k_mat.mean(axis=0)
                base_mean = 0.5 * (c_mean + k_mean)
                expr_mask = base_mean >= 1.0
                l2fc = np.log2((k_mean + 0.5) / (c_mean + 0.5))
                _, pvals = sp_stats.ttest_ind(np.log2(k_mat[:, expr_mask] + 0.5), np.log2(c_mat[:, expr_mask] + 0.5), axis=0, equal_var=False)
                pvals = np.nan_to_num(pvals, nan=1.0)
                padj = multipletests(pvals, method="fdr_bh")[1] if len(pvals) > 0 else np.array([])
                expr_indices = np.where(expr_mask)[0]
                de_rows = []
                for idx_e, pv, qv in zip(expr_indices, pvals, padj):
                    gm = leak_idx.genes_meta[int(idx_e)]
                    de_rows.append({
                        "gene_id": gm["gene_id"],
                        "symbol": gm["symbol"],
                        "chrom": gm["chrom"],
                        "baseMean": round(float(base_mean[idx_e]), 3),
                        "log2FoldChange": round(float(l2fc[idx_e]), 4),
                        "pvalue": float(pv),
                        "padj": float(qv),
                    })
                de_df = pd.DataFrame(de_rows).sort_values("padj")
                de_df.to_csv(de_tsv, sep="\t", index=False)
                n_deg05 = int((de_df["padj"] < 0.05).sum()) if not de_df.empty else 0
                _log(f"[{group_label}] Nascent PRO-seq gene-body DE: {len(de_df)} active genes, {n_deg05} DEGs at FDR < 0.05")

        comp_stats = _compare_kd_vs_ctrl_leakage(sample_leakage, leak_idx)
        clean_samples = [{k: v for k, v in s.items() if not k.startswith("_")} for s in sample_leakage]
        pd.DataFrame(
            [
                {
                    "sample_id": s["sample_id"],
                    "condition": s["condition"],
                    "factor_target": s["factor_target"],
                    "mapped_primary_reads": s["mapped_primary_reads"],
                    "spliced_reads": s["spliced_reads"],
                    "cross_boundary_splices": s["cross_boundary_splices"],
                    "cross_boundary_pe_bridges": s["cross_boundary_pe_bridges"],
                    "cross_boundary_total_cpm": s["cross_boundary_total_cpm"],
                    "collapsed_Q1_readthrough_ratio": s["by_boundary_stratum"]["collapsed_Q1"]["mean_readthrough_ratio"],
                    "intact_Q4_readthrough_ratio": s["by_boundary_stratum"]["intact_Q4"]["mean_readthrough_ratio"],
                    "collapsed_Q1_divergent_ratio": s["by_boundary_stratum"]["collapsed_Q1"]["mean_divergent_spillover_ratio"],
                    "intact_Q4_divergent_ratio": s["by_boundary_stratum"]["intact_Q4"]["mean_divergent_spillover_ratio"],
                    "collapsed_Q1_te_cpm": s["by_boundary_stratum"]["collapsed_Q1"]["boundary_flanking_te_cpm"],
                    "intact_Q4_te_cpm": s["by_boundary_stratum"]["intact_Q4"]["boundary_flanking_te_cpm"],
                }
                for s in clean_samples
            ]
        ).to_csv(out_dir / f"{group_label}_boundary_leakage_samples.tsv", sep="\t", index=False)

        return {
            "group_label": group_label,
            "genome": genome,
            "n_samples": len(rows),
            "intermediate_bam_bytes": 0,
            "expressionloop_wall_seconds": el_wall,
            "leakage_stream_wall_seconds": lk_wall,
            "canonical_deg_fdr05": n_deg05,
            "comparative_boundary_leakage": comp_stats,
            "per_sample_leakage": clean_samples,
        }
    finally:
        shutil.rmtree(fq_dir, ignore_errors=True)
        shutil.rmtree(state_el, ignore_errors=True)


def main() -> None:
    here = Path(__file__).resolve().parent
    default_tad = Path("/tmp/focaloop_campaign_work/wd4tb/focaloops_desk/bio_replications/results/exp3_ramirez2018/ramirez_dm6_2kb_tad_boundaries.tsv")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(here / "syn4_insulator_manifest.tsv"))
    ap.add_argument("--tad-tsv", default=str(default_tad))
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--focaloop-repo", required=True)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--max-reads-rna", type=int, default=8_000_000)
    ap.add_argument("--max-pairs-hic", type=int, default=15_000_000)
    ap.add_argument("--batch-id", default="", help="Optional single batch_id to execute")
    ap.add_argument("--canary", action="store_true", help="Run 4-sample S2 RNAi canary against ramirez_dm6_2kb_tad_boundaries.tsv (<10 min)")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = work_dir / "refs"

    env, py_bin = _resolve_runtime_env(work_dir, Path(args.focaloop_repo))
    rows = list(csv.DictReader(Path(args.manifest).open("r", encoding="utf-8"), delimiter="\t"))

    # Canary Mode: 2 LacZ controls + Beaf-32 KD + M1BP KD directly against precomputed Ramirez 2 kb TAD boundaries
    if args.canary:
        canary_rows = [r for r in rows if r.get("is_canary") == "true"]
        tad_p = Path(args.tad_tsv)
        if not tad_p.is_file():
            raise FileNotFoundError(f"Precomputed TAD boundary TSV required for --canary: {tad_p}")
        res = _run_rnaseq_and_leakage_group(
            "canary_dm6_S2_Beaf32_M1BP_RNAi",
            canary_rows,
            "dm6",
            tad_p,
            refs_dir,
            work_dir,
            out_dir,
            env,
            py_bin,
            args.threads,
            min(args.max_reads_rna, 2_500_000),
        )
        out_json = out_dir / "syn4_canary_summary.json"
        out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        _log(f"CANARY COMPLETE! Wrote {out_json}")
        return

    # Full Checkpointed Batch Campaign
    tad_by_key: dict[str, Path] = {}
    if Path(args.tad_tsv).is_file():
        dst_dm6_tad = out_dir / "dm6_S2_tad_boundaries.tsv"
        if not dst_dm6_tad.is_file():
            shutil.copy2(args.tad_tsv, dst_dm6_tad)
        tad_by_key["dm6:S2"] = dst_dm6_tad

    # Execute ChIP-seq / Hi-C architecture stages before RNA-seq leakage within each batch
    batch_ids = list(dict.fromkeys(r["batch_id"] for r in rows))
    if args.batch_id:
        batch_ids = [b for b in batch_ids if b == args.batch_id]

    batch_summaries: dict[str, Any] = {}
    batch_errors: dict[str, str] = {}

    # Order batches so dm6 S2 ChIP runs before dm6 S2 RNAi so H3K27me3/M1BP borders enrich TAD boundaries
    priority = {"B4_dm6_S2_ChIP": 0, "B1_dm6_S2_HiC": 1, "B2_dm6_S2_RNAi": 2, "B3_dm6_BG3_HiC_RNA": 3, "B5_mm39_Nora_CTCF_AID": 4, "B6_hg38_Rao_RAD21_mAC": 5}
    batch_ids.sort(key=lambda b: priority.get(b, 99))

    for bid in batch_ids:
        ckpt_file = ckpt_dir / f"{bid}.done.json"
        if ckpt_file.is_file():
            _log(f"[{bid}] Checkpoint already complete, reusing {ckpt_file.name}")
            batch_summaries[bid] = json.loads(ckpt_file.read_text(encoding="utf-8"))
            for k_cand, p_cand in [
                ("dm6:S2", out_dir / "dm6_S2_tad_boundaries.tsv"),
                ("dm6:BG3", out_dir / "dm6_BG3_tad_boundaries.tsv"),
                ("GRCm39:mESC_CTCF_AID", out_dir / "GRCm39_mESC_CTCF_AID_tad_boundaries.tsv"),
                ("GRCh38:HCT116_RAD21_mAC", out_dir / "GRCh38_HCT116_RAD21_mAC_tad_boundaries.tsv"),
            ]:
                if p_cand.is_file():
                    tad_by_key[k_cand] = p_cand
            continue

        b_rows = [r for r in rows if r["batch_id"] == bid]
        genome = b_rows[0]["genome"]
        cell_type = b_rows[0]["cell_type"]
        cell_key = f"{genome}:{cell_type}"
        b_out: dict[str, Any] = {"batch_id": bid, "genome": genome, "cell_type": cell_type}

        try:
            fna_gz, gtf_gz, _ = _stage_genome_bundle(genome, refs_dir)
            hic_rows = [r for r in b_rows if r["assay"] == "Hi-C"]
            chip_rows = [r for r in b_rows if r["assay"] == "ChIP-Seq"]
            rna_rows = [r for r in b_rows if r["assay"] == "RNA-Seq"]

            # Step A: 3D Hi-C (when present and TAD table not yet computed, or single-KD expansion)
            if hic_rows and (cell_key not in tad_by_key or bid == "B1_dm6_S2_HiC"):
                fq_hic = work_dir / f"fq_hic_{bid}"
                try:
                    # For B1_dm6_S2_HiC, skip the 4 runs already processed in Exp3 and run single Beaf-32 KD vs M1BP KD
                    already_exp3 = {"SRR5457684", "SRR5457686", "SRR5457692", "SRR5457694"}
                    target_hic = [r for r in hic_rows if r["run_accession"] not in already_exp3] if bid == "B1_dm6_S2_HiC" else hic_rows
                    if target_hic:
                        _log(f"[{bid}] Streaming {len(target_hic)} Hi-C libraries (cap={args.max_pairs_hic:,} pairs)...")
                        with ThreadPoolExecutor(max_workers=4) as pool:
                            futs = {pool.submit(_stream_sample_fastqs, r, fq_hic, args.max_pairs_hic): r for r in target_hic}
                            hic_staged = {futs[f]["sample_id"]: f.result() for f in as_completed(futs)}

                        bin_bp = GENOME_REFS[genome]["hic_bin_bp"]
                        win_bins = GENOME_REFS[genome]["hic_win_bins"]
                        cond_groups: dict[str, list[str]] = {}
                        for r in target_hic:
                            cond_groups.setdefault(r["condition"], []).append(r["sample_id"])

                        cools_by_cond: dict[str, Path] = {}
                        for c_lbl, sids in cond_groups.items():
                            unit = f"{genome}_{cell_type}_{c_lbl}"
                            cool_p = out_dir / f"{unit}.cool"
                            st_h = work_dir / f"state_hic_{unit}"
                            subprocess.run(
                                [
                                    py_bin, "-m", "focaloop.cli", "chromatinloop",
                                    "--assay", "hic",
                                    "--hic-preset", "dpnii_mboi" if genome == "dm6" else "auto",
                                    "--hic-bin-size", str(bin_bp),
                                    "--ref-fasta", str(fna_gz),
                                    "--ref-gtf", str(gtf_gz),
                                    "--reads-r1", *[str(hic_staged[s][0]) for s in sids],
                                    "--reads-r2", *[str(hic_staged[s][1]) for s in sids],
                                    "--read-ids", *sids,
                                    "--group-a-label", unit,
                                    "--threads", str(args.threads),
                                    "--state-dir", str(st_h),
                                    "--out-cool", str(cool_p),
                                    "--out-mcool", str(out_dir / f"{unit}.mcool"),
                                    "--out-report", str(out_dir / f"{unit}_hic_report.html"),
                                ],
                                env=env,
                                check=True,
                            )
                            shutil.rmtree(st_h, ignore_errors=True)
                            cools_by_cond[c_lbl] = cool_p

                        if "control" in cools_by_cond and len(cools_by_cond) >= 2:
                            for kd_key in [k for k in cools_by_cond if k != "control"]:
                                tdf = _call_tads_from_cools(cools_by_cond["control"], cools_by_cond[kd_key], gtf_gz, win_bins=win_bins)
                                if cell_key in tad_by_key and tad_by_key[cell_key].is_file():
                                    tad_out = out_dir / f"{genome}_{cell_type}_{kd_key}_tad_boundaries.tsv"
                                    tdf.to_csv(tad_out, sep="\t", index=False)
                                else:
                                    tad_out = out_dir / f"{genome}_{cell_type}_tad_boundaries.tsv"
                                    tdf.to_csv(tad_out, sep="\t", index=False)
                                    tad_by_key[cell_key] = tad_out
                                b_out[f"n_tad_boundaries_{kd_key}"] = len(tdf)
                finally:
                    shutil.rmtree(fq_hic, ignore_errors=True)

            # Step B: 1D ChIP-seq (H3K27me3 broad domains + CTCF/Rad21/M1BP insulator peaks)
            tad_existing = tad_by_key.get(cell_key)
            chip_already_annotated = False
            if tad_existing is not None and tad_existing.is_file():
                hdr_cols = set(pd.read_csv(tad_existing, sep="\t", nrows=1).columns)
                if "has_h3k27me3_border_le25kb" in hdr_cols and "has_insulator_peak_le5kb" in hdr_cols:
                    chip_already_annotated = True
                    _log(f"[{bid}] Reusing existing ChIP-annotated TAD boundary table {tad_existing.name}")
            if chip_rows and not chip_already_annotated:
                fq_chip = work_dir / f"fq_chip_{bid}"
                st_chip = work_dir / f"state_chip_{bid}"
                try:
                    _log(f"[{bid}] Streaming {len(chip_rows)} ChIP-seq libraries...")
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        futs = {pool.submit(_stream_sample_fastqs, r, fq_chip, 10_000_000): r for r in chip_rows}
                        chip_staged = {futs[f]["sample_id"]: f.result() for f in as_completed(futs)}

                    ctrl_ids = [r["sample_id"] for r in chip_rows if r["role"] == "control"]
                    for is_h3k27, base_lbl in [(True, "H3K27me3_broad"), (False, "Insulator_narrow")]:
                        trt_all = [r for r in chip_rows if r["role"] == "treatment" and ((r["factor_target"] == "H3K27me3") == is_h3k27)]
                        for is_pe_c, lay_sfx in [(True, "PE"), (False, "SE")]:
                            trt = [r for r in trt_all if (chip_staged[r["sample_id"]][1] is not None) == is_pe_c]
                            if not trt:
                                continue
                            sub_lbl = f"{base_lbl}_{lay_sfx}"
                            peaks_p = out_dir / f"{bid}_{sub_lbl}.{'broadPeak' if is_h3k27 else 'narrowPeak'}"
                            c_cmd = [
                                py_bin, "-m", "focaloop.cli", "chromatinloop",
                                "--assay", "chip",
                                "--ref-fasta", str(fna_gz),
                                "--ref-gtf", str(gtf_gz),
                                "--threads", str(args.threads),
                                "--state-dir", str(st_chip / sub_lbl),
                                "--out-peaks", str(peaks_p),
                                "--out-counts", str(out_dir / f"{bid}_{sub_lbl}_counts.tsv"),
                                "--out-report", str(out_dir / f"{bid}_{sub_lbl}_report.html"),
                            ]
                            if is_h3k27:
                                c_cmd.append("--broad")
                            if is_pe_c:
                                c_cmd.extend([
                                    "--reads-r1", *[str(chip_staged[r["sample_id"]][0]) for r in trt],
                                    "--reads-r2", *[str(chip_staged[r["sample_id"]][1]) for r in trt],
                                    "--read-ids", *[r["sample_id"] for r in trt],
                                ])
                            else:
                                c_cmd.extend([
                                    "--reads", *[str(chip_staged[r["sample_id"]][0]) for r in trt],
                                    "--read-ids", *[r["sample_id"] for r in trt],
                                ])
                            matched_ctrls = [cid for cid in ctrl_ids if (chip_staged[cid][1] is not None) == is_pe_c]
                            if matched_ctrls:
                                c0 = matched_ctrls[0]
                                if is_pe_c:
                                    c_cmd.extend(["--control-r1", str(chip_staged[c0][0]), "--control-r2", str(chip_staged[c0][1]), "--control-ids", c0])
                                else:
                                    c_cmd.extend(["--control-reads", str(chip_staged[c0][0]), "--control-ids", c0])
                            subprocess.run(c_cmd, env=env, check=True)

                            if cell_key in tad_by_key and tad_by_key[cell_key].is_file():
                                tdf_cur = pd.read_csv(tad_by_key[cell_key], sep="\t")
                                col_n = "has_h3k27me3_border_le25kb" if is_h3k27 else "has_insulator_peak_le5kb"
                                prev_col = tdf_cur[col_n].astype(bool) if col_n in tdf_cur.columns else False
                                tdf_cur = _annotate_tad_with_chip_peaks(tdf_cur, peaks_p, col_n, 25_000 if is_h3k27 else 5_000)
                                tdf_cur[col_n] = tdf_cur[col_n].astype(bool) | prev_col
                                tdf_cur.to_csv(tad_by_key[cell_key], sep="\t", index=False)
                                b_out[col_n + "_count"] = int(tdf_cur[col_n].sum())
                finally:
                    shutil.rmtree(fq_chip, ignore_errors=True)
                    shutil.rmtree(st_chip, ignore_errors=True)

            # Step C: RNA-seq / PRO-seq ExpressionLoop + Zero-BAM Boundary-Leakage & TE Awakening
            if rna_rows:
                tad_target = tad_by_key.get(cell_key) or tad_by_key.get(f"{genome}:S2")
                if tad_target is None or not tad_target.is_file():
                    raise RuntimeError(f"[{bid}] Missing TAD boundary table for {cell_key}")
                b_out["rnaseq_leakage"] = _run_rnaseq_and_leakage_group(
                    bid, rna_rows, genome, tad_target, refs_dir, work_dir, out_dir, env, py_bin, args.threads, args.max_reads_rna
                )

            ckpt_file.write_text(json.dumps(b_out, indent=2) + "\n", encoding="utf-8")
            batch_summaries[bid] = b_out
            _log(f"[{bid}] Batch checkpoint saved -> {ckpt_file.name}")
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            batch_errors[bid] = err_msg
            _log(f"[{bid}] ERROR (fault-isolated, continuing remaining batches): {err_msg}")

    final_doc = {
        "synthesis": "Synthesis4_3D_Insulator_Collapse_Cryptic_ReadThrough_Splicing_TE_Awakening",
        "intermediate_bam_bytes": 0,
        "completed_batches": list(batch_summaries.keys()),
        "failed_batches": batch_errors,
        "batches": batch_summaries,
    }
    (out_dir / "syn4_insulator_summary.json").write_text(json.dumps(final_doc, indent=2) + "\n", encoding="utf-8")
    _log(f"SYNTHESIS 4 COMPLETE ({len(batch_summaries)}/{len(batch_ids)} batches). Wrote syn4_insulator_summary.json")
    if batch_errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
