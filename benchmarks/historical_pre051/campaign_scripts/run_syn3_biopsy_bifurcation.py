#!/usr/bin/env python3
"""Synthesis 3 (focaloops-4 Stage B): Dual Host-Transcriptome + Active Mucosal Pathobiome/AMR Biopsy Bifurcation.

Processes checkpoints of 20 single clinical mucosal RNA-seq libraries at a time (0 B intermediate BAMs,
deleting raw FASTQs immediately after each batch) across 300 verified human biopsies:
  1. Pediatric RISK treatment-naive ileal mucosal biopsies (Haberman et al. JCI 2014, PRJNA248469: CD, UC, non-IBD)
  2. Pediatric PROTECT treatment-naive rectal mucosal biopsies (Haberman et al. Nat Comm 2019, PRJNA429769: UC, non-IBD)
  3. Acute respiratory viral infection & COVID-19 clinical lung biopsies (Blanco-Melo et al. Cell 2020, PRJNA615032:
     SARS-CoV-2, SARS-CoV-2 + Ruxolitinib, IAV, RSV, HPIV3, IFNB, Mock)

Every biopsy library is simultaneously bifurcated through:
  - ExpressionLoop (GRCh38 host epithelial/immune modules: DUOX2, NOX1, LCN2, S100A8/A9, IL17A, IFNG,
    IFNB1, IFNL1-3, CXCL1-10, APOA1)
  - MetaLoop --mode shotgun (--host-fasta GRCh38 stripping human RNA and profiling active non-human
    mucosal bacterial/fungal species, metabolic/oxidative-stress pathways, and expressed AMR efflux/beta-lactamase genes)

Across all completed checkpoints, computes FDR-controlled single-biopsy Spearman rank coupling networks
and multivariable two-part MaAsLin3 host-module x active-pathobiome/AMR models.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import json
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
import pyarrow.parquet as pq
from scipy import stats as sp_stats
from statsmodels.stats.multitest import multipletests


_ORIG_GETADDRINFO = socket.getaddrinfo
socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _ORIG_GETADDRINFO(h, p, socket.AF_INET, t, pr, fl)

GRCH38_FA_URL = "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GCF_000001405.40_GRCh38.p14/GCF_000001405.40_GRCh38.p14_genomic.fna.gz"
GRCH38_GTF_URL = "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GCF_000001405.40_GRCh38.p14/GCF_000001405.40_GRCh38.p14_genomic.gtf.gz"

HOST_MODULES: dict[str, list[str]] = {
    "Oxidative_Burst_DUOX2_NOX1": ["DUOX2", "DUOXA2", "NOX1", "NOS2"],
    "Antimicrobial_Calprotectin_LCN2_S100": ["LCN2", "S100A8", "S100A9", "REG1A", "REG1B", "DEFB4A", "PI3"],
    "Th17_Th1_Cytokine_IL17A_IFNG": ["IL17A", "IL17F", "IL22", "IFNG", "TNF", "IL1B", "IL6"],
    "TypeI_III_Interferon_IFNB_IFNL": ["IFNB1", "IFNL1", "IFNL2", "IFNL3", "ISG15", "MX1", "OAS1", "IFIT1", "IFIT3", "RSAD2", "IRF7"],
    "Chemokine_Recruitment_CXCL1_10": ["CXCL1", "CXCL2", "CXCL3", "CXCL5", "CXCL8", "CXCL9", "CXCL10", "CXCL11", "CCL20"],
    "Enterocyte_BrushBorder_APOA1": ["APOA1", "APOA4", "APOB", "FABP6", "SLC10A2", "VIL1", "MUC2"],
}
KEY_PANEL_GENES = sorted({g for gs in HOST_MODULES.values() for g in gs})


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [SYN3] {msg}", flush=True)


def _resolve_runtime_env(work_dir: Path, out_dir: Path, focaloop_repo: Path) -> tuple[dict[str, str], str]:
    tmp_dir = work_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    prebuilt_nc = Path("/tmp/focaloop_campaign_work")
    native_cache = prebuilt_nc if prebuilt_nc.is_dir() else (work_dir / "native_cache")
    native_cache.mkdir(parents=True, exist_ok=True)
    os.chmod(native_cache, 0o700)
    shared_db = out_dir / "_shared_db_cache"
    shared_db.mkdir(parents=True, exist_ok=True)
    os.chmod(shared_db, 0o700)

    env = os.environ.copy()
    extra_bins = [
        "/tmp/focaloop_campaign_work",
        "/tmp/focaloop_campaign_work/bin",
        "/mnt/vgp_inputs/stream_overlay/bin",
        "/mnt/vgp_inputs/env/bin",
        "/mnt/vgp_inputs/sra_env/bin",
        "/tmp/focaloop_campaign_work/panexpr_env/bin",
    ]
    env["PATH"] = ":".join([p for p in extra_bins if Path(p).is_dir()] + [env.get("PATH", "")])
    env["PYTHONPATH"] = f"{focaloop_repo}:{env.get('PYTHONPATH', '')}"
    env["TMPDIR"] = str(tmp_dir)
    env["FOCALOOP_NATIVE_CACHE"] = str(native_cache)
    env["FOCALOOP_BIN_CACHE"] = str(native_cache)
    env["FOCALOOP_DB_CACHE_DIR"] = str(shared_db)
    env["FOCALOOP_PORTABLE_ISA"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    py_cands = ["/tmp/focaloop_campaign_work/bin/python3", "/mnt/vgp_inputs/env/bin/python3.12", sys.executable]
    py_bin = next((p for p in py_cands if Path(p).is_file() and os.access(p, os.X_OK)), sys.executable)
    return env, py_bin


def _dl_file(url: str, dst: Path, min_bytes: int = 50_000) -> Path:
    if dst.is_file() and dst.stat().st_size >= min_bytes:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(6):
        tmp.unlink(missing_ok=True)
        rc = subprocess.run(["curl", "-4", "-sSL", "--http1.1", "--fail", "--retry", "4", "-o", str(tmp), url], check=False)
        if rc.returncode == 0 and tmp.is_file() and tmp.stat().st_size >= min_bytes:
            tmp.replace(dst)
            return dst
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url}")


def _stage_grch38_refs(refs_dir: Path) -> tuple[Path, Path]:
    fa_cands = [
        Path("/tmp/focaloop_campaign_work/refs/GRCh38.p14.fna.gz"),
        refs_dir / "GRCh38.p14.fna.gz",
    ]
    fa = next((p for p in fa_cands if p.is_file() and p.stat().st_size > 100_000_000), None)
    if fa is None:
        fa = _dl_file(GRCH38_FA_URL, refs_dir / "GRCh38.p14.fna.gz", min_bytes=100_000_000)

    gtf_cands = [
        Path("/tmp/focaloop_campaign_work/refs/GRCh38.p14.gtf.gz"),
        refs_dir / "GRCh38.p14.gtf.gz",
    ]
    gtf = next((p for p in gtf_cands if p.is_file() and p.stat().st_size > 10_000_000), None)
    if gtf is None:
        gtf = _dl_file(GRCH38_GTF_URL, refs_dir / "GRCh38.p14.gtf.gz", min_bytes=10_000_000)
    return fa, gtf


def _build_gtf_symbol_lookup(gtf_gz: Path) -> dict[str, str]:
    gid_to_sym: dict[str, str] = {}
    with gzip.open(gtf_gz, "rt", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if not ln or ln.startswith("#"):
                continue
            cols = ln.split("\t")
            if len(cols) < 9 or cols[2] not in ("gene", "transcript"):
                continue
            attr = cols[8]
            mg = re.search(r'gene_id "([^"]+)"', attr)
            ms = re.search(r'(?:gene_name|gene) "([^"]+)"', attr)
            if mg:
                gid = mg.group(1)
                gid_to_sym[gid] = ms.group(1) if ms else gid
    return gid_to_sym


def _safe_read_tsv(path: Path, **kwargs: Any) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size <= 2:
        return pd.DataFrame()
    try:
        return pd.read_csv(path, sep="\t", **kwargs)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


RESP_VIRAL_NCBI_NUCS = [
    ("d__Virus|f__Coronaviridae|s__SARS_CoV_2", "NC_045512.2"),
    ("d__Virus|f__Pneumoviridae|s__Human_RSV_A", "NC_038235.1"),
    ("d__Virus|f__Paramyxoviridae|s__Human_Parainfluenza_3", "NC_001796.2"),
    ("d__Virus|f__Orthomyxoviridae|s__Influenza_A_H1N1", "NC_002019.1"),
    ("d__Virus|f__Orthomyxoviridae|s__Influenza_A_H1N1", "NC_002023.1"),
    ("d__Virus|f__Orthomyxoviridae|s__Influenza_A_H1N1", "NC_002021.1"),
]


def _ensure_mucosal_metatx_taxa_fasta(shared_dir: Path, focaloop_repo: Path) -> Path:
    """Build a unified bacterial 16S/23S + fungal ITS + shotgun marker + respiratory viral reference FASTA for mucosal RNA-seq."""
    out_fa = shared_dir / "mucosal_active_pathobiome_markers.fasta"
    if out_fa.is_file() and out_fa.stat().st_size > 1_500_000:
        return out_fa
    shared_dir.mkdir(parents=True, exist_ok=True)
    data_dir = focaloop_repo / "focaloop" / "metaloop" / "data"
    tmp_fa = out_fa.with_suffix(".tmp.fa")
    idx_n = 0
    with open(tmp_fa, "w", encoding="utf-8") as fo:
        # 1) Prokaryotic 16S SSU + 23S LSU rRNA (active bacterial/archaeal ribosomes in mucosal biopsies)
        for rna_fn in ("silva_ssu_compact.tsv.gz", "silva_lsu_compact.tsv.gz"):
            p_gz = data_dir / rna_fn
            if not p_gz.is_file():
                continue
            with gzip.open(p_gz, "rt", encoding="utf-8", errors="replace") as fh:
                hdr_cols = fh.readline().rstrip("\r\n").split("\t")
                col_i = {c: i for i, c in enumerate(hdr_cols)}
                for ln in fh:
                    parts = ln.rstrip("\r\n").split("\t")
                    if len(parts) < len(hdr_cols):
                        continue
                    king = parts[col_i.get("Kingdom", 1)].strip()
                    fam = re.sub(r"[^A-Za-z0-9_]+", "_", parts[col_i.get("Family", 5)].strip()).strip("_")
                    gen = re.sub(r"[^A-Za-z0-9_]+", "_", parts[col_i.get("Genus", 6)].strip()).strip("_")
                    seq = parts[col_i.get("sequence", -1)].strip().upper()
                    if king not in ("Bacteria", "Archaea") or not gen or len(seq) < 200:
                        continue
                    if any(bad in fam.lower() or bad in gen.lower() for bad in ("mitochondri", "chloroplast", "uncultured")):
                        continue
                    idx_n += 1
                    fo.write(f">rRNA_{idx_n}|d__{king}_f__{fam}_g__{gen}\n{seq}\n")

        # 2) Fungal ITS (mucosal mycobiome: Candida, Malassezia, Saccharomyces, Aspergillus, etc.)
        its_gz = data_dir / "unite_its_compact.tsv.gz"
        if its_gz.is_file():
            with gzip.open(its_gz, "rt", encoding="utf-8", errors="replace") as fh:
                hdr_cols = fh.readline().rstrip("\r\n").split("\t")
                col_i = {c: i for i, c in enumerate(hdr_cols)}
                for ln in fh:
                    parts = ln.rstrip("\r\n").split("\t")
                    if len(parts) < len(hdr_cols):
                        continue
                    fam = re.sub(r"[^A-Za-z0-9_]+", "_", parts[col_i.get("Family", 5)].strip()).strip("_")
                    gen = re.sub(r"[^A-Za-z0-9_]+", "_", parts[col_i.get("Genus", 6)].strip()).strip("_")
                    seq = parts[col_i.get("sequence", -1)].strip().upper()
                    if not gen or len(seq) < 150:
                        continue
                    idx_n += 1
                    fo.write(f">ITS_{idx_n}|d__Fungi_f__{fam}_g__{gen}\n{seq}\n")

        # 3) Bundled shotgun species markers
        sm_gz = data_dir / "shotgun_species_markers.fasta.gz"
        if sm_gz.is_file():
            with gzip.open(sm_gz, "rt", encoding="utf-8", errors="replace") as fh:
                cur_h = ""
                for ln in fh:
                    if ln.startswith(">"):
                        raw = ln[1:].strip().split()[0]
                        ps = raw.split("|")
                        clade = ps[1] if len(ps) >= 2 else ps[0]
                        idx_n += 1
                        cur_h = f">SM_{idx_n}|d__Bacteria_{clade}"
                        fo.write(cur_h + "\n")
                    elif cur_h:
                        fo.write(ln.strip().upper() + "\n")

        # 4) Respiratory viral genomes (SARS-CoV-2, RSV-A, HPIV3, Influenza A) from NCBI E-utilities
        for v_lbl, acc in RESP_VIRAL_NCBI_NUCS:
            v_clean = v_lbl.replace("|", "_")
            url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id={acc}&rettype=fasta&retmode=text"
            rc = subprocess.run(["curl", "-4", "-sSL", "--retry", "3", url], capture_output=True, text=True, check=False)
            if rc.returncode == 0 and ">" in rc.stdout:
                seq_lines = [x.strip().upper() for x in rc.stdout.splitlines() if x and not x.startswith(">")]
                vseq = "".join(seq_lines)
                if len(vseq) >= 800:
                    idx_n += 1
                    fo.write(f">VIR_{idx_n}|{v_clean}\n{vseq}\n")

    tmp_fa.replace(out_fa)
    return out_fa


def _profile_mucosal_metatx_from_clean_fastqs(
    sids: list[str],
    staged: dict[str, tuple[Path, Path | None, int]],
    clean_fq_dir: Path,
    b_dir: Path,
    batch_id: str,
    shared_dir: Path,
    focaloop_repo: Path,
) -> float:
    """Quantify active mucosal bacteria, fungi, respiratory viruses, pathways, and AMR transcripts on GRCh38-depleted RNA."""
    sys.path.insert(0, str(focaloop_repo))
    from focaloop.metaloop.native import load_meta_core

    lib, _ = load_meta_core()
    taxa_fa = _ensure_mucosal_metatx_taxa_fasta(shared_dir, focaloop_repo)
    data_dir = focaloop_repo / "focaloop" / "metaloop" / "data"
    func_fa = data_dir / "functional_pathways_compact.fasta.gz"
    amr_fa = data_dir / "amr_argnorm_compact.fasta.gz"
    vf_fa = data_dir / "vfdb_core_compact.fasta.gz"

    # Parse pathway & AMR headers once
    func_hdr: dict[str, tuple[str, str]] = {}
    if func_fa.is_file():
        with gzip.open(func_fa, "rt", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if ln.startswith(">"):
                    raw = ln[1:].strip().split()[0]
                    ps = raw.split("|")
                    func_hdr[raw] = (ps[1] if len(ps) > 1 else "PWY_CORE", ps[2] if len(ps) > 2 else "Core_pathway")

    amr_hdr: dict[str, tuple[str, str, str]] = {}
    for pnl, p_gz in (("AMR", amr_fa), ("VFDB", vf_fa)):
        if p_gz.is_file():
            with gzip.open(p_gz, "rt", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    if ln.startswith(">"):
                        raw = ln[1:].strip().split()[0]
                        ps = raw.split("|")
                        g_sym = ps[0]
                        d_cls = ps[2] if len(ps) > 2 else (ps[1] if len(ps) > 1 else pnl)
                        amr_hdr[f"{pnl}::{raw}"] = (pnl, d_cls, g_sym)

    qc_rows: list[dict[str, Any]] = []
    taxa_cpm_map: dict[str, dict[str, float]] = {}
    pwy_cpm_map: dict[str, dict[str, float]] = {}
    pwy_names: dict[str, str] = {}
    amr_rows: list[dict[str, Any]] = []

    clean_files = list(clean_fq_dir.glob("*_clean_R1.fastq.gz"))
    tmp_hits = clean_fq_dir / "_tmp_hits.tsv"

    for sid in sids:
        raw_f1, raw_f2, tot_reads = staged[sid]
        tot_reads = max(1, tot_reads)
        safe_tok = re.sub(r"[^A-Za-z0-9_.-]+", "_", sid)
        c_r1 = next((p for p in clean_files if p.name.endswith(f"_{safe_tok}_clean_R1.fastq.gz") or safe_tok in p.name), None)
        c_r2 = Path(str(c_r1).replace("_clean_R1.fastq.gz", "_clean_R2.fastq.gz")) if c_r1 is not None else None
        if c_r2 is not None and not c_r2.is_file():
            c_r2 = None

        if c_r1 is not None and c_r1.is_file():
            nh_reads, _ = _count_valid_fastq_records(c_r1)
        else:
            c_r1, c_r2 = raw_f1, raw_f2
            nh_reads = 0

        nh_pct = round(100.0 * nh_reads / tot_reads, 4)
        qc_rows.append({"sample_id": sid, "total_reads": tot_reads, "retained_nonhost_reads": nh_reads, "nonhost_pct": nh_pct, "host_pct": round(100.0 - nh_pct, 4)})
        if c_r1 is None or not c_r1.is_file() or c_r1.stat().st_size < 100:
            continue

        scale_cpm = 1_000_000.0 / float(tot_reads)

        # A) Active mucosal bacteria (16S/23S/markers), fungi (ITS), and respiratory viruses (k=25, >=2 k-mer hits, >=42 bp covered)
        tmp_hits.unlink(missing_ok=True)
        rc = lib.meta_scan_amr_baits(
            str(taxa_fa).encode("utf-8"),
            str(c_r1).encode("utf-8"),
            str(c_r2).encode("utf-8") if c_r2 is not None else None,
            25,
            2,
            str(tmp_hits).encode("utf-8"),
        )
        if rc == 0 and tmp_hits.is_file():
            tdf = _safe_read_tsv(tmp_hits)
            if not tdf.empty and "hit_reads" in tdf.columns:
                tdf = tdf[(tdf["hit_reads"] >= 2) & (tdf["covered_bases"] >= 42) & (tdf["est_identity"] >= 0.92)]
                clade_reads: dict[str, int] = {}
                for r in tdf.itertuples(index=False):
                    ps = str(r.gene_id).split("|", 1)
                    clade = ps[1] if len(ps) == 2 else str(r.gene_id)
                    clade_reads[clade] = clade_reads.get(clade, 0) + int(r.hit_reads)
                for clade, h_cnt in clade_reads.items():
                    taxa_cpm_map.setdefault(clade, {})[sid] = round(h_cnt * scale_cpm, 4)

        # B) Active microbial metabolic & oxidative-defense pathways (k=21, >=1 read, >=42 bp covered)
        if func_fa.is_file():
            tmp_hits.unlink(missing_ok=True)
            rc_f = lib.meta_scan_amr_baits(
                str(func_fa).encode("utf-8"),
                str(c_r1).encode("utf-8"),
                str(c_r2).encode("utf-8") if c_r2 is not None else None,
                21,
                2,
                str(tmp_hits).encode("utf-8"),
            )
            if rc_f == 0 and tmp_hits.is_file():
                fdf = _safe_read_tsv(tmp_hits)
                if not fdf.empty and "hit_reads" in fdf.columns:
                    fdf = fdf[(fdf["hit_reads"] >= 1) & (fdf["covered_bases"] >= 42)]
                    for r in fdf.itertuples(index=False):
                        pid, pname = func_hdr.get(str(r.gene_id), ("PWY_CORE", "Core_pathway"))
                        pwy_names[pid] = pname
                        pwy_cpm_map.setdefault(pid, {})[sid] = round(pwy_cpm_map.get(pid, {}).get(sid, 0.0) + int(r.hit_reads) * scale_cpm, 4)

        # C) Expressed mucosal AMR & Virulence genes (k=21, >=1 read, >=42 bp covered, >=0.85 identity)
        for pnl, p_gz in (("AMR", amr_fa), ("VFDB", vf_fa)):
            if not p_gz.is_file():
                continue
            tmp_hits.unlink(missing_ok=True)
            rc_a = lib.meta_scan_amr_baits(
                str(p_gz).encode("utf-8"),
                str(c_r1).encode("utf-8"),
                str(c_r2).encode("utf-8") if c_r2 is not None else None,
                21,
                2,
                str(tmp_hits).encode("utf-8"),
            )
            if rc_a == 0 and tmp_hits.is_file():
                adf = _safe_read_tsv(tmp_hits)
                if not adf.empty and "hit_reads" in adf.columns:
                    adf = adf[(adf["hit_reads"] >= 1) & (adf["covered_bases"] >= 42) & (adf["est_identity"] >= 0.85)]
                    for r in adf.itertuples(index=False):
                        pnl_l, d_cls, g_sym = amr_hdr.get(f"{pnl}::{r.gene_id}", (pnl, pnl, str(r.gene_id)))
                        amr_rows.append(
                            {
                                "sample_id": sid,
                                "panel": pnl_l,
                                "drug_class": d_cls,
                                "gene_id": g_sym,
                                "hit_reads": int(r.hit_reads),
                                "covered_bases": int(r.covered_bases),
                                "coverage_frac": round(float(r.coverage_frac), 4),
                                "mean_depth": round(int(r.hit_reads) * scale_cpm, 4),
                            }
                        )

    qc_df = pd.DataFrame(qc_rows)
    qc_df.to_csv(b_dir / f"{batch_id}_host_depletion_qc.tsv", sep="\t", index=False)

    if taxa_cpm_map:
        ab_df = pd.DataFrame.from_dict(taxa_cpm_map, orient="index").reindex(columns=sids, fill_value=0.0).fillna(0.0)
        ab_df.index.name = "feature_id"
        ab_df.to_csv(b_dir / f"{batch_id}_microbe_abundance.tsv", sep="\t")

    if pwy_cpm_map:
        pw_df = pd.DataFrame.from_dict(pwy_cpm_map, orient="index").reindex(columns=sids, fill_value=0.0).fillna(0.0)
        pw_df.insert(0, "pathway_name", [pwy_names.get(i, i) for i in pw_df.index])
        pw_df.reset_index(names="pathway_id").to_csv(b_dir / f"{batch_id}_microbe_pathways.tsv", sep="\t", index=False)

    if amr_rows:
        pd.DataFrame(amr_rows).to_csv(b_dir / f"{batch_id}_microbe_amr.tsv", sep="\t", index=False)

    return round(float(qc_df["nonhost_pct"].mean()), 4) if not qc_df.empty else 0.0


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


def _stream_biopsy_fastq(row: dict[str, str], fq_dir: Path, max_reads: int) -> tuple[Path, Path | None, int]:
    sid = row["sample_id"]
    is_pe = row["layout"].upper() == "PAIRED" and bool(row.get("mate2_url", "").strip())
    u1 = row["run_or_url"].strip()
    u2 = row.get("mate2_url", "").strip()
    f1 = fq_dir / (f"{sid}_R1.fastq.gz" if is_pe else f"{sid}.fastq.gz")
    f2 = (fq_dir / f"{sid}_R2.fastq.gz") if is_pe else None

    fq_dir.mkdir(parents=True, exist_ok=True)
    max_lines = max_reads * 4
    targets = [(u1, f1)] + ([(u2, f2)] if (is_pe and f2 is not None) else [])
    counts: list[int] = []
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
                if vr >= 2_500:
                    if tot_l != vr * 4:
                        stmp = dst.with_suffix(".clean.gz")
                        subprocess.run(["bash", "-c", f"pigz -dc '{tmp}' | head -n {vr * 4} | pigz -p 4 -1 > '{stmp}'"], check=True)
                        tmp.unlink(missing_ok=True)
                        stmp.replace(dst)
                    else:
                        tmp.replace(dst)
                    counts.append(vr)
                    ok = True
                    break
            time.sleep(2 * (attempt + 1))
        if not ok:
            raise RuntimeError(f"Failed streaming {url} for {sid}")

    if is_pe and f2 is not None:
        n_sync = min(counts[0], counts[1])
        for dst, vr in zip((f1, f2), counts):
            if vr != n_sync:
                stmp = dst.with_suffix(".sync.gz")
                subprocess.run(["bash", "-c", f"pigz -dc '{dst}' | head -n {n_sync * 4} | pigz -p 4 -1 > '{stmp}'"], check=True)
                stmp.replace(dst)
        return f1, f2, n_sync
    return f1, None, counts[0]


def _pick_batch_contrast(b_rows: list[dict[str, str]]) -> str:
    cnts: dict[str, int] = {}
    for r in b_rows:
        c = r["condition"]
        cnts[c] = cnts.get(c, 0) + 1
    for pref_a, pref_b in [
        ("CD", "nonIBD"),
        ("UC", "nonIBD"),
        ("SARS_CoV_2", "Respiratory_Mock"),
        ("IAV", "Respiratory_Mock"),
        ("RSV", "Respiratory_Mock"),
    ]:
        if cnts.get(pref_a, 0) >= 1 and cnts.get(pref_b, 0) >= 1:
            return f"condition:{pref_a}:{pref_b}"
    top2 = [k for k, _ in sorted(cnts.items(), key=lambda kv: -kv[1])[:2]]
    if len(top2) == 2:
        return f"condition:{top2[0]}:{top2[1]}"
    return f"condition:{top2[0]}:{top2[0]}"


def _extract_host_gene_logcpm(state_el: Path, sids: list[str], gid_to_sym: dict[str, str]) -> pd.DataFrame:
    cands = [
        state_el / "panexpr_state" / "target_counts.parquet",
        state_el / "panexpr" / "target_counts.parquet",
        state_el / "target_counts.parquet",
        *sorted(state_el.rglob("target_counts.parquet")),
    ]
    pq_p = next((p for p in cands if p.is_file()), None)
    if pq_p is None:
        raise FileNotFoundError(f"Missing target_counts.parquet inside {state_el}")
    tbl = pq.read_table(pq_p, columns=["sample", "gene_id", "symbol", "effective_count"]).to_pandas()
    if tbl.empty:
        return pd.DataFrame(0.0, index=KEY_PANEL_GENES, columns=sids)
    tbl["sym_clean"] = [
        str(sym).strip() if (sym and str(sym).strip() and not str(sym).startswith("LOC")) else gid_to_sym.get(str(gid), str(gid))
        for gid, sym in zip(tbl["gene_id"], tbl["symbol"])
    ]
    gene_mat = tbl.pivot_table(index="sym_clean", columns="sample", values="effective_count", aggfunc="sum", fill_value=0.0)
    gene_mat = gene_mat.reindex(columns=sids, fill_value=0.0)
    lib_tot = gene_mat.sum(axis=0).replace(0.0, 1.0)
    cpm = gene_mat.div(lib_tot, axis=1) * 1_000_000.0
    log_cpm = np.log2(cpm + 1.0)
    return log_cpm


def _compute_host_module_scores(log_cpm: pd.DataFrame) -> pd.DataFrame:
    mod_rows: dict[str, pd.Series] = {}
    for mod_name, genes in HOST_MODULES.items():
        present = [g for g in genes if g in log_cpm.index]
        if present:
            mod_rows[mod_name] = log_cpm.loc[present].mean(axis=0)
        else:
            mod_rows[mod_name] = pd.Series(0.0, index=log_cpm.columns)
    return pd.DataFrame(mod_rows).T


def _run_checkpoint_batch(
    batch_id: str,
    b_rows: list[dict[str, str]],
    grch38_fa: Path,
    grch38_gtf: Path,
    gid_to_sym: dict[str, str],
    work_dir: Path,
    ckpt_dir: Path,
    env: dict[str, str],
    py_bin: str,
    threads: int,
    max_reads: int,
) -> dict[str, Any]:
    b_dir = ckpt_dir / batch_id
    done_json = b_dir / "batch_done.json"
    if done_json.is_file():
        _log(f"[{batch_id}] Reusing completed checkpoint ({len(b_rows)} biopsies)")
        return json.loads(done_json.read_text(encoding="utf-8"))

    b_dir.mkdir(parents=True, exist_ok=True)
    fq_dir = work_dir / f"fq_{batch_id}"
    st_el = work_dir / f"state_el_{batch_id}"
    st_ml = work_dir / f"state_ml_{batch_id}"

    try:
        _log(f"[{batch_id}] Streaming {len(b_rows)} clinical mucosal RNA-seq libraries (cap={max_reads:,} reads/biopsy)...")
        t_dl0 = time.monotonic()
        staged: dict[str, tuple[Path, Path | None, int]] = {}
        with ThreadPoolExecutor(max_workers=min(6, len(b_rows))) as pool:
            futs = {pool.submit(_stream_biopsy_fastq, r, fq_dir, max_reads): r["sample_id"] for r in b_rows}
            for fut in as_completed(futs):
                staged[futs[fut]] = fut.result()
        dl_wall = round(time.monotonic() - t_dl0, 2)

        sids = [r["sample_id"] for r in b_rows]
        pe_rows = [r for r in b_rows if staged[r["sample_id"]][1] is not None]
        se_rows = [r for r in b_rows if staged[r["sample_id"]][1] is None]

        meta_df = pd.DataFrame(
            [
                {
                    "sample_id": r["sample_id"],
                    "condition": r["condition"],
                    "cohort": r["cohort"],
                    "tissue_site": r["tissue_site"],
                    "disease_subtype": r["disease_subtype"],
                    "sex": r["sex"],
                    "streamed_reads": staged[r["sample_id"]][2],
                }
                for r in b_rows
            ]
        )
        meta_tsv = b_dir / f"{batch_id}_metadata.tsv"
        meta_df.to_csv(meta_tsv, sep="\t", index=False)

        contrast_str = _pick_batch_contrast(b_rows)

        # Pass A: ExpressionLoop on GRCh38 (0 B BAMs)
        _log(f"[{batch_id}] Running ExpressionLoop ({contrast_str}) across {len(b_rows)} biopsies...")
        el_man = b_dir / f"{batch_id}_el_manifest.tsv"
        el_m_rows = []
        for r in b_rows:
            sid = r["sample_id"]
            f1, f2, _ = staged[sid]
            el_m_rows.append(
                {
                    "sample_id": sid,
                    "condition": r["condition"],
                    "run_or_url": str(f1),
                    "mate2_url": str(f2) if f2 is not None else "",
                }
            )
        pd.DataFrame(el_m_rows).to_csv(el_man, sep="\t", index=False)

        t_el0 = time.monotonic()
        subprocess.run(
            [
                py_bin, "-m", "focaloop.cli", "expressionloop",
                "--manifest", str(el_man),
                "--ref-fasta", str(grch38_fa),
                "--ref-gtf", str(grch38_gtf),
                "--contrast", contrast_str,
                "--source-mode", "local_bytes",
                "--logan-mode", "off",
                "--max-byte-fraction", "1.0",
                "--threads", str(threads),
                "--kernels", "piscem",
                "--state-dir", str(st_el),
                "--out-de", str(b_dir / f"{batch_id}_host_de.tsv"),
                "--out-report", str(b_dir / f"{batch_id}_host_report.html"),
            ],
            env=env,
            check=True,
        )
        el_wall = round(time.monotonic() - t_el0, 2)

        log_cpm = _extract_host_gene_logcpm(st_el, sids, gid_to_sym)
        panel_expr = log_cpm.reindex(KEY_PANEL_GENES, fill_value=0.0)
        panel_expr.to_csv(b_dir / f"{batch_id}_host_panel_log2cpm.tsv", sep="\t")
        mod_scores = _compute_host_module_scores(log_cpm)
        mod_scores.to_csv(b_dir / f"{batch_id}_host_modules.tsv", sep="\t")

        # Pass B: MetaLoop --mode shotgun (--host-fasta GRCh38, 0 B BAMs) on the exact same single biopsies
        clean_fq_dir = work_dir / f"clean_fq_{batch_id}"
        _log(f"[{batch_id}] Running MetaLoop (--mode shotgun --host-fasta GRCh38) active pathobiome/AMR bifurcation...")
        ml_cmd = [
            py_bin, "-m", "focaloop.cli", "metaloop",
            "--mode", "shotgun",
            "--manifest", str(meta_tsv),
            "--host-fasta", str(grch38_fa),
            "--no-strain-sharing",
            "--threads", str(threads),
            "--state-dir", str(st_ml),
            "--out-host-depleted-dir", str(clean_fq_dir),
            "--out-abundance", str(b_dir / f"{batch_id}_microbe_abundance.tsv"),
            "--out-taxonomy", str(b_dir / f"{batch_id}_microbe_taxonomy.tsv"),
            "--out-assoc", str(b_dir / f"{batch_id}_microbe_assoc.tsv"),
            "--out-pathways", str(b_dir / f"{batch_id}_microbe_pathways.tsv"),
            "--out-amr", str(b_dir / f"{batch_id}_microbe_amr.tsv"),
            "--out-report", str(b_dir / f"{batch_id}_metaloop_report.html"),
        ]
        if pe_rows:
            ml_cmd.extend([
                "--reads-r1", *[str(staged[r["sample_id"]][0]) for r in pe_rows],
                "--reads-r2", *[str(staged[r["sample_id"]][1]) for r in pe_rows],
                "--read-ids", *[r["sample_id"] for r in pe_rows],
            ])
        if se_rows:
            ml_cmd.extend([
                "--reads", *[str(staged[r["sample_id"]][0]) for r in se_rows],
                "--single-read-ids" if pe_rows else "--read-ids",
                *[r["sample_id"] for r in se_rows],
            ])

        t_ml0 = time.monotonic()
        subprocess.run(ml_cmd, env=env, check=True)
        mean_nonhost_pct = _profile_mucosal_metatx_from_clean_fastqs(
            sids,
            staged,
            clean_fq_dir,
            b_dir,
            batch_id,
            ckpt_dir.parent / "_shared_db_cache",
            Path(env["PYTHONPATH"].split(":")[0]),
        )
        ml_wall = round(time.monotonic() - t_ml0, 2)

        b_summary = {
            "batch_id": batch_id,
            "n_biopsies": len(b_rows),
            "cohort": b_rows[0]["cohort"],
            "contrast": contrast_str,
            "intermediate_bam_bytes": 0,
            "download_wall_seconds": dl_wall,
            "expressionloop_wall_seconds": el_wall,
            "metaloop_wall_seconds": ml_wall,
            "mean_nonhuman_mucosal_rna_pct": mean_nonhost_pct,
        }
        done_json.write_text(json.dumps(b_summary, indent=2) + "\n", encoding="utf-8")
        return b_summary
    finally:
        # Strictly delete staged raw FASTQs and working state dirs after every 20-library checkpoint!
        shutil.rmtree(fq_dir, ignore_errors=True)
        shutil.rmtree(work_dir / f"clean_fq_{batch_id}", ignore_errors=True)
        shutil.rmtree(st_el, ignore_errors=True)
        shutil.rmtree(st_ml, ignore_errors=True)


# ---------------------------------------------------------------------------
# Cross-Cohort Coupling: FDR Spearman Network + Multivariable MaAsLin3
# ---------------------------------------------------------------------------

def _synthesize_host_pathobiome_coupling(ckpt_dir: Path, batch_ids: list[str], out_dir: Path, focaloop_repo: Path) -> dict[str, Any]:
    sys.path.insert(0, str(focaloop_repo))
    from focaloop.metaloop.amplicon import run_maaslin3_models

    meta_parts, panel_parts, mod_parts, abund_parts, pwy_parts, amr_parts, qc_parts = [], [], [], [], [], [], []
    for bid in batch_ids:
        b_dir = ckpt_dir / bid
        if not (b_dir / "batch_done.json").is_file():
            continue
        meta_parts.append(pd.read_csv(b_dir / f"{bid}_metadata.tsv", sep="\t"))
        panel_parts.append(pd.read_csv(b_dir / f"{bid}_host_panel_log2cpm.tsv", sep="\t", index_col=0))
        mod_parts.append(pd.read_csv(b_dir / f"{bid}_host_modules.tsv", sep="\t", index_col=0))
        ab_p = b_dir / f"{bid}_microbe_abundance.tsv"
        ab_df_b = _safe_read_tsv(ab_p, index_col=0)
        if not ab_df_b.empty:
            abund_parts.append(ab_df_b)
        pw_p = b_dir / f"{bid}_microbe_pathways.tsv"
        pw_df = _safe_read_tsv(pw_p)
        if not pw_df.empty and "pathway_id" in pw_df.columns:
            pw_df["pwy_key"] = pw_df["pathway_id"].astype(str) + "|" + pw_df.get("pathway_name", "").astype(str)
            pw_df = pw_df.drop(columns=[c for c in ("pathway_id", "pathway_name") if c in pw_df.columns]).set_index("pwy_key")
            pwy_parts.append(pw_df)
        am_p = b_dir / f"{bid}_microbe_amr.tsv"
        amr_df = _safe_read_tsv(am_p)
        if not amr_df.empty and "sample_id" in amr_df.columns:
            amr_parts.append(amr_df)
        qc_p = b_dir / f"{bid}_host_depletion_qc.tsv"
        qc_df_b = _safe_read_tsv(qc_p)
        if not qc_df_b.empty:
            qc_parts.append(qc_df_b)

    if not meta_parts:
        return {}

    meta_all = pd.concat(meta_parts, ignore_index=True).drop_duplicates("sample_id").set_index("sample_id")
    sids = list(meta_all.index)
    panel_all = pd.concat(panel_parts, axis=1).reindex(columns=sids, fill_value=0.0).fillna(0.0)
    mod_all = pd.concat(mod_parts, axis=1).reindex(columns=sids, fill_value=0.0).fillna(0.0)
    abund_all = pd.concat(abund_parts, axis=1).reindex(columns=sids, fill_value=0.0).fillna(0.0) if abund_parts else pd.DataFrame(columns=sids)
    abund_all = abund_all.loc[~abund_all.index.isin(["Unclassified"])]
    pwy_all = pd.concat(pwy_parts, axis=1).reindex(columns=sids, fill_value=0.0).fillna(0.0) if pwy_parts else pd.DataFrame(columns=sids)

    amr_mat = pd.DataFrame(columns=sids)
    if amr_parts:
        amr_long = pd.concat(amr_parts, ignore_index=True)
        amr_long.to_csv(out_dir / "syn3_all_expressed_amr_hits.tsv", sep="\t", index=False)
        amr_long["amr_feature"] = amr_long["panel"].astype(str) + ":" + amr_long["drug_class"].astype(str) + ":" + amr_long["gene_id"].astype(str)
        amr_mat = amr_long.pivot_table(index="amr_feature", columns="sample_id", values="mean_depth", aggfunc="sum", fill_value=0.0).reindex(columns=sids, fill_value=0.0)

    panel_all.to_csv(out_dir / "syn3_host_panel_log2cpm_matrix.tsv", sep="\t")
    mod_all.to_csv(out_dir / "syn3_host_module_scores_matrix.tsv", sep="\t")
    if not abund_all.empty:
        abund_all.to_csv(out_dir / "syn3_active_pathobiome_abundance_matrix.tsv", sep="\t")
    if not pwy_all.empty:
        pwy_all.to_csv(out_dir / "syn3_active_pathways_cpm_matrix.tsv", sep="\t")
    if not amr_mat.empty:
        amr_mat.to_csv(out_dir / "syn3_expressed_amr_depth_matrix.tsv", sep="\t")

    # 1. Single-biopsy FDR-controlled Spearman coupling network (Host Modules & Key Genes x Active Microbes / Pathways / AMR)
    host_features = pd.concat([mod_all, panel_all.loc[[g for g in ("DUOX2", "NOX1", "LCN2", "S100A8", "IL17A", "IFNG", "IFNB1", "IFNL1", "CXCL10", "APOA1") if g in panel_all.index]]])
    micro_blocks = []
    if not abund_all.empty:
        ab_filt = abund_all.loc[(abund_all > 0).sum(axis=1) >= max(2, min(5, len(sids) // 4))]
        ab_filt.index = ["taxon:" + str(i) for i in ab_filt.index]
        micro_blocks.append(ab_filt)
    if not pwy_all.empty:
        pw_filt = pwy_all.loc[(pwy_all > 0).sum(axis=1) >= max(2, min(5, len(sids) // 4))]
        pw_filt.index = ["pathway:" + str(i) for i in pw_filt.index]
        micro_blocks.append(pw_filt)
    if not amr_mat.empty:
        am_filt = amr_mat.loc[(amr_mat > 0).sum(axis=1) >= max(2, min(4, len(sids) // 4))]
        micro_blocks.append(am_filt)

    spearman_edges: list[dict[str, Any]] = []
    if micro_blocks and len(sids) >= 4:
        micro_all = pd.concat(micro_blocks, axis=0)
        for domain_name, dom_mask in [
            ("Pan_Mucosal_All", pd.Series(True, index=meta_all.index)),
            ("IBD_Intestinal_Biopsies", meta_all["cohort"].str.contains("IBD")),
            ("Respiratory_Viral_Cohort", meta_all["cohort"] == "BlancoMelo_Respiratory"),
        ]:
            dom_sids = list(meta_all.index[dom_mask])
            if len(dom_sids) < 4:
                continue
            dom_rows = []
            for h_feat in host_features.index:
                hv = host_features.loc[h_feat, dom_sids].to_numpy(dtype=float)
                if np.std(hv) < 1e-8:
                    continue
                for m_feat in micro_all.index:
                    mv = micro_all.loc[m_feat, dom_sids].to_numpy(dtype=float)
                    if np.count_nonzero(mv) < 2 or np.std(mv) < 1e-8:
                        continue
                    rho, pval = sp_stats.spearmanr(hv, mv)
                    if np.isfinite(rho) and np.isfinite(pval):
                        dom_rows.append(
                            {
                                "domain": domain_name,
                                "n_biopsies": len(dom_sids),
                                "host_feature": h_feat,
                                "microbial_feature": m_feat,
                                "spearman_rho": round(float(rho), 4),
                                "pvalue": float(pval),
                            }
                        )
            if dom_rows:
                pvals = [r["pvalue"] for r in dom_rows]
                _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
                for r, qv in zip(dom_rows, qvals):
                    r["qval_bh"] = float(qv)
                spearman_edges.extend(dom_rows)

    sp_df = pd.DataFrame(spearman_edges)
    if not sp_df.empty:
        sp_df.sort_values(["qval_bh", "pvalue"], inplace=True)
        sp_df.to_csv(out_dir / "syn3_spearman_host_pathobiome_network.tsv", sep="\t", index=False)

    # 2. Multivariable Two-Part MaAsLin3 Host-Module x Active-Pathobiome/AMR Coupling
    meta_maaslin = meta_all.copy()
    for mod_name in mod_all.index:
        meta_maaslin[mod_name] = mod_all.loc[mod_name, meta_maaslin.index].to_numpy(dtype=float)

    maaslin_hits: list[pd.DataFrame] = []
    if micro_blocks and len(sids) >= 6:
        micro_counts_like = pd.concat(micro_blocks, axis=0)
        ibd_sids = list(meta_maaslin.index[meta_maaslin["cohort"].str.contains("IBD")])
        if len(ibd_sids) >= 6:
            all_ibd, _ = run_maaslin3_models(
                micro_counts_like[ibd_sids],
                meta_maaslin.loc[ibd_sids],
                "Oxidative_Burst_DUOX2_NOX1 + Th17_Th1_Cytokine_IL17A_IFNG + condition + tissue_site",
                reference_levels="condition,nonIBD;tissue_site,Ileum",
                normalization="TSS",
                transform="LOG",
            )
            if not all_ibd.empty:
                all_ibd.insert(0, "domain", "IBD_Intestinal_Biopsies")
                maaslin_hits.append(all_ibd)

        resp_sids = list(meta_maaslin.index[meta_maaslin["cohort"] == "BlancoMelo_Respiratory"])
        if len(resp_sids) >= 6:
            all_resp, _ = run_maaslin3_models(
                micro_counts_like[resp_sids],
                meta_maaslin.loc[resp_sids],
                "TypeI_III_Interferon_IFNB_IFNL + Chemokine_Recruitment_CXCL1_10 + condition + tissue_site",
                reference_levels="condition,Respiratory_Mock",
                normalization="TSS",
                transform="LOG",
            )
            if not all_resp.empty:
                all_resp.insert(0, "domain", "Respiratory_Viral_Cohort")
                maaslin_hits.append(all_resp)

    maaslin_df = pd.concat(maaslin_hits, ignore_index=True) if maaslin_hits else pd.DataFrame()
    if not maaslin_df.empty:
        maaslin_df.sort_values(["qval_individual", "pval_individual"], inplace=True)
        maaslin_df.to_csv(out_dir / "syn3_maaslin3_multivariable_coupling.tsv", sep="\t", index=False)

    return {
        "total_biopsies_synthesized": len(sids),
        "n_active_microbial_taxa": len(abund_all),
        "n_active_microbial_pathways": len(pwy_all),
        "n_expressed_amr_vf_genes": len(amr_mat),
        "n_spearman_fdr05_edges": int((sp_df["qval_bh"] < 0.05).sum()) if not sp_df.empty else 0,
        "top_spearman_couplings": sp_df.head(20).to_dict(orient="records") if not sp_df.empty else [],
        "n_maaslin3_fdr25_associations": int((maaslin_df["qval_individual"] < 0.25).sum()) if not maaslin_df.empty else 0,
        "top_maaslin3_associations": maaslin_df.head(20).to_dict(orient="records") if not maaslin_df.empty else [],
    }


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(here / "syn3_biopsy_manifest.tsv"))
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--focaloop-repo", required=True)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--max-reads-per-sample", type=int, default=6_000_000)
    ap.add_argument("--max-batches", type=int, default=0, help="Optional cap on number of batches (0 = all)")
    ap.add_argument("--only-batches", default="", help="Optional comma-separated batch_ids to execute in exact order")
    ap.add_argument("--skip-final-synthesis", action="store_true", help="Exit 0 after completing requested checkpoint batches")
    ap.add_argument("--canary", action="store_true", help="Run 4-biopsy canary checkpoint end-to-end")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env, py_bin = _resolve_runtime_env(work_dir, out_dir, Path(args.focaloop_repo))
    grch38_fa, grch38_gtf = _stage_grch38_refs(out_dir / "_shared_refs")
    gid_to_sym = _build_gtf_symbol_lookup(grch38_gtf)

    rows = list(csv.DictReader(Path(args.manifest).open("r", encoding="utf-8"), delimiter="\t"))

    if args.canary:
        canary_rows = [r for r in rows if r.get("is_canary") == "true"][:4]
        b_res = _run_checkpoint_batch(
            "canary_batch",
            canary_rows,
            grch38_fa,
            grch38_gtf,
            gid_to_sym,
            work_dir,
            ckpt_dir,
            env,
            py_bin,
            args.threads,
            min(args.max_reads_per_sample, 2_000_000),
        )
        net_res = _synthesize_host_pathobiome_coupling(ckpt_dir, ["canary_batch"], out_dir, Path(args.focaloop_repo))
        doc = {"mode": "canary", "batch": b_res, "coupling": net_res}
        (out_dir / "syn3_canary_summary.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        _log("CANARY COMPLETE! Wrote syn3_canary_summary.json")
        return

    batch_ids = list(dict.fromkeys(r["batch_id"] for r in rows))
    if args.only_batches:
        req = [b.strip() for b in args.only_batches.split(",") if b.strip()]
        valid = set(batch_ids)
        batch_ids = [b for b in req if b in valid]
    elif args.max_batches > 0:
        batch_ids = batch_ids[: args.max_batches]

    batch_results: dict[str, Any] = {}
    batch_errors: dict[str, str] = {}
    for bid in batch_ids:
        b_rows = [r for r in rows if r["batch_id"] == bid]
        try:
            batch_results[bid] = _run_checkpoint_batch(
                bid, b_rows, grch38_fa, grch38_gtf, gid_to_sym, work_dir, ckpt_dir, env, py_bin, args.threads, args.max_reads_per_sample
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            batch_errors[bid] = err_msg
            _log(f"[{bid}] ERROR (fault-isolated, continuing next 20-biopsy checkpoint): {err_msg}")

    if args.skip_final_synthesis:
        _log(f"Helper shard completed {len(batch_results)}/{len(batch_ids)} requested batches.")
        if batch_errors:
            sys.exit(1)
        return

    coupling_summary = _synthesize_host_pathobiome_coupling(ckpt_dir, list(batch_results.keys()), out_dir, Path(args.focaloop_repo))
    final_doc = {
        "synthesis": "Synthesis3_Dual_Host_Transcriptome_Active_Mucosal_Pathobiome_AMR_Bifurcation",
        "intermediate_bam_bytes": 0,
        "batches_completed": len(batch_results),
        "batches_total": len(batch_ids),
        "failed_batches": batch_errors,
        "batch_checkpoints": batch_results,
        "pan_mucosal_coupling_summary": coupling_summary,
    }
    (out_dir / "syn3_biopsy_summary.json").write_text(json.dumps(final_doc, indent=2) + "\n", encoding="utf-8")
    _log(f"SYNTHESIS 3 COMPLETE ({len(batch_results)}/{len(batch_ids)} checkpoints). Wrote syn3_biopsy_summary.json")
    if batch_errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
