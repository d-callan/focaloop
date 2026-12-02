#!/usr/bin/env python3
"""Complete ZymoBIOMICS D6300 and D6331 metrology and 3-arm stopping ablation on MetaLoop v0.5.1.

Computes all pre-registered metrology endpoints live inside the v0.5.1 container with zero cached telemetry:
  1. J6a (Zymo D6300 16S Amplicon, 4 PE replicates):
     - Both strict genus recall (?/8) and alias-harmonized genus recall (?/8), L1 error, and Bray-Curtis
       dissimilarity vs official Zymo 16S molar stoichiometry on bundled silva_ssu_compact v0.5.1
     - Warm zero-FASTQ focaloop query runtime, CPU, RSS, and verdict
  2. J6b (Zymo D6300 Shotgun + MAG + 3-arm Adaptive Stopping Ablation):
     - Species-level L1 error and Bray-Curtis dissimilarity vs official Zymo genomic DNA stoichiometry
     - True-positive bacterial species recall (?/8), false-positive species count and abundance mass (%)
     - Filtered AMR hit count (>= 80% breadth and >= 90% identity filter)
     - MAG bin recovery, dereplicated MAG abundance verification, CheckM-like SCG completeness/contamination,
       and FastGA + minimap2 reference chromosome coverage (%) and gap-compressed identity (%)
     - 3-arm stopping ablation (adaptive vs 100% full vs matched-byte naive across 3 seeds + bootstrap 95% CIs)
  3. J7 (Zymo D6331 21-Strain Gut Standard Pure vs Human HCT116 Spike-in):
     - Real-data human host removal rate (host_pct on d6331_hct116 vs false-positive host_pct on d6331_pure)
     - Exact exported host-depleted FASTQ read-count accounting (retained_reads == exported_reads and
       total_reads - host_reads - qc_filtered_reads == exported_reads)
     - Taxonomic profile concordance (Pearson r, Spearman rho, L1 distance) between host-depleted d6331_hct116
       and pure d6331_pure on both the default compact 73-species marker panel and the 21-strain D6331 reference panel
     - D6331 MAG assembly and binning telemetry
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
import zipfile

if "--help" not in sys.argv and "-h" not in sys.argv:
    import numpy as np
    import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import build_provenance, sanitize_obj, sanitize_str, write_benchmark_json  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
BAM_SUFFIXES = (".bam", ".sam", ".cram", ".bai", ".csi")

ZYMO_D6300_REF_URL = "https://s3.amazonaws.com/zymo-files/BioPool/ZymoBIOMICS.STD.refseq.v2.zip"
ZYMO_D6331_REF_URL = "https://s3.amazonaws.com/zymo-files/BioPool/D6331.refseq.zip"

D6300_16S_SAMPLES = [
    (
        "d6300_dna_1",
        "dna_std",
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/ERR120/041/ERR12080941/ERR12080941_1.fastq.gz",
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/ERR120/041/ERR12080941/ERR12080941_2.fastq.gz",
    ),
    (
        "d6300_dna_2",
        "dna_std",
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/ERR120/044/ERR12080944/ERR12080944_1.fastq.gz",
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/ERR120/044/ERR12080944/ERR12080944_2.fastq.gz",
    ),
    (
        "d6300_cell_1",
        "cell_std",
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/ERR120/050/ERR12080650/ERR12080650_1.fastq.gz",
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/ERR120/050/ERR12080650/ERR12080650_2.fastq.gz",
    ),
    (
        "d6300_cell_2",
        "cell_std",
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/ERR120/051/ERR12080651/ERR12080651_1.fastq.gz",
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/ERR120/051/ERR12080651/ERR12080651_2.fastq.gz",
    ),
]

D6300_WGS_URLS = (
    "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR123/053/SRR12324253/SRR12324253_1.fastq.gz",
    "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR123/053/SRR12324253/SRR12324253_2.fastq.gz",
)

D6331_PURE_URLS = (
    "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR381/090/SRR38158090/SRR38158090_1.fastq.gz",
    "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR381/090/SRR38158090/SRR38158090_2.fastq.gz",
)

# PRJNA1454942 NOHOST_2: D6331 DNA only, biological replicate 2 (independent from SRR38158090 NOHOST_3)
D6331_PURE_REP2_URLS = (
    "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR381/000/SRR38158100/SRR38158100_1.fastq.gz",
    "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR381/000/SRR38158100/SRR38158100_2.fastq.gz",
)

# PRJNA1454942 NOBAC_1: Human DNA only control (100% pure HCT116 gDNA), replicate 1
HCT116_PURE_URLS = (
    "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR381/004/SRR38158104/SRR38158104_1.fastq.gz",
    "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR381/004/SRR38158104/SRR38158104_2.fastq.gz",
)

# PRJNA1454942 BAC3_1: D6331 spike-in to HCT116 gDNA, 1:1000 cell ratio (~99.99% human gDNA mass)
D6331_HCT116_URLS = (
    "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR381/092/SRR38158092/SRR38158092_1.fastq.gz",
    "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR381/092/SRR38158092/SRR38158092_2.fastq.gz",
)

# Official ZymoBIOMICS D6300 theoretical 16S composition (% of 16S copies across 8 bacteria)
D6300_THEORETICAL_16S_PCT = {
    "Pseudomonas": 4.2,
    "Escherichia": 10.1,
    "Salmonella": 10.4,
    "Limosilactobacillus": 18.4,
    "Enterococcus": 9.9,
    "Staphylococcus": 15.5,
    "Listeria": 14.1,
    "Bacillus": 17.4,
}
D6300_STRICT_SYNONYMS = {
    "Lactobacillus": "Limosilactobacillus",
    "Limosilactobacillus": "Limosilactobacillus",
    "Escherichia-Shigella": "Escherichia",
}
D6300_GENUS_ALIASES = dict(D6300_STRICT_SYNONYMS)

# Official ZymoBIOMICS D6300 genomic DNA bacterial composition (8 bacteria at 12.5% of bacterial DNA each)
D6300_THEORETICAL_BACT_GENOMIC_PCT = {
    "Pseudomonas_aeruginosa": 12.5,
    "Escherichia_coli": 12.5,
    "Salmonella_enterica": 12.5,
    "Limosilactobacillus_fermentum": 12.5,
    "Enterococcus_faecalis": 12.5,
    "Staphylococcus_aureus": 12.5,
    "Listeria_monocytogenes": 12.5,
    "Bacillus_subtilis": 12.5,
}
D6300_SPECIES_ALIASES = {
    "Lactobacillus_fermentum": "Limosilactobacillus_fermentum",
    "Limosilactobacillus_fermentum": "Limosilactobacillus_fermentum",
}


def _sanitize_str(val: str, repo_root: Path) -> str:
    return sanitize_str(val, repo_root)


def _sanitize_obj(obj: Any, repo_root: Path) -> Any:
    return sanitize_obj(obj, repo_root)


class _ScratchPeakMonitor:
    def __init__(self, watch_dirs: list[Path], tmp_dir: Path) -> None:
        self.watch_dirs = [d.resolve() for d in watch_dirs]
        self.tmp_dir = tmp_dir.resolve()
        self.peak_total_bytes = 0
        self.peak_tmpdir_bytes = 0
        self.peak_bam_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _scan_once(self) -> None:
        tot = 0
        bam = 0
        seen: set[Path] = set()
        for root in self.watch_dirs:
            if not root.exists():
                continue
            for dirpath, _, filenames in os.walk(root):
                dp = Path(dirpath)
                for fn in filenames:
                    fp = dp / fn
                    if fp in seen:
                        continue
                    seen.add(fp)
                    try:
                        sz = fp.stat().st_size
                    except OSError:
                        continue
                    tot += sz
                    if fn.lower().endswith(BAM_SUFFIXES):
                        bam += sz
        tmp_tot = 0
        if self.tmp_dir.exists():
            for dirpath, _, filenames in os.walk(self.tmp_dir):
                dp = Path(dirpath)
                for fn in filenames:
                    try:
                        tmp_tot += (dp / fn).stat().st_size
                    except OSError:
                        continue
        if tot > self.peak_total_bytes:
            self.peak_total_bytes = tot
        if tmp_tot > self.peak_tmpdir_bytes:
            self.peak_tmpdir_bytes = tmp_tot
        if bam > self.peak_bam_bytes:
            self.peak_bam_bytes = bam

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._scan_once()
            self._stop.wait(0.25)
        self._scan_once()

    def __enter__(self) -> _ScratchPeakMonitor:
        self._scan_once()
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)


def _mount_roots_for_paths(paths: list[Path]) -> list[Path]:
    roots: set[Path] = set()
    for p in paths:
        rp = p.resolve()
        parts = rp.parts
        if len(parts) >= 4 and parts[1] in ("media", "mnt"):
            roots.add(Path(parts[0]) / parts[1] / parts[2] / parts[3])
        elif len(parts) >= 3:
            roots.add(Path(parts[0]) / parts[1] / parts[2])
        else:
            roots.add(rp)
    return sorted(roots)


def _build_provenance(
    repo: Path,
    container_image: str,
    mount_roots: list[Path],
    env: dict[str, str],
    require_clean_git: bool = False,
) -> dict[str, Any]:
    return build_provenance(
        repo=repo,
        container_image=container_image,
        require_clean_git=require_clean_git,
        mount_roots=mount_roots,
        env=env,
        conda_tools=("samtools", "bcftools", "bowtie2", "minimap2", "fastga", "kraken2", "megahit", "compleasm"),
    )


def _stream_fastq_slice(url: str, dst_gz: Path, max_reads: int) -> int:
    if dst_gz.is_file() and dst_gz.stat().st_size > 10_000:
        with gzip.open(dst_gz, "rt", encoding="utf-8", errors="replace") as fh:
            n_lines = sum(1 for _ in fh)
        n_cached = n_lines // 4
        if n_lines % 4 == 0 and n_cached >= int(0.95 * max_reads):
            return n_cached
    dst_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp_gz = dst_gz.with_suffix(".tmp.gz")
    max_lines = max_reads * 4
    urls_to_try = [url.replace("https://ftp.sra.ebi.ac.uk/", "http://ftp.sra.ebi.ac.uk/"), url]
    n_reads = 0
    for attempt in range(6):
        u = urls_to_try[attempt % len(urls_to_try)]
        tmp_gz.unlink(missing_ok=True)
        cmd = f"curl -sL --http1.1 '{u}' 2>/dev/null | gzip -dc 2>/dev/null | head -n {max_lines} | pigz -p 4 -1 > '{tmp_gz}'"
        subprocess.run(["bash", "-c", cmd], check=False)
        if tmp_gz.is_file() and tmp_gz.stat().st_size > 1000:
            with gzip.open(tmp_gz, "rt", encoding="utf-8", errors="replace") as fh:
                n_lines = sum(1 for _ in fh)
            n_reads = n_lines // 4
            if n_lines % 4 == 0 and (n_reads == max_reads or n_reads >= int(0.95 * max_reads)):
                tmp_gz.replace(dst_gz)
                return n_reads
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed streaming complete {max_reads}-read slice (got {n_reads}) from {url}")


def _download_and_concat_ref_zip(url: str, work_dir: Path, name: str) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    out_fa = work_dir / f"{name}_closed_refs.fasta"
    if out_fa.is_file() and out_fa.stat().st_size > 100_000:
        return out_fa
    zip_p = work_dir / f"{name}.zip"
    subprocess.run(["curl", "-sSL", "--fail", "--retry", "5", url, "-o", str(zip_p)], check=True)
    ext_dir = work_dir / f"{name}_unzipped"
    shutil.rmtree(ext_dir, ignore_errors=True)
    with zipfile.ZipFile(zip_p) as zf:
        zf.extractall(ext_dir)
    fastas = sorted(
        p
        for p in ext_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in (".fasta", ".fa", ".fna")
        and "plasmid" not in p.name.lower()
        and "ssr" not in p.name.lower()
        and "16s" not in p.name.lower()
        and "18s" not in p.name.lower()
    )
    if not fastas:
        fastas = sorted(p for p in ext_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".fasta", ".fa", ".fna"))
    with out_fa.open("w", encoding="utf-8") as fout:
        for fp in fastas:
            stem = fp.stem.replace(" ", "_")
            for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith(">"):
                    hdr = line[1:].strip().split()[0]
                    fout.write(f">{stem}__{hdr}\n")
                elif line.strip():
                    fout.write(line.strip() + "\n")
    return out_fa


def _build_d6331_21strain_marker_panel(d6331_closed_fa: Path, out_marker_fa: Path) -> tuple[Path, int]:
    """Extract deterministic 1.2 kb spaced genomic marker windows per closed D6331 strain genome."""
    strain_seqs: dict[str, list[str]] = {}
    cur_strain = ""
    cur_chunks: list[str] = []
    for ln in d6331_closed_fa.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith(">"):
            if cur_strain and cur_chunks:
                strain_seqs.setdefault(cur_strain, []).append("".join(cur_chunks))
            raw = ln[1:].strip()
            strain_tok = raw.split("__", 1)[0]
            strain_tok = re.sub(r"(_complete_genome|_genomic|_assembly|_genome)$", "", strain_tok, flags=re.I)
            cur_strain = strain_tok
            cur_chunks = []
        elif ln.strip():
            cur_chunks.append(ln.strip().upper())
    if cur_strain and cur_chunks:
        strain_seqs.setdefault(cur_strain, []).append("".join(cur_chunks))

    with out_marker_fa.open("w", encoding="utf-8") as fo:
        m_idx = 0
        for st_name in sorted(strain_seqs):
            full_seq = "".join(strain_seqs[st_name])
            if len(full_seq) < 5000:
                continue
            n_win = 10
            step = max(1500, (len(full_seq) - 2000) // n_win)
            written = 0
            for w in range(n_win):
                pos = 1000 + w * step
                seg = full_seq[pos : pos + 1200]
                if len(seg) == 1200 and "N" not in seg:
                    m_idx += 1
                    written += 1
                    fo.write(f">d6331m{m_idx:04d}|s__{st_name}|2|SGB_{st_name}\n{seg}\n")
            if written == 0:
                m_idx += 1
                fo.write(f">d6331m{m_idx:04d}|s__{st_name}|2|SGB_{st_name}\n{full_seq[:1200]}\n")
    return out_marker_fa, len(strain_seqs)


def _l1_and_bray_curtis(obs_pct: dict[str, float], exp_pct: dict[str, float]) -> tuple[float, float]:
    keys = sorted(set(obs_pct) | set(exp_pct))
    l1 = sum(abs(obs_pct.get(k, 0.0) - exp_pct.get(k, 0.0)) for k in keys)
    denom = sum(obs_pct.get(k, 0.0) + exp_pct.get(k, 0.0) for k in keys)
    bc = (l1 / denom) if denom > 0 else 1.0
    return round(l1, 4), round(bc, 4)


def _score_d6300_16s(abund_tsv: Path, tax_tsv: Path) -> dict[str, Any]:
    ab = pd.read_csv(abund_tsv, sep="\t")
    tx = pd.read_csv(tax_tsv, sep="\t")
    m = ab.merge(tx[["feature_id", "Genus"]], on="feature_id", how="left")
    sample_cols = [c for c in ab.columns if c != "feature_id"]

    per_sample: dict[str, Any] = {}
    strict_l1_vals: list[float] = []
    strict_bc_vals: list[float] = []
    strict_rec_vals: list[int] = []
    harm_l1_vals: list[float] = []
    harm_bc_vals: list[float] = []
    harm_rec_vals: list[int] = []

    for sc in sample_cols:
        tot = float(m[sc].sum())
        if tot <= 0:
            continue
        obs_strict: dict[str, float] = {}
        obs_harm: dict[str, float] = {}
        for _, r in m.iterrows():
            cnt = float(r[sc])
            if cnt <= 0:
                continue
            g_raw = str(r["Genus"]).strip() if pd.notna(r["Genus"]) and str(r["Genus"]).strip() else "Unassigned"
            pct = 100.0 * cnt / tot
            g_strict = D6300_STRICT_SYNONYMS.get(g_raw, g_raw)
            g_harm = D6300_GENUS_ALIASES.get(g_raw, g_raw)
            obs_strict[g_strict] = obs_strict.get(g_strict, 0.0) + pct
            obs_harm[g_harm] = obs_harm.get(g_harm, 0.0) + pct

        tp_strict = sorted(g for g in D6300_THEORETICAL_16S_PCT if obs_strict.get(g, 0.0) > 0.0)
        fp_strict = sorted(g for g, v in obs_strict.items() if g not in D6300_THEORETICAL_16S_PCT and v > 0.0)
        fp_mass_strict = sum(obs_strict[g] for g in fp_strict)
        l1_s, bc_s = _l1_and_bray_curtis(obs_strict, D6300_THEORETICAL_16S_PCT)

        tp_harm = sorted(g for g in D6300_THEORETICAL_16S_PCT if obs_harm.get(g, 0.0) > 0.0)
        fp_harm = sorted(g for g, v in obs_harm.items() if g not in D6300_THEORETICAL_16S_PCT and v > 0.0)
        fp_mass_harm = sum(obs_harm[g] for g in fp_harm)
        l1_h, bc_h = _l1_and_bray_curtis(obs_harm, D6300_THEORETICAL_16S_PCT)

        strict_l1_vals.append(l1_s)
        strict_bc_vals.append(bc_s)
        strict_rec_vals.append(len(tp_strict))
        harm_l1_vals.append(l1_h)
        harm_bc_vals.append(bc_h)
        harm_rec_vals.append(len(tp_harm))

        per_sample[sc] = {
            "genus_recall_of_8": len(tp_strict),
            "strict_genus_recall_of_8": len(tp_strict),
            "tp_genera": tp_strict,
            "fp_genus_count": len(fp_strict),
            "fp_mass_pct": round(fp_mass_strict, 3),
            "l1_pct_points": l1_s,
            "bray_curtis": bc_s,
            "alias_harmonized_genus_recall_of_8": len(tp_harm),
            "alias_harmonized_tp_genera": tp_harm,
            "alias_harmonized_fp_genus_count": len(fp_harm),
            "alias_harmonized_fp_mass_pct": round(fp_mass_harm, 3),
            "alias_harmonized_l1_pct_points": l1_h,
            "alias_harmonized_bray_curtis": bc_h,
            "observed_pct": {k: round(v, 3) for k, v in sorted(obs_strict.items(), key=lambda kv: -kv[1])},
        }
    mean_strict = round(float(np.mean(strict_rec_vals)), 2) if strict_rec_vals else 0.0
    return {
        "genus_recall_of_8": int(mean_strict) if mean_strict == int(mean_strict) else mean_strict,
        "mean_strict_genus_recall_of_8": mean_strict,
        "mean_alias_harmonized_genus_recall_of_8": round(float(np.mean(harm_rec_vals)), 2) if harm_rec_vals else 0.0,
        "mean_l1_pct_points": round(float(np.mean(strict_l1_vals)), 3) if strict_l1_vals else None,
        "mean_bray_curtis": round(float(np.mean(strict_bc_vals)), 4) if strict_bc_vals else None,
        "mean_alias_harmonized_l1_pct_points": round(float(np.mean(harm_l1_vals)), 3) if harm_l1_vals else None,
        "mean_alias_harmonized_bray_curtis": round(float(np.mean(harm_bc_vals)), 4) if harm_bc_vals else None,
        "per_sample": per_sample,
    }


def _extract_species_label(feature_id: str) -> str:
    tok = feature_id.split("|")[0].strip()
    if "s__" in tok:
        tok = tok.split("s__", 1)[1]
    tok = tok.replace(" ", "_")
    return D6300_SPECIES_ALIASES.get(tok, tok)


def _score_d6300_shotgun(abund_tsv: Path, amr_tsv: Path) -> dict[str, Any]:
    ab = pd.read_csv(abund_tsv, sep="\t")
    sc = [c for c in ab.columns if c != "feature_id"][0]
    tot = float(ab[sc].sum())
    obs: dict[str, float] = {}
    if tot > 0:
        for _, r in ab.iterrows():
            v = float(r[sc])
            if v <= 0:
                continue
            sp = _extract_species_label(str(r["feature_id"]))
            obs[sp] = obs.get(sp, 0.0) + (100.0 * v / tot)
    tp_sp = sorted(sp for sp in D6300_THEORETICAL_BACT_GENOMIC_PCT if obs.get(sp, 0.0) > 0.0)
    true_all = set(D6300_THEORETICAL_BACT_GENOMIC_PCT) | {"Saccharomyces_cerevisiae", "Cryptococcus_neoformans"}
    fp_sp = sorted(sp for sp, v in obs.items() if sp not in true_all and v > 0.0)
    fp_sp_ge01 = sorted(sp for sp in fp_sp if obs[sp] >= 0.1)
    fp_mass = sum(obs[sp] for sp in fp_sp)

    bact_tot = sum(v for sp, v in obs.items() if sp not in {"Saccharomyces_cerevisiae", "Cryptococcus_neoformans"})
    obs_bact = {
        sp: (100.0 * v / bact_tot)
        for sp, v in obs.items()
        if sp not in {"Saccharomyces_cerevisiae", "Cryptococcus_neoformans"} and bact_tot > 0
    }
    l1, bc = _l1_and_bray_curtis(obs_bact, D6300_THEORETICAL_BACT_GENOMIC_PCT)
    amr_df = pd.read_csv(amr_tsv, sep="\t") if amr_tsv.is_file() and amr_tsv.stat().st_size > 0 else pd.DataFrame()
    return {
        "bacterial_species_recall_of_8": len(tp_sp),
        "tp_bacterial_species": tp_sp,
        "fp_species_count_any": len(fp_sp),
        "fp_species_count_ge_0p1pct": len(fp_sp_ge01),
        "fp_abundance_mass_pct": round(fp_mass, 3),
        "l1_pct_points_vs_theoretical_genomic": l1,
        "bray_curtis_vs_theoretical_genomic": bc,
        "filtered_amr_hits": int(len(amr_df)),
        "observed_species_pct": {k: round(v, 3) for k, v in sorted(obs.items(), key=lambda kv: -kv[1])},
    }


def _subsample_paired_fastq(r1_in: Path, r2_in: Path, r1_out: Path, r2_out: Path, frac: float, seed: int) -> int:
    rng = random.Random(seed)
    kept = 0
    p1_in = subprocess.Popen(["pigz", "-dc", "-p", "2", str(r1_in)], stdout=subprocess.PIPE, text=True)
    p2_in = subprocess.Popen(["pigz", "-dc", "-p", "2", str(r2_in)], stdout=subprocess.PIPE, text=True)
    p1_out = subprocess.Popen(["pigz", "-1", "-p", "2"], stdin=subprocess.PIPE, stdout=r1_out.open("wb"), text=True)
    p2_out = subprocess.Popen(["pigz", "-1", "-p", "2"], stdin=subprocess.PIPE, stdout=r2_out.open("wb"), text=True)
    assert p1_in.stdout and p2_in.stdout and p1_out.stdin and p2_out.stdin
    try:
        while True:
            h1 = p1_in.stdout.readline()
            h2 = p2_in.stdout.readline()
            if not h1 or not h2:
                break
            s1, pl1, q1 = p1_in.stdout.readline(), p1_in.stdout.readline(), p1_in.stdout.readline()
            s2, pl2, q2 = p2_in.stdout.readline(), p2_in.stdout.readline(), p2_in.stdout.readline()
            if rng.random() <= frac:
                p1_out.stdin.write(h1 + s1 + pl1 + q1)
                p2_out.stdin.write(h2 + s2 + pl2 + q2)
                kept += 1
    finally:
        p1_out.stdin.close()
        p2_out.stdin.close()
        p1_in.stdout.close()
        p2_in.stdout.close()
        p1_out.wait()
        p2_out.wait()
        p1_in.wait()
        p2_in.wait()
    return kept


def _mix_real_paired_fastqs(
    mic_r1: Path,
    mic_r2: Path,
    host_r1: Path,
    host_r2: Path,
    out_r1: Path,
    out_r2: Path,
    n_mic_pairs: int,
    n_host_pairs: int,
    seed: int = 42,
) -> tuple[int, int]:
    """Deterministically interleave real microbial and real HCT116 human PE read pairs."""
    if out_r1.is_file() and out_r2.is_file() and out_r1.stat().st_size > 100_000 and out_r2.stat().st_size > 100_000:
        tot = _count_fastq_gz_records(out_r1)
        if tot == n_mic_pairs + n_host_pairs:
            return n_mic_pairs, n_host_pairs

    def _read_n_pairs(r1_p: Path, r2_p: Path, limit: int) -> list[tuple[bytes, bytes]]:
        p1 = subprocess.Popen(["pigz", "-dc", "-p", "2", str(r1_p)], stdout=subprocess.PIPE)
        p2 = subprocess.Popen(["pigz", "-dc", "-p", "2", str(r2_p)], stdout=subprocess.PIPE)
        assert p1.stdout is not None and p2.stdout is not None
        pairs: list[tuple[bytes, bytes]] = []
        try:
            while len(pairs) < limit:
                h1 = p1.stdout.readline()
                h2 = p2.stdout.readline()
                if not h1 or not h2:
                    break
                rec1 = h1 + p1.stdout.readline() + p1.stdout.readline() + p1.stdout.readline()
                rec2 = h2 + p2.stdout.readline() + p2.stdout.readline() + p2.stdout.readline()
                pairs.append((rec1, rec2))
        finally:
            p1.stdout.close()
            p2.stdout.close()
            p1.terminate()
            p2.terminate()
            p1.wait()
            p2.wait()
        return pairs

    mic_recs = _read_n_pairs(mic_r1, mic_r2, n_mic_pairs)
    host_recs = _read_n_pairs(host_r1, host_r2, n_host_pairs)
    combined = mic_recs + host_recs
    random.Random(seed).shuffle(combined)

    out_r1.parent.mkdir(parents=True, exist_ok=True)
    with (
         open(out_r1, "wb") as f1,
        open(out_r2, "wb") as f2,
    ):
        p1_out = subprocess.Popen(["pigz", "-p", "4", "-1"], stdin=subprocess.PIPE, stdout=f1)
        p2_out = subprocess.Popen(["pigz", "-p", "4", "-1"], stdin=subprocess.PIPE, stdout=f2)
        assert p1_out.stdin is not None and p2_out.stdin is not None
        try:
            for r1_b, r2_b in combined:
                p1_out.stdin.write(r1_b)
                p2_out.stdin.write(r2_b)
        finally:
            p1_out.stdin.close()
            p2_out.stdin.close()
            p1_out.wait()
            p2_out.wait()
    return len(mic_recs), len(host_recs)


def _count_fastq_gz_records(fq_gz: Path) -> int:
    if not fq_gz.is_file() or fq_gz.stat().st_size == 0:
        return 0
    proc = subprocess.run(["pigz", "-dc", "-p", "4", str(fq_gz)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if proc.returncode != 0:
        with gzip.open(fq_gz, "rb") as fh:
            return sum(1 for _ in fh) // 4
    return proc.stdout.count(b"\n") // 4


def _profile_concordance(ab_df: pd.DataFrame, col_a: str, col_b: str) -> dict[str, Any]:
    real = ab_df[ab_df["feature_id"] != "Unclassified"].copy() if "feature_id" in ab_df.columns else ab_df.copy()
    p_vec = real[col_a].to_numpy(dtype=float) if col_a in real.columns else np.zeros(0)
    h_vec = real[col_b].to_numpy(dtype=float) if col_b in real.columns else np.zeros(0)
    n_det_a = int((p_vec > 0).sum())
    n_det_b = int((h_vec > 0).sum())
    p_sum = float(p_vec.sum())
    h_sum = float(h_vec.sum())
    p_rel = (100.0 * p_vec / p_sum) if p_sum > 0 else np.zeros_like(p_vec)
    h_rel = (100.0 * h_vec / h_sum) if h_sum > 0 else np.zeros_like(h_vec)
    l1 = round(float(np.sum(np.abs(p_rel - h_rel))), 3) if p_rel.size > 0 else 100.0
    pearson_r: float | None = None
    spearman_r: float | None = None
    if p_rel.size >= 3 and p_sum > 0 and h_sum > 0 and np.std(p_rel) > 0 and np.std(h_rel) > 0:
        pearson_r = round(float(np.corrcoef(p_rel, h_rel)[0, 1]), 4)
        spearman_r = round(float(pd.Series(p_rel).corr(pd.Series(h_rel), method="spearman")), 4)
    return {
        "taxa_detected_pure": n_det_a,
        "taxa_detected_host_depleted": n_det_b,
        "pearson_r": pearson_r,
        "spearman_rho": spearman_r,
        "l1_pct_points": l1,
    }


def _timed_run(
    cmd: list[str],
    env: dict[str, str],
    watch_dirs: list[Path],
    repo: Path,
    mount_roots: list[Path],
    container_image: str = "",
) -> dict[str, Any]:
    tmp_dir = Path(env["TMPDIR"])
    tmp_dir.mkdir(parents=True, exist_ok=True)
    inner_runner = (
        "import pathlib, subprocess, sys, time\n"
        "t0 = time.monotonic()\n"
        "p = subprocess.run(['/usr/bin/time', '-v', *sys.argv[1:]])\n"
        "dt = time.monotonic() - t0\n"
        "cg_peak = 0\n"
        "p_root = pathlib.Path('/sys/fs/cgroup/memory.peak')\n"
        "if p_root.is_file():\n"
        "    cg_peak = int(p_root.read_text().strip())\n"
        "sys.stderr.write(f'\\nFOCALOOP_INNER_WALL_SEC={dt:.6f}\\nFOCALOOP_CGROUP_PEAK_BYTES={cg_peak}\\n')\n"
        "sys.exit(p.returncode)\n"
    )
    if container_image:
        wrapped = [
            "docker",
            "run",
            "--rm",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--memory=32g",
            "--memory-swap=32g",
            "-v",
            "/usr/bin/time:/usr/bin/time:ro",
            "-v",
            f"{repo}:/repo:ro",
            *[arg for r in mount_roots for arg in ("-v", f"{r}:{r}")],
            "-e",
            "PYTHONPATH=/repo",
            "-e",
            f"TMPDIR={tmp_dir}",
            "-e",
            f"HOME={tmp_dir}",
            "-e",
            f"XDG_CACHE_HOME={tmp_dir / 'xdg_cache'}",
            container_image,
            "python",
            "-c",
            inner_runner,
            *cmd,
        ]
        run_env = os.environ.copy()
    else:
        wrapped = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=32G", sys.executable, "-c", inner_runner, *cmd]
        run_env = env

    with _ScratchPeakMonitor([*watch_dirs, tmp_dir], tmp_dir) as mon:
        t0 = time.monotonic()
        res = subprocess.run(wrapped, env=run_env, capture_output=True, text=True)
        outer_wall = time.monotonic() - t0
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd[:6])}\nSTDOUT:\n{res.stdout[-800:]}\nSTDERR:\n{res.stderr[-1500:]}"
        )
    m_wall = re.search(r"FOCALOOP_INNER_WALL_SEC=([0-9.]+)", res.stderr)
    m_cg = re.search(r"FOCALOOP_CGROUP_PEAK_BYTES=(\d+)", res.stderr)
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", res.stderr)
    mu = re.search(r"User time \(seconds\):\s*([0-9.]+)", res.stderr)
    ms = re.search(r"System time \(seconds\):\s*([0-9.]+)", res.stderr)
    wall = round(float(m_wall.group(1)) if m_wall else outer_wall, 2)
    rss_gib = round(int(m_rss.group(1)) / (1024.0 * 1024.0), 3) if m_rss else 0.0
    cg_gib = round(int(m_cg.group(1)) / (1024.0**3), 3) if (m_cg and int(m_cg.group(1)) > 0) else rss_gib
    cpu_s = round((float(mu.group(1)) if mu else 0.0) + (float(ms.group(1)) if ms else 0.0), 2)
    return {
        "wall_seconds": wall,
        "cpu_seconds": cpu_s,
        "peak_rss_gib": rss_gib,
        "cgroup_memory_peak_gib": cg_gib,
        "peak_scratch_bytes": mon.peak_total_bytes,
        "peak_tmpdir_bytes": mon.peak_tmpdir_bytes,
        "intermediate_bam_bytes": mon.peak_bam_bytes,
    }


def main() -> int:
    default_out_json = REPO_ROOT / "benchmarks" / "results" / "zymo_v050_metrology_summary.json"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-json", type=Path, default=default_out_json)
    ap.add_argument("--focaloop-repo", default=str(REPO_ROOT))
    ap.add_argument("--container-image", default="ghcr.io/nekrut/focaloop:0.5.1")
    ap.add_argument("--require-clean-git", action="store_true")
    ap.add_argument("--kraken2-db", type=Path, default=None)
    ap.add_argument("--python-bin", default="python")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--wgs-reads", type=int, default=1_500_000)
    args = ap.parse_args()

    work_dir = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_json = args.out_json.resolve()
    repo = Path(args.focaloop_repo).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    tmp_root = Path(os.environ.get("TMPDIR") or (work_dir / "tmp")).resolve()
    tmp_root.mkdir(parents=True, exist_ok=True)
    mount_paths = [work_dir, out_dir, tmp_root]
    if args.kraken2_db and args.kraken2_db.exists():
        mount_paths.append(args.kraken2_db.resolve())
    mount_roots = _mount_roots_for_paths(mount_paths)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo}:{env.get('PYTHONPATH', '')}"
    env["TMPDIR"] = str(tmp_root)
    py_bin = args.python_bin if args.container_image else (sys.executable if args.python_bin == "python" else args.python_bin)
    prov_block = _build_provenance(repo, args.container_image, mount_roots, env, require_clean_git=args.require_clean_git)

    report: dict[str, Any] = {
        "benchmark": "MetaLoop_ZymoBIOMICS_D6300_D6331_and_StoppingAblation",
        "focaloop_version": prov_block["focaloop_version"],
        "provenance": prov_block,
        "stages": {},
    }

    d6300_ref = _download_and_concat_ref_zip(ZYMO_D6300_REF_URL, work_dir / "refs", "D6300")
    d6331_ref = _download_and_concat_ref_zip(ZYMO_D6331_REF_URL, work_dir / "refs", "D6331")
    d6331_marker_fa, n_d6331_strains = _build_d6331_21strain_marker_panel(
        d6331_ref, work_dir / "refs" / "D6331_21strain_markers.fasta"
    )

    # 1. J6a: D6300 16S Amplicon + Warm Query (LIVE execution, zero cached outputs!)
    print("[J6a] Running live Zymo D6300 16S amplicon metrology + warm query on v0.5.1...", flush=True)
    amp_dir = work_dir / "j6a_d6300_16s"
    amp_dir.mkdir(parents=True, exist_ok=True)
    r1_list, r2_list, id_list = [], [], []
    meta_lines = ["sample_id\tcondition"]
    for sid, cond, u1, u2 in D6300_16S_SAMPLES:
        f1 = amp_dir / f"{sid}_R1.fastq.gz"
        f2 = amp_dir / f"{sid}_R2.fastq.gz"
        _stream_fastq_slice(u1, f1, 80_000)
        _stream_fastq_slice(u2, f2, 80_000)
        r1_list.append(str(f1))
        r2_list.append(str(f2))
        id_list.append(sid)
        meta_lines.append(f"{sid}\t{cond}")
    meta_tsv = amp_dir / "metadata.tsv"
    meta_tsv.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    shutil.rmtree(amp_dir / "state", ignore_errors=True)
    for old_f in out_dir.glob("j6a_d6300_*"):
        if old_f.is_file():
            old_f.unlink()

    t_j6a = _timed_run(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "metaloop",
            "--mode",
            "amplicon",
            "--reads-r1",
            *r1_list,
            "--reads-r2",
            *r2_list,
            "--read-ids",
            *id_list,
            "--manifest",
            str(meta_tsv),
            "--contrast",
            "condition:cell_std:dna_std",
            "--threads",
            str(args.threads),
            "--state-dir",
            str(amp_dir / "state"),
            "--state-archive",
            str(out_dir / "j6a_d6300_16s.focaloop.tar.zst"),
            "--out-abundance",
            str(out_dir / "j6a_d6300_16s_abundance.tsv"),
            "--out-taxonomy",
            str(out_dir / "j6a_d6300_16s_taxonomy.tsv"),
            "--out-assoc",
            str(out_dir / "j6a_d6300_16s_assoc.tsv"),
            "--out-tree",
            str(out_dir / "j6a_d6300_16s.nwk"),
            "--out-report",
            str(out_dir / "j6a_d6300_16s_report.html"),
        ],
        env,
        [amp_dir, out_dir],
        repo,
        mount_roots,
        container_image=args.container_image,
    )
    t_j6a_q = _timed_run(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "query",
            "--state",
            str(out_dir / "j6a_d6300_16s.focaloop.tar.zst"),
            "--mode",
            "diversity",
            "--contrast",
            "condition:cell_std:dna_std",
            "--out-table",
            str(out_dir / "j6a_d6300_query_diversity.tsv"),
            "--out-verdict",
            str(out_dir / "j6a_d6300_query_verdict.json"),
            "--out-report",
            str(out_dir / "j6a_d6300_query_report.html"),
        ],
        env,
        [out_dir],
        repo,
        mount_roots,
        container_image=args.container_image,
    )
    st_j6a = json.loads((amp_dir / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
    report["stages"]["J6a_D6300_16S"] = {
        "sra_accessions": ["ERR12080941", "ERR12080944", "ERR12080650", "ERR12080651"],
        "wall_seconds": t_j6a["wall_seconds"],
        "cpu_seconds": t_j6a["cpu_seconds"],
        "peak_rss_gib": t_j6a["peak_rss_gib"],
        "cgroup_memory_peak_gib": t_j6a["cgroup_memory_peak_gib"],
        "intermediate_bam_bytes": t_j6a["intermediate_bam_bytes"],
        "warm_query_seconds": t_j6a_q["wall_seconds"],
        "warm_query_cpu_seconds": t_j6a_q["cpu_seconds"],
        "warm_query_peak_rss_gib": t_j6a_q["peak_rss_gib"],
        "samples": len(id_list),
        "db_tier": st_j6a.get("summary", {}).get("db_tier", ""),
        "metrology": _score_d6300_16s(
            out_dir / "j6a_d6300_16s_abundance.tsv",
            out_dir / "j6a_d6300_16s_taxonomy.tsv",
        ),
    }

    # 2. J6b: D6300 Shotgun (Adaptive + Full 100% + 3-Seed Naive Ablation) + MAG (LIVE execution!)
    print("[J6b] Running live Zymo D6300 shotgun 3-arm ablation + MAG + FastGA/minimap2 on v0.5.1...", flush=True)
    wgs_dir = work_dir / "j6b_d6300_wgs"
    wgs_dir.mkdir(parents=True, exist_ok=True)
    d6300_r1 = wgs_dir / "d6300_wgs_R1.fastq.gz"
    d6300_r2 = wgs_dir / "d6300_wgs_R2.fastq.gz"
    n_wgs1 = _stream_fastq_slice(D6300_WGS_URLS[0], d6300_r1, args.wgs_reads)
    n_wgs2 = _stream_fastq_slice(D6300_WGS_URLS[1], d6300_r2, args.wgs_reads)

    # Delete any stale arm_* or mag_state directories so every stage runs live on 0.5.1
    for stale_d in list(wgs_dir.glob("arm_*")) + [wgs_dir / "mag_state"]:
        shutil.rmtree(stale_d, ignore_errors=True)

    def _run_d6300_shotgun_arm(label: str, r1_p: Path, r2_p: Path, adaptive: bool) -> dict[str, Any]:
        arm_d = wgs_dir / f"arm_{label}"
        shutil.rmtree(arm_d, ignore_errors=True)
        arm_d.mkdir(parents=True, exist_ok=True)
        t_arm = _timed_run(
            [
                py_bin,
                "-m",
                "focaloop.cli",
                "metaloop",
                "--mode",
                "shotgun",
                "--reads-r1",
                str(r1_p),
                "--reads-r2",
                str(r2_p),
                "--read-ids",
                "d6300_wgs",
                "--adaptive-stop" if adaptive else "--no-adaptive-stop",
                "--threads",
                str(args.threads),
                "--state-dir",
                str(arm_d / "state"),
                "--state-archive",
                str(arm_d / "shotgun.focaloop.tar.zst"),
                "--out-abundance",
                str(arm_d / "abundance.tsv"),
                "--out-taxonomy",
                str(arm_d / "taxonomy.tsv"),
                "--out-assoc",
                str(arm_d / "diversity.tsv"),
                "--out-pathways",
                str(arm_d / "pathways.tsv"),
                "--out-amr",
                str(arm_d / "amr.tsv"),
                "--out-report",
                str(arm_d / "report.html"),
            ],
            env,
            [arm_d],
            repo,
            mount_roots,
            container_image=args.container_image,
        )
        st_meta = json.loads((arm_d / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
        met = _score_d6300_shotgun(arm_d / "abundance.tsv", arm_d / "amr.tsv")
        return {
            "arm_dir": arm_d,
            **t_arm,
            "state_summary": st_meta.get("summary", {}),
            "metrology": met,
        }

    sh_adap = _run_d6300_shotgun_arm("adaptive", d6300_r1, d6300_r2, adaptive=True)
    sh_full = _run_d6300_shotgun_arm("full100", d6300_r1, d6300_r2, adaptive=False)

    for fn in ("abundance.tsv", "taxonomy.tsv", "diversity.tsv", "pathways.tsv", "amr.tsv", "report.html"):
        src = sh_adap["arm_dir"] / fn
        if src.is_file():
            shutil.copy2(src, out_dir / f"j6b_d6300_shotgun_{fn}")
    if (sh_adap["arm_dir"] / "shotgun.focaloop.tar.zst").is_file():
        shutil.copy2(sh_adap["arm_dir"] / "shotgun.focaloop.tar.zst", out_dir / "j6b_d6300_shotgun.focaloop.tar.zst")

    adap_pct = float(sh_adap["state_summary"].get("pct_streamed", 100.0) or 100.0)
    adap_frac = adap_pct / 100.0 if adap_pct > 1.0 else adap_pct
    naive_shotgun: list[dict[str, Any]] = []
    if 0.05 <= adap_frac < 0.99:
        for seed in (101, 202, 303):
            sr1 = wgs_dir / f"sub_{seed}_R1.fastq.gz"
            sr2 = wgs_dir / f"sub_{seed}_R2.fastq.gz"
            _subsample_paired_fastq(d6300_r1, d6300_r2, sr1, sr2, adap_frac, seed)
            sn = _run_d6300_shotgun_arm(f"naive_s{seed}", sr1, sr2, adaptive=False)
            naive_shotgun.append(
                {
                    "seed": seed,
                    "subsample_fraction": round(adap_frac, 4),
                    "wall_seconds": sn["wall_seconds"],
                    "cpu_seconds": sn["cpu_seconds"],
                    "peak_rss_gib": sn["peak_rss_gib"],
                    "cgroup_memory_peak_gib": sn["cgroup_memory_peak_gib"],
                    "intermediate_bam_bytes": sn["intermediate_bam_bytes"],
                    "l1_pct_points": sn["metrology"]["l1_pct_points_vs_theoretical_genomic"],
                    "bray_curtis": sn["metrology"]["bray_curtis_vs_theoretical_genomic"],
                }
            )
            sr1.unlink(missing_ok=True)
            sr2.unlink(missing_ok=True)

    # J6b MAG assembly & dereplicated abundance verification (LIVE execution!)
    mags_dir = out_dir / "j6b_d6300_mags"
    shutil.rmtree(mags_dir, ignore_errors=True)
    mags_dir.mkdir(parents=True, exist_ok=True)
    t_j6b_mag = _timed_run(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "metaloop",
            "--mode",
            "mag",
            "--reads-r1",
            str(d6300_r1),
            "--reads-r2",
            str(d6300_r2),
            "--read-ids",
            "d6300_wgs",
            "--assembler",
            "megahit",
            "--build-gene-catalog",
            "--threads",
            str(args.threads),
            "--state-dir",
            str(wgs_dir / "mag_state"),
            "--state-archive",
            str(out_dir / "j6b_d6300_mag.focaloop.tar.zst"),
            "--out-abundance",
            str(out_dir / "j6b_d6300_mag_abundance.tsv"),
            "--out-taxonomy",
            str(out_dir / "j6b_d6300_mag_taxonomy.tsv"),
            "--out-assoc",
            str(out_dir / "j6b_d6300_mag_diversity.tsv"),
            "--out-amr",
            str(out_dir / "j6b_d6300_mag_amr.tsv"),
            "--out-mag-summary",
            str(out_dir / "j6b_d6300_mag_summary.tsv"),
            "--out-gene-catalog",
            str(out_dir / "j6b_d6300_gene_catalog.fasta"),
            "--out-mags-dir",
            str(mags_dir),
            "--out-report",
            str(out_dir / "j6b_d6300_mag_report.html"),
        ],
        env,
        [wgs_dir / "mag_state", mags_dir],
        repo,
        mount_roots,
        container_image=args.container_image,
    )
    mag_fastas = sorted(p for p in mags_dir.glob("*.fa*"))
    mag_sum_df = (
        pd.read_csv(out_dir / "j6b_d6300_mag_summary.tsv", sep="\t")
        if (out_dir / "j6b_d6300_mag_summary.tsv").is_file()
        else pd.DataFrame()
    )
    mag_ab_df = (
        pd.read_csv(out_dir / "j6b_d6300_mag_abundance.tsv", sep="\t")
        if (out_dir / "j6b_d6300_mag_abundance.tsv").is_file()
        else pd.DataFrame()
    )

    ref_align_summary: dict[str, Any] = {}
    if mag_fastas:
        all_mags_fa = out_dir / "j6b_d6300_all_mags.fasta"
        with all_mags_fa.open("w", encoding="utf-8") as fout:
            for mp in mag_fastas:
                for ln in mp.read_text(encoding="utf-8", errors="replace").splitlines():
                    if ln.startswith(">"):
                        fout.write(f">{mp.stem}__{ln[1:].strip()}\n")
                    elif ln.strip():
                        fout.write(ln.strip() + "\n")
        for aln in ("fastga", "minimap2"):
            _timed_run(
                [
                    py_bin,
                    "-m",
                    "focaloop.cli",
                    "chrom-align",
                    "--asm-fasta",
                    str(all_mags_fa),
                    "--ref-fasta",
                    str(d6300_ref),
                    "--aligner",
                    aln,
                    "--threads",
                    str(args.threads),
                    "--sample-label",
                    f"MetaLoop v0.5.1 Zymo D6300 MAGs ({aln})",
                    "--ref-label",
                    "ZymoBIOMICS D6300 Closed References",
                    "--out-tsv",
                    str(out_dir / f"j6b_d6300_mags_vs_refs_{aln}.tsv"),
                    "--out-json",
                    str(out_dir / f"j6b_d6300_mags_vs_refs_{aln}.json"),
                    "--out-svg",
                    str(out_dir / f"j6b_d6300_mags_vs_refs_{aln}.svg"),
                ],
                env,
                [out_dir],
                repo,
                mount_roots,
                container_image=args.container_image,
            )
            aln_json = json.loads((out_dir / f"j6b_d6300_mags_vs_refs_{aln}.json").read_text(encoding="utf-8"))
            ref_align_summary[aln] = _sanitize_obj(aln_json, repo)

    # Conventional 32G baseline on Zymo D6300 shotgun + MAG (megahit + minimap2 + samtools sort BAMs + jgi/coverage + optional kraken2)
    conv_d6300_dir = wgs_dir / "conv_d6300_32g"
    shutil.rmtree(conv_d6300_dir, ignore_errors=True)
    conv_d6300_dir.mkdir(parents=True, exist_ok=True)
    conv_sh = conv_d6300_dir / "run_conv_d6300.sh"
    conv_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"megahit -1 {d6300_r1} -2 {d6300_r2} -t {args.threads} --min-contig-len 500 -o {conv_d6300_dir}/asm >/dev/null 2>&1",
        f"minimap2 -ax sr -t {args.threads} {conv_d6300_dir}/asm/final.contigs.fa {d6300_r1} {d6300_r2} 2>/dev/null | samtools sort -@ 4 -o {conv_d6300_dir}/d6300.sorted.bam -",
        f"samtools index -@ 4 {conv_d6300_dir}/d6300.sorted.bam",
        f"if command -v jgi_summarize_bam_contig_depths >/dev/null 2>&1\nthen\n  jgi_summarize_bam_contig_depths --outputDepth {conv_d6300_dir}/depth.txt {conv_d6300_dir}/d6300.sorted.bam\nelse\n  samtools coverage {conv_d6300_dir}/d6300.sorted.bam > {conv_d6300_dir}/depth.txt\nfi",
    ]
    if args.kraken2_db and args.kraken2_db.is_dir():
        conv_lines.append(
            f"kraken2 --db {args.kraken2_db.resolve()} --threads {args.threads} --paired {d6300_r1} {d6300_r2} "
            f"--report {conv_d6300_dir}/d6300.k2.report --output /dev/null"
        )
    conv_sh.write_text("\n".join(conv_lines) + "\n", encoding="utf-8")
    conv_sh.chmod(0o755)
    t_j6b_conv = _timed_run(["bash", str(conv_sh)], env, [conv_d6300_dir], repo, mount_roots, container_image=args.container_image)
    conv_bam_b = sum(p.stat().st_size for p in conv_d6300_dir.rglob("*.bam")) + sum(
        p.stat().st_size for p in conv_d6300_dir.rglob("*.bai")
    )
    t_j6b_conv["intermediate_bam_bytes"] = max(int(t_j6b_conv["intermediate_bam_bytes"]), conv_bam_b)
    shutil.rmtree(conv_d6300_dir, ignore_errors=True)

    for arm_lbl, arm_m in (
        ("J6a_D6300_16S", t_j6a),
        ("J6b_shotgun_adaptive", sh_adap),
        ("J6b_shotgun_full_100pct", sh_full),
        ("J6b_mag", t_j6b_mag),
    ):
        assert float(arm_m["cpu_seconds"]) > 0.0 and float(arm_m["peak_rss_gib"]) > 0.0, (
            f"Expected non-zero live telemetry on {arm_lbl}, got cpu={arm_m['cpu_seconds']}, rss={arm_m['peak_rss_gib']}"
        )

    report["stages"]["J6b_D6300_Shotgun_and_MAG"] = {
        "sra_accession": "SRR12324253",
        "reads_per_mate": min(n_wgs1, n_wgs2),
        "shotgun_adaptive": {k: v for k, v in sh_adap.items() if k != "arm_dir"},
        "shotgun_full_100pct": {k: v for k, v in sh_full.items() if k != "arm_dir"},
        "shotgun_matched_byte_naive": naive_shotgun,
        "conventional_32g_baseline": t_j6b_conv,
        "mag": {
            **t_j6b_mag,
            "recovered_mag_bins": len(mag_fastas),
            "nonzero_abundance_bins": int((mag_ab_df.iloc[:, 1] > 0).sum()) if mag_ab_df.shape[1] >= 2 else 0,
            "bins": mag_sum_df.to_dict(orient="records") if not mag_sum_df.empty else [],
            "chrom_align_vs_zymo_refs": ref_align_summary,
        },
    }

    # 3. J7: D6331 Pure vs Pure HCT116 Control + Real-Read HCT116/D6331 Mixtures (50:50 & 20:80 gDNA mass + 1:1000 cell ratio)
    print("[J7] Running live Zymo D6331 pure vs HCT116 host-depletion metrology + MAG on v0.5.1...", flush=True)
    d6331_dir = work_dir / "j7_d6331_gut"
    d6331_dir.mkdir(parents=True, exist_ok=True)
    pure_r1 = d6331_dir / "d6331_pure_R1.fastq.gz"
    pure_r2 = d6331_dir / "d6331_pure_R2.fastq.gz"
    pure_rep2_r1 = d6331_dir / "d6331_pure_rep2_R1.fastq.gz"
    pure_rep2_r2 = d6331_dir / "d6331_pure_rep2_R2.fastq.gz"
    hct_pure_r1 = d6331_dir / "hct116_pure_R1.fastq.gz"
    hct_pure_r2 = d6331_dir / "hct116_pure_R2.fastq.gz"
    hct_r1 = d6331_dir / "d6331_hct116_R1.fastq.gz"
    hct_r2 = d6331_dir / "d6331_hct116_R2.fastq.gz"

    _stream_fastq_slice(D6331_PURE_URLS[0], pure_r1, args.wgs_reads)
    _stream_fastq_slice(D6331_PURE_URLS[1], pure_r2, args.wgs_reads)
    _stream_fastq_slice(D6331_PURE_REP2_URLS[0], pure_rep2_r1, max(750_000, args.wgs_reads // 2))
    _stream_fastq_slice(D6331_PURE_REP2_URLS[1], pure_rep2_r2, max(750_000, args.wgs_reads // 2))
    _stream_fastq_slice(HCT116_PURE_URLS[0], hct_pure_r1, args.wgs_reads)
    _stream_fastq_slice(HCT116_PURE_URLS[1], hct_pure_r2, args.wgs_reads)
    _stream_fastq_slice(D6331_HCT116_URLS[0], hct_r1, args.wgs_reads)
    _stream_fastq_slice(D6331_HCT116_URLS[1], hct_r2, args.wgs_reads)

    mix50_r1 = d6331_dir / "d6331_hct116_50pct_real_R1.fastq.gz"
    mix50_r2 = d6331_dir / "d6331_hct116_50pct_real_R2.fastq.gz"
    _mix_real_paired_fastqs(
        pure_rep2_r1, pure_rep2_r2, hct_pure_r1, hct_pure_r2, mix50_r1, mix50_r2,
        args.wgs_reads // 2, args.wgs_reads - (args.wgs_reads // 2), seed=42,
    )

    mix20_r1 = d6331_dir / "d6331_hct116_20pct_real_R1.fastq.gz"
    mix20_r2 = d6331_dir / "d6331_hct116_20pct_real_R2.fastq.gz"
    n_mic20 = args.wgs_reads // 5
    _mix_real_paired_fastqs(
        pure_rep2_r1, pure_rep2_r2, hct_pure_r1, hct_pure_r2, mix20_r1, mix20_r2,
        n_mic20, args.wgs_reads - n_mic20, seed=43,
    )

    j7_r1s = [str(pure_r1), str(hct_pure_r1), str(mix50_r1), str(mix20_r1), str(hct_r1)]
    j7_r2s = [str(pure_r2), str(hct_pure_r2), str(mix50_r2), str(mix20_r2), str(hct_r2)]
    j7_ids = ["d6331_pure", "hct116_pure", "d6331_hct116_50pct", "d6331_hct116_20pct", "d6331_hct116"]

    d6331_meta = d6331_dir / "metadata.tsv"
    d6331_meta.write_text(
        "sample_id\tmatrix\thost_gdna_pct\n"
        "d6331_pure\tpure_microbial\t0.0\n"
        "hct116_pure\tpure_human_control\t100.0\n"
        "d6331_hct116_50pct\thuman_spiked\t50.0\n"
        "d6331_hct116_20pct\thuman_spiked\t80.0\n"
        "d6331_hct116\thuman_spiked\t99.99\n",
        encoding="utf-8",
    )

    # 3a. Default out-of-the-box compact 73-species marker panel (--no-adaptive-stop for full-depth host QC accounting)
    shutil.rmtree(d6331_dir / "shotgun_state", ignore_errors=True)
    shutil.rmtree(d6331_dir / "host_depleted", ignore_errors=True)
    t_j7_compact = _timed_run(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "metaloop",
            "--mode",
            "shotgun",
            "--no-adaptive-stop",
            "--reads-r1",
            *j7_r1s,
            "--reads-r2",
            *j7_r2s,
            "--read-ids",
            *j7_ids,
            "--manifest",
            str(d6331_meta),
            "--out-host-depleted-dir",
            str(d6331_dir / "host_depleted"),
            "--threads",
            str(args.threads),
            "--state-dir",
            str(d6331_dir / "shotgun_state"),
            "--state-archive",
            str(out_dir / "j7_d6331_shotgun_compact73.focaloop.tar.zst"),
            "--out-abundance",
            str(out_dir / "j7_d6331_shotgun_compact73_abundance.tsv"),
            "--out-taxonomy",
            str(out_dir / "j7_d6331_shotgun_compact73_taxonomy.tsv"),
            "--out-assoc",
            str(out_dir / "j7_d6331_shotgun_compact73_diversity.tsv"),
            "--out-pathways",
            str(out_dir / "j7_d6331_shotgun_compact73_pathways.tsv"),
            "--out-amr",
            str(out_dir / "j7_d6331_shotgun_compact73_amr.tsv"),
            "--out-report",
            str(out_dir / "j7_d6331_shotgun_compact73_report.html"),
        ],
        env,
        [d6331_dir / "shotgun_state", d6331_dir / "host_depleted"],
        repo,
        mount_roots,
        container_image=args.container_image,
    )

    # 3b. Official 21-strain D6331 closed-reference marker panel (--taxonomy-db d6331_marker_fa)
    shutil.rmtree(d6331_dir / "shotgun_21strain_state", ignore_errors=True)
    t_j7_ref = _timed_run(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "metaloop",
            "--mode",
            "shotgun",
            "--no-adaptive-stop",
            "--taxonomy-db",
            str(d6331_marker_fa),
            "--reads-r1",
            *j7_r1s,
            "--reads-r2",
            *j7_r2s,
            "--read-ids",
            *j7_ids,
            "--manifest",
            str(d6331_meta),
            "--threads",
            str(args.threads),
            "--state-dir",
            str(d6331_dir / "shotgun_21strain_state"),
            "--state-archive",
            str(out_dir / "j7_d6331_shotgun.focaloop.tar.zst"),
            "--out-abundance",
            str(out_dir / "j7_d6331_shotgun_abundance.tsv"),
            "--out-taxonomy",
            str(out_dir / "j7_d6331_shotgun_taxonomy.tsv"),
            "--out-assoc",
            str(out_dir / "j7_d6331_shotgun_diversity.tsv"),
            "--out-pathways",
            str(out_dir / "j7_d6331_shotgun_pathways.tsv"),
            "--out-amr",
            str(out_dir / "j7_d6331_shotgun_amr_strains.tsv"),
            "--out-report",
            str(out_dir / "j7_d6331_shotgun_report.html"),
        ],
        env,
        [d6331_dir / "shotgun_21strain_state"],
        repo,
        mount_roots,
        container_image=args.container_image,
    )

    hqc_df = pd.read_csv(d6331_dir / "shotgun_state" / "host_qc_stats.tsv", sep="\t")
    hd_dir = d6331_dir / "host_depleted"
    export_accounting: dict[str, dict[str, int | bool]] = {}
    for _, hrow in hqc_df.iterrows():
        sid = str(hrow["sample_id"])
        tot_in = int(hrow["total_reads"])
        host_rm = int(hrow["host_reads"])
        retained_qc = int(hrow["retained_reads"])
        qc_lowq = tot_in - host_rm - retained_qc
        exp_r1 = _count_fastq_gz_records(hd_dir / f"{sid}_R1.fastqsanger.gz")
        exp_r2 = _count_fastq_gz_records(hd_dir / f"{sid}_R2.fastqsanger.gz")
        assert exp_r1 == exp_r2 == retained_qc, (
            f"Host-depleted export mismatch on {sid}: exp_r1={exp_r1}, exp_r2={exp_r2}, retained={retained_qc}"
        )
        export_accounting[sid] = {
            "input_read_pairs": tot_in,
            "host_flagged_read_pairs": host_rm,
            "low_len_or_qual_filtered_pairs": qc_lowq,
            "retained_microbial_pairs": retained_qc,
            "exported_r1_pairs": exp_r1,
            "exported_r2_pairs": exp_r2,
            "retained_equals_exported": bool(exp_r1 == retained_qc and exp_r2 == retained_qc),
            "input_minus_host_and_qc_equals_exported": bool((tot_in - host_rm - qc_lowq) == exp_r1),
        }

    ab_compact_df = pd.read_csv(out_dir / "j7_d6331_shotgun_compact73_abundance.tsv", sep="\t")
    ab_ref21_df = pd.read_csv(out_dir / "j7_d6331_shotgun_abundance.tsv", sep="\t")

    compact_conc_50pct = _profile_concordance(ab_compact_df, "d6331_pure", "d6331_hct116_50pct")
    compact_conc_20pct = _profile_concordance(ab_compact_df, "d6331_pure", "d6331_hct116_20pct")
    compact_conc_1to1000 = _profile_concordance(ab_compact_df, "d6331_pure", "d6331_hct116")
    ref21_conc_50pct = _profile_concordance(ab_ref21_df, "d6331_pure", "d6331_hct116_50pct")
    ref21_conc_20pct = _profile_concordance(ab_ref21_df, "d6331_pure", "d6331_hct116_20pct")
    ref21_conc_1to1000 = _profile_concordance(ab_ref21_df, "d6331_pure", "d6331_hct116")

    assert compact_conc_50pct["taxa_detected_host_depleted"] > 0 and compact_conc_50pct["pearson_r"] is not None, (
        f"Expected non-empty host-depleted profile on compact73 for 50% HCT116 mix, got {compact_conc_50pct}"
    )
    assert ref21_conc_50pct["taxa_detected_host_depleted"] > 0 and ref21_conc_50pct["pearson_r"] is not None, (
        f"Expected non-empty host-depleted profile on D6331 reference panel for 50% HCT116 mix, got {ref21_conc_50pct}"
    )

    # Multi-sample MAG assembly on pure + 50% HCT116 + 1:1000 HCT116
    d6331_mags_dir = out_dir / "j7_d6331_mags"
    shutil.rmtree(d6331_mags_dir, ignore_errors=True)
    d6331_mags_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(d6331_dir / "mag_state", ignore_errors=True)
    t_j7_mag = _timed_run(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "metaloop",
            "--mode",
            "mag",
            "--reads-r1",
            str(pure_r1),
            str(mix50_r1),
            str(hct_r1),
            "--reads-r2",
            str(pure_r2),
            str(mix50_r2),
            str(hct_r2),
            "--read-ids",
            "d6331_pure",
            "d6331_hct116_50pct",
            "d6331_hct116",
            "--assembler",
            "megahit",
            "--binning-strategy",
            "multi",
            "--threads",
            str(args.threads),
            "--state-dir",
            str(d6331_dir / "mag_state"),
            "--state-archive",
            str(out_dir / "j7_d6331_mag.focaloop.tar.zst"),
            "--out-abundance",
            str(out_dir / "j7_d6331_mag_abundance.tsv"),
            "--out-taxonomy",
            str(out_dir / "j7_d6331_mag_taxonomy.tsv"),
            "--out-assoc",
            str(out_dir / "j7_d6331_mag_diversity.tsv"),
            "--out-amr",
            str(out_dir / "j7_d6331_mag_amr.tsv"),
            "--out-mag-summary",
            str(out_dir / "j7_d6331_mag_summary.tsv"),
            "--out-mags-dir",
            str(d6331_mags_dir),
            "--out-report",
            str(out_dir / "j7_d6331_mag_report.html"),
        ],
        env,
        [d6331_dir / "mag_state", d6331_mags_dir],
        repo,
        mount_roots,
        container_image=args.container_image,
    )
    d6331_mag_fastas = sorted(p for p in d6331_mags_dir.glob("*.fa*"))
    d6331_mag_sum = (
        pd.read_csv(out_dir / "j7_d6331_mag_summary.tsv", sep="\t")
        if (out_dir / "j7_d6331_mag_summary.tsv").is_file()
        else pd.DataFrame()
    )

    hct_pure_false_pos_taxa_compact = (
        int((ab_compact_df[ab_compact_df["feature_id"] != "Unclassified"]["hct116_pure"] > 0).sum())
        if "hct116_pure" in ab_compact_df.columns
        else 0
    )

    # D6331 species recall out of catalogued species + E. coli 5-strain detection metrics
    d6331_ref_real = ab_ref21_df[ab_ref21_df["feature_id"] != "Unclassified"].copy()
    n_d6331_catalog_taxa = int(len(d6331_ref_real))
    n_d6331_pure_detected = int((d6331_ref_real["d6331_pure"] > 0).sum()) if "d6331_pure" in d6331_ref_real.columns else 0
    n_d6331_50pct_detected = (
        int((d6331_ref_real["d6331_hct116_50pct"] > 0).sum())
        if "d6331_hct116_50pct" in d6331_ref_real.columns
        else 0
    )
    ecoli_rows = d6331_ref_real[
        d6331_ref_real["feature_id"].astype(str).str.contains("Escherichia_coli|E_coli|Escherichia coli", case=False, regex=True)
    ]
    n_ecoli_catalog = int(len(ecoli_rows))
    n_ecoli_pure_det = int((ecoli_rows["d6331_pure"] > 0).sum()) if ("d6331_pure" in ecoli_rows.columns and not ecoli_rows.empty) else 0
    n_ecoli_50pct_det = (
        int((ecoli_rows["d6331_hct116_50pct"] > 0).sum())
        if ("d6331_hct116_50pct" in ecoli_rows.columns and not ecoli_rows.empty)
        else 0
    )
    j7_ref_st = json.loads((d6331_dir / "shotgun_21strain_state" / "focaloop_state.json").read_text(encoding="utf-8"))
    d6331_strain_metrics = {
        "catalogued_reference_strains": n_d6331_catalog_taxa,
        "detected_strains_pure": n_d6331_pure_detected,
        "detected_strains_50pct_host_depleted": n_d6331_50pct_detected,
        "strain_recall_pure_of_catalogued": round(n_d6331_pure_detected / float(max(1, n_d6331_catalog_taxa)), 4),
        "strain_recall_50pct_host_of_catalogued": round(n_d6331_50pct_detected / float(max(1, n_d6331_catalog_taxa)), 4),
        "ecoli_catalogued_strains": n_ecoli_catalog,
        "ecoli_detected_strains_pure": n_ecoli_pure_det,
        "ecoli_detected_strains_50pct_host_depleted": n_ecoli_50pct_det,
        "n_strain_polymorphism_events_21strain_panel": j7_ref_st.get("summary", {}).get("n_strain_events", 0),
    }

    report["stages"]["J7_D6331_21Strain_Gut_and_HostDepletion"] = {
        "sra_accessions": {
            "d6331_pure": "SRR38158090",
            "d6331_pure_rep2_source": "SRR38158100",
            "hct116_pure": "SRR38158104",
            "d6331_hct116": "SRR38158092",
        },
        "sample_designs": {
            "d6331_pure": "100% pure Zymo D6331 replicate 3 (NOHOST_3)",
            "hct116_pure": "100% pure human HCT116 gDNA negative control (NOBAC_1)",
            "d6331_hct116_50pct": "Real-read 50% human HCT116 (NOBAC_1) + 50% Zymo D6331 replicate 2 (NOHOST_2) gDNA mass mixture",
            "d6331_hct116_20pct": "Real-read 80% human HCT116 (NOBAC_1) + 20% Zymo D6331 replicate 2 (NOHOST_2) gDNA mass mixture",
            "d6331_hct116": "Wet-lab 1:1000 cell-ratio spike-in (BAC3_1, ~99.99% human gDNA mass, ~167 microbial pairs in 1.5M-pair slice)",
        },
        "shotgun_wall_seconds": t_j7_compact["wall_seconds"],
        "shotgun_cpu_seconds": t_j7_compact["cpu_seconds"],
        "shotgun_peak_rss_gib": t_j7_compact["peak_rss_gib"],
        "shotgun_cgroup_memory_peak_gib": t_j7_compact["cgroup_memory_peak_gib"],
        "shotgun_intermediate_bam_bytes": t_j7_compact["intermediate_bam_bytes"],
        "shotgun_21strain_panel_wall_seconds": t_j7_ref["wall_seconds"],
        "shotgun_21strain_panel_cpu_seconds": t_j7_ref["cpu_seconds"],
        "shotgun_21strain_panel_peak_rss_gib": t_j7_ref["peak_rss_gib"],
        "n_reference_strains_in_d6331_panel": n_d6331_strains,
        "host_depletion_qc_by_sample": hqc_df.to_dict(orient="records"),
        "hct116_pure_false_positive_species_compact73": hct_pure_false_pos_taxa_compact,
        "host_depleted_export_read_accounting": export_accounting,
        "compact_73sp_panel_concordance_50pct_host": compact_conc_50pct,
        "compact_73sp_panel_concordance_80pct_host": compact_conc_20pct,
        "compact_73sp_panel_concordance_1to1000_cell": compact_conc_1to1000,
        "d6331_reference_panel_concordance_50pct_host": ref21_conc_50pct,
        "d6331_reference_panel_concordance_80pct_host": ref21_conc_20pct,
        "d6331_reference_panel_concordance_1to1000_cell": ref21_conc_1to1000,
        "d6331_species_and_ecoli_strain_metrics": d6331_strain_metrics,
        "pure_vs_host_depleted_profile_pearson_r": compact_conc_50pct["pearson_r"],
        "pure_vs_host_depleted_profile_spearman_rho": compact_conc_50pct["spearman_rho"],
        "pure_vs_host_depleted_profile_l1_pct": compact_conc_50pct["l1_pct_points"],
        "pure_vs_host_depleted_21strain_pearson_r": ref21_conc_50pct["pearson_r"],
        "pure_vs_host_depleted_21strain_l1_pct": ref21_conc_50pct["l1_pct_points"],
        "host_depleted_fastqs_emitted": sorted(p.name for p in hd_dir.glob("*.fastqsanger.gz")),
        "mag_wall_seconds": t_j7_mag["wall_seconds"],
        "mag_cpu_seconds": t_j7_mag["cpu_seconds"],
        "mag_peak_rss_gib": t_j7_mag["peak_rss_gib"],
        "mag_cgroup_memory_peak_gib": t_j7_mag["cgroup_memory_peak_gib"],
        "mag_intermediate_bam_bytes": t_j7_mag["intermediate_bam_bytes"],
        "recovered_mag_bins": len(d6331_mag_fastas),
        "bins": d6331_mag_sum.to_dict(orient="records") if not d6331_mag_sum.empty else [],
    }

    write_benchmark_json(out_dir / "zymo_v050_metrology_summary.json", report, repo)
    write_benchmark_json(out_json, report, repo)
    print(f"[done] Saved MetaLoop Zymo metrology JSON -> {out_json.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
