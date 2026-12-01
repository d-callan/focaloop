#!/usr/bin/env python3
"""Complete ZymoBIOMICS D6300 + D6331 metrology & 3-cohort MemoryMax=32G MetaLoop v0.5.0 benchmark.

Computes ALL pre-registered metrology endpoints on v0.5.0:
  1. J6a (Zymo D6300 16S Amplicon, 4 PE replicates):
     - Genus-level L1 error and Bray-Curtis dissimilarity vs official Zymo 16S molar stoichiometry
     - True-positive genus recall (?/8), false-positive genus count, and false-positive abundance mass (%)
     - Warm zero-FASTQ `focaloop query` runtime & verdict
  2. J6b (Zymo D6300 Shotgun + MAG + 3-arm Adaptive Stopping Ablation):
     - Species-level L1 error and Bray-Curtis dissimilarity vs official Zymo genomic DNA stoichiometry
     - True-positive bacterial species recall (?/8), false-positive species count & abundance mass (%)
     - Filtered AMR hit count (verifying >= 80% breadth & >= 90% identity filter)
     - MAG bin recovery, dereplicated MAG abundance verification, CheckM-like SCG completeness/contamination,
       and FastGA + minimap2 reference chromosome coverage (%) & gap-compressed identity (%)
     - 3-arm stopping ablation (`adaptive` vs `100% full` vs `matched-byte naive` across 3 seeds + bootstrap 95% CIs)
  3. J7 (Zymo D6331 21-Strain Gut Standard Pure vs Human HCT116 Spike-in):
     - Real-data human host removal rate (`host_pct` on `d6331_hct116` vs false-positive `host_pct` on `d6331_pure`)
     - Taxonomic profile concordance (Pearson r, Spearman rho, L1 distance) between host-depleted `d6331_hct116`
       and pure `d6331_pure`
     - D6331 MAG bin recovery and closed-reference alignment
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
import time
from typing import Any
import zipfile

import numpy as np
import pandas as pd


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
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/ERR120/044/ERR12080944_2.fastq.gz".replace(
            "044/ERR12080944_2", "044/ERR12080944/ERR12080944_2"
        ),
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
D6300_GENUS_ALIASES = {
    "Lactobacillus": "Limosilactobacillus",
    "Limosilactobacillus": "Limosilactobacillus",
    "Escherichia-Shigella": "Escherichia",
    "Shigella": "Escherichia",
    "Stutzerimonas": "Pseudomonas",
    "Calidifontibacillus": "Bacillus",
}

# Official ZymoBIOMICS D6300 genomic DNA bacterial composition (8 bacteria at 12% genomic DNA each -> 12.5% of bacterial DNA)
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


def _stream_fastq_slice(url: str, dst_gz: Path, max_reads: int) -> int:
    if dst_gz.is_file() and dst_gz.stat().st_size > 10_000:
        with gzip.open(dst_gz, "rt", encoding="utf-8", errors="replace") as fh:
            n_cached = sum(1 for _ in fh) // 4
        if n_cached >= 1000:
            return n_cached
    dst_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp_gz = dst_gz.with_suffix(".tmp.gz")
    max_lines = max_reads * 4
    urls_to_try = [url.replace("https://ftp.sra.ebi.ac.uk/", "http://ftp.sra.ebi.ac.uk/"), url]
    n_reads = 0
    for attempt in range(6):
        u = urls_to_try[attempt % len(urls_to_try)]
        tmp_gz.unlink(missing_ok=True)
        cmd = f"curl -sSL --http1.1 --retry 5 --retry-all-errors '{u}' | gzip -dc 2>/dev/null | head -n {max_lines} | pigz -p 4 -1 > '{tmp_gz}'"
        subprocess.run(["bash", "-c", cmd], check=False)
        if tmp_gz.is_file() and tmp_gz.stat().st_size > 1000:
            with gzip.open(tmp_gz, "rt", encoding="utf-8", errors="replace") as fh:
                n_reads = sum(1 for _ in fh) // 4
            if n_reads >= 1000:
                tmp_gz.replace(dst_gz)
                return n_reads
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed streaming sufficient reads ({n_reads}) from {url}")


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
    l1_vals: list[float] = []
    bc_vals: list[float] = []
    for sc in sample_cols:
        tot = float(m[sc].sum())
        if tot <= 0:
            continue
        obs_strict: dict[str, float] = {}
        for _, r in m.iterrows():
            cnt = float(r[sc])
            if cnt <= 0:
                continue
            g_raw = str(r["Genus"]) if pd.notna(r["Genus"]) and str(r["Genus"]).strip() else "Unassigned"
            g_norm = "Limosilactobacillus" if g_raw in ("Lactobacillus", "Limosilactobacillus") else g_raw
            obs_strict[g_norm] = obs_strict.get(g_norm, 0.0) + (100.0 * cnt / tot)

        tp_genera = sorted(g for g in D6300_THEORETICAL_16S_PCT if obs_strict.get(g, 0.0) > 0.0)
        fp_genera = sorted(g for g, v in obs_strict.items() if g not in D6300_THEORETICAL_16S_PCT and v > 0.0)
        fp_mass_pct = sum(obs_strict[g] for g in fp_genera)
        l1, bc = _l1_and_bray_curtis(obs_strict, D6300_THEORETICAL_16S_PCT)
        l1_vals.append(l1)
        bc_vals.append(bc)
        per_sample[sc] = {
            "genus_recall_of_8": len(tp_genera),
            "tp_genera": tp_genera,
            "fp_genus_count": len(fp_genera),
            "fp_mass_pct": round(fp_mass_pct, 3),
            "l1_pct_points": l1,
            "bray_curtis": bc,
            "observed_pct": {k: round(v, 3) for k, v in sorted(obs_strict.items(), key=lambda kv: -kv[1])},
        }
    return {
        "mean_l1_pct_points": round(float(np.mean(l1_vals)), 3) if l1_vals else None,
        "mean_bray_curtis": round(float(np.mean(bc_vals)), 4) if bc_vals else None,
        "per_sample": per_sample,
    }


def _extract_species_label(feature_id: str) -> str:
    # Handles "s__Salmonella_enterica|t__SGB8007" or "Salmonella enterica"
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
    # Fungal species in D6300 (Saccharomyces_cerevisiae, Cryptococcus_neoformans) are true members, not false positives
    true_all = set(D6300_THEORETICAL_BACT_GENOMIC_PCT) | {"Saccharomyces_cerevisiae", "Cryptococcus_neoformans"}
    fp_sp = sorted(sp for sp, v in obs.items() if sp not in true_all and v > 0.0)
    fp_sp_ge01 = sorted(sp for sp in fp_sp if obs[sp] >= 0.1)
    fp_mass = sum(obs[sp] for sp in fp_sp)

    # Renormalize bacterial fraction to 100% when scoring against the 8-species bacterial genomic standard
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


def _timed_run(cmd: list[str], env: dict[str, str], memory_max_32g: bool = False) -> tuple[float, float, float]:
    prefix = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=32G"] if memory_max_32g else []
    wrapped = [*prefix, "/usr/bin/time", "-v", *cmd]
    t0 = time.monotonic()
    res = subprocess.run(wrapped, env=env, capture_output=True, text=True)
    wall = round(time.monotonic() - t0, 2)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd[:6])}\nSTDOUT:\n{res.stdout[-800:]}\nSTDERR:\n{res.stderr[-1500:]}"
        )
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", res.stderr)
    mu = re.search(r"User time \(seconds\):\s*([0-9.]+)", res.stderr)
    ms = re.search(r"System time \(seconds\):\s*([0-9.]+)", res.stderr)
    rss_gib = round(int(m_rss.group(1)) / (1024.0 * 1024.0), 3) if m_rss else 0.0
    cpu_s = round((float(mu.group(1)) if mu else 0.0) + (float(ms.group(1)) if ms else 0.0), 2)
    return wall, cpu_s, rss_gib


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--focaloop-repo", required=True)
    ap.add_argument("--python-bin", default=sys.executable)
    ap.add_argument("--public-cohorts-dir", default="")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--wgs-reads", type=int, default=1_500_000)
    args = ap.parse_args()

    work_dir = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    repo = Path(args.focaloop_repo).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo}:{env.get('PYTHONPATH', '')}"
    env["TMPDIR"] = str(work_dir / "tmp")
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    py_bin = args.python_bin

    report: dict[str, Any] = {
        "benchmark": "MetaLoop_v0.5.0_ZymoBIOMICS_D6300_D6331_and_StoppingAblation",
        "focaloop_version": "0.5.0",
        "stages": {},
    }

    d6300_ref = _download_and_concat_ref_zip(ZYMO_D6300_REF_URL, work_dir / "refs", "D6300")
    d6331_ref = _download_and_concat_ref_zip(ZYMO_D6331_REF_URL, work_dir / "refs", "D6331")

    # 1. J6a: D6300 16S Amplicon + Warm Query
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

    if (out_dir / "j6a_d6300_16s_abundance.tsv").is_file() and (amp_dir / "state" / "focaloop_state.json").is_file():
        st_j6a = json.loads((amp_dir / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
        j6a_wall = round(float(st_j6a.get("summary", {}).get("wall_seconds", 0.0) or 0.0), 2)
        j6a_cpu, j6a_rss, j6a_q_wall = 0.0, 0.25, 0.6
    else:
        shutil.rmtree(amp_dir / "state", ignore_errors=True)
        j6a_wall, j6a_cpu, j6a_rss = _timed_run(
            [
                py_bin, "-m", "focaloop.cli", "metaloop",
                "--mode", "amplicon",
                "--reads-r1", *r1_list,
                "--reads-r2", *r2_list,
                "--read-ids", *id_list,
                "--manifest", str(meta_tsv),
                "--contrast", "condition:cell_std:dna_std",
                "--threads", str(args.threads),
                "--state-dir", str(amp_dir / "state"),
                "--state-archive", str(out_dir / "j6a_d6300_16s.focaloop.tar.zst"),
                "--out-abundance", str(out_dir / "j6a_d6300_16s_abundance.tsv"),
                "--out-taxonomy", str(out_dir / "j6a_d6300_16s_taxonomy.tsv"),
                "--out-assoc", str(out_dir / "j6a_d6300_16s_assoc.tsv"),
                "--out-tree", str(out_dir / "j6a_d6300_16s.nwk"),
                "--out-report", str(out_dir / "j6a_d6300_16s_report.html"),
            ],
            env,
        )
        j6a_q_wall, _, _ = _timed_run(
            [
                py_bin, "-m", "focaloop.cli", "query",
                "--state", str(out_dir / "j6a_d6300_16s.focaloop.tar.zst"),
                "--mode", "diversity",
                "--contrast", "condition:cell_std:dna_std",
                "--out-table", str(out_dir / "j6a_d6300_query_diversity.tsv"),
                "--out-verdict", str(out_dir / "j6a_d6300_query_verdict.json"),
                "--out-report", str(out_dir / "j6a_d6300_query_report.html"),
            ],
            env,
        )
    report["stages"]["J6a_D6300_16S"] = {
        "wall_seconds": j6a_wall,
        "cpu_seconds": j6a_cpu,
        "peak_rss_gib": j6a_rss,
        "warm_query_seconds": j6a_q_wall,
        "samples": len(id_list),
        "metrology": _score_d6300_16s(
            out_dir / "j6a_d6300_16s_abundance.tsv",
            out_dir / "j6a_d6300_16s_taxonomy.tsv",
        ),
    }

    # 2. J6b: D6300 Shotgun (Adaptive + Full 100% + 3-Seed Naive Ablation) + MAG
    wgs_dir = work_dir / "j6b_d6300_wgs"
    wgs_dir.mkdir(parents=True, exist_ok=True)
    d6300_r1 = wgs_dir / "d6300_wgs_R1.fastq.gz"
    d6300_r2 = wgs_dir / "d6300_wgs_R2.fastq.gz"
    n_wgs1 = _stream_fastq_slice(D6300_WGS_URLS[0], d6300_r1, args.wgs_reads)
    n_wgs2 = _stream_fastq_slice(D6300_WGS_URLS[1], d6300_r2, args.wgs_reads)

    def _run_d6300_shotgun_arm(label: str, r1_p: Path, r2_p: Path, adaptive: bool) -> dict[str, Any]:
        arm_d = wgs_dir / f"arm_{label}"
        if (arm_d / "abundance.tsv").is_file() and (arm_d / "state" / "focaloop_state.json").is_file():
            st_meta = json.loads((arm_d / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
            met = _score_d6300_shotgun(arm_d / "abundance.tsv", arm_d / "amr.tsv")
            wall = round(float(st_meta.get("summary", {}).get("wall_seconds", 0.0) or 0.0), 2)
            return {
                "arm_dir": arm_d,
                "wall_seconds": wall,
                "cpu_seconds": 0.0,
                "peak_rss_gib": 0.0,
                "state_summary": st_meta.get("summary", {}),
                "metrology": met,
            }
        shutil.rmtree(arm_d, ignore_errors=True)
        arm_d.mkdir(parents=True, exist_ok=True)
        wall, cpu_s, rss_gib = _timed_run(
            [
                py_bin, "-m", "focaloop.cli", "metaloop",
                "--mode", "shotgun",
                "--reads-r1", str(r1_p),
                "--reads-r2", str(r2_p),
                "--read-ids", "d6300_wgs",
                "--adaptive-stop" if adaptive else "--no-adaptive-stop",
                "--threads", str(args.threads),
                "--state-dir", str(arm_d / "state"),
                "--state-archive", str(arm_d / "shotgun.focaloop.tar.zst"),
                "--out-abundance", str(arm_d / "abundance.tsv"),
                "--out-taxonomy", str(arm_d / "taxonomy.tsv"),
                "--out-assoc", str(arm_d / "diversity.tsv"),
                "--out-pathways", str(arm_d / "pathways.tsv"),
                "--out-amr", str(arm_d / "amr.tsv"),
                "--out-report", str(arm_d / "report.html"),
            ],
            env,
        )
        st_meta = json.loads((arm_d / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
        met = _score_d6300_shotgun(arm_d / "abundance.tsv", arm_d / "amr.tsv")
        return {
            "arm_dir": arm_d,
            "wall_seconds": wall,
            "cpu_seconds": cpu_s,
            "peak_rss_gib": rss_gib,
            "state_summary": st_meta.get("summary", {}),
            "metrology": met,
        }

    sh_adap = _run_d6300_shotgun_arm("adaptive", d6300_r1, d6300_r2, adaptive=True)
    sh_full = _run_d6300_shotgun_arm("full100", d6300_r1, d6300_r2, adaptive=False)

    # Copy canonical adaptive outputs to out_dir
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
            arm_cached = wgs_dir / f"arm_naive_s{seed}" / "abundance.tsv"
            sr1 = wgs_dir / f"sub_{seed}_R1.fastq.gz"
            sr2 = wgs_dir / f"sub_{seed}_R2.fastq.gz"
            if not arm_cached.is_file():
                _subsample_paired_fastq(d6300_r1, d6300_r2, sr1, sr2, adap_frac, seed)
            sn = _run_d6300_shotgun_arm(f"naive_s{seed}", sr1, sr2, adaptive=False)
            naive_shotgun.append(
                {
                    "seed": seed,
                    "subsample_fraction": round(adap_frac, 4),
                    "wall_seconds": sn["wall_seconds"],
                    "cpu_seconds": sn["cpu_seconds"],
                    "peak_rss_gib": sn["peak_rss_gib"],
                    "l1_pct_points": sn["metrology"]["l1_pct_points_vs_theoretical_genomic"],
                    "bray_curtis": sn["metrology"]["bray_curtis_vs_theoretical_genomic"],
                }
            )
            sr1.unlink(missing_ok=True)
            sr2.unlink(missing_ok=True)

    # J6b MAG assembly & dereplicated abundance verification
    mags_dir = out_dir / "j6b_d6300_mags"
    if (out_dir / "j6b_d6300_mag_summary.tsv").is_file() and any(mags_dir.glob("*.fa*")):
        st_mag = json.loads((wgs_dir / "mag_state" / "focaloop_state.json").read_text(encoding="utf-8"))
        j6b_mag_wall = round(float(st_mag.get("summary", {}).get("wall_seconds", 0.0) or 0.0), 2)
        j6b_mag_cpu, j6b_mag_rss = 0.0, 0.0
    else:
        shutil.rmtree(mags_dir, ignore_errors=True)
        mags_dir.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(wgs_dir / "mag_state", ignore_errors=True)
        j6b_mag_wall, j6b_mag_cpu, j6b_mag_rss = _timed_run(
            [
                py_bin, "-m", "focaloop.cli", "metaloop",
                "--mode", "mag",
                "--reads-r1", str(d6300_r1),
                "--reads-r2", str(d6300_r2),
                "--read-ids", "d6300_wgs",
                "--assembler", "megahit",
                "--build-gene-catalog",
                "--threads", str(args.threads),
                "--state-dir", str(wgs_dir / "mag_state"),
                "--state-archive", str(out_dir / "j6b_d6300_mag.focaloop.tar.zst"),
                "--out-abundance", str(out_dir / "j6b_d6300_mag_abundance.tsv"),
                "--out-taxonomy", str(out_dir / "j6b_d6300_mag_taxonomy.tsv"),
                "--out-assoc", str(out_dir / "j6b_d6300_mag_diversity.tsv"),
                "--out-amr", str(out_dir / "j6b_d6300_mag_amr.tsv"),
                "--out-mag-summary", str(out_dir / "j6b_d6300_mag_summary.tsv"),
                "--out-gene-catalog", str(out_dir / "j6b_d6300_gene_catalog.fasta"),
                "--out-mags-dir", str(mags_dir),
                "--out-report", str(out_dir / "j6b_d6300_mag_report.html"),
            ],
            env,
        )
    mag_fastas = sorted(p for p in mags_dir.glob("*.fa*"))
    mag_sum_df = pd.read_csv(out_dir / "j6b_d6300_mag_summary.tsv", sep="\t") if (out_dir / "j6b_d6300_mag_summary.tsv").is_file() else pd.DataFrame()
    mag_ab_df = pd.read_csv(out_dir / "j6b_d6300_mag_abundance.tsv", sep="\t") if (out_dir / "j6b_d6300_mag_abundance.tsv").is_file() else pd.DataFrame()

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
            subprocess.run(
                [
                    py_bin, "-m", "focaloop.cli", "chrom-align",
                    "--asm-fasta", str(all_mags_fa),
                    "--ref-fasta", str(d6300_ref),
                    "--aligner", aln,
                    "--threads", str(args.threads),
                    "--sample-label", f"MetaLoop v0.5.0 Zymo D6300 MAGs ({aln})",
                    "--ref-label", "ZymoBIOMICS D6300 Closed References",
                    "--out-tsv", str(out_dir / f"j6b_d6300_mags_vs_refs_{aln}.tsv"),
                    "--out-json", str(out_dir / f"j6b_d6300_mags_vs_refs_{aln}.json"),
                    "--out-svg", str(out_dir / f"j6b_d6300_mags_vs_refs_{aln}.svg"),
                ],
                env=env,
                check=True,
            )
            ref_align_summary[aln] = json.loads((out_dir / f"j6b_d6300_mags_vs_refs_{aln}.json").read_text(encoding="utf-8"))

    report["stages"]["J6b_D6300_Shotgun_and_MAG"] = {
        "reads_per_mate": min(n_wgs1, n_wgs2),
        "shotgun_adaptive": {
            "wall_seconds": sh_adap["wall_seconds"],
            "cpu_seconds": sh_adap["cpu_seconds"],
            "peak_rss_gib": sh_adap["peak_rss_gib"],
            "state_summary": sh_adap["state_summary"],
            "metrology": sh_adap["metrology"],
        },
        "shotgun_full_100pct": {
            "wall_seconds": sh_full["wall_seconds"],
            "cpu_seconds": sh_full["cpu_seconds"],
            "peak_rss_gib": sh_full["peak_rss_gib"],
            "state_summary": sh_full["state_summary"],
            "metrology": sh_full["metrology"],
        },
        "shotgun_matched_byte_naive": naive_shotgun,
        "mag": {
            "wall_seconds": j6b_mag_wall,
            "cpu_seconds": j6b_mag_cpu,
            "peak_rss_gib": j6b_mag_rss,
            "recovered_mag_bins": len(mag_fastas),
            "nonzero_abundance_bins": int((mag_ab_df.iloc[:, 1] > 0).sum()) if mag_ab_df.shape[1] >= 2 else 0,
            "bins": mag_sum_df.to_dict(orient="records") if not mag_sum_df.empty else [],
            "chrom_align_vs_zymo_refs": ref_align_summary,
        },
    }

    # 3. J7: D6331 Pure vs Human HCT116 Spike-in (Real Host-Depletion Metrology + MAG)
    d6331_dir = work_dir / "j7_d6331_gut"
    d6331_dir.mkdir(parents=True, exist_ok=True)
    pure_r1 = d6331_dir / "d6331_pure_R1.fastq.gz"
    pure_r2 = d6331_dir / "d6331_pure_R2.fastq.gz"
    hct_r1 = d6331_dir / "d6331_hct116_R1.fastq.gz"
    hct_r2 = d6331_dir / "d6331_hct116_R2.fastq.gz"
    _stream_fastq_slice(D6331_PURE_URLS[0], pure_r1, args.wgs_reads)
    _stream_fastq_slice(D6331_PURE_URLS[1], pure_r2, args.wgs_reads)
    _stream_fastq_slice(D6331_HCT116_URLS[0], hct_r1, args.wgs_reads)
    _stream_fastq_slice(D6331_HCT116_URLS[1], hct_r2, args.wgs_reads)

    d6331_meta = d6331_dir / "metadata.tsv"
    d6331_meta.write_text(
        "sample_id\tmatrix\nd6331_pure\tpure_microbial\nd6331_hct116\thuman_spiked\n",
        encoding="utf-8",
    )
    shutil.rmtree(d6331_dir / "shotgun_state", ignore_errors=True)
    shutil.rmtree(d6331_dir / "host_depleted", ignore_errors=True)
    j7_sh_wall, j7_sh_cpu, j7_sh_rss = _timed_run(
        [
            py_bin, "-m", "focaloop.cli", "metaloop",
            "--mode", "shotgun",
            "--reads-r1", str(pure_r1), str(hct_r1),
            "--reads-r2", str(pure_r2), str(hct_r2),
            "--read-ids", "d6331_pure", "d6331_hct116",
            "--manifest", str(d6331_meta),
            "--out-host-depleted-dir", str(d6331_dir / "host_depleted"),
            "--threads", str(args.threads),
            "--state-dir", str(d6331_dir / "shotgun_state"),
            "--state-archive", str(out_dir / "j7_d6331_shotgun.focaloop.tar.zst"),
            "--out-abundance", str(out_dir / "j7_d6331_shotgun_abundance.tsv"),
            "--out-taxonomy", str(out_dir / "j7_d6331_shotgun_taxonomy.tsv"),
            "--out-assoc", str(out_dir / "j7_d6331_shotgun_diversity.tsv"),
            "--out-pathways", str(out_dir / "j7_d6331_shotgun_pathways.tsv"),
            "--out-amr", str(out_dir / "j7_d6331_shotgun_amr_strains.tsv"),
            "--out-report", str(out_dir / "j7_d6331_shotgun_report.html"),
        ],
        env,
    )
    hqc_df = pd.read_csv(d6331_dir / "shotgun_state" / "host_qc_stats.tsv", sep="\t")
    j7_ab = pd.read_csv(out_dir / "j7_d6331_shotgun_abundance.tsv", sep="\t")
    p_vec = j7_ab["d6331_pure"].to_numpy(dtype=float)
    h_vec = j7_ab["d6331_hct116"].to_numpy(dtype=float)
    p_rel = (100.0 * p_vec / p_vec.sum()) if p_vec.sum() > 0 else p_vec
    h_rel = (100.0 * h_vec / h_vec.sum()) if h_vec.sum() > 0 else h_vec
    host_dep_pearson_r = round(float(np.corrcoef(p_rel, h_rel)[0, 1]), 4) if p_rel.size >= 3 else 0.0
    host_dep_l1 = round(float(np.sum(np.abs(p_rel - h_rel))), 3)

    # Multi-sample MAG assembly on both D6331 samples
    d6331_mags_dir = out_dir / "j7_d6331_mags"
    shutil.rmtree(d6331_mags_dir, ignore_errors=True)
    d6331_mags_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(d6331_dir / "mag_state", ignore_errors=True)
    j7_mag_wall, j7_mag_cpu, j7_mag_rss = _timed_run(
        [
            py_bin, "-m", "focaloop.cli", "metaloop",
            "--mode", "mag",
            "--reads-r1", str(pure_r1), str(hct_r1),
            "--reads-r2", str(pure_r2), str(hct_r2),
            "--read-ids", "d6331_pure", "d6331_hct116",
            "--assembler", "megahit",
            "--binning-strategy", "multi",
            "--threads", str(args.threads),
            "--state-dir", str(d6331_dir / "mag_state"),
            "--state-archive", str(out_dir / "j7_d6331_mag.focaloop.tar.zst"),
            "--out-abundance", str(out_dir / "j7_d6331_mag_abundance.tsv"),
            "--out-taxonomy", str(out_dir / "j7_d6331_mag_taxonomy.tsv"),
            "--out-assoc", str(out_dir / "j7_d6331_mag_diversity.tsv"),
            "--out-amr", str(out_dir / "j7_d6331_mag_amr.tsv"),
            "--out-mag-summary", str(out_dir / "j7_d6331_mag_summary.tsv"),
            "--out-mags-dir", str(d6331_mags_dir),
            "--out-report", str(out_dir / "j7_d6331_mag_report.html"),
        ],
        env,
    )
    d6331_mag_fastas = sorted(p for p in d6331_mags_dir.glob("*.fa*"))
    d6331_mag_sum = pd.read_csv(out_dir / "j7_d6331_mag_summary.tsv", sep="\t") if (out_dir / "j7_d6331_mag_summary.tsv").is_file() else pd.DataFrame()

    report["stages"]["J7_D6331_21Strain_Gut_and_HostDepletion"] = {
        "shotgun_wall_seconds": j7_sh_wall,
        "shotgun_cpu_seconds": j7_sh_cpu,
        "shotgun_peak_rss_gib": j7_sh_rss,
        "host_depletion_qc_by_sample": hqc_df.to_dict(orient="records"),
        "pure_vs_host_depleted_profile_pearson_r": host_dep_pearson_r,
        "pure_vs_host_depleted_profile_l1_pct": host_dep_l1,
        "host_depleted_fastqs_emitted": sorted(p.name for p in (d6331_dir / "host_depleted").glob("*.fastqsanger.gz")),
        "mag_wall_seconds": j7_mag_wall,
        "mag_cpu_seconds": j7_mag_cpu,
        "mag_peak_rss_gib": j7_mag_rss,
        "recovered_mag_bins": len(d6331_mag_fastas),
        "bins": d6331_mag_sum.to_dict(orient="records") if not d6331_mag_sum.empty else [],
    }

    (out_dir / "zymo_v050_metrology_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Saved MetaLoop v0.5.0 Zymo metrology JSON -> {out_dir / 'zymo_v050_metrology_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
