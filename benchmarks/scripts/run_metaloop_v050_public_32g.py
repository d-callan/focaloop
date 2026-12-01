#!/usr/bin/env python3
"""Execute MemoryMax=32G benchmarks for Focaloop MetaLoop v0.5.0 across 3 public cohorts + chained Query."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import pandas as pd


def _run_32g_timed(cmd: list[str], env: dict[str, str]) -> dict[str, Any]:
    wrapped = [
        "systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=32G",
        "/usr/bin/time", "-v",
        *cmd,
    ]
    t0 = time.monotonic()
    res = subprocess.run(wrapped, env=env, capture_output=True, text=True)
    wall = round(time.monotonic() - t0, 3)
    if res.returncode != 0:
        raise RuntimeError(
            f"Benchmark command failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout[-1200:]}\nSTDERR:\n{res.stderr[-1500:]}"
        )
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s+(\d+)", res.stderr)
    peak_rss_kb = int(m_rss.group(1)) if m_rss else 0
    return {
        "wall_seconds": wall,
        "peak_rss_kb": peak_rss_kb,
        "peak_rss_gib": round(peak_rss_kb / (1024.0 * 1024.0), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--focaloop-repo", required=True)
    ap.add_argument("--public-cohorts-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--python-bin", default=sys.executable)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    repo = Path(args.focaloop_repo).resolve()
    pub = Path(args.public_cohorts_dir).resolve()
    work_base = Path(args.work_dir).resolve()
    out_json = Path(args.out_json).resolve()
    py_bin = args.python_bin

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo}:{env.get('PYTHONPATH', '')}"
    env["TMPDIR"] = str(work_base / "tmp")
    shutil.rmtree(work_base, ignore_errors=True)
    (work_base / "tmp").mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            py_bin, "-c",
            "from focaloop.metaloop.native import compile_meta_core_lib, compile_meta_depth_stream_bin; "
            "compile_meta_core_lib(); compile_meta_depth_stream_bin()",
        ],
        env=env,
        check=True,
    )

    results: dict[str, Any] = {"focaloop_version": "0.5.0"}

    # Cohort 1: 48-sample Parkinson's mouse gut 16S V4 cohort (amplicon)
    print("[bench 1/3] Running Cohort 1: 48-sample mouse gut 16S V4 amplicon cohort under MemoryMax=32G ...", flush=True)
    c1_dir = pub / "mouse_gut_parkinsons_16s"
    c1_out = work_base / "c1_amplicon"
    c1_out.mkdir(parents=True, exist_ok=True)
    c1_fqs = sorted(c1_dir.glob("*.fastq.gz"))
    c1_ids = [re.sub(r"^10483\.", "", p.name.split("_")[0]) for p in c1_fqs]
    c1_bytes = sum(p.stat().st_size for p in c1_fqs)

    c1_cmd = [
        py_bin, "-m", "focaloop.cli", "metaloop",
        "--mode", "auto",
        "--reads", *[str(p) for p in c1_fqs],
        "--read-ids", *c1_ids,
        "--manifest", str(c1_dir / "metadata.tsv"),
        "--trunc-len-f", "150",
        "--batch-col", "cage_id",
        "--contrast", "genotype:susceptible:wild type",
        "--threads", str(args.threads),
        "--state-dir", str(c1_out / "state"),
        "--state-archive", str(c1_out / "c1.focaloop.tar.zst"),
        "--out-abundance", str(c1_out / "abund.tsv"),
        "--out-taxonomy", str(c1_out / "tax.tsv"),
        "--out-assoc", str(c1_out / "assoc.tsv"),
        "--out-tree", str(c1_out / "tree.nwk"),
        "--out-report", str(c1_out / "report.html"),
    ]
    t_c1 = _run_32g_timed(c1_cmd, env)
    c1_meta = json.loads((c1_out / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
    c1_alpha = pd.read_csv(c1_out / "state" / "alpha_diversity.tsv", sep="\t")

    q1_t0 = time.monotonic()
    subprocess.run(
        [
            py_bin, "-m", "focaloop.cli", "query",
            "--state", str(c1_out / "c1.focaloop.tar.zst"),
            "--mode", "meta_assoc",
            "--contrast", "donor_status:PD:Healthy",
            "--out-table", str(c1_out / "q1.tsv"),
            "--out-verdict", str(c1_out / "q1.json"),
            "--out-state-archive", str(c1_out / "c1_q1.focaloop.tar.zst"),
        ],
        env=env,
        check=True,
    )
    q1_wall = round(time.monotonic() - q1_t0, 3)
    q1_ver = json.loads((c1_out / "q1.json").read_text(encoding="utf-8"))

    q2_t0 = time.monotonic()
    subprocess.run(
        [
            py_bin, "-m", "focaloop.cli", "query",
            "--state", str(c1_out / "c1_q1.focaloop.tar.zst"),
            "--mode", "diversity",
            "--contrast", "donor_status:PD:Healthy",
            "--n-perm", "199",
            "--out-table", str(c1_out / "q2_div.tsv"),
            "--out-verdict", str(c1_out / "q2_div.json"),
        ],
        env=env,
        check=True,
    )
    q2_wall = round(time.monotonic() - q2_t0, 3)
    q2_df = pd.read_csv(c1_out / "q2_div.tsv", sep="\t")
    q2_ver = json.loads((c1_out / "q2_div.json").read_text(encoding="utf-8"))

    results["cohort_1_amplicon_48samples"] = {
        "cohort_description": "Longitudinal Parkinson mouse gut 16S V4 microbiome cohort across host genotypes, human donor statuses, and housing cages",
        "n_samples": len(c1_fqs),
        "compressed_input_mib": round(c1_bytes / (1024 * 1024), 2),
        "auto_detected_modality": c1_meta["modality"],
        "sensor": c1_meta["sensor"],
        "n_nonchimeric_asvs": c1_meta["summary"]["n_features"],
        "mean_shannon_bits": round(float(c1_alpha["shannon_entropy"].mean()), 3),
        "mean_faith_pd": round(float(c1_alpha["faith_pd"].mean()), 3),
        "intermediate_bam_bytes": len(list(c1_out.rglob("*.bam"))),
        **t_c1,
        "warm_query_1_assoc_seconds": q1_wall,
        "warm_query_1_verdict": q1_ver["verdict"],
        "warm_query_2_diversity_seconds": q2_wall,
        "warm_query_2_verdict": q2_ver["verdict"],
        "warm_query_new_bytes": q2_ver["new_bytes"],
        "donor_pd_vs_healthy_permanova": q2_df.to_dict(orient="records"),
    }

    # Cohort 2: 6-sample Crohn surgery human stool paired-end shotgun
    print("[bench 2/3] Running Cohort 2: 6-sample human gut surgical resection shotgun cohort under MemoryMax=32G ...", flush=True)
    c2_dir = pub / "crohns_surgery_shotgun"
    c2_out = work_base / "c2_shotgun"
    c2_out.mkdir(parents=True, exist_ok=True)
    c2_mdf = pd.read_csv(c2_dir / "metadata.tsv", sep="\t")
    c2_r1s = [str(c2_dir / r) for r in c2_mdf["r1"]]
    c2_r2s = [str(c2_dir / r) for r in c2_mdf["r2"]]
    c2_ids = list(c2_mdf["sample_id"])
    c2_bytes = sum(Path(p).stat().st_size for p in c2_r1s + c2_r2s)

    c2_cmd = [
        py_bin, "-m", "focaloop.cli", "metaloop",
        "--mode", "auto",
        "--reads-r1", *c2_r1s,
        "--reads-r2", *c2_r2s,
        "--read-ids", *c2_ids,
        "--manifest", str(c2_dir / "metadata.tsv"),
        "--contrast", "timepoint:post_surgery:pre_surgery",
        "--threads", str(args.threads),
        "--state-dir", str(c2_out / "state"),
        "--state-archive", str(c2_out / "c2.focaloop.tar.zst"),
        "--out-abundance", str(c2_out / "abund.tsv"),
        "--out-taxonomy", str(c2_out / "tax.tsv"),
        "--out-assoc", str(c2_out / "assoc.tsv"),
        "--out-pathways", str(c2_out / "pathways.tsv"),
        "--out-amr", str(c2_out / "amr.tsv"),
        "--out-report", str(c2_out / "report.html"),
    ]
    t_c2 = _run_32g_timed(c2_cmd, env)
    c2_meta = json.loads((c2_out / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
    c2_hqc = pd.read_csv(c2_out / "state" / "host_qc_stats.tsv", sep="\t")
    c2_amr = pd.read_csv(c2_out / "amr.tsv", sep="\t") if (c2_out / "amr.tsv").is_file() else pd.DataFrame()
    c2_pwy = pd.read_csv(c2_out / "pathways.tsv", sep="\t") if (c2_out / "pathways.tsv").is_file() else pd.DataFrame()

    c2_q0 = time.monotonic()
    subprocess.run(
        [
            py_bin, "-m", "focaloop.cli", "query",
            "--state", str(c2_out / "c2.focaloop.tar.zst"),
            "--mode", "diversity",
            "--contrast", "timepoint:post_surgery:pre_surgery",
            "--n-perm", "199",
            "--out-table", str(c2_out / "q_div.tsv"),
            "--out-verdict", str(c2_out / "q_div.json"),
        ],
        env=env,
        check=True,
    )
    c2_q_wall = round(time.monotonic() - c2_q0, 3)
    c2_q_ver = json.loads((c2_out / "q_div.json").read_text(encoding="utf-8"))

    results["cohort_2_shotgun_6samples"] = {
        "cohort_description": "Paired-end human stool shotgun metagenomic cohort comparing pre-operative and six-month post-operative intestinal resection states",
        "n_samples": len(c2_ids),
        "compressed_input_mib": round(c2_bytes / (1024 * 1024), 2),
        "total_read_pairs": int(c2_hqc["total_reads"].sum()),
        "total_bases_gbp": round(float(c2_hqc["total_bases"].sum()) / 1e9, 3),
        "auto_detected_modality": c2_meta["modality"],
        "sensor": c2_meta["sensor"],
        "host_reads_removed": int(c2_hqc["host_reads"].sum()),
        "mean_host_pct": round(float(c2_hqc["host_pct"].mean()), 4),
        "n_pathways_quantified": int(len(c2_pwy)),
        "n_amr_vf_hits": int(len(c2_amr)),
        "top_amr_genes": sorted({(g.split("~~~")[1] if "~~~" in g else g) for g in c2_amr["gene_id"].astype(str)})[:10] if not c2_amr.empty else [],
        "n_strain_events": c2_meta["summary"]["n_strain_events"],
        "intermediate_bam_bytes": len(list(c2_out.rglob("*.bam"))),
        **t_c2,
        "warm_query_diversity_seconds": c2_q_wall,
        "warm_query_diversity_verdict": c2_q_ver["verdict"],
    }

    # Cohort 3: 5-sample constructed differential-coverage 4-genome community MAG benchmark
    print("[bench 3/3] Running Cohort 3: 5-sample constructed 4-genome differential-coverage MAG cohort under MemoryMax=32G ...", flush=True)
    c3_dir = pub / "multi_sample_community_mag"
    c3_out = work_base / "c3_mag"
    c3_out.mkdir(parents=True, exist_ok=True)
    c3_mdf = pd.read_csv(c3_dir / "metadata.tsv", sep="\t")
    c3_ids = list(c3_mdf["sample_id"])
    c3_r1s = [str(c3_dir / f"{s}_R1.fastq.gz") for s in c3_ids]
    c3_r2s = [str(c3_dir / f"{s}_R2.fastq.gz") for s in c3_ids]
    c3_bytes = sum(Path(p).stat().st_size for p in c3_r1s + c3_r2s)

    c3_cmd = [
        py_bin, "-m", "focaloop.cli", "metaloop",
        "--mode", "mag",
        "--reads-r1", *c3_r1s,
        "--reads-r2", *c3_r2s,
        "--read-ids", *c3_ids,
        "--manifest", str(c3_dir / "metadata.tsv"),
        "--group-col", "coassembly_group",
        "--assembler", "megahit",
        "--binning-strategy", "multi",
        "--min-contig-len", "500",
        "--min-mag-completeness", "40.0",
        "--ani-threshold", "0.95",
        "--build-gene-catalog",
        "--threads", str(args.threads),
        "--state-dir", str(c3_out / "state"),
        "--state-archive", str(c3_out / "c3.focaloop.tar.zst"),
        "--out-abundance", str(c3_out / "coverm.tsv"),
        "--out-taxonomy", str(c3_out / "gtdb.tsv"),
        "--out-mag-summary", str(c3_out / "mags.tsv"),
        "--out-report", str(c3_out / "report.html"),
    ]
    t_c3 = _run_32g_timed(c3_cmd, env)
    c3_meta = json.loads((c3_out / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
    c3_quast = pd.read_csv(c3_out / "state" / "quast_summary.tsv", sep="\t")
    c3_mags = pd.read_csv(c3_out / "mags.tsv", sep="\t")
    c3_cov = pd.read_csv(c3_out / "coverm.tsv", sep="\t") if (c3_out / "coverm.tsv").is_file() else pd.DataFrame()

    c3_q0 = time.monotonic()
    subprocess.run(
        [
            py_bin, "-m", "focaloop.cli", "query",
            "--state", str(c3_out / "c3.focaloop.tar.zst"),
            "--mode", "diversity",
            "--contrast", "regime:high_nutrient:low_nutrient",
            "--n-perm", "99",
            "--out-table", str(c3_out / "q_mag_div.tsv"),
            "--out-verdict", str(c3_out / "q_mag_div.json"),
        ],
        env=env,
        check=True,
    )
    c3_q_wall = round(time.monotonic() - c3_q0, 3)
    c3_q_ver = json.loads((c3_out / "q_mag_div.json").read_text(encoding="utf-8"))

    results["cohort_3_mag_5samples"] = {
        "cohort_description": "Five-replicate constructed 4-genome differential-coverage microbial community cohort undergoing pooled de novo assembly, zero-BAM multi-sample ensemble binning, species dereplication, and 95% gene catalog clustering",
        "n_samples": len(c3_ids),
        "compressed_input_mib": round(c3_bytes / (1024 * 1024), 2),
        "assembled_total_bp": int(c3_quast["Total length"].sum()),
        "assembled_contig_n50": int(c3_quast["N50"].max()),
        "n_refined_mags": int(len(c3_mags)),
        "nonzero_abundance_bins": int((c3_cov.iloc[:, 1:].sum(axis=1) > 0).sum()) if c3_cov.shape[1] >= 2 else 0,
        "mean_mag_completeness": round(float(c3_mags["completeness"].mean()), 2) if not c3_mags.empty else 0.0,
        "mean_mag_contamination": round(float(c3_mags["contamination"].mean()), 2) if not c3_mags.empty else 0.0,
        "gene_catalog": c3_meta["extra"].get("gene_catalog", {}),
        "intermediate_bam_bytes": len(list(c3_out.rglob("*.bam"))),
        **t_c3,
        "warm_query_diversity_seconds": c3_q_wall,
        "warm_query_diversity_verdict": c3_q_ver["verdict"],
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(work_base, ignore_errors=True)
    print(f"[done] Wrote {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
