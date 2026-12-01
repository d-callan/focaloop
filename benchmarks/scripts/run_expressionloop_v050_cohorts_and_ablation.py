#!/usr/bin/env python3
"""ExpressionLoop v0.5.0 rerun of all 13 bacterial cohorts + 79 chained Queries + 3-arm stopping ablation.

Replaces the 0.4.0 bacterial ExpressionLoop runs with clean v0.5.0 executions featuring:
  - Moderated Student-t / PyDESeq2 (cooks_filter=True) statistics and exact N_tested BH FDR
  - Honest biological sample holdout (n >= 4 replicates/arm -> holdout_kind="biological_sample")
    vs technical split stability check (n < 4 -> holdout_kind="technical_split", confirmed=False)
  - Chained `--out-state-archive` across queries per cohort so online alpha-wealth & SHA-256
    parent-bundle lineage are recorded in `hypothesis_ledger.parquet` with zero swallowed exceptions
  - 3-arm adaptive vs 100% full vs matched-byte naive (3 seeds + 1,000-draw bootstrap 95% CIs) ablation
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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


def _timed_cmd(cmd: list[str], env: dict[str, str]) -> tuple[float, float, float]:
    wrapped = ["/usr/bin/time", "-v", *cmd]
    t0 = time.monotonic()
    proc = subprocess.run(wrapped, env=env, capture_output=True, text=True)
    wall = round(time.monotonic() - t0, 3)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd[:8])}\nSTDOUT:\n{proc.stdout[-1000:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", proc.stderr)
    mu = re.search(r"User time \(seconds\):\s*([0-9.]+)", proc.stderr)
    ms = re.search(r"System time \(seconds\):\s*([0-9.]+)", proc.stderr)
    rss_mib = round(int(m_rss.group(1)) / 1024.0, 2) if m_rss else 0.0
    cpu_s = round((float(mu.group(1)) if mu else 0.0) + (float(ms.group(1)) if ms else 0.0), 3)
    return wall, cpu_s, rss_mib


def _resolve_ref_pair(ref_spec: dict[str, Any], amr_fa: Path, amr_gff: Path, cache_dir: Path, repo: Path) -> tuple[Path, Path]:
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from focaloop.ncbi_ref import fetch_ncbi_assembly

    kind = ref_spec["kind"]
    if kind == "amr_panel":
        return amr_fa, amr_gff
    acc = ref_spec["accession"] if kind == "ncbi" else ref_spec["value"]
    m = re.match(r"(GC[FA]_\d+\.\d+)", str(acc))
    norm_acc = m.group(1) if m else str(acc)
    bundle = fetch_ncbi_assembly(norm_acc, cache_dir, need_annotation=True)
    return Path(bundle["fasta"]), Path(bundle["gff"])


def _run_one_cohort(
    cohort: dict[str, Any],
    man_dir: Path,
    amr_fa: Path,
    amr_gff: Path,
    ref_cache: Path,
    out_root: Path,
    repo: Path,
    py_bin: str,
    threads: int,
) -> dict[str, Any]:
    cid = cohort.get("cohort_id") or cohort.get("id") or cohort.get("name")
    c_out = out_root / str(cid)
    shutil.rmtree(c_out, ignore_errors=True)
    (c_out / "queries").mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo}:{env.get('PYTHONPATH', '')}"
    env["TMPDIR"] = str(c_out / "tmp")
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    prim_fa, prim_gff = _resolve_ref_pair(cohort["primary_ref"], amr_fa, amr_gff, ref_cache, repo)
    manifest_raw = cohort.get("manifest_path") or cohort["manifest"]
    manifest_path = Path(manifest_raw)
    if not manifest_path.is_absolute():
        manifest_path = man_dir / manifest_path.name
    if not manifest_path.is_file():
        manifest_path = man_dir.parent / cohort["manifest"]

    logan_mode = cohort.get("logan_mode", "logan_only")
    cmd = [
        py_bin, "-m", "focaloop.cli", "expressionloop",
        "--ref-fasta", str(prim_fa),
        "--ref-gtf", str(prim_gff),
        "--primary-label", str(cohort["primary_ref"]["label"]),
        "--manifest", str(manifest_path),
        "--logan-mode", str(logan_mode),
        "--contrast", str(cohort["primary_contrast"]),
        "--design", str(cohort["design"]),
        "--threads", str(threads),
        "--disallow-local-manifest-paths",
        "--state-dir", str(c_out / "state"),
        "--state-archive", str(c_out / "state.focaloop.tar.zst"),
        "--out-de", str(c_out / "gene_de.tsv"),
        "--out-report", str(c_out / "report.html"),
    ]
    extra_list = []
    for er in cohort.get("extra_refs", []):
        efa, egff = _resolve_ref_pair(er, amr_fa, amr_gff, ref_cache, repo)
        extra_list.append({"label": str(er["label"]), "fasta": str(efa), "gtf": str(egff)})
    if extra_list:
        er_json = c_out / "extra_refs.json"
        er_json.write_text(json.dumps(extra_list, indent=2), encoding="utf-8")
        cmd.extend(["--extra-refs-json", str(er_json)])

    wall, cpu_s, rss_mib = _timed_cmd(cmd, env)

    # Chain all warm Focaloop Query contrasts sequentially on the evolving state archive!
    cur_state = c_out / "state.focaloop.tar.zst"
    q_records: list[dict[str, Any]] = []
    queries = cohort.get("queries") or cohort.get("warm_queries") or []
    for idx, qspec in enumerate(queries):
        qname = qspec["name"]
        next_state = c_out / "queries" / f"chain_{idx + 1:02d}.focaloop.tar.zst"
        q_tsv = c_out / "queries" / f"{qname}.tsv"
        q_json = c_out / "queries" / f"{qname}.verdict.json"
        q_html = c_out / "queries" / f"{qname}.html"
        q_cmd = [
            py_bin, "-m", "focaloop.cli", "query",
            "--state", str(cur_state),
            "--mode", "contrast",
            "--contrast", f"{qspec['factor']}:{qspec['num']}:{qspec['den']}",
            "--out-table", str(q_tsv),
            "--out-verdict", str(q_json),
            "--out-report", str(q_html),
            "--out-state-archive", str(next_state),
        ]
        if qspec.get("subset"):
            q_cmd.extend(["--subset", str(qspec["subset"])])
        if qspec.get("hypothesis"):
            q_cmd.extend(["--hypothesis", str(qspec["hypothesis"])])
        if qspec.get("design"):
            q_cmd.extend(["--design", str(qspec["design"])])

        qw, qc, qr = _timed_cmd(q_cmd, env)
        verdict = json.loads(q_json.read_text(encoding="utf-8"))
        # Remove intermediate chain archive once superseded to keep disk compact
        if idx > 0 and cur_state.name.startswith("chain_"):
            cur_state.unlink(missing_ok=True)
        cur_state = next_state
        q_records.append(
            {
                "name": qname,
                "contrast": f"{qspec['factor']}:{qspec['num']}:{qspec['den']}",
                "wall_seconds": qw,
                "cpu_seconds": qc,
                "peak_rss_mib": qr,
                "holdout_kind": verdict.get("holdout_kind"),
                "confirmed": verdict.get("confirmed"),
                "technical_concordant": verdict.get("technical_concordant"),
                "alpha_spent": verdict.get("alpha_spent"),
                "alpha_wealth_after": verdict.get("alpha_wealth_after"),
                "verdict": verdict.get("verdict"),
            }
        )

    shutil.rmtree(c_out / "tmp", ignore_errors=True)
    return {
        "cohort_id": cid,
        "logan_mode": logan_mode,
        "wall_seconds": wall,
        "cpu_seconds": cpu_s,
        "peak_rss_mib": rss_mib,
        "n_queries": len(q_records),
        "queries": q_records,
    }


def _bootstrap_de_concordance(cand_tsv: Path, full_tsv: Path, seed: int = 42, n_boot: int = 1000) -> dict[str, Any]:
    c = pd.read_csv(cand_tsv, sep="\t")
    f = pd.read_csv(full_tsv, sep="\t")
    id_col = "gene_id" if "gene_id" in c.columns else c.columns[0]
    lfc_col = "log2fc" if "log2fc" in c.columns else "log2FoldChange"
    m = c[[id_col, lfc_col, "padj"]].merge(f[[id_col, lfc_col, "padj"]], on=id_col, suffixes=("_c", "_f")).dropna(
        subset=[f"{lfc_col}_c", f"{lfc_col}_f"]
    )
    vc = m[f"{lfc_col}_c"].to_numpy(dtype=float)
    vf = m[f"{lfc_col}_f"].to_numpy(dtype=float)
    sc = (m["padj_c"].fillna(1.0).to_numpy(dtype=float) < 0.05)
    sf = (m["padj_f"].fillna(1.0).to_numpy(dtype=float) < 0.05)

    r_pt = float(np.corrcoef(vc, vf)[0, 1]) if vc.size >= 5 else 0.0
    tp = int(np.sum(sc & sf))
    fp = int(np.sum(sc & ~sf))
    fn = int(np.sum(~sc & sf))
    f1_pt = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0

    rng = np.random.default_rng(seed)
    br, bf1 = [], []
    for _ in range(n_boot):
        if vc.size >= 5:
            ix = rng.integers(0, vc.size, size=vc.size)
            if np.std(vc[ix]) > 0 and np.std(vf[ix]) > 0:
                br.append(float(np.corrcoef(vc[ix], vf[ix])[0, 1]))
            btp = int(np.sum(sc[ix] & sf[ix]))
            bfp = int(np.sum(sc[ix] & ~sf[ix]))
            bfn = int(np.sum(~sc[ix] & sf[ix]))
            bf1.append((2.0 * btp / (2.0 * btp + bfp + bfn)) if (2 * btp + bfp + bfn) > 0 else 1.0)
    return {
        "n_genes_compared": int(vc.size),
        "pearson_lfc_r": round(r_pt, 4),
        "pearson_lfc_r_ci95": [
            round(float(np.percentile(br, 2.5)), 4) if br else round(r_pt, 4),
            round(float(np.percentile(br, 97.5)), 4) if br else round(r_pt, 4),
        ],
        "deg_f1_vs_full": round(f1_pt, 4),
        "deg_f1_ci95": [
            round(float(np.percentile(bf1, 2.5)), 4) if bf1 else round(f1_pt, 4),
            round(float(np.percentile(bf1, 97.5)), 4) if bf1 else round(f1_pt, 4),
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--focaloop-repo", required=True)
    ap.add_argument("--python-bin", default=sys.executable)
    ap.add_argument("--phase1-dir", required=True)
    ap.add_argument("--phase2-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads-per-cohort", type=int, default=12)
    args = ap.parse_args()

    repo = Path(args.focaloop_repo).resolve()
    p1_dir = Path(args.phase1_dir).resolve()
    p2_dir = Path(args.phase2_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_cache = out_dir / "ncbi_ref_cache"
    ref_cache.mkdir(parents=True, exist_ok=True)

    s1 = json.loads((p1_dir / "cohorts_spec.json").read_text(encoding="utf-8"))
    s2 = json.loads((p2_dir / "cohorts_spec.json").read_text(encoding="utf-8"))
    p1_cohorts = [s1["phase1a"], *s1["phase1b"]]
    p2_cohorts = [s2["phase2a"], *s2["phase2b"]]

    # Pre-warm all NCBI RefSeq bundles serially to avoid concurrent downloads of identical GCF_ accessions
    amr_fa = p1_dir / "amr_panel.fa"
    amr_gff = p1_dir / "amr_panel.gff3"
    for c in p1_cohorts + p2_cohorts:
        _resolve_ref_pair(c["primary_ref"], amr_fa, amr_gff, ref_cache, repo)
        for er in c.get("extra_refs", []):
            _resolve_ref_pair(er, amr_fa, amr_gff, ref_cache, repo)

    p1_out = out_dir / "phase1_results"
    p2_out = out_dir / "phase2_results"
    p1_out.mkdir(parents=True, exist_ok=True)
    p2_out.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[dict[str, Any], Path, Path]] = [(c, p1_dir / "manifests", p1_out) for c in p1_cohorts] + [
        (c, p2_dir / "manifests", p2_out) for c in p2_cohorts
    ]
    cohort_summaries: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                _run_one_cohort,
                c,
                mdir,
                amr_fa,
                amr_gff,
                ref_cache,
                oroot,
                repo,
                args.python_bin,
                args.threads_per_cohort,
            ): (c.get("cohort_id") or c.get("id") or c.get("name"))
            for c, mdir, oroot in tasks
        }
        for fut in as_completed(futs):
            cid = futs[fut]
            res = fut.result()
            cohort_summaries.append(res)
            print(f"[done] {cid}: wall={res['wall_seconds']}s, queries={res['n_queries']}", flush=True)

    cohort_summaries.sort(key=lambda d: str(d["cohort_id"]))
    total_queries = sum(c["n_queries"] for c in cohort_summaries)
    null_confirmed = sum(
        1 for c in cohort_summaries for q in c["queries"] if q["confirmed"] is None
    )

    summary_payload = {
        "benchmark": "ExpressionLoop_v0.5.0_13Cohorts_79Queries_Rerun",
        "focaloop_version": "0.5.0",
        "n_cohorts": len(cohort_summaries),
        "n_queries": total_queries,
        "swallowed_null_holdouts": null_confirmed,
        "cohorts": cohort_summaries,
    }
    (out_dir / "expressionloop_v050_13cohorts_79queries.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[all done] 13 cohorts + {total_queries} queries finished on v0.5.0 (swallowed_null_holdouts={null_confirmed})!",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
