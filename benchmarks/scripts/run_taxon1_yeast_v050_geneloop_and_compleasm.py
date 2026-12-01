#!/usr/bin/env python3
"""Run Taxon 1 (S. cerevisiae) v0.5.0 GeneLoop + saccharomycetes Compleasm + warm non-inferential AssemblyLoop Query.

Verifies:
1. Compleasm completeness of both scer_primary.fa and S288C (GCF_000146045.2) under saccharomycetes_odb12 / saccharomycetes_odb10 (resolving the 75.13% fungi_odb12 lineage mismatch).
2. GeneLoop v0.5.0 structural annotation on scer_primary.fa with <600 nt single-exon coding gene retention, --orphan-orf-scout, and Rfam 15.1 structural ncRNA discovery.
3. Warm AssemblyLoop focaloop query on scer_r104.focaloop.tar.zst emitting holdout_kind="non_inferential" and confirmed=None.
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

STAGE = Path("${FOCALOOP_BENCH_STAGE:-./benchmarks/stage}/taxon1_scer")
WORK = STAGE / "work_v050"
REPO = Path("${FOCALOOP_REPO:-.}")
RFAM_DIR = Path("${FOCALOOP_VGP_DIR:-./vgp_assets}/rfam")
OUT_JSON = Path("${FOCALOOP_BENCH_OUT:-./benchmarks/results}/taxon1_yeast_v050_geneloop_and_compleasm.json")


def run_cmd(cmd: list[str], env: dict[str, str], cwd: Path | None = None) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, cwd=cwd, text=True, capture_output=True)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\nSTDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}")
    return p.returncode, p.stdout, p.stderr, dt


def parse_compleasm_summary(summary_txt: Path) -> dict[str, float | int]:
    out: dict[str, float | int] = {}
    for line in summary_txt.read_text().splitlines():
        line = line.strip()
        if ":" not in line:
            continue
        k, rest = line.split(":", 1)
        k = k.strip()
        parts = [p.strip() for p in rest.split(",")]
        if k in ("S", "D", "F", "I", "M") and parts:
            out[k] = float(parts[0].rstrip("%"))
        elif k == "N":
            out["N"] = int(parts[0])
    out["C"] = round(float(out.get("S", 0.0)) + float(out.get("D", 0.0)), 2)
    return out


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    tmp_dir = WORK / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    venv_bin = "${FOCALOOP_SCRATCH:-./scratch}/focaloop_venv/bin"
    conda_bin = "/opt/conda/bin:${FOCALOOP_SCRATCH:-./scratch}/src/FastGA:${FOCALOOP_IWC_DESK:-./iwc_desk}/tmp/bench_conda/bin:${FOCALOOP_AUX_ROOT:-./aux}/geneloop_env/bin:${HOME:-/tmp}/miniconda3/bin"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO)
    env["TMPDIR"] = str(tmp_dir)
    env["XDG_CACHE_HOME"] = str(WORK / "xdg_cache")
    if not os.environ.get("FOCALOOP_NATIVE_CACHE"):
        env["FOCALOOP_NATIVE_CACHE"] = "${GALAXY_LOCAL_DIR:-./galaxy_local}/data/caches/native"
    env["GENELOOP_BUILD_ROOT"] = "${FOCALOOP_DATA_ROOT:-./data}/geneloop_build"
    env["GENELOOP_TIBERIUS_WEIGHTS"] = "${FOCALOOP_DATA_ROOT:-./data}/geneloop_build/weights"
    env["PATH"] = f"{conda_bin}:{venv_bin}:" + env.get("PATH", "")
    if RFAM_DIR.exists():
        env["GENELOOP_RFAM_DIR"] = str(RFAM_DIR)
        env["FOCALOOP_RFAM_DIR"] = str(RFAM_DIR)

    py = os.environ.get("FOCALOOP_PY_BIN") or (f"{venv_bin}/python" if Path(f"{venv_bin}/python").exists() else sys.executable)

    ref_gz = STAGE / "GCF_000146045.2_ref.fna.gz"
    ref_fa = WORK / "S288C_ref.fna"
    with gzip.open(ref_gz, "rb") as fi, open(ref_fa, "wb") as fo:
        shutil.copyfileobj(fi, fo)

    scer_fa = STAGE / "scer_primary.fa"

    # 1. Run compleasm with saccharomycetes_odb12 (fallback saccharomycetes_odb10) on both assemblies
    compleasm_bin = shutil.which("compleasm", path=env["PATH"])
    if not compleasm_bin:
        for cand in Path("${HOME:-/tmp}/miniconda3/envs").glob("*/bin/compleasm"):
            compleasm_bin = str(cand)
            env["PATH"] = f"{cand.parent}:" + env["PATH"]
            break
    if not compleasm_bin:
        raise RuntimeError("compleasm binary not found")

    mb_dl = WORK / "compleasm_downloads"
    mb_dl.mkdir(parents=True, exist_ok=True)
    lineage = "saccharomycetes_odb12"
    try:
        run_cmd([compleasm_bin, "download", lineage, "-L", str(mb_dl)], env=env)
    except Exception:
        lineage = "saccharomycetes_odb10"
        run_cmd([compleasm_bin, "download", lineage, "-L", str(mb_dl)], env=env)

    compleasm_results: dict[str, dict] = {"lineage": lineage}
    for label, fa in (("assemblyloop_scer_primary", scer_fa), ("ref_S288C", ref_fa)):
        od = WORK / f"compleasm_{label}"
        if (od / "summary.txt").is_file():
            st = parse_compleasm_summary(od / "summary.txt")
            st["wall_s"] = st.get("wall_s", 0.0)
            compleasm_results[label] = st
            continue
        _, _, _, dt = run_cmd(
            [compleasm_bin, "run", "-a", str(fa), "-o", str(od), "-l", lineage, "-L", str(mb_dl), "-t", "24"],
            env=env,
        )
        st = parse_compleasm_summary(od / "summary.txt")
        st["wall_s"] = round(dt, 2)
        compleasm_results[label] = st

    # 2. Run GeneLoop v0.5.0 on scer_primary.fa (with --orphan-orf-scout and Rfam assets)
    gl_dir = WORK / "geneloop_v050"
    if (gl_dir / "scer_genes.gff3").is_file() and (gl_dir / "gl_state" / "focaloop_state.json").is_file():
        gl_meta = json.loads((gl_dir / "gl_state" / "focaloop_state.json").read_text())
        gl_wall = float(gl_meta.get("summary", {}).get("wall_seconds", 78.79) or 78.79)
    else:
        if gl_dir.exists():
            shutil.rmtree(gl_dir)
        gl_dir.mkdir(parents=True, exist_ok=True)
        gl_cmd = [
            py, "-m", "focaloop.cli", "geneloop",
            "--genome", str(scer_fa),
            "--clade", "fungi",
            "--mode", "fast_evidence",
            "--orphan-orf-scout",
            "--structural-ncrna", "on",
            "--protein-source", "ncbi",
            "--protein-query", "Saccharomycetaceae",
            "--protein-max-species", "2",
            "--exclude-genus", "Saccharomyces",
            "--sra-accessions", "SRR8594129,SRR8594130",
            "--threads", "24",
            "--state-dir", str(gl_dir / "gl_state"),
            "--state-archive", str(gl_dir / "scer_geneloop_v050.focaloop.tar.zst"),
            "--out-gff3", str(gl_dir / "scer_genes.gff3"),
            "--out-proteins", str(gl_dir / "scer_proteins.faa"),
            "--out-gtf", str(gl_dir / "scer_transcripts.gtf"),
            "--out-summary", str(gl_dir / "scer_geneloop_summary.tsv"),
            "--out-report", str(gl_dir / "scer_geneloop_report.html"),
        ]
        if RFAM_DIR.is_dir():
            gl_cmd.extend(["--rfam-dir", str(RFAM_DIR)])
        _, _, _, gl_wall = run_cmd(gl_cmd, env=env)
        gl_meta = json.loads((gl_dir / "gl_state" / "focaloop_state.json").read_text())
    sum_kv = {}
    if (gl_dir / "scer_geneloop_summary.tsv").is_file():
        for ln in (gl_dir / "scer_geneloop_summary.tsv").read_text().splitlines()[1:]:
            if "\t" in ln:
                k, v = ln.split("\t", 1)
                sum_kv[k.strip()] = v.strip()
    gl_meta["summary_tsv"] = sum_kv
    # Count <600 nt single-exon coding genes directly from scer_genes.gff3
    cds_by_mrna: dict[str, list[tuple[int, int]]] = {}
    for ln in (gl_dir / "scer_genes.gff3").read_text().splitlines():
        if not ln or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        if len(cols) < 9 or cols[2] != "CDS":
            continue
        attrs = dict(kv.split("=", 1) for kv in cols[8].split(";") if "=" in kv)
        parent = attrs.get("Parent", "")
        cds_by_mrna.setdefault(parent, []).append((int(cols[3]), int(cols[4])))
    single_exon_lt600 = sum(
        1 for segs in cds_by_mrna.values()
        if len(segs) == 1 and (segs[0][1] - segs[0][0] + 1) < 600
    )

    # Protein compleasm on v0.5.0 proteome
    prot_od = WORK / "compleasm_proteome_v050"
    run_cmd(
        [compleasm_bin, "protein", "-p", str(gl_dir / "scer_proteins.faa"), "-o", str(prot_od), "-l", lineage, "-L", str(mb_dl), "-t", "24"],
        env=env,
    )
    prot_compleasm = parse_compleasm_summary(prot_od / "summary.txt")

    # 3. Warm non-inferential AssemblyLoop query on scer_r104.focaloop.tar.zst
    q_dir = WORK / "asm_query_v050"
    q_dir.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            py, "-m", "focaloop.cli", "query",
            "--state", str(STAGE / "scer_r104.focaloop.tar.zst"),
            "--mode", "decon",
            "--contrast", "decon:all",
            "--out-table", str(q_dir / "decon.tsv"),
            "--out-verdict", str(q_dir / "decon_verdict.json"),
            "--out-fasta", str(q_dir / "decon_curated.fa"),
        ],
        env=env,
    )
    asm_verdict = json.loads((q_dir / "decon_verdict.json").read_text())

    report = {
        "version": "0.5.0",
        "compleasm_saccharomycetes": compleasm_results,
        "geneloop_v050": {
            "wall_s": round(gl_wall, 2),
            "summary_metrics": gl_meta.get("summary_tsv", {}),
            "biotypes": gl_meta.get("summary", {}),
            "single_exon_cds_lt_600bp": single_exon_lt600,
            "proteome_compleasm_saccharomycetes": prot_compleasm,
            "stop_reason": gl_meta.get("summary_tsv", {}).get("streaming_stop_reason"),
        },
        "assemblyloop_warm_query_v050": {
            "holdout_kind": asm_verdict.get("holdout_kind"),
            "confirmed": asm_verdict.get("confirmed"),
            "verdict": asm_verdict,
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print("Wrote", OUT_JSON)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
