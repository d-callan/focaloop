#!/usr/bin/env python3
"""Clean-SHA containerized GeneLoop benchmark on human GRCh38 chr1+19+22 (358.9 Mbp, 10 RNA-seq runs).

Executes GeneLoop (--clade vertebrate --mode fast_evidence --exclude-genus Homo) on human GRCh38
chromosomes 1, 19, and 22 using the 10 ERR315* RNA-seq runs in benchmarks/manifests/hsap_chr1_19_22_sra_runs.json,
measures single-node peak work+output disk bytes via a 0.25s background monitor, runs Compleasm
(primates_odb12) on the predicted proteome, and scores base, exon, intron, transcript, and locus
sensitivity/precision/F1 with gffcompare against official GRCh38 RefSeq (GCF_000001405.40).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import build_provenance, write_benchmark_json  # noqa: E402
from run_taxon1_yeast_v050_geneloop_and_compleasm import (  # noqa: E402
    _extract_protein_coding_gff3,
    _parse_gffcompare_stats,
    _write_longest_isoform_proteome,
    parse_compleasm_summary,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _DiskPeakMonitor:
    def __init__(self, dirs: list[Path]) -> None:
        self.dirs = [d.resolve() for d in dirs]
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, daemon=True)

    def _scan(self) -> None:
        tot = 0
        seen: set[Path] = set()
        for root in self.dirs:
            if not root.exists():
                continue
            for dp, _, fns in os.walk(root):
                for fn in fns:
                    fp = Path(dp) / fn
                    if fp in seen:
                        continue
                    seen.add(fp)
                    try:
                        tot += fp.stat().st_size
                    except OSError:
                        continue
        self.peak_bytes = max(self.peak_bytes, tot)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._scan()
            self._stop.wait(0.25)
        self._scan()

    def __enter__(self) -> _DiskPeakMonitor:
        self._scan()
        self._thr.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        self._thr.join(timeout=5.0)


def _mount_roots(paths: list[Path]) -> list[Path]:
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


def _timed_exec(
    cmd: list[str],
    env: dict[str, str],
    watch_dirs: list[Path],
    repo: Path,
    mount_roots: list[Path],
    container_image: str,
    mem_limit: str = "64g",
) -> dict[str, Any]:
    tmp_d = Path(env["TMPDIR"])
    tmp_d.mkdir(parents=True, exist_ok=True)
    inner = (
        "import pathlib, subprocess, sys, time\n"
        "t0 = time.monotonic()\n"
        "p = subprocess.run(['/usr/bin/time', '-v', *sys.argv[1:]])\n"
        "dt = time.monotonic() - t0\n"
        "cg = pathlib.Path('/sys/fs/cgroup/memory.peak')\n"
        "cg_b = int(cg.read_text().strip()) if cg.is_file() else 0\n"
        "sys.stderr.write(f'\\nFOCALOOP_INNER_WALL_SEC={dt:.6f}\\nFOCALOOP_CGROUP_PEAK_BYTES={cg_b}\\n')\n"
        "sys.exit(p.returncode)\n"
    )
    if container_image:
        wrapped = [
            "docker",
            "run",
            "--rm",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            f"--memory={mem_limit}",
            f"--memory-swap={mem_limit}",
            "-v",
            "/usr/bin/time:/usr/bin/time:ro",
            "-v",
            f"{repo}:/repo:ro",
            *[a for r in mount_roots for a in ("-v", f"{r}:{r}")],
            "-e",
            "PYTHONPATH=/repo",
            "-e",
            f"TMPDIR={tmp_d}",
            "-e",
            f"HOME={tmp_d}",
            container_image,
            "python",
            "-c",
            inner,
            *cmd,
        ]
        run_env = os.environ.copy()
    else:
        wrapped = ["/usr/bin/time", "-v", *cmd]
        run_env = env

    with _DiskPeakMonitor([*watch_dirs, tmp_d]) as mon:
        t0 = time.monotonic()
        res = subprocess.run(wrapped, env=run_env, capture_output=True, text=True)
        wall_ext = time.monotonic() - t0
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd[:6])}\n{res.stderr[-1500:]}")
    mw = re.search(r"FOCALOOP_INNER_WALL_SEC=([0-9.]+)", res.stderr)
    mcg = re.search(r"FOCALOOP_CGROUP_PEAK_BYTES=(\d+)", res.stderr)
    mrss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", res.stderr)
    mu = re.search(r"User time \(seconds\):\s*([0-9.]+)", res.stderr)
    ms = re.search(r"System time \(seconds\):\s*([0-9.]+)", res.stderr)
    wall_s = float(mw.group(1)) if mw else wall_ext
    cpu_s = (float(mu.group(1)) if mu else 0.0) + (float(ms.group(1)) if ms else 0.0)
    rss_gib = round(int(mrss.group(1)) / (1024.0**2), 3) if mrss else 0.0
    cg_gib = round(int(mcg.group(1)) / (1024.0**3), 3) if (mcg and int(mcg.group(1)) > 0) else rss_gib
    return {
        "wall_seconds": round(wall_s, 2),
        "wall_hours": round(wall_s / 3600.0, 4),
        "cpu_seconds": round(cpu_s, 2),
        "cpu_hours": round(cpu_s / 3600.0, 4),
        "peak_rss_gib": rss_gib,
        "cgroup_memory_peak_gib": cg_gib,
        "peak_work_plus_output_disk_bytes": mon.peak_bytes,
        "peak_work_plus_output_disk_gb": round(mon.peak_bytes / 1e9, 4),
    }


def main() -> int:
    default_man = REPO_ROOT / "benchmarks" / "manifests" / "hsap_chr1_19_22_sra_runs.json"
    default_out = REPO_ROOT / "benchmarks" / "results" / "geneloop_human_chr1_19_22_v051.json"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--focaloop-repo", type=Path, default=REPO_ROOT)
    ap.add_argument("--container-image", default="ghcr.io/nekrut/focaloop:0.5.1")
    ap.add_argument("--require-clean-git", action="store_true")
    ap.add_argument("--genome-fasta", type=Path, required=True, help="GRCh38 chr1+19+22 FASTA")
    ap.add_argument("--refseq-gff3", type=Path, required=True, help="GRCh38 chr1+19+22 RefSeq GFF3")
    ap.add_argument("--sra-manifest-json", type=Path, default=default_man)
    ap.add_argument("--protein-fasta", type=Path, default=None, help="Optional non-Homo vertebrate protein homology FASTA")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=default_out)
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()

    repo = args.focaloop_repo.resolve()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(os.environ.get("TMPDIR") or (work / "tmp")).resolve()
    tmp_root.mkdir(parents=True, exist_ok=True)

    mpaths = [args.genome_fasta.resolve(), args.refseq_gff3.resolve(), args.sra_manifest_json.resolve(), work, tmp_root]
    if args.protein_fasta and args.protein_fasta.exists():
        mpaths.append(args.protein_fasta.resolve())
    mroots = _mount_roots(mpaths)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo)
    env["TMPDIR"] = str(tmp_root)
    py_bin = "python" if args.container_image else sys.executable
    prov = build_provenance(
        repo=repo,
        container_image=args.container_image,
        require_clean_git=args.require_clean_git,
        mount_roots=mroots,
        env=env,
        conda_tools=("samtools", "minimap2", "gffcompare", "compleasm", "miniprot", "stringtie"),
    )

    man = json.loads(args.sra_manifest_json.read_text(encoding="utf-8"))
    sra_csv = ",".join(man["rnaseq_sra_runs"])

    gl_out = work / "geneloop_hsap_chr1_19_22"
    shutil.rmtree(gl_out, ignore_errors=True)
    gl_out.mkdir(parents=True, exist_ok=True)

    gl_cmd = [
        py_bin,
        "-m",
        "focaloop.cli",
        "geneloop",
        "--genome",
        str(args.genome_fasta.resolve()),
        "--clade",
        "vertebrate",
        "--mode",
        "fast_evidence",
        "--exclude-genus",
        "Homo",
        "--sra-accessions",
        sra_csv,
        "--threads",
        str(args.threads),
        "--state-dir",
        str(gl_out / "state"),
        "--state-archive",
        str(gl_out / "hsap_chr1_19_22.focaloop.tar.zst"),
        "--out-gff3",
        str(gl_out / "genes.gff3"),
        "--out-proteins",
        str(gl_out / "proteins.faa"),
        "--out-gtf",
        str(gl_out / "transcripts.gtf"),
        "--out-summary",
        str(gl_out / "geneloop_summary.tsv"),
        "--out-report",
        str(gl_out / "report.html"),
    ]
    if args.protein_fasta and args.protein_fasta.is_file():
        gl_cmd.extend(["--protein-source", "fasta", "--protein-fasta", str(args.protein_fasta.resolve())])
    else:
        gl_cmd.extend(["--protein-source", "ncbi", "--protein-query", "Mammalia", "--protein-max-species", "2"])

    t_gl = _timed_exec(gl_cmd, env, [gl_out], repo, mroots, args.container_image)

    # Evaluate with gffcompare against GRCh38 chr1+19+22 RefSeq
    gffc_d = work / "gffcompare_eval"
    shutil.rmtree(gffc_d, ignore_errors=True)
    gffc_d.mkdir(parents=True, exist_ok=True)
    ref_cod_gff = gffc_d / "ref_coding.gff3"
    pred_cod_gff = gffc_d / "pred_coding.gff3"
    ref_cod_n = _extract_protein_coding_gff3(args.refseq_gff3.resolve(), ref_cod_gff)
    pred_cod_n = _extract_protein_coding_gff3(gl_out / "genes.gff3", pred_cod_gff)
    _timed_exec(
        ["gffcompare", "-r", str(args.refseq_gff3.resolve()), "-o", str(gffc_d / "all"), str(gl_out / "genes.gff3")],
        env,
        [gffc_d],
        repo,
        mroots,
        args.container_image,
    )
    _timed_exec(
        ["gffcompare", "-r", str(ref_cod_gff), "-o", str(gffc_d / "coding"), str(pred_cod_gff)],
        env,
        [gffc_d],
        repo,
        mroots,
        args.container_image,
    )
    gffc_all = _parse_gffcompare_stats(gffc_d / "all.stats")
    gffc_cod = _parse_gffcompare_stats(gffc_d / "coding.stats")
    gffc_cod["reference_counts"] = ref_cod_n
    gffc_cod["predicted_counts"] = pred_cod_n

    # Compleasm on longest-isoform proteome
    longest_faa = gl_out / "proteins_longest.faa"
    iso_counts = _write_longest_isoform_proteome(gl_out / "genes.gff3", gl_out / "proteins.faa", longest_faa)
    mb_dl = work / "compleasm_downloads"
    mb_dl.mkdir(parents=True, exist_ok=True)
    lineage = "primates_odb12"
    if not (mb_dl / lineage).exists():
        _timed_exec(["compleasm", "download", lineage, "-L", str(mb_dl)], env, [mb_dl], repo, mroots, args.container_image)
    comp_d = work / "compleasm_longest"
    shutil.rmtree(comp_d, ignore_errors=True)
    _timed_exec(
        ["compleasm", "protein", "-p", str(longest_faa), "-o", str(comp_d), "-l", lineage, "-L", str(mb_dl), "-t", str(args.threads)],
        env,
        [comp_d],
        repo,
        mroots,
        args.container_image,
    )
    comp_longest = parse_compleasm_summary(comp_d / "summary.txt")

    payload = {
        "benchmark": "GeneLoop_Human_GRCh38_chr1_19_22_SameNode_Gate",
        "focaloop_version": prov["focaloop_version"],
        "provenance": prov,
        "manifest": man,
        "geneloop": {
            **t_gl,
            "isoform_counts": iso_counts,
            "compleasm_longest_isoform_primates_odb12": comp_longest,
            "gffcompare_vs_GRCh38_RefSeq": {
                "all_features": gffc_all,
                "protein_coding_loci": gffc_cod,
            },
        },
    }
    write_benchmark_json(args.out_json.resolve(), payload, repo)
    print(f"[done] Wrote {args.out_json.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
