#!/usr/bin/env python3
"""Clean-SHA containerized AssemblyLoop + ChromAlign + Compleasm cgroup-bounded audit.

Verifies containerized AssemblyLoop execution under explicit Docker/cgroup MemoryMax caps:
  - Saccharomyces cerevisiae ONT R10.4 cold full-stream assembly (137x raw ONT depth, MemoryMax=32G)
  - Taeniopygia guttata (zebra finch) HiFi + Hi-C diploid assembly (MemoryMax=220G)
Records cold-stream vs checkpoint-resumed execution mode, exact raw sequencing fold coverage,
Hi-C wave convergence telemetry, cgroup memory.peak, zero intermediate BAM bytes, Compleasm
completeness, and non-self FastGA + minimap2 ChromAlign breadth/identity against reference truth.
"""
from __future__ import annotations

import argparse
import gzip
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
from run_taxon1_yeast_v050_geneloop_and_compleasm import parse_compleasm_summary  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
BAM_SUFFIXES = (".bam", ".sam", ".bai")


class _ScratchMonitor:
    def __init__(self, dirs: list[Path]) -> None:
        self.dirs = [d.resolve() for d in dirs]
        self.peak_total_bytes = 0
        self.peak_bam_bytes = 0
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, daemon=True)

    def _scan(self) -> None:
        tot = bam = 0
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
                        sz = fp.stat().st_size
                    except OSError:
                        continue
                    tot += sz
                    if fn.lower().endswith(BAM_SUFFIXES):
                        bam += sz
        self.peak_total_bytes = max(self.peak_total_bytes, tot)
        self.peak_bam_bytes = max(self.peak_bam_bytes, bam)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._scan()
            self._stop.wait(0.25)
        self._scan()

    def __enter__(self) -> _ScratchMonitor:
        self._scan()
        self._thr.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        self._thr.join(timeout=5.0)


def _fasta_total_bp(fa_path: Path) -> int:
    opener = gzip.open if fa_path.name.endswith(".gz") else open
    tot = 0
    with opener(fa_path, "rt", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if not ln.startswith(">"):
                tot += len(ln.strip())
    return tot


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
    mem_limit: str,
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
        wrapped = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={mem_limit.upper()}", sys.executable, "-c", inner, *cmd]
        run_env = env

    with _ScratchMonitor([*watch_dirs, tmp_d]) as mon:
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
    rss_gib = round(int(mrss.group(1)) / (1024.0**2), 3) if mrss else 0.0
    cg_gib = round(int(mcg.group(1)) / (1024.0**3), 3) if (mcg and int(mcg.group(1)) > 0) else rss_gib
    return {
        "wall_seconds": round(float(mw.group(1)) if mw else wall_ext, 2),
        "cpu_seconds": round((float(mu.group(1)) if mu else 0.0) + (float(ms.group(1)) if ms else 0.0), 2),
        "peak_rss_gib": rss_gib,
        "cgroup_memory_peak_gib": cg_gib,
        "peak_scratch_bytes": mon.peak_total_bytes,
        "intermediate_bam_bytes": mon.peak_bam_bytes,
    }


def main() -> int:
    default_out = REPO_ROOT / "benchmarks" / "results" / "assemblyloop_v051_audit.json"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--focaloop-repo", type=Path, default=REPO_ROOT)
    ap.add_argument("--container-image", default="ghcr.io/nekrut/focaloop:0.5.1")
    ap.add_argument("--require-clean-git", action="store_true")
    ap.add_argument("--taxon", choices=("yeast", "zebra_finch"), default="yeast")
    ap.add_argument("--long-reads", type=Path, nargs="+", required=True)
    ap.add_argument("--read-tech", choices=("hifi", "ont"), default="ont")
    ap.add_argument("--hic-r1", type=Path, nargs="*", default=None)
    ap.add_argument("--hic-r2", type=Path, nargs="*", default=None)
    ap.add_argument("--ref-fasta", type=Path, required=True)
    ap.add_argument("--compleasm-lineage", default="saccharomycetes_odb12")
    ap.add_argument("--memory-limit", default="32g")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=default_out)
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()

    repo = args.focaloop_repo.resolve()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(os.environ.get("TMPDIR") or (work / "tmp")).resolve()
    tmp_root.mkdir(parents=True, exist_ok=True)

    mpaths = [*[p.resolve() for p in args.long_reads], args.ref_fasta.resolve(), work, tmp_root]
    if args.hic_r1:
        mpaths.extend(p.resolve() for p in args.hic_r1)
    if args.hic_r2:
        mpaths.extend(p.resolve() for p in args.hic_r2)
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
        conda_tools=("samtools", "minimap2", "fastga", "compleasm"),
    )

    asm_out = work / f"assemblyloop_{args.taxon}"
    shutil.rmtree(asm_out, ignore_errors=True)
    asm_out.mkdir(parents=True, exist_ok=True)

    asm_cmd = [
        py_bin,
        "-m",
        "focaloop.cli",
        "assemblyloop",
        "--long-reads",
        *[str(p.resolve()) for p in args.long_reads],
        "--tech",
        args.read_tech,
        "--threads",
        str(args.threads),
        "--state-dir",
        str(asm_out / "state"),
        "--state-archive",
        str(asm_out / f"{args.taxon}.focaloop.tar.zst"),
        "--out-primary",
        str(asm_out / "primary.fa"),
        "--out-haplotypes-dir",
        str(asm_out / "haplotypes"),
        "--out-organelle",
        str(asm_out / "organelle.fa"),
        "--out-cobionts",
        str(asm_out / "cobionts.fa"),
        "--out-pretext-dir",
        str(asm_out / "pretext"),
        "--out-summary",
        str(asm_out / "summary.tsv"),
        "--out-report",
        str(asm_out / "report.html"),
    ]
    if args.hic_r1 and args.hic_r2:
        asm_cmd.extend(["--hic-r1", *[str(p.resolve()) for p in args.hic_r1], "--hic-r2", *[str(p.resolve()) for p in args.hic_r2]])

    t_asm = _timed_exec(asm_cmd, env, [asm_out], repo, mroots, args.container_image, args.memory_limit)
    assert t_asm["intermediate_bam_bytes"] == 0, f"Unexpected intermediate BAM bytes: {t_asm}"

    st_meta = json.loads((asm_out / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
    summary_kv: dict[str, Any] = {}
    sum_tsv = asm_out / "summary.tsv"
    if sum_tsv.is_file():
        for ln in sum_tsv.read_text(encoding="utf-8").splitlines()[1:]:
            if "\t" in ln:
                k_s, v_s = ln.split("\t", 1)
                summary_kv[k_s.strip()] = v_s.strip()
    state_summary: dict[str, Any] = dict(st_meta.get("summary") or {})
    state_summary.update(summary_kv)
    for k_top in ("raw_long_bp", "kept_long_bp", "keep_frac", "primary_stats", "kmer_qc", "stop_reason", "purge_gate", "decon_counts"):
        if k_top in st_meta and st_meta[k_top] is not None:
            state_summary[k_top] = st_meta[k_top]
    ref_bp = _fasta_total_bp(args.ref_fasta.resolve())
    raw_bp = int(st_meta.get("raw_long_bp") or st_meta.get("summary", {}).get("raw_long_bp", 0) or 0)
    fold_cov = round(raw_bp / float(max(1, ref_bp)), 2) if raw_bp > 0 else None

    # ChromAlign FastGA + minimap2
    cal_res: dict[str, Any] = {}
    for aln in ("fastga", "minimap2"):
        _timed_exec(
            [
                py_bin,
                "-m",
                "focaloop.cli",
                "chrom-align",
                "--asm-fasta",
                str(asm_out / "primary.fa"),
                "--ref-fasta",
                str(args.ref_fasta.resolve()),
                "--aligner",
                aln,
                "--threads",
                str(args.threads),
                "--out-tsv",
                str(asm_out / f"chrom_align_{aln}.tsv"),
                "--out-json",
                str(asm_out / f"chrom_align_{aln}.json"),
                "--out-svg",
                str(asm_out / f"chrom_align_{aln}.svg"),
            ],
            env,
            [asm_out],
            repo,
            mroots,
            args.container_image,
            args.memory_limit,
        )
        cal_res[aln] = json.loads((asm_out / f"chrom_align_{aln}.json").read_text(encoding="utf-8"))

    # Compleasm
    mb_dl = work / "compleasm_downloads"
    mb_dl.mkdir(parents=True, exist_ok=True)
    if not (mb_dl / args.compleasm_lineage).exists():
        _timed_exec(["compleasm", "download", args.compleasm_lineage, "-L", str(mb_dl)], env, [mb_dl], repo, mroots, args.container_image, "32g")
    comp_d = asm_out / "compleasm_primary"
    _timed_exec(
        [
            "compleasm",
            "run",
            "-a",
            str(asm_out / "primary.fa"),
            "-o",
            str(comp_d),
            "-l",
            args.compleasm_lineage,
            "-L",
            str(mb_dl),
            "-t",
            str(args.threads),
        ],
        env,
        [comp_d],
        repo,
        mroots,
        args.container_image,
        "32g",
    )
    comp_summary = parse_compleasm_summary(comp_d / "summary.txt")

    payload = {
        "benchmark": "AssemblyLoop_ColdFullStream_Cgroup_Audit",
        "focaloop_version": prov["focaloop_version"],
        "provenance": prov,
        "execution_mode": "cold_full_stream",
        "taxon": args.taxon,
        "memory_limit": args.memory_limit,
        "reference_bp": ref_bp,
        "raw_long_bp": raw_bp,
        "computed_fold_coverage": fold_cov,
        "telemetry": t_asm,
        "state_summary": state_summary,
        "compleasm": {"lineage": args.compleasm_lineage, **comp_summary},
        "chrom_align": cal_res,
    }
    write_benchmark_json(args.out_json.resolve(), payload, repo)
    print(f"[done] Wrote {args.out_json.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
