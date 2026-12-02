#!/usr/bin/env python3
"""Clean-SHA containerized GIAB chr20 NIST v4.2.1 and CMRG v1.00 VariationLoop benchmark.

Executes VariationLoop (wgs_stream on paired-end FASTQ and focused_cram on indexed CRAM) alongside
conventional bwa-mem2 + samtools sort + bcftools mpileup/call under MemoryMax=32G, then scores
overall, SNP, and indel precision, recall, and F1 with rtg vcfeval (--decompose) against both
NIST v4.2.1 high-confidence regions and CMRG v1.00 challenging medically relevant genes on chr20.
"""
from __future__ import annotations

import argparse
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
    mem_limit: str = "32g",
    extra_bin_dir: str = "",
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
        path_val = "/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        if extra_bin_dir:
            path_val = f"{path_val}:{extra_bin_dir}"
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
            f"PATH={path_val}",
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
        "wall_seconds": round(float(mw.group(1)) if mw else wall_ext, 3),
        "cpu_seconds": round((float(mu.group(1)) if mu else 0.0) + (float(ms.group(1)) if ms else 0.0), 3),
        "peak_rss_gib": rss_gib,
        "cgroup_memory_peak_gib": cg_gib,
        "peak_scratch_bytes": mon.peak_total_bytes,
        "intermediate_bam_bytes": mon.peak_bam_bytes,
    }


def _parse_vcfeval_summary(summary_txt: Path) -> dict[str, float]:
    for ln in summary_txt.read_text(encoding="utf-8").splitlines():
        toks = ln.strip().split()
        if len(toks) >= 8 and toks[0] == "None":
            return {
                "tp": float(toks[1]),
                "fp": float(toks[3]),
                "fn": float(toks[4]),
                "precision": round(float(toks[5]), 4),
                "recall": round(float(toks[6]), 4),
                "f1": round(float(toks[7]), 4),
            }
    raise RuntimeError(f"Unable to parse rtg vcfeval summary at {summary_txt}")


def _evaluate_vcfeval_stratified(
    cand_vcf: Path,
    ref_fa: Path,
    sdf_dir: Path,
    truth_vcf: Path,
    truth_bed: Path,
    eval_dir: Path,
    env: dict[str, str],
    repo: Path,
    mount_roots: list[Path],
    container_image: str,
    threads: int,
    extra_bin_dir: str = "",
) -> dict[str, Any]:
    shutil.rmtree(eval_dir, ignore_errors=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    norm_vcf = eval_dir / "cand.norm.vcf.gz"
    sh = eval_dir / "run_eval.sh"
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"bcftools norm -f '{ref_fa}' -m -any '{cand_vcf}' -Oz -o '{norm_vcf}'",
        f"bcftools index -t '{norm_vcf}'",
        f"rtg vcfeval -b '{truth_vcf}' -c '{norm_vcf}' -e '{truth_bed}' -t '{sdf_dir}' --decompose -T {threads} -o '{eval_dir}/overall'",
        f"bcftools view -v snps '{norm_vcf}' -Oz -o '{eval_dir}/cand.snp.vcf.gz' && bcftools index -t '{eval_dir}/cand.snp.vcf.gz'",
        f"bcftools view -v snps '{truth_vcf}' -Oz -o '{eval_dir}/truth.snp.vcf.gz' && bcftools index -t '{eval_dir}/truth.snp.vcf.gz'",
        f"rtg vcfeval -b '{eval_dir}/truth.snp.vcf.gz' -c '{eval_dir}/cand.snp.vcf.gz' -e '{truth_bed}' -t '{sdf_dir}' --decompose -T {threads} -o '{eval_dir}/snp'",
        f"bcftools view -v indels '{norm_vcf}' -Oz -o '{eval_dir}/cand.indel.vcf.gz' && bcftools index -t '{eval_dir}/cand.indel.vcf.gz'",
        f"bcftools view -v indels '{truth_vcf}' -Oz -o '{eval_dir}/truth.indel.vcf.gz' && bcftools index -t '{eval_dir}/truth.indel.vcf.gz'",
        f"rtg vcfeval -b '{eval_dir}/truth.indel.vcf.gz' -c '{eval_dir}/cand.indel.vcf.gz' -e '{truth_bed}' -t '{sdf_dir}' --decompose -T {threads} -o '{eval_dir}/indel'",
    ]
    sh.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sh.chmod(0o755)
    _timed_exec(["bash", str(sh)], env, [eval_dir], repo, mount_roots, container_image, extra_bin_dir=extra_bin_dir)
    return {
        "overall": _parse_vcfeval_summary(eval_dir / "overall" / "summary.txt"),
        "snp": _parse_vcfeval_summary(eval_dir / "snp" / "summary.txt"),
        "indel": _parse_vcfeval_summary(eval_dir / "indel" / "summary.txt"),
    }


def main() -> int:
    default_out = REPO_ROOT / "benchmarks" / "results" / "hg002_chr20_cmrg_v051.json"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--focaloop-repo", type=Path, default=REPO_ROOT)
    ap.add_argument("--container-image", default="ghcr.io/nekrut/focaloop:0.5.1")
    ap.add_argument("--extra-bin-dir", default="", help="Optional host bin directory containing rtg-tools mounted onto PATH")
    ap.add_argument("--require-clean-git", action="store_true")
    ap.add_argument("--ref-fasta", type=Path, required=True, help="GRCh38 chr20 FASTA")
    ap.add_argument("--reads-r1", type=Path, required=True, help="Paired-end chr20 R1 FASTQ.gz")
    ap.add_argument("--reads-r2", type=Path, required=True, help="Paired-end chr20 R2 FASTQ.gz")
    ap.add_argument("--cram-path", type=Path, default=None, help="Optional indexed chr20 CRAM for focused_cram arm")
    ap.add_argument("--nist-vcf", type=Path, required=True, help="NIST v4.2.1 chr20 truth VCF.gz")
    ap.add_argument("--nist-bed", type=Path, required=True, help="NIST v4.2.1 chr20 confident regions BED")
    ap.add_argument("--cmrg-vcf", type=Path, required=True, help="CMRG v1.00 chr20 truth VCF.gz")
    ap.add_argument("--cmrg-bed", type=Path, required=True, help="CMRG v1.00 chr20 confident regions BED")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=default_out)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    repo = args.focaloop_repo.resolve()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(os.environ.get("TMPDIR") or (work / "tmp")).resolve()
    tmp_root.mkdir(parents=True, exist_ok=True)

    mpaths = [
        args.ref_fasta.resolve(),
        args.reads_r1.resolve(),
        args.reads_r2.resolve(),
        args.nist_vcf.resolve(),
        args.nist_bed.resolve(),
        args.cmrg_vcf.resolve(),
        args.cmrg_bed.resolve(),
        work,
        tmp_root,
    ]
    if args.cram_path and args.cram_path.exists():
        mpaths.append(args.cram_path.resolve())
    if args.extra_bin_dir:
        mpaths.append(Path(args.extra_bin_dir).resolve())
    mroots = _mount_roots(mpaths)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo)
    env["TMPDIR"] = str(tmp_root)
    if args.extra_bin_dir:
        env["PATH"] = f"{args.extra_bin_dir}:{env.get('PATH', '')}"
    py_bin = "python" if args.container_image else sys.executable
    prov = build_provenance(
        repo=repo,
        container_image=args.container_image,
        require_clean_git=args.require_clean_git,
        mount_roots=mroots,
        env=env,
        extra_bin_dir=args.extra_bin_dir,
        conda_tools=("samtools", "bcftools", "bwa-mem2", "minimap2", "rtg-tools"),
    )

    sdf_dir = work / "chr20.sdf"
    shutil.rmtree(sdf_dir, ignore_errors=True)
    _timed_exec(["rtg", "format", "-o", str(sdf_dir), str(args.ref_fasta.resolve())], env, [work], repo, mroots, args.container_image, extra_bin_dir=args.extra_bin_dir)

    # 1. VariationLoop wgs_stream arm
    vl_wgs_d = work / "vl_wgs_stream"
    shutil.rmtree(vl_wgs_d, ignore_errors=True)
    vl_wgs_d.mkdir(parents=True, exist_ok=True)
    man_wgs = vl_wgs_d / "manifest.tsv"
    man_wgs.write_text("sample_id\tgroup\tsource_uri_or_srr\ngiab_son_chr20\tson\tgiab_son_chr20\n", encoding="utf-8")
    t_vl_wgs = _timed_exec(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "variationloop",
            "--analysis-mode",
            "wgs_stream",
            "--ploidy",
            "diploid",
            "--ref-fasta",
            str(args.ref_fasta.resolve()),
            "--manifest",
            str(man_wgs),
            "--reads",
            str(args.reads_r1.resolve()),
            str(args.reads_r2.resolve()),
            "--read-ids",
            "giab_son_chr20_R1.fastq.gz",
            "giab_son_chr20_R2.fastq.gz",
            "--threads",
            str(args.threads),
            "--no-host-depletion",
            "--adaptive-stop",
            "--state-dir",
            str(vl_wgs_d / "state"),
            "--state-archive",
            str(vl_wgs_d / "state.focaloop.tar.zst"),
            "--out-vcf",
            str(vl_wgs_d / "calls.vcf.gz"),
            "--out-variants",
            str(vl_wgs_d / "variants.tsv"),
            "--out-report",
            str(vl_wgs_d / "report.html"),
        ],
        env,
        [vl_wgs_d],
        repo,
        mroots,
        args.container_image,
    )
    assert t_vl_wgs["intermediate_bam_bytes"] == 0, f"Unexpected BAM bytes in VariationLoop wgs_stream: {t_vl_wgs}"
    vl_wgs_nist = _evaluate_vcfeval_stratified(
        vl_wgs_d / "calls.vcf.gz",
        args.ref_fasta.resolve(),
        sdf_dir,
        args.nist_vcf.resolve(),
        args.nist_bed.resolve(),
        work / "eval_vl_wgs_nist",
        env,
        repo,
        mroots,
        args.container_image,
        args.threads,
        args.extra_bin_dir,
    )
    vl_wgs_cmrg = _evaluate_vcfeval_stratified(
        vl_wgs_d / "calls.vcf.gz",
        args.ref_fasta.resolve(),
        sdf_dir,
        args.cmrg_vcf.resolve(),
        args.cmrg_bed.resolve(),
        work / "eval_vl_wgs_cmrg",
        env,
        repo,
        mroots,
        args.container_image,
        args.threads,
        args.extra_bin_dir,
    )

    # 2. Conventional bwa-mem2 + samtools sort + bcftools mpileup/call baseline
    bwa_d = work / "bwa_mem2_bcftools"
    shutil.rmtree(bwa_d, ignore_errors=True)
    bwa_d.mkdir(parents=True, exist_ok=True)
    bwa_sh = bwa_d / "run_bwa_bcftools.sh"
    bwa_sh.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                f"cp '{args.ref_fasta.resolve()}' '{bwa_d}/ref.fa'",
                f"samtools faidx '{bwa_d}/ref.fa'",
                f"bwa-mem2 index '{bwa_d}/ref.fa'",
                f"bwa-mem2 mem -t {args.threads} '{bwa_d}/ref.fa' '{args.reads_r1.resolve()}' '{args.reads_r2.resolve()}' "
                f"| samtools sort -@ 4 -o '{bwa_d}/aligned.sorted.bam' -",
                f"samtools index -@ 4 '{bwa_d}/aligned.sorted.bam'",
                f"bcftools mpileup -f '{bwa_d}/ref.fa' -Ou '{bwa_d}/aligned.sorted.bam' "
                f"| bcftools call -mv -Oz -o '{bwa_d}/calls.vcf.gz'",
                f"bcftools index -t '{bwa_d}/calls.vcf.gz'",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    bwa_sh.chmod(0o755)
    t_bwa = _timed_exec(["bash", str(bwa_sh)], env, [bwa_d], repo, mroots, args.container_image)
    bwa_bam = sum(p.stat().st_size for p in bwa_d.glob("*.bam*"))
    t_bwa["intermediate_bam_bytes"] = max(int(t_bwa["intermediate_bam_bytes"]), bwa_bam)
    bwa_nist = _evaluate_vcfeval_stratified(
        bwa_d / "calls.vcf.gz",
        args.ref_fasta.resolve(),
        sdf_dir,
        args.nist_vcf.resolve(),
        args.nist_bed.resolve(),
        work / "eval_bwa_nist",
        env,
        repo,
        mroots,
        args.container_image,
        args.threads,
        args.extra_bin_dir,
    )
    bwa_cmrg = _evaluate_vcfeval_stratified(
        bwa_d / "calls.vcf.gz",
        args.ref_fasta.resolve(),
        sdf_dir,
        args.cmrg_vcf.resolve(),
        args.cmrg_bed.resolve(),
        work / "eval_bwa_cmrg",
        env,
        repo,
        mroots,
        args.container_image,
        args.threads,
        args.extra_bin_dir,
    )

    arms: dict[str, Any] = {
        "variationloop_wgs_stream": {
            **t_vl_wgs,
            "nist_v4_2_1": vl_wgs_nist,
            "cmrg_v1_00": vl_wgs_cmrg,
        },
        "bwa_mem2_bcftools": {
            **t_bwa,
            "nist_v4_2_1": bwa_nist,
            "cmrg_v1_00": bwa_cmrg,
        },
    }

    if args.cram_path and args.cram_path.is_file():
        vl_cram_d = work / "vl_focused_cram"
        shutil.rmtree(vl_cram_d, ignore_errors=True)
        vl_cram_d.mkdir(parents=True, exist_ok=True)
        cram_p = args.cram_path.resolve()
        man_cram = vl_cram_d / "cram_manifest.tsv"
        man_cram.write_text(f"sample_id\tcram_url\tcrai_url\tgroup\ngiab_son_chr20\t{cram_p}\t{cram_p}.crai\tson\n", encoding="utf-8")
        t_vl_cram = _timed_exec(
            [
                py_bin,
                "-m",
                "focaloop.cli",
                "variationloop",
                "--analysis-mode",
                "focused_cram",
                "--ploidy",
                "diploid",
                "--ref-fasta",
                str(args.ref_fasta.resolve()),
                "--targets-bed",
                str(args.cmrg_bed.resolve()),
                "--manifest",
                str(man_cram),
                "--allow-local-manifest-paths",
                "--threads",
                str(args.threads),
                "--no-adaptive-stop",
                "--state-dir",
                str(vl_cram_d / "state"),
                "--state-archive",
                str(vl_cram_d / "state.focaloop.tar.zst"),
                "--out-vcf",
                str(vl_cram_d / "calls.vcf.gz"),
                "--out-variants",
                str(vl_cram_d / "variants.tsv"),
                "--out-report",
                str(vl_cram_d / "report.html"),
            ],
            env,
            [vl_cram_d],
            repo,
            mroots,
            args.container_image,
        )
        vl_cram_cmrg = _evaluate_vcfeval_stratified(
            vl_cram_d / "calls.vcf.gz",
            args.ref_fasta.resolve(),
            sdf_dir,
            args.cmrg_vcf.resolve(),
            args.cmrg_bed.resolve(),
            work / "eval_vl_cram_cmrg",
            env,
            repo,
            mroots,
            args.container_image,
            args.threads,
            args.extra_bin_dir,
        )
        arms["variationloop_focused_cram_cmrg"] = {
            **t_vl_cram,
            "cmrg_v1_00": vl_cram_cmrg,
        }

    payload = {
        "benchmark": "VariationLoop_GIAB_chr20_NISTv421_and_CMRGv100_Controlled_Gate",
        "focaloop_version": prov["focaloop_version"],
        "provenance": prov,
        "arms": arms,
    }
    write_benchmark_json(args.out_json.resolve(), payload, repo)
    print(f"[done] Wrote {args.out_json.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
