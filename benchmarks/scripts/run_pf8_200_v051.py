#!/usr/bin/env python3
"""Clean-SHA containerized 200-isolate Plasmodium falciparum Pf8 VariationLoop benchmark.

Executes VariationLoop across the 200-isolate Pf8 truth panel in both:
  1. wgs_stream mode (streaming paired-end FASTQ reads vs batch bwa-mem2 + samtools + bcftools)
  2. focused_cram mode (single-pass .crai slice calling on benchmarks/manifests/pf8_drm_panel.bed
     vs samtools view + bcftools mpileup/call)
Scores canonical Pf8 drug-resistance sentinel genotypes and panel concordance against Pf8 GATK4 truth.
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

if "--help" not in sys.argv and "-h" not in sys.argv:
    import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import build_provenance, write_benchmark_json  # noqa: E402
from run_variationloop_v050_crai_and_queries import _parse_vcf_alt_calls, _score_pf8_sentinels  # noqa: E402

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
            "--memory=32g",
            "--memory-swap=32g",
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
        wrapped = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=32G", sys.executable, "-c", inner, *cmd]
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


def main() -> int:
    default_bed = REPO_ROOT / "benchmarks" / "manifests" / "pf8_drm_panel.bed"
    default_out = REPO_ROOT / "benchmarks" / "results" / "pf8_200_v051.json"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--focaloop-repo", type=Path, default=REPO_ROOT)
    ap.add_argument("--container-image", default="ghcr.io/nekrut/focaloop:0.5.1")
    ap.add_argument("--require-clean-git", action="store_true")
    ap.add_argument("--pf8-truth-parquet", type=Path, required=True)
    ap.add_argument("--pf3d7-fasta", type=Path, required=True)
    ap.add_argument("--panel-bed", type=Path, default=default_bed)
    ap.add_argument("--fastq-dir", type=Path, default=None, help="Directory of staged paired-end Pf8 FASTQs for wgs_stream vs batch bwa-mem2")
    ap.add_argument("--crai-dir", type=Path, default=None, help="Directory of local .cram.crai indices for focused_cram vs crai bcftools")
    ap.add_argument("--n-isolates", type=int, default=200)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=default_out)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    repo = args.focaloop_repo.resolve()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(os.environ.get("TMPDIR") or (work / "tmp")).resolve()
    tmp_root.mkdir(parents=True, exist_ok=True)

    mpaths = [args.pf8_truth_parquet.resolve(), args.pf3d7_fasta.resolve(), args.panel_bed.resolve(), work, tmp_root]
    if args.fastq_dir and args.fastq_dir.exists():
        mpaths.append(args.fastq_dir.resolve())
    if args.crai_dir and args.crai_dir.exists():
        mpaths.append(args.crai_dir.resolve())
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
        conda_tools=("samtools", "bcftools", "bwa-mem2", "minimap2"),
    )

    df = pd.read_parquet(args.pf8_truth_parquet.resolve())
    df = df[(df["QC_pass"] == True) & (df["clonality"] == "monoclonal")].head(args.n_isolates).copy()  # noqa: E712

    results: dict[str, Any] = {
        "benchmark": "VariationLoop_Pf8_200Isolates_WGS_and_FocusedCRAM",
        "focaloop_version": prov["focaloop_version"],
        "provenance": prov,
        "n_isolates": int(len(df)),
        "arms": {},
    }

    if args.fastq_dir and args.fastq_dir.is_dir():
        fq_root = args.fastq_dir.resolve()
        vl_fq_d = work / "vl_wgs_stream_200"
        shutil.rmtree(vl_fq_d, ignore_errors=True)
        vl_fq_d.mkdir(parents=True, exist_ok=True)
        man_fq = vl_fq_d / "manifest_wgs.tsv"
        mlines = ["sample_id\tgroup\tsource_uri_or_srr"]
        reads_flat: list[str] = []
        rids_flat: list[str] = []
        kept_rows = []
        for _, r in df.iterrows():
            sid = str(r["Sample"])
            r1 = fq_root / f"{sid}_1.fastq.gz"
            r2 = fq_root / f"{sid}_2.fastq.gz"
            if not r1.is_file():
                r1 = fq_root / f"{sid}_R1.fastq.gz"
                r2 = fq_root / f"{sid}_R2.fastq.gz"
            if r1.is_file() and r2.is_file():
                grp = str(r.get("Population", "PF8")).replace("-", "_")
                mlines.append(f"{sid}\t{grp}\t{sid}")
                reads_flat.extend([str(r1), str(r2)])
                rids_flat.extend([f"{sid}_R1.fastq.gz", f"{sid}_R2.fastq.gz"])
                kept_rows.append(r)
        sub_fq_df = pd.DataFrame(kept_rows)
        man_fq.write_text("\n".join(mlines) + "\n", encoding="utf-8")
        t_vl_fq = _timed_exec(
            [
                py_bin,
                "-m",
                "focaloop.cli",
                "variationloop",
                "--analysis-mode",
                "wgs_stream",
                "--ploidy",
                "haploid",
                "--ref-fasta",
                str(args.pf3d7_fasta.resolve()),
                "--targets-bed",
                str(args.panel_bed.resolve()),
                "--manifest",
                str(man_fq),
                "--reads",
                *reads_flat,
                "--read-ids",
                *rids_flat,
                "--threads",
                str(args.threads),
                "--adaptive-stop",
                "--state-dir",
                str(vl_fq_d / "state"),
                "--state-archive",
                str(vl_fq_d / "pf8_wgs.focaloop.tar.zst"),
                "--out-vcf",
                str(vl_fq_d / "cohort.vcf.gz"),
                "--out-variants",
                str(vl_fq_d / "variants.tsv"),
                "--out-report",
                str(vl_fq_d / "report.html"),
            ],
            env,
            [vl_fq_d],
            repo,
            mroots,
            args.container_image,
        )
        vl_fq_acc = _score_pf8_sentinels(_parse_vcf_alt_calls(vl_fq_d / "cohort.vcf.gz"), sub_fq_df)

        bwa_fq_d = work / "bwa_bcftools_wgs_200"
        shutil.rmtree(bwa_fq_d, ignore_errors=True)
        bwa_fq_d.mkdir(parents=True, exist_ok=True)
        bwa_sh = bwa_fq_d / "run_batch_200.sh"
        sh_lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"cp '{args.pf3d7_fasta.resolve()}' '{bwa_fq_d}/ref.fa'",
            f"samtools faidx '{bwa_fq_d}/ref.fa'",
            f"bwa-mem2 index '{bwa_fq_d}/ref.fa'",
        ]
        vcfs_200 = []
        for idx in range(0, len(reads_flat), 2):
            sid = rids_flat[idx].replace("_R1.fastq.gz", "")
            r1, r2 = reads_flat[idx], reads_flat[idx + 1]
            sbam = bwa_fq_d / f"{sid}.sorted.bam"
            svcf = bwa_fq_d / f"{sid}.vcf.gz"
            sh_lines.append(f"bwa-mem2 mem -t {args.threads} '{bwa_fq_d}/ref.fa' '{r1}' '{r2}' | samtools sort -@ 4 -o '{sbam}' -")
            sh_lines.append(f"samtools index '{sbam}'")
            sh_lines.append(
                f"bcftools mpileup -f '{bwa_fq_d}/ref.fa' -R '{args.panel_bed.resolve()}' -Ou '{sbam}' "
                f"| bcftools call -mv --ploidy 1 -Oz -o '{svcf}'"
            )
            sh_lines.append(f"bcftools index -t '{svcf}'")
            vcfs_200.append(str(svcf))
        sh_lines.append(f"bcftools merge -0 -Oz -o '{bwa_fq_d}/merged.vcf.gz' " + " ".join(f"'{v}'" for v in vcfs_200))
        bwa_sh.write_text("\n".join(sh_lines) + "\n", encoding="utf-8")
        bwa_sh.chmod(0o755)
        t_bwa_fq = _timed_exec(["bash", str(bwa_sh)], env, [bwa_fq_d], repo, mroots, args.container_image)
        bwa_fq_acc = _score_pf8_sentinels(_parse_vcf_alt_calls(bwa_fq_d / "merged.vcf.gz"), sub_fq_df)

        results["arms"]["variationloop_wgs_stream"] = {**t_vl_fq, "n_isolates": int(len(sub_fq_df)), "accuracy": vl_fq_acc}
        results["arms"]["batch_bwa_mem2_bcftools"] = {**t_bwa_fq, "n_isolates": int(len(sub_fq_df)), "accuracy": bwa_fq_acc}

    if args.crai_dir and args.crai_dir.is_dir():
        crai_root = args.crai_dir.resolve()
        vl_cr_d = work / "vl_focused_cram_200"
        shutil.rmtree(vl_cr_d, ignore_errors=True)
        vl_cr_d.mkdir(parents=True, exist_ok=True)
        man_cr = vl_cr_d / "manifest_cram.tsv"
        clines = ["sample_id\tcram_url\tcrai_url\tgroup"]
        cr_rows = []
        for _, r in df.iterrows():
            sid = str(r["Sample"])
            curl = str(r.get("cram_url", ""))
            crai_p = crai_root / f"{sid}.cram.crai"
            if curl and crai_p.is_file():
                grp = str(r.get("Population", "PF8")).replace("-", "_")
                clines.append(f"{sid}\t{curl}\t{crai_p}\t{grp}")
                cr_rows.append(r)
        sub_cr_df = pd.DataFrame(cr_rows)
        man_cr.write_text("\n".join(clines) + "\n", encoding="utf-8")
        t_vl_cr = _timed_exec(
            [
                py_bin,
                "-m",
                "focaloop.cli",
                "variationloop",
                "--analysis-mode",
                "focused_cram",
                "--ploidy",
                "haploid",
                "--ref-fasta",
                str(args.pf3d7_fasta.resolve()),
                "--targets-bed",
                str(args.panel_bed.resolve()),
                "--manifest",
                str(man_cr),
                "--allow-local-manifest-paths",
                "--threads",
                str(args.threads),
                "--no-adaptive-stop",
                "--state-dir",
                str(vl_cr_d / "state"),
                "--state-archive",
                str(vl_cr_d / "pf8_cram.focaloop.tar.zst"),
                "--out-vcf",
                str(vl_cr_d / "cohort.vcf.gz"),
                "--out-variants",
                str(vl_cr_d / "variants.tsv"),
                "--out-report",
                str(vl_cr_d / "report.html"),
            ],
            env,
            [vl_cr_d],
            repo,
            mroots,
            args.container_image,
        )
        assert t_vl_cr["intermediate_bam_bytes"] == 0, f"Unexpected BAM bytes in focused_cram: {t_vl_cr}"
        vl_cr_acc = _score_pf8_sentinels(_parse_vcf_alt_calls(vl_cr_d / "cohort.vcf.gz"), sub_cr_df)
        results["arms"]["variationloop_focused_cram"] = {**t_vl_cr, "n_isolates": int(len(sub_cr_df)), "accuracy": vl_cr_acc}

        bcf_cr_d = work / "crai_bcftools_200"
        shutil.rmtree(bcf_cr_d, ignore_errors=True)
        bcf_cr_d.mkdir(parents=True, exist_ok=True)
        jobs_tsv = bcf_cr_d / "jobs.tsv"
        jlines = []
        vcfs_cr = []
        for _, r in sub_cr_df.iterrows():
            sid = str(r["Sample"])
            curl = str(r["cram_url"])
            crai_p = crai_root / f"{sid}.cram.crai"
            jlines.append(f"{sid}\t{curl}\t{crai_p}")
            vcfs_cr.append(str(bcf_cr_d / f"{sid}.vcf.gz"))
        jobs_tsv.write_text("\n".join(jlines) + "\n", encoding="utf-8")
        worker_sh = bcf_cr_d / "one_iso.sh"
        worker_sh.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "set -euo pipefail",
                    "sid=\"$1\"",
                    "curl_u=\"$2\"",
                    "crai_p=\"$3\"",
                    f"ref='{args.pf3d7_fasta.resolve()}'",
                    f"bed='{args.panel_bed.resolve()}'",
                    f"sbam='{bcf_cr_d}'/\"${{sid}}.slice.bam\"",
                    f"svcf='{bcf_cr_d}'/\"${{sid}}.vcf.gz\"",
                    "for att in 1 2 3 4; do",
                    "  rm -f \"$sbam\" \"${sbam}.bai\"",
                    "  if samtools view -b -T \"$ref\" -X \"$curl_u\" \"$crai_p\" -M -L \"$bed\" -o \"$sbam\" && samtools index \"$sbam\"; then",
                    "    break",
                    "  fi",
                    "  [ \"$att\" -lt 4 ] || exit 1",
                    "done",
                    "bcftools mpileup -f \"$ref\" -R \"$bed\" -Ou \"$sbam\" | bcftools call -mv --ploidy 1 -Oz -o \"$svcf\"",
                    "bcftools index -t \"$svcf\"",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        worker_sh.chmod(0o755)
        run_bcf_sh = bcf_cr_d / "run_crai_200.sh"
        par_jobs = min(4, max(1, args.threads // 2))
        run_bcf_sh.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "set -euo pipefail",
                    f"tr '\\t\\n' '\\0\\0' < '{jobs_tsv}' | xargs -0 -n 3 -P {par_jobs} '{worker_sh}'",
                    f"bcftools merge -0 -Oz -o '{bcf_cr_d}/merged.vcf.gz' " + " ".join(f"'{v}'" for v in vcfs_cr),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        run_bcf_sh.chmod(0o755)
        t_bcf_cr = _timed_exec(["bash", str(run_bcf_sh)], env, [bcf_cr_d], repo, mroots, args.container_image)
        slice_bam_b = max(sum(p.stat().st_size for p in bcf_cr_d.glob("*.bam*")), int(t_bcf_cr["intermediate_bam_bytes"]))
        t_bcf_cr["intermediate_bam_bytes"] = slice_bam_b
        bcf_cr_acc = _score_pf8_sentinels(_parse_vcf_alt_calls(bcf_cr_d / "merged.vcf.gz"), sub_cr_df)
        results["arms"]["like_for_like_crai_bcftools_ploidy1"] = {
            **t_bcf_cr,
            "n_isolates": int(len(sub_cr_df)),
            "sliced_bam_bytes": slice_bam_b,
            "accuracy": bcf_cr_acc,
        }

    write_benchmark_json(args.out_json.resolve(), results, repo)
    print(f"[done] Wrote {args.out_json.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
