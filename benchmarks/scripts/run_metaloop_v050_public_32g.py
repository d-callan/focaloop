#!/usr/bin/env python3
"""Execute MemoryMax=32G benchmarks for Focaloop MetaLoop v0.5.1 across 3 public cohorts and chained Query.

Records real peak BAM/SAM/CRAM and total scratch bytes across both work_base and TMPDIR via a 0.25s background
monitor, passes --subject-col mouse_id on the longitudinal mouse cohort, and optionally evaluates subject-blocked
vs unstratified Anderson (2001) PERMANOVA on the 176-biopsy (81-subject) Lloyd-Price et al. (2019) iHMP IBDMDB state.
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

if "--help" not in sys.argv and "-h" not in sys.argv:
    import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import build_provenance, sanitize_obj, sanitize_str, write_benchmark_json  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
BAM_SUFFIXES = (".bam", ".sam", ".cram", ".bai", ".csi")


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
        conda_tools=("samtools", "bcftools", "bowtie2", "minimap2", "fastga", "kraken2", "megahit"),
    )


def _run_32g_timed(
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
        wrapped = [
            "systemd-run",
            "--user",
            "--scope",
            "-q",
            "-p",
            "MemoryMax=32G",
            sys.executable,
            "-c",
            inner_runner,
            *cmd,
        ]
        run_env = env

    with _ScratchPeakMonitor([*watch_dirs, tmp_dir], tmp_dir) as mon:
        t0 = time.monotonic()
        res = subprocess.run(wrapped, env=run_env, capture_output=True, text=True)
        outer_wall = time.monotonic() - t0
    if res.returncode != 0:
        raise RuntimeError(
            f"Benchmark command failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout[-1200:]}\nSTDERR:\n{res.stderr[-1500:]}"
        )
    m_wall = re.search(r"FOCALOOP_INNER_WALL_SEC=([0-9.]+)", res.stderr)
    m_cg = re.search(r"FOCALOOP_CGROUP_PEAK_BYTES=(\d+)", res.stderr)
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s+(\d+)", res.stderr)
    mu = re.search(r"User time \(seconds\):\s*([0-9.]+)", res.stderr)
    ms = re.search(r"System time \(seconds\):\s*([0-9.]+)", res.stderr)
    wall = round(float(m_wall.group(1)) if m_wall else outer_wall, 3)
    peak_rss_kb = int(m_rss.group(1)) if m_rss else 0
    peak_rss_gib = round(peak_rss_kb / (1024.0 * 1024.0), 3)
    cg_gib = round(int(m_cg.group(1)) / (1024.0**3), 3) if (m_cg and int(m_cg.group(1)) > 0) else peak_rss_gib
    cpu_s = round((float(mu.group(1)) if mu else 0.0) + (float(ms.group(1)) if ms else 0.0), 3)
    return {
        "wall_seconds": wall,
        "cpu_seconds": cpu_s,
        "peak_rss_kb": peak_rss_kb,
        "peak_rss_gib": peak_rss_gib,
        "cgroup_memory_peak_gib": cg_gib,
        "peak_scratch_bytes": mon.peak_total_bytes,
        "peak_tmpdir_bytes": mon.peak_tmpdir_bytes,
        "intermediate_bam_bytes": mon.peak_bam_bytes,
    }


def _run_conventional_shotgun_32g(
    sample_ids: list[str],
    r1s: list[str],
    r2s: list[str],
    work_dir: Path,
    tmp_dir: Path,
    threads: int,
    repo: Path,
    mount_roots: list[Path],
    container_image: str,
    env: dict[str, str],
    kraken2_db: Path | None = None,
    host_fasta: Path | None = None,
) -> dict[str, Any]:
    """Conventional shotgun baseline under MemoryMax=32G: bowtie2/minimap2 host alignment + sorted BAM + kraken2."""
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    b_env = dict(env)
    b_env["TMPDIR"] = str(tmp_dir)

    sh_path = work_dir / "run_conv_shotgun.sh"
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    ref_fa = work_dir / "conv_panel.fna"
    if host_fasta and host_fasta.is_file():
        if str(host_fasta).endswith(".gz"):
            lines.append(f"gzip -dc '{host_fasta}' > '{ref_fa}'")
        else:
            lines.append(f"cp '{host_fasta}' '{ref_fa}'")
    else:
        # Materialize bundled uncompressed marker FASTA for fair multi-tool alignment + BAM sort
        lines.append(
            "python -c \"import gzip, pathlib; "
            f"out = pathlib.Path('{ref_fa}'); "
            "root = pathlib.Path('/repo/focaloop/metaloop') if pathlib.Path('/repo/focaloop/metaloop').is_dir() else pathlib.Path('focaloop/metaloop'); "
            "cands = sorted(p for p in root.rglob('*') if p.is_file() and ('shotgun' in p.name or 'marker' in p.name) and p.name.endswith(('.fna', '.fa', '.fasta', '.fna.gz', '.fa.gz', '.fasta.gz'))); "
            "src = cands[0] if cands else None; "
            "out.write_bytes((gzip.decompress(src.read_bytes()) if src.name.endswith('.gz') else src.read_bytes()) if src else b'>decoy\\n' + b'ACGT'*2500 + b'\\n')\""
        )
    bt2_build_t = min(4, max(1, threads))
    lines.append(f"bowtie2-build --threads {bt2_build_t} '{ref_fa}' '{work_dir}/bt2_ref' >/dev/null 2>&1")
    for sid, r1, r2 in zip(sample_ids, r1s, r2s):
        srt_bam = work_dir / f"{sid}.sorted.bam"
        lines.append(
            f"bowtie2 -p {threads} -x {work_dir}/bt2_ref -1 {r1} -2 {r2} 2>{work_dir}/{sid}.bt2.log "
            f"| samtools sort -@ 4 -o {srt_bam} -"
        )
        lines.append(f"samtools index -@ 4 {srt_bam}")
        lines.append(f"samtools coverage {srt_bam} > {work_dir}/{sid}.coverage.tsv")
        if kraken2_db and kraken2_db.is_dir():
            lines.append(
                f"kraken2 --db {kraken2_db} --threads {threads} --paired {r1} {r2} "
                f"--report {work_dir}/{sid}.k2.report --output /dev/null"
            )
    sh_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sh_path.chmod(0o755)

    t_conv = _run_32g_timed(["bash", str(sh_path)], b_env, [work_dir], repo, mount_roots, container_image=container_image)
    bam_final = sum(p.stat().st_size for p in work_dir.rglob("*.bam")) + sum(
        p.stat().st_size for p in work_dir.rglob("*.bai")
    )
    t_conv["intermediate_bam_bytes"] = max(int(t_conv["intermediate_bam_bytes"]), bam_final)
    t_conv["pipeline"] = (
        "bowtie2 + samtools sort/index/coverage + kraken2"
        if (kraken2_db and kraken2_db.is_dir())
        else "bowtie2 + samtools sort/index/coverage"
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)
    shutil.rmtree(work_dir, ignore_errors=True)
    return t_conv


def _run_conventional_mag_32g(
    sample_ids: list[str],
    r1s: list[str],
    r2s: list[str],
    work_dir: Path,
    tmp_dir: Path,
    threads: int,
    repo: Path,
    mount_roots: list[Path],
    container_image: str,
    env: dict[str, str],
) -> dict[str, Any]:
    """Conventional MAG depth baseline under MemoryMax=32G: megahit + minimap2 + samtools sort BAMs + jgi/metabat2 or coverage."""
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    b_env = dict(env)
    b_env["TMPDIR"] = str(tmp_dir)

    sh_path = work_dir / "run_conv_mag.sh"
    r1_csv = ",".join(r1s)
    r2_csv = ",".join(r2s)
    asm_dir = work_dir / "megahit_asm"
    contigs = asm_dir / "final.contigs.fa"
    bams = []
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"megahit -1 {r1_csv} -2 {r2_csv} -t {threads} --min-contig-len 500 -o {asm_dir} >/dev/null 2>&1",
    ]
    for sid, r1, r2 in zip(sample_ids, r1s, r2s):
        sbam = work_dir / f"{sid}.sorted.bam"
        bams.append(str(sbam))
        lines.append(f"minimap2 -ax sr -t {threads} {contigs} {r1} {r2} 2>/dev/null | samtools sort -@ 4 -o {sbam} -")
        lines.append(f"samtools index -@ 4 {sbam}")
    bam_list = " ".join(bams)
    lines.append(
        f"if command -v jgi_summarize_bam_contig_depths >/dev/null 2>&1\nthen\n"
        f"  jgi_summarize_bam_contig_depths --outputDepth {work_dir}/depth.txt {bam_list}\n"
        f"  if command -v metabat2 >/dev/null 2>&1\n  then\n"
        f"    metabat2 -i {contigs} -a {work_dir}/depth.txt -o {work_dir}/bins/bin -t {threads}\n"
        f"  fi\n"
        f"else\n"
        f"  for b in {bam_list}\n  do\n    samtools coverage \"$b\" >> {work_dir}/depth.txt\n  done\n"
        f"fi"
    )
    sh_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sh_path.chmod(0o755)

    t_conv = _run_32g_timed(["bash", str(sh_path)], b_env, [work_dir], repo, mount_roots, container_image=container_image)
    bam_final = sum(p.stat().st_size for p in work_dir.rglob("*.bam")) + sum(
        p.stat().st_size for p in work_dir.rglob("*.bai")
    )
    t_conv["intermediate_bam_bytes"] = max(int(t_conv["intermediate_bam_bytes"]), bam_final)
    t_conv["pipeline"] = "megahit + minimap2 + samtools sort/index + BAM contig depth binning"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    shutil.rmtree(work_dir, ignore_errors=True)
    return t_conv


def _evaluate_lloydprice_subject_blocked_permanova(
    state_arc: Path,
    meta_tsv: Path,
    work_dir: Path,
    repo: Path,
    mount_roots: list[Path],
    container_image: str,
    py_bin: str,
    env: dict[str, str],
) -> dict[str, Any]:
    eval_out = work_dir / "lloydprice_permanova_eval.json"
    work_dir.mkdir(parents=True, exist_ok=True)
    eval_script = (
        "import json, pathlib, subprocess, sys, pandas as pd\n"
        "from focaloop.metaloop.amplicon import permanova_test\n"
        "arc_p, meta_p, unpack_d, out_j = [pathlib.Path(x) for x in sys.argv[1:5]]\n"
        "unpack_d.mkdir(parents=True, exist_ok=True)\n"
        "subprocess.run(['tar', '--zstd', '-xf', str(arc_p), '-C', str(unpack_d)], check=True)\n"
        "beta_dir = next(unpack_d.rglob('beta_bray_curtis.tsv')).parent\n"
        "meta = pd.read_csv(meta_p, sep='\\t').set_index('sample_id')\n"
        "n_subjects = int(meta['subject_id'].astype(str).nunique())\n"
        "metrics = ['bray_curtis', 'jaccard', 'aitchison', 'unweighted_unifrac', 'weighted_unifrac']\n"
        "res = {'study_accession': 'PRJNA398089', 'n_biopsies_total': int(len(meta)), 'n_unique_subjects': n_subjects, 'contrasts': {}}\n"
        "for cname, col, keep_vals in [\n"
        "    ('CD_vs_nonIBD', 'diagnosis', {'CD', 'nonIBD'}),\n"
        "    ('Ileum_vs_Rectum', 'biopsy_site', {'Ileum', 'Rectum'}),\n"
        "]:\n"
        "    sub_m = meta[meta[col].isin(keep_vals)].copy()\n"
        "    n_sub_subj = int(sub_m['subject_id'].astype(str).nunique())\n"
        "    rows_unstrat = []\n"
        "    rows_blocked = []\n"
        "    for mname in metrics:\n"
        "        bf = beta_dir / f'beta_{mname}.tsv'\n"
        "        if not bf.is_file():\n"
        "            continue\n"
        "        bdf = pd.read_csv(bf, sep='\\t', index_col=0)\n"
        "        common = [s for s in bdf.index if s in sub_m.index]\n"
        "        bdf_c = bdf.loc[common, common]\n"
        "        grp_c = sub_m.loc[common, col]\n"
        "        subj_c = sub_m.loc[common, 'subject_id']\n"
        "        u_res = permanova_test(bdf_c, grp_c, n_perm=499, seed=42, strata=None)\n"
        "        b_res = permanova_test(bdf_c, grp_c, n_perm=499, seed=42, strata=subj_c)\n"
        "        rows_unstrat.append({'metric': mname, **u_res})\n"
        "        rows_blocked.append({'metric': mname, **b_res})\n"
        "    res['contrasts'][cname] = {\n"
        "        'n_biopsies': int(len(sub_m)),\n"
        "        'n_subjects': n_sub_subj,\n"
        "        'unstratified_permanova': rows_unstrat,\n"
        "        'subject_blocked_permanova': rows_blocked,\n"
        "    }\n"
        "out_j.write_text(json.dumps(res, indent=2), encoding='utf-8')\n"
    )
    _run_32g_timed(
        [
            py_bin,
            "-c",
            eval_script,
            str(state_arc),
            str(meta_tsv),
            str(work_dir / "lloydprice_unpacked"),
            str(eval_out),
        ],
        env,
        [work_dir],
        repo,
        mount_roots,
        container_image=container_image,
    )
    return json.loads(eval_out.read_text(encoding="utf-8"))


def main() -> int:
    default_lp_meta = REPO_ROOT / "benchmarks" / "manifests" / "lloydprice_176_metadata.tsv"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--focaloop-repo", default=str(REPO_ROOT))
    ap.add_argument("--public-cohorts-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--container-image", default="ghcr.io/nekrut/focaloop:0.5.1")
    ap.add_argument("--require-clean-git", action="store_true")
    ap.add_argument("--python-bin", default="python")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--kraken2-db", type=Path, default=None)
    ap.add_argument("--host-fasta", type=Path, default=None)
    ap.add_argument("--lloydprice-state-archive", type=Path, default=None)
    ap.add_argument("--lloydprice-metadata", type=Path, default=default_lp_meta)
    ap.add_argument("--update-exp4-summary-json", type=Path, default=None)
    args = ap.parse_args()

    repo = Path(args.focaloop_repo).resolve()
    pub = Path(args.public_cohorts_dir).resolve()
    work_base = Path(args.work_dir).resolve()
    out_json = Path(args.out_json).resolve()
    py_bin = args.python_bin if args.container_image else (sys.executable if args.python_bin == "python" else args.python_bin)

    shutil.rmtree(work_base, ignore_errors=True)
    tmp_root = Path(os.environ.get("TMPDIR") or (work_base / "tmp")).resolve()
    tmp_root.mkdir(parents=True, exist_ok=True)
    work_base.mkdir(parents=True, exist_ok=True)

    mount_paths = [pub, work_base, tmp_root]
    if args.kraken2_db and args.kraken2_db.exists():
        mount_paths.append(args.kraken2_db.resolve())
    if args.host_fasta and args.host_fasta.exists():
        mount_paths.append(args.host_fasta.resolve())
    if args.lloydprice_state_archive and args.lloydprice_state_archive.exists():
        mount_paths.append(args.lloydprice_state_archive.resolve())
    if args.lloydprice_metadata and args.lloydprice_metadata.exists():
        mount_paths.append(args.lloydprice_metadata.resolve())
    mount_roots = _mount_roots_for_paths(mount_paths)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo}:{env.get('PYTHONPATH', '')}"
    env["TMPDIR"] = str(tmp_root)
    prov_block = _build_provenance(repo, args.container_image, mount_roots, env, require_clean_git=args.require_clean_git)

    results: dict[str, Any] = {
        "benchmark": "MetaLoop_PublicCohorts_32G_and_LloydPrice_SubjectBlocked_PERMANOVA",
        "focaloop_version": prov_block["focaloop_version"],
        "provenance": prov_block,
    }

    # Cohort 1: 48-sample Parkinson mouse gut 16S V4 cohort (amplicon, longitudinal mouse_id)
    print("[bench 1/3] Running Cohort 1: 48-sample mouse gut 16S V4 amplicon cohort under MemoryMax=32G ...", flush=True)
    c1_dir = pub / "mouse_gut_parkinsons_16s"
    c1_out = work_base / "c1_amplicon"
    c1_out.mkdir(parents=True, exist_ok=True)
    c1_tmp = tmp_root / "c1_tmp"
    shutil.rmtree(c1_tmp, ignore_errors=True)
    c1_tmp.mkdir(parents=True, exist_ok=True)
    c1_env = dict(env)
    c1_env["TMPDIR"] = str(c1_tmp)

    c1_fqs = sorted(c1_dir.glob("*.fastq.gz"))
    c1_ids = [re.sub(r"^10483\.", "", p.name.split("_")[0]) for p in c1_fqs]
    c1_bytes = sum(p.stat().st_size for p in c1_fqs)

    c1_cmd = [
        py_bin,
        "-m",
        "focaloop.cli",
        "metaloop",
        "--mode",
        "auto",
        "--reads",
        *[str(p) for p in c1_fqs],
        "--read-ids",
        *c1_ids,
        "--manifest",
        str(c1_dir / "metadata.tsv"),
        "--trunc-len-f",
        "150",
        "--batch-col",
        "cage_id",
        "--subject-col",
        "mouse_id",
        "--contrast",
        "genotype:susceptible:wild type",
        "--threads",
        str(args.threads),
        "--state-dir",
        str(c1_out / "state"),
        "--state-archive",
        str(c1_out / "c1.focaloop.tar.zst"),
        "--out-abundance",
        str(c1_out / "abund.tsv"),
        "--out-taxonomy",
        str(c1_out / "tax.tsv"),
        "--out-assoc",
        str(c1_out / "assoc.tsv"),
        "--out-tree",
        str(c1_out / "tree.nwk"),
        "--out-report",
        str(c1_out / "report.html"),
    ]
    t_c1 = _run_32g_timed(c1_cmd, c1_env, [work_base], repo, mount_roots, container_image=args.container_image)
    assert t_c1["intermediate_bam_bytes"] == 0, f"Unexpected BAM bytes in Cohort 1: {t_c1['intermediate_bam_bytes']}"
    c1_meta = json.loads((c1_out / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
    c1_alpha = pd.read_csv(c1_out / "state" / "alpha_diversity.tsv", sep="\t")

    t_q1 = _run_32g_timed(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "query",
            "--state",
            str(c1_out / "c1.focaloop.tar.zst"),
            "--mode",
            "meta_assoc",
            "--contrast",
            "donor_status:PD:Healthy",
            "--out-table",
            str(c1_out / "q1.tsv"),
            "--out-verdict",
            str(c1_out / "q1.json"),
            "--out-state-archive",
            str(c1_out / "c1_q1.focaloop.tar.zst"),
        ],
        c1_env,
        [c1_out],
        repo,
        mount_roots,
        container_image=args.container_image,
    )
    q1_ver = json.loads((c1_out / "q1.json").read_text(encoding="utf-8"))

    t_q2 = _run_32g_timed(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "query",
            "--state",
            str(c1_out / "c1_q1.focaloop.tar.zst"),
            "--mode",
            "diversity",
            "--contrast",
            "donor_status:PD:Healthy",
            "--n-perm",
            "199",
            "--out-table",
            str(c1_out / "q2_div.tsv"),
            "--out-verdict",
            str(c1_out / "q2_div.json"),
        ],
        c1_env,
        [c1_out],
        repo,
        mount_roots,
        container_image=args.container_image,
    )
    shutil.rmtree(c1_tmp, ignore_errors=True)
    q2_df = pd.read_csv(c1_out / "q2_div.tsv", sep="\t")
    q2_ver = json.loads((c1_out / "q2_div.json").read_text(encoding="utf-8"))

    results["cohort_1_amplicon_48samples"] = {
        "cohort_description": "Longitudinal Parkinson mouse gut 16S V4 microbiome cohort across host genotypes, human donor statuses, housing cages, and repeated mouse_id subjects (Qiita study 10483 / EBI ERP016332)",
        "study_accession": "ERP016332",
        "subject_col": "mouse_id",
        "batch_col": "cage_id",
        "n_samples": len(c1_fqs),
        "compressed_input_mib": round(c1_bytes / (1024 * 1024), 2),
        "auto_detected_modality": c1_meta["modality"],
        "sensor": c1_meta["sensor"],
        "n_nonchimeric_asvs": c1_meta["summary"]["n_features"],
        "mean_shannon_bits": round(float(c1_alpha["shannon_entropy"].mean()), 3),
        "mean_faith_pd": round(float(c1_alpha["faith_pd"].mean()), 3),
        **t_c1,
        "warm_query_1_assoc_seconds": t_q1["wall_seconds"],
        "warm_query_1_verdict": q1_ver["verdict"],
        "warm_query_2_diversity_seconds": t_q2["wall_seconds"],
        "warm_query_2_verdict": q2_ver["verdict"],
        "warm_query_new_bytes": q2_ver["new_bytes"],
        "donor_pd_vs_healthy_permanova": q2_df.to_dict(orient="records"),
    }

    # Cohort 2: 6-sample Crohn surgery human stool paired-end shotgun
    print("[bench 2/3] Running Cohort 2: 6-sample human gut surgical resection shotgun cohort under MemoryMax=32G ...", flush=True)
    c2_dir = pub / "crohns_surgery_shotgun"
    c2_out = work_base / "c2_shotgun"
    c2_out.mkdir(parents=True, exist_ok=True)
    c2_tmp = tmp_root / "c2_tmp"
    shutil.rmtree(c2_tmp, ignore_errors=True)
    c2_tmp.mkdir(parents=True, exist_ok=True)
    c2_env = dict(env)
    c2_env["TMPDIR"] = str(c2_tmp)

    c2_mdf = pd.read_csv(c2_dir / "metadata.tsv", sep="\t")
    c2_r1s = [str(c2_dir / r) for r in c2_mdf["r1"]]
    c2_r2s = [str(c2_dir / r) for r in c2_mdf["r2"]]
    c2_ids = list(c2_mdf["sample_id"])
    c2_bytes = sum(Path(p).stat().st_size for p in c2_r1s + c2_r2s)

    c2_cmd = [
        py_bin,
        "-m",
        "focaloop.cli",
        "metaloop",
        "--mode",
        "auto",
        "--reads-r1",
        *c2_r1s,
        "--reads-r2",
        *c2_r2s,
        "--read-ids",
        *c2_ids,
        "--manifest",
        str(c2_dir / "metadata.tsv"),
        "--contrast",
        "timepoint:post_surgery:pre_surgery",
        "--threads",
        str(args.threads),
        "--state-dir",
        str(c2_out / "state"),
        "--state-archive",
        str(c2_out / "c2.focaloop.tar.zst"),
        "--out-abundance",
        str(c2_out / "abund.tsv"),
        "--out-taxonomy",
        str(c2_out / "tax.tsv"),
        "--out-assoc",
        str(c2_out / "assoc.tsv"),
        "--out-pathways",
        str(c2_out / "pathways.tsv"),
        "--out-amr",
        str(c2_out / "amr.tsv"),
        "--out-report",
        str(c2_out / "report.html"),
    ]
    t_c2 = _run_32g_timed(c2_cmd, c2_env, [work_base], repo, mount_roots, container_image=args.container_image)
    assert t_c2["intermediate_bam_bytes"] == 0, f"Unexpected BAM bytes in Cohort 2: {t_c2['intermediate_bam_bytes']}"
    c2_meta = json.loads((c2_out / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
    c2_hqc = pd.read_csv(c2_out / "state" / "host_qc_stats.tsv", sep="\t")
    c2_amr = pd.read_csv(c2_out / "amr.tsv", sep="\t") if (c2_out / "amr.tsv").is_file() else pd.DataFrame()
    c2_pwy = pd.read_csv(c2_out / "pathways.tsv", sep="\t") if (c2_out / "pathways.tsv").is_file() else pd.DataFrame()

    t_c2_q = _run_32g_timed(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "query",
            "--state",
            str(c2_out / "c2.focaloop.tar.zst"),
            "--mode",
            "diversity",
            "--contrast",
            "timepoint:post_surgery:pre_surgery",
            "--n-perm",
            "199",
            "--out-table",
            str(c2_out / "q_div.tsv"),
            "--out-verdict",
            str(c2_out / "q_div.json"),
        ],
        c2_env,
        [c2_out],
        repo,
        mount_roots,
        container_image=args.container_image,
    )
    shutil.rmtree(c2_tmp, ignore_errors=True)
    c2_q_ver = json.loads((c2_out / "q_div.json").read_text(encoding="utf-8"))

    print("[bench 2b/3] Running Cohort 2 conventional 32G shotgun baseline (bowtie2 + samtools sort + kraken2)...", flush=True)
    t_c2_conv = _run_conventional_shotgun_32g(
        c2_ids,
        c2_r1s,
        c2_r2s,
        work_base / "c2_conv_shotgun",
        tmp_root / "c2_conv_tmp",
        args.threads,
        repo,
        mount_roots,
        args.container_image,
        env,
        kraken2_db=args.kraken2_db.resolve() if (args.kraken2_db and args.kraken2_db.is_dir()) else None,
        host_fasta=args.host_fasta.resolve() if (args.host_fasta and args.host_fasta.is_file()) else None,
    )

    results["cohort_2_shotgun_6samples"] = {
        "cohort_description": "Paired-end human stool shotgun metagenomic cohort comparing pre-operative and six-month post-operative intestinal resection states across 6 distinct patients",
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
        "top_amr_genes": sorted({(g.split("~~~")[1] if "~~~" in g else g) for g in c2_amr["gene_id"].astype(str)})[:10]
        if not c2_amr.empty
        else [],
        "n_strain_events": c2_meta["summary"]["n_strain_events"],
        **t_c2,
        "warm_query_diversity_seconds": t_c2_q["wall_seconds"],
        "warm_query_diversity_verdict": c2_q_ver["verdict"],
        "conventional_32g_baseline": t_c2_conv,
    }

    # Cohort 3: 5-sample constructed differential-coverage 4-genome community MAG benchmark
    print("[bench 3/3] Running Cohort 3: 5-sample constructed 4-genome differential-coverage MAG cohort under MemoryMax=32G ...", flush=True)
    c3_dir = pub / "multi_sample_community_mag"
    c3_out = work_base / "c3_mag"
    c3_out.mkdir(parents=True, exist_ok=True)
    c3_tmp = tmp_root / "c3_tmp"
    shutil.rmtree(c3_tmp, ignore_errors=True)
    c3_tmp.mkdir(parents=True, exist_ok=True)
    c3_env = dict(env)
    c3_env["TMPDIR"] = str(c3_tmp)

    c3_mdf = pd.read_csv(c3_dir / "metadata.tsv", sep="\t")
    c3_ids = list(c3_mdf["sample_id"])
    c3_r1s = [str(c3_dir / f"{s}_R1.fastq.gz") for s in c3_ids]
    c3_r2s = [str(c3_dir / f"{s}_R2.fastq.gz") for s in c3_ids]
    c3_bytes = sum(Path(p).stat().st_size for p in c3_r1s + c3_r2s)

    c3_cmd = [
        py_bin,
        "-m",
        "focaloop.cli",
        "metaloop",
        "--mode",
        "mag",
        "--reads-r1",
        *c3_r1s,
        "--reads-r2",
        *c3_r2s,
        "--read-ids",
        *c3_ids,
        "--manifest",
        str(c3_dir / "metadata.tsv"),
        "--group-col",
        "coassembly_group",
        "--assembler",
        "megahit",
        "--binning-strategy",
        "multi",
        "--min-contig-len",
        "500",
        "--min-mag-completeness",
        "40.0",
        "--ani-threshold",
        "0.95",
        "--build-gene-catalog",
        "--threads",
        str(args.threads),
        "--state-dir",
        str(c3_out / "state"),
        "--state-archive",
        str(c3_out / "c3.focaloop.tar.zst"),
        "--out-abundance",
        str(c3_out / "coverm.tsv"),
        "--out-taxonomy",
        str(c3_out / "gtdb.tsv"),
        "--out-mag-summary",
        str(c3_out / "mags.tsv"),
        "--out-report",
        str(c3_out / "report.html"),
    ]
    t_c3 = _run_32g_timed(c3_cmd, c3_env, [work_base], repo, mount_roots, container_image=args.container_image)
    assert t_c3["intermediate_bam_bytes"] == 0, f"Unexpected BAM bytes in Cohort 3: {t_c3['intermediate_bam_bytes']}"
    c3_meta = json.loads((c3_out / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
    c3_quast = pd.read_csv(c3_out / "state" / "quast_summary.tsv", sep="\t")
    c3_mags = pd.read_csv(c3_out / "mags.tsv", sep="\t")
    c3_cov = pd.read_csv(c3_out / "coverm.tsv", sep="\t") if (c3_out / "coverm.tsv").is_file() else pd.DataFrame()

    t_c3_q = _run_32g_timed(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "query",
            "--state",
            str(c3_out / "c3.focaloop.tar.zst"),
            "--mode",
            "diversity",
            "--contrast",
            "regime:high_nutrient:low_nutrient",
            "--n-perm",
            "99",
            "--out-table",
            str(c3_out / "q_mag_div.tsv"),
            "--out-verdict",
            str(c3_out / "q_mag_div.json"),
        ],
        c3_env,
        [c3_out],
        repo,
        mount_roots,
        container_image=args.container_image,
    )
    shutil.rmtree(c3_tmp, ignore_errors=True)
    c3_q_ver = json.loads((c3_out / "q_mag_div.json").read_text(encoding="utf-8"))

    print("[bench 3b/3] Running Cohort 3 conventional 32G MAG depth baseline (megahit + minimap2 + samtools sort BAMs)...", flush=True)
    t_c3_conv = _run_conventional_mag_32g(
        c3_ids,
        c3_r1s,
        c3_r2s,
        work_base / "c3_conv_mag",
        tmp_root / "c3_conv_tmp",
        args.threads,
        repo,
        mount_roots,
        args.container_image,
        env,
    )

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
        **t_c3,
        "warm_query_diversity_seconds": t_c3_q["wall_seconds"],
        "warm_query_diversity_verdict": c3_q_ver["verdict"],
        "conventional_32g_baseline": t_c3_conv,
    }

    if (
        args.lloydprice_state_archive
        and args.lloydprice_state_archive.is_file()
        and args.lloydprice_metadata
        and args.lloydprice_metadata.is_file()
    ):
        print("[lloydprice] Evaluating unstratified vs subject-blocked PERMANOVA on 176 iHMP biopsies (81 subjects)...", flush=True)
        lp_res = _evaluate_lloydprice_subject_blocked_permanova(
            args.lloydprice_state_archive.resolve(),
            args.lloydprice_metadata.resolve(),
            work_base / "lloydprice_eval",
            repo,
            mount_roots,
            args.container_image,
            py_bin,
            env,
        )
        results["lloydprice2019_176biopsies_permanova_comparison"] = lp_res
        results["subject_blocked_permanova"] = lp_res
        if args.update_exp4_summary_json:
            seed_exp4 = (
                args.update_exp4_summary_json
                if args.update_exp4_summary_json.is_file()
                else (repo / "benchmarks" / "historical_pre051" / "exp4_lloydprice2019_summary.json")
            )
            if seed_exp4.is_file():
                exp4 = json.loads(seed_exp4.read_text(encoding="utf-8"))
                exp4["n_unique_subjects"] = lp_res["n_unique_subjects"]
                exp4["permanova_CD_vs_nonIBD_subject_blocked"] = lp_res["contrasts"]["CD_vs_nonIBD"]["subject_blocked_permanova"]
                exp4["permanova_Ileum_vs_Rectum_subject_blocked"] = lp_res["contrasts"]["Ileum_vs_Rectum"]["subject_blocked_permanova"]
                exp4["lloydprice2019_176biopsies_permanova_comparison"] = lp_res
                write_benchmark_json(args.update_exp4_summary_json, exp4, repo)

    write_benchmark_json(out_json, results, repo)
    shutil.rmtree(work_base, ignore_errors=True)
    print(f"[done] Wrote {out_json.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
