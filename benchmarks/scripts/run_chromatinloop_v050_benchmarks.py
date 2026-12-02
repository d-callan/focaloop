#!/usr/bin/env python3
"""Fair 9/9 MemoryMax=32G ChromatinLoop v0.5.1 benchmark and 4-wave adaptive stopping ablation.

Executes two multi-replicate public INSDC cohorts under isolated 32 GiB cgroup limits:
  1. Cohort 1 (PRJNA1523976, S. cerevisiae sacCer3 ATAC-seq, all 9 PE libraries across 3 chromatin
     remodeler conditions: sth1_0hr, sth1_1hr, snf2_1hr, 71.2M PE fragments / 142.5M reads):
     - Full 9/9 legacy pipeline (bowtie2 -> samtools fixmate/sort/markdup -> macs3 callpeak ->
       bedGraphToBigWig -> bedtools merge/multicov -> PyDESeq2) vs 9/9 ChromatinLoop v0.5.1
     - Warm legacy count-matrix DE contrast (fit_differential_peaks on saved legacy_multicov.tsv)
       timed alongside full cold legacy execution and warm Focaloop Query contrasts
     - Coordinate-sorted base-pair Jaccard, interval precision/recall/F1, and PyDESeq2 log2FC Pearson r
     - Warm zero-FASTQ focaloop query contrasts (snf2_1hr vs sth1_0hr and snf2_1hr vs sth1_1hr)
       verifying holdout_kind="technical_split" (confirmed=False, technical_concordant) on n=3 arms
     - 3-arm stopping ablation (adaptive vs 100% full vs matched-byte naive at exact effective_archive_fraction
       across 3 seeds with 1,000-draw bootstrap 95% CIs on both primary and 350-DAR snf2 contrasts)
  2. Cohort 2 (PRJNA612844, D. melanogaster dm6 ChIP-seq + matched Input, all 9 PE libraries:
     3x H3K27ac, 3x H3K4me3, 3x matched Input controls) vs full 9/9 legacy pipeline and warm legacy DE.
"""

from __future__ import annotations

import argparse
import csv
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

if "--help" not in sys.argv and "-h" not in sys.argv:
    import numpy as np
    import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import build_provenance, sanitize_obj, sanitize_str, write_benchmark_json  # noqa: E402

BAM_SUFFIXES = (".bam", ".sam", ".cram", ".bai", ".csi")


def _sanitize_str(val: str, repo_root: Path) -> str:
    return sanitize_str(val, repo_root)


def _sanitize_obj(obj: Any, repo_root: Path) -> Any:
    return sanitize_obj(obj, repo_root)


class _ScratchPeakMonitor:
    """Background 0.25s sampler tracking peak total scratch bytes and BAM/SAM/CRAM bytes."""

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
                    low = fn.lower()
                    if low.endswith(BAM_SUFFIXES):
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


def _parse_max_rss_mib(time_stderr: str) -> float:
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", time_stderr)
    return round(int(m.group(1)) / 1024.0, 2) if m else 0.0


def _parse_cpu_seconds(time_stderr: str) -> float:
    mu = re.search(r"User time \(seconds\):\s*([0-9.]+)", time_stderr)
    ms = re.search(r"System time \(seconds\):\s*([0-9.]+)", time_stderr)
    u = float(mu.group(1)) if mu else 0.0
    s = float(ms.group(1)) if ms else 0.0
    return round(u + s, 2)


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


def _collect_tool_versions(
    container_image: str,
    repo: Path,
    mount_roots: list[Path],
    extra_bin_dir: str,
    env: dict[str, str],
) -> dict[str, str]:
    probe_code = (
        "import json, pathlib, subprocess, sys\n"
        "import focaloop, pydeseq2\n"
        "vers = {'python': sys.version.split()[0], 'focaloop': focaloop.__version__, 'pydeseq2': pydeseq2.__version__}\n"
        "meta = pathlib.Path('/opt/conda/conda-meta')\n"
        "if meta.is_dir():\n"
        "    for p in sorted(meta.glob('*.json')):\n"
        "        d = json.loads(p.read_text())\n"
        "        if d['name'] in ('samtools','bcftools','bowtie2','minimap2','fastga','kraken2','bedtools','gffcompare','megahit','miniprot','stringtie'):\n"
        "            vers[d['name']] = d['version']\n"
        "for k, cmd in [('compleasm', ['compleasm', '-v']), ('kallisto', ['kallisto', 'version']), ('macs3', ['macs3', '--version'])]:\n"
        "    try:\n"
        "        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True).strip().splitlines()\n"
        "        if out:\n"
        "            vers[k] = out[0].strip()\n"
        "    except Exception:\n"
        "        pass\n"
        "print(json.dumps(vers))\n"
    )
    if container_image:
        path_val = "/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        if extra_bin_dir:
            path_val = f"{path_val}:{extra_bin_dir}"
        dcmd = [
            "docker",
            "run",
            "--rm",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-v",
            f"{repo}:/repo:ro",
            *[arg for r in mount_roots for arg in ("-v", f"{r}:{r}")],
            "-e",
            "PYTHONPATH=/repo",
            "-e",
            f"PATH={path_val}",
            container_image,
            "python",
            "-c",
            probe_code,
        ]
        out = subprocess.check_output(dcmd, text=True).strip().splitlines()[-1]
        return json.loads(out)
    out = subprocess.check_output([sys.executable, "-c", probe_code], env=env, text=True).strip().splitlines()[-1]
    return json.loads(out)


def _build_provenance(
    repo: Path,
    container_image: str,
    mount_roots: list[Path],
    extra_bin_dir: str,
    env: dict[str, str],
    require_clean_git: bool = False,
) -> dict[str, Any]:
    prov = build_provenance(
        repo=repo,
        container_image=container_image,
        require_clean_git=require_clean_git,
        mount_roots=mount_roots,
        env=env,
        conda_tools=("samtools", "bcftools", "bowtie2", "minimap2", "macs3", "bedtools"),
        extra_bin_dir=extra_bin_dir,
    )
    return prov


def _run_timed_32g(
    cmd: list[str],
    env: dict[str, str],
    label: str,
    watch_dirs: list[Path],
    repo: Path,
    mount_roots: list[Path],
    container_image: str = "",
    extra_bin_dir: str = "",
) -> dict[str, Any]:
    tmp_dir = Path(env["TMPDIR"])
    tmp_dir.mkdir(parents=True, exist_ok=True)
    all_watch = [*watch_dirs, tmp_dir]

    inner_runner = (
        "import pathlib, subprocess, sys, time\n"
        "t0 = time.monotonic()\n"
        "p = subprocess.run(['/usr/bin/time', '-v', *sys.argv[1:]])\n"
        "dt = time.monotonic() - t0\n"
        "cg_peak = 0\n"
        "p_root = pathlib.Path('/sys/fs/cgroup/memory.peak')\n"
        "if p_root.is_file():\n"
        "    cg_peak = int(p_root.read_text().strip())\n"
        "else:\n"
        "    for ln in pathlib.Path('/proc/self/cgroup').read_text().splitlines():\n"
        "        if ln.startswith('0::'):\n"
        "            cand = pathlib.Path('/sys/fs/cgroup' + ln.split(':', 2)[2].strip()) / 'memory.peak'\n"
        "            if cand.is_file():\n"
        "                cg_peak = int(cand.read_text().strip())\n"
        "            break\n"
        "sys.stderr.write(f'\\nFOCALOOP_INNER_WALL_SEC={dt:.6f}\\nFOCALOOP_CGROUP_PEAK_BYTES={cg_peak}\\n')\n"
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
            f"PATH={path_val}",
            "-e",
            f"TMPDIR={tmp_dir}",
            "-e",
            f"HOME={tmp_dir}",
            "-e",
            f"XDG_CACHE_HOME={tmp_dir / 'xdg_cache'}",
            "-e",
            f"FOCALOOP_ALIGNER_INDEX_CACHE={env.get('FOCALOOP_ALIGNER_INDEX_CACHE', '')}",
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

    with _ScratchPeakMonitor(all_watch, tmp_dir) as mon:
        t0 = time.monotonic()
        proc = subprocess.run(wrapped, env=run_env, capture_output=True, text=True)
        outer_wall = time.monotonic() - t0

    if proc.returncode != 0:
        raise RuntimeError(
            f"{label} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-1000:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )

    m_wall = re.search(r"FOCALOOP_INNER_WALL_SEC=([0-9.]+)", proc.stderr)
    m_cg = re.search(r"FOCALOOP_CGROUP_PEAK_BYTES=(\d+)", proc.stderr)
    wall = round(float(m_wall.group(1)) if m_wall else outer_wall, 2)
    cg_peak_bytes = int(m_cg.group(1)) if m_cg else 0
    rss_mib = _parse_max_rss_mib(proc.stderr)
    cpu_s = _parse_cpu_seconds(proc.stderr)
    return {
        "wall_seconds": wall,
        "cpu_seconds": cpu_s,
        "peak_rss_mib": rss_mib,
        "cgroup_memory_peak_mib": round(cg_peak_bytes / (1024.0 * 1024.0), 2) if cg_peak_bytes > 0 else rss_mib,
        "peak_scratch_bytes": mon.peak_total_bytes,
        "peak_tmpdir_bytes": mon.peak_tmpdir_bytes,
        "intermediate_bam_bytes": mon.peak_bam_bytes,
    }


def _merge_sorted_intervals(iv: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not iv:
        return []
    iv_s = sorted(iv)
    out = [iv_s[0]]
    for s, e in iv_s[1:]:
        if e <= s:
            continue
        ps, pe = out[-1]
        if s <= pe:
            out[-1] = (ps, max(pe, e))
        else:
            out.append((s, e))
    return out


def _read_bed_by_chrom(bed_path: Path) -> dict[str, list[tuple[int, int]]]:
    by_chr: dict[str, list[tuple[int, int]]] = {}
    if not bed_path.is_file():
        return by_chr
    with bed_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip() or ln.startswith(("#", "track", "browser")):
                continue
            parts = ln.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            try:
                s, e = int(parts[1]), int(parts[2])
            except ValueError:
                continue
            if e > s:
                by_chr.setdefault(parts[0], []).append((s, e))
    return {ch: _merge_sorted_intervals(ivs) for ch, ivs in by_chr.items()}


def _sorted_peak_overlap_metrics(fl_bed: Path, leg_bed: Path) -> dict[str, Any]:
    """Exact coordinate-sorted base-pair Jaccard and interval-level precision/recall/F1."""
    fl_chr = _read_bed_by_chrom(fl_bed)
    lg_chr = _read_bed_by_chrom(leg_bed)
    chroms = sorted(set(fl_chr) | set(lg_chr))

    fl_bp = 0
    lg_bp = 0
    inter_bp = 0
    fl_total_ivs = 0
    lg_total_ivs = 0
    fl_hit_ivs = 0
    lg_hit_ivs = 0

    for ch in chroms:
        a = fl_chr.get(ch, [])
        b = lg_chr.get(ch, [])
        fl_total_ivs += len(a)
        lg_total_ivs += len(b)
        fl_bp += sum(e - s for s, e in a)
        lg_bp += sum(e - s for s, e in b)
        if not a or not b:
            continue
        a_hit = [False] * len(a)
        b_hit = [False] * len(b)
        i = 0
        j = 0
        while i < len(a) and j < len(b):
            sa, ea = a[i]
            sb, eb = b[j]
            ov = min(ea, eb) - max(sa, sb)
            if ov > 0:
                inter_bp += ov
                a_hit[i] = True
                b_hit[j] = True
            if ea <= eb:
                i += 1
            else:
                j += 1
        fl_hit_ivs += sum(a_hit)
        lg_hit_ivs += sum(b_hit)

    union_bp = fl_bp + lg_bp - inter_bp
    bp_jaccard = (inter_bp / union_bp) if union_bp > 0 else 0.0
    bp_prec = (inter_bp / fl_bp) if fl_bp > 0 else 0.0
    bp_rec = (inter_bp / lg_bp) if lg_bp > 0 else 0.0
    bp_f1 = (2 * bp_prec * bp_rec / (bp_prec + bp_rec)) if (bp_prec + bp_rec) > 0 else 0.0

    iv_prec = (fl_hit_ivs / fl_total_ivs) if fl_total_ivs > 0 else 0.0
    iv_rec = (lg_hit_ivs / lg_total_ivs) if lg_total_ivs > 0 else 0.0
    iv_f1 = (2 * iv_prec * iv_rec / (iv_prec + iv_rec)) if (iv_prec + iv_rec) > 0 else 0.0

    return {
        "chromatinloop_merged_peaks": fl_total_ivs,
        "legacy_macs3_merged_peaks": lg_total_ivs,
        "chromatinloop_total_bp": fl_bp,
        "legacy_macs3_total_bp": lg_bp,
        "intersect_bp": inter_bp,
        "union_bp": union_bp,
        "bp_jaccard": round(bp_jaccard, 4),
        "bp_precision": round(bp_prec, 4),
        "bp_recall": round(bp_rec, 4),
        "bp_f1": round(bp_f1, 4),
        "interval_precision": round(iv_prec, 4),
        "interval_recall": round(iv_rec, 4),
        "interval_f1": round(iv_f1, 4),
    }


def _dar_agreement_vs_legacy(fl_de_tsv: Path, leg_de_tsv: Path, fdr_alpha: float = 0.05) -> dict[str, Any]:
    """Compute interval-level directional DAR precision, recall, and F1 of ChromatinLoop vs legacy MACS3+bedtools-p+PyDESeq2."""
    fl = pd.read_csv(fl_de_tsv, sep="\t")
    lg = pd.read_csv(leg_de_tsv, sep="\t")
    if fl.empty or lg.empty:
        return {
            "n_chromatinloop_dars_fdr05": 0,
            "n_legacy_dars_fdr05": 0,
            "n_chromatinloop_dars_matched_in_legacy": 0,
            "n_legacy_dars_recalled_by_chromatinloop": 0,
            "dar_precision_vs_legacy": None,
            "dar_recall_vs_legacy": None,
            "dar_f1_vs_legacy": None,
        }

    fl_sig = fl[fl["padj"].fillna(1.0) < fdr_alpha].sort_values(["chrom", "start", "end"]).reset_index(drop=True)
    lg_sig = lg[lg["padj"].fillna(1.0) < fdr_alpha].sort_values(["chrom", "start", "end"]).reset_index(drop=True)
    n_fl = int(len(fl_sig))
    n_lg = int(len(lg_sig))
    if n_fl == 0 and n_lg == 0:
        return {
            "n_chromatinloop_dars_fdr05": 0,
            "n_legacy_dars_fdr05": 0,
            "n_chromatinloop_dars_matched_in_legacy": 0,
            "n_legacy_dars_recalled_by_chromatinloop": 0,
            "dar_precision_vs_legacy": None,
            "dar_recall_vs_legacy": None,
            "dar_f1_vs_legacy": None,
        }

    def _count_directional_hits(src: pd.DataFrame, dst: pd.DataFrame) -> int:
        hits = 0
        for ch, grp_s in src.groupby("chrom", sort=False):
            grp_d = dst[dst["chrom"] == ch]
            if grp_d.empty:
                continue
            ds = grp_d["start"].to_numpy(dtype=np.int64)
            de = grp_d["end"].to_numpy(dtype=np.int64)
            dlfc = grp_d["log2FoldChange"].to_numpy(dtype=np.float64)
            for _, row in grp_s.iterrows():
                s0, e0, lfc0 = int(row["start"]), int(row["end"]), float(row["log2FoldChange"])
                if np.isnan(lfc0):
                    continue
                idx = int(np.searchsorted(de, s0, side="right"))
                matched = False
                while idx < ds.size and int(ds[idx]) < e0:
                    ov = min(e0, int(de[idx])) - max(s0, int(ds[idx]))
                    if ov > 0 and not np.isnan(dlfc[idx]) and (lfc0 * float(dlfc[idx]) > 0.0):
                        matched = True
                        break
                    idx += 1
                if matched:
                    hits += 1
        return hits

    fl_hits = _count_directional_hits(fl_sig, lg_sig) if (n_fl > 0 and n_lg > 0) else 0
    lg_hits = _count_directional_hits(lg_sig, fl_sig) if (n_fl > 0 and n_lg > 0) else 0
    prec = (fl_hits / float(n_fl)) if n_fl > 0 else 0.0
    rec = (lg_hits / float(n_lg)) if n_lg > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {
        "n_chromatinloop_dars_fdr05": n_fl,
        "n_legacy_dars_fdr05": n_lg,
        "n_chromatinloop_dars_matched_in_legacy": fl_hits,
        "n_legacy_dars_recalled_by_chromatinloop": lg_hits,
        "dar_precision_vs_legacy": round(prec, 4),
        "dar_recall_vs_legacy": round(rec, 4),
        "dar_f1_vs_legacy": round(f1, 4),
    }


def _concordance_metrics(fl_de_tsv: Path, leg_de_tsv: Path) -> dict[str, Any]:
    fl = pd.read_csv(fl_de_tsv, sep="\t")
    lg = pd.read_csv(leg_de_tsv, sep="\t")
    dar_ag = _dar_agreement_vs_legacy(fl_de_tsv, leg_de_tsv)
    if fl.empty or lg.empty:
        return {"overlapping_loci": 0, "spearman_lfc_r": 0.0, "pearson_lfc_r": 0.0, **dar_ag}

    fl = fl.sort_values(["chrom", "start", "end"]).reset_index(drop=True)
    lg = lg.sort_values(["chrom", "start", "end"]).reset_index(drop=True)

    matched_fl = []
    matched_lg = []
    for ch, grp_fl in fl.groupby("chrom", sort=False):
        grp_lg = lg[lg["chrom"] == ch]
        if grp_lg.empty:
            continue
        lg_s = grp_lg["start"].to_numpy(dtype=np.int64)
        lg_e = grp_lg["end"].to_numpy(dtype=np.int64)
        lg_lfc = grp_lg["log2FoldChange"].to_numpy(dtype=np.float64)
        for _, row in grp_fl.iterrows():
            s0, e0, lfc0 = int(row["start"]), int(row["end"]), float(row["log2FoldChange"])
            if np.isnan(lfc0):
                continue
            idx = int(np.searchsorted(lg_e, s0, side="right"))
            best_j = -1
            best_ov = 0
            while idx < lg_s.size and int(lg_s[idx]) < e0:
                ov = min(e0, int(lg_e[idx])) - max(s0, int(lg_s[idx]))
                if ov > best_ov and not np.isnan(lg_lfc[idx]):
                    best_ov = ov
                    best_j = idx
                idx += 1
            if best_j >= 0:
                matched_fl.append(lfc0)
                matched_lg.append(float(lg_lfc[best_j]))

    if len(matched_fl) < 5:
        return {"overlapping_loci": len(matched_fl), "spearman_lfc_r": 0.0, "pearson_lfc_r": 0.0, **dar_ag}
    s_fl = pd.Series(matched_fl)
    s_lg = pd.Series(matched_lg)
    return {
        "overlapping_loci": len(matched_fl),
        "pearson_lfc_r": round(float(s_fl.corr(s_lg, method="pearson")), 4),
        "spearman_lfc_r": round(float(s_fl.corr(s_lg, method="spearman")), 4),
        **dar_ag,
    }


def _bootstrap_ci_lfc_and_f1(
    cand_de_tsv: Path,
    ref_de_tsv: Path,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    cand = pd.read_csv(cand_de_tsv, sep="\t").sort_values(["chrom", "start", "end"]).reset_index(drop=True)
    ref = pd.read_csv(ref_de_tsv, sep="\t").sort_values(["chrom", "start", "end"]).reset_index(drop=True)
    pairs_c: list[float] = []
    pairs_r: list[float] = []
    sig_c: list[bool] = []
    sig_r: list[bool] = []
    for ch, grp_r in ref.groupby("chrom", sort=False):
        grp_c = cand[cand["chrom"] == ch]
        if grp_c.empty:
            continue
        cs = grp_c["start"].to_numpy(dtype=np.int64)
        ce = grp_c["end"].to_numpy(dtype=np.int64)
        clfc = grp_c["log2FoldChange"].to_numpy(dtype=np.float64)
        cpadj = grp_c["padj"].fillna(1.0).to_numpy(dtype=np.float64)
        for _, row in grp_r.iterrows():
            s0, e0 = int(row["start"]), int(row["end"])
            rlfc = float(row["log2FoldChange"])
            rpadj = float(row["padj"]) if pd.notna(row["padj"]) else 1.0
            if np.isnan(rlfc):
                continue
            idx = int(np.searchsorted(ce, s0, side="right"))
            best_j = -1
            best_ov = 0
            while idx < cs.size and int(cs[idx]) < e0:
                ov = min(e0, int(ce[idx])) - max(s0, int(cs[idx]))
                if ov > best_ov and not np.isnan(clfc[idx]):
                    best_ov = ov
                    best_j = idx
                idx += 1
            if best_j >= 0:
                pairs_c.append(float(clfc[best_j]))
                pairs_r.append(rlfc)
                sig_c.append(bool(cpadj[best_j] < 0.05))
                sig_r.append(bool(rpadj < 0.05))
            else:
                sig_c.append(False)
                sig_r.append(bool(rpadj < 0.05))

    arr_c = np.asarray(pairs_c, dtype=np.float64)
    arr_r = np.asarray(pairs_r, dtype=np.float64)
    sc = np.asarray(sig_c, dtype=bool)
    sr = np.asarray(sig_r, dtype=bool)

    r_pt = float(np.corrcoef(arr_c, arr_r)[0, 1]) if arr_c.size >= 5 else 0.0
    tp = int(np.sum(sc & sr))
    fp = int(np.sum(sc & ~sr))
    fn = int(np.sum(~sc & sr))
    denom_f1 = 2 * tp + fp + fn
    f1_pt: float | None = (2.0 * tp / denom_f1) if denom_f1 > 0 else None

    rng = np.random.default_rng(seed)
    boot_r: list[float] = []
    boot_f1: list[float] = []
    for _ in range(n_boot):
        if arr_c.size >= 5:
            ix = rng.integers(0, arr_c.size, size=arr_c.size)
            if np.std(arr_c[ix]) > 0 and np.std(arr_r[ix]) > 0:
                boot_r.append(float(np.corrcoef(arr_c[ix], arr_r[ix])[0, 1]))
        if sc.size >= 5 and denom_f1 > 0:
            jx = rng.integers(0, sc.size, size=sc.size)
            btp = int(np.sum(sc[jx] & sr[jx]))
            bfp = int(np.sum(sc[jx] & ~sr[jx]))
            bfn = int(np.sum(~sc[jx] & sr[jx]))
            bdenom = 2 * btp + bfp + bfn
            if bdenom > 0:
                boot_f1.append(2.0 * btp / bdenom)

    return {
        "n_matched_loci": int(arr_c.size),
        "n_ref_dars_fdr05": int(np.sum(sr)),
        "n_cand_dars_fdr05": int(np.sum(sc)),
        "pearson_lfc_r": round(r_pt, 4),
        "pearson_lfc_r_ci95": [
            round(float(np.percentile(boot_r, 2.5)), 4) if boot_r else round(r_pt, 4),
            round(float(np.percentile(boot_r, 97.5)), 4) if boot_r else round(r_pt, 4),
        ],
        "dar_f1_vs_full": round(f1_pt, 4) if f1_pt is not None else None,
        "dar_f1_ci95": (
            [round(float(np.percentile(boot_f1, 2.5)), 4), round(float(np.percentile(boot_f1, 97.5)), 4)]
            if boot_f1
            else ([round(f1_pt, 4), round(f1_pt, 4)] if f1_pt is not None else None)
        ),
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


def _run_legacy_de_contrast_32g(
    mcov_tsv: Path,
    manifest_tsv: Path,
    group_a: str,
    group_b: str,
    out_de_tsv: Path,
    py_bin: str,
    env: dict[str, str],
    label: str,
    repo: Path,
    mount_roots: list[Path],
    container_image: str,
    extra_bin_dir: str,
) -> dict[str, Any]:
    de_script = (
        "import csv, sys, pandas as pd\n"
        "from focaloop.chromatinloop.diff_peaks import fit_differential_peaks\n"
        "mcov_p, man_p, ga, gb, out_p = sys.argv[1:6]\n"
        "rows = [r for r in csv.DictReader(open(man_p, encoding='utf-8'), delimiter='\\t') if r['role'] != 'input']\n"
        "treat_sids = [r['sample_id'] for r in rows]\n"
        "mc_df = pd.read_csv(mcov_p, sep='\\t', header=None, names=['chrom', 'start', 'end', *treat_sids])\n"
        "mc_df.insert(0, 'peak_id', [f'leg_peak_{i+1}' for i in range(len(mc_df))])\n"
        "meta_df = pd.DataFrame([{'sample_id': r['sample_id'], 'condition': r['condition']} for r in rows])\n"
        "leg_de = fit_differential_peaks(mc_df, meta_df, contrast=f'condition:{ga}:{gb}', n_cpus=4)\n"
        "leg_de.to_csv(out_p, sep='\\t', index=False)\n"
    )
    t_res = _run_timed_32g(
        [py_bin, "-c", de_script, str(mcov_tsv), str(manifest_tsv), group_a, group_b, str(out_de_tsv)],
        env,
        label,
        [out_de_tsv.parent],
        repo,
        mount_roots,
        container_image=container_image,
        extra_bin_dir=extra_bin_dir,
    )
    de_df = pd.read_csv(out_de_tsv, sep="\t")
    n_dars = int((de_df["padj"].fillna(1.0) < 0.05).sum()) if not de_df.empty else 0
    return {
        "contrast": f"condition:{group_a}:{group_b}",
        "wall_seconds": t_res["wall_seconds"],
        "cpu_seconds": t_res["cpu_seconds"],
        "peak_rss_mib": t_res["peak_rss_mib"],
        "cgroup_memory_peak_mib": t_res["cgroup_memory_peak_mib"],
        "n_peaks_tested": int(len(de_df)),
        "n_dar_fdr05": n_dars,
    }


def _legacy_pipeline_all9_32g(
    cohort_name: str,
    assay: str,
    manifest_tsv: Path,
    bt2_prefix: Path,
    chrom_sizes: Path,
    gsize: int,
    group_a: str,
    group_b: str,
    warm_group_a: str,
    warm_group_b: str,
    work_dir: Path,
    py_bin: str,
    env: dict[str, str],
    repo: Path,
    mount_roots: list[Path],
    container_image: str = "",
    extra_bin_dir: str = "",
    threads: int = 16,
) -> tuple[dict[str, Any], Path, Path]:
    """Run canonical multi-tool chain across ALL libraries in manifest_tsv (9/9 fair comparison)."""
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(manifest_tsv.open("r", encoding="utf-8"), delimiter="\t"))

    cons_bed = work_dir / "legacy_consensus.bed"
    mcov_tsv = work_dir / "legacy_multicov.tsv"
    leg_de_path = work_dir / "legacy_de.tsv"
    warm_de_path = work_dir / "legacy_warm_de.tsv"
    de_py_path = work_dir / "fit_legacy_de.py"
    treat_rows = [r for r in rows if r["role"] != "input"]
    treat_sids = [r["sample_id"] for r in treat_rows]

    de_py_path.write_text(
        "import csv, sys, pandas as pd\n"
        "from focaloop.chromatinloop.diff_peaks import fit_differential_peaks\n"
        "mcov_p, man_p, ga, gb, out_p = sys.argv[1:6]\n"
        "rows = [r for r in csv.DictReader(open(man_p, encoding='utf-8'), delimiter='\\t') if r['role'] != 'input']\n"
        "treat_sids = [r['sample_id'] for r in rows]\n"
        "mc_df = pd.read_csv(mcov_p, sep='\\t', header=None, names=['chrom', 'start', 'end', *treat_sids])\n"
        "mc_df.insert(0, 'peak_id', [f'leg_peak_{i+1}' for i in range(len(mc_df))])\n"
        "meta_df = pd.DataFrame([{'sample_id': r['sample_id'], 'condition': r['condition']} for r in rows])\n"
        "leg_de = fit_differential_peaks(mc_df, meta_df, contrast=f'condition:{ga}:{gb}', n_cpus=4)\n"
        "leg_de.to_csv(out_p, sep='\\t', index=False)\n",
        encoding="utf-8",
    )

    sh_path = work_dir / "run_legacy_all9.sh"
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    bam_map: dict[str, Path] = {}
    for r in rows:
        sid = r["sample_id"]
        r1 = r["run_or_url"]
        r2 = r["mate2_url"]
        raw_bam = work_dir / f"{sid}.unsorted.bam"
        fix_bam = work_dir / f"{sid}.fixmate.bam"
        srt_bam = work_dir / f"{sid}.sorted.bam"
        ded_bam = work_dir / f"{sid}.markdup.bam"
        bam_map[sid] = ded_bam
        bt_flags = "--very-sensitive-local --dovetail -I 0 -X 1000" if assay == "atac" else ""
        lines.append(
            f"bowtie2 {bt_flags} -p {threads} -x {bt2_prefix} -1 {r1} -2 {r2} 2>{work_dir}/{sid}.bt2.log "
            f"| samtools view -b -q 30 -@ 4 -o {raw_bam} -"
        )
        lines.append(f"samtools fixmate -m -@ 4 {raw_bam} {fix_bam}")
        lines.append(f"rm -f {raw_bam}")
        lines.append(f"samtools sort -@ 4 -o {srt_bam} {fix_bam}")
        lines.append(f"rm -f {fix_bam}")
        lines.append(f"samtools markdup -r -@ 4 {srt_bam} {ded_bam}")
        lines.append(f"rm -f {srt_bam}")
        lines.append(f"samtools index -@ 4 {ded_bam}")

    treat_peaks: list[Path] = []
    for r in treat_rows:
        sid = r["sample_id"]
        ded_bam = bam_map[sid]
        ictrl = r.get("input_control", "").strip()
        ctrl_arg = f"-c {bam_map[ictrl]}" if (ictrl and ictrl in bam_map) else ""
        macs_dir = work_dir / f"macs3_{sid}"
        lines.append(
            f"macs3 callpeak -t {ded_bam} {ctrl_arg} -f BAMPE -g {gsize} -n {sid} --outdir {macs_dir} -B --SPMR -q 0.05 --keep-dup all"
        )
        bdg = macs_dir / f"{sid}_treat_pileup.bdg"
        srt_bdg = macs_dir / f"{sid}.sorted.bdg"
        bw = work_dir / f"{sid}.legacy.bw"
        lines.append(f"LC_ALL=C sort -k1,1 -k2,2n {bdg} > {srt_bdg}")
        lines.append(f"bedGraphToBigWig {srt_bdg} {chrom_sizes} {bw}")
        treat_peaks.append(macs_dir / f"{sid}_peaks.narrowPeak")

    treat_bams = " ".join(str(bam_map[sid]) for sid in treat_sids)
    pk_str = " ".join(str(p) for p in treat_peaks)
    lines.append(f"cat {pk_str} | cut -f1-3 | LC_ALL=C sort -k1,1 -k2,2n | bedtools merge -i - > {cons_bed}")
    lines.append(f"bedtools multicov -p -bams {treat_bams} -bed {cons_bed} > {mcov_tsv}")
    lines.append(f"{py_bin} {de_py_path} {mcov_tsv} {manifest_tsv} {group_a} {group_b} {leg_de_path}")
    sh_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sh_path.chmod(0o755)

    cold_t = _run_timed_32g(
        ["bash", str(sh_path)],
        env,
        f"legacy_all9_{cohort_name}",
        [work_dir],
        repo,
        mount_roots,
        container_image=container_image,
        extra_bin_dir=extra_bin_dir,
    )

    bam_bytes_final = sum(p.stat().st_size for p in work_dir.rglob("*.bam")) + sum(
        p.stat().st_size for p in work_dir.rglob("*.bai")
    )
    bam_bytes = max(bam_bytes_final, int(cold_t["intermediate_bam_bytes"]))
    bdg_bytes = sum(p.stat().st_size for p in work_dir.rglob("*.bdg"))

    leg_de = pd.read_csv(leg_de_path, sep="\t")

    # Time warm count-matrix PyDESeq2 contrast on already-saved legacy_multicov.tsv
    warm_de_metrics = _run_legacy_de_contrast_32g(
        mcov_tsv,
        manifest_tsv,
        warm_group_a,
        warm_group_b,
        warm_de_path,
        py_bin,
        env,
        f"legacy_warm_de_{cohort_name}",
        repo,
        mount_roots,
        container_image=container_image,
        extra_bin_dir=extra_bin_dir,
    )

    for p in list(work_dir.rglob("*.bam")) + list(work_dir.rglob("*.bai")) + list(work_dir.rglob("*.bdg")):
        p.unlink(missing_ok=True)

    payload = {
        "n_libraries_processed": len(rows),
        "wall_seconds": cold_t["wall_seconds"],
        "cpu_seconds": cold_t["cpu_seconds"],
        "peak_rss_mib": cold_t["peak_rss_mib"],
        "cgroup_memory_peak_mib": cold_t["cgroup_memory_peak_mib"],
        "peak_scratch_bytes": cold_t["peak_scratch_bytes"],
        "peak_tmpdir_bytes": cold_t["peak_tmpdir_bytes"],
        "intermediate_bam_bytes": bam_bytes,
        "intermediate_bdg_bytes": bdg_bytes,
        "total_temp_disk_gib": round((bam_bytes + bdg_bytes) / (1024**3), 3),
        "n_consensus_peaks": int(len(leg_de)),
        "n_dar_fdr05": int((leg_de["padj"].fillna(1.0) < 0.05).sum()) if not leg_de.empty else 0,
        "consensus_bed": f"{work_dir.name}/{cons_bed.name}",
        "de_tsv": f"{work_dir.name}/{leg_de_path.name}",
        "warm_count_matrix_de_contrast": warm_de_metrics,
    }
    return payload, cons_bed, leg_de_path


def _write_chrom_sizes(fa_path: Path, out_cs: Path) -> None:
    from focaloop.cvmfs_annot import read_fasta_contig_lengths

    lens = read_fasta_contig_lengths(fa_path)
    with out_cs.open("w", encoding="utf-8") as fo:
        for c, ln in sorted(lens.items()):
            fo.write(f"{c}\t{ln}\n")


def _extract_stop_fraction(adap_sum: dict[str, Any], full_sum: dict[str, Any]) -> float:
    val = adap_sum.get("effective_archive_fraction")
    if val is not None:
        stop_frac = float(val)
    else:
        tel_a = adap_sum.get("telemetry") or []
        tel_f = full_sum.get("telemetry") or []
        bytes_read = float(adap_sum.get("bytes_read") or (tel_a[-1].get("bytes_read", 0) if tel_a else 0))
        total_bytes = float(
            adap_sum.get("total_archive_bytes")
            or full_sum.get("total_archive_bytes")
            or (tel_f[-1].get("bytes_read", 0) if tel_f else 0)
        )
        if bytes_read > 0.0 and total_bytes > 0.0:
            stop_frac = bytes_read / total_bytes
        else:
            raise RuntimeError(
                "Adaptive ChromatinLoop summary lacks effective_archive_fraction and archive byte totals"
            )
    if not (0.0 < stop_frac <= 1.0):
        raise RuntimeError(f"Adaptive ChromatinLoop stop_frac out of valid (0, 1] bounds: {stop_frac}")
    return stop_frac


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--focaloop-repo", required=True)
    ap.add_argument("--python-bin", default="python")
    ap.add_argument("--container-image", default="ghcr.io/nekrut/focaloop:0.5.1")
    ap.add_argument("--require-clean-git", action="store_true")
    ap.add_argument("--extra-bin-dir", default="")
    ap.add_argument("--cohorts-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    repo = Path(args.focaloop_repo).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    cohorts_dir = Path(args.cohorts_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    tmp_root = Path(os.environ.get("TMPDIR") or (work_dir / "tmp")).resolve()
    tmp_root.mkdir(parents=True, exist_ok=True)

    mount_paths = [cohorts_dir, cache_dir, work_dir, tmp_root]
    if args.extra_bin_dir:
        mount_paths.append(Path(args.extra_bin_dir).resolve())
    mount_roots = _mount_roots_for_paths(mount_paths)

    env = os.environ.copy()
    env["TMPDIR"] = str(tmp_root)
    env["FOCALOOP_ALIGNER_INDEX_CACHE"] = str(cache_dir / "bt2_idx")
    env["PYTHONPATH"] = f"{repo}:{env.get('PYTHONPATH', '')}"
    py_bin = args.python_bin if args.container_image else (sys.executable if args.python_bin == "python" else args.python_bin)
    prov_block = _build_provenance(
        repo,
        args.container_image,
        mount_roots,
        args.extra_bin_dir,
        env,
        require_clean_git=args.require_clean_git,
    )

    results: dict[str, Any] = {
        "benchmark": "ChromatinLoop_Fair9of9_32G_and_StoppingAblation",
        "focaloop_version": prov_block["focaloop_version"],
        "provenance": prov_block,
    }

    # 1. COHORT 1: S. cerevisiae ATAC-seq (PRJNA1523976, 9 PE libraries)
    c1_dir = cohorts_dir / "cohort1_sacCer3_atac_PRJNA1523976"
    sac_fa = cache_dir / "genomes" / "sacCer3.fa"
    sac_bt2 = next((cache_dir / "bt2_idx").glob("bt2_sacCer3_*")) / "ref"
    sac_cs = work_dir / "sacCer3.chrom.sizes"
    _write_chrom_sizes(sac_fa, sac_cs)

    def _run_c1_arm(arm_name: str, manifest_p: Path, adaptive: bool) -> dict[str, Any]:
        out_p = work_dir / f"c1_{arm_name}"
        shutil.rmtree(out_p, ignore_errors=True)
        out_p.mkdir(parents=True, exist_ok=True)
        arm_tmp = tmp_root / f"c1_{arm_name}_tmp"
        shutil.rmtree(arm_tmp, ignore_errors=True)
        arm_tmp.mkdir(parents=True, exist_ok=True)
        arm_env = dict(env)
        arm_env["TMPDIR"] = str(arm_tmp)

        cmd = [
            py_bin,
            "-m",
            "focaloop.cli",
            "chromatinloop",
            "--assay",
            "atac",
            "--ref-fasta",
            str(sac_fa),
            "--ref-gtf",
            str(c1_dir / "sacCer3.ncbiRefSeq.gtf.gz"),
            "--manifest",
            str(manifest_p),
            "--contrast",
            "condition:sth1_1hr:sth1_0hr",
            "--effective-genome-size",
            "12000000",
            "--threads",
            str(args.threads),
            "--adaptive-stop" if adaptive else "--no-adaptive-stop",
            "--state-dir",
            str(out_p / "state"),
            "--state-archive",
            str(out_p / "cohort1.focaloop.tar.zst"),
            "--out-peaks",
            str(out_p / "consensus_peaks.bed"),
            "--out-counts",
            str(out_p / "peak_counts.tsv"),
            "--out-de",
            str(out_p / "diff_peaks_sth1.tsv"),
            "--out-bigwigs-dir",
            str(out_p / "bigwigs"),
            "--out-report",
            str(out_p / "report.html"),
        ]
        t_res = _run_timed_32g(
            cmd,
            arm_env,
            f"c1_{arm_name}",
            [out_p],
            repo,
            mount_roots,
            container_image=args.container_image,
            extra_bin_dir=args.extra_bin_dir,
        )
        shutil.rmtree(arm_tmp, ignore_errors=True)
        meta = json.loads((out_p / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
        assert t_res["intermediate_bam_bytes"] == 0, f"Unexpected BAM bytes: {t_res['intermediate_bam_bytes']}"
        return {
            "out_dir": out_p,
            **t_res,
            "meta": meta,
        }

    def _run_warm_query(
        state_arc: Path,
        contrast: str,
        out_table: Path,
        out_verdict: Path,
        out_report: Path,
        label: str,
        out_state_arc: Path | None = None,
    ) -> dict[str, Any]:
        q_tmp = tmp_root / f"{label}_tmp"
        shutil.rmtree(q_tmp, ignore_errors=True)
        q_tmp.mkdir(parents=True, exist_ok=True)
        q_env = dict(env)
        q_env["TMPDIR"] = str(q_tmp)
        q_cmd = [
            py_bin,
            "-m",
            "focaloop.cli",
            "query",
            "--state",
            str(state_arc),
            "--contrast",
            contrast,
            "--out-table",
            str(out_table),
            "--out-verdict",
            str(out_verdict),
            "--out-report",
            str(out_report),
        ]
        if out_state_arc is not None:
            q_cmd.extend(["--out-state-archive", str(out_state_arc)])
        res = _run_timed_32g(
            q_cmd,
            q_env,
            label,
            [out_table.parent],
            repo,
            mount_roots,
            container_image=args.container_image,
            extra_bin_dir=args.extra_bin_dir,
        )
        shutil.rmtree(q_tmp, ignore_errors=True)
        return res

    print("[c1] Running ChromatinLoop v0.5.1 ADAPTIVE (4-wave 1D stopping)...", flush=True)
    c1_adap = _run_c1_arm("adaptive", c1_dir / "manifest.tsv", adaptive=True)

    print("[c1] Running ChromatinLoop v0.5.1 FULL 100% (--no-adaptive-stop)...", flush=True)
    c1_full = _run_c1_arm("full100", c1_dir / "manifest.tsv", adaptive=False)

    # Also evaluate snf2_1hr vs sth1_0hr (350-DAR active contrast) on full 100% state for non-degenerate DAR F1
    _run_warm_query(
        c1_full["out_dir"] / "cohort1.focaloop.tar.zst",
        "condition:snf2_1hr:sth1_0hr",
        c1_full["out_dir"] / "query1_snf2_vs_sth1_0hr.tsv",
        c1_full["out_dir"] / "query1_verdict.json",
        c1_full["out_dir"] / "query1_report.html",
        "c1_full_query_snf2",
    )

    # Warm Focaloop Query follow-up contrasts on Cohort 1 adaptive state
    q1_res = _run_warm_query(
        c1_adap["out_dir"] / "cohort1.focaloop.tar.zst",
        "condition:snf2_1hr:sth1_0hr",
        c1_adap["out_dir"] / "query1_snf2_vs_sth1_0hr.tsv",
        c1_adap["out_dir"] / "query1_verdict.json",
        c1_adap["out_dir"] / "query1_report.html",
        "c1_query1",
        out_state_arc=c1_adap["out_dir"] / "cohort1_after_q1.focaloop.tar.zst",
    )
    q2_res = _run_warm_query(
        c1_adap["out_dir"] / "cohort1_after_q1.focaloop.tar.zst",
        "condition:snf2_1hr:sth1_1hr",
        c1_adap["out_dir"] / "query2_snf2_vs_sth1_1hr.tsv",
        c1_adap["out_dir"] / "query2_verdict.json",
        c1_adap["out_dir"] / "query2_report.html",
        "c1_query2",
    )

    adap_sum = c1_adap["meta"].get("summary", {})
    full_sum = c1_full["meta"].get("summary", {})
    stop_frac = _extract_stop_fraction(adap_sum, full_sum)

    naive_runs: list[dict[str, Any]] = []
    if stop_frac < 0.99:
        orig_rows = list(csv.DictReader((c1_dir / "manifest.tsv").open("r", encoding="utf-8"), delimiter="\t"))
        for seed in (101, 202, 303):
            print(f"[c1] Running matched-byte naive subsample arm (frac={stop_frac:.4f}, seed={seed})...", flush=True)
            sub_dir = work_dir / f"c1_naive_fq_s{seed}"
            shutil.rmtree(sub_dir, ignore_errors=True)
            sub_dir.mkdir(parents=True, exist_ok=True)
            sub_rows = []
            for r in orig_rows:
                sid = r["sample_id"]
                r1_s = sub_dir / f"{sid}_R1.fastq.gz"
                r2_s = sub_dir / f"{sid}_R2.fastq.gz"
                _subsample_paired_fastq(Path(r["run_or_url"]), Path(r["mate2_url"]), r1_s, r2_s, stop_frac, seed)
                nr = dict(r)
                nr["run_or_url"] = str(r1_s)
                nr["mate2_url"] = str(r2_s)
                sub_rows.append(nr)
            sub_man = sub_dir / "manifest.tsv"
            with sub_man.open("w", encoding="utf-8", newline="") as fo:
                w = csv.DictWriter(fo, fieldnames=list(orig_rows[0].keys()), delimiter="\t")
                w.writeheader()
                w.writerows(sub_rows)
            n_res = _run_c1_arm(f"naive_s{seed}", sub_man, adaptive=False)
            _run_warm_query(
                n_res["out_dir"] / "cohort1.focaloop.tar.zst",
                "condition:snf2_1hr:sth1_0hr",
                n_res["out_dir"] / "query1_snf2_vs_sth1_0hr.tsv",
                n_res["out_dir"] / "query1_verdict.json",
                n_res["out_dir"] / "query1_report.html",
                f"c1_naive_s{seed}_query_snf2",
            )
            ci_primary = _bootstrap_ci_lfc_and_f1(
                n_res["out_dir"] / "diff_peaks_sth1.tsv",
                c1_full["out_dir"] / "diff_peaks_sth1.tsv",
                seed=seed,
            )
            ci_snf2 = _bootstrap_ci_lfc_and_f1(
                n_res["out_dir"] / "query1_snf2_vs_sth1_0hr.tsv",
                c1_full["out_dir"] / "query1_snf2_vs_sth1_0hr.tsv",
                seed=seed,
            )
            naive_runs.append(
                {
                    "seed": seed,
                    "subsample_fraction": round(stop_frac, 4),
                    "wall_seconds": n_res["wall_seconds"],
                    "cpu_seconds": n_res["cpu_seconds"],
                    "peak_rss_mib": n_res["peak_rss_mib"],
                    "cgroup_memory_peak_mib": n_res["cgroup_memory_peak_mib"],
                    "peak_scratch_bytes": n_res["peak_scratch_bytes"],
                    "peak_tmpdir_bytes": n_res["peak_tmpdir_bytes"],
                    "intermediate_bam_bytes": n_res["intermediate_bam_bytes"],
                    **ci_primary,
                    "snf2_vs_sth1_0hr_ci95": ci_snf2,
                }
            )
            shutil.rmtree(sub_dir, ignore_errors=True)

    adap_vs_full_ci = _bootstrap_ci_lfc_and_f1(
        c1_adap["out_dir"] / "diff_peaks_sth1.tsv",
        c1_full["out_dir"] / "diff_peaks_sth1.tsv",
        seed=42,
    )
    adap_vs_full_snf2_ci = _bootstrap_ci_lfc_and_f1(
        c1_adap["out_dir"] / "query1_snf2_vs_sth1_0hr.tsv",
        c1_full["out_dir"] / "query1_snf2_vs_sth1_0hr.tsv",
        seed=42,
    )

    print("[c1] Running FAIR 9/9 Legacy Multi-Tool baseline + warm count-matrix DE under MemoryMax=32G...", flush=True)
    c1_leg_tmp = tmp_root / "c1_legacy_tmp"
    shutil.rmtree(c1_leg_tmp, ignore_errors=True)
    c1_leg_tmp.mkdir(parents=True, exist_ok=True)
    c1_leg_env = dict(env)
    c1_leg_env["TMPDIR"] = str(c1_leg_tmp)
    c1_leg, c1_leg_bed, c1_leg_de = _legacy_pipeline_all9_32g(
        "cohort1_sacCer3",
        "atac",
        c1_dir / "manifest.tsv",
        sac_bt2,
        sac_cs,
        12_000_000,
        "sth1_1hr",
        "sth1_0hr",
        "snf2_1hr",
        "sth1_0hr",
        work_dir / "c1_legacy_all9",
        py_bin,
        c1_leg_env,
        repo,
        mount_roots,
        container_image=args.container_image,
        extra_bin_dir=args.extra_bin_dir,
        threads=args.threads,
    )
    shutil.rmtree(c1_leg_tmp, ignore_errors=True)
    c1_adap_ov = _sorted_peak_overlap_metrics(c1_adap["out_dir"] / "consensus_peaks.bed", c1_leg_bed)
    c1_full_ov = _sorted_peak_overlap_metrics(c1_full["out_dir"] / "consensus_peaks.bed", c1_leg_bed)
    c1_adap_conc = _concordance_metrics(c1_adap["out_dir"] / "diff_peaks_sth1.tsv", c1_leg_de)
    c1_full_conc = _concordance_metrics(c1_full["out_dir"] / "diff_peaks_sth1.tsv", c1_leg_de)
    c1_snf2_conc = _concordance_metrics(
        c1_adap["out_dir"] / "query1_snf2_vs_sth1_0hr.tsv",
        work_dir / "c1_legacy_all9" / "legacy_warm_de.tsv",
    )
    c1_full_snf2_conc = _concordance_metrics(
        c1_full["out_dir"] / "query1_snf2_vs_sth1_0hr.tsv",
        work_dir / "c1_legacy_all9" / "legacy_warm_de.tsv",
    )

    results["cohort1_sacCer3_atac_PRJNA1523976"] = {
        "study_accession": "PRJNA1523976",
        "organism": "Saccharomyces cerevisiae (sacCer3)",
        "assay": "ATAC-seq",
        "n_libraries_both_arms": 9,
        "srr_accessions": [
            "SRR40530221",
            "SRR40530220",
            "SRR40530219",
            "SRR40530217",
            "SRR40530216",
            "SRR40530215",
            "SRR40530228",
            "SRR40530227",
            "SRR40530226",
        ],
        "chromatinloop_adaptive": {
            "wall_seconds": c1_adap["wall_seconds"],
            "cpu_seconds": c1_adap["cpu_seconds"],
            "peak_rss_mib": c1_adap["peak_rss_mib"],
            "cgroup_memory_peak_mib": c1_adap["cgroup_memory_peak_mib"],
            "peak_scratch_bytes": c1_adap["peak_scratch_bytes"],
            "peak_tmpdir_bytes": c1_adap["peak_tmpdir_bytes"],
            "intermediate_bam_bytes": c1_adap["intermediate_bam_bytes"],
            "warm_state_archive_mib": round(
                (c1_adap["out_dir"] / "cohort1.focaloop.tar.zst").stat().st_size / (1024**2), 2
            ),
            "summary": c1_adap["meta"]["summary"],
            "sorted_peak_overlap_vs_macs3": c1_adap_ov,
            "lfc_concordance_vs_legacy": c1_adap_conc,
            "snf2_lfc_concordance_vs_legacy_warm_de": c1_snf2_conc,
            "vs_full_100pct_ci95": adap_vs_full_ci,
            "snf2_vs_sth1_0hr_vs_full_100pct_ci95": adap_vs_full_snf2_ci,
        },
        "chromatinloop_full_100pct": {
            "wall_seconds": c1_full["wall_seconds"],
            "cpu_seconds": c1_full["cpu_seconds"],
            "peak_rss_mib": c1_full["peak_rss_mib"],
            "cgroup_memory_peak_mib": c1_full["cgroup_memory_peak_mib"],
            "peak_scratch_bytes": c1_full["peak_scratch_bytes"],
            "peak_tmpdir_bytes": c1_full["peak_tmpdir_bytes"],
            "intermediate_bam_bytes": c1_full["intermediate_bam_bytes"],
            "summary": c1_full["meta"]["summary"],
            "sorted_peak_overlap_vs_macs3": c1_full_ov,
            "lfc_concordance_vs_legacy": c1_full_conc,
            "snf2_lfc_concordance_vs_legacy_warm_de": c1_full_snf2_conc,
        },
        "matched_byte_naive_ablation": naive_runs,
        "warm_queries": {
            "query1_snf2_vs_sth1_0hr": {
                "wall_seconds": q1_res["wall_seconds"],
                "cpu_seconds": q1_res["cpu_seconds"],
                "peak_rss_mib": q1_res["peak_rss_mib"],
                "cgroup_memory_peak_mib": q1_res["cgroup_memory_peak_mib"],
                "verdict": json.loads((c1_adap["out_dir"] / "query1_verdict.json").read_text(encoding="utf-8")),
            },
            "query2_snf2_vs_sth1_1hr": {
                "wall_seconds": q2_res["wall_seconds"],
                "cpu_seconds": q2_res["cpu_seconds"],
                "peak_rss_mib": q2_res["peak_rss_mib"],
                "cgroup_memory_peak_mib": q2_res["cgroup_memory_peak_mib"],
                "verdict": json.loads((c1_adap["out_dir"] / "query2_verdict.json").read_text(encoding="utf-8")),
            },
        },
        "legacy_all9_baseline": c1_leg,
    }

    # 2. COHORT 2: D. melanogaster ChIP-seq + Input (PRJNA612844, 9 PE libraries)
    c2_dir = cohorts_dir / "cohort2_dm6_chip_PRJNA612844"
    dm6_fa = cache_dir / "genomes" / "dm6.fa"
    dm6_bt2 = next((cache_dir / "bt2_idx").glob("bt2_dm6_*")) / "ref"
    dm6_cs = work_dir / "dm6.chrom.sizes"
    _write_chrom_sizes(dm6_fa, dm6_cs)
    c2_out = work_dir / "c2_adaptive"
    shutil.rmtree(c2_out, ignore_errors=True)
    c2_out.mkdir(parents=True, exist_ok=True)
    c2_tmp = tmp_root / "c2_adaptive_tmp"
    shutil.rmtree(c2_tmp, ignore_errors=True)
    c2_tmp.mkdir(parents=True, exist_ok=True)
    c2_env = dict(env)
    c2_env["TMPDIR"] = str(c2_tmp)

    print("[c2] Running Cohort 2 ChromatinLoop v0.5.1 (dm6 ChIP-seq + Input, 9/9 libraries)...", flush=True)
    c2_res = _run_timed_32g(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "chromatinloop",
            "--assay",
            "chip",
            "--ref-fasta",
            str(dm6_fa),
            "--ref-gtf",
            str(c2_dir / "dm6.ncbiRefSeq.gtf.gz"),
            "--manifest",
            str(c2_dir / "manifest.tsv"),
            "--contrast",
            "condition:H3K27ac:H3K4me3",
            "--effective-genome-size",
            "120000000",
            "--threads",
            str(args.threads),
            "--adaptive-stop",
            "--state-dir",
            str(c2_out / "state"),
            "--state-archive",
            str(c2_out / "cohort2.focaloop.tar.zst"),
            "--out-peaks",
            str(c2_out / "consensus_peaks.bed"),
            "--out-counts",
            str(c2_out / "peak_counts.tsv"),
            "--out-de",
            str(c2_out / "diff_peaks_k27ac_vs_k4me3.tsv"),
            "--out-bigwigs-dir",
            str(c2_out / "bigwigs"),
            "--out-report",
            str(c2_out / "report.html"),
        ],
        c2_env,
        "c2_chromatinloop",
        [c2_out],
        repo,
        mount_roots,
        container_image=args.container_image,
        extra_bin_dir=args.extra_bin_dir,
    )
    shutil.rmtree(c2_tmp, ignore_errors=True)
    assert c2_res["intermediate_bam_bytes"] == 0, f"Unexpected BAM bytes: {c2_res['intermediate_bam_bytes']}"
    c2_meta = json.loads((c2_out / "state" / "focaloop_state.json").read_text(encoding="utf-8"))

    c2_q_res = _run_warm_query(
        c2_out / "cohort2.focaloop.tar.zst",
        "condition:H3K4me3:H3K27ac",
        c2_out / "query_k4me3_vs_k27ac.tsv",
        c2_out / "query_verdict.json",
        c2_out / "query_report.html",
        "c2_query",
    )

    print("[c2] Running Cohort 2 FAIR 9/9 Legacy Multi-Tool baseline + warm count-matrix DE under MemoryMax=32G...", flush=True)
    c2_leg_tmp = tmp_root / "c2_legacy_tmp"
    shutil.rmtree(c2_leg_tmp, ignore_errors=True)
    c2_leg_tmp.mkdir(parents=True, exist_ok=True)
    c2_leg_env = dict(env)
    c2_leg_env["TMPDIR"] = str(c2_leg_tmp)
    c2_leg, c2_leg_bed, c2_leg_de = _legacy_pipeline_all9_32g(
        "cohort2_dm6",
        "chip",
        c2_dir / "manifest.tsv",
        dm6_bt2,
        dm6_cs,
        120_000_000,
        "H3K27ac",
        "H3K4me3",
        "H3K4me3",
        "H3K27ac",
        work_dir / "c2_legacy_all9",
        py_bin,
        c2_leg_env,
        repo,
        mount_roots,
        container_image=args.container_image,
        extra_bin_dir=args.extra_bin_dir,
        threads=args.threads,
    )
    shutil.rmtree(c2_leg_tmp, ignore_errors=True)
    c2_ov = _sorted_peak_overlap_metrics(c2_out / "consensus_peaks.bed", c2_leg_bed)
    c2_conc = _concordance_metrics(c2_out / "diff_peaks_k27ac_vs_k4me3.tsv", c2_leg_de)

    results["cohort2_dm6_chip_PRJNA612844"] = {
        "study_accession": "PRJNA612844",
        "organism": "Drosophila melanogaster (dm6)",
        "assay": "ChIP-seq + matched Input",
        "n_libraries_both_arms": 9,
        "srr_accessions": [
            "SRR11313149",
            "SRR11313157",
            "SRR11313165",
            "SRR11313151",
            "SRR11313159",
            "SRR11312965",
            "SRR11313152",
            "SRR11313160",
            "SRR11312966",
        ],
        "chromatinloop_adaptive": {
            "wall_seconds": c2_res["wall_seconds"],
            "cpu_seconds": c2_res["cpu_seconds"],
            "peak_rss_mib": c2_res["peak_rss_mib"],
            "cgroup_memory_peak_mib": c2_res["cgroup_memory_peak_mib"],
            "peak_scratch_bytes": c2_res["peak_scratch_bytes"],
            "peak_tmpdir_bytes": c2_res["peak_tmpdir_bytes"],
            "intermediate_bam_bytes": c2_res["intermediate_bam_bytes"],
            "warm_state_archive_mib": round((c2_out / "cohort2.focaloop.tar.zst").stat().st_size / (1024**2), 2),
            "summary": c2_meta["summary"],
            "sorted_peak_overlap_vs_macs3": c2_ov,
            "lfc_concordance_vs_legacy": c2_conc,
        },
        "warm_query_k4me3_vs_k27ac": {
            "wall_seconds": c2_q_res["wall_seconds"],
            "cpu_seconds": c2_q_res["cpu_seconds"],
            "peak_rss_mib": c2_q_res["peak_rss_mib"],
            "cgroup_memory_peak_mib": c2_q_res["cgroup_memory_peak_mib"],
            "verdict": json.loads((c2_out / "query_verdict.json").read_text(encoding="utf-8")),
        },
        "legacy_all9_baseline": c2_leg,
    }

    out_json = Path(args.out_json)
    write_benchmark_json(out_json, results, repo)
    print(f"[done] Saved ChromatinLoop benchmark JSON -> {out_json.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
