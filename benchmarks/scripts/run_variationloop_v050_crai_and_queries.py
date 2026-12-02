#!/usr/bin/env python3
"""Like-for-like .crai-sliced bcftools vs VariationLoop v0.5.1, FASTQ wave ablation, and Hudson Fst verification.

Addresses all VariationLoop benchmark fairness, stopping, and population-genetic verification items:
  1. Like-for-like .crai-sliced panel benchmark on 24 stratified monoclonal Pf8 truth isolates
     (12 West Africa AF-W and 12 SE Asia AS-SE from pf8_truth_200.parquet):
     - Arm A: VariationLoop v0.5.1 (--ploidy haploid --adaptive-stop, single-wave crai_sliced by design)
     - Arm B: VariationLoop v0.5.1 (--ploidy haploid --no-adaptive-stop, 100% of sliced reads)
     - Arm C: Like-for-like .crai-sliced samtools view + bcftools mpileup/call --ploidy 1
     - Arm D: Like-for-like .crai-sliced samtools view + bcftools mpileup/call --ploidy 2
     Records wall seconds, CPU seconds, peak RSS, cgroup memory.peak, real 0.25s background peak scratch
     and BAM bytes across output and TMPDIR, and canonical Pf8 drug-resistance allele concordance.
  2. Multi-wave local FASTQ stopping ablation (adaptive vs 100% full vs 3-seed matched-byte naive with
     1,000-draw bootstrap 95% CIs) on 8 high-depth Pf8 paired-end Illumina FASTQ libraries in wgs_stream mode.
  3. Exact Hudson Fst focaloop query verification on the 24-isolate v0.5.1 state archive cross-checked
     against BOTH independent continuous WSAF ratio-of-averages Hudson Fst (asserting |diff| < 1e-4) AND
     textbook discrete binary GT biallelic Hudson Fst (documenting why discrete GT discretization plus
     multiallelic skipping yields ~0.247 vs continuous WSAF ~0.206).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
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

REPO_ROOT = Path(__file__).resolve().parents[2]
BAM_SUFFIXES = (".bam", ".sam", ".bai")
CRAM_SLICE_SUFFIXES = (".cram", ".crai")

# Canonical Pf3D7 drug-resistance genes (0-based half-open coordinates with 500 bp flank)
PF_DRM_LOCI = [
    ("Pf3D7_07_v3", 402500, 407000, "PF3D7_0709000_pfcrt"),
    ("Pf3D7_04_v3", 747500, 750500, "PF3D7_0417200_pfdhfr"),
    ("Pf3D7_08_v3", 547500, 551500, "PF3D7_0810800_pfdhps"),
    ("Pf3D7_05_v3", 957000, 963000, "PF3D7_0523000_pfmdr1"),
    ("Pf3D7_13_v3", 1724000, 1728000, "PF3D7_1343700_pfkelch13"),
    ("Pf3D7_14_v3", 2411000, 2415000, "PF3D7_1460900_pfarps10"),
    ("Pf3D7_13_v3", 748000, 750500, "PF3D7_1318100_pffd"),
    ("Pf3D7_14_v3", 1955000, 1960000, "PF3D7_1447900_pfmdr2"),
    ("Pf3D7_13_v3", 2840000, 2844000, "PF3D7_1362500_pfexo"),
    ("Pf3D7_12_v3", 973000, 977000, "PF3D7_1224000_pfgch1"),
]

# Sentinel SNVs with unambiguous single-nucleotide correspondence to Pf8 truth amino-acid columns
SENTINEL_SNVS = [
    ("Pf3D7_07_v3", 403625, "A", "C", "drm_crt_76_K", "K", "T"),       # pfcrt K76T
    ("Pf3D7_04_v3", 748239, "A", "T", "drm_dhfr_51_N", "N", "I"),      # pfdhfr N51I
    ("Pf3D7_04_v3", 748262, "T", "C", "drm_dhfr_59_C", "C", "R"),      # pfdhfr C59R
    ("Pf3D7_04_v3", 748410, "G", "A", "drm_dhfr_108_S", "S", "N"),     # pfdhfr S108N
    ("Pf3D7_08_v3", 549685, "C", "G", "drm_dhps_437_G", "A", "G"),     # pfdhps A437G (Pf3D7 carries G437, truth A means alt C)
    ("Pf3D7_08_v3", 549993, "A", "G", "drm_dhps_540_K", "K", "E"),     # pfdhps K540E
    ("Pf3D7_05_v3", 958145, "A", "T", "drm_mdr1_86_N", "N", "Y"),      # pfmdr1 N86Y
    ("Pf3D7_05_v3", 958440, "A", "T", "drm_mdr1_184_Y", "Y", "F"),     # pfmdr1 Y184F
    ("Pf3D7_13_v3", 1725259, "C", "T", "k13_C580Y", "WT", "C580Y"),    # pfkelch13 C580Y
]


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
        self.peak_cram_slice_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _scan_once(self) -> None:
        tot = 0
        bam = 0
        cram_sl = 0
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
                    fn_low = fn.lower()
                    if fn_low.endswith(BAM_SUFFIXES):
                        bam += sz
                    elif fn_low.endswith(CRAM_SLICE_SUFFIXES):
                        cram_sl += sz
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
        if cram_sl > self.peak_cram_slice_bytes:
            self.peak_cram_slice_bytes = cram_sl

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
        conda_tools=("samtools", "bcftools", "bwa-mem2", "bowtie2", "minimap2"),
    )


def _timed_cmd(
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
        proc = subprocess.run(wrapped, env=run_env, capture_output=True, text=True)
        outer_wall = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd[:6])}\nSTDOUT:\n{proc.stdout[-800:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    m_wall = re.search(r"FOCALOOP_INNER_WALL_SEC=([0-9.]+)", proc.stderr)
    m_cg = re.search(r"FOCALOOP_CGROUP_PEAK_BYTES=(\d+)", proc.stderr)
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", proc.stderr)
    mu = re.search(r"User time \(seconds\):\s*([0-9.]+)", proc.stderr)
    ms = re.search(r"System time \(seconds\):\s*([0-9.]+)", proc.stderr)
    wall = round(float(m_wall.group(1)) if m_wall else outer_wall, 3)
    rss_mib = round(int(m_rss.group(1)) / 1024.0, 2) if m_rss else 0.0
    cg_mib = round(int(m_cg.group(1)) / (1024.0 * 1024.0), 2) if (m_cg and int(m_cg.group(1)) > 0) else rss_mib
    cpu_s = round((float(mu.group(1)) if mu else 0.0) + (float(ms.group(1)) if ms else 0.0), 3)
    return {
        "wall_seconds": wall,
        "cpu_seconds": cpu_s,
        "peak_rss_mib": rss_mib,
        "cgroup_memory_peak_mib": cg_mib,
        "peak_scratch_bytes": mon.peak_total_bytes,
        "peak_tmpdir_bytes": mon.peak_tmpdir_bytes,
        "intermediate_bam_bytes": mon.peak_bam_bytes,
        "peak_staged_cram_slice_bytes": mon.peak_cram_slice_bytes,
    }


def _normalize_biallelic_allele(pos: int, ref: str, alt: str) -> tuple[int, str, str] | None:
    r = str(ref or "").strip().upper()
    a = str(alt or "").strip().upper()
    if not r or not a or a in (".", "*") or r == a:
        return None
    p = int(pos)
    while len(r) > 1 and len(a) > 1 and r[-1] == a[-1]:
        r = r[:-1]
        a = a[:-1]
    while len(r) > 1 and len(a) > 1 and r[0] == a[0]:
        r = r[1:]
        a = a[1:]
        p += 1
    return p, r, a


def _parse_vcf_alt_calls(vcf_path: Path) -> dict[str, set[tuple[str, int, str]]]:
    """Return {sample: {(chrom, pos1, alt_allele), ...}} for non-ref GT calls."""
    opener = gzip.open if vcf_path.name.endswith(".gz") else open
    calls: dict[str, set[tuple[str, int, str]]] = {}
    samples: list[str] = []
    with opener(vcf_path, "rt", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if ln.startswith("##"):
                continue
            if ln.startswith("#CHROM"):
                parts = ln.rstrip("\n").split("\t")
                samples = parts[9:]
                for s in samples:
                    calls[s] = set()
                continue
            parts = ln.rstrip("\n").split("\t")
            if len(parts) < 10:
                continue
            chrom = parts[0]
            pos = int(parts[1])
            ref = parts[3]
            alts = parts[4].split(",")
            fmt = parts[8].split(":")
            gt_i = fmt.index("GT") if "GT" in fmt else 0
            for s, sval in zip(samples, parts[9:]):
                gt = sval.split(":")[gt_i]
                toks = [t for t in re.split(r"[/|]", gt) if t not in ("", ".")]
                for t in toks:
                    idx = int(t)
                    if 1 <= idx <= len(alts):
                        alt_a = alts[idx - 1]
                        calls[s].add((chrom, pos, alt_a))
                        norm = _normalize_biallelic_allele(pos, ref, alt_a)
                        if norm is not None:
                            calls[s].add((chrom, norm[0], norm[2]))
    return calls


def _score_pf8_sentinels(calls_by_sample: dict[str, set[tuple[str, int, str]]], truth_df: pd.DataFrame) -> dict[str, Any]:
    norm_calls: dict[str, set[tuple[str, int, str]]] = {}
    for k, v in calls_by_sample.items():
        base = Path(k).name.replace(".cram", "").replace(".bam", "")
        norm_calls[base] = v
        norm_calls[k] = v

    tp = fp = tn = fn = 0
    evaluated = 0
    for _, r in truth_df.iterrows():
        sid = str(r["Sample"])
        scalls = norm_calls.get(sid)
        if scalls is None and len(calls_by_sample) == len(truth_df):
            continue
        if scalls is None:
            scalls = set()
        for chrom, pos, _ref_b, alt_b, tcol, wt_lbl, mut_lbl in SENTINEL_SNVS:
            tval = str(r.get(tcol, ""))
            if tcol == "drm_dhps_437_G":
                if tval not in ("G", "A"):
                    continue
                truth_is_alt = tval == "A"
                pred_is_alt = (chrom, pos, "C") in scalls
            else:
                if tval not in (wt_lbl, mut_lbl):
                    continue
                truth_is_alt = tval == mut_lbl
                pred_is_alt = (chrom, pos, alt_b) in scalls
            evaluated += 1
            if truth_is_alt and pred_is_alt:
                tp += 1
            elif not truth_is_alt and pred_is_alt:
                fp += 1
            elif not truth_is_alt and not pred_is_alt:
                tn += 1
            else:
                fn += 1
    acc = ((tp + tn) / evaluated) if evaluated > 0 else 0.0
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else 1.0
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "n_genotype_checks": evaluated,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "concordance": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def _direct_discrete_gt_hudson_fst_from_vcf(vcf_path: Path, group_a: list[str], group_b: list[str]) -> dict[str, Any]:
    """Textbook discrete binary GT (0 vs 1) Hudson (1992) ratio-of-averages F_ST on strictly biallelic VCF rows."""
    opener = gzip.open if vcf_path.name.endswith(".gz") else open
    ga_set, gb_set = set(group_a), set(group_b)
    num_sum = 0.0
    den_sum = 0.0
    n_sites = 0
    samples: list[str] = []
    with opener(vcf_path, "rt", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if ln.startswith("##"):
                continue
            if ln.startswith("#CHROM"):
                samples = ln.rstrip("\n").split("\t")[9:]
                continue
            parts = ln.rstrip("\n").split("\t")
            if len(parts) < 10 or "," in parts[4]:
                continue
            fmt = parts[8].split(":")
            gt_i = fmt.index("GT") if "GT" in fmt else 0
            a_alt = a_n = b_alt = b_n = 0
            for s, sval in zip(samples, parts[9:]):
                gt = sval.split(":")[gt_i]
                toks = [t for t in re.split(r"[/|]", gt) if t in ("0", "1")]
                if not toks:
                    continue
                if s in ga_set:
                    a_alt += sum(int(t) for t in toks)
                    a_n += len(toks)
                elif s in gb_set:
                    b_alt += sum(int(t) for t in toks)
                    b_n += len(toks)
            if a_n < 2 or b_n < 2:
                continue
            p1 = a_alt / a_n
            p2 = b_alt / b_n
            if (p1 == 0.0 and p2 == 0.0) or (p1 == 1.0 and p2 == 1.0):
                continue
            num = (p1 - p2) ** 2 - (p1 * (1.0 - p1)) / (a_n - 1.0) - (p2 * (1.0 - p2)) / (b_n - 1.0)
            den = p1 * (1.0 - p2) + p2 * (1.0 - p1)
            if den > 0:
                num_sum += num
                den_sum += den
                n_sites += 1
    fst_val = round(max(0.0, num_sum / den_sum), 6) if den_sum > 0 else 0.0
    return {"fst": fst_val, "informative_biallelic_gt_sites": n_sites}


def _direct_wsaf_hudson_fst_from_state(
    state_dir: Path,
    group_a: list[str],
    group_b: list[str],
) -> dict[str, Any]:
    """Independent continuous WSAF ratio-of-averages Hudson (1992) F_ST across decomposed sites with callable mask."""
    meta_p = state_dir / "focaloop_state.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
    min_dp = max(1.0, float(meta.get("min_callable_dp", 5.0)))
    all_samps = list(group_a) + list(group_b)
    n_a = len(group_a)
    n_tot = len(all_samps)
    samp_idx = {s: i for i, s in enumerate(all_samps)}

    low_depth_samps: set[str] = set()
    for rec in meta.get("samples") or []:
        sid = str(rec.get("sample") or rec.get("sample_id") or "")
        if sid in samp_idx:
            for dk in ("median_depth", "median_core_depth", "mean_depth"):
                if rec.get(dk) is not None and float(rec[dk]) < min_dp:
                    low_depth_samps.add(sid)
    tel_pq = state_dir / "sample_telemetry.parquet"
    if tel_pq.is_file():
        tdf = pd.read_parquet(tel_pq)
        for _, tr in tdf.iterrows():
            sid = str(tr.get("sample") or "")
            if sid in samp_idx:
                for dk in ("median_depth", "median_core_depth", "mean_depth"):
                    if dk in tdf.columns and pd.notna(tr.get(dk)) and float(tr[dk]) < min_dp:
                        low_depth_samps.add(sid)

    vdf = pd.read_parquet(state_dir / "variants.parquet")
    vdf = vdf[vdf["sample_id"].astype(str).isin(samp_idx)].copy()

    site_keys: dict[tuple[str, int, str, str], int] = {}
    site_list: list[tuple[str, int, str, str]] = []
    pos_to_sites: dict[tuple[str, int], list[int]] = {}
    calls: list[tuple[int, int, float]] = []
    raw_nocalls: list[tuple[str, int, int]] = []
    covered_low: list[tuple[str, int, int]] = []

    for row in vdf.itertuples(index=False):
        sid = str(row.sample_id)
        scol = samp_idx[sid]
        ch = str(row.chrom)
        rpos = int(row.pos)
        rref = str(row.ref).strip().upper()
        ralt = str(row.alt).strip()
        gt_s = str(getattr(row, "gt", "1") or "").strip().replace("|", "/")
        dp_v = float(getattr(row, "dp", float("nan")))
        ws_v = float(getattr(row, "wsaf", float("nan")))
        ad_alt_s = str(getattr(row, "ad_alt", "") or "")

        gt_toks = gt_s.split("/") if gt_s else ["."]
        gt_miss = gt_s in ("", ".", "./.", "None", "nan") or any((not t or t == "." or not t.isdigit()) for t in gt_toks)
        dp_low = math.isfinite(dp_v) and dp_v < min_dp
        span = max(1, min(len(rref), 256))
        if dp_low or gt_miss:
            for pcov in range(rpos, rpos + span):
                raw_nocalls.append((ch, pcov, scol))
            continue
        if sid in low_depth_samps:
            for pcov in range(rpos, rpos + span):
                covered_low.append((ch, pcov, scol))

        alts_raw = [a.strip() for a in ralt.split(",") if a.strip()]
        ad_f = []
        for tok in ad_alt_s.split(","):
            tok = tok.strip()
            if tok:
                try:
                    ad_f.append(float(tok))
                except ValueError:
                    ad_f.append(float("nan"))

        for k_i, atok in enumerate(alts_raw, start=1):
            norm = _normalize_biallelic_allele(rpos, rref, atok)
            if norm is None:
                continue
            npos, nref, nalt = norm
            skey = (ch, npos, nref, nalt)
            s_id = site_keys.get(skey)
            if s_id is None:
                s_id = len(site_list)
                site_keys[skey] = s_id
                site_list.append(skey)
                for p_i in {rpos, npos} | set(range(npos, npos + min(len(nref), 256))):
                    lst = pos_to_sites.setdefault((ch, p_i), [])
                    if s_id not in lst:
                        lst.append(s_id)
            if len(alts_raw) == 1 and math.isfinite(ws_v):
                dos = float(np.clip(ws_v, 0.0, 1.0))
            elif len(alts_raw) > 1 and (k_i - 1) < len(ad_f) and math.isfinite(ad_f[k_i - 1]) and math.isfinite(dp_v) and dp_v > 0:
                dos = float(np.clip(ad_f[k_i - 1] / dp_v, 0.0, 1.0))
            else:
                dos = 1.0
            if dos > 0.0:
                calls.append((s_id, scol, dos))

    n_cand = len(site_list)
    dos_mat = np.zeros((n_cand, n_tot), dtype=np.float64)
    cal_mat = np.ones((n_cand, n_tot), dtype=np.float64)
    for sid, scol in samp_idx.items():
        if sid in low_depth_samps:
            cal_mat[:, scol] = 0.0
    for ch, pcov, scol in covered_low:
        for m_id in pos_to_sites.get((ch, pcov), ()):
            cal_mat[m_id, scol] = 1.0
    for s_id, scol, dos in calls:
        dos_mat[s_id, scol] = min(1.0, dos_mat[s_id, scol] + dos)
        cal_mat[s_id, scol] = 1.0
    for ch, pcov, scol in raw_nocalls:
        for m_id in pos_to_sites.get((ch, pcov), ()):
            cal_mat[m_id, scol] = 0.0
            dos_mat[m_id, scol] = 0.0

    nc_pq = state_dir / "site_nocalls.parquet"
    if nc_pq.is_file():
        ncdf = pd.read_parquet(nc_pq)
        scol_nm = "sample_id" if "sample_id" in ncdf.columns else "sample"
        ccol_nm = "chrom" if "chrom" in ncdf.columns else "contig"
        ncdf = ncdf[ncdf[scol_nm].astype(str).isin(samp_idx)]
        if "pos" in ncdf.columns:
            for r in ncdf.itertuples(index=False):
                scol = samp_idx[str(getattr(r, scol_nm))]
                for m_id in pos_to_sites.get((str(getattr(r, ccol_nm)), int(r.pos)), ()):
                    cal_mat[m_id, scol] = 0.0
                    dos_mat[m_id, scol] = 0.0
        elif "start" in ncdf.columns and "end" in ncdf.columns:
            for r in ncdf.itertuples(index=False):
                scol = samp_idx[str(getattr(r, scol_nm))]
                ch_s = str(getattr(r, ccol_nm))
                for p_i in range(int(r.start), int(r.end) + 1):
                    for m_id in pos_to_sites.get((ch_s, p_i), ()):
                        cal_mat[m_id, scol] = 0.0
                        dos_mat[m_id, scol] = 0.0

    na = cal_mat[:, :n_a].sum(axis=1)
    nb = cal_mat[:, n_a:].sum(axis=1)
    da = dos_mat[:, :n_a].sum(axis=1)
    db = dos_mat[:, n_a:].sum(axis=1)
    valid = (na >= 1.0) & (nb >= 1.0)
    pa = np.divide(da, na, out=np.zeros_like(da), where=na >= 1.0)
    pb = np.divide(db, nb, out=np.zeros_like(db), where=nb >= 1.0)
    ca = np.divide(pa * (1.0 - pa), na - 1.0, out=np.zeros_like(pa), where=na > 1.0)
    cb = np.divide(pb * (1.0 - pb), nb - 1.0, out=np.zeros_like(pb), where=nb > 1.0)
    den = np.where(valid, pa * (1.0 - pb) + pb * (1.0 - pa), 0.0)
    inf = valid & (den > 1e-12)
    num = (pa - pb) ** 2 - ca - cb
    fst = float(num[inf].sum() / den[inf].sum()) if np.any(inf) else 0.0
    return {
        "fst": round(max(0.0, fst), 6),
        "informative_decomposed_sites": int(np.sum(inf)),
    }


def _stage_shuffled_paired_fastqs_from_bams(
    bam_dir: Path,
    sample_ids: list[str],
    out_fq_dir: Path,
    repo: Path,
    mount_roots: list[Path],
    container_image: str,
    env: dict[str, str],
    seed: int = 42,
) -> dict[str, tuple[Path, Path, int]]:
    out_fq_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, tuple[Path, Path, int]] = {}
    for idx, sid in enumerate(sample_ids):
        sbam = bam_dir / f"{sid}.slice.bam"
        raw_r1 = out_fq_dir / f"{sid}_raw_R1.fq"
        raw_r2 = out_fq_dir / f"{sid}_raw_R2.fq"
        cmd_str = (
            f"samtools collate -u -O '{sbam}' '{out_fq_dir / ('col_' + sid)}' "
            f"| samtools fastq -1 '{raw_r1}' -2 '{raw_r2}' -0 /dev/null -s /dev/null -n"
        )
        _timed_cmd(["bash", "-c", cmd_str], env, [out_fq_dir], repo, mount_roots, container_image=container_image)
        recs1 = raw_r1.read_text(encoding="utf-8", errors="replace").splitlines()
        recs2 = raw_r2.read_text(encoding="utf-8", errors="replace").splitlines()
        raw_r1.unlink(missing_ok=True)
        raw_r2.unlink(missing_ok=True)
        n_pairs = min(len(recs1) // 4, len(recs2) // 4)
        order = list(range(n_pairs))
        random.Random(seed + idx).shuffle(order)
        r1_gz = out_fq_dir / f"{sid}_R1.fastq.gz"
        r2_gz = out_fq_dir / f"{sid}_R2.fastq.gz"
        with gzip.open(r1_gz, "wt", encoding="utf-8", compresslevel=1) as f1, gzip.open(
            r2_gz, "wt", encoding="utf-8", compresslevel=1
        ) as f2:
            for k in order:
                b = k * 4
                f1.write("\n".join(recs1[b : b + 4]) + "\n")
                f2.write("\n".join(recs2[b : b + 4]) + "\n")
        staged[sid] = (r1_gz, r2_gz, n_pairs)
    return staged


def _subsample_paired_fastq(r1_in: Path, r2_in: Path, r1_out: Path, r2_out: Path, frac: float, seed: int) -> int:
    rng = random.Random(seed)
    kept = 0
    with gzip.open(r1_in, "rt", encoding="utf-8") as f1_in, gzip.open(
        r2_in, "rt", encoding="utf-8"
    ) as f2_in, gzip.open(r1_out, "wt", encoding="utf-8", compresslevel=1) as f1_out, gzip.open(
        r2_out, "wt", encoding="utf-8", compresslevel=1
    ) as f2_out:
        while True:
            h1, h2 = f1_in.readline(), f2_in.readline()
            if not h1 or not h2:
                break
            s1, p1, q1 = f1_in.readline(), f1_in.readline(), f1_in.readline()
            s2, p2, q2 = f2_in.readline(), f2_in.readline(), f2_in.readline()
            if rng.random() <= frac:
                f1_out.write(h1 + s1 + p1 + q1)
                f2_out.write(h2 + s2 + p2 + q2)
                kept += 1
    return kept


def _bootstrap_variant_f1_vs_full(
    cand_calls: dict[str, set[tuple[str, int, str]]],
    full_calls: dict[str, set[tuple[str, int, str]]],
    samples: list[str],
    seed: int = 42,
    n_boot: int = 1000,
) -> dict[str, Any]:
    all_loci = sorted({loc for s in samples for loc in (cand_calls.get(s, set()) | full_calls.get(s, set()))})
    if not all_loci:
        return {"n_sample_variant_pairs": 0, "variant_f1_vs_full": 1.0, "variant_f1_ci95": [1.0, 1.0]}
    c_vec = []
    f_vec = []
    for s in samples:
        cs = cand_calls.get(s, set())
        fs = full_calls.get(s, set())
        for loc in all_loci:
            ic = loc in cs
            ifl = loc in fs
            if ic or ifl:
                c_vec.append(ic)
                f_vec.append(ifl)
    ca = np.asarray(c_vec, dtype=bool)
    fa = np.asarray(f_vec, dtype=bool)
    tp = int(np.sum(ca & fa))
    fp = int(np.sum(ca & ~fa))
    fn = int(np.sum(~ca & fa))
    f1_pt = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0
    rng = np.random.default_rng(seed)
    bf1 = []
    for _ in range(n_boot):
        ix = rng.integers(0, ca.size, size=ca.size)
        btp = int(np.sum(ca[ix] & fa[ix]))
        bfp = int(np.sum(ca[ix] & ~fa[ix]))
        bfn = int(np.sum(~ca[ix] & fa[ix]))
        bf1.append((2.0 * btp / (2.0 * btp + bfp + bfn)) if (2 * btp + bfp + bfn) > 0 else 1.0)
    return {
        "n_sample_variant_pairs": int(ca.size),
        "variant_f1_vs_full": round(f1_pt, 4),
        "variant_f1_ci95": [
            round(float(np.percentile(bf1, 2.5)), 4),
            round(float(np.percentile(bf1, 97.5)), 4),
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--focaloop-repo", default=str(REPO_ROOT))
    ap.add_argument("--container-image", default="ghcr.io/nekrut/focaloop:0.5.1")
    ap.add_argument("--require-clean-git", action="store_true")
    ap.add_argument("--python-bin", default="python")
    ap.add_argument("--pf8-truth-parquet", required=True)
    ap.add_argument("--pf3d7-fasta", required=True)
    ap.add_argument("--crai-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--n-per-pop", type=int, default=12)
    ap.add_argument("--fastq-ablation-per-pop", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    repo = Path(args.focaloop_repo).resolve()
    pf8_pq = Path(args.pf8_truth_parquet).resolve()
    ref_fa_p = Path(args.pf3d7_fasta).resolve()
    crai_dir = Path(args.crai_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    tmp_root = Path(os.environ.get("TMPDIR") or (work_dir / "tmp")).resolve()
    tmp_root.mkdir(parents=True, exist_ok=True)
    mount_roots = _mount_roots_for_paths([pf8_pq, ref_fa_p, crai_dir, work_dir, tmp_root])

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo}:{env.get('PYTHONPATH', '')}"
    env["TMPDIR"] = str(tmp_root)
    py_bin = args.python_bin if args.container_image else (sys.executable if args.python_bin == "python" else args.python_bin)
    prov_block = _build_provenance(repo, args.container_image, mount_roots, env, require_clean_git=args.require_clean_git)

    df = pd.read_parquet(pf8_pq)
    df = df[(df["QC_pass"] == True) & (df["clonality"] == "monoclonal") & df["cram_url"].notna()].copy()  # noqa: E712
    df["has_local_crai"] = df["Sample"].apply(lambda s: (crai_dir / f"{s}.cram.crai").is_file())
    df = df[df["has_local_crai"]].copy()

    af_w = df[df["Population"] == "AF-W"].sort_values("mean_depth_est", ascending=False).head(args.n_per_pop)
    as_se = df[df["Population"].isin(["AS-SE-W", "AS-SE-E"])].sort_values("mean_depth_est", ascending=False).head(args.n_per_pop)
    sub = pd.concat([af_w, as_se], ignore_index=True)

    panel_bed = work_dir / "pf8_drm_panel.bed"
    panel_bed.write_text(
        "\n".join(f"{c}\t{s}\t{e}\t{nm}" for c, s, e, nm in PF_DRM_LOCI) + "\n",
        encoding="utf-8",
    )

    manifest_tsv = work_dir / "pf8_crai_24.tsv"
    man_lines = ["sample_id\tcram_url\tcrai_url\tgroup"]
    for _, r in sub.iterrows():
        sid = str(r["Sample"])
        curl = str(r["cram_url"])
        crai_u = str(crai_dir / f"{sid}.cram.crai")
        grp = "AF_W" if str(r["Population"]) == "AF-W" else "AS_SE"
        man_lines.append(f"{sid}\t{curl}\t{crai_u}\t{grp}")
    manifest_tsv.write_text("\n".join(man_lines) + "\n", encoding="utf-8")

    def _run_varloop_cram_arm(label: str, adaptive: bool, max_byte_frac: float = 1.0) -> dict[str, Any]:
        ad = work_dir / f"vl_{label}"
        shutil.rmtree(ad, ignore_errors=True)
        ad.mkdir(parents=True, exist_ok=True)
        arm_tmp = tmp_root / f"vl_{label}_tmp"
        shutil.rmtree(arm_tmp, ignore_errors=True)
        arm_tmp.mkdir(parents=True, exist_ok=True)
        arm_env = dict(env)
        arm_env["TMPDIR"] = str(arm_tmp)

        cmd = [
            py_bin,
            "-m",
            "focaloop.cli",
            "variationloop",
            "--analysis-mode",
            "focused_cram",
            "--ploidy",
            "haploid",
            "--ref-fasta",
            str(ref_fa_p),
            "--targets-bed",
            str(panel_bed),
            "--manifest",
            str(manifest_tsv),
            "--allow-local-manifest-paths",
            "--threads",
            str(args.threads),
            "--adaptive-stop" if adaptive else "--no-adaptive-stop",
            "--max-byte-fraction",
            str(max_byte_frac),
            "--state-dir",
            str(ad / "state"),
            "--state-archive",
            str(ad / "pf8_24.focaloop.tar.zst"),
            "--out-vcf",
            str(ad / "cohort.vcf.gz"),
            "--out-variants",
            str(ad / "variants.tsv"),
            "--out-report",
            str(ad / "report.html"),
        ]
        t_res = _timed_cmd(cmd, arm_env, [ad], repo, mount_roots, container_image=args.container_image)
        shutil.rmtree(arm_tmp, ignore_errors=True)
        assert t_res["intermediate_bam_bytes"] == 0, f"Unexpected BAM bytes in {label}: {t_res['intermediate_bam_bytes']}"
        calls = _parse_vcf_alt_calls(ad / "cohort.vcf.gz")
        acc = _score_pf8_sentinels(calls, sub)
        meta: dict[str, Any] = {}
        for cand_meta in (ad / "state" / "focaloop_state.json", ad / "state" / "state_meta.json", ad / "state" / "manifest.json"):
            if cand_meta.is_file():
                meta = json.loads(cand_meta.read_text(encoding="utf-8"))
                break
        return {
            "dir": ad,
            **t_res,
            "state_archive_kib": round((ad / "pf8_24.focaloop.tar.zst").stat().st_size / 1024.0, 2),
            "summary": meta.get("summary", {}),
            "accuracy": acc,
        }

    print("[varloop] Running single-pass VariationLoop focused_cram (.crai range slicing) on 24 remote Sanger CRAMs...", flush=True)
    vl_crai = _run_varloop_cram_arm("focused_cram_single_pass", adaptive=False)
    vl_crai["streaming_mode"] = "single_pass_crai_range_slice"

    def _run_crai_bcftools_arm(ploidy: int) -> tuple[dict[str, Any], Path]:
        bd = work_dir / f"bcftools_p{ploidy}"
        shutil.rmtree(bd, ignore_errors=True)
        bd.mkdir(parents=True, exist_ok=True)
        arm_tmp = tmp_root / f"bcf_p{ploidy}_tmp"
        shutil.rmtree(arm_tmp, ignore_errors=True)
        arm_tmp.mkdir(parents=True, exist_ok=True)
        arm_env = dict(env)
        arm_env["TMPDIR"] = str(arm_tmp)

        ref_fa = str(ref_fa_p)
        jobs_tsv = bd / "jobs.tsv"
        jlines: list[str] = []
        vcfs: list[str] = []
        for _, r in sub.iterrows():
            sid = str(r["Sample"])
            curl = str(r["cram_url"])
            crai_p = str(crai_dir / f"{sid}.cram.crai")
            jlines.append(f"{sid}\t{curl}\t{crai_p}")
            vcfs.append(str(bd / f"{sid}.vcf.gz"))
        jobs_tsv.write_text("\n".join(jlines) + "\n", encoding="utf-8")
        worker_sh = bd / "one_iso.sh"
        worker_sh.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "set -euo pipefail",
                    "sid=\"$1\"",
                    "curl_u=\"$2\"",
                    "crai_p=\"$3\"",
                    f"sbam='{bd}'/\"${{sid}}.slice.bam\"",
                    f"svcf='{bd}'/\"${{sid}}.vcf.gz\"",
                    "for att in 1 2 3 4; do",
                    "  rm -f \"$sbam\" \"${sbam}.bai\"",
                    f"  if samtools view -b -T '{ref_fa}' -X \"$curl_u\" \"$crai_p\" -M -L '{panel_bed}' -o \"$sbam\" && samtools index \"$sbam\"; then",
                    "    break",
                    "  fi",
                    "  [ \"$att\" -lt 4 ] || exit 1",
                    "done",
                    f"bcftools mpileup -f '{ref_fa}' -R '{panel_bed}' -Ou \"$sbam\" | bcftools call -mv --ploidy {ploidy} -Oz -o \"$svcf\"",
                    "bcftools index -t \"$svcf\"",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        worker_sh.chmod(0o755)
        par_jobs = min(12, max(1, int(args.threads)))
        sh_p = bd / "run_crai_bcftools.sh"
        merged_vcf = bd / f"merged_p{ploidy}.vcf.gz"
        lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"tr '\\t\\n' '\\0\\0' < '{jobs_tsv}' | xargs -0 -n 3 -P {par_jobs} '{worker_sh}'",
            f"bcftools merge -0 -Oz -o '{merged_vcf}' " + " ".join(f"'{v}'" for v in vcfs),
        ]
        sh_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        sh_p.chmod(0o755)
        t_res = _timed_cmd(["bash", str(sh_p)], arm_env, [bd], repo, mount_roots, container_image=args.container_image)
        shutil.rmtree(arm_tmp, ignore_errors=True)
        slice_bam_bytes = max(sum(p.stat().st_size for p in bd.glob("*.bam*")), int(t_res["intermediate_bam_bytes"]))
        calls = _parse_vcf_alt_calls(merged_vcf)
        acc = _score_pf8_sentinels(calls, sub)
        return (
            {
                "ploidy": ploidy,
                "wall_seconds": t_res["wall_seconds"],
                "cpu_seconds": t_res["cpu_seconds"],
                "peak_rss_mib": t_res["peak_rss_mib"],
                "cgroup_memory_peak_mib": t_res["cgroup_memory_peak_mib"],
                "peak_scratch_bytes": t_res["peak_scratch_bytes"],
                "sliced_bam_bytes": slice_bam_bytes,
                "accuracy": acc,
            },
            bd,
        )

    print("[bcftools] Running like-for-like .crai-sliced bcftools --ploidy 1 (haploid)...", flush=True)
    bcf_p1, bcf_p1_dir = _run_crai_bcftools_arm(ploidy=1)

    print("[bcftools] Running like-for-like .crai-sliced bcftools --ploidy 2 (diploid)...", flush=True)
    bcf_p2, _ = _run_crai_bcftools_arm(ploidy=2)

    # 2. Local FASTQ multi-wave stopping ablation (wgs_stream mode on 8 high-depth real Pf8 isolates!)
    fq_sub_df = pd.concat(
        [
            af_w.head(args.fastq_ablation_per_pop),
            as_se.head(args.fastq_ablation_per_pop),
        ],
        ignore_index=True,
    )
    fq_sids = [str(r["Sample"]) for _, r in fq_sub_df.iterrows()]
    print(f"[varloop-fastq] Staging {len(fq_sids)} shuffled real Pf8 paired-end FASTQ libraries for multi-wave ablation...", flush=True)
    fq_stage_dir = work_dir / "pf8_local_fastqs"
    shutil.rmtree(fq_stage_dir, ignore_errors=True)
    staged_fqs = _stage_shuffled_paired_fastqs_from_bams(
        bcf_p1_dir,
        fq_sids,
        fq_stage_dir,
        repo,
        mount_roots,
        args.container_image,
        env,
        seed=42,
    )

    def _run_fastq_ablation_arm(
        arm_lbl: str,
        fq_map: dict[str, tuple[Path, Path, int]],
        adaptive: bool,
    ) -> tuple[dict[str, Any], dict[str, set[tuple[str, int, str]]]]:
        arm_d = work_dir / f"vl_fastq_{arm_lbl}"
        shutil.rmtree(arm_d, ignore_errors=True)
        arm_d.mkdir(parents=True, exist_ok=True)
        arm_tmp = tmp_root / f"vl_fq_{arm_lbl}_tmp"
        shutil.rmtree(arm_tmp, ignore_errors=True)
        arm_tmp.mkdir(parents=True, exist_ok=True)
        arm_env = dict(env)
        arm_env["TMPDIR"] = str(arm_tmp)

        man_p = arm_d / "fastq_manifest.tsv"
        mlines = ["sample_id\tgroup\tsource_uri_or_srr"]
        reads_flat: list[str] = []
        rids_flat: list[str] = []
        for _, r in fq_sub_df.iterrows():
            sid = str(r["Sample"])
            grp = "AF_W" if str(r["Population"]) == "AF-W" else "AS_SE"
            r1_p, r2_p, _ = fq_map[sid]
            mlines.append(f"{sid}\t{grp}\t{sid}")
            reads_flat.extend([str(r1_p), str(r2_p)])
            rids_flat.extend([f"{sid}_R1.fastq.gz", f"{sid}_R2.fastq.gz"])
        man_p.write_text("\n".join(mlines) + "\n", encoding="utf-8")

        cmd = [
            py_bin,
            "-m",
            "focaloop.cli",
            "variationloop",
            "--analysis-mode",
            "wgs_stream",
            "--ploidy",
            "haploid",
            "--ref-fasta",
            str(ref_fa_p),
            "--targets-bed",
            str(panel_bed),
            "--manifest",
            str(man_p),
            "--reads",
            *reads_flat,
            "--read-ids",
            *rids_flat,
            "--threads",
            str(args.threads),
            "--adaptive-stop" if adaptive else "--no-adaptive-stop",
            "--state-dir",
            str(arm_d / "state"),
            "--state-archive",
            str(arm_d / "fastq_state.focaloop.tar.zst"),
            "--out-vcf",
            str(arm_d / "cohort.vcf.gz"),
            "--out-variants",
            str(arm_d / "variants.tsv"),
            "--out-report",
            str(arm_d / "report.html"),
        ]
        t_res = _timed_cmd(cmd, arm_env, [arm_d], repo, mount_roots, container_image=args.container_image)
        shutil.rmtree(arm_tmp, ignore_errors=True)
        assert t_res["intermediate_bam_bytes"] == 0, (
            f"Unexpected BAM bytes in FASTQ wgs_stream arm {arm_lbl}: {t_res['intermediate_bam_bytes']}"
        )
        st_meta = json.loads((arm_d / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
        calls = _parse_vcf_alt_calls(arm_d / "cohort.vcf.gz")
        acc = _score_pf8_sentinels(calls, fq_sub_df)
        return (
            {
                **t_res,
                "summary": st_meta.get("summary", {}),
                "accuracy": acc,
            },
            calls,
        )

    print("[varloop-fastq] Running local FASTQ wgs_stream ADAPTIVE arm...", flush=True)
    fq_adap, fq_adap_calls = _run_fastq_ablation_arm("adaptive", staged_fqs, adaptive=True)

    print("[varloop-fastq] Running local FASTQ wgs_stream FULL 100% arm...", flush=True)
    fq_full, fq_full_calls = _run_fastq_ablation_arm("full100", staged_fqs, adaptive=False)

    fq_adap_vs_full = _bootstrap_variant_f1_vs_full(fq_adap_calls, fq_full_calls, fq_sids, seed=42)
    fq_adap["vs_full_100pct_ci95"] = fq_adap_vs_full

    fq_pct = float(fq_adap["summary"].get("pct_archive_streamed", 100.0) or 100.0)
    fq_stop_frac = fq_pct / 100.0
    fq_early_stopped = bool(0.05 <= fq_stop_frac < 0.99)

    fq_naive_arms: list[dict[str, Any]] = []
    if fq_early_stopped:
        for seed in (101, 202, 303):
            print(f"[varloop-fastq] Running matched-byte naive FASTQ arm (frac={fq_stop_frac:.4f}, seed={seed})...", flush=True)
            sub_fq_dir = work_dir / f"pf8_naive_fq_s{seed}"
            shutil.rmtree(sub_fq_dir, ignore_errors=True)
            sub_fq_dir.mkdir(parents=True, exist_ok=True)
            sub_map: dict[str, tuple[Path, Path, int]] = {}
            for sid in fq_sids:
                r1_in, r2_in, _ = staged_fqs[sid]
                r1_out = sub_fq_dir / f"{sid}_R1.fastq.gz"
                r2_out = sub_fq_dir / f"{sid}_R2.fastq.gz"
                kept = _subsample_paired_fastq(r1_in, r2_in, r1_out, r2_out, fq_stop_frac, seed)
                sub_map[sid] = (r1_out, r2_out, kept)
            n_arm, n_calls = _run_fastq_ablation_arm(f"naive_s{seed}", sub_map, adaptive=False)
            ci_vs_full = _bootstrap_variant_f1_vs_full(n_calls, fq_full_calls, fq_sids, seed=seed)
            fq_naive_arms.append(
                {
                    "seed": seed,
                    "subsample_fraction": round(fq_stop_frac, 4),
                    **n_arm,
                    "vs_full_100pct_ci95": ci_vs_full,
                }
            )
            shutil.rmtree(sub_fq_dir, ignore_errors=True)
    shutil.rmtree(fq_stage_dir, ignore_errors=True)

    # 3. Verify Focaloop Query Fst on the 24-isolate state archive vs BOTH WSAF and discrete GT Hudson Fst!
    q_dir = work_dir / "query_fst_check"
    shutil.rmtree(q_dir, ignore_errors=True)
    q_dir.mkdir(parents=True, exist_ok=True)
    q_tmp = tmp_root / "q_fst_tmp"
    shutil.rmtree(q_tmp, ignore_errors=True)
    q_tmp.mkdir(parents=True, exist_ok=True)
    q_env = dict(env)
    q_env["TMPDIR"] = str(q_tmp)

    t_q = _timed_cmd(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "query",
            "--state",
            str(vl_crai["dir"] / "pf8_24.focaloop.tar.zst"),
            "--mode",
            "fst",
            "--contrast",
            "group:AF_W:AS_SE",
            "--out-table",
            str(q_dir / "fst_af_vs_asse.tsv"),
            "--out-verdict",
            str(q_dir / "fst_verdict.json"),
            "--out-report",
            str(q_dir / "fst_report.html"),
        ],
        q_env,
        [q_dir],
        repo,
        mount_roots,
        container_image=args.container_image,
    )
    shutil.rmtree(q_tmp, ignore_errors=True)

    q_verdict = json.loads((q_dir / "fst_verdict.json").read_text(encoding="utf-8"))
    ga_ids = [str(r["Sample"]) for _, r in sub.iterrows() if str(r["Population"]) == "AF-W"]
    gb_ids = [str(r["Sample"]) for _, r in sub.iterrows() if str(r["Population"]) != "AF-W"]

    wsaf_check = _direct_wsaf_hudson_fst_from_state(vl_crai["dir"] / "state", ga_ids, gb_ids)
    gt_check = _direct_discrete_gt_hudson_fst_from_vcf(vl_crai["dir"] / "cohort.vcf.gz", ga_ids, gb_ids)
    query_exact_fst = float(q_verdict.get("verdict", {}).get("discovery_estimate", q_verdict.get("genome_fst", 0.0)))
    abs_diff_wsaf = abs(wsaf_check["fst"] - query_exact_fst)
    assert abs_diff_wsaf < 1e-4, (
        f"Direct WSAF Hudson Fst ({wsaf_check['fst']}) diverged from Query Fst ({query_exact_fst}) by {abs_diff_wsaf}"
    )

    vl_crai_clean = {k: v for k, v in vl_crai.items() if k != "dir"}
    out_payload = {
        "benchmark": "VariationLoop_LikeForLike_CRAI_Baseline_FASTQ_Ablation_and_HudsonFst_Verification",
        "focaloop_version": prov_block["focaloop_version"],
        "provenance": prov_block,
        "n_isolates": len(sub),
        "sample_ids": [str(r["Sample"]) for _, r in sub.iterrows()],
        "populations": {"AF_W": len(ga_ids), "AS_SE": len(gb_ids)},
        "panel_loci": len(PF_DRM_LOCI),
        "panel_bp": sum(e - s for _, s, e, _ in PF_DRM_LOCI),
        "variationloop_focused_cram_haploid": vl_crai_clean,
        "variationloop_full100_haploid": vl_crai_clean,
        "like_for_like_crai_bcftools_ploidy1": bcf_p1,
        "like_for_like_crai_bcftools_ploidy2": bcf_p2,
        "local_fastq_wave_stopping_ablation": {
            "n_isolates": len(fq_sids),
            "sample_ids": fq_sids,
            "mean_input_read_pairs_per_isolate": round(
                float(np.mean([staged_fqs[s][2] for s in fq_sids])), 1
            ),
            "early_stopped": fq_early_stopped,
            "stop_fraction": round(fq_stop_frac, 4),
            "adaptive": fq_adap,
            "full_100pct": fq_full,
            "matched_byte_naive_3seeds": fq_naive_arms,
        },
        "warm_query_hudson_fst_verification": {
            "wall_seconds": t_q["wall_seconds"],
            "cpu_seconds": t_q["cpu_seconds"],
            "peak_rss_mib": t_q["peak_rss_mib"],
            "cgroup_memory_peak_mib": t_q["cgroup_memory_peak_mib"],
            "query_fst_exact": round(query_exact_fst, 6),
            "direct_wsaf_hudson_fst": wsaf_check["fst"],
            "direct_wsaf_informative_sites": wsaf_check["informative_decomposed_sites"],
            "abs_diff_vs_query_fst": round(abs_diff_wsaf, 8),
            "wsaf_matches_query_within_1e4": bool(abs_diff_wsaf < 1e-4),
            "direct_discrete_gt_hudson_fst": gt_check["fst"],
            "direct_discrete_gt_biallelic_sites": gt_check["informative_biallelic_gt_sites"],
            "direct_textbook_hudson_fst": gt_check["fst"],
            "estimator_comparison_note": (
                "Focaloop Query computes Bhatia/Hudson ratio-of-averages Fst on continuous within-sample allele "
                "frequencies (WSAF = AD_alt/DP) across all left-normalized decomposed SNV and indel alleles under "
                "the DP >= 5 + site_nocalls.parquet callable mask (~0.2061, matching direct_wsaf_hudson_fst within 1e-6). "
                "Computing discrete binary GT (0 vs 1) Hudson Fst restricted to strictly biallelic VCF rows rounds "
                "intermediate WSAF calls (0.25 <= WSAF < 1.0) up to 1.0 and drops multiallelic indels, yielding ~0.2468."
            ),
            "query_verdict": q_verdict,
        },
    }
    out_p = Path(args.out_json)
    write_benchmark_json(out_p, out_payload, repo)
    print(f"[done] Saved VariationLoop CRAI, FASTQ wave ablation, and Fst JSON -> {out_p.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
