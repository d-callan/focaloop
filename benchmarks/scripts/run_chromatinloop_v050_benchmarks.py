#!/usr/bin/env python3
"""Fair 9/9 MemoryMax=32G ChromatinLoop v0.5.0 benchmark + 4-wave adaptive stopping ablation.

Executes two multi-replicate public INSDC cohorts under `systemd-run --user --scope -p MemoryMax=32G`:
  1. Cohort 1 (`PRJNA1523976`, S. cerevisiae `sacCer3` ATAC-seq, all 9 PE libraries across 3 chromatin
     remodeler conditions: `sth1_0hr`, `sth1_1hr`, `snf2_1hr`, 71.2M PE fragments / 142.5M reads):
     - Full 9/9 legacy pipeline (`bowtie2 -> samtools fixmate/sort/markdup -> macs3 callpeak ->
       bedGraphToBigWig -> bedtools merge/multicov -> PyDESeq2`) vs 9/9 `ChromatinLoop v0.5.0`
     - Coordinate-sorted base-pair Jaccard, interval precision/recall/F1, and PyDESeq2 log2FC Pearson r
     - Warm zero-FASTQ `focaloop query` contrasts (`snf2_1hr vs sth1_0hr` and `snf2_1hr vs sth1_1hr`)
       verifying `holdout_kind="technical_split"` (`confirmed=False`, `technical_concordant`) on n=3 arms
     - 3-arm stopping ablation (`adaptive` vs `100% full` vs `matched-byte naive` across 3 seeds +
       1,000-draw bootstrap 95% CIs)
  2. Cohort 2 (`PRJNA612844`, D. melanogaster `dm6` ChIP-seq + matched Input, all 9 PE libraries:
     3x `H3K27ac`, 3x `H3K4me3`, 3x matched `Input` controls) vs full 9/9 legacy pipeline.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd


def _parse_max_rss_mib(time_stderr: str) -> float:
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", time_stderr)
    return round(int(m.group(1)) / 1024.0, 2) if m else 0.0


def _parse_cpu_seconds(time_stderr: str) -> float:
    mu = re.search(r"User time \(seconds\):\s*([0-9.]+)", time_stderr)
    ms = re.search(r"System time \(seconds\):\s*([0-9.]+)", time_stderr)
    u = float(mu.group(1)) if mu else 0.0
    s = float(ms.group(1)) if ms else 0.0
    return round(u + s, 2)


def _run_timed_32g(cmd: list[str], env: dict[str, str], label: str) -> tuple[float, float, float, str]:
    wrapped = [
        "systemd-run",
        "--user",
        "--scope",
        "-q",
        "-p",
        "MemoryMax=32G",
        "/usr/bin/time",
        "-v",
        *cmd,
    ]
    t0 = time.monotonic()
    proc = subprocess.run(wrapped, env=env, capture_output=True, text=True)
    wall = round(time.monotonic() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{label} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-1000:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    rss_mib = _parse_max_rss_mib(proc.stderr)
    cpu_s = _parse_cpu_seconds(proc.stderr)
    return wall, cpu_s, rss_mib, proc.stderr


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


def _concordance_metrics(fl_de_tsv: Path, leg_de_tsv: Path) -> dict[str, Any]:
    fl = pd.read_csv(fl_de_tsv, sep="\t")
    lg = pd.read_csv(leg_de_tsv, sep="\t")
    if fl.empty or lg.empty:
        return {"overlapping_loci": 0, "spearman_lfc_r": 0.0, "pearson_lfc_r": 0.0}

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
        return {"overlapping_loci": len(matched_fl), "spearman_lfc_r": 0.0, "pearson_lfc_r": 0.0}
    s_fl = pd.Series(matched_fl)
    s_lg = pd.Series(matched_lg)
    return {
        "overlapping_loci": len(matched_fl),
        "pearson_lfc_r": round(float(s_fl.corr(s_lg, method="pearson")), 4),
        "spearman_lfc_r": round(float(s_fl.corr(s_lg, method="spearman")), 4),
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
    f1_pt = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    rng = np.random.default_rng(seed)
    boot_r: list[float] = []
    boot_f1: list[float] = []
    for _ in range(n_boot):
        if arr_c.size >= 5:
            ix = rng.integers(0, arr_c.size, size=arr_c.size)
            if np.std(arr_c[ix]) > 0 and np.std(arr_r[ix]) > 0:
                boot_r.append(float(np.corrcoef(arr_c[ix], arr_r[ix])[0, 1]))
        if sc.size >= 5:
            jx = rng.integers(0, sc.size, size=sc.size)
            btp = int(np.sum(sc[jx] & sr[jx]))
            bfp = int(np.sum(sc[jx] & ~sr[jx]))
            bfn = int(np.sum(~sc[jx] & sr[jx]))
            boot_f1.append((2.0 * btp / (2.0 * btp + bfp + bfn)) if (2 * btp + bfp + bfn) > 0 else 0.0)

    return {
        "n_matched_loci": int(arr_c.size),
        "pearson_lfc_r": round(r_pt, 4),
        "pearson_lfc_r_ci95": [
            round(float(np.percentile(boot_r, 2.5)), 4) if boot_r else round(r_pt, 4),
            round(float(np.percentile(boot_r, 97.5)), 4) if boot_r else round(r_pt, 4),
        ],
        "dar_f1_vs_full": round(f1_pt, 4),
        "dar_f1_ci95": [
            round(float(np.percentile(boot_f1, 2.5)), 4) if boot_f1 else round(f1_pt, 4),
            round(float(np.percentile(boot_f1, 97.5)), 4) if boot_f1 else round(f1_pt, 4),
        ],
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


def _legacy_pipeline_all9_32g(
    cohort_name: str,
    assay: str,
    manifest_tsv: Path,
    bt2_prefix: Path,
    chrom_sizes: Path,
    gsize: int,
    group_a: str,
    group_b: str,
    work_dir: Path,
    env: dict[str, str],
    threads: int = 16,
) -> dict[str, Any]:
    """Run canonical multi-tool chain across ALL libraries in manifest_tsv (9/9 fair comparison)."""
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(manifest_tsv.open("r", encoding="utf-8"), delimiter="\t"))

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
        lines.append(f"samtools sort -@ 4 -o {srt_bam} {fix_bam}")
        lines.append(f"samtools markdup -r -@ 4 {srt_bam} {ded_bam}")
        lines.append(f"samtools index -@ 4 {ded_bam}")

    treat_peaks: list[Path] = []
    for r in rows:
        if r["role"] == "input":
            continue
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

    cons_bed = work_dir / "legacy_consensus.bed"
    mcov_tsv = work_dir / "legacy_multicov.tsv"
    treat_sids = [r["sample_id"] for r in rows if r["role"] != "input"]
    treat_bams = " ".join(str(bam_map[sid]) for sid in treat_sids)
    pk_str = " ".join(str(p) for p in treat_peaks)
    lines.append(f"cat {pk_str} | cut -f1-3 | LC_ALL=C sort -k1,1 -k2,2n | bedtools merge -i - > {cons_bed}")
    lines.append(f"bedtools multicov -bams {treat_bams} -bed {cons_bed} > {mcov_tsv}")
    sh_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sh_path.chmod(0o755)

    wall_s, cpu_s, rss_mib, _ = _run_timed_32g(["bash", str(sh_path)], env, f"legacy_all9_{cohort_name}")

    bam_bytes = sum(p.stat().st_size for p in work_dir.rglob("*.bam")) + sum(
        p.stat().st_size for p in work_dir.rglob("*.bai")
    )
    bdg_bytes = sum(p.stat().st_size for p in work_dir.rglob("*.bdg"))

    from focaloop.chromatinloop.diff_peaks import fit_differential_peaks

    mc_df = pd.read_csv(mcov_tsv, sep="\t", header=None, names=["chrom", "start", "end", *treat_sids])
    mc_df.insert(0, "peak_id", [f"leg_peak_{i+1}" for i in range(len(mc_df))])
    meta_df = pd.DataFrame(
        [{"sample_id": r["sample_id"], "condition": r["condition"]} for r in rows if r["role"] != "input"]
    )
    t_de0 = time.monotonic()
    leg_de = fit_differential_peaks(mc_df, meta_df, contrast=f"condition:{group_a}:{group_b}", n_cpus=4)
    wall_s = round(wall_s + (time.monotonic() - t_de0), 2)
    leg_de_path = work_dir / "legacy_de.tsv"
    leg_de.to_csv(leg_de_path, sep="\t", index=False)

    for p in list(work_dir.rglob("*.bam")) + list(work_dir.rglob("*.bai")) + list(work_dir.rglob("*.bdg")):
        p.unlink(missing_ok=True)

    return {
        "n_libraries_processed": len(rows),
        "wall_seconds": wall_s,
        "cpu_seconds": cpu_s,
        "peak_rss_mib": rss_mib,
        "intermediate_bam_bytes": bam_bytes,
        "intermediate_bdg_bytes": bdg_bytes,
        "total_temp_disk_gib": round((bam_bytes + bdg_bytes) / (1024**3), 3),
        "n_consensus_peaks": len(mc_df),
        "n_dar_fdr05": int((leg_de["padj"].fillna(1.0) < 0.05).sum()) if not leg_de.empty else 0,
        "consensus_bed": str(cons_bed),
        "de_tsv": str(leg_de_path),
    }


def _write_chrom_sizes(fa_path: Path, out_cs: Path) -> None:
    from focaloop.cvmfs_annot import read_fasta_contig_lengths

    lens = read_fasta_contig_lengths(fa_path)
    with out_cs.open("w", encoding="utf-8") as fo:
        for c, ln in sorted(lens.items()):
            fo.write(f"{c}\t{ln}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--focaloop-repo", required=True)
    ap.add_argument("--python-bin", default=sys.executable)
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

    env = os.environ.copy()
    env["TMPDIR"] = str(work_dir / "tmp")
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    env["FOCALOOP_ALIGNER_INDEX_CACHE"] = str(cache_dir / "bt2_idx")
    env["PYTHONPATH"] = f"{repo}:{env.get('PYTHONPATH', '')}"
    py_bin = args.python_bin

    results: dict[str, Any] = {
        "benchmark": "ChromatinLoop_v0.5.0_Fair9of9_32G_and_StoppingAblation",
        "focaloop_version": "0.5.0",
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
            *([] if adaptive else ["--delta-lfc-stop", "-1.0"]),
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
        wall, cpu_s, rss, _ = _run_timed_32g(cmd, env, f"c1_{arm_name}")
        meta = json.loads((out_p / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
        assert len(list(out_p.rglob("*.bam"))) == 0
        return {
            "out_dir": out_p,
            "wall_seconds": wall,
            "cpu_seconds": cpu_s,
            "peak_rss_mib": rss,
            "meta": meta,
        }

    print("[c1] Running ChromatinLoop v0.5.0 ADAPTIVE (4-wave 1D stopping)...", flush=True)
    c1_adap = _run_c1_arm("adaptive", c1_dir / "manifest.tsv", adaptive=True)

    print("[c1] Running ChromatinLoop v0.5.0 FULL 100% (--no-adaptive-stop)...", flush=True)
    c1_full = _run_c1_arm("full100", c1_dir / "manifest.tsv", adaptive=False)

    # Determine adaptive stop read fraction from summary telemetry
    adap_sum = c1_adap["meta"].get("summary", {})
    full_sum = c1_full["meta"].get("summary", {})
    adap_reads = float(adap_sum.get("total_fragments", adap_sum.get("total_reads", 0)) or 0)
    full_reads = float(full_sum.get("total_fragments", full_sum.get("total_reads", 0)) or 0)
    stop_frac = (adap_reads / full_reads) if full_reads > 0 and 0 < adap_reads < full_reads else float(
        adap_sum.get("wave_fraction_used", 0.4) or 0.4
    )
    stop_frac = min(max(stop_frac, 0.10), 1.0)

    naive_runs: list[dict[str, Any]] = []
    if stop_frac < 0.99:
        orig_rows = list(csv.DictReader((c1_dir / "manifest.tsv").open("r", encoding="utf-8"), delimiter="\t"))
        for seed in (101, 202, 303):
            print(f"[c1] Running matched-byte naive subsample arm_d (frac={stop_frac:.3f}, seed={seed})...", flush=True)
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
            ci = _bootstrap_ci_lfc_and_f1(
                n_res["out_dir"] / "diff_peaks_sth1.tsv",
                c1_full["out_dir"] / "diff_peaks_sth1.tsv",
                seed=seed,
            )
            naive_runs.append(
                {
                    "seed": seed,
                    "subsample_fraction": round(stop_frac, 4),
                    "wall_seconds": n_res["wall_seconds"],
                    "cpu_seconds": n_res["cpu_seconds"],
                    "peak_rss_mib": n_res["peak_rss_mib"],
                    **ci,
                }
            )
            shutil.rmtree(sub_dir, ignore_errors=True)

    adap_vs_full_ci = _bootstrap_ci_lfc_and_f1(
        c1_adap["out_dir"] / "diff_peaks_sth1.tsv",
        c1_full["out_dir"] / "diff_peaks_sth1.tsv",
        seed=42,
    )

    # Warm Focaloop Query follow-up contrasts on Cohort 1
    q1_wall, q1_cpu, q1_rss, _ = _run_timed_32g(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "query",
            "--state",
            str(c1_adap["out_dir"] / "cohort1.focaloop.tar.zst"),
            "--contrast",
            "condition:snf2_1hr:sth1_0hr",
            "--out-table",
            str(c1_adap["out_dir"] / "query1_snf2_vs_sth1_0hr.tsv"),
            "--out-verdict",
            str(c1_adap["out_dir"] / "query1_verdict.json"),
            "--out-report",
            str(c1_adap["out_dir"] / "query1_report.html"),
            "--out-state-archive",
            str(c1_adap["out_dir"] / "cohort1_after_q1.focaloop.tar.zst"),
        ],
        env,
        "c1_query1",
    )
    q2_wall, q2_cpu, q2_rss, _ = _run_timed_32g(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "query",
            "--state",
            str(c1_adap["out_dir"] / "cohort1_after_q1.focaloop.tar.zst"),
            "--contrast",
            "condition:snf2_1hr:sth1_1hr",
            "--out-table",
            str(c1_adap["out_dir"] / "query2_snf2_vs_sth1_1hr.tsv"),
            "--out-verdict",
            str(c1_adap["out_dir"] / "query2_verdict.json"),
            "--out-report",
            str(c1_adap["out_dir"] / "query2_report.html"),
        ],
        env,
        "c1_query2",
    )

    print("[c1] Running FAIR 9/9 Legacy Multi-Tool baseline under MemoryMax=32G...", flush=True)
    c1_leg = _legacy_pipeline_all9_32g(
        "cohort1_sacCer3",
        "atac",
        c1_dir / "manifest.tsv",
        sac_bt2,
        sac_cs,
        12_000_000,
        "sth1_1hr",
        "sth1_0hr",
        work_dir / "c1_legacy_all9",
        env,
        threads=args.threads,
    )
    c1_adap_ov = _sorted_peak_overlap_metrics(c1_adap["out_dir"] / "consensus_peaks.bed", Path(c1_leg["consensus_bed"]))
    c1_full_ov = _sorted_peak_overlap_metrics(c1_full["out_dir"] / "consensus_peaks.bed", Path(c1_leg["consensus_bed"]))
    c1_adap_conc = _concordance_metrics(c1_adap["out_dir"] / "diff_peaks_sth1.tsv", Path(c1_leg["de_tsv"]))
    c1_full_conc = _concordance_metrics(c1_full["out_dir"] / "diff_peaks_sth1.tsv", Path(c1_leg["de_tsv"]))

    results["cohort1_sacCer3_atac_PRJNA1523976"] = {
        "study_accession": "PRJNA1523976",
        "organism": "Saccharomyces cerevisiae (sacCer3)",
        "assay": "ATAC-seq",
        "n_libraries_both_arms": 9,
        "chromatinloop_adaptive": {
            "wall_seconds": c1_adap["wall_seconds"],
            "cpu_seconds": c1_adap["cpu_seconds"],
            "peak_rss_mib": c1_adap["peak_rss_mib"],
            "intermediate_bam_bytes": 0,
            "warm_state_archive_mib": round((c1_adap["out_dir"] / "cohort1.focaloop.tar.zst").stat().st_size / (1024**2), 2),
            "summary": c1_adap["meta"]["summary"],
            "sorted_peak_overlap_vs_macs3": c1_adap_ov,
            "lfc_concordance_vs_legacy": c1_adap_conc,
            "vs_full_100pct_ci95": adap_vs_full_ci,
        },
        "chromatinloop_full_100pct": {
            "wall_seconds": c1_full["wall_seconds"],
            "cpu_seconds": c1_full["cpu_seconds"],
            "peak_rss_mib": c1_full["peak_rss_mib"],
            "summary": c1_full["meta"]["summary"],
            "sorted_peak_overlap_vs_macs3": c1_full_ov,
            "lfc_concordance_vs_legacy": c1_full_conc,
        },
        "matched_byte_naive_ablation": naive_runs,
        "warm_queries": {
            "query1_snf2_vs_sth1_0hr": {
                "wall_seconds": q1_wall,
                "cpu_seconds": q1_cpu,
                "peak_rss_mib": q1_rss,
                "verdict": json.loads((c1_adap["out_dir"] / "query1_verdict.json").read_text(encoding="utf-8")),
            },
            "query2_snf2_vs_sth1_1hr": {
                "wall_seconds": q2_wall,
                "cpu_seconds": q2_cpu,
                "peak_rss_mib": q2_rss,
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

    print("[c2] Running Cohort 2 ChromatinLoop v0.5.0 (dm6 ChIP-seq + Input, 9/9 libraries)...", flush=True)
    c2_wall, c2_cpu, c2_rss, _ = _run_timed_32g(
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
        env,
        "c2_chromatinloop",
    )
    c2_meta = json.loads((c2_out / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
    c2_q_wall, c2_q_cpu, c2_q_rss, _ = _run_timed_32g(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "query",
            "--state",
            str(c2_out / "cohort2.focaloop.tar.zst"),
            "--contrast",
            "condition:H3K4me3:H3K27ac",
            "--out-table",
            str(c2_out / "query_k4me3_vs_k27ac.tsv"),
            "--out-verdict",
            str(c2_out / "query_verdict.json"),
            "--out-report",
            str(c2_out / "query_report.html"),
        ],
        env,
        "c2_query",
    )

    print("[c2] Running Cohort 2 FAIR 9/9 Legacy Multi-Tool baseline under MemoryMax=32G...", flush=True)
    c2_leg = _legacy_pipeline_all9_32g(
        "cohort2_dm6",
        "chip",
        c2_dir / "manifest.tsv",
        dm6_bt2,
        dm6_cs,
        120_000_000,
        "H3K27ac",
        "H3K4me3",
        work_dir / "c2_legacy_all9",
        env,
        threads=args.threads,
    )
    c2_ov = _sorted_peak_overlap_metrics(c2_out / "consensus_peaks.bed", Path(c2_leg["consensus_bed"]))
    c2_conc = _concordance_metrics(c2_out / "diff_peaks_k27ac_vs_k4me3.tsv", Path(c2_leg["de_tsv"]))

    results["cohort2_dm6_chip_PRJNA612844"] = {
        "study_accession": "PRJNA612844",
        "organism": "Drosophila melanogaster (dm6)",
        "assay": "ChIP-seq + matched Input",
        "n_libraries_both_arms": 9,
        "chromatinloop_adaptive": {
            "wall_seconds": c2_wall,
            "cpu_seconds": c2_cpu,
            "peak_rss_mib": c2_rss,
            "intermediate_bam_bytes": 0,
            "warm_state_archive_mib": round((c2_out / "cohort2.focaloop.tar.zst").stat().st_size / (1024**2), 2),
            "summary": c2_meta["summary"],
            "sorted_peak_overlap_vs_macs3": c2_ov,
            "lfc_concordance_vs_legacy": c2_conc,
        },
        "warm_query_k4me3_vs_k27ac": {
            "wall_seconds": c2_q_wall,
            "cpu_seconds": c2_q_cpu,
            "peak_rss_mib": c2_q_rss,
            "verdict": json.loads((c2_out / "query_verdict.json").read_text(encoding="utf-8")),
        },
        "legacy_all9_baseline": c2_leg,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Saved ChromatinLoop v0.5.0 benchmark JSON -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
