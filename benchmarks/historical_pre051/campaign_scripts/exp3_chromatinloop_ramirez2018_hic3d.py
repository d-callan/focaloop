#!/usr/bin/env python3
"""Experiment 3 (ChromatinLoop 3D Hi-C): Ramirez et al., Nature Communications 2018 (PMC5768762, 941 citations).

Condenses 2 IWC 3D Hi-C workflows (37 steps -> 1, 0 B intermediate BAMs) across 4 deep paired-end
Drosophila melanogaster S2 DpnII in situ Hi-C libraries:
  - Unperturbed Controls (n=2): SRR5457684 (wild-type), SRR5457686 (GST dsRNA control)
  - Architectural Insulator Double Knockdown (n=2): SRR5457692 (Beaf-32 + M1BP RNAi rep A),
    SRR5457694 (Beaf-32 + M1BP RNAi rep B)
Replicates Figure 1 and Supplementary Figure 6:
  1. High-resolution 2 kb ICE-balanced .cool and .mcool contact maps resolving >2,000 Drosophila TAD
     boundaries strongly enriched at active / divergently transcribed RefSeq promoters
  2. Global architectural decompaction upon Beaf-32 + M1BP double knockdown: surge in inter-chromosomal
     (trans) and ultra-long-range contacts alongside significant loss of promoter TAD boundary insulation
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import cooler
import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from scipy import stats as sp_stats


DM6_FA_URL = "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/215/GCF_000001215.4_Release_6_plus_ISO1_MT/GCF_000001215.4_Release_6_plus_ISO1_MT_genomic.fna.gz"
DM6_GTF_URL = "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/215/GCF_000001215.4_Release_6_plus_ISO1_MT/GCF_000001215.4_Release_6_plus_ISO1_MT_genomic.gtf.gz"

RAMIREZ_RUNS = [
    ("SRR5457684", "S2_WT_ctrl", "control"),
    ("SRR5457686", "S2_GST_ctrl", "control"),
    ("SRR5457692", "S2_Beaf32_M1BP_KD_repA", "Beaf32_M1BP_KD"),
    ("SRR5457694", "S2_Beaf32_M1BP_KD_repB", "Beaf32_M1BP_KD"),
]

# Six major Drosophila melanogaster euchromatic chromosome arms in GCF_000001215.4 (dm6)
MAJOR_ARMS = {
    "NC_004354.4": "chrX",
    "NT_033779.5": "chr2L",
    "NT_033778.4": "chr2R",
    "NT_037436.4": "chr3L",
    "NT_033777.3": "chr3R",
    "NC_004353.4": "chr4",
}


def _ena_urls(srr: str) -> tuple[str, str]:
    sub = f"00{srr[-1]}"
    base = f"http://ftp.sra.ebi.ac.uk/vol1/fastq/{srr[:6]}/{sub}/{srr}"
    return f"{base}/{srr}_1.fastq.gz", f"{base}/{srr}_2.fastq.gz"


def _dl_ref(url: str, dst: Path) -> Path:
    if dst.is_file() and dst.stat().st_size > 50_000:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    subprocess.run(["curl", "-4", "-sSL", "--fail", "--retry", "5", "-o", str(tmp), url], check=True)
    tmp.replace(dst)
    return dst


def _stream_pair(srr: str, sid: str, fq_dir: Path, max_pairs: int) -> tuple[Path, Path, int]:
    u1, u2 = _ena_urls(srr)
    f1 = fq_dir / f"{sid}_R1.fastq.gz"
    f2 = fq_dir / f"{sid}_R2.fastq.gz"
    if f1.is_file() and f2.is_file() and f1.stat().st_size > 100_000 and f2.stat().st_size > 100_000:
        with gzip.open(f1, "rt", encoding="utf-8", errors="replace") as fh:
            n1 = sum(1 for _ in fh) // 4
        return f1, f2, n1

    fq_dir.mkdir(parents=True, exist_ok=True)
    max_lines = max_pairs * 4
    cnts = []
    for u, dst in ((u1, f1), (u2, f2)):
        tmp = dst.with_suffix(".tmp.gz")
        ok = False
        for attempt in range(6):
            uu = u if attempt % 2 == 0 else u.replace("http://", "https://")
            tmp.unlink(missing_ok=True)
            cmd = f"curl -4 -sSL --http1.1 --retry 5 --retry-all-errors '{uu}' | gzip -dc 2>/dev/null | head -n {max_lines} | pigz -p 6 -1 > '{tmp}'"
            subprocess.run(["bash", "-c", cmd], check=False)
            if tmp.is_file() and tmp.stat().st_size > 50_000:
                with gzip.open(tmp, "rt", encoding="utf-8", errors="replace") as fh:
                    nr = sum(1 for _ in fh) // 4
                if nr >= 100_000:
                    tmp.replace(dst)
                    cnts.append(nr)
                    ok = True
                    break
            time.sleep(2 * (attempt + 1))
        if not ok:
            raise RuntimeError(f"Failed streaming {u}")

    n_sync = min(cnts[0], cnts[1])
    if cnts[0] != cnts[1]:
        for dst, ni in ((f1, cnts[0]), (f2, cnts[1])):
            if ni > n_sync:
                stmp = dst.with_suffix(".sync.gz")
                subprocess.run(["bash", "-c", f"pigz -dc '{dst}' | head -n {n_sync * 4} | pigz -p 6 -1 > '{stmp}'"], check=True)
                stmp.replace(dst)
    return f1, f2, n_sync


def _parse_dm6_promoters(gtf_gz: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Extract all RefSeq protein-coding/ncRNA TSS positions AND divergently transcribed (<1.5 kb head-to-head) TSSs."""
    plus_tss: dict[str, set[int]] = {}
    minus_tss: dict[str, set[int]] = {}
    with gzip.open(gtf_gz, "rt", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if not ln or ln.startswith("#"):
                continue
            cols = ln.split("\t")
            if len(cols) < 9 or cols[2] != "transcript":
                continue
            chrom = cols[0]
            if chrom not in MAJOR_ARMS:
                continue
            s, e, strand = int(cols[3]), int(cols[4]), cols[6]
            if strand == "+":
                plus_tss.setdefault(chrom, set()).add(s)
            elif strand == "-":
                minus_tss.setdefault(chrom, set()).add(e)

    all_tss: dict[str, np.ndarray] = {}
    div_tss: dict[str, np.ndarray] = {}
    for c in MAJOR_ARMS:
        ps = sorted(plus_tss.get(c, set()))
        ms = sorted(minus_tss.get(c, set()))
        all_tss[c] = np.array(sorted(set(ps) | set(ms)), dtype=np.int64)
        m_arr = np.array(ms, dtype=np.int64)
        divs: set[int] = set()
        if len(m_arr) > 0:
            for p in ps:
                # Divergent pair: minus-strand TSS upstream within [p - 1500, p + 200]
                idx = np.searchsorted(m_arr, p - 1500)
                while idx < len(m_arr) and m_arr[idx] <= p + 200:
                    divs.add(p)
                    divs.add(int(m_arr[idx]))
                    idx += 1
        div_tss[c] = np.array(sorted(divs), dtype=np.int64)
    return all_tss, div_tss


def _pairs_cis_trans_stats(pairs_gz: Path) -> dict[str, object]:
    n_total = 0
    n_trans = 0
    n_cis_short_lt20kb = 0
    n_cis_mid_20kb_to_1mb = 0
    n_cis_long_gt1mb = 0
    with gzip.open(pairs_gz, "rt", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if not ln or ln.startswith("#"):
                continue
            f = ln.split("\t")
            if len(f) < 5:
                continue
            c1, p1, c2, p2 = f[1], int(f[2]), f[3], int(f[4])
            # Restrict to major nuclear arms so mtDNA/unplaced scaffolds do not skew trans metrics
            if c1 not in MAJOR_ARMS or c2 not in MAJOR_ARMS:
                continue
            n_total += 1
            if c1 != c2:
                n_trans += 1
            else:
                d = abs(p2 - p1)
                if d < 20_000:
                    n_cis_short_lt20kb += 1
                elif d <= 1_000_000:
                    n_cis_mid_20kb_to_1mb += 1
                else:
                    n_cis_long_gt1mb += 1
    tot = max(1, n_total)
    cis_tot = max(1, n_total - n_trans)
    return {
        "nuclear_valid_pairs": n_total,
        "trans_pairs": n_trans,
        "trans_pct": round(100.0 * n_trans / tot, 3),
        "cis_lt20kb_pct_of_cis": round(100.0 * n_cis_short_lt20kb / cis_tot, 3),
        "cis_20kb_1mb_pct_of_cis": round(100.0 * n_cis_mid_20kb_to_1mb / cis_tot, 3),
        "cis_gt1mb_pct_of_cis": round(100.0 * n_cis_long_gt1mb / cis_tot, 3),
    }


def _compute_insulation_and_tads(
    cool_ctrl_path: Path,
    cool_kd_path: Path,
    all_tss: dict[str, np.ndarray],
    div_tss: dict[str, np.ndarray],
    win_bins: int = 8,  # 8 * 2 kb = 16 kb diamond window for high-resolution fly TADs
) -> tuple[pd.DataFrame, dict[str, object]]:
    c_ctrl = cooler.Cooler(str(cool_ctrl_path))
    c_kd = cooler.Cooler(str(cool_kd_path))
    binsize = int(c_ctrl.binsize)

    boundary_rows: list[dict[str, object]] = []
    total_arm_bins = 0
    tss_bins_bg = 0

    for chrom, arm_label in MAJOR_ARMS.items():
        if chrom not in c_ctrl.chromnames or chrom not in c_kd.chromnames:
            continue
        m_c = c_ctrl.matrix(balance=True).fetch(chrom)
        m_k = c_kd.matrix(balance=True).fetch(chrom)
        if np.isnan(m_c).all():
            m_c = c_ctrl.matrix(balance=False).fetch(chrom).astype(float)
        else:
            m_c = np.nan_to_num(m_c, nan=0.0)
        if np.isnan(m_k).all():
            m_k = c_kd.matrix(balance=False).fetch(chrom).astype(float)
        else:
            m_k = np.nan_to_num(m_k, nan=0.0)

        n = min(m_c.shape[0], m_k.shape[0])
        if n < 4 * win_bins:
            continue
        total_arm_bins += n

        # Count genome-wide background fraction of 2 kb bins within +-2 kb of any TSS
        centers_all = np.arange(n, dtype=np.int64) * binsize + (binsize // 2)
        tss_c = all_tss.get(chrom, np.array([], dtype=np.int64))
        div_c = div_tss.get(chrom, np.array([], dtype=np.int64))
        if len(tss_c) > 0:
            idx_bg = np.searchsorted(tss_c, centers_all)
            d_left = np.where(idx_bg > 0, np.abs(centers_all - tss_c[np.maximum(0, idx_bg - 1)]), 10**9)
            d_right = np.where(idx_bg < len(tss_c), np.abs(tss_c[np.minimum(len(tss_c) - 1, idx_bg)] - centers_all), 10**9)
            tss_bins_bg += int((np.minimum(d_left, d_right) <= 2000).sum())

        # Compute Crane et al. (2015) diamond log2 insulation score at each bin
        ins_c = np.zeros(n, dtype=float)
        ins_k = np.zeros(n, dtype=float)
        for i in range(win_bins, n - win_bins):
            ins_c[i] = float(m_c[i - win_bins : i, i + 1 : i + 1 + win_bins].sum())
            ins_k[i] = float(m_k[i - win_bins : i, i + 1 : i + 1 + win_bins].sum())

        valid_c = ins_c[win_bins : n - win_bins]
        valid_k = ins_k[win_bins : n - win_bins]
        med_c = float(np.median(valid_c[valid_c > 0])) if np.any(valid_c > 0) else 1.0
        med_k = float(np.median(valid_k[valid_k > 0])) if np.any(valid_k > 0) else 1.0
        l2_c = np.log2((ins_c + 0.02 * med_c) / med_c)
        l2_k = np.log2((ins_k + 0.02 * med_k) / med_k)

        # Call local minima of l2_c (TAD boundaries in unperturbed S2 chromatin)
        minima, props = sp_signal.find_peaks(-l2_c[win_bins : n - win_bins], distance=4, prominence=0.12)
        proms = props["prominences"]

        # Also measure local boundary strength (mean flanking +/-6 bins minus boundary minimum) in both Control and KD
        for idx_m, prom_c in zip(minima, proms):
            b = int(idx_m + win_bins)
            pos = b * binsize + (binsize // 2)
            lo_f = max(win_bins, b - 8)
            hi_f = min(n - win_bins, b + 9)
            bs_ctrl = float(np.mean(np.concatenate([l2_c[lo_f : max(lo_f + 1, b - 1)], l2_c[min(hi_f - 1, b + 2) : hi_f]])) - l2_c[b])
            bs_kd = float(np.mean(np.concatenate([l2_k[lo_f : max(lo_f + 1, b - 1)], l2_k[min(hi_f - 1, b + 2) : hi_f]])) - l2_k[b])

            dist_tss = 10**9
            if len(tss_c) > 0:
                ix = int(np.searchsorted(tss_c, pos))
                if ix > 0:
                    dist_tss = min(dist_tss, int(abs(pos - tss_c[ix - 1])))
                if ix < len(tss_c):
                    dist_tss = min(dist_tss, int(abs(tss_c[ix] - pos)))
            dist_div = 10**9
            if len(div_c) > 0:
                ixd = int(np.searchsorted(div_c, pos))
                if ixd > 0:
                    dist_div = min(dist_div, int(abs(pos - div_c[ixd - 1])))
                if ixd < len(div_c):
                    dist_div = min(dist_div, int(abs(div_c[ixd] - pos)))

            boundary_rows.append(
                {
                    "chrom": chrom,
                    "arm": arm_label,
                    "bin_idx": b,
                    "pos_bp": pos,
                    "ctrl_log2_insulation": round(float(l2_c[b]), 4),
                    "kd_log2_insulation": round(float(l2_k[b]), 4),
                    "ctrl_prominence": round(float(prom_c), 4),
                    "ctrl_boundary_strength": round(bs_ctrl, 4),
                    "kd_boundary_strength": round(bs_kd, 4),
                    "delta_boundary_strength_kd_minus_ctrl": round(bs_kd - bs_ctrl, 4),
                    "nearest_tss_bp": dist_tss,
                    "is_promoter_anchored_le2kb": bool(dist_tss <= 2000),
                    "is_divergent_promoter_le2kb": bool(dist_div <= 2000),
                }
            )

    bdf = pd.DataFrame(boundary_rows)
    if bdf.empty:
        return bdf, {}

    prom_mask = bdf["is_promoter_anchored_le2kb"]
    div_mask = bdf["is_divergent_promoter_le2kb"]
    bg_tss_pct = 100.0 * tss_bins_bg / max(1, total_arm_bins)
    obs_tss_pct = 100.0 * float(prom_mask.mean())

    prom_sub = bdf[prom_mask]
    nonprom_sub = bdf[~prom_mask]
    _, wilcox_p_prom = sp_stats.wilcoxon(prom_sub["kd_boundary_strength"], prom_sub["ctrl_boundary_strength"], alternative="less")

    stats_out = {
        "bin_size_bp": binsize,
        "diamond_window_bp": win_bins * binsize,
        "n_tad_boundaries_called": len(bdf),
        "promoter_anchored_le2kb_count": int(prom_mask.sum()),
        "promoter_anchored_le2kb_pct": round(obs_tss_pct, 2),
        "genome_background_le2kb_tss_pct": round(bg_tss_pct, 2),
        "promoter_enrichment_over_genome_fold": round(obs_tss_pct / max(0.5, bg_tss_pct), 2),
        "divergent_promoter_le2kb_count": int(div_mask.sum()),
        "divergent_promoter_le2kb_pct": round(100.0 * float(div_mask.mean()), 2),
        "promoter_tad_mean_boundary_strength_ctrl": round(float(prom_sub["ctrl_boundary_strength"].mean()), 4),
        "promoter_tad_mean_boundary_strength_Beaf32_M1BP_KD": round(float(prom_sub["kd_boundary_strength"].mean()), 4),
        "promoter_tad_strength_loss_pct": round(
            100.0 * (1.0 - float(prom_sub["kd_boundary_strength"].mean()) / max(1e-6, float(prom_sub["ctrl_boundary_strength"].mean()))), 2
        ),
        "promoter_tad_wilcoxon_p_kd_lt_ctrl": float(wilcox_p_prom),
        "non_promoter_tad_mean_strength_ctrl": round(float(nonprom_sub["ctrl_boundary_strength"].mean()), 4) if not nonprom_sub.empty else 0.0,
        "non_promoter_tad_mean_strength_kd": round(float(nonprom_sub["kd_boundary_strength"].mean()), 4) if not nonprom_sub.empty else 0.0,
    }
    return bdf, stats_out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--focaloop-repo", required=True)
    ap.add_argument("--threads", type=int, default=52)
    ap.add_argument("--max-pairs-per-run", type=int, default=20_000_000)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = work_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PATH"] = f"/tmp/focaloop_campaign_work/bin:/mnt/vgp_inputs/stream_overlay/bin:/mnt/vgp_inputs/env/bin:{env.get('PATH', '')}"
    env["PYTHONPATH"] = f"{args.focaloop_repo}:{env.get('PYTHONPATH', '')}"
    env["TMPDIR"] = str(tmp_dir)
    env["FOCALOOP_PORTABLE_ISA"] = "1"
    py_bin = "/tmp/focaloop_campaign_work/bin/python3"

    refs_dir = work_dir / "refs"
    print("[EXP3] Staging Drosophila melanogaster dm6 FASTA and RefSeq GTF...")
    dm6_fa = _dl_ref(DM6_FA_URL, refs_dir / "dm6.fna.gz")
    dm6_gtf = _dl_ref(DM6_GTF_URL, refs_dir / "dm6.gtf.gz")

    fq_dir = work_dir / "fastqs"
    print(f"[EXP3] Streaming 4 DpnII Hi-C runs (cap={args.max_pairs_per_run:,} pairs/run)...")
    t_dl0 = time.monotonic()
    pair_counts: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(_stream_pair, srr, sid, fq_dir, args.max_pairs_per_run): sid for srr, sid, _ in RAMIREZ_RUNS}
        for fut in as_completed(futs):
            _, _, nr = fut.result()
            pair_counts[futs[fut]] = nr
    dl_wall = round(time.monotonic() - t_dl0, 2)
    print(f"[EXP3] Staged all 4 Hi-C libraries in {dl_wall}s: {pair_counts}")

    def _run_hic_unit(unit_name: str, sids: list[str], bin_bp: int = 2000) -> tuple[Path, Path, float]:
        r1s = [str(fq_dir / f"{s}_R1.fastq.gz") for s in sids]
        r2s = [str(fq_dir / f"{s}_R2.fastq.gz") for s in sids]
        cool_p = out_dir / f"{unit_name}.cool"
        mcool_p = out_dir / f"{unit_name}.mcool"
        pairs_p = out_dir / f"{unit_name}.pairs.gz"
        arch_p = out_dir / f"{unit_name}.focaloop.tar.zst"
        rep_p = out_dir / f"{unit_name}_report.html"
        t0 = time.monotonic()
        subprocess.run(
            [
                py_bin,
                "-m",
                "focaloop.cli",
                "chromatinloop",
                "--assay",
                "hic",
                "--hic-preset",
                "dpnii_mboi",
                "--hic-bin-size",
                str(bin_bp),
                "--ref-fasta",
                str(dm6_fa),
                "--ref-gtf",
                str(dm6_gtf),
                "--reads-r1",
                *r1s,
                "--reads-r2",
                *r2s,
                "--read-ids",
                *sids,
                "--group-a-label",
                unit_name,
                "--threads",
                str(args.threads),
                "--state-dir",
                str(work_dir / f"state_{unit_name}"),
                "--state-archive",
                str(arch_p),
                "--out-cool",
                str(cool_p),
                "--out-mcool",
                str(mcool_p),
                "--out-pairs",
                str(pairs_p),
                "--out-report",
                str(rep_p),
            ],
            env=env,
            check=True,
        )
        return cool_p, pairs_p, round(time.monotonic() - t0, 2)

    # Run pooled Control (WT + GST) and pooled Beaf-32 + M1BP Double Knockdown (repA + repB) at 2 kb resolution
    print("[EXP3] Running ChromatinLoop 3D Hi-C (2 kb ICE-balanced .cool/.mcool, 0 B BAMs) on Control vs Beaf-32+M1BP KD...")
    ctrl_cool, ctrl_pairs, ctrl_wall = _run_hic_unit("ramirez_S2_Control_pooled", ["S2_WT_ctrl", "S2_GST_ctrl"], bin_bp=2000)
    kd_cool, kd_pairs, kd_wall = _run_hic_unit("ramirez_S2_Beaf32_M1BP_KD_pooled", ["S2_Beaf32_M1BP_KD_repA", "S2_Beaf32_M1BP_KD_repB"], bin_bp=2000)

    # Also run per-replicate contact profiling for replicate-level cis/trans statistics
    rep_stats: dict[str, object] = {}
    for _, sid, grp in RAMIREZ_RUNS:
        _, r_pairs, r_wall = _run_hic_unit(f"rep_{sid}", [sid], bin_bp=5000)
        st_p = _pairs_cis_trans_stats(r_pairs)
        st_p["condition"] = grp
        st_p["wall_seconds"] = r_wall
        rep_stats[sid] = st_p
        # Clean individual replicate .pairs.gz after extracting exact counts to keep output dir compact
        r_pairs.unlink(missing_ok=True)
        (out_dir / f"rep_{sid}.focaloop.tar.zst").unlink(missing_ok=True)

    ctrl_contact_stats = _pairs_cis_trans_stats(ctrl_pairs)
    kd_contact_stats = _pairs_cis_trans_stats(kd_pairs)

    all_tss, div_tss = _parse_dm6_promoters(dm6_gtf)
    tad_df, tad_stats = _compute_insulation_and_tads(ctrl_cool, kd_cool, all_tss, div_tss, win_bins=8)
    tad_df.to_csv(out_dir / "ramirez_dm6_2kb_tad_boundaries.tsv", sep="\t", index=False)

    # Remove bulky pooled .pairs.gz after computing all exact metrics while retaining .cool, .mcool, and .focaloop.tar.zst
    ctrl_pairs.unlink(missing_ok=True)
    kd_pairs.unlink(missing_ok=True)
    shutil.rmtree(fq_dir, ignore_errors=True)

    summary_doc = {
        "experiment": "Exp3_ChromatinLoop_3D_HiC_Ramirez2018_Drosophila_Beaf32_M1BP",
        "paper": "Ramirez et al., Nature Communications (2018), DOI 10.1038/s41467-017-02525-w, PMC5768762",
        "condensed_iwc_steps": "37 -> 1",
        "intermediate_bam_bytes": 0,
        "input_pairs_per_library": pair_counts,
        "download_wall_seconds": dl_wall,
        "control_hic_wall_seconds": ctrl_wall,
        "knockdown_hic_wall_seconds": kd_wall,
        "pooled_control_cis_trans": ctrl_contact_stats,
        "pooled_Beaf32_M1BP_KD_cis_trans": kd_contact_stats,
        "trans_contact_fold_increase_kd_over_ctrl": round(
            float(kd_contact_stats["trans_pct"]) / max(0.01, float(ctrl_contact_stats["trans_pct"])), 3
        ),
        "per_replicate_cis_trans": rep_stats,
        "tad_boundary_and_promoter_insulation": tad_stats,
    }
    (out_dir / "exp3_ramirez2018_summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
    print("[EXP3] COMPLETE! Wrote exp3_ramirez2018_summary.json")


if __name__ == "__main__":
    main()
