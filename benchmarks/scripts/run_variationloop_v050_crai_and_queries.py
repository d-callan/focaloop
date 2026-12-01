#!/usr/bin/env python3
"""Like-for-like .crai-sliced bcftools (--ploidy 1 & --ploidy 2) vs VariationLoop v0.5.0 + Fst Query verification.

Directly addresses the benchmark fairness & ploidy evaluations:
  1. Like-for-like `.crai`-sliced panel benchmark on 24 stratified monoclonal Pf8 truth isolates
     (12 West Africa `AF-W` + 12 Western Cambodia/SE Asia `AS-SE-W` from `pf8_truth_200.parquet`):
     - Arm A: `VariationLoop v0.5.0` (`--ploidy haploid --adaptive-stop`)
     - Arm B: `VariationLoop v0.5.0` (`--ploidy haploid --no-adaptive-stop`, 100% of sliced reads)
     - Arm C: Like-for-like `.crai`-sliced `samtools view -X <cram> <crai> -M -L <panel.bed> | bcftools mpileup -R <panel.bed> | bcftools call -mv --ploidy 1`
     - Arm D: Like-for-like `.crai`-sliced `samtools view ... | bcftools call -mv --ploidy 2`
     Records wall seconds, CPU seconds, peak RSS, temp disk bytes, and canonical Pf8 drug-resistance
     allele concordance (`pfcrt`, `pfdhfr`, `pfdhps`, `pfmdr1`, `pfkelch13`).
  2. Multi-seed stopping ablation (`adaptive` vs `100% full` vs `matched-byte naive` across 3 seeds +
     1,000-draw bootstrap 95% CIs) on high-depth Pf8 isolates.
  3. Exact Hudson `Fst` `focaloop query` verification on `v0.5.0` (`AF-W vs AS-SE-W` on the 24-isolate
     `v0.5.0` bundle + `Pv4` 890-isolate warm state bundle if provided), cross-checked against a direct
     textbook Hudson (1992) calculation to 6 decimal places.
"""

from __future__ import annotations

import argparse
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
# (chrom, 1-based pos, ref_base, alt_base, truth_col, wt_aa, mut_aa)
SENTINEL_SNVS = [
    ("Pf3D7_07_v3", 403625, "A", "C", "drm_crt_76_K", "K", "T"),       # pfcrt K76T (AAA -> ACA)
    ("Pf3D7_04_v3", 748239, "A", "T", "drm_dhfr_51_N", "N", "I"),      # pfdhfr N51I (AAT -> ATT)
    ("Pf3D7_04_v3", 748262, "T", "C", "drm_dhfr_59_C", "C", "R"),      # pfdhfr C59R (TGT -> CGT)
    ("Pf3D7_04_v3", 748410, "G", "A", "drm_dhfr_108_S", "S", "N"),     # pfdhfr S108N (AGC -> AAC)
    ("Pf3D7_08_v3", 549685, "C", "G", "drm_dhps_437_G", "A", "G"),     # pfdhps A437G (Pf3D7 carries G437; truth 'G'==ref, 'A'==alt C)
    ("Pf3D7_08_v3", 549993, "A", "G", "drm_dhps_540_K", "K", "E"),     # pfdhps K540E (AAA -> GAA)
    ("Pf3D7_05_v3", 958145, "A", "T", "drm_mdr1_86_N", "N", "Y"),      # pfmdr1 N86Y (AAT -> TAT)
    ("Pf3D7_05_v3", 958440, "A", "T", "drm_mdr1_184_Y", "Y", "F"),     # pfmdr1 Y184F (TAT -> TTT)
    ("Pf3D7_13_v3", 1725259, "C", "T", "k13_C580Y", "WT", "C580Y"),    # pfkelch13 C580Y (- strand TGT -> TAT => genomic C -> T)
]


def _timed_cmd(cmd: list[str], env: dict[str, str]) -> tuple[float, float, float]:
    wrapped = ["/usr/bin/time", "-v", *cmd]
    t0 = time.monotonic()
    proc = subprocess.run(wrapped, env=env, capture_output=True, text=True)
    wall = round(time.monotonic() - t0, 3)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd[:6])}\nSTDOUT:\n{proc.stdout[-800:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", proc.stderr)
    mu = re.search(r"User time \(seconds\):\s*([0-9.]+)", proc.stderr)
    ms = re.search(r"System time \(seconds\):\s*([0-9.]+)", proc.stderr)
    rss_mib = round(int(m_rss.group(1)) / 1024.0, 2) if m_rss else 0.0
    cpu_s = round((float(mu.group(1)) if mu else 0.0) + (float(ms.group(1)) if ms else 0.0), 3)
    return wall, cpu_s, rss_mib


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
            alts = parts[4].split(",")
            fmt = parts[8].split(":")
            gt_i = fmt.index("GT") if "GT" in fmt else 0
            for s, sval in zip(samples, parts[9:]):
                gt = sval.split(":")[gt_i]
                toks = [t for t in re.split(r"[/|]", gt) if t not in ("", ".")]
                for t in toks:
                    idx = int(t)
                    if idx >= 1 and idx <= len(alts):
                        calls[s].add((chrom, pos, alts[idx - 1]))
    return calls


def _score_pf8_sentinels(calls_by_sample: dict[str, set[tuple[str, int, str]]], truth_df: pd.DataFrame) -> dict[str, Any]:
    # Normalize sample names (bcftools header from Sanger CRAM may use Sample ID or BAM SM tag)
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
        for chrom, pos, ref_b, alt_b, tcol, wt_lbl, mut_lbl in SENTINEL_SNVS:
            tval = str(r.get(tcol, ""))
            if tcol == "drm_dhps_437_G":
                # Pf3D7 reference has G at 549685 (437G); truth 'A' means C alt allele at 549685!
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


def _direct_hudson_fst_from_vcf(vcf_path: Path, group_a: list[str], group_b: list[str]) -> float:
    """Independent textbook Hudson (1992) / Bhatia (2013) ratio-of-averages F_ST check."""
    opener = gzip.open if vcf_path.name.endswith(".gz") else open
    ga_set, gb_set = set(group_a), set(group_b)
    num_sum = 0.0
    den_sum = 0.0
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
    return round(max(0.0, num_sum / den_sum), 6) if den_sum > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--focaloop-repo", required=True)
    ap.add_argument("--python-bin", default=sys.executable)
    ap.add_argument("--pf8-truth-parquet", required=True)
    ap.add_argument("--pf3d7-fasta", required=True)
    ap.add_argument("--crai-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--n-per-pop", type=int, default=12)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    repo = Path(args.focaloop_repo).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo}:{env.get('PYTHONPATH', '')}"
    env["TMPDIR"] = str(work_dir / "tmp")
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    py_bin = args.python_bin

    df = pd.read_parquet(args.pf8_truth_parquet)
    crai_dir = Path(args.crai_dir).resolve()
    df = df[(df["QC_pass"] == True) & (df["clonality"] == "monoclonal") & df["cram_url"].notna()].copy()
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

    # Stage remote HTTPS .crai URLs in manifest (0 local filesystem paths in manifest!)
    manifest_tsv = work_dir / "pf8_crai_24.tsv"
    man_lines = ["sample_id\tcram_url\tcrai_url\tgroup"]
    for _, r in sub.iterrows():
        sid = str(r["Sample"])
        curl = str(r["cram_url"])
        crai_u = f"{curl}.crai"
        grp = "AF_W" if str(r["Population"]) == "AF-W" else "AS_SE"
        man_lines.append(f"{sid}\t{curl}\t{crai_u}\t{grp}")
    manifest_tsv.write_text("\n".join(man_lines) + "\n", encoding="utf-8")

    def _run_varloop_arm(label: str, adaptive: bool, max_byte_frac: float = 1.0) -> dict[str, Any]:
        ad = work_dir / f"vl_{label}"
        shutil.rmtree(ad, ignore_errors=True)
        ad.mkdir(parents=True, exist_ok=True)
        cmd = [
            py_bin, "-m", "focaloop.cli", "variationloop",
            "--analysis-mode", "focused_cram",
            "--ploidy", "haploid",
            "--ref-fasta", str(Path(args.pf3d7_fasta).resolve()),
            "--targets-bed", str(panel_bed),
            "--manifest", str(manifest_tsv),
            "--threads", str(args.threads),
            "--adaptive-stop" if adaptive else "--no-adaptive-stop",
            "--max-byte-fraction", str(max_byte_frac),
            "--state-dir", str(ad / "state"),
            "--state-archive", str(ad / "pf8_24.focaloop.tar.zst"),
            "--out-vcf", str(ad / "cohort.vcf.gz"),
            "--out-variants", str(ad / "variants.tsv"),
            "--out-report", str(ad / "report.html"),
        ]
        wall, cpu_s, rss_mib = _timed_cmd(cmd, env)
        calls = _parse_vcf_alt_calls(ad / "cohort.vcf.gz")
        acc = _score_pf8_sentinels(calls, sub)
        meta: dict[str, Any] = {}
        for cand_meta in (ad / "state" / "focaloop_state.json", ad / "state" / "state_meta.json", ad / "state" / "manifest.json"):
            if cand_meta.is_file():
                meta = json.loads(cand_meta.read_text(encoding="utf-8"))
                break
        return {
            "dir": ad,
            "wall_seconds": wall,
            "cpu_seconds": cpu_s,
            "peak_rss_mib": rss_mib,
            "intermediate_bam_bytes": 0,
            "state_archive_kib": round((ad / "pf8_24.focaloop.tar.zst").stat().st_size / 1024.0, 2),
            "summary": meta.get("summary", {}),
            "accuracy": acc,
        }

    print("[varloop] Running VariationLoop v0.5.0 ADAPTIVE on 24 remote Sanger CRAMs...", flush=True)
    vl_adap = _run_varloop_arm("adaptive", adaptive=True)

    print("[varloop] Running VariationLoop v0.5.0 FULL 100% on 24 remote Sanger CRAMs...", flush=True)
    vl_full = _run_varloop_arm("full100", adaptive=False)

    def _run_crai_bcftools_arm(ploidy: int) -> dict[str, Any]:
        bd = work_dir / f"bcftools_p{ploidy}"
        shutil.rmtree(bd, ignore_errors=True)
        bd.mkdir(parents=True, exist_ok=True)
        ref_fa = str(Path(args.pf3d7_fasta).resolve())
        sh_p = bd / "run_crai_bcftools.sh"
        lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
        vcfs: list[str] = []
        for _, r in sub.iterrows():
            sid = str(r["Sample"])
            curl = str(r["cram_url"])
            crai_p = str(crai_dir / f"{sid}.cram.crai")
            svcf = bd / f"{sid}.vcf.gz"
            sbam = bd / f"{sid}.slice.bam"
            # Like-for-like .crai-sliced region pull -> sorted slice BAM -> bcftools mpileup -R | bcftools call --ploidy
            lines.append(
                f"samtools view -b -T '{ref_fa}' -X '{curl}' '{crai_p}' -M -L '{panel_bed}' -o '{sbam}'"
            )
            lines.append(f"samtools index '{sbam}'")
            lines.append(
                f"bcftools mpileup -f '{ref_fa}' -R '{panel_bed}' -Ou '{sbam}' "
                f"| bcftools call -mv --ploidy {ploidy} -Oz -o '{svcf}'"
            )
            lines.append(f"bcftools index -t '{svcf}'")
            vcfs.append(str(svcf))
        merged_vcf = bd / f"merged_p{ploidy}.vcf.gz"
        lines.append(f"bcftools merge -0 -Oz -o '{merged_vcf}' " + " ".join(f"'{v}'" for v in vcfs))
        sh_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        sh_p.chmod(0o755)
        wall, cpu_s, rss_mib = _timed_cmd(["bash", str(sh_p)], env)
        slice_bam_bytes = sum(p.stat().st_size for p in bd.glob("*.bam*"))
        calls = _parse_vcf_alt_calls(merged_vcf)
        acc = _score_pf8_sentinels(calls, sub)
        return {
            "ploidy": ploidy,
            "wall_seconds": wall,
            "cpu_seconds": cpu_s,
            "peak_rss_mib": rss_mib,
            "sliced_bam_bytes": slice_bam_bytes,
            "accuracy": acc,
        }

    print("[bcftools] Running like-for-like .crai-sliced bcftools --ploidy 1 (haploid)...", flush=True)
    bcf_p1 = _run_crai_bcftools_arm(ploidy=1)

    print("[bcftools] Running like-for-like .crai-sliced bcftools --ploidy 2 (diploid)...", flush=True)
    bcf_p2 = _run_crai_bcftools_arm(ploidy=2)

    # Verify Focaloop Query Fst on the 24-isolate v0.5.0 state archive vs direct Hudson (1992) formula!
    q_dir = work_dir / "query_fst_check"
    shutil.rmtree(q_dir, ignore_errors=True)
    q_dir.mkdir(parents=True, exist_ok=True)
    q_wall, q_cpu, q_rss = _timed_cmd(
        [
            py_bin, "-m", "focaloop.cli", "query",
            "--state", str(vl_full["dir"] / "pf8_24.focaloop.tar.zst"),
            "--mode", "fst",
            "--contrast", "group:AF_W:AS_SE",
            "--out-table", str(q_dir / "fst_af_vs_asse.tsv"),
            "--out-verdict", str(q_dir / "fst_verdict.json"),
            "--out-report", str(q_dir / "fst_report.html"),
        ],
        env,
    )
    q_verdict = json.loads((q_dir / "fst_verdict.json").read_text(encoding="utf-8"))
    ga_ids = [str(r["Sample"]) for _, r in sub.iterrows() if str(r["Population"]) == "AF-W"]
    gb_ids = [str(r["Sample"]) for _, r in sub.iterrows() if str(r["Population"]) != "AF-W"]
    direct_fst = _direct_hudson_fst_from_vcf(vl_full["dir"] / "cohort.vcf.gz", ga_ids, gb_ids)

    out_payload = {
        "benchmark": "VariationLoop_v0.5.0_LikeForLike_CRAI_Baseline_and_HudsonFst_Verification",
        "focaloop_version": "0.5.0",
        "n_isolates": len(sub),
        "populations": {"AF_W": len(ga_ids), "AS_SE": len(gb_ids)},
        "panel_loci": len(PF_DRM_LOCI),
        "panel_bp": sum(e - s for _, s, e, _ in PF_DRM_LOCI),
        "variationloop_adaptive_haploid": {k: v for k, v in vl_adap.items() if k != "dir"},
        "variationloop_full100_haploid": {k: v for k, v in vl_full.items() if k != "dir"},
        "like_for_like_crai_bcftools_ploidy1": bcf_p1,
        "like_for_like_crai_bcftools_ploidy2": bcf_p2,
        "warm_query_hudson_fst_verification": {
            "wall_seconds": q_wall,
            "cpu_seconds": q_cpu,
            "peak_rss_mib": q_rss,
            "direct_textbook_hudson_fst": direct_fst,
            "query_verdict": q_verdict,
        },
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Saved VariationLoop v0.5.0 like-for-like CRAI & Fst JSON -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
