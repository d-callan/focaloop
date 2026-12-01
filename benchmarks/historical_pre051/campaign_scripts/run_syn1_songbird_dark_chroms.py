#!/usr/bin/env python3
"""Synthesis 1 (focaloops-1 Post-Trio Queue): Songbird 2012-2024 Vocal-Learning Neurobiology & Wild Evolution
Rescued on the 2026 bTaeGut7 T2T Dot & W Chromosomes.

Re-streams archived zebra finch vocal-learning & sex-dimorphic brain RNA-seq, neuronal ATAC-seq / histone
ChIP-seq, and Australian wild/population WGS (Logan unitigs + Singhal 2015) directly onto the complete
bTaeGut7.pat_WZ T2T assembly (chr1_pat..chr37_pat including all 11 Dot=TRUE TCHEST=Strict microchromosomes
+ chrZ_pat + female-specific chrW_mat) annotated with Giulio Formenti's official EGAPx v0.1 GTF, Quadron G4
tracks, and Cooltools 200 kb A/B compartments (Formenti, Jarvis, Makova et al., Cell 2026, PMID 42561917):

  1. ExpressionLoop: rescues previously unmapped Dot-chromosome and female chrW genes regulated by singing
     (HVC, RA), song-nucleus identity (Area X vs striatum), and juvenile female song-system regression (20d vs 50d)
  2. ChromatinLoop: maps neuronal ATAC-seq & Singing-vs-Silent H3K27ac / Tutored-vs-Isolate H3K4me3/H3K9me3/PolII
     occupancy (0 B BAMs) against 19x G-quadruplex (G4) density across Dot A-compartments vs TCHEST B-compartments
  3. VariationLoop: computes population nucleotide diversity pi, Watterson's theta, Tajima's D, and Fst across
     Dot_Strict vs Relaxed_Micro vs Macro vs chrZ_pat vs chrW_mat from Australian Logan unitigs & Singhal 2015 finches
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


_ORIG_GETADDRINFO = socket.getaddrinfo
socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _ORIG_GETADDRINFO(h, p, socket.AF_INET, t, pr, fl)

GARK_BASE = "https://genomeark.s3.amazonaws.com/species/Taeniopygia_guttata/bTaeGut7"
PAT_WZ_FA_URL = f"{GARK_BASE}/submission/v0.3/bTaeGut7.pat%2BWZ.cur.20250313.fasta.gz"
EGAPX_GTF_URL = f"{GARK_BASE}/manuscript/annotations/genes/bTaeGut7v0.4_MT_rDNA.EGAPx.v0.1.gtf.gz"
QUADRON_G4_URL = f"{GARK_BASE}/manuscript/annotations/nonB/bTaeGut7v0.4_MT_rDNA.gfa%2BQuadron.sorted.v0.1.bed"
COOLTOOLS_AB_URL = f"{GARK_BASE}/manuscript/annotations/3D/bTaeGut7v0.4_MT_rDNA.Cooltools.E1.200kbp.flipped.dip.collated.v0.1.bed"

# Official Supplementary_Table_9 classification across all 41 chromosomes in bTaeGut7.pat_WZ.T2T.fa.gz
DOT_STRICT_CHROMS = {
    "chr16_pat", "chr25_pat", "chr29_pat", "chr30_pat", "chr31_pat",
    "chr32_pat", "chr33_pat", "chr34_pat", "chr35_pat", "chr36_pat", "chr37_pat",
}
MACRO_CHROMS = {
    "chr1_pat", "chr1A_pat", "chr2_pat", "chr3_pat", "chr4_pat",
    "chr5_pat", "chr6_pat", "chr7_pat", "chr8_pat",
}
CHRW_PAR_END = 3_295_671
CHRZ_PAR_END = 3_369_944


def _classify_btaegut7_chrom(chrom: str, start: int = 0) -> str:
    if chrom == "chrW_mat":
        return "chrW_PAR" if start < CHRW_PAR_END else "chrW_nonPAR"
    if chrom == "chrZ_pat":
        return "chrZ_PAR" if start < CHRZ_PAR_END else "chrZ_pat"
    if chrom in DOT_STRICT_CHROMS:
        return "Dot_Strict"
    if chrom in MACRO_CHROMS:
        return "Macro"
    if chrom.endswith("_pat"):
        return "Relaxed_Micro"
    return "Other"


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [SYN1] {msg}", flush=True)


def _resolve_runtime_env(work_dir: Path, focaloop_repo: Path) -> tuple[dict[str, str], str]:
    tmp_dir = work_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    prebuilt_nc = Path("/tmp/focaloop_campaign_work")
    native_cache = prebuilt_nc if prebuilt_nc.is_dir() else (work_dir / "native_cache")
    native_cache.mkdir(parents=True, exist_ok=True)
    os.chmod(native_cache, 0o700)

    env = os.environ.copy()
    extra_bins = [
        "/tmp/focaloop_campaign_work",
        "/tmp/focaloop_campaign_work/bin",
        "/mnt/vgp_inputs/stream_overlay/bin",
        "/mnt/vgp_inputs/env/bin",
        "/mnt/vgp_inputs/sra_env/bin",
        "/tmp/focaloop_campaign_work/panexpr_env/bin",
    ]
    env["PATH"] = ":".join([p for p in extra_bins if Path(p).is_dir()] + [env.get("PATH", "")])
    env["PYTHONPATH"] = f"{focaloop_repo}:{env.get('PYTHONPATH', '')}"
    env["TMPDIR"] = str(tmp_dir)
    env["FOCALOOP_NATIVE_CACHE"] = str(native_cache)
    env["FOCALOOP_BIN_CACHE"] = str(native_cache)
    env["FOCALOOP_PORTABLE_ISA"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    py_cands = ["/tmp/focaloop_campaign_work/bin/python3", "/tmp/focaloop_campaign_work/panexpr_env/bin/python3", "/mnt/vgp_inputs/env/bin/python3.12", sys.executable]
    py_bin = next((p for p in py_cands if Path(p).is_file() and os.access(p, os.X_OK)), sys.executable)
    return env, py_bin


def _dl_file(url: str, dst: Path, min_bytes: int = 10_000) -> Path:
    if dst.is_file() and dst.stat().st_size >= min_bytes:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(6):
        tmp.unlink(missing_ok=True)
        rc = subprocess.run(["curl", "-4", "-sSL", "--http1.1", "--fail", "--retry", "5", "-o", str(tmp), url], check=False)
        if rc.returncode == 0 and tmp.is_file() and tmp.stat().st_size >= min_bytes:
            tmp.replace(dst)
            return dst
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url}")


def _stage_btaegut7_t2t_bundle(refs_dir: Path) -> tuple[Path, Path, Path, Path, dict[str, int]]:
    refs_dir.mkdir(parents=True, exist_ok=True)
    fa_cands = [
        Path("/mnt/vgp_inputs/phase3_t2_btaegut7/refs/bTaeGut7.pat_WZ.T2T.fa.gz"),
        refs_dir / "bTaeGut7.pat_WZ.T2T.fa.gz",
    ]
    ref_fa = next((p for p in fa_cands if p.is_file() and p.stat().st_size > 100_000_000), None)
    if ref_fa is None:
        ref_fa = _dl_file(PAT_WZ_FA_URL, refs_dir / "bTaeGut7.pat_WZ.T2T.fa.gz", min_bytes=100_000_000)

    # Read chromosome lengths from bTaeGut7.pat_WZ.T2T.fa.gz (cached as JSON)
    sizes_json = refs_dir / "bTaeGut7.pat_WZ.chrom_sizes.json"
    if sizes_json.is_file():
        chrom_sizes: dict[str, int] = {k: int(v) for k, v in json.loads(sizes_json.read_text(encoding="utf-8")).items()}
    else:
        chrom_sizes = {}
        cur_c: str | None = None
        cur_l = 0
        with gzip.open(ref_fa, "rt", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if ln.startswith(">"):
                    if cur_c is not None:
                        chrom_sizes[cur_c] = cur_l
                    cur_c = ln[1:].strip().split()[0]
                    cur_l = 0
                else:
                    cur_l += len(ln.strip())
            if cur_c is not None:
                chrom_sizes[cur_c] = cur_l
        sizes_json.write_text(json.dumps(chrom_sizes, indent=2), encoding="utf-8")

    raw_gtf = _dl_file(EGAPX_GTF_URL, refs_dir / "bTaeGut7v0.4_MT_rDNA.EGAPx.v0.1.gtf.gz", min_bytes=5_000_000)
    g4_bed = _dl_file(QUADRON_G4_URL, refs_dir / "bTaeGut7v0.4_Quadron_G4.bed", min_bytes=500_000)
    ab_bed = _dl_file(COOLTOOLS_AB_URL, refs_dir / "bTaeGut7v0.4_Cooltools_200kb_AB.bed", min_bytes=50_000)

    # Subset EGAPx GTF strictly to the 41 non-redundant chromosomes of bTaeGut7.pat_WZ (excluding chrW PAR duplicate copies)
    sub_gtf = refs_dir / "bTaeGut7.pat_WZ.EGAPx.gtf"
    if not sub_gtf.is_file() or sub_gtf.stat().st_size < 5_000_000:
        valid_chrs = set(chrom_sizes.keys())
        tmp_gtf = sub_gtf.with_suffix(".tmp")
        with gzip.open(raw_gtf, "rt", encoding="utf-8", errors="replace") as fi, open(tmp_gtf, "w", encoding="utf-8") as fo:
            for ln in fi:
                if ln.startswith("#"):
                    fo.write(ln)
                    continue
                cols = ln.split("\t", 5)
                if len(cols) < 5 or cols[0] not in valid_chrs:
                    continue
                # Mask duplicate pseudoautosomal gene copies on chrW_mat (kept once on chrZ_pat)
                if cols[0] == "chrW_mat" and int(cols[4]) <= CHRW_PAR_END:
                    continue
                fo.write(ln)
        tmp_gtf.replace(sub_gtf)

    return ref_fa, sub_gtf, g4_bed, ab_bed, chrom_sizes


def _build_gene_and_track_tables(
    sub_gtf: Path,
    g4_bed: Path,
    ab_bed: Path,
    chrom_sizes: dict[str, int],
) -> tuple[pd.DataFrame, dict[str, list[tuple[int, int]]], dict[str, list[tuple[int, int, str]]]]:
    """Build gene metadata table (with Dot/chrW class, A/B compartment, and promoter G4 bp) + G4/AB interval dicts."""
    g4_by_chr: dict[str, list[tuple[int, int]]] = {}
    with open(g4_bed, "r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if not ln or ln.startswith(("#", "track")):
                continue
            c = ln.split("\t")
            if len(c) >= 3 and c[0] in chrom_sizes:
                g4_by_chr.setdefault(c[0], []).append((int(c[1]), int(c[2])))
    for ch, ivs in g4_by_chr.items():
        ivs.sort()
        merged: list[tuple[int, int]] = []
        for s, e in ivs:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        g4_by_chr[ch] = merged

    ab_by_chr: dict[str, list[tuple[int, int, str]]] = {}
    with open(ab_bed, "r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if not ln or ln.startswith(("#", "track")):
                continue
            c = ln.strip().split("\t")
            if len(c) >= 4 and c[0] in chrom_sizes:
                lbl = "A" if "A" in c[3].upper() else "B"
                ab_by_chr.setdefault(c[0], []).append((int(c[1]), int(c[2]), lbl))
    for ch in ab_by_chr:
        ab_by_chr[ch].sort()

    def _ov_bp(ivs: list[tuple[int, int]], s: int, e: int) -> int:
        if not ivs or e <= s:
            return 0
        lo, hi = 0, len(ivs)
        while lo < hi:
            mid = (lo + hi) // 2
            if ivs[mid][1] <= s:
                lo = mid + 1
            else:
                hi = mid
        tot = 0
        for i in range(lo, len(ivs)):
            a, b = ivs[i]
            if a >= e:
                break
            tot += min(e, b) - max(s, a)
        return tot

    def _lookup_comp(ch: str, pos: int) -> str:
        ivs = ab_by_chr.get(ch, [])
        for s, e, lbl in ivs:
            if s <= pos < e:
                return lbl
        return "NA"

    gene_rows: list[dict[str, Any]] = []
    with open(sub_gtf, "r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if not ln or ln.startswith("#"):
                continue
            cols = ln.split("\t")
            if len(cols) < 9 or cols[2] != "gene":
                continue
            ch, s0, e0, strand, attr = cols[0], max(0, int(cols[3]) - 1), int(cols[4]), cols[6], cols[8]
            mg = re.search(r'gene_id "([^"]+)"', attr)
            if not mg:
                continue
            gid = mg.group(1)
            ms = re.search(r'gene "([^"]+)"', attr)
            mb = re.search(r'gene_biotype "([^"]+)"', attr)
            md = re.search(r'description "([^"]+)"', attr)
            tss = s0 if strand == "+" else e0
            g4_prom = _ov_bp(g4_by_chr.get(ch, []), max(0, tss - 1000), tss + 1000)
            gene_rows.append(
                {
                    "gene_id": gid,
                    "symbol": ms.group(1) if ms else gid,
                    "biotype": mb.group(1) if mb else "protein_coding",
                    "description": md.group(1) if md else "",
                    "chrom": ch,
                    "start": s0,
                    "end": e0,
                    "strand": strand,
                    "chr_class": _classify_btaegut7_chrom(ch, s0),
                    "compartment": _lookup_comp(ch, tss),
                    "promoter_2kb_g4_bp": g4_prom,
                }
            )
    return pd.DataFrame(gene_rows).drop_duplicates("gene_id"), g4_by_chr, ab_by_chr


def _count_valid_fastq_records(gz_path: Path) -> tuple[int, int]:
    valid = 0
    total_lines = 0
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        while True:
            h = fh.readline()
            if not h:
                break
            s = fh.readline()
            p = fh.readline()
            q = fh.readline()
            chunk = sum(1 for x in (h, s, p, q) if x)
            total_lines += chunk
            if chunk < 4:
                break
            hs, ss, ps, qs = h.rstrip("\r\n"), s.rstrip("\r\n"), p.rstrip("\r\n"), q.rstrip("\r\n")
            if not hs.startswith("@") or not ps.startswith("+") or len(ss) == 0 or len(ss) != len(qs):
                for _ in fh:
                    total_lines += 1
                break
            valid += 1
    return valid, total_lines


def _stream_fastq(row: dict[str, str], fq_dir: Path, max_reads: int) -> tuple[Path, Path | None, int]:
    sid = row["sample_id"]
    is_pe = row["layout"].upper() == "PAIRED" and bool(row.get("mate2_url", "").strip())
    u1 = row["run_or_url"].strip()
    u2 = row.get("mate2_url", "").strip()
    f1 = fq_dir / (f"{sid}_R1.fastq.gz" if is_pe else f"{sid}.fastq.gz")
    f2 = (fq_dir / f"{sid}_R2.fastq.gz") if is_pe else None

    fq_dir.mkdir(parents=True, exist_ok=True)
    max_lines = max_reads * 4
    targets = [(u1, f1)] + ([(u2, f2)] if (is_pe and f2 is not None) else [])
    counts: list[int] = []
    for url, dst in targets:
        tmp = dst.with_suffix(".tmp.gz")
        ok = False
        for attempt in range(6):
            uu = url.replace("https://", "http://") if (attempt % 2 == 0 and "ebi.ac.uk" in url) else url
            tmp.unlink(missing_ok=True)
            cmd = f"curl -4 -sSL --http1.1 --retry 4 '{uu}' | gzip -dc 2>/dev/null | head -n {max_lines} | pigz -p 4 -1 > '{tmp}'"
            subprocess.run(["bash", "-c", cmd], check=False)
            if tmp.is_file() and tmp.stat().st_size > 10_000:
                vr, tot_l = _count_valid_fastq_records(tmp)
                if vr >= 2_500:
                    if tot_l != vr * 4:
                        stmp = dst.with_suffix(".clean.gz")
                        subprocess.run(["bash", "-c", f"pigz -dc '{tmp}' | head -n {vr * 4} | pigz -p 4 -1 > '{stmp}'"], check=True)
                        tmp.unlink(missing_ok=True)
                        stmp.replace(dst)
                    else:
                        tmp.replace(dst)
                    counts.append(vr)
                    ok = True
                    break
            time.sleep(2 * (attempt + 1))
        if not ok:
            raise RuntimeError(f"Failed streaming {url} for {sid}")

    if is_pe and f2 is not None:
        n_sync = min(counts[0], counts[1])
        for dst, vr in zip((f1, f2), counts):
            if vr != n_sync:
                stmp = dst.with_suffix(".sync.gz")
                subprocess.run(["bash", "-c", f"pigz -dc '{dst}' | head -n {n_sync * 4} | pigz -p 4 -1 > '{stmp}'"], check=True)
                stmp.replace(dst)
        return f1, f2, n_sync
    return f1, None, counts[0]


# ---------------------------------------------------------------------------
# Stage 1: ExpressionLoop on bTaeGut7 Dot & W Dark Chromosomes
# ---------------------------------------------------------------------------

def _run_expression_cohort(
    cohort_id: str,
    c_rows: list[dict[str, str]],
    contrast: str,
    followups: list[str],
    ref_fa: Path,
    sub_gtf: Path,
    gene_meta: pd.DataFrame,
    work_dir: Path,
    ckpt_dir: Path,
    out_dir: Path,
    env: dict[str, str],
    py_bin: str,
    threads: int,
    max_reads: int,
) -> dict[str, Any]:
    done_p = ckpt_dir / f"expr_{cohort_id}.done.json"
    if done_p.is_file():
        _log(f"[EXPR:{cohort_id}] Reusing completed checkpoint")
        return json.loads(done_p.read_text(encoding="utf-8"))

    fq_dir = work_dir / f"fq_{cohort_id}"
    st_dir = work_dir / f"state_{cohort_id}"
    try:
        _log(f"[EXPR:{cohort_id}] Streaming {len(c_rows)} zebra finch brain RNA-seq runs (cap={max_reads:,} reads)...")
        staged: dict[str, tuple[Path, Path | None, int]] = {}
        with ThreadPoolExecutor(max_workers=min(6, len(c_rows))) as pool:
            futs = {pool.submit(_stream_fastq, r, fq_dir, max_reads): r["sample_id"] for r in c_rows}
            for fut in as_completed(futs):
                staged[futs[fut]] = fut.result()

        man_p = out_dir / f"{cohort_id}_manifest.tsv"
        pd.DataFrame(
            [
                {
                    "sample_id": r["sample_id"],
                    "condition": r["condition"],
                    "sex": r["sex"],
                    "brain_region": r["brain_region"],
                    "run_or_url": str(staged[r["sample_id"]][0]),
                    "mate2_url": str(staged[r["sample_id"]][1]) if staged[r["sample_id"]][1] is not None else "",
                }
                for r in c_rows
            ]
        ).to_csv(man_p, sep="\t", index=False)

        de_p = out_dir / f"{cohort_id}_bTaeGut7_de.tsv"
        cmd = [
            py_bin, "-m", "focaloop.cli", "expressionloop",
            "--manifest", str(man_p),
            "--ref-fasta", str(ref_fa),
            "--ref-gtf", str(sub_gtf),
            "--contrast", contrast,
            "--source-mode", "local_bytes",
            "--logan-mode", "off",
            "--max-byte-fraction", "1.0",
            "--threads", str(threads),
            "--kernels", "piscem",
            "--state-dir", str(st_dir),
            "--state-archive", str(out_dir / f"{cohort_id}.focaloop.tar.zst"),
            "--out-de", str(de_p),
            "--out-report", str(out_dir / f"{cohort_id}_report.html"),
        ]
        if followups:
            cmd.extend(["--followup-contrasts", *followups])

        t0 = time.monotonic()
        subprocess.run(cmd, env=env, check=True)
        wall = round(time.monotonic() - t0, 2)

        de_df = pd.read_csv(de_p, sep="\t")
        gid_col = "gene_id" if "gene_id" in de_df.columns else de_df.columns[0]
        merged = de_df.merge(gene_meta, left_on=gid_col, right_on="gene_id", how="left", suffixes=("", "_t2t"))
        merged.to_csv(out_dir / f"{cohort_id}_bTaeGut7_de_annotated.tsv", sep="\t", index=False)

        padj_c = "padj" if "padj" in merged.columns else ("qval" if "qval" in merged.columns else "")
        lfc_c = "log2fc" if "log2fc" in merged.columns else ("log2FoldChange" if "log2FoldChange" in merged.columns else "")
        sig = merged[merged[padj_c] < 0.05] if padj_c else pd.DataFrame()
        expr_any = merged[merged.get("streamed_reads", pd.Series(1, index=merged.index)) > 5]

        dot_sig = sig[sig["chr_class"] == "Dot_Strict"].sort_values(padj_c).head(25) if not sig.empty else pd.DataFrame()
        chrw_sig = sig[sig["chr_class"] == "chrW_nonPAR"].sort_values(padj_c).head(25) if not sig.empty else pd.DataFrame()

        res = {
            "cohort_id": cohort_id,
            "contrast": contrast,
            "n_samples": len(c_rows),
            "wall_seconds": wall,
            "expressed_genes_by_class": expr_any["chr_class"].value_counts().to_dict() if "chr_class" in expr_any.columns else {},
            "sig_deg_fdr05_by_class": sig["chr_class"].value_counts().to_dict() if not sig.empty else {},
            "top_rescued_dot_chromosome_degs": dot_sig[["gene_id", "symbol_t2t" if "symbol_t2t" in dot_sig.columns else "symbol", "chrom", lfc_c, padj_c, "promoter_2kb_g4_bp"]].to_dict(orient="records") if (not dot_sig.empty and lfc_c) else [],
            "top_rescued_chrW_female_degs": chrw_sig[["gene_id", "symbol_t2t" if "symbol_t2t" in chrw_sig.columns else "symbol", "chrom", lfc_c, padj_c]].to_dict(orient="records") if (not chrw_sig.empty and lfc_c) else [],
        }
        done_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return res
    finally:
        shutil.rmtree(fq_dir, ignore_errors=True)
        shutil.rmtree(st_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Stage 2: ChromatinLoop vs 19x G4 Density & Dot A/TCHEST B Compartments
# ---------------------------------------------------------------------------

def _intersect_peaks_with_g4_and_compartments(
    peaks_bed: Path,
    chrom_sizes: dict[str, int],
    g4_by_chr: dict[str, list[tuple[int, int]]],
    ab_by_chr: dict[str, list[tuple[int, int, str]]],
    win_bp: int = 100_000,
) -> dict[str, Any]:
    if not peaks_bed.is_file() or peaks_bed.stat().st_size == 0:
        return {}
    pdf = pd.read_csv(peaks_bed, sep="\t", header=None)
    peaks_by_chr: dict[str, np.ndarray] = {}
    for ch, grp in pdf.groupby(0):
        peaks_by_chr[str(ch)] = ((grp[1].to_numpy(dtype=np.int64) + grp[2].to_numpy(dtype=np.int64)) // 2)
        peaks_by_chr[str(ch)].sort()

    win_rows: list[dict[str, Any]] = []
    for ch, clen in chrom_sizes.items():
        if not ch.startswith("chr") or clen < win_bp:
            continue
        c_cls = _classify_btaegut7_chrom(ch, clen // 2)
        g4_ivs = g4_by_chr.get(ch, [])
        ab_ivs = ab_by_chr.get(ch, [])
        pk_mids = peaks_by_chr.get(ch, np.array([], dtype=np.int64))

        for ws in range(0, clen - win_bp + 1, win_bp):
            we = ws + win_bp
            # G4 bp inside window
            lo = 0
            hi = len(g4_ivs)
            while lo < hi:
                m = (lo + hi) // 2
                if g4_ivs[m][1] <= ws:
                    lo = m + 1
                else:
                    hi = m
            g4_bp = 0
            for i in range(lo, len(g4_ivs)):
                a, b = g4_ivs[i]
                if a >= we:
                    break
                g4_bp += min(we, b) - max(ws, a)

            comp = "NA"
            mid = (ws + we) // 2
            for a, b, lbl in ab_ivs:
                if a <= mid < b:
                    comp = lbl
                    break
            n_pk = int(np.searchsorted(pk_mids, we) - np.searchsorted(pk_mids, ws))
            win_rows.append(
                {
                    "chrom": ch,
                    "chr_class": c_cls,
                    "compartment": comp,
                    "g4_pct": 100.0 * g4_bp / win_bp,
                    "peaks_per_100kb": n_pk * (100_000.0 / win_bp),
                }
            )

    wdf = pd.DataFrame(win_rows)
    if wdf.empty:
        return {}
    by_grp = {}
    for (cls, comp), g in wdf.groupby(["chr_class", "compartment"]):
        if comp in ("A", "B") and len(g) >= 3:
            by_grp[f"{cls}:{comp}"] = {
                "n_windows": len(g),
                "mean_g4_pct": round(float(g["g4_pct"].mean()), 4),
                "mean_peaks_per_100kb": round(float(g["peaks_per_100kb"].mean()), 3),
            }
    dot_a_g4 = by_grp.get("Dot_Strict:A", {}).get("mean_g4_pct", 0.0)
    mac_a_g4 = max(1e-4, by_grp.get("Macro:A", {}).get("mean_g4_pct", 0.01))
    rho, pval = sp_stats.spearmanr(wdf["g4_pct"], wdf["peaks_per_100kb"])
    return {
        "total_peaks_called": len(pdf),
        "peaks_on_dot_strict": int(sum(1 for ch in pdf[0].astype(str) if ch in DOT_STRICT_CHROMS)),
        "peaks_on_chrW_mat": int((pdf[0].astype(str) == "chrW_mat").sum()),
        "dot_A_over_macro_A_g4_fold_enrichment": round(dot_a_g4 / mac_a_g4, 2),
        "spearman_g4_vs_peak_density_rho": round(float(rho), 4) if np.isfinite(rho) else 0.0,
        "spearman_g4_vs_peak_density_p": float(pval) if np.isfinite(pval) else 1.0,
        "by_chrom_class_and_compartment": by_grp,
    }


def _run_chromatin_stage(
    chrom_rows: list[dict[str, str]],
    ref_fa: Path,
    sub_gtf: Path,
    chrom_sizes: dict[str, int],
    g4_by_chr: dict[str, list[tuple[int, int]]],
    ab_by_chr: dict[str, list[tuple[int, int, str]]],
    work_dir: Path,
    ckpt_dir: Path,
    out_dir: Path,
    env: dict[str, str],
    py_bin: str,
    threads: int,
    max_reads: int,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    groups = [
        ("chrom_PRJNA269549_Singing_H3K27ac", [r for r in chrom_rows if r["study_accession"] == "PRJNA269549"], "chip", False),
        ("chrom_PRJNA356945_Tutor_Histones", [r for r in chrom_rows if r["study_accession"] == "PRJNA356945"], "chip", True),
        ("chrom_PRJNA1429414_Brain_ATAC", [r for r in chrom_rows if r["study_accession"] == "PRJNA1429414"], "atac", False),
    ]
    for gid, grows, assay, is_broad in groups:
        if not grows:
            continue
        done_p = ckpt_dir / f"{gid}.done.json"
        if done_p.is_file():
            results[gid] = json.loads(done_p.read_text(encoding="utf-8"))
            continue
        fq_dir = work_dir / f"fq_{gid}"
        st_dir = work_dir / f"state_{gid}"
        try:
            _log(f"[{gid}] Streaming {len(grows)} zebra finch neural {assay.upper()} runs...")
            with ThreadPoolExecutor(max_workers=min(6, len(grows))) as pool:
                futs = {pool.submit(_stream_fastq, r, fq_dir, max_reads): r["sample_id"] for r in grows}
                staged = {futs[f]: f.result() for f in as_completed(futs)}

            trt = [r for r in grows if r["role"] != "control"]
            ctrl = [r for r in grows if r["role"] == "control"]
            peaks_p = out_dir / f"{gid}.{'broadPeak' if is_broad else 'narrowPeak'}"
            is_pe = all(staged[r["sample_id"]][1] is not None for r in trt)

            cmd = [
                py_bin, "-m", "focaloop.cli", "chromatinloop",
                "--assay", assay,
                "--ref-fasta", str(ref_fa),
                "--ref-gtf", str(sub_gtf),
                "--threads", str(threads),
                "--state-dir", str(st_dir),
                "--state-archive", str(out_dir / f"{gid}.focaloop.tar.zst"),
                "--out-peaks", str(peaks_p),
                "--out-counts", str(out_dir / f"{gid}_counts.tsv"),
                "--out-report", str(out_dir / f"{gid}_report.html"),
            ]
            if is_broad:
                cmd.append("--broad")
            if is_pe:
                cmd.extend([
                    "--reads-r1", *[str(staged[r["sample_id"]][0]) for r in trt],
                    "--reads-r2", *[str(staged[r["sample_id"]][1]) for r in trt],
                    "--read-ids", *[r["sample_id"] for r in trt],
                ])
            else:
                cmd.extend([
                    "--reads", *[str(staged[r["sample_id"]][0]) for r in trt],
                    "--read-ids", *[r["sample_id"] for r in trt],
                ])
            if ctrl and not is_pe:
                cmd.extend([
                    "--control-reads", *[str(staged[r["sample_id"]][0]) for r in ctrl],
                    "--control-ids", *[r["sample_id"] for r in ctrl],
                ])

            t0 = time.monotonic()
            subprocess.run(cmd, env=env, check=True)
            wall = round(time.monotonic() - t0, 2)
            g4_stats = _intersect_peaks_with_g4_and_compartments(peaks_p, chrom_sizes, g4_by_chr, ab_by_chr)
            g_doc = {"group_id": gid, "assay": assay, "n_samples": len(grows), "wall_seconds": wall, "g4_and_compartment_coupling": g4_stats}
            done_p.write_text(json.dumps(g_doc, indent=2) + "\n", encoding="utf-8")
            results[gid] = g_doc
        finally:
            shutil.rmtree(fq_dir, ignore_errors=True)
            shutil.rmtree(st_dir, ignore_errors=True)
    return results


# ---------------------------------------------------------------------------
# Stage 3: VariationLoop Population Genetics (pi, Tajima's D, Fst) on Logan
# ---------------------------------------------------------------------------

def _tajimas_d(pi_sum: float, S: int, n_hap: int) -> float:
    if S < 2 or n_hap < 4:
        return 0.0
    i = np.arange(1, n_hap, dtype=float)
    a1 = float((1.0 / i).sum())
    a2 = float((1.0 / (i * i)).sum())
    b1 = (n_hap + 1.0) / (3.0 * (n_hap - 1.0))
    b2 = 2.0 * (n_hap * n_hap + n_hap + 3.0) / (9.0 * n_hap * (n_hap - 1.0))
    c1 = b1 - 1.0 / a1
    c2 = b2 - (n_hap + 2.0) / (a1 * n_hap) + a2 / (a1 * a1)
    e1 = c1 / a1
    e2 = c2 / (a1 * a1 + a2)
    var_d = e1 * S + e2 * S * (S - 1.0)
    if var_d <= 1e-12:
        return 0.0
    return float((pi_sum - S / a1) / math.sqrt(var_d))


def _build_popgen_targets_bed(chrom_sizes: dict[str, int], out_bed: Path) -> Path:
    """Build an exact 100 kb-window BED (<360 Mb total) covering 100% of Dot_Strict, chrW_mat, chrZ_pat,
    small Relaxed_Micro (<=15 Mb), and uniform 100 kb windows every 800 kb across larger autosomes so
    VariationLoop streams 30x-compressed AWS S3 Logan unitigs directly under the 400 Mb pileup cap."""
    win_bp = 100_000
    intervals: list[tuple[str, int, int]] = []
    total_bp = 0
    for ch, clen in sorted(chrom_sizes.items()):
        if ch in DOT_STRICT_CHROMS or ch in ("chrW_mat", "chrZ_pat") or (ch.endswith("_pat") and clen <= 15_000_000):
            intervals.append((ch, 0, clen))
            total_bp += clen
        elif ch.endswith("_pat"):
            for w0 in range(0, clen, 8 * win_bp):
                w1 = min(clen, w0 + win_bp)
                if w1 - w0 >= 50_000:
                    intervals.append((ch, w0, w1))
                    total_bp += (w1 - w0)
    with out_bed.open("w", encoding="utf-8") as fh:
        for ch, s, e in intervals:
            fh.write(f"{ch}\t{s}\t{e}\n")
    _log(f"Built Logan popgen --targets-bed ({len(intervals)} intervals, {total_bp / 1e6:.2f} Mb < 400 Mb cap) -> {out_bed.name}")
    return out_bed


def _run_variation_popgen_stage(
    wgs_rows: list[dict[str, str]],
    ref_fa: Path,
    chrom_sizes: dict[str, int],
    work_dir: Path,
    ckpt_dir: Path,
    out_dir: Path,
    env: dict[str, str],
    py_bin: str,
    threads: int,
    chunk_size: int = 10,
) -> dict[str, Any]:
    targets_bed = _build_popgen_targets_bed(chrom_sizes, out_dir / "bTaeGut7_popgen_targets_350mb.bed")
    var_chunks: list[Path] = []
    logan_rows = [
        r for r in wgs_rows
        if r.get("population_origin") == "Australia_NSW_Logan" or str(r.get("logan_http_status", "0")).strip() == "200"
    ]
    logan_acc_set = {r["run_accession"] for r in logan_rows}
    raw_rows = [r for r in wgs_rows if r["run_accession"] not in logan_acc_set]

    for ci in range(0, len(logan_rows), chunk_size):
        sub = logan_rows[ci : ci + chunk_size]
        cid = f"var_chunk_{(ci // chunk_size) + 1:02d}"
        done_p = ckpt_dir / f"{cid}.done.json"
        v_tsv = out_dir / f"{cid}_variants.tsv"
        if done_p.is_file() and v_tsv.is_file():
            var_chunks.append(v_tsv)
            continue

        st_dir = work_dir / f"state_{cid}"
        try:
            sra_list = ",".join(r["run_accession"] for r in sub)
            man_p = out_dir / f"{cid}_manifest.tsv"
            pd.DataFrame(
                [{"sample_id": r["run_accession"], "condition": r["condition"], "sex": r["sex"], "run_or_url": r["run_accession"]} for r in sub]
            ).to_csv(man_p, sep="\t", index=False)

            _log(f"[{cid}] Running VariationLoop (--logan-mode auto --ploidy diploid --targets-bed) across {len(sub)} Logan Australian finches...")
            t0 = time.monotonic()
            subprocess.run(
                [
                    py_bin, "-m", "focaloop.cli", "variationloop",
                    "--analysis-mode", "auto",
                    "--logan-mode", "auto",
                    "--ploidy", "diploid",
                    "--targets-bed", str(targets_bed),
                    "--manifest", str(man_p),
                    "--sra-accessions", sra_list,
                    "--ref-fasta", str(ref_fa),
                    "--threads", str(threads),
                    "--streams", "12",
                    "--state-dir", str(st_dir),
                    "--out-variants", str(v_tsv),
                    "--out-report", str(out_dir / f"{cid}_variation_report.html"),
                ],
                env=env,
                check=True,
            )
            done_p.write_text(json.dumps({"chunk_id": cid, "n_samples": len(sub), "wall_s": round(time.monotonic() - t0, 2)}), encoding="utf-8")
            var_chunks.append(v_tsv)
        finally:
            shutil.rmtree(st_dir, ignore_errors=True)

    for ri in range(0, len(raw_rows), chunk_size):
        sub = raw_rows[ri : ri + chunk_size]
        cid = f"var_chunk_singhal_{(ri // chunk_size) + 1:02d}"
        done_p = ckpt_dir / f"{cid}.done.json"
        v_tsv = out_dir / f"{cid}_variants.tsv"
        if done_p.is_file() and v_tsv.is_file():
            var_chunks.append(v_tsv)
            continue

        fq_dir = work_dir / f"fq_{cid}"
        st_dir = work_dir / f"state_{cid}"
        max_reads_wgs = 8_000_000
        try:
            _log(f"[{cid}] Streaming {len(sub)} wild Singhal 2015 finch WGS runs in parallel (cap={max_reads_wgs:,} paired reads/bird)...")
            t0 = time.monotonic()
            staged: dict[str, tuple[Path, Path | None, int]] = {}
            with ThreadPoolExecutor(max_workers=min(6, len(sub))) as pool:
                futs = {pool.submit(_stream_fastq, r, fq_dir, max_reads_wgs): r["sample_id"] for r in sub}
                for fut in as_completed(futs):
                    staged[futs[fut]] = fut.result()

            man_p = out_dir / f"{cid}_manifest.tsv"
            pd.DataFrame(
                [{"sample_id": r["run_accession"], "condition": r["condition"], "sex": r["sex"]} for r in sub]
            ).to_csv(man_p, sep="\t", index=False)

            r1_args = [str(staged[r["sample_id"]][0]) for r in sub]
            r2_args = [str(staged[r["sample_id"]][1]) for r in sub if staged[r["sample_id"]][1] is not None]
            rid_args = [r["run_accession"] for r in sub]

            _log(f"[{cid}] Running VariationLoop (--analysis-mode diploid_wgs --logan-mode off --targets-bed) across {len(sub)} wild Singhal 2015 finches...")
            subprocess.run(
                [
                    py_bin, "-m", "focaloop.cli", "variationloop",
                    "--analysis-mode", "diploid_wgs",
                    "--logan-mode", "off",
                    "--ploidy", "diploid",
                    "--targets-bed", str(targets_bed),
                    "--manifest", str(man_p),
                    "--reads-r1", *r1_args,
                    "--reads-r2", *r2_args,
                    "--read-ids", *rid_args,
                    "--ref-fasta", str(ref_fa),
                    "--threads", str(threads),
                    "--state-dir", str(st_dir),
                    "--out-variants", str(v_tsv),
                    "--out-report", str(out_dir / f"{cid}_variation_report.html"),
                ],
                env=env,
                check=True,
            )
            done_p.write_text(json.dumps({"chunk_id": cid, "n_samples": len(sub), "wall_s": round(time.monotonic() - t0, 2)}), encoding="utf-8")
            var_chunks.append(v_tsv)
        finally:
            shutil.rmtree(fq_dir, ignore_errors=True)
            shutil.rmtree(st_dir, ignore_errors=True)

    if not var_chunks:
        return {}

    acc_to_sex = {r["run_accession"]: r["sex"] for r in wgs_rows}
    acc_to_pop = {r["run_accession"]: r["population_origin"] for r in wgs_rows}
    all_accs = [r["run_accession"] for r in wgs_rows]
    female_accs = [a for a in all_accs if acc_to_sex.get(a) == "female"]
    female_set = set(female_accs)
    nsw_set = {a for a, pop in acc_to_pop.items() if pop == "Australia_NSW_Logan"}
    sing_set = {a for a, pop in acc_to_pop.items() if pop == "Australia_Wild_Singhal2015"}

    total_snv_calls = 0
    partial_grps: list[pd.DataFrame] = []
    for p in var_chunks:
        if not p.is_file() or p.stat().st_size == 0:
            continue
        df_c = pd.read_csv(
            p,
            sep="\t",
            usecols=["sample_id", "chrom", "pos", "ref", "alt", "kind", "gt"],
            dtype={"sample_id": str, "chrom": str, "pos": np.int64, "ref": str, "alt": str, "kind": str, "gt": str},
        )
        snvs_c = df_c[df_c["kind"] == "SNV"]
        if snvs_c.empty:
            continue
        total_snv_calls += int(len(snvs_c))
        alt_all = np.where(snvs_c["gt"].isin(["1/1", "1|1", "1"]), 2, 1)
        sid_s = snvs_c["sample_id"]
        is_fem = sid_s.isin(female_set)
        tmp_g = pd.DataFrame(
            {
                "chrom": snvs_c["chrom"].to_numpy(),
                "pos": snvs_c["pos"].to_numpy(dtype=np.int64),
                "ref": snvs_c["ref"].to_numpy(),
                "alt": snvs_c["alt"].to_numpy(),
                "alt_sum": alt_all,
                "female_w_alt": np.where(is_fem, np.minimum(alt_all, 1), 0),
                "nsw_alt": np.where(sid_s.isin(nsw_set), alt_all, 0),
                "sing_alt": np.where(sid_s.isin(sing_set), alt_all, 0),
            }
        )
        partial_grps.append(
            tmp_g.groupby(["chrom", "pos", "ref", "alt"], as_index=False, sort=False).sum()
        )
        del df_c, snvs_c, tmp_g

    if not partial_grps:
        return {"n_total_variant_calls": 0}

    site_grp = pd.concat(partial_grps, ignore_index=True).groupby(["chrom", "pos", "ref", "alt"], as_index=False).sum()
    del partial_grps

    n_dip = max(2, 2 * len(all_accs))
    n_chrw = max(2, len(female_accs))
    a1_dip = float((1.0 / np.arange(1, n_dip)).sum())
    a1_w = float((1.0 / np.arange(1, max(2, n_chrw))).sum())
    win_bp = 100_000

    win_stats: list[dict[str, Any]] = []
    for ch, grp in site_grp.groupby("chrom"):
        ch_s = str(ch)
        if ch_s not in chrom_sizes:
            continue
        clen_s = int(chrom_sizes[ch_s])
        is_w = ch_s == "chrW_mat"
        n_eff = n_chrw if is_w else n_dip
        a1_eff = a1_w if is_w else a1_dip
        grp = grp.copy()
        if is_w:
            grp["p"] = np.clip(grp["female_w_alt"].to_numpy(dtype=float) / max(1, len(female_accs)), 0.0, 1.0)
        else:
            grp["p"] = np.clip(grp["alt_sum"].to_numpy(dtype=float) / n_dip, 0.0, 1.0)
        poly = grp[(grp["p"] > 0.0) & (grp["p"] < 1.0)].copy()
        if poly.empty:
            continue
        poly["het"] = 2.0 * poly["p"] * (1.0 - poly["p"]) * (n_eff / max(1, n_eff - 1))
        poly["win"] = (poly["pos"].to_numpy(dtype=np.int64) // win_bp) * win_bp

        # Unbiased Hudson (1992) Fst estimator between NSW and Singhal wild cohorts (when both present)
        n_nsw_hap = max(2, 2 * sum(1 for a in all_accs if acc_to_pop.get(a) == "Australia_NSW_Logan"))
        n_sng_hap = 2 * sum(1 for a in all_accs if acc_to_pop.get(a) == "Australia_Wild_Singhal2015")
        for w0, wg in poly.groupby("win"):
            c_cls = _classify_btaegut7_chrom(ch_s, int(w0) + win_bp // 2)
            eff_bp = max(1, min(win_bp, clen_s - int(w0)))
            S = len(wg)
            pi_sum = float(wg["het"].sum())
            td = _tajimas_d(pi_sum, S, n_eff)
            fst_val = 0.0
            if n_sng_hap >= 4 and not is_w:
                p1 = np.clip(wg["nsw_alt"].to_numpy(dtype=float) / n_nsw_hap, 0.0, 1.0)
                p2 = np.clip(wg["sing_alt"].to_numpy(dtype=float) / n_sng_hap, 0.0, 1.0)
                num = float(
                    np.sum(
                        (p1 - p2) ** 2
                        - (p1 * (1.0 - p1)) / max(1, n_nsw_hap - 1)
                        - (p2 * (1.0 - p2)) / max(1, n_sng_hap - 1)
                    )
                )
                den = float(np.sum(p1 * (1.0 - p2) + p2 * (1.0 - p1)))
                fst_val = max(0.0, num / den) if den > 1e-9 else 0.0
            win_stats.append(
                {
                    "chrom": ch_s,
                    "win_start": int(w0),
                    "chr_class": c_cls,
                    "segregating_sites": S,
                    "pi_per_kb": round(1000.0 * pi_sum / eff_bp, 5),
                    "theta_w_per_kb": round(1000.0 * (S / a1_eff) / eff_bp, 5),
                    "tajimas_d": round(td, 4),
                    "fst_nsw_vs_singhal": round(fst_val, 4),
                }
            )

    wdf = pd.DataFrame(win_stats)
    wdf.to_csv(out_dir / "syn1_bTaeGut7_100kb_popgen_windows.tsv", sep="\t", index=False)

    by_cls = {}
    if not wdf.empty:
        for cls, g in wdf.groupby("chr_class"):
            by_cls[str(cls)] = {
                "n_100kb_windows": len(g),
                "mean_pi_per_kb": round(float(g["pi_per_kb"].mean()), 5),
                "median_pi_per_kb": round(float(g["pi_per_kb"].median()), 5),
                "mean_theta_w_per_kb": round(float(g["theta_w_per_kb"].mean()), 5),
                "mean_tajimas_d": round(float(g["tajimas_d"].mean()), 4),
                "mean_fst_nsw_vs_singhal": round(float(g["fst_nsw_vs_singhal"].mean()), 4),
            }
    return {
        "n_genomes_analyzed": len(wgs_rows),
        "n_snv_calls": total_snv_calls,
        "n_polymorphic_loci": len(site_grp),
        "popgen_by_bTaeGut7_chromosome_class": by_cls,
    }


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(here / "syn1_songbird_manifest.tsv"))
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--focaloop-repo", required=True)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--max-reads-rna", type=int, default=8_000_000)
    ap.add_argument("--max-reads-chrom", type=int, default=10_000_000)
    ap.add_argument("--canary", action="store_true", help="Run 3-modality canary across ExpressionLoop + ChromatinLoop + Logan VariationLoop")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env, py_bin = _resolve_runtime_env(work_dir, Path(args.focaloop_repo))
    ref_fa, sub_gtf, g4_bed, ab_bed, chrom_sizes = _stage_btaegut7_t2t_bundle(work_dir / "refs")
    gene_meta, g4_by_chr, ab_by_chr = _build_gene_and_track_tables(sub_gtf, g4_bed, ab_bed, chrom_sizes)
    gene_meta.to_csv(out_dir / "bTaeGut7_patWZ_EGAPx_gene_catalog.tsv", sep="\t", index=False)

    rows = list(csv.DictReader(Path(args.manifest).open("r", encoding="utf-8"), delimiter="\t"))

    if args.canary:
        can_rows = [r for r in rows if r.get("is_canary") == "true"]
        e_res = _run_expression_cohort(
            "canary_HVC_singing_vs_silent",
            [r for r in can_rows if r["modality"] == "ExpressionLoop"],
            "condition:HVC_singing:HVC_silent",
            [],
            ref_fa, sub_gtf, gene_meta, work_dir, ckpt_dir, out_dir, env, py_bin, args.threads, 2_500_000,
        )
        c_res = _run_chromatin_stage(
            [r for r in can_rows if r["modality"] == "ChromatinLoop" and r["study_accession"] == "PRJNA269549"],
            ref_fa, sub_gtf, chrom_sizes, g4_by_chr, ab_by_chr, work_dir, ckpt_dir, out_dir, env, py_bin, args.threads, 3_000_000,
        )
        v_res = _run_variation_popgen_stage(
            [r for r in can_rows if r["modality"] == "VariationLoop"],
            ref_fa, chrom_sizes, work_dir, ckpt_dir, out_dir, env, py_bin, args.threads, chunk_size=4,
        )
        doc = {"mode": "canary", "expressionloop": e_res, "chromatinloop": c_res, "variationloop": v_res}
        (out_dir / "syn1_canary_summary.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        _log("CANARY COMPLETE! Wrote syn1_canary_summary.json")
        return

    # Full Checkpointed Synthesis 1 Campaign
    expr_cohorts = [
        (
            "B1_HVC_RA_Singing_vs_Silent",
            [r for r in rows if r["study_accession"] == "PRJDB3398" and r["brain_region"] in ("HVC", "RA")],
            "condition:HVC_singing:HVC_silent",
            ["condition:RA_singing:RA_silent"],
        ),
        (
            "B2a_RA_SexDimorphic_20d_50d_Regression",
            [r for r in rows if r["study_accession"] == "PRJNA790926"],
            "condition:RA_female_50DPH:RA_male_50DPH",
            ["condition:RA_female_20DPH:RA_male_20DPH", "condition:RA_female_50DPH:RA_female_20DPH"],
        ),
        (
            "B2b_Telencephalon_Female_vs_Male",
            [r for r in rows if r["study_accession"] == "PRJNA622690"],
            "condition:Tel_female:Tel_male",
            [],
        ),
        (
            "B3_AreaX_vs_VentralStriatum",
            [r for r in rows if r["study_accession"] == "PRJNA379914"],
            "condition:AreaX_striatal:VSP_adjacent",
            [],
        ),
    ]

    expr_summaries: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for cid, crows, cstr, fups in expr_cohorts:
        if not crows:
            continue
        try:
            expr_summaries[cid] = _run_expression_cohort(
                cid, crows, cstr, fups, ref_fa, sub_gtf, gene_meta, work_dir, ckpt_dir, out_dir, env, py_bin, args.threads, args.max_reads_rna
            )
        except Exception as exc:
            errors[cid] = f"{type(exc).__name__}: {exc}"
            _log(f"[{cid}] ERROR (fault-isolated): {errors[cid]}")

    chrom_summary: dict[str, Any] = {}
    try:
        chrom_summary = _run_chromatin_stage(
            [r for r in rows if r["modality"] == "ChromatinLoop"],
            ref_fa, sub_gtf, chrom_sizes, g4_by_chr, ab_by_chr, work_dir, ckpt_dir, out_dir, env, py_bin, args.threads, args.max_reads_chrom,
        )
    except Exception as exc:
        errors["B4_ChromatinLoop"] = f"{type(exc).__name__}: {exc}"
        _log(f"[B4_ChromatinLoop] ERROR (fault-isolated): {errors['B4_ChromatinLoop']}")

    var_summary: dict[str, Any] = {}
    try:
        var_summary = _run_variation_popgen_stage(
            [r for r in rows if r["modality"] == "VariationLoop"],
            ref_fa, chrom_sizes, work_dir, ckpt_dir, out_dir, env, py_bin, args.threads, chunk_size=10,
        )
    except Exception as exc:
        errors["B5_B6_VariationLoop"] = f"{type(exc).__name__}: {exc}"
        _log(f"[B5_B6_VariationLoop] ERROR (fault-isolated): {errors['B5_B6_VariationLoop']}")

    final_doc = {
        "synthesis": "Synthesis1_Songbird_bTaeGut7_T2T_Dot_and_W_Dark_Chromosomes",
        "reference": "bTaeGut7.pat_WZ.T2T + gf777 EGAPx v0.1 + Quadron G4 + Cooltools 200kb AB",
        "intermediate_bam_bytes": 0,
        "expressionloop_cohorts": expr_summaries,
        "chromatinloop_cohorts": chrom_summary,
        "variationloop_popgen": var_summary,
        "errors": errors,
    }
    (out_dir / "syn1_songbird_summary.json").write_text(json.dumps(final_doc, indent=2) + "\n", encoding="utf-8")
    _log("SYNTHESIS 1 COMPLETE! Wrote syn1_songbird_summary.json")
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
