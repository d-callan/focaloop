#!/usr/bin/env python3
"""Experiment 5 (MetaLoop Shotgun + SameStr Strain Sharing + MAGs): Ferretti et al., Cell Host & Microbe 2018 (PMC6716579).

Condenses 3 IWC microbiome workflows (305 steps -> 1) across 20 paired-end shotgun metagenomes
spanning two complete 10-sample mother-infant dyads (CA_C10034 and CA_C10035):
  - Maternal delivery reservoirs (t0): stool, oral tongue dorsum, vaginal introitus, chest skin
  - Infant longitudinal samples: oral swabs (t1 day 1, t2 day 3) and stool (t1 day 1, t2 day 3, t3 week 1, t4 month 1)
Replicates:
  1. Whole-genome GRCh38 syncmer host DNA removal (0 B BAMs) across heavy human vaginal/skin/oral swabs vs stool
  2. Maternal species contribution to day-1 infant gut (~50%+)
  3. Zero-BAM SameStr core-SNV strain sharing: matched mother-infant dyads share significantly more strains than
     unrelated mother-infant pairs, and maternal gut strains (Bifidobacterium, Bacteroides/Phocaeicola, E. coli)
     persist through month 1 whereas maternal skin/vaginal strains are transient
  4. De novo infant gut MAG reconstruction (MEGAHIT + zero-BAM depth + 124-SCG pyhmmer + skani 95% ANI + 95% gene catalog)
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

import pandas as pd
from scipy import stats as sp_stats


GRCH38_URL = "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GCF_000001405.40_GRCh38.p14/GCF_000001405.40_GRCh38.p14_genomic.fna.gz"

# Exact verified 20-run manifest from PRJNA352475 (Dyads CA_C10034 and CA_C10035)
FERRETTI_RUNS = [
    # Dyad CA_C10035 (10 samples)
    ("SRR5273938", "C10035_mat_stool_t0", "CA_C10035", "mother", "maternal_stool", "t0", "maternal_gut"),
    ("SRR5273939", "C10035_mat_oral_t0", "CA_C10035", "mother", "maternal_oral", "t0", "maternal_non_gut"),
    ("SRR5273937", "C10035_mat_vaginal_t0", "CA_C10035", "mother", "maternal_vaginal", "t0", "maternal_non_gut"),
    ("SRR5273936", "C10035_mat_skin_t0", "CA_C10035", "mother", "maternal_skin", "t0", "maternal_non_gut"),
    ("SRR5273935", "C10035_inf_oral_t1", "CA_C10035", "infant", "infant_oral", "t1", "infant_oral"),
    ("SRR5273940", "C10035_inf_oral_t2", "CA_C10035", "infant", "infant_oral", "t2", "infant_oral"),
    ("SRR5273942", "C10035_inf_stool_t1", "CA_C10035", "infant", "infant_stool", "t1", "infant_gut"),
    ("SRR5273941", "C10035_inf_stool_t2", "CA_C10035", "infant", "infant_stool", "t2", "infant_gut"),
    ("SRR5273934", "C10035_inf_stool_t3", "CA_C10035", "infant", "infant_stool", "t3", "infant_gut"),
    ("SRR5273933", "C10035_inf_stool_t4", "CA_C10035", "infant", "infant_stool", "t4", "infant_gut"),
    # Dyad CA_C10034 (10 samples)
    ("SRR5273948", "C10034_mat_stool_t0", "CA_C10034", "mother", "maternal_stool", "t0", "maternal_gut"),
    ("SRR5273949", "C10034_mat_oral_t0", "CA_C10034", "mother", "maternal_oral", "t0", "maternal_non_gut"),
    ("SRR5273947", "C10034_mat_vaginal_t0", "CA_C10034", "mother", "maternal_vaginal", "t0", "maternal_non_gut"),
    ("SRR5273946", "C10034_mat_skin_t0", "CA_C10034", "mother", "maternal_skin", "t0", "maternal_non_gut"),
    ("SRR5273945", "C10034_inf_oral_t1", "CA_C10034", "infant", "infant_oral", "t1", "infant_oral"),
    ("SRR5273950", "C10034_inf_oral_t2", "CA_C10034", "infant", "infant_oral", "t2", "infant_oral"),
    ("SRR5273952", "C10034_inf_stool_t1", "CA_C10034", "infant", "infant_stool", "t1", "infant_gut"),
    ("SRR5273951", "C10034_inf_stool_t2", "CA_C10034", "infant", "infant_stool", "t2", "infant_gut"),
    ("SRR5273944", "C10034_inf_stool_t3", "CA_C10034", "infant", "infant_stool", "t3", "infant_gut"),
    ("SRR5273943", "C10034_inf_stool_t4", "CA_C10034", "infant", "infant_stool", "t4", "infant_gut"),
]


def _ena_urls(srr: str) -> tuple[str, str]:
    sub = f"00{srr[-1]}"
    base = f"http://ftp.sra.ebi.ac.uk/vol1/fastq/{srr[:6]}/{sub}/{srr}"
    return f"{base}/{srr}_1.fastq.gz", f"{base}/{srr}_2.fastq.gz"


def _count_valid_fastq_records(gz_path: Path) -> tuple[int, int]:
    """Return (valid_complete_records, total_lines) stopping at the first malformed/partial 4-line record."""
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
            chunk_lines = sum(1 for x in (h, s, p, q) if x)
            total_lines += chunk_lines
            if chunk_lines < 4:
                break
            hs, ss, ps, qs = h.rstrip("\r\n"), s.rstrip("\r\n"), p.rstrip("\r\n"), q.rstrip("\r\n")
            if not hs.startswith("@") or not ps.startswith("+") or len(ss) == 0 or len(ss) != len(qs):
                for _ in fh:
                    total_lines += 1
                break
            valid += 1
    return valid, total_lines


def _sync_existing_pair(f1: Path, f2: Path) -> int:
    v1, tot1 = _count_valid_fastq_records(f1)
    v2, tot2 = _count_valid_fastq_records(f2)
    n_sync = min(v1, v2)
    if n_sync < 1000:
        raise RuntimeError(f"Too few valid synchronized FASTQ pairs ({n_sync}) in {f1.name}/{f2.name}")
    target_lines = n_sync * 4
    for dst, tot in ((f1, tot1), (f2, tot2)):
        if tot != target_lines:
            sync_tmp = dst.with_suffix(".sync.gz")
            cmd = f"pigz -dc '{dst}' | head -n {target_lines} | pigz -p 4 -1 > '{sync_tmp}'"
            subprocess.run(["bash", "-c", cmd], check=True)
            sync_tmp.replace(dst)
    return n_sync


def _stream_pair(srr: str, sid: str, fq_dir: Path, max_reads: int) -> tuple[Path, Path, int]:
    u1, u2 = _ena_urls(srr)
    f1 = fq_dir / f"{sid}_R1.fastq.gz"
    f2 = fq_dir / f"{sid}_R2.fastq.gz"
    if f1.is_file() and f2.is_file() and f1.stat().st_size > 5000 and f2.stat().st_size > 5000:
        n_sync = _sync_existing_pair(f1, f2)
        return f1, f2, n_sync

    fq_dir.mkdir(parents=True, exist_ok=True)
    max_lines = max_reads * 4
    for u, dst in ((u1, f1), (u2, f2)):
        tmp = dst.with_suffix(".tmp.gz")
        ok = False
        for attempt in range(6):
            uu = u if attempt % 2 == 0 else u.replace("http://", "https://")
            tmp.unlink(missing_ok=True)
            cmd = f"curl -4 -sSL --http1.1 --retry 5 '{uu}' | gzip -dc 2>/dev/null | head -n {max_lines} | pigz -p 4 -1 > '{tmp}'"
            subprocess.run(["bash", "-c", cmd], check=False)
            if tmp.is_file() and tmp.stat().st_size > 2000:
                vr, _ = _count_valid_fastq_records(tmp)
                if vr >= 1000:
                    tmp.replace(dst)
                    ok = True
                    break
            time.sleep(2 * (attempt + 1))
        if not ok:
            raise RuntimeError(f"Failed streaming {u}")

    n_sync = _sync_existing_pair(f1, f2)
    return f1, f2, n_sync


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--focaloop-repo", required=True)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--max-reads-per-sample", type=int, default=5_000_000)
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
    env["FOCALOOP_DB_CACHE_DIR"] = str(work_dir / "db_cache")
    env["FOCALOOP_PORTABLE_ISA"] = "1"
    py_bin = "/tmp/focaloop_campaign_work/bin/python3"

    # Reuse or download GRCh38 host FASTA
    grch38_candidates = [
        Path("/tmp/focaloop_campaign_work/refs/GRCh38.p14.fna.gz"),
        work_dir / "refs" / "GRCh38.p14.fna.gz",
    ]
    host_fa = next((p for p in grch38_candidates if p.is_file() and p.stat().st_size > 100_000_000), work_dir / "refs" / "GRCh38.p14.fna.gz")
    if not host_fa.is_file():
        host_fa.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-4", "-sSL", "--fail", "--retry", "5", GRCH38_URL, "-o", str(host_fa)], check=True)

    print(f"[EXP5] Streaming 20 multi-body-site shotgun metagenomes (cap={args.max_reads_per_sample:,} pairs/run)...")
    fq_dir = work_dir / "fastqs"
    meta_tsv = out_dir / "ferretti_20_metadata.tsv"
    shotgun_state = work_dir / "state_shotgun"
    shotgun_arch = out_dir / "ferretti2018_shotgun.focaloop.tar.zst"
    clean_fq_dir = work_dir / "host_depleted_fastqs"

    t_dl0 = time.monotonic()
    read_counts: dict[str, int] = {}
    if shotgun_arch.is_file() and meta_tsv.is_file():
        prev_m = pd.read_csv(meta_tsv, sep="\t")
        read_counts = dict(zip(prev_m["sample_id"].astype(str), prev_m["input_pairs"].astype(int)))
        dl_wall = 0.0
        print("[EXP5] Reusing already-validated 20 libraries and completed Stage 5A shotgun state.")
    else:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {pool.submit(_stream_pair, srr, sid, fq_dir, args.max_reads_per_sample): sid for srr, sid, *_ in FERRETTI_RUNS}
            for fut in as_completed(futs):
                _, _, nr = fut.result()
                read_counts[futs[fut]] = nr
        dl_wall = round(time.monotonic() - t_dl0, 2)
        print(f"[EXP5] Staged all 20 libraries in {dl_wall}s.")

    meta_rows = []
    r1_list, r2_list, id_list = [], [], []
    for srr, sid, dyad, host_role, body_site, tp, res_grp in FERRETTI_RUNS:
        r1_list.append(str(fq_dir / f"{sid}_R1.fastq.gz"))
        r2_list.append(str(fq_dir / f"{sid}_R2.fastq.gz"))
        id_list.append(sid)
        meta_rows.append(
            {
                "sample_id": sid,
                "dyad": dyad,
                "host_role": host_role,
                "body_site": body_site,
                "timepoint": tp,
                "reservoir_group": res_grp,
                "input_pairs": read_counts[sid],
            }
        )
    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_csv(meta_tsv, sep="\t", index=False)

    # Stage 5A: Shotgun Host Depletion + Species/Pathway/AMR Profiling + Zero-BAM SameStr Strain Sharing
    if shotgun_arch.is_file() and (out_dir / "ferretti_shotgun_abundance.tsv").is_file():
        print("[EXP5-A] Stage 5A shotgun outputs already present, skipping straight to queries/MAGs.")
        shotgun_wall = 0.0
    else:
        print("[EXP5-A] Running MetaLoop (--mode shotgun) across all 20 mother-infant libraries...")
        t_sg0 = time.monotonic()
        subprocess.run(
            [
                py_bin,
                "-m",
                "focaloop.cli",
                "metaloop",
                "--mode",
                "shotgun",
                "--reads-r1",
                *r1_list,
                "--reads-r2",
                *r2_list,
                "--read-ids",
                *id_list,
                "--manifest",
                str(meta_tsv),
                "--host-fasta",
                str(host_fa),
                "--formula",
                "host_role + dyad",
                "--reference-levels",
                "host_role,mother;dyad,CA_C10034",
                "--contrast",
                "host_role:infant:mother",
                "--min-strain-overlap",
                "100",
                "--min-strain-similarity",
                "0.998",
                "--threads",
                str(args.threads),
                "--state-dir",
                str(shotgun_state),
                "--state-archive",
                str(shotgun_arch),
                "--out-abundance",
                str(out_dir / "ferretti_shotgun_abundance.tsv"),
                "--out-taxonomy",
                str(out_dir / "ferretti_shotgun_taxonomy.tsv"),
                "--out-assoc",
                str(out_dir / "ferretti_shotgun_assoc.tsv"),
                "--out-pathways",
                str(out_dir / "ferretti_shotgun_pathways.tsv"),
                "--out-amr",
                str(out_dir / "ferretti_shotgun_amr.tsv"),
                "--out-host-depleted-dir",
                str(clean_fq_dir),
                "--out-report",
                str(out_dir / "ferretti_shotgun_report.html"),
            ],
            env=env,
            check=True,
        )
        shotgun_wall = round(time.monotonic() - t_sg0, 2)

    # Stage 5B: Warm 0-byte Focaloop Queries (strain_sharing + diversity + meta_assoc)
    q_specs = [
        ("q1_strain_mother_vs_infant", "strain_sharing", "host_role:infant:mother"),
        ("q2_strain_gut_vs_nongut", "strain_sharing", "reservoir_group:infant_gut:maternal_gut"),
        ("q3_diversity_body_site", "diversity", "reservoir_group:infant_gut:maternal_non_gut"),
    ]
    warm_queries: dict[str, object] = {}
    for qn, qm, qc in q_specs:
        vj = out_dir / f"{qn}.json"
        tt = out_dir / f"{qn}.tsv"
        rh = out_dir / f"{qn}.html"
        subprocess.run(
            [
                py_bin,
                "-m",
                "focaloop.cli",
                "query",
                "--state-dir",
                str(shotgun_arch),
                "--mode",
                qm,
                "--contrast",
                qc,
                "--out-table",
                str(tt),
                "--out-verdict",
                str(vj),
                "--out-report",
                str(rh),
            ],
            env=env,
            check=True,
        )
        warm_queries[qn] = json.loads(vj.read_text(encoding="utf-8"))

    # Stage 5C: De novo Infant Gut MAG Co-Assembly & Binning across the 8 longitudinal infant stool samples
    inf_stool_ids = [sid for _, sid, _, _, bsite, _, _ in FERRETTI_RUNS if bsite == "infant_stool"]
    mag_r1, mag_r2, mag_ids = [], [], []
    for sid in inf_stool_ids:
        # Use host-depleted FASTQs if emitted, else staged FASTQs
        cand1 = sorted(clean_fq_dir.glob(f"*{sid}*R1*.fastq.gz"))
        cand2 = sorted(clean_fq_dir.glob(f"*{sid}*R2*.fastq.gz"))
        if cand1 and cand2:
            mag_r1.append(str(cand1[0]))
            mag_r2.append(str(cand2[0]))
        else:
            mag_r1.append(str(fq_dir / f"{sid}_R1.fastq.gz"))
            mag_r2.append(str(fq_dir / f"{sid}_R2.fastq.gz"))
        mag_ids.append(sid)

    mag_meta_tsv = out_dir / "ferretti_infant_stool_metadata.tsv"
    meta_df[meta_df["sample_id"].isin(inf_stool_ids)].to_csv(mag_meta_tsv, sep="\t", index=False)

    print("[EXP5-C] Running MetaLoop (--mode mag --group-col dyad --binning-strategy both) on longitudinal infant stool...")
    t_mg0 = time.monotonic()
    mag_state = work_dir / "state_mag"
    subprocess.run(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "metaloop",
            "--mode",
            "mag",
            "--reads-r1",
            *mag_r1,
            "--reads-r2",
            *mag_r2,
            "--read-ids",
            *mag_ids,
            "--manifest",
            str(mag_meta_tsv),
            "--binning-strategy",
            "both",
            "--group-col",
            "dyad",
            "--min-mag-completeness",
            "50.0",
            "--max-mag-contamination",
            "10.0",
            "--build-gene-catalog",
            "--threads",
            str(args.threads),
            "--state-dir",
            str(mag_state),
            "--state-archive",
            str(out_dir / "ferretti2018_infant_mags.focaloop.tar.zst"),
            "--out-abundance",
            str(out_dir / "ferretti_mag_abundance.tsv"),
            "--out-taxonomy",
            str(out_dir / "ferretti_mag_taxonomy.tsv"),
            "--out-mag-summary",
            str(out_dir / "ferretti_mag_summary.tsv"),
            "--out-gene-catalog",
            str(out_dir / "ferretti_infant_gene_catalog_95.fasta"),
            "--out-mags-dir",
            str(out_dir / "infant_mags"),
            "--out-report",
            str(out_dir / "ferretti_mag_report.html"),
        ],
        env=env,
        check=True,
    )
    mag_wall = round(time.monotonic() - t_mg0, 2)

    # Quantitative Biological Analysis of Host Depletion, Species Sharing, Strain Transmission & MAGs
    meta_idx = meta_df.set_index("sample_id")
    qc_p = shotgun_state / "host_qc.parquet"
    host_by_site: dict[str, object] = {}
    if qc_p.is_file():
        qc_df = pd.read_parquet(qc_p)
        qc_df = qc_df.merge(meta_df[["sample_id", "body_site", "dyad"]], on="sample_id", how="left")
        qc_df.to_csv(out_dir / "ferretti_host_depletion_by_sample.tsv", sep="\t", index=False)
        for site, g in qc_df.groupby("body_site"):
            host_by_site[str(site)] = {
                "n_samples": len(g),
                "mean_host_pct": round(float(g["host_pct"].mean()), 2),
                "max_host_pct": round(float(g["host_pct"].max()), 2),
                "mean_retained_reads": int(g["retained_reads"].mean()),
            }

    # Day-1 infant stool abundance from maternal species
    abund_df = pd.read_csv(out_dir / "ferretti_shotgun_abundance.tsv", sep="\t", index_col=0)
    day1_maternal_species_share: dict[str, float] = {}
    for dyad in ("CA_C10034", "CA_C10035"):
        mat_sids = [s for s in meta_df[meta_df["dyad"] == dyad][meta_df["host_role"] == "mother"]["sample_id"] if s in abund_df.columns]
        mat_species = set(abund_df.index[(abund_df[mat_sids] > 0.05).any(axis=1)])
        inf_t1 = f"{dyad.split('_')[1]}_inf_stool_t1"
        if inf_t1 in abund_df.columns:
            tot_ab = float(abund_df[inf_t1].sum()) or 1.0
            shared_ab = float(abund_df.loc[list(mat_species & set(abund_df.index)), inf_t1].sum())
            day1_maternal_species_share[dyad] = round(100.0 * shared_ab / tot_ab, 2)

    # Strain-sharing analysis: matched dyad vs unrelated mother-infant + maternal reservoir persistence (t1 -> t4)
    st_p = shotgun_state / "strain_events_discovery.parquet"
    if not st_p.is_file():
        st_p = shotgun_state / "strain_events.parquet"
    strain_summary: dict[str, object] = {}
    if st_p.is_file():
        st_df = pd.read_parquet(st_p)
        st_df.to_csv(out_dir / "ferretti_all_strain_pairs.tsv", sep="\t", index=False)

        matched_mi_shared, matched_mi_tot = 0, 0
        unrelated_mi_shared, unrelated_mi_tot = 0, 0
        reservoir_to_inf_stool: dict[str, dict[str, list[bool]]] = {}
        shared_clades_matched: list[dict[str, object]] = []

        for row in st_df.itertuples(index=False):
            sa, sb = str(row.sample_a), str(row.sample_b)
            if sa not in meta_idx.index or sb not in meta_idx.index:
                continue
            ra, rb = meta_idx.loc[sa], meta_idx.loc[sb]
            # Orient mother -> infant if one is mother and one is infant
            if {ra["host_role"], rb["host_role"]} == {"mother", "infant"}:
                m_row, i_row = (ra, rb) if ra["host_role"] == "mother" else (rb, ra)
                same_dyad = bool(m_row["dyad"] == i_row["dyad"])
                is_sh = bool(row.shared)
                if same_dyad:
                    matched_mi_tot += 1
                    matched_mi_shared += int(is_sh)
                    if is_sh:
                        shared_clades_matched.append(
                            {
                                "dyad": str(m_row["dyad"]),
                                "maternal_site": str(m_row["body_site"]),
                                "infant_site": str(i_row["body_site"]),
                                "infant_timepoint": str(i_row["timepoint"]),
                                "clade": str(row.clade),
                                "similarity": float(row.similarity),
                                "overlap_bp": int(row.overlap_bp),
                            }
                        )
                    if i_row["body_site"] == "infant_stool":
                        msite = str(m_row["body_site"])
                        tp = str(i_row["timepoint"])
                        reservoir_to_inf_stool.setdefault(msite, {}).setdefault(tp, []).append(is_sh)
                else:
                    unrelated_mi_tot += 1
                    unrelated_mi_shared += int(is_sh)

        _, fisher_p = sp_stats.fisher_exact(
            [
                [matched_mi_shared, max(0, matched_mi_tot - matched_mi_shared)],
                [unrelated_mi_shared, max(0, unrelated_mi_tot - unrelated_mi_shared)],
            ]
        )
        res_rates = {}
        for msite, tp_map in reservoir_to_inf_stool.items():
            all_vals = [v for vs in tp_map.values() for v in vs]
            early_vals = tp_map.get("t1", []) + tp_map.get("t2", [])
            late_vals = tp_map.get("t3", []) + tp_map.get("t4", [])
            res_rates[msite] = {
                "overall_shared_events": int(sum(all_vals)),
                "overall_comparable_pairs": len(all_vals),
                "overall_shared_rate_pct": round(100.0 * sum(all_vals) / max(1, len(all_vals)), 2),
                "early_t1_t2_shared_events": int(sum(early_vals)),
                "late_t3_t4_month1_shared_events": int(sum(late_vals)),
                "late_t3_t4_shared_rate_pct": round(100.0 * sum(late_vals) / max(1, len(late_vals)), 2),
            }

        strain_summary = {
            "matched_dyad_mother_infant_shared": matched_mi_shared,
            "matched_dyad_mother_infant_comparable": matched_mi_tot,
            "matched_dyad_shared_rate_pct": round(100.0 * matched_mi_shared / max(1, matched_mi_tot), 2),
            "unrelated_dyad_mother_infant_shared": unrelated_mi_shared,
            "unrelated_dyad_mother_infant_comparable": unrelated_mi_tot,
            "unrelated_dyad_shared_rate_pct": round(100.0 * unrelated_mi_shared / max(1, unrelated_mi_tot), 2),
            "fisher_exact_p_matched_vs_unrelated": float(fisher_p),
            "maternal_reservoir_to_infant_stool_persistence": res_rates,
            "matched_shared_strain_transfers": shared_clades_matched,
        }

    mag_sum_df = pd.read_csv(out_dir / "ferretti_mag_summary.tsv", sep="\t") if (out_dir / "ferretti_mag_summary.tsv").is_file() else pd.DataFrame()
    n_genes_95 = 0
    gc_fa = out_dir / "ferretti_infant_gene_catalog_95.fasta"
    if gc_fa.is_file():
        with gc_fa.open("r", encoding="utf-8", errors="replace") as fh:
            n_genes_95 = sum(1 for ln in fh if ln.startswith(">"))

    summary_doc = {
        "experiment": "Exp5_MetaLoop_Ferretti2018_Mother_Infant_MultiSite_Strain_and_MAG",
        "paper": "Ferretti et al., Cell Host & Microbe (2018), DOI 10.1016/j.chom.2018.06.005, PMC6716579",
        "condensed_iwc_steps": "305 -> 1",
        "n_samples": len(FERRETTI_RUNS),
        "download_wall_seconds": dl_wall,
        "shotgun_wall_seconds": shotgun_wall,
        "mag_wall_seconds": mag_wall,
        "host_depletion_by_body_site": host_by_site,
        "day1_infant_stool_maternal_species_abundance_pct": day1_maternal_species_share,
        "samestr_strain_transmission": strain_summary,
        "infant_gut_mags_recovered": len(mag_sum_df),
        "infant_gut_mags": mag_sum_df.to_dict(orient="records") if not mag_sum_df.empty else [],
        "non_redundant_95pct_gene_catalog_orfs": n_genes_95,
        "warm_queries_0B": warm_queries,
    }
    (out_dir / "exp5_ferretti2018_summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
    shutil.rmtree(fq_dir, ignore_errors=True)
    shutil.rmtree(clean_fq_dir, ignore_errors=True)
    print("[EXP5] COMPLETE! Wrote exp5_ferretti2018_summary.json")


if __name__ == "__main__":
    main()
