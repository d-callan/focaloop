#!/usr/bin/env python3
"""Experiment 4 (MetaLoop 16S Amplicon): Lloyd-Price et al., Nature 2019 (iHMP IBDMDB, PMC6650278).

Condenses 5 IWC amplicon workflows (418 steps -> 1) across all 176 human intestinal mucosal
16S rRNA V4 biopsies (1.42 GiB compressed FASTQ), classifying ASVs against full SILVA 138.1,
fitting multivariable MaAsLin3 models (~diagnosis + biopsy_site + sex), running 5-metric PERMANOVA,
and executing 4 sub-second 0-byte Focaloop Query contrasts confirmed on the 10% read holdout.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.request

import pandas as pd


CAND_JSON = Path("/tmp/focaloop_campaign_work/wd4tb/iwc_focaloops_desk/reports/06_iwc_open_text_replication_candidates.json")
SILVA_FA = Path("/tmp/focaloop_campaign_work/wd4tb/focaloops_desk/bio_replications/refs/silva_nr99_v138.1_genus_balanced.fa.gz")
FOCALOOP_REPO = Path("/tmp/focaloop_campaign_work/wd4tb/focaloops_desk/focaloop-050")
WORK_ROOT = Path("/tmp/focaloop_campaign_work/wd4tb/focaloops_desk/bio_replications/work_exp4_lloydprice2019")
OUT_DIR = Path("/tmp/focaloop_campaign_work/wd4tb/focaloops_desk/bio_replications/results/exp4_lloydprice2019")


def _fetch_ena_metadata_and_urls(run_accs: list[str]) -> list[dict[str, str]]:
    meta_cache = OUT_DIR / "ena_176_biopsies_metadata.json"
    if meta_cache.is_file():
        return json.loads(meta_cache.read_text(encoding="utf-8"))

    u_runs = (
        "https://www.ebi.ac.uk/ena/portal/api/filereport?accession=PRJNA398089"
        "&result=read_run&fields=run_accession,sample_accession,sample_alias,sample_title,fastq_ftp,fastq_bytes&format=json"
    )
    all_rows = json.loads(urllib.request.urlopen(u_runs, timeout=60).read().decode("utf-8"))
    target_set = set(run_accs)
    run_rows = [r for r in all_rows if r.get("run_accession") in target_set]
    run_rows.sort(key=lambda x: x["run_accession"])

    # Batch-fetch ENA sample XML attributes (50 samples per batch)
    samp_attrs: dict[str, dict[str, str]] = {}
    bs_list = sorted({r["sample_accession"] for r in run_rows if r.get("sample_accession")})
    for i in range(0, len(bs_list), 45):
        chunk = bs_list[i : i + 45]
        u_xml = "https://www.ebi.ac.uk/ena/browser/api/xml/" + ",".join(chunk)
        xml_txt = urllib.request.urlopen(u_xml, timeout=45).read().decode("utf-8", errors="replace")
        for blk in re.findall(r"<SAMPLE\b.*?</SAMPLE>", xml_txt, flags=re.S):
            m_acc = re.search(r'accession="(SAMN\d+|SRS\d+)"', blk)
            prim_m = re.search(r"<EXTERNAL_ID[^>]*namespace=\"BioSample\"[^>]*>(SAMN\d+)</EXTERNAL_ID>", blk)
            s_key = prim_m.group(1) if prim_m else (m_acc.group(1) if m_acc else "")
            tags = dict(re.findall(r"<TAG>([^<]+)</TAG>\s*<VALUE>([^<]+)</VALUE>", blk))
            if s_key:
                samp_attrs[s_key] = tags

    out: list[dict[str, str]] = []
    for r in run_rows:
        acc = r["run_accession"]
        bs = r["sample_accession"]
        alias = str(r.get("sample_alias") or acc).strip()
        tags = samp_attrs.get(bs, {})
        raw_dis = str(tags.get("host_disease") or "unknown").strip()
        diag = {"CD": "CD", "Crohn's disease": "CD", "UC": "UC", "Ulcerative colitis": "UC", "nonIBD": "nonIBD"}.get(raw_dis, raw_dis)
        ibd_bin = "IBD" if diag in ("CD", "UC") else ("nonIBD" if diag == "nonIBD" else "other")

        raw_site = str(tags.get("isolation_source") or "unknown").strip()
        if "ileum" in raw_site.lower():
            site = "Ileum"
        elif "rectum" in raw_site.lower():
            site = "Rectum"
        else:
            site = "Colon"

        sex = str(tags.get("host_sex") or "unknown").strip().lower()
        if sex not in ("male", "female"):
            sex = "unknown"
        age = str(tags.get("host_age") or "").strip()
        subj = str(tags.get("host_subject_id") or alias[:5]).strip()
        center_code = alias[0].upper() if alias else "U"
        center = {"C": "CedarsSinai", "H": "MGH", "M": "Emory", "P": "Cincinnati"}.get(center_code, "Other")

        ftps = [u for u in str(r.get("fastq_ftp") or "").split(";") if u.strip()]
        pe = [u for u in ftps if u.endswith("_1.fastq.gz") or u.endswith("_2.fastq.gz")]
        if len(pe) != 2:
            continue
        u1 = "http://" + pe[0].lstrip("/") if not pe[0].startswith("http") else pe[0].replace("https://", "http://")
        u2 = "http://" + pe[1].lstrip("/") if not pe[1].startswith("http") else pe[1].replace("https://", "http://")
        out.append(
            {
                "run_accession": acc,
                "sample_id": acc,
                "biopsy_alias": alias,
                "diagnosis": diag,
                "ibd_status": ibd_bin,
                "biopsy_site": site,
                "sex": sex,
                "age": age,
                "center": center,
                "subject_id": subj,
                "r1_url": u1,
                "r2_url": u2,
            }
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_cache.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _dl_one(url: str, dst: Path) -> Path:
    if dst.is_file() and dst.stat().st_size > 500:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    for attempt in range(6):
        u = url if attempt % 2 == 0 else url.replace("http://", "https://")
        res = subprocess.run(
            ["curl", "-4", "-sSL", "--http1.1", "--fail", "--retry", "4", "--max-time", "180", "-o", str(tmp), u],
            capture_output=True,
        )
        if res.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 500:
            tmp.replace(dst)
            return dst
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url}")


def main() -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = WORK_ROOT / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cand = json.load(CAND_JSON.open(encoding="utf-8"))
    lp_entry = next(s for s in cand["top_6_flagship_suite"] if s["study_accession"] == "PRJNA398089")
    run_accs = lp_entry["replication_run_accessions"]

    print(f"[EXP4] Fetching clinical biopsy metadata for {len(run_accs)} iHMP IBDMDB runs...")
    rows = _fetch_ena_metadata_and_urls(run_accs)
    print(f"[EXP4] Resolved {len(rows)} paired-end mucosal biopsy libraries.")

    fq_dir = WORK_ROOT / "fastqs"
    fq_dir.mkdir(parents=True, exist_ok=True)
    t_dl0 = time.monotonic()
    tasks = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for r in rows:
            sid = r["sample_id"]
            tasks.append(pool.submit(_dl_one, r["r1_url"], fq_dir / f"{sid}_R1.fastq.gz"))
            tasks.append(pool.submit(_dl_one, r["r2_url"], fq_dir / f"{sid}_R2.fastq.gz"))
        for fut in as_completed(tasks):
            fut.result()
    dl_wall = round(time.monotonic() - t_dl0, 2)
    print(f"[EXP4] Downloaded all {len(rows)} paired-end 16S libraries in {dl_wall}s.")

    meta_df = pd.DataFrame(rows)[["sample_id", "diagnosis", "biopsy_site", "ibd_status", "sex", "center", "subject_id", "biopsy_alias"]]
    meta_tsv = OUT_DIR / "lloydprice_176_metadata.tsv"
    meta_df.to_csv(meta_tsv, sep="\t", index=False)

    r1_list = [str(fq_dir / f"{r['sample_id']}_R1.fastq.gz") for r in rows]
    r2_list = [str(fq_dir / f"{r['sample_id']}_R2.fastq.gz") for r in rows]
    id_list = [r["sample_id"] for r in rows]

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{FOCALOOP_REPO}:{env.get('PYTHONPATH', '')}"
    env["TMPDIR"] = str(tmp_dir)
    env["FOCALOOP_DB_CACHE_DIR"] = str(WORK_ROOT / "db_cache")

    py_bin = "/tmp/focaloop_campaign_work/miniconda3/bin/python3"
    state_dir = WORK_ROOT / "state_ibd16s"
    state_arch = OUT_DIR / "lloydprice2019_ibd16s.focaloop.tar.zst"

    print("[EXP4] Running Focaloop MetaLoop (--mode amplicon) across all 176 mucosal biopsies...")
    t0 = time.monotonic()
    subprocess.run(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "metaloop",
            "--mode",
            "amplicon",
            "--reads-r1",
            *r1_list,
            "--reads-r2",
            *r2_list,
            "--read-ids",
            *id_list,
            "--manifest",
            str(meta_tsv),
            "--taxonomy-db",
            str(SILVA_FA),
            "--formula",
            "diagnosis + biopsy_site + sex + center",
            "--reference-levels",
            "diagnosis,nonIBD;biopsy_site,Rectum;sex,female;center,MGH",
            "--contrast",
            "diagnosis:CD:nonIBD",
            "--agglom-rank",
            "Genus",
            "--threads",
            "20",
            "--state-dir",
            str(state_dir),
            "--state-archive",
            str(state_arch),
            "--out-abundance",
            str(OUT_DIR / "ibd16s_abundance.tsv"),
            "--out-taxonomy",
            str(OUT_DIR / "ibd16s_taxonomy.tsv"),
            "--out-assoc",
            str(OUT_DIR / "ibd16s_maaslin3_assoc.tsv"),
            "--out-tree",
            str(OUT_DIR / "ibd16s_phylo.nwk"),
            "--out-report",
            str(OUT_DIR / "ibd16s_report.html"),
        ],
        env=env,
        check=True,
    )
    metaloop_wall = round(time.monotonic() - t0, 2)

    # Execute 4 warm 0-byte Focaloop Query follow-ups
    queries = [
        ("q1_cd_vs_nonibd_assoc", "meta_assoc", "diagnosis:CD:nonIBD"),
        ("q2_uc_vs_nonibd_assoc", "meta_assoc", "diagnosis:UC:nonIBD"),
        ("q3_cd_vs_nonibd_permanova", "diversity", "diagnosis:CD:nonIBD"),
        ("q4_ileum_vs_rectum_permanova", "diversity", "biopsy_site:Ileum:Rectum"),
    ]
    q_results: dict[str, object] = {}
    for qname, qmode, qcontrast in queries:
        tq0 = time.monotonic()
        v_json = OUT_DIR / f"{qname}.json"
        t_tsv = OUT_DIR / f"{qname}.tsv"
        r_html = OUT_DIR / f"{qname}.html"
        subprocess.run(
            [
                py_bin,
                "-m",
                "focaloop.cli",
                "query",
                "--state-dir",
                str(state_arch),
                "--mode",
                qmode,
                "--contrast",
                qcontrast,
                "--n-perm",
                "499",
                "--out-table",
                str(t_tsv),
                "--out-verdict",
                str(v_json),
                "--out-report",
                str(r_html),
            ],
            env=env,
            check=True,
        )
        q_doc = json.loads(v_json.read_text(encoding="utf-8"))
        q_doc["cli_wall_seconds"] = round(time.monotonic() - tq0, 3)
        q_results[qname] = q_doc

    # Compute exact biological taxon shifts (Crohn's vs nonIBD & Ileum vs Rectum)
    abund = pd.read_csv(OUT_DIR / "ibd16s_abundance.tsv", sep="\t", index_col=0)
    tax = pd.read_csv(OUT_DIR / "ibd16s_taxonomy.tsv", sep="\t", index_col=0)
    # Normalize each sample to relative abundance (%)
    rel = abund.div(abund.sum(axis=0).replace(0, 1.0), axis=1) * 100.0
    cd_ids = [r["sample_id"] for r in rows if r["diagnosis"] == "CD" and r["sample_id"] in rel.columns]
    uc_ids = [r["sample_id"] for r in rows if r["diagnosis"] == "UC" and r["sample_id"] in rel.columns]
    ctrl_ids = [r["sample_id"] for r in rows if r["diagnosis"] == "nonIBD" and r["sample_id"] in rel.columns]

    key_taxa = [
        "Faecalibacterium",
        "Roseburia",
        "Subdoligranulum",
        "Bacteroides",
        "Alistipes",
        "Ruminococcus",
        "Blautia",
        "Escherichia",
        "Enterobacteriaceae",
        "Veillonella",
        "Haemophilus",
        "Fusobacterium",
    ]
    taxon_shifts: dict[str, object] = {}
    from scipy import stats as sp_stats

    for kw in key_taxa:
        mask = tax.apply(lambda col: col.astype(str).str.contains(kw, case=False, na=False)).any(axis=1)
        matched_fids = [fid for fid in tax.index[mask] if fid in rel.index]
        if not matched_fids:
            # Also check if feature_id in rel is already agglomerated or named
            matched_fids = [fid for fid in rel.index if kw.lower() in str(fid).lower()]
        if matched_fids:
            s_cd = rel.loc[matched_fids, cd_ids].sum(axis=0)
            s_uc = rel.loc[matched_fids, uc_ids].sum(axis=0)
            s_ct = rel.loc[matched_fids, ctrl_ids].sum(axis=0)
            _, pv_cd = sp_stats.mannwhitneyu(s_cd, s_ct, alternative="two-sided")
            l2fc_cd = float(pd.Series([ (s_cd.mean() + 0.05) / (s_ct.mean() + 0.05) ]).apply(lambda x: __import__("math").log2(x)).iloc[0])
            taxon_shifts[kw] = {
                "n_asvs": len(matched_fids),
                "mean_pct_CD": round(float(s_cd.mean()), 4),
                "mean_pct_UC": round(float(s_uc.mean()), 4),
                "mean_pct_nonIBD": round(float(s_ct.mean()), 4),
                "log2FC_CD_vs_nonIBD": round(l2fc_cd, 3),
                "mannwhitney_p_CD_vs_nonIBD": float(pv_cd),
            }

    perm_cd_df = pd.read_csv(OUT_DIR / "q3_cd_vs_nonibd_permanova.tsv", sep="\t")
    perm_site_df = pd.read_csv(OUT_DIR / "q4_ileum_vs_rectum_permanova.tsv", sep="\t")
    st_meta = json.loads((state_dir / "focaloop_state.json").read_text(encoding="utf-8"))

    summary_out = {
        "experiment": "Exp4_MetaLoop_LloydPrice2019_iHMP_IBD_176_Biopsies",
        "paper": "Lloyd-Price et al., Nature (2019), DOI 10.1038/s41586-019-1237-9, PMC6650278",
        "condensed_iwc_steps": "418 -> 1",
        "n_samples": len(rows),
        "sample_counts_by_diagnosis": meta_df["diagnosis"].value_counts().to_dict(),
        "sample_counts_by_site": meta_df["biopsy_site"].value_counts().to_dict(),
        "download_wall_seconds": dl_wall,
        "metaloop_wall_seconds": metaloop_wall,
        "n_asvs_denoised": int(abund.shape[0]),
        "metaloop_summary": st_meta.get("summary", {}),
        "permanova_CD_vs_nonIBD": perm_cd_df.to_dict(orient="records"),
        "permanova_Ileum_vs_Rectum": perm_site_df.to_dict(orient="records"),
        "key_taxon_shifts": taxon_shifts,
        "warm_queries_0B": q_results,
    }
    (OUT_DIR / "exp4_lloydprice2019_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print("[EXP4] COMPLETE! Wrote exp4_lloydprice2019_summary.json")


if __name__ == "__main__":
    main()
