"""Ultrareview WS4b regression & statistical calibration suite for Focaloop ChromatinLoop."""

from __future__ import annotations

import gzip
import io
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pytest

from focaloop.chromatinloop import diff_peaks, hic3d, io_formats, runner
from focaloop.chromatinloop.diff_peaks import (
    fit_differential_peaks,
    run_chromatinloop_warm_query,
    validate_design_formula,
)
from focaloop.chromatinloop.runner import _jaccard_peaks, run_chromatinloop_galaxy
from focaloop.engine import write_json
from focaloop.hooks import HypothesisLedger, partition_biological_holdout
from focaloop.ops import run_query
from focaloop.state import FocaloopStateStore


def _revcomp(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def test_ws4b_1_2_pydeseq2_3v3_300_peaks_and_spikein_size_factors_preserved(monkeypatch):
    """1 & 2: Real PyDESeq2 3v3 (300 peaks) succeeds without TypeError (0.4.12 & >=0.5) and preserves custom spike-in size factors in dds.obsm['size_factors']."""
    import pydeseq2
    from pydeseq2.ds import DeseqStats as RealDeseqStats

    assert pydeseq2.__version__  # Real pydeseq2 must be installed and active

    rng = np.random.default_rng(20261201)
    n_peaks = 300
    sids = ["t1", "t2", "t3", "c1", "c2", "c3"]
    # Equal raw in-peak counts (~120) across all 6 samples -> median-of-ratios would give ~[1.0, 1.0, ...] (LFC ~ 0)
    raw = rng.poisson(120, size=(n_peaks, 6))
    # Plant 15 strongly up-regulated peaks on top of global 2x chromatin loss
    raw[:15, :3] = rng.poisson(480, size=(15, 3))
    counts_df = pd.DataFrame(
        {
            "peak_id": [f"pk_{i:04d}" for i in range(n_peaks)],
            "chrom": ["chr1"] * n_peaks,
            "start": np.arange(n_peaks, dtype=int) * 1000,
            "end": np.arange(n_peaks, dtype=int) * 1000 + 400,
        }
    )
    for j, sid in enumerate(sids):
        counts_df[sid] = raw[:, j]

    # Spike-in counts [1000, 2000, 3000, 1000, 1000, 1000] -> geometric-mean normalized sf = [0.74, 1.48, 2.23, ...]
    spike_counts = np.array([1000.0, 2000.0, 3000.0, 1000.0, 1000.0, 1000.0], dtype=np.float64)
    expected_sf = spike_counts / math.exp(float(np.mean(np.log(spike_counts))))
    assert np.allclose(np.round(expected_sf[:3], 2), [0.74, 1.48, 2.23], atol=0.01)

    meta_df = pd.DataFrame(
        {
            "sample_id": sids,
            "condition": ["treated"] * 3 + ["control"] * 3,
            "spike_dedup_fragments": spike_counts,
            "dedup_fragments": [50_000] * 6,
        }
    )

    # Enforce strict pydeseq2 0.4.12 DeseqStats.__init__ signature (rejects n_cpus kwarg with TypeError!)
    class Strict0412DeseqStats(RealDeseqStats):
        def __init__(
            self,
            dds,
            contrast=None,
            alpha=0.05,
            cooks_filter=True,
            independent_filter=True,
            prior_LFC_var=None,
            lfc_null=0.0,
            alt_hypothesis=None,
            inference=None,
            quiet=False,
        ):
            super().__init__(
                dds,
                contrast=contrast,
                alpha=alpha,
                cooks_filter=cooks_filter,
                independent_filter=independent_filter,
                prior_LFC_var=prior_LFC_var,
                lfc_null=lfc_null,
                alt_hypothesis=alt_hypothesis,
                inference=inference,
                quiet=quiet,
            )

    import pydeseq2.ds as pds_mod

    monkeypatch.setattr(pds_mod, "DeseqStats", Strict0412DeseqStats)

    de_df, dds = fit_differential_peaks(
        counts_df,
        meta_df,
        contrast="condition:treated:control",
        design="~condition",
        normalization="spikein",
        n_cpus=2,
        return_dds=True,
    )
    assert dds is not None
    assert de_df.attrs["diff_method"] == "PyDESeq2"
    assert de_df.attrs["size_factor_mode"] == "spikein"
    assert len(de_df) == n_peaks

    # Verify custom spike-in size factors were preserved in dds.obsm['size_factors'] (NOT overwritten by ~[1.01, 1.01, ...]!)
    obsm_sf = np.asarray(dds.obsm["size_factors"], dtype=np.float64)
    obs_sf = np.asarray(dds.obs["size_factors"], dtype=np.float64)
    assert obsm_sf.shape == (6,)
    assert np.allclose(obsm_sf, expected_sf, rtol=1e-5, atol=1e-6)
    assert np.allclose(obs_sf, expected_sf, rtol=1e-5, atol=1e-6)
    assert not np.allclose(obsm_sf, np.ones(6), atol=0.15)

    # Background peaks (indices 15..299) had equal raw counts (~120), so log2((1 + 1/2 + 1/3)/3) = log2(11/18) ~= -0.71
    # whereas median-of-ratios ('rip') without spike-in size factors yields ~ 0.0!
    bg_sub = de_df[~de_df["peak_id"].isin([f"pk_{i:04d}" for i in range(15)])]
    assert -0.85 <= float(bg_sub["log2FoldChange"].median()) <= -0.58
    de_rip = fit_differential_peaks(
        counts_df, meta_df, contrast="condition:treated:control", design="~condition", normalization="rip", n_cpus=1
    )
    bg_rip = de_rip[~de_rip["peak_id"].isin([f"pk_{i:04d}" for i in range(15)])]
    assert abs(float(bg_rip["log2FoldChange"].median())) < 0.10

    # Explicit normalization='spikein' without spike-in counts or with zero counts MUST raise ValueError
    meta_zero_spike = meta_df.copy()
    meta_zero_spike.loc[2, "spike_dedup_fragments"] = 0
    with pytest.raises(ValueError, match="spikein"):
        fit_differential_peaks(
            counts_df, meta_zero_spike, contrast="condition:treated:control", normalization="spikein", n_cpus=1
        )
    meta_no_spike = meta_df.drop(columns=["spike_dedup_fragments"])
    with pytest.raises(ValueError, match="spikein"):
        fit_differential_peaks(
            counts_df, meta_no_spike, contrast="condition:treated:control", normalization="spikein", n_cpus=1
        )


def test_ws4b_3_small_n_1v1_descriptive_only_and_2v2_3v3_null_calibration(monkeypatch):
    """3: 1v1 returns NaN padj (0 false DARs on 2,000 null peaks at disp=0.2); 2v2 and 3v3 null cohorts control false positives."""
    rng = np.random.default_rng(20261202)
    n_peaks = 2000
    disp = 0.20
    n_nb = 1.0 / disp
    mu_vec = rng.uniform(25.0, 350.0, size=(n_peaks, 1))

    # 3a. 1v1 unreplicated null cohort (2,000 peaks at true biological dispersion 0.2)
    raw_1v1 = rng.negative_binomial(n_nb, n_nb / (n_nb + np.repeat(mu_vec, 2, axis=1)))
    df_1v1 = pd.DataFrame(
        {
            "peak_id": [f"null_{i}" for i in range(n_peaks)],
            "chrom": ["chr1"] * n_peaks,
            "start": np.arange(n_peaks) * 500,
            "end": np.arange(n_peaks) * 500 + 300,
            "t1": raw_1v1[:, 0],
            "c1": raw_1v1[:, 1],
        }
    )
    meta_1v1 = pd.DataFrame(
        {"sample_id": ["t1", "c1"], "condition": ["treated", "control"], "dedup_fragments": [200_000, 200_000]}
    )
    res_1v1 = fit_differential_peaks(df_1v1, meta_1v1, contrast="condition:treated:control", n_cpus=1)
    assert res_1v1.attrs["diff_method"] == "descriptive_lfc_no_replicates"
    assert bool(res_1v1["pvalue"].isna().all())
    assert bool(res_1v1["padj"].isna().all())
    assert int((res_1v1["padj"].fillna(1.0) < 0.05).sum()) == 0

    # 3b. 2v2 and 3v3 null cohorts under both PyDESeq2 and EB-Moderated-t fallback
    for n_rep in (2, 3):
        n_s = 2 * n_rep
        sids = [f"t{i}" for i in range(1, n_rep + 1)] + [f"c{i}" for i in range(1, n_rep + 1)]
        sf_sim = np.array([0.85, 1.18] * n_rep, dtype=np.float64)[:n_s]
        sf_sim /= math.exp(float(np.mean(np.log(sf_sim))))
        lam = mu_vec * sf_sim[None, :]
        raw_sim = rng.negative_binomial(n_nb, n_nb / (n_nb + lam))
        df_sim = pd.DataFrame(
            {
                "peak_id": [f"null_{i}" for i in range(n_peaks)],
                "chrom": ["chr1"] * n_peaks,
                "start": np.arange(n_peaks) * 500,
                "end": np.arange(n_peaks) * 500 + 300,
            }
        )
        for j, s in enumerate(sids):
            df_sim[s] = raw_sim[:, j]
        meta_sim = pd.DataFrame(
            {
                "sample_id": sids,
                "condition": ["treated"] * n_rep + ["control"] * n_rep,
                "dedup_fragments": (sf_sim * 200_000.0).astype(int),
            }
        )

        # Real PyDESeq2
        de_pyd = fit_differential_peaks(df_sim, meta_sim, contrast="condition:treated:control", n_cpus=1)
        assert de_pyd.attrs["diff_method"] == "PyDESeq2"
        assert int((de_pyd["padj"].fillna(1.0) < 0.05).sum()) <= 3

        # Moderated-t fallback (when pydeseq2 is unavailable)
        import builtins

        real_import = builtins.__import__

        def _no_pydeseq2(name, *args, **kwargs):
            if name == "pydeseq2" or name.startswith("pydeseq2."):
                raise ImportError("simulated missing pydeseq2")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _no_pydeseq2)
        try:
            de_eb = fit_differential_peaks(df_sim, meta_sim, contrast="condition:treated:control", n_cpus=1)
        finally:
            monkeypatch.setattr(builtins, "__import__", real_import)

        assert de_eb.attrs["diff_method"] == "EB-Moderated-t"
        assert float(de_eb.attrs["moderated_df"]) > float(n_s - 2)
        p_rate = float((de_eb["pvalue"] < 0.05).mean())
        assert p_rate <= 0.070, f"{n_rep}v{n_rep} EB-Moderated-t null p<0.05 rate too high: {p_rate:.4f}"
        assert int((de_eb["padj"].fillna(1.0) < 0.05).sum()) <= 2


def test_ws4b_4_holdout_molecule_split_never_confirms_vs_4v4_biological_holdout(tmp_path):
    """4: 90/10 same-library molecule split sets confirmed=False (0/20 under null); 4v4 biological_sample holdout confirms planted DARs and controls null."""
    rng = np.random.default_rng(20261204)
    n_peaks = 150
    disp = 0.20
    n_nb = 1.0 / disp

    # 4a. 20 biological-null runs on 3v3 with 90/10 binomial molecule split of the SAME biological libraries
    false_conf_tech = 0
    sids_3v3 = ["t1", "t2", "t3", "c1", "c2", "c3"]
    for run_i in range(20):
        st_dir = tmp_path / f"null_tech_{run_i}"
        st_dir.mkdir()
        mu_p = rng.uniform(40.0, 250.0, size=(n_peaks, 1))
        full_cnt = rng.negative_binomial(n_nb, n_nb / (n_nb + np.repeat(mu_p, 6, axis=1)))
        disc_cnt = rng.binomial(full_cnt, 0.90)
        hold_cnt = full_cnt - disc_cnt

        c_df = pd.DataFrame(
            {
                "peak_id": [f"pk{k}" for k in range(n_peaks)],
                "chrom": ["chr1"] * n_peaks,
                "start": np.arange(n_peaks) * 600,
                "end": np.arange(n_peaks) * 600 + 300,
            }
        )
        for j, s in enumerate(sids_3v3):
            c_df[s] = full_cnt[:, j]

        h_rows = []
        for k in range(n_peaks):
            r_d = {"peak_id": f"pk{k}", "partition": "discovery", **{s: int(disc_cnt[k, j]) for j, s in enumerate(sids_3v3)}}
            r_h = {"peak_id": f"pk{k}", "partition": "holdout", **{s: int(hold_cnt[k, j]) for j, s in enumerate(sids_3v3)}}
            h_rows.extend([r_d, r_h])
        h_df = pd.DataFrame(h_rows)
        m_df = pd.DataFrame(
            {
                "sample_id": sids_3v3,
                "sample": sids_3v3,
                "condition": ["treated"] * 3 + ["control"] * 3,
                "dedup_fragments": full_cnt.sum(axis=0),
                "discovery_fragments": disc_cnt.sum(axis=0),
                "holdout_fragments": hold_cnt.sum(axis=0),
            }
        )
        c_df.to_parquet(st_dir / "peak_counts.parquet", index=False)
        h_df.to_parquet(st_dir / "peak_counts_holdout.parquet", index=False)
        m_df.to_parquet(st_dir / "sample_metadata.parquet", index=False)
        meta_doc = {"engine": "chromatinloop", "assay": "atac", "design": "~condition", "normalization": "rip"}
        write_json(st_dir / "state_meta.json", meta_doc)

        q_out = run_chromatinloop_warm_query(
            state_dir=st_dir,
            meta=meta_doc,
            contrast="condition:treated:control",
            actor="null_sim",
            out_table=st_dir / "q.tsv",
            out_verdict=st_dir / "q.json",
        )
        assert q_out["verdict"]["holdout_kind"] == "technical_split"
        if q_out["verdict"]["confirmed"]:
            false_conf_tech += 1

    assert false_conf_tech == 0, f"Expected 0/20 false confirmations on technical molecule split, got {false_conf_tech}/20"

    # 4b. 4v4 biological_sample holdout under null (20 runs) vs planted true DARs
    sids_4v4 = [f"t{i}" for i in range(1, 5)] + [f"c{i}" for i in range(1, 5)]
    disc_map, hold_map, hkind = partition_biological_holdout(
        {"treated": sids_4v4[:4], "control": sids_4v4[4:]}
    )
    assert hkind == "biological_sample"
    assert len(disc_map["treated"]) == 3 and len(hold_map["treated"]) == 1

    false_conf_bio = 0
    for run_i in range(20):
        st_dir = tmp_path / f"null_bio_{run_i}"
        st_dir.mkdir()
        mu_p = rng.uniform(40.0, 250.0, size=(n_peaks, 1))
        full_cnt = rng.negative_binomial(n_nb, n_nb / (n_nb + np.repeat(mu_p, 8, axis=1)))
        c_df = pd.DataFrame(
            {
                "peak_id": [f"pk{k}" for k in range(n_peaks)],
                "chrom": ["chr1"] * n_peaks,
                "start": np.arange(n_peaks) * 600,
                "end": np.arange(n_peaks) * 600 + 300,
            }
        )
        for j, s in enumerate(sids_4v4):
            c_df[s] = full_cnt[:, j]
        hold_set = set(hold_map["treated"]) | set(hold_map["control"])
        m_df = pd.DataFrame(
            {
                "sample_id": sids_4v4,
                "sample": sids_4v4,
                "condition": ["treated"] * 4 + ["control"] * 4,
                "holdout_role": ["holdout" if s in hold_set else "discovery" for s in sids_4v4],
                "dedup_fragments": full_cnt.sum(axis=0),
            }
        )
        c_df.to_parquet(st_dir / "peak_counts.parquet", index=False)
        m_df.to_parquet(st_dir / "sample_metadata.parquet", index=False)
        meta_doc = {"engine": "chromatinloop", "assay": "atac", "design": "~condition", "normalization": "rip"}
        write_json(st_dir / "state_meta.json", meta_doc)

        q_out = run_chromatinloop_warm_query(
            state_dir=st_dir,
            meta=meta_doc,
            contrast="condition:treated:control",
            actor="null_bio_sim",
            out_table=st_dir / "q.tsv",
            out_verdict=st_dir / "q.json",
        )
        assert q_out["verdict"]["holdout_kind"] == "biological_sample"
        if q_out["verdict"]["confirmed"]:
            false_conf_bio += 1

    assert false_conf_bio <= 1, f"4v4 biological holdout inflated null confirmations: {false_conf_bio}/20"

    # 4c. 4v4 cohort with planted true differential peaks MUST confirm (`confirmed is True`)
    st_planted = tmp_path / "planted_bio_4v4"
    st_planted.mkdir()
    mu_base = rng.uniform(50.0, 200.0, size=(n_peaks, 1))
    planted_cnt = rng.negative_binomial(n_nb, n_nb / (n_nb + np.repeat(mu_base, 8, axis=1)))
    # Plant strong biological opening at pk0..pk4 across ALL 4 independent treated biological replicates
    planted_cnt[:5, :4] = rng.negative_binomial(n_nb, n_nb / (n_nb + 900.0), size=(5, 4))
    planted_cnt[:5, 4:] = rng.negative_binomial(n_nb, n_nb / (n_nb + 35.0), size=(5, 4))
    c_pl = pd.DataFrame(
        {
            "peak_id": [f"pk{k}" for k in range(n_peaks)],
            "chrom": ["chr1"] * n_peaks,
            "start": np.arange(n_peaks) * 600,
            "end": np.arange(n_peaks) * 600 + 300,
            "nearest_gene": [f"GENE_{k}" for k in range(n_peaks)],
            "distance_to_tss": [0.0] * n_peaks,
        }
    )
    for j, s in enumerate(sids_4v4):
        c_pl[s] = planted_cnt[:, j]
    hold_set = set(hold_map["treated"]) | set(hold_map["control"])
    m_pl = pd.DataFrame(
        {
            "sample_id": sids_4v4,
            "sample": sids_4v4,
            "condition": ["treated"] * 4 + ["control"] * 4,
            "holdout_role": ["holdout" if s in hold_set else "discovery" for s in sids_4v4],
            "dedup_fragments": planted_cnt.sum(axis=0),
        }
    )
    c_pl.to_parquet(st_planted / "peak_counts.parquet", index=False)
    m_pl.to_parquet(st_planted / "sample_metadata.parquet", index=False)
    meta_doc = {"engine": "chromatinloop", "assay": "atac", "design": "~condition", "normalization": "rip"}
    write_json(st_planted / "state_meta.json", meta_doc)

    q_planted = run_chromatinloop_warm_query(
        state_dir=st_planted,
        meta=meta_doc,
        contrast="condition:treated:control",
        actor="planted_test",
        out_table=st_planted / "q.tsv",
        out_verdict=st_planted / "q.json",
    )
    assert q_planted["verdict"]["holdout_kind"] == "biological_sample"
    assert q_planted["verdict"]["confirmed"] is True
    assert q_planted["top_peak"] in {f"pk{k}" for k in range(5)}


def test_ws4b_5_design_c_batch_dots_hyphens_and_pre_alignment_validation(tmp_path, monkeypatch):
    """5: '~C(batch) + condition' (and '.'/'-' column names) parses & runs cleanly; invalid design fails BEFORE alignment."""
    rng = np.random.default_rng(20261205)
    sids = ["t1", "t2", "t3", "c1", "c2", "c3"]
    n_peaks = 80
    # Batch 2 has 3x counts across all peaks; peak 0 has true 6x treated opening
    batch_mult = np.array([1.0, 3.0, 1.0, 1.0, 3.0, 3.0])
    base = rng.uniform(50.0, 150.0, size=(n_peaks, 1)) * batch_mult[None, :]
    raw = rng.poisson(base)
    raw[0, :3] = rng.poisson(450.0 * batch_mult[:3])
    raw[0, 3:] = rng.poisson(45.0 * batch_mult[3:])

    counts_df = pd.DataFrame(
        {
            "peak_id": [f"pk{i}" for i in range(n_peaks)],
            "chrom": ["chr1"] * n_peaks,
            "start": np.arange(n_peaks) * 500,
            "end": np.arange(n_peaks) * 500 + 300,
        }
    )
    for j, s in enumerate(sids):
        counts_df[s] = raw[:, j]

    meta_df = pd.DataFrame(
        {
            "sample_id": sids,
            "condition": ["treated"] * 3 + ["control"] * 3,
            "batch": ["B1", "B2", "B1", "B1", "B2", "B2"],
            "seq.run-batch": ["r.1", "r-2", "r.1", "r.1", "r-2", "r-2"],
            "dedup_fragments": raw.sum(axis=0),
        }
    )

    factors_1 = validate_design_formula("~C(batch) + condition", meta_df, "condition:treated:control")
    assert factors_1 == ["batch", "condition"]
    de_1 = fit_differential_peaks(
        counts_df, meta_df, contrast="condition:treated:control", design="~C(batch) + condition", normalization="rip", n_cpus=1
    )
    assert de_1.attrs["diff_method"] == "PyDESeq2"
    assert de_1.iloc[0]["peak_id"] == "pk0" and float(de_1.iloc[0]["padj"]) < 0.01

    de_2 = fit_differential_peaks(
        counts_df,
        meta_df,
        contrast="condition:treated:control",
        design="~C(seq.run-batch) + condition",
        normalization="rip",
        n_cpus=1,
    )
    assert de_2.attrs["diff_method"] == "PyDESeq2"
    assert de_2.iloc[0]["peak_id"] == "pk0"

    # Pre-alignment validation: `_select_1d_aligner` must NEVER be called if design formula is invalid/missing covariate
    ref_fa = tmp_path / "ref.fa"
    ref_fa.write_text(">chr1\n" + "ACGT" * 1000 + "\n", encoding="utf-8")
    fq1 = tmp_path / "a_R1.fq"
    fq2 = tmp_path / "a_R2.fq"
    fq1.write_text("@r1\n" + "ACGT" * 12 + "\n+\n" + "I" * 48 + "\n", encoding="utf-8")
    fq2.write_text("@r1\n" + "ACGT" * 12 + "\n+\n" + "I" * 48 + "\n", encoding="utf-8")

    aligner_called = []

    def _boom_aligner(*a, **kw):
        aligner_called.append(True)
        raise AssertionError("Aligner selection was reached before design validation!")

    monkeypatch.setattr(runner, "_select_1d_aligner", _boom_aligner)
    with pytest.raises(ValueError, match="not found|Invalid design"):
        run_chromatinloop_galaxy(
            assay="atac",
            ref_fasta=ref_fa,
            reads_r1=[str(fq1), str(fq1)],
            reads_r2=[str(fq2), str(fq2)],
            read_ids=["t1", "t2"],
            group_b_r1=[str(fq1), str(fq1)],
            group_b_r2=[str(fq2), str(fq2)],
            group_b_ids=["c1", "c2"],
            design="~C(missing_batch) + condition",
            state_dir=tmp_path / "fail_st",
        )
    assert not aligner_called


def test_ws4b_6_juicer_strand_16_space_delimiters_and_malformed_threshold(tmp_path):
    """6: Juicer medium pairs with strand '16' and space delimiters retain 100% (4000/4000) of valid pairs; >5% malformed fails."""
    rng = random.Random(20261206)
    ref_fa = tmp_path / "hic_ref.fa"
    ref_fa.write_text(">chr1\n" + "ACGT" * 25_000 + "\n>chr2\n" + "TGCA" * 20_000 + "\n", encoding="utf-8")

    juicer_file = tmp_path / "merged_nodups_space_str16.txt"
    lines = []
    for i in range(4000):
        # 50%+ rows have strand '16' (standard Juicer merged_nodups reverse flag) and space delimiters
        str1 = "16" if (i % 2 == 0) else "0"
        str2 = "16" if (i % 3 != 0) else "0"
        ch1 = "chr1"
        ch2 = "chr1" if (i % 4 != 0) else "chr2"
        p1 = 1000 + (i * 23) % 90_000
        p2 = 2000 + (i * 37) % (90_000 if ch2 == "chr1" else 70_000)
        lines.append(f"read_{i} {str1} {ch1} {p1} 0 {str2} {ch2} {p2} 1 42 42")
    juicer_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Extensionless .dat copy must also sniff as 'pairs'
    juicer_dat = tmp_path / "dataset_juicer.dat"
    shutil.copyfile(juicer_file, juicer_dat)
    assert io_formats.sniff_compression_and_kind(juicer_dat)[1] == "pairs"

    cool_out = tmp_path / "juicer4000.cool"
    mcool_out = tmp_path / "juicer4000.mcool"
    pairs_out = tmp_path / "juicer4000.pairs.gz"
    meta = run_chromatinloop_galaxy(
        assay="auto",
        ref_fasta=ref_fa,
        pairs_files=[str(juicer_dat)],
        hic_bin_size=10_000,
        min_mapq=20,
        state_dir=tmp_path / "j_state",
        out_cool=cool_out,
        out_mcool=mcool_out,
        out_pairs=pairs_out,
        out_report=tmp_path / "j_rep.html",
    )
    assert meta["assay"] == "hic"
    assert meta["summary"]["total_pairs"] == 4000
    assert meta["summary"]["dedup_valid_pairs"] == 4000
    assert meta["summary"]["malformed_pairs"] == 0
    with h5py.File(cool_out, "r") as hf:
        assert int(hf.attrs["sum"]) == 4000

    # >5% malformed pairs MUST raise ValueError
    bad_juicer = tmp_path / "bad_juicer.txt"
    bad_lines = lines[:90] + ["GARBAGE_ROW_TOO_SHORT"] * 10  # 10% malformed (>5%)
    bad_juicer.write_text("\n".join(bad_lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed"):
        hic3d.run_hic_3d_pipeline(
            ref_fasta=ref_fa,
            chroms=[("chr1", 100_000), ("chr2", 80_000)],
            r1_files=[],
            r2_files=[],
            pairs_inputs=[bad_juicer],
            work_dir=tmp_path / "bad_wd",
            out_cool=tmp_path / "bad.cool",
            out_mcool=None,
            out_pairs_gz=None,
        )


def test_ws4b_7_public_sra_single_25pct_cap_not_double_6_25pct(tmp_path, monkeypatch):
    """7: public_sra / remote manifest with max_byte_fraction=0.25 uses ~25% of archive (NOT 0.25*0.25 = 6.25%!)."""
    rng = random.Random(20261207)
    chr1 = "".join(rng.choices("ACGT", k=60_000))
    ref_fa = tmp_path / "sra_ref.fa"
    ref_fa.write_text(f">chr1\n{chr1}\n", encoding="utf-8")

    # Build a multi-member gzip archive of 8,000 unique read pairs (~3.2 MB compressed across small blocks)
    archive_r1 = tmp_path / "SRR9999991_1.fastq.gz"
    archive_r2 = tmp_path / "SRR9999991_2.fastq.gz"
    n_total_pairs = 12_000
    recs = []
    for i in range(n_total_pairs):
        if i % 2 == 0:
            center = 10_000 + (i % 5) * 9_000
            st = center - 90 + (i % 160)
        else:
            st = 500 + (i * 17) % (len(chr1) - 1000)
        flen = 110 + (i % 75)
        frag = chr1[st : st + flen]
        recs.append((f"sra_{i}", frag[:50], _revcomp(frag[-50:])))
    rng.shuffle(recs)

    def _write_blocked_gz(dst: Path, idx_mate: int) -> bytes:
        q_palette = ["".join(rng.choices("DEFGHIJK", k=50)) for _ in range(64)]
        buf = bytearray()
        for blk_start in range(0, len(recs), 250):
            chunk_txt = "".join(
                f"@{rn}\n{r1 if idx_mate == 1 else r2}\n+\n{q_palette[k & 63]}\n"
                for k, (rn, r1, r2) in enumerate(recs[blk_start : blk_start + 250])
            ).encode("ascii")
            cobj = gzip.compress(chunk_txt, compresslevel=1)
            buf.extend(cobj)
        dst.write_bytes(bytes(buf))
        return bytes(buf)

    bytes_r1 = _write_blocked_gz(archive_r1, 1)
    bytes_r2 = _write_blocked_gz(archive_r2, 2)
    assert len(bytes_r1) > 350_000  # > 5x the 64 KiB floor so 25% Range request is genuinely ~25% of bytes

    url_map = {
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR999/SRR9999991_1.fastq.gz": bytes_r1,
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR999/SRR9999991_2.fastq.gz": bytes_r2,
    }

    class _MockResp:
        def __init__(self, payload: bytes):
            self._payload = payload
            self.headers = {"Content-Type": "application/gzip"}

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=65536):
            for off in range(0, len(self._payload), chunk_size):
                yield self._payload[off : off + chunk_size]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _MockSession:
        def get(self, url, headers=None, stream=True, timeout=60.0):
            data = url_map[url]
            rng_hdr = (headers or {}).get("Range", "")
            if rng_hdr.startswith("bytes=0-"):
                end_b = int(rng_hdr.split("-", 1)[1]) + 1
                data = data[:end_b]
            return _MockResp(data)

    import focaloop.galaxy_runners as gr_mod
    import focaloop.panexpr.manifest as pm_mod

    monkeypatch.setattr(gr_mod, "_ipv4_session", lambda: _MockSession())
    monkeypatch.setattr(gr_mod, "_head_content_length", lambda u, timeout=30.0: len(url_map[u]))
    ena_tsv = (
        "run_accession\tfastq_ftp\tfastq_bytes\n"
        f"SRR9999991\tftp.sra.ebi.ac.uk/vol1/fastq/SRR999/SRR9999991_1.fastq.gz\x3b"
        f"ftp.sra.ebi.ac.uk/vol1/fastq/SRR999/SRR9999991_2.fastq.gz\t{len(bytes_r1)}\x3b{len(bytes_r2)}\n"
    )
    monkeypatch.setattr(pm_mod, "fetch_ena_filereport", lambda acc, timeout=35.0: ena_tsv)

    manifest_tsv = tmp_path / "sra_manifest.tsv"
    manifest_tsv.write_text("sample_id\tcondition\trun_or_url\nsra_s1\ttreated\tSRR9999991\n", encoding="utf-8")

    meta = run_chromatinloop_galaxy(
        assay="atac",
        ref_fasta=ref_fa,
        manifest_path=manifest_tsv,
        disallow_local_manifest_paths=True,
        max_byte_fraction=0.25,
        min_mapq=10,
        threads=2,
        state_dir=tmp_path / "sra_state",
        out_peaks=tmp_path / "sra.narrowPeak",
        out_counts=tmp_path / "sra_counts.tsv",
        out_report=tmp_path / "sra.html",
    )
    dedup_frags = int(meta["samples"][0]["dedup_fragments"])
    # 25% of 12,000 unique pairs is ~3,000 fragments (double-capped 6.25% would be ~750 fragments!)
    assert 2_200 <= dedup_frags <= 3_800, f"Expected ~3,000 fragments (25% of 12,000), got {dedup_frags}"
    assert 20.0 <= float(meta["summary"]["effective_archive_pct"]) <= 30.0
    assert meta["summary"]["stop_reason"] == "max_bytes_pct_cap"


def test_ws4b_8_central_adaptive_1d_atac_early_wave_halt_and_concordance(tmp_path):
    """8: Deep saturated 1D ATAC dataset halts early at wave 2 or 3 (<100% read) with peak Jaccard >=0.85 and DAR LFC r >=0.95 vs full 100% run."""
    rng = random.Random(20261208)
    chr1 = "".join(rng.choices("ACGT", k=110_000))
    chr2 = "".join(rng.choices("ACGT", k=70_000))
    ref_fa = tmp_path / "deep_ref.fa"
    ref_fa.write_text(f">chr1\n{chr1}\n>chr2\n{chr2}\n", encoding="utf-8")

    # Plant 24 regulatory peaks (8 up in treated, 8 down in treated, 8 shared)
    loci: list[tuple[str, int, int, int]] = []
    for k in range(15):
        center = 5000 + k * 6500
        if k < 8:
            loci.append(("chr1", center, 950, 190))  # Up in treated (~ +2.3 LFC)
        else:
            loci.append(("chr1", center, 520, 520))  # Invariant
    for k in range(9):
        center = 5000 + k * 6800
        if k < 8:
            loci.append(("chr2", center, 190, 950))  # Down in treated (~ -2.3 LFC)
        else:
            loci.append(("chr2", center, 520, 520))  # Invariant

    seq_map = {"chr1": chr1, "chr2": chr2}

    def _emit_deep_atac_sample(prefix: Path, is_treated: bool, rep_idx: int) -> tuple[Path, Path]:
        r1_p = Path(f"{prefix}_R1.fastq.gz")
        r2_p = Path(f"{prefix}_R2.fastq.gz")
        local_rng = random.Random(90_000 + (100 if is_treated else 200) + rep_idx)
        pairs: list[tuple[str, str, str]] = []
        rid = 0
        for cname, center, n_trt, n_ctrl in loci:
            sref = seq_map[cname]
            n_target = int(round((n_trt if is_treated else n_ctrl) * (0.96 + 0.04 * rep_idx)))
            for i in range(n_target):
                rid += 1
                # Wide jitter x ATAC NFR (<120 bp) + mononucleosome (~185 bp) lengths avoids artificial coordinate collision
                st = center - 120 + local_rng.randint(0, 180)
                flen = local_rng.randint(72, 114) if (i % 3 != 0) else local_rng.randint(165, 225)
                frag = sref[st : st + flen]
                pairs.append((f"pk{rid}", frag[:50], _revcomp(frag[-50:])))
        # Uniform background (~9,500 pairs -> ~22,780 total pairs/sample >= default 20,000 floor!)
        for _ in range(9_500):
            rid += 1
            cname = "chr1" if local_rng.random() < 0.6 else "chr2"
            sref = seq_map[cname]
            st = local_rng.randint(300, len(sref) - 500)
            flen = local_rng.randint(85, 210)
            frag = sref[st : st + flen]
            pairs.append((f"bg{rid}", frag[:50], _revcomp(frag[-50:])))

        # Shuffle reads uniformly across the stream just like real Illumina tile/lane output
        local_rng.shuffle(pairs)
        with gzip.open(r1_p, "wt", encoding="utf-8", compresslevel=1) as f1, gzip.open(
            r2_p, "wt", encoding="utf-8", compresslevel=1
        ) as f2:
            for qn, s1, s2 in pairs:
                f1.write(f"@{qn}\n{s1}\n+\n{'I' * 50}\n")
                f2.write(f"@{qn}\n{s2}\n+\n{'I' * 50}\n")
        return r1_p, r2_p

    trt_r1, trt_r2, ctrl_r1, ctrl_r2 = [], [], [], []
    for r_i in (1, 2, 3):
        p1, p2 = _emit_deep_atac_sample(tmp_path / f"deep_trt{r_i}", True, r_i)
        trt_r1.append(str(p1))
        trt_r2.append(str(p2))
        q1, q2 = _emit_deep_atac_sample(tmp_path / f"deep_ctrl{r_i}", False, r_i)
        ctrl_r1.append(str(q1))
        ctrl_r2.append(str(q2))

    # 1. Adaptive run (unmodified defaults: min_wave_fragments=20_000, delta_lfc_stop=0.05, schedule [0.25, 0.50, 0.75, 1.0])
    adap_peaks = tmp_path / "adap.narrowPeak"
    adap_de = tmp_path / "adap_de.tsv"
    meta_adap = run_chromatinloop_galaxy(
        assay="atac",
        ref_fasta=ref_fa,
        reads_r1=trt_r1,
        reads_r2=trt_r2,
        read_ids=["t1", "t2", "t3"],
        group_b_r1=ctrl_r1,
        group_b_r2=ctrl_r2,
        group_b_ids=["c1", "c2", "c3"],
        min_mapq=10,
        threads=4,
        state_dir=tmp_path / "adap_state",
        out_peaks=adap_peaks,
        out_counts=tmp_path / "adap_counts.tsv",
        out_de=adap_de,
        out_report=tmp_path / "adap.html",
    )
    sum_a = meta_adap["summary"]
    assert sum_a["stop_reason"] == "converged_frip_and_peaks", f"Got {sum_a['stop_reason']}, telemetry={sum_a['telemetry']}"
    assert sum_a["waves"] in (2, 3), f"Expected early halt at wave 2 or 3, got {sum_a['waves']} ({sum_a['telemetry']})"
    pct_read = float(sum_a["telemetry"][-1]["pct_streamed"])
    assert pct_read < 90.0, f"Expected <100% read on early halt, got {pct_read}%"

    # 2. Full 100% single-pass reference run on identical FASTQs
    full_peaks = tmp_path / "full.narrowPeak"
    full_de = tmp_path / "full_de.tsv"
    run_chromatinloop_galaxy(
        assay="atac",
        ref_fasta=ref_fa,
        reads_r1=trt_r1,
        reads_r2=trt_r2,
        read_ids=["t1", "t2", "t3"],
        group_b_r1=ctrl_r1,
        group_b_r2=ctrl_r2,
        group_b_ids=["c1", "c2", "c3"],
        min_mapq=10,
        min_wave_fragments=10_000_000,
        threads=4,
        state_dir=tmp_path / "full_state",
        out_peaks=full_peaks,
        out_counts=tmp_path / "full_counts.tsv",
        out_de=full_de,
        out_report=tmp_path / "full.html",
    )

    jacc_vs_full = _jaccard_peaks(adap_peaks, full_peaks)
    assert jacc_vs_full >= 0.85, f"Expected peak Jaccard >= 0.85 vs full 100% run, got {jacc_vs_full:.4f}"

    df_a = pd.read_csv(adap_de, sep="\t")
    df_f = pd.read_csv(full_de, sep="\t")
    # Match overlapping consensus peaks between adaptive early-stop and full 100% run
    matched_a, matched_f = [], []
    for _, ra in df_a.iterrows():
        sub_f = df_f[
            (df_f["chrom"] == ra["chrom"])
            & (df_f["end"] > int(ra["start"]))
            & (df_f["start"] < int(ra["end"]))
        ]
        if not sub_f.empty:
            matched_a.append(float(ra["log2FoldChange"]))
            matched_f.append(float(sub_f.iloc[0]["log2FoldChange"]))
    assert len(matched_a) >= 20
    r_lfc = float(np.corrcoef(matched_a, matched_f)[0, 1])
    assert r_lfc >= 0.95, f"Expected DAR log2FC correlation r >= 0.95 vs full 100% run, got {r_lfc:.4f}"


def test_ws4b_extra_assay_auto_bam_microc_group_bw_spikein_consensus_50pct_and_coord_bam(tmp_path, monkeypatch, capsys):
    """Verify assay=auto (BAM SE/PE ChIP vs ATAC + Micro-C FASTQ), group BigWig spikein scaling, >=50% consensus overlap, coord-bam MQ/FR parity, and log sanitization."""
    chrom_bin, _ = runner.ensure_chromatinloop_bins()
    rng = random.Random(20261209)
    chr1 = "".join(rng.choices("ACGT", k=50_000))
    chr2 = "".join(rng.choices("ACGT", k=40_000))
    spike = "".join(rng.choices("ACGT", k=10_000))
    ref_fa = tmp_path / "g.fa"
    ref_fa.write_text(f">chr1\n{chr1}\n>chr2\n{chr2}\n", encoding="utf-8")
    spike_fa = tmp_path / "sp.fa"
    spike_fa.write_text(f">sp1\n{spike}\n", encoding="utf-8")

    # 1. BAM assay=auto: SE BAM -> 'chip', unimodal 210bp PE BAM -> 'chip', bimodal NFR+mono PE BAM -> 'atac'
    def _sam_to_bam(sam_txt: str, out_bam: Path) -> Path:
        subprocess.run(["samtools", "view", "-bS", "-o", str(out_bam), "-"], input=sam_txt.encode("utf-8"), check=True)
        return out_bam

    se_sam = ["@HD\tVN:1.6\tSO:coordinate", "@SQ\tSN:chr1\tLN:50000"]
    pe_chip_sam = ["@HD\tVN:1.6\tSO:coordinate", "@SQ\tSN:chr1\tLN:50000"]
    pe_atac_sam = ["@HD\tVN:1.6\tSO:coordinate", "@SQ\tSN:chr1\tLN:50000"]
    for i in range(120):
        pos = 5000 + i * 10
        se_sam.append(f"se{i}\t0\tchr1\t{pos}\t42\t50M\t*\t0\t0\t{'A' * 50}\t{'I' * 50}")
        tlen_chip = 205 + (i % 25)
        pe_chip_sam.append(f"ch{i}\t99\tchr1\t{pos}\t42\t50M\t=\t{pos + tlen_chip - 50}\t{tlen_chip}\t{'A' * 50}\t{'I' * 50}")
        tlen_atac = (85 + (i % 25)) if (i % 2 == 0) else (185 + (i % 20))
        pe_atac_sam.append(f"at{i}\t99\tchr1\t{pos}\t42\t50M\t=\t{pos + tlen_atac - 50}\t{tlen_atac}\t{'A' * 50}\t{'I' * 50}")

    bam_se = _sam_to_bam("\n".join(se_sam) + "\n", tmp_path / "se.bam")
    bam_chip = _sam_to_bam("\n".join(pe_chip_sam) + "\n", tmp_path / "pe_chip.bam")
    bam_atac = _sam_to_bam("\n".join(pe_atac_sam) + "\n", tmp_path / "pe_atac.bam")

    assert runner._detect_assay_from_bam(bam_se, has_spikein=False)[0] == "chip"
    assert runner._detect_assay_from_bam(bam_chip, has_spikein=False)[0] == "chip"
    assert runner._detect_assay_from_bam(bam_chip, has_spikein=True)[0] == "chip"  # ChIP-Rx stays 'chip'!
    assert runner._detect_assay_from_bam(bam_atac, has_spikein=False)[0] == "atac"
    assert runner._detect_assay_from_bam(bam_atac, has_spikein=True)[0] == "cutandrun"

    # 2. Junction-free Micro-C FASTQ (no HindIII/Arima/DpnII motifs!) -> auto-detected as 'hic'
    mc_r1 = tmp_path / "microc_R1.fq.gz"
    mc_r2 = tmp_path / "microc_R2.fq.gz"
    with gzip.open(mc_r1, "wt", encoding="utf-8") as f1, gzip.open(mc_r2, "wt", encoding="utf-8") as f2:
        for i in range(180):
            if i % 3 == 0:
                # Trans chr1 <-> chr2 without any restriction site
                s1 = chr1[1000 + i * 80 : 1050 + i * 80]
                s2 = chr2[1500 + i * 70 : 1550 + i * 70]
            else:
                # Long-range cis (>12 kb) with FF/RR/RF proximity-ligation orientations
                a = 1000 + (i * 90) % 20_000
                b = a + 15_000
                s1 = chr1[a : a + 50]
                s2 = chr1[b : b + 50] if (i % 2 == 0) else _revcomp(chr1[b : b + 50])
            f1.write(f"@mc{i}\n{s1}\n+\n{'I' * 50}\n")
            f2.write(f"@mc{i}\n{s2}\n+\n{'I' * 50}\n")

    meta_mc = run_chromatinloop_galaxy(
        assay="auto",
        ref_fasta=ref_fa,
        reads_r1=[str(mc_r1)],
        reads_r2=[str(mc_r2)],
        read_ids=["microc_1"],
        hic_bin_size=5000,
        min_mapq=10,
        state_dir=tmp_path / "mc_state",
        out_cool=tmp_path / "mc.cool",
        out_report=tmp_path / "mc.html",
    )
    assert meta_mc["assay"] == "hic"
    assert meta_mc["summary"]["chemistry"] == "mnase_dnase"
    assert meta_mc["aligner_version"] != ""

    # 3. Group BigWig spike-in scaling consistency + log sanitization + single_sample_peaks label
    def _boom_cvmfs(*a, **kw):
        raise RuntimeError("404 Client Error: Not Found for url https://example.org/missing.gtf")

    monkeypatch.setattr(runner, "resolve_cvmfs_annotation", _boom_cvmfs)

    # Create 2v2 samples with identical primary peak depth (~120 reads at chr1:10000) but 4x more spike-in in treated
    def _make_sp_fq(prefix: Path, n_sp: int) -> tuple[Path, Path]:
        p1, p2 = Path(f"{prefix}_1.fq"), Path(f"{prefix}_2.fq")
        with open(p1, "w", encoding="utf-8") as f1, open(p2, "w", encoding="utf-8") as f2:
            for i in range(120):
                st = 10_000 + (i % 45) * 2
                frag = chr1[st : st + 135 + (i % 20)]
                f1.write(f"@p{i}\n{frag[:50]}\n+\n{'I' * 50}\n")
                f2.write(f"@p{i}\n{_revcomp(frag[-50:])}\n+\n{'I' * 50}\n")
            for i in range(n_sp):
                st = 400 + i * 35
                frag = spike[st : st + 140 + (i % 15)]
                f1.write(f"@s{i}\n{frag[:50]}\n+\n{'I' * 50}\n")
                f2.write(f"@s{i}\n{_revcomp(frag[-50:])}\n+\n{'I' * 50}\n")
        return p1, p2

    t1a, t1b = _make_sp_fq(tmp_path / "sp_t1", 160)
    t2a, t2b = _make_sp_fq(tmp_path / "sp_t2", 160)
    c1a, c1b = _make_sp_fq(tmp_path / "sp_c1", 40)
    c2a, c2b = _make_sp_fq(tmp_path / "sp_c2", 40)

    bw_sp_dir = tmp_path / "sp_bws"
    rep_sp = tmp_path / "sp.html"
    capsys.readouterr()
    meta_sp = run_chromatinloop_galaxy(
        assay="cutandrun",
        ref_fasta=ref_fa,
        auto_ref_gtf=True,
        spikein_fasta=spike_fa,
        normalization="spikein",
        reads_r1=[str(t1a), str(t2a)],
        reads_r2=[str(t1b), str(t2b)],
        read_ids=["t1", "t2"],
        group_b_r1=[str(c1a), str(c2a)],
        group_b_r2=[str(c1b), str(c2b)],
        group_b_ids=["c1", "c2"],
        min_mapq=10,
        state_dir=tmp_path / "sp_state",
        out_bigwigs_dir=bw_sp_dir,
        out_report=rep_sp,
    )
    captured = capsys.readouterr()
    assert "Client Error" not in captured.out and "error:" not in captured.out.lower()
    assert meta_sp["summary"]["size_factor_mode"] == "spikein"
    assert meta_sp["aligner"] in ("bowtie2", "bwa-mem2", "strobealign", "minimap2")
    assert "spikein" in rep_sp.read_text(encoding="utf-8")

    # Group mean_control.bw max signal MUST be ~4x group mean_treated.bw max signal (NOT equal CPM!)
    w_trt = tmp_path / "m_trt.bdg"
    w_ctl = tmp_path / "m_ctl.bdg"
    io_formats._convert_bigwig_to_wig_pure_python(bw_sp_dir / "mean_treated.bw", w_trt)
    io_formats._convert_bigwig_to_wig_pure_python(bw_sp_dir / "mean_control.bw", w_ctl)
    max_trt = max(float(ln.split("\t")[3]) for ln in w_trt.read_text().splitlines() if ln.strip())
    max_ctl = max(float(ln.split("\t")[3]) for ln in w_ctl.read_text().splitlines() if ln.strip())
    assert 3.0 <= (max_ctl / max(1e-6, max_trt)) <= 5.0, f"Expected ~4x spike-in ratio in group BigWigs, got {max_ctl} vs {max_trt}"

    # Single-sample run labels peak_set_kind == 'single_sample_peaks'
    meta_1s = run_chromatinloop_galaxy(
        assay="cutandrun",
        ref_fasta=ref_fa,
        reads_r1=[str(t1a)],
        reads_r2=[str(t1b)],
        read_ids=["only1"],
        min_mapq=10,
        state_dir=tmp_path / "single_st",
        out_report=tmp_path / "single.html",
    )
    assert meta_1s["summary"]["peak_set_kind"] == "single_sample_peaks"
    assert "Single-Sample Peaks" in (tmp_path / "single.html").read_text(encoding="utf-8")

    # 4. ENCODE >=50% consensus overlap check + --coord-bam MQ:i:0 and RF orientation parity
    pk_pool = tmp_path / "pool.bed"
    pk_r1 = tmp_path / "rep1.bed"
    pk_r2 = tmp_path / "rep2.bed"
    cons_bed = tmp_path / "cons50.bed"
    # pk_grazing [1000, 1200) has only 10 bp overlap (5%) with rep2 [1190, 1390); pk_good [5000, 5200) has 150 bp (75%) overlap!
    pk_pool.write_text("chr1\t1000\t1200\tp1\t500\t.\nchr1\t5000\t5200\tp2\t600\t.\n", encoding="utf-8")
    pk_r1.write_text("chr1\t1000\t1200\tr1a\t500\t.\nchr1\t5000\t5200\tr1b\t600\t.\n", encoding="utf-8")
    pk_r2.write_text("chr1\t1190\t1390\tr2a\t500\t.\nchr1\t5050\t5250\tr2b\t600\t.\n", encoding="utf-8")
    subprocess.run(
        [str(chrom_bin), "consensus", "--peaks", str(pk_r1), str(pk_r2), "--pooled-peaks", str(pk_pool), "--min-reps", "2", "--out-bed", str(cons_bed)],
        check=True,
    )
    cons_lines = [ln for ln in cons_bed.read_text().splitlines() if ln.strip()]
    assert len(cons_lines) == 1 and "\t5000\t5200\t" in cons_lines[0]

    # 2,000 pairs (25% with mate MAPQ=0 via MQ:i:0, plus 50 outward RF pairs): name-grouped and --coord-bam MUST match 1:1 (1500 == 1500)
    hdr = ["@HD\tVN:1.6", "@SQ\tSN:chr1\tLN:500000"]
    name_rows = []
    coord_items: list[tuple[int, str]] = []
    for i in range(2000):
        s1 = 1000 + i * 200
        s2 = s1 + 130
        mq2 = 0 if (i % 4 == 0) else 42
        r1_ln = f"q{i}\t99\tchr1\t{s1}\t42\t50M\t=\t{s2}\t180\t{'A' * 50}\t{'I' * 50}\tMQ:i:{mq2}"
        r2_ln = f"q{i}\t147\tchr1\t{s2}\t{mq2}\t50M\t=\t{s1}\t-180\t{'A' * 50}\t{'I' * 50}\tMQ:i:42"
        name_rows.extend([r1_ln, r2_ln])
        coord_items.extend([(s1, r1_ln), (s2, r2_ln)])
    for i in range(50):
        # Outward RF pair (leftmost read is reverse flag 81, rightmost is forward flag 161) -> both modes must reject!
        s1 = 420_000 + i * 200
        s2 = s1 + 140
        rf1 = f"rf{i}\t81\tchr1\t{s1}\t42\t50M\t=\t{s2}\t190\t{'A' * 50}\t{'I' * 50}\tMQ:i:42"
        rf2 = f"rf{i}\t161\tchr1\t{s2}\t42\t50M\t=\t{s1}\t-190\t{'A' * 50}\t{'I' * 50}\tMQ:i:42"
        name_rows.extend([rf1, rf2])
        coord_items.extend([(s1, rf1), (s2, rf2)])

    coord_items.sort(key=lambda x: x[0])
    coord_sam = "\n".join(["@HD\tVN:1.6\tSO:coordinate", "@SQ\tSN:chr1\tLN:500000"] + [x[1] for x in coord_items]) + "\n"
    name_sam = "\n".join(hdr + name_rows) + "\n"

    st_nm = tmp_path / "nm.json"
    st_cb = tmp_path / "cb.json"
    subprocess.run([str(chrom_bin), "stream", "--min-mapq", "20", "--skip-peaks", "--out-stats", str(st_nm)], input=name_sam, text=True, check=True)
    subprocess.run([str(chrom_bin), "stream", "--coord-bam", "--min-mapq", "20", "--skip-peaks", "--out-stats", str(st_cb)], input=coord_sam, text=True, check=True)
    j_nm = json.loads(st_nm.read_text())
    j_cb = json.loads(st_cb.read_text())
    assert j_nm["dedup_fragments"] == 1500
    assert j_cb["dedup_fragments"] == 1500

    # Coordinate-sorted overlapping paired SAM without --coord-bam MUST error out cleanly instead of silently emitting 0 fragments
    ov_items: list[tuple[int, str]] = []
    for i in range(80):
        s1 = 10_000 + i * 4
        s2 = s1 + 180
        ov_items.append((s1, f"ov{i}\t99\tchr1\t{s1}\t42\t50M\t=\t{s2}\t230\t{'A' * 50}\t{'I' * 50}"))
        ov_items.append((s2, f"ov{i}\t147\tchr1\t{s2}\t42\t50M\t=\t{s1}\t-230\t{'A' * 50}\t{'I' * 50}"))
    ov_items.sort(key=lambda x: x[0])
    ov_coord_sam = "\n".join(["@HD\tVN:1.6\tSO:coordinate", "@SQ\tSN:chr1\tLN:500000"] + [x[1] for x in ov_items]) + "\n"
    bad_no_flag = subprocess.run([str(chrom_bin), "stream", "--min-mapq", "20", "--skip-peaks"], input=ov_coord_sam, text=True, capture_output=True)
    assert bad_no_flag.returncode != 0
    assert "coord-bam" in bad_no_flag.stderr


def test_ws4b_9_hic_3d_three_wave_early_convergence_and_contig_qsort(tmp_path):
    """Verify 3D Hi-C >=3 incremental waves [0.30, 0.60, 1.0] halts early at wave 2 (<100% read) and chrom_core qsort handles 2,000 contigs fast."""
    chrom_bin, _ = runner.ensure_chromatinloop_bins()
    rng = random.Random(20261210)

    # 1. 3D Hi-C library with 18,000 unique contact pairs across 10 coarse compartments -> saturates matrix_r >= 0.995 at wave 2 (~60% read)
    chr1 = "".join(rng.choices("ACGT", k=120_000))
    chr2 = "".join(rng.choices("ACGT", k=100_000))
    ref_fa = tmp_path / "hic3w_ref.fa"
    ref_fa.write_text(f">chr1\n{chr1}\n>chr2\n{chr2}\n", encoding="utf-8")

    # 6 contact hotspots spanning chr1 and chr2
    hotspots = [
        ("chr1", 10_000, "chr1", 85_000, 3_600),
        ("chr1", 25_000, "chr1", 105_000, 3_200),
        ("chr2", 12_000, "chr2", 78_000, 3_200),
        ("chr1", 40_000, "chr2", 45_000, 3_000),
        ("chr1", 70_000, "chr2", 20_000, 2_800),
        ("chr1", 55_000, "chr1", 95_000, 2_400),
    ]
    seqs = {"chr1": chr1, "chr2": chr2}
    hic_pairs: list[tuple[str, str, str]] = []
    pid = 0
    for c1, p1_base, c2, p2_base, n_cnt in hotspots:
        s_a, s_b = seqs[c1], seqs[c2]
        for i in range(n_cnt):
            pid += 1
            # Distinct coordinates outside 30-bp wobble dedup radius so >=5,000 unique pairs accumulate by wave 2
            off1 = (i // 45) * 35 + (i % 7)
            off2 = (i % 45) * 35 + ((i // 7) % 5)
            a_st = p1_base + (off1 % 12_000)
            b_st = p2_base + (off2 % 12_000)
            hic_pairs.append((f"hp{pid}", s_a[a_st : a_st + 50], _revcomp(s_b[b_st : b_st + 50])))
    rng.shuffle(hic_pairs)

    h_r1 = tmp_path / "hic3w_R1.fastq.gz"
    h_r2 = tmp_path / "hic3w_R2.fastq.gz"
    with gzip.open(h_r1, "wt", encoding="utf-8", compresslevel=1) as f1, gzip.open(
        h_r2, "wt", encoding="utf-8", compresslevel=1
    ) as f2:
        for qn, s1, s2 in hic_pairs:
            f1.write(f"@{qn}\n{s1}\n+\n{'I' * 50}\n")
            f2.write(f"@{qn}\n{s2}\n+\n{'I' * 50}\n")

    hic_res = hic3d.run_hic_3d_pipeline(
        ref_fasta=ref_fa,
        chroms=[("chr1", 120_000), ("chr2", 100_000)],
        r1_files=[h_r1],
        r2_files=[h_r2],
        pairs_inputs=[],
        work_dir=tmp_path / "hic3w_wd",
        out_cool=tmp_path / "hic3w.cool",
        out_mcool=None,
        out_pairs_gz=tmp_path / "hic3w.pairs.gz",
        hic_preset="mnase_dnase",
        min_mapq=10,
        bin_size=10_000,
        threads=4,
    )
    assert hic_res["stop_reason"] == "converged_contact_matrix", f"Got {hic_res['stop_reason']}: {hic_res['telemetry']}"
    assert hic_res["waves"] == 2
    assert float(hic_res["telemetry"][-1]["pct_streamed"]) < 80.0

    # 2. C99 qsort across 2,500 reverse-ordered scaffold contigs completes sub-second and emits lexicographical bedGraph
    n_scaf = 2500
    sam_scaf = ["@HD\tVN:1.6\tSO:unsorted"] + [f"@SQ\tSN:scaf_{n_scaf - i:04d}\tLN:2000" for i in range(n_scaf)]
    for i in range(0, n_scaf, 50):
        cname = f"scaf_{i + 1:04d}"
        sam_scaf.append(f"sr{i}\t0\t{cname}\t100\t42\t50M\t*\t0\t0\t{'A' * 50}\t{'I' * 50}")
    bdg_scaf = tmp_path / "scaf.bdg"
    subprocess.run(
        [str(chrom_bin), "stream", "--assay", "chip", "--extsize", "150", "--holdout-mod", "0", "--out-bedgraph", str(bdg_scaf)],
        input="\n".join(sam_scaf) + "\n",
        text=True,
        check=True,
    )
    bdg_ctgs = [ln.split("\t")[0] for ln in bdg_scaf.read_text().splitlines() if ln.strip()]
    assert bdg_ctgs == sorted(bdg_ctgs) and len(bdg_ctgs) == 50

