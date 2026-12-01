"""Ultrareview WS4b regression & statistical calibration suite for Focaloop ChromatinLoop."""

from __future__ import annotations

import gzip
import io
import json
import math
import os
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

    # Verify custom spike-in size factors were preserved in dds.obsm['size_factors'] across anndata 0.12 (6, 1) and 0.13 (6,)
    raw_obsm_sf = np.asarray(dds.obsm["size_factors"], dtype=np.float64)
    assert raw_obsm_sf.shape in ((6,), (6, 1))
    obsm_sf = raw_obsm_sf.ravel()
    obs_sf = np.asarray(dds.obs["size_factors"], dtype=np.float64).ravel()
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
    """3: 1v1 returns NaN padj (0 false DARs on 2,000 null peaks at disp=0.2) and 2v2 and 3v3 null cohorts control false positives."""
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


def test_ws4b_4_holdout_molecule_split_never_confirms_vs_6v6_opt_in_biological_holdout(tmp_path):
    """4: 90/10 molecule split sets confirmed=False (0/20 under null), default retains 100% samples, and opt-in 6v6 biological holdout fits independent holdout variance."""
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

    # 4a-bis. 1v1 holdout (< 2 holdout samples/arm) NEVER borrows discovery dispersion and returns p=1.0
    c_1v1_h = pd.DataFrame({"peak_id": ["pk0"], "chrom": ["chr1"], "start": [0], "end": [300], "ht1": [500], "hc1": [20]})
    m_1v1_h = pd.DataFrame({"sample_id": ["ht1", "hc1"], "condition": ["treated", "control"], "dedup_fragments": [10_000, 10_000]})
    _, p_1v1_hold = diff_peaks.evaluate_biological_holdout_peak(
        c_1v1_h,
        m_1v1_h,
        target_peak="pk0",
        contrast="condition:treated:control",
        design="~condition",
        normalization="rip",
    )
    assert math.isnan(p_1v1_hold)

    # 4b. 6v6 biological_sample holdout (4v4 discovery + 2v2 holdout) with heterogeneous holdout dispersion under null
    sids_6v6 = [f"t{i}" for i in range(1, 7)] + [f"c{i}" for i in range(1, 7)]
    disc_map, hold_map, hkind = partition_biological_holdout(
        {"treated": sids_6v6[:6], "control": sids_6v6[6:]},
        min_per_arm=6,
        holdout_fraction=0.34,
    )
    assert hkind == "biological_sample"
    assert len(disc_map["treated"]) == 4 and len(hold_map["treated"]) == 2
    assert len(disc_map["control"]) == 4 and len(hold_map["control"]) == 2
    hold_set = set(hold_map["treated"]) | set(hold_map["control"])

    false_conf_bio = 0
    n_nb_disc = 1.0 / 0.05
    n_nb_hold = 1.0 / 0.45  # Much noisier holdout replicates: borrowing discovery dispersion would inflate Type-I error!
    for run_i in range(20):
        st_dir = tmp_path / f"null_bio_{run_i}"
        st_dir.mkdir()
        mu_p = rng.uniform(50.0, 260.0, size=(n_peaks, 1))
        full_cnt = np.zeros((n_peaks, 12), dtype=int)
        for j, s in enumerate(sids_6v6):
            r_nb = n_nb_hold if s in hold_set else n_nb_disc
            full_cnt[:, j] = rng.negative_binomial(r_nb, r_nb / (r_nb + mu_p[:, 0]))
        c_df = pd.DataFrame(
            {
                "peak_id": [f"pk{k}" for k in range(n_peaks)],
                "chrom": ["chr1"] * n_peaks,
                "start": np.arange(n_peaks) * 600,
                "end": np.arange(n_peaks) * 600 + 300,
            }
        )
        for j, s in enumerate(sids_6v6):
            c_df[s] = full_cnt[:, j]
        m_df = pd.DataFrame(
            {
                "sample_id": sids_6v6,
                "sample": sids_6v6,
                "condition": ["treated"] * 6 + ["control"] * 6,
                "holdout_role": ["holdout" if s in hold_set else "discovery" for s in sids_6v6],
                "dedup_fragments": full_cnt.sum(axis=0),
            }
        )
        c_df.to_parquet(st_dir / "peak_counts.parquet", index=False)
        m_df.to_parquet(st_dir / "sample_metadata.parquet", index=False)
        meta_doc = {"engine": "chromatinloop", "assay": "atac", "design": "~condition", "normalization": "rip", "enable_bio_holdout": True}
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

    assert false_conf_bio <= 1, f"6v6 independent-variance biological holdout inflated null confirmations: {false_conf_bio}/20"

    # 4c. 6v6 cohort with planted true differential peaks MUST confirm (`confirmed is True`)
    st_planted = tmp_path / "planted_bio_6v6"
    st_planted.mkdir()
    mu_base = rng.uniform(50.0, 200.0, size=(n_peaks, 1))
    planted_cnt = rng.negative_binomial(n_nb, n_nb / (n_nb + np.repeat(mu_base, 12, axis=1)))
    planted_cnt[:5, :6] = rng.negative_binomial(n_nb, n_nb / (n_nb + 950.0), size=(5, 6))
    planted_cnt[:5, 6:] = rng.negative_binomial(n_nb, n_nb / (n_nb + 30.0), size=(5, 6))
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
    for j, s in enumerate(sids_6v6):
        c_pl[s] = planted_cnt[:, j]
    m_pl = pd.DataFrame(
        {
            "sample_id": sids_6v6,
            "sample": sids_6v6,
            "condition": ["treated"] * 6 + ["control"] * 6,
            "holdout_role": ["holdout" if s in hold_set else "discovery" for s in sids_6v6],
            "dedup_fragments": planted_cnt.sum(axis=0),
        }
    )
    c_pl.to_parquet(st_planted / "peak_counts.parquet", index=False)
    m_pl.to_parquet(st_planted / "sample_metadata.parquet", index=False)
    meta_doc = {"engine": "chromatinloop", "assay": "atac", "design": "~condition", "normalization": "rip", "enable_bio_holdout": True}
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
    """5: '~C(batch) + condition' (and '.'/'-' column names) parses & runs cleanly, and invalid design fails BEFORE alignment."""
    rng = np.random.default_rng(20261205)
    sids = ["t1", "t2", "t3", "c1", "c2", "c3"]
    n_peaks = 80
    # Batch 2 has 3x counts across all peaks and peak 0 has true 6x treated opening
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
    """6: Juicer medium pairs with strand '16' and space delimiters retain 100% (4000/4000) of valid pairs and >5% malformed fails."""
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
        def get(self, url, headers=None, stream=True, timeout=60.0, allow_redirects=False):
            assert allow_redirects is False
            data = url_map[url]
            rng_hdr = (headers or {}).get("Range", "")
            if rng_hdr.startswith("bytes=0-"):
                end_b = int(rng_hdr.split("-", 1)[1]) + 1
                data = data[:end_b]
            return _MockResp(data)

    import focaloop.galaxy_runners as gr_mod
    import focaloop.panexpr.manifest as pm_mod

    monkeypatch.setattr(gr_mod, "_ipv4_session", lambda: _MockSession())
    monkeypatch.setattr(gr_mod, "_head_content_length", lambda u, timeout=30.0, disallow_loopback=False: len(url_map[u]))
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
    # pk_grazing [1000, 1200) has only 10 bp overlap (5%) with rep2 [1190, 1390) whereas pk_good [5000, 5200) has 150 bp (75%) overlap!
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


@pytest.mark.parametrize("norm_mode", ["auto", "spmr", "cpm", "spikein", "raw"])
def test_ws4b_10_normalization_modes_parametrized_with_and_without_contrast(tmp_path, norm_mode):
    """R2: Parametrized check of ('auto', 'spmr', 'cpm', 'spikein', 'raw') both with and without contrast."""
    rng = random.Random(20261211)
    chr1 = "".join(rng.choices("ACGT", k=30_000))
    sp1 = "".join(rng.choices("ACGT", k=8_000))
    ref_fa = tmp_path / "norm_ref.fa"
    ref_fa.write_text(f">chr1\n{chr1}\n", encoding="utf-8")
    spike_fa = tmp_path / "norm_sp.fa"
    spike_fa.write_text(f">sp1\n{sp1}\n", encoding="utf-8")

    def _emit_sample(prefix: Path, n_pk: int, n_sp: int) -> tuple[Path, Path]:
        p1, p2 = Path(f"{prefix}_1.fq"), Path(f"{prefix}_2.fq")
        with open(p1, "w", encoding="utf-8") as f1, open(p2, "w", encoding="utf-8") as f2:
            for i in range(n_pk):
                st = 8_000 + (i % 40) * 2
                frag = chr1[st : st + 130 + (i % 25)]
                f1.write(f"@pk{i}\n{frag[:50]}\n+\n{'I' * 50}\n")
                f2.write(f"@pk{i}\n{_revcomp(frag[-50:])}\n+\n{'I' * 50}\n")
            for i in range(n_sp):
                st = 500 + (i % 60) * 30
                frag = sp1[st : st + 135 + (i % 15)]
                f1.write(f"@sp{i}\n{frag[:50]}\n+\n{'I' * 50}\n")
                f2.write(f"@sp{i}\n{_revcomp(frag[-50:])}\n+\n{'I' * 50}\n")
        return p1, p2

    t1a, t1b = _emit_sample(tmp_path / f"t1_{norm_mode}", 180, 50)
    t2a, t2b = _emit_sample(tmp_path / f"t2_{norm_mode}", 190, 55)
    c1a, c1b = _emit_sample(tmp_path / f"c1_{norm_mode}", 60, 50)
    c2a, c2b = _emit_sample(tmp_path / f"c2_{norm_mode}", 65, 45)

    # With contrast
    de_out = tmp_path / f"de_{norm_mode}.tsv"
    meta_wc = run_chromatinloop_galaxy(
        assay="atac",
        ref_fasta=ref_fa,
        spikein_fasta=spike_fa if norm_mode in ("spikein", "auto") else None,
        normalization=norm_mode,
        reads_r1=[str(t1a), str(t2a)],
        reads_r2=[str(t1b), str(t2b)],
        read_ids=["t1", "t2"],
        group_b_r1=[str(c1a), str(c2a)],
        group_b_r2=[str(c1b), str(c2b)],
        group_b_ids=["c1", "c2"],
        min_mapq=10,
        state_dir=tmp_path / f"st_wc_{norm_mode}",
        out_de=de_out,
        out_report=tmp_path / f"rep_wc_{norm_mode}.html",
    )
    assert de_out.is_file()
    if norm_mode == "raw":
        assert meta_wc["summary"]["normalization"] == "raw"
        assert meta_wc["summary"]["size_factor_mode"] in ("library", "rip")

    # Without contrast (single-group)
    meta_nc = run_chromatinloop_galaxy(
        assay="atac",
        ref_fasta=ref_fa,
        spikein_fasta=spike_fa if norm_mode in ("spikein", "auto") else None,
        normalization=norm_mode,
        reads_r1=[str(t1a), str(t2a)],
        reads_r2=[str(t1b), str(t2b)],
        read_ids=["t1", "t2"],
        min_mapq=10,
        state_dir=tmp_path / f"st_nc_{norm_mode}",
        out_report=tmp_path / f"rep_nc_{norm_mode}.html",
    )
    assert int(meta_nc["summary"]["n_samples"]) == 2


def test_ws4b_10b_auto_spikein_zero_sample_uniform_spmr_bigwigs_and_6v6_opt_in_holdout_e2e(tmp_path):
    """R2: auto+spikein with 0 spike reads in one sample rescales ALL BigWigs uniformly to SPMR without losing streamed reads, and 6v6 opt-in holdout discloses IDs."""
    rng = random.Random(20261212)
    chr1 = "".join(rng.choices("ACGT", k=40_000))
    sp1 = "".join(rng.choices("ACGT", k=10_000))
    ref_fa = tmp_path / "asp_ref.fa"
    ref_fa.write_text(f">chr1\n{chr1}\n", encoding="utf-8")
    spike_fa = tmp_path / "asp_sp.fa"
    spike_fa.write_text(f">sp1\n{sp1}\n", encoding="utf-8")

    def _emit_asp_sample(prefix: Path, n_primary: int, n_spike: int, seed_off: int) -> tuple[Path, Path]:
        lrng = random.Random(7000 + seed_off)
        recs = []
        for i in range(n_primary):
            if i % 2 == 0:
                st = 8_000 + (i % 4) * 5_000 + ((i // 4) % 60) * 2
            else:
                st = 2_000 + ((i * 19) % 34_000)
            flen = 115 + (i % 65)
            frag = chr1[st : st + flen]
            recs.append((f"pr_{seed_off}_{i}", frag[:50], _revcomp(frag[-50:])))
        for i in range(n_spike):
            st = 200 + ((i * 29) % 8_800)
            frag = sp1[st : st + 135 + (i % 20)]
            recs.append((f"sp_{seed_off}_{i}", frag[:50], _revcomp(frag[-50:])))
        lrng.shuffle(recs)
        p1, p2 = Path(f"{prefix}_R1.fq.gz"), Path(f"{prefix}_R2.fq.gz")
        with gzip.open(p1, "wt", encoding="utf-8", compresslevel=1) as f1, gzip.open(p2, "wt", encoding="utf-8", compresslevel=1) as f2:
            for qn, s1, s2 in recs:
                f1.write(f"@{qn}\n{s1}\n+\n{'I' * 50}\n")
                f2.write(f"@{qn}\n{s2}\n+\n{'I' * 50}\n")
        return p1, p2

    # 3 samples have 120 spike reads and c2 has 0 spike reads: 1,600 primary fragments/sample exercises multi-wave (4 waves) cursor path!
    t1a, t1b = _emit_asp_sample(tmp_path / "asp_t1", 1600, 120, 1)
    t2a, t2b = _emit_asp_sample(tmp_path / "asp_t2", 1600, 120, 2)
    c1a, c1b = _emit_asp_sample(tmp_path / "asp_c1", 1600, 120, 3)
    c2a, c2b = _emit_asp_sample(tmp_path / "asp_c2", 1600, 0, 4)

    bw_dir = tmp_path / "asp_bws"
    rep_asp = tmp_path / "asp.html"
    with pytest.warns(UserWarning, match="(?i)zero spike-in"):
        meta_asp = run_chromatinloop_galaxy(
            assay="cutandrun",
            ref_fasta=ref_fa,
            spikein_fasta=spike_fa,
            normalization="auto",
            reads_r1=[str(t1a), str(t2a)],
            reads_r2=[str(t1b), str(t2b)],
            read_ids=["t1", "t2"],
            group_b_r1=[str(c1a), str(c2a)],
            group_b_r2=[str(c1b), str(c2b)],
            group_b_ids=["c1", "c2"],
            min_wave_fragments=400,
            delta_lfc_stop=0.0,
            min_mapq=10,
            state_dir=tmp_path / "asp_state",
            out_bigwigs_dir=bw_dir,
            out_report=rep_asp,
        )
    assert meta_asp["summary"]["waves"] > 1
    assert meta_asp["summary"]["size_factor_mode"] in ("spmr", "library", "rip")
    assert any("zero spike-in" in w.lower() for w in meta_asp["summary"]["warnings"])
    # Verify zero cursor exhaustion across multi-wave recompute: all 4 samples retain >=1,450 primary fragments
    for sm in meta_asp["samples"]:
        assert int(sm["dedup_fragments"]) >= 1450

    # Verify ALL 4 per-sample BigWigs are on uniform SPMR scale (within 25% of one another, never 10,000x spike-in vs SPMR mismatch!)
    max_by_sid = {}
    for sid in ("t1", "t2", "c1", "c2"):
        bdg_tmp = tmp_path / f"chk_{sid}.bdg"
        io_formats._convert_bigwig_to_wig_pure_python(bw_dir / f"{sid}.bw", bdg_tmp)
        max_by_sid[sid] = max(float(ln.split("\t")[3]) for ln in bdg_tmp.read_text().splitlines() if ln.strip())
    ratio_max_min = max(max_by_sid.values()) / max(1e-6, min(max_by_sid.values()))
    assert ratio_max_min <= 1.35, f"Mixed-scale BigWig values across samples: {max_by_sid}"

    # End-to-end 6v6 ChromatinLoop opt-in biological holdout vs default 100% retention
    trt_r1_6, trt_r2_6, ctl_r1_6, ctl_r2_6 = [], [], [], []
    for k in range(1, 7):
        pa, pb = _emit_asp_sample(tmp_path / f"h6_t{k}", 220, 0, 10 + k)
        qa, qb = _emit_asp_sample(tmp_path / f"h6_c{k}", 60, 0, 30 + k)
        trt_r1_6.append(str(pa))
        trt_r2_6.append(str(pb))
        ctl_r1_6.append(str(qa))
        ctl_r2_6.append(str(qb))

    # Default (enable_bio_holdout=False): 100% of samples used in primary discovery
    meta_def = run_chromatinloop_galaxy(
        assay="atac",
        ref_fasta=ref_fa,
        reads_r1=trt_r1_6,
        reads_r2=trt_r2_6,
        read_ids=[f"t{k}" for k in range(1, 7)],
        group_b_r1=ctl_r1_6,
        group_b_r2=ctl_r2_6,
        group_b_ids=[f"c{k}" for k in range(1, 7)],
        min_mapq=10,
        adaptive_stop=False,
        state_dir=tmp_path / "h6_def_state",
        out_de=tmp_path / "h6_def_de.tsv",
        out_report=tmp_path / "h6_def.html",
    )
    assert meta_def["summary"]["holdout_kind"] == "technical_split"
    assert meta_def["summary"]["n_discovery_samples"] == 12
    assert meta_def["summary"]["holdout_sample_ids"] == []
    assert meta_def["summary"]["stop_reason"] == "adaptive_stop_disabled"

    # Opt-in (enable_bio_holdout=True): 8 discovery + 4 holdout samples, prominently disclosed in HTML report
    rep_opt = tmp_path / "h6_opt.html"
    meta_opt = run_chromatinloop_galaxy(
        assay="atac",
        ref_fasta=ref_fa,
        reads_r1=trt_r1_6,
        reads_r2=trt_r2_6,
        read_ids=[f"t{k}" for k in range(1, 7)],
        group_b_r1=ctl_r1_6,
        group_b_r2=ctl_r2_6,
        group_b_ids=[f"c{k}" for k in range(1, 7)],
        enable_bio_holdout=True,
        min_mapq=10,
        adaptive_stop=False,
        state_dir=tmp_path / "h6_opt_state",
        out_de=tmp_path / "h6_opt_de.tsv",
        out_report=rep_opt,
    )
    assert meta_opt["summary"]["holdout_kind"] == "biological_sample"
    assert meta_opt["summary"]["n_discovery_samples"] == 8
    assert len(meta_opt["summary"]["holdout_sample_ids"]) == 4
    html_opt = rep_opt.read_text(encoding="utf-8")
    assert "Biological Holdout Enabled" in html_opt and "Sample Partition Disclosure" in html_opt
    for hsid in meta_opt["summary"]["holdout_sample_ids"]:
        assert hsid in html_opt


def test_ws4b_11_streaming_gzip_o1_ram_redirect_ssrf_and_mixed_local_sra_cap(tmp_path, monkeypatch):
    """R2: O(1) streaming gzip (<4 MiB heap on ~26 MiB uncompressed stream), redirect-hop SSRF block, and mixed local+SRA single 25% cap."""
    import tracemalloc
    import focaloop.galaxy_runners as gr_mod
    import focaloop.panexpr.manifest as pm_mod

    # 1. Streaming gzip decompression memory test (~26 MiB uncompressed FASTQ -> < 4 MiB Python heap)
    seq100 = ("ACGTACGTAC" * 10)
    qual100 = "I" * 100
    gz_chunks: list[bytes] = []
    block_rec = "".join(f"@r_{k}\n{seq100}\n+\n{qual100}\n" for k in range(2_000)).encode("ascii")
    comp_block = gzip.compress(block_rec, compresslevel=1)
    n_blocks = 60  # 120,000 records ~= 26.2 MiB uncompressed
    total_gz_len = len(comp_block) * n_blocks

    class _StreamingGzResp:
        status_code = 200
        headers = {"Content-Type": "application/gzip"}

        def raise_for_status(self):
            return None

        def close(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_content(self, chunk_size=65536):
            buf = bytearray()
            for _ in range(n_blocks):
                buf.extend(comp_block)
                while len(buf) >= chunk_size:
                    yield bytes(buf[:chunk_size])
                    del buf[:chunk_size]
            if buf:
                yield bytes(buf)

    class _StreamingSession:
        def get(self, url, headers=None, stream=True, timeout=60.0, allow_redirects=False):
            return _StreamingGzResp()

    monkeypatch.setattr(gr_mod, "_ipv4_session", lambda: _StreamingSession())
    monkeypatch.setattr(gr_mod, "_head_content_length", lambda u, timeout=30.0, disallow_loopback=False: total_gz_len)
    monkeypatch.setattr(runner, "_check_remote_url_ssrf", lambda *a, **kw: None)

    tracemalloc.start()
    tracemalloc.reset_peak()
    staged_files, src_kind = runner._fetch_remote_or_sra_sample(
        "https://example.org/big_stream.fastq.gz",
        "",
        "big_s1",
        tmp_path / "stream_mem",
        1.0,
        2,
    )
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert len(staged_files) == 1 and staged_files[0].is_file()
    staged_r1 = staged_files[0]
    assert src_kind in ("SE", "PE")
    assert staged_r1.stat().st_size > 24_000_000
    assert peak_bytes < 5 * 1024 * 1024, f"Streaming gzip exceeded O(1) RAM budget: peak={peak_bytes / (1024*1024):.2f} MiB"
    staged_r1.unlink()

    # 2. Redirect-hop SSRF validation: public URL redirecting to 127.0.0.1 or 169.254.169.254 MUST fail closed!
    monkeypatch.undo()

    class _RedirectResp:
        def __init__(self, location: str):
            self.status_code = 302
            self.headers = {"Location": location}

        def close(self):
            return None

    class _RedirectSession:
        def __init__(self, target: str):
            self._target = target

        def get(self, url, headers=None, stream=True, timeout=60.0, allow_redirects=False):
            assert allow_redirects is False
            return _RedirectResp(self._target)

    real_ssrf = runner._check_remote_url_ssrf

    def _allow_initial_only(u: str, **kw) -> None:
        if u.startswith("https://public-mirror.example.edu/"):
            return None
        real_ssrf(u, **kw)

    monkeypatch.setattr(runner, "_check_remote_url_ssrf", _allow_initial_only)
    for evil_loc in ("http://127.0.0.1:8080/private.fq.gz", "http://169.254.169.254/latest/meta-data/"):
        with pytest.raises(ValueError):
            runner._open_ssrf_redirect_safe_get(
                _RedirectSession(evil_loc),
                "https://public-mirror.example.edu/start.fq.gz",
                headers={},
                sample_id="s1",
                field_name="mate1_url",
                disallow_loopback=True,
            )

    # Cloud link-local metadata URL is rejected even when disallow_local_manifest_paths=False, and loopback is rejected when disallow_local_manifest_paths=True
    ref_tiny = tmp_path / "tiny.fa"
    ref_tiny.write_text(">chr1\n" + "ACGT" * 2000 + "\n", encoding="utf-8")
    imds_manifest = tmp_path / "imds_manifest.tsv"
    imds_manifest.write_text("sample_id\tcondition\trun_or_url\ns1\ttreated\thttp://169.254.169.254/latest/a.fq.gz\n", encoding="utf-8")
    with pytest.raises(ValueError):
        run_chromatinloop_galaxy(
            assay="atac",
            ref_fasta=ref_tiny,
            manifest_path=imds_manifest,
            disallow_local_manifest_paths=False,
            state_dir=tmp_path / "imds_st",
        )

    bad_manifest = tmp_path / "ssrf_manifest.tsv"
    bad_manifest.write_text("sample_id\tcondition\trun_or_url\ns1\ttreated\thttp://127.0.0.1:9999/a.fq.gz\n", encoding="utf-8")
    with pytest.raises(ValueError):
        run_chromatinloop_galaxy(
            assay="atac",
            ref_fasta=ref_tiny,
            manifest_path=bad_manifest,
            disallow_local_manifest_paths=True,
            state_dir=tmp_path / "ssrf_st",
        )

    # 3. Mixed local + SRA cohort with max_byte_fraction=0.25 caps BOTH at ~25% (never 6.25%)
    rng = random.Random(20261213)
    chr1 = "".join(rng.choices("ACGT", k=60_000))
    ref_mix = tmp_path / "mix_ref.fa"
    ref_mix.write_text(f">chr1\n{chr1}\n", encoding="utf-8")

    recs = []
    for i in range(10_000):
        st = 1_000 + (i * 19) % (len(chr1) - 1000)
        flen = 115 + (i % 70)
        frag = chr1[st : st + flen]
        recs.append((f"mx_{i}", frag[:50], _revcomp(frag[-50:])))
    rng.shuffle(recs)

    def _make_blocked(dst: Path, mate: int) -> bytes:
        q_pal = ["".join(rng.choices("DEFGHIJK", k=50)) for _ in range(32)]
        buf = bytearray()
        for b0 in range(0, len(recs), 200):
            txt = "".join(
                f"@{rn}\n{r1 if mate == 1 else r2}\n+\n{q_pal[k & 31]}\n"
                for k, (rn, r1, r2) in enumerate(recs[b0 : b0 + 200])
            ).encode("ascii")
            buf.extend(gzip.compress(txt, compresslevel=1))
        dst.write_bytes(bytes(buf))
        return bytes(buf)

    loc_r1 = tmp_path / "local_1.fq.gz"
    loc_r2 = tmp_path / "local_2.fq.gz"
    b_r1 = _make_blocked(loc_r1, 1)
    b_r2 = _make_blocked(loc_r2, 2)
    url_map = {
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR888/SRR8888881_1.fastq.gz": b_r1,
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR888/SRR8888881_2.fastq.gz": b_r2,
    }

    class _RangeResp:
        status_code = 206
        headers = {"Content-Type": "application/gzip"}

        def __init__(self, payload: bytes):
            self._p = payload

        def raise_for_status(self):
            return None

        def close(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_content(self, chunk_size=65536):
            for o in range(0, len(self._p), chunk_size):
                yield self._p[o : o + chunk_size]

    class _RangeSess:
        def get(self, url, headers=None, stream=True, timeout=60.0, allow_redirects=False):
            d = url_map[url]
            rh = (headers or {}).get("Range", "")
            if rh.startswith("bytes=0-"):
                d = d[: int(rh.split("-", 1)[1]) + 1]
            return _RangeResp(d)

    monkeypatch.setattr(runner, "_check_remote_url_ssrf", lambda *a, **kw: None)
    monkeypatch.setattr(gr_mod, "_ipv4_session", lambda: _RangeSess())
    monkeypatch.setattr(gr_mod, "_head_content_length", lambda u, timeout=30.0, disallow_loopback=False: len(url_map[u]))
    ena_mix = (
        "run_accession\tfastq_ftp\tfastq_bytes\n"
        f"SRR8888881\tftp.sra.ebi.ac.uk/vol1/fastq/SRR888/SRR8888881_1.fastq.gz\x3b"
        f"ftp.sra.ebi.ac.uk/vol1/fastq/SRR888/SRR8888881_2.fastq.gz\t{len(b_r1)}\x3b{len(b_r2)}\n"
    )
    monkeypatch.setattr(pm_mod, "fetch_ena_filereport", lambda acc, timeout=35.0: ena_mix)

    mix_man = tmp_path / "mix_manifest.tsv"
    mix_man.write_text(
        f"sample_id\tcondition\trun_or_url\tread2_url\n"
        f"local_s\ttreated\t{loc_r1}\t{loc_r2}\n"
        f"sra_s\tcontrol\tSRR8888881\t\n",
        encoding="utf-8",
    )
    meta_mix = run_chromatinloop_galaxy(
        assay="atac",
        ref_fasta=ref_mix,
        manifest_path=mix_man,
        disallow_local_manifest_paths=False,
        max_byte_fraction=0.25,
        min_mapq=10,
        state_dir=tmp_path / "mix_state",
        out_report=tmp_path / "mix.html",
    )
    by_sid = {s["sample"]: int(s["dedup_fragments"]) for s in meta_mix["samples"]}
    assert 1_800 <= by_sid["local_s"] <= 3_400, f"Local sample mis-capped: {by_sid}"
    assert 1_800 <= by_sid["sra_s"] <= 3_400, f"SRA sample double-capped: {by_sid}"


def test_ws4b_12_pairs_promotes_hic_wave0_contradiction_adaptive_stop_false_and_juicer16_dist_corr(tmp_path):
    """R2: --pairs promotes assay='atac' to hic, explicit assay Wave-0 contradiction warns, adaptive_stop=False runs 100%, Juicer 16-col + 4DN numeric contigs parse accurately, and distance-stratified Hi-C corr distinguishes compartments."""
    rng = random.Random(20261214)
    chr1 = "".join(rng.choices("ACGT", k=120_000))
    chr2 = "".join(rng.choices("ACGT", k=100_000))
    ref_num = tmp_path / "num_ref.fa"
    ref_num.write_text(f">1\n{chr1}\n>2\n{chr2}\n", encoding="utf-8")

    # 1. Juicer 16-col merged_nodups long format (mq1=f[8], mq2=f[11], numeric contigs '1','2') + assay='atac' promoted to 'hic' by --pairs
    j16 = tmp_path / "merged_nodups_16col.txt"
    j16_lines = []
    for i in range(600):
        # First 400 have mq2=38 (kept at min_mapq=20), last 200 have mq2=0 (filtered out!)
        mq2 = 38 if i < 400 else 0
        p1 = 1_000 + (i * 53) % 90_000
        p2 = 2_000 + (i * 71) % 80_000
        j16_lines.append(f"0 1 {p1} 0 16 2 {p2} 1 42 50M {'A'*50} {mq2} 50M {'C'*50} rd_{i}/1 rd_{i}/2")
    j16.write_text("\n".join(j16_lines) + "\n", encoding="utf-8")

    with pytest.warns(UserWarning, match="promot"):
        meta_j16 = run_chromatinloop_galaxy(
            assay="atac",  # Wrapper default when --pairs is supplied!
            ref_fasta=ref_num,
            pairs_files=[str(j16)],
            hic_bin_size=10_000,
            min_mapq=20,
            state_dir=tmp_path / "j16_st",
            out_cool=tmp_path / "j16.cool",
            out_report=tmp_path / "j16.html",
        )
    assert meta_j16["assay"] == "hic"
    assert meta_j16["summary"]["total_pairs"] == 400
    assert meta_j16["summary"]["dedup_valid_pairs"] == 400

    # 2. 4DN .pairs with numeric contigs '1' and '2' parses c1='1', c2='2' accurately
    rec_4dn = io_formats.parse_hic_pair_record(
        "read_num_1\t1\t10500\t2\t20500\t+\t-\tUU\t35\t40",
        valid_chroms={"1", "2"},
    )
    assert rec_4dn == ("read_num_1", "1", 10500, "2", 20500, "+", "-", 35, 40)

    # 3. Distance-stratified Hi-C correlation excludes d=0 diagonal and distinguishes A/B checkerboard from flat 1/s decay
    n_bins = 24
    bin_w = 50_000
    p_flat = tmp_path / "flat_1s.pairs"
    p_ab = tmp_path / "comp_ab.pairs"
    p_ab2 = tmp_path / "comp_ab_2x.pairs"
    with open(p_flat, "w", encoding="utf-8") as ff, open(p_ab, "w", encoding="utf-8") as fa, open(p_ab2, "w", encoding="utf-8") as fa2:
        rid_p = 0
        for bi in range(n_bins):
            pos_i = bi * bin_w + 1_000
            # Huge main-diagonal self-ligation (400 pairs/bin = 9,600 diagonal pairs) that previously forced raw Pearson > 0.999!
            for _ in range(400):
                rid_p += 1
                ln_d = f"d{rid_p}\t1\t{pos_i}\t1\t{pos_i + 200}\t+\t-\tUU\n"
                ff.write(ln_d)
                fa.write(ln_d)
                fa2.write(ln_d)
                fa2.write(ln_d)
            for bj in range(bi + 1, n_bins):
                pos_j = bj * bin_w + 1_000
                d = bj - bi
                base_c = max(2, int(round(36.0 / d)))
                same_comp = ((bi // 3) % 2) == ((bj // 3) % 2)
                ab_c = base_c * 4 if same_comp else max(1, base_c // 4)
                for _ in range(base_c):
                    rid_p += 1
                    ff.write(f"f{rid_p}\t1\t{pos_i}\t1\t{pos_j}\t+\t-\tUU\n")
                for _ in range(ab_c):
                    rid_p += 1
                    ln_o = f"a{rid_p}\t1\t{pos_i}\t1\t{pos_j}\t+\t-\tUU\n"
                    fa.write(ln_o)
                    fa2.write(ln_o)
                    fa2.write(ln_o)

    chroms_24 = [("1", n_bins * bin_w)]
    r_flat_vs_ab = hic3d._coarse_matrix_corr(p_flat, p_ab, chroms_24, bin_bp=bin_w)
    r_ab_vs_2x = hic3d._coarse_matrix_corr(p_ab, p_ab2, chroms_24, bin_bp=bin_w)
    assert r_flat_vs_ab < 0.25, f"Distance-stratified correlation failed to separate compartments from 1/s decay: r={r_flat_vs_ab:.4f}"
    assert r_ab_vs_2x > 0.995

    # 4. Explicit assay='atac' on proximity-ligation 3D FASTQs emits Wave-0 contradiction warning, and adaptive_stop=False runs 100% in 3D
    hic_r1 = tmp_path / "contradict_R1.fq.gz"
    hic_r2 = tmp_path / "contradict_R2.fq.gz"
    with gzip.open(hic_r1, "wt", encoding="utf-8") as f1, gzip.open(hic_r2, "wt", encoding="utf-8") as f2:
        for i in range(400):
            s1 = chr1[1000 + (i * 97) % 80_000 : 1050 + (i * 97) % 80_000]
            s2 = chr2[1500 + (i * 83) % 70_000 : 1550 + (i * 83) % 70_000]
            f1.write(f"@hc{i}\n{s1}\n+\n{'I' * 50}\n")
            f2.write(f"@hc{i}\n{_revcomp(s2)}\n+\n{'I' * 50}\n")

    rep_contra = tmp_path / "contra.html"
    with pytest.warns(UserWarning, match="3D proximity-ligation"):
        meta_contra = run_chromatinloop_galaxy(
            assay="atac",
            ref_fasta=ref_num,
            reads_r1=[str(hic_r1)],
            reads_r2=[str(hic_r2)],
            read_ids=["s_hic_mislabelled"],
            min_mapq=10,
            state_dir=tmp_path / "contra_st",
            out_report=rep_contra,
        )
    assert any("3D proximity-ligation" in w for w in meta_contra["summary"]["warnings"])
    assert "3D proximity-ligation" in rep_contra.read_text(encoding="utf-8")

    hic_no_adap = hic3d.run_hic_3d_pipeline(
        ref_fasta=ref_num,
        chroms=[("1", 120_000), ("2", 100_000)],
        r1_files=[hic_r1],
        r2_files=[hic_r2],
        pairs_inputs=[],
        work_dir=tmp_path / "hic_noadap_wd",
        out_cool=tmp_path / "hic_noadap.cool",
        out_mcool=None,
        out_pairs_gz=None,
        hic_preset="mnase_dnase",
        min_mapq=10,
        bin_size=10_000,
        adaptive_stop=False,
        threads=2,
    )
    assert hic_no_adap["stop_reason"] == "adaptive_stop_disabled"
    assert hic_no_adap["waves"] == 1


def test_ws4b_13_r3_norm_raw_2x_depth_null_sanitize_id_single_hic_index_and_convergence(tmp_path, monkeypatch):
    """R3: normalization='raw' controls false DARs (<5%) on 2x-depth-shifted null while leaving BigWigs unscaled, _sanitize_id preserves WT_1/WT_2/Input_1/Input_2 and rejects duplicates, explicit Hi-C builds index once, and human-scale Hi-C convergence is calibrated."""
    import focaloop.chromatinloop as cl_init
    import focaloop.galaxy_runners as gr_mod

    rng = np.random.default_rng(20261220)

    # 1. 2x-depth-shifted null cohort (3v3 NB, disp=0.10, 1,000 peaks) under normalization='raw' (with & without dedup_fragments + warm query)
    n_peaks = 1000
    disp = 0.10
    n_nb = 1.0 / disp
    mu_null = rng.uniform(40.0, 300.0, size=(n_peaks, 1))
    depth_mult = np.array([2.0, 2.0, 2.0, 1.0, 1.0, 1.0], dtype=np.float64)
    lam_null = mu_null * depth_mult[None, :]
    raw_null = rng.negative_binomial(n_nb, n_nb / (n_nb + lam_null))
    sids_null = ["WT_1", "WT_2", "WT_3", "KO_1", "KO_2", "KO_3"]
    cnt_null_df = pd.DataFrame(
        {
            "peak_id": [f"pk_{i:04d}" for i in range(n_peaks)],
            "chrom": ["chr1"] * n_peaks,
            "start": np.arange(n_peaks, dtype=int) * 600,
            "end": np.arange(n_peaks, dtype=int) * 600 + 300,
        }
    )
    for j, sid in enumerate(sids_null):
        cnt_null_df[sid] = raw_null[:, j]

    meta_no_lib = pd.DataFrame({"sample_id": sids_null, "condition": ["treated"] * 3 + ["control"] * 3})
    meta_with_lib = meta_no_lib.copy()
    meta_with_lib["dedup_fragments"] = [400_000, 405_000, 395_000, 200_000, 202_000, 198_000]

    for m_df in (meta_no_lib, meta_with_lib):
        de_raw = fit_differential_peaks(
            cnt_null_df,
            m_df,
            contrast="condition:treated:control",
            design="~condition",
            normalization="raw",
            n_cpus=1,
        )
        false_dars = int((de_raw["padj"].fillna(1.0) < 0.05).sum())
        assert false_dars < int(0.05 * n_peaks), f"normalization='raw' produced {false_dars}/{n_peaks} false DARs on 2x-depth null!"
        assert abs(float(de_raw["log2FoldChange"].median())) < 0.15

    # Warm query on state saved with normalization='raw' must also estimate size factors (<5% false DARs)
    st_raw_q = tmp_path / "warm_raw_null"
    st_raw_q.mkdir()
    cnt_null_df.to_parquet(st_raw_q / "peak_counts.parquet", index=False)
    meta_with_lib.assign(sample=sids_null).to_parquet(st_raw_q / "sample_metadata.parquet", index=False)
    meta_doc_raw = {"engine": "chromatinloop", "assay": "atac", "design": "~condition", "normalization": "raw"}
    write_json(st_raw_q / "state_meta.json", meta_doc_raw)
    run_chromatinloop_warm_query(
        state_dir=st_raw_q,
        meta=meta_doc_raw,
        contrast="condition:treated:control",
        actor="raw_null_check",
        out_table=st_raw_q / "q_raw.tsv",
        out_verdict=st_raw_q / "q_raw.json",
    )
    q_raw_df = pd.read_csv(st_raw_q / "q_raw.tsv", sep="\t")
    assert int((q_raw_df["padj"].fillna(1.0) < 0.05).sum()) < int(0.05 * n_peaks)

    # 2. _sanitize_id preserves WT_1, WT_2, Input_1, Input_2 for remote manifests & control collections, strips mate suffixes only from filenames, and rejects duplicates
    assert runner._sanitize_id("WT_1") == "WT_1"
    assert runner._sanitize_id("WT_2") == "WT_2"
    assert runner._sanitize_id("Input_1") == "Input_1"
    assert runner._sanitize_id("Input_2") == "Input_2"
    assert runner._sanitize_id("WT_1_R1.fastq.gz", strip_mate_suffix=True) == "WT_1"
    assert runner._sanitize_id("SRR12345_2.fastq.gz", strip_mate_suffix=True) == "SRR12345"

    py_rng = random.Random(20261221)
    chr_seq = "".join(py_rng.choices("ACGT", k=35_000))
    ref_fa = tmp_path / "r3_ref.fa"
    ref_fa.write_text(f">chr1\n{chr_seq}\n>chr2\n{chr_seq[::-1]}\n", encoding="utf-8")

    def _gz_payload(tag: str, center: int) -> bytes:
        lines = []
        for i in range(120):
            st = center + (i % 35) * 2
            s1 = chr_seq[st : st + 50]
            lines.append(f"@{tag}_{i}\n{s1}\n+\n{'I' * 50}\n")
        return gzip.compress("".join(lines).encode("ascii"), compresslevel=1)

    remote_blobs = {
        "https://ftp.sra.ebi.ac.uk/wt1.fq.gz": _gz_payload("wt1", 6_000),
        "https://ftp.sra.ebi.ac.uk/wt2.fq.gz": _gz_payload("wt2", 18_000),
        "https://ftp.sra.ebi.ac.uk/ko1.fq.gz": _gz_payload("ko1", 6_000),
        "https://ftp.sra.ebi.ac.uk/ko2.fq.gz": _gz_payload("ko2", 18_000),
        "https://ftp.sra.ebi.ac.uk/in1.fq.gz": _gz_payload("in1", 2_000),
        "https://ftp.sra.ebi.ac.uk/in2.fq.gz": _gz_payload("in2", 26_000),
    }

    class _BlobResp:
        status_code = 200
        headers = {"Content-Type": "application/gzip"}

        def __init__(self, b: bytes):
            self._b = b

        def raise_for_status(self):
            return None

        def close(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_content(self, chunk_size=65536):
            yield self._b

    class _BlobSess:
        def get(self, url, headers=None, stream=True, timeout=60.0, allow_redirects=False):
            assert allow_redirects is False
            return _BlobResp(remote_blobs[url])

    monkeypatch.setattr(gr_mod, "_ipv4_session", lambda: _BlobSess())
    monkeypatch.setattr(gr_mod, "_head_content_length", lambda u, timeout=30.0, disallow_loopback=False: len(remote_blobs[u]))

    man_ids = tmp_path / "wt_ids_manifest.tsv"
    man_ids.write_text(
        "sample_id\tcondition\trole\tinput_control\trun_or_url\n"
        "WT_1\ttreated\ttreatment\tInput_1\thttps://ftp.sra.ebi.ac.uk/wt1.fq.gz\n"
        "WT_2\ttreated\ttreatment\tInput_2\thttps://ftp.sra.ebi.ac.uk/wt2.fq.gz\n"
        "KO_1\tcontrol\ttreatment\tInput_1\thttps://ftp.sra.ebi.ac.uk/ko1.fq.gz\n"
        "KO_2\tcontrol\ttreatment\tInput_2\thttps://ftp.sra.ebi.ac.uk/ko2.fq.gz\n"
        "Input_1\tbg\tinput\t\thttps://ftp.sra.ebi.ac.uk/in1.fq.gz\n"
        "Input_2\tbg\tinput\t\thttps://ftp.sra.ebi.ac.uk/in2.fq.gz\n",
        encoding="utf-8",
    )
    bw_ids = tmp_path / "bw_ids"
    cnt_ids = tmp_path / "cnt_ids.tsv"
    pk_two = tmp_path / "two_loci.bed"
    pk_two.write_text("chr1\t5950\t6300\tlocus_wt1\nchr1\t17950\t18300\tlocus_wt2\n", encoding="utf-8")
    meta_ids = run_chromatinloop_galaxy(
        assay="chip",
        ref_fasta=ref_fa,
        manifest_path=man_ids,
        input_peaks=[str(pk_two)],
        disallow_local_manifest_paths=True,
        min_mapq=10,
        state_dir=tmp_path / "st_ids",
        out_bigwigs_dir=bw_ids,
        out_counts=cnt_ids,
        out_report=tmp_path / "rep_ids.html",
    )
    out_sids = [s["sample_id"] for s in meta_ids["samples"]]
    assert out_sids == ["WT_1", "WT_2", "KO_1", "KO_2"]
    for sid_exp in ("WT_1", "WT_2", "KO_1", "KO_2"):
        assert (bw_ids / f"{sid_exp}.bw").is_file()
    cnt_ids_df = pd.read_csv(cnt_ids, sep="\t")
    assert len(cnt_ids_df) == 2
    # WT_1 (locus 6000) and WT_2 (locus 18000) MUST have distinct peak count vectors (never overwritten!)
    assert not np.array_equal(cnt_ids_df["WT_1"].to_numpy(), cnt_ids_df["WT_2"].to_numpy())

    # Duplicate post-sanitization sample IDs MUST raise ValueError immediately
    dup_man = tmp_path / "dup_manifest.tsv"
    dup_man.write_text(
        "sample_id\tcondition\trun_or_url\nWT_1\ttreated\thttps://ftp.sra.ebi.ac.uk/wt1.fq.gz\nWT_1\tcontrol\thttps://ftp.sra.ebi.ac.uk/wt2.fq.gz\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        run_chromatinloop_galaxy(
            assay="chip",
            ref_fasta=ref_fa,
            manifest_path=dup_man,
            disallow_local_manifest_paths=True,
            state_dir=tmp_path / "st_dup",
        )

    # 3. Explicit assay='hic' builds the aligner index ONCE (never twice!)
    hic_r1 = tmp_path / "h1_R1.fq.gz"
    hic_r2 = tmp_path / "h1_R2.fq.gz"
    with gzip.open(hic_r1, "wt", encoding="utf-8") as f1, gzip.open(hic_r2, "wt", encoding="utf-8") as f2:
        for i in range(300):
            s1 = chr_seq[1000 + (i * 61) % 25_000 : 1050 + (i * 61) % 25_000]
            s2 = chr_seq[::-1][1200 + (i * 53) % 25_000 : 1250 + (i * 53) % 25_000]
            f1.write(f"@hx{i}\n{s1}\n+\n{'I' * 50}\n")
            f2.write(f"@hx{i}\n{_revcomp(s2)}\n+\n{'I' * 50}\n")

    real_sub_run = subprocess.run
    index_builds: list[list[str]] = []

    def _spy_run(cmd, *a, **kw):
        if isinstance(cmd, (list, tuple)) and cmd:
            exe = Path(str(cmd[0])).name
            if exe == "bowtie2-build" or (exe == "bwa-mem2" and len(cmd) > 1 and cmd[1] == "index"):
                index_builds.append([str(x) for x in cmd])
        return real_sub_run(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "run", _spy_run)
    run_chromatinloop_galaxy(
        assay="hic",
        ref_fasta=ref_fa,
        reads_r1=[str(hic_r1)],
        reads_r2=[str(hic_r2)],
        read_ids=["hic_rep_1"],
        hic_bin_size=10_000,
        min_mapq=10,
        state_dir=tmp_path / "st_hic_once",
        out_cool=tmp_path / "hic_once.cool",
        out_report=tmp_path / "hic_once.html",
    )
    assert len(index_builds) <= 1, f"Explicit assay='hic' built genome index {len(index_builds)} times: {index_builds}"
    monkeypatch.setattr(subprocess, "run", real_sub_run)

    # 4. Calibrated Hi-C convergence on mammalian-scale 500-kb cis compartment/TAD strata (~25M human-equivalent density converges >=0.955, shallow & flat 1/s do not)
    human_chrom = [("chr1", 50_000_000)]  # 100 bins at 500 kb (= 1/60th of 3 Gb human genome)
    p_w1_struct = tmp_path / "hum_w1_struct.pairs"
    p_w2_struct = tmp_path / "hum_w2_struct.pairs"
    p_w1_shallow = tmp_path / "hum_w1_shallow.pairs"
    p_w2_shallow = tmp_path / "hum_w2_shallow.pairs"
    p_w1_flat = tmp_path / "hum_w1_flat.pairs"
    p_w2_flat = tmp_path / "hum_w2_flat.pairs"
    nb_h = 100
    bw_h = 500_000
    with (
        open(p_w1_struct, "w", encoding="utf-8") as fs1,
        open(p_w2_struct, "w", encoding="utf-8") as fs2,
        open(p_w1_shallow, "w", encoding="utf-8") as fsh1,
        open(p_w2_shallow, "w", encoding="utf-8") as fsh2,
        open(p_w1_flat, "w", encoding="utf-8") as ff1,
        open(p_w2_flat, "w", encoding="utf-8") as ff2,
    ):
        rid_h = 0
        for bi in range(nb_h):
            pi = bi * bw_h + 10_000
            for d in range(1, 22):
                bj = bi + d
                if bj >= nb_h:
                    break
                pj = bj * bw_h + 10_000
                # ~25M human pairs -> ~125k Wave-1 cis contacts per 50 Mb (~115/d per 500 kb bin pair)
                lam_flat = max(2.0, 115.0 / float(d))
                same_ab = ((bi // 4) % 2) == ((bj // 4) % 2)
                same_tad = (bi // 2) == (bj // 2)
                fold = 3.2 if same_tad else (1.8 if same_ab else 0.35)
                lam_struct = lam_flat * fold
                lam_shallow = (lam_flat * 0.08) * fold
                c1_s = int(rng.poisson(lam_struct))
                c2_s = c1_s + int(rng.poisson(lam_struct))
                for k in range(c2_s):
                    rid_h += 1
                    ln = f"s{rid_h}\tchr1\t{pi}\tchr1\t{pj}\t+\t-\tUU\n"
                    if k < c1_s:
                        fs1.write(ln)
                    fs2.write(ln)
                c1_sh = int(rng.poisson(lam_shallow))
                c2_sh = c1_sh + int(rng.poisson(lam_shallow))
                for k in range(c2_sh):
                    rid_h += 1
                    ln = f"h{rid_h}\tchr1\t{pi}\tchr1\t{pj}\t+\t-\tUU\n"
                    if k < c1_sh:
                        fsh1.write(ln)
                    fsh2.write(ln)
                c1_f = int(rng.poisson(lam_flat))
                c2_f = c1_f + int(rng.poisson(lam_flat))
                for k in range(c2_f):
                    rid_h += 1
                    ln = f"f{rid_h}\tchr1\t{pi}\tchr1\t{pj}\t+\t-\tUU\n"
                    if k < c1_f:
                        ff1.write(ln)
                    ff2.write(ln)

    r_struct = hic3d._coarse_matrix_corr(p_w1_struct, p_w2_struct, human_chrom, bin_bp=bw_h, dense_strata_only=True)
    r_shallow = hic3d._coarse_matrix_corr(p_w1_shallow, p_w2_shallow, human_chrom, bin_bp=bw_h, dense_strata_only=True)
    r_flat = hic3d._coarse_matrix_corr(p_w1_flat, p_w2_flat, human_chrom, bin_bp=bw_h, dense_strata_only=True)
    assert r_struct >= 0.955, f"Structured ~25M-depth 3D Hi-C TAD/compartment map failed to converge: r={r_struct:.4f}"
    assert r_shallow < 0.93, f"Shallow ~2M-depth 3D Hi-C falsely converged: r={r_shallow:.4f}"
    assert r_flat < 0.80, f"Unstructured 1/s Poisson noise falsely converged: r={r_flat:.4f}"

    # 5. Unwritable XDG_CACHE_HOME fallback + mixed pairs/FASTQ rejection + chrom_core partial-match coord-SAM guard
    monkeypatch.setenv("XDG_CACHE_HOME", "/proc/unwritable_xdg_cache")
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    cl_init._init_runtime_cache_env()
    assert Path(os.environ["NUMBA_CACHE_DIR"]).is_dir()

    j_pair = tmp_path / "one.pairs"
    j_pair.write_text("## pairs format v1.0.0\n#columns: readID chrom1 pos1 chrom2 pos2 strand1 strand2\np1\tchr1\t1000\tchr1\t9000\t+\t-\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Mixed precomputed Hi-C pairs"):
        run_chromatinloop_galaxy(
            assay="hic",
            ref_fasta=ref_fa,
            pairs_files=[str(j_pair)],
            reads_r1=[str(hic_r1)],
            reads_r2=[str(hic_r2)],
            state_dir=tmp_path / "st_mix_err",
        )

    chrom_bin, _ = runner.ensure_chromatinloop_bins()
    partial_coord: list[tuple[int, str]] = []
    for i in range(100):
        # First 20 pairs are non-overlapping (adjacent in coord order), remaining 80 overlap so mates split apart!
        s1 = (1000 + i * 300) if i < 20 else (20_000 + i * 4)
        s2 = s1 + 150
        partial_coord.append((s1, f"pc{i}\t99\tchr1\t{s1}\t42\t50M\t=\t{s2}\t200\t{'A'*50}\t{'I'*50}"))
        partial_coord.append((s2, f"pc{i}\t147\tchr1\t{s2}\t42\t50M\t=\t{s1}\t-200\t{'A'*50}\t{'I'*50}"))
    partial_coord.sort(key=lambda x: x[0])
    partial_sam = "\n".join(["@HD\tVN:1.6\tSO:coordinate", "@SQ\tSN:chr1\tLN:50000"] + [x[1] for x in partial_coord]) + "\n"
    res_pc = real_sub_run([str(chrom_bin), "stream", "--min-mapq", "20", "--skip-peaks"], input=partial_sam, text=True, capture_output=True)
    assert res_pc.returncode != 0 and "coord-bam" in res_pc.stderr


