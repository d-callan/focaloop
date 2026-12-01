"""Ultrareview WS2 statistical simulations and regression tests.

Verifies:
  1. Null-cohort calibration (n=1, 2, 3, 5 per arm, CV=0.3, 2,000 genes) + batch covariates + bh_adjust NaNs
  2. Read-split holdout (0/30 false confirmations under biological null) vs n=4/arm biological holdout + min-p Bonferroni
  3. Cumulative stable proportions in StopGate converging at iteration 2-3 (not 1/delta_tol = 51)
  4. Length-aware EM on nested 100-bp inside 1000-bp target (~1:10 read counts / equal per-bp expression) + RunSpec guards
  5. variants.py zero-depth/missing control -> 'undetermined' and multi-allelic probe sharing
  6. HttpRangeSource 200 OK Range-ignoring & missing Content-Length guards, XsraSource pct_archive, manifest path guard
  7. VariationLoop Query Fst accuracy on multiallelic 1/2, ALT-order swaps, left-normalized indels, and low-depth cohorts
"""

from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

import focaloop
from focaloop import archive, galaxy_runners
from focaloop.blueprint import StopGateConfig
from focaloop.conditioner import EqClass, backward_condition, solve_em
from focaloop.engine import STATE_META, RunSpec, load_targets, write_json
from focaloop.hooks import HypothesisLedger, partition_biological_holdout
from focaloop.kernels import Kernel, KmerEqKernel, KmerIndex, MapResult
from focaloop.ops import run_query
from focaloop.state import TARGET_ACCUMULATOR_SCHEMA, FocaloopStateStore
from focaloop.stats import bh_adjust, contrast_table
from focaloop.stop_gate import StopGate
from focaloop.streamer import FastqBlockReader, HttpRangeSource, XsraSource, open_source
from focaloop.tournament import run_tournament
from focaloop.variants import AlleleProbes, Site, variant_table


def _build_acc_from_matrix(
    counts: np.ndarray,
    sample_names: list[str],
    sample_cond: dict[str, str],
    *,
    partition: str = "discovery",
    sample_batch: dict[str, str] | None = None,
) -> pd.DataFrame:
    n_genes, n_samps = counts.shape
    gids = np.tile([f"g{g:04d}" for g in range(n_genes)], n_samps)
    sids = np.repeat(sample_names, n_genes)
    conds = np.array([sample_cond[s] for s in sids], dtype=object)
    eff = counts.T.reshape(-1).astype(float)
    df = pd.DataFrame(
        {
            "run_id": sids,
            "sample": sids,
            "condition": conds,
            "partition": partition,
            "target_id": gids,
            "assembly_id": "primary",
            "group_id": gids,
            "length_bp": 1000,
            "unique_primary": eff,
            "unique_alt_or_antisense": 0.0,
            "effective_count": eff,
            "assignment_variance": 0.0,
        }
    )
    if sample_batch is not None:
        df["batch"] = [sample_batch.get(s, "") for s in sids]
    return df


# ============================================================================
# 1. Null-cohort calibration (n=1, 2, 3, 5 per arm, CV=0.3, 2,000 genes) + batch
# ============================================================================


def test_s4_null_calibration_moderated_t_and_n1_refusal() -> None:
    rng = np.random.default_rng(20261201)
    n_genes = 2000

    # n=1 per arm MUST refuse p-values/padj (emit descriptive log2fc + warning instead of Poisson fake DEGs)
    mu_1 = rng.lognormal(4.5, 0.9, size=(n_genes, 1))
    r_nb = 1.0 / (0.3**2)
    p_nb = r_nb / (r_nb + mu_1)
    c_1 = rng.negative_binomial(r_nb, p_nb, size=(n_genes, 2)).astype(float)
    s_names_1 = ["a0", "b0"]
    s_cond_1 = {"a0": "treated", "b0": "control"}
    acc_1 = _build_acc_from_matrix(c_1, s_names_1, s_cond_1)
    warns_1: list[str] = []
    with pytest.warns(UserWarning, match="unreplicated"):
        tbl_1 = contrast_table(acc_1, s_cond_1, ("treated", "control"), warnings_out=warns_1)
    assert len(warns_1) == 1
    assert tbl_1["log2fc"].notna().all()
    assert tbl_1["pvalue"].isna().all()
    assert tbl_1["padj"].isna().all()
    assert tbl_1.attrs["inference_status"] == "descriptive_unreplicated"

    # n=2, 3, 5 per arm: empirical FDR with 10% planted DEGs + 90% null genes AND global-null FWER <= 0.08
    for n_arm in (2, 3, 5):
        s_names = [f"a{i}" for i in range(n_arm)] + [f"b{i}" for i in range(n_arm)]
        s_cond = {s: ("treated" if s.startswith("a") else "control") for s in s_names}
        fdr_realizations: list[float] = []
        null_fwer_hits = 0
        n_trials = 25
        for _ in range(n_trials):
            mu = rng.lognormal(4.6, 0.8, size=(n_genes, 1))
            cv_g = 0.3 * rng.lognormal(0.0, 0.2, size=(n_genes, 1))
            r_g = 1.0 / (cv_g**2)
            # Global null check
            p_null = r_g / (r_g + mu)
            c_null = rng.negative_binomial(r_g, p_null, size=(n_genes, 2 * n_arm)).astype(float)
            tbl_null = contrast_table(_build_acc_from_matrix(c_null, s_names, s_cond), s_cond, ("treated", "control"))
            if int((tbl_null["padj"] < 0.05).sum()) > 0:
                null_fwer_hits += 1

            # 10% true DEGs (200 genes with 4x fold change) + 1800 null genes -> check realized FDP at q < 0.05
            mu_mat = np.repeat(mu, 2 * n_arm, axis=1)
            true_de = np.zeros(n_genes, dtype=bool)
            true_de[:200] = True
            mu_mat[:100, :n_arm] *= 4.0
            mu_mat[100:200, :n_arm] *= 0.25
            p_mix = r_g / (r_g + mu_mat)
            c_mix = rng.negative_binomial(r_g, p_mix).astype(float)
            tbl_mix = contrast_table(_build_acc_from_matrix(c_mix, s_names, s_cond), s_cond, ("treated", "control"))
            called = tbl_mix[tbl_mix["padj"] < 0.05]["group_id"].tolist()
            if called:
                false_disc = sum(1 for gid in called if int(gid[1:]) >= 200)
                fdr_realizations.append(false_disc / float(len(called)))
            else:
                fdr_realizations.append(0.0)

        empirical_fdr = float(np.mean(fdr_realizations))
        null_fwer = null_fwer_hits / float(n_trials)
        assert empirical_fdr <= 0.08, f"n={n_arm} empirical FDR {empirical_fdr:.3f} exceeded 0.08"
        assert null_fwer <= 0.12, f"n={n_arm} global-null FWER {null_fwer:.3f} too high"


def test_s4_batch_covariate_adjustment_and_bh_nan_masking() -> None:
    # Strong batch effect (+3 log2 units in batch B2 on 60 genes) with unbalanced batches must not create false DEGs
    rng = np.random.default_rng(77)
    n_genes = 400
    s_names = [f"a{i}" for i in range(8)] + [f"b{i}" for i in range(8)]
    s_cond = {s: ("A" if s.startswith("a") else "B") for s in s_names}
    # Unbalanced batch (not perfectly confounded): A has 7 B2 + 1 B1, B has 1 B2 + 7 B1
    s_batch = {
        **{f"a{i}": ("B1" if i == 0 else "B2") for i in range(8)},
        **{f"b{i}": ("B2" if i == 0 else "B1") for i in range(8)},
    }

    base_mu = rng.uniform(100.0, 300.0, size=(n_genes, len(s_names)))
    for j, s in enumerate(s_names):
        if s_batch[s] == "B2":
            # 60 genes jump 8x in batch B2 (pure batch artifact, zero true condition effect!)
            base_mu[:60, j] *= 8.0
    counts = rng.poisson(base_mu).astype(float)
    acc = _build_acc_from_matrix(counts, s_names, s_cond)

    unadj = contrast_table(acc, s_cond, ("A", "B"))
    adj = contrast_table(acc, s_cond, ("A", "B"), sample_batch=s_batch)
    # Without batch adjustment, the unbalanced 8x batch effect creates dozens of false DEGs
    assert int((unadj["padj"] < 0.05).sum()) >= 50
    # With ~ batch + condition OLS adjustment, false DEGs collapse to ~0
    assert int((adj["padj"] < 0.05).sum()) <= 2

    # bh_adjust preserves NaN ONLY where input was NaN
    p_in = [0.005, float("nan"), 0.02, 0.50, float("nan")]
    q_out = bh_adjust(p_in)
    assert list(np.isnan(q_out)) == [False, True, False, False, True]
    assert q_out[0] == pytest.approx(0.005 * 3 / 1)
    assert q_out[2] == pytest.approx(0.02 * 3 / 2)


# ============================================================================
# 2. S1-S3 Holdout semantics: read-split 0/30 vs biological holdout + Bonferroni
# ============================================================================


def test_s1_s2_s3_holdout_false_confirmation_control_and_lineage(tmp_path: Path) -> None:
    rng = np.random.default_rng(909)
    n_genes = 2000
    r_nb = 1.0 / (0.3**2)

    # (a) 30 biological-null trials with read-level 75/25 technical split (n=3/arm):
    #     Previously confirmed 99/100 trials; now MUST confirm 0/30!
    tech_confirmations = 0
    s_3v3 = ["c1", "c2", "c3", "t1", "t2", "t3"]
    cond_3v3 = {s: ("treated" if s.startswith("t") else "control") for s in s_3v3}
    for trial in range(30):
        mu = rng.lognormal(4.8, 0.7, size=(n_genes, 1))
        p_nb = r_nb / (r_nb + mu)
        tot_counts = rng.negative_binomial(r_nb, p_nb, size=(n_genes, 6))
        disc_counts = rng.binomial(tot_counts, 0.75).astype(float)
        hold_counts = (tot_counts - disc_counts).astype(float)

        st = tmp_path / f"tech_{trial}"
        store = FocaloopStateStore(st)
        acc_df = pd.concat(
            [
                _build_acc_from_matrix(disc_counts, s_3v3, cond_3v3, partition="discovery"),
                _build_acc_from_matrix(hold_counts, s_3v3, cond_3v3, partition="holdout"),
            ],
            ignore_index=True,
        )
        store.write("target_accumulators", pa.Table.from_pandas(acc_df, schema=TARGET_ACCUMULATOR_SCHEMA, preserve_index=False))
        write_json(
            st / STATE_META,
            {
                "blueprint_id": "panexpr",
                "modality": "expression",
                "holdout_kind": "technical_split",
                "samples": [{"sample": s, "condition": cond_3v3[s], "batch": ""} for s in s_3v3],
            },
        )
        res = run_query(st, "treated:control", "agent:sim", st / "q.tsv", st / "v.json", alpha_budget=0.05)
        q_tech_df = pd.read_csv(st / "q.tsv", sep="\t")
        assert not bool(q_tech_df["holdout_pass"].dropna().any())
        if res["verdict"]["confirmed"]:
            tech_confirmations += 1
    assert tech_confirmations == 0

    # Verify <6 per arm keeps 100% of biological samples in discovery (never 1v1 holdout)
    disc_4, hold_4, hkind_4 = partition_biological_holdout(
        {"control": [f"c{i}" for i in range(4)], "treated": [f"t{i}" for i in range(4)]}
    )
    assert hkind_4 == "technical_split"
    assert len(disc_4["control"]) == 4 and len(disc_4["treated"]) == 4
    assert hold_4["control"] == [] and hold_4["treated"] == []

    # (b) 60 adversarial biological-null trials on 6v6 (4v4 discovery + 2v2 holdout) with
    #     lognormal heterogeneous dispersion across 2,000 genes, selecting g* = argmin p_disc
    #     AND passing explicit hypothesis=g* to try to game multiplicity:
    #     - n_candidates_selected_from MUST still equal ~2,000 (no n_cand=1 bypass),
    #     - empirical false-confirmation rate MUST stay <= 0.06,
    #     - selected-top-gene holdout p < 0.05 rate MUST stay calibrated (<= 0.10, never 0.30+).
    s_6v6 = [f"c{i}" for i in range(6)] + [f"t{i}" for i in range(6)]
    cond_6v6 = {s: ("treated" if s.startswith("t") else "control") for s in s_6v6}
    disc_g, hold_g, hkind = partition_biological_holdout(
        {"control": [f"c{i}" for i in range(6)], "treated": [f"t{i}" for i in range(6)]}
    )
    assert hkind == "biological_sample"
    disc_samps = disc_g["control"] + disc_g["treated"]
    hold_samps = hold_g["control"] + hold_g["treated"]
    assert len(disc_samps) == 8 and len(hold_samps) == 4

    n_adv_trials = 60
    bio_confirmations = 0
    selected_holdout_p05 = 0
    for trial in range(n_adv_trials):
        cvs = 0.30 * np.exp(rng.normal(0.0, 0.50, size=(n_genes, 1)))
        r_het = 1.0 / np.maximum(cvs**2, 1e-6)
        mu = rng.uniform(35.0, 450.0, size=(n_genes, 1))
        p_het = r_het / (r_het + mu)
        c_disc = rng.negative_binomial(r_het, p_het, size=(n_genes, len(disc_samps))).astype(float)
        c_hold = rng.negative_binomial(r_het, p_het, size=(n_genes, len(hold_samps))).astype(float)

        st = tmp_path / f"bio_{trial}"
        store = FocaloopStateStore(st)
        acc_df = pd.concat(
            [
                _build_acc_from_matrix(c_disc, disc_samps, cond_6v6, partition="discovery"),
                _build_acc_from_matrix(c_hold, hold_samps, cond_6v6, partition="holdout"),
            ],
            ignore_index=True,
        )
        store.write("target_accumulators", pa.Table.from_pandas(acc_df, schema=TARGET_ACCUMULATOR_SCHEMA, preserve_index=False))
        write_json(
            st / STATE_META,
            {
                "blueprint_id": "panexpr",
                "modality": "expression",
                "holdout_kind": "biological_sample",
                "samples": [{"sample": s, "condition": cond_6v6[s], "batch": ""} for s in s_6v6],
            },
        )
        disc_preview = contrast_table(acc_df, cond_6v6, ("treated", "control"), partition="discovery")
        top_gid = str(disc_preview.iloc[0]["group_id"])
        res = run_query(
            st,
            "treated:control",
            "agent:sim",
            st / "q.tsv",
            st / "v.json",
            hypothesis=top_gid,
            alpha_budget=0.05,
        )
        assert res["verdict"]["n_candidates_selected_from"] >= 1900
        hp = res["verdict"]["holdout_pvalue"]
        if hp is not None and float(hp) < 0.05:
            selected_holdout_p05 += 1
        if res["verdict"]["confirmed"]:
            bio_confirmations += 1

    emp_fcr = bio_confirmations / float(n_adv_trials)
    emp_hp05 = selected_holdout_p05 / float(n_adv_trials)
    assert emp_fcr <= 0.06, f"Adversarial false-confirmation rate {emp_fcr:.3f} ({bio_confirmations}/{n_adv_trials}) > 0.06"
    assert emp_hp05 <= 0.10, f"Selected-gene holdout p<0.05 rate {emp_hp05:.3f} ({selected_holdout_p05}/{n_adv_trials}) is anti-conservative"

    # (c) S3 Parent bundle SHA-256 lineage tracking across chained archives + zero holdout leakage in out_table
    st_lin = tmp_path / "bio_0"
    arc0 = archive.pack_state(st_lin, tmp_path / "chain0.tar.zst")
    arc1 = tmp_path / "chain1.tar.zst"
    sha0 = archive._hash_file(arc0)[1]
    q_out = run_query(
        arc0, "treated:control", "human", tmp_path / "qlin.tsv", tmp_path / "vlin.json", out_state_archive=arc1
    )
    assert q_out["parent_bundle_sha256"] == sha0
    assert q_out["verdict"]["parent_bundle_sha256"] == sha0
    assert ";" not in q_out["lineage_note"]
    q_tbl = pd.read_csv(tmp_path / "qlin.tsv", sep="\t")
    assert "pvalue_holdout" not in q_tbl.columns and "log2fc_holdout" not in q_tbl.columns


# ============================================================================
# 3. StopGate cumulative stable proportions converge at iteration 2-3 (not 51)
# ============================================================================


def test_stop_gate_cumulative_stable_proportions_converge_immediately() -> None:
    cfg = StopGateConfig(
        min_posterior_precision=25.0,
        max_tech_var_fraction=0.25,
        delta_tol=0.02,
        min_iterations=2,
        max_bytes=100_000_000,
    )
    cond = {"a1": "A", "a2": "A", "a3": "A", "b1": "B", "b2": "B", "b3": "B"}
    rng = np.random.default_rng(17)
    base_rates = rng.uniform(50.0, 500.0, size=30)
    # Biological variation across samples (CV ~ 0.35 so V_tech / (V_tech + V_bio) < 0.25)
    sample_rates = {s: base_rates * rng.lognormal(0.0, 0.35, size=30) for s in cond}

    gate = StopGate(cfg)
    converged_iter = None
    cum_counts = {s: np.zeros(30, dtype=float) for s in cond}
    for it in range(1, 20):
        for s in cond:
            # Add an independent fresh batch of reads every iteration (true cumulative stream!)
            cum_counts[s] += rng.poisson(sample_rates[s])
        rows = [
            {"sample": s, "target_id": f"t{ti}", "effective_count": float(c), "assignment_variance": 0.0}
            for s, vec in cum_counts.items()
            for ti, c in enumerate(vec)
        ]
        dec = gate.evaluate(pd.DataFrame(rows), cond, it, it * 8192, False)
        if dec.converged:
            converged_iter = it
            break

    assert converged_iter is not None
    assert 2 <= converged_iter <= 3, f"Expected convergence at iteration 2-3, got {converged_iter}"


# ============================================================================
# 4. Nested 100-bp in 1000-bp target EM + RunSpec duplicate run_id & SRR file path
# ============================================================================


def test_nested_target_length_aware_em_and_runspec_guards(tmp_path: Path) -> None:
    # S (100 bp) nested inside L (1000 bp), equal per-bp coverage (1 read/bp):
    # L gets 900 unique reads from its unique 900 bp, S gets 0 unique reads, and {S, L} share 200 ambiguous reads.
    # True read counts: S = 100, L = 1000 (1:10 read count, equal 1.0 read/bp expression).
    res = solve_em(
        ["S", "L"],
        {"S": 0.0, "L": 900.0},
        [EqClass(("S", "L"), (0.0, 0.0), (True, True), 200.0)],
        dirichlet_alpha=0.0,
        max_iter=500,
        tol=1e-7,
        lengths={"S": 100.0, "L": 1000.0},
    )
    assert res.converged
    assert res.effective["S"] == pytest.approx(100.0, rel=0.02)
    assert res.effective["L"] == pytest.approx(1000.0, rel=0.01)
    # Per-bp density is equal (~1.0 read/bp for both S and L)
    assert (res.effective["S"] / 100.0) == pytest.approx(res.effective["L"] / 1000.0, rel=0.02)

    # Duplicate run_id across samples is rejected in RunSpec AND in backward_condition
    (tmp_path / "targets.fa").write_text(">t1\n" + "ACGT" * 25 + "\n", encoding="utf-8")
    (tmp_path / "SRR999001.fastq.gz").write_bytes(b"placeholder")
    (tmp_path / "b.fastq.gz").write_bytes(b"placeholder")

    bad_spec = tmp_path / "bad_spec.yml"
    bad_spec.write_text(
        yaml.safe_dump(
            {
                "targets": "targets.fa",
                "samples": [
                    {"sample": "s1", "condition": "A", "run_id": "SRR_SHARED", "reads": "SRR999001.fastq.gz"},
                    {"sample": "s2", "condition": "B", "run_id": "SRR_SHARED", "reads": "b.fastq.gz"},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate run_id"):
        RunSpec.load(bad_spec)

    # Relative path beginning with SRR* resolves against spec directory when file exists locally
    ok_spec = tmp_path / "ok_spec.yml"
    ok_spec.write_text(
        yaml.safe_dump(
            {
                "targets": "targets.fa",
                "samples": [
                    {"sample": "s1", "condition": "A", "reads": "SRR999001.fastq.gz"},
                    {"sample": "s2", "condition": "B", "reads": "SRR1234567"},
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = RunSpec.load(ok_spec)
    assert Path(loaded.samples[0]["reads"]) == tmp_path / "SRR999001.fastq.gz"
    assert loaded.samples[1]["reads"] == "SRR1234567"


# ============================================================================
# 5. variants.py zero-depth control -> 'undetermined' & multi-allelic probe sharing
# ============================================================================


def test_variants_undetermined_copy_ratio_and_multiallelic_probes() -> None:
    # Zero-depth or missing single-copy controls -> 'undetermined' (never 'present' or 'low')
    eff = pd.DataFrame(
        [
            {"sample": "S1", "group_id": "hrp2", "effective_count": 0.0},
            {"sample": "S1", "group_id": "pfmdr1", "effective_count": 50.0},
            {"sample": "S1", "group_id": "ctrl_1", "effective_count": 0.0},
        ]
    )
    lengths = {"hrp2": 1000, "pfmdr1": 1000, "ctrl_1": 1000}
    vt_zero_ctrl = variant_table(
        pd.DataFrame(),
        eff,
        lengths,
        {"cnv_genes": ["pfmdr1"], "deletion_genes": ["hrp2"], "single_copy_controls": ["ctrl_1"]},
    ).set_index("feature_id")
    assert vt_zero_ctrl.loc["hrp2", "call"] == "undetermined"
    assert vt_zero_ctrl.loc["pfmdr1", "call"] == "undetermined"

    vt_no_ctrl = variant_table(
        pd.DataFrame(),
        eff,
        lengths,
        {"cnv_genes": ["pfmdr1"], "deletion_genes": ["hrp2"], "single_copy_controls": []},
    ).set_index("feature_id")
    assert vt_no_ctrl.loc["hrp2", "call"] == "undetermined"
    assert vt_no_ctrl.loc["pfmdr1", "call"] == "undetermined"

    # Multi-allelic sites at the exact same position share the ref probe accurately
    flank_l = "AACCTTGGACCTGGAACCTT"
    flank_r = "TGCATGCATGCATGCATGCA"
    target_seq = flank_l + "A" + flank_r
    sites = [
        Site("codon76_G", "pfcrt", len(flank_l), "A", "G", "snp"),
        Site("codon76_T", "pfcrt", len(flank_l), "A", "T", "snp"),
    ]
    probes = AlleleProbes(sites, {"pfcrt": target_seq}, k=31)
    reads = [target_seq] * 20 + [flank_l + "T" + flank_r]
    counts = probes.count(reads)
    # Both sites receive all 20 ref reads; site 2 gets (20, 1) -> AF=1/21 ('ref'), NOT (0, 1) -> AF=1.0 ('alt')!
    assert counts[0].tolist() == [20, 0]
    assert counts[1].tolist() == [20, 1]


# ============================================================================
# 6. Streamer guards, XsraSource pct_archive, manifest path guard & version 0.5.0
# ============================================================================


def test_streamer_4xx_xsra_pct_and_manifest_local_path_guard(tmp_path: Path, monkeypatch) -> None:
    # 404 fails immediately without retries
    calls_404 = 0

    class _404Handler(SimpleHTTPRequestHandler):
        def log_message(self, *a) -> None:
            pass

        def do_GET(self) -> None:
            nonlocal calls_404
            calls_404 += 1
            self.send_response(404)
            self.send_header("Content-Length", "9")
            self.end_headers()
            self.wfile.write(b"not found")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _404Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/missing.fq.gz"
        src = HttpRangeSource(url, total_bytes=1024, retries=4, backoff_base=0.5)
        with pytest.raises(RuntimeError, match="404"):
            src.read_range(0, 512)
        assert calls_404 == 1
    finally:
        srv.shutdown()

    # XsraSource pct_of_archive reports realistic % when archive_bytes is known via ODP HEAD
    fake_bin = tmp_path / "xsra"
    fake_bin.write_text("#!/bin/sh\nprintf '@r1\\nACGTACGT\\n+\\nIIIIIIII\\n'\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    xsrc = XsraSource("SRR123456", str(fake_bin), prime_bytes=8, archive_bytes=100, decoded_per_archive_byte=4.0)
    assert xsrc.estimated_total_bytes == 400
    assert 0.0 < xsrc.pct_of_archive(100) < 100.0
    _ = list(FastqBlockReader(xsrc, "SRR123456", block_bytes=1024, holdout_fraction=0.0))
    assert xsrc.pct_of_archive(xsrc.bytes_read) == pytest.approx(100.0)

    # _resolve_panexpr_manifest rejects undeclared local server paths by default unless allow_local_manifest_paths=True
    secret = tmp_path / "secret.fq"
    secret.write_text("@r1\nACGT\n+\nIIII\n", encoding="utf-8")
    mf = tmp_path / "bad_manifest.tsv"
    mf.write_text(f"sample_id\tcondition\trun_or_url\ns1\tctrl\t{secret}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="disallowed"):
        galaxy_runners._resolve_panexpr_manifest(mf)
    resolved_ok, _, _ = galaxy_runners._resolve_panexpr_manifest(mf, allow_local_manifest_paths=True)
    assert len(resolved_ok.runs) == 1
    with pytest.raises(ValueError, match="disallowed"):
        galaxy_runners._resolve_panexpr_manifest(
            mf, allow_local_manifest_paths=True, disallow_local_manifest_paths=True
        )
    assert focaloop.__version__.startswith("0.5.")


# ============================================================================
# 7. VariationLoop Query Fst (multiallelic 1/2, ALT swap, left-norm, DP<5) & Tournament precision
# ============================================================================


def test_variation_query_fst_multiallelic_alt_swap_left_norm_and_low_dp(tmp_path: Path) -> None:
    from tests.test_review_041_core_query import _make_variation_state

    # Cohort: Group A = [a1, a2], Group B = [b1, b2, b_low]
    # Site 1 (chr1:1000, ref=A, alts T and G):
    #   a1: alt="T,G", gt="1/2", dp=30 -> T:0.5, G:0.5
    #   a2: alt="G,T", gt="1/2", dp=30 (ALT order swapped!) -> T:0.5, G:0.5  => Group A AF(T)=0.5, AF(G)=0.5
    #   b1: alt="T",   gt="1/1", dp=30 -> T:1.0, G:0.0
    #   b2: hom-ref (unrecorded, dp>=30) -> T:0.0, G:0.0                   => Group B AF(T)=0.5, AF(G)=0.0
    #   b_low: low depth dp=3 (< min_callable_dp=5) -> excluded from N_called! (so n_group_b == 2, NOT 3!)
    # Site 2 (indel left-normalization):
    #   a1: pos=2000, ref="ATT", alt="AT", gt="1/1", dp=30 -> normalizes to (2000, "AT", "A")
    #   a2: pos=2000, ref="AT",  alt="A",  gt="1/1", dp=30 -> normalizes to (2000, "AT", "A")
    #   b1, b2: hom-ref -> AF_A = 1.0, AF_B = 0.0 -> Hudson Fst = 1.0!
    samples = [
        {"sample": "a1", "group": "A", "reads_counted": 2000, "median_depth": 30.0},
        {"sample": "a2", "group": "A", "reads_counted": 2000, "median_depth": 30.0},
        {"sample": "b1", "group": "B", "reads_counted": 2000, "median_depth": 30.0},
        {"sample": "b2", "group": "B", "reads_counted": 2000, "median_depth": 30.0},
        {"sample": "b_low", "group": "B", "reads_counted": 120, "median_depth": 3.0},
    ]
    v_rows = [
        {"sample_id": "a1", "chrom": "chr1", "pos": 1000, "ref": "A", "alt": "T,G", "gt": "1/2", "dp": 30.0},
        {"sample_id": "a2", "chrom": "chr1", "pos": 1000, "ref": "A", "alt": "G,T", "gt": "1/2", "dp": 30.0},
        {"sample_id": "b1", "chrom": "chr1", "pos": 1000, "ref": "A", "alt": "T", "gt": "1/1", "dp": 30.0},
        {"sample_id": "b_low", "chrom": "chr1", "pos": 1000, "ref": "A", "alt": "T", "gt": "0/0", "dp": 3.0},
        {"sample_id": "a1", "chrom": "chr1", "pos": 2000, "ref": "ATT", "alt": "AT", "gt": "1/1", "dp": 30.0},
        {"sample_id": "a2", "chrom": "chr1", "pos": 2000, "ref": "AT", "alt": "A", "gt": "1/1", "dp": 30.0},
    ]
    st_dir = _make_variation_state(tmp_path / "vl_fst_fix", samples, v_rows, ploidy="diploid")
    res = run_query(st_dir, "group=A:B", "human", tmp_path / "fst.tsv", tmp_path / "fst.json", mode="fst")
    df = pd.read_csv(tmp_path / "fst.tsv", sep="\t")

    #Zero raw 'T,G' or 'G,T' rows; exactly 3 canonical biallelic rows: (1000,A,G), (1000,A,T), (2000,AT,A)
    assert all("," not in str(a) for a in df["alt"])
    by_key = {(int(r.pos), str(r.ref), str(r.alt)): r for r in df.itertuples()}
    assert set(by_key) == {(1000, "A", "G"), (1000, "A", "T"), (2000, "AT", "A")}

    r_g = by_key[(1000, "A", "G")]
    assert r_g.n_group_a == 2 and r_g.n_group_b == 2
    assert r_g.af_group_a == pytest.approx(0.5) and r_g.af_group_b == pytest.approx(0.0)

    r_t = by_key[(1000, "A", "T")]
    assert r_t.n_group_a == 2 and r_t.n_group_b == 2
    assert r_t.af_group_a == pytest.approx(0.5) and r_t.af_group_b == pytest.approx(0.5)

    r_ind = by_key[(2000, "AT", "A")]
    assert r_ind.n_group_a == 2 and r_ind.n_group_b == 2
    assert r_ind.af_group_a == pytest.approx(1.0) and r_ind.af_group_b == pytest.approx(0.0)
    assert r_ind.hudson_fst == pytest.approx(1.0)


def test_promiscuous_kernel_loses_tournament() -> None:
    td = Path(__file__).resolve().parent.parent / "blueprints" / "panexpr" / "test-data"
    index = KmerIndex(load_targets(td / "targets.fa"), k=31)
    real_reads = [r for b in FastqBlockReader(open_source(td / "ctrl1.fastq.gz")[0], "c1", 65536) for r in b.reads]

    class _PromiscuousKernel(Kernel):
        name = "promiscuous_all"
        label = "assigns every read to every non-decoy target"

        def available(self) -> bool:
            return True

        def map_reads(self, reads):
            non_decoy = tuple(i for i, t in enumerate(index.targets) if not t.is_decoy)
            cand = (non_decoy, tuple(0.0 for _ in non_decoy), tuple(True for _ in non_decoy))
            return MapResult([cand for _ in reads], np.zeros(len(reads), dtype=bool))

    res = run_tournament([_PromiscuousKernel(), KmerEqKernel(index)], index, real_reads, n_per_regime=100)
    board = {s.kernel: s for s in res.board}
    assert res.winner == "kmer_eq"
    assert board["promiscuous_all"].synthetic_precision < 0.25
    assert board["promiscuous_all"].gate_passed is False
    assert board["kmer_eq"].synthetic_precision > 0.90
    assert board["kmer_eq"].optimality_score > board["promiscuous_all"].optimality_score


def test_r2_ws2_fork_lineage_site_panel_non_inferential_variants_blueprint_and_ssrf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    import yaml
    from focaloop.blueprint import blueprint_from_dict, load_blueprint, regime_settings
    from focaloop.engine import FocaloopRun, RunSpec
    from focaloop.hooks import HypothesisLedger
    from focaloop.runners_expression import _check_remote_url_ssrf, _head_content_length
    from tests.test_review_041_core_query import _make_expression_state

    # 1. site_panel holdout (same samples, held-out loci) cannot biologically confirm
    ledger_sp = HypothesisLedger(alpha_budget=0.05)
    v_sp = ledger_sp.evaluate_query(
        "q0001",
        "human",
        "site:Ghana_vs_Mali:hudson_fst",
        0.32,
        1e-6,
        0.29,
        1e-5,
        holdout_kind="site_panel",
    )
    assert v_sp.confirmed is False
    assert v_sp.technical_concordant is True

    # 2. non_inferential state (e.g. Logan unitigs without holdout) stays non_inferential in run_query
    el_ni, _ = _make_expression_state(tmp_path / "el_ni", tmp_path / "w_ni", with_holdout=False)
    ni_meta_p = el_ni / STATE_META
    ni_meta = yaml.safe_load(ni_meta_p.read_text(encoding="utf-8"))
    ni_meta["holdout_kind"] = "non_inferential"
    write_json(ni_meta_p, ni_meta)
    r_ni = run_query(el_ni, "condition:treated:control", "human", tmp_path / "q_ni.tsv", tmp_path / "v_ni.json")
    assert r_ni["holdout_kind"] == "non_inferential"
    assert r_ni["verdict"]["holdout_kind"] == "non_inferential"
    assert r_ni["verdict"]["confirmed"] is None
    assert r_ni["verdict"]["alpha_allocated"] == 0.0
    assert r_ni["verdict"]["alpha_wealth_after"] == pytest.approx(0.05)

    # 3. Forked-bundle lineage detection: re-querying the same archive emits UserWarning, suppresses reward,
    #    sets fork_detected=True, carries remaining wealth forward, and writes 0700/0600 sidecar registry
    lin_dir = tmp_path / "lineage_reg"
    monkeypatch.setenv("FOCALOOP_LEDGER_LINEAGE_DIR", str(lin_dir))
    el_fork, fk_gids = _make_expression_state(
        tmp_path / "el_fork",
        tmp_path / "w_fork",
        with_holdout=True,
        biological_holdout=True,
        holdout_true_lfc_g0=3.0,
        holdout_reads_g0=320,
    )
    fork_arc = archive.pack_state(el_fork, tmp_path / "orig_fork.focaloop.tar.zst")
    q_f1 = run_query(
        fork_arc,
        "condition:treated:control",
        "human",
        tmp_path / "qf1.tsv",
        tmp_path / "vf1.json",
        hypothesis=fk_gids[0],
        subset="plate=p1",
        out_state_archive=tmp_path / "child1.focaloop.tar.zst",
    )
    assert q_f1["fork_detected"] is False
    assert q_f1["verdict"]["confirmed"] is True
    assert q_f1["wealth_after"] > 0.05
    reg_file = lin_dir / "ledger_lineage.json"
    assert reg_file.is_file()
    assert (lin_dir.lstat().st_mode & 0o777) == 0o700
    assert (reg_file.lstat().st_mode & 0o777) == 0o600

    with pytest.warns(UserWarning, match="already queried"):
        q_f2 = run_query(
            fork_arc,
            "condition:treated:control",
            "human",
            tmp_path / "qf2.tsv",
            tmp_path / "vf2.json",
            hypothesis=fk_gids[2],
            subset="plate=p1",
        )
    assert q_f2["fork_detected"] is True
    assert q_f2["verdict"]["fork_detected"] is True

    # Re-querying a confirmed hit on a forked archive suppresses discovery_reward
    with pytest.warns(UserWarning, match="already queried"):
        q_f3 = run_query(
            fork_arc,
            "condition:treated:control",
            "human",
            tmp_path / "qf3.tsv",
            tmp_path / "vf3.json",
            hypothesis=fk_gids[0],
            subset="plate=p1",
        )
    assert q_f3["verdict"]["fork_detected"] is True
    assert q_f3["wealth_after"] < q_f2["wealth_after"]

    # 4. Variants modality with --enable-bio-holdout on 6v6 retains 100% of samples in out_table
    mv_td = Path(__file__).resolve().parent.parent / "blueprints" / "malariavar" / "test-data"
    mv_dst = tmp_path / "mv_6v6"
    shutil.copytree(mv_td, mv_dst)
    mv_doc = yaml.safe_load((mv_dst / "spec.yml").read_text(encoding="utf-8"))
    base_samps = mv_doc["samples"]
    new_samps = []
    for arm_lbl, src_s in (("Ghana", base_samps[0]), ("Mali", base_samps[-1])):
        for idx_s in range(6):
            fq_name = f"{arm_lbl.lower()}_{idx_s}.fastq.gz"
            shutil.copyfile(mv_dst / src_s["reads"], mv_dst / fq_name)
            new_samps.append(
                {
                    "sample": f"{arm_lbl}_{idx_s}",
                    "run_id": f"run_{arm_lbl}_{idx_s}",
                    "condition": arm_lbl,
                    "site": arm_lbl,
                    "reads": fq_name,
                }
            )
    mv_doc["samples"] = new_samps
    mv_spec_p = mv_dst / "spec_6v6.yml"
    mv_spec_p.write_text(yaml.safe_dump(mv_doc), encoding="utf-8")
    mv_run = FocaloopRun(
        load_blueprint("malariavar"),
        RunSpec.load(mv_spec_p),
        tmp_path / "mv_st",
        tmp_path / "mv_calls.tsv",
        tmp_path / "mv_tel.json",
        enable_bio_holdout=True,
    )
    assert mv_run.execute() == 0
    assert mv_run.telemetry["holdout_kind"] == "biological_sample"
    assert len(mv_run.telemetry["holdout_samples"]) == 4
    mv_calls = pd.read_csv(tmp_path / "mv_calls.tsv", sep="\t")
    assert set(mv_calls["sample"].unique()) == {s["sample"] for s in new_samps}

    # 5. Blueprint focaloop_query 'fst' rule not shadowed by trailing 'always', and 3-valued missing facts
    bp_q = load_blueprint("focaloop_query")
    assert regime_settings(bp_q, {"has_allele_counts": True})["mode"] == "fst"
    assert regime_settings(bp_q, {"has_allele_counts": False})["mode"] == "contrast"
    raw_pe = yaml.safe_load((Path(__file__).resolve().parent.parent / "blueprints" / "panexpr" / "blueprint.focaloop.yml").read_text())
    raw_pe["regime_rules"] = [
        {"name": "r_not", "when": "not has_decoy", "set": {"k": 21}},
        {"name": "r_eq_false", "when": "has_decoy == false", "set": {"k": 25}},
    ]
    bp_missing = blueprint_from_dict(raw_pe)
    assert regime_settings(bp_missing, {}) == {}
    assert regime_settings(bp_missing, {"has_decoy": False}) == {"k": 25}

    # 6. Narrowed S3 allowlist + HTTP 302 redirect SSRF blocking + fastq_ftp bypass closure + multi-run malariavar
    import socket as _sock_mod

    orig_gai = _sock_mod.getaddrinfo
    monkeypatch.setattr(
        "socket.getaddrinfo",
        lambda host, *a, **kw: orig_gai(host, *a, **kw)
        if str(host) in ("127.0.0.1", "localhost", "::1")
        else [(2, 1, 6, "", ("52.216.0.1", 0))],
    )
    _check_remote_url_ssrf("https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR123456/SRR123456", disallow_loopback=True)
    for bad_aws in (
        "https://ec2-52-1-2-3.compute-1.amazonaws.com/latest/meta-data",
        "https://bucket.s3-website-us-east-1.amazonaws.com/reads.fq.gz",
        "https://sts.amazonaws.com/",
    ):
        with pytest.raises(ValueError, match="allowlist"):
            _check_remote_url_ssrf(bad_aws, disallow_loopback=True)

    class _RedirToMetadataHandler(SimpleHTTPRequestHandler):
        def log_message(self, *a) -> None:
            pass

        def do_HEAD(self) -> None:
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
            self.end_headers()

        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
            self.end_headers()

    srv_r = ThreadingHTTPServer(("127.0.0.1", 0), _RedirToMetadataHandler)
    th_r = threading.Thread(target=srv_r.serve_forever, daemon=True)
    th_r.start()
    try:
        r_url = f"http://127.0.0.1:{srv_r.server_address[1]}/public.fq.gz"
        with pytest.raises(ValueError, match="disallowed|link-local"):
            HttpRangeSource(r_url, retries=1, backoff_base=0.0)
        with pytest.raises(ValueError, match="disallowed|link-local"):
            _head_content_length(r_url, retries=1)
    finally:
        srv_r.shutdown()

    # _resolve_panexpr_manifest enforces disallow_local_manifest_paths even when fastq_ftp column is present
    mf_bypass = tmp_path / "ftp_bypass.tsv"
    mf_bypass.write_text(
        f"sample_id\tcondition\trun_or_url\tfastq_ftp\ns1\tcontrol\t/etc/passwd\thttp://127.0.0.1:9/a.fq.gz\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disallowed"):
        galaxy_runners._resolve_panexpr_manifest(mf_bypass, disallow_local_manifest_paths=True)

    # _resolve_multi_ena_or_odp_for_malariavar queries EVERY accession in a multi-run isolate
    seen_mv_accs: list[str] = []

    def _fake_single_mv(acc: str):
        seen_mv_accs.append(acc)
        return {
            "ena_runs": [acc],
            "all_odp": True,
            "odp_bytes": 1000.0,
            "all_paired_fastq": True,
            "fastq_urls": [f"ftp.sra.ebi.ac.uk/{acc}_1.fastq.gz;ftp.sra.ebi.ac.uk/{acc}_2.fastq.gz"],
            "fastq_bytes": 800.0,
            "order_hint": "flowcell",
        }

    monkeypatch.setattr(galaxy_runners, "_resolve_ena_or_odp_for_malariavar", _fake_single_mv)
    multi_info = galaxy_runners._resolve_multi_ena_or_odp_for_malariavar(["ERR100001", "ERR100002", "ERR100003"])
    assert seen_mv_accs == ["ERR100001", "ERR100002", "ERR100003"]
    assert len(multi_info["fastq_urls"]) == 3
    assert multi_info["odp_bytes"] == pytest.approx(3000.0)
    assert multi_info["fastq_bytes"] == pytest.approx(2400.0)


def test_r3_ledger_canonical_specs_budget_scaling_durable_fork_and_batch_stratified_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Round-3 ledger canonicalization, reward scaling, durable per-job-TMPDIR fork chain, batch-stratified holdout, and non-inferential guards."""
    import concurrent.futures
    import os
    import pandas as pd
    import pyarrow as pa
    from focaloop import galaxy_runners
    from focaloop.archive import pack_state, unpack_state
    from focaloop.hooks import (
        HypothesisLedger,
        _lineage_registry_path,
        _locked_lineage_registry,
        _read_lineage_registry,
        _write_lineage_registry,
        canonicalize_hypothesis_spec,
        partition_biological_holdout,
    )
    from focaloop.ops import run_query
    from focaloop.panexpr.state import TARGET_COUNTS_SCHEMA
    from focaloop.state import FocaloopStateStore, HYPOTHESIS_LEDGER_SCHEMA
    from focaloop.stats import holdout_target_test_detailed, min_attainable_fst_perm_p

    # 1. Canonical hypothesis spec normalizes contrast reversal, subset permutation, and additive design order
    s_fwd = canonicalize_hypothesis_spec("condition=treated:control:group=g2:subset=plate=P1&batch=b2,b1:design=~condition+batch:log2fc!=0")
    s_rev = canonicalize_hypothesis_spec("condition=control:treated:group=g2:subset=batch=b1,b2&plate=P1:design=~batch+condition:log2fc!=0")
    assert s_fwd == s_rev

    store_c = FocaloopStateStore(tmp_path / "canon_ledger")
    led_c = HypothesisLedger(alpha_budget=0.05)
    v_fwd = led_c.evaluate_query(
        "q0001",
        "human",
        "condition=treated:control:group=g2:log2fc!=0",
        2.5,
        1e-6,
        2.3,
        1e-5,
        store=store_c,
        holdout_kind="biological_sample",
    )
    assert v_fwd.confirmed is True and v_fwd.alpha_wealth_after > 0.05
    w_after_1 = v_fwd.alpha_wealth_after
    v_rev = led_c.evaluate_query(
        "q0002",
        "human",
        "condition=control:treated:group=g2:log2fc!=0",
        -2.5,
        1e-6,
        -2.3,
        1e-5,
        store=store_c,
        holdout_kind="biological_sample",
    )
    assert v_rev.confirmed is True
    # Reversed contrast must NOT earn a second discovery reward: wealth strictly decreases by alpha_allocated
    assert v_rev.alpha_wealth_after < w_after_1

    # 2. Small alpha_budget scales and caps discovery_reward (never inflating wealth 8.9x)
    store_sm = FocaloopStateStore(tmp_path / "small_budget")
    led_sm = HypothesisLedger(alpha_budget=0.005)
    assert led_sm.discovery_reward == pytest.approx(0.004)
    v_sm = led_sm.evaluate_query(
        "q0001",
        "human",
        "condition=A:B:group=g1:log2fc!=0",
        2.0,
        1e-6,
        2.1,
        1e-6,
        store=store_sm,
        holdout_kind="biological_sample",
    )
    assert v_sm.confirmed is True
    assert v_sm.alpha_wealth_after <= 0.005 * 1.85

    led_cap = HypothesisLedger(alpha_budget=0.005, discovery_reward=0.04)
    assert led_cap.discovery_reward == pytest.approx(0.005)

    # 3. Durable lineage registry across distinct per-job TMPDIRs + multi-hop ancestor chain spend inheritance
    monkeypatch.delenv("FOCALOOP_LEDGER_LINEAGE_DIR", raising=False)
    durable_xdg = tmp_path / "durable_xdg_cache"
    durable_xdg.mkdir()
    monkeypatch.setenv("XDG_CACHE_HOME", str(durable_xdg))

    # Build a synthetic core state bundle arc0
    st0 = tmp_path / "st0"
    fstore0 = FocaloopStateStore(st0)
    samples_bio = []
    rows_ta = []
    for cond_i, (cond_nm, mult) in enumerate((("control", 1.0), ("treated", 4.0))):
        for idx_s in range(1, 7):
            sid = f"{cond_nm[:1]}{idx_s}"
            part = "holdout" if idx_s >= 5 else "discovery"
            samples_bio.append({"sample": sid, "condition": cond_nm, "batch": "b1" if idx_s % 2 else "b2"})
            for gi in range(1, 6):
                val = (100.0 * mult if gi == 1 else 100.0) + idx_s * 3.0 + cond_i
                rows_ta.append({
                    "run_id": sid, "sample": sid, "condition": cond_nm, "partition": part,
                    "target_id": f"g{gi}", "assembly_id": "A", "group_id": f"g{gi}", "length_bp": 500,
                    "unique_primary": val, "unique_alt_or_antisense": 0.0,
                    "effective_count": val, "assignment_variance": 0.5,
                })
    fstore0.write("target_accumulators", pa.Table.from_pylist(rows_ta))
    (st0 / "focaloop_state.json").write_text(
        json.dumps({
            "blueprint_id": "panexpr",
            "primary_contrast": ["treated", "control"],
            "holdout_kind": "biological_sample",
            "samples": samples_bio,
        }),
        encoding="utf-8",
    )
    arc0 = pack_state(st0, tmp_path / "arc0.tar.zst")

    cur_arc = arc0
    wealth_chain: list[float] = []
    for step_k, g_null in enumerate(("g2", "g3", "g4"), 1):
        job_tmp = tmp_path / f"galaxy_job_tmp_{step_k}"
        job_tmp.mkdir()
        monkeypatch.setenv("TMPDIR", str(job_tmp))
        nxt_arc = tmp_path / f"arc{step_k}.tar.zst"
        res_k = run_query(
            cur_arc, "condition=treated:control", "human",
            tmp_path / f"qk_{step_k}.tsv", tmp_path / f"vk_{step_k}.json",
            hypothesis=f"group={g_null}", out_state_archive=nxt_arc,
        )
        wealth_chain.append(float(res_k["verdict"]["alpha_wealth_after"]))
        cur_arc = nxt_arc

    assert wealth_chain[2] < wealth_chain[1] < wealth_chain[0] < 0.05

    # Fork back to root ancestor arc0 in a brand-new Galaxy job TMPDIR: must inherit wealth_chain[-1] and persist fork_detected=True!
    fork_tmp = tmp_path / "galaxy_job_tmp_fork"
    fork_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(fork_tmp))
    fork_arc = tmp_path / "arc_fork.tar.zst"
    with pytest.warns(UserWarning, match="forks the alpha-wealth lineage"):
        res_fork = run_query(
            arc0, "condition=treated:control", "human",
            tmp_path / "q_fork.tsv", tmp_path / "v_fork.json",
            hypothesis="group=g1", out_state_archive=fork_arc,
        )
    assert res_fork["verdict"]["fork_detected"] is True
    assert res_fork["verdict"]["alpha_wealth_after"] < wealth_chain[-1]

    un_fork = unpack_state(fork_arc, tmp_path / "un_fork")
    led_tbl = FocaloopStateStore(un_fork).read("hypothesis_ledger")
    assert "fork_detected" in HYPOTHESIS_LEDGER_SCHEMA.names
    assert led_tbl.column("fork_detected").to_pylist() == [True]

    # Concurrent flock registration loses zero entries
    reg_p = _lineage_registry_path()
    assert reg_p is not None

    def _conc_write(k: int) -> None:
        assert reg_p is not None
        with _locked_lineage_registry(reg_p):
            d = _read_lineage_registry(reg_p)
            d[f"sha_conc_{k}"] = {"min_wealth_after": 0.05 - 0.001 * k, "seen_specs": [f"sp_{k}"]}
            _write_lineage_registry(reg_p, d)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_conc_write, range(12)))
    d_final = _read_lineage_registry(reg_p)
    assert all(f"sha_conc_{k}" in d_final for k in range(12))

    # Restore isolated lineage dir for remainder of test
    monkeypatch.setenv("FOCALOOP_LEDGER_LINEAGE_DIR", str(tmp_path / "restored_lineage"))

    # 4. Batch-stratified partition_biological_holdout produces 0% batch-confounded holdouts across 200 namings
    rng = np.random.default_rng(20261201)
    for trial in range(200):
        ids_pool = [f"smp_{trial}_{x:03d}" for x in rng.permutation(12)]
        c_ids = ids_pool[:6]
        t_ids = ids_pool[6:]
        s_strata = {}
        for j, sid in enumerate(c_ids):
            s_strata[sid] = "B1" if j < 3 else "B2"
        for j, sid in enumerate(t_ids):
            s_strata[sid] = "B1" if j < 3 else "B2"
        _, hold_map, h_kind = partition_biological_holdout(
            {"control": c_ids, "treated": t_ids},
            min_per_arm=6,
            holdout_fraction=0.34,
            sample_strata=s_strata,
        )
        assert h_kind == "biological_sample"
        c_batches = {s_strata[s] for s in hold_map["control"]}
        t_batches = {s_strata[s] for s in hold_map["treated"]}
        assert c_batches == {"B1", "B2"} and t_batches == {"B1", "B2"}

    # 5. Batch-confounded holdout is marked non_inferential (NEVER refitted without batch!) on both core and Galaxy paths
    conf_meta = [
        {"sample": "h1", "condition": "control", "batch": "B1"},
        {"sample": "h2", "condition": "control", "batch": "B1"},
        {"sample": "h3", "condition": "treated", "batch": "B2"},
        {"sample": "h4", "condition": "treated", "batch": "B2"},
    ]
    conf_acc_rows = []
    for s_row in conf_meta:
        sid = s_row["sample"]
        cnt_v = 40.0 if s_row["batch"] == "B1" else 400.0
        for g_k in ("g_batch_artifact", "g_bg1", "g_bg2", "g_bg3"):
            v_use = cnt_v if g_k == "g_batch_artifact" else 100.0
            conf_acc_rows.append({
                "sample": sid, "partition": "holdout", "group_id": g_k,
                "effective_count": v_use, "assignment_variance": 0.0,
            })
    conf_acc_df = pd.DataFrame(conf_acc_rows)
    with pytest.warns(UserWarning, match="confounded"):
        _est, p_conf, h_ok_conf, reason_conf = holdout_target_test_detailed(
            conf_acc_df,
            {r["sample"]: r["condition"] for r in conf_meta},
            ("treated", "control"),
            "g_batch_artifact",
            sample_batch={r["sample"]: r["batch"] for r in conf_meta},
        )
    assert p_conf is None and h_ok_conf is False and reason_conf == "confounded_batch"

    # Galaxy _evaluate_expression_holdout: confounded batch -> non_inferential, and 200-gene null calibration <= 9% FPR
    disc_meta_dummy = pd.DataFrame(
        [
            {"sample": "dc1", "condition": "control", "batch": "B1"},
            {"sample": "dc2", "condition": "control", "batch": "B2"},
            {"sample": "dt1", "condition": "treated", "batch": "B1"},
            {"sample": "dt2", "condition": "treated", "batch": "B2"},
        ]
    ).set_index("sample")
    full_conf_meta = pd.concat([disc_meta_dummy, pd.DataFrame(conf_meta).set_index("sample")])
    conf_rows_tc = []
    for s_row in conf_meta:
        sid = s_row["sample"]
        cnt_v = 40.0 if s_row["batch"] == "B1" else 400.0
        for g_k in ("GN_0", "GN_BG1", "GN_BG2", "GN_BG3"):
            v_use = cnt_v if g_k == "GN_0" else 100.0
            conf_rows_tc.append({
                "run_id": sid, "sample": sid, "condition": s_row["condition"],
                "target_id": f"A|{g_k}", "assembly_id": "A", "gene_id": g_k, "group_id": g_k,
                "symbol": g_k, "biotype": "protein_coding", "length_bp": 600,
                "unique_sense": v_use, "unique_antisense": 0.0, "effective_count": v_use,
                "assignment_variance": 0.0, "group_assignment_variance": 0.0,
                "wgs_dna_reads": 0.0, "dna_present_prob": 1.0,
            })
    tc_conf_tbl = pa.Table.from_pylist(conf_rows_tc, schema=TARGET_COUNTS_SCHEMA)
    with pytest.warns(UserWarning, match="confounded"):
        _, hp_conf, _, hkind_conf = galaxy_runners._evaluate_expression_holdout(
            tc_h_tbl=tc_conf_tbl,
            full_meta_df=full_conf_meta,
            disc_meta_df=disc_meta_dummy,
            disc_counts=pd.DataFrame({"GN_0": [100.0] * 4}, index=disc_meta_dummy.index),
            fac="condition",
            lvl_a="treated",
            lvl_b="control",
            target_gene="GN_0",
            target_group_id="GN_0",
            f_disp=pd.Series({"GN_0": 0.05}),
            meta_holdout_kind="biological_sample",
            design="~ batch + condition",
        )
    assert hkind_conf == "non_inferential" and hp_conf is None

    # Balanced 4v4 holdout (2 B1 + 2 B2 per arm) with strong 6x batch effect and TRUE NULL condition effect (0 LFC):
    n_null = 200
    bal_meta = [
        {"sample": f"hc_{j}", "condition": "control", "batch": "B1" if j < 2 else "B2"} for j in range(4)
    ] + [
        {"sample": f"ht_{j}", "condition": "treated", "batch": "B1" if j < 2 else "B2"} for j in range(4)
    ]
    full_bal_meta = pd.concat([disc_meta_dummy, pd.DataFrame(bal_meta).set_index("sample")])
    bal_rows_tc = []
    for s_row in bal_meta:
        sid = s_row["sample"]
        b_mult = 6.0 if s_row["batch"] == "B2" else 1.0
        for gi in range(n_null):
            lam = 90.0 * b_mult
            c_draw = float(rng.poisson(lam * float(rng.gamma(25.0, 1.0 / 25.0))))
            bal_rows_tc.append({
                "run_id": sid, "sample": sid, "condition": s_row["condition"],
                "target_id": f"A|GN_{gi}", "assembly_id": "A", "gene_id": f"GN_{gi}", "group_id": f"GN_{gi}",
                "symbol": f"GN_{gi}", "biotype": "protein_coding", "length_bp": 600,
                "unique_sense": c_draw, "unique_antisense": 0.0, "effective_count": c_draw,
                "assignment_variance": 0.0, "group_assignment_variance": 0.0,
                "wgs_dna_reads": 0.0, "dna_present_prob": 1.0,
            })
    tc_bal_tbl = pa.Table.from_pylist(bal_rows_tc, schema=TARGET_COUNTS_SCHEMA)
    disc_counts_bal = pd.DataFrame(
        {f"GN_{gi}": [90.0] * 4 for gi in range(n_null)}, index=disc_meta_dummy.index
    )
    disp_bal = pd.Series({f"GN_{gi}": 0.04 for gi in range(n_null)})
    false_pos = 0
    for gi in range(n_null):
        gid_n = f"GN_{gi}"
        _, hp_n, hok_n, hkind_n = galaxy_runners._evaluate_expression_holdout(
            tc_h_tbl=tc_bal_tbl,
            full_meta_df=full_bal_meta,
            disc_meta_df=disc_meta_dummy,
            disc_counts=disc_counts_bal,
            fac="condition",
            lvl_a="treated",
            lvl_b="control",
            target_gene=gid_n,
            target_group_id=gid_n,
            f_disp=disp_bal,
            meta_holdout_kind="biological_sample",
            design="~ batch + condition",
        )
        assert hkind_n == "biological_sample" and hok_n is True
        if hp_n is not None and hp_n <= 0.05:
            false_pos += 1
    assert false_pos / float(n_null) <= 0.09, f"Inflated null FPR {false_pos}/{n_null} under batch shift"

    # 6. Minimum attainable permutation p-value guard in fst mode
    assert min_attainable_fst_perm_p(2, 2) == pytest.approx(1.0 / 3.0)
    assert min_attainable_fst_perm_p(4, 4) == pytest.approx(2.0 / 70.0)

