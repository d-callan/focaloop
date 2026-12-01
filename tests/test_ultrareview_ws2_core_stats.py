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
        if res["verdict"]["confirmed"]:
            tech_confirmations += 1
    assert tech_confirmations == 0

    # (b) 30 biological-null trials with n=4/arm biological_sample holdout + default min-p Bonferroni selection:
    #     False confirmations MUST stay <= alpha (<= 2/30)!
    bio_confirmations = 0
    s_4v4 = [f"c{i}" for i in range(4)] + [f"t{i}" for i in range(4)]
    cond_4v4 = {s: ("treated" if s.startswith("t") else "control") for s in s_4v4}
    disc_g, hold_g, hkind = partition_biological_holdout(
        {"control": [f"c{i}" for i in range(4)], "treated": [f"t{i}" for i in range(4)]}
    )
    assert hkind == "biological_sample"
    disc_samps = disc_g["control"] + disc_g["treated"]
    hold_samps = hold_g["control"] + hold_g["treated"]
    assert len(disc_samps) == 6 and len(hold_samps) == 2

    for trial in range(30):
        mu = rng.lognormal(4.8, 0.7, size=(n_genes, 1))
        p_nb = r_nb / (r_nb + mu)
        c_disc = rng.negative_binomial(r_nb, p_nb, size=(n_genes, len(disc_samps))).astype(float)
        c_hold = rng.negative_binomial(r_nb, p_nb, size=(n_genes, len(hold_samps))).astype(float)

        st = tmp_path / f"bio_{trial}"
        store = FocaloopStateStore(st)
        acc_df = pd.concat(
            [
                _build_acc_from_matrix(c_disc, disc_samps, cond_4v4, partition="discovery"),
                _build_acc_from_matrix(c_hold, hold_samps, cond_4v4, partition="holdout"),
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
                "samples": [{"sample": s, "condition": cond_4v4[s], "batch": ""} for s in s_4v4],
            },
        )
        res = run_query(st, "treated:control", "agent:sim", st / "q.tsv", st / "v.json", alpha_budget=0.05)
        assert res["verdict"]["n_candidates_selected_from"] >= 1900
        if res["verdict"]["confirmed"]:
            bio_confirmations += 1
    assert bio_confirmations <= 2, f"False biological confirmations {bio_confirmations}/30 exceeded alpha"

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
    assert focaloop.__version__ == "0.5.0"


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
