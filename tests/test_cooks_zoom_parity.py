"""Regression tests for Cook's count-assay parity across global DE and Stage-5 post-zoom refits."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pydeseq2")

from focaloop.panexpr.solver import (
    _cooks_sanitize_zoom_gene,
    de_with_uncertainty,
    refit_genes_with_depth_offsets,
)
from focaloop.panexpr.zoom import select_zoom_targets


def _make_background_cohort(
    samples: list[str],
    n_bg: int = 160,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.negative_binomial(n=25, p=25 / (25 + 120), size=(len(samples), n_bg)),
        index=samples,
        columns=[f"BG_{j}" for j in range(n_bg)],
    )


def test_n8_single_sample_spike_does_not_flip_sign_after_zoom() -> None:
    """In an 8v8 cohort, a single-sample 50,000-read spike in A0 must not flip a down-regulated gene up."""
    samples = [f"A{i}" for i in range(8)] + [f"B{i}" for i in range(8)]
    meta = pd.DataFrame({"condition": ["A"] * 8 + ["B"] * 8}, index=samples)
    counts = _make_background_cohort(samples, seed=42)
    g_spike = np.array([40, 38, 42, 39, 41, 37, 43, 40, 95, 102, 98, 105, 92, 101, 99, 104], dtype=int)
    g_spike[0] = 50000
    counts["G_SPIKE"] = g_spike

    avar = pd.DataFrame(0.0, index=samples, columns=counts.columns)
    de_glob, disp, sf = de_with_uncertainty(
        counts.astype(float), avar, meta, ["condition", "A", "B"], design="~condition", return_fit=True
    )
    row_g = de_glob.set_index("group_id").loc["G_SPIKE"]
    assert row_g["log2fc"] < -0.9
    assert row_g["padj"] < 1e-4

    zoomed_counts = counts.astype(float) * 2.0
    depth_scale = pd.Series(0.5, index=samples)
    de_post = refit_genes_with_depth_offsets(
        de_glob,
        counts.astype(float),
        meta,
        ["condition", "A", "B"],
        genes=["G_SPIKE"],
        zoomed_counts=zoomed_counts,
        depth_scale=depth_scale,
        avar_zoomed=avar,
        design="~condition",
        disp=disp,
        sf=sf,
    )
    row_p = de_post.set_index("group_id").loc["G_SPIKE"]
    assert row_p["log2fc"] < -0.9, f"Sign-flip regression: post-zoom log2fc={row_p['log2fc']}"
    assert abs(float(row_p["log2fc"]) - float(row_g["log2fc"])) < 0.25
    assert row_p["status"] == "DE_after_zoom"


def test_n8_borderline_zoom_target_with_spike_preserves_negative_direction() -> None:
    """Borderline 8v8 candidate selected by Stage-5 zoom must not explode into a false +LFC hit."""
    samples = [f"A{i}" for i in range(8)] + [f"B{i}" for i in range(8)]
    meta = pd.DataFrame({"condition": ["A"] * 8 + ["B"] * 8}, index=samples)
    counts = _make_background_cohort(samples, seed=7)
    g_border = np.array([18, 17, 20, 19, 18, 16, 21, 18, 28, 30, 27, 29, 26, 31, 28, 29], dtype=int)
    g_border[0] = 8000
    counts["G_BORDER"] = g_border

    avar = pd.DataFrame(0.0, index=samples, columns=counts.columns)
    de_glob, disp, sf = de_with_uncertainty(
        counts.astype(float), avar, meta, ["condition", "A", "B"], design="~condition", return_fit=True
    )
    row_g = de_glob.set_index("group_id").loc["G_BORDER"]
    assert row_g["log2fc"] < -0.3

    targets, _abundant = select_zoom_targets(de_glob, padj_lo=0.0001, padj_hi=0.50)
    assert "G_BORDER" in targets

    zoomed_counts = counts.astype(float) * 2.0
    depth_scale = pd.Series(0.5, index=samples)
    de_post = refit_genes_with_depth_offsets(
        de_glob,
        counts.astype(float),
        meta,
        ["condition", "A", "B"],
        genes=["G_BORDER"],
        zoomed_counts=zoomed_counts,
        depth_scale=depth_scale,
        avar_zoomed=avar,
        design="~condition",
        disp=disp,
        sf=sf,
    )
    row_p = de_post.set_index("group_id").loc["G_BORDER"]
    assert row_p["log2fc"] < -0.3, f"Borderline zoom sign-flipped: {row_p['log2fc']}"


def test_n4_zoom_induced_spike_masks_gene_as_cooks_outlier() -> None:
    """In a 4v4 cohort (3 <= n < 7), a single-sample spike introduced in zoom is masked as cooks_outlier."""
    samples = [f"A{i}" for i in range(4)] + [f"B{i}" for i in range(4)]
    meta = pd.DataFrame({"condition": ["A"] * 4 + ["B"] * 4}, index=samples)
    counts = _make_background_cohort(samples, seed=11)
    counts["G_ZSPIKE"] = [10, 11, 9, 10, 14, 15, 13, 14]

    avar = pd.DataFrame(0.0, index=samples, columns=counts.columns)
    de_glob, disp, sf = de_with_uncertainty(
        counts.astype(float), avar, meta, ["condition", "A", "B"], design="~condition", return_fit=True
    )
    zoomed_counts = counts.astype(float) * 2.0
    zoomed_counts.loc["A0", "G_ZSPIKE"] = 12000.0
    depth_scale = pd.Series(0.5, index=samples)

    de_post = refit_genes_with_depth_offsets(
        de_glob,
        counts.astype(float),
        meta,
        ["condition", "A", "B"],
        genes=["G_ZSPIKE"],
        zoomed_counts=zoomed_counts,
        depth_scale=depth_scale,
        avar_zoomed=avar,
        design="~condition",
        disp=disp,
        sf=sf,
    )
    row_p = de_post.set_index("group_id").loc["G_ZSPIKE"]
    assert row_p["status"] == "cooks_outlier"
    assert np.isnan(row_p["pvalue"])
    assert np.isnan(row_p["padj"])


def test_n8_all_zero_after_spike_replacement_is_never_false_positive() -> None:
    """15/16 zeros + 1 spike is masked in global pass (cooks_outlier) and becomes low_depth if zoom-only."""
    samples = [f"A{i}" for i in range(8)] + [f"B{i}" for i in range(8)]
    meta = pd.DataFrame({"condition": ["A"] * 8 + ["B"] * 8}, index=samples)
    counts = _make_background_cohort(samples, seed=19)
    counts["G_GLOB_LONE_SPIKE"] = [4000] + [0] * 15
    counts["G_ZOOM_LONE_SPIKE"] = [0] * 16

    avar = pd.DataFrame(0.0, index=samples, columns=counts.columns)
    de_glob, disp, sf = de_with_uncertainty(
        counts.astype(float), avar, meta, ["condition", "A", "B"], design="~condition", return_fit=True
    )
    zoomed_counts = counts.astype(float) * 2.0
    zoomed_counts.loc["A0", "G_ZOOM_LONE_SPIKE"] = 4000.0
    depth_scale = pd.Series(0.5, index=samples)
    de_post = refit_genes_with_depth_offsets(
        de_glob,
        counts.astype(float),
        meta,
        ["condition", "A", "B"],
        genes=["G_GLOB_LONE_SPIKE", "G_ZOOM_LONE_SPIKE"],
        zoomed_counts=zoomed_counts,
        depth_scale=depth_scale,
        avar_zoomed=avar,
        design="~condition",
        disp=disp,
        sf=sf,
    )
    by_id = de_post.set_index("group_id")
    assert by_id.loc["G_GLOB_LONE_SPIKE", "status"] == "cooks_outlier"
    assert np.isnan(by_id.loc["G_GLOB_LONE_SPIKE", "padj"])
    assert by_id.loc["G_ZOOM_LONE_SPIKE", "status"] == "low_depth"
    assert by_id.loc["G_ZOOM_LONE_SPIKE", "log2fc"] == 0.0
    assert np.isnan(by_id.loc["G_ZOOM_LONE_SPIKE", "padj"])


def test_n8_genuine_multisample_responder_subgroup_is_preserved() -> None:
    """Genuine biological induction across 4/8 samples in group A must not be erased as a Cook's spike."""
    X8 = np.column_stack([np.ones(16), np.array([1.0] * 8 + [0.0] * 8)])
    y_resp = np.array([3200, 3500, 2900, 3100, 400, 420, 380, 410, 50, 48, 55, 52, 49, 53, 51, 47], dtype=float)
    y_clean, masked, any_rep = _cooks_sanitize_zoom_gene(y_resp, X8, np.zeros(16))
    assert not any_rep
    assert not masked
    np.testing.assert_allclose(y_clean, y_resp)


def test_multifactor_batch_plus_condition_n7_per_cell_replaces_spike() -> None:
    """Additive ~batch + condition design with 7 replicates per (batch, condition) cell replaces single spike."""
    samples: list[str] = []
    batches: list[str] = []
    conds: list[str] = []
    for b in ("B1", "B2"):
        for c in ("treated", "ctrl"):
            for i in range(7):
                samples.append(f"{b}_{c}_{i}")
                batches.append(b)
                conds.append(c)
    meta = pd.DataFrame({"batch": batches, "condition": conds}, index=samples)
    counts = _make_background_cohort(samples, seed=31)
    base_vec = np.array([45 if c == "treated" else 110 for c in conds], dtype=int)
    base_vec[0] = 40000  # Single spike in B1_treated_0 -> naive LFC would flip positive!
    counts["G_BATCH_SPIKE"] = base_vec

    avar = pd.DataFrame(0.0, index=samples, columns=counts.columns)
    de_glob, disp, sf = de_with_uncertainty(
        counts.astype(float),
        avar,
        meta,
        ["condition", "treated", "ctrl"],
        design="~batch + condition",
        return_fit=True,
    )
    zoomed_counts = counts.astype(float) * 2.0
    depth_scale = pd.Series(0.5, index=samples)
    de_post = refit_genes_with_depth_offsets(
        de_glob,
        counts.astype(float),
        meta,
        ["condition", "treated", "ctrl"],
        genes=["G_BATCH_SPIKE"],
        zoomed_counts=zoomed_counts,
        depth_scale=depth_scale,
        avar_zoomed=avar,
        design="~batch + condition",
        disp=disp,
        sf=sf,
    )
    row_p = de_post.set_index("group_id").loc["G_BATCH_SPIKE"]
    assert row_p["log2fc"] < -0.9, f"Multifactor post-zoom sign-flipped: {row_p['log2fc']}"


def test_global_pass_placement_ambiguity_not_deflated_by_cooks_spike() -> None:
    """Global-pass var_placement_ambiguity uses outlier-replaced group means rather than spiked raw means."""
    samples = [f"A{i}" for i in range(8)] + [f"B{i}" for i in range(8)]
    meta = pd.DataFrame({"condition": ["A"] * 8 + ["B"] * 8}, index=samples)
    counts_clean = _make_background_cohort(samples, seed=55)
    counts_clean["G_AMB"] = [40, 38, 42, 39, 41, 37, 43, 40, 95, 102, 98, 105, 92, 101, 99, 104]
    counts_spiked = counts_clean.copy()
    counts_spiked.loc["A0", "G_AMB"] = 100000

    avar = pd.DataFrame(0.0, index=samples, columns=counts_clean.columns)
    avar["G_AMB"] = 64.0  # Non-trivial EM placement variance across all samples

    de_clean = de_with_uncertainty(counts_clean.astype(float), avar, meta, ["condition", "A", "B"])
    de_spiked = de_with_uncertainty(counts_spiked.astype(float), avar, meta, ["condition", "A", "B"])
    pv_clean = float(de_clean.set_index("group_id").loc["G_AMB", "var_placement_ambiguity"])
    pv_spiked = float(de_spiked.set_index("group_id").loc["G_AMB", "var_placement_ambiguity"])
    # Without replaced_counts propagation, A0=100,000 inflated mean_a ~300x and collapsed A's ambiguity term ~90,000x
    assert pv_spiked > 0.5 * pv_clean
