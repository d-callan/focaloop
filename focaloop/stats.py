"""Contrast statistics over saved target accumulators (group level) and Hudson F_ST."""

from __future__ import annotations

from itertools import combinations
import math
import random
from typing import Any, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import digamma, polygamma
from scipy.stats import f as f_dist, t as student_t


def bh_adjust(p: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment over finite non-NaN p-values.

    Returns ``NaN`` strictly at positions where input ``p`` was ``NaN``.
    """
    p_arr = np.asarray(p, dtype=float)
    n = p_arr.size
    if n == 0:
        return p_arr.copy()
    out = np.empty(n, dtype=float)
    is_nan = np.isnan(p_arr)
    out[is_nan] = np.nan
    ok = np.isfinite(p_arr)
    if (~ok & ~is_nan).any():
        out[~ok & ~is_nan] = np.where(p_arr[~ok & ~is_nan] < 0.0, 0.0, 1.0)
    if not ok.any():
        return out
    pv = np.clip(p_arr[ok], 0.0, 1.0)
    m = pv.size
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order] * m / np.arange(1, m + 1, dtype=float)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.clip(ranked, 0.0, 1.0)
    inv = np.empty_like(order)
    inv[order] = np.arange(m)
    out[ok] = adj[inv]
    return out


def size_factors(counts: pd.DataFrame) -> pd.Series:
    """DESeq-style median-of-ratios size factors (columns = samples) with library-size fallback."""
    if counts.empty:
        return pd.Series(dtype=float)
    pos = counts[(counts > 0).all(axis=1)]
    if len(pos) >= 3:
        logs = np.log(pos)
        geo = logs.mean(axis=1)
        sf = np.exp(logs.sub(geo, axis=0).median(axis=0))
    else:
        lib = counts.sum(axis=0).replace(0, 1.0)
        sf = lib / max(float(lib.mean()), 1e-12)
    return sf.replace(0, 1.0)


def group_matrix(acc: pd.DataFrame, partition: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(effective counts, assignment variance) as group x sample matrices."""
    df = acc if partition is None else acc[acc["partition"] == partition]
    eff = df.pivot_table(index="group_id", columns="sample", values="effective_count", aggfunc="sum").fillna(0.0)
    var = (
        df.pivot_table(index="group_id", columns="sample", values="assignment_variance", aggfunc="sum")
        .reindex_like(eff)
        .fillna(0.0)
    )
    return eff, var


def _trigamma_inverse(x: float) -> float:
    """Solve ``polygamma(1, y) == x`` for ``y > 0`` (Smyth 2004)."""
    if not math.isfinite(x) or x <= 1e-7:
        return 1e7
    if x >= 1e6:
        return 1e-6
    return float(brentq(lambda y: float(polygamma(1, y)) - x, 1e-6, 1e7))


def fit_f_dist_trend(
    s2: np.ndarray,
    mean_log2: np.ndarray,
    df_resid: float,
    fallback_var: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Empirical-Bayes scaled F-distribution fit with optional inverse-abundance trend (Smyth 2004, Law et al. 2014).

    Returns ``(d0, s02_vec)`` where ``d0`` is the prior degrees of freedom and ``s02_vec`` is the per-feature
    prior variance on the ``log2`` scale.
    """
    s2_arr = np.asarray(s2, dtype=float)
    n_feat = len(s2_arr)
    if n_feat == 0 or df_resid <= 0:
        return 0.0, np.ones(n_feat, dtype=float)

    ok = np.isfinite(s2_arr) & (s2_arr > 1e-12)
    n_ok = int(ok.sum())
    if n_ok < 2:
        if fallback_var is not None and len(fallback_var) == n_feat:
            fb = np.where(np.isfinite(fallback_var) & (fallback_var > 1e-12), fallback_var, 1e-3)
            return 0.0, fb.astype(float)
        base = float(np.nanmedian(s2_arr[ok])) if n_ok == 1 else 1e-2
        return 0.0, np.full(n_feat, max(base, 1e-8), dtype=float)

    z = np.log(s2_arr[ok])
    psi_df = float(digamma(df_resid / 2.0)) - math.log(df_resid / 2.0)
    e = z - psi_df

    ml_arr = np.asarray(mean_log2, dtype=float)
    ml_ok = ml_arr[ok]
    if n_ok >= 8 and float(np.std(ml_ok)) > 1e-6:
        inv_mu_ok = np.power(2.0, -np.clip(ml_ok, -10.0, 30.0))
        Z_tr = np.column_stack([np.ones(n_ok, dtype=float), inv_mu_ok])
        coef, _, rank_tr, _ = np.linalg.lstsq(Z_tr, e, rcond=None)
        if rank_tr >= 2 and coef[1] >= 0.0:
            e_hat_ok = Z_tr @ coef
            inv_mu_all = np.power(2.0, -np.clip(ml_arr, -10.0, 30.0))
            e_hat_all = coef[0] + coef[1] * inv_mu_all
            df_tr = max(1, n_ok - int(rank_tr))
            evar = float(np.sum((e - e_hat_ok) ** 2) / df_tr)
        else:
            emean = float(np.mean(e))
            e_hat_all = np.full(n_feat, emean, dtype=float)
            evar = float(np.var(e, ddof=1))
    else:
        emean = float(np.mean(e))
        e_hat_all = np.full(n_feat, emean, dtype=float)
        evar = float(np.var(e, ddof=1))

    excess = evar - float(polygamma(1, df_resid / 2.0))
    if excess <= 1e-7:
        d0 = 1e6
    else:
        d0 = 2.0 * _trigamma_inverse(excess)
    psi_d0 = float(digamma(d0 / 2.0)) - math.log(d0 / 2.0)
    s02 = np.exp(np.clip(e_hat_all + psi_d0, -30.0, 30.0))
    return float(d0), s02


def _build_contrast_design(
    samples_ab: list[str],
    n_a: int,
    sample_batch: Mapping[str, str] | None,
    covariates: pd.DataFrame | Mapping[str, Mapping[str, Any]] | None,
) -> tuple[np.ndarray, bool]:
    """Construct OLS design matrix ``X`` whose column 0 is intercept and column 1 is ``1[group == A]``.

    Appends all linearly independent batch and extra covariate columns and detects whether ``x_cond``
    is collinear with batch/covariates (``batch_confounded=True``). Never silently drops a batch or
    covariate column to hide rank deficiency or zero residual degrees of freedom.
    """
    n_tot = len(samples_ab)
    ones = np.ones(n_tot, dtype=float)
    x_cond = np.array([1.0 if i < n_a else 0.0 for i in range(n_tot)], dtype=float)
    X = np.column_stack([ones, x_cond])
    cur_rank = int(np.linalg.matrix_rank(X))
    batch_confounded = False

    cand_cols: list[np.ndarray] = []
    if sample_batch:
        bvals = [str(sample_batch.get(s, "") or "").strip() for s in samples_ab]
        non_empty = [b for b in bvals if b]
        if len(set(non_empty)) >= 2:
            norm_b = [b if b else "_unassigned" for b in bvals]
            lvls = sorted(set(norm_b))
            for lvl in lvls[1:]:
                cand_cols.append(np.array([1.0 if b == lvl else 0.0 for b in norm_b], dtype=float))

    if covariates is not None:
        cov_df = covariates if isinstance(covariates, pd.DataFrame) else pd.DataFrame.from_dict(covariates, orient="index")
        if not cov_df.empty:
            cov_sub = cov_df.reindex(samples_ab)
            for col_name in cov_sub.columns:
                ser = cov_sub[col_name]
                num = pd.to_numeric(ser, errors="coerce")
                if num.notna().all() and float(num.std(ddof=0)) > 1e-9:
                    cand_cols.append(num.to_numpy(dtype=float))
                else:
                    svals = [str(v or "").strip() for v in ser.tolist()]
                    ulvls = sorted(set(svals))
                    for lvl in ulvls[1:]:
                        cand_cols.append(np.array([1.0 if v == lvl else 0.0 for v in svals], dtype=float))

    if cand_cols:
        B_cov = np.column_stack([ones, *cand_cols])
        r_cov = int(np.linalg.matrix_rank(B_cov))
        r_cov_cond = int(np.linalg.matrix_rank(np.column_stack([B_cov, x_cond])))
        if r_cov > 1 and r_cov_cond == r_cov:
            batch_confounded = True

    for col in cand_cols:
        X_try = np.column_stack([X, col])
        r_try = int(np.linalg.matrix_rank(X_try))
        if r_try > cur_rank:
            X = X_try
            cur_rank = r_try

    return X, batch_confounded


def _emit_warning(msg: str, warnings_out: list[str] | None) -> None:
    warnings.warn(msg, UserWarning, stacklevel=3)
    if warnings_out is not None and msg not in warnings_out:
        warnings_out.append(msg)


def contrast_table(
    acc: pd.DataFrame,
    sample_level: Mapping[str, str],
    contrast: tuple[str, str],
    partition: str | None = None,
    min_mean: float = 1.0,
    *,
    sample_batch: Mapping[str, str] | None = None,
    covariates: pd.DataFrame | Mapping[str, Mapping[str, Any]] | None = None,
    warnings_out: list[str] | None = None,
) -> pd.DataFrame:
    """Log2 fold change A vs B per group with empirical-Bayes moderated t-test (Smyth 2004).

    Adjusts for ``batch`` / ``covariates`` via OLS design matrix when unconfounded, propagates EM
    placement variance, and emits descriptive ``log2fc`` with ``pvalue = NaN`` and ``padj = NaN``
    whenever either contrast arm has fewer than 2 biological replicates.
    """
    a, b = contrast
    eff, var = group_matrix(acc, partition)
    cols = [
        "group_id",
        f"mean_{a}",
        f"mean_{b}",
        "log2fc",
        "se",
        "z",
        "pvalue",
        "padj",
        "placement_var_frac",
        "n_a",
        "n_b",
    ]
    sa = [s for s in eff.columns if sample_level.get(s) == a]
    sb = [s for s in eff.columns if sample_level.get(s) == b]
    if eff.empty or not sa or not sb:
        return pd.DataFrame(columns=cols)

    if sample_batch is None and "batch" in acc.columns and "sample" in acc.columns:
        sub_b = acc[["sample", "batch"]].drop_duplicates("sample")
        sample_batch = {str(r.sample): str(r.batch or "") for r in sub_b.itertuples(index=False)}

    scale = 1.0 / size_factors(eff)
    normc = eff * scale
    mean_a_all = normc[sa].mean(axis=1).to_numpy(dtype=float)
    mean_b_all = normc[sb].mean(axis=1).to_numpy(dtype=float)
    keep = (mean_a_all + mean_b_all) / 2.0 >= min_mean
    if not np.any(keep):
        return pd.DataFrame(columns=cols)

    eff_k = eff.loc[keep]
    var_k = var.loc[keep]
    normc_k = normc.loc[keep]
    l2 = np.log2(normc_k + 0.5)
    ln2_sq = math.log(2.0) ** 2
    amb_log2_var = var_k.mul(scale**2, axis=1) / ((normc_k + 0.5) ** 2 * ln2_sq)
    tech_log2_var = (var_k + eff_k).mul(scale**2, axis=1) / ((normc_k + 0.5) ** 2 * ln2_sq)

    pl = (
        var_k[sa + sb].sum(axis=1)
        / (var_k[sa + sb].sum(axis=1) + eff_k[sa + sb].sum(axis=1)).clip(lower=1e-12)
    ).to_numpy(dtype=float)

    n_a, n_b = len(sa), len(sb)
    n_feat = len(eff_k)
    samples_ab = sa + sb
    Y = l2[samples_ab].to_numpy(dtype=float)

    if n_a < 2 or n_b < 2:
        msg = (
            f"Contrast {a!r} vs {b!r} has unreplicated arm(s) (n_a={n_a}, n_b={n_b}). "
            "Reporting descriptive log2fc only with pvalue=NaN and padj=NaN."
        )
        _emit_warning(msg, warnings_out)
        lfc_unrep = l2[sa].mean(axis=1).to_numpy(dtype=float) - l2[sb].mean(axis=1).to_numpy(dtype=float)
        nan_vec = np.full(n_feat, np.nan, dtype=float)
        out = pd.DataFrame(
            {
                "group_id": eff_k.index,
                f"mean_{a}": normc_k[sa].mean(axis=1).to_numpy(dtype=float),
                f"mean_{b}": normc_k[sb].mean(axis=1).to_numpy(dtype=float),
                "log2fc": lfc_unrep,
                "se": nan_vec,
                "z": nan_vec,
                "pvalue": nan_vec,
                "padj": nan_vec,
                "placement_var_frac": pl,
                "n_a": n_a,
                "n_b": n_b,
            }
        )
        out = out[cols].sort_values(["group_id"]).reset_index(drop=True)
        out.attrs["inference_status"] = "descriptive_unreplicated"
        out.attrs["inference_warning"] = msg
        return out

    X, batch_confounded = _build_contrast_design(samples_ab, n_a, sample_batch, covariates)
    if batch_confounded:
        msg = (
            f"Contrast {a!r} vs {b!r} is perfectly confounded with batch. "
            "Reporting unadjusted descriptive log2fc with pvalue=NaN and padj=NaN."
        )
        _emit_warning(msg, warnings_out)
        lfc_conf = l2[sa].mean(axis=1).to_numpy(dtype=float) - l2[sb].mean(axis=1).to_numpy(dtype=float)
        nan_vec = np.full(n_feat, np.nan, dtype=float)
        out = pd.DataFrame(
            {
                "group_id": eff_k.index,
                f"mean_{a}": normc_k[sa].mean(axis=1).to_numpy(dtype=float),
                f"mean_{b}": normc_k[sb].mean(axis=1).to_numpy(dtype=float),
                "log2fc": lfc_conf,
                "se": nan_vec,
                "z": nan_vec,
                "pvalue": nan_vec,
                "padj": nan_vec,
                "placement_var_frac": pl,
                "n_a": n_a,
                "n_b": n_b,
            }
        )
        out = out[cols].sort_values(["group_id"]).reset_index(drop=True)
        out.attrs["inference_status"] = "confounded_batch"
        out.attrs["inference_warning"] = msg
        return out

    beta, _, rank_x, _ = np.linalg.lstsq(X, Y.T, rcond=None)
    df_resid = len(samples_ab) - int(rank_x)
    if df_resid < 1:
        msg = (
            f"Contrast {a!r} vs {b!r} has zero residual degrees of freedom (N={len(samples_ab)}, rank={rank_x}). "
            "Reporting descriptive log2fc with pvalue=NaN and padj=NaN."
        )
        _emit_warning(msg, warnings_out)
        nan_vec = np.full(n_feat, np.nan, dtype=float)
        out = pd.DataFrame(
            {
                "group_id": eff_k.index,
                f"mean_{a}": normc_k[sa].mean(axis=1).to_numpy(dtype=float),
                f"mean_{b}": normc_k[sb].mean(axis=1).to_numpy(dtype=float),
                "log2fc": beta[1].astype(float),
                "se": nan_vec,
                "z": nan_vec,
                "pvalue": nan_vec,
                "padj": nan_vec,
                "placement_var_frac": pl,
                "n_a": n_a,
                "n_b": n_b,
            }
        )
        out = out[cols].sort_values(["group_id"]).reset_index(drop=True)
        out.attrs["inference_status"] = "saturated_design"
        out.attrs["inference_warning"] = msg
        return out

    resid = Y - (X @ beta).T
    s2 = np.sum(resid**2, axis=1) / float(df_resid)
    mean_l2 = Y.mean(axis=1)
    fallback_tech = tech_log2_var[samples_ab].mean(axis=1).to_numpy(dtype=float)
    d0, s02 = fit_f_dist_trend(s2, mean_l2, float(df_resid), fallback_var=fallback_tech)
    df_total = float(df_resid) + d0
    s2_post = (d0 * s02 + float(df_resid) * s2) / df_total

    xtx_inv = np.linalg.pinv(X.T @ X)
    cov_cond = max(float(xtx_inv[1, 1]), 1e-12)
    # Contrast weights c_i such that beta_1 = sum_i c_i y_i
    c_weights = (xtx_inv[1] @ X.T).astype(float)
    amb_mat = amb_log2_var[samples_ab].to_numpy(dtype=float)
    var_amb_lfc = amb_mat @ (c_weights**2)

    se = np.sqrt(np.maximum(s2_post * cov_cond + var_amb_lfc, 1e-18))
    lfc = beta[1].astype(float)
    t_stat = lfc / se
    pvals = 2.0 * student_t.sf(np.abs(t_stat), df=df_total)

    out = pd.DataFrame(
        {
            "group_id": eff_k.index,
            f"mean_{a}": normc_k[sa].mean(axis=1).to_numpy(dtype=float),
            f"mean_{b}": normc_k[sb].mean(axis=1).to_numpy(dtype=float),
            "log2fc": lfc,
            "se": se,
            "z": t_stat,
            "pvalue": pvals,
            "placement_var_frac": pl,
            "n_a": n_a,
            "n_b": n_b,
        }
    )
    out["padj"] = bh_adjust(out["pvalue"].to_numpy())
    out = out[cols].sort_values(["pvalue", "group_id"], na_position="last").reset_index(drop=True)
    out.attrs["inference_status"] = "moderated_t"
    out.attrs["df_resid"] = int(df_resid)
    out.attrs["df_prior"] = float(d0)
    out.attrs["df_total"] = float(df_total)
    return out


def holdout_target_test_detailed(
    acc: pd.DataFrame,
    sample_level: Mapping[str, str],
    contrast: tuple[str, str],
    target_group_id: str,
    *,
    sample_batch: Mapping[str, str] | None = None,
    covariates: pd.DataFrame | Mapping[str, Mapping[str, Any]] | None = None,
    min_target_reads: float = 2.0,
    warnings_out: list[str] | None = None,
) -> tuple[float | None, float | None, bool, str]:
    """Evaluate a single queried hypothesis ``target_group_id`` strictly on the ``holdout`` partition.

    Returns ``(holdout_estimate, holdout_pvalue, holdout_available, status)`` where ``status`` is one of
    ``'ok'``, ``'missing'``, ``'low_reads'``, ``'unreplicated'``, ``'confounded_batch'``, or ``'saturated_design'``.
    Never borrows variance from ``discovery`` and never silently drops batch or covariate terms when the
    holdout design is confounded or rank-deficient.
    """
    a, b = contrast
    eff_h, var_h = group_matrix(acc, partition="holdout")
    if eff_h.empty or target_group_id not in eff_h.index:
        return None, None, False, "missing"
    sa_h = [s for s in eff_h.columns if sample_level.get(s) == a and float(eff_h[s].sum()) > 0.0]
    sb_h = [s for s in eff_h.columns if sample_level.get(s) == b and float(eff_h[s].sum()) > 0.0]
    if not sa_h or not sb_h:
        return None, None, False, "missing"

    samps_h = sa_h + sb_h
    nh_a, nh_b = len(sa_h), len(sb_h)
    tot_target_h = float(eff_h.loc[target_group_id, samps_h].sum())
    if tot_target_h + 1e-9 < float(min_target_reads):
        return None, None, False, "low_reads"

    scale_h = 1.0 / size_factors(eff_h[samps_h])
    norm_h = eff_h[samps_h] * scale_h
    y_h = np.log2(norm_h.loc[target_group_id] + 0.5)
    y_vec = y_h[samps_h].to_numpy(dtype=float)
    h_est_desc = float(y_vec[:nh_a].mean() - y_vec[nh_a:].mean())

    if nh_a < 2 or nh_b < 2:
        return h_est_desc, None, False, "unreplicated"

    X_h, conf_h = _build_contrast_design(samps_h, nh_a, sample_batch, covariates)
    if conf_h:
        msg = (
            f"Holdout contrast {a!r} vs {b!r} is confounded with batch or covariates on the holdout partition, "
            "marking holdout non_inferential instead of dropping covariates."
        )
        _emit_warning(msg, warnings_out)
        return h_est_desc, None, False, "confounded_batch"

    beta_t, _, rank_h, _ = np.linalg.lstsq(X_h, y_vec, rcond=None)
    h_est = float(beta_t[1])
    df_h = len(samps_h) - int(rank_h)
    if df_h < 1:
        msg = (
            f"Holdout contrast {a!r} vs {b!r} has zero residual degrees of freedom "
            f"(N={len(samps_h)}, rank={rank_h}), marking holdout non_inferential."
        )
        _emit_warning(msg, warnings_out)
        return h_est, None, False, "saturated_design"

    ln2_sq = math.log(2.0) ** 2
    keep_h = ((norm_h[sa_h].mean(axis=1) + norm_h[sb_h].mean(axis=1)) / 2.0) >= 1.0
    keep_h.loc[target_group_id] = True
    norm_hk = norm_h.loc[keep_h]
    eff_hk = eff_h.loc[keep_h]
    var_hk = var_h.loc[keep_h]

    if len(norm_hk) >= 3:
        Y_h = np.log2(norm_hk[samps_h] + 0.5).to_numpy(dtype=float)
        beta_all, _, _, _ = np.linalg.lstsq(X_h, Y_h.T, rcond=None)
        resid_all = Y_h - (X_h @ beta_all).T
        s2_all = np.sum(resid_all**2, axis=1) / float(df_h)
        tech_hk = (var_hk[samps_h] + eff_hk[samps_h]).mul(scale_h**2, axis=1) / ((norm_hk[samps_h] + 0.5) ** 2 * ln2_sq)
        tech_hk_mean = tech_hk.mean(axis=1).to_numpy(dtype=float)

        d0_h, s02_h = fit_f_dist_trend(
            s2_all,
            Y_h.mean(axis=1),
            float(df_h),
            fallback_var=tech_hk_mean,
        )
        idx_t = int(list(norm_hk.index).index(target_group_id))
        s2_obs = float(s2_all[idx_t])
        s02_t = max(float(s02_h[idx_t]), float(tech_hk_mean[idx_t]), 1e-6)
        # Robust outlier protection (Phipson et al. 2016) so hypervariable genes selected on discovery
        # are never shrunk downward toward low-variance background genes on holdout.
        f_rat = s2_obs / s02_t
        p_out = float(f_dist.sf(f_rat, float(df_h), max(d0_h, 1.0))) if f_rat > 1.0 else 1.0
        d0_eff = d0_h * (p_out**2)
        df_tot = float(df_h) + d0_eff
        if df_tot > 0.0 and d0_eff > 0.0:
            s2_comb = (d0_eff * s02_t + float(df_h) * s2_obs) / df_tot
        else:
            df_tot = float(df_h)
            s2_comb = max(s2_obs, float(tech_hk_mean[idx_t]))
    else:
        s2_obs = float(np.sum((y_vec - X_h @ beta_t) ** 2) / float(df_h))
        tech_t = float(
            (
                (var_h.loc[target_group_id, samps_h] + eff_h.loc[target_group_id, samps_h])
                * (scale_h**2)
                / ((norm_h.loc[target_group_id, samps_h] + 0.5) ** 2 * ln2_sq)
            ).mean()
        )
        df_tot = float(df_h)
        s2_comb = max(s2_obs, tech_t)

    amb_h_vec = (
        var_h.loc[target_group_id, samps_h]
        * (scale_h**2)
        / ((norm_h.loc[target_group_id, samps_h] + 0.5) ** 2 * ln2_sq)
    )
    xtx_inv_h = np.linalg.pinv(X_h.T @ X_h)
    cov_c_h = max(float(xtx_inv_h[1, 1]), 1e-12)
    cw_h = (xtx_inv_h[1] @ X_h.T).astype(float)
    var_amb_h = float(amb_h_vec.to_numpy(dtype=float) @ (cw_h**2))
    se_h = math.sqrt(max(s2_comb * cov_c_h + var_amb_h, 1e-18))
    t_h = h_est / se_h
    h_p = float(2.0 * student_t.sf(abs(t_h), df=max(1.0, df_tot)))
    return h_est, h_p, True, "ok"


def holdout_target_test(
    acc: pd.DataFrame,
    sample_level: Mapping[str, str],
    contrast: tuple[str, str],
    target_group_id: str,
    *,
    sample_batch: Mapping[str, str] | None = None,
    covariates: pd.DataFrame | Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[float | None, float | None, bool]:
    """Evaluate a single queried hypothesis ``target_group_id`` strictly on the ``holdout`` partition."""
    h_est, h_p, h_avail, _ = holdout_target_test_detailed(
        acc,
        sample_level,
        contrast,
        target_group_id,
        sample_batch=sample_batch,
        covariates=covariates,
    )
    return h_est, h_p, h_avail


def hudson_fst(ref_a: np.ndarray, alt_a: np.ndarray, ref_b: np.ndarray, alt_b: np.ndarray) -> float:
    """Ratio-of-averages Hudson F_ST across sites (Bhatia et al. 2013) from pooled allele counts."""
    na, nb = ref_a + alt_a, ref_b + alt_b
    ok = (na >= 2) & (nb >= 2)
    if not ok.any():
        return float("nan")
    pa_, pb_ = alt_a[ok] / na[ok], alt_b[ok] / nb[ok]
    num = (pa_ - pb_) ** 2 - pa_ * (1 - pa_) / (na[ok] - 1) - pb_ * (1 - pb_) / (nb[ok] - 1)
    den = pa_ * (1 - pb_) + pb_ * (1 - pa_)
    if den.sum() <= 0:
        return 0.0
    return float(num.sum() / den.sum())


def min_attainable_fst_perm_p(n_a: int, n_b: int) -> float:
    """Exact minimum attainable label-permutation p-value for symmetric two-group Hudson F_ST."""
    ia, ib = int(n_a), int(n_b)
    if ia < 1 or ib < 1:
        return 1.0
    n_tot = ia + ib
    if n_tot > 28:
        return 0.0
    n_ways = math.comb(n_tot, ia)
    if n_ways <= 0:
        return 1.0
    # Hudson F_ST is invariant under swapping group A and group B when arm sizes match
    sym_mult = 2.0 if ia == ib else 1.0
    return min(1.0, sym_mult / float(n_ways))


def fst_permutation(
    alleles: pd.DataFrame,
    sample_level: Mapping[str, str],
    contrast: tuple[str, str],
    n_perm: int = 199,
    seed: int = 7,
) -> tuple[float, float]:
    """F_ST between contrast groups (sample-pooled) with exact or Monte Carlo label-permutation p-value."""
    a, b = contrast
    samples = sorted(s for s in alleles["sample"].unique() if sample_level.get(s) in (a, b))
    if not samples:
        return float("nan"), 1.0
    ref = (
        alleles.pivot_table(index="site_id", columns="sample", values="ref_reads", aggfunc="sum")
        .reindex(columns=samples)
        .fillna(0)
    )
    alt = (
        alleles.pivot_table(index="site_id", columns="sample", values="alt_reads", aggfunc="sum")
        .reindex(columns=samples)
        .fillna(0)
    )
    labels = [sample_level[s] for s in samples]
    n_a = sum(1 for x in labels if x == a)
    n_b = sum(1 for x in labels if x == b)
    if n_a < 1 or n_b < 1:
        return float("nan"), 1.0
    r_mat, t_mat = ref.to_numpy(), alt.to_numpy()
    n_tot = len(samples)

    def stat_idx(ia_seq: Sequence[int]) -> float:
        ia_set = set(ia_seq)
        ia = list(ia_seq)
        ib = [i for i in range(n_tot) if i not in ia_set]
        return hudson_fst(r_mat[:, ia].sum(1), t_mat[:, ia].sum(1), r_mat[:, ib].sum(1), t_mat[:, ib].sum(1))

    obs_ia = [i for i, x in enumerate(labels) if x == a]
    obs = stat_idx(obs_ia)
    if math.isnan(obs):
        return obs, 1.0

    # Use exact enumeration whenever comb(N, n_a) is tractable so small-sample p-values hit exact floors
    if n_tot <= 24 and math.comb(n_tot, n_a) <= max(int(n_perm) + 1, 252):
        n_ways = 0
        exact_ge = 0
        for comb_ia in combinations(range(n_tot), n_a):
            n_ways += 1
            v = stat_idx(comb_ia)
            if math.isnan(v) or v >= obs - 1e-12:
                exact_ge += 1
        return obs, float(exact_ge) / float(max(1, n_ways))

    rng = random.Random(seed)
    ge = 1
    all_idx = list(range(n_tot))
    for _ in range(n_perm):
        rng.shuffle(all_idx)
        v = stat_idx(all_idx[:n_a])
        if not math.isnan(v) and v >= obs - 1e-12:
            ge += 1
    return obs, ge / (n_perm + 1)
