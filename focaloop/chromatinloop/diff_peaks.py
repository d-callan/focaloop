"""PyDESeq2 differential accessibility/binding modeling and zero-byte Focaloop Query warm contrasts."""

from __future__ import annotations

import inspect
import math
from pathlib import Path
import re
import socket
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.special import digamma, polygamma

_DESIGN_TERM_C_RE = re.compile(r"^C\(\s*([A-Za-z0-9_.-]+)(?:\s*,[^()]*)?\s*\)$")
_DESIGN_TERM_RAW_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _block_network_sockets():
    """Disable network socket creation and DNS resolution during warm Focaloop Query execution."""
    orig_sock = socket.socket
    orig_conn = socket.create_connection
    orig_gai = socket.getaddrinfo

    class _BlockedSocket(orig_sock):
        def __init__(self, *args, **kwargs):
            raise RuntimeError("Network sockets are disabled during warm Focaloop Query (0 network bytes permitted)")

    def _blocked_conn(*args, **kwargs):
        raise RuntimeError("Network connections are disabled during warm Focaloop Query (0 network bytes permitted)")

    def _blocked_gai(*args, **kwargs):
        raise RuntimeError("DNS lookups are disabled during warm Focaloop Query (0 network bytes permitted)")

    socket.socket = _BlockedSocket  # type: ignore[misc]
    socket.create_connection = _blocked_conn  # type: ignore[assignment]
    socket.getaddrinfo = _blocked_gai  # type: ignore[assignment]
    return orig_sock, orig_conn, orig_gai


def _restore_network_sockets(saved) -> None:
    orig_sock, orig_conn, orig_gai = saved
    socket.socket = orig_sock  # type: ignore[misc]
    socket.create_connection = orig_conn  # type: ignore[assignment]
    socket.getaddrinfo = orig_gai  # type: ignore[assignment]


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    out = np.full(pvals.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(pvals)
    if not np.any(ok):
        return out
    pv = np.clip(pvals[ok], 0.0, 1.0)
    m = pv.size
    order = np.argsort(pv)
    ranked = pv[order] * (m / np.arange(1, m + 1, dtype=np.float64))
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)
    inv = np.empty_like(order)
    inv[order] = np.arange(m)
    out[ok] = ranked[inv]
    return out


def parse_chrom_contrast(contrast: str, default_factor: str = "condition") -> tuple[str, str, str]:
    txt = str(contrast or "").strip()
    if "=" in txt and ":" in txt:
        fac, rest = txt.split("=", 1)
        a, b = rest.split(":", 1)
        return fac.strip(), a.strip(), b.strip()
    parts = txt.split(":")
    if len(parts) == 3:
        return parts[0].strip(), parts[1].strip(), parts[2].strip()
    if len(parts) == 2:
        return default_factor, parts[0].strip(), parts[1].strip()
    if "_vs_" in txt:
        a, b = txt.split("_vs_", 1)
        return default_factor, a.strip(), b.strip()
    raise ValueError(f"Invalid contrast {contrast!r}, expected column:group_a:group_b or group_a:group_b")


def apply_sample_subset(meta_df: pd.DataFrame, subset_str: str | None) -> pd.DataFrame:
    if not subset_str or not subset_str.strip():
        return meta_df.copy()
    df = meta_df.copy()
    for clause in subset_str.strip().split():
        if "=" not in clause:
            raise ValueError(f"Invalid subset clause {clause!r}, expected column=val1,val2")
        col, raw_vals = clause.split("=", 1)
        vals = [v.strip() for v in raw_vals.split(",") if v.strip()]
        if col not in df.columns:
            raise ValueError(f"Subset column {col!r} not in sample metadata columns {list(df.columns)}")
        df = df[df[col].astype(str).isin(vals)].copy()
    if df.empty:
        raise ValueError(f"Subset filter {subset_str!r} matched zero samples")
    return df


def _extract_design_term_column(term: str, design: str) -> str:
    t = term.strip()
    if not t:
        raise ValueError(f"Invalid design formula {design!r}")
    m_cat = _DESIGN_TERM_C_RE.match(t)
    if m_cat:
        return m_cat.group(1)
    if _DESIGN_TERM_RAW_RE.match(t):
        return t
    raise ValueError(f"Invalid design formula {design!r}")


def _parse_and_validate_design_factors(
    design: str,
    sub_meta: pd.DataFrame,
    main_factor: str,
    *,
    prune_constant_covariates: bool = False,
) -> list[str]:
    raw = str(design or f"~{main_factor}").strip()
    if not raw.startswith("~"):
        raise ValueError(f"Invalid design formula {design!r}: formula must start with '~'")
    body = raw[1:].strip()
    if not body:
        raise ValueError(f"Invalid design formula {design!r}")
    if "*" in body or ":" in body:
        raise ValueError(f"Interaction terms in design formula {design!r} are not supported, use additive '+' terms")

    raw_parts = body.split("+")
    if any(not p.strip() for p in raw_parts):
        raise ValueError(f"Invalid design formula {design!r}")
    toks = [_extract_design_term_column(p, design) for p in raw_parts]

    factors: list[str] = []
    for t in toks:
        if t not in sub_meta.columns:
            raise ValueError(f"Design covariate {t!r} not found in sample metadata columns {list(sub_meta.columns)}")
        n_lvls = int(sub_meta[t].astype(str).nunique(dropna=False))
        if t != main_factor and n_lvls < 2:
            if prune_constant_covariates:
                continue
            raise ValueError(f"Design covariate {t!r} has only {n_lvls} distinct level(s) across samples")
        if t not in factors and t != main_factor:
            factors.append(t)

    if main_factor not in factors:
        factors.append(main_factor)

    # Check full column rank of additive design matrix before fitting
    x_df = pd.get_dummies(sub_meta[factors].astype(str), drop_first=True, dtype=float)
    x_mat = np.column_stack([np.ones(len(sub_meta), dtype=np.float64), x_df.to_numpy(dtype=np.float64)])
    if np.linalg.matrix_rank(x_mat) < x_mat.shape[1]:
        raise ValueError(f"Design formula {design!r} is rank-deficient or colinear on the provided sample metadata")
    return factors


def validate_design_formula(
    design: str,
    meta_df: pd.DataFrame,
    contrast: str | None = None,
) -> list[str]:
    """Validate design formula syntax, metadata columns, contrast groups, and design rank before alignment."""
    raw = str(design or "~condition").strip()
    if not raw.startswith("~"):
        raise ValueError(f"Invalid design formula {design!r}: formula must start with '~'")
    body = raw[1:].strip()
    if not body:
        raise ValueError(f"Invalid design formula {design!r}")
    if "*" in body or ":" in body:
        raise ValueError(f"Interaction terms in design formula {design!r} are not supported, use additive '+' terms")
    raw_parts = body.split("+")
    if any(not p.strip() for p in raw_parts):
        raise ValueError(f"Invalid design formula {design!r}")
    parsed_cols = [_extract_design_term_column(p, design) for p in raw_parts]

    if not contrast or not str(contrast).strip():
        return parsed_cols

    fac, grp_a, grp_b = parse_chrom_contrast(contrast)
    if fac not in meta_df.columns:
        raise ValueError(f"Contrast column {fac!r} not found in sample metadata columns {list(meta_df.columns)}")
    sub = meta_df.copy()
    sub[fac] = sub[fac].astype(str)
    n_a = int((sub[fac] == grp_a).sum())
    n_b = int((sub[fac] == grp_b).sum())
    if n_a == 0 or n_b == 0:
        avail = sorted(sub[fac].unique())
        raise ValueError(f"Contrast {fac}:{grp_a}:{grp_b} has empty group ({n_a} vs {n_b}), available={avail}")
    return _parse_and_validate_design_factors(design, sub, fac)


def _set_dds_1d_size_factors(dds: Any, sf_1d: np.ndarray) -> None:
    """Persist 1D `(n_obs,)` size factors into both `dds.obs` (>=0.5) and `dds.obsm` (0.4.12) across AnnData versions."""
    sf_vec = np.asarray(sf_1d, dtype=np.float64).ravel()
    dds.obs["size_factors"] = sf_vec
    try:
        dds.obsm["size_factors"] = sf_vec
        if np.asarray(dds.obsm["size_factors"]).ndim != 1 and hasattr(dds.obsm, "_data"):
            dds.obsm._data["size_factors"] = sf_vec
    except Exception:
        if hasattr(dds.obsm, "_data"):
            dds.obsm._data["size_factors"] = sf_vec


def _resolve_size_factors_and_lib_sizes(
    raw_mat: np.ndarray,
    sub_meta: pd.DataFrame,
    normalization: str,
    partition: str,
) -> tuple[np.ndarray | None, np.ndarray, str]:
    """Return `(custom_size_factors_or_None, lib_sizes_for_cpm, sf_mode)`."""
    norm = (normalization or "auto").strip().lower()
    in_peak_sums = np.maximum(raw_mat.sum(axis=0), 1.0)

    sp_vals: np.ndarray | None = None
    has_spike_col = False
    if "spike_dedup_fragments" in sub_meta.columns:
        cand_sp = pd.to_numeric(sub_meta["spike_dedup_fragments"], errors="coerce").to_numpy(dtype=np.float64)
        if cand_sp.size == raw_mat.shape[1] and bool(np.all(np.isfinite(cand_sp) & (cand_sp > 0.0))):
            sp_vals = cand_sp
            has_spike_col = True

    if norm == "spikein":
        if not has_spike_col or sp_vals is None:
            raise ValueError(
                "Explicit normalization='spikein' requires positive 'spike_dedup_fragments' for every sample "
                "(supply --spikein-fasta or --spikein-ncbi-accession and verify heterologous spike-in reads align)."
            )

    if norm == "spikein" or (norm == "auto" and has_spike_col):
        assert sp_vals is not None
        sf = sp_vals / math.exp(float(np.mean(np.log(sp_vals))))
        anchor = float(np.median(in_peak_sums))
        if "discovery_fragments" in sub_meta.columns and partition == "discovery":
            df_v = pd.to_numeric(sub_meta["discovery_fragments"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if np.all(df_v > 0):
                anchor = float(np.median(df_v))
        elif "dedup_fragments" in sub_meta.columns:
            df_v = pd.to_numeric(sub_meta["dedup_fragments"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if np.all(df_v > 0):
                anchor = float(np.median(df_v)) * (0.10 if partition == "holdout" else 1.0)
        lib_sizes = np.maximum(sf * max(anchor, 1.0), 1.0)
        return sf, lib_sizes, "spikein"

    if norm in ("auto", "spmr", "cpm", "library", "total"):
        if partition == "holdout":
            cand_cols: tuple[str, ...] = ("holdout_fragments", "dedup_fragments")
        elif partition == "full":
            cand_cols = ("dedup_fragments", "discovery_fragments")
        else:
            cand_cols = ("discovery_fragments", "dedup_fragments")
        for col in cand_cols:
            if col in sub_meta.columns:
                vals = pd.to_numeric(sub_meta[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                if np.all(vals > 0.0):
                    if col == "dedup_fragments" and partition == "holdout":
                        vals = np.maximum(vals * 0.10, 1.0)
                    lib_sizes = np.maximum(vals, 1.0)
                    sf = lib_sizes / math.exp(float(np.mean(np.log(lib_sizes))))
                    return sf, lib_sizes, "library"
        return None, in_peak_sums, "rip"

    if norm in ("rip", "deseq2", "median_ratios"):
        return None, in_peak_sums, "rip"

    raise ValueError(f"Unsupported normalization mode {normalization!r}")


def _fit_pydeseq2_contrast(
    cnt_s_by_p: pd.DataFrame,
    sub_meta: pd.DataFrame,
    design_factors: list[str],
    fac: str,
    grp_a: str,
    grp_b: str,
    custom_sf: np.ndarray | None,
    n_cpus: int,
) -> tuple[Any, pd.DataFrame, np.ndarray, np.ndarray]:
    """Fit PyDESeq2 (`0.4.12` and `>=0.5`) preserving custom size factors in `dds.obsm['size_factors']` and `dds.obs['size_factors']`."""
    import warnings

    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.default_inference import DefaultInference
    from pydeseq2.ds import DeseqStats

    eff_cpus = max(1, int(n_cpus))
    inf = DefaultInference(n_cpus=eff_cpus)

    # Biject column names and factor levels to formulaic- and 0.4.12-safe alphanumeric tokens
    col_to_safe: dict[str, str] = {}
    val_maps: dict[str, dict[str, str]] = {}
    meta_safe_dict: dict[str, list[str]] = {}
    for idx_f, col in enumerate(design_factors):
        safe_col = f"f{idx_f}"
        col_to_safe[col] = safe_col
        raw_vals = sub_meta[col].astype(str).tolist()
        uniq_vals = list(dict.fromkeys(raw_vals))
        vmap = {v: f"v{j}" for j, v in enumerate(uniq_vals)}
        val_maps[col] = vmap
        meta_safe_dict[safe_col] = [vmap[v] for v in raw_vals]

    meta_safe = pd.DataFrame(meta_safe_dict, index=cnt_s_by_p.index)
    safe_factors = [col_to_safe[c] for c in design_factors]
    safe_fac = col_to_safe[fac]
    safe_ga = val_maps[fac][grp_a]
    safe_gb = val_maps[fac][grp_b]

    dds_sig = inspect.signature(DeseqDataSet.__init__).parameters
    dds_kwargs: dict[str, Any] = {
        "counts": cnt_s_by_p,
        "metadata": meta_safe,
        "refit_cooks": False,
        "inference": inf,
        "quiet": True,
    }
    if "design" in dds_sig:
        dds_kwargs["design"] = "~" + " + ".join(safe_factors)
    else:
        dds_kwargs["design_factors"] = safe_factors

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dds = DeseqDataSet(**dds_kwargs)
        if custom_sf is not None:
            sf_1d = np.asarray(custom_sf, dtype=np.float64).ravel()
            # Initialize internal PyDESeq2 metadata slots (`logmeans`, `filtered_genes`), then enforce custom sf
            dds.fit_size_factors()
            _set_dds_1d_size_factors(dds, sf_1d)
            normed = np.asarray(dds.X, dtype=np.float64) / sf_1d[:, None]
            dds.layers["normed_counts"] = normed
            normed_means = normed.mean(axis=0)
            if "_normed_means" in dds.varm:
                dds.varm["_normed_means"] = normed_means
            if "_normed_means" in dds.var:
                dds.var["_normed_means"] = normed_means
            dds.fit_genewise_dispersions()
            try:
                dds.fit_dispersion_trend()
            except ValueError:
                dds.fit_type = "mean"
                dds.fit_dispersion_trend()
            dds.fit_dispersion_prior()
            dds.fit_MAP_dispersions()
            dds.fit_LFC()
            dds.calculate_cooks()
            dds.cooks_outlier()
            # Re-verify custom size factors were never overwritten
            _set_dds_1d_size_factors(dds, sf_1d)
        else:
            try:
                dds.deseq2()
            except ValueError:
                dds.deseq2(fit_type="mean")
            if "size_factors" in dds.obs:
                fitted_sf = np.asarray(dds.obs["size_factors"], dtype=np.float64).ravel()
            else:
                fitted_sf = np.asarray(dds.obsm["size_factors"], dtype=np.float64).ravel()
            _set_dds_1d_size_factors(dds, fitted_sf)

        ds = DeseqStats(
            dds,
            contrast=[safe_fac, safe_ga, safe_gb],
            inference=inf,
            quiet=True,
        )
        ds.summary()
        res = ds.results_df

    used_sf = np.asarray(dds.obsm["size_factors"], dtype=np.float64).ravel()
    if "dispersions" in dds.var:
        disp_nz = np.asarray(dds.var["dispersions"], dtype=np.float64).ravel()
    elif "dispersions" in dds.varm:
        disp_nz = np.asarray(dds.varm["dispersions"], dtype=np.float64).ravel()
    else:
        disp_nz = np.full(cnt_s_by_p.shape[1], 0.15, dtype=np.float64)
    return dds, res, used_sf, disp_nz


def _fit_eb_moderated_t_fallback(
    raw_mat: np.ndarray,
    eff_sf: np.ndarray,
    sub_meta: pd.DataFrame,
    design_factors: list[str],
    fac: str,
    grp_a: str,
    grp_b: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Fit additive design on log2 normalized counts with Smyth (2004) / limma-trend empirical-Bayes moderated t."""
    n_peaks, n_samps = raw_mat.shape
    norm_mat = raw_mat / eff_sf[None, :]
    ly = np.log2(norm_mat + 0.5)

    # Construct full-rank design matrix with grp_b as reference level of `fac` so `grp_a` column gives LFC(grp_a / grp_b)
    cov_cols = [c for c in design_factors if c != fac]
    blocks = [np.ones((n_samps, 1), dtype=np.float64)]
    if cov_cols:
        cov_dum = pd.get_dummies(sub_meta[cov_cols].astype(str), drop_first=True, dtype=float)
        if cov_dum.shape[1] > 0:
            blocks.append(cov_dum.to_numpy(dtype=np.float64))
    fac_vals = sub_meta[fac].astype(str).tolist()
    other_lvls = [lv for lv in dict.fromkeys(fac_vals) if lv != grp_b]
    if grp_a not in other_lvls:
        other_lvls.append(grp_a)
    target_col_offset = sum(b.shape[1] for b in blocks) + other_lvls.index(grp_a)
    fac_mat = np.column_stack([np.array([1.0 if v == lv else 0.0 for v in fac_vals], dtype=np.float64) for lv in other_lvls])
    blocks.append(fac_mat)
    x_mat = np.hstack(blocks)

    n_params = x_mat.shape[1]
    df_res = max(1, n_samps - n_params)

    q_mat, r_mat = np.linalg.qr(x_mat)
    qty = ly @ q_mat
    beta = np.linalg.solve(r_mat, qty.T)  # p x P
    fitted = (x_mat @ beta).T
    resid = ly - fitted
    s2_log = np.maximum((resid ** 2).sum(axis=1) / float(df_res), 1e-6)

    r_inv = np.linalg.inv(r_mat)
    xtx_inv_diag = (r_inv ** 2).sum(axis=1)
    c_var_scale = float(max(xtx_inv_diag[target_col_offset], 1e-9))
    lfc = beta[target_col_offset, :].astype(np.float64)

    z = np.log(s2_log)
    e_z_theo = float(digamma(0.5 * df_res) - np.log(0.5 * df_res))
    v_z_theo = float(polygamma(1, 0.5 * df_res))

    if n_peaks >= 30:
        mn = norm_mat.mean(axis=1)
        basis = np.column_stack([np.ones(n_peaks, dtype=np.float64), 1.0 / (mn + 2.0), np.log(mn + 2.0)])
        coef, *_ = np.linalg.lstsq(basis, z, rcond=None)
        z_hat = basis @ coef
    else:
        z_hat = np.full(n_peaks, float(np.mean(z)) if n_peaks > 0 else 0.0, dtype=np.float64)

    z_var = float(np.mean((z - z_hat) ** 2)) if n_peaks >= 10 else v_z_theo
    excess_trigamma = max(z_var - v_z_theo, 0.0)
    if excess_trigamma <= 1e-6 or n_peaks < 10:
        d0 = 6.0
    else:
        half_d0 = max(0.5, 1.0 / excess_trigamma)
        for _ in range(8):
            f_val = float(polygamma(1, half_d0)) - excess_trigamma
            df_val = float(polygamma(2, half_d0))
            half_d0 = max(0.25, min(30.0, half_d0 - f_val / df_val))
        d0 = float(np.clip(2.0 * half_d0, 1.0, 40.0))

    s0_sq_vec = np.exp(z_hat - e_z_theo + float(digamma(0.5 * d0) - np.log(0.5 * d0)))
    df_tot = float(df_res) + d0
    s2_post = (d0 * s0_sq_vec + float(df_res) * s2_log) / df_tot
    lfc_se = np.sqrt(s2_post * c_var_scale)
    stat_arr = lfc / np.maximum(lfc_se, 1e-9)
    pvals = 2.0 * sp_stats.t.sf(np.abs(stat_arr), df=df_tot)
    padjs = _bh_fdr(pvals)

    # Method-of-moments NB dispersion estimate (ln scale) for downstream biological holdout reuse
    mn_safe = np.maximum(norm_mat.mean(axis=1), 1.0)
    inv_sf_bar = float(np.mean(1.0 / np.maximum(eff_sf, 1e-6)))
    disp_est = np.clip(s2_post * (math.log(2.0) ** 2) - (inv_sf_bar / mn_safe), 0.02, 2.0)
    return lfc, lfc_se, stat_arr, pvals, padjs, df_tot, disp_est


def fit_differential_peaks(
    counts_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    *,
    contrast: str | None,
    design: str = "~condition",
    normalization: str = "auto",
    partition: str = "discovery",
    prune_constant_covariates: bool = False,
    nearest_genes: list[str] | None = None,
    tss_distances: list[float] | None = None,
    n_cpus: int = 2,
    return_dds: bool = False,
) -> Any:
    """Fit PyDESeq2 negative-binomial GLM across consensus peaks (with moderated-t fallback for n>=2 and descriptive LFC for n<2)."""
    sample_cols = [s for s in meta_df["sample_id"].astype(str) if s in counts_df.columns]
    n_peaks = len(counts_df)
    genes_col = nearest_genes if (nearest_genes and len(nearest_genes) == n_peaks) else (
        counts_df["nearest_gene"].fillna("").astype(str).tolist() if "nearest_gene" in counts_df.columns else [""] * n_peaks
    )
    dist_col = tss_distances if (tss_distances and len(tss_distances) == n_peaks) else (
        counts_df["distance_to_tss"].to_numpy(dtype=float).tolist() if "distance_to_tss" in counts_df.columns else [np.nan] * n_peaks
    )

    if n_peaks == 0 or not sample_cols:
        empty_df = pd.DataFrame(
            columns=[
                "peak_id",
                "chrom",
                "start",
                "end",
                "nearest_gene",
                "distance_to_tss",
                "baseMean",
                "log2FoldChange",
                "lfcSE",
                "stat",
                "pvalue",
                "padj",
                "mean_cpm_a",
                "mean_cpm_b",
            ]
        )
        empty_df.attrs["diff_method"] = "None"
        empty_df.attrs["size_factor_mode"] = "none"
        return (empty_df, None) if return_dds else empty_df

    sub_meta = meta_df.drop_duplicates(subset=["sample_id"], keep="first").set_index("sample_id").loc[sample_cols].copy()
    raw_mat = counts_df[sample_cols].to_numpy(dtype=np.float64)  # P x S
    custom_sf, lib_sizes, sf_mode = _resolve_size_factors_and_lib_sizes(raw_mat, sub_meta, normalization, partition)
    cpm_mat = raw_mat * (1e6 / lib_sizes[None, :])
    eff_sf_base = custom_sf if custom_sf is not None else (lib_sizes / math.exp(float(np.mean(np.log(lib_sizes)))))
    base_mean = (raw_mat / eff_sf_base[None, :]).mean(axis=1)

    if not contrast:
        mean_cpm = cpm_mat.mean(axis=1)
        out = pd.DataFrame(
            {
                "peak_id": counts_df["peak_id"].astype(str),
                "chrom": counts_df["chrom"].astype(str),
                "start": counts_df["start"].astype(int),
                "end": counts_df["end"].astype(int),
                "nearest_gene": genes_col,
                "distance_to_tss": dist_col,
                "baseMean": base_mean,
                "log2FoldChange": np.zeros(n_peaks, dtype=np.float64),
                "lfcSE": np.full(n_peaks, np.nan),
                "stat": np.full(n_peaks, np.nan),
                "pvalue": np.full(n_peaks, np.nan),
                "padj": np.full(n_peaks, np.nan),
                "mean_cpm_a": mean_cpm,
                "mean_cpm_b": np.full(n_peaks, np.nan),
            }
        )
        out = out.sort_values("baseMean", ascending=False).reset_index(drop=True)
        out.attrs["diff_method"] = "None"
        out.attrs["size_factor_mode"] = sf_mode
        out.attrs["size_factors"] = [round(float(x), 8) for x in eff_sf_base]
        out.attrs["size_factor_map"] = {s: round(float(v), 8) for s, v in zip(sample_cols, eff_sf_base)}
        return (out, None) if return_dds else out

    fac, grp_a, grp_b = parse_chrom_contrast(contrast)
    if fac not in sub_meta.columns:
        raise ValueError(f"Contrast column {fac!r} not found in sample metadata columns {list(sub_meta.columns)}")

    sub_meta[fac] = sub_meta[fac].astype(str)
    mask_a = (sub_meta[fac] == grp_a).to_numpy()
    mask_b = (sub_meta[fac] == grp_b).to_numpy()
    n_a = int(mask_a.sum())
    n_b = int(mask_b.sum())
    if n_a == 0 or n_b == 0:
        avail = sorted(sub_meta[fac].unique())
        raise ValueError(f"Contrast {fac}:{grp_a}:{grp_b} has empty group ({n_a} vs {n_b}), available={avail}")

    design_factors = _parse_and_validate_design_factors(
        design, sub_meta, fac, prune_constant_covariates=prune_constant_covariates
    )

    mean_cpm_a = cpm_mat[:, mask_a].mean(axis=1)
    mean_cpm_b = cpm_mat[:, mask_b].mean(axis=1)

    lfc = np.zeros(n_peaks, dtype=np.float64)
    lfc_se = np.full(n_peaks, np.nan, dtype=np.float64)
    stat_arr = np.full(n_peaks, np.nan, dtype=np.float64)
    pvals = np.full(n_peaks, np.nan, dtype=np.float64)
    padjs = np.full(n_peaks, np.nan, dtype=np.float64)

    dds_obj: Any = None
    used_sf = eff_sf_base
    disp_full = np.full(n_peaks, np.nan, dtype=np.float64)
    diff_method = "descriptive_lfc_no_replicates"
    moderated_df: float | None = None

    if n_a < 2 or n_b < 2:
        # Unreplicated (<2 biological replicates in at least one arm): descriptive log2FC only, never fabricate p-values
        ca = raw_mat[:, mask_a].sum(axis=1)
        cb = raw_mat[:, mask_b].sum(axis=1)
        sf_sum_a = max(1e-9, float(eff_sf_base[mask_a].sum()))
        sf_sum_b = max(1e-9, float(eff_sf_base[mask_b].sum()))
        mu_a = (ca + 0.5) / sf_sum_a
        mu_b = (cb + 0.5) / sf_sum_b
        lfc = np.log2(mu_a / mu_b)
        diff_method = "descriptive_lfc_no_replicates"
    else:
        pvals.fill(1.0)
        padjs.fill(1.0)
        used_pydeseq2 = False
        keep_nz = raw_mat.sum(axis=1) >= 2
        if int(keep_nz.sum()) >= 5:
            try:
                import pydeseq2  # noqa: F401

                has_pydeseq2 = True
            except ImportError:
                has_pydeseq2 = False

            if has_pydeseq2:
                cnt_s_by_p = pd.DataFrame(
                    np.rint(raw_mat[keep_nz, :].T).astype(np.int64),
                    index=sample_cols,
                    columns=counts_df.loc[keep_nz, "peak_id"].astype(str).tolist(),
                )
                dds_obj, res, used_sf, disp_nz = _fit_pydeseq2_contrast(
                    cnt_s_by_p,
                    sub_meta,
                    design_factors,
                    fac,
                    grp_a,
                    grp_b,
                    custom_sf,
                    n_cpus=n_cpus,
                )
                idx_nz = np.nonzero(keep_nz)[0]
                base_mean[idx_nz] = res["baseMean"].to_numpy(dtype=np.float64)
                lfc[idx_nz] = res["log2FoldChange"].fillna(0.0).to_numpy(dtype=np.float64)
                lfc_se[idx_nz] = res["lfcSE"].to_numpy(dtype=np.float64)
                stat_arr[idx_nz] = res["stat"].to_numpy(dtype=np.float64)
                pvals[idx_nz] = res["pvalue"].fillna(1.0).to_numpy(dtype=np.float64)
                padjs[idx_nz] = res["padj"].fillna(1.0).to_numpy(dtype=np.float64)
                disp_full[idx_nz] = disp_nz
                used_pydeseq2 = True
                diff_method = "PyDESeq2"
                moderated_df = float(max(2, len(sample_cols) - len(design_factors)))

        if not used_pydeseq2:
            lfc, lfc_se, stat_arr, pvals, padjs, mod_df, disp_est = _fit_eb_moderated_t_fallback(
                raw_mat, eff_sf_base, sub_meta, design_factors, fac, grp_a, grp_b
            )
            disp_full = disp_est
            diff_method = "EB-Moderated-t"
            moderated_df = round(float(mod_df), 4)

    out = pd.DataFrame(
        {
            "peak_id": counts_df["peak_id"].astype(str),
            "chrom": counts_df["chrom"].astype(str),
            "start": counts_df["start"].astype(int),
            "end": counts_df["end"].astype(int),
            "nearest_gene": genes_col,
            "distance_to_tss": dist_col,
            "baseMean": base_mean,
            "log2FoldChange": lfc,
            "lfcSE": lfc_se,
            "stat": stat_arr,
            "pvalue": pvals,
            "padj": padjs,
            "mean_cpm_a": mean_cpm_a,
            "mean_cpm_b": mean_cpm_b,
        }
    )
    if diff_method == "descriptive_lfc_no_replicates":
        out = (
            out.assign(_abs_lfc=out["log2FoldChange"].abs())
            .sort_values(["_abs_lfc", "baseMean", "peak_id"], ascending=[False, False, True], na_position="last")
            .drop(columns=["_abs_lfc"])
            .reset_index(drop=True)
        )
    else:
        out = out.sort_values(["padj", "pvalue", "peak_id"], ascending=[True, True, True], na_position="last").reset_index(drop=True)

    # Store JSON-serializable provenance in DataFrame.attrs (safe for pyarrow Parquet serialization)
    disp_map = {
        str(pid): float(dv)
        for pid, dv in zip(counts_df["peak_id"].astype(str), disp_full)
        if math.isfinite(float(dv))
    }
    med_disp = float(np.nanmedian(disp_full)) if np.any(np.isfinite(disp_full)) else 0.15
    out.attrs["diff_method"] = diff_method
    out.attrs["size_factor_mode"] = sf_mode
    out.attrs["size_factors"] = [round(float(x), 8) for x in used_sf]
    out.attrs["size_factor_map"] = {s: round(float(v), 8) for s, v in zip(sample_cols, used_sf)}
    out.attrs["median_dispersion"] = round(med_disp, 6)
    out.attrs["peak_dispersions"] = disp_map
    if moderated_df is not None:
        out.attrs["moderated_df"] = moderated_df
    return (out, dds_obj) if return_dds else out


def evaluate_biological_holdout_peak(
    counts_df: pd.DataFrame,
    hold_meta_df: pd.DataFrame,
    *,
    target_peak: str,
    contrast: str,
    design: str,
    normalization: str,
    disc_de_df: pd.DataFrame,
) -> tuple[float, float]:
    """Evaluate out-of-sample biological holdout replicates on `target_peak` without touching discovery counts."""
    fac, grp_a, grp_b = parse_chrom_contrast(contrast)
    hold_sids = [s for s in hold_meta_df["sample_id"].astype(str) if s in counts_df.columns]
    if not hold_sids:
        return 0.0, 1.0
    sub_h = hold_meta_df.drop_duplicates(subset=["sample_id"], keep="first").set_index("sample_id").loc[hold_sids].copy()
    sub_h[fac] = sub_h[fac].astype(str)
    mask_a = (sub_h[fac] == grp_a).to_numpy()
    mask_b = (sub_h[fac] == grp_b).to_numpy()
    n_ha = int(mask_a.sum())
    n_hb = int(mask_b.sum())
    if n_ha == 0 or n_hb == 0:
        return 0.0, 1.0

    if n_ha >= 2 and n_hb >= 2:
        h_de = fit_differential_peaks(
            counts_df,
            hold_meta_df,
            contrast=f"{fac}:{grp_a}:{grp_b}",
            design=design,
            normalization=normalization,
            partition="full",
            prune_constant_covariates=True,
            n_cpus=1,
        )
        h_row = h_de[h_de["peak_id"].astype(str) == str(target_peak)]
        if h_row.empty:
            return 0.0, 1.0
        hv_lfc = h_row["log2FoldChange"].iloc[0]
        hv_p = h_row["pvalue"].iloc[0]
        return (
            float(hv_lfc) if pd.notna(hv_lfc) else 0.0,
            float(hv_p) if pd.notna(hv_p) else 1.0,
        )

    # 1v1 (or 1vN) independent biological holdout samples (e.g. 4v4 -> 3v3 discovery + 1v1 biological holdout):
    # Use out-of-sample size factors from held-out samples and biological dispersion strictly from discovery cohort.
    raw_h = counts_df[hold_sids].to_numpy(dtype=np.float64)
    custom_sf_h, lib_h, _ = _resolve_size_factors_and_lib_sizes(raw_h, sub_h, normalization, "full")
    if custom_sf_h is not None:
        eff_sf_h = custom_sf_h
    else:
        # Geometric-mean median-of-ratios across held-out samples (fallback to library sums)
        pos_all = np.all(raw_h > 0.0, axis=1)
        if int(pos_all.sum()) >= 10:
            log_gm = np.mean(np.log(raw_h[pos_all, :]), axis=1, keepdims=True)
            ratios = np.exp(np.median(np.log(raw_h[pos_all, :]) - log_gm, axis=0))
            eff_sf_h = ratios / math.exp(float(np.mean(np.log(ratios))))
        else:
            eff_sf_h = lib_h / math.exp(float(np.mean(np.log(lib_h))))

    pk_mask = counts_df["peak_id"].astype(str) == str(target_peak)
    if not bool(pk_mask.any()):
        return 0.0, 1.0
    pk_idx = int(np.nonzero(pk_mask.to_numpy())[0][0])
    row_cnts = raw_h[pk_idx, :]
    ca_h = float(row_cnts[mask_a].sum())
    cb_h = float(row_cnts[mask_b].sum())
    sfa_h = max(1e-9, float(eff_sf_h[mask_a].sum()))
    sfb_h = max(1e-9, float(eff_sf_h[mask_b].sum()))
    mu_a_h = (ca_h + 0.5) / sfa_h
    mu_b_h = (cb_h + 0.5) / sfb_h
    hold_lfc = math.log2(mu_a_h / mu_b_h)

    disp_map = disc_de_df.attrs.get("peak_dispersions") or {}
    med_disp = float(disc_de_df.attrs.get("median_dispersion") or 0.15)
    pk_disp = float(disp_map.get(str(target_peak), med_disp))
    # Bound peak dispersion floor by half the cohort median dispersion so 3v3 sampling luck never under-estimates noise
    eff_disp = max(pk_disp, 0.5 * med_disp, 0.02)
    df_disc = max(2.0, float(disc_de_df.attrs.get("moderated_df") or 4.0))

    var_ln = (1.0 / (ca_h + 0.5)) + (1.0 / (cb_h + 0.5)) + eff_disp * (1.0 / max(1, n_ha) + 1.0 / max(1, n_hb))
    se_lfc = math.sqrt(max(var_ln, 1e-12)) / math.log(2.0)
    t_stat = hold_lfc / max(se_lfc, 1e-9)
    hold_p = float(2.0 * sp_stats.t.sf(abs(t_stat), df=df_disc))
    return hold_lfc, hold_p


def run_chromatinloop_warm_query(
    *,
    state_dir: Path,
    meta: dict[str, Any],
    contrast: str,
    actor: str,
    out_table: str | Path,
    out_verdict: str | Path,
    hypothesis: str | None = None,
    design_override: str | None = None,
    subset: str | None = None,
    alpha_budget: float = 0.05,
    out_report: str | Path | None = None,
    t0: float = 0.0,
) -> dict[str, Any]:
    """Execute zero-network-byte differential accessibility/binding contrast on a saved ChromatinLoop state."""
    import time

    from ..engine import write_json
    from ..hooks import HypothesisLedger, partition_biological_holdout
    from ..reports import render_query_report
    from ..state import FocaloopStateStore

    sock_guard = _block_network_sockets()
    try:
        assay = str(meta.get("assay") or "atac")
        if assay == "hic":
            raise ValueError(
                "Saved 3D Hi-C ChromatinLoop state bundles store contact matrices rather than multi-sample peak counts. "
                "Provide a 1D ChromatinLoop (ATAC-seq, ChIP-seq, or CUT&RUN) state bundle with at least two groups."
            )

        counts_pq = state_dir / "peak_counts.parquet"
        hold_pq = state_dir / "peak_counts_holdout.parquet"
        meta_pq = state_dir / "sample_metadata.parquet"
        if not counts_pq.is_file() or not meta_pq.is_file():
            raise FileNotFoundError(f"Saved ChromatinLoop state is missing peak_counts.parquet or sample_metadata.parquet: {state_dir}")

        counts_df = pd.read_parquet(counts_pq)
        sample_df = pd.read_parquet(meta_pq)
        if "sample_id" not in sample_df.columns and "sample" in sample_df.columns:
            sample_df["sample_id"] = sample_df["sample"].astype(str)

        has_subset = bool(subset and subset.strip())
        sample_df = apply_sample_subset(sample_df, subset)
        fac, grp_a, grp_b = parse_chrom_contrast(contrast)
        if fac not in sample_df.columns:
            raise ValueError(f"Contrast column {fac!r} not found in sample metadata columns {list(sample_df.columns)}")
        eff_design = (design_override or "").strip() or str(meta.get("design") or f"~{fac}")
        norm_mode = str(meta.get("normalization") or (meta.get("summary") or {}).get("normalization") or "auto")

        # Determine whether contrast groups have independent biological sample holdout (>=4 biological replicates/arm)
        s_in_a = [s for s in sample_df.loc[sample_df[fac].astype(str) == grp_a, "sample_id"].astype(str) if s in counts_df.columns]
        s_in_b = [s for s in sample_df.loc[sample_df[fac].astype(str) == grp_b, "sample_id"].astype(str) if s in counts_df.columns]

        use_bio_holdout = False
        disc_sample_df = sample_df
        hold_sample_df = pd.DataFrame()
        if "holdout_role" in sample_df.columns:
            cand_disc = sample_df[sample_df["holdout_role"].astype(str) == "discovery"].copy()
            cand_hold = sample_df[sample_df["holdout_role"].astype(str) == "holdout"].copy()
            if (
                int((cand_disc[fac].astype(str) == grp_a).sum()) >= 2
                and int((cand_disc[fac].astype(str) == grp_b).sum()) >= 2
                and int((cand_hold[fac].astype(str) == grp_a).sum()) >= 1
                and int((cand_hold[fac].astype(str) == grp_b).sum()) >= 1
            ):
                use_bio_holdout = True
                disc_sample_df = cand_disc
                hold_sample_df = cand_hold

        if not use_bio_holdout and len(s_in_a) >= 4 and len(s_in_b) >= 4:
            disc_by_g, hold_by_g, h_kind = partition_biological_holdout({grp_a: s_in_a, grp_b: s_in_b})
            if h_kind == "biological_sample":
                hold_set = set(hold_by_g.get(grp_a, [])) | set(hold_by_g.get(grp_b, []))
                disc_sample_df = sample_df[~sample_df["sample_id"].astype(str).isin(hold_set)].copy()
                hold_sample_df = sample_df[sample_df["sample_id"].astype(str).isin(hold_set)].copy()
                use_bio_holdout = True

        h_raw = pd.DataFrame() if use_bio_holdout else (pd.read_parquet(hold_pq) if hold_pq.is_file() else pd.DataFrame())
        disc_input_df = counts_df
        if not use_bio_holdout and not h_raw.empty and "partition" in h_raw.columns:
            meta_cols = [c for c in ("peak_id", "chrom", "start", "end", "nearest_gene", "distance_to_tss") if c in counts_df.columns]
            disc_cand = counts_df[meta_cols].merge(
                h_raw[h_raw["partition"] == "discovery"].drop(columns=["partition"]),
                on="peak_id",
                how="inner",
            )
            if not disc_cand.empty:
                disc_input_df = disc_cand

        genes = disc_input_df["nearest_gene"].fillna("").astype(str).tolist() if "nearest_gene" in disc_input_df.columns else None
        dists = disc_input_df["distance_to_tss"].to_numpy(dtype=float).tolist() if "distance_to_tss" in disc_input_df.columns else None

        # n_cpus=1 runs in-process without spawning multiprocessing socket workers while sockets are blocked
        full_de = fit_differential_peaks(
            disc_input_df,
            disc_sample_df,
            contrast=f"{fac}:{grp_a}:{grp_b}",
            design=eff_design,
            normalization=norm_mode,
            partition="full" if use_bio_holdout else "discovery",
            prune_constant_covariates=(has_subset or use_bio_holdout) and not bool((design_override or "").strip()),
            nearest_genes=genes,
            tss_distances=dists,
            n_cpus=1,
        )
        if full_de.empty:
            raise ValueError("ChromatinLoop state contains zero consensus peaks to test.")

        diff_method = str(full_de.attrs.get("diff_method") or "PyDESeq2")
        explicit_hyp = bool(hypothesis and hypothesis.strip())
        target_row = full_de.iloc[0]
        if explicit_hyp:
            assert hypothesis is not None
            key = hypothesis.split("=", 1)[-1].strip()
            hit = full_de[full_de["peak_id"].astype(str) == key]
            if hit.empty and "nearest_gene" in full_de.columns:
                hit = full_de[full_de["nearest_gene"].astype(str).str.lower() == key.lower()]
            if hit.empty and ":" in key and "-" in key.split(":", 1)[1]:
                ch_h, sp_h = key.split(":", 1)
                sh, eh = [int(x) for x in sp_h.split("-", 1)]
                hit = full_de[(full_de["chrom"].astype(str) == ch_h) & (full_de["end"] > sh) & (full_de["start"] < eh)]
            if hit.empty:
                raise ValueError(f"Requested hypothesis {key!r} not found in ChromatinLoop consensus peaks or nearest genes.")
            target_row = hit.iloc[0]

        target_peak = str(target_row["peak_id"])
        disc_lfc = float(target_row["log2FoldChange"]) if pd.notna(target_row["log2FoldChange"]) else 0.0
        disc_p: float | None = float(target_row["pvalue"]) if pd.notna(target_row["pvalue"]) else None
        n_valid_peaks = max(1, int(full_de["pvalue"].notna().sum()))
        n_cand = 1 if explicit_hyp else n_valid_peaks

        store = FocaloopStateStore(state_dir)
        ledger = HypothesisLedger.from_store(store, alpha_budget=alpha_budget)
        qid = f"q{(ledger._query_index + 1):04d}"
        spec = f"{fac}:{grp_a}_vs_{grp_b}:peak={target_peak}"

        if diff_method == "descriptive_lfc_no_replicates" or disc_p is None:
            qv = ledger.evaluate_query(
                qid,
                actor,
                spec,
                disc_lfc,
                None,
                None,
                None,
                store=store,
                holdout_available=False,
                holdout_kind="non_inferential",
            )
        elif use_bio_holdout:
            hold_lfc, hold_p = evaluate_biological_holdout_peak(
                counts_df,
                hold_sample_df,
                target_peak=target_peak,
                contrast=f"{fac}:{grp_a}:{grp_b}",
                design=eff_design,
                normalization=norm_mode,
                disc_de_df=full_de,
            )
            qv = ledger.evaluate_query(
                qid,
                actor,
                spec,
                disc_lfc,
                disc_p,
                hold_lfc,
                hold_p,
                store=store,
                holdout_kind="biological_sample",
                n_candidates_selected_from=n_cand,
            )
        else:
            hold_lfc = 0.0
            hold_p = 1.0
            hold_avail = False
            if not h_raw.empty and "partition" in h_raw.columns:
                hold_part = counts_df[["peak_id", "chrom", "start", "end"]].merge(
                    h_raw[h_raw["partition"] == "holdout"].drop(columns=["partition"]),
                    on="peak_id",
                    how="inner",
                )
                if not hold_part.empty:
                    h_de = fit_differential_peaks(
                        hold_part,
                        disc_sample_df,
                        contrast=f"{fac}:{grp_a}:{grp_b}",
                        design=eff_design,
                        normalization=norm_mode,
                        partition="holdout",
                        prune_constant_covariates=has_subset and not bool((design_override or "").strip()),
                        n_cpus=1,
                    )
                    hr = h_de[h_de["peak_id"] == target_peak]
                    if not hr.empty and pd.notna(hr["pvalue"].iloc[0]):
                        hv_lfc = hr["log2FoldChange"].iloc[0]
                        hv_p = hr["pvalue"].iloc[0]
                        hold_lfc = float(hv_lfc) if pd.notna(hv_lfc) else 0.0
                        hold_p = float(hv_p)
                        hold_avail = True

            qv = ledger.evaluate_query(
                qid,
                actor,
                spec,
                disc_lfc,
                disc_p,
                hold_lfc if hold_avail else None,
                hold_p if hold_avail else None,
                store=store,
                holdout_available=hold_avail,
                holdout_kind="technical_split",
                n_candidates_selected_from=n_cand,
            )

        Path(out_table).parent.mkdir(parents=True, exist_ok=True)
        full_de.to_csv(out_table, sep="\t", index=False, float_format="%.6g")

        n_dar = int((full_de["padj"].fillna(1.0) < 0.05).sum())
        wall_s = round(time.time() - (t0 or time.time()), 3)
        p_disp = f"p={disc_p:.2e}" if disc_p is not None else "descriptive LFC only"
        out_doc = {
            "tool": "focaloop",
            "command": "query",
            "engine": "chromatinloop",
            "assay": assay,
            "mode": "contrast",
            "diff_method": diff_method,
            "size_factor_mode": str(full_de.attrs.get("size_factor_mode") or "auto"),
            "holdout_kind": qv.holdout_kind,
            "contrast": {"field": fac, "a": grp_a, "b": grp_b, "design": eff_design},
            "new_bytes": 0,
            "network_sockets_blocked": True,
            "wall_seconds": wall_s,
            "n_peaks": len(full_de),
            "n_dar_fdr05": n_dar,
            "top_peak": target_peak,
            "verdict": qv.__dict__,
            "wealth_after": qv.alpha_wealth_after,
            "alpha_spent": qv.alpha_allocated,
            "headline_metric": (
                f"Descriptive log2FC ({len(full_de):,} peaks, <2 replicates/arm)"
                if diff_method == "descriptive_lfc_no_replicates"
                else f"{n_dar:,} DARs ({diff_method} FDR < 0.05)"
            ),
            "headline_detail": f"Top: {target_peak} (log2FC={disc_lfc:.2f}, {p_disp})",
        }
        write_json(out_verdict, out_doc)
        if out_report:
            render_query_report(
                out_report,
                engine="ChromatinLoop",
                contrast_str=f"{fac}: {grp_a} vs {grp_b}",
                verdict=out_doc,
                table_df=full_de,
            )
        return out_doc
    finally:
        _restore_network_sockets(sock_guard)
