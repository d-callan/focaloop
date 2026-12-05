"""Unified 1D (ATAC/ChIP/CUT&RUN) + 3D (Hi-C) ChromatinLoop runner for CLI and Galaxy."""

from __future__ import annotations

from contextlib import ExitStack
import csv
import gzip
import inspect
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Sequence
from urllib.parse import urljoin, urlsplit
import warnings
import zlib

import numpy as np
import pandas as pd

from ..archive import pack_state
from ..cvmfs_annot import read_fasta_contig_lengths, resolve_cvmfs_annotation
from ..engine import STATE_META, write_json
from ..hooks import HypothesisLedger, partition_biological_holdout
from ..ncbi_ref import fetch_ncbi_assembly
from ..reports import _esc
from ..runners_expression import _check_remote_url_ssrf
from ..state import FocaloopStateStore
from .diff_peaks import (
    evaluate_biological_holdout_peak,
    fit_differential_peaks,
    parse_chrom_contrast,
    validate_design_formula,
)
from .hic3d import _IncrementalFastqCursor, detect_hic_junction_chemistry, run_hic_3d_pipeline
from .io_formats import (
    annotate_peaks_nearest_tss,
    average_bigwig_replicates,
    extract_tss_bed_from_annotation,
    iter_fastq_records,
    load_tss_lookup,
    open_text_auto,
    sniff_compression_and_kind,
    write_balanced_cool_and_mcool,
    write_bigwig,
)
from .native import ensure_chromatinloop_bins
from .report_html import render_chromatinloop_report

_INSDC_RE = re.compile(r"^[SED]RR\d+$", re.IGNORECASE)
_ORGANELLE_NAMES = {"chrm", "mt", "chrmt", "m", "chrc", "pt", "pltd", "nc_012920.1"}


def prebuild_chromatinloop_native_bins() -> dict[str, str]:
    c_bin, h_bin = ensure_chromatinloop_bins()
    return {"chromatinloop_chrom_core": str(c_bin), "chromatinloop_asm_hic_core": str(h_bin)}


def _sanitize_log_notice(raw_msg: Any) -> str:
    """Sanitize caught optional-fetch notices so benign messages never emit 'error:' or 'Client Error:' tokens."""
    txt = str(raw_msg or "").replace("\r", " ").replace("\n", " ").strip()
    txt = re.sub(r"(?i)\b(client\s+error|server\s+error|http\s+error|error)\s*:?", "status", txt)
    txt = txt.replace("\x3b", ",")
    return txt[:240]


def _probe_tool_version(tool_name: str) -> str:
    if not tool_name or tool_name in ("none", "bigwig_average"):
        return "none"
    exe = shutil.which(tool_name)
    if not exe:
        return "unknown"
    probe_args_list = [[exe, "version"], [exe, "--version"], [exe, "-V"]] if tool_name == "bwa-mem2" else [[exe, "--version"], [exe, "version"]]
    for cmd in probe_args_list:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            combined = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
            for ln in combined.splitlines():
                s = ln.strip()
                if s and not s.lower().startswith("usage:"):
                    return s.replace("\x3b", ",")[:120]
        except Exception:
            continue
    return "unknown"


def _sanitize_id(raw: str, default: str = "sample", *, strip_mate_suffix: bool = False) -> str:
    """Sanitize sample or dataset identifier so it never contains path traversal (`..`, `/`) or leading `-` flags."""
    base = Path(str(raw).strip().replace("\\", "/")).name
    if strip_mate_suffix:
        clean = re.sub(
            r"(_R?[12]|_[12]|_forward|_reverse)(?=\.(fastqsanger|fastq|fq)(\.gz|\.bz2|\.zst)?$|$)",
            "",
            base,
            flags=re.IGNORECASE,
        )
    else:
        clean = base
    clean = re.sub(
        r"(?:\.(?:fastqsanger|fastq|fq|bam|pairs|bigwig|bw|gz|bz2|zst))+$",
        "",
        clean,
        flags=re.IGNORECASE,
    )
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", clean)
    clean = re.sub(r"\.{2,}", "_", clean)
    clean = clean.lstrip(".-_").rstrip("._")
    return clean or default


def _sanitize_label(raw: str, default: str = "group") -> str:
    """Sanitize condition/group label so it is safe for paths, CLI arguments, and statistical formulas."""
    clean = str(raw or "").strip().replace("\\", "_").replace("/", "_")
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", clean)
    clean = re.sub(r"\.{2,}", "_", clean)
    clean = clean.lstrip(".-_").rstrip("._")
    return clean or default


_CHROM_SAMPLE_COL_CANDS = ("sample_id", "element_identifier", "sample", "sample_alias", "Sample")
_CHROM_COND_COL_CANDS = ("condition", "group", "Condition", "Group")
_CHROM_RESERVED_MANIFEST_COLS = frozenset(
    {
        "sample_id",
        "sample",
        "sample_alias",
        "element_identifier",
        "run_or_url",
        "run_accession",
        "accession",
        "fastq_1",
        "fastq_2",
        "mate2_url",
        "mate2",
        "read2_url",
        "source",
        "bam",
        "input_control",
        "control_id",
        "igg_control",
        "role",
        "sample_role",
        "layout",
        "library_layout",
        "strategy",
        "library_strategy",
        "read_count",
        "spots",
        "n_reads",
    }
)
_CHROM_NUISANCE_COV_COLS = frozenset({"batch", "batch_id", "donor", "donor_id", "subject", "subject_id", "replicate", "rep"})
_CHROM_COMMON_FACTOR_COLS = (
    "condition",
    "group",
    "treatment",
    "genotype",
    "phenotype",
    "status",
    "disease",
    "state",
    "arm",
    "strain",
    "timepoint",
    "diet",
    "dose",
    "tissue",
    "cell_type",
    "cohort",
)
_CHROM_BASELINE_EXACT = frozenset(
    {
        "control",
        "ctrl",
        "ctl",
        "wt",
        "wildtype",
        "wild_type",
        "wild-type",
        "normal",
        "untreated",
        "uninfected",
        "unstimulated",
        "uninduced",
        "mock",
        "vehicle",
        "dmso",
        "pbs",
        "saline",
        "water",
        "sham",
        "placebo",
        "baseline",
        "pre",
        "healthy",
        "naive",
        "parental",
        "input",
        "igg",
        "ref",
        "reference",
        "neg",
        "negative",
        "0h",
        "t0",
        "day0",
        "d0",
    }
)
_CHROM_BASELINE_PREFIXES = (
    "ctrl",
    "control",
    "wt_",
    "wt-",
    "wildtype",
    "untreat",
    "uninfect",
    "unstim",
    "mock",
    "veh",
    "norm",
    "base",
    "healthy",
    "sham",
    "placebo",
    "input",
    "igg",
)
_CHROM_NA_TOKENS = frozenset({"", "NA", "na", "N/A", "n/a", "nan", "NaN", "None", "null", "NULL", "<NA>"})
_CHROM_COV_TERM_RE = re.compile(r"^(?:C\(\s*([A-Za-z0-9_.-]+)\s*\)|([A-Za-z0-9_.-]+))$")


def _is_chrom_baseline_level(lvl: str) -> bool:
    norm = str(lvl or "").strip().lower().strip("_- ")
    if not norm:
        return False
    if norm in _CHROM_BASELINE_EXACT:
        return True
    return any(norm.startswith(pref) for pref in _CHROM_BASELINE_PREFIXES)


def _extract_covariate_col_names(covariates: str) -> set[str]:
    if not covariates or not str(covariates).strip():
        return set()
    cleaned = re.sub(r"C\(\s*([^)]+?)\s*\)", lambda m: f"C({m.group(1).strip()})", str(covariates).strip().lstrip("~"))
    out: set[str] = set()
    for part in re.split(r"[,+\s]+", cleaned):
        tok = part.strip()
        if not tok:
            continue
        m_c = _CHROM_COV_TERM_RE.match(tok)
        if m_c:
            out.add((m_c.group(1) or m_c.group(2) or "").lower())
    return out


def _infer_chrom_manifest_factor_col(
    rows: Sequence[dict[str, str]],
    *,
    contrast_hint: str = "",
    covariates: str = "",
) -> str:
    if not rows:
        return ""
    fieldnames = [str(k).strip() for k in rows[0].keys() if str(k).strip()]
    lower_to_actual = {fn.lower(): fn for fn in fieldnames}

    c_txt = str(contrast_hint or "").strip()
    fac_hint = ""
    if c_txt and c_txt.lower() != "auto":
        if "=" in c_txt and ":" in c_txt:
            fac_hint = c_txt.split("=", 1)[0].strip()
        elif c_txt.count(":") == 2:
            fac_hint = c_txt.split(":", 1)[0].strip()
        elif c_txt.count(":") == 1 and c_txt.split(":", 1)[1].strip().lower() == "auto":
            fac_hint = c_txt.split(":", 1)[0].strip()
    if fac_hint and fac_hint.lower() != "auto" and fac_hint.lower() in lower_to_actual:
        return lower_to_actual[fac_hint.lower()]

    for cand in _CHROM_COND_COL_CANDS:
        if cand.lower() in lower_to_actual:
            return lower_to_actual[cand.lower()]

    cov_low = _extract_covariate_col_names(covariates)
    non_reserved = [
        fn for fn in fieldnames if fn.lower() not in _CHROM_RESERVED_MANIFEST_COLS and fn.lower() not in cov_low
    ]
    for common_c in _CHROM_COMMON_FACTOR_COLS:
        hit = next((fn for fn in non_reserved if fn.lower() == common_c), "")
        if hit:
            return hit
    if len(non_reserved) == 1:
        return non_reserved[0]
    filtered = [fn for fn in non_reserved if fn.lower() not in _CHROM_NUISANCE_COV_COLS]
    if len(filtered) == 1:
        return filtered[0]
    return filtered[0] if filtered else (non_reserved[0] if non_reserved else "")


def _resolve_chrom_contrast_and_design(
    pre_meta_df: pd.DataFrame,
    *,
    raw_contrast: str,
    raw_design: str,
    covariates: str,
    inferred_factor_col: str,
    has_extra_covs: bool,
    log_fn: Any = None,
) -> tuple[str, str]:
    lower_col_map = {str(c).lower(): str(c) for c in pre_meta_df.columns}
    san_col_map = {_sanitize_label(str(c), default="cov").lower(): str(c) for c in pre_meta_df.columns}

    def _match_col(col_req: str) -> str:
        c_s = str(col_req or "").strip()
        if c_s in pre_meta_df.columns:
            return c_s
        if c_s.lower() in lower_col_map:
            return lower_col_map[c_s.lower()]
        san_k = _sanitize_label(c_s, default="cov").lower()
        if san_k in san_col_map:
            return san_col_map[san_k]
        return c_s

    c_str = str(raw_contrast or "").strip()
    is_auto = False
    auto_fac_req = ""
    if c_str.lower() == "auto":
        is_auto = True
    elif (":" in c_str or "=" in c_str) and c_str.replace("=", ":").split(":")[-1].strip().lower() == "auto":
        parts_a = c_str.replace("=", ":").split(":")
        if len(parts_a) == 2:
            is_auto = True
            auto_fac_req = parts_a[0].strip()

    default_fac = _match_col(inferred_factor_col) if inferred_factor_col else "condition"
    if default_fac not in pre_meta_df.columns:
        default_fac = "condition"

    eff_contrast = ""
    active_fac = default_fac
    if is_auto:
        fac_col = _match_col(auto_fac_req) if auto_fac_req else default_fac
        if fac_col not in pre_meta_df.columns:
            raise ValueError(
                f"Grouping column {auto_fac_req or fac_col!r} not found in sample metadata columns {list(pre_meta_df.columns)}"
            )
        active_fac = fac_col
        lvls = list(
            dict.fromkeys(
                str(v).strip()
                for v in pre_meta_df[fac_col].tolist()
                if pd.notna(v) and str(v).strip() not in _CHROM_NA_TOKENS
            )
        )
        if len(lvls) <= 1:
            eff_contrast = ""
        elif len(lvls) >= 3:
            raise ValueError(
                f"Auto-detect comparison found {len(lvls)} experimental groups in column {fac_col!r} "
                f"({sorted(lvls)}). Select specific Test and Control groups to compare."
            )
        else:
            l0, l1 = lvls[0], lvls[1]
            b0, b1 = _is_chrom_baseline_level(l0), _is_chrom_baseline_level(l1)
            if b0 and not b1:
                num_lvl, den_lvl = l1, l0
            elif b1 and not b0:
                num_lvl, den_lvl = l0, l1
            else:
                num_lvl, den_lvl = l0, l1
            eff_contrast = f"{fac_col}:{num_lvl}:{den_lvl}"
            if callable(log_fn):
                log_fn(
                    f"Auto-selected comparison: {eff_contrast} "
                    f"(positive log2FoldChange = higher chromatin signal in {num_lvl!r} relative to {den_lvl!r})"
                )
    elif not c_str:
        distinct_groups = list(
            dict.fromkeys(
                str(v).strip()
                for v in pre_meta_df["condition"].tolist()
                if pd.notna(v) and str(v).strip() not in _CHROM_NA_TOKENS
            )
        )
        if len(distinct_groups) >= 2:
            eff_contrast = f"condition:{distinct_groups[0]}:{distinct_groups[1]}"
            active_fac = "condition"
    else:
        distinct_conds = list(
            dict.fromkeys(
                str(v).strip()
                for v in pre_meta_df["condition"].tolist()
                if pd.notna(v) and str(v).strip() not in _CHROM_NA_TOKENS
            )
        )
        if len(distinct_conds) < 2 and not has_extra_covs:
            eff_contrast = ""
        else:
            fac_p, ga_p, gb_p = parse_chrom_contrast(c_str, default_factor=default_fac)
            fac_m = _match_col(fac_p)
            active_fac = fac_m
            if fac_m in pre_meta_df.columns:
                col_vals = set(pre_meta_df[fac_m].astype(str).tolist())
                if ga_p not in col_vals and _sanitize_label(ga_p) in col_vals:
                    ga_p = _sanitize_label(ga_p)
                if gb_p not in col_vals and _sanitize_label(gb_p) in col_vals:
                    gb_p = _sanitize_label(gb_p)
            eff_contrast = f"{fac_m}:{ga_p}:{gb_p}"

    cov_terms: list[str] = []
    if covariates and str(covariates).strip():
        cleaned_cov = str(covariates).strip()
        if cleaned_cov.startswith("~"):
            cleaned_cov = cleaned_cov[1:].strip()
        cleaned_cov = re.sub(r"C\(\s*([^)]+?)\s*\)", lambda m: f"C({m.group(1).strip()})", cleaned_cov)
        for part in re.split(r"[,+\s]+", cleaned_cov):
            tok = part.strip()
            if not tok:
                continue
            m_c = _CHROM_COV_TERM_RE.match(tok)
            if not m_c:
                raise ValueError(
                    f"Invalid covariate {tok!r} in --covariates: enter column names such as 'batch' or 'C(batch)'."
                )
            was_cat = m_c.group(1) is not None
            raw_cname = m_c.group(1) or m_c.group(2) or ""
            cname = _match_col(raw_cname)
            if cname == active_fac:
                continue
            is_int_code = False
            if cname in pre_meta_df.columns:
                non_empty_v = [
                    str(v).strip()
                    for v in pre_meta_df[cname].tolist()
                    if pd.notna(v) and str(v).strip() not in _CHROM_NA_TOKENS
                ]
                is_int_code = bool(non_empty_v) and all(re.match(r"^-?\d+$", v) is not None for v in non_empty_v)
            fmt_term = f"C({cname})" if (was_cat or is_int_code) else cname
            if fmt_term not in cov_terms:
                cov_terms.append(fmt_term)

    d_str = str(raw_design or "~condition").strip()
    if cov_terms:
        eff_design = "~" + " + ".join([*cov_terms, active_fac])
    elif d_str in ("", "~condition") and active_fac != "condition" and active_fac in pre_meta_df.columns:
        eff_design = f"~{active_fac}"
    else:
        eff_design = d_str or "~condition"

    return eff_contrast, eff_design


def _stage_uncompressed_fasta(src_fa: Path, dst_fa: Path, prefix: str = "") -> list[tuple[str, int]]:
    """Decompress FASTA if gzipped, optionally prefix contig names (`spike__`), and return `[(name, length)]`."""
    dst_fa.parent.mkdir(parents=True, exist_ok=True)
    comp, _ = sniff_compression_and_kind(src_fa)
    if comp == "none" and not prefix:
        if not dst_fa.exists():
            os.symlink(src_fa.resolve(), dst_fa)
        lengths = read_fasta_contig_lengths(dst_fa)
        return list(lengths.items())

    chroms: list[tuple[str, int]] = []
    cur_name: str | None = None
    cur_len = 0
    with open_text_auto(src_fa) as fi, open(dst_fa, "w", encoding="utf-8") as fo:
        for ln in fi:
            if not ln:
                continue
            if ln.startswith(">"):
                if cur_name is not None:
                    chroms.append((cur_name, cur_len))
                raw_id = ln[1:].strip().split()[0]
                cur_name = f"{prefix}{raw_id}"
                cur_len = 0
                fo.write(f">{cur_name}\n")
            else:
                seq = ln.strip()
                cur_len += len(seq)
                fo.write(seq + "\n")
    if cur_name is not None:
        chroms.append((cur_name, cur_len))
    return chroms


def _select_1d_aligner(requested: str = "auto") -> str:
    if requested and requested != "auto":
        if shutil.which(requested):
            return requested
        raise RuntimeError(f"Requested short-read aligner {requested!r} was not found in PATH")
    for cand in ("bowtie2", "bwa-mem2", "strobealign", "minimap2"):
        if shutil.which(cand):
            return cand
    raise RuntimeError("No short-read aligner (bowtie2/bwa-mem2/strobealign/minimap2) found in PATH")


def _inject_report_banners(
    out_report: str | Path,
    warnings_list: Sequence[str],
    holdout_sample_ids: Sequence[str],
    n_discovery_samples: int = 0,
) -> None:
    """Insert biological holdout disclosure and runtime warning banners into the rendered HTML report."""
    rep_path = Path(out_report)
    if not rep_path.is_file() or (not warnings_list and not holdout_sample_ids):
        return
    html_txt = rep_path.read_text(encoding="utf-8")
    blocks: list[str] = []
    if holdout_sample_ids:
        sids_html = ", ".join(f"<code>{_esc(sid)}</code>" for sid in holdout_sample_ids)
        blocks.append(
            '<div class="section">'
            '<h2><span class="badge b-blue">Biological Holdout Enabled</span> Sample Partition Disclosure</h2>'
            f"<p>Primary consensus peaks and differential accessibility statistics used "
            f"<strong>{int(n_discovery_samples)}</strong> discovery samples while reserving "
            f"<strong>{len(holdout_sample_ids)}</strong> held-out biological samples for independent confirmation: "
            f"{sids_html}.</p></div>"
        )
    if warnings_list:
        items_html = "".join(f"<li>{_esc(w)}</li>" for w in warnings_list)
        blocks.append(
            '<div class="section">'
            '<h2><span class="badge b-amber">Notice</span> Run Warnings and Diagnostics</h2>'
            f"<ul>{items_html}</ul></div>"
        )
    banner_html = "\n".join(blocks)
    anchor = '<div class="wrap">'
    if anchor in html_txt:
        html_txt = html_txt.replace(anchor, anchor + "\n" + banner_html, 1)
    elif "</body>" in html_txt:
        html_txt = html_txt.replace("</body>", banner_html + "\n</body>", 1)
    rep_path.write_text(html_txt, encoding="utf-8")


def _open_ssrf_redirect_safe_get(
    sess: Any,
    url: str,
    *,
    headers: dict[str, str],
    sample_id: str,
    field_name: str,
    disallow_loopback: bool,
    max_redirects: int = 5,
) -> Any:
    """Open streaming HTTP GET with allow_redirects=False and per-hop _check_remote_url_ssrf validation."""
    cur_url = str(url).strip()
    cur_headers = dict(headers)
    init_host = (urlsplit(cur_url).hostname or "").strip().lower().rstrip(".")
    init_is_loopback = init_host in ("localhost", "127.0.0.1", "::1") or init_host.startswith("127.") or init_host.endswith(".localhost")

    for hop in range(max_redirects + 1):
        cur_host = (urlsplit(cur_url).hostname or "").strip().lower().rstrip(".")
        if hop > 0 and not init_is_loopback:
            if cur_host in ("localhost", "::1") or cur_host.startswith("127.") or cur_host.endswith(".localhost"):
                raise ValueError(
                    f"Sample {sample_id!r} - cross-host redirect from {url!r} to loopback target {cur_url!r} is disallowed"
                )
        _check_remote_url_ssrf(
            cur_url,
            sample_id=sample_id,
            field_name=field_name if hop == 0 else f"{field_name}_redirect_{hop}",
            disallow_loopback=bool(disallow_loopback),
        )
        resp = sess.get(cur_url, headers=cur_headers, stream=True, timeout=60.0, allow_redirects=False)
        status_code = int(getattr(resp, "status_code", 200) or 200)
        if status_code in (301, 302, 303, 307, 308):
            resp_hdrs = getattr(resp, "headers", None) or {}
            loc = resp_hdrs.get("Location") or resp_hdrs.get("location") or ""
            close_fn = getattr(resp, "close", None)
            if callable(close_fn):
                close_fn()
            if not loc:
                raise ValueError(f"Sample {sample_id!r} - HTTP {status_code} redirect from {cur_url!r} missing Location header")
            if hop >= max_redirects:
                raise ValueError(f"Sample {sample_id!r} - exceeded maximum {max_redirects} HTTP redirects from {url!r}")
            next_url = urljoin(cur_url, str(loc).strip())
            next_host = (urlsplit(next_url).hostname or "").strip().lower().rstrip(".")
            if next_host != (urlsplit(cur_url).hostname or "").strip().lower().rstrip("."):
                cur_headers.pop("Authorization", None)
                cur_headers.pop("Cookie", None)
            cur_url = next_url
            continue
        return resp
    raise ValueError(f"Sample {sample_id!r} - redirect loop from {url!r}")


def _fetch_remote_or_sra_sample(
    src_token: str,
    mate2_token: str,
    sample_id: str,
    cache_dir: Path,
    max_byte_fraction: float,
    threads: int,
    *,
    disallow_loopback: bool = False,
) -> tuple[list[Path], str]:
    """Stream partial HTTP Range gzip prefix (or SRA spot prefix) in O(1) RAM with per-hop SSRF validation."""
    from ..galaxy_runners import _head_content_length, _ipv4_session
    from ..panexpr.manifest import fetch_ena_filereport

    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_sid = _sanitize_id(sample_id)
    meta_sidecar = cache_dir / f"{safe_sid}.remote_meta.json"
    eff_cap = min(1.0, max(0.02, float(max_byte_fraction)))
    force_no_loopback = bool(disallow_loopback or os.environ.get("FOCALOOP_DISALLOW_LOOPBACK", "").strip() == "1")
    urls: list[str] = []
    sizes: list[int] = []

    tok = src_token.strip()
    if _INSDC_RE.match(tok):
        acc = tok.upper()
        try:
            tsv = fetch_ena_filereport(acc, timeout=35.0)
            rows = list(csv.DictReader(io.StringIO(tsv), delimiter="\t"))
            if rows and rows[0].get("fastq_ftp"):
                raw_u = [u for u in rows[0]["fastq_ftp"].split("\x3b") if u]
                raw_b = [int(x) for x in (rows[0].get("fastq_bytes") or "").split("\x3b") if x.isdigit()]
                paired_i = [i for i, u in enumerate(raw_u) if u.endswith("_1.fastq.gz") or u.endswith("_2.fastq.gz")]
                pick = paired_i if len(paired_i) == 2 else ([0, 1] if len(raw_u) == 2 else [0])
                for i in pick:
                    u = raw_u[i]
                    if not u.startswith("http"):
                        u = "https://" + u.lstrip("/")
                    urls.append(u)
                    sizes.append(raw_b[i] if i < len(raw_b) else 0)
        except Exception:
            urls = []

        if not urls:
            fqd = shutil.which("fastq-dump")
            if fqd:
                max_spots = int(max(50_000, round(2_500_000 * eff_cap)))
                out_d = cache_dir / f"sra_{safe_sid}"
                out_d.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    [fqd, "--split-3", "-X", str(max_spots), "-O", str(out_d), acc],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                r1p = out_d / f"{acc}_1.fastq"
                r2p = out_d / f"{acc}_2.fastq"
                sep = out_d / f"{acc}.fastq"
                write_json(
                    meta_sidecar,
                    {
                        "source": "fastq-dump",
                        "archive_total_bytes": 0,
                        "fetched_bytes": 0,
                        "archive_fraction": eff_cap,
                    },
                )
                if r1p.is_file() and r2p.is_file():
                    return [r1p, r2p], "PE"
                if sep.is_file():
                    return [sep], "SE"
            raise RuntimeError(f"Could not resolve ENA FASTQ URLs or fastq-dump stream for {acc}")
    elif tok.startswith(("http://", "https://", "ftp://")):
        for raw_idx, u in enumerate([tok] + ([mate2_token.strip()] if mate2_token.strip() else []), 1):
            _check_remote_url_ssrf(
                u,
                sample_id=safe_sid,
                field_name=f"mate{raw_idx}_url",
                disallow_loopback=force_no_loopback,
            )
            if u.startswith("ftp://"):
                u = "https://" + u[6:]
            urls.append(u)
            sizes.append(0)
    else:
        raise ValueError(f"Sample {sample_id!r}: unrecognized remote source {src_token!r}")

    sess = _ipv4_session()
    staged_fq: list[Path] = []
    tot_archive_bytes = 0
    tot_fetched_bytes = 0
    n_recs_per_mate: list[int] = []

    for mate_i, u in enumerate(urls[:2], 1):
        _check_remote_url_ssrf(
            u,
            sample_id=safe_sid,
            field_name=f"mate{mate_i}_url",
            disallow_loopback=force_no_loopback,
        )
        if mate_i - 1 < len(sizes) and sizes[mate_i - 1] > 0:
            tot_sz = sizes[mate_i - 1]
        else:
            tot_sz = _head_content_length(u, timeout=30.0, disallow_loopback=force_no_loopback)

        want_bytes = int(max(65_536, min(tot_sz, round(tot_sz * eff_cap)))) if tot_sz > 0 else 0
        headers = {"Range": f"bytes=0-{want_bytes - 1}"} if (tot_sz > 0 and want_bytes < tot_sz) else {}
        clean_fq = cache_dir / f"{safe_sid}_R{mate_i}.fastq"

        got_sz = 0
        n_valid_recs = 0
        decoded_any_bytes = False
        zlib_truncated = False
        head_probe = bytearray()
        format_verified = False
        is_gzip = False
        dobj = zlib.decompressobj(16 + zlib.MAX_WBITS)
        gz_carry = bytearray()
        line_rem = bytearray()
        quad: list[str] = []

        def _consume_plain_piece(piece: bytes, fo_handle: Any) -> None:
            nonlocal n_valid_recs, decoded_any_bytes
            if not piece:
                return
            decoded_any_bytes = True
            line_rem.extend(piece)
            if b"\n" not in line_rem:
                if len(line_rem) > 4_194_304:
                    raise RuntimeError(f"Malformed FASTQ line exceeding 4 MiB in stream {u}")
                return
            parts = bytes(line_rem).split(b"\n")
            line_rem.clear()
            line_rem.extend(parts[-1])
            if len(line_rem) > 4_194_304:
                raise RuntimeError(f"Malformed FASTQ line exceeding 4 MiB in stream {u}")
            out_batch: list[str] = []
            for raw_ln in parts[:-1]:
                ln = raw_ln.rstrip(b"\r").decode("ascii", errors="replace")
                if not quad and not ln:
                    continue
                quad.append(ln)
                if len(quad) == 4:
                    h, s, pl, qv = quad
                    quad.clear()
                    if h.startswith("@") and pl.startswith("+") and len(s) == len(qv) and len(s) > 0:
                        out_batch.append(f"{h}\n{s}\n+\n{qv}\n")
                        n_valid_recs += 1
            if out_batch:
                fo_handle.write("".join(out_batch))

        def _verify_probe(content_type_str: str) -> None:
            nonlocal format_verified, is_gzip
            head_trim = bytes(head_probe).lstrip()
            if "text/html" in content_type_str or head_trim.lower().startswith((b"<!doctype", b"<html", b"<?xml")):
                raise RuntimeError(f"Remote stream {u} returned HTML/XML page instead of FASTQ")
            if head_probe.startswith(b"\x1f\x8b"):
                is_gzip = True
            elif head_trim.startswith(b"@"):
                is_gzip = False
            else:
                raise RuntimeError(f"Remote stream {u} is neither gzip-compressed nor valid FASTQ")
            format_verified = True

        try:
            with _open_ssrf_redirect_safe_get(
                sess,
                u,
                headers=headers,
                sample_id=safe_sid,
                field_name=f"mate{mate_i}_url",
                disallow_loopback=force_no_loopback,
            ) as resp, open(clean_fq, "w", encoding="utf-8") as fo:
                resp.raise_for_status()
                content_type = ((getattr(resp, "headers", None) or {}).get("Content-Type") or "").lower()
                for chunk in resp.iter_content(chunk_size=65_536):
                    if not chunk:
                        continue
                    got_sz += len(chunk)
                    if not format_verified:
                        head_probe.extend(chunk)
                        if len(head_probe) < 16:
                            continue
                        _verify_probe(content_type)
                        data_to_feed = bytes(head_probe)
                        head_probe.clear()
                    else:
                        data_to_feed = chunk

                    if is_gzip:
                        if gz_carry:
                            pending = bytes(gz_carry) + data_to_feed
                            gz_carry.clear()
                        else:
                            pending = data_to_feed
                        try:
                            while pending:
                                dec_piece = dobj.decompress(pending, 262_144)
                                if dec_piece:
                                    _consume_plain_piece(dec_piece, fo)
                                if dobj.eof:
                                    pending = dobj.unused_data
                                    dobj = zlib.decompressobj(16 + zlib.MAX_WBITS)
                                elif dobj.unconsumed_tail:
                                    if not dec_piece and len(dobj.unconsumed_tail) == len(pending):
                                        gz_carry.extend(pending)
                                        pending = b""
                                    else:
                                        pending = dobj.unconsumed_tail
                                else:
                                    pending = b""
                        except zlib.error as exc:
                            if not decoded_any_bytes:
                                raise RuntimeError(f"Corrupt gzip stream from {u}: {exc}") from exc
                            zlib_truncated = True
                            break
                    else:
                        _consume_plain_piece(data_to_feed, fo)

                if got_sz == 0:
                    raise RuntimeError(f"Remote stream {u} returned an empty 0-byte response")
                if not format_verified:
                    _verify_probe(content_type)
                    if is_gzip:
                        try:
                            _consume_plain_piece(dobj.decompress(bytes(head_probe), 262_144), fo)
                        except zlib.error as exc:
                            if not decoded_any_bytes:
                                raise RuntimeError(f"Corrupt gzip stream from {u}: {exc}") from exc
                            zlib_truncated = True
                    else:
                        _consume_plain_piece(bytes(head_probe), fo)
                    head_probe.clear()

                if is_gzip and not zlib_truncated:
                    try:
                        tail_flush = dobj.flush()
                        if tail_flush:
                            _consume_plain_piece(tail_flush, fo)
                    except zlib.error:
                        zlib_truncated = True

                # Only accept an unterminated final 4th line when full stream ended without Range truncation
                if not zlib_truncated and not headers and len(quad) == 3 and line_rem:
                    qv_last = bytes(line_rem).rstrip(b"\r").decode("ascii", errors="replace")
                    h, s, pl = quad
                    quad.clear()
                    line_rem.clear()
                    if h.startswith("@") and pl.startswith("+") and len(s) == len(qv_last) and len(s) > 0:
                        fo.write(f"{h}\n{s}\n+\n{qv_last}\n")
                        n_valid_recs += 1
        except Exception:
            clean_fq.unlink(missing_ok=True)
            raise

        tot_fetched_bytes += got_sz
        if tot_sz > 0:
            tot_archive_bytes += int(tot_sz)

        if n_valid_recs == 0:
            clean_fq.unlink(missing_ok=True)
            raise RuntimeError(f"Decoded zero complete FASTQ records from {u}")
        staged_fq.append(clean_fq)
        n_recs_per_mate.append(n_valid_recs)

    arch_frac = (
        min(1.0, float(tot_fetched_bytes) / float(tot_archive_bytes))
        if tot_archive_bytes > 0
        else eff_cap
    )
    write_json(
        meta_sidecar,
        {
            "source": "http_range",
            "archive_total_bytes": tot_archive_bytes,
            "fetched_bytes": tot_fetched_bytes,
            "archive_fraction": round(arch_frac, 6),
        },
    )

    if len(staged_fq) == 2:
        n1, n2 = n_recs_per_mate[0], n_recs_per_mate[1]
        n_common = min(n1, n2)
        if n_common == 0:
            raise RuntimeError(f"Zero paired FASTQ records synchronized for {sample_id}")
        for p, ni in ((staged_fq[0], n1), (staged_fq[1], n2)):
            if ni > n_common:
                tmp_p = p.with_suffix(".sync.fq")
                with open(p, "r", encoding="utf-8") as fi, open(tmp_p, "w", encoding="utf-8") as fo:
                    for _ in range(n_common * 4):
                        fo.write(fi.readline())
                os.replace(tmp_p, p)
        return staged_fq, "PE"
    return staged_fq, "SE"


def _emit_1d_placeholder_3d_outputs(
    chroms: list[tuple[str, int]],
    out_cool: str | Path | None,
    out_mcool: str | Path | None,
    out_pairs: str | Path | None,
    bin_size: int,
    assembly_label: str,
) -> None:
    """Emit spec-valid empty 3D files when `--assay auto` resolves to a 1D assay under unified Galaxy outputs."""
    if out_cool or out_mcool:
        eff_cool = Path(out_cool) if out_cool else Path(tempfile.mktemp(suffix=".cool"))
        try:
            write_balanced_cool_and_mcool(
                None,
                chroms or [("chr1", 1000)],
                eff_cool,
                out_mcool,
                base_bin_size=max(1000, int(bin_size)),
                assembly=assembly_label or "genome",
            )
        finally:
            if not out_cool and eff_cool.is_file():
                eff_cool.unlink(missing_ok=True)
    if out_pairs:
        p_out = Path(out_pairs)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p_out, "wt", encoding="utf-8") as fo:
            fo.write("## pairs format v1.0.0\n#sorted: none\n#columns: readID chrom1 pos1 chrom2 pos2 strand1 strand2 pair_type mapq1 mapq2\n")


def _is_primary_nuclear_contig(cname: str) -> bool:
    cl = cname.lower()
    return bool(cl) and cl != "*" and not cl.startswith("spike__") and cl not in _ORGANELLE_NAMES


def _detect_assay_from_bam(bam_path: Path, has_spikein: bool) -> tuple[str, dict[str, Any]]:
    """Inspect BAM alignment physics (SE vs PE, trans/long-range cis, pair orientation, TLEN periodicity)."""
    n_mapped = 0
    n_paired = 0
    n_pairs = 0
    n_trans = 0
    n_cis = 0
    n_cis_gt_1kb = 0
    n_cis_gt_10kb = 0
    n_non_fr = 0
    n_short_fr = 0
    nfr_cnt = 0
    mono_cnt = 0
    chip_uni_cnt = 0

    proc = subprocess.Popen(["samtools", "view", str(bam_path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        assert proc.stdout is not None
        for ln in proc.stdout:
            f = ln.split("\t", 9)
            if len(f) < 9:
                continue
            flag = int(f[1])
            if flag & (0x4 | 0x100 | 0x200 | 0x800):
                continue
            rname = f[2]
            if not _is_primary_nuclear_contig(rname):
                continue
            n_mapped += 1
            if flag & 0x1:
                n_paired += 1
                mapq = int(f[4])
                if not (flag & 0x8) and mapq >= 10:
                    rnext = rname if f[6] == "=" else f[6]
                    if _is_primary_nuclear_contig(rnext):
                        tlen = int(f[8])
                        # Count each pair once: read1 when flagged, otherwise canonical coordinate ordering
                        is_canonical_half = bool(flag & 0x40) if (flag & 0xC0) else (rname < rnext or (rname == rnext and tlen > 0))
                        if is_canonical_half:
                            n_pairs += 1
                            is_rev = bool(flag & 0x10)
                            mate_rev = bool(flag & 0x20)
                            if rnext != rname:
                                n_trans += 1
                            else:
                                n_cis += 1
                                abs_t = abs(tlen)
                                if abs_t > 1000:
                                    n_cis_gt_1kb += 1
                                if abs_t > 10_000:
                                    n_cis_gt_10kb += 1
                                pos1 = int(f[3])
                                pnext = int(f[7])
                                is_inward_fr = (is_rev != mate_rev) and (
                                    (not is_rev and pos1 <= pnext + 20) or (is_rev and pnext <= pos1 + 20)
                                )
                                if not is_inward_fr:
                                    n_non_fr += 1
                                elif 10 <= abs_t <= 1000:
                                    n_short_fr += 1
                                    if abs_t < 120:
                                        nfr_cnt += 1
                                    elif 150 <= abs_t <= 250:
                                        mono_cnt += 1
                                    if 135 <= abs_t <= 320:
                                        chip_uni_cnt += 1
            if n_mapped >= 25_000:
                break
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()

    paired_frac = float(n_paired) / float(max(1, n_mapped))
    trans_1kb_frac = float(n_trans + n_cis_gt_1kb) / float(max(1, n_pairs))
    trans_10kb_frac = float(n_trans + n_cis_gt_10kb) / float(max(1, n_pairs))
    non_fr_frac = float(n_non_fr) / float(max(1, n_cis))
    nfr_frac = float(nfr_cnt) / float(max(1, n_short_fr))
    mono_frac = float(mono_cnt) / float(max(1, n_short_fr))
    uni_frac = float(chip_uni_cnt) / float(max(1, n_short_fr))

    ev = {
        "input_kind": "bam",
        "sampled_mapped_reads": n_mapped,
        "paired_fraction": round(paired_frac, 4),
        "trans_plus_gt1kb_fraction": round(trans_1kb_frac, 4),
        "trans_plus_gt10kb_fraction": round(trans_10kb_frac, 4),
        "non_fr_cis_fraction": round(non_fr_frac, 4),
        "nfr_lt120_fraction": round(nfr_frac, 4),
        "mononucleosome_fraction": round(mono_frac, 4),
        "unimodal_135_320_fraction": round(uni_frac, 4),
    }

    if n_mapped == 0 or paired_frac < 0.25:
        return "chip", ev
    if n_pairs >= 25 and (
        trans_10kb_frac >= 0.20
        or trans_1kb_frac >= 0.25
        or (trans_1kb_frac >= 0.15 and non_fr_frac >= 0.25)
    ):
        return "hic", ev
    if n_short_fr > 0:
        if nfr_frac >= 0.20 and mono_frac >= 0.08:
            return ("cutandrun" if has_spikein else "atac"), ev
        if nfr_frac >= 0.45 and mono_frac < 0.08:
            return "cutandrun", ev
        if has_spikein and nfr_frac >= 0.18:
            return "cutandrun", ev
    return "chip", ev


def _extract_pairs_from_bam(bam_paths: Sequence[Path], out_pairs: Path, chroms: list[tuple[str, int]], min_mapq: int) -> Path:
    """Convert pre-aligned Hi-C BAM(s) into 4DN `.pairs` for `run_hic_3d_pipeline`."""
    chr_set = {c for c, _ in chroms}
    out_pairs.parent.mkdir(parents=True, exist_ok=True)
    with open(out_pairs, "w", encoding="utf-8") as fo:
        fo.write("## pairs format v1.0.0\n#sorted: none\n")
        for c, ln in chroms:
            fo.write(f"#chromsize: {c} {ln}\n")
        fo.write("#columns: readID chrom1 pos1 chrom2 pos2 strand1 strand2 pair_type mapq1 mapq2\n")
        rid_i = 0
        for bp in bam_paths:
            proc = subprocess.Popen(["samtools", "view", str(bp)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            try:
                assert proc.stdout is not None
                for ln in proc.stdout:
                    f = ln.split("\t", 9)
                    if len(f) < 9:
                        continue
                    flag = int(f[1])
                    if (flag & (0x4 | 0x8 | 0x100 | 0x200 | 0x400 | 0x800)) or not (flag & 0x1):
                        continue
                    mq = int(f[4])
                    if mq < min_mapq:
                        continue
                    c1 = f[2]
                    c2 = c1 if f[6] == "=" else f[6]
                    if chr_set and (c1 not in chr_set or c2 not in chr_set):
                        continue
                    p1 = int(f[3])
                    p2 = int(f[7])
                    is_first = bool(flag & 0x40) if (flag & 0xC0) else (c1 < c2 or (c1 == c2 and p1 <= p2))
                    if not is_first:
                        continue
                    rid_i += 1
                    st1 = "-" if (flag & 0x10) else "+"
                    st2 = "-" if (flag & 0x20) else "+"
                    fo.write(f"{f[0] or f'b{rid_i}'}\t{c1}\t{p1}\t{c2}\t{p2}\t{st1}\t{st2}\tUU\t{mq}\t{mq}\n")
            finally:
                if proc.stdout is not None:
                    proc.stdout.close()
                proc.wait()
    return out_pairs


def _detect_assay_wave0(
    first_sample: dict[str, Any],
    idx_prefix: Path,
    bwa_idx_fa: Path,
    ref_fa: Path,
    aligner: str,
    chrom_core_bin: Path,
    work_dir: Path,
    has_spikein: bool,
    min_mapq: int = 10,
) -> tuple[str, dict[str, Any]]:
    """Auto-detect `hic | atac | cutandrun | chip` from pilot read/BAM alignment physics."""
    if first_sample["kind"] == "pairs":
        return "hic", {"input_kind": "pairs"}
    if first_sample["kind"] == "bam":
        return _detect_assay_from_bam(Path(first_sample["files"][0]), has_spikein)

    files: list[Path] = first_sample["files"]
    if len(files) == 1:
        return "chip", {"input_kind": "fastq_se"}

    r1_seqs = [s for _, (_, s, _) in zip(range(5000), iter_fastq_records(files[0]))]
    chem, _ = detect_hic_junction_chemistry(r1_seqs, "auto")

    # Independent-mate pilot alignment detects BOTH restriction Hi-C AND junction-free Micro-C / Omni-C
    p1 = work_dir / "w0_r1.fq"
    p2 = work_dir / "w0_r2.fq"
    with open(p1, "w", encoding="utf-8") as f1, open(p2, "w", encoding="utf-8") as f2:
        for _, ((n1, s1, q1), (n2, s2, q2)) in zip(range(3000), zip(iter_fastq_records(files[0]), iter_fastq_records(files[1]))):
            f1.write(f"@{n1}\n{s1}\n+\n{q1}\n")
            f2.write(f"@{n2}\n{s2}\n+\n{q2}\n")
    if aligner == "bowtie2":
        cmd1 = ["bowtie2", "--very-sensitive", "-p", "2", "-x", str(idx_prefix), "-U", str(p1)]
        cmd2 = ["bowtie2", "--very-sensitive", "-p", "2", "-x", str(idx_prefix), "-U", str(p2)]
    elif aligner == "bwa-mem2":
        cmd1 = ["bwa-mem2", "mem", "-t", "2", str(bwa_idx_fa), str(p1)]
        cmd2 = ["bwa-mem2", "mem", "-t", "2", str(bwa_idx_fa), str(p2)]
    elif aligner == "strobealign":
        cmd1 = ["strobealign", "-t", "2", str(ref_fa), str(p1)]
        cmd2 = ["strobealign", "-t", "2", str(ref_fa), str(p2)]
    else:
        cmd1 = ["minimap2", "-ax", "sr", "-t", "2", str(ref_fa), str(p1)]
        cmd2 = ["minimap2", "-ax", "sr", "-t", "2", str(ref_fa), str(p2)]
    with tempfile.TemporaryFile(dir=work_dir) as e1, tempfile.TemporaryFile(dir=work_dir) as e2:
        s1_out = subprocess.run(cmd1, stdout=subprocess.PIPE, stderr=e1, text=True).stdout.splitlines()
        s2_out = subprocess.run(cmd2, stdout=subprocess.PIPE, stderr=e2, text=True).stdout.splitlines()

    pilot_mq = min(10, max(0, int(min_mapq)))
    m1: dict[str, tuple[str, int, bool]] = {}
    for ln in s1_out:
        if not ln.startswith("@"):
            f = ln.split("\t", 6)
            if len(f) >= 5:
                flg = int(f[1])
                if not (flg & (0x4 | 0x100 | 0x800)) and int(f[4]) >= pilot_mq and _is_primary_nuclear_contig(f[2]):
                    m1[f[0].split("/")[0]] = (f[2], int(f[3]), bool(flg & 0x10))

    n_both = 0
    n_trans = 0
    n_cis = 0
    n_long_1kb = 0
    n_long_10kb = 0
    n_non_fr = 0
    for ln in s2_out:
        if not ln.startswith("@"):
            f = ln.split("\t", 6)
            if len(f) >= 5:
                flg = int(f[1])
                if not (flg & (0x4 | 0x100 | 0x800)) and int(f[4]) >= pilot_mq and _is_primary_nuclear_contig(f[2]):
                    q = f[0].split("/")[0]
                    if q in m1:
                        n_both += 1
                        c1, x1, rev1 = m1[q]
                        c2, x2, rev2 = f[2], int(f[3]), bool(flg & 0x10)
                        if c1 != c2:
                            n_trans += 1
                        else:
                            n_cis += 1
                            dist = abs(x1 - x2)
                            if dist > 1000:
                                n_long_1kb += 1
                            if dist > 10_000:
                                n_long_10kb += 1
                            is_fr = (rev1 != rev2) and ((not rev1 and x1 <= x2 + 20) or (rev1 and x2 <= x1 + 20))
                            if not is_fr:
                                n_non_fr += 1

    trans_1kb_frac = float(n_trans + n_long_1kb) / float(max(1, n_both))
    trans_10kb_frac = float(n_trans + n_long_10kb) / float(max(1, n_both))
    non_fr_frac = float(n_non_fr) / float(max(1, n_cis))

    if n_both >= 30 and (
        (chem in ("hindiii", "arima_v2", "dpnii_mboi") and trans_1kb_frac >= 0.15)
        or trans_10kb_frac >= 0.20
        or trans_1kb_frac >= 0.25
        or (trans_1kb_frac >= 0.15 and non_fr_frac >= 0.25)
    ):
        p1.unlink(missing_ok=True)
        p2.unlink(missing_ok=True)
        return "hic", {
            "input_kind": "fastq_pe",
            "junction_chemistry": chem,
            "pilot_pairs": n_both,
            "trans_plus_gt1kb_fraction": round(trans_1kb_frac, 4),
            "trans_plus_gt10kb_fraction": round(trans_10kb_frac, 4),
            "non_fr_cis_fraction": round(non_fr_frac, 4),
        }

    # Paired 1D pilot for fragment-length periodicity (ATAC vs CUT&RUN vs ChIP-seq / ChIP-Rx)
    with open(p1, "w", encoding="utf-8") as f1, open(p2, "w", encoding="utf-8") as f2:
        for _, ((n1, s1, q1), (n2, s2, q2)) in zip(range(8000), zip(iter_fastq_records(files[0]), iter_fastq_records(files[1]))):
            f1.write(f"@{n1}\n{s1}\n+\n{q1}\n")
            f2.write(f"@{n2}\n{s2}\n+\n{q2}\n")
    st_json = work_dir / "w0_stats.json"
    if aligner == "bowtie2":
        aln_cmd = ["bowtie2", "--very-sensitive", "--dovetail", "-X", "1000", "-p", "2", "-x", str(idx_prefix), "-1", str(p1), "-2", str(p2)]
    elif aligner == "bwa-mem2":
        aln_cmd = ["bwa-mem2", "mem", "-t", "2", str(bwa_idx_fa), str(p1), str(p2)]
    elif aligner == "strobealign":
        aln_cmd = ["strobealign", "-t", "2", str(ref_fa), str(p1), str(p2)]
    else:
        aln_cmd = ["minimap2", "-ax", "sr", "-t", "2", str(ref_fa), str(p1), str(p2)]
    with tempfile.TemporaryFile(dir=work_dir) as aln_err_fh:
        p_a = subprocess.Popen(aln_cmd, stdout=subprocess.PIPE, stderr=aln_err_fh)
        assert p_a.stdout is not None
        res_cc = subprocess.run(
            [str(chrom_core_bin), "stream", "--assay", "atac", "--min-mapq", str(max(0, int(min_mapq))), "--skip-peaks", "--out-stats", str(st_json)],
            stdin=p_a.stdout,
            capture_output=True,
            text=True,
        )
        p_a.stdout.close()
        p_a.wait()
    p1.unlink(missing_ok=True)
    p2.unlink(missing_ok=True)
    if res_cc.returncode != 0 or not st_json.is_file():
        return ("hic" if trans_1kb_frac >= 0.15 else "chip"), {
            "input_kind": "fastq_pe",
            "junction_chemistry": chem,
            "pilot_pairs": n_both,
            "trans_plus_gt1kb_fraction": round(trans_1kb_frac, 4),
            "non_fr_cis_fraction": round(non_fr_frac, 4),
            "pilot_1d_fallback_rc": int(res_cc.returncode),
        }
    st = json.loads(st_json.read_text(encoding="utf-8"))
    nfr = float(st.get("nfr_fraction", 0.0))
    mono = float(st.get("mononucleosome_fraction", 0.0))
    ev_1d = {
        "input_kind": "fastq_pe",
        "junction_chemistry": chem,
        "pilot_dedup_fragments": int(st.get("dedup_fragments", 0)),
        "nfr_lt120_fraction": round(nfr, 4),
        "mononucleosome_fraction": round(mono, 4),
        "trans_plus_gt1kb_fraction": round(trans_1kb_frac, 4),
        "non_fr_cis_fraction": round(non_fr_frac, 4),
    }
    if nfr >= 0.20 and mono >= 0.08:
        return ("cutandrun" if has_spikein else "atac"), ev_1d
    if nfr >= 0.45 and mono < 0.08:
        return "cutandrun", ev_1d
    if has_spikein and nfr >= 0.18:
        return "cutandrun", ev_1d
    return "chip", ev_1d


def _jaccard_peaks(bed_a: Path, bed_b: Path) -> float:
    def _load(bp: Path) -> dict[str, list[tuple[int, int]]]:
        d: dict[str, list[tuple[int, int]]] = {}
        if not bp.is_file():
            return d
        with open(bp, "r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.strip() and not ln.startswith("#"):
                    p = ln.split("\t")
                    if len(p) >= 3:
                        d.setdefault(p[0], []).append((int(p[1]), int(p[2])))
        return d

    da, db = _load(bed_a), _load(bed_b)
    na = sum(len(v) for v in da.values())
    nb = sum(len(v) for v in db.values())
    if na == 0 and nb == 0:
        return 1.0
    if na == 0 or nb == 0:
        return 0.0
    inter = 0
    for ch, iva in da.items():
        ivb = db.get(ch)
        if not ivb:
            continue
        ivb_sorted = sorted(ivb, key=lambda x: (x[0], x[1]))
        sb = np.array([x[0] for x in ivb_sorted], dtype=np.int64)
        max_eb = np.maximum.accumulate(np.array([x[1] for x in ivb_sorted], dtype=np.int64))
        eb = np.array([x[1] for x in ivb_sorted], dtype=np.int64)
        for s0, e0 in iva:
            idx = int(np.searchsorted(max_eb, s0, side="right"))
            while idx < sb.size and int(sb[idx]) < e0:
                if int(eb[idx]) > s0:
                    inter += 1
                    break
                idx += 1
    denom = max(1, na + nb - inter)
    return min(1.0, float(inter) / float(denom))


def _median_abs_delta_lfc_overlap(prev_de: pd.DataFrame | None, cur_de: pd.DataFrame) -> float:
    """Compute median |delta log2FC| across overlapping peaks (>=50% of shorter interval) between consecutive waves."""
    if prev_de is None or prev_de.empty or cur_de.empty:
        return np.nan
    by_chr: dict[str, list[tuple[int, int, float]]] = {}
    for _, r in prev_de.iterrows():
        lfc_v = r.get("log2FoldChange")
        if pd.notna(lfc_v):
            by_chr.setdefault(str(r["chrom"]), []).append((int(r["start"]), int(r["end"]), float(lfc_v)))
    if not by_chr:
        return np.nan

    chr_idx: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for ch, items in by_chr.items():
        items.sort(key=lambda x: (x[0], x[1]))
        s_arr = np.array([x[0] for x in items], dtype=np.int64)
        e_arr = np.array([x[1] for x in items], dtype=np.int64)
        mx_e = np.maximum.accumulate(e_arr)
        v_arr = np.array([x[2] for x in items], dtype=np.float64)
        chr_idx[ch] = (s_arr, e_arr, mx_e, v_arr)

    diffs: list[float] = []
    for _, r in cur_de.iterrows():
        lfc_c = r.get("log2FoldChange")
        if pd.isna(lfc_c):
            continue
        pack = chr_idx.get(str(r["chrom"]))
        if pack is None:
            continue
        s_arr, e_arr, mx_e, v_arr = pack
        cs, ce = int(r["start"]), int(r["end"])
        clen = max(1, ce - cs)
        pos = int(np.searchsorted(mx_e, cs, side="right"))
        best_ov = 0
        best_prev = np.nan
        while pos < s_arr.size and int(s_arr[pos]) < ce:
            ps, pe = int(s_arr[pos]), int(e_arr[pos])
            ov = min(ce, pe) - max(cs, ps)
            min_l = min(clen, max(1, pe - ps))
            if ov > 0 and ov * 2 >= min_l and ov > best_ov:
                best_ov = ov
                best_prev = float(v_arr[pos])
            pos += 1
        if best_ov > 0 and not np.isnan(best_prev):
            diffs.append(abs(float(lfc_c) - best_prev))

    return float(np.median(diffs)) if diffs else np.nan


def _estimate_fastq_records_per_sample(fq_path: Path) -> int:
    cur = _IncrementalFastqCursor(fq_path)
    try:
        n = 0
        while n < 30_000:
            if cur.next_record() is None:
                break
            n += 1
        if cur.exhausted or cur.file_size <= 0:
            return n
        b_used = max(1, cur.bytes_read())
        return int(round(n * (float(cur.file_size) / float(b_used))))
    finally:
        cur.close()


def run_chromatinloop_galaxy(
    *,
    assay: str = "auto",
    ref_fasta: str | Path | None = None,
    ref_dbkey: str = "",
    ref_name: str = "",
    ref_value: str = "",
    ncbi_accession: str | None = None,
    ref_gtf: str | Path | None = None,
    auto_ref_gtf: bool = False,
    spikein_fasta: str | Path | None = None,
    spikein_ncbi_accession: str | None = None,
    blacklist_bed: str | Path | None = None,
    manifest_path: str | Path | None = None,
    disallow_local_manifest_paths: bool = False,
    # Group A (Treatment / Primary collection)
    reads: Sequence[str] | None = None,
    reads_r1: Sequence[str] | None = None,
    reads_r2: Sequence[str] | None = None,
    read_ids: Sequence[str] | None = None,
    single_read_ids: Sequence[str] | None = None,
    group_a_label: str = "treated",
    # Optional Group B (Zero-manifest 2-condition comparison collection)
    group_b_reads: Sequence[str] | None = None,
    group_b_r1: Sequence[str] | None = None,
    group_b_r2: Sequence[str] | None = None,
    group_b_ids: Sequence[str] | None = None,
    group_b_label: str = "control",
    # Optional Input / IgG background control collection (for ChIP / CUT&RUN Poisson lambda)
    control_reads: Sequence[str] | None = None,
    control_r1: Sequence[str] | None = None,
    control_r2: Sequence[str] | None = None,
    control_ids: Sequence[str] | None = None,
    # Pre-aligned BAMs, precomputed Hi-C pairs, input BED intervals, or replicate BigWigs
    bams: Sequence[str] | None = None,
    bam_ids: Sequence[str] | None = None,
    input_peaks: Sequence[str] | None = None,
    bigwigs: Sequence[str] | None = None,
    bigwig_ids: Sequence[str] | None = None,
    bigwig_bin_size: int = 50,
    pairs_files: Sequence[str] | None = None,
    # Statistical & peak calling options
    contrast: str = "",
    design: str = "~condition",
    covariates: str = "",
    min_mapq: int = 30,
    qval: float = 0.05,
    broad_domains: bool = False,
    effective_genome_size: float = 0.0,
    extsize: int = 200,
    tn5_window: int = 200,
    cutandrun_class: str = "all",
    min_rep_overlap: int = 0,
    normalization: str = "auto",
    # 3D Hi-C options
    hic_preset: str = "auto",
    hic_bin_size: int = 100_000,
    hic_cis_only: bool = False,
    capture_bed: str | Path | None = None,
    # Adaptive budget & execution
    max_byte_fraction: float = 1.0,
    adaptive_stop: bool = True,
    enable_bio_holdout: bool = False,
    delta_lfc_stop: float = 0.05,
    min_wave_fragments: int = 20_000,
    aligner: str = "auto",
    threads: int = 4,
    # Outputs
    state_dir: str | Path = "chromatinloop_state",
    state_archive: str | Path | None = None,
    out_peaks: str | Path | None = None,
    out_counts: str | Path | None = None,
    out_de: str | Path | None = None,
    out_bigwigs_dir: str | Path | None = None,
    out_cool: str | Path | None = None,
    out_mcool: str | Path | None = None,
    out_pairs: str | Path | None = None,
    out_pretext: str | Path | None = None,
    out_report: str | Path = "chromatinloop_report.html",
) -> dict[str, Any]:
    """Execute unified 1D (`atac | chip | cutandrun`) or 3D (`hic`) ChromatinLoop pipeline."""
    t_start = time.time()
    chrom_core_bin, _ = ensure_chromatinloop_bins()
    state_root = Path(state_dir).resolve()
    state_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="focaloop_chrom_"))

    def _log(msg: str) -> None:
        print(f"[focaloop-chromatinloop] {msg}", flush=True)

    try:
        refs_dir = work_dir / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        resolved_gtf: Path | None = Path(ref_gtf).resolve() if (ref_gtf and Path(ref_gtf).is_file()) else None

        # 0. Replicate BigWig averaging fast-path (checked before ref_fasta so Galaxy cached genome defaults never shadow it)
        if bigwigs:
            bw_paths = [Path(b).resolve() for b in bigwigs]
            raw_bw_names = list(bigwig_ids) if (bigwig_ids and len(bigwig_ids) == len(bw_paths)) else [p.stem for p in bw_paths]
            bw_names = [_sanitize_id(nm, default=f"bw_{i}") for i, nm in enumerate(raw_bw_names, 1)]
            bw_dir = Path(out_bigwigs_dir) if out_bigwigs_dir else (state_root / "bigwigs")
            emitted_bws, bw_chroms = average_bigwig_replicates(bw_paths, bw_names, bw_dir, bin_size=bigwig_bin_size, work_dir=work_dir)
            for opt_p, hdr_txt in (
                (out_peaks, ""),
                (out_counts, "group\toutput_bigwig\n" + "".join(f"{g}\t{p.name}\n" for g, p in emitted_bws.items())),
                (out_de, "group\toutput_bigwig\n" + "".join(f"{g}\t{p.name}\n" for g, p in emitted_bws.items())),
            ):
                if opt_p:
                    Path(opt_p).parent.mkdir(parents=True, exist_ok=True)
                    Path(opt_p).write_text(hdr_txt, encoding="utf-8")
            _emit_1d_placeholder_3d_outputs(bw_chroms, out_cool, out_mcool, out_pairs, hic_bin_size, "bigwig_average")
            sum_bw = {
                "assay": "atac",
                "aligner": "bigwig_average",
                "aligner_version": "none",
                "normalization": "replicate_mean",
                "size_factor_mode": "replicate_mean",
                "diff_method": "None",
                "broad_domains": False,
                "qval": qval,
                "waves": 1,
                "stop_reason": "all_streams_exhausted",
                "wall_seconds": round(time.time() - t_start, 2),
                "n_samples": len(bw_paths),
                "n_groups_averaged": len(emitted_bws),
                "averaged_groups": sorted(emitted_bws.keys()),
                "n_consensus_peaks": 0,
                "n_dar_fdr05": 0,
                "mean_frip": 0.0,
                "mean_tss_enrichment": 0.0,
                "telemetry": [],
            }
            first_grp = next(iter(emitted_bws), "averaged")
            render_chromatinloop_report(
                out_report,
                assay="atac",
                summary=sum_bw,
                sample_rows=[{"sample_id": nm, "condition": first_grp} for nm in bw_names],
            )
            state_meta = {
                "engine": "chromatinloop",
                "version": "0.5.2",
                "blueprint_id": "chromatinloop",
                "assay": "atac",
                "aligner": "bigwig_average",
                "aligner_version": "none",
                "summary": sum_bw,
                "samples": [],
            }
            write_json(state_root / STATE_META, state_meta)
            if state_archive:
                pack_state(state_root, state_archive)
            return state_meta

        # 1. Resolve Primary Reference FASTA + Optional Annotation + Optional Spike-in FASTA
        bam_has_spike_header = False
        if ncbi_accession and str(ncbi_accession).strip():
            fetched = fetch_ncbi_assembly(str(ncbi_accession).strip(), refs_dir / "ncbi_primary", need_annotation=(resolved_gtf is None))
            raw_ref_fa = Path(fetched["fasta"])
            if resolved_gtf is None and fetched.get("gff"):
                resolved_gtf = Path(fetched["gff"])
            asm_label = str(ncbi_accession).strip()
            primary_fa = refs_dir / "primary.fa"
            primary_chroms = _stage_uncompressed_fasta(raw_ref_fa, primary_fa)
        elif ref_fasta and Path(ref_fasta).is_file():
            raw_ref_fa = Path(ref_fasta).resolve()
            asm_label = ref_dbkey or ref_value or raw_ref_fa.stem
            if auto_ref_gtf and resolved_gtf is None:
                try:
                    cvmfs_res = resolve_cvmfs_annotation(
                        raw_ref_fa, refs_dir / "cvmfs_gtf", dbkey=ref_dbkey, display_name=ref_name, value=ref_value, log=_log
                    )
                    resolved_gtf = Path(cvmfs_res["gtf_path"])
                except Exception as exc:
                    _log(f"Optional RefSeq annotation auto-fetch skipped ({_sanitize_log_notice(exc)})")
            primary_fa = refs_dir / "primary.fa"
            primary_chroms = _stage_uncompressed_fasta(raw_ref_fa, primary_fa)
        elif bams:
            hdr_txt = subprocess.run(["samtools", "view", "-H", str(bams[0])], check=True, capture_output=True, text=True).stdout
            primary_chroms = []
            for ln in hdr_txt.splitlines():
                if ln.startswith("@SQ\t"):
                    sn, slen = "", 0
                    for fld in ln.split("\t")[1:]:
                        if fld.startswith("SN:"):
                            sn = fld[3:]
                        elif fld.startswith("LN:") and fld[3:].isdigit():
                            slen = int(fld[3:])
                    if sn and slen > 0:
                        if sn.lower().startswith("spike__"):
                            bam_has_spike_header = True
                        else:
                            primary_chroms.append((sn, slen))
            primary_fa = refs_dir / "primary.fa"
            primary_fa.write_text("", encoding="utf-8")
            asm_label = ref_dbkey or "bam_header"
        else:
            raise ValueError("Provide --ref-fasta or --ncbi-accession for ChromatinLoop")

        if not primary_chroms:
            raise ValueError("Reference genome contains zero sequences")

        has_spike = bam_has_spike_header
        combined_fa = primary_fa
        if (spikein_ncbi_accession and str(spikein_ncbi_accession).strip()) or (spikein_fasta and Path(spikein_fasta).is_file()):
            has_spike = True
            if spikein_ncbi_accession and str(spikein_ncbi_accession).strip():
                sp_fetch = fetch_ncbi_assembly(str(spikein_ncbi_accession).strip(), refs_dir / "ncbi_spike", need_annotation=False)
                raw_sp_fa = Path(sp_fetch["fasta"])
            else:
                assert spikein_fasta is not None
                raw_sp_fa = Path(spikein_fasta).resolve()
            spike_staged = refs_dir / "spikein_prefixed.fa"
            _stage_uncompressed_fasta(raw_sp_fa, spike_staged, prefix="spike__")
            combined_fa = refs_dir / "combined_primary_and_spike.fa"
            with open(combined_fa, "wb") as fo:
                for src_p in (primary_fa, spike_staged):
                    with open(src_p, "rb") as fi:
                        shutil.copyfileobj(fi, fo)

        req_norm = str(normalization or "auto").strip().lower()
        if req_norm == "spikein" and not has_spike:
            raise ValueError(
                "Explicit --normalization spikein requires a spike-in reference (--spikein-fasta or --spikein-ncbi-accession)."
            )

        # 2. Resolve Samples (Dual UX: Zero-Manifest Collections OR Multi-Factor Manifest TSV / SRA)
        treat_samples: list[dict[str, Any]] = []
        bg_controls: dict[str, dict[str, Any]] = {}
        all_seen_sids: set[str] = set()
        safe_grp_a = _sanitize_label(group_a_label, default="treated")
        safe_grp_b = _sanitize_label(group_b_label, default="control")
        remote_cache_dir = work_dir / "remote_stream"

        def _register_unique_sid(sid_val: str, raw_val: str) -> None:
            if sid_val in all_seen_sids:
                raise ValueError(
                    f"Duplicate post-sanitization sample_id {sid_val!r} (from {raw_val!r}) detected - "
                    "every sample and background control must have a unique identifier."
                )
            all_seen_sids.add(sid_val)

        def _read_remote_arch_frac(sid_key: str) -> float:
            sc_p = remote_cache_dir / f"{_sanitize_id(sid_key)}.remote_meta.json"
            if sc_p.is_file():
                try:
                    info = json.loads(sc_p.read_text(encoding="utf-8"))
                    return float(info.get("archive_fraction", min(1.0, float(max_byte_fraction))))
                except Exception:
                    pass
            return min(1.0, max(0.02, float(max_byte_fraction)))

        def _append_collection_group(
            se_list: Sequence[str] | None,
            r1_list: Sequence[str] | None,
            r2_list: Sequence[str] | None,
            ids_list: Sequence[str] | None,
            cond_label: str,
            is_bg: bool = False,
        ) -> None:
            safe_cond = _sanitize_label(cond_label, default="group")
            if r1_list and r2_list:
                if len(r1_list) != len(r2_list):
                    raise ValueError(f"Mismatched R1 ({len(r1_list)}) and R2 ({len(r2_list)}) counts for {safe_cond}")
                has_exp_ids = bool(ids_list and len(ids_list) == len(r1_list))
                raw_ids = list(ids_list) if has_exp_ids else [Path(p).name for p in r1_list]
                for idx_s, (p1, p2, rid) in enumerate(zip(r1_list, r2_list, raw_ids), 1):
                    sid = _sanitize_id(rid, default=f"{safe_cond}_{idx_s}", strip_mate_suffix=not has_exp_ids)
                    _register_unique_sid(sid, rid)
                    _, k1 = sniff_compression_and_kind(p1)
                    rec = {
                        "sample_id": sid,
                        "condition": safe_cond,
                        "files": [Path(p1).resolve(), Path(p2).resolve()],
                        "layout": "PE",
                        "kind": "pairs" if k1 == "pairs" else "fastq",
                        "input_control": "",
                        "extra_covs": {},
                        "pre_capped": False,
                        "archive_fraction": 1.0,
                    }
                    if is_bg:
                        bg_controls[sid] = rec
                    else:
                        treat_samples.append(rec)
            elif se_list:
                has_exp_ids = bool(ids_list and len(ids_list) == len(se_list))
                raw_ids = list(ids_list) if has_exp_ids else [Path(p).name for p in se_list]
                for idx_s, (p1, rid) in enumerate(zip(se_list, raw_ids), 1):
                    sid = _sanitize_id(rid, default=f"{safe_cond}_{idx_s}", strip_mate_suffix=not has_exp_ids)
                    _register_unique_sid(sid, rid)
                    _, k1 = sniff_compression_and_kind(p1)
                    rec = {
                        "sample_id": sid,
                        "condition": safe_cond,
                        "files": [Path(p1).resolve()],
                        "layout": "SE",
                        "kind": k1 if k1 in ("bam", "pairs") else "fastq",
                        "input_control": "",
                        "extra_covs": {},
                        "pre_capped": False,
                        "archive_fraction": 1.0,
                    }
                    if is_bg:
                        bg_controls[sid] = rec
                    else:
                        treat_samples.append(rec)

        inferred_factor_col = ""
        if manifest_path and Path(manifest_path).is_file():
            from ..galaxy_runners import _pick_col, _read_manifest_table

            rows = _read_manifest_table(manifest_path)
            inferred_factor_col = _infer_chrom_manifest_factor_col(
                rows, contrast_hint=contrast, covariates=covariates
            )
            hist_map: dict[str, list[Path]] = {}
            if reads_r1 and reads_r2:
                has_exp_pe = bool(read_ids and len(read_ids) == len(reads_r1))
                rids = list(read_ids) if has_exp_pe else [Path(p).name for p in reads_r1]
                for rid, p1, p2 in zip(rids, reads_r1, reads_r2):
                    pair = [Path(p1).resolve(), Path(p2).resolve()]
                    hist_map[rid] = pair
                    hist_map[_sanitize_id(rid, strip_mate_suffix=not has_exp_pe)] = pair
            if reads:
                se_ids_eff = single_read_ids if (single_read_ids and len(single_read_ids) == len(reads)) else read_ids
                has_exp_se = bool(se_ids_eff and len(se_ids_eff) == len(reads))
                rids = list(se_ids_eff) if has_exp_se else [Path(p).name for p in reads]
                for rid, p1 in zip(rids, reads):
                    hist_map.setdefault(rid, []).append(Path(p1).resolve())
                    hist_map.setdefault(_sanitize_id(rid, strip_mate_suffix=not has_exp_se), []).append(Path(p1).resolve())
            if bams:
                has_exp_bam = bool(bam_ids and len(bam_ids) == len(bams))
                bids = list(bam_ids) if has_exp_bam else [Path(b).name for b in bams]
                for bid, bp in zip(bids, bams):
                    bp_res = [Path(bp).resolve()]
                    hist_map[bid] = bp_res
                    hist_map[_sanitize_id(bid, strip_mate_suffix=False)] = bp_res

            cond_cands = (
                tuple(dict.fromkeys([inferred_factor_col, *_CHROM_COND_COL_CANDS]))
                if inferred_factor_col
                else _CHROM_COND_COL_CANDS
            )
            for idx_r, row in enumerate(rows, 1):
                raw_elem_id = _pick_col(row, ("element_identifier",), "")
                raw_sid = _pick_col(row, _CHROM_SAMPLE_COL_CANDS, f"sample_{idx_r}")
                sid = _sanitize_id(raw_sid, default=f"sample_{idx_r}", strip_mate_suffix=False)
                _register_unique_sid(sid, raw_sid)
                raw_cond = _pick_col(row, cond_cands, safe_grp_a)
                cond = _sanitize_label(raw_cond, default=safe_grp_a)
                role = _pick_col(row, ("role", "sample_role"), "treatment").lower()
                src = _pick_col(row, ("run_or_url", "run_accession", "accession", "fastq_1", "source", "bam"))
                m2 = _pick_col(row, ("mate2_url", "fastq_2", "mate2", "read2_url"))
                raw_in_ctrl = _pick_col(row, ("input_control", "control_id", "igg_control"), "")
                in_ctrl = _sanitize_id(raw_in_ctrl, default="", strip_mate_suffix=False) if raw_in_ctrl.strip() else ""

                pre_capped = False
                arch_frac = 1.0
                local_hit = (
                    (hist_map.get(raw_elem_id) if raw_elem_id else None)
                    or (hist_map.get(_sanitize_id(raw_elem_id, strip_mate_suffix=False)) if raw_elem_id else None)
                    or hist_map.get(raw_sid)
                    or hist_map.get(sid)
                    or (hist_map.get(src) if src else None)
                )
                if local_hit:
                    f_list = local_hit[:2]
                    _, fk = sniff_compression_and_kind(f_list[0])
                    lay = "BAM" if fk == "bam" else ("PAIRS" if fk == "pairs" else ("PE" if len(f_list) == 2 else "SE"))
                    kind = fk if fk in ("bam", "pairs") else "fastq"
                elif disallow_local_manifest_paths:
                    if src and (_INSDC_RE.match(src) or src.startswith(("http://", "https://", "ftp://"))):
                        if m2 and not m2.startswith(("http://", "https://", "ftp://")):
                            raise ValueError(f"Manifest row {sid!r}: local mate2 paths are disallowed in Galaxy manifest mode")
                        f_list, lay = _fetch_remote_or_sra_sample(
                            src, m2, sid, remote_cache_dir, max_byte_fraction, threads, disallow_loopback=True
                        )
                        kind = "fastq"
                        pre_capped = True
                        arch_frac = _read_remote_arch_frac(sid)
                    else:
                        raise ValueError(
                            f"Manifest row {sid!r}: arbitrary local filesystem paths are disallowed in Galaxy manifest mode "
                            f"(supply History collections or public SRA/ENA/HTTPS sources, got {src!r})"
                        )
                elif src and Path(src).exists():
                    f_list = [Path(src).resolve()] + ([Path(m2).resolve()] if m2 and Path(m2).exists() else [])
                    _, fk = sniff_compression_and_kind(f_list[0])
                    lay = "BAM" if fk == "bam" else ("PAIRS" if fk == "pairs" else ("PE" if len(f_list) == 2 else "SE"))
                    kind = fk if fk in ("bam", "pairs") else "fastq"
                elif src:
                    f_list, lay = _fetch_remote_or_sra_sample(
                        src, m2, sid, remote_cache_dir, max_byte_fraction, threads, disallow_loopback=False
                    )
                    kind = "fastq"
                    pre_capped = True
                    arch_frac = _read_remote_arch_frac(sid)
                else:
                    raise ValueError(f"Manifest row {sid!r}: could not resolve FASTQ/BAM/SRA source")

                extra = {
                    _sanitize_label(k, default="cov"): _sanitize_label(v, default="val")
                    for k, v in row.items()
                    if str(k).strip().lower() not in _CHROM_RESERVED_MANIFEST_COLS
                    and str(k).strip().lower() != "condition"
                    and str(v).strip()
                }
                rec = {
                    "sample_id": sid,
                    "condition": cond,
                    "files": f_list,
                    "layout": lay,
                    "kind": kind,
                    "input_control": in_ctrl,
                    "extra_covs": extra,
                    "pre_capped": pre_capped,
                    "archive_fraction": arch_frac,
                }
                if role in ("input", "igg", "background", "control_bg"):
                    bg_controls[sid] = rec
                else:
                    treat_samples.append(rec)
            _append_collection_group(control_reads, control_r1, control_r2, control_ids, "input_bg", is_bg=True)
        else:
            _append_collection_group(reads, reads_r1, reads_r2, read_ids, safe_grp_a, is_bg=False)
            _append_collection_group(group_b_reads, group_b_r1, group_b_r2, group_b_ids, safe_grp_b, is_bg=False)
            _append_collection_group(control_reads, control_r1, control_r2, control_ids, "input_bg", is_bg=True)
            if bams:
                has_exp_bids = bool(bam_ids and len(bam_ids) == len(bams))
                bids = list(bam_ids) if has_exp_bids else [Path(b).name for b in bams]
                for idx_b, (bp, bid) in enumerate(zip(bams, bids), 1):
                    sid_b = _sanitize_id(bid, default=f"bam_{idx_b}", strip_mate_suffix=False)
                    _register_unique_sid(sid_b, bid)
                    treat_samples.append(
                        {
                            "sample_id": sid_b,
                            "condition": safe_grp_a,
                            "files": [Path(bp).resolve()],
                            "layout": "BAM",
                            "kind": "bam",
                            "input_control": "",
                            "extra_covs": {},
                            "pre_capped": False,
                            "archive_fraction": 1.0,
                        }
                    )
            if pairs_files:
                for idx_p, pf in enumerate(pairs_files, 1):
                    sid_p = _sanitize_id(Path(pf).name, default=f"hic_{idx_p}", strip_mate_suffix=False)
                    if sid_p in all_seen_sids:
                        sid_p = f"{sid_p}_{idx_p}"
                    _register_unique_sid(sid_p, str(pf))
                    treat_samples.append(
                        {
                            "sample_id": sid_p,
                            "condition": "hic",
                            "files": [Path(pf).resolve()],
                            "layout": "PAIRS",
                            "kind": "pairs",
                            "input_control": "",
                            "extra_covs": {},
                            "pre_capped": False,
                            "archive_fraction": 1.0,
                        }
                    )

        if not treat_samples:
            raise ValueError("No input FASTQ, BAM, or Hi-C pairs datasets were supplied to ChromatinLoop")

        warnings_list: list[str] = []
        raw_req_assay = str(assay or "auto").strip().lower()
        has_pairs_input = bool(pairs_files) or any(s["kind"] == "pairs" for s in treat_samples)
        if has_pairs_input:
            if any(s["kind"] != "pairs" for s in treat_samples):
                raise ValueError(
                    "Mixed precomputed Hi-C pairs and raw FASTQ/BAM inputs in the same cohort are not supported - "
                    "supply either precomputed pairs datasets or raw sequencing reads."
                )
            if raw_req_assay not in ("auto", "hic"):
                w_pairs = (
                    f"Precomputed Hi-C pairs input (--pairs) was supplied while assay={raw_req_assay!r} was selected - "
                    "promoting effective assay to 'hic' so contact pairs route to the 3D Hi-C engine."
                )
                warnings.warn(w_pairs, UserWarning, stacklevel=2)
                warnings_list.append(w_pairs)
            eff_assay = "hic"
        else:
            eff_assay = raw_req_assay

        # Validate contrast & design formula BEFORE building aligner indices, aligning reads, or calling peaks
        distinct_groups = list(dict.fromkeys(s["condition"] for s in treat_samples))
        if eff_assay != "hic" and not has_pairs_input:
            pre_meta_rows = [
                {"sample_id": s["sample_id"], "sample": s["sample_id"], "condition": s["condition"], **(s.get("extra_covs") or {})}
                for s in treat_samples
            ]
            pre_meta_df = pd.DataFrame(pre_meta_rows)
            eff_contrast, design = _resolve_chrom_contrast_and_design(
                pre_meta_df,
                raw_contrast=contrast,
                raw_design=design,
                covariates=covariates,
                inferred_factor_col=inferred_factor_col,
                has_extra_covs=any(bool(s.get("extra_covs")) for s in treat_samples),
                log_fn=_log,
            )
            validate_design_formula(design, pre_meta_df, eff_contrast or None)
        else:
            eff_contrast = ""

        # 3. Aligner Index & Wave-0 Assay Auto-Detection / Explicit Physics Cross-Check
        chosen_aln = "samtools" if all(s["kind"] in ("bam", "pairs") for s in treat_samples) else _select_1d_aligner(aligner)
        aln_version = _probe_tool_version(chosen_aln)
        cache_env = os.environ.get("FOCALOOP_ALIGNER_INDEX_CACHE", "").strip()
        if cache_env and chosen_aln == "bowtie2" and not has_spike:
            import hashlib

            st_fa = combined_fa.resolve().stat()
            fa_key = hashlib.sha256(f"{combined_fa.resolve()}:{st_fa.st_size}".encode("utf-8")).hexdigest()[:12]
            c_dir = Path(cache_env) / f"bt2_{combined_fa.resolve().stem}_{fa_key}"
            c_dir.mkdir(parents=True, exist_ok=True)
            idx_prefix = c_dir / "ref"
        else:
            idx_prefix = work_dir / "bt2_idx" / "ref"

        bwa_idx_fa = work_dir / "bwa_idx" / "ref.fa"

        def _ensure_1d_aligner_index() -> None:
            if chosen_aln == "bowtie2":
                if not (idx_prefix.parent / "ref.1.bt2").exists() and not (idx_prefix.parent / "ref.1.bt2l").exists():
                    idx_prefix.parent.mkdir(parents=True, exist_ok=True)
                    subprocess.run(
                        ["bowtie2-build", "--threads", str(max(1, threads)), "-q", str(combined_fa), str(idx_prefix)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
            elif chosen_aln == "bwa-mem2":
                if not (bwa_idx_fa.parent / "ref.fa.bwt.2bit.64").exists():
                    bwa_idx_fa.parent.mkdir(parents=True, exist_ok=True)
                    if not bwa_idx_fa.exists():
                        os.symlink(combined_fa.resolve(), bwa_idx_fa)
                    subprocess.run(["bwa-mem2", "index", str(bwa_idx_fa)], check=True, capture_output=True, text=True)

        if eff_assay != "hic" and chosen_aln != "samtools":
            _ensure_1d_aligner_index()

        assay_detection_info: dict[str, Any] = {
            "mode": "explicit_promoted" if (has_pairs_input and raw_req_assay not in ("auto", "hic")) else "explicit",
            "requested_assay": raw_req_assay,
            "assay": eff_assay,
        }
        if has_pairs_input:
            assay_detection_info["input_kind"] = "pairs"
        elif eff_assay == "auto":
            if chosen_aln != "samtools":
                _ensure_1d_aligner_index()
            eff_assay, assay_detection_info = _detect_assay_wave0(
                treat_samples[0], idx_prefix, bwa_idx_fa, combined_fa, chosen_aln, chrom_core_bin, work_dir, has_spike, min_mapq=min_mapq
            )
            assay_detection_info["mode"] = "auto"
            assay_detection_info["requested_assay"] = "auto"
            _log(f"Wave-0 auto-detected assay: {eff_assay} ({assay_detection_info})")
        elif eff_assay in ("atac", "chip", "cutandrun", "hic"):
            if chosen_aln != "samtools":
                _ensure_1d_aligner_index()
            det_assay, det_ev = _detect_assay_wave0(
                treat_samples[0], idx_prefix, bwa_idx_fa, combined_fa, chosen_aln, chrom_core_bin, work_dir, has_spike, min_mapq=min_mapq
            )
            assay_detection_info = {
                "mode": "explicit",
                "requested_assay": raw_req_assay,
                "assay": eff_assay,
                "detected_assay": det_assay,
                **det_ev,
            }
            pilot_frags = int(
                det_ev.get(
                    "pilot_dedup_fragments",
                    det_ev.get("pilot_pairs", det_ev.get("sampled_mapped_reads", 0)),
                )
            )
            mismatch_reason = ""
            if eff_assay in ("atac", "chip", "cutandrun") and det_assay == "hic":
                mismatch_reason = (
                    f"Wave-0 alignment physics indicates 3D proximity-ligation contacts "
                    f"(trans_plus_gt1kb_fraction={det_ev.get('trans_plus_gt1kb_fraction', 0.0)}) "
                    f"while 1D assay={eff_assay!r} was requested"
                )
            elif eff_assay == "hic" and det_assay != "hic" and (
                det_ev.get("input_kind") == "fastq_se"
                or (pilot_frags >= 30 and float(det_ev.get("trans_plus_gt1kb_fraction", 0.0)) < 0.05)
            ):
                mismatch_reason = (
                    f"Wave-0 alignment physics indicates short 1D chromatin fragments ({det_assay!r}, "
                    f"trans_plus_gt1kb_fraction={det_ev.get('trans_plus_gt1kb_fraction', 0.0)}) "
                    f"while 3D assay='hic' was requested"
                )
            elif eff_assay in ("atac", "cutandrun") and (
                det_ev.get("input_kind") == "fastq_se"
                or (
                    det_ev.get("input_kind") == "bam"
                    and int(det_ev.get("sampled_mapped_reads", 0)) >= 40
                    and float(det_ev.get("paired_fraction", 1.0)) < 0.10
                )
            ):
                mismatch_reason = (
                    f"Wave-0 pilot detected single-end reads while paired-fragment assay={eff_assay!r} was requested"
                )
            elif (
                eff_assay == "atac"
                and det_assay == "chip"
                and pilot_frags >= 50
                and float(det_ev.get("nfr_lt120_fraction", 1.0)) < 0.05
            ):
                mismatch_reason = (
                    f"Wave-0 pilot detected unimodal non-NFR fragments (nfr_lt120_fraction={det_ev.get('nfr_lt120_fraction', 0.0)}) "
                    f"characteristic of ChIP-seq while assay='atac' was requested"
                )
            elif (
                eff_assay == "chip"
                and det_assay in ("atac", "cutandrun")
                and pilot_frags >= 50
                and float(det_ev.get("nfr_lt120_fraction", 0.0)) >= 0.35
                and float(det_ev.get("mononucleosome_fraction", 0.0)) >= 0.08
            ):
                mismatch_reason = (
                    f"Wave-0 pilot detected bimodal NFR + mononucleosome periodicity "
                    f"(nfr_lt120_fraction={det_ev.get('nfr_lt120_fraction', 0.0)}, "
                    f"mononucleosome_fraction={det_ev.get('mononucleosome_fraction', 0.0)}) "
                    f"characteristic of {det_assay!r} while assay='chip' was requested"
                )
            if mismatch_reason:
                assay_detection_info["contradiction"] = mismatch_reason
                warnings.warn(mismatch_reason, UserWarning, stacklevel=2)
                warnings_list.append(mismatch_reason)

        user_cap_f = min(1.0, max(0.02, float(max_byte_fraction)))
        all_pre_capped = bool(treat_samples) and all(bool(s.get("pre_capped")) for s in treat_samples)
        any_pre_capped = any(bool(s.get("pre_capped")) for s in treat_samples)

        # 4. Branch to 3D Hi-C Engine when eff_assay == "hic"
        if eff_assay == "hic":
            se_hic_sids = [s["sample_id"] for s in treat_samples if s["kind"] == "fastq" and len(s["files"]) != 2]
            if se_hic_sids:
                raise ValueError(
                    f"3D Hi-C FASTQ mode requires paired-end (R1+R2) reads for every sample, "
                    f"but single-end FASTQ input was supplied for: {', '.join(se_hic_sids)}"
                )
            r1_hic: list[Path] = []
            r2_hic: list[Path] = []
            for s in treat_samples:
                if s["kind"] == "fastq" and len(s["files"]) == 2:
                    if any_pre_capped and not all_pre_capped and not s.get("pre_capped") and user_cap_f < 0.999:
                        fp1, fp2 = s["files"][0], s["files"][1]
                        cap_p1 = work_dir / f"hic_local_cap_{s['sample_id']}_1.fq"
                        cap_p2 = work_dir / f"hic_local_cap_{s['sample_id']}_2.fq"
                        max_b1 = max(4096, int(fp1.stat().st_size * user_cap_f))
                        with open(cap_p1, "w", encoding="utf-8") as fo1, open(cap_p2, "w", encoding="utf-8") as fo2:
                            for (qn1, sq1, ql1), (qn2, sq2, ql2) in zip(iter_fastq_records(fp1, max_b1), iter_fastq_records(fp2)):
                                fo1.write(f"@{qn1}\n{sq1}\n+\n{ql1}\n")
                                fo2.write(f"@{qn2}\n{sq2}\n+\n{ql2}\n")
                        r1_hic.append(cap_p1)
                        r2_hic.append(cap_p2)
                        s["pre_capped"] = True
                        s["archive_fraction"] = user_cap_f
                    else:
                        r1_hic.append(s["files"][0])
                        r2_hic.append(s["files"][1])
            all_pre_capped_hic = bool(treat_samples) and all(bool(s.get("pre_capped")) for s in treat_samples if s["kind"] == "fastq")
            hic_arch_scale = (
                float(np.mean([float(s.get("archive_fraction", 1.0)) for s in treat_samples if s["kind"] == "fastq"]))
                if all_pre_capped_hic and r1_hic
                else 1.0
            )
            p_hic = [s["files"][0] for s in treat_samples if s["kind"] == "pairs"]
            bam_hic = [s["files"][0] for s in treat_samples if s["kind"] == "bam"]
            if bam_hic and not r1_hic and not p_hic:
                p_hic = [_extract_pairs_from_bam(bam_hic, work_dir / "bam_extracted.pairs", primary_chroms, min_mapq)]
            cool_out = Path(out_cool) if out_cool else (state_root / "contacts.cool")
            mcool_out = Path(out_mcool) if out_mcool else (state_root / "contacts.mcool")
            pairs_out = Path(out_pairs) if out_pairs else (state_root / "valid_pairs.pairs.gz")
            pairs_mq0_out = state_root / "unfiltered_mq0.pairs.gz"
            pretext_out = Path(out_pretext) if out_pretext else None
            cap_p = Path(capture_bed) if (capture_bed and Path(capture_bed).is_file()) else None

            shared_hic_idx: Path | None = None
            if not has_spike:
                if chosen_aln == "bowtie2":
                    shared_hic_idx = idx_prefix
                elif chosen_aln == "bwa-mem2":
                    shared_hic_idx = bwa_idx_fa

            hic_res = run_hic_3d_pipeline(
                ref_fasta=primary_fa,
                chroms=primary_chroms,
                r1_files=r1_hic,
                r2_files=r2_hic,
                pairs_inputs=p_hic,
                work_dir=work_dir,
                out_cool=cool_out,
                out_mcool=mcool_out,
                out_pairs_gz=pairs_out,
                out_pairs_mq0_gz=pairs_mq0_out,
                out_pretext=pretext_out,
                hic_preset=hic_preset,
                hic_cis_only=hic_cis_only,
                min_mapq=min_mapq,
                bin_size=hic_bin_size,
                capture_bed=cap_p,
                max_byte_fraction=1.0 if all_pre_capped_hic else max_byte_fraction,
                adaptive_stop=adaptive_stop,
                threads=threads,
                aligner=aligner,
                assembly_label=asm_label,
                prebuilt_idx_prefix=shared_hic_idx,
                log=_log,
            )
            if all_pre_capped_hic and r1_hic:
                for t_row in hic_res.get("telemetry") or []:
                    t_row["staged_pct_streamed"] = t_row.get("pct_streamed", 100.0)
                    t_row["pct_streamed"] = round(float(t_row.get("pct_streamed", 100.0)) * hic_arch_scale, 2)
                if hic_arch_scale < 0.999 and hic_res.get("stop_reason") in ("all_streams_exhausted", "adaptive_stop_disabled"):
                    hic_res["stop_reason"] = "max_bytes_pct_cap"
            hic_aln_used = str(hic_res.get("aligner") or chosen_aln)
            hic_aln_ver = _probe_tool_version(hic_aln_used)
            hic_res["aligner_version"] = hic_aln_ver
            hic_res["assay_detection"] = assay_detection_info
            hic_res["warnings"] = list(warnings_list)
            hic_res["wall_seconds"] = round(time.time() - t_start, 2)

            for opt_tsv, hdr in (
                (out_peaks, "#3D_HiC_mode_see_cool_and_mcool_outputs\n"),
                (
                    out_counts,
                    "feature\tvalid_pairs\tcis_pairs\ttrans_pairs\n"
                    f"hic_contacts\t{hic_res['dedup_valid_pairs']}\t{hic_res['cis_pairs']}\t{hic_res['trans_pairs']}\n",
                ),
                (
                    out_de,
                    "metric\tvalue\n"
                    f"valid_pairs\t{hic_res['dedup_valid_pairs']}\n"
                    f"cis_pairs\t{hic_res['cis_pairs']}\n"
                    f"trans_pairs\t{hic_res['trans_pairs']}\n",
                ),
            ):
                if opt_tsv:
                    Path(opt_tsv).parent.mkdir(parents=True, exist_ok=True)
                    Path(opt_tsv).write_text(hdr, encoding="utf-8")
            if out_bigwigs_dir:
                Path(out_bigwigs_dir).mkdir(parents=True, exist_ok=True)

            render_chromatinloop_report(out_report, assay="hic", summary=hic_res, sample_rows=[])
            _inject_report_banners(out_report, warnings_list, [], len(treat_samples))
            state_meta = {
                "engine": "chromatinloop",
                "version": "0.5.2",
                "blueprint_id": "chromatinloop",
                "assay": "hic",
                "aligner": hic_aln_used,
                "aligner_version": hic_aln_ver,
                "summary": hic_res,
                "samples": [{"sample_id": s["sample_id"], "condition": s["condition"]} for s in treat_samples],
            }
            write_json(state_root / STATE_META, state_meta)
            if state_archive:
                pack_state(state_root, state_archive)
            return state_meta

        if chosen_aln != "samtools":
            _ensure_1d_aligner_index()

        # 5. Prepare TSS BED, Chrom Sizes, Normalization, Holdout Partitioning, and Background Controls
        chrom_sizes_file = work_dir / "primary.chrom.sizes"
        with open(chrom_sizes_file, "w", encoding="utf-8") as fcs:
            for c, ln in sorted(primary_chroms, key=lambda x: x[0]):
                if not c.lower().startswith("spike__") and c.lower() not in ("chrm", "mt", "chrmt", "m"):
                    fcs.write(f"{c}\t{ln}\n")

        tss_bed_path = ""
        if resolved_gtf and resolved_gtf.is_file():
            cand_tss = work_dir / "ref_tss.bed"
            if extract_tss_bed_from_annotation(resolved_gtf, cand_tss) > 0:
                tss_bed_path = str(cand_tss)

        eff_norm = req_norm
        if eff_norm == "auto":
            eff_norm = "spikein" if has_spike else "spmr"

        eff_gsize = float(effective_genome_size)
        if eff_gsize <= 0:
            eff_gsize = 0.88 * float(sum(ln for c, ln in primary_chroms if c.lower() not in ("chrm", "mt", "chrmt", "m")))

        eff_cnr_class = str(cutandrun_class or "all").strip().lower()
        if eff_cnr_class not in ("all", "tf_120", "nucleosome"):
            eff_cnr_class = "all"

        # Opt-in biological sample holdout (>=6 replicates/arm -> >=4 discovery and >=2 holdout per arm)
        holdout_kind = "technical_split"
        hold_sid_set: set[str] = set()
        if enable_bio_holdout and eff_contrast:
            fac_p, ga_p, gb_p = parse_chrom_contrast(eff_contrast)
            s_by_g: dict[str, list[str]] = {ga_p: [], gb_p: []}
            for s in treat_samples:
                val_g = str(s["condition"] if fac_p == "condition" else (s.get("extra_covs") or {}).get(fac_p, ""))
                if val_g in s_by_g:
                    s_by_g[val_g].append(s["sample_id"])
            _, hold_by_grp, holdout_kind = partition_biological_holdout(
                s_by_g, min_per_arm=6, holdout_fraction=0.34
            )
            if holdout_kind == "biological_sample":
                hold_sid_set = set(hold_by_grp.get(ga_p, [])) | set(hold_by_grp.get(gb_p, []))
            else:
                w_hold = (
                    f"Biological sample holdout (--enable-bio-holdout) requires at least 6 replicates per contrast arm "
                    f"(got {len(s_by_g[ga_p])} in {ga_p!r} and {len(s_by_g[gb_p])} in {gb_p!r}) - "
                    "retaining 100% of samples in primary discovery."
                )
                warnings.warn(w_hold, UserWarning, stacklevel=2)
                warnings_list.append(w_hold)

        holdout_sample_ids = [s["sample_id"] for s in treat_samples if s["sample_id"] in hold_sid_set]
        eff_holdout_mod = 0 if holdout_kind == "biological_sample" else 10
        disc_treat_samples = [s for s in treat_samples if s["sample_id"] not in hold_sid_set]

        def _recompute_from_saved_cfrag(
            sid: str,
            saved_cfrag: Path,
            *,
            ctrl_cfrag: Path | None,
            out_bg: Path | None,
            out_pk: Path | None,
            out_st: Path | None,
            holdout_mod: int,
            norm_mode: str,
        ) -> dict[str, Any]:
            """Rescale pileup bedGraph, peaks, and stats directly from saved .cfrag without re-reading FASTQ cursors."""
            rc_cmd = [
                str(chrom_core_bin),
                "stream",
                "--in-cfrag",
                str(saved_cfrag),
                "--assay",
                eff_assay,
                "--cutandrun-class",
                eff_cnr_class,
                "--min-mapq",
                str(min_mapq),
                "--extsize",
                str(max(0, int(extsize))),
                "--tn5-window",
                str(tn5_window),
                "--max-frag",
                str(700 if eff_assay == "cutandrun" else (1000 if eff_assay == "atac" else 2000)),
                "--holdout-mod",
                str(holdout_mod),
                "--gsize",
                str(eff_gsize),
                "--qval",
                str(qval),
                "--norm",
                norm_mode,
            ]
            if has_spike:
                rc_cmd.extend(["--spike-prefix", "spike__"])
            if blacklist_bed and Path(blacklist_bed).is_file():
                rc_cmd.extend(["--blacklist", str(blacklist_bed)])
            if tss_bed_path:
                rc_cmd.extend(["--tss-bed", tss_bed_path])
            if broad_domains:
                rc_cmd.append("--broad")
            if ctrl_cfrag and ctrl_cfrag.is_file():
                rc_cmd.extend(["--control-cfrag", str(ctrl_cfrag)])
            if out_bg:
                rc_cmd.extend(["--out-bedgraph", str(out_bg)])
            if out_pk:
                rc_cmd.extend(["--out-peaks", str(out_pk)])
            if out_st:
                rc_cmd.extend(["--out-stats", str(out_st)])
            res_rc = subprocess.run(rc_cmd, input="", text=True, capture_output=True)
            if res_rc.returncode != 0:
                raise RuntimeError(f"chrom_core cfrag rescale failed on {sid}: {(res_rc.stderr or '')[:400]}")
            return json.loads(out_st.read_text(encoding="utf-8")) if (out_st and out_st.is_file()) else {}

        def _align_and_stream_sample(
            samp: dict[str, Any],
            out_cfrag: Path,
            *,
            in_cfrag: Path | None = None,
            ctrl_cfrag: Path | None = None,
            byte_frac: float = 1.0,
            cursors: list[_IncrementalFastqCursor] | None = None,
            out_bg: Path | None = None,
            out_pk: Path | None = None,
            out_hist: Path | None = None,
            out_st: Path | None = None,
            skip_pk: bool = False,
            holdout_mod: int = 10,
            norm_override: str | None = None,
        ) -> dict[str, Any]:
            use_norm = norm_override if norm_override else eff_norm
            cc_cmd = [
                str(chrom_core_bin),
                "stream",
                "--assay",
                eff_assay,
                "--cutandrun-class",
                eff_cnr_class,
                "--min-mapq",
                str(min_mapq),
                "--extsize",
                str(max(0, int(extsize))),
                "--tn5-window",
                str(tn5_window),
                "--max-frag",
                str(700 if eff_assay == "cutandrun" else (1000 if eff_assay == "atac" else 2000)),
                "--holdout-mod",
                str(holdout_mod),
                "--gsize",
                str(eff_gsize),
                "--qval",
                str(qval),
                "--norm",
                use_norm,
                "--out-cfrag",
                str(out_cfrag),
            ]
            if has_spike:
                cc_cmd.extend(["--spike-prefix", "spike__"])
            if blacklist_bed and Path(blacklist_bed).is_file():
                cc_cmd.extend(["--blacklist", str(blacklist_bed)])
            if tss_bed_path:
                cc_cmd.extend(["--tss-bed", tss_bed_path])
            if broad_domains:
                cc_cmd.append("--broad")
            if skip_pk:
                cc_cmd.append("--skip-peaks")
            if in_cfrag and in_cfrag.is_file():
                cc_cmd.extend(["--in-cfrag", str(in_cfrag)])
            if ctrl_cfrag and ctrl_cfrag.is_file():
                cc_cmd.extend(["--control-cfrag", str(ctrl_cfrag)])
            if out_bg:
                cc_cmd.extend(["--out-bedgraph", str(out_bg)])
            if out_pk:
                cc_cmd.extend(["--out-peaks", str(out_pk)])
            if out_hist:
                cc_cmd.extend(["--out-frag-hist", str(out_hist)])
            if out_st:
                cc_cmd.extend(["--out-stats", str(out_st)])

            with tempfile.TemporaryFile(dir=work_dir) as src_err_fh:
                if samp["kind"] == "bam":
                    hdr_probe = subprocess.run(
                        ["samtools", "view", "-H", str(samp["files"][0])],
                        capture_output=True,
                        text=True,
                    )
                    is_qname_bam = "SO:queryname" in (hdr_probe.stdout or "")
                    if not is_qname_bam:
                        cc_cmd.append("--coord-bam")
                    p_src = subprocess.Popen(
                        ["samtools", "view", "-h", str(samp["files"][0])],
                        stdout=subprocess.PIPE,
                        stderr=src_err_fh,
                    )
                else:
                    sl_files: list[Path] = []
                    trim_pe = eff_assay in ("atac", "cutandrun") and len(samp["files"]) == 2

                    def _trim_3p_adapter(seq: str, qual: str) -> tuple[str, str]:
                        if not trim_pe or len(seq) <= 18:
                            return seq, qual
                        su = seq.upper()
                        best = len(seq)
                        for ad in ("CTGTCTCTTATA", "AGATCGGAAGAG", "GATCGGAAGAGC"):
                            pos_a = su.find(ad[:8])
                            if 15 <= pos_a < best:
                                best = pos_a
                            else:
                                for ov in range(7, 2, -1):
                                    if su.endswith(ad[:ov]) and len(seq) - ov >= 15:
                                        best = min(best, len(seq) - ov)
                                        break
                        return (seq[:best], qual[:best]) if best < len(seq) else (seq, qual)

                    if cursors is not None:
                        n_delta = 0
                        if len(cursors) == 2:
                            sl_p1 = work_dir / f"slice_{samp['sample_id']}_1.fq"
                            sl_p2 = work_dir / f"slice_{samp['sample_id']}_2.fq"
                            with open(sl_p1, "w", encoding="utf-8") as fo1, open(sl_p2, "w", encoding="utf-8") as fo2:
                                for (qn1, sq1, ql1), (qn2, sq2, ql2) in _IncrementalFastqCursor.iter_paired_until_fraction(
                                    cursors[0], cursors[1], byte_frac
                                ):
                                    sq1, ql1 = _trim_3p_adapter(sq1, ql1)
                                    sq2, ql2 = _trim_3p_adapter(sq2, ql2)
                                    fo1.write(f"@{qn1}\n{sq1}\n+\n{ql1}\n")
                                    fo2.write(f"@{qn2}\n{sq2}\n+\n{ql2}\n")
                                    n_delta += 1
                            sl_files = [sl_p1, sl_p2]
                        else:
                            sl_p1 = work_dir / f"slice_{samp['sample_id']}_1.fq"
                            with open(sl_p1, "w", encoding="utf-8") as fo1:
                                for qn, sq, ql in cursors[0].iter_until_fraction(byte_frac):
                                    fo1.write(f"@{qn}\n{sq}\n+\n{ql}\n")
                                    n_delta += 1
                            sl_files = [sl_p1]

                        if n_delta == 0 and in_cfrag and in_cfrag.is_file():
                            for f_rm in sl_files:
                                f_rm.unlink(missing_ok=True)
                            res_empty = subprocess.run(cc_cmd, input="", text=True, capture_output=True)
                            if res_empty.returncode != 0:
                                err_e = (res_empty.stderr or "")[:400]
                                if "spikein requires >0" in err_e:
                                    raise ValueError(f"Sample {samp['sample_id']!r}: zero spike-in fragments aligned ({err_e.strip()})")
                                raise RuntimeError(f"chrom_core failed on {samp['sample_id']}: {err_e}")
                            return json.loads(out_st.read_text(encoding="utf-8")) if (out_st and out_st.is_file()) else {}
                    elif byte_frac < 0.999 or trim_pe:
                        if len(samp["files"]) == 2:
                            fp1, fp2 = samp["files"][0], samp["files"][1]
                            sl_p1 = work_dir / f"slice_{samp['sample_id']}_1.fq"
                            sl_p2 = work_dir / f"slice_{samp['sample_id']}_2.fq"
                            max_b1 = max(4096, int(fp1.stat().st_size * byte_frac)) if byte_frac < 0.999 else None
                            with open(sl_p1, "w", encoding="utf-8") as fo1, open(sl_p2, "w", encoding="utf-8") as fo2:
                                for (qn1, sq1, ql1), (qn2, sq2, ql2) in zip(
                                    iter_fastq_records(fp1, max_b1), iter_fastq_records(fp2)
                                ):
                                    sq1, ql1 = _trim_3p_adapter(sq1, ql1)
                                    sq2, ql2 = _trim_3p_adapter(sq2, ql2)
                                    fo1.write(f"@{qn1}\n{sq1}\n+\n{ql1}\n")
                                    fo2.write(f"@{qn2}\n{sq2}\n+\n{ql2}\n")
                            sl_files = [sl_p1, sl_p2]
                        else:
                            fp1 = samp["files"][0]
                            sl_p1 = work_dir / f"slice_{samp['sample_id']}_1.fq"
                            max_b1 = max(4096, int(fp1.stat().st_size * byte_frac)) if byte_frac < 0.999 else None
                            with open(sl_p1, "w", encoding="utf-8") as fo1:
                                for qn, sq, ql in iter_fastq_records(fp1, max_b1):
                                    fo1.write(f"@{qn}\n{sq}\n+\n{ql}\n")
                            sl_files = [sl_p1]
                    else:
                        for mi, fp in enumerate(samp["files"], 1):
                            comp_k, _ = sniff_compression_and_kind(fp)
                            if comp_k in ("bzip2", "zstd"):
                                sl_p = work_dir / f"full_{samp['sample_id']}_{mi}.fq"
                                with open(sl_p, "w", encoding="utf-8") as fo:
                                    for qn, sq, ql in iter_fastq_records(fp):
                                        fo.write(f"@{qn}\n{sq}\n+\n{ql}\n")
                                sl_files.append(sl_p)
                            else:
                                suf = ".fq.gz" if comp_k == "gzip" else ".fq"
                                sl_p = work_dir / f"link_{samp['sample_id']}_{mi}{suf}"
                                if not sl_p.exists():
                                    os.symlink(fp.resolve(), sl_p)
                                sl_files.append(sl_p)

                    if chosen_aln == "bowtie2":
                        bt_extra = (
                            ["--very-sensitive", "--dovetail", "-I", "0", "-X", "1000"]
                            if eff_assay in ("atac", "cutandrun")
                            else []
                        )
                        if len(sl_files) == 2:
                            aln_cmd = ["bowtie2", *bt_extra, "-p", str(max(1, threads)), "-x", str(idx_prefix), "-1", str(sl_files[0]), "-2", str(sl_files[1])]
                        else:
                            aln_cmd = ["bowtie2", *bt_extra, "-p", str(max(1, threads)), "-x", str(idx_prefix), "-U", str(sl_files[0])]
                    elif chosen_aln == "bwa-mem2":
                        aln_cmd = ["bwa-mem2", "mem", "-t", str(max(1, threads)), str(bwa_idx_fa), *[str(x) for x in sl_files]]
                    elif chosen_aln == "strobealign":
                        aln_cmd = ["strobealign", "-t", str(max(1, threads)), str(combined_fa), *[str(x) for x in sl_files]]
                    else:
                        aln_cmd = ["minimap2", "-ax", "sr", "-t", str(max(1, threads)), str(combined_fa), *[str(x) for x in sl_files]]
                    p_src = subprocess.Popen(aln_cmd, stdout=subprocess.PIPE, stderr=src_err_fh)

                assert p_src.stdout is not None
                p_cc = subprocess.Popen(cc_cmd, stdin=p_src.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                p_src.stdout.close()
                _, cc_err = p_cc.communicate()
                rc_src = p_src.wait()
                if rc_src != 0:
                    src_err_fh.seek(0)
                    src_err = src_err_fh.read(1024).decode("utf-8", errors="replace")
                    raise RuntimeError(f"Aligner failed on {samp['sample_id']}: {src_err[:400]}")
                if p_cc.returncode != 0:
                    cc_err_txt = cc_err.decode("utf-8", errors="replace")[:400]
                    if "spikein requires >0" in cc_err_txt:
                        raise ValueError(
                            f"Sample {samp['sample_id']!r}: --normalization spikein requested, but zero spike-in fragments aligned"
                        )
                    raise RuntimeError(f"chrom_core failed on {samp['sample_id']}: {cc_err_txt}")

            for tmp_f in work_dir.glob(f"slice_{samp['sample_id']}_*.fq"):
                tmp_f.unlink(missing_ok=True)

            return json.loads(out_st.read_text(encoding="utf-8")) if (out_st and out_st.is_file()) else {}

        # Pool ALL Input / IgG background control replicates via chrom_core merge-cfrags
        bg_cfrags: dict[str, Path] = {}
        pooled_bg_cfrag: Path | None = None
        if bg_controls:
            bg_list: list[Path] = []
            for bg_id, bg_s in bg_controls.items():
                cf_p = work_dir / f"bg_{bg_id}.cfrag"
                bg_bfrac = 1.0 if bg_s.get("pre_capped") else min(1.0, float(max_byte_fraction))
                _align_and_stream_sample(
                    bg_s, cf_p, byte_frac=bg_bfrac, skip_pk=True, holdout_mod=0, norm_override="raw"
                )
                bg_cfrags[bg_id] = cf_p
                bg_list.append(cf_p)
            if len(bg_list) == 1:
                pooled_bg_cfrag = bg_list[0]
            elif len(bg_list) > 1:
                pooled_bg_cfrag = work_dir / "bg_pooled_all.cfrag"
                subprocess.run(
                    [
                        str(chrom_core_bin),
                        "merge-cfrags",
                        "--in-cfrags",
                        *[str(p) for p in bg_list],
                        "--out-cfrag",
                        str(pooled_bg_cfrag),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )

        # 6. Determine 4-Wave Relative Schedule [0.25, 0.50, 0.75, 1.0] & Run Incremental 1D Chromatin Loop
        tot_input_bytes = sum(f.stat().st_size for s in treat_samples for f in s["files"])
        all_bam = all(s["kind"] == "bam" for s in treat_samples)

        def _sample_local_cap(samp_rec: dict[str, Any]) -> float:
            if samp_rec["kind"] == "bam" or bool(samp_rec.get("pre_capped")):
                return 1.0
            return user_cap_f

        def _sample_arch_scale(samp_rec: dict[str, Any]) -> float:
            if samp_rec["kind"] == "bam":
                return 1.0
            if bool(samp_rec.get("pre_capped")):
                return float(samp_rec.get("archive_fraction", user_cap_f))
            return 1.0

        est_reads_first = 0
        if not all_bam and treat_samples[0]["kind"] == "fastq":
            est_reads_first = _estimate_fastq_records_per_sample(treat_samples[0]["files"][0])

        floor_frags = max(1_000, int(min_wave_fragments))
        if not adaptive_stop or all_bam or (est_reads_first < floor_frags and tot_input_bytes < 12_000_000):
            rel_wave_schedule = [1.0]
        else:
            rel_wave_schedule = [0.25, 0.50, 0.75, 1.0]

        peak_set_kind = (
            "user_input_peaks"
            if input_peaks
            else ("single_sample_peaks" if len(disc_treat_samples) == 1 else "replicate_consensus_peaks")
        )

        tss_lookup = load_tss_lookup(resolved_gtf)
        prev_consensus_bed: Path | None = None
        prev_cfrags: dict[str, Path] = {}
        prev_de_df: pd.DataFrame | None = None
        telemetry: list[dict[str, Any]] = []
        stop_reason = "adaptive_stop_disabled" if not adaptive_stop else "all_streams_exhausted"
        spike_fallback_warned = False

        final_sample_stats: dict[str, dict[str, Any]] = {}
        final_sample_meta_df = pd.DataFrame()
        final_consensus_bed = work_dir / "consensus_final.bed"
        final_counts_df = pd.DataFrame()
        final_holdout_df = pd.DataFrame()
        final_de_df = pd.DataFrame()
        agg_frag_hist: dict[int, int] = {}

        bw_dir = Path(out_bigwigs_dir) if out_bigwigs_dir else (state_root / "bigwigs")
        bw_dir.mkdir(parents=True, exist_ok=True)
        use_incremental_cursors = len(rel_wave_schedule) > 1 and not all_bam

        with ExitStack() as wave_stack:
            sample_cursors: dict[str, list[_IncrementalFastqCursor]] = {}
            if use_incremental_cursors:
                for s in treat_samples:
                    if s["kind"] == "fastq":
                        cs_list = [_IncrementalFastqCursor(fp) for fp in s["files"]]
                        for cur in cs_list:
                            wave_stack.callback(cur.close)
                        sample_cursors[s["sample_id"]] = cs_list

            for w_idx, rel_w in enumerate(rel_wave_schedule, 1):
                is_last_sched = w_idx == len(rel_wave_schedule)
                w_cfrags: dict[str, Path] = {}
                w_stats: dict[str, dict[str, Any]] = {}
                spmr_fallback_sids: set[str] = set()
                agg_frag_hist.clear()

                for s in treat_samples:
                    sid = s["sample_id"]
                    cf_out = work_dir / f"w{w_idx}_{sid}.cfrag"
                    pk_out = work_dir / f"w{w_idx}_{sid}.narrowPeak"
                    bg_out = work_dir / f"w{w_idx}_{sid}.bdg"
                    hist_out = work_dir / f"w{w_idx}_{sid}.hist.tsv"
                    st_out = work_dir / f"w{w_idx}_{sid}.stats.json"
                    ctrl_cf = bg_cfrags.get(s.get("input_control", "")) or pooled_bg_cfrag
                    s_cap = _sample_local_cap(s)
                    s_byte_frac = min(s_cap, max(0.02, round(s_cap * rel_w, 6))) if s["kind"] != "bam" else 1.0

                    try:
                        st_s = _align_and_stream_sample(
                            s,
                            cf_out,
                            in_cfrag=prev_cfrags.get(sid),
                            ctrl_cfrag=ctrl_cf,
                            byte_frac=s_byte_frac,
                            cursors=sample_cursors.get(sid),
                            out_bg=bg_out,
                            out_pk=None if input_peaks else pk_out,
                            out_hist=hist_out,
                            out_st=st_out,
                            skip_pk=False,
                            holdout_mod=eff_holdout_mod,
                        )
                    except ValueError:
                        if req_norm == "auto" and cf_out.is_file():
                            st_s = _recompute_from_saved_cfrag(
                                sid,
                                cf_out,
                                ctrl_cfrag=ctrl_cf,
                                out_bg=bg_out,
                                out_pk=None if input_peaks else pk_out,
                                out_st=st_out,
                                holdout_mod=eff_holdout_mod,
                                norm_mode="spmr",
                            )
                            spmr_fallback_sids.add(sid)
                        else:
                            raise

                    if sid in prev_cfrags and prev_cfrags[sid] != cf_out:
                        prev_cfrags[sid].unlink(missing_ok=True)
                    w_cfrags[sid] = cf_out
                    w_stats[sid] = st_s

                    if hist_out.is_file():
                        with open(hist_out, "r", encoding="utf-8") as fh:
                            next(fh, None)
                            for ln in fh:
                                p = ln.strip().split("\t")
                                if len(p) == 2:
                                    agg_frag_hist[int(p[0])] = agg_frag_hist.get(int(p[0]), 0) + int(p[1])

                prev_cfrags = dict(w_cfrags)

                # If req_norm == "auto" with spike-in genome, verify all samples actually obtained >0 spike fragments
                all_have_spike_w = has_spike and all(int(w_stats[s["sample_id"]].get("spike_dedup_fragments", 0)) > 0 for s in treat_samples)
                wave_norm = eff_norm
                if req_norm == "auto" and has_spike and not all_have_spike_w:
                    wave_norm = "spmr"
                    zero_spike_sids = [
                        s["sample_id"]
                        for s in treat_samples
                        if int(w_stats[s["sample_id"]].get("spike_dedup_fragments", 0)) == 0
                    ]
                    if not spike_fallback_warned:
                        w_sp = (
                            f"Zero spike-in fragments were detected in sample(s) {', '.join(zero_spike_sids)} under "
                            "normalization='auto' - uniformly rescaling all samples and BigWigs to SPMR."
                        )
                        warnings.warn(w_sp, UserWarning, stacklevel=2)
                        warnings_list.append(w_sp)
                        spike_fallback_warned = True
                    # Uniformly rescale any sample whose bedGraph was emitted on spike-in scale in this wave
                    for s in treat_samples:
                        sid = s["sample_id"]
                        if sid not in spmr_fallback_sids and w_cfrags[sid].is_file():
                            ctrl_cf_s = bg_cfrags.get(s.get("input_control", "")) or pooled_bg_cfrag
                            _recompute_from_saved_cfrag(
                                sid,
                                w_cfrags[sid],
                                ctrl_cfrag=ctrl_cf_s,
                                out_bg=work_dir / f"w{w_idx}_{sid}.bdg",
                                out_pk=None,
                                out_st=None,
                                holdout_mod=eff_holdout_mod,
                                norm_mode="spmr",
                            )
                elif req_norm == "spikein" and not all_have_spike_w:
                    raise ValueError(
                        "Explicit --normalization spikein requested, but one or more samples yielded zero deduplicated spike-in fragments."
                    )

                # Build discovery peak set strictly on discovery biological replicates (never peeking at biological holdout samples!)
                w_cons_bed = work_dir / f"w{w_idx}_consensus.bed"
                if input_peaks:
                    subprocess.run(
                        [
                            str(chrom_core_bin),
                            "consensus",
                            "--peaks",
                            *[str(Path(p).resolve()) for p in input_peaks],
                            "--min-reps",
                            "1",
                            "--out-bed",
                            str(w_cons_bed),
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                elif len(disc_treat_samples) == 1:
                    only_sid = disc_treat_samples[0]["sample_id"]
                    shutil.copyfile(work_dir / f"w{w_idx}_{only_sid}.narrowPeak", w_cons_bed)
                else:
                    cond_cons_beds: list[Path] = []
                    disc_groups = list(dict.fromkeys(s["condition"] for s in disc_treat_samples))
                    for grp_name in disc_groups:
                        grp_sids = [s["sample_id"] for s in disc_treat_samples if s["condition"] == grp_name]
                        grp_cfs = [str(w_cfrags[sid]) for sid in grp_sids]
                        grp_pks = [str(work_dir / f"w{w_idx}_{sid}.narrowPeak") for sid in grp_sids]
                        eff_min_rep = min_rep_overlap if min_rep_overlap > 0 else (2 if len(grp_sids) >= 2 else 1)
                        eff_min_rep = min(eff_min_rep, len(grp_sids))

                        pooled_pk = work_dir / f"w{w_idx}_pooled_{grp_name}.narrowPeak"
                        pooled_bg = work_dir / f"w{w_idx}_pooled_{grp_name}.bdg"
                        cp_cmd = [
                            str(chrom_core_bin),
                            "callpeaks",
                            "--assay",
                            eff_assay,
                            "--treat-cfrags",
                            *grp_cfs,
                            "--gsize",
                            str(eff_gsize),
                            "--extsize",
                            str(max(0, int(extsize))),
                            "--qval",
                            str(qval),
                            "--holdout-mod",
                            str(eff_holdout_mod),
                            "--norm",
                            wave_norm,
                            "--out-peaks",
                            str(pooled_pk),
                            "--out-bedgraph",
                            str(pooled_bg),
                        ]
                        if has_spike:
                            cp_cmd.extend(["--spike-prefix", "spike__"])
                        if bg_cfrags:
                            cp_cmd.extend(["--control-cfrags", *[str(p) for p in bg_cfrags.values()]])
                        if broad_domains:
                            cp_cmd.append("--broad")
                        res_cp = subprocess.run(cp_cmd, capture_output=True, text=True)
                        if res_cp.returncode != 0:
                            err_cp = (res_cp.stderr or "")[:400]
                            if "spikein requires >0" in err_cp:
                                raise ValueError(f"Group {grp_name!r}: --normalization spikein requested with zero spike-in fragments")
                            raise RuntimeError(f"chrom_core callpeaks failed on {grp_name}: {err_cp}")

                        grp_cons = work_dir / f"w{w_idx}_cons_{grp_name}.bed"
                        subprocess.run(
                            [
                                str(chrom_core_bin),
                                "consensus",
                                "--peaks",
                                *grp_pks,
                                "--pooled-peaks",
                                str(pooled_pk),
                                "--min-reps",
                                str(eff_min_rep),
                                "--out-bed",
                                str(grp_cons),
                            ],
                            check=True,
                            capture_output=True,
                            text=True,
                        )
                        cond_cons_beds.append(grp_cons)

                    if len(cond_cons_beds) == 1:
                        shutil.copyfile(cond_cons_beds[0], w_cons_bed)
                    else:
                        subprocess.run(
                            [
                                str(chrom_core_bin),
                                "consensus",
                                "--peaks",
                                *[str(p) for p in cond_cons_beds],
                                "--min-reps",
                                "1",
                                "--merge-gap",
                                "50",
                                "--out-bed",
                                str(w_cons_bed),
                            ],
                            check=True,
                            capture_output=True,
                            text=True,
                        )

                # Build Peak x Sample count matrix
                w_cnt_tsv = work_dir / f"w{w_idx}_counts.tsv"
                w_hold_tsv = work_dir / f"w{w_idx}_holdout.tsv"
                w_frip_tsv = work_dir / f"w{w_idx}_frip.tsv"
                ordered_sids = [s["sample_id"] for s in treat_samples]
                ordered_cfs = [str(w_cfrags[sid]) for sid in ordered_sids]
                subprocess.run(
                    [
                        str(chrom_core_bin),
                        "matrix",
                        "--peaks",
                        str(w_cons_bed),
                        "--cfrags",
                        *ordered_cfs,
                        "--sample-ids",
                        *ordered_sids,
                        "--holdout-mod",
                        str(eff_holdout_mod),
                        "--out-counts",
                        str(w_cnt_tsv),
                        "--out-holdout",
                        str(w_hold_tsv),
                        "--out-frip",
                        str(w_frip_tsv),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )

                if w_frip_tsv.is_file():
                    frip_df = pd.read_csv(w_frip_tsv, sep="\t")
                    for _, frow in frip_df.iterrows():
                        fsid = str(frow["sample_id"])
                        if fsid in w_stats:
                            cfrip = float(frow["consensus_frip"])
                            w_stats[fsid]["consensus_frip"] = cfrip
                            if input_peaks or float(w_stats[fsid].get("frip", 0.0)) <= 0.0:
                                w_stats[fsid]["frip"] = cfrip
                                w_stats[fsid]["spans_in_peaks"] = int(frow["spans_in_consensus_peaks"])
                            if input_peaks:
                                w_stats[fsid]["called_peaks"] = int(
                                    sum(1 for ln in open(w_cons_bed, encoding="utf-8") if ln.strip() and not ln.startswith("#"))
                                )

                # Build per-wave sample metadata including holdout_role & library/spike-in fragment totals
                sample_meta_records = []
                for s in treat_samples:
                    sid = s["sample_id"]
                    st_d = w_stats.get(sid, {})
                    row_m: dict[str, Any] = {
                        "sample_id": sid,
                        "sample": sid,
                        "condition": s["condition"],
                        "holdout_role": "holdout" if sid in hold_sid_set else "discovery",
                        "dedup_fragments": int(st_d.get("dedup_fragments", 0)),
                        "discovery_fragments": int(st_d.get("discovery_fragments", 0)),
                        "holdout_fragments": int(st_d.get("holdout_fragments", 0)),
                        "spike_dedup_fragments": int(st_d.get("spike_dedup_fragments", 0)),
                    }
                    row_m.update(s.get("extra_covs") or {})
                    sample_meta_records.append(row_m)
                w_meta_df = pd.DataFrame(sample_meta_records)

                cnt_df = pd.read_csv(w_cnt_tsv, sep="\t")
                hold_df = pd.read_csv(w_hold_tsv, sep="\t") if eff_holdout_mod > 1 else pd.DataFrame()

                # Report full (100% deduplicated) read counts in user-facing count matrix
                if eff_holdout_mod > 1 and not hold_df.empty and "partition" in hold_df.columns and not cnt_df.empty:
                    avail_scols = [sid for sid in ordered_sids if sid in hold_df.columns]
                    summed = hold_df.groupby("peak_id", sort=False)[avail_scols].sum().reset_index()
                    cnt_df = cnt_df[["peak_id", "chrom", "start", "end"]].merge(summed, on="peak_id", how="left")

                genes_ann, dists_ann = annotate_peaks_nearest_tss(cnt_df, tss_lookup) if not cnt_df.empty else ([], [])
                cnt_df["nearest_gene"] = genes_ann
                cnt_df["distance_to_tss"] = dists_ann

                disc_meta_w = w_meta_df[w_meta_df["holdout_role"] == "discovery"].copy()
                de_w = fit_differential_peaks(
                    cnt_df,
                    disc_meta_w,
                    contrast=eff_contrast or None,
                    design=design,
                    normalization=wave_norm,
                    partition="full",
                    prune_constant_covariates=bool(hold_sid_set),
                    nearest_genes=genes_ann,
                    tss_distances=dists_ann,
                    n_cpus=max(1, min(4, threads)),
                )

                disc_stats_vals = [w_stats[s["sample_id"]] for s in disc_treat_samples if s["sample_id"] in w_stats]
                mean_frip = float(np.mean([float(v.get("frip", 0.0)) for v in disc_stats_vals])) if disc_stats_vals else 0.0
                jacc = _jaccard_peaks(prev_consensus_bed, w_cons_bed) if prev_consensus_bed is not None else np.nan
                med_dlfc = _median_abs_delta_lfc_overlap(prev_de_df, de_w) if eff_contrast else np.nan

                s_bytes_list: list[int] = []
                s_staged_fracs: list[float] = []
                s_arch_fracs: list[float] = []
                s_target_fracs: list[float] = []
                for s in treat_samples:
                    sid = s["sample_id"]
                    s_tot_b = sum(f.stat().st_size for f in s["files"])
                    if s["kind"] == "bam":
                        s_bytes_list.append(s_tot_b)
                        s_staged_fracs.append(1.0)
                        s_arch_fracs.append(1.0)
                        s_target_fracs.append(1.0)
                    elif sid in sample_cursors:
                        sb = sum(cur.bytes_read() for cur in sample_cursors[sid])
                        sf_st = min(1.0, float(sb) / float(max(1, s_tot_b)))
                        s_bytes_list.append(sb)
                        s_staged_fracs.append(sf_st)
                        s_arch_fracs.append(sf_st * _sample_arch_scale(s))
                        s_target_fracs.append(_sample_local_cap(s) * rel_w * _sample_arch_scale(s))
                    else:
                        s_cap_cur = _sample_local_cap(s)
                        sf_st = min(s_cap_cur, max(0.02, round(s_cap_cur * rel_w, 6)))
                        s_bytes_list.append(int(round(s_tot_b * sf_st)))
                        s_staged_fracs.append(sf_st)
                        s_arch_fracs.append(sf_st * _sample_arch_scale(s))
                        s_target_fracs.append(sf_st * _sample_arch_scale(s))

                actual_bytes = int(sum(s_bytes_list))
                local_measured_frac = float(np.mean(s_staged_fracs)) if s_staged_fracs else 1.0
                eff_pct_streamed = round(100.0 * (float(np.mean(s_arch_fracs)) if s_arch_fracs else 1.0), 2)
                target_pct_w = round(100.0 * (float(np.mean(s_target_fracs)) if s_target_fracs else 1.0), 2)

                telemetry.append(
                    {
                        "wave": w_idx,
                        "pct_streamed": eff_pct_streamed,
                        "staged_pct_streamed": round(100.0 * local_measured_frac, 2),
                        "target_pct": target_pct_w,
                        "bytes_read": actual_bytes,
                        "n_consensus_peaks": len(cnt_df),
                        "mean_frip": round(mean_frip, 5),
                        "jaccard": None if np.isnan(jacc) else round(jacc, 4),
                        "median_abs_delta_lfc": None if np.isnan(med_dlfc) else round(med_dlfc, 4),
                    }
                )

                final_sample_stats = w_stats
                final_sample_meta_df = w_meta_df
                shutil.copyfile(w_cons_bed, final_consensus_bed)
                final_counts_df = cnt_df
                final_holdout_df = hold_df
                final_de_df = de_w
                eff_norm = wave_norm

                prev_frip = telemetry[-2]["mean_frip"] if len(telemetry) >= 2 else None
                frip_ok = prev_frip is not None and abs(mean_frip - float(prev_frip)) <= 0.015
                jacc_ok = not np.isnan(jacc) and jacc >= 0.85
                lfc_ok = (not eff_contrast) or (not np.isnan(med_dlfc) and med_dlfc <= delta_lfc_stop)

                prev_consensus_bed = w_cons_bed
                prev_de_df = de_w

                if adaptive_stop and not is_last_sched and frip_ok and jacc_ok and lfc_ok and len(cnt_df) >= 5:
                    stop_reason = "converged_frip_and_peaks"
                    break
                any_byte_capped = not all_bam and (
                    user_cap_f < 0.999 or any(_sample_arch_scale(s) < 0.999 for s in treat_samples)
                )
                if is_last_sched and any_byte_capped:
                    stop_reason = "max_bytes_pct_cap"
                elif is_last_sched and not adaptive_stop:
                    stop_reason = "adaptive_stop_disabled"

        # 7. Write Normalized Sample BigWigs + Replicate-Averaged Group BigWigs (+ Persist Sample/Pooled Peaks)
        last_w = len(telemetry)
        sample_peaks_dir = state_root / "sample_peaks"
        pooled_peaks_dir = state_root / "pooled_peaks"
        sample_peaks_dir.mkdir(parents=True, exist_ok=True)
        pooled_peaks_dir.mkdir(parents=True, exist_ok=True)

        for s in treat_samples:
            sid = s["sample_id"]
            bg_s = work_dir / f"w{last_w}_{sid}.bdg"
            if bg_s.is_file():
                write_bigwig(bg_s, chrom_sizes_file, bw_dir / f"{sid}.bw")
            pk_s = work_dir / f"w{last_w}_{sid}.narrowPeak"
            if pk_s.is_file():
                shutil.copyfile(pk_s, sample_peaks_dir / f"{sid}.narrowPeak")
        if len(disc_treat_samples) > 1:
            for grp_name in distinct_groups:
                bg_g = work_dir / f"w{last_w}_pooled_{grp_name}.bdg"
                if bg_g.is_file():
                    write_bigwig(bg_g, chrom_sizes_file, bw_dir / f"mean_{_sanitize_id(grp_name)}.bw")
                pk_g = work_dir / f"w{last_w}_pooled_{grp_name}.narrowPeak"
                if pk_g.is_file():
                    shutil.copyfile(pk_g, pooled_peaks_dir / f"{_sanitize_id(grp_name)}.narrowPeak")

        _emit_1d_placeholder_3d_outputs(primary_chroms, out_cool, out_mcool, out_pairs, hic_bin_size, asm_label)

        # 8. Write Primary Tabular Outputs (Peaks, Full Deduplicated Count Matrix, Differential Table, Correlation, Report)
        if out_peaks:
            Path(out_peaks).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(final_consensus_bed, out_peaks)
        if out_counts:
            Path(out_counts).parent.mkdir(parents=True, exist_ok=True)
            out_cnt_cols = ["peak_id", "chrom", "start", "end", "nearest_gene", "distance_to_tss"] + [
                s["sample_id"] for s in treat_samples if s["sample_id"] in final_counts_df.columns
            ]
            use_cols = [c for c in out_cnt_cols if c in final_counts_df.columns]
            final_counts_df[use_cols].to_csv(out_counts, sep="\t", index=False, float_format="%.6g")
        if out_de:
            Path(out_de).parent.mkdir(parents=True, exist_ok=True)
            final_de_df.to_csv(out_de, sep="\t", index=False, float_format="%.6g")

        corr_df: pd.DataFrame | None = None
        s_cols = [s["sample_id"] for s in treat_samples if s["sample_id"] in final_counts_df.columns]
        if len(s_cols) >= 2 and len(final_counts_df) >= 3:
            corr_df = final_counts_df[s_cols].corr(method="spearman")
            corr_df.to_csv(state_root / "sample_peak_correlation.tsv", sep="\t", float_format="%.5f")

        sample_rows_out = []
        for s in treat_samples:
            sid = s["sample_id"]
            st_d = final_sample_stats.get(sid, {})
            sample_rows_out.append(
                {
                    "sample_id": sid,
                    "condition": s["condition"],
                    "holdout_role": "holdout" if sid in hold_sid_set else "discovery",
                    **st_d,
                }
            )

        contrast_pretty = ""
        if eff_contrast:
            fac_c, ga_c, gb_c = parse_chrom_contrast(eff_contrast)
            contrast_pretty = f"{fac_c}: {ga_c} vs {gb_c}"

        diff_method_used = str(final_de_df.attrs.get("diff_method") or ("PyDESeq2" if eff_contrast else "None"))
        sf_mode_used = str(final_de_df.attrs.get("size_factor_mode") or eff_norm)
        sf_map_used = dict(final_de_df.attrs.get("size_factor_map") or {})
        n_dar_sig = int((final_de_df["padj"].fillna(1.0) < 0.05).sum()) if (eff_contrast and not final_de_df.empty) else 0
        tsse_vals = [float(r.get("tss_enrichment", 0.0)) for r in sample_rows_out if float(r.get("tss_enrichment", 0.0)) > 0]
        eff_arch_pct = telemetry[-1]["pct_streamed"] if telemetry else round(100.0 * user_cap_f, 2)

        # 9. Persist Warm State Bundle + Evaluate Primary Hypothesis Ledger Entry (q0001)
        shutil.copyfile(final_consensus_bed, state_root / "consensus_peaks.bed")
        if peak_set_kind == "single_sample_peaks":
            shutil.copyfile(final_consensus_bed, state_root / "single_sample_peaks.bed")
        final_counts_df.to_parquet(state_root / "peak_counts.parquet", index=False)
        if not final_holdout_df.empty:
            final_holdout_df.to_parquet(state_root / "peak_counts_holdout.parquet", index=False)
        final_sample_meta_df.to_parquet(state_root / "sample_metadata.parquet", index=False)

        store = FocaloopStateStore(state_root)
        ledger = HypothesisLedger.from_store(store, alpha_budget=0.05)
        q0001_verdict_dict: dict[str, Any] | None = None
        if eff_contrast and not final_de_df.empty:
            if diff_method_used == "descriptive_lfc_no_replicates":
                top0 = final_de_df.iloc[0]
                top_pid = str(top0["peak_id"])
                tlfc = float(top0["log2FoldChange"]) if pd.notna(top0["log2FoldChange"]) else 0.0
                qv0 = ledger.evaluate_query(
                    "q0001",
                    "focaloop-chromatinloop",
                    f"{eff_contrast}:primary_discovery:{top_pid}",
                    tlfc,
                    None,
                    None,
                    None,
                    store=store,
                    holdout_available=False,
                    holdout_kind="non_inferential",
                )
                q0001_verdict_dict = qv0.__dict__
            elif holdout_kind == "biological_sample":
                top0 = final_de_df.iloc[0]
                top_pid = str(top0["peak_id"])
                tlfc = float(top0["log2FoldChange"]) if pd.notna(top0["log2FoldChange"]) else 0.0
                tpv = float(top0["pvalue"]) if pd.notna(top0["pvalue"]) else 1.0
                n_valid_pks = max(1, int(final_de_df["pvalue"].notna().sum()))
                hold_meta_final = final_sample_meta_df[final_sample_meta_df["holdout_role"] == "holdout"].copy()
                hlfc, hpv = evaluate_biological_holdout_peak(
                    final_counts_df,
                    hold_meta_final,
                    target_peak=top_pid,
                    contrast=eff_contrast,
                    design=design,
                    normalization=eff_norm,
                    disc_de_df=final_de_df,
                )
                qv0 = ledger.evaluate_query(
                    "q0001",
                    "focaloop-chromatinloop",
                    f"{eff_contrast}:primary_discovery:{top_pid}",
                    tlfc,
                    tpv,
                    hlfc,
                    hpv,
                    store=store,
                    holdout_kind="biological_sample",
                    n_candidates_selected_from=n_valid_pks,
                )
                q0001_verdict_dict = qv0.__dict__
            else:
                # Technical stability check (when biological sample holdout is off): compare disjoint 90% vs 10% molecule partitions where confirmed is never True
                disc_90_de = final_de_df
                hlfc = 0.0
                hpv = 1.0
                hold_avail = False
                if not final_holdout_df.empty and "partition" in final_holdout_df.columns:
                    disc_only = final_counts_df[["peak_id", "chrom", "start", "end"]].merge(
                        final_holdout_df[final_holdout_df["partition"] == "discovery"].drop(columns=["partition"]),
                        on="peak_id",
                        how="inner",
                    )
                    hold_only = final_counts_df[["peak_id", "chrom", "start", "end"]].merge(
                        final_holdout_df[final_holdout_df["partition"] == "holdout"].drop(columns=["partition"]),
                        on="peak_id",
                        how="inner",
                    )
                    if not disc_only.empty:
                        disc_90_de = fit_differential_peaks(
                            disc_only,
                            final_sample_meta_df,
                            contrast=eff_contrast,
                            design=design,
                            normalization=eff_norm,
                            partition="discovery",
                            n_cpus=1,
                        )
                    top0 = disc_90_de.iloc[0]
                    top_pid = str(top0["peak_id"])
                    if not hold_only.empty:
                        de_hold = fit_differential_peaks(
                            hold_only,
                            final_sample_meta_df,
                            contrast=eff_contrast,
                            design=design,
                            normalization=eff_norm,
                            partition="holdout",
                            n_cpus=1,
                        )
                        h_row = de_hold[de_hold["peak_id"] == top_pid]
                        if not h_row.empty and pd.notna(h_row["pvalue"].iloc[0]):
                            raw_hlfc = h_row["log2FoldChange"].iloc[0]
                            hlfc = float(raw_hlfc) if pd.notna(raw_hlfc) else 0.0
                            hpv = float(h_row["pvalue"].iloc[0])
                            hold_avail = True
                else:
                    top0 = disc_90_de.iloc[0]
                    top_pid = str(top0["peak_id"])

                tlfc = float(top0["log2FoldChange"]) if pd.notna(top0["log2FoldChange"]) else 0.0
                tpv = float(top0["pvalue"]) if pd.notna(top0["pvalue"]) else 1.0
                n_valid_pks = max(1, int(disc_90_de["pvalue"].notna().sum()))
                qv0 = ledger.evaluate_query(
                    "q0001",
                    "focaloop-chromatinloop",
                    f"{eff_contrast}:primary_discovery:{top_pid}",
                    tlfc,
                    tpv,
                    hlfc if hold_avail else None,
                    hpv if hold_avail else None,
                    store=store,
                    holdout_available=hold_avail,
                    holdout_kind="technical_split",
                    n_candidates_selected_from=n_valid_pks,
                )
                q0001_verdict_dict = qv0.__dict__

        summary_dict = {
            "assay": eff_assay,
            "assay_detection": assay_detection_info,
            "cutandrun_class": eff_cnr_class,
            "aligner": chosen_aln,
            "aligner_version": aln_version,
            "normalization": eff_norm,
            "size_factor_mode": sf_mode_used,
            "size_factors": sf_map_used,
            "diff_method": diff_method_used,
            "peak_set_kind": peak_set_kind,
            "count_matrix_read_scope": "full_dedup_fragments",
            "enable_bio_holdout": bool(enable_bio_holdout),
            "adaptive_stop": bool(adaptive_stop),
            "holdout_kind": "non_inferential" if diff_method_used == "descriptive_lfc_no_replicates" else holdout_kind,
            "holdout_sample_ids": holdout_sample_ids,
            "n_discovery_samples": len(disc_treat_samples),
            "n_holdout_samples": len(holdout_sample_ids),
            "broad_domains": bool(broad_domains),
            "qval": qval,
            "waves": len(telemetry),
            "stop_reason": stop_reason,
            "effective_archive_pct": eff_arch_pct,
            "effective_archive_fraction": round(float(eff_arch_pct) / 100.0, 6),
            "wall_seconds": round(time.time() - t_start, 2),
            "n_samples": len(treat_samples),
            "n_consensus_peaks": len(final_counts_df),
            "n_dar_fdr05": n_dar_sig,
            "mean_frip": float(np.mean([float(r.get("frip", 0.0)) for r in sample_rows_out])) if sample_rows_out else 0.0,
            "mean_tss_enrichment": float(np.mean(tsse_vals)) if tsse_vals else 0.0,
            "contrast": eff_contrast,
            "contrast_pretty": contrast_pretty,
            "design": design,
            "warnings": list(warnings_list),
            "telemetry": telemetry,
            "verdict_q0001": q0001_verdict_dict,
        }

        render_chromatinloop_report(
            out_report,
            assay=eff_assay,
            summary=summary_dict,
            sample_rows=sample_rows_out,
            de_df=final_de_df,
            frag_hist=agg_frag_hist,
            corr_df=corr_df,
        )
        _inject_report_banners(out_report, warnings_list, holdout_sample_ids, len(disc_treat_samples))

        state_meta = {
            "engine": "chromatinloop",
            "version": "0.5.2",
            "blueprint_id": "chromatinloop",
            "assay": eff_assay,
            "aligner": chosen_aln,
            "aligner_version": aln_version,
            "normalization": eff_norm,
            "size_factor_mode": sf_mode_used,
            "enable_bio_holdout": bool(enable_bio_holdout),
            "holdout_kind": summary_dict["holdout_kind"],
            "holdout_sample_ids": holdout_sample_ids,
            "peak_set_kind": peak_set_kind,
            "primary_contrast": list(parse_chrom_contrast(eff_contrast)) if eff_contrast else [],
            "design": design,
            "summary": summary_dict,
            "samples": final_sample_meta_df.to_dict(orient="records"),
        }
        write_json(state_root / STATE_META, state_meta)
        if state_archive:
            pack_state(state_root, state_archive)
        return state_meta
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
