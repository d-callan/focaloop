#!/usr/bin/env python3
"""Synthesis 5 Driver — Continuous Sub-Consensus WSAF Discovery in CRyPTIC & Lenski 60k-Gen LTEE.

Runs exclusively inside /tmp/focaloop_campaign_work on focaloops-3 (<8 GiB scratch ceiling), with fault-isolated
recursive-bisection chunk execution and atomic per-batch checkpoints:
  - /tmp/focaloop_campaign_work/results/syn5_progress.json
  - /tmp/focaloop_campaign_work/results/cryptic_heteroresistance_hits.tsv
  - /tmp/focaloop_campaign_work/results/mic_vs_wsaf_enrichment.json
  - /tmp/focaloop_campaign_work/results/ltee_12pop_trajectories.tsv
  - /tmp/focaloop_campaign_work/results/ltee_12pop_summary.json
  - /tmp/focaloop_campaign_work/results/focaloop_fst_queries.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

# Ensure local script directory and Focaloop overlay are importable
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

ROOT = Path("/tmp/focaloop_campaign_work")
PY_DEPS = ROOT / "py_deps"
FOCALOOP_SRC = Path("/mnt/vgp_inputs/stream_overlay/src/focaloop")
for p_extra in (PY_DEPS, FOCALOOP_SRC):
    if p_extra.exists() and str(p_extra) not in sys.path:
        sys.path.insert(0, str(p_extra))

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from syn5_annot_and_stats import (  # noqa: E402
    GenomeAnnotator,
    compute_cryptic_enrichment_and_hits,
    compute_ltee_trajectories_and_summary,
    write_mtb_10loci_bed,
)

PY_BIN = Path("/tmp/focaloop_campaign_work/bin/python3")
SHM_LIMIT_GIB = 7.8

MTB_FNA_GZ = ROOT / "refs/mtb_h37rv/GCF_000195955.2_ASM19595v2/GCF_000195955.2_ASM19595v2_genomic.fna.gz"
MTB_GFF_GZ = ROOT / "refs/mtb_h37rv/GCF_000195955.2_ASM19595v2/GCF_000195955.2_ASM19595v2_genomic.gff.gz"
REL_FNA_GZ = ROOT / "refs/ecoli_rel606/GCF_000017985.1_ASM1798v1/GCF_000017985.1_ASM1798v1_genomic.fna.gz"
REL_GFF_GZ = ROOT / "refs/ecoli_rel606/GCF_000017985.1_ASM1798v1/GCF_000017985.1_ASM1798v1_genomic.gff.gz"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{utc_now()}] {msg}", flush=True)


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_df_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, path)


def dir_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                if not os.path.islink(fp):
                    total += os.path.getsize(fp)
            except OSError:
                pass
    return total


def build_child_env(tmp_dir: Path, bin_cache: Path) -> dict[str, str]:
    numba_cache = ROOT / "work/numba_cache"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    bin_cache.mkdir(parents=True, exist_ok=True)
    numba_cache.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PATH"] = f"/tmp/focaloop_campaign_work/bin:{env.get('PATH', '')}"
    env["PYTHONPATH"] = f"{PY_DEPS}:{FOCALOOP_SRC}:{SCRIPT_DIR}"
    env["TMPDIR"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    env["FOCALOOP_BIN_CACHE"] = str(bin_cache)
    env["NUMBA_CACHE_DIR"] = str(numba_cache)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["FOCALOOP_ALLOW_LOCAL_MANIFEST_PATHS"] = "1"
    return env


def sweep_temp_scratch(tmp_dir: Path) -> float:
    """Clean leftover temporary VariationLoop directories and enforce <8 GiB /tmp/focaloop_campaign_work budget."""
    if tmp_dir.exists():
        for child in tmp_dir.iterdir():
            if child.name.startswith(("focaloop_", "tmp")):
                shutil.rmtree(child, ignore_errors=True)
    used_gib = round(dir_bytes(ROOT) / (1024**3), 3)
    if used_gib > SHM_LIMIT_GIB:
        raise RuntimeError(f"Scratch budget exceeded on /tmp/focaloop_campaign_work: {used_gib:.3f} GiB > {SHM_LIMIT_GIB} GiB")
    return used_gib


def prepare_indexed_references(env: dict[str, str]) -> dict[str, Path]:
    """Uncompress and pre-index NC_000962.3 and NC_012967.1 once so workers share indices with zero duplication."""
    idx_dir = ROOT / "refs/indexed"
    idx_dir.mkdir(parents=True, exist_ok=True)
    mtb_fa = idx_dir / "NC_000962.3.fa"
    rel_fa = idx_dir / "NC_012967.1.fa"
    mtb_bed = idx_dir / "mtb_10loci.bed"
    write_mtb_10loci_bed(mtb_bed)

    for gz_src, dst_fa in ((MTB_FNA_GZ, mtb_fa), (REL_FNA_GZ, rel_fa)):
        if not dst_fa.is_file() or dst_fa.stat().st_size == 0:
            log(f"Decompressing {gz_src.name} -> {dst_fa.name}...")
            with gzip.open(gz_src, "rb") as fi, open(dst_fa, "wb") as fo:
                shutil.copyfileobj(fi, fo)
        if not Path(str(dst_fa) + ".fai").is_file():
            subprocess.run(["samtools", "faidx", str(dst_fa)], env=env, check=True)
        if not Path(str(dst_fa) + ".bwt.2bit.64").is_file():
            log(f"Building shared bwa-mem2 index for {dst_fa.name}...")
            subprocess.run(["bwa-mem2", "index", str(dst_fa)], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Pre-compile Focaloop native Logan binaries once before launching concurrent workers
    from focaloop.malariavar import logan_var as LV
    os.environ.update({k: env[k] for k in ("TMPDIR", "FOCALOOP_BIN_CACHE", "PATH")})
    LV.ensure_var_logan_bins()
    return {"mtb_fa": mtb_fa, "rel_fa": rel_fa, "mtb_bed": mtb_bed}


def _resolve_ena_fastq_urls_batch(accs: list[str]) -> dict[str, tuple[str, str]]:
    """Resolve paired-end HTTPS FASTQ URLs from ENA filereport for raw-read confirmation."""
    import requests
    out: dict[str, tuple[str, str]] = {}
    sess = requests.Session()
    for acc in accs:
        for att in range(4):
            try:
                r = sess.get(
                    "https://www.ebi.ac.uk/ena/portal/api/filereport",
                    params={"accession": acc, "result": "read_run", "fields": "run_accession,fastq_ftp", "format": "tsv"},
                    timeout=25.0,
                )
                r.raise_for_status()
                lines = [ln for ln in r.text.strip().splitlines() if ln.strip()]
                if len(lines) >= 2:
                    row = list(csv.DictReader(lines, delimiter="\t"))[0]
                    ftps = [u.strip() for u in (row.get("fastq_ftp") or "").split(";") if u.strip()]
                    r1 = [u for u in ftps if u.endswith("_1.fastq.gz")]
                    r2 = [u for u in ftps if u.endswith("_2.fastq.gz")]
                    if r1 and r2:
                        u1 = "https://" + r1[0].lstrip("/") if not r1[0].startswith("http") else r1[0].replace("http://", "https://")
                        u2 = "https://" + r2[0].lstrip("/") if not r2[0].startswith("http") else r2[0].replace("http://", "https://")
                        out[acc] = (u1, u2)
                break
            except Exception:
                time.sleep(1.0 * (att + 1))
    return out


def run_varloop_once(
    rows: list[dict[str, Any]],
    *,
    ref_fa: Path,
    ref_label: str,
    analysis_mode: str,
    logan_mode: str,
    targets_bed: Path | None,
    threads: int,
    work_dir: Path,
    env: dict[str, str],
) -> tuple[bool, Path, str]:
    """Invoke `focaloop.cli variationloop` on `rows` and return (ok, state_dir, err_tail)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    man_tsv = work_dir / "chunk_manifest.tsv"
    state_dir = work_dir / "state"
    out_vars = work_dir / "variants.tsv"
    out_rep = work_dir / "report.html"
    sub_tmp = work_dir / "tmp"
    sub_tmp.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(rows).to_csv(man_tsv, sep="\t", index=False)
    cmd = [
        str(PY_BIN),
        "-m",
        "focaloop.cli",
        "variationloop",
        "--analysis-mode",
        analysis_mode,
        "--logan-mode",
        logan_mode,
        "--ploidy",
        "haploid",
        "--min-wsaf",
        "0.05",
        "--manifest",
        str(man_tsv),
        "--ref-fasta",
        str(ref_fa),
        "--reference-label",
        ref_label,
        "--threads",
        str(max(1, threads)),
        "--state-dir",
        str(state_dir),
        "--out-variants",
        str(out_vars),
        "--out-report",
        str(out_rep),
    ]
    if targets_bed is not None:
        cmd.extend(["--targets-bed", str(targets_bed)])

    sub_env = env.copy()
    sub_env["TMPDIR"] = str(sub_tmp)
    sub_env["TEMP"] = str(sub_tmp)
    sub_env["TMP"] = str(sub_tmp)

    res = subprocess.run(cmd, env=sub_env, capture_output=True, text=True)
    shutil.rmtree(sub_tmp, ignore_errors=True)
    if res.returncode == 0 and (state_dir / "focaloop_state.json").is_file():
        return True, state_dir, ""
    err_tail = " | ".join((res.stderr or res.stdout or "").strip().splitlines()[-4:])
    return False, state_dir, err_tail


def run_varloop_resilient(
    rows: list[dict[str, Any]],
    *,
    ref_fa: Path,
    ref_label: str,
    analysis_mode: str,
    logan_mode: str,
    targets_bed: Path | None,
    threads: int,
    work_base: Path,
    env: dict[str, str],
    tag: str = "c0",
) -> tuple[list[Path], list[dict[str, str]]]:
    """Run VariationLoop with automatic recursive bisection if any single SRA run is truncated or contaminated."""
    if not rows:
        return [], []
    wdir = work_base / tag
    ok, sdir, err_msg = run_varloop_once(
        rows,
        ref_fa=ref_fa,
        ref_label=ref_label,
        analysis_mode=analysis_mode,
        logan_mode=logan_mode,
        targets_bed=targets_bed,
        threads=threads,
        work_dir=wdir,
        env=env,
    )
    if ok:
        return [sdir], []
    shutil.rmtree(wdir, ignore_errors=True)
    if len(rows) == 1:
        sid = str(rows[0].get("sample_id") or rows[0].get("run_accession") or "unknown")
        log(f"  [QUARANTINE] Sample {sid} failed VariationLoop ({analysis_mode}): {err_msg[:240]}")
        return [], [{"sample_id": sid, "mode": analysis_mode, "reason": err_msg[:300]}]
    mid = len(rows) // 2
    log(f"  [BISECT] Chunk {tag} ({len(rows)} samples) had a failing sample -> splitting {mid} + {len(rows) - mid}")
    s_left, f_left = run_varloop_resilient(
        rows[:mid],
        ref_fa=ref_fa,
        ref_label=ref_label,
        analysis_mode=analysis_mode,
        logan_mode=logan_mode,
        targets_bed=targets_bed,
        threads=threads,
        work_base=work_base,
        env=env,
        tag=f"{tag}L",
    )
    s_right, f_right = run_varloop_resilient(
        rows[mid:],
        ref_fa=ref_fa,
        ref_label=ref_label,
        analysis_mode=analysis_mode,
        logan_mode=logan_mode,
        targets_bed=targets_bed,
        threads=threads,
        work_base=work_base,
        env=env,
        tag=f"{tag}R",
    )
    return s_left + s_right, f_left + f_right


def merge_states_into_batch_checkpoint(state_dirs: list[Path], out_batch_dir: Path) -> dict[str, Any]:
    """Consolidate 1+ chunk state dirs into a compact batch checkpoint directory (variants + nocalls + telemetry + meta)."""
    out_batch_dir.mkdir(parents=True, exist_ok=True)
    v_tables: list[pa.Table] = []
    nc_tables: list[pa.Table] = []
    tel_dfs: list[pd.DataFrame] = []
    samples_meta: list[dict[str, Any]] = []
    ref_label = "reference"
    mode_used = "logan_unitigs"

    for sdir in state_dirs:
        meta = json.loads((sdir / "focaloop_state.json").read_text(encoding="utf-8"))
        ref_label = (meta.get("summary") or {}).get("reference_label", ref_label)
        mode_used = meta.get("mode", mode_used)
        samples_meta.extend(meta.get("samples") or [])
        vpq = sdir / "variants.parquet"
        if vpq.is_file():
            vt = pq.read_table(vpq)
            if vt.num_rows > 0:
                v_tables.append(vt)
        ncpq = sdir / "site_nocalls.parquet"
        if ncpq.is_file():
            nt = pq.read_table(ncpq)
            if nt.num_rows > 0:
                nc_tables.append(nt)
        tpq = sdir / "sample_telemetry.parquet"
        if tpq.is_file():
            tel_dfs.append(pd.read_parquet(tpq))

    var_schema = pa.schema(
        [
            ("sample_id", pa.string()), ("chrom", pa.string()), ("pos", pa.int64()),
            ("ref", pa.string()), ("alt", pa.string()), ("kind", pa.string()),
            ("gt", pa.string()), ("gq", pa.float64()), ("dp", pa.float64()),
            ("ad_ref", pa.float64()), ("ad_alt", pa.string()), ("wsaf", pa.float64()),
            ("qual", pa.float64()), ("source", pa.string()),
        ]
    )
    nc_schema = pa.schema([("chrom", pa.string()), ("pos", pa.int64()), ("sample_id", pa.string())])

    v_comb = pa.concat_tables(v_tables, promote_options="default") if v_tables else pa.Table.from_pydict({f.name: [] for f in var_schema}, schema=var_schema)
    nc_comb = pa.concat_tables(nc_tables, promote_options="default") if nc_tables else pa.Table.from_pydict({f.name: [] for f in nc_schema}, schema=nc_schema)
    pq.write_table(v_comb, str(out_batch_dir / "variants.parquet"), compression="zstd")
    pq.write_table(nc_comb, str(out_batch_dir / "site_nocalls.parquet"), compression="zstd")

    if tel_dfs:
        pd.concat(tel_dfs, ignore_index=True).to_parquet(out_batch_dir / "sample_telemetry.parquet", index=False)
    else:
        pd.DataFrame(columns=["sample", "reads_counted"]).to_parquet(out_batch_dir / "sample_telemetry.parquet", index=False)

    b_meta = {
        "engine": "variationloop",
        "version": "0.5.0",
        "blueprint_id": "variationloop",
        "mode": mode_used,
        "ploidy": "haploid",
        "min_wsaf": 0.05,
        "summary": {
            "mode": mode_used,
            "ploidy": "haploid",
            "min_wsaf": 0.05,
            "reference_label": ref_label,
            "n_samples": len(samples_meta),
            "n_variants": int(v_comb.num_rows),
        },
        "samples": samples_meta,
    }
    atomic_write_json(out_batch_dir / "focaloop_state.json", b_meta)
    return b_meta


def load_combined_variants_from_batches(batch_dirs: list[Path]) -> pd.DataFrame:
    tables = []
    for bd in batch_dirs:
        vp = bd / "variants.parquet"
        if vp.is_file():
            t = pq.read_table(vp)
            if t.num_rows > 0:
                tables.append(t)
    if not tables:
        return pd.DataFrame(columns=["sample_id", "chrom", "pos", "ref", "alt", "kind", "gt", "gq", "dp", "ad_ref", "ad_alt", "wsaf", "qual", "source"])
    return pa.concat_tables(tables, promote_options="default").to_pandas()


def load_done_sample_ids_from_batches(batch_dirs: list[Path]) -> set[str]:
    done: set[str] = set()
    for bd in batch_dirs:
        mp = bd / "focaloop_state.json"
        if mp.is_file():
            m = json.loads(mp.read_text(encoding="utf-8"))
            for s in m.get("samples") or []:
                sid = str(s.get("sample") or s.get("sample_id") or "")
                if sid:
                    done.add(sid)
    return done


def build_queryable_cohort_state(batch_dirs: list[Path], target_state_dir: Path) -> Path:
    """Assemble a queryable Focaloop VariationLoop state directory from completed batch checkpoints."""
    if target_state_dir.exists():
        shutil.rmtree(target_state_dir, ignore_errors=True)
    merge_states_into_batch_checkpoint(batch_dirs, target_state_dir)
    from focaloop.hooks import HypothesisLedger
    from focaloop.state import FocaloopStateStore
    store = FocaloopStateStore(target_state_dir)
    HypothesisLedger.from_store(store, alpha_budget=0.05)
    return target_state_dir


def run_focaloop_fst_queries(
    state_dir: Path,
    queries: list[tuple[str, str, str | None, str | None]],
    out_dir: Path,
    env: dict[str, str],
) -> dict[str, Any]:
    """Execute 0-network-byte `focaloop.cli query --mode fst` contrasts on a VariationLoop state."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for qname, contrast, subset, hypothesis in queries:
        out_tbl = out_dir / f"{qname}.tsv"
        out_verd = out_dir / f"{qname}.json"
        out_html = out_dir / f"{qname}.html"
        cmd = [
            str(PY_BIN),
            "-m",
            "focaloop.cli",
            "query",
            "--state-dir",
            str(state_dir),
            "--mode",
            "fst",
            "--contrast",
            contrast,
            "--n-perm",
            "199",
            "--out-table",
            str(out_tbl),
            "--out-verdict",
            str(out_verd),
            "--out-report",
            str(out_html),
        ]
        if subset:
            cmd.extend(["--subset", subset])
        if hypothesis:
            cmd.extend(["--hypothesis", hypothesis])
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode == 0 and out_verd.is_file():
            vdoc = json.loads(out_verd.read_text(encoding="utf-8"))
            results[qname] = {
                "status": "OK",
                "contrast": contrast,
                "subset": subset,
                "hypothesis": hypothesis,
                "genome_fst": vdoc.get("genome_fst"),
                "pvalue": vdoc.get("pvalue"),
                "informative_sites": vdoc.get("informative_sites"),
                "new_bytes": vdoc.get("new_bytes", 0),
                "wall_seconds": vdoc.get("wall_seconds"),
            }
        else:
            err_t = " | ".join((res.stderr or res.stdout or "").strip().splitlines()[-3:])
            results[qname] = {
                "status": "SKIPPED_OR_EMPTY",
                "contrast": contrast,
                "subset": subset,
                "hypothesis": hypothesis,
                "note": err_t[:240],
            }
    return results


def prefetch_fastq_pairs_aria2c(rows: list[dict[str, Any]], fq_dir: Path, env: dict[str, str]) -> list[dict[str, Any]]:
    """Accelerate transatlantic EBI FASTQ retrieval 15x-25x via multi-connection aria2c HTTP range staging."""
    aria_bin = shutil.which("aria2c", path=env.get("PATH"))
    if not aria_bin or not rows:
        return rows
    fq_dir.mkdir(parents=True, exist_ok=True)
    spec_lines: list[str] = []
    staged_pairs: dict[int, tuple[Path, Path]] = {}

    for idx, r in enumerate(rows):
        sid = str(r.get("sample_id") or f"s{idx}")
        u1 = str(r.get("source_uri_or_srr") or "")
        u2 = str(r.get("mate2_url") or "")
        if not (u1.startswith(("http://", "https://")) and u2.startswith(("http://", "https://"))):
            continue
        # EBI ftp.sra.ebi.ac.uk serves HTTP range requests cleanly without TLS handshake/WAF 403 overhead
        u1_http = u1.replace("https://ftp.sra.ebi.ac.uk/", "http://ftp.sra.ebi.ac.uk/")
        u2_http = u2.replace("https://ftp.sra.ebi.ac.uk/", "http://ftp.sra.ebi.ac.uk/")
        f1_name = f"{idx:03d}_{sid}_R1.fastq.gz"
        f2_name = f"{idx:03d}_{sid}_R2.fastq.gz"
        spec_lines.append(f"{u1_http}\n  dir={fq_dir}\n  out={f1_name}")
        spec_lines.append(f"{u2_http}\n  dir={fq_dir}\n  out={f2_name}")
        staged_pairs[idx] = (fq_dir / f1_name, fq_dir / f2_name)

    if not spec_lines:
        return rows

    aria_in = fq_dir / "aria2_batch.txt"
    aria_in.write_text("\n".join(spec_lines) + "\n", encoding="utf-8")
    subprocess.run(
        [
            aria_bin,
            "--user-agent=focaloop/0.5.0",
            "-i", str(aria_in),
            "-j", "6",
            "-x", "4",
            "-s", "4",
            "-k", "1M",
            "--max-tries=4",
            "--retry-wait=2",
            "--connect-timeout=20",
            "--timeout=60",
            "--auto-file-renaming=false",
            "--allow-overwrite=true",
            "--summary-interval=0",
            "--console-log-level=error",
        ],
        env=env,
        check=False,
    )

    out_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        d = dict(r)
        if idx in staged_pairs:
            p1, p2 = staged_pairs[idx]
            if p1.is_file() and p1.stat().st_size > 500 and p2.is_file() and p2.stat().st_size > 500:
                d["source_uri_or_srr"] = str(p1)
                d["mate2_url"] = str(p2)
        out_rows.append(d)
    return out_rows


def run_parallel_raw_fastq_batch(
    rows: list[dict[str, Any]],
    *,
    ref_fa: Path,
    ref_label: str,
    targets_bed: Path | None,
    work_dir: Path,
    env: dict[str, str],
    n_workers: int = 4,
    threads_per_worker: int = 14,
) -> tuple[list[Path], list[dict[str, str]]]:
    """Pre-stage in <=8-sample waves (<2 GiB scratch) via multi-stream aria2c, align concurrently, and unlink immediately."""
    if not rows:
        return [], []
    all_states: list[Path] = []
    all_failed: list[dict[str, str]] = []
    wave_size = 8
    for w_start in range(0, len(rows), wave_size):
        wave_rows_raw = rows[w_start : w_start + wave_size]
        wave_dir = work_dir / f"wave_{w_start // wave_size:02d}"
        fq_dir = wave_dir / "fq_prefetch"
        try:
            wave_rows = prefetch_fastq_pairs_aria2c(wave_rows_raw, fq_dir, env)
            eff_w = min(n_workers, len(wave_rows))
            sub_chunks: list[list[dict[str, Any]]] = [wave_rows[i::eff_w] for i in range(eff_w)]
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                futs = {
                    pool.submit(
                        run_varloop_resilient,
                        chunk,
                        ref_fa=ref_fa,
                        ref_label=ref_label,
                        analysis_mode="wgs_stream" if targets_bed is not None else "auto",
                        logan_mode="off",
                        targets_bed=targets_bed,
                        threads=threads_per_worker,
                        work_base=wave_dir / f"w{wi}",
                        env=env,
                        tag=f"raw_{wi}",
                    ): wi
                    for wi, chunk in enumerate(sub_chunks)
                    if chunk
                }
                for fut in as_completed(futs):
                    s_list, f_list = fut.result()
                    all_states.extend(s_list)
                    all_failed.extend(f_list)
        finally:
            shutil.rmtree(fq_dir, ignore_errors=True)
    return all_states, all_failed


def select_canary_manifests(cryptic_df: pd.DataFrame, ltee_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically pick 15 diverse quantitative-MIC CRyPTIC isolates and 6 longitudinal LTEE timepoints."""
    # 5 multi-drug / RIF+INH resistant, 5 intermediate/borderline MIC (EMB=I or ETH=I or INH=0.2), 5 pan-susceptible low-MIC
    r_rows = cryptic_df[(cryptic_df["RIF_pheno"] == "R") & (cryptic_df["INH_pheno"] == "R") & (cryptic_df["RIF_qual"] == "HIGH")].head(5)
    i_rows = cryptic_df[
        ((cryptic_df["EMB_pheno"] == "I") | (cryptic_df["ETH_pheno"] == "I") | (cryptic_df["INH_mic_raw"].isin(["0.2", "0.4"])))
        & (~cryptic_df["sample_id"].isin(r_rows["sample_id"]))
    ].head(5)
    s_rows = cryptic_df[
        (cryptic_df["INH_pheno"] == "S")
        & (cryptic_df["RIF_pheno"] == "S")
        & (cryptic_df["EMB_pheno"] == "S")
        & (cryptic_df["LEV_pheno"] == "S")
        & (cryptic_df["INH_mic_raw"].isin(["<=0.025", "0.05"]))
        & (~cryptic_df["sample_id"].isin(r_rows["sample_id"]))
        & (~cryptic_df["sample_id"].isin(i_rows["sample_id"]))
    ].head(5)
    c15 = pd.concat([r_rows, i_rows, s_rows], ignore_index=True)

    # 6 longitudinal LTEE timepoints: Ara-1 (1000, 20000, 50000) and Ara-2 (5000, 30000, 50000)
    want_pairs = [
        ("Ara-1", 1000), ("Ara-1", 20000), ("Ara-1", 50000),
        ("Ara-2", 5000), ("Ara-2", 30000), ("Ara-2", 50000),
    ]
    l_picks = []
    for pop, gen in want_pairs:
        hit = ltee_df[(ltee_df["population"] == pop) & (ltee_df["generation"].astype(int) == int(gen))]
        if not hit.empty:
            l_picks.append(hit.iloc[[0]])
    l6 = pd.concat(l_picks, ignore_index=True)
    return c15, l6


def select_cryptic_raw_confirm_candidates(
    hits_df: pd.DataFrame,
    variants_df: pd.DataFrame,
    cryptic_df: pd.DataFrame,
    max_total: int = 200,
) -> pd.DataFrame:
    """Select discovered 0.08<=WSAF<0.50 heteroresistant candidates + positive/negative controls for raw FASTQ confirmation."""
    chosen_sids: list[str] = []
    seen: set[str] = set()

    def _add(sid_iter, limit: int) -> None:
        cnt = 0
        for s in sid_iter:
            ss = str(s)
            if ss not in seen:
                seen.add(ss)
                chosen_sids.append(ss)
                cnt += 1
                if cnt >= limit or len(chosen_sids) >= max_total:
                    break

    if not hits_df.empty:
        # 1. Priority 1: Unexplained elevated-MIC / R / I isolates with cryptic 0.08<=WSAF<0.50 RAVs
        p1 = hits_df[hits_df["explains_elevated_or_R_mic"] == True]["sample_id"].tolist()  # noqa: E712
        _add(p1, 110)
        # 2. Priority 2: Other 0.08<=WSAF<0.50 RAV carriers across diverse genes (including pncA, Rv0678, rrs, gyrA)
        for g in ["rpoB", "katG", "fabG1", "inhA", "embB", "gyrA", "gyrB", "rrs", "eis", "Rv0678", "pncA"]:
            g_sids = hits_df[(hits_df["is_rav"] == True) & (hits_df["gene"] == g)]["sample_id"].tolist()  # noqa: E712
            _add(g_sids, 8)
        # 3. Any remaining sub-consensus hits up to 150
        _add(hits_df["sample_id"].tolist(), max(0, 150 - len(chosen_sids)))

    # 4. Add 25 consensus-mutant positive controls (WSAF >= 0.80) + 25 pan-susceptible controls for full 0..1 calibration
    if not variants_df.empty:
        cons_sids = variants_df[pd.to_numeric(variants_df["wsaf"], errors="coerce") >= 0.80]["sample_id"].unique().tolist()
        _add(cons_sids, 25)
    pan_s = cryptic_df[
        (cryptic_df["INH_pheno"] == "S") & (cryptic_df["RIF_pheno"] == "S") & (cryptic_df["EMB_pheno"] == "S")
    ]["sample_id"].tolist()
    _add(pan_s, max(1, min(25, max_total - len(chosen_sids))))
    chosen_sids = chosen_sids[:max_total]

    sub = cryptic_df[cryptic_df["sample_id"].isin(set(chosen_sids))].copy()
    log(f"Resolving ENA paired-end FASTQ URLs for {len(sub)} CRyPTIC confirmation isolates...")
    url_map = _resolve_ena_fastq_urls_batch(sub["run_accession"].astype(str).tolist())
    valid_rows = []
    for _, r in sub.iterrows():
        acc = str(r["run_accession"])
        if acc in url_map:
            d = r.to_dict()
            d["source_uri_or_srr"] = url_map[acc][0]
            d["mate2_url"] = url_map[acc][1]
            valid_rows.append(d)
    return pd.DataFrame(valid_rows)


def execute_pipeline(*, canary: bool) -> int:
    t_start = time.time()
    out_root = ROOT / ("results/canary" if canary else "results")
    batch_store = out_root / "batch_checkpoints"
    work_root = ROOT / ("work/canary" if canary else "work/full")
    tmp_dir = work_root / "tmp"
    bin_cache = ROOT / "work/bin_cache"
    out_root.mkdir(parents=True, exist_ok=True)
    batch_store.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    env = build_child_env(tmp_dir, bin_cache)
    refs = prepare_indexed_references(env)

    log("Loading NCBI RefSeq GFF3/FASTA codon & promoter annotators (NC_000962.3 & NC_012967.1)...")
    mtb_annot = GenomeAnnotator(MTB_FNA_GZ, MTB_GFF_GZ, promoter_bp=100)
    rel_annot = GenomeAnnotator(REL_FNA_GZ, REL_GFF_GZ, promoter_bp=100)

    cryptic_full = pd.read_csv(ROOT / "manifests/cryptic_logan_manifest.tsv", sep="\t", dtype=str, keep_default_na=False)
    ltee_full = pd.read_csv(ROOT / "manifests/ltee_12pop_manifest.tsv", sep="\t", dtype=str, keep_default_na=False)
    cdc_path = ROOT / "manifests/cdc_PRJNA1237251_manifest.tsv"
    cdc_full = pd.read_csv(cdc_path, sep="\t", dtype=str, keep_default_na=False) if cdc_path.is_file() else pd.DataFrame()
    if not cdc_full.empty:
        cdc_full["source_uri_or_srr"] = cdc_full["r1_url"]
        cdc_full["mate2_url"] = cdc_full["r2_url"]
        cdc_full["group"] = cdc_full["pINH"].apply(lambda x: f"INH_{x}")

    if canary:
        cryptic_df, ltee_df = select_canary_manifests(cryptic_full, ltee_full)
        cdc_df = cdc_full.head(2).copy() if not cdc_full.empty else pd.DataFrame()
        c_batch_sz = 15
        l_batch_sz = 6
        raw_confirm_cap = 4
    else:
        cryptic_df = cryptic_full
        ltee_df = ltee_full
        cdc_df = cdc_full
        c_batch_sz = 500
        l_batch_sz = 24
        raw_confirm_cap = 200

    c_logan_chunks = [cryptic_df.iloc[i : i + c_batch_sz].copy() for i in range(0, len(cryptic_df), c_batch_sz)]
    l_raw_chunks = [ltee_df.iloc[i : i + l_batch_sz].copy() for i in range(0, len(ltee_df), l_batch_sz)]
    cdc_chunks = [cdc_df.iloc[i : i + 20].copy() for i in range(0, len(cdc_df), 20)] if not cdc_df.empty else []

    # Planned batches: 1 LTEE Logan + N CRyPTIC Logan + Raw confirm batches + CDC batches + M LTEE Raw + 1 Fst Query synthesis
    est_raw_confirm_batches = 1 if canary else 8
    total_batches = 1 + len(c_logan_chunks) + est_raw_confirm_batches + len(cdc_chunks) + len(l_raw_chunks) + 1
    total_samples_planned = len(cryptic_df) + len(ltee_df) + len(cdc_df)

    progress_path = out_root / "syn5_progress.json"
    failed_samples: list[dict[str, str]] = []
    if progress_path.is_file() and not canary:
        prev_p = json.loads(progress_path.read_text(encoding="utf-8"))
        failed_samples = prev_p.get("failed_samples") or []

    c_logan_bdirs: list[Path] = []
    c_raw_bdirs: list[Path] = []
    cdc_bdirs: list[Path] = []
    l_logan_bdirs: list[Path] = []
    l_raw_bdirs: list[Path] = []

    def update_progress(status: str, stage: str, batches_done: int, extra: dict[str, Any] | None = None) -> None:
        shm_gib = sweep_temp_scratch(tmp_dir)
        c_done = len(load_done_sample_ids_from_batches(c_logan_bdirs))
        cr_done = len(load_done_sample_ids_from_batches(c_raw_bdirs))
        cdc_done = len(load_done_sample_ids_from_batches(cdc_bdirs))
        ll_done = len(load_done_sample_ids_from_batches(l_logan_bdirs))
        lr_done = len(load_done_sample_ids_from_batches(l_raw_bdirs))
        doc: dict[str, Any] = {
            "synthesis": "syn5_wsaf",
            "mode": "canary" if canary else "full",
            "status": status,
            "current_stage": stage,
            "updated_at_utc": utc_now(),
            "elapsed_seconds": round(time.time() - t_start, 2),
            "shm_used_gib": shm_gib,
            "shm_limit_gib": SHM_LIMIT_GIB,
            "batches_done": batches_done,
            "batches_total": total_batches,
            "samples_done": c_done + max(ll_done, lr_done) + cdc_done,
            "samples_total": total_samples_planned,
            "phase_counts": {
                "cryptic_logan_done": c_done,
                "cryptic_logan_total": len(cryptic_df),
                "cryptic_raw_confirm_done": cr_done,
                "cdc_PRJNA1237251_raw_done": cdc_done,
                "cdc_PRJNA1237251_total": len(cdc_df),
                "ltee_12pop_logan_done": ll_done,
                "ltee_12pop_raw_fastq_done": lr_done,
                "ltee_12pop_total": len(ltee_df),
                "quarantined_failed_samples": len(failed_samples),
            },
            "failed_samples": failed_samples[-50:],
        }
        if extra:
            doc.update(extra)
        atomic_write_json(progress_path, doc)

    batches_completed = 0
    headline_extra: dict[str, Any] = {}

    # =========================================================================
    # STEP 1: LTEE 12-Population Fast Logan Unitig Pass (All longitudinal runs)
    # =========================================================================
    b_ltee_logan = batch_store / "ltee_logan_all"
    if (b_ltee_logan / "focaloop_state.json").is_file() and not canary:
        log(f"[RESUME] Skipping completed {b_ltee_logan.name}")
    else:
        log(f"[STEP 1] Running VariationLoop (logan_unitigs, haploid, min_wsaf=0.05) on {len(ltee_df)} LTEE runs...")
        l_logan_rows = []
        for _, r in ltee_df.iterrows():
            d = r.to_dict()
            d["source_uri_or_srr"] = r["run_accession"]
            d["mate2_url"] = ""
            l_logan_rows.append(d)
        w_step1 = work_root / "step1_ltee_logan"
        # Run in sub-chunks of 55 for clean fault isolation
        s_dirs_1: list[Path] = []
        for si in range(0, len(l_logan_rows), 55):
            s_part, f_part = run_varloop_resilient(
                l_logan_rows[si : si + 55],
                ref_fa=refs["rel_fa"],
                ref_label="NC_012967.1_REL606",
                analysis_mode="logan_unitigs",
                logan_mode="logan_only",
                targets_bed=None,
                threads=64,
                work_base=w_step1,
                env=env,
                tag=f"ll_{si // 55:02d}",
            )
            s_dirs_1.extend(s_part)
            failed_samples.extend(f_part)
        merge_states_into_batch_checkpoint(s_dirs_1, b_ltee_logan)
        shutil.rmtree(w_step1, ignore_errors=True)
    l_logan_bdirs.append(b_ltee_logan)
    batches_completed += 1

    # Write initial LTEE trajectories from Logan pass immediately
    ll_vars = load_combined_variants_from_batches(l_logan_bdirs)
    ll_done_sids = load_done_sample_ids_from_batches(l_logan_bdirs)
    traj_df, ltee_sum = compute_ltee_trajectories_and_summary(
        ll_vars, ltee_df[ltee_df["sample_id"].isin(ll_done_sids)], rel_annot
    )
    atomic_write_df_tsv(traj_df, out_root / "ltee_12pop_trajectories.tsv")
    atomic_write_json(out_root / "ltee_12pop_summary.json", ltee_sum)
    headline_extra["ltee_headline"] = {
        "source": "logan_unitigs_initial",
        "n_runs": ltee_sum.get("n_runs_processed"),
        "n_trajectory_calls": ltee_sum.get("n_trajectory_variant_timepoints"),
        "mutator_fold_surge": ltee_sum.get("hypermutator_vs_nonmutator_fold_surge"),
    }
    update_progress("RUNNING", "Step 1 complete (LTEE Logan) -> entering Step 2 (CRyPTIC 10-loci Logan)", batches_completed, headline_extra)

    # =========================================================================
    # STEP 2: CRyPTIC Quantitative-MIC 10-Loci Logan Unitig Screen
    # =========================================================================
    for bi, c_chunk in enumerate(c_logan_chunks, 1):
        b_dir = batch_store / f"cryptic_logan_{bi:03d}"
        if (b_dir / "focaloop_state.json").is_file() and not canary:
            log(f"[RESUME] Skipping completed {b_dir.name}")
        else:
            log(f"[STEP 2] CRyPTIC Logan Batch {bi}/{len(c_logan_chunks)} ({len(c_chunk)} isolates)...")
            w_b = work_root / f"step2_b{bi:03d}"
            rows_b = c_chunk.to_dict(orient="records")
            s_dirs_b: list[Path] = []
            # Sub-chunks of 50 isolates for instant fault isolation while running 16 parallel Logan workers inside VariationLoop
            for sj in range(0, len(rows_b), 50):
                sp, fp = run_varloop_resilient(
                    rows_b[sj : sj + 50],
                    ref_fa=refs["mtb_fa"],
                    ref_label="NC_000962.3_H37Rv",
                    analysis_mode="logan_unitigs",
                    logan_mode="logan_only",
                    targets_bed=refs["mtb_bed"],
                    threads=64,
                    work_base=w_b,
                    env=env,
                    tag=f"cl_{sj // 50:02d}",
                )
                s_dirs_b.extend(sp)
                failed_samples.extend(fp)
            merge_states_into_batch_checkpoint(s_dirs_b, b_dir)
            shutil.rmtree(w_b, ignore_errors=True)

        c_logan_bdirs.append(b_dir)
        batches_completed += 1

        # Checkpoint cryptic_heteroresistance_hits.tsv + mic_vs_wsaf_enrichment.json after EVERY batch!
        c_vars_so_far = load_combined_variants_from_batches(c_logan_bdirs)
        c_done_so_far = load_done_sample_ids_from_batches(c_logan_bdirs)
        hits_df, enrich_doc = compute_cryptic_enrichment_and_hits(
            c_vars_so_far,
            cryptic_df[cryptic_df["sample_id"].isin(c_done_so_far)],
            mtb_annot,
        )
        atomic_write_df_tsv(hits_df, out_root / "cryptic_heteroresistance_hits.tsv")
        atomic_write_json(out_root / "mic_vs_wsaf_enrichment.json", enrich_doc)
        headline_extra["cryptic_headline"] = enrich_doc.get("pooled_hypothesis_test", {})
        update_progress(
            "RUNNING",
            f"Step 2 CRyPTIC Logan batch {bi}/{len(c_logan_chunks)} checkpointed",
            batches_completed,
            headline_extra,
        )

    # =========================================================================
    # STEP 3: Raw ENA FASTQ Confirmation of Sub-Consensus Candidates + CDC Cohort
    # =========================================================================
    c_vars_all = load_combined_variants_from_batches(c_logan_bdirs)
    c_done_all = load_done_sample_ids_from_batches(c_logan_bdirs)
    hits_pre, _ = compute_cryptic_enrichment_and_hits(
        c_vars_all, cryptic_df[cryptic_df["sample_id"].isin(c_done_all)], mtb_annot
    )

    cand_raw_manifest_path = out_root / "cryptic_raw_confirm_manifest.tsv"
    if cand_raw_manifest_path.is_file() and not canary:
        cand_raw_df = pd.read_csv(cand_raw_manifest_path, sep="\t", dtype=str, keep_default_na=False)
    else:
        cand_raw_df = select_cryptic_raw_confirm_candidates(hits_pre, c_vars_all, cryptic_df, max_total=raw_confirm_cap)
        if not cand_raw_df.empty:
            atomic_write_df_tsv(cand_raw_df, cand_raw_manifest_path)

    raw_batch_sz = 15 if canary else 25
    c_raw_chunks = [cand_raw_df.iloc[i : i + raw_batch_sz].copy() for i in range(0, len(cand_raw_df), raw_batch_sz)] if not cand_raw_df.empty else []
    # Adjust total_batches to exact dynamic count
    total_batches = 1 + len(c_logan_chunks) + len(c_raw_chunks) + len(cdc_chunks) + len(l_raw_chunks) + 1

    for rbi, r_chunk in enumerate(c_raw_chunks, 1):
        rb_dir = batch_store / f"cryptic_raw_confirm_{rbi:02d}"
        if (rb_dir / "focaloop_state.json").is_file() and not canary:
            log(f"[RESUME] Skipping completed {rb_dir.name}")
        else:
            log(f"[STEP 3A] CRyPTIC Raw-FASTQ Confirmation Batch {rbi}/{len(c_raw_chunks)} ({len(r_chunk)} isolates)...")
            w_rb = work_root / f"step3a_r{rbi:02d}"
            s_dirs_r, f_r = run_parallel_raw_fastq_batch(
                r_chunk.to_dict(orient="records"),
                ref_fa=refs["mtb_fa"],
                ref_label="NC_000962.3_H37Rv",
                targets_bed=refs["mtb_bed"],
                work_dir=w_rb,
                env=env,
                n_workers=2 if canary else 4,
                threads_per_worker=14,
            )
            failed_samples.extend(f_r)
            merge_states_into_batch_checkpoint(s_dirs_r, rb_dir)
            shutil.rmtree(w_rb, ignore_errors=True)
        c_raw_bdirs.append(rb_dir)
        batches_completed += 1

        raw_conf_vars = load_combined_variants_from_batches(c_raw_bdirs)
        hits_df, enrich_doc = compute_cryptic_enrichment_and_hits(
            c_vars_all,
            cryptic_df[cryptic_df["sample_id"].isin(c_done_all)],
            mtb_annot,
            raw_confirm_df=raw_conf_vars,
        )
        atomic_write_df_tsv(hits_df, out_root / "cryptic_heteroresistance_hits.tsv")
        atomic_write_json(out_root / "mic_vs_wsaf_enrichment.json", enrich_doc)
        headline_extra["logan_vs_raw_mtb"] = enrich_doc.get("logan_vs_raw_fastq_validation", {})
        update_progress(
            "RUNNING",
            f"Step 3A CRyPTIC raw-FASTQ batch {rbi}/{len(c_raw_chunks)} checkpointed",
            batches_completed,
            headline_extra,
        )

    for cdi, cd_chunk in enumerate(cdc_chunks, 1):
        cd_dir = batch_store / f"cdc_raw_{cdi:02d}"
        if (cd_dir / "focaloop_state.json").is_file() and not canary:
            log(f"[RESUME] Skipping completed {cd_dir.name}")
        else:
            log(f"[STEP 3B] CDC PRJNA1237251 Raw-FASTQ Batch {cdi}/{len(cdc_chunks)} ({len(cd_chunk)} isolates)...")
            w_cd = work_root / f"step3b_cdc{cdi:02d}"
            s_dirs_cd, f_cd = run_parallel_raw_fastq_batch(
                cd_chunk.to_dict(orient="records"),
                ref_fa=refs["mtb_fa"],
                ref_label="NC_000962.3_H37Rv",
                targets_bed=refs["mtb_bed"],
                work_dir=w_cd,
                env=env,
                n_workers=2 if canary else 4,
                threads_per_worker=14,
            )
            failed_samples.extend(f_cd)
            merge_states_into_batch_checkpoint(s_dirs_cd, cd_dir)
            shutil.rmtree(w_cd, ignore_errors=True)
        cdc_bdirs.append(cd_dir)
        batches_completed += 1

        raw_conf_vars = load_combined_variants_from_batches(c_raw_bdirs)
        cdc_vars = load_combined_variants_from_batches(cdc_bdirs)
        cdc_done_sids = load_done_sample_ids_from_batches(cdc_bdirs)
        hits_df, enrich_doc = compute_cryptic_enrichment_and_hits(
            c_vars_all,
            cryptic_df[cryptic_df["sample_id"].isin(c_done_all)],
            mtb_annot,
            raw_confirm_df=raw_conf_vars,
            cdc_variants_df=cdc_vars,
            cdc_manifest_df=cdc_df[cdc_df["sample_id"].isin(cdc_done_sids)],
        )
        atomic_write_df_tsv(hits_df, out_root / "cryptic_heteroresistance_hits.tsv")
        atomic_write_json(out_root / "mic_vs_wsaf_enrichment.json", enrich_doc)
        update_progress(
            "RUNNING",
            f"Step 3B CDC PRJNA1237251 batch {cdi}/{len(cdc_chunks)} checkpointed",
            batches_completed,
            headline_extra,
        )

    # =========================================================================
    # STEP 4: LTEE 12-Population Full Raw ENA Paired-End FASTQ Streaming
    # =========================================================================
    for lbi, l_chunk in enumerate(l_raw_chunks, 1):
        lb_dir = batch_store / f"ltee_raw_{lbi:02d}"
        if (lb_dir / "focaloop_state.json").is_file() and not canary:
            log(f"[RESUME] Skipping completed {lb_dir.name}")
        else:
            log(f"[STEP 4] LTEE 12-Pop Raw-FASTQ Batch {lbi}/{len(l_raw_chunks)} ({len(l_chunk)} longitudinal runs)...")
            w_lb = work_root / f"step4_l{lbi:02d}"
            l_rows_raw = []
            for _, r in l_chunk.iterrows():
                d = r.to_dict()
                d["source_uri_or_srr"] = r["r1_url"]
                d["mate2_url"] = r["r2_url"]
                l_rows_raw.append(d)
            s_dirs_l, f_l = run_parallel_raw_fastq_batch(
                l_rows_raw,
                ref_fa=refs["rel_fa"],
                ref_label="NC_012967.1_REL606",
                targets_bed=None,
                work_dir=w_lb,
                env=env,
                n_workers=3 if canary else 4,
                threads_per_worker=14,
            )
            failed_samples.extend(f_l)
            merge_states_into_batch_checkpoint(s_dirs_l, lb_dir)
            shutil.rmtree(w_lb, ignore_errors=True)
        l_raw_bdirs.append(lb_dir)
        batches_completed += 1

        # Update LTEE trajectories combining completed raw-FASTQ batches (and Logan fallback for not-yet-run batches)
        lr_vars = load_combined_variants_from_batches(l_raw_bdirs)
        lr_done = load_done_sample_ids_from_batches(l_raw_bdirs)
        rem_logan = ll_vars[~ll_vars["sample_id"].astype(str).isin(lr_done)]
        hybrid_ltee_vars = pd.concat([lr_vars, rem_logan], ignore_index=True)
        active_sids = lr_done | ll_done_sids
        traj_df, ltee_sum = compute_ltee_trajectories_and_summary(
            hybrid_ltee_vars,
            ltee_df[ltee_df["sample_id"].isin(active_sids)],
            rel_annot,
            logan_variants_df=ll_vars[ll_vars["sample_id"].astype(str).isin(lr_done)],
        )
        atomic_write_df_tsv(traj_df, out_root / "ltee_12pop_trajectories.tsv")
        atomic_write_json(out_root / "ltee_12pop_summary.json", ltee_sum)
        headline_extra["ltee_headline"] = {
            "source": "raw_fastq_plus_logan_validation",
            "n_raw_runs_done": len(lr_done),
            "n_trajectory_calls": ltee_sum.get("n_trajectory_variant_timepoints"),
            "mutator_fold_surge": ltee_sum.get("hypermutator_vs_nonmutator_fold_surge"),
            "logan_vs_raw_polyclonal": ltee_sum.get("logan_vs_raw_fastq_polyclonal_concordance"),
        }
        update_progress(
            "RUNNING",
            f"Step 4 LTEE raw-FASTQ batch {lbi}/{len(l_raw_chunks)} checkpointed",
            batches_completed,
            headline_extra,
        )

    # =========================================================================
    # STEP 5: Zero-Byte Warm `Focaloop Query --mode fst` Contrasts
    # =========================================================================
    log("[STEP 5] Running zero-new-byte Focaloop Query (--mode fst) across CRyPTIC and 12-population LTEE states...")
    fst_out_dir = out_root / "fst_queries"
    ltee_state_dir = build_queryable_cohort_state(l_raw_bdirs, work_root / "ltee_merged_state")
    cryptic_state_dir = build_queryable_cohort_state(c_logan_bdirs, work_root / "cryptic_merged_state")

    ltee_queries: list[tuple[str, str, str | None, str | None]] = [
        ("ltee_late_vs_early_epoch", "epoch:late_40k_60k:early_500_10k", None, None),
        ("ltee_ara2_vs_ara1", "population_id:Araneg2:Araneg1", None, None),
    ]
    if not canary:
        ltee_queries.extend(
            [
                ("ltee_hypermutator_vs_nonmutator", "mutator_status:hypermutator:non_mutator", None, None),
                ("ltee_ara2_coexistence_vs_canonical", "ecotype:S_L_coexistence:canonical_sweep", None, None),
                ("ltee_ara_minus_vs_plus", "ara_marker:Ara_minus:Ara_plus", None, None),
                ("ltee_pykF_locus_zoom", "epoch:late_40k_60k:early_500_10k", None, "NC_012967.1:1732500-1735000"),
                ("ltee_spoT_locus_zoom", "epoch:late_40k_60k:early_500_10k", None, "NC_012967.1:3760000-3763500"),
                ("ltee_topA_locus_zoom", "epoch:late_40k_60k:early_500_10k", None, "NC_012967.1:1329000-1332500"),
            ]
        )

    cryptic_queries: list[tuple[str, str, str | None, str | None]] = [
        ("cryptic_rif_R_vs_S", "RIF_pheno:R:S", None, None),
        ("cryptic_inh_R_vs_S", "INH_pheno:R:S", None, None),
    ]
    if not canary:
        cryptic_queries.extend(
            [
                ("cryptic_emb_R_vs_S", "EMB_pheno:R:S", None, None),
                ("cryptic_lev_R_vs_S", "LEV_pheno:R:S", None, None),
                ("cryptic_lineage2_vs_lineage4", "lineage:Lineage_2:Lineage_4", None, None),
            ]
        )

    q_ltee_res = run_focaloop_fst_queries(ltee_state_dir, ltee_queries, fst_out_dir, env)
    q_cryptic_res = run_focaloop_fst_queries(cryptic_state_dir, cryptic_queries, fst_out_dir, env)
    shutil.rmtree(ltee_state_dir, ignore_errors=True)
    shutil.rmtree(cryptic_state_dir, ignore_errors=True)

    fst_doc = {"ltee_fst_queries": q_ltee_res, "cryptic_fst_queries": q_cryptic_res}
    atomic_write_json(out_root / "focaloop_fst_queries.json", fst_doc)
    batches_completed += 1
    headline_extra["focaloop_fst_queries"] = fst_doc
    update_progress("COMPLETED", "All Synthesis 5 batches and zero-byte Fst queries completed", batches_completed, headline_extra)

    if canary and failed_samples:
        log(f"[CANARY ERROR] {len(failed_samples)} sample(s) failed during canary: {failed_samples}")
        return 1

    log(f"[DONE] Synthesis 5 ({'CANARY' if canary else 'FULL'}) completed cleanly in {time.time() - t_start:.1f}s.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--canary", action="store_true", help="Run 15-isolate CRyPTIC + 6-timepoint LTEE verification canary")
    grp.add_argument("--full", action="store_true", help="Run full checkpointed weekend Synthesis 5 discovery queue")
    args = ap.parse_args()
    return execute_pipeline(canary=bool(args.canary))


if __name__ == "__main__":
    sys.exit(main())
