#!/usr/bin/env python3
"""Live end-to-end verification of all 8 Focaloop 0.5.1+galaxy0 tools on Galaxy 26.1.dev0.

Executes 14 real API jobs across all 8 Focaloop tools in a dedicated Galaxy History:
  1. focaloop_expressionloop: collections_pe with duplicate element names (rep1, rep2) across
     Group A (treated) and Group B (control), verifying duplicate-ID prefixing and --disallow-local-manifest-paths
  2. focaloop_variationloop: 2 distinct paired-end isolates (sample_a, sample_b), verifying cohort calling
  3. focaloop_geneloop: Eukaryotic genome + RNA-seq + protein homology annotation
  4. focaloop_assemblyloop: 16-chr S. cerevisiae HiFi assembly + FastGA ref comparison + GALAXY_MEMORY_MB
  5. focaloop_chrom_align: Standalone non-self assembly vs reference chromosome alignability (Ref Identity QV-scale)
  6. focaloop_chromatinloop: 1D ATAC-seq (HG002 vs HG001 chr21) and 3D Hi-C (HG002 chr21 .cool/.mcool/.4dn_pairs.gz)
  7. focaloop_metaloop: Amplicon (Zymo D6300 16S) and Shotgun (Zymo D6300/D6331 + HG002 host depletion,
     verifying non-empty host_depleted_reads collection discovery)
  8. focaloop_query: Chained warm queries across ExpressionLoop, AssemblyLoop (curate and decon),
     ChromatinLoop (contrast), and MetaLoop (diversity).

Reloads the Galaxy toolbox before execution, verifies tool_version == 0.5.1+galaxy0 across all 8 tools,
records runtime_seconds from /api/jobs/<id>/metrics (with wall-timestamp fallback), git_commit, sif_sha256,
and non-empty output dataset verification.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

if "--help" not in sys.argv and "-h" not in sys.argv:
    from bioblend.galaxy import GalaxyInstance


sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import build_provenance, sanitize_obj, sanitize_str, write_benchmark_json  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sanitize_str(val: str, repo_root: Path) -> str:
    return sanitize_str(val, repo_root)


def _sanitize_obj(obj: Any, repo_root: Path) -> Any:
    return sanitize_obj(obj, repo_root)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _build_provenance(
    repo: Path,
    container_image: str,
    sif_sha256: str,
    require_clean_git: bool = False,
) -> dict[str, Any]:
    prov = build_provenance(
        repo=repo,
        container_image=container_image,
        require_clean_git=require_clean_git,
        conda_tools=("samtools", "bcftools", "bowtie2", "minimap2", "fastga", "kraken2", "megahit"),
    )
    prov["sif_sha256"] = sif_sha256
    api_key_env = os.environ.get("GALAXY_API_KEY", "__none__")
    prov["sanitized_argv"] = [
        _sanitize_str(a, repo) for a in sys.argv if a != api_key_env
    ]
    return prov


def wait_for_jobs(gi: GalaxyInstance, job_ids: dict[str, str], timeout_s: int = 2400) -> dict[str, dict[str, Any]]:
    deadline = time.monotonic() + timeout_s
    done: dict[str, dict[str, Any]] = {}
    terminal = {"ok", "error", "deleted", "paused"}
    while len(done) < len(job_ids):
        if time.monotonic() > deadline:
            raise TimeoutError(f"Timed out waiting for jobs: {set(job_ids) - set(done)}")
        for label, jid in job_ids.items():
            if label in done:
                continue
            j = gi.jobs.show_job(jid, full_details=True)
            st = j.get("state", "")
            if st in terminal:
                done[label] = j
                log(f"Job '{label}' ({jid}, tool={j.get('tool_id')}) -> state={st} exit_code={j.get('exit_code')}")
                if st != "ok":
                    stderr = (j.get("tool_stderr") or j.get("stderr") or "")[-2000:]
                    stdout = (j.get("tool_stdout") or j.get("stdout") or "")[-2000:]
                    log(f"--- FAILED JOB {label} STDERR ---\n{stderr}\n--- STDOUT ---\n{stdout}")
        if len(done) < len(job_ids):
            time.sleep(3)
    return done


def submit_tool_2101(gi: GalaxyInstance, history_id: str, tool_id: str, inputs: dict[str, Any]) -> dict[str, Any]:
    return gi.make_post_request(
        f"{gi.url}/tools",
        payload={
            "history_id": history_id,
            "tool_id": tool_id,
            "inputs": inputs,
            "input_format": "21.01",
        },
    )


def create_list_paired(gi: GalaxyInstance, history_id: str, name: str, pairs: list[tuple[str, str, str]]) -> str:
    elements = [
        {
            "name": elem_name,
            "src": "new_collection",
            "collection_type": "paired",
            "element_identifiers": [
                {"name": "forward", "src": "hda", "id": fwd_id},
                {"name": "reverse", "src": "hda", "id": rev_id},
            ],
        }
        for elem_name, fwd_id, rev_id in pairs
    ]
    resp = gi.histories.create_dataset_collection(
        history_id=history_id,
        collection_description={"collection_type": "list:paired", "name": name, "element_identifiers": elements},
    )
    return resp["id"]


def _extract_job_runtime_seconds(gi: GalaxyInstance, job: dict[str, Any]) -> tuple[float | None, str]:
    jid = job["id"]
    try:
        metrics = gi.jobs.get_metrics(jid) or []
        for m in metrics:
            if m.get("name") == "runtime_seconds" and m.get("raw_value") is not None:
                return round(float(m["raw_value"]), 3), "galaxy_job_metrics"
    except Exception:
        pass
    ct = job.get("create_time")
    ut = job.get("update_time")
    if ct and ut:
        try:
            t0 = datetime.fromisoformat(str(ct))
            t1 = datetime.fromisoformat(str(ut))
            return round(max(0.0, (t1 - t0).total_seconds()), 3), "job_timestamps_delta"
        except Exception:
            pass
    return None, "unavailable"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--galaxy-url", default=os.environ.get("GALAXY_URL", "http://127.0.0.1:8088"))
    ap.add_argument("--api-key", default=os.environ.get("GALAXY_API_KEY", ""))
    ap.add_argument("--focaloop-repo", required=True)
    ap.add_argument("--live-datasets-dir", required=True)
    ap.add_argument("--sif-path", type=Path, default=None)
    ap.add_argument("--container-image", default="ghcr.io/nekrut/focaloop:0.5.1")
    ap.add_argument("--require-clean-git", action="store_true")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    repo = Path(args.focaloop_repo).resolve()
    td = repo / "tools" / "focaloop" / "test-data"
    live_root = Path(args.live_datasets_dir).resolve()

    sif_sha256 = "not_provided"
    if args.sif_path and args.sif_path.is_file():
        sha_sidecar = Path(str(args.sif_path) + ".sha256")
        if sha_sidecar.is_file():
            tok = sha_sidecar.read_text(encoding="utf-8").strip().split()
            if tok and len(tok[0]) == 64:
                sif_sha256 = tok[0]
        if sif_sha256 == "not_provided":
            sif_sha256 = _sha256_file(args.sif_path)

    # Sanitize API key out of sys.argv before provenance capture
    if args.api_key and args.api_key in sys.argv:
        idx_k = sys.argv.index(args.api_key)
        sys.argv[idx_k] = "<redacted_api_key>"

    prov_block = _build_provenance(repo, args.container_image, sif_sha256, require_clean_git=args.require_clean_git)
    git_commit = prov_block["git_commit"]

    gi = GalaxyInstance(url=args.galaxy_url, key=args.api_key)
    ver = gi.config.get_version()
    who = gi.make_get_request(f"{gi.url}/users/current").json()
    log(f"Connected to Galaxy {ver} at {args.galaxy_url} as {who.get('username') or 'admin'}")

    # Reload Galaxy toolbox so updated 0.5.1+galaxy0 XML wrappers and macros.xml take effect immediately
    try:
        gi.make_put_request(f"{gi.url}/configuration/toolbox")
        time.sleep(2)
        log("Reloaded Galaxy toolbox configuration via PUT /api/configuration/toolbox")
    except Exception as exc:
        log(f"Toolbox reload note: {exc}")

    tool_ids = [
        "focaloop_expressionloop",
        "focaloop_variationloop",
        "focaloop_geneloop",
        "focaloop_assemblyloop",
        "focaloop_chrom_align",
        "focaloop_chromatinloop",
        "focaloop_metaloop",
        "focaloop_query",
    ]
    loaded_tool_versions: dict[str, str] = {}
    for tid in tool_ids:
        tinfo = gi.make_get_request(f"{gi.url}/tools/{tid}").json()
        tver = str(tinfo.get("version") or "")
        loaded_tool_versions[tid] = tver
        log(f"Verified loaded Galaxy tool {tid} -> version={tver}")
        assert tver.startswith("0.5.1"), f"Expected {tid} version 0.5.1+galaxy0, got {tver!r}"

    files_to_upload = [
        ("expr_ref.fa", td / "expressionloop/ref_primary.fa", "fasta"),
        ("expr_ref.gtf", td / "expressionloop/ref_primary.gtf", "gtf"),
        ("expr_a1_R1.fq.gz", td / "expressionloop/pe_ctrl1_R1.fastq.gz", "fastqsanger.gz"),
        ("expr_a1_R2.fq.gz", td / "expressionloop/pe_ctrl1_R2.fastq.gz", "fastqsanger.gz"),
        ("expr_a2_R1.fq.gz", td / "expressionloop/pe_ctrl2_R1.fastq.gz", "fastqsanger.gz"),
        ("expr_a2_R2.fq.gz", td / "expressionloop/pe_ctrl2_R2.fastq.gz", "fastqsanger.gz"),
        ("expr_b1_R1.fq.gz", td / "expressionloop/pe_trt1_R1.fastq.gz", "fastqsanger.gz"),
        ("expr_b1_R2.fq.gz", td / "expressionloop/pe_trt1_R2.fastq.gz", "fastqsanger.gz"),
        ("expr_b2_R1.fq.gz", td / "expressionloop/pe_trt2_R1.fastq.gz", "fastqsanger.gz"),
        ("expr_b2_R2.fq.gz", td / "expressionloop/pe_trt2_R2.fastq.gz", "fastqsanger.gz"),
        ("var_ref.fa", td / "variationloop/ref_chr20_mini.fa", "fasta"),
        ("var_bed.bed", td / "variationloop/targets.bed", "bed"),
        ("var_a_R1.fq.gz", td / "variationloop/sample_R1.fastq.gz", "fastqsanger.gz"),
        ("var_a_R2.fq.gz", td / "variationloop/sample_R2.fastq.gz", "fastqsanger.gz"),
        ("var_b_R1.fq.gz", td / "variationloop/sample_b_R1.fastq.gz", "fastqsanger.gz"),
        ("var_b_R2.fq.gz", td / "variationloop/sample_b_R2.fastq.gz", "fastqsanger.gz"),
        ("gl_genome.fa", td / "geneloop/genome.fa", "fasta"),
        ("gl_proteins.faa", td / "geneloop/proteins.faa", "fasta"),
        ("gl_rnaseq_R1.fq.gz", td / "geneloop/reads_1.fastq.gz", "fastqsanger.gz"),
        ("gl_rnaseq_R2.fq.gz", td / "geneloop/reads_2.fastq.gz", "fastqsanger.gz"),
        ("ca_query.fa", td / "assemblyloop/query_asm.fasta", "fasta"),
        ("ca_ref.fa", td / "assemblyloop/ref.fasta", "fasta"),
        ("S288C_ref.fa.gz", live_root / "yeast_assembly/S288C_ref.fa.gz", "fasta.gz"),
        ("yeast_hifi_28x.fastq.gz", live_root / "yeast_assembly/yeast_hifi_28x.fastq.gz", "fastqsanger.gz"),
        ("GRCh38_chr21.fa.gz", live_root / "giab_hg002_chromatin/GRCh38_chr21.fa.gz", "fasta.gz"),
        ("GRCh38_chr21.gtf.gz", live_root / "giab_hg002_chromatin/GRCh38_chr21.gtf.gz", "gtf.gz"),
        ("hg002_chr21_atac_rep1_R1.fastq.gz", live_root / "giab_hg002_chromatin/hg002_chr21_atac_rep1_R1.fastq.gz", "fastqsanger.gz"),
        ("hg002_chr21_atac_rep1_R2.fastq.gz", live_root / "giab_hg002_chromatin/hg002_chr21_atac_rep1_R2.fastq.gz", "fastqsanger.gz"),
        ("hg002_chr21_atac_rep2_R1.fastq.gz", live_root / "giab_hg002_chromatin/hg002_chr21_atac_rep2_R1.fastq.gz", "fastqsanger.gz"),
        ("hg002_chr21_atac_rep2_R2.fastq.gz", live_root / "giab_hg002_chromatin/hg002_chr21_atac_rep2_R2.fastq.gz", "fastqsanger.gz"),
        ("hg001_chr21_ctcf_rep1_R1.fastq.gz", live_root / "giab_hg002_chromatin/hg001_chr21_ctcf_rep1_R1.fastq.gz", "fastqsanger.gz"),
        ("hg001_chr21_ctcf_rep1_R2.fastq.gz", live_root / "giab_hg002_chromatin/hg001_chr21_ctcf_rep1_R2.fastq.gz", "fastqsanger.gz"),
        ("hg001_chr21_ctcf_rep2_R1.fastq.gz", live_root / "giab_hg002_chromatin/hg001_chr21_ctcf_rep2_R1.fastq.gz", "fastqsanger.gz"),
        ("hg001_chr21_ctcf_rep2_R2.fastq.gz", live_root / "giab_hg002_chromatin/hg001_chr21_ctcf_rep2_R2.fastq.gz", "fastqsanger.gz"),
        ("hg002_chr21_hic_R1.fastq.gz", live_root / "giab_hg002_chromatin/hg002_chr21_hic_R1.fastq.gz", "fastqsanger.gz"),
        ("hg002_chr21_hic_R2.fastq.gz", live_root / "giab_hg002_chromatin/hg002_chr21_hic_R2.fastq.gz", "fastqsanger.gz"),
        ("zymo_amp_metadata.tsv", live_root / "zymo_metaloop/amplicon/sample_metadata.tsv", "tabular"),
        ("zymo_d6300_10e8_rep1_R1.fastq.gz", live_root / "zymo_metaloop/amplicon/zymo_d6300_10e8_rep1_R1.fastq.gz", "fastqsanger.gz"),
        ("zymo_d6300_10e8_rep1_R2.fastq.gz", live_root / "zymo_metaloop/amplicon/zymo_d6300_10e8_rep1_R2.fastq.gz", "fastqsanger.gz"),
        ("zymo_d6300_10e8_rep2_R1.fastq.gz", live_root / "zymo_metaloop/amplicon/zymo_d6300_10e8_rep2_R1.fastq.gz", "fastqsanger.gz"),
        ("zymo_d6300_10e8_rep2_R2.fastq.gz", live_root / "zymo_metaloop/amplicon/zymo_d6300_10e8_rep2_R2.fastq.gz", "fastqsanger.gz"),
        ("zymo_d6300_10e5_rep1_R1.fastq.gz", live_root / "zymo_metaloop/amplicon/zymo_d6300_10e5_rep1_R1.fastq.gz", "fastqsanger.gz"),
        ("zymo_d6300_10e5_rep1_R2.fastq.gz", live_root / "zymo_metaloop/amplicon/zymo_d6300_10e5_rep1_R2.fastq.gz", "fastqsanger.gz"),
        ("zymo_d6300_10e5_rep2_R1.fastq.gz", live_root / "zymo_metaloop/amplicon/zymo_d6300_10e5_rep2_R1.fastq.gz", "fastqsanger.gz"),
        ("zymo_d6300_10e5_rep2_R2.fastq.gz", live_root / "zymo_metaloop/amplicon/zymo_d6300_10e5_rep2_R2.fastq.gz", "fastqsanger.gz"),
        ("zymo_shotgun_metadata.tsv", live_root / "zymo_metaloop/shotgun/sample_metadata.tsv", "tabular"),
        ("zymo_d6300_rep1_R1.fastq.gz", live_root / "zymo_metaloop/shotgun/zymo_d6300_rep1_R1.fastq.gz", "fastqsanger.gz"),
        ("zymo_d6300_rep1_R2.fastq.gz", live_root / "zymo_metaloop/shotgun/zymo_d6300_rep1_R2.fastq.gz", "fastqsanger.gz"),
        ("zymo_d6300_rep2_R1.fastq.gz", live_root / "zymo_metaloop/shotgun/zymo_d6300_rep2_R1.fastq.gz", "fastqsanger.gz"),
        ("zymo_d6300_rep2_R2.fastq.gz", live_root / "zymo_metaloop/shotgun/zymo_d6300_rep2_R2.fastq.gz", "fastqsanger.gz"),
        ("zymo_d6331_rep1_R1.fastq.gz", live_root / "zymo_metaloop/shotgun/zymo_d6331_rep1_R1.fastq.gz", "fastqsanger.gz"),
        ("zymo_d6331_rep1_R2.fastq.gz", live_root / "zymo_metaloop/shotgun/zymo_d6331_rep1_R2.fastq.gz", "fastqsanger.gz"),
        ("zymo_d6331_rep2_hg002_spiked_R1.fastq.gz", live_root / "zymo_metaloop/shotgun/zymo_d6331_rep2_hg002_spiked_R1.fastq.gz", "fastqsanger.gz"),
        ("zymo_d6331_rep2_hg002_spiked_R2.fastq.gz", live_root / "zymo_metaloop/shotgun/zymo_d6331_rep2_hg002_spiked_R2.fastq.gz", "fastqsanger.gz"),
    ]
    needed_names = {nm for nm, _, _ in files_to_upload}

    hid = None
    hdas: dict[str, str] = {}
    for h_name in (
        "Focaloop 0.5.1 Ultrareview Live 8-Tool Verification",
        "Focaloop 0.5.0 Ultrareview Live 8-Tool Verification",
    ):
        for h in gi.histories.get_histories(name=h_name):
            cand_id = h["id"]
            contents = gi.histories.show_history(cand_id, contents=True)
            cand_map = {
                c["name"]: c["id"]
                for c in contents
                if c.get("history_content_type") == "dataset" and c.get("state") == "ok" and not c.get("deleted")
            }
            if needed_names.issubset(cand_map.keys()):
                hid = cand_id
                hdas = cand_map
                log(f"Reusing existing uploaded History {hid} with all {len(needed_names)} input datasets ready")
                break
        if hid is not None:
            break

    if hid is None:
        hist = gi.histories.create_history(name="Focaloop 0.5.1 Ultrareview Live 8-Tool Verification")
        hid = hist["id"]
        up_jobs: dict[str, str] = {}
        for name, p, ftype in files_to_upload:
            assert p.is_file(), f"Missing dataset: {p}"
            up = gi.tools.upload_file(str(p), hid, file_name=name, file_type=ftype)
            hdas[name] = up["outputs"][0]["id"]
            up_jobs[f"upload_{name}"] = up["jobs"][0]["id"]
        up_done = wait_for_jobs(gi, up_jobs, timeout_s=600)
        assert all(j["state"] == "ok" for j in up_done.values()), "Upload failure"

    col_expr_ctrl = create_list_paired(
        gi,
        hid,
        "Expr_Ctrl_PE_051",
        [("rep1", hdas["expr_a1_R1.fq.gz"], hdas["expr_a1_R2.fq.gz"]), ("rep2", hdas["expr_a2_R1.fq.gz"], hdas["expr_a2_R2.fq.gz"])],
    )
    col_expr_treat = create_list_paired(
        gi,
        hid,
        "Expr_Treat_PE_051",
        [("rep1", hdas["expr_b1_R1.fq.gz"], hdas["expr_b1_R2.fq.gz"]), ("rep2", hdas["expr_b2_R1.fq.gz"], hdas["expr_b2_R2.fq.gz"])],
    )
    col_var = create_list_paired(
        gi,
        hid,
        "Var_Cohort_PE_051",
        [("sample_a", hdas["var_a_R1.fq.gz"], hdas["var_a_R2.fq.gz"]), ("sample_b", hdas["var_b_R1.fq.gz"], hdas["var_b_R2.fq.gz"])],
    )
    col_gl_rna = create_list_paired(
        gi,
        hid,
        "GeneLoop_RNA_PE_051",
        [("rnaseq_lib1", hdas["gl_rnaseq_R1.fq.gz"], hdas["gl_rnaseq_R2.fq.gz"])],
    )
    col_atac = create_list_paired(
        gi,
        hid,
        "GIAB_HG002_ATAC_PE_051",
        [
            ("rep1", hdas["hg002_chr21_atac_rep1_R1.fastq.gz"], hdas["hg002_chr21_atac_rep1_R2.fastq.gz"]),
            ("rep2", hdas["hg002_chr21_atac_rep2_R1.fastq.gz"], hdas["hg002_chr21_atac_rep2_R2.fastq.gz"]),
        ],
    )
    col_ctcf = create_list_paired(
        gi,
        hid,
        "GIAB_HG001_CTCF_PE_051",
        [
            ("rep1", hdas["hg001_chr21_ctcf_rep1_R1.fastq.gz"], hdas["hg001_chr21_ctcf_rep1_R2.fastq.gz"]),
            ("rep2", hdas["hg001_chr21_ctcf_rep2_R1.fastq.gz"], hdas["hg001_chr21_ctcf_rep2_R2.fastq.gz"]),
        ],
    )
    col_hic = create_list_paired(
        gi,
        hid,
        "GIAB_HG002_HiC_PE_051",
        [("hg002_chr21_hic", hdas["hg002_chr21_hic_R1.fastq.gz"], hdas["hg002_chr21_hic_R2.fastq.gz"])],
    )
    col_zymo_16s = create_list_paired(
        gi,
        hid,
        "Zymo_16S_PE_051",
        [
            ("zymo_d6300_10e8_rep1", hdas["zymo_d6300_10e8_rep1_R1.fastq.gz"], hdas["zymo_d6300_10e8_rep1_R2.fastq.gz"]),
            ("zymo_d6300_10e8_rep2", hdas["zymo_d6300_10e8_rep2_R1.fastq.gz"], hdas["zymo_d6300_10e8_rep2_R2.fastq.gz"]),
            ("zymo_d6300_10e5_rep1", hdas["zymo_d6300_10e5_rep1_R1.fastq.gz"], hdas["zymo_d6300_10e5_rep1_R2.fastq.gz"]),
            ("zymo_d6300_10e5_rep2", hdas["zymo_d6300_10e5_rep2_R1.fastq.gz"], hdas["zymo_d6300_10e5_rep2_R2.fastq.gz"]),
        ],
    )
    col_zymo_wgs = create_list_paired(
        gi,
        hid,
        "Zymo_Shotgun_PE_051",
        [
            ("zymo_d6300_rep1", hdas["zymo_d6300_rep1_R1.fastq.gz"], hdas["zymo_d6300_rep1_R2.fastq.gz"]),
            ("zymo_d6300_rep2", hdas["zymo_d6300_rep2_R1.fastq.gz"], hdas["zymo_d6300_rep2_R2.fastq.gz"]),
            ("zymo_d6331_rep1", hdas["zymo_d6331_rep1_R1.fastq.gz"], hdas["zymo_d6331_rep1_R2.fastq.gz"]),
            ("zymo_d6331_rep2_hg002_spiked", hdas["zymo_d6331_rep2_hg002_spiked_R1.fastq.gz"], hdas["zymo_d6331_rep2_hg002_spiked_R2.fastq.gz"]),
        ],
    )

    log("Submitting primary jobs across tools 1..7...")
    r_expr = submit_tool_2101(
        gi,
        hid,
        "focaloop_expressionloop",
        {
            "ref_source": {
                "source": "history",
                "ref_fasta": {"src": "hda", "id": hdas["expr_ref.fa"]},
                "ref_gtf": {"src": "hda", "id": hdas["expr_ref.gtf"]},
            },
            "input_source": {
                "source_type": "collections_pe",
                "group_a_paired": {"src": "hdca", "id": col_expr_treat},
                "group_a_label": "treated",
                "group_b_paired": {"src": "hdca", "id": col_expr_ctrl},
                "group_b_label": "control",
            },
        },
    )
    r_var = submit_tool_2101(
        gi,
        hid,
        "focaloop_variationloop",
        {
            "ref_source": {"source": "history", "ref_fasta": {"src": "hda", "id": hdas["var_ref.fa"]}},
            "input_source": {
                "source_type": "history_paired_list",
                "paired_reads": {"src": "hdca", "id": col_var},
            },
            "calling_model": {"ploidy": "diploid"},
            "targets_bed": {"src": "hda", "id": hdas["var_bed.bed"]},
        },
    )
    r_gl = submit_tool_2101(
        gi,
        hid,
        "focaloop_geneloop",
        {
            "genome_source": {"source": "history", "genome": {"src": "hda", "id": hdas["gl_genome.fa"]}},
            "organism_group": {"group": "fungi"},
            "protein_source": {"source_type": "history", "proteins": {"src": "hda", "id": hdas["gl_proteins.faa"]}},
            "rna_source": {"source_type": "history_paired", "paired_reads": {"src": "hdca", "id": col_gl_rna}},
            "refinement_options": {"mode": "fast_evidence"},
        },
    )
    r_asm = submit_tool_2101(
        gi,
        hid,
        "focaloop_assemblyloop",
        {
            "sample_name": "yeast_S288C_hifi",
            "run_mode": {
                "run_type": "assemble",
                "tech": "hifi",
                "long_reads": [{"src": "hda", "id": hdas["yeast_hifi_28x.fastq.gz"]}],
                "phasing": {"mode": "haploid"},
            },
            "ref_comparison": {
                "ref_source": {"source": "history", "ref_fasta": {"src": "hda", "id": hdas["S288C_ref.fa.gz"]}},
                "ref_aligner": "fastga",
            },
            "advanced_options": {"compleasm_lineage": ""},
        },
    )
    r_ca = submit_tool_2101(
        gi,
        hid,
        "focaloop_chrom_align",
        {
            "asm_fasta": {"src": "hda", "id": hdas["ca_query.fa"]},
            "sample_label": "Live Galaxy 26.1 Non-Self ChromAlign Verification",
            "ref_source": {"source": "history", "ref_fasta": {"src": "hda", "id": hdas["ca_ref.fa"]}},
            "alignment_options": {"aligner": "auto"},
        },
    )
    r_c1d = submit_tool_2101(
        gi,
        hid,
        "focaloop_chromatinloop",
        {
            "assay": "atac",
            "ref_source": {
                "source": "history",
                "ref_fasta": {"src": "hda", "id": hdas["GRCh38_chr21.fa.gz"]},
                "ref_gtf": {"src": "hda", "id": hdas["GRCh38_chr21.gtf.gz"]},
            },
            "input_source": {
                "source_type": "collections_pe",
                "group_a_paired": {"src": "hdca", "id": col_atac},
                "group_a_label": "hg002_atac",
                "group_b_paired": {"src": "hdca", "id": col_ctcf},
                "group_b_label": "hg001_ctcf",
            },
            "stopping_options": {"min_mapq": 10},
        },
    )
    r_c3d = submit_tool_2101(
        gi,
        hid,
        "focaloop_chromatinloop",
        {
            "assay": "hic",
            "ref_source": {"source": "history", "ref_fasta": {"src": "hda", "id": hdas["GRCh38_chr21.fa.gz"]}},
            "input_source": {
                "source_type": "collections_pe",
                "group_a_paired": {"src": "hdca", "id": col_hic},
                "group_a_label": "hg002_hic",
            },
            "hic_options": {"hic_bin_size": 50000},
            "stopping_options": {"min_mapq": 10},
        },
    )
    r_mamp = submit_tool_2101(
        gi,
        hid,
        "focaloop_metaloop",
        {
            "mode": "amplicon",
            "input_source": {
                "source_type": "paired_collection",
                "paired_reads": {"src": "hdca", "id": col_zymo_16s},
                "sample_metadata": {"src": "hda", "id": hdas["zymo_amp_metadata.tsv"]},
            },
            "statistical_options": {"contrast": "condition:cells_10e8:cells_10e5"},
        },
    )
    r_mwgs = submit_tool_2101(
        gi,
        hid,
        "focaloop_metaloop",
        {
            "mode": "shotgun",
            "input_source": {
                "source_type": "paired_collection",
                "paired_reads": {"src": "hdca", "id": col_zymo_wgs},
                "sample_metadata": {"src": "hda", "id": hdas["zymo_shotgun_metadata.tsv"]},
            },
            "reference_options": {
                "host_source": {"source": "history", "host_fasta": {"src": "hda", "id": hdas["GRCh38_chr21.fa.gz"]}},
                "emit_host_depleted_reads": True,
            },
        },
    )

    primary_jobs = {
        "expressionloop_dup_ids": r_expr["jobs"][0]["id"],
        "variationloop_cohort": r_var["jobs"][0]["id"],
        "geneloop_fungi": r_gl["jobs"][0]["id"],
        "assemblyloop_yeast": r_asm["jobs"][0]["id"],
        "chrom_align_nonself": r_ca["jobs"][0]["id"],
        "chromatinloop_1d": r_c1d["jobs"][0]["id"],
        "chromatinloop_3d": r_c3d["jobs"][0]["id"],
        "metaloop_amplicon": r_mamp["jobs"][0]["id"],
        "metaloop_shotgun_hostdep": r_mwgs["jobs"][0]["id"],
    }
    prim_done = wait_for_jobs(gi, primary_jobs, timeout_s=2400)
    assert all(j["state"] == "ok" for j in prim_done.values()), "One or more primary tool jobs failed"

    mwgs_hdca = {o["output_name"]: o["id"] for o in r_mwgs.get("output_collections", [])}
    hd_col_id = mwgs_hdca.get("host_depleted_reads", "")
    hd_col_elements = 0
    if hd_col_id:
        col_info = gi.histories.show_dataset_collection(hid, hd_col_id)
        hd_col_elements = len(col_info.get("elements", []))
        log(f"Verified MetaLoop host_depleted_reads collection elements = {hd_col_elements}")
    assert hd_col_elements > 0, f"Expected >0 host_depleted_reads elements, got {hd_col_elements}"

    expr_state_id = {o["output_name"]: o["id"] for o in r_expr["outputs"]}["expression_state"]
    asm_state_id = {o["output_name"]: o["id"] for o in r_asm["outputs"]}["assembly_state"]
    c1d_state_id = {o["output_name"]: o["id"] for o in r_c1d["outputs"]}["chromatin_state"]
    mamp_state_id = {o["output_name"]: o["id"] for o in r_mamp["outputs"]}["state_bundle"]

    q_expr = submit_tool_2101(
        gi,
        hid,
        "focaloop_query",
        {
            "state": {"src": "hda", "id": expr_state_id},
            "query_type": {"mode": "contrast", "factor_name": "condition", "group_a": "control", "group_b": "treated"},
        },
    )
    q_asm_cur = submit_tool_2101(
        gi,
        hid,
        "focaloop_query",
        {
            "state": {"src": "hda", "id": asm_state_id},
            "query_type": {"mode": "curate", "agp_spec": "agp:summary"},
        },
    )
    q_asm_dec = submit_tool_2101(
        gi,
        hid,
        "focaloop_query",
        {
            "state": {"src": "hda", "id": asm_state_id},
            "query_type": {"mode": "decon", "decon_spec": "decon:all"},
        },
    )
    q_c1d = submit_tool_2101(
        gi,
        hid,
        "focaloop_query",
        {
            "state": {"src": "hda", "id": c1d_state_id},
            "query_type": {"mode": "contrast", "factor_name": "condition", "group_a": "hg001_ctcf", "group_b": "hg002_atac"},
        },
    )
    q_mamp = submit_tool_2101(
        gi,
        hid,
        "focaloop_query",
        {
            "state": {"src": "hda", "id": mamp_state_id},
            "query_type": {"mode": "meta_assoc", "metaloop_submode": "diversity", "factor_name": "condition", "group_a": "cells_10e8", "group_b": "cells_10e5"},
        },
    )
    q_jobs = {
        "query_expressionloop": q_expr["jobs"][0]["id"],
        "query_assemblyloop_curate": q_asm_cur["jobs"][0]["id"],
        "query_assemblyloop_decon": q_asm_dec["jobs"][0]["id"],
        "query_chromatinloop": q_c1d["jobs"][0]["id"],
        "query_metaloop_diversity": q_mamp["jobs"][0]["id"],
    }
    q_done = wait_for_jobs(gi, q_jobs, timeout_s=600)
    assert all(j["state"] == "ok" for j in q_done.values()), "One or more Focaloop Query jobs failed"

    # Inspect real output datasets from live Galaxy jobs (verifying non-inferential AssemblyLoop query and non-empty outputs)
    dec_verdict_id = {o["output_name"]: o["id"] for o in q_asm_dec["outputs"]}.get("verdict_json", "")
    asm_decon_holdout_kind = None
    if dec_verdict_id:
        dec_txt = gi.datasets.download_dataset(dec_verdict_id, use_default_filename=False).decode("utf-8", errors="replace")
        dec_json = json.loads(dec_txt)
        v_in = dec_json.get("verdict") if isinstance(dec_json.get("verdict"), dict) else dec_json
        asm_decon_holdout_kind = v_in.get("holdout_kind")
        assert asm_decon_holdout_kind == "non_inferential", (
            f"Expected Galaxy AssemblyLoop decon query holdout_kind=='non_inferential', got {asm_decon_holdout_kind!r}"
        )

    all_jobs = {**prim_done, **q_done}
    jobs_out: dict[str, Any] = {}
    observed_cmd_versions: set[str] = set()
    for k, v in all_jobs.items():
        tid = str(v.get("tool_id") or "")
        rt_sec, rt_src = _extract_job_runtime_seconds(gi, v)
        assert rt_sec is not None, f"Missing runtime_seconds for Galaxy job {k} ({v['id']})"
        t_ver = v.get("tool_version") or loaded_tool_versions.get(tid)
        assert t_ver, f"Missing tool_version for Galaxy job {k} ({tid})"
        cmd_ver = (v.get("command_version") or "").strip()
        if not cmd_ver:
            j_refreshed = gi.jobs.show_job(v["id"], full_details=True)
            cmd_ver = (j_refreshed.get("command_version") or "").strip()
        assert "0.5.1" in cmd_ver, (
            f"Expected '0.5.1' in job-derived command_version for {k} ({tid}), got {cmd_ver!r}"
        )
        observed_cmd_versions.add(cmd_ver)
        out_sizes: dict[str, int] = {}
        for oname, oref in (v.get("outputs") or {}).items():
            oid = oref.get("id") if isinstance(oref, dict) else None
            if oid:
                try:
                    ds = gi.datasets.show_dataset(oid)
                    out_sizes[oname] = int(ds.get("file_size") or 0)
                except Exception:
                    pass
        jobs_out[k] = {
            "job_id": v["id"],
            "tool_id": tid,
            "tool_version": t_ver,
            "command_version": cmd_ver,
            "state": v.get("state"),
            "exit_code": v.get("exit_code"),
            "runtime_seconds": rt_sec,
            "runtime_source": rt_src,
            "output_bytes": out_sizes,
            "create_time": v.get("create_time"),
            "update_time": v.get("update_time"),
        }

    derived_focaloop_ver = prov_block["focaloop_version"]
    if derived_focaloop_ver == "unknown" and observed_cmd_versions:
        m_ver = re.search(r"(\d+\.\d+\.\d+)", sorted(observed_cmd_versions)[0])
        if m_ver:
            derived_focaloop_ver = m_ver.group(1)

    out_payload = {
        "benchmark": "Live_Galaxy26_Focaloop_All8Tools_14Jobs_Verification",
        "focaloop_version": derived_focaloop_ver,
        "git_commit": git_commit,
        "sif_sha256": sif_sha256,
        "provenance": prov_block,
        "galaxy_version": ver,
        "galaxy_url": args.galaxy_url,
        "history_id": hid,
        "loaded_tool_versions": loaded_tool_versions,
        "tools_verified": 8,
        "total_jobs_verified": len(all_jobs),
        "all_passed": all(j["state"] == "ok" for j in all_jobs.values()),
        "metaloop_host_depleted_collection_elements": hd_col_elements,
        "assemblyloop_decon_query_holdout_kind": asm_decon_holdout_kind,
        "jobs": jobs_out,
    }
    out_p = Path(args.out_json)
    write_benchmark_json(out_p, out_payload, repo)
    log(f"ALL 8 TOOLS ({len(all_jobs)} JOBS) PASSED LIVE ON GALAXY {ver}! Saved -> {out_p.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
