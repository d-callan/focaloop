#!/usr/bin/env python3
"""Reproducible ENA Portal API census of public INSDC sequencing runs by biological pathway.

Queries https://www.ebi.ac.uk/ena/portal/api/count on result=read_run using strictly disjoint
predicates and archives exact query strings, timestamps, raw counts, provenance metadata, and
sub-pathway breakdowns separating viral amplicon, general genomic amplicon, long-read WGS, and
DNase/MNase runs from core supported modalities.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any
import urllib.parse
import urllib.request


sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import build_provenance, write_benchmark_json  # noqa: E402

API_URL = "https://www.ebi.ac.uk/ena/portal/api/count"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_provenance(container_image: str = "", require_clean_git: bool = False) -> dict[str, Any]:
    return build_provenance(
        repo=REPO_ROOT,
        container_image=container_image,
        require_clean_git=require_clean_git,
        probe_tools=bool(container_image),
    )


def ena_count(query: str, retries: int = 4) -> int:
    params = urllib.parse.urlencode({"result": "read_run", "query": query})
    url = f"{API_URL}?{params}" if query else f"{API_URL}?result=read_run"
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "focaloop-census/0.5.1"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                txt = resp.read().decode("utf-8").strip()
                lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
                return int(lines[-1])
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"ENA count failed for query={query!r}: {last_err}")


def compute_derived(counts: dict[str, int]) -> dict[str, int | float]:
    total = counts["total_all_runs"]
    disjoint_four_pillar_sum = (
        counts["pillar1_bulk_rnaseq"]
        + counts["pillar2_genomic_variation_all"]
        + counts["pillar3_bulk_chromatin_all"]
        + counts["pillar4_microbiome_all"]
    )
    disjoint_four_pillar_non_other_sum = (
        counts["pillar1_bulk_rnaseq"]
        + counts["pillar2_genomic_variation_all"]
        + counts["pillar3_bulk_chromatin_all"]
        + counts["pillar4_microbiome_non_other_strategy"]
    )
    excl_viral_amplicon_sum = disjoint_four_pillar_sum - counts["pillar2_sub_viral_amplicon"]
    excl_all_genomic_amplicon_sum = disjoint_four_pillar_sum - counts["pillar2_sub_amplicon_all"]
    non_viral_genomic_amplicon_runs = counts["pillar2_sub_amplicon_all"] - counts["pillar2_sub_viral_amplicon"]
    excl_viral_and_dnase = excl_viral_amplicon_sum - counts["pillar3_sub_dnase_mnase"]
    excl_viral_longread_dnase = excl_viral_and_dnase - counts["pillar2_sub_longread_wgs"]
    strict_excl_all_genomic_amplicon_longread_dnase = (
        disjoint_four_pillar_sum
        - counts["pillar2_sub_amplicon_all"]
        - counts["pillar2_sub_longread_wgs"]
        - counts["pillar3_sub_dnase_mnase"]
    )
    return {
        "disjoint_four_pillar_sum": disjoint_four_pillar_sum,
        "pct_of_all_runs": round(100.0 * disjoint_four_pillar_sum / total, 4),
        "disjoint_four_pillar_non_other_sum": disjoint_four_pillar_non_other_sum,
        "metagenomic_with_strategy_other_gap": disjoint_four_pillar_sum - disjoint_four_pillar_non_other_sum,
        "pct_of_classified_non_other_runs": round(
            100.0 * disjoint_four_pillar_non_other_sum / counts["classified_non_other"], 4
        ),
        "four_pillar_excluding_viral_amplicon": excl_viral_amplicon_sum,
        "pct_of_all_runs_excluding_viral_amplicon": round(100.0 * excl_viral_amplicon_sum / total, 4),
        "non_viral_genomic_amplicon_runs": non_viral_genomic_amplicon_runs,
        "four_pillar_excluding_all_genomic_amplicon": excl_all_genomic_amplicon_sum,
        "pct_of_all_runs_excluding_all_genomic_amplicon": round(100.0 * excl_all_genomic_amplicon_sum / total, 4),
        "four_pillar_excluding_viral_amplicon_and_dnase_mnase": excl_viral_and_dnase,
        "pct_of_all_runs_excluding_viral_amplicon_and_dnase_mnase": round(
            100.0 * excl_viral_and_dnase / total, 4
        ),
        "four_pillar_excluding_viral_longread_dnase": excl_viral_longread_dnase,
        "pct_of_all_runs_excluding_viral_longread_dnase": round(
            100.0 * excl_viral_longread_dnase / total, 4
        ),
        "four_pillar_excluding_all_genomic_amplicon_longread_dnase": strict_excl_all_genomic_amplicon_longread_dnase,
        "pct_of_all_runs_excluding_all_genomic_amplicon_longread_dnase": round(
            100.0 * strict_excl_all_genomic_amplicon_longread_dnase / total, 4
        ),
    }


def main() -> int:
    default_out = REPO_ROOT / "benchmarks" / "results" / "insdc_archive_census.json"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=default_out,
        help="Output JSON path (default: benchmarks/results/insdc_archive_census.json)",
    )
    ap.add_argument(
        "--container-image",
        default="",
        help="Optional container image tag for provenance inspection",
    )
    ap.add_argument(
        "--require-clean-git",
        action="store_true",
        help="Fail immediately if git working tree has uncommitted tracked changes",
    )
    ap.add_argument(
        "--recompute-derived-only",
        action="store_true",
        help="Update provenance and derived breakdowns on an existing census JSON without re-querying ENA",
    )
    args = ap.parse_args()
    out_path = args.out_json.resolve()

    if args.recompute_derived_only and out_path.is_file():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        doc = {
            "provenance": _build_provenance(args.container_image, args.require_clean_git),
            "queried_at_utc": existing["queried_at_utc"],
            "endpoint": existing["endpoint"],
            "queries": existing["queries"],
            "counts": existing["counts"],
            "derived": compute_derived(existing["counts"]),
        }
        write_benchmark_json(out_path, doc, REPO_ROOT)
        print(f"Updated derived metrics and provenance in {out_path.name}")
        return 0

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    not_sc_not_meta = (
        'library_source!="METAGENOMIC" AND library_source!="METATRANSCRIPTOMIC" '
        'AND library_source!="TRANSCRIPTOMIC SINGLE CELL" AND library_source!="GENOMIC SINGLE CELL"'
    )

    queries: dict[str, str] = {
        "total_all_runs": "",
        "strategy_other": 'library_strategy="OTHER"',
        "classified_non_other": 'library_strategy!="OTHER"',
        # Pillar 1: Bulk transcriptomics (non-single-cell, non-metagenomic/metatranscriptomic)
        "pillar1_bulk_rnaseq": (
            f'({not_sc_not_meta}) AND (library_strategy="RNA-Seq" OR library_strategy="FL-cDNA" OR library_strategy="EST")'
        ),
        # Pillar 2: Genomic WGS / WXS / Capture / Amplicon (non-single-cell, non-metagenomic)
        "pillar2_genomic_variation_all": (
            f'({not_sc_not_meta}) AND (library_strategy="WGS" OR library_strategy="WXS" '
            'OR library_strategy="Targeted-Capture" OR library_strategy="AMPLICON")'
        ),
        "pillar2_sub_wgs": f'({not_sc_not_meta}) AND library_strategy="WGS"',
        "pillar2_sub_wxs_capture": (
            f'({not_sc_not_meta}) AND (library_strategy="WXS" OR library_strategy="Targeted-Capture")'
        ),
        "pillar2_sub_amplicon_all": f'({not_sc_not_meta}) AND library_strategy="AMPLICON"',
        "pillar2_sub_viral_amplicon": (
            f'({not_sc_not_meta}) AND library_strategy="AMPLICON" AND library_source="VIRAL RNA"'
        ),
        "pillar2_sub_longread_wgs": (
            f'({not_sc_not_meta}) AND library_strategy="WGS" '
            'AND (instrument_platform="PACBIO_SMRT" OR instrument_platform="OXFORD_NANOPORE")'
        ),
        # Pillar 3: Bulk 1D and 3D chromatin
        "pillar3_bulk_chromatin_all": (
            f'({not_sc_not_meta}) AND (library_strategy="ChIP-Seq" OR library_strategy="ATAC-seq" '
            'OR library_strategy="Hi-C" OR library_strategy="DNase-Hypersensitivity" OR library_strategy="MNase-Seq")'
        ),
        "pillar3_sub_chip": f'({not_sc_not_meta}) AND library_strategy="ChIP-Seq"',
        "pillar3_sub_atac": f'({not_sc_not_meta}) AND library_strategy="ATAC-seq"',
        "pillar3_sub_hic": f'({not_sc_not_meta}) AND library_strategy="Hi-C"',
        "pillar3_sub_dnase_mnase": (
            f'({not_sc_not_meta}) AND (library_strategy="DNase-Hypersensitivity" OR library_strategy="MNase-Seq")'
        ),
        # Pillar 4: Microbiomics (metagenomic + metatranscriptomic)
        "pillar4_microbiome_all": 'library_source="METAGENOMIC" OR library_source="METATRANSCRIPTOMIC"',
        "pillar4_microbiome_non_other_strategy": (
            '(library_source="METAGENOMIC" OR library_source="METATRANSCRIPTOMIC") AND library_strategy!="OTHER"'
        ),
        "pillar4_sub_amplicon": (
            '(library_source="METAGENOMIC" OR library_source="METATRANSCRIPTOMIC") AND library_strategy="AMPLICON"'
        ),
        "pillar4_sub_wgs": (
            '(library_source="METAGENOMIC" OR library_source="METATRANSCRIPTOMIC") AND library_strategy="WGS"'
        ),
        # Out-of-scope / future sequencing modalities
        "single_cell_transcriptomic": 'library_source="TRANSCRIPTOMIC SINGLE CELL"',
        "single_cell_genomic": 'library_source="GENOMIC SINGLE CELL"',
        "bisulfite_methylation": 'library_strategy="Bisulfite-Seq"',
        "small_ncrna_seq": 'library_strategy="miRNA-Seq" OR library_strategy="ncRNA-Seq"',
    }

    counts: dict[str, int] = {}
    for k, q in queries.items():
        c = ena_count(q)
        counts[k] = c
        print(f"{k}: {c:,}")

    doc = {
        "provenance": _build_provenance(args.container_image, args.require_clean_git),
        "queried_at_utc": ts,
        "endpoint": API_URL,
        "queries": queries,
        "counts": counts,
        "derived": compute_derived(counts),
    }
    write_benchmark_json(out_path, doc, REPO_ROOT)
    print(f"Saved {out_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
