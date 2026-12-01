#!/usr/bin/env python3
"""Deterministic IWC workflow classifier producing benchmarks/results/iwc_focaloop_mapping.json.

Partitions all 135 Intergalactic Workflow Commission (IWC) workflows (121 non-VGP + 14 VGP-assembly-v2)
into strictly disjoint support tiers:
  - direct (67 workflows, 49.6% of 135): 7 ExpressionLoop + 13 ChromatinLoop + 33 MetaLoop + 14 VGP
    (explicitly noting VGP0 MitoHiFi and VGP7 Bionano are external specialty steps)
  - partial_extension (23 workflows, 17.0% of 135): 6 non-viral VariationLoop + 8 non-VGP AssemblyLoop +
    7 GeneLoop + 2 ExpressionLoop enrichment/3'-UTR extension targets
  - out_of_scope_viral (10 workflows, 301 steps): SARS-CoV-2 and viral consensus/amplicon subtyping
  - out_of_scope_single_cell (8 workflows, 199 steps): droplet single-cell transcriptomics
  - out_of_scope_non_sequencing (27 workflows, 491 steps): proteomics, metabolomics, imaging, MD, HyPhy, utilities
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import build_provenance, write_benchmark_json  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def classify_non_vgp_workflow(rec: dict[str, Any]) -> tuple[str, str, str, str]:
    """Return (support_tier, verdict_group, target_loop, rationale)."""
    cat = str(rec["category"])
    ga = str(rec["ga_file"])

    if cat in ("sars-cov-2-variant-calling", "virology"):
        return (
            "out_of_scope_viral",
            "Out of Scope (Viral Genomics)",
            "None (Viral Genomics)",
            "Out of scope: ARTIC primer clipping, viral consensus FASTA generation, and lineage subtyping",
        )

    if cat in ("transcriptomics", "data-fetching", "read-preprocessing"):
        if "goseq" in ga or "brew3r" in ga:
            return (
                "partial_extension",
                "Existing 4 Loops (+ light extension)",
                "ExpressionLoop",
                "Needs extension: downstream GO/pathway enrichment or 3'-UTR GTF extension",
            )
        return (
            "direct",
            "Existing 4 Loops (direct / obviated)",
            "ExpressionLoop",
            "Directly supported streaming RNA-seq DE or obviated SRA/FASTQ preprocessing",
        )

    if cat == "variant-calling":
        if "giraffe" in ga:
            return (
                "partial_extension",
                "Existing 4 Loops (+ light extension)",
                "VariationLoop",
                "Needs extension: pangenome graph alignment and SnpEff functional annotation",
            )
        return (
            "partial_extension",
            "Existing 4 Loops (+ light extension)",
            "VariationLoop",
            "Needs extension: somatic tumor-normal calling, SnpEff annotation, or consensus FASTA output",
        )

    if cat in ("genome_annotation", "repeatmasking"):
        return (
            "partial_extension",
            "Existing 4 Loops (+ light extension)",
            "GeneLoop",
            "Needs extension: standalone RepeatMasker/RepeatModeler library build or functional domain annotation",
        )

    if cat == "genome-assembly":
        return (
            "partial_extension",
            "Existing 4 Loops (+ light extension)",
            "AssemblyLoop",
            "Needs extension: bacterial isolate Shovill/Unicycler/Flye + Bakta/PlasmidFinder pipeline",
        )

    if cat == "bacterial_genomics":
        if "bacterial_genome_annotation" in ga:
            return (
                "partial_extension",
                "Existing 4 Loops (+ light extension)",
                "GeneLoop",
                "Needs extension: prokaryotic Bakta mobile-element and functional annotation",
            )
        return (
            "partial_extension",
            "Existing 4 Loops (+ light extension)",
            "AssemblyLoop",
            "Needs extension: bacterial isolate assembly QC, StarAMR, and cgMLST allele typing",
        )

    if cat == "microbiome":
        if "allele-based-pathogen-identification" in ga:
            return (
                "partial_extension",
                "Existing 4 Loops (+ light extension)",
                "VariationLoop",
                "Needs extension: pathogen SNV + consensus sequence generation",
            )
        if "gene-based-pathogen-identification" in ga:
            return (
                "partial_extension",
                "Existing 4 Loops (+ light extension)",
                "AssemblyLoop",
                "Needs extension: Nanopore pathogen Flye + Medaka isolate polishing",
            )
        return (
            "direct",
            "New Focaloop Candidate",
            "MetaLoop",
            "Directly supported taxonomic/AMR read-wave profiling, host depletion, and zero-BAM multi-sample MAG binning",
        )

    if cat == "amplicon":
        return (
            "direct",
            "New Focaloop Candidate",
            "MetaLoop",
            "Directly supported 16S/ITS/18S amplicon denoising and ecological warm query",
        )

    if cat == "epigenetics":
        return (
            "direct",
            "New Focaloop Candidate",
            "ChromatinLoop",
            "Directly supported zero-BAM ATAC/ChIP/CUT&RUN peak-count matrix, BigWig, and balanced Hi-C .cool",
        )

    if cat == "scRNAseq":
        return (
            "out_of_scope_single_cell",
            "Out of Scope (Single-Cell Transcriptomics)",
            "CellLoop",
            "Out of scope in v0.5.1: droplet barcode/UMI single-cell RNA-seq",
        )

    if cat in ("proteomics", "metabolomics"):
        return (
            "out_of_scope_non_sequencing",
            "Keep as Native Galaxy Workflows",
            "None (Mass Spec)",
            "Out of scope: LC/GC-MS retention-time alignment and spectral search",
        )
    if cat == "computational-chemistry":
        return (
            "out_of_scope_non_sequencing",
            "Keep as Native Galaxy Workflows",
            "None (Molecular Dynamics / Docking)",
            "Out of scope: GROMACS MD trajectories and 3D ligand docking",
        )
    if cat == "imaging":
        return (
            "out_of_scope_non_sequencing",
            "Keep as Native Galaxy Workflows",
            "None (Microscopy / Spatial Pixels)",
            "Out of scope: OME-TIFF image registration and cell segmentation",
        )
    if cat == "comparative_genomics":
        return (
            "out_of_scope_non_sequencing",
            "Keep as Native Galaxy Workflows",
            "None (Codon Phylogenetics / HyPhy)",
            "Out of scope: codon dN/dS phylogenetic likelihood models",
        )
    return (
        "out_of_scope_non_sequencing",
        "Keep as Native Galaxy Workflows",
        "None (Generic Table / Collection Utility)",
        "Out of scope: generic Galaxy collection or tabular utility workflow",
    )


def main() -> int:
    default_out = REPO_ROOT / "benchmarks" / "results" / "iwc_focaloop_mapping.json"
    default_vgp = REPO_ROOT / "benchmarks" / "manifests" / "iwc_vgp_14workflows.json"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-mapping-json", type=Path, default=default_out)
    ap.add_argument("--vgp-manifest-json", type=Path, default=default_vgp)
    ap.add_argument("--out-json", type=Path, default=default_out)
    ap.add_argument("--container-image", default="")
    ap.add_argument("--require-clean-git", action="store_true")
    args = ap.parse_args()

    existing = json.loads(args.in_mapping_json.read_text(encoding="utf-8"))
    vgp_doc = json.loads(args.vgp_manifest_json.read_text(encoding="utf-8"))

    flat: list[dict[str, Any]] = []
    for raw_rec in existing["workflows"]:
        tier, grp, loop, why = classify_non_vgp_workflow(raw_rec)
        rec = dict(raw_rec)
        rec["support_tier"] = tier
        rec["verdict_group"] = grp
        rec["target_loop"] = loop
        rec["rationale"] = why
        flat.append(rec)

    assert len(flat) == 121, f"Expected 121 non-VGP IWC workflows, got {len(flat)}"
    assert sum(int(x["n_steps_total"]) for x in flat) == 3465, "Expected 3465 non-VGP steps"

    by_loop: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for x in flat:
        by_loop[x["target_loop"]].append(x)

    summary_by_target: dict[str, Any] = {}
    for k, items in sorted(by_loop.items(), key=lambda kv: -sum(int(i["n_steps_total"]) for i in kv[1])):
        direct_items = [i for i in items if i["support_tier"] == "direct"]
        partial_items = [i for i in items if i["support_tier"] == "partial_extension"]
        summary_by_target[k] = {
            "workflows": len(items),
            "direct_workflows": len(direct_items),
            "partial_extension_workflows": len(partial_items),
            "total_steps": sum(int(i["n_steps_total"]) for i in items),
            "direct_steps": sum(int(i["n_steps_total"]) for i in direct_items),
            "partial_extension_steps": sum(int(i["n_steps_total"]) for i in partial_items),
            "sci_steps": sum(int(i["n_sci_steps"]) for i in items),
            "glue_steps": sum(int(i["n_plumbing_steps"]) for i in items),
            "categories": sorted({str(i["category"]) for i in items}),
        }

    direct_non_vgp = [w for w in flat if w["support_tier"] == "direct"]
    partial_non_vgp = [w for w in flat if w["support_tier"] == "partial_extension"]
    viral_oos = [w for w in flat if w["support_tier"] == "out_of_scope_viral"]
    sc_oos = [w for w in flat if w["support_tier"] == "out_of_scope_single_cell"]
    nonseq_oos = [w for w in flat if w["support_tier"] == "out_of_scope_non_sequencing"]

    n_vgp = int(vgp_doc["n_workflows"])
    vgp_steps = int(vgp_doc["total_steps"])
    vgp_ext = [w for w in vgp_doc["workflows"] if w.get("has_external_specialty_step")]

    n_direct_total = len(direct_non_vgp) + n_vgp
    steps_direct_total = sum(int(w["n_steps_total"]) for w in direct_non_vgp) + vgp_steps
    n_partial_total = len(partial_non_vgp)
    steps_partial_total = sum(int(w["n_steps_total"]) for w in partial_non_vgp)
    n_total_iwc = len(flat) + n_vgp

    tier_summary = {
        "iwc_commit_sha": vgp_doc["iwc_commit_sha"],
        "total_iwc_workflows": n_total_iwc,
        "total_iwc_steps": 3465 + vgp_steps,
        "direct_supported": {
            "workflows": n_direct_total,
            "pct_of_135": round(100.0 * n_direct_total / n_total_iwc, 2),
            "total_steps": steps_direct_total,
            "non_vgp_workflows": len(direct_non_vgp),
            "non_vgp_steps": sum(int(w["n_steps_total"]) for w in direct_non_vgp),
            "vgp_workflows": n_vgp,
            "vgp_steps": vgp_steps,
            "vgp_external_specialty_workflows": [w["workflow_dir"] for w in vgp_ext],
            "vgp_external_specialty_steps": sum(int(w["n_steps"]) for w in vgp_ext),
        },
        "partial_needs_extension": {
            "workflows": n_partial_total,
            "pct_of_135": round(100.0 * n_partial_total / n_total_iwc, 2),
            "total_steps": steps_partial_total,
        },
        "out_of_scope_viral": {
            "workflows": len(viral_oos),
            "pct_of_135": round(100.0 * len(viral_oos) / n_total_iwc, 2),
            "total_steps": sum(int(w["n_steps_total"]) for w in viral_oos),
        },
        "out_of_scope_single_cell": {
            "workflows": len(sc_oos),
            "pct_of_135": round(100.0 * len(sc_oos) / n_total_iwc, 2),
            "total_steps": sum(int(w["n_steps_total"]) for w in sc_oos),
        },
        "out_of_scope_non_sequencing": {
            "workflows": len(nonseq_oos),
            "pct_of_135": round(100.0 * len(nonseq_oos) / n_total_iwc, 2),
            "total_steps": sum(int(w["n_steps_total"]) for w in nonseq_oos),
        },
    }

    payload = {
        "provenance": build_provenance(
            REPO_ROOT,
            container_image=args.container_image,
            require_clean_git=args.require_clean_git,
            probe_tools=bool(args.container_image),
        ),
        "tier_summary_all_135_iwc": tier_summary,
        "summary_by_target": summary_by_target,
        "workflows": flat,
    }
    write_benchmark_json(args.out_json.resolve(), payload, REPO_ROOT)
    print(
        f"Wrote {args.out_json.name}: direct={n_direct_total}/{n_total_iwc} ({tier_summary['direct_supported']['pct_of_135']}%), "
        f"partial={n_partial_total}/{n_total_iwc}, viral_oos={len(viral_oos)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
