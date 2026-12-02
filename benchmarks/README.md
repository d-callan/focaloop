# Focaloop Benchmark Drivers, Clean-Git Provenance & Figure Generators

This directory separates **clean-SHA reproducible benchmark outputs** (`results/`), **archived pre-`0.5.1` multi-day campaign summaries** (`historical_pre051/`), **portable cohort specs and locus manifests** (`manifests/`), **executable benchmark drivers** (`scripts/`), and **publication figure generators** (`figures/`).

## 1. Directory Layout & Provenance Policy

- **`results/` — Tracked Driver, Census, and IWC Outputs:**
  Contains ONLY JSON artifacts produced by tracked drivers in `scripts/` and `../scripts/iwc_*_harness.py`. Every driver stamps a full `provenance` block (`git_commit`, `git_dirty`, `git_status_summary`, `container_image`, `container_digest`, runtime `focaloop_version`, `timestamp_utc`, and `sanitized_argv`) and supports `--require-clean-git` (aborting immediately if `git status --porcelain --untracked-files=no` is non-empty so container runs never execute unrecorded working-tree diffs).
  - *Clean-SHA `0.5.1` provenance:* Every one of the `15` JSON artifacts in `results/` was executed inside `ghcr.io/nekrut/focaloop:0.5.1` against clean committed `0.5.1` git trees (`d23ebf6b8d`, `de8f744135`, `f8cb9d4edd`, and `d460c10144`) with `git_dirty: false` and runtime `focaloop_version: "0.5.1"`, enforced continuously by `tests/test_benchmarks_reproducibility.py`.
- **`historical_pre051/` — Archived Pre-`0.5.1` Multi-Day Campaigns:**
  Contains multi-day, multi-cohort, and public-cloud campaign summaries generated between `2026-11-11` and `2026-11-29` under `panexpr 2.4.0`, `varloop 0.3.0`, standalone VGP prototypes (`ceae485`, `f38a575`, `d416ec0`), and `focaloop 0.4.0`. Full per-file version, date, hardware, and comparator provenance is documented in [`historical_pre051/PROVENANCE.md`](historical_pre051/PROVENANCE.md).
- **`manifests/` — Portable Cohort Specs & Reference Panels:**
  Self-contained, path-sanitized cohort specifications (`expression_phase1/`, `expression_phase2/`), locus panels (`pf8_drm_panel.bed`), iHMP patient-biopsy metadata (`lloydprice_176_metadata.tsv`), human `chr1+19+22` run manifest (`hsap_chr1_19_22_sra_runs.json`), and the 14-workflow IWC `VGP-assembly-v2` step manifest (`iwc_vgp_14workflows.json`).

## 2. Tracked Benchmark Drivers (`scripts/` & `../scripts/`)

All benchmark drivers accept `--container-image ghcr.io/nekrut/focaloop:0.5.1` and `--require-clean-git`:

1. **`scripts/query_insdc_archive_census.py` -> `results/insdc_archive_census.json`**
   Live EBI ENA Portal API (`https://www.ebi.ac.uk/ena/portal/api/count`) census across all `45.18M` public INSDC sequencing runs (`69.0%` non-viral coverage, `60.3%` excluding `3.94M` non-viral genomic amplicons).
2. **`scripts/classify_iwc_workflows.py` -> `results/iwc_focaloop_mapping.json` + `manifests/iwc_vgp_14workflows.json`**
   Deterministic IWC workflow classifier partitioning the `135` Intergalactic Workflow Commission workflows (`121` non-VGP + `14` VGP) into `67` directly supported workflows (`49.6%` of `135`), `23` partial / extension-needed in-scope workflows, `10` out-of-scope viral genomics workflows, and `35` out-of-scope non-sequencing or specialty modalities.
3. **`../scripts/iwc_epigenetics_harness.py` -> `results/iwc_chromatinloop_14cases.json`**
   Executes all `14` IWC epigenetics workflow test cases (ATAC-seq, ChIP-seq, CUT&RUN, Hi-C) with `--require-clean-git` provenance.
4. **`../scripts/iwc_microbiome_harness.py` -> `results/iwc_metaloop_45cases.json`**
   Executes all `45` IWC microbiome workflow test cases (16S/ITS amplicon, taxonomic profiling, AMR, MAG binning, plasmid reconstruction) with `--require-clean-git` provenance.
5. **`scripts/run_live_galaxy26_050_suite.py` -> `results/live_050_galaxy26_verification.json`**
   Executes all `8` Focaloop tool wrappers (`9` primary engine/alignment runs + `5` warm state-bundle queries = `14` Galaxy jobs) on a live Galaxy `26.1` server, recording job-derived `command_version` and `/api/jobs/<id>/metrics` `runtime_seconds`.
6. **`scripts/run_expressionloop_v050_cohorts_and_ablation.py` -> `results/expressionloop_v050_13cohorts_79queries.json`**
   Runs `ExpressionLoop` across `13` bacterial antibiotic/CRISPRi cohorts (`79` warm state-bundle queries with per-query `n_degs_fdr05` and target statistics), Logan-vs-raw concordance, and matched-library 3-arm stopping ablation.
7. **`scripts/run_variationloop_v050_crai_and_queries.py` -> `results/variationloop_v050_crai_and_fst.json`**
   Benchmarks single-pass `.crai` locus-slice CRAM calling (`focused_cram`, 24 *P. falciparum* Pf8 isolates) vs `samtools view + bcftools`, warm state-bundle Hudson `F_ST` queries, and multi-wave `wgs_stream` FASTQ stopping ablation.
8. **`scripts/run_hg002_chr20_cmrg_v051.py` -> `results/hg002_chr20_cmrg_v051.json`**
   Clean-SHA containerized human GIAB `chr20` benchmark (`wgs_stream` and `focused_cram`) vs `bwa-mem2 + samtools + bcftools` evaluated with `rtg vcfeval` against NIST `v4.2.1` and CMRG `v1.00`.
9. **`scripts/run_pf8_200_v051.py` -> `results/pf8_200_v051.json`**
   Clean-SHA containerized *P. falciparum* Pf8 benchmark across all `108` monoclonal QC-passing isolates in `pf8_truth_200.parquet` (`focused_cram` vs thread-matched 12-worker `.crai` `samtools view + bcftools` evaluated against Pf8 GATK4 sentinel truth genotypes).
10. **`scripts/run_taxon1_yeast_v050_geneloop_and_compleasm.py` -> `results/taxon1_yeast_v050_geneloop_and_compleasm.json`**
    Runs `GeneLoop` and `Compleasm` on both the *S. cerevisiae* `S288C` reference and the chained `AssemblyLoop` `scer_primary.fa` de novo assembly, including `gffcompare` evaluation on `S288C` AND liftover/projection of `scer_primary` predictions onto `S288C` RefSeq `R64`.
11. **`scripts/run_geneloop_human_chr1_19_22_v051.py` -> `results/geneloop_human_chr1_19_22_v051.json`**
    Clean-SHA containerized `GeneLoop` + `Compleasm` + `gffcompare` benchmark on human GRCh38 `chr1+19+22` (`358.9 Mbp`, 10 RNA-seq runs).
12. **`scripts/run_assemblyloop_v051_audit.py` -> `results/assemblyloop_v051_audit.json`**
    Clean-SHA containerized cold full-stream `AssemblyLoop` + `ChromAlign` + `Compleasm` cgroup-bounded verification on yeast ONT (`136.7x`, `--memory=32g`, also supporting `--taxon finch` for HiFi + Hi-C).
13. **`scripts/run_chromatinloop_v050_benchmarks.py` -> `results/chromatinloop_v050_32g_benchmarks.json`**
    Benchmarks `ChromatinLoop` under `MemoryMax=32G` vs conventional `bowtie2 + samtools + MACS3 + bedtools multicov -p + PyDESeq2` (fragment-counted paired-end legacy matrix + active-contrast DAR precision/recall/F1 + matched-byte stopping ablation).
14. **`scripts/run_metaloop_v050_public_32g.py` -> `results/metaloop_v050_public_cohorts_32g.json`**
    Benchmarks `MetaLoop` under `MemoryMax=32G` across 16S (`48` mouse samples), Crohn's shotgun (`6` surgical-resection runs paired with a conventional `bowtie2 + samtools` 32G baseline), and `5`-sample `4`-genome MAG cohorts (paired with a `megahit + minimap2 + samtools` 32G baseline), plus unstratified vs subject-blocked Anderson PERMANOVA on the `176`-biopsy / `81`-patient Lloyd-Price et al. (2019) iHMP IBD cohort.
15. **`scripts/run_metaloop_v050_zymo_and_cohorts.py` -> `results/zymo_v050_metrology_summary.json`**
    Benchmarks ZymoBIOMICS `D6300` (`8/8` [`100.0%`] strict 16S genus recall across `4` replicates under the bundled official SILVA `138.2` SSU Ref NR99 `4,052`-genus catalog, `7/8` [`87.5%`, `7/7` in DB] shotgun species with `0` FP at `80%` online saturation stopping under the 73-species marker DB, `4/8` MAGs at `99.985%` FastGA identity, and conventional `minimap2 + samtools sort + kraken2` 32G baseline) and `5`-sample `D6331 + HCT116` human host-depletion titration (`86.3%` pure human flagged with `0` FP species, `r = 0.980` at `50%` host and `r = 0.978` at `80%` host).

## 3. Rebuilding All Publication Figures (`figures/`)

Every generator in `figures/build_fig*.py` loads live driver JSONs from `../results/` and historical campaign JSONs from `../historical_pre051/` using strict dictionary indexing (zero numeric literal `.get()` fallbacks):

```bash
for s in benchmarks/figures/build_fig*.py
do
  python3 "$s"
done
```

Automated verification (`pytest -q tests/test_portability.py tests/test_benchmarks_reproducibility.py`) checks syntax, portability, strict RFC-8259 JSON validity, absence of numeric literal fallbacks, and clean figure rendering in an isolated temporary directory.
