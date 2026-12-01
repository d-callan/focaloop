# Focaloop v0.5.0 Reproducible Benchmark Suite and Telemetry

This directory archives the execution drivers (`benchmarks/scripts/`), verified JSON telemetry (`benchmarks/results/`), and data-driven manuscript figure generators (`benchmarks/figures/`) supporting the unified Focaloop `v0.5.0` release and manuscript.

## Directory Layout

- `figures/build_fig1_gdraw.py` through `figures/build_fig8_combinatorial_lego_hero.py` and `figures/build_figS1_logan_20papers.py`: Portable relative-path Python figure scripts generating Figures 1 through 8 and Supplementary Figure S1 directly from JSON and trace telemetry.
- `scripts/run_live_galaxy26_050_suite.py`: Executes 14 end-to-end jobs across all 8 `Focaloop 0.5.0+galaxy0` Galaxy wrappers (`ExpressionLoop`, `VariationLoop`, `GeneLoop`, `AssemblyLoop`, `ChromAlign`, `ChromatinLoop`, `MetaLoop`, and `Focaloop Query`) against a live Galaxy `26.1+` instance.
- `scripts/run_expressionloop_v050_cohorts_and_ablation.py`: Runs all 13 bacterial `ExpressionLoop v0.5.0` cohorts (Logan unitigs and raw `xsra` streams) and 79 chained warm `Focaloop Query` contrasts.
- `scripts/run_variationloop_v050_crai_and_queries.py`: Runs like-for-like `.crai`-sliced `samtools + bcftools --ploidy 1/2` baselines alongside `VariationLoop v0.5.0` `focused_cram` mode and offline Hudson `Fst` queries on remote MalariaGEN Pf8 CRAMs.
- `scripts/run_taxon1_yeast_v050_geneloop_and_compleasm.py`: Evaluates `saccharomycetes_odb12` Compleasm on `AssemblyLoop` yeast scaffolds versus curated S288C and executes containerized `GeneLoop v0.5.0` (`--orphan-orf-scout` and Rfam `15.1` `--structural-ncrna on`) plus non-inferential `AssemblyLoop` query logging.
- `scripts/run_chromatinloop_v050_benchmarks.py`: Runs fair `9/9`-library `MemoryMax=32G` multi-tool baselines (`bowtie2 + samtools + MACS3 + bedtools`) head-to-head against `ChromatinLoop v0.5.0` across yeast ATAC-seq and fruit fly ChIP-seq + Input cohorts, including 3-seed matched-byte naive subsampling ablations for 4-wave 1D adaptive stopping.
- `scripts/run_metaloop_v050_zymo_and_cohorts.py` and `scripts/run_metaloop_v050_public_32g.py`: Run ZymoBIOMICS `D6300` (16S, shotgun 3-arm stopping ablation, and closed-reference `FastGA`/`minimap2` MAG metrology), ZymoBIOMICS `D6331` pure versus human `HCT116`-spiked host-depletion metrology, and 3 `MemoryMax=32G` multi-sample cohorts.

## Verified `v0.5.0` Result JSONs (`benchmarks/results/`)

- `live_050_galaxy26_verification.json`: `14/14` live Galaxy `26.1.dev0` jobs (`state=ok, exit_code=0`) across all `8` `0.5.0+galaxy0` tools.
- `expressionloop_v050_13cohorts_79queries.json`: `13` bacterial cohorts and `79` chained warm queries (`holdout_kind="technical_split"`, `confirmed=False` on `n < 4` arms, with Bonferroni candidate-selection multiplicity tracking).
- `variationloop_v050_crai_and_fst.json`: Like-for-like `.crai` `bcftools --ploidy 1/2` comparison and warm Hudson `Fst` verification.
- `taxon1_yeast_v050_geneloop_and_compleasm.json`: `99.87%` `saccharomycetes_odb12` scaffold Compleasm and `4,224`-gene containerized yeast `GeneLoop v0.5.0` annotation (`581` `<600 nt` single-exon CDSs and `379` Rfam `15.1` structural ncRNAs).
- `chromatinloop_v050_32g_benchmarks.json`: Fair `9/9` `MemoryMax=32G` `ChromatinLoop v0.5.0` cohort benchmarks and 4-wave 1D stopping ablation.
- `zymo_v050_metrology_summary.json` and `metaloop_v050_public_cohorts_32g.json`: ZymoBIOMICS `D6300`/`D6331` metrology, 3-arm shotgun stopping ablation, and `MemoryMax=32G` amplicon, shotgun, and constructed 4-genome MAG cohorts.
- `iwc_focaloop_mapping.json`, `iwc_chromatinloop_14cases.json`, `iwc_metaloop_45cases.json`, and `insdc_archive_census.json`: Galaxy IWC workflow census, custom-harness equivalence telemetry, and live ENA Portal API global archive audit.
