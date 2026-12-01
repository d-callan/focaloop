# focaloop

Standard sequencing workflows treat every public dataset as an all-or-nothing batch job — pulling full raw archives over the network, writing hundreds of gigabytes of disposable alignments, and discarding the statistical state the moment a summary table appears. `focaloop` turns sequencing analysis into a byte-budgeted feedback loop. It streams only the data required to settle a biological question — starting from compact pre-assembled Logan unitigs when available and falling back to AWS Open Data (`xsra`) or HTTP `Range` slices — updates posterior uncertainty after each wave, and stops once technical sampling noise drops below biological variation. Download stops when the answer stops moving. Every run emits a self-contained `.focaloop.tar.zst` state bundle, allowing researchers and automated agents to run new contrasts, sub-cohort filters, diversity tests, and assembly scaffold edits in seconds with zero additional downloads.

Version `0.5.0` unifies six domain loops — `expressionloop` for RNA-seq differential expression, `variationloop` for diploid and mixed-clone variant calling, `geneloop` for eukaryotic structural gene annotation, `assemblyloop` for chromosome-scale genome assembly and reference alignability, `chromatinloop` for zero-BAM 1D epigenomics and 3D Hi-C contact maps, and `metaloop` for amplicon, shotgun metagenomic, and MAG profiling — with `query` for instant post-hoc interrogation of saved state bundles. All reference-based loops share a three-way reference layer accepting built-in Galaxy CVMFS assemblies, local FASTA and annotation files, or automatic NCBI RefSeq and GenBank retrieval. The same code runs on the command line, in standalone containers, and on public Galaxy servers.

## Installation and containers

Install the complete environment and precompiled C99/OpenMP binaries from Bioconda.

```bash
mamba install -c conda-forge -c bioconda focaloop=0.5.0
```

Build from source to compile all 23 portable C99/OpenMP binaries and shared libraries into `PREFIX/bin` and `PREFIX/share/focaloop/native_cache` (`FOCALOOP_PORTABLE_ISA=1`).

```bash
make install PREFIX=/usr/local PYTHON=python3
pytest -q
```

Pull the standalone container image — which adds `xsra`, single-pass streaming `hifiasm`, `themisto`, CPU `Tiberius`, and all eight clade weight packs for offline eukaryotic gene prediction — or download the prebuilt Apptainer `.sif` from the `v0.5.0` GitHub Release.

```bash
apptainer build focaloop_0.5.0.sif docker://ghcr.io/nekrut/focaloop:0.5.0
# or download focaloop_0.5.0.sif + focaloop_0.5.0.sif.sha256 from releases/tag/v0.5.0
```

## Command line

| Command | Purpose |
|---|---|
| `focaloop expressionloop --manifest M --contrast A:B ...` | Five-stage adaptive RNA-seq loop: empirical mapper tournament, Logan unitig or inverse-depth `xsra`/HTTP `206` streaming, C99 CSR expectation-maximization with multi-strain orthology bridging, `PyDESeq2` variance-ratio stopping rule, and 31-mer borderline zoom |
| `focaloop variationloop --ploidy diploid\|haploid ...` | Cohort and single-sample variant calling from `list:paired` FASTQ, BAM, indexed CRAM ranges, or public SRA/Logan unitigs, using a 64-kb paged C accumulator, local haplotype reassembly, continuous `FORMAT/WSAF` or diploid genotyping, and parallel `bcftools` merging |
| `focaloop geneloop --clade C --protein-source ncbi\|orthodb\|history\|none ...` | Five-stage eukaryotic genome annotation loop: automatic NCBI RefSeq or OrthoDB v12 homology retrieval, `Tiberius` deep-learning seed (`auto` fallback to `fast_evidence`), OpenMP open-syncmer transcript filtering, Good-Turing UCB RNA-seq streaming, micro-exon rescue, and structural ncRNA calls |
| `focaloop assemblyloop --long-reads ... [--ref-fasta R] ...` | Bounded-RAM (`<=220 GiB`) genome assembly from PacBio HiFi or ONT R10.4 with streaming `hifiasm`, wave-stopped `YaHS` Hi-C scaffolding, Logan Trio phasing, four-signal decontamination, UL-ONT gap closing, and optional `FastGA`/`minimap2` chromosome-to-chromosome reference alignability |
| `focaloop chrom-align --asm-fasta A --ref-fasta R --out-tsv T` | Standalone chromosome-to-chromosome reference alignability, gap-compressed identity, empirical alignment QV, NGA50/LGA50, Spearman syntenic collinearity, inversion/chimera detection, and vector Oxford synteny dotplot |
| `focaloop chromatinloop --assay atac\|chip\|cutandrun\|hic ...` | Zero-BAM 1D chromatin peak calling, BigWig v4 track generation, `PyDESeq2` differential accessibility/binding, and 3D ICE-balanced Cooler/Pretext contact maps |
| `focaloop metaloop --mode auto\|amplicon\|shotgun\|mag ...` | Unified streaming 16S/18S/ITS amplicon denoising, host-depleted shotgun taxonomic/functional/AMR/strain profiling, and genome-resolved MAG binning and dereplication |
| `focaloop query --state S.focaloop.tar.zst --contrast A:B ...` | Zero-download follow-up differential contrasts, sub-cohort Hudson $F_{ST}$, microbiome PERMANOVA/two-part association, or scaffold AGP curation |

## Repository layout

| Path | Contents |
|---|---|
| `Makefile`, `scripts/build_native.py` | Pure-stdlib portable C99/OpenMP build system (`make install-native`) for all 23 native binaries and shared libraries |
| `focaloop/panexpr/`, `runners_expression.py` | Adaptive RNA-seq engine, C99 CSR EM solver, multi-reference orthology catalog, and Logan unitig expression quantifier |
| `focaloop/malariavar/`, `runners_variation.py` | Paged C pileup accumulator (`varloop_core.c`), local reassembly, Logan unitig variant caller, CRAM `.crai` range fetcher, and `WSAF`/diploid cohort caller |
| `focaloop/geneloop/`, `runners_geneloop.py` | `glcore.c` OpenMP syncmer engine, `orf_scout.c`, `homology_fetch.py` (NCBI RefSeq and OrthoDB v12), `Tiberius` integration, and splice/micro-exon refinement |
| `focaloop/assemblyloop/`, `runners_assemblyloop.py` | Streaming `asm_trim_core`, `asm_logan_yak_core`, unified `asm_hic_core`, `asm_decon_core`, wave `YaHS` controller, UL-ONT gap closer, and `chrom_align.py` synteny engine |
| `focaloop/chromatinloop/` | `chrom_core.c` 1D fragment engine, `asm_hic_core.c` 3D Hi-C kernel, BigWig v4 / Cooler v3 writers, and `PyDESeq2` differential peak solver |
| `focaloop/metaloop/` | `libmeta_core` C99/OpenMP amplicon/host/AMR/strain library, `meta_depth_stream`, compact `<50 MiB` reference bundle, and MAG pipeline |
| `tools/focaloop/` | Eight Galaxy XML wrappers (`0.5.0+galaxy0`, profile `25.0`): `expressionloop.xml`, `variationloop.xml`, `geneloop.xml`, `assemblyloop.xml`, `chrom_align.xml`, `chromatinloop.xml`, `metaloop.xml`, `focaloop_query.xml`, `macros.xml`, `.shed.yml`, and `test-data/` |
| `container/` | Reproducible `Dockerfile`, `Apptainer.def`, and `environment.yml` for `ghcr.io/nekrut/focaloop:0.5.0` |

## Galaxy deployment (`0.5.0+galaxy0`)

The eight Galaxy wrappers in `tools/focaloop/` (`suite_focaloop` `0.5.0+galaxy0`) support Galaxy History collections, public SRA/ENA Logan and raw-read streaming, and CVMFS or NCBI reference selection, starting every job command with a job-local writable `$TMPDIR` (`wrk`) for strict `--contain --cleanenv --no-mount tmp` Apptainer execution on Slurm compute nodes.

License: MIT.
