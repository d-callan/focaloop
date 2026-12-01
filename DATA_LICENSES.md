# Data, Model Weight, and Third-Party Binary Licenses

Focaloop's own Python, C99/OpenMP, Galaxy XML, and shell source code is distributed under the **MIT License**. Because the Python source/wheel distributions bundle compact biological reference panels and the standalone container image (`ghcr.io/nekrut/focaloop:0.5.0`) bundles precompiled bioinformatics tools and neural-network model weights, the composite container image carries the SPDX license identifier `LicenseRef-Mixed-MIT-GPL-CCBY`.

Every bundled reference file, model weight archive, and compiled third-party executable is listed below with its upstream provenance, release version, and license terms.

---

## 1. Bundled Reference Files in the Python Package (`focaloop/**/data/`)

| File Path | Size | Upstream Source & Version | Provenance & Purpose | License |
|---|---|---|---|---|
| `focaloop/assemblyloop/data/hallmark_microbial_organelle.syncmers.bin` | 1.0 MiB | NCBI RefSeq Organelle and Prokaryotic Genomes (Release 226, `https://www.ncbi.nlm.nih.gov/refseq/`) | Binary open-syncmer sketch (`asm_decon_core --build-sketch`) of conserved mitochondrial, plastid, and prokaryotic hallmark sequences for AssemblyLoop decontamination | Public Domain / CC0 1.0 (NCBI RefSeq) |
| `focaloop/geneloop/data/euk_rrna_core.fa` | 4.1 KiB | NCBI RefSeq Targeted Loci Ribosomal RNA (`https://www.ncbi.nlm.nih.gov/refseq/targetedloci/`, 2024 release) | Conserved eukaryotic 18S, 5.8S, and 28S rRNA core sequences used by GeneLoop structural ncRNA detection | Public Domain / CC0 1.0 (NCBI RefSeq) |
| `focaloop/metaloop/data/host_phix_human_compact.msync` | 41.5 MiB | NCBI RefSeq Human T2T-CHM13v2.0 (`GCF_009914755.1`) and Enterobacteria phage phiX174 (`NC_001422.1`) | Compact open-syncmer Bloom sketch (`meta_build_host_bloom_sketch`) for fast host and phiX174 spike-in read depletion in MetaLoop | Public Domain / CC0 1.0 (NCBI RefSeq) |
| `focaloop/metaloop/data/silva_ssu_compact.tsv.gz` | 578 KiB | SILVA SSU rRNA Database Release 138.2 (`https://www.arb-silva.de/`) paired with NCBI RefSeq Targeted Loci `NR_*` 16S/18S records | Compact 16S/18S SSU rRNA sequences and 7-rank taxonomy table for MetaLoop 8-mer naive Bayes amplicon classification | Creative Commons Attribution 4.0 (`CC BY 4.0`) |
| `focaloop/metaloop/data/silva_lsu_compact.tsv.gz` | 468 KiB | SILVA LSU rRNA Database Release 138.2 (`https://www.arb-silva.de/`) paired with NCBI RefSeq Targeted Loci `NR_*` 23S/28S records | Compact 23S/28S LSU rRNA sequences and 7-rank taxonomy table for MetaLoop amplicon classification | Creative Commons Attribution 4.0 (`CC BY 4.0`) |
| `focaloop/metaloop/data/unite_its_compact.tsv.gz` | 109 KiB | UNITE Fungal ITS Release 10.0 (`https://unite.ut.ee/`) paired with NCBI RefSeq Fungal ITS `NR_*` records | Compact fungal nuclear ribosomal ITS sequences and taxonomy table for MetaLoop fungal amplicon classification | Creative Commons Attribution-ShareAlike 4.0 (`CC BY-SA 4.0`) |
| `focaloop/metaloop/data/itsonedb_compact.tsv.gz` | 58 KiB | ITSoneDB v1.141 (`http://itsonedb.cloud.ba.infn.it/`) and NCBI RefSeq Fungal ITS1 `NR_*` records | Compact eukaryotic ITS1 sequences and taxonomy table for MetaLoop ITS1 amplicon classification | Creative Commons Attribution 4.0 (`CC BY 4.0`) |
| `focaloop/metaloop/data/amr_argnorm_compact.fasta.gz` | 299 KiB | NCBI AMRFinderPlus Reference Gene Catalog (Release 2024-07, `https://www.ncbi.nlm.nih.gov/pathogens/antimicrobial-resistance/`), cross-referenced via `argNorm` (`https://github.com/BigDataBiology/argNorm`) to CARD / ARO v3.3.0 (`https://card.mcmaster.ca/`) | Compact antimicrobial resistance nucleotide panel annotated with normalized ARO ontology terms and drug classes for MetaLoop AMR profiling | Sequences: Public Domain (NCBI). Mapping software (`argNorm`): MIT. Ontology annotations (CARD / ARO): Academic and non-commercial research use (McMaster University — commercial users require a separate CARD license) |
| `focaloop/metaloop/data/vfdb_core_compact.fasta.gz` | 733 KiB | Virulence Factor Database (`VFDB`, `http://www.mgc.ac.cn/VFs/`, 2024 Core Dataset `setA`) and NCBI RefSeq `WP_*` / `YP_*` records | Compact bacterial virulence factor nucleotide panel for MetaLoop pathogenicity factor profiling | Academic and non-commercial research attribution (NHC Key Laboratory of Systems Biology of Pathogens) |
| `focaloop/metaloop/data/plasmid_replicons_compact.fasta.gz` | 79 KiB | PlasmidFinder v2.1 (`https://bitbucket.org/genomicepidemiology/plasmidfinder_db`) and INSDC / GenBank accessions | Bacterial plasmid replicon typing nucleotide targets (`Inc` and `rep` families) for MetaLoop plasmid detection | Apache License 2.0 (PlasmidFinder) and INSDC Public Domain |
| `focaloop/metaloop/data/functional_pathways_compact.fasta.gz` | 613 KiB | NCBI RefSeq Prokaryotic Reference Genomes (Release 226, `https://www.ncbi.nlm.nih.gov/refseq/`) | Compact core metabolic and housekeeping gene nucleotide targets for MetaLoop functional pathway profiling | Public Domain / CC0 1.0 (NCBI RefSeq) |
| `focaloop/metaloop/data/shotgun_species_markers.fasta.gz` | 2.0 MiB | NCBI RefSeq Representative Prokaryotic Genomes (Release 226) annotated with GTDB R220 species cluster identifiers | Species-specific marker gene nucleotide sequences used as offline fallback markers in MetaLoop shotgun profiling | Sequences: Public Domain (NCBI RefSeq). Taxonomy labels: `CC BY-SA 4.0` (GTDB) |
| `focaloop/metaloop/data/gtdb_ncbi_bridge.tsv.gz` | 3.5 KiB | Genome Taxonomy Database (`GTDB` Release R220, `https://gtdb.ecogenomic.org/`) and NCBI Taxonomy (`https://www.ncbi.nlm.nih.gov/taxonomy/`) | Species-level cross-reference bridge mapping GTDB `s__*` lineages to NCBI Taxonomy identifiers | `CC BY-SA 4.0` (GTDB) and Public Domain (NCBI Taxonomy) |
| `focaloop/metaloop/data/prokaryote_scg.hmm.gz` and `prokaryote_scg_cutoffs.tsv` | 2.4 MiB | OrthoDB v12 Bacteria (`at2`) single-copy ortholog groups (`https://www.orthodb.org/`, formatted with HMMER 3.1b2) | 124 universal prokaryotic single-copy ortholog profile HMMs and bit-score cutoffs for MAG completeness and contamination estimation | Creative Commons Attribution 4.0 (`CC BY 4.0`, OrthoDB) |

---

## 2. Standalone Container Assets (`ghcr.io/nekrut/focaloop:0.5.0`)

The container image built from `container/Dockerfile` and `container/Apptainer.def` additionally bundles the following upstream software and model weights:

| Component | Version / Commit | Upstream URL | License |
|---|---|---|---|
| **Tiberius** (`tiberius.py` and Python package) | `v2.0.9` | `https://github.com/Gaius-Augustus/Tiberius` | MIT License |
| **Tiberius Clade Model Weights** (`tiberius_weights_v2`, `tiberius_nosm_weights_v2`, `vertebrates_weights`, `insecta_unmasked_v2`, `angiosperms_weights`, `fungi_weights`, `chlorophyta_weights`, `diatoms_weights`) | v2 (2024–2025) | `https://bioinf.uni-greifswald.de/bioinf/tiberius/models/` | MIT License (University of Greifswald, Gabriel et al. 2024) |
| **`hifiasm` (single-pass streaming fork)** | `a8b131bd6e950db384658ea09076d31291b821dc` (`feat/single-pass-stream`, based on `0.25.0`) | `https://github.com/nekrut/hifiasm` (upstream `https://github.com/chhylp123/hifiasm`) | MIT License |
| **`xsra`** | `0.2.29` | `https://crates.io/crates/xsra` | MIT License |
| **Themisto** | `v3.2.2` | `https://github.com/algbio/themisto` | GNU General Public License v2.0 (`GPL-2.0-only`) |
| **Bioconda & conda-forge runtime packages** | Pinned in `container/environment.yml` | `https://bioconda.github.io/` and `https://conda-forge.org/` | Individual open-source and academic package licenses: MIT / BSD / Apache-2.0 (`minimap2`, `samtools`, `htslib`, `strobealign`, `bwa-mem2`, `bowtie2` Artistic-2.0/GPL-3.0, `miniprot`, `yahs`, `yak`, `kallisto`, `piscem`, `kraken2`, `megahit`, `metabat2`, `sylph`, `skani`, `fastga`, `compleasm`, `hmmer`, `infernal`, `pydeseq2`), GPL-2.0 / GPL-3.0 (`bwa`, `bcftools`, `hisat2`, `salmon`, `spades`, `mmseqs2`, `trnascan-se`, `barrnap`), and UCSC Genome Browser Kent utilities academic/non-commercial license (`ucsc-bedgraphtobigwig`, `ucsc-bigwigtowig`) |

---

## 3. Attribution Notices

- **SILVA:** Quast C, Pruesse E, Yilmaz P, Gerken J, Schweer T, Yarza P, Peplies J, Glockner FO (2013). The SILVA ribosomal RNA gene database project: improved data processing and web-based tools. *Nucleic Acids Research* 41(D1):D590–D596 (`CC BY 4.0`).
- **UNITE:** Abarenkov K et al. (2024). The UNITE database for molecular identification and taxonomic communication of fungi and other eukaryotes (`CC BY-SA 4.0`).
- **ITSoneDB:** Santamaria M et al. (2018). ITSoneDB: a comprehensive collection of eukaryotic ribosomal RNA Internal Transcribed Spacer 1 (`ITS1`) sequences. *Nucleic Acids Research* 46(D1):D127–D132 (`CC BY 4.0`).
- **GTDB:** Parks DH et al. (2022). GTDB: an ongoing census of bacterial and archaeal diversity through a phylogenetically consistent, rank normalized and complete genome-based taxonomy. *Nucleic Acids Research* 50(D1):D785–D794 (`CC BY-SA 4.0`).
- **OrthoDB:** Kuznetsov D et al. (2023). OrthoDB v11: annotation of orthologs in the widest sampling of organismal diversity. *Nucleic Acids Research* 51(D1):D445–D451 (`CC BY 4.0`).
- **NCBI RefSeq & AMRFinderPlus:** O'Leary NA et al. (2016) and Feldgarden M et al. (2021), National Center for Biotechnology Information, U.S. National Library of Medicine (Public Domain).
- **CARD / ARO & argNorm:** Alcock BP et al. (2023). CARD 2023: expanded curation, support for machine learning, and resistome prediction at the Comprehensive Antibiotic Resistance Database. *Nucleic Acids Research* 51(D1):D690–D699.
- **VFDB:** Liu B et al. (2022). VFDB 2022: a general classification scheme for bacterial virulence factors. *Nucleic Acids Research* 50(D1):D912–D917.
- **Tiberius:** Gabriel L, Becker F, Hoff KJ, Stanke M (2024). Tiberius: end-to-end deep learning with an HMM for gene prediction. *Bioinformatics* 40(12):btae685 (MIT License).
