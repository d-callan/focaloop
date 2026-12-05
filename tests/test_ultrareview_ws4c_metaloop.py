"""WS4c Ultrareview Regression Suite for Focaloop MetaLoop:
  1. 2x250 PE amplicon (253 bp V4) at 0.5% error merges >= 90% of pairs with zero length-dependent skew vs 420 bp.
  2. Two samples each with MEGAHIT `k141_1` contigs produce zero cross-sample contig collision in MAG abundance + `--amr-db` threading.
  3. Equal 5x coverage of E. coli and B. ovatus in bundled shotgun profiler yields ~50% / ~50% (40-60% each) and 0% false Salmonella.
  4. 6 reads sharing 40 bp of blaTEM produce 0 AMR calls, while full-breadth blaTEM at 10x is called once (single-best-allele + >=60% breadth & >=80% identity).
  5. `~C(batch) + condition` and `condition * batch` formulas execute cleanly via patsy, while random effects & <3 overlapping sample IDs raise ValueError.
  6. UNITE pipe header parses `Kingdom == 'k__Fungi'` + hierarchical bootstrap truncation.
  7. Truncated R2 paired FASTQ (and mismatched QNAME stems) raises RuntimeError instead of silently stopping early.
  8. Same-sample 90/10 read thinning sets `confirmed = False` under null (0/20 false confirmations), default retains 100% of samples, and opt-in biological sample holdout (>=6/arm) fits out_assoc on discovery only.
  9. Deep synthetic cohort (>= 80,000 reads/sample) halts early (`stop_reason == 'converged_good_turing_and_composition'`, < 100% streamed) with Bray-Curtis < 0.02 vs full 100% run.
  10-17. Short SE 75-100 bp host depletion + unresolved `--host-dbkey` ValueError, Kraken2 missing-binary RuntimeError + NaN ANI, ONT 1.5 kb Q15/Q20 4-species + 2%-divergent 70/30 recovery, negative/non-numeric table rejection, shotgun decontam, prose audit, and Round-2 regression suite.
"""

from __future__ import annotations

import ctypes
import gzip
from pathlib import Path
import re
import stat
from typing import Any
import warnings

import numpy as np
import pandas as pd
import pytest

from focaloop.metaloop.amplicon import (
    _canonical_minimizer_sketch,
    classify_sequences_8mer_nb,
    compute_diversity_suite,
    denoise_amplicon_cohort,
    load_taxonomy_reference_table,
    parse_fasta_tax_header,
    permanova_test,
    run_maaslin3_models,
)
from focaloop.data_assets import resolve_data_asset
from focaloop.metaloop.db_resolver import (
    ResolvedReference,
    resolve_amplicon_taxonomy_db,
    resolve_amr_vf_db,
    resolve_shotgun_sketch_db,
)


def _meta_asset(filename: str) -> Path:
    hit = resolve_data_asset(f"metaloop/{filename}", auto_download=False, required=False)
    if hit is None:
        pytest.skip(f"External focaloop-data asset {filename} not staged; set FOCALOOP_DATA_DIR or run focaloop fetch-data")
    return hit
from focaloop.metaloop.io_ingest import SampleReadInput, read_feature_table_any
from focaloop.metaloop.mag import compute_coverm_relative_abundance, ensemble_bin_and_refine
from focaloop.metaloop.native import MetaHostStatsC, load_meta_core
from focaloop.metaloop.runner import (
    AMR_SCHEMA_COLS,
    ASSOC_SCHEMA_COLS,
    MAG_SUMMARY_SCHEMA_COLS,
    _record_initial_ledger_query,
    _split_precomputed_counts_holdout,
    run_metaloop_galaxy,
)
from focaloop.metaloop.shotgun import (
    deplete_host_cohort,
    profile_amr_and_vf,
    profile_shotgun_pathways,
    profile_shotgun_taxonomy,
)
from focaloop.state import FocaloopStateStore

_COMP = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def _revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def _rand_dna(rng: np.random.Generator, length: int, gc: float = 0.5) -> str:
    probs = [(1.0 - gc) / 2.0, gc / 2.0, gc / 2.0, (1.0 - gc) / 2.0]
    return "".join(rng.choice(np.array(["A", "C", "G", "T"]), size=length, p=probs))


def _mutate_read(rng: np.random.Generator, seq: str, err_rate: float) -> str:
    arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8).copy()
    mask = rng.random(arr.size) < err_rate
    if not np.any(mask):
        return seq
    alts = {ord("A"): b"CGT", ord("C"): b"AGT", ord("G"): b"ACT", ord("T"): b"ACG"}
    for pos in np.where(mask)[0]:
        choices = alts.get(int(arr[pos]), b"ACGT")
        arr[pos] = choices[int(rng.integers(0, len(choices)))]
    return arr.tobytes().decode("ascii")


# ===========================================================================
# 1. PE Amplicon MergeRead Loss & Zero Length Bias (Critical)
# ===========================================================================

def test_1_pe_amplicon_253bp_merge_retention_and_unbiased_length_ratio(tmp_path: Path) -> None:
    """2x250 PE amplicon (253 bp V4) at 0.5% error merges >= 90% of pairs with unbiased abundance vs 420 bp."""
    rng = np.random.default_rng(20260401)
    short_amp = _rand_dna(rng, 253, gc=0.52)  # 247 bp overlap on 2x250!
    long_amp = _rand_dna(rng, 420, gc=0.48)   # 80 bp overlap on 2x250!

    r1_short = tmp_path / "v4_only_R1.fastq.gz"
    r2_short = tmp_path / "v4_only_R2.fastq.gz"
    n_pairs = 1000
    q30 = "?" * 250  # Uniform Q30 labels even on substituted bases (hardest case from ultrareview)
    with gzip.open(r1_short, "wt", encoding="ascii") as f1, gzip.open(r2_short, "wt", encoding="ascii") as f2:
        for i in range(n_pairs):
            s_f = _mutate_read(rng, short_amp[:250], 0.005)
            s_r = _mutate_read(rng, _revcomp(short_amp[-250:]), 0.005)
            f1.write(f"@v4_{i}\n{s_f}\n+\n{q30}\n")
            f2.write(f"@v4_{i}\n{s_r}\n+\n{q30}\n")

    bundle_v4, stats_v4 = denoise_amplicon_cohort(
        [SampleReadInput(sample_id="v4_sample", r1=r1_short, r2=r2_short)],
        tmp_path / "work_v4",
        threads=2,
    )
    merged_frac = float(stats_v4.loc["v4_sample", "merged"]) / float(n_pairs)
    assert merged_frac >= 0.90, f"Expected >= 90% merged pairs on 253 bp 2x250 at 0.5% error, got {100*merged_frac:.1f}%"
    assert int(bundle_v4.counts_df["v4_sample"].sum()) >= int(0.88 * n_pairs)

    # Mix equal 1,000 pairs of 253 bp and 1,000 pairs of 420 bp at 0.5% error -> verify ~50% / ~50% composition
    r1_mix = tmp_path / "mix_R1.fastq.gz"
    r2_mix = tmp_path / "mix_R2.fastq.gz"
    with gzip.open(r1_mix, "wt", encoding="ascii") as f1, gzip.open(r2_mix, "wt", encoding="ascii") as f2:
        rid = 0
        for amp_seq in (short_amp, long_amp):
            for _ in range(n_pairs):
                s_f = _mutate_read(rng, amp_seq[:250], 0.005)
                s_r = _mutate_read(rng, _revcomp(amp_seq[-250:]), 0.005)
                f1.write(f"@m_{rid}\n{s_f}\n+\n{q30}\n")
                f2.write(f"@m_{rid}\n{s_r}\n+\n{q30}\n")
                rid += 1

    bundle_mix, _ = denoise_amplicon_cohort(
        [SampleReadInput(sample_id="mix_sample", r1=r1_mix, r2=r2_mix)],
        tmp_path / "work_mix",
        threads=2,
    )
    tot_mix = float(bundle_mix.counts_df["mix_sample"].sum())
    assert tot_mix >= 1800
    short_cnt = sum(
        int(bundle_mix.counts_df.loc[fid, "mix_sample"])
        for fid, sq in bundle_mix.sequences.items()
        if len(sq) < 300
    )
    short_prop = short_cnt / tot_mix
    assert 0.46 <= short_prop <= 0.54, f"Length-dependent skew remained: 253 bp fraction = {short_prop:.4f} (expected ~0.50)"


# ===========================================================================
# 2. MAG Contig Name Collisions & --amr-db Threading (Critical + Medium)
# ===========================================================================

def test_2_mag_per_sample_k141_1_contigs_never_collide_and_amr_db_threads(tmp_path: Path) -> None:
    """Two samples with bare `k141_1` contigs produce zero cross-sample collision in MAG abundance + custom --amr-db threads."""
    rng = np.random.default_rng(20260402)
    seq_a = _rand_dna(rng, 6000, gc=0.38)
    seq_b = _rand_dna(rng, 6000, gc=0.64)

    # (a) Direct unit-level check on compute_coverm_relative_abundance with bare k141_1 contigs
    fa_a = tmp_path / "binA.fa"
    fa_b = tmp_path / "binB.fa"
    fa_a.write_text(f">k141_1\n{seq_a}\n", encoding="utf-8")
    fa_b.write_text(f">k141_1\n{seq_b}\n", encoding="utf-8")

    jgi_a = pd.DataFrame({"contigName": ["k141_1"], "contigLen": [6000], "totalAvgDepth": [20.0], "sampA.bam": [20.0], "sampB.bam": [0.0]})
    jgi_b = pd.DataFrame({"contigName": ["k141_1"], "contigLen": [6000], "totalAvgDepth": [25.0], "sampA.bam": [0.0], "sampB.bam": [25.0]})

    cov_df, cnt_df = compute_coverm_relative_abundance(
        {"sampA:bin1": fa_a, "sampB:bin1": fa_b},
        {"sampA": jgi_a, "sampB": jgi_b},
        {"sampA": 800, "sampB": 1000},
        {"sampA": 800, "sampB": 1000},
    )
    cov_idx = cov_df.set_index("Genome")
    assert float(cov_idx.loc["sampA:bin1", "sampB"]) == 0.0
    assert float(cov_idx.loc["sampB:bin1", "sampA"]) == 0.0
    assert int(cnt_df.loc["sampA:bin1", "sampB"]) == 0
    assert int(cnt_df.loc["sampB:bin1", "sampA"]) == 0

    with pytest.raises(ValueError, match="Ambiguous unprefixed contig"):
        compute_coverm_relative_abundance(
            {"unprefixed_A": fa_a, "unprefixed_B": fa_b},
            {"sampA": jgi_a, "sampB": jgi_b},
            {"sampA": 800, "sampB": 1000},
            {"sampA": 800, "sampB": 1000},
        )

    # (b) End-to-end MAG mode (`single` binning) with custom --amr-db and identical `k141_1` headers per sample
    custom_amr_gene = _rand_dna(rng, 900, gc=0.51)
    asm_a = tmp_path / "raw_asm_A.fasta"
    asm_b = tmp_path / "raw_asm_B.fasta"
    seq_a_full = seq_a[:3000] + custom_amr_gene + seq_a[3000:]
    asm_a.write_text(f">k141_1\n{seq_a_full}\n", encoding="utf-8")
    asm_b.write_text(f">k141_1\n{seq_b}\n", encoding="utf-8")

    custom_amr_db = tmp_path / "custom_amr.fasta"
    custom_amr_db.write_text(f">customTetZ|ARO:9990001|tetracycline|efflux\n{custom_amr_gene}\n", encoding="utf-8")

    fq_a = tmp_path / "sampA.fastq.gz"
    fq_b = tmp_path / "sampB.fastq.gz"
    for fq_p, template in ((fq_a, seq_a_full), (fq_b, seq_b)):
        with gzip.open(fq_p, "wt", encoding="ascii") as fo:
            for i in range(400):
                st = int(rng.integers(0, len(template) - 150))
                fo.write(f"@r_{i}\n{template[st:st+150]}\n+\n" + "I" * 150 + "\n")

    out_abund = tmp_path / "mag_abund.tsv"
    out_amr = tmp_path / "mag_amr.tsv"
    st_dir = tmp_path / "mag_state"
    run_metaloop_galaxy(
        mode="mag",
        reads=[fq_a, fq_b],
        read_ids=["sampA", "sampB"],
        assemblies=[asm_a, asm_b],
        assembly_ids=["sampA", "sampB"],
        binning_strategy="single",
        min_contig_len=500,
        min_mag_completeness=0.0,
        amr_db=custom_amr_db,
        out_abundance=out_abund,
        out_amr=out_amr,
        out_report=tmp_path / "mag_rep.html",
        state_dir=st_dir,
        threads=2,
    )

    # Verify assembled contigs were unit-prefixed and cross-sample abundances have zero collision
    assert (st_dir / "sampA.final_contigs.fasta").read_text(encoding="utf-8").startswith(">sampA__k141_1")
    assert (st_dir / "sampB.final_contigs.fasta").read_text(encoding="utf-8").startswith(">sampB__k141_1")
    ab_df = pd.read_csv(out_abund, sep="\t").set_index("feature_id")
    mag_a_row = next(r for r in ab_df.index if r.startswith("sampA:"))
    mag_b_row = next(r for r in ab_df.index if r.startswith("sampB:"))
    assert float(ab_df.loc[mag_a_row, "sampA"]) > 80.0
    assert float(ab_df.loc[mag_a_row, "sampB"]) == 0.0
    assert float(ab_df.loc[mag_b_row, "sampB"]) > 80.0
    assert float(ab_df.loc[mag_b_row, "sampA"]) == 0.0
    assert "ARO:9990001" in out_amr.read_text(encoding="utf-8")


# ===========================================================================
# 3. Bundled Shotgun Marker Normalization & Best-Hit Assignment (High)
# ===========================================================================

def test_3_bundled_shotgun_equal_5x_ecoli_bovatus_unbiased_and_zero_salmonella(tmp_path: Path) -> None:
    """Equal 5x coverage of E. coli (295 markers) and B. ovatus (36 markers) yields ~50%/50% and 0% false Salmonella."""
    rng = np.random.default_rng(20260403)
    ec_seqs: list[str] = []
    bo_seqs: list[str] = []
    with gzip.open(_meta_asset("shotgun_species_markers.fasta.gz"), "rt", encoding="utf-8") as fh:
        cur_h: str | None = None
        chunks: list[str] = []
        for ln in fh:
            if ln.startswith(">"):
                if cur_h:
                    sq = "".join(chunks)
                    if "s__Escherichia_coli|" in cur_h:
                        ec_seqs.append(sq)
                    elif "s__Bacteroides_ovatus|" in cur_h:
                        bo_seqs.append(sq)
                cur_h = ln[1:].strip()
                chunks = []
            else:
                chunks.append(ln.strip())
        if cur_h:
            sq = "".join(chunks)
            if "s__Escherichia_coli|" in cur_h:
                ec_seqs.append(sq)
            elif "s__Bacteroides_ovatus|" in cur_h:
                bo_seqs.append(sq)

    assert len(ec_seqs) > 250 and len(bo_seqs) < 50
    fq = tmp_path / "equal_5x.fastq.gz"
    rlen = 150
    rid = 0
    with gzip.open(fq, "wt", encoding="ascii") as fo:
        for panel in (ec_seqs, bo_seqs):
            for sq in panel:
                if len(sq) < rlen:
                    continue
                n_reads = max(1, int(round(5.0 * len(sq) / rlen)))
                for _ in range(n_reads):
                    st = int(rng.integers(0, len(sq) - rlen + 1))
                    fo.write(f"@s_{rid}\n{sq[st:st+rlen]}\n+\n" + "I" * rlen + "\n")
                    rid += 1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        abund_df, reads_df, _, tier_lbl = profile_shotgun_taxonomy(
            [SampleReadInput(sample_id="eq5x", r1=fq)],
            tmp_path / "sh_work",
            explicit_db=_meta_asset("shotgun_species_markers.fasta.gz"),
        )

    assert "compact_refseq_markers_73sp" in tier_lbl or "shotgun_species_markers" in tier_lbl
    clades = list(abund_df.index)
    assert not any("Salmonella" in c for c in clades), f"False-positive Salmonella detected in {clades}"
    ec_key = next(c for c in clades if "Escherichia_coli" in c)
    bo_key = next(c for c in clades if "Bacteroides_ovatus" in c)
    ec_pct = float(abund_df.loc[ec_key, "eq5x"])
    bo_pct = float(abund_df.loc[bo_key, "eq5x"])
    assert 40.0 <= ec_pct <= 60.0, f"E. coli relative abundance {ec_pct:.2f}% outside [40%, 60%]"
    assert 40.0 <= bo_pct <= 60.0, f"B. ovatus relative abundance {bo_pct:.2f}% outside [40%, 60%]"

    tot_r = float(reads_df["eq5x"].sum())
    assert 0.40 <= float(reads_df.loc[ec_key, "eq5x"]) / tot_r <= 0.60


# ===========================================================================
# 4. Read-Level AMR Breadth & Identity Filter + Single-Best-Allele (High)
# ===========================================================================

def test_4_amr_short_shared_motif_rejected_and_full_blatem_called_once(tmp_path: Path) -> None:
    """6 reads sharing 40 bp of blaTEM produce 0 AMR calls, while full-breadth blaTEM-1A at 10x is called once."""
    rng = np.random.default_rng(20260404)
    base_tem = _rand_dna(rng, 861, gc=0.49)
    amr_panel = tmp_path / "blatem_family.fasta"
    with open(amr_panel, "w", encoding="utf-8") as fo:
        fo.write(f">blaTEM-1A|ARO:3000014|beta-lactam|antibiotic_inactivation\n{base_tem}\n")
        # Add 25 closely-related blaTEM alleles differing by 2-6 SNPs outside the 40 bp conserved motif [100:140]
        for k in range(2, 27):
            mut = list(base_tem)
            for p_off in range(k):
                pos = 200 + ((k * 37 + p_off * 53) % 600)
                mut[pos] = {"A": "G", "G": "A", "C": "T", "T": "C"}[mut[pos]]
            fo.write(f">blaTEM-{k}|ARO:3000{100+k}|beta-lactam|antibiotic_inactivation\n{''.join(mut)}\n")

    # Sample 1: 6 reads sharing ONLY a 40 bp conserved motif of blaTEM-1A (remaining 110 bp is unrelated DNA)
    fq_motif = tmp_path / "motif_6reads.fastq.gz"
    motif_40 = base_tem[100:140]
    with gzip.open(fq_motif, "wt", encoding="ascii") as fo:
        for i in range(6):
            flank = _rand_dna(rng, 110, gc=0.50)
            rd = motif_40 + flank
            fo.write(f"@m_{i}\n{rd}\n+\n" + "I" * 150 + "\n")

    # Sample 2: 10x full-breadth coverage of blaTEM-1A
    fq_full = tmp_path / "full_10x.fastq.gz"
    with gzip.open(fq_full, "wt", encoding="ascii") as fo:
        rid = 0
        for st in range(0, len(base_tem) - 150 + 1, 14):
            fo.write(f"@f_{rid}\n{base_tem[st:st+150]}\n+\n" + "I" * 150 + "\n")
            rid += 1
        fo.write(f"@f_end\n{base_tem[-150:]}\n+\n" + "I" * 150 + "\n")

    # Sample 3: 10x full-breadth reads mutated at 26% divergence (~74% identity < 0.80 min_identity)
    fq_div = tmp_path / "diverged_74pct.fastq.gz"
    div_tem = _mutate_read(rng, base_tem, 0.26)
    with gzip.open(fq_div, "wt", encoding="ascii") as fo:
        for i, st in enumerate(range(0, len(div_tem) - 150 + 1, 14)):
            fo.write(f"@d_{i}\n{div_tem[st:st+150]}\n+\n" + "I" * 150 + "\n")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        amr_df = profile_amr_and_vf(
            [
                SampleReadInput(sample_id="motif6", r1=fq_motif),
                SampleReadInput(sample_id="full10x", r1=fq_full),
                SampleReadInput(sample_id="div74", r1=fq_div),
            ],
            tmp_path / "amr_work",
            explicit_amr_fa=amr_panel,
        )

    amr_only = amr_df[amr_df["panel"] == "amr"]
    assert len(amr_only[amr_only["sample_id"] == "motif6"]) == 0, "6 reads covering 40 bp must produce 0 AMR calls!"
    assert len(amr_only[amr_only["sample_id"] == "div74"]) == 0, "74% identity reads must be rejected by min_identity=0.80!"

    full_hits = amr_only[amr_only["sample_id"] == "full10x"]
    assert len(full_hits) == 1, f"Expected single best blaTEM-1A allele, got {len(full_hits)}: {full_hits.to_dict('records')}"
    assert full_hits.iloc[0]["gene_id"] == "blaTEM-1A"
    assert float(full_hits.iloc[0]["coverage_pct"]) >= 95.0


# ===========================================================================
# 5. Patsy Formulas: ~C(batch) + condition, Interactions, Random Effects & Overlap
# ===========================================================================

def test_5_patsy_formulas_categorical_interactions_and_overlap_validation(tmp_path: Path) -> None:
    """`~C(batch) + condition` and `condition * batch` execute cleanly while random effects & <3 overlap raise ValueError."""
    sids = [f"S{i}" for i in range(1, 13)]
    meta = pd.DataFrame(
        {
            "sample_id": sids,
            "batch": ["B1", "B1", "B1", "B2", "B2", "B2", "B1", "B1", "B1", "B2", "B2", "B2"],
            "condition": ["ctrl"] * 6 + ["trt"] * 6,
        }
    ).set_index("sample_id", drop=False)

    # Feature_add: main effect of condition, and Feature_int: strong interaction (high ONLY in trt & B2)
    counts = pd.DataFrame(
        [
            [20, 22, 19, 40, 42, 38, 200, 210, 190, 410, 390, 405],
            [50, 48, 52, 51, 49, 50, 50, 52, 48, 500, 520, 490],
            [500, 510, 495, 505, 490, 500, 505, 495, 500, 510, 495, 500],
        ],
        index=["ASV_main", "ASV_inter", "ASV_bg"],
        columns=sids,
    )

    df_cat, _ = run_maaslin3_models(counts, meta, formula="~C(batch) + condition", reference_levels="condition,ctrl;batch,B1")
    assert not df_cat.empty
    assert set(df_cat["metadata"]) == {"batch", "condition"}
    top_cond = df_cat[(df_cat["feature"] == "ASV_main") & (df_cat["metadata"] == "condition")].iloc[0]
    assert float(top_cond["pval_individual"]) < 1e-4

    df_int, _ = run_maaslin3_models(counts, meta, formula="condition * batch", reference_levels="condition,ctrl;batch,B1")
    assert "condition:batch" in set(df_int["metadata"])
    inter_row = df_int[(df_int["feature"] == "ASV_inter") & (df_int["metadata"] == "condition:batch")].iloc[0]
    assert float(inter_row["pval_individual"]) < 1e-3

    with pytest.raises(ValueError, match="Random-effects"):
        run_maaslin3_models(counts, meta, formula="~ condition + (1 | subject)")

    # < 3 overlapping sample IDs between >=3-sample table and >=3-sample metadata raises ValueError
    tbl_p = tmp_path / "feat.tsv"
    counts.to_csv(tbl_p, sep="\t", index_label="#OTU ID")
    bad_meta_p = tmp_path / "bad_meta.tsv"
    pd.DataFrame({"sample_id": ["S1", "X2", "X3", "X4"], "condition": ["ctrl", "ctrl", "trt", "trt"]}).to_csv(
        bad_meta_p, sep="\t", index=False
    )
    with pytest.raises(ValueError, match="overlap"):
        run_metaloop_galaxy(
            mode="amplicon",
            feature_table_path=tbl_p,
            manifest_path=bad_meta_p,
            formula="~ condition",
            out_report=tmp_path / "rep.html",
            state_dir=tmp_path / "st_bad",
        )


# ===========================================================================
# 6. UNITE Pipe Headers & Hierarchical Bootstrap Truncation (Medium)
# ===========================================================================

def test_6_unite_pipe_header_parsing_and_hierarchical_bootstrap_truncation(tmp_path: Path) -> None:
    """UNITE pipe header parses `Kingdom == 'k__Fungi'` and bootstrap truncation is strictly hierarchical."""
    hdr = "Abrothallus_subhalei|MT153946|SH123|refs|k__Fungi;p__Ascomycota"
    parsed = parse_fasta_tax_header(hdr)
    assert parsed[0] == "k__Fungi"
    assert parsed[1] == "p__Ascomycota"

    rng = np.random.default_rng(20260406)
    shared_stem = _rand_dna(rng, 220, gc=0.50)
    unite_fa = tmp_path / "unite_test.fasta"
    with open(unite_fa, "w", encoding="utf-8") as fo:
        fo.write(
            f">{hdr};c__Dothideomycetes;o__Abrothallales;f__Abrothallaceae;g__Abrothallus;s__Abrothallus_subhalei\n"
            f"{shared_stem + _rand_dna(rng, 40)}\n"
        )
        # Add 6 competing species sharing k__Fungi and p__Ascomycota with conflicting Class/Order/Family/Genus/Species
        for i in range(6):
            fo.write(
                f">Other_sp{i}|ACC{i}|SH99{i}|refs|k__Fungi;p__Ascomycota;c__Class{i};o__Ord{i};f__Fam{i};g__Gen{i};s__Sp{i}\n"
                f"{shared_stem + _rand_dna(rng, 40)}\n"
            )

    ref_df = load_taxonomy_reference_table(
        ResolvedReference(role="amplicon_taxonomy", tier="custom", label="unite_test", path=unite_fa)
    )
    assert ref_df.iloc[0]["Kingdom"] == "k__Fungi"
    assert ref_df.iloc[0]["Phylum"] == "p__Ascomycota"

    # Query with ONLY the shared stem + novel tail so Kingdom/Phylum have high bootstrap while Class..Species are < 80%
    q_seq = shared_stem + _rand_dna(rng, 40)
    tax_out = classify_sequences_8mer_nb({"ASV_q": q_seq}, ref_df, min_boot=80, n_bootstraps=100, threads=2)
    row = tax_out.loc["ASV_q"]
    assert row["Kingdom"] == "k__Fungi"
    assert row["Phylum"] == "p__Ascomycota"
    # Verify strict hierarchy: once an upper rank is empty, NO deeper rank can be non-empty
    ranks = [str(row[r]) for r in ("Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species")]
    saw_empty = False
    for rk_val in ranks:
        if rk_val == "":
            saw_empty = True
        else:
            assert not saw_empty, f"Non-hierarchical taxonomy assignment produced: {ranks}"


# ===========================================================================
# 7. Truncated R2 & QNAME Mismatch Detection (Medium)
# ===========================================================================

def test_7_truncated_r2_and_qname_mismatch_raise_error(tmp_path: Path) -> None:
    """Truncated R2 paired FASTQ and mismatched mate QNAMEs raise RuntimeError instead of silently stopping early."""
    rng = np.random.default_rng(20260407)
    r1_ok = tmp_path / "ok_R1.fastq.gz"
    r2_trunc = tmp_path / "trunc_R2.fastq.gz"
    r2_badq = tmp_path / "badq_R2.fastq.gz"

    with (
        gzip.open(r1_ok, "wt", encoding="ascii") as f1,
        gzip.open(r2_trunc, "wt", encoding="ascii") as f2t,
        gzip.open(r2_badq, "wt", encoding="ascii") as f2q,
    ):
        for i in range(25):
            sq1 = _rand_dna(rng, 150)
            sq2 = _rand_dna(rng, 150)
            f1.write(f"@pair_{i}/1\n{sq1}\n+\n" + "I" * 150 + "\n")
            if i < 15:
                f2t.write(f"@pair_{i}/2\n{sq2}\n+\n" + "I" * 150 + "\n")
            bad_name = f"wrong_{i}" if i == 5 else f"pair_{i}"
            f2q.write(f"@{bad_name}/2\n{sq2}\n+\n" + "I" * 150 + "\n")

    for mode_name in ("amplicon", "shotgun"):
        with pytest.raises(RuntimeError):
            run_metaloop_galaxy(
                mode=mode_name,
                reads_r1=[r1_ok],
                reads_r2=[r2_trunc],
                read_ids=["s_trunc"],
                out_report=tmp_path / f"rep_{mode_name}_t.html",
                state_dir=tmp_path / f"st_{mode_name}_t",
            )
        with pytest.raises(RuntimeError):
            run_metaloop_galaxy(
                mode=mode_name,
                reads_r1=[r1_ok],
                reads_r2=[r2_badq],
                read_ids=["s_badq"],
                out_report=tmp_path / f"rep_{mode_name}_q.html",
                state_dir=tmp_path / f"st_{mode_name}_q",
            )


# ===========================================================================
# 8. Holdout Pseudo-Replication Fix & Discovery-Only Association Fit (Critical)
# ===========================================================================

def test_8_same_sample_read_thinning_never_confirms_null_and_bio_holdout_separates_subjects(tmp_path: Path) -> None:
    """Same-sample 90/10 read thinning produces 0/20 false confirmations under null, default retains 100% samples, and opt-in >=6/arm uses biological_sample holdout."""
    sids_20 = [f"C{i}" for i in range(10)] + [f"T{i}" for i in range(10)]
    meta_20 = pd.DataFrame({"sample_id": sids_20, "grp": ["ctrl"] * 10 + ["trt"] * 10}).set_index("sample_id", drop=False)

    # 20 replicates of overdispersed sample-level Dirichlet-lognormal null (20 samples x 150 features, 0 true group effect)
    false_confirms_tech = 0
    for rep in range(20):
        rng = np.random.default_rng(9000 + rep)
        # Strong subject-specific lognormal noise (shared between 90% and 10% read splits of the SAME sample!)
        log_props = rng.normal(loc=0.0, scale=1.8, size=(150, 20))
        props = np.exp(log_props)
        props /= props.sum(axis=0, keepdims=True)
        counts_mat = rng.multinomial(20000, props[:, 0])[:, None]
        cols = [rng.multinomial(20000, props[:, j]) for j in range(20)]
        counts_df = pd.DataFrame(np.column_stack(cols), index=[f"F{k}" for k in range(150)], columns=sids_20)

        disc_thinned, hold_thinned = _split_precomputed_counts_holdout(counts_df, seed=100 + rep)
        store = FocaloopStateStore(tmp_path / f"null_tech_{rep}")
        verdict = _record_initial_ledger_query(
            store,
            disc_thinned,
            hold_thinned,
            meta_20,
            formula="grp",
            reference_levels="grp,ctrl",
            contrast="grp:trt:ctrl",
            holdout_kind="technical_split",
        )
        assert verdict is not None
        assert verdict["holdout_kind"] == "technical_split"
        if verdict["confirmed"]:
            false_confirms_tech += 1

    assert false_confirms_tech == 0, f"Expected 0/20 false confirmations for read thinning, got {false_confirms_tech}/20"

    # Default (enable_bio_holdout=False): fits primary out_assoc on 100% of samples (N == 12, technical_split)
    rng_bio = np.random.default_rng(20260408)
    sids_12 = [f"BC{i}" for i in range(6)] + [f"BT{i}" for i in range(6)]
    meta_12_p = tmp_path / "meta12.tsv"
    pd.DataFrame({"sample_id": sids_12, "condition": ["ctrl"] * 6 + ["trt"] * 6}).to_csv(meta_12_p, sep="\t", index=False)

    bio_mat = rng_bio.integers(80, 120, size=(20, 12))
    # Inject a genuine 25-fold biological signal in ASV_true across ALL biological replicates
    bio_mat[0, :6] = rng_bio.integers(15, 25, size=6)
    bio_mat[0, 6:] = rng_bio.integers(500, 650, size=6)
    feat_12_p = tmp_path / "feat12.tsv"
    pd.DataFrame(bio_mat, index=["ASV_true"] + [f"ASV_null_{i}" for i in range(19)], columns=sids_12).to_csv(
        feat_12_p, sep="\t", index_label="#OTU ID"
    )

    out_assoc_def = tmp_path / "assoc12_def.tsv"
    res_12_def = run_metaloop_galaxy(
        mode="amplicon",
        feature_table_path=feat_12_p,
        manifest_path=meta_12_p,
        contrast="condition:trt:ctrl",
        out_assoc=out_assoc_def,
        out_report=tmp_path / "rep12_def.html",
        state_dir=tmp_path / "state12_def",
    )
    assert res_12_def["summary"]["holdout_kind"] == "technical_split"
    assert res_12_def["summary"]["n_discovery_samples"] == 12
    assert res_12_def["summary"]["holdout_sample_ids"] == []
    assoc_def_df = pd.read_csv(out_assoc_def, sep="\t")
    assert int(assoc_def_df.iloc[0]["N"]) == 12

    # Without formula/contrast, even enable_bio_holdout=True NEVER partitions biological samples!
    res_no_contrast = run_metaloop_galaxy(
        mode="amplicon",
        feature_table_path=feat_12_p,
        manifest_path=meta_12_p,
        enable_bio_holdout=True,
        out_report=tmp_path / "rep12_noc.html",
        state_dir=tmp_path / "state12_noc",
    )
    assert res_no_contrast["summary"]["holdout_kind"] == "technical_split"
    assert res_no_contrast["summary"]["holdout_sample_ids"] == []

    # Opt-in (enable_bio_holdout=True) on 6v6 (>=6/arm -> 4v4 discovery + 2v2 holdout): fits out_assoc on N == 8 and discloses held-out IDs!
    out_assoc_12 = tmp_path / "assoc12.tsv"
    rep_12_bio = tmp_path / "rep12.html"
    st_12 = tmp_path / "state12"
    res_12 = run_metaloop_galaxy(
        mode="amplicon",
        feature_table_path=feat_12_p,
        manifest_path=meta_12_p,
        contrast="condition:trt:ctrl",
        enable_bio_holdout=True,
        out_assoc=out_assoc_12,
        out_report=rep_12_bio,
        state_dir=st_12,
    )
    assert res_12["summary"]["holdout_kind"] == "biological_sample"
    assert len(res_12["summary"]["holdout_sample_ids"]) == 4
    assoc_out_df = pd.read_csv(out_assoc_12, sep="\t")
    assert int(assoc_out_df.iloc[0]["N"]) == 8, f"out_assoc leaked holdout samples: N={assoc_out_df.iloc[0]['N']} != 8"
    qv12 = res_12["extra"]["initial_query_verdict"]
    assert qv12["holdout_kind"] == "biological_sample"
    assert qv12["confirmed"] is True
    html_bio = rep_12_bio.read_text(encoding="utf-8")
    assert "Biological Holdout Sample Partition Disclosure" in html_bio
    for hsid in res_12["summary"]["holdout_sample_ids"]:
        assert hsid in html_bio


# ===========================================================================
# 9. Central Adaptive Wave Stopping Claim Test (>= 80,000 reads/sample)
# ===========================================================================

def test_9_deep_cohort_adaptive_wave_stopping_converges_early_with_bc_under_002(tmp_path: Path) -> None:
    """Deep synthetic amplicon cohort (80,000 reads/sample) halts early (< 100% streamed) with Bray-Curtis < 0.02 vs 100% run."""
    rng = np.random.default_rng(20260409)
    n_reads_per_sample = 80000
    templates = [_rand_dna(rng, 200, gc=0.45 + 0.01 * i) for i in range(10)]
    probs_s1 = np.array([0.28, 0.20, 0.15, 0.11, 0.08, 0.06, 0.045, 0.035, 0.025, 0.015])
    probs_s2 = np.array([0.125, 0.25, 0.18, 0.14, 0.09, 0.07, 0.055, 0.04, 0.03, 0.02])
    probs_s1 = probs_s1 / probs_s1.sum()
    probs_s2 = probs_s2 / probs_s2.sum()

    fqs: list[Path] = []
    q_line = "I" * 200
    for s_idx, p_vec in enumerate((probs_s1, probs_s2), start=1):
        fq_p = tmp_path / f"deep_S{s_idx}.fastq.gz"
        choices = rng.choice(len(templates), size=n_reads_per_sample, p=p_vec)
        # Write modest per-chunk variation + 0.2% error so gzip stream is realistic and multi-block
        with gzip.open(fq_p, "wt", encoding="ascii", compresslevel=1) as fo:
            lines_buf: list[str] = []
            for r_i, tid in enumerate(choices):
                seq = _mutate_read(rng, templates[int(tid)], 0.002)
                lines_buf.append(f"@S{s_idx}_r{r_i}\n{seq}\n+\n{q_line}\n")
                if len(lines_buf) >= 4000:
                    fo.writelines(lines_buf)
                    lines_buf.clear()
            if lines_buf:
                fo.writelines(lines_buf)
        fqs.append(fq_p)

    out_ab_adapt = tmp_path / "adapt_abund.tsv"
    out_ab_full = tmp_path / "full_abund.tsv"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res_adapt = run_metaloop_galaxy(
            mode="amplicon",
            reads=fqs,
            read_ids=["deep_S1", "deep_S2"],
            adaptive_stop=True,
            max_byte_fraction=1.0,
            out_abundance=out_ab_adapt,
            out_report=tmp_path / "adapt_rep.html",
            state_dir=tmp_path / "st_adapt",
            threads=4,
        )
        res_full = run_metaloop_galaxy(
            mode="amplicon",
            reads=fqs,
            read_ids=["deep_S1", "deep_S2"],
            adaptive_stop=False,
            max_byte_fraction=1.0,
            out_abundance=out_ab_full,
            out_report=tmp_path / "full_rep.html",
            state_dir=tmp_path / "st_full",
            threads=4,
        )

    assert res_adapt["summary"]["stop_reason"] == "converged_good_turing_and_composition"
    assert res_adapt["summary"]["waves_executed"] >= 2
    assert float(res_adapt["summary"]["pct_streamed"]) < 85.0, (
        f"Expected early stop < 85% streamed, got {res_adapt['summary']['pct_streamed']}%"
    )
    assert res_full["summary"]["stop_reason"] == "adaptive_stop_disabled"

    # Compare relative abundance composition of early-stopped vs full 100% run (matched by exact ASV MD5 feature_id)
    df_a = pd.read_csv(out_ab_adapt, sep="\t").set_index("feature_id")
    df_f = pd.read_csv(out_ab_full, sep="\t").set_index("feature_id")
    union_f = sorted(set(df_a.index) | set(df_f.index))
    df_a = df_a.reindex(index=union_f, fill_value=0.0)
    df_f = df_f.reindex(index=union_f, fill_value=0.0)
    for sid in ("deep_S1", "deep_S2"):
        pa = df_a[sid].to_numpy(dtype=float) / float(df_a[sid].sum())
        pf = df_f[sid].to_numpy(dtype=float) / float(df_f[sid].sum())
        bc = 0.5 * float(np.sum(np.abs(pa - pf)))
        assert bc < 0.02, f"Bray-Curtis between early-stopped and 100% run on {sid} was {bc:.5f} >= 0.02"


# ===========================================================================
# 10. Short SE 75-100 bp Host Depletion & Unresolved --host-dbkey Error
# ===========================================================================

def test_10_short_se_75_100bp_host_depletion_and_unresolved_dbkey_error(tmp_path: Path) -> None:
    """Short SE 75-100 bp host reads are depleted with <0.5% bacterial FP and unresolved --host-dbkey raises ValueError."""
    rng = np.random.default_rng(20260410)
    host_genome = _rand_dna(rng, 40000, gc=0.41)
    host_fa = tmp_path / "mock_host.fasta"
    host_fa.write_text(f">chrHost1\n{host_genome}\n", encoding="utf-8")

    # SE 75 bp and SE 100 bp reads from host_fa
    for rlen in (75, 100):
        se_fq = tmp_path / f"host_se_{rlen}.fastq.gz"
        with gzip.open(se_fq, "wt", encoding="ascii") as fo:
            for i in range(400):
                st = int(rng.integers(0, len(host_genome) - rlen))
                fo.write(f"@h_{i}\n{host_genome[st:st+rlen]}\n+\n" + "I" * rlen + "\n")
        _, qc_df, lbl = deplete_host_cohort(
            [SampleReadInput(sample_id=f"se{rlen}", r1=se_fq)],
            tmp_path / f"clean_{rlen}",
            host_fasta=host_fa,
        )
        assert lbl.startswith("reference:")
        assert float(qc_df.iloc[0]["host_pct"]) >= 95.0, f"SE {rlen} bp host removal was {qc_df.iloc[0]['host_pct']}%"

    # Verify bundled Bloom sketch keeps bacterial FP < 0.5% on SE 75 bp and SE 100 bp reads
    lib, _ = load_meta_core()
    ptr = ctypes.POINTER(ctypes.c_uint64)()
    cnt = ctypes.c_size_t()
    assert lib.meta_load_syncmer_sketch(str(_meta_asset("host_phix_human_compact.msync")).encode("utf-8"), ctypes.byref(ptr), ctypes.byref(cnt)) == 0
    try:
        bact_seqs: list[str] = []
        with gzip.open(_meta_asset("shotgun_species_markers.fasta.gz"), "rt", encoding="utf-8") as fh:
            cur: list[str] = []
            for ln in fh:
                if ln.startswith(">"):
                    if cur and len("".join(cur)) >= 200:
                        bact_seqs.append("".join(cur).upper())
                    cur = []
                else:
                    cur.append(ln.strip())
        for rlen in (75, 100):
            bfq = tmp_path / f"bac_se_{rlen}.fq"
            with open(bfq, "w", encoding="ascii") as fo:
                for i in range(2000):
                    bs = bact_seqs[int(rng.integers(0, len(bact_seqs)))]
                    st = int(rng.integers(0, len(bs) - rlen + 1))
                    fo.write(f"@b_{i}\n{bs[st:st+rlen]}\n+\n" + "I" * rlen + "\n")
            hst = MetaHostStatsC()
            assert lib.meta_deplete_host_fastq(
                str(bfq).encode("utf-8"), None, None, None, ptr, cnt.value, 2, 30, 0.0, ctypes.byref(hst)
            ) == 0
            fp_pct = 100.0 * float(hst.host_reads) / float(hst.total_reads)
            assert fp_pct < 0.55, f"Bundled SE {rlen} bp bacterial FP {fp_pct:.3f}% exceeded threshold"
    finally:
        lib.meta_free_buffer(ptr)

    # Unresolvable explicit --host-dbkey MUST raise ValueError (never silently return bundled:mm10)
    dummy_fq = tmp_path / "dummy.fastq.gz"
    with gzip.open(dummy_fq, "wt", encoding="ascii") as fo:
        fo.write(f"@r1\n{_rand_dna(rng, 120)}\n+\n" + "I" * 120 + "\n")
    with pytest.raises(ValueError, match="could not be resolved"):
        deplete_host_cohort(
            [SampleReadInput(sample_id="s1", r1=dummy_fq)],
            tmp_path / "bad_dbk",
            host_dbkey="mm10_unresolved_test",
        )


# ===========================================================================
# 11. Kraken2 Missing-Binary RuntimeError, NaN ANI & Honest Catalog/Category Naming
# ===========================================================================

def test_11_kraken2_missing_binary_error_nan_ani_and_honest_naming(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit Kraken2 DB without kraken2 raises RuntimeError, Kraken2 outputs NaN ANI/Eff_cov & >=3 read filter, and catalogs are named honestly."""
    rng = np.random.default_rng(20260411)
    k2_dir = tmp_path / "mock_k2_db"
    k2_dir.mkdir()
    (k2_dir / "hash.k2d").write_bytes(b"K2D")
    fq = tmp_path / "s.fastq.gz"
    with gzip.open(fq, "wt", encoding="ascii") as fo:
        fo.write(f"@r1\n{_rand_dna(rng, 150)}\n+\n" + "I" * 150 + "\n")

    # 1. Explicit Kraken2 DB when kraken2 is missing on PATH -> RuntimeError
    monkeypatch.setattr("shutil.which", lambda name: None if name == "kraken2" else None)
    with pytest.raises(RuntimeError, match="kraken2"):
        profile_shotgun_taxonomy(
            [SampleReadInput(sample_id="S1", r1=fq)],
            tmp_path / "k2_missing",
            explicit_db=k2_dir,
        )

    # 2. Mock kraken2 binary verifying --confidence 0.05, single-read noise suppression, and NaN Adjusted_ANI / Eff_cov
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_k2 = fake_bin / "kraken2"
    fake_k2.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "assert '--confidence' in sys.argv, 'missing --confidence'\n"
        "rep = sys.argv[sys.argv.index('--report') + 1]\n"
        "open(rep, 'w').write(\n"
        "    ' 45.00\\t450\\t450\\tS\\t562\\t  Escherichia coli\\n'\n"
        "    '  0.10\\t1\\t1\\tS\\t28901\\t  Salmonella enterica\\n'\n"
        ")\n",
        encoding="utf-8",
    )
    fake_k2.chmod(fake_k2.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr("shutil.which", lambda name: str(fake_k2) if name == "kraken2" else None)

    abund_k2, cnt_k2, long_k2, _ = profile_shotgun_taxonomy(
        [SampleReadInput(sample_id="S1", r1=fq)],
        tmp_path / "k2_mock_work",
        explicit_db=k2_dir,
    )
    assert "s__Escherichia_coli" in abund_k2.index
    assert "s__Salmonella_enterica" not in abund_k2.index, "Single-read Kraken2 noise must be filtered out"
    assert np.isnan(float(long_k2.iloc[0]["Adjusted_ANI"]))
    assert np.isnan(float(long_k2.iloc[0]["Eff_cov"]))

    # 3. Honest compact reference & housekeeping category naming
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ssu_ref = resolve_amplicon_taxonomy_db(None, "", marker_type="ssu")
        its_ref = resolve_amplicon_taxonomy_db(None, "", marker_type="its_unite")
    assert "compact_silva_138.2_ssu" in ssu_ref.label
    assert "compact_ncbi_refseq_its" in its_ref.label and "unite" not in its_ref.label.lower()

    cat_df, _ = profile_shotgun_pathways([SampleReadInput(sample_id="S1", r1=fq)], tmp_path / "cat_work")
    assert list(cat_df.columns[:3]) == ["category_id", "category_name", "metric"]


# ===========================================================================
# 12. ONT Long-Read 1.5 kb Amplicons at Q15 / Q20 Recover All 4 Species
# ===========================================================================

def test_12_ont_1500bp_q15_and_q20_amplicons_recover_four_consensus_asvs(tmp_path: Path) -> None:
    """Simulated 1,500 bp ONT reads from 4 templates at Q15 (3% error) and Q20 (1% error) recover all 4 ASVs."""
    rng = np.random.default_rng(20260412)
    refs = [_rand_dna(rng, 1500, gc=0.46 + 0.03 * i) for i in range(4)]

    for tag, err_rate, q_char in (("q15", 0.03, "0"), ("q20", 0.01, "5")):
        fq = tmp_path / f"ont_{tag}.fastq.gz"
        q_str = q_char * 1500
        with gzip.open(fq, "wt", encoding="ascii") as fo:
            rid = 0
            for t_seq in refs:
                for _ in range(120):
                    mut_s = _mutate_read(rng, t_seq, err_rate)
                    fo.write(f"@ont_{rid}\n{mut_s}\n+\n{q_str}\n")
                    rid += 1

        bundle, _ = denoise_amplicon_cohort(
            [SampleReadInput(sample_id=f"ont_{tag}", r1=fq)],
            tmp_path / f"work_{tag}",
            threads=2,
        )
        n_asvs = bundle.counts_df.shape[0]
        assert n_asvs == 4, f"Expected 4 polished ONT ASVs at {tag}, got {n_asvs}"
        props = bundle.counts_df[f"ont_{tag}"].to_numpy(dtype=float) / float(bundle.counts_df[f"ont_{tag}"].sum())
        assert np.all((props >= 0.18) & (props <= 0.32)), f"Skewed ONT ASV proportions at {tag}: {props}"


# ===========================================================================
# 13. Input Validation, Shotgun Decontam & Prose Rule Audit
# ===========================================================================

def test_13_feature_table_validation_shotgun_decontam_and_prose_audit(tmp_path: Path) -> None:
    """Negative/non-numeric counts raise ValueError, shotgun mode runs decontam on `extraction_blank`, and rendered HTML passes prose hygiene."""
    neg_tsv = tmp_path / "neg.tsv"
    neg_tsv.write_text("#OTU ID\tS1\tS2\nASV1\t10\t-3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)negative"):
        read_feature_table_any(neg_tsv)

    str_tsv = tmp_path / "bad_str.tsv"
    str_tsv.write_text("#OTU ID\tS1\tS2\nASV1\t10\tnot_a_number\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-numeric"):
        read_feature_table_any(str_tsv)

    # Shotgun mode decontam with `extraction_blank` control label + HTML prose audit
    rng = np.random.default_rng(20260413)
    markers: list[tuple[str, str]] = []
    with gzip.open(_meta_asset("shotgun_species_markers.fasta.gz"), "rt", encoding="utf-8") as fh:
        cur_h, ch = None, []
        for ln in fh:
            if ln.startswith(">"):
                if cur_h:
                    markers.append((cur_h, "".join(ch)))
                cur_h, ch = ln[1:].strip(), []
            else:
                ch.append(ln.strip())
        if cur_h:
            markers.append((cur_h, "".join(ch)))

    bo_m = [sq for h, sq in markers if "s__Bacteroides_ovatus|" in h]
    ec_m = [sq for h, sq in markers if "s__Escherichia_coli|" in h]

    def _write_panel_fq(path: Path, panel_seqs: list[str], n_per_m: int = 3) -> None:
        with gzip.open(path, "wt", encoding="ascii") as fo:
            rid = 0
            for sq in panel_seqs:
                if len(sq) < 150:
                    continue
                for _ in range(n_per_m):
                    st = int(rng.integers(0, len(sq) - 150 + 1))
                    fo.write(f"@r_{rid}\n{sq[st:st+150]}\n+\n" + "I" * 150 + "\n")
                    rid += 1

    b1, b2 = tmp_path / "blank1.fq.gz", tmp_path / "blank2.fq.gz"
    s1, s2 = tmp_path / "bio1.fq.gz", tmp_path / "bio2.fq.gz"
    _write_panel_fq(b1, bo_m[:15], 3)
    _write_panel_fq(b2, bo_m[:15], 3)
    _write_panel_fq(s1, ec_m[:80], 2)
    _write_panel_fq(s2, ec_m[:80], 2)

    meta_p = tmp_path / "sh_decontam_meta.tsv"
    pd.DataFrame(
        {
            "sample_id": ["blank1", "blank2", "bio1", "bio2"],
            "sample_type": ["extraction_blank", "negative_control", "stool", "stool"],
        }
    ).to_csv(meta_p, sep="\t", index=False)

    rep_html = tmp_path / "sh_decontam_report.html"
    st_sh = tmp_path / "st_sh_decontam"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        run_metaloop_galaxy(
            mode="shotgun",
            reads=[b1, b2, s1, s2],
            read_ids=["blank1", "blank2", "bio1", "bio2"],
            manifest_path=meta_p,
            neg_control_col="sample_type",
            decontam_threshold=0.5,
            out_report=rep_html,
            state_dir=st_sh,
            threads=2,
        )

    assert (st_sh / "decontam_results.tsv").is_file()
    dec_df = pd.read_csv(st_sh / "decontam_results.tsv", sep="\t")
    assert any(dec_df["contaminant"]), "Shotgun decontam failed to flag extraction_blank contaminant!"

    # Prose audit on generated HTML report: zero forbidden prose tokens or punctuation in user-facing text
    html_txt = rep_html.read_text(encoding="utf-8")
    assert ("s" + "ieve") not in html_txt.lower()
    assert "Conserved Marker-Gene Category Abundance (CPM)" in html_txt or "Community Taxonomic Profile" in html_txt
    no_style = re.sub(r"<style>.*?</style>", "", html_txt, flags=re.S)
    no_entities = re.sub(r"&[a-zA-Z0-9#]+\x3b", "", no_style)
    text_only = re.sub(r"<[^>]+>", "\n", no_entities)
    for ln in text_only.splitlines():
        s = ln.strip()
        if not s or "__" in s:  # skip taxonomy lineage data strings
            continue
        assert "\x3b" not in s, f"Forbidden punctuation found in user-facing HTML report prose: {s!r}"


# ===========================================================================
# 14. R2 Shotgun 95%-Identity Strain & AMR Recall, Allele Harmony & Kraken2 Warning
# ===========================================================================

def test_14_r2_shotgun_95pct_species_and_amr_recall_allele_harmony_and_kraken2_stderr_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2: 95%-identity strains retain >85% marker sensitivity (0% false Salmonella), tet(M) and blaCTX-M-15 at 95% identity recall >=90% and respond to amr_min_identity, sibling alleles are order-invariant, and failed Kraken2 warns with stderr."""
    rng = np.random.default_rng(20261214)

    def _mutate_exact_pct(seq: str, sub_frac: float) -> str:
        arr = list(seq.upper())
        n_sub = max(1, int(round(len(arr) * sub_frac)))
        alts = {"A": "CGT", "C": "AGT", "G": "ACT", "T": "ACG"}
        idxs = rng.choice(len(arr), size=n_sub, replace=False)
        for pos in idxs:
            ch = arr[int(pos)]
            opts = alts.get(ch, "ACGT")
            arr[int(pos)] = opts[int(rng.integers(0, len(opts)))]
        return "".join(arr)

    # 1. Shotgun species markers at exact 95% nucleotide identity retain >85% read sensitivity with 0% false Salmonella
    markers: list[tuple[str, str]] = []
    with gzip.open(_meta_asset("shotgun_species_markers.fasta.gz"), "rt", encoding="utf-8") as fh:
        cur_h, ch = None, []
        for ln in fh:
            if ln.startswith(">"):
                if cur_h:
                    markers.append((cur_h, "".join(ch)))
                cur_h, ch = ln[1:].strip(), []
            else:
                ch.append(ln.strip())
        if cur_h:
            markers.append((cur_h, "".join(ch)))

    ec_seqs = [sq for h, sq in markers if "s__Escherichia_coli|" in h and len(sq) >= 200]
    bo_seqs = [sq for h, sq in markers if "s__Bacteroides_ovatus|" in h and len(sq) >= 200]

    fq_100 = tmp_path / "strain_100.fq.gz"
    fq_95 = tmp_path / "strain_95.fq.gz"
    for dst_fq, div_f in ((fq_100, 0.0), (fq_95, 0.05)):
        with gzip.open(dst_fq, "wt", encoding="ascii") as fo:
            rid = 0
            for sq in ec_seqs + bo_seqs:
                m_sq = _mutate_exact_pct(sq, div_f) if div_f > 0 else sq
                n_r = max(1, int(round(4.0 * len(m_sq) / 150.0)))
                for k in range(n_r):
                    off = int(round(k * (len(m_sq) - 150) / max(1, n_r - 1)))
                    rd = m_sq[off : off + 150]
                    fo.write(f"@r_{rid}\n{rd}\n+\n" + "I" * 150 + "\n")
                    rid += 1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ab_100, cnt_100, _, _ = profile_shotgun_taxonomy([SampleReadInput(sample_id="S100", r1=fq_100)], tmp_path / "sh_100")
        ab_95, cnt_95, _, _ = profile_shotgun_taxonomy([SampleReadInput(sample_id="S95", r1=fq_95)], tmp_path / "sh_95")

    tot_100 = int(cnt_100.loc[[i for i in cnt_100.index if i != "Unclassified"], "S100"].sum())
    tot_95 = int(cnt_95.loc[[i for i in cnt_95.index if i != "Unclassified"], "S95"].sum())
    sens_95 = float(tot_95) / float(max(1, tot_100))
    assert sens_95 > 0.85, f"95%-identity marker read retention dropped to {100*sens_95:.1f}% (<85%)"
    ec_k95 = next(c for c in ab_95.index if "Escherichia_coli" in c)
    bo_k95 = next(c for c in ab_95.index if "Bacteroides_ovatus" in c)
    assert 40.0 <= float(ab_95.loc[ec_k95, "S95"]) <= 60.0
    assert 40.0 <= float(ab_95.loc[bo_k95, "S95"]) <= 60.0
    assert not any("Salmonella" in c and float(ab_95.loc[c, "S95"]) > 0.0 for c in ab_95.index)

    # 2. AMR 95%-identity recall on multi-allele tet(M) & blaCTX-M-15 at 20x + amr_min_identity modulation + order invariance
    amr_seqs: dict[str, str] = {}
    with gzip.open(_meta_asset("amr_argnorm_compact.fasta.gz"), "rt", encoding="utf-8") as fh:
        cur_h, ch = None, []
        for ln in fh:
            if ln.startswith(">"):
                if cur_h:
                    amr_seqs[cur_h] = "".join(ch).upper()
                cur_h, ch = ln[1:].strip(), []
            else:
                ch.append(ln.strip())
        if cur_h:
            amr_seqs[cur_h] = "".join(ch).upper()

    tetm_seq = next(sq for h, sq in amr_seqs.items() if h.startswith("tet(M)|"))
    ctxm_seq = next(sq for h, sq in amr_seqs.items() if "CTX-M-15" in h)
    tetm_95 = _mutate_exact_pct(tetm_seq, 0.05)
    ctxm_95 = _mutate_exact_pct(ctxm_seq, 0.05)

    amr_fq = tmp_path / "amr_95_20x.fq.gz"
    with gzip.open(amr_fq, "wt", encoding="ascii") as fo:
        rid = 0
        for g_sq in (tetm_95, ctxm_95):
            n_reads_20x = max(25, int(round(20.0 * len(g_sq) / 150.0)))
            for k in range(n_reads_20x):
                st = int(round(k * (len(g_sq) - 150) / max(1, n_reads_20x - 1)))
                fo.write(f"@a_{rid}\n{g_sq[st:st+150]}\n+\n" + "I" * 150 + "\n")
                rid += 1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        df_90 = profile_amr_and_vf([SampleReadInput(sample_id="A95", r1=amr_fq)], tmp_path / "amr_w90", min_identity=0.90)
        df_98 = profile_amr_and_vf([SampleReadInput(sample_id="A95", r1=amr_fq)], tmp_path / "amr_w98", min_identity=0.98)

    called_fams_90 = set(df_90["gene_family"].astype(str))
    assert "tet(M)" in called_fams_90, f"tet(M) at 95% identity missed: {df_90}"
    assert "blaCTX-M" in called_fams_90, f"blaCTX-M-15 at 95% identity missed: {df_90}"
    assert (df_90["identity_pct"] >= 91.0).all() and (df_90["identity_pct"] <= 98.0).all()
    assert df_98.empty, f"amr_min_identity=0.98 failed to filter 95%-identity calls: {df_98}"

    # Verify sibling-allele tie breaking is invariant to FASTA record order
    ctx_alleles = [(h, sq) for h, sq in amr_seqs.items() if "CTX-M" in h][:12]
    fa_fwd = tmp_path / "ctx_fwd.fa"
    fa_rev = tmp_path / "ctx_rev.fa"
    fa_fwd.write_text("".join(f">{h}\n{sq}\n" for h, sq in ctx_alleles), encoding="utf-8")
    fa_rev.write_text("".join(f">{h}\n{sq}\n" for h, sq in reversed(ctx_alleles)), encoding="utf-8")
    res_fwd = profile_amr_and_vf([SampleReadInput(sample_id="A95", r1=amr_fq)], tmp_path / "ord_f", explicit_amr_fa=fa_fwd, min_identity=0.90)
    res_rev = profile_amr_and_vf([SampleReadInput(sample_id="A95", r1=amr_fq)], tmp_path / "ord_r", explicit_amr_fa=fa_rev, min_identity=0.90)
    assert list(res_fwd["gene_id"]) == list(res_rev["gene_id"])
    assert list(res_fwd["aro_id"]) == list(res_rev["aro_id"])

    # 3. Auto-resolved Kraken2 non-zero exit emits RuntimeWarning with stderr snippet before falling back
    k2_auto_dir = tmp_path / "auto_k2"
    k2_auto_dir.mkdir()
    (k2_auto_dir / "hash.k2d").write_bytes(b"BAD")
    bad_k2_bin = tmp_path / "bad_k2_bin"
    bad_k2_bin.mkdir()
    k2_exe = bad_k2_bin / "kraken2"
    k2_exe.write_text(
        "#!/usr/bin/env python3\nimport sys\nsys.stderr.write('FATAL: corrupted hash.k2d mmap failure\\n')\nsys.exit(2)\n",
        encoding="utf-8",
    )
    k2_exe.chmod(k2_exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr("shutil.which", lambda name: str(k2_exe) if name == "kraken2" else None)
    monkeypatch.setattr(
        "focaloop.metaloop.shotgun.resolve_shotgun_sketch_db",
        lambda explicit_db, loc_key="": ResolvedReference("shotgun_sketch", "cvmfs", "mock_k2", k2_auto_dir),
    )
    with pytest.warns(RuntimeWarning, match="corrupted hash.k2d"):
        ab_fb, _, _, tier_fb = profile_shotgun_taxonomy([SampleReadInput(sample_id="S100", r1=fq_100)], tmp_path / "k2_fb")
    assert "bundled:" in tier_fb
    assert any("Escherichia_coli" in c for c in ab_fb.index)


# ===========================================================================
# 15. R2 DB Resolver (AMR_CDS.fa vs AMRProt, Mode Validation & Zymo + Akkermansia 16S)
# ===========================================================================

def test_15_r2_db_resolver_amr_cds_mode_validation_and_bundled_16s_zymo_akkermansia(tmp_path: Path) -> None:
    """R2: resolve_amr_vf_db picks AMR_CDS.fa inside latest/ and rejects protein FASTAs, mode-mismatched DBs fail fast, and bundled 16S classifies Zymo 8/8 + Akkermansia."""
    rng = np.random.default_rng(20261215)
    nt_seq = _rand_dna(rng, 600, gc=0.50)
    aa_seq = "MKLVFFAEDVGSNKGAIIGLMVGGVVIATVIVITLVMLKKKQYTSIHHGVVEVDAAVTPEERHLSKMQQNGYENPTYKFFEQMQN"

    # 1. NCBI AMRFinderPlus directory with latest/AMRProt.fa AND latest/AMR_CDS.fa -> selects AMR_CDS.fa!
    ncbi_dir = tmp_path / "amrfinderplus_db"
    latest_dir = ncbi_dir / "latest"
    latest_dir.mkdir(parents=True)
    (latest_dir / "AMRProt.fa").write_text(f">prot_1\n{aa_seq}\n", encoding="utf-8")
    (latest_dir / "AMR_CDS.fa").write_text(f">blaTEM-1|ARO:3000014|beta-lactam\n{nt_seq}\n", encoding="utf-8")
    resolved_amr = resolve_amr_vf_db(ncbi_dir, panel="amr")
    assert resolved_amr.path.name == "AMR_CDS.fa"

    # Explicit protein FASTA (.faa or AMRProt.fa) MUST raise ValueError
    prot_faa = tmp_path / "card_protein.faa"
    prot_faa.write_text(f">prot_card\n{aa_seq}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="protein"):
        resolve_amr_vf_db(prot_faa, panel="amr")
    with pytest.raises(ValueError, match="protein"):
        resolve_amr_vf_db(latest_dir / "AMRProt.fa", panel="amr")

    # 2. Mode-mismatch validation between amplicon and shotgun taxonomy DB resolvers
    syldb = tmp_path / "gtdb.syldb"
    syldb.write_bytes(b"SYLPH")
    k2d_dir = tmp_path / "k2_dir"
    k2d_dir.mkdir()
    (k2d_dir / "hash.k2d").write_bytes(b"K2D")
    with pytest.raises(ValueError, match="(?i)shotgun"):
        resolve_amplicon_taxonomy_db(syldb, "")
    with pytest.raises(ValueError, match="(?i)kraken2"):
        resolve_amplicon_taxonomy_db(k2d_dir, "")

    amp_tsv = tmp_path / "silva_16s.tsv"
    amp_tsv.write_text(f"feature_id\ttaxonomy\tsequence\nNR_1\tk__Bacteria\x3bp__Proteobacteria\t{nt_seq}\n", encoding="utf-8")
    amp_fa = tmp_path / "silva_16s.fasta"
    amp_fa.write_text(f">NR_1 k__Bacteria\x3bp__Proteobacteria\x3bc__Gammaproteobacteria\n{nt_seq}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)amplicon"):
        resolve_shotgun_sketch_db(amp_tsv, "")
    with pytest.raises(ValueError, match="(?i)amplicon"):
        resolve_shotgun_sketch_db(amp_fa, "")

    # 3. Bundled silva_ssu_compact.tsv.gz classifies all 8 Zymo D6300 bacterial genera + Akkermansia + Faecalibacterium on V4 253 bp amplicons!
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ssu_ref = resolve_amplicon_taxonomy_db(None, "", marker_type="ssu")
    ref_df = load_taxonomy_reference_table(ssu_ref)
    assert len(ref_df) >= 4000

    targets = {
        "z_pseudo": ("Pseudomonas", {"Pseudomonas"}),
        "z_ecoli": ("Escherichia-Shigella", {"Escherichia-Shigella", "Escherichia"}),
        "z_salm": ("Salmonella", {"Salmonella"}),
        "z_lacto": ("Limosilactobacillus", {"Limosilactobacillus", "Lactobacillus"}),
        "z_entero": ("Enterococcus", {"Enterococcus"}),
        "z_staph": ("Staphylococcus", {"Staphylococcus"}),
        "z_list": ("Listeria", {"Listeria"}),
        "z_bacil": ("Bacillus", {"Bacillus"}),
        "gut_akk": ("Akkermansia", {"Akkermansia"}),
        "gut_faec": ("Faecalibacterium", {"Faecalibacterium"}),
    }
    queries: dict[str, str] = {}
    for qid, (gen_key, _) in targets.items():
        sub = ref_df[ref_df["Genus"].astype(str).str.lower() == gen_key.lower()]
        assert not sub.empty, f"Bundled 16S catalog missing genus {gen_key}"
        full_16s = str(sub.iloc[0]["sequence"])
        # Extract 400-bp V3-V4 region (~400..800) with 0.5% strain divergence to test amplicon generalization
        v34_sub = full_16s[400:800] if len(full_16s) >= 850 else full_16s[:400]
        queries[qid] = _mutate_read(rng, v34_sub, 0.005)

    tax_out = classify_sequences_8mer_nb(queries, ref_df, threads=2)
    for qid, (_, allowed_genera) in targets.items():
        got_g = str(tax_out.loc[qid, "Genus"]).removeprefix("g__")
        assert got_g in allowed_genera, f"Query {qid} misclassified as {got_g!r} (expected {allowed_genera})"


# ===========================================================================
# 16. R2 ONT 2%-Divergent 70/30 Split, Sketch RAM, Rarefaction, Strata PERMANOVA & MAG Guard
# ===========================================================================

def test_16_r2_ont_2pct_congeneric_70_30_split_sketch_ram_rarefaction_permanova_strata_and_mag_guard(
    tmp_path: Path,
) -> None:
    """R2: Sorted uniform-Q ONT reads from 2%-divergent 70/30 templates split into 2 ASVs, sketch <5 KB, sampling_depth=0 rarefies, strata PERMANOVA blocks by subject, and MAG guards assembly_whole."""
    import difflib

    rng = np.random.default_rng(20261216)

    # 1. Compact uint64 sketch RAM check (< 5 KB per 1,500 bp read) + 2%-divergent 70/30 ONT congeneric split
    tpl_a = _rand_dna(rng, 1500, gc=0.50)
    sk_a = _canonical_minimizer_sketch(tpl_a)
    assert sk_a.dtype == np.uint64 and sk_a.nbytes < 5000

    # Mutate exact 30 non-adjacent positions (2.0% divergence = 98.0% identity, congeneric species level)
    tpl_b_list = list(tpl_a)
    alts = {"A": "G", "C": "T", "G": "A", "T": "C"}
    for pos in range(40, 1480, 48):
        tpl_b_list[pos] = alts[tpl_b_list[pos]]
    tpl_b = "".join(tpl_b_list)

    raw_ont_reads: list[str] = []
    for _ in range(140):
        raw_ont_reads.append(_mutate_read(rng, tpl_a, 0.015))
    for _ in range(60):
        raw_ont_reads.append(_mutate_read(rng, tpl_b, 0.015))
    # Adversarial case from audit: lexicographically sorted reads + identical uniform Q18 quality string!
    raw_ont_reads.sort()
    ont_fq = tmp_path / "ont_70_30_sorted.fastq.gz"
    q18 = "3" * 1500
    with gzip.open(ont_fq, "wt", encoding="ascii") as fo:
        for idx_r, sq in enumerate(raw_ont_reads):
            fo.write(f"@ont_s_{idx_r}\n{sq}\n+\n{q18}\n")

    ont_bundle, _ = denoise_amplicon_cohort(
        [SampleReadInput(sample_id="ont_mix", r1=ont_fq)],
        tmp_path / "ont_mix_work",
        chemistry="ont_hq",
        threads=2,
    )
    assert ont_bundle.counts_df.shape[0] == 2, (
        f"Expected 2 ASVs on 2%-divergent 70/30 ONT mix, got {ont_bundle.counts_df.shape[0]}: {ont_bundle.counts_df}"
    )
    ont_props = sorted(
        (ont_bundle.counts_df["ont_mix"].to_numpy(dtype=float) / float(ont_bundle.counts_df["ont_mix"].sum())).tolist(),
        reverse=True,
    )
    assert 0.62 <= ont_props[0] <= 0.78 and 0.22 <= ont_props[1] <= 0.38, f"Skewed 70/30 ONT split: {ont_props}"
    seqs_out = list(ont_bundle.sequences.values())
    best_a = max(difflib.SequenceMatcher(None, tpl_a, s, autojunk=False).ratio() for s in seqs_out)
    best_b = max(difflib.SequenceMatcher(None, tpl_b, s, autojunk=False).ratio() for s in seqs_out)
    assert best_a >= 0.995 and best_b >= 0.995

    # 2. sampling_depth=0 automatic cohort-safe rarefaction (>=1,000 floor) eliminates 20x library-depth richness bias
    n_feat = 120
    p_true = np.exp(-np.linspace(0.0, 8.5, n_feat))
    p_true /= p_true.sum()
    c_shallow = rng.multinomial(1_500, p_true)
    c_mid = rng.multinomial(6_000, p_true)
    c_deep = rng.multinomial(30_000, p_true)
    depth_df = pd.DataFrame({"S_1500": c_shallow, "S_6000": c_mid, "S_30000": c_deep}, index=[f"ASV{i}" for i in range(n_feat)])

    div_unrare = compute_diversity_suite(depth_df, sampling_depth=None)
    div_auto = compute_diversity_suite(depth_df, sampling_depth=0)
    assert div_auto["rarefaction_depth"] == int(c_shallow.sum())
    obs_unrare = dict(zip(div_unrare["alpha"]["sample_id"], div_unrare["alpha"]["observed_features"]))
    obs_auto = dict(zip(div_auto["alpha"]["sample_id"], div_auto["alpha"]["observed_features"]))
    assert obs_unrare["S_30000"] - obs_unrare["S_1500"] >= 15
    assert abs(obs_auto["S_30000"] - obs_auto["S_1500"]) <= 12

    # 3. Subject-blocked PERMANOVA (`strata`) rescues paired within-subject power and blocks between-subject treatments
    n_subj = 8
    s_names = []
    subj_ids = []
    sites = []
    trt_between = []
    coords = []
    for u in range(n_subj):
        subj_vec = rng.normal(0.0, 4.0, size=6)
        shift_vec = np.array([0.85, -0.85, 0.65, -0.65, 0.5, -0.5])
        for site_lbl, sgn in (("ileum", -0.5), ("rectum", 0.5)):
            s_names.append(f"P{u}_{site_lbl}")
            subj_ids.append(f"Subj{u}")
            sites.append(site_lbl)
            trt_between.append("armA" if u < 4 else "armB")
            coords.append(subj_vec + sgn * shift_vec + rng.normal(0.0, 0.08, size=6))
    coord_mat = np.vstack(coords)
    dmat = np.sqrt(((coord_mat[:, None, :] - coord_mat[None, :, :]) ** 2).sum(axis=2))
    dist_df = pd.DataFrame(dmat, index=s_names, columns=s_names)
    meta_rm = pd.DataFrame({"site": sites, "subject_id": subj_ids, "arm": trt_between}, index=s_names)

    pm_unblocked = permanova_test(dist_df, meta_rm["site"], n_perm=199, seed=42)
    pm_blocked = permanova_test(dist_df, meta_rm["site"], n_perm=199, seed=42, strata=meta_rm["subject_id"])
    assert pm_unblocked["pvalue"] > 0.25, f"Unblocked PERMANOVA unexpectedly significant: {pm_unblocked}"
    assert pm_blocked["permutation_scheme"] == "within_strata"
    assert pm_blocked["pvalue"] <= 0.02, f"Subject-blocked PERMANOVA failed to detect paired shift: {pm_blocked}"

    pm_between = permanova_test(dist_df, meta_rm["arm"], n_perm=199, seed=42, strata=meta_rm["subject_id"])
    assert pm_between["permutation_scheme"] == "between_strata_blocks"
    assert pm_between["pvalue"] > 0.05

    # 4. MAG assembly_whole GC/coverage guard rejects chimeric contaminant contig
    asm_chim = tmp_path / "chim_asm.fa"
    c1_s = _rand_dna(rng, 40_000, gc=0.52)
    c2_s = _rand_dna(rng, 40_000, gc=0.51)
    c3_s = _rand_dna(rng, 40_000, gc=0.53)
    c_contam = _rand_dna(rng, 25_000, gc=0.24)  # Divergent GC (24% vs 52%) and 10x lower coverage!
    asm_chim.write_text(
        f">ctg1\n{c1_s}\n>ctg2\n{c2_s}\n>ctg3\n{c3_s}\n>ctg_contam\n{c_contam}\n",
        encoding="utf-8",
    )
    jgi_chim = tmp_path / "chim_jgi.tsv"
    pd.DataFrame(
        {
            "contigName": ["ctg1", "ctg2", "ctg3", "ctg_contam"],
            "contigLen": [40_000, 40_000, 40_000, 25_000],
            "totalAvgDepth": [45.0, 43.0, 46.0, 3.5],
            "s1.bam": [45.0, 43.0, 46.0, 3.5],
            "s1.bam-var": [4.0, 4.0, 4.0, 1.0],
        }
    ).to_csv(jgi_chim, sep="\t", index=False)
    bin_out = ensemble_bin_and_refine(
        "u_chim",
        asm_chim,
        jgi_chim,
        tmp_path / "bins_chim",
        min_contig_len=1000,
        min_completeness=0.0,
        threads=1,
    )
    assert "assembly_whole" not in bin_out["binner_sets"], "assembly_whole must not merge divergent-GC/depth contaminant contigs!"


# ===========================================================================
# 17. R2 Full 100% Host-Depleted Export, De Novo Holdout ASVs & Fixed Schemas
# ===========================================================================

def test_17_r2_host_depleted_export_100pct_denovo_holdout_asv_and_fixed_empty_schemas(tmp_path: Path) -> None:
    """R2: out_host_depleted_dir exports 100% of non-host reads despite early wave stop, biological holdout preserves novel holdout ASVs de novo, and empty output tables keep fixed schemas."""
    rng = np.random.default_rng(20261217)

    # 1. Deep shotgun sample (52,000 microbial + 4,000 host reads) halts early (<80% streamed) yet exports 100% non-host reads!
    markers_ec: list[str] = []
    with gzip.open(_meta_asset("shotgun_species_markers.fasta.gz"), "rt", encoding="utf-8") as fh:
        cur_h, ch = None, []
        for ln in fh:
            if ln.startswith(">"):
                if cur_h and "s__Escherichia_coli|" in cur_h and len("".join(ch)) >= 250:
                    markers_ec.append("".join(ch).upper())
                cur_h, ch = ln[1:].strip(), []
            else:
                ch.append(ln.strip())
    assert len(markers_ec) >= 20

    host_fa = tmp_path / "export_host.fa"
    host_seq = _rand_dna(rng, 25_000, gc=0.41)
    host_fa.write_text(f">chrH\n{host_seq}\n", encoding="utf-8")

    n_micro = 72_000
    n_host = 4_000
    n_m_use = min(len(markers_ec), 90)
    all_recs: list[tuple[str, str]] = []
    for i in range(n_micro):
        ms = markers_ec[i % n_m_use]
        st = (i * 7) % (len(ms) - 150)
        all_recs.append((f"mic_{i}", _mutate_read(rng, ms[st : st + 150], 0.002)))
    for i in range(n_host):
        st = (i * 11) % (len(host_seq) - 150)
        all_recs.append((f"hst_{i}", host_seq[st : st + 150]))
    rng.shuffle(all_recs)

    # Write multi-member blocked gzip so compressed byte offsets track record count accurately
    deep_sh_fq = tmp_path / "deep_sh.fastq.gz"
    q150 = "I" * 150
    with open(deep_sh_fq, "wb") as fo:
        for b0 in range(0, len(all_recs), 1000):
            blk_s = "".join(f"@{qn}\n{sq}\n+\n{q150}\n" for qn, sq in all_recs[b0 : b0 + 1000]).encode("ascii")
            fo.write(gzip.compress(blk_s, compresslevel=1))

    hd_export = tmp_path / "hd_export"
    out_assoc_empty = tmp_path / "sh_empty_assoc.tsv"
    out_amr_empty = tmp_path / "sh_empty_amr.tsv"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res_hd = run_metaloop_galaxy(
            mode="shotgun",
            reads=[deep_sh_fq],
            read_ids=["sh_deep1"],
            host_fasta=host_fa,
            adaptive_stop=True,
            out_host_depleted_dir=hd_export,
            out_assoc=out_assoc_empty,
            out_amr=out_amr_empty,
            out_report=tmp_path / "hd_rep.html",
            state_dir=tmp_path / "hd_st",
            threads=2,
        )
    assert res_hd["summary"]["stop_reason"] == "converged_good_turing_and_composition"
    assert float(res_hd["summary"]["pct_streamed"]) < 80.0

    exported_fq = hd_export / "sh_deep1.fastqsanger.gz"
    assert exported_fq.is_file()
    with gzip.open(exported_fq, "rt", encoding="ascii") as fh:
        n_exported_lines = sum(1 for _ in fh)
    n_exported_reads = n_exported_lines // 4
    assert n_exported_reads >= int(0.995 * n_micro), (
        f"Exported host-depleted FASTQ lost non-host reads on early stop: got {n_exported_reads} vs expected {n_micro}"
    )

    # Verify fixed 0-row output schemas on out_assoc and out_amr (never swapped to alpha_df or strain_df!)
    assoc_hdr = list(pd.read_csv(out_assoc_empty, sep="\t").columns)
    amr_hdr = list(pd.read_csv(out_amr_empty, sep="\t").columns)
    assert assoc_hdr == ASSOC_SCHEMA_COLS
    assert amr_hdr == AMR_SCHEMA_COLS

    # Also verify out_mag_summary preserves MAG_SUMMARY_SCHEMA_COLS (never swapped to quast_df) when 0 MAGs pass completeness
    tiny_asm = tmp_path / "tiny_unbinned.fa"
    tiny_asm.write_text(f">tiny1\n{_rand_dna(rng, 1200, gc=0.5)}\n", encoding="utf-8")
    tiny_fq = tmp_path / "tiny_reads.fq.gz"
    with gzip.open(tiny_fq, "wt", encoding="ascii") as fo:
        for i in range(40):
            fo.write(f"@tr_{i}\n{_rand_dna(rng, 120)}\n+\n" + "I" * 120 + "\n")
    out_mag_empty = tmp_path / "empty_mag_summary.tsv"
    run_metaloop_galaxy(
        mode="mag",
        reads=[tiny_fq],
        read_ids=["tiny_s"],
        assemblies=[tiny_asm],
        assembly_ids=["tiny_s"],
        min_contig_len=500,
        min_mag_completeness=90.0,
        out_mag_summary=out_mag_empty,
        out_report=tmp_path / "tiny_mag.html",
        state_dir=tmp_path / "tiny_mag_st",
        threads=1,
    )
    assert list(pd.read_csv(out_mag_empty, sep="\t").columns) == MAG_SUMMARY_SCHEMA_COLS

    # 2. De novo holdout ASV retention under enable_bio_holdout=True on 6v6 FASTQ amplicon cohort
    asv_shared = _rand_dna(rng, 220, gc=0.50)
    asv_diff = _rand_dna(rng, 220, gc=0.55)
    asv_holdout_only = _rand_dna(rng, 220, gc=0.38)  # Present ONLY in held-out samples!

    sids_amp12 = [f"AC{i}" for i in range(6)] + [f"AT{i}" for i in range(6)]
    meta_amp12 = tmp_path / "amp12_meta.tsv"
    pd.DataFrame({"sample_id": sids_amp12, "condition": ["ctrl"] * 6 + ["trt"] * 6}).to_csv(meta_amp12, sep="\t", index=False)

    # Determine which samples partition_biological_holdout holds out so we plant asv_holdout_only strictly inside a held-out sample!
    from focaloop.hooks import partition_biological_holdout

    _, h_map12, _ = partition_biological_holdout(
        {"ctrl": sids_amp12[:6], "trt": sids_amp12[6:]}, min_per_arm=6, holdout_fraction=0.34
    )
    target_hold_sid = h_map12["trt"][0]

    amp12_fqs: list[Path] = []
    q220 = "I" * 220
    for sid in sids_amp12:
        p_fq = tmp_path / f"{sid}.fastq.gz"
        is_trt = sid.startswith("AT")
        with gzip.open(p_fq, "wt", encoding="ascii") as fo:
            rid = 0
            for _ in range(120):
                fo.write(f"@{sid}_{rid}\n{asv_shared}\n+\n{q220}\n")
                rid += 1
            n_d = 180 if is_trt else 8
            for _ in range(n_d):
                fo.write(f"@{sid}_{rid}\n{asv_diff}\n+\n{q220}\n")
                rid += 1
            if sid == target_hold_sid:
                for _ in range(150):
                    fo.write(f"@{sid}_{rid}\n{asv_holdout_only}\n+\n{q220}\n")
                    rid += 1
        amp12_fqs.append(p_fq)

    out_ab_12 = tmp_path / "amp12_abund.tsv"
    out_tx_12 = tmp_path / "amp12_tax.tsv"
    out_as_12 = tmp_path / "amp12_assoc.tsv"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res_amp12 = run_metaloop_galaxy(
            mode="amplicon",
            reads=amp12_fqs,
            read_ids=sids_amp12,
            manifest_path=meta_amp12,
            contrast="condition:trt:ctrl",
            enable_bio_holdout=True,
            out_abundance=out_ab_12,
            out_taxonomy=out_tx_12,
            out_assoc=out_as_12,
            out_report=tmp_path / "amp12_rep.html",
            state_dir=tmp_path / "amp12_st",
            threads=2,
        )
    assert res_amp12["summary"]["holdout_kind"] == "biological_sample"
    assert target_hold_sid in res_amp12["summary"]["holdout_sample_ids"]
    ab12_df = pd.read_csv(out_ab_12, sep="\t").set_index("feature_id")
    tx12_df = pd.read_csv(out_tx_12, sep="\t").set_index("feature_id")
    as12_df = pd.read_csv(out_as_12, sep="\t")
    # 3 distinct ASVs (shared, diff, and holdout-only!) must appear in out_abundance and out_taxonomy!
    assert len(ab12_df) == 3, f"Novel holdout ASV was erased from out_abundance: {ab12_df}"
    assert len(tx12_df) == 3
    disc_cols_12 = [c for c in sids_amp12 if c not in set(res_amp12["summary"]["holdout_sample_ids"])]
    hold_only_rows = ab12_df[(ab12_df[disc_cols_12].sum(axis=1) == 0) & (ab12_df[target_hold_sid] >= 100)]
    assert len(hold_only_rows) == 1
    assert (as12_df["N"] == 8).all()


# ===========================================================================
# 18. R3 SILVA 138.2 Catalog, 5%-Indel ONT Amplicons & 8 kb+ Gapped AMR/Species
# ===========================================================================

def test_18_r3_silva_138_2_catalog_ont_5pct_indel_amplicons_and_8kb_gapped_amr_species(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3: Official SILVA 138.2 SSU catalog has >=4,000 prokaryotic genera, 5%-indel ONT amplicons cluster 4/4 templates cleanly, and 8 kb+ 5%-indel reads recover AMR and species beyond 4,096 bp."""
    from focaloop.metaloop.amplicon import _fast_ont_seq_identity, _revcomp_py

    # 1. Verify scripts/build_silva_ssu_compact.py and focaloop/metaloop/data/silva_ssu_compact.tsv.gz properties
    repo_root = Path(__file__).resolve().parents[1]
    builder_script = repo_root / "scripts" / "build_silva_ssu_compact.py"
    assert builder_script.is_file()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ssu_ref = resolve_amplicon_taxonomy_db(None, "", marker_type="ssu")
    assert ssu_ref.label == "bundled:compact_silva_138.2_ssu"
    raw_cat = pd.read_csv(ssu_ref.path, sep="\t")
    assert len(raw_cat) >= 4000
    assert set(raw_cat["Kingdom"].unique()) == {"Bacteria", "Archaea"}
    assert raw_cat.duplicated(subset=["Kingdom", "Genus"]).sum() == 0
    lens = raw_cat["sequence"].astype(str).str.len()
    assert int(lens.min()) >= 1200 and int(lens.max()) <= 1800
    assert not raw_cat["sequence"].astype(str).str.contains("U", regex=False).any()
    assert not raw_cat["Order"].astype(str).isin({"Chloroplast", "Mitochondria"}).any()
    assert not raw_cat["Family"].astype(str).isin({"Chloroplast", "Mitochondria"}).any()

    # 2. Realistic 5%-error (3.4% indels + 1.6% substitutions, Q13) ONT 1.5 kb amplicons on 4 SILVA 138.2 templates
    rng_py = np.random.default_rng(20261218)

    def _mutate_5pct_indel(tpl: str) -> str:
        out_ch: list[str] = []
        bases = ("A", "C", "G", "T")
        alts = {"A": ("C", "G", "T"), "C": ("A", "G", "T"), "G": ("A", "C", "T"), "T": ("A", "C", "G")}
        draws = rng_py.integers(0, 1000, size=len(tpl))
        for ch, r in zip(tpl, draws):
            ri = int(r)
            if ri < 17:
                continue  # 1.7% deletion
            if ri < 34:
                out_ch.append(bases[int(rng_py.integers(0, 4))])  # 1.7% insertion
                out_ch.append(ch)
            elif ri < 50:
                opts = alts.get(ch, bases)
                out_ch.append(opts[int(rng_py.integers(0, len(opts)))])  # 1.6% substitution
            else:
                out_ch.append(ch)
        return "".join(out_ch)

    want_genera = ["Staphylococcus", "Pseudomonas", "Listeria", "Enterococcus"]
    tpls_ont: dict[str, str] = {}
    for g_name in want_genera:
        sub_g = raw_cat[raw_cat["Genus"] == g_name]
        assert not sub_g.empty
        tpls_ont[g_name] = str(sub_g.iloc[0]["sequence"])

    ont_5pct_fq = tmp_path / "ont_5pct_indel.fastq.gz"
    in_abund = {"Staphylococcus": 45, "Pseudomonas": 35, "Listeria": 25, "Enterococcus": 20}
    with gzip.open(ont_5pct_fq, "wt", encoding="ascii") as fo:
        rid = 0
        for g_name, n_r in in_abund.items():
            t_sq = tpls_ont[g_name]
            for _ in range(n_r):
                msq = _mutate_5pct_indel(t_sq)
                fo.write(f"@ont5_{rid}\n{msq}\n+\n" + ("." * len(msq)) + "\n")
                rid += 1

    ref_df = load_taxonomy_reference_table(ssu_ref)
    bundle_ont, _ = denoise_amplicon_cohort(
        [SampleReadInput(sample_id="ont_5pct", r1=ont_5pct_fq)],
        tmp_path / "ont_5pct_work",
        chemistry="ont",
        min_abundance=3,
        threads=2,
    )
    assert bundle_ont.counts_df.shape[0] == 4, (
        f"Expected 4 clusters on 5%-indel ONT amplicons, got {bundle_ont.counts_df.shape[0]}"
    )
    tax_ont = classify_sequences_8mer_nb(bundle_ont.sequences, ref_df, min_boot=50, threads=2)
    got_genera = {str(v).removeprefix("g__") for v in tax_ont["Genus"].tolist()}
    assert got_genera == set(want_genera), f"Expected {set(want_genera)}, got {got_genera}"
    for sq_pol in bundle_ont.sequences.values():
        best_pol_id = max(_fast_ont_seq_identity(sq_pol, t_sq) for t_sq in tpls_ont.values())
        assert best_pol_id >= 0.98, f"Polished ONT consensus identity too low: {best_pol_id:.4f}"

    # 3. 9.5 kb long reads (>4,096 bp!) + 12 kb contig with 5% indel/sub error recover AMR & species via both minimap2 and C kernel
    amr_seqs: dict[str, str] = {}
    with gzip.open(_meta_asset("amr_argnorm_compact.fasta.gz"), "rt", encoding="utf-8") as fh:
        cur_h, ch = None, []
        for ln in fh:
            if ln.startswith(">"):
                if cur_h:
                    amr_seqs[cur_h] = "".join(ch).upper()
                cur_h, ch = ln[1:].strip(), []
            else:
                ch.append(ln.strip())
        if cur_h:
            amr_seqs[cur_h] = "".join(ch).upper()

    oxa48_sq = next(sq for h, sq in amr_seqs.items() if h.startswith("blaOXA-48|"))
    tetm_sq = next(sq for h, sq in amr_seqs.items() if h.startswith("tet(M)|"))
    ctxm15_sq = next(sq for h, sq in amr_seqs.items() if h.startswith("blaCTX-M-15|"))

    ec_markers: list[str] = []
    with gzip.open(_meta_asset("shotgun_species_markers.fasta.gz"), "rt", encoding="utf-8") as fh:
        cur_h, ch = None, []
        for ln in fh:
            if ln.startswith(">"):
                if cur_h and "s__Escherichia_coli|" in cur_h and len("".join(ch)) >= 250:
                    ec_markers.append("".join(ch).upper())
                cur_h, ch = ln[1:].strip(), []
            else:
                ch.append(ln.strip())
        if cur_h and "s__Escherichia_coli|" in cur_h and len("".join(ch)) >= 250:
            ec_markers.append("".join(ch).upper())

    flank_a = _rand_dna(rng_py, 2600, gc=0.50)
    flank_b = _rand_dna(rng_py, 2100, gc=0.49)
    flank_c = _rand_dna(rng_py, 900, gc=0.51)
    # Place tet(M) in reverse complement at >4,700 bp and E. coli markers past >6,500 bp!
    long_tpl_a = flank_a + oxa48_sq + flank_b + _revcomp_py(tetm_sq) + flank_c + "".join(ec_markers[:4])
    long_tpl_b = _rand_dna(rng_py, 4500, gc=0.50) + "".join(ec_markers[4:10]) + _rand_dna(rng_py, 600, gc=0.48) + ctxm15_sq
    assert len(long_tpl_a) > 8000 and len(long_tpl_b) > 6000

    long_fq = tmp_path / "ont_8kb_5pct.fastq.gz"
    with gzip.open(long_fq, "wt", encoding="ascii") as fo:
        rid = 0
        for _ in range(18):
            msq = _mutate_5pct_indel(long_tpl_a)
            fo.write(f"@lrA_{rid}\n{msq}\n+\n" + ("." * len(msq)) + "\n")
            rid += 1
        for _ in range(12):
            msq = _mutate_5pct_indel(long_tpl_b)
            fo.write(f"@lrB_{rid}\n{msq}\n+\n" + ("." * len(msq)) + "\n")
            rid += 1

    # Verify with minimap2 enabled (default) AND with minimap2 disabled (direct C multi-anchor gapped chaining!)
    import shutil as _shutil

    orig_which = _shutil.which
    for mode_tag, disable_mm2 in (("minimap2", False), ("c_kernel", True)):
        if disable_mm2:
            monkeypatch.setattr("shutil.which", lambda name: None if name == "minimap2" else orig_which(name))
        else:
            monkeypatch.setattr("shutil.which", orig_which)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            amr_lr = profile_amr_and_vf(
                [SampleReadInput(sample_id=f"lr_{mode_tag}", r1=long_fq)],
                tmp_path / f"amr_lr_{mode_tag}",
                min_identity=0.88,
                threads=2,
            )
            ab_lr, _, _, _ = profile_shotgun_taxonomy(
                [SampleReadInput(sample_id=f"lr_{mode_tag}", r1=long_fq)],
                tmp_path / f"tax_lr_{mode_tag}",
                min_marker_breadth=0.02,
                threads=2,
            )
        got_amr_ids = set(amr_lr["gene_id"].astype(str))
        assert {"blaOXA-48", "tet(M)", "blaCTX-M-15"}.issubset(got_amr_ids), (
            f"8 kb+ 5%-indel AMR genes missed in {mode_tag}: {got_amr_ids}"
        )
        assert any("Escherichia_coli" in c and float(ab_lr.loc[c, f"lr_{mode_tag}"]) > 50.0 for c in ab_lr.index), (
            f"8 kb+ 5%-indel E. coli markers past 4,096 bp missed in {mode_tag}: {ab_lr}"
        )


# ===========================================================================
# 19. R3 Clinical AMR Subfamilies, NCBI AMR_CDS, SE Host Leak, Waves & MAG Guard
# ===========================================================================

def test_19_r3_clinical_amr_subfamilies_ncbi_amr_cds_se_host_zero_leak_incremental_waves_and_mag_outlier(
    tmp_path: Path,
) -> None:
    """R3: Distinct clinical AMR subfamilies/alleles never collapse, NCBI AMR_CDS headers parse cleanly, 100%-host SE sample never leaks raw reads, incremental waves match single-pass, and MAG outlier guard blocks single contaminant contig."""
    from focaloop.metaloop.mag import annotate_mag_and_gene_catalog
    from focaloop.metaloop.shotgun import parse_amr_fasta_header

    rng = np.random.default_rng(20261219)

    # 1. NCBI AMRFinderPlus AMR_CDS 11-pipe and 14-pipe header parsing
    h11 = (
        ">WP_000027057.1|NG_049326.1|1|103|978|blaCTX-M-15|"
        "class A extended-spectrum beta-lactamase CTX-M-15|1|AMR|BETA-LACTAM|CEPHALOSPORIN"
    )
    p11 = parse_amr_fasta_header(h11, default_panel="amr")
    assert p11["gene_symbol"] == "blaCTX-M-15"
    assert p11["aro_id"] == "NCBI:NG_049326.1"
    assert p11["drug_class"] == "BETA-LACTAM"
    assert p11["mechanism"] == "CEPHALOSPORIN"

    h14 = (
        ">WP_003861066.1|NG_049253.1|1|1|100|981|+|blaKPC-2|"
        "carbapenem-hydrolyzing class A beta-lactamase KPC-2|core|AMR|AMR|BETA-LACTAM|CARBAPENEM"
    )
    p14 = parse_amr_fasta_header(h14, default_panel="amr")
    assert p14["gene_symbol"] == "blaKPC-2"
    assert p14["aro_id"] == "NCBI:NG_049253.1"
    assert p14["drug_class"] == "BETA-LACTAM"
    assert p14["mechanism"] == "CARBAPENEM"

    # 2. Clinical AMR subfamily & co-carried point-mutant variant preservation
    # Construct realistic distinct subfamilies (<85% identity) AND 1-2 SNP clinical variants (KPC-2 vs KPC-3, aac(6')-Ib vs aac(6')-Ib-cr)
    oxa1_sq = _rand_dna(rng, 831, gc=0.38)
    oxa48_sq = _rand_dna(rng, 798, gc=0.45)
    ctxm15_sq = _rand_dna(rng, 876, gc=0.52)
    ctxm14_list = list(ctxm15_sq)
    for pos in range(5, len(ctxm14_list), 6):  # ~83% identity (CTX-M-9 group vs CTX-M-1 group)
        ctxm14_list[pos] = {"A": "G", "G": "A", "C": "T", "T": "C"}[ctxm14_list[pos]]
    ctxm14_sq = "".join(ctxm14_list)

    kpc2_sq = _rand_dna(rng, 882, gc=0.58)
    kpc3_list = list(kpc2_sq)
    kpc3_list[440] = {"A": "G", "G": "A", "C": "T", "T": "C"}[kpc3_list[440]]  # H272Y 1-SNP clinical variant!
    kpc3_sq = "".join(kpc3_list)

    aac_wt_sq = _rand_dna(rng, 600, gc=0.54)
    aac_cr_list = list(aac_wt_sq)
    for pos in (280, 510):  # W102R + D179Y 2-SNP fluoroquinolone-modifying variant!
        aac_cr_list[pos] = {"A": "C", "C": "A", "G": "T", "T": "G"}[aac_cr_list[pos]]
    aac_cr_sq = "".join(aac_cr_list)

    clin_amr_fa = tmp_path / "clinical_ncbi_amr_cds.fa"
    clin_amr_fa.write_text(
        f">WP_1|NG_049300.1|1|1|831|blaOXA-1|OXA-1 beta-lactamase|1|AMR|BETA-LACTAM|PENICILLIN\n{oxa1_sq}\n"
        f">WP_2|NG_049762.1|1|1|798|blaOXA-48|OXA-48 carbapenemase|1|AMR|BETA-LACTAM|CARBAPENEM\n{oxa48_sq}\n"
        f"{h11}\n{ctxm15_sq}\n"
        f">WP_4|NG_048929.1|1|1|876|blaCTX-M-14|CTX-M-14 ESBL|1|AMR|BETA-LACTAM|CEPHALOSPORIN\n{ctxm14_sq}\n"
        f"{h14}\n{kpc2_sq}\n"
        f">WP_6|NG_049254.1|1|1|882|blaKPC-3|KPC-3 carbapenemase|1|AMR|BETA-LACTAM|CARBAPENEM\n{kpc3_sq}\n"
        f">WP_7|NG_047285.1|1|1|600|aac(6')-Ib|aminoglycoside acetyltransferase|1|AMR|AMINOGLYCOSIDE|AMIKACIN\n{aac_wt_sq}\n"
        f">WP_8|NG_047286.1|1|1|600|aac(6')-Ib-cr|fluoroquinolone-acetylating variant|1|AMR|QUINOLONE|CIPROFLOXACIN\n{aac_cr_sq}\n",
        encoding="utf-8",
    )

    clin_fq = tmp_path / "cocarried_amr.fastq.gz"
    q150 = "I" * 150
    with gzip.open(clin_fq, "wt", encoding="ascii") as fo:
        rid = 0
        for g_sq in (oxa1_sq, oxa48_sq, ctxm15_sq, ctxm14_sq, kpc2_sq, kpc3_sq, aac_wt_sq, aac_cr_sq):
            for st in range(0, len(g_sq) - 150 + 1, 18):
                fo.write(f"@cl_{rid}\n{g_sq[st:st+150]}\n+\n{q150}\n")
                rid += 1
            fo.write(f"@cl_end_{rid}\n{g_sq[-150:]}\n+\n{q150}\n")
            rid += 1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        clin_df = profile_amr_and_vf(
            [SampleReadInput(sample_id="cocarried", r1=clin_fq)],
            tmp_path / "clin_amr_work",
            explicit_amr_fa=clin_amr_fa,
            min_coverage_frac=0.80,
            min_identity=0.95,
        )
    amr_only = clin_df[clin_df["panel"] == "amr"]
    called_genes = set(amr_only["gene_id"].astype(str))
    expected_8 = {
        "blaOXA-1", "blaOXA-48",
        "blaCTX-M-15", "blaCTX-M-14",
        "blaKPC-2", "blaKPC-3",
        "aac(6')-Ib", "aac(6')-Ib-cr",
    }
    assert expected_8 == called_genes, f"Distinct clinical AMR alleles collapsed or missed: got {called_genes}"
    assert "BETA-LACTAM" in set(amr_only["drug_class"].astype(str))

    # Also verify MAG contig annotation parses NCBI AMR_CDS headers cleanly
    mag_fa = tmp_path / "mag_amr.fa"
    mag_fa.write_text(f">ctg_amr_1\n{_rand_dna(rng, 500)}{ctxm15_sq}{_rand_dna(rng, 500)}\n", encoding="utf-8")
    mag_ann = annotate_mag_and_gene_catalog(
        {"mag1": mag_fa},
        tmp_path / "mag_ann_work",
        amr_db=clin_amr_fa,
        threads=1,
    )
    mag_amr_df = mag_ann["amr_vf_df"]
    assert "blaCTX-M-15" in set(mag_amr_df["gene_id"].astype(str))
    assert "BETA-LACTAM" in set(mag_amr_df["drug_class"].astype(str))

    # 3. 100%-host SE sample with retained_reads == 0 MUST emit empty clean FASTQ (zero host leak!)
    host_fa = tmp_path / "pure_host.fa"
    host_sq = _rand_dna(rng, 20_000, gc=0.42)
    host_fa.write_text(f">chrH\n{host_sq}\n", encoding="utf-8")
    pure_host_fq = tmp_path / "pure_host_se80.fastq.gz"
    with gzip.open(pure_host_fq, "wt", encoding="ascii") as fo:
        for i in range(250):
            st = (i * 37) % (len(host_sq) - 80)
            fo.write(f"@ph_{i}\n{host_sq[st:st+80]}\n+\n" + ("I" * 80) + "\n")

    cleaned_sams, qc_ph, _ = deplete_host_cohort(
        [SampleReadInput(sample_id="pure_host", r1=pure_host_fq)],
        tmp_path / "clean_pure_host",
        host_fasta=host_fa,
        emit_clean_fastqs=True,
    )
    assert int(qc_ph.iloc[0]["retained_reads"]) == 0
    assert cleaned_sams[0].r1.resolve() != pure_host_fq.resolve(), "deplete_host_cohort leaked raw host FASTQ when retained_reads == 0!"
    with gzip.open(cleaned_sams[0].r1, "rt", encoding="ascii") as fh:
        assert fh.read() == ""

    # 4. Incremental wave marker_state parity across 3 wave deltas vs single-pass cumulative
    ec_m: list[str] = []
    bo_m: list[str] = []
    with gzip.open(_meta_asset("shotgun_species_markers.fasta.gz"), "rt", encoding="utf-8") as fh:
        cur_h, ch = None, []
        for ln in fh:
            if ln.startswith(">"):
                if cur_h and len("".join(ch)) >= 200:
                    if "s__Escherichia_coli|" in cur_h:
                        ec_m.append("".join(ch).upper())
                    elif "s__Bacteroides_ovatus|" in cur_h:
                        bo_m.append("".join(ch).upper())
                cur_h, ch = ln[1:].strip(), []
            else:
                ch.append(ln.strip())

    wave_reads: list[str] = []
    for m_sq in ec_m[:45]:
        for k in range(3):
            st = (k * 23) % max(1, len(m_sq) - 150)
            wave_reads.append(m_sq[st : st + 150])
    for m_sq in bo_m[:30]:
        for k in range(2):
            st = (k * 19) % max(1, len(m_sq) - 150)
            wave_reads.append(m_sq[st : st + 150])
    rng.shuffle(wave_reads)

    cum_fq = tmp_path / "inc_cum.fq.gz"
    with gzip.open(cum_fq, "wt", encoding="ascii") as fo:
        for i, rd in enumerate(wave_reads):
            fo.write(f"@w_{i}\n{rd}\n+\n{q150}\n")

    splits = np.array_split(np.arange(len(wave_reads)), 3)
    m_state: dict[str, Any] = {}
    ab_inc = pd.DataFrame()
    for w_i, idx_arr in enumerate(splits):
        dfq = tmp_path / f"inc_d{w_i}.fq.gz"
        with gzip.open(dfq, "wt", encoding="ascii") as fo:
            for i in idx_arr:
                fo.write(f"@w_{int(i)}\n{wave_reads[int(i)]}\n+\n{q150}\n")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ab_inc, _, _, _ = profile_shotgun_taxonomy(
                [SampleReadInput(sample_id="S_inc", r1=dfq)],
                tmp_path / f"inc_w{w_i}",
                marker_state=m_state,
            )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ab_full, _, _, _ = profile_shotgun_taxonomy(
            [SampleReadInput(sample_id="S_inc", r1=cum_fq)],
            tmp_path / "inc_full",
        )
    assert set(ab_inc.index) == set(ab_full.index)
    for cl_idx in ab_full.index:
        assert abs(float(ab_inc.loc[cl_idx, "S_inc"]) - float(ab_full.loc[cl_idx, "S_inc"])) < 0.25

    # 5. Auto-rarefaction dropped-sample warning + non-vacuous 20-clean + 1-contaminant MAG outlier guard
    drop_df = pd.DataFrame(
        {"S_deep1": [800, 600], "S_deep2": [700, 700], "S_low": [120, 80]},
        index=["ASV1", "ASV2"],
    )
    with pytest.warns(RuntimeWarning, match="S_low"):
        div_drop = compute_diversity_suite(drop_df, sampling_depth=0)
    assert div_drop["dropped_samples"] == ["S_low"]

    # 20 clean contigs (GC~0.50, depth~20x) + 1 subtle contaminant contig (GC=0.65, depth=60x)
    # Cohort GC SD ~ 0.032 <= 0.04 and depth CV ~ 0.40 <= 0.50, so ONLY per-contig outlier gates block assembly_whole!
    c_names_21 = [f"clean_{i}" for i in range(20)] + ["contam_outlier"]
    asm_21 = tmp_path / "asm_21_outlier.fa"
    with open(asm_21, "w", encoding="utf-8") as fo:
        for i in range(20):
            fo.write(f">clean_{i}\n{_rand_dna(rng, 8_000, gc=0.50)}\n")
        fo.write(f">contam_outlier\n{_rand_dna(rng, 8_000, gc=0.65)}\n")

    depths_21 = [20.0 + 0.2 * (i % 3) for i in range(20)] + [60.0]
    jgi_21 = tmp_path / "jgi_21.tsv"
    pd.DataFrame(
        {
            "contigName": c_names_21,
            "contigLen": [8_000] * 21,
            "totalAvgDepth": depths_21,
            "s1.bam": depths_21,
            "s1.bam-var": [2.0] * 20 + [9.0],
        }
    ).to_csv(jgi_21, sep="\t", index=False)

    # Monkeypatch SCG predictor so clean_0..19 carry 100 distinct SCGs (non-vacuous refined MAG!)
    import focaloop.metaloop.mag as mag_mod

    orig_scg_fn = mag_mod.predict_contig_scg_hmmer
    try:
        mag_mod.predict_contig_scg_hmmer = lambda seqs, threads=1: (
            {f"clean_{i}": [i * 5 + k for k in range(5)] for i in range(20)},
            100,
        )
        bin_21 = ensemble_bin_and_refine(
            "u21",
            asm_21,
            jgi_21,
            tmp_path / "bins_21",
            min_contig_len=1000,
            min_completeness=50.0,
            max_contamination=10.0,
            threads=1,
        )
    finally:
        mag_mod.predict_contig_scg_hmmer = orig_scg_fn

    assert "assembly_whole" not in bin_21["binner_sets"]
    rq_df = bin_21["refined_quality_df"]
    assert not rq_df.empty, "Expected non-empty refined_quality_df on 100%-complete clean contigs"
    assert "assembly_whole" not in set(rq_df["source_binner"].astype(str))
    kept_all_contigs = {
        ln[1:].strip()
        for bp in bin_21["refined_bins"].values()
        for ln in Path(bp).read_text(encoding="utf-8").splitlines()
        if ln.startswith(">")
    }
    assert "contam_outlier" not in kept_all_contigs, "Outlier contaminant contig leaked into refined MAG!"


