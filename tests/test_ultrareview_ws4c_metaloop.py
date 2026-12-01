"""WS4c Ultrareview Regression Suite for Focaloop MetaLoop:
  1. 2x250 PE amplicon (253 bp V4) at 0.5% error merges >= 90% of pairs with zero length-dependent skew vs 420 bp.
  2. Two samples each with MEGAHIT `k141_1` contigs produce zero cross-sample contig collision in MAG abundance + `--amr-db` threading.
  3. Equal 5x coverage of E. coli and B. ovatus in bundled shotgun profiler yields ~50% / ~50% (40-60% each) and 0% false Salmonella.
  4. 6 reads sharing 40 bp of blaTEM produce 0 AMR calls, while full-breadth blaTEM at 10x is called once (single-best-allele + >=60% breadth & >=80% identity).
  5. `~C(batch) + condition` and `condition * batch` formulas execute cleanly via patsy; random effects & <3 overlapping sample IDs raise ValueError.
  6. UNITE pipe header `'Abrothallus_subhalei|MT153946|SH123|refs|k__Fungi;p__Ascomycota'` parses `Kingdom == 'k__Fungi'` + hierarchical bootstrap truncation.
  7. Truncated R2 paired FASTQ (and mismatched QNAME stems) raises RuntimeError instead of silently stopping early.
  8. Same-sample 90/10 read thinning sets `confirmed = False` under null (0/20 false confirmations); biological sample holdout (>=4/arm) fits out_assoc on discovery only.
  9. Deep synthetic cohort (>= 80,000 reads/sample) halts early (`stop_reason == 'converged_good_turing_and_composition'`, < 100% streamed) with Bray-Curtis < 0.02 vs full 100% run.
  10-13. Short SE 75-100 bp host depletion + unresolved `--host-dbkey` ValueError, Kraken2 missing-binary RuntimeError + NaN ANI, ONT 1.5 kb Q15/Q20 4-species recovery, negative/non-numeric table rejection, shotgun decontam, and prose audit.
"""

from __future__ import annotations

import ctypes
import gzip
from pathlib import Path
import re
import stat
import warnings

import numpy as np
import pandas as pd
import pytest

from focaloop.metaloop.amplicon import (
    classify_sequences_8mer_nb,
    denoise_amplicon_cohort,
    load_taxonomy_reference_table,
    parse_fasta_tax_header,
    run_maaslin3_models,
)
from focaloop.metaloop.db_resolver import (
    DATA_DIR,
    ResolvedReference,
    resolve_amplicon_taxonomy_db,
)
from focaloop.metaloop.io_ingest import SampleReadInput, read_feature_table_any
from focaloop.metaloop.mag import compute_coverm_relative_abundance
from focaloop.metaloop.native import MetaHostStatsC, load_meta_core
from focaloop.metaloop.runner import (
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
    with gzip.open(DATA_DIR / "shotgun_species_markers.fasta.gz", "rt", encoding="utf-8") as fh:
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
            explicit_db=DATA_DIR / "shotgun_species_markers.fasta.gz",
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
    """`~C(batch) + condition` and `condition * batch` execute cleanly; random effects & <3 overlap raise ValueError."""
    sids = [f"S{i}" for i in range(1, 13)]
    meta = pd.DataFrame(
        {
            "sample_id": sids,
            "batch": ["B1", "B1", "B1", "B2", "B2", "B2", "B1", "B1", "B1", "B2", "B2", "B2"],
            "condition": ["ctrl"] * 6 + ["trt"] * 6,
        }
    ).set_index("sample_id", drop=False)

    # Feature_add: main effect of condition; Feature_int: strong interaction (high ONLY in trt & B2)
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
        # Add 6 competing species sharing k__Fungi;p__Ascomycota with conflicting Class/Order/Family/Genus/Species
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
    """Same-sample 90/10 read thinning produces 0/20 false confirmations under null; >=4/arm uses biological_sample holdout."""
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

    # Verify >= 4 biological samples/arm triggers biological_sample holdout AND fits maaslin3_all on discovery subjects ONLY!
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

    out_assoc_12 = tmp_path / "assoc12.tsv"
    st_12 = tmp_path / "state12"
    res_12 = run_metaloop_galaxy(
        mode="amplicon",
        feature_table_path=feat_12_p,
        manifest_path=meta_12_p,
        contrast="condition:trt:ctrl",
        out_assoc=out_assoc_12,
        out_report=tmp_path / "rep12.html",
        state_dir=st_12,
    )
    assert res_12["summary"]["holdout_kind"] == "biological_sample"
    assoc_out_df = pd.read_csv(out_assoc_12, sep="\t")
    # 6 per arm with holdout_fraction=0.25 -> 2 held out per arm (4 holdout) and 4 discovery per arm (N == 8, NOT 12!)
    assert int(assoc_out_df.iloc[0]["N"]) == 8, f"out_assoc leaked holdout samples: N={assoc_out_df.iloc[0]['N']} != 8"
    qv12 = res_12["extra"]["initial_query_verdict"]
    assert qv12["holdout_kind"] == "biological_sample"
    assert qv12["confirmed"] is True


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
    """Short SE 75-100 bp host reads are depleted with <0.5% bacterial FP; unresolved --host-dbkey raises ValueError."""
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
    assert lib.meta_load_syncmer_sketch(str(DATA_DIR / "host_phix_human_compact.msync").encode("utf-8"), ctypes.byref(ptr), ctypes.byref(cnt)) == 0
    try:
        bact_seqs: list[str] = []
        with gzip.open(DATA_DIR / "shotgun_species_markers.fasta.gz", "rt", encoding="utf-8") as fh:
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
    """Explicit Kraken2 DB without kraken2 raises RuntimeError; Kraken2 outputs NaN ANI/Eff_cov & >=3 read filter; catalogs named honestly."""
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
    assert "compact_ncbi_refseq_16s" in ssu_ref.label and "silva" not in ssu_ref.label.lower()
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
    """Negative/non-numeric counts raise ValueError; shotgun mode runs decontam on `extraction_blank`; prose has zero semicolons/sieve."""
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
    with gzip.open(DATA_DIR / "shotgun_species_markers.fasta.gz", "rt", encoding="utf-8") as fh:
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

    # Prose audit on generated HTML report: zero 'sieve'/'sieving' and zero semicolons in prose text
    html_txt = rep_html.read_text(encoding="utf-8")
    assert "sieve" not in html_txt.lower()
    assert "Conserved Marker-Gene Category Abundance (CPM)" in html_txt or "Community Taxonomic Profile" in html_txt
    no_style = re.sub(r"<style>.*?</style>", "", html_txt, flags=re.S)
    no_entities = re.sub(r"&[a-zA-Z0-9#]+;", "", no_style)
    text_only = re.sub(r"<[^>]+>", "\n", no_entities)
    for ln in text_only.splitlines():
        s = ln.strip()
        if not s or "__" in s:  # skip taxonomy lineage data strings like k__Bacteria;p__Firmicutes
            continue
        assert ";" not in s, f"Semicolon found in user-facing HTML report prose: {s!r}"
