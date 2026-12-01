"""WS3c Ultrareview regression & structural accuracy tests for Focaloop GeneLoop."""

from __future__ import annotations

import ctypes
import gzip
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import pytest

import focaloop.geneloop as gl_pkg
from focaloop.geneloop import build_glcore, build_orf_scout
from focaloop.geneloop.evidence import BinStore, JunctionStore
from focaloop.geneloop.gffio import Transcript, read_models, write_gff3, write_gtf
from focaloop.geneloop.intron_judge import GoodTuringUCBJudge, REGION_UNSETTLED, WaveJunction
import focaloop.geneloop.locus_zoom as lz_mod
from focaloop.geneloop.locus_zoom import (
    SingleExonCandidate,
    classify_single_exon_candidate,
    microexons_from_junction_pairs,
    scan_junction_gap_micro_exon,
)
from focaloop.geneloop.ncrna import (
    TAXON_GROUP_ALLOWED_TAXNAMES,
    load_rfam_amendments,
    resolve_rfam_taxon_group,
)
from focaloop.geneloop.orf_scout import scan_orphan_orfs
from focaloop.geneloop.seed import (
    ProteinHit,
    _parse_training_species_yaml,
    partition_loci,
    tiberius_training_audit,
)
from focaloop.geneloop.sequtil import Genome, repair_orf, revcomp, translate
from focaloop.geneloop.sieve_syncmer import GLCORE_SRC as _GLCORE_C_SRC
from focaloop.geneloop.orf_scout import ORF_SCOUT_SRC as _ORF_SCOUT_C_SRC
from focaloop.geneloop.stream import (
    LocalFastqStream,
    SliceResult,
    detect_short_read_strandedness,
    ingest_per_run_junc_tsv,
    minimap2_long_splice_preset,
)
from focaloop.geneloop.synthesis import (
    Cand,
    EvidenceView,
    SynthParams,
    featurize,
    insert_microexons,
    synthesize,
)
from focaloop.runners_geneloop import (
    _resolve_rna_manifest_with_platforms,
    run_geneloop_galaxy,
)

_SENSE_CODONS = tuple(
    a + b + c
    for a in "ACGT"
    for b in "ACGT"
    for c in "ACGT"
    if (a + b + c) not in ("TAA", "TAG", "TGA", "ATG")
)

_AA_SUBS = {
    "A": "G", "G": "A", "V": "I", "I": "L", "L": "V",
    "S": "T", "T": "S", "D": "E", "E": "D", "N": "Q",
    "Q": "N", "K": "R", "R": "K", "F": "Y", "Y": "F",
    "C": "S", "H": "N", "P": "A", "W": "F", "M": "L",
}


def _have_real_geneloop_tools() -> bool:
    return all(
        shutil.which(b) is not None
        for b in ("miniprot", "hisat2", "hisat2-build", "samtools", "stringtie", "diamond")
    )


def _rand_intergenic(rng: random.Random, length: int) -> str:
    """Generate intergenic sequence seeded with periodic 3-frame stops so spurious long ORFs cannot form."""
    chunks: list[str] = []
    stops3 = "TAATAGTGATAATAGTGA"
    while sum(len(x) for x in chunks) < length:
        seg = "".join(rng.choice("ACGT") for _ in range(42))
        chunks.append(seg + stops3)
    return "".join(chunks)[:length]


def _rand_intron(rng: random.Random, length: int) -> str:
    """Generate a canonical GT...AG intron with 3-frame stops and a 3' polypyrimidine tract."""
    assert length >= 60
    donor = "GTAAGT"
    ppt = "".join(rng.choice("CTTTCC") for _ in range(16)) + "CAG"
    mid_len = length - len(donor) - len(ppt)
    mid = _rand_intergenic(rng, mid_len)
    return donor + mid + ppt


def _rand_orf_nt(rng: random.Random, total_nt: int) -> str:
    """Generate an exact ``total_nt`` intact ATG...TAA coding sequence."""
    assert total_nt >= 9 and total_nt % 3 == 0
    n_internal = (total_nt // 3) - 2
    body = "".join(rng.choice(_SENSE_CODONS) for _ in range(n_internal))
    return "ATG" + body + "TAA"


def _mutate_aa(rng: random.Random, aa_seq: str, identity: float) -> str:
    """Mutate internal amino acids (preserving terminal residues) to reach target sequence identity."""
    chars = list(aa_seq)
    n = len(chars)
    n_mut = max(0, round(n * (1.0 - identity)))
    pool = [i for i in range(3, max(3, n - 3))]
    rng.shuffle(pool)
    for idx in pool[:n_mut]:
        orig = chars[idx]
        rep = _AA_SUBS.get(orig, "A" if orig != "A" else "G")
        chars[idx] = rep
    return "".join(chars)


def _simulate_pe_reads_for_transcripts(
    rng: random.Random,
    genome: Genome,
    transcripts: list[tuple[str, str, list[tuple[int, int]]]],
    r1_gz: Path,
    r2_gz: Path,
    *,
    pairs_per_tx: int = 90,
    read_len: int = 85,
    frag_len: int = 175,
    stranded: str = "",
) -> int:
    """Simulate paired-end RNA-seq FASTQ.gz reads across spliced transcripts (unstranded, RF, or FR)."""
    q_str = "I" * read_len
    n_written = 0
    with gzip.open(r1_gz, "wt") as f1, gzip.open(r2_gz, "wt") as f2:
        for t_idx, (ctg, strand, exons) in enumerate(transcripts):
            mrna = genome.spliced(ctg, strand, exons).upper()
            eff_frag = min(frag_len, len(mrna))
            eff_rlen = min(read_len, eff_frag)
            q_cur = q_str[:eff_rlen]
            max_start = max(0, len(mrna) - eff_frag)
            for p_idx in range(pairs_per_tx):
                s0 = (p_idx * max(1, max_start)) // max(1, pairs_per_tx - 1) if max_start > 0 else 0
                s0 = min(max_start, max(0, s0 + rng.randint(-3, 3)))
                frag = mrna[s0 : s0 + eff_frag]
                sense_r1 = frag[:eff_rlen]
                antisense_r2 = revcomp(frag[-eff_rlen:])
                st_mode = stranded.upper()
                if st_mode == "FR":
                    seq1, seq2 = sense_r1, antisense_r2
                elif st_mode == "RF":
                    seq1, seq2 = revcomp(frag[-eff_rlen:]), frag[:eff_rlen]
                else:
                    if p_idx % 2 == 0:
                        seq1, seq2 = sense_r1, antisense_r2
                    else:
                        seq1, seq2 = revcomp(frag[-eff_rlen:]), frag[:eff_rlen]
                n_written += 1
                qname = f"sim_t{t_idx}_{n_written}"
                f1.write(f"@{qname}/1\n{seq1}\n+\n{q_cur}\n")
                f2.write(f"@{qname}/2\n{seq2}\n+\n{q_cur}\n")
    return n_written


# ----------------------------------------------------------------------------------------------
# 1. Critical Bug: 540-nt (180 aa) single-exon gene retained in fast_evidence+zoom, retrocopy filtered
# ----------------------------------------------------------------------------------------------


@pytest.mark.skipif(not _have_real_geneloop_tools(), reason="Requires miniprot, hisat2, samtools, stringtie, diamond")
def test_1_short_single_exon_retained_and_true_retrocopy_filtered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = random.Random(20260501)
    # 540-nt ORF = 180 codons (179 aa + stop codon)
    short_orf_540 = _rand_orf_nt(rng, 540)
    assert len(short_orf_540) == 540
    short_aa = translate(short_orf_540).rstrip("*")
    assert len(short_aa) == 179
    hom_short_aa = _mutate_aa(rng, short_aa, identity=0.95)
    actual_ident = sum(1 for a, b in zip(short_aa, hom_short_aa) if a == b) / len(short_aa)
    assert 0.93 <= actual_ident <= 0.97

    # Part A: Standalone 540-nt single-exon coding gene in fast_evidence + enable_zoom=True -> 1 gene (not 0!)
    ctg_solo = _rand_intergenic(rng, 1200) + short_orf_540 + _rand_intergenic(rng, 1200)
    solo_dir = tmp_path / "solo_540"
    solo_dir.mkdir()
    solo_fa = solo_dir / "genome.fa"
    solo_fa.write_text(f">chr1\n{ctg_solo}\n")
    solo_prot = solo_dir / "homologs.faa"
    solo_prot.write_text(f">HOM_SHORT_180\n{hom_short_aa}\n")

    res_solo = run_geneloop_galaxy(
        genome_fasta=solo_fa,
        out_gff3=solo_dir / "out.gff3",
        out_proteins=solo_dir / "out.faa",
        out_gtf=solo_dir / "out.gtf",
        out_summary=solo_dir / "summary.tsv",
        out_report=solo_dir / "report.html",
        state_dir=solo_dir / "state",
        proteins_fasta=solo_prot,
        clade="fungi",
        mode="fast_evidence",
        enable_zoom=True,
        structural_ncrna="off",
        threads=2,
    )
    assert res_solo["effective_mode"] == "fast_evidence"
    solo_models = [m for m in read_models(solo_dir / "out.gff3", fmt="gff3") if m.cds]
    assert len(solo_models) == 1
    assert solo_models[0].cds == [(1200, 1740)]

    # Also verify IFNB-like 564-nt single-exon gene at 45% identity is kept even when Tiberius evaluated locus
    ifnb_cand = SingleExonCandidate(
        candidate_id="chr1:500-1064+",
        orf_length_nt=564,
        has_internal_stop_or_frameshift=False,
        parent_multi_exon_intron_count=0,
        unique_kmer_rna_tpm=0.0,
        has_3prime_genomic_polya_tract=False,
        tiberius_coding_prob=0.3,
        miniprot_identity=0.45,
        miniprot_coverage=0.92,
        tiberius_evaluated=True,
    )
    assert classify_single_exon_candidate(ifnb_cand) == "functional_single_exon_gene"

    # Part B: Multi-gene contig with 3-exon parent gene + 540-nt single-exon gene + processed retrocopies
    parent_full_orf = _rand_orf_nt(rng, 720)  # 240 codons
    p_ex1 = parent_full_orf[:210]
    p_ex2 = parent_full_orf[210:480]
    p_ex3 = parent_full_orf[480:]
    intr1 = _rand_intron(rng, 360)
    intr2 = _rand_intron(rng, 390)
    parent_genomic = p_ex1 + intr1 + p_ex2 + intr2 + p_ex3
    parent_aa = translate(parent_full_orf).rstrip("*")
    hom_parent_aa = _mutate_aa(rng, parent_aa, identity=0.94)

    # True processed retrocopy 1: intronless copy of 3-exon parent with 1-bp frameshift deletion + 3' polyA tail
    retro_fs_seq = parent_full_orf[:260] + parent_full_orf[261:] + ("A" * 24)
    # True processed retrocopy 2: diverged (~68% AA id) intronless unexpressed retrocopy of 3-exon parent + polyA tail
    retro_div_aa = _mutate_aa(rng, parent_aa, identity=0.68)
    rev_codon = {
        "A": "GCT", "C": "TGT", "D": "GAT", "E": "GAA", "F": "TTT",
        "G": "GGT", "H": "CAT", "I": "ATT", "K": "AAA", "L": "CTG",
        "M": "ATG", "N": "AAT", "P": "CCT", "Q": "CAA", "R": "CGT",
        "S": "TCT", "T": "ACT", "V": "GTT", "W": "TGG", "Y": "TAT",
    }
    retro_intact_seq = "ATG" + "".join(rev_codon[a] for a in retro_div_aa[1:]) + "TAA" + ("A" * 24)

    parts = [
        _rand_intergenic(rng, 1000),
        parent_genomic,
        _rand_intergenic(rng, 1500),
        short_orf_540,
        _rand_intergenic(rng, 1500),
        retro_fs_seq,
        _rand_intergenic(rng, 1500),
        retro_intact_seq,
        _rand_intergenic(rng, 1000),
    ]
    parent_start = len(parts[0])
    short_start = sum(len(x) for x in parts[:3])
    retro_fs_start = sum(len(x) for x in parts[:5])
    retro_intact_start = sum(len(x) for x in parts[:7])

    mix_dir = tmp_path / "mix_retro"
    mix_dir.mkdir()
    mix_fa = mix_dir / "genome.fa"
    mix_fa.write_text(f">chr1\n{''.join(parts)}\n")
    mix_prot = mix_dir / "homologs.faa"
    mix_prot.write_text(
        f">HOM_PARENT_3EX\n{hom_parent_aa}\n"
        f">HOM_SHORT_180\n{hom_short_aa}\n"
    )

    run_geneloop_galaxy(
        genome_fasta=mix_fa,
        out_gff3=mix_dir / "out.gff3",
        out_proteins=mix_dir / "out.faa",
        out_gtf=mix_dir / "out.gtf",
        out_summary=mix_dir / "summary.tsv",
        out_report=mix_dir / "report.html",
        state_dir=mix_dir / "state",
        proteins_fasta=mix_prot,
        clade="vertebrates",
        mode="fast_evidence",
        enable_zoom=True,
        structural_ncrna="off",
        threads=2,
    )
    coding_mix = [m for m in read_models(mix_dir / "out.gff3", fmt="gff3") if m.cds]
    assert len(coding_mix) == 2
    spans = [(m.cds_start, m.cds_end, len(m.cds)) for m in coding_mix]
    assert (parent_start, parent_start + len(parent_genomic), 3) in spans
    assert (short_start, short_start + 540, 1) in spans
    # Neither retrocopy locus is emitted as a protein_coding gene
    for m in coding_mix:
        assert not (retro_fs_start - 50 <= m.cds_start <= retro_fs_start + len(retro_fs_seq))
        assert not (retro_intact_start - 50 <= m.cds_start <= retro_intact_start + len(retro_intact_seq))


# ----------------------------------------------------------------------------------------------
# 2. Overlapping PE mates fragment counting (p0 == 1.0, not 0.0!) + ASan/UBSan C kernel checks
# ----------------------------------------------------------------------------------------------


def test_2_overlapping_pe_mates_fragment_singleton_ratio_and_asan_capping(tmp_path: Path) -> None:
    cc = os.environ.get("CC") or "gcc"
    glcore_asan = tmp_path / "glcore_asan"
    orf_asan_bin = tmp_path / "orf_scout_asan_driver"

    subprocess.run(
        [
            cc, "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            "-Wall", "-Wextra", "-Werror", "-fopenmp",
            str(_GLCORE_C_SRC), "-lm", "-o", str(glcore_asan),
        ],
        check=True,
    )
    san_env = {**os.environ, "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1", "UBSAN_OPTIONS": "halt_on_error=1"}

    # Verify orf_scout C kernel runs cleanly under full ASan + LeakSanitizer + UBSan
    rng = random.Random(77)
    orf_contig = _rand_intergenic(rng, 400) + _rand_orf_nt(rng, 540) + _rand_intergenic(rng, 400)
    orf_driver_c = tmp_path / "orf_asan_driver.c"
    orf_driver_c.write_text(
        f"""#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef struct {{
    int contig_idx;
    int64_t start;
    int64_t end;
    int strand;
    float gc;
    float dinuc_entropy;
    float soft_n_frac;
    float frac_lowcopy_syncmers;
    int n_syncmers;
}} OrfCandidate;
int scan_orphan_orfs(
    int n_contigs, const char **contig_seqs, const int64_t *contig_lens,
    const int *n_excl_per_contig, const int64_t **excl_starts, const int64_t **excl_ends,
    int min_orf_bp, float max_soft_n_frac, float min_gc, float max_gc, float min_entropy,
    int sync_k, int sync_s, int max_sync_mult, float min_lowcopy_frac, int threads,
    OrfCandidate **out_cands, int *out_count
);
void free_orf_candidates(OrfCandidate *ptr);
int main(void) {{
    const char *seq = "{orf_contig}";
    const char *seqs[1] = {{ seq }};
    int64_t lens[1] = {{ (int64_t)strlen(seq) }};
    int n_excl[1] = {{ 0 }};
    const int64_t *es[1] = {{ NULL }};
    const int64_t *ee[1] = {{ NULL }};
    OrfCandidate *cands = NULL;
    int count = 0;
    int rc = scan_orphan_orfs(1, seqs, lens, n_excl, es, ee, 450, 0.20f, 0.25f, 0.75f, 3.30f, 31, 15, 3, 0.70f, 2, &cands, &count);
    if (rc != 0 || count < 1) return 2;
    free_orf_candidates(cands);
    return 0;
}}
"""
    )
    subprocess.run(
        [
            cc, "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            "-Wall", "-Wextra", "-Werror", "-fopenmp",
            str(_ORF_SCOUT_C_SRC), str(orf_driver_c), "-lm", "-o", str(orf_asan_bin),
        ],
        check=True,
    )
    subprocess.run([str(orf_asan_bin)], check=True, env=san_env)
    g_orf = Genome(seqs={"chr1": orf_contig})
    assert len(scan_orphan_orfs(g_orf, excluded_by_contig={}, min_orf_bp=450, threads=2)) >= 1

    # Build 100 introns on chr1, each spanned by BOTH Mate 1 and Mate 2 of a single overlapping PE fragment
    ctg_chunks = ["A" * 200]
    sam_lines = ["@HD\tVN:1.6\tSO:queryname", "@SQ\tSN:chr1\tLN:60000"]
    seq_60 = "ACGT" * 15
    qual_60 = "I" * 60
    cur_pos = 200
    for j_idx in range(100):
        # Exon A: [cur_pos, cur_pos+50), Intron: [cur_pos+50, cur_pos+150), Exon B: [cur_pos+150, cur_pos+210)
        ctg_chunks.append("C" * 50 + "GT" + ("T" * 96) + "AG" + "G" * 60 + "A" * 140)
        m1_pos_1b = (cur_pos + 20) + 1  # 30M100N30M -> anchors 30, 30
        m2_pos_1b = (cur_pos + 25) + 1  # 25M100N35M -> anchors 25, 35 (overlapping mate spanning same junction!)
        qname = f"FRAG_{j_idx:04d}"
        sam_lines.append(
            f"{qname}\t99\tchr1\t{m1_pos_1b}\t60\t30M100N30M\t=\t{m2_pos_1b}\t160\t{seq_60}\t{qual_60}\tNH:i:1"
        )
        sam_lines.append(
            f"{qname}\t147\tchr1\t{m2_pos_1b}\t60\t25M100N35M\t=\t{m1_pos_1b}\t-160\t{seq_60}\t{qual_60}\tNH:i:1"
        )
        cur_pos += 350

    genome_100 = Genome(seqs={"chr1": "".join(ctg_chunks).ljust(60000, "A")[:60000]})
    junc_tsv = tmp_path / "pe100.junc.tsv"
    bins_tsv = tmp_path / "pe100.bins.tsv"
    stats_json = tmp_path / "pe100.stats.json"
    cap_state = tmp_path / "pe100.cap.u16"

    proc = subprocess.run(
        [
            str(glcore_asan), "junc",
            "--junc", str(junc_tsv),
            "--bins", str(bins_tsv),
            "--stats", str(stats_json),
            "--cap-state", str(cap_state),
            "--cap-u", "2", "--cap-s", "2", "--cap-c", "2",
        ],
        input=("\n".join(sam_lines) + "\n").encode(),
        capture_output=True,
        check=True,
        env=san_env,
    )

    js = JunctionStore()
    wj_raw = js.ingest_tsv("RUN_PE", junc_tsv, genome_100)
    assert len(wj_raw) == 100
    for k, nua, nt in wj_raw:
        assert nua == 1, f"Expected fragment count n_ua=1 for {k}, got {nua}"
        assert nt == 1, f"Expected fragment count n_total=1 for {k}, got {nt}"

    judge = GoodTuringUCBJudge(p0_stop=0.05)
    judge.register_library("RUN_PE", "RUN_PE")
    wave_juncs = [
        WaveJunction((k[0], k[1], k[2], js.strand(k)), nua, js.motif[k][0], REGION_UNSETTLED)
        for k, nua, _nt in wj_raw
    ]
    jrec = judge.ingest_wave_counts("RUN_PE", 50_000, wave_juncs, spots=100)
    assert jrec["unsettled_p0"] == pytest.approx(1.0)
    assert judge.saturated() is False

    # Verify capped output SAM keeps/drops mates strictly as complete pairs (zero orphan mates!)
    emitted_counts: dict[str, int] = {}
    for ln in proc.stdout.decode().splitlines():
        if ln and not ln.startswith("@"):
            qn = ln.split("\t", 1)[0]
            emitted_counts[qn] = emitted_counts.get(qn, 0) + 1
    assert emitted_counts
    assert all(cnt == 2 for cnt in emitted_counts.values())


# ----------------------------------------------------------------------------------------------
# 3. Run-twice determinism of GeneLoop with threads=4
# ----------------------------------------------------------------------------------------------


@pytest.mark.skipif(not _have_real_geneloop_tools(), reason="Requires miniprot, hisat2, samtools, stringtie, diamond")
def test_3_geneloop_threads4_run_twice_determinism(tmp_path: Path) -> None:
    rng = random.Random(20260503)
    orf1 = _rand_orf_nt(rng, 750)
    g1_ex1, g1_ex2, g1_ex3 = orf1[:240], orf1[240:510], orf1[510:]
    g1_intr1, g1_intr2 = _rand_intron(rng, 330), _rand_intron(rng, 360)
    g1_genomic = g1_ex1 + g1_intr1 + g1_ex2 + g1_intr2 + g1_ex3

    orf2 = _rand_orf_nt(rng, 540)
    contig = (
        _rand_intergenic(rng, 900)
        + g1_genomic
        + _rand_intergenic(rng, 1400)
        + orf2
        + _rand_intergenic(rng, 900)
    )
    fa = tmp_path / "det_genome.fa"
    fa.write_text(f">chr1\n{contig}\n")
    prot = tmp_path / "det_proteins.faa"
    prot.write_text(
        f">P1\n{_mutate_aa(rng, translate(orf1).rstrip('*'), 0.94)}\n"
        f">P2\n{_mutate_aa(rng, translate(orf2).rstrip('*'), 0.95)}\n"
    )

    g_obj = Genome(fa)
    g1_s = 900
    g1_exons = [
        (g1_s - 60, g1_s + len(g1_ex1)),
        (g1_s + len(g1_ex1) + len(g1_intr1), g1_s + len(g1_ex1) + len(g1_intr1) + len(g1_ex2)),
        (
            g1_s + len(g1_ex1) + len(g1_intr1) + len(g1_ex2) + len(g1_intr2),
            g1_s + len(g1_genomic) + 80,
        ),
    ]
    g2_s = 900 + len(g1_genomic) + 1400
    g2_exons = [(g2_s - 50, g2_s + 540 + 60)]
    r1_gz = tmp_path / "det_r1.fastq.gz"
    r2_gz = tmp_path / "det_r2.fastq.gz"
    # High read depth (260 pairs per gene > cap_s=120 / cap_u=40) to exercise per-bin capping with threads=4
    _simulate_pe_reads_for_transcripts(
        rng, g_obj, [("chr1", "+", g1_exons), ("chr1", "+", g2_exons)], r1_gz, r2_gz, pairs_per_tx=260
    )

    outputs = []
    for run_idx in (1, 2):
        rdir = tmp_path / f"run_{run_idx}"
        rdir.mkdir()
        run_geneloop_galaxy(
            genome_fasta=fa,
            out_gff3=rdir / "annotation.gff3",
            out_proteins=rdir / "proteins.faa",
            out_gtf=rdir / "transcripts.gtf",
            out_summary=rdir / "summary.tsv",
            out_report=rdir / "report.html",
            state_dir=rdir / "state",
            proteins_fasta=prot,
            clade="vertebrates",
            mode="fast_evidence",
            short_reads_1=[r1_gz],
            short_reads_2=[r2_gz],
            short_read_ids=["det_lib"],
            max_frac_spots=1.0,
            enable_zoom=True,
            structural_ncrna="off",
            threads=4,
        )
        outputs.append(
            (
                (rdir / "annotation.gff3").read_text(),
                (rdir / "transcripts.gtf").read_text(),
                (rdir / "proteins.faa").read_text(),
            )
        )

    assert outputs[0][0] == outputs[1][0], "GFF3 output differed across threads=4 runs"
    assert outputs[0][1] == outputs[1][1], "GTF output differed across threads=4 runs"
    assert outputs[0][2] == outputs[1][2], "Proteins FASTA differed across threads=4 runs"


# ----------------------------------------------------------------------------------------------
# 4. Incomplete miniprot chain missing exon 1 does NOT extend into intron-1 sequence
# ----------------------------------------------------------------------------------------------


def test_4_incomplete_miniprot_chain_missing_exon1_splice_aware_repair(tmp_path: Path) -> None:
    rng = random.Random(20260504)
    # Construct 3-exon gene on '+' strand where Intron 1 contains an in-frame 'ATG' 240 bp upstream of Exon 2!
    full_orf = _rand_orf_nt(rng, 780)  # 260 codons: Exon 1 = 180 bp (60 aa), Exon 2 = 300 bp, Exon 3 = 300 bp
    ex1_seq = full_orf[:180]
    ex2_seq = full_orf[180:480]
    ex3_seq = full_orf[480:]

    # Build a 420-bp Intron 1 with canonical GTAAGT donor, an open in-frame ATG 240 bp upstream of Exon 2, and PPT+AG!
    # Old repair_orf(max_ext=600) would scan straight across '...AG' into Intron 1 and latch onto this intronic ATG!
    open_codons = "".join(rng.choice(_SENSE_CODONS) for _ in range(73))  # 219 bp without stops
    ppt_18_ag = "TTTTCTTCTTTCTTTCAG"  # 18 bp + AG? Wait: len("TTTTCTTCTTTCTTTCAG") == 18 (16 pyrimidines + AG)!
    assert len(ppt_18_ag) == 18 and ppt_18_ag.endswith("AG")
    # Distance from intronic ATG to Exon 2 start = 3 + 219 + 18 = 240 bp (exact multiple of 3, zero stops!)
    intron1_body_after_atg = "ATG" + open_codons + ppt_18_ag
    assert len(intron1_body_after_atg) == 240
    intron1_prefix = "GTAAGT" + ("C" * (420 - 6 - 240))
    intron1 = intron1_prefix + intron1_body_after_atg
    assert len(intron1) == 420

    intron2 = _rand_intron(rng, 360)
    flank5 = _rand_intergenic(rng, 600)
    flank3 = _rand_intergenic(rng, 600)
    contig_seq = flank5 + ex1_seq + intron1 + ex2_seq + intron2 + ex3_seq + flank3

    ex1_a, ex1_b = 600, 780
    intron1_a, intron1_b = 780, 1200
    ex2_a, ex2_b = 1200, 1500
    ex3_a, ex3_b = 1860, 2160

    gfa = tmp_path / "incomplete_ex1.fa"
    gfa.write_text(f">chr1\n{contig_seq}\n")
    genome = Genome(gfa)

    # Incomplete miniprot chain covers ONLY Exon 2 + Exon 3 (missing Exon 1 = 60 aa)
    incomplete_cds = [(ex2_a, ex2_b), (ex3_a, ex3_b)]

    # 1. Direct repair_orf call MUST NOT extend across the 3' splice acceptor at ex2_a into Intron 1
    rep_direct = repair_orf(genome, "chr1", "+", incomplete_cds, max_ext=600, partial_edge=True)
    assert rep_direct is None, f"repair_orf fabricated intronic start: {rep_direct}"

    # 2. Full synthesize() keeps the homology chain clean at Exon 2 + Exon 3 and marks it 5'_partial!
    hit_missing_ex1 = ProteinHit(
        contig="chr1",
        strand="+",
        cds=tuple(incomplete_cds),
        score=850.0,
        identity=0.90,
        positive=0.93,
        coverage=0.77,
        target="HOM_3EX",
        frameshift=0,
        stop_codon=0,
        unaligned_5p_aa=60,
        unaligned_3p_aa=0,
    )
    loci = partition_loci([], [hit_missing_ex1], genome)
    res = synthesize(
        genome,
        [],
        [hit_missing_ex1],
        loci,
        zoom=False,
        params=SynthParams(strict_retrocopy_scan=False),
    )
    coding = [m for m in res.models if m.cds]
    assert len(coding) == 1
    m = coding[0]
    assert m.cds[0][0] == ex2_a, f"CDS extended into Intron 1 ({intron1_a}..{intron1_b}): {m.cds}"
    assert m.cds == [(ex2_a, ex2_b), (ex3_a, ex3_b)]
    assert m.attrs.get("5'_partial") == "true"

    # Verify GFF3 and GTF2.2 serialization of partial model
    gff_p = tmp_path / "partial.gff3"
    gtf_p = tmp_path / "partial.gtf"
    write_gff3(res.models, gff_p)
    write_gtf(res.models, gtf_p)
    assert "5'_partial=true" in gff_p.read_text()
    assert 'five_prime_partial "true";' in gtf_p.read_text()


# ----------------------------------------------------------------------------------------------
# 5. Rfam taxon groups, per-library budget, strandedness/ONT, angiosperms YAML, microexon/GTF/Logan/CLI
# ----------------------------------------------------------------------------------------------


def test_5_rfam_taxon_groups_per_lib_budget_strandedness_ont_yaml_gtf_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 5a. Rfam taxon group mapping: fungi_odb10 -> fungi, stramenopiles_odb10 -> stramenopiles (NEVER metazoa!)
    assert resolve_rfam_taxon_group("fungi_odb10") == "fungi"
    assert resolve_rfam_taxon_group({"compleasm_lineage": "fungi_odb10", "tiberius_model_cfg": "fungi"}) == "fungi"
    assert resolve_rfam_taxon_group("stramenopiles_odb10") == "stramenopiles"
    assert resolve_rfam_taxon_group({"compleasm_lineage": "stramenopiles_odb10", "tiberius_model_cfg": "diatoms"}) == "stramenopiles"
    assert resolve_rfam_taxon_group("insecta_odb10") == "insecta"
    assert resolve_rfam_taxon_group("embryophyta_odb10") == "viridiplantae"
    assert resolve_rfam_taxon_group("vertebrata_odb10") == "metazoa"

    assert "Metazoa" not in TAXON_GROUP_ALLOWED_TAXNAMES["fungi"]
    assert "Metazoa" not in TAXON_GROUP_ALLOWED_TAXNAMES["stramenopiles"]
    assert "Fungi" in TAXON_GROUP_ALLOWED_TAXNAMES["fungi"]
    assert "Stramenopiles" in TAXON_GROUP_ALLOWED_TAXNAMES["stramenopiles"]
    assert "Drosophila melanogaster" not in TAXON_GROUP_ALLOWED_TAXNAMES["insecta"]
    assert "Brassica rapa" not in TAXON_GROUP_ALLOWED_TAXNAMES["viridiplantae"]

    xml_p = tmp_path / "rfam_test.xml"
    xml_p.write_text(
        "<Rfam>\n"
        '  <Entry identification="FUNG_SNO"><ncRNA_class>snoRNA</ncRNA_class>'
        "<organism_restriction_taxname>Fungi</organism_restriction_taxname></Entry>\n"
        '  <Entry identification="META_SNO"><ncRNA_class>snoRNA</ncRNA_class>'
        "<organism_restriction_taxname>Metazoa</organism_restriction_taxname></Entry>\n"
        '  <Entry identification="BRAP_SNO"><ncRNA_class>snoRNA</ncRNA_class>'
        "<organism_restriction_taxname>Brassica rapa</organism_restriction_taxname></Entry>\n"
        "</Rfam>\n"
    )
    fungi_entries = load_rfam_amendments(xml_p, {"compleasm_lineage": "fungi_odb10"})
    assert "FUNG_SNO" in fungi_entries and "META_SNO" not in fungi_entries
    diatom_entries = load_rfam_amendments(xml_p, {"compleasm_lineage": "stramenopiles_odb10"})
    assert "META_SNO" not in diatom_entries and "FUNG_SNO" not in diatom_entries
    plant_generic = load_rfam_amendments(xml_p, {"compleasm_lineage": "chlorophyta_odb10", "species": "Chlamydomonas reinhardtii"})
    assert "BRAP_SNO" not in plant_generic
    plant_brap = load_rfam_amendments(xml_p, {"compleasm_lineage": "embryophyta_odb10", "species": "Brassica rapa"})
    assert "BRAP_SNO" in plant_brap

    # 5b. Training-species YAML parser handles angiosperms.yaml bracketed Phytozome list + commented YAML list
    angio_yaml = (
        'target_species: "Mesangiospermae"\n'
        "training_species: [\n"
        "   BrapassprapavarrapaVT123v1.1\n"
        "   Dendrobium_catenatum_GCF_001605985\n"
        "   OsativaKitaakev3.1\n"
        "   ZmaysZm-B73-REFERENCE-NAM-5.0.55\n"
        "]\n"
    )
    parsed_angio = _parse_training_species_yaml(angio_yaml)
    assert len(parsed_angio) == 4
    assert "BrapassprapavarrapaVT123v1.1" in parsed_angio
    assert "ZmaysZm-B73-REFERENCE-NAM-5.0.55" in parsed_angio

    fake_build = tmp_path / "fake_build"
    cfg_dir = fake_build / "Tiberius" / "model_cfg"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "angiosperms.yaml").write_text(angio_yaml)
    import focaloop.geneloop.seed as seed_mod

    monkeypatch.setattr(seed_mod, "BUILD_ROOT", fake_build)
    audit_atha = tiberius_training_audit({"tiberius_model_cfg": "angiosperms", "species": "Arabidopsis thaliana"})
    assert audit_atha["n_training_species"] == 4
    assert audit_atha["target_species_in_training"] is False
    audit_brap = tiberius_training_audit({"tiberius_model_cfg": "angiosperms", "species": "Brassica rapa"})
    assert audit_brap["n_training_species"] == 4
    assert audit_brap["target_species_in_training"] is True

    # 5c. Per-library max_frac_spots enforcement across multi-tissue libraries
    import focaloop.geneloop.engine as eng_mod
    import focaloop.geneloop.stream as stream_mod

    gfa = tmp_path / "g_budget.fa"
    gfa.write_text(">chr1\n" + ("ACGT" * 500) + "\n")
    fq_a = tmp_path / "tissue_a.fastq"
    fq_b = tmp_path / "tissue_b.fastq"
    fq_a.write_text("".join(f"@a_{i}\n{'ACGT' * 20}\n+\n{'I' * 80}\n" for i in range(100)))
    fq_b.write_text("".join(f"@b_{i}\n{'TGCA' * 20}\n+\n{'I' * 80}\n" for i in range(100)))

    gr = eng_mod.GateRun(
        "t_perlib",
        root=tmp_path / "runs",
        loop=eng_mod.LoopParams(
            wave_spots=20,
            max_frac_spots=0.30,  # pooled = 60, per-library = 30 each!
            p0_stop=0.0,
            logan_mode="off",
            enable_structural_ncrna="off",
            threads=1,
            hisat_threads=1,
        ),
        gate={"gate_id": "t_perlib", "fasta_path": str(gfa), "proteins_path": "", "sra_short_runs": [], "sra_long_runs": []},
    )
    gr._skip_tiberius = True
    gr._local_streams["tissueA"] = {"stream": LocalFastqStream("tissueA", fq_a), "long_read": False, "paired": False}
    gr._local_streams["tissueB"] = {"stream": LocalFastqStream("tissueB", fq_b), "long_read": False, "paired": False}
    gr.seed()
    monkeypatch.setattr(gr, "hisat_index", lambda *a, **k: tmp_path / "hidx")
    monkeypatch.setattr(eng_mod, "_cat_sort", lambda bams, out, threads: 0.0)
    monkeypatch.setattr(
        gr,
        "_post_synth_c",
        lambda *a, **k: {
            "zoom_wall_s": 0.0, "synth_wall_s": 0.0, "state_wall_s": 0.0,
            "py_cpu_s": 0.0, "synth_stats": {}, "synth_stats_nozoom": None, "microexon_rescues": {},
        },
    )

    def _stub_run_cmd(cmd, **kw):
        if cmd and cmd[0] == "stringtie" and "-o" in cmd:
            Path(cmd[cmd.index("-o") + 1]).write_text("")
        return 0, "", 0.0, 0.0

    monkeypatch.setattr(eng_mod, "run_cmd", _stub_run_cmd)
    wave_counter = [0]

    def _stub_se_budget(stream, n_spots, idx, out_dir, tag, cap_state, caps, **kw):
        out_dir.mkdir(parents=True, exist_ok=True)
        n = stream.pump(n_spots, io.BytesIO())
        wave_counter[0] += 1
        jt = out_dir / f"{tag}.junc.tsv"
        bt = out_dir / f"{tag}.bins.tsv"
        bm = out_dir / f"{tag}.bam"
        # Give tissueA fresh singleton junctions every wave so GT-UCB strongly favors tissueA until per-lib cap!
        if stream.run_id == "tissueA" and n > 0:
            base = wave_counter[0] * 40
            jt.write_text(f"chr1\t{base}\t{base + 20}\t1\t1\t25\n")
        else:
            jt.write_text(f"chr1\t500\t540\t{max(1, n)}\t{max(1, n)}\t25\n" if n > 0 else "")
        bt.write_text("chr1\t0\t5\n" if n > 0 else "")
        bm.write_bytes(b"")
        return SliceResult(run_id=stream.run_id, spots=n, wall=0.01, bam=str(bm), junc_tsv=str(jt), bins_tsv=str(bt))

    monkeypatch.setattr(eng_mod, "align_slice_short_se", _stub_se_budget)
    summ = gr.arm_c()
    assert summ["library_state"]["tissueA"]["spots"] <= 30
    assert summ["library_state"]["tissueB"]["spots"] <= 30
    assert summ["library_state"]["tissueA"]["spots"] == 30
    assert summ["library_state"]["tissueB"]["spots"] > 0, "GT-UCB starved tissueB despite per-library cap"

    # 5d. Short-read strandedness detection (RF / FR / unstranded) + ONT vs PacBio preset selection
    assert minimap2_long_splice_preset("ont") == "splice"
    assert minimap2_long_splice_preset("oxford_nanopore") == "splice"
    assert minimap2_long_splice_preset("pacbio") == "splice:hq"
    assert minimap2_long_splice_preset("hifi_isoseq") == "splice:hq"

    man_p = tmp_path / "manifest_plat.tsv"
    man_p.write_text(
        "run_accession\tplatform\tlibrary_strategy\n"
        "SRR100001\tOXFORD_NANOPORE\tRNA-Seq\n"
        "SRR100002\tPACBIO_SMRT\tIso-Seq\n"
    )
    _sr, lr_l, _orgs, _str_l, l_plats = _resolve_rna_manifest_with_platforms(man_p)
    assert lr_l == ["SRR100001", "SRR100002"]
    assert l_plats["SRR100001"] == "ont"
    assert l_plats["SRR100002"] == "pacbio"

    strand_ctg = ("A" * 100) + ("C" * 50) + "GT" + ("T" * 96) + "AG" + ("G" * 100)
    g_strand = Genome(seqs={"chr1": strand_ctg})
    for mode_st, m1_flag, m2_flag, exp in (("RF", 115, 163, "RF"), ("FR", 99, 147, "FR")):
        # Note: '+' strand GT-AG intron at [150, 250) (1-based pos 121: 30M100N30M -> 120..150, intron 150..250, 250..280):
        # FR: Mate 1 (0x40) forward (flag 99: rev=0), Mate 2 (0x80) reverse (flag 147: rev=1)
        # RF: Mate 1 (0x40) reverse (flag 115: 0x1|0x2|0x10|0x20|0x40 -> Wait: 0x1+0x2+0x10+0x40 = 83!), Mate 2 (0x80) forward (0x1+0x2+0x20+0x80 = 163)
        eff_f1 = 83 if mode_st == "RF" else 99
        eff_f2 = 163 if mode_st == "RF" else 147
        sam_st = ["@HD\tVN:1.6\tSO:coordinate", f"@SQ\tSN:chr1\tLN:{len(strand_ctg)}"]
        for ri in range(15):
            sam_st.append(f"r{ri}\t{eff_f1}\tchr1\t121\t60\t30M100N30M\t=\t121\t160\t{'A' * 60}\t{'I' * 60}")
            sam_st.append(f"r{ri}\t{eff_f2}\tchr1\t121\t60\t30M100N30M\t=\t121\t-160\t{'A' * 60}\t{'I' * 60}")
        bam_st = tmp_path / f"strand_{mode_st}.bam"
        subprocess.run(["samtools", "view", "-b", "-o", str(bam_st), "-"], input=("\n".join(sam_st) + "\n").encode(), check=True)
        det_code, det_info = detect_short_read_strandedness([bam_st], g_strand, paired=True, min_obs=20)
        assert det_code == exp, f"Expected {exp}, got {det_code} ({det_info})"

    # 5e. Micro-exon minimum >=20 bp flanking intron check + Logan ka Poisson separation + honest docstrings
    too_short_flank = ("T" * 10) + "AG" + "GATGGCAAT" + "GT" + ("A" * 25)  # left intron = 12 bp < 20 bp
    assert scan_junction_gap_micro_exon(too_short_flank, "GATGGCAAT", allow_mismatches=0) is None
    assert microexons_from_junction_pairs({"chr1": [(100, 200, 5, "+"), (100, 112, 5, "+"), (121, 200, 5, "+")]}) == {}

    ka_tsv = tmp_path / "logan.ka.tsv"
    unw_tsv = tmp_path / "logan.unw.tsv"
    ka_tsv.write_text("SRR999\tchr1\t150\t250\t45\t45\t25\n")
    unw_tsv.write_text("SRR999\tchr1\t150\t250\t1\t1\t25\n")
    js_logan = JunctionStore()
    ingest_per_run_junc_tsv(js_logan, ka_tsv, g_strand, unw_path=unw_tsv)
    assert js_logan.support(("chr1", 150, 250)) == 45
    assert js_logan.poisson_support(("chr1", 150, 250)) == 1

    # Single-contig ka=45 must NOT trigger deep absent_lambda=15 penalty on an adjacent intron!
    c_two_introns = Cand("chr1", "+", ((110, 150), (250, 290), (350, 392)), {"tiberius"})
    ev_logan = EvidenceView([], [], js_logan, BinStore(g_strand.lengths), SynthParams(), genome=g_strand)
    feats_l = featurize(c_two_introns, ev_logan, g_strand)
    assert feats_l["local_lambda"] == 1
    assert feats_l["expressed"] is False

    assert "Bayesian" not in (lz_mod.__doc__ or "")
    assert "Two-Way EM" not in (gl_pkg.__doc__ or "")
    assert "frameshift DP" not in (gl_pkg.__doc__ or "")
    assert "compleasm" not in (gl_pkg.__doc__ or "")


# ----------------------------------------------------------------------------------------------
# 6. Real Structural Accuracy Test on ~18 kb Synthetic Multi-Gene Eukaryotic Contig
# ----------------------------------------------------------------------------------------------


@pytest.mark.skipif(not _have_real_geneloop_tools(), reason="Requires miniprot, hisat2, samtools, stringtie, diamond")
def test_6_end_to_end_18kb_synthetic_eukaryote_structural_accuracy(tmp_path: Path) -> None:
    """Construct ~18 kb contig with 3 truth genes (3-exon '+', 2-exon '-', 540-nt 1-exon '+') and assert Sn/Pr >= 0.90."""
    rng = random.Random(20260506)

    # Gene 1 ('+' strand, 3 exons): 240 + 300 + 270 = 810 nt (270 codons)
    g1_orf = _rand_orf_nt(rng, 810)
    g1_e1, g1_e2, g1_e3 = g1_orf[:240], g1_orf[240:540], g1_orf[540:]
    g1_i1 = _rand_intron(rng, 390)
    g1_i2 = _rand_intron(rng, 420)
    g1_seq = g1_e1 + g1_i1 + g1_e2 + g1_i2 + g1_e3

    # Gene 2 ('-' strand, 2 exons): 5' exon = 330 nt, intron = 360 nt, 3' exon = 360 nt -> 690 nt (230 codons)
    g2_orf = _rand_orf_nt(rng, 690)
    g2_5p_ex = g2_orf[:330]
    g2_3p_ex = g2_orf[330:]
    g2_intr = _rand_intron(rng, 360)
    g2_plus_seq = revcomp(g2_5p_ex + g2_intr + g2_3p_ex)

    # Gene 3 ('+' strand, short 540-nt / 180-codon single-exon gene)
    g3_orf = _rand_orf_nt(rng, 540)

    ig0 = _rand_intergenic(rng, 2200)
    ig1 = _rand_intergenic(rng, 4200)
    ig2 = _rand_intergenic(rng, 4200)
    ig3 = _rand_intergenic(rng, 4000)

    contig_seq = ig0 + g1_seq + ig1 + g2_plus_seq + ig2 + g3_orf + ig3
    assert 17_000 <= len(contig_seq) <= 19_500

    # Exact 0-based half-open truth CDS coordinates
    g1_a0 = len(ig0)
    truth_g1_cds = [
        (g1_a0, g1_a0 + 240),
        (g1_a0 + 240 + 390, g1_a0 + 240 + 390 + 300),
        (g1_a0 + 240 + 390 + 300 + 420, g1_a0 + len(g1_seq)),
    ]
    g2_a0 = g1_a0 + len(g1_seq) + len(ig1)
    # On '+' coordinates, revcomp(g2_3p_ex) comes first (360 bp), then revcomp(g2_intr) (360 bp), then revcomp(g2_5p_ex) (330 bp)
    truth_g2_cds = [
        (g2_a0, g2_a0 + 360),
        (g2_a0 + 360 + 360, g2_a0 + len(g2_plus_seq)),
    ]
    g3_a0 = g2_a0 + len(g2_plus_seq) + len(ig2)
    truth_g3_cds = [(g3_a0, g3_a0 + 540)]

    genome_fa = tmp_path / "truth_18kb.fa"
    genome_fa.write_text(f">chrSynth\n{contig_seq}\n")
    genome = Genome(genome_fa)

    assert genome.spliced("chrSynth", "+", truth_g1_cds) == g1_orf
    assert genome.spliced("chrSynth", "-", truth_g2_cds) == g2_orf
    assert genome.spliced("chrSynth", "+", truth_g3_cds) == g3_orf

    # Write ground-truth GFF3 (with realistic 50-bp 5' and 3' UTRs on exons)
    truth_models = [
        Transcript(
            tid="TRUTH1.t1",
            contig="chrSynth",
            strand="+",
            exons=[(truth_g1_cds[0][0] - 50, truth_g1_cds[0][1]), truth_g1_cds[1], (truth_g1_cds[2][0], truth_g1_cds[2][1] + 50)],
            cds=truth_g1_cds,
            gid="TRUTH1",
            source="Truth",
            biotype="protein_coding",
        ),
        Transcript(
            tid="TRUTH2.t1",
            contig="chrSynth",
            strand="-",
            exons=[(truth_g2_cds[0][0] - 50, truth_g2_cds[0][1]), (truth_g2_cds[1][0], truth_g2_cds[1][1] + 50)],
            cds=truth_g2_cds,
            gid="TRUTH2",
            source="Truth",
            biotype="protein_coding",
        ),
        Transcript(
            tid="TRUTH3.t1",
            contig="chrSynth",
            strand="+",
            exons=[(truth_g3_cds[0][0] - 50, truth_g3_cds[0][1] + 50)],
            cds=truth_g3_cds,
            gid="TRUTH3",
            source="Truth",
            biotype="protein_coding",
        ),
    ]
    truth_gff = tmp_path / "truth.gff3"
    write_gff3(truth_models, truth_gff, source="Truth")

    # Related-species homologous proteins (~93-95% AA identity)
    hom_faa = tmp_path / "homologs.faa"
    hom_faa.write_text(
        f">HOM_G1\n{_mutate_aa(rng, translate(g1_orf).rstrip('*'), 0.93)}\n"
        f">HOM_G2\n{_mutate_aa(rng, translate(g2_orf).rstrip('*'), 0.94)}\n"
        f">HOM_G3\n{_mutate_aa(rng, translate(g3_orf).rstrip('*'), 0.95)}\n"
    )

    # Simulated spliced paired-end RNA-seq reads (RF dUTP stranded to exercise strandedness auto-detection too!)
    r1_gz = tmp_path / "rnaseq_1.fastq.gz"
    r2_gz = tmp_path / "rnaseq_2.fastq.gz"
    _simulate_pe_reads_for_transcripts(
        rng,
        genome,
        [(m.contig, m.strand, m.exons) for m in truth_models],
        r1_gz,
        r2_gz,
        pairs_per_tx=140,
        read_len=85,
        frag_len=175,
        stranded="RF",
    )

    out_dir = tmp_path / "geneloop_out"
    out_dir.mkdir()
    meta = run_geneloop_galaxy(
        genome_fasta=genome_fa,
        out_gff3=out_dir / "annotation.gff3",
        out_proteins=out_dir / "proteins.faa",
        out_gtf=out_dir / "transcripts.gtf",
        out_summary=out_dir / "summary.tsv",
        out_report=out_dir / "report.html",
        state_dir=out_dir / "state",
        state_archive=out_dir / "state.tar.zst",
        proteins_fasta=hom_faa,
        clade="vertebrates",
        mode="fast_evidence",
        short_reads_1=[r1_gz],
        short_reads_2=[r2_gz],
        short_read_ids=["synth_rf"],
        max_frac_spots=1.0,
        enable_zoom=True,
        orphan_orf_scout=True,
        structural_ncrna="off",
        threads=2,
    )
    assert meta["orphan_orf_scout"] is True
    assert meta["homology_proteins_count"] == 3

    truth_loaded = [m for m in read_models(truth_gff, fmt="gff3") if m.cds]
    pred_loaded = [m for m in read_models(out_dir / "annotation.gff3", fmt="gff3") if m.cds]
    assert len(pred_loaded) == 3, f"Expected 3 coding genes, got {len(pred_loaded)}: {[m.cds for m in pred_loaded]}"

    # 1. Exact CDS segment sensitivity & precision
    truth_cds_segs = {(m.contig, m.strand, a, b) for m in truth_loaded for a, b in m.cds}
    pred_cds_segs = {(m.contig, m.strand, a, b) for m in pred_loaded for a, b in m.cds}
    cds_tp = len(truth_cds_segs & pred_cds_segs)
    cds_sn = cds_tp / len(truth_cds_segs)
    cds_pr = cds_tp / len(pred_cds_segs)
    assert cds_sn >= 0.90, f"CDS sensitivity {cds_sn:.3f} < 0.90 (truth={truth_cds_segs}, pred={pred_cds_segs})"
    assert cds_pr >= 0.90, f"CDS precision {cds_pr:.3f} < 0.90 (truth={truth_cds_segs}, pred={pred_cds_segs})"

    # 2. Exon sensitivity & precision (exact splice junctions, <=75 bp tolerance on outer 5'/3' transcription ends)
    def _exon_matches(
        p_ctg: str, p_st: str, pa: int, pb: int, is_left_outer: bool, is_right_outer: bool,
        t_ctg: str, t_st: str, ta: int, tb: int,
    ) -> bool:
        if p_ctg != t_ctg or p_st != t_st:
            return False
        tol_l = 75 if is_left_outer else 0
        tol_r = 75 if is_right_outer else 0
        return abs(pa - ta) <= tol_l and abs(pb - tb) <= tol_r

    truth_ex_list = [
        (m.contig, m.strand, ea, eb, i == 0, i == len(m.exons) - 1)
        for m in truth_loaded
        for i, (ea, eb) in enumerate(sorted(m.exons))
    ]
    pred_ex_list = [
        (m.contig, m.strand, ea, eb, i == 0, i == len(m.exons) - 1)
        for m in pred_loaded
        for i, (ea, eb) in enumerate(sorted(m.exons))
    ]
    matched_truth = sum(
        1
        for tc, tst, ta, tb, tl, tr in truth_ex_list
        if any(_exon_matches(pc, pst, pa, pb, pl and tl, pr and tr, tc, tst, ta, tb) for pc, pst, pa, pb, pl, pr in pred_ex_list)
    )
    matched_pred = sum(
        1
        for pc, pst, pa, pb, pl, pr in pred_ex_list
        if any(_exon_matches(pc, pst, pa, pb, pl and tl, pr and tr, tc, tst, ta, tb) for tc, tst, ta, tb, tl, tr in truth_ex_list)
    )
    exon_sn = matched_truth / len(truth_ex_list)
    exon_pr = matched_pred / len(pred_ex_list)
    assert exon_sn >= 0.90, f"Exon sensitivity {exon_sn:.3f} < 0.90 (pred={[m.exons for m in pred_loaded]})"
    assert exon_pr >= 0.90, f"Exon precision {exon_pr:.3f} < 0.90 (pred={[m.exons for m in pred_loaded]})"

    # 3. Verify GTF2.2 round-trip reproduces exact CDS structures (including split/merged stop_codon)
    gtf_loaded = [m for m in read_models(out_dir / "transcripts.gtf", fmt="gtf") if m.cds]
    assert {(m.contig, m.strand, tuple(m.cds)) for m in gtf_loaded} == {
        (m.contig, m.strand, tuple(m.cds)) for m in pred_loaded
    }


# ----------------------------------------------------------------------------------------------
# 9. Round-2 Audit Fixes: >150 bp Val/Ala 3' Extension, Phase-0/1/2 Intron Guards & O(1) Cache
# ----------------------------------------------------------------------------------------------


def test_9_r2_val_ala_extension_phase012_introns_and_junction_cache(tmp_path: Path) -> None:
    import time
    from focaloop.geneloop.sequtil import _junc_has_3p_donor, _junc_has_5p_acceptor

    rng = random.Random(20261201)
    flank_l = _rand_intergenic(rng, 300)
    flank_r = _rand_intergenic(rng, 300)

    # 9A. Single-exon / terminal-exon ORF with repeated Val/Ala codons (GTA, GTG, GCA, GCG):
    #     - Short overhang <= 90 bp (75 bp, unaligned_3p_aa=25) extends cleanly across Val/Ala codons to true stop TAA!
    #     - Unbounded > 90 bp overhang (183 bp, unaligned_3p_aa=61) is NOT fabricated from downstream genomic DNA and is marked 3'_partial!
    core_nt = "ATG" + ("CAGCGTGAC" * 25)  # 228 bp aligned core
    val_ala_short = ("GTAGTGGCAGCG" * 6) + "TAA"  # 75 bp (<= 90 bp!) full of GTA/GTG/GCA/GCG before true stop TAA
    seq_9a = flank_l + core_nt + val_ala_short + flank_r
    fa_9a = tmp_path / "val_ala.fa"
    fa_9a.write_text(f">chrV\n{seq_9a}\n")
    g_9a = Genome(fa_9a)

    chain_s = len(flank_l)
    chain_e = chain_s + len(core_nt)
    true_e = chain_e + len(val_ala_short)
    repaired_va = repair_orf(g_9a, "chrV", "+", [(chain_s, chain_e)], max_ext=90)
    assert repaired_va == [(chain_s, true_e)], (
        f"Expected <=90-bp 3' extension across Val/Ala codons to {true_e}, got {repaired_va}"
    )

    hit_va = ProteinHit(
        contig="chrV",
        strand="+",
        cds=((chain_s, chain_e),),
        score=520.0,
        identity=0.88,
        positive=0.92,
        coverage=0.88,
        target="VAL_ALA_PROT",
        frameshift=0,
        stop_codon=0,
        unaligned_5p_aa=0,
        unaligned_3p_aa=25,
    )
    loci_va = partition_loci([], [hit_va], g_9a)
    res_va = synthesize(g_9a, [], [hit_va], loci_va, zoom=False, params=SynthParams(strict_retrocopy_scan=False))
    models_va = [m for m in res_va.models if m.cds]
    assert len(models_va) == 1 and models_va[0].cds == [(chain_s, true_e)] and models_va[0].attrs.get("3'_partial") != "true"

    val_ala_long = ("GTAGTGGCAGCG" * 15) + "TAA"  # 183 bp (> 90 bp cap!)
    fa_9a_long = tmp_path / "val_ala_long.fa"
    fa_9a_long.write_text(f">chrVL\n{flank_l + core_nt + val_ala_long + flank_r}\n")
    g_9a_long = Genome(fa_9a_long)
    assert repair_orf(g_9a_long, "chrVL", "+", [(chain_s, chain_e)], max_ext=300) is None
    hit_va_long = ProteinHit(
        contig="chrVL",
        strand="+",
        cds=((chain_s, chain_e),),
        score=520.0,
        identity=0.88,
        positive=0.92,
        coverage=0.78,
        target="VAL_ALA_LONG_PROT",
        frameshift=0,
        stop_codon=0,
        unaligned_5p_aa=0,
        unaligned_3p_aa=61,
    )
    loci_vl = partition_loci([], [hit_va_long], g_9a_long)
    res_vl = synthesize(g_9a_long, [], [hit_va_long], loci_vl, zoom=False, params=SynthParams(strict_retrocopy_scan=False))
    models_vl = [m for m in res_vl.models if m.cds]
    assert len(models_vl) == 1 and models_vl[0].attrs.get("3'_partial") == "true" and models_vl[0].cds == [(chain_s, chain_e)]

    # 9B. Phase-0, Phase-1, and Phase-2 introns with empirical RNA junction support MUST NOT extend into the intron
    for phase in (0, 1, 2):
        # 3' donor test on '+' strand: exon ends at chain_end + phase, followed by canonical GT...AG intron containing an in-frame TAA
        ex_prefix = "ATG" + ("GACTAC" * 30)  # 183 bp (multiple of 3)
        overhang = "C" * phase
        # Craft intronic sequence starting with GT that would have an in-frame TAA 15 bp inside the intron if leaked!
        pad_to_frame = (3 - phase) % 3
        intron_leak_trap = "GT" + ("A" * max(0, pad_to_frame - 2 if pad_to_frame >= 2 else pad_to_frame + 1))
        while (phase + len(intron_leak_trap)) % 3 != 0:
            intron_leak_trap += "A"
        intron_seq = intron_leak_trap + "CTTCAG" + "TAA" + ("C" * 90) + "CAG"
        ex2_dummy = "GGG" * 30 + "TGA"
        ctg_s = flank_l + ex_prefix + overhang + intron_seq + ex2_dummy + flank_r
        p_fa = tmp_path / f"phase3p_{phase}.fa"
        p_fa.write_text(f">chrP\n{ctg_s}\n")
        g_p = Genome(p_fa)

        c_s = len(flank_l)
        c_e = c_s + len(ex_prefix)  # aligned block stops `phase` bp before true splice donor!
        donor_pos = c_e + phase
        acc_pos = donor_pos + len(intron_seq)
        js = JunctionStore()
        j_tsv = tmp_path / f"j3_{phase}.tsv"
        j_tsv.write_text(f"chrP\t{donor_pos}\t{acc_pos}\t12\t12\t20\n")
        js.ingest_tsv("r1", j_tsv, g_p)

        rep_3p = repair_orf(g_p, "chrP", "+", [(c_s, c_e)], max_ext=120, junctions=js)
        assert rep_3p is None, f"Phase-{phase} 3' splice donor leaked into intron: {rep_3p}"

        # 5' acceptor test on '+' strand: exon starts at chain_start - phase, preceded by canonical GT...AG intron with in-frame ATG!
        lead_overhang = "G" * phase
        ex_body = ("CCTGAC" * 30) + "TAA"  # 183 bp lacking ATG at 5' end
        # Place an in-frame ATG inside the intron right upstream of AG so leaking across the acceptor would find ATG!
        ag_tail = "TTTTCTTTCTTTCAG"  # 15 bp ending in AG
        rem_up = (len(ag_tail) + phase) % 3
        filler_up = "C" * ((3 - rem_up) % 3)
        intron_5p = "GTAAGT" + ("T" * 60) + "ATG" + "GACGAC" + filler_up + ag_tail
        ctg_5s = flank_l + "ATG" + ("CCC" * 20) + intron_5p + lead_overhang + ex_body + flank_r
        p5_fa = tmp_path / f"phase5p_{phase}.fa"
        p5_fa.write_text(f">chrQ\n{ctg_5s}\n")
        g_q = Genome(p5_fa)

        int5_s = len(flank_l) + 63
        int5_e = int5_s + len(intron_5p)  # true 5' splice acceptor coordinate!
        blk_s = int5_e + phase  # aligned block starts `phase` bp downstream of acceptor
        blk_e = blk_s + len(ex_body)
        js5 = JunctionStore()
        j5_tsv = tmp_path / f"j5_{phase}.tsv"
        j5_tsv.write_text(f"chrQ\t{int5_s}\t{int5_e}\t15\t15\t25\n")
        js5.ingest_tsv("r1", j5_tsv, g_q)

        rep_5p = repair_orf(g_q, "chrQ", "+", [(blk_s, blk_e)], max_ext=120, junctions=js5)
        assert rep_5p is None, f"Phase-{phase} 5' splice acceptor leaked into intron: {rep_5p}"

    # 9C. Pre-cached O(1) junction lookup benchmark: 2,000 junctions x 20,000 queries must run in < 0.25s
    big_seq = "A" * 60000
    big_fa = tmp_path / "big_junc.fa"
    big_fa.write_text(f">chrJ\n{big_seq}\n")
    # Plant canonical GT...AG dinucleotides at 2,000 intervals
    arr_b = list(big_seq)
    j_rows = []
    for k in range(2000):
        ja = 100 + k * 25
        jb = ja + 12
        arr_b[ja : ja + 2] = ["G", "T"]
        arr_b[jb - 2 : jb] = ["A", "G"]
        j_rows.append(f"chrJ\t{ja}\t{jb}\t5\t5\t15")
    big_fa.write_text(f">chrJ\n{''.join(arr_b)}\n")
    g_big = Genome(big_fa)
    js_big = JunctionStore()
    j_big_tsv = tmp_path / "big_j.tsv"
    j_big_tsv.write_text("\n".join(j_rows) + "\n")
    js_big.ingest_tsv("runJ", j_big_tsv, g_big)
    # Warm cache once, then time 10,000 lookups
    assert _junc_has_3p_donor(js_big, "chrJ", "+", 100) is True
    t0 = time.perf_counter()
    hits_cnt = 0
    for q in range(10000):
        if _junc_has_3p_donor(js_big, "chrJ", "+", 100 + (q % 2500) * 25):
            hits_cnt += 1
        if _junc_has_5p_acceptor(js_big, "chrJ", "+", 112 + (q % 2500) * 25):
            hits_cnt += 1
    dt = time.perf_counter() - t0
    assert hits_cnt > 0 and dt < 0.25, f"Junction splice cache regression: 20k queries took {dt:.3f}s"


# ----------------------------------------------------------------------------------------------
# 10. Round-2 Audit Fixes: fast_evidence Zoom Windows, Symmetric >=2-Intron Retrocopy Filter,
#     --orphan-orf-scout Seeding & Tool Version Capture
# ----------------------------------------------------------------------------------------------


def test_10_r2_fast_evidence_windows_retrocopy_orphan_scout_and_versions(tmp_path: Path) -> None:
    from focaloop.geneloop.engine import GateRun, LoopParams
    from focaloop.geneloop.synthesis import parent_intron_counts
    from focaloop.runners_geneloop import _extract_tool_version_from_text

    # 10A. Tool version extraction on cmsearch -h and tRNAscan-SE -h multi-line banners
    cm_banner = (
        "# cmsearch :: search CM(s) against a sequence database\n"
        "# INFERNAL 1.1.5 (Sep 2023)\n"
        "# Copyright (C) 2023 Howard Hughes Medical Institute.\n"
        "Usage: cmsearch [options] <cmfile> <seqdb>\n"
    )
    trna_banner = (
        "\ntRNAscan-SE 2.0.12 (Nov 2022)\n"
        "Copyright (C) 2022 Patricia Chan and Todd Lowe\n"
        "Usage: tRNAscan-SE [options] <fasta file(s)>\n"
    )
    assert _extract_tool_version_from_text(cm_banner) == "1.1.5"
    assert _extract_tool_version_from_text(trna_banner) == "2.0.12"

    # 10B. _load_seed_zoom_windows returns [] whenever _skip_tiberius=True or seed_mode=='fast_evidence'
    rng = random.Random(20261202)
    g_fa = tmp_path / "fe_win.fa"
    g_fa.write_text(f">chrF\n{_rand_intergenic(rng, 4000)}\n")
    prot_fa = tmp_path / "empty_prot.fa"
    prot_fa.write_text(">p1\n" + "M" + "ACDEFGHIKLMNPQRSTVWY" * 5 + "\n")
    gate_cfg = {
        "species": "test_fe",
        "fasta_path": str(g_fa),
        "proteins_path": str(prot_fa),
        "short_runs": [],
        "long_runs": [],
    }
    gr = GateRun("test_fe", root=tmp_path / "gr_fe", loop=LoopParams(cpu_focaloop_tiberius=False), gate=gate_cfg)
    gr._skip_tiberius = True
    assert gr._load_seed_zoom_windows(set()) == []

    # 10C. Shared-target retrocopy filter requires >=2 parent introns and symmetric single-exon partner counting
    assert (
        classify_single_exon_candidate(
            SingleExonCandidate(
                candidate_id="c_1intron_parent",
                orf_length_nt=480,
                has_internal_stop_or_frameshift=False,
                parent_multi_exon_intron_count=1,
                unique_kmer_rna_tpm=0.0,
                has_3prime_genomic_polya_tract=False,
                tiberius_coding_prob=None,
                miniprot_identity=0.82,
                miniprot_coverage=0.95,
                tiberius_evaluated=False,
            )
        )
        == "functional_single_exon_gene"
    )
    orf1 = _rand_orf_nt(rng, 600)
    orf2 = _rand_orf_nt(rng, 600)
    ex_a, ex_b, ex_c = orf1[:200], orf1[200:400], orf1[400:]
    int_a, int_b = _rand_intron(rng, 90), _rand_intron(rng, 90)
    fam_seq = (
        _rand_intergenic(rng, 200)
        + orf1
        + _rand_intergenic(rng, 200)
        + orf2
        + _rand_intergenic(rng, 200)
        + ex_a
        + int_a
        + ex_b
        + int_b
        + ex_c
        + _rand_intergenic(rng, 200)
    )
    fam_fa = tmp_path / "fam_sym.fa"
    fam_fa.write_text(f">chrS\n{fam_seq}\n")
    g_fam = Genome(fam_fa)
    s1_pos = (200, 800)
    s2_pos = (1000, 1600)
    m_cds = ((1800, 2000), (2090, 2290), (2380, 2580))
    h_s1 = ProteinHit("chrS", "+", (s1_pos,), 600.0, 0.85, 0.90, 0.95, "SHARED_FAM", 0, 0)
    h_s2 = ProteinHit("chrS", "+", (s2_pos,), 590.0, 0.84, 0.89, 0.95, "SHARED_FAM", 0, 0)
    h_m2 = ProteinHit("chrS", "+", m_cds, 610.0, 0.86, 0.91, 0.95, "SHARED_FAM", 0, 0)
    c_s1 = Cand("chrS", "+", (s1_pos,), {"miniprot"}, hit=h_s1)
    c_s2 = Cand("chrS", "+", (s2_pos,), {"miniprot"}, hit=h_s2)
    c_m2 = Cand("chrS", "+", m_cds, {"miniprot"}, hit=h_m2)
    # 2 non-overlapping single-exon family members vs 1 two-intron member: f['multi']=1 <= f['single']=1 -> NOT retrocopy!
    p_counts_sym, _, _ = parent_intron_counts([c_s1, c_s2], [c_m2], g_fam, tmp_path / "diam_sym", threads=1, strict=False)
    assert p_counts_sym.get(0, 0) == 0 and p_counts_sym.get(1, 0) == 0
    # 1 single-exon copy vs 1 two-intron parent with high identity and matching length -> parent intron count == 2!
    p_counts_retro, _, _ = parent_intron_counts([c_s1], [c_m2], g_fam, tmp_path / "diam_retro", threads=1, strict=False)
    assert p_counts_retro.get(0, 0) == 2

    # 10D. --orphan-orf-scout in fast_evidence mode rescues a genuine intergenic high-coding-score low-copy orphan ORF
    if not _have_real_geneloop_tools():
        pytest.skip("Real external GeneLoop tools not installed")
    euk_codons = (
        "GCT", "GCC", "GAG", "GAC", "ATC", "CTG", "AAG", "GTG", "TTC", "GGC",
        "AAC", "CAG", "CGC", "TCA", "TTA", "CTA", "GTG", "GAC", "AAG", "ATC",
    )
    orphan_nt = "ATG" + "".join(rng.choice(euk_codons) for _ in range(258)) + "TAA"  # 780 bp (260 aa) coding-periodic ORF
    known_nt = _rand_orf_nt(rng, 540)
    ig_mid = _rand_intergenic(rng, 1491) + "TAATAGTGA"  # 1,500 bp ending with 3-frame stops right before orphan_nt
    sc_seq = _rand_intergenic(rng, 800) + known_nt + ig_mid + orphan_nt + "TAATAGTGA" + _rand_intergenic(rng, 791)
    sc_fa = tmp_path / "scout_genome.fa"
    sc_fa.write_text(f">chrO\n{sc_seq}\n")
    known_aa = translate(known_nt).rstrip("*")
    sc_prot = tmp_path / "known_only.faa"
    sc_prot.write_text(f">KNOWN_G1\n{known_aa}\n")

    out_with = tmp_path / "with_scout"
    out_without = tmp_path / "without_scout"
    out_with.mkdir()
    out_without.mkdir()
    for odir, flag in ((out_without, False), (out_with, True)):
        run_geneloop_galaxy(
            genome_fasta=sc_fa,
            out_gff3=odir / "ann.gff3",
            out_proteins=odir / "prot.faa",
            out_gtf=odir / "tx.gtf",
            out_summary=odir / "sum.tsv",
            out_report=odir / "rep.html",
            state_dir=odir / "state",
            proteins_fasta=sc_prot,
            clade="vertebrates",
            mode="fast_evidence",
            enable_zoom=True,
            orphan_orf_scout=flag,
            structural_ncrna="off",
            threads=2,
        )
    models_no = [m for m in read_models(out_without / "ann.gff3", fmt="gff3") if m.cds]
    models_yes = [m for m in read_models(out_with / "ann.gff3", fmt="gff3") if m.cds]
    assert len(models_no) == 1, f"Expected only homology-backed gene without --orphan-orf-scout, got {models_no}"
    orphan_s = 800 + len(known_nt) + 1500
    orphan_e = orphan_s + len(orphan_nt)
    assert any(m.cds == [(orphan_s, orphan_e)] for m in models_yes), (
        f"--orphan-orf-scout failed to emit intergenic orphan ORF {(orphan_s, orphan_e)}: {[m.cds for m in models_yes]}"
    )


# ----------------------------------------------------------------------------------------------
# 11. Round-3 Audit Fixes: Intronic C-Terminus Guard & 3'_partial, Fungal Spurious Intron
#     Suppression & Neighbor-UTR Guard, and High-GC Random DNA Orphan ORF Scout Precision
# ----------------------------------------------------------------------------------------------


def test_11_r3_intronic_cterm_fungi_spurious_introns_and_gc_orf_scout(tmp_path: Path) -> None:
    from focaloop.geneloop.engine import GateRun, LoopParams

    rng = random.Random(20261203)
    flank_l = _rand_intergenic(rng, 400)
    flank_r = _rand_intergenic(rng, 400)

    # 11A. Missing-terminal-exon chains followed by canonical (GTAAGT) or fungal (GTATGT) 5' splice donors
    #      MUST NOT walk into downstream intronic DNA even when RNA junctions exist elsewhere on the contig,
    #      and MUST emit 3'_partial=true!
    for donor_hex in ("GTAAGT", "GTATGT"):
        ex1 = "ATG" + ("GCTGAC" * 35)  # 213 bp exon 1
        int1 = "GTAAGT" + ("C" * 78) + "CAG"  # 87 bp intron 1
        ex2 = "GACTAC" * 35  # 210 bp exon 2 lacking stop (missing terminal exon 3!)
        # Downstream intron starts right at ex2 end with `donor_hex` and an in-frame TAA 18 bp inside the intron!
        int2_trap = donor_hex + "CCTCCTCCTCCT" + "TAA" + ("T" * 60) + "TACTAAC" + ("T" * 18) + "CAG"
        distant_junc_pad = ("A" * 200) + "GTAAGT" + ("T" * 70) + "CAG" + flank_r
        ctg_seq = flank_l + ex1 + int1 + ex2 + int2_trap + distant_junc_pad

        fa_p = tmp_path / f"miss_term_{donor_hex}.fa"
        fa_p.write_text(f">chrMT\n{ctg_seq}\n")
        g_mt = Genome(fa_p)

        e1_s = len(flank_l)
        e1_e = e1_s + len(ex1)
        e2_s = e1_e + len(int1)
        e2_e = e2_s + len(ex2)
        # Unrelated RNA junction 200 bp downstream on the same contig (previously disabled sequence-motif guard!)
        dist_ja = e2_e + len(int2_trap) + 200
        dist_jb = dist_ja + 76
        js_mt = JunctionStore()
        j_mt_tsv = tmp_path / f"j_mt_{donor_hex}.tsv"
        j_mt_tsv.write_text(f"chrMT\t{dist_ja}\t{dist_jb}\t20\t20\t30\n")
        js_mt.ingest_tsv("r_mt", j_mt_tsv, g_mt)

        # Even with u3=14 (<= 30 aa), neither repair_orf nor synthesize may cross donor_hex into int2_trap!
        assert repair_orf(g_mt, "chrMT", "+", [(e1_s, e1_e), (e2_s, e2_e)], max_ext=90, junctions=js_mt) is None
        assert repair_orf(g_mt, "chrMT", "+", [(e1_s, e2_e)], max_ext=90, junctions=js_mt) is None

        hit_mt = ProteinHit(
            contig="chrMT",
            strand="+",
            cds=((e1_s, e1_e), (e2_s, e2_e)),
            score=640.0,
            identity=0.91,
            positive=0.95,
            coverage=0.90,
            target=f"MT_{donor_hex}",
            frameshift=0,
            stop_codon=0,
            unaligned_5p_aa=0,
            unaligned_3p_aa=14,
        )
        loci_mt = partition_loci([], [hit_mt], g_mt)
        res_mt = synthesize(
            g_mt, [], [hit_mt], loci_mt, junctions=js_mt, zoom=False,
            params=SynthParams(strict_retrocopy_scan=False),
        )
        m_mt = [m for m in res_mt.models if m.cds]
        assert len(m_mt) == 1
        assert m_mt[0].attrs.get("3'_partial") == "true", f"Missing-terminal-exon chain ({donor_hex}) was falsely marked complete: {m_mt[0]}"
        assert m_mt[0].cds[-1][1] == e2_e, f"CDS leaked past splice donor {donor_hex} into intron: {m_mt[0].cds}"

        gff_mt = tmp_path / f"mt_{donor_hex}.gff3"
        write_gff3(m_mt, gff_mt)
        gff_txt = gff_mt.read_text()
        assert "3'_partial=true" in gff_txt

    # 11B. Fungal `clade="fungi"` spurious intron collapse & filtering + neighbor-overlapping UTR rejection
    # Gene 1: 540 bp intact single-exon ORF split by a spurious 36 bp frame-preserving non-consensus miniprot gap
    y_orf1 = "ATG" + ("GCTGACGTC" * 59) + "TAA"  # 534 bp intact ORF (0 internal stops)
    assert "*" not in translate(y_orf1)[:-1]
    # Ensure gap [210:246] starts with non-donor 'GC' so it is a spurious micro-gap artifact
    y_orf1 = y_orf1[:210] + ("GCCGACGTC" * 4) + y_orf1[246:]
    assert "*" not in translate(y_orf1)[:-1]

    # Gene 2: Genuine yeast 2-exon gene with canonical GTATGT ... TACTAAC ... TAG intron
    y_ex2a = "ATG" + ("CAGGACTAC" * 20)  # 183 bp
    y_int_true = "GTATGT" + ("T" * 24) + "TAATAGTGA" + ("T" * 18) + "TACTAAC" + ("T" * 18) + "TAG"  # 81 bp with 3-frame stops
    y_ex2b = ("GACGCTTAC" * 30) + "TAA"  # 273 bp

    # Gene 3 + Neighbor Gene 4 (400 bp downstream): test chimeric spliced 3' UTR spanning into Gene 4
    y_orf3 = "ATG" + ("AAGGCTGAC" * 45) + "TAA"  # 408 bp
    y_orf4 = "ATG" + ("TTCGACGGC" * 45) + "TAA"  # 408 bp

    pad = _rand_intergenic(rng, 500)
    yeast_parts = [pad, y_orf1, pad, y_ex2a, y_int_true, y_ex2b, pad, y_orf3, pad, y_orf4, pad]
    yeast_seq = "".join(yeast_parts)
    fa_y = tmp_path / "yeast_r3.fa"
    fa_y.write_text(f">chrY\n{yeast_seq}\n")
    g_y = Genome(fa_y)

    g1_s = len(pad)
    g1_e = g1_s + len(y_orf1)
    g2_e1s = g1_e + len(pad)
    g2_e1e = g2_e1s + len(y_ex2a)
    g2_e2s = g2_e1e + len(y_int_true)
    g2_e2e = g2_e2s + len(y_ex2b)
    g3_s = g2_e2e + len(pad)
    g3_e = g3_s + len(y_orf3)
    g4_s = g3_e + len(pad)
    g4_e = g4_s + len(y_orf4)

    hit_y1_split = ProteinHit(
        "chrY", "+", ((g1_s, g1_s + 210), (g1_s + 246, g1_e)),
        580.0, 0.86, 0.90, 0.96, "Y_SPURIOUS_GAP", 0, 0,
    )
    hit_y2_true = ProteinHit(
        "chrY", "+", ((g2_e1s, g2_e1e), (g2_e2s, g2_e2e)),
        610.0, 0.90, 0.94, 0.98, "Y_TRUE_INTRON", 0, 0,
    )
    hit_y3 = ProteinHit("chrY", "+", ((g3_s, g3_e),), 540.0, 0.92, 0.95, 0.99, "Y_GENE3", 0, 0)
    hit_y4 = ProteinHit("chrY", "+", ((g4_s, g4_e),), 540.0, 0.92, 0.95, 0.99, "Y_NEIGHBOR4", 0, 0)

    # Chimeric long-read transcript covering Y_GENE3 CDS + non-canonical UTR splice jumping into Y_NEIGHBOR4!
    chim_tx = Transcript(
        tid="chim_utr_tx", contig="chrY", strand="+",
        exons=[(g3_s - 40, g3_e + 20), (g4_s + 30, g4_s + 250)],
        cds=[], gid="chim_g", source="stringtie", attrs={"tpm": "12.0"},
    )
    hits_y = [hit_y1_split, hit_y2_true, hit_y3, hit_y4]
    loci_y = partition_loci([chim_tx], hits_y, g_y)
    res_y = synthesize(
        g_y, [chim_tx], hits_y, loci_y, zoom=False,
        params=SynthParams(clade="fungi", strict_retrocopy_scan=False),
    )
    by_cds_start = {m.cds[0][0]: m for m in res_y.models if m.cds}
    assert by_cds_start[g1_s].cds == [(g1_s, g1_e)], (
        f"Fungal frame-preserving gap-intron failed to collapse into intact single-exon ORF: {by_cds_start[g1_s].cds}"
    )
    assert by_cds_start[g2_e1s].cds == [(g2_e1s, g2_e1e), (g2_e2s, g2_e2e)], (
        f"Genuine GTATGT...TACTAAC...TAG yeast intron was wrongly dropped: {by_cds_start[g2_e1s].cds}"
    )
    m_g3 = by_cds_start[g3_s]
    assert all(ex_e <= g4_s for _, ex_e in m_g3.exons), (
        f"Chimeric neighbor-overlapping 3' UTR leaked into downstream gene Y_NEIGHBOR4: {m_g3.exons}"
    )

    # 11C. Random high-GC (GC=0.65) intergenic sequence emits ZERO false-positive ORF_SCOUT genes,
    #      and real ORF_SCOUT candidates never leak into tiberius_standalone.gff3
    if _have_real_geneloop_tools():
        gc65_alphabet = ("G", "C") * 13 + ("A", "T") * 7  # exact 65% GC
        gc65_seq = "".join(rng.choice(gc65_alphabet) for _ in range(120_000))
        gc_fa = tmp_path / "rand_gc65.fa"
        gc_fa.write_text(f">chrGC65\n{gc65_seq}\n")
        dummy_prot = tmp_path / "dummy.faa"
        dummy_prot.write_text(">P0\n" + ("M" + "ACDEFGHIKLMNPQRSTVWY" * 6) + "\n")
        gc_out = tmp_path / "gc65_out"
        gc_out.mkdir()
        run_geneloop_galaxy(
            genome_fasta=gc_fa,
            out_gff3=gc_out / "ann.gff3",
            out_proteins=gc_out / "prot.faa",
            out_gtf=gc_out / "tx.gtf",
            out_summary=gc_out / "sum.tsv",
            out_report=gc_out / "rep.html",
            state_dir=gc_out / "state",
            proteins_fasta=dummy_prot,
            clade="vertebrates",
            mode="fast_evidence",
            enable_zoom=True,
            orphan_orf_scout=True,
            structural_ncrna="off",
            threads=2,
        )
        gc_models = [m for m in read_models(gc_out / "ann.gff3", fmt="gff3") if m.cds]
        assert gc_models == [], f"Random GC=0.65 intergenic DNA produced false-positive ORF_SCOUT models: {gc_models}"

        tib_stand = tmp_path / "with_scout" / "state" / "tiberius_standalone.gff3"
        if tib_stand.exists():
            assert "ORF_SCOUT" not in tib_stand.read_text()
