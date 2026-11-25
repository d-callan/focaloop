"""Unit and integration tests for `focaloop.assemblyloop.chrom_align` (`chrom-align` and `assemblyloop` ref comparison)."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import random
import shutil

import pytest

from focaloop.archive import unpack_state
from focaloop.assemblyloop.chrom_align import CHROM_ALIGN_COLUMNS, run_chrom_to_chrom_alignability
from focaloop.cli import main as cli_main


def _rand_dna(rng: random.Random, length: int) -> str:
    return "".join(rng.choices("ACGT", k=length))


def _revcomp(seq: str) -> str:
    tr = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")
    return seq.translate(tr)[::-1]


def _mutate_with_indels(seq: str, rng: random.Random, snp_step: int = 500, indel_pos: int = 12_000, indel_len: int = 25) -> str:
    arr = list(seq)
    for pos in range(snp_step, len(arr) - 100, snp_step):
        orig = arr[pos]
        arr[pos] = "C" if orig != "C" else "G"
    mutated = "".join(arr)
    if 0 < indel_pos < len(mutated) - indel_len:
        ins = "A" * indel_len
        mutated = mutated[:indel_pos] + ins + mutated[indel_pos:]
    return mutated


def test_chrom_align_fastga_and_minimap2_tiers_inversions_and_svg(tmp_path: Path) -> None:
    rng = random.Random(202605)
    chr1 = _rand_dna(rng, 60_000)
    chr2 = _rand_dna(rng, 60_000)
    chr3 = _rand_dna(rng, 60_000)
    chr4 = _rand_dna(rng, 60_000)
    tiny_unplaced = _rand_dna(rng, 4_000)

    ref_fa = tmp_path / "ref.fasta"
    ref_fa.write_text(
        f">chr1\n{chr1}\n>chr2\n{chr2}\n>chr3\n{chr3}\n>chr4\n{chr4}\n>unplaced_1\n{tiny_unplaced}\n",
        encoding="utf-8",
    )

    # scaf_1: 1:1 complete reverse-complement of chr1 with known SNPs + 1 multi-bp insertion (gap-compressed > BLAST)
    scaf_1 = _revcomp(_mutate_with_indels(chr1, rng, snp_step=1000, indel_pos=20_000, indel_len=40))
    # scaf_2: chromosome_scale on chr2 (90% of chr2) with an internal 14 kb inversion
    chr2_90 = chr2[:54_000]
    scaf_2 = chr2_90[:18_000] + _revcomp(chr2_90[18_000:32_000]) + chr2_90[32_000:]
    # scaf_3a + scaf_3b: multi_scaffold covering 92% of chr3 across two separate unoriented scaffolds
    scaf_3a = chr3[:28_000]
    scaf_3b = _revcomp(chr3[30_000:57_200])
    # scaf_4: partial coverage (45%) of chr4
    scaf_4 = chr4[:27_000]

    # Stage as a Galaxy `.dat` gzipped file to verify extensionless magic-byte staging
    asm_dat = tmp_path / "dataset_1001.dat"
    with gzip.open(asm_dat, "wt", encoding="utf-8") as gz:
        gz.write(
            f">scaf_1\n{scaf_1}\n>scaf_2\n{scaf_2}\n>scaf_3a\n{scaf_3a}\n>scaf_3b\n{scaf_3b}\n>scaf_4\n{scaf_4}\n"
        )

    ref_dat = tmp_path / "dataset_1002.dat"
    shutil.copy2(ref_fa, ref_dat)

    for requested_aligner in ("auto", "minimap2"):
        out_tsv = tmp_path / f"align_{requested_aligner}.tsv"
        out_json = tmp_path / f"align_{requested_aligner}.json"
        out_svg = tmp_path / f"align_{requested_aligner}.svg"

        res = run_chrom_to_chrom_alignability(
            asm_fasta=asm_dat,
            ref_fasta=ref_dat,
            out_tsv=out_tsv,
            out_json=out_json,
            out_svg=out_svg,
            aligner=requested_aligner,
            threads=4,
            min_ref_chr_bp=0,
            sample_label="synth_asm",
            ref_label="synth_ref",
        )

        # Auto min_ref_chr_bp selects 50_000 because total ref < 50 Mb, filtering out 4 kb unplaced_1
        assert res["min_ref_chr_bp"] == 50_000
        assert res["n_ref_chroms"] == 4
        assert out_tsv.is_file() and out_json.is_file() and out_svg.is_file()

        rows = list(csv.DictReader(out_tsv.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
        assert tuple(rows[0].keys()) == CHROM_ALIGN_COLUMNS
        by_chr = {r["ref_chrom"]: r for r in rows}
        assert set(by_chr) == {"chr1", "chr2", "chr3", "chr4"}

        # chr1: 1to1_complete on `-` strand, collinearity ~ 1.0, gap_compressed_identity > blast_identity
        r1 = by_chr["chr1"]
        assert r1["reliability_tier"] == "1to1_complete"
        assert r1["primary_asm_scaffold"] == "scaf_1"
        assert r1["dominant_strand"] == "-"
        assert float(r1["collinearity_spearman_rho"]) > 0.98
        assert float(r1["gap_compressed_identity_pct"]) > float(r1["blast_identity_pct"])
        assert int(r1["inversions_ge10kb"]) == 0

        # chr2: chromosome_scale (90%) with 1 intra-scaffold inversion >= 10 kb
        r2 = by_chr["chr2"]
        assert r2["reliability_tier"] == "chromosome_scale"
        assert int(r2["inversions_ge10kb"]) == 1
        assert int(r2["inverted_bp"]) >= 12_000

        # chr3: multi_scaffold (>=85% total across scaf_3a + scaf_3b, zero false intra-scaffold inversions)
        r3 = by_chr["chr3"]
        assert r3["reliability_tier"] == "multi_scaffold"
        assert int(r3["scaffolds_ge5pct"]) == 2
        assert int(r3["inversions_ge10kb"]) == 0

        # chr4: partial (45%)
        r4 = by_chr["chr4"]
        assert r4["reliability_tier"] == "partial"

        assert res["empirical_alignment_qv"] > 20.0
        assert res["nga50_bp"] > 20_000
        assert res["lga50"] >= 1
        assert res["scaffold_chr_purity_pct"] == pytest.approx(100.0, abs=0.01)
        assert res["interchrom_chimera_count"] == 0

        svg_txt = out_svg.read_text(encoding="utf-8")
        assert "<svg" in svg_txt and "#2563eb" in svg_txt and "#dc2626" in svg_txt


def test_chrom_align_interchrom_chimera_and_tiny_toy_fallback(tmp_path: Path) -> None:
    rng = random.Random(9911)
    # Two 240 kb nuclear chromosomes so `max(100_000, 5% of ref chr)` = 100_000 bp is testable directly
    chr_a = _rand_dna(rng, 240_000)
    chr_b = _rand_dna(rng, 240_000)
    ref_fa = tmp_path / "ref_240k.fa"
    ref_fa.write_text(f">chrA\n{chr_a}\n>chrB\n{chr_b}\n", encoding="utf-8")

    # Chimeric scaffold joining 200 kb of chrA + 130 kb of chrB (>= 100 kb on second chromosome)
    chim_scaf = chr_a[:200_000] + chr_b[:130_000]
    rest_b = chr_b[130_000:]
    asm_fa = tmp_path / "asm_chim.fa"
    asm_fa.write_text(f">chim_1\n{chim_scaf}\n>scaf_b2\n{rest_b}\n", encoding="utf-8")

    res = run_chrom_to_chrom_alignability(
        asm_fasta=asm_fa,
        ref_fasta=ref_fa,
        out_tsv=tmp_path / "chim.tsv",
        aligner="minimap2",
        threads=4,
    )
    assert res["interchrom_chimera_count"] == 1
    assert res["scaffold_chr_purity_pct"] < 80.0

    # Tiny <10 kb toy sequences under `aligner="auto"` must succeed cleanly (falling back if FastGA emits 0 hits)
    tiny_seq = _rand_dna(rng, 4_500)
    tiny_ref = tmp_path / "tiny_ref.fa"
    tiny_asm = tmp_path / "tiny_asm.fa"
    tiny_ref.write_text(f">tiny_chr1\n{tiny_seq}\n", encoding="utf-8")
    tiny_asm.write_text(f">tiny_scaf1\n{tiny_seq}\n", encoding="utf-8")
    res_tiny = run_chrom_to_chrom_alignability(
        asm_fasta=tiny_asm,
        ref_fasta=tiny_ref,
        out_tsv=tmp_path / "tiny.tsv",
        aligner="auto",
        threads=2,
    )
    assert res_tiny["ref_aligned_pct"] > 95.0
    assert res_tiny["tier_counts"]["1to1_complete"] == 1


def test_cli_chrom_align_and_assemblyloop_ref_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FOCALOOP_ALLOW_TOY_FALLBACK", "1")
    td = Path(__file__).resolve().parent.parent / "tools" / "focaloop" / "test-data" / "assemblyloop"
    reads_fq = td / "reads.fastq"
    ref_fa = td / "ref.fasta"

    # 1. Standalone `focaloop chrom-align` CLI
    ca_tsv = tmp_path / "standalone.tsv"
    ca_json = tmp_path / "standalone.json"
    ca_svg = tmp_path / "standalone.svg"
    rc_ca = cli_main(
        [
            "chrom-align",
            "--asm-fasta",
            str(ref_fa),
            "--ref-fasta",
            str(ref_fa),
            "--aligner",
            "auto",
            "--threads",
            "2",
            "--out-tsv",
            str(ca_tsv),
            "--out-json",
            str(ca_json),
            "--out-svg",
            str(ca_svg),
        ]
    )
    assert rc_ca == 0
    ca_doc = json.loads(ca_json.read_text(encoding="utf-8"))
    assert ca_doc["ref_aligned_pct"] > 99.0
    assert ca_doc["empirical_alignment_qv"] >= 50.0
    assert ca_svg.is_file()

    # 2. Integrated `focaloop assemblyloop --ref-fasta ... --out-chrom-align ...`
    out_prim = tmp_path / "prim.fa"
    out_sum = tmp_path / "summary.tsv"
    out_rep = tmp_path / "report.html"
    out_ca = tmp_path / "chrom_align.tsv"
    out_arc = tmp_path / "asm_with_ref.focaloop.tar.zst"

    rc_al = cli_main(
        [
            "assemblyloop",
            "--sample-name",
            "toy_with_ref",
            "--tech",
            "ont",
            "--mode",
            "haploid",
            "--long-reads",
            str(reads_fq),
            "--ref-fasta",
            str(ref_fa),
            "--ref-name",
            "toy_ref_v1",
            "--ref-aligner",
            "auto",
            "--out-chrom-align",
            str(out_ca),
            "--threads",
            "2",
            "--state-dir",
            str(tmp_path / "state_dir"),
            "--state-archive",
            str(out_arc),
            "--out-primary",
            str(out_prim),
            "--out-haplotypes-dir",
            str(tmp_path / "haps"),
            "--out-organelle",
            str(tmp_path / "org.fa"),
            "--out-pretext-dir",
            str(tmp_path / "pretext"),
            "--out-summary",
            str(out_sum),
            "--out-report",
            str(out_rep),
        ]
    )
    assert rc_al == 0
    assert out_ca.is_file()
    sum_txt = out_sum.read_text(encoding="utf-8")
    assert "empirical_alignment_qv\t" in sum_txt
    assert "primary_nga50_bp\t" in sum_txt

    rep_txt = out_rep.read_text(encoding="utf-8")
    assert "Chromosome-to-Chromosome Reference Alignability" in rep_txt
    assert "<svg" in rep_txt

    unpacked = unpack_state(out_arc, tmp_path / "unpacked_state")
    assert (unpacked / "chrom_alignability.json").is_file()
    assert (unpacked / "chrom_alignability.tsv").is_file()
    assert (unpacked / "chrom_synteny.svg").is_file()
