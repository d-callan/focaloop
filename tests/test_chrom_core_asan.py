"""AddressSanitizer + UndefinedBehaviorSanitizer tests for C99 `chrom_core` and `asm_hic_core`."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CSRC_DIR = REPO_ROOT / "focaloop" / "chromatinloop" / "csrc"


@pytest.fixture(scope="module")
def asan_bins(tmp_path_factory) -> tuple[Path, Path]:
    out_dir = tmp_path_factory.mktemp("chrom_asan")
    chrom_bin = out_dir / "chrom_core_asan"
    hic_bin = out_dir / "asm_hic_core_asan"

    subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-O2",
            "-g",
            "-fno-omit-frame-pointer",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fopenmp",
            "-fsanitize=address,undefined",
            str(CSRC_DIR / "chrom_core.c"),
            "-lpthread",
            "-lm",
            "-o",
            str(chrom_bin),
        ],
        check=True,
    )
    subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-O2",
            "-g",
            "-fno-omit-frame-pointer",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            str(CSRC_DIR / "asm_hic_core.c"),
            "-lm",
            "-o",
            str(hic_bin),
        ],
        check=True,
    )
    return chrom_bin, hic_bin


def test_chrom_core_asan_atac_dedup_spikein_blacklist_tsse_and_matrix(asan_bins, tmp_path):
    chrom_bin, _ = asan_bins

    blacklist = tmp_path / "blacklist.bed"
    blacklist.write_text("chr1\t9000\t9500\n", encoding="utf-8")

    tss_bed = tmp_path / "tss.bed"
    tss_bed.write_text("chr1\t2000\t2001\tGENE_A\t0\t+\nchr1\t15000\t15001\tGENE_B\t0\t-\n", encoding="utf-8")

    def _make_sam(n_peak_a: int, n_peak_b: int, n_dups: int, n_spike: int) -> str:
        lines = [
            "@HD\tVN:1.6\tSO:unsorted",
            "@SQ\tSN:chr1\tLN:40000",
            "@SQ\tSN:chrM\tLN:16569",
            "@SQ\tSN:spike__ecoli\tLN:50000",
        ]
        rid = 0
        # Enriched ATAC fragments centered right at GENE_A TSS (2000)
        for i in range(n_peak_a):
            rid += 1
            s1 = 1920 + (i % 60)
            s2 = s1 + 110 + (i % 15)
            lines.append(f"r{rid}\t99\tchr1\t{s1}\t42\t50M\t=\t{s2}\t160\t{'A'*50}\t{'I'*50}")
            lines.append(f"r{rid}\t147\tchr1\t{s2}\t42\t50M\t=\t{s1}\t-160\t{'A'*50}\t{'I'*50}")
        # Exact PCR duplicates of first fragment
        for _ in range(n_dups):
            rid += 1
            lines.append(f"dup{rid}\t99\tchr1\t1920\t42\t50M\t=\t2030\t160\t{'A'*50}\t{'I'*50}")
            lines.append(f"dup{rid}\t147\tchr1\t2030\t42\t50M\t=\t1920\t-160\t{'A'*50}\t{'I'*50}")
        # Peak B around 25,000
        for i in range(n_peak_b):
            rid += 1
            s1 = 24920 + (i % 55)
            s2 = s1 + 130 + (i % 12)
            lines.append(f"rb{rid}\t99\tchr1\t{s1}\t42\t50M\t=\t{s2}\t180\t{'A'*50}\t{'I'*50}")
            lines.append(f"rb{rid}\t147\tchr1\t{s2}\t42\t50M\t=\t{s1}\t-180\t{'A'*50}\t{'I'*50}")
        # Blacklisted read pair (should be dropped)
        lines.append(f"bl1\t99\tchr1\t9100\t42\t50M\t=\t9220\t170\t{'A'*50}\t{'I'*50}")
        lines.append(f"bl1\t147\tchr1\t9220\t42\t50M\t=\t9100\t-170\t{'A'*50}\t{'I'*50}")
        # Organelle chrM read pair (counted in mt_records, excluded from pileup)
        lines.append(f"mt1\t99\tchrM\t500\t42\t50M\t=\t620\t170\t{'A'*50}\t{'I'*50}")
        lines.append(f"mt1\t147\tchrM\t620\t42\t50M\t=\t500\t-170\t{'A'*50}\t{'I'*50}")
        # Heterologous spike-in fragments
        for i in range(n_spike):
            rid += 1
            sp = 1000 + i * 25
            lines.append(f"sp{rid}\t99\tspike__ecoli\t{sp}\t42\t50M\t=\t{sp + 140}\t190\t{'A'*50}\t{'I'*50}")
            lines.append(f"sp{rid}\t147\tspike__ecoli\t{sp + 140}\t42\t50M\t=\t{sp}\t-190\t{'A'*50}\t{'I'*50}")
        return "\n".join(lines) + "\n"

    sam1 = _make_sam(80, 15, 20, 10)
    sam2 = _make_sam(75, 18, 10, 10)
    cfrag1 = tmp_path / "s1.cfrag"
    cfrag2 = tmp_path / "s2.cfrag"
    pk1 = tmp_path / "s1.narrowPeak"
    pk2 = tmp_path / "s2.narrowPeak"
    bg1 = tmp_path / "s1.bdg"
    st1 = tmp_path / "s1.json"

    subprocess.run(
        [
            str(chrom_bin),
            "stream",
            "--assay",
            "atac",
            "--spike-prefix",
            "spike__",
            "--blacklist",
            str(blacklist),
            "--tss-bed",
            str(tss_bed),
            "--norm",
            "spikein",
            "--gsize",
            "40000",
            "--out-cfrag",
            str(cfrag1),
            "--out-bedgraph",
            str(bg1),
            "--out-peaks",
            str(pk1),
            "--out-stats",
            str(st1),
        ],
        input=sam1,
        text=True,
        check=True,
    )
    subprocess.run(
        [
            str(chrom_bin),
            "stream",
            "--assay",
            "atac",
            "--spike-prefix",
            "spike__",
            "--blacklist",
            str(blacklist),
            "--tss-bed",
            str(tss_bed),
            "--gsize",
            "40000",
            "--out-cfrag",
            str(cfrag2),
            "--out-peaks",
            str(pk2),
        ],
        input=sam2,
        text=True,
        check=True,
    )

    stats = json.loads(st1.read_text(encoding="utf-8"))
    assert stats["dup_fragments"] >= 20
    assert stats["blacklist_dropped"] == 1
    assert stats["mt_records"] == 2
    assert stats["spike_dedup_fragments"] == 10
    assert stats["called_peaks"] >= 2
    assert stats["frip"] > 0.80
    assert stats["tss_enrichment"] > 5.0

    # Replicate pooled peak calling + consensus merging + count matrix + holdout split
    pooled_pk = tmp_path / "pooled.narrowPeak"
    pooled_bg = tmp_path / "pooled.bdg"
    subprocess.run(
        [
            str(chrom_bin),
            "callpeaks",
            "--treat-cfrags",
            str(cfrag1),
            str(cfrag2),
            "--gsize",
            "40000",
            "--out-peaks",
            str(pooled_pk),
            "--out-bedgraph",
            str(pooled_bg),
        ],
        check=True,
    )
    cons_bed = tmp_path / "consensus.bed"
    subprocess.run(
        [
            str(chrom_bin),
            "consensus",
            "--peaks",
            str(pk1),
            str(pk2),
            "--pooled-peaks",
            str(pooled_pk),
            "--min-reps",
            "2",
            "--out-bed",
            str(cons_bed),
        ],
        check=True,
    )
    assert "consensus_peak_1" in cons_bed.read_text(encoding="utf-8")

    cnt_tsv = tmp_path / "counts.tsv"
    hold_tsv = tmp_path / "holdout.tsv"
    frip_tsv = tmp_path / "frip.tsv"
    subprocess.run(
        [
            str(chrom_bin),
            "matrix",
            "--peaks",
            str(cons_bed),
            "--cfrags",
            str(cfrag1),
            str(cfrag2),
            "--sample-ids",
            "s1",
            "s2",
            "--out-counts",
            str(cnt_tsv),
            "--out-holdout",
            str(hold_tsv),
            "--out-frip",
            str(frip_tsv),
        ],
        check=True,
    )
    assert "s1\ts2" in cnt_tsv.read_text(encoding="utf-8")
    assert "discovery" in hold_tsv.read_text(encoding="utf-8")
    assert "holdout" in hold_tsv.read_text(encoding="utf-8")


def test_chrom_core_asan_se_chip_cross_correlation_and_empty_stream(asan_bins, tmp_path):
    chrom_bin, hic_bin = asan_bins

    # 1. Empty SAM stream must exit 0 cleanly with zero UBSan null-pointer qsort/memcpy issues
    empty_sam = "@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:10000\n"
    st_empty = tmp_path / "empty.json"
    pk_empty = tmp_path / "empty.narrowPeak"
    subprocess.run(
        [str(chrom_bin), "stream", "--assay", "chip", "--extsize", "0", "--out-peaks", str(pk_empty), "--out-stats", str(st_empty)],
        input=empty_sam,
        text=True,
        check=True,
    )
    assert json.loads(st_empty.read_text(encoding="utf-8"))["called_peaks"] == 0

    # 2. Single-end ChIP-seq with true fragment size = 180 bp (+ tags around x-90, - tags around x+90)
    lines = ["@HD\tVN:1.6", "@SQ\tSN:chr1\tLN:100000"]
    rid = 0
    for center in (10000, 30000, 50000, 70000):
        for k in range(160):
            rid += 1
            p_plus = center - 90 + (k % 35)
            p_minus = p_plus + 180 - 50  # 5' end of 50bp reverse read is at p_minus + 50 = p_plus + 180
            lines.append(f"p{rid}\t0\tchr1\t{p_plus}\t40\t50M\t*\t0\t0\t{'A'*50}\t{'I'*50}")
            lines.append(f"m{rid}\t16\tchr1\t{p_minus}\t40\t50M\t*\t0\t0\t{'A'*50}\t{'I'*50}")
    st_se = tmp_path / "se.json"
    pk_se = tmp_path / "se.broadPeak"
    subprocess.run(
        [
            str(chrom_bin),
            "stream",
            "--assay",
            "chip",
            "--extsize",
            "0",
            "--broad",
            "--gsize",
            "100000",
            "--out-peaks",
            str(pk_se),
            "--out-stats",
            str(st_se),
        ],
        input="\n".join(lines) + "\n",
        text=True,
        check=True,
    )
    se_info = json.loads(st_se.read_text(encoding="utf-8"))
    assert 150 <= se_info["estimated_extsize"] <= 210
    assert se_info["called_peaks"] == 4

    # 3. asm_hic_core ASan test: junction trimming + 5'-walk chimeric pairing + SplitMix64 dedup
    r1_fq = tmp_path / "r1.fq"
    r2_fq = tmp_path / "r2.fq"
    r1_fq.write_text("@q1\nACGTACGTACGTACGTACGTACGTAAGCTAGCTTTTTTTT\n+\n" + "I" * 40 + "\n", encoding="utf-8")
    r2_fq.write_text("@q1\nTGCATGCATGCATGCATGCATGCATGCATGCA\n+\n" + "I" * 32 + "\n", encoding="utf-8")
    trimmed = subprocess.run(
        [str(hic_bin), "--trim-junctions-fq", "--motifs", "AAGCTAGCTT", "--min-len", "20", "--interleave", str(r1_fq), str(r2_fq)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "@q1/1" in trimmed and "@q1/2" in trimmed

    hic_sam = (
        "@SQ\tSN:chr1\tLN:50000\n"
        "pair1/1\t0\tchr1\t1000\t42\t30M\t*\t0\t0\t*\t*\n"
        "pair1/2\t16\tchr1\t25000\t42\t30M\t*\t0\t0\t*\t*\n"
        "pair1_dup/1\t0\tchr1\t1000\t42\t30M\t*\t0\t0\t*\t*\n"
        "pair1_dup/2\t16\tchr1\t25000\t42\t30M\t*\t0\t0\t*\t*\n"
    )
    pairs_out = tmp_path / "out.pairs"
    hic_st = tmp_path / "hic_stats.json"
    subprocess.run(
        [str(hic_bin), "--min-mapq", "20", "--out-pairs-mq10", str(pairs_out), "--out-stats", str(hic_st)],
        input=hic_sam,
        text=True,
        check=True,
    )
    hst = json.loads(hic_st.read_text(encoding="utf-8"))
    assert hst["dup_pairs"] == 1
    assert hst["dedup_pa5_emitted"] == 1


def test_chrom_core_asan_coord_bam_mismatched_qnames_and_avg_wig(asan_bins, tmp_path):
    chrom_bin, _ = asan_bins

    # 1. Coordinate-sorted PE SAM with mismatched mate QNAMEs (`read232(+)` / `read232(-)`)
    sam_lines = ["@HD\tVN:1.6\tSO:coordinate", "@SQ\tSN:chr1\tLN:50000"]
    for i in range(60):
        s1 = 10000 + (i % 25)
        tlen = 220 + (i % 10)
        s2 = s1 + tlen - 50
        sam_lines.append(f"read{i}(+)\t99\tchr1\t{s1}\t40\t50M\t=\t{s2}\t{tlen}\t{'A'*50}\t{'I'*50}")
    # Downstream mates sorted by coordinate with distinct QNAMEs and negative TLEN
    for i in range(60):
        s1 = 10000 + (i % 25)
        tlen = 220 + (i % 10)
        s2 = s1 + tlen - 50
        sam_lines.append(f"read{i}(-)\t147\tchr1\t{s2}\t40\t50M\t=\t{s1}\t{-tlen}\t{'A'*50}\t{'I'*50}")

    st_cb = tmp_path / "cb.json"
    pk_cb = tmp_path / "cb.narrowPeak"
    subprocess.run(
        [
            str(chrom_bin),
            "stream",
            "--coord-bam",
            "--assay",
            "chip",
            "--gsize",
            "50000",
            "--out-peaks",
            str(pk_cb),
            "--out-stats",
            str(st_cb),
        ],
        input="\n".join(sam_lines) + "\n",
        text=True,
        check=True,
    )
    cb_info = json.loads(st_cb.read_text(encoding="utf-8"))
    assert cb_info["primary_raw_fragments"] == 60
    assert cb_info["called_peaks"] >= 1

    # 2. C99 `avg-wig` across bedGraph, fixedStep, and variableStep inputs
    cs_tsv = tmp_path / "test.chrom.sizes"
    cs_tsv.write_text("chr1\t200\nchr2\t100\n", encoding="utf-8")
    w1 = tmp_path / "rep1.wig"
    w2 = tmp_path / "rep2.wig"
    w1.write_text("#bedGraph\nchr1\t0\t100\t10.0\nfixedStep chrom=chr2 start=1 step=50 span=50\n4.0\n8.0\n", encoding="utf-8")
    w2.write_text("chr1\t0\t100\t20.0\nvariableStep chrom=chr2 span=50\n1\t6.0\n51\t12.0\n", encoding="utf-8")
    out_bdg = tmp_path / "avg.bdg"
    subprocess.run(
        [
            str(chrom_bin),
            "avg-wig",
            "--chrom-sizes",
            str(cs_tsv),
            "--bin-size",
            "50",
            "--wigs",
            str(w1),
            str(w2),
            "--out-bedgraph",
            str(out_bdg),
        ],
        check=True,
    )
    bdg_txt = out_bdg.read_text(encoding="utf-8")
    assert "chr1\t0\t100\t15\n" in bdg_txt
    assert "chr2\t0\t50\t5\n" in bdg_txt
    assert "chr2\t50\t100\t10\n" in bdg_txt
