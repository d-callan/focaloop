"""Ultrareview 0.5.0 WS3a Regression & Verification Suite for VariationLoop.

Covers all 9 required WS3a verification scenarios plus edge-case regressions:
  1. Complex SNV+indel local reassembly: 0 duplicate pileup SNVs inside asm spans & 0 phantom 1/2 merges.
  2. Hom-alt STR indels called 1/1 (not 0/1) & non-151bp read-length n_uncap scaling.
  3. Clonal 300x indel WSAF >= 0.90 (not ~0.43) & collapsed multiallelic haploid mixtures.
  4. uint32 pileup counters at 250,000x depth preserving true WSAF = 0.30 (not 0.50).
  5. 4-way set-associative PCR dedup recall >= 85% on shuffled duplicate streams + orientation bit.
  6. Fake failing bwa-mem2 + working bwa completing under 5s timeout with zero RLock deadlock.
  7. Logan _genotype_and_gq(95, 5) not returning ('0/1', 99), xsra ODP argv, multi-run ENA, Pf3D7 error, StrandBias, provenance, and helper edge fixes.
  8. Cohort callable mask: 3x low-cov marked ./. and recorded in site_nocalls.parquet, 30x hom-ref marked 0/0 with DP.
  9. Paired adaptive-stop vs full-depth run on >= 60x synthetic FASTQ verifying early wave stop & >= 99% concordance, plus ASan/UBSan C kernel checks.
"""
from __future__ import annotations

import gzip
import os
from pathlib import Path
import random
import shutil
import stat
import subprocess
import threading
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

import focaloop
from focaloop import runners_variation as RV
from focaloop.malariavar import caller as MC
from focaloop.malariavar import genome as G
from focaloop.malariavar import kernels as K
from focaloop.malariavar import kmer_zoom as KZ
from focaloop.malariavar import logan_var as LV
from focaloop.malariavar import omnitig_zoom as OZ
from focaloop.malariavar import query as MQ
from focaloop.malariavar import varloop_giab as VG


_RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _revcomp(seq: str) -> str:
    return seq.translate(_RC_TABLE)[::-1]


def _make_non_repetitive_dna(length: int, seed: int = 42) -> str:
    rng = random.Random(seed)
    bases = "ACGT"
    out = [rng.choice(bases) for _ in range(length)]
    return "".join(out)


def _apply_mutations(ref_seq: str, muts: list[tuple[int, str, str]]) -> tuple[str, list[tuple[int, int, int, int]]]:
    """Apply sorted non-overlapping `(pos0, ref_sub, alt_sub)` edits to `ref_seq`, returning `(hap_seq, map_blocks)`."""
    muts_sorted = sorted(muts, key=lambda x: x[0])
    parts: list[str] = []
    cur = 0
    for p0, r_s, a_s in muts_sorted:
        assert p0 >= cur, f"Overlapping mutations at {p0} < {cur}"
        assert ref_seq[p0: p0 + len(r_s)] == r_s, f"Ref mismatch at {p0}: {ref_seq[p0:p0+len(r_s)]!r} != {r_s!r}"
        parts.append(ref_seq[cur:p0])
        parts.append(a_s)
        cur = p0 + len(r_s)
    parts.append(ref_seq[cur:])
    return "".join(parts), []


def _simulate_paired_fastq_from_haps(
    r1_gz: Path,
    r2_gz: Path,
    hap_seqs_with_weights: list[tuple[str, float]],
    *,
    total_depth: float,
    read_len: int = 150,
    frag_mean: int = 360,
    seed: int = 101,
    shuffle_reads: bool = True,
) -> int:
    """Simulate uniform random-order paired-end FASTQ(.gz) reads from weighted haplotype sequences."""
    rng = random.Random(seed)
    ref_len = max(len(h) for h, _ in hap_seqs_with_weights)
    n_pairs = max(10, int(round(total_depth * ref_len / (2.0 * read_len))))
    weights = [w for _, w in hap_seqs_with_weights]
    tot_w = sum(weights)
    cum_w = []
    acc_w = 0.0
    for w in weights:
        acc_w += w / tot_w
        cum_w.append(acc_w)

    pairs: list[tuple[str, str, str]] = []
    qual_s = "I" * read_len
    for idx in range(n_pairs):
        u = rng.random()
        h_idx = 0
        while h_idx + 1 < len(cum_w) and u > cum_w[h_idx]:
            h_idx += 1
        h_seq = hap_seqs_with_weights[h_idx][0]
        h_len = len(h_seq)
        frag_len = max(read_len + 30, min(frag_mean + rng.randint(-25, 25), h_len - 20))
        start = rng.randint(0, max(0, h_len - frag_len))
        frag = h_seq[start: start + frag_len]
        s1 = frag[:read_len]
        s2 = _revcomp(frag[-read_len:])
        if rng.random() < 0.5:
            s1, s2 = s2, s1
        pairs.append((f"sim_{seed}_{idx:07d}", s1, s2))

    if shuffle_reads:
        rng.shuffle(pairs)

    r1_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(r1_gz, "wt", compresslevel=1, encoding="ascii") as f1, gzip.open(
        r2_gz, "wt", compresslevel=1, encoding="ascii"
    ) as f2:
        for qn, s1, s2 in pairs:
            f1.write(f"@{qn}/1\n{s1}\n+\n{qual_s}\n")
            f2.write(f"@{qn}/2\n{s2}\n+\n{qual_s}\n")
    return n_pairs


def _read_vcf_records(vcf_path: Path) -> tuple[list[str], list[str], list[dict]]:
    opener = gzip.open if str(vcf_path).endswith(".gz") else open
    headers: list[str] = []
    samples: list[str] = []
    recs: list[dict] = []
    with opener(vcf_path, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith("##"):
                headers.append(ln.rstrip("\n"))
                continue
            if ln.startswith("#CHROM"):
                cols = ln.rstrip("\n").split("\t")
                samples = cols[9:]
                continue
            parts = ln.rstrip("\n").split("\t")
            if len(parts) < 10:
                continue
            fmt_keys = parts[8].split(":")
            s_map = {}
            for i, sn in enumerate(samples):
                if 9 + i < len(parts):
                    s_map[sn] = dict(zip(fmt_keys, parts[9 + i].split(":")))
            recs.append({
                "chrom": parts[0],
                "pos": int(parts[1]),
                "ref": parts[3],
                "alt": parts[4],
                "qual": float(parts[5]) if parts[5] != "." else 0.0,
                "filter": parts[6],
                "info": parts[7],
                "samples": s_map,
            })
    return headers, samples, recs


# ============================================================================
# 1. Complex SNV+Indel Reassembly (0 Duplicate SNVs & 0 Phantom 1/2 Merges)
# ============================================================================


def test_01_complex_snv_indel_reassembly_no_dup_snv_or_phantom_12(tmp_path: Path) -> None:
    ref_list = list(_make_non_repetitive_dna(18000, seed=1001))
    # Plant exact complex events modeled on ultrareview findings:
    #   pos0=3000: C -> GATACG (1-bp sub + 5-bp ins)
    #   pos0=7000: CA -> AAGCC (2-bp sub + 3-bp ins)
    #   pos0=11000: AGC -> CGCT (3-bp sub + 1-bp ins)
    #   pos0=14500: TGAC -> A (complex 4-bp sub+del)
    ref_list[3000] = "C"
    ref_list[7000:7002] = list("CA")
    ref_list[11000:11003] = list("AGC")
    ref_list[14500:14504] = list("TGAC")
    ref_seq = "".join(ref_list)

    ref_fa = tmp_path / "ref_complex.fa"
    ref_fa.write_text(f">ctg1\n{ref_seq}\n", encoding="ascii")

    complex_muts = [
        (3000, "C", "GATACG"),
        (7000, "CA", "AAGCC"),
        (11000, "AGC", "CGCT"),
        (14500, "TGAC", "A"),
    ]
    alt_hap, _ = _apply_mutations(ref_seq, complex_muts)

    # 1A. Diploid 45x heterozygous (50% REF, 50% complex ALT) — default no-BED mode with reassembly ON
    r1_dip = tmp_path / "dip_R1.fq.gz"
    r2_dip = tmp_path / "dip_R2.fq.gz"
    _simulate_paired_fastq_from_haps(
        r1_dip, r2_dip, [(ref_seq, 0.5), (alt_hap, 0.5)], total_depth=46.0, seed=2002
    )
    g = G.from_fasta(ref_fa, need_core=False)
    dp = VG.DiploidParams(enable_reassembly=True, ploidy="diploid", dedup_bits=18)
    mapper = RV._select_mapper("auto")
    dip_vcf = tmp_path / "dip_complex.vcf.gz"
    VG.run_varloop_fastq(g, ref_fa, r1_dip, r2_dip, dip_vcf, params=dp, map_threads=2, mapper_name=mapper, sample="DIP")
    _, _, dip_recs = _read_vcf_records(dip_vcf)

    # Zero phantom 1/2 genotypes anywhere on the heterozygous diploid contig!
    phantom_12 = [r for r in dip_recs if r["samples"]["DIP"]["GT"] == "1/2"]
    assert phantom_12 == [], f"Phantom 1/2 genotypes emitted at het complex loci: {phantom_12}"

    # Verify all 4 complex loci are called 0/1 with zero overlapping duplicate SNV records
    assert len(dip_recs) == 4, f"Expected exactly 4 clean complex 0/1 records (0 duplicate SNVs), got: {dip_recs}"
    for r in dip_recs:
        assert r["samples"]["DIP"]["GT"] == "0/1", f"Expected 0/1 at complex locus, got: {r}"

    # Also verify directly at internal call_contig_diploid level that no pileup_snv overlaps any omnitig_asm span
    with VG.PagedContigAccumulator(g, dp) as acc:
        # Feed via run_varloop_fastq equivalent using minimap2/mapper
        cmd = VG._build_mapper_cmd(mapper, str(ref_fa), 2, False, False, r1_dip, r2_dip)
        pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert pr.stdout is not None
        acc.consume_sam_fd(pr.stdout.fileno())
        pr.stdout.close()
        pr.wait()
        internal_calls = VG.call_contig_diploid(g, acc, 0, dp)
    asm_spans = [(c["pos0"], c["pos0"] + len(c["ref"])) for c in internal_calls if str(c["source"]).startswith("omnitig_asm")]
    dup_pileup_snvs = [
        c for c in internal_calls
        if c["source"] == "pileup_snv" and any(c["pos0"] < hi and (c["pos0"] + 1) > lo for lo, hi in asm_spans)
    ]
    assert dup_pileup_snvs == [], f"Duplicate pileup SNVs survived inside asm spans: {dup_pileup_snvs}"

    # 1B. Haploid 60x 70/30 mixture (70% complex ALT, 30% REF) -> 0 duplicate SNVs inside complex asm spans
    r1_mix = tmp_path / "mix_R1.fq.gz"
    r2_mix = tmp_path / "mix_R2.fq.gz"
    _simulate_paired_fastq_from_haps(
        r1_mix, r2_mix, [(ref_seq, 0.30), (alt_hap, 0.70)], total_depth=60.0, seed=2003
    )
    hp = VG.DiploidParams(enable_reassembly=True, ploidy="haploid", haploid_min_wsaf=0.20, dedup_bits=18)
    mix_vcf = tmp_path / "mix_complex.vcf.gz"
    VG.run_varloop_fastq(g, ref_fa, r1_mix, r2_mix, mix_vcf, params=hp, map_threads=2, mapper_name=mapper, sample="MIX")
    _, _, mix_recs = _read_vcf_records(mix_vcf)
    assert len(mix_recs) == 4, f"Expected 4 clean haploid complex records without duplicate SNVs, got: {mix_recs}"


# ============================================================================
# 2. Hom-Alt STR Indels Called 1/1 & Non-151bp Read-Length n_uncap Scaling
# ============================================================================


def test_02_hom_alt_str_indels_called_1_1_and_non_151bp_uncap_scaling(tmp_path: Path) -> None:
    base = list(_make_non_repetitive_dna(20000, seed=3001))
    # Embed 4 tandem repeats for hom-alt 1/1 STR indels + 1 tandem repeat for het 0/1 control:
    #   pos0=3000: C + (AG)x11 -> hom-alt +6 bp C + (AG)x14
    #   pos0=7000: G + (CAG)x6 -> hom-alt +6 bp G + (CAG)x8
    #   pos0=11000: T + (AT)x11 -> hom-alt -6 bp T + (AT)x8
    #   pos0=14500: A + (AAAG)x5 -> hom-alt +8 bp A + (AAAG)x7
    #   pos0=17500: C + (TG)x9 -> het 0/1 +4 bp C + (TG)x11
    base[3000: 3000 + 1 + 22] = list("C" + "AG" * 11)
    base[7000: 7000 + 1 + 18] = list("G" + "CAG" * 6)
    base[11000: 11000 + 1 + 22] = list("T" + "AT" * 11)
    base[14500: 14500 + 1 + 20] = list("A" + "AAAG" * 5)
    base[17500: 17500 + 1 + 18] = list("C" + "TG" * 9)
    ref_seq = "".join(base)

    ref_fa = tmp_path / "ref_str.fa"
    ref_fa.write_text(f">ctg_str\n{ref_seq}\n", encoding="ascii")

    hom_muts = [
        (3000, "C", "CAGAGAG"),
        (7000, "G", "GCAGCAG"),
        (11000, "TATATAT", "T"),
        (14500, "A", "AAAAGAAAG"),
    ]
    hap1, _ = _apply_mutations(ref_seq, hom_muts + [(17500, "C", "CTGTG")])
    hap2, _ = _apply_mutations(ref_seq, hom_muts)

    r1_str = tmp_path / "str_R1.fq.gz"
    r2_str = tmp_path / "str_R2.fq.gz"
    _simulate_paired_fastq_from_haps(
        r1_str, r2_str, [(hap1, 0.5), (hap2, 0.5)], total_depth=50.0, seed=3005
    )

    g = G.from_fasta(ref_fa, need_core=False)
    dp = VG.DiploidParams(enable_reassembly=True, ploidy="diploid", dedup_bits=18)
    mapper = RV._select_mapper("auto")
    str_vcf = tmp_path / "str_calls.vcf.gz"
    VG.run_varloop_fastq(g, ref_fa, r1_str, r2_str, str_vcf, params=dp, map_threads=2, mapper_name=mapper, sample="STR_S")
    _, _, recs = _read_vcf_records(str_vcf)

    hom_loci = [3001, 7001, 11001, 14501]
    for locus_pos in hom_loci:
        near = [r for r in recs if abs(r["pos"] - locus_pos) <= 25]
        assert len(near) == 1, f"Expected 1 STR call near {locus_pos}, got: {near}"
        gt_got = near[0]["samples"]["STR_S"]["GT"]
        assert gt_got == "1/1", f"Hom-alt STR indel at {locus_pos} miscalled as {gt_got}: {near[0]}"

    het_near = [r for r in recs if abs(r["pos"] - 17501) <= 25]
    assert len(het_near) == 1 and het_near[0]["samples"]["STR_S"]["GT"] == "0/1", f"Het STR control failed: {het_near}"

    # 2B. Verify non-151bp read-length n_uncap scaling (2x100bp and 2x250bp)
    ref_u = _make_non_repetitive_dna(4000, seed=3099)
    fa_u = tmp_path / "ref_rlen.fa"
    fa_u.write_text(f">chrL\n{ref_u}\n", encoding="ascii")
    g_u = G.from_fasta(fa_u, need_core=False)
    dp_u = VG.DiploidParams(dedup_bits=0, ploidy="diploid")

    for rlen in (100, 250):
        sam_lines = [f"@HD\tVN:1.6\n@SQ\tSN:chrL\tLN:{len(ref_u)}"]
        # Tile 1 read starting at every single base from 500..2500 -> exact true coverage at pos 1500 is `rlen`!
        spot = 1
        for start0 in range(500, 2500):
            seq_r = ref_u[start0: start0 + rlen]
            sam_lines.append(f"r{spot}\t99\tchrL\t{start0 + 1}\t60\t{rlen}M\t=\t{start0 + 300}\t450\t{seq_r}\t{'I'*rlen}\tNM:i:0")
            spot += 1
        with VG.PagedContigAccumulator(g_u, dp_u) as acc_u:
            acc_u.feed_bytes(("\n".join(sam_lines) + "\n").encode("ascii"))
            assert abs(acc_u.mean_rlen() - float(rlen)) < 0.01
            dp_q, _, uncap_q = acc_u.query_positions(0, np.array([1500], dtype=np.int32))
            # True full-read depth at 1500 is `rlen` (100x for 100bp, 250x for 250bp).
            # Old 151bp hardcoded formula gave 82 at 100bp (-18%) and 285 at 250bp (+14%)!
            assert abs(int(uncap_q[0]) - rlen) <= 2, f"Read length {rlen}bp uncap scaling wrong: got {uncap_q[0]}, expected ~{rlen}"


# ============================================================================
# 3. Clonal 300x Indel WSAF >= 0.90 & Haploid Multiallelic Mixture Collapse
# ============================================================================


def test_03_clonal_300x_indel_wsaf_and_haploid_multiallelic_collapse(tmp_path: Path) -> None:
    base = list(_make_non_repetitive_dna(10000, seed=4001))
    base[6500: 6500 + 19] = list("G" + "AC" * 9)
    ref_seq = "".join(base)
    ref_fa = tmp_path / "ref_clonal.fa"
    ref_fa.write_text(f">ctg_hap\n{ref_seq}\n", encoding="ascii")

    clonal_muts = [
        (1800, ref_seq[1800], ref_seq[1800] + "TTAG"),
        (3800, ref_seq[3800:3807], ref_seq[3800]),
        (6500, "G", "GACACAC"),
        (8200, ref_seq[8200], ref_seq[8200] + "CGTACGTACGTA"),
    ]
    clonal_hap, _ = _apply_mutations(ref_seq, clonal_muts)
    r1_300 = tmp_path / "c300_R1.fq.gz"
    r2_300 = tmp_path / "c300_R2.fq.gz"
    _simulate_paired_fastq_from_haps(
        r1_300, r2_300, [(clonal_hap, 1.0)], total_depth=310.0, seed=4002
    )

    out_vcf = tmp_path / "c300.vcf.gz"
    out_tsv = tmp_path / "c300.tsv"
    RV.run_variationloop_galaxy(
        reads_r1=r1_300,
        reads_r2=r2_300,
        sample_name="CLONE300",
        ref_fasta=ref_fa,
        ploidy="haploid",
        min_wsaf=0.20,
        dedup="off",
        adaptive_stop=False,
        threads=2,
        state_dir=tmp_path / "st_c300",
        out_variants=out_tsv,
        out_vcf=out_vcf,
        out_report=tmp_path / "c300.html",
    )
    df_c = pd.read_csv(out_tsv, sep="\t")
    indels_df = df_c[df_c["kind"] == "INDEL"]
    assert len(indels_df) == 4, f"Expected all 4 clonal 300x indels called, got:\n{df_c}"
    for _, row in indels_df.iterrows():
        assert float(row["wsaf"]) >= 0.95, f"Clonal 300x indel WSAF deflated (<0.95): {row.to_dict()}"
        assert int(row["ad_alt"]) >= 180, f"Expected full-depth scaled integer AD support at 300x: {row.to_dict()}"
        assert int(row["ad_ref"]) + int(row["ad_alt"]) == int(row["dp"]), f"Expected sum(AD) == DP at 300x: {row.to_dict()}"
        assert int(row["dp"]) >= 220, f"Expected full-depth DP preserved at 300x: {row.to_dict()}"

    # 3B. Haploid 3-clone mixture (50% REF, 30% ALT1, 20% ALT2 at same POS) -> single multiallelic VCF row
    g = G.from_fasta(ref_fa, need_core=False)
    hp_mix = VG.DiploidParams(enable_reassembly=True, dedup_bits=0, ploidy="haploid", haploid_min_wsaf=0.15)
    pos0_m = 5000
    ref_b = ref_seq[pos0_m]
    alts_m = [b for b in "ACGT" if b != ref_b][:2]
    sam_mix = [f"@HD\tVN:1.6\n@SQ\tSN:ctg_hap\tLN:{len(ref_seq)}"]
    sp = 1
    for rep_n, base_ch in ((50, ref_b), (30, alts_m[0]), (20, alts_m[1])):
        for k in range(rep_n):
            off = pos0_m - 70 + (k % 20)
            s_read = ref_seq[off:pos0_m] + base_ch + ref_seq[pos0_m + 1: off + 150]
            nm = 0 if base_ch == ref_b else 1
            sam_mix.append(f"m{sp}\t99\tctg_hap\t{off + 1}\t60\t150M\t=\t{off + 220}\t370\t{s_read}\t{'I'*150}\tNM:i:{nm}")
            sp += 1
    with VG.PagedContigAccumulator(g, hp_mix) as acc_m:
        acc_m.feed_bytes(("\n".join(sam_mix) + "\n").encode("ascii"))
        calls_m = VG.call_contig_diploid(g, acc_m, 0, hp_mix)
    mix_vcf_p = tmp_path / "tri_mix.vcf"
    VG.write_diploid_vcf(g, {0: calls_m}, mix_vcf_p, sample="TRIMIX")
    _, _, tri_recs = _read_vcf_records(mix_vcf_p)
    at_5001 = [r for r in tri_recs if r["pos"] == pos0_m + 1]
    assert len(at_5001) == 1, f"Expected single collapsed multiallelic haploid record at {pos0_m + 1}, got: {at_5001}"
    rec_m = at_5001[0]
    assert rec_m["alt"] == f"{alts_m[0]},{alts_m[1]}"
    s_fmt = rec_m["samples"]["TRIMIX"]
    assert s_fmt["GT"] == "1"
    ad_ints = [int(x) for x in s_fmt["AD"].split(",")]
    ws_flts = [float(x) for x in s_fmt["WSAF"].split(",")]
    assert ad_ints == [50, 30, 20]
    assert abs(ws_flts[0] - 0.30) < 0.02 and abs(ws_flts[1] - 0.20) < 0.02


# ============================================================================
# 4. uint32 Pileup Counters at 250,000x Depth Preserving True WSAF = 0.30
# ============================================================================


def test_04_uint32_pileup_counters_250000x_preserve_wsaf_030(tmp_path: Path) -> None:
    ref_seq = _make_non_repetitive_dna(600, seed=5001)
    pos0 = 250
    ref_base = ref_seq[pos0]
    alt_base = next(b for b in "ACGT" if b != ref_base)
    fa = tmp_path / "deep.fa"
    fa.write_text(f">amplicon1\n{ref_seq}\n", encoding="ascii")
    g = G.from_fasta(fa, need_core=False)

    # Build 250,000x depth (175,000 REF + 75,000 ALT -> true WSAF = 0.3000) in fast 5,000-read batches
    # Use flag=0 (unpaired amplicon reads) so consecutive identical QNAMEs do not trigger paired mate-overlap trimming.
    rlen = 120
    off = pos0 - 60
    read_ref = ref_seq[off: off + rlen]
    read_alt = ref_seq[off:pos0] + alt_base + ref_seq[pos0 + 1: off + rlen]
    qual_s = "I" * rlen
    line_ref = f"r\t0\tamplicon1\t{off + 1}\t60\t{rlen}M\t*\t0\t0\t{read_ref}\t{qual_s}\tNM:i:0\n".encode("ascii")
    line_alt = f"a\t0\tamplicon1\t{off + 1}\t60\t{rlen}M\t*\t0\t0\t{read_alt}\t{qual_s}\tNM:i:1\n".encode("ascii")

    hp = VG.DiploidParams(enable_reassembly=False, dedup_bits=0, ploidy="haploid", haploid_min_wsaf=0.05)
    with VG.PagedContigAccumulator(g, hp) as acc:
        chunk_ref = line_ref * 5000
        for _ in range(35):  # 35 * 5,000 = 175,000 REF reads
            acc.feed_bytes(chunk_ref)
        chunk_alt = line_alt * 5000
        for _ in range(15):  # 15 * 5,000 = 75,000 ALT reads
            acc.feed_bytes(chunk_alt)

        cand = acc.contig_candidates(0, min_alt=2, min_clip=4)
        assert cand["counts"].dtype == np.uint32
        row_idx = int(np.where(cand["pos0"] == pos0)[0][0])
        b_map = {"A": 0, "C": 1, "G": 2, "T": 3}
        assert int(cand["counts"][row_idx, b_map[ref_base]]) == 175_000
        assert int(cand["counts"][row_idx, b_map[alt_base]]) == 75_000

        snv_calls = VG.call_diploid_snvs_contig(g, 0, cand, hp)
        assert len(snv_calls) == 1
        c = snv_calls[0]
        assert c["dp"] == 250_000
        assert c["ad"] == (175_000, 75_000)
        assert abs(c["wsaf"][0] - 0.30) < 0.002, f"uint16 saturation regression: expected 0.30, got {c['wsaf']}"

    # Also verify Python/Numba Accumulator in `focaloop/malariavar/caller.py` + `kernels.py` uses uint32 without 65535 clamp
    py_acc = MC.Accumulator(g, MC.CallParams(dedup=False))
    assert py_acc.counts.dtype == np.uint32
    py_acc.counts[pos0, b_map[ref_base]] = np.uint32(170_000)
    py_acc.counts[pos0, b_map[alt_base]] = np.uint32(70_000)
    batch_5k_ref = np.frombuffer(line_ref * 5000, dtype=np.uint8)
    batch_5k_alt = np.frombuffer(line_alt * 5000, dtype=np.uint8)
    for b_arr in (batch_5k_ref, batch_5k_alt):
        py_acc.feed(b_arr, len(b_arr))
    rc_py = int(py_acc.counts[pos0, b_map[ref_base]])
    ac_py = int(py_acc.counts[pos0, b_map[alt_base]])
    assert rc_py == 175_000 and ac_py == 75_000
    assert abs(ac_py / float(rc_py + ac_py) - 0.30) < 0.002


# ============================================================================
# 5. 4-Way Set-Associative PCR Dedup Recall (>= 85%) + Orientation Key Bit
# ============================================================================


def test_05_four_way_pcr_dedup_recall_on_shuffled_duplicates(tmp_path: Path) -> None:
    ref_seq = _make_non_repetitive_dna(120_000, seed=6001)
    fa = tmp_path / "dedup_ref.fa"
    fa.write_text(f">chrD\n{ref_seq}\n", encoding="ascii")
    g = G.from_fasta(fa, need_core=False)

    # 36,000 unique templates + 36,000 exact PCR duplicates = 72,000 records in shuffled stream order
    # With dedup_bits=16 (16,384 4-way buckets = 65,536 total slots), load is ~55% and 4-way FIFO achieves >93% recall!
    rng = random.Random(6002)
    n_templates = 36_000
    rlen = 80
    qual_s = "I" * rlen
    seq_dummy = ref_seq[100: 100 + rlen]
    records: list[str] = []
    for i in range(n_templates):
        pos1 = 50 + ((i * 29) % (len(ref_seq) - 500))
        tlen = 180 + ((i * 13) % 350)
        flag = 99 if (i & 1) == 0 else 163
        ln1 = f"u{i}\t{flag}\tchrD\t{pos1}\t60\t{rlen}M\t=\t{pos1 + 100}\t{tlen}\t{seq_dummy}\t{qual_s}\tNM:i:0"
        ln2 = f"d{i}\t{flag}\tchrD\t{pos1}\t60\t{rlen}M\t=\t{pos1 + 100}\t{tlen}\t{seq_dummy}\t{qual_s}\tNM:i:0"
        records.append(ln1)
        records.append(ln2)
    rng.shuffle(records)

    dp = VG.DiploidParams(dedup_bits=16, n_shards=1, ploidy="diploid")
    with VG.PagedContigAccumulator(g, dp) as acc:
        for start in range(0, len(records), 8000):
            chunk = ("\n".join(records[start: start + 8000]) + "\n").encode("ascii")
            acc.feed_bytes(chunk)
        summ = acc.summary()

    dups_skipped = int(summ["stats"][10])
    dup_recall = float(dups_skipped) / float(n_templates)
    assert dup_recall >= 0.85, f"4-way PCR dedup recall too low on shuffled stream: {dup_recall:.4f} ({dups_skipped}/{n_templates})"
    assert int(summ["dedup_evictions"]) >= 0

    # Verify opposite-orientation non-duplicates at identical (pos, tlen) are NOT falsely marked as duplicates
    with VG.PagedContigAccumulator(g, dp) as acc_ori:
        ori_sam = (
            f"o1\t99\tchrD\t1000\t60\t{rlen}M\t=\t1200\t280\t{seq_dummy}\t{qual_s}\tNM:i:0\n"
            f"o2\t83\tchrD\t1000\t60\t{rlen}M\t=\t1200\t280\t{seq_dummy}\t{qual_s}\tNM:i:0\n"
        ).encode("ascii")
        acc_ori.feed_bytes(ori_sam)
        s_ori = acc_ori.summary()
        assert int(s_ori["stats"][10]) == 0, "Distinct read orientations falsely collided in dedup key"
        assert int(s_ori["stats"][2]) == 2


# ============================================================================
# 6. Fake Failing bwa-mem2 + Working bwa Under 5s Timeout (Zero RLock Deadlock)
# ============================================================================


def test_06_bwa_mem2_failure_falls_back_to_bwa_without_deadlock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    fake_bm2 = bin_dir / "bwa-mem2"
    fake_bm2.write_text("#!/usr/bin/env bash\nexit 132\n", encoding="utf-8")
    fake_bm2.chmod(fake_bm2.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    real_bwa = shutil.which("bwa")
    if real_bwa is not None:
        os.symlink(real_bwa, bin_dir / "bwa")
    else:
        work_bwa = bin_dir / "bwa"
        work_bwa.write_text(
            '#!/usr/bin/env bash\n'
            'if [ "$1" = "index" ] && [ -n "$2" ]; then\n'
            '  for ext in bwt pac ann amb sa; do echo "ok" > "$2.$ext"; done\n'
            '  exit 0\n'
            'fi\n'
            'exit 0\n',
            encoding="utf-8",
        )
        work_bwa.chmod(work_bwa.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")

    ref_fa = tmp_path / "small_ref.fa"
    ref_fa.write_text(f">ctgA\n{_make_non_repetitive_dna(2000, seed=7001)}\n", encoding="ascii")
    work_dir = tmp_path / "idx_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    result_box: list[Path] = []
    err_box: list[BaseException] = []

    def _worker() -> None:
        try:
            idx_p = LV.ensure_var_aligner_index(
                "bwa-mem2", str(fake_bm2), ref_fa, work_dir, lambda _m: None, allow_bwa_fallback=True
            )
            result_box.append(idx_p)
        except BaseException as exc:
            err_box.append(exc)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=5.0)
    assert not t.is_alive(), "Deadlock detected in ensure_var_aligner_index bwa-mem2 -> bwa fallback!"
    assert not err_box, f"Unexpected error in bwa fallback: {err_box[0]}"
    assert len(result_box) == 1 and Path(str(result_box[0]) + ".bwt").is_file()


# ============================================================================
# 7. Logan 0/0 Bug, xsra ODP Argv, Multi-Run ENA, Pf3D7 Error, StrandBias & Helpers
# ============================================================================


def test_07_logan_homref_not_relabeled_01_and_cohort_safeguards(tmp_path: Path) -> None:
    # 7A. Logan _genotype_and_gq(95, 5) MUST return 0/0 (never relabeled as 0/1 with GQ 99!)
    gt_95_5, gq_95_5 = LV._genotype_and_gq(95.0, 5.0)
    assert gt_95_5 == "0/0", f"Logan 0/0 relabeled as {gt_95_5!r} (gq={gq_95_5})"
    assert (gt_95_5, gq_95_5) != ("0/1", 99)

    # Also verify end-to-end `run_varloop_logan_unitigs` drops 95:5 hom-ref candidates while keeping true 50:50 0/1
    lg_seq = _make_non_repetitive_dna(1500, seed=7005)
    lg_fa = tmp_path / "lg_ref.fa"
    lg_fa.write_text(f">chrLG\n{lg_seq}\n", encoding="ascii")
    utg_fa = tmp_path / "lg_utgs.fa"
    alt_noise = next(b for b in "ACGT" if b != lg_seq[450])
    alt_het = next(b for b in "ACGT" if b != lg_seq[950])
    utg_ref_noise = lg_seq[380:520]
    utg_alt_noise = lg_seq[380:450] + alt_noise + lg_seq[451:520]
    utg_ref_het = lg_seq[880:1020]
    utg_alt_het = lg_seq[880:950] + alt_het + lg_seq[951:1020]
    utg_fa.write_text(
        f">u1 ka:f:95.0\n{utg_ref_noise}\n"
        f">u2 ka:f:5.0\n{utg_alt_noise}\n"
        f">u3 ka:f:50.0\n{utg_ref_het}\n"
        f">u4 ka:f:50.0\n{utg_alt_het}\n",
        encoding="ascii",
    )
    lg_vcf = tmp_path / "lg_out.vcf.gz"
    LV.run_varloop_logan_unitigs(
        acc="LOCAL_LG",
        sample="LOCAL_LG",
        ref_fa=lg_fa,
        ctg_lens={"chrLG": len(lg_seq)},
        out_vcf_gz=lg_vcf,
        work_dir=tmp_path / "lg_work",
        local_unitigs_path=utg_fa,
        ploidy="diploid",
        min_wsaf=0.05,
        threads=1,
    )
    _, _, lg_recs = _read_vcf_records(lg_vcf)
    lg_pos_gt = {r["pos"]: r["samples"]["LOCAL_LG"]["GT"] for r in lg_recs}
    assert 451 not in lg_pos_gt, f"95:5 hom-ref site at pos 451 falsely emitted as variant: {lg_recs}"
    assert lg_pos_gt.get(951) == "0/1", f"Expected true 50:50 het at pos 951, got: {lg_recs}"

    # 7B. xsra ODP arguments check
    captured_cmds: list[list[str]] = []

    class _FakeProc:
        def __init__(self, cmd, **_kw):
            captured_cmds.append(list(cmd))
            import io
            payload = b"@r1/1\nACGTACGTACGT\n+\nIIIIIIIIIIII\n@r1/2\nTGCATGCATGCA\n+\nIIIIIIIIIIII\n"
            self.stdout = io.BytesIO(payload)
            self.stderr = io.BytesIO(b"")

        def wait(self):
            return 0

    with patch("shutil.which", return_value="/usr/bin/xsra"), patch("subprocess.Popen", side_effect=_FakeProc):
        RV._materialize_odp_paired("srr123456", tmp_path / "o1.fq.gz", tmp_path / "o2.fq.gz", threads=6)
    assert captured_cmds == [["xsra", "dump", "SRR123456", "-Q", "-P", "https", "--skip-technical", "-T", "6"]]

    # 7C. Multi-run isolate resolves EVERY run and errors if any run fails
    def _mock_resolve_ok(acc: str, retries: int = 4):
        return {
            "ena_runs": [acc.upper()],
            "all_odp": False,
            "odp_bytes": np.nan,
            "all_paired_fastq": True,
            "fastq_urls": [f"ftp.sra.ebi.ac.uk/{acc}_1.fastq.gz;ftp.sra.ebi.ac.uk/{acc}_2.fastq.gz"],
            "fastq_bytes": 1000.0,
            "order_hint": "flowcell",
        }

    with patch.object(RV, "_resolve_ena_or_odp", side_effect=_mock_resolve_ok) as m_res:
        multi_info = RV._resolve_multi_ena_or_odp(["ERR111", "ERR222", "ERR333"])
        assert m_res.call_count == 3
        assert multi_info["ena_runs"] == ["ERR111", "ERR222", "ERR333"]
        assert len(multi_info["fastq_urls"]) == 3
        assert multi_info["fastq_bytes"] == 3000.0

    def _mock_resolve_second_fails(acc: str, retries: int = 4):
        if acc.upper() == "ERR222":
            raise RuntimeError("ENA HTTP 404 for ERR222")
        return _mock_resolve_ok(acc)

    with patch.object(RV, "_resolve_ena_or_odp", side_effect=_mock_resolve_second_fails):
        with pytest.raises(RuntimeError, match="ERR222"):
            RV._resolve_multi_ena_or_odp(["ERR111", "ERR222"])

    # Also verify _materialize_multi_insdc_paired concatenates gzipped R1/R2 across all runs
    def _fake_mat_remote(uri: str, dst: Path, kind: str, threads: int = 4, retries: int = 5) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tag = "ERR111" if "ERR111" in uri else "ERR222"
        mate = "1" if "_1.fastq.gz" in uri else "2"
        with gzip.open(dst, "wt", encoding="ascii") as gz:
            gz.write(f"@{tag}_r1/{mate}\nACGTACGTACGTACGTACGTACGTACGTACGTACGT\n+\n{'I'*36}\n")
        return dst

    with patch.object(RV, "_resolve_ena_or_odp", side_effect=_mock_resolve_ok), patch.object(
        RV, "_materialize_remote_input", side_effect=_fake_mat_remote
    ):
        cat_r1 = tmp_path / "cat_R1.fq.gz"
        cat_r2 = tmp_path / "cat_R2.fq.gz"
        RV._materialize_multi_insdc_paired("ERR111;ERR222", cat_r1, cat_r2, tmp_path, threads=2)
        with gzip.open(cat_r1, "rt", encoding="ascii") as gz1:
            txt1 = gz1.read()
        assert "@ERR111_r1/1" in txt1 and "@ERR222_r1/1" in txt1

    # 7D. Explicit Pf3D7 surveillance panel error when assets are missing
    ref_fa = tmp_path / "non_pf.fa"
    ref_fa.write_text(f">chr1\n{_make_non_repetitive_dna(2000, seed=7010)}\n", encoding="ascii")
    r1_d = tmp_path / "d1.fq.gz"
    r2_d = tmp_path / "d2.fq.gz"
    _simulate_paired_fastq_from_haps(r1_d, r2_d, [(_make_non_repetitive_dna(2000, seed=7010), 1.0)], total_depth=10.0)
    with patch.object(RV, "_pf3d7_assets_ready", return_value=False):
        with pytest.raises(RuntimeError, match="surveillance_panel='pf3d7'"):
            RV.run_variationloop_galaxy(
                reads_r1=r1_d,
                reads_r2=r2_d,
                ref_fasta=ref_fa,
                surveillance_panel="pf3d7",
                state_dir=tmp_path / "st_pf_err",
                out_variants=tmp_path / "pf_err.tsv",
                out_report=tmp_path / "pf_err.html",
            )

    # 7E. StrandBias FILTER on strand-skewed minor-clone call + VCF 0.5.0 provenance headers
    seq_sb = _make_non_repetitive_dna(2000, seed=7020)
    fa_sb = tmp_path / "sb.fa"
    fa_sb.write_text(f">chrSB\n{seq_sb}\n", encoding="ascii")
    g_sb = G.from_fasta(fa_sb, need_core=False)
    pos_sb = 900
    alt_sb = next(b for b in "ACGT" if b != seq_sb[pos_sb])
    sam_sb = [f"@HD\tVN:1.6\n@SQ\tSN:chrSB\tLN:{len(seq_sb)}"]
    sp_i = 1
    # 50 fwd REF (flag=99) + 50 rev REF (flag=147) + 18 fwd-only ALT (flag=99, 0 rev ALT!) -> WSAF=0.152, strong FS!
    for k in range(50):
        off = pos_sb - 60 + (k % 15)
        r_s = seq_sb[off: off + 120]
        sam_sb.append(f"rf{sp_i}\t99\tchrSB\t{off + 1}\t60\t120M\t=\t{off + 200}\t320\t{r_s}\t{'I'*120}\tNM:i:0")
        sp_i += 1
        sam_sb.append(f"rr{sp_i}\t147\tchrSB\t{off + 1}\t60\t120M\t=\t{off - 100}\t-320\t{r_s}\t{'I'*120}\tNM:i:0")
        sp_i += 1
    for k in range(18):
        off = pos_sb - 60 + (k % 15)
        a_s = seq_sb[off:pos_sb] + alt_sb + seq_sb[pos_sb + 1: off + 120]
        sam_sb.append(f"af{sp_i}\t99\tchrSB\t{off + 1}\t60\t120M\t=\t{off + 200}\t320\t{a_s}\t{'I'*120}\tNM:i:1")
        sp_i += 1
    hp_sb = VG.DiploidParams(enable_reassembly=False, dedup_bits=0, ploidy="haploid", haploid_min_wsaf=0.10)
    with VG.PagedContigAccumulator(g_sb, hp_sb) as acc_sb:
        acc_sb.feed_bytes(("\n".join(sam_sb) + "\n").encode("ascii"))
        sb_calls = VG.call_contig_diploid(g_sb, acc_sb, 0, hp_sb)
    sb_vcf = tmp_path / "sb.vcf"
    VG.write_diploid_vcf(
        g_sb, {0: sb_calls}, sb_vcf, sample="SB_ISO",
        ref_header="sb.fa,sha256=deadbeef", mapper_header="minimap2 2.28", cmd_header="focaloop-variationloop --ploidy haploid",
    )
    hdrs_sb, _, recs_sb = _read_vcf_records(sb_vcf)
    assert f"##source=FocaloopVariationLoop-{focaloop.__version__}" in hdrs_sb
    assert any(h.startswith("##reference=sb.fa,sha256=") for h in hdrs_sb)
    assert any(h.startswith("##mapper=minimap2") for h in hdrs_sb)
    assert any(h.startswith("##commandline=focaloop-variationloop") for h in hdrs_sb)
    assert len(recs_sb) == 1 and recs_sb[0]["filter"] == "StrandBias" and "FS=" in recs_sb[0]["info"]
    assert len(RV._vcf_to_dataframe(sb_vcf)) == 0

    # 7F. Small edge fixes: kmer_zoom diff_alleles p==0, clonal omnitig_zoom.assemble, Warm.group range tuple
    assert KZ.diff_alleles("CACGT", "TACGT") == (0, "C", "T")
    full_clonal_ctx = _make_non_repetitive_dna(260, seed=7030)
    clonal_window = full_clonal_ctx[40:220]
    alt_c_base = "G" if clonal_window[90] != "G" else "A"
    clonal_alt = clonal_window[:90] + alt_c_base + clonal_window[91:]
    full_clonal_alt = full_clonal_ctx[:40] + clonal_alt + full_clonal_ctx[220:]
    # Include pre-anchor and post-anchor read overhangs to test clonal anchor-bounded flow subgraph
    clonal_reads = [full_clonal_alt[i: i + 100] for i in range(10, 155, 3)]
    asm_clonal = OZ.assemble(clonal_window, clonal_reads, k=31, min_count=2)
    assert len(asm_clonal) >= 1 and asm_clonal[0][0] == clonal_alt
    haps_clonal = OZ.assemble_omnitig_wsaf(clonal_window, clonal_reads, k=31, min_count=2)
    assert len(haps_clonal) >= 1 and haps_clonal[0].variants == [(90, clonal_window[90], alt_c_base)]

    dummy_warm = object.__new__(MQ.Warm)
    dummy_warm.samples = pd.DataFrame({
        "Sample": ["S1", "S2", "S3"],
        "Country": ["GH", "GH", "KE"],
        "Year": [2018, 2020, 2022],
    })
    idx_yr = dummy_warm.group(Year=(2019, 2023))
    assert idx_yr.tolist() == [1, 2]
    idx_ct = dummy_warm.group(Country=("GH", "KE"))
    assert idx_ct.tolist() == [0, 1, 2]


# ============================================================================
# 8. Cohort Callable Mask (3x Low-Cov -> ./. & site_nocalls, 30x Hom-Ref -> 0/0)
# ============================================================================


def test_08_cohort_callable_mask_homref_00_vs_lowcov_nocall(tmp_path: Path) -> None:
    ref_seq = _make_non_repetitive_dna(12000, seed=8001)
    ref_fa = tmp_path / "cohort_ref.fa"
    ref_fa.write_text(f">chrC\n{ref_seq}\n", encoding="ascii")

    mut_snv_pos0 = 4000
    mut_ind_pos0 = 8000
    alt_b = next(b for b in "ACGT" if b != ref_seq[mut_snv_pos0])
    carrier_hap, _ = _apply_mutations(
        ref_seq,
        [
            (mut_snv_pos0, ref_seq[mut_snv_pos0], alt_b),
            (mut_ind_pos0, ref_seq[mut_ind_pos0], ref_seq[mut_ind_pos0] + "GTTAC"),
        ],
    )

    c_r1, c_r2 = tmp_path / "carrier_R1.fq.gz", tmp_path / "carrier_R2.fq.gz"
    hr_r1, hr_r2 = tmp_path / "homref30_R1.fq.gz", tmp_path / "homref30_R2.fq.gz"
    lc_r1, lc_r2 = tmp_path / "lowcov3_R1.fq.gz", tmp_path / "lowcov3_R2.fq.gz"

    _simulate_paired_fastq_from_haps(c_r1, c_r2, [(carrier_hap, 1.0)], total_depth=32.0, seed=8011)
    _simulate_paired_fastq_from_haps(hr_r1, hr_r2, [(ref_seq, 1.0)], total_depth=32.0, seed=8012)
    # Deterministic ~3x tiling (step 100 bp with 150 bp single-pass reads -> exact 1-3x coverage everywhere, < 5x!)
    qual_150 = "I" * 150
    with gzip.open(lc_r1, "wt", encoding="ascii") as f1, gzip.open(lc_r2, "wt", encoding="ascii") as f2:
        idx_lc = 0
        for s0 in range(0, len(ref_seq) - 420, 120):
            s1 = ref_seq[s0: s0 + 150]
            s2 = _revcomp(ref_seq[s0 + 250: s0 + 400])
            f1.write(f"@lc_{idx_lc}/1\n{s1}\n+\n{qual_150}\n")
            f2.write(f"@lc_{idx_lc}/2\n{s2}\n+\n{qual_150}\n")
            idx_lc += 1

    st_dir = tmp_path / "st_cohort_mask"
    merged_vcf = tmp_path / "cohort_merged.vcf.gz"
    RV.run_variationloop_galaxy(
        reads_r1=[c_r1, hr_r1, lc_r1],
        reads_r2=[c_r2, hr_r2, lc_r2],
        read_ids=["carrier_30x", "homref_30x", "lowcov_3x"],
        ref_fasta=ref_fa,
        ploidy="diploid",
        dedup="off",
        threads=2,
        state_dir=st_dir,
        out_variants=tmp_path / "cohort.tsv",
        out_vcf=merged_vcf,
        out_report=tmp_path / "cohort.html",
    )

    nc_df = pq.read_table(st_dir / "site_nocalls.parquet").to_pandas()
    _, samples, vcf_recs = _read_vcf_records(merged_vcf)
    assert samples == ["carrier_30x", "homref_30x", "lowcov_3x"]
    assert len(vcf_recs) == 2, f"Expected 2 cohort variant sites, got: {vcf_recs}"

    for rec in vcf_recs:
        p1 = rec["pos"]
        nc_at_p = set(nc_df[nc_df["pos"] == p1]["sample_id"])
        assert "lowcov_3x" in nc_at_p, f"3x low-cov sample missing from site_nocalls.parquet at {p1}: {nc_df}"
        assert "homref_30x" not in nc_at_p, f"30x hom-ref sample falsely listed in site_nocalls.parquet at {p1}"

        s_car = rec["samples"]["carrier_30x"]
        s_hr = rec["samples"]["homref_30x"]
        s_lc = rec["samples"]["lowcov_3x"]
        assert s_car["GT"] == "1/1"
        assert s_hr["GT"] == "0/0", f"30x hom-ref sample not marked 0/0 in merged VCF: {rec}"
        assert int(s_hr["DP"]) >= 15, f"30x hom-ref DP missing in merged VCF: {s_hr}"
        assert s_lc["GT"] == "./.", f"3x low-cov sample not marked ./. in merged VCF: {rec}"
        assert 0 < int(s_lc["DP"]) < 5, f"Expected 1..4x observed DP on lowcov_3x, got: {s_lc}"


# ============================================================================
# 9. Adaptive Wave Stopping vs Full Depth (>= 60x FASTQ) + ASan/UBSan C Check
# ============================================================================


def test_09_adaptive_wave_stop_vs_full_depth_concordance_and_asan(tmp_path: Path) -> None:
    base = list(_make_non_repetitive_dna(24000, seed=9001))
    base[9000: 9000 + 21] = list("C" + "AG" * 10)
    ref_seq = "".join(base)
    ref_fa = tmp_path / "adapt_ref.fa"
    ref_fa.write_text(f">chrW\n{ref_seq}\n", encoding="ascii")

    # Plant 16 diverse variants (het & hom SNVs, indels, STR indel, complex block) across chrW
    hap1_muts: list[tuple[int, str, str]] = []
    hap2_muts: list[tuple[int, str, str]] = []
    for idx_v, p0 in enumerate(range(1200, 22800, 1350)):
        rb = ref_seq[p0]
        ab = next(b for b in "ACGT" if b != rb)
        if p0 == 9300:
            # Hom-alt STR insertion at 9000 instead
            hap1_muts.append((9000, "C", "CAGAGAG"))
            hap2_muts.append((9000, "C", "CAGAGAG"))
        elif idx_v % 4 == 0:
            hap1_muts.append((p0, rb, ab))
            hap2_muts.append((p0, rb, ab))
        elif idx_v % 4 == 1:
            hap1_muts.append((p0, rb, ab))
        elif idx_v % 4 == 2:
            hap1_muts.append((p0, rb, rb + "TTACG"))
        else:
            hap1_muts.append((p0, ref_seq[p0: p0 + 2], ab + "GGTA"))
            hap2_muts.append((p0, ref_seq[p0: p0 + 2], ab + "GGTA"))

    h1_s, _ = _apply_mutations(ref_seq, hap1_muts)
    h2_s, _ = _apply_mutations(ref_seq, hap2_muts)

    r1_deep = tmp_path / "deep85_R1.fq.gz"
    r2_deep = tmp_path / "deep85_R2.fq.gz"
    _simulate_paired_fastq_from_haps(
        r1_deep, r2_deep, [(h1_s, 0.5), (h2_s, 0.5)], total_depth=90.0, seed=9002, shuffle_reads=True
    )

    rep_adapt = tmp_path / "adapt.html"
    vcf_adapt = tmp_path / "adapt.vcf.gz"
    meta_adapt = RV.run_variationloop_galaxy(
        reads_r1=r1_deep,
        reads_r2=r2_deep,
        sample_name="DEEP_ADAPT",
        ref_fasta=ref_fa,
        adaptive_stop=True,
        threads=2,
        state_dir=tmp_path / "st_adapt",
        out_variants=tmp_path / "adapt.tsv",
        out_vcf=vcf_adapt,
        out_report=rep_adapt,
    )

    vcf_full = tmp_path / "full.vcf.gz"
    meta_full = RV.run_variationloop_galaxy(
        reads_r1=r1_deep,
        reads_r2=r2_deep,
        sample_name="DEEP_ADAPT",
        ref_fasta=ref_fa,
        adaptive_stop=False,
        threads=2,
        state_dir=tmp_path / "st_full",
        out_variants=tmp_path / "full.tsv",
        out_vcf=vcf_full,
        out_report=tmp_path / "full.html",
    )

    sm_a = meta_adapt["summary"]
    sm_f = meta_full["summary"]
    assert sm_a["stop_reason"] == "adaptive_converged", f"Expected early adaptive convergence, got: {sm_a}"
    assert int(sm_a["waves_executed"]) >= 3
    assert float(sm_a["pct_archive_streamed"]) < 85.0, f"Expected <85% archive streamed, got: {sm_a}"
    assert sm_f["stop_reason"] == "archive_exhausted"
    assert float(sm_f["pct_archive_streamed"]) == 100.0

    rep_txt = rep_adapt.read_text(encoding="utf-8")
    assert "adaptive_converged" in rep_txt
    assert "sieve" not in rep_txt.lower()

    _, _, recs_a = _read_vcf_records(vcf_adapt)
    _, _, recs_f = _read_vcf_records(vcf_full)
    map_a = {(r["chrom"], r["pos"], r["ref"], r["alt"]): r["samples"]["DEEP_ADAPT"]["GT"] for r in recs_a if r["filter"] == "PASS"}
    map_f = {(r["chrom"], r["pos"], r["ref"], r["alt"]): r["samples"]["DEEP_ADAPT"]["GT"] for r in recs_f if r["filter"] == "PASS"}
    union_v = set(map_a.keys()) | set(map_f.keys())
    assert len(union_v) >= 14
    concordance = sum(1 for k in union_v if map_a.get(k) == map_f.get(k)) / float(len(union_v))
    assert concordance >= 0.99, f"Adaptive vs full-depth concordance {concordance:.4f} < 0.99 (diff={union_v - (set(map_a) & set(map_f))})"

    # 9B. Compile and run `logan_var_pileup.c` under ASan + UBSan with hostile out-of-bounds / overflow CIGARs
    cc = shutil.which("gcc") or shutil.which("clang")
    if cc:
        c_dir = Path(focaloop.__file__).resolve().parent / "malariavar" / "native"
        asan_bin = tmp_path / "logan_var_pileup_asan"
        comp = subprocess.run(
            [cc, "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
             str(c_dir / "logan_var_pileup.c"), "-lm", "-o", str(asan_bin)],
            capture_output=True, text=True,
        )
        if comp.returncode == 0:
            hostile_sam = (
                f"@SQ\tSN:chrW\tLN:{len(ref_seq)}\n"
                f"1_500\t0\tchrW\t{len(ref_seq) - 5}\t60\t50M\t*\t0\t0\t{'A'*50}\t{'I'*50}\n"
                f"2_500\t0\tchrW\t10\t60\t99999999999999999999M\t*\t0\t0\t{'A'*20}\t{'I'*20}\n"
                f"3_800\t0\tchrW\t100\t60\t40M\t*\t0\t0\t{ref_seq[99:139]}\t{'I'*40}\n"
            ).encode("ascii")
            out_cand = tmp_path / "asan_cand.tsv"
            out_cov = tmp_path / "asan_cov.tsv"
            run_asan = subprocess.run(
                [str(asan_bin), str(ref_fa), "-", str(out_cand), "20", "0.12", "0", str(out_cov), "5.0"],
                input=hostile_sam, capture_output=True,
            )
            assert run_asan.returncode == 0, f"ASan/UBSan error in logan_var_pileup: {run_asan.stderr.decode()}"
            cov_lines = out_cov.read_text(encoding="utf-8").strip().splitlines()
            # 1_500 overhanging contig end is safely clamped to [len-6, len), 2_500 overflow CIGAR is dropped, 3_800 spans [99, 139)
            assert cov_lines == ["chrW\t99\t139\t8", f"chrW\t{len(ref_seq) - 6}\t{len(ref_seq)}\t5"]

        # 9C. Compile and run `varloop_core.c` under ASan + UBSan exercising uint32 counts + 4-way dedup + getters
        harness_c = tmp_path / "asan_harness.c"
        harness_bin = tmp_path / "asan_harness"
        harness_c.write_text(
            """
            #include <assert.h>
            #include <stddef.h>
            #include <stdint.h>
            #include <stdio.h>
            #include <string.h>

            typedef struct vl_acc vl_acc_t;
            extern vl_acc_t *vl_acc_create(
                int32_t n_contigs, const char *names_flat, const int64_t *name_offs,
                const int64_t *lengths, const int64_t *ref_offs, const int64_t *bin_offs,
                const uint8_t *ref_seq, int32_t n_shards, int32_t min_mapq, int32_t min_bq,
                int32_t bin_mapq, int32_t zoom_min_mapq, double max_mm_frac,
                int32_t flt_indel_flank, int32_t flt_clip_flank, int32_t flt_end_trim,
                int32_t flt_mm_win, int32_t flt_mm_n, int32_t capture_informative, int32_t dedup_bits
            );
            extern void vl_acc_destroy(vl_acc_t *acc);
            extern int vl_acc_feed_sam_bytes(vl_acc_t *acc, const uint8_t *buf, size_t n);
            extern int64_t vl_acc_get_dedup_evictions(const vl_acc_t *acc);
            extern double vl_acc_get_mean_rlen(const vl_acc_t *acc);
            extern int64_t vl_acc_extract_contig_candidates(
                const vl_acc_t *acc, int32_t ctg_id, int32_t min_alt, int32_t min_clip,
                int32_t *out_pos0, uint32_t *out_counts4, uint32_t *out_delc,
                uint32_t *out_clipc, uint32_t *out_uncap, uint8_t *out_ref
            );

            int main(void) {
                const char *nm = "c1";
                int64_t noff[2] = {0, 2};
                int64_t clen[1] = {500};
                int64_t roff[1] = {0};
                int64_t boff[2] = {0, 1};
                uint8_t rseq[500];
                memset(rseq, 0, sizeof(rseq)); /* 0 = 'A' */
                vl_acc_t *acc = vl_acc_create(
                    1, nm, noff, clen, roff, boff, rseq,
                    1, 20, 13, 1, 5, 0.2, 0, 6, 3, 0, 0, 1, 10
                );
                assert(acc != NULL);
                const char *r_dup = "q1\\t99\\tc1\\t50\\t60\\t100M\\t=\\t200\\t250\\t"
                    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\\t"
                    "IIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII\\tNM:i:1\\n";
                for (int i = 0; i < 8; i++) {
                    vl_acc_feed_sam_bytes(acc, (const uint8_t *)r_dup, strlen(r_dup));
                }
                assert((int)vl_acc_get_mean_rlen(acc) == 100);
                assert(vl_acc_get_dedup_evictions(acc) == 0);
                int32_t pos[16];
                uint32_t cnt4[64], delc[16], clipc[16], uncap[16];
                uint8_t oref[16];
                int64_t n = vl_acc_extract_contig_candidates(acc, 0, 1, 2, pos, cnt4, delc, clipc, uncap, oref);
                assert(n == 1 && cnt4[1] == 1);
                vl_acc_destroy(acc);
                return 0;
            }
            """,
            encoding="ascii",
        )
        comp_core = subprocess.run(
            [cc, "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
             str(c_dir / "varloop_core.c"), str(harness_c), "-lpthread", "-lm", "-o", str(harness_bin)],
            capture_output=True, text=True,
        )
        assert comp_core.returncode == 0, f"varloop_core ASan compile failed: {comp_core.stderr}"
        run_core = subprocess.run([str(harness_bin)], capture_output=True, text=True)
        assert run_core.returncode == 0, f"varloop_core ASan/UBSan runtime failure: {run_core.stderr}"


# ============================================================================
# 10. Round-2 Audit Fixes: Compact Pages, F1R2/F2R1 Dedup, Cohort AD/WSAF,
#     ODP Mate Pairing, Redirect SSRF, Het Repeat Indels & Trans SNVs
# ============================================================================


def test_10_r2_page_shrink_f1r2_f2r1_dedup_odp_and_ssrf_redirect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    # 10A. Verify vl_page_t shrunk >2.5x below 2.64 MB (< 1 MB per 64 kb page)
    page_sz = int(VG._lib().vl_acc_page_sizeof())
    assert 500_000 < page_sz < 1_000_000, f"Expected compact vl_page_t < 1 MB, got {page_sz} B"

    # 10B. Verify F1R2 (99/147) and F2R1 (163/83) PCR duplicates of the same DNA fragment collide
    ref_seq = _make_non_repetitive_dna(4000, seed=10001)
    fa = tmp_path / "r2_dedup.fa"
    fa.write_text(f">chrP\n{ref_seq}\n", encoding="ascii")
    g = G.from_fasta(fa, need_core=False)
    s_lo = ref_seq[500:600]
    s_hi = ref_seq[700:800]
    q100 = "I" * 100
    f1r2_f2r1_sam = (
        f"mol1\t99\tchrP\t501\t60\t100M\t=\t701\t300\t{s_lo}\t{q100}\tNM:i:0\n"
        f"mol1\t147\tchrP\t701\t60\t100M\t=\t501\t-300\t{s_hi}\t{q100}\tNM:i:0\n"
        f"mol2\t83\tchrP\t701\t60\t100M\t=\t501\t-300\t{s_hi}\t{q100}\tNM:i:0\n"
        f"mol2\t163\tchrP\t501\t60\t100M\t=\t701\t300\t{s_lo}\t{q100}\tNM:i:0\n"
    ).encode("ascii")
    with VG.PagedContigAccumulator(g, VG.DiploidParams(dedup_bits=12, n_shards=1)) as acc_d:
        acc_d.feed_bytes(f1r2_f2r1_sam)
        summ_d = acc_d.summary()
    assert int(summ_d["stats"][2]) == 2, f"Expected 2 unique mates retained, got {summ_d['stats']}"
    assert int(summ_d["stats"][10]) == 2, f"Expected F2R1 mates skipped as PCR duplicates of F1R2, got {summ_d['stats']}"

    # 10C. Verify _materialize_odp_paired skips orphan unpaired spots cleanly and rejects single-end streams
    fake_bin = tmp_path / "odp_bin"
    fake_bin.mkdir(parents=True, exist_ok=True)
    fake_xsra = fake_bin / "xsra"
    fake_xsra.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "acc = sys.argv[2]\n"
        "if acc == 'SRR999001':\n"
        "    # Single-end stream: 0 paired spots -> must raise RuntimeError\n"
        "    for i in range(1, 5):\n"
        "        sys.stdout.write(f'@{acc}.{i}.1\\nACGTACGTACGT\\n+\\nIIIIIIIIIIII\\n')\n"
        "else:\n"
        "    # Paired stream with an orphan technical/filtered single-segment spot #2 in the middle!\n"
        "    sys.stdout.write(f'@{acc}.1.1\\nAAAAACCCCCGGGGG\\n+\\nIIIIIIIIIIIIIII\\n')\n"
        "    sys.stdout.write(f'@{acc}.1.2\\nTTTTTGGGGGCCCCC\\n+\\nIIIIIIIIIIIIIII\\n')\n"
        "    sys.stdout.write(f'@{acc}.2.1\\nCCCCCCCCCCCCCCC\\n+\\nIIIIIIIIIIIIIII\\n')\n"
        "    sys.stdout.write(f'@{acc}.3.1\\nGGGGGAAAAATTTTT\\n+\\nIIIIIIIIIIIIIII\\n')\n"
        "    sys.stdout.write(f'@{acc}.3.2\\nCCCCCTTTTTAAAAA\\n+\\nIIIIIIIIIIIIIII\\n')\n",
        encoding="utf-8",
    )
    fake_xsra.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ.get('PATH', '')}")

    with pytest.raises(RuntimeError, match="0 paired spots"):
        RV._materialize_odp_paired("SRR999001", tmp_path / "se1.fq.gz", tmp_path / "se2.fq.gz", threads=1)

    r1_odp, r2_odp = RV._materialize_odp_paired("SRR999002", tmp_path / "pe1.fq.gz", tmp_path / "pe2.fq.gz", threads=1)
    with gzip.open(r1_odp, "rt", encoding="ascii") as f1, gzip.open(r2_odp, "rt", encoding="ascii") as f2:
        l1 = [x.strip() for x in f1.readlines()]
        l2 = [x.strip() for x in f2.readlines()]
    assert [l1[0], l1[4]] == ["@SRR999002.1/1", "@SRR999002.3/1"]
    assert [l2[0], l2[4]] == ["@SRR999002.1/2", "@SRR999002.3/2"]
    assert [l1[1], l1[5]] == ["AAAAACCCCCGGGGG", "GGGGGAAAAATTTTT"]
    assert [l2[1], l2[5]] == ["TTTTTGGGGGCCCCC", "CCCCCTTTTTAAAAA"]

    # 10D. Verify HTTP redirect to loopback is blocked by _open_ssrf_checked_response when allow_local=False
    class _RedirHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:9/secret")
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _RedirHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        orig_chk = None
        from focaloop import runners_expression as RE_MOD

        orig_chk = RE_MOD._check_remote_url_ssrf
        calls_seen: list[str] = []

        def _mock_ssrf(u: str, **kw):
            calls_seen.append(u)
            if u.endswith("/start"):
                return
            return orig_chk(u, **kw)

        monkeypatch.setattr(RE_MOD, "_check_remote_url_ssrf", _mock_ssrf)
        with pytest.raises(ValueError, match="loopback"):
            RV._materialize_remote_input(
                f"http://127.0.0.1:{port}/start",
                tmp_path / "redir_out.fq.gz",
                "remote_fastq",
                retries=1,
                allow_local=False,
            )
        assert len(calls_seen) == 2 and calls_seen[1].startswith("http://127.0.0.1:9/secret")
    finally:
        srv.shutdown()


def test_11_r2_cohort_subthreshold_alt_strandbias_and_del_trans_snv(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    # 11A. 2-sample cohort VCF where Sample A is PASS at 3 sites (SNV1, SNV2, INDEL1) and Sample B has:
    #   - 10/86 sub-threshold alt reads at SNV1 -> GT=./., AD=76,10, WSAF=0.1163 + in site_nocalls.parquet
    #   - StrandBias filtered alt reads at SNV2 -> GT=./., exact AD/WSAF preserved + in site_nocalls.parquet, merged FILTER=PASS
    #   - Clean 30x depth at INDEL1 -> GT=0/0, AD=., WSAF=. (never fabricated AD=dp,0!)
    ref_seq = _make_non_repetitive_dna(10000, seed=11001)
    ref_fa = tmp_path / "coh_r2.fa"
    ref_fa.write_text(f">chrM\n{ref_seq}\n", encoding="ascii")

    p0_sub = 2000
    p0_sb = 5000
    p0_ind = 7800
    alt_sub = next(b for b in "ACGT" if b != ref_seq[p0_sub])
    alt_sb = next(b for b in "ACGT" if b != ref_seq[p0_sb])
    ins_alt = ref_seq[p0_ind] + "GTACA"

    hap_a, _ = _apply_mutations(
        ref_seq,
        [
            (p0_sub, ref_seq[p0_sub], alt_sub),
            (p0_sb, ref_seq[p0_sb], alt_sb),
            (p0_ind, ref_seq[p0_ind], ins_alt),
        ],
    )
    a_r1, a_r2 = tmp_path / "sampA_R1.fq.gz", tmp_path / "sampA_R2.fq.gz"
    _simulate_paired_fastq_from_haps(a_r1, a_r2, [(hap_a, 1.0)], total_depth=36.0, seed=11002)

    # Craft Sample B BAM so exact read counts & strand orientations at p0_sub (76 ref + 10 alt) and p0_sb (StrandBias) are deterministic!
    g = G.from_fasta(ref_fa, need_core=False)
    sam_b = [f"@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chrM\tLN:{len(ref_seq)}"]
    rid = 1
    q150 = "I" * 150
    # Background 30x clean reference across chrM except around p0_sub and p0_sb
    for s0 in range(0, len(ref_seq) - 420, 10):
        if abs((s0 + 75) - p0_sub) < 220 or abs((s0 + 75) - p0_sb) < 220:
            continue
        sam_b.append(f"bg{rid}\t99\tchrM\t{s0 + 1}\t60\t150M\t=\t{s0 + 251}\t400\t{ref_seq[s0:s0+150]}\t{q150}\tNM:i:0")
        rid += 1
    # At p0_sub: 76 ref reads + 10 alt reads (both strands balanced -> 11.6% sub-threshold mosaic, uncalled in diploid)
    for k in range(86):
        is_alt = k < 10
        off = p0_sub - 70 + (k % 25)
        b_ch = alt_sub if is_alt else ref_seq[p0_sub]
        s_rd = ref_seq[off:p0_sub] + b_ch + ref_seq[p0_sub + 1: off + 150]
        flg = 99 if (k % 2 == 0) else 147
        pnext = (off + 240) if flg == 99 else (off - 240)
        tlen = 390 if flg == 99 else -390
        sam_b.append(f"sub{k}\t{flg}\tchrM\t{off + 1}\t60\t150M\t=\t{pnext + 1}\t{tlen}\t{s_rd}\t{q150}\tNM:i:{1 if is_alt else 0}")
    # At p0_sb: 40 ref reads (20 fwd + 20 rev) + 32 alt reads ALL forward (FS > 60 -> FILTER=StrandBias in diploid!)
    for k in range(40):
        off = p0_sb - 70 + (k % 25)
        s_rd = ref_seq[off:off + 150]
        flg = 99 if (k % 2 == 0) else 147
        pnext = (off + 240) if flg == 99 else (off - 240)
        tlen = 390 if flg == 99 else -390
        sam_b.append(f"sbr{k}\t{flg}\tchrM\t{off + 1}\t60\t150M\t=\t{pnext + 1}\t{tlen}\t{s_rd}\t{q150}\tNM:i:0")
    for k in range(32):
        off = p0_sb - 65 + (k % 25)
        s_rd = ref_seq[off:p0_sb] + alt_sb + ref_seq[p0_sb + 1: off + 150]
        sam_b.append(f"sba{k}\t99\tchrM\t{off + 1}\t60\t150M\t=\t{off + 241}\t390\t{s_rd}\t{q150}\tNM:i:1")

    bam_a = tmp_path / "sampA.bam"
    bam_b = tmp_path / "sampB.bam"
    subprocess.run(["bwa", "index", str(ref_fa)], check=True, capture_output=True)
    subprocess.run(
        f"bwa mem -t 2 {ref_fa} {a_r1} {a_r2} | samtools sort -o {bam_a}",
        shell=True, check=True,
    )
    subprocess.run(["samtools", "index", str(bam_a)], check=True)
    p_sort = subprocess.Popen(["samtools", "sort", "-o", str(bam_b)], stdin=subprocess.PIPE)
    assert p_sort.stdin is not None
    p_sort.stdin.write(("\n".join(sam_b) + "\n").encode("ascii"))
    p_sort.stdin.close()
    assert p_sort.wait() == 0
    subprocess.run(["samtools", "index", str(bam_b)], check=True)

    st_r2 = tmp_path / "st_coh_r2"
    merged_r2 = tmp_path / "coh_r2.vcf.gz"
    RV.run_variationloop_galaxy(
        bam_path=[bam_a, bam_b],
        bam_ids=["SampleA", "SampleB"],
        ref_fasta=ref_fa,
        ploidy="diploid",
        dedup="off",
        threads=2,
        state_dir=st_r2,
        out_variants=tmp_path / "coh_r2.tsv",
        out_vcf=merged_r2,
        out_report=tmp_path / "coh_r2.html",
    )

    nc_df = pq.read_table(st_r2 / "site_nocalls.parquet").to_pandas()
    _, samples, recs = _read_vcf_records(merged_r2)
    assert samples == ["SampleA", "SampleB"]
    by_pos = {r["pos"]: r for r in recs}
    assert {p0_sub + 1, p0_sb + 1, p0_ind + 1}.issubset(by_pos.keys()), f"Missing expected sites: {by_pos.keys()}"

    # Check 10/86 sub-threshold alt site on SampleB
    r_sub = by_pos[p0_sub + 1]
    sb_sub = r_sub["samples"]["SampleB"]
    assert sb_sub["GT"] == "./.", f"10/86 mosaic alt reads must not be called 0/0: {sb_sub}"
    assert sb_sub["AD"] == "76,10", f"Expected exact AD=76,10 on SampleB, got {sb_sub}"
    assert abs(float(sb_sub["WSAF"]) - (10.0 / 86.0)) < 0.002
    assert "SampleB" in set(nc_df[nc_df["pos"] == p0_sub + 1]["sample_id"])

    # Check StrandBias filtered site on SampleB
    r_sb = by_pos[p0_sb + 1]
    assert r_sb["filter"] == "PASS", f"SampleA PASS site must remain PASS under -F x merge: {r_sb}"
    sb_sb = r_sb["samples"]["SampleB"]
    assert sb_sb["GT"] == "./.", f"StrandBias site on SampleB must be masked to ./.: {sb_sb}"
    assert sb_sb["AD"] == "40,32", f"Expected exact AD=40,32 preserved at StrandBias site, got {sb_sb}"
    assert abs(float(sb_sb["WSAF"]) - (32.0 / 72.0)) < 0.002
    assert "SampleB" in set(nc_df[nc_df["pos"] == p0_sb + 1]["sample_id"])

    # Check indel depth-mask hom-ref fill on SampleB: never invent AD=dp,0 or WSAF=0.0000
    r_ind = by_pos[p0_ind + 1]
    sb_ind = r_ind["samples"]["SampleB"]
    assert sb_ind["GT"] == "0/0"
    assert sb_ind["AD"] == "." and sb_ind["WSAF"] == ".", f"Indel depth-mask fill must not invent AD/WSAF: {sb_ind}"

    # 11B. Verify 20x heterozygous STR indel + 0/1 deletion with trans SNV + haploid WSAF under spanning deletion
    base_d = list(_make_non_repetitive_dna(9000, seed=11009))
    base_d[2500:2521] = list("G" + "AT" * 10)
    ref_d = "".join(base_d)
    fa_d = tmp_path / "del_trans.fa"
    fa_d.write_text(f">chrT\n{ref_d}\n", encoding="ascii")
    g_d = G.from_fasta(fa_d, need_core=False)

    del_pos0 = 5500
    snv_in_del = 5508
    alt_trans = next(b for b in "ACGT" if b != ref_d[snv_in_del])
    h1_d, _ = _apply_mutations(
        ref_d,
        [
            (2500, "GATAT", "G"),
            (del_pos0, ref_d[del_pos0: del_pos0 + 16], ref_d[del_pos0]),
        ],
    )
    h2_d, _ = _apply_mutations(ref_d, [(snv_in_del, ref_d[snv_in_del], alt_trans)])
    d_r1, d_r2 = tmp_path / "dt_R1.fq.gz", tmp_path / "dt_R2.fq.gz"
    _simulate_paired_fastq_from_haps(d_r1, d_r2, [(h1_d, 0.5), (h2_d, 0.5)], total_depth=24.0, seed=11010)

    dt_vcf = tmp_path / "dt.vcf.gz"
    VG.run_varloop_fastq(
        g_d, fa_d, d_r1, d_r2, dt_vcf,
        params=VG.DiploidParams(enable_reassembly=True, dedup_bits=0, ploidy="diploid"),
        map_threads=2, sample="DT20X", adaptive_stop=False,
    )
    _, _, dt_recs = _read_vcf_records(dt_vcf)
    str_calls = [r for r in dt_recs if 2495 <= r["pos"] <= 2525]
    assert len(str_calls) == 1 and str_calls[0]["samples"]["DT20X"]["GT"] == "0/1", f"20x het STR indel mis-genotyped: {str_calls}"
    del_calls = [r for r in dt_recs if r["pos"] == del_pos0 + 1 and len(r["ref"]) == 16]
    trans_snv_calls = [r for r in dt_recs if r["pos"] == snv_in_del + 1 and r["alt"] == alt_trans]
    assert len(del_calls) == 1 and del_calls[0]["samples"]["DT20X"]["GT"] == "0/1", f"Missing 0/1 15-bp deletion: {dt_recs}"
    assert len(trans_snv_calls) == 1 and trans_snv_calls[0]["samples"]["DT20X"]["GT"] == "0/1", (
        f"Trans SNV on intact homolog inside 0/1 deletion was wrongly deleted: {dt_recs}"
    )

    # Haploid mixture: 60% deletion clone + 40% trans-SNV clone -> SNV WSAF must be ~0.40 (not 1.00!)
    hp_vcf = tmp_path / "dt_hap.vcf.gz"
    VG.run_varloop_fastq(
        g_d, fa_d, d_r1, d_r2, hp_vcf,
        params=VG.DiploidParams(enable_reassembly=True, dedup_bits=0, ploidy="haploid", haploid_min_wsaf=0.20),
        map_threads=2, sample="DTHAP", adaptive_stop=False,
    )
    _, _, hp_recs = _read_vcf_records(hp_vcf)
    hp_snv = [r for r in hp_recs if r["pos"] == snv_in_del + 1 and r["alt"] == alt_trans]
    assert len(hp_snv) == 1, f"Haploid trans SNV under partial deletion missing: {hp_recs}"
    ws_hp = float(hp_snv[0]["samples"]["DTHAP"]["WSAF"])
    assert 0.25 <= ws_hp <= 0.75, f"Haploid SNV WSAF ignored spanning deletion depth (got {ws_hp}): {hp_snv}"


# ============================================================================
# 12. Round-3 Audit Fixes: 0-Based xsra Pairing & Auto-Layout, 300x Diploid
#     AD==DP Scaling, Bounded Cohort Lookup Memory, Uncalled Indel/DP6 Nocalls,
#     and Per-Hop Redirect SSRF Blocking
# ============================================================================


def test_12_r3_xsra_0based_highdepth_300x_cohort_memory_and_ssrf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ctypes
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import tracemalloc
    from focaloop.malariavar.native import _loader as NL
    from focaloop.malariavar import streamer as ST

    # 12A. Realistic 0-based `xsra` (`@SRR123456.1.0` / `@SRR123456.1.1`) pairing + auto-layout + pla_sieve
    assert ST.parse_fastq_spot_header("@SRR123456.1.0 length=150") == ("SRR123456.1", 0, "dot")
    assert ST.parse_fastq_spot_header("@SRR123456.1.1 length=150") == ("SRR123456.1", 1, "dot")
    assert ST.parse_fastq_spot_header("@SRR123456.1.2 length=150") == ("SRR123456.1", 2, "dot")
    assert ST.parse_fastq_spot_header("@frag99/1 extra") == ("frag99", 1, "slash")
    assert ST.parse_fastq_spot_header("@frag99/2 extra") == ("frag99", 2, "slash")

    pe_0based_lines = [
        "@SRR123456.1.0\nAAAAACCCCCGGGGGTTTTT\n+\nIIIIIIIIIIIIIIIIIIII\n",
        "@SRR123456.1.1\nTTTTTGGGGGCCCCCAAAAA\n+\nIIIIIIIIIIIIIIIIIIII\n",
        "@SRR123456.2.0\nCCCCCGGGGCTTTTAAAAAT\n+\nIIIIIIIIIIIIIIIIIIII\n",
        "@SRR123456.2.1\nATTTTAAAAGCCCCGGGGGA\n+\nIIIIIIIIIIIIIIIIIIII\n",
    ]
    se_0based_lines = [
        "@SRR123456.1.0\nAAAAACCCCCGGGGGTTTTT\n+\nIIIIIIIIIIIIIIIIIIII\n",
        "@SRR123456.2.0\nCCCCCGGGGCTTTTAAAAAT\n+\nIIIIIIIIIIIIIIIIIIII\n",
        "@SRR123456.3.0\nGGGGGTTTTTAAAAACCCCC\n+\nIIIIIIIIIIIIIIIIIIII\n",
    ]
    assert ST.is_interleaved_paired_fastq("".join(pe_0based_lines).splitlines(True)) is True
    assert ST.is_interleaved_paired_fastq("".join(se_0based_lines).splitlines(True)) is False

    fake_bin = tmp_path / "r3_xsra_bin"
    fake_bin.mkdir(parents=True, exist_ok=True)
    fake_xsra = fake_bin / "xsra"
    fake_xsra.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "acc = [a for a in sys.argv[1:] if a.startswith(('SRR', 'ERR', 'DRR'))][0]\n"
        "if acc == 'SRR123456':\n"
        "    # Realistic 0-based xsra paired output (9 paired spots + 1 technical single-segment spot #5)\n"
        "    for idx in range(1, 11):\n"
        "        sys.stdout.write(f'@{acc}.{idx}.0 length=32\\n' + ('ACGTACGT' * 4) + '\\n+\\n' + ('I' * 32) + '\\n')\n"
        "        if idx != 5:\n"
        "            sys.stdout.write(f'@{acc}.{idx}.1 length=32\\n' + ('TGCATGCA' * 4) + '\\n+\\n' + ('I' * 32) + '\\n')\n"
        "elif acc == 'SRR123457':\n"
        "    # Realistic 0-based xsra single-end output (.0 only)\n"
        "    for idx in range(1, 6):\n"
        "        sys.stdout.write(f'@{acc}.{idx}.0 length=32\\n' + ('ACGTACGT' * 4) + '\\n+\\n' + ('I' * 32) + '\\n')\n"
        "else:\n"
        "    # Corrupted stream with <80% paired spots (1 paired + 55 orphans >= 50 records)\n"
        "    sys.stdout.write(f'@{acc}.1.0\\n' + ('ACGT' * 8) + '\\n+\\n' + ('I' * 32) + '\\n')\n"
        "    sys.stdout.write(f'@{acc}.1.1\\n' + ('TGCA' * 8) + '\\n+\\n' + ('I' * 32) + '\\n')\n"
        "    for idx in range(2, 57):\n"
        "        sys.stdout.write(f'@{acc}.{idx}.0\\n' + ('CCCC' * 8) + '\\n+\\n' + ('I' * 32) + '\\n')\n",
        encoding="utf-8",
    )
    fake_xsra.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ.get('PATH', '')}")

    odp_stats: dict = {}
    r1_0b, r2_0b = RV._materialize_odp_paired(
        "SRR123456", tmp_path / "srr0_R1.fq.gz", tmp_path / "srr0_R2.fq.gz", threads=1, stats_out=odp_stats
    )
    assert odp_stats["odp_pairs_emitted"] == 9 and odp_stats["odp_orphan_records"] == 1
    with gzip.open(r1_0b, "rt", encoding="ascii") as f1, gzip.open(r2_0b, "rt", encoding="ascii") as f2:
        h1_list = [ln.strip() for i, ln in enumerate(f1) if i % 4 == 0]
        h2_list = [ln.strip() for i, ln in enumerate(f2) if i % 4 == 0]
    assert len(h1_list) == 9 and h1_list[0] == "@SRR123456.1/1" and h2_list[0] == "@SRR123456.1/2"
    assert "@SRR123456.5/1" not in h1_list

    with pytest.raises(RuntimeError, match="0 paired spots"):
        RV._materialize_odp_paired("SRR123457", tmp_path / "se0_1.fq.gz", tmp_path / "se0_2.fq.gz", threads=1)
    with pytest.raises(RuntimeError, match="paired"):
        RV._materialize_odp_paired("SRR123458", tmp_path / "bad0_1.fq.gz", tmp_path / "bad0_2.fq.gz", threads=1)

    with ST.OdpXsra("SRR123456", layout="auto") as s_pe:
        assert s_pe.paired is True
        raw_pe_stream = b"".join(iter(lambda: s_pe.read(65536), b""))
    assert raw_pe_stream.count(b"\n@\n"[1:2]) >= 19  # 19 FASTQ records (9 pairs + 1 orphan)

    with ST.OdpXsra("SRR123457", layout="auto") as s_se:
        assert s_se.paired is False
        raw_se_stream = b"".join(iter(lambda: s_se.read(65536), b""))
    assert raw_se_stream.startswith(b"@SRR123457.1.0")

    # Verify pla_sieve.c C kernel (`pla_fastq_block` + Numba `K._stem_len`) pairs 0-based @SRR123456.1.0 / @SRR123456.1.1 stems
    from focaloop.malariavar import pla_sieve as PS

    bait_seq = _make_non_repetitive_dna(80, seed=12099)
    nonbait_seq = "TTTTTTTT" * 10
    sync_keys = np.unique(PS.extract_open_syncmers_u64(bait_seq, use_splitmix=True))
    with PS.PLAIndex.build(sync_keys, use_splitmix_syncmer=True) as pla_idx:
        ilv_0based = (
            f"@SRR123456.1.0 length=80\n{bait_seq}\n+\n{'I'*80}\n"
            f"@SRR123456.1.1 length=80\n{nonbait_seq}\n+\n{'I'*80}\n"
        ).encode("ascii")
        buf_u8 = np.frombuffer(ilv_0based, dtype=np.uint8)
        out_u8 = np.empty(len(ilv_0based) * 2, dtype=np.uint8)
        st_arr = np.zeros(12, dtype=np.int64)
        qh_arr = np.zeros(128, dtype=np.int64)
        used_b, out_o, out_spot = pla_idx.fastq_block(
            buf_u8, len(buf_u8), out_u8, 0, (1 << 64) - 1, 1, 1, st_arr, qh_arr, K.ADAPTER, 20
        )
        assert used_b == len(buf_u8) and out_spot == 1 and int(st_arr[5]) == 0
        emitted_fq = out_u8[:out_o].tobytes().decode("ascii")
        assert bait_seq in emitted_fq and nonbait_seq in emitted_fq

    # 12B. 300x High-Depth Diploid Reassembly: 1/1 WSAF ~ 1.0, 0/1 WSAF ~ 0.5, sum(AD) == DP, cis vs trans SNVs
    ref_hd = _make_non_repetitive_dna(10500, seed=12001)
    fa_hd = tmp_path / "hd300.fa"
    fa_hd.write_text(f">chrHD\n{ref_hd}\n", encoding="ascii")
    g_hd = G.from_fasta(fa_hd, need_core=False)

    p_hom_ins = 2000
    p_het_del = 4500
    p_cis_blk = 6800
    p_cpx_blk = 8400
    cis_snv_b = next(b for b in "ACGT" if b != ref_hd[p_cis_blk])
    # Complex 5-bp -> 7-bp event on hap1 at 8400..8405, plus distinct trans SNV on hap2 at 8402!
    cpx_ref = ref_hd[p_cpx_blk: p_cpx_blk + 5]
    cpx_b0 = next(b for b in "ACGT" if b != cpx_ref[0])
    cpx_b4 = next(b for b in "ACGT" if b != cpx_ref[4])
    cpx_alt_h1 = cpx_b0 + cpx_ref[1:4] + cpx_b4 + "GG"
    trans_b_h2 = next(b for b in "ACGT" if b != cpx_ref[2])

    h1_hd, _ = _apply_mutations(
        ref_hd,
        [
            (p_hom_ins, ref_hd[p_hom_ins], ref_hd[p_hom_ins] + "CATGATC"),
            (p_het_del, ref_hd[p_het_del: p_het_del + 7], ref_hd[p_het_del]),
            (p_cis_blk, ref_hd[p_cis_blk: p_cis_blk + 10], cis_snv_b + ref_hd[p_cis_blk + 1: p_cis_blk + 3]),
            (p_cpx_blk, cpx_ref, cpx_alt_h1),
        ],
    )
    h2_hd, _ = _apply_mutations(
        ref_hd,
        [
            (p_hom_ins, ref_hd[p_hom_ins], ref_hd[p_hom_ins] + "CATGATC"),
            (p_cpx_blk + 2, ref_hd[p_cpx_blk + 2], trans_b_h2),
        ],
    )
    hd_r1 = tmp_path / "hd300_R1.fq.gz"
    hd_r2 = tmp_path / "hd300_R2.fq.gz"
    _simulate_paired_fastq_from_haps(
        hd_r1, hd_r2, [(h1_hd, 0.5), (h2_hd, 0.5)], total_depth=305.0, seed=12002
    )
    hd_vcf = tmp_path / "hd300.vcf.gz"
    VG.run_varloop_fastq(
        g_hd, fa_hd, hd_r1, hd_r2, hd_vcf,
        params=VG.DiploidParams(enable_reassembly=True, dedup_bits=0, ploidy="diploid"),
        map_threads=2, sample="DIP300", adaptive_stop=False,
    )
    _, _, hd_recs = _read_vcf_records(hd_vcf)
    hom_ins_recs = [r for r in hd_recs if abs(r["pos"] - (p_hom_ins + 1)) <= 5 and len(r["alt"]) > len(r["ref"])]
    assert len(hom_ins_recs) == 1, f"Expected single 300x 1/1 insertion, got: {hom_ins_recs}"
    s_hom = hom_ins_recs[0]["samples"]["DIP300"]
    ad_hom = [int(x) for x in s_hom["AD"].split(",")]
    dp_hom = int(s_hom["DP"])
    assert s_hom["GT"] == "1/1"
    assert dp_hom >= 240 and sum(ad_hom) == dp_hom and ad_hom[1] >= 230
    assert float(s_hom["WSAF"]) >= 0.95, f"300x 1/1 WSAF deflated: {s_hom}"

    het_del_recs = [r for r in hd_recs if abs(r["pos"] - (p_het_del + 1)) <= 5 and len(r["ref"]) > len(r["alt"])]
    assert len(het_del_recs) == 1, f"Expected single 300x 0/1 deletion, got: {het_del_recs}"
    s_het = het_del_recs[0]["samples"]["DIP300"]
    ad_het = [int(x) for x in s_het["AD"].split(",")]
    dp_het = int(s_het["DP"])
    assert s_het["GT"] == "0/1"
    assert dp_het >= 240 and sum(ad_het) == dp_het
    assert 0.40 <= float(s_het["WSAF"]) <= 0.60, f"300x 0/1 WSAF out of range: {s_het}"

    cis_window = [r for r in hd_recs if p_cis_blk - 2 <= r["pos"] <= p_cis_blk + 15]
    assert len(cis_window) == 1, f"Duplicate cis SNV leaked alongside cis deletion/complex event: {cis_window}"

    cpx_window = [r for r in hd_recs if p_cpx_blk <= r["pos"] <= p_cpx_blk + 8]
    assert any(r["pos"] == p_cpx_blk + 3 and r["alt"] == trans_b_h2 and r["samples"]["DIP300"]["GT"] == "0/1" for r in cpx_window), (
        f"Trans SNV on homologous haplotype inside 0/1 complex variant was lost: {cpx_window}"
    )

    # 12C. Bounded Cohort Lookup Memory (< 5 MiB for 100k sites) + Uncalled Indel / DP6 1-Alt / Filtered-Only / FS Strip
    cov_tsv = tmp_path / "cov_100k.tsv"
    cov_tsv.write_text("chr1\t0\t2000000\t30\n", encoding="ascii")
    pre_100k = {"chr1": np.arange(0, 1_500_000, 15, dtype=np.int32)}  # 100,000 sorted int32 cohort sites
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()
    lookup_100k = RV._SampleCoverageLookup(None, cov_tsv, 5, preindexed_sites=pre_100k)
    snap_after = tracemalloc.take_snapshot()
    tracemalloc.stop()
    retained_bytes = sum(st.size_diff for st in snap_after.compare_to(snap_before, "lineno") if st.size_diff > 0)
    assert retained_bytes < 5 * 1024 * 1024, f"_SampleCoverageLookup retained {retained_bytes} B (>5 MiB) for 100k sites!"
    assert lookup_100k.site_evidence_with_indel("chr1", 15)[:2] == (True, 30)

    ref_coh = _make_non_repetitive_dna(10000, seed=12011)
    fa_coh = tmp_path / "coh_r3.fa"
    fa_coh.write_text(f">chrC3\n{ref_coh}\n", encoding="ascii")
    p_ins3 = 1800
    p_del3 = 3800
    p_dp6 = 5800
    p_sb_pass = 7400
    p_flt_only = 8900
    alt_dp6 = next(b for b in "ACGT" if b != ref_coh[p_dp6])
    alt_sbp = next(b for b in "ACGT" if b != ref_coh[p_sb_pass])
    alt_flo = next(b for b in "ACGT" if b != ref_coh[p_flt_only])

    hap_ca, _ = _apply_mutations(
        ref_coh,
        [
            (p_ins3, ref_coh[p_ins3], ref_coh[p_ins3] + "GTTCA"),
            (p_del3, ref_coh[p_del3: p_del3 + 6], ref_coh[p_del3]),
            (p_dp6, ref_coh[p_dp6], alt_dp6),
            (p_sb_pass, ref_coh[p_sb_pass], alt_sbp),
        ],
    )
    ca_r1, ca_r2 = tmp_path / "ca_R1.fq.gz", tmp_path / "ca_R2.fq.gz"
    _simulate_paired_fastq_from_haps(ca_r1, ca_r2, [(hap_ca, 1.0)], total_depth=36.0, seed=12012)

    q150 = "I" * 150
    sam_b3 = [f"@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chrC3\tLN:{len(ref_coh)}"]
    sam_c3 = [f"@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chrC3\tLN:{len(ref_coh)}"]
    # Sample B: 30x clean everywhere except:
    #  - p_ins3: 26 ref + 4 5-bp GTTCA insertion reads (uncalled ~13% indel!)
    #  - p_del3: 26 ref + 4 5-bp deletion reads (uncalled ~13% indel!)
    #  - p_dp6: ONLY 5 ref + 1 alt reads (DP=6 with 1 alt -> ll_00 < ll_01 -> must be ./.!)
    for s0 in range(0, len(ref_coh) - 420, 10):
        mid = s0 + 75
        if min(abs(mid - p_ins3), abs(mid - p_del3), abs(mid - p_dp6)) < 220:
            continue
        sam_b3.append(f"bbg{s0}\t99\tchrC3\t{s0 + 1}\t60\t150M\t=\t{s0 + 241}\t390\t{ref_coh[s0:s0+150]}\t{q150}\tNM:i:0")
    for k in range(30):
        off_i = p_ins3 - 65 + (k % 20)
        flg = 99 if k % 2 == 0 else 147
        pnx = (off_i + 240) if flg == 99 else (off_i - 240)
        tln = 390 if flg == 99 else -390
        if k < 4:
            left_len = (p_ins3 + 1) - off_i
            right_len = 150 - left_len - 5
            seq_i = ref_coh[off_i: p_ins3 + 1] + "GTTCA" + ref_coh[p_ins3 + 1: p_ins3 + 1 + right_len]
            sam_b3.append(f"bins{k}\t{flg}\tchrC3\t{off_i + 1}\t60\t{left_len}M5I{right_len}M\t=\t{pnx + 1}\t{tln}\t{seq_i}\t{q150}\tNM:i:5")
        else:
            sam_b3.append(f"bins{k}\t{flg}\tchrC3\t{off_i + 1}\t60\t150M\t=\t{pnx + 1}\t{tln}\t{ref_coh[off_i:off_i+150]}\t{q150}\tNM:i:0")

        off_d = p_del3 - 65 + (k % 20)
        pnx_d = (off_d + 240) if flg == 99 else (off_d - 240)
        if k < 4:
            left_d = (p_del3 + 1) - off_d
            right_d = 150 - left_d
            seq_d = ref_coh[off_d: p_del3 + 1] + ref_coh[p_del3 + 6: p_del3 + 6 + right_d]
            sam_b3.append(f"bdel{k}\t{flg}\tchrC3\t{off_d + 1}\t60\t{left_d}M5D{right_d}M\t=\t{pnx_d + 1}\t{tln}\t{seq_d}\t{q150}\tNM:i:5")
        else:
            sam_b3.append(f"bdel{k}\t{flg}\tchrC3\t{off_d + 1}\t60\t150M\t=\t{pnx_d + 1}\t{tln}\t{ref_coh[off_d:off_d+150]}\t{q150}\tNM:i:0")

    for k in range(6):
        off_6 = p_dp6 - 65 + k * 5
        flg = 99 if k % 2 == 0 else 147
        pnx_6 = (off_6 + 240) if flg == 99 else (off_6 - 240)
        tln = 390 if flg == 99 else -390
        b6 = alt_dp6 if k == 0 else ref_coh[p_dp6]
        seq_6 = ref_coh[off_6:p_dp6] + b6 + ref_coh[p_dp6 + 1: off_6 + 150]
        sam_b3.append(f"bdp6_{k}\t{flg}\tchrC3\t{off_6 + 1}\t60\t150M\t=\t{pnx_6 + 1}\t{tln}\t{seq_6}\t{q150}\tNM:i:{1 if k == 0 else 0}")

    # Sample C: 30x clean everywhere except StrandBias alt reads at BOTH p_sb_pass (shared with PASS Sample A) and p_flt_only (unique to C)
    for s0 in range(0, len(ref_coh) - 420, 10):
        mid = s0 + 75
        if min(abs(mid - p_sb_pass), abs(mid - p_flt_only)) < 220:
            continue
        sam_c3.append(f"cbg{s0}\t99\tchrC3\t{s0 + 1}\t60\t150M\t=\t{s0 + 241}\t390\t{ref_coh[s0:s0+150]}\t{q150}\tNM:i:0")
    for p_sb_t, alt_t, tag in ((p_sb_pass, alt_sbp, "csbp"), (p_flt_only, alt_flo, "cflo")):
        for k in range(40):
            off = p_sb_t - 70 + (k % 25)
            flg = 99 if k % 2 == 0 else 147
            pnx = (off + 240) if flg == 99 else (off - 240)
            tln = 390 if flg == 99 else -390
            sam_c3.append(f"{tag}_r{k}\t{flg}\tchrC3\t{off + 1}\t60\t150M\t=\t{pnx + 1}\t{tln}\t{ref_coh[off:off+150]}\t{q150}\tNM:i:0")
        for k in range(32):
            off = p_sb_t - 65 + (k % 25)
            seq_a = ref_coh[off:p_sb_t] + alt_t + ref_coh[p_sb_t + 1: off + 150]
            sam_c3.append(f"{tag}_a{k}\t99\tchrC3\t{off + 1}\t60\t150M\t=\t{off + 241}\t390\t{seq_a}\t{q150}\tNM:i:1")

    bam_ca = tmp_path / "ca.bam"
    bam_b3 = tmp_path / "b3.bam"
    bam_c3 = tmp_path / "c3.bam"
    subprocess.run(["bwa", "index", str(fa_coh)], check=True, capture_output=True)
    subprocess.run(f"bwa mem -t 2 {fa_coh} {ca_r1} {ca_r2} | samtools sort -o {bam_ca}", shell=True, check=True)
    subprocess.run(["samtools", "index", str(bam_ca)], check=True)
    for bam_out, sam_lines in ((bam_b3, sam_b3), (bam_c3, sam_c3)):
        ps = subprocess.Popen(["samtools", "sort", "-o", str(bam_out)], stdin=subprocess.PIPE)
        assert ps.stdin is not None
        ps.stdin.write(("\n".join(sam_lines) + "\n").encode("ascii"))
        ps.stdin.close()
        assert ps.wait() == 0
        subprocess.run(["samtools", "index", str(bam_out)], check=True)

    st_c3 = tmp_path / "st_coh_r3"
    vcf_c3 = tmp_path / "coh_r3.vcf.gz"
    RV.run_variationloop_galaxy(
        bam_path=[bam_ca, bam_b3, bam_c3],
        bam_ids=["CarrierA", "SampleB", "SampleC"],
        ref_fasta=fa_coh,
        ploidy="diploid",
        dedup="off",
        threads=2,
        state_dir=st_c3,
        out_variants=tmp_path / "coh_r3.tsv",
        out_vcf=vcf_c3,
        out_report=tmp_path / "coh_r3.html",
    )
    nc3_df = pq.read_table(st_c3 / "site_nocalls.parquet").to_pandas()
    _, _, recs_c3 = _read_vcf_records(vcf_c3)
    by_p3 = {r["pos"]: r for r in recs_c3}

    for p_ind_1 in (p_ins3 + 1, p_del3 + 1):
        assert p_ind_1 in by_p3, f"Expected cohort indel at {p_ind_1}, got {by_p3.keys()}"
        assert by_p3[p_ind_1]["samples"]["SampleB"]["GT"] == "./.", (
            f"SampleB with 4/30 indel reads must NOT be filled 0/0 at {p_ind_1}: {by_p3[p_ind_1]}"
        )
        assert "SampleB" in set(nc3_df[nc3_df["pos"] == p_ind_1]["sample_id"])

    assert by_p3[p_dp6 + 1]["samples"]["SampleB"]["GT"] == "./.", (
        f"SampleB with DP=6 (5 ref, 1 alt) must be ./. (ambiguous low-depth alt), got: {by_p3[p_dp6 + 1]}"
    )
    assert "SampleB" in set(nc3_df[nc3_df["pos"] == p_dp6 + 1]["sample_id"])

    r_sbp = by_p3[p_sb_pass + 1]
    assert r_sbp["filter"] == "PASS"
    assert r_sbp["samples"]["SampleC"]["GT"] == "./."
    info_kv = dict(kv.split("=", 1) for kv in r_sbp["info"].split(";") if "=" in kv)
    if "FS" in info_kv:
        assert float(info_kv["FS"]) < 20.0, f"Masked StrandBias carrier leaked stale FS into PASS INFO: {r_sbp}"

    assert (p_flt_only + 1) in by_p3, f"Filtered-only cohort row was dropped from merged VCF: {by_p3.keys()}"
    assert by_p3[p_flt_only + 1]["filter"] == "StrandBias"

    # 12D. Per-hop redirect SSRF protection across RV._head_content_length, VG._probe_remote_cram_size,
    #      VG._fetch_remote_range_chunked, and ST.pull_range
    hit_secret = [False]

    class _SsrfHopHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _redir(self):
            if self.path == "/secret":
                hit_secret[0] = True
                self.send_response(200)
                self.send_header("Content-Length", "6")
                self.end_headers()
                self.wfile.write(b"SECRET")
                return
            target = (
                f"http://127.0.0.1:{self.server.server_address[1]}/secret"
                if "loop" in self.path
                else "http://169.254.169.254/latest/meta-data/"
            )
            self.send_response(302)
            self.send_header("Location", target)
            self.end_headers()

        do_HEAD = _redir
        do_GET = _redir

    srv_ssrf = ThreadingHTTPServer(("127.0.0.1", 0), _SsrfHopHandler)
    p_ssrf = srv_ssrf.server_address[1]
    th_ssrf = threading.Thread(target=srv_ssrf.serve_forever, daemon=True)
    th_ssrf.start()
    try:
        ssrf_pat = "(?i)loopback|private|non-global|link-local|non-routable|disallowed|blocked"
        for path_sfx in ("/redir_loop", "/redir_meta"):
            u = f"http://127.0.0.1:{p_ssrf}{path_sfx}"
            with pytest.raises(ValueError, match=ssrf_pat):
                RV._head_content_length(u, timeout=3.0, retries=1, allow_local=True)
            with pytest.raises(ValueError, match=ssrf_pat):
                VG._probe_remote_cram_size(u, disallow_loopback=False, allow_private=True)
            with pytest.raises(ValueError, match=ssrf_pat):
                VG._fetch_remote_range_chunked(u, 0, 16, [].append, disallow_loopback=False, allow_private=True)
            with open(tmp_path / "ssrf_sink.bin", "wb") as sink_f:
                with pytest.raises(ValueError, match=ssrf_pat):
                    ST.pull_range(u, sink_f.fileno(), 0, 15, tries=1, disallow_loopback=False, allow_private=True)
        assert hit_secret[0] is False, "Redirect SSRF hop actually connected to /secret before blocking!"
    finally:
        srv_ssrf.shutdown()
