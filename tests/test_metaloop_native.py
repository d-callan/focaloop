"""ASan + UBSan + OpenMP determinism + adversarial bounds test suite for MetaLoop C99 native kernels."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from focaloop.metaloop.native import CSRC_DIR, LIB_SOURCES, STREAM_BIN_SOURCES


def _pick_asan_cc() -> str:
    env_cc = os.environ.get("CC", "").strip()
    for cand in ([env_cc] if env_cc else []) + ["/usr/bin/gcc", "gcc", "clang"]:
        try:
            libasan = subprocess.check_output([cand, "-print-file-name=libasan.so"], text=True).strip()
            if Path(libasan).is_file():
                return cand
        except Exception:
            continue
    return env_cc or "gcc"


def _compile_asan_ubsan(tmp_path: Path) -> tuple[Path, Path, str]:
    so_path = tmp_path / "libmeta_core_asan.so"
    exe_path = tmp_path / "meta_depth_stream_asan"
    cc = _pick_asan_cc()
    srcs = [str(CSRC_DIR / s) for s in LIB_SOURCES]
    cmd_so = [
        cc,
        "-std=c99",
        "-O2",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer",
        "-fopenmp",
        "-fPIC",
        "-shared",
        f"-I{CSRC_DIR}",
        *srcs,
        "-lm",
        "-o",
        str(so_path),
    ]
    subprocess.run(cmd_so, check=True)

    cmd_exe = [
        cc,
        "-std=c99",
        "-O2",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer",
        f"-I{CSRC_DIR}",
        *[str(CSRC_DIR / s) for s in STREAM_BIN_SOURCES],
        "-lm",
        "-o",
        str(exe_path),
    ]
    subprocess.run(cmd_exe, check=True)
    return so_path, exe_path, cc


def test_c99_kernels_compile_with_werror_and_pass_asan_ubsan(tmp_path: Path) -> None:
    """Compile all MetaLoop C99 modules with -Wall -Wextra -Werror -fsanitize=address,undefined and test adversarial inputs."""
    so_path, exe_path, cc = _compile_asan_ubsan(tmp_path)
    assert so_path.is_file() and exe_path.is_file()

    libasan = subprocess.check_output([cc, "-print-file-name=libasan.so"], text=True).strip()
    env = os.environ.copy()
    if Path(libasan).is_file():
        env["LD_PRELOAD"] = libasan
    # Run Python ctypes driver with ASan+UBSan (detect_leaks=0 on Python process due to CPython interned strings,
    # while pure-C99 meta_depth_stream_asan subprocesses below run with detect_leaks=1!)
    env["ASAN_OPTIONS"] = "detect_leaks=0:abort_on_error=1:halt_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    repo_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}"

    driver = tmp_path / "run_asan_suite.py"
    driver.write_text(
        f"""
import ctypes, gzip, json, os, struct, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from focaloop.metaloop.native import (
    MetaDenoiseConfigC, MetaDepthStatsC, MetaFilterConfigC, MetaFilterStatsC,
    MetaHostStatsC, MetaSensorConfigC, MetaSensorReportC, _bind_signatures,
)

def rc(s: str) -> str:
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]

tmp = Path({str(tmp_path)!r})
lib = _bind_signatures(ctypes.CDLL({str(so_path)!r}))

# 1. Wave-0 Sensor on 2x301 MiSeq amplicon vs shotgun
rng = np.random.default_rng(123)
prm_f = "GTGCCAGCAGCCGCGGTAA"
prm_r = "GGACTACCAGGGTATCTAAT"
asv_core_1 = "TACGGAGGATGCGAGCGTTATCCGGATTTATTGGGTTTAAAGGGTGCGTAGGCGGCCTGCCAAGTCAGCGGTAAAATTGCGGGGCTCAACCCCG"
asv_core_2 = "TACGTAGGTGGCAAGCGTTGTCCGGATTTATTGGGCGTAAAGCGAGCGCAGGCGGTTTCTTAAGTCTGATGTGAAAGCCCCCGGCTCAACCGGG"

amp_r1 = tmp / "amp_R1.fastq.gz"
amp_r2 = tmp / "amp_R2.fastq.gz"
filler_301 = "ACTCCTACGGGAGGCAGCAGTGGGGAATATTGCACAATGGGCGCAAGCCTGATGCAGCCATGCCGCGTGTATGAAGAAGGCCTTCGGGTTGTAAAGTACTTTCAGCGGGGAGGAAGGGAGTAAAGTTAATACCTTTGCTCATTGACGTTACCCGCAGAAGAAGCACCGGCTAACTCCGTGCCAGCAGCCGCGGTAATACGGAGGGTGCAAGCGTTAATCGGAATTACTGGGCGTAAAGCGC"
full1 = prm_f + asv_core_1 + filler_301[:220] + rc(prm_r)
full2 = prm_f + asv_core_2 + filler_301[:220] + rc(prm_r)
with gzip.open(amp_r1, "wt") as f1, gzip.open(amp_r2, "wt") as f2:
    for i in range(400):
        template = full1 if i < 280 else full2
        r1s = template[:301]
        r2s = rc(template[-301:])
        q1 = ["I"] * len(r1s)
        if i % 25 == 1:
            r1l = list(r1s)
            r1l[50] = "T" if r1l[50] != "T" else "A"
            r1s = "".join(r1l)
            q1[50] = "("
        f1.write(f"@r{{i}}\\n{{r1s}}\\n+\\n{{''.join(q1)}}\\n")
        f2.write(f"@r{{i}}\\n{{r2s}}\\n+\\n{{'I'*len(r2s)}}\\n")

cfg_s = MetaSensorConfigC(max_reads=1000, seed=42, host_syncmers=None, n_host_syncmers=0)
rep_amp = MetaSensorReportC()
assert lib.meta_sense_fastq(str(amp_r1).encode(), str(amp_r2).encode(), ctypes.byref(cfg_s), ctypes.byref(rep_amp)) == 0
assert rep_amp.modality == 0
assert rep_amp.pe_overlap_frac > 0.90  # Verifies 2x301 full-length R2 overlap without 300 bp truncation!

# 2. Dovetail PE overlap test (short 110 bp biological insert sequenced with 2x150 bp reads + 3' adapter overhangs!)
adapt_f = "AGATCGGAAGAGCACACGTCTGAACTCCAGTCAC"
adapt_r = "AGATCGGAAGAGCGTCGTGTAGGGAAAGAGTGT"
short_insert = asv_core_1 + "GTGCCAGCAGCCGCGGTAA"  # 113 bp biological insert
dt_r1 = tmp / "dovetail_R1.fastq.gz"
dt_r2 = tmp / "dovetail_R2.fastq.gz"
dt_out = tmp / "dovetail_merged.fastq.gz"
with gzip.open(dt_r1, "wt") as f1, gzip.open(dt_r2, "wt") as f2:
    s1_dt = (short_insert + adapt_f)[:145]
    s2_dt = (rc(short_insert) + adapt_r)[:145]
    for i in range(30):
        f1.write(f"@dt{{i}}\\n{{s1_dt}}\\n+\\n{{'I'*len(s1_dt)}}\\n")
        f2.write(f"@dt{{i}}\\n{{s2_dt}}\\n+\\n{{'I'*len(s2_dt)}}\\n")
fcfg_dt = MetaFilterConfigC(
    trim_left_f=0, trim_left_r=0, trunc_len_f=0, trunc_len_r=0,
    min_len=50, max_n=0, max_ee_f=2.0, max_ee_r=2.0, trunc_q=2,
    min_overlap=20, max_mismatch_frac=0.02, fwd_primer=None, rev_primer=None,
)
fst_dt = MetaFilterStatsC()
assert lib.meta_filter_and_merge_pe(str(dt_r1).encode(), str(dt_r2).encode(), str(dt_out).encode(), ctypes.byref(fcfg_dt), ctypes.byref(fst_dt)) == 0
assert fst_dt.merged_reads == 30
with gzip.open(dt_out, "rt") as fh:
    lines_dt = [ln.strip() for ln in fh]
assert lines_dt[1] == short_insert, f"Expected exact dovetail insert {{len(short_insert)}} bp, got {{len(lines_dt[1])}} bp: {{lines_dt[1]}}"

# 3. Unequal-length parent bimera removal + OpenMP 1 vs 8 determinism
chim_fq = tmp / "chim_test.fastq.gz"
parent_a = asv_core_1 + "AACCGGTTAACCGGTT"  # 110 bp
parent_b = "TTGGCCAATTGGCCAATTGGCCAA" + asv_core_2  # 118 bp (unequal length!)
chim_ab = parent_a[:60] + parent_b[55:]  # unequal-length chimera!
with gzip.open(chim_fq, "wt") as fc:
    for i in range(120):
        fc.write(f"@pa{{i}}\\n{{parent_a}}\\n+\\n{{'I'*len(parent_a)}}\\n")
    for i in range(100):
        fc.write(f"@pb{{i}}\\n{{parent_b}}\\n+\\n{{'I'*len(parent_b)}}\\n")
    for i in range(15):
        fc.write(f"@ch{{i}}\\n{{chim_ab}}\\n+\\n{{'I'*len(chim_ab)}}\\n")
asv_chim_tsv = tmp / "asvs_chim.tsv"
dcfg = MetaDenoiseConfigC(omega_a=1e-40, min_abundance=2, max_candidates=4096, band_size=16, run_chimera=1, min_fold_parent=1.5, threads=2)
den_r, nc_r, n_asvs = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint32()
assert lib.meta_denoise_fastq(str(chim_fq).encode(), ctypes.byref(dcfg), str(asv_chim_tsv).encode(), ctypes.byref(den_r), ctypes.byref(nc_r), ctypes.byref(n_asvs)) == 0
cdf = pd.read_csv(asv_chim_tsv, sep="\\t")
assert n_asvs.value == 2, f"Unequal-length chimera was not flagged: {{cdf.to_dict(orient='records')}}"

q_arr = (ctypes.c_char_p * 2)(asv_core_1.encode(), asv_core_2.encode())
genome = "".join(rng.choice(list("ACGT"), size=90000))
r_arr = (ctypes.c_char_p * 3)(full1.encode(), full2.encode(), genome[:200].encode())
ranks = (ctypes.c_int32 * 6)(1, 10, 1, 20, 2, 30)
best1, conf1 = (ctypes.c_int32 * 2)(), (ctypes.c_int32 * 4)()
best8, conf8 = (ctypes.c_int32 * 2)(), (ctypes.c_int32 * 4)()
assert lib.meta_classify_8mer_nb(q_arr, 2, r_arr, 3, 100, 77, 1, best1, None, ranks, 2, conf1) == 0
assert lib.meta_classify_8mer_nb(q_arr, 2, r_arr, 3, 100, 77, 8, best8, None, ranks, 2, conf8) == 0
assert list(best1) == [0, 1] and list(best1) == list(best8) and list(conf1) == list(conf8)

# 4. Corrupt .msync overflow/truncation guard + pre-discovery 90/10 FASTQ holdout splitter
bad_msync = tmp / "corrupt.msync"
bad_msync.write_bytes(struct.pack("<QQ", 0x4D53594E43303031, 0xFFFFFFFFFFFFFFFF))
sp_bad = ctypes.POINTER(ctypes.c_uint64)()
sn_bad = ctypes.c_size_t()
assert lib.meta_load_syncmer_sketch(str(bad_msync).encode(), ctypes.byref(sp_bad), ctypes.byref(sn_bad)) == -1

trunc_msync = tmp / "trunc.msync"
trunc_msync.write_bytes(struct.pack("<QQ", 0x4D53594E43303031, 5000))
assert lib.meta_load_syncmer_sketch(str(trunc_msync).encode(), ctypes.byref(sp_bad), ctypes.byref(sn_bad)) == -1

d_r1, d_r2 = tmp / "disc_R1.fastq.gz", tmp / "disc_R2.fastq.gz"
h_r1, h_r2 = tmp / "hold_R1.fastq.gz", tmp / "hold_R2.fastq.gz"
nd, nh = ctypes.c_uint64(), ctypes.c_uint64()
assert lib.meta_split_fastq_holdout(
    str(amp_r1).encode(), str(amp_r2).encode(),
    str(d_r1).encode(), str(d_r2).encode(),
    str(h_r1).encode(), str(h_r2).encode(),
    100, 42, ctypes.byref(nd), ctypes.byref(nh)
) == 0
assert nd.value + nh.value == 400 and 20 <= nh.value <= 65

# 5. >100 KiB ONT SAM lines + POS=0 + CIGAR>SEQ adversarial SAM tests in BOTH strain pileup & depth stream
long_ctg_fa = tmp / "long_ctg.fa"
long_ctg_seq = genome[:85000]
long_ctg_fa.write_text(f">ctg_85k\\n{{long_ctg_seq}}\\n")

amr_tsv = tmp / "long_amr.tsv"
gene_sub_fa = tmp / "sub_gene.fa"
gene_sub_fa.write_text(f">sub_amr\\n{{long_ctg_seq[10000:11000]}}\\n")
assert lib.meta_scan_amr_baits(str(gene_sub_fa).encode(), str(long_ctg_fa).encode(), None, 25, 3, str(amr_tsv).encode()) == 0
adf = pd.read_csv(amr_tsv, sep="\\t")
assert float(adf.loc[0, "est_identity"]) > 0.99  # Verifies min(read_kmers, gene_kmers) on 85 kb contig!
assert str(adf.loc[0, "best_contig"]) == "ctg_85k"
assert int(adf.loc[0, "contig_start1"]) == 10001

# Construct SAM with:
#  - 80,000 bp ONT read (>160 KiB SAM line!) with high mismatch NM:i:12000 at end of line (must be rejected by min_ident=0.97!)
#  - 80,000 bp ONT exact-match read (>160 KiB SAM line!) with NM:i:0 (must be accepted!)
#  - Malformed POS=0 and POS=-3 lines (must be rejected without uint32 wraparound!)
#  - Malformed CIGAR 5000M on a 50 bp SEQ (must be rejected without heap buffer over-read!)
ont_good_seq = long_ctg_seq[1000:81000]
ont_bad_list = list(ont_good_seq)
for k in range(0, 80000, 5):
    ont_bad_list[k] = "A" if ont_bad_list[k] != "A" else "C"
ont_bad_seq = "".join(ont_bad_list)

adv_sam = tmp / "adversarial.sam"
adv_sam.write_text(
    "@HD\\tVN:1.6\\n@SQ\\tSN:ctg_85k\\tLN:85000\\n"
    f"ont_divergent_80k\\t0\\tctg_85k\\t1001\\t60\\t80000M\\t*\\t0\\t0\\t{{ont_bad_seq}}\\t{{'I'*80000}}\\tNM:i:16000\\n"
    f"ont_divergent_no_nm\\t0\\tctg_85k\\t1001\\t60\\t80000M\\t*\\t0\\t0\\t{{ont_bad_seq}}\\t{{'I'*80000}}\\n"
    f"ont_exact_80k\\t0\\tctg_85k\\t1001\\t60\\t80000M\\t*\\t0\\t0\\t{{ont_good_seq}}\\t{{'I'*80000}}\\tNM:i:0\\n"
    f"bad_pos_zero\\t0\\tctg_85k\\t0\\t60\\t50M\\t*\\t0\\t0\\t{{ont_good_seq[:50]}}\\t{{'I'*50}}\\tNM:i:0\\n"
    f"bad_pos_neg\\t0\\tctg_85k\\t-5\\t60\\t50M\\t*\\t0\\t0\\t{{ont_good_seq[:50]}}\\t{{'I'*50}}\\tNM:i:0\\n"
    f"bad_cigar_overread\\t0\\tctg_85k\\t100\\t60\\t50000M\\t*\\t0\\t0\\t{{ont_good_seq[:50]}}\\t{{'I'*50}}\\tNM:i:0\\n"
)

pile_adv = tmp / "pile_adv.tsv"
c_env = dict(os.environ)
c_env.pop("LD_PRELOAD", None)
c_env["ASAN_OPTIONS"] = "detect_leaks=1:abort_on_error=1:halt_on_error=1"
c_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
proc_p = subprocess.run(
    [{str(exe_path)!r}, "--strain-pileup", str(long_ctg_fa), str(pile_adv), "-", "0.95", "100", "20", "10"],
    input=adv_sam.read_text(), text=True, env=c_env, check=True
)
pdf_adv = pd.read_csv(pile_adv, sep="\\t")
assert len(pdf_adv) == 80000  # ONLY ont_exact_80k accepted!

depth_adv = tmp / "depth_adv.tsv"
stats_json = tmp / "depth_stats.json"
proc_d = subprocess.run(
    [{str(exe_path)!r}, str(long_ctg_fa), str(depth_adv), "-", "0.97", "75", "10", str(stats_json)],
    input=adv_sam.read_text(), text=True, env=c_env, check=True
)
ddf_adv = pd.read_csv(depth_adv, sep="\\t")
st_j = json.loads(stats_json.read_text())
assert int(ddf_adv.loc[0, "mappedReads"]) == 1  # Both divergent 80k reads (with & without NM:i:) + malformed records rejected!
assert int(ddf_adv.loc[0, "coveredBases"]) == 80000
assert st_j["accepted_alignments"] == 1
print("ALL_C99_ASAN_UBSAN_TESTS_OK")
""",
        encoding="utf-8",
    )
    out = subprocess.check_output([sys.executable, str(driver)], env=env, text=True)
    assert "ALL_C99_ASAN_UBSAN_TESTS_OK" in out
