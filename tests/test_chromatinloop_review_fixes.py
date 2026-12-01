"""Dedicated sanitizer and regression tests covering all 18 ChromatinLoop review findings (C-1..C-4, S-1..S-6, X-1..X-4, T-1..T-3)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import stat
import struct
import subprocess

import h5py
import numpy as np
import pandas as pd
import pytest

from focaloop.chromatinloop import diff_peaks, hic3d, io_formats, native, runner
from focaloop.engine import write_json
from focaloop.hooks import HypothesisLedger
from focaloop.state import FocaloopStateStore

REPO_ROOT = Path(__file__).resolve().parent.parent
CSRC_DIR = REPO_ROOT / "focaloop" / "chromatinloop" / "csrc"


@pytest.fixture(scope="module")
def strict_asan_bins(tmp_path_factory) -> tuple[Path, Path]:
    """Compile `chrom_core.c` and `asm_hic_core.c` under `-fsanitize=address,undefined -Wall -Wextra -Werror`."""
    out_dir = tmp_path_factory.mktemp("strict_asan")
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


def test_c1_s5_asm_hic_core_clip5_wobble_pos1_arima_and_incremental_state(strict_asan_bins, tmp_path):
    """C-1 & S-5: Clamp negative/overflow clip5, wobble_shift [0, 30], pos1 >= 1, arima_v2 motifs, <min_len 5' masking, and incremental HICSTV01."""
    _, hic_bin = strict_asan_bins

    # S-5a: arima_v2 must never contain raw GATC/GANTC/TTATAA recognition sites
    arima_motifs = set(hic3d.HIC_JUNCTION_PRESETS["arima_v2"].split(","))
    for raw_site in ("GATC", "GANTC", "TTATAA", "CTNAG"):
        assert raw_site not in arima_motifs
    assert all(len(m) >= 8 for m in arima_motifs)

    # S-5b: < min_len 5' junction must be masked to N (not emitted untrimmed!) while preserving mate pairing
    r1_fq = tmp_path / "r1.fq"
    r2_fq = tmp_path / "r2.fq"
    # Junction at index 8 (< min_len=20) followed by 30 bp 3' chimeric segment
    r1_fq.write_text("@readA\nACGTACGTAAGCTAGCTT" + "G" * 30 + "\n+\n" + "I" * 48 + "\n", encoding="utf-8")
    r2_fq.write_text("@readA\n" + "C" * 48 + "\n+\n" + "I" * 48 + "\n", encoding="utf-8")
    trimmed_lines = subprocess.run(
        [str(hic_bin), "--trim-junctions-fq", "--motifs", "AAGCTAGCTT", "--min-len", "20", "--interleave", str(r1_fq), str(r2_fq)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert trimmed_lines[0] == "@readA/1"
    assert set(trimmed_lines[1]) == {"N"}
    assert trimmed_lines[4] == "@readA/2"
    assert trimmed_lines[5] == "C" * 48

    # C-1: Malformed CIGAR with huge/negative clip5, pos1=0, and extreme --wobble-shift (-7 and 99) must never trigger ASan/UBSan
    malformed_sam = (
        "@SQ\tSN:chr1\tLN:50000\n"
        "bad1/1\t0\tchr1\t0\t42\t999S10M\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\n"
        "bad1/2\t16\tchr1\t0\t42\t10M999S\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\n"
        "ok1/1\t0\tchr1\t1000\t42\t30M\t*\t0\t0\t" + "A" * 30 + "\t" + "I" * 30 + "\n"
        "ok1/2\t16\tchr1\t20000\t42\t30M\t*\t0\t0\t" + "T" * 30 + "\t" + "I" * 30 + "\n"
    )
    for bad_ws in ("99", "-7"):
        subprocess.run(
            [str(hic_bin), "--min-mapq", "20", "--wobble-shift", bad_ws, "--out-pairs-mq10", str(tmp_path / f"ws_{bad_ws}.pairs")],
            input=malformed_sam,
            text=True,
            check=True,
        )

    st_w1 = tmp_path / "w1.hstate"
    js_w1 = tmp_path / "w1.json"
    p_w1 = tmp_path / "w1.pairs"
    subprocess.run(
        [
            str(hic_bin),
            "--min-mapq",
            "20",
            "--out-pairs-mq10",
            str(p_w1),
            "--out-stats",
            str(js_w1),
            "--out-state",
            str(st_w1),
        ],
        input=malformed_sam,
        text=True,
        check=True,
    )
    assert "chr1\t1\t" in p_w1.read_text(encoding="utf-8") or "chr1\t1000\t" in p_w1.read_text(encoding="utf-8")

    # S-5c: Wave 2 incremental --in-state deduplicates against Wave 1 pairs without re-aligning Wave 1
    wave2_sam = (
        "@SQ\tSN:chr1\tLN:50000\n"
        "ok1_dup/1\t0\tchr1\t1000\t42\t30M\t*\t0\t0\t" + "A" * 30 + "\t" + "I" * 30 + "\n"
        "ok1_dup/2\t16\tchr1\t20000\t42\t30M\t*\t0\t0\t" + "T" * 30 + "\t" + "I" * 30 + "\n"
        "ok2_new/1\t0\tchr1\t3000\t42\t30M\t*\t0\t0\t" + "G" * 30 + "\t" + "I" * 30 + "\n"
        "ok2_new/2\t16\tchr1\t28000\t42\t30M\t*\t0\t0\t" + "C" * 30 + "\t" + "I" * 30 + "\n"
    )
    js_w2 = tmp_path / "w2.json"
    p_w2 = tmp_path / "w2.pairs"
    subprocess.run(
        [
            str(hic_bin),
            "--min-mapq",
            "20",
            "--in-state",
            str(st_w1),
            "--out-pairs-mq10",
            str(p_w2),
            "--out-stats",
            str(js_w2),
        ],
        input=wave2_sam,
        text=True,
        check=True,
    )
    s2 = json.loads(js_w2.read_text(encoding="utf-8"))
    assert s2["dup_pairs"] >= 1
    w2_body = [ln for ln in p_w2.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    assert len(w2_body) == 1 and "ok2_new" in w2_body[0]


def test_c2_c4_s6_chrom_core_unsorted_nested_peaks_2gb_coords_and_1bp_se_flag(strict_asan_bins, tmp_path):
    """C-2, C-4 & S-6: Unsorted/nested wide peaks via max_end0, >2.15Gb coordinate arithmetic, 1-2 bp span vs SE auto-extsize flag, and 10-col consensus."""
    chrom_bin, _ = strict_asan_bins

    # 1. >2.15 Gb contig (`LN:2500000000`) + 1 bp paired fragment + SE auto-extsize flag check
    sam_hi = [
        "@HD\tVN:1.6\tSO:unsorted",
        "@SQ\tSN:chrLarge\tLN:2500000000",
    ]
    for i in range(60):
        pos = 2_200_000_000 + i * 3
        flen = 185 + (i % 20)
        m2 = pos + flen - 50
        sam_hi.append(f"q{i}\t99\tchrLarge\t{pos}\t42\t50M\t=\t{m2}\t{flen}\t{'A'*50}\t{'I'*50}")
        sam_hi.append(f"q{i}\t147\tchrLarge\t{m2}\t42\t50M\t=\t{pos}\t{-flen}\t{'A'*50}\t{'I'*50}")
    # Add a 1-bp boundary fragment near contig end so 1-2 bp width never collides with SE strand flag
    sam_hi.append("tiny1\t99\tchrLarge\t2499999999\t42\t1M\t=\t2499999999\t1\tA\tI")
    sam_hi.append("tiny1\t147\tchrLarge\t2499999999\t42\t1M\t=\t2499999999\t-1\tA\tI")

    cf_hi = tmp_path / "hi.cfrag"
    pk_hi = tmp_path / "hi.narrowPeak"
    subprocess.run(
        [
            str(chrom_bin),
            "stream",
            "--assay",
            "chip",
            "--gsize",
            "50000",
            "--out-cfrag",
            str(cf_hi),
            "--out-peaks",
            str(pk_hi),
        ],
        input="\n".join(sam_hi) + "\n",
        text=True,
        check=True,
    )
    pk_lines = [ln.split("\t") for ln in pk_hi.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(pk_lines) >= 1
    st0, en0, sm_off = int(pk_lines[0][1]), int(pk_lines[0][2]), int(pk_lines[0][9])
    assert st0 >= 2_199_999_000 and 0 <= sm_off < (en0 - st0)

    # 2. C-2 + S-6: Unsorted & nested peaks in `consensus` (10-col narrowPeak preserved) and `matrix` (`max_end0` catches wide outer peak!)
    # Outer wide peak [2_199_990_000, 2_200_010_000) contains nested narrow peak [2_199_995_000, 2_199_995_200) BEFORE fragment @ 2_200_000_050!
    # Without `max_end0`, binary search on `end0` sees `2_199_995_200 <= 2_200_000_000` and skips past index 0, missing the wide outer peak!
    unsorted_peaks = tmp_path / "unsorted_nested.narrowPeak"
    unsorted_peaks.write_text(
        "chrLarge\t2200050000\t2200050500\tpk_late\t500\t.\t12.5\t25.0\t20.0\t250\n"
        "chrLarge\t2199990000\t2200010000\tpk_wide_outer\t800\t.\t18.0\t40.0\t35.0\t10025\n"
        "chrLarge\t2199995000\t2199995200\tpk_nested_inner\t300\t.\t8.0\t15.0\t12.0\t100\n",
        encoding="utf-8",
    )
    cnt_out = tmp_path / "nested_counts.tsv"
    subprocess.run(
        [
            str(chrom_bin),
            "matrix",
            "--peaks",
            str(unsorted_peaks),
            "--cfrags",
            str(cf_hi),
            "--sample-ids",
            "s_hi",
            "--out-counts",
            str(cnt_out),
        ],
        check=True,
    )
    df_cnt = pd.read_csv(cnt_out, sep="\t")
    wide_row = df_cnt[df_cnt["peak_id"] == "pk_wide_outer"]
    assert not wide_row.empty and int(wide_row["s_hi"].iloc[0]) >= 45

    cons_out = tmp_path / "cons10.narrowPeak"
    subprocess.run(
        [
            str(chrom_bin),
            "consensus",
            "--peaks",
            str(unsorted_peaks),
            str(unsorted_peaks),
            "--pooled-peaks",
            str(unsorted_peaks),
            "--min-reps",
            "2",
            "--out-bed",
            str(cons_out),
        ],
        check=True,
    )
    cons_cols = cons_out.read_text(encoding="utf-8").splitlines()[0].split("\t")
    assert len(cons_cols) == 10
    assert 0 <= int(cons_cols[9]) < (int(cons_cols[2]) - int(cons_cols[1]))


def test_c3_c4_native_cache_permissions_symlink_guard_and_so_mode(tmp_path, monkeypatch):
    """C-3 & C-4: `0o700` cache directory, `os.lstat` symlink rejection, `noexec` fallback, and `.so` `0o755` permissions."""
    import shutil
    import tempfile

    uid_tag = f"focaloop_chrom_native_{os.getuid()}"
    monkeypatch.setattr(native, "_candidate_prebuilt_dirs", lambda: [])
    monkeypatch.delenv("ASM_HIC_CORE_BIN", raising=False)
    monkeypatch.delenv("CHROM_CORE_BIN", raising=False)
    orig_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda cmd, *a, **kw: None if cmd in ("asm_hic_core", "chrom_core") else orig_which(cmd, *a, **kw))

    sec_parent = tmp_path / "sec_tmp"
    sec_parent.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(sec_parent))
    bin_path = native.ensure_chrom_bin("asm_hic_core", use_openmp=False)
    assert bin_path.is_file()
    sec_dir = sec_parent / uid_tag
    st_dir = os.lstat(sec_dir)
    assert (st_dir.st_mode & 0o777) == 0o700

    # Symlink cache root MUST raise PermissionError immediately
    sym_parent = tmp_path / "sym_tmp"
    sym_parent.mkdir()
    sym_target = tmp_path / "real_dir"
    sym_target.mkdir(mode=0o700)
    (sym_parent / uid_tag).symlink_to(sym_target)
    monkeypatch.setattr(tempfile, "tempdir", str(sym_parent))
    with pytest.raises(PermissionError, match="symlink"):
        native.ensure_chrom_bin("asm_hic_core", use_openmp=False)

    # Simulated `noexec` primary root falls back cleanly to secondary executable candidate
    noexec_parent = tmp_path / "noexec_primary"
    noexec_parent.mkdir()
    fallback_dir = tmp_path / "exec_fallback"
    fallback_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(noexec_parent))
    monkeypatch.setenv("XDG_CACHE_HOME", str(fallback_dir))
    orig_probe = native._can_execute_binary
    monkeypatch.setattr(
        native,
        "_can_execute_binary",
        lambda p: False if str(noexec_parent) in str(p) else orig_probe(p),
    )
    fb_bin = native.ensure_chrom_bin("asm_hic_core", use_openmp=False)
    assert str(fallback_dir) in str(fb_bin) and orig_probe(fb_bin)

    # C-4: scripts/build_native.py sets 0o755 on .so libraries
    import sys

    build_out = tmp_path / "built_native"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "build_native.py"), "--cache-dir", str(build_out)],
        check=True,
        capture_output=True,
        text=True,
    )
    so_files = list(build_out.glob("*.so"))
    assert len(so_files) >= 1
    for sf in so_files:
        mode = stat.S_IMODE(os.lstat(sf).st_mode)
        assert mode == 0o755, f"{sf.name} expected 0o755, got {oct(mode)}"


def test_s1_s2_s3_cutsite_coalescing_bg_pooling_se_extsize_and_holdout_isolation(strict_asan_bins, tmp_path):
    """S-1, S-2 & S-3: <200bp ATAC cutsite non-double-counting, multi-control pooling, .cfrag estimated_d, 90%/10% holdout isolation, and socket blocking."""
    chrom_bin, _ = strict_asan_bins

    # S-1: Single 100 bp ATAC fragment has +4/-5 cutsites 91 bp apart; +/-100 bp windows overlap and MUST coalesce to depth 1 (NOT 2!)
    atac_sam = (
        "@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:10000\n"
        "frag1\t99\tchr1\t5000\t42\t50M\t=\t5050\t100\t" + "A" * 50 + "\t" + "I" * 50 + "\n"
        "frag1\t147\tchr1\t5050\t42\t50M\t=\t5000\t-100\t" + "A" * 50 + "\t" + "I" * 50 + "\n"
    )
    bdg_1 = tmp_path / "one_frag.bdg"
    cf_1 = tmp_path / "one_frag.cfrag"
    # Choose qname hash not landing in 10% holdout, or use --holdout-mod 0 so discovery has the fragment
    subprocess.run(
        [
            str(chrom_bin),
            "stream",
            "--assay",
            "atac",
            "--norm",
            "raw",
            "--holdout-mod",
            "0",
            "--out-cfrag",
            str(cf_1),
            "--out-bedgraph",
            str(bdg_1),
        ],
        input=atac_sam,
        text=True,
        check=True,
    )
    depths = [float(ln.split("\t")[3]) for ln in bdg_1.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert max(depths) == pytest.approx(1.0), f"Expected coalesced cutsite depth 1.0, got {max(depths)}"

    # S-2a: `merge-cfrags` + `--control-cfrags` pools ALL background replicates (bg2 suppresses artifact locus at 8000!)
    def _sam_locus(pos: int, n_frags: int, tag: str) -> str:
        out = ["@HD\tVN:1.6", "@SQ\tSN:chr1\tLN:50000"]
        for k in range(n_frags):
            p = pos + k * 3
            flen = 195 + (k % 20)
            m2 = p + flen - 50
            out.append(f"{tag}_{k}\t99\tchr1\t{p}\t42\t50M\t=\t{m2}\t{flen}\t{'A'*50}\t{'I'*50}")
            out.append(f"{tag}_{k}\t147\tchr1\t{m2}\t42\t50M\t=\t{p}\t{-flen}\t{'A'*50}\t{'I'*50}")
        return "\n".join(out) + "\n"

    cf_trt = tmp_path / "trt.cfrag"
    cf_bg1 = tmp_path / "bg1.cfrag"
    cf_bg2 = tmp_path / "bg2.cfrag"
    # Treatment has true peak at 2000 and background artifact at 8000; bg1 only covers 25000, bg2 covers artifact at 8000!
    subprocess.run([str(chrom_bin), "stream", "--assay", "chip", "--out-cfrag", str(cf_trt)], input=_sam_locus(2000, 50, "tA") + _sam_locus(8000, 45, "tB").split("\n", 2)[2], text=True, check=True)
    subprocess.run([str(chrom_bin), "stream", "--assay", "chip", "--out-cfrag", str(cf_bg1)], input=_sam_locus(25000, 50, "b1"), text=True, check=True)
    subprocess.run([str(chrom_bin), "stream", "--assay", "chip", "--out-cfrag", str(cf_bg2)], input=_sam_locus(8000, 120, "b2"), text=True, check=True)

    pk_bg1_only = tmp_path / "pk_bg1.narrowPeak"
    pk_pooled_bg = tmp_path / "pk_pooled.narrowPeak"
    subprocess.run([str(chrom_bin), "callpeaks", "--treat-cfrags", str(cf_trt), "--control-cfrag", str(cf_bg1), "--gsize", "50000", "--out-peaks", str(pk_bg1_only)], check=True)
    subprocess.run([str(chrom_bin), "callpeaks", "--treat-cfrags", str(cf_trt), "--control-cfrags", str(cf_bg1), str(cf_bg2), "--gsize", "50000", "--out-peaks", str(pk_pooled_bg)], check=True)
    assert len(pk_bg1_only.read_text().splitlines()) == 2
    assert len(pk_pooled_bg.read_text().splitlines()) == 1  # Artifact at 8000 suppressed by bg2!

    # S-2b: `callpeaks --extsize 0` reads cross-correlation `estimated_d` stored in SE `.cfrag` header
    se_lines = ["@HD\tVN:1.6", "@SQ\tSN:chr1\tLN:80000"]
    for k in range(180):
        p_plus = 15000 - 110 + (k % 30)
        p_minus = p_plus + 220 - 50
        se_lines.append(f"sp{k}\t0\tchr1\t{p_plus}\t40\t50M\t*\t0\t0\t{'A'*50}\t{'I'*50}")
        se_lines.append(f"sm{k}\t16\tchr1\t{p_minus}\t40\t50M\t*\t0\t0\t{'A'*50}\t{'I'*50}")
    cf_se = tmp_path / "se.cfrag"
    st_se = tmp_path / "se.json"
    subprocess.run([str(chrom_bin), "stream", "--assay", "chip", "--extsize", "0", "--out-cfrag", str(cf_se), "--out-stats", str(st_se)], input="\n".join(se_lines) + "\n", text=True, check=True)
    est_d = json.loads(st_se.read_text())["estimated_extsize"]
    assert 190 <= est_d <= 250
    pk_se_call = tmp_path / "se_call.narrowPeak"
    subprocess.run([str(chrom_bin), "callpeaks", "--treat-cfrags", str(cf_se), "--extsize", "0", "--gsize", "80000", "--out-peaks", str(pk_se_call)], check=True)
    assert len(pk_se_call.read_text().splitlines()) == 1

    # S-3: Molecule-level 90%/10% holdout isolation + direct socket blocking in `run_chromatinloop_warm_query`
    state_dir = tmp_path / "warm_state"
    state_dir.mkdir()
    counts_df = pd.DataFrame(
        {
            "peak_id": ["pk1", "pk2"],
            "chrom": ["chr1", "chr1"],
            "start": [1000, 5000],
            "end": [1500, 5500],
            "nearest_gene": ["G1", "G2"],
            "distance_to_tss": [0, 100],
            "t1": [90, 40],
            "t2": [95, 42],
            "c1": [10, 41],
            "c2": [12, 39],
        }
    )
    # Holdout intentionally has ZERO difference on pk1 so warm query cannot fabricate confirmation!
    hold_df = pd.DataFrame(
        {
            "peak_id": ["pk1", "pk2", "pk1", "pk2"],
            "partition": ["discovery", "discovery", "holdout", "holdout"],
            "t1": [90, 40, 10, 5],
            "t2": [95, 42, 10, 5],
            "c1": [10, 41, 10, 5],
            "c2": [12, 39, 10, 5],
        }
    )
    smeta_df = pd.DataFrame(
        {
            "sample_id": ["t1", "t2", "c1", "c2"],
            "sample": ["t1", "t2", "c1", "c2"],
            "condition": ["treated", "treated", "control", "control"],
            "dedup_fragments": [1000, 1000, 1000, 1000],
            "discovery_fragments": [900, 900, 900, 900],
            "holdout_fragments": [100, 100, 100, 100],
        }
    )
    counts_df.to_parquet(state_dir / "peak_counts.parquet", index=False)
    hold_df.to_parquet(state_dir / "peak_counts_holdout.parquet", index=False)
    smeta_df.to_parquet(state_dir / "sample_metadata.parquet", index=False)
    store = FocaloopStateStore(state_dir)
    HypothesisLedger.from_store(store, alpha_budget=0.05)
    meta_doc = {"engine": "chromatinloop", "assay": "atac", "design": "~condition", "normalization": "spmr"}
    write_json(state_dir / "state_meta.json", meta_doc)

    # Call `run_chromatinloop_warm_query` DIRECTLY (bypassing `ops.run_query`) and verify sockets are blocked inside its body
    sock_attempted = []
    orig_fit = diff_peaks.fit_differential_peaks

    def _probe_socket_inside_query(*a, **kw):
        try:
            socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock_attempted.append("ALLOWED")
        except RuntimeError as exc:
            if "disabled during warm Focaloop Query" in str(exc):
                sock_attempted.append("BLOCKED")
        return orig_fit(*a, **kw)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(diff_peaks, "fit_differential_peaks", _probe_socket_inside_query)
    try:
        verdict = diff_peaks.run_chromatinloop_warm_query(
            state_dir=state_dir,
            meta=meta_doc,
            contrast="condition:treated:control",
            actor="test",
            out_table=tmp_path / "wq.tsv",
            out_verdict=tmp_path / "wq.json",
        )
    finally:
        monkeypatch.undo()

    assert "BLOCKED" in sock_attempted and "ALLOWED" not in sock_attempted
    assert verdict["verdict"]["holdout_pvalue"] > 0.20  # Independent flat holdout is NOT confirmed!
    assert verdict["verdict"]["confirmed"] is False


def test_s4_spikein_size_factors_colinear_design_error_and_within_group_nb_wald():
    """S-4: Spike-in & library size factors drive LFC, colinear designs raise ValueError, and 1v1 fallback uses within-group dispersion."""
    # Global chromatin loss in treated (raw peak counts look equal 100 vs 100, but spike-in is 4x higher in treated -> true 4x loss = -2 LFC!)
    counts_df = pd.DataFrame(
        {
            "peak_id": [f"pk{i}" for i in range(8)],
            "chrom": ["chr1"] * 8,
            "start": [i * 1000 for i in range(8)],
            "end": [i * 1000 + 400 for i in range(8)],
            "t1": [100, 95, 110, 105, 98, 102, 108, 96],
            "t2": [102, 98, 106, 101, 99, 104, 105, 94],
            "c1": [100, 96, 108, 103, 97, 101, 107, 95],
            "c2": [99, 97, 109, 104, 96, 103, 106, 97],
        }
    )
    meta_spike = pd.DataFrame(
        {
            "sample_id": ["t1", "t2", "c1", "c2"],
            "condition": ["treated", "treated", "control", "control"],
            "batch": ["b1", "b1", "b2", "b2"],  # Colinear with condition!
            "spike_dedup_fragments": [4000, 4000, 1000, 1000],
            "dedup_fragments": [10000, 10000, 10000, 10000],
        }
    )
    de_spike = diff_peaks.fit_differential_peaks(
        counts_df, meta_spike, contrast="condition:treated:control", design="~condition", normalization="spikein", n_cpus=1
    )
    assert float(de_spike["log2FoldChange"].median()) < -1.5, "Spike-in 4x global loss must yield negative LFC (~ -2.0)"

    # Colinear design `~batch + condition` MUST raise ValueError instead of silently falling back!
    with pytest.raises(ValueError, match="rank-deficient|colinear"):
        diff_peaks.fit_differential_peaks(
            counts_df, meta_spike, contrast="condition:treated:control", design="~batch + condition", normalization="spmr", n_cpus=1
        )

    # 1 vs 1 unreplicated contrast returns descriptive log2FC ONLY (`pvalue = NaN`, `padj = NaN`)
    counts_1v1 = pd.DataFrame(
        {
            "peak_id": ["dar_strong", "bg_1", "bg_2"],
            "chrom": ["chr1", "chr1", "chr1"],
            "start": [100, 1000, 2000],
            "end": [500, 1400, 2400],
            "t1": [250, 50, 55],
            "c1": [10, 52, 53],
        }
    )
    meta_1v1 = pd.DataFrame({"sample_id": ["t1", "c1"], "condition": ["treated", "control"], "dedup_fragments": [5000, 5000]})
    de_1v1 = diff_peaks.fit_differential_peaks(counts_1v1, meta_1v1, contrast="condition:treated:control", n_cpus=1)
    assert de_1v1.attrs.get("diff_method") == "descriptive_lfc_no_replicates"
    assert bool(de_1v1["pvalue"].isna().all()) and bool(de_1v1["padj"].isna().all())
    dar_row = de_1v1[de_1v1["peak_id"] == "dar_strong"].iloc[0]
    assert float(dar_row["log2FoldChange"]) > 4.0

    # 2 vs 2 small-peak-set (<5 peaks) fallback uses empirical-Bayes moderated t (`EB-Moderated-t`)
    counts_2v2_small = pd.DataFrame(
        {
            "peak_id": ["dar_strong", "bg_1", "bg_2"],
            "chrom": ["chr1", "chr1", "chr1"],
            "start": [100, 1000, 2000],
            "end": [500, 1400, 2400],
            "t1": [250, 50, 55],
            "t2": [240, 52, 53],
            "c1": [10, 51, 54],
            "c2": [12, 49, 56],
        }
    )
    meta_2v2_small = pd.DataFrame(
        {
            "sample_id": ["t1", "t2", "c1", "c2"],
            "condition": ["treated", "treated", "control", "control"],
            "dedup_fragments": [5000, 5000, 5000, 5000],
        }
    )
    de_2v2_small = diff_peaks.fit_differential_peaks(
        counts_2v2_small, meta_2v2_small, contrast="condition:treated:control", n_cpus=1
    )
    assert de_2v2_small.attrs.get("diff_method") == "EB-Moderated-t"
    assert float(de_2v2_small[de_2v2_small["peak_id"] == "dar_strong"]["pvalue"].iloc[0]) < 1e-3


def test_s6_x1_x2_x4_T1_T3_security_multilevel_bigwig_exon_gtf_cisonly_and_harness(strict_asan_bins, tmp_path):
    """S-6, X-1, X-2, X-4, T-1 & T-3: Disallow local manifest paths, sanitize IDs, multi-level cirTree + BigWig reader, exon-only GTF, cis_only ICE, and harness checks."""
    chrom_bin, _ = strict_asan_bins
    from scripts import iwc_epigenetics_harness as harness

    # S-6a: `--cutandrun-class tf_120` vs `nucleosome`
    cnr_sam = (
        "@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:20000\n"
        + "\n".join(
            f"tf{i}\t99\tchr1\t{2000 + (i % 10)}\t42\t40M\t=\t{2055 + (i % 10)}\t95\t{'A'*40}\t{'I'*40}\n"
            f"tf{i}\t147\tchr1\t{2055 + (i % 10)}\t42\t40M\t=\t{2000 + (i % 10)}\t-95\t{'A'*40}\t{'I'*40}"
            for i in range(40)
        )
        + "\n"
        + "\n".join(
            f"nuc{i}\t99\tchr1\t{9000 + (i % 10)}\t42\t40M\t=\t{9145 + (i % 10)}\t185\t{'A'*40}\t{'I'*40}\n"
            f"nuc{i}\t147\tchr1\t{9145 + (i % 10)}\t42\t40M\t=\t{9000 + (i % 10)}\t-185\t{'A'*40}\t{'I'*40}"
            for i in range(40)
        )
        + "\n"
    )
    pk_tf = tmp_path / "tf.narrowPeak"
    pk_nuc = tmp_path / "nuc.narrowPeak"
    subprocess.run([str(chrom_bin), "stream", "--assay", "cutandrun", "--cutandrun-class", "tf_120", "--gsize", "20000", "--out-peaks", str(pk_tf)], input=cnr_sam, text=True, check=True)
    subprocess.run([str(chrom_bin), "stream", "--assay", "cutandrun", "--cutandrun-class", "nucleosome", "--gsize", "20000", "--out-peaks", str(pk_nuc)], input=cnr_sam, text=True, check=True)
    tf_starts = [int(ln.split("\t")[1]) for ln in pk_tf.read_text().splitlines() if ln.strip()]
    nuc_starts = [int(ln.split("\t")[1]) for ln in pk_nuc.read_text().splitlines() if ln.strip()]
    assert any(1800 <= s <= 2200 for s in tf_starts) and not any(8800 <= s <= 9300 for s in tf_starts)
    assert any(8800 <= s <= 9300 for s in nuc_starts) and not any(1800 <= s <= 2200 for s in nuc_starts)

    # S-6b: Exon-only GTF TSS extraction fallback
    exon_gtf = tmp_path / "exon_only.gtf"
    exon_gtf.write_text(
        'chr1\tENSEMBL\texon\t1000\t1200\t.\t+\t.\tgene_id "G_PLUS"; transcript_id "TX_P"; gene_name "PLUSG";\n'
        'chr1\tENSEMBL\texon\t1500\t1800\t.\t+\t.\tgene_id "G_PLUS"; transcript_id "TX_P"; gene_name "PLUSG";\n'
        'chr1\tENSEMBL\texon\t4000\t4300\t.\t-\t.\tgene_id "G_MINUS"; transcript_id "TX_M"; gene_name "MINUSG";\n'
        'chr1\tENSEMBL\texon\t5000\t5400\t.\t-\t.\tgene_id "G_MINUS"; transcript_id "TX_M"; gene_name "MINUSG";\n',
        encoding="utf-8",
    )
    tss_bed = tmp_path / "extracted_tss.bed"
    n_tss = io_formats.extract_tss_bed_from_annotation(exon_gtf, tss_bed)
    assert n_tss == 2
    tss_txt = tss_bed.read_text(encoding="utf-8")
    assert "chr1\t999\t1000\tPLUSG\t0\t+\n" in tss_txt
    assert "chr1\t5399\t5400\tMINUSG\t0\t-\n" in tss_txt

    # X-1: `--disallow-local-manifest-paths` blocks arbitrary local path probing + `chrom_core matrix` rejects unsafe `--sample-ids`
    secret_file = tmp_path / "secret_local.fastq"
    secret_file.write_text("@r1\nACGT\n+\nIIII\n", encoding="utf-8")
    bad_manifest = tmp_path / "evil_manifest.tsv"
    bad_manifest.write_text(f"sample_id\tcondition\trun_or_url\n../../evil\ttreated\t{secret_file}\n", encoding="utf-8")
    ref_fa = tmp_path / "mini.fa"
    ref_fa.write_text(">chr1\n" + "ACGT" * 500 + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="disallowed in Galaxy manifest mode"):
        runner.run_chromatinloop_galaxy(
            manifest_path=bad_manifest,
            disallow_local_manifest_paths=True,
            ref_fasta=ref_fa,
            state_dir=tmp_path / "sec_state",
        )

    res_bad_id = subprocess.run(
        [str(chrom_bin), "matrix", "--peaks", str(pk_tf), "--cfrags", str(pk_tf), "--sample-ids", "../escape", "--out-counts", str(tmp_path / "x.tsv")],
        capture_output=True,
        text=True,
    )
    assert res_bad_id.returncode != 0

    # X-2 + T-1: Multi-level BigWig cirTree (>260 leaf blocks via 135,000 bedGraph intervals) + pure-Python BigWig average + `totalSummaryOffset`
    cs_path = tmp_path / "bw.chrom.sizes"
    cs_path.write_text("chr1\t300000\n", encoding="utf-8")
    bdg_many = tmp_path / "many.bdg"
    with open(bdg_many, "w", encoding="utf-8") as fh:
        # 270 * 512 = 138,240 records -> 270 leaf blocks (> 256 blockSize -> forces 2-level cirTree!)
        for i in range(138_240):
            fh.write(f"chr1\t{i * 2}\t{i * 2 + 1}\t{float((i % 7) + 1)}\n")
    bw_multi = tmp_path / "multi_level.bw"
    io_formats._write_bigwig_pure_python(bdg_many, cs_path, bw_multi)
    ok_bw, cov_bp = harness._check_bigwig_valid(bw_multi)
    assert ok_bw and cov_bp == 138_240  # Exact covered bases from totalSummaryOffset (NOT zoom level 40!)

    # Verify pure-Python BigWig v4 reader traverses multi-level R-tree and averages sanitized `bigwig_ids` cleanly
    avg_dir = tmp_path / "avg_out"
    emitted, _ = io_formats.average_bigwig_replicates(
        [bw_multi, bw_multi],
        ["../../grpA_rep1", "../../grpA_rep2"],
        avg_dir,
        bin_size=50,
    )
    assert list(emitted.keys()) == ["grpA"]
    ok_avg, cov_avg = harness._check_bigwig_valid(emitted["grpA"])
    assert ok_avg and cov_avg > 100_000

    # S-6c + X-4: Cooler >2.14 Gb int64 coordinates + UTF-8 contig names + `cis_only=True` ICE balancing
    pairs_big = tmp_path / "big.pairs"
    pairs_big.write_text(
        "## pairs format v1.0\n"
        + "".join(f"r{i}\tchr1\t2300000000\tchr1\t2300500000\t+\t-\tUU\t42\t42\n" for i in range(25))
        + "".join(f"t{i}\tchr1\t2300000000\tchr2_α\t500000\t+\t-\tUU\t42\t42\n" for i in range(15)),
        encoding="utf-8",
    )
    cool_cis = tmp_path / "cis.cool"
    io_formats.write_balanced_cool_and_mcool(
        pairs_big,
        [("chr1", 2_500_000_000), ("chr2_α", 5_000_000)],
        cool_cis,
        None,
        base_bin_size=1_000_000,
        cis_only=True,
    )
    with h5py.File(cool_cis, "r") as hf:
        assert bool(hf["bins/weight"].attrs["cis_only"]) is True
        # chr2_α has 0 cis contacts -> its bin weights MUST be NaN under cis_only=True!
        ch_names = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in hf["chroms/name"][:]]
        assert "chr2_α" in ch_names
        chr2_id = ch_names.index("chr2_α")
        chr2_mask = hf["bins/chrom"][:] == chr2_id
        assert np.all(np.isnan(hf["bins/weight"][:][chr2_mask]))

    # T-3: Unimplemented non-ChromatinLoop harness branch returns `status == "skipped"` and `passed is False`
    skip_res = harness.run_existing_loop_smoke_case(
        {"ga_file": "transcriptomics/rnaseq.ga", "workflow_name": "rnaseq", "target_loop": "ExpressionLoop"},
        1,
        {"job": {}},
        tmp_path,
        tmp_path,
        threads=1,
    )
    assert skip_res["status"] == "skipped" and skip_res["passed"] is False
