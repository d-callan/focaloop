"""Comprehensive tests for `focaloop.assemblyloop`: C99 kernels, Wave-0 scout, HD-01 decon, UL-ONT zoom, `--resume-state`, warm AGP query, CLI, and Galaxy XML."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest

from focaloop.cli import main as cli_main
from focaloop.galaxy_lint import lint_tool_xml
from focaloop.assemblyloop import ASM_BINS, ensure_asm_native_bins
from focaloop.assemblyloop.contig import fasta_contiguity_stats, gfa_to_fasta, should_skip_purge_dups
from focaloop.assemblyloop.decon import run_sensor_and_partition_fasta
from focaloop.assemblyloop.hic_loop import WaveStopController, choose_hic_execution_plan
from focaloop.assemblyloop.scout import compute_auto_keep_frac, detect_hic_enzyme_preset, estimate_genome_from_kmer_hist
from focaloop.assemblyloop.state_ops import rebuild_fasta_from_agp, write_agp_rows
from focaloop.assemblyloop.zoom import close_gaps_with_long_reads
from focaloop.streamer import read_fasta

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_native_c99_binaries_compile_portably(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FOCALOOP_BUILD_NATIVE_DIR", str(tmp_path / "native"))
    monkeypatch.setenv("FOCALOOP_PORTABLE_ISA", "1")
    bins = ensure_asm_native_bins(force=True)
    assert set(bins) == set(ASM_BINS)
    for exe in bins.values():
        assert exe.is_file() and os.access(exe, os.X_OK)


def test_hd01_gate_protects_gc_rich_microchromosome_and_catches_gc60_cobiont(tmp_path: Path) -> None:
    bins = ensure_asm_native_bins()
    decon = bins["asm_decon_core"]

    rng = random.Random(2026)
    mito_core = "".join(rng.choices("ACGT", k=16000))
    circ_mito = mito_core + mito_core[:140]
    cutibacterium = "".join(rng.choices("GCGCAT", k=9000))  # ~67% GC cobiont
    dot_microchr = ("CCCTAA" * 10) + "".join(rng.choices("GCGCAT", k=14000)) + ("TTAGGG" * 10)
    satellite = "GGCCTTAAGGCCGATCGATCGATCGTAGCTAGCTAGCGATCGATCGTAGCTAG" * 80

    hall_fa = tmp_path / "hall.fa"
    hall_fa.write_text(f">PROK|cutibacterium\n{cutibacterium}\n>MITO|finch_mt\n{mito_core}\n")
    sk_bin = tmp_path / "hall.bin"
    subprocess.run([str(decon), "--build-sketch", str(hall_fa), str(sk_bin)], check=True)

    asm_fa = tmp_path / "asm.fa"
    asm_fa.write_text(
        f">mt_contig\n{circ_mito}\n"
        f">SUPER_16_MHC\n{dot_microchr}\n"
        f">cobiont_cutibacterium\n{cutibacterium}\n"
        f">centro_satellite\n{satellite}\n"
    )
    decs = {
        d.contig: d
        for d in run_sensor_and_partition_fasta(
            asm_fa,
            tmp_path / "nuclear.fa",
            tmp_path / "organelle.fa",
            tmp_path / "cobionts.fa",
            tmp_path / "audit.tsv",
            sketch_bin=sk_bin,
            trans_macro_per_kb_map={"SUPER_16_MHC": 0.35},
            compositional_outlier_set={"SUPER_16_MHC", "cobiont_cutibacterium"},
        )
    }
    assert decs["mt_contig"].verdict == "ORGANELLE_MITO"
    assert "circularized_bp=16000" in (tmp_path / "organelle.fa").read_text()
    assert decs["SUPER_16_MHC"].verdict == "HOST_RESCUED"
    assert ">SUPER_16_MHC" in (tmp_path / "nuclear.fa").read_text()
    assert decs["cobiont_cutibacterium"].verdict == "CONFIRMED_COBIONT"
    assert ">cobiont_cutibacterium" in (tmp_path / "cobionts.fa").read_text()
    assert decs["centro_satellite"].circular_overlap_bp == 0


def test_cli_assemblyloop_e2e_resume_and_warm_query(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FOCALOOP_ALLOW_TOY_FALLBACK", "1")
    rng = random.Random(77)
    chr_seq = "".join(rng.choices("ACGT", k=6000))
    gap_seq = "".join(rng.choices("ACGT", k=400))
    left_part = chr_seq[:2900]
    right_part = chr_seq[3300:]

    # Tile reads across left_part (2900 bp -> scaffold_1) and right_part (2700 bp -> scaffold_2), leaving a 400-bp gap
    reads_fq = tmp_path / "reads.fastq"
    with open(reads_fq, "w") as f:
        for idx, sub in enumerate([
            left_part[:1700], left_part[1000:],
            right_part[:1600], right_part[1000:],
        ]):
            f.write(f"@r{idx}\n{sub}\n+\n{'I'*len(sub)}\n")

    prim_fa = tmp_path / "primary.fa"
    hap_dir = tmp_path / "haps"
    org_fa = tmp_path / "org.fa"
    pre_dir = tmp_path / "pretext"
    sum_tsv = tmp_path / "summary.tsv"
    rep_html = tmp_path / "report.html"
    state_arc = tmp_path / "state.focaloop.tar.zst"

    rc = cli_main([
        "assemblyloop",
        "--sample-name", "toy_sp",
        "--tech", "ont",
        "--mode", "haploid",
        "--long-reads", str(reads_fq),
        "--state-dir", str(tmp_path / "sdir1"),
        "--state-archive", str(state_arc),
        "--out-primary", str(prim_fa),
        "--out-haplotypes-dir", str(hap_dir),
        "--out-organelle", str(org_fa),
        "--out-pretext-dir", str(pre_dir),
        "--out-summary", str(sum_tsv),
        "--out-report", str(rep_html),
    ])
    assert rc == 0
    assert prim_fa.is_file() and (hap_dir / "primary.fasta").is_file()
    assert state_arc.is_file() and "Focaloop AssemblyLoop Report" in rep_html.read_text()

    # Incremental `--resume-state` gap-closing upgrade (>= 3 concordant spanning reads)
    ul_fq = tmp_path / "ul_bridge.fastq"
    with open(ul_fq, "w") as ful:
        for k in range(4):
            bridge = left_part[-(750 + k * 25) :] + gap_seq + right_part[: (750 + k * 25)]
            ful.write(f"@ul{k}\n{bridge}\n+\n{'I'*len(bridge)}\n")
    joined_state = tmp_path / "joined.focaloop.tar.zst"

    q_tbl = tmp_path / "query.tsv"
    q_verd = tmp_path / "verdict.json"
    rc_q = cli_main([
        "query",
        "--state", str(state_arc),
        "--contrast", "agp:join:scaffold_1:scaffold_2",
        "--out-table", str(q_tbl),
        "--out-verdict", str(q_verd),
        "--out-state-archive", str(joined_state),
    ])
    assert rc_q == 0
    verdict = json.loads(q_verd.read_text())
    assert verdict["new_bytes"] == 0 and verdict["mode"] == "agp:join"
    assert verdict["verdict"]["confirmed"] is None
    assert verdict["verdict"]["discovery_pvalue"] is None

    # Resume from joined_state to close the 200-N join gap using ul_fq!
    res_prim = tmp_path / "resumed_primary.fa"
    rc_r = cli_main([
        "assemblyloop",
        "--sample-name", "toy_sp_v2",
        "--resume-state", str(joined_state),
        "--tech", "ont",
        "--ul-reads", str(ul_fq),
        "--state-dir", str(tmp_path / "sdir2"),
        "--out-primary", str(res_prim),
        "--out-haplotypes-dir", str(tmp_path / "haps2"),
        "--out-organelle", str(tmp_path / "org2.fa"),
        "--out-pretext-dir", str(tmp_path / "pre2"),
        "--out-summary", str(tmp_path / "sum2.tsv"),
        "--out-report", str(tmp_path / "rep2.html"),
    ])
    assert rc_r == 0
    assert res_prim.is_file()
    resumed_seq = read_fasta(res_prim)[0][1]
    assert "N" not in resumed_seq and resumed_seq == (left_part + gap_seq + right_part)


def test_assemblyloop_galaxy_xml_passes_strict_linter() -> None:
    import xml.etree.ElementTree as ET

    xml_path = REPO_ROOT / "tools" / "focaloop" / "assemblyloop.xml"
    assert xml_path.is_file()
    root = ET.parse(xml_path).getroot()
    assert root.get("id") == "focaloop_assemblyloop"
    assert root.get("profile") == "@PROFILE@"
    cmd = root.find("command")
    assert cmd is not None and cmd.get("detect_errors") == "aggressive"
    assert "@THREADS@" in (cmd.text or "")
    outputs = root.find("outputs")
    assert outputs is not None and len(list(outputs)) == 9
    tests_el = root.find("tests")
    assert tests_el is not None and len(tests_el.findall("test")) >= 2
    test_list = tests_el.findall("test")
    assert test_list[0].get("expect_num_outputs") == "6"
    assert test_list[1].get("expect_num_outputs") == "7"
    td_file = REPO_ROOT / "tools" / "focaloop" / "test-data" / "assemblyloop" / "reads.fastq"
    ref_file = REPO_ROOT / "tools" / "focaloop" / "test-data" / "assemblyloop" / "ref.fasta"
    assert td_file.is_file() and td_file.stat().st_size < 100_000
    assert ref_file.is_file() and ref_file.stat().st_size < 50_000
