"""Ultrareview WS4a remediation verification suite for AssemblyLoop and ChromAlign.

Reproduces and verifies all 6 required Ultrareview security, statistical, algorithmic,
and systems fixes plus supporting provenance, memory, wave-stopping, and decon invariants:
  1. Crafted state bundles escaping `state_dir` (`/etc/passwd`, `../outside.agp`, symlinks)
     are rejected with `ValueError` before any file read or overwrite.
  2. `agp:join` rejects self-joins (`scaffold_1:scaffold_1:+`), invalid orientations (`'zz'`),
     and duplicate joins, while valid curation queries record `confirmed is None` with
     unchanged `alpha_wealth_after`.
  3. Whole-assembly CIGAR gap closer (`-c --eqx`) rejects reads from a 99%-identical paralog,
     enforces `min_support >= 3` and insert-length `CV <= 0.25`, polishes multi-read base
     errors via flank-anchored consensus, and defaults to opt-in in `run_assemblyloop_galaxy`.
  4. Circular `16.7 kb` `GC = 0.437` vertebrate mitogenome routes to `ORGANELLE_MITO` (and
     `135 kb` IR plastome to `ORGANELLE_PLASTID`), `0`-organelle assemblies emit an explicit
     warning, Hi-C rescue is normalized by genome-wide trans density, novel high-GC bacteria
     are flagged by TNF/GC/CpG composition, adapter trimming updates AGP in lockstep, and
     alternate/purged haplotigs are retained.
  5. True biological Klenow fill-in Hi-C ligation motifs (`GANTANTC`, `CTNATNAG`, `GATCGATC`,
     `TTATAA`) at a 20% read junction rate classify as `arima_v2` (never `dpnii_mboi`).
  6. `GALAXY_MEMORY_MB=65536` (and finite cgroup `memory.max`) clamps `memory_max_gib` to
     `64.0` GiB so a 3 Gb diploid assembly avoids `174 GiB` `bwa_mem2_5sp` `dual_concurrent`,
     Hi-C waves align incrementally and stop upstream on convergence, `--reuse-work-dir`
     verifies input fingerprints, Compleasm distinguishes `COMPLEASM_FAILED_RC_<rc>` from
     `SKIP_NO_COMPLEASM_DB` and surfaces `C/S/D/F/M`, tool versions + read k-mer QV are
     recorded, and ChromAlign reports `Ref Alignment Identity (QV-scale)` + `minimap2_preset`.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import pytest

from focaloop.archive import pack_state
from focaloop.assemblyloop.chrom_align import run_chrom_to_chrom_alignability
from focaloop.assemblyloop.contig import should_skip_purge_dups
from focaloop.assemblyloop.decon import (
    TECHNICAL_ADAPTER_MOTIFS,
    evaluate_hd01_gate,
    run_sensor_and_partition_fasta,
)
from focaloop.assemblyloop.hic_loop import choose_hic_execution_plan, resolve_effective_memory_max_gib
from focaloop.assemblyloop.native import ensure_asm_native_bins
from focaloop.assemblyloop.scout import HIC_ENZYME_PRESETS, detect_hic_enzyme_preset
from focaloop.assemblyloop.state_ops import (
    _safe_state_member_path,
    apply_agp_edit,
    parse_agp_rows,
    rebuild_fasta_from_agp,
    run_assemblyloop_warm_query,
    write_agp_rows,
)
from focaloop.assemblyloop.zoom import close_gaps_with_long_reads
from focaloop.cli import main as cli_main
from focaloop.engine import STATE_META
from focaloop.ops import run_query
from focaloop.runners_assemblyloop import _scaffold_one_haplotype_waves, run_assemblyloop_galaxy
from focaloop.streamer import read_fasta


def _make_valid_state_dir(root: Path, rng: random.Random) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    s1 = "".join(rng.choices("ACGT", k=3000))
    s2 = "".join(rng.choices("ACGT", k=2200))
    (root / "hap1_contigs.fa").write_text(f">ctg1\n{s1}\n>ctg2\n{s2}\n", encoding="utf-8")
    write_agp_rows(
        [
            {
                "object": "scaffold_1",
                "object_beg": 1,
                "object_end": len(s1),
                "part_number": 1,
                "part_type": "W",
                "component_id": "ctg1",
                "component_beg": 1,
                "component_end": len(s1),
                "orientation": "+",
            },
            {
                "object": "scaffold_2",
                "object_beg": 1,
                "object_end": len(s2),
                "part_number": 1,
                "part_type": "W",
                "component_id": "ctg2",
                "component_beg": 1,
                "component_end": len(s2),
                "orientation": "+",
            },
        ],
        root / "hap1.agp",
    )
    shutil.copy2(root / "hap1.agp", root / "hap1_all.agp")
    rebuild_fasta_from_agp(root / "hap1_contigs.fa", root / "hap1.agp", root / "hap1_nuclear.fa")
    (root / "organelle.fa").write_text("", encoding="utf-8")
    (root / "decon_audit.tsv").write_text(
        "contig\tverdict\treason\nscaffold_1\tHOST_NUCLEAR\tok\nscaffold_2\tHOST_NUCLEAR\tok\n",
        encoding="utf-8",
    )
    (root / STATE_META).write_text(
        json.dumps(
            {
                "engine": "assemblyloop",
                "version": "0.5.0",
                "sample_name": "sec_test",
                "tech": "hifi",
                "effective_mode": "haploid",
                "is_diploid": False,
                "hic_preset": "arima_v2",
                "purge_gate": "SKIP",
                "genome_size_bp": len(s1) + len(s2),
                "primary_agp": "hap1.agp",
                "primary_fasta_in_state": "hap1_nuclear.fa",
                "decon_audit": "decon_audit.tsv",
            }
        ),
        encoding="utf-8",
    )
    return root


def test_1_crafted_state_bundle_path_escape_rejected_with_zero_read_or_overwrite(tmp_path: Path) -> None:
    """Requirement 1: reject `/etc/passwd`, `../outside.agp`, multi-level paths, and symlinks with ValueError."""
    rng = random.Random(1001)
    outside_agp = tmp_path / "outside.agp"
    outside_agp.write_text("SENTINEL_UNTOUCHED_CONTENT\n", encoding="utf-8")
    outside_secret = tmp_path / "secret.conf"
    outside_secret.write_text("TOP_SECRET_GALAXY_TOKEN=xyz987\n", encoding="utf-8")

    sdir = _make_valid_state_dir(tmp_path / "crafted_state", rng)
    bad_meta = json.loads((sdir / STATE_META).read_text(encoding="utf-8"))
    bad_meta["primary_fasta_in_state"] = "/etc/passwd"
    bad_meta["primary_agp"] = "../outside.agp"
    (sdir / STATE_META).write_text(json.dumps(bad_meta), encoding="utf-8")
    crafted_arc = tmp_path / "crafted.focaloop.tar.zst"
    pack_state(sdir, crafted_arc)

    leaked_fa = tmp_path / "leaked_out.fa"
    with pytest.raises(ValueError, match="Unsafe state bundle member path"):
        run_assemblyloop_warm_query(
            state_dir=sdir,
            meta=bad_meta,
            contrast="agp:invert:scaffold_1:1",
            actor="attacker",
            out_table=tmp_path / "q.tsv",
            out_verdict=tmp_path / "q.json",
            out_fasta=leaked_fa,
        )
    assert not leaked_fa.exists()
    assert outside_agp.read_text(encoding="utf-8") == "SENTINEL_UNTOUCHED_CONTENT\n"

    # Also verify via top-level `run_query` and `run_assemblyloop_galaxy(resume_state=...)` on packed archive
    with pytest.raises(ValueError, match="Unsafe state bundle member path"):
        run_query(
            crafted_arc,
            "agp:summary",
            "attacker",
            tmp_path / "q2.tsv",
            tmp_path / "q2.json",
            out_fasta=leaked_fa,
        )
    assert not leaked_fa.exists()

    resumed_out = tmp_path / "resumed_leak.fa"
    with pytest.raises(ValueError, match="Unsafe state bundle member path"):
        run_assemblyloop_galaxy(
            out_primary=resumed_out,
            out_haplotypes_dir=tmp_path / "haps",
            out_organelle=tmp_path / "org.fa",
            out_pretext_dir=tmp_path / "pre",
            out_summary=tmp_path / "sum.tsv",
            out_report=tmp_path / "rep.html",
            state_dir=tmp_path / "resume_sdir",
            resume_state=crafted_arc,
        )
    assert not resumed_out.exists()
    assert outside_agp.read_text(encoding="utf-8") == "SENTINEL_UNTOUCHED_CONTENT\n"

    # Direct symlink inside state_dir is also rejected
    sym_dir = _make_valid_state_dir(tmp_path / "sym_state", rng)
    (sym_dir / "hap1_nuclear.fa").unlink()
    (sym_dir / "hap1_nuclear.fa").symlink_to(outside_secret)
    with pytest.raises(ValueError, match="symbolic link|Symbolic link"):
        _safe_state_member_path(sym_dir, "hap1_nuclear.fa", "hap1_nuclear.fa")


def test_2_agp_self_join_invalid_orientation_and_non_inferential_ledger(tmp_path: Path) -> None:
    """Requirement 2: reject self-join, orientation 'zz', duplicate join; record confirmed=None & unchanged alpha wealth."""
    rng = random.Random(2002)
    sdir = _make_valid_state_dir(tmp_path / "curation_state", rng)
    arc = tmp_path / "valid.focaloop.tar.zst"
    pack_state(sdir, arc)

    # 1. Self-join `agp:join:scaffold_1:scaffold_1:+` MUST raise ValueError
    with pytest.raises(ValueError, match="Self-join"):
        run_query(arc, "agp:join:scaffold_1:scaffold_1:+", "user", tmp_path / "t1.tsv", tmp_path / "v1.json")

    # 2. Invalid orientation `'zz'` on join or invert MUST raise ValueError
    with pytest.raises(ValueError, match="Invalid orientation"):
        run_query(arc, "agp:join:scaffold_1:scaffold_2:zz", "user", tmp_path / "t2.tsv", tmp_path / "v2.json")
    with pytest.raises(ValueError, match="Invalid orientation"):
        run_query(arc, "agp:invert:scaffold_1:1:zz", "user", tmp_path / "t3.tsv", tmp_path / "v3.json")

    # 3. Duplicate join sharing an already-merged component MUST raise ValueError
    dup_rows = parse_agp_rows(sdir / "hap1.agp")
    joined_rows, _ = apply_agp_edit(dup_rows, "join", ["scaffold_1", "scaffold_2", "+"])
    # Simulate an extra row reusing ctg1 component_id
    tampered = joined_rows + [
        {
            "object": "dup_scaf",
            "object_beg": 1,
            "object_end": 1000,
            "part_number": 1,
            "part_type": "W",
            "component_id": "ctg1",
            "component_beg": 1,
            "component_end": 1000,
            "orientation": "+",
        }
    ]
    with pytest.raises(ValueError, match="Duplicate join"):
        apply_agp_edit(tampered, "join", ["scaffold_1_scaffold_2", "dup_scaf", "+"])

    # 4. Valid `agp:summary` and chained `agp:join` record `confirmed is None` and never alter `alpha_wealth_after`
    arc2 = tmp_path / "after_sum.focaloop.tar.zst"
    res1 = run_query(
        arc,
        "agp:summary",
        "curator",
        tmp_path / "sum_q.tsv",
        tmp_path / "sum_v.json",
        alpha_budget=0.05,
        out_state_archive=arc2,
    )
    v1 = res1["verdict"]
    assert v1["confirmed"] is None
    assert v1["discovery_pvalue"] is None
    assert v1["holdout_pvalue"] is None
    assert v1["alpha_allocated"] == 0.0
    assert v1["alpha_wealth_after"] == pytest.approx(0.05)
    assert v1["holdout_kind"] == "non_inferential"

    res2 = run_query(
        arc2,
        "agp:join:scaffold_1:scaffold_2:-",
        "curator",
        tmp_path / "join_q.tsv",
        tmp_path / "join_v.json",
        alpha_budget=0.05,
    )
    v2 = res2["verdict"]
    assert v2["query_id"] == "q0002"
    assert v2["confirmed"] is None
    assert v2["alpha_wealth_after"] == pytest.approx(0.05)


def test_3_whole_assembly_gap_closer_rejects_paralog_requires_support_and_polishes_consensus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Requirement 3: whole-assembly `-c` gap closer blocks 99%-id paralogs, enforces >=3 reads & CV<=0.25, and polishes errors."""
    rng = random.Random(3003)
    flank_l = "".join(rng.choices("ACGT", k=3500))
    flank_r = "".join(rng.choices("ACGT", k=3500))
    true_fill = "".join(rng.choices("ACGT", k=900))
    foreign_paralog_fill = "".join(rng.choices("ACGT", k=3000))

    def _mutate_1pct(seq: str, seed: int) -> str:
        r = random.Random(seed)
        arr = list(seq)
        for pos in range(50, len(arr) - 50, 100):
            arr[pos] = next(b for b in "ACGT" if b != arr[pos])
        return "".join(arr)

    paralog_scaf = _mutate_1pct(flank_l, 11) + foreign_paralog_fill + _mutate_1pct(flank_r, 22)
    asm_fa = tmp_path / "asm_with_paralog.fa"
    asm_fa.write_text(
        f">scaffold_1\n{flank_l}{'N' * 200}{flank_r}\n"
        f">scaffold_2_paralog\n{paralog_scaf}\n",
        encoding="utf-8",
    )

    # 3a. Single read (AND 5 reads!) from the 99%-identical paralog MUST NOT close scaffold_1's gap!
    paralog_reads_fa = tmp_path / "paralog_reads.fa"
    paralog_reads_fa.write_text(
        "".join(
            f">para_{i}\n{paralog_scaf[500 + i * 20 : len(paralog_scaf) - 500 - i * 20]}\n"
            for i in range(5)
        ),
        encoding="utf-8",
    )
    out_para = tmp_path / "out_para.fa"
    res_para = close_gaps_with_long_reads(asm_fa, [paralog_reads_fa], out_para, read_preset="map-ont", threads=2)
    assert res_para["n_gaps_closed"] == 0
    s1_after_para = dict((sid, s) for sid, s, _ in read_fasta(out_para))["scaffold_1"]
    assert s1_after_para == f"{flank_l}{'N' * 200}{flank_r}"

    # 3b. Only 2 true spanning reads (< min_support=3) MUST be rejected
    two_reads_fa = tmp_path / "two_true.fa"
    two_reads_fa.write_text(
        f">t1\n{flank_l[-1800:] + true_fill + flank_r[:1800]}\n"
        f">t2\n{flank_l[-1900:] + true_fill + flank_r[:1900]}\n",
        encoding="utf-8",
    )
    out_two = tmp_path / "out_two.fa"
    res_two = close_gaps_with_long_reads(asm_fa, [two_reads_fa], out_two, read_preset="map-ont", threads=2)
    assert res_two["n_gaps_closed"] == 0
    assert "REJECTED_LOW_SUPPORT" in res_two["gap_details"][0]["status"]

    # 3c. 3 spanning reads with discordant insert lengths (CV > 0.25) MUST be rejected
    disc_fa = tmp_path / "discordant.fa"
    disc_fa.write_text(
        f">d1\n{flank_l[-1800:] + true_fill[:200] + flank_r[:1800]}\n"
        f">d2\n{flank_l[-1800:] + true_fill + flank_r[:1800]}\n"
        f">d3\n{flank_l[-1800:] + (true_fill * 3) + flank_r[:1800]}\n",
        encoding="utf-8",
    )
    out_disc = tmp_path / "out_disc.fa"
    res_disc = close_gaps_with_long_reads(asm_fa, [disc_fa], out_disc, read_preset="map-ont", threads=2)
    assert res_disc["n_gaps_closed"] == 0
    assert "REJECTED_DISCORDANT_SPAN_CV" in res_disc["gap_details"][0]["status"]

    # 3d. Multi-read consensus across noisy ONT reads (both deterministic disjoint SNV+indel recovery AND stochastic ~2% ONT):
    det_fa = tmp_path / "det_noisy_ont.fa"
    det_records: list[str] = []
    for r_idx in range(5):
        arr = list(true_fill)
        p_snp = 80 + r_idx * 150
        p_del = 120 + r_idx * 150
        p_ins = 160 + r_idx * 150
        arr[p_snp] = next(b for b in "ACGT" if b != arr[p_snp])
        arr[p_del] = ""
        arr[p_ins] = arr[p_ins] + "G"
        corrupted = "".join(arr)
        assert corrupted != true_fill
        s_read = flank_l[-(1700 + r_idx * 40) :] + corrupted + flank_r[: (1700 + r_idx * 40)]
        if r_idx % 2 == 1:
            s_read = s_read.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        det_records.append(f">det_{r_idx}\n{s_read}\n")
    det_fa.write_text("".join(det_records), encoding="utf-8")

    out_det = tmp_path / "out_det_polished.fa"
    res_det = close_gaps_with_long_reads(asm_fa, [det_fa], out_det, read_preset="map-ont", threads=2)
    assert res_det["n_gaps_closed"] == 1
    s1_det = dict((sid, s) for sid, s, _ in read_fasta(out_det))["scaffold_1"]
    assert s1_det == (flank_l + true_fill + flank_r)

    noisy_fa = tmp_path / "noisy_ont.fa"
    noisy_records: list[str] = []
    for r_idx in range(7):
        rr = random.Random(900 + r_idx)
        mutated_fill: list[str] = []
        for ch in true_fill:
            u = rr.random()
            if u < 0.009:
                mutated_fill.append(next(b for b in "ACGT" if b != ch))
            elif u < 0.015:
                continue  # 1-bp deletion
            elif u < 0.021:
                mutated_fill.append(ch + rr.choice("ACGT"))  # 1-bp insertion
            else:
                mutated_fill.append(ch)
        noisy_fill_s = "".join(mutated_fill)
        assert noisy_fill_s != true_fill
        span_read = flank_l[-(1700 + r_idx * 40) :] + noisy_fill_s + flank_r[: (1700 + r_idx * 40)]
        if r_idx % 2 == 1:
            span_read = span_read.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        noisy_records.append(f">ont_{r_idx}\n{span_read}\n")
    noisy_fa.write_text("".join(noisy_records), encoding="utf-8")

    out_polished = tmp_path / "out_polished.fa"
    res_pol = close_gaps_with_long_reads(asm_fa, [noisy_fa], out_polished, read_preset="map-ont", threads=2)
    assert res_pol["n_gaps_closed"] == 1
    s1_polished = dict((sid, s) for sid, s, _ in read_fasta(out_polished))["scaffold_1"]
    extracted_fill = s1_polished[len(flank_l) : len(s1_polished) - len(flank_r)]
    assert "N" not in s1_polished
    assert len(extracted_fill) == len(true_fill)
    assert sum(a == b for a, b in zip(extracted_fill, true_fill)) >= len(true_fill) - 2

    # 3e. Opt-in default in `run_assemblyloop_galaxy`: resume without `--ul-reads` and without `--enable-gap-closing` skips zoom!
    monkeypatch.setenv("FOCALOOP_ALLOW_TOY_FALLBACK", "1")
    sdir_g = tmp_path / "gap_state"
    sdir_g.mkdir()
    (sdir_g / "hap1_contigs.fa").write_text(f">c1\n{flank_l}\n>c2\n{flank_r}\n", encoding="utf-8")
    write_agp_rows(
        [
            {"object": "scaffold_1", "object_beg": 1, "object_end": len(flank_l), "part_number": 1, "part_type": "W", "component_id": "c1", "component_beg": 1, "component_end": len(flank_l), "orientation": "+"},
            {"object": "scaffold_1", "object_beg": len(flank_l) + 1, "object_end": len(flank_l) + 200, "part_number": 2, "part_type": "N", "gap_length": 200},
            {"object": "scaffold_1", "object_beg": len(flank_l) + 201, "object_end": len(flank_l) + 200 + len(flank_r), "part_number": 3, "part_type": "W", "component_id": "c2", "component_beg": 1, "component_end": len(flank_r), "orientation": "+"},
        ],
        sdir_g / "hap1.agp",
    )
    rebuild_fasta_from_agp(sdir_g / "hap1_contigs.fa", sdir_g / "hap1.agp", sdir_g / "hap1_nuclear.fa")
    (sdir_g / "organelle.fa").write_text("", encoding="utf-8")
    (sdir_g / "decon_audit.tsv").write_text("contig\tverdict\treason\nscaffold_1\tHOST_NUCLEAR\tok\n", encoding="utf-8")
    (sdir_g / STATE_META).write_text(
        json.dumps({"engine": "assemblyloop", "sample_name": "optin", "tech": "ont", "effective_mode": "haploid", "is_diploid": False, "hic_preset": "arima_v2", "purge_gate": "SKIP", "genome_size_bp": 7200}),
        encoding="utf-8",
    )
    gap_arc = tmp_path / "gap.focaloop.tar.zst"
    pack_state(sdir_g, gap_arc)

    out_optout = tmp_path / "optout.fa"
    run_assemblyloop_galaxy(
        out_primary=out_optout,
        out_haplotypes_dir=tmp_path / "h_optout",
        out_organelle=tmp_path / "o_optout.fa",
        out_pretext_dir=tmp_path / "p_optout",
        out_summary=tmp_path / "s_optout.tsv",
        out_report=tmp_path / "r_optout.html",
        state_dir=tmp_path / "sd_optout",
        resume_state=gap_arc,
        long_reads=[det_fa],
        tech="ont",
        enable_gap_closing=False,
    )
    assert "N" * 200 in read_fasta(out_optout)[0][1]

    out_optin = tmp_path / "optin.fa"
    run_assemblyloop_galaxy(
        out_primary=out_optin,
        out_haplotypes_dir=tmp_path / "h_optin",
        out_organelle=tmp_path / "o_optin.fa",
        out_pretext_dir=tmp_path / "p_optin",
        out_summary=tmp_path / "s_optin.tsv",
        out_report=tmp_path / "r_optin.html",
        state_dir=tmp_path / "sd_optin",
        resume_state=gap_arc,
        long_reads=[det_fa],
        tech="ont",
        enable_gap_closing=True,
    )
    assert read_fasta(out_optin)[0][1] == (flank_l + true_fill + flank_r)

    # Supplying explicit `ul_reads` also activates gap closing even when `enable_gap_closing=False`
    out_ul = tmp_path / "optin_ul.fa"
    run_assemblyloop_galaxy(
        out_primary=out_ul,
        out_haplotypes_dir=tmp_path / "h_ul",
        out_organelle=tmp_path / "o_ul.fa",
        out_pretext_dir=tmp_path / "p_ul",
        out_summary=tmp_path / "s_ul.tsv",
        out_report=tmp_path / "r_ul.html",
        state_dir=tmp_path / "sd_ul",
        resume_state=gap_arc,
        ul_reads=[det_fa],
        tech="ont",
        enable_gap_closing=False,
    )
    assert read_fasta(out_ul)[0][1] == (flank_l + true_fill + flank_r)


def test_4_organelle_gc0437_mito_plastome_normalized_hic_cobiont_adapter_agp_and_alt_deliverables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Requirement 4 + Group 3: realistic multi-gene mitogenomes & plastome (zero planted oligos!), normalized Hi-C, TNF cobiont, AGP sync."""
    from focaloop.assemblyloop.decon import _UNIVERSAL_MITO_MOTIFS, _UNIVERSAL_PLASTID_MOTIFS

    rng = random.Random(4004)
    rc_tbl = str.maketrans("ACGT", "TGCA")

    # Reverse-translate genuine conserved animal OXPHOS proteins (COX1, CYTB, COX3) using mitochondrial code (TGA=Trp)
    # and avoiding all hardcoded `_UNIVERSAL_MITO_MOTIFS` nucleotide oligomers!
    mito_aa_to_codon = {
        "A": "GCC", "C": "TGC", "D": "GAC", "E": "GAG", "F": "TTC", "G": "GGC", "H": "CAC",
        "I": "ATC", "K": "AAG", "L": "CTG", "M": "ATA", "N": "AAC", "P": "CCC", "Q": "CAG",
        "R": "CGC", "S": "TCC", "T": "ACC", "V": "GTG", "W": "TGA", "Y": "TAC",
    }
    cox1_aa = (
        "MFINRWLFSTNHKDIGTLYLLFGAWAGMVGTALSILIRAELGQPGALLGDDQIYNVIVTAHAFVMIFFMVMPMMIGGFGNWLVPLMIGAPDMAFPRMNNMSFWLLPP"
        "SFLLLLASSVEAGAGTGWTVYPPLAGNLAHAGASVDLTIFSLHLAGISSILGAINFITTIINMKPPAMSQYQTPLFVWSVLITAVLLLLSLPVLAAGITMLLTDRNL"
        "NTTFFDPAGGGDPILYQHLFWFFGHPEVYILILPGFGMISHIVTYYSGKKEPFGYMGMVWAMMSIGFLGFIVWAHHMFTVGMDVDTRAYFTSATMIIAIPTGVKVFS"
    )
    cytb_aa = (
        "MTNIRKSHPLMKIVNNAFIDLPAPSNISSWWNFGSLLGICLILQILTGLFLAMHYTSDTMTAFSSVTHICRDVNYGWLIRYMHANGASMFFICLFLHVGRGLYYGSY"
        "TFMETWNIGVLLLFAVMATAFMGYVLPWGQMSFWGATVITNLLSAIPYIGTTLVEWIWGGFSVDKATLTRFFAFHFILPFIIAALAIVHLLFLHETGSNNPTGLNSD"
        "ADKIPFHPYYTIKDILGILIMFLILMTLVLFFPDMLGDPDNYTPANPLNTPPHIKPEWYFLFAYAILRSIPNKLGGVLALLLSILILAMIPLLHTSKQRSMMFRPFS"
    )
    cox3_aa = (
        "MTHQSHAYHMVKPSPWPLTGALSALLMTSGLAMWFHFHSMTLLMLGLLTNTLTMYQWWRDVTRESTYQGHHTPPVQKGLRYGMILFITSEVFFFAGFFWAFYHSSLA"
        "PTPQLGGHWPPTGITPLNPLEVPLLNTSVLLASGVSITWAHHSLMENNRNQMIQALLITILLGLYFTLLQASEYFESPFTISDGIYGSTFFMATGFHGLHVIIGSTF"
        "LTICFIRQLMFHFTSKHHFGFEAAAWYWHFVDVVWLFLYVSIYWWGS"
    )
    mito_cds_concat = (
        "".join(mito_aa_to_codon[a] for a in cox1_aa) + "TAA"
        + "".join(mito_aa_to_codon[a] for a in cytb_aa) + "TAA"
        + "".join(mito_aa_to_codon[a] for a in cox3_aa) + "TAA"
    )

    # 4a. Circular 16.7 kb mitogenome at GC = 0.437 AND non-circularized 15.8 kb animal mitogenome with 8 scattered
    #     non-tandem TTAGGG hexamers (matching Mus musculus chrM) — both with ZERO exact `_UNIVERSAL_MITO_MOTIFS`!
    rem_len = 16_550 - len(mito_cds_concat)
    cur_gc = sum(1 for c in mito_cds_concat if c in "GC")
    target_gc = int(round(16_550 * 0.437))
    need_gc = max(0, min(rem_len, target_gc - cur_gc))
    mito_bg = [rng.choice("GC") for _ in range(need_gc)] + [rng.choice("AT") for _ in range(rem_len - need_gc)]
    rng.shuffle(mito_bg)
    mito_monomer = "".join(mito_bg[:2500]) + mito_cds_concat + "".join(mito_bg[2500:])
    circ_mito_16k7 = mito_monomer + mito_monomer[:150]
    assert len(circ_mito_16k7) == 16_700
    circ_rc = circ_mito_16k7.translate(rc_tbl)[::-1]
    assert all(m not in circ_mito_16k7 and m not in circ_rc for m in _UNIVERSAL_MITO_MOTIFS), (
        "Mitogenome test must not rely on planted _UNIVERSAL_MITO_MOTIFS nucleotide oligomers!"
    )

    # Linear non-circular 15.8 kb animal mitogenome (GC ~ 0.38) containing 8 scattered non-tandem TTAGGG hexamers!
    lin_bg = [rng.choice("AAATCG") for _ in range(15_800 - len(mito_cds_concat))]
    lin_mt_raw = "".join(lin_bg[:1800]) + mito_cds_concat + "".join(lin_bg[1800:])
    lin_arr = list(lin_mt_raw)
    for k_tel in range(8):
        pos_t = 120 + k_tel * 190  # separated by 190 bp -> scattered, non-tandem!
        lin_arr[pos_t : pos_t + 6] = list("TTAGGG")
    linear_animal_mt = "".join(lin_arr)
    lin_rc = linear_animal_mt.translate(rc_tbl)[::-1]
    assert all(m not in linear_animal_mt and m not in lin_rc for m in _UNIVERSAL_MITO_MOTIFS)

    # 4b. 135 kb inverted-repeat plastome encoding rbcL + psbA + atpB with ZERO `_UNIVERSAL_PLASTID_MOTIFS` substrings!
    cp_aa_to_codon = {
        "A": "GCC", "C": "TGC", "D": "GAC", "E": "GAG", "F": "TTC", "G": "GGC", "H": "CAC",
        "I": "ATC", "K": "AAG", "L": "CTG", "M": "ATG", "N": "AAC", "P": "CCC", "Q": "CAG",
        "R": "CGC", "S": "TCC", "T": "ACC", "V": "GTG", "W": "TGG", "Y": "TAC",
    }
    rbcl_aa = (
        "YKLTYYTPEYETKDTDILAAFRVTPQPGVPPEEAGAAVAAESSTGTWTTVWTDGLTSLDRYKGRCYHIEPVPGEETQFIAYVAYPLDLFEEGSVTNMFTSIVGNVFG"
        "FKALRALRLEDLRIPPAYTKTFQGPPHGIQVERDKLNKYGRPLLGCTIKPKLGLSAKNYGRAVYECLRGGLDFTKDDENVNSQPFMRWRDRFLFCAEAIYKSQAETG"
    )
    psba_aa = (
        "MTAILERRESESLWGRFCNWITSTENRLYIGWFGVLMIPTLLTATSVFIIAFIAAPPVDIDGIREPVSGSLLYGNNIISGAIIPTSAAIGLHFYPIWEAASVDEWLY"
        "NGGPYELIVLHFLLGVACYMGREWELSFRLGMRPWIAVAYSAPVAAASAVFLIYPIGQGSFSDGMPLGISGTFNFMIVFQAEHNILMHPFHMLGVAGVFGGSLFSAM"
    )
    cp_cds_concat = "".join(cp_aa_to_codon[a] for a in rbcl_aa) + "TAA" + "".join(cp_aa_to_codon[a] for a in psba_aa) + "TAA"
    ir_seq = "".join(rng.choices("AAATCG", k=20_000))
    ir_rc = ir_seq.translate(rc_tbl)[::-1]
    lsc_raw = "".join(rng.choices("AAATCG", k=75_000 - len(cp_cds_concat)))
    lsc = lsc_raw[:10_000] + cp_cds_concat + lsc_raw[10_000:]
    ssc = "".join(rng.choices("AAATCG", k=20_000))
    plastome_135k = lsc + ir_seq + ssc + ir_rc
    cp_rc = plastome_135k.translate(rc_tbl)[::-1]
    assert all(m not in plastome_135k and m not in cp_rc for m in _UNIVERSAL_PLASTID_MOTIFS), (
        "Plastome test must not rely on planted _UNIVERSAL_PLASTID_MOTIFS nucleotide oligomers!"
    )

    # Host nuclear contig (400 kb, ~41% GC, BUSCO-anchored), telomere-capped nuclear contig (20x tandem TTAGGG),
    # composition-only outlier (0 clade hits -> WARN_UNVERIFIED_OUTLIER), and Kraken2-backed microbial cobiont
    host_scaf = "".join(rng.choices("AAATCG", k=400_000))
    telomere_nuclear = ("CCCTAA" * 20) + "".join(rng.choices("AAATCG", k=16_000))
    comp_only_outlier = "".join(rng.choices("GCGCAT", k=40_000))
    verified_bact = "".join(rng.choices("GCGCAT", k=35_000))

    # Host scaffold with 58-bp TruSeq P5 terminal adapter at 5' end to verify lockstep AGP coordinate trimming!
    truseq_p5 = TECHNICAL_ADAPTER_MOTIFS[0][1]
    adap_host_body = "".join(rng.choices("AAATCG", k=6_000))
    adap_host_full = truseq_p5 + adap_host_body

    in_fa = tmp_path / "mixed_asm.fa"
    in_fa.write_text(
        f">vert_mt_gc437\n{circ_mito_16k7}\n"
        f">linear_animal_mt\n{linear_animal_mt}\n"
        f">plant_plastome\n{plastome_135k}\n"
        f">host_chr1\n{host_scaf}\n"
        f">telomere_chr_end\n{telomere_nuclear}\n"
        f">novel_gc_bacterium\n{comp_only_outlier}\n"
        f">verified_bacterium\n{verified_bact}\n"
        f">adap_scaf\n{adap_host_full}\n",
        encoding="utf-8",
    )
    in_agp = tmp_path / "in.agp"
    write_agp_rows(
        [
            {"object": "vert_mt_gc437", "object_beg": 1, "object_end": len(circ_mito_16k7), "part_number": 1, "part_type": "W", "component_id": "c_mt", "component_beg": 1, "component_end": len(circ_mito_16k7), "orientation": "+"},
            {"object": "linear_animal_mt", "object_beg": 1, "object_end": len(linear_animal_mt), "part_number": 1, "part_type": "W", "component_id": "c_lmt", "component_beg": 1, "component_end": len(linear_animal_mt), "orientation": "+"},
            {"object": "plant_plastome", "object_beg": 1, "object_end": len(plastome_135k), "part_number": 1, "part_type": "W", "component_id": "c_pt", "component_beg": 1, "component_end": len(plastome_135k), "orientation": "+"},
            {"object": "host_chr1", "object_beg": 1, "object_end": len(host_scaf), "part_number": 1, "part_type": "W", "component_id": "c_h1", "component_beg": 1, "component_end": len(host_scaf), "orientation": "+"},
            {"object": "telomere_chr_end", "object_beg": 1, "object_end": len(telomere_nuclear), "part_number": 1, "part_type": "W", "component_id": "c_tel", "component_beg": 1, "component_end": len(telomere_nuclear), "orientation": "+"},
            {"object": "novel_gc_bacterium", "object_beg": 1, "object_end": len(comp_only_outlier), "part_number": 1, "part_type": "W", "component_id": "c_nb", "component_beg": 1, "component_end": len(comp_only_outlier), "orientation": "+"},
            {"object": "verified_bacterium", "object_beg": 1, "object_end": len(verified_bact), "part_number": 1, "part_type": "W", "component_id": "c_vb", "component_beg": 1, "component_end": len(verified_bact), "orientation": "+"},
            {"object": "adap_scaf", "object_beg": 1, "object_end": len(adap_host_full), "part_number": 1, "part_type": "W", "component_id": "c_ad", "component_beg": 1, "component_end": len(adap_host_full), "orientation": "+"},
        ],
        in_agp,
    )
    out_nuc = tmp_path / "nuc.fa"
    out_org = tmp_path / "org.fa"
    out_cob = tmp_path / "cob.fa"
    out_aud = tmp_path / "audit.tsv"
    out_agp = tmp_path / "nuc.agp"

    decs = {
        d.contig: d
        for d in run_sensor_and_partition_fasta(
            in_fa,
            out_nuc,
            out_org,
            out_cob,
            out_aud,
            sketch_bin=None,  # Zero sketch hits!
            compleasm_map={"host_chr1": 15, "adap_scaf": 1},
            kraken2_microbial_set={"verified_bacterium"},
            trans_macro_per_kb_map={"host_chr1": 1.80, "novel_gc_bacterium": 0.06, "verified_bacterium": 0.06},
            depth_map={"vert_mt_gc437": 250.0, "linear_animal_mt": 280.0, "host_chr1": 30.0, "telomere_chr_end": 30.0},
            in_agp=in_agp,
            out_agp=out_agp,
        )
    }
    assert decs["vert_mt_gc437"].verdict == "ORGANELLE_MITO"
    assert decs["linear_animal_mt"].verdict == "ORGANELLE_MITO", (
        f"Linear 15.8 kb animal mitogenome with scattered TTAGGG hexamers failed to route to ORGANELLE_MITO: {decs['linear_animal_mt']}"
    )
    assert decs["telomere_chr_end"].verdict == "HOST_NUCLEAR", (
        f"Tandem-telomere chromosome end was misrouted: {decs['telomere_chr_end']}"
    )
    assert decs["plant_plastome"].verdict == "ORGANELLE_PLASTID"
    # Composition-only outlier with 0 taxonomic hits stays in assembly as WARN_UNVERIFIED_OUTLIER!
    assert decs["novel_gc_bacterium"].verdict == "WARN_UNVERIFIED_OUTLIER"
    # Taxonomically verified cobiont with 0.06/kb background Hi-C noise in deep (1.80/kb) library is purged!
    assert decs["verified_bacterium"].verdict == "CONFIRMED_COBIONT"

    org_seqs = {sid: seq for sid, seq, _ in read_fasta(out_org)}
    assert len(org_seqs["vert_mt_gc437"]) == 16_550
    assert "linear_animal_mt" in org_seqs
    assert "plant_plastome" in org_seqs

    # Verify terminal adapter trim updated AGP coordinates in exact lockstep with FASTA!
    nuc_seqs = {sid: seq for sid, seq, _ in read_fasta(out_nuc)}
    assert len(nuc_seqs["adap_scaf"]) == len(adap_host_body)
    agp_by_obj = {r["object"]: r for r in parse_agp_rows(out_agp)}
    assert set(agp_by_obj) == {"host_chr1", "telomere_chr_end", "novel_gc_bacterium", "adap_scaf"}
    assert agp_by_obj["adap_scaf"]["object_end"] == len(nuc_seqs["adap_scaf"])
    assert agp_by_obj["adap_scaf"]["component_beg"] == len(truseq_p5) + 1

    # Verify normalized Hi-C gate directly on prok-syncmer bacterial contig at 0.06/kb in deep (1.5/kb) library
    gate_decs = {
        d.contig: d
        for d in evaluate_hd01_gate(
            [
                {"contig": "macro_1", "length_bp": 10_000_000, "gc_frac": 0.42, "cpg_oe": 0.45, "sync_total": 1000, "sync_prok": 0},
                {"contig": "bact_noise", "length_bp": 50_000, "gc_frac": 0.60, "cpg_oe": 1.02, "sync_total": 500, "sync_prok": 200},
            ],
            trans_macro_per_kb_map={"macro_1": 1.50, "bact_noise": 0.06},
        )
    }
    assert gate_decs["bact_noise"].verdict == "CONFIRMED_COBIONT"

    # Verify haplotig purge gate requires D >= 1.5% AND >= 3 duplicated BUSCOs!
    assert should_skip_purge_dups(0.39, compleasm_dup_count=1, compleasm_total_loci=255)[0] is True
    assert should_skip_purge_dups(2.00, compleasm_dup_count=2, compleasm_total_loci=100)[0] is True
    assert should_skip_purge_dups(2.00, compleasm_dup_count=4, compleasm_total_loci=200)[0] is False

    # Verify alternate (`a_ctg`), `purged_haplotigs.fasta`, and 0-organelle warning in `run_assemblyloop_galaxy`!
    monkeypatch.delenv("FOCALOOP_ALLOW_TOY_FALLBACK", raising=False)
    mock_bin = tmp_path / "mock_bin"
    mock_bin.mkdir()
    prim_ctg = "".join(rng.choices("ACGT", k=9000))
    dup_hap = prim_ctg[1000:5000]
    alt_ctg = "".join(rng.choices("ACGT", k=4200))

    mock_hifiasm = mock_bin / "hifiasm"
    mock_hifiasm.write_text(
        f"#!{sys.executable}\nimport pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if '-h' in args or '--help' in args or '--version' in args:\n"
        "    print('0.25.0-r726'); sys.exit(0)\n"
        "out = args[args.index('-o') + 1]\n"
        f"pathlib.Path(out + '.bp.p_ctg.gfa').write_text('S\\tptg1\\t{prim_ctg}\\nS\\tptg_dup\\t{dup_hap}\\n')\n"
        f"pathlib.Path(out + '.bp.a_ctg.gfa').write_text('S\\talt1\\t{alt_ctg}\\n')\n",
        encoding="utf-8",
    )
    mock_hifiasm.chmod(0o755)

    mock_compleasm = mock_bin / "compleasm"
    mock_compleasm.write_text(
        f"#!{sys.executable}\nimport pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if '--version' in args:\n"
        "    print('compleasm 0.2.6'); sys.exit(0)\n"
        "out_d = pathlib.Path(args[args.index('-o') + 1])\n"
        "out_d.mkdir(parents=True, exist_ok=True)\n"
        "(out_d / 'summary.txt').write_text('S:96.00%, 192\\nD:2.00%, 4\\nF:1.00%, 2\\nI:0.00%, 0\\nM:1.00%, 2\\nN:200\\n')\n",
        encoding="utf-8",
    )
    mock_compleasm.chmod(0o755)

    comp_db = tmp_path / "compleasm_db"
    (comp_db / "lineages" / "eukaryota_odb12").mkdir(parents=True)
    monkeypatch.setenv("FOCALOOP_COMPLEASM_DB", str(comp_db))
    monkeypatch.setenv("PATH", f"{mock_bin}:{os.environ.get('PATH', '')}")

    lr_fq = tmp_path / "lr.fastq"
    lr_fq.write_text(f"@r1\n{prim_ctg}\n+\n{'I'*len(prim_ctg)}\n", encoding="utf-8")
    haps_out = tmp_path / "haps_deliverables"
    sum_tsv = tmp_path / "sum_deliv.tsv"
    rep_html = tmp_path / "rep_deliv.html"
    sdir_deliv = tmp_path / "state_deliv"

    meta = run_assemblyloop_galaxy(
        out_primary=tmp_path / "prim_deliv.fa",
        out_haplotypes_dir=haps_out,
        out_organelle=tmp_path / "org_deliv.fa",
        out_pretext_dir=tmp_path / "pre_deliv",
        out_summary=sum_tsv,
        out_report=rep_html,
        state_dir=sdir_deliv,
        long_reads=[lr_fq],
        mode="primary_alt",
        tech="hifi",
        threads=2,
    )
    assert (haps_out / "primary.fasta").is_file()
    assert (haps_out / "alternate.fasta").is_file()
    assert (haps_out / "purged_haplotigs.fasta").is_file()
    assert (sdir_deliv / "alternate.fa").is_file()
    assert (sdir_deliv / "purged_haplotigs.fa").is_file()
    assert meta["organelle_status"] == "WARN_NO_ORGANELLE_FOUND"
    assert "organelle_status\tWARN_NO_ORGANELLE_FOUND" in sum_tsv.read_text(encoding="utf-8")
    assert "compleasm_complete_pct\t98.0" in sum_tsv.read_text(encoding="utf-8")
    assert "Organelle Note:" in rep_html.read_text(encoding="utf-8")


def test_5_true_arima_4_enzyme_fill_in_motifs_at_20pct_classify_as_arima_v2(tmp_path: Path) -> None:
    """Requirement 5: 20% read rate of true fill-in junctions (`GANTANTC`, `CTNATNAG`, `GATCGATC`, `TTATAA`) -> `arima_v2`."""
    # Verify preset table contains ONLY true Klenow fill-in junctions (no bogus GANTCGANTC / CTNAGCTNAG / TTAATTAA)
    j_v2 = HIC_ENZYME_PRESETS["arima_v2"]["junctions"].split(",")
    assert {"GATCGATC", "GANTANTC", "CTNATNAG", "TTATAA"} <= set(j_v2)
    for wrong in ("GANTCGANTC", "CTNAGCTNAG", "TTAATTAA"):
        assert wrong not in j_v2

    rng = random.Random(5005)
    reads = ["".join(rng.choices("ACGT", k=150)) for _ in range(4000)]
    # Inject 20% (800 / 4000) reads carrying Arima 4-enzyme fill-in junctions
    for i in range(0, 267):
        reads[i] = reads[i][:70] + "GATCGATC" + reads[i][78:]
    for i in range(267, 534):
        hinf_j = f"GA{rng.choice('ACGT')}TA{rng.choice('ACGT')}TC"  # GANTANTC
        reads[i] = reads[i][:66] + hinf_j + reads[i][74:]
    for i in range(534, 800):
        dde_j = f"CT{rng.choice('ACGT')}AT{rng.choice('ACGT')}AG"   # CTNATNAG
        reads[i] = reads[i][:66] + dde_j + reads[i][74:]

    preset, yahs_enz, _ = detect_hic_enzyme_preset(reads)
    assert preset == "arima_v2"
    assert yahs_enz == "GATC,GANTC,CTNAG,TTAA"

    # Also test 4-way split (5% GATCGATC + 5% GANTANTC + 5% CTNATNAG + 5% TTATAA = 20% total)
    reads_4way = ["".join(rng.choices("ACGT", k=150)) for _ in range(4000)]
    for i in range(0, 200):
        reads_4way[i] = reads_4way[i][:70] + "GATCGATC" + reads_4way[i][78:]
    for i in range(200, 400):
        reads_4way[i] = reads_4way[i][:66] + "GAATACTC" + reads_4way[i][74:]
    for i in range(400, 600):
        reads_4way[i] = reads_4way[i][:66] + "CTTATTAG" + reads_4way[i][74:]
    for i in range(600, 800):
        reads_4way[i] = reads_4way[i][:68] + "TTATAA" + reads_4way[i][74:]
    assert detect_hic_enzyme_preset(reads_4way)[0] == "arima_v2"

    # Verify C junction trimmer splits TTATAA (6 bp -> +3) and GANTANTC (8 bp -> +4) accurately
    hic_exe = ensure_asm_native_bins()["asm_hic_core"]
    fq_in = (
        f"@r_hinf\n{'ACGT'*10}GAATACTC{'TGCA'*10}\n+\n{'I'*88}\n"
        f"@r_mse\n{'ACGT'*10}TTATAA{'TGCA'*10}\n+\n{'I'*86}\n"
    )
    res = subprocess.run(
        [str(hic_exe), "--trim-junctions-fq", "--clip5", "0", "--motifs", HIC_ENZYME_PRESETS["arima_v2"]["junctions"]],
        input=fq_in,
        text=True,
        capture_output=True,
        check=True,
    )
    out_lines = res.stdout.splitlines()
    assert len(out_lines[1]) == 44  # 40 + 4 ('GAAT')
    assert len(out_lines[5]) == 43  # 40 + 3 ('TTA')


def test_6_galaxy_memory_clamp_incremental_waves_compleasm_failure_and_chrom_align_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Requirement 6 + Group 4: GALAXY_MEMORY_MB=65536 -> 64.0 GiB, incremental waves, compleasm rc, chrom_align labels."""
    # 6a. Unclamped 220 GiB selects 173.7 GiB `dual_concurrent` `bwa_mem2_5sp` on 3.1 Gb diploid;
    #     `GALAXY_MEMORY_MB=65536` clamps to 64.0 GiB and selects `strobealign_sp` (<= 54.4 GiB headroom)!
    monkeypatch.delenv("GALAXY_MEMORY_MB", raising=False)
    monkeypatch.delenv("FOCALOOP_MEMORY_MB", raising=False)
    monkeypatch.delenv("SLURM_MEM_PER_NODE", raising=False)
    plan_220 = choose_hic_execution_plan(3_100_000_000, is_diploid=True, memory_max_gib=220.0)
    assert plan_220.aligner == "bwa_mem2_5sp" and plan_220.topology == "dual_concurrent"
    assert plan_220.est_peak_ram_gib > 165.0

    monkeypatch.setenv("GALAXY_MEMORY_MB", "65536")
    assert resolve_effective_memory_max_gib(220.0) == pytest.approx(64.0)
    plan_64 = choose_hic_execution_plan(3_000_000_000, is_diploid=True, memory_max_gib=220.0)
    assert plan_64.memory_max_gib == pytest.approx(64.0)
    assert not (plan_64.aligner == "bwa_mem2_5sp" and plan_64.topology == "dual_concurrent")
    assert plan_64.aligner == "strobealign_sp"
    assert plan_64.est_peak_ram_gib <= 64.0 * 0.85

    # Finite cgroup v2 `memory.max` also clamps `memory_max_gib` when GALAXY_MEMORY_MB is unset
    monkeypatch.delenv("GALAXY_MEMORY_MB", raising=False)
    fake_cg = tmp_path / "cgroup"
    (fake_cg / "job1").mkdir(parents=True)
    (fake_cg / "job1" / "memory.max").write_text(str(32 * (1 << 30)) + "\n", encoding="ascii")
    fake_proc_cg = tmp_path / "proc_cgroup"
    fake_proc_cg.write_text("0::/job1\n", encoding="ascii")
    cg_gib = resolve_effective_memory_max_gib(220.0, cgroup_root=fake_cg, proc_cgroup=fake_proc_cg)
    assert cg_gib == pytest.approx(32.0)

    # 6b. Incremental wave-by-wave Hi-C alignment stops upstream at wave 3 without aligning waves 4..6!
    rng = random.Random(6006)
    ctg1 = "".join(rng.choices("ACGT", k=30_000))
    ctg2 = "".join(rng.choices("ACGT", k=25_000))
    contigs_fa = tmp_path / "wave_ctgs.fa"
    contigs_fa.write_text(f">ctg1\n{ctg1}\n>ctg2\n{ctg2}\n", encoding="ascii")

    # Generate 300 read pairs (>= 50 KB FASTQ so real alignment path executes; 6 waves of 50 pairs)
    r1_fq = tmp_path / "hic_r1.fq"
    r2_fq = tmp_path / "hic_r2.fq"
    rc_tbl = str.maketrans("ACGT", "TGCA")
    with open(r1_fq, "w", encoding="ascii") as f1, open(r2_fq, "w", encoding="ascii") as f2:
        for i in range(300):
            p1 = 200 + (i * 73) % (len(ctg1) - 400)
            p2 = 200 + (i * 89) % (len(ctg2) - 400)
            s1 = ctg1[p1 : p1 + 150]
            s2 = ctg2[p2 : p2 + 150].translate(rc_tbl)[::-1]
            f1.write(f"@pair_{i}\n{s1}\n+\n{'I'*150}\n")
            f2.write(f"@pair_{i}\n{s2}\n+\n{'I'*150}\n")

    wave_bin_dir = tmp_path / "wave_bins"
    wave_bin_dir.mkdir()
    mock_yahs = wave_bin_dir / "yahs"
    mock_yahs.write_text(
        f"#!{sys.executable}\nimport pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if '--version' in args:\n"
        "    print('1.2.2'); sys.exit(0)\n"
        "out = args[args.index('-o') + 1]\n"
        f"pathlib.Path(out + '_scaffolds_final.agp').write_text("
        f"'##agp-version\\t2.1\\nscaffold_1\\t1\\t30000\\t1\\tW\\tctg1\\t1\\t30000\\t+\\n"
        f"scaffold_1\\t30001\\t30200\\t2\\tN\\t200\\tscaffold\\tyes\\tproximity_ligation\\n"
        f"scaffold_1\\t30201\\t55200\\t3\\tW\\tctg2\\t1\\t25000\\t+\\n')\n"
        f"pathlib.Path(out + '_scaffolds_final.fa').write_text('>scaffold_1\\n{ctg1}' + 'N'*200 + '{ctg2}\\n')\n",
        encoding="utf-8",
    )
    mock_yahs.chmod(0o755)
    monkeypatch.setenv("PATH", f"{wave_bin_dir}:{os.environ.get('PATH', '')}")

    bins = ensure_asm_native_bins()
    w_res = _scaffold_one_haplotype_waves(
        contigs_fa,
        [r1_fq],
        [r2_fq],
        tmp_path / "scaf_waves",
        "wtest",
        aligner="strobealign_sp",
        yahs_enzymes="GATC,GANTC,CTNAG,TTAA",
        junction_motifs=HIC_ENZYME_PRESETS["arima_v2"]["junctions"],
        genome_size_bp=55_000,
        threads=4,
        dedup_bits=16,
        wave_pairs=50,
        rel_aun_tol=0.002,
        exhaustive=False,
        asm_hic_bin=bins["asm_hic_core"],
    )
    assert w_res["stop_reason"] == "WAVE_AUN_CONVERGED(wave=3)"
    assert [w["input_pairs_cum"] for w in w_res["waves"]] == [50, 100, 150]  # Waves 4..6 (pairs 151..300) NEVER aligned!

    # 6c. Compleasm non-zero exit reports COMPLEASM_FAILED_RC_<rc> (NOT NO_COMPLEASM_DB!) + reuse-work-dir fingerprint check
    fail_bin = tmp_path / "fail_comp_bin"
    fail_bin.mkdir()
    bad_comp = fail_bin / "compleasm"
    bad_comp.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(3)\n", encoding="utf-8")
    bad_comp.chmod(0o755)
    comp_db2 = tmp_path / "comp_db2"
    (comp_db2 / "lineages" / "eukaryota_odb12").mkdir(parents=True)
    monkeypatch.setenv("FOCALOOP_COMPLEASM_DB", str(comp_db2))
    monkeypatch.setenv("FOCALOOP_ALLOW_TOY_FALLBACK", "1")
    monkeypatch.setenv("PATH", f"{fail_bin}:{os.environ.get('PATH', '')}")

    lr1 = tmp_path / "in1.fq"
    lr2 = tmp_path / "in2.fq"
    seq_a = "".join(rng.choices("ACGT", k=4000))
    seq_b = "".join(rng.choices("ACGT", k=5500))
    lr1.write_text(f"@a\n{seq_a}\n+\n{'I'*len(seq_a)}\n", encoding="ascii")
    lr2.write_text(f"@b\n{seq_b}\n+\n{'I'*len(seq_b)}\n", encoding="ascii")

    shared_work = tmp_path / "shared_work"
    shared_work.mkdir()
    m1 = run_assemblyloop_galaxy(
        out_primary=tmp_path / "p_a.fa",
        out_haplotypes_dir=tmp_path / "h_a",
        out_organelle=tmp_path / "o_a.fa",
        out_pretext_dir=tmp_path / "pr_a",
        out_summary=tmp_path / "s_a.tsv",
        out_report=tmp_path / "r_a.html",
        state_dir=tmp_path / "sd_a",
        reuse_work_dir=shared_work,
        long_reads=[lr1],
        mode="haploid",
        tech="ont",
    )
    assert m1["compleasm_status"] == "COMPLEASM_FAILED_RC_3"
    assert m1["purge_gate"] == "SKIP_PURGE_DUPS_COMPLEASM_FAILED_RC_3"
    assert "minimap2" in m1["tool_versions"] and "FastGA" in m1["tool_versions"]
    assert m1["kmer_qc"] is not None and m1["kmer_qc"]["kmer_qv"] >= 50.0

    # Different input `lr2` on the SAME `reuse_work_dir` MUST invalidate cached contigs from `lr1`!
    m2 = run_assemblyloop_galaxy(
        out_primary=tmp_path / "p_b.fa",
        out_haplotypes_dir=tmp_path / "h_b",
        out_organelle=tmp_path / "o_b.fa",
        out_pretext_dir=tmp_path / "pr_b",
        out_summary=tmp_path / "s_b.tsv",
        out_report=tmp_path / "r_b.html",
        state_dir=tmp_path / "sd_b",
        reuse_work_dir=shared_work,
        long_reads=[lr2],
        mode="haploid",
        tech="ont",
    )
    assert m2["primary_stats"]["total_bp"] == len(seq_b)

    # 6d. ChromAlign records `minimap2_preset`, `ref_alignment_identity_qv`, `interchrom_chimera_or_fusion_count`, and clean report labels
    ref_chr = "".join(rng.choices("ACGT", k=70_000))
    asm_chr_arr = list(ref_chr)
    for pos in range(100, len(asm_chr_arr), 100):  # 1% divergence -> QV-scale ~ 20.0
        asm_chr_arr[pos] = next(b for b in "ACGT" if b != asm_chr_arr[pos])
    asm_chr = "".join(asm_chr_arr)

    ref_p = tmp_path / "ca_ref.fa"
    asm_p = tmp_path / "ca_asm.fa"
    ref_p.write_text(f">chr1\n{ref_chr}\n", encoding="ascii")
    asm_p.write_text(f">scaf1\n{asm_chr}\n", encoding="ascii")

    ca_tsv = tmp_path / "ca.tsv"
    ca_json = tmp_path / "ca.json"
    ca_res = run_chrom_to_chrom_alignability(
        asm_fasta=asm_p,
        ref_fasta=ref_p,
        out_tsv=ca_tsv,
        out_json=ca_json,
        aligner="minimap2",
        threads=2,
    )
    assert ca_res["minimap2_preset"] in ("asm5", "asm10", "asm20")
    assert ca_res["ref_alignment_identity_qv"] == pytest.approx(20.0, abs=0.5)
    assert "interchrom_chimera_or_fusion_count" in ca_res
    tsv_rows = list(csv.DictReader(ca_tsv.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    assert tsv_rows[0]["minimap2_preset"] == ca_res["minimap2_preset"]

    rep_ca = tmp_path / "rep_with_ca.html"
    run_assemblyloop_galaxy(
        out_primary=tmp_path / "p_ca.fa",
        out_haplotypes_dir=tmp_path / "h_ca",
        out_organelle=tmp_path / "o_ca.fa",
        out_pretext_dir=tmp_path / "pr_ca",
        out_summary=tmp_path / "s_ca.tsv",
        out_report=rep_ca,
        state_dir=tmp_path / "sd_ca",
        long_reads=[lr2],
        ref_fasta=ref_p,
        ref_aligner="minimap2",
        mode="haploid",
        tech="ont",
    )
    rep_html_txt = rep_ca.read_text(encoding="utf-8")
    assert "Ref Alignment Identity (QV-scale):" in rep_html_txt
    assert "Empirical QV:" not in rep_html_txt
    assert "interchrom_chimera_or_fusion_count" in rep_html_txt


def test_7_r2_multipass_bridge_ids_diploid_extra_ref_and_vanilla_hifiasm_fifo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-2 audit regressions: multi-pass unique bridge_ids, diploid extra_ref_fastas competition, vanilla hifiasm FIFO staging."""
    import threading
    from focaloop.assemblyloop.contig import probe_hifiasm_streaming, run_contig_assembly
    from focaloop.assemblyloop.state_ops import rebuild_fasta_from_agp
    from focaloop.assemblyloop.zoom import close_gaps_with_long_reads

    rng = random.Random(7007)

    # 7A. Two sequential gap-closing passes on a 2-gap scaffold must emit distinct bridge_ids (_p1_g0 vs _p2_g0)
    #     so rebuild_fasta_from_agp reproduces the exact final sequence without overwriting Pass 1's bridge!
    c1 = "".join(rng.choices("ACGT", k=3000))
    c2 = "".join(rng.choices("ACGT", k=3000))
    c3 = "".join(rng.choices("ACGT", k=3000))
    fill1 = "GATTACA" * 25   # 175 bp true bridge for gap 1
    fill2 = "CCGTAAG" * 35   # 245 bp true bridge for gap 2

    ctgs_fa = tmp_path / "hap1_contigs.fa"
    ctgs_fa.write_text(f">ctg1\n{c1}\n>ctg2\n{c2}\n>ctg3\n{c3}\n", encoding="ascii")
    scaf_fa = tmp_path / "scaf.fa"
    scaf_fa.write_text(f">scaf1\n{c1}{'N'*200}{c2}{'N'*200}{c3}\n", encoding="ascii")
    agp_p = tmp_path / "scaf.agp"
    write_agp_rows(
        [
            {"object": "scaf1", "object_beg": 1, "object_end": 3000, "part_number": 1, "part_type": "W", "component_id": "ctg1", "component_beg": 1, "component_end": 3000, "orientation": "+"},
            {"object": "scaf1", "object_beg": 3001, "object_end": 3200, "part_number": 2, "part_type": "N", "gap_length": 200, "gap_type": "scaffold", "linkage": "yes", "linkage_evidence": "paired-ends"},
            {"object": "scaf1", "object_beg": 3201, "object_end": 6200, "part_number": 3, "part_type": "W", "component_id": "ctg2", "component_beg": 1, "component_end": 3000, "orientation": "+"},
            {"object": "scaf1", "object_beg": 6201, "object_end": 6400, "part_number": 4, "part_type": "N", "gap_length": 200, "gap_type": "scaffold", "linkage": "yes", "linkage_evidence": "paired-ends"},
            {"object": "scaf1", "object_beg": 6401, "object_end": 9400, "part_number": 5, "part_type": "W", "component_id": "ctg3", "component_beg": 1, "component_end": 3000, "orientation": "+"},
        ],
        agp_p,
    )

    reads_pass1 = tmp_path / "pass1_ul.fa"
    reads_pass1.write_text(
        "".join(f">p1_{k}\n{c1[-1200:] + fill1 + c2[:1200]}\n" for k in range(4)),
        encoding="ascii",
    )
    reads_pass2 = tmp_path / "pass2_ul.fa"
    reads_pass2.write_text(
        "".join(f">p2_{k}\n{c2[-1200:] + fill2 + c3[:1200]}\n" for k in range(4)),
        encoding="ascii",
    )

    out_p1 = tmp_path / "scaf_p1.fa"
    r1 = close_gaps_with_long_reads(
        scaf_fa, [reads_pass1], out_p1, agp_path=agp_p, out_agp=agp_p, contigs_fasta_append=ctgs_fa,
        read_preset="map-hifi", threads=2, assembly_label="hap1",
    )
    assert r1["n_gaps_closed"] == 1
    out_p2 = tmp_path / "scaf_p2.fa"
    r2 = close_gaps_with_long_reads(
        out_p1, [reads_pass2], out_p2, agp_path=agp_p, out_agp=agp_p, contigs_fasta_append=ctgs_fa,
        read_preset="map-hifi", threads=2, assembly_label="hap1",
    )
    assert r2["n_gaps_closed"] == 1

    rebuilt_fa = tmp_path / "rebuilt_from_agp.fa"
    rebuild_fasta_from_agp(ctgs_fa, agp_p, rebuilt_fa)
    expected_final = c1 + fill1 + c2 + fill2 + c3
    assert read_fasta(out_p2)[0][1] == expected_final
    assert read_fasta(rebuilt_fa)[0][1] == expected_final, "Bridge ID collision corrupted AGP-rebuilt scaffold sequence!"

    # 7B. Competitive diploid gap closing (`extra_ref_fastas`) rejects hap2 reads while closing hap1 with hap1 reads
    flk_l_h1 = "".join(rng.choices("ACGT", k=2500))
    flk_r_h1 = "".join(rng.choices("ACGT", k=2500))
    # Create homologous hap2 flanks with ~1.5% heterozygous divergence
    mut_map = {"A": "G", "G": "A", "C": "T", "T": "C"}
    flk_l_h2 = "".join(mut_map[b] if i % 65 == 0 else b for i, b in enumerate(flk_l_h1))
    flk_r_h2 = "".join(mut_map[b] if i % 65 == 0 else b for i, b in enumerate(flk_r_h1))
    fill_h1 = "AACCGGTT" * 20   # 160 bp hap1 allele
    fill_h2 = "TTGGCCAA" * 45   # 360 bp hap2 allele

    hap1_gapped = tmp_path / "hap1_gap.fa"
    hap2_ref = tmp_path / "hap2_ref.fa"
    hap1_gapped.write_text(f">h1_scaf\n{flk_l_h1}{'N'*200}{flk_r_h1}\n", encoding="ascii")
    hap2_ref.write_text(f">h2_scaf\n{flk_l_h2}{fill_h2}{flk_r_h2}\n", encoding="ascii")

    mixed_dip_reads = tmp_path / "mixed_dip_reads.fa"
    mixed_dip_reads.write_text(
        "".join(f">h2_r{k}\n{flk_l_h2[-1200:] + fill_h2 + flk_r_h2[:1200]}\n" for k in range(6))
        + "".join(f">h1_r{k}\n{flk_l_h1[-1200:] + fill_h1 + flk_r_h1[:1200]}\n" for k in range(4)),
        encoding="ascii",
    )
    hap1_closed = tmp_path / "hap1_closed.fa"
    res_dip = close_gaps_with_long_reads(
        hap1_gapped,
        [mixed_dip_reads],
        hap1_closed,
        extra_ref_fastas=[hap2_ref],
        read_preset="map-hifi",
        threads=2,
        assembly_label="hap1",
    )
    assert res_dip["n_gaps_closed"] == 1
    assert read_fasta(hap1_closed)[0][1] == (flk_l_h1 + fill_h1 + flk_r_h1)

    # 7C. Vanilla Bioconda hifiasm (`--stream-ram-gb` absent in `-h`) stages FIFO stream inputs cleanly
    van_bin = tmp_path / "van_hifi_bin"
    van_bin.mkdir()
    van_hifi = van_bin / "hifiasm"
    van_hifi.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "if '-h' in sys.argv or '--help' in sys.argv:\n"
        "    print('Usage: hifiasm [options] <in.fq>')\n"
        "    sys.exit(0)\n"
        "out_pref = sys.argv[sys.argv.index('-o') + 1]\n"
        "in_file = sys.argv[-1]\n"
        "assert in_file != '-' and os.path.isfile(in_file), f'Expected staged regular file, got {in_file}'\n"
        "open(out_pref + '.bp.p_ctg.gfa', 'w').write('S\\tptg000001l\\t' + 'ACGT'*500 + '\\tLN:i:2000\\n')\n",
        encoding="utf-8",
    )
    van_hifi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{van_bin}:{os.environ.get('PATH', '')}")
    monkeypatch.delenv("FOCALOOP_ALLOW_TOY_FALLBACK", raising=False)
    assert probe_hifiasm_streaming(van_hifi) is False

    fifo_lr = tmp_path / "reads_pipe.fifo"
    os.mkfifo(fifo_lr)

    def _feed_fifo():
        with open(fifo_lr, "w", encoding="ascii") as fw:
            s_r = "ACGT" * 400
            fw.write(f"@r1\n{s_r}\n+\n{'I'*len(s_r)}\n")

    th_f = threading.Thread(target=_feed_fifo, daemon=True)
    th_f.start()
    ctg_van = run_contig_assembly([fifo_lr], tmp_path / "van_out", prefix="vanfifo", tech="ont", mode="haploid", threads=2)
    th_f.join(timeout=10)
    assert ctg_van["hap1_fa"].is_file() and len(read_fasta(ctg_van["hap1_fa"])[0][1]) == 2000
