"""Tests for single-pass streaming `asm_trim_core -> hifiasm` integration, vanilla fallback, and container recipes."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import pytest

from focaloop.assemblyloop.contig import probe_hifiasm_streaming, run_contig_assembly
from focaloop.assemblyloop.decon import run_sensor_and_partition_fasta, scan_and_clean_technical_adapters
from focaloop.cli import main as cli_main
from focaloop.engine import STATE_META
from focaloop.streamer import read_fasta

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_synthetic_reads(path: Path, *, seed: int = 42, genome_len: int = 18_000, n_reads: int = 120) -> str:
    rng = random.Random(seed)
    genome = "".join(rng.choices("ACGT", k=genome_len))
    lines: list[str] = []
    for idx in range(n_reads):
        rlen = 2400
        off = rng.randint(0, genome_len - rlen)
        sub = genome[off : off + rlen]
        qual = "".join(rng.choices("FGHIJK", k=rlen))
        lines.append(f"@lr_{idx}\n{sub}\n+\n{qual}\n")
    if str(path).endswith(".gz"):
        with gzip.open(path, "wt", encoding="ascii") as gz:
            gz.writelines(lines)
    else:
        path.write_text("".join(lines), encoding="ascii")
    return genome


def _make_mock_hifiasm(bin_dir: Path, log_json: Path, *, streaming: bool) -> Path:
    exe = bin_dir / "hifiasm"
    help_line = "  --stream-ram-gb FLOAT\n  --no-write-bin\n" if streaming else "  -o STR\n"
    script = f"""#!{sys.executable}
import json, pathlib, stat, sys

args = sys.argv[1:]
if "-h" in args or "--help" in args or not args:
    sys.stderr.write({help_line!r})
    sys.exit(0)

out_prefix = args[args.index("-o") + 1]
stdin_bytes = b""
if args[-1] == "-":
    stdin_bytes = sys.stdin.buffer.read()

hic_info = {{}}
if "--h1" in args and "--h2" in args:
    h1 = pathlib.Path(args[args.index("--h1") + 1])
    h2 = pathlib.Path(args[args.index("--h2") + 1])
    hic_info["h1_is_fifo"] = stat.S_ISFIFO(h1.stat().st_mode)
    hic_info["h2_is_fifo"] = stat.S_ISFIFO(h2.stat().st_mode)
    hic_info["h1_bytes"] = len(h1.read_bytes())
    hic_info["h2_bytes"] = len(h2.read_bytes())

rec = {{
    "argv": args,
    "stdin_len": len(stdin_bytes),
    "hic": hic_info,
}}
pathlib.Path({str(log_json)!r}).write_text(json.dumps(rec), encoding="utf-8")

seq_a = "ACGT" * 1500
seq_b = "TGCA" * 1400
if "--h1" in args:
    pathlib.Path(out_prefix + ".hic.hap1.p_ctg.gfa").write_text(f"S\\th1_ctg1\\t{{seq_a}}\\n", encoding="ascii")
    pathlib.Path(out_prefix + ".hic.hap2.p_ctg.gfa").write_text(f"S\\th2_ctg1\\t{{seq_b}}\\n", encoding="ascii")
elif "-1" in args and "-2" in args:
    pathlib.Path(out_prefix + ".dip.hap1.p_ctg.gfa").write_text(f"S\\tt1_ctg1\\t{{seq_a}}\\n", encoding="ascii")
    pathlib.Path(out_prefix + ".dip.hap2.p_ctg.gfa").write_text(f"S\\tt2_ctg1\\t{{seq_b}}\\n", encoding="ascii")
else:
    pathlib.Path(out_prefix + ".bp.p_ctg.gfa").write_text(f"S\\tp_ctg1\\t{{seq_a}}\\n", encoding="ascii")
    if not ("--no-write-bin" in args):
        pathlib.Path(out_prefix + ".ec.bin").write_bytes(b"BIN")
"""
    exe.write_text(script, encoding="utf-8")
    exe.chmod(0o755)
    return exe


def test_probe_streaming_pipe_across_modes_and_vanilla_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FOCALOOP_ALLOW_TOY_FALLBACK", raising=False)
    lr_gz = tmp_path / "reads.fastq.gz"
    genome = _write_synthetic_reads(lr_gz, seed=101)

    # 1. Streaming-capable hifiasm probe and single-pass pipe across ONT, Trio, and Hi-C FIFO modes
    stream_bin = tmp_path / "stream_bin"
    stream_bin.mkdir()
    log_json = tmp_path / "stream_call.json"
    stream_exe = _make_mock_hifiasm(stream_bin, log_json, streaming=True)
    # Minimal mock yak for trio mode
    mock_yak = stream_bin / "yak"
    mock_yak.write_text(
        f"#!{sys.executable}\nimport pathlib, sys\n"
        "out = sys.argv[sys.argv.index('-o') + 1]\n"
        "for a in sys.argv[2:]:\n"
        "    if not a.startswith('-') and a != out:\n"
        "        open(a, 'rb').read()\n"
        "pathlib.Path(out).write_bytes(b'YAKDB' * 64)\n",
        encoding="utf-8",
    )
    mock_yak.chmod(0o755)
    # Enable toy fallback ONLY for post-contig Hi-C scaffolding if yahs/bwa-mem2 are absent, so test runs anywhere
    monkeypatch.setenv("PATH", f"{stream_bin}:{os.environ.get('PATH', '')}")
    assert probe_hifiasm_streaming(stream_exe) is True

    # Mode A: ONT haploid (`--ont -l0 --no-write-bin --stream-ram-gb 0 -`), reusing work_dir to verify 0 clean_*.fastq.gz
    work_ont = tmp_path / "work_ont"
    work_ont.mkdir()
    sdir_ont = tmp_path / "state_ont"
    rc_ont = cli_main([
        "assemblyloop",
        "--sample-name", "ont_sp",
        "--tech", "ont",
        "--mode", "haploid",
        "--budget", "exhaustive",
        "--long-reads", str(lr_gz),
        "--reuse-work-dir", str(work_ont),
        "--state-dir", str(sdir_ont),
        "--out-primary", str(tmp_path / "ont_prim.fa"),
        "--out-haplotypes-dir", str(tmp_path / "ont_haps"),
        "--out-organelle", str(tmp_path / "ont_org.fa"),
        "--out-pretext-dir", str(tmp_path / "ont_pre"),
        "--out-summary", str(tmp_path / "ont_sum.tsv"),
        "--out-report", str(tmp_path / "ont_rep.html"),
    ])
    assert rc_ont == 0
    logged_ont = json.loads(log_json.read_text(encoding="utf-8"))
    assert "--ont" in logged_ont["argv"]
    assert "-l0" in logged_ont["argv"]
    assert logged_ont["argv"][-4:] == ["--no-write-bin", "--stream-ram-gb", "0", "-"]
    assert logged_ont["stdin_len"] > 100_000
    assert list(work_ont.glob("clean_*.fastq*")) == []
    assert list((work_ont / "contigs").glob("*.bin")) == []
    meta_ont = json.loads((sdir_ont / STATE_META).read_text(encoding="utf-8"))
    assert meta_ont["hifiasm_streaming"] is True

    # Mode B: Trio diploid (`-1 pat.yak -2 mat.yak --no-write-bin --stream-ram-gb 0 -`)
    pat_fq = tmp_path / "pat.fastq.gz"
    mat_fq = tmp_path / "mat.fastq.gz"
    with gzip.open(pat_fq, "wt", encoding="ascii") as fp, gzip.open(mat_fq, "wt", encoding="ascii") as fm:
        fp.write(f"@p1\n{genome[:300]}\n+\n{'I'*300}\n")
        fm.write(f"@m1\n{genome[300:600]}\n+\n{'I'*300}\n")
    work_trio = tmp_path / "work_trio"
    work_trio.mkdir()
    sdir_trio = tmp_path / "state_trio"
    assert cli_main([
        "assemblyloop",
        "--sample-name", "trio_sp",
        "--tech", "hifi",
        "--mode", "trio_diploid",
        "--budget", "exhaustive",
        "--long-reads", str(lr_gz),
        "--paternal-reads", str(pat_fq),
        "--maternal-reads", str(mat_fq),
        "--reuse-work-dir", str(work_trio),
        "--state-dir", str(sdir_trio),
        "--out-primary", str(tmp_path / "trio_prim.fa"),
        "--out-haplotypes-dir", str(tmp_path / "trio_haps"),
        "--out-organelle", str(tmp_path / "trio_org.fa"),
        "--out-pretext-dir", str(tmp_path / "trio_pre"),
        "--out-summary", str(tmp_path / "trio_sum.tsv"),
        "--out-report", str(tmp_path / "trio_rep.html"),
    ]) == 0
    logged_trio = json.loads(log_json.read_text(encoding="utf-8"))
    assert "-1" in logged_trio["argv"] and "-2" in logged_trio["argv"]
    assert logged_trio["argv"][-4:] == ["--no-write-bin", "--stream-ram-gb", "0", "-"]
    assert list(work_trio.glob("clean_*.fastq*")) == []
    assert (tmp_path / "trio_haps" / "hap1.fasta").is_file()
    assert (tmp_path / "trio_haps" / "hap2.fasta").is_file()

    # Mode C: Direct `run_contig_assembly` Hi-C diploid with multi-lane gzipped R1/R2 -> POSIX FIFOs
    hic_r1_a = tmp_path / "hic_r1_lane1.fq.gz"
    hic_r1_b = tmp_path / "hic_r1_lane2.fq.gz"
    hic_r2_a = tmp_path / "hic_r2_lane1.fq.gz"
    hic_r2_b = tmp_path / "hic_r2_lane2.fq.gz"
    for p, tag in ((hic_r1_a, "1a"), (hic_r1_b, "1b"), (hic_r2_a, "2a"), (hic_r2_b, "2b")):
        with gzip.open(p, "wt", encoding="ascii") as gz:
            for k in range(25):
                gz.write(f"@{tag}_{k}\n{genome[k*100 : k*100+150]}\n+\n{'I'*150}\n")
    ctg_hic = run_contig_assembly(
        [lr_gz],
        tmp_path / "ctg_hic",
        prefix="hic_sp",
        tech="hifi",
        mode="hic_diploid",
        hic_r1_files=[hic_r1_a, hic_r1_b],
        hic_r2_files=[hic_r2_a, hic_r2_b],
        stream_from_trim=True,
    )
    logged_hic = json.loads(log_json.read_text(encoding="utf-8"))
    assert logged_hic["hic"]["h1_is_fifo"] is True
    assert logged_hic["hic"]["h2_is_fifo"] is True
    assert logged_hic["hic"]["h1_bytes"] > 10_000
    assert logged_hic["hic"]["h2_bytes"] > 10_000
    assert logged_hic["argv"][-4:] == ["--no-write-bin", "--stream-ram-gb", "0", "-"]
    assert ctg_hic["hap1_fa"].is_file() and ctg_hic["hap2_fa"].is_file()

    # 2. Vanilla hifiasm fallback when `--stream-ram-gb` is absent from `hifiasm -h`
    van_bin = tmp_path / "vanilla_bin"
    van_bin.mkdir()
    van_log = tmp_path / "vanilla_call.json"
    van_exe = _make_mock_hifiasm(van_bin, van_log, streaming=False)
    monkeypatch.setenv("PATH", f"{van_bin}:{os.environ.get('PATH', '')}")
    assert probe_hifiasm_streaming(van_exe) is False

    sdir_van = tmp_path / "state_van"
    assert cli_main([
        "assemblyloop",
        "--sample-name", "van_sp",
        "--tech", "hifi",
        "--mode", "primary_alt",
        "--budget", "exhaustive",
        "--long-reads", str(lr_gz),
        "--state-dir", str(sdir_van),
        "--out-primary", str(tmp_path / "van_prim.fa"),
        "--out-haplotypes-dir", str(tmp_path / "van_haps"),
        "--out-organelle", str(tmp_path / "van_org.fa"),
        "--out-pretext-dir", str(tmp_path / "van_pre"),
        "--out-summary", str(tmp_path / "van_sum.tsv"),
        "--out-report", str(tmp_path / "van_rep.html"),
    ]) == 0
    logged_van = json.loads(van_log.read_text(encoding="utf-8"))
    assert "--stream-ram-gb" not in logged_van["argv"]
    assert "--no-write-bin" not in logged_van["argv"]
    assert logged_van["argv"][-1].endswith("clean_0.fastq.gz")
    meta_van = json.loads((sdir_van / STATE_META).read_text(encoding="utf-8"))
    assert meta_van["hifiasm_streaming"] is False


def test_container_recipes_build_streaming_hifiasm_branch() -> None:
    dockerfile = (REPO_ROOT / "container" / "Dockerfile").read_text(encoding="utf-8")
    apptainer = (REPO_ROOT / "container" / "Apptainer.def").read_text(encoding="utf-8")
    env_yml = (REPO_ROOT / "container" / "environment.yml").read_text(encoding="utf-8")

    for line in env_yml.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            assert not stripped.startswith("- hifiasm"), f"Vanilla bioconda hifiasm still listed in environment.yml: {line}"

    for recipe_name, text in (("Dockerfile", dockerfile), ("Apptainer.def", apptainer)):
        assert "https://github.com/nekrut/hifiasm.git" in text, recipe_name
        assert "feat/single-pass-stream" in text, recipe_name
        assert "--stream-ram-gb" in text, recipe_name
        assert "--no-write-bin" in text, recipe_name


def test_technical_adapter_cleaning_tandem_mitogenome_and_iwc_harness_portability(tmp_path: Path) -> None:
    rng = random.Random(31415)
    truseq = "AATGATACGGCGACCACCGAGATCTACACTCTTTCCCTACACGACGCTCTTCCGATCT"
    left = "".join(rng.choices("ACGT", k=600))
    right = "".join(rng.choices("ACGT", k=600))

    # Internal adapter is hard-masked with Ns (FIX), terminal adapter is trimmed (ACTION_TRIM)
    masked_seq, ev_mid = scan_and_clean_technical_adapters(left + truseq + right)
    assert len(ev_mid) == 1 and ev_mid[0]["mask_action"] == "FIX"
    assert ev_mid[0]["range_1based"] == f"601..{600 + len(truseq)}"
    assert masked_seq[600 : 600 + len(truseq)] == "N" * len(truseq)

    trimmed_seq, ev_end = scan_and_clean_technical_adapters(truseq + left)
    assert len(ev_end) == 1 and ev_end[0]["mask_action"] == "ACTION_TRIM"
    assert trimmed_seq == left

    # AT-rich 2x tandem circular mitogenome concatemer with conserved 12S/COX1 hallmarks routes cleanly to organelle.fa trimmed to 1x monomer
    mito_hallmarks = "CAAGTCGTAACATGGTA" + "GGTCAACAAATCATAAAGATATTGG"
    at_mito_bg = "".join(rng.choices("AAATCG", k=15_300 - len(mito_hallmarks)))
    at_mito_monomer = at_mito_bg[:5_000] + mito_hallmarks + at_mito_bg[5_000:]
    concatemer = at_mito_monomer + at_mito_monomer[:14_900]
    in_fa = tmp_path / "in_decon.fa"
    in_fa.write_text(f">mito_concat\n{concatemer}\n>host_scaf\n{left + truseq + right}\n", encoding="ascii")
    adap_tsv = tmp_path / "adaptors.tsv"
    decs = {
        d.contig: d
        for d in run_sensor_and_partition_fasta(
            in_fa,
            tmp_path / "nuc.fa",
            tmp_path / "org.fa",
            tmp_path / "cob.fa",
            tmp_path / "aud.tsv",
            out_adaptor_tsv=adap_tsv,
        )
    }
    assert decs["mito_concat"].verdict == "ORGANELLE_MITO"
    org_recs = read_fasta(tmp_path / "org.fa")
    assert len(org_recs) == 1 and len(org_recs[0][1]) == 15_300
    assert "host_scaf\t" in adap_tsv.read_text(encoding="utf-8")

    # Verify scripts/iwc_vgp_test_harness.py has zero personal paths and clean CLI --help
    from .test_portability import FORBIDDEN_PERSONAL_PATHS

    harness = REPO_ROOT / "scripts" / "iwc_vgp_test_harness.py"
    assert harness.is_file()
    htxt = harness.read_text(encoding="utf-8")
    assert not FORBIDDEN_PERSONAL_PATHS.search(htxt)
    help_res = subprocess.run([sys.executable, str(harness), "--help"], capture_output=True, text=True, check=True)
    assert "--iwc-vgp-dir" in help_res.stdout


def test_live_bit_identical_assembly_against_vanilla_hifiasm_when_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream_cand = os.environ.get("HIFIASM_STREAM_BIN") or str(REPO_ROOT.parent / "hifiasm" / "hifiasm")
    vanilla_cand = os.environ.get("HIFIASM_VANILLA_BIN") or str(REPO_ROOT.parent / "bench" / "hifiasm_vanilla")
    if not (Path(stream_cand).is_file() and Path(vanilla_cand).is_file()):
        pytest.skip("Compiled streaming and vanilla hifiasm binaries not present in sibling workspace")

    monkeypatch.delenv("FOCALOOP_ALLOW_TOY_FALLBACK", raising=False)
    rng = random.Random(202611)
    chr1 = "".join(rng.choices("ACGT", k=45_000))
    mut = {"A": "G", "G": "A", "C": "T", "T": "C"}
    chr2_chars = list(chr1)
    for pos in range(150, len(chr2_chars), 120):
        chr2_chars[pos] = mut[chr2_chars[pos]]
    chr2 = "".join(chr2_chars)

    lr_fq = tmp_path / "dip_reads.fastq.gz"
    r1_fq = tmp_path / "hic_r1.fastq.gz"
    r2_fq = tmp_path / "hic_r2.fastq.gz"
    rc_tbl = str.maketrans("ACGT", "TGCA")

    with gzip.open(lr_fq, "wt", encoding="ascii") as flr:
        rid = 0
        for hap in (chr1, chr2):
            for start in range(0, len(hap) - 5000 + 1, 750):
                sub = hap[start : start + 5000]
                q = "".join(rng.choices("GHIJK", k=len(sub)))
                flr.write(f"@read_{rid}\n{sub}\n+\n{q}\n")
                rid += 1
            sub_end = hap[-5000:]
            flr.write(f"@read_{rid}\n{sub_end}\n+\n{'J'*len(sub_end)}\n")
            rid += 1

    with gzip.open(r1_fq, "wt", encoding="ascii") as f1, gzip.open(r2_fq, "wt", encoding="ascii") as f2:
        pid = 0
        for hap in (chr1, chr2):
            for _ in range(900):
                a = rng.randint(0, len(hap) - 160)
                b = min(len(hap) - 150, a + rng.randint(1500, 18_000))
                s1 = hap[a : a + 150]
                s2 = hap[b : b + 150].translate(rc_tbl)[::-1]
                f1.write(f"@hp_{pid}/1\n{s1}\n+\n{'I'*150}\n")
                f2.write(f"@hp_{pid}/2\n{s2}\n+\n{'I'*150}\n")
                pid += 1

    s_dir = tmp_path / "sbin"
    v_dir = tmp_path / "vbin"
    s_dir.mkdir()
    v_dir.mkdir()
    (s_dir / "hifiasm").symlink_to(Path(stream_cand).resolve())
    (v_dir / "hifiasm").symlink_to(Path(vanilla_cand).resolve())
    base_path = os.environ.get("PATH", "")

    for mode, tech in (("haploid", "hifi"), ("haploid", "ont"), ("hic_diploid", "hifi")):
        monkeypatch.setenv("PATH", f"{s_dir}:{base_path}")
        out_s = run_contig_assembly(
            [lr_fq],
            tmp_path / f"stream_{mode}_{tech}",
            prefix="cmp",
            tech=tech,
            mode=mode,
            genome_size_bp=45_000,
            hic_r1_files=[r1_fq] if mode == "hic_diploid" else None,
            hic_r2_files=[r2_fq] if mode == "hic_diploid" else None,
            threads=4,
            stream_from_trim=True,
            stream_ram_gb=0.0,
        )
        assert list((tmp_path / f"stream_{mode}_{tech}").glob("*.bin")) == []

        monkeypatch.setenv("PATH", f"{v_dir}:{base_path}")
        out_v = run_contig_assembly(
            [lr_fq],
            tmp_path / f"vanilla_{mode}_{tech}",
            prefix="cmp",
            tech=tech,
            mode=mode,
            genome_size_bp=45_000,
            hic_r1_files=[r1_fq] if mode == "hic_diploid" else None,
            hic_r2_files=[r2_fq] if mode == "hic_diploid" else None,
            threads=4,
            stream_from_trim=True,
        )
        assert _sha256(out_s["hap1_gfa"]) == _sha256(out_v["hap1_gfa"]), f"Mismatch on {mode}/{tech} hap1_gfa"
        assert _sha256(out_s["hap1_fa"]) == _sha256(out_v["hap1_fa"]), f"Mismatch on {mode}/{tech} hap1_fa"
        if mode == "hic_diploid":
            assert _sha256(out_s["hap2_gfa"]) == _sha256(out_v["hap2_gfa"])
            assert _sha256(out_s["hap2_fa"]) == _sha256(out_v["hap2_fa"])
        assert len(read_fasta(out_s["hap1_fa"])) >= 1
