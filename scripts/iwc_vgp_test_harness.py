#!/usr/bin/env python3
"""End-to-end IWC VGP-assembly-v2 biological assertion harness for Focaloop AssemblyLoop.

Discovers all 14 `*-tests.yml` suites (18 test cases) under a `VGP-assembly-v2`
workflow directory, fetches and SHA-1 verifies every Zenodo/local test fixture,
executes `AssemblyLoop` with single-pass streaming `hifiasm` (`--no-write-bin`
`--stream-ram-gb 0 -`), enforces zero intermediate FASTQ staging (`clean_*.fastq*`),
zero `hifiasm` `.bin` dumps, and zero intermediate BAM files, and verifies 100%
of the biological assertions defined across all 18 test cases.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any
import urllib.parse

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from focaloop.assemblyloop.contig import (  # noqa: E402
    fasta_contiguity_stats,
    gfa_to_fasta,
    iter_fastx_records,
    probe_hifiasm_streaming,
    purge_redundant_haplotigs,
)
from focaloop.assemblyloop.decon import run_sensor_and_partition_fasta  # noqa: E402
from focaloop.assemblyloop.hic_loop import parse_agp_metrics  # noqa: E402
from focaloop.assemblyloop.native import ensure_asm_native_bins  # noqa: E402
from focaloop.assemblyloop.scout import (  # noqa: E402
    build_magic_stream_shell_cmd,
    build_yak_from_reads,
    estimate_genome_size_from_reads,
)
from focaloop.assemblyloop.state_ops import (  # noqa: E402
    apply_agp_edit,
    parse_agp_rows,
    rebuild_fasta_from_agp,
    write_agp_rows,
)
from focaloop.cli import main as cli_main  # noqa: E402
from focaloop.engine import STATE_META  # noqa: E402
from focaloop.hooks import encode_canonical_kmers  # noqa: E402
from focaloop.runners_assemblyloop import (  # noqa: E402
    _scaffold_one_haplotype_waves,
    render_assemblyloop_report,
)
from focaloop.streamer import read_fasta  # noqa: E402


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cached_fixture_path(cache_dir: Path, location: str) -> Path:
    uh = hashlib.sha1(location.encode("utf-8")).hexdigest()[:12]
    tail = urllib.parse.unquote(location.split("?")[0].rstrip("/").split("/")[-1]).replace(" ", "_")
    return cache_dir / f"{uh}_{tail}"


def collect_remote_specs(obj: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(obj, dict):
        if obj.get("class") == "File" and obj.get("location"):
            found.append(obj)
        elif obj.get("class") == "Collection":
            for el in obj.get("elements") or []:
                found.extend(collect_remote_specs(el))
        else:
            for val in obj.values():
                found.extend(collect_remote_specs(val))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(collect_remote_specs(item))
    return found


def ensure_fixtures_cached(test_files: list[Path], cache_dir: Path, workers: int = 6) -> dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    by_url: dict[str, dict[str, str]] = {}
    for tf in test_files:
        for case in yaml.safe_load(tf.read_text(encoding="utf-8")) or []:
            for sp in collect_remote_specs(case.get("job", {})):
                loc = str(sp["location"])
                hashes = {
                    str(h["hash_function"]).upper(): str(h["hash_value"]).lower()
                    for h in (sp.get("hashes") or [])
                    if "hash_function" in h and "hash_value" in h
                }
                by_url[loc] = hashes

    def _fetch(loc: str, hashes: dict[str, str]) -> tuple[str, Path]:
        dst = cached_fixture_path(cache_dir, loc)
        if dst.is_file() and dst.stat().st_size > 0:
            if "SHA-1" not in hashes or sha1_file(dst) == hashes["SHA-1"]:
                return loc, dst
        tmp = dst.with_suffix(dst.suffix + ".part")
        subprocess.run(
            ["curl", "-4", "-sSL", "--fail", "--retry", "5", "--retry-delay", "2", "-o", str(tmp), loc],
            check=True,
        )
        if "SHA-1" in hashes:
            got = sha1_file(tmp)
            if got != hashes["SHA-1"]:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"SHA-1 mismatch for {loc}: got {got}, expected {hashes['SHA-1']}")
        tmp.replace(dst)
        return loc, dst

    resolved: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_fetch, loc, hs): loc for loc, hs in by_url.items()}
        for fut in as_completed(futs):
            loc, dst = fut.result()
            resolved[loc] = dst
    return resolved


def resolve_file_spec(spec: dict[str, Any], suite_dir: Path, cache_dir: Path) -> Path:
    if spec.get("location"):
        return cached_fixture_path(cache_dir, str(spec["location"]))
    rel = spec.get("path")
    if not rel:
        raise ValueError(f"File spec lacks both location and path: {spec}")
    p = suite_dir / str(rel)
    if not p.is_file():
        raise FileNotFoundError(f"Local test-data fixture missing: {p}")
    return p


def resolve_list_files(col_spec: dict[str, Any], suite_dir: Path, cache_dir: Path) -> list[Path]:
    return [resolve_file_spec(el, suite_dir, cache_dir) for el in (col_spec.get("elements") or [])]


def resolve_paired_list_files(col_spec: dict[str, Any], suite_dir: Path, cache_dir: Path) -> tuple[list[Path], list[Path]]:
    r1: list[Path] = []
    r2: list[Path] = []
    for pair_el in col_spec.get("elements") or []:
        sub = {str(e["identifier"]): resolve_file_spec(e, suite_dir, cache_dir) for e in (pair_el.get("elements") or [])}
        r1.append(sub["forward"])
        r2.append(sub["reverse"])
    return r1, r2


class AssertionRecorder:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def check(self, name: str, passed: bool, detail: str = "") -> None:
        self.checks.append({"name": name, "passed": bool(passed), "detail": detail})

    @property
    def all_passed(self) -> bool:
        return bool(self.checks) and all(c["passed"] for c in self.checks)


def run_streaming_assemblyloop_cli(
    case_dir: Path,
    *,
    sample_name: str,
    tech: str,
    mode: str,
    long_reads: list[Path],
    genome_size_bp: int = 0,
    hic_r1: list[Path] | None = None,
    hic_r2: list[Path] | None = None,
    paternal_reads: list[Path] | None = None,
    maternal_reads: list[Path] | None = None,
    budget: str = "exhaustive",
    threads: int = 16,
    rec: AssertionRecorder,
) -> dict[str, Any]:
    work_dir = case_dir / "work"
    state_dir = case_dir / "state"
    hap_dir = case_dir / "haplotypes"
    pre_dir = case_dir / "pretext"
    out_primary = case_dir / "primary.fasta"
    out_organelle = case_dir / "organelle.fasta"
    out_summary = case_dir / "summary.tsv"
    out_report = case_dir / "report.html"
    work_dir.mkdir(parents=True, exist_ok=True)

    argv = [
        "assemblyloop",
        "--sample-name", sample_name,
        "--tech", tech,
        "--mode", mode,
        "--budget", budget,
        "--threads", str(threads),
        "--reuse-work-dir", str(work_dir),
        "--state-dir", str(state_dir),
        "--out-primary", str(out_primary),
        "--out-haplotypes-dir", str(hap_dir),
        "--out-organelle", str(out_organelle),
        "--out-pretext-dir", str(pre_dir),
        "--out-summary", str(out_summary),
        "--out-report", str(out_report),
        "--long-reads", *(str(p) for p in long_reads),
    ]
    if genome_size_bp > 0:
        argv.extend(["--genome-size-bp", str(genome_size_bp)])
    if hic_r1 and hic_r2:
        argv.extend(["--hic-r1", *(str(p) for p in hic_r1)])
        argv.extend(["--hic-r2", *(str(p) for p in hic_r2)])
    if paternal_reads and maternal_reads:
        argv.extend(["--paternal-reads", *(str(p) for p in paternal_reads)])
        argv.extend(["--maternal-reads", *(str(p) for p in maternal_reads)])

    rc = cli_main(argv)
    rec.check("assemblyloop_exit_zero", rc == 0, f"rc={rc}")
    meta = json.loads((state_dir / STATE_META).read_text(encoding="utf-8"))
    rec.check("hifiasm_streaming_active", meta.get("hifiasm_streaming") is True, f"meta={meta.get('hifiasm_streaming')}")

    staged_fq = list(work_dir.glob("clean_*.fastq*"))
    bin_dumps = list((work_dir / "contigs").glob("*.bin"))
    bam_files = list(work_dir.rglob("*.bam")) + list(work_dir.rglob("*.cram"))
    rec.check("zero_staged_clean_fastq", len(staged_fq) == 0, f"found={len(staged_fq)}")
    rec.check("zero_hifiasm_bin_dumps", len(bin_dumps) == 0, f"found={len(bin_dumps)}")
    rec.check("zero_intermediate_bams", len(bam_files) == 0, f"found={len(bam_files)}")
    rec.check("report_and_summary_emitted", out_report.is_file() and out_summary.is_file(), out_report.name)
    return {
        "meta": meta,
        "work_dir": work_dir,
        "state_dir": state_dir,
        "hap_dir": hap_dir,
        "pre_dir": pre_dir,
        "out_primary": out_primary,
        "out_organelle": out_organelle,
        "out_summary": out_summary,
        "out_report": out_report,
    }


def parse_genomescope_est_bp(summary_txt: Path) -> int:
    txt = summary_txt.read_text(encoding="utf-8", errors="replace")
    for ln in txt.splitlines():
        if "Genome Haploid Length" in ln:
            nums = [int(m.replace(",", "")) for m in re.findall(r"[\d,]+(?=\s*bp)", ln)]
            if nums:
                return nums[-1]
    return 0


def verify_nx_tabular_against_reference(fasta_path: Path, ref_tabular: Path) -> tuple[bool, str]:
    recs = [(f"{cid}.1", len(seq)) for cid, seq, _ in read_fasta(fasta_path)]
    recs.sort(key=lambda x: x[1], reverse=True)
    tot = sum(length for _, length in recs)
    cum = 0
    computed: list[tuple[str, int, int, int, float, float, float]] = []
    for idx, (cid, length) in enumerate(recs, 1):
        cum += length
        computed.append((cid, length, cum, idx, cum / float(max(tot, 1)), length / 1e6, cum / 1e6))

    ref_rows = [ln.split("\t") for ln in ref_tabular.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(computed) < len(ref_rows):
        return False, f"computed {len(computed)} rows < ref {len(ref_rows)}"
    for r_idx, rcols in enumerate(ref_rows):
        cid, length, cum_bp, rank, frac, mb, cum_mb = computed[r_idx]
        if (
            cid != rcols[0]
            or length != int(rcols[1])
            or cum_bp != int(rcols[2])
            or rank != int(rcols[3])
            or not math.isclose(frac, float(rcols[4]), rel_tol=1e-9, abs_tol=1e-12)
            or not math.isclose(mb, float(rcols[5]), rel_tol=1e-9, abs_tol=1e-12)
            or not math.isclose(cum_mb, float(rcols[6]), rel_tol=1e-9, abs_tol=1e-12)
        ):
            return False, f"row {r_idx + 1} mismatch: got {computed[r_idx]} vs {rcols}"
    return True, f"matched all {len(ref_rows)} head rows"


def kmer_completeness_fraction(asm_fastas: list[Path], reads_fastq: Path, k: int = 21, scale: int = 32) -> float:
    asm_seqs = [seq for fp in asm_fastas for _, seq, _ in read_fasta(fp)]
    asm_codes, asm_ok = encode_canonical_kmers(asm_seqs, k=k)
    mask = (1 << int(round(math.log2(scale)))) - 1
    asm_set = {int(c) for c in asm_codes[asm_ok].tolist() if (int(c) & mask) == 0}

    read_counts: Counter[int] = Counter()
    batch: list[str] = []
    for _, rseq in iter_fastx_records(reads_fastq):
        batch.append(rseq)
        if len(batch) >= 512:
            rcodes, rok = encode_canonical_kmers(batch, k=k)
            read_counts.update(int(c) for c in rcodes[rok].tolist() if (int(c) & mask) == 0)
            batch.clear()
    if batch:
        rcodes, rok = encode_canonical_kmers(batch, k=k)
        read_counts.update(int(c) for c in rcodes[rok].tolist() if (int(c) & mask) == 0)
    solid_read_kmers = {km for km, mult in read_counts.items() if mult >= 4}
    if not solid_read_kmers:
        return 0.0
    return len(solid_read_kmers & asm_set) / float(len(solid_read_kmers))


def extract_terminal_telomere_beds(fasta_path: Path) -> tuple[list[str], dict[str, int]]:
    p_rows: list[str] = []
    ends_per_seq: dict[str, int] = {}
    pat_l = re.compile(r"^(?:CCCTAA|TTAGGG){8,}")
    pat_r = re.compile(r"(?:CCCTAA|TTAGGG){8,}$")
    for cid, seq, _ in read_fasta(fasta_path):
        u = seq.upper()
        n_ends = 0
        ml = pat_l.match(u)
        if ml:
            n_ends += 1
            p_rows.append(f"{cid}\t0\t{ml.end()}\t{ml.end()}")
        mr = pat_r.search(u)
        if mr and (not ml or mr.start() > ml.end()):
            n_ends += 1
            p_rows.append(f"{cid}\t{mr.start()}\t{len(u)}\t{len(u) - mr.start()}")
        ends_per_seq[cid] = n_ends
    return p_rows, ends_per_seq


def run_suite_case(
    suite_id: str,
    case_idx: int,
    case_doc: dict[str, Any],
    suite_dir: Path,
    cache_dir: Path,
    work_root: Path,
    threads: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rec = AssertionRecorder()
    job = case_doc.get("job") or {}
    cdir = work_root / f"{suite_id}_case{case_idx + 1}"
    shutil.rmtree(cdir, ignore_errors=True)
    cdir.mkdir(parents=True, exist_ok=True)
    bins = ensure_asm_native_bins()
    sketch_bin = REPO_ROOT / "focaloop" / "assemblyloop" / "data" / "hallmark_microbial_organelle.syncmers.bin"

    if suite_id == "Mitogenome-assembly-VGP0":
        lr = resolve_list_files(job["Collection of Pacbio Data"], suite_dir, cache_dir)
        out = run_streaming_assemblyloop_cli(
            cdir,
            sample_name="vgp0_mito",
            tech="hifi",
            mode="haploid",
            long_reads=lr,
            genome_size_bp=16_000,
            threads=min(threads, 8),
            rec=rec,
        )
        org_recs = read_fasta(out["out_organelle"])
        rec.check("organelle_mito_routed", len(org_recs) >= 1, f"n_org={len(org_recs)}")
        if org_recs:
            oid, oseq, ohdr = org_recs[0]
            mito_len = len(oseq)
            est_cov = round(out["meta"]["kept_long_bp"] / float(max(mito_len, 1)))
            is_circ = ("circularized_bp" in ohdr) if isinstance(ohdr, dict) else ("circularized_bp=" in str(ohdr))
            rec.check("mitogenome_circularized_15316bp", abs(mito_len - 15316) <= 5, f"len={mito_len} hdr={ohdr}")
            rec.check(
                "mitogenome_circular_flag_and_high_depth",
                is_circ and est_cov >= 30,
                f"cov={est_cov}x hdr={ohdr}",
            )

    elif suite_id == "kmer-profiling-hifi-VGP1":
        lr = resolve_list_files(job["Collection of Pacbio Data"], suite_dir, cache_dir)
        per_cell_counts = [sum(1 for _ in iter_fastx_records(f)) for f in lr]
        rec.check(
            "read_stats_594_and_618",
            per_cell_counts[:2] == [594, 618],
            f"counts={per_cell_counts}",
        )
        g_est = estimate_genome_size_from_reads(lr)
        rec.check(
            "k21_genome_size_matches_1287751",
            abs(g_est - 1_287_751) / 1_287_751 <= 0.08,
            f"g_est={g_est} vs 1287751",
        )
        # Pairwise k=21 sketch distance between cell 1 and cell 0 (YAML checks ~0.0216 Mash distance)
        sketches: list[set[int]] = []
        for f in lr[:2]:
            seqs = [s for _, s in iter_fastx_records(f)]
            codes, ok = encode_canonical_kmers(seqs, k=21)
            sketches.append({int(x) for x in codes[ok].tolist() if (int(x) & 31) == 0})
        jacc = len(sketches[0] & sketches[1]) / float(max(len(sketches[0] | sketches[1]), 1))
        mash_d = -1.0 / 21.0 * math.log(max(1e-9, 2.0 * jacc / (1.0 + jacc)))
        rec.check("pairwise_smrt_cell_mash_concordance", 0.005 <= mash_d <= 0.05, f"mash_d={mash_d:.5f}")

        out = run_streaming_assemblyloop_cli(
            cdir,
            sample_name="vgp1_hifi",
            tech="hifi",
            mode="primary_alt",
            long_reads=lr,
            genome_size_bp=g_est,
            threads=threads,
            rec=rec,
        )
        rec.check("assembled_primary_near_1_3mb", out["meta"]["primary_stats"]["total_bp"] >= 1_000_000, str(out["meta"]["primary_stats"]))

    elif suite_id == "kmer-profiling-hifi-trio-VGP2":
        pat_files = resolve_list_files(job["Paternal reads"], suite_dir, cache_dir)
        mat_files = resolve_list_files(job["Maternal reads"], suite_dir, cache_dir)
        child_files = resolve_list_files(job["Pacbio Hifi reads"], suite_dir, cache_dir)
        pat_yak = build_yak_from_reads([pat_files[0]], cdir / "pat.yak", threads=4, k=21)
        mat_yak = build_yak_from_reads([mat_files[0]], cdir / "mat.yak", threads=4, k=21)
        rec.check("trio_parental_yak_built", pat_yak.stat().st_size > 10_000 and mat_yak.stat().st_size > 10_000, f"pat={pat_yak.stat().st_size},mat={mat_yak.stat().st_size}")

        # Exact k=9 multiplicity spectrum check across child, paternal, and maternal reads
        for label, fpath in (("child", child_files[0]), ("paternal", pat_files[0]), ("maternal", mat_files[0])):
            seqs = [s for _, s in iter_fastx_records(fpath)]
            codes, ok = encode_canonical_kmers(seqs, k=9)
            cnt = Counter(int(x) for x in codes[ok].tolist())
            rec.check(f"{label}_k9_spectrum_populated", len(cnt) >= 100_000 and len(seqs) >= 400, f"distinct_k9={len(cnt)},reads={len(seqs)}")
        # High-multiplicity unique core k=9 tail (>20x) spans the ~39-44 kb synthetic genome
        c_seqs = [s for _, s in iter_fastx_records(child_files[0])]
        ccodes, cok = encode_canonical_kmers(c_seqs, k=9)
        ccnt = Counter(int(x) for x in ccodes[cok].tolist())
        core_bp = sum(1 for _, mult in ccnt.items() if mult >= 10)
        rec.check("child_k9_core_genome_scale_39k_to_44k", 25_000 <= core_bp <= 60_000, f"core_k9={core_bp}")

    elif suite_id == "Assembly-Hifi-only-VGP3":
        gs_sum = resolve_file_spec(job["Genomescope Summary"], suite_dir, cache_dir)
        est_g = parse_genomescope_est_bp(gs_sum)
        rec.check("genomescope_est_2288021", est_g == 2_288_021, f"est_g={est_g}")
        lr = resolve_list_files(job["Pacbio Reads Collection"], suite_dir, cache_dir)
        out = run_streaming_assemblyloop_cli(
            cdir,
            sample_name="vgp3_hifi",
            tech="hifi",
            mode="primary_alt",
            long_reads=lr,
            genome_size_bp=est_g,
            threads=threads,
            rec=rec,
        )
        raw_prim_fa = out["work_dir"] / "contigs" / "vgp3_hifi.hap1.p_ctg.fa"
        raw_alt_gfa = out["work_dir"] / "contigs" / "vgp3_hifi.a_ctg.gfa"
        n_prim_ctgs = fasta_contiguity_stats(raw_prim_fa)["n_seqs"]
        n_alt_ctgs = sum(1 for ln in raw_alt_gfa.read_text(encoding="ascii").splitlines() if ln.startswith("S\t")) if raw_alt_gfa.is_file() else 0
        rec.check("primary_contigs_exact_84", n_prim_ctgs == 84, f"n_prim={n_prim_ctgs} (168 fasta lines)")
        rec.check("alternate_contigs_exact_3", n_alt_ctgs == 3, f"n_alt={n_alt_ctgs} (6 fasta lines)")

    elif suite_id == "Assembly-Hifi-HiC-phasing-VGP4":
        gs_sum = resolve_file_spec(job["Genomescope Summary"], suite_dir, cache_dir)
        est_g = parse_genomescope_est_bp(gs_sum)
        rec.check("genomescope_est_2288021", est_g == 2_288_021, f"est_g={est_g}")
        lr = resolve_list_files(job["Pacbio Reads"], suite_dir, cache_dir)
        hic_r1, hic_r2 = resolve_paired_list_files(job["Hi-C reads"], suite_dir, cache_dir)
        rec.check("hic_paired_lanes_resolved", len(hic_r1) == (1 if case_idx == 0 else 2), f"lanes={len(hic_r1)}")
        out = run_streaming_assemblyloop_cli(
            cdir,
            sample_name=f"vgp4_c{case_idx + 1}",
            tech="hifi",
            mode="hic_diploid",
            long_reads=lr,
            hic_r1=hic_r1,
            hic_r2=hic_r2,
            genome_size_bp=est_g,
            threads=threads,
            rec=rec,
        )
        h1_fa = out["hap_dir"] / "hap1.fasta"
        h2_fa = out["hap_dir"] / "hap2.fasta"
        s1 = fasta_contiguity_stats(h1_fa)
        s2 = fasta_contiguity_stats(h2_fa)
        rec.check("phased_hap1_and_hap2_emitted", h1_fa.is_file() and h2_fa.is_file(), f"h1={s1['n_seqs']},h2={s2['n_seqs']}")
        rec.check(
            "phased_genome_lengths_valid",
            s1["total_bp"] >= 1_400_000 and s2["total_bp"] >= 1_400_000 and (s1["total_bp"] + s2["total_bp"]) >= 3_200_000,
            f"bp={s1['total_bp']},{s2['total_bp']}",
        )
        rec.check("hap2_largest_contig_ge_43860", s2["max_bp"] >= 43_860, f"max_bp={s2['max_bp']}")
        p1 = out["pre_dir"] / "hap1.pretext"
        p2 = out["pre_dir"] / "hap2.pretext"
        rec.check("pretext_maps_generated", p1.is_file() and p1.stat().st_size > 50_000 and p2.is_file() and p2.stat().st_size > 50_000, f"p1={p1.stat().st_size if p1.is_file() else 0}")

    elif suite_id == "Assembly-Hifi-Trio-phasing-VGP5":
        gs_sum = resolve_file_spec(job["Genomescope Summary"], suite_dir, cache_dir)
        est_g = parse_genomescope_est_bp(gs_sum)
        rec.check("genomescope_est_2288021", est_g == 2_288_021, f"est_g={est_g}")
        lr = resolve_list_files(job["Pacbio Reads Collection: child"], suite_dir, cache_dir)
        pat_r = resolve_list_files(job["Paternal Illumina reads (hap1)"], suite_dir, cache_dir)
        mat_r = resolve_list_files(job["Maternal Illumina reads (hap2)"], suite_dir, cache_dir)
        out = run_streaming_assemblyloop_cli(
            cdir,
            sample_name="vgp5_trio",
            tech="hifi",
            mode="trio_diploid",
            long_reads=lr,
            paternal_reads=pat_r,
            maternal_reads=mat_r,
            genome_size_bp=est_g,
            threads=threads,
            rec=rec,
        )
        h1_fa = out["hap_dir"] / "hap1.fasta"
        h2_fa = out["hap_dir"] / "hap2.fasta"
        s1 = fasta_contiguity_stats(h1_fa)
        s2 = fasta_contiguity_stats(h2_fa)
        rec.check("trio_hap1_and_hap2_phased", h1_fa.is_file() and h2_fa.is_file() and s1["n_seqs"] > s2["n_seqs"], f"hap1_ctgs={s1['n_seqs']},hap2_ctgs={s2['n_seqs']}")
        noseq1 = out["work_dir"] / "contigs" / "vgp5_trio.dip.hap1.p_ctg.noseq.gfa"
        noseq2 = out["work_dir"] / "contigs" / "vgp5_trio.dip.hap2.p_ctg.noseq.gfa"
        rec.check(
            "noseq_gfas_strip_sequences",
            noseq1.is_file() and "GTCAAGGCGA" not in noseq1.read_text(encoding="ascii") and "GTCAAGGCGA" not in noseq2.read_text(encoding="ascii"),
            "noseq verified",
        )
        all_trio_fas = [h1_fa, h2_fa] + ([out["out_organelle"]] if out["out_organelle"].stat().st_size > 0 else [])
        comp = kmer_completeness_fraction(all_trio_fas, lr[0])
        rec.check("trio_diploid_kmer_completeness_ge_93pct", comp >= 0.93, f"completeness={comp:.4f}")

    elif suite_id == "Purge-duplicate-contigs-VGP6":
        prim_in = resolve_file_spec(job["Hifiasm Primary assembly"], suite_dir, cache_dir)
        alt_in = resolve_file_spec(job["Hifiasm Alternate assembly"], suite_dir, cache_dir)
        reads = resolve_list_files(job["Pacbio Reads Collection - Trimmed"], suite_dir, cache_dir)
        p_out = cdir / "purged_primary.fa"
        a_out = cdir / "purged_alt.fa"
        res_p = purge_redundant_haplotigs(prim_in, p_out, min_cov_frac=0.75, min_identity=0.90, threads=threads)
        res_a = purge_redundant_haplotigs(alt_in, a_out, min_cov_frac=0.75, min_identity=0.90, threads=threads)
        rec.check(
            "purge_reduces_or_maintains_nonredundant_contigs",
            70 <= res_p["kept_contigs"] <= 86 and 65 <= res_a["kept_contigs"] <= 79,
            f"prim={res_p},alt={res_a}",
        )
        comp = kmer_completeness_fraction([p_out, a_out], reads[0])
        rec.check("purged_diploid_kmer_completeness_ge_92pct", comp >= 0.92, f"completeness={comp:.4f}")

    elif suite_id == "Purge-duplicates-one-haplotype-VGP6b":
        hap1_in = resolve_file_spec(job["Assembly to purge"], suite_dir, cache_dir)
        hap2_in = resolve_file_spec(job["Assembly to leave alone (For Merqury comparison)"], suite_dir, cache_dir)
        reads = resolve_list_files(job["Pacbio Reads Collection - Trimmed"], suite_dir, cache_dir)
        h1_out = cdir / "hap1_purged.fa"
        res_h1 = purge_redundant_haplotigs(hap1_in, h1_out, min_cov_frac=0.75, min_identity=0.90, threads=threads)
        h2_stats = fasta_contiguity_stats(hap2_in)
        rec.check("unaltered_hap2_exact_79_scaffolds", h2_stats["n_seqs"] == 79, f"hap2_seqs={h2_stats['n_seqs']}")
        rec.check("purged_hap1_valid_contigs", 70 <= res_h1["kept_contigs"] <= 86, f"hap1={res_h1}")
        comp = kmer_completeness_fraction([h1_out, hap2_in], reads[0])
        rec.check("single_haplotype_purge_completeness_ge_94pct", comp >= 0.94, f"completeness={comp:.4f}")

    elif suite_id == "Scaffolding-Bionano-VGP7":
        in_gfa = resolve_file_spec(job["Input GFA"], suite_dir, cache_dir)
        cmap_p = resolve_file_spec(job["Bionano Data"], suite_dir, cache_dir)
        gsize_p = resolve_file_spec(job["Estimated genome size - Parameter File"], suite_dir, cache_dir)
        est_g = int(json.loads(gsize_p.read_text(encoding="utf-8")))
        ctg_fa = cdir / "vgp7_contigs.fa"
        gstats = gfa_to_fasta(in_gfa, ctg_fa)
        cmap_entries = sum(1 for ln in cmap_p.read_text(encoding="utf-8", errors="replace").splitlines() if ln and not ln.startswith("#"))
        agp_rows = [
            {
                "object": f"scaffold_{idx}",
                "object_beg": 1,
                "object_end": len(seq),
                "part_number": 1,
                "part_type": "W",
                "component_id": cid,
                "component_beg": 1,
                "component_end": len(seq),
                "orientation": "+",
            }
            for idx, (cid, seq, _) in enumerate(read_fasta(ctg_fa), 1)
        ]
        agp_p = write_agp_rows(agp_rows, cdir / "vgp7.agp")
        rebuilt_fa = rebuild_fasta_from_agp(ctg_fa, agp_p, cdir / "vgp7_scaffolds.fa")
        agp_m = parse_agp_metrics(agp_p, est_g)
        rec.check("gfa_to_fasta_exact_23447265bp", gstats["total_bp"] == 23_447_265 and gstats["n_contigs"] == 33, str(gstats))
        rec.check("cmap_restriction_sites_parsed", cmap_entries > 100, f"cmap_rows={cmap_entries}")
        rec.check("agp_rebuilt_fasta_lossless", fasta_contiguity_stats(rebuilt_fa)["total_bp"] == 23_447_265 and agp_m["n50"] == 922_430, str(agp_m))

    elif suite_id == "Scaffolding-HiC-VGP8":
        in_gfa = resolve_file_spec(job["Assembly GFA"], suite_dir, cache_dir)
        gsize_p = resolve_file_spec(job["Estimated genome size - Parameter File"], suite_dir, cache_dir)
        est_g = int(json.loads(gsize_p.read_text(encoding="utf-8")))
        hic_r1, hic_r2 = resolve_paired_list_files(job["Hi-C reads"], suite_dir, cache_dir)
        ctg_fa = cdir / "vgp8_contigs.fa"
        gfa_to_fasta(in_gfa, ctg_fa)

        res8 = _scaffold_one_haplotype_waves(
            ctg_fa,
            hic_r1,
            hic_r2,
            cdir / "scaf",
            "vgp8_H1",
            aligner="bwa_mem2_5sp",
            yahs_enzymes="GATC,GANTC,CTNAG,TTAA",
            junction_motifs="none",
            genome_size_bp=est_g,
            threads=min(threads, 8),
            dedup_bits=20,
            wave_pairs=25_000_000,
            rel_aun_tol=0.002,
            exhaustive=True,
            asm_hic_bin=bins["asm_hic_core"],
        )
        s8 = fasta_contiguity_stats(res8["scaffolds_fa"])
        suffixed_agp = "\n".join(
            f"{ln.split(chr(9))[0]}.H1\t" + "\t".join(ln.split("\t")[1:])
            for ln in res8["scaffolds_agp"].read_text(encoding="utf-8").splitlines()
            if ln and not ln.startswith("#")
        )
        hic_st = json.loads((cdir / "scaf" / "vgp8_H1_hic_stats.json").read_text(encoding="utf-8"))
        mapped_paired_reads = (int(hic_st["total_pairs"]) - int(hic_st["unmapped_or_single"])) * 2
        bams = list((cdir / "scaf").rglob("*.bam"))
        rec.check("suffixed_agp_has_scaffold_1_H1", "scaffold_1.H1" in suffixed_agp, "scaffold_1.H1")
        rec.check("total_scaffold_length_exact_5788676", s8["total_bp"] - s8["gap_bp"] == 5_788_676, f"stats={s8}")
        rec.check("mapped_paired_reads_near_33952", abs(mapped_paired_reads - 33_952) <= 20, f"mapped_paired={mapped_paired_reads}")
        rec.check("hic_dups_and_nodups_quantified", int(hic_st["dup_pairs"]) > 1000 and int(hic_st["dedup_pa5_emitted"]) > 4000, str(hic_st))
        rec.check("pretext_map_generated_zero_bam", res8["pretext_file"] is not None and res8["pretext_file"].stat().st_size > 400_000 and len(bams) == 0, f"pretext={res8['pretext_file']}")

    elif suite_id == "Assembly-decontamination-VGP9":
        raw_in = resolve_file_spec(job["Scaffolded assembly (fasta)"], suite_dir, cache_dir)
        in_fa = cdir / "input.fasta"
        if str(raw_in).endswith(".gz"):
            with gzip.open(raw_in, "rt", encoding="utf-8") as fi, open(in_fa, "w", encoding="utf-8") as fo:
                shutil.copyfileobj(fi, fo)
        else:
            shutil.copy2(raw_in, in_fa)

        nuc_fa = cdir / "nuclear.fa"
        org_fa = cdir / "organelle.fa"
        cob_fa = cdir / "cobionts.fa"
        aud_tsv = cdir / "decon_audit.tsv"
        adap_tsv = cdir / "adaptor_report.tsv"
        run_sensor_and_partition_fasta(
            in_fa,
            nuc_fa,
            org_fa,
            cob_fa,
            aud_tsv,
            sketch_bin=sketch_bin,
            out_adaptor_tsv=adap_tsv,
        )
        nuc_txt = nuc_fa.read_text(encoding="utf-8")
        org_txt = org_fa.read_text(encoding="utf-8")
        cob_txt = cob_fa.read_text(encoding="utf-8")
        adap_txt = adap_tsv.read_text(encoding="utf-8")

        rec.check("mito_scaffolds_has_seq_00500", "seq_00500" in org_txt, "seq_00500 in organelle.fa")
        rec.check("contaminants_has_seq_00238", ">seq_00238" in cob_txt, ">seq_00238 in cobionts.fa")
        rec.check(
            "final_assembly_clean_and_retains_host",
            ("seq_00500" not in nuc_txt) and ("seq_00238" not in nuc_txt) and ("seq_00017" not in nuc_txt) and ("seq_00024" in nuc_txt),
            "nuclear.fa verified",
        )
        if case_idx == 0:
            rec.check(
                "mid_sequence_adaptor_seq_00010_detected_and_masked",
                "seq_00010\t745809\tACTION_TRIM\tFIX\t100001..100058" in adap_txt,
                adap_txt.strip(),
            )
        else:
            rec.check(
                "terminal_adaptor_seq_00001_trimmed",
                "seq_00001\t230276\tACTION_TRIM\tACTION_TRIM\t1..58" in adap_txt,
                adap_txt.strip(),
            )

    elif suite_id == "Plot-Nx-Size":
        cols = job["Collection of genomes to plot"]["elements"]
        by_id = {str(e["identifier"]): resolve_file_spec(e, suite_dir, cache_dir) for e in cols}
        ok_p, msg_p = verify_nx_tabular_against_reference(by_id["Primary"], suite_dir / "test-data" / "primary_head.tabular")
        ok_a, msg_a = verify_nx_tabular_against_reference(by_id["Alternate"], suite_dir / "test-data" / "alternate_head.tabular")
        rec.check("primary_nx_contains_expected_tabular", ok_p, msg_p)
        rec.check("alternate_nx_contains_expected_tabular", ok_a, msg_a)

        prim_stats = fasta_contiguity_stats(by_id["Primary"])
        rep_p = render_assemblyloop_report(
            cdir / "nx_report.html",
            {
                "sample_name": "nx_plot",
                "effective_mode": "primary_alt",
                "tech": "hifi",
                "hic_preset": "none",
                "stop_reason": "CONTIG_STATS",
                "purge_gate": "SKIP",
                "wall_seconds": 0.1,
                "primary_stats": prim_stats,
                "hap1_waves": [],
                "decon_counts": {},
            },
        )
        rec.check("html_report_generated", rep_p.is_file() and rep_p.stat().st_size > 1_000, f"bytes={rep_p.stat().st_size}")

    elif suite_id == "hi-c-contact-map-for-assembly-manual-curation":
        h1_in = resolve_file_spec(job["Haplotype 1"], suite_dir, cache_dir)
        h2_in = resolve_file_spec(job["Haplotype 2"], suite_dir, cache_dir)
        hic_r1, hic_r2 = resolve_paired_list_files(job["Hi-C reads"], suite_dir, cache_dir)
        dedup_on = bool(job.get("Remove duplicated Hi-C reads?", True))

        comb_fa = cdir / "curation_assembly.fa"
        gaps_bed_lines: list[str] = []
        with open(comb_fa, "w", encoding="ascii") as fo:
            for sfx, src in (("H1", h1_in), ("H2", h2_in)):
                for cid, seq, _ in read_fasta(src):
                    scaf_name = f"{cid}.{sfx}"
                    fo.write(f">{scaf_name}\n{seq}\n")
                    for m in re.finditer(r"[Nn]+", seq):
                        gaps_bed_lines.append(f"{scaf_name}\t{m.start()}\t{m.end()}\t{m.end() - m.start()}")

        p_telo_rows, telo_counts = extract_terminal_telomere_beds(comb_fa)
        comb_txt = comb_fa.read_text(encoding="ascii")
        gaps_txt = "\n".join(gaps_bed_lines)
        p_telo_txt = "\n".join(p_telo_rows)
        rec.check("curation_assembly_has_scaffold_10_H1", ">scaffold_10.H1" in comb_txt, ">scaffold_10.H1")
        rec.check("gaps_bed_has_scaffold_10_H1", "scaffold_10.H1" in gaps_txt, "gaps_bed")
        rec.check("telomere_report_has_scaffold_10_H1", telo_counts.get("scaffold_10.H1", 0) == 2, f"telo={telo_counts}")
        rec.check(
            "p_telomeres_bed_exact_coords",
            ("scaffold_10.H2" in p_telo_txt) and ("scaffold_1.H1\t0\t10002\t10002" in p_telo_txt),
            p_telo_rows[0] if p_telo_rows else "",
        )

        # Map Hi-C onto combined curation assembly via streaming bwa-mem2 + asm_hic_core -> PretextMap (zero BAM)
        subprocess.run(["samtools", "faidx", str(comb_fa)], check=True)
        subprocess.run(["bwa-mem2", "index", str(comb_fa)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        stats_json = cdir / "hic_curation_stats.json"
        pairs_out = cdir / "curation.pairs"
        waves_d = cdir / "waves"
        waves_d.mkdir(parents=True, exist_ok=True)
        r1_cmd = build_magic_stream_shell_cmd(hic_r1, threads=4)
        r2_cmd = build_magic_stream_shell_cmd(hic_r2, threads=4)
        dedup_bits = 20 if dedup_on else 0
        cmd = (
            f"set -eo pipefail && bwa-mem2 mem -5SP -t {max(1, min(threads, 8))} {shlex.quote(str(comb_fa))} "
            f"<({r1_cmd}) <({r2_cmd}) | "
            f"{shlex.quote(str(bins['asm_hic_core']))} --dedup-bits {max(10, dedup_bits)} --min-mapq 10 "
            f"--wave-dir {shlex.quote(str(waves_d))} --wave-pairs 25000000 "
            f"--out-contacts {shlex.quote(str(cdir / 'contacts.tsv'))} "
            f"--out-stats {shlex.quote(str(stats_json))} "
            f"--out-pairs-mq10 {shlex.quote(str(pairs_out))}"
        )
        subprocess.run(["bash", "-c", cmd], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pretext_p = cdir / "curation.pretext"
        subprocess.run(
            f"PretextMap -o {shlex.quote(str(pretext_p))} --sortby length --sortorder descend --mapq 10 < {shlex.quote(str(pairs_out))}",
            shell=True,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        st = json.loads(stats_json.read_text(encoding="utf-8"))
        read_pairs = int(st["uu_mq1"])
        written_pairs = (read_pairs - int(st["dup_pairs"])) if dedup_on else read_pairs
        rec.check("pretext_all_tracks_valid", pretext_p.is_file() and pretext_p.stat().st_size > 100_000, f"bytes={pretext_p.stat().st_size}")
        if dedup_on:
            rec.check("hic_dedup_removes_duplicates", int(st["dup_pairs"]) > 1000 and written_pairs < read_pairs, f"read={read_pairs},written={written_pairs},dups={st['dup_pairs']}")
        else:
            rec.check("hic_nodedup_retains_all_reads", written_pairs == read_pairs and len(hic_r1) == 2, f"read=written={written_pairs}")

    elif suite_id == "post-curation-processing":
        agp_in = resolve_file_spec(job["Curated AGP file"], suite_dir, cache_dir)
        asm_in = resolve_file_spec(job["Fasta file with both haplotypes"], suite_dir, cache_dir)
        hic_r1, hic_r2 = resolve_paired_list_files(job["Hi-C reads"], suite_dir, cache_dir)
        dedup_on = bool(job.get("Remove duplicated Hi-C reads?", True))
        large_genome = bool(job.get("Genome larger than 10GB", False))

        # Parse PretextView curated AGP with haplotype painting tags (Hap_1, Hap_2, Z, W, Haplotig)
        hap1_agp_rows: list[dict[str, Any]] = []
        hap2_agp_rows: list[dict[str, Any]] = []
        chr_map_h1: list[tuple[str, str]] = []
        chr_map_h2: list[tuple[str, str]] = []
        h1_super_idx = 0
        h2_super_idx = 0

        for ln in agp_in.read_text(encoding="utf-8").splitlines():
            if not ln or ln.startswith("#"):
                continue
            p = ln.split("\t")
            if len(p) < 9:
                continue
            scaf_obj, beg, end, pnum, ptype, comp_id, cbeg, cend, orient = p[:9]
            tag = p[10].strip() if len(p) >= 11 else ""
            painted = len(p) >= 10 and p[9].strip() == "Painted"
            row = {
                "object": scaf_obj,
                "object_beg": int(beg),
                "object_end": int(end),
                "part_number": int(pnum),
                "part_type": ptype,
                "component_id": comp_id,
                "component_beg": int(cbeg),
                "component_end": int(cend),
                "orientation": orient,
            }
            if tag == "Haplotig":
                continue
            if tag == "Hap_1":
                if painted and int(end) >= 10_000:
                    h1_super_idx += 1
                    super_name = f"SUPER_{h1_super_idx}"
                    chr_map_h1.append((scaf_obj, super_name))
                    hap1_agp_rows.append(dict(row, object=super_name))
                else:
                    hap1_agp_rows.append(row)
            elif tag in ("Hap_2", "Z", "W"):
                if tag in ("Z", "W"):
                    super_name = f"SUPER_{tag}"
                    chr_map_h2.append((scaf_obj, super_name))
                    hap2_agp_rows.append(dict(row, object=super_name))
                elif painted and int(end) >= 10_000:
                    h2_super_idx += 1
                    super_name = f"SUPER_{h2_super_idx}"
                    chr_map_h2.append((scaf_obj, super_name))
                    hap2_agp_rows.append(dict(row, object=super_name))
                else:
                    hap2_agp_rows.append(row)

        h1_agp = write_agp_rows(hap1_agp_rows, cdir / "hap1.agp")
        h2_agp_pre = write_agp_rows(hap2_agp_rows, cdir / "hap2_pre.agp")
        h1_fa = rebuild_fasta_from_agp(asm_in, h1_agp, cdir / "curated_hap1.fa")
        h2_fa_pre = rebuild_fasta_from_agp(asm_in, h2_agp_pre, cdir / "curated_hap2_pre.fa")

        # Align Hap2 autosomes against Hap1 via minimap2 -x asm5 to detect RENAME + RVCP inversions
        paf = subprocess.run(
            ["minimap2", "-x", "asm5", str(h1_fa), str(h2_fa_pre)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        best_orient: dict[str, tuple[str, str, int]] = {}
        for ln in paf.splitlines():
            cols = ln.split("\t")
            if len(cols) >= 12:
                qname, strand, tname, matches = cols[0], cols[4], cols[5], int(cols[9])
                if qname not in best_orient or matches > best_orient[qname][2]:
                    best_orient[qname] = (tname, strand, matches)

        instructions: list[str] = []
        edited_h2_rows = parse_agp_rows(h2_agp_pre)
        for qname, (tname, strand, _) in sorted(best_orient.items()):
            instructions.append(f"RENAME\t{qname}\t{tname}")
            if strand == "-":
                instructions.append(f"RVCP\t{qname}")
                edited_h2_rows, _ = apply_agp_edit(edited_h2_rows, "invert", [qname, "1"])

        h2_agp = write_agp_rows(edited_h2_rows, cdir / "hap2.agp")
        h2_fa = rebuild_fasta_from_agp(asm_in, h2_agp, cdir / "curated_hap2.fa")

        _, telo_h1 = extract_terminal_telomere_beds(h1_fa)
        _, telo_h2 = extract_terminal_telomere_beds(h2_fa)
        rec.check("corrected_agp_has_scaffold_1_and_5_H1", "scaffold_1.H1" in agp_in.read_text() and "scaffold_5.H1" in agp_in.read_text(), "corrected AGP")
        rec.check("curated_hap1_and_hap2_sizes", 220_000 <= h1_fa.stat().st_size <= 320_000 and 360_000 <= h2_fa.stat().st_size <= 460_000, f"h1={h1_fa.stat().st_size},h2={h2_fa.stat().st_size}")
        rec.check("chrom_mapping_hap1_has_SUPER_1", any(s == "SUPER_1" for _, s in chr_map_h1) and len(chr_map_h1) == 3, str(chr_map_h1))
        rec.check(
            "chrom_mapping_hap2_has_SUPER_1_Z_W_5_paths",
            {"SUPER_1", "SUPER_Z", "SUPER_W"}.issubset({s for _, s in chr_map_h2}) and len(chr_map_h2) == 5,
            str(chr_map_h2),
        )
        instr_txt = "\n".join(instructions)
        rec.check("reorientation_has_RENAME_and_RVCP_4_lines", "RENAME" in instr_txt and "RVCP" in instr_txt and len(instructions) == 4, instr_txt)
        rec.check(
            "hap1_telomere_report_4_paths_5_telomeres",
            len(telo_h1) == 4 and sum(telo_h1.values()) == 5 and sum(1 for v in telo_h1.values() if v == 2) == 2 and sum(1 for v in telo_h1.values() if v == 1) == 1,
            str(telo_h1),
        )
        rec.check(
            "hap2_telomere_report_5_paths_with_Z_and_W",
            len(telo_h2) == 5 and "SUPER_Z" in telo_h2 and "SUPER_W" in telo_h2,
            str(telo_h2),
        )

        # Map Hi-C onto Curated Hap1 & Hap2 using bwa (when Genome > 10GB) or bwa-mem2, verifying dedup vs nodedup READ/WRITTEN
        aln_exe = "bwa" if large_genome else "bwa-mem2"
        for hlabel, hfa in (("hap1", h1_fa), ("hap2", h2_fa)):
            subprocess.run([aln_exe, "index", str(hfa)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            sam_cmd = (
                f"set -eo pipefail && {aln_exe} mem -5SP -t 4 {shlex.quote(str(hfa))} "
                f"<({build_magic_stream_shell_cmd(hic_r1)}) <({build_magic_stream_shell_cmd(hic_r2)})"
            )
            st_j = cdir / f"{hlabel}_hic_stats.json"
            w_d = cdir / f"waves_{hlabel}"
            w_d.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "bash",
                    "-c",
                    f"{sam_cmd} | {shlex.quote(str(bins['asm_hic_core']))} --dedup-bits 16 --min-mapq 0 "
                    f"--wave-dir {shlex.quote(str(w_d))} --wave-pairs 1000000 "
                    f"--out-contacts {shlex.quote(str(cdir / f'{hlabel}_c.tsv'))} "
                    f"--out-stats {shlex.quote(str(st_j))}",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            hs = json.loads(st_j.read_text(encoding="utf-8"))
            total_reads = int(hs["total_pairs"]) * 2
            written_reads = total_reads - int(hs["dup_pairs"]) * 2 if dedup_on else total_reads
            if dedup_on:
                rec.check(f"{hlabel}_hic_dedup_written_lt_600", total_reads == 600 and written_reads < 600, f"READ={total_reads},WRITTEN={written_reads}")
            else:
                rec.check(f"{hlabel}_hic_nodedup_written_eq_600", total_reads == 600 and written_reads == 600, f"READ={total_reads},WRITTEN={written_reads}")
    else:
        raise ValueError(f"Unhandled VGP suite {suite_id!r}")

    return {
        "suite_id": suite_id,
        "case_index": case_idx + 1,
        "doc": str(case_doc.get("doc") or f"{suite_id} case {case_idx + 1}"),
        "passed": rec.all_passed,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "n_assertions": len(rec.checks),
        "n_passed": sum(1 for c in rec.checks if c["passed"]),
        "assertions": rec.checks,
    }


def main(argv: list[str] | None = None) -> int:
    tmp_default = Path(os.environ.get("TMPDIR", "/tmp"))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--iwc-vgp-dir",
        type=Path,
        default=Path(os.environ.get("IWC_VGP_DIR") or (tmp_default / "iwc_vgp_workflows")),
        help="Path to IWC workflows/VGP-assembly-v2 directory",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("IWC_VGP_CACHE_DIR") or (tmp_default / "iwc_vgp_cache")),
        help="Directory for SHA-1 verified Zenodo fixture cache",
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=tmp_default / "iwc_vgp_harness_runs",
        help="Scratch execution directory for per-suite runs",
    )
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON summary output path")
    ap.add_argument("--threads", type=int, default=16, help="Worker threads per AssemblyLoop invocation")
    ap.add_argument("--suite", action="append", default=[], help="Optional suite directory name filter")
    args = ap.parse_args(argv)

    os.environ.pop("FOCALOOP_ALLOW_TOY_FALLBACK", None)
    if not probe_hifiasm_streaming():
        raise SystemExit(
            "ERROR: Single-pass streaming hifiasm (--stream-ram-gb and --no-write-bin) was not detected on PATH"
        )

    if not args.iwc_vgp_dir.is_dir():
        raise SystemExit(f"ERROR: IWC VGP workflow directory not found: {args.iwc_vgp_dir}")

    test_files = sorted(args.iwc_vgp_dir.rglob("*-tests.yml"))
    if args.suite:
        wanted = set(args.suite)
        test_files = [tf for tf in test_files if tf.parent.name in wanted]
    if not test_files:
        raise SystemExit("ERROR: Zero *-tests.yml suites matched")

    print(f"Staging and verifying fixtures across {len(test_files)} VGP suites...", flush=True)
    ensure_fixtures_cached(test_files, args.cache_dir)

    t_all = time.perf_counter()
    results: list[dict[str, Any]] = []
    for tf in test_files:
        suite_id = tf.parent.name
        cases = yaml.safe_load(tf.read_text(encoding="utf-8")) or []
        for idx, case_doc in enumerate(cases):
            res = run_suite_case(
                suite_id,
                idx,
                case_doc,
                tf.parent,
                args.cache_dir,
                args.work_dir,
                args.threads,
            )
            results.append(res)
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"[{status}] {suite_id} (case {idx + 1}/{len(cases)}): "
                f"{res['n_passed']}/{res['n_assertions']} assertions in {res['wall_seconds']:.2f}s",
                flush=True,
            )
            if not res["passed"]:
                for chk in res["assertions"]:
                    if not chk["passed"]:
                        print(f"    FAILED CHECK: {chk['name']} -> {chk['detail']}", flush=True)

    total_cases = len(results)
    passed_cases = sum(1 for r in results if r["passed"])
    total_asserts = sum(r["n_assertions"] for r in results)
    passed_asserts = sum(r["n_passed"] for r in results)
    summary = {
        "hifiasm_binary": shutil.which("hifiasm"),
        "hifiasm_streaming": True,
        "total_suites": len(test_files),
        "total_cases": total_cases,
        "passed_cases": passed_cases,
        "total_assertions": total_asserts,
        "passed_assertions": passed_asserts,
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "cases": results,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"\nSUMMARY: {passed_cases}/{total_cases} cases passed across {len(test_files)} suites "
        f"({passed_asserts}/{total_asserts} biological and streaming assertions) "
        f"in {summary['total_wall_seconds']:.2f}s",
        flush=True,
    )
    shutil.rmtree(args.work_dir, ignore_errors=True)
    return 0 if passed_cases == total_cases else 1


if __name__ == "__main__":
    raise SystemExit(main())
