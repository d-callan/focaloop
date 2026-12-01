"""Production CLI & Galaxy orchestrator for `focaloop assemblyloop` (`AsmLoop`).

Implements the 5-stage `<=220 GiB` closed-loop genome assembly pipeline:
  - Stage 0 (`Wave-0`): SMRTbell chimera & restriction-motif scout + Logan/k-mer
    genome-size estimation + parental Logan/raw Trio `yak` fast-path.
  - Stage 1 (`Contig`): Streaming C99 `asm_trim_core` adapter filter + shared
    multi-file `45x` uniform-hash cap -> single-pass `hifiasm 0.25+` ->
    `Compleasm` `D%` haplotig purge gate.
  - Stage 2 (`Decon`): 4-signal microchromosome-safe decontamination gate
    (`asm_decon_core` + lifted *trans*-Hi-C nuclear contacts + lifted Compleasm)
    -> clean nuclear scaffolds, circularized `organelle.fa`, `cobionts.fa`, `decon_audit.tsv`.
  - Stage 3 (`Wave Hi-C`): Streaming `asm_hic_core` `O(1)` dedup `.pa5` emitter +
    `25M`-pair progressive `YaHS` stopping gate (`|ΔauN|/auN < 0.2%`) +
    scaffold-projected `.pairs` -> `PretextMap`.
  - Stage 4 (`Residual Zoom & Warm State`): `k=31` `BaitPrefilter` over gap flanks
    for UL-ONT/reserve-HiFi gap closing + multi-haplotype `--resume-state` +
    stateful `.focaloop.tar.zst` warm state for `focaloop query` & `GeneLoop`.
"""

from __future__ import annotations

import csv
import html
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import time
from typing import Any, Sequence

from .archive import materialize_state, pack_state
from .assemblyloop.chrom_align import run_chrom_to_chrom_alignability
from .assemblyloop.contig import (
    allow_toy_fallback,
    fasta_contiguity_stats,
    probe_hifiasm_streaming,
    purge_redundant_haplotigs,
    run_contig_assembly,
    should_skip_purge_dups,
)
from .assemblyloop.decon import run_sensor_and_partition_fasta
from .assemblyloop.hic_loop import WaveStopController, choose_hic_execution_plan, parse_agp_metrics
from .assemblyloop.native import ensure_asm_native_bins
from .assemblyloop.scout import (
    HIC_ENZYME_PRESETS,
    build_magic_stream_shell_cmd,
    build_yak_from_logan_unitigs,
    build_yak_from_reads,
    compute_auto_keep_frac,
    detect_hic_enzyme_preset,
    estimate_genome_from_kmer_hist,
    estimate_genome_size_from_reads,
    is_stream_only_input,
    sample_fastq_sequences,
)
from .assemblyloop.state_ops import (
    lift_compleasm_table_to_scaffolds,
    lift_contig_bed_to_scaffolds,
    lift_contig_contacts_to_scaffolds,
    lift_contig_counts_to_scaffolds,
    parse_agp_rows,
    project_pairs_to_scaffolds,
    rebuild_fasta_from_agp,
    write_agp_rows,
)
from .assemblyloop.zoom import close_gaps_with_long_reads, extract_residual_targets
from .engine import STATE_META, write_json
from .reports import _BASE_CSS
from .state import FocaloopStateStore
from .streamer import ACC_RE, ena_fastq_urls, read_fasta


def _esc(v: Any) -> str:
    return html.escape("" if v is None else str(v))


def _parse_acc_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [tok.strip().upper() for tok in raw.replace(",", " ").split() if tok.strip()]


def _stage_sra_long_reads(sra_accessions: str | None, work_dir: Path) -> list[Path]:
    """Fetch public SRA/ENA long-read FASTQ runs when `--sra-accessions` is supplied."""
    accs = _parse_acc_list(sra_accessions)
    if not accs:
        return []
    out_files: list[Path] = []
    stage_dir = work_dir / "sra_long_reads"
    stage_dir.mkdir(parents=True, exist_ok=True)
    xsra_bin = shutil.which("xsra")
    curl_bin = shutil.which("curl")

    for acc in accs:
        if not ACC_RE.match(acc):
            raise ValueError(f"Invalid INSDC SRA/ENA run accession {acc!r} in --sra-accessions")
        if xsra_bin:
            dst_fq = stage_dir / f"{acc}.fastq"
            with open(dst_fq, "wb") as fo:
                res = subprocess.run([xsra_bin, "dump", "-Q", "-P", "https", acc], stdout=fo, stderr=subprocess.PIPE)
            if res.returncode == 0 and dst_fq.is_file() and dst_fq.stat().st_size > 0:
                out_files.append(dst_fq)
                continue
            dst_fq.unlink(missing_ok=True)

        if not curl_bin:
            raise RuntimeError(f"Cannot fetch {acc}: neither xsra nor curl is available on PATH")
        urls = ena_fastq_urls(acc, layout="SE")
        dst_gz = stage_dir / f"{acc}.fastq.gz"
        res = subprocess.run(
            [curl_bin, "-4", "-sSL", "--fail", "--retry", "4", "-o", str(dst_gz), urls[0]],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or not dst_gz.is_file() or dst_gz.stat().st_size == 0:
            dst_gz.unlink(missing_ok=True)
            raise RuntimeError(f"Failed downloading long-read SRA accession {acc} from {urls[0]}: {res.stderr.strip()}")
        out_files.append(dst_gz)
    return out_files


def _resolve_compleasm_lineage(requested: str, db_dir: Path, genome_size_bp: int) -> str:
    req = (requested or "").strip()
    if not req or req.lower() == "none":
        return ""
    roots = [db_dir, db_dir / "lineages"]
    installed: list[str] = []
    for r in roots:
        if r.is_dir():
            for child in sorted(r.iterdir()):
                if child.is_dir() and ("_odb" in child.name):
                    installed.append(child.name)
    if req.lower() != "auto":
        if req in installed:
            return req
        for cand in installed:
            if cand.startswith(f"{req}_odb"):
                return cand
        return req

    # Auto-pick best installed lineage from genome scale + universal fallbacks
    prefs = (
        ("fungi_odb12", "fungi_odb10", "eukaryota_odb12", "eukaryota_odb10")
        if 0 < genome_size_bp < 80_000_000
        else ("eukaryota_odb12", "eukaryota_odb10", "metazoa_odb12", "metazoa_odb10", "vertebrata_odb12", "aves_odb12")
    )
    for p in prefs:
        if p in installed:
            return p
    return installed[0] if installed else ""


def _parse_compleasm_dir(out_d: Path) -> tuple[dict[str, float | int] | None, dict[str, int], Path | None]:
    if not out_d.is_dir():
        return None, {}, None
    summary_txt = next(out_d.glob("summary.txt"), None)
    stats: dict[str, float | int] = {}
    if summary_txt and summary_txt.is_file():
        for ln in summary_txt.read_text(encoding="utf-8", errors="replace").splitlines():
            for key in ("S", "D", "F", "I", "M"):
                if ln.startswith(f"{key}:"):
                    pct_part = ln.split(":", 1)[1].split("%", 1)[0].strip()
                    try:
                        stats[key] = float(pct_part)
                    except ValueError:
                        pass
            if ln.startswith("N:"):
                try:
                    stats["N"] = int(ln.split(":", 1)[1].strip())
                except ValueError:
                    pass
        if "S" in stats and "D" in stats:
            stats["C"] = round(float(stats["S"]) + float(stats["D"]), 2)
    per_ctg: dict[str, int] = {}
    ft = next(out_d.rglob("full_table.tsv"), None)
    if ft and ft.is_file():
        for ln in ft.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
            p = ln.split("\t")
            if len(p) >= 3 and p[1] in ("Single", "Duplicated"):
                per_ctg[p[2]] = per_ctg.get(p[2], 0) + 1
    return stats or None, per_ctg, ft


def _run_compleasm_if_available(
    fasta_path: Path,
    lineage: str,
    threads: int,
    work_dir: Path,
    genome_size_bp: int = 0,
) -> tuple[dict[str, float | int] | None, dict[str, int], Path | None]:
    compleasm = shutil.which("compleasm")
    if not compleasm or not lineage or lineage.lower() == "none":
        return None, {}, None
    db_raw = os.environ.get("FOCALOOP_COMPLEASM_DB") or os.environ.get("COMPLEASM_DB_DIR")
    if not db_raw or not Path(db_raw).is_dir():
        return None, {}, None
    db_dir = Path(db_raw)
    eff_lineage = _resolve_compleasm_lineage(lineage, db_dir, genome_size_bp)
    if not eff_lineage:
        return None, {}, None
    out_d = work_dir / f"compleasm_{fasta_path.stem}"
    shutil.rmtree(out_d, ignore_errors=True)
    cmd = [compleasm, "run", "-a", str(fasta_path), "-o", str(out_d), "-t", str(threads), "-l", eff_lineage, "-L", str(db_dir)]
    mp_bin = shutil.which("miniprot")
    hmm_bin = shutil.which("hmmsearch")
    if mp_bin:
        cmd.extend(["--miniprot_execute_path", mp_bin])
    if hmm_bin:
        cmd.extend(["--hmmsearch_execute_path", hmm_bin])
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(work_dir))
    if res.returncode != 0:
        return None, {}, None
    return _parse_compleasm_dir(out_d)


def _load_reused_scaf_dir(
    scaf_dir: Path,
    label: str,
    genome_size_bp: int,
    wave_pairs: int,
    rel_aun_tol: float,
    exhaustive: bool,
) -> dict[str, Any]:
    final_fa = scaf_dir / f"{label}_scaffolds_final.fa"
    final_agp = scaf_dir / f"{label}_scaffolds_final.agp"
    pretext_p = scaf_dir / f"{label}.pretext"
    scaf_contacts_tsv = scaf_dir / f"{label}_scaffolds_contacts.tsv"
    ctg_contacts_tsv = scaf_dir / f"{label}_contacts.tsv"
    hic_stats_p = scaf_dir / f"{label}_hic_stats.json"

    contacts_map: dict[str, float] = {}
    if scaf_contacts_tsv.is_file():
        for row in csv.DictReader(scaf_contacts_tsv.read_text(encoding="utf-8").splitlines(), delimiter="\t"):
            contacts_map[row["contig"]] = float(row.get("trans_macro_per_kb") or 0.0)
    elif ctg_contacts_tsv.is_file():
        contacts_map = lift_contig_contacts_to_scaffolds(ctg_contacts_tsv, final_agp)

    dedup_tot = 0
    if hic_stats_p.is_file():
        try:
            dedup_tot = int(json.loads(hic_stats_p.read_text(encoding="utf-8")).get("dedup_pa5_pairs") or 0)
        except Exception:
            pass

    w_agps = sorted(scaf_dir.glob(f"{label}_w*_scaffolds_final.agp"))
    if not w_agps:
        w_agps = [final_agp]
    eff_min_waves = min(3, max(1, len(w_agps)))
    ctrl = WaveStopController(rel_aun_tol=rel_aun_tol, consec_waves=2, min_waves=eff_min_waves, exhaustive=exhaustive)
    for idx, wagp in enumerate(w_agps, 1):
        est_pa5 = int(round(dedup_tot * idx / float(max(len(w_agps), 1)))) if dedup_tot > 0 else 0
        ctrl.record_wave(idx, idx * wave_pairs, est_pa5, parse_agp_metrics(wagp, genome_size_bp))

    stop_reason = (
        f"WAVE_AUN_CONVERGED(wave={ctrl.history[-1].wave})"
        if ctrl.history and ctrl.history[-1].converged
        else f"ALL_WAVES_CONSUMED(waves={len(ctrl.history)})"
    )
    return {
        "scaffolds_fa": final_fa,
        "scaffolds_agp": final_agp,
        "pretext_file": pretext_p if pretext_p.is_file() else None,
        "contacts_map": contacts_map,
        "waves": [w.to_dict() for w in ctrl.history],
        "stop_reason": stop_reason,
    }


def _wrap_contigs_as_scaffolds(
    contigs_fa: Path,
    work_dir: Path,
    label: str,
    genome_size_bp: int,
    *,
    stop_reason: str,
    emit_stub_pretext: bool,
) -> dict[str, Any]:
    out_fa = work_dir / f"{label}_scaffolds_final.fa"
    out_agp = work_dir / f"{label}_scaffolds_final.agp"
    agp_rows = []
    for idx, (cid, seq, _) in enumerate(read_fasta(contigs_fa), 1):
        agp_rows.append({
            "object": f"scaffold_{idx}",
            "object_beg": 1,
            "object_end": len(seq),
            "part_number": 1,
            "part_type": "W",
            "component_id": cid,
            "component_beg": 1,
            "component_end": len(seq),
            "orientation": "+",
        })
    write_agp_rows(agp_rows, out_agp)
    rebuild_fasta_from_agp(contigs_fa, out_agp, out_fa)
    m = parse_agp_metrics(out_agp, genome_size_bp)
    pretext_p: Path | None = None
    if emit_stub_pretext:
        pretext_p = work_dir / f"{label}.pretext"
        pretext_p.write_bytes(b"PRETEXT_STUB\n")
    return {
        "scaffolds_fa": out_fa,
        "scaffolds_agp": out_agp,
        "pretext_file": pretext_p,
        "contacts_map": {},
        "waves": [
            {
                "wave": 1,
                "input_pairs_cum": 0,
                "dedup_pa5_pairs_cum": 0,
                **m,
                "rel_delta_aun": None,
                "converged": True,
            }
        ],
        "stop_reason": stop_reason,
    }


def _scaffold_one_haplotype_waves(
    contigs_fa: Path,
    hic_r1: Sequence[str | Path],
    hic_r2: Sequence[str | Path],
    work_dir: Path,
    label: str,
    *,
    aligner: str,
    yahs_enzymes: str,
    junction_motifs: str,
    genome_size_bp: int,
    threads: int,
    dedup_bits: int,
    wave_pairs: int,
    rel_aun_tol: float,
    exhaustive: bool,
    asm_hic_bin: Path,
) -> dict[str, Any]:
    """Stream Hi-C pairs in waves through `bwa-mem2`/`strobealign` + `asm_hic_core` + `YaHS` + scaffold `PretextMap`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    if not hic_r1 or not hic_r2:
        return _wrap_contigs_as_scaffolds(
            contigs_fa,
            work_dir,
            label,
            genome_size_bp,
            stop_reason="CONTIG_ONLY_NO_HIC",
            emit_stub_pretext=allow_toy_fallback(),
        )

    yahs = shutil.which("yahs")
    bwa = shutil.which("bwa-mem2")
    strobe = shutil.which("strobealign")
    samtools = shutil.which("samtools")
    pretext = shutil.which("PretextMap")
    total_hic_bytes = sum(Path(p).stat().st_size for p in hic_r1 if Path(p).is_file())

    missing_tools = []
    if not yahs:
        missing_tools.append("yahs")
    if not samtools:
        missing_tools.append("samtools")
    if not (bwa or strobe):
        missing_tools.append("bwa-mem2/strobealign")

    if missing_tools:
        if allow_toy_fallback():
            return _wrap_contigs_as_scaffolds(
                contigs_fa,
                work_dir,
                label,
                genome_size_bp,
                stop_reason="CONTIG_PASSTHROUGH_FIXTURE",
                emit_stub_pretext=True,
            )
        raise RuntimeError(
            f"Hi-C scaffolding requires {', '.join(missing_tools)} on PATH "
            f"(set FOCALOOP_ALLOW_TOY_FALLBACK=1 only in unit tests)"
        )

    if allow_toy_fallback() and total_hic_bytes < 50_000:
        return _wrap_contigs_as_scaffolds(
            contigs_fa,
            work_dir,
            label,
            genome_size_bp,
            stop_reason="CONTIG_PASSTHROUGH_FIXTURE",
            emit_stub_pretext=True,
        )

    local_fa = work_dir / f"{label}_contigs.fa"
    if not local_fa.exists():
        local_fa.symlink_to(contigs_fa.resolve())
    subprocess.run([samtools, "faidx", str(local_fa)], check=True)

    use_bwa = (aligner == "bwa_mem2_5sp" and bwa is not None) or strobe is None
    if use_bwa and bwa is not None:
        subprocess.run([bwa, "index", str(local_fa)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    waves_dir = work_dir / "waves"
    waves_dir.mkdir(parents=True, exist_ok=True)
    contacts_tsv = work_dir / f"{label}_contacts.tsv"
    stats_json = work_dir / f"{label}_hic_stats.json"
    pairs_mq10 = work_dir / f"{label}_mq10.pairs"
    err_r1 = work_dir / "r1_stream.err"
    err_r2 = work_dir / "r2_stream.err"

    r1_stream = build_magic_stream_shell_cmd(hic_r1, threads=4)
    r2_stream = build_magic_stream_shell_cmd(hic_r2, threads=4)
    enz_arg = f"-e {shlex.quote(yahs_enzymes)}" if yahs_enzymes and yahs_enzymes != "none" else ""
    q_hic = shlex.quote(str(asm_hic_bin))
    q_fa = shlex.quote(str(local_fa))
    q_er1 = shlex.quote(str(err_r1))
    q_er2 = shlex.quote(str(err_r2))

    if use_bwa and bwa is not None:
        aln_part = (
            f"{shlex.quote(bwa)} mem -5SP -t {max(1, threads - 4)} {q_fa} "
            f"<(set -eo pipefail; ({r1_stream} | {q_hic} --trim-junctions-fq --clip5 5 --motifs none) || {{ echo 1 > {q_er1}; exit 2; }}) "
            f"<(set -eo pipefail; ({r2_stream} | {q_hic} --trim-junctions-fq --clip5 5 --motifs none) || {{ echo 1 > {q_er2}; exit 2; }})"
        )
    else:
        assert strobe is not None
        aln_part = (
            f"{shlex.quote(strobe)} -r 145 --no-progress -t {max(1, threads - 4)} {q_fa} "
            f"<(set -eo pipefail; {q_hic} --trim-junctions-fq --clip5 5 --motifs {shlex.quote(junction_motifs)} "
            f"--interleave <(set -eo pipefail; {r1_stream} || {{ echo 1 > {q_er1}; exit 2; }}) "
            f"<(set -eo pipefail; {r2_stream} || {{ echo 1 > {q_er2}; exit 2; }}) || {{ echo 1 > {q_er1}; exit 2; }})"
        )

    full_cmd = (
        f"set -eo pipefail && {aln_part} | {q_hic} --dedup-bits {dedup_bits} --min-mapq 10 "
        f"--wave-dir {shlex.quote(str(waves_dir))} --wave-pairs {wave_pairs} "
        f"--out-contacts {shlex.quote(str(contacts_tsv))} "
        f"--out-stats {shlex.quote(str(stats_json))} "
        f"--out-pairs-mq10 {shlex.quote(str(pairs_mq10))}"
    )
    subprocess.run(["bash", "-c", full_cmd], check=True)
    if err_r1.is_file() or err_r2.is_file():
        raise RuntimeError("Corrupt or truncated Hi-C input FASTQ stream detected during alignment")

    for ext in ("0123", "amb", "ann", "bwt.2bit.64", "pac"):
        Path(f"{local_fa}.{ext}").unlink(missing_ok=True)

    wave_files = sorted(waves_dir.glob("wave_*.pa5"))
    if not wave_files:
        raise RuntimeError("Hi-C stream yielded zero read pairs")

    eff_min_waves = min(3, len(wave_files))
    ctrl = WaveStopController(rel_aun_tol=rel_aun_tol, consec_waves=2, min_waves=eff_min_waves, exhaustive=exhaustive)
    chosen_agp: Path | None = None
    chosen_fa: Path | None = None
    cum_pa5 = work_dir / "cumulative.pa5"
    cum_pa5.write_text("")
    cum_pa5_count = 0

    for idx, wf in enumerate(wave_files, 1):
        with open(wf, "rb") as fi, open(cum_pa5, "ab") as fo:
            shutil.copyfileobj(fi, fo)
        with open(wf, "rb") as fcnt:
            wf_lines = sum(1 for _ in fcnt)
        cum_pa5_count += wf_lines
        wf.unlink(missing_ok=True)

        w_prefix = work_dir / f"{label}_w{idx:02d}"
        is_last = idx == len(wave_files)
        subprocess.run(
            f"{shlex.quote(yahs)} --file-type PA5 --no-mem-check {enz_arg} -q 10 --no-contig-ec -o {shlex.quote(str(w_prefix))} {q_fa} {shlex.quote(str(cum_pa5))}",
            shell=True,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for bf in work_dir.glob(f"{label}_w{idx:02d}*.bin"):
            bf.unlink(missing_ok=True)
        w_agp = Path(f"{w_prefix}_scaffolds_final.agp")
        w_fa = Path(f"{w_prefix}_scaffolds_final.fa")
        wm = ctrl.record_wave(idx, idx * wave_pairs, cum_pa5_count, parse_agp_metrics(w_agp, genome_size_bp))
        if wm.converged or is_last:
            chosen_agp = w_agp
            chosen_fa = w_fa
            break
        w_fa.unlink(missing_ok=True)

    cum_pa5.unlink(missing_ok=True)
    assert chosen_agp is not None and chosen_fa is not None

    final_fa = work_dir / f"{label}_scaffolds_final.fa"
    final_agp = work_dir / f"{label}_scaffolds_final.agp"
    chosen_fa.replace(final_fa)
    chosen_agp.replace(final_agp)

    # Project contig `.pairs` AND `contacts_map` onto final `scaffold_N` coordinates BEFORE PretextMap & decon!
    scaf_pairs_mq10 = work_dir / f"{label}_scaffolds_mq10.pairs"
    scaf_contacts_tsv = work_dir / f"{label}_scaffolds_contacts.tsv"
    if pairs_mq10.is_file() and pairs_mq10.stat().st_size > 0:
        contacts_map = project_pairs_to_scaffolds(
            pairs_mq10,
            final_agp,
            scaf_pairs_mq10,
            out_scaf_contacts=scaf_contacts_tsv,
        )
        pairs_mq10.unlink(missing_ok=True)
    else:
        contacts_map = lift_contig_contacts_to_scaffolds(contacts_tsv, final_agp)

    pretext_out: Path | None = work_dir / f"{label}.pretext"
    if pretext and scaf_pairs_mq10.is_file() and scaf_pairs_mq10.stat().st_size > 0:
        assert pretext_out is not None
        res_pt = subprocess.run(
            f"{shlex.quote(pretext)} -o {shlex.quote(str(pretext_out))} --sortby length --sortorder descend --mapq 10 < {shlex.quote(str(scaf_pairs_mq10))}",
            shell=True,
            capture_output=True,
            text=True,
        )
        if res_pt.returncode != 0 and not allow_toy_fallback():
            raise RuntimeError(f"PretextMap failed (rc={res_pt.returncode}): {res_pt.stderr[-500:]}")
    elif not pretext and not allow_toy_fallback():
        pretext_out = None
    if pretext_out is not None and not pretext_out.is_file():
        if allow_toy_fallback():
            pretext_out.write_bytes(b"PRETEXT_STUB\n")
        else:
            pretext_out = None
    scaf_pairs_mq10.unlink(missing_ok=True)

    stop_reason = (
        f"WAVE_AUN_CONVERGED(wave={ctrl.history[-1].wave})"
        if ctrl.history and ctrl.history[-1].converged
        else f"ALL_WAVES_CONSUMED(waves={len(ctrl.history)})"
    )
    return {
        "scaffolds_fa": final_fa,
        "scaffolds_agp": final_agp,
        "pretext_file": pretext_out,
        "contacts_map": contacts_map,
        "waves": [w.to_dict() for w in ctrl.history],
        "stop_reason": stop_reason,
    }


def _maybe_run_ref_alignability(
    *,
    asm_fasta: str | Path,
    state_root: Path,
    work_dir: Path,
    sample_name: str,
    threads: int,
    ref_fasta: str | Path | None = None,
    ref_ncbi_accession: str | None = None,
    ref_dbkey: str = "",
    ref_name: str = "",
    ref_aligner: str = "auto",
    out_chrom_align: str | Path | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Run optional chromosome-to-chromosome reference alignability and persist state artifacts."""
    resolved_ref: Path | None = None
    eff_ref_label = (ref_name or ref_dbkey or "").strip()
    ncbi_acc = (ref_ncbi_accession or "").strip()

    if ref_fasta and str(ref_fasta).strip():
        resolved_ref = Path(ref_fasta)
        if not eff_ref_label:
            eff_ref_label = resolved_ref.stem or "reference"
    elif ncbi_acc:
        from .ncbi_ref import fetch_ncbi_assembly

        fetched = fetch_ncbi_assembly(ncbi_acc, work_dir / "ncbi_ref", need_annotation=False)
        resolved_ref = Path(fetched["fasta"])
        if not eff_ref_label:
            eff_ref_label = str(fetched.get("accession") or ncbi_acc)

    if resolved_ref is None:
        return None, None

    state_tsv = state_root / "chrom_alignability.tsv"
    state_json = state_root / "chrom_alignability.json"
    state_svg = state_root / "chrom_synteny.svg"
    align_res = run_chrom_to_chrom_alignability(
        asm_fasta=asm_fasta,
        ref_fasta=resolved_ref,
        out_tsv=state_tsv,
        out_json=state_json,
        out_svg=state_svg,
        aligner=ref_aligner,
        threads=threads,
        sample_label=sample_name,
        ref_label=eff_ref_label or "reference",
    )
    if out_chrom_align is not None and str(out_chrom_align).strip():
        out_ca = Path(out_chrom_align)
        out_ca.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(state_tsv, out_ca)

    svg_str = str(align_res.pop("synteny_svg", ""))
    return align_res, svg_str


def render_assemblyloop_report(out_html: str | Path, meta: dict[str, Any], *, synteny_svg: str | None = None) -> Path:
    """Render self-contained HTML report summarizing contiguity, waves, Compleasm, decontamination, and synteny."""
    out_p = Path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    prim = meta["primary_stats"]
    waves = meta.get("hap1_waves") or []
    decon = meta.get("decon_counts") or {}
    calign = meta.get("chrom_alignability")

    def _fmt_rel(val: Any) -> str:
        return "-" if val is None else f"{float(val) * 100:.3f}%"

    wave_rows_html = "".join(
        f"<tr><td>{w['wave']}</td><td>{w['input_pairs_cum']:,}</td><td>{w['dedup_pa5_pairs_cum']:,}</td>"
        f"<td>{w['n_scaffolds']:,}</td><td>{w['n50']:,}</td><td>{w['aun']:,.0f}</td><td>{w['l50']}</td>"
        f"<td>{_fmt_rel(w['rel_delta_aun'])}</td>"
        f"<td>{'CONVERGED' if w['converged'] else 'open'}</td></tr>"
        for w in waves
    ) or "<tr><td colspan='9'>Contig-only or resume mode (0 Hi-C waves run)</td></tr>"

    ref_section_html = ""
    if calign:
        tiers = calign.get("tier_counts") or {}
        chr_rows_html = "".join(
            f"<tr>"
            f"<td>{_esc(r['ref_chrom'])}</td>"
            f"<td>{int(r['ref_length_bp']):,}</td>"
            f"<td>{_esc(r['primary_asm_scaffold'])} ({_esc(r['dominant_strand'])})</td>"
            f"<td>{float(r['ref_aligned_pct']):.2f}%</td>"
            f"<td>{float(r['primary_scaffold_ref_pct']):.2f}%</td>"
            f"<td>{float(r['gap_compressed_identity_pct']):.3f}%</td>"
            f"<td>{int(r['chr_nga50_bp']):,}</td>"
            f"<td>{float(r['collinearity_spearman_rho']):.3f}</td>"
            f"<td>{int(r['inversions_ge10kb'])} ({int(r['inverted_bp']):,} bp)</td>"
            f"<td><b>{_esc(r['reliability_tier'])}</b></td>"
            f"</tr>"
            for r in (calign.get("chromosomes") or [])
        )
        svg_block = f"<div style='margin:16px 0;'>{synteny_svg}</div>" if synteny_svg else ""
        ref_section_html = f"""
  <h2>Chromosome-to-Chromosome Reference Alignability ({_esc(calign.get('ref_label', 'reference'))})</h2>
  <div class="cards" style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0;">
    <div class="card"><h3>Reference Aligned</h3><div class="big">{float(calign['ref_aligned_pct']):.2f}%</div><div>{int(calign['ref_aligned_bp']):,} / {int(calign['ref_eval_bp']):,} bp ({_esc(calign['aligner_used'])})</div></div>
    <div class="card"><h3>NGA50 / LGA50</h3><div class="big">{int(calign['nga50_bp']):,} bp</div><div>NGA90: {int(calign['nga90_bp']):,} bp (LGA50={int(calign['lga50'])})</div></div>
    <div class="card"><h3>Gap-Compressed Identity</h3><div class="big">{float(calign['gap_compressed_identity_pct']):.3f}%</div><div>Empirical QV: {float(calign['empirical_alignment_qv']):.1f} (BLAST: {float(calign['blast_identity_pct']):.3f}%)</div></div>
    <div class="card"><h3>1:1 Chromosomes / Purity</h3><div class="big">{tiers.get('1to1_complete', 0)} 1:1</div><div>Chr-scale: {tiers.get('chromosome_scale', 0)} | Purity: {float(calign['scaffold_chr_purity_pct']):.2f}% | Chimeras: {int(calign['interchrom_chimera_count'])}</div></div>
  </div>
  {svg_block}
  <table>
    <thead><tr><th>Reference Chrom</th><th>Length (bp)</th><th>Primary Scaffold</th><th>Ref Covered</th><th>Primary Covered</th><th>Gap-Comp ID</th><th>Chr NGA50 (bp)</th><th>Collinearity rho</th><th>Inversions (&gt;=10 kb)</th><th>Tier</th></tr></thead>
    <tbody>{chr_rows_html}</tbody>
  </table>
"""

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Focaloop AssemblyLoop Report — {_esc(meta.get('sample_name', 'assembly'))}</title>
<style>{_BASE_CSS}</style>
</head>
<body>
<div class="container">
  <h1>Focaloop AssemblyLoop Report</h1>
  <p class="subtitle">Mode: <b>{_esc(meta['effective_mode'])}</b> | Tech: <b>{_esc(meta['tech'])}</b> |
  Hi-C Preset: <b>{_esc(meta['hic_preset'])}</b> | Stop: <b>{_esc(meta['stop_reason'])}</b> |
  Wall: <b>{meta['wall_seconds']:.1f}s</b></p>

  <div class="cards" style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0;">
    <div class="card"><h3>Primary Total</h3><div class="big">{prim['total_bp']:,} bp</div><div>{prim['n_seqs']:,} scaffolds</div></div>
    <div class="card"><h3>Scaffold N50 / auN</h3><div class="big">{prim['n50']:,} bp</div><div>auN: {prim['aun']:,.0f} bp (L50={prim['l50']})</div></div>
    <div class="card"><h3>Haplotig Purge Gate</h3><div class="big">{_esc(meta['purge_gate'])}</div><div>Residual gaps: {prim['n_gaps']:,}</div></div>
    <div class="card"><h3>Decontamination Gate</h3><div class="big">{decon.get('HOST_RESCUED', 0)} rescued</div><div>Cobionts removed: {decon.get('CONFIRMED_COBIONT', 0)} | Organelles: {decon.get('ORGANELLE_MITO', 0) + decon.get('ORGANELLE_PLASTID', 0)}</div></div>
  </div>

  <h2>Progressive Hi-C Scaffolding Waves</h2>
  <table>
    <thead><tr><th>Wave</th><th>Input Pairs</th><th>Dedup PA5 Pairs</th><th>Scaffolds</th><th>N50 (bp)</th><th>auN (bp)</th><th>L50</th><th>|ΔauN|/auN</th><th>Gate</th></tr></thead>
    <tbody>{wave_rows_html}</tbody>
  </table>{ref_section_html}
</div>
</body>
</html>
"""
    out_p.write_text(doc, encoding="utf-8")
    return out_p


def _copy_tree_contents(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        dst = dst_dir / item.name
        if item.resolve() == dst.resolve():
            continue
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        elif item.is_file():
            shutil.copy2(item, dst)


def run_assemblyloop_galaxy(
    *,
    out_primary: str | Path,
    out_haplotypes_dir: str | Path,
    out_organelle: str | Path,
    out_pretext_dir: str | Path,
    out_summary: str | Path,
    out_report: str | Path,
    state_dir: str | Path,
    state_archive: str | Path | None = None,
    long_reads: Sequence[str | Path] | None = None,
    sra_accessions: str | None = None,
    tech: str = "hifi",
    mode: str = "auto",
    genome_size_bp: int = 0,
    hic_r1: Sequence[str | Path] | None = None,
    hic_r2: Sequence[str | Path] | None = None,
    hic_preset: str = "auto",
    paternal_reads: Sequence[str | Path] | None = None,
    maternal_reads: Sequence[str | Path] | None = None,
    paternal_sra: str | None = None,
    maternal_sra: str | None = None,
    ul_reads: Sequence[str | Path] | None = None,
    resume_state: str | Path | None = None,
    compleasm_lineage: str = "auto",
    budget: str = "auto",
    max_long_cov: float = 45.0,
    wave_pairs: int = 25_000_000,
    aun_stop_tol: float = 0.002,
    memory_max_gib: float = 220.0,
    aligner: str = "auto",
    sample_name: str = "assembly",
    threads: int = 16,
    reuse_work_dir: str | Path | None = None,
    ref_fasta: str | Path | None = None,
    ref_ncbi_accession: str | None = None,
    ref_dbkey: str = "",
    ref_name: str = "",
    ref_aligner: str = "auto",
    out_chrom_align: str | Path | None = None,
    out_cobionts: str | Path | None = None,
) -> dict[str, Any]:
    """Execute full `focaloop assemblyloop` or multi-haplotype `--resume-state` incremental upgrade."""
    t_start = time.time()
    bins = ensure_asm_native_bins()
    state_root = Path(state_dir).resolve()
    state_root.mkdir(parents=True, exist_ok=True)
    store = FocaloopStateStore(state_root)

    hap_dir = Path(out_haplotypes_dir)
    pre_dir = Path(out_pretext_dir)
    hap_dir.mkdir(parents=True, exist_ok=True)
    pre_dir.mkdir(parents=True, exist_ok=True)

    eff_reuse = str(reuse_work_dir or os.environ.get("FOCALOOP_REUSE_WORK_DIR") or "").strip()
    if eff_reuse and Path(eff_reuse).is_dir():
        work_tmp = None
        work = Path(eff_reuse).resolve()
    else:
        work_tmp = tempfile.TemporaryDirectory(prefix="focaloop_asmloop_")
        work = Path(work_tmp.name)

    try:
        # Handle `--resume-state`: unpack warm state and update BOTH hap1 and hap2 + post-patch AGPs!
        if resume_state:
            prev_dir, prev_tmp = materialize_state(resume_state)
            try:
                _copy_tree_contents(prev_dir, state_root)
                prev_meta = json.loads((state_root / STATE_META).read_text(encoding="utf-8"))
                gsize = genome_size_bp or int(prev_meta.get("genome_size_bp") or 0)
                supp_reads = list(ul_reads or long_reads or [])
                read_preset = "map-ont" if tech == "ont" else "map-hifi"

                base_fa1 = state_root / (prev_meta.get("primary_fasta_in_state") or "hap1_nuclear.fa")
                agp1 = state_root / (prev_meta.get("primary_agp") or "hap1.agp")
                ctg1 = state_root / "hap1_contigs.fa"
                lowq1 = state_root / "hap1_scaffolds.lowQ.bed"
                if supp_reads:
                    zoom1 = close_gaps_with_long_reads(
                        base_fa1,
                        supp_reads,
                        out_primary,
                        agp_path=agp1 if agp1.is_file() else None,
                        out_agp=agp1 if agp1.is_file() else None,
                        contigs_fasta_append=ctg1 if ctg1.is_file() else None,
                        lowq_bed=lowq1 if lowq1.is_file() else None,
                        read_preset=read_preset,
                        threads=threads,
                        store=store,
                        assembly_label="hap1",
                    )
                    shutil.copy2(out_primary, base_fa1)
                else:
                    shutil.copy2(base_fa1, out_primary)
                    zoom1 = {"n_gaps_total": 0, "n_baited_reads": 0, "n_gaps_closed": 0, "filled_bp": 0}

                base_fa2 = state_root / (prev_meta.get("hap2_fasta_in_state") or "hap2_nuclear.fa")
                agp2 = state_root / (prev_meta.get("hap2_agp") or "hap2.agp")
                ctg2 = state_root / "hap2_contigs.fa"
                lowq2 = state_root / "hap2_scaffolds.lowQ.bed"
                is_dip_resume = bool(prev_meta.get("is_diploid")) and base_fa2.is_file()
                zoom2: dict[str, int] | None = None
                hap2_stats = prev_meta.get("hap2_stats")

                if is_dip_resume:
                    tmp_hap2_out = work / "hap2_resumed.fa"
                    if supp_reads:
                        zoom2 = close_gaps_with_long_reads(
                            base_fa2,
                            supp_reads,
                            tmp_hap2_out,
                            agp_path=agp2 if agp2.is_file() else None,
                            out_agp=agp2 if agp2.is_file() else None,
                            contigs_fasta_append=ctg2 if ctg2.is_file() else None,
                            lowq_bed=lowq2 if lowq2.is_file() else None,
                            read_preset=read_preset,
                            threads=threads,
                            store=None,
                            assembly_label="hap2",
                        )
                        shutil.copy2(tmp_hap2_out, base_fa2)
                    else:
                        shutil.copy2(base_fa2, tmp_hap2_out)
                        zoom2 = {"n_gaps_total": 0, "n_baited_reads": 0, "n_gaps_closed": 0, "filled_bp": 0}
                    shutil.copy2(out_primary, hap_dir / "hap1.fasta")
                    shutil.copy2(tmp_hap2_out, hap_dir / "hap2.fasta")
                    hap2_stats = fasta_contiguity_stats(base_fa2, gsize)
                else:
                    shutil.copy2(out_primary, hap_dir / "primary.fasta")

                org_state = state_root / "organelle.fa"
                if org_state.is_file():
                    shutil.copy2(org_state, out_organelle)
                else:
                    Path(out_organelle).write_text("")

                if out_cobionts:
                    out_cob_p = Path(out_cobionts)
                    out_cob_p.parent.mkdir(parents=True, exist_ok=True)
                    with open(out_cob_p, "w", encoding="utf-8") as fcob:
                        for csrc in (state_root / "hap1_cobionts.fa", state_root / "hap2_cobionts.fa"):
                            if csrc.is_file():
                                fcob.write(csrc.read_text(encoding="utf-8"))

                saved_pre_dir = state_root / "pretext"
                if saved_pre_dir.is_dir():
                    for pf in saved_pre_dir.glob("*.pretext"):
                        shutil.copy2(pf, pre_dir / pf.name)
                elif allow_toy_fallback():
                    (pre_dir / "hap1.pretext").write_bytes(b"PRETEXT_STUB\n")

                prim_stats = fasta_contiguity_stats(out_primary, gsize)
                calign_res, calign_svg = _maybe_run_ref_alignability(
                    asm_fasta=out_primary,
                    state_root=state_root,
                    work_dir=work,
                    sample_name=sample_name,
                    threads=threads,
                    ref_fasta=ref_fasta,
                    ref_ncbi_accession=ref_ncbi_accession,
                    ref_dbkey=ref_dbkey,
                    ref_name=ref_name,
                    ref_aligner=ref_aligner,
                    out_chrom_align=out_chrom_align,
                )
                closed_tot = zoom1["n_gaps_closed"] + (zoom2["n_gaps_closed"] if zoom2 else 0)
                gaps_tot = zoom1["n_gaps_total"] + (zoom2["n_gaps_total"] if zoom2 else 0)
                meta = {
                    **prev_meta,
                    "version": "0.5.0",
                    "effective_mode": "resume_gapfill",
                    "stop_reason": f"RESIDUAL_ZOOM_CLOSED({closed_tot}/{gaps_tot})",
                    "primary_stats": prim_stats,
                    "hap2_stats": hap2_stats,
                    "zoom_summary": zoom1,
                    "hap2_zoom_summary": zoom2,
                    "wall_seconds": round(time.time() - t_start, 2),
                }
                if calign_res is not None:
                    meta["chrom_alignability"] = calign_res
                write_json(state_root / STATE_META, meta)
                _write_summary_tsv(out_summary, meta)
                render_assemblyloop_report(out_report, meta, synteny_svg=calign_svg)
                if state_archive:
                    pack_state(state_root, state_archive)
                return meta
            finally:
                if prev_tmp is not None:
                    prev_tmp.cleanup()

        lr_list = [Path(p) for p in (long_reads or [])]
        if sra_accessions:
            lr_list.extend(_stage_sra_long_reads(sra_accessions, work))
        if not lr_list:
            raise ValueError("Provide --long-reads or --sra-accessions (or --resume-state with --ul-reads)")

        # Stage 0: Trio parental yak construction (Logan fast-path or 2-pass raw FASTQs, fail-closed!)
        pat_accs = _parse_acc_list(paternal_sra)
        mat_accs = _parse_acc_list(maternal_sra)
        has_parental_sra = bool(pat_accs or mat_accs)
        has_parental_reads = bool(paternal_reads or maternal_reads)
        trio_requested = (mode == "trio_diploid") or has_parental_sra or has_parental_reads

        pat_yak_path: Path | None = None
        mat_yak_path: Path | None = None
        if trio_requested:
            py_cand = work / "pat.yak"
            my_cand = work / "mat.yak"
            if has_parental_sra:
                if not (pat_accs and mat_accs):
                    raise ValueError("Both --paternal-sra and --maternal-sra are required for Logan Trio phasing")
                ok_p = build_yak_from_logan_unitigs(pat_accs, py_cand, threads=threads)
                ok_m = build_yak_from_logan_unitigs(mat_accs, my_cand, threads=threads) if ok_p else False
                if ok_p and ok_m:
                    pat_yak_path, mat_yak_path = py_cand, my_cand
                elif paternal_reads and maternal_reads:
                    pat_yak_path = build_yak_from_reads(paternal_reads, py_cand, threads=threads)
                    mat_yak_path = build_yak_from_reads(maternal_reads, my_cand, threads=threads)
                else:
                    raise RuntimeError(
                        f"Failed building parental yak databases from Logan SRA unitigs "
                        f"(paternal={pat_accs}, maternal={mat_accs}) and no fallback parental FASTQs were supplied"
                    )
            elif has_parental_reads:
                if not (paternal_reads and maternal_reads):
                    raise ValueError("Both --paternal-reads and --maternal-reads are required for Trio phasing")
                pat_yak_path = build_yak_from_reads(paternal_reads, py_cand, threads=threads)
                mat_yak_path = build_yak_from_reads(maternal_reads, my_cand, threads=threads)
            else:
                raise ValueError("trio_diploid mode requires (--paternal-sra & --maternal-sra) or (--paternal-reads & --maternal-reads)")

        has_hic = bool(hic_r1 and hic_r2)
        if bool(hic_r1) != bool(hic_r2):
            raise ValueError("Provide both --hic-r1 and --hic-r2 for paired-end Hi-C")
        has_trio = bool(pat_yak_path and mat_yak_path)

        if mode == "auto":
            if has_trio:
                eff_mode = "trio_diploid"
            elif has_hic:
                eff_mode = "hic_diploid"
            else:
                eff_mode = "primary_alt"
        else:
            eff_mode = mode
            if eff_mode == "trio_diploid" and not has_trio:
                raise RuntimeError("trio_diploid mode requires valid paternal and maternal yak k-mer databases")

        if hic_preset == "auto" and has_hic and hic_r1 and not is_stream_only_input(hic_r1[0]):
            sample_seqs = sample_fastq_sequences(hic_r1[0], max_reads=10_000)
            det_preset, yahs_enz, junc_motifs = detect_hic_enzyme_preset(sample_seqs)
        else:
            det_preset = hic_preset if hic_preset in HIC_ENZYME_PRESETS else "arima_v2"
            yahs_enz = HIC_ENZYME_PRESETS[det_preset]["yahs_enzymes"]
            junc_motifs = HIC_ENZYME_PRESETS[det_preset]["junctions"]

        # Stage 1 + Stage 3 checkpoint reuse when `work` already holds completed contigs & wave scaffolds
        reused_ok = (
            work_tmp is None
            and (work / "contigs" / f"{sample_name}.hap1.p_ctg.fa").is_file()
            and (work / "scaf_hap1" / f"{sample_name}_hap1_scaffolds_final.fa").is_file()
            and (work / "scaf_hap1" / f"{sample_name}_hap1_scaffolds_final.agp").is_file()
        )
        if reused_ok:
            used_hifiasm_streaming = probe_hifiasm_streaming()
            total_raw_bp = 0
            total_kept_bp = 0
            total_chimeras = 0
            for st_f in sorted(work.glob("trim_*.json")):
                st_d = json.loads(st_f.read_text(encoding="utf-8"))
                total_raw_bp += int(st_d["raw_bp"])
                total_kept_bp += int(st_d["kept_bp"])
                total_chimeras += int(st_d["chimera_discarded"])
            keep_frac = round(min(1.0, total_kept_bp / float(max(total_raw_bp, 1))), 6) if total_raw_bp > 0 else 1.0
            purged_cand = work / "contigs" / f"{sample_name}.hap1.purged.fa"
            hap1_fa_p = purged_cand if purged_cand.is_file() else (work / "contigs" / f"{sample_name}.hap1.p_ctg.fa")
            ctg_out = {"hap1_fa": hap1_fa_p}
            for bed_c in sorted((work / "contigs").glob(f"{sample_name}*hap1*.lowQ.bed")) + sorted((work / "contigs").glob(f"{sample_name}*.p_ctg.lowQ.bed")):
                ctg_out["hap1_lowq_bed"] = bed_c
                break
            hap2_cand = work / "contigs" / f"{sample_name}.hap2.p_ctg.fa"
            if hap2_cand.is_file() and (work / "scaf_hap2" / f"{sample_name}_hap2_scaffolds_final.fa").is_file():
                ctg_out["hap2_fa"] = hap2_cand
                for bed_c2 in sorted((work / "contigs").glob(f"{sample_name}*hap2*.lowQ.bed")):
                    ctg_out["hap2_lowq_bed"] = bed_c2
                    break

            eff_gsize = int(genome_size_bp or fasta_contiguity_stats(ctg_out["hap1_fa"])["total_bp"])
            comp_stats, comp_per_ctg1, comp_ft1 = _parse_compleasm_dir(work / f"compleasm_{hap1_fa_p.stem}")
            if comp_stats is None:
                comp_stats, comp_per_ctg1, comp_ft1 = _parse_compleasm_dir(work / f"compleasm_{sample_name}.hap1.p_ctg")
            skip_purge, purge_reason = should_skip_purge_dups(
                float(comp_stats["D"]) if comp_stats and "D" in comp_stats else None
            )
            if purged_cand.is_file():
                purge_reason = f"{purge_reason}->PURGED"
            is_dip = "hap2_fa" in ctg_out
            comp_per_ctg2 = {}
            comp_ft2 = None
            if is_dip:
                _, comp_per_ctg2, comp_ft2 = _parse_compleasm_dir(work / f"compleasm_{ctg_out['hap2_fa'].stem}")
            plan = choose_hic_execution_plan(
                int(eff_gsize), is_diploid=is_dip, memory_max_gib=memory_max_gib, threads=threads, preferred_aligner=aligner
            )
            hap_results = {
                "hap1": _load_reused_scaf_dir(
                    work / "scaf_hap1",
                    f"{sample_name}_hap1",
                    int(eff_gsize),
                    wave_pairs,
                    aun_stop_tol,
                    (budget == "exhaustive" or not has_hic),
                )
            }
            if is_dip:
                hap_results["hap2"] = _load_reused_scaf_dir(
                    work / "scaf_hap2",
                    f"{sample_name}_hap2",
                    int(eff_gsize),
                    wave_pairs,
                    aun_stop_tol,
                    (budget == "exhaustive" or not has_hic),
                )
        else:
            # Stage 1: Single-pass multi-file byte-budget + FracMinHash k=21 genome-size scout + SMRTbell filter
            trim_exe = bins["asm_trim_core"]
            smrt_flag = "" if tech == "hifi" else "--no-smrtbell"
            pre_gsize = int(genome_size_bp)
            has_stream_lr = any(is_stream_only_input(p) for p in lr_list)

            post_qc_bp_total = 0
            if budget == "auto" and not has_stream_lr:
                cnt_json = work / "count_all.json"
                sketch_flag = "--sketch-k21" if pre_gsize <= 0 else ""
                stream_all = build_magic_stream_shell_cmd(lr_list, threads=4)
                subprocess.run(
                    [
                        "bash",
                        "-c",
                        f"set -eo pipefail && {stream_all} | {shlex.quote(str(trim_exe))} --count-only {smrt_flag} {sketch_flag} --min-len 500 --out-stats {shlex.quote(str(cnt_json))} -",
                    ],
                    check=True,
                )
                cnt_d = json.loads(cnt_json.read_text(encoding="utf-8"))
                post_qc_bp_total = int(cnt_d["kept_bp"])
                if pre_gsize <= 0:
                    raw_h = cnt_d.get("kmer21_hist") or []
                    hist = [(int(pair[0]), int(pair[1])) for pair in raw_h if len(pair) == 2]
                    g_hat, peak_hom, _, _ = estimate_genome_from_kmer_hist(hist, k=21)
                    if peak_hom >= 4.0:
                        pre_gsize = g_hat
                cnt_json.unlink(missing_ok=True)
                keep_frac = (
                    compute_auto_keep_frac(
                        post_qc_bp_total,
                        pre_gsize,
                        target_cap_x=max_long_cov,
                        trigger_x=max(max_long_cov, max_long_cov * 1.05),
                    )
                    if pre_gsize > 0
                    else 1.0
                )
            else:
                keep_frac = 1.0

            total_raw_bp = 0
            total_kept_bp = 0
            total_chimeras = 0
            raw_lr_bytes = sum(
                Path(f).stat().st_size for f in lr_list if not is_stream_only_input(f) and Path(f).is_file()
            )
            hifiasm_bin = shutil.which("hifiasm")
            used_hifiasm_streaming = (
                bool(hifiasm_bin)
                and probe_hifiasm_streaming(hifiasm_bin)
                and (has_stream_lr or not (allow_toy_fallback() and raw_lr_bytes < 500_000))
            )

            if used_hifiasm_streaming:
                st_f = work / "trim_0.json"
                ctg_out = run_contig_assembly(
                    lr_list,
                    work / "contigs",
                    prefix=sample_name,
                    tech=tech,
                    mode=eff_mode,
                    genome_size_bp=genome_size_bp or pre_gsize,
                    hic_r1_files=hic_r1,
                    hic_r2_files=hic_r2,
                    pat_yak=pat_yak_path,
                    mat_yak=mat_yak_path,
                    threads=threads,
                    stream_from_trim=True,
                    trim_exe=trim_exe,
                    keep_frac=keep_frac,
                    check_smrtbell=(tech == "hifi"),
                    min_read_len=500,
                    trim_stats_out=st_f,
                    stream_ram_gb=0.0,
                )
                st_d = json.loads(st_f.read_text(encoding="utf-8"))
                total_raw_bp = int(st_d["raw_bp"])
                total_kept_bp = int(st_d["kept_bp"])
                total_chimeras = int(st_d["chimera_discarded"])
            else:
                clean_lr: list[Path] = []
                comp_out_cmd = "pigz -1 -p 4" if shutil.which("pigz") else "gzip -1"

                for idx, lrf in enumerate(lr_list):
                    clean_f = work / f"clean_{idx}.fastq.gz"
                    st_f = work / f"trim_{idx}.json"
                    stream_one = build_magic_stream_shell_cmd([lrf], threads=4)
                    cap_args = f"--keep-frac {keep_frac}" if keep_frac < 1.0 else ""
                    subprocess.run(
                        [
                            "bash",
                            "-c",
                            f"set -eo pipefail && {stream_one} | {shlex.quote(str(trim_exe))} {smrt_flag} --min-len 500 {cap_args} --out-stats {shlex.quote(str(st_f))} - | {comp_out_cmd} > {shlex.quote(str(clean_f))}",
                        ],
                        check=True,
                    )
                    st_d = json.loads(st_f.read_text(encoding="utf-8"))
                    total_raw_bp += int(st_d["raw_bp"])
                    total_kept_bp += int(st_d["kept_bp"])
                    total_chimeras += int(st_d["chimera_discarded"])
                    if int(st_d["kept_reads"]) > 0 and clean_f.is_file() and clean_f.stat().st_size > 0:
                        clean_lr.append(clean_f)

                if not clean_lr:
                    raise RuntimeError("Zero long reads survived Stage-1 minimum-length and SMRTbell filtering")

                ctg_out = run_contig_assembly(
                    clean_lr,
                    work / "contigs",
                    prefix=sample_name,
                    tech=tech,
                    mode=eff_mode,
                    genome_size_bp=genome_size_bp or pre_gsize,
                    hic_r1_files=hic_r1,
                    hic_r2_files=hic_r2,
                    pat_yak=pat_yak_path,
                    mat_yak=mat_yak_path,
                    threads=threads,
                )
                for cf in clean_lr:
                    cf.unlink(missing_ok=True)

            eff_gsize = int(genome_size_bp or pre_gsize or fasta_contiguity_stats(ctg_out["hap1_fa"])["total_bp"])
            comp_stats, comp_per_ctg1, comp_ft1 = _run_compleasm_if_available(
                ctg_out["hap1_fa"], compleasm_lineage, threads, work, genome_size_bp=eff_gsize
            )
            skip_purge, purge_reason = should_skip_purge_dups(
                float(comp_stats["D"]) if comp_stats and "D" in comp_stats else None
            )
            if not skip_purge and eff_mode in ("primary_alt", "haploid", "hic_diploid", "trio_diploid"):
                purged_fa = work / "contigs" / f"{sample_name}.hap1.purged.fa"
                purge_res = purge_redundant_haplotigs(ctg_out["hap1_fa"], purged_fa, threads=threads)
                if purge_res["purged_contigs"] > 0:
                    ctg_out["hap1_fa"] = purged_fa
                    comp_stats, comp_per_ctg1, comp_ft1 = _run_compleasm_if_available(
                        ctg_out["hap1_fa"], compleasm_lineage, threads, work, genome_size_bp=eff_gsize
                    )
                purge_reason = f"{purge_reason}->PURGED({purge_res['purged_contigs']}_ctgs,{purge_res['purged_bp']}_bp)"

            is_dip = "hap2_fa" in ctg_out
            comp_per_ctg2 = {}
            comp_ft2 = None
            if is_dip:
                _, comp_per_ctg2, comp_ft2 = _run_compleasm_if_available(
                    ctg_out["hap2_fa"], compleasm_lineage, threads, work, genome_size_bp=eff_gsize
                )

            # Stage 3: Wave-stopped Hi-C scaffolding (with scaffold-projected Pretext & scaffold-lifted contacts)
            plan = choose_hic_execution_plan(
                int(eff_gsize), is_diploid=is_dip, memory_max_gib=memory_max_gib, threads=threads, preferred_aligner=aligner
            )

            hap_results = {}
            for hkey, fa_key in [("hap1", "hap1_fa")] + ([("hap2", "hap2_fa")] if is_dip else []):
                hap_results[hkey] = _scaffold_one_haplotype_waves(
                    ctg_out[fa_key],
                    hic_r1 if (has_hic and hic_r1 and hic_r2) else [],
                    hic_r2 if (has_hic and hic_r1 and hic_r2) else [],
                    work / f"scaf_{hkey}",
                    f"{sample_name}_{hkey}",
                    aligner=plan.aligner,
                    yahs_enzymes=yahs_enz,
                    junction_motifs=junc_motifs,
                    genome_size_bp=int(eff_gsize),
                    threads=threads,
                    dedup_bits=plan.dedup_bits,
                    wave_pairs=wave_pairs,
                    rel_aun_tol=aun_stop_tol,
                    exhaustive=(budget == "exhaustive" or not has_hic),
                    asm_hic_bin=bins["asm_hic_core"],
                )

        # Stage 2: 4-signal decontamination & organelle routing (using scaffold-lifted contacts & Compleasm!)
        sketch_default = Path(__file__).resolve().parent / "assemblyloop" / "data" / "hallmark_microbial_organelle.syncmers.bin"
        decon_counts: dict[str, int] = {}
        final_hap_fastas: dict[str, Path] = {}
        zoom_summaries: dict[str, dict[str, int]] = {}
        org_collected = work / "all_organelles.fa"
        org_collected.write_text("")
        saved_pre_dir = state_root / "pretext"
        saved_pre_dir.mkdir(parents=True, exist_ok=True)

        for hkey, hres in hap_results.items():
            fa_key = "hap1_fa" if hkey == "hap1" else "hap2_fa"
            scaf_agp: Path = hres["scaffolds_agp"]

            # Persist component contigs + full pre-decon AGP in warm state for lossless curation & rescue
            state_ctg_fa = state_root / f"{hkey}_contigs.fa"
            shutil.copy2(ctg_out[fa_key], state_ctg_fa)
            shutil.copy2(scaf_agp, state_root / f"{hkey}_all.agp")

            # Lift Compleasm counts & lowQ.bed from contigs -> scaffolds
            ft_h = comp_ft1 if hkey == "hap1" else comp_ft2
            ctg_cnt_h = comp_per_ctg1 if hkey == "hap1" else comp_per_ctg2
            if ft_h and ft_h.is_file():
                scaf_compleasm = lift_compleasm_table_to_scaffolds(ft_h, scaf_agp)
            else:
                scaf_compleasm = lift_contig_counts_to_scaffolds(ctg_cnt_h, scaf_agp)

            lifted_lowq: Path | None = None
            raw_lowq = ctg_out.get(f"{hkey}_lowq_bed")
            if raw_lowq and raw_lowq.is_file():
                lifted_lowq = state_root / f"{hkey}_scaffolds.lowQ.bed"
                lift_contig_bed_to_scaffolds(raw_lowq, scaf_agp, lifted_lowq)

            nuc_fa = work / f"{hkey}_nuclear.fa"
            org_fa = work / f"{hkey}_organelle.fa"
            cob_fa = state_root / f"{hkey}_cobionts.fa"
            aud_tsv = state_root / ("decon_audit.tsv" if hkey == "hap1" else f"{hkey}_decon_audit.tsv")
            decs = run_sensor_and_partition_fasta(
                hres["scaffolds_fa"],
                nuc_fa,
                org_fa,
                cob_fa,
                aud_tsv,
                sketch_bin=sketch_default if sketch_default.is_file() else None,
                trans_macro_per_kb_map=hres["contacts_map"],
                compleasm_map=scaf_compleasm,
            )
            if hkey == "hap1":
                for d in decs:
                    decon_counts[d.verdict] = decon_counts.get(d.verdict, 0) + 1
            if org_fa.is_file() and org_fa.stat().st_size > 0 and org_collected.stat().st_size == 0:
                shutil.copy2(org_fa, org_collected)

            # Filter nuclear AGP to scaffolds retained in `nuc_fa` so AGP and nuclear FASTA match 1-to-1
            nuc_ids = {sid for sid, _, _ in read_fasta(nuc_fa)}
            nuc_agp = state_root / f"{hkey}.agp"
            write_agp_rows([r for r in parse_agp_rows(scaf_agp) if str(r["object"]) in nuc_ids], nuc_agp)

            # Stage 4: Optional UL-ONT / Reserve-HiFi Residual-Span BaitPrefilter Gap Closer (updates nuc_agp + state_ctg_fa)
            has_agp_gaps = any(r["part_type"] in ("N", "U") for r in parse_agp_rows(nuc_agp))
            zoom_inputs = list(ul_reads or []) or ([str(p) for p in lr_list] if (keep_frac < 1.0 and has_agp_gaps) else [])
            if zoom_inputs:
                zoomed_fa = work / f"{hkey}_zoomed.fa"
                zoom_summaries[hkey] = close_gaps_with_long_reads(
                    nuc_fa,
                    zoom_inputs,
                    zoomed_fa,
                    agp_path=nuc_agp,
                    out_agp=nuc_agp,
                    contigs_fasta_append=state_ctg_fa,
                    lowq_bed=lifted_lowq,
                    read_preset="map-ont" if (ul_reads or tech == "ont") else "map-hifi",
                    threads=threads,
                    store=store if hkey == "hap1" else None,
                    assembly_label=hkey,
                )
                final_hap_fastas[hkey] = zoomed_fa
            else:
                extract_residual_targets(
                    nuc_fa,
                    agp_path=nuc_agp,
                    lowq_bed=lifted_lowq,
                    store=store if hkey == "hap1" else None,
                    assembly_label=hkey,
                )
                zoom_summaries[hkey] = {"n_gaps_total": 0, "n_baited_reads": 0, "n_gaps_closed": 0, "filled_bp": 0}
                final_hap_fastas[hkey] = nuc_fa

            shutil.copy2(final_hap_fastas[hkey], state_root / f"{hkey}_nuclear.fa")
            if hres["pretext_file"] is not None and Path(hres["pretext_file"]).is_file():
                shutil.copy2(hres["pretext_file"], pre_dir / f"{hkey}.pretext")
                shutil.copy2(hres["pretext_file"], saved_pre_dir / f"{hkey}.pretext")

        # Populate the 7 hybrid outputs
        shutil.copy2(final_hap_fastas["hap1"], out_primary)
        if is_dip and "hap2" in final_hap_fastas:
            shutil.copy2(final_hap_fastas["hap1"], hap_dir / "hap1.fasta")
            shutil.copy2(final_hap_fastas["hap2"], hap_dir / "hap2.fasta")
        else:
            shutil.copy2(final_hap_fastas["hap1"], hap_dir / "primary.fasta")

        shutil.copy2(org_collected, out_organelle)
        shutil.copy2(org_collected, state_root / "organelle.fa")
        if out_cobionts:
            out_cob_p = Path(out_cobionts)
            out_cob_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_cob_p, "w", encoding="utf-8") as fcob:
                for csrc in (state_root / "hap1_cobionts.fa", state_root / "hap2_cobionts.fa"):
                    if csrc.is_file():
                        fcob.write(csrc.read_text(encoding="utf-8"))

        prim_stats = fasta_contiguity_stats(out_primary, int(eff_gsize))
        hap2_stats = fasta_contiguity_stats(final_hap_fastas["hap2"], int(eff_gsize)) if "hap2" in final_hap_fastas else None
        calign_res, calign_svg = _maybe_run_ref_alignability(
            asm_fasta=out_primary,
            state_root=state_root,
            work_dir=work,
            sample_name=sample_name,
            threads=threads,
            ref_fasta=ref_fasta,
            ref_ncbi_accession=ref_ncbi_accession,
            ref_dbkey=ref_dbkey,
            ref_name=ref_name,
            ref_aligner=ref_aligner,
            out_chrom_align=out_chrom_align,
        )

        meta = {
            "engine": "assemblyloop",
            "version": "0.5.0",
            "sample_name": sample_name,
            "tech": tech,
            "effective_mode": eff_mode,
            "is_diploid": bool(is_dip and "hap2" in final_hap_fastas),
            "hic_preset": det_preset,
            "hic_plan": {"aligner": plan.aligner, "topology": plan.topology, "est_peak_ram_gib": plan.est_peak_ram_gib},
            "genome_size_bp": int(eff_gsize),
            "raw_long_bp": total_raw_bp,
            "kept_long_bp": total_kept_bp,
            "smrtbell_chimeras_discarded": total_chimeras,
            "keep_frac": keep_frac,
            "hifiasm_streaming": bool(used_hifiasm_streaming),
            "purge_skipped": skip_purge,
            "purge_gate": purge_reason,
            "stop_reason": hap_results["hap1"]["stop_reason"],
            "primary_agp": "hap1.agp",
            "primary_fasta_in_state": "hap1_nuclear.fa",
            "hap2_agp": "hap2.agp" if is_dip else None,
            "hap2_fasta_in_state": "hap2_nuclear.fa" if is_dip else None,
            "decon_audit": "decon_audit.tsv",
            "decon_counts": decon_counts,
            "primary_stats": prim_stats,
            "hap2_stats": hap2_stats,
            "hap1_waves": hap_results["hap1"]["waves"],
            "hap2_waves": hap_results["hap2"]["waves"] if "hap2" in hap_results else None,
            "compleasm": comp_stats,
            "zoom_summary": zoom_summaries["hap1"],
            "hap2_zoom_summary": zoom_summaries.get("hap2"),
            "chrom_alignability": calign_res,
            "wall_seconds": round(time.time() - t_start, 2),
        }
        write_json(state_root / STATE_META, meta)
        _write_summary_tsv(out_summary, meta)
        render_assemblyloop_report(out_report, meta, synteny_svg=calign_svg)
        if state_archive:
            pack_state(state_root, state_archive)
        return meta
    finally:
        if work_tmp is not None:
            work_tmp.cleanup()


def _write_summary_tsv(out_tsv: str | Path, meta: dict[str, Any]) -> Path:
    p = Path(out_tsv)
    p.parent.mkdir(parents=True, exist_ok=True)
    prim = meta["primary_stats"]
    decon = meta.get("decon_counts") or {}
    rows = [
        ("sample_name", meta.get("sample_name", "assembly")),
        ("effective_mode", meta["effective_mode"]),
        ("tech", meta["tech"]),
        ("hic_preset", meta["hic_preset"]),
        ("stop_reason", meta["stop_reason"]),
        ("purge_gate", meta["purge_gate"]),
        ("primary_scaffolds", prim["n_seqs"]),
        ("primary_total_bp", prim["total_bp"]),
        ("primary_n50_bp", prim["n50"]),
        ("primary_ng50_bp", prim["ng50"]),
        ("primary_aun_bp", prim["aun"]),
        ("primary_l50", prim["l50"]),
        ("primary_max_bp", prim["max_bp"]),
        ("primary_gaps", prim["n_gaps"]),
        ("smrtbell_chimeras_discarded", meta.get("smrtbell_chimeras_discarded", 0)),
        ("decon_host_rescued", decon.get("HOST_RESCUED", 0)),
        ("decon_confirmed_cobionts", decon.get("CONFIRMED_COBIONT", 0)),
        ("decon_organelles", decon.get("ORGANELLE_MITO", 0) + decon.get("ORGANELLE_PLASTID", 0)),
        ("wall_seconds", meta["wall_seconds"]),
    ]
    if meta.get("hap2_stats"):
        h2 = meta["hap2_stats"]
        rows.extend([
            ("hap2_scaffolds", h2["n_seqs"]),
            ("hap2_total_bp", h2["total_bp"]),
            ("hap2_n50_bp", h2["n50"]),
            ("hap2_aun_bp", h2["aun"]),
        ])
    calign = meta.get("chrom_alignability")
    if calign:
        tiers = calign.get("tier_counts") or {}
        rows.extend([
            ("ref_aligner_used", calign["aligner_used"]),
            ("ref_aligned_bp", calign["ref_aligned_bp"]),
            ("ref_aligned_pct", calign["ref_aligned_pct"]),
            ("asm_aligned_pct", calign["asm_aligned_pct"]),
            ("primary_nga50_bp", calign["nga50_bp"]),
            ("primary_nga90_bp", calign["nga90_bp"]),
            ("primary_lga50", calign["lga50"]),
            ("gap_compressed_identity_pct", calign["gap_compressed_identity_pct"]),
            ("blast_identity_pct", calign["blast_identity_pct"]),
            ("empirical_alignment_qv", calign["empirical_alignment_qv"]),
            ("scaffold_chr_purity_pct", calign["scaffold_chr_purity_pct"]),
            ("interchrom_chimera_count", calign["interchrom_chimera_count"]),
            ("chroms_1to1_complete", tiers.get("1to1_complete", 0)),
            ("chroms_chromosome_scale", tiers.get("chromosome_scale", 0)),
        ])
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["metric", "value"])
        for k, v in rows:
            w.writerow([k, v])
    return p
