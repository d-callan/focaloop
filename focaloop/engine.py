"""`focaloop run`: stream blocks, map with the tournament winner, condition, gate, persist."""

from __future__ import annotations

import json
import os
import shutil
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import yaml

from .archive import pack_state
from .blueprint import Blueprint, regime_settings
from .conditioner import EqClass, backward_condition, solve_em
from .hooks import HolobiontLocusRegistry, coalesce_residual_spans, is_holdout_block, partition_biological_holdout
from .kernels import KmerIndex, TargetRec, build_kernels, revcomp
from .state import EXTERNAL_PRIORS_SCHEMA, FocaloopStateStore
from .stats import contrast_table
from .stop_gate import StopGate, check_design
from .streamer import ACC_RE, ByteSource, FastqBlock, FastqBlockReader, open_source, read_fasta
from .tournament import run_tournament
from .variants import ALLELE_COUNTS_SCHEMA, AlleleProbes, load_sites, variant_table

EXIT_OK = 0
EXIT_ERROR = 2
EXIT_TRAP = 3
STATE_META = "focaloop_state.json"


class TrapAbort(Exception):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _resolve_reads_ref(raw: str, base: Path) -> str:
    """Resolve relative file paths against ``base`` even when filenames start with SRR/ERR/DRR.

    Only a bare INSDC accession (matching ``ACC_RE`` with no path separator, no file extension,
    and no matching file in ``base``) stays unresolved for remote streaming.
    """
    s = str(raw).strip()
    if s.startswith(("http://", "https://", "ftp://")):
        return s
    p = Path(s)
    if p.is_absolute():
        return str(p)
    cand = base / p
    if cand.exists():
        return str(cand)
    if "/" not in s and "\\" not in s and "." not in s and ACC_RE.match(s):
        return s
    return str(cand)


@dataclass
class RunSpec:
    targets: Path
    samples: list[dict[str, Any]]
    contrast: tuple[str, str] | None
    priors: Path | None = None
    sites: Path | None = None
    base: Path = Path(".")
    enable_bio_holdout: bool = False

    def __post_init__(self) -> None:
        seen_samples: set[str] = set()
        seen_runs: set[str] = set()
        for s in self.samples:
            sid = str(s["sample"]).strip()
            if not sid:
                raise ValueError("sample name in RunSpec cannot be empty")
            rid = str(s.get("run_id") or sid).strip()
            s["run_id"] = rid
            if sid in seen_samples:
                raise ValueError(f"duplicate sample {sid!r} in RunSpec")
            if rid in seen_runs:
                raise ValueError(f"duplicate run_id {rid!r} across samples in RunSpec")
            seen_samples.add(sid)
            seen_runs.add(rid)

    @classmethod
    def load(cls, path: str | Path) -> "RunSpec":
        p = Path(path)
        doc = yaml.safe_load(p.read_text(encoding="utf-8"))
        base = p.parent

        def rel(x: str | None) -> Path | None:
            if not x:
                return None
            q = Path(x)
            return q if q.is_absolute() else base / q

        samples = []
        for s in doc["samples"]:
            s = dict(s)
            s.setdefault("run_id", s["sample"])
            s.setdefault("batch", "")
            s["reads"] = _resolve_reads_ref(str(s["reads"]), base)
            samples.append(s)
        c = doc.get("contrast")
        return cls(
            rel(doc["targets"]),
            samples,
            tuple(c) if c else None,
            rel(doc.get("priors")),
            rel(doc.get("variant_sites")),
            base,
            enable_bio_holdout=bool(doc.get("enable_bio_holdout", False)),
        )

    @classmethod
    def from_sheet(
        cls,
        targets: str | Path,
        sheet: str | Path,
        reads: list[str],
        contrast: tuple[str, str] | None,
        priors: str | Path | None = None,
        sites: str | Path | None = None,
        read_ids: list[str] | None = None,
    ) -> "RunSpec":
        df = pd.read_csv(sheet, sep="\t", dtype=str).fillna("")
        if len(df) != len(reads):
            raise ValueError(f"sample sheet has {len(df)} rows but {len(reads)} read files were given")
        if read_ids:
            if len(read_ids) != len(reads):
                raise ValueError("--read-ids must have one id per --reads entry")
            by_id = {_strip_ext(i): r for i, r in zip(read_ids, reads)}
            missing = [s_ for s_ in df["sample"] if s_ not in by_id]
            if missing:
                raise ValueError(f"no reads for sample(s) {missing}, available read ids: {sorted(by_id)}")
            reads = [by_id[s_] for s_ in df["sample"]]
        samples = []
        for row, r in zip(df.to_dict("records"), reads):
            row = {k: v for k, v in row.items() if k != "reads"}
            row.setdefault("run_id", row["sample"])
            if not row["run_id"]:
                row["run_id"] = row["sample"]
            row.setdefault("batch", "")
            row["reads"] = r
            samples.append(row)
        return cls(
            Path(targets),
            samples,
            contrast,
            Path(priors) if priors else None,
            Path(sites) if sites else None,
        )


def _strip_ext(name: str) -> str:
    for ext in (".fastq.gz", ".fq.gz", ".fastqsanger.gz", ".fastq", ".fq", ".fastqsanger", ".gz"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


class _PairedFastqBlockReader:
    """Synchronized paired-end block reader joining mate 1 and reverse-complemented mate 2 into 1 fragment."""

    def __init__(
        self,
        src1: ByteSource,
        src2: ByteSource,
        run_id: str,
        block_bytes: int,
        holdout_fraction: float,
        salt: str = "focaloop-v1",
    ) -> None:
        half = max(1024, int(block_bytes) // 2)
        self.r1 = FastqBlockReader(src1, run_id, half, holdout_fraction=0.0, salt=salt)
        self.r2 = FastqBlockReader(src2, run_id, half, holdout_fraction=0.0, salt=salt)
        self.run_id = run_id
        self.holdout_fraction = holdout_fraction
        self.salt = salt
        self.block_index = 0
        self._buf1: list[tuple[str, str]] = []
        self._buf2: list[tuple[str, str]] = []

    @property
    def tier(self) -> str:
        return self.r1.tier

    @property
    def consumed_bytes(self) -> int:
        return self.r1.consumed_bytes + self.r2.consumed_bytes

    @property
    def total_bytes(self) -> int:
        return self.r1.total_bytes + self.r2.total_bytes

    @property
    def estimated_total_bytes(self) -> int | None:
        e1 = self.r1.estimated_total_bytes
        e2 = self.r2.estimated_total_bytes
        if e1 is None or e2 is None:
            return None
        return e1 + e2

    @property
    def exhausted(self) -> bool:
        return self.r1.exhausted and self.r2.exhausted and not (self._buf1 and self._buf2)

    def next_block(self) -> FastqBlock | None:
        if self.exhausted:
            return None
        start_b = self.consumed_bytes
        if not self.r1.exhausted:
            b1 = self.r1.next_block()
            if b1 is not None:
                self._buf1.extend(zip(b1.names, b1.reads))
        if not self.r2.exhausted:
            b2 = self.r2.next_block()
            if b2 is not None:
                self._buf2.extend(zip(b2.names, b2.reads))
        n_pair = min(len(self._buf1), len(self._buf2))
        if n_pair == 0 and self.r1.exhausted and self.r2.exhausted:
            # Flush any trailing unmatched reads if archive was truncated cleanly
            rem = self._buf1 + self._buf2
            self._buf1.clear()
            self._buf2.clear()
            idx = self.block_index
            self.block_index += 1
            part = "holdout" if is_holdout_block(self.run_id, idx, self.holdout_fraction, self.salt) else "discovery"
            return FastqBlock(
                self.run_id,
                idx,
                part,
                start_b,
                self.consumed_bytes,
                [s for _, s in rem],
                [nm for nm, _ in rem],
            )
        p1 = self._buf1[:n_pair]
        p2 = self._buf2[:n_pair]
        self._buf1 = self._buf1[n_pair:]
        self._buf2 = self._buf2[n_pair:]
        reads = [f"{s1}N{revcomp(s2)}" for (_, s1), (_, s2) in zip(p1, p2)]
        names = [nm1 for (nm1, _) in p1]
        idx = self.block_index
        self.block_index += 1
        part = "holdout" if is_holdout_block(self.run_id, idx, self.holdout_fraction, self.salt) else "discovery"
        return FastqBlock(self.run_id, idx, part, start_b, self.consumed_bytes, reads, names)


@dataclass
class SampleAcc:
    unique: dict[str, dict[int, list[float]]] = field(default_factory=lambda: {"discovery": {}, "holdout": {}})
    eq: dict[str, dict[tuple, float]] = field(default_factory=lambda: {"discovery": {}, "holdout": {}})
    alleles: dict[str, np.ndarray] = field(default_factory=dict)
    residual: list[tuple[int, int, str]] = field(default_factory=list)
    total: int = 0
    mapped: int = 0
    decoy: int = 0
    # discovery-only counters: the only read counts any runtime branch or trap may look at
    disc_total: int = 0
    disc_mapped: int = 0
    disc_decoy: int = 0


def load_targets(path: Path) -> list[TargetRec]:
    out = []
    for tid, seq, attrs in read_fasta(path):
        out.append(
            TargetRec(
                tid,
                seq,
                attrs.get("group", tid),
                attrs.get("assembly", "primary"),
                attrs.get("kind", "transcript"),
                attrs.get("kingdom", "host"),
            )
        )
    return out


def load_priors(path: Path | None) -> pa.Table | None:
    if path is None:
        return None
    df = pd.read_csv(path, sep="\t")
    for col, default in (
        ("group_id", ""),
        ("sample", "*"),
        ("modality", "wgs_copy_number"),
        ("confidence", 1.0),
        ("source_uri", str(path.name)),
    ):
        if col not in df:
            df[col] = default
    return pa.Table.from_pandas(df[EXTERNAL_PRIORS_SCHEMA.names], schema=EXTERNAL_PRIORS_SCHEMA, preserve_index=False)


class FocaloopRun:
    def __init__(
        self,
        bp: Blueprint,
        spec: RunSpec,
        state_dir: str | Path,
        out_table: str | Path,
        out_telemetry: str | Path,
        state_archive: str | Path | None = None,
        max_bytes: int | None = None,
        log=None,
        enable_bio_holdout: bool | None = None,
    ) -> None:
        self.bp = bp
        self.spec = spec
        self.state_dir = Path(state_dir)
        self.out_table = Path(out_table)
        self.out_telemetry = Path(out_telemetry)
        self.state_archive = Path(state_archive) if state_archive else None
        self.max_bytes = max_bytes
        self.log = log or (lambda *_: None)
        self._enable_bio_holdout: bool = bool(
            spec.enable_bio_holdout if enable_bio_holdout is None else enable_bio_holdout
        )
        self._holdout_kind: str = "technical_split"
        self._discovery_samples: set[str] = set()
        self._holdout_samples: set[str] = set()
        self.telemetry: dict[str, Any] = {
            "tool": "focaloop",
            "command": "run",
            "blueprint_id": bp.id,
            "blueprint_version": bp.version,
            "modality": bp.modality,
            "container": bp.container,
            "status": "running",
            "trap_codes": [],
            "traps": [],
            "warnings": [],
            "iterations": [],
        }

    # -- traps ---------------------------------------------------------------
    def _trap(self, code: str, detail: str) -> None:
        trap = self.bp.trap(code)
        if code not in self.telemetry["trap_codes"]:
            self.telemetry["trap_codes"].append(code)
        self.telemetry["traps"].append({"code": code, "action": trap.action, "detail": detail})
        if trap.action == "abort":
            raise TrapAbort(code, detail)

    # -- main ----------------------------------------------------------------
    def execute(self) -> int:
        t0 = time.time()
        try:
            self._execute()
            stop_reason = str(self.telemetry.get("stop_reason") or "")
            converged = bool(self.telemetry.get("converged", True))
            if stop_reason == "byte_cap_unconverged":
                self.telemetry["status"] = "capped_unconverged"
            elif not converged:
                self.telemetry["status"] = "exhausted_unconverged"
            elif self.telemetry["trap_codes"]:
                self.telemetry["status"] = "ok_with_warnings"
            else:
                self.telemetry["status"] = "ok"
            code = EXIT_OK
        except TrapAbort as exc:
            self.telemetry["status"] = "trap"
            self.telemetry["abort_trap"] = exc.code
            if not self.out_table.exists():
                self.out_table.write_text("# focaloop aborted: " + exc.code + "\n", encoding="utf-8")
            code = EXIT_TRAP
        self.telemetry["wall_seconds"] = 0.0 if os.environ.get("FOCALOOP_FIXED_CLOCK") else round(time.time() - t0, 3)
        write_json(self.out_telemetry, self.telemetry)
        return code

    def _execute(self) -> None:
        bp, spec = self.bp, self.spec
        cfg = bp.stop_gate
        max_bytes = self.max_bytes if self.max_bytes is not None else cfg.max_bytes
        sample_cond = {s["sample"]: s["condition"] for s in spec.samples}
        contrast = spec.contrast
        if contrast is None:
            levels = sorted(set(sample_cond.values()))
            contrast = (levels[-1], levels[0]) if len(levels) >= 2 else None
        self.telemetry["contrast"] = list(contrast) if contrast else None

        problems = check_design(
            spec.samples,
            contrast if bp.modality == "expression" else None,
            warnings_out=self.telemetry["warnings"],
        )
        if problems:
            self._trap("CONFOUNDED_DESIGN", ", ".join(problems))

        # Biological holdout is opt-in (--enable-bio-holdout) and requires >=6 biological replicates per arm
        samples_by_grp: dict[str, list[str]] = {}
        sample_strata: dict[str, str] = {}
        for s in spec.samples:
            sid_s = str(s["sample"])
            samples_by_grp.setdefault(str(s["condition"]), []).append(sid_s)
            sample_strata[sid_s] = str(s.get("batch", "") or "")
        fallback_kind = "technical_split" if cfg.holdout_fraction > 0.0 else "non_inferential"
        if self._enable_bio_holdout:
            eff_bio_frac = max(0.34, float(cfg.holdout_fraction)) if cfg.holdout_fraction > 0.0 else 0.34
            disc_by_g, hold_by_g, holdout_kind = partition_biological_holdout(
                samples_by_grp,
                min_per_arm=6,
                holdout_fraction=eff_bio_frac,
                sample_strata=sample_strata,
            )
            if holdout_kind == "biological_sample":
                self._holdout_kind = "biological_sample"
                self._discovery_samples = {sid for v in disc_by_g.values() for sid in v}
                self._holdout_samples = {sid for v in hold_by_g.values() for sid in v}
            else:
                split_note = (
                    "with read-block technical_split reserved for follow-up concordance"
                    if fallback_kind == "technical_split"
                    else "with 100 percent of reads in primary discovery"
                )
                w_bio = (
                    "Biological holdout requested (--enable-bio-holdout) on a cohort with fewer than 6 biological "
                    f"replicates per condition arm, falling back to {fallback_kind} ({split_note}) so all biological "
                    "samples remain in primary discovery."
                )
                warnings.warn(w_bio, UserWarning, stacklevel=2)
                if w_bio not in self.telemetry["warnings"]:
                    self.telemetry["warnings"].append(w_bio)
                self._holdout_kind = fallback_kind
                self._discovery_samples = {str(s["sample"]) for s in spec.samples}
                self._holdout_samples = set()
        else:
            self._holdout_kind = fallback_kind
            self._discovery_samples = {str(s["sample"]) for s in spec.samples}
            self._holdout_samples = set()
        self.telemetry["enable_bio_holdout"] = self._enable_bio_holdout
        self.telemetry["holdout_kind"] = self._holdout_kind
        self.telemetry["discovery_samples"] = sorted(self._discovery_samples)
        self.telemetry["holdout_samples"] = sorted(self._holdout_samples)

        store = FocaloopStateStore(self.state_dir)
        for name in list(store.dir.glob("*.parquet")):
            name.unlink()

        readers: dict[str, FastqBlockReader | _PairedFastqBlockReader] = {}
        is_paired_any = False
        eff_hf_by_sample: dict[str, float] = {}
        for s in spec.samples:
            sid = str(s["sample"])
            lay_hint = str(s.get("layout") or "auto")
            srcs = open_source(s["reads"], layout=lay_hint)
            if self._holdout_kind == "biological_sample":
                eff_hf = 1.0 if sid in self._holdout_samples else 0.0
            else:
                est_sz = srcs[0].estimated_total_bytes
                if cfg.holdout_fraction > 0.0 and est_sz is not None and est_sz >= 12 * max(1024, int(cfg.block_bytes)):
                    eff_hf = min(0.10, float(cfg.holdout_fraction))
                else:
                    eff_hf = float(cfg.holdout_fraction)
            eff_hf_by_sample[sid] = eff_hf
            if len(srcs) >= 2:
                is_paired_any = True
                readers[sid] = _PairedFastqBlockReader(srcs[0], srcs[1], s["run_id"], cfg.block_bytes, eff_hf)
            else:
                readers[sid] = FastqBlockReader(srcs[0], s["run_id"], cfg.block_bytes, eff_hf)
        self.telemetry["effective_holdout_fraction"] = eff_hf_by_sample
        self.telemetry["stream_tiers"] = {k_: r.tier for k_, r in readers.items()}

        targets = load_targets(spec.targets)
        facts = {
            "n_targets": len(targets),
            "n_assemblies": len({t.assembly_id for t in targets if not t.is_decoy}),
            "n_samples": len(spec.samples),
            "has_decoy": any(t.is_decoy for t in targets),
            "modality": bp.modality,
            "layout": "PE" if is_paired_any else "SE",
        }
        settings = regime_settings(bp, facts)
        self.telemetry["regime_facts"] = facts
        self.telemetry["regime_settings"] = settings
        k = int(settings.get("k", bp.kernel_pool.tournament.k))
        index = KmerIndex(targets, k=k)
        target_ids = [t.target_id for t in targets if not t.is_decoy]
        lengths = {t.target_id: t.length for t in targets}
        group_of = {t.target_id: t.group_id for t in targets}

        probes = None
        if bp.modality == "variants" and spec.sites is not None:
            probes = AlleleProbes(load_sites(spec.sites), {t.target_id: t.seq for t in targets}, k=k)

        # ---- tournament on the first real reads (blocks are kept, not re-read) ----
        tcfg = bp.kernel_pool.tournament
        pending: dict[str, list[FastqBlock]] = {k_: [] for k_ in readers}
        real: list[str] = []
        run_parts = self.inference_partitions()
        while len(real) < tcfg.real_reads:
            progressed = False
            for name, rd in readers.items():
                if rd.exhausted or sum(r.consumed_bytes for r in readers.values()) >= max_bytes:
                    continue
                b = rd.next_block()
                if b is not None:
                    pending[name].append(b)
                    if b.partition in run_parts:  # holdout reads never pick the kernel
                        real.extend(b.reads)
                    progressed = True
            if not progressed:
                break
        kernels = build_kernels(bp.kernel_pool.kernels, index)
        result = run_tournament(
            kernels,
            index,
            real,
            n_real=tcfg.real_reads,
            n_per_regime=tcfg.synthetic_per_regime,
            seed=tcfg.seed,
            tie_symmetry_min=bp.trap("TIE_SYMMETRY_FAIL").threshold or tcfg.tie_symmetry_min,
        )
        self.telemetry["tournament"] = result.as_dict()
        skipped = [k_.name for k_ in kernels if not k_.available()]
        if skipped:
            self.telemetry["warnings"].append(f"kernels unavailable in this environment: {skipped}")
        if not result.board:
            raise RuntimeError("no available kernel in kernel_pool")
        if result.winner is None:
            worst = min((s.mate_tie_symmetry for s in result.board), default=float("nan"))
            self._trap(
                "TIE_SYMMETRY_FAIL",
                f"every kernel failed the tournament gates (min symmetry {worst:.3f} < {result.tie_symmetry_min})",
            )
            winner_name = result.board[0].kernel
        else:
            winner_name = result.winner
        kernel = next(k_ for k_ in kernels if k_.name == winner_name)
        self.telemetry["kernel"] = winner_name

        # ---- streaming iterations ----
        accs = {s["sample"]: SampleAcc() for s in spec.samples}
        gate = StopGate(cfg.__class__(**{**cfg.__dict__, "max_bytes": max_bytes}))
        tel_rows: list[dict] = []
        iteration = 0
        map_trap = bp.trap("LOW_MAP_RATE")
        map_thr = map_trap.threshold if map_trap.threshold is not None else 0.3
        map_checked = False
        map_rate = float("nan")
        decision = None
        while True:
            iteration += 1
            t_it = time.time()
            for name, rd in readers.items():
                block = pending[name].pop(0) if pending[name] else None
                if block is None and not rd.exhausted and sum(r.consumed_bytes for r in readers.values()) < max_bytes:
                    block = rd.next_block()
                if block is not None:
                    self._ingest(accs[name], block, kernel, index, probes)
            cum = sum(r.consumed_bytes for r in readers.values())
            exhausted = all(r.exhausted for r in readers.values()) or cum >= max_bytes
            exhausted = exhausted and not any(pending.values())
            per_sample = self._per_sample_frame(accs, target_ids, group_of, index, lengths)
            decision = gate.evaluate(per_sample, sample_cond, iteration, cum, exhausted)
            tot = sum(a.total for a in accs.values())
            mapped = sum(a.mapped for a in accs.values())  # pooled counts: telemetry only
            # LOW_MAP_RATE reads discovery counters only (holdout is write-only during `run`)
            d_tot = sum(a.disc_total for a in accs.values())
            d_den = d_tot - sum(a.disc_decoy for a in accs.values())
            if d_den > 0:
                map_rate = sum(a.disc_mapped for a in accs.values()) / d_den
            m = decision.metrics
            est_totals = [r.estimated_total_bytes for r in readers.values()]
            if all(et is not None and et > 0 for et in est_totals):
                pct_arch = min(100.0, 100.0 * cum / max(1, sum(int(et) for et in est_totals if et is not None)))
            else:
                pct_arch = float("nan")
            tel_rows.append(
                {
                    "iteration": iteration,
                    "modality": bp.modality,
                    "stage": f"stream:{winner_name}",
                    "cum_bytes": cum,
                    "pct_archive": _finite(pct_arch),
                    "total_reads": tot,
                    "mapped_reads": mapped,
                    "n_active_targets": m.n_active_targets,
                    "median_abs_delta_estimate": _finite(m.median_abs_delta_estimate),
                    "median_tech_var_fraction": _finite(m.median_tech_var_fraction),
                    "wall_seconds": 0.0 if os.environ.get("FOCALOOP_FIXED_CLOCK") else time.time() - t_it,
                    "stop_reason": decision.reason,
                }
            )
            self.telemetry["iterations"].append(
                {
                    **tel_rows[-1],
                    "map_rate": map_rate,
                    "median_posterior_precision": m.median_posterior_precision,
                }
            )
            if d_den > 0 and (not map_checked or decision.stop):
                map_checked = True
                if map_rate < map_thr:
                    self._persist(store, accs, tel_rows, targets, sample_cond, contrast, probes, index, readers)
                    self._trap(
                        "LOW_MAP_RATE",
                        f"discovery map rate {map_rate:.3f} < {map_thr} after {d_tot} discovery reads",
                    )
            if decision.stop:
                break
        for code in decision.traps:
            self._trap(code, f"stopped at {decision.metrics} after {tel_rows[-1]['cum_bytes']} bytes")
        self.telemetry["stop_reason"] = decision.reason
        self.telemetry["converged"] = decision.converged
        self.telemetry["consumed_bytes"] = {k_: r.consumed_bytes for k_, r in readers.items()}
        self.telemetry["total_consumed_bytes"] = sum(r.consumed_bytes for r in readers.values())
        self.telemetry["map_rate"] = map_rate
        self.telemetry["map_rate_partitions"] = ["discovery"]
        self._persist(store, accs, tel_rows, targets, sample_cond, contrast, probes, index, readers)
        self._write_table(store, sample_cond, contrast, lengths, probes)
        if self.state_archive:
            pack_state(self.state_dir, self.state_archive)
            self.telemetry["state_archive"] = str(self.state_archive)

    # -- per-block work --------------------------------------------------------
    def _ingest(self, acc: SampleAcc, block: FastqBlock, kernel, index: KmerIndex, probes) -> None:
        res = kernel.map_reads(block.reads)
        part = block.partition
        disc = part == "discovery"
        acc.total += len(block.reads)
        acc.disc_total += len(block.reads) if disc else 0
        for seq, cand, dec in zip(block.reads, res.candidates, res.decoy):
            if dec:
                acc.decoy += 1
                acc.disc_decoy += disc
                continue
            if cand is None:
                acc.residual.append((block.byte_start, block.byte_end, seq))
                continue
            acc.mapped += 1
            acc.disc_mapped += disc
            ts, lls, fs = cand
            if len(ts) == 1:
                u = acc.unique[part].setdefault(ts[0], [0.0, 0.0])
                u[0 if fs[0] else 1] += 1
            else:
                key = (tuple(index.ids[t] for t in ts), tuple(round(x, 3) for x in lls), fs)
                acc.eq[part][key] = acc.eq[part].get(key, 0.0) + 1
        if probes is not None:
            cnt = probes.count([r for r, d in zip(block.reads, res.decoy) if not d])
            acc.alleles[part] = acc.alleles.get(part, np.zeros_like(cnt)) + cnt

    def inference_partitions(self) -> tuple[str, ...]:
        """Partitions that runtime decisions (tournament, LOW_MAP_RATE, stop gate, primary table) may read.

        With a reusable holdout (``holdout_kind == 'biological_sample'`` or ``holdout_fraction > 0``) only
        ``discovery`` is used, so the holdout is write-only during `focaloop run` and conditionally independent
        of every adaptive choice until `focaloop query` (Dwork et al. 2015). Without a holdout every block is
        ``discovery`` anyway.
        """
        if getattr(self, "_holdout_kind", "technical_split") == "biological_sample" or self.bp.stop_gate.holdout_fraction > 0:
            return ("discovery",)
        return ("discovery", "holdout")

    def _per_sample_frame(
        self,
        accs: dict[str, SampleAcc],
        target_ids: list[str],
        group_of: dict[str, str],
        index: KmerIndex,
        lengths: dict[str, int] | None = None,
    ) -> pd.DataFrame:
        rows = []
        parts = self.inference_partitions()
        self.telemetry["gate_partitions"] = list(parts)
        eff_max_iter = 0 if self.bp.conditioner.method == "none" else min(100, self.bp.conditioner.max_iter)
        for s, acc in accs.items():
            if self._holdout_kind == "biological_sample" and s in self._holdout_samples and parts == ("discovery",):
                continue
            eff = {t: 0.0 for t in target_ids}
            var = {t: 0.0 for t in target_ids}
            for part in parts:
                uniq = {index.ids[t]: c[0] + c[1] for t, c in acc.unique[part].items()}
                classes = [EqClass(k[0], k[1], k[2], v) for k, v in acc.eq[part].items()]
                r = solve_em(
                    target_ids,
                    uniq,
                    classes,
                    None,
                    self.bp.conditioner.dirichlet_alpha,
                    eff_max_iter,
                    self.bp.conditioner.tol,
                    lengths=lengths,
                )
                for t in target_ids:
                    eff[t] += r.effective[t]
                    var[t] += r.variance[t]
            g_eff: dict[str, float] = {}
            g_var: dict[str, float] = {}
            for t in target_ids:
                g = group_of[t]
                g_eff[g] = g_eff.get(g, 0.0) + eff[t]
                g_var[g] = g_var.get(g, 0.0) + var[t]
            for g in g_eff:
                rows.append({"sample": s, "target_id": g, "effective_count": g_eff[g], "assignment_variance": g_var[g]})
        return pd.DataFrame(rows)

    # -- persistence -----------------------------------------------------------
    def _persist(self, store, accs, tel_rows, targets, sample_cond, contrast, probes, index, readers) -> None:
        run_of = {s["sample"]: s["run_id"] for s in self.spec.samples}
        target_ids = [t.target_id for t in targets if not t.is_decoy]
        tmap = {t.target_id: t for t in targets}
        acc_rows: dict[str, list] = {n: [] for n in pa.schema(_ACC_FIELDS).names}
        eq_rows: dict[str, list] = {n: [] for n in _EQ_NAMES}
        eq_id = 0
        for s, acc in accs.items():
            if self._holdout_kind == "biological_sample":
                s_parts = ("holdout",) if s in self._holdout_samples else ("discovery",)
            else:
                s_parts = ("discovery", "holdout")
            for part in s_parts:
                for t in target_ids:
                    u = acc.unique[part].get(index.pos[t], [0.0, 0.0])
                    rec = tmap[t]
                    for col, val in (
                        ("run_id", run_of[s]),
                        ("sample", s),
                        ("condition", sample_cond[s]),
                        ("partition", part),
                        ("target_id", t),
                        ("assembly_id", rec.assembly_id),
                        ("group_id", rec.group_id),
                        ("length_bp", rec.length),
                        ("unique_primary", u[0]),
                        ("unique_alt_or_antisense", u[1]),
                        ("effective_count", u[0] + u[1]),
                        ("assignment_variance", 0.0),
                    ):
                        acc_rows[col].append(val)
                for (ts, lls, fs), cnt in sorted(acc.eq[part].items()):
                    eq_id += 1
                    for col, val in (
                        ("run_id", run_of[s]),
                        ("partition", part),
                        ("eq_class_id", eq_id),
                        ("fragment_count", int(cnt)),
                        ("candidate_targets", list(ts)),
                        ("candidate_assemblies", [tmap[t].assembly_id for t in ts]),
                        ("candidate_orientations", list(fs)),
                        ("aln_loglik", list(lls)),
                        ("posterior_weights", [1.0 / len(ts)] * len(ts)),
                    ):
                        eq_rows[col].append(val)
        store.write("target_accumulators", pa.Table.from_pydict(acc_rows))
        store.write("ambiguous_eq", pa.Table.from_pydict(eq_rows, schema=_EQ_SCHEMA()))
        store.write(
            "iteration_telemetry",
            pa.Table.from_pylist(tel_rows) if tel_rows else pa.Table.from_pylist([], schema=_TEL_SCHEMA()),
        )
        reg = HolobiontLocusRegistry()
        for t in targets:
            kind = t.kind if t.kind in ("transcript", "gene_body", "cdbg_color", "vg_snarl", "plasmid_contig") else "gene_body"
            kingdom = t.kingdom if t.kingdom in ("host", "bacteria", "fungi", "virus", "protist", "archaea") else "host"
            reg.register(t.target_id, kind, t.group_id, t.assembly_id, kingdom, t.length, hgt_mobile_flag=t.kind == "plasmid_contig")
        reg.persist(store)
        if store.exists("residual_spans"):
            store.path("residual_spans").unlink()
        for s, acc in accs.items():
            if acc.residual:
                coalesce_residual_spans(run_of[s], readers[s].tier, acc.residual, store=store)
        priors = load_priors(self.spec.priors if self.bp.conditioner.external_priors else None)
        if priors is not None:
            store.write("external_priors", priors)
        if probes is not None:
            rows = []
            for s, acc in accs.items():
                for part, arr in acc.alleles.items():
                    for site, (r, a) in zip(probes.sites, arr):
                        rows.append(
                            {
                                "sample": s,
                                "partition": part,
                                "site_id": site.site_id,
                                "target_id": site.target_id,
                                "kind": site.kind,
                                "ref_reads": int(r),
                                "alt_reads": int(a),
                            }
                        )
            store.write("allele_counts", pa.Table.from_pylist(rows, schema=ALLELE_COUNTS_SCHEMA), schema=ALLELE_COUNTS_SCHEMA)
        cond_info = backward_condition(
            store,
            priors,
            self.bp.conditioner.dirichlet_alpha,
            self.bp.conditioner.max_iter,
            self.bp.conditioner.tol,
            method=self.bp.conditioner.method,
        )
        if cond_info.get("unconverged", 0) > 0:
            w_em = f"EM conditioner reached max_iter ({self.bp.conditioner.max_iter}) without full convergence on {cond_info['unconverged']} partition(s)"
            if w_em not in self.telemetry["warnings"]:
                self.telemetry["warnings"].append(w_em)
        if Path(self.spec.targets).suffix != ".gz":
            shutil.copyfile(self.spec.targets, store.dir / "targets.fa")
        else:
            shutil.copyfile(self.spec.targets, store.dir / "targets.fa.gz")
        meta = {
            "blueprint_id": self.bp.id,
            "blueprint_version": self.bp.version,
            "modality": self.bp.modality,
            "holdout_kind": self._holdout_kind,
            "discovery_samples": sorted(self._discovery_samples),
            "holdout_samples": sorted(self._holdout_samples),
            "samples": [
                {k: v for k, v in s.items() if k != "reads"} | {"reads": Path(str(s["reads"])).name}
                for s in self.spec.samples
            ],
            "contrast": list(contrast) if contrast else None,
            "stop_gate": self.bp.stop_gate.__dict__,
            "variants": self.bp.variants,
            "targets_file": "targets.fa" if Path(self.spec.targets).suffix != ".gz" else "targets.fa.gz",
            "consumed_bytes": {k_: r.consumed_bytes for k_, r in readers.items()},
        }
        write_json(store.dir / STATE_META, meta)

    def _write_table(self, store, sample_cond, contrast, lengths, probes) -> None:
        acc_all = store.read("target_accumulators").to_pandas()
        parts = self.inference_partitions()
        acc = acc_all[acc_all["partition"].isin(parts)]
        self.telemetry["table_partitions"] = list(parts)
        if self.bp.modality == "variants":
            v_parts = ("discovery", "holdout") if self._holdout_kind == "biological_sample" else parts
            self.telemetry["table_partitions"] = list(v_parts)
            acc_v = acc_all[acc_all["partition"].isin(v_parts)]
            eff = acc_v.groupby(["sample", "group_id"], as_index=False)["effective_count"].sum()
            glen = acc_all.groupby("group_id")["length_bp"].max().to_dict()
            alleles = (
                store.read("allele_counts").to_pandas()
                if store.exists("allele_counts")
                else pd.DataFrame(columns=ALLELE_COUNTS_SCHEMA.names)
            )
            alleles = alleles[alleles["partition"].isin(v_parts)]
            tbl = variant_table(alleles, eff, glen, self.bp.variants)
        else:
            sample_batch = {str(s["sample"]): str(s.get("batch", "") or "") for s in self.spec.samples}
            tbl = (
                contrast_table(
                    acc,
                    sample_cond,
                    contrast,
                    sample_batch=sample_batch,
                    warnings_out=self.telemetry["warnings"],
                )
                if contrast
                else pd.DataFrame()
            )
            if hasattr(tbl, "attrs") and "inference_status" in tbl.attrs:
                self.telemetry["inference_status"] = tbl.attrs["inference_status"]
        tbl.to_csv(self.out_table, sep="\t", index=False, float_format="%.6g")
        self.telemetry["table_rows"] = int(len(tbl))


_ACC_FIELDS = [
    ("run_id", pa.string()),
    ("sample", pa.string()),
    ("condition", pa.string()),
    ("partition", pa.string()),
    ("target_id", pa.string()),
    ("assembly_id", pa.string()),
    ("group_id", pa.string()),
    ("length_bp", pa.int32()),
    ("unique_primary", pa.float64()),
    ("unique_alt_or_antisense", pa.float64()),
    ("effective_count", pa.float64()),
    ("assignment_variance", pa.float64()),
]
_EQ_NAMES = [
    "run_id",
    "partition",
    "eq_class_id",
    "fragment_count",
    "candidate_targets",
    "candidate_assemblies",
    "candidate_orientations",
    "aln_loglik",
    "posterior_weights",
]


def _EQ_SCHEMA():
    from .state import AMBIGUOUS_EQ_SCHEMA

    return AMBIGUOUS_EQ_SCHEMA


def _TEL_SCHEMA():
    from .state import ITERATION_TELEMETRY_SCHEMA

    return ITERATION_TELEMETRY_SCHEMA


def _finite(x: float) -> float:
    return float(x) if np.isfinite(x) else -1.0


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_json(path: str | Path, obj: Any) -> Path:
    p = Path(path)
    p.write_text(
        json.dumps(_clean(obj), indent=2, sort_keys=True, default=_json_default, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return p
