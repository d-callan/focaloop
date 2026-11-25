"""Stage-3 Single-Stream Dual-Index Progressive Hi-C Scaffolding Loop (`D4` & `D5`).

Eliminates intermediate BAMs (`0 B` disk), Python `pairtools` bottlenecks, and
homozygous `MAPQ=0` diploid index collapse by keeping `Hap1` and `Hap2` indexes
separate while teeing `25M`-pair waves into `asm_hic_core` + `YaHS`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class HicExecutionPlan:
    aligner: str               # "bwa_mem2_5sp" | "strobealign_sp"
    topology: str              # "single_haploid" | "dual_concurrent" | "sequential_diploid"
    est_peak_ram_gib: float
    threads_per_index: int
    dedup_bits: int


@dataclass
class WaveMetrics:
    wave: int
    input_pairs_cum: int
    dedup_pa5_pairs_cum: int
    n_scaffolds: int
    total_bp: int
    n50: int
    ng50: int
    aun: float
    l50: int
    max_bp: int
    n_gaps: int
    rel_delta_aun: float | None
    converged: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def choose_hic_execution_plan(
    genome_size_bp: int,
    *,
    is_diploid: bool,
    memory_max_gib: float = 220.0,
    threads: int = 32,
    preferred_aligner: str = "auto",
) -> HicExecutionPlan:
    """Select RAM-safe aligner + dual-concurrent vs. sequential diploid topology (`<= memory_max_gib`)."""
    g_gib = max(0.05, genome_size_bp / float(1024**3))
    # Empirical index + buffer footprints:
    #   bwa-mem2: ~28x haploid genome size + ~4 GiB worker buffers
    #   strobealign (-r 145): ~5.5x haploid genome size + ~3 GiB worker buffers
    #   asm_hic_core dedup table (2^28 * 8 B): 2.0 GiB per haplotype
    bwa_one = 28.0 * g_gib + 6.0
    strobe_one = 5.5 * g_gib + 5.0
    dedup_bits = 28 if genome_size_bp >= 400_000_000 else 26

    headroom_cap = memory_max_gib * 0.85  # Keep >=15% safety margin below MemoryMax

    if not is_diploid:
        if preferred_aligner in ("auto", "bwa_mem2_5sp") and bwa_one <= headroom_cap:
            return HicExecutionPlan("bwa_mem2_5sp", "single_haploid", round(bwa_one, 2), max(1, threads), dedup_bits)
        return HicExecutionPlan("strobealign_sp", "single_haploid", round(strobe_one, 2), max(1, threads), dedup_bits)

    # Diploid: prefer dual_concurrent (single-stream tee -> zero double I/O) when 2 indexes fit safely
    if preferred_aligner in ("auto", "bwa_mem2_5sp") and (2.0 * bwa_one) <= headroom_cap:
        return HicExecutionPlan(
            "bwa_mem2_5sp", "dual_concurrent", round(2.0 * bwa_one, 2), max(1, threads // 2), dedup_bits
        )
    if preferred_aligner == "strobealign_sp" and (2.0 * strobe_one) <= headroom_cap:
        return HicExecutionPlan(
            "strobealign_sp", "dual_concurrent", round(2.0 * strobe_one, 2), max(1, threads // 2), dedup_bits
        )
    if preferred_aligner in ("auto", "bwa_mem2_5sp") and bwa_one <= headroom_cap:
        return HicExecutionPlan(
            "bwa_mem2_5sp", "sequential_diploid", round(bwa_one, 2), max(1, threads), dedup_bits
        )
    if (2.0 * strobe_one) <= headroom_cap:
        return HicExecutionPlan(
            "strobealign_sp", "dual_concurrent", round(2.0 * strobe_one, 2), max(1, threads // 2), dedup_bits
        )
    return HicExecutionPlan(
        "strobealign_sp", "sequential_diploid", round(strobe_one, 2), max(1, threads), dedup_bits
    )


def parse_agp_metrics(agp_path: str | Path, genome_size_bp: int) -> dict[str, Any]:
    """Compute `n_scaffolds`, `total_bp`, `n50`, `ng50`, `aun`, `l50`, `max_bp`, and `n_gaps` from an AGP file."""
    scaf_lens: dict[str, int] = {}
    n_gaps = 0
    for ln in Path(agp_path).read_text(encoding="utf-8").splitlines():
        if not ln or ln.startswith("#"):
            continue
        p = ln.split("\t")
        if len(p) < 5:
            continue
        end = int(p[2])
        if end > scaf_lens.get(p[0], 0):
            scaf_lens[p[0]] = end
        if p[4] in ("N", "U"):
            n_gaps += 1

    lens = sorted(scaf_lens.values(), reverse=True)
    tot = sum(lens)
    if not lens or tot == 0:
        return {
            "n_scaffolds": 0, "total_bp": 0, "n50": 0, "ng50": 0,
            "aun": 0.0, "l50": 0, "max_bp": 0, "n_gaps": 0,
        }
    acc = 0
    n50 = 0
    l50 = 0
    for idx, length in enumerate(lens, 1):
        acc += length
        if acc >= tot / 2.0 and n50 == 0:
            n50 = length
            l50 = idx
    acc_g = 0
    ng50 = 0
    denom_g = genome_size_bp if genome_size_bp > 0 else tot
    for length in lens:
        acc_g += length
        if acc_g >= denom_g / 2.0:
            ng50 = length
            break
    aun = sum(length * length for length in lens) / float(tot)
    return {
        "n_scaffolds": len(lens),
        "total_bp": tot,
        "n50": n50,
        "ng50": ng50,
        "aun": round(aun, 2),
        "l50": l50,
        "max_bp": lens[0],
        "n_gaps": n_gaps,
    }


class WaveStopController:
    """Evaluates `|ΔauN|/auN < rel_aun_tol` + stable `L50` across `consec_waves` consecutive Hi-C waves."""

    def __init__(
        self,
        *,
        rel_aun_tol: float = 0.002,
        consec_waves: int = 2,
        min_waves: int = 3,
        exhaustive: bool = False,
    ) -> None:
        self.rel_aun_tol = rel_aun_tol
        self.consec_waves = consec_waves
        self.min_waves = min_waves
        self.exhaustive = exhaustive
        self.history: list[WaveMetrics] = []
        self._streak = 0

    def record_wave(
        self,
        wave: int,
        input_pairs_cum: int,
        dedup_pa5_pairs_cum: int,
        agp_metrics: dict[str, Any],
    ) -> WaveMetrics:
        aun = float(agp_metrics["aun"])
        l50 = int(agp_metrics["l50"])
        rel_delta: float | None = None
        if self.history:
            prev = self.history[-1]
            if prev.aun > 0:
                rel_delta = abs(aun - prev.aun) / prev.aun
                if rel_delta < self.rel_aun_tol and l50 == prev.l50:
                    self._streak += 1
                else:
                    self._streak = 0
        converged = (not self.exhaustive) and (wave >= self.min_waves) and (self._streak >= self.consec_waves)
        wm = WaveMetrics(
            wave=wave,
            input_pairs_cum=input_pairs_cum,
            dedup_pa5_pairs_cum=dedup_pa5_pairs_cum,
            n_scaffolds=int(agp_metrics["n_scaffolds"]),
            total_bp=int(agp_metrics["total_bp"]),
            n50=int(agp_metrics["n50"]),
            ng50=int(agp_metrics["ng50"]),
            aun=aun,
            l50=l50,
            max_bp=int(agp_metrics["max_bp"]),
            n_gaps=int(agp_metrics["n_gaps"]),
            rel_delta_aun=round(rel_delta, 6) if rel_delta is not None else None,
            converged=converged,
        )
        self.history.append(wm)
        return wm
