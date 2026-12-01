"""Stage-0 (`Wave-0`) Sensor & Logan Fast-Path for `focaloop.assemblyloop`.

Responsibilities:
  1. Auto-detect Hi-C restriction ligation motifs (`GATC`, `GATC,GANTC`,
     `GATC,GANTC,CTNAG,TTAA`, `AAGCTT`, or enzyme-free `MNase`/`Omni-C`) from a
     read prefix with calibrated `>=3x` random-background thresholds so users
     never pass the wrong `-e` enzyme preset to `YaHS`.
  2. Sniff `1f8b` gzip magic bytes across all read files (supporting `.dat` Galaxy
     paths without `.gz` suffixes) and fail hard on corrupt archives.
  3. Estimate haploid genome size (`G_hat`), k-mer coverage peak, and diploid
     heterozygosity (`het_pct`) from a k-mer multiplicity histogram or Wave-0
     long-read sample.
  4. Build Trio parental `pat.yak` / `mat.yak` databases either from public Logan
     parental `.unitigs.fa.zst` (checking every accession individually) or from
     parental short-read FASTQs via 2-pass `yak count`.
  5. Compute the `--budget auto` uniform-hash `keep_frac` when total long-read
     bases exceed `target_cap_x * G_hat` (default `45.0x`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import gzip
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
from typing import Any, Sequence

from ..hooks import encode_canonical_kmers
from ..logan import logan_unitigs_url, probe_logan_runs


HIC_ENZYME_PRESETS: dict[str, dict[str, str]] = {
    "arima_v2": {
        "yahs_enzymes": "GATC,GANTC,CTNAG,TTAA",
        "junctions": (
            "GATCGATC,GANTCGANTC,GATCGANTC,GANTCGATC,GATCANTC,GANTGATC,"
            "CTNAGCTNAG,GATCCTNAG,CTNAGGATC,GATCTNAG,CTNAGATC,TTAATTAA"
        ),
    },
    "arima_v1": {
        "yahs_enzymes": "GATC,GANTC",
        "junctions": "GATCGATC,GANTCGANTC,GATCGANTC,GANTCGATC,GATCANTC,GANTGATC",
    },
    "dpnii_mboi": {
        "yahs_enzymes": "GATC",
        "junctions": "GATCGATC",
    },
    "hindiii": {
        "yahs_enzymes": "AAGCTT",
        "junctions": "AAGCTAGCTT",
    },
    "mnase_dnase": {
        "yahs_enzymes": "none",
        "junctions": "none",
    },
}


@dataclass
class Wave0Profile:
    genome_size_bp: int
    kmer_peak_hom: float
    kmer_peak_het: float
    estimated_het_pct: float
    profile_source: str
    hic_preset: str
    yahs_enzymes: str
    junction_motifs: str
    keep_frac: float
    logan_sample_runs: list[str]
    logan_paternal_runs: list[str]
    logan_maternal_runs: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_stream_only_input(path: str | Path) -> bool:
    """Return True when `path` is stdin (`-` / `/dev/stdin` / `/dev/fd/*`) or a non-regular FIFO/char stream."""
    raw = str(path).strip()
    if raw in ("-", "/dev/stdin") or raw.startswith("/dev/fd/"):
        return True
    p = Path(raw)
    return p.exists() and not p.is_file()


def is_gzip_file(path: str | Path) -> bool:
    """Return True when `path` begins with gzip `1f 8b` magic bytes (independent of filename suffix)."""
    if is_stream_only_input(path):
        return False
    p = Path(path)
    if not p.is_file():
        return False
    with open(p, "rb") as fh:
        return fh.read(2) == b"\x1f\x8b"


def build_magic_stream_shell_cmd(files: Sequence[str | Path], *, threads: int = 4) -> str:
    """Build a fail-closed bash command streaming plain, `1f8b` gzip-compressed, or FIFO/stdin inputs in order."""
    n_thr = max(1, min(4, int(threads)))
    has_pigz = bool(shutil.which("pigz"))
    decomp = f"pigz -dc -p {n_thr}" if has_pigz else "gzip -dc"
    flex_decomp = f"pigz -cdf -p {n_thr}" if has_pigz else "gzip -cdf"
    parts: list[str] = []
    for raw in files:
        raw_s = str(raw).strip()
        if raw_s == "-":
            parts.append(flex_decomp)
            continue
        if is_stream_only_input(raw_s):
            parts.append(f"{flex_decomp} {shlex.quote(raw_s)}")
            continue
        p = Path(raw_s).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Input read file not found: {p}")
        qp = shlex.quote(str(p))
        parts.append(f"{decomp} {qp}" if is_gzip_file(p) else f"cat {qp}")
    if not parts:
        return ":"
    return "{ " + " && ".join(parts) + "; }"


def detect_hic_enzyme_preset(seqs: Sequence[str]) -> tuple[str, str, str]:
    """Infer Hi-C restriction chemistry from filled-in ligation junctions (`>=3x` random rate)."""
    if not seqs:
        p = HIC_ENZYME_PRESETS["arima_v2"]
        return "arima_v2", p["yahs_enzymes"], p["junctions"]

    n = len(seqs)
    total_len = 0
    gatc_j = 0
    gantc10_j = 0
    gantckl_j = 0
    ctnag10_j = 0
    ctnagkl_j = 0
    hind_j = 0

    # Disjoint motif classes (zero cross-match with homotypic GATCGATC!)
    gantc10_re = re.compile(r"GA[ACGT]TCGA[ACGT]TC|GATCGA[ACGT]TC|GA[ACGT]TCGATC")
    gantckl_re = re.compile(r"GATCA[ACGT]TC|GA[ACGT]TGATC")
    ctnag10_re = re.compile(r"CT[ACGT]AGCT[ACGT]AG|GATCCT[ACGT]AG|CT[ACGT]AGGATC")
    ctnagkl_re = re.compile(r"GATCT[ACGT]AG|CT[ACGT]AGATC")

    for s in seqs:
        u = s.upper()
        total_len += len(u)
        if "GATCGATC" in u:
            gatc_j += 1
        if gantc10_re.search(u):
            gantc10_j += 1
        if gantckl_re.search(u):
            gantckl_j += 1
        if ctnag10_re.search(u):
            ctnag10_j += 1
        if ctnagkl_re.search(u):
            ctnagkl_j += 1
        if "AAGCTAGCTT" in u:
            hind_j += 1

    mean_len = max(30.0, total_len / float(max(n, 1)))
    w = max(1.0, mean_len - 8.0)

    r_gatc = gatc_j / float(n)
    r_gantc10 = gantc10_j / float(n)
    r_gantckl = gantckl_j / float(n)
    r_ctnag10 = ctnag10_j / float(n)
    r_ctnagkl = ctnagkl_j / float(n)
    r_hind = hind_j / float(n)

    # Calibrated >= 3x theoretical random background per read of length `mean_len`
    hind_pos = r_hind >= max(0.005, 5.0 * w / 1_048_576.0)
    gatc_pos = r_gatc >= max(0.008, 3.5 * w / 65_536.0)
    gantc_pos = (r_gantc10 >= max(0.020, 3.2 * 3.0 * w / 65_536.0)) or (
        r_gantckl >= max(0.052, 3.0 * 2.0 * w / 16_384.0)
    )
    ctnag_pos = (r_ctnag10 >= max(0.020, 3.2 * 3.0 * w / 65_536.0)) or (
        r_ctnagkl >= max(0.052, 3.0 * 2.0 * w / 16_384.0)
    )

    if hind_pos and r_hind > r_gatc * 2.0:
        preset = "hindiii"
    elif ctnag_pos and (gatc_pos or gantc_pos):
        preset = "arima_v2"
    elif gantc_pos and gatc_pos:
        preset = "arima_v1"
    elif gatc_pos:
        preset = "dpnii_mboi"
    elif ctnag_pos:
        preset = "arima_v2"
    elif gantc_pos:
        preset = "arima_v1"
    else:
        preset = "mnase_dnase"

    cfg = HIC_ENZYME_PRESETS[preset]
    return preset, cfg["yahs_enzymes"], cfg["junctions"]


def sample_fastq_sequences(path: str | Path, max_reads: int = 20_000) -> list[str]:
    """Read up to ``max_reads`` sequences from a plain or `1f8b` gzip-compressed FASTQ file."""
    p = Path(path)
    opener = gzip.open if is_gzip_file(p) else open
    seqs: list[str] = []
    with opener(p, "rt", encoding="ascii", errors="replace") as f:
        while len(seqs) < max_reads:
            h = f.readline()
            if not h:
                break
            s = f.readline()
            plus = f.readline()
            q = f.readline()
            if not s or not plus or not q:
                raise RuntimeError(f"Truncated or malformed FASTQ record in {p}")
            seqs.append(s.strip())
    return seqs


def estimate_genome_from_kmer_hist(hist: Sequence[tuple[int, int]], k: int = 21) -> tuple[int, float, float, float]:
    """Estimate `(genome_size_bp, peak_hom, peak_het, het_pct)` from `(multiplicity, count)` k-mer histogram."""
    pts = [(int(m), int(c)) for m, c in hist if int(m) >= 1 and int(c) >= 0]
    if not pts:
        return 0, 0.0, 0.0, 0.0
    pts.sort(key=lambda x: x[0])

    # Smooth discrete FracMinHash multiplicity bins when dense while keeping tiny unit-test histograms exact
    max_m = min(pts[-1][0], 4096)
    use_smooth = len(pts) >= 12 and max_m >= 12
    if use_smooth:
        dense = [0] * (max_m + 1)
        for m, c in pts:
            if m <= max_m:
                dense[m] += c
            else:
                dense[max_m] += c
        smooth = [0.0] * (max_m + 1)
        for m in range(1, max_m + 1):
            w = max(1, min(5, int(round(0.03 * m))))
            lo = max(1, m - w)
            hi = min(max_m, m + w)
            smooth[m] = sum(dense[lo : hi + 1]) / float(hi - lo + 1)

        min_m = 2 if dense[1] == 0 else 1
        for m in range(min_m + 1, min(max_m, 40)):
            if smooth[m] < smooth[m - 1] and smooth[m] <= smooth[m + 1]:
                min_m = m
                break
        solid = [(m, dense[m]) for m in range(min_m, max_m + 1) if dense[m] > 0]
        if not solid:
            return 0, 0.0, 0.0, 0.0

        peaks: list[tuple[int, float]] = []
        for m in range(max(4, min_m + 1), max_m):
            if smooth[m] > 0 and smooth[m] >= smooth[m - 1] and smooth[m] >= smooth[m + 1]:
                if smooth[m] > smooth[m - 1] or smooth[m] > smooth[m + 1]:
                    peaks.append((m, smooth[m]))
        if not peaks:
            best_m = max(range(min_m, max_m + 1), key=lambda m: m * smooth[m])
            peaks = [(best_m, smooth[best_m])]
    else:
        min_idx = 0
        if len(pts) >= 3 and pts[0][1] > pts[1][1]:
            for i in range(1, min(len(pts) - 1, 25)):
                if pts[i][1] < pts[i - 1][1] and pts[i][1] <= pts[i + 1][1]:
                    min_idx = i
                    break
        solid = pts[min_idx:]
        if not solid:
            return 0, 0.0, 0.0, 0.0
        peaks_int: list[tuple[int, float]] = []
        for i in range(1, len(solid) - 1):
            m, c = solid[i]
            if c >= solid[i - 1][1] and c >= solid[i + 1][1] and m >= 4:
                peaks_int.append((m, float(c)))
        if not peaks_int:
            bm, bc = max(solid, key=lambda x: x[0] * x[1])
            peaks_int = [(bm, float(bc))]
        peaks = peaks_int

    peaks_sorted = sorted(peaks, key=lambda x: x[1] * x[0], reverse=True)
    top_m, top_c = peaks_sorted[0]
    peak_hom = float(top_m)
    peak_het = 0.0

    for m, c in peaks_sorted[1:]:
        ratio = m / float(top_m)
        if 1.75 <= ratio <= 2.25 and (c * m) >= 0.10 * (top_c * top_m):
            peak_het = float(top_m)
            peak_hom = float(m)
            break
        if 0.42 <= ratio <= 0.58 and (c * m) >= 0.08 * (top_c * top_m):
            peak_het = float(m)
            break

    total_solid_volume = sum(m * c for m, c in solid if m >= max(2, int(peak_hom * 0.2)))
    g_hat = int(round(total_solid_volume / max(peak_hom, 1.0)))

    het_pct = 0.0
    if peak_het > 0 and g_hat > 0:
        het_band = sum(
            c for m, c in solid if abs(m - peak_het) <= max(2.0, 0.25 * peak_het)
        )
        het_rate = min(0.10, het_band / max(2.0 * k * g_hat, 1.0))
        het_pct = round(het_rate * 100.0, 4)

    return g_hat, round(peak_hom, 2), round(peak_het, 2), het_pct


def estimate_genome_size_from_reads(
    read_files: Sequence[str | Path],
    *,
    sketch_scale: int = 512,
    k: int = 21,
) -> int:
    """Wave-0 full-stream FracMinHash `k=21` genome-size estimator for `--genome-size-bp 0`."""
    files = [Path(rf) for rf in read_files if Path(rf).is_file() and Path(rf).stat().st_size > 0]
    if not files:
        return 0

    if k == 21:
        try:
            from .native import ensure_asm_native_bins

            bins = ensure_asm_native_bins()
            trim_exe = bins.get("asm_trim_core")
            if trim_exe and Path(trim_exe).is_file():
                with tempfile.TemporaryDirectory(prefix="focaloop_gsize_") as td:
                    stats_json = Path(td) / "sketch.json"
                    stream_cmd = build_magic_stream_shell_cmd(files, threads=4)
                    cmd = (
                        f"set -eo pipefail && {stream_cmd} | "
                        f"{shlex.quote(str(trim_exe))} --count-only --no-smrtbell --min-len 21 "
                        f"--sketch-k21 --sketch-scale {max(1, int(sketch_scale))} "
                        f"--out-stats {shlex.quote(str(stats_json))} -"
                    )
                    res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
                    if res.returncode == 0 and stats_json.is_file():
                        doc = json.loads(stats_json.read_text(encoding="utf-8"))
                        raw_h = doc.get("kmer21_hist") or []
                        hist = [(int(pair[0]), int(pair[1])) for pair in raw_h if len(pair) == 2]
                        g_hat, peak_hom, _, _ = estimate_genome_from_kmer_hist(hist, k=21)
                        return g_hat if peak_hom >= 4.0 else 0
        except (OSError, RuntimeError, ValueError):
            pass

    import numpy as np
    from .contig import iter_fastx_records

    eff_scale = 1
    while eff_scale < max(1, int(sketch_scale)):
        eff_scale <<= 1
    mask = np.uint64(eff_scale - 1)
    counts: Counter[int] = Counter()
    batch: list[str] = []

    def _flush_batch() -> None:
        if not batch:
            return
        codes, ok = encode_canonical_kmers(batch, k=k)
        valid = codes[ok].astype(np.uint64, copy=False)
        with np.errstate(over="ignore"):
            h = valid + np.uint64(0x9E3779B97F4A7C15)
            h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            h = h ^ (h >> np.uint64(31))
        sub = valid[(h & mask) == np.uint64(0)]
        counts.update(int(v) for v in sub.tolist())
        batch.clear()

    for rf in files:
        for _, seq in iter_fastx_records(rf):
            if len(seq) >= k:
                batch.append(seq)
            if len(batch) >= 512:
                _flush_batch()
    _flush_batch()
    if not counts:
        return 0
    hist_counts: Counter[int] = Counter(counts.values())
    hist = [(mult, cnt * eff_scale) for mult, cnt in hist_counts.items() if mult >= 2]
    g_hat, peak_hom, _, _ = estimate_genome_from_kmer_hist(hist, k=k)
    return g_hat if peak_hom >= 4.0 else 0


def compute_auto_keep_frac(total_bases: int, genome_size_bp: int, target_cap_x: float = 45.0, trigger_x: float = 50.0) -> float:
    """Return deterministic uniform-hash `keep_frac` in `(0, 1]` under `--budget auto`."""
    if genome_size_bp <= 0 or total_bases <= 0:
        return 1.0
    cov = total_bases / float(genome_size_bp)
    if cov <= trigger_x:
        return 1.0
    return round(min(1.0, max(0.05, target_cap_x / cov)), 6)


def build_yak_from_logan_unitigs(
    accessions: Sequence[str],
    out_yak: str | Path,
    threads: int = 16,
    k: int = 31,
    min_ka: float = 2.0,
    max_mult: int = 100,
) -> bool:
    """Build a parental/sample `yak` k-mer DB from Logan `.unitigs.fa.zst` weighted by `ka:f:` k-mer abundance."""
    clean_accs = [a.strip().upper() for a in accessions if a and a.strip()]
    if not clean_accs:
        return False
    probe = probe_logan_runs(clean_accs, kind="unitigs")
    avail = probe["logan_runs"]
    if not avail or len(avail) < len(clean_accs):
        return False
    yak_bin = shutil.which("yak")
    zstd_bin = shutil.which("zstd")
    curl_bin = shutil.which("curl")
    if not (yak_bin and zstd_bin and curl_bin):
        return False

    ka_bin: Path | None = None
    try:
        from .native import ensure_asm_native_bins
        ka_bin = ensure_asm_native_bins().get("asm_logan_yak_core")
    except Exception:
        ka_bin = None

    out_p = Path(out_yak)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.unlink(missing_ok=True)

    if ka_bin is not None and ka_bin.is_file():
        parts = [
            f"({shlex.quote(curl_bin)} -4 -sSL --fail --retry 6 --speed-limit 10000 --speed-time 60 "
            f"{shlex.quote(logan_unitigs_url(acc))} | {shlex.quote(zstd_bin)} -dc)"
            for acc in avail
        ]
        pipe_cmd = (
            f"set -eo pipefail && {{ {' && '.join(parts)}; }} | "
            f"{shlex.quote(str(ka_bin))} --min-ka {float(min_ka):g} --max-mult {int(max_mult)} --k {int(k)} | "
            f"{shlex.quote(yak_bin)} count -k{int(k)} -b0 -t{int(threads)} -o {shlex.quote(str(out_p))} /dev/stdin"
        )
        res = subprocess.run(["bash", "-c", pipe_cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode != 0 or not out_p.is_file() or out_p.stat().st_size <= 1024:
            out_p.unlink(missing_ok=True)
            return False
        return True

    yak_proc = subprocess.Popen(
        [yak_bin, "count", f"-k{int(k)}", "-b0", f"-t{int(threads)}", "-o", str(out_p), "/dev/stdin"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    assert yak_proc.stdin is not None
    try:
        for acc in avail:
            url = shlex.quote(logan_unitigs_url(acc))
            fetch_cmd = (
                f"set -eo pipefail && {shlex.quote(curl_bin)} -4 -sSL --fail --retry 6 "
                f"--speed-limit 10000 --speed-time 60 {url} | {shlex.quote(zstd_bin)} -dc"
            )
            prod = subprocess.Popen(
                ["bash", "-c", fetch_cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="ascii",
                errors="ignore",
            )
            assert prod.stdout is not None
            mult = 0
            seq_parts: list[str] = []
            emitted = 0
            for ln in prod.stdout:
                if ln.startswith(">"):
                    if mult > 0 and seq_parts:
                        s = "".join(seq_parts)
                        if len(s) >= k:
                            yak_proc.stdin.write((f">u\n{s}\n" * mult).encode("ascii"))
                            emitted += 1
                    idx = ln.find("ka:f:")
                    if idx >= 0:
                        try:
                            ka = float(ln[idx + 5 :].split()[0])
                        except ValueError:
                            ka = 0.0
                        mult = min(int(max_mult), max(2, int(round(ka)))) if ka >= min_ka else 0
                    else:
                        mult = 12
                    seq_parts = []
                elif mult > 0:
                    seq_parts.append(ln.strip())
            if mult > 0 and seq_parts:
                s = "".join(seq_parts)
                if len(s) >= k:
                    yak_proc.stdin.write((f">u\n{s}\n" * mult).encode("ascii"))
                    emitted += 1
            prod.wait()
            if prod.returncode != 0 or emitted == 0:
                yak_proc.stdin.close()
                yak_proc.kill()
                yak_proc.wait()
                out_p.unlink(missing_ok=True)
                return False
        yak_proc.stdin.close()
        yak_proc.wait()
    except Exception:
        try:
            yak_proc.kill()
            yak_proc.wait()
        except Exception:
            pass
        out_p.unlink(missing_ok=True)
        return False

    if yak_proc.returncode != 0 or not out_p.is_file() or out_p.stat().st_size <= 1024:
        out_p.unlink(missing_ok=True)
        return False
    return True


def build_yak_from_reads(
    read_files: Sequence[str | Path],
    out_yak: str | Path,
    *,
    threads: int = 16,
    k: int = 31,
    bloom_bits: int | None = None,
) -> Path:
    """Build a Trio parental `yak` k-mer database from raw FASTQ/FASTA(`.gz`/`.dat`) files via 2-pass `yak count`."""
    files = [Path(f).resolve() for f in read_files]
    if not files:
        raise ValueError("No parental read files provided for yak count")
    for f in files:
        if not f.is_file() or f.stat().st_size == 0:
            raise FileNotFoundError(f"Parental read file missing or empty: {f}")

    yak_bin = shutil.which("yak")
    if not yak_bin:
        raise RuntimeError("yak executable not found on PATH (required for trio_diploid parental k-mer counting)")

    total_bytes = sum(f.stat().st_size for f in files)
    if bloom_bits is None:
        if total_bytes >= 500_000_000:
            eff_b = 37
        elif total_bytes >= 50_000_000:
            eff_b = 28
        else:
            eff_b = 20
    else:
        eff_b = int(bloom_bits)

    out_p = Path(out_yak)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.unlink(missing_ok=True)
    stream_cmd = build_magic_stream_shell_cmd(files, threads=min(4, threads))

    with tempfile.TemporaryDirectory(prefix="focaloop_yak_") as td:
        err1 = Path(td) / "pass1.err"
        err2 = Path(td) / "pass2.err"
        q_yak = shlex.quote(yak_bin)
        q_out = shlex.quote(str(out_p))
        q_e1 = shlex.quote(str(err1))
        q_e2 = shlex.quote(str(err2))
        if eff_b <= 0:
            cmd = f"set -eo pipefail && {stream_cmd} | {q_yak} count -k{int(k)} -b0 -t{int(threads)} -o {q_out} /dev/stdin"
        else:
            cmd = (
                f"set -eo pipefail && {q_yak} count -k{int(k)} -b{eff_b} -t{int(threads)} -o {q_out} "
                f"<(set -eo pipefail; {stream_cmd} || {{ echo 1 > {q_e1}; exit 2; }}) "
                f"<(set -eo pipefail; {stream_cmd} || {{ echo 1 > {q_e2}; exit 2; }})"
            )
        res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
        if res.returncode != 0 or err1.is_file() or err2.is_file() or not out_p.is_file() or out_p.stat().st_size == 0:
            out_p.unlink(missing_ok=True)
            raise RuntimeError(f"yak count failed building {out_p} (rc={res.returncode}): {res.stderr[-500:]}")
    return out_p
