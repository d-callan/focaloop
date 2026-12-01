"""3D Hi-C & Capture Hi-C wave-streaming engine (`asm_hic_core` -> balanced `.cool` / `.mcool` + `Pretext`)."""

from __future__ import annotations

from contextlib import ExitStack
import gzip
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Iterator, Sequence
import zlib

import numpy as np

from .io_formats import (
    iter_fastq_records,
    open_text_auto,
    parse_hic_pair_record,
    sniff_compression_and_kind,
    write_balanced_cool_and_mcool,
)
from .native import ensure_chrom_bin

# True filled-in blunt-end restriction ligation junctions (>=8 bp; zero raw 4-6 bp recognition sites!)
HIC_JUNCTION_PRESETS = {
    "arima_v2": (
        "GATCGATC,GANTANTC,GATCANTC,GANTGATC,"
        "CTNATNAG,GATCTNAG,CTNAGATC,GANTTNAG,CTNAANTC,"
        "GANTCGANTC,GATCGANTC,GANTCGATC,CTNAGCTNAG"
    ),
    "arima_v1": "GATCGATC,GANTANTC,GATCANTC,GANTGATC,GANTCGANTC,GATCGANTC,GANTCGATC",
    "dpnii_mboi": "GATCGATC",
    "hindiii": "AAGCTAGCTT",
    "mnase_dnase": "none",
}

_ARIMA_JUNCTION_PROBES = (
    "GAATANTC", "GAATGATC", "GATCANTC",
    "GAGTANTC", "GAGTGATC",
    "GACTANTC", "GACTGATC",
    "GATTANTC", "GATTGATC",
    "GAATCGATC", "GAGTCGATC", "GACTCGATC", "GATTCGATC",
    "GATCGAATC", "GATCGAGTC", "GATCGACTC", "GATCGATTC",
    "CTAATNAG", "CTTATNAG", "CTGATNAG", "CTCATNAG",
)


def _matches_iupac_probe(seq_u: str, probe: str) -> bool:
    if "N" not in probe:
        return probe in seq_u
    plen = len(probe)
    lim = len(seq_u) - plen
    for i in range(lim + 1):
        ok = True
        for j, m in enumerate(probe):
            c = seq_u[i + j]
            if m == "N":
                if c not in "ACGT":
                    ok = False
                    break
            elif c != m:
                ok = False
                break
        if ok:
            return True
    return False


def detect_hic_junction_chemistry(r1_seqs: Sequence[str], requested: str = "auto") -> tuple[str, str]:
    """Infer filled-in Hi-C restriction ligation junction motif from Wave-0 pilot reads."""
    if requested and requested != "auto" and requested in HIC_JUNCTION_PRESETS:
        return requested, HIC_JUNCTION_PRESETS[requested]
    counts = {"hindiii": 0, "arima": 0, "dpnii_mboi": 0}
    for s in r1_seqs[:10_000]:
        u = s.upper()
        if "AAGCTAGCTT" in u:
            counts["hindiii"] += 1
        if "GATCGATC" in u:
            counts["dpnii_mboi"] += 1
        for g in _ARIMA_JUNCTION_PROBES:
            if _matches_iupac_probe(u, g):
                counts["arima"] += 1
                break
    n = max(1, min(len(r1_seqs), 10_000))
    if counts["hindiii"] >= max(5, int(0.005 * n)) and counts["hindiii"] >= counts["dpnii_mboi"]:
        return "hindiii", HIC_JUNCTION_PRESETS["hindiii"]
    if counts["arima"] >= max(8, int(0.005 * n)):
        return "arima_v2", HIC_JUNCTION_PRESETS["arima_v2"]
    if counts["dpnii_mboi"] >= max(5, int(0.005 * n)):
        return "dpnii_mboi", HIC_JUNCTION_PRESETS["dpnii_mboi"]
    return "mnase_dnase", "none"


def _select_hic_aligner(requested: str = "auto") -> str:
    if requested and requested != "auto":
        if shutil.which(requested):
            return requested
    for cand in ("bowtie2", "bwa-mem2", "strobealign", "minimap2"):
        if shutil.which(cand):
            return cand
    raise RuntimeError("No short-read aligner (bowtie2/bwa-mem2/strobealign/minimap2) found in PATH for Hi-C")


def _filter_capture_pairs(in_pairs: Path, capture_bed: Path, out_pairs: Path) -> int:
    """Retain pairs where at least one mate falls inside a Capture Hi-C bait interval (`chic` parity)."""
    baits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    raw_b: dict[str, list[tuple[int, int]]] = {}
    with open_text_auto(capture_bed) as fh:
        for ln in fh:
            if not ln.strip() or ln.startswith(("#", "track", "browser")):
                continue
            p = ln.strip().split("\t")
            if len(p) >= 3:
                raw_b.setdefault(p[0], []).append((int(p[1]), int(p[2])))
    for ch, ivs in raw_b.items():
        ivs.sort()
        merged: list[tuple[int, int]] = []
        for s, e in ivs:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        baits[ch] = (np.array([x[0] for x in merged], dtype=np.int64), np.array([x[1] for x in merged], dtype=np.int64))

    def _hits_bait(ch: str, pos1: int) -> bool:
        b = baits.get(ch)
        if b is None or b[0].size == 0:
            return False
        pos0 = max(0, pos1 - 1)
        idx = int(np.searchsorted(b[1], pos0, side="right"))
        return idx < b[0].size and int(b[0][idx]) <= pos0 < int(b[1][idx])

    kept = 0
    with open_text_auto(in_pairs) as fi, open(out_pairs, "w", encoding="utf-8") as fo:
        for ln in fi:
            if ln.startswith("#"):
                fo.write(ln)
                continue
            f = ln.rstrip("\r\n").split("\t")
            if len(f) < 5:
                continue
            if _hits_bait(f[1], int(f[2])) or _hits_bait(f[3], int(f[4])):
                fo.write(ln)
                kept += 1
    return kept


def _coarse_matrix_corr(pairs_a: Path, pairs_b: Path, chroms: list[tuple[str, int]], bin_bp: int = 500_000) -> float:
    chr_map = {c: i for i, (c, _) in enumerate(chroms)}
    offsets = [0]
    for _, ln in chroms:
        offsets.append(offsets[-1] + max(1, (ln + bin_bp - 1) // bin_bp))
    nb = offsets[-1]
    if nb == 0:
        return 1.0

    def _vec(pp: Path) -> dict[int, int]:
        d: dict[int, int] = {}
        with open_text_auto(pp) as fh:
            for ln in fh:
                if ln.startswith("#") or not ln.strip():
                    continue
                f = ln.split("\t")
                if len(f) < 5:
                    continue
                i1, i2 = chr_map.get(f[1]), chr_map.get(f[3])
                if i1 is None or i2 is None:
                    continue
                b1 = min(offsets[i1 + 1] - 1, offsets[i1] + max(0, int(f[2]) - 1) // bin_bp)
                b2 = min(offsets[i2 + 1] - 1, offsets[i2] + max(0, int(f[4]) - 1) // bin_bp)
                if b1 > b2:
                    b1, b2 = b2, b1
                k = b1 * nb + b2
                d[k] = d.get(k, 0) + 1
        return d

    va, vb = _vec(pairs_a), _vec(pairs_b)
    all_k = sorted(set(va) | set(vb))
    if len(all_k) < 3:
        return 1.0 if len(all_k) > 0 and va == vb else 0.0
    xa = np.array([va.get(k, 0) for k in all_k], dtype=np.float64)
    xb = np.array([vb.get(k, 0) for k in all_k], dtype=np.float64)
    xa /= max(1.0, xa.sum())
    xb /= max(1.0, xb.sum())
    if np.std(xa) <= 1e-12 or np.std(xb) <= 1e-12:
        return 1.0
    return float(np.corrcoef(xa, xb)[0, 1])


class _ZlibChunkStream(io.RawIOBase):
    """Multi-member gzip reader over bounded 16 KiB compressed chunks for accurate byte-offset tracking."""

    def __init__(self, raw_fh: Any, chunk_size: int = 16384) -> None:
        self._fh = raw_fh
        self._chunk = chunk_size
        self._dobj = zlib.decompressobj(16 + zlib.MAX_WBITS)
        self._buf = bytearray()
        self._eof = False

    def readable(self) -> bool:
        return True

    def readinto(self, b: Any) -> int:
        while len(self._buf) == 0 and not self._eof:
            if self._dobj.unused_data:
                rem = self._dobj.unused_data
                self._dobj = zlib.decompressobj(16 + zlib.MAX_WBITS)
                self._buf.extend(self._dobj.decompress(rem))
                continue
            raw = self._fh.read(self._chunk)
            if not raw:
                self._buf.extend(self._dobj.flush())
                self._eof = True
                break
            self._buf.extend(self._dobj.decompress(raw))
        n = min(len(b), len(self._buf))
        if n > 0:
            b[:n] = self._buf[:n]
            del self._buf[:n]
        return n


class _IncrementalFastqCursor:
    """Stateful FASTQ cursor that yields strictly new records up to each wave's cumulative byte target."""

    def __init__(self, path: Path) -> None:
        import bz2

        self.path = Path(path)
        self.file_size = self.path.stat().st_size
        self.comp, _ = sniff_compression_and_kind(self.path)
        self._raw_fh = open(self.path, "rb")
        if self.comp == "gzip":
            stream: Any = _ZlibChunkStream(self._raw_fh, chunk_size=16384)
        elif self.comp == "bzip2":
            stream = bz2.BZ2File(self._raw_fh, mode="rb")
        elif self.comp == "zstd":
            import zstandard as zstd

            stream = zstd.ZstdDecompressor().stream_reader(self._raw_fh)
        else:
            stream = self._raw_fh
        self._reader = io.BufferedReader(stream, buffer_size=16384)
        self.exhausted = False
        self.records_emitted = 0

    def close(self) -> None:
        try:
            self._raw_fh.close()
        except Exception:
            pass

    def _compressed_pos(self) -> int:
        return int(self._raw_fh.tell()) if self.comp != "none" else int(self._reader.tell())

    def bytes_read(self) -> int:
        if self.exhausted:
            return self.file_size
        return min(self.file_size, max(0, self._compressed_pos()))

    def next_record(self) -> tuple[str, str, str] | None:
        if self.exhausted:
            return None
        while True:
            h = self._reader.readline()
            if not h:
                self.exhausted = True
                return None
            s = self._reader.readline()
            pl = self._reader.readline()
            q = self._reader.readline()
            if not s or not pl or not q:
                self.exhausted = True
                return None
            h_str = h.decode("ascii", errors="replace").strip()
            if not h_str.startswith("@"):
                continue
            qname = h_str[1:].split()[0]
            seq = s.decode("ascii", errors="replace").rstrip("\r\n")
            qual = q.decode("ascii", errors="replace").rstrip("\r\n")
            if len(seq) == len(qual) and len(seq) > 0:
                self.records_emitted += 1
                return qname, seq, qual

    def iter_until_fraction(self, frac: float) -> Iterator[tuple[str, str, str]]:
        if self.exhausted:
            return
        max_b = int(self.file_size * frac) if frac < 0.999 else None
        while True:
            if max_b is not None and self._compressed_pos() >= max_b:
                break
            rec = self.next_record()
            if rec is None:
                break
            yield rec

    @staticmethod
    def iter_paired_until_fraction(
        cur1: "_IncrementalFastqCursor", cur2: "_IncrementalFastqCursor", frac: float
    ) -> Iterator[tuple[tuple[str, str, str], tuple[str, str, str]]]:
        """Advance R1 and R2 cursors in strict 1-to-1 lockstep so wave boundaries never desynchronize mates."""
        for rec1 in cur1.iter_until_fraction(frac):
            rec2 = cur2.next_record()
            if rec2 is None:
                break
            yield rec1, rec2


def _append_pairs_body(src_delta: Path, dst_cum: Path) -> None:
    if not dst_cum.is_file():
        shutil.copyfile(src_delta, dst_cum)
        return
    with open(src_delta, "r", encoding="utf-8") as fi, open(dst_cum, "a", encoding="utf-8") as fo:
        for ln in fi:
            if not ln.startswith("#"):
                fo.write(ln)


def run_hic_3d_pipeline(
    *,
    ref_fasta: Path,
    chroms: list[tuple[str, int]],
    r1_files: Sequence[Path],
    r2_files: Sequence[Path],
    pairs_inputs: Sequence[Path],
    work_dir: Path,
    out_cool: Path,
    out_mcool: Path | None,
    out_pairs_gz: Path | None,
    out_pairs_mq0_gz: Path | None = None,
    out_pretext: Path | None = None,
    hic_preset: str = "auto",
    hic_cis_only: bool = False,
    min_mapq: int = 20,
    bin_size: int = 100_000,
    capture_bed: Path | None = None,
    max_byte_fraction: float = 1.0,
    threads: int = 4,
    aligner: str = "auto",
    assembly_label: str = "genome",
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Stream Hi-C FASTQs or valid pairs into ICE-balanced `.cool`/`.mcool` and optional `.pretext` (`0 B` BAMs)."""
    asm_hic_bin = ensure_chrom_bin("asm_hic_core", use_openmp=False)
    hic_dir = work_dir / "hic3d"
    hic_dir.mkdir(parents=True, exist_ok=True)

    # Direct pairs / Juicer medium or short fast-path (`hic-juicermediumtabix-to-cool-cooler.ga` parity)
    if pairs_inputs and not r1_files:
        merged_pairs = hic_dir / "direct_input.pairs"
        merged_mq0 = hic_dir / "direct_input.mq0.pairs"
        chr_set = {c for c, _ in chroms}
        n_raw_rows = 0
        n_malformed = 0
        n_in = 0
        with open(merged_pairs, "w", encoding="utf-8") as fo, open(merged_mq0, "w", encoding="utf-8") as fo_mq0:
            hdr_lines = ["## pairs format v1.0.0\n#sorted: none\n"]
            for c, ln in chroms:
                hdr_lines.append(f"#chromsize: {c} {ln}\n")
            hdr_lines.append("#columns: readID chrom1 pos1 chrom2 pos2 strand1 strand2 pair_type mapq1 mapq2\n")
            fo.writelines(hdr_lines)
            fo_mq0.writelines(hdr_lines)
            for pf in pairs_inputs:
                with open_text_auto(pf) as fi:
                    for ln in fi:
                        if not ln.strip() or ln.startswith("#"):
                            continue
                        n_raw_rows += 1
                        parsed = parse_hic_pair_record(ln, allow_minimal_5col=True)
                        if parsed is None:
                            n_malformed += 1
                            continue
                        rid, ch1, pos1, ch2, pos2, st1, st2, mq1, mq2 = parsed
                        if chr_set and (ch1 not in chr_set or ch2 not in chr_set):
                            n_malformed += 1
                            continue
                        eff_rid = f"p{n_raw_rows}" if rid == "." else rid
                        formatted = f"{eff_rid}\t{ch1}\t{pos1}\t{ch2}\t{pos2}\t{st1}\t{st2}\tUU\t{mq1}\t{mq2}\n"
                        fo_mq0.write(formatted)
                        if mq1 < min_mapq or mq2 < min_mapq:
                            continue
                        fo.write(formatted)
                        n_in += 1

        malformed_rate = (float(n_malformed) / float(n_raw_rows)) if n_raw_rows > 0 else 0.0
        if n_raw_rows > 0 and malformed_rate > 0.05:
            log(f"Warning: {n_malformed}/{n_raw_rows} ({100.0 * malformed_rate:.1f}%) Hi-C pair rows are malformed or on unknown contigs")
            raise ValueError(
                f"Hi-C pairs input contains {n_malformed}/{n_raw_rows} ({100.0 * malformed_rate:.1f}% > 5.0%) malformed or unmapped-contig pair records"
            )
        elif n_malformed > 0:
            log(f"Notice: skipped {n_malformed}/{n_raw_rows} ({100.0 * malformed_rate:.2f}%) malformed Hi-C pair rows")

        use_pairs = merged_pairs
        if capture_bed and capture_bed.is_file():
            cap_p = hic_dir / "captured.pairs"
            _filter_capture_pairs(merged_pairs, capture_bed, cap_p)
            use_pairs = cap_p
        cool_stats = write_balanced_cool_and_mcool(
            use_pairs, chroms, out_cool, out_mcool, base_bin_size=bin_size, assembly=assembly_label, cis_only=hic_cis_only
        )
        if out_pairs_gz:
            Path(out_pairs_gz).parent.mkdir(parents=True, exist_ok=True)
            with open(use_pairs, "rb") as fi, gzip.open(out_pairs_gz, "wb") as fo:
                shutil.copyfileobj(fi, fo)
        if out_pairs_mq0_gz:
            Path(out_pairs_mq0_gz).parent.mkdir(parents=True, exist_ok=True)
            with open(merged_mq0, "rb") as fi, gzip.open(out_pairs_mq0_gz, "wb") as fo:
                shutil.copyfileobj(fi, fo)
        return {
            "mode": "pairs_to_cool",
            "chemistry": "precomputed_pairs",
            "aligner": "none",
            "cis_only": bool(hic_cis_only),
            "waves": 1,
            "stop_reason": "pairs_input_complete",
            "raw_pair_rows": n_raw_rows,
            "malformed_pairs": n_malformed,
            "malformed_rate": round(malformed_rate, 6),
            "total_pairs": n_in,
            "dedup_valid_pairs": cool_stats["n_pairs_loaded"],
            "cis_pairs": cool_stats["cool"]["cis"],
            "trans_pairs": cool_stats["n_pairs_loaded"] - cool_stats["cool"]["cis"],
            "dup_rate": 0.0,
            "cool_stats": cool_stats,
            "telemetry": [{"wave": 1, "pct_streamed": 100.0, "valid_pairs": cool_stats["n_pairs_loaded"], "matrix_r": 1.0}],
        }

    # Wave-0 junction motif detection
    pilot_seqs: list[str] = []
    for idx_rec, (_, seq, _) in enumerate(iter_fastq_records(r1_files[0])):
        pilot_seqs.append(seq)
        if idx_rec >= 6000:
            break
    chem_name, motifs = detect_hic_junction_chemistry(pilot_seqs, hic_preset)
    chosen_aln = _select_hic_aligner(aligner)
    log(f"Hi-C 3D mode: chemistry={chem_name} (motifs={motifs}), aligner={chosen_aln}, min_mapq={min_mapq}")

    cache_env = os.environ.get("FOCALOOP_ALIGNER_INDEX_CACHE", "").strip()
    if cache_env and chosen_aln == "bowtie2":
        import hashlib

        st_fa = ref_fasta.resolve().stat()
        fa_key = hashlib.sha256(f"{ref_fasta.resolve()}:{st_fa.st_size}".encode("utf-8")).hexdigest()[:12]
        cache_idx_dir = Path(cache_env) / f"bt2_{ref_fasta.resolve().stem}_{fa_key}"
        cache_idx_dir.mkdir(parents=True, exist_ok=True)
        idx_prefix = cache_idx_dir / "ref"
        if not (cache_idx_dir / "ref.1.bt2").exists() and not (cache_idx_dir / "ref.1.bt2l").exists():
            subprocess.run(
                ["bowtie2-build", "--threads", str(max(1, threads)), "-q", str(ref_fasta), str(idx_prefix)],
                check=True,
                capture_output=True,
                text=True,
            )
    else:
        idx_prefix = hic_dir / "ref_idx"
        if chosen_aln == "bowtie2":
            subprocess.run(
                ["bowtie2-build", "--threads", str(max(1, threads)), "-q", str(ref_fasta), str(idx_prefix)],
                check=True,
                capture_output=True,
                text=True,
            )
        elif chosen_aln == "bwa-mem2":
            idx_fa = hic_dir / "ref.fa"
            if not idx_fa.exists():
                if not str(ref_fasta).endswith(".gz"):
                    os.symlink(ref_fasta.resolve(), idx_fa)
                else:
                    shutil.copyfile(ref_fasta, idx_fa)
            subprocess.run(["bwa-mem2", "index", str(idx_fa)], check=True, capture_output=True, text=True)
            idx_prefix = idx_fa

    total_in_bytes = sum(p.stat().st_size for p in r1_files) + sum(p.stat().st_size for p in r2_files)
    cap_frac = min(1.0, max(0.05, float(max_byte_fraction)))
    # Estimate total read pairs so deep libraries (>=15,000 pairs) run >=3 incremental waves [0.30, 0.60, 1.0]
    probe_cur = _IncrementalFastqCursor(r1_files[0])
    try:
        n_probe = 0
        while n_probe < 30_000:
            if probe_cur.next_record() is None:
                break
            n_probe += 1
        b_probe = max(1, probe_cur.bytes_read())
        est_pairs_per_file = n_probe if probe_cur.exhausted else int(n_probe * (probe_cur.file_size / b_probe))
    finally:
        probe_cur.close()
    est_total_pairs = est_pairs_per_file * max(1, len(r1_files))

    if est_total_pairs < 15_000 and total_in_bytes < 8_000_000:
        wave_fracs = [cap_frac]
    elif cap_frac >= 0.99:
        wave_fracs = [0.30, 0.60, 1.0]
    else:
        wave_fracs = sorted({round(min(cap_frac, f), 4) for f in (cap_frac * 0.30, cap_frac * 0.60, cap_frac)})

    cum_pairs_file = hic_dir / "cum_valid.pairs"
    cum_mq0_file = hic_dir / "cum_mq0.pairs"
    prev_snapshot_pairs: Path | None = None
    prev_state_bin: Path | None = None
    final_stats: dict[str, Any] = {}
    telemetry: list[dict[str, Any]] = []
    stop_reason = "all_streams_exhausted"

    with ExitStack() as stack:
        cursors_r1 = [_IncrementalFastqCursor(p1) for p1 in r1_files]
        cursors_r2 = [_IncrementalFastqCursor(p2) for p2 in r2_files]
        for cur in (*cursors_r1, *cursors_r2):
            stack.callback(cur.close)

        for w_idx, frac in enumerate(wave_fracs, 1):
            is_last_wave = w_idx == len(wave_fracs)
            w_r1 = hic_dir / f"w{w_idx}_delta_r1.fq"
            w_r2 = hic_dir / f"w{w_idx}_delta_r2.fq"
            delta_pairs_written = 0
            with open(w_r1, "w", encoding="utf-8") as fo1, open(w_r2, "w", encoding="utf-8") as fo2:
                for cur1, cur2 in zip(cursors_r1, cursors_r2):
                    for (qn1, s1, q1), (qn2, s2, q2) in _IncrementalFastqCursor.iter_paired_until_fraction(
                        cur1, cur2, frac
                    ):
                        fo1.write(f"@{qn1}\n{s1}\n+\n{q1}\n")
                        fo2.write(f"@{qn2}\n{s2}\n+\n{q2}\n")
                        delta_pairs_written += 1

            if delta_pairs_written == 0 and cum_pairs_file.is_file():
                w_r1.unlink(missing_ok=True)
                w_r2.unlink(missing_ok=True)
                break

            interleaved_fq = hic_dir / f"w{w_idx}_trimmed.fq"
            with open(interleaved_fq, "wb") as fo_trim:
                subprocess.run(
                    [
                        str(asm_hic_bin),
                        "--trim-junctions-fq",
                        "--motifs",
                        motifs,
                        "--min-len",
                        "22",
                        "--interleave",
                        str(w_r1),
                        str(w_r2),
                    ],
                    stdout=fo_trim,
                    check=True,
                )
            w_r1.unlink(missing_ok=True)
            w_r2.unlink(missing_ok=True)

            w_delta_pairs = hic_dir / f"w{w_idx}_delta.pairs"
            w_delta_mq0 = hic_dir / f"w{w_idx}_delta.mq0.pairs"
            w_stats_json = hic_dir / f"w{w_idx}_stats.json"
            w_contacts = hic_dir / f"w{w_idx}_contacts.tsv"
            w_state_out = hic_dir / f"w{w_idx}.hstate"

            # Mate-adjacent flags: --reorder on bowtie2, -5SPp (interleaved smart-pair + independent 5' walk) on bwa-mem2
            if chosen_aln == "bowtie2":
                aln_cmd = ["bowtie2", "--very-sensitive", "--reorder", "-p", str(max(1, threads)), "-x", str(idx_prefix), "-U", str(interleaved_fq)]
            elif chosen_aln == "bwa-mem2":
                aln_cmd = ["bwa-mem2", "mem", "-5SPp", "-t", str(max(1, threads)), str(idx_prefix), str(interleaved_fq)]
            elif chosen_aln == "strobealign":
                aln_cmd = ["strobealign", "-t", "1" if threads <= 1 else str(max(1, threads)), str(ref_fasta), str(interleaved_fq)]
            else:
                aln_cmd = ["minimap2", "-ax", "sr", "--secondary=no", "-t", str(max(1, threads)), str(ref_fasta), str(interleaved_fq)]

            hic_cmd = [
                str(asm_hic_bin),
                "--min-mapq",
                str(min_mapq),
                "--dedup-bits",
                "22",
                "--out-pairs-mq0",
                str(w_delta_mq0),
                "--out-pairs-mq10",
                str(w_delta_pairs),
                "--out-contacts",
                str(w_contacts),
                "--out-stats",
                str(w_stats_json),
                "--out-state",
                str(w_state_out),
            ]
            if prev_state_bin is not None and prev_state_bin.is_file():
                hic_cmd.extend(["--in-state", str(prev_state_bin)])

            # Spool aligner stderr to a temporary file so >64 KiB logs never deadlock the SAM pipe
            with tempfile.TemporaryFile(dir=hic_dir) as aln_err_fh:
                p_aln = subprocess.Popen(aln_cmd, stdout=subprocess.PIPE, stderr=aln_err_fh)
                assert p_aln.stdout is not None
                p_hic = subprocess.Popen(hic_cmd, stdin=p_aln.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                p_aln.stdout.close()
                _, hic_err = p_hic.communicate()
                rc_aln = p_aln.wait()
                if rc_aln != 0:
                    aln_err_fh.seek(0)
                    err_txt = aln_err_fh.read(1024).decode("utf-8", errors="replace")
                    raise RuntimeError(f"Hi-C aligner {chosen_aln} failed: {err_txt[:400]}")
                if p_hic.returncode != 0:
                    raise RuntimeError(f"asm_hic_core failed: {hic_err.decode('utf-8', errors='replace')[:400]}")

            interleaved_fq.unlink(missing_ok=True)
            if prev_state_bin is not None and prev_state_bin != w_state_out:
                prev_state_bin.unlink(missing_ok=True)
            prev_state_bin = w_state_out

            _append_pairs_body(w_delta_pairs, cum_pairs_file)
            _append_pairs_body(w_delta_mq0, cum_mq0_file)
            w_delta_pairs.unlink(missing_ok=True)
            w_delta_mq0.unlink(missing_ok=True)

            st_w = json.loads(w_stats_json.read_text(encoding="utf-8"))
            tot_genome_bp = sum(ln for _, ln in chroms)
            corr_bin_bp = min(500_000, max(10_000, tot_genome_bp // 40)) if tot_genome_bp > 0 else 500_000
            mat_r = (
                _coarse_matrix_corr(prev_snapshot_pairs, cum_pairs_file, chroms, bin_bp=corr_bin_bp)
                if prev_snapshot_pairs is not None
                else np.nan
            )
            actual_bytes = sum(c.bytes_read() for c in cursors_r1) + sum(c.bytes_read() for c in cursors_r2)
            measured_pct = round(100.0 * float(actual_bytes) / float(max(1, total_in_bytes)), 2)
            telemetry.append(
                {
                    "wave": w_idx,
                    "pct_streamed": measured_pct,
                    "target_pct": round(100.0 * frac, 2),
                    "bytes_read": int(actual_bytes),
                    "delta_pairs_aligned": delta_pairs_written,
                    "total_pairs": int(st_w.get("total_pairs", 0)),
                    "valid_pairs": int(st_w.get("dedup_pa5_emitted", 0)),
                    "cis_pairs": int(st_w.get("cis_pass", 0)),
                    "trans_pairs": int(st_w.get("trans_pass", 0)),
                    "dup_rate": float(st_w.get("dup_rate_of_uu", 0.0)),
                    "matrix_r": None if np.isnan(mat_r) else round(mat_r, 5),
                }
            )
            final_stats = st_w
            if not is_last_wave and not np.isnan(mat_r) and mat_r >= 0.995 and int(st_w.get("dedup_pa5_emitted", 0)) >= 5000:
                stop_reason = "converged_contact_matrix"
                break
            if is_last_wave and cap_frac < 0.999:
                stop_reason = "max_bytes_pct_cap"
            if not is_last_wave:
                snap = hic_dir / f"snap_w{w_idx}.pairs"
                shutil.copyfile(cum_pairs_file, snap)
                if prev_snapshot_pairs is not None:
                    prev_snapshot_pairs.unlink(missing_ok=True)
                prev_snapshot_pairs = snap

    if prev_snapshot_pairs is not None:
        prev_snapshot_pairs.unlink(missing_ok=True)

    use_pairs = cum_pairs_file
    if capture_bed and capture_bed.is_file():
        cap_p = hic_dir / "captured_final.pairs"
        _filter_capture_pairs(cum_pairs_file, capture_bed, cap_p)
        use_pairs = cap_p

    cool_stats = write_balanced_cool_and_mcool(
        use_pairs, chroms, out_cool, out_mcool, base_bin_size=bin_size, assembly=assembly_label, cis_only=hic_cis_only
    )

    if out_pairs_gz:
        Path(out_pairs_gz).parent.mkdir(parents=True, exist_ok=True)
        with open(use_pairs, "rb") as fi, gzip.open(out_pairs_gz, "wb") as fo:
            shutil.copyfileobj(fi, fo)
    if out_pairs_mq0_gz and cum_mq0_file.is_file():
        Path(out_pairs_mq0_gz).parent.mkdir(parents=True, exist_ok=True)
        with open(cum_mq0_file, "rb") as fi, gzip.open(out_pairs_mq0_gz, "wb") as fo:
            shutil.copyfileobj(fi, fo)

    pretext_emitted = False
    if out_pretext:
        pretext_exe = shutil.which("PretextMap")
        if pretext_exe and use_pairs.is_file() and use_pairs.stat().st_size > 0:
            out_pretext.parent.mkdir(parents=True, exist_ok=True)
            with open(use_pairs, "rb") as fi:
                res_pt = subprocess.run([pretext_exe, "-o", str(out_pretext), "--mapq", "0"], stdin=fi, capture_output=True)
                pretext_emitted = res_pt.returncode == 0 and out_pretext.is_file() and out_pretext.stat().st_size > 0

    return {
        "mode": "hic_3d_stream",
        "chemistry": chem_name,
        "aligner": chosen_aln,
        "cis_only": bool(hic_cis_only),
        "waves": len(telemetry),
        "stop_reason": stop_reason,
        "total_pairs": int(final_stats.get("total_pairs", 0)),
        "dedup_valid_pairs": int(cool_stats["n_pairs_loaded"]),
        "cis_pairs": int(cool_stats["cool"]["cis"]),
        "trans_pairs": int(cool_stats["n_pairs_loaded"] - cool_stats["cool"]["cis"]),
        "dup_rate": float(final_stats.get("dup_rate_of_uu", 0.0)),
        "pretext_emitted": pretext_emitted,
        "cool_stats": cool_stats,
        "telemetry": telemetry,
    }
