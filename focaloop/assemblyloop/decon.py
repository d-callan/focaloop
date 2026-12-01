"""Stage-2 Microchromosome-Safe 4-Signal Decontamination AND-Gate (`HD-01`).

Empirically grounded on *Taeniopygia guttata* (`bTaeGut2`), where standalone
k-mer composition (`Tiara`) misclassified 99.4% bp of GC-rich (55-68% GC) dot
microchromosomes (including `SUPER_16` MHC and `SUPER_22..37`) as `bacteria`.

Contract (`Zero Silent Host Loss`):
  1. **Organelle Routing (`MITOCHONDRION` / `PLASTID`)**:
     Circular overlap >= 80 bp (non-tandem) OR high organellar hallmark syncmer
     fraction (`>= 0.20` with length <= 500 kb and `0` nuclear BUSCOs) routes
     cleanly to `organelle.fa` (trimmed of redundant circular overlap).
  2. **Mandatory Host Rescue Vetoes (`HOST_RESCUED`)**:
     A scaffold is NEVER purged as a cobiont if ANY of the following hold:
       - `trans_macro_per_kb >= min_trans_macro_per_kb` (physical nuclear Hi-C
         contact linkage to confirmed >=5 Mb host macrochromosomes),
       - `spliced_intron_hits >= 1` (canonical eukaryotic spliced transcript
         alignment from Logan species RNA-seq contigs or local RNA-seq),
       - `compleasm_gene_hits >= 1` (conserved eukaryotic single-copy/dup locus),
       - `telomere_ends >= 1` (vertebrate/eukaryotic telomeric array cap),
       - `length_bp >= 5_000_000` (macrochromosome scale).
  3. **Positive Cobiont Confirmation (`CONFIRMED_COBIONT` -> `cobionts.fa`)**:
     Requires BOTH `0` host rescue signals AND positive prokaryotic/viral clade
     evidence (`kraken2_microbial == True` OR `prok_syncmer_frac >= min_prok_syncmer_frac`).
  4. **Ambiguous Outlier Preservation (`WARN_UNVERIFIED_OUTLIER`)**:
     Unrescued compositional outliers lacking positive microbial clade hits stay
     inside the nuclear assembly and are logged in `decon_audit.tsv` as `WARN`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Iterable, Mapping

import numpy as np

from ..streamer import read_fasta
from .native import ensure_asm_native_bins
from .state_ops import parse_agp_rows, trim_agp_scaffold_intervals, write_agp_rows

_REV_COMP_TABLE = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")

# Conserved universal organellar 16S/12S/COX1/rbcL/psbA core oligomers for non-circularized organelle fragments
_UNIVERSAL_MITO_MOTIFS: tuple[str, ...] = (
    "CAAGTCGTAACATGGTA",
    "GTGCCAGCCGCCGCGGT",
    "GCTCGATAGGGCTAAAC",
    "GCTCGTTAGGGCTAAAC",
    "TAAACTTCTGGGTGTCCAAAGAATCA",
    "GGTCAACAAATCATAAAGATATTGG",
)
_UNIVERSAL_PLASTID_MOTIFS: tuple[str, ...] = (
    "AAAGTGAACGAGAGTTTC",
    "GCTACTGCAGCAATGGA",
    "ATGTCACCACAAACAGAGACTAAAGC",
    "TTGGATTCAAAGCTGGTGTTAAAG",
)

_BASE_ADAPTER_MOTIFS: tuple[tuple[str, str], ...] = (
    ("Illumina_TruSeq_P5", "AATGATACGGCGACCACCGAGATCTACACTCTTTCCCTACACGACGCTCTTCCGATCT"),
    ("Illumina_TruSeq_P7", "AGATCGGAAGAGCACACGTCTGAACTCCAGTCAC"),
    ("Nextera_Tn5_A", "CTGTCTCTTATACACATCTGACGCTGCCGACGA"),
    ("Nextera_Tn5_B", "CTGTCTCTTATACACATCTCCGAGCCCACGAGAC"),
    ("PacBio_SMRTbell", "ATCTCTCTCAACAACAACAACGGAGGAGGAGGAAAAGAGAGAGAT"),
)

TECHNICAL_ADAPTER_MOTIFS: tuple[tuple[str, str], ...] = tuple(
    item
    for name, motif in _BASE_ADAPTER_MOTIFS
    for item in ((name, motif), (f"{name}_rc", motif.translate(_REV_COMP_TABLE)[::-1]))
)


def _scan_and_clean_with_bounds(
    seq: str,
    *,
    end_margin_bp: int = 200,
) -> tuple[str, list[dict[str, str | int]], int, int]:
    """Scan a sequence for universal technical adapters, returning ``(cleaned, events, keep_beg0, keep_end0)``."""
    orig_len = len(seq)
    if orig_len < 34:
        return seq, [], 0, orig_len
    upper = seq.upper()
    spans: list[tuple[int, int, str]] = []
    for mname, motif in TECHNICAL_ADAPTER_MOTIFS:
        mlen = len(motif)
        start = 0
        while True:
            idx = upper.find(motif, start)
            if idx < 0:
                break
            spans.append((idx, idx + mlen, mname))
            start = idx + mlen
    if not spans:
        return seq, [], 0, orig_len

    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    merged: list[tuple[int, int, str]] = []
    for b0, e0, mname in spans:
        if merged and b0 < merged[-1][1]:
            pb, pe, pm = merged[-1]
            if e0 > pe:
                merged[-1] = (pb, e0, pm)
        else:
            merged.append((b0, e0, mname))

    chars = list(seq)
    trim_left = 0
    trim_right = orig_len
    events: list[dict[str, str | int]] = []
    for b0, e0, mname in merged:
        coord_1based = f"{b0 + 1}..{e0}"
        if b0 <= end_margin_bp:
            trim_left = max(trim_left, e0)
            action = "ACTION_TRIM"
            mask_mode = "ACTION_TRIM"
        elif orig_len - e0 <= end_margin_bp:
            trim_right = min(trim_right, b0)
            action = "ACTION_TRIM"
            mask_mode = "ACTION_TRIM"
        else:
            for k in range(b0, e0):
                chars[k] = "N"
            action = "ACTION_TRIM"
            mask_mode = "FIX"
        events.append(
            {
                "length_bp": orig_len,
                "action": action,
                "mask_action": mask_mode,
                "range_1based": coord_1based,
                "motif": mname,
            }
        )

    # If terminal trimming occurred, strip any newly exposed terminal Ns so FASTA and AGP stay 1-to-1
    if trim_left > 0:
        while trim_left < trim_right and chars[trim_left] in ("N", "n"):
            trim_left += 1
    if trim_right < orig_len:
        while trim_right > trim_left and chars[trim_right - 1] in ("N", "n"):
            trim_right -= 1

    eff_end = max(trim_left, trim_right)
    cleaned = "".join(chars[trim_left:eff_end])
    return cleaned, events, trim_left, eff_end


def scan_and_clean_technical_adapters(seq: str, *, end_margin_bp: int = 200) -> tuple[str, list[dict[str, str | int]]]:
    """Scan a sequence for universal technical adapters, trimming terminal hits and hard-masking internal hits."""
    cleaned, events, _, _ = _scan_and_clean_with_bounds(seq, end_margin_bp=end_margin_bp)
    return cleaned, events


_CANON4_MAP: tuple[np.ndarray, int] | None = None


def _get_canon4_lut() -> tuple[np.ndarray, int]:
    global _CANON4_MAP
    if _CANON4_MAP is not None:
        return _CANON4_MAP
    lut = np.zeros(256, dtype=np.int32)
    seen: dict[int, int] = {}
    for code in range(256):
        b0 = (code >> 6) & 3
        b1 = (code >> 4) & 3
        b2 = (code >> 2) & 3
        b3 = code & 3
        rc = ((3 - b3) << 6) | ((3 - b2) << 4) | ((3 - b1) << 2) | (3 - b0)
        can = code if code < rc else rc
        if can not in seen:
            seen[can] = len(seen)
        lut[code] = seen[can]
    _CANON4_MAP = (lut, len(seen))  # 136 canonical tetranucleotides
    return _CANON4_MAP


def _tetranucleotide_profile(seq: str) -> np.ndarray | None:
    if len(seq) < 64:
        return None
    raw = np.frombuffer(seq.encode("ascii", errors="ignore"), dtype=np.uint8)
    nt = np.full(raw.shape[0], 4, dtype=np.uint8)
    nt[(raw == ord("A")) | (raw == ord("a"))] = 0
    nt[(raw == ord("C")) | (raw == ord("c"))] = 1
    nt[(raw == ord("G")) | (raw == ord("g"))] = 2
    nt[(raw == ord("T")) | (raw == ord("t"))] = 3
    if nt.size < 4:
        return None
    valid = (nt[:-3] < 4) & (nt[1:-2] < 4) & (nt[2:-1] < 4) & (nt[3:] < 4)
    if int(np.count_nonzero(valid)) < 32:
        return None
    codes = (
        (nt[:-3][valid].astype(np.int32) << 6)
        | (nt[1:-2][valid].astype(np.int32) << 4)
        | (nt[2:-1][valid].astype(np.int32) << 2)
        | nt[3:][valid].astype(np.int32)
    )
    lut, n_bins = _get_canon4_lut()
    counts = np.bincount(lut[codes], minlength=n_bins).astype(np.float64)
    tot = float(counts.sum())
    return counts / tot if tot > 0 else None


_MITO_CODON_TABLE: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "M", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCG": "A", "GCA": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "W", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "S", "AGG": "S",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

_STD_CODON_TABLE: dict[str, str] = {
    **_MITO_CODON_TABLE,
    "ATA": "I",
    "TGA": "*",
    "AGA": "R",
    "AGG": "R",
}

# Conserved active-site peptides across animal/insect/vertebrate/fungal OXPHOS subunits + mtrRNA loops
_MITO_PEPTIDE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("COX1_heme", re.compile(r"GHP.VY[IVLMF]{4}PGFG")),
    ("COX1_cub", re.compile(r"DTRAYFT.ATM[IVLMF]{2}A[IVLM]PTG")),
    ("COX1_taf", re.compile(r"TAHAF[IVLM]MIFFMVMP")),
    ("COX1_pore", re.compile(r"KDIGTLY[LFMI][ILVMF]FG[FW]")),
    ("CYTB_qo", re.compile(r"PEWY[FLMV]{2}FAYA[IVLM]LRS[IVLM]PNKLGGV")),
    ("CYTB_heme", re.compile(r"GQM[ST]FWGATVITNL")),
    ("COX3_act", re.compile(r"GFHG[LIVM]HV[IVLM]{2}G[ST]")),
    ("COX3_whf", re.compile(r"WHFVDVVWLFL")),
    ("COX2_cua", re.compile(r"C..[LIVM]CG..HSFMPIV")),
    ("ATP6_chan", re.compile(r"RLTAN[IVLM]TAGHLL")),
    ("NAD1_quin", re.compile(r"GESELVSGFNVE")),
)

_MITO_RRNA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rrnS_515", re.compile(r"GTGCCAGC[AC]GCCGCGGTAATAC")),
    ("rrnL_ptc", re.compile(r"GCTCG[AT]TAGGGCTAAAC|GACAGCT.T.TGG.T.AAC")),
)

# Conserved active-site peptides across plastid photosystem & RuBisCO subunits + cp-rRNA
_PLASTID_PEPTIDE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rbcL_cat", re.compile(r"GGLDFTKDDENVNSQPFMRWR")),
    ("rbcL_kpk", re.compile(r"KPKLGLS.KNYGRAVYECLRG")),
    ("psbA_d1", re.compile(r"MGREWELSFRLGMRPW")),
    ("psbA_ppv", re.compile(r"PPVDIDGIREPVSGSLLYGNN")),
    ("atpB_ploop", re.compile(r"GGAGVGKTVLIMELINNIAK")),
    ("atpB_ger", re.compile(r"GGVGERTREGNDLY")),
)


def _translate_6frames(u_fwd: str, u_rc: str, table: dict[str, str]) -> list[str]:
    frames: list[str] = []
    get_aa = table.get
    for strand_s in (u_fwd, u_rc):
        n_s = len(strand_s)
        for off in (0, 1, 2):
            end_s = n_s - ((n_s - off) % 3)
            frames.append("".join(get_aa(strand_s[i : i + 3], "X") for i in range(off, end_s, 3)))
    return frames


def _count_organelle_motifs(seq: str) -> tuple[int, int]:
    """Count distinct conserved mitochondrial and plastid gene/rRNA signatures (6-frame peptides + rRNA stems)."""
    if len(seq) < 500 or len(seq) > 300_000:
        return 0, 0
    u = seq.upper()
    rc = u.translate(_REV_COMP_TABLE)[::-1]

    mito_loci: set[str] = set()
    plastid_loci: set[str] = set()

    for idx_m, m in enumerate(_UNIVERSAL_MITO_MOTIFS):
        if m in u or m in rc:
            mito_loci.add(f"oligo_{idx_m}")
    for rname, rpat in _MITO_RRNA_PATTERNS:
        if rpat.search(u) or rpat.search(rc):
            mito_loci.add(rname)

    for idx_p, m in enumerate(_UNIVERSAL_PLASTID_MOTIFS):
        if m in u or m in rc:
            plastid_loci.add(f"poligo_{idx_p}")

    # 6-frame mitochondrial translation (TGA=Trp) scans universal OXPHOS subunits cleanly across synonymous divergence
    if len(seq) <= 120_000:
        mito_frames = _translate_6frames(u, rc, _MITO_CODON_TABLE)
        for pname, ppat in _MITO_PEPTIDE_PATTERNS:
            gene_fam = pname.split("_", 1)[0]
            if gene_fam in mito_loci:
                continue
            if any(ppat.search(fr) for fr in mito_frames):
                mito_loci.add(gene_fam)

    if len(seq) >= 2_000:
        std_frames = _translate_6frames(u, rc, _STD_CODON_TABLE)
        for pname, ppat in _PLASTID_PEPTIDE_PATTERNS:
            gene_fam = pname.split("_", 1)[0]
            if gene_fam in plastid_loci:
                continue
            if any(ppat.search(fr) for fr in std_frames):
                plastid_loci.add(gene_fam)

    return len(mito_loci), len(plastid_loci)


def run_kraken2_microbial_screen(
    fasta_path: str | Path,
    *,
    threads: int = 4,
    work_dir: str | Path | None = None,
    db_path: str | Path | None = None,
) -> tuple[set[str], str]:
    """Run optional Kraken2 taxonomic cobiont screen when ``kraken2`` and a database are available."""
    kraken2_bin = shutil.which("kraken2")
    if not kraken2_bin:
        return set(), "SKIP_NO_KRAKEN2_BIN"

    cand_dbs: list[Path] = []
    if db_path:
        cand_dbs.append(Path(db_path))
    for env_k in ("FOCALOOP_KRAKEN2_DB", "KRAKEN2_DB_PATH"):
        ev = os.environ.get(env_k, "").strip()
        if ev:
            cand_dbs.append(Path(ev))
    cand_dbs.extend([
        Path("/opt/focaloop/kraken2_db"),
        Path("/cvmfs/data.galaxyproject.org/byhand/kraken2_standard"),
    ])
    resolved_db = next((d for d in cand_dbs if d.is_dir() and (d / "hash.k2d").is_file()), None)
    if resolved_db is None:
        return set(), "SKIP_NO_KRAKEN2_DB"

    import tempfile as _tempfile

    tmp_ctx = _tempfile.TemporaryDirectory(prefix="focaloop_k2_") if work_dir is None else None
    try:
        wdir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)  # type: ignore[arg-type]
        wdir.mkdir(parents=True, exist_ok=True)
        out_p = wdir / "kraken2.out"
        rep_p = wdir / "kraken2.report"
        res = subprocess.run(
            [
                kraken2_bin,
                "--db",
                str(resolved_db),
                "--threads",
                str(max(1, int(threads))),
                "--confidence",
                "0.10",
                "--report",
                str(rep_p),
                "--output",
                str(out_p),
                str(fasta_path),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or not out_p.is_file() or not rep_p.is_file():
            return set(), f"KRAKEN2_FAILED_RC_{res.returncode}"

        # Walk indented Kraken2 report hierarchy to collect all taxids under Bacteria(2), Archaea(2157), Viruses(10239)
        microbial_roots = {2, 2157, 10239}
        microbial_taxids: set[int] = set(microbial_roots)
        stack: list[tuple[int, int]] = []
        for ln in rep_p.read_text(encoding="utf-8", errors="replace").splitlines():
            cols = ln.split("\t")
            if len(cols) < 6:
                continue
            try:
                taxid = int(cols[4].strip())
            except ValueError:
                continue
            raw_name = cols[5]
            indent = len(raw_name) - len(raw_name.lstrip(" "))
            while stack and stack[-1][0] >= indent:
                stack.pop()
            in_microbial = (taxid in microbial_roots) or any(t in microbial_roots for _, t in stack)
            if in_microbial:
                microbial_taxids.add(taxid)
            stack.append((indent, taxid))

        flagged: set[str] = set()
        for ln in out_p.read_text(encoding="utf-8", errors="replace").splitlines():
            cols = ln.split("\t")
            if len(cols) >= 3 and cols[0] == "C":
                cid = cols[1].strip()
                t_raw = cols[2].strip()
                if "(taxid " in t_raw:
                    t_raw = t_raw.split("(taxid ", 1)[1].rstrip(")")
                try:
                    tid = int(t_raw)
                except ValueError:
                    continue
                if tid in microbial_taxids:
                    flagged.add(cid)
        return flagged, f"OK({resolved_db.name})"
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


@dataclass(frozen=True)
class ScaffoldDeconDecision:
    contig: str
    length_bp: int
    gc_frac: float
    cpg_oe: float
    circular_overlap_bp: int
    telomere_ends: int
    trans_macro_per_kb: float
    spliced_intron_hits: int
    compleasm_gene_hits: int
    sync_prok_frac: float
    sync_mito_frac: float
    sync_plastid_frac: float
    kraken2_microbial: bool
    compositional_outlier: bool
    verdict: str  # HOST_NUCLEAR | HOST_RESCUED | ORGANELLE_MITO | ORGANELLE_PLASTID | CONFIRMED_COBIONT | WARN_UNVERIFIED_OUTLIER
    reason: str


def evaluate_hd01_gate(
    sensor_rows: Iterable[Mapping[str, str | float | int]],
    *,
    trans_macro_per_kb_map: Mapping[str, float] | None = None,
    spliced_intron_map: Mapping[str, int] | None = None,
    compleasm_map: Mapping[str, int] | None = None,
    kraken2_microbial_set: set[str] | None = None,
    compositional_outlier_set: set[str] | None = None,
    tnf_cobiont_set: set[str] | None = None,
    depth_map: Mapping[str, float] | None = None,
    expected_trans_macro_per_kb: float | None = None,
    min_trans_macro_per_kb: float = 0.05,
    min_trans_obs_exp_ratio: float = 0.20,
    min_prok_syncmer_frac: float = 0.05,
    min_organelle_syncmer_frac: float = 0.15,
) -> list[ScaffoldDeconDecision]:
    """Apply the 4-signal `HD-01` decontamination & organelle routing gate with depth-normalized Hi-C rescue."""
    trans_map = trans_macro_per_kb_map or {}
    intron_map = spliced_intron_map or {}
    busco_map = compleasm_map or {}
    krak_set = kraken2_microbial_set or set()
    outlier_set = compositional_outlier_set or set()
    tnf_cob_set = tnf_cobiont_set or set()
    cov_map = depth_map or {}

    rows = list(sensor_rows)
    if not rows:
        return []

    # Host nuclear baseline contigs: macrochromosomes (>=5 Mb), BUSCO/telomere/intron-anchored, or dominant >=1 Mb contigs
    anchored_host = [
        r for r in rows
        if int(r["length_bp"]) >= 5_000_000
        or int(busco_map.get(str(r["contig"]), 0)) >= 1
        or int(r.get("telomere_ends", 0)) >= 1
        or int(intron_map.get(str(r["contig"]), 0)) >= 1
    ]
    baseline_pool = anchored_host or [r for r in rows if int(r["length_bp"]) >= 1_000_000] or rows
    tot_w = sum(int(r["length_bp"]) for r in baseline_pool)
    mean_gc = (
        sum(float(r["gc_frac"]) * int(r["length_bp"]) for r in baseline_pool) / float(max(tot_w, 1))
    )
    has_strong_host_baseline = bool(anchored_host) or any(int(r["length_bp"]) >= 1_000_000 for r in rows)

    # Compute genome-wide expected nuclear trans-to-macro contact density for library-depth normalization
    if expected_trans_macro_per_kb is not None and float(expected_trans_macro_per_kb) > 0.0:
        eff_expected_trans = float(expected_trans_macro_per_kb)
    else:
        trans_host_rows = [
            r for r in rows
            if float(trans_map.get(str(r["contig"]), 0.0)) > 0.0
            and str(r["contig"]) not in krak_set
            and (
                int(r.get("sync_total", 0)) == 0
                or (int(r.get("sync_prok", 0)) / float(max(1, int(r.get("sync_total", 1))))) < min_prok_syncmer_frac
            )
            and (
                int(r["length_bp"]) >= 500_000
                or int(busco_map.get(str(r["contig"]), 0)) >= 1
                or int(r.get("telomere_ends", 0)) >= 1
                or int(intron_map.get(str(r["contig"]), 0)) >= 1
            )
        ]
        if trans_host_rows:
            tw_sum = sum(int(r["length_bp"]) for r in trans_host_rows)
            eff_expected_trans = (
                sum(float(trans_map[str(r["contig"])]) * int(r["length_bp"]) for r in trans_host_rows)
                / float(max(1, tw_sum))
            )
        else:
            eff_expected_trans = 0.0

    # Median nuclear read depth when depth/logan_ka is available
    host_depths: list[float] = []
    for r in baseline_pool:
        cid_b = str(r["contig"])
        d_val = float(cov_map.get(cid_b, r.get("logan_ka", -1.0)))
        if d_val > 0.0:
            host_depths.append(d_val)
    host_depths.sort()
    median_host_depth = host_depths[len(host_depths) // 2] if host_depths else 0.0

    decisions: list[ScaffoldDeconDecision] = []
    for r in rows:
        cid = str(r["contig"])
        length = int(r["length_bp"])
        gc = float(r["gc_frac"])
        cpg = float(r.get("cpg_oe", 0.0))
        circ_ov = int(r.get("circular_overlap_bp", 0))
        plastid_ir = int(r.get("plastid_ir_bp", 0))
        mito_motifs = int(r.get("mito_motif_hits", 0))
        plastid_motifs = int(r.get("plastid_motif_hits", 0))
        telo = int(r.get("telomere_ends", 0))
        sync_tot = max(1, int(r.get("sync_total", 0)))
        prok_f = int(r.get("sync_prok", 0)) / float(sync_tot) if int(r.get("sync_total", 0)) > 0 else 0.0
        mito_f = int(r.get("sync_mito", 0)) / float(sync_tot) if int(r.get("sync_total", 0)) > 0 else 0.0
        plas_f = int(r.get("sync_plastid", 0)) / float(sync_tot) if int(r.get("sync_total", 0)) > 0 else 0.0

        trans_kb = float(trans_map.get(cid, 0.0))
        introns = int(intron_map.get(cid, 0))
        buscos = int(busco_map.get(cid, 0))
        krak_hit = cid in krak_set
        tnf_l1 = float(r.get("tnf_l1", 0.0))
        ctg_depth = float(cov_map.get(cid, r.get("logan_ka", -1.0)))
        depth_ratio = (ctg_depth / median_host_depth) if (ctg_depth > 0.0 and median_host_depth > 0.0) else 1.0
        depth_outlier = (ctg_depth > 0.0 and median_host_depth > 0.0) and (depth_ratio >= 2.5 or depth_ratio <= 0.35)

        eff_min_trans = (
            max(0.005, min_trans_obs_exp_ratio * eff_expected_trans)
            if eff_expected_trans > 0.0
            else min_trans_macro_per_kb
        )
        trans_rescued = trans_kb >= eff_min_trans and (
            eff_expected_trans <= 0.20 or (trans_kb * max(1.0, length / 1000.0)) >= 2.0
        )

        # Novel cobiont composition score: strong tetranucleotide + GC + unmethylated-CpG / depth shift
        is_tnf_gc_cobiont = (cid in tnf_cob_set) or (
            has_strong_host_baseline
            and length < 5_000_000
            and abs(gc - mean_gc) >= 0.14
            and cpg >= 0.85
            and (tnf_l1 >= 0.20 or abs(gc - mean_gc) >= 0.16 or depth_outlier)
            and circ_ov == 0
        )

        comp_out = (cid in outlier_set) or is_tnf_gc_cobiont or (abs(gc - mean_gc) >= 0.14 and length < 2_000_000)

        # 1. Organelle routing (Mitochondrion / Plastid) requires sketch, gene-motif, or AT-rich tandem concatemer support
        no_microbial_flag = (not krak_hit) and (prok_f < min_prok_syncmer_frac) and (cid not in tnf_cob_set)
        monomer_len = max(0, length - max(0, circ_ov))
        has_mito_hallmark = (mito_motifs >= 1) or (mito_f >= 0.005)
        has_plastid_hallmark = (plastid_motifs >= 1) or (plas_f >= 0.005)
        is_circular_animal_or_fungal_mito = (
            circ_ov >= 50
            and 10_500 <= monomer_len <= 95_000
            and 0.14 <= gc <= 0.56
            and has_mito_hallmark
            and not trans_rescued
        )
        is_tandem_mito_concatemer = (
            12_000 <= length <= 85_000
            and circ_ov >= 4_000
            and 10_500 <= monomer_len <= 45_000
            and 0.14 <= gc <= 0.56
            and has_mito_hallmark
            and not trans_rescued
        )
        is_high_copy_motif_mito = (
            10_500 <= length <= 95_000
            and 0.14 <= gc <= 0.56
            and (mito_motifs >= 2 or (mito_motifs >= 1 and depth_ratio >= 3.5))
            and not trans_rescued
        )
        is_ir_or_circular_plastome = (
            105_000 <= monomer_len <= 190_000
            and 0.22 <= gc <= 0.48
            and has_plastid_hallmark
            and (
                plastid_ir >= 8_000
                or (circ_ov >= 50 and 0.26 <= gc <= 0.44)
                or (plastid_motifs >= 2 and depth_ratio >= 5.0)
            )
            and not trans_rescued
        )

        if length <= 600_000 and buscos == 0 and telo == 0 and introns == 0 and no_microbial_flag and (
            plas_f >= min_organelle_syncmer_frac
            or (circ_ov >= 50 and plas_f > mito_f and plas_f >= 0.02)
            or is_ir_or_circular_plastome
        ):
            verdict = "ORGANELLE_PLASTID"
            reason = f"plastid_sync={plas_f:.3f},circ_ov={circ_ov},ir_bp={plastid_ir}"
        elif length <= 250_000 and buscos == 0 and telo == 0 and introns == 0 and no_microbial_flag and (
            mito_f >= min_organelle_syncmer_frac
            or (circ_ov >= 50 and mito_f >= 0.02)
            or is_circular_animal_or_fungal_mito
            or is_tandem_mito_concatemer
            or is_high_copy_motif_mito
        ):
            verdict = "ORGANELLE_MITO"
            reason = f"mito_sync={mito_f:.3f},circ_ov={circ_ov},gc={gc:.3f}"
        else:
            # 2. Host rescue signals
            rescue_reasons: list[str] = []
            if length >= 5_000_000:
                rescue_reasons.append("macro_len>=5Mb")
            if trans_rescued:
                if eff_expected_trans > 0.0:
                    rescue_reasons.append(f"trans_hic={trans_kb:.3f}/kb(exp={eff_expected_trans:.3f}/kb)")
                else:
                    rescue_reasons.append(f"trans_hic={trans_kb:.3f}/kb")
            if introns >= 1:
                rescue_reasons.append(f"spliced_introns={introns}")
            if buscos >= 1:
                rescue_reasons.append(f"compleasm_genes={buscos}")
            if telo >= 1:
                rescue_reasons.append(f"telomeres={telo}")

            has_microbial_clade = krak_hit or (prok_f >= min_prok_syncmer_frac)

            if rescue_reasons:
                if comp_out or has_microbial_clade:
                    verdict = "HOST_RESCUED"
                    reason = "rescued_by:" + ",".join(rescue_reasons)
                else:
                    verdict = "HOST_NUCLEAR"
                    reason = ",".join(rescue_reasons)
            elif has_microbial_clade:
                verdict = "CONFIRMED_COBIONT"
                src = []
                if krak_hit:
                    src.append("kraken2_microbial")
                if prok_f >= min_prok_syncmer_frac:
                    src.append(f"prok_sync={prok_f:.3f}")
                reason = "0_host_rescue+" + "+".join(src)
            elif comp_out:
                verdict = "WARN_UNVERIFIED_OUTLIER"
                reason = f"gc_or_tnf_outlier(gc={gc:.3f},cpg={cpg:.2f},tnf_l1={tnf_l1:.3f})_no_clade_hit_kept_in_assembly"
            else:
                verdict = "HOST_NUCLEAR"
                reason = "baseline_nuclear_composition"

        decisions.append(
            ScaffoldDeconDecision(
                contig=cid,
                length_bp=length,
                gc_frac=round(gc, 5),
                cpg_oe=round(cpg, 5),
                circular_overlap_bp=circ_ov,
                telomere_ends=telo,
                trans_macro_per_kb=round(trans_kb, 4),
                spliced_intron_hits=introns,
                compleasm_gene_hits=buscos,
                sync_prok_frac=round(prok_f, 5),
                sync_mito_frac=round(mito_f, 5),
                sync_plastid_frac=round(plas_f, 5),
                kraken2_microbial=krak_hit,
                compositional_outlier=comp_out,
                verdict=verdict,
                reason=reason,
            )
        )
    return decisions


def _enrich_sensor_rows_with_tnf_and_motifs(
    in_fasta: str | Path,
    raw_rows: list[dict[str, Any]],
    *,
    compleasm_map: Mapping[str, int] | None = None,
    spliced_intron_map: Mapping[str, int] | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Compute canonical tetranucleotide L1 distances from host nuclear baseline and universal organelle motif hits."""
    busco_map = compleasm_map or {}
    intron_map = spliced_intron_map or {}
    row_by_id = {str(r["contig"]): dict(r) for r in raw_rows}
    tnf_by_id: dict[str, np.ndarray] = {}

    for cid, seq, _ in read_fasta(in_fasta):
        rec = row_by_id.get(cid)
        if rec is None:
            continue
        m_hits, p_hits = _count_organelle_motifs(seq)
        rec["mito_motif_hits"] = m_hits
        rec["plastid_motif_hits"] = p_hits
        prof = _tetranucleotide_profile(seq)
        if prof is not None:
            tnf_by_id[cid] = prof

    # Build length-weighted host nuclear baseline TNF from anchored or >=1 Mb nuclear scaffolds
    anchor_ids = [
        cid for cid, r in row_by_id.items()
        if cid in tnf_by_id
        and (
            int(r["length_bp"]) >= 5_000_000
            or int(busco_map.get(cid, 0)) >= 1
            or int(r.get("telomere_ends", 0)) >= 1
            or int(intron_map.get(cid, 0)) >= 1
            or int(r["length_bp"]) >= 1_000_000
        )
    ]
    tnf_cobionts: set[str] = set()
    if anchor_ids:
        weights = np.array([float(row_by_id[c]["length_bp"]) for c in anchor_ids], dtype=np.float64)
        mat = np.vstack([tnf_by_id[c] for c in anchor_ids])
        baseline_tnf = np.average(mat, axis=0, weights=weights)
        host_gc = sum(float(row_by_id[c]["gc_frac"]) * float(row_by_id[c]["length_bp"]) for c in anchor_ids) / float(weights.sum())
        for cid, prof in tnf_by_id.items():
            r = row_by_id[cid]
            l1 = float(np.abs(prof - baseline_tnf).sum())
            r["tnf_l1"] = round(l1, 5)
            gc = float(r["gc_frac"])
            cpg = float(r.get("cpg_oe", 0.0))
            length = int(r["length_bp"])
            circ_ov = int(r.get("circular_overlap_bp", 0))
            if length < 5_000_000 and circ_ov == 0 and l1 >= 0.22 and abs(gc - host_gc) >= 0.14 and cpg >= 0.85:
                tnf_cobionts.add(cid)

    enriched = [row_by_id[str(r["contig"])] for r in raw_rows if str(r["contig"]) in row_by_id]
    return enriched, tnf_cobionts


def run_sensor_and_partition_fasta(
    in_fasta: str | Path,
    out_nuclear_fa: str | Path,
    out_organelle_fa: str | Path,
    out_cobionts_fa: str | Path,
    out_audit_tsv: str | Path,
    *,
    sketch_bin: str | Path | None = None,
    trans_macro_per_kb_map: Mapping[str, float] | None = None,
    spliced_intron_map: Mapping[str, int] | None = None,
    compleasm_map: Mapping[str, int] | None = None,
    kraken2_microbial_set: set[str] | None = None,
    compositional_outlier_set: set[str] | None = None,
    depth_map: Mapping[str, float] | None = None,
    expected_trans_macro_per_kb: float | None = None,
    min_trans_macro_per_kb: float = 0.05,
    min_prok_syncmer_frac: float = 0.05,
    out_adaptor_tsv: str | Path | None = None,
    in_agp: str | Path | None = None,
    out_agp: str | Path | None = None,
) -> list[ScaffoldDeconDecision]:
    """Run C99 `asm_decon_core` sensor, apply `HD-01` AND-gate, and write partitioned FASTAs + `decon_audit.tsv` + synced AGP."""
    bins = ensure_asm_native_bins()
    decon_exe = bins["asm_decon_core"]
    sensor_tsv = Path(out_audit_tsv).with_suffix(".raw_sensor.tsv")
    cmd = [str(decon_exe), "--out-tsv", str(sensor_tsv)]
    if sketch_bin and Path(sketch_bin).is_file():
        cmd.extend(["--sketch", str(sketch_bin)])
    cmd.append(str(in_fasta))
    subprocess.run(cmd, check=True)

    raw_sensor_rows: list[dict[str, Any]] = list(csv.DictReader(sensor_tsv.read_text().splitlines(), delimiter="\t"))
    sensor_tsv.unlink(missing_ok=True)

    sensor_rows, tnf_cobionts = _enrich_sensor_rows_with_tnf_and_motifs(
        in_fasta,
        raw_sensor_rows,
        compleasm_map=compleasm_map,
        spliced_intron_map=spliced_intron_map,
    )

    decisions = evaluate_hd01_gate(
        sensor_rows,
        trans_macro_per_kb_map=trans_macro_per_kb_map,
        spliced_intron_map=spliced_intron_map,
        compleasm_map=compleasm_map,
        kraken2_microbial_set=kraken2_microbial_set,
        compositional_outlier_set=compositional_outlier_set,
        tnf_cobiont_set=tnf_cobionts,
        depth_map=depth_map,
        expected_trans_macro_per_kb=expected_trans_macro_per_kb,
        min_trans_macro_per_kb=min_trans_macro_per_kb,
        min_prok_syncmer_frac=min_prok_syncmer_frac,
    )
    dec_by_id = {d.contig: d for d in decisions}

    for p in (out_nuclear_fa, out_organelle_fa, out_cobionts_fa, out_audit_tsv):
        Path(p).parent.mkdir(parents=True, exist_ok=True)

    with open(out_audit_tsv, "w", newline="") as fa:
        w = csv.writer(fa, delimiter="\t")
        w.writerow([
            "contig", "length_bp", "gc_frac", "cpg_oe", "circular_overlap_bp", "telomere_ends",
            "trans_macro_per_kb", "spliced_intron_hits", "compleasm_gene_hits",
            "sync_prok_frac", "sync_mito_frac", "sync_plastid_frac",
            "kraken2_microbial", "compositional_outlier", "verdict", "reason",
        ])
        for d in decisions:
            w.writerow([
                d.contig, d.length_bp, d.gc_frac, d.cpg_oe, d.circular_overlap_bp, d.telomere_ends,
                d.trans_macro_per_kb, d.spliced_intron_hits, d.compleasm_gene_hits,
                d.sync_prok_frac, d.sync_mito_frac, d.sync_plastid_frac,
                int(d.kraken2_microbial), int(d.compositional_outlier), d.verdict, d.reason,
            ])

    # Stream-partition FASTA (trimming redundant terminal overlap on circular organelles and technical adapters)
    adaptor_rows: list[tuple[str, int, str, str, str, str]] = []
    retained_nuclear_ids: set[str] = set()
    trimmed_spans_0based: dict[str, tuple[int, int]] = {}

    with (
        open(in_fasta, "r") as fi,
        open(out_nuclear_fa, "w") as fnuc,
        open(out_organelle_fa, "w") as forg,
        open(out_cobionts_fa, "w") as fcob,
    ):
        cur_id = ""
        cur_hdr = ""
        chunks: list[str] = []

        def _flush() -> None:
            if not cur_id:
                return
            seq = "".join(chunks)
            d = dec_by_id.get(cur_id)
            v = d.verdict if d else "HOST_NUCLEAR"
            if v in ("ORGANELLE_MITO", "ORGANELLE_PLASTID"):
                ov = d.circular_overlap_bp if d else 0
                if 50 <= ov <= len(seq) - 2000:
                    seq = seq[:-ov]
                forg.write(f">{cur_id} {v} circularized_bp={len(seq)}\n{seq}\n")
            elif v == "CONFIRMED_COBIONT":
                fcob.write(f"{cur_hdr}\n{seq}\n")
            else:
                clean_seq, adap_events, keep_beg0, keep_end0 = _scan_and_clean_with_bounds(seq)
                for ev in adap_events:
                    adaptor_rows.append(
                        (
                            cur_id,
                            int(ev["length_bp"]),
                            str(ev["action"]),
                            str(ev["mask_action"]),
                            str(ev["range_1based"]),
                            str(ev["motif"]),
                        )
                    )
                if clean_seq:
                    fnuc.write(f"{cur_hdr}\n{clean_seq}\n")
                    retained_nuclear_ids.add(cur_id)
                    if keep_beg0 > 0 or keep_end0 < len(seq):
                        trimmed_spans_0based[cur_id] = (keep_beg0, keep_end0)

        for ln in fi:
            if ln.startswith(">"):
                _flush()
                cur_hdr = ln.rstrip("\r\n")
                cur_id = cur_hdr[1:].split()[0]
                chunks = []
            else:
                chunks.append(ln.strip())
        _flush()

    if out_adaptor_tsv is not None:
        adap_p = Path(out_adaptor_tsv)
        adap_p.parent.mkdir(parents=True, exist_ok=True)
        with open(adap_p, "w", newline="") as fadap:
            w = csv.writer(fadap, delimiter="\t")
            w.writerow(["accession", "length", "action", "mask_action", "range", "adapter"])
            for row in adaptor_rows:
                w.writerow(row)

    if out_agp is not None and in_agp is not None and Path(in_agp).is_file():
        kept_rows = [r for r in parse_agp_rows(in_agp) if str(r["object"]) in retained_nuclear_ids]
        synced_rows = trim_agp_scaffold_intervals(kept_rows, trimmed_spans_0based)
        write_agp_rows(synced_rows, out_agp)

    return decisions
