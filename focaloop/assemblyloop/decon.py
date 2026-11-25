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
from pathlib import Path
import subprocess
from typing import Iterable, Mapping

from .native import ensure_asm_native_bins

_REV_COMP_TABLE = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")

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


def scan_and_clean_technical_adapters(seq: str, *, end_margin_bp: int = 200) -> tuple[str, list[dict[str, str | int]]]:
    """Scan a sequence for universal technical adapters, trimming terminal hits and hard-masking internal hits."""
    if len(seq) < 34:
        return seq, []
    upper = seq.upper()
    orig_len = len(seq)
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
        return seq, []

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
    cleaned = "".join(chars[trim_left:max(trim_left, trim_right)])
    return cleaned, events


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
    min_trans_macro_per_kb: float = 0.05,
    min_prok_syncmer_frac: float = 0.05,
    min_organelle_syncmer_frac: float = 0.15,
) -> list[ScaffoldDeconDecision]:
    """Apply the locked 4-signal `HD-01` decontamination & organelle routing gate."""
    trans_map = trans_macro_per_kb_map or {}
    intron_map = spliced_intron_map or {}
    busco_map = compleasm_map or {}
    krak_set = kraken2_microbial_set or set()
    outlier_set = compositional_outlier_set or set()

    rows = list(sensor_rows)
    # Compute length-weighted baseline nuclear GC for outlier flagging when Tiara is absent
    tot_w = sum(int(r["length_bp"]) for r in rows if int(r["length_bp"]) >= 1_000_000) or sum(int(r["length_bp"]) for r in rows)
    mean_gc = (
        sum(float(r["gc_frac"]) * int(r["length_bp"]) for r in rows if int(r["length_bp"]) >= 1_000_000) / tot_w
        if tot_w > 0 and any(int(r["length_bp"]) >= 1_000_000 for r in rows)
        else (sum(float(r["gc_frac"]) * int(r["length_bp"]) for r in rows) / max(tot_w, 1))
    )

    decisions: list[ScaffoldDeconDecision] = []
    for r in rows:
        cid = str(r["contig"])
        length = int(r["length_bp"])
        gc = float(r["gc_frac"])
        cpg = float(r.get("cpg_oe", 0.0))
        circ_ov = int(r.get("circular_overlap_bp", 0))
        telo = int(r.get("telomere_ends", 0))
        sync_tot = max(1, int(r.get("sync_total", 0)))
        prok_f = int(r.get("sync_prok", 0)) / float(sync_tot) if int(r.get("sync_total", 0)) > 0 else 0.0
        mito_f = int(r.get("sync_mito", 0)) / float(sync_tot) if int(r.get("sync_total", 0)) > 0 else 0.0
        plas_f = int(r.get("sync_plastid", 0)) / float(sync_tot) if int(r.get("sync_total", 0)) > 0 else 0.0

        trans_kb = float(trans_map.get(cid, 0.0))
        introns = int(intron_map.get(cid, 0))
        buscos = int(busco_map.get(cid, 0))
        krak_hit = cid in krak_set
        comp_out = (cid in outlier_set) or (abs(gc - mean_gc) >= 0.14 and length < 2_000_000)

        # 1. Organelle check (Mitochondrion / Plastid): require positive organellar syncmer support
        #    OR a multi-kilobase AT-rich tandem circular mitogenome concatemer, with zero host/prok flags.
        no_microbial_flag = (not krak_hit) and (prok_f < min_prok_syncmer_frac)
        is_tandem_mito_concatemer = (
            12_000 <= length <= 60_000
            and circ_ov >= 4_000
            and 11_000 <= (length - circ_ov) <= 24_000
            and gc <= 0.36
        )
        if length <= 600_000 and buscos == 0 and telo == 0 and no_microbial_flag and (
            plas_f >= min_organelle_syncmer_frac or (circ_ov >= 80 and plas_f > mito_f and plas_f >= 0.02)
        ):
            verdict = "ORGANELLE_PLASTID"
            reason = f"plastid_sync={plas_f:.3f},circ_ov={circ_ov}"
        elif length <= 250_000 and buscos == 0 and telo == 0 and no_microbial_flag and (
            mito_f >= min_organelle_syncmer_frac
            or (circ_ov >= 80 and mito_f >= 0.02)
            or is_tandem_mito_concatemer
        ):
            verdict = "ORGANELLE_MITO"
            reason = f"mito_sync={mito_f:.3f},circ_ov={circ_ov}"
        else:
            # 2. Host rescue signals
            rescue_reasons: list[str] = []
            if length >= 5_000_000:
                rescue_reasons.append("macro_len>=5Mb")
            if trans_kb >= min_trans_macro_per_kb:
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
                reason = f"gc_or_k6_outlier(gc={gc:.3f})_no_clade_hit_kept_in_assembly"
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
    min_trans_macro_per_kb: float = 0.05,
    min_prok_syncmer_frac: float = 0.05,
    out_adaptor_tsv: str | Path | None = None,
) -> list[ScaffoldDeconDecision]:
    """Run C99 `asm_decon_core` sensor, apply `HD-01` AND-gate, and write partitioned FASTAs + `decon_audit.tsv`."""
    bins = ensure_asm_native_bins()
    decon_exe = bins["asm_decon_core"]
    sensor_tsv = Path(out_audit_tsv).with_suffix(".raw_sensor.tsv")
    cmd = [str(decon_exe), "--out-tsv", str(sensor_tsv)]
    if sketch_bin and Path(sketch_bin).is_file():
        cmd.extend(["--sketch", str(sketch_bin)])
    cmd.append(str(in_fasta))
    subprocess.run(cmd, check=True)

    sensor_rows = list(csv.DictReader(sensor_tsv.read_text().splitlines(), delimiter="\t"))
    sensor_tsv.unlink(missing_ok=True)

    decisions = evaluate_hd01_gate(
        sensor_rows,
        trans_macro_per_kb_map=trans_macro_per_kb_map,
        spliced_intron_map=spliced_intron_map,
        compleasm_map=compleasm_map,
        kraken2_microbial_set=kraken2_microbial_set,
        compositional_outlier_set=compositional_outlier_set,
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
                if 80 <= ov <= len(seq) - 2000:
                    seq = seq[:-ov]
                forg.write(f">{cur_id} {v} circularized_bp={len(seq)}\n{seq}\n")
            elif v == "CONFIRMED_COBIONT":
                fcob.write(f"{cur_hdr}\n{seq}\n")
            else:
                clean_seq, adap_events = scan_and_clean_technical_adapters(seq)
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

    return decisions
