#!/usr/bin/env python3
"""Reproducible builder for the bundled MetaLoop prokaryotic 16S SSU reference catalog.

Downloads the official SILVA 138.2 SSU Ref NR99 FASTA release (CC BY 4.0) from
arb-silva.de into TMPDIR, verifies its MD5 digest when available, converts RNA
uracil bases (U -> T), filters to prokaryotic (Bacteria and Archaea) non-organelle
16S sequences of length 1,200 to 1,800 nt with fewer than 1% ambiguous bases, and
deterministically selects 1 canonical sequence per genus using general sequence
completeness and binomial nomenclature criteria only.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

SILVA_138_2_URL = (
    "https://www.arb-silva.de/fileadmin/silva_databases/release_138.2/Exports/"
    "SILVA_138.2_SSURef_NR99_tax_silva.fasta.gz"
)
SILVA_138_2_MD5_URL = SILVA_138_2_URL + ".md5"
SILVA_SEP = "\x3b"

NON_SPECIFIC_EPITHETS = frozenset(
    {
        "sp",
        "spp",
        "cf",
        "aff",
        "bacterium",
        "archaeon",
        "endosymbiont",
        "symbiont",
        "unidentified",
        "uncultured",
        "metagenome",
        "enrichment",
        "clone",
        "isolate",
    }
)
EXCLUDED_ORGANELLE_TAXA = frozenset({"Chloroplast", "Mitochondria"})
EXCLUDED_GENUS_EXACT = frozenset({"incertae sedis", "unidentified", "uncultured", "unknown", " endosymbiont"})
EXCLUDED_GENUS_PREFIXES = ("uncultured", "unidentified", "unknown")


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "focaloop-silva-builder/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_dst, "wb") as fo:
        shutil.copyfileobj(resp, fo, length=1 << 20)
    os.replace(tmp_dst, dst)


def ensure_silva_fasta(cache_dir: Path, input_fasta: Path | None = None) -> tuple[Path, str]:
    if input_fasta is not None:
        if not input_fasta.is_file():
            raise FileNotFoundError(f"Input SILVA FASTA not found: {input_fasta}")
        return input_fasta, _md5_file(input_fasta)

    cache_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = cache_dir / "SILVA_138.2_SSURef_NR99_tax_silva.fasta.gz"
    md5_path = cache_dir / "SILVA_138.2_SSURef_NR99_tax_silva.fasta.gz.md5"

    expected_md5 = ""
    if not md5_path.is_file():
        try:
            _download_file(SILVA_138_2_MD5_URL, md5_path)
        except Exception:
            pass
    if md5_path.is_file():
        parts = md5_path.read_text(encoding="utf-8", errors="replace").strip().split()
        if parts:
            expected_md5 = parts[0].strip().lower()

    if fasta_path.is_file() and fasta_path.stat().st_size > 50_000_000:
        got_md5 = _md5_file(fasta_path)
        if not expected_md5 or got_md5 == expected_md5:
            return fasta_path, got_md5

    _download_file(SILVA_138_2_URL, fasta_path)
    got_md5 = _md5_file(fasta_path)
    if expected_md5 and got_md5 != expected_md5:
        raise RuntimeError(
            f"MD5 mismatch for downloaded SILVA 138.2 FASTA (expected {expected_md5}, got {got_md5})"
        )
    return fasta_path, got_md5


def _parse_clean_binomial(species_raw: str) -> tuple[int, str]:
    words = species_raw.strip().split()
    if len(words) < 2:
        return 0, ""
    g_tok = words[0].strip()
    ep_tok = words[1].strip().rstrip(".,:")
    if (
        len(g_tok) >= 3
        and g_tok[0].isupper()
        and g_tok.replace("-", "").isalpha()
        and len(ep_tok) >= 3
        and ep_tok.isalpha()
        and ep_tok.islower()
        and ep_tok not in NON_SPECIFIC_EPITHETS
    ):
        return 1, f"{g_tok} {ep_tok}"
    return 0, ""


def build_compact_catalog(
    fasta_gz: Path,
    out_tsv_gz: Path,
    *,
    min_len: int = 1200,
    max_len: int = 1800,
    max_ambig_frac: float = 0.01,
) -> dict[str, int]:
    stats = {
        "total_records": 0,
        "prokaryotic_records": 0,
        "length_and_ambig_passing": 0,
        "canonical_genera": 0,
        "bacteria_genera": 0,
        "archaea_genera": 0,
    }
    sp_cluster_counts: dict[tuple[str, str], int] = {}

    def _iter_passing_records():
        with gzip.open(fasta_gz, "rt", encoding="utf-8", errors="replace") as fh:
            cur_hdr: str | None = None
            chunks: list[str] = []
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                if s.startswith(">"):
                    if cur_hdr is not None:
                        yield cur_hdr, "".join(chunks)
                    cur_hdr = s[1:]
                    chunks = []
                else:
                    chunks.append(s)
            if cur_hdr is not None:
                yield cur_hdr, "".join(chunks)

    # Pass 1: count valid binomial species cluster sizes per genus across SILVA 138.2
    for hdr, raw_seq in _iter_passing_records():
        stats["total_records"] += 1
        parts = hdr.split(None, 1)
        if len(parts) < 2:
            continue
        tax = [t.strip() for t in parts[1].split(SILVA_SEP) if t.strip()]
        if len(tax) < 6:
            continue
        kingdom = tax[0]
        if kingdom not in ("Bacteria", "Archaea"):
            continue
        if any(t in EXCLUDED_ORGANELLE_TAXA for t in tax[:5]):
            continue
        stats["prokaryotic_records"] += 1

        genus = tax[5]
        gl = genus.lower().strip()
        if not gl or gl in EXCLUDED_GENUS_EXACT or gl.startswith(EXCLUDED_GENUS_PREFIXES):
            continue
        dna = raw_seq.upper().replace("U", "T")
        ln = len(dna)
        if ln < min_len or ln > max_len:
            continue
        acgt = dna.count("A") + dna.count("C") + dna.count("G") + dna.count("T")
        ambig = ln - acgt
        if ambig >= max_ambig_frac * ln:
            continue
        stats["length_and_ambig_passing"] += 1
        sp_raw = tax[6] if len(tax) >= 7 else ""
        has_binom, clean_sp = _parse_clean_binomial(sp_raw)
        if has_binom and clean_sp:
            key = (f"{kingdom}|{genus}", clean_sp)
            sp_cluster_counts[key] = sp_cluster_counts.get(key, 0) + 1

    # Pass 2: deterministically pick 1 canonical full-length unambiguous representative per genus
    best_by_genus: dict[str, tuple[tuple[int, int, int, int, int, int], str, list[str], str, str, str]] = {}
    for hdr, raw_seq in _iter_passing_records():
        parts = hdr.split(None, 1)
        if len(parts) < 2:
            continue
        acc = parts[0].strip()
        tax = [t.strip() for t in parts[1].split(SILVA_SEP) if t.strip()]
        if len(tax) < 6:
            continue
        kingdom = tax[0]
        if kingdom not in ("Bacteria", "Archaea"):
            continue
        if any(t in EXCLUDED_ORGANELLE_TAXA for t in tax[:5]):
            continue
        genus = tax[5]
        gl = genus.lower().strip()
        if not gl or gl in EXCLUDED_GENUS_EXACT or gl.startswith(EXCLUDED_GENUS_PREFIXES):
            continue
        dna = raw_seq.upper().replace("U", "T")
        ln = len(dna)
        if ln < min_len or ln > max_len:
            continue
        acgt = dna.count("A") + dna.count("C") + dna.count("G") + dna.count("T")
        ambig = ln - acgt
        if ambig >= max_ambig_frac * ln:
            continue

        sp_raw = tax[6] if len(tax) >= 7 else ""
        has_binom, clean_sp = _parse_clean_binomial(sp_raw)
        genus_key = f"{kingdom}|{genus}"
        sp_cnt = sp_cluster_counts.get((genus_key, clean_sp), 0) if has_binom else 0
        # Canonical complete prokaryotic 16S length (1,460..1,565 nt) avoids untrimmed genomic flank outliers
        is_canonical_16s = 1 if (1460 <= ln <= 1565) else 0
        is_curated_acc = 1 if acc[:2] in ("CP", "NC", "AP", "BA", "AE", "NR") else 0
        rank_key = (has_binom, is_canonical_16s, sp_cnt, -ambig, is_curated_acc, -abs(ln - 1538))

        prev = best_by_genus.get(genus_key)
        if prev is None or rank_key > prev[0] or (rank_key == prev[0] and acc < prev[1]):
            best_by_genus[genus_key] = (rank_key, acc, tax[:5], genus, clean_sp, dna)

    ordered = sorted(
        best_by_genus.values(),
        key=lambda item: (item[2][0], item[2][1], item[2][2], item[2][3], item[2][4], item[3], item[1]),
    )
    out_tsv_gz.parent.mkdir(parents=True, exist_ok=True)
    with open(out_tsv_gz, "wb") as raw_out:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, compresslevel=9, mtime=0) as gz_out:
            gz_out.write(b"taxon_id\tKingdom\tPhylum\tClass\tOrder\tFamily\tGenus\tSpecies\tsequence\n")
            for _, acc, lin5, genus, clean_sp, dna in ordered:
                if lin5[0] == "Bacteria":
                    stats["bacteria_genera"] += 1
                else:
                    stats["archaea_genera"] += 1
                row = "\t".join([acc, *lin5, genus, clean_sp, dna]) + "\n"
                gz_out.write(row.encode("utf-8"))

    stats["canonical_genera"] = len(ordered)
    return stats


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    default_out = repo_root / "focaloop" / "metaloop" / "data" / "silva_ssu_compact.tsv.gz"
    default_tmp = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=default_out, help="Output gzipped TSV path")
    ap.add_argument("--cache-dir", type=Path, default=default_tmp, help="Download cache directory (defaults to TMPDIR)")
    ap.add_argument("--input-fasta", type=Path, default=None, help="Optional pre-downloaded SILVA 138.2 FASTA.gz")
    ap.add_argument("--min-len", type=int, default=1200)
    ap.add_argument("--max-len", type=int, default=1800)
    ap.add_argument("--max-ambig-frac", type=float, default=0.01)
    args = ap.parse_args()

    fasta_path, md5_hex = ensure_silva_fasta(args.cache_dir.resolve(), args.input_fasta)
    stats = build_compact_catalog(
        fasta_path,
        args.output.resolve(),
        min_len=args.min_len,
        max_len=args.max_len,
        max_ambig_frac=args.max_ambig_frac,
    )
    out_sz_kb = args.output.stat().st_size / 1024.0
    print(
        f"Built {args.output} ({out_sz_kb:.1f} KiB, source_md5={md5_hex}): "
        f"total={stats['total_records']}, prokaryotic={stats['prokaryotic_records']}, "
        f"filtered={stats['length_and_ambig_passing']}, canonical_genera={stats['canonical_genera']} "
        f"(Bacteria={stats['bacteria_genera']}, Archaea={stats['archaea_genera']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
