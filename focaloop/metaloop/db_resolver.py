"""Two-tier reference resolver for MetaLoop: CVMFS .loc tables first, external compact catalogs second."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import os
from pathlib import Path
import shutil
import warnings

from ..data_assets import get_metaloop_data_dir, resolve_data_asset
from . import secure_user_cache_dir

DATA_DIR = Path(__file__).resolve().parent / "data"
_WARNED_COMPACT_LABELS: set[str] = set()


def resolve_metaloop_data_asset(filename: str, *, required: bool = True, auto_download: bool | None = None) -> Path | None:
    """Resolve a MetaLoop reference data asset via `focaloop.data_assets`."""
    key = filename if "/" in filename else f"metaloop/{filename}"
    return resolve_data_asset(key, auto_download=auto_download, required=required)


def get_effective_data_dir(*, auto_download: bool = False) -> Path:
    """Return the active MetaLoop data directory (external asset dir if present, else legacy DATA_DIR)."""
    resolved = get_metaloop_data_dir(auto_download=auto_download)
    return resolved if resolved is not None else DATA_DIR


def _warn_compact_fallback(label: str, detail: str) -> None:
    if label not in _WARNED_COMPACT_LABELS:
        _WARNED_COMPACT_LABELS.add(label)
        warnings.warn(
            f"MetaLoop reference notice - using compact bundled catalog {label} ({detail}). "
            "Mount CVMFS or supply an explicit database for full-breadth production classification.",
            RuntimeWarning,
            stacklevel=2,
        )

CVMFS_LOC_DIRS = (
    Path("/cvmfs/data.galaxyproject.org/byhand/location"),
    Path("/cvmfs/data.galaxyproject.org/managed/location"),
)


@dataclass(frozen=True)
class ResolvedReference:
    role: str
    tier: str  # "cvmfs_loc" | "history" | "bundled_compact" | "cache"
    label: str
    path: Path


def get_db_cache_dir() -> Path:
    raw_cfg = os.environ.get("FOCALOOP_DB_CACHE_DIR", "").strip()
    if raw_cfg:
        p = Path(raw_cfg)
        p.mkdir(mode=0o700, parents=True, exist_ok=True)
        return p
    return secure_user_cache_dir("focaloop_metaloop_db")


def parse_loc_table(loc_path: Path) -> list[tuple[str, ...]]:
    rows: list[tuple[str, ...]] = []
    if not loc_path.is_file():
        return rows
    for ln in loc_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        rows.append(tuple(s.split("\t")))
    return rows


def _pick_file_in_dir(d: Path, suffixes: tuple[str, ...], exact_names: tuple[str, ...] = ()) -> Path | None:
    if d.is_file():
        return d
    if not d.is_dir():
        return None
    for nm in exact_names:
        cand = d / nm
        if cand.is_file():
            return cand
    for suf in suffixes:
        hits = sorted(p for p in d.rglob(f"*{suf}") if p.is_file())
        if hits:
            return hits[0]
    return None


def find_cvmfs_loc_entry(table_name: str, key_hint: str = "") -> ResolvedReference | None:
    env_loc_dir = os.environ.get("FOCALOOP_LOC_DIR", "").strip()
    search_dirs = ([Path(env_loc_dir)] if env_loc_dir else []) + list(CVMFS_LOC_DIRS)
    hint_low = key_hint.strip().lower()

    for base in search_dirs:
        loc_file = base / f"{table_name}.loc"
        for cols in parse_loc_table(loc_file):
            if len(cols) < 2:
                continue
            val_id = cols[0]
            if hint_low and hint_low not in " ".join(cols).lower():
                continue
            cand_path: Path | None = None
            for col in reversed(cols[1:]):
                c_str = col.strip()
                if (c_str.startswith("/") or "/" in c_str) and "," not in c_str:
                    p = Path(c_str)
                    if p.exists():
                        cand_path = p
                        break
            if cand_path is None:
                continue
            if table_name == "dada2_taxonomy" and cand_path.name.endswith(".species"):
                continue
            return ResolvedReference(
                role=table_name,
                tier="cvmfs_loc",
                label=val_id,
                path=cand_path,
            )
    return None


_NUC_IUPAC_CHARS = frozenset("ACGTUNRYSWKMBDHV")
_PROTEIN_ONLY_CHARS = frozenset("EFILPQZ*")


def _open_head_lines(path: Path, max_lines: int = 80) -> list[str]:
    with open(path, "rb") as raw_fh:
        magic = raw_fh.read(2)
    opener = gzip.open if magic == b"\x1f\x8b" else open
    out: list[str] = []
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for _ in range(max_lines):
            ln = fh.readline()
            if not ln:
                break
            out.append(ln.rstrip("\r\n"))
    return out


def _validate_nucleotide_fasta(path: Path, *, role: str) -> list[str]:
    """Verify candidate file is a nucleotide FASTA (never a protein .faa / AMRProt FASTA) and return first headers."""
    low_name = path.name.lower()
    if low_name.startswith("amrprot") or low_name.endswith((".faa", ".faa.gz", ".pep", ".pep.gz")):
        raise ValueError(
            f"Candidate {role} reference {path} is a protein amino-acid FASTA rather than a nucleotide reference"
        )
    lines = _open_head_lines(path, max_lines=80)
    headers: list[str] = []
    seq_chars: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith(">"):
            headers.append(s[1:].strip())
        elif headers and len(seq_chars) < 500:
            for ch in s.upper():
                if not ch.isspace() and ch != "-":
                    seq_chars.append(ch)
                    if len(seq_chars) >= 500:
                        break
    if not headers or not seq_chars:
        raise ValueError(f"Candidate {role} reference {path} does not contain valid FASTA sequences")
    n_tot = len(seq_chars)
    n_prot = sum(1 for c in seq_chars if c in _PROTEIN_ONLY_CHARS)
    n_nuc = sum(1 for c in seq_chars if c in _NUC_IUPAC_CHARS)
    n_acgtu = sum(1 for c in seq_chars if c in "ACGTUN")
    if n_prot > max(1, int(0.02 * n_tot)) or n_nuc < int(0.90 * n_tot) or n_acgtu < int(0.75 * n_tot):
        raise ValueError(
            f"Candidate {role} reference {path} contains amino-acid protein sequence rather than nucleotide sequence"
        )
    return headers


def _is_protein_amr_filename(path: Path) -> bool:
    nm = path.name.lower()
    return (
        nm.startswith(("amrprot", "prot"))
        or ".faa" in nm
        or nm.endswith((".pep", ".pep.gz", ".pin", ".phr", ".psq", ".pdb", ".pot", ".ptf", ".pto"))
    )


def _pick_amr_cds_in_path(target: Path, *, role: str, strict_explicit: bool) -> Path | None:
    amr_exact = (
        "AMR_CDS.fa",
        "AMR_CDS.fna",
        "AMR_CDS.fasta",
        "AMR_CDS",
        "AMR_CDS.fa.gz",
        "AMR_CDS.fna.gz",
        "AMR_CDS.fasta.gz",
        "AMR_CDS.gz",
        "sequences",
        "all.fsa",
    )
    amr_suffixes = (".fasta.gz", ".fa.gz", ".fna.gz", ".fsa", ".fasta", ".fa", ".fna")
    if target.is_file():
        _validate_nucleotide_fasta(target, role=role)
        return target
    if not target.is_dir():
        return None

    search_roots: list[Path] = [target]
    latest_dir = target / "latest"
    if latest_dir.is_dir():
        search_roots.append(latest_dir)
    sub_dirs = sorted(
        (d for d in target.iterdir() if d.is_dir() and d.name != "latest"),
        key=lambda d: d.name,
        reverse=True,
    )
    search_roots.extend(sub_dirs)

    saw_protein_only = False
    for root_d in search_roots:
        for nm in amr_exact:
            cand = root_d / nm
            if cand.is_file() and not _is_protein_amr_filename(cand):
                try:
                    _validate_nucleotide_fasta(cand, role=role)
                    return cand
                except ValueError:
                    saw_protein_only = True

    for suf in amr_suffixes:
        for cand in sorted(p for p in target.rglob(f"*{suf}") if p.is_file()):
            if _is_protein_amr_filename(cand):
                saw_protein_only = True
                continue
            try:
                _validate_nucleotide_fasta(cand, role=role)
                return cand
            except ValueError:
                saw_protein_only = True

    if strict_explicit:
        if saw_protein_only or any(_is_protein_amr_filename(p) for p in target.rglob("*") if p.is_file()):
            raise ValueError(
                f"Requested {role} reference directory {target} contains protein sequences (such as AMRProt) "
                "without a nucleotide AMR_CDS FASTA"
            )
        raise ValueError(f"Requested {role} reference directory {target} has no nucleotide FASTA files")
    return None


def resolve_amplicon_taxonomy_db(
    explicit_fasta: str | Path | None = None,
    loc_key: str = "",
    marker_type: str = "ssu",  # "ssu" | "lsu" | "its_unite" | "its_itsonedb"
) -> ResolvedReference:
    amp_suffixes = (".tsv.gz", ".tsv", ".tabular", ".fa.gz", ".fasta.gz", ".fna.gz", ".fa", ".fasta", ".fna", ".taxonomy")
    if explicit_fasta and str(explicit_fasta).strip():
        p = Path(explicit_fasta)
        if not p.exists():
            raise FileNotFoundError(f"Requested amplicon taxonomy database does not exist: {p}")
        if p.is_file() and p.name.lower().endswith((".syldb", ".sylsp", ".k2d")):
            raise ValueError(
                f"Shotgun sketch or k-mer index {p} cannot be used as an amplicon taxonomy database"
            )
        if p.is_dir() and (
            (p / "hash.k2d").is_file()
            or (p / "ktaxonomy.tsv").is_file()
            or any(p.glob("*.syldb"))
            or any(p.glob("*.sylsp"))
            or any(p.glob("*.k2d"))
        ):
            raise ValueError(
                f"Shotgun Kraken2 or Sylph database directory {p} cannot be used as an amplicon taxonomy database"
            )
        f = _pick_file_in_dir(p, amp_suffixes)
        if f is None:
            raise ValueError(f"Requested amplicon taxonomy database has no recognized FASTA or TSV files: {p}")
        low_f = f.name.lower()
        if low_f.endswith((".tsv", ".tsv.gz", ".tabular", ".taxonomy")):
            head_lns = _open_head_lines(f, max_lines=5)
            first_ln = head_lns[0] if head_lns else ""
            cols = [c.strip() for c in first_ln.split("\t")]
            if "|\t" in first_ln or "sequence" not in cols:
                raise ValueError(
                    f"Tabular amplicon taxonomy reference {f} must contain a tab-delimited 'sequence' column"
                )
        else:
            hdrs = _validate_nucleotide_fasta(f, role="amplicon_taxonomy")
            if hdrs and sum(1 for h in hdrs if "|SGB" in h or ("|s__" in h and "\x3b" not in h)) > len(hdrs) // 2:
                raise ValueError(
                    f"Shotgun species-marker FASTA {f} cannot be used as an amplicon rRNA/ITS taxonomy reference"
                )
        return ResolvedReference("amplicon_taxonomy", "history", p.stem, f)

    default_hints = {
        "ssu": "silva",
        "lsu": "lsu",
        "its_unite": "unite",
        "its_itsonedb": "its",
    }
    hint = loc_key or default_hints.get(marker_type, marker_type)
    for tbl in ("dada2_taxonomy", "qiime_taxonomy", "mapseq_db"):
        hit = find_cvmfs_loc_entry(tbl, hint)
        if hit is not None:
            f = _pick_file_in_dir(hit.path, amp_suffixes)
            if f is not None and not f.name.endswith(".species"):
                return ResolvedReference(hit.role, hit.tier, hit.label, f)

    fname_map = {
        "ssu": "silva_ssu_compact.tsv.gz",
        "lsu": "silva_lsu_compact.tsv.gz",
        "its_unite": "unite_its_compact.tsv.gz",
        "its_itsonedb": "itsonedb_compact.tsv.gz",
    }
    honest_label_map = {
        "ssu": "compact_silva_138.2_ssu",
        "lsu": "compact_ncbi_refseq_lsu",
        "its_unite": "compact_ncbi_refseq_its",
        "its_itsonedb": "compact_ncbi_refseq_its1",
    }
    fname = fname_map.get(marker_type, "silva_ssu_compact.tsv.gz")
    lbl = f"bundled:{honest_label_map.get(marker_type, 'compact_silva_138.2_ssu')}"
    desc = "compact SILVA 138.2 SSU genus catalog" if marker_type == "ssu" else "compact NCBI RefSeq rRNA/ITS subset"
    _warn_compact_fallback(lbl, desc)
    resolved_path = resolve_metaloop_data_asset(fname, required=True)
    assert resolved_path is not None
    return ResolvedReference(
        role="amplicon_taxonomy",
        tier="bundled_compact",
        label=lbl,
        path=resolved_path,
    )


def resolve_amr_vf_db(
    explicit_fasta: str | Path | None = None,
    loc_key: str = "",
    panel: str = "amr",  # "amr" | "vfdb" | "plasmid" | "functional"
) -> ResolvedReference:
    if explicit_fasta and str(explicit_fasta).strip():
        p = Path(explicit_fasta)
        if not p.exists():
            raise FileNotFoundError(f"Requested {panel} reference database does not exist: {p}")
        f = _pick_amr_cds_in_path(p, role=panel, strict_explicit=True)
        if f is not None:
            return ResolvedReference(panel, "history", p.stem, f)

    loc_tables_by_panel = {
        "amr": ("amrfinderplus_versioned_database", "amrfinderplus_database", "abricate_databases"),
        "vfdb": ("abricate_databases",),
        "plasmid": ("plasmidfinder_database", "abricate_databases"),
        "functional": (),
    }
    for tbl in loc_tables_by_panel.get(panel, ()):
        hit = find_cvmfs_loc_entry(tbl, loc_key or panel)
        if hit is not None:
            f = _pick_amr_cds_in_path(hit.path, role=panel, strict_explicit=False)
            if f is not None:
                return ResolvedReference(panel, hit.tier, hit.label, f)

    fname_map = {
        "amr": "amr_argnorm_compact.fasta.gz",
        "vfdb": "vfdb_core_compact.fasta.gz",
        "plasmid": "plasmid_replicons_compact.fasta.gz",
        "functional": "functional_pathways_compact.fasta.gz",
    }
    honest_panel_map = {
        "amr": "compact_amr_aro",
        "vfdb": "compact_vfdb_core",
        "plasmid": "compact_plasmid_replicons",
        "functional": "compact_housekeeping_markers_22cat",
    }
    lbl = f"bundled:{honest_panel_map.get(panel, panel)}"
    resolved_path = resolve_metaloop_data_asset(fname_map.get(panel, "amr_argnorm_compact.fasta.gz"), required=True)
    assert resolved_path is not None
    return ResolvedReference(
        role=panel,
        tier="bundled_compact",
        label=lbl,
        path=resolved_path,
    )


def _available_ram_bytes() -> int:
    limits: list[int] = []
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        if isinstance(pages, int) and isinstance(psize, int) and pages > 0 and psize > 0:
            limits.append(pages * psize)
    except (ValueError, OSError, AttributeError):
        pass
    for cg_path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        p = Path(cg_path)
        if p.is_file():
            try:
                raw = p.read_text(encoding="ascii", errors="ignore").strip()
                if raw and raw != "max":
                    val = int(raw)
                    if 0 < val < (1 << 60):
                        limits.append(val)
            except (ValueError, OSError):
                pass
    return min(limits) if limits else 16 * (1024**3)


def _find_memory_safe_kraken2_entry(key_hint: str = "") -> ResolvedReference | None:
    env_loc_dir = os.environ.get("FOCALOOP_LOC_DIR", "").strip()
    search_dirs = ([Path(env_loc_dir)] if env_loc_dir else []) + list(CVMFS_LOC_DIRS)
    hint_low = key_hint.strip().lower()
    avail = _available_ram_bytes()
    # In automatic mode (no explicit key_hint), cap auto-selected CVMFS Kraken2 DBs at min(55% RAM, 24 GiB)
    # so 200+ GB core_nt/pluspf tables never trigger Kraken2 exit-71 OOM/mmap failures on 48 GB compute nodes.
    max_hash_bytes = int(avail * 0.70) if hint_low else min(int(avail * 0.55), 24 * (1024**3))

    candidates: list[tuple[int, ResolvedReference]] = []
    for base in search_dirs:
        loc_file = base / "kraken2_databases.loc"
        for cols in parse_loc_table(loc_file):
            if len(cols) < 2:
                continue
            val_id = cols[0]
            cand_path = Path(cols[-1])
            if hint_low and hint_low not in " ".join(cols).lower():
                continue
            hfile = cand_path / "hash.k2d"
            if cand_path.is_dir() and hfile.is_file():
                try:
                    hsize = hfile.stat().st_size
                except OSError:
                    continue
                if hsize <= max_hash_bytes:
                    candidates.append(
                        (
                            hsize,
                            ResolvedReference(
                                role="kraken2_databases",
                                tier="cvmfs_loc",
                                label=val_id,
                                path=cand_path,
                            ),
                        )
                    )
    if not candidates:
        return None
    # Prefer largest database that safely fits within the memory cap
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def resolve_shotgun_sketch_db(
    explicit_db: str | Path | None = None,
    loc_key: str = "",
) -> ResolvedReference:
    if explicit_db and str(explicit_db).strip():
        p = Path(explicit_db)
        if not p.exists():
            raise FileNotFoundError(f"Requested shotgun taxonomy database does not exist: {p}")
        if p.is_file() and p.name.lower().endswith((".tsv", ".tsv.gz", ".tabular", ".taxonomy", ".qza")):
            raise ValueError(
                f"Amplicon tabular taxonomy or QIIME archive {p} cannot be used as a shotgun taxonomy database"
            )
        if p.is_dir() and (p / "hash.k2d").is_file():
            return ResolvedReference("shotgun_taxonomy", "history", p.name, p)
        f = _pick_file_in_dir(p, (".syldb", ".sylsp", ".fasta.gz", ".fa.gz", ".fna.gz", ".fasta", ".fa", ".fna"))
        if f is not None:
            if f.suffix.lower() not in (".syldb", ".sylsp"):
                hdrs = _validate_nucleotide_fasta(f, role="shotgun_taxonomy")
                amplicon_hdr_hits = sum(
                    1
                    for h in hdrs
                    if h.count("\x3b") >= 2
                    or "16s ribosomal rna" in h.lower()
                    or "18s ribosomal rna" in h.lower()
                    or "internal transcribed spacer" in h.lower()
                )
                if hdrs and amplicon_hdr_hits > len(hdrs) // 2:
                    raise ValueError(
                        f"Amplicon rRNA/ITS taxonomy FASTA {f} cannot be used as a shotgun taxonomy database"
                    )
            return ResolvedReference("shotgun_taxonomy", "history", p.stem, f)
        raise ValueError(f"Requested shotgun taxonomy database has no recognized Kraken2, Sylph, or FASTA files: {p}")

    has_sylph = shutil.which("sylph") is not None
    has_kraken2 = shutil.which("kraken2") is not None
    for tbl in ("sylph_databases", "kraken2_databases", "metaphlan_databases"):
        if tbl == "sylph_databases" and not has_sylph:
            continue
        if tbl == "kraken2_databases":
            if not has_kraken2:
                continue
            k2_hit = _find_memory_safe_kraken2_entry(loc_key)
            if k2_hit is not None:
                return k2_hit
            continue
        hit = find_cvmfs_loc_entry(tbl, loc_key)
        if hit is not None:
            if hit.path.is_dir() and (hit.path / "hash.k2d").is_file():
                if not has_kraken2:
                    continue
                return hit
            f = _pick_file_in_dir(hit.path, (".syldb", ".sylsp", ".fasta.gz", ".fa.gz", ".fna.gz", ".fasta", ".fa", ".fna"))
            if f is not None:
                if f.suffix in (".syldb", ".sylsp") and not has_sylph:
                    continue
                return ResolvedReference(hit.role, hit.tier, hit.label, f)

    lbl = "bundled:compact_refseq_markers_73sp"
    _warn_compact_fallback(lbl, "73-species prokaryotic marker panel")
    resolved_path = resolve_metaloop_data_asset("shotgun_species_markers.fasta.gz", required=True)
    assert resolved_path is not None
    return ResolvedReference(
        role="shotgun_taxonomy",
        tier="bundled_compact",
        label=lbl,
        path=resolved_path,
    )


def resolve_host_genome_fasta(
    explicit_fasta: str | Path | None = None,
    host_dbkey: str = "",
) -> Path | None:
    fa_suffixes = (".fa", ".fasta", ".fna", ".fa.gz", ".fasta.gz", ".fna.gz")
    if explicit_fasta and Path(explicit_fasta).exists():
        f = _pick_file_in_dir(Path(explicit_fasta), fa_suffixes)
        if f is not None:
            return f

    dbk = host_dbkey.strip()
    if not dbk:
        for default_human_key in ("hg38", "GRCh38", "hg19"):
            hit = find_cvmfs_loc_entry("all_fasta", default_human_key)
            if hit is not None:
                f = _pick_file_in_dir(hit.path, fa_suffixes)
                if f is not None:
                    return f
        return None

    candidate_keys = [dbk]
    if dbk.lower() in ("hg38", "grch38", "human", "homo_sapiens"):
        for alias in ("hg38", "hg38canon", "GRCh38"):
            if alias not in candidate_keys:
                candidate_keys.append(alias)

    for key_q in candidate_keys:
        hit = find_cvmfs_loc_entry("all_fasta", key_q)
        if hit is not None:
            f = _pick_file_in_dir(hit.path, fa_suffixes)
            if f is not None:
                return f

    env_gdir = os.environ.get("FOCALOOP_GENOME_CACHE", "").strip()
    if env_gdir:
        gbase = Path(env_gdir)
        for key_q in candidate_keys:
            sub_dir = gbase / key_q
            if sub_dir.is_dir():
                f = _pick_file_in_dir(sub_dir, fa_suffixes)
                if f is not None:
                    return f
            for suf in fa_suffixes:
                cand = gbase / f"{key_q}{suf}"
                if cand.is_file():
                    return cand
    return None


def resolve_gtdbtk_db_dir(loc_key: str = "") -> Path | None:
    env_gtdb = os.environ.get("GTDBTK_DATA_PATH", "").strip()
    if env_gtdb and Path(env_gtdb).is_dir():
        return Path(env_gtdb)
    hit = find_cvmfs_loc_entry("gtdbtk_databases", loc_key)
    if hit is not None and hit.path.is_dir():
        return hit.path
    return None
