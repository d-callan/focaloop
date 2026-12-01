"""Two-tier reference resolver for MetaLoop: CVMFS .loc tables first, bundled compact catalogs second."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import warnings

from . import secure_user_cache_dir

DATA_DIR = Path(__file__).resolve().parent / "data"
_WARNED_COMPACT_LABELS: set[str] = set()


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


def resolve_amplicon_taxonomy_db(
    explicit_fasta: str | Path | None = None,
    loc_key: str = "",
    marker_type: str = "ssu",  # "ssu" | "lsu" | "its_unite" | "its_itsonedb"
) -> ResolvedReference:
    amp_suffixes = (".taxonomy", ".tsv.gz", ".tsv", ".fa.gz", ".fasta.gz", ".fna.gz", ".fa", ".fasta", ".fna")
    if explicit_fasta and str(explicit_fasta).strip():
        p = Path(explicit_fasta)
        if not p.exists():
            raise FileNotFoundError(f"Requested amplicon taxonomy database does not exist: {p}")
        f = _pick_file_in_dir(p, amp_suffixes)
        if f is not None:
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
        "ssu": "compact_ncbi_refseq_16s",
        "lsu": "compact_ncbi_refseq_lsu",
        "its_unite": "compact_ncbi_refseq_its",
        "its_itsonedb": "compact_ncbi_refseq_its1",
    }
    fname = fname_map.get(marker_type, "silva_ssu_compact.tsv.gz")
    lbl = f"bundled:{honest_label_map.get(marker_type, 'compact_ncbi_refseq_16s')}"
    _warn_compact_fallback(lbl, "compact NCBI RefSeq rRNA/ITS subset")
    return ResolvedReference(
        role="amplicon_taxonomy",
        tier="bundled_compact",
        label=lbl,
        path=DATA_DIR / fname,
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
        f = _pick_file_in_dir(
            p,
            (".fasta.gz", ".fa.gz", ".fna.gz", ".fsa", ".fasta", ".fa", ".fna"),
            exact_names=("AMR_CDS", "sequences", "all.fsa"),
        )
        if f is not None:
            return ResolvedReference(panel, "history", p.stem, f)

    loc_tables_by_panel = {
        "amr": ("amrfinderplus_database", "abricate_databases"),
        "vfdb": ("abricate_databases",),
        "plasmid": ("plasmidfinder_database", "abricate_databases"),
        "functional": (),
    }
    for tbl in loc_tables_by_panel.get(panel, ()):
        hit = find_cvmfs_loc_entry(tbl, loc_key or panel)
        if hit is not None:
            f = _pick_file_in_dir(
                hit.path,
                (".fasta.gz", ".fa.gz", ".fna.gz", ".fsa", ".fasta", ".fa", ".fna"),
                exact_names=("AMR_CDS", "sequences", "all.fsa"),
            )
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
    return ResolvedReference(
        role=panel,
        tier="bundled_compact",
        label=lbl,
        path=DATA_DIR / fname_map.get(panel, "amr_argnorm_compact.fasta.gz"),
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
        if p.is_dir() and (p / "hash.k2d").is_file():
            return ResolvedReference("shotgun_taxonomy", "history", p.name, p)
        f = _pick_file_in_dir(p, (".syldb", ".sylsp", ".fasta.gz", ".fa.gz", ".fna.gz", ".fasta", ".fa", ".fna"))
        if f is not None:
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
    return ResolvedReference(
        role="shotgun_taxonomy",
        tier="bundled_compact",
        label=lbl,
        path=DATA_DIR / "shotgun_species_markers.fasta.gz",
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
