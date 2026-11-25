"""Two-tier reference resolver for MetaLoop: CVMFS .loc tables first, bundled compact catalogs second."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from . import secure_user_cache_dir

DATA_DIR = Path(__file__).resolve().parent / "data"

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
            cand_path = Path(cols[-1])
            if hint_low and hint_low not in " ".join(cols).lower():
                continue
            if cand_path.exists():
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
    if explicit_fasta and Path(explicit_fasta).exists():
        p = Path(explicit_fasta)
        f = _pick_file_in_dir(p, (".tsv.gz", ".tsv", ".fa.gz", ".fasta.gz", ".fna.gz", ".fa", ".fasta", ".fna"))
        if f is not None:
            return ResolvedReference("amplicon_taxonomy", "history", p.stem, f)

    for tbl in ("dada2_taxonomy", "qiime_taxonomy", "mapseq_db"):
        hit = find_cvmfs_loc_entry(tbl, loc_key or marker_type)
        if hit is not None:
            f = _pick_file_in_dir(
                hit.path,
                (".tsv.gz", ".tsv", ".fa.gz", ".fasta.gz", ".fna.gz", ".fa", ".fasta", ".fna"),
            )
            if f is not None:
                return ResolvedReference(hit.role, hit.tier, hit.label, f)

    fname_map = {
        "ssu": "silva_ssu_compact.tsv.gz",
        "lsu": "silva_lsu_compact.tsv.gz",
        "its_unite": "unite_its_compact.tsv.gz",
        "its_itsonedb": "itsonedb_compact.tsv.gz",
    }
    fname = fname_map.get(marker_type, "silva_ssu_compact.tsv.gz")
    return ResolvedReference(
        role="amplicon_taxonomy",
        tier="bundled_compact",
        label=f"bundled:{marker_type}",
        path=DATA_DIR / fname,
    )


def resolve_amr_vf_db(
    explicit_fasta: str | Path | None = None,
    loc_key: str = "",
    panel: str = "amr",  # "amr" | "vfdb" | "plasmid" | "functional"
) -> ResolvedReference:
    if explicit_fasta and Path(explicit_fasta).exists():
        p = Path(explicit_fasta)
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
    return ResolvedReference(
        role=panel,
        tier="bundled_compact",
        label=f"bundled:{panel}",
        path=DATA_DIR / fname_map.get(panel, "amr_argnorm_compact.fasta.gz"),
    )


def resolve_shotgun_sketch_db(
    explicit_db: str | Path | None = None,
    loc_key: str = "",
) -> ResolvedReference:
    if explicit_db and Path(explicit_db).exists():
        p = Path(explicit_db)
        if p.is_dir() and (p / "hash.k2d").is_file():
            return ResolvedReference("shotgun_taxonomy", "history", p.name, p)
        f = _pick_file_in_dir(p, (".syldb", ".sylsp", ".fasta.gz", ".fa.gz", ".fna.gz", ".fasta", ".fa", ".fna"))
        if f is not None:
            return ResolvedReference("shotgun_taxonomy", "history", p.stem, f)

    for tbl in ("sylph_databases", "kraken2_databases", "metaphlan_databases"):
        hit = find_cvmfs_loc_entry(tbl, loc_key)
        if hit is not None:
            if hit.path.is_dir() and (hit.path / "hash.k2d").is_file():
                return hit
            f = _pick_file_in_dir(hit.path, (".syldb", ".sylsp", ".fasta.gz", ".fa.gz", ".fna.gz", ".fasta", ".fa", ".fna"))
            if f is not None:
                return ResolvedReference(hit.role, hit.tier, hit.label, f)

    return ResolvedReference(
        role="shotgun_taxonomy",
        tier="bundled_compact",
        label="bundled:microbial_markers",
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
