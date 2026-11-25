"""MetaLoop Shotgun Metagenomics Engine (Stages B1-B5):

  - B1: Streaming C99 (k=31, s=15) open-syncmer host/contaminant depletion + read QC (0 B BAMs)
  - B2: Taxonomic profiling via Sylph FracMinHash, Kraken2, or multi-marker k-mer containment + ANI
  - B3: Functional gene-family and metabolic pathway profiling (RPK and CPM normalized)
  - B4: Colored 27-mer AMR & Virulence Factor read baiting + argNorm ARO ontology harmonization
  - B5: Zero-SAM/Zero-BAM piped minimap2 -> C99 4-allele strain pileup & SameStr shared-strain detection
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
import pandas as pd

from .db_resolver import (
    DATA_DIR,
    ResolvedReference,
    get_db_cache_dir,
    resolve_amr_vf_db,
    resolve_host_genome_fasta,
    resolve_shotgun_sketch_db,
)
from .io_ingest import SampleReadInput, open_text_any, sanitize_identifier
from .native import MetaHostStatsC, compile_meta_depth_stream_bin, load_meta_core


# ---------------------------------------------------------------------------
# Stage B1: Streaming Host Depletion & Read QC
# ---------------------------------------------------------------------------

def _load_or_build_host_syncmers(
    lib: ctypes.CDLL,
    host_fasta: Path | None,
    host_dbkey: str = "",
) -> tuple[ctypes.POINTER(ctypes.c_uint64), int, str]:
    cache_dir = get_db_cache_dir() / "host_sketches"
    cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    resolved_fa = resolve_host_genome_fasta(host_fasta, host_dbkey)
    if resolved_fa is not None and resolved_fa.is_file():
        st = resolved_fa.stat()
        sk_file = cache_dir / f"{sanitize_identifier(resolved_fa.stem)}_{st.st_size}.msync"
        ptr = ctypes.POINTER(ctypes.c_uint64)()
        cnt = ctypes.c_size_t()
        if sk_file.is_file() and lib.meta_load_syncmer_sketch(str(sk_file).encode("utf-8"), ctypes.byref(ptr), ctypes.byref(cnt)) == 0:
            return ptr, int(cnt.value), f"reference:{resolved_fa.name}"
        if lib.meta_build_syncmer_sketch(str(resolved_fa).encode("utf-8"), ctypes.byref(ptr), ctypes.byref(cnt)) == 0:
            lib.meta_save_syncmer_sketch(str(sk_file).encode("utf-8"), ptr, cnt.value)
            return ptr, int(cnt.value), f"reference:{resolved_fa.name}"

    bundled_sk = DATA_DIR / "host_phix_human_compact.msync"
    if bundled_sk.is_file():
        ptr = ctypes.POINTER(ctypes.c_uint64)()
        cnt = ctypes.c_size_t()
        if lib.meta_load_syncmer_sketch(str(bundled_sk).encode("utf-8"), ctypes.byref(ptr), ctypes.byref(cnt)) == 0:
            lbl = f"bundled:{host_dbkey or 'phix_human'}"
            return ptr, int(cnt.value), lbl

    return ctypes.POINTER(ctypes.c_uint64)(), 0, "none"


def deplete_host_cohort(
    samples: list[SampleReadInput],
    work_dir: Path,
    *,
    host_fasta: Path | None = None,
    host_dbkey: str = "",
    min_syncmer_hits: int = 2,
    min_len: int = 30,
    min_mean_q: float = 7.0,
    emit_clean_fastqs: bool = True,
) -> tuple[list[SampleReadInput], pd.DataFrame, str]:
    """Stream-filter host/PhiX reads across all samples with 0 B BAMs written to disk."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)
    sync_ptr, sync_n, host_label = _load_or_build_host_syncmers(lib, host_fasta, host_dbkey)

    cleaned_samples: list[SampleReadInput] = []
    qc_rows: list[dict[str, Any]] = []
    try:
        for idx, s in enumerate(samples):
            safe_id = f"{idx}_{sanitize_identifier(s.sample_id)}"
            out_r1 = (work_dir / f"{safe_id}_clean_R1.fastq.gz") if emit_clean_fastqs else None
            out_r2 = (work_dir / f"{safe_id}_clean_R2.fastq.gz") if (emit_clean_fastqs and s.r2) else None
            hst = MetaHostStatsC()
            rc = lib.meta_deplete_host_fastq(
                str(s.r1).encode("utf-8"),
                str(s.r2).encode("utf-8") if s.r2 else None,
                str(out_r1).encode("utf-8") if out_r1 else None,
                str(out_r2).encode("utf-8") if out_r2 else None,
                sync_ptr if sync_n > 0 else None,
                sync_n,
                int(min_syncmer_hits),
                int(min_len),
                float(min_mean_q),
                ctypes.byref(hst),
            )
            if rc != 0:
                raise RuntimeError(f"Host depletion failed on sample {s.sample_id}")

            tot_r = max(1, int(hst.total_reads))
            host_pct = 100.0 * float(hst.host_reads) / float(tot_r)
            qc_rows.append(
                {
                    "sample_id": s.sample_id,
                    "total_reads": int(hst.total_reads),
                    "host_reads": int(hst.host_reads),
                    "retained_reads": int(hst.retained_reads),
                    "host_pct": round(host_pct, 4),
                    "total_bases": int(hst.total_bases),
                    "retained_bases": int(hst.retained_bases),
                    "mean_read_len": round(float(hst.mean_len), 2),
                    "read_n50": int(hst.n50_len),
                    "max_read_len": int(hst.max_len),
                    "mean_phred": round(float(hst.mean_phred), 2),
                }
            )
            if emit_clean_fastqs and out_r1 and out_r1.is_file() and hst.retained_reads > 0:
                cleaned_samples.append(
                    SampleReadInput(
                        sample_id=s.sample_id,
                        r1=out_r1,
                        r2=out_r2 if (out_r2 and out_r2.is_file()) else None,
                        group=s.group,
                    )
                )
            else:
                cleaned_samples.append(s)
    finally:
        if sync_n > 0 and bool(sync_ptr):
            lib.meta_free_buffer(sync_ptr)

    return cleaned_samples, pd.DataFrame(qc_rows), host_label


# ---------------------------------------------------------------------------
# Stage B2: Taxonomic Profiling (Sylph / Kraken2 / Multi-Marker Containment)
# ---------------------------------------------------------------------------

def _parse_marker_headers(marker_fasta: Path) -> dict[str, dict[str, str]]:
    meta: dict[str, dict[str, str]] = {}
    with open_text_any(marker_fasta) as fh:
        for ln in fh:
            if ln.startswith(">"):
                raw = ln[1:].strip().split()[0]
                parts = raw.split("|")
                clade = parts[1] if len(parts) >= 2 else parts[0]
                taxid = parts[2] if len(parts) >= 3 else "2"
                sgb = parts[3] if len(parts) >= 4 else ""
                meta[raw] = {"clade_name": clade, "ncbi_taxid": taxid, "sgb_id": sgb}
    return meta


def profile_shotgun_taxonomy(
    samples: list[SampleReadInput],
    work_dir: Path,
    *,
    explicit_db: str | Path | None = None,
    loc_key: str = "",
    threads: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Profile microbial clade relative abundances AND integer read counts across shotgun samples."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)
    resolved = resolve_shotgun_sketch_db(explicit_db, loc_key)
    sids = [s.sample_id for s in samples]

    # 1. CVMFS / explicit Kraken2 database directory
    kraken2_bin = shutil.which("kraken2")
    if kraken2_bin and resolved.path.is_dir() and (resolved.path / "hash.k2d").is_file():
        long_rows_k: list[dict[str, Any]] = []
        rel_map_k: dict[str, dict[str, float]] = {}
        cnt_map_k: dict[str, dict[str, int]] = {}
        k2_ok = True
        for idx, s in enumerate(samples):
            rep_p = work_dir / f"k2_{idx}.report"
            cmd = [kraken2_bin, "--db", str(resolved.path), "--threads", str(max(1, threads)), "--report", str(rep_p), "--output", "-"]
            if s.r2:
                cmd.extend(["--paired", str(s.r1), str(s.r2)])
            else:
                cmd.append(str(s.r1))
            try:
                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            except subprocess.CalledProcessError:
                if explicit_db:
                    raise
                k2_ok = False
                break
            if rep_p.is_file():
                for ln in rep_p.read_text(encoding="utf-8", errors="replace").splitlines():
                    cols = ln.split("\t")
                    if len(cols) >= 6 and cols[3].strip() == "S":
                        pct = float(cols[0].strip())
                        rcnt = int(cols[1].strip())
                        sp_name = "s__" + "_".join(cols[5].strip().split())
                        if rcnt > 0:
                            rel_map_k.setdefault(sp_name, {})[s.sample_id] = pct
                            cnt_map_k.setdefault(sp_name, {})[s.sample_id] = rcnt
                            long_rows_k.append(
                                {
                                    "sample_id": s.sample_id,
                                    "clade_name": sp_name,
                                    "Taxonomic_abundance": pct,
                                    "Sequence_abundance": pct,
                                    "Adjusted_ANI": 99.0,
                                    "Eff_cov": 1.0,
                                    "hit_reads": rcnt,
                                }
                            )
        if k2_ok:
            abund_df = pd.DataFrame.from_dict(rel_map_k, orient="index").reindex(columns=sids, fill_value=0.0).fillna(0.0) if rel_map_k else pd.DataFrame(0.0, index=["Unclassified"], columns=sids)
            cnt_df = pd.DataFrame.from_dict(cnt_map_k, orient="index").reindex(columns=sids, fill_value=0).fillna(0).astype(int) if cnt_map_k else pd.DataFrame(0, index=["Unclassified"], columns=sids)
            return abund_df, cnt_df, pd.DataFrame(long_rows_k), f"{resolved.tier}:{resolved.label}"
        resolved = ResolvedReference(
            role="shotgun_taxonomy",
            tier="bundled_compact",
            label="bundled:microbial_markers",
            path=Path(__file__).resolve().parent / "data" / "shotgun_species_markers.fasta.gz",
        )

    # 2. CVMFS / explicit Sylph sketch database (.syldb / .sylsp)
    sylph_bin = shutil.which("sylph")
    if sylph_bin and resolved.path.is_file() and resolved.path.suffix in (".syldb", ".sylsp"):
        out_tsv = work_dir / "sylph_profile.tsv"
        cmd = [sylph_bin, "profile", str(resolved.path), "-t", str(max(1, threads)), "-o", str(out_tsv)]
        path_to_sid: dict[str, str] = {}
        for s in samples:
            path_to_sid[str(s.r1)] = s.sample_id
            path_to_sid[s.r1.name] = s.sample_id
            if s.r2:
                cmd.extend(["-1", str(s.r1), "-2", str(s.r2)])
            else:
                cmd.extend(["-r", str(s.r1)])
        subprocess.run(cmd, check=True, capture_output=True)
        if out_tsv.is_file() and out_tsv.stat().st_size > 0:
            sdf = pd.read_csv(out_tsv, sep="\t")
            if not sdf.empty and "Contig_name" in sdf.columns and "Sample_file" in sdf.columns:
                sdf["sample_id"] = sdf["Sample_file"].map(lambda v: path_to_sid.get(str(v), path_to_sid.get(Path(str(v)).name, str(v))))
                piv = sdf.pivot_table(index="Contig_name", columns="sample_id", values="Taxonomic_abundance", aggfunc="sum", fill_value=0.0).reindex(columns=sids, fill_value=0.0)
                seq_col = "Sequence_abundance" if "Sequence_abundance" in sdf.columns else "Taxonomic_abundance"
                seq_pct = sdf.pivot_table(index="Contig_name", columns="sample_id", values=seq_col, aggfunc="sum", fill_value=0.0).reindex(columns=sids, fill_value=0.0)
                tot_reads_by_sid: dict[str, int] = {}
                for s in samples:
                    hst_c = MetaHostStatsC()
                    if s.r1.is_file() and lib.meta_deplete_host_fastq(
                        str(s.r1).encode("utf-8"), None, None, None, None, 0, 0, 0, 0.0, ctypes.byref(hst_c)
                    ) == 0:
                        tot_reads_by_sid[s.sample_id] = int(hst_c.total_reads)
                    else:
                        tot_reads_by_sid[s.sample_id] = 0
                tot_vec = np.array([tot_reads_by_sid.get(sid, 0) for sid in sids], dtype=float)
                cnt_df = pd.DataFrame(
                    np.maximum(np.rint((seq_pct.to_numpy(dtype=float) / 100.0) * tot_vec[None, :]), 0).astype(int),
                    index=seq_pct.index,
                    columns=sids,
                )
                return piv, cnt_df, sdf, f"{resolved.tier}:{resolved.label}"

    # 3. Broad Multi-Marker Containment & ANI Profiling via C99 meta_scan_amr_baits
    marker_fa = resolved.path if (resolved.path.is_file() and resolved.path.suffix not in (".syldb", ".sylsp")) else (DATA_DIR / "shotgun_species_markers.fasta.gz")
    hdr_meta = _parse_marker_headers(marker_fa)

    clade_marker_total: dict[str, int] = {}
    for m_info in hdr_meta.values():
        cn0 = f"{m_info['clade_name']}|{m_info['sgb_id']}" if (m_info["sgb_id"] and m_info["sgb_id"] not in m_info["clade_name"]) else m_info["clade_name"]
        clade_marker_total[cn0] = clade_marker_total.get(cn0, 0) + 1

    long_rows: list[dict[str, Any]] = []
    clade_sample_abund: dict[str, dict[str, float]] = {}
    clade_sample_reads: dict[str, dict[str, int]] = {}

    for idx, s in enumerate(samples):
        if not s.r1.is_file() or s.r1.stat().st_size == 0:
            continue
        hit_tsv = work_dir / f"tax_hits_{idx}_{sanitize_identifier(s.sample_id)}.tsv"
        rc = lib.meta_scan_amr_baits(
            str(marker_fa).encode("utf-8"),
            str(s.r1).encode("utf-8"),
            str(s.r2).encode("utf-8") if s.r2 else None,
            21,
            2,
            str(hit_tsv).encode("utf-8"),
        )
        if rc != 0 or not hit_tsv.is_file():
            continue
        hdf = pd.read_csv(hit_tsv, sep="\t")
        hit_tsv.unlink(missing_ok=True)
        hdf = hdf[(hdf["hit_reads"] >= 1) & ((hdf["coverage_frac"] >= 0.25) | (hdf["covered_bases"] >= 120))].copy()
        if hdf.empty:
            continue

        clade_depths: dict[str, float] = {}
        clade_ani: dict[str, float] = {}
        clade_reads: dict[str, int] = {}
        clade_m_hits: dict[str, int] = {}
        for row in hdf.itertuples(index=False):
            gid = str(row.gene_id)
            m_info = hdr_meta.get(gid, {"clade_name": gid, "ncbi_taxid": "2", "sgb_id": ""})
            cname = m_info["clade_name"]
            if m_info["sgb_id"] and m_info["sgb_id"] not in cname:
                cname = f"{cname}|{m_info['sgb_id']}"
            clade_depths[cname] = clade_depths.get(cname, 0.0) + float(row.mean_depth)
            clade_ani[cname] = max(clade_ani.get(cname, 0.0), 100.0 * float(row.est_identity))
            clade_reads[cname] = clade_reads.get(cname, 0) + int(row.hit_reads)
            clade_m_hits[cname] = clade_m_hits.get(cname, 0) + 1

        # Require >= 3 distinct marker gene hits when clade has >= 15 markers, >= 2 when >= 5 markers (prevents single conserved-domain false positives!)
        clade_depths = {
            cn: dv for cn, dv in clade_depths.items()
            if clade_m_hits[cn] >= (3 if clade_marker_total.get(cn, 1) >= 15 else (2 if clade_marker_total.get(cn, 1) >= 5 else 1))
        }
        if not clade_depths:
            continue

        tot_depth = max(sum(clade_depths.values()), 1e-9)
        for cname, dval in sorted(clade_depths.items(), key=lambda kv: -kv[1]):
            rel_pct = 100.0 * dval / tot_depth
            clade_sample_abund.setdefault(cname, {})[s.sample_id] = round(rel_pct, 5)
            clade_sample_reads.setdefault(cname, {})[s.sample_id] = int(clade_reads[cname])
            long_rows.append(
                {
                    "sample_id": s.sample_id,
                    "clade_name": cname,
                    "Taxonomic_abundance": round(rel_pct, 5),
                    "Sequence_abundance": round(rel_pct, 5),
                    "Adjusted_ANI": round(clade_ani[cname], 3),
                    "Eff_cov": round(dval, 4),
                    "hit_reads": int(clade_reads[cname]),
                }
            )

    if clade_sample_abund:
        abund_df = pd.DataFrame.from_dict(clade_sample_abund, orient="index").reindex(columns=sids, fill_value=0.0).fillna(0.0)
        reads_df = pd.DataFrame.from_dict(clade_sample_reads, orient="index").reindex(columns=sids, fill_value=0).fillna(0).astype(int)
    else:
        abund_df = pd.DataFrame(0.0, index=["Unclassified"], columns=sids)
        reads_df = pd.DataFrame(0, index=["Unclassified"], columns=sids)

    return abund_df, reads_df, pd.DataFrame(long_rows), f"{resolved.tier}:{resolved.label}"


# ---------------------------------------------------------------------------
# Stage B3: Functional Gene-Family & Metabolic Pathway Profiling (RPK + CPM)
# ---------------------------------------------------------------------------

def profile_shotgun_pathways(
    samples: list[SampleReadInput],
    work_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify microbial metabolic pathway and gene-family abundances in Copies Per Million (CPM) across shotgun samples."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)
    func_ref = resolve_amr_vf_db(None, panel="functional")
    sids = [s.sample_id for s in samples]
    if not func_ref.path.is_file() or func_ref.path.stat().st_size < 100:
        return pd.DataFrame(columns=["pathway_id", "pathway_name", *sids]), pd.DataFrame(columns=["gene_family", "pathway_id", *sids])

    hdr_map: dict[str, tuple[str, str, str]] = {}
    with open_text_any(func_ref.path) as fh:
        for ln in fh:
            if ln.startswith(">"):
                raw = ln[1:].strip().split()[0]
                parts = raw.split("|")
                gfam = parts[0].split("_")[0]
                pwy_id = parts[1] if len(parts) > 1 else "PWY_UNCLASSIFIED"
                pwy_name = parts[2] if len(parts) > 2 else pwy_id
                hdr_map[raw] = (gfam, pwy_id, pwy_name)

    gfam_rpk: dict[str, dict[str, float]] = {}
    gfam_to_pwy: dict[str, tuple[str, str]] = {}
    pwy_rpk: dict[str, dict[str, float]] = {}
    pwy_names: dict[str, str] = {}

    for idx, s in enumerate(samples):
        if not s.r1.is_file() or s.r1.stat().st_size == 0:
            continue
        tsv_p = work_dir / f"func_{idx}_{sanitize_identifier(s.sample_id)}.tsv"
        rc = lib.meta_scan_amr_baits(
            str(func_ref.path).encode("utf-8"),
            str(s.r1).encode("utf-8"),
            str(s.r2).encode("utf-8") if s.r2 else None,
            21,
            2,
            str(tsv_p).encode("utf-8"),
        )
        if rc != 0 or not tsv_p.is_file():
            continue
        df = pd.read_csv(tsv_p, sep="\t")
        tsv_p.unlink(missing_ok=True)
        for row in df.itertuples(index=False):
            if int(row.hit_reads) < 1 or float(row.covered_bases) < 60:
                continue
            gfam, pwy_id, pwy_name = hdr_map.get(str(row.gene_id), (str(row.gene_id), "PWY_CORE", "Core_metabolism"))
            rpk = float(row.hit_reads) / max(0.1, float(row.gene_len) / 1000.0)
            gfam_to_pwy[gfam] = (pwy_id, pwy_name)
            pwy_names[pwy_id] = pwy_name
            gfam_rpk.setdefault(gfam, {})[s.sample_id] = gfam_rpk.get(gfam, {}).get(s.sample_id, 0.0) + rpk
            pwy_rpk.setdefault(pwy_id, {})[s.sample_id] = pwy_rpk.get(pwy_id, {}).get(s.sample_id, 0.0) + rpk

    if not pwy_rpk:
        return pd.DataFrame(columns=["pathway_id", "pathway_name", *sids]), pd.DataFrame(columns=["gene_family", "pathway_id", *sids])

    pwy_mat = pd.DataFrame.from_dict(pwy_rpk, orient="index").reindex(columns=sids, fill_value=0.0).fillna(0.0)
    col_tot = pwy_mat.sum(axis=0).replace(0.0, 1.0)
    pwy_cpm = pwy_mat.div(col_tot, axis=1) * 1_000_000.0
    pwy_cpm = pwy_cpm.round(3)
    pwy_cpm.insert(0, "pathway_name", [pwy_names.get(pid, pid) for pid in pwy_cpm.index])
    pwy_cpm = pwy_cpm.reset_index(names="pathway_id")

    gf_mat = pd.DataFrame.from_dict(gfam_rpk, orient="index").reindex(columns=sids, fill_value=0.0).fillna(0.0)
    gf_tot = gf_mat.sum(axis=0).replace(0.0, 1.0)
    gf_cpm = (gf_mat.div(gf_tot, axis=1) * 1_000_000.0).round(3)
    gf_cpm.insert(0, "pathway_id", [gfam_to_pwy.get(g, ("PWY_CORE", ""))[0] for g in gf_cpm.index])
    gf_cpm = gf_cpm.reset_index(names="gene_family")

    return pwy_cpm, gf_cpm


# ---------------------------------------------------------------------------
# Stage B4: Colored AMR & Virulence Factor Profiling + argNorm Harmonization
# ---------------------------------------------------------------------------

def profile_amr_and_vf(
    samples: list[SampleReadInput],
    work_dir: Path,
    *,
    explicit_amr_fa: str | Path | None = None,
    min_coverage_frac: float = 0.50,
    min_identity: float = 0.80,
) -> pd.DataFrame:
    """Detect AMR and Virulence Factor genes directly from shotgun reads via C99 colored 27-mer baiting."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)

    panels = [
        ("amr", resolve_amr_vf_db(explicit_amr_fa, panel="amr")),
        ("vfdb", resolve_amr_vf_db(None, panel="vfdb")),
    ]

    all_hits: list[dict[str, Any]] = []
    for panel_name, ref in panels:
        if not ref.path.is_file():
            continue
        hdr_map: dict[str, dict[str, str]] = {}
        with open_text_any(ref.path) as fh:
            for ln in fh:
                if ln.startswith(">"):
                    raw_id = ln[1:].strip().split()[0]
                    parts = raw_id.split("|")
                    hdr_map[raw_id] = {
                        "gene_symbol": parts[0],
                        "aro_id": parts[1] if len(parts) > 1 else "ARO:3000000",
                        "drug_class": parts[2] if len(parts) > 2 else panel_name,
                        "mechanism": parts[3] if len(parts) > 3 else panel_name,
                    }

        for idx, s in enumerate(samples):
            if not s.r1.is_file() or s.r1.stat().st_size == 0:
                continue
            tsv_p = work_dir / f"{panel_name}_{idx}_{sanitize_identifier(s.sample_id)}.tsv"
            rc = lib.meta_scan_amr_baits(
                str(ref.path).encode("utf-8"),
                str(s.r1).encode("utf-8"),
                str(s.r2).encode("utf-8") if s.r2 else None,
                27,
                2,
                str(tsv_p).encode("utf-8"),
            )
            if rc != 0 or not tsv_p.is_file():
                continue
            df = pd.read_csv(tsv_p, sep="\t")
            tsv_p.unlink(missing_ok=True)
            for row in df.itertuples(index=False):
                if float(row.coverage_frac) < min_coverage_frac and int(row.hit_reads) < 5:
                    continue
                if float(row.est_identity) < min_identity:
                    continue
                info = hdr_map.get(str(row.gene_id), {"gene_symbol": str(row.gene_id), "aro_id": "ARO:3000000", "drug_class": panel_name, "mechanism": panel_name})
                all_hits.append(
                    {
                        "sample_id": s.sample_id,
                        "panel": panel_name,
                        "gene_id": info["gene_symbol"],
                        "aro_id": info["aro_id"],
                        "drug_class": info["drug_class"],
                        "mechanism": info["mechanism"],
                        "gene_len": int(row.gene_len),
                        "hit_reads": int(row.hit_reads),
                        "covered_bases": int(row.covered_bases),
                        "coverage_pct": round(100.0 * float(row.coverage_frac), 2),
                        "mean_depth": round(float(row.mean_depth), 3),
                        "identity_pct": round(100.0 * float(row.est_identity), 2),
                    }
                )

    if not all_hits:
        return pd.DataFrame(
            columns=["sample_id", "panel", "gene_id", "aro_id", "drug_class", "mechanism", "gene_len", "hit_reads", "covered_bases", "coverage_pct", "mean_depth", "identity_pct"]
        )
    return pd.DataFrame(all_hits)


# ---------------------------------------------------------------------------
# Stage B5: Zero-SAM/Zero-BAM Piped SameStr Shared-Strain Allele Comparison
# ---------------------------------------------------------------------------

def detect_shared_strains(
    samples: list[SampleReadInput],
    work_dir: Path,
    *,
    marker_fasta: Path | None = None,
    min_ident: float = 0.90,
    min_alen: int = 40,
    min_bq: int = 20,
    min_pos_cov: int = 2,
    min_var_cov: int = 2,
    min_var_frac: float = 0.05,
    min_overlap_bp: int = 200,
    min_similarity: float = 0.999,
    threads: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pipe minimap2 SAM directly into C99 meta_depth_stream --strain-pileup (0 B SAM and 0 B BAM on disk!)."""
    events_cols = ["sample_a", "sample_b", "clade", "similarity", "overlap_bp", "resolution", "sufficient_overlap", "shared", "event"]
    if len(samples) < 2:
        return pd.DataFrame(columns=events_cols), pd.DataFrame()

    mm2 = shutil.which("minimap2")
    if not mm2:
        return pd.DataFrame(columns=events_cols), pd.DataFrame()

    stream_bin = compile_meta_depth_stream_bin()
    work_dir.mkdir(parents=True, exist_ok=True)
    m_fa = marker_fasta if (marker_fasta and marker_fasta.is_file()) else (DATA_DIR / "shotgun_species_markers.fasta.gz")
    if not m_fa.is_file():
        return pd.DataFrame(columns=events_cols), pd.DataFrame()

    plain_m = work_dir / "strain_markers.fa"
    contig_to_clade: dict[str, str] = {}
    with open_text_any(m_fa) as fi, open(plain_m, "w", encoding="utf-8") as fo:
        for ln in fi:
            if ln.startswith(">"):
                raw = ln[1:].strip().split()[0]
                parts = raw.split("|")
                sgb = parts[3] if len(parts) >= 4 and parts[3] else (parts[1] if len(parts) >= 2 else raw)
                contig_to_clade[raw] = sgb
                fo.write(f">{raw}\n")
            else:
                fo.write(ln)

    sample_alleles: dict[str, dict[str, dict[tuple[str, int], int]]] = {}
    snv_stat_rows: list[dict[str, Any]] = []

    for idx, s in enumerate(samples):
        if not s.r1.is_file() or s.r1.stat().st_size == 0:
            continue
        pile_tsv = work_dir / f"pile_{idx}_{sanitize_identifier(s.sample_id)}.tsv"
        aln_err_log = work_dir / f"mm2_strain_{idx}.log"

        aln_cmd = [mm2, "-a", "-x", "sr", "-t", str(max(1, threads)), "--secondary=no", str(plain_m), str(s.r1)]
        if s.r2 and s.r2.is_file():
            aln_cmd.append(str(s.r2))
        pile_cmd = [
            str(stream_bin),
            "--strain-pileup",
            str(plain_m),
            str(pile_tsv),
            "-",
            f"{float(min_ident):.4f}",
            str(int(min_alen)),
            str(int(min_bq)),
            "0",
        ]

        with open(aln_err_log, "w", encoding="utf-8") as ferr:
            p_aln = subprocess.Popen(aln_cmd, stdout=subprocess.PIPE, stderr=ferr)
            p_pile = subprocess.Popen(pile_cmd, stdin=p_aln.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            assert p_aln.stdout is not None
            p_aln.stdout.close()
            _, pile_err = p_pile.communicate()
            rc_aln = p_aln.wait()

        aln_err_log.unlink(missing_ok=True)
        if rc_aln != 0 or p_pile.returncode != 0:
            pile_tsv.unlink(missing_ok=True)
            raise RuntimeError(
                f"Strain pileup pipeline failed on {s.sample_id} (mm2={rc_aln}, pile={p_pile.returncode}): "
                f"{pile_err.decode('utf-8', errors='replace')}"
            )

        if not pile_tsv.is_file():
            continue
        pdf = pd.read_csv(pile_tsv, sep="\t")
        pile_tsv.unlink(missing_ok=True)
        if pdf.empty:
            continue

        by_clade: dict[str, dict[tuple[str, int], int]] = {}
        poly_by_clade: dict[str, int] = {}
        eff_min_pos = max(1, int(min_pos_cov))
        for row in pdf.itertuples(index=False):
            c4 = (int(row.A), int(row.C), int(row.G), int(row.T))
            tot = sum(c4)
            # Enforce minimum per-position read coverage so 1x sequencing error bases never inflate strain discordance
            if tot < eff_min_pos:
                continue
            mask = 0
            n_alleles = 0
            max_i = int(np.argmax(c4))
            for b_i, cnt in enumerate(c4):
                if (cnt >= min_var_cov and cnt / float(tot) >= min_var_frac) or (tot < min_var_cov and b_i == max_i):
                    mask |= (1 << b_i)
                    n_alleles += 1
            if mask == 0:
                mask = (1 << max_i)
            clade = contig_to_clade.get(str(row.marker_id), str(row.marker_id))
            by_clade.setdefault(clade, {})[(str(row.marker_id), int(row.pos0))] = mask
            if n_alleles >= 2:
                poly_by_clade[clade] = poly_by_clade.get(clade, 0) + 1

        sample_alleles[s.sample_id] = by_clade
        for cld, pos_map in by_clade.items():
            snv_stat_rows.append(
                {
                    "sample_id": s.sample_id,
                    "clade": cld,
                    "covered_positions": len(pos_map),
                    "polymorphic_sites": poly_by_clade.get(cld, 0),
                }
            )

    plain_m.unlink(missing_ok=True)

    all_clades = sorted({c for sm in sample_alleles.values() for c in sm.keys()})
    sids = [s.sample_id for s in samples]
    events: list[dict[str, Any]] = []
    for cld in all_clades:
        for i in range(len(sids)):
            for j in range(i + 1, len(sids)):
                sa, sb = sids[i], sids[j]
                ma = sample_alleles.get(sa, {}).get(cld)
                mb = sample_alleles.get(sb, {}).get(cld)
                if not ma or not mb:
                    continue
                shared_keys = set(ma.keys()) & set(mb.keys())
                ov = len(shared_keys)
                if ov < min_overlap_bp:
                    continue
                agree = sum(1 for k in shared_keys if (ma[k] & mb[k]) != 0)
                sim = agree / float(ov)
                is_shared = bool(sim >= min_similarity)
                events.append(
                    {
                        "sample_a": sa,
                        "sample_b": sb,
                        "clade": cld,
                        "similarity": round(sim, 6),
                        "overlap_bp": ov,
                        "resolution": "strain-level",
                        "sufficient_overlap": True,
                        "shared": is_shared,
                        "event": "shared_strain" if is_shared else "distinct_strain",
                    }
                )

    return pd.DataFrame(events, columns=events_cols), pd.DataFrame(snv_stat_rows)
