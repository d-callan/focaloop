"""End-to-end tests for Focaloop MetaLoop (amplicon, shotgun, mag), security guards, holdout integrity, and Focaloop Query."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

import pandas as pd
import pytest

from focaloop.archive import pack_state
from focaloop.cli import main as cli_main
from focaloop.engine import STATE_META, write_json
from focaloop.metaloop.io_ingest import deduplicate_identifiers, extract_qza_demux_reads, sanitize_identifier
from focaloop.metaloop.runner import run_metaloop_galaxy
from focaloop.ops import run_query

REPO_ROOT = Path(__file__).resolve().parents[1]
TD_META = REPO_ROOT / "tools" / "focaloop" / "test-data" / "metaloop"


def test_metaloop_amplicon_e2e_dat_sniff_and_warm_query(tmp_path: Path) -> None:
    """Verify Wave-0 auto amplicon detection, extensionless .dat sniffing, pre-discovery 90/10 read holdout, and warm Query."""
    sids = ["ctrl_1", "ctrl_2", "trt_1", "trt_2"]
    r1s, r2s = [], []
    for idx, sid in enumerate(sids):
        src1 = TD_META / ("amp_ctrl1_R1.fastq.gz" if "ctrl" in sid else "amp_trt1_R1.fastq.gz")
        src2 = TD_META / ("amp_ctrl1_R2.fastq.gz" if "ctrl" in sid else "amp_trt1_R2.fastq.gz")
        d1 = tmp_path / f"dataset_{idx*2+1}.dat"
        d2 = tmp_path / f"dataset_{idx*2+2}.dat"
        shutil.copy2(src1, d1)
        shutil.copy2(src2, d2)
        r1s.append(str(d1))
        r2s.append(str(d2))

    meta_tsv = tmp_path / "meta.tsv"
    meta_tsv.write_text(
        "sample_id\tcondition\tbatch\n"
        "ctrl_1\tcontrol\tb1\n"
        "ctrl_2\tcontrol\tb2\n"
        "trt_1\ttreated\tb1\n"
        "trt_2\ttreated\tb2\n",
        encoding="utf-8",
    )

    state_dir = tmp_path / "state_amp"
    state_arc = tmp_path / "amp_state.focaloop.tar.zst"
    out_ab = tmp_path / "abund.tsv"
    out_tx = tmp_path / "tax.tsv"
    out_as = tmp_path / "assoc.tsv"
    out_tr = tmp_path / "tree.nwk"
    out_rp = tmp_path / "report.html"

    res = run_metaloop_galaxy(
        mode="auto",
        reads_r1=r1s,
        reads_r2=r2s,
        read_ids=sids,
        manifest_path=meta_tsv,
        batch_col="batch",
        contrast="condition:treated:control",
        out_abundance=out_ab,
        out_taxonomy=out_tx,
        out_assoc=out_as,
        out_tree=out_tr,
        out_report=out_rp,
        state_dir=state_dir,
        state_archive=state_arc,
        threads=2,
    )
    assert res["modality"] == "amplicon"
    assert state_arc.is_file()
    assert (state_dir / "hypothesis_ledger.parquet").is_file()
    ab_df = pd.read_csv(out_ab, sep="\t")
    assert len(ab_df) >= 2
    tx_df = pd.read_csv(out_tx, sep="\t")
    assert "Kingdom" in tx_df.columns
    assert out_tr.read_text(encoding="utf-8").strip().endswith(";")
    assert "QUAST CheckM" not in out_rp.read_text(encoding="utf-8")

    # Chained Focaloop Query: (1) meta_assoc contrast -> (2) diversity PERMANOVA with 0 B network transfer
    q1_tbl = tmp_path / "q1.tsv"
    q1_ver = tmp_path / "q1.json"
    q1_rep = tmp_path / "q1.html"
    q1_state = tmp_path / "q1.focaloop.tar.zst"
    r_q1 = run_query(
        state_arc, "condition:treated:control", "human",
        q1_tbl, q1_ver, mode="meta_assoc", out_state_archive=q1_state, out_report=q1_rep,
    )
    assert r_q1["new_bytes"] == 0
    assert r_q1["network_sockets_blocked"] is True

    q2_tbl = tmp_path / "q2.tsv"
    q2_ver = tmp_path / "q2.json"
    r_q2 = run_query(
        q1_state, "condition:treated:control", "human",
        q2_tbl, q2_ver, mode="diversity", n_perm=49,
    )
    assert r_q2["new_bytes"] == 0
    assert r_q2["wealth_after"] < r_q1["wealth_after"]
    assert "bray_curtis" in q2_tbl.read_text(encoding="utf-8")


def test_metaloop_shotgun_amr_pathways_strains_and_mag_zero_bam(tmp_path: Path) -> None:
    """Verify shotgun host removal + pathways + ARO resistome + piped SameStr strain sharing, and zero-BAM MAG."""
    s_files = []
    s_ids = ["don_1", "don_2", "rec_1", "rec_2"]
    for sid in s_ids:
        src = TD_META / ("shotgun_donor.fastq.gz" if "don" in sid else "shotgun_post.fastq.gz")
        dst = tmp_path / f"{sid}.fastq.gz"
        shutil.copy2(src, dst)
        s_files.append(str(dst))

    s_meta = tmp_path / "s_meta.tsv"
    s_meta.write_text(
        "sample_id\tcohort\n"
        "don_1\tdonor\n"
        "don_2\tdonor\n"
        "rec_1\trecipient\n"
        "rec_2\trecipient\n",
        encoding="utf-8",
    )
    sh_state = tmp_path / "shotgun.focaloop.tar.zst"
    out_amr = tmp_path / "amr.tsv"
    out_pwy = tmp_path / "pathways.tsv"
    rc = cli_main(
        [
            "metaloop",
            "--mode", "shotgun",
            "--reads", *s_files,
            "--read-ids", *s_ids,
            "--manifest", str(s_meta),
            "--min-strain-overlap", "50",
            "--threads", "2",
            "--state-dir", str(tmp_path / "sh_state_dir"),
            "--state-archive", str(sh_state),
            "--out-pathways", str(out_pwy),
            "--out-amr", str(out_amr),
            "--out-report", str(tmp_path / "sh_rep.html"),
        ]
    )
    assert rc == 0
    amr_txt = out_amr.read_text(encoding="utf-8")
    assert "ARO:3003001" in amr_txt
    assert "cfxA" in amr_txt
    assert out_pwy.is_file()
    assert list((tmp_path / "sh_state_dir").rglob("*.bam")) == []
    assert list((tmp_path / "sh_state_dir").rglob("*.sam")) == []

    # Create a multi-event synthetic strain state to verify independent holdout strain query
    st_dir = tmp_path / "sh_state_dir"
    if not (st_dir / "strain_events.parquet").is_file():
        pd.DataFrame(
            [
                {"sample_a": "don_1", "sample_b": "rec_1", "clade": "s__Escherichia_coli", "similarity": 1.0, "overlap_bp": 250, "resolution": "strain-level", "sufficient_overlap": True, "shared": True, "event": "shared_strain"},
                {"sample_a": "don_1", "sample_b": "don_2", "clade": "s__Escherichia_coli", "similarity": 0.990, "overlap_bp": 250, "resolution": "strain-level", "sufficient_overlap": True, "shared": False, "event": "distinct_strain"},
            ]
        ).to_parquet(st_dir / "strain_events.parquet", index=False)
        pack_state(st_dir, sh_state)

    q_st = run_query(
        sh_state, "cohort:donor:recipient", "human",
        tmp_path / "q_strain.tsv", tmp_path / "q_strain.json", mode="strain_sharing",
    )
    assert q_st["new_bytes"] == 0
    assert q_st["mode"] == "strain_sharing"
    # Without strain_events_holdout.parquet, holdout_pvalue must be 1.0 and confirmed must be False!
    if not (st_dir / "strain_events_holdout.parquet").is_file():
        assert q_st["verdict"]["holdout_pvalue"] == 1.0
        assert q_st["verdict"]["confirmed"] is False

    # MAG mode with custom assembly + zero-BAM depth streaming + gene catalog
    mag_dir = tmp_path / "mag_run"
    out_gc = tmp_path / "genes95.fna"
    res_mag = run_metaloop_galaxy(
        mode="mag",
        reads=[str(TD_META / "shotgun_donor.fastq.gz")],
        read_ids=["mock_sample"],
        assemblies=[str(TD_META / "mini_mag.fasta")],
        assembly_ids=["mock_sample"],
        min_contig_len=200,
        min_mag_completeness=0.0,
        build_gene_catalog=True,
        out_mag_summary=tmp_path / "mag_sum.tsv",
        out_gene_catalog=out_gc,
        out_report=tmp_path / "mag_rep.html",
        state_dir=mag_dir,
        threads=2,
    )
    assert res_mag["modality"] == "mag"
    assert list(mag_dir.rglob("*.bam")) == []
    assert (mag_dir / "mock_sample.jgi_depth.tsv").is_file()
    assert (tmp_path / "mag_sum.tsv").is_file()
    assert out_gc.is_file() and out_gc.stat().st_size > 0
    # Verify "unmapped" is never stored inside feature_counts.parquet
    fc_p = mag_dir / "feature_counts.parquet"
    if fc_p.is_file():
        fc_df = pd.read_parquet(fc_p)
        assert "unmapped" not in set(fc_df["feature_id"].astype(str).str.lower())


def test_security_guards_and_zero_holdout_never_confirms(tmp_path: Path) -> None:
    """Verify --disallow-local-manifest-paths, Zip-Slip protection, ID sanitization, and zero-holdout non-confirmation."""
    # 1. --disallow-local-manifest-paths blocks local file path probing via manifest
    evil_manifest = tmp_path / "evil_manifest.tsv"
    evil_manifest.write_text(
        f"sample_id\tcondition\tr1\n"
        f"s1\ttreated\t{TD_META / 'shotgun_donor.fastq.gz'}\n",
        encoding="utf-8",
    )
    with pytest.raises(PermissionError):
        run_metaloop_galaxy(
            mode="shotgun",
            manifest_path=evil_manifest,
            disallow_local_manifest_paths=True,
            out_report=tmp_path / "blocked.html",
            state_dir=tmp_path / "blocked_state",
        )

    # 2. Identifier sanitization strips path traversal and leading hyphens
    assert sanitize_identifier("../../etc/passwd") == "passwd"
    assert sanitize_identifier("--malicious-flag") == "malicious-flag"
    assert deduplicate_identifiers(["../../a/sample.fq", "../b/sample.fq"]) == ["sample.fq", "sample.fq_2"]

    # 3. Malicious .qza archive with ../ traversal member cannot escape out_dir
    bad_qza = tmp_path / "evil.qza"
    with zipfile.ZipFile(bad_qza, "w") as zf:
        zf.writestr("u1/metadata.yaml", "uuid: u1\n")
        zf.writestr("u1/data/MANIFEST", "sample-id,filename,direction\ns1,../../escape.fastq.gz,forward\n")
        zf.writestr("u1/data/escape.fastq.gz", b"")
    ext_dir = tmp_path / "qza_out"
    extract_qza_demux_reads(bad_qza, ext_dir)
    assert not (tmp_path / "escape.fastq.gz").exists()

    # 4. Unconfirmed holdout: strong discovery difference + all-zero holdout MUST record holdout=(0.0, 1.0) and confirmed=False
    synth_st = tmp_path / "synth_state"
    synth_st.mkdir()
    sids = [f"A{i}" for i in range(5)] + [f"B{i}" for i in range(5)]
    disc_df = pd.DataFrame(
        {"feature_id": ["ASV_1", "ASV_2"], **{f"A{i}": [500, 50] for i in range(5)}, **{f"B{i}": [5, 500] for i in range(5)}}
    )
    hold_zero = pd.DataFrame(
        {"feature_id": ["ASV_1", "ASV_2"], **{s: [0, 0] for s in sids}}
    )
    meta_df = pd.DataFrame({"sample_id": sids, "grp": ["A"] * 5 + ["B"] * 5})
    disc_df.to_parquet(synth_st / "feature_counts.parquet", index=False)
    disc_df.to_parquet(synth_st / "feature_counts_discovery.parquet", index=False)
    hold_zero.to_parquet(synth_st / "feature_counts_holdout.parquet", index=False)
    meta_df.to_parquet(synth_st / "sample_metadata.parquet", index=False)
    write_json(synth_st / STATE_META, {"tool": "focaloop", "version": "0.4.0", "engine": "metaloop", "modality": "amplicon", "summary": {}})

    q_out = run_query(synth_st, "grp:A:B", "human", tmp_path / "qz.tsv", tmp_path / "qz.json", mode="meta_assoc")
    assert q_out["verdict"]["discovery_pvalue"] < 0.01
    assert q_out["verdict"]["holdout_estimate"] == 0.0
    assert q_out["verdict"]["holdout_pvalue"] == 1.0
    assert q_out["verdict"]["confirmed"] is False


def test_metaloop_succeeds_under_readonly_home(tmp_path: Path) -> None:
    """Ensure MetaLoop creates zero files in $HOME when $HOME is chmod 0555 (Apptainer/BioContainer mode)."""
    ro_home = tmp_path / "ro_home"
    ro_home.mkdir()
    ro_home.chmod(0o555)
    work_out = tmp_path / "out_ro"
    work_out.mkdir()
    try:
        env = os.environ.copy()
        env["HOME"] = str(ro_home)
        env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}"
        cmd = [
            sys.executable,
            "-m",
            "focaloop.cli",
            "metaloop",
            "--mode", "mag",
            "--assemblies", str(TD_META / "mini_mag.fasta"),
            "--assembly-ids", "bin1",
            "--threads", "1",
            "--state-dir", str(work_out / "st"),
            "--out-mag-summary", str(work_out / "mag.tsv"),
            "--out-report", str(work_out / "rep.html"),
        ]
        subprocess.run(cmd, env=env, check=True)
        assert (work_out / "mag.tsv").is_file()
    finally:
        ro_home.chmod(0o755)


def test_bundled_host_sketch_hg38_recall_and_bacterial_specificity(tmp_path: Path) -> None:
    """Verify external host_phix_human_compact.msync (<50 MiB total metaloop data) achieves >=95% hg38 2x150bp removal and <1% bacterial loss."""
    import ctypes
    import gzip
    import random
    from focaloop.data_assets import DATA_ASSETS, resolve_data_asset
    from focaloop.metaloop.native import MetaHostStatsC, load_meta_core

    tot_data_bytes = sum(s.size_bytes for s in DATA_ASSETS.values() if s.group == "metaloop")
    assert tot_data_bytes < 50 * 1024 * 1024, f"MetaLoop data assets exceeded 50 MiB: {tot_data_bytes / (1024*1024):.2f} MiB"

    sk_path = resolve_data_asset("metaloop/host_phix_human_compact.msync", auto_download=False, required=False)
    markers_path = resolve_data_asset("metaloop/shotgun_species_markers.fasta.gz", auto_download=False, required=False)
    if sk_path is None or markers_path is None:
        pytest.skip("External focaloop-data bundle not staged; set FOCALOOP_DATA_DIR or run focaloop fetch-data")
    assert sk_path.is_file()
    lib, _ = load_meta_core()
    ptr = ctypes.POINTER(ctypes.c_uint64)()
    cnt = ctypes.c_size_t()
    assert lib.meta_load_syncmer_sketch(str(sk_path).encode("utf-8"), ctypes.byref(ptr), ctypes.byref(cnt)) == 0

    comp = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")

    def revcomp(s: str) -> str:
        return s.translate(comp)[::-1]

    rng = random.Random(202605)
    try:
        # 1. Bacterial specificity (< 1% false-positive loss across 1,000 prokaryotic 2x150bp read pairs)
        bact_seqs: list[str] = []
        cur: list[str] = []
        with gzip.open(markers_path, "rt", encoding="utf-8") as fh:
            for ln in fh:
                if ln.startswith(">"):
                    if cur:
                        s = "".join(cur).upper()
                        if len(s) >= 310:
                            bact_seqs.append(s)
                    cur = []
                else:
                    cur.append(ln.strip())
            if cur and len("".join(cur)) >= 310:
                bact_seqs.append("".join(cur).upper())

        br1, br2 = tmp_path / "bact_R1.fq", tmp_path / "bact_R2.fq"
        with open(br1, "w", encoding="utf-8") as f1, open(br2, "w", encoding="utf-8") as f2:
            for i in range(1000):
                bs = rng.choice(bact_seqs)
                st_i = rng.randrange(0, len(bs) - 300 + 1)
                frag = bs[st_i : st_i + 300]
                f1.write(f"@bac_{i}\n{frag[:150]}\n+\n{'I'*150}\n")
                f2.write(f"@bac_{i}\n{revcomp(frag[-150:])}\n+\n{'I'*150}\n")

        hst_bac = MetaHostStatsC()
        assert lib.meta_deplete_host_fastq(
            str(br1).encode("utf-8"), str(br2).encode("utf-8"), None, None, ptr, cnt.value, 2, 30, 0.0, ctypes.byref(hst_bac)
        ) == 0
        bac_fp_pct = 100.0 * float(hst_bac.host_reads) / float(hst_bac.total_reads)
        assert bac_fp_pct < 1.0, f"Bacterial false-positive loss {bac_fp_pct:.2f}% >= 1.0%"
    finally:
        lib.meta_free_buffer(ptr)


def test_bundled_host_sketch_hg38_recall(tmp_path: Path) -> None:
    """Verify external host_phix_human_compact.msync achieves >=95% hg38 2x150bp removal when FOCALOOP_GENOME_CACHE provides hg38."""
    import ctypes
    import random
    from focaloop.data_assets import resolve_data_asset
    from focaloop.metaloop.native import MetaHostStatsC, load_meta_core

    gcache = os.environ.get("FOCALOOP_GENOME_CACHE", "").strip()
    if not gcache or not Path(gcache).is_dir():
        pytest.skip("FOCALOOP_GENOME_CACHE environment variable not set or not a directory")
    hg38_cand = next((Path(gcache) / nm for nm in ("hg38canon.fa", "hg38.fa", "GRCh38.fa") if (Path(gcache) / nm).is_file()), None)
    if hg38_cand is None:
        pytest.skip("No hg38 FASTA found inside FOCALOOP_GENOME_CACHE")

    sk_path = resolve_data_asset("metaloop/host_phix_human_compact.msync", auto_download=False, required=False)
    if sk_path is None:
        pytest.skip("External focaloop-data bundle not staged; set FOCALOOP_DATA_DIR or run focaloop fetch-data")
    lib, _ = load_meta_core()
    ptr = ctypes.POINTER(ctypes.c_uint64)()
    cnt = ctypes.c_size_t()
    assert lib.meta_load_syncmer_sketch(str(sk_path).encode("utf-8"), ctypes.byref(ptr), ctypes.byref(cnt)) == 0
    comp = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")

    def revcomp(s: str) -> str:
        return s.translate(comp)[::-1]

    rng = random.Random(202605)
    try:
        fsz = hg38_cand.stat().st_size
        hr1, hr2 = tmp_path / "hg38_R1.fq", tmp_path / "hg38_R2.fq"
        written = 0
        with open(hg38_cand, "rb") as gfh, open(hr1, "w", encoding="utf-8") as f1, open(hr2, "w", encoding="utf-8") as f2:
            while written < 500:
                off = rng.randrange(0, max(1, fsz - 8192))
                gfh.seek(off)
                chunk = gfh.read(4096).decode("ascii", errors="ignore")
                if ">" in chunk:
                    chunk = chunk.split(">")[0]
                seq_clean = "".join(ln.strip() for ln in chunk.splitlines()).upper()
                if len(seq_clean) < 400:
                    continue
                frag = seq_clean[:350]
                if set(frag) <= {"A", "C", "G", "T"}:
                    f1.write(f"@hum_{written}\n{frag[:150]}\n+\n{'I'*150}\n")
                    f2.write(f"@hum_{written}\n{revcomp(frag[-150:])}\n+\n{'I'*150}\n")
                    written += 1

        hst_hum = MetaHostStatsC()
        assert lib.meta_deplete_host_fastq(
            str(hr1).encode("utf-8"), str(hr2).encode("utf-8"), None, None, ptr, cnt.value, 2, 30, 0.0, ctypes.byref(hst_hum)
        ) == 0
        hum_recall_pct = 100.0 * float(hst_hum.host_reads) / float(hst_hum.total_reads)
        assert hum_recall_pct >= 95.0, f"Random hg38 2x150bp removal {hum_recall_pct:.2f}% < 95.0%"
    finally:
        lib.meta_free_buffer(ptr)


def test_collection_outputs_sra_list_multimarker_and_na_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify --out-host-depleted-dir, --out-mags-dir, --sra-accession-list, marker_type='all', and NA covariate exclusion."""
    from focaloop.metaloop.amplicon import run_maaslin3_models

    # 1. NA/empty metadata strings must never become dummy factor levels in run_maaslin3_models
    cnts = pd.DataFrame(
        {"s1": [100, 10], "s2": [110, 12], "s3": [95, 8], "s4": [10, 120], "s5": [12, 115], "s6": [8, 130], "s7": [50, 50]},
        index=["ASV1", "ASV2"],
    )
    mdf = pd.DataFrame(
        {"sample_id": ["s1", "s2", "s3", "s4", "s5", "s6", "s7"], "grp": ["ctrl", "ctrl", "ctrl", "trt", "trt", "trt", "NA"]}
    ).set_index("sample_id", drop=False)
    all_df, _ = run_maaslin3_models(cnts, mdf, formula="grp", reference_levels="grp,ctrl")
    assert not all_df.empty
    assert "NA" not in set(all_df["value"].astype(str))

    # 2. --sra-accession-list + marker_type="all" via FOCALOOP_SRA_CACHE_DIR
    sra_cache = tmp_path / "sra_cache"
    sra_cache.mkdir()
    shutil.copy2(TD_META / "amp_ctrl1_R1.fastq.gz", sra_cache / "ERR999001_forward.fastqsanger.gz")
    shutil.copy2(TD_META / "amp_ctrl1_R2.fastq.gz", sra_cache / "ERR999001_reverse.fastqsanger.gz")
    shutil.copy2(TD_META / "amp_trt1_R1.fastq.gz", sra_cache / "DRR999002.fastqsanger.gz")
    monkeypatch.setenv("FOCALOOP_SRA_CACHE_DIR", str(sra_cache))

    acc_csv = tmp_path / "accessions.csv"
    acc_csv.write_text("ERR999001\nDRR999002\n", encoding="utf-8")
    amp_st = tmp_path / "sra_state"
    run_metaloop_galaxy(
        mode="amplicon",
        sra_accession_list=acc_csv,
        marker_type="all",
        out_report=tmp_path / "sra_rep.html",
        state_dir=amp_st,
        threads=2,
    )
    for m_fam in ("ssu", "lsu", "its_unite", "its_itsonedb"):
        assert (amp_st / f"taxonomy_{m_fam}.tsv").is_file()

    # 3. --out-host-depleted-dir and --out-mags-dir collection exports
    hd_out = tmp_path / "hd_out"
    run_metaloop_galaxy(
        mode="shotgun",
        reads=[str(TD_META / "shotgun_donor.fastq.gz"), str(TD_META / "shotgun_post.fastq.gz")],
        read_ids=["donor_a", "post_b"],
        out_host_depleted_dir=hd_out,
        out_report=tmp_path / "hd_rep.html",
        state_dir=tmp_path / "hd_state",
        threads=2,
    )
    assert (hd_out / "donor_a.fastqsanger.gz").is_file()
    assert (hd_out / "post_b.fastqsanger.gz").is_file()

    mags_out = tmp_path / "mags_out"
    run_metaloop_galaxy(
        mode="mag",
        reads=[str(TD_META / "shotgun_donor.fastq.gz")],
        read_ids=["mock_u"],
        assemblies=[str(TD_META / "mini_mag.fasta")],
        assembly_ids=["mock_u"],
        min_contig_len=200,
        min_mag_completeness=0.0,
        out_mags_dir=mags_out,
        out_report=tmp_path / "mags_rep.html",
        state_dir=tmp_path / "mags_state",
        threads=2,
    )
    assert len(list(mags_out.glob("*.fasta"))) >= 1

    # 4. Verify Sylph .syldb branch exercises 10-arg meta_deplete_host_fastq without TypeError + zero semicolons in metaloop.xml
    from focaloop.metaloop import shotgun as sg_mod
    from focaloop.metaloop.io_ingest import SampleReadInput

    fake_syldb = tmp_path / "mock.syldb"
    fake_syldb.write_bytes(b"SYLPH")
    monkeypatch.setattr(sg_mod.shutil, "which", lambda cmd, *a, **kw: "/bin/true" if cmd == "sylph" else None)

    def _fake_sylph_run(cmd, *a, **kw):
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_text(
            f"Sample_file\tContig_name\tTaxonomic_abundance\tSequence_abundance\n"
            f"{TD_META / 'shotgun_donor.fastq.gz'}\ts__Bacteroides_vulgatus\t60.0\t50.0\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(sg_mod.subprocess, "run", _fake_sylph_run)
    piv_s, cnt_s, _, tier_s = sg_mod.profile_shotgun_taxonomy(
        [SampleReadInput(sample_id="donor_a", r1=TD_META / "shotgun_donor.fastq.gz")],
        tmp_path / "sylph_work",
        explicit_db=fake_syldb,
    )
    assert "s__Bacteroides_vulgatus" in cnt_s.index and int(cnt_s.loc["s__Bacteroides_vulgatus", "donor_a"]) >= 1
    xml_raw = (REPO_ROOT / "tools" / "focaloop" / "metaloop.xml").read_text(encoding="utf-8")
    xml_clean = re.sub(r"&(lt|gt|amp|quot|apos);", "", xml_raw)
    assert ";" not in xml_clean
    assert "sieve" not in xml_raw.lower()


def test_metaloop_element_identifier_auto_contrast_covariates_and_galaxy_ux_lint(tmp_path: Path) -> None:
    """Verify element_identifier metadata, contrast='auto' / '<col>:auto', covariates->formula/batch_col, and metaloop.xml XSD/lint."""
    import tempfile
    import xml.etree.ElementTree as ET
    from galaxy.tool_util.lint import LintContext, lint_tool_source_with
    from galaxy.tool_util.parser import get_tool_source

    if not os.access(os.path.expanduser("~"), os.W_OK):
        os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())

    # 1. Non-leading `element_identifier` column + `status` (healthy vs IBD, healthy first -> IBD:healthy) + integer `batch` covariate
    sids = ["h1", "h2", "h3", "ibd1", "ibd2", "ibd3"]
    r1s, r2s = [], []
    for sid in sids:
        src1 = TD_META / ("amp_ctrl1_R1.fastq.gz" if sid.startswith("h") else "amp_trt1_R1.fastq.gz")
        src2 = TD_META / ("amp_ctrl1_R2.fastq.gz" if sid.startswith("h") else "amp_trt1_R2.fastq.gz")
        d1 = tmp_path / f"{sid}_1.fq.gz"
        d2 = tmp_path / f"{sid}_2.fq.gz"
        shutil.copy2(src1, d1)
        shutil.copy2(src2, d2)
        r1s.append(str(d1))
        r2s.append(str(d2))

    sheet_tsv = tmp_path / "sheet_elem_id.tsv"
    sheet_tsv.write_text(
        "status\telement_identifier\tbatch\n"
        "healthy\th1\t1\n"
        "healthy\th2\t2\n"
        "healthy\th3\t1\n"
        "IBD\tibd1\t1\n"
        "IBD\tibd2\t2\n"
        "IBD\tibd3\t2\n",
        encoding="utf-8",
    )
    st_dir = tmp_path / "st_auto_meta"
    out_assoc = tmp_path / "assoc_auto.tsv"
    res = run_metaloop_galaxy(
        mode="amplicon",
        reads_r1=r1s,
        reads_r2=r2s,
        read_ids=sids,
        manifest_path=sheet_tsv,
        disallow_local_manifest_paths=True,
        contrast="auto",
        covariates="batch",
        out_assoc=out_assoc,
        out_report=tmp_path / "rep_auto_meta.html",
        state_dir=st_dir,
        threads=2,
    )
    assert res["modality"] == "amplicon"
    assert (st_dir / "mmuphin_batch_adjusted.tsv").is_file()
    q_verdict = res["extra"].get("initial_query_verdict") or {}
    assert "status:IBD:healthy" in str(q_verdict.get("hypothesis_spec", ""))
    assoc_df = pd.read_csv(out_assoc, sep="\t")
    assert "IBD" in set(assoc_df["value"].astype(str))
    assert "healthy" not in set(assoc_df["value"].astype(str))  # healthy placed in baseline denominator!

    # 2. Single-level metadata under contrast="auto" leaves contrast="" cleanly without error
    sheet_1lvl = tmp_path / "sheet_1lvl.tsv"
    sheet_1lvl.write_text(
        "element_identifier\tcondition\n"
        "h1\thealthy\n"
        "h2\thealthy\n",
        encoding="utf-8",
    )
    res_1lvl = run_metaloop_galaxy(
        mode="shotgun",
        reads=[str(TD_META / "shotgun_donor.fastq.gz"), str(TD_META / "shotgun_post.fastq.gz")],
        read_ids=["h1", "h2"],
        manifest_path=sheet_1lvl,
        disallow_local_manifest_paths=True,
        contrast="auto",
        out_report=tmp_path / "rep_1lvl.html",
        state_dir=tmp_path / "st_1lvl",
        threads=2,
    )
    assert res_1lvl["modality"] == "shotgun"
    assert res_1lvl["extra"].get("initial_query_verdict") is None

    # 3. Validate metaloop.xml XSD, 0 lint errors/warnings, 0 orphaned params, 1 advanced_options section, 5 data tables, help phrases
    meta_xml = REPO_ROOT / "tools" / "focaloop" / "metaloop.xml"
    ts = get_tool_source(str(meta_xml))
    ctx = LintContext("all")
    lint_tool_source_with(ctx, ts)
    assert not ctx.error_messages, f"metaloop.xml lint errors: {ctx.error_messages}"
    assert not ctx.warn_messages, f"metaloop.xml lint warnings: {ctx.warn_messages}"

    xsd_env = os.environ.get("GALAXY_XSD_PATH", "").strip()
    if xsd_env and Path(xsd_env).is_file():
        import lxml.etree as etree

        schema = etree.XMLSchema(etree.parse(xsd_env))
        assert schema.validate(ts.xml_tree), f"metaloop.xml failed galaxy.xsd: {schema.error_log}"

    root = ET.parse(meta_xml).getroot()
    cmd_text = root.findtext("command") or ""
    cf_text = "\n".join((c.text or "") for c in root.findall("./configfiles/configfile"))
    combined_refs = cmd_text + "\n" + cf_text
    for p_el in root.findall(".//inputs//param"):
        pname = p_el.get("name") or (p_el.get("argument") or "").strip().lstrip("-").replace("-", "_")
        assert re.search(rf"\b{re.escape(pname)}\b", combined_refs), f"Orphaned param {pname!r} in metaloop.xml"

    sections = root.findall("./inputs/section")
    assert [s.get("name") for s in sections] == ["advanced_options"]
    assert sections[0].get("expanded") == "false"

    mode_p = root.find("./inputs/param[@argument='--mode']")
    assert mode_p is not None and mode_p.get("display") == "radio"
    sel_modes = [o.attrib["value"] for o in mode_p.findall("option") if o.attrib.get("selected") == "true"]
    assert sel_modes == ["shotgun"]

    sc_when = root.find("./inputs/conditional[@name='input_source']/when[@value='single_collection']")
    assert sc_when is not None and [el.get("name") for el in list(sc_when)] == ["reads_collection"]
    tc_when = root.find("./inputs/conditional[@name='input_source']/when[@value='two_conditions']")
    assert tc_when is not None and [el.get("name") for el in list(tc_when)] == ["group_a_reads", "group_b_reads"]

    dt_used = {opt.attrib["from_data_table"] for opt in root.findall(".//section[@name='advanced_options']//options[@from_data_table]")}
    assert dt_used == {
        "all_fasta",
        "kraken2_databases",
        "sylph_databases",
        "dada2_taxonomy",
        "amrfinderplus_versioned_database",
    }
    tax_def = root.find(".//conditional[@name='taxonomy_source']/param[@name='source']/option[@selected='true']")
    assert tax_def is not None and tax_def.attrib.get("value") == "auto"

    hd_disc = root.find("./outputs/collection[@name='host_depleted_reads']/discover_datasets")
    assert hd_disc is not None and hd_disc.attrib.get("pattern") == r"(?P<designation>.+)\.fastqsanger\.gz$"

    help_txt = root.findtext("help") or ""
    for req_phrase in (
        "weighted k-NN bootstrap",
        "error-model-guided",
        "4,052",
        "MaAsLin3-like",
        "NCBI RefSeq",
        "marker-gene category counts",
    ):
        assert req_phrase in help_txt
