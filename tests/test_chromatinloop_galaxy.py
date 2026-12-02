"""End-to-end tests for Focaloop ChromatinLoop (1D ATAC/ChIP/CUT&RUN, 3D Hi-C, BigWig v4, Cooler v3, Focaloop Query, and Galaxy XML lint)."""

from __future__ import annotations

import gzip
from pathlib import Path
import random
import shutil
import struct
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import pandas as pd
import pytest

from focaloop.chromatinloop.runner import run_chromatinloop_galaxy
from focaloop.ops import run_query

REPO_ROOT = Path(__file__).resolve().parent.parent


def _revcomp(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def _build_synthetic_chromatin_cohort(base_dir: Path) -> dict[str, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261124)
    chr1 = "".join(rng.choices("ACGT", k=30_000))
    chr2 = "".join(rng.choices("ACGT", k=20_000))
    spike = "".join(rng.choices("ACGT", k=12_000))

    ref_fa = base_dir / "genome.fa"
    ref_fa.write_text(f">chr1\n{chr1}\n>chr2\n{chr2}\n", encoding="utf-8")
    spike_fa = base_dir / "spike.fa"
    spike_fa.write_text(f">ecoli_chr\n{spike}\n", encoding="utf-8")

    gtf = base_dir / "genes.gtf"
    gtf.write_text(
        'chr1\tRefSeq\tgene\t3000\t4500\t.\t+\t.\tgene_id "G1"; gene_name "PROM_OPEN";\n'
        'chr1\tRefSeq\ttranscript\t3000\t4500\t.\t+\t.\tgene_id "G1"; transcript_id "T1"; gene_name "PROM_OPEN";\n'
        'chr1\tRefSeq\tgene\t14000\t15500\t.\t+\t.\tgene_id "G2"; gene_name "HOUSEKEEP";\n'
        'chr2\tRefSeq\tgene\t8000\t9500\t.\t-\t.\tgene_id "G3"; gene_name "REPRESSED";\n',
        encoding="utf-8",
    )

    def _emit_pe_sample(prefix: Path, loci_counts: list[tuple[str, int, int]], n_bg: int = 30, n_spike_reads: int = 0) -> tuple[Path, Path]:
        r1_p = Path(f"{prefix}_R1.fastq.gz")
        r2_p = Path(f"{prefix}_R2.fastq.gz")
        seq_map = {"chr1": chr1, "chr2": chr2, "spike": spike}
        rid = 0
        with gzip.open(r1_p, "wt", encoding="utf-8") as f1, gzip.open(r2_p, "wt", encoding="utf-8") as f2:
            for cname, center, cnt in loci_counts:
                sref = seq_map[cname]
                for i in range(cnt):
                    rid += 1
                    st = center - 70 + (i % 55) + rng.randint(-15, 15)
                    flen = 105 + (i % 35)
                    frag = sref[st : st + flen]
                    q1 = frag[:50]
                    q2 = _revcomp(frag[-50:])
                    f1.write(f"@r{rid}\n{q1}\n+\n{'I'*len(q1)}\n")
                    f2.write(f"@r{rid}\n{q2}\n+\n{'I'*len(q2)}\n")
            for _ in range(n_bg):
                rid += 1
                st = rng.randint(200, len(chr1) - 400)
                frag = chr1[st : st + 140]
                f1.write(f"@bg{rid}\n{frag[:50]}\n+\n{'I'*50}\n")
                f2.write(f"@bg{rid}\n{_revcomp(frag[-50:])}\n+\n{'I'*50}\n")
            for i in range(n_spike_reads):
                rid += 1
                st = 500 + (i * 45) % (len(spike) - 800)
                frag = spike[st : st + 130]
                f1.write(f"@sp{rid}\n{frag[:50]}\n+\n{'I'*50}\n")
                f2.write(f"@sp{rid}\n{_revcomp(frag[-50:])}\n+\n{'I'*50}\n")
        return r1_p, r2_p

    out: dict[str, Path] = {"ref_fa": ref_fa, "spike_fa": spike_fa, "gtf": gtf}
    # Treated has strong opening at chr1:3000 (PROM_OPEN), shared peak at chr1:14000, closed at chr2:9500
    for r_i in (1, 2, 3):
        p1, p2 = _emit_pe_sample(
            base_dir / f"trt{r_i}",
            [("chr1", 3000, 140 + r_i * 6), ("chr1", 14000, 75 + r_i * 3), ("chr2", 9500, 14)],
            n_spike_reads=25,
        )
        out[f"trt{r_i}_r1"], out[f"trt{r_i}_r2"] = p1, p2
    for r_i in (1, 2, 3):
        p1, p2 = _emit_pe_sample(
            base_dir / f"ctrl{r_i}",
            [("chr1", 3000, 15 + r_i), ("chr1", 14000, 72 + r_i * 4), ("chr2", 9500, 130 + r_i * 5)],
            n_spike_reads=25,
        )
        out[f"ctrl{r_i}_r1"], out[f"ctrl{r_i}_r2"] = p1, p2

    # Background IgG uniform control
    igg1, igg2 = _emit_pe_sample(base_dir / "igg1", [], n_bg=150, n_spike_reads=25)
    out["igg_r1"], out["igg_r2"] = igg1, igg2

    # Synthetic 3D Hi-C reads with HindIII ligation junctions and long-range cis + trans contacts
    hic1 = base_dir / "hic_R1.fastq.gz"
    hic2 = base_dir / "hic_R2.fastq.gz"
    with gzip.open(hic1, "wt", encoding="utf-8") as f1, gzip.open(hic2, "wt", encoding="utf-8") as f2:
        for i in range(240):
            if i < 180:
                a_st = 1000 + (i * 60) % 12000
                b_st = min(len(chr1) - 100, a_st + 6000 + (i % 5) * 1500)
                s1 = chr1[a_st : a_st + 36] + "AAGCTAGCTT" + chr1[b_st : b_st + 14]
                s2 = _revcomp(chr1[b_st : b_st + 50])
            else:
                a_st = 1500 + (i * 50) % 15000
                b_st = 2000 + (i * 40) % 12000
                s1 = chr1[a_st : a_st + 50]
                s2 = _revcomp(chr2[b_st : b_st + 50])
            f1.write(f"@hic{i}\n{s1}\n+\n{'I'*len(s1)}\n")
            f2.write(f"@hic{i}\n{s2}\n+\n{'I'*len(s2)}\n")
    out["hic_r1"], out["hic_r2"] = hic1, hic2
    return out


def test_chromatinloop_1d_zero_manifest_and_warm_query(tmp_path):
    ds = _build_synthetic_chromatin_cohort(tmp_path / "synth")
    bw_dir = tmp_path / "bws"
    state_arc = tmp_path / "chrom.focaloop.tar.zst"
    peaks_bed = tmp_path / "consensus.narrowPeak"
    counts_tsv = tmp_path / "counts.tsv"
    de_tsv = tmp_path / "de.tsv"
    rep_html = tmp_path / "report.html"

    meta = run_chromatinloop_galaxy(
        assay="atac",
        ref_fasta=ds["ref_fa"],
        ref_gtf=ds["gtf"],
        reads_r1=[str(ds["trt1_r1"]), str(ds["trt2_r1"]), str(ds["trt3_r1"])],
        reads_r2=[str(ds["trt1_r2"]), str(ds["trt2_r2"]), str(ds["trt3_r2"])],
        read_ids=["trt1", "trt2", "trt3"],
        group_a_label="treated",
        group_b_r1=[str(ds["ctrl1_r1"]), str(ds["ctrl2_r1"]), str(ds["ctrl3_r1"])],
        group_b_r2=[str(ds["ctrl1_r2"]), str(ds["ctrl2_r2"]), str(ds["ctrl3_r2"])],
        group_b_ids=["ctrl1", "ctrl2", "ctrl3"],
        group_b_label="control",
        min_mapq=10,
        threads=2,
        state_dir=tmp_path / "state_dir",
        state_archive=state_arc,
        out_peaks=peaks_bed,
        out_counts=counts_tsv,
        out_de=de_tsv,
        out_bigwigs_dir=bw_dir,
        out_report=rep_html,
    )
    assert meta["engine"] == "chromatinloop"
    assert meta["assay"] == "atac"
    assert state_arc.is_file()

    # Verify BigWig v4 magic bytes (0x888FFC26) on both per-sample and condition-mean BigWigs
    bw_files = sorted(bw_dir.glob("*.bw"))
    assert len(bw_files) >= 8  # 6 samples + mean_treated.bw + mean_control.bw
    for bwf in bw_files:
        magic = struct.unpack("<I", bwf.read_bytes()[:4])[0]
        assert magic == 0x888FFC26, f"{bwf.name}: invalid BigWig magic {hex(magic)}"

    # Verify PyDESeq2 differential accessibility calls identify PROM_OPEN (+LFC) and REPRESSED (-LFC)
    de_df = pd.read_csv(de_tsv, sep="\t")
    assert len(de_df) >= 3
    sig_open = de_df[(de_df["nearest_gene"] == "PROM_OPEN") & (de_df["log2FoldChange"] > 1.5)]
    sig_rep = de_df[(de_df["nearest_gene"] == "REPRESSED") & (de_df["log2FoldChange"] < -1.5)]
    assert not sig_open.empty and float(sig_open["padj"].iloc[0]) < 0.05
    assert not sig_rep.empty and float(sig_rep["padj"].iloc[0]) < 0.05

    # Verify zero-byte offline Focaloop Query contrast (reversed control:treated + gene hypothesis)
    q_tbl = tmp_path / "q.tsv"
    q_ver = tmp_path / "q.json"
    q_rep = tmp_path / "q.html"
    q_arc = tmp_path / "q_next.focaloop.tar.zst"
    q_res = run_query(
        state_arc,
        "condition:control:treated",
        "human",
        q_tbl,
        q_ver,
        hypothesis="PROM_OPEN",
        mode="contrast",
        out_report=q_rep,
        out_state_archive=q_arc,
    )
    assert q_res["new_bytes"] == 0
    assert q_res["engine"] == "chromatinloop"
    assert q_arc.is_file()
    q_df = pd.read_csv(q_tbl, sep="\t")
    prom_q = q_df[q_df["nearest_gene"] == "PROM_OPEN"]
    assert not prom_q.empty and float(prom_q["log2FoldChange"].iloc[0]) < -1.5
    assert "ChromatinLoop" in q_rep.read_text(encoding="utf-8")


def test_chromatinloop_cutandrun_spikein_dat_sniff_and_3d_hic_cooler(tmp_path):
    ds = _build_synthetic_chromatin_cohort(tmp_path / "synth2")

    # Rename inputs to extensionless Galaxy .dat paths to prove magic-byte sniffing
    ref_dat = tmp_path / "dataset_001.dat"
    spike_dat = tmp_path / "dataset_002.dat"
    r1_dat = tmp_path / "dataset_003.dat"
    r2_dat = tmp_path / "dataset_004.dat"
    igg1_dat = tmp_path / "dataset_005.dat"
    igg2_dat = tmp_path / "dataset_006.dat"
    shutil.copyfile(ds["ref_fa"], ref_dat)
    shutil.copyfile(ds["spike_fa"], spike_dat)
    shutil.copyfile(ds["trt1_r1"], r1_dat)
    shutil.copyfile(ds["trt1_r2"], r2_dat)
    shutil.copyfile(ds["igg_r1"], igg1_dat)
    shutil.copyfile(ds["igg_r2"], igg2_dat)

    meta_cnr = run_chromatinloop_galaxy(
        assay="cutandrun",
        ref_fasta=ref_dat,
        spikein_fasta=spike_dat,
        reads_r1=[str(r1_dat)],
        reads_r2=[str(r2_dat)],
        read_ids=["cnr_rep1"],
        control_r1=[str(igg1_dat)],
        control_r2=[str(igg2_dat)],
        control_ids=["igg_ctrl"],
        min_mapq=10,
        threads=2,
        state_dir=tmp_path / "cnr_state",
        out_peaks=tmp_path / "cnr.narrowPeak",
        out_counts=tmp_path / "cnr_counts.tsv",
        out_de=tmp_path / "cnr_summary.tsv",
        out_bigwigs_dir=tmp_path / "cnr_bw",
        out_report=tmp_path / "cnr.html",
    )
    assert meta_cnr["summary"]["normalization"] == "spikein"
    assert meta_cnr["summary"]["n_consensus_peaks"] >= 1

    # 3D Hi-C auto-detection -> ICE-balanced Cooler v3 (.cool + .mcool)
    cool_p = tmp_path / "hic.cool"
    mcool_p = tmp_path / "hic.mcool"
    pairs_p = tmp_path / "hic.pairs.gz"
    meta_hic = run_chromatinloop_galaxy(
        assay="auto",
        ref_fasta=ds["ref_fa"],
        reads_r1=[str(ds["hic_r1"])],
        reads_r2=[str(ds["hic_r2"])],
        read_ids=["hic_lib"],
        hic_bin_size=2000,
        min_mapq=10,
        threads=2,
        state_dir=tmp_path / "hic_state",
        out_cool=cool_p,
        out_mcool=mcool_p,
        out_pairs=pairs_p,
        out_report=tmp_path / "hic.html",
    )
    assert meta_hic["assay"] == "hic"
    assert meta_hic["summary"]["chemistry"] == "hindiii"
    assert cool_p.is_file() and mcool_p.is_file() and pairs_p.is_file()

    with h5py.File(cool_p, "r") as h5f:
        assert h5f.attrs["format"] == "HDF5::Cooler"
        assert int(h5f.attrs["format-version"]) == 3
        assert int(h5f.attrs["sum"]) >= 70
        weights = h5f["bins/weight"][:]
        assert np.isfinite(weights).sum() > 0

    with h5py.File(mcool_p, "r") as h5m:
        assert h5m.attrs["format"] == "HDF5::MCOOL"
        assert "2000" in h5m["resolutions"]


def test_chromatinloop_sample_sheet_auto_contrast_custom_column_and_covariates(tmp_path):
    ds = _build_synthetic_chromatin_cohort(tmp_path / "synth_sheet")

    # 1. Sample sheet with `element_identifier` + custom grouping column `genotype` (WT first so auto-baseline flips to KO:WT) + integer `batch`
    sheet_2grp = tmp_path / "attached_sheet.tsv"
    sheet_2grp.write_text(
        "element_identifier\tgenotype\tbatch\n"
        "ctrl1\tWT\t1\n"
        "ctrl2\tWT\t2\n"
        "ctrl3\tWT\t1\n"
        "trt1\tKO\t1\n"
        "trt2\tKO\t2\n"
        "trt3\tKO\t2\n",
        encoding="utf-8",
    )
    de_auto = tmp_path / "de_auto.tsv"
    st_auto = tmp_path / "st_auto"
    meta_auto = run_chromatinloop_galaxy(
        assay="atac",
        ref_fasta=ds["ref_fa"],
        ref_gtf=ds["gtf"],
        manifest_path=sheet_2grp,
        disallow_local_manifest_paths=True,
        reads_r1=[
            str(ds["ctrl1_r1"]), str(ds["ctrl2_r1"]), str(ds["ctrl3_r1"]),
            str(ds["trt1_r1"]), str(ds["trt2_r1"]), str(ds["trt3_r1"]),
        ],
        reads_r2=[
            str(ds["ctrl1_r2"]), str(ds["ctrl2_r2"]), str(ds["ctrl3_r2"]),
            str(ds["trt1_r2"]), str(ds["trt2_r2"]), str(ds["trt3_r2"]),
        ],
        read_ids=["ctrl1", "ctrl2", "ctrl3", "trt1", "trt2", "trt3"],
        contrast="auto",
        covariates="batch",
        min_mapq=10,
        threads=2,
        state_dir=st_auto,
        out_de=de_auto,
        out_report=tmp_path / "rep_auto.html",
    )
    assert meta_auto["summary"]["contrast"] == "genotype:KO:WT"
    assert meta_auto["design"] == "~C(batch) + genotype"
    saved_meta = pd.read_parquet(st_auto / "sample_metadata.parquet")
    assert "genotype" in saved_meta.columns and "condition" in saved_meta.columns
    assert set(saved_meta["condition"]) == {"KO", "WT"}
    de_df = pd.read_csv(de_auto, sep="\t")
    prom = de_df[de_df["nearest_gene"] == "PROM_OPEN"]
    assert not prom.empty and float(prom["log2FoldChange"].iloc[0]) > 1.5

    # 2. Single-level sample sheet under contrast="auto" gracefully runs single-group peak calling (contrast="")
    sheet_1grp = tmp_path / "single_grp_sheet.tsv"
    sheet_1grp.write_text(
        "element_identifier\ttreatment\n"
        "trt1\tuntreated\n"
        "trt2\tuntreated\n",
        encoding="utf-8",
    )
    meta_1grp = run_chromatinloop_galaxy(
        assay="atac",
        ref_fasta=ds["ref_fa"],
        manifest_path=sheet_1grp,
        disallow_local_manifest_paths=True,
        reads_r1=[str(ds["trt1_r1"]), str(ds["trt2_r1"])],
        reads_r2=[str(ds["trt1_r2"]), str(ds["trt2_r2"])],
        read_ids=["trt1", "trt2"],
        contrast="auto",
        min_mapq=10,
        threads=2,
        state_dir=tmp_path / "st_1grp",
        out_report=tmp_path / "rep_1grp.html",
    )
    assert meta_1grp["summary"]["contrast"] == ""
    assert meta_1grp["summary"]["n_consensus_peaks"] >= 1

    # 3. >= 3 levels under contrast="auto" raises a clear ValueError telling user to select specific Test and Control groups
    sheet_3grp = tmp_path / "three_grp_sheet.tsv"
    sheet_3grp.write_text(
        "element_identifier\tgenotype\n"
        "ctrl1\tWT\n"
        "trt1\thet\n"
        "trt2\tKO\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Select specific Test and Control groups"):
        run_chromatinloop_galaxy(
            assay="atac",
            ref_fasta=ds["ref_fa"],
            manifest_path=sheet_3grp,
            disallow_local_manifest_paths=True,
            reads_r1=[str(ds["ctrl1_r1"]), str(ds["trt1_r1"]), str(ds["trt2_r1"])],
            reads_r2=[str(ds["ctrl1_r2"]), str(ds["trt1_r2"]), str(ds["trt2_r2"])],
            read_ids=["ctrl1", "trt1", "trt2"],
            contrast="auto",
            state_dir=tmp_path / "st_3grp",
            out_report=tmp_path / "rep_3grp.html",
        )


def test_galaxy_tool_util_lint_and_zero_semicolon_xml():
    import os
    import re
    import tempfile

    if not os.access(os.path.expanduser("~"), os.W_OK):
        os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())
    from galaxy.tool_util.lint import LintContext, lint_tool_source_with
    from galaxy.tool_util.parser import get_tool_source

    chrom_xml = REPO_ROOT / "tools" / "focaloop" / "chromatinloop.xml"
    raw_text = chrom_xml.read_text(encoding="utf-8")
    assert "\x3b" not in raw_text, "chromatinloop.xml must contain zero semicolons across the entire file"
    assert "sieve" not in raw_text.lower(), "chromatinloop.xml must contain zero 'sieve' / 'sieving'"

    ts = get_tool_source(str(chrom_xml))
    ctx = LintContext("all")
    lint_tool_source_with(ctx, ts)
    assert not ctx.error_messages, f"chromatinloop.xml lint errors: {ctx.error_messages}"
    assert not ctx.warn_messages, f"chromatinloop.xml lint warnings: {ctx.warn_messages}"

    xsd_env = os.environ.get("GALAXY_XSD_PATH", "").strip()
    if xsd_env and Path(xsd_env).is_file():
        import lxml.etree as etree

        schema = etree.XMLSchema(etree.parse(xsd_env))
        assert schema.validate(ts.xml_tree), f"chromatinloop.xml failed galaxy.xsd: {schema.error_log}"

    root = ET.parse(chrom_xml).getroot()
    cmd_text = root.findtext("command") or ""
    cf_text = "\n".join((c.text or "") for c in root.findall("./configfiles/configfile"))
    combined_refs = cmd_text + "\n" + cf_text

    # Zero orphaned params
    for p_el in root.findall(".//inputs//param"):
        pname = p_el.get("name") or (p_el.get("argument") or "").strip().lstrip("-").replace("-", "_")
        assert re.search(rf"\b{re.escape(pname)}\b", combined_refs), f"Orphaned param {pname!r} in chromatinloop.xml"

    # Consumer-grade UX invariants: 1 collapsed advanced_options section, radio steps, lean collection pickers
    sections = root.findall("./inputs/section")
    assert [s.get("name") for s in sections] == ["advanced_options"]
    assert sections[0].get("expanded") == "false"

    assay_p = root.find("./inputs/param[@argument='--assay']")
    assert assay_p is not None and assay_p.get("display") == "radio"
    cached_when = root.find("./inputs/conditional[@name='ref_source']/when[@value='cached']")
    assert cached_when is not None and [el.get("name") for el in list(cached_when)] == ["cached_fasta"]

    two_cond_when = root.find("./inputs/conditional[@name='input_source']/when[@value='two_conditions']")
    assert two_cond_when is not None and [el.get("name") for el in list(two_cond_when)] == ["group_a_reads", "group_b_reads"]
    single_grp_when = root.find("./inputs/conditional[@name='input_source']/when[@value='single_group']")
    assert single_grp_when is not None and [el.get("name") for el in list(single_grp_when)] == ["single_reads"]

    assert "--assay 'hic'" in cmd_text and "precomputed_pairs" in cmd_text
    help_txt = root.findtext("help") or ""
    assert "12.5%" not in help_txt and "continuous covariates" not in help_txt.lower()
    for req_phrase in ("25%", "50%", "75%", "100%", "~C(batch) + condition", "never independent biological confirmation"):
        assert req_phrase in help_txt

    for t in root.findall(".//tests/test"):
        for param_el in t.iter("param"):
            val = param_el.get("value") or ""
            if "/" in val or val.endswith((".zst", ".fa", ".gtf", ".gz")):
                for item in val.split(","):
                    td_file = REPO_ROOT / "tools" / "focaloop" / "test-data" / item.strip()
                    assert td_file.is_file(), f"Missing test-data file {td_file}"
                    assert td_file.stat().st_size < 1_000_000
