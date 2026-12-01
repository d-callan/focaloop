"""WS3b Ultrareview remediation & central-claim verification suite for ExpressionLoop / PanExpr."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from focaloop.panexpr import _fast_c
from focaloop.panexpr.catalog import (
    AssemblySpec,
    build_catalog,
    build_intron_decoys,
    build_spliced_transcripts,
    effective_length,
    effective_lengths_array,
)
from focaloop.panexpr.kernels import MappyKernel, RunAccumulator
from focaloop.panexpr.logan_expr import detect_antisense_genes, run_logan_expression_cohort
from focaloop.panexpr.loop import Focaloop, LoopConfig
from focaloop.panexpr.manifest import FastqFile, Run, StudyManifest
from focaloop.panexpr.regime import AssemblyInput, classify
from focaloop.panexpr.solver import (
    de_with_uncertainty,
    gene_level_tables,
    infer_strandedness,
    quantify_cohort,
    refit_genes_with_depth_offsets,
    run_pydeseq2,
    transcript_level_table,
)
from focaloop.runners_expression import (
    _detect_organism_mode,
    _postprocess_panexpr_report_html,
    resolve_expression_manifest,
    run_expressionloop_galaxy,
)


REPO = Path(__file__).resolve().parents[1]
TEST_DATA = REPO / "tools" / "focaloop" / "test-data" / "expressionloop"


def _rand_dna(rng: np.random.Generator, length: int) -> str:
    return "".join(rng.choice(np.array(["A", "C", "G", "T"]), size=length))


def _mutate_dna(rng: np.random.Generator, seq: str, identity: float) -> str:
    arr = list(seq)
    n_mut = int(round(len(arr) * (1.0 - identity)))
    idx = rng.choice(len(arr), size=min(len(arr), max(1, n_mut)), replace=False)
    alts = {"A": "CGT", "C": "AGT", "G": "ACT", "T": "ACG"}
    for i in idx:
        arr[int(i)] = alts[arr[int(i)]][int(rng.integers(0, 3))]
    return "".join(arr)


# ---------------------------------------------------------------------------
# 1. G7 Security: Manifest Local-Path & SSRF Guard + Duplicate Replicates + ENA Fallback
# ---------------------------------------------------------------------------

def test_g7_manifest_security_ssrf_duplicate_replicates_and_ena_spot_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify G7 local-path & SSRF guards, duplicate replicate disambiguation, and xsra spot probing."""
    # 1a. Reject /etc/passwd and arbitrary local paths when disallow_local_manifest_paths=True
    etc_sheet = tmp_path / "leak.tsv"
    etc_sheet.write_text(
        "sample_id\tcondition\trun_or_url\n"
        "s1\tcontrol\t/etc/passwd\n"
        "s2\ttreated\t/etc/hostname\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="local filesystem path in manifest"):
        resolve_expression_manifest(etc_sheet, disallow_local_manifest_paths=True)

    # Even when disallow_local_manifest_paths=False, sensitive system paths (/etc/*) are blocked by default
    with pytest.raises(ValueError, match="sensitive system path"):
        resolve_expression_manifest(etc_sheet, disallow_local_manifest_paths=False)

    # Arbitrary non-History local file is also blocked when disallow_local_manifest_paths=True
    local_fq = tmp_path / "secret_user_dataset.fastq"
    local_fq.write_text("@r1\n" + "ACGT" * 25 + "\n+\n" + "I" * 100 + "\n", encoding="utf-8")
    arb_sheet = tmp_path / "arb_local.tsv"
    arb_sheet.write_text(
        f"sample_id\tcondition\trun_or_url\ns1\tcontrol\t{local_fq}\ns2\ttreated\t{local_fq}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="local filesystem path in manifest"):
        resolve_expression_manifest(arb_sheet, disallow_local_manifest_paths=True)

    # End-to-end runner also enforces disallow_local_manifest_paths=True
    with pytest.raises(ValueError, match="local filesystem path in manifest"):
        run_expressionloop_galaxy(
            manifest_path=etc_sheet,
            ref_fasta=TEST_DATA / "ref_primary.fa",
            ref_gtf=TEST_DATA / "ref_primary.gtf",
            contrast="condition:treated:control",
            out_de=tmp_path / "de_sec.tsv",
            out_report=tmp_path / "rep_sec.html",
            state_dir=tmp_path / "st_sec",
            disallow_local_manifest_paths=True,
        )

    # 1b. Block file://, cloud metadata 169.254.169.254, RFC1918 private IPs, and loopback when disallowed
    for bad_uri in (
        "file:///etc/passwd",
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://10.0.0.5/private.fq.gz",
        "http://192.168.1.9/private.fq.gz",
        "http://127.0.0.1:8080/local.fq.gz",
        "http://localhost:9000/local.fq.gz",
    ):
        ssrf_sheet = tmp_path / "ssrf.tsv"
        ssrf_sheet.write_text(
            f"sample_id\tcondition\trun_or_url\ns1\tcontrol\t{bad_uri}\ns2\ttreated\t{bad_uri}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="disallowed|scheme"):
            resolve_expression_manifest(ssrf_sheet, disallow_local_manifest_paths=True)

    # 1c. Explicitly supplied Galaxy History datasets (--reads) ARE allowed with disallow_local_manifest_paths=True,
    #     AND duplicate replicate names across conditions ('rep1' in control and treated) with group__sample read_ids
    #     disambiguate cleanly without colliding!
    dup_sheet = tmp_path / "dup_reps.tsv"
    dup_sheet.write_text(
        "sample_id\tcondition\n"
        "rep1\tcontrol\n"
        "rep2\tcontrol\n"
        "rep1\ttreated\n"
        "rep2\ttreated\n",
        encoding="utf-8",
    )
    mf_dup, meta_dup, all_local_dup = resolve_expression_manifest(
        dup_sheet,
        reads=[
            str(TEST_DATA / "ctrl1.fastq.gz"),
            str(TEST_DATA / "ctrl2.fastq.gz"),
            str(TEST_DATA / "trt1.fastq.gz"),
            str(TEST_DATA / "trt2.fastq.gz"),
        ],
        read_ids=["control__rep1", "control__rep2", "treated__rep1", "treated__rep2"],
        disallow_local_manifest_paths=True,
    )
    assert all_local_dup is True
    assert [r.sample for r in mf_dup.runs] == [
        "control__rep1", "control__rep2", "treated__rep1", "treated__rep2",
    ]
    assert len(set(meta_dup["sample"])) == 4

    # 1d. ENA-failure fallback: never fabricate layout="PE" or read_count = odp_sz // 100; probe xsra spot 1!
    import focaloop.panexpr.manifest as mf_mod
    import focaloop.runners_expression as re_mod

    monkeypatch.setattr(re_mod, " time", re_mod.time, raising=False)
    monkeypatch.setattr(mf_mod, "fetch_ena_filereport", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("ENA down")))
    monkeypatch.setattr(re_mod, "_head_content_length", lambda u, timeout=45.0: 400_000)
    monkeypatch.setattr(re_mod.shutil, "which", lambda name: "/usr/bin/xsra" if name == "xsra" else None)

    def _fake_xsra_run(cmd, **kwargs):
        acc = cmd[2]
        if acc == "SRR900001":
            # 1 biological read -> SE
            out = "@SRR900001.1\n" + "ACGT" * 25 + "\n+\n" + "I" * 100 + "\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        if acc == "SRR900002":
            # 2 biological reads -> PE
            out = (
                "@SRR900002.1/1\n" + "ACGT" * 25 + "\n+\n" + "I" * 100 + "\n"
                "@SRR900002.1/2\n" + "TGCA" * 25 + "\n+\n" + "I" * 100 + "\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="spot probe failed")

    monkeypatch.setattr(re_mod.subprocess, "run", _fake_xsra_run)
    monkeypatch.setattr(re_mod.time, "sleep", lambda *_a: None)

    odp_sheet = tmp_path / "odp.tsv"
    odp_sheet.write_text(
        "sample_id\tcondition\trun_or_url\n"
        "s_se\tcontrol\tSRR900001\n"
        "s_pe\ttreated\tSRR900002\n",
        encoding="utf-8",
    )
    mf_odp, _, _ = resolve_expression_manifest(odp_sheet, disallow_local_manifest_paths=True)
    r_se = mf_odp.run("SRR900001")
    r_pe = mf_odp.run("SRR900002")
    assert r_se.layout == "SE"
    assert r_pe.layout == "PE"
    assert r_se.read_count == 0  # Unfabricated!
    assert r_pe.read_count == 0
    assert len(r_pe.files) == 1  # Single ODP archive URL, never duplicated URL;URL!

    bad_odp_sheet = tmp_path / "odp_bad.tsv"
    bad_odp_sheet.write_text(
        "sample_id\tcondition\trun_or_url\ns_fail\tcontrol\tSRR900099\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="xsra spot probe"):
        resolve_expression_manifest(bad_odp_sheet, disallow_local_manifest_paths=True)


# ---------------------------------------------------------------------------
# 2. Archaeal Auto-Mode, Ensembl-Bacteria GTF Decoys, CDS-Only Eukaryote & Biotypes
# ---------------------------------------------------------------------------

def test_archaeal_auto_mode_ensembl_bacteria_decoys_cds_only_euk_and_pseudogene_biotypes(
    tmp_path: Path,
) -> None:
    """Verify archaeal GFF3 retains all 200 CDS genes, Ensembl-Bacteria GTF retains decoys, and pseudogene biotypes."""
    rng = np.random.default_rng(102)

    # 2a. Archaeal RefSeq GFF3: 3 intron-containing tRNAs + 200 CDS-only protein genes
    arch_seq = _rand_dna(rng, 260_000)
    arch_fa = tmp_path / "archaea.fa"
    arch_fa.write_text(f">NC_arch1\n{arch_seq}\n", encoding="utf-8")

    arch_lines = ["##gff-version 3"]
    for i in range(3):
        base = 500 + i * 600
        arch_lines.append(f"NC_arch1\tRefSeq\tgene\t{base}\t{base + 120}\t.\t+\t.\tID=gene-trna{i};gene_biotype=tRNA")
        arch_lines.append(f"NC_arch1\tRefSeq\ttRNA\t{base}\t{base + 120}\t.\t+\t.\tID=rna-trna{i};Parent=gene-trna{i};gbkey=tRNA")
        arch_lines.append(f"NC_arch1\tRefSeq\texon\t{base}\t{base + 38}\t.\t+\t.\tID=ex-trna{i}-1;Parent=rna-trna{i}")
        arch_lines.append(f"NC_arch1\tRefSeq\texon\t{base + 65}\t{base + 120}\t.\t+\t.\tID=ex-trna{i}-2;Parent=rna-trna{i}")
    for g in range(200):
        s = 4_000 + g * 1_200
        e = s + 750
        arch_lines.append(
            f"NC_arch1\tRefSeq\tgene\t{s}\t{e}\t.\t+\t.\tID=gene-P{g:03d};Name=arcP{g:03d};gene_biotype=protein_coding"
        )
        arch_lines.append(
            f"NC_arch1\tRefSeq\tCDS\t{s}\t{e}\t.\t+\t0\tID=cds-P{g:03d};Parent=gene-P{g:03d};protein_id=WP_{g:06d}.1"
        )
    arch_gff = tmp_path / "archaea.gff3"
    arch_gff.write_text("\n".join(arch_lines) + "\n", encoding="utf-8")

    detected_arch = _detect_organism_mode(arch_gff, "auto")
    assert detected_arch == "prokaryotic"
    cat_arch = build_catalog([AssemblySpec("arch", arch_fa, arch_gff)], detected_arch, "arch", tmp_path / "cat_arch")
    prot_targets = [t for t in cat_arch.gene_targets if t.biotype == "protein_coding"]
    assert len(prot_targets) == 200
    assert len(cat_arch.decoy_ids) > 0

    # 2b. Ensembl-Bacteria GTF (1 exon + 1 CDS per protein gene): auto-detects prokaryotic AND retains decoys
    #     even if explicitly run in eukaryotic mode!
    eb_seq = _rand_dna(rng, 100_000)
    eb_fa = tmp_path / "ens_bact.fa"
    eb_fa.write_text(f">Chromosome\n{eb_seq}\n", encoding="utf-8")
    eb_lines = []
    for g in range(50):
        s = 500 + g * 1_800
        e = s + 900
        eb_lines.append(f'Chromosome\tEnsembl\tgene\t{s}\t{e}\t.\t+\t.\tgene_id "EBG{g:04d}"; gene_biotype "protein_coding";')
        eb_lines.append(
            f'Chromosome\tEnsembl\ttranscript\t{s}\t{e}\t.\t+\t.\tgene_id "EBG{g:04d}"; transcript_id "EBT{g:04d}"; gene_biotype "protein_coding";'
        )
        eb_lines.append(
            f'Chromosome\tEnsembl\texon\t{s}\t{e}\t.\t+\t.\tgene_id "EBG{g:04d}"; transcript_id "EBT{g:04d}"; exon_number "1";'
        )
        eb_lines.append(
            f'Chromosome\tEnsembl\tCDS\t{s}\t{e - 3}\t.\t+\t0\tgene_id "EBG{g:04d}"; transcript_id "EBT{g:04d}";'
        )
    eb_gtf = tmp_path / "ens_bact.gtf"
    eb_gtf.write_text("\n".join(eb_lines) + "\n", encoding="utf-8")

    assert _detect_organism_mode(eb_gtf, "auto") == "prokaryotic"
    cat_eb_auto = build_catalog([AssemblySpec("eb", eb_fa, eb_gtf)], "prokaryotic", "eb", tmp_path / "cat_eb1")
    cat_eb_euk = build_catalog([AssemblySpec("eb", eb_fa, eb_gtf)], "eukaryotic", "eb", tmp_path / "cat_eb2", decoys="auto")
    assert len(cat_eb_auto.decoy_ids) > 0
    assert len(cat_eb_euk.decoy_ids) > 0

    # 2c. CDS-only Eukaryote GFF3 (no exon rows) + Ensembl GFF3 pseudogene & ncRNA_gene biotypes
    euk_seq = _rand_dna(rng, 20_000)
    euk_fa = tmp_path / "euk.fa"
    euk_fa.write_text(f">chr1\n{euk_seq}\n", encoding="utf-8")
    euk_gff = tmp_path / "euk_mixed.gff3"
    euk_gff.write_text(
        "##gff-version 3\n"
        # CDS-only spliced protein gene (2 CDS segments of 300 bp + 400 bp = 700 bp spliced, vs 1100 bp genomic)
        "chr1\tRefSeq\tgene\t500\t1599\t.\t+\t.\tID=gene:G_CDS;Name=CDSGENE;biotype=protein_coding\n"
        "chr1\tRefSeq\tmRNA\t500\t1599\t.\t+\t.\tID=transcript:TX_CDS;Parent=gene:G_CDS\n"
        "chr1\tRefSeq\tCDS\t500\t799\t.\t+\t0\tID=cds1;Parent=transcript:TX_CDS\n"
        "chr1\tRefSeq\tCDS\t1200\t1599\t.\t+\t0\tID=cds2;Parent=transcript:TX_CDS\n"
        # Ensembl GFF3 pseudogene -> pseudogenic_transcript -> exon
        "chr1\tEnsembl\tpseudogene\t3000\t3999\t.\t+\t.\tID=gene:ENSG_PSEUDO;Name=PS1;biotype=processed_pseudogene\n"
        "chr1\tEnsembl\tpseudogenic_transcript\t3000\t3999\t.\t+\t.\tID=transcript:ENST_PSEUDO;Parent=gene:ENSG_PSEUDO;biotype=processed_pseudogene\n"
        "chr1\tEnsembl\texon\t3000\t3399\t.\t+\t.\tParent=transcript:ENST_PSEUDO\n"
        "chr1\tEnsembl\texon\t3600\t3999\t.\t+\t.\tParent=transcript:ENST_PSEUDO\n"
        # RefSeq GFF3 pseudo=true gene without explicit biotype
        "chr1\tRefSeq\tgene\t5000\t5599\t.\t-\t.\tID=gene-RS_PSEUDO;Name=RSPS;pseudo=true\n"
        "chr1\tRefSeq\tCDS\t5000\t5599\t.\t-\t0\tID=cds-RS_PSEUDO;Parent=gene-RS_PSEUDO;pseudo=true\n"
        # Ensembl GFF3 ncRNA_gene -> lnc_RNA -> exon
        "chr1\tEnsembl\tncRNA_gene\t7000\t7999\t.\t+\t.\tID=gene:ENSG_LINC1;Name=LINC1;biotype=lncRNA\n"
        "chr1\tEnsembl\tlnc_RNA\t7000\t7999\t.\t+\t.\tID=transcript:ENST_LINC1;Parent=gene:ENSG_LINC1;biotype=lncRNA\n"
        "chr1\tEnsembl\texon\t7000\t7399\t.\t+\t.\tParent=transcript:ENST_LINC1\n"
        "chr1\tEnsembl\texon\t7600\t7999\t.\t+\t.\tParent=transcript:ENST_LINC1\n",
        encoding="utf-8",
    )
    assert _detect_organism_mode(euk_gff, "auto") == "eukaryotic"
    tx_by_gene = {t.gene_id: t for t in build_spliced_transcripts(AssemblySpec("euk", euk_fa, euk_gff))}
    assert tx_by_gene["G_CDS"].length == 700  # Spliced CDS chain (300 + 400), NOT 1100 unspliced!
    assert "pseudogene" in tx_by_gene["ENSG_PSEUDO"].biotype
    assert tx_by_gene["ENSG_PSEUDO"].biotype != "protein_coding"
    assert tx_by_gene["gene-RS_PSEUDO"].biotype == "pseudogene"
    assert tx_by_gene["ENSG_LINC1"].biotype == "lncRNA"
    assert tx_by_gene["ENSG_LINC1"].symbol == "LINC1"

    # 2d. Secondary FASTA with 0 matching seqids raises ValueError instead of silently yielding 0 targets
    wrong_fa = tmp_path / "wrong_sec.fa"
    wrong_fa.write_text(f">completely_different_chr\n{euk_seq}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="0 extracted gene targets|seqid"):
        build_catalog(
            [AssemblySpec("prim", euk_fa, euk_gff), AssemblySpec("sec_bad", wrong_fa, euk_gff)],
            "eukaryotic",
            "prim",
            tmp_path / "cat_bad_sec",
        )


# ---------------------------------------------------------------------------
# 3. 1-to-1 Ortholog Linking, Paralog Isolation & Multi-Strain Accessory Clustering
# ---------------------------------------------------------------------------

def test_one_to_one_ortholog_linking_paralog_isolation_and_multistrain_accessory(
    tmp_path: Path,
) -> None:
    """Verify 88% B-only paralog never merges into OG_p0 (zero false DE!) and B+C accessories form OG_ACC_*."""
    rng = np.random.default_rng(303)
    n_core = 30
    core_seqs = [_rand_dna(rng, 900) for _ in range(n_core)]
    p0_seq = _rand_dna(rng, 1_000)
    b_para_seq = _mutate_dna(rng, p0_seq, identity=0.88)  # 88% identical B-only paralog!
    dup_seq = _rand_dna(rng, 850)  # Identical tandem paralog present in 2 copies in both A and B
    acc_bc_seq = _rand_dna(rng, 950)  # Shared accessory gene in strains B and C (absent in primary A)

    def _write_strain(name: str, genes: list[tuple[str, str, str]]) -> AssemblySpec:
        fa_parts = ["ACGT" * 50]
        gff_lines = ["##gff-version 3"]
        pos = 201
        for gid, sym, gseq in genes:
            end = pos + len(gseq) - 1
            fa_parts.append(gseq)
            fa_parts.append("TGCA" * 50)
            gff_lines.append(f"{name}_chr\tsrc\tgene\t{pos}\t{end}\t.\t+\t.\tID={gid};Name={sym};biotype=protein_coding")
            gff_lines.append(f"{name}_chr\tsrc\tCDS\t{pos}\t{end}\t.\t+\t0\tID=cds_{gid};Parent={gid}")
            pos = end + 201
        fa_p = tmp_path / f"{name}.fa"
        gff_p = tmp_path / f"{name}.gff3"
        fa_p.write_text(f">{name}_chr\n{''.join(fa_parts)}\n", encoding="utf-8")
        gff_p.write_text("\n".join(gff_lines) + "\n", encoding="utf-8")
        return AssemblySpec(name, fa_p, gff_p)

    genes_a = [("p0", "P0SYM", p0_seq), ("pdup1", "DUP1", dup_seq), ("pdup2", "DUP2", dup_seq)] + [
        (f"a_core_{i:02d}", f"CORE{i:02d}", core_seqs[i]) for i in range(n_core)
    ]
    genes_b = [
        ("b0", "LOC_0001", p0_seq),
        ("b_para", "LOC_9999", b_para_seq),
        ("bdup1", "LOC_D1", dup_seq),
        ("bdup2", "LOC_D2", dup_seq),
        ("b_acc1", "ACCBC", acc_bc_seq),
    ] + [(f"b_core_{i:02d}", f"LOC_C{i:02d}", core_seqs[i]) for i in range(n_core)]
    genes_c = [
        ("c0", "LOC_0001", p0_seq),
        ("c_acc1", "ACCBC", acc_bc_seq),
    ] + [(f"c_core_{i:02d}", f"LOC_C{i:02d}", core_seqs[i]) for i in range(n_core)]

    spec_a = _write_strain("A", genes_a)
    spec_b = _write_strain("B", genes_b)
    spec_c = _write_strain("C", genes_c)

    # 3a. 3-strain catalog check: 1-to-1 primary linking, tandem paralogs, shared OG_ACC_*, symbol preservation
    cat3 = build_catalog([spec_a, spec_b, spec_c], "prokaryotic", "A", tmp_path / "cat3")
    og_p0_members = {t.assembly_id: t.gene_id for t in cat3.groups["OG_p0"]}
    assert og_p0_members == {"A": "p0", "B": "b0", "C": "c0"}
    assert len(cat3.groups["OG_p0"]) == 3  # b_para did NOT merge into OG_p0!
    assert cat3.group_symbols()["OG_p0"] == "P0SYM"  # Primary informative symbol preserved over LOC_0001!

    # Identical primary paralogs pdup1 and pdup2 each get at most 1 copy from B (never 2 B copies on OG_pdup1!)
    assert [t.assembly_id for t in cat3.groups["OG_pdup1"]].count("B") == 1
    assert [t.assembly_id for t in cat3.groups["OG_pdup2"]].count("B") == 1

    # b_para is isolated in OG_B_ONLY_* with present_in_all_strains == False
    b_para_tgt = next(t for t in cat3.gene_targets if t.gene_id == "b_para")
    assert b_para_tgt.group_id.startswith("OG_B_ONLY_")
    assert cat3.present_in_all_strains[b_para_tgt.group_id] is False

    # Shared B+C accessory gene clusters into a single OG_ACC_* group
    b_acc_tgt = next(t for t in cat3.gene_targets if t.gene_id == "b_acc1")
    c_acc_tgt = next(t for t in cat3.gene_targets if t.gene_id == "c_acc1")
    assert b_acc_tgt.group_id == c_acc_tgt.group_id
    assert b_acc_tgt.group_id.startswith("OG_ACC_")
    assert cat3.present_in_all_strains[b_acc_tgt.group_id] is False
    assert cat3.present_in_all_strains["OG_p0"] is True

    # 3b. Cross-strain DE check (A vs B) under EQUAL per-copy expression: zero false DE on OG_p0,
    #     and B-only paralog is flagged as structural_absence rather than transcriptional regulation!
    cat2 = build_catalog([spec_a, spec_b], "prokaryotic", "A", tmp_path / "cat2")
    kern = MappyKernel(threads=2)
    fna2 = cat2.write_fasta(tmp_path / "cat2_targets.fna")
    kern.ensure_index(fna2, tmp_path / "cat2_idx")

    a_targets = [t for t in cat2.gene_targets if t.assembly_id == "A"]
    b_targets = [t for t in cat2.gene_targets if t.assembly_id == "B"]

    def _sample_reads_from_targets(tgts, n_per_copy: int) -> list[tuple[str, str]]:
        out_r = []
        qual = "I" * 100
        for t in tgts:
            for _ in range(n_per_copy):
                st = int(rng.integers(0, len(t.seq) - 100))
                out_r.append((t.seq[st : st + 100], qual))
        return out_r

    accs: dict[str, RunAccumulator] = {}
    runs_2 = []
    for rep_i in range(3):
        for cond_lbl, strain_tgts in (("strainA", a_targets), ("strainB", b_targets)):
            rid = f"{cond_lbl}_r{rep_i + 1}"
            r_obj = Run(rid, rid, cond_lbl, "SE", "RNA-Seq", 5_000, (FastqFile("mem", 1_000_000),))
            runs_2.append(r_obj)
            acc = RunAccumulator(run=r_obj, decoy_ids=cat2.decoy_ids)
            reads_sim = _sample_reads_from_targets(strain_tgts, 120)
            acc.add(kern.map_batch(reads_sim, None, acc.calibrator))
            accs[rid] = acc

    tbl2, _ = quantify_cohort(
        accs, cat2, {}, {}, {r.run_id: infer_strandedness(accs[r.run_id], cat2) for r in runs_2},
        two_way=True, em_iters=80, include_decoys=False,
    )
    gl2 = gene_level_tables(tbl2, cat2, length_offsets=True)
    de2 = de_with_uncertainty(
        gl2["counts_length_scaled"], gl2["avar"], gl2["meta"], ["condition", "strainB", "strainA"],
        design="~condition", dna_prob=gl2["dna_prob"], symbols=cat2.group_symbols(),
        gene_ids=cat2.primary_gene_of_group(),
        present_in_all_strains=gl2["present_in_all_strains"],
        asm_counts=gl2["asm_counts"],
        group_asms=gl2["group_asms"],
    ).set_index("group_id")

    assert abs(float(de2.loc["OG_p0", "log2fc"])) < 0.15
    assert float(de2.loc["OG_p0", "padj"]) > 0.50
    assert de2.loc["OG_p0", "status"] == "non_DE"

    b_para_gid2 = next(t.group_id for t in cat2.gene_targets if t.gene_id == "b_para")
    assert de2.loc[b_para_gid2, "status"] == "structural_absence"
    assert bool(de2.loc[b_para_gid2, "present_in_all_strains"]) is False


# ---------------------------------------------------------------------------
# 4. Exon-Subtracted Intron Decoys Preserving Nested Gene Reads
# ---------------------------------------------------------------------------

def test_exon_subtracted_intron_decoys_preserve_nested_gene_reads(tmp_path: Path) -> None:
    """Verify intron decoys subtract all isoforms' and nested genes' exons so nested genes lose 0 reads."""
    rng = np.random.default_rng(404)
    chr_seq = _rand_dna(rng, 6_000)
    fa = tmp_path / "nested.fa"
    fa.write_text(f">chr1\n{chr_seq}\n", encoding="utf-8")
    gff = tmp_path / "nested.gff3"
    gff.write_text(
        "##gff-version 3\n"
        # Host gene with 2 isoforms spanning 200..4800 (intron 601..4299, alt exon 1100..1350)
        "chr1\tsrc\tgene\t200\t4800\t.\t+\t.\tID=G_HOST;Name=HOST;biotype=protein_coding\n"
        "chr1\tsrc\tmRNA\t200\t4800\t.\t+\t.\tID=TX_H1;Parent=G_HOST\n"
        "chr1\tsrc\texon\t200\t600\t.\t+\t.\tParent=TX_H1\n"
        "chr1\tsrc\texon\t4300\t4800\t.\t+\t.\tParent=TX_H1\n"
        "chr1\tsrc\tmRNA\t200\t4800\t.\t+\t.\tID=TX_H2;Parent=G_HOST\n"
        "chr1\tsrc\texon\t200\t600\t.\t+\t.\tParent=TX_H2\n"
        "chr1\tsrc\texon\t1100\t1350\t.\t+\t.\tParent=TX_H2\n"
        "chr1\tsrc\texon\t4300\t4800\t.\t+\t.\tParent=TX_H2\n"
        # Nested gene sitting inside G_HOST's intron (2000..3100 on '-' strand)
        "chr1\tsrc\tgene\t2000\t3100\t.\t-\t.\tID=G_NESTED;Name=NESTED;biotype=protein_coding\n"
        "chr1\tsrc\tmRNA\t2000\t3100\t.\t-\t.\tID=TX_NEST;Parent=G_NESTED\n"
        "chr1\tsrc\texon\t2000\t3100\t.\t-\t.\tParent=TX_NEST\n",
        encoding="utf-8",
    )

    spec = AssemblySpec("prim", fa, gff)
    txs = build_spliced_transcripts(spec)
    decoys = build_intron_decoys(spec, txs)
    assert len(decoys) == 3  # [601..1099], [1351..1999], [3101..4299]: deduplicated & exon-subtracted!

    # Verify zero k-mer overlap between any decoy sequence and G_NESTED or alt-exon 1100..1350
    cat = build_catalog([spec], "eukaryotic", "prim", tmp_path / "cat_nest")
    nest_tgt = next(t for t in cat.gene_targets if t.gene_id == "G_NESTED")

    kern = MappyKernel(threads=1)
    fna = cat.write_fasta(tmp_path / "nest_targets.fna")
    kern.ensure_index(fna, tmp_path / "nest_idx")

    qual = "I" * 100
    nest_reads = [
        (nest_tgt.seq[int(rng.integers(0, nest_tgt.length - 100)) :][:100], qual)
        for _ in range(500)
    ]
    r_obj = Run("r_nest", "s_nest", "control", "SE", "RNA-Seq", 500, (FastqFile("mem", 100_000),))
    acc = RunAccumulator(run=r_obj, decoy_ids=cat.decoy_ids)
    acc.add(kern.map_batch(nest_reads, None, acc.calibrator))
    tbl, _ = quantify_cohort(
        {"r_nest": acc}, cat, {}, {}, {"r_nest": infer_strandedness(acc, cat)},
        two_way=True, em_iters=50, include_decoys=True,
    )
    df_t = tbl.to_pandas()
    nest_eff = float(df_t.loc[df_t["gene_id"] == "G_NESTED", "effective_count"].sum())
    decoy_eff = float(df_t.loc[df_t["biotype"].str.startswith("decoy"), "effective_count"].sum())
    assert nest_eff >= 495.0  # >=99% of nested-gene reads preserved (was losing ~41% to overlapping intron decoys!)
    assert decoy_eff == pytest.approx(0.0, abs=1.0)


# ---------------------------------------------------------------------------
# 5. Continuous Effective Length, C EM Convergence, Strict BH, Cook's & Zoom Anchoring
# ---------------------------------------------------------------------------

def test_continuous_effective_length_c_em_convergence_strict_bh_cooks_and_zoom_anchoring(
    tmp_path: Path,
) -> None:
    """Verify continuous FLD effective length, C EM PSI convergence, strict BH, Cook's filter, and zoom anchoring."""
    rng = np.random.default_rng(505)

    # 5a. Continuous effective length across L = 195..210 (strictly monotone increasing, no jump at L=201!)
    ls = np.arange(195, 211, dtype=np.float64)
    eff_vec = effective_lengths_array(ls, frag_mean=200.0, frag_sd=80.0)
    eff_scalar = np.array([effective_length(float(x), frag_mean=200.0, frag_sd=80.0) for x in ls])
    assert np.allclose(eff_vec, eff_scalar, rtol=1e-10, atol=1e-10)
    diffs = np.diff(eff_vec)
    assert np.all(diffs > 0.0), f"Non-monotone effective_length across 195..210: {eff_vec}"
    # Specifically check L=200 -> L=201 is smooth (< 1 bp step), NEVER jumping from 100 down to 1!
    idx_200 = int(np.where(ls == 200.0)[0][0])
    assert eff_vec[idx_200] > 30.0
    assert 0.0 < (eff_vec[idx_200 + 1] - eff_vec[idx_200]) < 1.0

    # 5b. C EM convergence & condition-preserving isoform PSI (no cross-condition shrinkage to 0.5)
    assert _fast_c.get_fast_lib() is not None
    shared_exon = _rand_dna(rng, 900)
    alt_ex1 = _rand_dna(rng, 250)
    alt_ex2 = _rand_dna(rng, 250)
    iso_chr = "ACGT" * 50 + shared_exon + "TGCA" * 40 + alt_ex1 + "CGAT" * 40 + alt_ex2 + "ACGT" * 50
    fa_iso = tmp_path / "iso.fa"
    fa_iso.write_text(f">chr_iso\n{iso_chr}\n", encoding="utf-8")
    s_sh = 201
    e_sh = s_sh + 899
    s_a1 = e_sh + 161
    e_a1 = s_a1 + 249
    s_a2 = e_a1 + 161
    e_a2 = s_a2 + 249
    gff_iso = tmp_path / "iso.gff3"
    gff_iso.write_text(
        "##gff-version 3\n"
        f"chr_iso\tsrc\tgene\t{s_sh}\t{e_a2}\t.\t+\t.\tID=G_ISO;Name=ISOGENE;biotype=protein_coding\n"
        f"chr_iso\tsrc\tmRNA\t{s_sh}\t{e_a1}\t.\t+\t.\tID=TX1;Parent=G_ISO\n"
        f"chr_iso\tsrc\texon\t{s_sh}\t{e_sh}\t.\t+\t.\tParent=TX1\n"
        f"chr_iso\tsrc\texon\t{s_a1}\t{e_a1}\t.\t+\t.\tParent=TX1\n"
        f"chr_iso\tsrc\tmRNA\t{s_sh}\t{e_a2}\t.\t+\t.\tID=TX2;Parent=G_ISO\n"
        f"chr_iso\tsrc\texon\t{s_sh}\t{e_sh}\t.\t+\t.\tParent=TX2\n"
        f"chr_iso\tsrc\texon\t{s_a2}\t{e_a2}\t.\t+\t.\tParent=TX2\n",
        encoding="utf-8",
    )
    cat_iso = build_catalog([AssemblySpec("p", fa_iso, gff_iso)], "eukaryotic", "p", tmp_path / "cat_iso", decoys="none")
    tx1_t = next(t for t in cat_iso.gene_targets if t.transcript_id == "TX1")
    tx2_t = next(t for t in cat_iso.gene_targets if t.transcript_id == "TX2")
    kern_iso = MappyKernel(threads=1)
    kern_iso.ensure_index(cat_iso.write_fasta(tmp_path / "iso_t.fna"), tmp_path / "iso_idx")

    qual = "I" * 100
    accs_iso: dict[str, RunAccumulator] = {}
    for cond_name, psi1_true in (("control", 0.20), ("treated", 0.80)):
        for rep in range(2):
            rid = f"{cond_name}_{rep}"
            r_obj = Run(rid, rid, cond_name, "SE", "RNA-Seq", 2000, (FastqFile("mem", 400_000),))
            acc = RunAccumulator(run=r_obj, decoy_ids=set())
            reads_b = []
            for t_obj, n_r in ((tx1_t, int(2000 * psi1_true)), (tx2_t, int(2000 * (1.0 - psi1_true)))):
                for _ in range(n_r):
                    pos = int(rng.integers(0, t_obj.length - 100))
                    reads_b.append((t_obj.seq[pos : pos + 100], qual))
            acc.add(kern_iso.map_batch(reads_b, None, acc.calibrator))
            accs_iso[rid] = acc

    tbl_iso, _ = quantify_cohort(
        accs_iso, cat_iso, {}, {}, {k: infer_strandedness(a, cat_iso) for k, a in accs_iso.items()},
        two_way=True, em_iters=100, include_decoys=False,
    )
    tx_ab = transcript_level_table(tbl_iso, cat_iso).to_pandas()
    psi_ctrl = float(tx_ab[(tx_ab["condition"] == "control") & (tx_ab["target_id"] == tx1_t.target_id)]["isoform_fraction_psi"].mean())
    psi_trt = float(tx_ab[(tx_ab["condition"] == "treated") & (tx_ab["target_id"] == tx1_t.target_id)]["isoform_fraction_psi"].mean())
    assert abs(psi_ctrl - 0.20) < 0.06
    assert abs(psi_trt - 0.80) < 0.06

    # 5c. Cook's outlier filtering enabled by default + strict BH denominator + se_source labeling
    samples_c = [f"C{i}" for i in range(4)] + [f"T{i}" for i in range(4)]
    meta_c = pd.DataFrame({"condition": ["control"] * 4 + ["treated"] * 4}, index=samples_c)
    gnames = [f"G{i:03d}" for i in range(60)]
    mat_c = rng.poisson(120, size=(8, 60)).astype(float)
    # Single-sample extreme outlier in G000 (1 replicate = 25,000, all other 7 replicates = ~100)
    mat_c[4, 0] = 25_000.0
    # Low-depth gene G001 (total = 6 < min_expressed_reads=20)
    mat_c[:, 1] = np.array([1, 1, 1, 0, 1, 1, 1, 0], dtype=float)
    counts_c = pd.DataFrame(mat_c, index=samples_c, columns=gnames)
    avar_c = pd.DataFrame(0.0, index=samples_c, columns=gnames)

    res_raw, disp_c, sf_c = run_pydeseq2(counts_c, meta_c, ["condition", "treated", "control"], "~condition")
    assert pd.isna(res_raw.loc["G000", "pvalue"])  # Masked by cooks_filter=True!

    de_c = de_with_uncertainty(
        counts_c, avar_c, meta_c, ["condition", "treated", "control"], "~condition", min_expressed_reads=20.0,
    ).set_index("group_id")
    assert de_c.loc["G000", "status"] == "cooks_outlier"
    assert pd.isna(de_c.loc["G000", "padj"])
    assert de_c.loc["G001", "status"] == "low_depth"
    assert pd.isna(de_c.loc["G001", "padj"])  # Never rescued with unadjusted BH denominator!
    assert (de_c.loc[de_c["status"].isin(["DE", "non_DE"]), "se_source"] == "pydeseq2").all()

    zoomed_c = counts_c * 2.0
    ds_c = pd.Series(0.5, index=samples_c)
    de_refit = refit_genes_with_depth_offsets(
        de_c.reset_index(), counts_c, meta_c, ["condition", "treated", "control"],
        ["G002"], zoomed_c, ds_c, avar_c, design="~condition", disp=disp_c, sf=sf_c,
    ).set_index("group_id")
    assert de_refit.loc["G002", "se_source"] == "nb_glm_wald_ridge"
    assert de_refit.loc["G003", "se_source"] == "pydeseq2"
    assert pd.isna(de_refit.loc["G001", "padj"])

    # 5d. Zoom EM conditioning: shared reads with a high-expression non-zoomed paralog do NOT drift onto zoomed gene
    para_shared = _rand_dna(rng, 700)
    para_u = _rand_dna(rng, 300)
    zoom_u = _rand_dna(rng, 300)
    pz_chr = "ACGT" * 40 + para_shared + para_u + "TGCA" * 60 + para_shared + zoom_u + "ACGT" * 40
    fa_pz = tmp_path / "pz.fa"
    fa_pz.write_text(f">chr_pz\n{pz_chr}\n", encoding="utf-8")
    gff_pz = tmp_path / "pz.gff3"
    s_p = 161
    e_p = s_p + 999
    s_z = e_p + 241
    e_z = s_z + 999
    gff_pz.write_text(
        "##gff-version 3\n"
        f"chr_pz\tsrc\tgene\t{s_p}\t{e_p}\t.\t+\t.\tID=G_PARA;biotype=protein_coding\n"
        f"chr_pz\tsrc\tCDS\t{s_p}\t{e_p}\t.\t+\t0\tID=cds_p;Parent=G_PARA\n"
        f"chr_pz\tsrc\tgene\t{s_z}\t{e_z}\t.\t+\t.\tID=G_ZOOM;biotype=protein_coding\n"
        f"chr_pz\tsrc\tCDS\t{s_z}\t{e_z}\t.\t+\t0\tID=cds_z;Parent=G_ZOOM\n",
        encoding="utf-8",
    )
    cat_pz = build_catalog([AssemblySpec("p", fa_pz, gff_pz)], "prokaryotic", "p", tmp_path / "cat_pz", decoys="none")
    t_para = next(t for t in cat_pz.gene_targets if t.gene_id == "G_PARA")
    t_zoom = next(t for t in cat_pz.gene_targets if t.gene_id == "G_ZOOM")

    # Zoom accumulator (2x global depth -> ds = 1/3): G_PARA unique reads absent (filtered out by target k-mer filter!),
    # 140 shared {G_PARA, G_ZOOM} reads + 40 G_ZOOM-unique reads
    r_pz = Run("r_pz", "s_pz", "treated", "SE", "RNA-Seq", 1000, (FastqFile("mem", 300_000),))
    zacc = RunAccumulator(run=r_pz, decoy_ids=set())
    zacc.unique_counts[t_zoom.target_id] = [40.0, 0.0]
    eq_tids = tuple(sorted((t_para.target_id, t_zoom.target_id)))
    zacc.eq_classes[(eq_tids, (True, True), (0.0, 0.0))] = 140
    zacc.n_reads = 180
    zacc.n_mapped = 180

    # Unanchored EM wrongly dumps almost all 140 shared reads onto G_ZOOM (~180); anchored EM keeps G_ZOOM near true ~43!
    ztbl_anchored, _ = quantify_cohort(
        {"r_pz": zacc},
        cat_pz,
        {},
        {},
        {"r_pz": 1.0},
        two_way=True,
        em_iters=80,
        include_decoys=False,
        global_eff_by_run={"r_pz": {t_para.target_id: 1000.0, t_zoom.target_id: 20.0}},
        zoom_target_ids={t_zoom.target_id},
        run_depth_scale={"r_pz": 1.0 / 3.0},
    )
    df_za = ztbl_anchored.to_pandas().set_index("target_id")
    eff_zoom_anchored = float(df_za.loc[t_zoom.target_id, "effective_count"])
    assert 39.0 <= eff_zoom_anchored <= 48.0


# ---------------------------------------------------------------------------
# 6. Stop-Label Precedence, Regime Pruning, Logan Labels & Biological Sample Holdout
# ---------------------------------------------------------------------------

def test_stop_label_precedence_regime_pruning_logan_labels_and_biological_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify stop precedence (100% != early-stop), FAST_EUK_KERNELS check, Logan labels, and 4v4 bio holdout."""
    # 6a. 100%-streamed run is NEVER labeled converged_tech_var_below_bio_var
    sheet_small = tmp_path / "small.tsv"
    c1 = (TEST_DATA / "ctrl1.fastq.gz").resolve()
    c2 = (TEST_DATA / "ctrl2.fastq.gz").resolve()
    t1 = (TEST_DATA / "trt1.fastq.gz").resolve()
    t2 = (TEST_DATA / "trt2.fastq.gz").resolve()
    sheet_small.write_text(
        f"sample_id\tcondition\trun_or_url\nc1\tcontrol\t{c1}\nc2\tcontrol\t{c2}\nt1\ttreated\t{t1}\nt2\ttreated\t{t2}\n",
        encoding="utf-8",
    )
    meta_full = run_expressionloop_galaxy(
        manifest_path=sheet_small,
        ref_fasta=TEST_DATA / "ref_primary.fa",
        ref_gtf=TEST_DATA / "ref_primary.gtf",
        contrast="condition:treated:control",
        source_mode="local_bytes",
        logan_mode="off",
        max_byte_fraction=1.0,
        kernel_names=["mappy"],
        n_tournament_reads=500,
        out_de=tmp_path / "de_full.tsv",
        out_report=tmp_path / "rep_full.html",
        state_dir=tmp_path / "st_full",
        threads=2,
    )
    assert meta_full["loop_summary"]["pct_archive_streamed"] >= 99.5
    assert meta_full["loop_summary"]["stop_reason"] in ("archive_exhausted", "converged_at_exhaustion")
    assert meta_full["loop_summary"]["stop_reason"] != "converged_tech_var_below_bio_var"
    assert meta_full["holdout_kind"] == "technical_split"
    assert "regime_decision" in meta_full and isinstance(meta_full["regime_decision"], dict)

    # 6b. Binding budget cap before depth floor -> budget_cap_reached + warning banner + DE table stop_reason/converged
    big_fq_dir = tmp_path / "big_cap"
    big_fq_dir.mkdir()
    cat_ref = build_catalog(
        [AssemblySpec("p", TEST_DATA / "ref_primary.fa", TEST_DATA / "ref_primary.gtf")],
        "eukaryotic",
        "p",
        tmp_path / "cat_ref",
    )
    rng = np.random.default_rng(606)
    qual = "I" * 100
    cap_rows = ["sample_id\tcondition\trun_or_url"]
    for cond_lbl, mult_g0 in (("control", 1), ("treated", 4)):
        for ri in range(2):
            sname = f"{cond_lbl[:1]}{ri + 1}"
            fqp = big_fq_dir / f"{sname}.fastq"
            recs = []
            for r_idx in range(8_000):
                tgt = cat_ref.gene_targets[0] if (r_idx % 12 < mult_g0) else cat_ref.gene_targets[r_idx % len(cat_ref.gene_targets)]
                pos = int(rng.integers(0, tgt.length - 100))
                recs.append(f"@{sname}_{r_idx}\n{tgt.seq[pos : pos + 100]}\n+\n{qual}\n")
            fqp.write_text("".join(recs), encoding="utf-8")
            cap_rows.append(f"{sname}\t{cond_lbl}\t{fqp}")
    cap_sheet = tmp_path / "cap_sheet.tsv"
    cap_sheet.write_text("\n".join(cap_rows) + "\n", encoding="utf-8")

    rep_cap_html = tmp_path / "rep_cap.html"
    de_cap_tsv = tmp_path / "de_cap.tsv"
    meta_cap = run_expressionloop_galaxy(
        manifest_path=cap_sheet,
        ref_fasta=TEST_DATA / "ref_primary.fa",
        ref_gtf=TEST_DATA / "ref_primary.gtf",
        contrast="condition:treated:control",
        source_mode="local_bytes",
        logan_mode="off",
        max_byte_fraction=0.20,
        min_mapped_per_sample=50_000,  # Unreachable at 20% cap -> forces unconverged budget_cap_reached!
        enable_zoom=False,
        kernel_names=["mappy"],
        n_tournament_reads=400,
        out_de=de_cap_tsv,
        out_report=rep_cap_html,
        state_dir=tmp_path / "st_cap",
        threads=2,
    )
    assert meta_cap["loop_summary"]["stop_reason"] == "budget_cap_reached"
    assert meta_cap["loop_summary"]["converged"] is False
    de_cap_df = pd.read_csv(de_cap_tsv, sep="\t")
    assert (de_cap_df["stop_reason"] == "budget_cap_reached").all()
    assert (~de_cap_df["converged"]).all()
    cap_html_txt = rep_cap_html.read_text(encoding="utf-8")
    assert "Reading Budget Cap Notice" in cap_html_txt
    assert "sieve" not in cap_html_txt.lower()

    # 6c. regime.py FAST_EUK_KERNELS check: mappy is NOT pruned when salmon & piscem are absent from PATH
    import focaloop.panexpr.kernels as kern_mod

    big_euk_fa = tmp_path / "big_euk.fa"
    big_euk_fa.write_text(">chr1\n" + ("ACGT" * 2500) + "\n", encoding="utf-8")
    big_euk_gtf = tmp_path / "big_euk.gtf"
    gtf_26k = [
        f'chr1\tsrc\texon\t1\t200\t.\t+\t.\tgene_id "G{i}"; transcript_id "T{i}";\n'
        f'chr1\tsrc\texon\t301\t500\t.\t+\t.\tgene_id "G{i}"; transcript_id "T{i}";\n'
        for i in range(25_100)
    ]
    big_euk_gtf.write_text("".join(gtf_26k), encoding="utf-8")
    monkeypatch.setattr(kern_mod, "tool_path", lambda k: None if k in ("salmon", "piscem") else f"/usr/bin/{k}")
    dec_no_salmon = classify(
        [AssemblyInput("p", big_euk_fa, big_euk_gtf)],
        ["ACGT" * 25 for _ in range(50)],
        None,
        kernels=["mappy", "minimap2", "salmon", "piscem"],
        use_island_pc_router=False,
    )
    assert "mappy" in dec_no_salmon.candidates
    assert "mappy" not in dec_no_salmon.excluded

    # 6d. Logan detect_antisense_genes with CDS & gene features + honest "100% of Logan unitigs streamed"
    cds_as_gff = tmp_path / "cds_antisense.gff3"
    cds_as_gff.write_text(
        "##gff-version 3\n"
        "chr1\tRefSeq\tgene\t100\t600\t.\t+\t.\tID=gene:b0001\n"
        "chr1\tRefSeq\tCDS\t100\t600\t.\t+\t0\tID=cds1;Parent=gene:b0001\n"
        "chr1\tRefSeq\tgene\t550\t1050\t.\t-\t.\tID=gene:b0002\n"
        "chr1\tRefSeq\tCDS\t550\t1050\t.\t-\t0\tID=cds2;Parent=gene:b0002\n"
        "chr1\tRefSeq\tgene\t2000\t2400\t.\t+\t.\tID=gene:g_only_plus\n"
        "chr1\tRefSeq\tgene\t2350\t2800\t.\t-\t.\tID=gene:g_only_minus\n",
        encoding="utf-8",
    )
    as_found = detect_antisense_genes(cds_as_gff)
    assert {"b0001", "b0002", "g_only_plus", "g_only_minus"}.issubset(as_found)

    unitig_dir = tmp_path / "unitigs"
    unitig_dir.mkdir()
    local_u: dict[str, Path] = {}
    runs_l = []
    meta_l = []
    for cond_l, ka_g0 in (("control", 3.0), ("treated", 18.0)):
        for idx_l in range(2):
            rid_l = f"SRR8800{len(runs_l) + 1:02d}"
            up = unitig_dir / f"{rid_l}.unitigs.fa"
            u_lines = []
            for gi, gt in enumerate(cat_ref.gene_targets):
                ka = ka_g0 if gi == 0 else 6.0
                u_lines.append(f">{gi} ka:f:{ka}\n{gt.seq[:220]}\n")
            up.write_text("".join(u_lines), encoding="utf-8")
            local_u[rid_l] = up
            runs_l.append(
                Run(
                    rid_l, rid_l, cond_l, "SE", "RNA-Seq", 5000, (FastqFile("mem", 500_000),),
                    extra={"_ena_meta": {"kmers_per_frag": 70.0, "fastq_bytes": 500_000, "layout": "SE"}},
                )
            )
            meta_l.append({"run_id": rid_l, "sample": rid_l, "condition": cond_l})

    logan_out = run_logan_expression_cohort(
        catalog=cat_ref,
        manifest=StudyManifest("sl", "al", runs_l),
        sample_meta_df=pd.DataFrame(meta_l),
        contrast_list=["condition", "treated", "control"],
        design="~condition",
        gtf_path=TEST_DATA / "ref_primary.gtf",
        work_dir=tmp_path / "w_logan",
        pan_state_dir=tmp_path / "ps_logan",
        threads=2,
        local_unitig_map=local_u,
    )
    assert logan_out["pct_unitigs_streamed"] == 100.0
    assert logan_out["pct_archive"] == 100.0
    assert "100% of Logan unitigs streamed" in logan_out["unitig_stream_label"]
    assert all(r["pct_streamed"] == 100.0 for r in logan_out["per_sample_rows"])

    from focaloop.reports import render_panexpr_report
    from focaloop.runners_expression import _format_de_table

    logan_html = tmp_path / "logan_honest.html"
    logan_ls = {
        "source_mode": "logan_unitigs",
        "strand_mode": "unstranded (Logan k=31 unitigs)",
        "winner": logan_out["aligner"],
        "iterations": 1,
        "stop_reason": f"LOGAN_UNITIGS_COMPLETE ({logan_out['wire_reduction_x']:.1f}x wire reduction)",
        "converged": True,
        "floors_met": True,
        "total_archive_bytes": logan_out["total_archive_bytes"],
        "bytes_streamed_total": logan_out["logan_wire_bytes"],
        "pct_archive_streamed": logan_out["pct_archive"],
        "wire_reduction_x": logan_out["wire_reduction_x"],
        "wall_seconds": logan_out["wall_seconds"],
        "assembly_prior": {"p": 1.0},
        "telemetry": [],
        "zoom": {"n_antisense_genes": logan_out["n_antisense_genes"], "n_zoom_candidates": logan_out["n_zoom_candidates"]},
    }
    render_panexpr_report(
        logan_html,
        contrast_str="condition: treated vs control",
        winner=logan_out["aligner"],
        scoreboard=[],
        per_sample_rows=logan_out["per_sample_rows"],
        catalog_summary={"primary_assembly": "p", "n_targets": len(cat_ref), "n_groups": len(cat_ref.groups)},
        loop_summary=logan_ls,
        de_df=_format_de_table(logan_out["de_raw"], {}, stop_reason=logan_ls["stop_reason"], converged=True),
    )
    _postprocess_panexpr_report_html(logan_html, logan_ls)
    logan_html_txt = logan_html.read_text(encoding="utf-8")
    assert "100% of Logan unitigs streamed" in logan_html_txt
    assert "% skipped)" not in logan_html_txt
    assert "sieve" not in logan_html_txt.lower()

    # 6e. Default 100% sample retention on 4v4, warning fallback when <6/arm, and 6v6 biological holdout
    sheet_4v4 = tmp_path / "cohort_4v4.tsv"
    rows_4v4 = ["sample_id\tcondition\trun_or_url"]
    for i, fp in enumerate([c1, c2, c1, c2], 1):
        rows_4v4.append(f"ctrl_{i}\tcontrol\t{fp}")
    for i, fp in enumerate([t1, t2, t1, t2], 1):
        rows_4v4.append(f"trt_{i}\ttreated\t{fp}")
    sheet_4v4.write_text("\n".join(rows_4v4) + "\n", encoding="utf-8")

    st_4v4 = tmp_path / "st_4v4"
    meta_4v4 = run_expressionloop_galaxy(
        manifest_path=sheet_4v4,
        ref_fasta=TEST_DATA / "ref_primary.fa",
        ref_gtf=TEST_DATA / "ref_primary.gtf",
        contrast="condition:treated:control",
        source_mode="local_bytes",
        logan_mode="off",
        max_byte_fraction=1.0,
        kernel_names=["mappy"],
        n_tournament_reads=500,
        out_de=tmp_path / "de_4v4.tsv",
        out_report=tmp_path / "rep_4v4.html",
        state_dir=st_4v4,
        threads=2,
    )
    assert meta_4v4["holdout_kind"] == "technical_split"
    assert len(meta_4v4["loop_summary"]["discovery_samples"]) == 8
    assert meta_4v4["loop_summary"]["holdout_samples"] == []
    assert "tool_versions" in meta_4v4 and "annotation_source" in meta_4v4

    with pytest.warns(UserWarning, match="fewer than 6"):
        meta_4v4_warn = run_expressionloop_galaxy(
            manifest_path=sheet_4v4,
            ref_fasta=TEST_DATA / "ref_primary.fa",
            ref_gtf=TEST_DATA / "ref_primary.gtf",
            contrast="condition:treated:control",
            source_mode="local_bytes",
            logan_mode="off",
            max_byte_fraction=1.0,
            enable_bio_holdout=True,
            kernel_names=["mappy"],
            n_tournament_reads=500,
            out_de=tmp_path / "de_4v4_w.tsv",
            out_report=tmp_path / "rep_4v4_w.html",
            state_dir=tmp_path / "st_4v4_w",
            threads=2,
        )
    assert meta_4v4_warn["holdout_kind"] == "technical_split"
    assert len(meta_4v4_warn["loop_summary"]["discovery_samples"]) == 8

    sheet_6v6 = tmp_path / "cohort_6v6.tsv"
    rows_6v6 = ["sample_id\tcondition\trun_or_url"]
    for i, fp in enumerate([c1, c2, c1, c2, c1, c2], 1):
        rows_6v6.append(f"ctrl_{i}\tcontrol\t{fp}")
    for i, fp in enumerate([t1, t2, t1, t2, t1, t2], 1):
        rows_6v6.append(f"trt_{i}\ttreated\t{fp}")
    sheet_6v6.write_text("\n".join(rows_6v6) + "\n", encoding="utf-8")

    st_6v6 = tmp_path / "st_6v6"
    rep_6v6 = tmp_path / "rep_6v6.html"
    meta_6v6 = run_expressionloop_galaxy(
        manifest_path=sheet_6v6,
        ref_fasta=TEST_DATA / "ref_primary.fa",
        ref_gtf=TEST_DATA / "ref_primary.gtf",
        contrast="condition:treated:control",
        source_mode="local_bytes",
        logan_mode="off",
        max_byte_fraction=1.0,
        enable_bio_holdout=True,
        kernel_names=["mappy"],
        n_tournament_reads=500,
        out_de=tmp_path / "de_6v6.tsv",
        out_report=rep_6v6,
        state_dir=st_6v6,
        threads=2,
    )
    assert meta_6v6["holdout_kind"] == "biological_sample"
    assert meta_6v6["holdout_saved"] is True
    disc_s = set(meta_6v6["loop_summary"]["discovery_samples"])
    hold_s = set(meta_6v6["loop_summary"]["holdout_samples"])
    assert len(disc_s) == 8
    assert len(hold_s) == 4
    assert disc_s.isdisjoint(hold_s)
    rep_6v6_html = rep_6v6.read_text(encoding="utf-8")
    assert "Biological Holdout Partition Active" in rep_6v6_html
    for hs_id in hold_s:
        assert hs_id in rep_6v6_html

    tc_disc_s = set(pq.read_table(st_6v6 / "panexpr_state" / "target_counts.parquet", columns=["sample"]).column("sample").to_pylist())
    tc_hold_s = set(pq.read_table(st_6v6 / "panexpr_state" / "target_counts_holdout.parquet", columns=["sample"]).column("sample").to_pylist())
    assert tc_disc_s == disc_s
    assert tc_hold_s == hold_s


# ---------------------------------------------------------------------------
# 7. Central Claim Test: Adaptive Early-Stop vs Forced 100% Full-Data NB Cohort
# ---------------------------------------------------------------------------

def test_central_claim_adaptive_early_stop_concordance_and_null_fdr(tmp_path: Path) -> None:
    """Paired adaptive early-stop vs forced 100% run on a 150-gene, >=0.5M-read NB RNA-seq cohort.

    Verifies:
      - Adaptive early stop reads < 85% of the archive (stop_reason == converged_tech_var_below_bio_var),
      - Forced full-data run streams 100% of the archive,
      - log2FC Pearson r >= 0.98 between adaptive and full-depth runs,
      - DE gene set Jaccard >= 0.85 between adaptive and full-depth runs,
      - Empirical null FDR <= 0.10 on the 120 true-null genes!
    """
    rng = np.random.default_rng(20260501)
    n_genes = 150
    n_true_de = 30
    read_len = 100
    reads_per_sample = 90_000  # 6 samples x 90,000 = 540,000 (>= 0.5M) total cohort reads
    nb_disp = 0.035

    # Build 150-gene spliced eukaryotic reference (2 exons x 600 bp = 1,200 bp cDNA + 300 bp intron per gene)
    fa_chunks = []
    gtf_lines = []
    gene_spliced_seqs: list[str] = []
    gene_names: list[str] = []
    for gi in range(n_genes):
        gid = f"GENE_{gi:03d}"
        gene_names.append(gid)
        flank5 = _rand_dna(rng, 250)
        ex1 = _rand_dna(rng, 600)
        intron = "GT" + _rand_dna(rng, 296) + "AG"
        ex2 = _rand_dna(rng, 600)
        flank3 = _rand_dna(rng, 250)
        contig_seq = flank5 + ex1 + intron + ex2 + flank3
        fa_chunks.append(f">{gid}_chr\n{contig_seq}\n")
        gtf_lines.append(
            f'{gid}_chr\tsim\texon\t251\t850\t.\t+\t.\tgene_id "{gid}"; transcript_id "{gid}.t1"; gene_name "{gid}";\n'
            f'{gid}_chr\tsim\texon\t1151\t1750\t.\t+\t.\tgene_id "{gid}"; transcript_id "{gid}.t1"; gene_name "{gid}";\n'
        )
        gene_spliced_seqs.append(ex1 + ex2)

    ref_fa = tmp_path / "sim150.fa"
    ref_gtf = tmp_path / "sim150.gtf"
    ref_fa.write_text("".join(fa_chunks), encoding="utf-8")
    ref_gtf.write_text("".join(gtf_lines), encoding="utf-8")

    # Ground-truth fold changes: 30 true DEGs (|log2FC| in [1.3, 2.5], balanced up/down) + 120 true nulls (log2FC = 0)
    true_lfc = np.zeros(n_genes, dtype=np.float64)
    mags = rng.uniform(1.3, 2.5, size=n_true_de)
    signs = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n_true_de)])
    true_lfc[:n_true_de] = mags * signs
    true_null_genes = set(gene_names[n_true_de:])

    # Baseline expression weights across all 150 genes (moderate-to-high expression so NB counts are well-powered)
    base_weights = rng.lognormal(mean=0.0, sigma=0.35, size=n_genes)
    ctrl_rates = base_weights.copy()
    trt_rates = base_weights * np.power(2.0, true_lfc)

    # Simulate 3v3 biological replicates from Negative Binomial (Gamma-Poisson mixture) and shuffle read order per file
    fq_dir = tmp_path / "sim_fastqs"
    fq_dir.mkdir()
    qual_line = "I" * read_len
    manifest_rows = ["sample_id\tcondition\trun_or_url"]
    shape_k = 1.0 / nb_disp

    for cond_name, rate_vec in (("control", ctrl_rates), ("treated", trt_rates)):
        prob_vec = rate_vec / rate_vec.sum()
        for rep_idx in range(1, 4):
            sid = f"{cond_name}_{rep_idx}"
            mu_vec = reads_per_sample * prob_vec
            # Gamma-Poisson NB draw per gene, then normalize/multinomial to exact library size reads_per_sample
            gamma_rates = rng.gamma(shape=shape_k, scale=mu_vec / shape_k)
            lib_probs = gamma_rates / gamma_rates.sum()
            gene_counts = rng.multinomial(reads_per_sample, lib_probs)

            # Generate all reads and shuffle randomly so file byte prefixes are genuine random subsamples
            read_gene_idx = np.repeat(np.arange(n_genes, dtype=np.int32), gene_counts)
            rng.shuffle(read_gene_idx)
            starts = rng.integers(0, 1200 - read_len + 1, size=reads_per_sample)

            fq_path = fq_dir / f"{sid}.fastq"
            with open(fq_path, "w", encoding="utf-8") as fh:
                chunks_out: list[str] = []
                for r_i, (g_i, st_i) in enumerate(zip(read_gene_idx.tolist(), starts.tolist())):
                    rseq = gene_spliced_seqs[g_i][st_i : st_i + read_len]
                    chunks_out.append(f"@{sid}_r{r_i}\n{rseq}\n+\n{qual_line}\n")
                    if len(chunks_out) >= 8192:
                        fh.write("".join(chunks_out))
                        chunks_out.clear()
                if chunks_out:
                    fh.write("".join(chunks_out))
            manifest_rows.append(f"{sid}\t{cond_name}\t{fq_path}")

    manifest_sim = tmp_path / "manifest_sim150.tsv"
    manifest_sim.write_text("\n".join(manifest_rows) + "\n", encoding="utf-8")

    # Run A: Adaptive early-stop ExpressionLoop (min_mapped_per_sample=25,000 -> ~167 reads/gene floor)
    de_adapt_p = tmp_path / "de_adapt.tsv"
    meta_adapt = run_expressionloop_galaxy(
        manifest_path=manifest_sim,
        ref_fasta=ref_fa,
        ref_gtf=ref_gtf,
        contrast="condition:treated:control",
        organism_mode="eukaryotic",
        source_mode="local_bytes",
        logan_mode="off",
        max_byte_fraction=1.0,
        v_tech_target=0.25,
        delta_lfc_stop=0.06,
        min_mapped_per_sample=25_000,
        enable_zoom=True,
        kernel_names=["mappy"],
        n_tournament_reads=2_000,
        out_de=de_adapt_p,
        out_report=tmp_path / "rep_adapt.html",
        state_dir=tmp_path / "st_adapt",
        threads=4,
    )

    # Run B: Forced 100% full-data baseline (delta_lfc_stop=0.0, v_tech_target=0.0 disables early stopping)
    de_full_p = tmp_path / "de_full100.tsv"
    meta_full100 = run_expressionloop_galaxy(
        manifest_path=manifest_sim,
        ref_fasta=ref_fa,
        ref_gtf=ref_gtf,
        contrast="condition:treated:control",
        organism_mode="eukaryotic",
        source_mode="local_bytes",
        logan_mode="off",
        max_byte_fraction=1.0,
        v_tech_target=0.0,
        delta_lfc_stop=0.0,
        min_mapped_per_sample=reads_per_sample,
        enable_zoom=False,
        kernel_names=["mappy"],
        n_tournament_reads=2_000,
        out_de=de_full_p,
        out_report=tmp_path / "rep_full100.html",
        state_dir=tmp_path / "st_full100",
        threads=4,
    )

    pct_adapt = float(meta_adapt["loop_summary"]["pct_archive_streamed"])
    pct_full = float(meta_full100["loop_summary"]["pct_archive_streamed"])
    assert pct_adapt < 85.0, f"Expected adaptive early stop < 85% bytes read, got {pct_adapt:.2f}%"
    assert meta_adapt["loop_summary"]["stop_reason"] == "converged_tech_var_below_bio_var"
    assert pct_full >= 99.5
    assert meta_full100["loop_summary"]["stop_reason"] == "archive_exhausted"

    df_a = pd.read_csv(de_adapt_p, sep="\t").set_index("gene_id")
    df_f = pd.read_csv(de_full_p, sep="\t").set_index("gene_id")
    common = df_a.index.intersection(df_f.index)
    assert len(common) == n_genes

    lfc_a = df_a.loc[common, "log2FoldChange"].to_numpy(dtype=np.float64)
    lfc_f = df_f.loc[common, "log2FoldChange"].to_numpy(dtype=np.float64)
    valid_lfc = np.isfinite(lfc_a) & np.isfinite(lfc_f)
    pearson_r = float(np.corrcoef(lfc_a[valid_lfc], lfc_f[valid_lfc])[0, 1])
    assert pearson_r >= 0.98, f"Expected log2FC Pearson r >= 0.98, got {pearson_r:.4f}"

    deg_a = set(df_a.index[df_a["padj"].fillna(1.0) < 0.05])
    deg_f = set(df_f.index[df_f["padj"].fillna(1.0) < 0.05])
    assert len(deg_f) >= 25
    jaccard = len(deg_a & deg_f) / float(len(deg_a | deg_f))
    assert jaccard >= 0.85, f"Expected DE Jaccard >= 0.85, got {jaccard:.4f} (|A|={len(deg_a)}, |F|={len(deg_f)})"

    false_discoveries_a = deg_a & true_null_genes
    emp_fdr_a = len(false_discoveries_a) / float(max(1, len(deg_a)))
    assert emp_fdr_a <= 0.10, f"Expected empirical null FDR <= 0.10, got {emp_fdr_a:.4f} ({false_discoveries_a})"

    # Matched-byte naive prefix vs adaptive + wrapper 12% default preset (a12)
    de_a12_p = tmp_path / "de_a12.tsv"
    rep_a12_p = tmp_path / "rep_a12.html"
    meta_a12 = run_expressionloop_galaxy(
        manifest_path=manifest_sim,
        ref_fasta=ref_fa,
        ref_gtf=ref_gtf,
        contrast="condition:treated:control",
        organism_mode="eukaryotic",
        source_mode="local_bytes",
        logan_mode="off",
        max_byte_fraction=0.12,
        v_tech_target=0.25,
        delta_lfc_stop=0.05,
        enable_zoom=True,
        kernel_names=["mappy"],
        n_tournament_reads=2_000,
        out_de=de_a12_p,
        out_report=rep_a12_p,
        state_dir=tmp_path / "st_a12",
        threads=4,
    )
    assert float(meta_a12["loop_summary"]["pct_archive_streamed"]) <= 13.5
    df_a12 = pd.read_csv(de_a12_p, sep="\t").set_index("gene_id")
    deg_a12 = set(df_a12.index[df_a12["padj"].fillna(1.0) < 0.05])
    assert len(deg_a12 & (set(gene_names[:n_true_de]))) >= 15

    # Exact matched-byte naive prefix baseline at adaptive total streamed fraction (zoom off)
    adapt_total_frac = min(
        1.0,
        float(meta_adapt["loop_summary"]["bytes_streamed_total"])
        / float(max(1, meta_adapt["loop_summary"]["total_archive_bytes"])),
    )
    de_naive_p = tmp_path / "de_matched_naive.tsv"
    meta_naive = run_expressionloop_galaxy(
        manifest_path=manifest_sim,
        ref_fasta=ref_fa,
        ref_gtf=ref_gtf,
        contrast="condition:treated:control",
        organism_mode="eukaryotic",
        source_mode="local_bytes",
        logan_mode="off",
        max_byte_fraction=adapt_total_frac,
        v_tech_target=0.0,
        delta_lfc_stop=0.0,
        min_mapped_per_sample=reads_per_sample,
        enable_zoom=False,
        kernel_names=["mappy"],
        n_tournament_reads=2_000,
        out_de=de_naive_p,
        out_report=tmp_path / "rep_naive.html",
        state_dir=tmp_path / "st_naive",
        threads=4,
    )
    naive_bytes = int(meta_naive["loop_summary"]["bytes_streamed_total"])
    adapt_bytes = int(meta_adapt["loop_summary"]["bytes_streamed_total"])
    assert abs(naive_bytes - adapt_bytes) / float(max(1, adapt_bytes)) <= 0.05


def test_r2_ws2_gff3_veupathdb_yeast_pydeseq04_struct_absence_zoom_and_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Round-2 catalog GFF3/VEuPathDB/prokaryotic/RBH, PyDESeq2 0.4.12, zoom, and structural_absence fixes."""
    import pyarrow as pa
    from focaloop import galaxy_runners
    from focaloop.ops import run_query
    from focaloop.panexpr.catalog import build_prokaryotic_targets, build_spliced_transcripts
    from focaloop.panexpr.solver import refit_genes_with_depth_offsets, run_pydeseq2
    from focaloop.panexpr.zoom import select_zoom_targets
    from focaloop.reports import render_panexpr_report
    from focaloop.runners_expression import (
        _detect_organism_mode as _expr_detect_org,
        _format_de_table,
        _postprocess_panexpr_report_html,
    )

    rng = np.random.default_rng(20261201)
    sep = ";"

    # 1. PyDESeq2 0.4.12 shim: dispersions in varm['dispersions'] (absent from var) and size_factors in obsm
    import pydeseq2.dds as dds_mod
    import pydeseq2.ds as ds_mod

    class _StubDDS0412:
        def __init__(self, counts, metadata, design_factors=None, continuous_factors=None, refit_cooks=True, quiet=True, n_cpus=1):
            self._counts = counts
            self.obs = metadata.rename(columns=lambda c: c.replace("_", "-")).copy()
            for col in (design_factors or []):
                rc = col.replace("_", "-")
                if rc in self.obs.columns:
                    self.obs[rc] = self.obs[rc].astype(str).str.replace("_", "-", regex=False)
            self.obs_names = counts.index
            self.var_names = counts.columns
            self.var = pd.DataFrame(index=counts.columns)
            self.varm = {"dispersions": np.full(len(counts.columns), 0.08, dtype=np.float64)}
            self.obsm = {"size_factors": np.ones(len(counts.index), dtype=np.float64)}

        def deseq2(self):
            return None

    class _StubStats0412:
        def __init__(self, dds, contrast, alpha=0.05, cooks_filter=True, independent_filter=True, quiet=True, n_cpus=1):
            assert contrast[0] in dds.obs.columns
            vals = set(dds.obs[contrast[0]].astype(str))
            assert contrast[1] in vals and contrast[2] in vals
            self.results_df = pd.DataFrame(
                {
                    "baseMean": np.full(len(dds.var_names), 100.0),
                    "log2FoldChange": np.full(len(dds.var_names), 1.5),
                    "lfcSE": np.full(len(dds.var_names), 0.25),
                    "stat": np.full(len(dds.var_names), 6.0),
                    "pvalue": np.full(len(dds.var_names), 1e-6),
                    "padj": np.full(len(dds.var_names), 1e-5),
                },
                index=dds.var_names,
            )

        def summary(self):
            return None

    monkeypatch.setattr(dds_mod, "DeseqDataSet", _StubDDS0412)
    monkeypatch.setattr(ds_mod, "DeseqStats", _StubStats0412)
    cnt_04 = pd.DataFrame(
        {"g1": [50, 55, 200, 210], "g2": [80, 75, 82, 79]},
        index=["s1", "s2", "s3", "s4"],
    )
    meta_04 = pd.DataFrame(
        {"sample_group": ["time_0", "time_0", "time_1", "time_1"], "age": [20.0, 25.0, 22.0, 24.0]},
        index=["s1", "s2", "s3", "s4"],
    )
    res_04, disp_04, sf_04 = run_pydeseq2(cnt_04, meta_04, ["sample_group", "time_1", "time_0"], design="~sample_group + age")
    monkeypatch.undo()
    assert list(disp_04.index) == ["g1", "g2"]
    assert np.allclose(disp_04.to_numpy(), 0.08)
    assert len(res_04) == 2 and len(sf_04) == 4

    # 2. NCBI RefSeq eukaryotic GFF3 (chr22 SEPTIN5 + lnc_RNA WASH7P): 1 target per mRNA, 0 twin split
    chr22_seq = _rand_dna(rng, 4_000)
    fa_rs = tmp_path / "chr22.fa"
    gff_rs = tmp_path / "chr22.gff3"
    fa_rs.write_text(f">NC_000022.11\n{chr22_seq}\n", encoding="utf-8")
    gff_rs_lines = [
        "##gff-version 3",
        f"NC_000022.11\tBestRefSeq\tgene\t101\t1200\t.\t+\t.\tID=gene-SEPTIN5{sep}Name=SEPTIN5{sep}gene=SEPTIN5{sep}gene_biotype=protein_coding",
        f"NC_000022.11\tBestRefSeq\tmRNA\t101\t1200\t.\t+\t.\tID=rna-NM_002688.6{sep}Parent=gene-SEPTIN5{sep}Name=NM_002688.6{sep}gene=SEPTIN5{sep}transcript_id=NM_002688.6",
        f"NC_000022.11\tBestRefSeq\texon\t101\t500\t.\t+\t.\tID=exon-NM_002688.6-1{sep}Parent=rna-NM_002688.6{sep}gene=SEPTIN5{sep}transcript_id=NM_002688.6",
        f"NC_000022.11\tBestRefSeq\texon\t801\t1200\t.\t+\t.\tID=exon-NM_002688.6-2{sep}Parent=rna-NM_002688.6{sep}gene=SEPTIN5{sep}transcript_id=NM_002688.6",
        f"NC_000022.11\tBestRefSeq\tCDS\t151\t500\t.\t+\t0\tID=cds-NP_002679.2{sep}Parent=rna-NM_002688.6{sep}gene=SEPTIN5{sep}protein_id=NP_002679.2",
        f"NC_000022.11\tBestRefSeq\tCDS\t801\t1100\t.\t+\t0\tID=cds-NP_002679.2{sep}Parent=rna-NM_002688.6{sep}gene=SEPTIN5{sep}protein_id=NP_002679.2",
        f"NC_000022.11\tBestRefSeq\tgene\t2001\t3200\t.\t-\t.\tID=gene-WASH7P{sep}Name=WASH7P{sep}gene=WASH7P{sep}gene_biotype=lncRNA",
        f"NC_000022.11\tBestRefSeq\tlnc_RNA\t2001\t3200\t.\t-\t.\tID=rna-NR_024540.1{sep}Parent=gene-WASH7P{sep}Name=NR_024540.1{sep}gene=WASH7P{sep}transcript_id=NR_024540.1",
        f"NC_000022.11\tBestRefSeq\texon\t2001\t2400\t.\t-\t.\tID=exon-NR_024540.1-1{sep}Parent=rna-NR_024540.1{sep}transcript_id=NR_024540.1",
        f"NC_000022.11\tBestRefSeq\texon\t2801\t3200\t.\t-\t.\tID=exon-NR_024540.1-2{sep}Parent=rna-NR_024540.1{sep}transcript_id=NR_024540.1",
    ]
    gff_rs.write_text("\n".join(gff_rs_lines) + "\n", encoding="utf-8")
    rs_tgts = build_spliced_transcripts(AssemblySpec("grch38", fa_rs, gff_rs))
    assert len(rs_tgts) == 2
    by_sym = {t.symbol: t for t in rs_tgts}
    assert set(by_sym) == {"SEPTIN5", "WASH7P"}
    assert by_sym["SEPTIN5"].transcript_id == "NM_002688.6"
    assert by_sym["SEPTIN5"].biotype == "protein_coding"
    assert by_sym["SEPTIN5"].length == 800
    assert by_sym["WASH7P"].gene_id == "gene-WASH7P"
    assert by_sym["WASH7P"].biotype == "lncRNA"

    # 3. VEuPathDB ncRNA_gene -> rRNA / tRNA / snoRNA + protein_coding_gene exclusion in gene_level_tables
    veu_fa = tmp_path / "pf3d7.fa"
    veu_gff = tmp_path / "pf3d7.gff3"
    veu_fa.write_text(f">Pf3D7_05\n{_rand_dna(rng, 5_000)}\n", encoding="utf-8")
    veu_lines = [
        "##gff-version 3",
        f"Pf3D7_05\tVEuPathDB\tprotein_coding_gene\t101\t1000\t.\t+\t.\tID=PF3D7_0500100{sep}Name=AMA1",
        f"Pf3D7_05\tVEuPathDB\tmRNA\t101\t1000\t.\t+\t.\tID=PF3D7_0500100.1{sep}Parent=PF3D7_0500100",
        f"Pf3D7_05\tVEuPathDB\texon\t101\t1000\t.\t+\t.\tID=ex_ama1{sep}Parent=PF3D7_0500100.1",
        f"Pf3D7_05\tVEuPathDB\tCDS\t101\t1000\t.\t+\t0\tID=cds_ama1{sep}Parent=PF3D7_0500100.1",
        f"Pf3D7_05\tVEuPathDB\tncRNA_gene\t1501\t2500\t.\t+\t.\tID=PF3D7_0532000{sep}Name=18S",
        f"Pf3D7_05\tVEuPathDB\trRNA\t1501\t2500\t.\t+\t.\tID=PF3D7_0532000.1{sep}Parent=PF3D7_0532000",
        f"Pf3D7_05\tVEuPathDB\texon\t1501\t2500\t.\t+\t.\tID=ex_rrna{sep}Parent=PF3D7_0532000.1",
        f"Pf3D7_05\tVEuPathDB\tncRNA_gene\t2801\t2900\t.\t+\t.\tID=PF3D7_0532100",
        f"Pf3D7_05\tVEuPathDB\ttRNA\t2801\t2900\t.\t+\t.\tID=PF3D7_0532100.1{sep}Parent=PF3D7_0532100",
        f"Pf3D7_05\tVEuPathDB\texon\t2801\t2900\t.\t+\t.\tID=ex_trna{sep}Parent=PF3D7_0532100.1",
        f"Pf3D7_05\tVEuPathDB\tncRNA_gene\t3201\t3400\t.\t+\t.\tID=PF3D7_0532200",
        f"Pf3D7_05\tVEuPathDB\tsnoRNA\t3201\t3400\t.\t+\t.\tID=PF3D7_0532200.1{sep}Parent=PF3D7_0532200",
        f"Pf3D7_05\tVEuPathDB\texon\t3201\t3400\t.\t+\t.\tID=ex_sno{sep}Parent=PF3D7_0532200.1",
    ]
    veu_gff.write_text("\n".join(veu_lines) + "\n", encoding="utf-8")
    cat_veu = build_catalog([AssemblySpec("pf", veu_fa, veu_gff)], "eukaryotic", "pf", tmp_path / "cat_veu", decoys="none")
    bt_by_gid = {t.gene_id: t.biotype for t in cat_veu.gene_targets}
    assert bt_by_gid["PF3D7_0500100"] == "protein_coding"
    assert bt_by_gid["PF3D7_0532000"] == "rRNA"
    assert bt_by_gid["PF3D7_0532100"] == "tRNA"
    assert bt_by_gid["PF3D7_0532200"] == "snoRNA"
    assert cat_veu.group_symbols()["OG_PF3D7_0500100"] == "AMA1"
    veu_rows = [
        {
            "run_id": "r1", "sample": "s1", "condition": "c", "target_id": t.target_id,
            "assembly_id": "pf", "gene_id": t.gene_id, "group_id": t.group_id, "symbol": t.symbol,
            "biotype": t.biotype, "length_bp": t.length, "unique_sense": 50.0, "unique_antisense": 0.0,
            "effective_count": 50.0, "assignment_variance": 0.0, "group_assignment_variance": 0.0,
            "wgs_dna_reads": 0.0, "dna_present_prob": 1.0,
        }
        for t in cat_veu.gene_targets
    ]
    from focaloop.panexpr.state import TARGET_COUNTS_SCHEMA

    gl_veu = gene_level_tables(pa.Table.from_pylist(veu_rows, schema=TARGET_COUNTS_SCHEMA), cat_veu)
    assert list(gl_veu["counts"].columns) == ["OG_PF3D7_0500100"]

    # 4. Prokaryotic builder: distant insA copies (400 kb apart) split cleanly + circular origin-wrapping CDS
    prok_ctg = _rand_dna(rng, 450_000)
    prok_fa = tmp_path / "prok_450k.fa"
    prok_gff = tmp_path / "prok_450k.gff3"
    prok_fa.write_text(f">chr_circ\n{prok_ctg}\n", encoding="utf-8")
    prok_gff.write_text(
        "##gff-version 3\n"
        f"chr_circ\tRefSeq\tCDS\t1001\t1900\t.\t+\t0\tID=cds_ins1{sep}Name=insA\n"
        f"chr_circ\tRefSeq\tCDS\t410001\t410900\t.\t+\t0\tID=cds_ins2{sep}Name=insA\n"
        f"chr_circ\tRefSeq\tCDS\t449601\t450300\t.\t+\t0\tID=cds_dnaA{sep}locus_tag=b0001{sep}Name=dnaA\n",
        encoding="utf-8",
    )
    prok_tgts = build_prokaryotic_targets(AssemblySpec("ecoli", prok_fa, prok_gff))
    assert len(prok_tgts) == 3
    assert all(t.length <= 1_000 for t in prok_tgts)
    dna_a = next(t for t in prok_tgts if t.gene_id == "b0001")
    assert dna_a.length == 700
    assert dna_a.seq == prok_ctg[449_600:450_000] + prok_ctg[:300]

    # 5. RBH min_ident=0.85 + reciprocal coverage >=0.70 rejects 81% paralog while linking 90% true ortholog
    rbh_p1 = _rand_dna(rng, 1_000)
    rbh_p2 = _rand_dna(rng, 1_000)
    rbh_b1_true = _mutate_dna(rng, rbh_p1, identity=0.90)
    rbh_b2_para81 = _mutate_dna(rng, rbh_p2, identity=0.81)

    def _spec_two(lbl: str, g_list: list[tuple[str, str]]) -> AssemblySpec:
        fp = tmp_path / f"rbh_{lbl}.fa"
        gp = tmp_path / f"rbh_{lbl}.gff3"
        seq_parts = []
        glines = ["##gff-version 3"]
        off_p = 1
        for gid_i, s_i in g_list:
            pad = "ACGT" * 40
            seq_parts.append(pad + s_i)
            st_i = off_p + len(pad)
            en_i = st_i + len(s_i) - 1
            glines.append(f"{lbl}_c\ts\tgene\t{st_i}\t{en_i}\t.\t+\t.\tID={gid_i}")
            glines.append(f"{lbl}_c\ts\tCDS\t{st_i}\t{en_i}\t.\t+\t0\tID=cds_{gid_i}{sep}Parent={gid_i}")
            off_p = en_i + 1
        fp.write_text(f">{lbl}_c\n{''.join(seq_parts)}\n", encoding="utf-8")
        gp.write_text("\n".join(glines) + "\n", encoding="utf-8")
        return AssemblySpec(lbl, fp, gp)

    cat_rbh = build_catalog(
        [
            _spec_two("A", [("g_orth", rbh_p1), ("g_unclaimed", rbh_p2)]),
            _spec_two("B", [("b_orth90", rbh_b1_true), ("b_para81", rbh_b2_para81)]),
        ],
        "prokaryotic",
        "A",
        tmp_path / "cat_rbh",
        decoys="none",
    )
    assert {t.assembly_id for t in cat_rbh.groups["OG_g_orth"]} == {"A", "B"}
    assert {t.assembly_id for t in cat_rbh.groups["OG_g_unclaimed"]} == {"A"}

    # 6. S. cerevisiae sacCer3-like 4.5% spliced CDS GTF -> eukaryotic in BOTH runners, E. coli 0% -> prokaryotic
    yeast_gtf = tmp_path / "saccer_4p5.gtf"
    ecoli_gtf = tmp_path / "ecoli_0p0.gtf"
    y_lines = []
    e_lines = []
    for gi in range(200):
        q = '"'
        e_lines.append(f"chr1\tsrc\texon\t{gi * 1000 + 1}\t{gi * 1000 + 600}\t.\t+\t.\tgene_id {q}E{gi}{q}{sep} transcript_id {q}ET{gi}{q}{sep}\n")
        e_lines.append(f"chr1\tsrc\tCDS\t{gi * 1000 + 1}\t{gi * 1000 + 600}\t.\t+\t0\tgene_id {q}E{gi}{q}{sep} transcript_id {q}ET{gi}{q}{sep}\n")
        if gi < 9:
            y_lines.append(f"chr1\tsrc\tCDS\t{gi * 1000 + 1}\t{gi * 1000 + 250}\t.\t+\t0\tgene_id {q}Y{gi}{q}{sep} transcript_id {q}YT{gi}{q}{sep}\n")
            y_lines.append(f"chr1\tsrc\tCDS\t{gi * 1000 + 450}\t{gi * 1000 + 800}\t.\t+\t0\tgene_id {q}Y{gi}{q}{sep} transcript_id {q}YT{gi}{q}{sep}\n")
        else:
            y_lines.append(f"chr1\tsrc\tCDS\t{gi * 1000 + 1}\t{gi * 1000 + 700}\t.\t+\t0\tgene_id {q}Y{gi}{q}{sep} transcript_id {q}YT{gi}{q}{sep}\n")
    yeast_gtf.write_text("".join(y_lines), encoding="utf-8")
    ecoli_gtf.write_text("".join(e_lines), encoding="utf-8")
    assert _expr_detect_org(yeast_gtf, "auto") == "eukaryotic"
    assert galaxy_runners._detect_organism_mode(yeast_gtf, "auto") == "eukaryotic"
    assert _expr_detect_org(ecoli_gtf, "auto") == "prokaryotic"
    assert galaxy_runners._detect_organism_mode(ecoli_gtf, "auto") == "prokaryotic"

    # 7. 2-strain catalog when ALL samples are Strain A: induced Strain-A accessory gene is called DE (not structural_absence)
    #    and primary DE agrees 100% with run_query
    core_a = [_rand_dna(rng, 900) for _ in range(18)]
    core_b = [_mutate_dna(rng, s, identity=0.97) for s in core_a]
    acc_a_ind = _rand_dna(rng, 900)
    acc_b_only = _rand_dna(rng, 900)
    sp_a = _spec_two("A", [(f"g_{i:02d}", core_a[i]) for i in range(18)] + [("g_ind_A", acc_a_ind)])
    sp_b = _spec_two("B", [(f"gb_{i:02d}", core_b[i]) for i in range(18)] + [("gb_only", acc_b_only)])
    fq_2s_dir = tmp_path / "fq_2s"
    fq_2s_dir.mkdir()
    qual_2s = "I" * 100
    mf_2s_rows = ["sample_id\tcondition\trun_or_url"]
    for cond_2s, n_ind in (("control", 0), ("treated", 260)):
        for r_i in range(1, 4):
            sid_2s = f"sa_{cond_2s}_{r_i}"
            fqp_2s = fq_2s_dir / f"{sid_2s}.fastq"
            recs_2s = []
            for gi, cseq in enumerate(core_a):
                n_r = 90 + (gi % 5) * 4 + r_i * 2
                for k_i in range(n_r):
                    pos_i = int(rng.integers(0, len(cseq) - 100))
                    recs_2s.append(f"@{sid_2s}_c{gi}_{k_i}\n{cseq[pos_i:pos_i + 100]}\n+\n{qual_2s}\n")
            for k_i in range(n_ind):
                pos_i = int(rng.integers(0, len(acc_a_ind) - 100))
                recs_2s.append(f"@{sid_2s}_ind_{k_i}\n{acc_a_ind[pos_i:pos_i + 100]}\n+\n{qual_2s}\n")
            rng.shuffle(recs_2s)
            fqp_2s.write_text("".join(recs_2s), encoding="utf-8")
            mf_2s_rows.append(f"{sid_2s}\t{cond_2s}\t{fqp_2s}")
    mf_2s = tmp_path / "mf_2s.tsv"
    mf_2s.write_text("\n".join(mf_2s_rows) + "\n", encoding="utf-8")
    st_2s = tmp_path / "st_2s"
    de_2s_p = tmp_path / "de_2s.tsv"
    run_expressionloop_galaxy(
        manifest_path=mf_2s,
        ref_fasta=sp_a.fasta,
        ref_gtf=sp_a.annotation,
        secondary_fasta=sp_b.fasta,
        secondary_gtf=sp_b.annotation,
        primary_label="A",
        secondary_label="B",
        contrast="condition:treated:control",
        organism_mode="prokaryotic",
        source_mode="local_bytes",
        logan_mode="off",
        max_byte_fraction=1.0,
        enable_zoom=False,
        kernel_names=["mappy"],
        n_tournament_reads=500,
        out_de=de_2s_p,
        out_report=tmp_path / "rep_2s.html",
        state_dir=st_2s,
        threads=2,
    )
    df_2s = pd.read_csv(de_2s_p, sep="\t").set_index("gene_id")
    assert df_2s.loc["g_ind_A", "status"] == "DE"
    assert float(df_2s.loc["g_ind_A", "padj"]) < 0.01
    assert df_2s.loc["gb_only", "status"] == "structural_absence"

    q_2s_p = tmp_path / "q_2s.tsv"
    run_query(st_2s, "condition:treated:control", "human", q_2s_p, tmp_path / "v_2s.json")
    df_q2s = pd.read_csv(q_2s_p, sep="\t").set_index("gene_id")
    assert df_q2s.loc["g_ind_A", "status"] == "DE"
    assert df_q2s.loc["gb_only", "status"] == "structural_absence"
    assert "se_source" in df_q2s.columns and "present_in_all_strains" in df_q2s.columns

    # 8. select_zoom_targets & refit_genes_with_depth_offsets preserve cooks_outlier & structural_absence,
    #    and converged_at_budget_cap marks converged=False in DE TSV + emits HTML banner
    de_pre_z = pd.DataFrame(
        {
            "iteration": [2, 2, 2, 2],
            "group_id": ["G_COOK", "G_SABS", "G_BORD", "G_NORM"],
            "gene_id": ["G_COOK", "G_SABS", "G_BORD", "G_NORM"],
            "symbol": ["G_COOK", "G_SABS", "G_BORD", "G_NORM"],
            "dna_present_prob": [1.0, 1.0, 1.0, 1.0],
            "streamed_reads": [25.0, 10.0, 20.0, 300.0],
            "base_mean": [12.0, 5.0, 10.0, 150.0],
            "log2fc": [4.0, np.nan, 1.2, 0.05],
            "lfc_se_deseq2": [0.5, np.nan, 0.5, 0.1],
            "var_placement_ambiguity": [0.0, 0.0, 0.0, 0.0],
            "lfc_se_total": [0.5, np.nan, 0.5, 0.1],
            "ci95_low": [3.0, np.nan, 0.2, -0.15],
            "ci95_high": [5.0, np.nan, 2.2, 0.25],
            "pvalue": [np.nan, np.nan, 0.02, 0.80],
            "padj": [np.nan, np.nan, 0.06, 0.90],
            "tech_var_fraction": [0.2, np.nan, 0.3, 0.05],
            "demand_score": [0.0, 0.0, 1.0, 0.0],
            "se_source": ["pydeseq2", "", "pydeseq2", "pydeseq2"],
            "present_in_all_strains": [True, False, True, True],
            "status": ["cooks_outlier", "structural_absence", "non_DE", "non_DE"],
        }
    )
    z_tgts, _ = select_zoom_targets(de_pre_z)
    assert z_tgts == ["G_BORD"]
    s_idx_z = ["s1", "s2", "s3", "s4"]
    z_cnt = pd.DataFrame(
        {
            "G_COOK": [5, 5, 500, 5],
            "G_SABS": [0, 0, 80, 90],
            "G_BORD": [10, 12, 65, 70],
            "G_NORM": [150, 145, 152, 148],
        },
        index=s_idx_z,
        dtype=float,
    )
    z_meta = pd.DataFrame({"condition": ["control", "control", "treated", "treated"]}, index=s_idx_z)
    refit_df = refit_genes_with_depth_offsets(
        de_pre_z,
        z_cnt,
        z_meta,
        ["condition", "treated", "control"],
        ["G_COOK", "G_SABS", "G_BORD"],
        z_cnt,
        pd.Series(1.0, index=s_idx_z),
    ).set_index("group_id")
    assert refit_df.loc["G_COOK", "status"] == "cooks_outlier"
    assert pd.isna(refit_df.loc["G_COOK", "padj"])
    assert refit_df.loc["G_SABS", "status"] == "structural_absence"
    assert pd.isna(refit_df.loc["G_SABS", "padj"])
    assert refit_df.loc["G_BORD", "status"] in ("DE_after_zoom", "non_DE_after_zoom")

    cap_conv_html = tmp_path / "cap_conv.html"
    ls_cap_conv = {
        "source_mode": "http_range",
        "strand_mode": "reverse",
        "tournament_reads": 500,
        "tournament_seconds": 0.1,
        "winner": "mappy",
        "iterations": 3,
        "stop_reason": "converged_at_budget_cap",
        "converged": False,
        "floors_met": True,
        "total_archive_bytes": 1_000_000,
        "bytes_streamed_global": 120_000,
        "bytes_streamed_zoom": 0,
        "bytes_streamed_total": 120_000,
        "pct_archive_streamed": 12.0,
        "wall_seconds": 0.5,
        "assembly_prior": {"p": 1.0},
        "telemetry": [],
    }
    de_cap_conv = _format_de_table(de_pre_z, {}, stop_reason="converged_at_budget_cap", converged=False)
    assert (~de_cap_conv["converged"]).all()
    render_panexpr_report(
        cap_conv_html,
        contrast_str="condition: treated vs control",
        winner="mappy",
        scoreboard=[],
        per_sample_rows=[],
        catalog_summary={"primary_assembly": "p", "n_targets": 4, "n_groups": 4},
        loop_summary=ls_cap_conv,
        de_df=de_cap_conv,
    )
    _postprocess_panexpr_report_html(cap_conv_html, ls_cap_conv)
    assert "Reading Budget Cap Notice" in cap_conv_html.read_text(encoding="utf-8")


def test_r3_extra_ref_sv_zero_arm_logan_parity_utr_rbh_and_gffread_gtf(tmp_path: Path) -> None:
    """Verify Round-3 extra-reference DE, strain-specific zero-arm SV/deletion structural_absence, Logan+Query parity, UTR RBH, and gffread GTFs."""
    import json
    from focaloop.archive import pack_state
    from focaloop.ops import run_query
    from focaloop.panexpr.catalog import AssemblySpec, build_catalog, build_intergenic_decoys, build_prokaryotic_targets
    from focaloop.panexpr.logan_expr import run_logan_expression_cohort
    from focaloop.panexpr.manifest import FastqFile, Run, StudyManifest
    from focaloop.panexpr.reports import postprocess_panexpr_report_html
    from focaloop.reports import render_panexpr_report
    from focaloop.runners_expression import _init_empty_ledger, run_expressionloop_galaxy
    from focaloop.state import FocaloopStateStore

    rng = np.random.default_rng(20261203)

    def _write_prok_spec(prefix: str, lbl: str, genes_list: list[tuple[str, str]]) -> AssemblySpec:
        fp = tmp_path / f"{prefix}_{lbl}.fa"
        gp = tmp_path / f"{prefix}_{lbl}.gff3"
        parts = []
        lines_g = ["##gff-version 3"]
        cur_p = 1
        for gid_x, seq_x in genes_list:
            spacer = "ACGT" * 45
            parts.append(spacer + seq_x)
            s_i = cur_p + len(spacer)
            e_i = s_i + len(seq_x) - 1
            lines_g.append(f"{lbl}_ctg\tsrc\tgene\t{s_i}\t{e_i}\t.\t+\t.\tID={gid_x}")
            lines_g.append(f"{lbl}_ctg\tsrc\tCDS\t{s_i}\t{e_i}\t.\t+\t0\tID=cds_{gid_x};Parent={gid_x}")
            cur_p = e_i + 1
        parts.append("ACGT" * 45)
        fp.write_text(f">{lbl}_ctg\n{''.join(parts)}\n", encoding="utf-8")
        gp.write_text("\n".join(lines_g) + "\n", encoding="utf-8")
        return AssemblySpec(lbl, fp, gp)

    # 1. Host (98% reads) + co-infecting pathogen at ~1.3% reads (p0 induced 8x, p1 repressed to 0)
    #    + prophage induced 0.3% -> 15% + resident AMR plasmid (repA constitutive, tetA 0 -> 220)
    #    + completely absent plasmid in control (blaNDM, sul1: 0 in control, 180 in treated)
    host_genes = [(f"host_{i:02d}", _rand_dna(rng, 800)) for i in range(25)]
    path_genes = [(f"path_{i}", _rand_dna(rng, 800)) for i in range(6)]
    phage_genes = [(f"phage_{i}", _rand_dna(rng, 800)) for i in range(4)]
    res_plasmid_genes = [("repA", _rand_dna(rng, 800)), ("tetA", _rand_dna(rng, 800))]
    abs_plasmid_genes = [("blaNDM", _rand_dna(rng, 800)), ("sul1", _rand_dna(rng, 800))]

    sp_host = _write_prok_spec("dual", "host", host_genes)
    sp_path = _write_prok_spec("dual", "pathogen", path_genes)
    sp_phage = _write_prok_spec("dual", "prophage", phage_genes)
    sp_res_pl = _write_prok_spec("dual", "res_plasmid", res_plasmid_genes)
    sp_abs_pl = _write_prok_spec("dual", "abs_plasmid", abs_plasmid_genes)

    fq_dual_dir = tmp_path / "fq_dual"
    fq_dual_dir.mkdir()
    qual100 = "I" * 100
    mf_dual_rows = ["sample_id\tcondition\trun_or_url"]
    for cond_d in ("control", "treated"):
        for r_idx in range(1, 4):
            sid_d = f"dual_{cond_d}_{r_idx}"
            fqp_d = fq_dual_dir / f"{sid_d}.fastq"
            recs_d: list[str] = []

            def _emit(tag: str, seq_src: str, n_cnt: int) -> None:
                for k_c in range(n_cnt):
                    st_p = int(rng.integers(0, len(seq_src) - 100))
                    recs_d.append(f"@{sid_d}_{tag}_{k_c}\n{seq_src[st_p : st_p + 100]}\n+\n{qual100}\n")

            # ~10,000 host reads/sample so pathogen (~130 reads) is ~1.3% of library
            for g_nm, g_sq in host_genes:
                _emit(g_nm, g_sq, int(rng.poisson(400)))
            # Co-infecting pathogen (~1.3% of reads): path_0 induced 8x, path_1 repressed to 0, path_2..5 basal ~22 reads
            for idx_p, (g_nm, g_sq) in enumerate(path_genes):
                if idx_p == 0:
                    n_p = int(rng.poisson(180 if cond_d == "treated" else 22))
                elif idx_p == 1:
                    n_p = 0 if cond_d == "treated" else int(rng.poisson(95))
                else:
                    n_p = int(rng.poisson(22))
                _emit(g_nm, g_sq, n_p)
            # Prophage: leaky basal ~9 reads/gene in control (~0.35% total) -> ~450 reads/gene in treated (~15% total)
            for g_nm, g_sq in phage_genes:
                _emit(g_nm, g_sq, int(rng.poisson(450 if cond_d == "treated" else 9)))
            # Resident plasmid: repA constitutive ~35 reads in both arms, tetA 0 -> 220
            _emit("repA", res_plasmid_genes[0][1], int(rng.poisson(35)))
            _emit("tetA", res_plasmid_genes[1][1], int(rng.poisson(220)) if cond_d == "treated" else 0)
            # Absent plasmid in control: 0 reads on ALL genes in control, 180 reads in treated
            if cond_d == "treated":
                for g_nm, g_sq in abs_plasmid_genes:
                    _emit(g_nm, g_sq, int(rng.poisson(180)))

            rng.shuffle(recs_d)
            fqp_d.write_text("".join(recs_d), encoding="utf-8")
            mf_dual_rows.append(f"{sid_d}\t{cond_d}\t{fqp_d}")

    mf_dual = tmp_path / "mf_dual.tsv"
    mf_dual.write_text("\n".join(mf_dual_rows) + "\n", encoding="utf-8")
    de_dual_p = tmp_path / "de_dual.tsv"
    run_expressionloop_galaxy(
        manifest_path=mf_dual,
        ref_fasta=sp_host.fasta,
        ref_gtf=sp_host.annotation,
        secondary_fasta=sp_path.fasta,
        secondary_gtf=sp_path.annotation,
        primary_label="host",
        secondary_label="pathogen",
        extra_references=[
            {"fasta": str(sp_phage.fasta), "gtf": str(sp_phage.annotation), "label": "prophage"},
            {"fasta": str(sp_res_pl.fasta), "gtf": str(sp_res_pl.annotation), "label": "res_plasmid"},
            {"fasta": str(sp_abs_pl.fasta), "gtf": str(sp_abs_pl.annotation), "label": "abs_plasmid"},
        ],
        contrast="condition:treated:control",
        organism_mode="prokaryotic",
        source_mode="local_bytes",
        logan_mode="off",
        max_byte_fraction=1.0,
        enable_zoom=False,
        kernel_names=["mappy"],
        n_tournament_reads=500,
        out_de=de_dual_p,
        out_report=tmp_path / "rep_dual.html",
        state_dir=tmp_path / "st_dual",
        threads=2,
    )
    df_dual = pd.read_csv(de_dual_p, sep="\t").set_index("gene_id")
    assert df_dual.loc["path_0", "status"] == "DE" and float(df_dual.loc["path_0", "padj"]) < 1e-4
    assert df_dual.loc["path_1", "status"] == "DE" and float(df_dual.loc["path_1", "padj"]) < 1e-4
    for gi_ph in range(4):
        assert df_dual.loc[f"phage_{gi_ph}", "status"] == "DE"
    assert df_dual.loc["tetA", "status"] == "DE" and float(df_dual.loc["tetA", "padj"]) < 1e-4
    assert df_dual.loc["repA", "status"] == "non_DE"
    assert df_dual.loc["blaNDM", "status"] == "structural_absence" and pd.isna(df_dual.loc["blaNDM", "padj"])
    assert df_dual.loc["sul1", "status"] == "structural_absence" and pd.isna(df_dual.loc["sul1", "padj"])

    # 2. Cross-strain zero-arm unlinked genes + SV fusion cross-mapping + isogenic 0%-SNP deletion + Logan/Query parity
    sv_cores_a = [_rand_dna(rng, 1000) for _ in range(16)]
    sv_cores_b = [_mutate_dna(rng, s, identity=0.97) for s in sv_cores_a]
    seq_aonly = _rand_dna(rng, 1000)
    seq_full_ref = _rand_dna(rng, 1000)
    seq_trunc_b = _mutate_dna(rng, seq_full_ref[:400], identity=0.96)
    # SV fusion: Strain A has split genes F1 (900 bp) and F2 (900 bp) while Strain B carries a 900-bp fusion chimera
    # (450 bp from F1 + 450 bp from F2, <70% coverage of either F1 or F2 -> unlinked!) plus 8 B-specific genes
    seq_f1 = _rand_dna(rng, 900)
    seq_f2 = _rand_dna(rng, 900)
    seq_b_fusion = seq_f1[:450] + seq_f2[450:]
    b_extras = [(f"b_acc_{j}", _rand_dna(rng, 900)) for j in range(8)]

    sp_sv_a = _write_prok_spec(
        "sv",
        "StrainA",
        [(f"coreA_{i:02d}", sv_cores_a[i]) for i in range(16)]
        + [("AONLY", seq_aonly), ("FULL_ORF", seq_full_ref), ("F1", seq_f1), ("F2", seq_f2)],
    )
    sp_sv_b = _write_prok_spec(
        "sv",
        "StrainB",
        [(f"coreB_{i:02d}", sv_cores_b[i]) for i in range(16)]
        + [("TRUNC_ORF", seq_trunc_b), ("B_FUSION", seq_b_fusion)]
        + b_extras,
    )

    fq_sv_dir = tmp_path / "fq_sv"
    fq_sv_dir.mkdir()
    unitig_dir = tmp_path / "logan_u"
    unitig_dir.mkdir()
    local_u_map: dict[str, Path] = {}
    logan_runs: list[Run] = []
    mf_sv_rows = ["sample_id\tcondition\trun_or_url"]

    a_all_seqs = sv_cores_a + [seq_aonly, seq_full_ref, seq_f1, seq_f2]
    b_all_seqs = sv_cores_b + [seq_trunc_b, seq_b_fusion] + [sq for _, sq in b_extras]

    for cond_sv, seq_pool in (("strainA", a_all_seqs), ("strainB", b_all_seqs)):
        for rep_k in range(1, 4):
            sid_sv = f"{cond_sv}_{rep_k}"
            acc_sv = f"SRR770{1 if cond_sv == 'strainA' else 2}0{rep_k}"
            fqp_sv = fq_sv_dir / f"{sid_sv}.fastq"
            recs_sv: list[str] = []
            u_lines: list[str] = []
            for s_idx, g_sq in enumerate(seq_pool):
                n_r = int(rng.poisson(180))
                for r_i in range(n_r):
                    st_i = int(rng.integers(0, len(g_sq) - 100))
                    recs_sv.append(f"@{sid_sv}_{s_idx}_{r_i}\n{g_sq[st_i : st_i + 100]}\n+\n{qual100}\n")
                ka_val = max(2.0, float(n_r) * 70.0 / max(1, len(g_sq) - 30))
                u_lines.append(f">{s_idx} ka:f:{ka_val:.2f}\n{g_sq}\n")
            rng.shuffle(recs_sv)
            fqp_sv.write_text("".join(recs_sv), encoding="utf-8")
            mf_sv_rows.append(f"{sid_sv}\t{cond_sv}\t{fqp_sv}")
            upath = unitig_dir / f"{acc_sv}.unitigs.fa"
            upath.write_text("".join(u_lines), encoding="utf-8")
            local_u_map[acc_sv] = upath
            logan_runs.append(
                Run(
                    acc_sv,
                    sid_sv,
                    cond_sv,
                    "SE",
                    "RNA-Seq",
                    len(recs_sv),
                    (FastqFile(str(fqp_sv), fqp_sv.stat().st_size, local_path=str(fqp_sv)),),
                    extra={"_ena_meta": {"kmers_per_frag": 70.0, "fastq_bytes": fqp_sv.stat().st_size}},
                )
            )

    mf_sv = tmp_path / "mf_sv.tsv"
    mf_sv.write_text("\n".join(mf_sv_rows) + "\n", encoding="utf-8")
    de_sv_p = tmp_path / "de_sv.tsv"
    run_expressionloop_galaxy(
        manifest_path=mf_sv,
        ref_fasta=sp_sv_a.fasta,
        ref_gtf=sp_sv_a.annotation,
        secondary_fasta=sp_sv_b.fasta,
        secondary_gtf=sp_sv_b.annotation,
        primary_label="StrainA",
        secondary_label="StrainB",
        contrast="condition:strainB:strainA",
        organism_mode="prokaryotic",
        source_mode="local_bytes",
        logan_mode="off",
        max_byte_fraction=1.0,
        enable_zoom=False,
        kernel_names=["mappy"],
        n_tournament_reads=500,
        out_de=de_sv_p,
        out_report=tmp_path / "rep_sv.html",
        state_dir=tmp_path / "st_sv",
        threads=2,
    )
    df_sv = pd.read_csv(de_sv_p, sep="\t").set_index("gene_id")
    for sabs_gene in ("AONLY", "FULL_ORF", "TRUNC_ORF", "F1", "F2", "B_FUSION"):
        assert df_sv.loc[sabs_gene, "status"] == "structural_absence", f"{sabs_gene} -> {df_sv.loc[sabs_gene].to_dict()}"
        assert pd.isna(df_sv.loc[sabs_gene, "padj"])
    assert int((df_sv["status"] == "DE").sum()) == 0

    # Verify Logan primary DE AND warm Query on the Logan state bundle agree 100% on structural_absence!
    st_logan = tmp_path / "st_logan_sv"
    cat_sv = build_catalog([sp_sv_a, sp_sv_b], "prokaryotic", "StrainA", tmp_path / "cat_sv_logan", decoys="none")
    cat_sv.save(st_logan / "catalog")
    sm_logan = pd.DataFrame(
        [{"run_id": r.run_id, "sample": r.sample, "condition": r.condition} for r in logan_runs]
    )
    sm_logan.to_parquet(st_logan / "sample_metadata.parquet", index=False)
    logan_res = run_logan_expression_cohort(
        manifest=StudyManifest("sv_logan", "sv", logan_runs),
        catalog=cat_sv,
        gtf_path=sp_sv_a.annotation,
        sample_meta_df=sm_logan,
        contrast_list=["condition", "strainB", "strainA"],
        design="~condition",
        work_dir=tmp_path / "w_logan_sv",
        pan_state_dir=st_logan / "panexpr_state",
        threads=2,
        local_unitig_map=local_u_map,
    )
    de_logan = logan_res["de_raw"].set_index("gene_id")
    for sabs_gene in ("AONLY", "FULL_ORF", "TRUNC_ORF"):
        assert de_logan.loc[sabs_gene, "status"] == "structural_absence"

    fstore_lg = FocaloopStateStore(st_logan)
    _init_empty_ledger(fstore_lg, alpha_budget=0.05)
    (st_logan / "focaloop_state.json").write_text(
        json.dumps(
            {
                "engine": "panexpr",
                "blueprint_id": "panexpr",
                "primary_contrast": ["condition", "strainB", "strainA"],
                "design": "~condition",
                "organism_mode": "prokaryotic",
                "length_offsets": True,
                "holdout_kind": "non_inferential",
            }
        ),
        encoding="utf-8",
    )
    lg_arc = pack_state(st_logan, tmp_path / "logan_sv.tar.zst")
    q_lg_tsv = tmp_path / "q_lg.tsv"
    run_query(lg_arc, "condition:strainB:strainA", "human", q_lg_tsv, tmp_path / "v_lg.json")
    df_q_lg = pd.read_csv(q_lg_tsv, sep="\t").set_index("gene_id")
    for gid_chk in de_logan.index:
        assert df_q_lg.loc[gid_chk, "status"] == de_logan.loc[gid_chk, "status"]

    # Isogenic 0%-SNP single-gene deletion (StrainA = identical cores + ISO_DEL, StrainB = identical cores)
    iso_cores = [_rand_dna(rng, 850) for _ in range(12)]
    iso_del_seq = _rand_dna(rng, 850)
    sp_iso_a = _write_prok_spec("iso", "WT", [(f"ic_{i:02d}", iso_cores[i]) for i in range(12)] + [("ISO_DEL", iso_del_seq)])
    sp_iso_b = _write_prok_spec("iso", "KO", [(f"icb_{i:02d}", iso_cores[i]) for i in range(12)])
    fq_iso_dir = tmp_path / "fq_iso"
    fq_iso_dir.mkdir()
    mf_iso_rows = ["sample_id\tcondition\trun_or_url"]
    for cond_iso, pool_iso in (("wt", iso_cores + [iso_del_seq]), ("ko", iso_cores)):
        for r_k in range(1, 4):
            sid_iso = f"{cond_iso}_{r_k}"
            fqp_iso = fq_iso_dir / f"{sid_iso}.fastq"
            recs_iso = []
            for gi_x, sq_x in enumerate(pool_iso):
                for k_i in range(int(rng.poisson(150))):
                    st_x = int(rng.integers(0, len(sq_x) - 100))
                    recs_iso.append(f"@{sid_iso}_{gi_x}_{k_i}\n{sq_x[st_x : st_x + 100]}\n+\n{qual100}\n")
            rng.shuffle(recs_iso)
            fqp_iso.write_text("".join(recs_iso), encoding="utf-8")
            mf_iso_rows.append(f"{sid_iso}\t{cond_iso}\t{fqp_iso}")
    mf_iso = tmp_path / "mf_iso.tsv"
    mf_iso.write_text("\n".join(mf_iso_rows) + "\n", encoding="utf-8")
    de_iso_p = tmp_path / "de_iso.tsv"
    run_expressionloop_galaxy(
        manifest_path=mf_iso,
        ref_fasta=sp_iso_a.fasta,
        ref_gtf=sp_iso_a.annotation,
        secondary_fasta=sp_iso_b.fasta,
        secondary_gtf=sp_iso_b.annotation,
        primary_label="WT",
        secondary_label="KO",
        contrast="condition:ko:wt",
        organism_mode="prokaryotic",
        source_mode="local_bytes",
        logan_mode="off",
        max_byte_fraction=1.0,
        enable_zoom=False,
        kernel_names=["mappy"],
        n_tournament_reads=400,
        out_de=de_iso_p,
        out_report=tmp_path / "rep_iso.html",
        state_dir=tmp_path / "st_iso",
        threads=2,
    )
    df_iso = pd.read_csv(de_iso_p, sep="\t").set_index("gene_id")
    assert df_iso.loc["ISO_DEL", "status"] == "structural_absence"
    assert pd.isna(df_iso.loc["ISO_DEL", "padj"])

    # 3. UTR-asymmetric P. vivax-style spliced ortholog linking (2850 bp cDNA with UTRs vs 1140 bp CDS-only at 96% id)
    #    while rejecting a 180-bp shared-domain chimera between 1500-bp non-orthologous CDSs
    pvp_fa_parts: list[str] = []
    pvw_fa_parts: list[str] = []
    pvp_gff = ["##gff-version 3"]
    pvw_gff = ["##gff-version 3"]
    off_p01 = 1
    off_w1 = 1
    intron_seq = "GT" + _rand_dna(rng, 146) + "AG"

    for gi in range(10):
        utr5 = _rand_dna(rng, 900)
        cds_ex1 = _rand_dna(rng, 570)
        cds_ex2 = _rand_dna(rng, 570)
        utr3 = _rand_dna(rng, 810)
        w1_ex1 = _mutate_dna(rng, cds_ex1, identity=0.96)
        w1_ex2 = _mutate_dna(rng, cds_ex2, identity=0.96)

        pad_a = "ACGT" * 50
        loc_a = utr5 + cds_ex1 + intron_seq + cds_ex2 + utr3
        pvp_fa_parts.append(pad_a + loc_a)
        gs_a = off_p01 + len(pad_a)
        ex1_s, ex1_e = gs_a, gs_a + len(utr5) + len(cds_ex1) - 1
        cds1_s, cds1_e = gs_a + len(utr5), ex1_e
        ex2_s = ex1_e + len(intron_seq) + 1
        cds2_s, cds2_e = ex2_s, ex2_s + len(cds_ex2) - 1
        ex2_e = cds2_e + len(utr3)
        pvp_gff.extend([
            f"PvP01_01\tPlasmoDB\tgene\t{ex1_s}\t{ex2_e}\t.\t+\t.\tID=PVP01_{gi:02d}",
            f"PvP01_01\tPlasmoDB\tmRNA\t{ex1_s}\t{ex2_e}\t.\t+\t.\tID=PVP01_{gi:02d}.1;Parent=PVP01_{gi:02d}",
            f"PvP01_01\tPlasmoDB\texon\t{ex1_s}\t{ex1_e}\t.\t+\t.\tParent=PVP01_{gi:02d}.1",
            f"PvP01_01\tPlasmoDB\texon\t{ex2_s}\t{ex2_e}\t.\t+\t.\tParent=PVP01_{gi:02d}.1",
            f"PvP01_01\tPlasmoDB\tCDS\t{cds1_s}\t{cds1_e}\t.\t+\t0\tParent=PVP01_{gi:02d}.1",
            f"PvP01_01\tPlasmoDB\tCDS\t{cds2_s}\t{cds2_e}\t.\t+\t0\tParent=PVP01_{gi:02d}.1",
        ])
        off_p01 = ex2_e + 1

        pad_b = "TGCA" * 50
        loc_b = w1_ex1 + intron_seq + w1_ex2
        pvw_fa_parts.append(pad_b + loc_b)
        gs_b = off_w1 + len(pad_b)
        b_ex1_s, b_ex1_e = gs_b, gs_b + len(w1_ex1) - 1
        b_ex2_s = b_ex1_e + len(intron_seq) + 1
        b_ex2_e = b_ex2_s + len(w1_ex2) - 1
        pvw_gff.extend([
            f"PvW1_01\tPlasmoDB\tgene\t{b_ex1_s}\t{b_ex2_e}\t.\t+\t.\tID=PVW1_{gi:02d}",
            f"PvW1_01\tPlasmoDB\tmRNA\t{b_ex1_s}\t{b_ex2_e}\t.\t+\t.\tID=PVW1_{gi:02d}.1;Parent=PVW1_{gi:02d}",
            f"PvW1_01\tPlasmoDB\texon\t{b_ex1_s}\t{b_ex1_e}\t.\t+\t.\tParent=PVW1_{gi:02d}.1",
            f"PvW1_01\tPlasmoDB\texon\t{b_ex2_s}\t{b_ex2_e}\t.\t+\t.\tParent=PVW1_{gi:02d}.1",
            f"PvW1_01\tPlasmoDB\tCDS\t{b_ex1_s}\t{b_ex1_e}\t.\t+\t0\tParent=PVW1_{gi:02d}.1",
            f"PvW1_01\tPlasmoDB\tCDS\t{b_ex2_s}\t{b_ex2_e}\t.\t+\t0\tParent=PVW1_{gi:02d}.1",
        ])
        off_w1 = b_ex2_e + 1

    # Add a 180-bp shared-domain chimera between 1500-bp non-orthologous CDSs (MUST NOT link!)
    shared_dom = _rand_dna(rng, 180)
    chim_a = _rand_dna(rng, 660) + shared_dom + _rand_dna(rng, 660)
    chim_b = _rand_dna(rng, 660) + shared_dom + _rand_dna(rng, 660)
    pvp_fa_parts.append("ACGT" * 50 + chim_a)
    ca_s = off_p01 + 200
    ca_e = ca_s + len(chim_a) - 1
    pvp_gff.extend([
        f"PvP01_01\tPlasmoDB\tgene\t{ca_s}\t{ca_e}\t.\t+\t.\tID=PVP01_CHIM",
        f"PvP01_01\tPlasmoDB\tmRNA\t{ca_s}\t{ca_e}\t.\t+\t.\tID=PVP01_CHIM.1;Parent=PVP01_CHIM",
        f"PvP01_01\tPlasmoDB\texon\t{ca_s}\t{ca_e}\t.\t+\t.\tParent=PVP01_CHIM.1",
        f"PvP01_01\tPlasmoDB\tCDS\t{ca_s}\t{ca_e}\t.\t+\t0\tParent=PVP01_CHIM.1",
    ])
    pvw_fa_parts.append("TGCA" * 50 + chim_b)
    cb_s = off_w1 + 200
    cb_e = cb_s + len(chim_b) - 1
    pvw_gff.extend([
        f"PvW1_01\tPlasmoDB\tgene\t{cb_s}\t{cb_e}\t.\t+\t.\tID=PVW1_CHIM",
        f"PvW1_01\tPlasmoDB\tmRNA\t{cb_s}\t{cb_e}\t.\t+\t.\tID=PVW1_CHIM.1;Parent=PVW1_CHIM",
        f"PvW1_01\tPlasmoDB\texon\t{cb_s}\t{cb_e}\t.\t+\t.\tParent=PVW1_CHIM.1",
        f"PvW1_01\tPlasmoDB\tCDS\t{cb_s}\t{cb_e}\t.\t+\t0\tParent=PVW1_CHIM.1",
    ])

    pvp_fa_p = tmp_path / "pvp01.fa"
    pvp_gff_p = tmp_path / "pvp01.gff3"
    pvw_fa_p = tmp_path / "pvw1.fa"
    pvw_gff_p = tmp_path / "pvw1.gff3"
    pvp_fa_p.write_text(">PvP01_01\n" + "".join(pvp_fa_parts) + "\n", encoding="utf-8")
    pvp_gff_p.write_text("\n".join(pvp_gff) + "\n", encoding="utf-8")
    pvw_fa_p.write_text(">PvW1_01\n" + "".join(pvw_fa_parts) + "\n", encoding="utf-8")
    pvw_gff_p.write_text("\n".join(pvw_gff) + "\n", encoding="utf-8")

    cat_pv = build_catalog(
        [AssemblySpec("PvP01", pvp_fa_p, pvp_gff_p), AssemblySpec("PvW1", pvw_fa_p, pvw_gff_p)],
        "eukaryotic",
        "PvP01",
        tmp_path / "cat_pv",
        decoys="none",
    )
    for gi in range(10):
        assert {t.assembly_id for t in cat_pv.groups[f"OG_PVP01_{gi:02d}"]} == {"PvP01", "PvW1"}
    assert {t.assembly_id for t in cat_pv.groups["OG_PVP01_CHIM"]} == {"PvP01"}
    assert cat_pv.link_stats["PvW1"]["linked_rbh"] == 10
    assert cat_pv.link_stats["PvW1"]["mean_rbh_identity"] >= 0.94

    # 4. gffread -T prokaryotic GTF & GFF3 without gene rows + single-exon UTR span + 3 kb plasmid origin wrap + max_iterations banner
    gffread_fa = tmp_path / "gffread.fa"
    gffread_gtf = tmp_path / "gffread.gtf"
    gffread_gff3 = tmp_path / "gffread.gff3"
    ctg_gr = _rand_dna(rng, 45_000)
    gffread_fa.write_text(f">chr1\n{ctg_gr}\n", encoding="utf-8")
    gtf_gr_lines: list[str] = []
    gff3_gr_lines: list[str] = ["##gff-version 3"]
    q = '"'
    for gi in range(20):
        ex_s = 1000 + gi * 2000
        ex_e = ex_s + 1299
        cds_s = ex_s + 200
        cds_e = ex_e - 200
        gtf_gr_lines.extend([
            f"chr1\tgffread\ttranscript\t{ex_s}\t{ex_e}\t.\t+\t.\ttranscript_id {q}g{gi}.t1{q}; gene_id {q}g{gi}{q};\n",
            f"chr1\tgffread\texon\t{ex_s}\t{ex_e}\t.\t+\t.\ttranscript_id {q}g{gi}.t1{q}; gene_id {q}g{gi}{q};\n",
            f"chr1\tgffread\tCDS\t{cds_s}\t{cds_e}\t.\t+\t0\ttranscript_id {q}g{gi}.t1{q}; gene_id {q}g{gi}{q};\n",
        ])
        gff3_gr_lines.extend([
            f"chr1\tgffread\tmRNA\t{ex_s}\t{ex_e}\t.\t+\t.\tID=g{gi}.t1;Name=g{gi}",
            f"chr1\tgffread\texon\t{ex_s}\t{ex_e}\t.\t+\t.\tParent=g{gi}.t1",
            f"chr1\tgffread\tCDS\t{cds_s}\t{cds_e}\t.\t+\t0\tParent=g{gi}.t1",
        ])
    gffread_gtf.write_text("".join(gtf_gr_lines), encoding="utf-8")
    gffread_gff3.write_text("\n".join(gff3_gr_lines) + "\n", encoding="utf-8")

    cat_gtf = build_catalog([AssemblySpec("P", gffread_fa, gffread_gtf)], "prokaryotic", "P", tmp_path / "cat_gr_gtf")
    cat_gff3 = build_catalog([AssemblySpec("P", gffread_fa, gffread_gff3)], "prokaryotic", "P", tmp_path / "cat_gr_gff3")
    assert len(cat_gtf.gene_targets) == 20
    assert len(cat_gff3.gene_targets) == 20
    # Single-exon gene g0 keeps full 1300-bp exon+UTR span (1000..2299) and decoys never overlap UTRs
    g0_tgt = next(t for t in cat_gtf.gene_targets if t.gene_id == "g0")
    assert g0_tgt.length == 1300 and g0_tgt.start_1b == 1000 and g0_tgt.end_1b == 2299
    for dec_t in cat_gtf.targets.values():
        if dec_t.is_decoy:
            assert dec_t.end_1b < 1000 or dec_t.start_1b > 2299

    # 3 kb plasmid two-row origin-spanning CDS + gene end > ctg_len origin wrap
    pl3k_seq = _rand_dna(rng, 3_000)
    pl3k_fa = tmp_path / "pl3k.fa"
    pl3k_gff = tmp_path / "pl3k.gff3"
    pl3k_fa.write_text(f">pSmall\n{pl3k_seq}\n", encoding="utf-8")
    pl3k_gff.write_text(
        "##gff-version 3\n"
        "pSmall\tRefSeq\tgene\t2701\t3300\t.\t+\t.\tID=repA\n"
        "pSmall\tRefSeq\tCDS\t2701\t3000\t.\t+\t0\tID=cds_repA;Parent=repA\n"
        "pSmall\tRefSeq\tCDS\t1\t300\t.\t+\t0\tID=cds_repA;Parent=repA\n",
        encoding="utf-8",
    )
    pl3k_tgts = build_prokaryotic_targets(AssemblySpec("pSmall", pl3k_fa, pl3k_gff))
    assert len(pl3k_tgts) == 1
    assert pl3k_tgts[0].seq == pl3k_seq[2700:3000] + pl3k_seq[:300]

    # Report banner distinguishes max_iterations (Depth Floors Not Met Notice) from budget_cap_reached
    maxit_html = tmp_path / "maxit.html"
    ls_maxit = {
        "source_mode": "local_bytes",
        "strand_mode": "reverse",
        "tournament_reads": 500,
        "tournament_seconds": 0.1,
        "winner": "mappy",
        "iterations": 12,
        "stop_reason": "max_iterations",
        "converged": False,
        "floors_met": False,
        "total_archive_bytes": 1_000_000,
        "bytes_streamed_global": 400_000,
        "bytes_streamed_zoom": 0,
        "bytes_streamed_total": 400_000,
        "pct_archive_streamed": 40.0,
        "wall_seconds": 0.5,
        "assembly_prior": {"p": 1.0},
        "telemetry": [],
    }
    render_panexpr_report(
        maxit_html,
        contrast_str="condition: treated vs control",
        winner="mappy",
        scoreboard=[],
        per_sample_rows=[],
        catalog_summary={"primary_assembly": "p", "n_targets": 4, "n_groups": 4},
        loop_summary=ls_maxit,
        de_df=pd.DataFrame(columns=["gene_id", "symbol", "base_mean", "log2fc", "lfc_se_total", "pvalue", "padj", "status"]),
    )
    postprocess_panexpr_report_html(maxit_html, ls_maxit)
    maxit_txt = maxit_html.read_text(encoding="utf-8")
    assert "Depth Floors Not Met Notice" in maxit_txt
    assert "because the reading budget cap was reached" not in maxit_txt

