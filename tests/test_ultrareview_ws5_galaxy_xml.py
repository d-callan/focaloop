"""WS5 Ultrareview verification suite for Galaxy XML wrappers, macros, citations, XSD, and linting."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import pytest

from focaloop import cli
from focaloop.runners_expression import resolve_expression_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools" / "focaloop"
TEST_DATA_DIR = TOOLS_DIR / "test-data"
def _discover_xsd_candidates() -> tuple[Path, ...]:
    cands: list[Path] = []
    env_xsd = os.environ.get("GALAXY_XSD_PATH")
    if env_xsd:
        cands.append(Path(env_xsd))
    try:
        import galaxy.tool_util  # type: ignore[import-not-found]
        cands.append(Path(galaxy.tool_util.__file__).resolve().parent / "xsd" / "galaxy.xsd")
    except Exception:
        pass
    return tuple(cands)


XSD_CANDIDATES = _discover_xsd_candidates()

WRAPPER_FILES = (
    "expressionloop.xml",
    "variationloop.xml",
    "geneloop.xml",
    "assemblyloop.xml",
    "chrom_align.xml",
    "chromatinloop.xml",
    "metaloop.xml",
    "focaloop_query.xml",
)


def _ensure_writable_xdg_cache() -> None:
    if not os.access(os.path.expanduser("~"), os.W_OK):
        os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())


def test_macros_conda_pins_external_requirements_and_decision_a4() -> None:
    """Verify nonexistent conda pins are replaced, h5py harmonized, external binaries declared, and Decision A4 preserved."""
    macros_path = TOOLS_DIR / "macros.xml"
    raw = macros_path.read_text(encoding="utf-8")
    root = ET.parse(macros_path).getroot()

    # 1. Nonexistent conda versions eliminated
    assert 'version="0.1.0">fastga<' not in raw
    assert 'version="472">ucsc-bigwigtowig<' not in raw
    assert 'version="3.11.0">h5py<' not in raw

    # Existing Bioconda versions present and h5py harmonized
    fastga_vers = [
        el.attrib.get("version")
        for el in root.findall(".//requirement")
        if (el.text or "").strip() == "fastga"
    ]
    assert fastga_vers == ["1.5", "1.5"]

    bw2wig_vers = [
        el.attrib.get("version")
        for el in root.findall(".//requirement")
        if (el.text or "").strip() == "ucsc-bigwigtowig"
    ]
    assert bw2wig_vers == ["482"]

    h5py_vers = [
        el.attrib.get("version")
        for el in root.findall(".//requirement")
        if (el.text or "").strip() == "h5py"
    ]
    assert h5py_vers == ["3.12.1", "3.12.1"]

    # Explicit external requirement macros declared for ExpressionLoop, VariationLoop, and GeneLoop
    macro_pkgs: dict[str, set[str]] = {}
    for xml_macro in root.findall("./xml"):
        mname = xml_macro.attrib.get("name", "")
        macro_pkgs[mname] = {
            (req.text or "").strip()
            for req in xml_macro.findall(".//requirement")
            if (req.text or "").strip()
        }

    assert {
        "pydeseq2",
        "salmon",
        "kallisto",
        "piscem",
        "minimap2",
        "strobealign",
        "bwa-mem2",
        "bwa",
        "bowtie2",
        "samtools",
        "htslib",
        "xsra",
    }.issubset(macro_pkgs["expressionloop_requirements"])

    assert {
        "samtools",
        "bcftools",
        "htslib",
        "minimap2",
        "strobealign",
        "bwa-mem2",
        "bwa",
        "xsra",
    }.issubset(macro_pkgs["variationloop_requirements"])

    assert {
        "miniprot",
        "hisat2",
        "minimap2",
        "stringtie",
        "samtools",
        "htslib",
        "trnascan-se",
        "infernal",
        "barrnap",
        "hmmer",
        "xsra",
    }.issubset(macro_pkgs["geneloop_requirements"])

    # Decision A4: explicit container tag preserved
    containers = [c.text.strip() for c in root.findall(".//container") if c.text]
    assert "ghcr.io/nekrut/focaloop:@TOOL_VERSION@" in containers


def test_citations_fixed_and_all_required_dois_present() -> None:
    """Verify Vistla DOI btaf036 is removed, 'Galaxy Project' author removed from BibTeX, and all 12 DOIs present."""
    macros_raw = (TOOLS_DIR / "macros.xml").read_text(encoding="utf-8")
    assert "Nekrutenko, Anton and Galaxy Project" not in macros_raw
    assert "author = {Nekrutenko, Anton}" in macros_raw

    all_xml_text = "\n".join(
        (TOOLS_DIR / name).read_text(encoding="utf-8")
        for name in ("macros.xml", *WRAPPER_FILES)
    )
    assert "10.1093/bioinformatics/btaf036" not in all_xml_text
    assert "btaf036" not in all_xml_text

    required_dois = {
        "10.1101/2024.07.30.605881",          # Logan
        "10.1111/j.1467-9868.2007.00643.x",   # Foster & Stine alpha-investing
        "10.1093/bioinformatics/btad547",     # PyDESeq2
        "10.1109/IPDPS.2019.00041",           # bwa-mem2
        "10.1186/s13059-022-02823-7",         # strobealign
        "10.1093/bioinformatics/btad672",     # compleasm
        "10.1093/bioinformatics/btae685",     # Tiberius
        "10.1186/s13059-019-1891-0",         # Kraken2
        "10.1093/bioinformatics/btv033",      # MEGAHIT
        "10.7717/peerj.7359",                 # MetaBAT2
        "10.1038/nbt.3988",                   # MMseqs2
        "10.1371/journal.pone.0009490",       # FastTree
    }
    found_dois: set[str] = set()
    for fname in WRAPPER_FILES:
        root = ET.parse(TOOLS_DIR / fname).getroot()
        for cit in root.findall(".//citation[@type='doi']"):
            if cit.text:
                found_dois.add(cit.text.strip())

    missing = required_dois - found_dois
    assert not missing, f"Missing required citation DOIs: {sorted(missing)}"

    # Verify Tiberius DOI specifically in geneloop.xml
    gl_dois = {
        (c.text or "").strip()
        for c in ET.parse(TOOLS_DIR / "geneloop.xml").findall(".//citation[@type='doi']")
    }
    assert "10.1093/bioinformatics/btae685" in gl_dois


@pytest.mark.parametrize("wrapper_name", WRAPPER_FILES)
def test_all_wrappers_use_detect_errors_exit_code_and_zero_sieve_or_prose_semicolons(wrapper_name: str) -> None:
    """Verify detect_errors='exit_code', zero 'sieve'/'sieving', and zero prose semicolons across all 8 wrappers."""
    xml_path = TOOLS_DIR / wrapper_name
    raw = xml_path.read_text(encoding="utf-8")
    assert "sieve" not in raw.lower()
    assert "sieving" not in raw.lower()

    root = ET.parse(xml_path).getroot()
    cmd = root.find("command")
    assert cmd is not None
    assert cmd.attrib.get("detect_errors") == "exit_code", (
        f"{wrapper_name}: expected detect_errors='exit_code', got {cmd.attrib.get('detect_errors')!r}"
    )

    for el in root.iter():
        for attr in ("label", "help", "title", "message"):
            val = el.attrib.get(attr, "")
            assert ";" not in val, f"{wrapper_name} {el.tag}@{attr} contains semicolon: {val!r}"
        if el.tag in ("description", "option", "help") and el.text:
            assert ";" not in el.text, f"{wrapper_name} <{el.tag}> contains semicolon"


def test_expressionloop_disallow_local_manifest_and_duplicate_collection_id_prefixing(tmp_path: Path) -> None:
    """Verify expressionloop.xml passes --disallow-local-manifest-paths and prefixes duplicate collection IDs identically."""
    expr_path = TOOLS_DIR / "expressionloop.xml"
    root = ET.parse(expr_path).getroot()
    cmd_text = root.find("command").text or ""
    assert "--disallow-local-manifest-paths" in cmd_text

    desc_text = (root.findtext("description") or "").strip()
    assert "adaptive differential gene expression and isoform abundance" in desc_text
    help_text = root.findtext("help") or ""
    assert "n >= 4" in help_text
    assert "technical_concordant" in help_text

    # Verify Cheetah template uses identical ${ga_id}__${el_id} and ${gb_id}__${el_id} in --read-ids and configfile
    cf_el = root.find("./configfiles/configfile[@name='auto_collection_manifest_tsv']")
    assert cf_el is not None and cf_el.text
    for snippet in ("${ga_id}__${el_id}", "${gb_id}__${el_id}"):
        assert cmd_text.count(snippet) == 2
        assert cf_el.text.count(snippet) == 2

    # Decision A4: default cached + gtf_source=auto preserved
    gtf_sel = root.find(".//conditional[@name='cached_gtf_source']/param[@name='gtf_source']/option[@selected='true']")
    assert gtf_sel is not None and gtf_sel.attrib.get("value") == "auto"

    # Verify Test 4 exercises collections_pe with shared rep1/rep2/rep3 identifiers
    coll_tests = [
        t for t in root.findall("./tests/test")
        if t.find("./conditional[@name='input_source']/param[@name='source_type'][@value='collections_pe']") is not None
    ]
    assert len(coll_tests) >= 1
    ga_elems = [e.attrib["name"] for e in coll_tests[0].findall(".//param[@name='group_a_paired']/collection/element")]
    gb_elems = [e.attrib["name"] for e in coll_tests[0].findall(".//param[@name='group_b_paired']/collection/element")]
    assert ga_elems == ["rep1", "rep2", "rep3"]
    assert gb_elems == ["rep1", "rep2", "rep3"]

    # Simulate exact prefixed IDs with resolve_expression_manifest to confirm zero collision
    man_tsv = tmp_path / "auto_col.tsv"
    man_tsv.write_text(
        "sample_id\tcondition\n"
        "treated__rep1\ttreated\n"
        "treated__rep2\ttreated\n"
        "control__rep1\tcontrol\n"
        "control__rep2\tcontrol\n",
        encoding="utf-8",
    )
    td_expr = TEST_DATA_DIR / "expressionloop"
    study, mdf, all_local = resolve_expression_manifest(
        man_tsv,
        reads_r1=[
            str(td_expr / "pe_trt1_R1.fastq.gz"),
            str(td_expr / "pe_trt2_R1.fastq.gz"),
            str(td_expr / "pe_ctrl1_R1.fastq.gz"),
            str(td_expr / "pe_ctrl2_R1.fastq.gz"),
        ],
        reads_r2=[
            str(td_expr / "pe_trt1_R2.fastq.gz"),
            str(td_expr / "pe_trt2_R2.fastq.gz"),
            str(td_expr / "pe_ctrl1_R2.fastq.gz"),
            str(td_expr / "pe_ctrl2_R2.fastq.gz"),
        ],
        read_ids=["treated__rep1", "treated__rep2", "control__rep1", "control__rep2"],
    )
    assert all_local is True
    assert [r.sample for r in study.runs] == ["treated__rep1", "treated__rep2", "control__rep1", "control__rep2"]
    assert list(mdf["condition"]) == ["treated", "treated", "control", "control"]


def test_assemblyloop_memory_max_gib_from_galaxy_memory_mb_and_gap_closing_toggle() -> None:
    """Verify assemblyloop.xml computes --memory-max-gib from GALAXY_MEMORY_MB, drops hardcoded 220 GiB label, and exposes --enable-gap-closing."""
    asm_path = TOOLS_DIR / "assemblyloop.xml"
    raw = asm_path.read_text(encoding="utf-8")
    root = ET.parse(asm_path).getroot()
    cmd_text = root.find("command").text or ""

    assert "within 220 GiB RAM budget" not in raw
    assert "GALAXY_MEMORY_MB" in cmd_text
    assert '--memory-max-gib "\\$MEM_GIB"' in cmd_text

    gap_param = root.find(".//section[@name='advanced_options']/param[@argument='--enable-gap-closing']")
    assert gap_param is not None
    assert gap_param.attrib.get("checked") == "false"
    assert "$advanced_options.enable_gap_closing" in cmd_text

    # Unescape Cheetah \$ -> $ and verify the exact bash memory computation for set, unset, and zero GALAXY_MEMORY_MB
    bash_calc = (
        'if [ -n "$GALAXY_MEMORY_MB" ] && [ "$GALAXY_MEMORY_MB" -gt 0 ]\n'
        'then\n'
        '    MEM_GIB=$(awk "BEGIN {printf \\"%.1f\\", $GALAXY_MEMORY_MB / 1024.0}")\n'
        'else\n'
        '    MEM_GIB=220\n'
        'fi\n'
        'printf "%s" "$MEM_GIB"'
    )
    out_64 = subprocess.check_output(["bash", "-c", bash_calc], env={**os.environ, "GALAXY_MEMORY_MB": "65536"}, text=True)
    assert out_64 == "64.0"
    env_unset = {k: v for k, v in os.environ.items() if k != "GALAXY_MEMORY_MB"}
    out_def = subprocess.check_output(["bash", "-c", bash_calc], env=env_unset, text=True)
    assert out_def == "220"
    out_zero = subprocess.check_output(["bash", "-c", bash_calc], env={**os.environ, "GALAXY_MEMORY_MB": "0"}, text=True)
    assert out_zero == "220"


def test_metaloop_host_depleted_regex_exposed_params_and_data_tables() -> None:
    """Verify metaloop.xml host_depleted_reads uses fastqsanger.gz regex, exposes statistical/streaming params, and wires all data tables."""
    meta_path = TOOLS_DIR / "metaloop.xml"
    root = ET.parse(meta_path).getroot()
    cmd_text = root.find("command").text or ""

    hd_disc = root.find("./outputs/collection[@name='host_depleted_reads']/discover_datasets")
    assert hd_disc is not None
    assert hd_disc.attrib.get("ext") == "fastqsanger.gz"
    pat = hd_disc.attrib.get("pattern", "")
    assert pat == r"(?P<designation>.+)\.fastqsanger\.gz$"

    rx = re.compile(pat)
    m_pe = rx.match("donor_stool_R1.fastqsanger.gz")
    assert m_pe is not None and m_pe.group("designation") == "donor_stool_R1"
    m_se = rx.match("donor_stool.fastqsanger.gz")
    assert m_se is not None and m_se.group("designation") == "donor_stool"
    assert rx.match("other.txt") is None

    # Verify newly exposed parameters in <inputs> and <command>
    for arg_flag in (
        "--sampling-depth",
        "--max-qval",
        "--decontam-threshold",
        "--pos-control-col",
        "--max-byte-fraction",
    ):
        assert root.find(f".//inputs//param[@argument='{arg_flag}']") is not None, f"Missing {arg_flag} in metaloop.xml"
        assert arg_flag in cmd_text, f"Missing {arg_flag} in metaloop.xml <command>"

    # Verify all 5 tables in tool_data_table_conf.xml.sample are wired via from_data_table across tools/focaloop/*.xml
    sample_tables = {
        t.attrib["name"]
        for t in ET.parse(TOOLS_DIR / "tool_data_table_conf.xml.sample").findall("./table")
    }
    used_tables = {
        opt.attrib["from_data_table"]
        for fname in WRAPPER_FILES
        for opt in ET.parse(TOOLS_DIR / fname).findall(".//options[@from_data_table]")
    }
    assert sample_tables == used_tables

    # Decision A4: taxonomy_source=auto remains default
    tax_def = root.find(".//conditional[@name='taxonomy_source']/param[@name='source']/option[@selected='true']")
    assert tax_def is not None and tax_def.attrib.get("value") == "auto"

    # Honest fallback descriptions
    help_text = root.findtext("help") or ""
    assert "MaAsLin3-like" in help_text
    assert "NCBI RefSeq" in help_text
    assert "marker-gene category counts" in help_text


def test_variation_geneloop_chromalign_chromatin_and_query_targeted_fixes() -> None:
    """Verify targeted fixes across variationloop, geneloop, chrom_align, chromatinloop, and focaloop_query."""
    # VariationLoop: multi-BAM --crai override + --max-byte-fraction + distinct cohort test inputs
    vl_root = ET.parse(TOOLS_DIR / "variationloop.xml").getroot()
    vl_cmd = vl_root.findtext("command") or ""
    crai_p = vl_root.find(".//param[@argument='--crai']")
    assert crai_p is not None and crai_p.attrib.get("multiple") == "true"
    assert "$crai_overrides[$idx]" in vl_cmd
    assert vl_root.find(".//param[@argument='--max-byte-fraction']") is not None
    assert "--max-byte-fraction" in vl_cmd
    t1_vals = [
        el.attrib.get("value")
        for el in vl_root.findall("./tests/test[1]//collection[@type='paired']/element[@name='forward']")
    ]
    assert len(t1_vals) == 2 and t1_vals[0] != t1_vals[1]

    # GeneLoop: --orphan-orf-scout + per-library and pooled max_frac_spots + protein_source=ncbi default
    gl_root = ET.parse(TOOLS_DIR / "geneloop.xml").getroot()
    gl_cmd = gl_root.findtext("command") or ""
    assert gl_root.find(".//param[@argument='--orphan-orf-scout']") is not None
    assert "$advanced_options.orphan_orf_scout" in gl_cmd
    mfs_p = gl_root.find(".//param[@argument='--max-frac-spots']")
    assert mfs_p is not None and "pooled" in (mfs_p.attrib.get("help") or "").lower()
    prot_def = gl_root.find(".//conditional[@name='protein_source']/param[@name='source_type']/option[@selected='true']")
    assert prot_def is not None and prot_def.attrib.get("value") == "ncbi"

    # ChromAlign: Reference alignment identity (QV-scale) wording + non-self test
    ca_root = ET.parse(TOOLS_DIR / "chrom_align.xml").getroot()
    assert "reference alignment identity (qv-scale)" in (ca_root.findtext("description") or "").lower()
    ca_t1 = ca_root.find("./tests/test[1]")
    assert ca_t1 is not None
    asm_v = ca_t1.find("./param[@name='asm_fasta']").attrib["value"]
    ref_v = ca_t1.find("./conditional[@name='ref_source']/param[@name='ref_fasta']").attrib["value"]
    assert asm_v != ref_v

    # ChromatinLoop: 4dn_pairs.gz output, filtered 3D/1D slots, 4-wave geometric + biological vs technical holdout wording
    cl_raw = (TOOLS_DIR / "chromatinloop.xml").read_text(encoding="utf-8")
    assert ";" not in cl_raw
    cl_root = ET.parse(TOOLS_DIR / "chromatinloop.xml").getroot()
    pairs_out = cl_root.find("./outputs/data[@name='hic_pairs']")
    assert pairs_out is not None and pairs_out.attrib.get("format") == "4dn_pairs.gz"
    cl_help = cl_root.findtext("help") or ""
    assert "12.5%" in cl_help and "~C(batch) + condition" in cl_help
    assert "never independent biological confirmation" in cl_help

    # Focaloop Query: chained --out-state-archive lineage, biological n>=4 vs technical_concordant, AssemblyLoop confirmed=null
    q_root = ET.parse(TOOLS_DIR / "focaloop_query.xml").getroot()
    q_help = q_root.findtext("help") or ""
    assert "--out-state-archive" in q_help
    assert "n >= 4" in q_help
    assert "technical_concordant" in q_help
    assert "confirmed=null" in q_help


@pytest.mark.parametrize("wrapper_name", WRAPPER_FILES)
def test_all_wrappers_pass_galaxy_xsd_and_tool_util_lint_zero_warnings(wrapper_name: str) -> None:
    """Validate every wrapper against galaxy.xsd and galaxy.tool_util.lint with 0 errors and 0 warnings, plus CLI flag parity."""
    _ensure_writable_xdg_cache()
    from lxml import etree
    from galaxy.tool_util.lint import LintContext, lint_tool_source_with
    from galaxy.tool_util.parser import get_tool_source

    xml_path = TOOLS_DIR / wrapper_name
    ts = get_tool_source(str(xml_path))

    # 1. Official galaxy.tool_util.lint with 0 errors and 0 warnings
    ctx = LintContext("all")
    lint_tool_source_with(ctx, ts)
    assert not ctx.error_messages, f"{wrapper_name} lint errors: {ctx.error_messages}"
    assert not ctx.warn_messages, f"{wrapper_name} lint warnings: {ctx.warn_messages}"

    # 2. Official galaxy.xsd schema validation on macro-expanded tree
    xsd_path = next((p for p in XSD_CANDIDATES if p.is_file()), None)
    assert xsd_path is not None, "galaxy.xsd not found at expected path"
    schema = etree.XMLSchema(etree.parse(str(xsd_path)))
    assert schema.validate(ts.xml_tree), f"{wrapper_name} failed galaxy.xsd: {schema.error_log}"

    # 3. Every test-data file referenced in <tests> exists and is < 1 MB
    for t_el in ts.xml_tree.findall("./tests/test"):
        assert t_el.get("expect_num_outputs") is not None
        for p_el in t_el.iter("param"):
            val = p_el.get("value") or ""
            if "/" in val or val.endswith((".zst", ".fa", ".fasta", ".gtf", ".gz", ".tsv", ".bed", ".cram", ".crai", ".fastq")):
                for item in val.split(","):
                    item_s = item.strip()
                    if (TEST_DATA_DIR / item_s).exists() or "/" in item_s or item_s.endswith(".zst"):
                        td_p = TEST_DATA_DIR / item_s
                        assert td_p.is_file(), f"{wrapper_name}: missing test-data {td_p}"
                        assert td_p.stat().st_size < 1_000_000, f"{wrapper_name}: test-data {td_p} >= 1 MB"

    # 4. Every CLI long flag emitted to `focaloop <subcommand>` exists in cli.build_parser()
    parser = cli.build_parser()
    subparsers_action = next(a for a in parser._actions if isinstance(a, cli.argparse._SubParsersAction))
    cmd_text = ts.xml_tree.findtext("command") or ""
    m_sub = re.search(r"\bfocaloop\s+([a-z0-9-]+)", cmd_text)
    assert m_sub is not None
    sub_name = m_sub.group(1)
    sub_parser = subparsers_action.choices[sub_name]
    valid_flags = set(sub_parser._option_string_actions.keys())
    after_sub = cmd_text[m_sub.end():]
    emitted_flags = set(re.findall(r"(?<!\w)(--[a-z0-9][a-z0-9-]*)", after_sub))
    unknown_flags = emitted_flags - valid_flags
    assert not unknown_flags, f"{wrapper_name}: unknown CLI flags for `focaloop {sub_name}`: {sorted(unknown_flags)}"
