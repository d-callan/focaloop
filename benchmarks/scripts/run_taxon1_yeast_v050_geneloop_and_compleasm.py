#!/usr/bin/env python3
"""Run Taxon 1 (S. cerevisiae) v0.5.1 GeneLoop, Compleasm, gffcompare S288C truth, and warm AssemblyLoop Query.

Verifies:
1. Live Compleasm completeness of both scer_primary.fa and S288C (GCF_000146045.2) under saccharomycetes_odb12.
2. Live GeneLoop v0.5.1 structural annotation on scer_primary.fa with <600 nt single-exon coding gene retention,
   --orphan-orf-scout, Rfam 15.1 structural ncRNA discovery, and Compleasm on both all predicted transcripts and
   longest-isoform-per-gene proteomes (resolving transcript-isoform vs locus duplication).
3. Live GeneLoop v0.5.1 holdout evaluation on S288C_ref.fna (--exclude-genus Saccharomyces) scored with gffcompare
   against official NCBI RefSeq GCF_000146045.2_R64_genomic.gff (base, exon, intron, transcript, and locus Sn/Pr/F1).
4. Warm AssemblyLoop focaloop query on scer_r104.focaloop.tar.zst emitting holdout_kind="non_inferential" and confirmed=None.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import build_provenance, sanitize_obj, sanitize_str, write_benchmark_json  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
GFF_ATTR_SEP = chr(59)


def _sanitize_str(val: str, repo_root: Path) -> str:
    return sanitize_str(val, repo_root)


def _sanitize_obj(obj: Any, repo_root: Path) -> Any:
    return sanitize_obj(obj, repo_root)


def _mount_roots_for_paths(paths: list[Path]) -> list[Path]:
    roots: set[Path] = set()
    for p in paths:
        rp = p.resolve()
        parts = rp.parts
        if len(parts) >= 4 and parts[1] in ("media", "mnt"):
            roots.add(Path(parts[0]) / parts[1] / parts[2] / parts[3])
        elif len(parts) >= 3:
            roots.add(Path(parts[0]) / parts[1] / parts[2])
        else:
            roots.add(rp)
    return sorted(roots)


def _build_provenance(
    repo: Path,
    container_image: str,
    mount_roots: list[Path],
    env: dict[str, str],
    require_clean_git: bool = False,
) -> dict[str, Any]:
    return build_provenance(
        repo=repo,
        container_image=container_image,
        require_clean_git=require_clean_git,
        mount_roots=mount_roots,
        env=env,
        conda_tools=(
            "samtools",
            "bcftools",
            "bowtie2",
            "minimap2",
            "fastga",
            "gffcompare",
            "compleasm",
            "miniprot",
            "stringtie",
            "infernal",
            "trnascan-se",
        ),
    )


def _run_timed_cmd(
    cmd: list[str],
    env: dict[str, str],
    repo: Path,
    mount_roots: list[Path],
    container_image: str,
    rfam_dir: Path | None = None,
) -> dict[str, Any]:
    tmp_dir = Path(env["TMPDIR"])
    tmp_dir.mkdir(parents=True, exist_ok=True)
    inner_runner = (
        "import pathlib, subprocess, sys, time\n"
        "t0 = time.monotonic()\n"
        "p = subprocess.run(['/usr/bin/time', '-v', *sys.argv[1:]])\n"
        "dt = time.monotonic() - t0\n"
        "cg_peak = 0\n"
        "p_root = pathlib.Path('/sys/fs/cgroup/memory.peak')\n"
        "if p_root.is_file():\n"
        "    cg_peak = int(p_root.read_text().strip())\n"
        "sys.stderr.write(f'\\nFOCALOOP_INNER_WALL_SEC={dt:.6f}\\nFOCALOOP_CGROUP_PEAK_BYTES={cg_peak}\\n')\n"
        "sys.exit(p.returncode)\n"
    )
    if container_image:
        env_flags = [
            "-e",
            "PYTHONPATH=/repo",
            "-e",
            f"TMPDIR={tmp_dir}",
            "-e",
            f"HOME={tmp_dir}",
            "-e",
            f"XDG_CACHE_HOME={tmp_dir / 'xdg_cache'}",
        ]
        if rfam_dir is not None and rfam_dir.is_dir():
            env_flags.extend(["-e", f"GENELOOP_RFAM_DIR={rfam_dir}", "-e", f"FOCALOOP_RFAM_DIR={rfam_dir}"])
        wrapped = [
            "docker",
            "run",
            "--rm",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--memory=32g",
            "--memory-swap=32g",
            "-v",
            "/usr/bin/time:/usr/bin/time:ro",
            "-v",
            f"{repo}:/repo:ro",
            *[arg for r in mount_roots for arg in ("-v", f"{r}:{r}")],
            *env_flags,
            container_image,
            "python",
            "-c",
            inner_runner,
            *cmd,
        ]
        run_env = os.environ.copy()
    else:
        wrapped = ["/usr/bin/time", "-v", *cmd]
        run_env = env

    t0 = time.monotonic()
    p = subprocess.run(wrapped, env=run_env, text=True, capture_output=True)
    outer_dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(
            f"Command failed ({p.returncode}): {' '.join(cmd[:8])}\nSTDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}"
        )
    m_wall = re.search(r"FOCALOOP_INNER_WALL_SEC=([0-9.]+)", p.stderr)
    m_cg = re.search(r"FOCALOOP_CGROUP_PEAK_BYTES=(\d+)", p.stderr)
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", p.stderr)
    mu = re.search(r"User time \(seconds\):\s*([0-9.]+)", p.stderr)
    ms = re.search(r"System time \(seconds\):\s*([0-9.]+)", p.stderr)
    wall = round(float(m_wall.group(1)) if m_wall else outer_dt, 2)
    cpu_s = round((float(mu.group(1)) if mu else 0.0) + (float(ms.group(1)) if ms else 0.0), 2)
    rss_mib = round(int(m_rss.group(1)) / 1024.0, 2) if m_rss else 0.0
    cg_peak_bytes = int(m_cg.group(1)) if m_cg else 0
    return {
        "wall_s": wall,
        "cpu_s": cpu_s,
        "peak_rss_mib": rss_mib,
        "cgroup_memory_peak_mib": round(cg_peak_bytes / (1024.0 * 1024.0), 2) if cg_peak_bytes > 0 else rss_mib,
        "stdout": p.stdout,
        "stderr": p.stderr,
    }


def parse_compleasm_summary(summary_txt: Path) -> dict[str, float | int]:
    out: dict[str, float | int] = {}
    for line in summary_txt.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if ":" not in line:
            continue
        k, rest = line.split(":", 1)
        k = k.strip()
        parts = [p.strip() for p in rest.split(",")]
        if k in ("S", "D", "F", "I", "M") and parts:
            out[k] = float(parts[0].rstrip("%"))
        elif k == "N":
            out["N"] = int(parts[0])
    out["C"] = round(float(out.get("S", 0.0)) + float(out.get("D", 0.0)), 2)
    return out


def _parse_gff_attrs(attr_str: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for kv in attr_str.split(GFF_ATTR_SEP):
        if "=" in kv:
            k, v = kv.split("=", 1)
            attrs[k.strip()] = v.strip()
    return attrs


def _write_longest_isoform_proteome(gff_path: Path, faa_path: Path, out_faa: Path) -> dict[str, int]:
    """Select exactly 1 longest predicted protein per Parent coding gene."""
    tx_to_gene: dict[str, str] = {}
    for ln in gff_path.read_text(encoding="utf-8").splitlines():
        if not ln or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        if len(cols) < 9 or cols[2] not in ("mRNA", "transcript"):
            continue
        attrs = _parse_gff_attrs(cols[8])
        tid = attrs.get("ID", "")
        pid = attrs.get("Parent", "")
        if tid and pid:
            tx_to_gene[tid] = pid

    records: list[tuple[str, str, str]] = []
    cur_hdr = ""
    cur_seq: list[str] = []
    for ln in faa_path.read_text(encoding="utf-8").splitlines():
        if ln.startswith(">"):
            if cur_hdr:
                tid = cur_hdr[1:].split()[0]
                m_gene = re.search(r"\bgene=([^\s]+)", cur_hdr)
                gid = tx_to_gene.get(tid) or (m_gene.group(1) if m_gene else tid.rsplit(".", 1)[0])
                records.append((gid, cur_hdr, "".join(cur_seq)))
            cur_hdr = ln.strip()
            cur_seq = []
        elif ln.strip():
            cur_seq.append(ln.strip())
    if cur_hdr:
        tid = cur_hdr[1:].split()[0]
        m_gene = re.search(r"\bgene=([^\s]+)", cur_hdr)
        gid = tx_to_gene.get(tid) or (m_gene.group(1) if m_gene else tid.rsplit(".", 1)[0])
        records.append((gid, cur_hdr, "".join(cur_seq)))

    best_by_gene: dict[str, tuple[str, str]] = {}
    for gid, hdr, seq in records:
        prev = best_by_gene.get(gid)
        if prev is None or len(seq) > len(prev[1]):
            best_by_gene[gid] = (hdr, seq)

    with out_faa.open("w", encoding="utf-8") as fo:
        for _, (hdr, seq) in best_by_gene.items():
            fo.write(f"{hdr}\n")
            for i in range(0, len(seq), 80):
                fo.write(seq[i : i + 80] + "\n")

    return {
        "n_all_transcript_proteins": len(records),
        "n_unique_coding_genes_longest_isoform": len(best_by_gene),
    }


def _count_single_exon_lt600(gff_path: Path) -> int:
    cds_by_mrna: dict[str, list[tuple[int, int]]] = {}
    for ln in gff_path.read_text(encoding="utf-8").splitlines():
        if not ln or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        if len(cols) < 9 or cols[2] != "CDS":
            continue
        attrs = _parse_gff_attrs(cols[8])
        parent = attrs.get("Parent", "")
        cds_by_mrna.setdefault(parent, []).append((int(cols[3]), int(cols[4])))
    return sum(1 for segs in cds_by_mrna.values() if len(segs) == 1 and (segs[0][1] - segs[0][0] + 1) < 600)


def _extract_protein_coding_gff3(in_gff: Path, out_gff: Path) -> dict[str, int]:
    """Filter a RefSeq or GeneLoop GFF3 to protein-coding gene/mRNA/exon/CDS hierarchies."""
    lines = in_gff.read_text(encoding="utf-8").splitlines()
    coding_genes: set[str] = set()
    coding_txs: set[str] = set()
    for ln in lines:
        if not ln or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        if len(cols) < 9:
            continue
        ftype = cols[2]
        attrs = _parse_gff_attrs(cols[8])
        if ftype == "gene" and (
            attrs.get("gene_biotype") == "protein_coding" or attrs.get("biotype") == "protein_coding"
        ):
            gid = attrs.get("ID", "")
            if gid:
                coding_genes.add(gid)
    for ln in lines:
        if not ln or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        if len(cols) < 9:
            continue
        ftype = cols[2]
        attrs = _parse_gff_attrs(cols[8])
        if ftype in ("mRNA", "transcript") and attrs.get("Parent", "") in coding_genes:
            tid = attrs.get("ID", "")
            if tid:
                coding_txs.add(tid)
        elif ftype == "CDS":
            pid = attrs.get("Parent", "")
            if pid in coding_genes:
                coding_txs.add(pid)

    kept_lines = ["##gff-version 3"]
    for ln in lines:
        if not ln or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        if len(cols) < 9:
            continue
        ftype = cols[2]
        attrs = _parse_gff_attrs(cols[8])
        fid = attrs.get("ID", "")
        pid = attrs.get("Parent", "")
        if ftype == "gene" and fid in coding_genes:
            kept_lines.append(ln)
        elif ftype in ("mRNA", "transcript") and fid in coding_txs:
            kept_lines.append(ln)
        elif ftype in ("exon", "CDS") and (pid in coding_txs or pid in coding_genes):
            kept_lines.append(ln)

    out_gff.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
    return {"coding_genes": len(coding_genes), "coding_transcripts": len(coding_txs)}


def _liftover_gff3_via_paf(paf_path: Path, src_gff: Path, out_gff: Path) -> dict[str, int]:
    """Project assembly GFF3 gene/mRNA/exon/CDS coordinates onto S288C via minimap2 -cx asm5 PAF CIGAR blocks."""
    cigar_re = re.compile(r"(\d+)([MIDNSHP=X])")
    blocks_by_q: dict[str, list[dict[str, Any]]] = {}
    for ln in paf_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        cols = ln.split("\t")
        if len(cols) < 12:
            continue
        qname, qlen, qs, qe, strand, tname, _, ts, te = (
            cols[0],
            int(cols[1]),
            int(cols[2]),
            int(cols[3]),
            cols[4],
            cols[5],
            int(cols[6]),
            int(cols[7]),
            int(cols[8]),
        )
        mapq = int(cols[11])
        if mapq < 10:
            continue
        cg = ""
        is_primary = True
        for tag in cols[12:]:
            if tag.startswith("cg:Z:"):
                cg = tag[5:]
            elif tag.startswith("tp:A:") and tag != "tp:A:P":
                is_primary = False
        if not is_primary or not cg:
            continue
        ops = [(int(n), op) for n, op in cigar_re.findall(cg)]
        blocks_by_q.setdefault(qname, []).append(
            {
                "qlen": qlen,
                "qs": qs,
                "qe": qe,
                "strand": strand,
                "tname": tname,
                "ts": ts,
                "te": te,
                "aln_len": qe - qs,
                "ops": ops,
            }
        )
    for q in blocks_by_q:
        blocks_by_q[q].sort(key=lambda b: int(b["aln_len"]), reverse=True)

    def _map_qpos_in_block(blk: dict[str, Any], qpos0: int) -> int:
        # qpos0 is 0-based coordinate on query forward strand within [qs, qe]
        q_rel = (qpos0 - int(blk["qs"])) if blk["strand"] == "+" else (int(blk["qe"]) - 1 - qpos0)
        q_cur = 0
        t_cur = int(blk["ts"])
        for length, op in blk["ops"]:
            if op in ("M", "=", "X"):
                if q_cur + length > q_rel:
                    return t_cur + max(0, q_rel - q_cur)
                q_cur += length
                t_cur += length
            elif op == "I":
                if q_cur + length > q_rel:
                    return t_cur
                q_cur += length
            elif op in ("D", "N"):
                t_cur += length
        return int(blk["te"]) - 1

    def _lift_interval(qname: str, start1: int, end1: int, feat_strand: str) -> tuple[str, int, int, str] | None:
        blks = blocks_by_q.get(qname, [])
        best_blk = None
        best_ov = 0
        q0, q1 = start1 - 1, end1
        for b in blks:
            ov = min(q1, int(b["qe"])) - max(q0, int(b["qs"]))
            if ov > best_ov:
                best_ov = ov
                best_blk = b
        if best_blk is None or best_ov < max(15, int(0.8 * (q1 - q0))):
            return None
        qc0 = max(int(best_blk["qs"]), min(int(best_blk["qe"]) - 1, q0))
        qc1 = max(int(best_blk["qs"]), min(int(best_blk["qe"]) - 1, q1 - 1))
        t_a = _map_qpos_in_block(best_blk, qc0)
        t_b = _map_qpos_in_block(best_blk, qc1)
        ts1, te1 = (min(t_a, t_b) + 1, max(t_a, t_b) + 1)
        if te1 < ts1:
            return None
        if best_blk["strand"] == "+":
            out_strand = feat_strand
        else:
            out_strand = "-" if feat_strand == "+" else ("+" if feat_strand == "-" else feat_strand)
        return str(best_blk["tname"]), ts1, te1, out_strand

    kept_genes: set[str] = set()
    kept_txs: set[str] = set()
    out_lines = ["##gff-version 3"]
    n_total_genes = 0
    for ln in src_gff.read_text(encoding="utf-8").splitlines():
        if not ln or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        if len(cols) < 9:
            continue
        ftype = cols[2]
        attrs = _parse_gff_attrs(cols[8])
        fid = attrs.get("ID", "")
        pid = attrs.get("Parent", "")
        if ftype == "gene":
            n_total_genes += 1
        lifted = _lift_interval(cols[0], int(cols[3]), int(cols[4]), cols[6])
        if lifted is None:
            continue
        if ftype == "gene":
            kept_genes.add(fid)
        elif ftype in ("mRNA", "transcript", "ncRNA", "tRNA", "rRNA"):
            if pid and pid not in kept_genes:
                continue
            kept_txs.add(fid)
        else:
            if pid and pid not in kept_txs and pid not in kept_genes:
                continue
        tchr, ts1, te1, tstr = lifted
        new_cols = [tchr, cols[1], ftype, str(ts1), str(te1), cols[5], tstr, cols[7], cols[8]]
        out_lines.append("\t".join(new_cols))
    out_gff.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return {
        "n_source_genes": n_total_genes,
        "n_lifted_genes": len(kept_genes),
        "n_lifted_transcripts": len(kept_txs),
    }


def _convert_miniprot_gff_for_gffcompare(mp_gff: Path, out_gff: Path) -> int:
    """Ensure miniprot --gff output carries explicit exon rows alongside mRNA/CDS for gffcompare."""
    out_lines = ["##gff-version 3"]
    n_mrna = 0
    ex_idx = 0
    for ln in mp_gff.read_text(encoding="utf-8").splitlines():
        if not ln or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        if len(cols) < 9:
            continue
        if cols[2] == "mRNA":
            n_mrna += 1
            attrs = _parse_gff_attrs(cols[8])
            mid = attrs.get("ID", f"mp_mrna_{n_mrna}")
            gid = f"gene_{mid}"
            g_cols = [cols[0], cols[1], "gene", cols[3], cols[4], cols[5], cols[6], ".", f"ID={gid}{GFF_ATTR_SEP}gene_biotype=protein_coding"]
            m_cols = [cols[0], cols[1], "mRNA", cols[3], cols[4], cols[5], cols[6], ".", f"ID={mid}{GFF_ATTR_SEP}Parent={gid}"]
            out_lines.append("\t".join(g_cols))
            out_lines.append("\t".join(m_cols))
        elif cols[2] == "CDS":
            ex_idx += 1
            attrs = _parse_gff_attrs(cols[8])
            pid = attrs.get("Parent", "")
            e_cols = [cols[0], cols[1], "exon", cols[3], cols[4], ".", cols[6], ".", f"ID=mp_exon_{ex_idx}{GFF_ATTR_SEP}Parent={pid}"]
            c_cols = [cols[0], cols[1], "CDS", cols[3], cols[4], cols[5], cols[6], cols[7], f"ID=mp_cds_{ex_idx}{GFF_ATTR_SEP}Parent={pid}"]
            out_lines.append("\t".join(e_cols))
            out_lines.append("\t".join(c_cols))
    out_gff.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return n_mrna


def _parse_gffcompare_stats(stats_path: Path) -> dict[str, Any]:
    levels: dict[str, dict[str, float]] = {}
    rx = re.compile(r"^\s*(Base|Exon|Intron|Intron chain|Transcript|Locus)\s+level:\s*([0-9.]+)\s*\|\s*([0-9.]+)")
    missed_extra: dict[str, str] = {}
    for ln in stats_path.read_text(encoding="utf-8").splitlines():
        m = rx.match(ln)
        if m:
            lvl = m.group(1).lower().replace(" ", "_")
            sn = float(m.group(2))
            pr = float(m.group(3))
            f1 = round(2.0 * sn * pr / (sn + pr), 2) if (sn + pr) > 0 else 0.0
            levels[lvl] = {
                "sensitivity_pct": sn,
                "precision_pct": pr,
                "f1_pct": f1,
            }
        elif any(
            k in ln
            for k in ("Missed exons:", "Novel exons:", "Missed introns:", "Novel introns:", "Missed loci:", "Novel loci:", "Matching intron chains:", "Matching transcripts:", "Matching loci:")
        ):
            k, _, v = ln.partition(":")
            missed_extra[k.strip().lower().replace(" ", "_")] = v.strip()
    return {"levels": levels, "counts_summary": missed_extra}


def main() -> int:
    default_stage = Path(os.environ.get("FOCALOOP_BENCH_STAGE", "./benchmarks/stage")) / "taxon1_scer"
    default_rfam = Path(os.environ.get("FOCALOOP_RFAM_DIR", "./vgp_assets/rfam"))
    default_out = REPO_ROOT / "benchmarks" / "results" / "taxon1_yeast_v050_geneloop_and_compleasm.json"

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--focaloop-repo", type=Path, default=REPO_ROOT)
    ap.add_argument("--stage-dir", type=Path, default=default_stage)
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--rfam-dir", type=Path, default=default_rfam)
    ap.add_argument("--s288c-gff", type=Path, default=None, help="Optional pre-staged GCF_000146045.2 genomic GFF3")
    ap.add_argument("--out-json", type=Path, default=default_out)
    ap.add_argument("--container-image", default="ghcr.io/nekrut/focaloop:0.5.1")
    ap.add_argument("--require-clean-git", action="store_true")
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()

    repo = args.focaloop_repo.resolve()
    stage_dir = args.stage_dir.resolve()
    work_dir = (args.work_dir or (stage_dir / "work_v051")).resolve()
    rfam_dir = args.rfam_dir.resolve() if args.rfam_dir else None
    out_json = args.out_json.resolve()

    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(os.environ.get("TMPDIR") or (work_dir / "tmp")).resolve()
    tmp_root.mkdir(parents=True, exist_ok=True)

    mount_paths = [stage_dir, work_dir, tmp_root]
    if rfam_dir and rfam_dir.exists():
        mount_paths.append(rfam_dir)
    if args.s288c_gff and args.s288c_gff.exists():
        mount_paths.append(args.s288c_gff.resolve())
    mount_roots = _mount_roots_for_paths(mount_paths)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo)
    env["TMPDIR"] = str(tmp_root)
    if rfam_dir and rfam_dir.is_dir():
        env["GENELOOP_RFAM_DIR"] = str(rfam_dir)
        env["FOCALOOP_RFAM_DIR"] = str(rfam_dir)

    py_bin = "python" if args.container_image else sys.executable
    prov_block = _build_provenance(repo, args.container_image, mount_roots, env, require_clean_git=args.require_clean_git)

    ref_gz = stage_dir / "GCF_000146045.2_ref.fna.gz"
    scer_fa = stage_dir / "scer_primary.fa"
    asm_state_arc = stage_dir / "scer_r104.focaloop.tar.zst"
    for req_p in (ref_gz, scer_fa, asm_state_arc):
        if not req_p.is_file():
            raise FileNotFoundError(f"Required staged input not found: {req_p}")

    ref_fa = work_dir / "S288C_ref.fna"
    with gzip.open(ref_gz, "rb") as fi, open(ref_fa, "wb") as fo:
        shutil.copyfileobj(fi, fo)

    # Fetch official GCF_000146045.2 R64 genomic GFF3 from NCBI RefSeq HTTPS if not passed explicitly
    s288c_gff_plain = work_dir / "GCF_000146045.2_R64_genomic.gff"
    if args.s288c_gff and args.s288c_gff.is_file():
        src_gff = args.s288c_gff.resolve()
        if src_gff.name.endswith(".gz"):
            with gzip.open(src_gff, "rb") as fi, open(s288c_gff_plain, "wb") as fo:
                shutil.copyfileobj(fi, fo)
        else:
            shutil.copy2(src_gff, s288c_gff_plain)
    elif not s288c_gff_plain.is_file():
        print("[taxon1] Fetching official GCF_000146045.2 R64 genomic GFF3 from NCBI RefSeq HTTPS...", flush=True)
        fetch_code = (
            "import gzip, pathlib, shutil, sys\n"
            "from focaloop.ncbi_ref import fetch_ncbi_assembly\n"
            "dest = pathlib.Path(sys.argv[1])\n"
            "out_gff = pathlib.Path(sys.argv[2])\n"
            "res = fetch_ncbi_assembly('GCF_000146045.2', dest, need_annotation=True)\n"
            "g = pathlib.Path(res['gff'])\n"
            "if g.name.endswith('.gz'):\n"
            "    with gzip.open(g, 'rb') as fi, open(out_gff, 'wb') as fo:\n"
            "        shutil.copyfileobj(fi, fo)\n"
            "else:\n"
            "    shutil.copy2(g, out_gff)\n"
        )
        _run_timed_cmd(
            [py_bin, "-c", fetch_code, str(work_dir / "ncbi_s288c_ref"), str(s288c_gff_plain)],
            env,
            repo,
            mount_roots,
            args.container_image,
            rfam_dir,
        )

    # 1. Ensure saccharomycetes_odb12 lineage is downloaded, then run LIVE genome Compleasm (no cache shortcuts!)
    mb_dl = work_dir / "compleasm_downloads"
    mb_dl.mkdir(parents=True, exist_ok=True)
    lineage = "saccharomycetes_odb12"
    if not (mb_dl / lineage).exists():
        # Reuse already-downloaded lineage directory from sibling work_v050 if available to avoid extra network roundtrip
        prev_dl = stage_dir / "work_v050" / "compleasm_downloads" / lineage
        if prev_dl.is_dir():
            shutil.copytree(prev_dl, mb_dl / lineage)
        else:
            _run_timed_cmd(
                ["compleasm", "download", lineage, "-L", str(mb_dl)],
                env,
                repo,
                mount_roots,
                args.container_image,
                rfam_dir,
            )

    compleasm_results: dict[str, Any] = {"lineage": lineage}
    for label, fa in (("assemblyloop_scer_primary", scer_fa), ("ref_S288C", ref_fa)):
        print(f"[taxon1] Running live genome Compleasm ({lineage}) on {label}...", flush=True)
        od = work_dir / f"compleasm_{label}"
        shutil.rmtree(od, ignore_errors=True)
        t_comp = _run_timed_cmd(
            ["compleasm", "run", "-a", str(fa), "-o", str(od), "-l", lineage, "-L", str(mb_dl), "-t", str(args.threads)],
            env,
            repo,
            mount_roots,
            args.container_image,
            rfam_dir,
        )
        st = parse_compleasm_summary(od / "summary.txt")
        st["wall_s"] = t_comp["wall_s"]
        st["cpu_s"] = t_comp["cpu_s"]
        st["peak_rss_mib"] = t_comp["peak_rss_mib"]
        st["cgroup_memory_peak_mib"] = t_comp["cgroup_memory_peak_mib"]
        compleasm_results[label] = st

    def _run_geneloop_target(target_label: str, genome_fa: Path) -> tuple[dict[str, Any], Path]:
        print(f"[taxon1] Running live GeneLoop v0.5.1 on {target_label}...", flush=True)
        gl_dir = work_dir / f"geneloop_{target_label}"
        shutil.rmtree(gl_dir, ignore_errors=True)
        gl_dir.mkdir(parents=True, exist_ok=True)
        gl_cmd = [
            py_bin,
            "-m",
            "focaloop.cli",
            "geneloop",
            "--genome",
            str(genome_fa),
            "--clade",
            "fungi",
            "--mode",
            "fast_evidence",
            "--orphan-orf-scout",
            "--structural-ncrna",
            "on",
            "--protein-source",
            "ncbi",
            "--protein-query",
            "Saccharomycetaceae",
            "--protein-max-species",
            "2",
            "--exclude-genus",
            "Saccharomyces",
            "--sra-accessions",
            "SRR8594129,SRR8594130",
            "--threads",
            str(args.threads),
            "--state-dir",
            str(gl_dir / "gl_state"),
            "--state-archive",
            str(gl_dir / f"{target_label}.focaloop.tar.zst"),
            "--out-gff3",
            str(gl_dir / "genes.gff3"),
            "--out-proteins",
            str(gl_dir / "proteins.faa"),
            "--out-gtf",
            str(gl_dir / "transcripts.gtf"),
            "--out-summary",
            str(gl_dir / "geneloop_summary.tsv"),
            "--out-report",
            str(gl_dir / "geneloop_report.html"),
        ]
        if rfam_dir and rfam_dir.is_dir():
            gl_cmd.extend(["--rfam-dir", str(rfam_dir)])
        t_gl = _run_timed_cmd(gl_cmd, env, repo, mount_roots, args.container_image, rfam_dir)
        gl_meta = json.loads((gl_dir / "gl_state" / "focaloop_state.json").read_text(encoding="utf-8"))
        sum_kv: dict[str, str] = {}
        if (gl_dir / "geneloop_summary.tsv").is_file():
            for ln in (gl_dir / "geneloop_summary.tsv").read_text(encoding="utf-8").splitlines()[1:]:
                if "\t" in ln:
                    k, v = ln.split("\t", 1)
                    sum_kv[k.strip()] = v.strip()

        single_exon_lt600 = _count_single_exon_lt600(gl_dir / "genes.gff3")
        longest_faa = gl_dir / "proteins_longest_isoform.faa"
        iso_counts = _write_longest_isoform_proteome(gl_dir / "genes.gff3", gl_dir / "proteins.faa", longest_faa)

        prot_all_od = gl_dir / "compleasm_proteome_all_transcripts"
        t_pa = _run_timed_cmd(
            [
                "compleasm",
                "protein",
                "-p",
                str(gl_dir / "proteins.faa"),
                "-o",
                str(prot_all_od),
                "-l",
                lineage,
                "-L",
                str(mb_dl),
                "-t",
                str(args.threads),
            ],
            env,
            repo,
            mount_roots,
            args.container_image,
            rfam_dir,
        )
        prot_all = parse_compleasm_summary(prot_all_od / "summary.txt")
        prot_all["wall_s"] = t_pa["wall_s"]

        prot_long_od = gl_dir / "compleasm_proteome_longest_isoform"
        t_pl = _run_timed_cmd(
            [
                "compleasm",
                "protein",
                "-p",
                str(longest_faa),
                "-o",
                str(prot_long_od),
                "-l",
                lineage,
                "-L",
                str(mb_dl),
                "-t",
                str(args.threads),
            ],
            env,
            repo,
            mount_roots,
            args.container_image,
            rfam_dir,
        )
        prot_longest = parse_compleasm_summary(prot_long_od / "summary.txt")
        prot_longest["wall_s"] = t_pl["wall_s"]

        payload = {
            "wall_s": t_gl["wall_s"],
            "cpu_s": t_gl["cpu_s"],
            "peak_rss_mib": t_gl["peak_rss_mib"],
            "cgroup_memory_peak_mib": t_gl["cgroup_memory_peak_mib"],
            "summary_metrics": sum_kv,
            "biotypes": gl_meta.get("summary", {}),
            "single_exon_cds_lt_600bp": single_exon_lt600,
            "isoform_deduplication_counts": iso_counts,
            "proteome_compleasm_saccharomycetes": prot_all,
            "proteome_compleasm_longest_isoform_saccharomycetes": prot_longest,
            "stop_reason": sum_kv.get("streaming_stop_reason"),
        }
        return payload, gl_dir

    # 2. GeneLoop on AssemblyLoop scer_primary.fa
    gl_scer_payload, gl_scer_dir = _run_geneloop_target("scer_primary", scer_fa)

    # 3. GeneLoop on S288C_ref.fna + gffcompare against official GCF_000146045.2 R64 genomic GFF3
    gl_s288c_payload, gl_s288c_dir = _run_geneloop_target("s288c_ref", ref_fa)
    gffcmp_dir = work_dir / "gffcompare_s288c"
    shutil.rmtree(gffcmp_dir, ignore_errors=True)
    gffcmp_dir.mkdir(parents=True, exist_ok=True)

    print("[taxon1] Running gffcompare against GCF_000146045.2 R64 reference truth (direct S288C + lifted scer_primary)...", flush=True)
    t_gffc_all = _run_timed_cmd(
        [
            "gffcompare",
            "-r",
            str(s288c_gff_plain),
            "-o",
            str(gffcmp_dir / "all_features"),
            str(gl_s288c_dir / "genes.gff3"),
        ],
        env,
        repo,
        mount_roots,
        args.container_image,
        rfam_dir,
    )
    gffcmp_all = _parse_gffcompare_stats(gffcmp_dir / "all_features.stats")
    gffcmp_all["wall_s"] = t_gffc_all["wall_s"]

    ref_coding_gff = gffcmp_dir / "ref_R64_protein_coding.gff3"
    pred_coding_gff = gffcmp_dir / "pred_s288c_protein_coding.gff3"
    ref_cod_counts = _extract_protein_coding_gff3(s288c_gff_plain, ref_coding_gff)
    pred_cod_counts = _extract_protein_coding_gff3(gl_s288c_dir / "genes.gff3", pred_coding_gff)
    t_gffc_cod = _run_timed_cmd(
        [
            "gffcompare",
            "-r",
            str(ref_coding_gff),
            "-o",
            str(gffcmp_dir / "protein_coding"),
            str(pred_coding_gff),
        ],
        env,
        repo,
        mount_roots,
        args.container_image,
        rfam_dir,
    )
    gffcmp_coding = _parse_gffcompare_stats(gffcmp_dir / "protein_coding.stats")
    gffcmp_coding["wall_s"] = t_gffc_cod["wall_s"]
    gffcmp_coding["reference_protein_coding_counts"] = ref_cod_counts
    gffcmp_coding["predicted_protein_coding_counts"] = pred_cod_counts

    gl_s288c_payload["gffcompare_vs_GCF_000146045_2_R64"] = {
        "reference_accession": "GCF_000146045.2",
        "all_features": gffcmp_all,
        "protein_coding_loci": gffcmp_coding,
    }

    # 3b. Project chained AssemblyLoop scer_primary.fa annotation onto S288C via minimap2 -cx asm5 PAF liftover + miniprot
    lift_dir = work_dir / "gffcompare_scer_primary_lifted_to_s288c"
    shutil.rmtree(lift_dir, ignore_errors=True)
    lift_dir.mkdir(parents=True, exist_ok=True)
    paf_path = lift_dir / "scer_primary_to_s288c.paf"
    t_mm2 = _run_timed_cmd(
        ["minimap2", "-cx", "asm5", "-t", str(args.threads), str(ref_fa), str(scer_fa)],
        env,
        repo,
        mount_roots,
        args.container_image,
        rfam_dir,
    )
    paf_path.write_text(t_mm2["stdout"], encoding="utf-8")
    lifted_all_gff = lift_dir / "scer_primary_lifted_all.gff3"
    lift_counts = _liftover_gff3_via_paf(paf_path, gl_scer_dir / "genes.gff3", lifted_all_gff)
    lifted_coding_gff = lift_dir / "scer_primary_lifted_protein_coding.gff3"
    lifted_cod_counts = _extract_protein_coding_gff3(lifted_all_gff, lifted_coding_gff)

    _run_timed_cmd(
        ["gffcompare", "-r", str(s288c_gff_plain), "-o", str(lift_dir / "paf_liftover_all"), str(lifted_all_gff)],
        env,
        repo,
        mount_roots,
        args.container_image,
        rfam_dir,
    )
    _run_timed_cmd(
        ["gffcompare", "-r", str(ref_coding_gff), "-o", str(lift_dir / "paf_liftover_coding"), str(lifted_coding_gff)],
        env,
        repo,
        mount_roots,
        args.container_image,
        rfam_dir,
    )
    lift_gffc_all = _parse_gffcompare_stats(lift_dir / "paf_liftover_all.stats")
    lift_gffc_cod = _parse_gffcompare_stats(lift_dir / "paf_liftover_coding.stats")
    lift_gffc_cod["lifted_protein_coding_counts"] = lifted_cod_counts

    mp_raw_gff = lift_dir / "scer_primary_proteins_miniprot_raw.gff3"
    t_mp = _run_timed_cmd(
        [
            "miniprot",
            "-t",
            str(args.threads),
            "--gff",
            str(ref_fa),
            str(gl_scer_dir / "proteins_longest_isoform.faa"),
        ],
        env,
        repo,
        mount_roots,
        args.container_image,
        rfam_dir,
    )
    mp_raw_gff.write_text(t_mp["stdout"], encoding="utf-8")
    mp_cmp_gff = lift_dir / "scer_primary_proteins_miniprot.gff3"
    n_mp_mrna = _convert_miniprot_gff_for_gffcompare(mp_raw_gff, mp_cmp_gff)
    _run_timed_cmd(
        ["gffcompare", "-r", str(ref_coding_gff), "-o", str(lift_dir / "miniprot_projected_coding"), str(mp_cmp_gff)],
        env,
        repo,
        mount_roots,
        args.container_image,
        rfam_dir,
    )
    mp_gffc_cod = _parse_gffcompare_stats(lift_dir / "miniprot_projected_coding.stats")
    mp_gffc_cod["n_projected_proteins"] = n_mp_mrna

    gl_scer_payload["projected_onto_S288C_gffcompare_vs_R64"] = {
        "reference_accession": "GCF_000146045.2",
        "paf_asm5_coordinate_liftover": {
            "liftover_counts": lift_counts,
            "all_features": lift_gffc_all,
            "protein_coding_loci": lift_gffc_cod,
        },
        "miniprot_spliced_protein_projection": mp_gffc_cod,
    }

    # 4. Warm non-inferential AssemblyLoop query on scer_r104.focaloop.tar.zst
    q_dir = work_dir / "asm_query_v051"
    shutil.rmtree(q_dir, ignore_errors=True)
    q_dir.mkdir(parents=True, exist_ok=True)
    t_q = _run_timed_cmd(
        [
            py_bin,
            "-m",
            "focaloop.cli",
            "query",
            "--state",
            str(asm_state_arc),
            "--mode",
            "decon",
            "--contrast",
            "decon:all",
            "--out-table",
            str(q_dir / "decon.tsv"),
            "--out-verdict",
            str(q_dir / "decon_verdict.json"),
            "--out-fasta",
            str(q_dir / "decon_curated.fa"),
        ],
        env,
        repo,
        mount_roots,
        args.container_image,
        rfam_dir,
    )
    asm_verdict = json.loads((q_dir / "decon_verdict.json").read_text(encoding="utf-8"))
    inner_verdict = asm_verdict.get("verdict") if isinstance(asm_verdict.get("verdict"), dict) else asm_verdict
    assert inner_verdict.get("holdout_kind") == "non_inferential", (
        f"Expected holdout_kind=='non_inferential', got {inner_verdict.get('holdout_kind')!r}"
    )
    assert inner_verdict.get("confirmed") is None, f"Expected confirmed is None, got {inner_verdict.get('confirmed')!r}"

    report = {
        "version": prov_block["focaloop_version"],
        "focaloop_version": prov_block["focaloop_version"],
        "provenance": prov_block,
        "compleasm_saccharomycetes": compleasm_results,
        "geneloop_v050": gl_scer_payload,
        "geneloop_v051_scer_primary": gl_scer_payload,
        "geneloop_v051_s288c_truth_eval": gl_s288c_payload,
        "assemblyloop_warm_query_v050": {
            "wall_s": t_q["wall_s"],
            "cpu_s": t_q["cpu_s"],
            "peak_rss_mib": t_q["peak_rss_mib"],
            "holdout_kind": inner_verdict.get("holdout_kind"),
            "confirmed": inner_verdict.get("confirmed"),
            "alpha_allocated": inner_verdict.get("alpha_allocated"),
            "alpha_wealth_after": inner_verdict.get("alpha_wealth_after"),
            "verdict": asm_verdict,
        },
    }
    write_benchmark_json(out_json, report, repo)
    print(f"[done] Wrote {out_json.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
