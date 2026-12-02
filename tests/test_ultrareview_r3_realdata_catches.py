"""Regression tests for real-data catches uncovered during clean-SHA v0.5.1 benchmark execution."""

from __future__ import annotations

import ctypes
import gzip
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import threading

import numpy as np

from focaloop.malariavar import genome as G
from focaloop.malariavar import varloop_giab as VG
from focaloop.metaloop.runner import SampleReadInput, _qname_stem, _SampleWaveStreamState
from focaloop.metaloop.shotgun import MetaHostStatsC, load_meta_core


def test_metaloop_hyphenated_mate_qnames_and_multiline_fasta_waves(tmp_path: Path) -> None:
    # 1. Hyphenated -1/-2 and dotted .1/.2 mate QNAME stems match in both Python and C99
    assert _qname_stem("@ERR2715528.1-M01234:56:0000-A1B2:1:1101:15234:2695-1\n") == (
        "ERR2715528.1-M01234:56:0000-A1B2:1:1101:15234:2695"
    )
    assert _qname_stem("@ERR2715528.1-M01234:56:0000-A1B2:1:1101:15234:2695-1\n") == _qname_stem(
        "@ERR2715528.1-M01234:56:0000-A1B2:1:1101:15234:2695-2\n"
    )

    r1_fq = tmp_path / "mgnify_R1.fastq.gz"
    r2_fq = tmp_path / "mgnify_R2.fastq.gz"
    seq = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
    qual = "I" * len(seq)
    with gzip.open(r1_fq, "wt", encoding="utf-8") as f1, gzip.open(r2_fq, "wt", encoding="utf-8") as f2:
        for i in range(12):
            f1.write(f"@ERR2715528.{i}-FLOW:1:1101:100:{2000 + i}-1\n{seq}\n+\n{qual}\n")
            f2.write(f"@ERR2715528.{i}-FLOW:1:1101:100:{2000 + i}-2\n{seq}\n+\n{qual}\n")

    lib, _ = load_meta_core()
    st_c = MetaHostStatsC()
    rc = lib.meta_deplete_host_fastq(
        str(r1_fq).encode("utf-8"),
        str(r2_fq).encode("utf-8"),
        None,
        None,
        None,
        0,
        0,
        0,
        0.0,
        ctypes.byref(st_c),
    )
    assert rc == 0
    assert int(st_c.total_reads) == 12

    st_pe = _SampleWaveStreamState(SampleReadInput(sample_id="s_pe", r1=r1_fq, r2=r2_fq), tmp_path / "waves_pe", 0)
    st_pe.advance_to_fraction(1.0)
    assert st_pe.total_records == 12

    # 2. Multi-line FASTA amplicon input (e.g. MGnify ITS DRR010481_SE.fasta) streams cleanly across waves
    fa_in = tmp_path / "its_reads.fasta"
    fa_in.write_text(
        ">DRR010481.1 length=60\nACGTACGTACGTACGTACGT\nACGTACGTACGTACGTACGT\nACGTACGTACGTACGTACGT\n"
        ">DRR010481.2 length=40\nTGCATGCATGCATGCATGCA\nTGCATGCATGCATGCATGCA\n",
        encoding="utf-8",
    )
    st_fa = _SampleWaveStreamState(SampleReadInput(sample_id="s_fa", r1=fa_in, r2=None), tmp_path / "waves_fa", 0)
    st_fa.advance_to_fraction(1.0)
    assert st_fa.total_records == 2
    with gzip.open(st_fa.disc_r1, "rt", encoding="utf-8") as fh:
        lines = [ln.rstrip("\n") for ln in fh]
    assert len(lines) == 8
    assert lines[0].startswith("@DRR010481.1")
    assert len(lines[1]) == 60 and len(lines[3]) == 60
    assert lines[4].startswith("@DRR010481.2")
    assert len(lines[5]) == 40 and len(lines[7]) == 40


def test_variationloop_http206_midchunk_retry_resumes_exact_offset_and_parallel_windows(tmp_path: Path) -> None:
    payload = bytes((i * 31 + 7) & 0xFF for i in range(2_500_000))
    calls_made: list[tuple[int, int]] = []

    class _PartialDropHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            rng_hdr = self.headers.get("Range", "")
            assert rng_hdr.startswith("bytes=")
            s_str, e_str = rng_hdr[len("bytes=") :].split("-", 1)
            s_i, e_i = int(s_str), int(e_str)
            calls_made.append((s_i, e_i))
            chunk = payload[s_i : e_i + 1]
            self.send_response(206)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Range", f"bytes {s_i}-{e_i}/{len(payload)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            # Drop mid-stream AFTER > 512 KiB (> 2 iter_content 256 KiB chunks already flushed to write_fn!)
            if len(calls_made) == 1:
                self.wfile.write(chunk[:1_300_000])
                self.wfile.flush()
                return
            self.wfile.write(chunk)
            self.wfile.flush()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    srv = HTTPServer(("127.0.0.1", 0), _PartialDropHandler)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    try:
        buf = bytearray()
        url = f"http://127.0.0.1:{srv.server_port}/test.cram"
        n_got = VG._fetch_remote_range_chunked(
            url, 100, 2_000_100, buf.extend, max_chunk=2 << 20, tries=3, disallow_loopback=False, allow_private=True
        )
        assert n_got == 2_000_000
        assert bytes(buf) == payload[100:2_000_100]
        assert len(calls_made) == 2
        assert calls_made[0] == (100, 2_000_099)
        assert calls_made[1][0] in (100 + 1_048_576, 100 + 1_300_000) and calls_made[1][1] == 2_000_099
    finally:
        srv.shutdown()
        srv.server_close()

    # Verify multi-worker active-window reassembly matches single-worker bit-for-bit
    rng = np.random.default_rng(2026)
    ref_seq = "".join(rng.choice(np.array(list("ACGT")), size=160_000))
    fa = tmp_path / "ref.fa"
    fa.write_text(">chr_p\n" + ref_seq + "\n", encoding="ascii")
    g = G.from_fasta(fa)
    p = VG.DiploidParams(ploidy="diploid")
    with VG.PagedContigAccumulator(g, p) as acc:
        sam = ["@HD\tVN:1.6\n", "@SQ\tSN:chr_p\tLN:160000\n"]
        rid = 0
        for pos0 in [1500 + i * 2100 for i in range(70)]:
            for _ in range(10):
                rid += 1
                sam.append(f"r{rid}\t0\tchr_p\t{pos0 - 49}\t60\t150M\t*\t0\t0\t{ref_seq[pos0-50:pos0+100]}\t{'I'*150}\n")
                rid += 1
                s_del = ref_seq[pos0 - 50 : pos0] + ref_seq[pos0 + 2 : pos0 + 102]
                sam.append(f"r{rid}\t0\tchr_p\t{pos0 - 49}\t60\t50M2D100M\t*\t0\t0\t{s_del}\t{'I'*150}\n")
        acc.feed_bytes("".join(sam).encode("ascii"))
        acc.sort_all_reads()
        c_seq = VG.call_contig_diploid(g, acc, 0, p, free_after=False, asm_workers=1)
        c_par = VG.call_contig_diploid(g, acc, 0, p, free_after=False, asm_workers=4)
        assert len(c_seq) >= 65
        assert c_seq == c_par


def test_variationloop_cli_manifest_local_path_flags(tmp_path: Path) -> None:
    from focaloop.cli import build_parser

    parser = build_parser()
    a_allow = parser.parse_args(
        [
            "variationloop",
            "--analysis-mode",
            "focused_cram",
            "--manifest",
            str(tmp_path / "m.tsv"),
            "--allow-local-manifest-paths",
            "--state-dir",
            str(tmp_path / "st"),
            "--out-variants",
            str(tmp_path / "v.tsv"),
            "--out-report",
            str(tmp_path / "r.html"),
        ]
    )
    assert a_allow.allow_local_manifest_paths is True
    assert a_allow.disallow_local_manifest_paths is False

    a_disallow = parser.parse_args(
        [
            "variationloop",
            "--manifest",
            str(tmp_path / "m.tsv"),
            "--disallow-local-manifest-paths",
            "--state-dir",
            str(tmp_path / "st"),
            "--out-variants",
            str(tmp_path / "v.tsv"),
            "--out-report",
            str(tmp_path / "r.html"),
        ]
    )
    assert a_disallow.disallow_local_manifest_paths is True
    assert a_disallow.allow_local_manifest_paths is False
