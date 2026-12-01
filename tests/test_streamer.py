"""3-tier resolver, byte-accounted block reader, holdout partitioning, residual spans."""

from __future__ import annotations

import gzip
import os
import stat
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from focaloop.state import FocaloopStateStore
from focaloop.streamer import (
    FastqBlockReader,
    HttpRangeSource,
    LocalFileSource,
    coalesce_residual_spans,
    ena_fastq_urls,
    is_holdout_block,
    XsraSource,
    open_source,
    resolve_tiers,
    s3_odp_url,
    xsra_argv,
)

from .conftest import BLUEPRINTS

FQ = BLUEPRINTS / "panexpr" / "test-data" / "ctrl1.fastq.gz"


def test_resolver_orders_three_tiers() -> None:
    plans = resolve_tiers("ERR1234567", layout="PE", cram_url="https://example.org/ERR1234567.cram")
    assert [p.tier for p in plans] == ["cram_range", "s3_odp_spot", "ena_https_range"]
    assert plans[1].urls == ("https://sra-pub-run-odp.s3.amazonaws.com/sra/ERR1234567/ERR1234567",)
    assert ena_fastq_urls("ERR1234567") == [
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/ERR123/007/ERR1234567/ERR1234567_1.fastq.gz",
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/ERR123/007/ERR1234567/ERR1234567_2.fastq.gz",
    ]
    assert ena_fastq_urls("SRR123456", "SE") == ["https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR123/SRR123456/SRR123456.fastq.gz"]
    assert "/045/" in ena_fastq_urls("SRR12345645")[0]
    assert [p.tier for p in resolve_tiers("DRR000001")] == ["s3_odp_spot", "ena_https_range"]
    with pytest.raises(ValueError):
        resolve_tiers("not_an_accession")


def test_local_gzip_blocks_account_every_byte_and_record() -> None:
    rd = FastqBlockReader(LocalFileSource(FQ), "ctrl1", block_bytes=4096, holdout_fraction=0.25)
    blocks = list(rd)
    assert rd.consumed_bytes == FQ.stat().st_size == blocks[-1].byte_end
    assert [b.byte_start for b in blocks[1:]] == [b.byte_end for b in blocks[:-1]]
    with gzip.open(FQ, "rt") as fh:
        n_records = sum(1 for _ in fh) // 4
    assert sum(len(b.reads) for b in blocks) == n_records == rd.reads_emitted
    assert {b.partition for b in blocks} == {"discovery", "holdout"}
    expected = ["holdout" if is_holdout_block("ctrl1", i, 0.25) else "discovery" for i in range(len(blocks))]
    assert [b.partition for b in blocks] == expected


def test_plain_fastq_and_holdout_determinism(tmp_path: Path) -> None:
    plain = tmp_path / "x.fastq"
    with gzip.open(FQ, "rb") as fh:
        plain.write_bytes(fh.read())
    rd = FastqBlockReader(open_source(plain)[0], "x", block_bytes=1000, holdout_fraction=0.0)
    blocks = list(rd)
    assert all(b.partition == "discovery" for b in blocks)
    assert sum(len(b.reads) for b in blocks) == plain.read_text().count("\n+\n")
    split = [is_holdout_block("SRR1", i, 0.10) for i in range(5000)]
    assert split == [is_holdout_block("SRR1", i, 0.10) for i in range(5000)]
    assert 0.08 < sum(split) / 5000 < 0.12


class _RangeHandler(SimpleHTTPRequestHandler):
    def log_message(self, *a) -> None:  # silence
        pass

    def do_GET(self) -> None:  # minimal RFC 7233 single-range support
        path = Path(self.translate_path(self.path))
        data = path.read_bytes()
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            a, b = rng[6:].split("-")
            a, b = int(a), min(int(b), len(data) - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
            body = data[a:b + 1]
        else:
            self.send_response(200)
            body = data
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_http_206_range_source_matches_local_reader() -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(_RangeHandler, directory=str(FQ.parent)))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/{FQ.name}"
        src = open_source(url)[0]
        assert isinstance(src, HttpRangeSource) and src.total_bytes == FQ.stat().st_size
        remote = list(FastqBlockReader(src, "ctrl1", block_bytes=8192))
        local = list(FastqBlockReader(LocalFileSource(FQ), "ctrl1", block_bytes=8192))
        assert [b.reads for b in remote] == [b.reads for b in local]
        assert src.bytes_read == FQ.stat().st_size and src.requests_made == len(remote)
    finally:
        srv.shutdown()


def test_residual_spans_coalesce_and_persist(tmp_path: Path) -> None:
    store = FocaloopStateStore(tmp_path)
    seq = "ACGT" * 20
    spans = coalesce_residual_spans("r1", "local_file", [(0, 100, seq), (150, 300, seq), (400_000, 400_100, seq)],
                                    merge_gap_bytes=65536, store=store)
    assert [(s.byte_start, s.byte_end, s.n_reads) for s in spans] == [(0, 300, 2), (400_000, 400_100, 1)]
    assert store.read("residual_spans").num_rows == 2


def _fake_xsra(bindir: Path, body: str) -> Path:
    bindir.mkdir(parents=True, exist_ok=True)
    exe = bindir / "xsra"
    exe.write_text("#!/bin/sh\n" + body)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe


def test_tier2_odp_url_and_full_quality_argv() -> None:
    assert s3_odp_url("SRR27592687") == "https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR27592687/SRR27592687"
    argv = xsra_argv("SRR27592687")
    assert argv == ["xsra", "dump", "-Q", "--skip-technical", "-P", "https", "SRR27592687"]
    assert "-Q" in argv  # full Illumina qualities, never SRA-lite '?'
    assert "--skip-technical" in argv
    with pytest.raises(ValueError):
        s3_odp_url("not_a_run")


def test_open_source_prefers_xsra_on_path(tmp_path: Path, monkeypatch) -> None:
    fq = tmp_path / "plain.fastq"
    fq.write_bytes(gzip.decompress(FQ.read_bytes()))
    log = tmp_path / "argv.txt"
    _fake_xsra(tmp_path / "bin", f'echo "$@" > {log}\ncat {fq}\n')
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    (src,) = open_source("SRR27592687")
    assert isinstance(src, XsraSource) and src.tier == "s3_odp_spot"
    rd = FastqBlockReader(src, "SRR27592687", block_bytes=4096, holdout_fraction=0.0)
    n = sum(len(b.reads) for b in rd)
    assert log.read_text().split() == ["dump", "-Q", "--skip-technical", "-P", "https", "SRR27592687"]
    assert rd.exhausted and src.total_bytes == fq.stat().st_size == rd.consumed_bytes
    ref = FastqBlockReader(LocalFileSource(fq), "x", block_bytes=4096, holdout_fraction=0.0)
    assert n == sum(len(b.reads) for b in ref) > 0


@pytest.mark.parametrize("body", [None, "echo 'error: lite-only object' >&2\nexit 3\n"])
def test_open_source_falls_back_to_ena(tmp_path: Path, monkeypatch, body) -> None:
    import focaloop.streamer as st_mod

    if body is None:
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))  # no xsra anywhere
    else:
        _fake_xsra(tmp_path / "bin", body)
        monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setattr(st_mod, "resolve_ena_fastq_urls", lambda acc, **kw: [])
    monkeypatch.setattr(HttpRangeSource, "_probe_size", lambda self: 1234)  # no network in tests

    # Default layout='auto' probes paired-end _1/_2 first so PE accessions do not 404 on <acc>.fastq.gz
    srcs_auto = open_source("SRR123456")
    assert [type(s) for s in srcs_auto] == [HttpRangeSource, HttpRangeSource]
    assert [s.url for s in srcs_auto] == ena_fastq_urls("SRR123456", "PE")

    # Explicit layout='SE' or 404 on _1.fastq.gz falls back cleanly to single-end <acc>.fastq.gz
    srcs_se = open_source("SRR123456", layout="SE")
    assert [s.url for s in srcs_se] == ena_fastq_urls("SRR123456", "SE")

    def _probe_se_only(self) -> int:
        if self.url.endswith("_1.fastq.gz") or self.url.endswith("_2.fastq.gz"):
            raise RuntimeError("HTTP 404 Not Found")
        return 1234

    monkeypatch.setattr(HttpRangeSource, "_probe_size", _probe_se_only)
    srcs_fb = open_source("SRR123456", layout="auto")
    assert [s.url for s in srcs_fb] == ena_fastq_urls("SRR123456", "SE")


def test_http_range_guards_against_200_ignore_range_and_missing_length() -> None:
    payload = FQ.read_bytes()

    class _IgnoreRangeHandler(SimpleHTTPRequestHandler):
        bytes_sent = 0

        def log_message(self, *a) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            _IgnoreRangeHandler.bytes_sent += len(payload)
            self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _IgnoreRangeHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/file.fq.gz"
        with pytest.raises(RuntimeError, match="ignored Range"):
            HttpRangeSource(url)
        # Even if total_bytes was pre-supplied, read_range refuses 200 OK instead of O(N^2) re-downloads
        src_preset = HttpRangeSource(url, total_bytes=len(payload), retries=2, backoff_base=0.0)
        with pytest.raises(RuntimeError, match="ignored Range"):
            src_preset.read_range(0, 1024)
    finally:
        srv.shutdown()

    class _NoLengthHandler(SimpleHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(payload[:256])

    srv2 = ThreadingHTTPServer(("127.0.0.1", 0), _NoLengthHandler)
    th2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    th2.start()
    try:
        url2 = f"http://127.0.0.1:{srv2.server_address[1]}/chunked.fq.gz"
        with pytest.raises(RuntimeError, match="Content-Length|Range"):
            HttpRangeSource(url2)
    finally:
        srv2.shutdown()


def test_xsra_truncated_stream_raises(tmp_path: Path, monkeypatch) -> None:
    _fake_xsra(tmp_path / "bin", "printf '@r1\\nACGT\\n+\\nIIII\\n'\nexit 2\n")
    src = XsraSource("SRR123456", str(tmp_path / "bin" / "xsra"))
    rd = FastqBlockReader(src, "SRR123456", block_bytes=4096, holdout_fraction=0.0)
    with pytest.raises(RuntimeError, match="rc=2"):
        rd.next_block()


def test_open_source_paired_xsra_demux_estimated_pct_and_redirect_guard(tmp_path: Path, monkeypatch) -> None:
    import focaloop.streamer as st_mod

    # 1. Interleaved paired-end xsra stream is demultiplexed into 2 mate ByteSources (never treated as SE)
    pe_fq = tmp_path / "interleaved_pe.fastq"
    pe_lines = []
    for sp_i in range(1, 7):
        pe_lines.append(f"@SRR999001.{sp_i}/1\nACGTACGTAA\n+\nIIIIIIIIII\n")
        pe_lines.append(f"@SRR999001.{sp_i}/2\nTTTTGGGGCC\n+\nIIIIIIIIII\n")
    pe_fq.write_text("".join(pe_lines), encoding="utf-8")
    _fake_xsra(tmp_path / "bin", f"cat {pe_fq}\n")
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(st_mod, "resolve_ena_fastq_urls", lambda acc, **kw: [])
    monkeypatch.setattr(
        HttpRangeSource,
        "_probe_size",
        lambda self: (_ for _ in ()).throw(RuntimeError("ENA offline")),
    )

    srcs_pe = open_source("SRR999001", layout="PE")
    assert len(srcs_pe) == 2
    assert srcs_pe[0].pct_archive_is_estimated is True
    r1_blocks = list(FastqBlockReader(srcs_pe[0], "SRR999001", block_bytes=4096, holdout_fraction=0.0))
    r2_blocks = list(FastqBlockReader(srcs_pe[1], "SRR999001", block_bytes=4096, holdout_fraction=0.0))
    r1_reads = [r for b in r1_blocks for r in b.reads]
    r2_reads = [r for b in r2_blocks for r in b.reads]
    assert r1_reads == ["ACGTACGTAA"] * 6
    assert r2_reads == ["TTTTGGGGCC"] * 6
    assert srcs_pe[0].pct_archive_is_estimated is False

    # 2. XsraSource labels pct_of_archive as estimated before EOF and exact at EOF
    se_fq = tmp_path / "se.fastq"
    se_fq.write_text("@SRR999002.1\nACGTACGT\n+\nIIIIIIII\n", encoding="utf-8")
    _fake_xsra(tmp_path / "bin_se", f"cat {se_fq}\n")
    x_est = XsraSource("SRR999002", str(tmp_path / "bin_se" / "xsra"), prime_bytes=8, archive_bytes=100)
    assert x_est.pct_archive_is_estimated is True
    assert "(estimated)" in x_est.pct_of_archive_label(20)
    _ = list(FastqBlockReader(x_est, "SRR999002", block_bytes=1024, holdout_fraction=0.0))
    assert x_est.pct_archive_is_estimated is False
    assert "(estimated)" not in x_est.pct_of_archive_label(x_est.bytes_read)

    # 3. HttpRangeSource blocks cross-port redirect to another loopback service
    class _CrossPortRedir(SimpleHTTPRequestHandler):
        def log_message(self, *a) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:6379/internal")
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _CrossPortRedir)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        u = f"http://127.0.0.1:{srv.server_address[1]}/reads.fq.gz"
        src_r = HttpRangeSource(u, total_bytes=1024, retries=1, backoff_base=0.0)
        with pytest.raises(ValueError, match="disallowed|loopback"):
            src_r.read_range(0, 128)
    finally:
        srv.shutdown()


def test_r3_xsra_zero_based_segments_orphan_resync_se_guard_and_ssrf_redirects(tmp_path: Path, monkeypatch) -> None:
    import socket
    import focaloop.logan as logan_mod
    import focaloop.ncbi_ref as ncbi_mod
    import focaloop.streamer as st_mod
    from focaloop.panexpr.streamer import GzipStreamDecoder, HttpRangeSource as PanHttpRangeSource
    from focaloop.runners_expression import _host_matches_archive_allowlist, _request_ssrf_safe

    # 1. Real xsra 0.2.29 0-based segment headers (@SRR888001.<spot>.0 / .1) with a missing mate on spot 3
    pe0_fq = tmp_path / "xsra_zero_based.fastq"
    pe0_lines: list[str] = []
    expected_r1: list[str] = []
    expected_r2: list[str] = []
    for sp_i in range(1, 9):
        seq1 = f"AAAA{'ACGT'[sp_i % 4] * 16}"
        seq2 = f"TTTT{'CGTA'[sp_i % 4] * 16}"
        pe0_lines.append(f"@SRR888001.{sp_i}.0 length=20\n{seq1}\n+\n{'I' * 20}\n")
        if sp_i != 3:
            pe0_lines.append(f"@SRR888001.{sp_i}.1 length=20\n{seq2}\n+\n{'I' * 20}\n")
            expected_r1.append(seq1)
            expected_r2.append(seq2)
    pe0_fq.write_text("".join(pe0_lines), encoding="utf-8")
    _fake_xsra(tmp_path / "bin_pe0", f"cat {pe0_fq}\n")
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin_pe0'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(st_mod, "resolve_ena_fastq_urls", lambda acc, **kw: [])
    monkeypatch.setattr(
        HttpRangeSource,
        "_probe_size",
        lambda self: (_ for _ in ()).throw(RuntimeError("ENA offline")),
    )

    for lay_mode in ("auto", "PE"):
        srcs = open_source("SRR888001", layout=lay_mode)
        assert len(srcs) == 2
        b1 = list(FastqBlockReader(srcs[0], "SRR888001", block_bytes=256, holdout_fraction=0.0))
        b2 = list(FastqBlockReader(srcs[1], "SRR888001", block_bytes=256, holdout_fraction=0.0))
        assert [r for blk in b1 for r in blk.reads] == expected_r1
        assert [r for blk in b2 for r in blk.reads] == expected_r2

    # Split 0-based xsra mate headers in panexpr GzipStreamDecoder / _norm_qname also pair cleanly
    dec0 = GzipStreamDecoder()
    dec1 = GzipStreamDecoder()
    recs0 = dec0.feed_named(b"@SRR888001.1.0\nACGTACGT\n+\nIIIIIIII\n", eof=True)
    recs1 = dec1.feed_named(b"@SRR888001.1.1\nTTTTGGGG\n+\nIIIIIIII\n", eof=True)
    assert recs0[0][0] == recs1[0][0] == "SRR888001.1"

    # 2. Single-end xsra stream (@SRR888002.<spot>.0) is rejected under layout='PE' and kept SE under 'auto'
    se0_fq = tmp_path / "xsra_se0.fastq"
    se0_fq.write_text(
        "".join(f"@SRR888002.{sp_i}.0\nACGTACGTAA\n+\nIIIIIIIIII\n" for sp_i in range(1, 6)),
        encoding="utf-8",
    )
    _fake_xsra(tmp_path / "bin_se0", f"cat {se0_fq}\n")
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin_se0'}{os.pathsep}{os.environ['PATH']}")
    srcs_auto_se = open_source("SRR888002", layout="auto")
    assert len(srcs_auto_se) == 1
    srcs_auto_se[0].close()
    with pytest.raises(RuntimeError, match="single-end"):
        open_source("SRR888002", layout="PE")

    # 3. Single-end ENA archive metadata under layout='PE' raises a clear RuntimeError
    monkeypatch.setattr(
        st_mod,
        "resolve_ena_fastq_urls",
        lambda acc, **kw: [("https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR888/SRR888003/SRR888003.fastq.gz", 4096)],
    )
    with pytest.raises(RuntimeError, match="single-end"):
        open_source("SRR888003", layout="PE")

    # 4. Hop-by-hop redirect SSRF protection across panexpr.streamer, logan, and ncbi_ref (0 hits on target!)
    target_hits = 0

    class _TargetHandler(SimpleHTTPRequestHandler):
        def log_message(self, *a) -> None:
            pass

        def do_HEAD(self) -> None:
            nonlocal target_hits
            target_hits += 1
            self.send_response(200)
            self.send_header("Content-Length", "512")
            self.end_headers()

        def do_GET(self) -> None:
            nonlocal target_hits
            target_hits += 1
            self.send_response(206)
            self.send_header("Content-Range", "bytes 0-15/16")
            self.send_header("Content-Length", "16")
            self.end_headers()
            self.wfile.write(b"@r\nACGT\n+\nIIII\n\n")

    srv_target = ThreadingHTTPServer(("127.0.0.1", 0), _TargetHandler)
    th_target = threading.Thread(target=srv_target.serve_forever, daemon=True)
    th_target.start()
    target_url = f"http://127.0.0.2:{srv_target.server_address[1]}/secret.fastq"

    class _BounceHandler(SimpleHTTPRequestHandler):
        def log_message(self, *a) -> None:
            pass

        def do_HEAD(self) -> None:
            self.send_response(302)
            self.send_header("Location", target_url)
            self.end_headers()

        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header("Location", target_url)
            self.end_headers()

    srv_bounce = ThreadingHTTPServer(("127.0.0.1", 0), _BounceHandler)
    th_bounce = threading.Thread(target=srv_bounce.serve_forever, daemon=True)
    th_bounce.start()
    bounce_url = f"http://127.0.0.1:{srv_bounce.server_address[1]}/reads.fastq"

    try:
        psrc = PanHttpRangeSource(bounce_url, total_bytes=16, timeout=5.0)
        with pytest.raises(ValueError, match="disallowed|loopback"):
            psrc.read_range(0, 16)
        assert target_hits == 0

        monkeypatch.setattr(logan_mod, "LOGAN_UNITIGS_URL_TEMPLATE", bounce_url + "?acc={acc}")
        with pytest.raises(ValueError, match="disallowed|loopback"):
            logan_mod.probe_logan_url("SRR1234567", timeout=3.0, retries=1)
        assert target_hits == 0

        with pytest.raises(ValueError, match="disallowed|loopback"):
            ncbi_mod._fetch_text(bounce_url, timeout=3.0, retries=1)
        with pytest.raises(ValueError, match="disallowed|loopback"):
            ncbi_mod._download_file(bounce_url, tmp_path / "dl.part", timeout=3.0, retries=1)
        assert target_hits == 0
    finally:
        srv_bounce.shutdown()
        srv_target.shutdown()

    # 5. Dash-region S3 hostnames are allowlisted, and CLI cross-host redirect to non-allowlisted public CDN works
    #    when strict mode is off while failing in strict mode.
    assert _host_matches_archive_allowlist("s3-eu-west-1.amazonaws.com") is True
    assert _host_matches_archive_allowlist("my-bucket.s3-us-west-2.amazonaws.com") is True
    assert _host_matches_archive_allowlist("my-bucket.s3-website-us-east-1.amazonaws.com") is False

    real_gai = socket.getaddrinfo
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: (
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 0))]
            if host == "cdn.university-mirror.edu"
            else real_gai(host, port, *a, **kw)
        ),
    )

    class _FakeResp:
        def __init__(self, status_code: int, headers: dict | None = None) -> None:
            self.status_code = status_code
            self.headers = headers or {}

        def close(self) -> None:
            pass

    class _FakeCdnSess:
        def head(self, u: str, **kw):
            if u.startswith("http://127.0.0.1"):
                return _FakeResp(302, {"Location": "https://cdn.university-mirror.edu/sample.fastq.gz"})
            return _FakeResp(200, {"Content-Length": "12345"})

    resp_cli = _request_ssrf_safe(_FakeCdnSess(), "HEAD", "http://127.0.0.1:8080/start.fq.gz", disallow_loopback=False)
    assert resp_cli.status_code == 200
    with pytest.raises(ValueError, match="disallowed|allowlist"):
        _request_ssrf_safe(_FakeCdnSess(), "HEAD", "http://127.0.0.1:8080/start.fq.gz", disallow_loopback=True)

