"""3-tier INSDC byte-range resolver and block reader.

Resolution order for a public run accession:

  Tier 1 ``cram_range``   remote CRAM/BAM over HTTP ``Range`` (when an aligned URL is known)
  Tier 2 ``s3_odp_spot``  AWS Open Data ``sra-pub-run-odp`` SRA object
                          (``https://sra-pub-run-odp.s3.amazonaws.com/sra/<RUN>/<RUN>``), decoded by
                          ``xsra dump -Q -P https <RUN>`` when ``xsra`` is on ``PATH``, where ``-Q`` is mandatory
                          so full Illumina qualities are kept instead of SRA-lite ``?`` placeholders
  Tier 3 ``ena_https_range``  ENA FASTQ (gzip) over HTTPS ``206 Partial Content``

plus ``local_file`` for staged FASTQ / FASTQ.gz (the deterministic offline path
used by tests and Galaxy datasets). Every reader counts ``consumed_bytes`` so the
stop gate can enforce byte budgets, assigns each fixed-size block to the
``discovery`` or ``holdout`` partition with :func:`is_holdout_block`, and keeps
compressed byte offsets so unmapped reads can be coalesced into residual spans.
"""

from __future__ import annotations

import csv
import gzip
import io
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .hooks import coalesce_residual_spans, is_holdout_block

__all__ = [
    "TIERS",
    "TierPlan",
    "ByteSource",
    "LocalFileSource",
    "HttpRangeSource",
    "FastqBlock",
    "FastqBlockReader",
    "resolve_tiers",
    "ena_fastq_urls",
    "resolve_ena_fastq_urls",
    "s3_odp_url",
    "xsra_argv",
    "XsraSource",
    "open_source",
    "coalesce_residual_spans",
    "is_holdout_block",
]

TIERS = ("cram_range", "s3_odp_spot", "ena_https_range", "local_file")
ACC_RE = re.compile(r"^(SRR|ERR|DRR)\d{6,}$")
USER_AGENT = "focaloop/0.5.0 (HTTP 206 range streamer)"


@dataclass(frozen=True)
class TierPlan:
    tier: str
    run_id: str
    urls: tuple[str, ...]
    supports_range: bool = True


def ena_fastq_urls(acc: str, layout: str = "PE") -> list[str]:
    """ENA FASTQ paths: vol1/fastq/<6-char prefix>/[<0-padded suffix>/]<acc>/<acc>[_1|_2].fastq.gz."""
    if not ACC_RE.match(acc):
        raise ValueError(f"not an INSDC run accession: {acc!r}")
    digits = len(acc) - 3
    base = f"https://ftp.sra.ebi.ac.uk/vol1/fastq/{acc[:6]}"
    if digits > 6:
        base += "/" + acc[9:].rjust(3, "0")
    base += f"/{acc}"
    if layout == "SE":
        return [f"{base}/{acc}.fastq.gz"]
    return [f"{base}/{acc}_1.fastq.gz", f"{base}/{acc}_2.fastq.gz"]


def resolve_ena_fastq_urls(acc: str, timeout: float = 15.0) -> list[tuple[str, int | None]]:
    """Query ENA filereport for exact FASTQ URLs and byte lengths, selecting _1/_2 mates for PE runs."""
    if not ACC_RE.match(acc):
        raise ValueError(f"not an INSDC run accession: {acc!r}")
    if os.environ.get("FOCALOOP_OFFLINE", "").strip() == "1":
        return []
    params = urllib.parse.urlencode(
        {
            "accession": acc,
            "result": "read_run",
            "fields": "run_accession,fastq_ftp,fastq_bytes,library_layout",
            "format": "tsv",
        }
    )
    url = f"https://www.ebi.ac.uk/ena/portal/api/filereport?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if r.status != 200:
                return []
            txt = r.read().decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return []

    rows = list(csv.DictReader(io.StringIO(txt), delimiter="\t")) if txt.strip() else []
    if not rows:
        return []
    row0 = rows[0]
    raw_urls = [u.strip() for u in (row0.get("fastq_ftp") or "").split(";") if u.strip()]
    if not raw_urls:
        return []
    raw_sizes_toks = [x.strip() for x in (row0.get("fastq_bytes") or "").split(";")]
    sizes: list[int | None] = [
        int(tok) if tok.isdigit() and int(tok) > 0 else None for tok in raw_sizes_toks
    ]
    while len(sizes) < len(raw_urls):
        sizes.append(None)

    def _to_https(u: str) -> str:
        if u.startswith("ftp://"):
            return "https://" + u[len("ftp://") :]
        if not u.startswith(("http://", "https://")):
            return "https://" + u
        return u

    r1_idx = next((i for i, u in enumerate(raw_urls) if u.endswith("_1.fastq.gz")), None)
    r2_idx = next((i for i, u in enumerate(raw_urls) if u.endswith("_2.fastq.gz")), None)
    if r1_idx is not None and r2_idx is not None:
        return [(_to_https(raw_urls[r1_idx]), sizes[r1_idx]), (_to_https(raw_urls[r2_idx]), sizes[r2_idx])]
    if len(raw_urls) == 2:
        return [(_to_https(raw_urls[0]), sizes[0]), (_to_https(raw_urls[1]), sizes[1])]
    return [(_to_https(raw_urls[0]), sizes[0])]


def s3_odp_url(acc: str) -> str:
    """AWS Open Data SRA object for a run: ``https://sra-pub-run-odp.s3.amazonaws.com/sra/<RUN>/<RUN>``."""
    if not ACC_RE.match(acc):
        raise ValueError(f"not an INSDC run accession: {acc!r}")
    return f"https://sra-pub-run-odp.s3.amazonaws.com/sra/{acc}/{acc}"


def xsra_argv(acc: str, binary: str = "xsra") -> list[str]:
    """``xsra dump -Q -P https <RUN>``: full-quality SRA only (never SRA-lite), HTTPS provider, FASTQ to stdout."""
    return [binary, "dump", "-Q", "-P", "https", acc]


def resolve_tiers(acc: str, layout: str = "PE", cram_url: str | None = None) -> list[TierPlan]:
    """Ordered tier plans for one run accession (first available tier wins at stream time)."""
    plans: list[TierPlan] = []
    if cram_url:
        plans.append(TierPlan("cram_range", acc, (cram_url,)))
    if ACC_RE.match(acc):
        plans.append(TierPlan("s3_odp_spot", acc, (s3_odp_url(acc),)))
        eff_layout = "PE" if layout == "auto" else layout
        plans.append(TierPlan("ena_https_range", acc, tuple(ena_fastq_urls(acc, eff_layout))))
    else:
        raise ValueError(f"cannot resolve {acc!r}: not an SRR/ERR/DRR accession")
    return plans


class ByteSource:
    tier: str = "local_file"
    total_bytes: int
    bytes_read: int = 0

    @property
    def estimated_total_bytes(self) -> int | None:
        return self.total_bytes

    def pct_of_archive(self, consumed_bytes: int) -> float:
        est = self.estimated_total_bytes
        if est is None or est <= 0:
            return float("nan")
        return min(100.0, 100.0 * float(consumed_bytes) / float(est))

    def read_range(self, start: int, end_exclusive: int) -> bytes:  # pragma: no cover - interface
        raise NotImplementedError


class LocalFileSource(ByteSource):
    tier = "local_file"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.total_bytes = self.path.stat().st_size
        self.bytes_read = 0

    def read_range(self, start: int, end_exclusive: int) -> bytes:
        end_exclusive = min(end_exclusive, self.total_bytes)
        if end_exclusive <= start:
            return b""
        with open(self.path, "rb") as fh:
            fh.seek(start)
            data = fh.read(end_exclusive - start)
        self.bytes_read += len(data)
        return data


class HttpRangeSource(ByteSource):
    """HTTP(S) ``Range: bytes=a-b`` source requiring true 206 Partial Content and known positive byte size."""

    def __init__(
        self,
        url: str,
        tier: str = "ena_https_range",
        total_bytes: int | None = None,
        timeout: float = 60.0,
        retries: int = 3,
        backoff_base: float = 0.2,
    ) -> None:
        self.url = url
        self.tier = tier
        self.timeout = timeout
        self.retries = max(1, int(retries))
        self.backoff_base = float(backoff_base)
        self.bytes_read = 0
        self.requests_made = 0
        if total_bytes is not None:
            if int(total_bytes) <= 0:
                raise ValueError(f"HttpRangeSource requires positive total_bytes for {url}, got {total_bytes}")
            self.total_bytes = int(total_bytes)
        else:
            self.total_bytes = self._probe_size()
            if self.total_bytes <= 0:
                raise RuntimeError(f"Missing or zero remote byte length for {url} (got {self.total_bytes})")

    def _probe_size(self) -> int:
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0", "User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                status = getattr(r, "status", 200)
                if status == 206:
                    cr = (r.headers.get("Content-Range") or "").strip()
                    if cr and "/" in cr:
                        tot_s = cr.rsplit("/", 1)[1].strip()
                        if tot_s.isdigit() and int(tot_s) > 0:
                            return int(tot_s)
                    raise RuntimeError(f"HTTP 206 response missing valid positive Content-Range total for {self.url}: {cr!r}")
                if status == 200:
                    cl_raw = (r.headers.get("Content-Length") or "").strip()
                    if not cl_raw or not cl_raw.isdigit() or int(cl_raw) <= 0:
                        raise RuntimeError(
                            f"HTTP server at {self.url} returned 200 OK with missing or zero Content-Length ({cl_raw!r}) "
                            "and does not support HTTP 206 Range requests"
                        )
                    raise RuntimeError(
                        f"HTTP server at {self.url} ignored Range header (returned 200 OK instead of 206 Partial Content)"
                    )
                raise RuntimeError(f"Unexpected HTTP status {status} probing {self.url}")
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"HTTP {exc.code} error probing {self.url}: {exc}") from exc

    def read_range(self, start: int, end_exclusive: int) -> bytes:
        end_exclusive = min(end_exclusive, self.total_bytes)
        if end_exclusive <= start:
            return b""
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(
                    self.url,
                    headers={"Range": f"bytes={start}-{end_exclusive - 1}", "User-Agent": USER_AGENT},
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    status = getattr(r, "status", 200)
                    if status == 200:
                        raise RuntimeError(
                            f"HTTP server at {self.url} ignored Range header (returned 200 OK), "
                            "refusing repeated full-body download"
                        )
                    if status != 206:
                        raise RuntimeError(f"Unexpected HTTP status {status} fetching Range from {self.url}")
                    data = r.read()
                if not data:
                    raise RuntimeError(f"Empty HTTP 206 range body from {self.url} for bytes {start}-{end_exclusive - 1}")
                self.requests_made += 1
                self.bytes_read += len(data)
                return data
            except urllib.error.HTTPError as exc:
                if 400 <= exc.code < 500 and exc.code != 429:
                    raise RuntimeError(f"HTTP {exc.code} fatal client error for {self.url}: {exc}") from exc
                last = exc
            except RuntimeError as exc:
                if "ignored Range header" in str(exc):
                    raise
                last = exc
            except Exception as exc:  # noqa: BLE001 - transient error, retried with backoff
                last = exc
            if attempt + 1 < self.retries and self.backoff_base > 0.0:
                time.sleep(self.backoff_base * (2**attempt))
        raise RuntimeError(f"range fetch failed for {self.url}: {last}")


class XsraSource(ByteSource):
    """Tier 2: sequential FASTQ stream from ``xsra dump -Q -P https <RUN>`` (AWS ODP / NCBI full-quality SRA).

    Byte accounting counts decoded FASTQ bytes. When the remote ODP ``.sra`` object size is known via
    ``HEAD`` (``archive_bytes``), ``estimated_total_bytes`` scales ``archive_bytes`` by
    ``decoded_per_archive_byte`` before EOF and locks to the exact decoded stream size at EOF so
    ``pct_archive`` reports realistic progress rather than ``~0%`` against ``2^62``.
    """

    tier = "s3_odp_spot"
    UNKNOWN = 1 << 62
    DECODED_PER_ARCHIVE_BYTE = 3.5

    def __init__(
        self,
        acc: str,
        binary: str = "xsra",
        prime_bytes: int = 1 << 16,
        *,
        archive_bytes: int | None = None,
        probe_odp: bool = False,
        decoded_per_archive_byte: float = DECODED_PER_ARCHIVE_BYTE,
    ) -> None:
        self.acc = acc
        self.url = s3_odp_url(acc)
        self.argv = xsra_argv(acc, binary)
        self.bytes_read = 0
        self.total_bytes = self.UNKNOWN
        self.decoded_per_archive_byte = max(1.0, float(decoded_per_archive_byte))
        self.archive_bytes: int | None = (
            int(archive_bytes)
            if (archive_bytes is not None and int(archive_bytes) > 0)
            else (self._probe_odp_size() if probe_odp else None)
        )
        self._pos = 0
        self._buf = b""
        self._proc = subprocess.Popen(self.argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._buf = self._pull(prime_bytes)
        if not self._buf.startswith(b"@"):
            err = self._finish()
            raise RuntimeError(f"xsra produced no FASTQ for {acc} (rc={self._proc.returncode}): {err[-300:]!r}")

    def _probe_odp_size(self, timeout: float = 4.0) -> int | None:
        if os.environ.get("FOCALOOP_OFFLINE", "").strip() == "1":
            return None
        req = urllib.request.Request(self.url, method="HEAD", headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if getattr(r, "status", 200) == 200:
                    cl = (r.headers.get("Content-Length") or "").strip()
                    if cl.isdigit() and int(cl) > 0:
                        return int(cl)
        except Exception:  # noqa: BLE001
            return None
        return None

    @property
    def estimated_total_bytes(self) -> int | None:
        if self.total_bytes != self.UNKNOWN:
            return self.total_bytes
        if self.archive_bytes is not None and self.archive_bytes > 0:
            est = int(round(self.archive_bytes * self.decoded_per_archive_byte))
            return max(self.bytes_read + 1, est)
        return None

    def _pull(self, n: int) -> bytes:
        out = bytearray()
        while len(out) < n and self._proc.stdout is not None:
            chunk = self._proc.stdout.read(n - len(out))
            if not chunk:
                break
            out += chunk
        return bytes(out)

    def _finish(self) -> bytes:
        if self._proc.poll() is None:
            self._proc.kill()
        _, err = self._proc.communicate()
        return err or b""

    def read_range(self, start: int, end_exclusive: int) -> bytes:
        if start != self._pos:
            raise ValueError(f"XsraSource is sequential: asked for {start}, stream is at {self._pos}")
        want = end_exclusive - start
        data = self._buf[:want]
        self._buf = self._buf[want:]
        if len(data) < want:
            data += self._pull(want - len(data))
        if len(data) < want:  # EOF: the stream size is now known
            err = self._finish()
            if self._proc.returncode != 0:  # never pass a truncated run off as complete
                raise RuntimeError(
                    f"xsra dump exited rc={self._proc.returncode} for {self.acc} after "
                    f"{self._pos + len(data)} bytes: {err[-300:]!r}"
                )
            self.total_bytes = self._pos + len(data)
        self._pos += len(data)
        self.bytes_read += len(data)
        return data

    def close(self) -> None:
        if self._proc.poll() is None:
            self._finish()

    def __del__(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            proc.kill()


def open_source(ref: str | Path, layout: str = "auto", xsra: str | None = "xsra") -> list[ByteSource]:
    """Local path -> LocalFileSource, http(s) URL -> HttpRangeSource, accession -> Tier 2 ``xsra`` or Tier 3 ENA 206."""
    s = str(ref)
    if s.startswith(("http://", "https://")):
        return [HttpRangeSource(s)]
    p = Path(s)
    if p.exists():
        return [LocalFileSource(p)]
    if ACC_RE.match(s):
        binary = shutil.which(xsra) if xsra else None
        if binary:
            try:
                return [XsraSource(s, binary, probe_odp=True)]
            except (OSError, RuntimeError):
                pass  # fall through to ENA

        norm_layout = str(layout or "auto").strip().upper()
        if norm_layout == "AUTO":
            resolved = resolve_ena_fastq_urls(s)
            if resolved:
                return [HttpRangeSource(u, tier="ena_https_range", total_bytes=sz) for u, sz in resolved]
            # Fallback when ENA API metadata is unreachable: try paired _1/_2 first, then single-end <acc>.fastq.gz
            pe_urls = ena_fastq_urls(s, "PE")
            try:
                return [HttpRangeSource(u, tier="ena_https_range") for u in pe_urls]
            except RuntimeError:
                se_urls = ena_fastq_urls(s, "SE")
                return [HttpRangeSource(u, tier="ena_https_range") for u in se_urls]

        plan = [pl for pl in resolve_tiers(s, norm_layout) if pl.tier == "ena_https_range"][0]
        return [HttpRangeSource(u, tier=plan.tier) for u in plan.urls]
    return [LocalFileSource(s)]


@dataclass
class FastqBlock:
    run_id: str
    block_index: int
    partition: str  # "discovery" | "holdout"
    byte_start: int
    byte_end: int
    reads: list[str]
    names: list[str] = field(default_factory=list)


class FastqBlockReader:
    """Sequential fixed-size block reader over one FASTQ (plain or gzip/BGZF) byte source."""

    def __init__(
        self,
        source: ByteSource,
        run_id: str,
        block_bytes: int = 65_536,
        holdout_fraction: float = 0.10,
        salt: str = "focaloop-v1",
    ) -> None:
        self.source = source
        self.run_id = run_id
        self.block_bytes = int(block_bytes)
        self.holdout_fraction = holdout_fraction
        self.salt = salt
        self.consumed_bytes = 0
        self.block_index = 0
        self._gz: bool | None = None
        self._d = None
        self._in_member = False
        self._rem = b""
        self.reads_emitted = 0

    @property
    def tier(self) -> str:
        return self.source.tier

    @property
    def total_bytes(self) -> int:
        return self.source.total_bytes

    @property
    def estimated_total_bytes(self) -> int | None:
        return self.source.estimated_total_bytes

    @property
    def exhausted(self) -> bool:
        return self.consumed_bytes >= self.source.total_bytes

    def _decode(self, raw: bytes, final: bool) -> bytes:
        if self._gz is None:
            if not raw:
                self._gz = False
                return b""
            self._gz = raw[:2] == b"\x1f\x8b"
            if self._gz:
                self._d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                self._in_member = False
            else:
                lead = raw.lstrip()[:16].lower()
                if lead.startswith((b"<!doctype", b"<html", b"<?xml", b"<head", b"<body")):
                    raise ValueError(f"FASTQ source {self.run_id!r} appears to be HTML/XML rather than FASTQ")
                if raw[:4] in (b"\x28\xb5\x2f\xfd", b"CRAM") or raw[:3] == b"BZh" or raw[:6] == b"\xfd7zXZ\x00":
                    raise ValueError(f"Unsupported compressed/binary format in FASTQ source {self.run_id!r}")
        if not self._gz:
            return raw
        out = bytearray()
        data = raw
        try:
            while data:
                self._in_member = True
                out += self._d.decompress(data)
                if self._d.eof:
                    trailing = self._d.unused_data
                    self._d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    self._in_member = False
                    data = trailing
                else:
                    data = b""
            if final and self._d is not None:
                out += self._d.flush()
                if self._in_member and not self._d.eof:
                    raise ValueError(
                        f"Truncated gzip member in FASTQ source {self.run_id!r} at compressed byte {self.consumed_bytes}"
                    )
        except zlib.error as exc:
            raise ValueError(f"Corrupt gzip FASTQ stream in {self.run_id!r}: {exc}") from exc
        return bytes(out)

    def next_block(self) -> FastqBlock | None:
        if self.exhausted:
            return None
        start = self.consumed_bytes
        raw = self.source.read_range(start, start + self.block_bytes)
        self.consumed_bytes += len(raw)
        text = self._rem + self._decode(raw, self.exhausted)
        if not text and self.exhausted:
            idx = self.block_index
            self.block_index += 1
            part = "holdout" if is_holdout_block(self.run_id, idx, self.holdout_fraction, self.salt) else "discovery"
            return FastqBlock(self.run_id, idx, part, start, start + len(raw), [], [])
        lines = text.split(b"\n")
        if self.exhausted:
            while lines and lines[-1] in (b"", b"\r"):
                lines.pop()
            if len(lines) % 4 != 0:
                raise ValueError(
                    f"Truncated FASTQ record at EOF in {self.run_id!r} ({len(lines) % 4} trailing line(s))"
                )
            n_complete = len(lines) // 4
        else:
            n_complete = (len(lines) - 1) // 4
        used = n_complete * 4
        self._rem = b"\n".join(lines[used:]) if not self.exhausted else b""
        reads: list[str] = []
        names: list[str] = []
        for i in range(0, used, 4):
            hdr = lines[i].rstrip(b"\r")
            seq = lines[i + 1].rstrip(b"\r")
            plus = lines[i + 2].rstrip(b"\r")
            qual = lines[i + 3].rstrip(b"\r")
            if not hdr.startswith(b"@") or len(hdr) < 2:
                raise ValueError(f"Malformed FASTQ header line in {self.run_id!r}: {hdr[:80]!r}")
            if not plus.startswith(b"+"):
                raise ValueError(f"Malformed FASTQ '+' separator line in {self.run_id!r}: {plus[:80]!r}")
            if not seq or len(seq) != len(qual):
                raise ValueError(
                    f"FASTQ sequence/quality length mismatch in {self.run_id!r} ({len(seq)} vs {len(qual)})"
                )
            reads.append(seq.decode("ascii", "replace").upper())
            names.append(hdr[1:].split()[0].decode("ascii", "replace"))
        self.reads_emitted += len(reads)
        idx = self.block_index
        self.block_index += 1
        part = "holdout" if is_holdout_block(self.run_id, idx, self.holdout_fraction, self.salt) else "discovery"
        return FastqBlock(self.run_id, idx, part, start, start + len(raw), reads, names)

    def __iter__(self) -> Iterator[FastqBlock]:
        while True:
            b = self.next_block()
            if b is None:
                return
            yield b


def read_fasta(path: str | Path) -> list[tuple[str, str, dict[str, str]]]:
    """Parse FASTA (plain or gz) into (id, sequence, header key=value attributes)."""
    p = Path(path)
    with open(p, "rb") as _fh:
        is_gz = _fh.read(2) == b"\x1f\x8b"
    opener = gzip.open if is_gz else open
    recs: list[tuple[str, str, dict[str, str]]] = []
    name, attrs, buf = None, {}, []
    with opener(p, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    recs.append((name, "".join(buf).upper(), attrs))
                parts = line[1:].split()
                name = parts[0]
                attrs = dict(tok.split("=", 1) for tok in parts[1:] if "=" in tok)
                buf = []
            else:
                buf.append(line)
    if name is not None:
        recs.append((name, "".join(buf).upper(), attrs))
    return recs
