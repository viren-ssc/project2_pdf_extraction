"""Read-only discovery and materialization of PDF payloads in WARC/ARC files.

Archives are only ever opened with ``O_RDONLY``. Discovery streams every
response/resource record, sniffs payload bytes (never trusting extensions),
hashes PDF payloads and PDF members of ZIP payloads, and records provenance.
Materialization re-reads one record by offset and writes the exact PDF bytes
to a scratch path outside the archive roots.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Iterator
from urllib.parse import unquote, urlparse

PDF_HEADER = b"%PDF-"
ZIP_HEADERS = {b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"}
DEFAULT_MAX_MEMBER_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = 1024 * 1024 * 1024
DEFAULT_MAX_MEMBERS = 1000
DEFAULT_MAX_COMPRESSION_RATIO = 100.0
SNIFF_BYTES = 1024
CHUNK_BYTES = 1024 * 1024
ARCHIVE_SUFFIXES = (".warc.gz", ".warc", ".arc.gz", ".arc")


@dataclass(frozen=True)
class SourceLimits:
    max_payload_bytes: int = DEFAULT_MAX_MEMBER_BYTES
    max_zip_members: int = DEFAULT_MAX_MEMBERS
    max_zip_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES
    max_compression_ratio: float = DEFAULT_MAX_COMPRESSION_RATIO


class SourceError(RuntimeError):
    """An archive or record could not be read."""


def safe_member_name(name: str) -> bool:
    """Reject absolute, parent-relative, drive-prefixed, and empty paths."""

    normalized = name.replace("\\", "/")
    member = PurePosixPath(normalized)
    return bool(
        normalized
        and not normalized.startswith("/")
        and not member.is_absolute()
        and ".." not in member.parts
        and not (member.parts and ":" in member.parts[0])
    )


def member_is_link(member: zipfile.ZipInfo) -> bool:
    return stat.S_ISLNK(member.external_attr >> 16)


def member_is_regular(member: zipfile.ZipInfo) -> bool:
    """Accept regular files and members without a Unix file type."""

    mode = member.external_attr >> 16
    return stat.S_IFMT(mode) == 0 or stat.S_ISREG(mode)


def compression_ratio(member: zipfile.ZipInfo) -> float:
    if member.file_size == 0:
        return 0.0
    if member.compress_size == 0:
        return float("inf")
    return member.file_size / member.compress_size


def open_read_only(path: Path) -> BinaryIO:
    """Open an archive strictly read-only without following a final symlink."""

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    return os.fdopen(os.open(path, flags), "rb")


def ensure_outside(path: Path, protected_roots: list[Path]) -> None:
    """Refuse any output path inside (or containing) a protected archive root."""

    resolved = path.expanduser().resolve(strict=False)
    for root in protected_roots:
        root = root.expanduser().resolve(strict=False)
        if resolved == root or root in resolved.parents or resolved in root.parents:
            raise ValueError(f"Refusing to write inside archive storage: {resolved}")


def list_archives(directory: Path) -> list[Path]:
    """Return archive files of one directory in deterministic order."""

    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.name.endswith(ARCHIVE_SUFFIXES)
    )


def payload_kind(prefix: bytes) -> str | None:
    if prefix[:4] in ZIP_HEADERS:
        return "zip"
    if PDF_HEADER in prefix[:SNIFF_BYTES]:
        return "pdf"
    return None


def _header(headers: Any, name: str) -> str | None:
    value = headers.get_header(name) if headers is not None else None
    return str(value) if value else None


def record_metadata(record: Any) -> dict[str, Any]:
    """Return provenance fields available on a WARC or ARC record."""

    url = _header(record.rec_headers, "WARC-Target-URI") or _header(record.rec_headers, "uri")
    content_type = (
        _header(record.http_headers, "Content-Type")
        or _header(record.rec_headers, "WARC-Identified-Payload-Type")
        or _header(record.rec_headers, "Content-Type")
    )
    disposition = _header(record.http_headers, "Content-Disposition") or ""
    filename = None
    if "filename=" in disposition:
        filename = disposition.split("filename=", 1)[1].split(";", 1)[0].strip().strip('"') or None
    if filename is None and url:
        filename = PurePosixPath(unquote(urlparse(url).path)).name or None
    return {
        "record_id": _header(record.rec_headers, "WARC-Record-ID"),
        "record_type": record.rec_type,
        "url": url,
        "content_type": content_type,
        "record_date": _header(record.rec_headers, "WARC-Date") or _header(record.rec_headers, "archive-date"),
        "filename": filename,
    }


def _hash_stream(stream: BinaryIO, prefix: bytes, limit: int, sink: BinaryIO | None = None) -> tuple[str, int]:
    digest = hashlib.sha256(prefix)
    size = len(prefix)
    if sink is not None:
        sink.write(prefix)
    while True:
        chunk = stream.read(CHUNK_BYTES)
        if not chunk:
            return digest.hexdigest(), size
        size += len(chunk)
        if size > limit:
            raise ValueError("payload_size_limit")
        digest.update(chunk)
        if sink is not None:
            sink.write(chunk)


def _zip_members(archive: zipfile.ZipFile, limits: SourceLimits) -> Iterator[tuple[zipfile.ZipInfo, str | None]]:
    """Yield every member with a rejection reason, or None when it may be read."""

    members = archive.infolist()
    if len(members) > limits.max_zip_members:
        raise ValueError("zip_member_limit")
    if sum(member.file_size for member in members) > limits.max_zip_total_bytes:
        raise ValueError("zip_total_uncompressed_limit")
    for member in members:
        if member.is_dir():
            continue
        reason = (
            "link" if member_is_link(member)
            else "non_regular_member" if not member_is_regular(member)
            else "unsafe_member_path" if not safe_member_name(member.filename)
            else "encrypted_member" if member.flag_bits & 0x1
            else "member_size_limit" if member.file_size > limits.max_payload_bytes
            else "compression_ratio_limit" if compression_ratio(member) > limits.max_compression_ratio
            else None
        )
        yield member, reason


def _zip_candidates(spool: BinaryIO, limits: SourceLimits) -> Iterator[dict[str, Any]]:
    """Hash PDF members of a ZIP payload without writing member paths anywhere."""

    try:
        archive = zipfile.ZipFile(spool)
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError) as error:
        yield {"kind": "invalid", "reason": f"corrupt_zip:{type(error).__name__}"}
        return
    with archive:
        try:
            for member, reason in _zip_members(archive, limits):
                if reason:
                    yield {"kind": "invalid", "zip_member": member.filename, "reason": reason}
                    continue
                try:
                    with archive.open(member) as stream:
                        prefix = stream.read(SNIFF_BYTES)
                        kind = payload_kind(prefix)
                        if kind == "zip":
                            yield {"kind": "invalid", "zip_member": member.filename, "reason": "nested_archive"}
                            continue
                        if kind != "pdf":
                            continue
                        digest, size = _hash_stream(stream, prefix, limits.max_payload_bytes)
                except (zipfile.BadZipFile, ValueError, OSError, EOFError) as error:
                    yield {"kind": "invalid", "zip_member": member.filename, "reason": str(error) or type(error).__name__}
                    continue
                yield {"kind": "zip_member", "zip_member": member.filename, "sha256": digest, "size_bytes": size}
        except ValueError as error:
            yield {"kind": "invalid", "reason": str(error)}


def iter_archive_candidates(
    archive_path: Path,
    limits: SourceLimits = SourceLimits(),
    spool_directory: Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield one record per PDF payload, PDF ZIP member, or rejected candidate."""

    from warcio.archiveiterator import ArchiveIterator

    try:
        with open_read_only(archive_path) as stream:
            iterator = ArchiveIterator(stream, arc2warc=True)
            for record in iterator:
                if record.rec_type not in ("response", "resource"):
                    continue
                content = record.content_stream()
                prefix = content.read(SNIFF_BYTES)
                kind = payload_kind(prefix)
                if kind is None:
                    continue
                base = {"archive": str(archive_path), **record_metadata(record)}
                if kind == "pdf":
                    try:
                        digest, size = _hash_stream(content, prefix, limits.max_payload_bytes)
                    except ValueError as error:
                        yield {**base, "record_offset": iterator.get_record_offset(), "kind": "invalid", "reason": str(error)}
                        continue
                    # warcio reports the offset only after the payload is consumed.
                    base["record_offset"] = iterator.get_record_offset()
                    yield {**base, "kind": "pdf", "zip_member": None, "sha256": digest, "size_bytes": size}
                    continue
                with tempfile.SpooledTemporaryFile(
                    max_size=64 * 1024 * 1024, dir=spool_directory
                ) as spool:
                    try:
                        _hash_stream(content, prefix, limits.max_payload_bytes, sink=spool)
                    except ValueError as error:
                        yield {**base, "record_offset": iterator.get_record_offset(), "kind": "invalid", "reason": str(error)}
                        continue
                    base["record_offset"] = iterator.get_record_offset()
                    spool.seek(0)
                    for candidate in _zip_candidates(spool, limits):
                        yield {**base, "zip_member": None, **candidate}
    except (OSError, EOFError, ValueError, zipfile.BadZipFile) as error:
        raise SourceError(f"Cannot read archive {archive_path}: {type(error).__name__}: {error}") from error
    except Exception as error:  # warcio raises its own parse errors
        raise SourceError(f"Cannot parse archive {archive_path}: {type(error).__name__}: {error}") from error


def materialize(source: dict[str, Any], destination: Path, limits: SourceLimits = SourceLimits()) -> str:
    """Write the exact PDF bytes of one source to ``destination``; return SHA-256."""

    from warcio.archiveiterator import ArchiveIterator

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.partial")
    try:
        with open_read_only(Path(source["archive"])) as stream:
            stream.seek(int(source["record_offset"]))
            record = next(iter(ArchiveIterator(stream, arc2warc=True)))
            content = record.content_stream()
            with temporary.open("wb") as sink:
                if source.get("zip_member"):
                    with tempfile.SpooledTemporaryFile(max_size=64 * 1024 * 1024, dir=destination.parent) as spool:
                        _hash_stream(content, b"", limits.max_payload_bytes, sink=spool)
                        spool.seek(0)
                        with zipfile.ZipFile(spool) as archive:
                            members = {member.filename: (member, reason) for member, reason in _zip_members(archive, limits)}
                            member, reason = members[source["zip_member"]]
                            if reason:
                                raise ValueError(reason)
                            with archive.open(member) as member_stream:
                                digest, _ = _hash_stream(member_stream, b"", limits.max_payload_bytes, sink=sink)
                else:
                    digest, _ = _hash_stream(content, b"", limits.max_payload_bytes, sink=sink)
                sink.flush()
                os.fsync(sink.fileno())
        if digest != source["sha256"]:
            raise ValueError(f"source_hash_mismatch:{digest}")
        os.replace(temporary, destination)
        return digest
    finally:
        temporary.unlink(missing_ok=True)


def directory_candidates(directory: Path) -> Iterator[dict[str, Any]]:
    """Yield PDF/ZIP candidates from plain files (validation inputs, not WARC)."""

    for path in sorted(item for item in directory.iterdir() if item.is_file()):
        with open_read_only(path) as stream:
            prefix = stream.read(SNIFF_BYTES)
            kind = payload_kind(prefix)
            base = {"archive": str(path), "record_offset": 0, "record_id": None, "url": None,
                    "content_type": None, "record_date": None, "filename": path.name}
            if kind == "pdf":
                digest, size = _hash_stream(stream, prefix, SourceLimits().max_payload_bytes)
                yield {**base, "kind": "pdf", "zip_member": None, "sha256": digest, "size_bytes": size}
            elif kind == "zip":
                stream.seek(0)
                spool = io.BytesIO(stream.read())
                for candidate in _zip_candidates(spool, SourceLimits()):
                    yield {**base, "zip_member": None, **candidate}


def materialize_file(source: dict[str, Any], destination: Path, limits: SourceLimits = SourceLimits()) -> str:
    """Materialize a plain-file source (validation inputs)."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.partial")
    try:
        with open_read_only(Path(source["archive"])) as stream, temporary.open("wb") as sink:
            if source.get("zip_member"):
                with zipfile.ZipFile(io.BytesIO(stream.read())) as archive, archive.open(source["zip_member"]) as member:
                    digest, _ = _hash_stream(member, b"", limits.max_payload_bytes, sink=sink)
            else:
                digest, _ = _hash_stream(stream, b"", limits.max_payload_bytes, sink=sink)
        if digest != source["sha256"]:
            raise ValueError(f"source_hash_mismatch:{digest}")
        os.replace(temporary, destination)
        return digest
    finally:
        temporary.unlink(missing_ok=True)


def discover_into_shard(
    archives: list[Path],
    shard: Path,
    protected_roots: list[Path],
    limits: SourceLimits = SourceLimits(),
) -> dict[str, int]:
    """Append candidates of unfinished archives to one append-only JSONL shard.

    Every archive ends with an ``archive_done`` (or ``archive_error``) line, so
    a restarted discovery skips finished archives. Candidates of an interrupted
    archive are appended again and deduplicated by the planner.
    """

    ensure_outside(shard, protected_roots)
    shard.parent.mkdir(parents=True, exist_ok=True)
    finished: set[str] = set()
    if shard.exists():
        data = shard.read_bytes()
        if data and not data.endswith(b"\n"):
            with shard.open("r+b") as handle:
                handle.truncate(data.rfind(b"\n") + 1)
        for line in shard.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if entry.get("type") in ("archive_done", "archive_error"):
                finished.add(entry["archive"])
    counts = {"archives": 0, "skipped": 0, "candidates": 0, "errors": 0}
    with shard.open("a", encoding="utf-8") as output:
        for archive in archives:
            if str(archive) in finished:
                counts["skipped"] += 1
                continue
            stat = archive.stat()
            found = 0
            try:
                for candidate in iter_archive_candidates(archive, limits, spool_directory=shard.parent):
                    output.write(json.dumps({"type": "candidate", **candidate}, ensure_ascii=False) + "\n")
                    found += 1
                closing = {"type": "archive_done", "archive": str(archive), "candidates": found}
            except SourceError as error:
                counts["errors"] += 1
                closing = {"type": "archive_error", "archive": str(archive), "candidates": found, "error": str(error)}
            closing.update(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
            output.write(json.dumps(closing) + "\n")
            output.flush()
            os.fsync(output.fileno())
            counts["archives"] += 1
            counts["candidates"] += found
    return counts
