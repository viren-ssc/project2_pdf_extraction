#!/usr/bin/env python3

"""Audit source payloads and publish a normalized recoverable-PDF manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO


PDF_HEADER = b"%PDF-"
ZIP_HEADERS = {b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"}
DEFAULT_HEADER_BYTES = 1024
DEFAULT_MAX_MEMBER_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = 1024 * 1024 * 1024
DEFAULT_MAX_MEMBERS = 1000
DEFAULT_MAX_COMPRESSION_RATIO = 100.0
COPY_CHUNK_BYTES = 1024 * 1024
SCHEMA_VERSION = "pdf-input-preparation-1.1"
RESOURCE_INSPECTION_VERSION = "bounded-pymupdf-1.0"
RESOURCE_SAMPLE_PAGES = 32
NATIVE_TEXT_THRESHOLD = 20


@dataclass(frozen=True)
class SafetyLimits:
    """Fixed limits applied before and while reading archive members."""

    max_member_bytes: int = DEFAULT_MAX_MEMBER_BYTES
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES
    max_members: int = DEFAULT_MAX_MEMBERS
    max_compression_ratio: float = DEFAULT_MAX_COMPRESSION_RATIO
    header_bytes: int = DEFAULT_HEADER_BYTES


def create_private_directory(path: Path, *, parents: bool = False) -> None:
    """Create a private directory without breaking inherited Windows ACLs."""

    path.mkdir(parents=parents, exist_ok=True)
    if os.name != "nt":
        path.chmod(0o700)


def write_jsonl_atomically(path: Path, rows: list[dict[str, Any]]) -> None:
    """Create a JSONL file without exposing a partially written manifest."""

    if path.exists():
        raise FileExistsError(f"Refusing to replace sealed manifest: {path}")

    create_private_directory(path.parent, parents=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".partial"
    )
    temporary = Path(temporary_name)

    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        if os.name != "nt":
            path.chmod(0o440)
    finally:
        temporary.unlink(missing_ok=True)


def read_source_records(path: Path) -> list[str]:
    """Read every manifest record in its original order."""

    if not path.is_file():
        raise FileNotFoundError(f"Input manifest does not exist: {path}")

    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def resolve_source_path(source_root: Path, value: str) -> Path | None:
    """Resolve one relative source path without permitting root escape."""

    relative = Path(value)

    if relative.is_absolute() or value in {".", ".."}:
        return None

    try:
        candidate = (source_root / relative).resolve(strict=False)
        candidate.relative_to(source_root)
    except (OSError, ValueError):
        return None

    return candidate


def initial_bytes(path: Path, count: int) -> bytes:
    with path.open("rb") as source:
        return source.read(count)


def find_pdf_header(value: bytes) -> int | None:
    """Return the PDF header offset when it occurs in the allowed prefix."""

    offset = value.find(PDF_HEADER)
    return offset if offset >= 0 else None


def validate_pdf(path: Path, header_bytes: int) -> tuple[bool, str, int | None]:
    """Require a nearby PDF header and a document PyMuPDF can open."""

    header_offset = find_pdf_header(initial_bytes(path, header_bytes))

    if header_offset is None:
        return False, "missing_pdf_header", None

    try:
        import pymupdf

        with pymupdf.open(path) as document:
            if document.needs_pass:
                return False, "encrypted_pdf", header_offset
            document.load_page(0) if document.page_count else None
    except Exception as error:
        return False, f"invalid_pdf:{type(error).__name__}", header_offset

    return True, "", header_offset


def evenly_spaced_page_indices(page_count: int, limit: int) -> list[int]:
    """Choose deterministic page indices spanning the complete document."""

    if page_count <= limit:
        return list(range(page_count))
    return sorted({round(index * (page_count - 1) / (limit - 1)) for index in range(limit)})


def inspect_resource_features(path: Path) -> dict[str, Any]:
    """Collect bounded PyMuPDF features used for initial CPU sizing."""

    import pymupdf

    with pymupdf.open(path) as document:
        page_count = document.page_count
        sample_indices = evenly_spaced_page_indices(page_count, RESOURCE_SAMPLE_PAGES)
        sampled_pages = []
        for page_index in sample_indices:
            page = document.load_page(page_index)
            native_characters = len("".join(page.get_text("text").split()))
            sampled_pages.append({
                "page_number": page_index + 1,
                "native_text_characters": native_characters,
                "image_count": len(page.get_images(full=True)),
                "widget_count": len(list(page.widgets() or [])),
                "is_scanned_candidate": native_characters < NATIVE_TEXT_THRESHOLD,
            })

    scale = page_count / len(sampled_pages) if sampled_pages else 0.0
    return {
        "schema_version": RESOURCE_INSPECTION_VERSION,
        "page_count": page_count,
        "sampled_page_count": len(sampled_pages),
        "sampled_pages": sampled_pages,
        "estimated_scanned_page_count": round(
            sum(page["is_scanned_candidate"] for page in sampled_pages) * scale
        ),
        "estimated_image_count": round(
            sum(page["image_count"] for page in sampled_pages) * scale
        ),
        "estimated_widget_count": round(
            sum(page["widget_count"] for page in sampled_pages) * scale
        ),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(COPY_CHUNK_BYTES), b""):
            digest.update(chunk)

    return digest.hexdigest()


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
    mode = member.external_attr >> 16
    return stat.S_ISLNK(mode)


def member_is_regular(member: zipfile.ZipInfo) -> bool:
    """Accept regular files and members without a Unix file type."""

    mode = member.external_attr >> 16
    file_type = stat.S_IFMT(mode)
    return file_type == 0 or stat.S_ISREG(mode)


def compression_ratio(member: zipfile.ZipInfo) -> float:
    if member.file_size == 0:
        return 0.0
    if member.compress_size == 0:
        return float("inf")
    return member.file_size / member.compress_size


def stream_member(
    source: BinaryIO,
    destination: Path,
    max_bytes: int,
) -> int:
    """Stream one member with an independent expanded-size guard."""

    written = 0

    with destination.open("xb") as output:
        while True:
            chunk = source.read(COPY_CHUNK_BYTES)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                raise ValueError("member_exceeded_stream_limit")
            output.write(chunk)

    return written


def publish_recovered_pdf(temporary: Path, recovered_root: Path, digest: str) -> Path:
    """Atomically publish a content-addressed recovered PDF."""

    create_private_directory(recovered_root, parents=True)
    target = recovered_root / f"{digest}.pdf"

    if target.exists():
        if sha256_file(target) != digest:
            raise RuntimeError(f"Recovered PDF hash collision at {target}")
        return target

    publication = recovered_root / f".{digest}.{os.getpid()}.partial"
    try:
        shutil.copyfile(temporary, publication)
        os.replace(publication, target)
    finally:
        publication.unlink(missing_ok=True)
    if os.name != "nt":
        target.chmod(0o440)
    return target


def relationship(
    source_index: int,
    source_record: str,
    method: str,
    member_name: str | None,
    header_offset: int,
) -> dict[str, Any]:
    return {
        "source_index": source_index,
        "source_record": source_record,
        "archive_member_name": member_name,
        "recovery_method": method,
        "pdf_header_offset": header_offset,
    }


def add_document(
    documents: dict[str, dict[str, Any]],
    path: Path,
    digest: str,
    relation: dict[str, Any],
) -> None:
    record = documents.setdefault(
        digest,
        {
            "schema_version": SCHEMA_VERSION,
            "document_id": digest,
            "sha256": digest,
            "effective_path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "source_indices": [],
            "archive_member_names": [],
            "recovery_methods": [],
            "source_relationships": [],
        },
    )
    record["source_indices"].append(relation["source_index"])
    if relation["archive_member_name"] is not None:
        record["archive_member_names"].append(relation["archive_member_name"])
    record["recovery_methods"].append(relation["recovery_method"])
    record["source_relationships"].append(relation)


def audit_zip(
    path: Path,
    source_index: int,
    source_record: str,
    recovered_root: Path,
    documents: dict[str, dict[str, Any]],
    limits: SafetyLimits,
) -> dict[str, Any]:
    """Inspect a ZIP without extracting member paths into the filesystem."""

    audit: dict[str, Any] = {
        "classification": "zip_container",
        "reason": "",
        "members": [],
        "recovered_document_ids": [],
    }

    try:
        archive = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile) as error:
        audit.update(
            classification="invalid_source",
            reason=f"corrupt_zip:{type(error).__name__}",
        )
        return audit

    with archive:
        members = archive.infolist()

        if len(members) > limits.max_members:
            audit.update(classification="invalid_source", reason="zip_member_limit")
            return audit

        total_size = sum(member.file_size for member in members)
        if total_size > limits.max_total_bytes:
            audit.update(
                classification="invalid_source",
                reason="zip_total_uncompressed_limit",
            )
            return audit

        temporary_root = recovered_root.parent / f".member-staging-{uuid.uuid4().hex}"
        temporary_root.mkdir(parents=True)

        try:
            streamed_total = 0

            for member_index, member in enumerate(members):
                member_audit: dict[str, Any] = {
                    "member_index": member_index,
                    "name": member.filename,
                    "size_bytes": member.file_size,
                    "compressed_size_bytes": member.compress_size,
                    "classification": "rejected",
                    "reason": "",
                }

                if member.is_dir():
                    member_audit["reason"] = "directory"
                elif member_is_link(member):
                    member_audit["reason"] = "link"
                elif not member_is_regular(member):
                    member_audit["reason"] = "non_regular_member"
                elif not safe_member_name(member.filename):
                    member_audit["reason"] = "unsafe_member_path"
                elif member.flag_bits & 0x1:
                    member_audit["reason"] = "encrypted_member"
                elif member.file_size > limits.max_member_bytes:
                    member_audit["reason"] = "member_size_limit"
                elif compression_ratio(member) > limits.max_compression_ratio:
                    member_audit["reason"] = "compression_ratio_limit"
                elif streamed_total >= limits.max_total_bytes:
                    member_audit["reason"] = "zip_total_stream_limit"
                else:
                    temporary = temporary_root / f"member-{member_index:06d}"
                    try:
                        remaining_total = limits.max_total_bytes - streamed_total
                        with archive.open(member, "r") as member_source:
                            written = stream_member(
                                member_source,
                                temporary,
                                min(limits.max_member_bytes, remaining_total),
                            )
                        streamed_total += written
                        prefix = initial_bytes(temporary, limits.header_bytes)
                        if prefix[:4] in ZIP_HEADERS:
                            member_audit["reason"] = "nested_archive"
                        else:
                            valid, reason, header_offset = validate_pdf(
                                temporary, limits.header_bytes
                            )
                            if not valid:
                                member_audit["reason"] = reason
                            else:
                                assert header_offset is not None
                                digest = sha256_file(temporary)
                                published = publish_recovered_pdf(
                                    temporary, recovered_root, digest
                                )
                                relation = relationship(
                                    source_index,
                                    source_record,
                                    "zip_member",
                                    member.filename,
                                    header_offset,
                                )
                                add_document(
                                    documents, published, digest, relation
                                )
                                member_audit.update(
                                    classification="pdf",
                                    reason="",
                                    document_id=digest,
                                    sha256=digest,
                                    effective_path=str(published.resolve()),
                                    pdf_header_offset=header_offset,
                                )
                                audit["recovered_document_ids"].append(digest)
                    except (
                        OSError,
                        RuntimeError,
                        ValueError,
                        zipfile.BadZipFile,
                    ) as error:
                        member_audit["reason"] = (
                            str(error)
                            if str(error)
                            else f"member_read_error:{type(error).__name__}"
                        )
                    finally:
                        temporary.unlink(missing_ok=True)

                audit["members"].append(member_audit)
        finally:
            shutil.rmtree(temporary_root, ignore_errors=True)

    if not audit["recovered_document_ids"]:
        audit["reason"] = "zip_without_valid_pdfs"
    else:
        audit["recovered_document_ids"] = list(
            dict.fromkeys(audit["recovered_document_ids"])
        )
    return audit


def prepare_inputs(
    input_list: Path,
    source_root: Path,
    audit_path: Path,
    documents_path: Path,
    recovered_root: Path,
    limits: SafetyLimits | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Classify every source and return source and normalized manifests."""

    limits = limits or SafetyLimits()
    source_root = source_root.resolve(strict=True)
    sources = read_source_records(input_list)
    audits: list[dict[str, Any]] = []
    documents: dict[str, dict[str, Any]] = {}

    if audit_path.exists() or documents_path.exists() or recovered_root.exists():
        raise FileExistsError("Input preparation outputs already exist")
    create_private_directory(recovered_root, parents=True)

    for source_index, source_record in enumerate(sources):
        source_path = (
            resolve_source_path(source_root, source_record)
            if source_record
            else None
        )
        audit: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "source_index": source_index,
            "source_record": source_record,
            "source_path": str(source_path) if source_path else None,
            "classification": "invalid_source",
            "reason": "",
            "members": [],
            "recovered_document_ids": [],
        }

        if not source_record:
            audit["reason"] = "empty_source_record"
        elif source_path is None:
            audit["reason"] = "unsafe_source_path"
        elif not source_path.exists():
            audit["reason"] = "missing_file"
        elif not source_path.is_file():
            audit["reason"] = "not_a_regular_file"
        elif source_path.stat().st_size == 0:
            audit["reason"] = "empty_file"
        else:
            prefix = initial_bytes(source_path, limits.header_bytes)
            if prefix[:4] in ZIP_HEADERS:
                audit.update(
                    audit_zip(
                        source_path,
                        source_index,
                        source_record,
                        recovered_root,
                        documents,
                        limits,
                    )
                )
            elif find_pdf_header(prefix) is not None:
                valid, reason, header_offset = validate_pdf(
                    source_path, limits.header_bytes
                )
                if valid:
                    staging = recovered_root.parent / (
                        f".direct-staging-{uuid.uuid4().hex}"
                    )
                    create_private_directory(staging)
                    temporary = staging / "payload.partial"
                    try:
                        shutil.copyfile(source_path, temporary)
                        staged_valid, staged_reason, staged_header_offset = validate_pdf(
                            temporary, limits.header_bytes
                        )
                        if not staged_valid:
                            audit["reason"] = (
                                "source_changed_during_staging:" + staged_reason
                            )
                            audits.append(audit)
                            continue
                        assert staged_header_offset is not None
                        digest = sha256_file(temporary)
                        published = publish_recovered_pdf(
                            temporary, recovered_root, digest
                        )
                        add_document(
                            documents,
                            published,
                            digest,
                            relationship(
                                source_index,
                                source_record,
                                "direct_pdf",
                                None,
                                staged_header_offset,
                            ),
                        )
                    finally:
                        shutil.rmtree(staging, ignore_errors=True)
                    audit.update(
                        classification="direct_pdf",
                        reason="",
                        recovered_document_ids=[digest],
                        pdf_header_offset=staged_header_offset,
                    )
                else:
                    audit["reason"] = reason
            else:
                audit["reason"] = "unsupported_payload_signature"

        audits.append(audit)

    normalized = list(documents.values())
    from cpu_attempt_ledger import RetryConfiguration, predict_cpu_resources

    for record in normalized:
        record["source_indices"] = sorted(set(record["source_indices"]))
        record["archive_member_names"] = list(
            dict.fromkeys(record["archive_member_names"])
        )
        record["recovery_methods"] = list(dict.fromkeys(record["recovery_methods"]))
        record["recovery_method"] = record["recovery_methods"][0]
        try:
            features = inspect_resource_features(Path(record["effective_path"]))
        except Exception as error:
            features = {
                "schema_version": RESOURCE_INSPECTION_VERSION,
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
                "page_count": 0,
                "sampled_page_count": 0,
                "sampled_pages": [],
                "estimated_scanned_page_count": 0,
                "estimated_image_count": 0,
                "estimated_widget_count": 0,
            }
        record["resource_inspection"] = features
        record["resource_recommendation"] = predict_cpu_resources(
            {
                "page_count": features["page_count"],
                "estimated_scanned_page_count": features[
                    "estimated_scanned_page_count"
                ],
                "estimated_image_count": features["estimated_image_count"],
                "estimated_widget_count": features["estimated_widget_count"],
            },
            int(record["size_bytes"]),
            RetryConfiguration(),
        )

    write_jsonl_atomically(audit_path, audits)
    write_jsonl_atomically(documents_path, normalized)
    return audits, normalized


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit direct and ZIP-contained PDFs into durable manifests."
    )
    parser.add_argument("--input-list", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-audit", type=Path, required=True)
    parser.add_argument("--documents-jsonl", type=Path, required=True)
    parser.add_argument("--recovered-root", type=Path, required=True)
    parser.add_argument("--max-member-bytes", type=int, default=DEFAULT_MAX_MEMBER_BYTES)
    parser.add_argument("--max-total-bytes", type=int, default=DEFAULT_MAX_TOTAL_BYTES)
    parser.add_argument("--max-members", type=int, default=DEFAULT_MAX_MEMBERS)
    parser.add_argument(
        "--max-compression-ratio",
        type=float,
        default=DEFAULT_MAX_COMPRESSION_RATIO,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    limits = SafetyLimits(
        max_member_bytes=args.max_member_bytes,
        max_total_bytes=args.max_total_bytes,
        max_members=args.max_members,
        max_compression_ratio=args.max_compression_ratio,
    )
    audits, documents = prepare_inputs(
        args.input_list,
        args.source_root,
        args.source_audit,
        args.documents_jsonl,
        args.recovered_root,
        limits,
    )
    direct = sum(record["classification"] == "direct_pdf" for record in audits)
    archives = sum(record["classification"] == "zip_container" for record in audits)
    invalid = sum(record["classification"] == "invalid_source" for record in audits)
    recovered_members = sum(
        member.get("classification") == "pdf"
        for record in audits
        for member in record.get("members", [])
    )
    print(f"Original records: {len(audits)}")
    print(f"Direct PDFs: {direct}")
    print(f"ZIP containers: {archives}")
    print(f"Recovered PDF members: {recovered_members}")
    print(f"Invalid sources: {invalid}")
    print(f"Unique recoverable PDFs: {len(documents)}")
    return 0 if documents else 2


if __name__ == "__main__":
    raise SystemExit(main())
