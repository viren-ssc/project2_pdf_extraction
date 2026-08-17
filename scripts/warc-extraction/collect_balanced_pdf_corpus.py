"""Collect a balanced, provenance-preserving PDF corpus from WARC archives.

Source WARC archives are opened read-only. All writes are constrained to a
separate output root, and a process lock prevents concurrent collectors from
changing the same corpus state.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import random
import re
import signal
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, Iterator
from urllib.parse import urlparse


DEFAULT_ARCHIVES = (
    ("10408", Path("/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_10408"), 6667),
    ("7084", Path("/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_7084"), 6667),
    ("3935", Path("/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_3935"), 6666),
)
DEFAULT_MAX_PAYLOAD_MB = 512
ABSOLUTE_MAX_PAYLOAD_MB = 512
MAX_PDF_PAGES = 10_000
MAX_WARC_RECORDS = 100_000
MAX_WARC_PROCESSING_SECONDS = 600
MAX_ARCHIVE_WARC_FILES = 1_000_000
PDF_SIGNATURE_BYTES = 1024
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class WarcReadError(Exception):
    """Report a source WARC open or iteration failure."""


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line interface."""

    parser = argparse.ArgumentParser(
        description=(
            "Extract 20,000 unique PDFs, balanced across three read-only WARC "
            "archive roots."
        )
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--max-per-warc",
        type=int,
        default=25,
        help="Maximum PDFs accepted from one WARC file (default: 25).",
    )
    parser.add_argument(
        "--max-payload-mb",
        type=int,
        default=DEFAULT_MAX_PAYLOAD_MB,
        help="Maximum payload loaded into memory (default: 512 MiB).",
    )
    parser.add_argument(
        "--archive",
        action="append",
        nargs=3,
        metavar=("LABEL", "ROOT", "QUOTA"),
        help=(
            "Override defaults. Repeat for each archive with a label, "
            "read-only root, and target PDF count."
        ),
    )
    return parser


def archive_configuration(args: argparse.Namespace) -> list[tuple[str, Path, int]]:
    """Return validated archive labels, resolved roots, and quotas."""

    raw_archives = args.archive or DEFAULT_ARCHIVES
    archives: list[tuple[str, Path, int]] = []
    labels: set[str] = set()

    for raw_label, raw_root, raw_quota in raw_archives:
        label = str(raw_label).strip()
        root = Path(raw_root).expanduser().resolve(strict=True)
        quota = int(raw_quota)

        if not label or label in labels:
            raise ValueError(f"Archive label must be unique and nonempty: {label!r}")
        if quota <= 0:
            raise ValueError(f"Archive quota must be positive: {label}={quota}")
        if not root.is_dir():
            raise FileNotFoundError(f"WARC archive root not found: {root}")

        labels.add(label)
        archives.append((label, root, quota))

    return archives


def maximum_payload_bytes(maximum_megabytes: int) -> int:
    """Return a positive payload limit within the non-overridable ceiling."""

    if maximum_megabytes <= 0:
        raise ValueError("--max-payload-mb must be positive")
    if maximum_megabytes > ABSOLUTE_MAX_PAYLOAD_MB:
        raise ValueError(
            f"--max-payload-mb cannot exceed {ABSOLUTE_MAX_PAYLOAD_MB}"
        )
    return maximum_megabytes * 1024 * 1024


def paths_overlap(first: Path, second: Path) -> bool:
    """Return whether either resolved path contains the other."""

    return first == second or first in second.parents or second in first.parents


def prepare_output_root(output_value: Path, archive_roots: list[Path]) -> Path:
    """Create a non-symlinked output tree outside every archive root."""

    output_candidate = output_value.expanduser().absolute()
    existing_parent = output_candidate

    while not existing_parent.exists():
        if existing_parent.parent == existing_parent:
            break
        existing_parent = existing_parent.parent

    if existing_parent.is_symlink():
        raise ValueError(f"Output path has a symlinked ancestor: {existing_parent}")

    resolved_output = output_candidate.resolve(strict=False)

    for archive_root in archive_roots:
        if paths_overlap(resolved_output, archive_root):
            raise ValueError(
                f"Output root must be separate from WARC archives: {resolved_output}"
            )

    output_candidate.mkdir(parents=True, exist_ok=True, mode=0o700)

    if output_candidate.is_symlink():
        raise ValueError(f"Output root cannot be a symlink: {output_candidate}")

    for folder_name in ("pdfs", "manifests"):
        folder = output_candidate / folder_name
        folder.mkdir(exist_ok=True, mode=0o700)
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError(f"Output folder must be a real directory: {folder}")

    os.chmod(output_candidate, 0o700)
    os.chmod(output_candidate / "pdfs", 0o700)
    os.chmod(output_candidate / "manifests", 0o700)
    return output_candidate


@contextmanager
def collection_lock(output_root: Path) -> Iterator[None]:
    """Hold an exclusive Linux lock for all corpus state changes."""

    import fcntl

    lock_path = output_root / ".collection.lock"
    if lock_path.is_symlink():
        raise ValueError(f"Collection lock cannot be a symlink: {lock_path}")

    with lock_path.open("a+b") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"Another collector already owns the corpus lock: {lock_path}"
            ) from error
        yield


def header_indicates_pdf(record: Any) -> bool:
    """Return whether WARC metadata, HTTP metadata, or URL indicates a PDF."""

    url = record.rec_headers.get_header("WARC-Target-URI") or ""
    identified_type = (
        record.rec_headers.get_header("WARC-Identified-Payload-Type") or ""
    )
    http_type = ""
    if record.http_headers:
        http_type = record.http_headers.get_header("Content-Type") or ""

    return (
        "pdf" in identified_type.lower()
        or "pdf" in http_type.lower()
        or urlparse(url).path.lower().endswith(".pdf")
    )


def read_pdf_candidate(record: Any, maximum_bytes: int) -> tuple[bytes | None, str]:
    """Read one candidate with a hard memory bound."""

    try:
        stream = record.content_stream()
        prefix_size = min(PDF_SIGNATURE_BYTES, maximum_bytes + 1)
        prefix = stream.read(prefix_size)

        if len(prefix) > maximum_bytes:
            return None, "payload_too_large"

        has_signature = prefix.lstrip().startswith(b"%PDF-")

        if not has_signature and not header_indicates_pdf(record):
            return None, "not_pdf"

        remainder = stream.read(maximum_bytes - len(prefix) + 1)
        payload = prefix + remainder
    except Exception as error:
        raise WarcReadError(f"Could not read WARC response payload: {error}") from error

    if len(payload) > maximum_bytes:
        return None, "payload_too_large"
    return payload, "candidate"


def iter_warc_records(
    warc_path: Path,
    archive_iterator_factory: Any | None = None,
) -> Iterator[Any]:
    """Yield records while converting only source-read failures to one type."""

    if archive_iterator_factory is None:
        from warcio.archiveiterator import ArchiveIterator

        archive_iterator_factory = ArchiveIterator

    try:
        with warc_path.open("rb") as stream:
            iterator = iter(archive_iterator_factory(stream))
            while True:
                try:
                    yield next(iterator)
                except StopIteration:
                    break
                except Exception as error:
                    raise WarcReadError(
                        f"Could not parse WARC file {warc_path}: {error}"
                    ) from error
    except OSError as error:
        raise WarcReadError(
            f"Could not read WARC file {warc_path}: {error}"
        ) from error


def valid_pdf(payload: bytes) -> tuple[bool, int | None, str]:
    """Perform bounded structural checks without invoking a native PDF parser."""

    header = re.search(br"%PDF-[0-9]+\.[0-9]+", payload[:PDF_SIGNATURE_BYTES])
    if header is None:
        return False, None, "missing_pdf_signature"

    eof_offset = payload.rfind(b"%%EOF")
    if eof_offset < 0 or len(payload) - eof_offset > PDF_SIGNATURE_BYTES:
        return False, None, "missing_pdf_eof"
    if b"/Encrypt" in payload:
        return False, None, "encrypted_pdf"

    startxref_offset = payload.rfind(b"startxref", 0, eof_offset)
    if startxref_offset < 0:
        return False, None, "missing_startxref"
    offset_match = re.match(
        br"\s*([0-9]+)",
        payload[startxref_offset + len(b"startxref"):eof_offset],
    )
    if offset_match is None:
        return False, None, "invalid_startxref"

    xref_offset = int(offset_match.group(1))
    if xref_offset >= len(payload):
        return False, None, "startxref_out_of_bounds"
    xref_prefix = payload[xref_offset:xref_offset + 64].lstrip()
    if not xref_prefix.startswith(b"xref") and re.match(
        br"[0-9]+\s+[0-9]+\s+obj\b", xref_prefix
    ) is None:
        return False, None, "invalid_xref_target"

    page_count = len(re.findall(br"/Type\s*/Page(?!s\b)", payload))
    if page_count > MAX_PDF_PAGES:
        return False, page_count, "pdf_page_limit_exceeded"

    # Page objects can live in compressed object streams, so zero observable
    # page markers means the exact count is deferred to the extraction job.
    return True, page_count or None, ""


@contextmanager
def warc_deadline(maximum_seconds: int) -> Iterator[None]:
    """Interrupt WARC iteration and decompression at a hard Linux deadline."""

    if maximum_seconds <= 0:
        raise ValueError("WARC processing deadline must be positive")
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def deadline_reached(signum: int, frame: Any) -> None:
        raise WarcReadError("WARC processing deadline reached")

    previous_handler = signal.signal(signal.SIGALRM, deadline_reached)
    signal.setitimer(signal.ITIMER_REAL, maximum_seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def hash_file(path: Path) -> str:
    """Calculate SHA-256 without loading a saved PDF into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(
    manifest_path: Path,
    pdf_folder: Path,
    archive_labels: set[str],
) -> tuple[set[str], dict[str, int], dict[str, int]]:
    """Verify checkpoint rows and rebuild unique archive and WARC counts."""

    hashes: set[str] = set()
    archive_counts: dict[str, int] = {}
    warc_counts: dict[str, int] = {}
    if not manifest_path.is_file():
        return hashes, archive_counts, warc_counts
    if manifest_path.is_symlink():
        raise ValueError(f"Manifest cannot be a symlink: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as manifest:
        for line_number, line in enumerate(manifest, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                digest = str(entry["sha256"])
                archive_label = str(entry["archive_label"])
                warc_path = str(entry["warc_path"])
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise ValueError(
                    f"Invalid checkpoint at {manifest_path}:{line_number}: {error}"
                ) from error

            if not SHA256_PATTERN.fullmatch(digest):
                raise ValueError(f"Invalid SHA-256 at manifest line {line_number}")
            if archive_label not in archive_labels:
                raise ValueError(
                    f"Unknown archive label at manifest line {line_number}: "
                    f"{archive_label}"
                )
            if digest in hashes:
                continue

            pdf_path = pdf_folder / f"{digest}.pdf"
            if pdf_path.is_symlink() or not pdf_path.is_file():
                raise ValueError(f"Checkpoint PDF is missing or a symlink: {pdf_path}")
            if hash_file(pdf_path) != digest:
                raise ValueError(f"Checkpoint PDF hash mismatch: {pdf_path}")

            hashes.add(digest)
            archive_counts[archive_label] = archive_counts.get(archive_label, 0) + 1
            warc_counts[warc_path] = warc_counts.get(warc_path, 0) + 1

    return hashes, archive_counts, warc_counts


def append_jsonl(output_file: BinaryIO, entry: dict[str, Any]) -> None:
    """Append and durably flush one JSON checkpoint record."""

    output_file.write((json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8"))
    output_file.flush()
    os.fsync(output_file.fileno())


def save_pdf_atomically(pdf_path: Path, payload: bytes, digest: str) -> None:
    """Write a temporary sibling and atomically finalize without replacement."""

    if pdf_path.is_symlink():
        raise ValueError(f"Corpus PDF cannot be a symlink: {pdf_path}")
    if pdf_path.exists():
        if not pdf_path.is_file() or hash_file(pdf_path) != digest:
            raise ValueError(f"Existing corpus PDF is invalid: {pdf_path}")
        return

    temporary_path = pdf_path.with_name(f".{digest}.{os.getpid()}.partial")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(temporary_path, flags, 0o600)
    with os.fdopen(descriptor, "wb") as output_file:
        output_file.write(payload)
        output_file.flush()
        os.fsync(output_file.fileno())
    temporary_path.rename(pdf_path)


def provenance_entry(
    record: Any,
    archive_label: str,
    warc_path: Path,
    digest: str,
    payload_size: int,
    page_count: int | None,
    pdf_path: Path,
) -> dict[str, Any]:
    """Build the manifest entry for one accepted payload."""

    http_type = ""
    if record.http_headers:
        http_type = record.http_headers.get_header("Content-Type") or ""
    return {
        "archive_label": archive_label,
        "warc_path": str(warc_path),
        "warc_record_id": record.rec_headers.get_header("WARC-Record-ID") or "",
        "url": record.rec_headers.get_header("WARC-Target-URI") or "",
        "identified_payload_type": (
            record.rec_headers.get_header("WARC-Identified-Payload-Type") or ""
        ),
        "http_content_type": http_type,
        "sha256": digest,
        "size_bytes": payload_size,
        "page_count": page_count,
        "pdf_file": str(pdf_path),
    }


def collect_from_warc(
    warc_path: Path,
    archive_label: str,
    quota: int,
    max_per_warc: int,
    maximum_bytes: int,
    pdf_folder: Path,
    manifest: BinaryIO,
    hashes: set[str],
    archive_counts: dict[str, int],
    warc_counts: dict[str, int],
    max_records: int = MAX_WARC_RECORDS,
    maximum_seconds: int = MAX_WARC_PROCESSING_SECONDS,
) -> int:
    """Collect within the persistent per-file cap from one read-only WARC."""

    accepted = warc_counts.get(str(warc_path), 0)
    if accepted >= max_per_warc:
        return 0
    accepted_this_run = 0
    records_seen = 0
    with warc_deadline(maximum_seconds):
        records = itertools.islice(iter_warc_records(warc_path), max_records)
        for record in records:
            records_seen += 1
            if archive_counts.get(archive_label, 0) >= quota:
                break
            if accepted >= max_per_warc:
                break
            if record.rec_type != "response":
                continue

            payload, status = read_pdf_candidate(record, maximum_bytes)
            if status == "payload_too_large":
                print(f"Payload over limit skipped in {warc_path}", flush=True)
                continue
            if payload is None:
                continue

            digest = hashlib.sha256(payload).hexdigest()
            if digest in hashes:
                continue
            is_valid, page_count, validation_error = valid_pdf(payload)
            if not is_valid:
                print(
                    f"Invalid PDF skipped in {warc_path}: {validation_error}",
                    flush=True,
                )
                continue

            pdf_path = pdf_folder / f"{digest}.pdf"
            save_pdf_atomically(pdf_path, payload, digest)
            entry = provenance_entry(
                record,
                archive_label,
                warc_path,
                digest,
                len(payload),
                page_count,
                pdf_path,
            )
            append_jsonl(manifest, entry)
            hashes.add(digest)
            archive_counts[archive_label] = archive_counts.get(archive_label, 0) + 1
            accepted += 1
            accepted_this_run += 1
            warc_counts[str(warc_path)] = accepted
            print(
                f"[{archive_label}] {archive_counts[archive_label]}/{quota} "
                f"from {warc_path.name}: {digest}.pdf",
                flush=True,
            )

    return accepted_this_run


def ordered_warc_files(archive_root: Path, archive_label: str) -> list[Path]:
    """Return a deterministic shuffled order that spans archive name ranges."""

    warc_files: list[Path] = []
    for warc_path in archive_root.rglob("*.warc.gz"):
        warc_files.append(warc_path)
        if len(warc_files) > MAX_ARCHIVE_WARC_FILES:
            raise ValueError("Archive WARC file count exceeds safety limit")
    warc_files.sort()
    random.Random(f"project2-balanced-{archive_label}").shuffle(warc_files)
    return warc_files


def main() -> None:
    """Collect the requested balanced corpus."""

    args = build_parser().parse_args()
    if args.max_per_warc <= 0:
        raise ValueError("--max-per-warc must be positive")

    archives = archive_configuration(args)
    archive_labels = {label for label, _, _ in archives}
    output_root = prepare_output_root(
        args.output_root,
        [root for _, root, _ in archives],
    )
    pdf_folder = output_root / "pdfs"
    manifest_folder = output_root / "manifests"
    manifest_path = manifest_folder / "pdf_corpus.jsonl"
    error_path = manifest_folder / "warc_errors.jsonl"
    maximum_bytes = maximum_payload_bytes(args.max_payload_mb)

    with collection_lock(output_root):
        hashes, archive_counts, warc_counts = load_checkpoint(
            manifest_path,
            pdf_folder,
            archive_labels,
        )
        print(f"Output root: {output_root}")
        print(f"Verified unique PDFs: {len(hashes)}")
        print("WARC archives are opened read-only.")

        if manifest_path.is_symlink() or error_path.is_symlink():
            raise ValueError("Corpus JSONL files cannot be symlinks")

        append_flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        if hasattr(os, "O_NOFOLLOW"):
            append_flags |= os.O_NOFOLLOW
        manifest_fd = os.open(manifest_path, append_flags, 0o600)
        error_fd = os.open(error_path, append_flags, 0o600)
        os.fchmod(manifest_fd, 0o600)
        os.fchmod(error_fd, 0o600)
        with os.fdopen(manifest_fd, "ab") as manifest, os.fdopen(
            error_fd, "ab"
        ) as errors:
            for archive_label, archive_root, quota in archives:
                existing = archive_counts.get(archive_label, 0)
                if existing >= quota:
                    print(f"[{archive_label}] complete: {existing}/{quota}")
                    continue

                warc_files = ordered_warc_files(archive_root, archive_label)
                print(
                    f"[{archive_label}] scanning {len(warc_files)} WARC files "
                    f"for {quota - existing} PDFs",
                    flush=True,
                )
                for warc_path in warc_files:
                    if archive_counts.get(archive_label, 0) >= quota:
                        break
                    try:
                        collect_from_warc(
                            warc_path,
                            archive_label,
                            quota,
                            args.max_per_warc,
                            maximum_bytes,
                            pdf_folder,
                            manifest,
                            hashes,
                            archive_counts,
                            warc_counts,
                        )
                    except WarcReadError as error:
                        append_jsonl(
                            errors,
                            {
                                "archive_label": archive_label,
                                "warc_path": str(warc_path),
                                "error": str(error),
                            },
                        )
                        print(f"WARC skipped after read error: {warc_path}", flush=True)

                completed = archive_counts.get(archive_label, 0)
                if completed < quota:
                    print(f"[{archive_label}] collected only {completed}/{quota}")

        targets = {label: quota for label, _, quota in archives}
        complete = all(
            archive_counts.get(label, 0) == quota
            for label, quota in targets.items()
        )
        summary = {
            "target_total": sum(targets.values()),
            "collected_total": sum(archive_counts.get(label, 0) for label in targets),
            "archive_counts": archive_counts,
            "archive_targets": targets,
            "max_per_warc": args.max_per_warc,
            "max_payload_mb": args.max_payload_mb,
            "ordering": "deterministic-shuffle:project2-balanced-{archive_label}",
            "manifest": str(manifest_path),
            "pdf_folder": str(pdf_folder),
            "complete": complete,
        }
        summary_path = manifest_folder / "collection_summary.json"
        if summary_path.is_symlink():
            raise ValueError(f"Summary cannot be a symlink: {summary_path}")
        summary_payload = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        temporary_summary = summary_path.with_name(
            f".{summary_path.name}.{os.getpid()}.partial"
        )
        descriptor = os.open(
            temporary_summary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                output.write(summary_payload)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary_summary, summary_path)
        finally:
            temporary_summary.unlink(missing_ok=True)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if not complete:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
