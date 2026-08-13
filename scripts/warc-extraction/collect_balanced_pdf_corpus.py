"""Collect a balanced, provenance-preserving PDF corpus from WARC archives.

The WARC archives are always opened read-only. Extracted PDFs and the append-only
manifest are written only below the requested output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlparse

import fitz
from warcio.archiveiterator import ArchiveIterator


DEFAULT_ARCHIVES = (
    ("10408", Path("/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_10408"), 6667),
    ("7084", Path("/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_7084"), 6667),
    ("3935", Path("/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_3935"), 6666),
)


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
        "--archive",
        action="append",
        nargs=3,
        metavar=("LABEL", "ROOT", "QUOTA"),
        help=(
            "Override the defaults. Repeat once per archive with a label, "
            "read-only root path, and target PDF count."
        ),
    )
    return parser


def archive_configuration(args: argparse.Namespace) -> list[tuple[str, Path, int]]:
    """Return validated archive labels, roots, and quotas."""

    raw_archives = args.archive or DEFAULT_ARCHIVES
    archives: list[tuple[str, Path, int]] = []
    labels: set[str] = set()

    for raw_label, raw_root, raw_quota in raw_archives:
        label = str(raw_label).strip()
        root = Path(raw_root).expanduser().resolve()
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


def looks_like_pdf(record: Any, payload: bytes) -> bool:
    """Return whether headers, URL, or payload signature indicate a PDF."""

    url = record.rec_headers.get_header("WARC-Target-URI") or ""
    identified_type = (
        record.rec_headers.get_header("WARC-Identified-Payload-Type") or ""
    )
    http_type = ""

    if record.http_headers:
        http_type = record.http_headers.get_header("Content-Type") or ""

    url_path = urlparse(url).path.lower()
    signature = payload[:1024].lstrip().startswith(b"%PDF-")
    return (
        signature
        or "pdf" in identified_type.lower()
        or "pdf" in http_type.lower()
        or url_path.endswith(".pdf")
    )


def valid_pdf(payload: bytes) -> tuple[bool, int, str]:
    """Validate a payload with PyMuPDF and return validity, pages, and error."""

    try:
        with fitz.open(stream=payload, filetype="pdf") as document:
            return True, document.page_count, ""
    except Exception as error:
        return False, 0, str(error)


def load_checkpoint(
    manifest_path: Path,
    pdf_folder: Path,
) -> tuple[set[str], dict[str, int]]:
    """Load completed hashes and per-archive counts from an existing manifest."""

    hashes: set[str] = set()
    counts: dict[str, int] = {}

    if not manifest_path.is_file():
        return hashes, counts

    with manifest_path.open("r", encoding="utf-8") as manifest:
        for line_number, line in enumerate(manifest, start=1):
            if not line.strip():
                continue

            try:
                entry = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid checkpoint at {manifest_path}:{line_number}: {error}"
                ) from error

            digest = str(entry["sha256"])
            pdf_path = pdf_folder / f"{digest}.pdf"

            # Only count entries whose payload still exists. This keeps resume
            # behavior honest after an interrupted or manually moved corpus.
            if not pdf_path.is_file():
                continue

            hashes.add(digest)
            archive_label = str(entry["archive_label"])
            counts[archive_label] = counts.get(archive_label, 0) + 1

    return hashes, counts


def append_manifest_entry(manifest: BinaryIO, entry: dict[str, Any]) -> None:
    """Append and durably flush one completed extraction checkpoint."""

    payload = (json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8")
    manifest.write(payload)
    manifest.flush()
    os.fsync(manifest.fileno())


def save_pdf_exclusively(pdf_path: Path, payload: bytes, digest: str) -> None:
    """Create one PDF, or verify an identical payload already exists."""

    try:
        with pdf_path.open("xb") as output_file:
            output_file.write(payload)
            output_file.flush()
            os.fsync(output_file.fileno())
    except FileExistsError:
        existing_digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()

        if existing_digest != digest:
            raise RuntimeError(
                f"Existing corpus file does not match its hash name: {pdf_path}"
            )


def collect_from_warc(
    warc_path: Path,
    archive_label: str,
    quota: int,
    max_per_warc: int,
    pdf_folder: Path,
    manifest: BinaryIO,
    hashes: set[str],
    counts: dict[str, int],
) -> int:
    """Collect up to the per-file limit without modifying the WARC file."""

    accepted = 0

    with warc_path.open("rb") as stream:
        for record in ArchiveIterator(stream):
            if counts.get(archive_label, 0) >= quota or accepted >= max_per_warc:
                break
            if record.rec_type != "response":
                continue

            payload = record.content_stream().read()

            if not looks_like_pdf(record, payload):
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

            save_pdf_exclusively(pdf_path, payload, digest)

            url = record.rec_headers.get_header("WARC-Target-URI") or ""
            record_id = record.rec_headers.get_header("WARC-Record-ID") or ""
            identified_type = (
                record.rec_headers.get_header("WARC-Identified-Payload-Type")
                or ""
            )
            http_type = ""

            if record.http_headers:
                http_type = record.http_headers.get_header("Content-Type") or ""

            entry = {
                "archive_label": archive_label,
                "warc_path": str(warc_path),
                "warc_record_id": record_id,
                "url": url,
                "identified_payload_type": identified_type,
                "http_content_type": http_type,
                "sha256": digest,
                "size_bytes": len(payload),
                "page_count": page_count,
                "pdf_file": str(pdf_path),
            }
            append_manifest_entry(manifest, entry)
            hashes.add(digest)
            counts[archive_label] = counts.get(archive_label, 0) + 1
            accepted += 1
            print(
                f"[{archive_label}] {counts[archive_label]}/{quota} "
                f"from {warc_path.name}: {digest}.pdf",
                flush=True,
            )

    return accepted


def main() -> None:
    """Collect the requested balanced corpus."""

    args = build_parser().parse_args()

    if args.max_per_warc <= 0:
        raise ValueError("--max-per-warc must be positive")

    archives = archive_configuration(args)
    output_root = args.output_root.expanduser().resolve()
    pdf_folder = output_root / "pdfs"
    manifest_folder = output_root / "manifests"
    pdf_folder.mkdir(parents=True, exist_ok=True)
    manifest_folder.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_folder / "pdf_corpus.jsonl"
    hashes, counts = load_checkpoint(manifest_path, pdf_folder)

    print(f"Output root: {output_root}")
    print(f"Existing unique PDFs: {len(hashes)}")
    print("WARC archives are opened read-only.")

    with manifest_path.open("ab") as manifest:
        for archive_label, archive_root, quota in archives:
            existing = counts.get(archive_label, 0)

            if existing >= quota:
                print(f"[{archive_label}] quota already complete: {existing}/{quota}")
                continue

            warc_files = sorted(archive_root.rglob("*.warc.gz"))
            print(
                f"[{archive_label}] scanning {len(warc_files)} WARC files "
                f"for {quota - existing} PDFs",
                flush=True,
            )

            for warc_path in warc_files:
                if counts.get(archive_label, 0) >= quota:
                    break

                collect_from_warc(
                    warc_path=warc_path,
                    archive_label=archive_label,
                    quota=quota,
                    max_per_warc=args.max_per_warc,
                    pdf_folder=pdf_folder,
                    manifest=manifest,
                    hashes=hashes,
                    counts=counts,
                )

            completed = counts.get(archive_label, 0)
            if completed < quota:
                print(
                    f"[{archive_label}] WARNING: collected {completed}/{quota}. "
                    "Increase --max-per-warc or inspect archive availability.",
                    flush=True,
                )

    summary = {
        "target_total": sum(quota for _, _, quota in archives),
        "collected_total": len(hashes),
        "archive_counts": counts,
        "archive_targets": {label: quota for label, _, quota in archives},
        "manifest": str(manifest_path),
        "pdf_folder": str(pdf_folder),
    }
    summary_path = manifest_folder / "collection_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if summary["collected_total"] != summary["target_total"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
