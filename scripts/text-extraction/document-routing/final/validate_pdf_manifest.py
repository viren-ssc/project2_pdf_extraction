#!/usr/bin/env python3

"""Build a list containing only files with a real PDF header.

A valid file must:

1. Exist.
2. Be a regular file.
3. Be non-empty.
4. Start with the exact raw-byte signature b"%PDF-".

The script preserves the order of the original manifest.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


PDF_SIGNATURE = b"%PDF-"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter an input manifest so only files beginning "
            "with the PDF signature are retained."
        )
    )

    parser.add_argument(
        "--input-list",
        required=True,
        type=Path,
        help="Manifest containing one filename per line.",
    )

    parser.add_argument(
        "--pdf-root",
        required=True,
        type=Path,
        help="Folder containing the extracted WARC payloads.",
    )

    parser.add_argument(
        "--valid-list",
        required=True,
        type=Path,
        help="Output manifest containing valid PDFs only.",
    )

    parser.add_argument(
        "--invalid-report",
        required=True,
        type=Path,
        help="TSV report describing excluded records.",
    )

    return parser.parse_args()


def read_manifest(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Input manifest does not exist: {path}"
        )

    return [
        line.strip()
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def inspect_file(path: Path) -> tuple[bool, str, str]:
    """Return valid flag, failure reason, and initial-byte hex."""

    if not path.exists():
        return False, "missing_file", ""

    if not path.is_file():
        return False, "not_a_regular_file", ""

    size = path.stat().st_size

    if size == 0:
        return False, "empty_file", ""

    with path.open("rb") as source:
        initial_bytes = source.read(16)

    initial_hex = initial_bytes.hex()

    if not initial_bytes.startswith(PDF_SIGNATURE):
        return False, "missing_pdf_signature", initial_hex

    return True, "", initial_hex


def resolve_manifest_path(pdf_root: Path, filename: str) -> Path | None:
    """Resolve a plain manifest filename without allowing root escape."""

    manifest_path = Path(filename)

    if (
        manifest_path.is_absolute()
        or manifest_path.name != filename
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
    ):
        return None

    candidate = (pdf_root / manifest_path).resolve()

    try:
        candidate.relative_to(pdf_root)
    except ValueError:
        return None

    return candidate


def main() -> int:
    args = parse_arguments()

    input_list = args.input_list.resolve()
    pdf_root = args.pdf_root.resolve()
    valid_list = args.valid_list.resolve()
    invalid_report = args.invalid_report.resolve()

    filenames = read_manifest(input_list)

    valid_records: list[str] = []
    invalid_records: list[dict[str, object]] = []

    for source_index, filename in enumerate(filenames):
        pdf_path = resolve_manifest_path(pdf_root, filename)

        if pdf_path is None:
            invalid_records.append(
                {
                    "source_index": source_index,
                    "filename": filename,
                    "reason": "unsafe_manifest_path",
                    "first_16_bytes_hex": "",
                }
            )
            continue

        is_valid, reason, initial_hex = inspect_file(
            pdf_path
        )

        if is_valid:
            valid_records.append(filename)
            continue

        invalid_records.append(
            {
                "source_index": source_index,
                "filename": filename,
                "reason": reason,
                "first_16_bytes_hex": initial_hex,
            }
        )

    valid_list.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    invalid_report.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    valid_text = ""

    if valid_records:
        valid_text = "\n".join(valid_records) + "\n"

    valid_list.write_text(
        valid_text,
        encoding="utf-8",
    )

    with invalid_report.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as report_file:
        writer = csv.DictWriter(
            report_file,
            fieldnames=[
                "source_index",
                "filename",
                "reason",
                "first_16_bytes_hex",
            ],
            delimiter="\t",
        )

        writer.writeheader()
        writer.writerows(invalid_records)

    print(f"Original records: {len(filenames)}")
    print(f"Valid PDFs: {len(valid_records)}")
    print(f"Excluded records: {len(invalid_records)}")
    print(f"Valid list: {valid_list}")
    print(f"Invalid report: {invalid_report}")

    if invalid_records:
        print("\nExcluded records:")

        for record in invalid_records:
            print(
                f"  [{record['source_index']}] "
                f"{record['filename']} "
                f"({record['reason']})"
            )

    if not valid_records:
        print("\nNo valid PDFs were found.")
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
