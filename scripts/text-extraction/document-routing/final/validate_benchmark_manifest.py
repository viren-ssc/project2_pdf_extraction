"""Validate that both benchmark arms receive the same bounded PDF set."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate PDF file and page limits before a benchmark."
    )
    parser.add_argument("--pdf-list", type=Path, required=True)
    parser.add_argument("--pdf-root", type=Path, required=True)
    parser.add_argument("--max-file-size", type=int, required=True)
    parser.add_argument("--max-num-pages", type=int, required=True)
    return parser


def manifest_entries(pdf_list: Path) -> list[str]:
    manifest_text = pdf_list.read_bytes().decode("utf-8")

    if "\r" in manifest_text:
        raise ValueError(
            "Benchmark PDF list must use LF line endings, not CRLF."
        )

    lines = manifest_text.split("\n")

    if lines and lines[-1] == "":
        lines.pop()

    if not lines:
        raise ValueError("Benchmark PDF list is empty.")

    entries: list[str] = []

    for line_number, line in enumerate(lines, start=1):
        if not line or line != line.strip():
            raise ValueError(
                f"Manifest line {line_number} is blank or has surrounding "
                "whitespace."
            )

        if line in {".", ".."} or "/" in line or "\\" in line:
            raise ValueError(
                f"Unsafe manifest entry on line {line_number}: {line}"
            )

        entries.append(line)

    return entries


def validate_pdf(
    pdf_root: Path,
    entry: str,
    max_file_size: int,
    max_num_pages: int,
) -> tuple[Path, int]:
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf

    pdf_path = (pdf_root / entry).resolve(strict=True)

    if pdf_path.parent != pdf_root:
        raise ValueError(f"PDF path escapes the expected root: {pdf_path}")

    file_size = pdf_path.stat().st_size

    if file_size > max_file_size:
        raise ValueError(
            f"{entry} is {file_size} bytes; limit is {max_file_size}."
        )

    with pymupdf.open(pdf_path) as document:
        page_count = len(document)

    if page_count > max_num_pages:
        raise ValueError(
            f"{entry} has {page_count} pages; limit is {max_num_pages}."
        )

    return pdf_path, page_count


def main() -> None:
    args = build_parser().parse_args()

    if args.max_file_size < 1 or args.max_num_pages < 1:
        raise ValueError("File and page limits must be positive integers.")

    pdf_list = args.pdf_list.expanduser().resolve(strict=True)
    pdf_root = args.pdf_root.expanduser().resolve(strict=True)
    entries = manifest_entries(pdf_list)
    total_pages = 0

    for entry in entries:
        _, page_count = validate_pdf(
            pdf_root,
            entry,
            args.max_file_size,
            args.max_num_pages,
        )
        total_pages += page_count

    print(f"Validated PDFs: {len(entries)}")
    print(f"Validated pages: {total_pages}")


if __name__ == "__main__":
    main()
