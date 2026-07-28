"""
Extract interactive form fields from a digital PDF with PyMuPDF and compare
them against Docling's OCR output for the matching scanned form.

Outputs:
- digital_widgets.csv
- digital_widgets.json
- scanned_docling_fields.json
- field_comparison.csv
- comparison_summary.json

This script is intentionally focused on one question:
Does reading native PDF widgets preserve form semantics better than ordinary
digital-text extraction, and how does it compare with scanned OCR output?
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf


TEXT_FIELD_LABELS = {
    "applicant_name": "Applicant name",
    "organization": "Organization",
    "reference_number": "Reference number",
    "application_date": "Application date",
    "requested_amount": "Requested amount",
    "project_summary": "Project summary",
}

CHECKBOX_LABELS = {
    "category_digital": "Digital inclusion",
    "category_environment": "Environmental sustainability",
    "category_youth": "Youth services",
    "declaration_confirmed": (
        "I confirm that the information in this application "
        "is complete and accurate."
    ),
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare native PyMuPDF form widgets with the matching "
            "scanned Docling Markdown output."
        )
    )

    parser.add_argument(
        "--digital-pdf",
        type=Path,
        required=True,
        help="Digital PDF containing interactive form widgets.",
    )

    parser.add_argument(
        "--scanned-markdown",
        type=Path,
        required=True,
        help="Docling Markdown created from the matching scanned form.",
    )

    parser.add_argument(
        "--ground-truth-json",
        type=Path,
        required=True,
        help="Sample-pack expected_content.json file.",
    )

    parser.add_argument(
        "--output-folder",
        type=Path,
        required=True,
        help="Folder where comparison files will be saved.",
    )

    return parser.parse_args()


def normalize_text(value: Any) -> str:
    """Normalize Unicode, case, hyphens, and whitespace."""

    text = unicodedata.normalize("NFKC", str(value))

    text = (
        text.replace("–", "-")
        .replace("—", "-")
        .replace("‑", "-")
        .strip()
        .lower()
    )

    return " ".join(text.split())


def compact_text(value: Any) -> str:
    """Remove spacing and punctuation for relaxed matching."""

    return re.sub(r"[^a-z0-9]+", "", normalize_text(value))


def values_match(expected: Any, actual: Any) -> bool:
    """Compare text or Boolean field values."""

    if isinstance(expected, bool):
        return actual is expected

    return compact_text(expected) == compact_text(actual)


def checkbox_value(raw_value: Any) -> bool:
    """Convert common PDF checkbox values into a Boolean."""

    normalized = normalize_text(raw_value)

    return normalized not in {
        "",
        "off",
        "false",
        "no",
        "none",
        "0",
        "unchecked",
    }


def extract_native_widgets(pdf_path: Path) -> dict[str, dict[str, Any]]:
    """Read all native PDF widgets with PyMuPDF."""

    fields: dict[str, dict[str, Any]] = {}

    with pymupdf.open(pdf_path) as document:
        for page_index, page in enumerate(document):
            for widget in page.widgets() or []:
                field_name = str(widget.field_name or "").strip()

                if not field_name:
                    continue

                field_type = str(
                    getattr(widget, "field_type_string", "")
                    or "Unknown"
                )

                raw_value = widget.field_value

                if field_type.lower() in {
                    "checkbox",
                    "radio button",
                    "radiobutton",
                }:
                    semantic_value: Any = checkbox_value(raw_value)
                else:
                    semantic_value = (
                        "" if raw_value is None else str(raw_value)
                    )

                rect = widget.rect

                button_states = None

                try:
                    button_states = widget.button_states()
                except Exception:
                    button_states = None

                fields[field_name] = {
                    "page_number": page_index + 1,
                    "field_name": field_name,
                    "field_label": str(
                        getattr(widget, "field_label", "") or ""
                    ),
                    "field_type": field_type,
                    "raw_value": raw_value,
                    "semantic_value": semantic_value,
                    "field_flags": int(
                        getattr(widget, "field_flags", 0) or 0
                    ),
                    "bbox": [
                        round(float(rect.x0), 2),
                        round(float(rect.y0), 2),
                        round(float(rect.x1), 2),
                        round(float(rect.y1), 2),
                    ],
                    "button_states": button_states,
                }

    return fields


def nonempty_lines(markdown_text: str) -> list[str]:
    """Return stripped, non-empty Markdown lines."""

    return [
        line.strip()
        for line in markdown_text.splitlines()
        if line.strip()
    ]


def find_line_index(lines: list[str], label: str) -> int | None:
    """Find a line matching a visible field label."""

    target = compact_text(label)

    for index, line in enumerate(lines):
        if compact_text(line) == target:
            return index

    # Relaxed containment helps with minor OCR punctuation changes.
    for index, line in enumerate(lines):
        line_compact = compact_text(line)

        if target and (
            target in line_compact
            or line_compact in target
        ):
            return index

    return None


def parse_scanned_text_fields(
    markdown_text: str,
) -> dict[str, dict[str, Any]]:
    """Recover label-value pairs from the scanned Docling Markdown."""

    lines = nonempty_lines(markdown_text)
    results: dict[str, dict[str, Any]] = {}

    for field_name, label in TEXT_FIELD_LABELS.items():
        label_index = find_line_index(lines, label)

        value = None

        if label_index is not None and label_index + 1 < len(lines):
            candidate = lines[label_index + 1]

            # Do not treat another known label as this field's value.
            known_labels = {
                compact_text(item)
                for item in (
                    list(TEXT_FIELD_LABELS.values())
                    + list(CHECKBOX_LABELS.values())
                    + ["Project categories"]
                )
            }

            if compact_text(candidate) not in known_labels:
                value = candidate

        results[field_name] = {
            "field_name": field_name,
            "label": label,
            "label_found": label_index is not None,
            "semantic_value": value,
            "source_line": value,
        }

    return results


def parse_scanned_checkboxes(
    markdown_text: str,
) -> dict[str, dict[str, Any]]:
    """Parse Markdown checkbox markers from Docling OCR output."""

    checkbox_pattern = re.compile(
        r"^\s*-\s*\[\s*([xX ]?)\s*\]\s*\|?\s*(.*?)\s*$"
    )

    parsed_checkboxes: list[tuple[str, bool, str]] = []

    for raw_line in markdown_text.splitlines():
        match = checkbox_pattern.match(raw_line)

        if not match:
            continue

        marker = match.group(1)
        label = match.group(2).strip()
        state = marker.lower() == "x"

        parsed_checkboxes.append((label, state, raw_line.strip()))

    results: dict[str, dict[str, Any]] = {}

    for field_name, expected_label in CHECKBOX_LABELS.items():
        best_match = None
        target = compact_text(expected_label)

        for label, state, source_line in parsed_checkboxes:
            candidate = compact_text(label)

            if (
                candidate == target
                or target in candidate
                or candidate in target
            ):
                best_match = {
                    "field_name": field_name,
                    "label": label,
                    "label_found": True,
                    "semantic_value": state,
                    "source_line": source_line,
                }
                break

        if best_match is None:
            best_match = {
                "field_name": field_name,
                "label": expected_label,
                "label_found": False,
                "semantic_value": None,
                "source_line": None,
            }

        results[field_name] = best_match

    return results


def load_ground_truth(
    ground_truth_path: Path,
    digital_pdf_name: str,
) -> dict[str, Any]:
    """Load expected form fields for the digital form."""

    data = json.loads(
        ground_truth_path.read_text(encoding="utf-8")
    )

    document_entry = data.get(digital_pdf_name)

    if not isinstance(document_entry, dict):
        raise KeyError(
            f"No ground truth entry found for {digital_pdf_name}"
        )

    form_fields = document_entry.get("form_fields")

    if not isinstance(form_fields, dict):
        raise ValueError(
            f"No form_fields object found for {digital_pdf_name}"
        )

    return form_fields


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:
    """Write a UTF-8 CSV file."""

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_arguments()

    digital_pdf = args.digital_pdf.expanduser().resolve()
    scanned_markdown = (
        args.scanned_markdown.expanduser().resolve()
    )
    ground_truth_path = (
        args.ground_truth_json.expanduser().resolve()
    )
    output_folder = args.output_folder.expanduser().resolve()

    for path in (
        digital_pdf,
        scanned_markdown,
        ground_truth_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

    output_folder.mkdir(parents=True, exist_ok=True)

    start_time = time.perf_counter()

    expected_fields = load_ground_truth(
        ground_truth_path=ground_truth_path,
        digital_pdf_name=digital_pdf.name,
    )

    native_fields = extract_native_widgets(digital_pdf)

    markdown_text = scanned_markdown.read_text(
        encoding="utf-8"
    )

    scanned_fields = parse_scanned_text_fields(
        markdown_text
    )
    scanned_fields.update(
        parse_scanned_checkboxes(markdown_text)
    )

    comparison_rows = []

    for field_name, expected_value in expected_fields.items():
        digital_entry = native_fields.get(field_name)
        scanned_entry = scanned_fields.get(field_name)

        digital_value = (
            digital_entry.get("semantic_value")
            if digital_entry
            else None
        )

        scanned_value = (
            scanned_entry.get("semantic_value")
            if scanned_entry
            else None
        )

        comparison_rows.append(
            {
                "field_name": field_name,
                "expected_value": expected_value,
                "digital_widget_type": (
                    digital_entry.get("field_type")
                    if digital_entry
                    else None
                ),
                "digital_widget_value": digital_value,
                "digital_correct": values_match(
                    expected_value,
                    digital_value,
                ),
                "scanned_docling_value": scanned_value,
                "scanned_correct": values_match(
                    expected_value,
                    scanned_value,
                ),
                "scanned_source_line": (
                    scanned_entry.get("source_line")
                    if scanned_entry
                    else None
                ),
            }
        )

    total_fields = len(comparison_rows)

    digital_correct = sum(
        bool(row["digital_correct"])
        for row in comparison_rows
    )

    scanned_correct = sum(
        bool(row["scanned_correct"])
        for row in comparison_rows
    )

    runtime_seconds = time.perf_counter() - start_time

    widget_rows = []

    for field in native_fields.values():
        widget_rows.append(
            {
                "page_number": field["page_number"],
                "field_name": field["field_name"],
                "field_label": field["field_label"],
                "field_type": field["field_type"],
                "raw_value": field["raw_value"],
                "semantic_value": field["semantic_value"],
                "field_flags": field["field_flags"],
                "bbox": field["bbox"],
            }
        )

    write_csv(
        output_folder / "digital_widgets.csv",
        widget_rows,
        [
            "page_number",
            "field_name",
            "field_label",
            "field_type",
            "raw_value",
            "semantic_value",
            "field_flags",
            "bbox",
        ],
    )

    (output_folder / "digital_widgets.json").write_text(
        json.dumps(
            native_fields,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )

    (output_folder / "scanned_docling_fields.json").write_text(
        json.dumps(
            scanned_fields,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    write_csv(
        output_folder / "field_comparison.csv",
        comparison_rows,
        [
            "field_name",
            "expected_value",
            "digital_widget_type",
            "digital_widget_value",
            "digital_correct",
            "scanned_docling_value",
            "scanned_correct",
            "scanned_source_line",
        ],
    )

    summary = {
        "digital_pdf": digital_pdf.name,
        "scanned_markdown": str(scanned_markdown),
        "total_expected_fields": total_fields,
        "native_widgets_found": len(native_fields),
        "digital_widget_exact_matches": digital_correct,
        "digital_widget_accuracy": round(
            digital_correct / total_fields
            if total_fields
            else 1.0,
            4,
        ),
        "scanned_docling_exact_matches": scanned_correct,
        "scanned_docling_accuracy": round(
            scanned_correct / total_fields
            if total_fields
            else 1.0,
            4,
        ),
        "fields_missing_from_native_widgets": [
            field_name
            for field_name in expected_fields
            if field_name not in native_fields
        ],
        "fields_incorrect_from_native_widgets": [
            row["field_name"]
            for row in comparison_rows
            if not row["digital_correct"]
        ],
        "fields_incorrect_from_scanned_docling": [
            row["field_name"]
            for row in comparison_rows
            if not row["scanned_correct"]
        ],
        "runtime_seconds": round(runtime_seconds, 4),
    }

    (output_folder / "comparison_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("Form comparison completed.")
    print(f"Native widgets found: {len(native_fields)}")
    print(
        "Digital widget accuracy: "
        f"{summary['digital_widget_accuracy']:.2%}"
    )
    print(
        "Scanned Docling accuracy: "
        f"{summary['scanned_docling_accuracy']:.2%}"
    )
    print(f"Output folder: {output_folder}")


if __name__ == "__main__":
    main()
