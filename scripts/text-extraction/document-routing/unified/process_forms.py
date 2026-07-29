"""
Stage 1C: create structured form results.

The script supports two routes:

1. Native interactive PDF form
   PyMuPDF widgets -> structured JSON

2. Scanned or flattened form
   Docling Markdown/OCR -> schema-based labels, values, and checkbox states

This stage runs after inspect_pdf.py and process_docling.py.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any


CHECKED_MARKERS = ("[x]", "[X]", "☒", "✓", "✔", "■")
UNCHECKED_MARKERS = ("[ ]", "☐", "□")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-folder",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--schema",
        type=Path,
        required=True,
        help="JSON file describing expected form fields and labels.",
    )
    return parser.parse_args()


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = (
        text.replace("–", "-")
        .replace("—", "-")
        .replace("‑", "-")
        .strip()
        .lower()
    )
    return " ".join(text.split())


def compact_text(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", normalize_text(value))


def nonempty_lines(text: str) -> list[str]:
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]


def is_checkbox_line(line: str) -> bool:
    stripped = line.strip()

    return (
        any(marker in stripped for marker in CHECKED_MARKERS)
        or any(marker in stripped for marker in UNCHECKED_MARKERS)
        or bool(
            re.match(
                r"^\s*[-*]?\s*\[\s*[xX ]?\s*\]",
                stripped,
            )
        )
    )


def checkbox_state(line: str) -> bool | None:
    if any(marker in line for marker in CHECKED_MARKERS):
        return True

    if any(marker in line for marker in UNCHECKED_MARKERS):
        return False

    match = re.search(r"\[\s*([xX ]?)\s*\]", line)

    if match:
        return match.group(1).lower() == "x"

    return None


def checkbox_label(line: str) -> str:
    cleaned = re.sub(
        r"^\s*[-*]?\s*",
        "",
        line.strip(),
    )

    cleaned = re.sub(
        r"^\[\s*[xX ]?\s*\]\s*\|?\s*",
        "",
        cleaned,
    )

    for marker in CHECKED_MARKERS + UNCHECKED_MARKERS:
        cleaned = cleaned.replace(marker, "", 1).strip()

    return cleaned.strip(" |")


def find_label(
    lines: list[str],
    labels: list[str],
) -> tuple[int | None, str | None]:
    compact_labels = [
        (label, compact_text(label))
        for label in labels
    ]

    # Prefer exact matches.
    for index, line in enumerate(lines):
        line_compact = compact_text(line)

        for label, label_compact in compact_labels:
            if line_compact == label_compact:
                return index, label

    # Then allow containment for small OCR differences.
    for index, line in enumerate(lines):
        line_compact = compact_text(line)

        for label, label_compact in compact_labels:
            if not line_compact or not label_compact:
                continue

            if (
                label_compact in line_compact
                or line_compact in label_compact
            ):
                return index, label

    return None, None


def extract_inline_value(
    line: str,
    labels: list[str],
) -> str | None:
    for label in labels:
        pattern = re.compile(
            rf"^\s*{re.escape(label)}\s*[:\-]\s*(.+?)\s*$",
            re.IGNORECASE,
        )
        match = pattern.match(line)

        if match:
            return match.group(1).strip()

    return None


def parse_text_field(
    lines: list[str],
    labels: list[str],
    all_labels: set[str],
) -> dict[str, Any]:
    index, matched_label = find_label(lines, labels)

    if index is None:
        return {
            "label_found": False,
            "matched_label": None,
            "value": None,
            "source_line": None,
        }

    inline_value = extract_inline_value(
        lines[index],
        labels,
    )

    if inline_value:
        return {
            "label_found": True,
            "matched_label": matched_label,
            "value": inline_value,
            "source_line": lines[index],
        }

    # Most forms place the value on the next visible line.
    for candidate_index in range(
        index + 1,
        min(index + 5, len(lines)),
    ):
        candidate = lines[candidate_index].strip()

        if not candidate:
            continue

        if candidate.startswith("#"):
            continue

        if is_checkbox_line(candidate):
            continue

        if compact_text(candidate) in all_labels:
            continue

        if normalize_text(candidate) in {
            "project categories",
            "categories",
            "declaration",
        }:
            continue

        return {
            "label_found": True,
            "matched_label": matched_label,
            "value": candidate,
            "source_line": candidate,
        }

    return {
        "label_found": True,
        "matched_label": matched_label,
        "value": None,
        "source_line": None,
    }


def parse_checkbox_field(
    lines: list[str],
    labels: list[str],
) -> dict[str, Any]:
    compact_labels = [
        (label, compact_text(label))
        for label in labels
    ]

    for line in lines:
        if not is_checkbox_line(line):
            continue

        visible_label = checkbox_label(line)
        visible_compact = compact_text(visible_label)

        for label, label_compact in compact_labels:
            if (
                visible_compact == label_compact
                or label_compact in visible_compact
                or visible_compact in label_compact
            ):
                return {
                    "label_found": True,
                    "matched_label": label,
                    "value": checkbox_state(line),
                    "source_line": line,
                }

    # The label may be readable even when the checkbox marker was lost.
    index, matched_label = find_label(lines, labels)

    return {
        "label_found": index is not None,
        "matched_label": matched_label,
        "value": None,
        "source_line": (
            lines[index]
            if index is not None
            else None
        ),
    }


def parse_schema_form(
    text: str,
    schema: dict[str, Any],
) -> dict[str, Any]:
    lines = nonempty_lines(text)
    fields = schema.get("fields", [])

    all_labels = {
        compact_text(label)
        for field in fields
        for label in field.get("labels", [])
    }

    extracted_fields = {}

    for field in fields:
        field_name = field["name"]
        field_type = field.get("type", "text")
        labels = field.get("labels", [])

        if field_type == "checkbox":
            result = parse_checkbox_field(
                lines,
                labels,
            )
        else:
            result = parse_text_field(
                lines,
                labels,
                all_labels,
            )

        value_found = result["value"] is not None

        extracted_fields[field_name] = {
            "field_name": field_name,
            "field_type": field_type,
            "labels": labels,
            "label_found": result["label_found"],
            "matched_label": result["matched_label"],
            "value": result["value"],
            "value_found": value_found,
            "source_line": result["source_line"],
        }

    expected_count = len(extracted_fields)
    labels_found = sum(
        bool(field["label_found"])
        for field in extracted_fields.values()
    )
    values_found = sum(
        bool(field["value_found"])
        for field in extracted_fields.values()
    )

    return {
        "schema_name": schema.get(
            "schema_name",
            "unnamed_form_schema",
        ),
        "fields": extracted_fields,
        "metrics": {
            "expected_fields": expected_count,
            "labels_found": labels_found,
            "values_found": values_found,
            "label_coverage_rate": round(
                labels_found / expected_count
                if expected_count
                else 1.0,
                4,
            ),
            "value_coverage_rate": round(
                values_found / expected_count
                if expected_count
                else 1.0,
                4,
            ),
        },
    }


def generic_key_value_candidates(
    text: str,
) -> list[dict[str, str]]:
    candidates = []

    for line in nonempty_lines(text):
        match = re.match(
            r"^\s*([^:]{2,80})\s*:\s*(.+?)\s*$",
            line,
        )

        if not match:
            continue

        candidates.append(
            {
                "label": match.group(1).strip(),
                "value": match.group(2).strip(),
                "source_line": line,
            }
        )

    return candidates


def structure_native_widgets(
    widgets: list[dict[str, Any]],
) -> dict[str, Any]:
    fields = {}

    for index, widget in enumerate(widgets, start=1):
        field_name = (
            str(widget.get("field_name") or "").strip()
            or f"unnamed_widget_{index}"
        )

        fields[field_name] = {
            "field_name": field_name,
            "field_label": widget.get("field_label"),
            "field_type": widget.get("field_type"),
            "value": widget.get("semantic_value"),
            "raw_value": widget.get("raw_value"),
            "bbox": widget.get("bbox"),
            "page_number": widget.get("page_number"),
            "source": "pymupdf_widget",
        }

    return {
        "fields": fields,
        "metrics": {
            "widget_count": len(widgets),
            "values_found": sum(
                field["value"] is not None
                for field in fields.values()
            ),
        },
    }


def replace_route(
    routes: list[str],
    old_route: str,
    new_route: str,
) -> list[str]:
    replaced = [
        new_route if route == old_route else route
        for route in routes
    ]

    if new_route not in replaced:
        replaced.append(new_route)

    return replaced


def main() -> None:
    args = parse_args()

    output_folder = (
        args.output_folder.expanduser().resolve()
    )
    schema_path = args.schema.expanduser().resolve()

    manifest_path = (
        output_folder / "routing_manifest.json"
    )
    markdown_path = output_folder / "document.md"
    widgets_path = (
        output_folder
        / "forms"
        / "native_widgets.json"
    )

    for required_path in (
        manifest_path,
        markdown_path,
        widgets_path,
        schema_path,
    ):
        if not required_path.is_file():
            raise FileNotFoundError(
                f"Required file not found: "
                f"{required_path}"
            )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )
    schema = json.loads(
        schema_path.read_text(
            encoding="utf-8"
        )
    )
    all_widgets = json.loads(
        widgets_path.read_text(
            encoding="utf-8"
        )
    )
    full_markdown = markdown_path.read_text(
        encoding="utf-8"
    )

    forms_folder = output_folder / "forms"
    forms_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    widgets_by_page: dict[int, list[dict[str, Any]]] = {}

    for widget in all_widgets:
        page_number = int(
            widget.get("page_number", 1)
        )
        widgets_by_page.setdefault(
            page_number,
            [],
        ).append(widget)

    form_results = []

    for page in manifest.get("pages", []):
        page_number = int(page["page_number"])
        page_widgets = widgets_by_page.get(
            page_number,
            [],
        )

        if page_widgets:
            structured = structure_native_widgets(
                page_widgets
            )

            page_result = {
                "page_number": page_number,
                "status": "success",
                "method": "pymupdf_native_widgets",
                **structured,
            }

            page["routes"] = replace_route(
                page.get("routes", []),
                "pymupdf_native_widgets",
                "pymupdf_native_widgets_structured",
            )

        elif page.get("form_candidate"):
            # The current synthetic form tests are one page. For a
            # multi-page document, use the available page-level Docling
            # text so that values from another page are not mixed in.
            if manifest.get("page_count") == 1:
                source_text = full_markdown
            else:
                page_text_path = Path(
                    page["docling_text_file"]
                )
                source_text = page_text_path.read_text(
                    encoding="utf-8"
                )

            structured = parse_schema_form(
                source_text,
                schema,
            )
            generic_candidates = (
                generic_key_value_candidates(
                    source_text
                )
            )

            values_found = structured[
                "metrics"
            ]["values_found"]

            status = (
                "success"
                if values_found
                == structured["metrics"][
                    "expected_fields"
                ]
                else "partial"
            )

            page_result = {
                "page_number": page_number,
                "status": status,
                "method": "docling_ocr_schema_parser",
                **structured,
                "generic_key_value_candidates": (
                    generic_candidates
                ),
            }

            page["routes"] = replace_route(
                page.get("routes", []),
                "docling_ocr_form_candidate",
                "docling_ocr_form_structured",
            )

        else:
            continue

        page_form_path = (
            forms_folder
            / f"page_{page_number:03d}_form.json"
        )

        page_form_path.write_text(
            json.dumps(
                page_result,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        page["form_result"] = {
            "status": page_result["status"],
            "method": page_result["method"],
            "result_file": str(page_form_path),
        }

        form_results.append(page_result)

    structured_forms = {
        "source_pdf": manifest["source_pdf"],
        "form_page_count": len(form_results),
        "forms": form_results,
    }

    (
        forms_folder / "structured_forms.json"
    ).write_text(
        json.dumps(
            structured_forms,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    manifest["structured_form_page_count"] = len(
        form_results
    )
    manifest["pages"] = manifest.get(
        "pages",
        [],
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("Structured form processing completed.")
    print(f"Form pages: {len(form_results)}")

    for form in form_results:
        print(
            f"Page {form['page_number']}: "
            f"{form['method']} "
            f"({form['status']})"
        )


if __name__ == "__main__":
    main()
