"""
Compare Docling's standard pipeline on a digital form and its scanned copy.

The script evaluates:
- Visible field-label coverage
- Text-field value coverage
- Whether checkbox states can be recovered from the converted Markdown
- Runtime and basic Docling item counts

It uses the sample pack's expected_content.json as ground truth.

Compatible with Docling 2.115.0:
Tesseract full-page OCR uses force_full_page_ocr=True.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TesseractCliOcrOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption


TEXT_FIELD_LABELS = {
    "applicant_name": "Applicant name",
    "organization": "Organization",
    "reference_number": "Reference number",
    "application_date": "Application date",
    "requested_amount": "Requested amount",
    "project_summary": "Project summary",
}

BOOLEAN_FIELD_LABELS = {
    "category_digital": "Digital inclusion",
    "category_environment": "Environmental sustainability",
    "category_youth": "Youth services",
    "declaration_confirmed": (
        "I confirm that the information in this application "
        "is complete and accurate."
    ),
}

CHECKED_MARKERS = (
    "[x]",
    "[X]",
    "☒",
    "✓",
    "✔",
    "■",
)

UNCHECKED_MARKERS = (
    "[ ]",
    "☐",
    "□",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Docling form extraction on matching "
            "digital and scanned PDFs."
        )
    )

    parser.add_argument(
        "--digital-pdf",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--scanned-pdf",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--ground-truth-json",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--languages",
        nargs="+",
        default=["eng", "fra"],
    )

    return parser.parse_args()


def normalize_text(value: Any) -> str:
    """Normalize case, Unicode, hyphens, and whitespace."""

    text = unicodedata.normalize(
        "NFKC",
        str(value),
    )

    text = (
        text.replace("–", "-")
        .replace("—", "-")
        .replace("‑", "-")
        .lower()
    )

    return " ".join(text.split())


def compact_text(value: Any) -> str:
    """Remove punctuation and spacing for a relaxed comparison."""

    return re.sub(
        r"[^a-z0-9]+",
        "",
        normalize_text(value),
    )


def value_presence(
    expected_value: Any,
    extracted_text: str,
) -> dict[str, Any]:
    """
    Check whether a text value is present.

    Two versions are reported:
    - normalized: case-insensitive with collapsed whitespace
    - relaxed: punctuation and spacing are removed
    """

    expected_normalized = normalize_text(expected_value)
    extracted_normalized = normalize_text(extracted_text)

    expected_compact = compact_text(expected_value)
    extracted_compact = compact_text(extracted_text)

    normalized_match = (
        bool(expected_normalized)
        and expected_normalized in extracted_normalized
    )

    relaxed_match = (
        bool(expected_compact)
        and expected_compact in extracted_compact
    )

    return {
        "expected": expected_value,
        "normalized_match": normalized_match,
        "relaxed_match": relaxed_match,
        "found": normalized_match or relaxed_match,
    }


def find_checkbox_context(
    label: str,
    markdown_text: str,
) -> str:
    """Return the line containing a checkbox label and nearby lines."""

    lines = markdown_text.splitlines()
    label_compact = compact_text(label)

    for index, line in enumerate(lines):
        if label_compact and label_compact in compact_text(line):
            start = max(0, index - 1)
            end = min(len(lines), index + 2)

            return " | ".join(
                item.strip()
                for item in lines[start:end]
                if item.strip()
            )

    return ""


def infer_checkbox_state(context: str) -> bool | None:
    """
    Infer a checkbox state only when an explicit marker is preserved.

    Returning None is important: label detection alone does not prove
    whether the checkbox was checked.
    """

    if not context:
        return None

    if any(marker in context for marker in CHECKED_MARKERS):
        return True

    if any(marker in context for marker in UNCHECKED_MARKERS):
        return False

    return None


def evaluate_form(
    markdown_text: str,
    expected_fields: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate labels, text values, and checkbox states."""

    label_results = {}
    text_value_results = {}
    checkbox_results = {}

    for field_name, label in TEXT_FIELD_LABELS.items():
        label_results[field_name] = value_presence(
            expected_value=label,
            extracted_text=markdown_text,
        )

        if field_name in expected_fields:
            text_value_results[field_name] = value_presence(
                expected_value=expected_fields[field_name],
                extracted_text=markdown_text,
            )

    for field_name, label in BOOLEAN_FIELD_LABELS.items():
        label_result = value_presence(
            expected_value=label,
            extracted_text=markdown_text,
        )

        label_results[field_name] = label_result

        context = find_checkbox_context(
            label=label,
            markdown_text=markdown_text,
        )

        predicted_state = infer_checkbox_state(context)
        expected_state = bool(expected_fields.get(field_name))

        checkbox_results[field_name] = {
            "label": label,
            "expected_state": expected_state,
            "predicted_state": predicted_state,
            "state_evaluable": predicted_state is not None,
            "state_correct": (
                predicted_state == expected_state
                if predicted_state is not None
                else None
            ),
            "context": context,
        }

    label_count = len(label_results)
    labels_found = sum(
        result["found"]
        for result in label_results.values()
    )

    text_value_count = len(text_value_results)
    text_values_found = sum(
        result["found"]
        for result in text_value_results.values()
    )

    evaluable_checkbox_results = [
        result
        for result in checkbox_results.values()
        if result["state_evaluable"]
    ]

    correct_checkbox_states = sum(
        bool(result["state_correct"])
        for result in evaluable_checkbox_results
    )

    return {
        "label_results": label_results,
        "text_value_results": text_value_results,
        "checkbox_results": checkbox_results,
        "metrics": {
            "expected_labels": label_count,
            "labels_found": labels_found,
            "label_coverage_rate": round(
                labels_found / label_count
                if label_count
                else 1.0,
                4,
            ),
            "expected_text_values": text_value_count,
            "text_values_found": text_values_found,
            "text_value_coverage_rate": round(
                text_values_found / text_value_count
                if text_value_count
                else 1.0,
                4,
            ),
            "expected_checkbox_states": len(
                checkbox_results
            ),
            "checkbox_states_evaluable": len(
                evaluable_checkbox_results
            ),
            "checkbox_state_coverage_rate": round(
                len(evaluable_checkbox_results)
                / len(checkbox_results)
                if checkbox_results
                else 1.0,
                4,
            ),
            "checkbox_states_correct": (
                correct_checkbox_states
            ),
            "checkbox_state_accuracy_when_evaluable": (
                round(
                    correct_checkbox_states
                    / len(evaluable_checkbox_results),
                    4,
                )
                if evaluable_checkbox_results
                else None
            ),
        },
    }


def convert_form(
    pdf_path: Path,
    output_folder: Path,
    artifacts_path: Path,
    expected_fields: dict[str, Any],
    use_ocr: bool,
    languages: list[str],
) -> dict[str, Any]:
    """Convert one form PDF and save its outputs."""

    output_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    if use_ocr:
        pipeline_options = PdfPipelineOptions(
            artifacts_path=artifacts_path,
            do_ocr=True,
            do_table_structure=False,
            ocr_options=TesseractCliOcrOptions(
                lang=languages,
                force_full_page_ocr=True,
            ),
        )
    else:
        pipeline_options = PdfPipelineOptions(
            artifacts_path=artifacts_path,
            do_ocr=False,
            do_table_structure=False,
        )

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options
            )
        }
    )

    start_time = time.perf_counter()

    conversion_result = converter.convert(pdf_path)
    document = conversion_result.document

    runtime_seconds = time.perf_counter() - start_time

    markdown_text = document.export_to_markdown()

    (output_folder / "document.md").write_text(
        markdown_text,
        encoding="utf-8",
    )

    (output_folder / "document.json").write_text(
        json.dumps(
            document.export_to_dict(),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    evaluation = evaluate_form(
        markdown_text=markdown_text,
        expected_fields=expected_fields,
    )

    result = {
        "pdf_name": pdf_path.name,
        "status": "success",
        "ocr_enabled": use_ocr,
        "ocr_engine": (
            "tesseract_cli"
            if use_ocr
            else None
        ),
        "ocr_languages": (
            languages
            if use_ocr
            else []
        ),
        "runtime_seconds": round(
            runtime_seconds,
            4,
        ),
        "pages": document.num_pages(),
        "text_items": len(document.texts),
        "tables_detected": len(document.tables),
        "pictures_detected": len(document.pictures),
        "key_value_items": len(
            document.key_value_items
        ),
        "markdown_characters": len(markdown_text),
        "form_evaluation": evaluation,
    }

    (output_folder / "summary.json").write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return result


def load_expected_fields(
    ground_truth_path: Path,
    pdf_name: str,
) -> dict[str, Any]:
    """Load form fields for one PDF from expected_content.json."""

    data = json.loads(
        ground_truth_path.read_text(
            encoding="utf-8"
        )
    )

    if pdf_name not in data:
        raise KeyError(
            f"No ground truth found for {pdf_name}"
        )

    form_fields = data[pdf_name].get(
        "form_fields"
    )

    if not isinstance(form_fields, dict):
        raise ValueError(
            f"No form_fields object found for {pdf_name}"
        )

    return form_fields


def print_result(
    label: str,
    result: dict[str, Any],
) -> None:
    """Print a compact result summary."""

    metrics = result[
        "form_evaluation"
    ]["metrics"]

    print()
    print(label)
    print(f"  Runtime: {result['runtime_seconds']:.2f} seconds")
    print(f"  Text items: {result['text_items']}")
    print(f"  Key-value items: {result['key_value_items']}")
    print(
        "  Label coverage: "
        f"{metrics['label_coverage_rate']:.2%}"
    )
    print(
        "  Text-value coverage: "
        f"{metrics['text_value_coverage_rate']:.2%}"
    )
    print(
        "  Checkbox-state coverage: "
        f"{metrics['checkbox_state_coverage_rate']:.2%}"
    )

    accuracy = metrics[
        "checkbox_state_accuracy_when_evaluable"
    ]

    if accuracy is None:
        print(
            "  Checkbox-state accuracy: "
            "not measurable"
        )
    else:
        print(
            "  Checkbox-state accuracy: "
            f"{accuracy:.2%}"
        )


def main() -> None:
    args = parse_arguments()

    digital_pdf = args.digital_pdf.expanduser().resolve()
    scanned_pdf = args.scanned_pdf.expanduser().resolve()
    ground_truth_path = (
        args.ground_truth_json
        .expanduser()
        .resolve()
    )
    output_root = (
        args.output_root
        .expanduser()
        .resolve()
    )

    for path in (
        digital_pdf,
        scanned_pdf,
        ground_truth_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"File not found: {path}"
            )

    artifacts_path_value = os.environ.get(
        "DOCLING_ARTIFACTS_PATH"
    )

    if not artifacts_path_value:
        raise RuntimeError(
            "DOCLING_ARTIFACTS_PATH is not set."
        )

    artifacts_path = Path(
        artifacts_path_value
    )

    digital_expected = load_expected_fields(
        ground_truth_path=ground_truth_path,
        pdf_name=digital_pdf.name,
    )

    scanned_expected = load_expected_fields(
        ground_truth_path=ground_truth_path,
        pdf_name=scanned_pdf.name,
    )

    print("Docling form comparison")
    print(f"Models: {artifacts_path}")
    print(f"Digital PDF: {digital_pdf.name}")
    print(f"Scanned PDF: {scanned_pdf.name}")

    digital_result = convert_form(
        pdf_path=digital_pdf,
        output_folder=output_root / "digital",
        artifacts_path=artifacts_path,
        expected_fields=digital_expected,
        use_ocr=False,
        languages=args.languages,
    )

    scanned_result = convert_form(
        pdf_path=scanned_pdf,
        output_folder=output_root / "scanned",
        artifacts_path=artifacts_path,
        expected_fields=scanned_expected,
        use_ocr=True,
        languages=args.languages,
    )

    comparison = {
        "digital": digital_result,
        "scanned": scanned_result,
    }

    (output_root / "comparison.json").write_text(
        json.dumps(
            comparison,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print_result(
        "Digital form",
        digital_result,
    )

    print_result(
        "Scanned form",
        scanned_result,
    )

    print()
    print(f"Output folder: {output_root}")


if __name__ == "__main__":
    main()
