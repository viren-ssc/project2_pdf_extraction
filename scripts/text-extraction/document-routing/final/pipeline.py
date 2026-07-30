"""
Final PDF extraction pipeline for Project 2.

The project uses three different Python environments, so this file is run in
separate stages instead of importing every library at the same time:

1. inspect  -> PyMuPDF checks native text and interactive form widgets.
2. extract  -> Docling extracts text, tables, picture crops, and form content.
3. charts   -> Granite Vision processes only the pictures classified as charts.
4. finalize -> All results are merged into JSON, Markdown, and a run summary.

Keeping the stages in one file makes the complete flow easier to follow while
still allowing each stage to run in the environment that contains its models.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Pipeline constants
# ---------------------------------------------------------------------------

PIPELINE_VERSION = "final-1.2"
GRANITE_MODEL_ID = "ibm-granite/granite-vision-4.1-4b"

# Docling's picture classifier uses these labels for chart-like pictures.
CHART_CLASSES = {
    "bar_chart",
    "line_chart",
    "pie_chart",
    "scatter_plot",
    "box_plot",
}

# Form detection should not depend on a fixed list of field names. Real WARC
# documents may contain different form types, languages, and terminology.
# These patterns look for layout signals that are common across many forms.
CHECKED_MARKERS = ("[x]", "[X]", "☒", "✓", "✔", "■")
UNCHECKED_MARKERS = ("[ ]", "☐", "□")

CHECKBOX_PATTERN = re.compile(
    r"(?:\[\s*[xX ]?\s*\]|☐|☒|□|■|✓|✔)"
)
INLINE_FIELD_PATTERN = re.compile(
    r"^\s*[^:]{2,80}\s*:\s*\S.+$"
)
EMPTY_FIELD_PATTERN = re.compile(
    r"^\s*[^:]{2,80}\s*:\s*$"
)
FILL_LINE_PATTERN = re.compile(
    r"(?:_{3,}|\.{5,}|-{5,})"
)


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON file."""

    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    """Write readable UTF-8 JSON and create the parent folder when needed."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


def read_optional_text(path: Path) -> str | None:
    """Return a file's text, or None when the file does not exist."""

    if not path.is_file():
        return None

    return path.read_text(encoding="utf-8").strip()


def require_files(*paths: Path) -> None:
    """Raise a clear error before a stage starts when an input is missing."""

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")


def strip_markdown_code_fence(text: str | None) -> str | None:
    """Remove optional ```csv fences returned by a vision model."""

    if text is None:
        return None

    lines = text.strip().splitlines()

    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]

    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]

    return "\n".join(lines).strip()


def normalize_text(value: Any) -> str:
    """Normalize text before comparing OCR labels and visible form content."""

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
    """Create a punctuation-free string for tolerant form-label matching."""

    return re.sub(r"[^a-z0-9]+", "", normalize_text(value))


def nonempty_lines(text: str) -> list[str]:
    """Split text into visible non-empty lines."""

    return [line.strip() for line in text.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one stage of the final PDF extraction pipeline."
    )

    subparsers = parser.add_subparsers(dest="stage", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect native text and form widgets with PyMuPDF.",
    )
    inspect_parser.add_argument("--pdf", type=Path, required=True)
    inspect_parser.add_argument("--output-folder", type=Path, required=True)
    inspect_parser.add_argument(
        "--native-text-threshold",
        type=int,
        default=20,
        help="Pages below this non-space character count are scan candidates.",
    )

    extract_parser = subparsers.add_parser(
        "extract",
        help="Extract text, tables, pictures, and forms with Docling.",
    )
    extract_parser.add_argument("--pdf", type=Path, required=True)
    extract_parser.add_argument("--output-folder", type=Path, required=True)
    extract_parser.add_argument("--inspection-json", type=Path, required=True)
    extract_parser.add_argument(
        "--form-schema",
        type=Path,
        default=None,
        help=(
            "Optional JSON schema for reconstructing a known flattened form. "
            "Interactive PDF widgets do not require a schema."
        ),
    )
    extract_parser.add_argument(
        "--languages",
        nargs="+",
        default=["eng", "fra"],
        help="Tesseract language codes used by Docling OCR.",
    )

    chart_parser = subparsers.add_parser(
        "charts",
        help="Process queued chart crops with Granite Vision.",
    )
    chart_parser.add_argument("--tasks-jsonl", type=Path, required=True)
    chart_parser.add_argument(
        "--model-id",
        default=GRANITE_MODEL_ID,
    )

    finalize_parser = subparsers.add_parser(
        "finalize",
        help="Merge all stage outputs into the final result.",
    )
    finalize_parser.add_argument("--output-folder", type=Path, required=True)

    return parser


# ---------------------------------------------------------------------------
# Stage 1: PyMuPDF inspection
# ---------------------------------------------------------------------------


def checkbox_widget_value(value: Any) -> bool:
    """Convert PyMuPDF checkbox values such as Yes and Off into booleans."""

    normalized = str(value or "").strip().lower()
    return normalized not in {
        "",
        "off",
        "false",
        "no",
        "none",
        "0",
        "unchecked",
    }


def inspect_widget(widget: Any, page_number: int) -> dict[str, Any]:
    """Convert one PyMuPDF widget into plain JSON-compatible information."""

    field_type = str(getattr(widget, "field_type_string", "") or "Unknown")
    raw_value = getattr(widget, "field_value", None)
    compact_type = field_type.lower().replace(" ", "")

    if compact_type in {"checkbox", "radiobutton"}:
        semantic_value: Any = checkbox_widget_value(raw_value)
    else:
        semantic_value = "" if raw_value is None else str(raw_value)

    rect = widget.rect

    try:
        button_states = widget.button_states()
    except Exception:
        # Some widget types do not expose button states. The field value is
        # still useful, so this does not need to stop the complete pipeline.
        button_states = None

    return {
        "page_number": page_number,
        "field_name": str(getattr(widget, "field_name", "") or ""),
        "field_label": str(getattr(widget, "field_label", "") or ""),
        "field_type": field_type,
        "raw_value": raw_value,
        "semantic_value": semantic_value,
        "field_flags": int(getattr(widget, "field_flags", 0) or 0),
        "bbox": [
            round(float(rect.x0), 2),
            round(float(rect.y0), 2),
            round(float(rect.x1), 2),
            round(float(rect.y1), 2),
        ],
        "button_states": button_states,
    }


def compact_character_count(text: str) -> int:
    """Count visible characters while ignoring spaces and line breaks."""

    return len(re.sub(r"\s+", "", text))


def run_inspection(args: argparse.Namespace) -> None:
    """Inspect native PDF signals before the heavier Docling stage."""

    # PyMuPDF changed its import name over time. Supporting both names keeps
    # this script compatible with the existing canai-rag environment.
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf

    pdf_path = args.pdf.expanduser().resolve()
    output_folder = args.output_folder.expanduser().resolve()
    require_files(pdf_path)

    native_text_folder = output_folder / "pages" / "native-text"
    forms_folder = output_folder / "forms"
    native_text_folder.mkdir(parents=True, exist_ok=True)
    forms_folder.mkdir(parents=True, exist_ok=True)

    pages: list[dict[str, Any]] = []
    all_widgets: list[dict[str, Any]] = []
    start_time = time.perf_counter()

    with pymupdf.open(pdf_path) as document:
        for page_index, page in enumerate(document):
            page_number = page_index + 1
            native_text = page.get_text("text")
            native_characters = compact_character_count(native_text)

            widgets = [
                inspect_widget(widget, page_number)
                for widget in (page.widgets() or [])
            ]
            all_widgets.extend(widgets)

            native_text_path = (
                native_text_folder / f"page_{page_number:03d}.txt"
            )
            native_text_path.write_text(native_text, encoding="utf-8")

            pages.append(
                {
                    "page_number": page_number,
                    "width": round(float(page.rect.width), 2),
                    "height": round(float(page.rect.height), 2),
                    "rotation": int(page.rotation),
                    "native_text_characters": native_characters,
                    "native_text_file": str(native_text_path),
                    "image_count": len(page.get_images(full=True)),
                    "widget_count": len(widgets),
                    "is_scanned_candidate": (
                        native_characters < args.native_text_threshold
                    ),
                }
            )

    inspection_runtime = time.perf_counter() - start_time

    # This document-level flag is used only to decide whether Docling should
    # force OCR over every page. Individual page flags are still kept in the
    # JSON manifest for later routing and analysis.
    document_is_scanned = bool(pages) and all(
        page["is_scanned_candidate"] for page in pages
    )

    result = {
        "pipeline_version": PIPELINE_VERSION,
        "source_pdf": str(pdf_path),
        "page_count": len(pages),
        "native_text_threshold": args.native_text_threshold,
        "document_is_scanned_candidate": document_is_scanned,
        "inspection_runtime_seconds": round(inspection_runtime, 4),
        "total_widgets": len(all_widgets),
        "pages": pages,
        "widgets": all_widgets,
    }

    write_json(output_folder / "pymupdf_inspection.json", result)
    write_json(forms_folder / "native_widgets.json", all_widgets)

    print("PyMuPDF inspection completed.")
    print(f"Pages: {len(pages)}")
    print(f"Native widgets: {len(all_widgets)}")
    print(f"Scanned document candidate: {document_is_scanned}")


# ---------------------------------------------------------------------------
# Stage 2A: Docling extraction and routing
# ---------------------------------------------------------------------------


def serialize_docling_value(value: Any) -> Any:
    """Convert Docling/Pydantic objects into JSON-compatible values."""

    if value is None:
        return None

    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json")
        except TypeError:
            return value.model_dump()

    if isinstance(value, dict):
        return {
            str(key): serialize_docling_value(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [serialize_docling_value(item) for item in value]

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def docling_item_page_number(item: Any) -> int | None:
    """Get the first page number recorded in a Docling item's provenance."""

    provenance = getattr(item, "prov", None) or []

    if not provenance:
        return None

    return int(provenance[0].page_no)


def picture_classification(picture: Any) -> dict[str, Any]:
    """Return Docling's highest-confidence picture classification."""

    annotations = serialize_docling_value(
        getattr(picture, "annotations", [])
    )
    predicted_classes: list[dict[str, Any]] = []

    if isinstance(annotations, list):
        for annotation in annotations:
            if not isinstance(annotation, dict):
                continue

            classes = annotation.get("predicted_classes", [])

            if isinstance(classes, list):
                predicted_classes.extend(
                    item for item in classes if isinstance(item, dict)
                )

    predicted_classes.sort(
        key=lambda item: float(item.get("confidence", 0.0)),
        reverse=True,
    )

    top_class = (
        str(predicted_classes[0].get("class_name"))
        if predicted_classes
        else None
    )
    top_confidence = (
        float(predicted_classes[0].get("confidence", 0.0))
        if predicted_classes
        else None
    )

    return {
        "top_class": top_class,
        "top_confidence": top_confidence,
        "is_chart": top_class in CHART_CLASSES,
        "predicted_classes": predicted_classes,
    }


def clean_layout_line(line: str) -> str:
    """Remove simple Markdown prefixes before checking a line's structure."""

    return re.sub(r"^[#>*-]+\s*", "", line.strip()).strip()


def analyze_form_structure(
    page_text: str,
    widget_count: int,
) -> dict[str, Any]:
    """
    Estimate whether a page has form-like structure.

    The detector uses layout signals instead of specific field names. This is
    important for WARC data because forms can use different labels and may be
    written in English, French, or another language.

    Interactive widgets are treated as strong evidence. Flattened forms are
    scored using checkboxes, explicit label/value lines, empty entry labels,
    and visible fill-in lines. The returned details are stored in the routing
    manifest so the decision can be explained later.
    """

    lines = [
        clean_layout_line(line)
        for line in nonempty_lines(page_text)
    ]
    lines = [line for line in lines if line]

    checkbox_count = sum(
        bool(CHECKBOX_PATTERN.search(line))
        for line in lines
    )
    inline_field_count = sum(
        bool(INLINE_FIELD_PATTERN.match(line))
        for line in lines
    )
    empty_field_count = sum(
        bool(EMPTY_FIELD_PATTERN.match(line))
        for line in lines
    )
    fill_line_count = sum(
        bool(FILL_LINE_PATTERN.search(line))
        for line in lines
    )
    short_line_count = sum(
        len(line.split()) <= 8
        for line in lines
    )
    long_paragraph_count = sum(
        len(line.split()) >= 25
        for line in lines
    )

    line_count = len(lines)
    short_line_ratio = (
        short_line_count / line_count
        if line_count
        else 0.0
    )
    long_paragraph_ratio = (
        long_paragraph_count / line_count
        if line_count
        else 0.0
    )

    # Native PDF widgets are direct evidence of an interactive form.
    if widget_count > 0:
        return {
            "is_form_candidate": True,
            "score": 100,
            "confidence": "high",
            "reasons": ["interactive_pdf_widgets"],
            "signals": {
                "widget_count": widget_count,
                "checkbox_count": checkbox_count,
                "inline_field_count": inline_field_count,
                "empty_field_count": empty_field_count,
                "fill_line_count": fill_line_count,
                "short_line_ratio": round(short_line_ratio, 3),
                "long_paragraph_ratio": round(long_paragraph_ratio, 3),
            },
        }

    score = 0
    reasons: list[str] = []

    if checkbox_count >= 2:
        score += 4
        reasons.append("multiple_checkboxes")
    elif checkbox_count == 1:
        score += 2
        reasons.append("one_checkbox")

    if inline_field_count >= 3:
        score += 4
        reasons.append("multiple_label_value_lines")
    elif inline_field_count == 2:
        score += 3
        reasons.append("two_label_value_lines")
    elif inline_field_count == 1:
        score += 1
        reasons.append("one_label_value_line")

    if empty_field_count >= 3:
        score += 3
        reasons.append("multiple_empty_entry_labels")
    elif empty_field_count >= 1:
        score += 1
        reasons.append("empty_entry_label")

    if fill_line_count >= 2:
        score += 2
        reasons.append("multiple_fill_in_lines")
    elif fill_line_count == 1:
        score += 1
        reasons.append("one_fill_in_line")

    # A high percentage of short lines supports the other signals, but it is
    # never enough on its own because reports also contain short headings.
    if (
        short_line_ratio >= 0.65
        and line_count >= 8
        and (checkbox_count + inline_field_count + empty_field_count) >= 2
    ):
        score += 1
        reasons.append("many_short_lines")

    # Pages dominated by long paragraphs are less likely to be forms.
    if long_paragraph_ratio >= 0.50:
        score -= 2
        reasons.append("mostly_long_paragraphs")

    is_candidate = score >= 4

    return {
        "is_form_candidate": is_candidate,
        "score": score,
        "confidence": "medium" if is_candidate else "low",
        "reasons": reasons,
        "signals": {
            "widget_count": widget_count,
            "checkbox_count": checkbox_count,
            "inline_field_count": inline_field_count,
            "empty_field_count": empty_field_count,
            "fill_line_count": fill_line_count,
            "short_line_ratio": round(short_line_ratio, 3),
            "long_paragraph_ratio": round(long_paragraph_ratio, 3),
        },
    }


def run_docling_extraction(
    pdf_path: Path,
    output_folder: Path,
    inspection_path: Path,
    languages: list[str],
) -> None:
    """Run Docling, save extracted assets, and create the routing manifest."""

    # These imports are intentionally inside this function. The inspect and
    # chart environments do not contain Docling, but they can still import the
    # same pipeline.py file and run their own stages.
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        TableStructureOptions,
        TesseractCliOcrOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    require_files(pdf_path, inspection_path)

    artifacts_value = os.environ.get("DOCLING_ARTIFACTS_PATH")

    if not artifacts_value:
        raise RuntimeError(
            "DOCLING_ARTIFACTS_PATH is not set. "
            "Run: source $HOME/shared_cache_env.sh"
        )

    tables_folder = output_folder / "tables"
    assets_folder = output_folder / "assets"
    charts_folder = output_folder / "charts"
    page_text_folder = output_folder / "pages" / "docling-text"

    for folder in (
        tables_folder,
        assets_folder,
        charts_folder,
        page_text_folder,
    ):
        folder.mkdir(parents=True, exist_ok=True)

    inspection = read_json(inspection_path)
    document_is_scanned = bool(
        inspection.get("document_is_scanned_candidate")
    )

    pipeline_options = PdfPipelineOptions(
        artifacts_path=Path(artifacts_value),
        do_ocr=True,
        ocr_options=TesseractCliOcrOptions(
            lang=languages,
            force_full_page_ocr=document_is_scanned,
        ),
        do_table_structure=True,
        table_structure_options=TableStructureOptions(
            do_cell_matching=True
        ),
        do_picture_classification=True,
        generate_page_images=True,
        generate_picture_images=True,
        images_scale=2.0,
        # Granite performs chart understanding later. Docling is used here to
        # find and crop charts, not to interpret their values.
        do_chart_extraction=False,
        do_picture_description=False,
        document_timeout=600,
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
    docling_runtime = time.perf_counter() - start_time

    document_markdown = document.export_to_markdown()
    (output_folder / "document.md").write_text(
        document_markdown,
        encoding="utf-8",
    )
    write_json(output_folder / "document.json", document.export_to_dict())

    # Collect text items by page so multi-page forms do not mix values from
    # different pages.
    page_text: dict[int, list[str]] = defaultdict(list)

    for item in document.texts:
        page_number = docling_item_page_number(item)
        text = str(getattr(item, "text", "") or "").strip()

        if page_number is not None and text:
            page_text[page_number].append(text)

    # Export every table to a separate CSV file.
    table_counters: dict[int, int] = defaultdict(int)
    tables_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for global_index, table in enumerate(document.tables, start=1):
        page_number = docling_item_page_number(table) or 1
        table_counters[page_number] += 1
        page_table_number = table_counters[page_number]
        csv_path = tables_folder / (
            f"page_{page_number:03d}_table_{page_table_number:02d}.csv"
        )
        table.export_to_dataframe().to_csv(csv_path, index=False)

        tables_by_page[page_number].append(
            {
                "global_table_number": global_index,
                "page_table_number": page_table_number,
                "csv_file": str(csv_path),
            }
        )

    # Save picture crops and queue only chart-classified pictures for Granite.
    picture_counters: dict[int, int] = defaultdict(int)
    pictures_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    chart_tasks: list[dict[str, Any]] = []

    for global_index, picture in enumerate(document.pictures, start=1):
        page_number = docling_item_page_number(picture) or 1
        picture_counters[page_number] += 1
        page_picture_number = picture_counters[page_number]
        image_path = assets_folder / (
            f"page_{page_number:03d}_picture_{page_picture_number:02d}.png"
        )

        image_saved = False
        image_error = None

        try:
            image = picture.get_image(document)

            if image is not None:
                image.save(image_path)
                image_saved = True
        except Exception as error:
            # A failed crop is recorded in the manifest. Other page content can
            # still be returned instead of losing the entire document.
            image_error = str(error)

        classification = picture_classification(picture)
        picture_record: dict[str, Any] = {
            "global_picture_number": global_index,
            "page_picture_number": page_picture_number,
            "image_file": str(image_path) if image_saved else None,
            "image_error": image_error,
            "classification": classification,
        }

        if classification["is_chart"] and image_saved:
            chart_output_folder = charts_folder / (
                f"page_{page_number:03d}_chart_{page_picture_number:02d}"
            )
            picture_record["granite_output_folder"] = str(
                chart_output_folder
            )
            chart_tasks.append(
                {
                    "page_number": page_number,
                    "picture_number": page_picture_number,
                    "classification": classification["top_class"],
                    "classification_confidence": classification[
                        "top_confidence"
                    ],
                    "image": str(image_path),
                    "output_folder": str(chart_output_folder),
                }
            )

        pictures_by_page[page_number].append(picture_record)

    inspection_pages = {
        int(page["page_number"]): page
        for page in inspection.get("pages", [])
    }
    widgets_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for widget in inspection.get("widgets", []):
        widgets_by_page[int(widget["page_number"])].append(widget)

    pages: list[dict[str, Any]] = []

    for page_number in range(1, document.num_pages() + 1):
        inspection_page = inspection_pages.get(page_number, {})
        is_scanned = bool(
            inspection_page.get("is_scanned_candidate", False)
        )
        widgets = widgets_by_page.get(page_number, [])
        tables = tables_by_page.get(page_number, [])
        pictures = pictures_by_page.get(page_number, [])
        text = "\n".join(page_text.get(page_number, []))
        form_analysis = analyze_form_structure(
            page_text=text,
            widget_count=len(widgets),
        )
        is_form_candidate = bool(
            form_analysis["is_form_candidate"]
        )

        page_text_path = page_text_folder / f"page_{page_number:03d}.txt"
        page_text_path.write_text(text, encoding="utf-8")

        routes = [
            "docling_ocr_text" if is_scanned else "docling_native_text"
        ]

        if widgets:
            routes.append("pymupdf_native_widgets")

        if is_form_candidate and not widgets:
            routes.append("docling_ocr_form_candidate")

        if tables:
            routes.append(
                "docling_tableformer_ocr"
                if is_scanned
                else "docling_tableformer"
            )

        if any(
            picture["classification"]["is_chart"]
            for picture in pictures
        ):
            routes.append("granite_chart_pending")

        pages.append(
            {
                "page_number": page_number,
                "is_scanned_candidate": is_scanned,
                "native_text_characters": inspection_page.get(
                    "native_text_characters", 0
                ),
                "docling_text_file": str(page_text_path),
                "widget_count": len(widgets),
                "widgets": widgets,
                "form_candidate": is_form_candidate,
                "form_analysis": form_analysis,
                "tables": tables,
                "pictures": pictures,
                "routes": routes,
            }
        )

    manifest = {
        "pipeline_version": PIPELINE_VERSION,
        "source_pdf": str(pdf_path),
        "output_folder": str(output_folder),
        "document_is_scanned_candidate": document_is_scanned,
        "inspection_runtime_seconds": inspection.get(
            "inspection_runtime_seconds", 0.0
        ),
        "docling_runtime_seconds": round(docling_runtime, 4),
        "page_count": document.num_pages(),
        "table_count": len(document.tables),
        "picture_count": len(document.pictures),
        "chart_task_count": len(chart_tasks),
        "widget_count": len(inspection.get("widgets", [])),
        "pages": pages,
    }

    write_json(output_folder / "routing_manifest.json", manifest)

    chart_tasks_path = output_folder / "chart_tasks.jsonl"

    with chart_tasks_path.open("w", encoding="utf-8") as task_file:
        for task in chart_tasks:
            task_file.write(json.dumps(task, ensure_ascii=False) + "\n")

    print("Docling extraction completed.")
    print(f"Pages: {document.num_pages()}")
    print(f"Tables: {len(document.tables)}")
    print(f"Pictures: {len(document.pictures)}")
    print(f"Charts queued for Granite: {len(chart_tasks)}")


# ---------------------------------------------------------------------------
# Stage 2B: structured forms and readable form text
# ---------------------------------------------------------------------------


def is_checkbox_line(line: str) -> bool:
    stripped = line.strip()
    return (
        any(marker in stripped for marker in CHECKED_MARKERS)
        or any(marker in stripped for marker in UNCHECKED_MARKERS)
        or bool(
            re.match(r"^\s*[-*]?\s*\[\s*[xX ]?\s*\]", stripped)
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
    cleaned = re.sub(r"^\s*[-*]?\s*", "", line.strip())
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
    compact_labels = [(label, compact_text(label)) for label in labels]

    # First try an exact normalized match.
    for index, line in enumerate(lines):
        line_compact = compact_text(line)

        for label, label_compact in compact_labels:
            if line_compact == label_compact:
                return index, label

    # Then allow containment. This handles small OCR differences such as a
    # missing first character in a long declaration sentence.
    for index, line in enumerate(lines):
        line_compact = compact_text(line)

        for label, label_compact in compact_labels:
            if not line_compact or not label_compact:
                continue

            if label_compact in line_compact or line_compact in label_compact:
                return index, label

    return None, None


def extract_inline_value(line: str, labels: list[str]) -> str | None:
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

    inline_value = extract_inline_value(lines[index], labels)

    if inline_value:
        return {
            "label_found": True,
            "matched_label": matched_label,
            "value": inline_value,
            "source_line": lines[index],
        }

    # Most flattened forms put the value on one of the next few lines.
    for candidate_index in range(index + 1, min(index + 5, len(lines))):
        candidate = lines[candidate_index].strip()

        if not candidate or candidate.startswith("#"):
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
    compact_labels = [(label, compact_text(label)) for label in labels]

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

    # The label can remain readable even if OCR loses the box symbol.
    index, matched_label = find_label(lines, labels)

    return {
        "label_found": index is not None,
        "matched_label": matched_label,
        "value": None,
        "source_line": lines[index] if index is not None else None,
    }


def parse_schema_form(text: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Extract a known flattened form using labels from a small JSON schema."""

    lines = nonempty_lines(text)
    fields = schema.get("fields", [])
    all_labels = {
        compact_text(label)
        for field in fields
        for label in field.get("labels", [])
    }
    extracted_fields: dict[str, dict[str, Any]] = {}

    for field in fields:
        field_name = field["name"]
        field_type = field.get("type", "text")
        labels = field.get("labels", [])

        if field_type == "checkbox":
            result = parse_checkbox_field(lines, labels)
        else:
            result = parse_text_field(lines, labels, all_labels)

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
        bool(field["label_found"]) for field in extracted_fields.values()
    )
    values_found = sum(
        bool(field["value_found"]) for field in extracted_fields.values()
    )

    return {
        "schema_name": schema.get("schema_name", "unnamed_form_schema"),
        "fields": extracted_fields,
        "metrics": {
            "expected_fields": expected_count,
            "labels_found": labels_found,
            "values_found": values_found,
            "label_coverage_rate": round(
                labels_found / expected_count if expected_count else 1.0,
                4,
            ),
            "value_coverage_rate": round(
                values_found / expected_count if expected_count else 1.0,
                4,
            ),
        },
    }


def generic_form_candidates(text: str) -> list[dict[str, Any]]:
    """
    Collect form fields that can be extracted without knowing the template.

    This intentionally handles only explicit structures that can be explained
    reliably: checkboxes, ``Label: value`` lines, and ``Label:`` lines. Raw
    Docling text is still preserved for fields whose relationships are unclear.
    """

    candidates: list[dict[str, Any]] = []
    lines = nonempty_lines(text)

    for index, line in enumerate(lines):
        if is_checkbox_line(line):
            label = checkbox_label(line)

            if label:
                candidates.append(
                    {
                        "field_type": "checkbox",
                        "label": label,
                        "value": checkbox_state(line),
                        "source": "checkbox_line",
                        "source_line": line,
                    }
                )

            continue

        inline_match = re.match(
            r"^\s*([^:]{2,80})\s*:\s*(.+?)\s*$",
            line,
        )

        if inline_match:
            candidates.append(
                {
                    "field_type": "text",
                    "label": inline_match.group(1).strip(),
                    "value": inline_match.group(2).strip(),
                    "source": "inline_label_value",
                    "source_line": line,
                }
            )
            continue

        empty_match = re.match(
            r"^\s*([^:]{2,80})\s*:\s*$",
            line,
        )

        if not empty_match:
            continue

        # A value immediately after ``Label:`` is useful, but we stop when the
        # next line looks like another field or a checkbox.
        value: str | None = None

        if index + 1 < len(lines):
            next_line = lines[index + 1].strip()
            next_is_field = bool(
                INLINE_FIELD_PATTERN.match(next_line)
                or EMPTY_FIELD_PATTERN.match(next_line)
                or is_checkbox_line(next_line)
            )

            if next_line and not next_is_field:
                value = next_line

        candidates.append(
            {
                "field_type": "text",
                "label": empty_match.group(1).strip(),
                "value": value,
                "source": (
                    "label_then_next_line"
                    if value is not None
                    else "empty_label"
                ),
                "source_line": line,
            }
        )

    return candidates


def structure_native_widgets(
    widgets: list[dict[str, Any]],
) -> dict[str, Any]:
    """Create a field dictionary from exact interactive PDF widget values."""

    fields: dict[str, dict[str, Any]] = {}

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
                field["value"] is not None for field in fields.values()
            ),
        },
    }


def replace_route(
    routes: list[str],
    old_route: str,
    new_route: str,
) -> list[str]:
    replaced = [new_route if route == old_route else route for route in routes]

    if new_route not in replaced:
        replaced.append(new_route)

    return replaced


def schema_display_label(
    schema_field: dict[str, Any],
    result_field: dict[str, Any] | None,
) -> str:
    """Choose a readable label from schema metadata or widget metadata."""

    explicit_label = str(schema_field.get("display_label") or "").strip()

    if explicit_label:
        return explicit_label

    if result_field:
        widget_label = str(result_field.get("field_label") or "").strip()

        if widget_label:
            return widget_label

    labels = schema_field.get("labels", [])

    if labels:
        return str(labels[0])

    return schema_field["name"].replace("_", " ").title()


def render_schema_form(
    schema: dict[str, Any],
    result_fields: dict[str, dict[str, Any]],
) -> str:
    """Create the same readable form layout for digital and scanned forms."""

    lines: list[str] = []
    title = str(schema.get("title") or "").strip()

    if title:
        lines.extend([title, ""])

    current_section: str | None = None

    for schema_field in schema.get("fields", []):
        field_name = schema_field["name"]
        field_type = schema_field.get("type", "text")
        section = str(schema_field.get("section") or "").strip()
        result_field = result_fields.get(field_name)
        label = schema_display_label(schema_field, result_field)
        value = result_field.get("value") if result_field else None

        if section and section != current_section:
            if lines and lines[-1] != "":
                lines.append("")

            lines.append(section)
            current_section = section

        if field_type == "checkbox":
            marker = "[x]" if value is True else "[ ]" if value is False else "[?]"
            lines.append(f"{marker} {label}")
            continue

        rendered_value = (
            str(value).strip() if value is not None else "[Not extracted]"
        )

        if schema_field.get("multiline", False):
            lines.extend([f"{label}:", rendered_value])
        else:
            lines.append(f"{label}: {rendered_value}")

    while lines and lines[-1] == "":
        lines.pop()

    return "\n".join(lines) + "\n"


def render_generic_form(
    fields: dict[str, dict[str, Any]],
    method: str,
) -> str:
    """Create readable text for widget fields or generic flattened-form fields."""

    title = (
        "Interactive PDF form"
        if method == "pymupdf_native_widgets"
        else "Possible flattened form"
    )
    lines = [title, ""]

    for field_name, field in fields.items():
        label = str(field.get("field_label") or "").strip()
        label = label or field_name.replace("_", " ").title()
        value = field.get("value")
        field_type = normalize_text(field.get("field_type"))

        if "checkbox" in field_type or "radio" in field_type:
            marker = "[x]" if value is True else "[ ]" if value is False else "[?]"
            lines.append(f"{marker} {label}")
        else:
            rendered_value = (
                str(value)
                if value is not None
                else "[Not extracted]"
            )
            lines.append(f"{label}: {rendered_value}")

    return "\n".join(lines).rstrip() + "\n"


def run_form_processing(
    output_folder: Path,
    schema_path: Path | None,
) -> None:
    """Structure digital widgets or OCR form text and create readable forms."""

    manifest_path = output_folder / "routing_manifest.json"
    markdown_path = output_folder / "document.md"
    widgets_path = output_folder / "forms" / "native_widgets.json"
    require_files(manifest_path, markdown_path, widgets_path)

    schema: dict[str, Any] | None = None

    if schema_path is not None:
        schema_path = schema_path.expanduser().resolve()
        require_files(schema_path)
        schema = read_json(schema_path)

    manifest = read_json(manifest_path)
    all_widgets = read_json(widgets_path)
    full_markdown = markdown_path.read_text(encoding="utf-8")
    forms_folder = output_folder / "forms"
    forms_folder.mkdir(parents=True, exist_ok=True)

    widgets_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for widget in all_widgets:
        widgets_by_page[int(widget.get("page_number", 1))].append(widget)

    form_results: list[dict[str, Any]] = []

    for page in manifest.get("pages", []):
        page_number = int(page["page_number"])
        page_widgets = widgets_by_page.get(page_number, [])

        if page_widgets:
            structured = structure_native_widgets(page_widgets)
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

        elif page.get("form_candidate") and schema is not None:
            # Use only this page's text in a multi-page document.
            if manifest.get("page_count") == 1:
                source_text = full_markdown
            else:
                source_text = Path(page["docling_text_file"]).read_text(
                    encoding="utf-8"
                )

            structured = parse_schema_form(source_text, schema)
            values_found = structured["metrics"]["values_found"]
            expected_fields = structured["metrics"]["expected_fields"]
            status = "success" if values_found == expected_fields else "partial"

            page_result = {
                "page_number": page_number,
                "status": status,
                "method": "docling_ocr_schema_parser",
                **structured,
                "generic_form_candidates": generic_form_candidates(
                    source_text
                ),
            }
            page["routes"] = replace_route(
                page.get("routes", []),
                "docling_ocr_form_candidate",
                "docling_ocr_form_structured",
            )

        elif page.get("form_candidate"):
            # Without a known schema, preserve generic candidates but mark the
            # result partial because field completeness cannot be guaranteed.
            source_text = Path(page["docling_text_file"]).read_text(
                encoding="utf-8"
            )
            candidates = generic_form_candidates(source_text)
            generic_fields = {
                f"field_{index:03d}": {
                    "field_name": f"field_{index:03d}",
                    "field_type": candidate["field_type"],
                    "field_label": candidate["label"],
                    "value": candidate["value"],
                    "source": candidate["source"],
                    "source_line": candidate["source_line"],
                }
                for index, candidate in enumerate(candidates, start=1)
            }
            page_result = {
                "page_number": page_number,
                "status": "partial",
                "method": "docling_generic_form_parser",
                "fields": generic_fields,
                "metrics": {
                    "candidate_count": len(candidates),
                },
                "generic_form_candidates": candidates,
            }
            page["routes"] = replace_route(
                page.get("routes", []),
                "docling_ocr_form_candidate",
                "docling_generic_form_partial",
            )

        else:
            continue

        if schema is not None:
            readable_text = render_schema_form(
                schema,
                page_result.get("fields", {}),
            )
        else:
            readable_text = render_generic_form(
                fields=page_result.get("fields", {}),
                method=page_result["method"],
            )

        readable_path = (
            forms_folder / f"page_{page_number:03d}_form_readable.txt"
        )
        readable_path.write_text(readable_text, encoding="utf-8")
        page_result["readable_text"] = readable_text.rstrip("\n")
        page_result["readable_text_file"] = str(readable_path)

        page_form_path = forms_folder / f"page_{page_number:03d}_form.json"
        write_json(page_form_path, page_result)

        page["form_result"] = {
            "status": page_result["status"],
            "method": page_result["method"],
            "result_file": str(page_form_path),
            "readable_text_file": str(readable_path),
        }
        form_results.append(page_result)

    structured_forms = {
        "source_pdf": manifest["source_pdf"],
        "form_page_count": len(form_results),
        "forms": form_results,
    }
    write_json(forms_folder / "structured_forms.json", structured_forms)

    manifest["structured_form_page_count"] = len(form_results)
    manifest["pages"] = manifest.get("pages", [])
    write_json(manifest_path, manifest)

    print("Structured form processing completed.")
    print(f"Form pages: {len(form_results)}")

    for form in form_results:
        print(
            f"Page {form['page_number']}: "
            f"{form['method']} ({form['status']})"
        )


def run_extraction(args: argparse.Namespace) -> None:
    """Run Docling first, then structure any detected forms."""

    pdf_path = args.pdf.expanduser().resolve()
    output_folder = args.output_folder.expanduser().resolve()
    inspection_path = args.inspection_json.expanduser().resolve()

    run_docling_extraction(
        pdf_path=pdf_path,
        output_folder=output_folder,
        inspection_path=inspection_path,
        languages=args.languages,
    )
    run_form_processing(
        output_folder=output_folder,
        schema_path=args.form_schema,
    )

    print(f"Output folder: {output_folder}")


# ---------------------------------------------------------------------------
# Stage 3: Granite chart extraction
# ---------------------------------------------------------------------------


def run_granite_task(
    model: Any,
    processor: Any,
    image: Any,
    prompt: str,
    torch_module: Any,
) -> str:
    """Send one image and one Granite chart prompt to the model."""

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    formatted_text = processor.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(
        text=[formatted_text],
        images=[image],
        return_tensors="pt",
        padding=True,
        do_pad=True,
    )
    inputs = {
        name: value.to(model.device) if hasattr(value, "to") else value
        for name, value in inputs.items()
    }
    prompt_length = inputs["input_ids"].shape[1]

    with torch_module.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False,
            use_cache=True,
        )

    generated = outputs[0, prompt_length:]
    result = processor.decode(
        generated,
        skip_special_tokens=True,
    ).strip()

    del inputs, outputs
    torch_module.cuda.empty_cache()
    return result


def run_charts(args: argparse.Namespace) -> None:
    """Load Granite once and process all chart tasks queued by Docling."""

    # Lazy imports keep the CPU environments independent of the GPU packages.
    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    tasks_path = args.tasks_jsonl.expanduser().resolve()
    require_files(tasks_path)

    tasks = [
        json.loads(line)
        for line in tasks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if not tasks:
        print("No chart tasks were detected. GPU stage skipped.")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError(
            "This PyTorch build does not support Tesla V100 sm_70."
        )

    cache_dir = os.environ.get("HF_HUB_CACHE")

    if not cache_dir:
        raise RuntimeError(
            "HF_HUB_CACHE is not set. "
            "Run: source $HOME/shared_cache_env.sh"
        )

    model_path = snapshot_download(
        repo_id=args.model_id,
        cache_dir=cache_dir,
        local_files_only=True,
    )

    print(f"Chart tasks: {len(tasks)}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Model snapshot: {model_path}")
    print("Model dtype: torch.float16")

    load_start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(
        model_path,
        local_files_only=True,
    )
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.float16,
        device_map="auto",
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).eval()
    model_load_seconds = time.perf_counter() - load_start

    total_inference_seconds = 0.0

    for task_number, task in enumerate(tasks, start=1):
        image_path = Path(task["image"])
        output_folder = Path(task["output_folder"])
        require_files(image_path)
        output_folder.mkdir(parents=True, exist_ok=True)

        print()
        print(
            f"Processing chart {task_number}/{len(tasks)}: "
            f"{image_path.name}"
        )

        start_time = time.perf_counter()

        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
            raw_chart_data = run_granite_task(
                model,
                processor,
                image,
                "<chart2csv>",
                torch,
            )
            chart_summary = run_granite_task(
                model,
                processor,
                image,
                "<chart2summary>",
                torch,
            )

        chart_data = strip_markdown_code_fence(raw_chart_data) or ""
        inference_seconds = time.perf_counter() - start_time
        total_inference_seconds += inference_seconds

        # Save a true CSV file and the older TXT filename for compatibility.
        (output_folder / "chart_data.csv").write_text(
            chart_data + "\n",
            encoding="utf-8",
        )
        (output_folder / "chart_data.txt").write_text(
            chart_data + "\n",
            encoding="utf-8",
        )
        (output_folder / "chart_summary.txt").write_text(
            chart_summary,
            encoding="utf-8",
        )
        write_json(
            output_folder / "granite_metadata.json",
            {
                "status": "success",
                "model_id": args.model_id,
                "model_snapshot": model_path,
                "image": str(image_path),
                "page_number": task["page_number"],
                "picture_number": task["picture_number"],
                "classification": task["classification"],
                "classification_confidence": task[
                    "classification_confidence"
                ],
                "gpu": torch.cuda.get_device_name(0),
                "dtype": "torch.float16",
                "model_load_seconds": round(model_load_seconds, 4),
                "inference_seconds": round(inference_seconds, 4),
            },
        )
        print(f"Inference: {inference_seconds:.2f} seconds")

    # This top-level runtime file avoids counting model loading more than once
    # when a document contains several charts.
    runtime_path = tasks_path.parent / "granite_runtime.json"
    write_json(
        runtime_path,
        {
            "model_id": args.model_id,
            "task_count": len(tasks),
            "model_load_seconds": round(model_load_seconds, 4),
            "total_inference_seconds": round(total_inference_seconds, 4),
        },
    )

    print()
    print("Granite chart stage completed.")


# ---------------------------------------------------------------------------
# Stage 4: final result assembly
# ---------------------------------------------------------------------------


def read_chart_data(chart_folder: Path) -> str | None:
    """Prefer chart_data.csv but support outputs from older test runs."""

    csv_path = chart_folder / "chart_data.csv"

    if csv_path.is_file():
        return strip_markdown_code_fence(read_optional_text(csv_path))

    return strip_markdown_code_fence(
        read_optional_text(chart_folder / "chart_data.txt")
    )


def load_structured_forms(output_folder: Path) -> dict[str, Any]:
    path = output_folder / "forms" / "structured_forms.json"

    if path.is_file():
        return read_json(path)

    return {
        "form_page_count": 0,
        "forms": [],
    }


def granite_runtime_values(output_folder: Path) -> tuple[float, float]:
    """Return model-load time once and the sum of chart inference times."""

    runtime_path = output_folder / "granite_runtime.json"

    if runtime_path.is_file():
        runtime = read_json(runtime_path)
        return (
            float(runtime.get("model_load_seconds", 0.0) or 0.0),
            float(runtime.get("total_inference_seconds", 0.0) or 0.0),
        )

    # Compatibility fallback for runs created before granite_runtime.json.
    load_times: list[float] = []
    inference_times: list[float] = []

    for metadata_path in output_folder.rglob("granite_metadata.json"):
        metadata = read_json(metadata_path)
        load_times.append(float(metadata.get("model_load_seconds", 0.0) or 0.0))
        inference_times.append(
            float(metadata.get("inference_seconds", 0.0) or 0.0)
        )

    return (
        max(load_times, default=0.0),
        sum(inference_times),
    )


def append_readable_forms_section(
    markdown_parts: list[str],
    forms: list[dict[str, Any]],
) -> None:
    """Add normalized form text before the detailed structured JSON."""

    readable_forms = [
        form for form in forms if form.get("readable_text")
    ]

    if not readable_forms:
        return

    markdown_parts.extend(["", "## Reconstructed readable forms", ""])

    for form in readable_forms:
        markdown_parts.extend(
            [
                f"### Page {form['page_number']} form",
                "",
                f"**Method:** `{form['method']}`",
                "",
                "```text",
                form["readable_text"],
                "```",
                "",
            ]
        )


def append_structured_forms_section(
    markdown_parts: list[str],
    forms: list[dict[str, Any]],
) -> None:
    if not forms:
        return

    markdown_parts.extend(["", "## Structured forms", ""])

    for form in forms:
        markdown_parts.extend(
            [
                f"### Page {form['page_number']} form",
                "",
                f"**Method:** `{form['method']}`",
                "",
                "```json",
                json.dumps(
                    form.get("fields", {}),
                    indent=2,
                    ensure_ascii=False,
                ),
                "```",
                "",
            ]
        )


def read_rectangular_csv(csv_path: Path) -> list[list[str]]:
    """Read a CSV without changing blank, duplicate, or numeric-looking cells."""

    with csv_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        rows = list(csv.reader(csv_file))

    if not rows:
        return []

    column_count = max(len(row) for row in rows)

    return [
        row + [""] * (column_count - len(row))
        for row in rows
    ]


def html_table_cell(value: str) -> str:
    """Escape one CSV value for an HTML table embedded in Markdown."""

    escaped = html.escape(value, quote=False).replace("$", "&#36;")

    return (
        escaped
        .replace("\r\n", "<br>")
        .replace("\r", "<br>")
        .replace("\n", "<br>")
    )


def csv_to_embedded_html_table(csv_path: Path) -> str:
    """Convert a canonical table CSV into stable HTML for Markdown output."""

    rows = read_rectangular_csv(csv_path)

    if not rows:
        return "<table></table>"

    header = rows[0]
    body = rows[1:]
    output = ["<table>", "  <thead>", "    <tr>"]

    for value in header:
        output.append(
            f"      <th scope=\"col\">{html_table_cell(value)}</th>"
        )

    output.extend(["    </tr>", "  </thead>", "  <tbody>"])

    for row in body:
        output.append("    <tr>")

        for value in row:
            output.append(f"      <td>{html_table_cell(value)}</td>")

        output.append("    </tr>")

    output.extend(["  </tbody>", "</table>"])
    return "\n".join(output)


def markdown_table_block_ranges(markdown: str) -> list[tuple[int, int]]:
    """Return line ranges for ordinary pipe-style Markdown tables."""

    separator_cell = re.compile(r"^:?-{3,}:?$")
    lines = markdown.splitlines()
    ranges: list[tuple[int, int]] = []
    index = 0

    while index + 1 < len(lines):
        header_line = lines[index]
        separator_line = lines[index + 1]
        stripped_separator = separator_line.strip().strip("|")
        separator_cells = [
            cell.strip().replace(" ", "")
            for cell in stripped_separator.split("|")
        ]
        is_separator = bool(separator_cells) and all(
            separator_cell.fullmatch(cell)
            for cell in separator_cells
        )

        if "|" not in header_line or not is_separator:
            index += 1
            continue

        end = index + 2

        while (
            end < len(lines)
            and lines[end].strip()
            and "|" in lines[end]
        ):
            end += 1

        ranges.append((index, end))
        index = end

    return ranges


def replace_markdown_tables_with_html(
    document_markdown: str,
    table_files: list[Path],
) -> tuple[str, dict[str, Any]]:
    """Replace Docling pipe tables with CSV-derived HTML in document order."""

    html_tables: list[str] = []

    for csv_path in table_files:
        html_table = csv_to_embedded_html_table(csv_path)
        html_path = csv_path.with_suffix(".html")
        html_path.write_text(html_table + "\n", encoding="utf-8")
        html_tables.append(html_table)

    block_ranges = markdown_table_block_ranges(document_markdown)
    replacement_count = min(len(block_ranges), len(html_tables))
    lines = document_markdown.splitlines()
    output: list[str] = []
    previous_end = 0

    for table_index, (start, end) in enumerate(
        block_ranges[:replacement_count]
    ):
        output.extend(lines[previous_end:start])
        output.extend(["", html_tables[table_index], ""])
        previous_end = end

    output.extend(lines[previous_end:])
    unmatched_html_tables = html_tables[replacement_count:]

    if unmatched_html_tables:
        output.extend(["", "## Tables not positioned in document", ""])

        for offset, html_table in enumerate(
            unmatched_html_tables,
            start=replacement_count + 1,
        ):
            output.extend(
                [
                    f"### Extracted table {offset}",
                    "",
                    html_table,
                    "",
                ]
            )

    metadata = {
        "canonical_format": "csv",
        "display_format": "embedded_html",
        "csv_table_count": len(table_files),
        "markdown_table_blocks_found": len(block_ranges),
        "html_tables_replaced_in_document": replacement_count,
        "html_tables_appended_as_fallback": len(unmatched_html_tables),
        "unmatched_markdown_table_blocks": max(
            len(block_ranges) - replacement_count,
            0,
        ),
    }

    return "\n".join(output).strip() + "\n", metadata


def append_charts_section(
    markdown_parts: list[str],
    document_result: dict[str, Any],
) -> None:
    chart_sections: list[str] = []

    for page in document_result["pages"]:
        for picture in page["pictures"]:
            granite = picture.get("granite_result")

            if not granite or granite["status"] != "success":
                continue

            classification = picture.get("classification", {}).get(
                "top_class"
            )
            chart_sections.extend(
                [
                    f"### Page {page['page_number']} chart",
                    "",
                    f"**Detected type:** `{classification}`",
                    "",
                    "```csv",
                    granite["chart_data"] or "",
                    "```",
                    "",
                    granite["chart_summary"] or "",
                    "",
                ]
            )

    if chart_sections:
        markdown_parts.extend(
            ["", "## Granite chart results", "", *chart_sections]
        )


def run_finalize(args: argparse.Namespace) -> None:
    """Merge routing, forms, tables, and charts into final user-facing files."""

    output_folder = args.output_folder.expanduser().resolve()
    manifest_path = output_folder / "routing_manifest.json"
    require_files(manifest_path, output_folder / "document.md")
    manifest: dict[str, Any] = read_json(manifest_path)

    completed_charts = 0

    for page in manifest["pages"]:
        for picture in page["pictures"]:
            chart_folder_value = picture.get("granite_output_folder")

            if not chart_folder_value:
                continue

            chart_folder = Path(chart_folder_value)
            metadata_path = chart_folder / "granite_metadata.json"
            metadata = read_json(metadata_path) if metadata_path.is_file() else None
            chart_data = read_chart_data(chart_folder)
            chart_success = bool(
                metadata
                and metadata.get("status") == "success"
                and chart_data
            )
            granite_result = {
                "status": "success" if chart_success else "missing",
                "chart_data": chart_data,
                "chart_summary": read_optional_text(
                    chart_folder / "chart_summary.txt"
                ),
                "metadata": metadata,
            }

            if chart_success:
                completed_charts += 1
                page["routes"] = [
                    "granite_chart_complete"
                    if route == "granite_chart_pending"
                    else route
                    for route in page["routes"]
                ]

            picture["granite_result"] = granite_result

    structured_forms = load_structured_forms(output_folder)
    forms = structured_forms.get("forms", [])
    successful_forms = sum(form.get("status") == "success" for form in forms)
    partial_forms = sum(form.get("status") == "partial" for form in forms)
    charts_complete = completed_charts == manifest["chart_task_count"]
    forms_complete = all(form.get("status") == "success" for form in forms)

    table_files = sorted((output_folder / "tables").glob("*.csv"))
    raw_document_markdown = (
        read_optional_text(output_folder / "document.md") or ""
    )
    rendered_document_markdown, table_rendering = (
        replace_markdown_tables_with_html(
            raw_document_markdown,
            table_files,
        )
    )
    (output_folder / "document_with_html_tables.md").write_text(
        rendered_document_markdown,
        encoding="utf-8",
    )

    document_result = {
        **manifest,
        "completed_chart_count": completed_charts,
        "structured_forms": structured_forms,
        "table_rendering": table_rendering,
        "pipeline_complete": charts_complete and forms_complete,
    }
    write_json(output_folder / "document_result.json", document_result)

    markdown_parts = [
        "# Final PDF Extraction Result",
        "",
        f"**Source:** `{manifest['source_pdf']}`",
        "",
        "## Extracted document",
        "",
        rendered_document_markdown,
    ]
    append_readable_forms_section(markdown_parts, forms)
    append_structured_forms_section(markdown_parts, forms)
    append_charts_section(markdown_parts, document_result)

    (output_folder / "combined_result.md").write_text(
        "\n".join(markdown_parts).strip() + "\n",
        encoding="utf-8",
    )

    form_fields_extracted = sum(
        len(form.get("fields", {})) for form in forms
    )
    readable_form_pages = sum(bool(form.get("readable_text")) for form in forms)
    granite_load, granite_inference = granite_runtime_values(output_folder)
    inspection_runtime = float(
        manifest.get("inspection_runtime_seconds", 0.0) or 0.0
    )
    docling_runtime = float(
        manifest.get("docling_runtime_seconds", 0.0) or 0.0
    )

    summary = {
        "pipeline_version": PIPELINE_VERSION,
        "source_pdf": manifest["source_pdf"],
        "pages": manifest["page_count"],
        "tables": manifest["table_count"],
        "table_display_format": table_rendering["display_format"],
        "table_html_replacements": table_rendering[
            "html_tables_replaced_in_document"
        ],
        "table_html_fallbacks": table_rendering[
            "html_tables_appended_as_fallback"
        ],
        "pictures": manifest["picture_count"],
        "charts_detected": manifest["chart_task_count"],
        "charts_completed": completed_charts,
        "form_pages_structured": len(forms),
        "form_pages_successful": successful_forms,
        "form_pages_partial": partial_forms,
        "form_fields_extracted": form_fields_extracted,
        "readable_form_pages": readable_form_pages,
        "native_widgets": manifest["widget_count"],
        "document_is_scanned_candidate": manifest[
            "document_is_scanned_candidate"
        ],
        "inspection_runtime_seconds": round(inspection_runtime, 4),
        "docling_runtime_seconds": round(docling_runtime, 4),
        "granite_model_load_seconds": round(granite_load, 4),
        "granite_inference_seconds": round(granite_inference, 4),
        "known_component_runtime_seconds": round(
            inspection_runtime
            + docling_runtime
            + granite_load
            + granite_inference,
            4,
        ),
        "pipeline_complete": document_result["pipeline_complete"],
    }
    write_json(output_folder / "run_summary.json", summary)

    print("Final pipeline output created.")
    print(json.dumps(summary, indent=2))
    print(f"Output folder: {output_folder}")


# ---------------------------------------------------------------------------
# Program entry point
# ---------------------------------------------------------------------------


def main() -> None:
    args = build_parser().parse_args()

    if args.stage == "inspect":
        run_inspection(args)
    elif args.stage == "extract":
        run_extraction(args)
    elif args.stage == "charts":
        run_charts(args)
    elif args.stage == "finalize":
        run_finalize(args)
    else:
        raise ValueError(f"Unknown stage: {args.stage}")


if __name__ == "__main__":
    main()
