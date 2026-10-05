"""Stage 1: inspect native PDF text and interactive form widgets with PyMuPDF."""

from __future__ import annotations

import argparse
import re
import time
from typing import Any

from common import (
    PIPELINE_VERSION,
    require_files,
    validate_output_tree,
    write_json,
    write_text_secure,
)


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
    from ocr_routing import corrupt_text_layer_features, math_span_evidence

    pdf_path = args.pdf.expanduser().resolve()
    output_folder = validate_output_tree(
        args.output_folder, args.trusted_output_root
    )
    require_files(pdf_path)

    checkpoint_configuration = {
        "pipeline_version": PIPELINE_VERSION,
        "native_text_threshold": args.native_text_threshold,
    }
    if args.page_checkpoint_root is not None:
        from page_checkpoints import restore_inspection_checkpoint

        if restore_inspection_checkpoint(
            args.page_checkpoint_root,
            pdf_path,
            output_folder,
            checkpoint_configuration,
        ):
            print("Reused valid PyMuPDF inspection checkpoint.")
            return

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
            page_area = max(float(page.rect.width * page.rect.height), 1.0)
            image_rectangles = []
            for image_info in page.get_images(full=True):
                try:
                    for rectangle in page.get_image_rects(image_info[0]):
                        clipped = rectangle & page.rect
                        if not clipped.is_empty:
                            image_rectangles.append(clipped)
                except (RuntimeError, ValueError):
                    continue
            raster_coverage = min(
                sum(float(rectangle.width * rectangle.height) for rectangle in image_rectangles)
                / page_area,
                1.0,
            )
            native_spans = [
                {
                    "text": str(span.get("text") or ""),
                    "font": str(span.get("font") or ""),
                    "size": float(span.get("size", 0.0) or 0.0),
                    "bbox": [round(float(value), 2) for value in span.get("bbox", [])],
                }
                for block in page.get_text("dict").get("blocks", [])
                for line in block.get("lines", [])
                for span in line.get("spans", [])
                if span.get("text")
            ]
            formula_evidence = math_span_evidence(native_spans)

            widgets = [
                inspect_widget(widget, page_number)
                for widget in (page.widgets() or [])
            ]
            all_widgets.extend(widgets)

            native_text_path = (
                native_text_folder / f"page_{page_number:03d}.txt"
            )
            write_text_secure(native_text_path, native_text)

            pages.append(
                {
                    "page_number": page_number,
                    "width": round(float(page.rect.width), 2),
                    "height": round(float(page.rect.height), 2),
                    "rotation": int(page.rotation),
                    "native_text_characters": native_characters,
                    "native_text_file": str(native_text_path),
                    "image_count": len(page.get_images(full=True)),
                    "raster_coverage": round(raster_coverage, 6),
                    "native_text_layer_quality": corrupt_text_layer_features(
                        native_text
                    ),
                    "formula_evidence": formula_evidence,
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
    if (output_folder / "source.pdf").is_file():
        result["source_pdf_copy"] = "source.pdf"

    write_json(output_folder / "pymupdf_inspection.json", result)
    write_json(forms_folder / "native_widgets.json", all_widgets)
    if args.page_checkpoint_root is not None:
        from page_checkpoints import commit_inspection_checkpoint

        commit_inspection_checkpoint(
            args.page_checkpoint_root,
            pdf_path,
            output_folder,
            checkpoint_configuration,
        )

    print("PyMuPDF inspection completed.")
    print(f"Pages: {len(pages)}")
    print(f"Native widgets: {len(all_widgets)}")
    print(f"Scanned document candidate: {document_is_scanned}")
