"""Inspect a PDF with PyMuPDF before Docling processing.

This stage records native text, image counts, scanned-page candidates,
and interactive PDF widgets. Run it with the canai-rag environment.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect a PDF with PyMuPDF.")
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--native-text-threshold", type=int, default=20)
    return parser.parse_args()


def checkbox_value(value: Any) -> bool:
    normalized = str(value or "").strip().lower()
    return normalized not in {
        "", "off", "false", "no", "none", "0", "unchecked"
    }


def inspect_widget(widget: Any, page_number: int) -> dict[str, Any]:
    field_type = str(getattr(widget, "field_type_string", "") or "Unknown")
    raw_value = getattr(widget, "field_value", None)
    compact_type = field_type.lower().replace(" ", "")

    if compact_type in {"checkbox", "radiobutton"}:
        semantic_value: Any = checkbox_value(raw_value)
    else:
        semantic_value = "" if raw_value is None else str(raw_value)

    rect = widget.rect

    try:
        button_states = widget.button_states()
    except Exception:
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
    return len(re.sub(r"\s+", "", text))


def main() -> None:
    args = parse_args()
    pdf_path = args.pdf.expanduser().resolve()
    output_folder = args.output_folder.expanduser().resolve()

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    native_text_folder = output_folder / "pages" / "native-text"
    forms_folder = output_folder / "forms"
    native_text_folder.mkdir(parents=True, exist_ok=True)
    forms_folder.mkdir(parents=True, exist_ok=True)

    pages: list[dict[str, Any]] = []
    all_widgets: list[dict[str, Any]] = []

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

            native_text_path = native_text_folder / f"page_{page_number:03d}.txt"
            native_text_path.write_text(native_text, encoding="utf-8")

            pages.append({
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
            })

    document_is_scanned = bool(pages) and all(
        page["is_scanned_candidate"] for page in pages
    )

    result = {
        "source_pdf": str(pdf_path),
        "page_count": len(pages),
        "native_text_threshold": args.native_text_threshold,
        "document_is_scanned_candidate": document_is_scanned,
        "total_widgets": len(all_widgets),
        "pages": pages,
        "widgets": all_widgets,
    }

    (output_folder / "pymupdf_inspection.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    (forms_folder / "native_widgets.json").write_text(
        json.dumps(all_widgets, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    print("PyMuPDF inspection completed.")
    print(f"Pages: {len(pages)}")
    print(f"Native widgets: {len(all_widgets)}")
    print(f"Scanned document candidate: {document_is_scanned}")


if __name__ == "__main__":
    main()
