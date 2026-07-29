"""Process a PDF with Docling and create a routing manifest.

Run this stage with the canai-docling environment.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableStructureOptions,
    TesseractCliOcrOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption

CHART_CLASSES = {
    "bar_chart",
    "line_chart",
    "pie_chart",
    "scatter_plot",
    "box_plot",
}

FORM_TERMS = {
    "applicant",
    "application date",
    "reference number",
    "requested amount",
    "declaration",
    "signature",
    "organization",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Docling stage.")
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--inspection-json", type=Path, required=True)
    parser.add_argument("--languages", nargs="+", default=["eng", "fra"])
    return parser.parse_args()


def serialize(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json")
        except TypeError:
            return value.model_dump()
    if isinstance(value, dict):
        return {str(key): serialize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialize(item) for item in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def item_page_number(item: Any) -> int | None:
    provenance = getattr(item, "prov", None) or []
    if not provenance:
        return None
    return int(provenance[0].page_no)


def picture_classification(picture: Any) -> dict[str, Any]:
    annotations = serialize(getattr(picture, "annotations", []))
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


def form_candidate_score(page_text: str) -> int:
    normalized = " ".join(page_text.lower().split())
    return sum(term in normalized for term in FORM_TERMS)


def main() -> None:
    args = parse_args()
    pdf_path = args.pdf.expanduser().resolve()
    output_folder = args.output_folder.expanduser().resolve()
    inspection_path = args.inspection_json.expanduser().resolve()

    for path in (pdf_path, inspection_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    artifacts_value = os.environ.get("DOCLING_ARTIFACTS_PATH")
    if not artifacts_value:
        raise RuntimeError("DOCLING_ARTIFACTS_PATH is not set.")

    output_folder.mkdir(parents=True, exist_ok=True)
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

    inspection = json.loads(inspection_path.read_text(encoding="utf-8"))
    document_is_scanned = bool(
        inspection.get("document_is_scanned_candidate")
    )

    pipeline_options = PdfPipelineOptions(
        artifacts_path=Path(artifacts_value),
        do_ocr=True,
        ocr_options=TesseractCliOcrOptions(
            lang=args.languages,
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
    runtime_seconds = time.perf_counter() - start_time

    markdown = document.export_to_markdown()
    (output_folder / "document.md").write_text(markdown, encoding="utf-8")
    (output_folder / "document.json").write_text(
        json.dumps(
            document.export_to_dict(),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    page_text: dict[int, list[str]] = defaultdict(list)
    for item in document.texts:
        page_number = item_page_number(item)
        text = str(getattr(item, "text", "") or "").strip()
        if page_number is not None and text:
            page_text[page_number].append(text)

    table_counters: dict[int, int] = defaultdict(int)
    tables_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for global_index, table in enumerate(document.tables, start=1):
        page_number = item_page_number(table) or 1
        table_counters[page_number] += 1
        page_table_number = table_counters[page_number]
        csv_path = tables_folder / (
            f"page_{page_number:03d}_table_{page_table_number:02d}.csv"
        )
        table.export_to_dataframe().to_csv(csv_path, index=False)
        tables_by_page[page_number].append({
            "global_table_number": global_index,
            "page_table_number": page_table_number,
            "csv_file": str(csv_path),
        })

    picture_counters: dict[int, int] = defaultdict(int)
    pictures_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    chart_tasks: list[dict[str, Any]] = []

    for global_index, picture in enumerate(document.pictures, start=1):
        page_number = item_page_number(picture) or 1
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
            chart_tasks.append({
                "page_number": page_number,
                "picture_number": page_picture_number,
                "classification": classification["top_class"],
                "classification_confidence": classification["top_confidence"],
                "image": str(image_path),
                "output_folder": str(chart_output_folder),
            })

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
        form_score = form_candidate_score(text)
        is_form_candidate = bool(widgets) or form_score >= 3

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

        pages.append({
            "page_number": page_number,
            "is_scanned_candidate": is_scanned,
            "native_text_characters": inspection_page.get(
                "native_text_characters", 0
            ),
            "docling_text_file": str(page_text_path),
            "widget_count": len(widgets),
            "widgets": widgets,
            "form_candidate": is_form_candidate,
            "form_candidate_score": form_score,
            "tables": tables,
            "pictures": pictures,
            "routes": routes,
        })

    manifest = {
        "pipeline_version": "mvp-1",
        "source_pdf": str(pdf_path),
        "output_folder": str(output_folder),
        "document_is_scanned_candidate": document_is_scanned,
        "docling_runtime_seconds": round(runtime_seconds, 4),
        "page_count": document.num_pages(),
        "table_count": len(document.tables),
        "picture_count": len(document.pictures),
        "chart_task_count": len(chart_tasks),
        "widget_count": len(inspection.get("widgets", [])),
        "pages": pages,
    }

    (output_folder / "routing_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    chart_tasks_path = output_folder / "chart_tasks.jsonl"
    with chart_tasks_path.open("w", encoding="utf-8") as file:
        for task in chart_tasks:
            file.write(json.dumps(task, ensure_ascii=False) + "\n")

    print("Docling unified processing completed.")
    print(f"Pages: {document.num_pages()}")
    print(f"Tables: {len(document.tables)}")
    print(f"Pictures: {len(document.pictures)}")
    print(f"Charts queued for Granite: {len(chart_tasks)}")
    print(f"Output folder: {output_folder}")


if __name__ == "__main__":
    main()
