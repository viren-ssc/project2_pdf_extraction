"""
Compare Docling's standard pipeline on a digital chart and its scanned copy.

This test checks:
- Whether Docling detects a picture/chart region
- Whether the picture classifier labels it as a chart
- Whether visible chart text and numerical values are recovered
- Whether digital and scanned versions behave differently
- Runtime for each version

This test does NOT enable chart extraction or a vision-language model.
It only evaluates Docling layout, picture classification, and OCR.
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


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Docling on digital and scanned chart PDFs."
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
    """Normalize Unicode, case, punctuation, and whitespace."""

    text = unicodedata.normalize("NFKC", str(value))
    text = text.replace("–", "-").replace("—", "-").lower()

    return " ".join(text.split())


def compact_text(value: Any) -> str:
    """Remove punctuation and spacing for relaxed matching."""

    return re.sub(
        r"[^a-z0-9]+",
        "",
        normalize_text(value),
    )


def serialize_value(value: Any) -> Any:
    """Convert Docling/Pydantic objects into JSON-compatible values."""

    if value is None:
        return None

    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json")
        except TypeError:
            return value.model_dump()

    if hasattr(value, "dict"):
        return value.dict()

    if isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, (list, tuple)):
        return [serialize_value(item) for item in value]

    if isinstance(value, dict):
        return {
            str(key): serialize_value(item)
            for key, item in value.items()
        }

    return str(value)


def load_chart_ground_truth(
    ground_truth_path: Path,
    pdf_name: str,
) -> dict[str, Any]:
    """Load the expected chart object for one PDF."""

    data = json.loads(
        ground_truth_path.read_text(encoding="utf-8")
    )

    document_entry = data.get(pdf_name)

    if not isinstance(document_entry, dict):
        raise KeyError(
            f"No ground-truth entry found for {pdf_name}"
        )

    chart = document_entry.get("chart")

    if not isinstance(chart, dict):
        raise ValueError(
            f"No chart object found for {pdf_name}"
        )

    return chart


def expected_chart_items(
    chart: dict[str, Any],
) -> dict[str, str]:
    """Flatten visible chart information into named test items."""

    items: dict[str, str] = {
        "title": str(chart.get("title", "")),
        "x_axis": str(chart.get("x_axis", "")),
        "y_axis": str(chart.get("y_axis", "")),
    }

    series = chart.get("series", {})

    if isinstance(series, dict):
        for series_name, values in series.items():
            items[f"series_{series_name}"] = str(series_name)

            if isinstance(values, dict):
                for category, value in values.items():
                    items.setdefault(
                        f"category_{category}",
                        str(category),
                    )
                    items[
                        f"value_{series_name}_{category}"
                    ] = str(value)

    return {
        name: value
        for name, value in items.items()
        if value
    }


def evaluate_text_coverage(
    markdown_text: str,
    expected_items: dict[str, str],
) -> dict[str, Any]:
    """Measure how many expected labels and values appear in Markdown."""

    markdown_compact = compact_text(markdown_text)
    item_results = {}

    for item_name, expected_value in expected_items.items():
        expected_compact = compact_text(expected_value)
        found = (
            bool(expected_compact)
            and expected_compact in markdown_compact
        )

        item_results[item_name] = {
            "expected": expected_value,
            "found": found,
        }

    total_items = len(item_results)
    items_found = sum(
        result["found"]
        for result in item_results.values()
    )

    return {
        "total_expected_items": total_items,
        "items_found": items_found,
        "coverage_rate": round(
            items_found / total_items
            if total_items
            else 1.0,
            4,
        ),
        "missing_items": [
            name
            for name, result in item_results.items()
            if not result["found"]
        ],
        "item_results": item_results,
    }


def picture_summary(
    picture: Any,
    picture_number: int,
) -> dict[str, Any]:
    """Create a compact summary for one Docling PictureItem."""

    annotations = serialize_value(
        getattr(picture, "annotations", [])
    )

    annotation_text = normalize_text(
        json.dumps(
            annotations,
            ensure_ascii=False,
            default=str,
        )
    )

    classification_mentions_chart = any(
        keyword in annotation_text
        for keyword in (
            "chart",
            "bar_chart",
            "bar chart",
            "plot",
            "graph",
        )
    )

    provenance = serialize_value(
        getattr(picture, "prov", [])
    )

    return {
        "picture_number": picture_number,
        "classification_mentions_chart": (
            classification_mentions_chart
        ),
        "annotations": annotations,
        "provenance": provenance,
    }


def save_picture_images(
    document: Any,
    output_folder: Path,
) -> list[str]:
    """Save detected picture crops for later Granite/Qwen testing."""

    saved_files = []

    for picture_number, picture in enumerate(
        document.pictures,
        start=1,
    ):
        try:
            image = picture.get_image(document)

            if image is None:
                continue

            image_path = (
                output_folder
                / f"picture_{picture_number}.png"
            )

            image.save(image_path)
            saved_files.append(image_path.name)

        except Exception as error:
            saved_files.append(
                f"picture_{picture_number}_not_saved: {error}"
            )

    return saved_files


def convert_chart(
    pdf_path: Path,
    output_folder: Path,
    artifacts_path: Path,
    chart_ground_truth: dict[str, Any],
    use_ocr: bool,
    languages: list[str],
) -> dict[str, Any]:
    """Convert one chart PDF and evaluate basic chart detection."""

    output_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    common_options = {
        "artifacts_path": artifacts_path,
        "do_table_structure": False,
        "do_picture_classification": True,
        "generate_page_images": True,
        "generate_picture_images": True,
        "images_scale": 2.0,
        # Semantic chart extraction and VLM descriptions are
        # deliberately disabled for this baseline test.
        "do_chart_extraction": False,
        "do_picture_description": False,
    }

    if use_ocr:
        pipeline_options = PdfPipelineOptions(
            **common_options,
            do_ocr=True,
            ocr_options=TesseractCliOcrOptions(
                lang=languages,
                force_full_page_ocr=True,
            ),
        )
    else:
        pipeline_options = PdfPipelineOptions(
            **common_options,
            do_ocr=False,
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

    pictures = [
        picture_summary(
            picture=picture,
            picture_number=picture_number,
        )
        for picture_number, picture in enumerate(
            document.pictures,
            start=1,
        )
    ]

    saved_picture_files = save_picture_images(
        document=document,
        output_folder=output_folder,
    )

    expected_items = expected_chart_items(
        chart_ground_truth
    )

    text_evaluation = evaluate_text_coverage(
        markdown_text=markdown_text,
        expected_items=expected_items,
    )

    chart_classification_found = any(
        picture["classification_mentions_chart"]
        for picture in pictures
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
        "runtime_seconds": round(
            runtime_seconds,
            4,
        ),
        "pages": document.num_pages(),
        "text_items": len(document.texts),
        "tables_detected": len(document.tables),
        "pictures_detected": len(document.pictures),
        "chart_classification_found": (
            chart_classification_found
        ),
        "picture_images": saved_picture_files,
        "pictures": pictures,
        "text_evaluation": text_evaluation,
        "semantic_chart_extraction_enabled": False,
        "semantic_summary_generated": False,
        "settings": {
            "picture_classification_enabled": True,
            "picture_description_enabled": False,
            "chart_extraction_enabled": False,
            "table_structure_enabled": False,
            "images_scale": 2.0,
        },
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


def print_result(
    label: str,
    result: dict[str, Any],
) -> None:
    """Print a short console summary."""

    text_evaluation = result["text_evaluation"]

    print()
    print(label)
    print(
        f"  Runtime: "
        f"{result['runtime_seconds']:.2f} seconds"
    )
    print(
        f"  Pictures detected: "
        f"{result['pictures_detected']}"
    )
    print(
        "  Classified as chart: "
        f"{result['chart_classification_found']}"
    )
    print(
        "  Expected chart text/value coverage: "
        f"{text_evaluation['coverage_rate']:.2%}"
    )
    print(
        "  Missing items: "
        + (
            ", ".join(text_evaluation["missing_items"])
            if text_evaluation["missing_items"]
            else "none"
        )
    )
    print(
        "  Semantic summary generated: "
        f"{result['semantic_summary_generated']}"
    )


def main() -> None:
    args = parse_arguments()

    digital_pdf = (
        args.digital_pdf.expanduser().resolve()
    )
    scanned_pdf = (
        args.scanned_pdf.expanduser().resolve()
    )
    ground_truth_path = (
        args.ground_truth_json
        .expanduser()
        .resolve()
    )
    output_root = (
        args.output_root.expanduser().resolve()
    )

    for required_path in (
        digital_pdf,
        scanned_pdf,
        ground_truth_path,
    ):
        if not required_path.is_file():
            raise FileNotFoundError(
                f"File not found: {required_path}"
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

    digital_ground_truth = load_chart_ground_truth(
        ground_truth_path=ground_truth_path,
        pdf_name=digital_pdf.name,
    )

    scanned_ground_truth = load_chart_ground_truth(
        ground_truth_path=ground_truth_path,
        pdf_name=scanned_pdf.name,
    )

    print("Docling chart baseline comparison")
    print(f"Models: {artifacts_path}")
    print("Picture classification: enabled")
    print("Chart extraction/VLM: disabled")

    digital_result = convert_chart(
        pdf_path=digital_pdf,
        output_folder=output_root / "digital",
        artifacts_path=artifacts_path,
        chart_ground_truth=digital_ground_truth,
        use_ocr=False,
        languages=args.languages,
    )

    scanned_result = convert_chart(
        pdf_path=scanned_pdf,
        output_folder=output_root / "scanned",
        artifacts_path=artifacts_path,
        chart_ground_truth=scanned_ground_truth,
        use_ocr=True,
        languages=args.languages,
    )

    comparison = {
        "purpose": (
            "Docling-only chart detection and text-recovery "
            "baseline before testing a VLM."
        ),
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
        "Digital chart",
        digital_result,
    )

    print_result(
        "Scanned chart",
        scanned_result,
    )

    print()
    print(f"Output folder: {output_root}")


if __name__ == "__main__":
    main()
