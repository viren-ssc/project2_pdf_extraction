"""
Run Docling on one digital PDF and inspect its basic parsing results.

This first test checks:

- Whether Docling successfully converts the PDF
- How many text, table, picture, and key-value items it finds
- Whether the table structure can be exported to CSV
- How long conversion takes

OCR is disabled because this test uses a digital PDF.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test basic Docling parsing on one digital PDF."
    )

    parser.add_argument(
        "--pdf",
        type=Path,
        required=True,
        help="Path to the digital PDF.",
    )

    parser.add_argument(
        "--output-folder",
        type=Path,
        required=True,
        help="Folder where the results will be saved.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    pdf_path = args.pdf.expanduser().resolve()
    output_folder = args.output_folder.expanduser().resolve()

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    output_folder.mkdir(parents=True, exist_ok=True)

    artifacts_path_value = os.environ.get("DOCLING_ARTIFACTS_PATH")

    if not artifacts_path_value:
        raise RuntimeError(
            "DOCLING_ARTIFACTS_PATH is not set. "
            "Run: source $HOME/shared_cache_env.sh"
        )

    artifacts_path = Path(artifacts_path_value)

    print(f"Input PDF: {pdf_path.name}")
    print(f"Docling models: {artifacts_path}")
    print("OCR: disabled")
    print("Table structure: enabled")

    # Digital PDF test:
    # - use native PDF text
    # - detect document layout
    # - reconstruct table rows and columns
    pipeline_options = PdfPipelineOptions(
        artifacts_path=artifacts_path,
        do_ocr=False,
        do_table_structure=True,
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

    # -----------------------------------------------------
    # Export complete document
    # -----------------------------------------------------

    markdown_text = document.export_to_markdown()

    markdown_path = output_folder / "document.md"
    markdown_path.write_text(
        markdown_text,
        encoding="utf-8",
    )

    document_json_path = output_folder / "document.json"
    document_json_path.write_text(
        json.dumps(
            document.export_to_dict(),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------
    # Export detected tables
    # -----------------------------------------------------

    table_summaries = []

    for table_number, table in enumerate(
        document.tables,
        start=1,
    ):
        dataframe = table.export_to_dataframe(
            doc=document
        )

        table_path = (
            output_folder /
            f"table_{table_number}.csv"
        )

        dataframe.to_csv(
            table_path,
            index=False,
        )

        non_empty_cells = int(
            dataframe.notna().sum().sum()
        )

        table_summaries.append(
            {
                "table_number": table_number,
                "rows": int(dataframe.shape[0]),
                "columns": int(dataframe.shape[1]),
                "non_empty_cells": non_empty_cells,
                "csv_file": table_path.name,
            }
        )

    # -----------------------------------------------------
    # Save compact measurements
    # -----------------------------------------------------

    summary = {
        "pdf_name": pdf_path.name,
        "status": "success",
        "runtime_seconds": round(runtime_seconds, 4),
        "pages": document.num_pages(),
        "text_items": len(document.texts),
        "tables_detected": len(document.tables),
        "pictures_detected": len(document.pictures),
        "key_value_items": len(document.key_value_items),
        "markdown_characters": len(markdown_text),
        "tables": table_summaries,
        "settings": {
            "ocr_enabled": False,
            "table_structure_enabled": True,
            "artifacts_path": str(artifacts_path),
        },
    }

    summary_path = output_folder / "summary.json"
    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("Conversion completed.")
    print(f"Runtime: {runtime_seconds:.2f} seconds")
    print(f"Pages: {summary['pages']}")
    print(f"Text items: {summary['text_items']}")
    print(f"Tables detected: {summary['tables_detected']}")
    print(f"Pictures detected: {summary['pictures_detected']}")
    print(f"Output folder: {output_folder}")


if __name__ == "__main__":
    main()
