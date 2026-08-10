from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableStructureOptions,
    TesseractCliOcrOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test Docling on one scanned table PDF."
    )
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--reference-csv", type=Path, default=None)
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["eng", "fra"],
    )
    return parser.parse_args()


def normalize_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).strip().split())


def compare_tables(
    extracted_dataframe: pd.DataFrame,
    reference_csv: Path,
) -> dict:
    reference_dataframe = pd.read_csv(
        reference_csv,
        dtype=str,
        keep_default_na=False,
    )

    extracted = extracted_dataframe.fillna("").astype(str)
    reference = reference_dataframe.fillna("").astype(str)

    result = {
        "reference_csv": str(reference_csv),
        "same_shape": extracted.shape == reference.shape,
        "extracted_rows": int(extracted.shape[0]),
        "extracted_columns": int(extracted.shape[1]),
        "reference_rows": int(reference.shape[0]),
        "reference_columns": int(reference.shape[1]),
        "total_reference_cells": int(reference.size),
        "exact_cell_matches": 0,
        "cell_exact_match_rate": 0.0,
        "mismatches": [],
    }

    if extracted.shape != reference.shape:
        return result

    matches = 0
    mismatches = []

    for row_index in range(reference.shape[0]):
        for column_index in range(reference.shape[1]):
            expected = normalize_cell(
                reference.iat[row_index, column_index]
            )
            actual = normalize_cell(
                extracted.iat[row_index, column_index]
            )

            if actual == expected:
                matches += 1
            else:
                mismatches.append(
                    {
                        "row": row_index + 1,
                        "column": column_index + 1,
                        "expected": expected,
                        "actual": actual,
                    }
                )

    total_cells = int(reference.size)

    result["exact_cell_matches"] = matches
    result["cell_exact_match_rate"] = round(
        matches / total_cells if total_cells else 1.0,
        4,
    )
    result["mismatches"] = mismatches

    return result


def main() -> None:
    args = parse_arguments()

    pdf_path = args.pdf.expanduser().resolve()
    output_folder = args.output_folder.expanduser().resolve()
    reference_csv = (
        args.reference_csv.expanduser().resolve()
        if args.reference_csv is not None
        else None
    )

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if reference_csv is not None and not reference_csv.is_file():
        raise FileNotFoundError(
            f"Reference CSV not found: {reference_csv}"
        )

    artifacts_path_value = os.environ.get(
        "DOCLING_ARTIFACTS_PATH"
    )

    if not artifacts_path_value:
        raise RuntimeError(
            "DOCLING_ARTIFACTS_PATH is not set."
        )

    artifacts_path = Path(artifacts_path_value)
    output_folder.mkdir(parents=True, exist_ok=True)

    print(f"Input PDF: {pdf_path.name}")
    print(f"Docling models: {artifacts_path}")
    print("OCR: enabled")
    print("OCR engine: Tesseract CLI")
    print(f"OCR languages: {'+'.join(args.languages)}")
    print("OCR mode: full page")
    print("Table structure: enabled")

    ocr_options = TesseractCliOcrOptions(
        lang=args.languages,
        force_full_page_ocr=True,
    )

    pipeline_options = PdfPipelineOptions(
        artifacts_path=artifacts_path,
        do_ocr=True,
        do_table_structure=True,
        ocr_options=ocr_options,
        table_structure_options=TableStructureOptions(
            do_cell_matching=True
        ),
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

    table_summaries = []

    for table_number, table in enumerate(
        document.tables,
        start=1,
    ):
        dataframe = table.export_to_dataframe(doc=document)

        table_path = (
            output_folder / f"table_{table_number}.csv"
        )

        dataframe.to_csv(table_path, index=False)

        table_summary = {
            "table_number": table_number,
            "rows": int(dataframe.shape[0]),
            "columns": int(dataframe.shape[1]),
            "non_empty_cells": int(
                dataframe.notna().sum().sum()
            ),
            "csv_file": table_path.name,
        }

        if table_number == 1 and reference_csv is not None:
            table_summary["reference_comparison"] = (
                compare_tables(
                    extracted_dataframe=dataframe,
                    reference_csv=reference_csv,
                )
            )

        table_summaries.append(table_summary)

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
            "ocr_enabled": True,
            "ocr_engine": "tesseract_cli",
            "ocr_languages": args.languages,
            "ocr_mode": "full_page",
            "table_structure_enabled": True,
            "cell_matching_enabled": True,
            "artifacts_path": str(artifacts_path),
        },
    }

    (output_folder / "summary.json").write_text(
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

    if table_summaries and "reference_comparison" in table_summaries[0]:
        comparison = table_summaries[0][
            "reference_comparison"
        ]

        print(
            "Cell exact-match rate: "
            f"{comparison['cell_exact_match_rate']:.2%}"
        )
        print(
            f"Cell mismatches: "
            f"{len(comparison['mismatches'])}"
        )

    print(f"Output folder: {output_folder}")


if __name__ == "__main__":
    main()
