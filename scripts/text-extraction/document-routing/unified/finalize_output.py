"""
Stage 3: merge CPU extraction, structured forms, and Granite chart results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-folder",
        type=Path,
        required=True,
    )
    return parser.parse_args()


def read_optional(path: Path) -> str | None:
    if not path.is_file():
        return None

    return path.read_text(
        encoding="utf-8"
    ).strip()


def strip_markdown_code_fence(
    text: str | None,
) -> str | None:
    if text is None:
        return None

    lines = text.strip().splitlines()

    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]

    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]

    return "\n".join(lines).strip()


def read_chart_data(
    chart_folder: Path,
) -> str | None:
    csv_path = chart_folder / "chart_data.csv"

    if csv_path.is_file():
        return strip_markdown_code_fence(
            read_optional(csv_path)
        )

    return strip_markdown_code_fence(
        read_optional(
            chart_folder / "chart_data.txt"
        )
    )


def main() -> None:
    args = parse_args()

    output_folder = (
        args.output_folder.expanduser().resolve()
    )
    manifest_path = (
        output_folder / "routing_manifest.json"
    )

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Routing manifest not found: "
            f"{manifest_path}"
        )

    manifest: dict[str, Any] = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    completed_charts = 0

    for page in manifest["pages"]:
        for picture in page["pictures"]:
            chart_folder_value = picture.get(
                "granite_output_folder"
            )

            if not chart_folder_value:
                continue

            chart_folder = Path(
                chart_folder_value
            )
            metadata_path = (
                chart_folder
                / "granite_metadata.json"
            )

            granite_result = {
                "status": "missing",
                "chart_data": read_chart_data(
                    chart_folder
                ),
                "chart_summary": read_optional(
                    chart_folder
                    / "chart_summary.txt"
                ),
                "metadata": (
                    json.loads(
                        metadata_path.read_text(
                            encoding="utf-8"
                        )
                    )
                    if metadata_path.is_file()
                    else None
                ),
            }

            if granite_result["metadata"]:
                granite_result["status"] = (
                    "success"
                )
                completed_charts += 1

                page["routes"] = [
                    (
                        "granite_chart_complete"
                        if route
                        == "granite_chart_pending"
                        else route
                    )
                    for route in page["routes"]
                ]

            picture["granite_result"] = (
                granite_result
            )

    structured_forms_path = (
        output_folder
        / "forms"
        / "structured_forms.json"
    )

    if structured_forms_path.is_file():
        structured_forms = json.loads(
            structured_forms_path.read_text(
                encoding="utf-8"
            )
        )
    else:
        structured_forms = {
            "form_page_count": 0,
            "forms": [],
        }

    forms = structured_forms.get(
        "forms",
        [],
    )

    successful_forms = sum(
        form.get("status") == "success"
        for form in forms
    )

    forms_complete = all(
        form.get("status") == "success"
        for form in forms
    )

    document_result = {
        **manifest,
        "completed_chart_count": completed_charts,
        "structured_forms": structured_forms,
        "pipeline_complete": (
            completed_charts
            == manifest["chart_task_count"]
            and forms_complete
        ),
    }

    (
        output_folder / "document_result.json"
    ).write_text(
        json.dumps(
            document_result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    markdown_parts = [
        "# Unified PDF Extraction Result",
        "",
        f"**Source:** `{manifest['source_pdf']}`",
        "",
        "## Extracted document",
        "",
        read_optional(
            output_folder / "document.md"
        )
        or "",
    ]

    if structured_forms.get("forms"):
        markdown_parts.extend(
            [
                "",
                "## Structured forms",
                "",
            ]
        )

        for form in structured_forms["forms"]:
            markdown_parts.extend(
                [
                    (
                        f"### Page "
                        f"{form['page_number']} form"
                    ),
                    "",
                    (
                        f"**Method:** "
                        f"`{form['method']}`"
                    ),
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

    table_files = sorted(
        (output_folder / "tables").glob(
            "*.csv"
        )
    )

    if table_files:
        markdown_parts.extend(
            [
                "",
                "## Extracted tables",
                "",
            ]
        )

        for table_file in table_files:
            markdown_parts.extend(
                [
                    f"### {table_file.stem}",
                    "",
                    "```csv",
                    table_file.read_text(
                        encoding="utf-8"
                    ).strip(),
                    "```",
                    "",
                ]
            )

    chart_sections = []

    for page in document_result["pages"]:
        for picture in page["pictures"]:
            granite = picture.get(
                "granite_result"
            )

            if (
                not granite
                or granite["status"]
                != "success"
            ):
                continue

            chart_sections.extend(
                [
                    (
                        f"### Page "
                        f"{page['page_number']} chart"
                    ),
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
            [
                "",
                "## Granite chart results",
                "",
                *chart_sections,
            ]
        )

    (
        output_folder / "combined_result.md"
    ).write_text(
        "\n".join(markdown_parts).strip()
        + "\n",
        encoding="utf-8",
    )

    extracted_form_fields = sum(
        len(form.get("fields", {}))
        for form in forms
    )

    summary = {
        "source_pdf": manifest["source_pdf"],
        "pages": manifest["page_count"],
        "tables": manifest["table_count"],
        "pictures": manifest["picture_count"],
        "charts_detected": manifest[
            "chart_task_count"
        ],
        "charts_completed": completed_charts,
        "form_pages_structured": len(forms),
        "form_pages_successful": successful_forms,
        "form_pages_partial": (
            len(forms) - successful_forms
        ),
        "form_fields_extracted": (
            extracted_form_fields
        ),
        "native_widgets": manifest[
            "widget_count"
        ],
        "document_is_scanned_candidate": (
            manifest[
                "document_is_scanned_candidate"
            ]
        ),
        "docling_runtime_seconds": manifest[
            "docling_runtime_seconds"
        ],
        "pipeline_complete": document_result[
            "pipeline_complete"
        ],
    }

    (
        output_folder / "run_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("Unified output finalized.")
    print(json.dumps(summary, indent=2))
    print(f"Output folder: {output_folder}")


if __name__ == "__main__":
    main()
