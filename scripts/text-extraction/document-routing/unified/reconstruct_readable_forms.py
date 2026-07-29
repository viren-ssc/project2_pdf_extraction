"""
Create a consistent readable-text representation from structured form JSON.

This preserves:
1. Raw Docling text
2. Structured form JSON
3. A normalized readable form for RAG and human review
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True)
    return parser.parse_args()


def get_display_label(
    schema_field: dict[str, Any],
    result_field: dict[str, Any] | None,
) -> str:
    explicit_label = str(
        schema_field.get("display_label") or ""
    ).strip()

    if explicit_label:
        return explicit_label

    if result_field:
        widget_label = str(
            result_field.get("field_label") or ""
        ).strip()

        if widget_label:
            return widget_label

    labels = schema_field.get("labels", [])

    if labels:
        return str(labels[0])

    return schema_field["name"].replace("_", " ").title()


def render_readable_form(
    schema: dict[str, Any],
    result_fields: dict[str, dict[str, Any]],
) -> str:
    lines: list[str] = []

    title = str(schema.get("title") or "").strip()

    if title:
        lines.extend([title, ""])

    current_section: str | None = None

    for schema_field in schema.get("fields", []):
        field_name = schema_field["name"]
        field_type = schema_field.get("type", "text")
        section = str(
            schema_field.get("section") or ""
        ).strip()

        result_field = result_fields.get(field_name)
        label = get_display_label(
            schema_field,
            result_field,
        )

        value = (
            result_field.get("value")
            if result_field
            else None
        )

        if section and section != current_section:
            if lines and lines[-1] != "":
                lines.append("")

            lines.append(section)
            current_section = section

        if field_type == "checkbox":
            if value is True:
                marker = "[x]"
            elif value is False:
                marker = "[ ]"
            else:
                marker = "[?]"

            lines.append(f"{marker} {label}")
            continue

        rendered_value = (
            str(value).strip()
            if value is not None
            else "[Not extracted]"
        )

        if schema_field.get("multiline", False):
            lines.extend(
                [
                    f"{label}:",
                    rendered_value,
                ]
            )
        else:
            lines.append(
                f"{label}: {rendered_value}"
            )

    while lines and lines[-1] == "":
        lines.pop()

    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()

    output_folder = (
        args.output_folder.expanduser().resolve()
    )
    schema_path = args.schema.expanduser().resolve()

    structured_path = (
        output_folder
        / "forms"
        / "structured_forms.json"
    )
    manifest_path = (
        output_folder
        / "routing_manifest.json"
    )

    for required_path in (
        structured_path,
        schema_path,
        manifest_path,
    ):
        if not required_path.is_file():
            raise FileNotFoundError(
                f"Required file not found: "
                f"{required_path}"
            )

    structured_forms = json.loads(
        structured_path.read_text(
            encoding="utf-8"
        )
    )
    schema = json.loads(
        schema_path.read_text(
            encoding="utf-8"
        )
    )
    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    page_lookup = {
        int(page["page_number"]): page
        for page in manifest.get("pages", [])
    }

    forms = structured_forms.get("forms", [])

    for form in forms:
        page_number = int(form["page_number"])

        readable_text = render_readable_form(
            schema,
            form.get("fields", {}),
        )

        readable_path = (
            output_folder
            / "forms"
            / (
                f"page_{page_number:03d}"
                "_form_readable.txt"
            )
        )

        readable_path.write_text(
            readable_text,
            encoding="utf-8",
        )

        form["readable_text"] = (
            readable_text.rstrip("\n")
        )
        form["readable_text_file"] = str(
            readable_path
        )

        page_form_path = (
            output_folder
            / "forms"
            / f"page_{page_number:03d}_form.json"
        )

        page_form_path.write_text(
            json.dumps(
                form,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        page = page_lookup.get(page_number)

        if page is not None:
            page.setdefault(
                "form_result",
                {},
            )
            page["form_result"][
                "readable_text_file"
            ] = str(readable_path)

    structured_path.write_text(
        json.dumps(
            structured_forms,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("Readable form reconstruction completed.")
    print(f"Readable form pages: {len(forms)}")


if __name__ == "__main__":
    main()
