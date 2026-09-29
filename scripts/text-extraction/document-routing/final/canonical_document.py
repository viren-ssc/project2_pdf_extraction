"""Build the Stage 1 canonical document representation from final artifacts."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

from page_checkpoints import sha256_file


SCHEMA_VERSION = "canonical-document-1.0"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
PDF_FIELD_IS_PASSWORD = 1 << 13
TABLE_QUALITY_SCHEMA_VERSION = "table-quality-1.0"


def _table_cell_text(cell: dict[str, Any]) -> str:
    """Return cell text on one line without changing Unicode characters."""

    return " ".join(str(cell.get("text") or "").split())


def _table_size(
    table: dict[str, Any],
    cells: list[dict[str, Any]],
) -> tuple[int, int]:
    """Return declared table dimensions, extended for valid cell positions."""

    row_count = int(table.get("row_count", 0) or 0)
    column_count = int(table.get("column_count", 0) or 0)
    for cell in cells:
        row_count = max(row_count, int(cell.get("row_end", 0) or 0))
        column_count = max(
            column_count, int(cell.get("column_end", 0) or 0)
        )
    return row_count, column_count


def _table_column_labels(
    cells: list[dict[str, Any]],
    column_count: int,
    row_header_columns: set[int],
) -> tuple[list[str], bool]:
    """Build ordered header paths and disambiguate duplicate paths."""

    header_cells = [
        cell
        for cell in cells
        if cell.get("is_column_header") and _table_cell_text(cell)
    ]
    header_cells.sort(key=lambda cell: (
        int(cell.get("row_start", 0) or 0),
        int(cell.get("column_start", 0) or 0),
        int(cell.get("row_end", 0) or 0),
        int(cell.get("column_end", 0) or 0),
    ))

    labels = []
    for column in range(column_count):
        path = [
            _table_cell_text(cell)
            for cell in header_cells
            if int(cell.get("column_start", 0) or 0)
            <= column
            < int(cell.get("column_end", 0) or 0)
        ]
        labels.append(" > ".join(path) if path else f"Column {column + 1}")

    counts: dict[str, int] = {}
    for column, label in enumerate(labels):
        if column in row_header_columns:
            continue
        counts[label] = counts.get(label, 0) + 1
    labels = [
        f"{label} [column {column + 1}]"
        if counts.get(label, 0) > 1
        else label
        for column, label in enumerate(labels)
    ]
    return labels, bool(header_cells)


def _table_value_label(
    cell: dict[str, Any],
    column_labels: list[str],
) -> str:
    """Return the positional label for a possibly column-spanning value."""

    column_start = max(int(cell.get("column_start", 0) or 0), 0)
    column_end = max(
        int(cell.get("column_end", column_start + 1) or 0),
        column_start + 1,
    )
    labels = []
    for label in column_labels[column_start:column_end]:
        if label not in labels:
            labels.append(label)
    return " / ".join(labels) or f"Column {column_start + 1}"


def serialize_canonical_table(table: dict[str, Any]) -> str:
    """Serialize a canonical table as deterministic header-value text.

    Empty value cells are omitted. Their positions still remain authoritative,
    so later non-empty cells keep their own column labels and never shift.
    """

    cells = [
        cell for cell in (table.get("cells") or []) if isinstance(cell, dict)
    ]
    cells.sort(key=lambda cell: (
        int(cell.get("row_start", 0) or 0),
        int(cell.get("column_start", 0) or 0),
        int(cell.get("row_end", 0) or 0),
        int(cell.get("column_end", 0) or 0),
    ))
    row_count, column_count = _table_size(table, cells)
    row_header_columns = {
        column
        for cell in cells
        if cell.get("is_row_header")
        and not cell.get("is_column_header")
        and not cell.get("is_row_section")
        for column in range(
            int(cell.get("column_start", 0) or 0),
            int(cell.get("column_end", 0) or 0),
        )
    }
    column_labels, has_headers = _table_column_labels(
        cells, column_count, row_header_columns
    )

    lines = ["Table"]
    displayed_columns = [
        label
        for column, label in enumerate(column_labels)
        if column not in row_header_columns
    ]
    if has_headers and displayed_columns:
        lines.extend(["", "Columns:", " | ".join(displayed_columns)])

    header_rows = {
        row
        for cell in cells
        if cell.get("is_column_header")
        for row in range(
            int(cell.get("row_start", 0) or 0),
            int(cell.get("row_end", 0) or 0),
        )
    }
    sections_by_row: dict[int, list[str]] = {}
    values_by_row: dict[int, list[dict[str, Any]]] = {}
    row_headers = [
        cell
        for cell in cells
        if cell.get("is_row_header")
        and not cell.get("is_column_header")
        and not cell.get("is_row_section")
        and _table_cell_text(cell)
    ]
    for cell in cells:
        row_start = int(cell.get("row_start", 0) or 0)
        text = _table_cell_text(cell)
        if cell.get("is_row_section") and not cell.get("is_column_header"):
            if text:
                sections_by_row.setdefault(row_start, []).append(text)
        elif not any((
            cell.get("is_column_header"),
            cell.get("is_row_header"),
            cell.get("is_row_section"),
        )):
            values_by_row.setdefault(row_start, []).append(cell)

    rendered_row_number = 0
    for row in range(row_count):
        if row in header_rows:
            continue
        section_text = " > ".join(sections_by_row.get(row, []))
        if section_text:
            lines.extend(["", f"Section: {section_text}"])
            continue

        identity = [
            _table_cell_text(cell)
            for cell in row_headers
            if int(cell.get("row_start", 0) or 0)
            <= row
            < int(cell.get("row_end", 0) or 0)
        ]
        values = [
            cell
            for cell in values_by_row.get(row, [])
            if _table_cell_text(cell)
        ]
        if not identity and not values:
            continue

        rendered_row_number += 1
        heading = (
            f"Row: {' > '.join(identity)}"
            if identity
            else f"Row {rendered_row_number}:"
        )
        lines.extend(["", heading])
        for cell in values:
            lines.append(
                f"{_table_value_label(cell, column_labels)}: "
                f"{_table_cell_text(cell)}"
            )

    return "\n".join(lines)


def evaluate_table_quality(table: dict[str, Any]) -> dict[str, Any]:
    """Return deterministic structural quality signals for a canonical table.

    The validator deliberately uses only canonical structure. It does not try
    to infer whether specialized, scientific, or bilingual cell text is
    semantically plausible.
    """

    def integer(value: Any) -> int | None:
        if isinstance(value, bool):
            return None
        try:
            parsed = int(value)
        except (TypeError, ValueError, OverflowError):
            return None
        try:
            return parsed if float(value) == parsed else None
        except (TypeError, ValueError, OverflowError):
            return None

    def ratio(numerator: int, denominator: int) -> float:
        return round(numerator / denominator, 6) if denominator else 0.0

    row_count_value = integer(table.get("row_count"))
    column_count_value = integer(table.get("column_count"))
    row_count = row_count_value if row_count_value is not None else 0
    column_count = (
        column_count_value if column_count_value is not None else 0
    )
    dimensions_valid = row_count > 0 and column_count > 0

    source_cells = table.get("cells") or []
    if not isinstance(source_cells, list):
        source_cells = []
    valid_cells: list[tuple[dict[str, Any], tuple[int, int, int, int]]] = []
    invalid_coordinate_cell_count = 0
    invalid_span_cell_count = 0

    for source_cell in source_cells:
        if not isinstance(source_cell, dict):
            invalid_coordinate_cell_count += 1
            continue
        row_start = integer(source_cell.get("row_start"))
        row_end = integer(source_cell.get("row_end"))
        column_start = integer(source_cell.get("column_start"))
        column_end = integer(source_cell.get("column_end"))
        row_span = integer(source_cell.get("row_span"))
        column_span = integer(source_cell.get("column_span"))

        coordinates_present = all(
            value is not None
            for value in (row_start, row_end, column_start, column_end)
        )
        coordinates_valid = bool(
            coordinates_present
            and row_start is not None
            and row_end is not None
            and column_start is not None
            and column_end is not None
            and row_start >= 0
            and column_start >= 0
            and (not dimensions_valid or row_end <= row_count)
            and (not dimensions_valid or column_end <= column_count)
        )
        spans_valid = bool(
            coordinates_present
            and row_start is not None
            and row_end is not None
            and column_start is not None
            and column_end is not None
            and row_span is not None
            and column_span is not None
            and row_span > 0
            and column_span > 0
            and row_end > row_start
            and column_end > column_start
            and row_span == row_end - row_start
            and column_span == column_end - column_start
        )
        if not coordinates_valid:
            invalid_coordinate_cell_count += 1
        if not spans_valid:
            invalid_span_cell_count += 1
        if dimensions_valid and coordinates_valid and spans_valid:
            valid_cells.append((source_cell, (
                row_start, row_end, column_start, column_end
            )))

    rectangles: dict[tuple[int, int, int, int], int] = {}
    for _, rectangle in valid_cells:
        rectangles[rectangle] = rectangles.get(rectangle, 0) + 1
    duplicate_cell_position_count = sum(
        count - 1 for count in rectangles.values() if count > 1
    )

    overlapping_cell_position_count = 0
    for left_index, (_, left) in enumerate(valid_cells):
        for _, right in valid_cells[left_index + 1:]:
            if left == right:
                continue
            rows_intersect = left[0] < right[1] and right[0] < left[1]
            columns_intersect = left[2] < right[3] and right[2] < left[3]
            if rows_intersect and columns_intersect:
                overlapping_cell_position_count += 1

    row_header_columns: set[int] = set()
    header_rows: set[int] = set()
    section_rows: set[int] = set()
    header_covered_columns: set[int] = set()
    column_header_cell_count = 0
    for cell, (row_start, row_end, column_start, column_end) in valid_cells:
        if cell.get("is_column_header"):
            header_rows.update(range(row_start, row_end))
            if _table_cell_text(cell):
                column_header_cell_count += 1
                header_covered_columns.update(
                    range(column_start, column_end)
                )
        if cell.get("is_row_section"):
            section_rows.update(range(row_start, row_end))
        if (
            cell.get("is_row_header")
            and not cell.get("is_column_header")
            and not cell.get("is_row_section")
        ):
            row_header_columns.update(range(column_start, column_end))

    eligible_columns = set(range(column_count)) - row_header_columns
    covered_eligible_columns = eligible_columns & header_covered_columns
    data_rows = [
        row for row in range(row_count)
        if row not in header_rows and row not in section_rows
    ]
    populated_positions: set[tuple[int, int]] = set()
    for cell, (row_start, row_end, column_start, column_end) in valid_cells:
        if (
            not _table_cell_text(cell)
            or cell.get("is_column_header")
            or cell.get("is_row_section")
        ):
            continue
        for row in range(row_start, row_end):
            if row not in data_rows:
                continue
            for column in range(column_start, column_end):
                populated_positions.add((row, column))

    row_populations = [
        sum((row, column) in populated_positions for column in range(column_count))
        for row in data_rows
    ]
    row_occupancies = [
        ratio(population, column_count) for population in row_populations
    ]
    sorted_occupancies = sorted(row_occupancies)
    if sorted_occupancies:
        midpoint = len(sorted_occupancies) // 2
        if len(sorted_occupancies) % 2:
            median_row_occupancy = sorted_occupancies[midpoint]
        else:
            median_row_occupancy = round(
                (
                    sorted_occupancies[midpoint - 1]
                    + sorted_occupancies[midpoint]
                ) / 2,
                6,
            )
        minimum_row_occupancy = sorted_occupancies[0]
        maximum_row_occupancy = sorted_occupancies[-1]
    else:
        minimum_row_occupancy = 0.0
        median_row_occupancy = 0.0
        maximum_row_occupancy = 0.0

    sparse_row_count = sum(
        population * 2 < column_count for population in row_populations
    )
    empty_data_column_count = sum(
        not any((row, column) in populated_positions for row in data_rows)
        for column in range(column_count)
    )
    expected_data_positions = len(data_rows) * column_count
    populated_data_positions = len(populated_positions)

    reasons = []
    if not dimensions_valid:
        reasons.append("invalid_table_dimensions")
    if invalid_coordinate_cell_count:
        reasons.append("invalid_cell_coordinates")
    if invalid_span_cell_count:
        reasons.append("invalid_cell_span")
    if duplicate_cell_position_count:
        reasons.append("duplicate_cell_position")
    if overlapping_cell_position_count:
        reasons.append("overlapping_cell_position")
    if not populated_data_positions:
        reasons.append("no_data_cells")
    if (
        covered_eligible_columns
        and covered_eligible_columns != eligible_columns
    ):
        reasons.append("partial_column_headers")
    if (
        len(data_rows) >= 3
        and ratio(sparse_row_count, len(data_rows)) >= 0.75
    ):
        reasons.append("high_sparse_row_fraction")

    poor_reasons = {
        "invalid_table_dimensions",
        "invalid_cell_coordinates",
        "invalid_cell_span",
        "duplicate_cell_position",
        "overlapping_cell_position",
        "no_data_cells",
    }
    uncertain_reasons = {
        "partial_column_headers", "high_sparse_row_fraction"
    }
    if poor_reasons.intersection(reasons):
        status = "poor"
    elif uncertain_reasons.intersection(reasons):
        status = "uncertain"
    else:
        status = "accept"

    structural_valid = not any((
        not dimensions_valid,
        invalid_coordinate_cell_count,
        invalid_span_cell_count,
        duplicate_cell_position_count,
        overlapping_cell_position_count,
    ))
    signals = {
        "structural_valid": structural_valid,
        "row_count": row_count,
        "column_count": column_count,
        "cell_count": len(source_cells),
        "valid_cell_count": len(valid_cells),
        "column_header_cell_count": column_header_cell_count,
        "header_eligible_column_count": len(eligible_columns),
        "header_covered_column_count": len(covered_eligible_columns),
        "column_header_coverage": ratio(
            len(covered_eligible_columns), len(eligible_columns)
        ),
        "data_row_count": len(data_rows),
        "expected_data_positions": expected_data_positions,
        "populated_data_positions": populated_data_positions,
        "empty_data_position_ratio": ratio(
            expected_data_positions - populated_data_positions,
            expected_data_positions,
        ),
        "minimum_row_occupancy": minimum_row_occupancy,
        "median_row_occupancy": median_row_occupancy,
        "maximum_row_occupancy": maximum_row_occupancy,
        "sparse_row_count": sparse_row_count,
        "sparse_row_fraction": ratio(sparse_row_count, len(data_rows)),
        "empty_data_column_count": empty_data_column_count,
        "invalid_coordinate_cell_count": invalid_coordinate_cell_count,
        "invalid_span_cell_count": invalid_span_cell_count,
        "duplicate_cell_position_count": duplicate_cell_position_count,
        "overlapping_cell_position_count": overlapping_cell_position_count,
    }
    return {
        "schema_version": TABLE_QUALITY_SCHEMA_VERSION,
        "status": status,
        "signals": signals,
        "reasons": reasons,
    }


def normalize_form_field_type(field_type: Any) -> str:
    """Map source-specific form field names into the canonical vocabulary."""

    normalized = re.sub(r"[\s_-]+", "", str(field_type or "").lower())
    aliases = {
        "text": "text",
        "textfield": "text",
        "textbox": "text",
        "checkbox": "checkbox",
        "radiobutton": "radio",
        "radio": "radio",
        "choice": "choice",
        "combobox": "choice",
        "dropdown": "choice",
        "listbox": "choice",
        "button": "button",
        "pushbutton": "button",
        "signature": "signature",
    }
    return aliases.get(normalized, "unknown")


def _form_text(value: Any) -> str:
    """Return one-line form text while preserving its Unicode characters."""

    return " ".join(str(value or "").split())


def serialize_canonical_form(form: dict[str, Any]) -> str:
    """Serialize reliable form semantics or conservative readable fallback text.

    Blank native fields are omitted. For forms whose field relationships are
    unverified, only the already available readable text is emitted and no
    field/value pairs are constructed by this serializer.
    """

    uncertainty = form.get("uncertainty") or {}
    if not uncertainty.get("structure_reliable", False):
        raw_text = str(form.get("raw_text") or "").strip()
        return f"Form content:\n\n{raw_text}" if raw_text else "Form content:"

    lines = [_form_text(form.get("title")) or "Form", ""]
    for field in form.get("fields") or []:
        if not isinstance(field, dict):
            continue
        label = _form_text(field.get("label"))
        if not label:
            continue
        field_type = str(field.get("field_type") or "unknown")
        value = field.get("value")

        if int(field.get("field_flags", 0) or 0) & PDF_FIELD_IS_PASSWORD:
            value = "[Redacted password field]"

        if field_type == "checkbox_group":
            options = [
                option
                for option in (field.get("options") or [])
                if isinstance(option, dict) and _form_text(option.get("label"))
            ]
            if not options:
                continue
            if lines[-1]:
                lines.append("")
            lines.append(f"{label}:")
            for option in options:
                state = "selected" if option.get("selected") else "not selected"
                lines.append(f"- {_form_text(option.get('label'))}: {state}")
        elif field_type == "checkbox" and isinstance(value, bool):
            lines.append(f"{label}: {'Yes' if value else 'No'}")
        elif field_type == "radio":
            selected = _form_text(value)
            if selected:
                lines.append(f"{label}: {selected}")
        else:
            rendered_value = _form_text(value)
            if rendered_value:
                lines.append(f"{label}: {rendered_value}")

    return "\n".join(lines).rstrip()


def resolve_document_id(
    source_pdf: Path,
    checkpoint_summary: dict[str, Any] | None,
) -> str:
    """Return the trusted checkpoint source digest or hash exact PDF bytes."""

    trusted_checkpoint_source_sha256 = str(
        (checkpoint_summary or {}).get("source_sha256") or ""
    )
    # The checkpoint pipeline calculated this digest from the source PDF. The
    # canonical layer trusts that artifact and does not hash the PDF again.
    if SHA256_PATTERN.fullmatch(trusted_checkpoint_source_sha256):
        return trusted_checkpoint_source_sha256
    if source_pdf.is_file():
        return sha256_file(source_pdf)
    raise FileNotFoundError(
        "Canonical document identity requires source.pdf, the original source "
        "PDF, or a valid page_checkpoint_summary.json source_sha256"
    )


def _page_number(item: dict[str, Any]) -> int | None:
    provenance = item.get("prov") or []
    if not provenance:
        return None
    value = provenance[0].get("page_no")
    return int(value) if value is not None else None


def _reference_value(value: Any) -> str | None:
    if isinstance(value, dict):
        reference = value.get("$ref")
        return str(reference) if reference else None
    if isinstance(value, str) and value.startswith("#/"):
        return value
    return None


def _document_index(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Index serialized Docling collections by their JSON references."""

    indexed: dict[str, dict[str, Any]] = {}
    for collection_name in (
        "groups",
        "texts",
        "tables",
        "pictures",
        "key_value_items",
        "form_items",
    ):
        values = document.get(collection_name) or []
        if not isinstance(values, list):
            continue
        for index, item in enumerate(values):
            if not isinstance(item, dict):
                continue
            self_ref = str(
                item.get("self_ref") or f"#/{collection_name}/{index}"
            )
            indexed[self_ref] = item
    return indexed


def build_canonical_tables(
    document: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Normalize useful Docling table fields into the canonical schema."""

    def integer(value: Any, default: int = 0) -> int:
        return int(value) if value is not None else default

    def bounding_box(
        value: Any,
        page_number: int | None = None,
    ) -> dict[str, Any] | None:
        if isinstance(value, dict):
            left = value.get("l", value.get("left"))
            top = value.get("t", value.get("top"))
            right = value.get("r", value.get("right"))
            bottom = value.get("b", value.get("bottom"))
            coordinate_origin = value.get(
                "coord_origin", value.get("coordinate_origin")
            )
        elif isinstance(value, (list, tuple)) and len(value) == 4:
            left, top, right, bottom = value
            coordinate_origin = None
        else:
            return None
        if any(item is None for item in (left, top, right, bottom)):
            return None
        normalized: dict[str, Any] = {
            "left": float(left),
            "top": float(top),
            "right": float(right),
            "bottom": float(bottom),
        }
        if page_number is not None:
            normalized["page_number"] = page_number
        if coordinate_origin is not None:
            normalized["coordinate_origin"] = str(coordinate_origin)
        return normalized

    tables: list[dict[str, Any]] = []
    identifiers: dict[str, str] = {}
    for index, source in enumerate(document.get("tables") or [], start=1):
        if not isinstance(source, dict):
            continue
        table_id = f"table_{index:04d}"
        self_ref = str(source.get("self_ref") or f"#/tables/{index - 1}")
        identifiers[self_ref] = table_id
        provenance = source.get("prov") or []
        boxes = []
        for item in provenance:
            if not isinstance(item, dict):
                continue
            page_value = item.get("page_no")
            box = bounding_box(
                item.get("bbox"),
                int(page_value) if page_value is not None else None,
            )
            if box is not None:
                boxes.append(box)
        data = source.get("data") or {}
        cells = []
        for source_cell in data.get("table_cells") or []:
            if not isinstance(source_cell, dict):
                continue
            row_start = integer(source_cell.get("start_row_offset_idx"))
            row_end = integer(source_cell.get("end_row_offset_idx"), row_start + 1)
            column_start = integer(source_cell.get("start_col_offset_idx"))
            column_end = integer(
                source_cell.get("end_col_offset_idx"), column_start + 1
            )
            cell = {
                "text": str(source_cell.get("text") or ""),
                "row_start": row_start,
                "row_end": row_end,
                "column_start": column_start,
                "column_end": column_end,
                "row_span": integer(
                    source_cell.get("row_span"), max(row_end - row_start, 1)
                ),
                "column_span": integer(
                    source_cell.get("col_span"),
                    max(column_end - column_start, 1),
                ),
                "is_column_header": bool(source_cell.get("column_header")),
                "is_row_header": bool(source_cell.get("row_header")),
                "is_row_section": bool(source_cell.get("row_section")),
            }
            cell_box = bounding_box(source_cell.get("bbox"))
            if cell_box is not None:
                cell["bounding_box"] = cell_box
            cells.append(cell)
        table = {
            "table_id": table_id,
            "source": {
                "system": "docling",
                "self_ref": self_ref,
            },
            "page_number": _page_number(source),
            "bounding_boxes": boxes,
            "row_count": integer(data.get("num_rows")),
            "column_count": integer(data.get("num_cols")),
            "cells": cells,
        }
        table["quality"] = evaluate_table_quality(table)
        table["training_text"] = serialize_canonical_table(table)
        tables.append(table)
    return tables, identifiers


def _build_assets(
    asset_manifest: dict[str, Any],
    document_result: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Build semantic crop records and map Docling pictures to asset IDs."""

    pictures: dict[tuple[int, int], dict[str, Any]] = {}
    for page in document_result.get("pages") or []:
        page_number = int(page.get("page_number", 0) or 0)
        for picture in page.get("pictures") or []:
            number = int(picture.get("page_picture_number", 0) or 0)
            pictures[(page_number, number)] = picture

    source_assets = []
    for asset in asset_manifest.get("assets") or []:
        if not isinstance(asset, dict):
            continue
        if asset.get("routed_model") == "chandra":
            continue
        if asset.get("classification") == "page_render":
            continue
        if asset.get("picture_number") is None:
            continue
        source_assets.append(asset)
    source_assets.sort(key=lambda item: (
        int(item.get("page_number", 0) or 0),
        int(item.get("picture_number", 0) or 0),
        str(item.get("relative_path") or ""),
    ))

    assets: list[dict[str, Any]] = []
    picture_references: dict[str, str] = {}
    for index, source in enumerate(source_assets, start=1):
        asset_id = f"semantic_asset_{index:04d}"
        page_number = int(source.get("page_number", 0) or 0)
        picture_number = int(source.get("picture_number", 0) or 0)
        picture = pictures.get((page_number, picture_number), {})
        record = copy.deepcopy(source)
        record["asset_id"] = asset_id
        record["page_number"] = page_number
        record["picture_number"] = picture_number
        for key in (
            "docling_self_ref",
            "granite_task_type",
            "granite_result",
            "anchor_id",
            "anchor_status",
        ):
            if key in picture:
                record[key] = copy.deepcopy(picture[key])
        assets.append(record)
        self_ref = picture.get("docling_self_ref")
        if self_ref:
            picture_references[str(self_ref)] = asset_id
    return assets, picture_references


def _build_elements(
    document: dict[str, Any],
    table_references: dict[str, str],
    picture_references: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    indexed = _document_index(document)
    elements: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    active_groups: set[str] = set()

    def visit(value: Any) -> None:
        reference = _reference_value(value)
        if reference is None:
            warnings.append({
                "code": "invalid_docling_child",
                "reference": copy.deepcopy(value),
            })
            return
        item = indexed.get(reference)
        if item is None:
            warnings.append({
                "code": "unresolved_docling_reference",
                "reference": reference,
            })
            return
        if reference.startswith("#/groups/"):
            if reference in active_groups:
                warnings.append({
                    "code": "cyclic_docling_group_reference",
                    "reference": reference,
                })
                return
            active_groups.add(reference)
            for child in item.get("children") or []:
                visit(child)
            active_groups.remove(reference)
            return

        element: dict[str, Any] = {
            "element_id": f"element_{len(elements) + 1:04d}",
            "order": len(elements) + 1,
            "docling_self_ref": str(item.get("self_ref") or reference),
            "type": (
                item.get("type")
                or reference.split("/")[1].removesuffix("s")
            ),
            "label": item.get("label"),
            "page_number": _page_number(item),
            "provenance": copy.deepcopy(item.get("prov") or []),
        }
        if "text" in item:
            element["text"] = item.get("text")
        if reference in table_references:
            element["table_id"] = table_references[reference]
        if reference.startswith("#/tables/") and reference not in table_references:
            warnings.append({
                "code": "unresolved_table_reference",
                "reference": reference,
            })
        if reference in picture_references:
            element["semantic_asset_id"] = picture_references[reference]
        elements.append(element)

    body = document.get("body") or {}
    for child in body.get("children") or []:
        visit(child)
    return elements, warnings


def build_canonical_forms(
    forms: list[dict[str, Any]],
    native_widgets: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize current form results without exposing their legacy schema."""

    widgets_by_page: dict[int, list[dict[str, Any]]] = {}
    for widget in native_widgets:
        page_number = int(widget.get("page_number", 0) or 0)
        widgets_by_page.setdefault(page_number, []).append(widget)

    canonical_forms = []
    for form_number, form in enumerate(forms, start=1):
        page_number = int(form.get("page_number", 0) or 0)
        method = str(form.get("method") or "unknown")
        structure_reliable = method == "pymupdf_native_widgets"
        source: dict[str, Any] = {
            "system": (
                "pymupdf_widgets"
                if structure_reliable
                else "heuristic_flattened_form"
            ),
            "method": method,
        }
        if form.get("output_language") is not None:
            source["output_language"] = form.get("output_language")
        candidate_count = (form.get("metrics") or {}).get("candidate_count")
        if candidate_count is not None:
            source["candidate_count"] = int(candidate_count)

        canonical = {
            "form_id": f"form_{form_number:04d}",
            "page_number": page_number,
            "source": source,
            "status": str(form.get("status") or "unknown"),
            "completeness": str(
                form.get("field_completeness") or "unknown"
            ),
            "title": form.get("title"),
            "sections": copy.deepcopy(form.get("sections") or []),
            "fields": (
                _canonical_native_fields(
                    form,
                    widgets_by_page.get(page_number, []),
                )
                if structure_reliable
                else []
            ),
            "uncertainty": {
                "structure_reliable": structure_reliable,
                "reasons": [] if structure_reliable else [
                    "flattened_form",
                    "field_value_relationships_unverified",
                ],
            },
        }
        if not structure_reliable:
            canonical["raw_text"] = str(form.get("readable_text") or "")
        canonical["training_text"] = serialize_canonical_form(canonical)
        canonical_forms.append(canonical)
    return canonical_forms


def _canonical_bounding_box(value: Any) -> dict[str, float] | None:
    """Normalize a form rectangle into named coordinates."""

    if isinstance(value, dict):
        coordinates = (
            value.get("left"),
            value.get("top"),
            value.get("right"),
            value.get("bottom"),
        )
    elif isinstance(value, (list, tuple)) and len(value) == 4:
        coordinates = tuple(value)
    else:
        return None
    if any(coordinate is None for coordinate in coordinates):
        return None
    return dict(zip(
        ("left", "top", "right", "bottom"),
        (float(coordinate) for coordinate in coordinates),
    ))


def _button_option_labels(button_states: Any) -> list[str]:
    """Return distinct non-Off PDF export states in their source order."""

    if not isinstance(button_states, dict):
        return []
    labels = []
    for values in button_states.values():
        if not isinstance(values, (list, tuple)):
            continue
        for value in values:
            label = _form_text(value)
            if label.lower() in {"", "off", "false", "none", "0"}:
                continue
            if label not in labels:
                labels.append(label)
    return labels


def _canonical_native_fields(
    form: dict[str, Any],
    widgets: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build canonical fields from authoritative native PDF widget data."""

    source_fields: list[dict[str, Any]] = []
    if widgets and any(widget.get("field_type") for widget in widgets):
        source_fields = [copy.deepcopy(widget) for widget in widgets]
    else:
        widget_metadata = {
            _form_text(widget.get("field_name")): widget
            for widget in widgets
            if _form_text(widget.get("field_name"))
        }
        for key, value in (form.get("fields") or {}).items():
            if not isinstance(value, dict):
                continue
            field = copy.deepcopy(value)
            field.setdefault("field_name", key)
            widget = widget_metadata.get(_form_text(field.get("field_name")))
            if widget is not None:
                for metadata_key in ("button_states", "field_flags", "bbox"):
                    if widget.get(metadata_key) is not None:
                        field[metadata_key] = copy.deepcopy(widget[metadata_key])
            source_fields.append(field)

    grouped_indices: set[int] = set()
    groups: dict[tuple[str, str], list[int]] = {}
    for index, field in enumerate(source_fields):
        field_type = normalize_form_field_type(field.get("field_type"))
        field_name = _form_text(field.get("field_name"))
        if field_name and field_type in {"checkbox", "radio"}:
            groups.setdefault((field_name, field_type), []).append(index)

    grouped_fields: dict[int, dict[str, Any]] = {}
    for indices in groups.values():
        if len(indices) < 2:
            continue
        group_fields = [source_fields[index] for index in indices]
        first = group_fields[0]
        field_type = normalize_form_field_type(first.get("field_type"))
        field_name = _form_text(first.get("field_name"))
        common_labels = {
            _form_text(field.get("field_label"))
            for field in group_fields
            if _form_text(field.get("field_label"))
        }
        group_label = (
            next(iter(common_labels)) if len(common_labels) == 1 else field_name
        )
        options = []
        for field in group_fields:
            option_labels = _button_option_labels(field.get("button_states"))
            field_label = _form_text(field.get("field_label"))
            option_label = (
                option_labels[0]
                if option_labels
                else field_label if field_label != group_label else ""
            )
            if not option_label:
                continue
            selected = bool(field.get("semantic_value", field.get("value")))
            option: dict[str, Any] = {
                "label": option_label,
                "selected": selected,
            }
            if field.get("raw_value") is not None:
                option["raw_value"] = copy.deepcopy(field.get("raw_value"))
            if field.get("button_states") is not None:
                option["button_states"] = copy.deepcopy(
                    field.get("button_states")
                )
            bounding_box = _canonical_bounding_box(field.get("bbox"))
            if bounding_box is not None:
                option["bounding_box"] = bounding_box
            if field.get("field_flags") is not None:
                option["field_flags"] = int(field.get("field_flags") or 0)
            options.append(option)
        option_labels = [option["label"] for option in options]
        if (
            len(options) != len(group_fields)
            or len(set(option_labels)) != len(option_labels)
        ):
            # A shared PDF field name proves a relationship, but it does not
            # provide missing option semantics. Keep each widget separately
            # when every distinct option cannot be named from widget metadata.
            continue
        grouped_indices.update(indices)
        selected_options = [
            option["label"] for option in options if option["selected"]
        ]
        value: Any = (
            selected_options
            if field_type == "checkbox"
            else selected_options[0] if selected_options else None
        )
        grouped_fields[indices[0]] = {
            "field_id": "",
            "name": field_name or None,
            "label": group_label or None,
            "field_type": (
                "checkbox_group" if field_type == "checkbox" else "radio"
            ),
            "value": value,
            "options": options,
            "source": {
                "system": "pymupdf_widget",
                "raw_field_type": first.get("field_type"),
                "widget_count": len(group_fields),
            },
        }

    canonical_fields: list[dict[str, Any]] = []
    for index, field in enumerate(source_fields):
        if index in grouped_fields:
            canonical_fields.append(grouped_fields[index])
            continue
        if index in grouped_indices:
            continue
        canonical_fields.append(
            _canonical_native_field(field, len(canonical_fields) + 1)
        )
    for field_number, field in enumerate(canonical_fields, start=1):
        field["field_id"] = f"field_{field_number:04d}"
    return canonical_fields


def _canonical_native_field(
    field: dict[str, Any],
    field_number: int,
) -> dict[str, Any]:
    """Normalize one native widget field and retain useful PDF metadata."""

    raw_type = field.get("field_type")
    field_type = normalize_form_field_type(raw_type)
    field_name = _form_text(field.get("field_name"))
    label = _form_text(field.get("field_label")) or field_name or None
    raw_value = field.get("raw_value")
    value = field.get("semantic_value", field.get("value"))
    options = _button_option_labels(field.get("button_states"))

    if field_type == "radio":
        selected = bool(value)
        selected_label = _form_text(raw_value) if selected else ""
        if selected_label.lower() in {"off", "false", "none", "0"}:
            selected_label = ""
        value = selected_label or (options[0] if selected and options else None)

    canonical = {
        "field_id": f"field_{field_number:04d}",
        "name": field_name or None,
        "label": label,
        "field_type": field_type,
        "value": value,
        "source": {
            "system": "pymupdf_widget",
            "raw_field_type": raw_type,
        },
    }
    if raw_value is not None:
        canonical["raw_value"] = copy.deepcopy(raw_value)
    if options:
        canonical["options"] = [
            {"label": option, "selected": option == value}
            for option in options
        ]
    bounding_box = _canonical_bounding_box(field.get("bbox"))
    if bounding_box is not None:
        canonical["bounding_box"] = bounding_box
    if field.get("field_flags") is not None:
        canonical["field_flags"] = int(field.get("field_flags") or 0)
    if field.get("button_states") is not None:
        canonical["button_states"] = copy.deepcopy(field.get("button_states"))
    return canonical


def _build_routing(document_result: dict[str, Any]) -> list[dict[str, Any]]:
    routing: list[dict[str, Any]] = []
    for page in document_result.get("pages") or []:
        decision = page.get("chandra_routing") or {}
        result = page.get("chandra_result") or {}
        pictures = []
        for picture in page.get("pictures") or []:
            granite = picture.get("granite_result") or {}
            pictures.append({
                "picture_number": picture.get("page_picture_number"),
                "classification": copy.deepcopy(picture.get("classification")),
                "task_type": picture.get("granite_task_type"),
                "routing_status": granite.get("status") or (
                    "crop_failed" if picture.get("image_error") else "not_routed"
                ),
            })
        routing.append({
            "page_number": int(page.get("page_number", 0) or 0),
            "routes": copy.deepcopy(page.get("routes") or []),
            "selected_text_source": page.get("selected_text_source"),
            "reason_codes": copy.deepcopy(page.get("route_reason_codes") or []),
            "chandra": {
                "selected": decision.get("selected"),
                "submitted": decision.get("submit"),
                "priority": decision.get("priority"),
                "reasons": copy.deepcopy(decision.get("reasons") or []),
                "result_status": result.get("status"),
                "output_quality": result.get("output_quality"),
                "error": result.get("error"),
                "merge_status": page.get("merge_status"),
            },
            "retries": copy.deepcopy(page.get("quality_retry")),
            "pictures": pictures,
        })
    return routing


def build_canonical_document(
    *,
    source_pdf: Path,
    source_occurrence_path: str,
    training_text: str,
    docling_document: dict[str, Any],
    document_result: dict[str, Any],
    forms: list[dict[str, Any]],
    asset_manifest: dict[str, Any],
    native_widgets: list[dict[str, Any]],
    checkpoint_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine finalized artifacts without changing or normalizing content."""

    tables, table_references = build_canonical_tables(docling_document)
    assets, picture_references = _build_assets(asset_manifest, document_result)
    elements, reference_warnings = _build_elements(
        docling_document, table_references, picture_references
    )
    warnings = list(reference_warnings)
    if not docling_document:
        warnings.append({"code": "missing_docling_document"})
    for page in document_result.get("pages") or []:
        if (page.get("chandra_result") or {}).get("status") in {"failed", "missing"}:
            warnings.append({
                "code": "chandra_result_unavailable",
                "page_number": page.get("page_number"),
            })
        for picture in page.get("pictures") or []:
            status = (picture.get("granite_result") or {}).get("status")
            if picture.get("image_error"):
                warnings.append({
                    "code": "semantic_asset_crop_failed",
                    "page_number": page.get("page_number"),
                    "picture_number": picture.get("page_picture_number"),
                    "error": picture.get("image_error"),
                })
            if status in {"failed", "missing", "language_mismatch"}:
                warnings.append({
                    "code": "granite_result_unavailable",
                    "page_number": page.get("page_number"),
                    "picture_number": picture.get("page_picture_number"),
                    "status": status,
                })
    for form in forms:
        if form.get("status") != "success":
            warnings.append({
                "code": "form_result_incomplete",
                "page_number": form.get("page_number"),
                "status": form.get("status"),
            })

    return {
        "schema_version": SCHEMA_VERSION,
        "document_id": resolve_document_id(source_pdf, checkpoint_summary),
        "processing_profile_sha256": (
            (checkpoint_summary or {}).get("configuration_sha256")
        ),
        "page_count": int(document_result.get("page_count", 0) or 0),
        "training_text": training_text,
        "elements": elements,
        "tables": tables,
        "forms": build_canonical_forms(forms, native_widgets),
        "semantic_assets": assets,
        "routing": _build_routing(document_result),
        "quality": {
            "pipeline_complete": bool(document_result.get("pipeline_complete")),
            "training_text_flags": copy.deepcopy(
                (document_result.get("training_text") or {}).get("flags") or []
            ),
            "warnings": warnings,
        },
        "source_occurrences": [{"path": source_occurrence_path}],
    }
