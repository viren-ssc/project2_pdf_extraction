"""Build the Stage 1 canonical document representation from final artifacts."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

from page_checkpoints import sha256_file


SCHEMA_VERSION = "canonical-document-1.0"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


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


def _build_tables(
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
        tables.append({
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
        })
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


def _build_forms(
    forms: list[dict[str, Any]],
    native_widgets: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    button_states = {
        (int(widget.get("page_number", 0) or 0), str(widget.get("field_name") or "")):
            copy.deepcopy(widget.get("button_states"))
        for widget in native_widgets
        if widget.get("button_states") is not None
    }
    canonical_forms = copy.deepcopy(forms)
    for form in canonical_forms:
        method = str(form.get("method") or "")
        if method == "docling_generic_form_parser":
            form["field_completeness"] = "unknown"
        page_number = int(form.get("page_number", 0) or 0)
        for field_name, field in (form.get("fields") or {}).items():
            key = (page_number, str(field.get("field_name") or field_name))
            if key in button_states:
                field["button_states"] = button_states[key]
    return canonical_forms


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

    tables, table_references = _build_tables(docling_document)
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
        "forms": _build_forms(forms, native_widgets),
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
