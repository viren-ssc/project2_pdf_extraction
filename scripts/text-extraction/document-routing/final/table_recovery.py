"""Shadow-only Chandra recovery for structurally weak canonical tables.

The module is deliberately independent of finalization. It can recommend a
candidate for human review, but it never mutates or replaces CanonicalTable.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import html
import io
import json
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from canonical_document import evaluate_table_quality, serialize_canonical_table


TASK_SCHEMA_VERSION = "chandra-table-recovery-task-1.0"
RESULT_SCHEMA_VERSION = "chandra-table-recovery-result-1.1"
EVIDENCE_SCHEMA_VERSION = "table-source-evidence-1.2"
GEOMETRY_FRAME = "page_rect_points_topleft"
COMPARISON_SCHEMA_VERSION = "chandra-table-recovery-comparison-1.0"
GEOMETRY_COMPARISON_SCHEMA_VERSION = "chandra-table-recovery-comparison-1.1"
PROMPT_VERSION = "chandra-packaged-ocr-layout-1"
CROP_STRATEGIES = {"tight", "expanded", "full_page"}
RECOVERABLE_QUALITY = {"uncertain", "poor"}
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:['\u2019-][^\W_]+)*|\d+(?:[.,]\d+)*", re.UNICODE)
TABLE_BLOCK_LABELS = {"Table", "Table-Of-Contents"}
CONTEXT_BLOCK_LABELS = {"Section-Header", "Caption", "Title"}
PARSED_TABLE_STATUSES = {"single_table", "multi_table"}
EMPHASIS_TAGS = {"b", "strong", "i", "em", "u"}
TESSERACT_MINIMUM_CONFIDENCE = 60
_DIV_TAG = re.compile(r"<(/?)div\b([^>]*)>", re.IGNORECASE)
_ATTRIBUTE = re.compile(r"""([\w-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')""")


def canonical_digest(value: Any) -> str:
    """Hash a JSON-compatible value using stable UTF-8 serialization."""

    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def normalized_boxes(table: dict[str, Any]) -> list[dict[str, Any]]:
    """Return provenance boxes in a deterministic coordinate representation."""

    boxes = []
    for source in table.get("bounding_boxes") or []:
        if not isinstance(source, dict):
            continue
        box = {
            "left": round(float(source["left"]), 6),
            "top": round(float(source["top"]), 6),
            "right": round(float(source["right"]), 6),
            "bottom": round(float(source["bottom"]), 6),
        }
        if source.get("page_number") is not None:
            box["page_number"] = int(source["page_number"])
        box["coordinate_origin"] = str(
            source.get("coordinate_origin") or "TOPLEFT"
        ).upper()
        boxes.append(box)
    return sorted(boxes, key=lambda value: json.dumps(value, sort_keys=True))


def table_is_recovery_eligible(
    table: dict[str, Any], *, benchmark_only: bool = False
) -> bool:
    """Route weak tables, plus explicitly selected benchmark controls only."""

    status = str((table.get("quality") or {}).get("status") or "")
    return status in RECOVERABLE_QUALITY or benchmark_only


def table_source_identity(
    table: dict[str, Any],
    document_sha256: str,
    page_table_number: int,
    *,
    original_self_ref: str | None = None,
    final_self_ref: str | None = None,
) -> dict[str, Any]:
    """Build an identity stable across full-document and page checkpoints."""

    source = table.get("source") or {}
    original = str(original_self_ref or source.get("self_ref") or "")
    final = str(final_self_ref or source.get("self_ref") or original)
    boxes = normalized_boxes(table)
    stable = {
        "document_sha256": document_sha256,
        "page_number": int(table.get("page_number", 0) or 0),
        "page_table_number": int(page_table_number),
        "original_docling_self_ref": original,
        "bounding_boxes": boxes,
    }
    return {
        **stable,
        "final_docling_self_ref": final,
        "bounding_box_sha256": canonical_digest(boxes),
        "identity_sha256": canonical_digest(stable),
    }


def rebase_task_identity(task: dict[str, Any], table_offset: int) -> None:
    """Rebase only the final Docling reference of a checkpoint task in place."""

    if task.get("task_type") != "chandra_table_recovery":
        return
    identity = task.get("source_identity") or {}
    reference = str(identity.get("original_docling_self_ref") or "")
    match = re.fullmatch(r"#/tables/(\d+)", reference)
    if match:
        identity["final_docling_self_ref"] = (
            f"#/tables/{int(match.group(1)) + table_offset}"
        )


def crop_geometry(
    box: dict[str, Any],
    page_width: float,
    page_height: float,
    *,
    strategy: str = "expanded",
    margin_points: float = 12.0,
    rotation: int = 0,
) -> dict[str, Any]:
    """Return a clamped source-PDF crop and explicit rotation provenance."""

    if strategy not in CROP_STRATEGIES:
        raise ValueError(f"Unsupported crop strategy: {strategy}")
    if page_width <= 0 or page_height <= 0 or margin_points < 0:
        raise ValueError("Crop geometry requires positive page dimensions and margin")
    origin = str(box.get("coordinate_origin") or "TOPLEFT").upper()
    left, right = sorted((float(box["left"]), float(box["right"])))
    top, bottom = float(box["top"]), float(box["bottom"])
    if origin == "BOTTOMLEFT":
        top, bottom = page_height - max(top, bottom), page_height - min(top, bottom)
    else:
        top, bottom = sorted((top, bottom))
    original = [left, top, right, bottom]
    margin = margin_points if strategy == "expanded" else 0.0
    expanded = (
        [0.0, 0.0, float(page_width), float(page_height)]
        if strategy == "full_page"
        else [
            max(0.0, left - margin),
            max(0.0, top - margin),
            min(float(page_width), right + margin),
            min(float(page_height), bottom + margin),
        ]
    )
    if expanded[2] <= expanded[0] or expanded[3] <= expanded[1]:
        raise ValueError("Table crop is empty after page clamping")
    normalized_rotation = int(rotation) % 360
    return {
        "original_box": original,
        "expanded_box": expanded,
        "coordinate_origin": origin,
        "source_rotation": int(rotation),
        "rotation_normalization": (-normalized_rotation) % 360,
        "final_orientation": "upright",
        "render_dpi": 200,
        "crop_strategy": strategy,
        "margin_points": float(margin),
    }


def render_crop(
    pdf_path: Path,
    page_number: int,
    geometry: dict[str, Any],
    output_path: Path,
) -> dict[str, Any]:
    """Render an upright 200-DPI table crop without changing the source PDF."""

    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf_path) as document:
        page = document[page_number - 1]
        clip = pymupdf.Rect(*geometry["expanded_box"])
        pixmap = page.get_pixmap(clip=clip, dpi=200, alpha=False)
        pixmap.save(str(output_path))
    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return {**geometry, "crop_sha256": digest}


class _TableHTMLParser(HTMLParser):
    """Collect one native HTML table while retaining explicit cell roles."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.table_count = 0
        self.depth = 0
        self.section = "body"
        self.rows: list[list[dict[str, Any]]] = []
        self.row: list[dict[str, Any]] | None = None
        self.cell: dict[str, Any] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.casefold()
        attributes = {key.casefold(): value for key, value in attrs}
        if tag == "table":
            self.table_count += 1
            self.depth += 1
        elif self.depth == 1 and tag in {"thead", "tbody", "tfoot"}:
            self.section = tag
        elif self.depth == 1 and tag == "tr":
            if self.row is not None:
                raise ValueError("Nested table rows are not supported")
            self.row = []
        elif self.depth == 1 and tag in {"th", "td"}:
            if self.row is None or self.cell is not None:
                raise ValueError("Malformed table cell placement")
            try:
                rowspan = int(attributes.get("rowspan") or 1)
                colspan = int(attributes.get("colspan") or 1)
            except ValueError as error:
                raise ValueError("Table spans must be integers") from error
            if rowspan < 1 or colspan < 1 or rowspan > 1000 or colspan > 1000:
                raise ValueError("Table spans are out of bounds")
            self.cell = {
                "tag": tag, "section": self.section,
                "rowspan": rowspan, "colspan": colspan, "text": [],
                "emphasis": set(),
            }
        elif self.cell is not None and tag == "br":
            self.cell["text"].append("\n")
        elif self.cell is not None and tag in EMPHASIS_TAGS:
            self.cell["emphasis"].add(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.casefold()
        if tag in {"th", "td"} and self.cell is not None:
            self.cell["text"] = " ".join("".join(self.cell["text"]).split())
            assert self.row is not None
            self.row.append(self.cell)
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None
        elif tag == "table" and self.depth:
            self.depth -= 1
        elif self.depth == 1 and tag in {"thead", "tbody", "tfoot"}:
            self.section = "body"

    def handle_data(self, data: str) -> None:
        if self.cell is not None:
            self.cell["text"].append(data)


def parse_chandra_table_html(raw_html: str) -> dict[str, Any]:
    """Parse exactly one native Chandra HTML table into canonical coordinates."""

    parser = _TableHTMLParser()
    parser.feed(raw_html)
    parser.close()
    if (
        parser.table_count != 1 or parser.depth or parser.cell is not None
        or parser.row is not None
    ):
        raise ValueError("Chandra output must contain exactly one complete HTML table")
    if not parser.rows:
        raise ValueError("Chandra table contains no rows")
    occupied: dict[tuple[int, int], int] = {}
    cells: list[dict[str, Any]] = []
    width = 0
    for row_index, row in enumerate(parser.rows):
        column = 0
        for source in row:
            while (row_index, column) in occupied:
                column += 1
            row_end = row_index + int(source["rowspan"])
            column_end = column + int(source["colspan"])
            for row_position in range(row_index, row_end):
                for column_position in range(column, column_end):
                    position = (row_position, column_position)
                    if position in occupied:
                        raise ValueError("Chandra table spans overlap")
                    occupied[position] = len(cells)
            cells.append({
                "text": str(source["text"]),
                "row_start": row_index, "row_end": row_end,
                "column_start": column, "column_end": column_end,
                "row_span": row_end - row_index,
                "column_span": column_end - column,
                "is_column_header": (
                    source["tag"] == "th" and source["section"] == "thead"
                ),
                "is_row_header": (
                    source["tag"] == "th" and source["section"] != "thead"
                ),
                "is_row_section": False,
                "source_tag": source["tag"],
                "source_section": source["section"],
                "source_emphasis": sorted(source["emphasis"]),
            })
            column = column_end
            width = max(width, column_end)
    row_count = max(row for row, _column in occupied) + 1
    if any((row, column) not in occupied for row in range(row_count) for column in range(width)):
        raise ValueError("Chandra table has unsupported span gaps")
    for cell in cells:
        # A single-column table has no cell that stands apart as a section.
        full_width_row = (
            width > 1 and cell["row_span"] == 1
            and cell["column_start"] == 0 and cell["column_end"] == width
        )
        if full_width_row:
            cell["is_row_section"] = True
            cell["is_column_header"] = False
            cell["is_row_header"] = False
        cell["derived_role"] = (
            "row_section" if cell["is_row_section"]
            else "column_header" if cell["is_column_header"]
            else "row_header" if cell["is_row_header"]
            else "data"
        )
    return {"row_count": row_count, "column_count": width, "cells": cells}


def _plain_text(fragment: str) -> str:
    text = re.sub(r"<br\s*/?>", " ", fragment, flags=re.IGNORECASE)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text)).split())


def split_layout_blocks(raw_html: str) -> dict[str, Any]:
    """Split Chandra output into top-level layout blocks in reading order."""

    blocks: list[dict[str, Any]] = []
    outside: list[str] = []
    depth = 0
    cursor = 0
    unmatched_closing = 0
    opening: re.Match[str] | None = None
    for match in _DIV_TAG.finditer(raw_html):
        if match.group(1) != "/":
            if depth == 0:
                outside.append(raw_html[cursor:match.start()])
                opening = match
            depth += 1
            continue
        if depth == 0:
            unmatched_closing += 1
            continue
        depth -= 1
        if depth == 0 and opening is not None:
            blocks.append(_layout_block(
                opening, raw_html[opening.end():match.start()], complete=True
            ))
            cursor = match.end()
    if depth and opening is not None:
        blocks.append(_layout_block(opening, raw_html[opening.end():], complete=False))
        cursor = len(raw_html)
    outside.append(raw_html[cursor:])
    return {
        "blocks": blocks,
        "text_outside_blocks": _plain_text("".join(outside)),
        "unmatched_closing_divs": unmatched_closing,
    }


def _layout_block(opening: re.Match[str], inner: str, *, complete: bool) -> dict[str, Any]:
    attributes = {
        key.casefold(): first or second
        for key, first, second in _ATTRIBUTE.findall(opening.group(2))
    }
    bbox = [
        float(value)
        for value in re.findall(r"-?\d+(?:\.\d+)?", attributes.get("data-bbox", ""))
    ]
    return {
        "label": attributes.get("data-label") or None,
        "bbox": bbox if len(bbox) == 4 else None,
        "complete": complete,
        "html": inner,
        "table_tag_count": len(re.findall(r"<table\b", inner, flags=re.IGNORECASE)),
        "text": _plain_text(inner),
    }


def parse_table_recovery_output(raw_html: str) -> dict[str, Any]:
    """Parse every top-level Chandra table block independently; never merge them."""

    layout = split_layout_blocks(raw_html)
    if not layout["blocks"] and re.search(r"<table\b", raw_html, re.IGNORECASE):
        layout = {
            "blocks": [{
                "label": None, "bbox": None, "complete": True, "html": raw_html,
                "table_tag_count": len(re.findall(r"<table\b", raw_html, re.IGNORECASE)),
                "text": _plain_text(raw_html),
            }],
            "text_outside_blocks": "",
            "unmatched_closing_divs": 0,
        }
    table_blocks: list[dict[str, Any]] = []
    context_blocks: list[dict[str, Any]] = []
    other_blocks: list[dict[str, Any]] = []
    errors: list[str] = []
    for index, block in enumerate(layout["blocks"]):
        location = {"block_index": index, "label": block["label"], "bbox": block["bbox"]}
        if block["label"] not in TABLE_BLOCK_LABELS and not block["table_tag_count"]:
            if block["label"] in CONTEXT_BLOCK_LABELS and block["text"]:
                context_blocks.append({**location, "text": block["text"]})
            else:
                other_blocks.append(location)
            continue
        try:
            if not block["complete"]:
                raise ValueError("Chandra table block is incomplete")
            parsed = parse_chandra_table_html(block["html"])
            table_html = extract_single_table_html(block["html"])
        except ValueError as error:
            errors.append(f"block {index}: {error}")
            continue
        table_blocks.append({
            **location, "reading_order": len(table_blocks),
            "table": parsed, "table_html": table_html,
        })
    if any(not block["complete"] for block in layout["blocks"]) or layout["unmatched_closing_divs"]:
        status = "incomplete_output"
    elif layout["text_outside_blocks"]:
        status = "text_outside_layout_blocks"
    elif errors:
        status = "block_parse_error"
    elif not table_blocks:
        status = "no_table_output"
    else:
        status = "single_table" if len(table_blocks) == 1 else "multi_table"
    parsed_ok = status in PARSED_TABLE_STATUSES
    return {
        "status": status,
        "error": "; ".join(errors) or (None if parsed_ok else status),
        "bbox_space": "chandra_0_1000_crop",
        "table_blocks": table_blocks if parsed_ok else [],
        "context_blocks": context_blocks,
        "other_blocks": other_blocks,
        "text_outside_blocks": layout["text_outside_blocks"],
    }


def table_recovery_result_fields(raw_html: str) -> dict[str, Any]:
    """Return result-1.1 table fields; only a single table populates ``table``."""

    parsed = parse_table_recovery_output(raw_html)
    blocks = parsed["table_blocks"]
    return {
        "table_parse": {
            "status": parsed["status"],
            "error": parsed["error"],
            "table_block_count": len(blocks),
            "context_block_count": len(parsed["context_blocks"]),
            "bbox_space": parsed["bbox_space"],
        },
        "table": blocks[0]["table"] if parsed["status"] == "single_table" else None,
        "table_html": "\n".join(block["table_html"] for block in blocks),
        "table_blocks": blocks,
        "context_blocks": parsed["context_blocks"],
        "other_blocks": parsed["other_blocks"],
    }


def extract_single_table_html(raw_html: str) -> str:
    """Return the one native table block after strict parsing validates it."""

    parse_chandra_table_html(raw_html)
    matches = re.findall(
        r"<table\b[^>]*>.*?</table\s*>", raw_html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if len(matches) != 1:
        raise ValueError("Chandra output does not contain one extractable table block")
    return matches[0]


def candidate_table(
    original: dict[str, Any],
    parsed: dict[str, Any],
    identity: dict[str, Any],
    *,
    block: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a review-only CanonicalTable candidate from parsed HTML."""

    candidate = copy.deepcopy(original)
    candidate.update(parsed)
    candidate["source"] = {
        "system": "chandra_ocr",
        "method": "native_ocr_layout_html",
        "prompt_version": PROMPT_VERSION,
        "self_ref": identity.get("final_docling_self_ref"),
        "source_identity": copy.deepcopy(identity),
    }
    if block is not None:
        candidate["source"]["chandra_block"] = {
            key: block.get(key)
            for key in ("block_index", "reading_order", "label", "bbox")
        }
    candidate["quality"] = evaluate_table_quality(candidate)
    candidate["training_text"] = serialize_canonical_table(candidate)
    return candidate


def normalize_tokens(text: str) -> list[str]:
    """Return deterministic Unicode-normalized tokens for exact comparison."""

    normalized = unicodedata.normalize("NFKC", text or "").casefold()
    return TOKEN_PATTERN.findall(normalized)


def table_tokens(table: dict[str, Any]) -> Counter[str]:
    return Counter(
        token
        for cell in table.get("cells") or []
        for token in normalize_tokens(str(cell.get("text") or ""))
    )


def _tesseract_page_box(
    crop_box: list[float], crop: dict[str, Any] | None
) -> list[float] | None:
    """Map a crop-pixel box into the upright page frame the crop was rendered in."""

    if not crop or not crop.get("expanded_box"):
        return None
    left, top = (float(value) for value in crop["expanded_box"][:2])
    scale = 72.0 / float(crop.get("render_dpi") or 200)
    return [
        round(left + crop_box[0] * scale, 3), round(top + crop_box[1] * scale, 3),
        round(left + crop_box[2] * scale, 3), round(top + crop_box[3] * scale, 3),
    ]


def evidence_from_sources(
    native_words: list[dict[str, Any]],
    tesseract_tsv: str,
    *,
    crop: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine native words and confident TSV tokens without treating either as truth.

    The 1.0 fields keep their exact semantics; 1.1 adds per-word geometry and
    confidence, with low-confidence words retained separately.
    """

    native = [str(item.get("text") or "") for item in native_words if item.get("text")]
    tesseract: list[str] = []
    lines: dict[tuple[str, str, str], list[tuple[int, str]]] = defaultdict(list)
    uncertain = False
    uncertainty_reasons: list[str] = []
    confident_words: list[dict[str, Any]] = []
    low_confidence_words: list[dict[str, Any]] = []
    if tesseract_tsv.strip():
        reader = csv.DictReader(io.StringIO(tesseract_tsv), delimiter="\t")
        required = {"text", "conf", "block_num", "par_num", "line_num", "word_num"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            uncertain = True
            uncertainty_reasons.append("missing_tsv_columns")
        else:
            for row in reader:
                text = str(row.get("text") or "").strip()
                if not text:
                    continue
                try:
                    confidence = float(row.get("conf") or -1)
                except ValueError:
                    uncertain = True
                    uncertainty_reasons.append("invalid_confidence")
                    continue
                try:
                    left, top = float(row.get("left") or 0), float(row.get("top") or 0)
                    crop_box = [
                        left, top,
                        left + float(row.get("width") or 0),
                        top + float(row.get("height") or 0),
                    ]
                except ValueError:
                    crop_box = None
                word = {
                    "text": text,
                    "tokens": normalize_tokens(text),
                    "confidence": round(confidence, 3),
                    "block": row.get("block_num"), "paragraph": row.get("par_num"),
                    "line": row.get("line_num"), "word": row.get("word_num"),
                    "crop_box": crop_box,
                    "page_box": _tesseract_page_box(crop_box, crop) if crop_box else None,
                }
                if confidence < TESSERACT_MINIMUM_CONFIDENCE:
                    uncertain = True
                    uncertainty_reasons.append(
                        "low_confidence_word" if word["tokens"]
                        else "low_confidence_tokenless_word"
                    )
                    low_confidence_words.append(word)
                    continue
                confident_words.append(word)
                tesseract.append(text)
                key = (row["block_num"], row["par_num"], row["line_num"])
                lines[key].append((int(row["word_num"]), text))
    native_tokens = normalize_tokens(" ".join(native))
    tesseract_tokens = normalize_tokens(" ".join(tesseract))
    grounded = Counter(native_tokens) | Counter(tesseract_tokens)
    return {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "native_tokens": native_tokens,
        "tesseract_tokens": tesseract_tokens,
        "grounded_tokens": dict(grounded),
        "tesseract_uncertain": uncertain,
        "ordered_lines": [
            normalize_tokens(" ".join(text for _number, text in sorted(values)))
            for _key, values in sorted(lines.items())
        ],
        "tesseract_uncertainty_reasons": dict(Counter(uncertainty_reasons)),
        "coordinate_spaces": {
            "native_words.box": GEOMETRY_FRAME,
            "tesseract_words.crop_box": "crop_pixels",
            "tesseract_words.page_box": GEOMETRY_FRAME,
        },
        "native_words": [
            {
                "text": str(item.get("text") or ""),
                "tokens": normalize_tokens(str(item.get("text") or "")),
                "box": item.get("box"),
            }
            for item in native_words if item.get("text")
        ],
        "tesseract_words": confident_words,
        "tesseract_low_confidence_words": low_confidence_words,
    }


def form_widget_overlap(
    inspection: dict[str, Any], page_number: int, box: list[float]
) -> dict[str, int]:
    """Count native form widgets intersecting a table box in unrotated page points."""

    left, top, right, bottom = box
    page_widgets = [
        widget for widget in inspection.get("widgets") or []
        if int(widget.get("page_number") or 0) == page_number and widget.get("bbox")
    ]
    overlapping = sum(
        float(widget["bbox"][0]) < right and left < float(widget["bbox"][2])
        and float(widget["bbox"][1]) < bottom and top < float(widget["bbox"][3])
        for widget in page_widgets
    )
    return {"form_widget_overlap": overlapping, "page_widget_count": len(page_widgets)}


def page_drawings(page: Any) -> list[dict[str, Any]]:
    """Return a page's vector rulings and stroked rectangles in the upright page frame."""

    matrix = page.rotation_matrix
    shapes: list[dict[str, Any]] = []
    for drawing in page.get_drawings():
        stroked = "s" in str(drawing.get("type") or "")
        for item in drawing.get("items") or []:
            if item[0] == "l":
                start, end = item[1] * matrix, item[2] * matrix
                box = [min(start.x, end.x), min(start.y, end.y), max(start.x, end.x), max(start.y, end.y)]
                kind = "ruling"
            elif item[0] == "re":
                rect = item[1] * matrix
                box = [rect.x0, rect.y0, rect.x1, rect.y1]
                if box[2] - box[0] <= 2 or box[3] - box[1] <= 2:
                    kind = "ruling"
                elif stroked:
                    kind = "cell_rectangle"
                else:
                    continue
            else:
                continue
            box = [round(float(value), 3) for value in box]
            if kind == "cell_rectangle":
                shapes.append({"kind": kind, "box": box})
                continue
            width, height = box[2] - box[0], box[3] - box[1]
            if max(width, height) >= 3:
                shapes.append({
                    "kind": kind,
                    "orientation": "horizontal" if width >= height else "vertical",
                    "box": box,
                })
    return shapes


def _box_center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def native_tesseract_alignment(
    native_words: list[dict[str, Any]], tesseract_words: list[dict[str, Any]]
) -> dict[str, Any]:
    """Measure how well native and OCR boxes agree for identically spelled words."""

    distances: list[float] = []
    heights: list[float] = []
    for word in tesseract_words:
        if not word.get("page_box"):
            continue
        center = _box_center(word["page_box"])
        candidates = [
            native["box"] for native in native_words
            if native.get("box") and native["text"] == word["text"]
        ]
        if not candidates:
            continue
        nearest = min(candidates, key=lambda box: (
            abs(_box_center(box)[0] - center[0]) + abs(_box_center(box)[1] - center[1])
        ))
        native_center = _box_center(nearest)
        distances.append(abs(native_center[0] - center[0]) + abs(native_center[1] - center[1]))
        heights.append(nearest[3] - nearest[1])
    if not distances:
        return {"matched_words": 0, "median_center_distance": None, "median_word_height": None}
    distances.sort()
    heights.sort()
    return {
        "matched_words": len(distances),
        "median_center_distance": round(distances[len(distances) // 2], 3),
        "median_word_height": round(heights[len(heights) // 2], 3),
    }


def _geometry_status(evidence: dict[str, Any], alignment: dict[str, Any]) -> str:
    if not evidence["native_words"] and not evidence["tesseract_words"]:
        return "no_words"
    if not evidence["native_words"]:
        return "tesseract_only"
    if not evidence["tesseract_words"]:
        return "native_only"
    if alignment["matched_words"] < 3:
        return "alignment_unverified"
    if alignment["median_center_distance"] > alignment["median_word_height"]:
        return "misaligned"
    return "ok"


def collect_table_evidence(
    page: Any,
    crop: dict[str, Any],
    crop_path: Path,
    languages: list[str],
    inspection: dict[str, Any],
    page_number: int,
    *,
    drawings: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], str]:
    """Collect native, Tesseract, vector, and routing evidence for one hard-table crop.

    The crop box lives in the rotated ``page.rect`` frame, while PyMuPDF text,
    drawings, and widgets use unrotated coordinates.
    """

    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf
    clip = pymupdf.Rect(*crop["expanded_box"])
    native_words = []
    for word in page.get_text("words", clip=clip * page.derotation_matrix, sort=True):
        if len(word) < 5 or not str(word[4]).strip():
            continue
        box = pymupdf.Rect(word[:4]) * page.rotation_matrix
        native_words.append({
            "text": word[4],
            "box": [round(box.x0, 3), round(box.y0, 3), round(box.x1, 3), round(box.y1, 3)],
        })
    tsv, tesseract_error = _run_tesseract_tsv(crop_path, languages)
    evidence = evidence_from_sources(native_words, tsv, crop=crop)
    shapes = [
        shape for shape in (page_drawings(page) if drawings is None else drawings)
        if pymupdf.Rect(
            shape["box"][0] - 0.5, shape["box"][1] - 0.5,
            shape["box"][2] + 0.5, shape["box"][3] + 0.5,
        ).intersects(clip)
    ]
    table_unrotated = pymupdf.Rect(*crop["original_box"]) * page.derotation_matrix
    add_geometry_evidence(
        evidence,
        rulings=[shape for shape in shapes if shape["kind"] == "ruling"],
        cell_rectangles=[shape["box"] for shape in shapes if shape["kind"] == "cell_rectangle"],
        table_box=list(crop["original_box"]),
        page_rotation=int(page.rotation),
        page_width=float(page.rect.width),
        page_height=float(page.rect.height),
    )
    evidence.update({
        "crop_sha256": crop["crop_sha256"],
        "tesseract_error": tesseract_error,
        "routing_signals": form_widget_overlap(
            inspection, page_number,
            [table_unrotated.x0, table_unrotated.y0, table_unrotated.x1, table_unrotated.y1],
        ),
    })
    if tesseract_error and not native_words:
        evidence["tesseract_uncertain"] = True
    return evidence, tsv


def add_geometry_evidence(
    evidence: dict[str, Any],
    *,
    rulings: list[dict[str, Any]],
    cell_rectangles: list[list[float]],
    table_box: list[float],
    page_rotation: int = 0,
    page_width: float,
    page_height: float,
) -> dict[str, Any]:
    """Attach evidence-1.2 vector shapes and alignment status in the upright page frame."""

    alignment = native_tesseract_alignment(evidence["native_words"], evidence["tesseract_words"])
    evidence.update({
        "rulings": rulings,
        "cell_rectangles": cell_rectangles,
        "geometry": {
            "frame": GEOMETRY_FRAME,
            "page_rotation": int(page_rotation),
            "page_width": round(float(page_width), 3),
            "page_height": round(float(page_height), 3),
            "table_box": [round(float(value), 3) for value in table_box],
            "native_tesseract_alignment": alignment,
            "status": _geometry_status(evidence, alignment),
        },
    })
    return evidence


def _coverage(tokens: Counter[str], evidence: Counter[str]) -> tuple[float, float]:
    total = sum(tokens.values())
    grounded = sum((tokens & evidence).values())
    evidence_total = sum(evidence.values())
    return (
        grounded / evidence_total if evidence_total else 0.0,
        grounded / total if total else 0.0,
    )


def _headers(table: dict[str, Any]) -> list[tuple[str, int, int]]:
    return [
        (" ".join(normalize_tokens(str(cell.get("text") or ""))),
         int(cell.get("column_start", 0)), int(cell.get("column_end", 0)))
        for cell in table.get("cells") or []
        if cell.get("is_column_header") or cell.get("is_row_header")
    ]


def _sections(table: dict[str, Any]) -> list[str]:
    return [
        " ".join(normalize_tokens(str(cell.get("text") or "")))
        for cell in table.get("cells") or [] if cell.get("is_row_section")
    ]


def _value_header_paths(table: dict[str, Any]) -> dict[str, Counter[str]]:
    """Map each shared value to the explicit headers covering its columns."""

    headers = [
        cell for cell in table.get("cells") or []
        if cell.get("is_column_header") and str(cell.get("text") or "").strip()
    ]
    paths: dict[str, Counter[str]] = defaultdict(Counter)
    for cell in table.get("cells") or []:
        if any((cell.get("is_column_header"), cell.get("is_row_header"), cell.get("is_row_section"))):
            continue
        value = " ".join(normalize_tokens(str(cell.get("text") or "")))
        if not value:
            continue
        labels = [
            " ".join(normalize_tokens(str(header.get("text") or "")))
            for header in headers
            if int(header.get("column_start", 0)) < int(cell.get("column_end", 0))
            and int(cell.get("column_start", 0)) < int(header.get("column_end", 0))
        ]
        paths[value][" > ".join(labels)] += 1
    return paths


class TableRecoveryComparator:
    """Apply conservative, source-grounded gates to a shadow candidate."""

    def compare(
        self,
        original: dict[str, Any],
        candidate: dict[str, Any] | None,
        task: dict[str, Any],
        result: dict[str, Any] | None,
        evidence: dict[str, Any] | None,
        current_identity: dict[str, Any],
        *,
        geometry: bool = False,
    ) -> dict[str, Any]:
        reasons: list[str] = []
        task_identity = task.get("source_identity") or {}
        result_identity = (result or {}).get("source_identity") or {}
        if not (
            task_identity.get("identity_sha256")
            == result_identity.get("identity_sha256")
            == current_identity.get("identity_sha256")
            and task_identity.get("final_docling_self_ref")
            == current_identity.get("final_docling_self_ref")
        ):
            reasons.append("identity_mismatch")
        if not result or result.get("status") != "success" or candidate is None:
            reasons.append("inference_or_parse_failed")
        if (
            not evidence
            or evidence.get("tesseract_uncertain")
            or not evidence.get("grounded_tokens")
        ):
            reasons.append("missing_or_uncertain_source_evidence")
        if candidate is not None and not candidate.get("quality", {}).get("signals", {}).get("structural_valid"):
            reasons.append("candidate_structurally_invalid")
        signals: dict[str, Any] = {}
        if candidate is not None and evidence:
            source = Counter(evidence.get("grounded_tokens") or {})
            original_tokens = table_tokens(original)
            candidate_tokens = table_tokens(candidate)
            original_coverage, original_precision = _coverage(original_tokens, source)
            candidate_coverage, candidate_precision = _coverage(candidate_tokens, source)
            signals.update({
                "original_source_token_coverage": round(original_coverage, 6),
                "candidate_source_token_coverage": round(candidate_coverage, 6),
                "original_grounded_token_precision": round(original_precision, 6),
                "candidate_grounded_token_precision": round(candidate_precision, 6),
            })
            if candidate_coverage <= original_coverage:
                reasons.append("source_token_coverage_not_strictly_greater")
            if candidate_precision < original_precision:
                reasons.append("grounded_token_precision_lower")
            if original_tokens - candidate_tokens:
                reasons.append("source_token_loss_relative_to_original")
            unsupported = candidate_tokens - source
            if unsupported:
                reasons.append("unsupported_candidate_values")
            if any(
                all(not str(cell.get("text") or "").strip() for cell in candidate.get("cells") or [] if int(cell.get("row_start", -1)) <= row < int(cell.get("row_end", -1)))
                for row in range(int(candidate.get("row_count", 0)))
            ):
                reasons.append("unsupported_empty_row")
            if any(
                all(not str(cell.get("text") or "").strip() for cell in candidate.get("cells") or [] if int(cell.get("column_start", -1)) <= column < int(cell.get("column_end", -1)))
                for column in range(int(candidate.get("column_count", 0)))
            ):
                reasons.append("unsupported_empty_column")
            if not Counter(_sections(candidate)) >= Counter(_sections(original)):
                reasons.append("full_width_section_row_destroyed")
            if not Counter(_headers(candidate)) >= Counter(_headers(original)):
                reasons.append("header_loss_or_rearrangement")
            original_spans = Counter(
                (" ".join(normalize_tokens(str(cell.get("text") or ""))), cell.get("row_span"), cell.get("column_span"))
                for cell in original.get("cells") or []
                if int(cell.get("row_span", 1)) > 1 or int(cell.get("column_span", 1)) > 1
            )
            candidate_spans = Counter(
                (" ".join(normalize_tokens(str(cell.get("text") or ""))), cell.get("row_span"), cell.get("column_span"))
                for cell in candidate.get("cells") or []
                if int(cell.get("row_span", 1)) > 1 or int(cell.get("column_span", 1)) > 1
            )
            if not candidate_spans >= original_spans:
                reasons.append("merged_span_loss_or_rearrangement")
            original_paths = _value_header_paths(original)
            candidate_paths = _value_header_paths(candidate)
            if any(
                value in candidate_paths and candidate_paths[value] != paths
                for value, paths in original_paths.items()
            ):
                reasons.append("shared_value_moved_beneath_different_header")
            if any(count > source.get(token, 0) for token, count in candidate_tokens.items()):
                reasons.append("duplicated_values")
            added_rows = int(candidate.get("row_count", 0)) > int(original.get("row_count", 0))
            added_columns = int(candidate.get("column_count", 0)) > int(original.get("column_count", 0))
            if added_rows or added_columns:
                original_rows = int(original.get("row_count", 0))
                original_columns = int(original.get("column_count", 0))
                ordered_lines = evidence.get("ordered_lines") or []
                grounded_added_cells = 0
                for cell in candidate.get("cells") or []:
                    if not (
                        int(cell.get("row_start", 0)) >= original_rows
                        or int(cell.get("column_start", 0)) >= original_columns
                    ):
                        continue
                    tokens = normalize_tokens(str(cell.get("text") or ""))
                    if not tokens or any(source[token] != 1 for token in tokens):
                        continue
                    if any(
                        all(token in line for token in tokens)
                        and [line.index(token) for token in tokens]
                        == sorted(line.index(token) for token in tokens)
                        for line in ordered_lines
                    ):
                        grounded_added_cells += 1
                if grounded_added_cells < 2:
                    reasons.append("added_structure_not_spatially_grounded")
            new_sections = Counter(_sections(candidate)) - Counter(_sections(original))
            line_text = {" ".join(line) for line in evidence.get("ordered_lines") or []}
            if any(section not in line_text for section in new_sections):
                reasons.append("new_section_not_isolated_source_line")
        reasons = list(dict.fromkeys(reasons))
        if not geometry:
            return {
                "schema_version": COMPARISON_SCHEMA_VERSION,
                "recommendation": "chandra" if not reasons else "original",
                "applied": False,
                "reasons": reasons,
                "signals": signals,
            }
        analysis: dict[str, Any] = {"status": "not_evaluated"}
        proofs: list[str] = []
        if candidate is not None and evidence and evidence.get("geometry"):
            from table_geometry import analyze_candidate, revise_reasons

            analysis = analyze_candidate(original, candidate, evidence)
            reasons, proofs = revise_reasons(
                reasons, analysis, evidence=evidence,
                coverage_equal=(
                    signals.get("candidate_source_token_coverage")
                    == signals.get("original_source_token_coverage")
                ),
            )
        elif candidate is not None:
            analysis = {"status": "evidence_without_geometry"}
        return {
            "schema_version": GEOMETRY_COMPARISON_SCHEMA_VERSION,
            "recommendation": "chandra" if not reasons else "original",
            "applied": False,
            "reasons": reasons,
            "signals": signals,
            "geometry": analysis,
            "proofs": proofs,
        }


def validate_task(task: Any, trusted_roots: set[Path]) -> dict[str, Any]:
    """Validate a table-recovery task and contain every path to its run root."""

    if not isinstance(task, dict):
        raise ValueError("Table recovery task must be an object")
    required = {
        "schema_version", "task_type", "source_run_folder", "source_pdf",
        "page_number", "image", "output_folder", "prompt_name",
        "prompt_version", "model_id", "dpi", "max_tokens", "temperature",
        "top_p", "priority", "route_class", "expected_language",
        "formula_region_hints", "routing_reasons", "system_prompt",
        "source_identity", "crop", "evidence_file", "benchmark_only",
    }
    if set(task) != required:
        raise ValueError("Table recovery task fields differ from the schema")
    if task["schema_version"] != TASK_SCHEMA_VERSION or task["task_type"] != "chandra_table_recovery":
        raise ValueError("Unsupported table recovery task schema or type")
    run = Path(str(task["source_run_folder"])).resolve(strict=True)
    allowed = {root.resolve(strict=True) for root in trusted_roots}
    if run not in allowed:
        raise ValueError("Untrusted table recovery run")
    path_fields = ("image", "output_folder", "evidence_file")
    for field in path_fields:
        Path(str(task[field])).resolve(strict=False).relative_to(run)
    source_pdf = Path(str(task["source_pdf"])).resolve(strict=False)
    if task["priority"] != "table_recovery_benchmark":
        source_pdf.relative_to(run)
    elif not source_pdf.is_file():
        raise ValueError("Benchmark source PDF is unavailable")
    if task["dpi"] != 200 or task["prompt_name"] != "ocr_layout" or task["prompt_version"] != PROMPT_VERSION:
        raise ValueError("Table recovery must use packaged ocr_layout at 200 DPI")
    if task["max_tokens"] != 12_384 or task["temperature"] != 0 or task["top_p"] != 0.1:
        raise ValueError("Table recovery generation settings differ from policy")
    identity = task["source_identity"]
    identity_fields = {
        "document_sha256", "page_number", "page_table_number",
        "original_docling_self_ref", "final_docling_self_ref",
        "bounding_boxes", "bounding_box_sha256", "identity_sha256",
    }
    if not isinstance(identity, dict) or set(identity) != identity_fields:
        raise ValueError("Table recovery source identity is invalid")
    stable_identity = {
        key: identity[key]
        for key in (
            "document_sha256", "page_number", "page_table_number",
            "original_docling_self_ref", "bounding_boxes",
        )
    }
    if (
        not re.fullmatch(r"[0-9a-f]{64}", str(identity["document_sha256"]))
        or canonical_digest(identity["bounding_boxes"])
        != identity["bounding_box_sha256"]
        or canonical_digest(stable_identity) != identity["identity_sha256"]
    ):
        raise ValueError("Table recovery source identity digests do not match")
    if type(task["benchmark_only"]) is not bool or not isinstance(task["crop"], dict):
        raise ValueError("Table recovery benchmark and crop fields are invalid")
    image_path = Path(str(task["image"]))
    if (
        image_path.suffix.casefold() != ".png"
        or not image_path.is_file()
        or hashlib.sha256(image_path.read_bytes()).hexdigest()
        != task["crop"].get("crop_sha256")
    ):
        raise ValueError("Table recovery crop digest does not match the PNG")
    return dict(task)


def _run_tesseract_tsv(image_path: Path, languages: list[str]) -> tuple[str, str | None]:
    """Return raw TSV evidence; failures are retained and fail closed later."""

    command = [
        "tesseract", str(image_path), "stdout", "-l", "+".join(languages),
        "--dpi", "200", "tsv",
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8",
            errors="replace", check=False, timeout=180,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return "", f"{type(error).__name__}: {error}"
    if completed.returncode:
        return "", f"tesseract exited {completed.returncode}: {completed.stderr.strip()}"
    return completed.stdout, None


def build_shadow_tasks(
    canonical_tables: list[dict[str, Any]],
    pdf_path: Path,
    output_folder: Path,
    inspection: dict[str, Any],
    languages: list[str],
    *,
    strategy: str = "expanded",
    margin_points: float = 12.0,
    benchmark_only_ids: set[str] | None = None,
    work_root: Path | None = None,
    identity_overrides: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Render recovery inputs and evidence for weak or benchmark-only tables."""

    if strategy not in CROP_STRATEGIES:
        raise ValueError(f"Unsupported crop strategy: {strategy}")
    benchmark_only_ids = benchmark_only_ids or set()
    identity_overrides = identity_overrides or {}
    root = work_root or output_folder / ".table-recovery"
    source_sha256 = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    inspection_pages = {
        int(page["page_number"]): page for page in inspection.get("pages") or []
    }
    page_ordinals: dict[int, int] = defaultdict(int)
    drawings_by_page: dict[int, list[dict[str, Any]]] = {}
    tasks: list[dict[str, Any]] = []
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf
    with pymupdf.open(pdf_path) as document:
        for table in canonical_tables:
            page_number = int(table.get("page_number", 0) or 0)
            page_ordinals[page_number] += 1
            ordinal = page_ordinals[page_number]
            provisional = table_source_identity(
                table, source_sha256, ordinal
            )
            provisional = copy.deepcopy(
                identity_overrides.get(str(table.get("table_id") or ""), provisional)
            )
            ordinal = int(provisional.get("page_table_number") or ordinal)
            benchmark_only = provisional["identity_sha256"] in benchmark_only_ids
            status = str((table.get("quality") or {}).get("status") or "")
            if not table_is_recovery_eligible(
                table, benchmark_only=benchmark_only
            ):
                continue
            boxes = normalized_boxes(table)
            if not boxes or page_number < 1 or page_number > len(document):
                continue
            page = document[page_number - 1]
            page_info = inspection_pages.get(page_number, {})
            width = float(page_info.get("width") or page.rect.width)
            height = float(page_info.get("height") or page.rect.height)
            rotation = int(page_info.get("rotation") or page.rotation or 0)
            combined = {
                "left": min(box["left"] for box in boxes),
                "top": min(box["top"] for box in boxes),
                "right": max(box["right"] for box in boxes),
                "bottom": max(box["bottom"] for box in boxes),
                "coordinate_origin": boxes[0]["coordinate_origin"],
            }
            geometry = crop_geometry(
                combined, width, height, strategy=strategy,
                margin_points=margin_points, rotation=rotation,
            )
            case_id = (
                f"p{page_number:04d}-t{ordinal:02d}-"
                f"{provisional['identity_sha256'][:12]}"
            )
            crop_path = root / "artifacts" / "crops" / f"{case_id}.png"
            crop = render_crop(pdf_path, page_number, geometry, crop_path)
            if page_number not in drawings_by_page:
                drawings_by_page[page_number] = page_drawings(page)
            evidence, tsv = collect_table_evidence(
                page, crop, crop_path, languages, inspection, page_number,
                drawings=drawings_by_page[page_number],
            )
            evidence["source_identity"] = provisional
            evidence_folder = root / "artifacts" / "evidence"
            evidence_folder.mkdir(parents=True, exist_ok=True)
            tsv_path = evidence_folder / f"{case_id}.tsv"
            json_path = evidence_folder / f"{case_id}.json"
            tsv_path.write_text(tsv, encoding="utf-8")
            json_path.write_text(
                json.dumps(evidence, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            tasks.append({
                "schema_version": TASK_SCHEMA_VERSION,
                "task_type": "chandra_table_recovery",
                "source_run_folder": str(output_folder),
                "source_pdf": str(output_folder / "source.pdf"),
                "page_number": page_number,
                "image": str(crop_path),
                "output_folder": str(root / "results" / case_id),
                "prompt_name": "ocr_layout",
                "prompt_version": PROMPT_VERSION,
                "model_id": "datalab-to/chandra-ocr-2",
                "dpi": 200,
                "max_tokens": 12_384,
                "temperature": 0,
                "top_p": 0.1,
                "priority": "table_recovery_shadow",
                "route_class": "table_crop",
                "expected_language": "unknown",
                "formula_region_hints": [],
                "routing_reasons": [f"table_quality_{status}"],
                "system_prompt": (
                    "Perform faithful layout-preserving OCR of this table crop. "
                    "Return the native Chandra Table HTML with all empty cells, "
                    "headers, row spans, and column spans. Do not invent content."
                ),
                "source_identity": provisional,
                "crop": crop,
                "evidence_file": str(json_path),
                "benchmark_only": benchmark_only,
            })
    return tasks


def review_candidate_parts(
    original: dict[str, Any],
    result: dict[str, Any] | None,
    identity: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build review-only candidates for multi-table output; never compared or applied."""

    if not result or result.get("status") != "success":
        return []
    if (result.get("table_parse") or {}).get("status") != "multi_table":
        return []
    parts = []
    for block in result.get("table_blocks") or []:
        try:
            parts.append(candidate_table(original, block["table"], identity, block=block))
        except (KeyError, TypeError, ValueError):
            return []
    return parts


def build_shadow_report(
    canonical_tables: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare available shadow results without modifying canonical tables."""

    by_digest = {
        str((task.get("source_identity") or {}).get("identity_sha256")): task
        for task in tasks
        if task.get("task_type") == "chandra_table_recovery"
    }
    comparator = TableRecoveryComparator()
    cases = []
    page_ordinals: dict[int, int] = defaultdict(int)
    for original in canonical_tables:
        page = int(original.get("page_number", 0) or 0)
        page_ordinals[page] += 1
        for digest, task in by_digest.items():
            identity = task["source_identity"]
            if (
                int(identity.get("page_number", 0)) != page
                or int(identity.get("page_table_number", 0)) != page_ordinals[page]
            ):
                continue
            result_path = Path(task["output_folder"]) / "result.json"
            result = (
                json.loads(result_path.read_text(encoding="utf-8"))
                if result_path.is_file() else None
            )
            evidence_path = Path(task["evidence_file"])
            evidence = (
                json.loads(evidence_path.read_text(encoding="utf-8"))
                if evidence_path.is_file() else None
            )
            candidate = None
            if result and result.get("status") == "success" and isinstance(result.get("table"), dict):
                try:
                    candidate = candidate_table(original, result["table"], identity)
                except (KeyError, TypeError, ValueError):
                    candidate = None
            candidate_parts = review_candidate_parts(original, result, identity)
            current_identity = table_source_identity(
                original,
                str(identity.get("document_sha256") or ""),
                page_ordinals[page],
                original_self_ref=str(
                    identity.get("original_docling_self_ref") or ""
                ),
                final_self_ref=str(
                    (original.get("source") or {}).get("self_ref") or ""
                ),
            )
            comparison = comparator.compare(
                original, candidate, task, result, evidence, current_identity
            )
            cases.append({
                "identity_sha256": digest,
                "table_id": original.get("table_id"),
                "original_quality": original.get("quality"),
                "candidate_quality": candidate.get("quality") if candidate else None,
                "comparison": comparison,
                "candidate": candidate,
                "candidate_parts": candidate_parts,
                "table_parse": (result or {}).get("table_parse"),
                "context_blocks": (result or {}).get("context_blocks") or [],
                "routing_signals": (evidence or {}).get("routing_signals"),
                "result_status": str((result or {}).get("status") or "missing"),
            })
            break
    return {
        "schema_version": "chandra-table-recovery-shadow-report-1.0",
        "mode": "shadow",
        "applied_replacement_count": 0,
        "case_count": len(cases),
        "cases": cases,
    }
