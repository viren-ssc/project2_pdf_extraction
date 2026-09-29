"""Location-aware proofs for shadow Chandra table recovery (Stage 5B-2).

Runs only for hard-table recovery candidates that already have evidence 1.2.
Every check fails closed: missing or ambiguous geometry yields no proof and
never relaxes a comparator gate. Proofs can only explain a difference from the
original table; they never add tokens or accept unsupported values.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any

from table_recovery import _headers, normalize_tokens, table_tokens


GEOMETRY_SCHEMA_VERSION = "table-recovery-geometry-1.0"
USABLE_STATUSES = {"ok", "native_only", "tesseract_only"}
OCR_MINIMUM_CONFIDENCE = 60.0
IDENTIFIER_MINIMUM_CONFIDENCE = 80.0
NATIVE_AGREEMENT_MINIMUM = 0.8
NATIVE_AUTHORITY_COVERAGE = 0.9
MAX_MATCHES_PER_CELL = 64
TOLERANCE = 1.0


@dataclass(frozen=True)
class Word:
    index: int
    text: str
    tokens: tuple[str, ...]
    box: tuple[float, float, float, float]
    tier: str
    confidence: float | None
    line: int = -1
    position: int = -1


def _inside(inner: tuple[float, ...] | list[float], outer: tuple[float, ...] | list[float], tolerance: float = TOLERANCE) -> bool:
    return (
        inner[0] >= outer[0] - tolerance and inner[1] >= outer[1] - tolerance
        and inner[2] <= outer[2] + tolerance and inner[3] <= outer[3] + tolerance
    )


def _center(box: tuple[float, ...] | list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _center_inside(box: tuple[float, ...] | list[float], outer: tuple[float, ...] | list[float], tolerance: float = TOLERANCE) -> bool:
    x, y = _center(box)
    return outer[0] - tolerance <= x <= outer[2] + tolerance and outer[1] - tolerance <= y <= outer[3] + tolerance


def _overlap(first: tuple[float, float], second: tuple[float, float]) -> float:
    return max(0.0, min(first[1], second[1]) - max(first[0], second[0]))


def _union(boxes: list[tuple[float, ...]]) -> tuple[float, float, float, float]:
    return (
        min(box[0] for box in boxes), min(box[1] for box in boxes),
        max(box[2] for box in boxes), max(box[3] for box in boxes),
    )


def is_identifier(text: str) -> bool:
    """Numbers, dates, money, percentages, and codes all contain a digit."""

    return any(character.isdigit() for character in text)


def _identifier_pieces(text: str) -> list[str]:
    """Whitespace-separated pieces containing a digit, keeping signs, currency, and percent."""

    return [
        piece for piece in unicodedata.normalize("NFKC", text).casefold().split()
        if is_identifier(piece)
    ]


def original_cell_box(cell: dict[str, Any], page_height: float) -> tuple[float, float, float, float] | None:
    """Return a Docling cell box in the upright top-left page frame."""

    box = cell.get("bounding_box")
    if not isinstance(box, dict):
        return None
    try:
        left, right = sorted((float(box["left"]), float(box["right"])))
        top, bottom = float(box["top"]), float(box["bottom"])
    except (KeyError, TypeError, ValueError):
        return None
    if str(box.get("coordinate_origin") or "TOPLEFT").upper() == "BOTTOMLEFT":
        top, bottom = page_height - max(top, bottom), page_height - min(top, bottom)
    else:
        top, bottom = sorted((top, bottom))
    return (left, top, right, bottom)


def _on_ruling(box: tuple[float, ...], evidence: dict[str, Any]) -> bool:
    """Whether a tokenless mark such as '|' coincides with a drawn table line."""

    x, y = _center(box)
    for ruling in evidence.get("rulings") or []:
        left, top, right, bottom = ruling["box"]
        if left - 3 <= x <= right + 3 and top - 3 <= y <= bottom + 3:
            return True
    for left, top, right, bottom in evidence.get("cell_rectangles") or []:
        near_vertical = min(abs(x - left), abs(x - right)) <= 3 and top - 3 <= y <= bottom + 3
        near_horizontal = min(abs(y - top), abs(y - bottom)) <= 3 and left - 3 <= x <= right + 3
        if near_vertical or near_horizontal:
            return True
    return False


def source_words(evidence: dict[str, Any]) -> dict[str, Any]:
    """Build tiered source words and localized uncertain regions, or a failure status."""

    geometry = evidence.get("geometry") or {}
    status = str(geometry.get("status") or "missing")
    if status not in USABLE_STATUSES:
        return {"status": status}
    native_boxes = [tuple(word["box"]) for word in evidence.get("native_words") or [] if word.get("box")]
    words: list[Word] = []
    for word in evidence.get("native_words") or []:
        tokens = tuple(word.get("tokens") or normalize_tokens(word["text"]))
        if word.get("box") and tokens:
            words.append(Word(len(words), word["text"], tokens, tuple(word["box"]), "native", None))
    agreements = disagreements = 0
    for word in evidence.get("tesseract_words") or []:
        box = word.get("page_box")
        tokens = tuple(word.get("tokens") or ())
        if not box or not tokens or float(word.get("confidence") or 0) < OCR_MINIMUM_CONFIDENCE:
            continue
        covering = [
            native for native in evidence.get("native_words") or []
            if native.get("box") and _center_inside(box, native["box"])
        ]
        if covering:
            if any(tuple(native.get("tokens") or ()) == tokens for native in covering):
                agreements += 1
            else:
                disagreements += 1
            continue
        words.append(Word(len(words), word["text"], tokens, tuple(box), "ocr", float(word["confidence"])))
    compared = agreements + disagreements
    if compared and agreements / compared < NATIVE_AGREEMENT_MINIMUM:
        return {"status": "native_ocr_conflict"}
    confident_ocr = [
        word for word in evidence.get("tesseract_words") or []
        if word.get("page_box") and word.get("tokens")
    ]
    native_covered = sum(
        any(_center_inside(word["page_box"], box) for box in native_boxes) for word in confident_ocr
    )
    uncertain: list[tuple[float, float, float, float]] = []
    for word in evidence.get("tesseract_low_confidence_words") or []:
        box = word.get("page_box")
        if not box:
            return {"status": "low_confidence_without_geometry"}
        if any(_center_inside(box, native) for native in native_boxes):
            continue
        if not word.get("tokens") and _on_ruling(tuple(box), evidence):
            continue
        uncertain.append(tuple(box))
    _assign_lines(words)
    by_index = {word.index: word for word in words}
    return {
        "status": "ok",
        "words": [by_index[index] for index in range(len(words))],
        "uncertain_regions": uncertain,
        "native_authoritative": bool(native_boxes) and (
            not confident_ocr or native_covered / len(confident_ocr) >= NATIVE_AUTHORITY_COVERAGE
        ),
        "native_ocr_agreement": round(agreements / compared, 4) if compared else None,
    }


def _assign_lines(words: list[Word]) -> None:
    """Group words into visual lines by vertical overlap, left to right."""

    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda item: (_center(item.box)[1], item.box[0])):
        height = word.box[3] - word.box[1]
        for line in lines:
            top = min(item.box[1] for item in line)
            bottom = max(item.box[3] for item in line)
            reference = min(height, bottom - top)
            if _overlap((word.box[1], word.box[3]), (top, bottom)) >= 0.5 * reference:
                line.append(word)
                break
        else:
            lines.append([word])
    lines.sort(key=lambda line: min(item.box[1] for item in line))
    for line_number, line in enumerate(lines):
        for position, word in enumerate(sorted(line, key=lambda item: item.box[0])):
            words[word.index] = Word(
                word.index, word.text, word.tokens, word.box, word.tier,
                word.confidence, line_number, position,
            )


def _cell_tokens(cell: dict[str, Any]) -> tuple[str, ...]:
    return tuple(normalize_tokens(str(cell.get("text") or "")))


def _cell_matches(tokens: tuple[str, ...], words: list[Word]) -> list[tuple[int, ...]]:
    """Find ordered word sequences spelling a cell, allowing wraps within its column."""

    lines: dict[int, list[Word]] = {}
    for word in words:
        lines.setdefault(word.line, []).append(word)
    for line in lines.values():
        line.sort(key=lambda item: item.position)
    matches: list[tuple[int, ...]] = []

    def followers(sequence: list[Word]) -> list[Word]:
        last = sequence[-1]
        line = lines[last.line]
        result = [line[last.position + 1]] if last.position + 1 < len(line) else []
        next_line = lines.get(last.line + 1)
        if next_line:
            band = (min(word.box[0] for word in sequence), max(word.box[2] for word in sequence))
            gap = min(word.box[1] for word in next_line) - max(word.box[3] for word in line)
            height = last.box[3] - last.box[1]
            wrapped = [
                word for word in next_line
                if _overlap((word.box[0], word.box[2]), (band[0] - 2, band[1] + 2)) > 0
                and word.box[0] >= band[0] - 2 * height
            ]
            if wrapped and gap <= height:
                result.append(wrapped[0])
        return result

    def extend(sequence: list[Word], remaining: tuple[str, ...]) -> None:
        if len(matches) > MAX_MATCHES_PER_CELL:
            return
        if not remaining:
            matches.append(tuple(word.index for word in sequence))
            return
        for word in followers(sequence):
            if remaining[:len(word.tokens)] == word.tokens:
                extend([*sequence, word], remaining[len(word.tokens):])

    for word in words:
        if tokens[:len(word.tokens)] == word.tokens:
            extend([word], tokens[len(word.tokens):])
    return sorted(set(matches))


def map_cells(candidate: dict[str, Any], words: list[Word]) -> dict[str, Any]:
    """Uniquely assign every non-empty candidate cell to disjoint source words."""

    cells = candidate.get("cells") or []
    options: dict[int, list[tuple[int, ...]]] = {}
    for index, cell in enumerate(cells):
        tokens = _cell_tokens(cell)
        if tokens:
            options[index] = _cell_matches(tokens, words)
    by_index = {word.index: word for word in words}

    def box_of(match: tuple[int, ...]) -> tuple[float, float, float, float]:
        return _union([by_index[index].box for index in match])

    def first_line(match: tuple[int, ...]) -> tuple[float, float]:
        line = min(by_index[index].line for index in match)
        boxes = [by_index[index].box for index in match if by_index[index].line == line]
        return (min(box[1] for box in boxes), max(box[3] for box in boxes))

    changed = True
    while changed:
        changed = False
        fixed = {index: values[0] for index, values in options.items() if len(values) == 1}
        used = Counter(word for match in fixed.values() for word in match)
        for index, values in options.items():
            if len(values) < 2:
                continue
            cell = cells[index]
            row_bands = [
                first_line(match) for other, match in fixed.items()
                if cells[other]["row_start"] == cell["row_start"] and cells[other]["row_span"] == 1
            ]
            column_bands = [
                (box_of(match)[0], box_of(match)[2]) for other, match in fixed.items()
                if cells[other]["column_start"] == cell["column_start"] and cells[other]["column_span"] == 1
            ]
            kept = [
                match for match in values
                if not any(used[word] for word in match)
                and all(_overlap(first_line(match), band) > 0 for band in row_bands)
                and all(_overlap((box_of(match)[0], box_of(match)[2]), band) > 0 for band in column_bands)
            ]
            if kept != values and kept:
                options[index] = kept
                changed = True
    mapped: dict[int, dict[str, Any]] = {}
    unmapped, ambiguous = [], []
    for index, values in options.items():
        if not values:
            unmapped.append(index)
        elif len(values) > 1:
            ambiguous.append(index)
        else:
            match = values[0]
            mapped[index] = {
                "words": list(match),
                "box": list(box_of(match)),
                "first_line": list(first_line(match)),
                "lines": sorted({by_index[word].line for word in match}),
                "tiers": sorted({by_index[word].tier for word in match}),
            }
    reuse = Counter(word for item in mapped.values() for word in item["words"])
    reused = sorted(
        index for index, item in mapped.items() if any(reuse[word] > 1 for word in item["words"])
    )
    complete = not unmapped and not ambiguous and not reused
    return {
        "status": "complete" if complete else "incomplete",
        "cells": mapped,
        "unmapped": sorted(unmapped),
        "ambiguous": sorted(ambiguous),
        "reused_words": reused,
    }


def hard_violations(
    candidate: dict[str, Any],
    mapping: dict[str, Any],
    words: list[Word],
    evidence: dict[str, Any],
) -> list[str]:
    """Return geometry contradictions that must reject a candidate outright."""

    cells = candidate.get("cells") or []
    mapped = mapping["cells"]
    by_index = {word.index: word for word in words}
    reasons: list[str] = []
    single = {
        index: item for index, item in mapped.items()
        if cells[index]["row_span"] == 1 and cells[index]["column_span"] == 1
    }
    for index, item in single.items():
        for other, other_item in single.items():
            if other <= index:
                continue
            same_row = cells[index]["row_start"] == cells[other]["row_start"]
            same_column = cells[index]["column_start"] == cells[other]["column_start"]
            if same_row and not same_column:
                left, right = (item, other_item) if cells[index]["column_start"] < cells[other]["column_start"] else (other_item, item)
                if _center(left["box"])[0] >= _center(right["box"])[0]:
                    reasons.append("cell_order_contradicts_source")
            if same_column and not same_row:
                upper, lower = (item, other_item) if cells[index]["row_start"] < cells[other]["row_start"] else (other_item, item)
                if lower["first_line"][0] < upper["first_line"][1] - TOLERANCE:
                    reasons.append("cell_order_contradicts_source")
                adjacent = abs(cells[index]["row_start"] - cells[other]["row_start"]) == 1
                if adjacent and set(item["lines"]) & set(other_item["lines"]):
                    reasons.append("row_split_not_source_grounded")
                if adjacent and any(
                    _inside(item["box"], rectangle) and _inside(other_item["box"], rectangle)
                    for rectangle in evidence.get("cell_rectangles") or []
                ):
                    reasons.append("row_split_not_source_grounded")
    rows: dict[int, list[dict[str, Any]]] = {}
    for index, item in single.items():
        if not cells[index].get("is_column_header"):
            rows.setdefault(cells[index]["row_start"], []).append(item)
    for items in rows.values():
        bands = [item["first_line"] for item in items]
        if max(band[0] for band in bands) > min(band[1] for band in bands) + TOLERANCE:
            reasons.append("row_incoherent_with_source")
    for index, item in mapped.items():
        text = str(cells[index].get("text") or "")
        if not is_identifier(text):
            continue
        source = " ".join(by_index[word].text for word in item["words"])
        weak_ocr = any(
            by_index[word].tier == "ocr" and (by_index[word].confidence or 0) < IDENTIFIER_MINIMUM_CONFIDENCE
            for word in item["words"] if is_identifier(by_index[word].text)
        )
        if _identifier_pieces(text) != _identifier_pieces(source) or weak_ocr:
            reasons.append("identifier_mismatch")
    reasons.extend(_empty_cells_with_text(candidate, mapping, words))
    return list(dict.fromkeys(reasons))


def _empty_cells_with_text(candidate: dict[str, Any], mapping: dict[str, Any], words: list[Word]) -> list[str]:
    cells = candidate.get("cells") or []
    mapped = mapping["cells"]
    row_bands: dict[int, list[float]] = {}
    column_bands: dict[int, list[float]] = {}
    for index, item in mapped.items():
        cell = cells[index]
        if cell["row_span"] == 1:
            band = row_bands.setdefault(cell["row_start"], list(item["first_line"]))
            band[0], band[1] = min(band[0], item["first_line"][0]), max(band[1], item["first_line"][1])
        if cell["column_span"] == 1:
            band = column_bands.setdefault(cell["column_start"], [item["box"][0], item["box"][2]])
            band[0], band[1] = min(band[0], item["box"][0]), max(band[1], item["box"][2])
    used = {word for item in mapped.values() for word in item["words"]}
    for cell in cells:
        if _cell_tokens(cell) or cell["row_span"] != 1 or cell["column_span"] != 1:
            continue
        row = row_bands.get(cell["row_start"])
        column = column_bands.get(cell["column_start"])
        if not row or not column:
            continue
        if any(
            word.index not in used
            and column[0] <= _center(word.box)[0] <= column[1]
            and row[0] <= _center(word.box)[1] <= row[1]
            for word in words
        ):
            return ["empty_cell_contains_source_text"]
    return []


def _row_signature(cells: list[dict[str, Any]], row: int) -> tuple[tuple[int, int, tuple[str, ...]], ...]:
    return tuple(sorted(
        (int(cell["column_start"]), int(cell["column_end"]), _cell_tokens(cell))
        for cell in cells
        if int(cell["row_start"]) == row and _cell_tokens(cell)
    ))


def _vector_boundary(boxes: list[tuple[float, ...]], neighbours: list[tuple[float, ...]], evidence: dict[str, Any]) -> bool:
    """Prove the boxes share one drawn cell that excludes the neighbouring rows' labels."""

    for rectangle in evidence.get("cell_rectangles") or []:
        if all(_inside(box, rectangle) for box in boxes) and not any(
            _center_inside(box, rectangle, 0.0) for box in neighbours
        ):
            return True
    horizontal = [
        ruling["box"] for ruling in evidence.get("rulings") or []
        if ruling.get("orientation") == "horizontal"
    ]
    if not horizontal:
        return False
    x = _center(boxes[0])[0]
    crossing = sorted(
        (box[1] + box[3]) / 2 for box in horizontal if box[0] - TOLERANCE <= x <= box[2] + TOLERANCE
    )
    top, bottom = min(box[1] for box in boxes), max(box[3] for box in boxes)
    above = [y for y in crossing if y <= top + TOLERANCE]
    below = [y for y in crossing if y >= bottom - TOLERANCE]
    between = [
        y for y in crossing
        if any(first[3] - TOLERANCE < y < second[1] + TOLERANCE for first, second in zip(boxes, boxes[1:]))
    ]
    if not above or not below or between:
        return False
    return not any(above[-1] <= _center(box)[1] <= below[0] for box in neighbours)


def split_row_join_proof(
    original: dict[str, Any],
    candidate: dict[str, Any],
    mapping: dict[str, Any],
    words: list[Word],
    evidence: dict[str, Any],
) -> dict[str, Any]:
    """Prove candidate rows equal the original except for vector-bounded split-row joins."""

    if int(original.get("column_count", 0)) != int(candidate.get("column_count", 0)):
        return {"proven": False, "reason": "column_count_differs"}
    if any(int(cell.get("row_span", 1)) > 1 for cell in (original.get("cells") or []) + (candidate.get("cells") or []) if _cell_tokens(cell)):
        return {"proven": False, "reason": "row_spans_present"}
    page_height = float((evidence.get("geometry") or {}).get("page_height") or 0)
    original_cells = original.get("cells") or []
    candidate_cells = candidate.get("cells") or []
    original_rows = [row for row in range(int(original.get("row_count", 0))) if _row_signature(original_cells, row)]
    candidate_rows = [row for row in range(int(candidate.get("row_count", 0))) if _row_signature(candidate_cells, row)]
    joins: list[dict[str, Any]] = []
    i = j = 0
    while i < len(candidate_rows) and j < len(original_rows):
        wanted = _row_signature(candidate_cells, candidate_rows[i])
        if wanted == _row_signature(original_cells, original_rows[j]):
            i, j = i + 1, j + 1
            continue
        join = None
        for size in range(2, 5):
            rows = original_rows[j:j + size]
            if len(rows) < size or rows[-1] - rows[0] != size - 1:
                break
            continuation = [_row_signature(original_cells, row) for row in rows[1:]]
            if any(len(signature) != 1 for signature in continuation):
                break
            span = continuation[0][0][:2]
            if any(signature[0][:2] != span for signature in continuation):
                break
            head = list(_row_signature(original_cells, rows[0]))
            labels = [item for item in head if item[:2] == span]
            if len(labels) != 1:
                break
            merged_tokens = labels[0][2] + tuple(token for signature in continuation for token in signature[0][2])
            merged = tuple(sorted([item for item in head if item[:2] != span] + [(*span, merged_tokens)]))
            if merged == wanted:
                join = {"candidate_row": candidate_rows[i], "original_rows": rows, "columns": list(span)}
                break
        if join is None:
            return {"proven": False, "reason": "rows_not_explained_by_joins"}
        joins.append(join)
        i, j = i + 1, j + len(join["original_rows"])
    if i != len(candidate_rows) or j != len(original_rows):
        return {"proven": False, "reason": "rows_not_explained_by_joins"}
    if not joins:
        return {"proven": False, "reason": "no_joins"}
    for join in joins:
        failure = _verify_join(join, original_cells, candidate_cells, mapping, words, evidence, page_height)
        if failure:
            return {"proven": False, "reason": failure, "joins": joins}
    return {"proven": True, "type": "split_row_join", "joins": joins}


def _verify_join(
    join: dict[str, Any],
    original_cells: list[dict[str, Any]],
    candidate_cells: list[dict[str, Any]],
    mapping: dict[str, Any],
    words: list[Word],
    evidence: dict[str, Any],
    page_height: float,
) -> str | None:
    start, end = join["columns"]
    rows = join["original_rows"]

    def label_box(row: int) -> tuple[float, float, float, float] | None:
        for cell in original_cells:
            if cell["row_start"] == row and cell["column_start"] == start and _cell_tokens(cell):
                return original_cell_box(cell, page_height)
        return None

    boxes = [label_box(row) for row in rows]
    if any(box is None for box in boxes):
        return "original_cell_geometry_missing"
    neighbours = [box for box in (label_box(rows[0] - 1), label_box(rows[-1] + 1)) if box]
    if not _vector_boundary(boxes, neighbours, evidence):
        return "no_vector_cell_boundary"
    bounds = _union(boxes)
    joined_index = next(
        (
            index for index, cell in enumerate(candidate_cells)
            if cell["row_start"] == join["candidate_row"] and cell["column_start"] == start
        ),
        None,
    )
    if joined_index is None or joined_index not in mapping["cells"]:
        return "joined_cell_unmapped"
    joined = mapping["cells"][joined_index]
    first = boxes[0]
    # Docling cell boxes are tighter than font boxes, so allow half a line height.
    if not _inside(joined["box"], bounds, 0.5 * (first[3] - first[1]) + TOLERANCE):
        return "joined_cell_outside_original_lines"
    for index, cell in enumerate(candidate_cells):
        if cell["row_start"] != join["candidate_row"] or index == joined_index or not _cell_tokens(cell):
            continue
        item = mapping["cells"].get(index)
        if item is None:
            return "joined_row_value_unmapped"
        if _overlap((item["first_line"][0], item["first_line"][1]), (first[1], first[3])) <= 0:
            return "joined_row_value_not_on_first_line"
    for box in boxes[1:]:
        if any(
            (box[1] <= _center(word.box)[1] <= box[3])
            and not (bounds[0] - TOLERANCE <= _center(word.box)[0] <= bounds[2] + TOLERANCE)
            for word in words
        ):
            return "continuation_line_has_other_values"
    return None


def header_proof(
    original: dict[str, Any],
    candidate: dict[str, Any],
    mapping: dict[str, Any],
    words: list[Word],
    evidence: dict[str, Any],
) -> dict[str, Any]:
    """Verify candidate headers and values spatially and excuse disproven original headers."""

    cells = candidate.get("cells") or []
    mapped = mapping["cells"]
    page_height = float((evidence.get("geometry") or {}).get("page_height") or 0)
    headers = [index for index, cell in enumerate(cells) if cell.get("is_column_header") and index in mapped]
    data = [
        index for index, cell in enumerate(cells)
        if index in mapped and not cell.get("is_column_header") and not cell.get("is_row_section")
    ]
    result: dict[str, Any] = {"values_grounded": None, "missing_headers_excused": None}
    data_top = min((mapped[index]["box"][1] for index in data), default=None)
    if headers:
        header_bottom = max(mapped[index]["box"][3] for index in headers)
        if data_top is not None and header_bottom > data_top + TOLERANCE:
            result["values_grounded"] = False
            result["reason"] = "header_band_overlaps_data"
        else:
            result["values_grounded"], reason = _values_under_headers(cells, mapped, headers, data)
            if reason:
                result["reason"] = reason
    candidate_headers = Counter(_headers(candidate))
    used_by = {word: index for index, item in mapped.items() for word in item["words"]}
    missing_excused = True
    disproven_column_headers = 0
    for cell in original.get("cells") or []:
        if not (cell.get("is_column_header") or cell.get("is_row_header")):
            continue
        key = (" ".join(normalize_tokens(str(cell.get("text") or ""))), int(cell.get("column_start", 0)), int(cell.get("column_end", 0)))
        if candidate_headers[key] > 0:
            candidate_headers[key] -= 1
            continue
        box = original_cell_box(cell, page_height)
        inside = [word for word in words if box and _center_inside(word.box, box)]
        if not box or not inside or any(word.index not in used_by for word in inside):
            missing_excused = False
            break
        in_data_band = bool(headers) and data_top is not None and box[1] >= data_top - TOLERANCE
        demoted = False
        for word in inside:
            target = cells[used_by[word.index]]
            if target.get("is_column_header"):
                continue
            same_column = int(target["column_start"]) == int(cell.get("column_start", -1))
            if not ((cell.get("is_row_header") and same_column) or in_data_band):
                missing_excused = False
                break
            demoted = demoted or bool(cell.get("is_column_header") and in_data_band)
        if not missing_excused:
            break
        disproven_column_headers += int(demoted)
    result["missing_headers_excused"] = missing_excused
    result["disproven_column_headers"] = disproven_column_headers
    return result


def _values_under_headers(
    cells: list[dict[str, Any]],
    mapped: dict[int, dict[str, Any]],
    headers: list[int],
    data: list[int],
) -> tuple[bool, str | None]:
    leaves: dict[int, int] = {}
    for column in range(max(int(cell["column_end"]) for cell in cells)):
        covering = [
            index for index in headers
            if cells[index]["column_start"] <= column < cells[index]["column_end"]
        ]
        if covering:
            leaves[column] = max(covering, key=lambda index: cells[index]["row_start"])
    leaf_cells = sorted(set(leaves.values()), key=lambda index: cells[index]["column_start"])
    centers = [_center(mapped[index]["box"])[0] for index in leaf_cells]
    if any(first >= second for first, second in zip(centers, centers[1:])):
        return False, "header_order_contradicts_source"
    for index in headers:
        children = {leaves[column] for column in range(cells[index]["column_start"], cells[index]["column_end"]) if column in leaves} - {index}
        parent = mapped[index]["box"]
        if any(_overlap((parent[0], parent[2]), (mapped[child]["box"][0], mapped[child]["box"][2])) <= 0 for child in children):
            return False, "parent_header_does_not_cover_children"
    for index in data:
        own = {leaves[column] for column in range(cells[index]["column_start"], cells[index]["column_end"]) if column in leaves}
        if not own:
            continue
        box = mapped[index]["box"]
        span = (box[0], box[2])
        own_overlap = max(_overlap(span, (mapped[leaf]["box"][0], mapped[leaf]["box"][2])) for leaf in own)
        if own_overlap <= 0:
            return False, "value_not_under_header"
        if any(
            _overlap(span, (mapped[leaf]["box"][0], mapped[leaf]["box"][2])) > own_overlap
            for leaf in set(leaves.values()) - own
        ):
            return False, "value_closer_to_other_header"
    return True, None


def _changed_cells(original: dict[str, Any], candidate: dict[str, Any]) -> list[int]:
    available = Counter(
        (int(cell["column_start"]), int(cell["column_end"]), _cell_tokens(cell))
        for cell in original.get("cells") or [] if _cell_tokens(cell)
    )
    changed = []
    for index, cell in enumerate(candidate.get("cells") or []):
        key = (int(cell["column_start"]), int(cell["column_end"]), _cell_tokens(cell))
        if not key[2]:
            continue
        if available[key]:
            available[key] -= 1
        else:
            changed.append(index)
    return changed


def analyze_candidate(
    original: dict[str, Any], candidate: dict[str, Any], evidence: dict[str, Any]
) -> dict[str, Any]:
    """Run every geometry check; the result only feeds ``revise_reasons``."""

    sources = source_words(evidence)
    if sources["status"] != "ok":
        return {"schema_version": GEOMETRY_SCHEMA_VERSION, "status": sources["status"]}
    words = sources["words"]
    mapping = map_cells(candidate, words)
    analysis: dict[str, Any] = {
        "schema_version": GEOMETRY_SCHEMA_VERSION,
        "status": "ok" if mapping["status"] == "complete" else "cell_mapping_incomplete",
        "mapping": {key: mapping[key] for key in ("status", "unmapped", "ambiguous", "reused_words")},
        "mapped_cells": len(mapping["cells"]),
        "native_authoritative": sources["native_authoritative"],
        "native_ocr_agreement": sources["native_ocr_agreement"],
        "uncertain_regions": len(sources["uncertain_regions"]),
        "hard_reasons": hard_violations(candidate, mapping, words, evidence),
    }
    if mapping["status"] != "complete":
        return analysis
    changed = _changed_cells(original, candidate)
    analysis["changed_cells"] = changed
    analysis["changed_cells_in_uncertain_regions"] = sorted(
        index for index in changed
        if any(
            _overlap((mapping["cells"][index]["box"][0], mapping["cells"][index]["box"][2]), (region[0], region[2])) > 0
            and _overlap((mapping["cells"][index]["box"][1], mapping["cells"][index]["box"][3]), (region[1], region[3])) > 0
            for region in sources["uncertain_regions"]
        )
    )
    if analysis["changed_cells_in_uncertain_regions"]:
        analysis["hard_reasons"].append("changed_cell_in_low_confidence_region")
    analysis["split_row_join"] = split_row_join_proof(original, candidate, mapping, words, evidence)
    analysis["headers"] = header_proof(original, candidate, mapping, words, evidence)
    native_tokens = Counter(evidence.get("native_tokens") or [])
    lost = table_tokens(original) - table_tokens(candidate)
    analysis["lost_tokens_contradicted_by_native"] = bool(lost) and sources["native_authoritative"] and all(
        not is_identifier(token) and native_tokens[token] == 0 for token in lost
    )
    analysis["token_multiset_equal"] = table_tokens(original) == table_tokens(candidate)
    return analysis


def revise_reasons(
    reasons: list[str],
    analysis: dict[str, Any],
    *,
    evidence: dict[str, Any],
    coverage_equal: bool,
) -> tuple[list[str], list[str]]:
    """Replace only the named original-as-truth gates when a proof explains them."""

    revised = list(reasons)
    proofs: list[str] = []
    revised.extend(reason for reason in analysis.get("hard_reasons") or [] if reason not in revised)
    if analysis.get("status") != "ok" or analysis.get("hard_reasons"):
        return revised, proofs

    def waive(reason: str, proof: str) -> None:
        if reason in revised:
            revised.remove(reason)
            proofs.append(f"{reason}:{proof}")

    if (evidence.get("native_words") or not evidence.get("tesseract_error")) and evidence.get("grounded_tokens"):
        waive("missing_or_uncertain_source_evidence", "localized_uncertainty")
    headers = analysis.get("headers") or {}
    if headers.get("missing_headers_excused") and headers.get("values_grounded") is not False:
        waive("header_loss_or_rearrangement", "spatial_header_grounding")
    header_correction = bool(headers.get("values_grounded")) and headers.get("missing_headers_excused")
    if header_correction:
        waive("shared_value_moved_beneath_different_header", "values_under_spatial_headers")
    if analysis.get("lost_tokens_contradicted_by_native"):
        waive("source_token_loss_relative_to_original", "native_text_contradicts_original")
    split = (analysis.get("split_row_join") or {}).get("proven")
    header_change = (
        header_correction and analysis.get("token_multiset_equal")
        and headers.get("disproven_column_headers", 0) > 0
    )
    if coverage_equal and (split or header_change):
        waive(
            "source_token_coverage_not_strictly_greater",
            "split_row_join" if split else "header_band_correction",
        )
    return revised, proofs


def evidence_from_layout(
    words: list[list[Any]],
    *,
    mode: str = "native",
    low_confidence_words: list[list[Any]] | None = None,
    cell_rectangles: list[list[float]] | None = None,
    page: dict[str, float],
    table_box: list[float],
) -> dict[str, Any]:
    """Build evidence 1.2 from known word boxes, for regression fixtures without a PDF."""

    from table_recovery import add_geometry_evidence, evidence_from_sources

    header = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
    rows = [header]
    ocr_words = [(*word, 95) for word in words] if mode == "tesseract" else []
    for number, (text, left, top, right, bottom, confidence) in enumerate(
        [*ocr_words, *[tuple(word) for word in low_confidence_words or []]], start=1
    ):
        rows.append(f"5\t1\t1\t1\t{number}\t1\t{left}\t{top}\t{right - left}\t{bottom - top}\t{confidence}\t{text}")
    native = [] if mode == "tesseract" else [
        {"text": text, "box": [left, top, right, bottom]} for text, left, top, right, bottom in words
    ]
    crop = {"expanded_box": [0.0, 0.0, page["width"], page["height"]], "render_dpi": 72}
    evidence = evidence_from_sources(native, "\n".join(rows) + "\n" if len(rows) > 1 else "", crop=crop)
    return add_geometry_evidence(
        evidence, rulings=[], cell_rectangles=cell_rectangles or [], table_box=table_box,
        page_width=page["width"], page_height=page["height"],
    )


def _fixture_table(value: dict[str, Any], replacements: dict[str, str], text_map: dict[str, str]) -> dict[str, Any]:
    from canonical_document import evaluate_table_quality

    cells = []
    for row in value["cells"]:
        text, row_start, row_end, column_start, column_end, role = row[:6]
        text = replacements.get(f"{row_start}:{column_start}", text_map.get(text, text))
        cell = {
            "text": text, "row_start": row_start, "row_end": row_end,
            "column_start": column_start, "column_end": column_end,
            "row_span": row_end - row_start, "column_span": column_end - column_start,
            "is_column_header": role == "column_header",
            "is_row_header": role == "row_header",
            "is_row_section": role == "row_section",
        }
        if len(row) > 6:
            left, top, right, bottom = row[6]
            cell["bounding_box"] = {
                "left": left, "top": top, "right": right, "bottom": bottom,
                "coordinate_origin": "TOPLEFT",
            }
        cells.append(cell)
    table = {
        "table_id": "fixture", "page_number": 1,
        "source": {"system": "fixture", "self_ref": "#/tables/0"},
        "bounding_boxes": [{
            "left": 5, "top": 97, "right": 255, "bottom": 180,
            "page_number": 1, "coordinate_origin": "TOPLEFT",
        }],
        "row_count": value["row_count"], "column_count": value["column_count"], "cells": cells,
    }
    table["quality"] = evaluate_table_quality(table)
    return table


def geometry_fixture_cases(fixture: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand the geometric Granite fixture set into comparator inputs."""

    cases = []
    for variant in fixture["variants"]:
        source_text = variant.get("source_text") or {}
        words = [[source_text.get(word[0], word[0]), *word[1:]] for word in fixture["words"]]
        evidence = evidence_from_layout(
            words, mode=variant.get("evidence_mode", "native"),
            low_confidence_words=variant.get("low_confidence_words"),
            cell_rectangles=fixture["cell_rectangles"],
            page=fixture["page"], table_box=fixture["table_box"],
        )
        cases.append({
            "name": variant["name"],
            "expected": variant["expected"],
            "original": _fixture_table(fixture["original"], {}, variant.get("original_text") or {}),
            "candidate": _fixture_table(
                variant.get("candidate") or fixture["genuine_candidate"],
                variant.get("replace") or {}, {},
            ),
            "evidence": evidence,
        })
    return cases
