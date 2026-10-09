"""Serialize canonical document elements into model training text.

The serializer works only on canonical elements. Tables and reliable forms use
the canonical serializers in ``canonical_document``; prose is cleaned with the
conservative line scorer in ``text_quality``. Presentation markup, anchors and
placeholders never exist here, so no rule is needed to remove them.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from canonical_document import PDF_FIELD_IS_PASSWORD, serialize_canonical_form, table_row_lines
from common import MAX_TRAINING_TEXT_CHARACTERS
from text_quality import TextQualityConfig, load_config, normalize_text, score_line


TRAINING_SERIALIZER_VERSION = "canonical-training-text-1.3"
PROSE_KINDS = {"text", "heading", "list_item"}
MATH_PATTERN = re.compile(r"\\\[.*?\\\]|\\\(.*?\\\)", re.DOTALL)
MATH_SENTINEL = "\ue000MATH{index}\ue001"
MATH_SENTINEL_PATTERN = re.compile("\ue000MATH(\\d+)\ue001")
VIEWER_BUTTON_LABELS = {
    "annuler",
    "back",
    "cancel",
    "clear",
    "close",
    "effacer",
    "fermer",
    "imprimer",
    "next",
    "previous",
    "print",
    "précédent",
    "reset",
    "retour",
    "réinitialiser",
    "soumettre",
    "submit",
    "suivant",
}
CHART_TYPE_NAMES = {
    "bar_chart": "bar chart",
    "box_plot": "box plot",
    "flow_chart": "flow chart",
    "line_chart": "line chart",
    "pie_chart": "pie chart",
    "scatter_plot": "scatter plot",
}


def _one_line(value: Any) -> str:
    return " ".join(str(value or "").split())


# ---------------------------------------------------------------------------
# Element serialization
# ---------------------------------------------------------------------------


def serialize_prose(element: dict[str, Any]) -> str:
    """Serialize one text-like element with minimal useful structure."""

    text = str(element.get("text") or "").strip()
    if not text:
        return ""
    kind = element.get("kind")
    if kind == "heading":
        level = min(max(int(element.get("level") or 2), 1), 6)
        return f"{'#' * level} {_one_line(text)}"
    if kind == "list_item":
        marker = str(element.get("marker") or "").strip() or "-"
        if text.startswith(marker):
            return text
        return f"{marker} {text}"
    if element.get("checkbox") is not None:
        return f"[{'x' if element['checkbox'] else ' '}] {text}"
    return text


def serialize_formula(element: dict[str, Any]) -> str:
    """Return verbatim LaTeX in the canonical display or inline delimiters."""

    latex = str(element.get("latex") or "")
    if not latex.strip():
        return ""
    if element.get("display", True):
        return f"\\[ {latex} \\]"
    return f"\\( {latex} \\)"


def training_visual_description(visual: dict[str, Any]) -> dict[str, Any]:
    """Select training prose without changing retained canonical descriptions.

    Granite chart summaries retain the historical valid-data publication gate.
    A pre-existing Chandra alternative remains eligible when that gate fails.
    Semantic faithfulness of model descriptions requires future validation.
    """
    description = visual.get("description") or {}
    if (description.get("source") == "granite"
            and description.get("task_type") == "chart"
            and "structured_data" in visual
            and (visual.get("structured_data") or {}).get("status") != "complete"):
        extra = str(visual.get("chandra_description") or "").strip()
        return {"source": "chandra", "task_type": "model_description", "summary": extra} if extra else {}
    return description


def serialize_visual(visual: dict[str, Any]) -> str:
    """Serialize independently validated description/data components."""

    text = _serialize_primary_visual(visual)
    extra = str(visual.get("chandra_description") or "").strip()
    description = training_visual_description(visual)
    if text and extra and description.get("source") == "granite":
        text = f"{text}\n\nAdditional description: {extra}"
    return text


def _serialize_primary_visual(visual: dict[str, Any]) -> str:
    description = training_visual_description(visual)
    structured = visual.get("structured_data") or {}
    data = str(structured.get("data") or "").strip() if structured.get("status") == "complete" else ""
    task_type = description.get("task_type") or ("chart" if data else None)
    summary = str(description.get("summary") or "").strip()
    if task_type == "chart":
        if "structured_data" not in visual:  # Legacy canonical visual.
            data = str(description.get("chart_data") or "").strip()
        if not summary and not data:
            return ""
        chart_type = CHART_TYPE_NAMES.get(
            str(visual.get("classification") or ""), "chart"
        )
        lines = [f"Chart ({chart_type})"]
        if summary:
            lines.extend(["", summary])
        if data:
            lines.extend(["", "Chart data:", data])
        return "\n".join(lines)
    if task_type in {"photograph", "map"} and summary:
        kind = "Map" if task_type == "map" else "Photograph"
        detected = str(visual.get("classification") or "").replace("_", " ").strip()
        if detected and detected.casefold() != kind.casefold():
            kind = f"{kind} ({detected})"
        return f"{kind}: {summary}"
    if task_type == "model_description" and summary:
        text = f"Figure: {summary}"
        return f"{text}\n\nChart data:\n{data}" if data else text
    return ""


def table_grid_text(table: dict[str, Any]) -> str:
    """Serialize every non-empty canonical cell once, row by row."""

    return "\n".join(["Table", "", *table_row_lines(table.get("cells") or [])]).rstrip()


def table_training_text(table: dict[str, Any]) -> tuple[str, str]:
    """Return table training text and the serialization method used.

    The canonical header-value serialization is preferred. If it would omit
    any non-empty cell (for example under overlapping header spans), the
    lossless row grid is used instead so no extracted cell text is dropped.
    """

    canonical = str(table.get("training_text") or "").strip()
    flattened = " ".join(canonical.split())
    cell_texts = [
        _one_line(cell.get("text"))
        for cell in table.get("cells") or []
        if isinstance(cell, dict) and _one_line(cell.get("text"))
    ]
    if all(text in flattened for text in cell_texts):
        return canonical, "canonical_header_value"
    return table_grid_text(table), "lossless_row_grid"


def is_viewer_button(field: dict[str, Any]) -> bool:
    """Return whether a canonical field is a document-viewer control button."""

    if field.get("field_type") != "button":
        return False
    labels = {
        _one_line(value).casefold()
        for value in (field.get("label"), field.get("value"))
        if _one_line(value)
    }
    if not labels and _one_line(field.get("name")):
        labels.add(_one_line(field.get("name")).casefold())
    return bool(labels & VIEWER_BUTTON_LABELS)


def duplicate_native_field_ids(
    form: dict[str, Any],
    prose: list[dict[str, Any]],
    serialized: dict[str, str],
    page_size: tuple[float, float],
) -> list[str]:
    """Find text values already emitted from a box contained in their widget.

    Match case-sensitive whitespace-normalized complete elements after prose
    cleaning. Missing geometry, partial text, options and passwords never match.
    Widget data and page prose are retained; only repeated training text is cut.
    """

    width, height = page_size
    if (width <= 0 or height <= 0
            or not (form.get("uncertainty") or {}).get("structure_reliable")):
        return []
    duplicates = []
    for field in form.get("fields") or []:
        if (field.get("field_type") != "text"
                or int(field.get("field_flags") or 0) & PDF_FIELD_IS_PASSWORD):
            continue
        value = _one_line(field.get("value"))
        box = field.get("bounding_box")
        if not value or not isinstance(box, dict):
            continue
        widget = [box["left"] / width, box["top"] / height,
                  box["right"] / width, box["bottom"] / height]
        for element in prose:
            text_box = element.get("bounding_box")
            if (element.get("kind") != "text"
                    or not isinstance(text_box, list) or len(text_box) != 4
                    or _one_line(serialized.get(element["element_id"])) != value):
                continue
            left, top, right, bottom = text_box
            # Strict containment avoids treating nearby or distant prose as
            # a widget appearance. No tolerance or fuzzy text matching is used.
            if (0 <= widget[0] <= left < right <= widget[2] <= 1
                    and 0 <= widget[1] <= top < bottom <= widget[3] <= 1):
                duplicates.append(str(field["field_id"]))
                break
    return duplicates


def form_training_text(
    form: dict[str, Any], duplicate_field_ids: list[str] | None = None,
) -> tuple[str, int]:
    """Serialize a reliable canonical form without viewer buttons.

    Flattened forms are not serialized: their source text is already part of
    the page text, and their field relationships are unverified. Proven native
    duplicates are omitted from training only. Returns the text and the number
    of discarded viewer buttons.
    """

    if not (form.get("uncertainty") or {}).get("structure_reliable", False):
        return "", 0
    fields = [
        field for field in (form.get("fields") or []) if isinstance(field, dict)
    ]
    discarded = sum(is_viewer_button(field) for field in fields)
    retained = [field for field in fields
                if not is_viewer_button(field)
                and field.get("field_id") not in (duplicate_field_ids or [])]
    trimmed = copy.deepcopy(form)
    trimmed["fields"] = retained
    text = serialize_canonical_form(trimmed)
    # Only a title line means no field carried a value worth training on.
    if len(text.splitlines()) <= 1:
        return "", discarded
    return text, discarded


# ---------------------------------------------------------------------------
# Prose quality cleaning
# ---------------------------------------------------------------------------


def protect_math(text: str) -> tuple[str, list[str]]:
    segments: list[str] = []

    def replace(match: re.Match[str]) -> str:
        segments.append(match.group(0))
        return MATH_SENTINEL.format(index=len(segments) - 1)

    return MATH_PATTERN.sub(replace, text), segments


def restore_math(text: str, segments: list[str]) -> str:
    return MATH_SENTINEL_PATTERN.sub(
        lambda match: segments[int(match.group(1))], text
    )


def clean_page_prose(
    texts: list[str],
    config: TextQualityConfig,
    ocr_confidence: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Remove high-confidence garbage lines from one page of prose elements.

    Lines are scored independently by ``text_quality.score_line``; lines that
    carry math are never removed. Page failure uses the policy thresholds.
    """

    cleaned: list[str] = []
    nonblank = removed_lines = removed_characters = total_characters = 0
    flags: list[str] = []
    for text in texts:
        protected, segments = protect_math(normalize_text(text))
        retained: list[str] = []
        for line in protected.splitlines():
            total_characters += len(line) + 1
            if not line.strip():
                retained.append(line)
                continue
            nonblank += 1
            if MATH_SENTINEL_PATTERN.search(line) or not config.enabled:
                retained.append(line)
                continue
            score, reasons = score_line(
                line, config, ocr_confidence=ocr_confidence
            )
            if score < 1.0:
                removed_lines += 1
                removed_characters += len(line)
                flags.extend(reasons)
            else:
                retained.append(line)
        result = re.sub(r"\n{3,}", "\n\n", "\n".join(retained)).strip()
        cleaned.append(restore_math(result, segments))
    bad_line_ratio = removed_lines / nonblank if nonblank else 0.0
    removed_ratio = (
        removed_characters / total_characters if total_characters else 0.0
    )
    page_failure = bool(
        nonblank
        and bad_line_ratio >= config.page_failure_bad_line_ratio
        and removed_ratio >= config.page_failure_removed_char_ratio
    )
    if page_failure:
        flags.append("TEXT_QUALITY_OCR_FAILURE")
    return cleaned, {
        "line_count": nonblank,
        "removed_line_count": removed_lines,
        "removed_char_count": removed_characters,
        "quality_score": round(
            max(0.0, 1.0 - 0.65 * removed_ratio - 0.35 * bad_line_ratio), 6
        ),
        "flags": list(dict.fromkeys(flags)),
        "page_failure": page_failure,
    }


def page_prose_quality(
    texts: list[str],
    ocr_confidence: dict[str, Any] | None = None,
) -> float:
    """Return the page quality score used to compare competing OCR sources."""

    config, _ = load_config()
    _, metadata = clean_page_prose(texts, config, ocr_confidence)
    return float(metadata["quality_score"])


# ---------------------------------------------------------------------------
# Document training text
# ---------------------------------------------------------------------------


def build_training_text(
    elements: list[dict[str, Any]],
    *,
    tables: dict[str, dict[str, Any]],
    forms: dict[str, dict[str, Any]],
    visuals: dict[str, dict[str, Any]],
    page_ocr_confidence: dict[int, dict[str, Any]] | None = None,
    page_sizes: dict[int, tuple[float, float]] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Serialize included elements in reading order and clean prose per page.

    Each element receives ``training`` metadata describing whether it
    contributed text. The returned metadata summarizes cleaning and content.
    """

    config, policy = load_config()
    confidences = page_ocr_confidence or {}
    pages: dict[int, list[dict[str, Any]]] = {}
    for element in elements:
        pages.setdefault(int(element.get("page_number") or 0), []).append(element)

    serialized: dict[str, str] = {}
    page_quality: dict[int, dict[str, Any]] = {}
    buttons_discarded = 0
    for page_number, page_elements in pages.items():
        prose = [
            element
            for element in page_elements
            if element.get("kind") in PROSE_KINDS
            and element["training"]["included"]
        ]
        cleaned, metadata = clean_page_prose(
            [serialize_prose(element) for element in prose],
            config,
            confidences.get(page_number),
        )
        page_quality[page_number] = metadata
        for element, text in zip(prose, cleaned):
            serialized[element["element_id"]] = text
        for element in page_elements:
            if not element["training"]["included"]:
                continue
            kind = element.get("kind")
            if kind == "formula":
                serialized[element["element_id"]] = serialize_formula(element)
            elif kind == "table":
                text, method = table_training_text(
                    tables.get(str(element.get("table_id")), {})
                )
                element["table_serialization"] = method
                serialized[element["element_id"]] = text
            elif kind == "visual":
                serialized[element["element_id"]] = serialize_visual(
                    visuals.get(str(element.get("visual_id")), {})
                )
            elif kind == "form":
                form = forms.get(str(element.get("form_id")), {})
                duplicates = duplicate_native_field_ids(
                    form, prose, serialized, (page_sizes or {}).get(page_number, (0, 0))
                )
                element["duplicate_native_field_ids"] = duplicates
                text, discarded = form_training_text(form, duplicates)
                buttons_discarded += discarded
                serialized[element["element_id"]] = text

    parts: list[str] = []
    page_characters: dict[int, dict[str, int]] = {}
    kind_characters: dict[str, int] = {}
    for element in elements:
        text = serialized.get(element["element_id"], "")
        if element["training"]["included"] and not text:
            element["training"] = {"included": False, "reason": "empty_after_serialization"}
        if not text:
            continue
        element["training"]["characters"] = len(text)
        kind_characters[element["kind"]] = (
            kind_characters.get(element["kind"], 0) + len(text)
        )
        page_kinds = page_characters.setdefault(int(element["page_number"]), {})
        page_kinds[element["kind"]] = page_kinds.get(element["kind"], 0) + len(text)
        parts.append(text)

    training_text = "\n\n".join(parts).strip()
    training_text = training_text + "\n" if training_text else ""
    total_lines = sum(item["line_count"] for item in page_quality.values())
    removed_characters = sum(
        item["removed_char_count"] for item in page_quality.values()
    )
    metadata = {
        "serializer_version": TRAINING_SERIALIZER_VERSION,
        "quality_policy_version": policy["policy_version"],
        "characters": len(training_text),
        "characters_by_kind": kind_characters,
        "prose_line_count": total_lines,
        "removed_line_count": sum(
            item["removed_line_count"] for item in page_quality.values()
        ),
        "removed_char_count": removed_characters,
        "quality_score": round(
            max(0.0, 1.0 - removed_characters / max(len(training_text) + removed_characters, 1)),
            6,
        ),
        "flags": list(dict.fromkeys(
            flag for item in page_quality.values() for flag in item["flags"]
        )),
        "page_failures": sorted(
            page for page, item in page_quality.items() if item["page_failure"]
        ),
        "pages": {str(number): {
            "characters_by_kind": page_characters.get(number, {}),
            "serialized_element_characters": sum(page_characters.get(number, {}).values()),
            "prose_quality": page_quality.get(number, {}),
        } for number in pages},
        "viewer_buttons_discarded": buttons_discarded,
        "within_size_limit": len(training_text) <= MAX_TRAINING_TEXT_CHARACTERS,
    }
    return training_text, metadata
