"""Assemble a CanonicalDocument from extraction and specialized model results.

The assembler reconciles page text sources, tables, visuals, forms and
formulas as structured elements, validates completion, and serializes the
training text from the canonical elements. It reads today's run-folder
artifacts, but its output does not depend on any intermediate Markdown.
"""

from __future__ import annotations

import copy
from collections import Counter
from difflib import SequenceMatcher
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from canonical_document import (
    read_docling_intermediate,
    build_canonical_forms,
    build_tables,
    docling_document_index,
    docling_page_number,
    docling_reference,
    resolve_document_id,
)
from canonical_training import (
    PROSE_KINDS,
    build_training_text,
    page_prose_quality,
    serialize_prose,
)
from common import (
    EXCLUDED_PICTURE_CLASSES,
    MAX_TRAINING_TEXT_CHARACTERS,
    read_json,
    read_optional_text,
    strip_markdown_code_fence,
)
from vision import (granite_result_is_compatible, validated_granite_output_folder,
                    validate_chart_csv, validate_photo_description)
from content_coverage import build_coverage, compact_model_evidence
from ocr_routing import (parse_tesseract_tsv, normalize_for_comparison,
                         corrupt_text_layer_features, COMMON_ENGLISH, COMMON_FRENCH)


def chandra_fallback_page_scoped(
    elements: list[dict[str, Any]], indexed: dict[str, dict[str, Any]], page_number: int,
) -> bool:
    """A merged paragraph spanning other pages is not strong page evidence."""
    prose = [e for e in elements if e["kind"] in PROSE_KINDS and not e.get("furniture")]
    return bool(prose) and all(
        {p.get("page_no") for p in indexed.get(
            (e.get("provenance") or {}).get("self_ref"), {}
        ).get("prov", [])} == {page_number}
        for e in prose
    )


def chandra_completeness(
    fallback: str, candidate: str, *, fallback_page_scoped: bool = True,
) -> dict[str, Any]:
    """Reject only a well aligned short prefix of trustworthy continued prose.

    This evaluates replacement quality, never model execution. Bounded token
    alignment keeps pathological output from making assembly expensive.
    """
    original = normalize_for_comparison(fallback).split()
    retry = normalize_for_comparison(candidate).split()
    counts = Counter(original)
    lexicality = sum(t in COMMON_ENGLISH or t in COMMON_FRENCH for t in original) / max(1, len(original))
    diversity = len(counts) / max(1, len(original))
    ngrams = Counter(tuple(original[i:i + 4]) for i in range(max(0, len(original) - 3)))
    duplicate_fraction = sum(n - 1 for n in ngrams.values()) / max(1, len(original) - 3)
    strong = (fallback_page_scoped and len(original) >= 200 and lexicality >= 0.15 and diversity >= 0.18
              and duplicate_fraction <= 0.35
              and not corrupt_text_layer_features(fallback)["corrupt"])
    ratio = len(retry) / max(1, len(original))
    evidence = {
        "fallback_words": len(original), "chandra_words": len(retry),
        "fallback_page_scoped": fallback_page_scoped, "fallback_strong": strong, "fallback_lexicality": round(lexicality, 6),
        "fallback_diversity": round(diversity, 6),
        "fallback_duplicate_4gram_fraction": round(duplicate_fraction, 6),
        "length_ratio": round(ratio, 6), "prefix_match": None,
        "tail_words": None, "truncated": False,
    }
    if not strong or not 40 <= len(retry) <= 4000 or ratio > 0.65:
        return evidence
    prefix = original[:min(len(original), int(len(retry) * 1.35) + 30)]
    blocks = [b for b in SequenceMatcher(None, retry, prefix, autojunk=False).get_matching_blocks() if b.size]
    if not blocks:
        evidence["prefix_match"] = 0.0
        return evidence
    match = sum(b.size for b in blocks) / len(retry)
    end = blocks[-1].b + blocks[-1].size
    tail = original[end:]
    tail_lexicality = sum(t in COMMON_ENGLISH or t in COMMON_FRENCH for t in tail) / max(1, len(tail))
    evidence.update(prefix_match=round(match, 6), tail_words=len(tail),
                    prefix_start=blocks[0].b, tail_lexicality=round(tail_lexicality, 6))
    evidence["truncated"] = (match >= 0.90 and blocks[0].b <= 30
                             and blocks[-1].a + blocks[-1].size >= len(retry) * 0.90
                             and len(tail) >= 120 and tail_lexicality >= 0.15
                             and len(set(tail)) >= 40)
    return evidence


SCHEMA_VERSION = "canonical-document-2.1"
LEGACY_SCHEMA_VERSION = "canonical-document-2.0"
ASSEMBLER_VERSION = "document-assembly-1.0"
OVERLAP_THRESHOLD = 0.3
DOCLING_SOURCES = {
    "docling", "docling_structure_preserved", "docling_fallback", "none",
}
TABLE_LABEL_MARKERS = ("table",)
PICTURE_LABEL_MARKERS = ("picture", "image", "figure", "chart")
CHANDRA_VISUAL_LABELS = {
    "image", "figure", "picture", "diagram", "chemical-block", "chart",
}
CHANDRA_FURNITURE_LABELS = {"page-header", "page-footer"}
FORMULA_LABELS = {"equation-block", "equation", "formula"}
MATH_ELEMENT = re.compile(
    r"<math\b(?P<attrs>[^>]*)>(?P<latex>.*?)</math>", re.DOTALL | re.IGNORECASE
)
MATH_TOKEN = "\ue010{index}\ue011"
MATH_TOKEN_PATTERN = re.compile("\ue010(\\d+)\ue011")
DISPLAY_ATTRIBUTE = re.compile(
    r"(?:display|type)\s*=\s*['\"](?:block|display)['\"]", re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Paths and geometry
# ---------------------------------------------------------------------------


def resolve_run_path(output_folder: Path, value: Any) -> Path | None:
    """Resolve a recorded artifact path, tolerating a relocated run folder."""

    if not value:
        return None
    path = Path(str(value))
    if path.is_file():
        return path
    parts = path.parts
    for index in range(1, len(parts)):
        candidate = output_folder.joinpath(*parts[index:])
        if candidate.is_file():
            return candidate
    return None


def normalized_box(
    box: Any, page_width: float, page_height: float
) -> list[float] | None:
    """Return [left, top, right, bottom] in 0-1 page units, top-left origin."""

    if isinstance(box, dict):
        try:
            left = float(box.get("l", box.get("left")))
            right = float(box.get("r", box.get("right")))
            first = float(box.get("t", box.get("top")))
            second = float(box.get("b", box.get("bottom")))
        except (TypeError, ValueError):
            return None
        origin = str(box.get("coord_origin") or box.get("coordinate_origin") or "")
        if origin.upper() == "BOTTOMLEFT":
            first, second = page_height - first, page_height - second
        values = [left, min(first, second), right, max(first, second)]
    elif isinstance(box, (list, tuple)) and len(box) == 4:
        try:
            values = [float(value) for value in box]
        except (TypeError, ValueError):
            return None
    else:
        return None
    if max(abs(value) for value in values) <= 1.0:
        return [max(0.0, min(value, 1.0)) for value in values]
    if page_width <= 0 or page_height <= 0:
        return None
    return [
        max(0.0, min(values[0] / page_width, 1.0)),
        max(0.0, min(values[1] / page_height, 1.0)),
        max(0.0, min(values[2] / page_width, 1.0)),
        max(0.0, min(values[3] / page_height, 1.0)),
    ]


def overlap_ratio(first: list[float], second: list[float]) -> float:
    """Return intersection over the smaller box area."""

    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    first_area = max((first[2] - first[0]) * (first[3] - first[1]), 0.0)
    second_area = max((second[2] - second[0]) * (second[3] - second[1]), 0.0)
    smaller = min(first_area, second_area)
    return width * height / smaller if smaller else 0.0


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def load_run_inputs(output_folder: Path) -> dict[str, Any]:
    """Read the extraction and model artifacts of one document run folder."""

    def optional_json(relative: str, default: Any) -> Any:
        path = output_folder / relative
        return read_json(path) if path.is_file() else default

    manifest = read_json(output_folder / "routing_manifest.json")
    inspection = optional_json("pymupdf_inspection.json", {})
    return {
        "output_folder": output_folder,
        "manifest": manifest,
        "docling": read_docling_intermediate(
            output_folder / "document.json", manifest.get("docling_intermediate")
        ),
        "inspection_pages": {
            int(page["page_number"]): page for page in inspection.get("pages", [])
        },
        "structured_forms": optional_json(
            "forms/structured_forms.json", {"forms": []}
        ),
        "native_widgets": optional_json("forms/native_widgets.json", []),
        "asset_manifest": optional_json("assets/manifest.json", {"assets": []}),
    }


def page_size(inputs: dict[str, Any], page_number: int) -> tuple[float, float]:
    size = (inputs["docling"].get("pages", {}).get(str(page_number)) or {}).get("size") or {}
    width = float(size.get("width") or 0.0)
    height = float(size.get("height") or 0.0)
    if width <= 0 or height <= 0:
        inspection = inputs["inspection_pages"].get(page_number, {})
        width = float(inspection.get("width") or 0.0)
        height = float(inspection.get("height") or 0.0)
    return width, height


# ---------------------------------------------------------------------------
# Docling elements
# ---------------------------------------------------------------------------


def docling_elements(
    inputs: dict[str, Any],
    table_ids: dict[str, str],
    visual_ids: dict[str, str],
) -> dict[int, list[dict[str, Any]]]:
    """Return Docling body items in reading order, grouped by page."""

    document = inputs["docling"]
    indexed = docling_document_index(document)
    by_page: dict[int, list[dict[str, Any]]] = {}
    active_groups: set[str] = set()
    last_page = 1

    def add(item: dict[str, Any], reference: str) -> None:
        nonlocal last_page
        page_number = docling_page_number(item) or last_page
        last_page = page_number
        width, height = page_size(inputs, page_number)
        provenance = item.get("prov") or []
        box = normalized_box(
            (provenance[0] or {}).get("bbox") if provenance else None,
            width,
            height,
        )
        label = str(item.get("label") or "")
        element: dict[str, Any] = {
            "page_number": page_number,
            "label": label,
            "bounding_box": box,
            "provenance": {"system": "docling", "self_ref": reference},
        }
        if reference.startswith("#/tables/"):
            element.update(kind="table", table_id=table_ids.get(reference))
            element["provenance"]["system"] = "tableformer"
        elif reference.startswith("#/pictures/"):
            element.update(kind="visual", visual_id=visual_ids.get(reference))
        elif label == "formula":
            element.update(kind="formula", latex=str(item.get("text") or ""), display=True)
        else:
            text = str(item.get("text") or "")
            if label in {"title", "section_header"}:
                level = 1 if label == "title" else min(int(item.get("level") or 1) + 1, 6)
                element.update(kind="heading", text=text, level=level)
            elif label == "list_item":
                element.update(kind="list_item", text=text)
                if item.get("enumerated") and item.get("marker"):
                    element["marker"] = str(item["marker"])
            else:
                element.update(kind="text", text=text)
                if label in {"checkbox_selected", "checkbox_unselected"}:
                    element["checkbox"] = label == "checkbox_selected"
        if item.get("content_layer") == "furniture":
            element["furniture"] = True
        by_page.setdefault(page_number, []).append(element)

    def visit(value: Any) -> None:
        reference = docling_reference(value)
        item = indexed.get(reference or "")
        if item is None:
            return
        if reference.startswith("#/groups/"):
            if reference in active_groups:
                return
            active_groups.add(reference)
            for child in item.get("children") or []:
                visit(child)
            active_groups.remove(reference)
            return
        add(item, reference)

    for child in (document.get("body") or {}).get("children") or []:
        visit(child)
    return by_page


def source_text_elements(
    text: str, page_number: int, system: str, source_file: str | None
) -> list[dict[str, Any]]:
    """Split a plain native or Tesseract page into paragraph elements."""

    elements = []
    for index, paragraph in enumerate(re.split(r"\n\s*\n", text), start=1):
        if not paragraph.strip():
            continue
        elements.append({
            "page_number": page_number,
            "kind": "text",
            "label": "paragraph",
            "text": paragraph.strip(),
            "bounding_box": None,
            "provenance": {
                "system": system,
                "source_file": source_file,
                "paragraph_number": index,
            },
        })
    return elements


def tesseract_text_without_tables(
    output_folder: Path,
    page: dict[str, Any],
    text: str,
    tables: list[dict[str, Any]],
    rotation: int,
) -> tuple[str, dict[str, Any]]:
    """Drop Tesseract words whose box center lies inside a Docling table box.

    The table text is retained by the canonical table. Removal is applied only
    when the saved TSV reproduces the selected page text exactly.
    """

    boxes = [table["bounding_box"] for table in tables if table.get("bounding_box")]
    render = (page.get("tesseract_probe") or {}).get("render") or {}
    width = float(render.get("width") or 0)
    height = float(render.get("height") or 0)
    tsv_path = resolve_run_path(
        output_folder, (page.get("tesseract_quality") or {}).get("raw_tsv_file")
    )
    reason = (
        "table_missing_bbox" if not boxes
        else "rotated_page" if rotation % 360
        else "tesseract_word_geometry_unavailable" if not tsv_path or width <= 0 or height <= 0
        else None
    )
    if reason is None:
        tsv = read_optional_text(tsv_path) or ""
        if parse_tesseract_tsv(tsv)["text"].strip() != text.strip():
            reason = "tsv_does_not_reproduce_selected_text"
    if reason is not None:
        return text, {"status": "not_applied", "reason": reason}

    lines = tsv.splitlines()
    column = {name: index for index, name in enumerate(lines[0].split("\t"))}
    kept = lines[:1]
    removed = 0
    for line in lines[1:]:
        fields = line.split("\t")
        # A final word row with empty text loses its trailing tab when the
        # file is stripped; treat missing trailing fields as empty, as
        # parse_tesseract_tsv (csv.DictReader) does.
        fields += [""] * (len(column) - len(fields))
        if fields[column["level"]] == "5" and fields[column["text"]].strip():
            x = (float(fields[column["left"]]) + float(fields[column["width"]]) / 2) / width
            y = (float(fields[column["top"]]) + float(fields[column["height"]]) / 2) / height
            if any(box[0] <= x <= box[2] and box[1] <= y <= box[3] for box in boxes):
                removed += 1
                continue
        kept.append(line)
    return parse_tesseract_tsv("\n".join(kept) + "\n")["text"], {
        "status": "applied",
        "method": "tesseract_word_center_in_table_bbox",
        "words_removed": removed,
        "tables_without_bbox": len(tables) - len(boxes),
    }


# ---------------------------------------------------------------------------
# Chandra
# ---------------------------------------------------------------------------


class _ChandraBlockParser(HTMLParser):
    """Collect top-level labeled Chandra blocks as plain structured text."""

    BREAK_TAGS = {
        "p", "div", "tr", "table", "thead", "tbody", "ul", "ol",
        "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre",
    }
    VOID_TAGS = {"area", "br", "col", "hr", "img", "input", "wbr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[dict[str, Any]] = []
        self.depth = 0
        self.current: dict[str, Any] | None = None
        self.lists: list[dict[str, Any]] = []
        self.list_item_starts: list[int] = []
        self.row_cells = 0

    def _append(self, text: str) -> None:
        if self.current is not None:
            self.current["parts"].append(text)

    def _break(self) -> None:
        if self.current is not None and self.current["parts"] and self.current["parts"][-1] != "\n":
            self.current["parts"].append("\n")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.casefold()
        attributes = {key: value or "" for key, value in attrs}
        if self.current is None:
            if tag == "div" and attributes.get("data-label"):
                self.current = {
                    "label": attributes["data-label"],
                    "bbox_raw": attributes.get("data-bbox"),
                    "parts": [],
                    "heading_level": None,
                    "alt_texts": [],
                }
                self.depth = 1
            return
        if tag not in self.VOID_TAGS:
            self.depth += 1
        if tag in self.BREAK_TAGS:
            self._break()
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"} and self.current["heading_level"] is None:
            self.current["heading_level"] = int(tag[1])
        if tag in {"ul", "ol"}:
            self.lists.append({"ordered": tag == "ol", "count": 0})
        elif tag == "li":
            self._break()
            if self.lists:
                self.lists[-1]["count"] += 1
            self.list_item_starts.append(len(self.current["parts"]))
        elif tag == "tr":
            self.row_cells = 0
        elif tag in {"td", "th"}:
            if self.row_cells:
                self._append(" | ")
            self.row_cells += 1
        elif tag in {"br", "hr"}:
            self._append("\n")
        elif tag == "img":
            alt = " ".join(attributes.get("alt", "").split())
            if alt:
                self.current["alt_texts"].append(alt)
                self._append(alt)
        elif tag == "input":
            if attributes.get("type", "").casefold() in {"checkbox", "radio"}:
                self._append("[x] " if "checked" in attributes else "[ ] ")
        elif tag == "sup":
            self._append("^{")
        elif tag == "sub":
            self._append("_{")

    def handle_endtag(self, tag: str) -> None:
        if self.current is None:
            return
        tag = tag.casefold()
        if tag in self.VOID_TAGS:
            return
        if tag == "li" and self.list_item_starts:
            start = self.list_item_starts.pop()
            item_text = "".join(self.current["parts"][start:]).strip()
            ordered = bool(self.lists and self.lists[-1]["ordered"])
            already_enumerated = re.match(r"^(?:\(?[0-9A-Za-z]{1,3}[.)]|[-•·*–])\s", item_text)
            if not already_enumerated:
                marker = f"{self.lists[-1]['count']}. " if ordered else "- "
                self.current["parts"].insert(start, marker)
            self._break()
        elif tag in {"ul", "ol"} and self.lists:
            self.lists.pop()
        elif tag in {"sup", "sub"}:
            self._append("}")
        if tag in self.BREAK_TAGS:
            self._break()
        self.depth -= 1
        if self.depth == 0:
            self.blocks.append(self.current)
            self.current = None

    def handle_data(self, data: str) -> None:
        self._append(re.sub(r"\s+", " ", data))


def parse_chandra_blocks(raw_html: str) -> list[dict[str, Any]]:
    """Parse Chandra HTML into ordered labeled blocks with verbatim math."""

    equations: list[tuple[str, bool]] = []

    def protect(match: re.Match[str]) -> str:
        latex = match.group("latex")
        display = bool(DISPLAY_ATTRIBUTE.search(match.group("attrs"))) or "\n" in latex
        equations.append((latex, display))
        return MATH_TOKEN.format(index=len(equations) - 1)

    parser = _ChandraBlockParser()
    parser.feed(MATH_ELEMENT.sub(protect, raw_html))
    parser.close()

    blocks = []
    for number, block in enumerate(parser.blocks, start=1):
        text = "".join(block["parts"])
        lines = [" ".join(line.split()) for line in text.split("\n")]
        text = "\n".join(line for line in lines if line)
        math_indices = [int(index) for index in MATH_TOKEN_PATTERN.findall(text)]
        only_math = not MATH_TOKEN_PATTERN.sub("", text).strip() and math_indices

        def restore(match: re.Match[str]) -> str:
            latex, display = equations[int(match.group(1))]
            return f"\\[ {latex} \\]" if display else f"\\( {latex} \\)"

        numbers = re.findall(r"-?\d+(?:\.\d+)?", block.get("bbox_raw") or "")
        bbox = None
        if len(numbers) == 4:
            values = [float(value) for value in numbers]
            scale = 1.0 if max(abs(value) for value in values) <= 1.0 else 1000.0
            bbox = [max(0.0, min(value / scale, 1.0)) for value in values]
        blocks.append({
            "block_number": number,
            "label": block["label"],
            "bounding_box": bbox,
            "heading_level": block["heading_level"],
            "text": MATH_TOKEN_PATTERN.sub(restore, text),
            "equations": [equations[index] for index in math_indices] if only_math else [],
            "alt_texts": block["alt_texts"],
        })
    return blocks


def chandra_result_accepted(result: dict[str, Any] | None) -> bool:
    return bool(
        result
        and result.get("status") == "success"
        and result.get("output_quality", "complete") == "complete"
        and str(result.get("parsed_markdown") or "").strip()
    )


def chandra_page_elements(
    blocks: list[dict[str, Any]],
    page_number: int,
    authoritative_tables: list[dict[str, Any]],
    authoritative_visuals: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]], dict[str, str]]:
    """Build Chandra page elements while keeping Docling tables and pictures.

    Each authoritative table or picture with a box replaces its best
    structurally compatible Chandra block (overlap >= 0.3). Chandra table text
    is never authoritative. Unmatched authoritative elements follow the page.
    Returns elements, reconciliation metadata, Chandra-only visuals, and
    Chandra descriptions of matched Docling visuals.
    """

    authoritative = [
        ("table", copy.deepcopy(element)) for element in authoritative_tables
    ] + [("visual", copy.deepcopy(element)) for element in authoritative_visuals]
    visuals: dict[str, dict[str, Any]] = {}
    matched_descriptions: dict[str, str] = {}
    matched: dict[int, dict[str, Any]] = {}
    unmatched: list[dict[str, Any]] = []
    for kind, element in authoritative:
        box = element.get("bounding_box")
        best: tuple[float, int] | None = None
        for index, block in enumerate(blocks):
            if index in matched or not box or not block["bounding_box"]:
                continue
            label = block["label"].casefold()
            markers = TABLE_LABEL_MARKERS if kind == "table" else PICTURE_LABEL_MARKERS
            if not any(marker in label for marker in markers):
                continue
            overlap = overlap_ratio(box, block["bounding_box"])
            if overlap >= OVERLAP_THRESHOLD and (best is None or overlap > best[0]):
                best = (overlap, index)
        if best is None:
            unmatched.append(element)
        else:
            matched[best[1]] = element
            element["provenance"]["matched_chandra_block"] = blocks[best[1]]["block_number"]

    elements: list[dict[str, Any]] = []
    for index, block in enumerate(blocks):
        label = block["label"].casefold()
        provenance = {
            "system": "chandra",
            "block_number": block["block_number"],
            "label": block["label"],
        }
        if index in matched:
            element = matched[index]
            if element["kind"] == "visual" and block["text"]:
                matched_descriptions[str(element.get("visual_id"))] = block["text"]
            elements.append(element)
            continue
        base = {
            "page_number": page_number,
            "label": block["label"],
            "bounding_box": block["bounding_box"],
            "provenance": provenance,
        }
        if label == "blank-page":
            continue
        if "table" in label:
            elements.append({**base, "kind": "model_table", "text": block["text"]})
        elif label in CHANDRA_VISUAL_LABELS:
            visual_id = f"chandra_visual_{page_number:03d}_{block['block_number']:03d}"
            visuals[visual_id] = {
                "visual_id": visual_id,
                "page_number": page_number,
                "source": "chandra",
                "classification": block["label"],
                "description": (
                    {"task_type": "model_description", "summary": block["text"], "source": "chandra"}
                    if block["text"] else None
                ),
            }
            elements.append({**base, "kind": "visual", "visual_id": visual_id})
        elif label in FORMULA_LABELS and block["equations"]:
            for latex, display in block["equations"]:
                elements.append({**base, "kind": "formula", "latex": latex, "display": display})
        elif label in {"section-header", "title"}:
            elements.append({
                **base, "kind": "heading", "text": block["text"],
                "level": block["heading_level"] or 2,
            })
        else:
            element = {**base, "kind": "text", "text": block["text"]}
            if label in CHANDRA_FURNITURE_LABELS:
                element["furniture"] = True
            elements.append(element)
    elements.extend(unmatched)

    partial_reasons = []
    if any(not element.get("bounding_box") for _, element in authoritative):
        partial_reasons.append("authoritative_block_missing_bbox")
    if authoritative and not blocks:
        partial_reasons.append("chandra_layout_blocks_unavailable")
    if any(element.get("bounding_box") for element in unmatched):
        partial_reasons.append("authoritative_block_unmatched")
    return elements, {
        "status": "merge_partial" if partial_reasons else "merged",
        "method": "element_bbox_overlap",
        "authoritative_count": len(authoritative),
        "matched_count": len(matched),
        "unmatched_authoritative_count": len(unmatched),
        "partial_reasons": partial_reasons,
        "chandra_block_count": len(blocks),
    }, visuals, matched_descriptions


# ---------------------------------------------------------------------------
# Granite visuals
# ---------------------------------------------------------------------------


def docling_picture_reference(recorded: Any, page_indices: list[int]) -> str | None:
    """Return the Docling reference of a manifest picture on its page."""

    match = re.fullmatch(r"#/pictures/(\d+)", str(recorded or ""))
    if not match:
        return None
    index = int(match.group(1))
    return f"#/pictures/{index}" if index in page_indices else None


def granite_visual(
    output_folder: Path, page_number: int, picture: dict[str, Any]
) -> dict[str, Any]:
    """Build a visual record and attach a validated Granite description."""

    classification = picture.get("classification") or {}
    top_class = str(classification.get("top_class") or "").strip().lower()
    task_type = picture.get("granite_task_type")
    visual: dict[str, Any] = {
        "visual_id": f"visual_{page_number:03d}_{int(picture.get('page_picture_number', 0)):02d}",
        "page_number": page_number,
        "picture_number": int(picture.get("page_picture_number", 0) or 0),
        "source": "docling",
        "docling_self_ref": picture.get("docling_self_ref"),
        "classification": classification.get("top_class"),
        "classification_confidence": classification.get("top_confidence"),
        "excluded": bool(classification.get("is_excluded") or top_class in EXCLUDED_PICTURE_CLASSES),
        "informative_candidate": bool(classification.get("granite_task_type")),
        "image_file": picture.get("image_file"),
        "crop_error": picture.get("image_error"),
        "image_available": bool(picture.get("image_file") and (
            (output_folder / str(picture["image_file"])).is_file()
            or resolve_run_path(output_folder, picture["image_file"])
        )),
        "granite_task_type": task_type,
        "description": None,
    }
    folder_value = picture.get("granite_output_folder")
    if not folder_value:
        visual["representation"] = {"description_status": "not_requested",
                                    "structured_data_status": "not_requested"}
        visual["granite"] = {"status": "not_routed"}
        return visual
    folder = validated_granite_output_folder(output_folder, folder_value)
    metadata_path = folder / "granite_metadata.json"
    metadata = read_json(metadata_path) if metadata_path.is_file() else None
    task_type = str(task_type or (metadata or {}).get("task_type") or "chart")
    chart_data = None
    if task_type == "chart":
        csv_path = folder / "chart_data.csv"
        chart_data = strip_markdown_code_fence(read_optional_text(
            csv_path if csv_path.is_file() else folder / "chart_data.txt"
        ))
        summary = read_optional_text(folder / "chart_summary.txt")
    else:
        summary = read_optional_text(folder / "picture_summary.txt")
    compatible = bool(metadata and granite_result_is_compatible(metadata, task_type))
    visual["granite_task_type"] = task_type
    visual["granite"] = {
        "compatible": compatible,
        "model_id": (metadata or {}).get("model_id"),
        "prompt_versions": copy.deepcopy((metadata or {}).get("prompt_versions")),
        "output_language": (metadata or {}).get("output_language"),
        "published_language": (metadata or {}).get("published_language"),
        "response_language_validation": copy.deepcopy(
            (metadata or {}).get("response_language_validation")
        ),
        "error": (metadata or {}).get("error"),
    }
    visual["granite"]["evidence"] = compact_model_evidence(metadata or {}, "granite")
    description_status = "missing"
    description_reason = (metadata or {}).get("description_failure_reason")
    if (metadata or {}).get("description_status") == "invalid":
        description_status = "invalid"
    if summary:
        try:
            validate_photo_description(str(summary))
            if not compatible:
                raise ValueError("incompatible_result_provenance")
            if (metadata or {}).get("status") != "success":
                raise ValueError("model_result_not_successful")
            language = (metadata or {}).get("response_language_validation") or {}
            if language.get("publishable") is not True:
                raise ValueError("language_mismatch" if language.get("confident_mismatch") else "language_validation_unavailable")
            if (metadata or {}).get("description_status") == "invalid":
                raise ValueError(str((metadata or {}).get("description_failure_reason") or "description_validation_failed"))
            description_status = "complete"
        except ValueError as error:
            description_status, description_reason = "invalid", str(error)
    visual["granite"]["status"] = (
        "success" if description_status == "complete"
        else "language_mismatch" if metadata and (
            metadata.get("status") == "language_mismatch"
            or (metadata.get("response_language_validation") or {}).get("confident_mismatch")
        )
        else "failed" if metadata and metadata.get("status") == "failed"
        else "missing"
    )
    data_status = "not_requested" if task_type != "chart" else "missing"
    data_reason = None
    if task_type == "chart" and chart_data:
        try:
            validate_chart_csv(chart_data)
            if not csv_path.is_file() and metadata:
                rejected = next((w for w in metadata.get("output_warnings", [])
                                 if w.get("code") == "chart_csv_rejected"), None)
                if metadata.get("structured_data_status") == "invalid" or rejected:
                    raise ValueError(metadata.get("structured_data_failure_reason")
                                     or (rejected or {}).get("detail") or "chart_csv_rejected")
            if not compatible:
                raise ValueError("incompatible_result_provenance")
            data_status = "complete"
        except ValueError as error:
            data_status, data_reason = "invalid", str(error)
    elif task_type == "chart":
        warning = next((w for w in (metadata or {}).get("output_warnings", []) if w.get("code") == "chart_csv_rejected"), None)
        if warning:
            data_status, data_reason = "invalid", warning.get("detail")
        else:
            data_reason = (metadata or {}).get("structured_data_failure_reason") or "normalized_chart_data_unavailable"
    visual["representation"] = {
        "description_status": description_status,
        "description_failure_reason": description_reason,
        "description_language": copy.deepcopy((metadata or {}).get("response_language_validation")),
        "structured_data_status": data_status, "structured_data_failure_reason": data_reason,
        "semantic_kind": "diagram" if top_class == "flow_chart" else "unknown" if task_type == "chart" else task_type,
        "semantic_coverage": "unknown",
    }
    visual["structured_data"] = {"status": data_status, "data": chart_data if data_status == "complete" else None, "failure_reason": data_reason}
    if description_status != "complete" and summary:
        visual["representation"]["rejected_description_excerpt"] = str(summary)[:2000]
        visual["representation"]["rejected_description_characters"] = len(str(summary))
    if description_status == "complete":
        visual["description"] = {
            "task_type": task_type,
            "summary": str(summary or "").strip(),
            "chart_data": chart_data if data_status == "complete" else None,
            "source": "granite",
        }
    return visual


# ---------------------------------------------------------------------------
# Forms
# ---------------------------------------------------------------------------


def form_top(form: dict[str, Any], page_height: float) -> float | None:
    """Return the normalized top of the first native form field."""

    tops = []
    for field in form.get("fields") or []:
        boxes = [field.get("bounding_box")] + [
            option.get("bounding_box") for option in field.get("options") or []
        ]
        for box in boxes:
            if isinstance(box, dict) and box.get("top") is not None and page_height > 0:
                tops.append(float(box["top"]) / page_height)
    return min(tops) if tops else None


def insert_form_element(
    page_elements: list[dict[str, Any]], form_element: dict[str, Any], top: float | None
) -> None:
    """Insert a form after the last positioned element that starts above it."""

    position = len(page_elements)
    if top is not None:
        positioned = [
            index for index, element in enumerate(page_elements)
            if element.get("bounding_box") and not element.get("furniture")
        ]
        if positioned:
            above = [
                index for index in positioned
                if page_elements[index]["bounding_box"][1] <= top + 0.005
            ]
            position = above[-1] + 1 if above else positioned[0]
    page_elements.insert(position, form_element)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def assemble_document(
    output_folder: Path,
    *,
    source_occurrence_path: str | None = None,
    model_results: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble, validate and serialize one document run into CanonicalDocument."""

    output_folder = Path(output_folder)
    inputs = load_run_inputs(output_folder)
    manifest = inputs["manifest"]
    docling = inputs["docling"]
    model_results = model_results or {}

    tables, table_ids = build_tables(docling)
    tables_by_id = {table["table_id"]: table for table in tables}

    visuals: dict[str, dict[str, Any]] = {}
    visual_ids: dict[str, str] = {}
    pages = sorted(manifest.get("pages", []), key=lambda page: int(page["page_number"]))
    picture_indices_by_page: dict[int, list[int]] = {}
    for index, item in enumerate(docling.get("pictures") or []):
        if isinstance(item, dict):
            picture_indices_by_page.setdefault(docling_page_number(item) or 1, []).append(index)
    for page in pages:
        page_number = int(page["page_number"])
        for picture in page.get("pictures", []):
            visual = granite_visual(output_folder, page_number, picture)
            outcome = next((r for key, r in model_results.items() if key.endswith(f":granite:{page_number}:{visual['picture_number']}")), None)
            if outcome and (visual.get("granite") or {}).get("status") != "not_routed":
                visual["granite"]["evidence"] = copy.deepcopy(outcome.get("evidence") or compact_model_evidence(outcome, "granite"))
            visuals[visual["visual_id"]] = visual
            reference = docling_picture_reference(
                picture.get("docling_self_ref"),
                picture_indices_by_page.get(page_number, []),
            )
            if reference:
                visual_ids[reference] = visual["visual_id"]

    docling_by_page = docling_elements(inputs, table_ids, visual_ids)
    docling_index = docling_document_index(docling)
    canonical_forms = build_canonical_forms(
        inputs["structured_forms"].get("forms", []), inputs["native_widgets"]
    )
    page_records: list[dict[str, Any]] = []
    elements_by_page: dict[int, list[dict[str, Any]]] = {}
    requirements: list[dict[str, Any]] = []
    confidences: dict[int, dict[str, Any]] = {}

    for page in pages:
        page_number = int(page["page_number"])
        docling_page = docling_by_page.get(page_number, [])
        extraction_source = str(page.get("selected_text_source") or "docling")
        record: dict[str, Any] = {
            "page_number": page_number,
            "page_class": page.get("page_class"),
            "has_formula": bool((page.get("formula_evidence") or {}).get("is_formula_page") or page.get("formula_regions")),
            "formula_evidence": copy.deepcopy(page.get("formula_evidence") or {}),
            "formula_regions": copy.deepcopy(page.get("formula_regions") or []),
            "extraction_text_source": extraction_source,
            "is_scanned_candidate": bool(page.get("is_scanned_candidate")),
            "language": copy.deepcopy(page.get("detected_language")),
            "routing_reasons": copy.deepcopy(page.get("route_reason_codes") or []),
            "coverage_evidence": {
                "blank_confirmed": "blank_page_exclusion" in (page.get("route_reason_codes") or []),
                "native_text_characters": page.get("native_text_characters"),
                "rotation": inputs["inspection_pages"].get(page_number, {}).get("rotation"),
                "native_layer_quality": copy.deepcopy(inputs["inspection_pages"].get(page_number, {}).get("native_text_layer_quality")),
                "tesseract_acceptance": copy.deepcopy((page.get("chandra_routing") or {}).get("tesseract_acceptance")),
                "routing_priority": (page.get("chandra_routing") or {}).get("priority"),
                "formula_expected": bool((page.get("formula_evidence") or {}).get("is_formula_page") or page.get("formula_regions")),
            },
        }
        tesseract_quality = page.get("tesseract_quality") or {}
        final_source = "docling"
        elements = docling_page

        if "chandra_pending" in (page.get("routes") or []):
            result_path = output_folder / "chandra" / f"page_{page_number:03d}" / "result.json"
            result = read_json(result_path) if result_path.is_file() else None
            accepted = chandra_result_accepted(result)
            best_effort = bool(result and result.get("best_effort")
                               and str(result.get("parsed_markdown") or "").strip())
            chandra: dict[str, Any] = {
                "routed": True,
                "result_status": (result or {}).get("status", "missing"),
                "runtime_seconds": (result or {}).get("runtime_seconds"),
                "output_quality": (result or {}).get("output_quality"),
                "error": (result or {}).get("error"),
                "accepted": accepted,
                "best_effort": best_effort,
                "selected_attempt": (result or {}).get("selected_attempt"),
                "evidence": compact_model_evidence(result or {}, "chandra"),
            }
            outcome = next((r for key, r in model_results.items() if key.endswith(f":chandra:{page_number}:0")), None)
            if outcome:
                chandra["evidence"] = copy.deepcopy(outcome.get("evidence") or compact_model_evidence(outcome, "chandra"))
            if accepted or best_effort:
                raw_html = result.get("raw_html")
                if raw_html is None:  # Historical results may only have the sidecar.
                    raw_path = output_folder / "chandra" / f"page_{page_number:03d}" / "raw.html"
                    raw_html = read_optional_text(raw_path)
                blocks = parse_chandra_blocks(str(raw_html or ""))
                equation_blocks = [
                    block for block in result.get("layout_blocks", [])
                    if str(block.get("label") or "").casefold() in FORMULA_LABELS
                ]
                if equation_blocks:
                    record["has_formula"] = True
                    record["formula_upgrade"] = "chandra_equation_block"
                chandra_elements, reconciliation, chandra_visuals, descriptions = chandra_page_elements(
                    blocks,
                    page_number,
                    [element for element in docling_page if element["kind"] == "table"],
                    [element for element in docling_page if element["kind"] == "visual"],
                )
                if best_effort and not blocks:
                    chandra_elements = source_text_elements(
                        result["parsed_markdown"], page_number, "chandra", "result.json") + chandra_elements
                chandra["reconciliation"] = reconciliation
                chandra["equations_retained"] = sum(
                    element["kind"] == "formula" for element in chandra_elements
                )
                use_chandra = True
                if not best_effort and "TEXT_QUALITY_OCR_FAILURE" in record["routing_reasons"]:
                    original = [
                        serialize_prose(element) for element in docling_page
                        if element["kind"] in PROSE_KINDS and not element.get("furniture")
                    ]
                    retry = [
                        serialize_prose(element) for element in chandra_elements
                        if element["kind"] in PROSE_KINDS and not element.get("furniture")
                    ]
                    original_score = page_prose_quality(original, tesseract_quality or None)
                    retry_score = page_prose_quality(retry)
                    use_chandra = not "".join(original).strip() or retry_score > original_score
                    chandra["quality_retry"] = {
                        "original_quality_score": original_score,
                        "retry_quality_score": retry_score,
                        "improved": use_chandra,
                    }
                if accepted and not best_effort:
                    fallback_text = "\n\n".join(
                        serialize_prose(e) for e in docling_page
                        if e["kind"] in PROSE_KINDS and not e.get("furniture")
                    )
                    candidate_text = "\n\n".join(
                        serialize_prose(e) for e in chandra_elements
                        if e["kind"] in PROSE_KINDS and not e.get("furniture")
                    )
                    completeness = chandra_completeness(
                        fallback_text, candidate_text,
                        fallback_page_scoped=chandra_fallback_page_scoped(
                            docling_page, docling_index, page_number),
                    )
                    chandra["completeness"] = completeness
                    if completeness["truncated"]:
                        use_chandra = False
                        chandra["accepted"] = False
                        chandra["replacement_quality"] = "truncated"
                        chandra["selection_warning"] = "chandra_truncated_strong_fallback_retained"
                chandra["selected"] = use_chandra
                if use_chandra:
                    final_source, elements = "chandra", chandra_elements
                    visuals.update(chandra_visuals)
                    for visual_id, description in descriptions.items():
                        if visual_id in visuals:
                            visuals[visual_id]["chandra_description"] = description
                else:
                    final_source = "docling_quality_retained"
            else:
                final_source = "docling_fallback"
            record["chandra"] = chandra
            requirements.append({
                "requirement": "chandra_page_result",
                "page_number": page_number,
                "satisfied": accepted and bool(chandra.get("selected")),
                "status": chandra["result_status"],
                "detail": chandra.get("selection_warning") or chandra.get("error") or chandra.get("output_quality"),
            })
        elif extraction_source in {"native", "tesseract"}:
            if extraction_source == "native":
                source_value = inputs["inspection_pages"].get(page_number, {}).get("native_text_file")
            else:
                source_value = tesseract_quality.get("raw_text_file")
            source_path = resolve_run_path(output_folder, source_value)
            text = read_optional_text(source_path) if source_path else ""
            if extraction_source == "tesseract":
                tsv_path = resolve_run_path(output_folder, tesseract_quality.get("raw_tsv_file"))
                tsv_text = read_optional_text(tsv_path) if tsv_path else ""
                try:
                    validated = parse_tesseract_tsv(tsv_text or "", text or "")
                except ValueError as error:
                    validated = parse_tesseract_tsv("", text or "")
                    validated.setdefault("warnings", []).append("tesseract_tsv_invalid: " + str(error))
                text = validated["text"]
                record["tesseract_text_integrity"] = {
                    "original_artifact": str(source_value) if source_value else None,
                    "selected_text_source": validated["selected_text_source"],
                    "evidence": validated["text_integrity"],
                    "warnings": validated["warnings"],
                }
                if validated["text_integrity"]["invalid"]:
                    tesseract_quality = validated
                    requirements.append({
                        "requirement": "tesseract_plain_text_integrity", "page_number": page_number,
                        "satisfied": validated["execution_succeeded"],
                        "status": "reconstructed" if validated["execution_succeeded"] else "invalid",
                        "detail": validated["warnings"],
                    })
            if (text or "").strip():
                final_source = extraction_source
                page_tables = [element for element in docling_page if element["kind"] == "table"]
                if page_tables and extraction_source == "tesseract":
                    text, record["table_text_removal"] = tesseract_text_without_tables(
                        output_folder,
                        page,
                        text,
                        page_tables,
                        int(inputs["inspection_pages"].get(page_number, {}).get("rotation") or 0),
                    )
                elif page_tables:
                    record["table_text_removal"] = {
                        "status": "not_applied",
                        "reason": "native_text_has_no_word_geometry",
                    }
                elements = source_text_elements(
                    text,
                    page_number,
                    "pymupdf" if extraction_source == "native" else "tesseract",
                    str(source_path.relative_to(output_folder)) if source_path and source_path.is_relative_to(output_folder) else None,
                ) + page_tables
        else:
            final_source = "none" if extraction_source == "none" else "docling"

        if final_source == "tesseract" or (
            final_source.startswith("docling") and record["is_scanned_candidate"]
        ):
            if tesseract_quality:
                confidences[page_number] = tesseract_quality
        if record.get("chandra"):
            record["chandra"]["fallback_source"] = final_source if final_source != "chandra" else None
        record["final_text_source"] = final_source
        elements_by_page[page_number] = list(elements)
        page_records.append(record)

    for form in canonical_forms:
        page_number = int(form.get("page_number") or 0)
        reliable = bool((form.get("uncertainty") or {}).get("structure_reliable"))
        element = {
            "page_number": page_number,
            "kind": "form",
            "label": "native_form" if reliable else "flattened_form",
            "form_id": form["form_id"],
            "bounding_box": None,
            "provenance": copy.deepcopy(form.get("source")),
        }
        if not reliable:
            element["training_exclusion"] = "flattened_form_text_already_in_page"
        _, height = page_size(inputs, page_number)
        insert_form_element(
            elements_by_page.setdefault(page_number, []),
            element,
            form_top(form, height) if reliable else None,
        )

    elements: list[dict[str, Any]] = []
    for page_number in sorted(elements_by_page):
        elements.extend(elements_by_page[page_number])
    for record in page_records:
        record["element_ids"] = []
    records_by_page = {record["page_number"]: record for record in page_records}

    excluded_label_budget = sum(visual.get("excluded", False) for visual in visuals.values())
    for order, element in enumerate(elements, start=1):
        element["element_id"] = f"element_{order:05d}"
        element["order"] = order
        reason = element.pop("training_exclusion", None)
        if element.get("furniture"):
            reason = "page_furniture"
        elif element["kind"] == "model_table":
            reason = "model_table_not_authoritative"
        elif element["kind"] == "visual":
            visual = visuals.get(str(element.get("visual_id")), {})
            if visual.get("excluded"):
                reason = "excluded_picture_class"
            elif not visual.get("description"):
                fallback = visual.get("chandra_description")
                if fallback:
                    visual["description"] = {
                        "task_type": "model_description", "summary": fallback, "source": "chandra",
                    }
                elif (visual.get("structured_data") or {}).get("status") != "complete":
                    reason = "no_validated_visual_description"
        elif (
            element["kind"] in PROSE_KINDS
            and excluded_label_budget
            and str(element.get("text") or "").strip().casefold() in EXCLUDED_PICTURE_CLASSES
        ):
            excluded_label_budget -= 1
            reason = "excluded_picture_label"
        element["training"] = {"included": reason is None, "reason": reason}
        if element["page_number"] in records_by_page:
            records_by_page[element["page_number"]]["element_ids"].append(element["element_id"])

    forms_by_id = {form["form_id"]: form for form in canonical_forms}
    training_text, training_metadata = build_training_text(
        elements,
        tables=tables_by_id,
        forms=forms_by_id,
        visuals=visuals,
        page_ocr_confidence=confidences,
        page_sizes={
            number: page_size(inputs, number) for number in elements_by_page
            if not inputs["inspection_pages"].get(number, {}).get("rotation")
            and page_size(inputs, number) == (
                float(inputs["inspection_pages"].get(number, {}).get("width") or 0),
                float(inputs["inspection_pages"].get(number, {}).get("height") or 0),
            )
        },
    )

    for visual in visuals.values():
        if visual.get("source") != "docling":
            continue
        if visual.get("informative_candidate") and not visual.get("image_file"):
            requirements.append({
                "requirement": "informative_picture_crop",
                "page_number": visual["page_number"],
                "picture_number": visual.get("picture_number"),
                "satisfied": False,
                "status": "crop_failed",
                "detail": visual.get("crop_error"),
            })
        if visual.get("granite_task_type") and (visual.get("granite") or {}).get("status") != "not_routed":
            requirements.append({
                "requirement": "granite_result",
                "page_number": visual["page_number"],
                "picture_number": visual.get("picture_number"),
                "satisfied": visual["granite"]["status"] == "success",
                "status": visual["granite"]["status"],
                "detail": visual["granite"].get("error"),
            })
    for form in inputs["structured_forms"].get("forms", []):
        requirements.append({
            "requirement": "form_result",
            "page_number": form.get("page_number"),
            "satisfied": form.get("status") == "success",
            "status": form.get("status"),
        })
    fatal = []
    if not docling:
        fatal.append("missing_docling_document")
    if not training_metadata["within_size_limit"]:
        fatal.append("training_text_exceeds_size_limit")
        training_text = ""
    unsatisfied = [item for item in requirements if not item["satisfied"]]
    status = "failed" if fatal else "incomplete" if unsatisfied else "complete"

    document = {
        "schema_version": SCHEMA_VERSION,
        "document_id": resolve_document_id(
            output_folder / "source.pdf"
            if (output_folder / "source.pdf").is_file()
            else Path(str(manifest["source_pdf"])).expanduser()
        ),
        # Was the page-checkpoint configuration digest; kept for row-schema stability.
        "processing_profile_sha256": None,
        "page_count": int(manifest.get("page_count", len(pages)) or 0),
        "document_language": copy.deepcopy(manifest.get("document_language")),
        "source_occurrences": [{"path": source_occurrence_path or str(manifest["source_pdf"])}],
        "assembly": {
            "assembler_version": ASSEMBLER_VERSION,
            "status": status,
            "complete": status == "complete",
            "fatal_errors": fatal,
            "requirement_count": len(requirements),
            "unsatisfied_requirements": unsatisfied,
            "maximum_training_characters": MAX_TRAINING_TEXT_CHARACTERS,
        },
        "pages": page_records,
        "elements": elements,
        "tables": tables,
        "forms": canonical_forms,
        "visuals": sorted(visuals.values(), key=lambda item: item["visual_id"]),
        "training_text": training_text,
        "training_text_metadata": training_metadata,
    }

    document["coverage"] = build_coverage(document)
    training_metadata["coverage"] = copy.deepcopy(document["coverage"])
    training_metadata["fallback_pages"] = [
        p["page_number"] for p in page_records
        if (p.get("chandra") or {}).get("fallback_source")
        and p["coverage"]["serialized_element_characters"] > 0
    ]
    training_metadata["visual_descriptions_used"] = sum(
        bool(v["representation"].get("description_serialized")) for v in visuals.values()
    )
    training_metadata["structured_chart_data_unavailable"] = sum(v.get("granite_task_type") == "chart" and (v.get("representation") or {}).get("structured_data_status") != "complete" for v in visuals.values())
    validate_document(document)
    return document


def validate_document(document: dict[str, Any]) -> None:
    """Raise when an assembled document violates canonical structural invariants."""

    errors = []
    if document.get("schema_version") not in {SCHEMA_VERSION, LEGACY_SCHEMA_VERSION}:
        errors.append(f"schema_version={document.get('schema_version')!r}")
    assembly = document.get("assembly") or {}
    if assembly.get("status") not in {"complete", "incomplete", "failed"}:
        errors.append(f"assembly status={assembly.get('status')!r}")
    if bool(assembly.get("complete")) != (assembly.get("status") == "complete"):
        errors.append("assembly complete flag disagrees with status")
    elements = document.get("elements") or []
    if [element.get("order") for element in elements] != list(range(1, len(elements) + 1)):
        errors.append("element order is not contiguous")
    if len({element.get("element_id") for element in elements}) != len(elements):
        errors.append("duplicate element_id")
    known = {
        "table_id": {table["table_id"] for table in document.get("tables") or []},
        "form_id": {form["form_id"] for form in document.get("forms") or []},
        "visual_id": {visual["visual_id"] for visual in document.get("visuals") or []},
    }
    for element in elements:
        for key, identifiers in known.items():
            if key in element and element[key] not in identifiers:
                errors.append(f"{element.get('element_id')} has unresolved {key}={element[key]!r}")
        if "included" not in (element.get("training") or {}):
            errors.append(f"{element.get('element_id')} has no training decision")
    if len(document.get("training_text") or "") > MAX_TRAINING_TEXT_CHARACTERS:
        errors.append("training_text exceeds the size limit")
    if document.get("schema_version") == SCHEMA_VERSION:
        from content_coverage import validate_coverage
        errors.extend(validate_coverage(document))
    if errors:
        raise ValueError("Invalid CanonicalDocument: " + "; ".join(errors[:20]))
