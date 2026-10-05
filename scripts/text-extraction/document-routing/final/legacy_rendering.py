"""
Temporary home of the legacy Markdown/HTML document rendering.

Everything here produces or edits the legacy Markdown outputs
(document_with_*.md, training_text.md, evaluation_text.md,
combined_result.md). It is expected to disappear once CanonicalDocument is the
authoritative production representation; some functions still decide retained
content and need a CanonicalDocument-native replacement first.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from text_quality import clean_document, load_config
from common import (
    CHART_CLASSES,
    EXCLUDED_PICTURE_CLASSES,
    MAP_CLASSES,
    MAX_TRAINING_TEXT_CHARACTERS,
    PHOTOGRAPH_CLASSES,
    PICTURE_ANCHOR_PATTERN,
    PICTURE_PLACEHOLDER_PATTERN,
    anchor_line_matches,
    markdown_anchor_text,
    nonempty_lines,
    normalize_text,
    normalized_output_language,
    picture_anchor_identifier,
    read_json,
    read_optional_text,
    strip_markdown_code_fence,
    write_text_secure,
)


PDF_FIELD_IS_PASSWORD = 1 << 13
MECHANICAL_BUTTON_LABELS = {
    "back",
    "cancel",
    "clear",
    "close",
    "annuler",
    "effacer",
    "fermer",
    "next",
    "previous",
    "print",
    "reset",
    "submit",
    "imprimer",
    "précédent",
    "réinitialiser",
    "retour",
    "soumettre",
    "suivant",
}

CHART_CLASS_LABELS = {
    "en": {
        "bar_chart": "bar chart",
        "line_chart": "line chart",
        "pie_chart": "pie chart",
        "scatter_plot": "scatter plot",
        "box_plot": "box plot",
    },
    "fr": {
        "bar_chart": "graphique à barres",
        "line_chart": "graphique en courbes",
        "pie_chart": "diagramme circulaire",
        "scatter_plot": "nuage de points",
        "box_plot": "boîte à moustaches",
    },
}

CHART_MARKDOWN_LABELS = {
    "en": {
        "title": "Extracted chart",
        "chart_number": "chart",
        "detected_type": "Detected type",
        "data": "Extracted chart data",
        "summary": "Chart summary",
    },
    "fr": {
        "title": "Graphique extrait",
        "chart_number": "graphique",
        "detected_type": "Type détecté",
        "data": "Données extraites du graphique",
        "summary": "Résumé du graphique",
    },
}

PICTURE_MARKDOWN_LABELS = {
    "en": {
        "title": "Extracted photograph",
        "picture_number": "picture",
        "detected_type": "Detected type",
        "summary": "Photograph summary",
    },
    "fr": {
        "title": "Photographie extraite",
        "picture_number": "image",
        "detected_type": "Type détecté",
        "summary": "Résumé de la photographie",
    },
}

MAP_MARKDOWN_LABELS = {
    "en": {
        "title": "Extracted map",
        "picture_number": "map",
        "detected_type": "Detected type",
        "summary": "Map summary",
    },
    "fr": {
        "title": "Carte extraite",
        "picture_number": "carte",
        "detected_type": "Type détecté",
        "summary": "Résumé de la carte",
    },
}

FORM_TEXT_LABELS = {
    "en": {
        "interactive_title": "Interactive PDF form",
        "flattened_title": "Possible flattened form",
        "not_extracted": "[Not extracted]",
        "unnamed_field": "Field",
    },
    "fr": {
        "interactive_title": "Formulaire PDF interactif",
        "flattened_title": "Formulaire aplati possible",
        "not_extracted": "[Non extrait]",
        "unnamed_field": "Champ",
    },
}

FORM_MARKDOWN_LABELS = {
    "en": {
        "title": "Reconstructed form",
        "method": "Method",
        "readable": "Readable form",
        "structured": "Structured form data",
        "forms_not_positioned": "Forms not positioned in document",
        "field_type": "field_type",
        "value": "value",
    },
    "fr": {
        "title": "Formulaire reconstruit",
        "method": "Méthode",
        "readable": "Formulaire lisible",
        "structured": "Données structurées du formulaire",
        "forms_not_positioned": "Formulaires non positionnés dans le document",
        "field_type": "type_de_champ",
        "value": "valeur",
    },
}

DOCUMENT_MARKDOWN_LABELS = {
    "en": {
        "final_title": "Final PDF Extraction Result",
        "source": "Source",
        "extracted_document": "Extracted document",
        "tables_not_positioned": "Tables not positioned in document",
        "extracted_table": "Extracted table",
        "charts_not_positioned": "Charts not positioned in document",
        "pictures_not_positioned": "Pictures not positioned in document",
        "pictures_not_positioned_on_page": "Pictures not positioned inline",
    },
    "fr": {
        "final_title": "Résultat final de l’extraction PDF",
        "source": "Source",
        "extracted_document": "Document extrait",
        "tables_not_positioned": "Tableaux non positionnés dans le document",
        "extracted_table": "Tableau extrait",
        "charts_not_positioned": "Graphiques non positionnés dans le document",
        "pictures_not_positioned": "Images non positionnées dans le document",
        "pictures_not_positioned_on_page": "Images non positionnées dans la page",
    },
}

FIELD_TYPE_LABELS = {
    "en": {
        "text": "text",
        "checkbox": "checkbox",
        "radio": "radio button",
        "unknown": "unknown",
    },
    "fr": {
        "text": "texte",
        "checkbox": "case à cocher",
        "radio": "bouton radio",
        "unknown": "inconnu",
    },
}

# Unknown language stays explicit. Bilingual labels avoid silently presenting
# an unknown-language document as English.
CHART_CLASS_LABELS["unknown"] = {
    key: f"{CHART_CLASS_LABELS['en'][key]} / {CHART_CLASS_LABELS['fr'][key]}"
    for key in CHART_CLASS_LABELS["en"]
}
CHART_MARKDOWN_LABELS["unknown"] = {
    "title": "Extracted chart / Graphique extrait",
    "chart_number": "chart / graphique",
    "detected_type": "Detected type / Type détecté",
    "data": "Extracted chart data / Données extraites du graphique",
    "summary": "Chart summary / Résumé du graphique",
}
PICTURE_MARKDOWN_LABELS["unknown"] = {
    "title": "Extracted photograph / Photographie extraite",
    "picture_number": "picture / image",
    "detected_type": "Detected type / Type détecté",
    "summary": "Photograph summary / Résumé de la photographie",
}
FORM_TEXT_LABELS["unknown"] = {
    "interactive_title": "Interactive PDF form / Formulaire PDF interactif",
    "flattened_title": "Possible flattened form / Formulaire aplati possible",
    "not_extracted": "[Not extracted / Non extrait]",
    "unnamed_field": "Field / Champ",
}
FORM_MARKDOWN_LABELS["unknown"] = {
    "title": "Reconstructed form / Formulaire reconstruit",
    "method": "Method / Méthode",
    "readable": "Readable form / Formulaire lisible",
    "structured": "Structured form data / Données structurées du formulaire",
    "forms_not_positioned": "Forms not positioned / Formulaires non positionnés",
    "field_type": "field_type / type_de_champ",
    "value": "value / valeur",
}
DOCUMENT_MARKDOWN_LABELS["unknown"] = {
    "final_title": "Final PDF extraction / Extraction PDF finale",
    "source": "Source",
    "extracted_document": "Extracted document / Document extrait",
    "tables_not_positioned": "Tables not positioned / Tableaux non positionnés",
    "extracted_table": "Extracted table / Tableau extrait",
    "charts_not_positioned": "Charts not positioned / Graphiques non positionnés",
    "pictures_not_positioned": "Pictures not positioned / Images non positionnées",
}
FIELD_TYPE_LABELS["unknown"] = {
    "text": "text / texte",
    "checkbox": "checkbox / case à cocher",
    "radio": "radio button / bouton radio",
    "unknown": "unknown / inconnu",
}


# ---------------------------------------------------------------------------
# Evaluation and training text
# ---------------------------------------------------------------------------


def normalize_evaluation_markdown(markdown: str) -> str:
    """Neutrally normalize prose while preserving exact math substrings."""

    math_pattern = re.compile(r"(\\\[.*?\\\]|\\\(.*?\\\))", re.DOTALL)
    parts = math_pattern.split(markdown)
    for index in range(0, len(parts), 2):
        normalized = unicodedata.normalize("NFKC", parts[index])
        normalized = re.sub(r"[ \t]+", " ", normalized)
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        parts[index] = normalized
    return "".join(parts)


def protect_math_segments(markdown: str) -> tuple[str, dict[str, str]]:
    """Replace canonical math with collision-checked cleanup sentinels."""

    segments: dict[str, str] = {}
    pattern = re.compile(r"\\\[.*?\\\]|\\\(.*?\\\)", re.DOTALL)

    def replacement(match: re.Match[str]) -> str:
        digest = hashlib.sha256(match.group(0).encode("utf-8")).hexdigest()[:16]
        marker = f"@@PDF_MATH_{len(segments):04d}_{digest}@@"
        if marker in markdown:
            raise ValueError("Math protection marker collides with source text")
        segments[marker] = match.group(0)
        return marker

    return pattern.sub(replacement, markdown), segments


def restore_math_segments(markdown: str, segments: dict[str, str]) -> str:
    """Restore every protected math segment exactly once."""

    rendered = markdown
    for marker, segment in segments.items():
        if rendered.count(marker) != 1:
            raise ValueError("Protected math segment was lost during cleanup")
        rendered = rendered.replace(marker, segment)
    return rendered


# ---------------------------------------------------------------------------
# Readable form text
# ---------------------------------------------------------------------------


def readable_fallback_field_label(
    field_name: str,
    field: dict[str, Any],
    language: str,
    index: int,
) -> str:
    """Choose a readable source label without exposing internal key names."""

    for key in ("field_label", "matched_label"):
        label = str(field.get(key) or "").strip()

        if label:
            return label

    field_labels = field.get("labels", [])

    if field_labels:
        return str(field_labels[0])

    if field_name.startswith(("unnamed_widget_", "field_")):
        return f"{FORM_TEXT_LABELS[language]['unnamed_field']} {index}"

    return field_name.replace("_", " ").title()


def render_generic_form(
    fields: dict[str, dict[str, Any]],
    method: str,
    language: str,
) -> str:
    """Create readable widget or flattened-form text in the PDF language."""

    language = normalized_output_language(language)
    labels = FORM_TEXT_LABELS[language]
    title = (
        labels["interactive_title"]
        if method == "pymupdf_native_widgets"
        else labels["flattened_title"]
    )
    lines = [title, ""]

    for index, (field_name, field) in enumerate(fields.items(), start=1):
        label = readable_fallback_field_label(
            field_name,
            field,
            language,
            index,
        )
        value = field.get("value")
        field_type = normalize_text(field.get("field_type"))

        if "checkbox" in field_type or "radio" in field_type:
            marker = "[x]" if value is True else "[ ]" if value is False else "[?]"
            lines.append(f"{marker} {label}")
        else:
            rendered_value = (
                str(value)
                if value is not None
                else labels["not_extracted"]
            )
            lines.append(f"{label}: {rendered_value}")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Form Markdown and training form text
# ---------------------------------------------------------------------------


def localized_form_field_type(field_type: Any, language: str) -> str:
    """Return a readable field type in the form page language."""

    language = normalized_output_language(language)
    normalized = normalize_text(field_type)

    if "checkbox" in normalized:
        key = "checkbox"
    elif "radio" in normalized:
        key = "radio"
    elif "text" in normalized:
        key = "text"
    else:
        key = "unknown"

    return FIELD_TYPE_LABELS[language][key]


def localized_structured_form_fields(
    form: dict[str, Any],
    language: str,
) -> dict[str, Any]:
    """
    Build user-facing structured JSON without changing canonical form files.

    Internal field keys remain stable in ``structured_forms.json``. The JSON
    inserted into Markdown instead uses source labels and localized property
    names so a French form does not display English presentation labels.
    """

    language = normalized_output_language(language)
    labels = FORM_MARKDOWN_LABELS[language]
    localized_fields: dict[str, Any] = {}

    for index, (field_name, field) in enumerate(
        form.get("fields", {}).items(),
        start=1,
    ):
        display_label = readable_fallback_field_label(
            field_name,
            field,
            language,
            index,
        )
        unique_label = display_label
        duplicate_index = 2

        while unique_label in localized_fields:
            unique_label = f"{display_label} ({duplicate_index})"
            duplicate_index += 1

        localized_fields[unique_label] = {
            labels["field_type"]: localized_form_field_type(
                field.get("field_type"),
                language,
            ),
            labels["value"]: field.get("value"),
        }

    return localized_fields


def form_identifier(form: dict[str, Any]) -> str:
    """Return a stable identifier for one page-level reconstructed form."""

    return f"page_{int(form.get('page_number', 1)):03d}_form"


def inline_form_markdown(form: dict[str, Any]) -> str:
    """Build readable and structured form output in the source language."""

    language = normalized_output_language(form.get("output_language"))
    labels = FORM_MARKDOWN_LABELS[language]
    page_number = int(form.get("page_number", 1))
    readable_text = str(form.get("readable_text") or "").strip()
    structured_fields = localized_structured_form_fields(form, language)
    identifier = form_identifier(form)
    lines = [
        f"<!-- extracted-form:{identifier} -->",
        "",
        f"**{labels['title']} — page {page_number}**",
        "",
        f"**{labels['method']}:** `{form.get('method', '')}`",
        "",
    ]

    if readable_text:
        lines.extend(
            [
                f"**{labels['readable']}:**",
                "",
                "```text",
                readable_text,
                "```",
                "",
            ]
        )

    lines.extend(
        [
            f"**{labels['structured']}:**",
            "",
            "```json",
            json.dumps(
                structured_fields,
                indent=2,
                ensure_ascii=False,
            ),
            "```",
            "",
            f"<!-- /extracted-form:{identifier} -->",
        ]
    )

    return "\n".join(lines).strip()


def is_password_field(field: dict[str, Any]) -> bool:
    """Return whether PDF flags identify a password text field."""

    return bool(int(field.get("field_flags", 0) or 0) & PDF_FIELD_IS_PASSWORD)


def is_mechanical_button_field(field: dict[str, Any]) -> bool:
    """Return whether a push button is a known document-viewer control."""

    field_type = normalize_text(field.get("field_type")).replace(" ", "")

    if field_type not in {"button", "pushbutton"}:
        return False

    visible_labels = [
        field.get("field_label"),
        field.get("value"),
    ]
    normalized_labels = {
        normalize_text(label)
        for label in visible_labels
        if str(label or "").strip()
    }

    if not normalized_labels:
        field_name = normalize_text(field.get("field_name"))

        if field_name:
            normalized_labels.add(field_name)

    return bool(normalized_labels & MECHANICAL_BUTTON_LABELS)


def training_form_text(form: dict[str, Any]) -> tuple[str, int]:
    """Render semantic form content without action buttons or debug data."""

    fields = form.get("fields", {})
    retained_fields: dict[str, dict[str, Any]] = {}
    discarded_buttons = 0

    for name, original_field in fields.items():
        field = dict(original_field)

        if is_mechanical_button_field(field):
            discarded_buttons += 1
            continue

        if is_password_field(field):
            field["value"] = "[Redacted password field]"

        retained_fields[name] = field
    method = str(form.get("method") or "")
    language = normalized_output_language(form.get("output_language"))

    if method in {
        "pymupdf_native_widgets",
        "docling_generic_form_parser",
    }:
        if not retained_fields:
            return "", discarded_buttons

        text = render_generic_form(
            retained_fields,
            method,
            language,
        )
    else:
        text = str(form.get("readable_text") or "")

    return text.strip(), discarded_buttons


def build_training_markdown(
    document_markdown: str,
    forms: list[dict[str, Any]] | None = None,
    *,
    page_confidences: dict[int, dict[str, Any]] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Create a conservative semantic Markdown view for LLM training."""

    if len(document_markdown) > MAX_TRAINING_TEXT_CHARACTERS:
        raise ValueError(
            "Training source exceeds the supported size limit: "
            f"{len(document_markdown)} characters"
        )

    rendered, protected_math = protect_math_segments(document_markdown)
    forms = forms or []
    form_blocks_simplified = len(forms)
    action_buttons_discarded = sum(
        training_form_text(form)[1] for form in forms
    )

    # Granite chart results have already replaced their image placeholders.
    # Any placeholder left at this point represents an image for which the
    # pipeline has no grounded semantic description.
    unresolved_images_discarded = sum(
        1
        for _ in re.finditer(
            r"<!--\s*image\s*-->", rendered, re.IGNORECASE
        )
    )
    rendered = re.sub(
        r"<!--\s*image\s*-->",
        "",
        rendered,
        flags=re.IGNORECASE,
    )
    unresolved_picture_anchors = len(
        PICTURE_ANCHOR_PATTERN.findall(rendered)
    )
    rendered = PICTURE_ANCHOR_PATTERN.sub("", rendered)

    chart_marker_pattern = re.compile(
        r"<!--\s*/?extracted-(?:chart|picture):[^>]*-->",
        re.IGNORECASE,
    )
    internal_comments_discarded = sum(
        1 for _ in chart_marker_pattern.finditer(rendered)
    )
    rendered = chart_marker_pattern.sub("", rendered)
    quality_config, quality_policy = load_config()
    quality_result = clean_document(
        rendered,
        quality_config,
        page_confidences=page_confidences,
    )
    rendered = quality_result.text
    rendered = re.sub(r"[ \t]+\n", "\n", rendered)
    rendered = re.sub(r"\n{3,}", "\n\n", rendered).strip() + "\n"
    rendered = restore_math_segments(rendered, protected_math)

    if len(rendered) > MAX_TRAINING_TEXT_CHARACTERS:
        raise ValueError(
            "Training text exceeds the supported size limit: "
            f"{len(rendered)} characters"
        )

    metadata = {
        "representation": "downstream_cleaned_markdown",
        "output_file": "training_text.md",
        "form_blocks_simplified": form_blocks_simplified,
        "action_buttons_discarded": action_buttons_discarded,
        "unresolved_image_placeholders_discarded": (
            unresolved_images_discarded + unresolved_picture_anchors
        ),
        "internal_comments_discarded": internal_comments_discarded,
        "html_tables_preserved": True,
        "quality_policy_version": quality_policy["policy_version"],
        **quality_result.metadata(),
    }
    return rendered, metadata


def training_native_widget_forms(
    forms: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return native forms with at least one semantic training field."""

    selected: list[dict[str, Any]] = []

    for form in forms:
        if form.get("method") != "pymupdf_native_widgets":
            continue

        semantic_text, _ = training_form_text(form)

        if semantic_text:
            selected.append(form)

    return selected


def cache_training_form_blocks(
    forms: list[dict[str, Any]],
    source_length: int,
) -> dict[int, str]:
    """Render native form blocks once while enforcing the output budget."""

    blocks: dict[int, str] = {}
    projected_size = source_length

    for form in forms:
        block = training_form_text(form)[0]
        projected_size += len(block) + 2

        if projected_size > MAX_TRAINING_TEXT_CHARACTERS:
            raise ValueError(
                "Training text exceeds the supported size limit after "
                "native form insertion"
            )

        blocks[id(form)] = block

    return blocks


# ---------------------------------------------------------------------------
# Form placement in Markdown
# ---------------------------------------------------------------------------


def source_page_anchor_candidates(page: dict[str, Any]) -> list[str]:
    """Return distinctive early lines used to locate one PDF page in Markdown."""

    text_path_value = page.get("docling_text_file")

    if not text_path_value:
        return []

    text_path = Path(text_path_value)

    if not text_path.is_file():
        return []

    candidates: list[str] = []

    for line in nonempty_lines(text_path.read_text(encoding="utf-8")):
        normalized = markdown_anchor_text(line)

        if len(normalized) < 5 or normalized.isdigit():
            continue

        if normalized not in {
            markdown_anchor_text(candidate) for candidate in candidates
        }:
            candidates.append(line)

        if len(candidates) >= 12:
            break

    return candidates


def locate_page_line_ranges(
    document_markdown: str,
    pages: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """
    Estimate page ranges in flattened Markdown using page-specific text.

    Docling Markdown does not preserve physical page containers. These ranges
    give form placement a page-level safety boundary while retaining the
    original reading order.
    """

    lines = document_markdown.splitlines()
    located_starts: list[tuple[int, int, bool]] = []
    search_start = 0

    for page_index, page in enumerate(pages):
        page_number = int(page.get("page_number", page_index + 1))
        candidates = source_page_anchor_candidates(page)
        found: int | None = None

        if page_index == 0:
            found = 0
        else:
            for candidate in candidates:
                for line_index in range(search_start, len(lines)):
                    if anchor_line_matches(lines[line_index], candidate):
                        found = line_index
                        break

                if found is not None:
                    break

        if found is None:
            found = search_start
            located = False
        else:
            located = True
            search_start = max(found + 1, search_start)

        located_starts.append((page_number, found, located))

    ranges: dict[int, dict[str, Any]] = {}

    for index, (page_number, start, located) in enumerate(located_starts):
        later_starts = [
            candidate_start
            for _, candidate_start, _ in located_starts[index + 1:]
            if candidate_start > start
        ]
        end = min(later_starts) if later_starts else len(lines)
        ranges[page_number] = {
            "start": start,
            "end": end,
            "located": located,
        }

    return ranges


def form_anchor_candidates(form: dict[str, Any]) -> list[str]:
    """Collect source labels and lines that identify a form in document text."""

    candidates: list[str] = []

    def add(value: Any) -> None:
        text = str(value or "").strip()

        if not text or len(markdown_anchor_text(text)) < 3:
            return

        normalized_existing = {
            markdown_anchor_text(candidate) for candidate in candidates
        }

        if markdown_anchor_text(text) not in normalized_existing:
            candidates.append(text)

    for field in form.get("fields", {}).values():
        add(field.get("source_line"))
        add(field.get("matched_label"))
        add(field.get("field_label"))

        for label in field.get("labels", []) or []:
            add(label)

    for candidate in form.get("generic_form_candidates", []) or []:
        add(candidate.get("source_line"))
        add(candidate.get("label"))

    # Readable text preserves source labels. Skip the generated first title
    # line because it may not appear in the original PDF.
    readable_lines = nonempty_lines(str(form.get("readable_text") or ""))

    for line in readable_lines[1:]:
        add(line)

    return candidates


def widget_geometry_anchor_candidate(
    form: dict[str, Any],
    document_json: dict[str, Any],
) -> str | None:
    """Use widget geometry to find nearby Docling text when labels are absent."""

    bboxes = [
        field.get("bbox")
        for field in form.get("fields", {}).values()
        if isinstance(field.get("bbox"), list)
        and len(field.get("bbox")) >= 4
    ]

    if not bboxes:
        return None

    page_number = int(form.get("page_number", 1))
    form_top = min(float(bbox[1]) for bbox in bboxes)
    page_record = document_json.get("pages", {}).get(str(page_number), {})
    page_height = float(
        page_record.get("size", {}).get("height", 0.0) or 0.0
    )
    text_positions: list[tuple[float, str]] = []

    for item in document_json.get("texts", []):
        parent_ref = str(item.get("parent", {}).get("$ref") or "")

        if parent_ref != "#/body":
            continue

        text = str(item.get("text") or "").strip()

        if not text:
            continue

        for provenance in item.get("prov", []):
            if int(provenance.get("page_no", 0) or 0) != page_number:
                continue

            bbox = provenance.get("bbox", {})
            top = float(bbox.get("t", 0.0) or 0.0)

            if str(bbox.get("coord_origin") or "").upper() == "BOTTOMLEFT":
                top = page_height - top

            text_positions.append((top, text))
            break

    if not text_positions:
        return None

    text_positions.sort(key=lambda item: item[0])
    nearby_or_below = [
        item for item in text_positions if item[0] >= form_top - 12.0
    ]

    if nearby_or_below:
        return nearby_or_below[0][1]

    return min(
        text_positions,
        key=lambda item: abs(item[0] - form_top),
    )[1]


def find_form_anchor_line(
    lines: list[str],
    candidates: list[str],
    start: int,
    end: int,
) -> tuple[int | None, int]:
    """Find the strongest local cluster of form labels in one page range."""

    candidate_positions: list[tuple[int, str]] = []

    for candidate in candidates:
        for line_index in range(max(start, 0), min(end, len(lines))):
            if anchor_line_matches(lines[line_index], candidate):
                candidate_positions.append((line_index, candidate))
                break

    if not candidate_positions:
        return None, 0

    candidate_positions.sort(key=lambda item: item[0])
    best_anchor: int | None = None
    best_score = 0

    for line_index, _ in candidate_positions:
        cluster = [
            (position, candidate)
            for position, candidate in candidate_positions
            if line_index <= position <= line_index + 40
        ]
        score = len({markdown_anchor_text(candidate) for _, candidate in cluster})
        cluster_anchor = min(position for position, _ in cluster)

        if score > best_score or (
            score == best_score
            and (best_anchor is None or cluster_anchor < best_anchor)
        ):
            best_score = score
            best_anchor = cluster_anchor

    if best_score == 1:
        matched_candidate = next(
            candidate
            for position, candidate in candidate_positions
            if position == best_anchor
        )

        if len(markdown_anchor_text(matched_candidate)) < 8:
            return None, 0

    return best_anchor, best_score


def safe_markdown_insertion_line(lines: list[str], index: int) -> int:
    """Avoid inserting a form block inside HTML tables or fenced code blocks."""

    index = max(0, min(index, len(lines)))
    table_start: int | None = None

    for line_index in range(index - 1, -1, -1):
        stripped = lines[line_index].strip().lower()

        if stripped.startswith("</table"):
            break

        if stripped.startswith("<table"):
            table_start = line_index
            break

    if table_start is not None:
        return table_start

    fence_start: int | None = None
    fence_count = 0

    for line_index in range(0, index):
        if lines[line_index].strip().startswith("```"):
            fence_count += 1
            fence_start = line_index

    if fence_count % 2 == 1 and fence_start is not None:
        return fence_start

    return index


def place_form_results_in_document(
    document_markdown: str,
    forms: list[dict[str, Any]],
    manifest: dict[str, Any],
    output_folder: Path,
    block_builder: Any = inline_form_markdown,
) -> tuple[str, dict[str, Any]]:
    """
    Insert readable and structured form results at their source locations.

    Physical two-dimensional PDF coordinates cannot be represented directly in
    Markdown. The pipeline therefore uses source labels, page text, and widget
    geometry to place each reconstructed form at the closest reliable
    reading-order position on its original page.
    """

    if not forms:
        return document_markdown, {
            "placement_method": "source_label_and_page_anchor",
            "forms_available": 0,
            "forms_inserted_inline": 0,
            "forms_positioned_by_source_anchor": 0,
            "forms_positioned_by_page_fallback": 0,
            "forms_appended_as_document_fallback": 0,
        }

    lines = document_markdown.splitlines()
    page_ranges = locate_page_line_ranges(
        document_markdown,
        manifest.get("pages", []),
    )
    document_json_path = output_folder / "document.json"
    document_json = (
        read_json(document_json_path)
        if document_json_path.is_file()
        else {}
    )
    placements: list[dict[str, Any]] = []

    for form in sorted(forms, key=lambda item: int(item.get("page_number", 1))):
        page_number = int(form.get("page_number", 1))
        page_range = page_ranges.get(
            page_number,
            {"start": 0, "end": len(lines), "located": False},
        )
        candidates = form_anchor_candidates(form)
        geometry_candidate = widget_geometry_anchor_candidate(
            form,
            document_json,
        )

        if geometry_candidate:
            candidates.insert(0, geometry_candidate)

        anchor, match_count = find_form_anchor_line(
            lines,
            candidates,
            int(page_range["start"]),
            int(page_range["end"]),
        )

        if anchor is not None:
            insertion_line = safe_markdown_insertion_line(lines, anchor)
            method = "source_label_or_widget_anchor"
        elif page_range.get("located") or page_number == 1:
            insertion_line = safe_markdown_insertion_line(
                lines,
                int(page_range["start"]),
            )
            method = "page_start_fallback"
            match_count = 0
        else:
            insertion_line = len(lines)
            method = "document_end_fallback"
            match_count = 0

        placements.append(
            {
                "page_number": page_number,
                "line_index": insertion_line,
                "method": method,
                "matched_anchor_count": match_count,
                "block": block_builder(form),
            }
        )

    placements = [
        placement for placement in placements if placement["block"].strip()
    ]

    # Insert from the end so earlier line indexes remain stable.
    for placement in sorted(
        placements,
        key=lambda item: (item["line_index"], item["page_number"]),
        reverse=True,
    ):
        index = int(placement["line_index"])
        block_lines = ["", placement["block"], ""]
        lines[index:index] = block_lines

    rendered = "\n".join(lines).strip() + "\n"
    source_anchor_count = sum(
        placement["method"] == "source_label_or_widget_anchor"
        for placement in placements
    )
    page_fallback_count = sum(
        placement["method"] == "page_start_fallback"
        for placement in placements
    )
    document_fallback_count = sum(
        placement["method"] == "document_end_fallback"
        for placement in placements
    )
    metadata = {
        "placement_method": "source_label_and_page_anchor",
        "forms_available": len(placements),
        "forms_inserted_inline": len(placements) - document_fallback_count,
        "forms_positioned_by_source_anchor": source_anchor_count,
        "forms_positioned_by_page_fallback": page_fallback_count,
        "forms_appended_as_document_fallback": document_fallback_count,
        "placements": [
            {
                key: value
                for key, value in placement.items()
                if key != "block"
            }
            for placement in placements
        ],
    }

    return rendered, metadata


# ---------------------------------------------------------------------------
# Tables in Markdown
# ---------------------------------------------------------------------------


def read_rectangular_csv(csv_path: Path) -> list[list[str]]:
    """Read a CSV without changing blank, duplicate, or numeric-looking cells."""

    with csv_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        rows = list(csv.reader(csv_file))

    if not rows:
        return []

    column_count = max(len(row) for row in rows)

    return [
        row + [""] * (column_count - len(row))
        for row in rows
    ]


def html_table_cell(value: str) -> str:
    """Escape one CSV value for an HTML table embedded in Markdown."""

    escaped = html.escape(value, quote=False).replace("$", "&#36;")

    return (
        escaped
        .replace("\r\n", "<br>")
        .replace("\r", "<br>")
        .replace("\n", "<br>")
    )


def csv_to_embedded_html_table(csv_path: Path) -> str:
    """Convert a canonical table CSV into stable HTML for Markdown output."""

    rows = read_rectangular_csv(csv_path)

    if not rows:
        return "<table></table>"

    header = rows[0]
    body = rows[1:]
    output = ["<table>", "  <thead>", "    <tr>"]

    for value in header:
        output.append(
            f"      <th scope=\"col\">{html_table_cell(value)}</th>"
        )

    output.extend(["    </tr>", "  </thead>", "  <tbody>"])

    for row in body:
        output.append("    <tr>")

        for value in row:
            output.append(f"      <td>{html_table_cell(value)}</td>")

        output.append("    </tr>")

    output.extend(["  </tbody>", "</table>"])
    return "\n".join(output)


def markdown_table_block_ranges(markdown: str) -> list[tuple[int, int]]:
    """Return line ranges for ordinary pipe-style Markdown tables."""

    separator_cell = re.compile(r"^:?-{3,}:?$")
    lines = markdown.splitlines()
    ranges: list[tuple[int, int]] = []
    index = 0

    while index + 1 < len(lines):
        header_line = lines[index]
        separator_line = lines[index + 1]
        stripped_separator = separator_line.strip().strip("|")
        separator_cells = [
            cell.strip().replace(" ", "")
            for cell in stripped_separator.split("|")
        ]
        is_separator = bool(separator_cells) and all(
            separator_cell.fullmatch(cell)
            for cell in separator_cells
        )

        if "|" not in header_line or not is_separator:
            index += 1
            continue

        end = index + 2

        while (
            end < len(lines)
            and lines[end].strip()
            and "|" in lines[end]
        ):
            end += 1

        ranges.append((index, end))
        index = end

    return ranges


def replace_markdown_tables_with_html(
    document_markdown: str,
    table_files: list[Path],
    language: str,
) -> tuple[str, dict[str, Any]]:
    """Replace Docling pipe tables with CSV-derived HTML in document order."""

    language = normalized_output_language(language)
    labels = DOCUMENT_MARKDOWN_LABELS[language]
    embedded_names = set(re.findall(
        r"<!--\s*csv-table:([^>]+?)\s*-->",
        document_markdown,
        flags=re.IGNORECASE,
    ))
    html_tables: list[str] = []
    already_embedded_count = 0

    for csv_path in table_files:
        html_table = csv_to_embedded_html_table(csv_path)
        html_path = csv_path.with_suffix(".html")
        write_text_secure(html_path, html_table + "\n")
        if csv_path.name in embedded_names:
            already_embedded_count += 1
        else:
            html_tables.append(html_table)

    block_ranges = markdown_table_block_ranges(document_markdown)
    replacement_count = min(len(block_ranges), len(html_tables))
    lines = document_markdown.splitlines()
    output: list[str] = []
    previous_end = 0

    for table_index, (start, end) in enumerate(
        block_ranges[:replacement_count]
    ):
        output.extend(lines[previous_end:start])
        output.extend(["", html_tables[table_index], ""])
        previous_end = end

    output.extend(lines[previous_end:])
    unmatched_html_tables = html_tables[replacement_count:]

    if unmatched_html_tables:
        output.extend(
            [
                "",
                f"## {labels['tables_not_positioned']}",
                "",
            ]
        )

        for offset, html_table in enumerate(
            unmatched_html_tables,
            start=replacement_count + 1,
        ):
            output.extend(
                [
                    f"### {labels['extracted_table']} {offset}",
                    "",
                    html_table,
                    "",
                ]
            )

    metadata = {
        "canonical_format": "csv",
        "display_format": "embedded_html",
        "csv_table_count": len(table_files),
        "markdown_table_blocks_found": len(block_ranges),
        "html_tables_replaced_in_document": replacement_count,
        "html_tables_already_embedded": already_embedded_count,
        "html_tables_appended_as_fallback": len(unmatched_html_tables),
        "unmatched_markdown_table_blocks": max(
            len(block_ranges) - replacement_count,
            0,
        ),
    }

    return "\n".join(output).strip() + "\n", metadata


# ---------------------------------------------------------------------------
# Granite picture results in Markdown
# ---------------------------------------------------------------------------


def chart_identifier(page: dict[str, Any], picture: dict[str, Any]) -> str:
    """Return a stable identifier for one picture/chart in the document."""

    return (
        f"page_{int(page['page_number']):03d}_"
        f"picture_{int(picture['page_picture_number']):02d}"
    )


def inline_chart_markdown(
    page: dict[str, Any],
    picture: dict[str, Any],
    output_folder: Path,
) -> str | None:
    """Build the chart CSV data and summary for one chart."""

    granite = picture.get("granite_result")

    if not granite or granite.get("status") != "success":
        return None

    page_number = int(page["page_number"])
    picture_number = int(picture["page_picture_number"])
    classification = picture.get("classification", {}).get("top_class")
    output_language = str(
        granite.get("output_language")
        or picture.get("output_language")
        or page.get("detected_language", {}).get("language")
        or "en"
    ).lower()

    if output_language not in {"en", "fr", "unknown"}:
        output_language = "unknown"

    labels = CHART_MARKDOWN_LABELS[output_language]
    classification_label = CHART_CLASS_LABELS[output_language].get(
        str(classification),
        str(classification or ""),
    )
    chart_data = strip_markdown_code_fence(
        str(granite.get("chart_data") or "")
    ) or ""
    chart_summary = str(granite.get("chart_summary") or "").strip()
    lines = [
        f"<!-- extracted-chart:{chart_identifier(page, picture)} -->",
        "",
    ]

    lines.extend(
        [
            f"**{labels['title']} — page {page_number}, "
            f"{labels['chart_number']} {picture_number}**",
            "",
        ]
    )

    if classification:
        lines.extend(
            [
                f"**{labels['detected_type']}:** `{classification_label}`",
                "",
            ]
        )

    if chart_data:
        lines.extend(
            [
                f"**{labels['data']}:**",
                "",
                "```csv",
                chart_data,
                "```",
                "",
            ]
        )

    if chart_summary:
        lines.extend(
            [
                f"**{labels['summary']}:**",
                "",
                chart_summary,
                "",
            ]
        )

    lines.append(
        f"<!-- /extracted-chart:{chart_identifier(page, picture)} -->"
    )

    return "\n".join(lines).strip()


def inline_photograph_markdown(
    page: dict[str, Any],
    picture: dict[str, Any],
) -> str | None:
    """Build a grounded inline summary for one photograph."""

    granite = picture.get("granite_result")

    if (
        not granite
        or granite.get("status") != "success"
        or granite.get("task_type") not in {"photograph", "map"}
    ):
        return None

    summary = str(granite.get("picture_summary") or "").strip()

    if not summary:
        return None

    page_number = int(page["page_number"])
    picture_number = int(picture["page_picture_number"])
    classification = picture.get("classification", {}).get("top_class")
    language = normalized_output_language(
        granite.get("output_language")
        or picture.get("output_language")
        or page.get("detected_language", {}).get("language")
    )
    task_type = str(granite.get("task_type"))
    labels = (
        MAP_MARKDOWN_LABELS[language]
        if task_type == "map"
        else PICTURE_MARKDOWN_LABELS[language]
    )
    identifier = chart_identifier(page, picture)
    lines = [
        f"<!-- extracted-picture:{identifier} -->",
        "",
        f"**{labels['title']} - page {page_number}, "
        f"{labels['picture_number']} {picture_number}**",
        "",
    ]

    if classification:
        lines.extend(
            [
                f"**{labels['detected_type']}:** `{classification}`",
                "",
            ]
        )

    lines.extend(
        [
            f"**{labels['summary']}:**",
            "",
            summary,
            "",
            f"<!-- /extracted-picture:{identifier} -->",
        ]
    )
    return "\n".join(lines).strip()


def inline_granite_picture_markdown(
    page: dict[str, Any],
    picture: dict[str, Any],
    output_folder: Path,
) -> str | None:
    """Dispatch chart and photograph results to their Markdown renderer."""

    task_type = str(
        (picture.get("granite_result") or {}).get("task_type") or "chart"
    )

    if task_type in {"photograph", "map"}:
        return inline_photograph_markdown(page, picture)

    return inline_chart_markdown(page, picture, output_folder)


def granite_task_type_for_picture(picture: dict[str, Any]) -> str | None:
    """Resolve current and legacy Granite task-type fields."""

    classification = picture.get("classification") or {}
    candidates = (
        (picture.get("granite_result") or {}).get("task_type"),
        picture.get("granite_task_type"),
        classification.get("granite_task_type"),
    )

    for candidate in candidates:
        normalized = str(candidate or "").strip().lower()

        if normalized in {"chart", "photograph", "map"}:
            return normalized

    if classification.get("is_chart") or picture.get("is_chart"):
        return "chart"

    if classification.get("is_photograph") or picture.get("is_photograph"):
        return "photograph"

    if classification.get("is_map") or picture.get("is_map"):
        return "map"

    top_class = str(classification.get("top_class") or "").strip().lower()

    if top_class in CHART_CLASSES:
        return "chart"

    if top_class in PHOTOGRAPH_CLASSES:
        return "photograph"

    if top_class in MAP_CLASSES:
        return "map"

    return None


def picture_is_explicitly_excluded(picture: dict[str, Any]) -> bool:
    """Return whether a picture is an explicitly disposable logo or icon."""

    classification = picture.get("classification") or {}

    if classification.get("is_excluded") is True:
        return True

    top_class = str(classification.get("top_class") or "").strip().lower()
    return top_class in EXCLUDED_PICTURE_CLASSES


def remove_excluded_picture_labels(
    document_markdown: str,
    document_result: dict[str, Any],
) -> tuple[str, int]:
    """Remove standalone Docling labels for excluded logo and icon regions."""

    excluded_picture_count = sum(
        picture_is_explicitly_excluded(picture)
        for page in document_result.get("pages", [])
        for picture in page.get("pictures", [])
    )
    if excluded_picture_count == 0:
        return document_markdown, 0

    removed_count = 0
    cleaned_lines: list[str] = []
    for line in document_markdown.splitlines():
        if (
            removed_count < excluded_picture_count
            and line.strip().casefold() in EXCLUDED_PICTURE_CLASSES
        ):
            removed_count += 1
            continue
        cleaned_lines.append(line)

    cleaned_markdown = "\n".join(cleaned_lines)
    if document_markdown.endswith("\n"):
        cleaned_markdown += "\n"
    return cleaned_markdown, removed_count


def place_chart_results_in_document(
    document_markdown: str,
    document_result: dict[str, Any],
    output_folder: Path,
    document_language: str,
) -> tuple[str, dict[str, Any]]:
    """Place each Granite result at its identity-bearing page anchor."""

    document_language = normalized_output_language(document_language)
    document_labels = DOCUMENT_MARKDOWN_LABELS[document_language]
    picture_entries: list[tuple[int, int, dict[str, Any], dict[str, Any]]] = []

    for page in document_result.get("pages", []):
        for picture in page.get("pictures", []):
            picture_entries.append((
                int(page.get("page_number", 1)),
                int(picture.get("page_picture_number", 1)),
                page,
                picture,
            ))

    picture_entries.sort(key=lambda entry: (entry[0], entry[1]))
    generic_placeholders = list(
        PICTURE_PLACEHOLDER_PATTERN.finditer(document_markdown)
    )
    anchor_matches = list(PICTURE_ANCHOR_PATTERN.finditer(document_markdown))
    rendered = document_markdown
    inline_picture_types: dict[str, str] = {}
    fallback_blocks_by_page: dict[int, list[str]] = defaultdict(list)
    fallback_types: list[str] = []
    placement_records: list[dict[str, Any]] = []
    ignored_picture_placeholders_removed = 0
    informative_picture_placeholders_preserved = 0
    unsupported_picture_placeholders_preserved = 0
    found_anchor_ids = {
        match.group("identifier").lower() for match in anchor_matches
    }

    for page_number, _, page, picture in picture_entries:
        identifier = str(
            picture.get("anchor_id") or chart_identifier(page, picture)
        ).lower()
        marker_pattern = re.compile(
            rf"<!--\s*picture-anchor:{re.escape(identifier)}\s*-->",
            re.IGNORECASE,
        )
        anchor_occurrences = len(marker_pattern.findall(rendered))
        has_exact_anchor = (
            picture.get("anchor_status") == "exact"
            and anchor_occurrences == 1
        )
        task_type = granite_task_type_for_picture(picture)
        chart_block = inline_granite_picture_markdown(
            page, picture, output_folder
        )

        if chart_block and has_exact_anchor:
            rendered = marker_pattern.sub(
                lambda _: chart_block, rendered, count=1
            )
            inline_picture_types[identifier] = str(
                (picture.get("granite_result") or {}).get("task_type")
                or "chart"
            )
            outcome = "exact"
        elif chart_block:
            fallback_blocks_by_page[page_number].append(chart_block)
            fallback_type = str(
                (picture.get("granite_result") or {}).get("task_type")
                or "chart"
            )
            fallback_types.append(fallback_type)
            if anchor_occurrences:
                rendered = marker_pattern.sub("", rendered)
            outcome = "page_fallback"
        elif task_type:
            if anchor_occurrences:
                rendered = marker_pattern.sub("<!-- image -->", rendered)
            informative_picture_placeholders_preserved += 1
            outcome = "informative_placeholder_preserved"
        elif picture_is_explicitly_excluded(picture):
            if anchor_occurrences:
                rendered = marker_pattern.sub("", rendered)
            ignored_picture_placeholders_removed += 1
            outcome = "excluded"
        else:
            if anchor_occurrences:
                rendered = marker_pattern.sub("<!-- image -->", rendered)
            unsupported_picture_placeholders_preserved += 1
            outcome = "unsupported_placeholder_preserved"

        placement_records.append({
            "anchor_id": identifier,
            "page_number": page_number,
            "picture_number": int(picture.get("page_picture_number", 1)),
            "task_type": task_type,
            "status": outcome,
            "anchor_status": picture.get("anchor_status", "page_fallback"),
            "fallback_reason": picture.get("anchor_fallback_reason"),
        })

    page_fallbacks_inserted = 0
    document_fallbacks: list[str] = []
    for page_number, blocks in sorted(fallback_blocks_by_page.items()):
        heading = (
            f"## {document_labels['pictures_not_positioned_on_page']} "
            f"- page {page_number}"
        )
        fallback_section = "\n\n".join([heading, *blocks])
        end_marker = f"<!-- page-boundary:end:{page_number} -->"
        if end_marker in rendered:
            rendered = rendered.replace(
                end_marker,
                f"{fallback_section}\n\n{end_marker}",
                1,
            )
            page_fallbacks_inserted += len(blocks)
        else:
            document_fallbacks.extend(blocks)

    if document_fallbacks:
        rendered = "\n\n".join([
            rendered.strip(),
            f"## {document_labels['pictures_not_positioned']}",
            *document_fallbacks,
        ])

    inline_type_counts = Counter(inline_picture_types.values())
    fallback_type_counts = Counter(fallback_types)
    successful_chart_count = (
        inline_type_counts["chart"] + fallback_type_counts["chart"]
    )
    successful_photograph_count = (
        inline_type_counts["photograph"]
        + fallback_type_counts["photograph"]
    )
    successful_map_count = inline_type_counts["map"] + fallback_type_counts["map"]
    metadata = {
        "placement_method": "stable_page_picture_anchor",
        "picture_placement_status": (
            "exact" if not fallback_types else "partial"
        ),
        "image_placeholders_found": (
            len(generic_placeholders) + len(anchor_matches)
        ),
        "stable_picture_anchors_found": len(anchor_matches),
        "pictures_in_manifest": len(picture_entries),
        "charts_available": successful_chart_count,
        "charts_inserted_inline": inline_type_counts["chart"],
        "charts_appended_as_fallback": fallback_type_counts["chart"],
        "photographs_available": successful_photograph_count,
        "photographs_inserted_inline": inline_type_counts["photograph"],
        "photographs_appended_as_fallback": fallback_type_counts[
            "photograph"
        ],
        "maps_available": successful_map_count,
        "maps_inserted_inline": inline_type_counts["map"],
        "maps_appended_as_fallback": fallback_type_counts["map"],
        "page_fallbacks_inserted": page_fallbacks_inserted,
        "document_fallbacks_inserted": len(document_fallbacks),
        "placement_records": placement_records,
        "ignored_picture_placeholders_removed": (
            ignored_picture_placeholders_removed
        ),
        "informative_picture_placeholders_preserved": (
            informative_picture_placeholders_preserved
        ),
        "unsupported_picture_placeholders_preserved": (
            unsupported_picture_placeholders_preserved
        ),
        "non_chart_placeholders_preserved": (
            informative_picture_placeholders_preserved
            + unsupported_picture_placeholders_preserved
        ),
        "unmatched_image_placeholders": max(
            len(generic_placeholders) - len(picture_entries),
            0,
        ),
        "pictures_without_placeholder": max(
            len(picture_entries) - len(found_anchor_ids),
            0,
        ),
    }

    return rendered.strip() + "\n", metadata


# ---------------------------------------------------------------------------
# Page boundaries and Chandra/Docling reconciliation
# ---------------------------------------------------------------------------


def replace_page_boundary_markdown(
    document_markdown: str, page_number: int, replacement: str
) -> tuple[str, bool]:
    """Replace exactly one bounded page while preserving all other structure."""

    start_marker = f"<!-- page-boundary:start:{page_number} -->"
    end_marker = f"<!-- page-boundary:end:{page_number} -->"
    pattern = re.compile(
        re.escape(start_marker) + r".*?" + re.escape(end_marker),
        re.DOTALL,
    )

    def _replace(match: re.Match[str]) -> str:
        return f"{start_marker}\n{replacement.strip()}\n{end_marker}"

    rendered, replacements = pattern.subn(_replace, document_markdown, count=1)
    return rendered, replacements == 1


def normalized_page_box(
    box: Any, page_width: float, page_height: float
) -> list[float] | None:
    """Normalize Docling or Chandra boxes to left, top, right, bottom."""

    if isinstance(box, dict):
        try:
            left = float(box["left"])
            right = float(box["right"])
            first_y = float(box["top"])
            second_y = float(box["bottom"])
        except (KeyError, TypeError, ValueError):
            return None
        top, bottom = sorted((first_y, second_y))
        if str(box.get("coord_origin") or "").upper() == "BOTTOMLEFT":
            coordinate_height = 1.0 if max(abs(top), abs(bottom)) <= 1.0 else page_height
            if coordinate_height <= 0:
                return None
            top, bottom = coordinate_height - bottom, coordinate_height - top
        values = [left, top, right, bottom]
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


def box_overlap_ratio(first: list[float], second: list[float]) -> float:
    """Return intersection over the smaller block area."""

    intersection_width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    intersection_height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = intersection_width * intersection_height
    first_area = max((first[2] - first[0]) * (first[3] - first[1]), 0.0)
    second_area = max((second[2] - second[0]) * (second[3] - second[1]), 0.0)
    return intersection / min(first_area, second_area) if min(first_area, second_area) else 0.0


def remove_markdown_table_blocks(markdown: str) -> str:
    """Remove model tables before inserting CSV-authoritative table blocks."""

    without_html = re.sub(
        r"<table\b[^>]*>.*?</table>",
        "",
        markdown,
        flags=re.DOTALL | re.IGNORECASE,
    )
    lines = without_html.splitlines()
    ranges = markdown_table_block_ranges(without_html)
    for start, end in reversed(ranges):
        del lines[start:end]
    return "\n".join(lines)


def locate_chandra_text_blocks(
    lines: list[str], blocks: list[dict[str, Any]]
) -> dict[int, int]:
    """Locate Chandra layout blocks in parsed Markdown in reading order."""

    located: dict[int, int] = {}
    search_start = 0
    for block_index, block in enumerate(blocks):
        candidates = [
            part.strip()
            for part in str(block.get("text") or "").splitlines()
            if len(markdown_anchor_text(part)) >= 6
        ]
        found = None
        for candidate in candidates[:4]:
            for line_index in range(search_start, len(lines)):
                if anchor_line_matches(lines[line_index], candidate):
                    found = line_index
                    break
            if found is not None:
                break
        if found is not None:
            located[block_index] = found
            search_start = found + 1
    return located


def chandra_authoritative_insertion_index(
    block_index: int,
    located_blocks: dict[int, int],
    line_count: int,
) -> int | None:
    """Place an authoritative block between neighboring Chandra text blocks."""

    following = [
        line_index
        for index, line_index in located_blocks.items()
        if index > block_index
    ]
    if following:
        return min(following)
    preceding = [
        line_index
        for index, line_index in located_blocks.items()
        if index < block_index
    ]
    if preceding:
        return min(max(preceding) + 1, line_count)
    return None


def reconcile_chandra_page_blocks(
    page: dict[str, Any],
    result: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Use Chandra prose while retaining authoritative structural blocks."""

    chandra_markdown = remove_markdown_table_blocks(
        str(result.get("parsed_markdown") or "")
    ).replace("<!-- image -->", "")
    original_path = Path(str(page.get("docling_markdown_file") or ""))
    original = read_optional_text(original_path) if original_path.is_file() else ""
    original_table_ranges = markdown_table_block_ranges(original or "")
    original_lines = (original or "").splitlines()
    original_table_blocks = [
        "\n".join(original_lines[start:end])
        for start, end in original_table_ranges
    ]
    page_width = float(page.get("routing_provenance", {}).get("page_width", 0.0) or 0.0)
    page_height = float(page.get("routing_provenance", {}).get("page_height", 0.0) or 0.0)
    authoritative: list[dict[str, Any]] = []
    for index, table in enumerate(page.get("tables", [])):
        csv_path = Path(str(table["csv_file"]))
        block = (
            original_table_blocks[index]
            if index < len(original_table_blocks)
            else (
                f"<!-- csv-table:{csv_path.name} -->\n"
                f"{csv_to_embedded_html_table(csv_path)}"
            )
        )
        authoritative.append({
            "kind": "table",
            "bounding_box": normalized_page_box(
                table.get("bounding_box"), page_width, page_height
            ),
            "content": block,
            "source": str(csv_path),
        })
    for picture in page.get("pictures", []):
        anchor_id = str(
            picture.get("anchor_id")
            or picture_anchor_identifier(
                int(page.get("page_number", 1)),
                int(picture.get("page_picture_number", 1)),
            )
        )
        authoritative.append({
            "kind": (
                "granite_picture"
                if picture.get("granite_task_type")
                else "excluded_picture"
                if picture.get("classification", {}).get("is_excluded")
                else "retained_picture"
            ),
            "bounding_box": normalized_page_box(
                picture.get("bounding_box"), page_width, page_height
            ),
            "content": f"<!-- picture-anchor:{anchor_id} -->",
            "source": picture.get("image_file"),
            "picture": picture,
        })

    chandra_blocks = result.get("layout_blocks") or []
    matched_chandra_indices: set[int] = set()
    for block in authoritative:
        if not block["bounding_box"]:
            continue
        best_match: tuple[float, int, dict[str, Any]] | None = None
        for candidate_index, candidate in enumerate(chandra_blocks):
            if candidate_index in matched_chandra_indices:
                continue
            candidate_label = str(candidate.get("label") or "").casefold()
            structurally_compatible = (
                "table" in candidate_label
                if block["kind"] == "table"
                else any(
                    marker in candidate_label
                    for marker in ("picture", "image", "figure", "chart")
                )
            )
            if not structurally_compatible:
                continue
            candidate_box = normalized_page_box(
                candidate.get("bounding_box"), 1.0, 1.0
            )
            overlap = (
                box_overlap_ratio(block["bounding_box"], candidate_box)
                if candidate_box
                else 0.0
            )
            if overlap >= 0.3 and (best_match is None or overlap > best_match[0]):
                best_match = (overlap, candidate_index, candidate)
        if best_match:
            _, candidate_index, candidate = best_match
            matched_chandra_indices.add(candidate_index)
            block["matched_chandra_block"] = candidate.get("block_number")
            block["matched_chandra_index"] = candidate_index

    lines = chandra_markdown.splitlines()
    located_chandra_blocks = locate_chandra_text_blocks(lines, chandra_blocks)
    for block in sorted(
        authoritative,
        key=lambda item: (
            item.get("matched_chandra_index", len(chandra_blocks)),
            (item["bounding_box"] or [0.0])[0],
        ),
        reverse=True,
    ):
        matched_index = block.get("matched_chandra_index")
        insertion = (
            chandra_authoritative_insertion_index(
                matched_index,
                located_chandra_blocks,
                len(lines),
            )
            if matched_index is not None
            else None
        )
        picture = block.get("picture")
        if picture is not None and insertion is None:
            picture["anchor_status"] = "page_fallback"
            picture["anchor_fallback_reason"] = (
                "chandra_text_neighbors_unavailable"
                if matched_index is not None
                else "chandra_picture_block_unmatched"
            )
            page.setdefault("picture_anchors", {})["status"] = "page_fallback"
            page["picture_anchors"]["reason"] = picture[
                "anchor_fallback_reason"
            ]
            block["placement"] = "page_fallback"
            continue
        if insertion is None:
            insertion = len(lines)
            block["placement"] = "page_fallback"
        else:
            block["placement"] = "exact"
            if picture is not None:
                picture["anchor_status"] = "exact"
                picture["anchor_fallback_reason"] = None
        lines[insertion:insertion] = ["", str(block["content"]), ""]

    unmatched_chandra = [
        int(block.get("block_number", 0) or 0)
        for index, block in enumerate(chandra_blocks)
        if index not in matched_chandra_indices
    ]
    partial_reasons = []
    if any(block["bounding_box"] is None for block in authoritative):
        partial_reasons.append("authoritative_block_missing_bbox")
    if authoritative and not chandra_blocks:
        partial_reasons.append("chandra_layout_blocks_unavailable")
    if any(
        block["bounding_box"] is not None
        and "matched_chandra_block" not in block
        for block in authoritative
    ):
        partial_reasons.append("authoritative_block_unmatched")
    if any(
        block.get("placement") == "page_fallback"
        for block in authoritative
    ):
        partial_reasons.append("authoritative_block_position_unresolved")
    metadata = {
        "status": "merge_partial" if partial_reasons else "merged",
        "method": "page_bbox_overlap_and_chandra_text_neighbors",
        "authoritative_block_count": len(authoritative),
        "matched_chandra_block_count": len(matched_chandra_indices),
        "unmatched_chandra_blocks_retained": unmatched_chandra,
        "partial_reasons": partial_reasons,
        "authoritative_blocks": [
            {
                key: value
                for key, value in block.items()
                if key not in {"content", "picture"}
            }
            for block in authoritative
        ],
    }
    return "\n".join(lines).strip(), metadata
