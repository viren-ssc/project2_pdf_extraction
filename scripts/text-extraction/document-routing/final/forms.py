"""Form detection, structuring, and readable flattened-form text."""

from __future__ import annotations

import re
from collections import defaultdict
from resource_admission import mkdir as resource_mkdir
from pathlib import Path
from typing import Any

from common import (
    nonempty_lines,
    normalize_text,
    normalized_output_language,
    read_json,
    require_files,
    write_json,
    write_text_secure,
)


# Form detection should not depend on a fixed list of field names. Real WARC
# documents may contain different form types, languages, and terminology.
# These patterns look for layout signals that are common across many forms.
CHECKED_MARKERS = ("[x]", "[X]", "☒", "✓", "✔", "■")
UNCHECKED_MARKERS = ("[ ]", "☐", "□")

CHECKBOX_PATTERN = re.compile(
    r"(?:\[\s*[xX ]?\s*\]|☐|☒|□|■|✓|✔)"
)
INLINE_FIELD_PATTERN = re.compile(
    r"^\s*[^:]{2,80}\s*:\s*\S.+$"
)
EMPTY_FIELD_PATTERN = re.compile(
    r"^\s*[^:]{2,80}\s*:\s*$"
)
FORM_DETECTION_POLICY_VERSION = "flattened-form-conservative-1.1"

# Unknown language stays explicit with bilingual labels.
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
    "unknown": {
        "interactive_title": "Interactive PDF form / Formulaire PDF interactif",
        "flattened_title": "Possible flattened form / Formulaire aplati possible",
        "not_extracted": "[Not extracted / Non extrait]",
        "unnamed_field": "Field / Champ",
    },
}


# ---------------------------------------------------------------------------
# Page-level form detection
# ---------------------------------------------------------------------------


def clean_layout_line(line: str) -> str:
    """Remove simple Markdown prefixes before checking a line's structure."""

    return re.sub(r"^[#>*-]+\s*", "", line.strip()).strip()


def overlaps_table(box: Any, table_boxes: list[dict[str, Any]]) -> bool:
    """Ignore form evidence substantially inside an established Docling table."""

    if not isinstance(box, dict):
        return bool(table_boxes)
    for table in table_boxes:
        if box.get("coord_origin") != table.get("coord_origin"):
            # Without a shared coordinate system, independence is unproven.
            return True
        left, right = sorted((box["left"], box["right"]))
        top, bottom = sorted((box["top"], box["bottom"]))
        table_top, table_bottom = sorted((table["top"], table["bottom"]))
        area = (right - left) * (bottom - top)
        intersection = max(0, min(right, table["right"]) - max(left, table["left"])) * max(
            0, min(bottom, table_bottom) - max(top, table_top)
        )
        if area > 0 and intersection / area >= 0.5:
            return True
    return False


def analyze_form_structure(
    page_text: str,
    widget_count: int,
    *,
    text_regions: list[dict[str, Any]] | None = None,
    table_boxes: list[dict[str, Any]] | None = None,
    native_page_text: str = "",
) -> dict[str, Any]:
    """Require repeated explicit controls or a dense set of short label/value lines.

    Native widgets remain authoritative. Table text, colon headings, list
    markers and arbitrary short lines cannot contribute flattened-form evidence.
    This detects candidates only; it never verifies field/value relationships.
    """

    tables = table_boxes or []
    excluded = 0
    native_lines_restored = False
    heading_controls_only = False
    if text_regions is not None:
        texts = []
        # Docling can collapse an entire page into one space-separated block.
        # Restore source line breaks only when its complete text agrees exactly;
        # never split prose by guessing where a label or control might begin.
        native_lines_restored = bool(
            len(text_regions) == 1 and native_page_text.strip()
            and " ".join(native_page_text.split())
            == " ".join(str(text_regions[0].get("text") or "").split())
        )
        for region in text_regions:
            heading = str(region.get("label") or "").casefold() in {"title", "section_header"}
            if heading and not native_lines_restored:
                continue
            if overlaps_table(region.get("bounding_box"), tables):
                excluded += 1
            else:
                texts.append(native_page_text if native_lines_restored else str(region.get("text") or ""))
                heading_controls_only = heading
        page_text = "\n".join(texts)
    lines = [clean_layout_line(line) for line in nonempty_lines(page_text)]
    lines = [line for line in lines if line]
    # A colon in a chapter title or prose introducing clauses is not a field.
    section_or_list = re.compile(
        r"^(?:(?:part|chapter|article|section|chapitre|partie)\b|"
        r"\([a-z0-9]+\)|[a-z0-9]+[.)]\s)", re.IGNORECASE
    )
    eligible = [line for line in lines if not section_or_list.match(line)]

    def short_label(value: str) -> bool:
        return 2 <= len(value.strip()) <= 40 and len(value.split()) <= 5

    checkbox_count = 0
    for line in eligible:
        marker = CHECKBOX_PATTERN.match(line)
        if marker and line[marker.end():].strip() and len(line.split()) <= 12:
            checkbox_count += 1
    inline_field_count = 0 if heading_controls_only else sum(
        bool(INLINE_FIELD_PATTERN.match(line))
        and short_label(line.split(":", 1)[0])
        and len(line.split(":", 1)[1].split()) <= 8
        for line in eligible
    )
    empty_field_count = sum(
        bool(EMPTY_FIELD_PATTERN.match(line)) and short_label(line[:-1])
        for line in eligible
    )
    # Underlines count only when attached to a short label. Separators and
    # isolated fill lines are insufficient, even if there are many of them.
    fill_line_count = 0
    for index, line in enumerate(eligible):
        match = re.fullmatch(r"(.+?)\s*:?[ \t]*_{3,}", line)
        if match and short_label(match[1].rstrip(": ")):
            fill_line_count += 1
        elif (EMPTY_FIELD_PATTERN.match(line) and short_label(line[:-1])
              and index + 1 < len(eligible)
              and re.fullmatch(r"_{3,}", eligible[index + 1])):
            fill_line_count += 1
    line_count = len(lines)
    reasons = []
    if widget_count:
        reasons = ["interactive_pdf_widgets"]
    elif checkbox_count >= 2:
        reasons = ["repeated_explicit_checkboxes"]
    elif fill_line_count >= 2:
        reasons = ["repeated_labelled_fill_lines"]
    elif (
        inline_field_count >= 3
        and inline_field_count / max(line_count, 1) >= 0.6
        and len(eligible) == line_count
        and not tables
    ):
        reasons = ["dense_short_label_value_lines"]
    is_candidate = bool(reasons)
    if excluded:
        reasons.append("table_regions_excluded")
    if not is_candidate:
        reasons.append("insufficient_independent_form_evidence")
    return {
        "policy_version": FORM_DETECTION_POLICY_VERSION,
        "is_form_candidate": is_candidate,
        "score": 100 if widget_count else 4 if is_candidate else 0,
        "confidence": "high" if widget_count else "medium" if is_candidate else "low",
        "reasons": reasons,
        "signals": {
            "widget_count": widget_count,
            "checkbox_count": checkbox_count,
            "inline_field_count": inline_field_count,
            "empty_field_count": empty_field_count,
            "fill_line_count": fill_line_count,
            "short_line_ratio": round(
                sum(len(line.split()) <= 8 for line in lines) / max(line_count, 1), 3
            ),
            "long_paragraph_ratio": round(
                sum(len(line.split()) >= 25 for line in lines) / max(line_count, 1), 3
            ),
            "table_regions_excluded": excluded,
            "native_lines_restored": native_lines_restored,
        },
    }


# ---------------------------------------------------------------------------
# Stage 2B: structured forms and readable form text
# ---------------------------------------------------------------------------


def is_checkbox_line(line: str) -> bool:
    stripped = line.strip()
    return (
        any(marker in stripped for marker in CHECKED_MARKERS)
        or any(marker in stripped for marker in UNCHECKED_MARKERS)
        or bool(
            re.match(r"^\s*[-*]?\s*\[\s*[xX ]?\s*\]", stripped)
        )
    )


def checkbox_state(line: str) -> bool | None:
    if any(marker in line for marker in CHECKED_MARKERS):
        return True

    if any(marker in line for marker in UNCHECKED_MARKERS):
        return False

    match = re.search(r"\[\s*([xX ]?)\s*\]", line)

    if match:
        return match.group(1).lower() == "x"

    return None


def checkbox_label(line: str) -> str:
    cleaned = re.sub(r"^\s*[-*]?\s*", "", line.strip())
    cleaned = re.sub(
        r"^\[\s*[xX ]?\s*\]\s*\|?\s*",
        "",
        cleaned,
    )

    for marker in CHECKED_MARKERS + UNCHECKED_MARKERS:
        cleaned = cleaned.replace(marker, "", 1).strip()

    return cleaned.strip(" |")


def generic_form_candidates(text: str) -> list[dict[str, Any]]:
    """
    Collect form fields that can be extracted without knowing the template.

    This intentionally handles only explicit structures that can be explained
    reliably: checkboxes, ``Label: value`` lines, and ``Label:`` lines. Raw
    Docling text is still preserved for fields whose relationships are unclear.
    """

    candidates: list[dict[str, Any]] = []
    lines = nonempty_lines(text)

    for index, line in enumerate(lines):
        if is_checkbox_line(line):
            label = checkbox_label(line)

            if label:
                candidates.append(
                    {
                        "field_type": "checkbox",
                        "label": label,
                        "value": checkbox_state(line),
                        "source": "checkbox_line",
                        "source_line": line,
                    }
                )

            continue

        inline_match = re.match(
            r"^\s*([^:]{2,80})\s*:\s*(.+?)\s*$",
            line,
        )

        if inline_match:
            candidates.append(
                {
                    "field_type": "text",
                    "label": inline_match.group(1).strip(),
                    "value": inline_match.group(2).strip(),
                    "source": "inline_label_value",
                    "source_line": line,
                }
            )
            continue

        empty_match = re.match(
            r"^\s*([^:]{2,80})\s*:\s*$",
            line,
        )

        if not empty_match:
            continue

        # A value immediately after ``Label:`` is useful, but we stop when the
        # next line looks like another field or a checkbox.
        value: str | None = None

        if index + 1 < len(lines):
            next_line = lines[index + 1].strip()
            next_is_field = bool(
                INLINE_FIELD_PATTERN.match(next_line)
                or EMPTY_FIELD_PATTERN.match(next_line)
                or is_checkbox_line(next_line)
            )

            if next_line and not next_is_field:
                value = next_line

        candidates.append(
            {
                "field_type": "text",
                "label": empty_match.group(1).strip(),
                "value": value,
                "source": (
                    "label_then_next_line"
                    if value is not None
                    else "empty_label"
                ),
                "source_line": line,
            }
        )

    return candidates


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


def structure_native_widgets(
    widgets: list[dict[str, Any]],
) -> dict[str, Any]:
    """Create a field dictionary from exact interactive PDF widget values."""

    fields: dict[str, dict[str, Any]] = {}

    for index, widget in enumerate(widgets, start=1):
        field_name = (
            str(widget.get("field_name") or "").strip()
            or f"unnamed_widget_{index}"
        )
        fields[field_name] = {
            "field_name": field_name,
            "field_label": widget.get("field_label"),
            "field_type": widget.get("field_type"),
            "value": widget.get("semantic_value"),
            "raw_value": widget.get("raw_value"),
            "field_flags": widget.get("field_flags", 0),
            "bbox": widget.get("bbox"),
            "page_number": widget.get("page_number"),
            "source": "pymupdf_widget",
        }

    return {
        "fields": fields,
        "metrics": {
            "widget_count": len(widgets),
            "values_found": sum(
                field["value"] is not None for field in fields.values()
            ),
        },
    }


def replace_route(
    routes: list[str],
    old_route: str,
    new_route: str,
) -> list[str]:
    replaced = [new_route if route == old_route else route for route in routes]

    if new_route not in replaced:
        replaced.append(new_route)

    return replaced


def run_form_processing(
    output_folder: Path,
) -> None:
    """Structure digital widgets or general form text into readable forms."""

    manifest_path = output_folder / "routing_manifest.json"
    markdown_path = output_folder / "document.md"
    widgets_path = output_folder / "forms" / "native_widgets.json"
    require_files(manifest_path, markdown_path, widgets_path)

    manifest = read_json(manifest_path)
    all_widgets = read_json(widgets_path)
    forms_folder = output_folder / "forms"
    resource_mkdir(forms_folder, parents=True, exist_ok=True)

    widgets_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for widget in all_widgets:
        widgets_by_page[int(widget.get("page_number", 1))].append(widget)

    form_results: list[dict[str, Any]] = []

    for page in manifest.get("pages", []):
        page_number = int(page["page_number"])
        page_widgets = widgets_by_page.get(page_number, [])
        page_language_info = page.get("detected_language") or manifest.get(
            "document_language",
            {},
        )
        output_language = normalized_output_language(
            page_language_info.get("language")
            if isinstance(page_language_info, dict)
            else page_language_info
        )
        language_source = (
            str(page_language_info.get("source") or "page_language")
            if isinstance(page_language_info, dict)
            else "page_language"
        )

        if page_widgets:
            structured = structure_native_widgets(page_widgets)
            page_result = {
                "page_number": page_number,
                "status": "success",
                "method": "pymupdf_native_widgets",
                "field_completeness": "complete",
                "schema_applied": False,
                **structured,
            }
            page["routes"] = replace_route(
                page.get("routes", []),
                "pymupdf_native_widgets",
                "pymupdf_native_widgets_structured",
            )

        elif page.get("form_candidate"):
            # A heterogeneous corpus cannot assume a known form template.
            # Preserve explicit candidates and record coverage uncertainty
            # separately from whether extraction executed successfully.
            source_text = Path(page["docling_text_file"]).read_text(
                encoding="utf-8"
            )
            candidates = generic_form_candidates(source_text)
            generic_fields = {
                f"field_{index:03d}": {
                    "field_name": f"field_{index:03d}",
                    "field_type": candidate["field_type"],
                    "field_label": candidate["label"],
                    "value": candidate["value"],
                    "source": candidate["source"],
                    "source_line": candidate["source_line"],
                }
                for index, candidate in enumerate(candidates, start=1)
            }
            page_result = {
                "page_number": page_number,
                "status": "success",
                "method": "docling_generic_form_parser",
                "field_completeness": "unknown",
                "schema_applied": False,
                "fields": generic_fields,
                "metrics": {
                    "candidate_count": len(candidates),
                },
                "generic_form_candidates": candidates,
            }
            page["routes"] = replace_route(
                page.get("routes", []),
                "docling_ocr_form_candidate",
                "docling_generic_form_extracted",
            )

        else:
            continue

        page_result["output_language"] = output_language
        page_result["language_source"] = language_source

        readable_text = render_generic_form(
            fields=page_result.get("fields", {}),
            method=page_result["method"],
            language=output_language,
        )

        readable_path = (
            forms_folder / f"page_{page_number:03d}_form_readable.txt"
        )
        write_text_secure(readable_path, readable_text)
        page_result["readable_text"] = readable_text.rstrip("\n")
        page_result["readable_text_file"] = str(readable_path)

        page_form_path = forms_folder / f"page_{page_number:03d}_form.json"
        write_json(page_form_path, page_result)

        page["form_result"] = {
            "status": page_result["status"],
            "method": page_result["method"],
            "output_language": output_language,
            "language_source": language_source,
            "result_file": str(page_form_path),
            "readable_text_file": str(readable_path),
        }
        form_results.append(page_result)

    structured_forms = {
        "source_pdf": manifest["source_pdf"],
        "form_page_count": len(form_results),
        "forms": form_results,
    }
    write_json(forms_folder / "structured_forms.json", structured_forms)

    manifest["structured_form_page_count"] = len(form_results)
    manifest["pages"] = manifest.get("pages", [])
    write_json(manifest_path, manifest)

    print("Structured form processing completed.")
    print(f"Form pages: {len(form_results)}")

    for form in form_results:
        print(
            f"Page {form['page_number']}: "
            f"{form['method']} ({form['status']})"
        )
