"""Form detection, structuring, and readable flattened-form text."""

from __future__ import annotations

import re
from collections import defaultdict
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
FILL_LINE_PATTERN = re.compile(
    r"(?:_{3,}|\.{5,}|-{5,})"
)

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


def analyze_form_structure(
    page_text: str,
    widget_count: int,
) -> dict[str, Any]:
    """
    Estimate whether a page has form-like structure.

    The detector uses layout signals instead of specific field names. This is
    important for WARC data because forms can use different labels and may be
    written in English, French, or another language.

    Interactive widgets are treated as strong evidence. Flattened forms are
    scored using checkboxes, explicit label/value lines, empty entry labels,
    and visible fill-in lines. The returned details are stored in the routing
    manifest so the decision can be explained later.
    """

    lines = [
        clean_layout_line(line)
        for line in nonempty_lines(page_text)
    ]
    lines = [line for line in lines if line]

    checkbox_count = sum(
        bool(CHECKBOX_PATTERN.search(line))
        for line in lines
    )
    inline_field_count = sum(
        bool(INLINE_FIELD_PATTERN.match(line))
        for line in lines
    )
    empty_field_count = sum(
        bool(EMPTY_FIELD_PATTERN.match(line))
        for line in lines
    )
    fill_line_count = sum(
        bool(FILL_LINE_PATTERN.search(line))
        for line in lines
    )
    short_line_count = sum(
        len(line.split()) <= 8
        for line in lines
    )
    long_paragraph_count = sum(
        len(line.split()) >= 25
        for line in lines
    )

    line_count = len(lines)
    short_line_ratio = (
        short_line_count / line_count
        if line_count
        else 0.0
    )
    long_paragraph_ratio = (
        long_paragraph_count / line_count
        if line_count
        else 0.0
    )

    # Native PDF widgets are direct evidence of an interactive form.
    if widget_count > 0:
        return {
            "is_form_candidate": True,
            "score": 100,
            "confidence": "high",
            "reasons": ["interactive_pdf_widgets"],
            "signals": {
                "widget_count": widget_count,
                "checkbox_count": checkbox_count,
                "inline_field_count": inline_field_count,
                "empty_field_count": empty_field_count,
                "fill_line_count": fill_line_count,
                "short_line_ratio": round(short_line_ratio, 3),
                "long_paragraph_ratio": round(long_paragraph_ratio, 3),
            },
        }

    score = 0
    reasons: list[str] = []

    if checkbox_count >= 2:
        score += 4
        reasons.append("multiple_checkboxes")
    elif checkbox_count == 1:
        score += 2
        reasons.append("one_checkbox")

    if inline_field_count >= 3:
        score += 4
        reasons.append("multiple_label_value_lines")
    elif inline_field_count == 2:
        score += 3
        reasons.append("two_label_value_lines")
    elif inline_field_count == 1:
        score += 1
        reasons.append("one_label_value_line")

    if empty_field_count >= 3:
        score += 3
        reasons.append("multiple_empty_entry_labels")
    elif empty_field_count >= 1:
        score += 1
        reasons.append("empty_entry_label")

    if fill_line_count >= 2:
        score += 2
        reasons.append("multiple_fill_in_lines")
    elif fill_line_count == 1:
        score += 1
        reasons.append("one_fill_in_line")

    # A high percentage of short lines supports the other signals, but it is
    # never enough on its own because reports also contain short headings.
    if (
        short_line_ratio >= 0.65
        and line_count >= 8
        and (checkbox_count + inline_field_count + empty_field_count) >= 2
    ):
        score += 1
        reasons.append("many_short_lines")

    # Pages dominated by long paragraphs are less likely to be forms.
    if long_paragraph_ratio >= 0.50:
        score -= 2
        reasons.append("mostly_long_paragraphs")

    is_candidate = score >= 4

    return {
        "is_form_candidate": is_candidate,
        "score": score,
        "confidence": "medium" if is_candidate else "low",
        "reasons": reasons,
        "signals": {
            "widget_count": widget_count,
            "checkbox_count": checkbox_count,
            "inline_field_count": inline_field_count,
            "empty_field_count": empty_field_count,
            "fill_line_count": fill_line_count,
            "short_line_ratio": round(short_line_ratio, 3),
            "long_paragraph_ratio": round(long_paragraph_ratio, 3),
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
    forms_folder.mkdir(parents=True, exist_ok=True)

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
