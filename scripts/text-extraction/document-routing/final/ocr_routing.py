"""Dependency-light quality routing for selective Chandra OCR escalation."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any


ROUTING_SCHEMA_VERSION = "chandra-routing-1.1"
CHANDRA_TASK_SCHEMA_VERSION = "chandra-task-1.0"
ROUTING_POLICY_VERSION = "selective-chandra-1.1-page-local-provenance"
ROUTING_MODES = {"off", "shadow", "enabled"}
QUALITY_SCORE_THRESHOLD = 5


def _ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _visible_characters(text: str) -> list[str]:
    return [character for character in text if not character.isspace()]


def _repetition_ratio(lines: list[str], words: list[str]) -> float:
    normalized_lines = [re.sub(r"\s+", " ", line.strip().lower()) for line in lines]
    normalized_lines = [line for line in normalized_lines if line]
    line_repetitions = sum(Counter(normalized_lines).values()) - len(set(normalized_lines))
    normalized_words = [word.lower() for word in words if len(word) >= 2]
    word_counts = Counter(normalized_words)
    repeated_words = sum(count - 3 for count in word_counts.values() if count > 3)
    evidence = line_repetitions + repeated_words
    return _ratio(evidence, max(len(normalized_lines) + len(normalized_words), 1))


def compute_quality_features(
    docling_text: str,
    native_text: str = "",
    *,
    page_width: float = 0.0,
    page_height: float = 0.0,
    rotation: int = 0,
    image_count: int = 0,
    picture_coverage: float = 0.0,
    table_coverage: float = 0.0,
    form_coverage: float = 0.0,
    text_like_coverage: float | None = None,
) -> dict[str, Any]:
    """Return cheap, explainable features without invoking another OCR model."""

    visible = _visible_characters(docling_text)
    words = re.findall(r"[^\W_]+(?:['’-][^\W_]+)*|\d+(?:[.,]\d+)?", docling_text, re.UNICODE)
    lines = [line for line in docling_text.splitlines() if line.strip()]
    alphabetic = sum(character.isalpha() for character in visible)
    numeric = sum(character.isdigit() for character in visible)
    replacement = sum(character == "\ufffd" for character in visible)
    control = sum(unicodedata.category(character) == "Cc" for character in visible)
    suspicious = sum(
        not (character.isalnum() or character in ".,:;!?%$€£¥+-/=()[]{}'\"&@#_–—•·")
        for character in visible
    )
    native_visible = len(_visible_characters(native_text))
    docling_visible = len(visible)
    page_area = max(float(page_width) * float(page_height), 1.0)
    text_density = docling_visible / page_area
    native_docling_ratio = _ratio(min(native_visible, docling_visible), max(native_visible, docling_visible))
    language_tokens = {word.casefold() for word in words}
    language_hits = sum(
        token in language_tokens
        for token in ("the", "and", "of", "le", "la", "les", "de", "et")
    )
    return {
        "character_count": docling_visible,
        "word_count": len(words),
        "line_count": len(lines),
        "alphabetic_ratio": round(_ratio(alphabetic, len(visible)), 6),
        "numeric_ratio": round(_ratio(numeric, len(visible)), 6),
        "replacement_ratio": round(_ratio(replacement, len(visible)), 6),
        "control_ratio": round(_ratio(control, len(visible)), 6),
        "suspicious_character_ratio": round(_ratio(suspicious, len(visible)), 6),
        "repetition_ratio": round(_repetition_ratio(lines, words), 6),
        "language_evidence_count": language_hits,
        "native_character_count": native_visible,
        "native_docling_agreement_ratio": round(native_docling_ratio, 6),
        "text_density": round(text_density, 9),
        "text_like_coverage": text_like_coverage,
        "picture_coverage": round(max(0.0, min(float(picture_coverage), 1.0)), 6),
        "table_coverage": round(max(0.0, min(float(table_coverage), 1.0)), 6),
        "form_coverage": round(max(0.0, min(float(form_coverage), 1.0)), 6),
        "image_count": int(image_count),
        "rotation": int(rotation) % 360,
        "page_width": float(page_width),
        "page_height": float(page_height),
    }


def route_page(
    features: dict[str, Any],
    *,
    mode: str,
    is_scan_candidate: bool,
    is_blank: bool = False,
    is_photograph_only: bool = False,
    is_flattened_form: bool = False,
    has_interactive_widgets: bool = False,
    manual_handwriting: bool = False,
    extraction_failed: bool = False,
    extraction_partial: bool = False,
    manual_force: bool = False,
) -> dict[str, Any]:
    """Return a versioned Chandra decision while protecting blank/photo pages."""

    if mode not in ROUTING_MODES:
        raise ValueError(f"Unsupported Chandra routing mode: {mode}")

    reasons: list[str] = []
    always_route = False
    excluded = False

    if manual_force or manual_handwriting:
        always_route = True
        reasons.append("manual_override")
    elif extraction_failed or extraction_partial:
        always_route = True
        reasons.append("docling_extraction_failure")
    elif is_flattened_form:
        always_route = True
        reasons.append("scanned_or_flattened_form")
    elif is_blank:
        excluded = True
        reasons.append("blank_page_exclusion")
    elif is_photograph_only:
        excluded = True
        reasons.append("photograph_only_exclusion")

    score = 0
    characters = int(features.get("character_count", 0) or 0)
    words = int(features.get("word_count", 0) or 0)
    text_like_coverage = features.get("text_like_coverage")

    if is_scan_candidate and not excluded:
        if characters == 0:
            score += 8
            reasons.append("nonblank_no_usable_text")
        elif characters < 40 or words < 8:
            score += 3
            reasons.append("low_text_yield")
        if float(features.get("replacement_ratio", 0.0) or 0.0) >= 0.01:
            score += 3
            reasons.append("replacement_characters")
        if float(features.get("suspicious_character_ratio", 0.0) or 0.0) >= 0.12:
            score += 2
            reasons.append("suspicious_characters")
        if float(features.get("repetition_ratio", 0.0) or 0.0) >= 0.10:
            score += 3
            reasons.append("repeated_ocr_patterns")
        if (
            text_like_coverage is not None
            and float(text_like_coverage) >= 0.08
            and characters < 100
        ):
            score += 3
            reasons.append("image_text_density_mismatch")
        if (
            int(features.get("native_character_count", 0) or 0) >= 100
            and float(features.get("native_docling_agreement_ratio", 1.0) or 0.0) < 0.25
        ):
            score += 2
            reasons.append("native_docling_disagreement")
        if int(features.get("rotation", 0) or 0) in {90, 270}:
            score += 1
            reasons.append("rotated_page")

    policy_selected = always_route or (
        is_scan_candidate and not excluded and score >= QUALITY_SCORE_THRESHOLD
    )
    selected = policy_selected and mode != "off"
    submit = selected and mode == "enabled"
    return {
        "schema_version": ROUTING_SCHEMA_VERSION,
        "policy_version": ROUTING_POLICY_VERSION,
        "mode": mode,
        "selected": selected,
        "submit": submit,
        "decision": (
            "route"
            if submit
            else "shadow_route"
            if selected and mode == "shadow"
            else "do_not_route"
        ),
        "priority": "hard_failure" if extraction_failed or extraction_partial else "form_or_handwriting" if always_route else "quality_fallback",
        "score": score,
        "threshold": QUALITY_SCORE_THRESHOLD,
        "reasons": reasons or ["quality_acceptable"],
        "features": features,
        "is_scan_candidate": bool(is_scan_candidate),
        "is_blank": bool(is_blank),
        "is_photograph_only": bool(is_photograph_only),
        "is_flattened_form": bool(is_flattened_form),
        "manual_force": bool(manual_force),
        "extraction_failed": bool(extraction_failed),
        "extraction_partial": bool(extraction_partial),
        "interactive_widgets_authoritative": bool(has_interactive_widgets),
    }


def _resolved_within(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=True))
        return True
    except (OSError, ValueError):
        return False


def validate_chandra_task(task: Any, trusted_run_roots: set[Path]) -> dict[str, Any]:
    """Validate an immutable Chandra task and all paths crossing queue trust."""

    if not isinstance(task, dict):
        raise ValueError("Chandra task must be a JSON object")
    required = {
        "schema_version", "task_type", "source_run_folder", "source_pdf",
        "page_number", "image", "output_folder", "prompt_name", "prompt_version",
        "dpi", "max_tokens", "temperature", "top_p", "priority",
    }
    optional = {"routing_reasons", "system_prompt"}
    if not required.issubset(task) or set(task) - required - optional:
        raise ValueError(f"Chandra task fields differ: missing={sorted(required - set(task))}, unexpected={sorted(set(task) - required - optional)}")
    if task["schema_version"] != CHANDRA_TASK_SCHEMA_VERSION or task["task_type"] != "chandra_ocr":
        raise ValueError("Unsupported Chandra task schema or type")
    if type(task["page_number"]) is not int or task["page_number"] < 1:
        raise ValueError("Chandra page_number must be a positive integer")
    run = Path(str(task["source_run_folder"])).expanduser().resolve(strict=True)
    allowed = {root.expanduser().resolve(strict=True) for root in trusted_run_roots}
    if run not in allowed:
        raise ValueError(f"Untrusted Chandra source run: {run}")
    for field in ("source_pdf", "image", "output_folder"):
        candidate = Path(str(task[field])).expanduser().resolve(strict=False)
        if not _resolved_within(candidate, run):
            raise ValueError(f"Chandra {field} escapes source run: {candidate}")
    if Path(str(task["image"])).suffix.lower() != ".png":
        raise ValueError("Chandra page image must be PNG")
    if task["prompt_name"] != "ocr_layout" or task["dpi"] != 200:
        raise ValueError("Chandra must use packaged ocr_layout at 200 DPI")
    if task["max_tokens"] != 12_384 or task["temperature"] != 0 or task["top_p"] != 0.1:
        raise ValueError("Chandra generation settings differ from policy")
    reasons = task.get("routing_reasons", [])
    if (
        not isinstance(reasons, list)
        or len(reasons) > 16
        or any(not isinstance(reason, str) or not reason or len(reason) > 80 for reason in reasons)
    ):
        raise ValueError("Chandra routing_reasons must be a bounded string list")
    system_prompt = task.get("system_prompt")
    if system_prompt is not None and (
        not isinstance(system_prompt, str)
        or not system_prompt.strip()
        or len(system_prompt) > 2000
    ):
        raise ValueError("Chandra system_prompt must be a bounded nonempty string")
    return dict(task)


def stable_page_task_id(task: dict[str, Any]) -> str:
    identity = {key: task[key] for key in ("source_run_folder", "page_number", "image", "prompt_version")}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    return f"chandra-p{int(task['page_number']):04d}-{digest}"
