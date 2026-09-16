"""Dependency-light evidence collection and page-level OCR routing."""

from __future__ import annotations

import csv
import difflib
import hashlib
import io
import json
import math
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any


ROUTING_SCHEMA_VERSION = "ocr-routing-2.0"
CHANDRA_TASK_SCHEMA_VERSION = "chandra-task-2.0"
ROUTING_POLICY_VERSION = "cpu-first-ocr-2.0"
ROUTING_MODES = {"off", "shadow", "enabled"}
PAGE_CLASSES = {
    "digital_text",
    "printed_scan",
    "degraded_text_layer",
    "formula_page",
    "handwriting_or_flattened_form",
    "blank_or_photograph_only",
}
DEFAULT_POLICY_PATH = Path(__file__).with_name("routing-policy-v2.json")

WORD_PATTERN = re.compile(
    r"[^\W_]+(?:['\u2019-][^\W_]+)*|\d+(?:[.,]\d+)?", re.UNICODE
)
CID_PATTERN = re.compile(r"(?:\(cid:\d+\)|cid:\d+)", re.IGNORECASE)
MATH_FONT_PATTERN = re.compile(
    r"(?:math|symbol|cmsy|cmmi|cmex|stix|euler|mathematica)", re.IGNORECASE
)
STRONG_MATH_CHARACTERS = set(
    "\u2200\u2202\u2203\u2205\u2207\u2208\u2209\u220b\u220f\u2211\u221a\u221d"
    "\u221e\u2220\u2227\u2228\u2229\u222a\u222b\u2248\u2260\u2261\u2264\u2265"
    "\u2282\u2283\u2286\u2287\u2295\u2297\u22a5\u03b1\u03b2\u03b3\u03b4\u03b5"
    "\u03b8\u03bb\u03bc\u03c0\u03c1\u03c3\u03c6\u03c9\u0393\u0394\u0398\u039b"
    "\u03a0\u03a3\u03a6\u03a9\u00b2\u00b3\u2070\u2071\u2074\u2075\u2076\u2077"
    "\u2078\u2079\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089"
)
COMMON_ENGLISH = {
    "the", "and", "of", "to", "in", "for", "with", "from", "is", "are",
    "this", "that", "by", "on", "as", "canada", "government", "page",
}
COMMON_FRENCH = {
    "le", "la", "les", "de", "des", "du", "et", "pour", "avec", "dans",
    "est", "sont", "ce", "cette", "par", "sur", "canada", "gouvernement", "page",
}


def _ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _visible_characters(text: str) -> list[str]:
    return [character for character in text if not character.isspace()]


def normalize_for_comparison(text: str) -> str:
    """Return neutral OCR-comparison text without changing retained output."""

    normalized = unicodedata.normalize("NFKC", text or "").casefold()
    normalized = re.sub(r"[^\w\s]", " ", normalized, flags=re.UNICODE)
    return " ".join(normalized.split())


def edit_similarity(first: str, second: str) -> float | None:
    """Measure normalized edit similarity, or None when either side is empty."""

    left = normalize_for_comparison(first)
    right = normalize_for_comparison(second)
    if not left or not right:
        return None
    return round(difflib.SequenceMatcher(None, left, right).ratio(), 6)


def corrupt_text_layer_features(text: str) -> dict[str, Any]:
    """Find strong signs that nominal native PDF text is unusable."""

    visible = _visible_characters(text)
    replacement_count = text.count("\ufffd")
    cid_count = len(CID_PATTERN.findall(text))
    private_use_count = sum(
        unicodedata.category(character) == "Co" for character in visible
    )
    control_count = sum(
        unicodedata.category(character) == "Cc" for character in visible
    )
    suspicious_count = replacement_count + private_use_count + control_count
    suspicious_ratio = _ratio(suspicious_count, len(visible))
    corrupt = bool(
        cid_count
        or replacement_count >= 2
        or private_use_count >= 2
        or suspicious_ratio >= 0.02
    )
    return {
        "corrupt": corrupt,
        "replacement_count": replacement_count,
        "cid_count": cid_count,
        "private_use_count": private_use_count,
        "control_count": control_count,
        "suspicious_ratio": round(suspicious_ratio, 6),
    }


def parse_tesseract_tsv(tsv_text: str, plain_text: str = "") -> dict[str, Any]:
    """Summarize word confidence and layout evidence from Tesseract TSV."""

    words: list[str] = []
    confidences: list[float] = []
    word_areas = 0
    page_area = 0
    words_by_line: dict[tuple[str, str, str, str], list[str]] = {}
    occupied_lines: set[tuple[str, str, str, str]] = set()
    candidate_lines: set[tuple[str, str, str, str]] = set()
    if tsv_text.strip():
        reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t")
        expected = {"level", "page_num", "block_num", "par_num", "line_num", "text", "conf"}
        if not reader.fieldnames or not expected.issubset(reader.fieldnames):
            raise ValueError("Tesseract TSV is missing required columns")
        for row in reader:
            level = str(row.get("level") or "")
            try:
                width = max(int(float(row.get("width") or 0)), 0)
                height = max(int(float(row.get("height") or 0)), 0)
            except ValueError:
                width = height = 0
            if level == "1":
                page_area = max(page_area, width * height)
            line_key = tuple(str(row.get(key) or "") for key in (
                "page_num", "block_num", "par_num", "line_num"
            ))
            if level in {"4", "5"}:
                candidate_lines.add(line_key)
            if level != "5":
                continue
            word = str(row.get("text") or "").strip()
            try:
                confidence = float(row.get("conf") or -1)
            except ValueError:
                confidence = -1.0
            if word:
                words.append(word)
                words_by_line.setdefault(line_key, []).append(word)
                word_areas += width * height
                occupied_lines.add(line_key)
                if confidence >= 0:
                    confidences.append(confidence)

    structured_lines: list[str] = []
    previous_line: tuple[str, str, str, str] | None = None
    for line_key, line_words in words_by_line.items():
        if previous_line is not None and line_key[:3] != previous_line[:3]:
            structured_lines.append("")
        structured_lines.append(" ".join(line_words))
        previous_line = line_key
    text = plain_text if plain_text else "\n".join(structured_lines)
    tokens = [token.casefold() for token in WORD_PATTERN.findall(text)]
    lexical_hits = sum(token in COMMON_ENGLISH or token in COMMON_FRENCH for token in tokens)
    token_counts = Counter(tokens)
    repeated = sum(count - 3 for count in token_counts.values() if count > 3)
    visible = _visible_characters(text)
    suspicious = corrupt_text_layer_features(text)
    low_confidence = sum(value < 60.0 for value in confidences)
    return {
        "execution_succeeded": True,
        "text": text,
        "word_count": len(words),
        "mean_confidence": round(statistics.fmean(confidences), 4) if confidences else 0.0,
        "median_confidence": round(statistics.median(confidences), 4) if confidences else 0.0,
        "low_confidence_fraction": round(_ratio(low_confidence, len(confidences)), 6),
        "empty_line_rate": round(
            1.0 - _ratio(len(occupied_lines), len(candidate_lines)), 6
        ) if candidate_lines else 0.0,
        "recognized_text_coverage": round(_ratio(word_areas, page_area), 6),
        "lexicality": round(_ratio(lexical_hits, len(tokens)), 6),
        "repeated_token_fraction": round(_ratio(repeated, len(tokens)), 6),
        "replacement_character_count": suspicious["replacement_count"],
        "suspicious_output": bool(suspicious["corrupt"] or CID_PATTERN.search(text)),
        "character_count": len(visible),
    }


def failed_tesseract_features(error: str) -> dict[str, Any]:
    """Return a stable feature record for a failed Tesseract invocation."""

    return {
        "execution_succeeded": False,
        "error": error,
        "text": "",
        "word_count": 0,
        "mean_confidence": 0.0,
        "median_confidence": 0.0,
        "low_confidence_fraction": 1.0,
        "empty_line_rate": 1.0,
        "recognized_text_coverage": 0.0,
        "lexicality": 0.0,
        "repeated_token_fraction": 0.0,
        "replacement_character_count": 0,
        "suspicious_output": False,
        "character_count": 0,
    }


def compute_image_quality(
    image_path: Path, *, effective_source_dpi: float = 300.0
) -> dict[str, Any]:
    """Compute inexpensive grayscale quality signals for an OCR page image."""

    from PIL import Image, ImageFilter, ImageStat

    with Image.open(image_path) as source:
        gray = source.convert("L")
        gray.thumbnail((1200, 1200))
        pixels = list(gray.getdata())
        histogram = gray.histogram()
        total = max(sum(histogram), 1)
        entropy = -sum(
            (count / total) * math.log2(count / total)
            for count in histogram
            if count
        )
        contrast = ImageStat.Stat(gray).stddev[0]
        edges = gray.filter(ImageFilter.FIND_EDGES)
        sharpness = ImageStat.Stat(edges).var[0]
        dark_fraction = _ratio(sum(value < 64 for value in pixels), len(pixels))
        light_fraction = _ratio(sum(value > 245 for value in pixels), len(pixels))
        foreground_fraction = _ratio(sum(value < 220 for value in pixels), len(pixels))
        width, height = gray.size
        border_width = max(1, min(width, height) // 100)
        border = []
        border.extend(gray.crop((0, 0, width, border_width)).getdata())
        border.extend(gray.crop((0, height - border_width, width, height)).getdata())
        border.extend(gray.crop((0, 0, border_width, height)).getdata())
        border.extend(gray.crop((width - border_width, 0, width, height)).getdata())
        border_noise = _ratio(sum(value < 180 for value in border), len(border))

        # Estimate skew on a small copy so the probe remains cheap at scale.
        skew_image = gray.copy()
        skew_image.thumbnail((300, 300))
        skew_pixels = list(skew_image.getdata())
        skew_width, skew_height = skew_image.size
        centroids: list[tuple[float, float]] = []
        bands = 16
        for band_index in range(bands):
            top = band_index * skew_height // bands
            bottom = max((band_index + 1) * skew_height // bands, top + 1)
            point_count = 0
            x_sum = 0
            y_sum = 0
            for y in range(top, bottom):
                row_offset = y * skew_width
                for x in range(skew_width):
                    if skew_pixels[row_offset + x] < 180:
                        point_count += 1
                        x_sum += x
                        y_sum += y
            if point_count >= 10:
                centroids.append((
                    x_sum / point_count,
                    y_sum / point_count,
                ))
        if len(centroids) >= 2:
            mean_x = statistics.fmean(point[0] for point in centroids)
            mean_y = statistics.fmean(point[1] for point in centroids)
            denominator = sum((point[1] - mean_y) ** 2 for point in centroids)
            slope = _ratio(
                sum((point[1] - mean_y) * (point[0] - mean_x) for point in centroids),
                denominator,
            )
            skew_degrees = math.degrees(math.atan(slope))
        else:
            skew_degrees = 0.0
    return {
        "effective_source_dpi": round(float(effective_source_dpi), 2),
        "contrast_stddev": round(float(contrast), 4),
        "grayscale_entropy": round(float(entropy), 4),
        "foreground_fraction": round(float(foreground_fraction), 6),
        "dark_fraction": round(float(dark_fraction), 6),
        "light_fraction": round(float(light_fraction), 6),
        "edge_variance": round(float(sharpness), 4),
        "estimated_skew_degrees": round(float(skew_degrees), 4),
        "clipping_fraction": round(float(dark_fraction), 6),
        "page_border_noise": round(float(border_noise), 6),
    }


def math_span_evidence(spans: list[dict[str, Any]]) -> dict[str, Any]:
    """Find corroborated mathematical typography and layout signals."""

    regions: list[dict[str, Any]] = []
    signals: list[str] = []
    for span in spans:
        text = str(span.get("text") or "")
        strong_characters = [character for character in text if character in STRONG_MATH_CHARACTERS]
        font = str(span.get("font") or "")
        font_signal = bool(MATH_FONT_PATTERN.search(font))
        layout_signal = bool(
            re.search(r"\b[A-Za-z]\s*[=<>]\s*[^\n]{2,}", text)
            or re.search(r"\([^\n]{1,40}\)\s*\(?\d{1,3}\)?\s*$", text)
            or ("/" in text and any(character.isdigit() for character in text))
        )
        if strong_characters or (font_signal and layout_signal):
            region = {
                "bounding_box": span.get("bbox"),
                "source": "pymupdf_span",
                "signals": [],
            }
            if strong_characters:
                region["signals"].append("mathematical_unicode")
                signals.append("mathematical_unicode")
            if font_signal:
                region["signals"].append("mathematical_font")
                signals.append("mathematical_font")
            if layout_signal:
                region["signals"].append("mathematical_layout")
                signals.append("mathematical_layout")
            regions.append(region)
    joined_text = " ".join(str(span.get("text") or "") for span in spans)
    corroborated_layout = bool(
        re.search(
            r"\b[A-Za-z][A-Za-z0-9_]*\s*=\s*[^\n]{1,80}"
            r"(?:[/^_]|\(\s*\d{1,3}\s*\))",
            joined_text,
        )
        or re.search(
            r"\[\s*[-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?)+\s*\]",
            joined_text,
        )
    )
    if corroborated_layout and not regions:
        boxes = [
            span.get("bbox") for span in spans
            if isinstance(span.get("bbox"), (list, tuple))
            and len(span["bbox"]) == 4
        ]
        bounding_box = None
        if boxes:
            bounding_box = [
                min(float(box[0]) for box in boxes),
                min(float(box[1]) for box in boxes),
                max(float(box[2]) for box in boxes),
                max(float(box[3]) for box in boxes),
            ]
        regions.append({
            "bounding_box": bounding_box,
            "source": "pymupdf_span",
            "signals": ["corroborated_mathematical_layout"],
        })
        signals.append("corroborated_mathematical_layout")
    return {
        "is_formula_page": bool(regions),
        "signals": sorted(set(signals)),
        "regions": regions,
    }


def combine_formula_evidence(
    native_evidence: dict[str, Any] | None,
    docling_regions: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Combine PyMuPDF and credible Docling formula-region evidence."""

    native = native_evidence or {}
    regions = list(native.get("regions") or [])
    signals = list(native.get("signals") or [])
    for region in docling_regions or []:
        regions.append({**region, "source": "docling_formula"})
        signals.append("docling_formula_region")
    return {
        "is_formula_page": bool(regions),
        "signals": sorted(set(signals)),
        "regions": regions,
    }


def classify_page(
    *,
    native_text: str,
    is_scan_candidate: bool,
    is_blank: bool,
    is_photograph_only: bool,
    has_formula: bool,
    is_flattened_form: bool,
    manual_handwriting: bool = False,
    raster_coverage: float = 0.0,
) -> tuple[str, list[str]]:
    """Assign exactly one primary page class using strict precedence."""

    if is_blank or is_photograph_only:
        return "blank_or_photograph_only", [
            "blank_page_exclusion" if is_blank else "photograph_only_exclusion"
        ]
    if has_formula:
        return "formula_page", ["formula_evidence"]
    if manual_handwriting or is_flattened_form:
        return "handwriting_or_flattened_form", [
            "manual_handwriting" if manual_handwriting else "scanned_or_flattened_form"
        ]
    corruption = corrupt_text_layer_features(native_text)
    if native_text.strip() and float(raster_coverage) >= 0.70:
        return "degraded_text_layer", ["raster_dominated_native_text_layer"]
    if native_text.strip() and corruption["corrupt"]:
        return "degraded_text_layer", ["corrupt_native_text_layer"]
    if not is_scan_candidate and native_text.strip():
        return "digital_text", ["valid_native_text"]
    return "printed_scan", ["ordinary_printed_scan"]


def load_routing_policy(path: Path | None = None) -> dict[str, Any]:
    """Load and strictly validate a versioned explainable routing policy."""

    policy_path = (path or DEFAULT_POLICY_PATH).expanduser().resolve(strict=True)
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    required = {
        "schema_version", "policy_version", "deployment_status", "thresholds",
    }
    if not isinstance(policy, dict) or set(policy) != required:
        raise ValueError("Routing policy fields differ from the supported schema")
    if policy["schema_version"] != "ocr-routing-policy-1.0":
        raise ValueError("Unsupported routing policy schema")
    thresholds = policy.get("thresholds")
    expected_thresholds = {
        "minimum_word_count", "minimum_mean_confidence",
        "minimum_median_confidence", "maximum_low_confidence_fraction",
        "maximum_empty_line_rate", "minimum_text_coverage",
        "minimum_lexicality", "maximum_repeated_token_fraction",
        "minimum_cross_output_similarity", "maximum_failed_checks",
    }
    if not isinstance(thresholds, dict) or set(thresholds) != expected_thresholds:
        raise ValueError("Routing policy thresholds differ from the supported schema")
    if policy["deployment_status"] not in {"shadow", "production"}:
        raise ValueError("Routing policy deployment_status must be shadow or production")
    return {**policy, "path": str(policy_path)}


def compute_quality_features(
    docling_text: str,
    native_text: str = "",
    *,
    tesseract_quality: dict[str, Any] | None = None,
    image_quality: dict[str, Any] | None = None,
    **page_evidence: Any,
) -> dict[str, Any]:
    """Combine retained text, Tesseract, image, and cross-output evidence."""

    visible = _visible_characters(docling_text)
    words = WORD_PATTERN.findall(docling_text)
    lines = [line for line in docling_text.splitlines() if line.strip()]
    repeated_lines = Counter(re.sub(r"\s+", " ", line.casefold()) for line in lines)
    repeated = sum(count - 1 for count in repeated_lines.values() if count > 1)
    native_visible = len(_visible_characters(native_text))
    page_width = float(page_evidence.get("page_width", 0.0) or 0.0)
    page_height = float(page_evidence.get("page_height", 0.0) or 0.0)
    tesseract = dict(tesseract_quality or {})
    return {
        "character_count": len(visible),
        "word_count": len(words),
        "line_count": len(lines),
        "replacement_ratio": round(_ratio(docling_text.count("\ufffd"), len(visible)), 6),
        "repetition_ratio": round(_ratio(repeated, len(lines)), 6),
        "native_character_count": native_visible,
        "native_docling_edit_similarity": edit_similarity(native_text, docling_text),
        "tesseract_docling_edit_similarity": edit_similarity(
            str(tesseract.get("text") or ""), docling_text
        ),
        "tesseract_native_edit_similarity": edit_similarity(
            str(tesseract.get("text") or ""), native_text
        ),
        "text_density": round(_ratio(len(visible), max(page_width * page_height, 1.0)), 9),
        "tesseract_quality": tesseract,
        "image_quality": dict(image_quality or {}),
        **page_evidence,
    }


def tesseract_quality_gate(
    tesseract: dict[str, Any],
    features: dict[str, Any],
    policy: dict[str, Any],
    *,
    nonblank: bool,
) -> tuple[bool, list[str]]:
    """Apply the calibrated, explainable Tesseract acceptance rule."""

    if not tesseract.get("execution_succeeded"):
        return False, ["tesseract_execution_failed"]
    if nonblank and int(tesseract.get("word_count", 0) or 0) == 0:
        return False, ["tesseract_nonblank_zero_yield"]
    thresholds = policy["thresholds"]
    failures: list[str] = []
    checks = (
        (
            int(tesseract.get("word_count", 0) or 0)
            < thresholds["minimum_word_count"],
            "tesseract_low_word_count",
        ),
        (
            float(tesseract.get("mean_confidence", 0.0) or 0.0)
            < thresholds["minimum_mean_confidence"],
            "tesseract_low_mean_confidence",
        ),
        (
            float(tesseract.get("median_confidence", 0.0) or 0.0)
            < thresholds["minimum_median_confidence"],
            "tesseract_low_median_confidence",
        ),
        (
            float(tesseract.get("low_confidence_fraction", 0.0) or 0.0)
            > thresholds["maximum_low_confidence_fraction"],
            "tesseract_many_low_confidence_words",
        ),
        (
            float(tesseract.get("empty_line_rate", 0.0) or 0.0)
            > thresholds["maximum_empty_line_rate"],
            "tesseract_incomplete_regions",
        ),
        (
            float(tesseract.get("recognized_text_coverage", 0.0) or 0.0)
            < thresholds["minimum_text_coverage"],
            "tesseract_low_text_coverage",
        ),
        (
            float(tesseract.get("lexicality", 0.0) or 0.0)
            < thresholds["minimum_lexicality"],
            "tesseract_low_lexicality",
        ),
        (
            float(tesseract.get("repeated_token_fraction", 0.0) or 0.0)
            > thresholds["maximum_repeated_token_fraction"],
            "tesseract_repeated_tokens",
        ),
        (
            bool(tesseract.get("suspicious_output")),
            "tesseract_suspicious_output",
        ),
    )
    failures.extend(reason for failed, reason in checks if failed)
    similarities = [
        features.get("tesseract_docling_edit_similarity"),
        features.get("tesseract_native_edit_similarity"),
    ]
    comparable = [float(value) for value in similarities if value is not None]
    if comparable and max(comparable) < thresholds["minimum_cross_output_similarity"]:
        failures.append("tesseract_cross_output_disagreement")
    accepted = len(failures) <= int(thresholds["maximum_failed_checks"])
    return accepted, failures


def route_page(
    features: dict[str, Any],
    *,
    mode: str,
    page_class: str | None = None,
    policy: dict[str, Any] | None = None,
    is_scan_candidate: bool = False,
    is_blank: bool = False,
    is_photograph_only: bool = False,
    is_flattened_form: bool = False,
    has_interactive_widgets: bool = False,
    manual_handwriting: bool = False,
    extraction_failed: bool = False,
    extraction_partial: bool = False,
    manual_force: bool = False,
    has_formula: bool = False,
) -> dict[str, Any]:
    """Select native, Tesseract, or Chandra using strict page precedence."""

    if mode not in ROUTING_MODES:
        raise ValueError(f"Unsupported Chandra routing mode: {mode}")
    selected_class = page_class or (
        "blank_or_photograph_only" if is_blank or is_photograph_only
        else "formula_page" if has_formula
        else "handwriting_or_flattened_form" if manual_handwriting or is_flattened_form
        else "printed_scan" if is_scan_candidate
        else "digital_text"
    )
    if selected_class not in PAGE_CLASSES:
        raise ValueError(f"Unsupported page class: {selected_class}")
    loaded_policy = policy or load_routing_policy()
    reasons: list[str] = []
    selected_source = "native"
    policy_selected = False
    requires_production_policy = False
    priority = "quality_fallback"

    if selected_class == "blank_or_photograph_only":
        reasons.append("blank_page_exclusion" if is_blank else "photograph_only_exclusion")
        selected_source = "none"
    elif manual_force:
        policy_selected = True
        selected_source = "chandra"
        priority = "manual"
        reasons.append("manual_override")
    elif selected_class == "formula_page":
        policy_selected = True
        selected_source = "chandra"
        priority = "formula_or_specialized"
        reasons.append("formula_page_always_chandra")
    elif selected_class == "handwriting_or_flattened_form":
        policy_selected = True
        selected_source = "chandra"
        priority = "formula_or_specialized"
        reasons.append(
            "manual_handwriting" if manual_handwriting else "scanned_or_flattened_form"
        )
    elif extraction_failed or extraction_partial:
        policy_selected = True
        selected_source = "chandra"
        priority = "hard_failure"
        reasons.append("docling_extraction_failure")
    elif selected_class == "digital_text":
        reasons.append("valid_native_text_retained")
    else:
        accepted, gate_reasons = tesseract_quality_gate(
            dict(features.get("tesseract_quality") or {}),
            features,
            loaded_policy,
            nonblank=not is_blank,
        )
        reasons.extend(gate_reasons)
        if accepted:
            selected_source = "tesseract"
            reasons.append("tesseract_quality_acceptable")
        else:
            policy_selected = True
            requires_production_policy = True
            selected_source = "chandra"

    selected = policy_selected and mode != "off"
    policy_is_deployable = loaded_policy["deployment_status"] == "production"
    submit = (
        policy_selected
        and mode == "enabled"
        and (not requires_production_policy or policy_is_deployable)
    )
    if requires_production_policy and mode == "enabled" and not policy_is_deployable:
        reasons.append("shadow_policy_not_deployable")
    shadow_selected_source = "chandra" if policy_selected else None
    if policy_selected and not submit:
        if int(features.get("native_character_count", 0) or 0) > 0:
            selected_source = "native"
        elif str(features.get("tesseract_quality", {}).get("text") or "").strip():
            selected_source = "tesseract"
        else:
            selected_source = "docling"
    return {
        "schema_version": ROUTING_SCHEMA_VERSION,
        "policy_version": str(loaded_policy["policy_version"]),
        "policy_path": str(loaded_policy.get("path") or ""),
        "policy_deployment_status": loaded_policy["deployment_status"],
        "mode": mode,
        "page_class": selected_class,
        "selected_text_source": selected_source,
        "shadow_selected_text_source": shadow_selected_source,
        "selected": selected,
        "submit": submit,
        "decision": "route" if submit else "shadow_route" if selected else "do_not_route",
        "priority": priority,
        "reasons": reasons or ["quality_acceptable"],
        "features": features,
        "is_scan_candidate": bool(is_scan_candidate),
        "is_blank": bool(is_blank),
        "is_photograph_only": bool(is_photograph_only),
        "is_flattened_form": bool(is_flattened_form),
        "manual_force": bool(manual_force),
        "interactive_widgets_authoritative": bool(has_interactive_widgets),
    }


def _resolved_within(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=True))
        return True
    except (OSError, ValueError):
        return False


def validate_chandra_task(task: Any, trusted_run_roots: set[Path]) -> dict[str, Any]:
    """Validate an immutable Chandra task and all queue-bound provenance."""

    if not isinstance(task, dict):
        raise ValueError("Chandra task must be a JSON object")
    required = {
        "schema_version", "task_type", "source_run_folder", "source_pdf",
        "page_number", "image", "output_folder", "prompt_name", "prompt_version",
        "dpi", "max_tokens", "temperature", "top_p", "priority", "route_class",
        "expected_language", "formula_region_hints",
    }
    optional = {"model_id", "routing_reasons", "system_prompt"}
    missing = required - set(task)
    unexpected = set(task) - required - optional
    if missing or unexpected:
        raise ValueError(
            "Chandra task fields differ: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    if (
        task["schema_version"] != CHANDRA_TASK_SCHEMA_VERSION
        or task["task_type"] != "chandra_ocr"
    ):
        raise ValueError("Unsupported Chandra task schema or type")
    if task["route_class"] not in PAGE_CLASSES:
        raise ValueError("Chandra route_class is unsupported")
    if task["expected_language"] not in {"en", "fr", "unknown"}:
        raise ValueError("Chandra expected_language must be en, fr, or unknown")
    formula_hints = task["formula_region_hints"]
    if (
        not isinstance(formula_hints, list)
        or len(formula_hints) > 128
        or any(not isinstance(hint, dict) for hint in formula_hints)
    ):
        raise ValueError("Chandra formula_region_hints must be a bounded object list")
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
    if not isinstance(reasons, list) or len(reasons) > 24 or any(
        not isinstance(reason, str) or not reason or len(reason) > 100 for reason in reasons
    ):
        raise ValueError("Chandra routing_reasons must be a bounded string list")
    system_prompt = task.get("system_prompt")
    if system_prompt is not None and (
        not isinstance(system_prompt, str) or not system_prompt.strip() or len(system_prompt) > 3000
    ):
        raise ValueError("Chandra system_prompt must be bounded nonempty text")
    return dict(task)


def stable_page_task_id(task: dict[str, Any]) -> str:
    identity = {
        key: task[key]
        for key in ("source_run_folder", "page_number", "image", "prompt_version")
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    return f"chandra-p{int(task['page_number']):04d}-{digest}"
