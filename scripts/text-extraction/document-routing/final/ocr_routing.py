"""Dependency-light evidence collection and page-level OCR routing."""

from __future__ import annotations

import csv
import difflib
import io
import hashlib
import json
import math
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any


ROUTING_SCHEMA_VERSION = "ocr-routing-3.0"
CHANDRA_TASK_SCHEMA_VERSION = "chandra-task-2.1"
ROUTING_POLICY_VERSION = "ocr-routing-policy-2.0"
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


def tesseract_plain_text_integrity(plain_text: str, tsv_text: str = "") -> dict[str, Any]:
    """Recognize sustained TSV serialization, not ordinary numeric/tabular prose."""
    evidence = {"invalid": False, "schema_lines": 0, "matching_rows": 0, "maximum_run": 0,
                "quoted_tsv_word": False}
    if "\t" not in plain_text:
        return evidence
    evidence["quoted_tsv_word"] = "\t\"" in tsv_text
    raw_rows = set(tsv_text.splitlines()) if tsv_text else set()
    run = 0
    for line in plain_text.splitlines():
        fields = line.split("\t")
        valid = False
        if len(fields) == 12:
            try:
                ids = [int(value) for value in fields[:10]]
                confidence = float(fields[10])
                valid = (1 <= ids[0] <= 5 and ids[1] >= 1
                         and all(v >= 0 for v in ids[2:])
                         and -1 <= confidence <= 100)
            except ValueError:
                pass
        run = run + 1 if valid else 0
        evidence["schema_lines"] += int(valid)
        evidence["matching_rows"] += int(valid and line in raw_rows)
        evidence["maximum_run"] = max(evidence["maximum_run"], run)
    evidence["invalid"] = (evidence["maximum_run"] >= 5 or
                           evidence["matching_rows"] >= 2 or
                           evidence["matching_rows"] >= 1 and evidence["quoted_tsv_word"])
    return evidence


REPETITION_STOPWORDS = COMMON_ENGLISH|COMMON_FRENCH|set('a an at be been being but it its or not no we you they their our your en un une aux au qui que se ne pas ces ses son sa il elle nous vous on ou est sont'.split())


def repetition_v2_features(text: str) -> dict[str, Any]:
    """Frozen offline features and Candidate B for validated selected OCR text."""
    ts = [t.casefold() for t in WORD_PATTERN.findall(text)]
    n = len(ts)
    counts = Counter(ts)
    runs = []
    last = None
    length = 0
    for t in ts + [None]:
        if t == last:
            length += 1
        else:
            if length >= 3:
                runs.append(length)
            last = t
            length = 1
    ng = {}
    for size in (2, 3, 4, 8):
        c = Counter((tuple(ts[i:i + size]) for i in range(max(0, n - size + 1))))
        ng[size] = (sum((v - 3 for v in c.values() if v > 3)) / max(1, n - size + 1), max(c.values(), default=0))
    lines = [' '.join(normalize_for_comparison(x).split()) for x in text.splitlines()]
    lines = [x for x in lines if len(x.split()) >= 5]
    lc = Counter(lines)
    content = [x for x in ts if x not in REPETITION_STOPWORDS and (not x.isnumeric())]
    cc = Counter(content)
    raw = text.split()
    garbage = sum((len(set(x)) <= 2 and len(x) >= 8 or (len(x) >= 4 and sum((ch.isalpha() for ch in x)) / len(x) < 0.2) or '�' in x for x in raw)) / max(1, len(raw))
    values = dict(
        words=n,
        current_recomputed=sum((v - 3 for v in counts.values() if v > 3)) / max(1, n),
        max_same_token_run=max(runs, default=1 if n else 0),
        run_fraction=sum(runs) / max(1, n),
        duplicate_line_fraction=sum((v - 1 for v in lc.values())) / max(1, len(lines)),
        max_line_repeat_count=max(lc.values(), default=0),
        dominant_content_fraction=max(cc.values(), default=0) / max(1, len(content)),
        content_lexical_diversity=len(cc) / max(1, len(content)),
        content_tokens=len(content),
        garbage_fraction=garbage,
        **{f'ngram_{s}_excess_fraction': ng[s][0] for s in ng},
        **{f'ngram_{s}_max_count': ng[s][1] for s in ng},
    )
    triggers = []
    if values['words'] >= 40:
        if values['max_same_token_run'] >= 6 and values['run_fraction'] >= 0.08:
            triggers.append('R')
        if values['ngram_8_excess_fraction'] >= 0.15 and values['ngram_4_excess_fraction'] >= 0.2:
            triggers.append('P')
        if values['max_line_repeat_count'] >= 4 and values['duplicate_line_fraction'] >= 0.3 and (values['ngram_3_excess_fraction'] >= 0.15):
            triggers.append('L_AND_NGRAM3')
        if values['content_tokens'] >= 40 and values['dominant_content_fraction'] >= 0.25 and (values['content_lexical_diversity'] <= 0.15) and (values['ngram_2_excess_fraction'] >= 0.25):
            triggers.append('D_AND_NGRAM2')
    return {**values, 'repetition_v2_candidate_b': bool(triggers), 'candidate_b_trigger_reasons': triggers}


def validated_tesseract_quality(quality: dict[str, Any]) -> dict[str, Any]:
    """Attach Candidate B only to validated selected text, including old scratch."""
    quality = dict(quality)
    text = str(quality.get("text") or "")
    tsv = ""
    if "\t" in text and quality.get("raw_tsv_file"):
        path = Path(str(quality["raw_tsv_file"]))
        if path.is_file():
            tsv = path.read_text(encoding="utf-8")
    integrity = tesseract_plain_text_integrity(text, tsv)
    if integrity["invalid"]:
        original_score = quality.get("repeated_token_fraction")
        try:
            selected = parse_tesseract_tsv(tsv, text)
        except ValueError as error:
            selected = {**failed_tesseract_features(str(error)),
                        "text_integrity": integrity,
                        "selected_text_source": "none",
                        "warnings": ["tesseract_plain_text_invalid_no_usable_tsv"]}
        quality.update(selected)
        quality["original_repeated_token_fraction"] = original_score
        text = str(quality.get("text") or "")
    quality.setdefault("text_integrity", integrity)
    source_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    repetition = quality.get("repetition_v2") or {}
    if repetition.get("selected_text_sha256") != source_hash:
        repetition = {**repetition_v2_features(text), "selected_text_sha256": source_hash}
    quality["repetition_v2"] = repetition
    quality["legacy_repeated_token_fraction"] = quality.get("repeated_token_fraction")
    return quality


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
        # Tesseract text fields are literal words, NOT CSV-quoted strings.
        # An OCR word beginning with a quote must never consume later records.
        reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t", quoting=csv.QUOTE_NONE)
        expected = {"level", "page_num", "block_num", "par_num", "line_num", "text", "conf"}
        if not reader.fieldnames or not expected.issubset(reader.fieldnames):
            raise ValueError("Tesseract TSV is missing required columns")
        for row in reader:
            if None in row:
                raise ValueError("Tesseract TSV has extra columns")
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
    integrity = tesseract_plain_text_integrity(plain_text, tsv_text)
    reconstructed = "\n".join(structured_lines)
    warnings = []
    if integrity["invalid"]:
        warnings.append("tesseract_plain_text_invalid_reconstructed_from_tsv" if words
                        else "tesseract_plain_text_invalid_no_usable_tsv")
        if not words:
            return {**failed_tesseract_features("Invalid plain OCR text and no usable TSV words"),
                    "text_integrity": integrity, "warnings": warnings,
                    "selected_text_source": "none"}
    text = plain_text if plain_text and not integrity["invalid"] else reconstructed
    tokens = [token.casefold() for token in WORD_PATTERN.findall(text)]
    lexical_hits = sum(token in COMMON_ENGLISH or token in COMMON_FRENCH for token in tokens)
    token_counts = Counter(tokens)
    repeated = sum(count - 3 for count in token_counts.values() if count > 3)
    visible = _visible_characters(text)
    suspicious = corrupt_text_layer_features(text)
    low_confidence = sum(value < 60.0 for value in confidences)
    return {
        "execution_succeeded": True,
        "text_integrity": integrity,
        "warnings": warnings,
        "selected_text_source": "plain_text" if plain_text and not integrity["invalid"] else "tsv_reconstruction",
        "text": text,
        "word_count": len(tokens),
        "tsv_word_count": len(words),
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
    """Classify text routing independently of formula content attributes."""

    if is_blank or is_photograph_only:
        return "blank_or_photograph_only", [
            "blank_page_exclusion" if is_blank else "photograph_only_exclusion"
        ]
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
        "complexity_thresholds", "picture_routing",
    }
    if not isinstance(policy, dict) or set(policy) != required:
        raise ValueError("Routing policy fields differ from the supported schema")
    if policy["schema_version"] != "ocr-routing-policy-2.0":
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
    if int(thresholds["maximum_failed_checks"]) != 0:
        raise ValueError("Conservative routing requires maximum_failed_checks to be zero")
    expected_complexity = {
        "minimum_table_coverage", "minimum_form_coverage",
        "minimum_picture_coverage", "minimum_text_region_count",
        "maximum_fragmented_text_coverage", "complex_empty_line_rate",
        "complex_similarity", "minimum_skew_degrees",
        "maximum_clipping_fraction", "maximum_border_noise",
        "minimum_content_type_coverage", "direct_chandra_score",
    }
    if set(policy["complexity_thresholds"]) != expected_complexity:
        raise ValueError("Routing policy complexity thresholds differ from the supported schema")
    expected_picture = {
        "minimum_chart_confidence", "strong_chart_confidence",
        "page_sized_crop_coverage", "maximum_distinct_chart_coverage",
    }
    if set(policy["picture_routing"]) != expected_picture:
        raise ValueError("Routing policy picture thresholds differ from the supported schema")
    if policy["deployment_status"] not in {"shadow", "production"}:
        raise ValueError("Routing policy deployment_status must be shadow or production")
    return {**policy, "path": str(policy_path)}


def compute_quality_features(
    docling_text: str,
    native_text: str = "",
    *,
    tesseract_quality: dict[str, Any] | None = None,
    image_quality: dict[str, Any] | None = None,
    docling_uses_tesseract: bool = False,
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
    tesseract = validated_tesseract_quality(tesseract_quality) if tesseract_quality else {}
    docling_similarity = edit_similarity(str(tesseract.get("text") or ""), docling_text)
    native_similarity = edit_similarity(str(tesseract.get("text") or ""), native_text)
    independent_similarities = []
    if native_similarity is not None:
        independent_similarities.append({"source": "native", "value": native_similarity})
    if docling_similarity is not None and not docling_uses_tesseract:
        independent_similarities.append({"source": "docling", "value": docling_similarity})
    return {
        "character_count": len(visible),
        "word_count": len(words),
        "line_count": len(lines),
        "replacement_ratio": round(_ratio(docling_text.count("\ufffd"), len(visible)), 6),
        "repetition_ratio": round(_ratio(repeated, len(lines)), 6),
        "native_character_count": native_visible,
        "native_docling_edit_similarity": edit_similarity(native_text, docling_text),
        "tesseract_docling_edit_similarity": docling_similarity,
        "tesseract_native_edit_similarity": native_similarity,
        "docling_uses_tesseract": bool(docling_uses_tesseract),
        "independent_text_comparisons": independent_similarities,
        "text_density": round(_ratio(len(visible), max(page_width * page_height, 1.0)), 9),
        "tesseract_quality": tesseract,
        "image_quality": dict(image_quality or {}),
        **page_evidence,
    }


def tesseract_acceptance(
    tesseract: dict[str, Any],
    features: dict[str, Any],
    policy: dict[str, Any],
    *,
    nonblank: bool,
) -> dict[str, Any]:
    """Return every Tesseract check and a fail-closed acceptance decision."""

    tesseract = validated_tesseract_quality(tesseract)
    features["tesseract_quality"] = tesseract
    thresholds = policy["thresholds"]
    checks: list[dict[str, Any]] = []

    def add_check(
        name: str,
        value: Any,
        threshold: Any,
        passed: bool | None,
        reason: str,
        *,
        critical: bool = False,
    ) -> None:
        checks.append({
            "name": name,
            "value": value,
            "threshold": threshold,
            "status": "not_applicable" if passed is None else "pass" if passed else "fail",
            "reason_code": reason,
            "critical": critical,
        })

    execution = tesseract.get("execution_succeeded")
    add_check(
        "execution_succeeded", execution, True,
        execution is True, "tesseract_execution_failed", critical=True,
    )
    word_count = tesseract.get("word_count")
    zero_yield_passed = None if not nonblank else (
        word_count is not None and int(word_count) > 0
    )
    add_check(
        "nonblank_zero_yield", word_count, "> 0", zero_yield_passed,
        "tesseract_nonblank_zero_yield", critical=True,
    )
    specifications = (
        ("minimum_word_count", "word_count", "minimum_word_count", lambda a, b: int(a) >= b, "tesseract_low_word_count", False),
        ("minimum_mean_confidence", "mean_confidence", "minimum_mean_confidence", lambda a, b: float(a) >= b, "tesseract_low_mean_confidence", False),
        ("minimum_median_confidence", "median_confidence", "minimum_median_confidence", lambda a, b: float(a) >= b, "tesseract_low_median_confidence", False),
        ("maximum_low_confidence_fraction", "low_confidence_fraction", "maximum_low_confidence_fraction", lambda a, b: float(a) <= b, "tesseract_many_low_confidence_words", False),
        ("maximum_empty_line_rate", "empty_line_rate", "maximum_empty_line_rate", lambda a, b: float(a) <= b, "tesseract_incomplete_regions", False),
        ("minimum_text_coverage", "recognized_text_coverage", "minimum_text_coverage", lambda a, b: float(a) >= b, "tesseract_low_text_coverage", False),
        ("minimum_lexicality", "lexicality", "minimum_lexicality", lambda a, b: float(a) >= b, "tesseract_low_lexicality", False),
    )
    for name, field, threshold_name, comparison, reason, critical in specifications:
        value = tesseract.get(field)
        threshold = thresholds[threshold_name]
        add_check(
            name, value, threshold,
            value is not None and comparison(value, threshold),
            reason, critical=critical,
        )
    repetition = tesseract["repetition_v2"]
    add_check(
        "repetition_v2_candidate_b", repetition["repetition_v2_candidate_b"], False,
        not repetition["repetition_v2_candidate_b"],
        "tesseract_repetition_loop", critical=True,
    )
    suspicious = tesseract.get("suspicious_output")
    add_check(
        "no_suspicious_output", suspicious, False,
        suspicious is not None and suspicious is False,
        "tesseract_suspicious_output", critical=True,
    )
    comparisons = features.get("independent_text_comparisons")
    if comparisons is None:
        comparisons = [
            {"source": "native", "value": features.get("tesseract_native_edit_similarity")}
        ]
        if not features.get("docling_uses_tesseract", False):
            comparisons.append({
                "source": "docling",
                "value": features.get("tesseract_docling_edit_similarity"),
            })
    comparable = [
        item for item in comparisons
        if isinstance(item, dict) and item.get("value") is not None
    ]
    similarity = max((float(item["value"]) for item in comparable), default=None)
    add_check(
        "minimum_independent_similarity", similarity,
        thresholds["minimum_cross_output_similarity"],
        None if similarity is None else similarity >= thresholds["minimum_cross_output_similarity"],
        "tesseract_cross_output_disagreement", critical=True,
    )
    failures = [check["reason_code"] for check in checks if check["status"] == "fail"]
    critical_failures = [
        check["reason_code"] for check in checks
        if check["status"] == "fail" and check["critical"]
    ]
    accepted = (
        not critical_failures
        and len(failures) <= int(thresholds["maximum_failed_checks"])
    )
    return {
        "checks": checks,
        "failed_checks": failures,
        "critical_failures": critical_failures,
        "maximum_failed_checks": int(thresholds["maximum_failed_checks"]),
        "legacy_repeated_token_fraction": tesseract.get("repeated_token_fraction"),
        "legacy_repetition_threshold_diagnostic_only": thresholds["maximum_repeated_token_fraction"],
        "repetition_v2_candidate_b": repetition["repetition_v2_candidate_b"],
        "candidate_b_trigger_reasons": repetition["candidate_b_trigger_reasons"],
        "accepted": accepted,
    }


def compute_complexity_score(
    features: dict[str, Any], policy: dict[str, Any]
) -> dict[str, Any]:
    """Score deterministic layout signals that make scan OCR risky."""

    thresholds = policy["complexity_thresholds"]
    signals: list[dict[str, Any]] = []

    def add(name: str, active: bool, value: Any, threshold: Any) -> None:
        signals.append({
            "name": name,
            "active": bool(active),
            "value": value,
            "threshold": threshold,
        })

    table_coverage = float(features.get("table_coverage", 0.0) or 0.0)
    form_coverage = float(features.get("form_coverage", 0.0) or 0.0)
    picture_coverage = float(features.get("picture_coverage", 0.0) or 0.0)
    text_coverage = float(features.get("text_like_coverage", 0.0) or 0.0)
    text_regions = int(features.get("docling_text_region_count", 0) or 0)
    empty_line_rate = features.get("tesseract_quality", {}).get("empty_line_rate")
    comparisons = features.get("independent_text_comparisons", [])
    similarities = [
        float(item["value"]) for item in comparisons
        if isinstance(item, dict) and item.get("value") is not None
    ]
    similarity = max(similarities) if similarities else None
    image = features.get("image_quality", {})
    rotation = abs(float(features.get("rotation", 0.0) or 0.0))
    skew = abs(float(image.get("estimated_skew_degrees", 0.0) or 0.0))
    clipping = float(image.get("clipping_fraction", 0.0) or 0.0)
    border_noise = float(image.get("page_border_noise", 0.0) or 0.0)
    add("table_coverage", table_coverage >= thresholds["minimum_table_coverage"], table_coverage, thresholds["minimum_table_coverage"])
    add("form_coverage", bool(features.get("form_candidate")) or form_coverage >= thresholds["minimum_form_coverage"], form_coverage, thresholds["minimum_form_coverage"])
    add("picture_coverage", picture_coverage >= thresholds["minimum_picture_coverage"], picture_coverage, thresholds["minimum_picture_coverage"])
    add("fragmented_text_regions", text_regions >= thresholds["minimum_text_region_count"] and text_coverage < thresholds["maximum_fragmented_text_coverage"], {"regions": text_regions, "coverage": text_coverage}, {"regions": thresholds["minimum_text_region_count"], "coverage_below": thresholds["maximum_fragmented_text_coverage"]})
    add("tesseract_empty_line_rate", empty_line_rate is not None and float(empty_line_rate) > thresholds["complex_empty_line_rate"], empty_line_rate, thresholds["complex_empty_line_rate"])
    add("independent_text_disagreement", similarity is not None and similarity < thresholds["complex_similarity"], similarity, thresholds["complex_similarity"])
    warnings = (
        rotation not in {0.0, 360.0}
        or skew >= thresholds["minimum_skew_degrees"]
        or clipping >= thresholds["maximum_clipping_fraction"]
        or border_noise >= thresholds["maximum_border_noise"]
    )
    add("image_geometry_warning", warnings, {"rotation": rotation, "skew": skew, "clipping": clipping, "border_noise": border_noise}, {"minimum_skew_degrees": thresholds["minimum_skew_degrees"], "maximum_clipping_fraction": thresholds["maximum_clipping_fraction"], "maximum_border_noise": thresholds["maximum_border_noise"]})
    content_coverages = {
        "text": text_coverage, "table": table_coverage,
        "form": form_coverage, "picture": picture_coverage,
    }
    content_types = [
        name for name, coverage in content_coverages.items()
        if coverage >= thresholds["minimum_content_type_coverage"]
    ]
    add("multiple_content_types", len(content_types) >= 2, content_types, thresholds["minimum_content_type_coverage"])
    active = [signal["name"] for signal in signals if signal["active"]]
    return {
        "score": len(active),
        "active_signals": active,
        "signals": signals,
        "direct_chandra_cutoff": int(thresholds["direct_chandra_score"]),
    }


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
    # Formula is a content attribute, including for legacy class callers.
    if page_class == "formula_page":
        page_class = None
    selected_class = page_class or (
        "blank_or_photograph_only" if is_blank or is_photograph_only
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
    acceptance: dict[str, Any] = {
        "checks": [], "failed_checks": [], "critical_failures": [],
        "accepted": None,
    }
    complexity: dict[str, Any] = {
        "score": 0, "active_signals": [], "signals": [],
    }

    if selected_class == "blank_or_photograph_only":
        reasons.append("blank_page_exclusion" if is_blank else "photograph_only_exclusion")
        selected_source = "none"
    elif manual_force:
        policy_selected = True
        selected_source = "chandra"
        priority = "manual"
        reasons.extend(["manual_override", "MANUAL_CHANDRA_OVERRIDE"])
    elif selected_class == "handwriting_or_flattened_form":
        policy_selected = True
        selected_source = "chandra"
        priority = "formula_or_specialized"
        reasons.append(
            "manual_handwriting" if manual_handwriting else "scanned_or_flattened_form"
        )
        reasons.append(
            "MANUAL_HANDWRITING" if manual_handwriting else "SCANNED_OR_FLATTENED_FORM"
        )
    elif extraction_failed or extraction_partial:
        policy_selected = True
        selected_source = "chandra"
        priority = "hard_failure"
        reasons.extend([
            "docling_extraction_failure",
            "CATASTROPHIC_TEXT_QUALITY_FAILURE" if extraction_partial
            else "EXTRACTION_FAILED",
        ])
    elif selected_class == "digital_text":
        reasons.append("valid_native_text_retained")
    else:
        acceptance = tesseract_acceptance(
            dict(features.get("tesseract_quality") or {}),
            features,
            loaded_policy,
            nonblank=not is_blank,
        )
        accepted = bool(acceptance["accepted"])
        gate_reasons = list(acceptance["failed_checks"])
        complexity = compute_complexity_score(features, loaded_policy)
        reasons.extend(gate_reasons)
        page_sized_chart = bool(features.get("page_sized_chart_like_candidate"))
        if page_sized_chart and not accepted:
            reasons.extend([
                "PAGE_SIZED_CHART_LIKE_IMAGE",
                "POSSIBLE_HANDWRITING_CHART_CONFUSION",
            ])
        if int(complexity["score"]) >= int(complexity["direct_chandra_cutoff"]):
            policy_selected = True
            requires_production_policy = True
            selected_source = "chandra"
            reasons.append("COMPLEX_SCAN")
        elif accepted:
            selected_source = "tesseract"
            reasons.append("tesseract_quality_acceptable")
        else:
            policy_selected = True
            requires_production_policy = True
            selected_source = "chandra"
            reasons.append(
                "TESSERACT_CRITICAL_CHECK_FAILED"
                if acceptance["critical_failures"]
                else "TESSERACT_QUALITY_UNCERTAIN"
            )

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
        "tesseract_acceptance": acceptance,
        "complexity": complexity,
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


