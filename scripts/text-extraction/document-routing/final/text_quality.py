"""Conservative, dependency-light cleanup for permanent training text."""

from __future__ import annotations

import json
import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


TOKEN_PATTERN = re.compile(r"\S+")
REPEATED_CHARACTER_PATTERN = re.compile(r"(.)\1{7,}", re.UNICODE)
PAGE_START_PATTERN = re.compile(r"<!--\s*page-boundary:start:(\d+)\s*-->")
PAGE_END_PATTERN = re.compile(r"<!--\s*page-boundary:end:(\d+)\s*-->")
MARKDOWN_STRUCTURE_PATTERN = re.compile(
    r"^\s*(?:#{1,6}\s+|```|<!--|</?(?:table|thead|tbody|tr|th|td)\b)",
    re.IGNORECASE,
)
DEFAULT_CONFIG_PATH = Path(__file__).with_name("text-quality-policy.json")


@dataclass(frozen=True)
class TextQualityConfig:
    """Named conservative thresholds for training-text cleanup."""

    enabled: bool = True
    max_symbol_ratio: float = 0.82
    max_repeated_character_ratio: float = 0.70
    max_suspicious_token_ratio: float = 0.60
    max_replacement_ratio: float = 0.08
    min_printable_ratio: float = 0.90
    min_garbage_evidence: int = 2
    page_failure_bad_line_ratio: float = 0.70
    page_failure_removed_char_ratio: float = 0.60
    min_ocr_mean_confidence: float = 35.0
    max_low_confidence_word_ratio: float = 0.75


@dataclass
class TextQualityResult:
    """Cleaned text plus compact, explainable quality metadata."""

    text: str
    quality_score: float
    line_count: int
    removed_line_count: int
    removed_char_count: int
    flags: list[str] = field(default_factory=list)
    page_failures: list[int] = field(default_factory=list)

    def metadata(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("text")
        return data


def load_config(path: Path | None = None) -> tuple[TextQualityConfig, dict[str, Any]]:
    """Load the versioned policy and reject unknown threshold names."""

    config_path = path or DEFAULT_CONFIG_PATH
    policy = json.loads(config_path.read_text(encoding="utf-8"))
    thresholds = policy.get("thresholds", {})
    expected = set(TextQualityConfig.__dataclass_fields__)
    if set(thresholds) != expected:
        raise ValueError("Text quality thresholds differ from the supported schema")
    retry = policy.get("quality_retry", {})
    if set(retry) != {"enabled", "max_attempts"} or int(retry["max_attempts"]) not in {0, 1}:
        raise ValueError("Text quality retry must configure zero or one attempt")
    return TextQualityConfig(**thresholds), policy


def _ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def normalize_text(text: str) -> str:
    """Apply meaning-preserving NFC, control, whitespace, and newline cleanup."""

    normalized = unicodedata.normalize("NFC", (text or "").replace("\r\n", "\n").replace("\r", "\n"))
    normalized = "".join(
        character
        for character in normalized
        if character in "\n\t" or unicodedata.category(character) != "Cc"
    )
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r" *\n", "\n", normalized)
    return re.sub(r"\n{3,}", "\n\n", normalized)


def line_statistics(line: str) -> dict[str, Any]:
    """Return cheap character and token statistics used by the scorer."""

    characters = [character for character in line if not character.isspace()]
    tokens = TOKEN_PATTERN.findall(line)
    character_count = len(characters)
    alphanumeric = sum(character.isalnum() for character in characters)
    punctuation = sum(unicodedata.category(character).startswith("P") for character in characters)
    symbols = sum(unicodedata.category(character).startswith("S") for character in characters)
    printable = sum(character.isprintable() for character in line)
    replacements = line.count("\ufffd")
    controls = sum(unicodedata.category(character) == "Cc" for character in line)
    longest_run = max(
        (len(match.group(0)) for match in re.finditer(r"(.)\1*", line)),
        default=0,
    )
    suspicious_tokens = sum(is_suspicious_token(token) for token in tokens)
    token_counts = Counter(token.casefold() for token in tokens)
    repeated_tokens = sum(count - 1 for count in token_counts.values() if count > 1)
    return {
        "character_count": character_count,
        "token_count": len(tokens),
        "alphabetic_ratio": _ratio(sum(character.isalpha() for character in characters), character_count),
        "numeric_ratio": _ratio(sum(character.isnumeric() for character in characters), character_count),
        "alphanumeric_ratio": _ratio(alphanumeric, character_count),
        "punctuation_ratio": _ratio(punctuation, character_count),
        "symbol_ratio": _ratio(punctuation + symbols, character_count),
        "printable_ratio": _ratio(printable, len(line)),
        "replacement_ratio": _ratio(replacements, character_count),
        "control_ratio": _ratio(controls, len(line)),
        "average_token_length": _ratio(sum(map(len, tokens)), len(tokens)),
        "maximum_token_length": max(map(len, tokens), default=0),
        "long_token_ratio": _ratio(sum(len(token) > 40 for token in tokens), len(tokens)),
        "repeated_character_ratio": _ratio(longest_run, character_count),
        "longest_repeated_character_run": longest_run,
        "repeated_token_ratio": _ratio(repeated_tokens, len(tokens)),
        "suspicious_token_ratio": _ratio(suspicious_tokens, len(tokens)),
    }


def is_suspicious_token(token: str) -> bool:
    """Require multiple abnormal properties before calling a token corrupt."""

    if len(token) < 6:
        return False
    if (
        re.fullmatch(r"(?:https?://|www\.)\S+", token, re.IGNORECASE)
        or re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", token)
        or re.fullmatch(r"[$]?\d[\d,./:%-]*", token)
        or re.fullmatch(r"[A-Z0-9]+(?:[-/][A-Z0-9]+)+", token)
        or token in {"C++", "UTF-8"}
    ):
        return False
    symbol_ratio = _ratio(sum(not character.isalnum() for character in token), len(token))
    transitions = sum(
        (left.isalnum() != right.isalnum())
        for left, right in zip(token, token[1:])
    )
    repeated = bool(REPEATED_CHARACTER_PATTERN.search(token))
    return sum((symbol_ratio > 0.35, transitions >= 5, repeated, "\ufffd" in token)) >= 2


def score_line(
    line: str,
    config: TextQualityConfig | None = None,
    *,
    ocr_confidence: dict[str, Any] | None = None,
) -> tuple[float, list[str]]:
    """Score a line using independent, explainable garbage signals."""

    config = config or TextQualityConfig()
    stripped = line.strip()
    if not stripped or MARKDOWN_STRUCTURE_PATTERN.match(stripped):
        return 1.0, []
    stats = line_statistics(stripped)
    flags: list[str] = []
    if stats["character_count"] >= 3 and stats["symbol_ratio"] >= config.max_symbol_ratio:
        flags.append("REPEATED_SYMBOL_LINE")
    if stats["longest_repeated_character_run"] >= 12 and stats["repeated_character_ratio"] >= config.max_repeated_character_ratio:
        flags.append("EXCESSIVE_REPEATED_CHARACTERS")
    if stats["suspicious_token_ratio"] >= config.max_suspicious_token_ratio:
        flags.append("MALFORMED_TOKENS")
    alphabetic = [character for character in stripped if character.isalpha()]
    if (
        stats["symbol_ratio"] > 0.12
        and stats["alphanumeric_ratio"] > 0.30
        and stats["longest_repeated_character_run"] >= 3
    ):
        flags.append("MIXED_SYMBOL_CORRUPTION")
    if len(alphabetic) >= 8 and _ratio(
        sum(character.casefold() in "aeiouyàâäéèêëîïôöùûü" for character in alphabetic),
        len(alphabetic),
    ) < 0.10:
        flags.append("IMPLAUSIBLE_CHARACTER_SEQUENCE")
    if stats["replacement_ratio"] >= config.max_replacement_ratio:
        flags.append("REPLACEMENT_CHARACTER_CORRUPTION")
    if stats["printable_ratio"] < config.min_printable_ratio or stats["control_ratio"] > 0:
        flags.append("NONPRINTABLE_CHARACTERS")
    confidence = ocr_confidence or {}
    if confidence and float(confidence.get("mean_confidence", 100.0)) < config.min_ocr_mean_confidence:
        flags.append("LOW_OCR_CONFIDENCE")
    if confidence and float(confidence.get("low_confidence_fraction", 0.0)) > config.max_low_confidence_word_ratio:
        flags.append("MANY_LOW_CONFIDENCE_WORDS")
    evidence = len(flags)
    confidence_flags = {"LOW_OCR_CONFIDENCE", "MANY_LOW_CONFIDENCE_WORDS"}
    independent_evidence = evidence - max(0, len(confidence_flags & set(flags)) - 1)
    obvious_noise = bool(
        "REPEATED_SYMBOL_LINE" in flags
        or "EXCESSIVE_REPEATED_CHARACTERS" in flags
    )
    garbage = obvious_noise or independent_evidence >= config.min_garbage_evidence
    return (max(0.0, 1.0 - 0.25 * evidence) if garbage else 1.0), flags if garbage else []


def clean_page(
    text: str,
    config: TextQualityConfig | None = None,
    *,
    page_number: int = 0,
    ocr_confidence: dict[str, Any] | None = None,
) -> TextQualityResult:
    """Remove only high-confidence garbage lines and flag page-wide failures."""

    config = config or TextQualityConfig()
    normalized = normalize_text(text)
    if not config.enabled:
        return TextQualityResult(normalized, 1.0, len(normalized.splitlines()), 0, 0)
    retained: list[str] = []
    flags: list[str] = []
    removed_characters = 0
    nonblank_lines = 0
    removed_lines = 0
    for line in normalized.splitlines():
        if line.strip():
            nonblank_lines += 1
        score, reasons = score_line(line, config, ocr_confidence=ocr_confidence)
        if line.strip() and score < 1.0:
            removed_lines += 1
            removed_characters += len(line)
            flags.extend(reasons)
        else:
            retained.append(line)
    bad_line_ratio = _ratio(removed_lines, nonblank_lines)
    removed_ratio = _ratio(removed_characters, len(normalized))
    page_failures: list[int] = []
    if nonblank_lines and bad_line_ratio >= config.page_failure_bad_line_ratio and removed_ratio >= config.page_failure_removed_char_ratio:
        flags.append("TEXT_QUALITY_OCR_FAILURE")
        page_failures.append(page_number)
    quality_score = max(0.0, 1.0 - (0.65 * removed_ratio) - (0.35 * bad_line_ratio))
    return TextQualityResult(
        re.sub(r"\n{3,}", "\n\n", "\n".join(retained)).strip(),
        round(quality_score, 6),
        nonblank_lines,
        removed_lines,
        removed_characters,
        list(dict.fromkeys(flags)),
        page_failures,
    )


def clean_document(
    text: str,
    config: TextQualityConfig | None = None,
    *,
    page_confidences: dict[int, dict[str, Any]] | None = None,
) -> TextQualityResult:
    """Clean page-bounded Markdown while retaining compact document metadata."""

    config = config or TextQualityConfig()
    confidences = page_confidences or {}
    parts: list[str] = []
    totals = TextQualityResult("", 1.0, 0, 0, 0)
    current_page = 0
    buffer: list[str] = []

    def flush() -> None:
        if not buffer:
            return
        result = clean_page("\n".join(buffer), config, page_number=current_page, ocr_confidence=confidences.get(current_page))
        parts.append(result.text)
        totals.line_count += result.line_count
        totals.removed_line_count += result.removed_line_count
        totals.removed_char_count += result.removed_char_count
        totals.flags.extend(result.flags)
        totals.page_failures.extend(result.page_failures)
        buffer.clear()

    for line in normalize_text(text).splitlines():
        start = PAGE_START_PATTERN.fullmatch(line.strip())
        end = PAGE_END_PATTERN.fullmatch(line.strip())
        if start:
            flush()
            current_page = int(start.group(1))
            parts.append(line)
        elif end:
            flush()
            parts.append(line)
            current_page = 0
        else:
            buffer.append(line)
    flush()
    total_characters = max(len(text), 1)
    totals.quality_score = round(max(0.0, 1.0 - totals.removed_char_count / total_characters), 6)
    totals.flags = list(dict.fromkeys(totals.flags))
    totals.text = re.sub(r"\n{3,}", "\n\n", "\n".join(parts)).strip() + "\n"
    return totals