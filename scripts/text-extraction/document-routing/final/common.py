"""Shared constants and dependency-free helpers used by several pipeline stages."""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

PIPELINE_VERSION = "final-2.5"
GRANITE_MODEL_ID = "ibm-granite/granite-vision-4.1-4b"
GRANITE_PROMPT_VERSION = "granite-grounded-1.0"
PICTURE_TASK_SCHEMA_VERSION = "picture-task-2.1"
PICTURE_RESULT_SCHEMA_VERSION = "picture-result-2.1"
LEGACY_PICTURE_TASK_SCHEMA_VERSION = "picture-task-2.0"
LEGACY_PICTURE_RESULT_SCHEMA_VERSION = "picture-result-2.0"
PICTURE_PLACEHOLDER_PATTERN = re.compile(
    r"<!--\s*image\s*-->", re.IGNORECASE
)
PICTURE_ANCHOR_PATTERN = re.compile(
    r"<!--\s*picture-anchor:(?P<identifier>page_\d+_picture_\d+)\s*-->",
    re.IGNORECASE,
)

# Docling's picture classifier uses these labels for chart-like pictures.
CHART_CLASSES = {
    "bar_chart",
    "flow_chart",
    "line_chart",
    "pie_chart",
    "scatter_plot",
    "box_plot",
}
PHOTOGRAPH_CLASSES = {"photograph"}
MAP_CLASSES = {"map", "geographical_map", "topographical_map"}
EXCLUDED_PICTURE_CLASSES = {"icon", "logo"}

MAX_TRAINING_TEXT_CHARACTERS = 100_000_000

# Language detection is intentionally limited to English and French because
# those are the two document languages required by this project. The detector
# uses common words and French accents, so it has no additional model or
# package dependency.
ENGLISH_LANGUAGE_WORDS = {
    "the", "and", "of", "to", "in", "for", "with", "on", "as",
    "from", "by", "this", "that", "is", "are", "was", "were",
    "year", "years", "total", "number", "percentage", "amount",
}
FRENCH_LANGUAGE_WORDS = {
    "le", "la", "les", "un", "une", "des", "du", "de", "et",
    "à", "au", "aux", "dans", "pour", "avec", "sur", "par",
    "ce", "cette", "ces", "est", "sont", "était", "étaient",
    "année", "années", "total", "nombre", "pourcentage", "montant",
}
FRENCH_ACCENT_CHARACTERS = set("àâäçéèêëîïôöùûüÿœ")


# ---------------------------------------------------------------------------
# File input, secure output, and path validation
# ---------------------------------------------------------------------------


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON file."""

    return json.loads(path.read_text(encoding="utf-8"))


def validate_output_tree(
    path: Path,
    trusted_root: Path,
    scan_contents: bool = True,
) -> Path:
    """Validate an owner-only run beneath an explicit trusted output root."""

    raw_root = trusted_root.expanduser().absolute()
    if raw_root.is_symlink():
        raise ValueError(f"Trusted output root cannot be a symlink: {raw_root}")
    resolved_root = raw_root.resolve(strict=True)
    if not resolved_root.is_dir():
        raise ValueError(f"Trusted output root is not a directory: {resolved_root}")

    raw_candidate = path.expanduser().absolute()
    resolved_candidate = raw_candidate.resolve(strict=True)
    try:
        relative = resolved_candidate.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError(
            f"Output folder escapes trusted root: {resolved_candidate}"
        ) from error
    if not relative.parts or not resolved_candidate.is_dir():
        raise ValueError(f"Output folder must be a child directory: {path}")

    if os.name != "nt":
        details = resolved_candidate.stat()
        if details.st_uid != os.getuid():
            raise PermissionError(
                f"Output folder is not owned by this user: {resolved_candidate}"
            )
        if details.st_mode & 0o077:
            raise PermissionError(
                f"Output folder must be owner-only: {resolved_candidate}"
            )

    if scan_contents:
        for folder_name, directory_names, file_names in os.walk(
            resolved_candidate, followlinks=False
        ):
            folder = Path(folder_name)
            for entry_name in [*directory_names, *file_names]:
                entry = folder / entry_name
                if entry.is_symlink():
                    raise ValueError(f"Output entry cannot be a symlink: {entry}")

    return resolved_candidate


def write_text_secure(path: Path, text: str) -> None:
    """Atomically write owner-only text without following a target symlink."""

    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError(f"Output path cannot be a symlink: {path}")

    temporary_path = path.with_name(
        f".{path.name}.{os.getpid()}.{time.time_ns()}.partial"
    )
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(temporary_path, flags, 0o600)

    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as output:
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, path)
        os.chmod(path, 0o600)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def replace_output_file(path: Path, writer: Any) -> None:
    """Write through an owner-only sibling before atomically replacing a file."""

    temporary_path = path.with_name(
        f".{path.stem}.{os.getpid()}.partial{path.suffix}"
    )
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(temporary_path, flags, 0o600)
    os.close(descriptor)
    try:
        writer(temporary_path)
        os.chmod(temporary_path, 0o600)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_json(path: Path, data: Any) -> None:
    """Write readable UTF-8 JSON and create the parent folder when needed."""

    write_text_secure(
        path,
        json.dumps(data, indent=2, ensure_ascii=False, default=str),
    )


def read_optional_text(path: Path) -> str | None:
    """Return a file's text, or None when the file does not exist."""

    if not path.is_file():
        return None

    return path.read_text(encoding="utf-8").strip()


def require_files(*paths: Path) -> None:
    """Raise a clear error before a stage starts when an input is missing."""

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")


def is_path_within(path: Path, parent: Path) -> bool:
    """Return whether a resolved path is contained by a resolved directory."""

    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Text normalization and Markdown anchors
# ---------------------------------------------------------------------------


def strip_markdown_code_fence(text: str | None) -> str | None:
    """Remove optional ```csv fences returned by a vision model."""

    if text is None:
        return None

    lines = text.strip().splitlines()

    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]

    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]

    return "\n".join(lines).strip()


def normalize_text(value: Any) -> str:
    """Normalize text before comparing OCR labels and visible form content."""

    text = unicodedata.normalize("NFKC", str(value or ""))
    text = (
        text.replace("–", "-")
        .replace("—", "-")
        .replace("‑", "-")
        .strip()
        .lower()
    )
    return " ".join(text.split())


def compact_text(value: Any) -> str:
    """Create a punctuation-free string for tolerant form-label matching."""

    return re.sub(r"[^a-z0-9]+", "", normalize_text(value))


def nonempty_lines(text: str) -> list[str]:
    """Split text into visible non-empty lines."""

    return [line.strip() for line in text.splitlines() if line.strip()]


def normalized_output_language(value: Any) -> str:
    """Return en, fr, or an explicit unknown language."""

    language = str(value or "").strip().lower()
    return language if language in {"en", "fr", "unknown"} else "unknown"


def picture_anchor_identifier(page_number: int, picture_number: int) -> str:
    """Return the stable internal Markdown anchor for one Docling picture."""

    return f"page_{page_number:03d}_picture_{picture_number:02d}"


def markdown_anchor_text(value: str) -> str:
    """Normalize Markdown or HTML text for tolerant source-position matching."""

    without_html = re.sub(r"<[^>]+>", " ", str(value or ""))
    without_markdown = re.sub(
        r"^[\s#>*+\-\d.)]+",
        "",
        without_html,
    )
    without_markdown = (
        without_markdown
        .replace("**", "")
        .replace("__", "")
        .replace("`", "")
    )
    return compact_text(without_markdown)


def anchor_line_matches(line: str, candidate: str) -> bool:
    """Return whether a Markdown line represents a candidate source label."""

    normalized_line = markdown_anchor_text(line)
    normalized_candidate = markdown_anchor_text(candidate)

    if not normalized_line or not normalized_candidate:
        return False

    if normalized_line == normalized_candidate:
        return True

    if len(normalized_candidate) < 6:
        return False

    return (
        normalized_candidate in normalized_line
        or normalized_line in normalized_candidate
    )


# ---------------------------------------------------------------------------
# English and French language detection
# ---------------------------------------------------------------------------


def detect_english_french_language(text: str) -> dict[str, Any]:
    """Detect whether visible text is predominantly English or French."""

    normalized = unicodedata.normalize("NFKC", text or "").lower() # normalize accents
    tokens = re.findall(r"[a-zàâäçéèêëîïôöùûüÿœ]+", normalized) # tokenize words with French accents
    english_score = sum(token in ENGLISH_LANGUAGE_WORDS for token in tokens)
    french_score = sum(token in FRENCH_LANGUAGE_WORDS for token in tokens)
    accent_count = sum(character in FRENCH_ACCENT_CHARACTERS for character in normalized)
    french_score += min(accent_count, 20) * 0.5
    evidence = float(english_score + french_score)

    if evidence == 0:
        return {
            "language": "unknown",
            "confidence": 0.0,
            "english_score": 0.0,
            "french_score": 0.0,
            "token_count": len(tokens),
        }

    confidence = abs(french_score - english_score) / evidence
    language = (
        "unknown"
        if french_score == english_score
        else "fr" if french_score > english_score
        else "en"
    )

    return {
        "language": language,
        "confidence": round(confidence, 4),
        "english_score": round(float(english_score), 2),
        "french_score": round(float(french_score), 2),
        "token_count": len(tokens),
    }


def preferred_language(
    page_detection: dict[str, Any],
    document_detection: dict[str, Any],
) -> dict[str, Any]:
    """Use page language when reliable, otherwise inherit document language."""

    if language_detection_is_reliable(page_detection):
        return {**page_detection, "source": "page_text"}

    if language_detection_is_reliable(document_detection):
        return {**document_detection, "source": "document_text"}

    return {
        "language": "unknown",
        "confidence": 0.0,
        "english_score": 0.0,
        "french_score": 0.0,
        "token_count": 0,
        "source": "insufficient_evidence",
    }


def language_detection_is_reliable(detection: dict[str, Any]) -> bool:
    """Require enough non-tied evidence before inheriting a language."""

    return (
        detection.get("language") in {"en", "fr"}
        and int(detection.get("token_count", 0) or 0) >= 8
        and float(detection.get("confidence", 0.0) or 0.0) >= 0.1
    )


def surrounding_language_text(markdown: str) -> str:
    """Remove weak or generated regions before detecting page language."""

    text = re.sub(
        r"\\\(.*?\\\)|\\\[.*?\\\]", " ", markdown or "", flags=re.DOTALL
    )
    text = re.sub(
        r"<math\b[^>]*>.*?</math>", " ", text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    text = re.sub(
        r"<!-- extracted-(?:chart|picture):.*?"
        r"<!-- /extracted-(?:chart|picture):.*?-->",
        " ",
        text,
        flags=re.DOTALL,
    )
    retained_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if (
            not stripped
            or stripped.startswith("|")
            or re.fullmatch(r"[\d\W_]+", stripped)
        ):
            continue
        retained_lines.append(stripped)
    return "\n".join(retained_lines)
