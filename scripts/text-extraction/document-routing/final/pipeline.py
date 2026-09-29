"""
Final PDF extraction pipeline for Project 2.

The project uses three different Python environments, so this file is run in
separate stages instead of importing every library at the same time:

1. inspect  -> PyMuPDF checks native text and interactive form widgets.
2. extract  -> Docling extracts text, tables, picture crops, and form content.
3. charts   -> Granite Vision processes charts and informative photographs.
4. finalize -> All results are merged into JSON, Markdown, and a run summary.

Keeping the stages in one file makes the complete flow easier to follow while
still allowing each stage to run in the environment that contains its models.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from text_quality import clean_document, clean_page, load_config


# ---------------------------------------------------------------------------
# Pipeline constants
# ---------------------------------------------------------------------------

PIPELINE_VERSION = "final-2.5"
GRANITE_MODEL_ID = "ibm-granite/granite-vision-4.1-4b"
GRANITE_PROMPT_VERSION = "granite-grounded-1.0"
CHANDRA_MODEL_ID = "datalab-to/chandra-ocr-2"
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

PDF_FIELD_IS_PASSWORD = 1 << 13
MAX_TRAINING_TEXT_CHARACTERS = 100_000_000
MAX_GRANITE_TASK_FILE_BYTES = 100_000_000
MAX_GRANITE_TASKS = 100_000
MAX_PICTURE_FILE_BYTES = 50_000_000
MAX_PICTURE_PIXELS = 100_000_000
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

FRENCH_GENERIC_CSV_HEADERS = {
    "category": "Catégorie",
    "label": "Libellé",
    "value": "Valeur",
    "series": "Série",
    "year": "Année",
    "month": "Mois",
    "date": "Date",
    "percentage": "Pourcentage",
    "percent": "Pourcentage",
    "count": "Nombre",
    "amount": "Montant",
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


# ---------------------------------------------------------------------------
# Small shared helpers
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


def validate_granite_task(
    task: dict[str, Any],
    allowed_run_folders: set[Path] | None = None,
) -> dict[str, Any]:
    """Validate one task and enforce source-run path containment."""

    if not isinstance(task, dict):
        raise ValueError("Granite task must be a JSON object")

    required = {
        "schema_version",
        "task_type",
        "source_run_folder",
        "page_number",
        "picture_number",
        "classification",
        "image",
        "output_folder",
        "expected_output_language",
        "language_detection",
    }
    optional = {
        "anchor_id",
        "classification_confidence",
        "model_id",
        "prompt_version",
        # Retained while old experimental shards are migrated.
        "output_language",
    }
    missing = sorted(required - task.keys())
    unexpected = sorted(task.keys() - required - optional)

    if missing:
        raise ValueError(f"Granite task is missing fields: {missing}")

    if unexpected:
        raise ValueError(f"Granite task has unexpected fields: {unexpected}")

    if task["schema_version"] not in {
        LEGACY_PICTURE_TASK_SCHEMA_VERSION,
        PICTURE_TASK_SCHEMA_VERSION,
    }:
        raise ValueError("Unsupported Granite picture task schema")

    if type(task["page_number"]) is not int or task["page_number"] < 1:
        raise ValueError("Granite task page_number must be a positive integer")

    if type(task["picture_number"]) is not int or task["picture_number"] < 1:
        raise ValueError("Granite task picture_number must be a positive integer")

    anchor_id = task.get("anchor_id")
    if anchor_id is not None and anchor_id != picture_anchor_identifier(
        task["page_number"], task["picture_number"]
    ):
        raise ValueError("Granite task anchor_id does not match its page and picture")

    if not isinstance(task["classification"], str):
        raise ValueError("Granite task classification must be text")

    for field in (
        "task_type",
        "source_run_folder",
        "image",
        "output_folder",
    ):
        if not isinstance(task[field], str) or not task[field]:
            raise ValueError(f"Granite task {field} must be nonempty text")

    confidence = task.get("classification_confidence")

    if confidence is not None and (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
    ):
        raise ValueError("Granite task classification_confidence must be numeric")

    output_language = task.get("expected_output_language")

    if output_language not in {"en", "fr", "unknown"}:
        raise ValueError(
            "Granite task expected_output_language must be en, fr, or unknown"
        )

    language_detection = task.get("language_detection")

    if language_detection is not None and not isinstance(
        language_detection, dict
    ):
        raise ValueError("Granite task language_detection must be an object")
    if language_detection is not None and language_detection.get("language") not in {
        "en", "fr", "unknown"
    }:
        raise ValueError("Granite language_detection language is unsupported")

    task_type = str(task.get("task_type") or "chart").lower()

    if task_type not in {"chart", "photograph", "map"}:
        raise ValueError(f"Unsupported Granite task type: {task_type}")
    if (
        task_type == "map"
        and task["schema_version"] != PICTURE_TASK_SCHEMA_VERSION
    ):
        raise ValueError("Granite map tasks require picture-task-2.1")

    output_folder = Path(str(task["output_folder"])).expanduser().resolve()
    source_run = Path(str(task["source_run_folder"])).expanduser().resolve()
    assets_folder = (source_run / "assets").resolve()
    charts_folder = (source_run / "charts").resolve()
    image_path = Path(str(task["image"])).expanduser().resolve(strict=False)

    if not source_run.is_dir():
        raise ValueError(f"Source run folder does not exist: {source_run}")

    if allowed_run_folders is not None and source_run not in allowed_run_folders:
        raise ValueError(f"Source run folder is not trusted: {source_run}")

    if not is_path_within(image_path, assets_folder):
        raise ValueError(f"Picture path escapes source assets: {image_path}")

    if not is_path_within(output_folder, charts_folder):
        raise ValueError(
            f"Granite output path escapes source charts: {output_folder}"
        )

    if image_path.suffix.lower() != ".png":
        raise ValueError(f"Granite picture crop must be PNG: {image_path}")

    validated = dict(task)
    validated["task_type"] = task_type
    validated["source_run_folder"] = str(source_run)
    validated["image"] = str(image_path)
    validated["output_folder"] = str(output_folder)
    return validated


def normalize_legacy_granite_task(
    task: Any,
    default_run_folder: Path,
) -> Any:
    """Add fields omitted by the established chart-only task format."""

    if not isinstance(task, dict):
        return task

    normalized = dict(task)
    normalized.setdefault("task_type", "chart")
    normalized.setdefault("source_run_folder", str(default_run_folder))
    normalized.setdefault("schema_version", LEGACY_PICTURE_TASK_SCHEMA_VERSION)
    legacy_language = normalized.get("output_language")
    normalized.setdefault(
        "expected_output_language",
        legacy_language if legacy_language in {"en", "fr"} else "unknown",
    )
    normalized.setdefault("language_detection", {
        "language": normalized["expected_output_language"],
        "confidence": 0.0,
        "source": "legacy_task",
    })
    return normalized


def validated_granite_output_folder(
    run_folder: Path,
    output_folder_value: Any,
) -> Path:
    """Resolve a saved Granite folder without allowing cross-run reads."""

    run_folder = run_folder.resolve()
    charts_folder = (run_folder / "charts").resolve()
    output_folder = Path(str(output_folder_value)).expanduser().resolve()

    if not is_path_within(output_folder, charts_folder):
        raise ValueError(
            f"Granite output path escapes run charts folder: {output_folder}"
        )

    return output_folder


def granite_result_is_compatible(
    metadata: dict[str, Any], task_type: str
) -> bool:
    """Return whether result schema and prompt provenance match its task."""

    normalized_type = str(task_type or "chart").strip().lower()
    declared_type = str(metadata.get("task_type") or "").strip().lower()
    if declared_type != normalized_type:
        return False
    schema_version = metadata.get("schema_version")
    if schema_version == LEGACY_PICTURE_RESULT_SCHEMA_VERSION:
        return normalized_type in {"chart", "photograph"}
    if schema_version != PICTURE_RESULT_SCHEMA_VERSION:
        return False
    expected_prompts = {
        "chart": ["granite-chart-csv-1", "granite-chart-summary-2"],
        "photograph": ["granite-photograph-2"],
        "map": ["granite-map-1"],
    }
    return metadata.get("prompt_versions") == expected_prompts.get(
        normalized_type
    )


def informative_picture_crop_failed(picture: dict[str, Any]) -> bool:
    """Return whether an informative picture candidate has no saved crop."""

    return bool(
        picture.get("classification", {}).get("granite_task_type")
    ) and not bool(picture.get("image_file"))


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


def normalize_granite_photo_description(text: str) -> str:
    """Remove Granite's optional photograph protocol wrapper lines."""

    lines = text.strip().splitlines()
    if lines and lines[0].strip() == "<start of description>":
        lines = lines[1:]
        if lines and lines[-1].strip() in {
            "<end of description>",
            "<end of description",
        }:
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


def compact_text(value: Any) -> str:
    """Create a punctuation-free string for tolerant form-label matching."""

    return re.sub(r"[^a-z0-9]+", "", normalize_text(value))


def nonempty_lines(text: str) -> list[str]:
    """Split text into visible non-empty lines."""

    return [line.strip() for line in text.splitlines() if line.strip()]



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


def apply_final_task_languages(
    chandra_tasks: list[dict[str, Any]],
    picture_tasks: list[dict[str, Any]],
    page_language_by_number: dict[int, dict[str, Any]],
    document_language: dict[str, Any],
) -> None:
    """Apply final selected-text language evidence to queued model tasks."""

    for task in picture_tasks:
        language_info = page_language_by_number.get(
            int(task["page_number"]), document_language
        )
        task["expected_output_language"] = language_info["language"]
        task["language_detection"] = language_info

    for task in chandra_tasks:
        language_info = page_language_by_number.get(
            int(task["page_number"]), document_language
        )
        task["expected_language"] = language_info["language"]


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


def response_language_validation(text: str, expected: str) -> dict[str, Any]:
    """Detect confident opposing-language output without rejecting short facts."""

    detection = detect_english_french_language(text)
    detected = str(detection["language"])
    token_count = int(detection.get("token_count", 0) or 0)
    confidence = float(detection.get("confidence", 0.0) or 0.0)
    opposing = expected in {"en", "fr"} and detected in {"en", "fr"} and detected != expected
    confident_mismatch = opposing and token_count >= 4 and confidence >= 0.35
    return {
        "expected_language": expected,
        "detected_language": detected,
        "detection": detection,
        "confident_mismatch": confident_mismatch,
        "publishable": not confident_mismatch,
        "rule": "opposing_language_requires_4_tokens_and_0.35_confidence",
    }


def stronger_language_prompt(prompt: dict[str, Any], expected: str) -> dict[str, Any]:
    """Return the single retry prompt used after a confident mismatch."""

    if expected == "fr":
        instruction = (
            "IMPORTANT : la réponse doit être rédigée entièrement en français. "
            "Ne répondez pas en anglais. "
        )
    elif expected == "en":
        instruction = (
            "IMPORTANT: write the entire response in English. Do not answer in French. "
        )
    else:
        instruction = "Use the source language and do not assume English. "
    return {
        **prompt,
        "system": instruction + str(prompt["system"]),
        "prompt_version": str(prompt.get("prompt_version") or "") + "-language-retry",
    }


def chart_prompts(language: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return localized, versioned Granite chart prompts."""

    if language == "fr":
        csv_system = (
            "Extrayez uniquement les renseignements visibles dans le graphique. "
            "Conservez exactement les libellés, les séries, les unités et les "
            "valeurs, sans les traduire. N'inventez aucune valeur manquante. "
            "Retournez uniquement un CSV RFC 4180 valide."
        )
        summary_system = (
            "Répondez uniquement en français en trois phrases factuelles courtes "
            "au maximum. Décrivez le sujet, la tendance ou la comparaison "
            "principale et seulement les valeurs importantes. Conservez sans "
            "traduction les noms propres, libellés, séries et unités visibles. "
            "Retournez du texte brut, sans titre, liste ni Markdown."
        )
    elif language == "en":
        csv_system = (
            "Extract only information visibly grounded in the chart. Preserve "
            "labels, series names, units, and values exactly without translation. "
            "Do not invent missing values. Return valid RFC 4180 CSV only."
        )
        summary_system = (
            "Respond only in English with no more than three short factual "
            "sentences. Cover the subject, principal trend or comparison, and "
            "only important values. Preserve visible proper names, labels, series "
            "names, and units without translation. Return plain text without "
            "headings, lists, or Markdown."
        )
    else:
        csv_system = (
            "Extract only visibly grounded chart data. Preserve every source "
            "label, series name, unit, and value exactly. Do not translate or "
            "invent content. Return valid RFC 4180 CSV only."
        )
        summary_system = (
            "Use the language of the visible surrounding content. Do not assume "
            "English. Give at most three short factual sentences and preserve "
            "source labels, proper names, series names, and units without translation."
        )
    return (
        {
            "system": csv_system,
            "user": "<chart2csv>",
            "max_tokens": 1024,
            "prompt_version": "granite-chart-csv-1",
        },
        {
            "system": summary_system,
            # Granite uses this protocol tag to select its chart-summary task.
            "user": "<chart2summary>",
            "max_tokens": 384,
            "prompt_version": "granite-chart-summary-2",
        },
    )


def photograph_prompt(language: str) -> dict[str, Any]:
    """Return a localized photograph prompt without an English default."""

    if language == "fr":
        system = (
            "Répondez uniquement en français en une à trois phrases factuelles. "
            "Décrivez le sujet principal, l'action, le contexte et tout texte "
            "visible utile. Conservez sans traduction les noms propres et le "
            "texte source. Ne devinez jamais l'identité, le lieu, la date, les "
            "relations, l'intention ni les caractéristiques démographiques. "
            "Retournez uniquement du texte brut."
        )
        user = "Décrivez fidèlement la photographie visible."
    elif language == "en":
        system = (
            "Respond only in English in one to three factual sentences. Cover "
            "the main subject, action, setting, and useful visible text. Preserve "
            "proper names and source text without translation. Never guess "
            "identity, location, date, relationships, intent, or demographics. "
            "Return plain text only."
        )
        user = "Describe the visible photograph faithfully."
    else:
        system = (
            "Use the language of the visible source content and do not assume "
            "English. Describe only visible facts in one to three sentences. "
            "Preserve proper names and source text without translation. Never "
            "guess identity, location, date, relationships, intent, or demographics."
        )
        user = "Describe the photograph in its source language."
    return {
        "system": system,
        "user": user,
        "max_tokens": 192,
        "prompt_version": "granite-photograph-2",
    }


def map_prompt(language: str) -> dict[str, Any]:
    """Return a localized prompt for grounded geographic map summaries."""

    if language == "fr":
        system = (
            "Répondez uniquement en français en une à trois phrases factuelles. "
            "Décrivez la zone géographique représentée, le sujet de la carte, "
            "les lieux, limites, symboles, couleurs, légende, échelle, orientation "
            "et relations spatiales clairement visibles. Conservez sans traduction "
            "les noms propres et le texte source. Ne déduisez jamais un lieu, une "
            "limite, une distance ou une relation qui n'est pas visible. Mentionnez "
            "l'incertitude lorsque le texte est illisible. Retournez uniquement du "
            "texte brut."
        )
        user = "Résumez fidèlement la carte géographique visible."
    elif language == "en":
        system = (
            "Respond only in English in one to three factual sentences. Describe "
            "the mapped geographic area, map subject, and clearly visible places, "
            "boundaries, symbols, colors, legend, scale, orientation, and spatial "
            "relationships. Preserve proper names and source text without "
            "translation. Never infer a location, boundary, distance, or relationship "
            "that is not visible. State uncertainty when text is unreadable. Return "
            "plain text only."
        )
        user = "Summarize the visible geographic map faithfully."
    else:
        system = (
            "Use the language of the visible source content and do not assume "
            "English. In one to three factual sentences, describe only visible map "
            "evidence: the geographic area, subject, places, boundaries, symbols, "
            "colors, legend, scale, orientation, and spatial relationships. Preserve "
            "proper names and source text without translation. Do not infer missing "
            "geography. Return plain text only."
        )
        user = "Summarize the geographic map in its source language."
    return {
        "system": system,
        "user": user,
        "max_tokens": 256,
        "prompt_version": "granite-map-1",
    }


def chandra_picture_prompts(
    task_type: str, language: str
) -> tuple[dict[str, Any], ...]:
    """Return versioned Chandra prompts without changing Granite behavior."""

    output_language = (
        "French"
        if language == "fr"
        else "English"
        if language == "en"
        else "the visible source language; do not assume English"
    )
    if task_type == "chart":
        return (
            {
                "system": (
                    "Extract only visible chart evidence. Preserve exact labels, "
                    "series, categories, units, and values. Use an empty cell when "
                    "a value is unreadable. Do not translate or invent values. "
                    "The first row must be a nonempty CSV header with at least "
                    "two columns. Return plain RFC 4180 CSV without commentary, "
                    "Markdown fences, HTML, or a title outside the CSV."
                ),
                "user": (
                    "Extract the visible chart data as CSV. Begin with the "
                    "nonempty header row and return CSV only."
                ),
                "max_tokens": 4096,
                "prompt_version": "chandra-chart-csv-2",
            },
            {
                "system": (
                    f"Respond in {output_language} using only visible evidence. "
                    "Give a concise factual interpretation. Preserve source labels "
                    "and state uncertainty where necessary."
                ),
                "user": "Summarize the visible chart evidence.",
                "max_tokens": 300,
                "prompt_version": "chandra-chart-summary-1",
            },
        )
    if task_type == "photograph":
        return ({
            "system": (
                f"Respond in {output_language}. Describe only visible facts. "
                "Preserve labels and proper names. Do not infer identity, event, "
                "location, or intent. State uncertainty where necessary. Return "
                "one to three complete plain-text sentences without Markdown, "
                "HTML, lists, or preamble."
            ),
            "user": "Describe the photograph factually.",
            "max_tokens": 1024,
            "prompt_version": "chandra-photograph-2",
        },)
    raise ValueError(f"Unsupported Chandra picture task: {task_type}")


def validate_chart_csv(csv_text: str) -> list[list[str]]:
    """Reject empty, malformed, or ragged chart CSV before publication."""

    try:
        rows = list(csv.reader(io.StringIO(csv_text), strict=True))
    except csv.Error as error:
        raise ValueError(f"Chart response is not parseable CSV: {error}") from error
    if len(rows) < 2 or len(rows[0]) < 2 or not any(
        cell.strip() for cell in rows[0]
    ):
        raise ValueError("Chart CSV requires a nonempty header")
    width = len(rows[0])
    if width == 2:
        rows = [
            [",".join(row[:-1]), row[-1]]
            if len(row) == 3 and row[1].startswith(" ") and row[-1].strip()
            else row
            for row in rows
        ]
    if any(len(row) != width for row in rows):
        raise ValueError("Chart CSV rows have inconsistent column counts")
    if not any(cell.strip() for row in rows[1:] for cell in row[1:]):
        raise ValueError("Chart CSV has no extracted data values")
    return rows


def normalize_chart_csv(csv_text: str) -> str:
    """Validate chart CSV and serialize any narrowly repaired fields."""

    output = io.StringIO()
    csv.writer(output, lineterminator="\n").writerows(validate_chart_csv(csv_text))
    return output.getvalue().rstrip("\n")


def refusal_detected(text: str) -> bool:
    """Detect common model refusals without rejecting uncertainty statements."""

    normalized = re.sub(r"\s+", " ", text.casefold()).strip()
    if len(normalized) > 600:
        return False
    return any(normalized.startswith(phrase) for phrase in (
        "i cannot inspect this image", "i can't inspect this image",
        "i cannot view the image", "i cannot analyze the image",
        "i cannot analyze this document", "i cannot analyze this chart",
        "unable to inspect the image", "unable to extract chart data",
        "unable to extract text from the image", "no image was provided",
        "as an ai, i cannot", "je ne peux pas analyser cette image",
        "je ne peux pas analyser ce document",
        "je ne peux pas analyser ce graphique",
        "impossible d'analyser l'image",
        "impossible d'analyser le document",
    ))


class RetryableVisionOutputError(ValueError):
    """A structurally valid request whose generated output should be retried."""

    retryable = True


def validate_service_generation(
    response: str,
    request: dict[str, Any],
    *,
    allow_truncated: bool = False,
) -> None:
    """Reject truncated and pathological service responses."""

    if (
        request.get("finish_reason") not in {"stop", "eos_token"}
        and not allow_truncated
    ):
        raise RetryableVisionOutputError(
            "Vision service generation may be truncated: "
            f"{request.get('finish_reason') or 'unknown'}"
        )
    normalized = [line.strip() for line in response.splitlines() if line.strip()]
    if not normalized:
        raise ValueError("Vision service response is empty")
    if refusal_detected(response):
        raise ValueError("Vision service response is a refusal")
    if len(normalized) >= 8 and max(Counter(normalized).values()) >= 6:
        raise ValueError("Vision service response contains pathological repetition")


def validate_photo_description(response: str) -> None:
    """Reject empty, refused, repetitive, or structured picture summaries."""

    if not response.strip():
        raise ValueError("Photograph description is empty")
    if refusal_detected(response):
        raise ValueError("Photograph description is a refusal")
    normalized = [line.strip() for line in response.splitlines() if line.strip()]
    if len(normalized) >= 8 and max(Counter(normalized).values()) >= 6:
        raise ValueError("Photograph description contains pathological repetition")
    if len(response) > 2_000:
        raise ValueError("Photograph description exceeds 2000 characters")
    if re.search(
        r"```|</?[A-Za-z][^>]*>|^\s*(?:#|[-*]\s)", response, re.MULTILINE
    ):
        raise ValueError("Photograph description is not plain text")


def localize_generic_csv_headers(csv_text: str, language: str) -> str:
    """Translate only generic model-created CSV headers for French output."""

    if language != "fr" or not csv_text.strip():
        return csv_text

    try:
        rows = list(csv.reader(io.StringIO(csv_text)))
    except csv.Error:
        return csv_text

    if not rows:
        return csv_text

    rows[0] = [
        FRENCH_GENERIC_CSV_HEADERS.get(cell.strip().lower(), cell)
        for cell in rows[0]
    ]
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerows(rows)
    return output.getvalue().rstrip("\n")


def chart_output_language(
    task: dict[str, Any],
    tasks_path: Path,
    override: str,
    document_detection: dict[str, Any],
) -> tuple[str, str]:
    """Resolve a chart language from override, task metadata, or saved text."""

    if override in {"en", "fr"}:
        return override, "command_line_override"

    task_language = str(
        task.get("expected_output_language") or task.get("output_language") or ""
    ).lower()

    if task_language in {"en", "fr"}:
        return task_language, "chart_task"

    page_number = int(task.get("page_number", 0) or 0)
    source_run = Path(
        str(task.get("source_run_folder") or tasks_path.parent)
    ).expanduser().resolve()
    page_text_paths = (
        source_run / "chandra" / f"page_{page_number:03d}" / "page.md",
        source_run / "pages" / "tesseract" / f"page_{page_number:03d}.txt",
        source_run / "pages" / "docling-text" / f"page_{page_number:03d}.txt",
        source_run / "pages" / "native-text" / f"page_{page_number:03d}.txt",
    )

    for page_text_path in page_text_paths:
        if not page_text_path.is_file():
            continue
        page_detection = detect_english_french_language(
            surrounding_language_text(
                page_text_path.read_text(encoding="utf-8")
            )
        )
        if (
            page_detection["language"] in {"en", "fr"}
            and int(page_detection["token_count"]) >= 8
            and float(page_detection["confidence"]) >= 0.1
        ):
            return str(page_detection["language"]), str(page_text_path)

    source_document_detection = saved_document_language(source_run)
    resolved = preferred_language(
        {},
        source_document_detection
        if source_document_detection.get("language") in {"en", "fr"}
        else document_detection,
    )
    return str(resolved["language"]), str(resolved["source"])


def saved_document_language(run_folder: Path) -> dict[str, Any]:
    """Read aggregated document language, with a raw-text fallback."""

    manifest_path = run_folder / "routing_manifest.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        language = manifest.get("document_language")
        if (
            isinstance(language, dict)
            and language.get("language") in {"en", "fr", "unknown"}
        ):
            return language
    return detect_english_french_language(
        surrounding_language_text(
            read_optional_text(run_folder / "document.md") or ""
        )
    )


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one stage of the final PDF extraction pipeline."
    )

    subparsers = parser.add_subparsers(dest="stage", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect native text and form widgets with PyMuPDF.",
    )
    inspect_parser.add_argument("--pdf", type=Path, required=True)
    inspect_parser.add_argument("--output-folder", type=Path, required=True)
    inspect_parser.add_argument("--trusted-output-root", type=Path, required=True)
    inspect_parser.add_argument(
        "--native-text-threshold",
        type=int,
        default=20,
        help="Pages below this non-space character count are scan candidates.",
    )
    inspect_parser.add_argument(
        "--page-checkpoint-root",
        type=Path,
        help="Durable root used to reuse a valid PyMuPDF inspection.",
    )

    extract_parser = subparsers.add_parser(
        "extract",
        help="Extract text, tables, pictures, and forms with Docling.",
    )
    extract_parser.add_argument("--pdf", type=Path, required=True)
    extract_parser.add_argument("--output-folder", type=Path, required=True)
    extract_parser.add_argument("--trusted-output-root", type=Path, required=True)
    extract_parser.add_argument("--inspection-json", type=Path, required=True)
    extract_parser.add_argument(
        "--languages",
        nargs="+",
        default=["eng", "fra"],
        help="Tesseract language codes used by Docling OCR.",
    )
    extract_parser.add_argument(
        "--chandra-routing-mode",
        choices=("off", "shadow", "enabled"),
        default="enabled",
        help="Calculate selective Chandra routing or also publish its tasks.",
    )
    extract_parser.add_argument(
        "--table-recovery-mode",
        choices=("off", "shadow"),
        default="off",
        help="Generate review-only Chandra tasks for uncertain and poor tables.",
    )
    extract_parser.add_argument(
        "--table-recovery-crop-strategy",
        choices=("tight", "expanded", "full_page"),
        default="expanded",
    )
    extract_parser.add_argument(
        "--table-recovery-margin-points", type=float, default=12.0,
    )
    extract_parser.add_argument(
        "--force-chandra-pages",
        type=int,
        nargs="*",
        default=[],
        help="Explicit test override. Production routing remains policy based.",
    )
    extract_parser.add_argument(
        "--handwriting-pages",
        type=int,
        nargs="*",
        default=[],
        help="Human-annotated handwriting pages that always require Chandra.",
    )
    extract_parser.add_argument(
        "--routing-policy",
        type=Path,
        help=(
            "Versioned OCR routing policy JSON. The bundled production policy is "
            "used when this option is omitted."
        ),
    )
    extract_parser.add_argument(
        "--page-checkpoint-root",
        type=Path,
        help="Durable root for one-page extraction checkpoints.",
    )
    extract_parser.add_argument(
        "--page-checkpoint-schema-version",
        default="page-checkpoint-1.1",
    )
    extract_parser.add_argument(
        "--gpu-queue-root",
        type=Path,
        help="Shared GPU queue receiving committed page tasks immediately.",
    )
    extract_parser.add_argument("--document-index", type=int)
    extract_parser.add_argument("--run-folder-list", type=Path)
    extract_parser.add_argument("--producer-cluster")
    extract_parser.add_argument("--producer-job-id")
    extract_parser.add_argument("--producer-worker-id")
    extract_parser.add_argument(
        "--docling-timeout-seconds", type=int, default=600,
        choices=(600, 1200, 2400),
        help="Bound Docling conversion for the three scale retry profiles.",
    )

    chart_parser = subparsers.add_parser(
        "charts",
        help="Process queued chart and photograph crops with Granite Vision.",
    )
    chart_parser.add_argument("--tasks-jsonl", type=Path, required=True)
    chart_parser.add_argument("--trusted-output-root", type=Path, required=True)
    chart_parser.add_argument(
        "--allowed-run-list",
        type=Path,
        help="Exact trusted run folders for a scale-experiment task shard.",
    )
    chart_parser.add_argument(
        "--model-id",
        default=GRANITE_MODEL_ID,
    )
    chart_parser.add_argument(
        "--output-language",
        choices=("auto", "en", "fr"),
        default="auto",
        help=(
            "Language for picture outputs, summaries, and Markdown labels. "
            "The default detects English or French from the saved page text."
        ),
    )

    service_parser = subparsers.add_parser(
        "granite-service",
        help="Process picture tasks through a persistent vLLM endpoint.",
    )
    service_parser.add_argument("--tasks-jsonl", type=Path, required=True)
    service_parser.add_argument(
        "--trusted-output-root", type=Path, required=True
    )
    service_parser.add_argument("--endpoint", required=True)
    service_parser.add_argument("--model-id", default=GRANITE_MODEL_ID)

    finalize_parser = subparsers.add_parser(
        "finalize",
        help="Merge all stage outputs into the final result.",
    )
    finalize_parser.add_argument("--output-folder", type=Path, required=True)
    finalize_parser.add_argument("--trusted-output-root", type=Path, required=True)
    finalize_parser.add_argument(
        "--write-canonical-json",
        action="store_true",
        help="Write the Stage 1 canonical document debug artifact.",
    )

    return parser


# ---------------------------------------------------------------------------
# Stage 1: PyMuPDF inspection
# ---------------------------------------------------------------------------


def checkbox_widget_value(value: Any) -> bool:
    """Convert PyMuPDF checkbox values such as Yes and Off into booleans."""

    normalized = str(value or "").strip().lower()
    return normalized not in {
        "",
        "off",
        "false",
        "no",
        "none",
        "0",
        "unchecked",
    }


def inspect_widget(widget: Any, page_number: int) -> dict[str, Any]:
    """Convert one PyMuPDF widget into plain JSON-compatible information."""

    field_type = str(getattr(widget, "field_type_string", "") or "Unknown")
    raw_value = getattr(widget, "field_value", None)
    compact_type = field_type.lower().replace(" ", "")

    if compact_type in {"checkbox", "radiobutton"}:
        semantic_value: Any = checkbox_widget_value(raw_value)
    else:
        semantic_value = "" if raw_value is None else str(raw_value)

    rect = widget.rect

    try:
        button_states = widget.button_states()
    except Exception:
        # Some widget types do not expose button states. The field value is
        # still useful, so this does not need to stop the complete pipeline.
        button_states = None

    return {
        "page_number": page_number,
        "field_name": str(getattr(widget, "field_name", "") or ""),
        "field_label": str(getattr(widget, "field_label", "") or ""),
        "field_type": field_type,
        "raw_value": raw_value,
        "semantic_value": semantic_value,
        "field_flags": int(getattr(widget, "field_flags", 0) or 0),
        "bbox": [
            round(float(rect.x0), 2),
            round(float(rect.y0), 2),
            round(float(rect.x1), 2),
            round(float(rect.y1), 2),
        ],
        "button_states": button_states,
    }


def compact_character_count(text: str) -> int:
    """Count visible characters while ignoring spaces and line breaks."""

    return len(re.sub(r"\s+", "", text))


def run_inspection(args: argparse.Namespace) -> None:
    """Inspect native PDF signals before the heavier Docling stage."""

    # PyMuPDF changed its import name over time. Supporting both names keeps
    # this script compatible with the existing canai-rag environment.
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf
    from ocr_routing import corrupt_text_layer_features, math_span_evidence

    pdf_path = args.pdf.expanduser().resolve()
    output_folder = validate_output_tree(
        args.output_folder, args.trusted_output_root
    )
    require_files(pdf_path)

    checkpoint_configuration = {
        "pipeline_version": PIPELINE_VERSION,
        "native_text_threshold": args.native_text_threshold,
    }
    if args.page_checkpoint_root is not None:
        from page_checkpoints import restore_inspection_checkpoint

        if restore_inspection_checkpoint(
            args.page_checkpoint_root,
            pdf_path,
            output_folder,
            checkpoint_configuration,
        ):
            print("Reused valid PyMuPDF inspection checkpoint.")
            return

    native_text_folder = output_folder / "pages" / "native-text"
    forms_folder = output_folder / "forms"
    native_text_folder.mkdir(parents=True, exist_ok=True)
    forms_folder.mkdir(parents=True, exist_ok=True)

    pages: list[dict[str, Any]] = []
    all_widgets: list[dict[str, Any]] = []
    start_time = time.perf_counter()
    with pymupdf.open(pdf_path) as document:
        for page_index, page in enumerate(document):
            page_number = page_index + 1
            native_text = page.get_text("text")
            native_characters = compact_character_count(native_text)
            page_area = max(float(page.rect.width * page.rect.height), 1.0)
            image_rectangles = []
            for image_info in page.get_images(full=True):
                try:
                    for rectangle in page.get_image_rects(image_info[0]):
                        clipped = rectangle & page.rect
                        if not clipped.is_empty:
                            image_rectangles.append(clipped)
                except (RuntimeError, ValueError):
                    continue
            raster_coverage = min(
                sum(float(rectangle.width * rectangle.height) for rectangle in image_rectangles)
                / page_area,
                1.0,
            )
            native_spans = [
                {
                    "text": str(span.get("text") or ""),
                    "font": str(span.get("font") or ""),
                    "size": float(span.get("size", 0.0) or 0.0),
                    "bbox": [round(float(value), 2) for value in span.get("bbox", [])],
                }
                for block in page.get_text("dict").get("blocks", [])
                for line in block.get("lines", [])
                for span in line.get("spans", [])
                if span.get("text")
            ]
            formula_evidence = math_span_evidence(native_spans)

            widgets = [
                inspect_widget(widget, page_number)
                for widget in (page.widgets() or [])
            ]
            all_widgets.extend(widgets)

            native_text_path = (
                native_text_folder / f"page_{page_number:03d}.txt"
            )
            write_text_secure(native_text_path, native_text)

            pages.append(
                {
                    "page_number": page_number,
                    "width": round(float(page.rect.width), 2),
                    "height": round(float(page.rect.height), 2),
                    "rotation": int(page.rotation),
                    "native_text_characters": native_characters,
                    "native_text_file": str(native_text_path),
                    "image_count": len(page.get_images(full=True)),
                    "raster_coverage": round(raster_coverage, 6),
                    "native_text_layer_quality": corrupt_text_layer_features(
                        native_text
                    ),
                    "formula_evidence": formula_evidence,
                    "widget_count": len(widgets),
                    "is_scanned_candidate": (
                        native_characters < args.native_text_threshold
                    ),
                }
            )

    inspection_runtime = time.perf_counter() - start_time

    # This document-level flag is used only to decide whether Docling should
    # force OCR over every page. Individual page flags are still kept in the
    # JSON manifest for later routing and analysis.
    document_is_scanned = bool(pages) and all(
        page["is_scanned_candidate"] for page in pages
    )

    result = {
        "pipeline_version": PIPELINE_VERSION,
        "source_pdf": str(pdf_path),
        "page_count": len(pages),
        "native_text_threshold": args.native_text_threshold,
        "document_is_scanned_candidate": document_is_scanned,
        "inspection_runtime_seconds": round(inspection_runtime, 4),
        "total_widgets": len(all_widgets),
        "pages": pages,
        "widgets": all_widgets,
    }
    if (output_folder / "source.pdf").is_file():
        result["source_pdf_copy"] = "source.pdf"

    write_json(output_folder / "pymupdf_inspection.json", result)
    write_json(forms_folder / "native_widgets.json", all_widgets)
    if args.page_checkpoint_root is not None:
        from page_checkpoints import commit_inspection_checkpoint

        commit_inspection_checkpoint(
            args.page_checkpoint_root,
            pdf_path,
            output_folder,
            checkpoint_configuration,
        )

    print("PyMuPDF inspection completed.")
    print(f"Pages: {len(pages)}")
    print(f"Native widgets: {len(all_widgets)}")
    print(f"Scanned document candidate: {document_is_scanned}")


# ---------------------------------------------------------------------------
# Stage 2A: Docling extraction and routing
# ---------------------------------------------------------------------------


def serialize_docling_value(value: Any) -> Any:
    """Convert Docling/Pydantic objects into JSON-compatible values."""

    if value is None:
        return None

    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json")
        except TypeError:
            return value.model_dump()

    if isinstance(value, dict):
        return {
            str(key): serialize_docling_value(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [serialize_docling_value(item) for item in value]

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def docling_item_page_number(item: Any) -> int | None:
    """Get the first page number recorded in a Docling item's provenance."""

    provenance = getattr(item, "prov", None) or []

    if not provenance:
        return None

    return int(provenance[0].page_no)


def docling_item_bounding_box(item: Any) -> dict[str, Any] | None:
    """Return the first Docling provenance box in neutral coordinates."""

    provenance = serialize_docling_value(getattr(item, "prov", None) or [])
    if not isinstance(provenance, list) or not provenance:
        return None
    first = provenance[0]
    if not isinstance(first, dict):
        return None
    box = first.get("bbox", first.get("bounding_box"))
    if not isinstance(box, dict):
        return None
    aliases = (
        ("l", "left", "x0"),
        ("t", "top", "y0"),
        ("r", "right", "x1"),
        ("b", "bottom", "y1"),
    )
    values: list[float] = []
    for names in aliases:
        value = next((box[name] for name in names if name in box), None)
        if value is None:
            return None
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            return None
    left, top, right, bottom = values
    result: dict[str, Any] = {
        "left": left,
        "top": top,
        "right": right,
        "bottom": bottom,
    }
    coord_origin = box.get("coord_origin")
    if coord_origin is not None:
        result["coord_origin"] = str(coord_origin)
    return result


def docling_item_self_ref(item: Any) -> str | None:
    """Return Docling's stable item reference when the version exposes it."""

    value = getattr(item, "self_ref", None)
    text = str(value or "").strip()
    return text or None


def docling_pictures_in_reading_order(
    document: Any,
) -> list[tuple[Any, int | None, bool]]:
    """Return pictures in the same traversal order used by Docling export."""

    pictures = list(document.pictures)
    pictures_by_ref = {
        reference: picture
        for picture in pictures
        if (reference := docling_item_self_ref(picture)) is not None
    }
    remaining_ids = {id(picture) for picture in pictures}
    ordered: list[tuple[Any, int | None, bool]] = []
    iterate_items = getattr(document, "iterate_items", None)

    if callable(iterate_items):
        try:
            for reading_order_index, entry in enumerate(iterate_items()):
                item = entry[0] if isinstance(entry, tuple) else entry
                reference = docling_item_self_ref(item)
                picture = pictures_by_ref.get(reference) if reference else None
                if picture is None and id(item) in remaining_ids:
                    picture = item
                if picture is None or id(picture) not in remaining_ids:
                    continue
                remaining_ids.remove(id(picture))
                ordered.append((picture, reading_order_index, True))
        except (AttributeError, TypeError):
            # A later page-level count check prevents fallback collection order
            # from being treated as a verified Markdown position.
            ordered = []
            remaining_ids = {id(picture) for picture in pictures}

    for picture in pictures:
        if id(picture) in remaining_ids:
            ordered.append((picture, None, False))

    return ordered


def picture_anchor_identifier(page_number: int, picture_number: int) -> str:
    """Return the stable internal Markdown anchor for one Docling picture."""

    return f"page_{page_number:03d}_picture_{picture_number:02d}"


def anchor_page_picture_markdown(
    page_markdown: str,
    pictures: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Replace verified page-local placeholders with identity-bearing anchors."""

    matches = list(PICTURE_PLACEHOLDER_PATTERN.finditer(page_markdown))
    order_verified = all(
        picture.get("reading_order_index") is not None for picture in pictures
    )
    exact = len(matches) == len(pictures) and order_verified
    status = "exact" if exact else "page_fallback"
    reason = None
    if not order_verified and pictures:
        reason = "docling_reading_order_unavailable"
    elif len(matches) != len(pictures):
        reason = "page_placeholder_count_mismatch"

    for picture in pictures:
        picture["anchor_status"] = status
        picture["anchor_fallback_reason"] = reason

    if not exact:
        return page_markdown, {
            "status": status,
            "placeholder_count": len(matches),
            "picture_count": len(pictures),
            "reason": reason,
        }

    output: list[str] = []
    cursor = 0
    for match, picture in zip(matches, pictures):
        output.append(page_markdown[cursor:match.start()])
        output.append(f"<!-- picture-anchor:{picture['anchor_id']} -->")
        cursor = match.end()
    output.append(page_markdown[cursor:])
    return "".join(output), {
        "status": status,
        "placeholder_count": len(matches),
        "picture_count": len(pictures),
        "reason": reason,
    }


def clipped_box_coverage(
    boxes: list[dict[str, float]], page_width: float, page_height: float
) -> float:
    """Return capped page coverage after clipping every provenance box."""

    if page_width <= 0 or page_height <= 0:
        return 0.0
    covered = 0.0
    for box in boxes:
        raw_left, raw_right = float(box["left"]), float(box["right"])
        raw_top, raw_bottom = float(box["top"]), float(box["bottom"])
        left = max(0.0, min(raw_left, raw_right, page_width))
        right = max(0.0, min(max(raw_left, raw_right), page_width))
        top = max(0.0, min(raw_top, raw_bottom, page_height))
        bottom = max(0.0, min(max(raw_top, raw_bottom), page_height))
        covered += max(0.0, right - left) * max(0.0, bottom - top)
    return round(min(covered / (page_width * page_height), 1.0), 6)


def box_overlap_fraction(
    box: dict[str, float] | None,
    other_boxes: list[dict[str, float]],
) -> float:
    """Return the largest intersection as a fraction of the candidate box."""

    if not isinstance(box, dict):
        return 0.0
    left, right = sorted((float(box["left"]), float(box["right"])))
    top, bottom = sorted((float(box["top"]), float(box["bottom"])))
    area = max(0.0, right - left) * max(0.0, bottom - top)
    if not area:
        return 0.0
    overlaps = []
    for other in other_boxes:
        other_left, other_right = sorted((float(other["left"]), float(other["right"])))
        other_top, other_bottom = sorted((float(other["top"]), float(other["bottom"])))
        width = max(0.0, min(right, other_right) - max(left, other_left))
        height = max(0.0, min(bottom, other_bottom) - max(top, other_top))
        overlaps.append(width * height / area)
    return round(max(overlaps, default=0.0), 6)


def picture_routing_decision(
    picture: dict[str, Any],
    page_decision: dict[str, Any],
    policy: dict[str, Any],
    *,
    page_width: float,
    page_height: float,
    page_class: str,
    form_candidate: bool,
    table_boxes: list[dict[str, float]],
) -> dict[str, Any]:
    """Decide Granite eligibility only after page OCR routing is known."""

    classification = picture.get("classification", {})
    task_type = classification.get("granite_task_type")
    confidence = classification.get("top_confidence")
    coverage = clipped_box_coverage(
        [picture["bounding_box"]]
        if isinstance(picture.get("bounding_box"), dict) else [],
        page_width,
        page_height,
    )
    candidate = bool(task_type)
    eligible = bool(candidate and picture.get("image_file"))
    reasons: list[str] = []
    target_page_route = (
        page_decision.get("shadow_selected_text_source")
        or page_decision.get("selected_text_source")
    )
    settings = policy["picture_routing"]
    if candidate and not picture.get("image_file"):
        reasons.append("PICTURE_CROP_UNAVAILABLE")
    if task_type == "chart":
        confidence_value = float(confidence or 0.0)
        if confidence_value < float(settings["minimum_chart_confidence"]):
            eligible = False
            reasons.append("CHART_CONFIDENCE_BELOW_THRESHOLD")
        likely_handwriting_failure = page_class == "handwriting_or_flattened_form" or bool(
            page_decision.get("tesseract_acceptance", {}).get("critical_failures")
        )
        if likely_handwriting_failure:
            eligible = False
            reasons.append("POSSIBLE_HANDWRITING_CHART_CONFUSION")
        if form_candidate and coverage >= float(settings["maximum_distinct_chart_coverage"]):
            eligible = False
            reasons.append("CHART_CANDIDATE_EXPLAINED_BY_FORM")
        if box_overlap_fraction(picture.get("bounding_box"), table_boxes) >= 0.5:
            eligible = False
            reasons.append("CHART_CANDIDATE_EXPLAINED_BY_TABLE")
        if target_page_route == "chandra":
            if coverage >= float(settings["page_sized_crop_coverage"]):
                eligible = False
                reasons.append("GRANITE_SUPPRESSED_CHANDRA_PAGE")
            elif (
                coverage <= float(settings["maximum_distinct_chart_coverage"])
                and confidence_value >= float(settings["strong_chart_confidence"])
                and not likely_handwriting_failure
            ):
                reasons.append("DISTINCT_CHART_AND_CHANDRA_PAGE")
            else:
                eligible = False
                reasons.append("GRANITE_SUPPRESSED_CHANDRA_PAGE")
    return {
        "granite_candidate": candidate,
        "granite_eligible": eligible,
        "granite_suppression_reasons": list(dict.fromkeys(reasons)) if not eligible else [],
        "granite_routing_reasons": list(dict.fromkeys(reasons)) if eligible else [],
        "crop_to_page_coverage": coverage,
        "page_ocr_route": target_page_route,
        "task_type": task_type if eligible else None,
    }


def export_docling_page_markdown(
    document: Any, page_number: int, fallback_text: str
) -> tuple[str, str]:
    """Export one structured Docling page without mixing adjacent pages."""

    try:
        page_markdown = document.export_to_markdown(page_no=page_number)
    except TypeError:
        # Older Docling builds lack page-scoped export. This representation is
        # retained for shadow analysis only and cannot safely drive replacement.
        return fallback_text, "plain_text_legacy_fallback"
    return str(page_markdown or ""), "docling_page_markdown"


def picture_classification(picture: Any) -> dict[str, Any]:
    """Return Docling's highest-confidence picture classification."""

    annotations = serialize_docling_value(
        getattr(picture, "annotations", [])
    )
    predicted_classes: list[dict[str, Any]] = []

    if isinstance(annotations, list):
        for annotation in annotations:
            if not isinstance(annotation, dict):
                continue

            classes = annotation.get("predicted_classes", [])

            if isinstance(classes, list):
                predicted_classes.extend(
                    item for item in classes if isinstance(item, dict)
                )

    predicted_classes.sort(
        key=lambda item: float(item.get("confidence", 0.0)),
        reverse=True,
    )

    top_class = (
        str(predicted_classes[0].get("class_name"))
        if predicted_classes
        else None
    )
    top_confidence = (
        float(predicted_classes[0].get("confidence", 0.0))
        if predicted_classes
        else None
    )

    normalized_class = str(top_class or "").strip().lower()
    task_type = None

    if normalized_class in CHART_CLASSES:
        task_type = "chart"
    elif normalized_class in PHOTOGRAPH_CLASSES:
        task_type = "photograph"
    elif normalized_class in MAP_CLASSES:
        task_type = "map"

    return {
        "top_class": top_class,
        "top_confidence": top_confidence,
        "is_chart": task_type == "chart",
        "is_photograph": task_type == "photograph",
        "is_map": task_type == "map",
        "is_excluded": normalized_class in EXCLUDED_PICTURE_CLASSES,
        "granite_task_type": task_type,
        "predicted_classes": predicted_classes,
    }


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


def render_pdf_page_at_dpi(
    pdf_path: Path,
    page_number: int,
    image_path: Path,
    dpi: int,
) -> dict[str, Any]:
    """Render one source PDF page at its real target DPI for OCR probing."""

    try:
        try:
            import pymupdf
        except ImportError:
            import fitz as pymupdf
        with pymupdf.open(pdf_path) as source:
            page = source[page_number - 1]
            pixmap = page.get_pixmap(dpi=dpi, alpha=False)
            replace_output_file(
                image_path,
                lambda temporary_path: pixmap.save(str(temporary_path)),
            )
            return {
                "renderer": "pymupdf",
                "width": int(pixmap.width),
                "height": int(pixmap.height),
                "dpi": dpi,
            }
    except ImportError:
        import pypdfium2

        source = pypdfium2.PdfDocument(pdf_path)
        try:
            page = source[page_number - 1]
            image = page.render(scale=dpi / 72.0).to_pil().convert("RGB")
            replace_output_file(image_path, image.save)
            return {
                "renderer": "pypdfium2",
                "width": int(image.width),
                "height": int(image.height),
                "dpi": dpi,
            }
        finally:
            source.close()


def run_tesseract_tsv_probe(
    image_path: Path,
    languages: list[str],
    artifact_folder: Path,
    page_number: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one 300 DPI TSV probe and retain its raw evidence."""

    from ocr_routing import failed_tesseract_features, parse_tesseract_tsv

    tsv_path = artifact_folder / f"page_{page_number:03d}.tsv"
    text_path = artifact_folder / f"page_{page_number:03d}.txt"
    started = time.perf_counter()
    command = [
        "tesseract", str(image_path), "stdout", "-l", "+".join(languages),
        "--dpi", "300", "tsv",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=180,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"Tesseract exited {completed.returncode}: {completed.stderr.strip()}"
            )
        write_text_secure(tsv_path, completed.stdout)
        quality = parse_tesseract_tsv(completed.stdout)
        write_text_secure(text_path, str(quality["text"]).strip() + "\n")
        quality["raw_tsv_file"] = str(tsv_path)
        quality["raw_text_file"] = str(text_path)
        quality["runtime_seconds"] = round(time.perf_counter() - started, 4)
        return quality, {
            "command": command,
            "return_code": completed.returncode,
            "stderr": completed.stderr.strip(),
        }
    except (OSError, subprocess.TimeoutExpired, RuntimeError, ValueError) as error:
        quality = failed_tesseract_features(f"{type(error).__name__}: {error}")
        quality["runtime_seconds"] = round(time.perf_counter() - started, 4)
        write_text_secure(
            artifact_folder / f"page_{page_number:03d}.error.txt",
            str(quality["error"]) + "\n",
        )
        return quality, {"command": command, "error": quality["error"]}


def chandra_system_prompt(page_class: str, reasons: list[str]) -> str:
    """Build a faithful page prompt without dropping secondary structures."""

    instructions = [
        "Perform faithful layout-preserving OCR in reading order.",
        "Do not invent missing content.",
    ]
    if page_class == "formula_page":
        instructions.append(
            "Preserve equations exactly as KaTeX-compatible LaTeX in <math> "
            "elements and do not repair unclear expressions."
        )
    if any(
        reason in reasons
        for reason in ("manual_override", "manual_handwriting")
    ):
        instructions.append(
            "Transcribe handwriting exactly and preserve uncertainty."
        )
    if "scanned_or_flattened_form" in reasons:
        instructions.append(
            "Preserve every form label and value association, checkbox state, "
            "table, and handwritten entry."
        )
    return " ".join(instructions)


def create_docling_converter(
    languages: list[str],
    document_is_scanned: bool,
    docling_timeout_seconds: int,
) -> Any:
    """Build one Docling converter for reuse across compatible page tasks."""

    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        TableStructureOptions,
        TesseractCliOcrOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    artifacts_value = os.environ.get("DOCLING_ARTIFACTS_PATH")
    if not artifacts_value:
        raise RuntimeError(
            "DOCLING_ARTIFACTS_PATH is not set. "
            "Run: source $HOME/shared_cache_env.sh"
        )
    pipeline_options = PdfPipelineOptions(
        artifacts_path=Path(artifacts_value),
        do_ocr=True,
        ocr_options=TesseractCliOcrOptions(
            lang=languages,
            force_full_page_ocr=document_is_scanned,
        ),
        do_table_structure=True,
        table_structure_options=TableStructureOptions(do_cell_matching=True),
        do_picture_classification=True,
        generate_page_images=True,
        generate_picture_images=True,
        images_scale=2.0,
        do_chart_extraction=False,
        do_picture_description=False,
        document_timeout=docling_timeout_seconds,
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


def run_docling_extraction(
    pdf_path: Path,
    output_folder: Path,
    inspection_path: Path,
    languages: list[str],
    chandra_routing_mode: str,
    force_chandra_pages: set[int],
    handwriting_pages: set[int] | None = None,
    routing_policy_path: Path | None = None,
    docling_timeout_seconds: int = 600,
    page_range: tuple[int, int] | None = None,
    converter: Any | None = None,
    table_recovery_mode: str = "off",
    table_recovery_crop_strategy: str = "expanded",
    table_recovery_margin_points: float = 12.0,
) -> None:
    """Run Docling, save extracted assets, and create the routing manifest."""

    # These imports are intentionally inside this function. The inspect and
    # chart environments do not contain Docling, but they can still import the
    # same pipeline.py file and run their own stages.
    from ocr_routing import (
        CHANDRA_TASK_SCHEMA_VERSION,
        classify_page,
        combine_formula_evidence,
        compute_image_quality,
        compute_quality_features,
        failed_tesseract_features,
        load_routing_policy,
        route_page,
    )

    require_files(pdf_path, inspection_path)
    routing_policy = load_routing_policy(routing_policy_path)
    handwriting_pages = handwriting_pages or set()

    tables_folder = output_folder / "tables"
    assets_folder = output_folder / "assets"
    charts_folder = output_folder / "charts"
    page_text_folder = output_folder / "pages" / "docling-text"
    page_markdown_folder = output_folder / "pages" / "markdown"
    tesseract_folder = output_folder / "pages" / "tesseract"
    tesseract_page_folder = output_folder / "assets" / "tesseract-pages"
    chandra_page_folder = assets_folder / "chandra-pages"
    chandra_results_folder = output_folder / "chandra"

    for folder in (
        tables_folder,
        assets_folder,
        charts_folder,
        page_text_folder,
        page_markdown_folder,
        tesseract_folder,
        tesseract_page_folder,
        chandra_page_folder,
        chandra_results_folder,
    ):
        folder.mkdir(parents=True, exist_ok=True)

    inspection = read_json(inspection_path)
    document_is_scanned = bool(
        inspection.get("document_is_scanned_candidate")
    )

    converter = converter or create_docling_converter(
        languages, document_is_scanned, docling_timeout_seconds
    )

    start_time = time.perf_counter()
    conversion_arguments: dict[str, Any] = {}
    if page_range is not None:
        conversion_arguments["page_range"] = page_range
    conversion_result = converter.convert(pdf_path, **conversion_arguments)
    document = conversion_result.document
    docling_runtime = time.perf_counter() - start_time

    document_markdown = document.export_to_markdown()
    write_text_secure(output_folder / "document.md", document_markdown)
    serialized_document = document.export_to_dict()
    write_json(output_folder / "document.json", serialized_document)

    document_language_detection = detect_english_french_language(
        surrounding_language_text(document_markdown)
    )
    document_language = preferred_language(
        document_language_detection,
        document_language_detection,
    )

    # Collect text items by page so multi-page forms do not mix values from
    # different pages.
    page_text: dict[int, list[str]] = defaultdict(list)
    text_boxes_by_page: dict[int, list[dict[str, float]]] = defaultdict(list)
    formula_regions_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for item in document.texts:
        page_number = docling_item_page_number(item)
        text = str(getattr(item, "text", "") or "").strip()

        if page_number is not None and text:
            page_text[page_number].append(text)
        text_box = docling_item_bounding_box(item)
        if page_number is not None and text_box is not None:
            text_boxes_by_page[page_number].append(text_box)
        label = str(getattr(item, "label", "") or "").casefold()
        if page_number is not None and any(
            marker in label for marker in ("formula", "equation")
        ):
            formula_regions_by_page[page_number].append({
                "bounding_box": text_box,
                "label": str(getattr(item, "label", "") or "formula"),
            })

    # Some Docling releases expose formula items through iterate_items rather
    # than document.texts. Read both interfaces and deduplicate below.
    iterate_items = getattr(document, "iterate_items", None)
    if callable(iterate_items):
        try:
            for entry in iterate_items():
                item = entry[0] if isinstance(entry, tuple) else entry
                label = str(getattr(item, "label", "") or "").casefold()
                if not any(
                    marker in label for marker in ("formula", "equation")
                ):
                    continue
                page_number = docling_item_page_number(item)
                if page_number is not None:
                    candidate = {
                        "bounding_box": docling_item_bounding_box(item),
                        "label": str(
                            getattr(item, "label", "") or "formula"
                        ),
                    }
                    if candidate not in formula_regions_by_page[page_number]:
                        formula_regions_by_page[page_number].append(candidate)
        except (AttributeError, TypeError):
            # The document.texts route above remains authoritative for older
            # Docling iterator signatures.
            pass

    # Export every table to a separate CSV file.
    table_counters: dict[int, int] = defaultdict(int)
    tables_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for global_index, table in enumerate(document.tables, start=1):
        page_number = docling_item_page_number(table) or 1
        table_counters[page_number] += 1
        page_table_number = table_counters[page_number]
        csv_path = tables_folder / (
            f"page_{page_number:03d}_table_{page_table_number:02d}.csv"
        )
        dataframe = table.export_to_dataframe()
        replace_output_file(
            csv_path,
            lambda temporary_path: dataframe.to_csv(
                temporary_path, index=False
            ),
        )

        tables_by_page[page_number].append(
            {
                "global_table_number": global_index,
                "page_table_number": page_table_number,
                "csv_file": str(csv_path),
                "bounding_box": docling_item_bounding_box(table),
            }
        )

    table_recovery_tasks: list[dict[str, Any]] = []
    if table_recovery_mode == "shadow":
        from canonical_document import build_canonical_tables
        from table_recovery import build_shadow_tasks

        canonical_tables, _table_references = build_canonical_tables(
            serialized_document
        )
        table_recovery_tasks = build_shadow_tasks(
            canonical_tables,
            pdf_path,
            output_folder,
            inspection,
            languages,
            strategy=table_recovery_crop_strategy,
            margin_points=table_recovery_margin_points,
        )

    # Classify Docling pictures before creating crops. Explicitly excluded
    # logos and icons need neither durable assets nor Granite processing.
    # Unknown and unsupported content is retained conservatively.
    picture_counters: dict[int, int] = defaultdict(int)
    pictures_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    picture_tasks: list[dict[str, Any]] = []
    asset_records: list[dict[str, Any]] = []

    ordered_pictures = docling_pictures_in_reading_order(document)
    for global_index, (
        picture,
        reading_order_index,
        reading_order_verified,
    ) in enumerate(ordered_pictures, start=1):
        page_number = docling_item_page_number(picture) or 1
        picture_counters[page_number] += 1
        page_picture_number = picture_counters[page_number]
        image_path = assets_folder / (
            f"page_{page_number:03d}_picture_{page_picture_number:02d}.png"
        )

        classification = picture_classification(picture)
        task_type = classification.get("granite_task_type")
        should_save_crop = task_type or not classification.get("is_excluded")
        image_saved = False
        image_error = None
        image_dimensions: list[int] | None = None

        if should_save_crop:
            try:
                image = picture.get_image(document)

                if image is not None:
                    image_dimensions = [int(image.width), int(image.height)]
                    replace_output_file(image_path, image.save)
                    image_saved = True
            except Exception as error:
                # A failed informative crop remains recorded so finalization
                # can preserve its placeholder instead of losing content.
                image_error = str(error)

        picture_record: dict[str, Any] = {
            "global_picture_number": global_index,
            "page_picture_number": page_picture_number,
            "anchor_id": picture_anchor_identifier(
                page_number, page_picture_number
            ),
            "anchor_status": "pending",
            "docling_self_ref": docling_item_self_ref(picture),
            "reading_order_index": reading_order_index,
            "reading_order_verified": reading_order_verified,
            "image_file": str(image_path) if image_saved else None,
            "image_error": image_error,
            "classification": classification,
            "bounding_box": docling_item_bounding_box(picture),
        }

        if task_type and not image_saved and not image_error:
            image_error = "picture_crop_unavailable"
            picture_record["image_error"] = image_error

        if image_saved:
            asset_records.append({
                "relative_path": image_path.relative_to(output_folder).as_posix(),
                "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                "dimensions": image_dimensions,
                "page_number": page_number,
                "picture_number": page_picture_number,
                "classification": classification.get("top_class"),
                "classification_confidence": classification.get("top_confidence"),
                "bounding_box": picture_record["bounding_box"],
                "crop_scale": 2.0,
                "routed_model": None,
                "prompt_version": None,
                "result_status": "routing_pending" if task_type else "retained",
            })

        pictures_by_page[page_number].append(picture_record)

    inspection_pages = {
        int(page["page_number"]): page
        for page in inspection.get("pages", [])
    }
    widgets_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for widget in inspection.get("widgets", []):
        widgets_by_page[int(widget["page_number"])].append(widget)

    pages: list[dict[str, Any]] = []
    routing_decisions: list[dict[str, Any]] = []
    chandra_tasks: list[dict[str, Any]] = []
    chandra_tasks.extend(table_recovery_tasks)
    page_markdown_parts: list[str] = []

    if page_range is None:
        processed_page_numbers = list(range(1, document.num_pages() + 1))
    else:
        processed_page_numbers = [page_range[0]]
        if page_range[0] != page_range[1]:
            raise ValueError("Checkpoint extraction accepts one-page ranges only")
        available_pages = {int(value) for value in document.pages}
        if page_range[0] not in available_pages:
            raise RuntimeError(
                "Docling did not preserve the requested source page number: "
                f"requested={page_range[0]} available={sorted(available_pages)}"
            )

    for page_number in processed_page_numbers:
        inspection_page = inspection_pages.get(page_number, {})
        is_scanned = bool(
            inspection_page.get("is_scanned_candidate", False)
        )
        widgets = widgets_by_page.get(page_number, [])
        tables = tables_by_page.get(page_number, [])
        pictures = pictures_by_page.get(page_number, [])
        text = "\n".join(page_text.get(page_number, []))
        page_language_detection = detect_english_french_language(
            surrounding_language_text(text)
        )
        page_language = preferred_language(
            page_language_detection,
            document_language,
        )

        for picture in pictures:
            picture["output_language"] = page_language["language"]
            picture["language_detection"] = page_language

        form_analysis = analyze_form_structure(
            page_text=text,
            widget_count=len(widgets),
        )
        is_form_candidate = bool(
            form_analysis["is_form_candidate"]
        )
        routes = [
            "docling_ocr_text" if is_scanned else "docling_native_text"
        ]

        page_text_path = page_text_folder / f"page_{page_number:03d}.txt"
        write_text_secure(page_text_path, text)
        page_markdown_path = page_markdown_folder / f"page_{page_number:03d}.md"
        structured_page, page_markdown_method = export_docling_page_markdown(
            document, page_number, text
        )
        structured_page, picture_anchor_metadata = anchor_page_picture_markdown(
            structured_page,
            pictures,
        )
        page_markdown = (
            f"<!-- page-boundary:start:{page_number} -->\n"
            f"{structured_page.strip()}\n"
            f"<!-- page-boundary:end:{page_number} -->\n"
        )
        write_text_secure(page_markdown_path, page_markdown)
        page_markdown_parts.append(page_markdown)

        native_text_path = inspection_page.get("native_text_file")
        native_text = (
            read_optional_text(Path(native_text_path))
            if native_text_path
            else ""
        )
        page_width = float(inspection_page.get("width", 0.0) or 0.0)
        page_height = float(inspection_page.get("height", 0.0) or 0.0)
        text_boxes = text_boxes_by_page.get(page_number, [])
        picture_boxes = [
            picture["bounding_box"]
            for picture in pictures
            if isinstance(picture.get("bounding_box"), dict)
        ]
        table_boxes = [
            table["bounding_box"]
            for table in tables
            if isinstance(table.get("bounding_box"), dict)
        ]
        widget_boxes = [
            {
                "left": float(widget["bbox"][0]),
                "top": float(widget["bbox"][1]),
                "right": float(widget["bbox"][2]),
                "bottom": float(widget["bbox"][3]),
            }
            for widget in widgets
            if isinstance(widget.get("bbox"), list)
            and len(widget["bbox"]) == 4
        ]
        text_coverage = clipped_box_coverage(
            text_boxes, page_width, page_height
        )
        picture_coverage = clipped_box_coverage(
            picture_boxes, page_width, page_height
        )
        table_coverage = clipped_box_coverage(
            table_boxes, page_width, page_height
        )
        form_boxes = [*widget_boxes, *(text_boxes if is_form_candidate else [])]
        form_coverage = clipped_box_coverage(
            form_boxes, page_width, page_height
        )
        is_blank = (
            not text.strip()
            and not (native_text or "").strip()
            and not pictures
            and not tables
            and not widgets
            and int(inspection_page.get("image_count", 0) or 0) == 0
        )
        is_photo_only = bool(pictures) and all(
            picture.get("classification", {}).get("is_photograph")
            for picture in pictures
        ) and not text.strip() and not tables and not widgets
        formula_evidence = combine_formula_evidence(
            inspection_page.get("formula_evidence"),
            formula_regions_by_page.get(page_number, []),
        )
        page_class, class_reasons = classify_page(
            native_text=native_text or "",
            is_scan_candidate=is_scanned,
            is_blank=is_blank,
            is_photograph_only=is_photo_only,
            has_formula=bool(formula_evidence["is_formula_page"]),
            is_flattened_form=is_scanned and is_form_candidate and not widgets,
            manual_handwriting=page_number in handwriting_pages,
            raster_coverage=float(
                inspection_page.get("raster_coverage", 0.0) or 0.0
            ),
        )
        tesseract_quality: dict[str, Any] = {}
        image_quality: dict[str, Any] = {}
        tesseract_probe: dict[str, Any] = {"status": "not_required"}
        if page_class in {"printed_scan", "degraded_text_layer"}:
            probe_image_path = (
                tesseract_page_folder / f"page_{page_number:03d}.png"
            )
            try:
                render_metadata = render_pdf_page_at_dpi(
                    pdf_path, page_number, probe_image_path, 300
                )
                image_quality = compute_image_quality(
                    probe_image_path, effective_source_dpi=300.0
                )
                tesseract_quality, invocation = run_tesseract_tsv_probe(
                    probe_image_path,
                    languages,
                    tesseract_folder,
                    page_number,
                )
                tesseract_probe = {
                    "status": (
                        "success"
                        if tesseract_quality.get("execution_succeeded")
                        else "failed"
                    ),
                    "image_file": str(probe_image_path),
                    "render": render_metadata,
                    "invocation": invocation,
                }
            except Exception as error:
                tesseract_quality = failed_tesseract_features(
                    f"{type(error).__name__}: {error}"
                )
                tesseract_probe = {
                    "status": "failed",
                    "error": tesseract_quality["error"],
                }
        features = compute_quality_features(
            text,
            native_text or "",
            tesseract_quality=tesseract_quality,
            image_quality=image_quality,
            docling_uses_tesseract=True,
            page_width=page_width,
            page_height=page_height,
            rotation=int(inspection_page.get("rotation", 0) or 0),
            image_count=int(inspection_page.get("image_count", 0) or 0),
            picture_coverage=picture_coverage,
            table_coverage=table_coverage,
            form_coverage=form_coverage,
            form_candidate=is_form_candidate,
            text_like_coverage=text_coverage,
            docling_text_region_count=len(text_boxes),
            page_sized_chart_like_candidate=any(
                picture.get("classification", {}).get("is_chart")
                and clipped_box_coverage(
                    [picture["bounding_box"]]
                    if isinstance(picture.get("bounding_box"), dict) else [],
                    page_width,
                    page_height,
                ) >= float(routing_policy["picture_routing"]["page_sized_crop_coverage"])
                for picture in pictures
            ),
        )
        quality_config, quality_policy = load_config()
        page_quality = clean_page(
            text,
            quality_config,
            page_number=page_number,
            ocr_confidence=tesseract_quality or None,
        )
        quality_retry = quality_policy["quality_retry"]
        quality_failure = bool(
            is_scanned
            and page_quality.page_failures
            and quality_retry["enabled"]
            and int(quality_retry["max_attempts"]) > 0
        )
        decision = route_page(
            features,
            mode=chandra_routing_mode,
            page_class=page_class,
            policy=routing_policy,
            is_scan_candidate=is_scanned,
            is_blank=is_blank,
            is_photograph_only=is_photo_only,
            is_flattened_form=is_scanned and is_form_candidate and not widgets,
            has_interactive_widgets=bool(widgets),
            has_formula=bool(formula_evidence["is_formula_page"]),
            manual_handwriting=page_number in handwriting_pages,
            manual_force=page_number in force_chandra_pages,
            # Page escalation is based on the independent Tesseract probe.
            # A weak Docling page alone must not override acceptable CPU OCR.
            extraction_failed=False,
            extraction_partial=quality_failure,
        )
        decision["reasons"] = list(dict.fromkeys([
            *class_reasons,
            *(
                ["scanned_or_flattened_form"]
                if is_scanned and is_form_candidate and not widgets
                else []
            ),
            *decision["reasons"],
            *(["TEXT_QUALITY_OCR_FAILURE"] if quality_failure else []),
        ]))
        decision["text_quality"] = page_quality.metadata()
        decision["page_number"] = page_number
        routing_decisions.append(decision)

        for picture in pictures:
            picture_route = picture_routing_decision(
                picture,
                decision,
                routing_policy,
                page_width=page_width,
                page_height=page_height,
                page_class=page_class,
                form_candidate=is_form_candidate,
                table_boxes=table_boxes,
            )
            picture.update({
                key: value for key, value in picture_route.items()
                if key != "task_type"
            })
            page_picture_number = int(picture["page_picture_number"])
            picture_asset = next((
                asset for asset in asset_records
                if asset.get("page_number") == page_number
                and asset.get("picture_number") == page_picture_number
            ), None)
            if picture_asset is not None:
                picture_asset.update({
                    "crop_to_page_coverage": picture_route["crop_to_page_coverage"],
                    "granite_candidate": picture_route["granite_candidate"],
                    "granite_eligible": picture_route["granite_eligible"],
                    "granite_suppression_reasons": picture_route[
                        "granite_suppression_reasons"
                    ],
                    "predicted_classes": picture.get(
                        "classification", {}
                    ).get("predicted_classes", []),
                    "page_ocr_route": picture_route["page_ocr_route"],
                    "result_status": (
                        "pending" if picture_route["granite_eligible"]
                        else "suppressed" if picture_route["granite_candidate"]
                        else "retained"
                    ),
                })
            task_type = picture_route["task_type"]
            if not task_type:
                continue
            granite_output_folder = charts_folder / (
                f"page_{page_number:03d}_{task_type}_{page_picture_number:02d}"
            )
            picture["granite_output_folder"] = str(granite_output_folder)
            picture["granite_task_type"] = task_type
            picture_tasks.append({
                "schema_version": PICTURE_TASK_SCHEMA_VERSION,
                "task_type": task_type,
                "source_run_folder": str(output_folder),
                "page_number": page_number,
                "picture_number": page_picture_number,
                "anchor_id": picture["anchor_id"],
                "classification": picture["classification"]["top_class"],
                "classification_confidence": picture["classification"]["top_confidence"],
                "image": picture["image_file"],
                "output_folder": str(granite_output_folder),
                "expected_output_language": "unknown",
                "language_detection": {
                    "language": "unknown",
                    "confidence": 0.0,
                    "source": "pending_page_language",
                },
                "model_id": GRANITE_MODEL_ID,
                "prompt_version": GRANITE_PROMPT_VERSION,
            })
            if picture_asset is not None:
                picture_asset.update({
                    "routed_model": "granite",
                    "prompt_version": GRANITE_PROMPT_VERSION,
                })

        page_merge_status = "pending" if decision["submit"] else "not_required"
        source_reconciliation: dict[str, Any] | None = None
        selected_source_text = (
            str(tesseract_quality.get("text") or "")
            if decision["selected_text_source"] == "tesseract"
            else str(native_text or "")
            if decision["selected_text_source"] == "native"
            else ""
        )
        if selected_source_text.strip() and pictures:
            # Plain native or Tesseract text has no picture identity. Keep the
            # structured Docling page so its verified anchors are not lost.
            source_reconciliation = {
                "status": "docling_structure_preserved",
                "method": "picture_anchor_guard",
                "preserved_picture_count": len(pictures),
                "requested_text_source": decision["selected_text_source"],
            }
            decision["selected_text_source"] = "docling_structure_preserved"
            page_merge_status = "docling_structure_preserved"
        elif selected_source_text.strip():
            temporary_page = {
                "docling_markdown_file": str(page_markdown_path),
                "tables": tables,
                "pictures": pictures,
                "picture_anchors": picture_anchor_metadata,
                "routing_provenance": {
                    "page_width": page_width,
                    "page_height": page_height,
                },
            }
            selected_text, source_reconciliation = reconcile_chandra_page_blocks(
                temporary_page,
                {
                    "parsed_markdown": selected_source_text,
                    "layout_blocks": [],
                },
            )
            page_markdown = (
                f"<!-- page-boundary:start:{page_number} -->\n"
                f"{selected_text.strip()}\n"
                f"<!-- page-boundary:end:{page_number} -->\n"
            )
            write_text_secure(page_markdown_path, page_markdown)
            page_markdown_parts[-1] = page_markdown
            page_merge_status = source_reconciliation["status"]

        if decision["submit"]:
            if page_markdown_method != "docling_page_markdown":
                raise RuntimeError(
                    "Enabled Chandra routing requires a Docling version with "
                    "page-scoped Markdown export"
                )
            docling_page = document.pages.get(page_number)
            page_image_path = chandra_page_folder / f"page_{page_number:03d}.png"
            page_image = getattr(
                getattr(docling_page, "image", None), "pil_image", None
            )
            if page_image is None:
                raise RuntimeError(
                    f"Docling page image is unavailable for page {page_number}"
                )
            render_scale = 200.0 / 144.0
            resized_page_image = page_image.resize(
                (
                    round(page_image.width * render_scale),
                    round(page_image.height * render_scale),
                )
            )
            replace_output_file(page_image_path, resized_page_image.save)
            chandra_tasks.append({
                "schema_version": CHANDRA_TASK_SCHEMA_VERSION,
                "task_type": "chandra_ocr",
                "source_run_folder": str(output_folder),
                "source_pdf": str(output_folder / "source.pdf"),
                "page_number": page_number,
                "image": str(page_image_path),
                "output_folder": str(
                    chandra_results_folder / f"page_{page_number:03d}"
                ),
                "prompt_name": "ocr_layout",
                "prompt_version": "chandra-packaged-ocr-layout-1",
                "model_id": CHANDRA_MODEL_ID,
                "dpi": 200,
                "max_tokens": 12_384,
                "temperature": 0,
                "top_p": 0.1,
                "priority": decision["priority"],
                "route_class": page_class,
                "expected_language": page_language["language"],
                "formula_region_hints": formula_evidence["regions"],
                "routing_reasons": decision["reasons"],
                "system_prompt": chandra_system_prompt(
                    page_class, decision["reasons"]
                ),
            })
            asset_records.append({
                "relative_path": page_image_path.relative_to(
                    output_folder
                ).as_posix(),
                "sha256": hashlib.sha256(
                    page_image_path.read_bytes()
                ).hexdigest(),
                "dimensions": [
                    resized_page_image.width,
                    resized_page_image.height,
                ],
                "page_number": page_number,
                "picture_number": None,
                "classification": "page_render",
                "classification_confidence": None,
                "bounding_box": None,
                "crop_scale": 200.0 / 72.0,
                "routed_model": "chandra",
                "prompt_version": "chandra-packaged-ocr-layout-1",
                "result_status": "pending",
            })
            routes.append("chandra_pending")

        if widgets:
            routes.append("pymupdf_native_widgets")

        if is_form_candidate and not widgets:
            routes.append("docling_ocr_form_candidate")

        if tables:
            routes.append(
                "docling_tableformer_ocr"
                if is_scanned
                else "docling_tableformer"
            )

        if any(
            picture.get("granite_task_type") == "chart"
            for picture in pictures
        ):
            routes.append("granite_chart_pending")

        if any(
            picture.get("granite_task_type") == "photograph"
            for picture in pictures
        ):
            routes.append("granite_photograph_pending")

        if any(
            picture.get("granite_task_type") == "map"
            for picture in pictures
        ):
            routes.append("granite_map_pending")

        if any(informative_picture_crop_failed(picture) for picture in pictures):
            routes.append("granite_picture_crop_failed")

        pages.append(
            {
                "page_number": page_number,
                "page_class": page_class,
                "selected_text_source": decision["selected_text_source"],
                "tesseract_quality": tesseract_quality,
                "image_quality": image_quality,
                "tesseract_probe": tesseract_probe,
                "routing_policy_version": routing_policy["policy_version"],
                "route_reason_codes": decision["reasons"],
                "formula_regions": formula_evidence["regions"],
                "formula_evidence": formula_evidence,
                "merge_status": page_merge_status,
                "selected_source_block_reconciliation": source_reconciliation,
                "is_scanned_candidate": is_scanned,
                "native_text_characters": inspection_page.get(
                    "native_text_characters", 0
                ),
                "docling_text_file": str(page_text_path),
                "docling_markdown_file": str(page_markdown_path),
                "docling_markdown_method": page_markdown_method,
                "detected_language": page_language,
                "widget_count": len(widgets),
                "widgets": widgets,
                "form_candidate": is_form_candidate,
                "form_analysis": form_analysis,
                "routing_provenance": {
                    "page_width": page_width,
                    "page_height": page_height,
                    "text_boxes": text_boxes,
                    "picture_boxes": picture_boxes,
                    "table_boxes": table_boxes,
                    "form_boxes": form_boxes,
                    "text_coverage": text_coverage,
                    "picture_coverage": picture_coverage,
                    "table_coverage": table_coverage,
                    "form_coverage": form_coverage,
                },
                "tables": tables,
                "pictures": pictures,
                "picture_anchors": picture_anchor_metadata,
                "routes": routes,
                "chandra_routing": decision,
            }
        )

    reliable_document_parts: list[str] = []
    for page in pages:
        source = page.get("selected_text_source")
        if source == "native":
            source_path = inspection_pages.get(
                int(page["page_number"]), {}
            ).get("native_text_file")
        elif source == "tesseract":
            source_path = page.get("tesseract_quality", {}).get("raw_text_file")
        else:
            source_path = page.get("docling_text_file")
        source_text = (
            read_optional_text(Path(str(source_path))) if source_path else ""
        ) or ""
        if source_text.strip():
            reliable_document_parts.append(source_text)
        page_detection = detect_english_french_language(
            surrounding_language_text(source_text)
        )
        page["local_language_detection"] = page_detection

    aggregate_detection = detect_english_french_language(
        surrounding_language_text("\n".join(reliable_document_parts))
    )
    document_language = preferred_language(
        aggregate_detection, aggregate_detection
    )
    document_language["source"] = "selected_page_text_aggregate"
    for page in pages:
        page_language = preferred_language(
            page["local_language_detection"], document_language
        )
        page["detected_language"] = page_language
        for picture in page.get("pictures", []):
            picture["output_language"] = page_language["language"]
            picture["language_detection"] = page_language

    page_language_by_number = {
        int(page["page_number"]): page["detected_language"]
        for page in pages
    }

    apply_final_task_languages(
        chandra_tasks,
        picture_tasks,
        page_language_by_number,
        document_language,
    )

    manifest = {
        "schema_version": "routing-manifest-2.2",
        "pipeline_version": PIPELINE_VERSION,
        "source_pdf": str(pdf_path),
        "output_folder": str(output_folder),
        "document_language": document_language,
        "document_is_scanned_candidate": document_is_scanned,
        "inspection_runtime_seconds": inspection.get(
            "inspection_runtime_seconds", 0.0
        ),
        "docling_runtime_seconds": round(docling_runtime, 4),
        "page_count": len(processed_page_numbers),
        "source_page_numbers": processed_page_numbers,
        "table_count": len(document.tables),
        "picture_count": len(ordered_pictures),
        "chart_task_count": sum(
            task["task_type"] == "chart" for task in picture_tasks
        ),
        "photograph_task_count": sum(
            task["task_type"] == "photograph" for task in picture_tasks
        ),
        "map_task_count": sum(
            task["task_type"] == "map" for task in picture_tasks
        ),
        "informative_picture_task_count": len(picture_tasks),
        "picture_crop_failure_count": sum(
            informative_picture_crop_failed(picture)
            for pictures in pictures_by_page.values()
            for picture in pictures
        ),
        "widget_count": len(inspection.get("widgets", [])),
        "chandra_routing_mode": chandra_routing_mode,
        "chandra_routing_policy_version": routing_policy["policy_version"],
        "routing_policy": routing_policy,
        "chandra_selected_page_count": sum(item["selected"] for item in routing_decisions),
        "chandra_task_count": sum(
            task.get("task_type") == "chandra_ocr" for task in chandra_tasks
        ),
        "pages": pages,
    }
    if table_recovery_mode == "shadow":
        manifest.update({
            "table_recovery_mode": "shadow",
            "table_recovery_task_count": len(table_recovery_tasks),
            "table_recovery_crop_strategy": table_recovery_crop_strategy,
            "table_recovery_margin_points": table_recovery_margin_points,
        })
    if (output_folder / "source.pdf").is_file():
        manifest["source_pdf_copy"] = "source.pdf"

    write_json(output_folder / "routing_manifest.json", manifest)
    write_text_secure(
        output_folder / "document_pages.md",
        "\n".join(page_markdown_parts).strip() + "\n",
    )
    write_text_secure(
        output_folder / "routing_decisions.jsonl",
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in routing_decisions),
    )
    write_text_secure(
        output_folder / "chandra_tasks.jsonl",
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in chandra_tasks),
    )
    write_json(assets_folder / "manifest.json", {
        "schema_version": "asset-manifest-1.0",
        "pipeline_version": PIPELINE_VERSION,
        "assets": asset_records,
    })

    picture_tasks_path = output_folder / "picture_tasks.jsonl"

    write_text_secure(
        picture_tasks_path,
        "".join(
            json.dumps(task, ensure_ascii=False) + "\n"
            for task in picture_tasks
        ),
    )

    # Keep the established chart-only task file for older workers and tools.
    chart_tasks_path = output_folder / "chart_tasks.jsonl"

    write_text_secure(
        chart_tasks_path,
        "".join(
            json.dumps(task, ensure_ascii=False) + "\n"
            for task in picture_tasks
            if task["task_type"] == "chart"
        ),
    )

    print("Docling extraction completed.")
    print(f"Pages: {len(processed_page_numbers)}")
    print(f"Tables: {len(document.tables)}")
    print(f"Pictures: {len(document.pictures)}")
    print(
        "Informative pictures queued for Granite: "
        f"{len(picture_tasks)}"
    )
    print(f"Chandra routing mode: {chandra_routing_mode}")
    print(f"Chandra pages selected: {sum(item['selected'] for item in routing_decisions)}")
    print(
        "Chandra page tasks queued: "
        f"{sum(task.get('task_type') == 'chandra_ocr' for task in chandra_tasks)}"
    )
    if table_recovery_mode == "shadow":
        print(f"Chandra table shadow tasks queued: {len(table_recovery_tasks)}")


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


def normalized_output_language(value: Any) -> str:
    """Return en, fr, or an explicit unknown language."""

    language = str(value or "").strip().lower()
    return language if language in {"en", "fr", "unknown"} else "unknown"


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


def run_extraction(args: argparse.Namespace) -> None:
    """Run Docling first, then structure any detected forms."""

    pdf_path = args.pdf.expanduser().resolve()
    output_folder = validate_output_tree(
        args.output_folder, args.trusted_output_root
    )
    inspection_path = args.inspection_json.expanduser().resolve()

    if args.page_checkpoint_root is None:
        run_docling_extraction(
            pdf_path=pdf_path,
            output_folder=output_folder,
            inspection_path=inspection_path,
            languages=args.languages,
            chandra_routing_mode=args.chandra_routing_mode,
            force_chandra_pages=set(args.force_chandra_pages),
            handwriting_pages=set(args.handwriting_pages),
            routing_policy_path=args.routing_policy,
            docling_timeout_seconds=args.docling_timeout_seconds,
            table_recovery_mode=args.table_recovery_mode,
            table_recovery_crop_strategy=args.table_recovery_crop_strategy,
            table_recovery_margin_points=args.table_recovery_margin_points,
        )
    else:
        run_checkpointed_docling_extraction(
            args=args,
            pdf_path=pdf_path,
            output_folder=output_folder,
            inspection_path=inspection_path,
        )
    run_form_processing(output_folder=output_folder)
    if args.gpu_queue_root is not None:
        from gpu_task_queue import GpuTaskQueue

        GpuTaskQueue.open(args.gpu_queue_root).close_producer(
            args.document_index,
            int(read_json(inspection_path)["page_count"]),
        )

    print(f"Output folder: {output_folder}")


def run_checkpointed_docling_extraction(
    args: argparse.Namespace,
    pdf_path: Path,
    output_folder: Path,
    inspection_path: Path,
) -> None:
    """Reuse valid pages and commit new one-page Docling generations."""

    table_recovery_mode = getattr(args, "table_recovery_mode", "off")
    table_recovery_crop_strategy = getattr(
        args, "table_recovery_crop_strategy", "expanded"
    )
    table_recovery_margin_points = getattr(
        args, "table_recovery_margin_points", 12.0
    )

    from importlib.metadata import PackageNotFoundError, version

    from page_checkpoints import (
        PageCheckpointStore,
        copy_page_artifacts,
        jsonl_objects,
        merge_page_generations,
        read_object,
        rewrite_paths,
    )

    queue_arguments = (
        args.gpu_queue_root,
        args.document_index,
        args.run_folder_list,
        args.producer_cluster,
        args.producer_job_id,
        args.producer_worker_id,
    )
    if any(value is not None for value in queue_arguments) and not all(
        value is not None for value in queue_arguments
    ):
        raise ValueError(
            "Streaming GPU publication requires queue root, document index, "
            "run-folder list, cluster, job ID, and worker ID"
        )
    gpu_queue = None
    producer = None
    if args.gpu_queue_root is not None:
        from gpu_task_queue import GpuTaskQueue

        gpu_queue = GpuTaskQueue.open(args.gpu_queue_root)
        producer = {
            "cluster": args.producer_cluster,
            "slurm_job_id": args.producer_job_id,
            "worker_id": args.producer_worker_id,
        }

    inspection = read_json(inspection_path)
    page_count = int(inspection.get("page_count", 0))
    if page_count < 1:
        raise ValueError("Inspection does not contain a positive page count")
    try:
        docling_version = version("docling")
    except PackageNotFoundError:
        docling_version = "unknown"
    routing_policy_sha256 = None
    if args.routing_policy is not None:
        routing_policy_sha256 = hashlib.sha256(
            args.routing_policy.expanduser().resolve(strict=True).read_bytes()
        ).hexdigest()
    configuration = {
        "pipeline_version": PIPELINE_VERSION,
        "docling_version": docling_version,
        "languages": list(args.languages),
        "images_scale": 2.0,
        "chandra_routing_mode": args.chandra_routing_mode,
        "force_chandra_pages": sorted(set(args.force_chandra_pages)),
        "handwriting_pages": sorted(set(args.handwriting_pages)),
        "routing_policy_sha256": routing_policy_sha256,
        "granite_prompt_version": GRANITE_PROMPT_VERSION,
        "chandra_prompt_version": "chandra-packaged-ocr-layout-1",
        "project_commit": os.environ.get("PROJECT_COMMIT", "unknown"),
    }
    if table_recovery_mode == "shadow":
        configuration.update({
            "table_recovery_mode": "shadow",
            "table_recovery_crop_strategy": table_recovery_crop_strategy,
            "table_recovery_margin_points": table_recovery_margin_points,
        })
    store = PageCheckpointStore(
        root=args.page_checkpoint_root,
        source_pdf=pdf_path,
        page_count=page_count,
        configuration=configuration,
        schema_version=args.page_checkpoint_schema_version,
    )
    page_generations: list[tuple[Path, dict[str, Any]]] = []
    reused_pages = 0
    converter = None
    for page_number in range(1, page_count + 1):
        reusable = store.reusable_generation(page_number)
        if reusable is not None:
            generation, record = reusable
            page_generations.append((generation, {**record, "reused": True}))
            reused_pages += 1
        else:
            def extract_page(page_output: Path, selected_page: int) -> None:
                nonlocal converter
                if converter is None:
                    converter = create_docling_converter(
                        args.languages,
                        bool(inspection.get("document_is_scanned_candidate")),
                        args.docling_timeout_seconds,
                    )
                run_docling_extraction(
                    pdf_path=pdf_path,
                    output_folder=page_output,
                    inspection_path=inspection_path,
                    languages=args.languages,
                    chandra_routing_mode=args.chandra_routing_mode,
                    force_chandra_pages=set(args.force_chandra_pages),
                    handwriting_pages=set(args.handwriting_pages),
                    routing_policy_path=args.routing_policy,
                    docling_timeout_seconds=args.docling_timeout_seconds,
                    page_range=(selected_page, selected_page),
                    converter=converter,
                    table_recovery_mode=table_recovery_mode,
                    table_recovery_crop_strategy=(
                        table_recovery_crop_strategy
                    ),
                    table_recovery_margin_points=(
                        table_recovery_margin_points
                    ),
                )

            generation, record = store.commit_page(
                page_number,
                extract_page,
            )
            page_generations.append((generation, {**record, "reused": False}))

        if gpu_queue is not None:
            copy_page_artifacts(generation, output_folder)
            page_tasks = [
                *jsonl_objects(generation / "picture_tasks.jsonl"),
                *jsonl_objects(generation / "chandra_tasks.jsonl"),
            ]
            page_tasks = rewrite_paths(page_tasks, generation, output_folder)
            page_manifest = rewrite_paths(
                read_object(generation / "routing_manifest.json"),
                generation,
                output_folder,
            )
            picture_provenance = {
                (
                    int(page["page_number"]),
                    int(picture.get("page_picture_number", 0)),
                ): picture
                for page in page_manifest.get("pages", [])
                for picture in page.get("pictures", [])
            }
            gpu_queue.publish_page(
                args.document_index,
                output_folder,
                args.run_folder_list,
                page_number,
                page_tasks,
                str(pdf_path),
                store.configuration.source_sha256,
                producer,
                picture_provenance,
            )

    merged_manifest = merge_page_generations(
        output_folder,
        page_generations,
        pdf_path,
        inspection,
    )
    reliable_document_parts: list[str] = []
    for page in merged_manifest.get("pages", []):
        source = page.get("selected_text_source")
        if source == "native":
            page_number = int(page["page_number"])
            source_path = next(
                (
                    item.get("native_text_file")
                    for item in inspection.get("pages", [])
                    if int(item.get("page_number", 0)) == page_number
                ),
                None,
            )
        elif source == "tesseract":
            source_path = page.get("tesseract_quality", {}).get("raw_text_file")
        else:
            source_path = page.get("docling_text_file")
        source_text = (
            read_optional_text(Path(str(source_path))) if source_path else ""
        ) or ""
        if source_text.strip():
            reliable_document_parts.append(source_text)
    aggregate_detection = detect_english_french_language(
        surrounding_language_text("\n".join(reliable_document_parts))
    )
    document_language = preferred_language(
        aggregate_detection, aggregate_detection
    )
    document_language["source"] = "selected_page_text_aggregate"
    merged_manifest["document_language"] = document_language
    write_json(output_folder / "routing_manifest.json", merged_manifest)
    write_json(output_folder / "page_checkpoint_summary.json", {
        "schema_version": args.page_checkpoint_schema_version,
        "checkpoint_root": str(store.root),
        "source_sha256": store.configuration.source_sha256,
        "configuration_sha256": store.configuration.configuration_sha256,
        "page_count": page_count,
        "pages_reused": reused_pages,
        "pages_reprocessed": page_count - reused_pages,
        "avoided_page_fraction": round(reused_pages / page_count, 6),
    })


# ---------------------------------------------------------------------------
# Stage 3: Granite informative-picture extraction
# ---------------------------------------------------------------------------


def run_granite_task(
    model: Any,
    processor: Any,
    image: Any,
    prompt: dict[str, Any],
    torch_module: Any,
) -> str:
    """Send one image and one Granite chart prompt to the model."""

    conversation = [
        {
            "role": "system",
            "content": [{"type": "text", "text": prompt["system"]}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt["user"]},
            ],
        }
    ]

    formatted_text = processor.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(
        text=[formatted_text],
        images=[image],
        return_tensors="pt",
        padding=True,
        do_pad=True,
    )
    inputs = {
        name: value.to(model.device) if hasattr(value, "to") else value
        for name, value in inputs.items()
    }
    prompt_length = inputs["input_ids"].shape[1]

    with torch_module.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=int(prompt["max_tokens"]),
            do_sample=False,
            use_cache=True,
        )

    generated = outputs[0, prompt_length:]
    result = processor.decode(
        generated,
        skip_special_tokens=True,
    ).strip()

    del inputs, outputs
    torch_module.cuda.empty_cache()
    return result


def process_granite_picture_task(
    task: dict[str, Any],
    tasks_path: Path,
    output_language_override: str,
    document_detection: dict[str, Any],
    model: Any,
    processor: Any,
    torch_module: Any,
    image_module: Any,
    model_id: str,
    model_path: str,
    model_load_allocation: float,
) -> dict[str, Any]:
    """Process one validated picture task and write its result files."""

    image_path = Path(task["image"])
    require_files(image_path)

    if image_path.stat().st_size > MAX_PICTURE_FILE_BYTES:
        raise ValueError(f"Picture exceeds byte limit: {image_path}")

    output_folder = Path(task["output_folder"])
    output_folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name != "nt":
        # SLURM clusters do not consistently preserve the submitter's umask.
        # Correct an existing run directory before downstream security checks.
        os.chmod(output_folder, 0o700)
    task_type = task["task_type"]
    output_language, language_source = chart_output_language(
        task,
        tasks_path,
        output_language_override,
        document_detection,
    )
    start_time = time.perf_counter()
    model_requests: list[dict[str, Any]] = []

    def timed_granite_request(prompt: dict[str, Any]) -> str:
        request_started = time.time()
        result = run_granite_task(
            model, processor, image, prompt, torch_module
        )
        request_ended = time.time()
        model_requests.append({
            "model_id": model_id,
            "request_started_epoch": request_started,
            "request_ended_epoch": request_ended,
            "latency_seconds": round(request_ended - request_started, 4),
            "http_outcome": "local_model_success",
            "task_type": task_type,
            "prompt_version": prompt.get("prompt_version"),
        })
        return result

    with image_module.open(image_path) as source_image:
        if str(source_image.format or "").upper() != "PNG":
            raise ValueError(f"Picture content is not PNG: {image_path}")

        width, height = source_image.size

        if width * height > MAX_PICTURE_PIXELS:
            raise ValueError(
                f"Picture exceeds pixel limit: {width}x{height}"
            )

        image = source_image.convert("RGB")

        if task_type == "chart":
            data_prompt, summary_prompt = chart_prompts(output_language)
            raw_chart_data = timed_granite_request(data_prompt)
            picture_summary = timed_granite_request(summary_prompt)
            chart_data = strip_markdown_code_fence(raw_chart_data) or ""
            chart_data = normalize_chart_csv(chart_data)
            chart_data = localize_generic_csv_headers(
                chart_data,
                output_language,
            )
        else:
            summary_prompt = (
                map_prompt(output_language)
                if task_type == "map"
                else photograph_prompt(output_language)
            )
            picture_summary = timed_granite_request(summary_prompt)
            picture_summary = normalize_granite_photo_description(
                picture_summary
            )
            chart_data = ""

        validate_photo_description(picture_summary)

        summary_attempts = [picture_summary]
        response_validation = response_language_validation(
            picture_summary, output_language
        )
        retry_outcome = "not_required"
        if response_validation["confident_mismatch"]:
            retry_prompt = stronger_language_prompt(
                summary_prompt,
                output_language,
            )
            picture_summary = timed_granite_request(retry_prompt)
            if task_type in {"photograph", "map"}:
                picture_summary = normalize_granite_photo_description(
                    picture_summary
                )
            validate_photo_description(picture_summary)
            summary_attempts.append(picture_summary)
            response_validation = response_language_validation(
                picture_summary, output_language
            )
            retry_outcome = (
                "language_corrected"
                if response_validation["publishable"]
                else "language_mismatch_accepted"
            )

    inference_seconds = time.perf_counter() - start_time

    if task_type == "chart":
        write_text_secure(output_folder / "chart_data.csv", chart_data + "\n")
        write_text_secure(output_folder / "chart_data.txt", chart_data + "\n")
        summary_filename = "chart_summary.txt"
    else:
        summary_filename = "picture_summary.txt"

    for attempt_number, raw_summary in enumerate(summary_attempts, start=1):
        write_text_secure(
            output_folder / f"raw_summary_attempt_{attempt_number}.txt",
            raw_summary.strip() + "\n",
        )
    published_summary = picture_summary.strip()
    if published_summary:
        write_text_secure(
            output_folder / summary_filename, published_summary + "\n"
        )
    metadata = {
        "schema_version": PICTURE_RESULT_SCHEMA_VERSION,
        "status": "success" if published_summary else "empty_summary",
        "model_id": model_id,
        "model_snapshot": model_path,
        "image": str(image_path),
        "page_number": task["page_number"],
        "picture_number": task["picture_number"],
        "task_type": task_type,
        "model_requests": model_requests,
        "classification": task["classification"],
        "classification_confidence": task.get("classification_confidence"),
        "expected_output_language": output_language,
        "output_language": output_language,
        "language_source": language_source,
        "language_detection": task.get("language_detection"),
        "response_language_validation": response_validation,
        "response_language_retry_outcome": retry_outcome,
        "published_language": (
            response_validation["detected_language"]
            if published_summary
            else "none"
        ),
        "gpu": torch_module.cuda.get_device_name(0),
        "dtype": "torch.float16",
        "model_load_allocation_seconds": round(
            model_load_allocation, 4
        ),
        "inference_seconds": round(inference_seconds, 4),
        "prompt_version": GRANITE_PROMPT_VERSION,
        "prompt_versions": sorted({
            str(prompt["prompt_version"])
            for prompt in (
                {"chart_csv": data_prompt, "chart_summary": summary_prompt}
                if task_type == "chart"
                else {task_type: summary_prompt}
            ).values()
        }),
        "prompts": (
            {"chart_csv": data_prompt, "chart_summary": summary_prompt}
            if task_type == "chart"
            else {task_type: summary_prompt}
        ),
    }
    write_json(output_folder / "granite_metadata.json", metadata)
    return metadata


def isolated_task_results(
    tasks: list[dict[str, Any]],
    processor: Any,
) -> Any:
    """Yield a result or task-local error without stopping later tasks."""

    for task in tasks:
        try:
            yield task, processor(task), None
        except Exception as error:
            yield task, None, error


def granite_service_request(
    endpoint: str,
    model_id: str,
    image_path: Path,
    prompt: dict[str, Any],
) -> str:
    """Send one grounded Granite request to an OpenAI-compatible service."""

    content, _ = granite_service_request_record(
        endpoint, model_id, image_path, prompt
    )
    return content


def granite_service_request_record(
    endpoint: str,
    model_id: str,
    image_path: Path,
    prompt: dict[str, Any],
    request_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return Granite content plus request-level vLLM telemetry."""

    preprocessing_started = time.perf_counter()
    image_bytes = image_path.read_bytes()
    image_data = base64.b64encode(image_bytes).decode("ascii")
    from PIL import Image
    with Image.open(image_path) as image:
        image_width, image_height = image.size
    preprocessing_seconds = time.perf_counter() - preprocessing_started
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": prompt["system"]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt["user"]},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_data}"
                        },
                    },
                ],
            },
        ],
        "temperature": 0,
        "max_tokens": prompt["max_tokens"],
    }
    payload_bytes = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if request_id:
        headers["X-Request-Id"] = request_id
    request = urllib.request.Request(
        endpoint,
        data=payload_bytes,
        headers=headers,
        method="POST",
    )
    # Cluster-local vLLM traffic must never use login-node HTTP proxies.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request_started = time.time()
    with opener.open(request, timeout=300) as response:
        http_status = getattr(response, "status", 200)
        result = json.loads(response.read().decode("utf-8"))
    request_ended = time.time()
    try:
        choice = result["choices"][0]
        content = str(choice["message"]["content"]).strip()
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Granite service response has no content") from error
    usage = result.get("usage", {})
    return content, {
        "model_id": model_id,
        "system_prompt": prompt["system"],
        "user_prompt": prompt["user"],
        "prompt_version": prompt.get("prompt_version"),
        "generation_settings": {
            "temperature": 0,
            "max_tokens": prompt["max_tokens"],
        },
        "request_started_epoch": request_started,
        "request_ended_epoch": request_ended,
        "request_id": request_id,
        "response_id": result.get("id"),
        "latency_seconds": round(request_ended - request_started, 4),
        "inference_seconds": round(request_ended - request_started, 4),
        "preprocessing_seconds": round(preprocessing_seconds, 4),
        "image_provenance": {
            "source_width": image_width,
            "source_height": image_height,
            "source_encoded_bytes": len(image_bytes),
            "source_decoded_pixels": image_width * image_height,
            "input_width": image_width,
            "input_height": image_height,
            "input_encoded_bytes": len(image_bytes),
            "input_decoded_pixels": image_width * image_height,
            "image_resized": False,
        },
        "http_outcome": int(http_status),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "payload_bytes": len(payload_bytes),
        "raw_response": result,
    }


def process_granite_endpoint_task(
    task: dict[str, Any],
    tasks_path: Path,
    output_language_override: str,
    document_detection: dict[str, Any],
    endpoint: str,
    model_id: str,
    output_folder: Path | None = None,
    request_id_prefix: str | None = None,
) -> dict[str, Any]:
    """Process one Granite endpoint task with the full language contract."""

    destination = output_folder or Path(task["output_folder"])
    destination.mkdir(parents=True, exist_ok=True)
    language, language_source = chart_output_language(
        task,
        tasks_path,
        output_language_override,
        document_detection,
    )
    started = time.perf_counter()
    model_requests: list[dict[str, Any]] = []
    output_warnings: list[dict[str, str]] = []
    validation_seconds = 0.0
    output_writing_seconds = 0.0

    summary_attempts: list[str] = []

    def attach_failure_provenance(error: BaseException) -> None:
        """Attach completed requests and raw summaries before queue cleanup."""

        setattr(error, "model_requests", list(model_requests))
        setattr(error, "raw_summary_attempts", list(summary_attempts))
        setattr(error, "task_telemetry", {
            "image_provenance": next((
                request.get("image_provenance")
                for request in model_requests
                if request.get("image_provenance")
            ), None),
            "preprocessing_seconds": round(sum(
                float(request.get("preprocessing_seconds", 0.0) or 0.0)
                for request in model_requests
            ), 4),
            "inference_seconds": round(sum(
                float(request.get("inference_seconds", 0.0) or 0.0)
                for request in model_requests
            ), 4),
            "validation_seconds": round(validation_seconds, 4),
            "output_writing_seconds": round(output_writing_seconds, 4),
            "model_requests": list(model_requests),
        })

    def postprocess(action: Any) -> Any:
        """Run response processing while preserving earlier model output."""

        try:
            return action()
        except Exception as error:
            attach_failure_provenance(error)
            raise

    def validate_output(action: Any) -> Any:
        """Measure deterministic response validation separately."""

        nonlocal validation_seconds
        validation_started = time.perf_counter()
        try:
            return postprocess(action)
        finally:
            validation_seconds += time.perf_counter() - validation_started

    def write_output(action: Any) -> Any:
        """Measure durable result writing separately from inference."""

        nonlocal output_writing_seconds
        writing_started = time.perf_counter()
        try:
            return postprocess(action)
        finally:
            output_writing_seconds += time.perf_counter() - writing_started

    def retain_raw_summary(raw_summary: str) -> None:
        """Persist model text before normalization or semantic validation."""

        summary_attempts.append(raw_summary)
        attempt_number = len(summary_attempts)
        write_output(lambda: write_text_secure(
            destination / f"raw_summary_attempt_{attempt_number}.txt",
            raw_summary.strip() + "\n",
        ))

    def request(prompt: dict[str, Any]) -> str:
        nonlocal validation_seconds
        request_started = time.time()
        previous_request_count = len(model_requests)
        request_id = (
            f"{request_id_prefix}-request-{previous_request_count + 1}"
            if request_id_prefix
            else None
        )
        try:
            request_arguments = (
                (endpoint, model_id, Path(task["image"]), prompt)
            )
            if request_id:
                content, request_record = granite_service_request_record(
                    *request_arguments, request_id=request_id
                )
            else:
                content, request_record = granite_service_request_record(
                    *request_arguments
                )
            model_requests.append(request_record)
            if request_record.get("finish_reason") == "length":
                expanded_prompt = {
                    **prompt,
                    "max_tokens": max(int(prompt["max_tokens"]) * 2, 1024),
                    "prompt_version": (
                        str(prompt.get("prompt_version") or "")
                        + "-length-retry"
                    ),
                }
                retry_request_id = (
                    f"{request_id_prefix}-request-{len(model_requests) + 1}"
                    if request_id_prefix
                    else None
                )
                retry_arguments = (
                    endpoint, model_id, Path(task["image"]), expanded_prompt
                )
                if retry_request_id:
                    content, request_record = granite_service_request_record(
                        *retry_arguments, request_id=retry_request_id
                    )
                else:
                    content, request_record = granite_service_request_record(
                        *retry_arguments
                    )
                model_requests.append(request_record)
            finish_reason = str(request_record.get("finish_reason") or "unknown")
            validation_started = time.perf_counter()
            try:
                if finish_reason == "length":
                    # The expanded request already used the larger token bound.
                    # Retain readable output with explicit uncertainty.
                    validate_service_generation(
                        content, request_record, allow_truncated=True
                    )
                    output_warnings.append({
                        "code": "truncated_generation_accepted",
                        "detail": f"finish_reason={finish_reason}",
                    })
                else:
                    validate_service_generation(content, request_record)
            finally:
                validation_seconds += time.perf_counter() - validation_started
            return content
        except Exception as error:
            error_text = f"{type(error).__name__}: {error}"
            if len(model_requests) == previous_request_count:
                model_requests.append({
                    "model_id": model_id,
                    "prompt_version": prompt.get("prompt_version"),
                    "request_started_epoch": request_started,
                    "request_ended_epoch": time.time(),
                    "request_id": request_id,
                    "http_outcome": "failure",
                    "error": error_text,
                })
            else:
                model_requests[-1]["validation_error"] = error_text
            attach_failure_provenance(error)
            raise

    if task["task_type"] == "chart":
        csv_prompt, summary_prompt = chart_prompts(language)
        raw_chart_data = request(csv_prompt)
        chart_data = ""
        try:
            chart_data = validate_output(
                lambda: localize_generic_csv_headers(
                    normalize_chart_csv(
                        strip_markdown_code_fence(raw_chart_data) or ""
                    ),
                    language,
                )
            )
        except ValueError as error:
            output_warnings.append({
                "code": "chart_csv_rejected",
                "detail": str(error),
            })
            write_output(lambda: write_text_secure(
                destination / "raw_chart_data.txt",
                raw_chart_data.strip() + "\n",
            ))
        summary = request(summary_prompt)
        retain_raw_summary(summary)
        if chart_data:
            write_output(
                lambda: write_text_secure(
                    destination / "chart_data.csv", chart_data + "\n"
                )
            )
            write_output(
                lambda: write_text_secure(
                    destination / "chart_data.txt", chart_data + "\n"
                )
            )
        summary_name = "chart_summary.txt"
        prompts = {"chart_csv": csv_prompt, "chart_summary": summary_prompt}
    else:
        summary_prompt = (
            map_prompt(language)
            if task["task_type"] == "map"
            else photograph_prompt(language)
        )
        raw_summary = request(summary_prompt)
        retain_raw_summary(raw_summary)
        summary = validate_output(
            lambda: normalize_granite_photo_description(raw_summary)
        )
        validate_output(lambda: validate_photo_description(summary))
        summary_name = "picture_summary.txt"
        prompts = {task["task_type"]: summary_prompt}

    response_validation = validate_output(
        lambda: response_language_validation(summary, language)
    )
    retry_outcome = "not_required"
    if response_validation["confident_mismatch"]:
        retry_prompt = stronger_language_prompt(summary_prompt, language)
        raw_summary = request(retry_prompt)
        retain_raw_summary(raw_summary)
        summary = raw_summary
        if task["task_type"] in {"photograph", "map"}:
            summary = validate_output(
                lambda: normalize_granite_photo_description(raw_summary)
            )
            validate_output(lambda: validate_photo_description(summary))
        response_validation = validate_output(
            lambda: response_language_validation(summary, language)
        )
        retry_outcome = (
            "language_corrected"
            if response_validation["publishable"]
            else "language_mismatch_accepted"
        )

    published_summary = summary.strip()
    if published_summary:
        write_output(
            lambda: write_text_secure(
                destination / summary_name, published_summary + "\n"
            )
        )
    return {
        "schema_version": PICTURE_RESULT_SCHEMA_VERSION,
        "status": "success" if published_summary else "empty_summary",
        "model_id": model_id,
        "image": str(task["image"]),
        "task_type": task["task_type"],
        "page_number": task["page_number"],
        "picture_number": task["picture_number"],
        "classification": task["classification"],
        "classification_confidence": task.get("classification_confidence"),
        "expected_output_language": language,
        "output_language": language,
        "language_source": language_source,
        "language_detection": task.get("language_detection"),
        "response_language_validation": response_validation,
        "response_language_retry_outcome": retry_outcome,
        "published_language": (
            response_validation["detected_language"]
            if published_summary else "none"
        ),
        "model_requests": model_requests,
        "output_quality": "partial" if output_warnings else "complete",
        "output_warnings": output_warnings,
        "prompt_version": GRANITE_PROMPT_VERSION,
        "prompt_versions": sorted({
            str(prompt["prompt_version"])
            for prompt in prompts.values()
        }),
        "prompts": prompts,
        "generation_settings": {"temperature": 0},
        "image_provenance": next((
            request.get("image_provenance")
            for request in model_requests
            if request.get("image_provenance")
        ), None),
        "preprocessing_seconds": round(sum(
            float(request.get("preprocessing_seconds", 0.0) or 0.0)
            for request in model_requests
        ), 4),
        "inference_seconds": round(sum(
            float(request.get("inference_seconds", 0.0) or 0.0)
            for request in model_requests
        ), 4),
        "validation_seconds": round(validation_seconds, 4),
        "output_writing_seconds": round(output_writing_seconds, 4),
        "runtime_seconds": round(time.perf_counter() - started, 4),
    }


def run_granite_service(args: argparse.Namespace) -> None:
    """Process a trusted task shard without loading another model replica."""

    tasks_path = args.tasks_jsonl.expanduser().resolve(strict=True)
    trusted_root = args.trusted_output_root.expanduser().resolve(strict=True)
    run_folder = validate_output_tree(tasks_path.parent, trusted_root)
    document_detection = saved_document_language(run_folder)

    for line_number, line in enumerate(
        tasks_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            task = validate_granite_task(json.loads(line), {run_folder})
            output_folder = Path(task["output_folder"])
            metadata = process_granite_endpoint_task(
                task,
                tasks_path,
                "auto",
                document_detection,
                args.endpoint,
                args.model_id,
            )
            write_json(output_folder / "granite_metadata.json", metadata)
        except Exception as error:
            raise RuntimeError(
                f"Granite service task failed at line {line_number}: {error}"
            ) from error


def validate_cuda_architecture(torch_module: Any) -> str:
    """Verify that PyTorch supports the GPU allocated to this process."""

    if not torch_module.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    capability = torch_module.cuda.get_device_capability(0)

    if (
        not isinstance(capability, (tuple, list))
        or len(capability) != 2
    ):
        raise RuntimeError(f"Invalid CUDA device capability: {capability!r}")

    required_architecture = f"sm_{int(capability[0])}{int(capability[1])}"
    supported_architectures = set(torch_module.cuda.get_arch_list())

    if required_architecture not in supported_architectures:
        gpu_name = torch_module.cuda.get_device_name(0)
        supported = ", ".join(sorted(supported_architectures)) or "none"
        raise RuntimeError(
            f"This PyTorch build does not support the allocated GPU {gpu_name} "
            f"({required_architecture}). Supported architectures: {supported}."
        )

    return required_architecture


def load_granite_model(model_id: str) -> dict[str, Any]:
    """Load one reusable Granite runtime for a chart process or queue worker."""

    # Lazy imports keep CPU-only commands independent of GPU packages. Shared
    # queue workers call this function once and reuse the returned model.
    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cuda_architecture = validate_cuda_architecture(torch)

    cache_dir = os.environ.get("HF_HUB_CACHE")

    if not cache_dir:
        raise RuntimeError(
            "HF_HUB_CACHE is not set. "
            "Run: source $HOME/shared_cache_env.sh"
        )

    model_path = snapshot_download(
        repo_id=model_id,
        cache_dir=cache_dir,
        local_files_only=True,
    )
    load_start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(
        model_path,
        local_files_only=True,
    )
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.float16,
        device_map="auto",
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).eval()
    model_load_seconds = time.perf_counter() - load_start
    Image.MAX_IMAGE_PIXELS = MAX_PICTURE_PIXELS
    return {
        "model": model,
        "processor": processor,
        "torch_module": torch,
        "image_module": Image,
        "model_path": model_path,
        "model_load_seconds": model_load_seconds,
        "gpu": torch.cuda.get_device_name(0),
        "cuda_architecture": cuda_architecture,
    }


def run_charts(args: argparse.Namespace) -> None:
    """Load Granite once and process informative picture tasks."""

    tasks_path = args.tasks_jsonl.expanduser().resolve()
    require_files(tasks_path)

    if tasks_path.stat().st_size > MAX_GRANITE_TASK_FILE_BYTES:
        raise ValueError(f"Granite task file exceeds byte limit: {tasks_path}")

    if args.allowed_run_list:
        allowed_list = args.allowed_run_list.expanduser().resolve(strict=True)
        allowed_run_folders = {
            validate_output_tree(
                Path(line.strip()), args.trusted_output_root, scan_contents=False
            )
            for line in allowed_list.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    else:
        allowed_run_folders = {
            validate_output_tree(
                tasks_path.parent, args.trusted_output_root, scan_contents=False
            )
        }

    tasks: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    seen_outputs: set[str] = set()

    for line_number, line in enumerate(
        tasks_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue

        if len(tasks) + len(failures) >= MAX_GRANITE_TASKS:
            raise ValueError(f"Too many Granite tasks in {tasks_path}")

        try:
            raw_task = json.loads(line)

            if not args.allowed_run_list:
                raw_task = normalize_legacy_granite_task(
                    raw_task, tasks_path.parent.resolve()
                )

            task = validate_granite_task(raw_task, allowed_run_folders)

            if task["output_folder"] in seen_outputs:
                raise ValueError("Duplicate Granite output folder")

            seen_outputs.add(task["output_folder"])
            tasks.append(task)
        except Exception as error:
            failures.append(
                {
                    "status": "failed",
                    "line_number": line_number,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )

    referenced_run_folders = {
        Path(task["source_run_folder"]) for task in tasks
    }
    for run_folder in referenced_run_folders:
        validate_output_tree(run_folder, args.trusted_output_root)

    failure_path = tasks_path.with_name(
        f"{tasks_path.stem}_failures.jsonl"
    )

    if not tasks:
        write_text_secure(
            failure_path,
            "".join(
                json.dumps(failure, ensure_ascii=False) + "\n"
                for failure in failures
            ),
        )
        print("No valid informative picture tasks were available.")
        return

    runtime = load_granite_model(args.model_id)
    model = runtime["model"]
    processor = runtime["processor"]
    torch = runtime["torch_module"]
    Image = runtime["image_module"]
    model_path = str(runtime["model_path"])
    model_load_seconds = float(runtime["model_load_seconds"])
    print(f"Informative picture tasks: {len(tasks)}")
    print(f"GPU: {runtime['gpu']}")
    print(f"Model snapshot: {model_path}")
    print("Model dtype: torch.float16")

    total_inference_seconds = 0.0
    document_detection = saved_document_language(tasks_path.parent)
    language_counts: dict[str, int] = defaultdict(int)
    task_type_counts: dict[str, int] = defaultdict(int)
    model_load_allocation = model_load_seconds / len(tasks)

    def process_task(task: dict[str, Any]) -> dict[str, Any]:
        task["_processing_started"] = time.perf_counter()
        return process_granite_picture_task(
            task,
            tasks_path,
            args.output_language,
            document_detection,
            model,
            processor,
            torch,
            Image,
            args.model_id,
            model_path,
            model_load_allocation,
        )

    task_results = isolated_task_results(tasks, process_task)

    for task_number, (task, metadata, error) in enumerate(
        task_results,
        start=1,
    ):
        print()
        task_type = task["task_type"]
        task_type_counts[task_type] += 1
        print(
            f"Processing {task_type} {task_number}/{len(tasks)}: "
            f"{Path(task['image']).name}"
        )
        if error is None and metadata is not None:
            total_inference_seconds += float(metadata["inference_seconds"])
            language_counts[str(metadata["output_language"])] += 1
            print(f"Inference: {metadata['inference_seconds']:.2f} seconds")
        else:
            inference_seconds = max(
                0.0,
                time.perf_counter() - task.pop(
                    "_processing_started", time.perf_counter()
                ),
            )
            total_inference_seconds += inference_seconds
            failure = {
                "schema_version": PICTURE_RESULT_SCHEMA_VERSION,
                "status": "failed",
                "task_type": task_type,
                "source_run_folder": task["source_run_folder"],
                "image": task["image"],
                "output_folder": task["output_folder"],
                "page_number": task["page_number"],
                "picture_number": task["picture_number"],
                "expected_output_language": task[
                    "expected_output_language"
                ],
                "language_detection": task.get("language_detection"),
                "published_language": "none",
                "model_load_allocation_seconds": round(
                    model_load_allocation, 4
                ),
                "inference_seconds": round(inference_seconds, 4),
                "error_type": type(error).__name__,
                "error": str(error),
            }
            failures.append(failure)
            try:
                write_json(
                    Path(task["output_folder"]) / "granite_metadata.json",
                    failure,
                )
            except Exception as metadata_error:
                failure["metadata_write_error"] = str(metadata_error)
            torch.cuda.empty_cache()
            print(f"Task failed and was recorded: {error}")

    # This top-level runtime file avoids counting model loading more than once
    # when a document contains several charts.
    runtime_path = tasks_path.with_name(
        f"granite_runtime_{tasks_path.stem}.json"
    )
    write_json(
        runtime_path,
        {
            "model_id": args.model_id,
            "task_count": len(tasks),
            "model_load_seconds": round(model_load_seconds, 4),
            "total_inference_seconds": round(total_inference_seconds, 4),
            "output_language_counts": dict(language_counts),
            "task_type_counts": dict(task_type_counts),
            "failed_task_count": len(failures),
        },
    )
    write_text_secure(
        failure_path,
        "".join(
            json.dumps(failure, ensure_ascii=False) + "\n"
            for failure in failures
        ),
    )

    print()
    print("Granite informative-picture stage completed.")


# ---------------------------------------------------------------------------
# Stage 4: final result assembly
# ---------------------------------------------------------------------------


def read_chart_data(chart_folder: Path) -> str | None:
    """Prefer chart_data.csv but support outputs from older test runs."""

    csv_path = chart_folder / "chart_data.csv"

    if csv_path.is_file():
        return strip_markdown_code_fence(read_optional_text(csv_path))

    return strip_markdown_code_fence(
        read_optional_text(chart_folder / "chart_data.txt")
    )


def load_structured_forms(output_folder: Path) -> dict[str, Any]:
    path = output_folder / "forms" / "structured_forms.json"

    if path.is_file():
        return read_json(path)

    return {
        "form_page_count": 0,
        "forms": [],
    }




def prepare_forms_for_finalize(
    forms: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    """Backfill language metadata and localized readable text for old runs."""

    document_language_info = manifest.get("document_language", {})
    document_language = normalized_output_language(
        document_language_info.get("language")
        if isinstance(document_language_info, dict)
        else document_language_info
    )
    page_languages = {
        int(page.get("page_number", 0) or 0): normalized_output_language(
            (page.get("detected_language") or {}).get("language")
            if isinstance(page.get("detected_language"), dict)
            else page.get("detected_language")
        )
        for page in manifest.get("pages", [])
    }
    prepared: list[dict[str, Any]] = []

    for original in forms:
        form = dict(original)
        page_number = int(form.get("page_number", 0) or 0)
        language = str(form.get("output_language") or "").lower()

        if language not in {"en", "fr"}:
            language = page_languages.get(page_number, document_language)
            form["output_language"] = language
            form["language_source"] = "finalize_backfill"

        method = str(form.get("method") or "")

        if method == "docling_generic_form_parser":
            # Older final-1.8 runs used "partial" to mean that exhaustive
            # field coverage was unknowable without a template. Treat those
            # records as successful extraction while preserving uncertainty.
            if form.get("status") == "partial":
                form["status"] = "success"

            form.setdefault("field_completeness", "unknown")
            form.setdefault("schema_applied", False)

        if method in {
            "pymupdf_native_widgets",
            "docling_generic_form_parser",
        }:
            form["readable_text"] = render_generic_form(
                fields=form.get("fields", {}),
                method=method,
                language=language,
            ).rstrip("\n")
        else:
            readable = str(form.get("readable_text") or "")
            expected = FORM_TEXT_LABELS[language]["not_extracted"]
            other_language = "fr" if language == "en" else "en"
            readable = readable.replace(
                FORM_TEXT_LABELS[other_language]["not_extracted"],
                expected,
            )
            form["readable_text"] = readable

        prepared.append(form)

    return prepared


def backfill_legacy_widget_flags(
    forms: list[dict[str, Any]],
    widgets: list[dict[str, Any]],
) -> None:
    """Restore PDF field flags missing from older structured form outputs."""

    widget_flags: dict[tuple[int, str], int] = {}
    widget_flags_by_bbox: dict[tuple[int, tuple[float, ...]], int] = {}
    unnamed_counts: dict[int, int] = defaultdict(int)

    for widget in widgets:
        page_number = int(widget.get("page_number", 0) or 0)
        field_name = str(widget.get("field_name") or "").strip()
        flags = int(widget.get("field_flags", 0) or 0)

        if not field_name:
            unnamed_counts[page_number] += 1
            field_name = f"unnamed_widget_{unnamed_counts[page_number]}"

        widget_flags[(page_number, field_name)] = flags
        bbox = tuple(float(value) for value in widget.get("bbox", []) or [])

        if len(bbox) == 4:
            widget_flags_by_bbox[(page_number, bbox)] = flags

    for form in forms:
        if form.get("method") != "pymupdf_native_widgets":
            continue

        page_number = int(form.get("page_number", 0) or 0)

        for field_name, field in form.get("fields", {}).items():
            if "field_flags" in field:
                continue

            stable_name = str(field.get("field_name") or field_name).strip()
            flags = widget_flags.get((page_number, stable_name))

            if flags is None:
                bbox = tuple(
                    float(value) for value in field.get("bbox", []) or []
                )

                if len(bbox) == 4:
                    flags = widget_flags_by_bbox.get((page_number, bbox))

            if flags is not None:
                field["field_flags"] = flags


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


def granite_runtime_values(output_folder: Path) -> tuple[float, float]:
    """Return model-load time once and the sum of chart inference times."""

    runtime_path = output_folder / "granite_runtime.json"

    if runtime_path.is_file():
        runtime = read_json(runtime_path)
        return (
            float(runtime.get("model_load_seconds", 0.0) or 0.0),
            float(runtime.get("total_inference_seconds", 0.0) or 0.0),
        )

    # Compatibility fallback for runs created before granite_runtime.json.
    load_times: list[float] = []
    allocated_load_times: list[float] = []
    inference_times: list[float] = []

    for metadata_path in output_folder.rglob("granite_metadata.json"):
        metadata = read_json(metadata_path)
        load_times.append(float(metadata.get("model_load_seconds", 0.0) or 0.0))
        allocated_load_times.append(
            float(
                metadata.get("model_load_allocation_seconds", 0.0) or 0.0
            )
        )
        inference_times.append(
            float(metadata.get("inference_seconds", 0.0) or 0.0)
        )

    return (
        (
            sum(allocated_load_times)
            if any(allocated_load_times)
            else max(load_times, default=0.0)
        ),
        sum(inference_times),
    )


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


def page_requires_docling_preservation(page: dict[str, Any]) -> list[str]:
    """Return authoritative structures that block whole-page OCR replacement."""

    reasons: list[str] = []
    if page.get("tables"):
        reasons.append("docling_tables")
    if any(
        picture.get("granite_task_type")
        for picture in page.get("pictures", [])
    ):
        reasons.append("granite_picture_placeholders")
    if page.get("widgets"):
        reasons.append("authoritative_pdf_widgets")
    if page.get("form_candidate"):
        reasons.append("docling_form_structure")
    return reasons


def run_finalize(args: argparse.Namespace) -> None:
    """Merge routing, forms, tables, and charts into final user-facing files."""

    output_folder = validate_output_tree(
        args.output_folder, args.trusted_output_root
    )
    manifest_path = output_folder / "routing_manifest.json"
    require_files(manifest_path, output_folder / "document.md")
    manifest: dict[str, Any] = read_json(manifest_path)

    chandra_complete = True
    chandra_successful_pages = 0
    chandra_failed_pages = 0
    chandra_merge_partial_pages = 0
    quality_retry_improved_pages = 0
    quality_retry_not_improved_pages = 0
    page_markdown = read_optional_text(output_folder / "document_pages.md") or ""

    for page in manifest.get("pages", []):
        if "chandra_pending" not in page.get("routes", []):
            continue

        page_number = int(page["page_number"])
        result_path = (
            output_folder / "chandra" / f"page_{page_number:03d}" / "result.json"
        )
        result = read_json(result_path) if result_path.is_file() else None
        succeeded = bool(
            result
            and result.get("status") == "success"
            and result.get("output_quality", "complete") == "complete"
            and str(result.get("parsed_markdown") or "").strip()
        )

        if succeeded:
            discovered_formula_blocks = [
                block
                for block in result.get("layout_blocks", [])
                if str(block.get("label") or "").casefold()
                in {"equation-block", "equation", "formula"}
            ]
            if discovered_formula_blocks:
                page["page_class"] = "formula_page"
                page.setdefault("route_reason_codes", []).append(
                    "chandra_equation_block"
                )
                page.setdefault("formula_regions", []).extend({
                    "bounding_box": block.get("bounding_box"),
                    "source": "chandra_equation_block",
                    "label": block.get("label"),
                } for block in discovered_formula_blocks)
            reconciled, reconciliation = reconcile_chandra_page_blocks(
                page, result
            )
            quality_config, _ = load_config()
            original_path = Path(str(page.get("docling_markdown_file") or ""))
            original_page = (
                read_optional_text(original_path)
                if original_path.is_file()
                else ""
            ) or ""
            original_quality = clean_page(
                original_page,
                quality_config,
                page_number=page_number,
                ocr_confidence=page.get("tesseract_quality") or None,
            )
            retry_quality = clean_page(
                reconciled,
                quality_config,
                page_number=page_number,
            )
            is_quality_retry = "TEXT_QUALITY_OCR_FAILURE" in page.get(
                "route_reason_codes", []
            )
            retry_improved = not is_quality_retry or (
                not original_page.strip()
                or retry_quality.quality_score > original_quality.quality_score
            )
            if is_quality_retry:
                page["quality_retry"] = {
                    "attempts": 1,
                    "original_quality_score": original_quality.quality_score,
                    "retry_quality_score": retry_quality.quality_score,
                    "improved": retry_improved,
                    "selected_attempt": 2 if retry_improved else 1,
                }
                if retry_improved:
                    quality_retry_improved_pages += 1
                else:
                    quality_retry_not_improved_pages += 1
            page["block_reconciliation"] = reconciliation
            page["merge_status"] = reconciliation["status"]
            if retry_improved:
                page_markdown, replaced = replace_page_boundary_markdown(
                    page_markdown,
                    page_number,
                    reconciled,
                )
            else:
                replaced = True
                page["selected_text_source"] = "docling_quality_retained"
            chandra_successful_pages += 1
            if reconciliation["status"] == "merge_partial":
                chandra_merge_partial_pages += 1
                # Partial geometric matching is uncertainty metadata. The page
                # remains complete when readable Chandra text was inserted and
                # authoritative Docling structures were retained.
            if not replaced:
                succeeded = False
                chandra_complete = False
                chandra_failed_pages += 1
                chandra_successful_pages -= 1
                page["merge_status"] = "failed_docling_fallback"
                page["selected_text_source"] = "docling_fallback"
            page["routes"] = [
                (
                    "chandra_merge_partial"
                    if succeeded and reconciliation["status"] == "merge_partial"
                    else "chandra_complete"
                    if succeeded
                    else "chandra_failed_docling_fallback"
                )
                if route == "chandra_pending"
                else route
                for route in page["routes"]
            ]
        else:
            chandra_complete = False
            chandra_failed_pages += 1
            page["merge_status"] = "failed_docling_fallback"
            page["selected_text_source"] = "docling_fallback"
            page["routes"] = [
                "chandra_failed_docling_fallback"
                if route == "chandra_pending"
                else route
                for route in page["routes"]
            ]
        if result and not succeeded:
            page["chandra_result"] = {
                **result,
                "status": "failed",
                "fallback": "docling_text_retained",
            }
        else:
            page["chandra_result"] = result or {
                "status": "missing",
                "fallback": "docling_text_retained",
            }

    if manifest.get("chandra_task_count", 0):
        write_text_secure(output_folder / "document_with_chandra.md", page_markdown)

    completed_charts = 0
    completed_photographs = 0
    completed_maps = 0

    for page in manifest["pages"]:
        picture_outcomes: dict[str, list[str]] = defaultdict(list)

        for picture in page["pictures"]:
            chart_folder_value = picture.get("granite_output_folder")

            if not chart_folder_value:
                continue

            granite_folder = validated_granite_output_folder(
                output_folder,
                chart_folder_value,
            )
            metadata_path = granite_folder / "granite_metadata.json"
            metadata = read_json(metadata_path) if metadata_path.is_file() else None
            task_type = str(
                picture.get("granite_task_type")
                or (metadata or {}).get("task_type")
                or "chart"
            )
            chart_data = read_chart_data(granite_folder)
            picture_summary = read_optional_text(
                granite_folder / "picture_summary.txt"
            )
            summary = read_optional_text(
                granite_folder / "chart_summary.txt"
            ) if task_type == "chart" else picture_summary
            granite_success = bool(
                metadata
                and metadata.get("status") == "success"
                and granite_result_is_compatible(metadata, task_type)
                and (chart_data if task_type == "chart" else summary)
            )
            outcome = (
                "success"
                if granite_success
                else "language_mismatch"
                if metadata and metadata.get("status") == "language_mismatch"
                else "failed"
                if metadata and metadata.get("status") == "failed"
                else "missing"
            )
            granite_result = {
                "status": outcome,
                "task_type": task_type,
                "chart_data": chart_data,
                "chart_summary": summary if task_type == "chart" else None,
                "picture_summary": (
                    summary if task_type in {"photograph", "map"} else None
                ),
                "output_language": (
                    metadata.get("output_language")
                    if metadata
                    else picture.get("output_language")
                ),
                "metadata": metadata,
                "error": (metadata or {}).get("error"),
            }

            if granite_success:
                if task_type == "chart":
                    completed_charts += 1
                elif task_type == "photograph":
                    completed_photographs += 1
                elif task_type == "map":
                    completed_maps += 1

            picture_outcomes[task_type].append(outcome)
            picture["granite_result"] = granite_result

        for task_type, outcomes in picture_outcomes.items():
            if "failed" in outcomes:
                page_outcome = "failed"
            elif "language_mismatch" in outcomes:
                page_outcome = "language_mismatch"
            elif "missing" in outcomes:
                page_outcome = "missing"
            else:
                page_outcome = "complete"

            page["routes"] = [
                f"granite_{task_type}_{page_outcome}"
                if route == f"granite_{task_type}_pending"
                else route
                for route in page["routes"]
            ]

    asset_manifest: dict[str, Any] = {"assets": []}
    asset_manifest_path = output_folder / "assets" / "manifest.json"
    if asset_manifest_path.is_file():
        asset_manifest = read_json(asset_manifest_path)
        pages_by_number = {
            int(page["page_number"]): page for page in manifest["pages"]
        }
        for asset in asset_manifest.get("assets", []):
            page = pages_by_number.get(int(asset.get("page_number", 0) or 0), {})
            if asset.get("routed_model") == "chandra":
                result = page.get("chandra_result", {})
                asset["result_status"] = result.get("status", "missing")
            elif asset.get("routed_model") == "granite":
                picture_number = int(asset.get("picture_number", 0) or 0)
                picture = next(
                    (
                        item
                        for item in page.get("pictures", [])
                        if int(item.get("page_picture_number", 0) or 0)
                        == picture_number
                    ),
                    {},
                )
                asset["result_status"] = picture.get(
                    "granite_result", {}
                ).get("status", "missing")
        write_json(asset_manifest_path, asset_manifest)

    structured_forms = load_structured_forms(output_folder)
    forms = prepare_forms_for_finalize(
        structured_forms.get("forms", []),
        manifest,
    )
    structured_forms["forms"] = forms
    successful_forms = sum(form.get("status") == "success" for form in forms)
    partial_forms = sum(form.get("status") == "partial" for form in forms)
    uncertain_forms = sum(
        form.get("field_completeness") == "unknown" for form in forms
    )
    charts_complete = completed_charts == manifest.get("chart_task_count", 0)
    photographs_complete = completed_photographs == manifest.get(
        "photograph_task_count", 0
    )
    maps_complete = completed_maps == manifest.get("map_task_count", 0)
    picture_crops_complete = (
        manifest.get("picture_crop_failure_count", 0) == 0
    )
    forms_complete = all(form.get("status") == "success" for form in forms)
    document_language_info = manifest.get("document_language", {})
    document_output_language = normalized_output_language(
        document_language_info.get("language")
        if isinstance(document_language_info, dict)
        else document_language_info
    )
    document_labels = DOCUMENT_MARKDOWN_LABELS[document_output_language]

    table_files = sorted((output_folder / "tables").glob("*.csv"))
    # Page-bounded Markdown records the selected source for every page. The
    # unbounded document.md remains the untouched raw Docling artifact.
    raw_document_markdown = (
        page_markdown
        or read_optional_text(output_folder / "document.md")
        or ""
    )
    rendered_table_markdown, table_rendering = (
        replace_markdown_tables_with_html(
            raw_document_markdown,
            table_files,
            document_output_language,
        )
    )
    write_text_secure(
        output_folder / "document_with_html_tables.md", rendered_table_markdown
    )

    document_result = {
        **manifest,
        "result_schema_version": "final-result-2.1",
        "completed_chart_count": completed_charts,
        "completed_photograph_count": completed_photographs,
        "completed_map_count": completed_maps,
        "structured_forms": structured_forms,
        "table_rendering": table_rendering,
        "pipeline_complete": (
            charts_complete
            and photographs_complete
            and maps_complete
            and picture_crops_complete
            and forms_complete
            and chandra_complete
        ),
        "chandra_successful_page_count": chandra_successful_pages,
        "chandra_failed_page_count": chandra_failed_pages,
        "chandra_merge_partial_page_count": chandra_merge_partial_pages,
        "pages_retried_for_quality": (
            quality_retry_improved_pages + quality_retry_not_improved_pages
        ),
        "retry_improved_page_count": quality_retry_improved_pages,
        "retry_failed_to_improve_count": quality_retry_not_improved_pages,
    }

    rendered_chart_markdown, chart_placement = (
        place_chart_results_in_document(
            rendered_table_markdown,
            document_result,
            output_folder,
            document_output_language,
        )
    )
    rendered_chart_markdown, decorative_labels_removed = (
        remove_excluded_picture_labels(
            rendered_chart_markdown,
            document_result,
        )
    )
    chart_placement["decorative_labels_removed"] = decorative_labels_removed
    document_result["chart_placement"] = chart_placement
    document_result["picture_placement_status"] = chart_placement[
        "picture_placement_status"
    ]

    write_text_secure(
        output_folder / "document_with_inline_charts.md",
        rendered_chart_markdown,
    )

    rendered_document_markdown, form_placement = (
        place_form_results_in_document(
            rendered_chart_markdown,
            forms,
            manifest,
            output_folder,
        )
    )
    native_widgets_path = output_folder / "forms" / "native_widgets.json"
    native_widgets = (
        read_json(native_widgets_path)
        if native_widgets_path.is_file()
        else []
    )
    backfill_legacy_widget_flags(forms, native_widgets)
    document_result["form_placement"] = form_placement
    if len(rendered_chart_markdown) > MAX_TRAINING_TEXT_CHARACTERS:
        raise ValueError(
            "Training source exceeds the supported size limit: "
            f"{len(rendered_chart_markdown)} characters"
        )

    all_native_widget_forms = [
        form
        for form in forms
        if form.get("method") == "pymupdf_native_widgets"
    ]
    native_widget_forms = training_native_widget_forms(forms)
    training_form_blocks = cache_training_form_blocks(
        native_widget_forms,
        len(rendered_chart_markdown),
    )
    def training_form_block(form: dict[str, Any]) -> str:
        return training_form_blocks[id(form)]

    training_document_markdown, training_form_placement = (
        place_form_results_in_document(
            rendered_chart_markdown,
            native_widget_forms,
            manifest,
            output_folder,
            block_builder=training_form_block,
        )
    )
    training_markdown, training_text_metadata = build_training_markdown(
        training_document_markdown,
        native_widget_forms,
        page_confidences={
            int(page["page_number"]): dict(page.get("tesseract_quality") or {})
            for page in manifest.get("pages", [])
            if page.get("tesseract_quality")
        },
    )
    training_text_metadata["action_buttons_discarded"] = sum(
        training_form_text(form)[1] for form in all_native_widget_forms
    )
    training_text_metadata["form_placement"] = training_form_placement
    training_text_metadata["docling_form_blocks_omitted_as_duplicates"] = (
        sum(
            form.get("method") != "pymupdf_native_widgets"
            for form in forms
        )
    )
    document_result["training_text"] = training_text_metadata
    write_json(output_folder / "document_result.json", document_result)

    write_text_secure(
        output_folder / "document_with_inline_forms.md",
        rendered_document_markdown,
    )
    write_text_secure(output_folder / "training_text.md", training_markdown)
    write_text_secure(
        output_folder / "evaluation_text.md",
        normalize_evaluation_markdown(rendered_document_markdown),
    )

    markdown_parts = [
        f"# {document_labels['final_title']}",
        "",
        f"**{document_labels['source']}:** `{manifest['source_pdf']}`",
        "",
        f"## {document_labels['extracted_document']}",
        "",
        rendered_document_markdown,
    ]
    combined_markdown = "\n".join(markdown_parts).strip() + "\n"
    write_text_secure(
        output_folder / "combined_result.md",
        combined_markdown,
    )
    from markdown_jsonl import markdown_to_jsonl
    write_text_secure(
        output_folder / "combined_result.jsonl",
        markdown_to_jsonl(
            combined_markdown,
            {
                "source_pdf": manifest["source_pdf"],
                "page_count": manifest["page_count"],
            },
        ),
    )

    form_fields_extracted = sum(
        len(form.get("fields", {})) for form in forms
    )
    readable_form_pages = sum(bool(form.get("readable_text")) for form in forms)
    granite_load, granite_inference = granite_runtime_values(output_folder)
    inspection_runtime = float(
        manifest.get("inspection_runtime_seconds", 0.0) or 0.0
    )
    docling_runtime = float(
        manifest.get("docling_runtime_seconds", 0.0) or 0.0
    )
    tesseract_probe_runtime = sum(
        float(page.get("tesseract_quality", {}).get("runtime_seconds", 0.0) or 0.0)
        for page in manifest.get("pages", [])
    )
    chandra_runtime = sum(
        float((page.get("chandra_result") or {}).get("runtime_seconds", 0.0) or 0.0)
        for page in manifest.get("pages", [])
    )
    source_counts = Counter(
        str(page.get("selected_text_source") or "unknown")
        for page in manifest.get("pages", [])
    )
    chandra_reason_counts = Counter(
        reason
        for page in manifest.get("pages", [])
        if page.get("chandra_routing", {}).get("selected")
        for reason in page.get("route_reason_codes", [])
    )
    merge_counts = Counter(
        str(page.get("merge_status") or "unknown")
        for page in manifest.get("pages", [])
    )
    formula_pages = [
        page for page in manifest.get("pages", [])
        if page.get("page_class") == "formula_page"
    ]
    summary_language_counts = Counter()
    for page in manifest.get("pages", []):
        for picture in page.get("pictures", []):
            metadata = (picture.get("granite_result") or {}).get("metadata") or {}
            summary_language_counts[str(metadata.get("published_language") or "none")] += 1

    summary = {
        "pipeline_version": PIPELINE_VERSION,
        "source_pdf": manifest["source_pdf"],
        "document_language": manifest.get("document_language", {}),
        "pages": manifest["page_count"],
        "tables": manifest["table_count"],
        "table_display_format": table_rendering["display_format"],
        "table_html_replacements": table_rendering[
            "html_tables_replaced_in_document"
        ],
        "table_html_fallbacks": table_rendering[
            "html_tables_appended_as_fallback"
        ],
        "pictures": manifest["picture_count"],
        "charts_detected": manifest["chart_task_count"],
        "charts_completed": completed_charts,
        "photographs_detected": manifest.get("photograph_task_count", 0),
        "photographs_completed": completed_photographs,
        "maps_detected": manifest.get("map_task_count", 0),
        "maps_completed": completed_maps,
        "informative_pictures_queued": manifest.get(
            "informative_picture_task_count",
            manifest.get("chart_task_count", 0),
        ),
        "picture_crop_failures": manifest.get(
            "picture_crop_failure_count", 0
        ),
        "charts_inserted_inline": chart_placement[
            "charts_inserted_inline"
        ],
        "chart_inline_fallbacks": chart_placement[
            "charts_appended_as_fallback"
        ],
        "photographs_inserted_inline": chart_placement[
            "photographs_inserted_inline"
        ],
        "photograph_inline_fallbacks": chart_placement[
            "photographs_appended_as_fallback"
        ],
        "maps_inserted_inline": chart_placement["maps_inserted_inline"],
        "map_inline_fallbacks": chart_placement["maps_appended_as_fallback"],
        "picture_placement_status": chart_placement[
            "picture_placement_status"
        ],
        "picture_page_fallbacks": chart_placement[
            "page_fallbacks_inserted"
        ],
        "picture_document_fallbacks": chart_placement[
            "document_fallbacks_inserted"
        ],
        "image_placeholders_found": chart_placement[
            "image_placeholders_found"
        ],
        "form_pages_structured": len(forms),
        "form_pages_successful": successful_forms,
        "form_pages_partial": partial_forms,
        "form_pages_field_completeness_unknown": uncertain_forms,
        "form_fields_extracted": form_fields_extracted,
        "readable_form_pages": readable_form_pages,
        "forms_inserted_inline": form_placement[
            "forms_inserted_inline"
        ],
        "forms_positioned_by_source_anchor": form_placement[
            "forms_positioned_by_source_anchor"
        ],
        "form_page_fallbacks": form_placement[
            "forms_positioned_by_page_fallback"
        ],
        "form_document_fallbacks": form_placement[
            "forms_appended_as_document_fallback"
        ],
        "form_output_language_counts": dict(
            Counter(
                normalized_output_language(form.get("output_language"))
                for form in forms
            )
        ),
        "native_widgets": manifest["widget_count"],
        "training_text_file": training_text_metadata["output_file"],
        "training_form_blocks_simplified": training_text_metadata[
            "form_blocks_simplified"
        ],
        "training_action_buttons_discarded": training_text_metadata[
            "action_buttons_discarded"
        ],
        "training_image_placeholders_discarded": training_text_metadata[
            "unresolved_image_placeholders_discarded"
        ],
        "training_lines_processed": training_text_metadata["line_count"],
        "training_lines_removed": training_text_metadata["removed_line_count"],
        "training_characters_removed": training_text_metadata["removed_char_count"],
        "training_quality_score": training_text_metadata["quality_score"],
        "training_quality_flags": training_text_metadata["flags"],
        "documents_with_quality_warnings": int(
            bool(training_text_metadata["flags"])
        ),
        "pages_retried_for_quality": document_result[
            "pages_retried_for_quality"
        ],
        "retry_improved_page_count": document_result[
            "retry_improved_page_count"
        ],
        "retry_failed_to_improve_count": document_result[
            "retry_failed_to_improve_count"
        ],
        "document_is_scanned_candidate": manifest[
            "document_is_scanned_candidate"
        ],
        "inspection_runtime_seconds": round(inspection_runtime, 4),
        "docling_runtime_seconds": round(docling_runtime, 4),
        "granite_model_load_seconds": round(granite_load, 4),
        "granite_inference_seconds": round(granite_inference, 4),
        "known_component_runtime_seconds": round(
            inspection_runtime
            + docling_runtime
            + granite_load
            + granite_inference
            + tesseract_probe_runtime
            + chandra_runtime,
            4,
        ),
        "pipeline_complete": document_result["pipeline_complete"],
        "chandra_routing_mode": manifest.get("chandra_routing_mode", "off"),
        "chandra_pages_selected": manifest.get("chandra_selected_page_count", 0),
        "chandra_tasks": manifest.get("chandra_task_count", 0),
        "chandra_pages_completed": chandra_successful_pages,
        "chandra_pages_failed": chandra_failed_pages,
        "chandra_merge_partial_pages": chandra_merge_partial_pages,
        "selected_text_source_counts": dict(source_counts),
        "chandra_reason_counts": dict(chandra_reason_counts),
        "routing_confusion_category_counts": {"unlabeled": manifest["page_count"]},
        "formula_outcomes": {
            "detected_pages": len(formula_pages),
            "selected_pages": sum(
                page.get("chandra_routing", {}).get("selected", False)
                for page in formula_pages
            ),
            "submitted_pages": sum(
                page.get("chandra_routing", {}).get("submit", False)
                for page in formula_pages
            ),
            "equations_retained": sum(
                len((page.get("chandra_result") or {}).get("equations") or [])
                for page in formula_pages
            ),
        },
        "summary_language_counts": dict(summary_language_counts),
        "block_merge_outcome_counts": dict(merge_counts),
        "tesseract_probe_runtime_seconds": round(
            tesseract_probe_runtime, 4
        ),
        "chandra_runtime_seconds": round(chandra_runtime, 4),
    }
    source_pdf_copy = manifest.get("source_pdf_copy")
    if source_pdf_copy == "source.pdf" and (
        output_folder / source_pdf_copy
    ).is_file():
        summary["source_pdf_copy"] = source_pdf_copy
    # Build the canonical layer after its inputs are final, but before the
    # successful run summary is published. Debug output failures are fatal only
    # when the caller explicitly requested the canonical JSON artifact.
    from canonical_document import build_canonical_document

    checkpoint_summary_path = output_folder / "page_checkpoint_summary.json"
    checkpoint_summary = (
        read_json(checkpoint_summary_path)
        if checkpoint_summary_path.is_file()
        else None
    )
    docling_document_path = output_folder / "document.json"
    docling_document = (
        read_json(docling_document_path)
        if docling_document_path.is_file()
        else {}
    )
    copied_source_pdf = output_folder / "source.pdf"
    original_source_pdf = Path(str(manifest["source_pdf"])).expanduser()
    source_pdf = (
        copied_source_pdf if copied_source_pdf.is_file() else original_source_pdf
    )
    write_canonical_json = getattr(args, "write_canonical_json", False)
    canonical_document = None
    try:
        canonical_document = build_canonical_document(
            source_pdf=source_pdf,
            source_occurrence_path=str(manifest["source_pdf"]),
            training_text=training_markdown,
            docling_document=docling_document,
            document_result=document_result,
            forms=forms,
            asset_manifest=asset_manifest,
            native_widgets=native_widgets,
            checkpoint_summary=checkpoint_summary,
        )
        if write_canonical_json:
            write_json(
                output_folder / "canonical_document.json",
                canonical_document,
            )
    except Exception as error:
        if write_canonical_json:
            raise
        print(
            "Warning: CanonicalDocument construction failed; legacy "
            f"finalization will continue: {type(error).__name__}: {error}",
            file=sys.stderr,
        )

    if (
        canonical_document is not None
        and manifest.get("table_recovery_mode") == "shadow"
    ):
        try:
            from table_recovery import build_shadow_report

            recovery_tasks = [
                json.loads(line)
                for line in (output_folder / "chandra_tasks.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
                and json.loads(line).get("task_type")
                == "chandra_table_recovery"
            ]
            recovery_report = build_shadow_report(
                canonical_document.get("tables") or [], recovery_tasks
            )
            write_json(
                output_folder / "table_recovery_shadow_report.json",
                recovery_report,
            )
            summary["table_recovery"] = {
                "mode": "shadow",
                "tasks": len(recovery_tasks),
                "results_available": sum(
                    case["result_status"] == "success"
                    for case in recovery_report["cases"]
                ),
                "recommended_chandra": sum(
                    case["comparison"]["recommendation"] == "chandra"
                    for case in recovery_report["cases"]
                ),
                "applied_replacements": 0,
            }
        except Exception as error:
            summary["table_recovery"] = {
                "mode": "shadow",
                "tasks": int(manifest.get("table_recovery_task_count", 0)),
                "report_status": "failed",
                "report_error": f"{type(error).__name__}: {error}",
                "applied_replacements": 0,
            }
            print(
                "Warning: shadow table recovery reporting failed; canonical "
                f"tables remain unchanged: {type(error).__name__}: {error}",
                file=sys.stderr,
            )

    write_json(output_folder / "run_summary.json", summary)

    print("Final pipeline output created.")
    print(json.dumps(summary, indent=2))
    print(f"Output folder: {output_folder}")


# ---------------------------------------------------------------------------
# Program entry point
# ---------------------------------------------------------------------------


def main() -> None:
    args = build_parser().parse_args()

    if args.stage == "inspect":
        run_inspection(args)
    elif args.stage == "extract":
        run_extraction(args)
    elif args.stage == "charts":
        run_charts(args)
    elif args.stage == "granite-service":
        run_granite_service(args)
    elif args.stage == "finalize":
        run_finalize(args)
    else:
        raise ValueError(f"Unknown stage: {args.stage}")


if __name__ == "__main__":
    main()
