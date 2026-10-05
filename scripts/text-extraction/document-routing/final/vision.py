"""Stage 3: Granite Vision processing of chart, photograph, and map crops."""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import os
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from common import (
    GRANITE_PROMPT_VERSION,
    LEGACY_PICTURE_RESULT_SCHEMA_VERSION,
    LEGACY_PICTURE_TASK_SCHEMA_VERSION,
    PICTURE_RESULT_SCHEMA_VERSION,
    PICTURE_TASK_SCHEMA_VERSION,
    detect_english_french_language,
    is_path_within,
    picture_anchor_identifier,
    preferred_language,
    read_json,
    read_optional_text,
    require_files,
    strip_markdown_code_fence,
    surrounding_language_text,
    validate_output_tree,
    write_json,
    write_text_secure,
)


MAX_GRANITE_TASK_FILE_BYTES = 100_000_000
MAX_GRANITE_TASKS = 100_000
MAX_PICTURE_FILE_BYTES = 50_000_000
MAX_PICTURE_PIXELS = 100_000_000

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


# ---------------------------------------------------------------------------
# Granite task and result contracts
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Granite prompts, response validation, and output language
# ---------------------------------------------------------------------------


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
