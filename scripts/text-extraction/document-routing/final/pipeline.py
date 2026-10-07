"""
Final PDF extraction pipeline for Project 2.

The project uses three different Python environments, so this file is run in
separate stages instead of importing every library at the same time:

1. inspect  -> PyMuPDF checks native text and interactive form widgets.
2. extract  -> Docling extracts text, tables, picture crops, and form content.
3. charts   -> Granite Vision processes charts and informative photographs.
4. finalize -> Results are assembled into one CanonicalDocument and a summary.

Keeping the stages in one file makes the complete flow easier to follow while
still allowing each stage to run in the environment that contains its models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from text_quality import clean_page, load_config
from common import (
    CHART_CLASSES,
    EXCLUDED_PICTURE_CLASSES,
    GRANITE_MODEL_ID,
    GRANITE_PROMPT_VERSION,
    LEGACY_PICTURE_RESULT_SCHEMA_VERSION,
    LEGACY_PICTURE_TASK_SCHEMA_VERSION,
    MAP_CLASSES,
    PHOTOGRAPH_CLASSES,
    PICTURE_RESULT_SCHEMA_VERSION,
    PICTURE_TASK_SCHEMA_VERSION,
    PIPELINE_VERSION,
    detect_english_french_language,
    picture_anchor_identifier,
    preferred_language,
    read_json,
    read_optional_text,
    replace_output_file,
    require_files,
    surrounding_language_text,
    validate_output_tree,
    write_json,
    write_text_secure,
)
from inspection import run_inspection
from vision import (
    RetryableVisionOutputError,
    chart_prompts,
    granite_result_is_compatible,
    isolated_task_results,
    load_granite_model,
    map_prompt,
    normalize_chart_csv,
    normalize_granite_photo_description,
    normalize_legacy_granite_task,
    photograph_prompt,
    process_granite_endpoint_task,
    process_granite_picture_task,
    refusal_detected,
    response_language_validation,
    run_charts,
    run_granite_service,
    validate_chart_csv,
    validate_cuda_architecture,
    validate_granite_task,
    validate_photo_description,
    validate_service_generation,
)
from forms import analyze_form_structure, run_form_processing


# ---------------------------------------------------------------------------
# Pipeline constants
# ---------------------------------------------------------------------------

CHANDRA_MODEL_ID = "datalab-to/chandra-ocr-2"


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def informative_picture_crop_failed(picture: dict[str, Any]) -> bool:
    """Return whether an informative picture candidate has no saved crop."""

    return bool(
        picture.get("classification", {}).get("granite_task_type")
    ) and not bool(picture.get("image_file"))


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
        help="Assemble all stage outputs into the canonical document.",
    )
    finalize_parser.add_argument("--output-folder", type=Path, required=True)
    finalize_parser.add_argument("--trusted-output-root", type=Path, required=True)

    return parser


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
    tesseract_folder = output_folder / "pages" / "tesseract"
    tesseract_page_folder = output_folder / "assets" / "tesseract-pages"
    chandra_page_folder = assets_folder / "chandra-pages"
    chandra_results_folder = output_folder / "chandra"

    for folder in (
        tables_folder,
        assets_folder,
        charts_folder,
        page_text_folder,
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
    write_json(output_folder / "document.json", document.export_to_dict())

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
            # structured Docling page so its pictures stay in reading order.
            source_reconciliation = {
                "status": "docling_structure_preserved",
                "method": "picture_anchor_guard",
                "preserved_picture_count": len(pictures),
                "requested_text_source": decision["selected_text_source"],
            }
            decision["selected_text_source"] = "docling_structure_preserved"
            page_merge_status = "docling_structure_preserved"

        if decision["submit"]:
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
        "chandra_task_count": len(chandra_tasks),
        "pages": pages,
    }
    if (output_folder / "source.pdf").is_file():
        manifest["source_pdf_copy"] = "source.pdf"

    write_json(output_folder / "routing_manifest.json", manifest)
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
    print(f"Chandra tasks queued: {len(chandra_tasks)}")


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
# Stage 4: canonical document assembly
# ---------------------------------------------------------------------------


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


def completion_summary(
    document: dict[str, Any],
    manifest: dict[str, Any],
    output_folder: Path,
) -> dict[str, Any]:
    """Return the minimal run summary that current orchestration still reads.

    Compatibility fields, kept until the work-unit redesign:
    - pipeline_complete: run_scale_finalize_array.sh -> finalization_queue.py
    - pages, charts_*/photographs_* counts, granite_*_seconds and
      known_component_runtime_seconds: summarize_multicluster_experiment.py
    """

    assembly = document["assembly"]
    granite_successes = Counter(
        visual.get("granite_task_type")
        for visual in document["visuals"]
        if (visual.get("granite") or {}).get("status") == "success"
    )
    granite_load, granite_inference = granite_runtime_values(output_folder)
    tesseract_runtime = sum(
        float((page.get("tesseract_quality") or {}).get("runtime_seconds", 0.0) or 0.0)
        for page in manifest.get("pages", [])
    )
    chandra_runtime = sum(
        float((page.get("chandra") or {}).get("runtime_seconds") or 0.0)
        for page in document["pages"]
    )
    return {
        "summary_schema_version": "run-summary-3.0",
        "pipeline_version": PIPELINE_VERSION,
        "source_pdf": manifest["source_pdf"],
        "document_id": document["document_id"],
        "canonical_document_file": "canonical_document.json",
        "assembly_status": assembly["status"],
        "pipeline_complete": assembly["complete"],
        "fatal_errors": assembly["fatal_errors"],
        "unsatisfied_requirement_count": len(assembly["unsatisfied_requirements"]),
        "pages": document["page_count"],
        "charts_detected": manifest.get("chart_task_count", 0),
        "charts_completed": granite_successes["chart"],
        "photographs_detected": manifest.get("photograph_task_count", 0),
        "photographs_completed": granite_successes["photograph"],
        "granite_model_load_seconds": round(granite_load, 4),
        "granite_inference_seconds": round(granite_inference, 4),
        "known_component_runtime_seconds": round(
            float(manifest.get("inspection_runtime_seconds", 0.0) or 0.0)
            + float(manifest.get("docling_runtime_seconds", 0.0) or 0.0)
            + granite_load
            + granite_inference
            + tesseract_runtime
            + chandra_runtime,
            4,
        ),
    }


def run_finalize(args: argparse.Namespace) -> None:
    """Assemble one run folder into its CanonicalDocument and run summary."""

    from document_assembly import assemble_document, validate_document

    output_folder = validate_output_tree(
        args.output_folder, args.trusted_output_root
    )
    manifest_path = output_folder / "routing_manifest.json"
    require_files(manifest_path)
    manifest: dict[str, Any] = read_json(manifest_path)

    document = assemble_document(output_folder)
    validate_document(document)
    write_json(output_folder / "canonical_document.json", document)
    summary = completion_summary(document, manifest, output_folder)
    write_json(output_folder / "run_summary.json", summary)

    print(json.dumps(summary, indent=2))
    print(f"Output folder: {output_folder}")
    if document["assembly"]["status"] == "failed":
        raise RuntimeError(
            "Document assembly failed: "
            + ", ".join(document["assembly"]["fatal_errors"])
        )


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
