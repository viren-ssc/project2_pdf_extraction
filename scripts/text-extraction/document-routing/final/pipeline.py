"""Docling extraction and model-routing for one document run folder.

``run_docling_extraction`` writes the run folder (pages, tables, picture crops,
routing manifest, and Chandra/Granite task lists) that the work-unit CPU stage
produces and ``document_assembly`` later reads.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from collections import defaultdict
from resource_admission import mkdir as resource_mkdir
from pathlib import Path
from typing import Any
from text_quality import clean_page, load_config
from common import (
    CHART_CLASSES,
    EXCLUDED_PICTURE_CLASSES,
    GRANITE_MODEL_ID,
    GRANITE_PROMPT_VERSION,
    MAP_CLASSES,
    PHOTOGRAPH_CLASSES,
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
    write_json,
    write_text_secure,
)
from forms import analyze_form_structure
from canonical_document import write_docling_intermediate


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
                lambda output: output.write(pixmap.tobytes("png")),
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
    converter: Any | None = None,
) -> None:
    """Run Docling, save extracted assets, and create the routing manifest."""

    # Kept local so this module stays importable without the Docling stack.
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

    assets_folder = output_folder / "assets"
    charts_folder = output_folder / "charts"
    page_text_folder = output_folder / "pages" / "docling-text"
    tesseract_folder = output_folder / "pages" / "tesseract"
    tesseract_page_folder = output_folder / "assets" / "tesseract-pages"
    chandra_page_folder = assets_folder / "chandra-pages"
    chandra_results_folder = output_folder / "chandra"

    for folder in (
        assets_folder,
        charts_folder,
        page_text_folder,
        tesseract_folder,
        tesseract_page_folder,
        chandra_page_folder,
        chandra_results_folder,
    ):
        resource_mkdir(folder, parents=True, exist_ok=True)

    inspection = read_json(inspection_path)
    document_is_scanned = bool(
        inspection.get("document_is_scanned_candidate")
    )

    converter = converter or create_docling_converter(
        languages, document_is_scanned, docling_timeout_seconds
    )

    start_time = time.perf_counter()
    from worker_progress import update as progress_update
    progress_update('docling',current_operation='converter.convert: OCR/layout/TableFormer')
    conversion_result = converter.convert(pdf_path)
    progress_update('docling_serialization',current_operation='export')
    document = conversion_result.document
    docling_runtime = time.perf_counter() - start_time

    document_markdown = document.export_to_markdown()
    write_text_secure(output_folder / "document.md", document_markdown)
    docling_intermediate = write_docling_intermediate(
        output_folder / "document.json", document.export_to_dict()
    )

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
    form_regions_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    formula_regions_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for item in document.texts:
        page_number = docling_item_page_number(item)
        text = str(getattr(item, "text", "") or "").strip()

        if page_number is not None and text:
            page_text[page_number].append(text)
        text_box = docling_item_bounding_box(item)
        if page_number is not None and text:
            form_label = getattr(item, "label", "")
            form_regions_by_page[page_number].append({
                "text": text, "bounding_box": text_box,
                "label": str(getattr(form_label, "value", form_label) or ""),
            })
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

    # Structured cells in document.json are the authoritative table output.
    table_counters: dict[int, int] = defaultdict(int)
    tables_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)

    progress_update('table_extraction')
    for global_index, table in enumerate(document.tables, start=1):
        page_number = docling_item_page_number(table) or 1
        table_counters[page_number] += 1
        page_table_number = table_counters[page_number]
        tables_by_page[page_number].append(
            {
                "global_table_number": global_index,
                "page_table_number": page_table_number,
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

    from resource_accounting import PreparedWrites
    prepared_text = PreparedWrites()
    pages: list[dict[str, Any]] = []
    routing_decisions: list[dict[str, Any]] = []
    chandra_tasks: list[dict[str, Any]] = []

    processed_page_numbers = list(range(1, document.num_pages() + 1))

    progress_update('page_routing',pages_processed=0)
    for page_number in processed_page_numbers:
        progress_update(page=page_number-1)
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

        native_text_path = inspection_page.get("native_text_file")
        native_text = (
            read_optional_text(Path(native_text_path))
            if native_text_path
            else ""
        )
        form_analysis = analyze_form_structure(
            page_text=text,
            widget_count=len(widgets),
            text_regions=form_regions_by_page.get(page_number, []),
            table_boxes=[
                table["bounding_box"] for table in tables
                if isinstance(table.get("bounding_box"), dict)
            ],
            native_page_text=native_text or "",
        )
        is_form_candidate = bool(
            form_analysis["is_form_candidate"]
        )
        routes = [
            "docling_ocr_text" if is_scanned else "docling_native_text"
        ]

        page_text_path = page_text_folder / f"page_{page_number:03d}.txt"
        prepared_text.add(page_text_path, text.encode("utf-8"))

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
                progress_update('tesseract',current_operation='tesseract TSV probe')
                tesseract_quality, invocation = run_tesseract_tsv_probe(
                    probe_image_path,
                    languages,
                    tesseract_folder,
                    page_number,
                )
                progress_update('page_routing',current_operation='routing')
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
                progress_update('page_routing',current_operation='routing')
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

    prepared_text.flush()
    reliable_document_parts: list[str] = []
    progress_update(page=len(pages))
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
        "docling_intermediate": docling_intermediate,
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

    progress_update('extraction_serialized',table_count=manifest['table_count'],
        picture_count=manifest['picture_count'],widget_count=manifest['widget_count'],
        model_task_count=len(chandra_tasks)+len(picture_tasks),
        scanned_page_count=sum(bool(p.get('is_scanned_candidate')) for p in inspection.get('pages',[])),
        tesseract_probe_pages=sum(p.get('tesseract_probe',{}).get('status') not in (None,'not_required') for p in pages),
        docling_forced_ocr_pages=len(processed_page_numbers) if document_is_scanned else None)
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
