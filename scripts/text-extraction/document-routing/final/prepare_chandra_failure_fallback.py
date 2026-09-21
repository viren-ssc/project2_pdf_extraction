#!/usr/bin/env python3

"""Build a page-image-only run after bounded Docling failures."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from ocr_routing import (
    CHANDRA_TASK_SCHEMA_VERSION,
    ROUTING_POLICY_VERSION,
    ROUTING_SCHEMA_VERSION,
)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            json.dump(value, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def visible_ink_fraction(pixmap: Any) -> float:
    """Estimate visible page ink from an RGB PyMuPDF pixmap."""

    channels = int(pixmap.n)
    samples = memoryview(pixmap.samples)
    pixels = int(pixmap.width) * int(pixmap.height)
    if pixels < 1 or channels < 3:
        return 0.0
    ink = 0
    for offset in range(0, len(samples), channels):
        if min(samples[offset], samples[offset + 1], samples[offset + 2]) < 245:
            ink += 1
    return ink / pixels


def prepare_fallback(pdf_path: Path, run_folder: Path, document_id: str) -> dict[str, Any]:
    """Render every nonblank page and publish a fallback extraction skeleton."""

    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    pdf_path = pdf_path.expanduser().resolve(strict=True)
    run_folder = run_folder.expanduser().resolve(strict=False)
    if run_folder.exists():
        raise FileExistsError(f"Fallback run folder already exists: {run_folder}")
    if os.name == "posix":
        run_folder.mkdir(mode=0o700, parents=True)
        # Shared filesystems can apply inherited ACLs despite the requested mode.
        os.chmod(run_folder, 0o700)
    else:
        run_folder.mkdir(parents=True)
    assets = run_folder / "assets"
    page_images = assets / "chandra-pages"
    page_images.mkdir(parents=True)
    (run_folder / "chandra").mkdir()
    (run_folder / "tables").mkdir()
    shutil.copyfile(pdf_path, run_folder / "source.pdf")

    pages: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    asset_records: list[dict[str, Any]] = []
    markdown_parts: list[str] = []
    with fitz.open(pdf_path) as document:
        if document.page_count < 1:
            raise ValueError("Fallback PDF has no pages")
        for page_number, page in enumerate(document, start=1):
            pixmap = page.get_pixmap(matrix=fitz.Matrix(200 / 72, 200 / 72), alpha=False)
            text = page.get_text("text").strip()
            structural_content = bool(page.get_images(full=True) or page.get_drawings())
            ink_fraction = visible_ink_fraction(pixmap)
            is_blank = not text and not structural_content and ink_fraction < 0.001
            routes = [
                "chandra_failure_fallback_blank"
                if is_blank
                else "chandra_pending"
            ]
            markdown_parts.append(
                f"<!-- page-boundary:start:{page_number} -->\n"
                f"<!-- page-boundary:end:{page_number} -->"
            )
            decision = {
                "schema_version": ROUTING_SCHEMA_VERSION,
                "policy_version": ROUTING_POLICY_VERSION,
                "page_number": page_number,
                "page_class": (
                    "blank_or_photograph_only" if is_blank else "printed_scan"
                ),
                "selected_text_source": "none" if is_blank else "chandra",
                "selected": not is_blank,
                "execute": not is_blank,
                "route": "chandra_failure_fallback" if not is_blank else "blank",
                "priority": "hard_failure" if not is_blank else "none",
                "reasons": ["docling_extraction_failed"] if not is_blank else ["blank_page"],
                "features": {},
                "is_scan_candidate": True,
                "is_blank": is_blank,
                "is_photograph_only": False,
                "is_flattened_form": False,
                "manual_force": False,
                "extraction_failed": True,
                "extraction_partial": False,
                "interactive_widgets_authoritative": False,
                "fallback_type": "chandra_failure",
            }
            decisions.append(decision)
            pages.append({
                "page_number": page_number,
                "page_class": (
                    "blank_or_photograph_only" if is_blank else "printed_scan"
                ),
                "selected_text_source": "none" if is_blank else "chandra",
                "tesseract_quality": {},
                "image_quality": {},
                "routing_policy_version": ROUTING_POLICY_VERSION,
                "route_reason_codes": decision["reasons"],
                "formula_regions": [],
                "merge_status": "not_required" if is_blank else "pending",
                "is_scanned_candidate": True,
                "native_text_characters": len(text),
                "detected_language": {"language": "unknown", "confidence": 0.0},
                "widget_count": 0,
                "widgets": [],
                "form_candidate": False,
                "form_analysis": {},
                "routing_provenance": {
                    "fallback_type": "chandra_failure",
                    "ink_fraction": ink_fraction,
                },
                "tables": [],
                "pictures": [],
                "routes": routes,
                "chandra_routing": decision,
            })
            if is_blank:
                continue
            image_path = page_images / f"page_{page_number:03d}.png"
            pixmap.save(image_path)
            task = {
                "schema_version": CHANDRA_TASK_SCHEMA_VERSION,
                "task_type": "chandra_ocr",
                "source_run_folder": str(run_folder),
                "source_pdf": str(run_folder / "source.pdf"),
                "page_number": page_number,
                "image": str(image_path),
                "output_folder": str(run_folder / "chandra" / f"page_{page_number:03d}"),
                "prompt_name": "ocr_layout",
                "prompt_version": "chandra-packaged-ocr-layout-1",
                "dpi": 200,
                "max_tokens": 12_384,
                "temperature": 0,
                "top_p": 0.1,
                "priority": "hard_failure",
                "route_class": "printed_scan",
                "expected_language": "unknown",
                "formula_region_hints": [],
            }
            tasks.append(task)
            asset_records.append({
                "relative_path": image_path.relative_to(run_folder).as_posix(),
                "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                "dimensions": [pixmap.width, pixmap.height],
                "page_number": page_number,
                "picture_number": None,
                "classification": "page_render",
                "classification_confidence": None,
                "bounding_box": None,
                "crop_scale": 200 / 72,
                "routed_model": "chandra",
                "prompt_version": "chandra-packaged-ocr-layout-1",
                "result_status": "pending",
                "fallback_type": "chandra_failure",
            })

    manifest = {
        "schema_version": "routing-manifest-2.1",
        "pipeline_version": "final-2.3",
        "source_pdf": str(run_folder / "source.pdf"),
        "source_pdf_copy": "source.pdf",
        "output_folder": str(run_folder),
        "document_id": document_id,
        "document_language": {"language": "unknown", "confidence": 0.0},
        "document_is_scanned_candidate": True,
        "page_count": len(pages),
        "table_count": 0,
        "picture_count": 0,
        "chart_task_count": 0,
        "photograph_task_count": 0,
        "informative_picture_task_count": 0,
        "picture_crop_failure_count": 0,
        "widget_count": 0,
        "chandra_routing_mode": "failure_fallback",
        "chandra_routing_policy_version": ROUTING_POLICY_VERSION,
        "chandra_selected_page_count": len(tasks),
        "chandra_task_count": len(tasks),
        "fallback_type": "chandra_failure",
        "docling_attempts_exhausted": True,
        "pages": pages,
    }
    placeholder_markdown = "\n\n".join(markdown_parts).strip() + "\n"
    write_json(run_folder / "routing_manifest.json", manifest)
    write_json(run_folder / "document.json", {"document_id": document_id, "pages": pages})
    write_json(assets / "manifest.json", {
        "schema_version": "asset-manifest-1.0",
        "pipeline_version": "final-2.3",
        "assets": asset_records,
    })
    (run_folder / "document.md").write_text(placeholder_markdown, encoding="utf-8")
    (run_folder / "document_pages.md").write_text(placeholder_markdown, encoding="utf-8")
    (run_folder / "picture_tasks.jsonl").write_text("", encoding="utf-8")
    (run_folder / "chandra_tasks.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in tasks),
        encoding="utf-8",
    )
    (run_folder / "routing_decisions.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in decisions),
        encoding="utf-8",
    )
    return {"document_id": document_id, "page_count": len(pages), "task_count": len(tasks)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--run-folder", type=Path, required=True)
    parser.add_argument("--document-id", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_fallback(args.pdf, args.run_folder, args.document_id)))


if __name__ == "__main__":
    main()
