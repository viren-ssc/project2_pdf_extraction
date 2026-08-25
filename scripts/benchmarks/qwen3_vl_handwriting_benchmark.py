"""Benchmark Qwen3-VL handwriting transcription on selected PDF pages.

The pilot is deliberately separate from the production extraction pipeline.
It preserves raw model output and records enough provenance to compare direct
Transformers inference with requests to one persistent vLLM server.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from importlib import metadata
from io import BytesIO
from pathlib import Path
from typing import Any, Callable


MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_PIXEL_BUDGETS = (1_300_000, 2_600_000)
DEFAULT_MAX_NEW_TOKENS = 4096
DEFAULT_RENDER_DPI = 200
IMAGE_FACTOR = 32
MANIFEST_CATEGORIES = {
    "complete_handwritten",
    "handwritten_form",
    "negative_control",
}
PROMPT = """Faithfully transcribe all visible text on this page.

Preserve the original language, spelling, capitalization, punctuation, accents, line breaks, and reading order. Include printed and handwritten text exactly as shown. Do not correct spelling or grammar. Do not complete partial words or blank fields. Do not infer missing content. Do not translate, summarize, explain, or describe the page. Do not invent text. When text is present but unreadable, write [ILLEGIBLE] at that location. Return only the transcription, with no commentary and no Markdown fences."""


def parse_args() -> argparse.Namespace:
    """Parse a benchmark or reporting command."""

    parser = argparse.ArgumentParser(
        description="Run and summarize the Qwen3-VL handwriting pilot."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser(
        "validate-manifest", description="Validate selected benchmark pages."
    )
    validate_parser.add_argument("--manifest", type=Path, required=True)
    validate_parser.add_argument("--min-pages", type=int, default=10)
    validate_parser.add_argument("--max-pages", type=int, default=20)
    validate_parser.add_argument("--skip-pdf-check", action="store_true")

    prepare_parser = subparsers.add_parser(
        "prepare-model", description="Resolve or download one model snapshot."
    )
    prepare_parser.add_argument("--model", default=MODEL_ID)
    prepare_parser.add_argument("--revision")
    prepare_parser.add_argument("--output", type=Path, required=True)

    for backend in ("transformers", "vllm"):
        run_parser = subparsers.add_parser(
            backend, description=f"Run the {backend} benchmark."
        )
        run_parser.add_argument("--manifest", type=Path, required=True)
        run_parser.add_argument("--output-dir", type=Path, required=True)
        run_parser.add_argument("--model-path", type=Path, required=True)
        run_parser.add_argument("--model-id", default=MODEL_ID)
        run_parser.add_argument("--model-metadata", type=Path, required=True)
        run_parser.add_argument(
            "--pixel-budgets",
            type=parse_pixel_budgets,
            default=DEFAULT_PIXEL_BUDGETS,
        )
        run_parser.add_argument(
            "--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS
        )
        run_parser.add_argument("--render-dpi", type=int, default=DEFAULT_RENDER_DPI)
        run_parser.add_argument("--min-pages", type=int, default=10)
        run_parser.add_argument("--max-pages", type=int, default=20)
        if backend == "vllm":
            run_parser.add_argument(
                "--base-url", default="http://127.0.0.1:8000/v1"
            )
            run_parser.add_argument("--api-key", default="benchmark-local")

    metrics_parser = subparsers.add_parser(
        "record-job-metrics",
        description="Add SLURM and sampled GPU metrics to run metadata.",
    )
    metrics_parser.add_argument("--backend-dir", type=Path, required=True)
    metrics_parser.add_argument("--slurm-max-rss")
    metrics_parser.add_argument("--gpu-samples", type=Path)
    metrics_parser.add_argument("--server-log", type=Path)

    report_parser = subparsers.add_parser(
        "report", description="Create combined JSON and Markdown reports."
    )
    report_parser.add_argument("--run-dir", type=Path, required=True)

    return parser.parse_args()


def parse_pixel_budgets(value: str) -> tuple[int, ...]:
    """Parse a comma-separated list of positive pixel budgets."""

    try:
        budgets = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Pixel budgets must be integers") from error

    if not budgets or any(budget <= 0 for budget in budgets):
        raise argparse.ArgumentTypeError("Pixel budgets must be positive")
    if len(set(budgets)) != len(budgets):
        raise argparse.ArgumentTypeError("Pixel budgets must be unique")
    return budgets


def utc_now() -> str:
    """Return a stable UTC timestamp for provenance records."""

    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    """Write one UTF-8 JSON file without escaping bilingual content."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    temporary_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    """Append and flush one raw benchmark record."""

    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(value, ensure_ascii=False) + "\n")
        output.flush()


def read_json_object(path: Path) -> dict[str, Any]:
    """Read a JSON object and reject other top-level values."""

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def load_manifest(
    path: Path,
    min_pages: int = 10,
    max_pages: int = 20,
    check_files: bool = True,
) -> dict[str, Any]:
    """Load and validate a page-based benchmark manifest."""

    manifest_path = path.expanduser().resolve()
    manifest = read_json_object(manifest_path)
    pages = manifest.get("pages")
    if not isinstance(pages, list):
        raise ValueError("Manifest field 'pages' must be a list")
    if not min_pages <= len(pages) <= max_pages:
        raise ValueError(
            f"Manifest must select {min_pages} to {max_pages} pages; found {len(pages)}"
        )

    normalized_pages: list[dict[str, Any]] = []
    page_ids: set[str] = set()
    categories: set[str] = set()
    for index, raw_page in enumerate(pages, start=1):
        if not isinstance(raw_page, dict):
            raise ValueError(f"Manifest page {index} must be an object")

        page_id = raw_page.get("id")
        pdf_value = raw_page.get("pdf")
        page_number = raw_page.get("page_number")
        category = raw_page.get("category")
        language = raw_page.get("language")
        if not isinstance(page_id, str) or not page_id.strip():
            raise ValueError(f"Manifest page {index} has no valid id")
        if page_id in page_ids:
            raise ValueError(f"Duplicate page id: {page_id}")
        if not isinstance(pdf_value, str) or not pdf_value.strip():
            raise ValueError(f"Manifest page {page_id} has no PDF path")
        if not isinstance(page_number, int) or isinstance(page_number, bool) or page_number < 1:
            raise ValueError(f"Manifest page {page_id} needs a one-based page_number")
        if category not in MANIFEST_CATEGORIES:
            expected = ", ".join(sorted(MANIFEST_CATEGORIES))
            raise ValueError(f"Manifest page {page_id} category must be one of: {expected}")
        if language not in {"en", "fr", "bilingual", "unknown"}:
            raise ValueError(
                f"Manifest page {page_id} language must be en, fr, bilingual, or unknown"
            )

        pdf_path = Path(pdf_value).expanduser()
        if not pdf_path.is_absolute():
            pdf_path = manifest_path.parent / pdf_path
        pdf_path = pdf_path.resolve()
        if check_files and not pdf_path.is_file():
            raise FileNotFoundError(f"PDF not found for {page_id}: {pdf_path}")

        normalized_pages.append({
            "id": page_id,
            "pdf_path": pdf_path,
            "pdf_manifest_value": pdf_value,
            "page_number": page_number,
            "category": category,
            "language": language,
            "notes": str(raw_page.get("notes") or ""),
        })
        page_ids.add(page_id)
        categories.add(category)

    missing_categories = MANIFEST_CATEGORIES - categories
    if missing_categories:
        missing = ", ".join(sorted(missing_categories))
        raise ValueError(f"Manifest must include every pilot category; missing: {missing}")

    return {
        "manifest_path": manifest_path,
        "benchmark_name": str(manifest.get("benchmark_name") or manifest_path.stem),
        "description": str(manifest.get("description") or ""),
        "pages": normalized_pages,
    }


def validate_pdf_pages(pages: list[dict[str, Any]]) -> None:
    """Check page bounds without retaining open PDF handles."""

    import fitz

    page_counts: dict[Path, int] = {}
    for page in pages:
        pdf_path = page["pdf_path"]
        if pdf_path not in page_counts:
            with fitz.open(pdf_path) as document:
                page_counts[pdf_path] = document.page_count
        if page["page_number"] > page_counts[pdf_path]:
            raise ValueError(
                f"Page {page['page_number']} is outside {pdf_path} "
                f"({page_counts[pdf_path]} pages)"
            )


def fit_dimensions(
    width: int,
    height: int,
    pixel_budget: int,
    factor: int = IMAGE_FACTOR,
) -> tuple[int, int]:
    """Fit an image within a budget using Qwen-compatible dimensions."""

    if width <= 0 or height <= 0 or pixel_budget <= 0 or factor <= 0:
        raise ValueError("Image dimensions, budget, and factor must be positive")

    scale = min(1.0, math.sqrt(pixel_budget / (width * height)))
    fitted_width = max(factor, int(width * scale) // factor * factor)
    fitted_height = max(factor, int(height * scale) // factor * factor)

    while fitted_width * fitted_height > pixel_budget:
        if fitted_width / width >= fitted_height / height and fitted_width > factor:
            fitted_width -= factor
        elif fitted_height > factor:
            fitted_height -= factor
        else:
            break
    return fitted_width, fitted_height


def render_pdf_page(pdf_path: Path, page_number: int, dpi: int) -> Any:
    """Render one one-based PDF page as an RGB PIL image."""

    import fitz
    from PIL import Image

    with fitz.open(pdf_path) as document:
        page = document.load_page(page_number - 1)
        scale = dpi / 72.0
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def resize_for_budget(image: Any, pixel_budget: int) -> Any:
    """Resize one rendered page to a common backend-independent input."""

    from PIL import Image

    dimensions = fit_dimensions(image.width, image.height, pixel_budget)
    if image.size == dimensions:
        return image
    return image.resize(dimensions, Image.Resampling.LANCZOS)


def image_to_data_url(image: Any) -> str:
    """Encode a lossless page image for the local vLLM HTTP request."""

    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def package_version(distribution: str) -> str | None:
    """Read an installed distribution version when available."""

    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def run_command_output(command: list[str]) -> str | None:
    """Run a small system-information command without failing the pilot."""

    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def peak_cpu_rss_mib() -> float | None:
    """Return this process's peak resident memory on Unix systems."""

    try:
        import resource
    except ImportError:
        return None
    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return round(peak / (1024 * 1024), 3)
    return round(peak / 1024, 3)


def collect_environment() -> dict[str, Any]:
    """Collect reproducibility information without requiring CUDA imports."""

    versions = {
        "python": platform.python_version(),
        "pytorch": package_version("torch"),
        "transformers": package_version("transformers"),
        "vllm": package_version("vllm"),
        "qwen_vl_utils": package_version("qwen-vl-utils"),
        "pymupdf": package_version("PyMuPDF"),
        "pillow": package_version("Pillow"),
        "openai": package_version("openai"),
    }
    gpu_command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]
    visible_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if visible_gpu:
        gpu_command.append(f"--id={visible_gpu}")
    gpu_query = run_command_output(gpu_command)

    cuda_runtime = None
    try:
        import torch

        cuda_runtime = torch.version.cuda
    except ImportError:
        pass

    slurm = {
        key.lower(): os.environ.get(key)
        for key in (
            "SLURM_CLUSTER_NAME",
            "SLURM_JOB_ID",
            "SLURM_JOB_NAME",
            "SLURM_JOB_NODELIST",
            "SLURM_CPUS_PER_TASK",
            "SLURM_MEM_PER_NODE",
        )
    }
    return {
        "platform": platform.platform(),
        "versions": versions,
        "cuda_runtime": cuda_runtime,
        "nvidia_smi_gpu_query": gpu_query,
        "slurm": slurm,
    }


def prepare_model(model: str, revision: str | None, output: Path) -> dict[str, Any]:
    """Resolve one cached snapshot or download it once into the shared cache."""

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    started = time.perf_counter()
    try:
        snapshot = snapshot_download(
            repo_id=model,
            revision=revision,
            local_files_only=True,
        )
        download_status = "already_cached"
    except LocalEntryNotFoundError:
        snapshot = snapshot_download(repo_id=model, revision=revision)
        download_status = "downloaded"

    snapshot_path = Path(snapshot).resolve()
    result = {
        "model_id": model,
        "requested_revision": revision,
        "checkpoint_revision": snapshot_path.name,
        "snapshot_path": str(snapshot_path),
        "model_download_status": download_status,
        "model_resolution_seconds": round(time.perf_counter() - started, 4),
        "resolved_at": utc_now(),
    }
    write_json(output.expanduser().resolve(), result)
    return result


def create_base_record(
    run_id: str,
    backend: str,
    model_metadata: dict[str, Any],
    page: dict[str, Any],
    pixel_budget: int,
    render_dpi: int,
    max_new_tokens: int,
    is_warmup: bool,
) -> dict[str, Any]:
    """Create fields shared by successful and failed page records."""

    return {
        "schema_version": 1,
        "run_id": run_id,
        "backend": backend,
        "model_id": model_metadata.get("model_id"),
        "checkpoint_revision": model_metadata.get("checkpoint_revision"),
        "page_id": page["id"],
        "pdf_path": str(page["pdf_path"]),
        "pdf_manifest_value": page["pdf_manifest_value"],
        "page_number": page["page_number"],
        "category": page["category"],
        "language": page["language"],
        "notes": page["notes"],
        "is_warmup": is_warmup,
        "render_dpi": render_dpi,
        "visual_pixel_budget": pixel_budget,
        "max_new_tokens": max_new_tokens,
        "prompt": PROMPT,
        "started_at": utc_now(),
        "rendered_width": None,
        "rendered_height": None,
        "input_width": None,
        "input_height": None,
        "actual_input_pixels": None,
        "render_seconds": None,
        "image_preprocess_seconds": None,
        "image_preprocess_scope": (
            "client_resize_and_qwen_processor"
            if backend == "transformers"
            else "client_resize_and_png_encoding"
        ),
        "time_to_first_token_seconds": None,
        "generation_seconds": None,
        "inference_seconds": None,
        "total_page_seconds": None,
        "input_tokens": None,
        "output_tokens": None,
        "output_tokens_per_second": None,
        "decode_output_tokens_per_second": None,
        "peak_allocated_vram_mib": None,
        "peak_reserved_vram_mib": None,
        "termination_reason": "error",
        "truncated": False,
        "raw_transcription": "",
        "error": None,
    }


def run_one_transformers_request(
    model: Any,
    processor: Any,
    process_vision_info: Callable[..., Any],
    page: dict[str, Any],
    record: dict[str, Any],
) -> dict[str, Any]:
    """Render, preprocess, and transcribe one page with Transformers."""

    import torch

    total_started = time.perf_counter()
    try:
        render_started = time.perf_counter()
        rendered = render_pdf_page(
            page["pdf_path"], page["page_number"], record["render_dpi"]
        )
        record["render_seconds"] = round(time.perf_counter() - render_started, 4)
        record["rendered_width"], record["rendered_height"] = rendered.size

        preprocess_started = time.perf_counter()
        image = resize_for_budget(rendered, record["visual_pixel_budget"])
        record["input_width"], record["input_height"] = image.size
        record["actual_input_pixels"] = image.width * image.height
        messages = [{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image,
                    "resized_height": image.height,
                    "resized_width": image.width,
                },
                {"type": "text", "text": PROMPT},
            ],
        }]
        prompt_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(
            messages,
            image_patch_size=processor.image_processor.patch_size,
        )
        inputs = processor(
            text=[prompt_text],
            images=image_inputs,
            videos=video_inputs,
            do_resize=False,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        record["input_tokens"] = int(inputs.input_ids.shape[-1])
        record["image_preprocess_seconds"] = round(
            time.perf_counter() - preprocess_started, 4
        )

        torch.cuda.reset_peak_memory_stats()
        inference_started = time.perf_counter()
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=record["max_new_tokens"],
            )
        torch.cuda.synchronize()
        inference_seconds = time.perf_counter() - inference_started
        output_ids = generated_ids[0, inputs.input_ids.shape[-1] :]
        output_tokens = int(output_ids.numel())
        raw_text = processor.decode(
            output_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        eos_token_ids = model.generation_config.eos_token_id
        if isinstance(eos_token_ids, int):
            eos_token_ids = [eos_token_ids]
        ended_with_eos = bool(
            output_tokens
            and eos_token_ids
            and int(output_ids[-1].item()) in eos_token_ids
        )
        truncated = output_tokens >= record["max_new_tokens"] and not ended_with_eos

        record.update({
            "generation_seconds": round(inference_seconds, 4),
            "inference_seconds": round(inference_seconds, 4),
            "output_tokens": output_tokens,
            "output_tokens_per_second": (
                round(output_tokens / inference_seconds, 4)
                if inference_seconds > 0
                else None
            ),
            "peak_allocated_vram_mib": round(
                torch.cuda.max_memory_allocated() / (1024 * 1024), 3
            ),
            "peak_reserved_vram_mib": round(
                torch.cuda.max_memory_reserved() / (1024 * 1024), 3
            ),
            "termination_reason": "length" if truncated else "stop",
            "truncated": truncated,
            "raw_transcription": raw_text,
        })
    except Exception as error:
        record["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
            "out_of_memory": "out of memory" in str(error).lower(),
        }
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    record["total_page_seconds"] = round(time.perf_counter() - total_started, 4)
    record["finished_at"] = utc_now()
    return record


def run_one_vllm_request(
    client: Any,
    page: dict[str, Any],
    record: dict[str, Any],
) -> dict[str, Any]:
    """Render and send one streamed request to a persistent vLLM server."""

    total_started = time.perf_counter()
    try:
        render_started = time.perf_counter()
        rendered = render_pdf_page(
            page["pdf_path"], page["page_number"], record["render_dpi"]
        )
        record["render_seconds"] = round(time.perf_counter() - render_started, 4)
        record["rendered_width"], record["rendered_height"] = rendered.size

        preprocess_started = time.perf_counter()
        image = resize_for_budget(rendered, record["visual_pixel_budget"])
        record["input_width"], record["input_height"] = image.size
        record["actual_input_pixels"] = image.width * image.height
        data_url = image_to_data_url(image)
        record["image_preprocess_seconds"] = round(
            time.perf_counter() - preprocess_started, 4
        )

        inference_started = time.perf_counter()
        first_token_at: float | None = None
        raw_parts: list[str] = []
        finish_reason: str | None = None
        usage = None
        server_metrics = None
        stream = client.chat.completions.create(
            model=record["model_id"],
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": PROMPT},
                ],
            }],
            temperature=0,
            max_tokens=record["max_new_tokens"],
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"mm_processor_kwargs": {"do_resize": False}},
        )
        for chunk in stream:
            now = time.perf_counter()
            if chunk.choices:
                choice = chunk.choices[0]
                text = choice.delta.content or ""
                if text:
                    if first_token_at is None:
                        first_token_at = now
                    raw_parts.append(text)
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
            if chunk.usage is not None:
                usage = chunk.usage
                server_metrics = (chunk.model_extra or {}).get("metrics")

        inference_ended = time.perf_counter()
        inference_seconds = inference_ended - inference_started
        ttft = first_token_at - inference_started if first_token_at else None
        generation_seconds = (
            inference_ended - first_token_at if first_token_at else inference_seconds
        )
        output_tokens = int(usage.completion_tokens) if usage else None
        input_tokens = int(usage.prompt_tokens) if usage else None
        truncated = finish_reason == "length"
        record.update({
            "time_to_first_token_seconds": round(ttft, 4) if ttft is not None else None,
            "generation_seconds": round(generation_seconds, 4),
            "inference_seconds": round(inference_seconds, 4),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "output_tokens_per_second": (
                round(output_tokens / inference_seconds, 4)
                if output_tokens is not None and inference_seconds > 0
                else None
            ),
            "decode_output_tokens_per_second": (
                round(output_tokens / generation_seconds, 4)
                if output_tokens is not None and generation_seconds > 0
                else None
            ),
            "termination_reason": finish_reason or "unknown",
            "truncated": truncated,
            "raw_transcription": "".join(raw_parts),
            "vllm_request_metrics": server_metrics,
        })
    except Exception as error:
        record["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
            "out_of_memory": "out of memory" in str(error).lower(),
        }

    record["total_page_seconds"] = round(time.perf_counter() - total_started, 4)
    record["finished_at"] = utc_now()
    return record


def initialize_output(output_dir: Path) -> tuple[Path, Path]:
    """Create a backend output folder without overwriting earlier results."""

    folder = output_dir.expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    raw_path = folder / "raw_results.jsonl"
    metadata_path = folder / "run_metadata.json"
    if raw_path.exists() or metadata_path.exists():
        raise FileExistsError(
            f"Benchmark output already exists in {folder}; use a new run name"
        )
    raw_path.touch()
    return raw_path, metadata_path


def run_benchmark(args: argparse.Namespace) -> None:
    """Run one warm-up followed by every selected page and pixel budget."""

    if args.max_new_tokens <= 0 or args.render_dpi <= 0:
        raise ValueError("Token and DPI limits must be positive")
    manifest = load_manifest(args.manifest, args.min_pages, args.max_pages)
    validate_pdf_pages(manifest["pages"])
    model_metadata = read_json_object(args.model_metadata.expanduser().resolve())
    raw_path, metadata_path = initialize_output(args.output_dir)
    run_id = f"{args.command}-{uuid.uuid4().hex[:12]}"
    run_metadata = {
        "schema_version": 1,
        "run_id": run_id,
        "backend": args.command,
        "benchmark_name": manifest["benchmark_name"],
        "manifest_path": str(manifest["manifest_path"]),
        "selected_pages": len(manifest["pages"]),
        "pixel_budgets": list(args.pixel_budgets),
        "max_new_tokens": args.max_new_tokens,
        "render_dpi": args.render_dpi,
        "prompt": PROMPT,
        "warmup_requests": 1,
        "warmup_excluded_from_statistics": True,
        "model": model_metadata,
        "environment": collect_environment(),
        "started_at": utc_now(),
        "model_load_seconds": None,
        "server_startup_seconds": None,
        "cpu_peak_rss_mib": None,
        "slurm_max_rss": None,
        "peak_gpu_memory_used_mib": None,
        "server_out_of_memory": False,
        "completed": False,
    }
    if args.command == "vllm":
        startup = os.environ.get("VLLM_SERVER_STARTUP_SECONDS")
        run_metadata["server_startup_seconds"] = float(startup) if startup else None
    write_json(metadata_path, run_metadata)

    request_function: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
    load_started = time.perf_counter()
    if args.command == "transformers":
        import torch
        from qwen_vl_utils import process_vision_info
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the Transformers benchmark")
        processor = AutoProcessor.from_pretrained(str(args.model_path))
        model = AutoModelForImageTextToText.from_pretrained(
            str(args.model_path),
            dtype=torch.bfloat16,
            device_map="cuda",
        )
        model.eval()
        torch.cuda.synchronize()
        run_metadata["model_load_seconds"] = round(
            time.perf_counter() - load_started, 4
        )

        def request_function(page: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
            return run_one_transformers_request(
                model, processor, process_vision_info, page, record
            )

    else:
        from openai import OpenAI

        client = OpenAI(base_url=args.base_url, api_key=args.api_key)

        def request_function(page: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
            return run_one_vllm_request(client, page, record)

    write_json(metadata_path, run_metadata)
    first_page = manifest["pages"][0]
    requests = [(first_page, args.pixel_budgets[0], True)]
    requests.extend(
        (page, budget, False)
        for budget in args.pixel_budgets
        for page in manifest["pages"]
    )

    for page, budget, is_warmup in requests:
        record = create_base_record(
            run_id,
            args.command,
            model_metadata,
            page,
            budget,
            args.render_dpi,
            args.max_new_tokens,
            is_warmup,
        )
        result = request_function(page, record)
        append_jsonl(raw_path, result)
        status = "failed" if result["error"] else "completed"
        label = "warm-up" if is_warmup else "measured"
        print(f"{args.command} {label} {page['id']} at {budget} pixels: {status}")

    run_metadata["cpu_peak_rss_mib"] = peak_cpu_rss_mib()
    run_metadata["finished_at"] = utc_now()
    run_metadata["completed"] = True
    write_json(metadata_path, run_metadata)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL objects and identify a malformed partial result."""

    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Malformed JSONL at {path}:{line_number}") from error
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            records.append(value)
    return records


def percentile(values: list[float], fraction: float) -> float | None:
    """Return a nearest-rank percentile for a small page pilot."""

    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1))
    return round(ordered[index], 4)


def metric_summary(values: list[float]) -> dict[str, Any]:
    """Summarize one numeric metric."""

    if not values:
        return {"count": 0, "median": None, "p90": None, "maximum": None}
    return {
        "count": len(values),
        "median": round(statistics.median(values), 4),
        "p90": percentile(values, 0.90),
        "maximum": round(max(values), 4),
    }


def numeric_values(records: list[dict[str, Any]], field: str) -> list[float]:
    """Collect numeric values from successful measured records."""

    return [
        float(record[field])
        for record in records
        if not record.get("error")
        and record.get(field) is not None
    ]


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize warm page inference for one backend and budget."""

    measured = [record for record in records if not record.get("is_warmup")]
    successes = [record for record in measured if not record.get("error")]
    failures = len(measured) - len(successes)
    truncated = sum(bool(record.get("truncated")) for record in successes)
    oom_failures = sum(
        bool((record.get("error") or {}).get("out_of_memory")) for record in measured
    )
    total_seconds = sum(numeric_values(successes, "total_page_seconds"))
    output_rates = numeric_values(successes, "output_tokens_per_second")
    return {
        "attempted_pages": len(measured),
        "successful_pages": len(successes),
        "failed_pages": failures,
        "out_of_memory_failures": oom_failures,
        "failure_rate": round(failures / len(measured), 6) if measured else None,
        "truncated_pages": truncated,
        "truncation_rate": round(truncated / len(measured), 6) if measured else None,
        "total_page_latency_seconds": metric_summary(
            numeric_values(successes, "total_page_seconds")
        ),
        "inference_latency_seconds": metric_summary(
            numeric_values(successes, "inference_seconds")
        ),
        "time_to_first_token_seconds": metric_summary(
            numeric_values(successes, "time_to_first_token_seconds")
        ),
        "output_tokens_per_second": metric_summary(output_rates),
        "pages_per_hour": (
            round(len(successes) * 3600 / total_seconds, 4)
            if total_seconds > 0
            else None
        ),
        "peak_allocated_vram_mib": max(
            numeric_values(successes, "peak_allocated_vram_mib"), default=None
        ),
        "peak_reserved_vram_mib": max(
            numeric_values(successes, "peak_reserved_vram_mib"), default=None
        ),
    }


def build_summary(
    records_by_backend: dict[str, list[dict[str, Any]]],
    metadata_by_backend: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build backend and pixel-budget comparisons."""

    backends: dict[str, Any] = {}
    for backend, records in sorted(records_by_backend.items()):
        budgets = sorted({
            int(record["visual_pixel_budget"])
            for record in records
            if not record.get("is_warmup")
        })
        overall = summarize_records(records)
        by_budget = {
            str(budget): summarize_records([
                record for record in records
                if int(record["visual_pixel_budget"]) == budget
            ])
            for budget in budgets
        }
        metadata_value = metadata_by_backend.get(backend, {})
        overall["model_load_seconds"] = metadata_value.get("model_load_seconds")
        overall["server_startup_seconds"] = metadata_value.get("server_startup_seconds")
        overall["cpu_peak_rss_mib"] = metadata_value.get("cpu_peak_rss_mib")
        overall["slurm_max_rss"] = metadata_value.get("slurm_max_rss")
        overall["peak_gpu_memory_used_mib"] = metadata_value.get(
            "peak_gpu_memory_used_mib"
        )
        overall["server_out_of_memory"] = bool(
            metadata_value.get("server_out_of_memory")
        )
        overall["by_pixel_budget"] = by_budget
        backends[backend] = overall

    acceptance: dict[str, Any] = {}
    for backend, summary in backends.items():
        acceptance[backend] = {
            "no_out_of_memory_failures": (
                summary["out_of_memory_failures"] == 0
                and not summary["server_out_of_memory"]
            ),
            "median_warm_page_latency_at_most_30_seconds": (
                summary["total_page_latency_seconds"]["median"] is not None
                and summary["total_page_latency_seconds"]["median"] <= 30
            ),
            "truncation_rate_below_5_percent": (
                summary["truncation_rate"] is not None
                and summary["truncation_rate"] < 0.05
            ),
            "quality_review": None,
            "memory_headroom_review": None,
        }

    return {
        "schema_version": 1,
        "created_at": utc_now(),
        "prompt": PROMPT,
        "backends": backends,
        "acceptance_checks": acceptance,
        "manual_review_required": [
            "Faithful transcription versus plausible correction",
            "Missing handwritten fields",
            "Printed and handwritten text confusion",
            "French accents and proper nouns",
            "Reading order",
            "Repeated or invented passages",
            "Higher pixel budget improvement for small handwriting",
            "Comparison with the existing extraction",
        ],
    }


def format_value(value: Any, suffix: str = "") -> str:
    """Format an optional report value."""

    if value is None:
        return "n/a"
    return f"{value}{suffix}"


def create_markdown_report(summary: dict[str, Any]) -> str:
    """Render the combined summary as a compact review document."""

    lines = [
        "# Qwen3-VL Handwriting Benchmark",
        "",
        "Raw transcription is preserved in each backend's `raw_results.jsonl`. ",
        "Warm-up requests are present there but excluded from every table below.",
        "",
        "## Backend comparison",
        "",
        "| Backend | Pages | Failure rate | Truncation rate | Median page s | P90 page s | Max page s | Pages/hour | Median tok/s | Peak GPU MiB | CPU peak MiB | SLURM MaxRSS | Cold start s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for backend, data in summary["backends"].items():
        latency = data["total_page_latency_seconds"]
        token_rate = data["output_tokens_per_second"]
        cold_start = data.get("model_load_seconds")
        if cold_start is None:
            cold_start = data.get("server_startup_seconds")
        lines.append(
            f"| {backend} | {data['attempted_pages']} | "
            f"{format_value(data['failure_rate'])} | "
            f"{format_value(data['truncation_rate'])} | "
            f"{format_value(latency['median'])} | "
            f"{format_value(latency['p90'])} | {format_value(latency['maximum'])} | "
            f"{format_value(data['pages_per_hour'])} | "
            f"{format_value(token_rate['median'])} | "
            f"{format_value(data.get('peak_gpu_memory_used_mib'))} | "
            f"{format_value(data.get('cpu_peak_rss_mib'))} | "
            f"{format_value(data.get('slurm_max_rss'))} | "
            f"{format_value(cold_start)} |"
        )

    lines.extend(["", "## Pixel-budget comparison", ""])
    lines.extend([
        "| Backend | Pixel budget | Pages | Median page s | P90 page s | Pages/hour | Median tok/s | Failure rate | Truncation rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for backend, data in summary["backends"].items():
        for budget, budget_data in data["by_pixel_budget"].items():
            latency = budget_data["total_page_latency_seconds"]
            token_rate = budget_data["output_tokens_per_second"]
            lines.append(
                f"| {backend} | {budget} | {budget_data['attempted_pages']} | "
                f"{format_value(latency['median'])} | {format_value(latency['p90'])} | "
                f"{format_value(budget_data['pages_per_hour'])} | "
                f"{format_value(token_rate['median'])} | "
                f"{format_value(budget_data['failure_rate'])} | "
                f"{format_value(budget_data['truncation_rate'])} |"
            )

    lines.extend(["", "## Automated acceptance checks", ""])
    for backend, checks in summary["acceptance_checks"].items():
        lines.append(f"### {backend}")
        lines.append("")
        for name, passed in checks.items():
            label = name.replace("_", " ")
            if passed is True:
                value = "PASS"
            elif passed is False:
                value = "FAIL"
            else:
                value = "REVIEW"
            lines.append(f"- {label}: {value}")
        lines.append("")

    lines.extend(["## Manual review checklist", ""])
    lines.extend(f"- [ ] {item}" for item in summary["manual_review_required"])
    lines.extend([
        "",
        "The quality and memory-headroom criteria require human review. Do not "
        "treat the automated checks alone as approval for production use.",
        "",
    ])
    return "\n".join(lines)


def write_reports(run_dir: Path) -> dict[str, Any]:
    """Read available backend outputs and create combined reports."""

    root = run_dir.expanduser().resolve()
    records_by_backend: dict[str, list[dict[str, Any]]] = {}
    metadata_by_backend: dict[str, dict[str, Any]] = {}
    for backend in ("transformers", "vllm"):
        backend_dir = root / backend
        raw_path = backend_dir / "raw_results.jsonl"
        metadata_path = backend_dir / "run_metadata.json"
        if raw_path.is_file():
            records_by_backend[backend] = read_jsonl(raw_path)
        if metadata_path.is_file():
            metadata_by_backend[backend] = read_json_object(metadata_path)

    if not records_by_backend:
        raise FileNotFoundError(f"No backend raw results found under {root}")
    summary = build_summary(records_by_backend, metadata_by_backend)
    write_json(root / "summary.json", summary)
    (root / "report.md").write_text(
        create_markdown_report(summary), encoding="utf-8"
    )
    return summary


def record_job_metrics(
    backend_dir: Path,
    slurm_max_rss: str | None,
    gpu_samples: Path | None,
    server_log: Path | None,
) -> None:
    """Merge metrics that are only available from the SLURM wrapper."""

    metadata_path = backend_dir.expanduser().resolve() / "run_metadata.json"
    value = read_json_object(metadata_path)
    value["slurm_max_rss"] = slurm_max_rss or None
    if gpu_samples and gpu_samples.is_file():
        samples: list[float] = []
        for line in gpu_samples.read_text(encoding="utf-8").splitlines():
            try:
                samples.append(float(line.strip()))
            except ValueError:
                continue
        value["peak_gpu_memory_used_mib"] = max(samples, default=None)
        value["gpu_memory_sample_count"] = len(samples)
    if server_log and server_log.is_file():
        server_text = server_log.read_text(encoding="utf-8", errors="replace").lower()
        value["server_out_of_memory"] = (
            "out of memory" in server_text or "outofmemoryerror" in server_text
        )
    write_json(metadata_path, value)


def main() -> None:
    """Dispatch the requested benchmark operation."""

    args = parse_args()
    if args.command == "validate-manifest":
        manifest = load_manifest(
            args.manifest,
            min_pages=args.min_pages,
            max_pages=args.max_pages,
            check_files=not args.skip_pdf_check,
        )
        if not args.skip_pdf_check:
            validate_pdf_pages(manifest["pages"])
        print(f"Validated {len(manifest['pages'])} selected pages")
    elif args.command == "prepare-model":
        result = prepare_model(args.model, args.revision, args.output)
        print(result["snapshot_path"])
    elif args.command in {"transformers", "vllm"}:
        run_benchmark(args)
    elif args.command == "record-job-metrics":
        record_job_metrics(
            args.backend_dir,
            args.slurm_max_rss,
            args.gpu_samples,
            args.server_log,
        )
    elif args.command == "report":
        write_reports(args.run_dir)


if __name__ == "__main__":
    main()
