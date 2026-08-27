"""Benchmark Chandra OCR 2 on the existing page-selection manifest.

The runner keeps Chandra separate from the production extraction pipeline. It
uses the model's official OCR layout prompt and preprocessing while preserving
the source render, every generation attempt, and the parsed Markdown output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from qwen3_vl_handwriting_benchmark import (
    append_jsonl,
    collect_environment,
    exception_details,
    file_sha256,
    image_content_sha256,
    load_manifest,
    package_version,
    peak_cpu_rss_mib,
    read_json_object,
    render_pdf_page,
    utc_now,
    write_json,
)


MODEL_ID = "datalab-to/chandra-ocr-2"
MODEL_REVISION = "af93b47dba1b47b6640c86ccf487ed2260ab9a09"
DEFAULT_MAX_OUTPUT_TOKENS = 12_384
DEFAULT_RENDER_DPI = 200
DEFAULT_MAX_RETRIES = 6
PROMPT_TYPE = "ocr_layout"


def parse_args() -> argparse.Namespace:
    """Parse a validation, preparation, benchmark, or metrics command."""

    parser = argparse.ArgumentParser(description="Benchmark Chandra OCR 2.")
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate-manifest")
    validate.add_argument("--manifest", type=Path, required=True)
    validate.add_argument("--min-pages", type=int, default=10)
    validate.add_argument("--max-pages", type=int, default=20)
    validate.add_argument("--skip-pdf-check", action="store_true")

    prepare = commands.add_parser("prepare-model")
    prepare.add_argument("--model", default=MODEL_ID)
    prepare.add_argument("--revision", default=MODEL_REVISION)
    prepare.add_argument("--output", type=Path, required=True)

    run = commands.add_parser("vllm")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--model-metadata", type=Path, required=True)
    run.add_argument("--base-url", required=True)
    run.add_argument("--api-key", required=True)
    run.add_argument("--model-id", default=MODEL_ID)
    run.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    run.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    run.add_argument("--render-dpi", type=int, default=DEFAULT_RENDER_DPI)
    run.add_argument("--min-pages", type=int, default=10)
    run.add_argument("--max-pages", type=int, default=20)

    metrics = commands.add_parser("record-job-metrics")
    metrics.add_argument("--backend-dir", type=Path, required=True)
    metrics.add_argument("--slurm-max-rss")
    metrics.add_argument("--gpu-samples", type=Path)
    metrics.add_argument("--server-log", type=Path)
    metrics.add_argument("--job-exit-code", type=int)
    return parser.parse_args()


def prepare_model(model: str, revision: str, output: Path) -> dict[str, Any]:
    """Resolve one exact Hugging Face snapshot and record its provenance."""

    from huggingface_hub import model_info, snapshot_download

    info = model_info(model, revision=revision)
    resolved_revision = str(info.sha)
    model_path = Path(
        snapshot_download(repo_id=model, revision=resolved_revision)
    ).resolve()
    metadata = {
        "model_id": model,
        "requested_revision": revision,
        "checkpoint_revision": resolved_revision,
        "model_path": str(model_path),
        "prepared_at": utc_now(),
    }
    write_json(output, metadata)
    return metadata


def repeated_output(text: str) -> bool:
    """Use Chandra's own repeat detector for retry and reporting decisions."""

    from chandra.model.util import detect_repeat_token

    return bool(
        detect_repeat_token(text)
        or (len(text) > 50 and detect_repeat_token(text, cut_from_end=50))
    )


def generate_attempt(
    client: Any,
    model_id: str,
    image: Any,
    prompt: str,
    max_output_tokens: int,
    temperature: float,
    top_p: float,
) -> dict[str, Any]:
    """Send one request and retain timing, finish reason, and unmodified output."""

    from chandra.model.vllm import image_to_base64

    started = time.perf_counter()
    completion = client.chat.completions.create(
        model=model_id,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image_to_base64(image)}"
                    },
                },
                {"type": "text", "text": prompt},
            ],
        }],
        max_tokens=max_output_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    elapsed = time.perf_counter() - started
    choice = completion.choices[0]
    output = choice.message.content or ""
    output_tokens = int(completion.usage.completion_tokens or 0)
    return {
        "raw_output": output,
        "output_tokens": output_tokens,
        "inference_seconds": round(elapsed, 6),
        "finish_reason": choice.finish_reason or "unknown",
        "repetition_detected": repeated_output(output),
        "temperature": temperature,
        "top_p": top_p,
    }


def run_page(
    client: Any,
    model_id: str,
    page: dict[str, Any],
    prompt: str,
    max_output_tokens: int,
    max_retries: int,
    render_dpi: int,
    is_warmup: bool,
) -> dict[str, Any]:
    """Render and OCR one selected page using Chandra's native preprocessing."""

    from chandra.model.util import scale_to_fit
    from chandra.output import parse_markdown

    record: dict[str, Any] = {
        "backend": "chandra_vllm",
        "model_id": model_id,
        "page_id": page["id"],
        "pdf_manifest_value": page["pdf_manifest_value"],
        "pdf_sha256": file_sha256(page["pdf_path"]),
        "page_number": page["page_number"],
        "category": page["category"],
        "language": page["language"],
        "notes": page["notes"],
        "is_warmup": is_warmup,
        "render_dpi": render_dpi,
        "prompt_type": PROMPT_TYPE,
        "prompt": prompt,
        "max_output_tokens": max_output_tokens,
        "max_retries": max_retries,
        "started_at": utc_now(),
    }
    page_started = time.perf_counter()
    try:
        render_started = time.perf_counter()
        source_image = render_pdf_page(
            page["pdf_path"], page["page_number"], render_dpi
        )
        record["render_seconds"] = round(time.perf_counter() - render_started, 6)
        record["source_width"] = source_image.width
        record["source_height"] = source_image.height
        record["source_image_sha256"] = image_content_sha256(source_image)

        preprocess_started = time.perf_counter()
        prepared_image = scale_to_fit(source_image)
        record["image_preprocess_seconds"] = round(
            time.perf_counter() - preprocess_started, 6
        )
        record["input_width"] = prepared_image.width
        record["input_height"] = prepared_image.height
        record["actual_input_pixels"] = prepared_image.width * prepared_image.height
        record["input_image_sha256"] = image_content_sha256(prepared_image)

        attempts = []
        for attempt_index in range(max_retries + 1):
            temperature = min(0.2 * attempt_index, 0.8)
            top_p = 0.1 if attempt_index == 0 else 0.95
            try:
                attempt = generate_attempt(
                    client,
                    model_id,
                    prepared_image,
                    prompt,
                    max_output_tokens,
                    temperature,
                    top_p,
                )
                attempt["error"] = None
            except Exception as error:
                attempt = {
                    "raw_output": "",
                    "output_tokens": 0,
                    "inference_seconds": None,
                    "finish_reason": "error",
                    "repetition_detected": False,
                    "temperature": temperature,
                    "top_p": top_p,
                    "error": exception_details(error),
                }
            attempt["attempt"] = attempt_index + 1
            attempts.append(attempt)
            if not attempt["error"] and not attempt["repetition_detected"]:
                break
            if attempt["error"] and attempt_index < max_retries:
                time.sleep(2 * (attempt_index + 1))

        final_attempt = attempts[-1]
        record["attempts"] = attempts
        record["attempt_count"] = len(attempts)
        record["retry_count"] = len(attempts) - 1
        record["raw_output"] = final_attempt["raw_output"]
        record["markdown"] = parse_markdown(final_attempt["raw_output"])
        record["output_tokens"] = final_attempt["output_tokens"]
        record["all_attempt_output_tokens"] = sum(
            attempt["output_tokens"] for attempt in attempts
        )
        record["inference_seconds"] = final_attempt["inference_seconds"]
        record["all_attempt_inference_seconds"] = round(
            sum(
                attempt["inference_seconds"] or 0
                for attempt in attempts
            ),
            6,
        )
        record["termination_reason"] = final_attempt["finish_reason"]
        record["truncated"] = final_attempt["finish_reason"] == "length"
        record["repetition_detected"] = final_attempt["repetition_detected"]
        record["error"] = final_attempt["error"]
    except Exception as error:
        record.update({
            "raw_output": "",
            "markdown": "",
            "output_tokens": 0,
            "termination_reason": "error",
            "truncated": False,
            "repetition_detected": False,
            "error": exception_details(error),
        })
    record["total_page_seconds"] = round(time.perf_counter() - page_started, 6)
    record["finished_at"] = utc_now()
    return record


def run_benchmark(args: argparse.Namespace) -> None:
    """Run a warm-up followed by one measured Chandra request per page."""

    from chandra.prompts import PROMPT_MAPPING
    from openai import OpenAI

    manifest = load_manifest(args.manifest, args.min_pages, args.max_pages)
    model_metadata = read_json_object(args.model_metadata)
    if model_metadata.get("model_id") != args.model_id:
        raise ValueError("Model metadata does not match --model-id")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "raw_results.jsonl"
    metadata_path = output_dir / "run_metadata.json"
    if raw_path.exists() or metadata_path.exists():
        raise FileExistsError(f"Chandra output already exists: {output_dir}")

    prompt = PROMPT_MAPPING[PROMPT_TYPE]
    metadata: dict[str, Any] = {
        "backend": "chandra_vllm",
        "benchmark_status": "running",
        "completed": False,
        "started_at": utc_now(),
        "model": model_metadata,
        "manifest_path": str(args.manifest.expanduser().resolve()),
        "manifest_sha256": file_sha256(args.manifest.expanduser().resolve()),
        "page_count": len(manifest["pages"]),
        "render_dpi": args.render_dpi,
        "prompt_type": PROMPT_TYPE,
        "prompt": prompt,
        "max_output_tokens": args.max_output_tokens,
        "max_retries": args.max_retries,
        "generation_settings": {
            "initial_temperature": 0.0,
            "initial_top_p": 0.1,
            "retry_temperature_increment": 0.2,
            "retry_top_p": 0.95,
        },
        "server_startup_seconds": (
            float(os.environ["VLLM_SERVER_STARTUP_SECONDS"])
            if os.environ.get("VLLM_SERVER_STARTUP_SECONDS")
            else None
        ),
        "environment": collect_environment(),
        "chandra_ocr_version": package_version("chandra-ocr"),
    }
    write_json(metadata_path, metadata)
    client = OpenAI(api_key=args.api_key, base_url=args.base_url)
    failures = 0
    warmup_failures = 0
    try:
        pages = manifest["pages"]
        requests = [(pages[0], True), *((page, False) for page in pages)]
        for page, is_warmup in requests:
            record = run_page(
                client,
                args.model_id,
                page,
                prompt,
                args.max_output_tokens,
                args.max_retries,
                args.render_dpi,
                is_warmup,
            )
            append_jsonl(raw_path, record)
            if record["error"]:
                if is_warmup:
                    warmup_failures += 1
                else:
                    failures += 1
    except Exception as error:
        metadata["benchmark_status"] = "fatal_error"
        metadata["fatal_error"] = exception_details(error)
        raise
    finally:
        metadata["process_peak_rss_mib"] = peak_cpu_rss_mib()
        metadata["measured_requests"] = len(manifest["pages"])
        metadata["failed_measured_requests"] = failures
        metadata["failed_warmup_requests"] = warmup_failures
        metadata["finished_at"] = utc_now()
        if metadata["benchmark_status"] != "fatal_error":
            metadata["benchmark_status"] = (
                "completed_with_failures"
                if failures or warmup_failures
                else "success"
            )
            metadata["completed"] = failures == 0 and warmup_failures == 0
        write_json(metadata_path, metadata)
    if failures or warmup_failures:
        raise RuntimeError(
            "Chandra had "
            f"{failures} measured and {warmup_failures} warm-up request failures"
        )


def record_job_metrics(args: argparse.Namespace) -> None:
    """Attach allocation metrics after the worker has stopped its server."""

    backend_dir = args.backend_dir.expanduser().resolve()
    metadata_path = backend_dir / "run_metadata.json"
    metadata = read_json_object(metadata_path)
    if args.gpu_samples and args.gpu_samples.is_file():
        values = []
        for line in args.gpu_samples.read_text(encoding="utf-8").splitlines():
            try:
                values.append(float(line.strip()))
            except ValueError:
                continue
        metadata["sampled_peak_gpu_memory_mib"] = max(values) if values else None
    metadata["slurm_max_rss"] = args.slurm_max_rss or None
    metadata["wrapper_exit_code"] = args.job_exit_code
    if args.server_log and args.server_log.is_file():
        metadata["server_log_sha256"] = hashlib.sha256(
            args.server_log.read_bytes()
        ).hexdigest()
    write_json(metadata_path, metadata)


def main() -> None:
    """Dispatch the selected command."""

    args = parse_args()
    if args.command == "validate-manifest":
        load_manifest(
            args.manifest,
            args.min_pages,
            args.max_pages,
            check_files=not args.skip_pdf_check,
        )
    elif args.command == "prepare-model":
        metadata = prepare_model(args.model, args.revision, args.output)
        print(metadata["model_path"])
    elif args.command == "vllm":
        run_benchmark(args)
    elif args.command == "record-job-metrics":
        record_job_metrics(args)


if __name__ == "__main__":
    main()
