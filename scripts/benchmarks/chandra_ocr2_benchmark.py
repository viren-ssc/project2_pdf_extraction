"""Benchmark Chandra OCR 2 on the existing page-selection manifest.

The runner keeps Chandra separate from the production extraction pipeline. It
uses the model's official OCR layout prompt and preprocessing while preserving
the source render, every generation attempt, and the parsed Markdown output.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from pathlib import Path
from typing import Any

from qwen3_vl_handwriting_benchmark import (
    PROMPT as FAITHFUL_TRANSCRIPTION_PROMPT,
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
    resize_for_budget,
    utc_now,
    write_json,
)


MODEL_ID = "datalab-to/chandra-ocr-2"
MODEL_REVISION = "af93b47dba1b47b6640c86ccf487ed2260ab9a09"
DEFAULT_MAX_OUTPUT_TOKENS = 12_384
DEFAULT_RENDER_DPI = 200
DEFAULT_MAX_RETRIES = 6
OCR_LAYOUT_PROMPT_TYPE = "ocr_layout"
FAITHFUL_TRANSCRIPTION_PROMPT_TYPE = "faithful_transcription"
PROMPT_TYPES = {
    OCR_LAYOUT_PROMPT_TYPE,
    FAITHFUL_TRANSCRIPTION_PROMPT_TYPE,
}
DEFAULT_REQUEST_TIMEOUT_SECONDS = 1800.0


def positive_int(value: str) -> int:
    """Parse a strictly positive CLI integer."""

    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Value must be a positive integer")
    return parsed


def nonnegative_int(value: str) -> int:
    """Parse a CLI integer that permits zero."""

    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("Value must be a nonnegative integer")
    return parsed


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
    run.add_argument(
        "--max-output-tokens", type=positive_int, default=DEFAULT_MAX_OUTPUT_TOKENS
    )
    run.add_argument("--max-retries", type=nonnegative_int, default=DEFAULT_MAX_RETRIES)
    run.add_argument("--render-dpi", type=positive_int, default=DEFAULT_RENDER_DPI)
    run.add_argument(
        "--prompt-type",
        choices=sorted(PROMPT_TYPES),
        default=OCR_LAYOUT_PROMPT_TYPE,
    )
    run.add_argument(
        "--pixel-budget",
        type=positive_int,
        help=(
            "Resize the rendered page to this shared client-side pixel budget. "
            "If omitted, use Chandra's native scale_to_fit preprocessing."
        ),
    )
    run.add_argument("--min-pages", type=positive_int, default=10)
    run.add_argument("--max-pages", type=positive_int, default=20)
    run.add_argument(
        "--request-timeout-seconds",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT_SECONDS,
    )

    metrics = commands.add_parser("record-job-metrics")
    metrics.add_argument("--backend-dir", type=Path, required=True)
    metrics.add_argument("--slurm-max-rss")
    metrics.add_argument("--gpu-samples", type=Path)
    metrics.add_argument("--server-log", type=Path)
    metrics.add_argument("--job-exit-code", type=int)
    metrics.add_argument("--comparison-exit-code", type=int)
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
    """Send one request and retain timing, failure, and unmodified output."""

    from chandra.model.vllm import image_to_base64

    started = time.perf_counter()
    try:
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
            "error": None,
        }
    except Exception as error:
        return {
            "raw_output": "",
            "output_tokens": 0,
            "inference_seconds": round(time.perf_counter() - started, 6),
            "finish_reason": "error",
            "repetition_detected": False,
            "temperature": temperature,
            "top_p": top_p,
            "error": exception_details(error),
        }


def run_generation_attempts(
    client: Any,
    model_id: str,
    image: Any,
    prompt: str,
    max_output_tokens: int,
    max_retries: int,
) -> list[dict[str, Any]]:
    """Run Chandra's bounded repetition and request-failure retry policy."""

    attempts = []
    for attempt_index in range(max_retries + 1):
        temperature = min(0.2 * attempt_index, 0.8)
        top_p = 0.1 if attempt_index == 0 else 0.95
        attempt = generate_attempt(
            client,
            model_id,
            image,
            prompt,
            max_output_tokens,
            temperature,
            top_p,
        )
        attempt["attempt"] = attempt_index + 1
        attempts.append(attempt)
        if not attempt["error"] and not attempt["repetition_detected"]:
            break
        if attempt["error"] and attempt_index < max_retries:
            time.sleep(2 * (attempt_index + 1))
    return attempts


def run_page(
    client: Any,
    model_id: str,
    page: dict[str, Any],
    prompt: str,
    prompt_type: str,
    max_output_tokens: int,
    max_retries: int,
    render_dpi: int,
    pixel_budget: int | None,
    is_warmup: bool,
) -> dict[str, Any]:
    """Render and OCR one page using shared or Chandra-native preprocessing."""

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
        "prompt_type": prompt_type,
        "prompt": prompt,
        "visual_pixel_budget": pixel_budget,
        "image_preprocess_scope": (
            "shared_client_pixel_budget" if pixel_budget else "chandra_scale_to_fit"
        ),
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
        prepared_image = (
            resize_for_budget(source_image, pixel_budget)
            if pixel_budget is not None
            else scale_to_fit(source_image)
        )
        record["image_preprocess_seconds"] = round(
            time.perf_counter() - preprocess_started, 6
        )
        record["input_width"] = prepared_image.width
        record["input_height"] = prepared_image.height
        record["actual_input_pixels"] = prepared_image.width * prepared_image.height
        record["input_image_sha256"] = image_content_sha256(prepared_image)

        attempts = run_generation_attempts(
            client,
            model_id,
            prepared_image,
            prompt,
            max_output_tokens,
            max_retries,
        )

        final_attempt = attempts[-1]
        record["attempts"] = attempts
        record["attempt_count"] = len(attempts)
        record["retry_count"] = len(attempts) - 1
        record["raw_output"] = final_attempt["raw_output"]
        record["markdown"] = (
            parse_markdown(final_attempt["raw_output"])
            if prompt_type == OCR_LAYOUT_PROMPT_TYPE
            else final_attempt["raw_output"]
        )
        record["output_tokens"] = final_attempt["output_tokens"]
        record["all_attempt_output_tokens"] = sum(
            attempt["output_tokens"] for attempt in attempts
        )
        record["inference_seconds"] = final_attempt["inference_seconds"]
        record["output_tokens_per_second"] = (
            round(
                final_attempt["output_tokens"]
                / final_attempt["inference_seconds"],
                6,
            )
            if final_attempt["inference_seconds"]
            else None
        )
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


def finalize_run_metadata(
    metadata: dict[str, Any],
    expected_measured_requests: int,
    measured_requests: int,
    warmup_requests: int,
    failures: int,
    warmup_failures: int,
    loop_completed: bool,
) -> None:
    """Finalize counts without turning partial or interrupted runs into success."""

    metadata["process_peak_rss_mib"] = peak_cpu_rss_mib()
    metadata["measured_requests"] = measured_requests
    metadata["warmup_requests"] = warmup_requests
    metadata["expected_measured_requests"] = expected_measured_requests
    metadata["expected_warmup_requests"] = 1
    metadata["failed_measured_requests"] = failures
    metadata["failed_warmup_requests"] = warmup_failures
    metadata["finished_at"] = utc_now()
    counts_complete = (
        measured_requests == expected_measured_requests and warmup_requests == 1
    )
    if metadata["benchmark_status"] == "running":
        if not loop_completed or not counts_complete:
            metadata["benchmark_status"] = "incomplete"
        elif failures or warmup_failures:
            metadata["benchmark_status"] = "completed_with_failures"
        else:
            metadata["benchmark_status"] = "success"
        metadata["completed"] = (
            loop_completed
            and counts_complete
            and failures == 0
            and warmup_failures == 0
        )


def create_openai_client(base_url: str, api_key: str, timeout_seconds: float) -> Any:
    """Create one client without hidden retries that would distort attempt counts."""

    from openai import OpenAI

    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        max_retries=0,
        timeout=timeout_seconds,
    )


def run_benchmark(args: argparse.Namespace) -> None:
    """Run a warm-up followed by one measured Chandra request per page."""

    from chandra.prompts import PROMPT_MAPPING
    if args.request_timeout_seconds <= 0:
        raise ValueError("--request-timeout-seconds must be positive")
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

    if args.prompt_type == OCR_LAYOUT_PROMPT_TYPE:
        prompt = PROMPT_MAPPING[OCR_LAYOUT_PROMPT_TYPE]
    else:
        prompt = FAITHFUL_TRANSCRIPTION_PROMPT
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
        "prompt_type": args.prompt_type,
        "prompt": prompt,
        "visual_pixel_budget": args.pixel_budget,
        "image_preprocess_scope": (
            "shared_client_pixel_budget"
            if args.pixel_budget
            else "chandra_scale_to_fit"
        ),
        "max_output_tokens": args.max_output_tokens,
        "max_retries": args.max_retries,
        "request_timeout_seconds": args.request_timeout_seconds,
        "generation_settings": {
            "initial_temperature": 0.0,
            "initial_top_p": 0.1,
            "retry_temperature_increment": 0.2,
            "retry_top_p": 0.95,
            "openai_sdk_max_retries": 0,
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
    client = create_openai_client(
        args.base_url,
        args.api_key,
        args.request_timeout_seconds,
    )
    failures = 0
    warmup_failures = 0
    measured_requests = 0
    warmup_requests = 0
    loop_completed = False
    try:
        pages = manifest["pages"]
        requests = [(pages[0], True), *((page, False) for page in pages)]
        for page, is_warmup in requests:
            record = run_page(
                client,
                args.model_id,
                page,
                prompt,
                args.prompt_type,
                args.max_output_tokens,
                args.max_retries,
                args.render_dpi,
                args.pixel_budget,
                is_warmup,
            )
            append_jsonl(raw_path, record)
            if is_warmup:
                warmup_requests += 1
            else:
                measured_requests += 1
            if record["error"]:
                if is_warmup:
                    warmup_failures += 1
                else:
                    failures += 1
        loop_completed = True
    except BaseException as error:
        metadata["benchmark_status"] = (
            "interrupted" if isinstance(error, KeyboardInterrupt) else "fatal_error"
        )
        metadata["fatal_error"] = exception_details(error)
        raise
    finally:
        finalize_run_metadata(
            metadata,
            len(manifest["pages"]),
            measured_requests,
            warmup_requests,
            failures,
            warmup_failures,
            loop_completed,
        )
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
    if metadata_path.is_file():
        metadata = read_json_object(metadata_path)
    else:
        model_metadata_path = backend_dir / "model_metadata.json"
        model_metadata = (
            read_json_object(model_metadata_path)
            if model_metadata_path.is_file()
            else {}
        )
        metadata = {
            "backend": "chandra_vllm",
            "benchmark_status": "worker_startup_failure",
            "completed": False,
            "started_at": None,
            "finished_at": utc_now(),
            "model": model_metadata,
            "fatal_error": {
                "type": "WorkerStartupError",
                "message": "Worker exited before the benchmark client initialized",
                "out_of_memory": False,
            },
        }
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
    metadata["comparison_exit_code"] = args.comparison_exit_code
    if args.job_exit_code not in (None, 0):
        comparison_only_failure = (
            metadata.get("benchmark_status") == "success"
            and metadata.get("completed") is True
            and args.comparison_exit_code not in (None, 0)
        )
        if comparison_only_failure:
            metadata["wrapper_status"] = "comparison_failure"
        else:
            metadata["completed"] = False
        if (
            not comparison_only_failure
            and metadata.get("benchmark_status") in {None, "running", "success"}
        ):
            interrupted = args.job_exit_code in {130, 143}
            metadata["benchmark_status"] = (
                "interrupted" if interrupted else "worker_failure"
            )
            metadata["fatal_error"] = {
                "type": "WorkerInterrupted" if interrupted else "WorkerFailure",
                "message": f"Worker wrapper exited with status {args.job_exit_code}",
                "out_of_memory": False,
                "wrapper_exit_code": args.job_exit_code,
            }
    elif args.job_exit_code == 0:
        metadata["wrapper_status"] = "success"
    if args.server_log and args.server_log.is_file():
        server_bytes = args.server_log.read_bytes()
        metadata["server_log_sha256"] = hashlib.sha256(server_bytes).hexdigest()
        server_text = server_bytes.decode("utf-8", errors="replace").lower()
        metadata["server_out_of_memory"] = (
            "out of memory" in server_text or "outofmemoryerror" in server_text
        )
        if metadata["server_out_of_memory"]:
            metadata["completed"] = False
            metadata["benchmark_status"] = "server_out_of_memory"
            fatal_error = metadata.get("fatal_error") or {}
            fatal_error.update({
                "type": "ServerOutOfMemoryError",
                "message": "The vLLM server log contains an out-of-memory error",
                "out_of_memory": True,
            })
            metadata["fatal_error"] = fatal_error
    metadata["wrapper_finalized"] = True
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
