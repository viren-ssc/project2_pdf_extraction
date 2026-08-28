"""Benchmark Granite Vision on shared transcription and native chart tasks.

The faithful-transcription records use the same prompt, rendered page, client
pixel budget, output limit, and one-attempt policy as the Qwen and Chandra
comparison runs. Optional chart tasks are stored separately because short
structured outputs are not comparable to full-page transcription throughput.
"""

from __future__ import annotations

import argparse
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
    image_to_data_url,
    load_manifest,
    package_version,
    peak_cpu_rss_mib,
    read_json_object,
    record_job_metrics,
    render_pdf_page,
    resize_for_budget,
    utc_now,
    validate_pdf_pages,
    write_json,
)


MODEL_ID = "ibm-granite/granite-vision-4.1-4b"
DEFAULT_PIXEL_BUDGET = 1_300_000
DEFAULT_MAX_OUTPUT_TOKENS = 4096
DEFAULT_NATIVE_MAX_OUTPUT_TOKENS = 1024
DEFAULT_RENDER_DPI = 200
DEFAULT_REQUEST_TIMEOUT_SECONDS = 1800.0
FAITHFUL_TRANSCRIPTION_TASK = "faithful_transcription"
NATIVE_TASK_PROMPTS = {
    "chart_csv": (
        "<chart2csv>\n"
        "Extract the chart as valid CSV. Preserve exactly the labels, "
        "categories, dates, units, and values visible in the chart. Do not "
        "translate source text. Return CSV only, with no explanation or "
        "Markdown fence."
    ),
    "chart_summary": (
        "<chart2summary>\n"
        "Write a concise factual summary of the chart in English. Describe "
        "the main trend, important comparisons, and notable values. Do not "
        "invent values or translate proper labels visible in the chart."
    ),
    "image_summary": (
        "Describe this photograph in concise, factual English. Mention only "
        "clearly visible people, objects, actions, settings, and text that "
        "help explain the document. Preserve source text in its original "
        "language and do not translate proper names. Do not guess identities, "
        "location, date, intent, relationships, or demographic details. "
        "State uncertainty explicitly."
    ),
}


def positive_int(value: str) -> int:
    """Parse a strictly positive integer."""

    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Value must be a positive integer")
    return parsed


def parse_args() -> argparse.Namespace:
    """Parse validation, model preparation, inference, and metric commands."""

    parser = argparse.ArgumentParser(description="Benchmark Granite Vision.")
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate-manifest")
    validate.add_argument("--manifest", type=Path, required=True)
    validate.add_argument("--min-pages", type=positive_int, default=10)
    validate.add_argument("--max-pages", type=positive_int, default=20)
    validate.add_argument("--skip-pdf-check", action="store_true")
    validate.add_argument("--native-tasks", type=Path)

    prepare = commands.add_parser("prepare-model")
    prepare.add_argument("--model", default=MODEL_ID)
    prepare.add_argument("--revision")
    prepare.add_argument("--output", type=Path, required=True)

    run = commands.add_parser("vllm")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--native-tasks", type=Path)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--model-metadata", type=Path, required=True)
    run.add_argument("--base-url", required=True)
    run.add_argument("--api-key", required=True)
    run.add_argument("--model-id", default=MODEL_ID)
    run.add_argument(
        "--pixel-budget", type=positive_int, default=DEFAULT_PIXEL_BUDGET
    )
    run.add_argument(
        "--max-output-tokens",
        type=positive_int,
        default=DEFAULT_MAX_OUTPUT_TOKENS,
    )
    run.add_argument(
        "--native-max-output-tokens",
        type=positive_int,
        default=DEFAULT_NATIVE_MAX_OUTPUT_TOKENS,
    )
    run.add_argument("--render-dpi", type=positive_int, default=DEFAULT_RENDER_DPI)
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
    return parser.parse_args()


def prepare_model(
    model: str, revision: str | None, output: Path
) -> dict[str, Any]:
    """Resolve one immutable Hugging Face model snapshot."""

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
    write_json(output.expanduser().resolve(), metadata)
    return metadata


def load_native_tasks(
    path: Path | None, page_ids: set[str]
) -> list[dict[str, str]]:
    """Validate optional model-native tasks without loading evaluation truth."""

    if path is None:
        return []
    value = read_json_object(path.expanduser().resolve())
    raw_tasks = value.get("tasks")
    if not isinstance(raw_tasks, list):
        raise ValueError("Native task file field 'tasks' must be a list")

    tasks: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for index, raw_task in enumerate(raw_tasks, start=1):
        if not isinstance(raw_task, dict):
            raise ValueError(f"Native task {index} must be an object")
        page_id = raw_task.get("page_id")
        task_type = raw_task.get("task_type")
        if page_id not in page_ids:
            raise ValueError(f"Native task page is not in the manifest: {page_id}")
        if task_type not in NATIVE_TASK_PROMPTS:
            expected = ", ".join(sorted(NATIVE_TASK_PROMPTS))
            raise ValueError(
                f"Native task type must be one of {expected}: {task_type}"
            )
        identity = (str(page_id), str(task_type))
        if identity in seen:
            raise ValueError(
                f"Duplicate native task for {page_id}: {task_type}"
            )
        seen.add(identity)
        tasks.append({"page_id": str(page_id), "task_type": str(task_type)})
    return tasks


def create_openai_client(base_url: str, api_key: str, timeout_seconds: float) -> Any:
    """Create a client with no hidden request retries."""

    from openai import OpenAI

    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        max_retries=0,
        timeout=timeout_seconds,
    )


def run_page(
    client: Any,
    model_metadata: dict[str, Any],
    page: dict[str, Any],
    task_type: str,
    prompt: str,
    pixel_budget: int,
    max_output_tokens: int,
    render_dpi: int,
    is_warmup: bool,
) -> dict[str, Any]:
    """Render, resize, and run one deterministic Granite request."""

    record: dict[str, Any] = {
        "backend": "granite_vllm",
        "model_id": model_metadata.get("model_id"),
        "checkpoint_revision": model_metadata.get("checkpoint_revision"),
        "page_id": page["id"],
        "pdf_manifest_value": page["pdf_manifest_value"],
        "pdf_sha256": file_sha256(page["pdf_path"]),
        "page_number": page["page_number"],
        "category": page["category"],
        "language": page["language"],
        "notes": page["notes"],
        "task_type": task_type,
        "prompt": prompt,
        "is_warmup": is_warmup,
        "render_dpi": render_dpi,
        "visual_pixel_budget": pixel_budget,
        "max_output_tokens": max_output_tokens,
        "temperature": 0.0,
        "retry_count": 0,
        "started_at": utc_now(),
    }
    page_started = time.perf_counter()
    try:
        render_started = time.perf_counter()
        rendered = render_pdf_page(page["pdf_path"], page["page_number"], render_dpi)
        record["render_seconds"] = round(time.perf_counter() - render_started, 6)
        record["rendered_width"], record["rendered_height"] = rendered.size
        record["source_image_sha256"] = image_content_sha256(rendered)

        preprocess_started = time.perf_counter()
        image = resize_for_budget(rendered, pixel_budget)
        record["input_width"], record["input_height"] = image.size
        record["actual_input_pixels"] = image.width * image.height
        record["input_image_sha256"] = image_content_sha256(image)
        data_url = image_to_data_url(image)
        record["image_preprocess_seconds"] = round(
            time.perf_counter() - preprocess_started, 6
        )

        inference_started = time.perf_counter()
        first_token_at: float | None = None
        raw_parts: list[str] = []
        finish_reason: str | None = None
        usage = None
        stream = client.chat.completions.create(
            model=record["model_id"],
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt},
                ],
            }],
            temperature=0,
            max_tokens=max_output_tokens,
            stream=True,
            stream_options={"include_usage": True},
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

        inference_ended = time.perf_counter()
        inference_seconds = inference_ended - inference_started
        generation_seconds = (
            inference_ended - first_token_at
            if first_token_at is not None
            else inference_seconds
        )
        output_tokens = int(usage.completion_tokens) if usage else None
        record.update({
            "time_to_first_token_seconds": (
                round(first_token_at - inference_started, 6)
                if first_token_at is not None
                else None
            ),
            "generation_seconds": round(generation_seconds, 6),
            "inference_seconds": round(inference_seconds, 6),
            "input_tokens": int(usage.prompt_tokens) if usage else None,
            "output_tokens": output_tokens,
            "output_tokens_per_second": (
                round(output_tokens / inference_seconds, 6)
                if output_tokens is not None and inference_seconds > 0
                else None
            ),
            "termination_reason": finish_reason or "unknown",
            "truncated": finish_reason == "length",
            "raw_output": "".join(raw_parts),
            "error": None,
        })
    except Exception as error:
        record.update({
            "raw_output": "",
            "output_tokens": 0,
            "termination_reason": "error",
            "truncated": False,
            "error": exception_details(error),
        })
    record["total_page_seconds"] = round(time.perf_counter() - page_started, 6)
    record["finished_at"] = utc_now()
    return record


def finalize_run_metadata(
    metadata: dict[str, Any],
    expected_counts: dict[str, int],
    measured_counts: dict[str, int],
    failure_counts: dict[str, int],
    warmup_requests: int,
    warmup_failures: int,
    loop_completed: bool,
) -> None:
    """Finalize exact task counts without hiding partial execution."""

    metadata["expected_measured_requests_by_task"] = expected_counts
    metadata["measured_requests_by_task"] = measured_counts
    metadata["failed_measured_requests_by_task"] = failure_counts
    metadata["expected_measured_requests"] = sum(expected_counts.values())
    metadata["measured_requests"] = sum(measured_counts.values())
    metadata["failed_measured_requests"] = sum(failure_counts.values())
    metadata["warmup_requests"] = warmup_requests
    metadata["failed_warmup_requests"] = warmup_failures
    metadata["process_peak_rss_mib"] = peak_cpu_rss_mib()
    metadata["finished_at"] = utc_now()
    counts_complete = expected_counts == measured_counts and warmup_requests == 1
    if metadata.get("benchmark_status") == "running":
        if not loop_completed or not counts_complete:
            metadata["benchmark_status"] = "incomplete"
        elif sum(failure_counts.values()) or warmup_failures:
            metadata["benchmark_status"] = "completed_with_failures"
        else:
            metadata["benchmark_status"] = "success"
        metadata["completed"] = bool(
            loop_completed
            and counts_complete
            and not sum(failure_counts.values())
            and not warmup_failures
        )


def run_benchmark(args: argparse.Namespace) -> None:
    """Run a warm-up, shared transcription, and optional native tasks."""

    if args.request_timeout_seconds <= 0:
        raise ValueError("--request-timeout-seconds must be positive")
    manifest = load_manifest(args.manifest, args.min_pages, args.max_pages)
    pages = manifest["pages"]
    page_by_id = {str(page["id"]): page for page in pages}
    native_tasks = load_native_tasks(args.native_tasks, set(page_by_id))
    model_metadata = read_json_object(args.model_metadata)
    if model_metadata.get("model_id") != args.model_id:
        raise ValueError("Model metadata does not match --model-id")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "raw_results.jsonl"
    metadata_path = output_dir / "run_metadata.json"
    if raw_path.exists() or metadata_path.exists():
        raise FileExistsError(f"Granite output already exists: {output_dir}")

    expected_counts = {FAITHFUL_TRANSCRIPTION_TASK: len(pages)}
    for task in native_tasks:
        task_type = task["task_type"]
        expected_counts[task_type] = expected_counts.get(task_type, 0) + 1
    measured_counts = {task_type: 0 for task_type in expected_counts}
    failure_counts = {task_type: 0 for task_type in expected_counts}
    metadata: dict[str, Any] = {
        "backend": "granite_vllm",
        "benchmark_status": "running",
        "completed": False,
        "started_at": utc_now(),
        "model": model_metadata,
        "manifest_path": str(args.manifest.expanduser().resolve()),
        "manifest_sha256": file_sha256(args.manifest.expanduser().resolve()),
        "native_tasks_path": (
            str(args.native_tasks.expanduser().resolve())
            if args.native_tasks
            else None
        ),
        "native_tasks_sha256": (
            file_sha256(args.native_tasks.expanduser().resolve())
            if args.native_tasks
            else None
        ),
        "page_count": len(pages),
        "render_dpi": args.render_dpi,
        "visual_pixel_budget": args.pixel_budget,
        "max_output_tokens": args.max_output_tokens,
        "native_max_output_tokens": args.native_max_output_tokens,
        "prompt": FAITHFUL_TRANSCRIPTION_PROMPT,
        "generation_settings": {
            "temperature": 0.0,
            "openai_sdk_max_retries": 0,
            "attempts_per_task": 1,
            "vllm_use_flashinfer_sampler": os.environ.get(
                "VLLM_USE_FLASHINFER_SAMPLER"
            ),
        },
        "server_startup_seconds": (
            float(os.environ["VLLM_SERVER_STARTUP_SECONDS"])
            if os.environ.get("VLLM_SERVER_STARTUP_SECONDS")
            else None
        ),
        "environment": collect_environment(),
        "vllm_version": package_version("vllm"),
    }
    write_json(metadata_path, metadata)
    client = create_openai_client(
        args.base_url, args.api_key, args.request_timeout_seconds
    )
    warmup_requests = 0
    warmup_failures = 0
    loop_completed = False
    try:
        requests = [
            (
                pages[0],
                FAITHFUL_TRANSCRIPTION_TASK,
                FAITHFUL_TRANSCRIPTION_PROMPT,
                args.max_output_tokens,
                True,
            ),
            *((
                page,
                FAITHFUL_TRANSCRIPTION_TASK,
                FAITHFUL_TRANSCRIPTION_PROMPT,
                args.max_output_tokens,
                False,
            ) for page in pages),
            *((
                page_by_id[task["page_id"]],
                task["task_type"],
                NATIVE_TASK_PROMPTS[task["task_type"]],
                args.native_max_output_tokens,
                False,
            ) for task in native_tasks),
        ]
        for page, task_type, prompt, output_limit, is_warmup in requests:
            record = run_page(
                client,
                model_metadata,
                page,
                task_type,
                prompt,
                args.pixel_budget,
                output_limit,
                args.render_dpi,
                is_warmup,
            )
            append_jsonl(raw_path, record)
            if is_warmup:
                warmup_requests += 1
                warmup_failures += int(bool(record["error"]))
            else:
                measured_counts[task_type] += 1
                failure_counts[task_type] += int(bool(record["error"]))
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
            expected_counts,
            measured_counts,
            failure_counts,
            warmup_requests,
            warmup_failures,
            loop_completed,
        )
        write_json(metadata_path, metadata)

    if not metadata["completed"]:
        raise RuntimeError("Granite benchmark completed with failed requests")


def main() -> None:
    """Dispatch the selected Granite benchmark command."""

    args = parse_args()
    if args.command == "validate-manifest":
        manifest = load_manifest(
            args.manifest,
            args.min_pages,
            args.max_pages,
            check_files=not args.skip_pdf_check,
        )
        if not args.skip_pdf_check:
            validate_pdf_pages(manifest["pages"])
        load_native_tasks(
            args.native_tasks,
            {str(page["id"]) for page in manifest["pages"]},
        )
        print(f"Validated {len(manifest['pages'])} selected pages")
    elif args.command == "prepare-model":
        metadata = prepare_model(args.model, args.revision, args.output)
        print(metadata["model_path"])
    elif args.command == "vllm":
        run_benchmark(args)
    elif args.command == "record-job-metrics":
        record_job_metrics(
            args.backend_dir,
            args.slurm_max_rss,
            args.gpu_samples,
            args.server_log,
            args.job_exit_code,
        )


if __name__ == "__main__":
    main()
