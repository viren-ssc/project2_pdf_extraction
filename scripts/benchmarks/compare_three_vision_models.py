"""Compare fair Qwen, Chandra, and Granite full-page vision runs."""

from __future__ import annotations

import argparse
import math
import re
import statistics
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from qwen3_vl_handwriting_benchmark import (
    PROMPT,
    read_json_object,
    read_jsonl,
    write_json,
)


PIXEL_BUDGET = 1_300_000
MAX_OUTPUT_TOKENS = 4096
RENDER_DPI = 200
FAITHFUL_TASK = "faithful_transcription"
MODEL_LABELS = {
    "qwen": "Qwen3-VL-8B",
    "chandra": "Chandra OCR 2",
    "granite": "Granite Vision 4.1 4B",
}


def parse_args() -> argparse.Namespace:
    """Parse three result directories and an optional evaluation truth file."""

    parser = argparse.ArgumentParser(description="Compare three vision models.")
    parser.add_argument("--qwen-dir", type=Path, required=True)
    parser.add_argument("--chandra-dir", type=Path, required=True)
    parser.add_argument("--granite-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path)
    return parser.parse_args()


def measured(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Exclude warm-up requests."""

    return [record for record in records if not record.get("is_warmup")]


def select_fair_records(
    model: str, records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Select only the common one-attempt full-page transcription workload."""

    selected = measured(records)
    if model == "qwen":
        return [
            record
            for record in selected
            if int(record.get("visual_pixel_budget") or 0) == PIXEL_BUDGET
        ]
    if model == "granite":
        return [
            record
            for record in selected
            if record.get("task_type") == FAITHFUL_TASK
        ]
    return selected


def output_text(model: str, record: dict[str, Any]) -> str:
    """Return the unmodified output field used by the common task."""

    if model == "qwen":
        return str(record.get("raw_transcription") or "")
    return str(record.get("raw_output") or "")


def percentile(values: list[float], fraction: float) -> float | None:
    """Calculate an interpolated percentile for a non-empty metric list."""

    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(ordered[lower], 6)
    value = (
        ordered[lower] * (upper - position)
        + ordered[upper] * (position - lower)
    )
    return round(value, 6)


def median(values: list[float]) -> float | None:
    """Return a rounded median or null."""

    return round(statistics.median(values), 6) if values else None


def normalized_lines(text: str) -> list[str]:
    """Normalize whitespace and case without correcting source content."""

    return [
        " ".join(line.split()).casefold()
        for line in text.splitlines()
        if line.strip()
    ]


def severe_line_repetition(text: str) -> bool:
    """Flag conservative exact-line loops without treating all tables as loops."""

    lines = normalized_lines(text)
    if not lines:
        return False
    top_count = Counter(lines).most_common(1)[0][1]
    return top_count >= 10 and top_count / len(lines) >= 0.10


def summarize_backend(
    model: str, records: list[dict[str, Any]]
) -> dict[str, Any]:
    """Summarize sequential one-attempt performance and output behavior."""

    selected = select_fair_records(model, records)
    successes = [record for record in selected if not record.get("error")]
    total_seconds = sum(
        float(record.get("total_page_seconds") or 0) for record in selected
    )
    inference = [
        float(record["inference_seconds"])
        for record in successes
        if record.get("inference_seconds") is not None
    ]
    latencies = [
        float(record["total_page_seconds"])
        for record in successes
        if record.get("total_page_seconds") is not None
    ]
    tokens = [
        float(record["output_tokens"])
        for record in successes
        if record.get("output_tokens") is not None
    ]
    token_rates = [
        float(record["output_tokens_per_second"])
        for record in successes
        if record.get("output_tokens_per_second") is not None
    ]
    return {
        "requests": len(selected),
        "successes": len(successes),
        "failures": len(selected) - len(successes),
        "truncated": sum(bool(record.get("truncated")) for record in selected),
        "severe_exact_line_repetition": sum(
            severe_line_repetition(output_text(model, record))
            for record in successes
        ),
        "total_measured_seconds": round(total_seconds, 6),
        "successful_pages_per_hour": (
            round(len(successes) * 3600 / total_seconds, 3)
            if total_seconds
            else None
        ),
        "median_latency_seconds": median(latencies),
        "p90_latency_seconds": percentile(latencies, 0.90),
        "median_inference_seconds": median(inference),
        "median_output_tokens": median(tokens),
        "median_output_tokens_per_second": median(token_rates),
    }


def add_run_resource_metrics(
    backend_summary: dict[str, Any], metadata: dict[str, Any]
) -> None:
    """Add wrapper-level startup and resource measurements to a summary."""

    backend_summary["server_startup_seconds"] = metadata.get(
        "server_startup_seconds"
    )
    backend_summary["peak_gpu_memory_used_mib"] = metadata.get(
        "peak_gpu_memory_used_mib",
        metadata.get("sampled_peak_gpu_memory_mib"),
    )
    backend_summary["slurm_max_rss"] = metadata.get("slurm_max_rss")


def validate_metadata(
    metadata: dict[str, dict[str, Any]]
) -> list[str]:
    """Validate successful runs and the declared common configuration."""

    errors: list[str] = []
    expected_backends = {
        "qwen": "vllm",
        "chandra": "chandra_vllm",
        "granite": "granite_vllm",
    }
    for model, value in metadata.items():
        label = MODEL_LABELS[model]
        if value.get("backend") != expected_backends[model]:
            errors.append(f"{label} backend is not {expected_backends[model]}")
        if value.get("benchmark_status") != "success" or not value.get("completed"):
            errors.append(f"{label} benchmark is not complete and successful")
        if not value.get("wrapper_finalized") or value.get("wrapper_exit_code") != 0:
            errors.append(f"{label} wrapper finalization is not successful")
        if value.get("render_dpi") != RENDER_DPI:
            errors.append(f"{label} render DPI is not {RENDER_DPI}")

    qwen = metadata["qwen"]
    if qwen.get("pixel_budgets") != [PIXEL_BUDGET]:
        errors.append("Qwen must contain only the 1.3M pixel configuration")
    if qwen.get("max_new_tokens") != MAX_OUTPUT_TOKENS:
        errors.append("Qwen output limit is not 4096")
    if qwen.get("prompt") != PROMPT:
        errors.append("Qwen prompt differs from the common prompt")
    if qwen.get("generation_settings", {}).get("openai_sdk_max_retries") != 0:
        errors.append("Qwen OpenAI SDK retries are not disabled")

    chandra = metadata["chandra"]
    if chandra.get("visual_pixel_budget") != PIXEL_BUDGET:
        errors.append("Chandra client pixel budget is not 1.3M")
    if chandra.get("max_output_tokens") != MAX_OUTPUT_TOKENS:
        errors.append("Chandra output limit is not 4096")
    if chandra.get("max_retries") != 0:
        errors.append("Chandra retries are not disabled")
    if chandra.get("prompt_type") != FAITHFUL_TASK or chandra.get("prompt") != PROMPT:
        errors.append("Chandra prompt differs from the common prompt")

    granite = metadata["granite"]
    if granite.get("visual_pixel_budget") != PIXEL_BUDGET:
        errors.append("Granite client pixel budget is not 1.3M")
    if granite.get("max_output_tokens") != MAX_OUTPUT_TOKENS:
        errors.append("Granite output limit is not 4096")
    if granite.get("prompt") != PROMPT:
        errors.append("Granite prompt differs from the common prompt")
    if granite.get("generation_settings", {}).get("openai_sdk_max_retries") != 0:
        errors.append("Granite OpenAI SDK retries are not disabled")

    manifest_hashes = {
        str(value.get("manifest_sha256")) for value in metadata.values()
    }
    if len(manifest_hashes) != 1:
        errors.append("Manifest SHA-256 differs between models")
    return errors


def validate_records(
    records: dict[str, list[dict[str, Any]]]
) -> list[str]:
    """Verify identical page selections and client-prepared image identities."""

    errors: list[str] = []
    selected = {
        model: select_fair_records(model, values)
        for model, values in records.items()
    }
    indexed: dict[str, dict[str, dict[str, Any]]] = {}
    for model, values in selected.items():
        page_ids = [str(record.get("page_id")) for record in values]
        duplicates = sorted(
            page_id
            for page_id, count in Counter(page_ids).items()
            if count > 1
        )
        if duplicates:
            errors.append(
                f"{MODEL_LABELS[model]} has duplicate common page IDs: "
                + ", ".join(duplicates)
            )
        indexed[model] = {str(record["page_id"]): record for record in values}

    page_sets = {model: set(values) for model, values in indexed.items()}
    if len({frozenset(values) for values in page_sets.values()}) != 1:
        errors.append("Measured common-task page IDs differ between models")
        return errors

    for page_id in sorted(indexed["qwen"]):
        page_records = {model: values[page_id] for model, values in indexed.items()}
        common_fields = (
            "pdf_manifest_value",
            "page_number",
            "render_dpi",
            "input_width",
            "input_height",
            "actual_input_pixels",
            "input_image_sha256",
        )
        for field in common_fields:
            field_values = {
                str(record.get(field)) for record in page_records.values()
            }
            if len(field_values) != 1:
                errors.append(f"{page_id}: {field} differs between models")
    return errors


def normalize_for_evaluation(text: str) -> str:
    """Apply neutral case, accent, punctuation, and whitespace normalization."""

    decomposed = unicodedata.normalize("NFKD", text).casefold()
    without_accents = "".join(
        character
        for character in decomposed
        if not unicodedata.combining(character)
    )
    raw_tokens = re.findall(r"\d+(?:[.,]\d+)?|[^\W_]+", without_accents)
    tokens = []
    for token in raw_tokens:
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+", token):
            tokens.append(token.replace(",", ""))
        elif re.fullmatch(r"\d+,\d+", token):
            tokens.append(token.replace(",", "."))
        else:
            tokens.append(token)
    return " ".join(tokens)


def evaluation_tokens(text: str) -> list[str]:
    """Tokenize one normalized quality-evaluation string."""

    return normalize_for_evaluation(text).split()


def token_recall(expected: str, actual: str) -> float | None:
    """Return multiset token recall, which tolerates model-specific formatting."""

    expected_counts = Counter(evaluation_tokens(expected))
    if not expected_counts:
        return None
    actual_counts = Counter(evaluation_tokens(actual))
    matched = sum(
        min(count, actual_counts.get(token, 0))
        for token, count in expected_counts.items()
    )
    return round(matched / sum(expected_counts.values()), 6)


def numeric_recall(expected: str, actual: str) -> float | None:
    """Measure distinct expected numeric values present in model output."""

    expected_numbers = set(re.findall(r"\d+(?:[.,]\d+)?", normalize_for_evaluation(expected)))
    if not expected_numbers:
        return None
    actual_numbers = set(re.findall(r"\d+(?:[.,]\d+)?", normalize_for_evaluation(actual)))
    return round(len(expected_numbers & actual_numbers) / len(expected_numbers), 6)


def flatten_visible_truth(value: Any, path: tuple[str, ...] = ()) -> list[str]:
    """Flatten visible expected values while excluding evaluator-only summaries."""

    if path and path[-1] in {"semantic_summary", "document_type", "chart_type"}:
        return []
    if isinstance(value, dict):
        flattened: list[str] = []
        for key, child in value.items():
            if "series" in path:
                flattened.append(str(key))
            flattened.extend(flatten_visible_truth(child, (*path, str(key))))
        return flattened
    if isinstance(value, list):
        flattened = []
        for child in value:
            flattened.extend(flatten_visible_truth(child, path))
        return flattened
    if isinstance(value, bool) or value is None:
        return []
    return [str(value)]


def evaluate_ground_truth(
    records: dict[str, list[dict[str, Any]]],
    ground_truth: dict[str, Any],
) -> dict[str, Any]:
    """Score extracted text after inference without exposing truth to models."""

    results: dict[str, Any] = {model: {"pages": []} for model in records}
    for model, raw_records in records.items():
        for record in select_fair_records(model, raw_records):
            pdf_name = Path(str(record["pdf_manifest_value"])).name
            expected_value = ground_truth.get(pdf_name)
            if not isinstance(expected_value, dict):
                continue
            expected_text = " ".join(flatten_visible_truth(expected_value))
            actual = output_text(model, record)
            expected_long_text = str(expected_value.get("expected_text") or "")
            sequence_similarity = None
            if expected_long_text:
                sequence_similarity = round(
                    SequenceMatcher(
                        None,
                        evaluation_tokens(expected_long_text),
                        evaluation_tokens(actual),
                    ).ratio(),
                    6,
                )
            results[model]["pages"].append({
                "page_id": record["page_id"],
                "pdf_name": pdf_name,
                "document_type": expected_value.get("document_type"),
                "token_recall": token_recall(expected_text, actual),
                "numeric_recall": numeric_recall(expected_text, actual),
                "text_sequence_similarity": sequence_similarity,
            })

        pages = results[model]["pages"]
        for metric in (
            "token_recall",
            "numeric_recall",
            "text_sequence_similarity",
        ):
            values = [
                float(page[metric])
                for page in pages
                if page.get(metric) is not None
            ]
            results[model][f"mean_{metric}"] = (
                round(statistics.mean(values), 6) if values else None
            )
            results[model][f"median_{metric}"] = median(values)
    return results


def evaluate_granite_native_tasks(
    granite_records: list[dict[str, Any]], ground_truth: dict[str, Any]
) -> dict[str, Any]:
    """Score Granite chart outputs separately from full-page transcription."""

    selected = [
        record
        for record in measured(granite_records)
        if record.get("task_type") != FAITHFUL_TASK
    ]
    pages = []
    for record in selected:
        pdf_name = Path(str(record["pdf_manifest_value"])).name
        truth = ground_truth.get(pdf_name)
        if not isinstance(truth, dict) or not isinstance(truth.get("chart"), dict):
            continue
        chart_text = " ".join(flatten_visible_truth(truth["chart"]))
        actual = str(record.get("raw_output") or "")
        semantic_summary = str(truth.get("semantic_summary") or "")
        pages.append({
            "page_id": record["page_id"],
            "task_type": record["task_type"],
            "token_recall": token_recall(chart_text, actual),
            "numeric_recall": numeric_recall(chart_text, actual),
            "expected_summary_token_recall": (
                token_recall(semantic_summary, actual)
                if record["task_type"] == "chart_summary"
                else None
            ),
            "total_page_seconds": record.get("total_page_seconds"),
            "output_tokens": record.get("output_tokens"),
            "truncated": bool(record.get("truncated")),
            "error": record.get("error"),
        })
    total_seconds = sum(float(page.get("total_page_seconds") or 0) for page in pages)
    successes = sum(not page.get("error") for page in pages)
    return {
        "requests": len(pages),
        "successes": successes,
        "failures": len(pages) - successes,
        "calls_per_hour": (
            round(successes * 3600 / total_seconds, 3) if total_seconds else None
        ),
        "pages": pages,
    }


def paired_agreement(
    records: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Calculate page-aligned agreement without calling it accuracy."""

    indexed = {
        model: {
            str(record["page_id"]): record
            for record in select_fair_records(model, values)
        }
        for model, values in records.items()
    }
    page_ids = sorted(set.intersection(*(set(values) for values in indexed.values())))
    rows = []
    for page_id in page_ids:
        texts = {
            model: evaluation_tokens(output_text(model, values[page_id]))
            for model, values in indexed.items()
        }
        rows.append({
            "page_id": page_id,
            "qwen_chandra_similarity": round(
                SequenceMatcher(None, texts["qwen"], texts["chandra"]).ratio(), 6
            ),
            "qwen_granite_similarity": round(
                SequenceMatcher(None, texts["qwen"], texts["granite"]).ratio(), 6
            ),
            "chandra_granite_similarity": round(
                SequenceMatcher(None, texts["chandra"], texts["granite"]).ratio(), 6
            ),
        })
    return rows


def markdown_report(summary: dict[str, Any]) -> str:
    """Render a compact report with fair and native tracks separated."""

    validation = "PASS" if not summary["validation_errors"] else "FAIL"
    lines = [
        "# Qwen, Chandra, and Granite Vision benchmark",
        "",
        f"Comparison validation: **{validation}**",
        "",
        "The common track uses the same page render, 1.3M client pixel budget, "
        "faithful-transcription prompt, 4,096-token limit, temperature zero, "
        "one request attempt, and one A100 GPU. Model-native visual preprocessing "
        "and compatible vLLM versions remain model-specific.",
        "",
        "| Metric | Qwen3-VL-8B | Chandra OCR 2 | Granite Vision 4.1 4B |",
        "|---|---:|---:|---:|",
    ]
    metrics = (
        ("Successful pages", "successes"),
        ("Failures", "failures"),
        ("Truncated", "truncated"),
        ("Severe exact-line repetition", "severe_exact_line_repetition"),
        ("Median latency (s)", "median_latency_seconds"),
        ("P90 latency (s)", "p90_latency_seconds"),
        ("Pages/hour", "successful_pages_per_hour"),
        ("Median output tokens", "median_output_tokens"),
        ("Median output tokens/s", "median_output_tokens_per_second"),
        ("Server startup (s)", "server_startup_seconds"),
        ("Peak GPU memory (MiB)", "peak_gpu_memory_used_mib"),
        ("SLURM MaxRSS", "slurm_max_rss"),
    )
    backends = summary["backends"]
    for label, key in metrics:
        lines.append(
            f"| {label} | {backends['qwen'].get(key)} | "
            f"{backends['chandra'].get(key)} | {backends['granite'].get(key)} |"
        )

    quality = summary.get("ground_truth_quality")
    if quality:
        lines.extend([
            "",
            "## Controlled quality proxies",
            "",
            "Token recall measures visible expected content after neutral formatting "
            "normalization. Numeric recall is reported separately. These metrics do "
            "not replace human review of reading order, tables, forms, or charts.",
            "",
            "| Metric | Qwen | Chandra | Granite |",
            "|---|---:|---:|---:|",
        ])
        for label, key in (
            ("Mean expected-token recall", "mean_token_recall"),
            ("Mean numeric recall", "mean_numeric_recall"),
            ("Mean text-page sequence similarity", "mean_text_sequence_similarity"),
        ):
            lines.append(
                f"| {label} | {quality['qwen'].get(key)} | "
                f"{quality['chandra'].get(key)} | {quality['granite'].get(key)} |"
            )

    native = summary.get("granite_native_tasks")
    if native and native.get("requests"):
        lines.extend([
            "",
            "## Granite-native chart track",
            "",
            f"Requests: {native['requests']}; successes: {native['successes']}; "
            f"calls/hour: {native['calls_per_hour']}.",
            "",
            "Chart CSV and chart-summary calls are reported separately because their "
            "short specialized outputs are not full-page OCR throughput.",
        ])

    lines.extend([
        "",
        "Pairwise similarity in summary.json measures model agreement only, not truth. "
        "Ground truth is loaded by this post-extraction report and is never passed to "
        "a model runner.",
    ])
    if summary["validation_errors"]:
        lines.extend(["", "## Validation errors", ""])
        lines.extend(f"- {error}" for error in summary["validation_errors"])
    return "\n".join(lines) + "\n"


def compare(
    qwen_dir: Path,
    chandra_dir: Path,
    granite_dir: Path,
    output_dir: Path,
    ground_truth_path: Path | None = None,
) -> dict[str, Any]:
    """Validate runs and write machine-readable and Markdown comparisons."""

    directories = {
        "qwen": qwen_dir.expanduser().resolve(),
        "chandra": chandra_dir.expanduser().resolve(),
        "granite": granite_dir.expanduser().resolve(),
    }
    records = {
        model: read_jsonl(directory / "raw_results.jsonl")
        for model, directory in directories.items()
    }
    metadata = {
        model: read_json_object(directory / "run_metadata.json")
        for model, directory in directories.items()
    }
    validation_errors = validate_metadata(metadata)
    validation_errors.extend(validate_records(records))
    summary: dict[str, Any] = {
        "comparison": "qwen-chandra-granite-fair-one-attempt",
        "common_configuration": {
            "render_dpi": RENDER_DPI,
            "client_pixel_budget": PIXEL_BUDGET,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "temperature": 0.0,
            "attempts": 1,
            "prompt": PROMPT,
        },
        "validation_errors": validation_errors,
        "backends": {
            model: summarize_backend(model, values)
            for model, values in records.items()
        },
        "model_metadata": {
            model: value.get("model") for model, value in metadata.items()
        },
        "paired_agreement": paired_agreement(records),
    }
    for model, backend_summary in summary["backends"].items():
        add_run_resource_metrics(backend_summary, metadata[model])
    if ground_truth_path:
        ground_truth = read_json_object(ground_truth_path.expanduser().resolve())
        summary["ground_truth_path"] = str(ground_truth_path.expanduser().resolve())
        summary["ground_truth_quality"] = evaluate_ground_truth(
            records, ground_truth
        )
        summary["granite_native_tasks"] = evaluate_granite_native_tasks(
            records["granite"], ground_truth
        )

    resolved_output = output_dir.expanduser().resolve()
    resolved_output.mkdir(parents=True, exist_ok=True)
    write_json(resolved_output / "summary.json", summary)
    (resolved_output / "report.md").write_text(
        markdown_report(summary), encoding="utf-8"
    )
    return summary


def main() -> None:
    """Run the offline comparison and reject invalid reports."""

    args = parse_args()
    summary = compare(
        args.qwen_dir,
        args.chandra_dir,
        args.granite_dir,
        args.output_dir,
        args.ground_truth,
    )
    if summary["validation_errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
