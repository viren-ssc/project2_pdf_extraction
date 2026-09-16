#!/usr/bin/env python3

"""Validate a 100-PDF canary and matched 1,000-PDF scale comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "scale-readiness-1.0"
CANARY_DOCUMENTS = 100
SCALE_DOCUMENTS = 1000


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomically(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(value, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def summary_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    valid = int(summary.get("valid_pdfs", 0) or 0)
    completed = int(summary.get("pipeline_complete", 0) or 0)
    gpu_successes = int(summary.get("gpu_task_successes", 0) or 0)
    gpu_failures = int(summary.get("gpu_task_failures", 0) or 0)
    gpu_terminal = gpu_successes + gpu_failures
    baseline = summary.get("baseline_metrics", {})
    return {
        "valid_pdfs": valid,
        "pipeline_complete": completed,
        "pipeline_success_rate": completed / valid if valid else 0.0,
        "completed_pdfs_per_hour": float(
            summary.get("completed_pdfs_per_hour", 0) or 0
        ),
        "completed_pages_per_hour": float(
            summary.get("completed_pages_per_hour", 0) or 0
        ),
        "cpu_hours_per_completed_pdf": baseline.get(
            "cpu_hours_per_completed_pdf"
        ),
        "gpu_hours_per_completed_pdf": baseline.get(
            "gpu_hours_per_completed_pdf"
        ),
        "cpu_retry_count": int(
            baseline.get("cpu_attempts", {}).get("duplicate_attempts", 0) or 0
        ),
        "gpu_retry_count": int(summary.get("gpu_retry_count", 0) or 0),
        "gpu_success_rate": gpu_successes / gpu_terminal if gpu_terminal else 1.0,
        "gpu_queue_complete": bool(summary.get("gpu_queue_complete")),
        "gpu_publication_errors": int(summary.get("gpu_publication_errors", 0) or 0),
        "finalized_with_terminal_gpu_failures": int(
            summary.get("finalized_with_terminal_gpu_failures", 0) or 0
        ),
        "partial_report": bool(summary.get("partial_report")),
    }


def evaluate_canary(summary: dict[str, Any]) -> dict[str, Any]:
    metrics = summary_metrics(summary)
    issues = []
    phase = summary.get("requested_resources", {}).get("experiment_phase")
    if phase != "canary":
        issues.append("experiment_phase_is_not_canary")
    if metrics["valid_pdfs"] != CANARY_DOCUMENTS:
        issues.append("canary_requires_exactly_100_valid_pdfs")
    if metrics["pipeline_success_rate"] < 0.90:
        issues.append("pipeline_success_rate_below_0.90")
    if metrics["gpu_success_rate"] < 0.95:
        issues.append("gpu_success_rate_below_0.95")
    if metrics["completed_pages_per_hour"] <= 0:
        issues.append("completed_pages_per_hour_not_positive")
    if not metrics["gpu_queue_complete"]:
        issues.append("gpu_queue_incomplete")
    if metrics["gpu_publication_errors"]:
        issues.append("gpu_publication_errors_present")
    if metrics["finalized_with_terminal_gpu_failures"]:
        issues.append("documents_finalized_with_gpu_failures")
    if metrics["partial_report"]:
        issues.append("summary_is_partial")
    return {
        "schema_version": SCHEMA_VERSION,
        "gate": "100-pdf-canary",
        "passed": not issues,
        "blocking_issues": issues,
        "metrics": metrics,
    }


def ratio(optimized: float | int | None, baseline: float | int | None) -> float | None:
    if optimized is None or baseline in (None, 0):
        return None
    return float(optimized) / float(baseline)


def quality_metrics(report: dict[str, Any]) -> dict[str, Any]:
    results = report.get("results", [])
    if not isinstance(results, list):
        raise ValueError("Quality report results must be a list")
    scores = [
        float(result["content_accuracy"])
        for result in results
        if isinstance(result, dict) and result.get("content_accuracy") is not None
    ]
    return {
        "evaluation_name": report.get("evaluation_name"),
        "evaluated_documents": len(results),
        "scored_documents": len(scores),
        "mean_content_accuracy": sum(scores) / len(scores) if scores else None,
        "pdf_names": sorted(
            str(result.get("pdf_name"))
            for result in results
            if isinstance(result, dict)
        ),
    }


def evaluate_comparison(
    baseline: dict[str, Any],
    optimized: dict[str, Any],
    manifests_match: bool,
    baseline_quality: dict[str, Any],
    optimized_quality: dict[str, Any],
) -> dict[str, Any]:
    baseline_metrics = summary_metrics(baseline)
    optimized_metrics = summary_metrics(optimized)
    baseline_quality_metrics = quality_metrics(baseline_quality)
    optimized_quality_metrics = quality_metrics(optimized_quality)
    issues = []
    baseline_phase = baseline.get("requested_resources", {}).get("experiment_phase")
    optimized_phase = optimized.get("requested_resources", {}).get("experiment_phase")
    if baseline_phase not in {None, "baseline", "scale"}:
        issues.append("baseline_experiment_phase_is_invalid")
    if optimized_phase != "optimized":
        issues.append("optimized_experiment_phase_is_not_optimized")
    if not manifests_match:
        issues.append("document_manifests_do_not_match")
    if (
        baseline_quality_metrics["evaluation_name"]
        != optimized_quality_metrics["evaluation_name"]
        or baseline_quality_metrics["pdf_names"]
        != optimized_quality_metrics["pdf_names"]
    ):
        issues.append("quality_evaluation_sets_do_not_match")
    baseline_accuracy = baseline_quality_metrics["mean_content_accuracy"]
    optimized_accuracy = optimized_quality_metrics["mean_content_accuracy"]
    if baseline_accuracy is None or optimized_accuracy is None:
        issues.append("quality_scores_are_missing")
    elif optimized_accuracy + 0.01 < baseline_accuracy:
        issues.append("mean_content_accuracy_regressed_more_than_0.01")
    if baseline_metrics["valid_pdfs"] != SCALE_DOCUMENTS or optimized_metrics[
        "valid_pdfs"
    ] != SCALE_DOCUMENTS:
        issues.append("comparison_requires_exactly_1000_valid_pdfs_per_run")
    if optimized_metrics["pipeline_success_rate"] + 0.01 < baseline_metrics[
        "pipeline_success_rate"
    ]:
        issues.append("pipeline_success_rate_regressed")
    throughput_ratio = ratio(
        optimized_metrics["completed_pdfs_per_hour"],
        baseline_metrics["completed_pdfs_per_hour"],
    )
    if throughput_ratio is None or throughput_ratio < 0.95:
        issues.append("throughput_regressed_more_than_5_percent")
    for resource in ("cpu_hours_per_completed_pdf", "gpu_hours_per_completed_pdf"):
        resource_ratio = ratio(optimized_metrics[resource], baseline_metrics[resource])
        if resource_ratio is None or resource_ratio > 1.10:
            issues.append(f"{resource}_regressed_more_than_10_percent")
    baseline_retries = (
        baseline_metrics["cpu_retry_count"] + baseline_metrics["gpu_retry_count"]
    )
    optimized_retries = (
        optimized_metrics["cpu_retry_count"] + optimized_metrics["gpu_retry_count"]
    )
    if optimized_retries > baseline_retries + max(2, round(baseline_retries * 0.10)):
        issues.append("retry_work_regressed")
    if optimized_metrics["gpu_publication_errors"]:
        issues.append("optimized_gpu_publication_errors_present")
    if optimized_metrics["finalized_with_terminal_gpu_failures"]:
        issues.append("optimized_documents_finalized_with_gpu_failures")
    if not optimized_metrics["gpu_queue_complete"] or optimized_metrics["partial_report"]:
        issues.append("optimized_accounting_incomplete")
    return {
        "schema_version": SCHEMA_VERSION,
        "gate": "matched-1000-pdf-comparison",
        "passed": not issues,
        "blocking_issues": issues,
        "manifests_match": manifests_match,
        "baseline": baseline_metrics,
        "optimized": optimized_metrics,
        "quality": {
            "baseline": baseline_quality_metrics,
            "optimized": optimized_quality_metrics,
        },
        "ratios": {
            "throughput": throughput_ratio,
            "cpu_hours_per_completed_pdf": ratio(
                optimized_metrics["cpu_hours_per_completed_pdf"],
                baseline_metrics["cpu_hours_per_completed_pdf"],
            ),
            "gpu_hours_per_completed_pdf": ratio(
                optimized_metrics["gpu_hours_per_completed_pdf"],
                baseline_metrics["gpu_hours_per_completed_pdf"],
            ),
            "retry_work": ratio(optimized_retries, baseline_retries),
        },
    }


def experiment_files(root: Path) -> tuple[dict[str, Any], Path]:
    return (
        read_object(root / "multicluster_summary.json"),
        root / "documents.jsonl",
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    canary = subparsers.add_parser("canary")
    canary.add_argument("--experiment-root", type=Path, required=True)
    canary.add_argument("--output", type=Path, required=True)
    compare = subparsers.add_parser("compare")
    compare.add_argument("--baseline-root", type=Path, required=True)
    compare.add_argument("--optimized-root", type=Path, required=True)
    compare.add_argument("--baseline-quality", type=Path, required=True)
    compare.add_argument("--optimized-quality", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    if args.command == "canary":
        summary, _ = experiment_files(args.experiment_root)
        result = evaluate_canary(summary)
    else:
        baseline, baseline_manifest = experiment_files(args.baseline_root)
        optimized, optimized_manifest = experiment_files(args.optimized_root)
        result = evaluate_comparison(
            baseline,
            optimized,
            sha256_file(baseline_manifest) == sha256_file(optimized_manifest),
            read_object(args.baseline_quality),
            read_object(args.optimized_quality),
        )
    write_json_atomically(args.output, result)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())