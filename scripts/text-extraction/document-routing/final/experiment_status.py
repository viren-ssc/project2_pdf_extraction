#!/usr/bin/env python3

"""Report one scale experiment without broad user-job monitoring loops."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

from cpu_attempt_ledger import CpuAttemptLedger
from finalization_queue import FinalizationQueue
from gpu_task_queue import GpuTaskQueue


STATUS_SCHEMA_VERSION = "scale-experiment-status-1.1"
SNAPSHOT_SCHEMA_VERSION = "scale-queue-snapshot-1.0"


def optional_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def jsonl_rows(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, OSError):
        return []
    rows = []
    for line in lines:
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def queue_task_records(queue_root: Path) -> list[dict[str, Any]]:
    records = []
    for path in queue_root.glob("batches/batch-*/tasks/*.task/task.json"):
        value = optional_json(path)
        if value:
            records.append(value)
    producer_paths = list((queue_root / "producers").glob("*.json"))
    if not producer_paths:
        # Old queue reports did not always have committed producer records.
        return records
    committed_ids = {
        str(task_id)
        for path in producer_paths
        for producer in [optional_json(path)]
        if producer.get("status") == "success"
        and producer.get("publication_state") == "committed"
        for task_id in producer.get("task_ids", [])
    }
    return [
        record for record in records
        if str(record.get("task_id") or "") in committed_ids
    ]


def task_type(record: dict[str, Any]) -> str:
    task = record.get("task")
    if isinstance(task, dict):
        return str(task.get("task_type") or "chart")
    return str(record.get("task_type") or "chart")


def model_kind_for_task_type(value: str) -> str:
    """Return the service family that owns one stable task type."""

    return "chandra" if value == "chandra_ocr" else "granite"


def metric_summary(values: list[float]) -> dict[str, float | int | None]:
    """Summarize observed durations without inventing missing measurements."""

    if not values:
        return {
            "count": 0,
            "total_seconds": 0.0,
            "median_seconds": None,
            "mean_seconds": None,
            "max_seconds": None,
        }
    return {
        "count": len(values),
        "total_seconds": round(sum(values), 4),
        "median_seconds": round(statistics.median(values), 4),
        "mean_seconds": round(statistics.mean(values), 4),
        "max_seconds": round(max(values), 4),
    }


def queue_breakdown(
    queue_root: Path,
    task_records: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    """Count queue state by task type and owning model."""

    types_by_id = {
        str(record.get("task_id")): task_type(record)
        for record in task_records
        if record.get("task_id")
    }
    pending_ids = {
        path.name.removesuffix(".pending")
        for path in queue_root.glob("batches/batch-*/pending/*.pending")
    }
    active_ids = {
        path.name.removesuffix(".claim")
        for path in queue_root.glob("batches/batch-*/claims/*.claim")
    }
    terminal_ids = {
        path.stem
        for path in queue_root.glob("batches/batch-*/terminal/*.json")
    }
    categories: dict[str, dict[str, int]] = {}
    models: dict[str, dict[str, int]] = {
        "granite": {"total": 0, "pending": 0, "active": 0, "terminal": 0},
        "chandra": {"total": 0, "pending": 0, "active": 0, "terminal": 0},
    }
    for task_id, category in types_by_id.items():
        counts = categories.setdefault(
            category,
            {"total": 0, "pending": 0, "active": 0, "terminal": 0},
        )
        model_counts = models[model_kind_for_task_type(category)]
        counts["total"] += 1
        model_counts["total"] += 1
        for state, identifiers in (
            ("pending", pending_ids),
            ("active", active_ids),
            ("terminal", terminal_ids),
        ):
            if task_id in identifiers:
                counts[state] += 1
                model_counts[state] += 1
    return categories, models


def gpu_duration_metrics(
    queue_root: Path,
    task_records: list[dict[str, Any]],
) -> dict[str, dict[str, float | int | None]]:
    """Summarize measured inference time separately for both model families."""

    task_types = {
        str(record.get("task_id")): task_type(record)
        for record in task_records
        if record.get("task_id")
    }
    durations: dict[str, list[float]] = {"granite": [], "chandra": []}
    for path in queue_root.glob("batches/batch-*/attempts/*/*.json"):
        record = optional_json(path)
        value = record.get("inference_seconds")
        if not isinstance(value, (int, float)):
            continue
        category = str(
            record.get("task_type")
            or task_types.get(str(record.get("task_id") or ""), "chart")
        )
        model_kind = str(
            record.get("model_kind") or model_kind_for_task_type(category)
        )
        if model_kind in durations:
            durations[model_kind].append(float(value))
    return {key: metric_summary(values) for key, values in durations.items()}


def active_service_layout(
    configuration: dict[str, Any],
    observed_epoch: int,
) -> dict[str, Any]:
    """Read fresh per-slot health without contacting Slurm or model services."""

    gpu_configuration = configuration.get("gpu")
    if not isinstance(gpu_configuration, dict):
        gpu_configuration = {}
    root_value = gpu_configuration.get("service_session_root")
    slots = []
    if root_value:
        health_root = Path(str(root_value)) / "health"
        for path in sorted(health_root.glob("slot-*.json")):
            record = optional_json(path)
            sampled_epoch = record.get("sampled_epoch")
            if not isinstance(sampled_epoch, int):
                continue
            slots.append({
                "slot": record.get("slot"),
                "model_kind": record.get("model_kind"),
                "service_generation": record.get("service_generation"),
                "gpu_uuid": str(record.get("gpu", "")).split(",", 1)[0]
                or record.get("gpu_uuid"),
                "sampled_epoch": sampled_epoch,
                "fresh": 0 <= observed_epoch - sampled_epoch <= 60,
                "healthy": record.get("vllm_metrics_ok") is True,
            })
    active = [item for item in slots if item["fresh"] and item["healthy"]]
    return {
        "slots": slots,
        "active_slots": len(active),
        "active_by_model": dict(Counter(
            str(item.get("model_kind") or "unknown") for item in active
        )),
    }


def model_switch_events(configuration: dict[str, Any]) -> list[dict[str, Any]]:
    """Read future-compatible switch events when a service session has them."""

    gpu_configuration = configuration.get("gpu")
    if not isinstance(gpu_configuration, dict):
        return []
    root_value = gpu_configuration.get("service_session_root")
    if not root_value:
        return []
    events = []
    event_root = Path(str(root_value)) / "model-switch-events"
    for path in sorted(event_root.glob("*.json")):
        record = optional_json(path)
        if record:
            events.append(record)
    return events


def rebalance_snapshots(configuration: dict[str, Any]) -> list[dict[str, Any]]:
    """Read durable work estimates and layout decisions in sample order."""

    gpu_configuration = configuration.get("gpu")
    if not isinstance(gpu_configuration, dict):
        return []
    root_value = gpu_configuration.get("service_session_root")
    if not root_value:
        return []
    snapshots = []
    for path in sorted(
        (Path(str(root_value)) / "rebalance-snapshots").glob("*.json")
    ):
        record = optional_json(path)
        if record:
            snapshots.append(record)
    return snapshots


def exact_slurm_jobs(experiment_root: Path, query: bool) -> list[dict[str, Any]]:
    job_file = experiment_root / "job_ids.tsv"
    try:
        lines = job_file.read_text(encoding="utf-8").splitlines()[1:]
    except (FileNotFoundError, OSError):
        return []
    jobs = []
    for line in lines:
        fields = line.split("\t")
        if len(fields) < 3 or not fields[2].isdigit():
            continue
        stage, cluster, job_id = fields[:3]
        record: dict[str, Any] = {
            "stage": stage,
            "cluster": cluster,
            "job_id": job_id,
        }
        if query:
            command = [
                "squeue", "-M", cluster, "-h", "-r", "-j", job_id,
                "-o", "%i|%T|%R|%N",
            ]
            try:
                output = subprocess.run(
                    command, check=True, capture_output=True, text=True,
                    timeout=30,
                ).stdout
                record["allocations"] = [
                    {
                        "job_id": values[0],
                        "state": values[1],
                        "reason": values[2],
                        "nodes": values[3],
                    }
                    for row in output.splitlines()
                    if len(values := row.split("|")) >= 4
                ]
            except subprocess.CalledProcessError as error:
                # squeue rejects IDs that have already left the queue.
                if "Invalid job id" in (error.stderr or ""):
                    record["allocations"] = []
                else:
                    record["query_error"] = f"{type(error).__name__}: {error}"
            except (OSError, subprocess.TimeoutExpired) as error:
                record["query_error"] = f"{type(error).__name__}: {error}"
        jobs.append(record)
    return jobs


def routing_counts(run_folders: list[Path]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for run_folder in run_folders:
        for decision in jsonl_rows(run_folder / "routing_decisions.jsonl"):
            if decision.get("selected") and decision.get("mode") == "shadow":
                counts["automatic_chandra_shadow_selections"] += 1
            if decision.get("manual_force"):
                counts["explicit_chandra_work"] += 1
    return counts


def page_checkpoint_counts(run_folders: list[Path]) -> dict[str, int]:
    """Summarize durable page reuse reported by completed CPU outputs."""

    reused = 0
    reprocessed = 0
    documents = 0
    for run_folder in run_folders:
        summary = optional_json(run_folder / "page_checkpoint_summary.json")
        if not summary:
            continue
        documents += 1
        reused += int(summary.get("pages_reused", 0) or 0)
        reprocessed += int(summary.get("pages_reprocessed", 0) or 0)
    return {
        "documents_reporting": documents,
        "pages_reused": reused,
        "pages_reprocessed": reprocessed,
        "page_attempts_avoided": reused,
    }


def sum_attempt_runtime(ledger: CpuAttemptLedger) -> float:
    total = 0.0
    for path in ledger.root.glob("attempts/*/*.json"):
        attempt = optional_json(path)
        started = attempt.get("started_epoch")
        ended = attempt.get("ended_epoch")
        if started not in (None, "") and ended not in (None, ""):
            total += max(0, int(ended) - int(started))
    return total


def sum_record_durations(
    paths: list[Path], start_field: str, end_field: str
) -> float:
    total = 0.0
    for path in paths:
        record = optional_json(path)
        start = record.get(start_field)
        end = record.get(end_field)
        if start not in (None, "") and end not in (None, ""):
            total += max(0, int(end) - int(start))
    return total


def sum_numeric_field(paths: list[Path], field: str) -> float:
    total = 0.0
    for path in paths:
        value = optional_json(path).get(field)
        if isinstance(value, (int, float)):
            total += float(value)
    return total


def build_status(experiment_root: Path, query_slurm: bool = False) -> dict[str, Any]:
    experiment_root = experiment_root.resolve(strict=True)
    configuration = optional_json(experiment_root / "resource_configuration.json")
    audits = jsonl_rows(experiment_root / "source_audit.jsonl")
    documents = jsonl_rows(experiment_root / "documents.jsonl")
    original_records = int(
        configuration.get("original_source_records", len(audits)) or len(audits)
    )
    requested = int(
        configuration.get("requested_sample_size", len(documents)) or len(documents)
    )
    source_classes = Counter(str(item.get("classification")) for item in audits)
    expected_source_indices = set(range(original_records))
    observed_source_indices = {
        item.get("source_index")
        for item in audits
        if isinstance(item.get("source_index"), int)
    }
    source_rows_valid = all(
        item.get("classification")
        in {"direct_pdf", "zip_container", "invalid_source"}
        and isinstance(item.get("source_index"), int)
        for item in audits
    )
    document_ids = [str(item.get("document_id") or "") for item in documents]
    document_rows_valid = all(
        document_id
        and item.get("sha256") == document_id
        and item.get("effective_path")
        and isinstance(item.get("source_indices"), list)
        and set(item["source_indices"]).issubset(expected_source_indices)
        for item, document_id in zip(documents, document_ids, strict=True)
    )
    recovered_document_ids = {
        str(document_id)
        for audit in audits
        for document_id in audit.get("recovered_document_ids", [])
    }
    recovered_members = sum(
        member.get("classification") == "pdf"
        for audit in audits
        for member in audit.get("members", [])
        if isinstance(member, dict)
    )

    cpu_root = experiment_root / "cpu-attempt-ledger"
    cpu = CpuAttemptLedger.open(cpu_root) if cpu_root.is_dir() else None
    cpu_status = cpu.status() if cpu else {
        "expected_documents": len(documents),
        "terminal_documents": 0,
        "status_counts": {},
        "failure_categories": {},
        "retry_pending": 0,
        "retry_planned": 0,
        "running": 0,
        "complete": False,
    }
    queue_root = experiment_root / "gpu-queue"
    gpu = GpuTaskQueue.open(queue_root) if queue_root.is_dir() else None
    gpu_status = gpu.status() if gpu else {
        "task_count": 0,
        "pending_tasks": 0,
        "active_claims": 0,
        "terminal_tasks": 0,
        "successful_tasks": 0,
        "failed_tasks": 0,
        "complete": False,
    }
    final_root = experiment_root / "finalize-queue"
    final = FinalizationQueue.open(final_root) if final_root.is_dir() else None
    final_status = final.status() if final else {
        "expected_documents": len(documents),
        "pending_documents": 0,
        "active_claims": 0,
        "terminal_documents": 0,
        "pipeline_complete": 0,
        "complete": False,
    }
    task_records = queue_task_records(queue_root) if gpu else []
    type_counts = Counter(task_type(item) for item in task_records)
    queue_categories, queue_models = queue_breakdown(queue_root, task_records)
    duration_metrics = gpu_duration_metrics(queue_root, task_records)
    run_folders = []
    try:
        run_folders = [
            Path(line.strip())
            for line in (experiment_root / "run_folders.txt").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
    except (FileNotFoundError, OSError):
        pass
    route_counts = routing_counts(run_folders)
    checkpoint_counts = page_checkpoint_counts(run_folders)
    fallback_task_count = 0
    for record in task_records:
        task = record.get("task") if isinstance(record.get("task"), dict) else {}
        if task.get("task_type") != "chandra_ocr":
            continue
        run_folder = Path(str(record.get("source_run_folder") or ""))
        manifest = optional_json(run_folder / "routing_manifest.json")
        if manifest.get("fallback_type") == "chandra_failure":
            fallback_task_count += 1
    fallback_count = sum(
        item.get("status") == "chandra_fallback_pending"
        or item.get("fallback_type") == "chandra_failure"
        for item in (cpu.documents() if cpu else [])
    )
    input_complete = bool(
        (experiment_root / "input_preparation_sealed").is_file()
        and len(audits) == original_records
        and observed_source_indices == expected_source_indices
        and source_rows_valid
        and document_rows_valid
        and len(document_ids) == len(set(document_ids))
        and recovered_document_ids == set(document_ids)
        and len(documents) == cpu_status["expected_documents"]
    )
    no_open_cpu = not any(
        int(cpu_status.get(key, 0) or 0) > 0
        for key in ("retry_pending", "retry_planned", "running")
    )
    processing_complete = bool(
        input_complete
        and cpu_status["complete"]
        and gpu_status["complete"]
        and final_status["complete"]
        and no_open_cpu
        and not list(cpu_root.glob("retry-batches/*/unsubmitted"))
    )
    cpu_successes = int(cpu_status["status_counts"].get("success", 0))
    pipeline_success = bool(
        processing_complete
        and cpu_successes == len(documents)
        and int(gpu_status["successful_tasks"]) == int(gpu_status["task_count"])
        and int(gpu_status["failed_tasks"]) == 0
        and int(final_status["pipeline_complete"]) == len(documents)
    )
    interrupted = (experiment_root / "coordinator_interrupted.json").is_file()
    experiment_state = (
        "complete"
        if pipeline_success
        else "failed"
        if processing_complete
        else "interrupted"
        if interrupted
        else "running"
    )
    preparation_timing = optional_json(
        experiment_root / "input_preparation_timing.json"
    )
    cpu_attempt_paths = list(cpu_root.glob("attempts/*/*.json"))
    gpu_attempt_paths = list(
        queue_root.glob("batches/batch-*/attempts/*/*.json")
    )
    final_attempt_paths = list(
        final_root.glob("batches/batch-*/attempts/*/*.json")
    )
    scheduler_wait = 0.0
    for path in cpu_attempt_paths:
        attempt = optional_json(path)
        if attempt.get("scheduled_epoch") not in (None, "") and attempt.get(
            "started_epoch"
        ) not in (None, ""):
            scheduler_wait += max(
                0,
                int(attempt["started_epoch"]) - int(attempt["scheduled_epoch"]),
            )
    observed_epoch = int(time.time())
    service_layout = active_service_layout(configuration, observed_epoch)
    switch_events = model_switch_events(configuration)
    rebalancing = rebalance_snapshots(configuration)
    return {
        "status_schema_version": STATUS_SCHEMA_VERSION,
        "observed_epoch": observed_epoch,
        "experiment_root": str(experiment_root),
        "input_reconciliation_complete": input_complete,
        "processing_complete": processing_complete,
        "pipeline_success": pipeline_success,
        "requested_sample_size_met": len(documents) == requested,
        "experiment_state": experiment_state,
        "original_source_records": original_records,
        "direct_pdfs": source_classes["direct_pdf"],
        "zip_containers": source_classes["zip_container"],
        "recovered_pdf_members": recovered_members,
        "invalid_sources": source_classes["invalid_source"],
        "unique_documents": len(documents),
        "cpu": {**cpu_status, "page_checkpointing": checkpoint_counts},
        "gpu": {
            **gpu_status,
            "granite_charts": type_counts["chart"],
            "granite_photographs": type_counts["photograph"],
            "explicit_chandra_work": max(
                0, type_counts["chandra_ocr"] - fallback_task_count
            ),
            "automatic_chandra_shadow_selections": route_counts[
                "automatic_chandra_shadow_selections"
            ],
            "chandra_failure_fallbacks": fallback_count,
            "chandra_failure_fallback_tasks": fallback_task_count,
            "queue_by_task_type": queue_categories,
            "queue_by_model": queue_models,
            "duration_seconds_by_model": duration_metrics,
            "service_layout": service_layout,
            "model_switch_events": len(switch_events),
            "latest_model_switch": switch_events[-1] if switch_events else None,
            "rebalance_snapshots": len(rebalancing),
            "latest_rebalance": rebalancing[-1] if rebalancing else None,
        },
        "finalization": final_status,
        "timing_seconds": {
            "input_validation_and_recovery": preparation_timing.get(
                "runtime_seconds"
            ),
            "active_cpu_service": sum_attempt_runtime(cpu) if cpu else 0.0,
            "scheduler_wait": scheduler_wait,
            "gpu_wait": sum_numeric_field(gpu_attempt_paths, "queue_wait_seconds"),
            "gpu_service": sum_numeric_field(gpu_attempt_paths, "inference_seconds"),
            "finalization": sum_record_durations(
                final_attempt_paths, "claimed_epoch", "completed_epoch"
            ),
        },
        "slurm_jobs": exact_slurm_jobs(experiment_root, query_slurm),
    }


def last_jsonl_record(path: Path) -> dict[str, Any]:
    """Read the final valid JSONL record without loading a long history."""

    try:
        with path.open("rb") as source:
            source.seek(0, os.SEEK_END)
            position = source.tell()
            buffer = b""
            while position > 0:
                size = min(8192, position)
                position -= size
                source.seek(position)
                buffer = source.read(size) + buffer
                lines = buffer.splitlines()
                if position == 0 or len(lines) > 1:
                    for line in reversed(lines):
                        if not line.strip():
                            continue
                        try:
                            value = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        return value if isinstance(value, dict) else {}
            return {}
    except (FileNotFoundError, OSError):
        return {}


def rate_per_hour(
    current: int,
    previous: int,
    elapsed_seconds: int,
) -> float | None:
    """Return a non-negative observed rate, or no estimate without an interval."""

    if elapsed_seconds <= 0:
        return None
    return round(max(0, current - previous) * 3600 / elapsed_seconds, 4)


def build_queue_snapshot(
    status: dict[str, Any],
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create one compact time-series sample from a full experiment status."""

    previous = previous or {}
    observed_epoch = int(status["observed_epoch"])
    prior_epoch = int(previous.get("observed_epoch", 0) or 0)
    elapsed = observed_epoch - prior_epoch if prior_epoch else 0
    gpu = status["gpu"]
    queue_models = gpu.get("queue_by_model", {})
    prior_models = previous.get("models", {})
    service_layout = gpu.get("service_layout", {})
    active_by_model = service_layout.get("active_by_model", {})
    duration_metrics = gpu.get("duration_seconds_by_model", {})
    models: dict[str, dict[str, Any]] = {}
    for model_kind in ("granite", "chandra"):
        counts = dict(queue_models.get(model_kind, {}))
        counts.setdefault("total", 0)
        counts.setdefault("pending", 0)
        counts.setdefault("active", 0)
        counts.setdefault("terminal", 0)
        prior_counts = prior_models.get(model_kind, {})
        nonterminal = max(0, int(counts["total"]) - int(counts["terminal"]))
        mean_seconds = duration_metrics.get(model_kind, {}).get("mean_seconds")
        remaining_service_seconds = (
            round(nonterminal * float(mean_seconds), 4)
            if isinstance(mean_seconds, (int, float))
            else None
        )
        active_slots = int(active_by_model.get(model_kind, 0) or 0)
        models[model_kind] = {
            **counts,
            "nonterminal": nonterminal,
            "arrival_rate_tasks_per_hour": (
                rate_per_hour(
                    int(counts["total"]),
                    int(prior_counts.get("total", counts["total"])),
                    elapsed,
                )
                if prior_epoch else None
            ),
            "completion_rate_tasks_per_hour": (
                rate_per_hour(
                    int(counts["terminal"]),
                    int(prior_counts.get("terminal", counts["terminal"])),
                    elapsed,
                )
                if prior_epoch else None
            ),
            "mean_inference_seconds": mean_seconds,
            "duration_sample_count": duration_metrics.get(
                model_kind, {}
            ).get("count", 0),
            "estimated_remaining_service_seconds": remaining_service_seconds,
            "estimated_remaining_wall_seconds": (
                round(remaining_service_seconds / active_slots, 4)
                if remaining_service_seconds is not None and active_slots > 0
                else None
            ),
            "active_service_slots": active_slots,
        }
    return {
        "snapshot_schema_version": SNAPSHOT_SCHEMA_VERSION,
        "observed_epoch": observed_epoch,
        "elapsed_since_previous_seconds": elapsed or None,
        "experiment_state": status["experiment_state"],
        "cpu_producers_open": not bool(gpu.get("production_complete", False)),
        "documents": {
            "expected": status["cpu"].get("expected_documents", 0),
            "cpu_terminal": status["cpu"].get("terminal_documents", 0),
            "fully_usable": status["finalization"].get("pipeline_complete", 0),
        },
        "task_types": gpu.get("queue_by_task_type", {}),
        "models": models,
        "service_layout": service_layout,
        "model_switch_events": gpu.get("model_switch_events", 0),
        "latest_model_switch": gpu.get("latest_model_switch"),
        "rebalance_snapshots": gpu.get("rebalance_snapshots", 0),
        "latest_rebalance": gpu.get("latest_rebalance"),
    }


def append_queue_snapshot(
    experiment_root: Path,
    output: Path | None = None,
) -> dict[str, Any]:
    """Append one coordinator-owned snapshot and force it to durable storage."""

    experiment_root = experiment_root.resolve(strict=True)
    output = output or experiment_root / "queue_snapshots.jsonl"
    output = output.expanduser().resolve(strict=False)
    if output.parent != experiment_root:
        raise ValueError(
            "Queue snapshots must stay directly under the experiment root"
        )
    previous = last_jsonl_record(output)
    snapshot = build_queue_snapshot(build_status(experiment_root), previous)
    line = (
        json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    descriptor = os.open(output, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        remaining = line
        while remaining:
            remaining = remaining[os.write(descriptor, remaining):]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return snapshot


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--query-slurm", action="store_true")
    parser.add_argument("--summary-line", action="store_true")
    parser.add_argument(
        "--append-snapshot",
        type=Path,
        metavar="JSONL",
        help="append one periodic queue sample under the experiment root",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if args.append_snapshot:
        snapshot = append_queue_snapshot(args.experiment_root, args.append_snapshot)
        print(json.dumps(snapshot, ensure_ascii=False))
        return
    status = build_status(args.experiment_root, args.query_slurm)
    if args.summary_line:
        print(
            f"state={status['experiment_state']} "
            f"input={status['input_reconciliation_complete']} "
            f"processing={status['processing_complete']} "
            f"success={status['pipeline_success']} "
            f"documents={status['unique_documents']} "
            f"cpu_terminal={status['cpu']['terminal_documents']} "
            f"gpu_terminal={status['gpu']['terminal_tasks']} "
            f"final_terminal={status['finalization']['terminal_documents']}"
        )
        return
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
