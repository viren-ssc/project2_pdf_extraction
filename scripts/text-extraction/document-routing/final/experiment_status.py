#!/usr/bin/env python3

"""Report one scale experiment without broad user-job monitoring loops."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

from cpu_attempt_ledger import CpuAttemptLedger
from finalization_queue import FinalizationQueue
from gpu_task_queue import GpuTaskQueue


STATUS_SCHEMA_VERSION = "scale-experiment-status-1.0"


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
    return records


def task_type(record: dict[str, Any]) -> str:
    task = record.get("task")
    if isinstance(task, dict):
        return str(task.get("task_type") or "chart")
    return str(record.get("task_type") or "chart")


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
                    command, check=True, capture_output=True, text=True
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
            except (OSError, subprocess.CalledProcessError) as error:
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
    requested = int(configuration.get("requested_sample_size", 1000) or 1000)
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
    return {
        "status_schema_version": STATUS_SCHEMA_VERSION,
        "observed_epoch": int(time.time()),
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
        "cpu": cpu_status,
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


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--query-slurm", action="store_true")
    parser.add_argument("--summary-line", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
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
