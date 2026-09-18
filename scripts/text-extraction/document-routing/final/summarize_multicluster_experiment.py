"""Summarize one shared-marker multi-cluster extraction experiment."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    """Parse report inputs."""

    parser = argparse.ArgumentParser(
        description="Create per-document and aggregate multi-cluster reports."
    )
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--run-folder-list", type=Path, required=True)
    parser.add_argument("--original-records", type=int, required=True)
    parser.add_argument("--submitted-epoch", type=int, required=True)
    parser.add_argument("--partial", action="store_true")
    return parser.parse_args()


def read_timing_folder(folder: Path) -> dict[int, dict[str, Any]]:
    """Read seven-column atomic timing records keyed by one-based index."""

    records: dict[int, dict[str, Any]] = {}

    if not folder.is_dir():
        return records

    for path in sorted(folder.glob("*.tsv")):
        fields = path.read_text(encoding="utf-8").strip().split("\t")

        if len(fields) != 7:
            continue

        index, cluster, node, job_id, started, ended, status = fields
        records[int(index)] = {
            "cluster": cluster,
            "node": node,
            "job_id": job_id,
            "started_epoch": int(started),
            "ended_epoch": int(ended),
            "runtime_seconds": int(ended) - int(started),
            "status": status,
        }

    return records


def read_status_folder(folder: Path) -> dict[int, str]:
    """Read atomic status markers keyed by their numeric filename."""

    if not folder.is_dir():
        return {}

    return {
        int(path.stem): path.read_text(encoding="utf-8").strip()
        for path in sorted(folder.glob("*.status"))
        if path.stem.isdigit()
    }


def read_json_records(paths: list[Path]) -> list[dict[str, Any]]:
    """Read valid JSON objects from a list of queue record paths."""

    records: list[dict[str, Any]] = []

    for path in sorted(paths):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        if isinstance(value, dict):
            records.append(value)

    return records


def read_gpu_submissions(path: Path) -> list[dict[str, Any]]:
    """Read GPU pool submission outcomes recorded by the coordinator."""

    if not path.is_file():
        return []

    records = []

    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")

        for row in reader:
            try:
                submitted_epoch = int(row.get("submitted_epoch", ""))
                requested_workers = int(row.get("requested_workers", ""))
            except ValueError:
                continue

            records.append({
                **row,
                "submitted_epoch": submitted_epoch,
                "requested_workers": requested_workers,
            })

    return records


def read_gpu_shell_statuses(folder: Path) -> list[dict[str, Any]]:
    """Read persistent worker wrapper exit records."""

    records = []

    if not folder.is_dir():
        return records

    for path in sorted(folder.glob("*.tsv")):
        fields = path.read_text(encoding="utf-8").strip().split("\t")

        if len(fields) != 9:
            continue

        (
            worker_id,
            cluster,
            gpu_target,
            job_id,
            array_task_id,
            node,
            started,
            ended,
            status,
        ) = fields
        records.append({
            "worker_id": worker_id,
            "cluster": cluster,
            "gpu_target": gpu_target,
            "job_id": job_id,
            "array_task_id": array_task_id,
            "node": node,
            "started_epoch": int(started),
            "ended_epoch": int(ended),
            "runtime_seconds": int(ended) - int(started),
            "status": status,
        })

    return records


def physical_gpu_allocation_seconds(records: list[dict[str, Any]]) -> float:
    """Count concurrent callers on one service as one GPU allocation."""

    service_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total_seconds = 0.0

    for record in records:
        service_identity = str(record.get("service_identity") or "").strip()
        if service_identity:
            service_records[service_identity].append(record)
            continue
        runtime = record.get("runtime_seconds")
        if isinstance(runtime, (int, float)) and runtime >= 0:
            total_seconds += float(runtime)

    for callers in service_records.values():
        intervals = []
        fallback_runtimes = []
        for caller in callers:
            started = caller.get("started_epoch", caller.get("allocated_epoch"))
            ended = caller.get("ended_epoch")
            runtime = caller.get("runtime_seconds")
            if (
                isinstance(started, (int, float))
                and isinstance(ended, (int, float))
                and ended >= started
            ):
                intervals.append((float(started), float(ended)))
            if isinstance(runtime, (int, float)) and runtime >= 0:
                fallback_runtimes.append(float(runtime))

        merged_seconds = 0.0
        if intervals:
            current_start, current_end = sorted(intervals)[0]
            for started, ended in sorted(intervals)[1:]:
                if started <= current_end:
                    current_end = max(current_end, ended)
                else:
                    merged_seconds += current_end - current_start
                    current_start, current_end = started, ended
            merged_seconds += current_end - current_start
        total_seconds += max(
            merged_seconds,
            max(fallback_runtimes, default=0.0),
        )

    return total_seconds


def physical_gpu_allocations_by_cluster(
    records: list[dict[str, Any]],
) -> Counter[str]:
    """Count one physical allocation for all callers on a service."""

    allocations: Counter[str] = Counter()
    service_identities: set[str] = set()
    for record in records:
        cluster = str(record.get("cluster") or "")
        if not cluster:
            continue
        service_identity = str(record.get("service_identity") or "").strip()
        if not service_identity:
            allocations[cluster] += 1
        elif service_identity not in service_identities:
            service_identities.add(service_identity)
            allocations[cluster] += 1
    return allocations


def metric_summary(values: list[float]) -> dict[str, float | int | None]:
    """Summarize one timing metric without retaining every sample."""

    if not values:
        return {
            "count": 0,
            "total_seconds": 0.0,
            "median_seconds": None,
            "p95_seconds": None,
            "max_seconds": None,
        }

    return {
        "count": len(values),
        "total_seconds": round(sum(values), 4),
        "median_seconds": round(statistics.median(values), 4),
        "p95_seconds": percentile(values, 0.95),
        "max_seconds": round(max(values), 4),
    }


def grouped_metric_summary(
    records: list[dict[str, Any]],
    value_field: str,
    group_field: str = "cluster",
) -> dict[str, dict[str, float | int | None]]:
    """Summarize a numeric field for each cluster or GPU target."""

    grouped: dict[str, list[float]] = {}

    for record in records:
        group = str(record.get(group_field) or "")
        value = record.get(value_field)

        if not group or value in (None, ""):
            continue

        grouped.setdefault(group, []).append(float(value))

    return {
        group: metric_summary(values)
        for group, values in sorted(grouped.items())
    }


def max_rss_gb(value: object) -> float | None:
    """Convert the common Slurm MaxRSS suffixes to binary gigabytes."""

    text = str(value or "").strip().upper()
    if not text:
        return None
    multipliers = {
        "K": 1 / (1024 * 1024),
        "M": 1 / 1024,
        "G": 1.0,
        "T": 1024.0,
    }
    suffix = text[-1]
    try:
        return float(text[:-1]) * multipliers[suffix]
    except (KeyError, ValueError):
        return None


def cpu_attempt_metrics(experiment_root: Path) -> dict[str, Any]:
    """Summarize durable CPU attempts, including work repeated by retries."""

    attempts = read_json_records(list(
        (experiment_root / "cpu-attempt-ledger").glob("attempts/*/*.json")
    ))
    attempts_by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
    runtimes = []
    rss_values = []
    for attempt in attempts:
        attempts_by_document[str(attempt.get("document_id") or "unknown")].append(
            attempt
        )
        started = attempt.get("started_epoch")
        ended = attempt.get("ended_epoch")
        if started not in (None, "") and ended not in (None, ""):
            runtimes.append(float(max(0, int(ended) - int(started))))
        rss = max_rss_gb(attempt.get("max_rss"))
        if rss is not None:
            rss_values.append(rss)
    duplicate_runtimes = []
    for document_attempts in attempts_by_document.values():
        ordered = sorted(
            document_attempts,
            key=lambda item: int(item.get("attempt", 0) or 0),
        )
        for attempt in ordered[:-1]:
            started = attempt.get("started_epoch")
            ended = attempt.get("ended_epoch")
            if started not in (None, "") and ended not in (None, ""):
                duplicate_runtimes.append(float(max(0, int(ended) - int(started))))
    return {
        "attempts": len(attempts),
        "successful_attempts": sum(
            attempt.get("outcome") in {"success", "recovered_success"}
            for attempt in attempts
        ),
        "failed_attempts": sum(
            attempt.get("outcome") == "failed" for attempt in attempts
        ),
        "runtime_seconds": metric_summary(runtimes),
        "max_rss_gb": {
            "count": len(rss_values),
            "median_gb": (
                round(statistics.median(rss_values), 4) if rss_values else None
            ),
            "p95_gb": percentile(rss_values, 0.95),
            "max_gb": round(max(rss_values), 4) if rss_values else None,
        },
        "failure_causes": dict(Counter(
            str(attempt.get("failure_cause"))
            for attempt in attempts
            if attempt.get("failure_cause")
        )),
        "attempts_by_cluster": dict(Counter(
            str(attempt.get("cluster") or "unknown") for attempt in attempts
        )),
        "attempts_by_node": dict(Counter(
            str(attempt.get("node") or "unknown") for attempt in attempts
        )),
        "documents_retried": sum(
            len(document_attempts) > 1
            for document_attempts in attempts_by_document.values()
        ),
        "duplicate_attempts": sum(
            max(0, len(document_attempts) - 1)
            for document_attempts in attempts_by_document.values()
        ),
        "duplicate_runtime_seconds": round(sum(duplicate_runtimes), 4),
    }


def gpu_task_metrics(
    manifests: list[dict[str, Any]],
    terminals: list[dict[str, Any]],
    attempts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Report lifecycle counts and timings by task category and model."""

    types_by_id = {}
    for record in manifests:
        task = record.get("task")
        task_value = task if isinstance(task, dict) else {}
        types_by_id[str(record.get("task_id"))] = str(
            task_value.get("task_type") or record.get("task_type") or "chart"
        )
    terminals_by_id = {
        str(record.get("task_id")): record for record in terminals
    }
    attempts_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for attempt in attempts:
        attempts_by_id[str(attempt.get("task_id") or "")].append(attempt)
    result: dict[str, Any] = {}
    for task_id, category in types_by_id.items():
        model_kind = "chandra" if category == "chandra_ocr" else "granite"
        for key in (f"task_type:{category}", f"model:{model_kind}"):
            group = result.setdefault(key, {
                "created": 0,
                "logical_tasks": 0,
                "completed": 0,
                "successful": 0,
                "failed": 0,
                "attempts": 0,
                "retries": 0,
                "queue_wait_seconds": [],
                "inference_seconds": [],
            })
            group["created"] += 1
            group["logical_tasks"] += 1
            terminal = terminals_by_id.get(task_id)
            if terminal:
                group["completed"] += 1
                group["successful"] += terminal.get("status") == "success"
                group["failed"] += terminal.get("status") == "failed"
            task_attempts = attempts_by_id.get(task_id, [])
            group["attempts"] += len(task_attempts)
            group["retries"] += sum(
                int(attempt.get("attempt", 1) or 1) > 1
                for attempt in task_attempts
            )
            group["queue_wait_seconds"].extend(
                float(attempt["queue_wait_seconds"])
                for attempt in task_attempts
                if isinstance(attempt.get("queue_wait_seconds"), (int, float))
            )
            group["inference_seconds"].extend(
                float(attempt["inference_seconds"])
                for attempt in task_attempts
                if isinstance(attempt.get("inference_seconds"), (int, float))
            )
    for group in result.values():
        group["queue_wait_seconds"] = metric_summary(group["queue_wait_seconds"])
        group["inference_seconds"] = metric_summary(group["inference_seconds"])
    return result


def jsonl_objects(path: Path) -> list[dict[str, Any]]:
    """Read valid objects from an append-only telemetry file."""

    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            records.append(value)
    return records


def service_gpu_metrics(
    service_root: Path | None,
    terminals: list[dict[str, Any]],
) -> dict[str, Any]:
    """Derive per-slot utilization, idle time, throughput, and startup time."""

    if service_root is None:
        return {"slots": {}, "total_observed_gpu_seconds": 0.0}
    samples_by_slot: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in (service_root / "telemetry").glob("gpu-*.jsonl"):
        slot = path.stem.removeprefix("gpu-")
        samples_by_slot[slot].extend(jsonl_objects(path))
    startup_by_slot: dict[str, list[float]] = defaultdict(list)
    for path in (service_root / "accepted").glob("slot-*-generation-*.json"):
        record = optional_json(path)
        started = record.get("server_started_epoch")
        accepted = record.get("recorded_epoch")
        slot = record.get("slot")
        if (
            slot not in (None, "")
            and started not in (None, "")
            and accepted not in (None, "")
        ):
            startup_by_slot[str(slot)].append(
                float(max(0, int(accepted) - int(started)))
            )
    completed_by_slot = Counter()
    for terminal in terminals:
        identity = str(terminal.get("service_identity") or "")
        parts = identity.split(":")
        if len(parts) >= 2 and parts[1].isdigit():
            completed_by_slot[parts[1]] += 1
    slots: dict[str, dict[str, Any]] = {}
    total_observed = 0.0
    for slot, samples in sorted(samples_by_slot.items()):
        ordered = sorted(
            samples,
            key=lambda item: int(item.get("sampled_epoch", 0) or 0),
        )
        epochs = [
            int(sample["sampled_epoch"])
            for sample in ordered
            if sample.get("sampled_epoch") not in (None, "")
        ]
        intervals = [
            later - earlier
            for earlier, later in zip(epochs, epochs[1:])
            if 0 < later - earlier <= 60
        ]
        nominal_interval = statistics.median(intervals) if intervals else 15.0
        observed_seconds = 0.0
        idle_seconds = 0.0
        utilizations = []
        for index, sample in enumerate(ordered):
            utilization = sample.get("utilization_percent")
            if not isinstance(utilization, (int, float)):
                continue
            utilizations.append(float(utilization))
            duration = nominal_interval
            if index + 1 < len(ordered):
                duration = min(
                    max(
                        0,
                        int(ordered[index + 1].get("sampled_epoch", 0))
                        - int(sample.get("sampled_epoch", 0)),
                    ),
                    nominal_interval * 2,
                )
            observed_seconds += duration
            if float(utilization) <= 5.0:
                idle_seconds += duration
        total_observed += observed_seconds
        tasks = completed_by_slot[slot]
        slots[slot] = {
            "model_kind": next((
                sample.get("model_kind") for sample in reversed(ordered)
                if sample.get("model_kind")
            ), None),
            "gpu_uuid": next((
                sample.get("gpu_uuid") for sample in reversed(ordered)
                if sample.get("gpu_uuid")
            ), None),
            "samples": len(utilizations),
            "mean_utilization_percent": (
                round(statistics.mean(utilizations), 4) if utilizations else None
            ),
            "observed_seconds": round(observed_seconds, 4),
            "idle_seconds": round(idle_seconds, 4),
            "idle_percent": (
                round(idle_seconds * 100 / observed_seconds, 4)
                if observed_seconds else None
            ),
            "idle_threshold_percent": 5.0,
            "nominal_sampling_interval_seconds": nominal_interval,
            "measurement_method": "sample_weighted_nvidia_smi",
            "completed_tasks": tasks,
            "tasks_per_gpu_hour": (
                round(tasks / (observed_seconds / 3600), 4)
                if observed_seconds else None
            ),
            "model_startup_seconds": metric_summary(startup_by_slot.get(slot, [])),
        }
    return {
        "slots": slots,
        "total_observed_gpu_seconds": round(total_observed, 4),
    }


def write_frozen_report(path: Path, report: dict[str, Any]) -> bool:
    """Create a baseline once so later reruns cannot silently replace it."""

    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    return True


def stage_wall_seconds(records: list[dict[str, Any]]) -> int | None:
    """Return elapsed wall time from the first start to the last end."""

    starts = [
        int(record["started_epoch"])
        for record in records
        if record.get("started_epoch") not in (None, "")
    ]
    ends = [
        int(record["ended_epoch"])
        for record in records
        if record.get("ended_epoch") not in (None, "")
    ]

    if not starts or not ends:
        return None

    return max(0, max(ends) - min(starts))


def percentile(values: list[float], fraction: float) -> float | None:
    """Return a nearest-rank percentile for a small experiment."""

    if not values:
        return None

    ordered = sorted(values)
    index = max(
        0,
        min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1),
    )
    return round(ordered[index], 4)


def optional_json(path: Path) -> dict[str, Any]:
    """Read an optional JSON object."""

    if not path.is_file():
        return {}

    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def read_committed_task_manifests(
    queue_root: Path,
) -> tuple[list[dict[str, Any]], set[str], int]:
    """Read the authoritative task set from committed document producers."""

    publication_paths: dict[int, Path] = {}
    publication_errors = 0

    for path in sorted(
        queue_root.glob(
            "batches/batch-*/document-publications/*.json"
        )
    ):
        try:
            document_index = int(path.stem)
        except ValueError:
            continue

        if document_index > 0:
            publication_paths[document_index] = path

    manifests: list[dict[str, Any]] = []
    committed_task_ids: set[str] = set()

    for producer_path in sorted((queue_root / "producers").glob("*.json")):
        try:
            producer = optional_json(producer_path)
        except (OSError, json.JSONDecodeError):
            publication_errors += 1
            continue

        if (
            producer.get("status") != "success"
            or producer.get("publication_state") != "committed"
        ):
            continue

        try:
            document_index = int(producer.get("document_index", 0) or 0)
        except (TypeError, ValueError):
            publication_errors += 1
            continue

        publication_path = publication_paths.get(document_index)

        if publication_path is None:
            publication_errors += 1
            continue

        try:
            publication = optional_json(publication_path)
        except (OSError, json.JSONDecodeError):
            publication_errors += 1
            continue

        task_manifests = publication.get("task_manifests")
        producer_task_ids = producer.get("task_ids")

        if (
            document_index < 1
            or not isinstance(task_manifests, list)
            or any(not isinstance(item, dict) for item in task_manifests)
            or not isinstance(producer_task_ids, list)
        ):
            publication_errors += 1
            continue

        task_ids = [
            str(manifest.get("task_id") or "")
            for manifest in task_manifests
        ]
        publication_digest = publication.get("publication_digest")

        try:
            publication_document_index = int(
                publication.get("document_index", 0) or 0
            )
            publication_task_count = int(publication.get("task_count", -1))
            producer_task_count = int(producer.get("task_count", -1))
        except (TypeError, ValueError):
            publication_errors += 1
            continue

        if (
            not all(task_ids)
            or len(set(task_ids)) != len(task_ids)
            or task_ids != producer_task_ids
            or publication.get("task_ids") != task_ids
            or publication_document_index != document_index
            or publication_task_count != len(task_ids)
            or producer_task_count != len(task_ids)
            or not isinstance(publication_digest, str)
            or publication_digest != producer.get("publication_digest")
            or any(
                manifest.get("source_run_folder") != producer.get("run_folder")
                for manifest in task_manifests
            )
            or any(task_id in committed_task_ids for task_id in task_ids)
        ):
            publication_errors += 1
            continue

        manifests.extend(task_manifests)
        committed_task_ids.update(task_ids)

    return manifests, committed_task_ids, publication_errors


def summarize(args: argparse.Namespace) -> dict[str, Any]:
    """Write per-document CSV and aggregate JSON reports."""

    experiment_root = args.experiment_root.expanduser().resolve(strict=True)
    run_folder_list = args.run_folder_list.expanduser().resolve(strict=True)
    run_folders = [
        Path(line).expanduser().resolve()
        for line in run_folder_list.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    successful_list = experiment_root / "successful_run_folders.txt"
    successful_folders = [
        Path(line).expanduser().resolve()
        for line in (
            successful_list.read_text(encoding="utf-8").splitlines()
            if successful_list.is_file()
            else []
        )
        if line.strip()
    ]
    successful_positions = {
        folder: index for index, folder in enumerate(successful_folders, start=1)
    }
    cpu_timings = read_timing_folder(experiment_root / "cpu-timing")
    final_timings = read_timing_folder(experiment_root / "final-timing")
    cpu_statuses = read_status_folder(experiment_root / "cpu-status")
    final_statuses = read_status_folder(experiment_root / "final-status")
    queue_root = experiment_root / "gpu-queue"
    finalization_queue_root = experiment_root / "finalize-queue"
    resource_configuration = optional_json(
        experiment_root / "resource_configuration.json"
    )
    streaming_finalization = finalization_queue_root.is_dir()
    finalization_tasks = {
        int(record["document_index"]): record
        for record in read_json_records(list(
            finalization_queue_root.glob("batches/batch-*/tasks/*.task/task.json")
        ))
        if record.get("document_index") not in (None, "")
    }
    finalization_terminals = {
        int(record["document_index"]): record
        for record in read_json_records(list(
            finalization_queue_root.glob("batches/batch-*/terminal/*.json")
        ))
        if record.get("document_index") not in (None, "")
    }
    finalization_attempt_records = read_json_records(list(
        finalization_queue_root.glob("batches/batch-*/attempts/*/*.json")
    ))
    finalization_attempts_by_document: dict[int, list[dict[str, Any]]] = (
        defaultdict(list)
    )

    for attempt in finalization_attempt_records:
        document_index = int(attempt.get("document_index", 0) or 0)

        if document_index:
            finalization_attempts_by_document[document_index].append(attempt)

    finalization_submission_epoch: dict[int, int] = {}

    for submission in read_json_records(list(
        finalization_queue_root.glob("submissions/*/submission.json")
    )):
        submitted_epoch = submission.get("submission_epoch")

        if submitted_epoch in (None, ""):
            continue

        for document_index in submission.get("document_indices", []):
            index_value = int(document_index)
            previous = finalization_submission_epoch.get(index_value)

            if previous is None or int(submitted_epoch) < previous:
                finalization_submission_epoch[index_value] = int(submitted_epoch)
    (
        task_manifests,
        committed_task_ids,
        gpu_publication_errors,
    ) = read_committed_task_manifests(queue_root)
    partial_report = bool(args.partial or gpu_publication_errors)
    gpu_terminals = [
        record
        for record in read_json_records(list(
            queue_root.glob("batches/batch-*/terminal/*.json")
        ))
        if str(record.get("task_id") or "") in committed_task_ids
    ]
    gpu_attempts = [
        record
        for record in read_json_records(list(
            queue_root.glob("batches/batch-*/attempts/*/attempt-*.json")
        ))
        if str(record.get("task_id") or "") in committed_task_ids
    ]
    gpu_pending_paths = [
        path
        for path in queue_root.glob("batches/batch-*/pending/*.pending")
        if path.name.removesuffix(".pending") in committed_task_ids
    ]
    gpu_claim_paths = [
        path
        for path in queue_root.glob("batches/batch-*/claims/*.claim")
        if path.name.removesuffix(".claim") in committed_task_ids
    ]
    gpu_workers = read_json_records(list((queue_root / "workers").glob("*.json")))
    gpu_shell_statuses = read_gpu_shell_statuses(
        queue_root / "worker-shell-status"
    )
    gpu_allocation_records = list(gpu_shell_statuses)
    shell_worker_ids = {
        str(record.get("worker_id")) for record in gpu_shell_statuses
    }

    for worker in gpu_workers:
        worker_id = str(worker.get("worker_id") or "")

        if not worker_id or worker_id in shell_worker_ids:
            continue

        started = worker.get("allocated_epoch")
        ended = worker.get("ended_epoch")
        gpu_allocation_records.append({
            **worker,
            "started_epoch": started,
            "ended_epoch": ended,
            "runtime_seconds": (
                int(ended) - int(started)
                if started not in (None, "") and ended not in (None, "")
                else worker.get("allocation_lifetime_seconds")
            ),
            "status": "missing_shell_exit",
        })
    gpu_submissions = read_gpu_submissions(
        experiment_root / "gpu_worker_submissions.tsv"
    )
    task_ids_by_run: dict[str, list[str]] = defaultdict(list)
    terminals_by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    attempts_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for manifest in task_manifests:
        task_ids_by_run[str(manifest.get("source_run_folder") or "")].append(
            str(manifest.get("task_id") or "")
        )

    for terminal in gpu_terminals:
        terminals_by_run[
            str(terminal.get("source_run_folder") or "")
        ].append(terminal)

    for attempt in gpu_attempts:
        attempts_by_task[str(attempt.get("task_id") or "")].append(attempt)

    rows: list[dict[str, Any]] = []

    for index, run_folder in enumerate(run_folders, start=1):
        manifest = optional_json(run_folder / "routing_manifest.json")
        run_summary = optional_json(run_folder / "run_summary.json")
        cpu = cpu_timings.get(index, {})
        final_index = index if streaming_finalization else successful_positions.get(
            run_folder
        )
        final = final_timings.get(final_index or -1, {})
        final_end = final.get("ended_epoch")
        cpu_end = cpu.get("ended_epoch")
        final_started = final.get("started_epoch")
        final_task = finalization_tasks.get(index, {})
        final_terminal = finalization_terminals.get(index, {})
        final_attempts = finalization_attempts_by_document.get(index, [])
        readiness_epoch = final_task.get("readiness_epoch")
        gpu_readiness_epoch = final_task.get("gpu_terminal_epoch")
        submission_epoch = finalization_submission_epoch.get(index)
        final_status = final_statuses.get(
            final_index or -1, final.get("status", "missing")
        )
        run_key = str(run_folder)
        run_task_ids = task_ids_by_run.get(run_key, [])
        run_terminals = terminals_by_run.get(run_key, [])
        run_attempts = [
            attempt
            for task_id in run_task_ids
            for attempt in attempts_by_task.get(task_id, [])
        ]
        gpu_clusters = sorted({
            str(record.get("cluster"))
            for record in run_terminals
            if record.get("cluster") not in (None, "", "coordinator")
        })
        gpu_targets = sorted({
            str(record.get("gpu_target"))
            for record in run_terminals
            if record.get("gpu_target") not in (None, "", "none")
        })
        gpu_terminal_epochs = [
            int(record["completed_epoch"])
            for record in run_terminals
            if record.get("completed_epoch") not in (None, "")
        ]
        rows.append({
            "document_index": index,
            "run_name": run_folder.name,
            "source_pdf": manifest.get("source_pdf", ""),
            "pages": run_summary.get("pages", manifest.get("page_count", "")),
            "cpu_cluster": cpu.get("cluster", ""),
            "cpu_node": cpu.get("node", ""),
            "cpu_job_id": cpu.get("job_id", ""),
            "cpu_status": cpu_statuses.get(index, cpu.get("status", "missing")),
            "cpu_runtime_seconds": cpu.get("runtime_seconds", ""),
            "cpu_completion_epoch": cpu_end or "",
            "gpu_readiness_epoch": gpu_readiness_epoch or "",
            "finalization_ready_epoch": readiness_epoch or "",
            "finalization_submission_epoch": submission_epoch or "",
            "final_cluster": final.get("cluster", ""),
            "final_node": final.get("node", ""),
            "final_job_id": final.get("job_id", ""),
            "final_status": final_status,
            "final_runtime_seconds": final.get("runtime_seconds", ""),
            "finalization_start_epoch": final_started or "",
            "finalization_end_epoch": final_end or "",
            "fully_usable_epoch": (
                final_end if run_summary.get("pipeline_complete", False) else ""
            ),
            "finalization_queue_wait_seconds": (
                max(0, int(final_started) - int(readiness_epoch))
                if final_started and readiness_epoch
                else ""
            ),
            "cpu_to_finalization_readiness_seconds": (
                max(0, int(readiness_epoch) - int(cpu_end))
                if readiness_epoch and cpu_end
                else ""
            ),
            "cpu_to_finalization_completion_seconds": (
                max(0, int(final_end) - int(cpu_end))
                if final_end and cpu_end
                else ""
            ),
            "end_to_end_seconds": (
                int(final_end) - args.submitted_epoch if final_end else ""
            ),
            "gpu_tasks_published": len(run_task_ids),
            "gpu_task_successes": sum(
                record.get("status") == "success" for record in run_terminals
            ),
            "gpu_task_failures": sum(
                record.get("status") == "failed" for record in run_terminals
            ),
            "gpu_attempts": len(run_attempts),
            "gpu_retries": sum(
                int(record.get("attempt", 1) or 1) > 1
                for record in run_attempts
            ),
            "gpu_clusters": ";".join(gpu_clusters),
            "gpu_targets": ";".join(gpu_targets),
            "gpu_last_terminal_epoch": (
                max(gpu_terminal_epochs) if gpu_terminal_epochs else ""
            ),
            "finalization_readiness_reason": final_task.get(
                "readiness_reason", ""
            ),
            "finalization_attempts": len(final_attempts),
            "finalization_stale_claim_recoveries": sum(
                attempt.get("outcome") == "stale_recovered"
                for attempt in final_attempts
            ),
            "finalization_terminal_status": final_terminal.get(
                "terminal_status", ""
            ),
            "finalization_terminal_error": final_terminal.get("error", ""),
            "finalization_command_success": bool(
                final_terminal.get("finalization_command_success", False)
            ) if streaming_finalization else final_status == "success",
            "finalized_with_terminal_gpu_failures": bool(
                final_terminal.get("finalization_command_success")
                and int(final_task.get("terminally_failed_gpu_tasks", 0) or 0) > 0
            ),
            "charts_detected": run_summary.get("charts_detected", ""),
            "charts_completed": run_summary.get("charts_completed", ""),
            "photographs_detected": run_summary.get(
                "photographs_detected", ""
            ),
            "photographs_completed": run_summary.get(
                "photographs_completed", ""
            ),
            "granite_model_load_seconds": run_summary.get(
                "granite_model_load_seconds", ""
            ),
            "granite_inference_seconds": run_summary.get(
                "granite_inference_seconds", ""
            ),
            "known_component_runtime_seconds": run_summary.get(
                "known_component_runtime_seconds", ""
            ),
            "pipeline_complete": bool(run_summary.get("pipeline_complete", False)),
        })

    csv_path = experiment_root / "multicluster_documents.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]) if rows else [])

        if rows:
            writer.writeheader()
            writer.writerows(rows)

    cpu_runtimes = [
        float(row["cpu_runtime_seconds"])
        for row in rows
        if row["cpu_runtime_seconds"] != ""
    ]
    end_to_end = [
        float(row["end_to_end_seconds"])
        for row in rows
        if row["end_to_end_seconds"] != ""
    ]
    completed = sum(bool(row["pipeline_complete"]) for row in rows)
    failed_documents = sum(
        not row["pipeline_complete"]
        and (
            row["cpu_status"] == "failed"
            or row["finalization_terminal_status"] in {
                "failed", "cpu_producer_failed", "coordinator_cutoff",
            }
        )
        for row in rows
    )
    partial_documents = max(0, len(rows) - completed - failed_documents)
    completed_pages = sum(
        int(row["pages"])
        for row in rows
        if row["pipeline_complete"]
        and isinstance(row["pages"], (int, float))
        and not isinstance(row["pages"], bool)
    )
    report_created_epoch = int(time.time())
    timing_ends = [
        record["ended_epoch"]
        for record in [*cpu_timings.values(), *final_timings.values()]
    ]
    timing_ends.extend(
        int(record["ended_epoch"])
        for record in gpu_allocation_records
        if record.get("ended_epoch") not in (None, "")
    )
    timing_ends.extend(
        int(record["completed_epoch"])
        for record in gpu_terminals
        if record.get("completed_epoch") not in (None, "")
    )
    if partial_report or not timing_ends:
        timing_ends.append(report_created_epoch)
    last_end = max(timing_ends)
    makespan_seconds = max(0, last_end - args.submitted_epoch)
    queue_metadata = optional_json(queue_root / "queue_metadata.json")
    production_complete = optional_json(
        queue_root / "cpu_production_complete.json"
    )
    successful_submissions = [
        record for record in gpu_submissions if record.get("status") == "success"
    ]
    submission_epoch_by_target = {
        (str(record.get("cluster")), str(record.get("gpu_target"))): int(
            record["submitted_epoch"]
        )
        for record in successful_submissions
    }
    worker_shell_metrics = []

    for worker in gpu_allocation_records:
        submitted = submission_epoch_by_target.get(
            (str(worker.get("cluster")), str(worker.get("gpu_target")))
        )
        allocated = worker.get("started_epoch")
        enriched = dict(worker)

        if submitted is not None and allocated not in (None, ""):
            enriched["queue_wait_seconds"] = max(
                0, int(allocated) - submitted
            )

        worker_shell_metrics.append(enriched)

    task_attempts_by_cluster = Counter(
        str(record.get("cluster"))
        for record in gpu_attempts
        if record.get("cluster") not in (None, "", "coordinator")
    )
    task_attempts_by_target = Counter(
        str(record.get("gpu_target"))
        for record in gpu_attempts
        if record.get("gpu_target") not in (None, "", "none")
    )
    worker_terminals = [
        record
        for record in gpu_terminals
        if record.get("cluster") not in (None, "", "coordinator")
    ]
    successful_worker_terminals = [
        record for record in worker_terminals if record.get("status") == "success"
    ]
    requested_workers_by_cluster = Counter()

    for record in successful_submissions:
        requested_workers_by_cluster[str(record["cluster"])] += int(
            record.get("requested_workers", 0) or 0
        )

    allocated_workers_by_cluster = physical_gpu_allocations_by_cluster(
        gpu_allocation_records
    )
    task_runtimes = [
        float(record["attempt_runtime_seconds"])
        for record in gpu_terminals
        if record.get("attempt_runtime_seconds") not in (None, "")
    ]
    task_published_epochs = [
        int(record["published_epoch"])
        for record in task_manifests
        if record.get("published_epoch") not in (None, "")
    ]
    task_terminal_epochs = [
        int(record["completed_epoch"])
        for record in gpu_terminals
        if record.get("completed_epoch") not in (None, "")
    ]
    gpu_submission_epochs = [
        int(record["submitted_epoch"]) for record in gpu_submissions
    ]
    if partial_report and len(gpu_terminals) < len(task_manifests):
        gpu_stage_end = report_created_epoch
    elif task_terminal_epochs:
        gpu_stage_end = max(task_terminal_epochs)
    else:
        gpu_stage_end = int(
            production_complete.get("completed_epoch", report_created_epoch)
        )
    gpu_stage_wall = (
        max(0, gpu_stage_end - min(gpu_submission_epochs))
        if gpu_submission_epochs
        else None
    )
    queue_processing_wall = (
        max(0, max(task_terminal_epochs) - min(task_published_epochs))
        if task_terminal_epochs and task_published_epochs
        else 0 if production_complete and not task_manifests else None
    )
    global_gpu_completion_epoch = (
        max(task_terminal_epochs)
        if task_terminal_epochs
        else production_complete.get("completed_epoch")
    )
    allocated_epochs = [
        int(record["started_epoch"])
        for record in gpu_allocation_records
        if record.get("started_epoch") not in (None, "")
    ]
    first_gpu_allocation_epoch = min(allocated_epochs) if allocated_epochs else None
    finalized_before_global_gpu_completion = sum(
        row["finalization_end_epoch"] not in (None, "")
        and global_gpu_completion_epoch not in (None, "")
        and int(row["finalization_end_epoch"]) < int(global_gpu_completion_epoch)
        for row in rows
    )
    zero_picture_without_gpu_allocation = sum(
        row["gpu_tasks_published"] == 0
        and row["finalization_start_epoch"] not in (None, "")
        and (
            first_gpu_allocation_epoch is None
            or int(row["finalization_start_epoch"]) < first_gpu_allocation_epoch
        )
        for row in rows
    )
    expected_cleanup_workers = sum(
        record.get("status") == "expected_cleanup"
        for record in gpu_shell_statuses
    )
    failed_worker_exits = sum(
        record.get("status") not in {"success", "expected_cleanup"}
        for record in gpu_allocation_records
    )
    cpu_stage_wall = stage_wall_seconds(list(cpu_timings.values()))
    finalize_stage_wall = stage_wall_seconds(list(final_timings.values()))
    measured_stage_walls = [
        value
        for value in (cpu_stage_wall, gpu_stage_wall, finalize_stage_wall)
        if value is not None and value > 0
    ]
    bottleneck_stage_wall = max(measured_stage_walls, default=None)
    service_root_value = (
        resource_configuration.get("gpu", {}).get("service_session_root")
    )
    service_root = Path(service_root_value) if service_root_value else None
    validated_services = optional_json(
        service_root / "validated_services.json"
    ) if service_root else {}
    gpu_telemetry_samples = 0
    vllm_telemetry_samples = 0
    gpu_samples_by_slot: dict[str, int] = {}
    vllm_samples_by_slot: dict[str, int] = {}
    if service_root:
        for telemetry_path in (service_root / "telemetry").glob("gpu-*.csv"):
            sample_count = sum(
                bool(line.strip())
                for line in telemetry_path.read_text(encoding="utf-8").splitlines()
            )
            slot = telemetry_path.stem.removeprefix("gpu-")
            gpu_samples_by_slot[slot] = sample_count
            gpu_telemetry_samples += sample_count
        for telemetry_path in (service_root / "telemetry").glob("vllm-*.prom.tsv"):
            sample_count = sum(
                bool(line.strip())
                for line in telemetry_path.read_text(encoding="utf-8").splitlines()
            )
            slot = telemetry_path.name.removeprefix("vllm-").removesuffix(
                ".prom.tsv"
            )
            vllm_samples_by_slot[slot] = sample_count
            vllm_telemetry_samples += sample_count
    request_records = [
        {**request, "model_kind": terminal.get("model_kind")}
        for terminal in gpu_terminals
        for request in terminal.get("model_requests", [])
        if isinstance(request, dict)
    ]
    cpu_attempt_summary = cpu_attempt_metrics(experiment_root)
    gpu_task_summary = gpu_task_metrics(
        task_manifests, gpu_terminals, gpu_attempts
    )
    gpu_service_summary = service_gpu_metrics(service_root, gpu_terminals)
    allocated_gpu_seconds = physical_gpu_allocation_seconds(
        gpu_allocation_records
    )
    observed_gpu_seconds = float(
        gpu_service_summary["total_observed_gpu_seconds"]
    )
    if allocated_gpu_seconds:
        measured_gpu_seconds = allocated_gpu_seconds
        gpu_hours_source = "worker_allocation_records"
    else:
        measured_gpu_seconds = observed_gpu_seconds
        gpu_hours_source = (
            "sampled_service_telemetry_lower_bound"
            if observed_gpu_seconds else "unavailable"
        )
    snapshots = jsonl_objects(experiment_root / "queue_snapshots.jsonl")
    layout_history = []
    previous_layout: dict[str, Any] | None = None
    for snapshot in snapshots:
        layout = snapshot.get("service_layout", {}).get("active_by_model", {})
        if layout != previous_layout:
            layout_history.append({
                "observed_epoch": snapshot.get("observed_epoch"),
                "active_by_model": layout,
            })
            previous_layout = layout
    peak_nonterminal = {
        model_kind: max((
            int(snapshot.get("models", {}).get(model_kind, {}).get(
                "nonterminal", 0
            ) or 0)
            for snapshot in snapshots
        ), default=0)
        for model_kind in ("granite", "chandra")
    }
    summary = {
        "report_schema_version": "3.0-streaming-finalization",
        "submitted_epoch": args.submitted_epoch,
        "requested_resources": resource_configuration,
        "original_records": args.original_records,
        "valid_pdfs": len(rows),
        "excluded_records": max(0, args.original_records - len(rows)),
        "cpu_successes": sum(row["cpu_status"] == "success" for row in rows),
        "finalize_successes": sum(
            row["final_status"] == "success" for row in rows
        ),
        "finalization_command_successes": sum(
            bool(row["finalization_command_success"]) for row in rows
        ),
        "finalization_command_failures": sum(
            row["finalization_terminal_status"] == "failed"
            if streaming_finalization
            else row["final_status"] == "failed"
            for row in rows
        ),
        "finalization_coordinator_cutoffs": sum(
            row["finalization_terminal_status"] == "coordinator_cutoff"
            for row in rows
        ),
        "finalization_attempts": len(finalization_attempt_records),
        "finalization_stale_claim_recoveries": sum(
            record.get("outcome") == "stale_recovered"
            for record in finalization_attempt_records
        ),
        "finalized_with_terminal_gpu_failures": sum(
            bool(row["finalized_with_terminal_gpu_failures"]) for row in rows
        ),
        "documents_finalized_before_global_gpu_completion": (
            finalized_before_global_gpu_completion
        ),
        "zero_picture_documents_finalized_before_gpu_allocation": (
            zero_picture_without_gpu_allocation
        ),
        "pipeline_complete": completed,
        "pipeline_incomplete": len(rows) - completed,
        "document_outcomes": {
            "completed": completed,
            "partial": partial_documents,
            "failed": failed_documents,
        },
        "cpu_cluster_counts": dict(Counter(
            row["cpu_cluster"] for row in rows if row["cpu_cluster"]
        )),
        "final_cluster_counts": dict(Counter(
            row["final_cluster"] for row in rows if row["final_cluster"]
        )),
        "gpu_tasks_published": len(task_manifests),
        "gpu_publication_errors": gpu_publication_errors,
        "gpu_task_successes": sum(
            record.get("status") == "success" for record in gpu_terminals
        ),
        "gpu_task_failures": sum(
            record.get("status") == "failed" for record in gpu_terminals
        ),
        "gpu_pending_tasks": len(gpu_pending_paths),
        "gpu_active_claims": len(gpu_claim_paths),
        "gpu_queue_complete": bool(
            production_complete
            and gpu_publication_errors == 0
            and len(task_manifests) == len(gpu_terminals)
            and not gpu_pending_paths
            and not gpu_claim_paths
        ),
        "gpu_tasks_processed_by_cluster": dict(Counter(
            str(record["cluster"]) for record in worker_terminals
        )),
        "gpu_tasks_processed_by_gpu_target": dict(Counter(
            str(record["gpu_target"]) for record in worker_terminals
        )),
        "gpu_successful_tasks_by_cluster": dict(Counter(
            str(record["cluster"]) for record in successful_worker_terminals
        )),
        "gpu_successful_tasks_by_gpu_target": dict(Counter(
            str(record["gpu_target"])
            for record in successful_worker_terminals
        )),
        "gpu_attempts_by_cluster": dict(task_attempts_by_cluster),
        "gpu_attempts_by_gpu_target": dict(task_attempts_by_target),
        "gpu_attempt_count": len(gpu_attempts),
        "gpu_retry_count": sum(
            int(record.get("attempt", 1) or 1) > 1
            for record in gpu_attempts
        ),
        "gpu_recovered_stale_claims": sum(
            record.get("outcome") in {
                "stale_recovered",
                "stale_claim_existing_success",
            }
            for record in gpu_attempts
        ),
        "gpu_worker_submissions": len(gpu_submissions),
        "gpu_worker_submission_failures": sum(
            record.get("status") != "success" for record in gpu_submissions
        ),
        "gpu_worker_submission_failures_by_cluster": dict(Counter(
            str(record["cluster"])
            for record in gpu_submissions
            if record.get("status") != "success"
        )),
        "gpu_worker_submissions_by_cluster": dict(Counter(
            str(record["cluster"])
            for record in successful_submissions
        )),
        "gpu_worker_submission_epoch_by_cluster": {
            cluster: min(
                int(record["submitted_epoch"])
                for record in gpu_submissions
                if str(record.get("cluster")) == cluster
            )
            for cluster in sorted({
                str(record.get("cluster"))
                for record in gpu_submissions
                if record.get("cluster") not in (None, "")
            })
        },
        "gpu_workers_requested_by_cluster": dict(requested_workers_by_cluster),
        "gpu_workers_allocated_by_cluster": dict(allocated_workers_by_cluster),
        "gpu_workers_never_allocated_by_cluster": {
            cluster: max(
                0,
                requested - allocated_workers_by_cluster.get(cluster, 0),
            )
            for cluster, requested in sorted(
                requested_workers_by_cluster.items()
            )
        },
        "gpu_worker_allocations": sum(allocated_workers_by_cluster.values()),
        "gpu_worker_process_records": len(gpu_workers),
        "gpu_client_concurrency_observed_by_model": {
            model_kind: max(
                int(record.get("client_concurrency") or 1)
                for record in gpu_workers
                if str(record.get("model_kind") or "granite") == model_kind
            )
            for model_kind in sorted({
                str(record.get("model_kind") or "granite")
                for record in gpu_workers
            })
        },
        "gpu_queue_callers_by_model": dict(Counter(
            str(record.get("model_kind") or "granite")
            for record in gpu_workers
        )),
        "physical_gpu_allocation_seconds": round(allocated_gpu_seconds, 4),
        "physical_gpu_allocation_seconds_by_cluster": {
            cluster: round(physical_gpu_allocation_seconds([
                record
                for record in gpu_allocation_records
                if str(record.get("cluster") or "") == cluster
            ]), 4)
            for cluster in sorted(allocated_workers_by_cluster)
        },
        "gpu_worker_expected_cleanup_count": expected_cleanup_workers,
        "gpu_worker_failure_count": failed_worker_exits,
        "gpu_worker_job_exit_counts": dict(Counter(
            str(record["status"]) for record in gpu_shell_statuses
        )),
        "gpu_queue_wait_seconds_by_cluster": grouped_metric_summary(
            worker_shell_metrics, "queue_wait_seconds"
        ),
        "gpu_worker_allocation_seconds_by_cluster": grouped_metric_summary(
            gpu_allocation_records, "runtime_seconds"
        ),
        "gpu_model_loading_seconds_by_cluster": grouped_metric_summary(
            gpu_workers, "model_load_seconds"
        ),
        "gpu_inference_seconds_by_cluster": grouped_metric_summary(
            gpu_attempts, "inference_seconds"
        ),
        "gpu_task_runtime_seconds": metric_summary(task_runtimes),
        "reserved_service_telemetry": {
            "validated_services": validated_services.get("services", []),
            "gpu_samples": gpu_telemetry_samples,
            "vllm_metric_samples": vllm_telemetry_samples,
            "gpu_samples_by_slot": gpu_samples_by_slot,
            "vllm_metric_samples_by_slot": vllm_samples_by_slot,
            "request_count": len(request_records),
            "request_count_by_model": dict(Counter(
                str(record.get("model_kind") or "unknown")
                for record in request_records
            )),
            "request_latency_seconds": metric_summary([
                float(record.get("latency_seconds", record.get("runtime_seconds")))
                for record in request_records
                if record.get("latency_seconds", record.get("runtime_seconds"))
                not in (None, "")
            ]),
        },
        "baseline_metrics": {
            "cpu_attempts": cpu_attempt_summary,
            "gpu_tasks": gpu_task_summary,
            "gpu_slots": gpu_service_summary,
            "queue_snapshots": {
                "path": "queue_snapshots.jsonl",
                "samples": len(snapshots),
                "first_observed_epoch": (
                    snapshots[0].get("observed_epoch") if snapshots else None
                ),
                "last_observed_epoch": (
                    snapshots[-1].get("observed_epoch") if snapshots else None
                ),
                "peak_nonterminal_tasks_by_model": peak_nonterminal,
                "layout_history": layout_history,
                "model_switch_events": max((
                    int(snapshot.get("model_switch_events", 0) or 0)
                    for snapshot in snapshots
                ), default=0),
                "rebalance_snapshots": max((
                    int(snapshot.get("rebalance_snapshots", 0) or 0)
                    for snapshot in snapshots
                ), default=0),
                "latest_rebalance": next((
                    snapshot.get("latest_rebalance")
                    for snapshot in reversed(snapshots)
                    if snapshot.get("latest_rebalance")
                ), None),
            },
            "cpu_hours_per_completed_pdf": (
                round(
                    float(cpu_attempt_summary["runtime_seconds"]["total_seconds"])
                    / 3600 / completed,
                    6,
                )
                if completed else None
            ),
            "gpu_hours_per_completed_pdf": (
                round(measured_gpu_seconds / 3600 / completed, 6)
                if completed else None
            ),
            "gpu_hours_measurement_source": gpu_hours_source,
            "fully_usable_epoch_field": "multicluster_documents.csv:fully_usable_epoch",
        },
        "gpu_queue_configuration": {
            "max_attempts": queue_metadata.get("max_attempts"),
            "lease_seconds": queue_metadata.get("lease_seconds"),
            "batch_documents": queue_metadata.get("batch_documents"),
        },
        "cpu_production_complete_epoch": production_complete.get(
            "completed_epoch"
        ),
        "gpu_first_task_published_epoch": (
            min(task_published_epochs) if task_published_epochs else None
        ),
        "gpu_last_task_terminal_epoch": (
            max(task_terminal_epochs) if task_terminal_epochs else None
        ),
        "cpu_stage_wall_seconds": cpu_stage_wall,
        "gpu_stage_wall_seconds": gpu_stage_wall,
        "gpu_queue_processing_wall_seconds": queue_processing_wall,
        "finalize_stage_wall_seconds": finalize_stage_wall,
        "cpu_to_finalization_readiness_seconds": metric_summary([
            float(row["cpu_to_finalization_readiness_seconds"])
            for row in rows
            if row["cpu_to_finalization_readiness_seconds"] != ""
        ]),
        "finalization_queue_wait_seconds": metric_summary([
            float(row["finalization_queue_wait_seconds"])
            for row in rows
            if row["finalization_queue_wait_seconds"] != ""
        ]),
        "cpu_to_finalization_completion_seconds": metric_summary([
            float(row["cpu_to_finalization_completion_seconds"])
            for row in rows
            if row["cpu_to_finalization_completion_seconds"] != ""
        ]),
        "makespan_seconds": makespan_seconds,
        "report_created_epoch": report_created_epoch,
        "partial_report": partial_report,
        "completed_pdfs_per_hour": round(
            completed / (makespan_seconds / 3600), 4
        ) if makespan_seconds else None,
        "completed_pages": completed_pages,
        "completed_pages_per_hour": round(
            completed_pages / (makespan_seconds / 3600), 4
        ) if makespan_seconds else None,
        "eight_million_pdf_projection": {
            "workload_scope": "estimate for this workload distribution and hardware allocation, not a universal production guarantee",
            "observed_throughput_pdfs_per_hour": round(
                completed / (makespan_seconds / 3600), 4
            ) if makespan_seconds and completed else None,
            "observed_hours": round(
                8_000_000 / (completed / (makespan_seconds / 3600)), 2
            ) if makespan_seconds and completed else None,
            "bottleneck_normalized_pdfs_per_hour": round(
                completed / (bottleneck_stage_wall / 3600), 4
            ) if completed and bottleneck_stage_wall else None,
            "bottleneck_normalized_hours": round(
                8_000_000 / (completed / (bottleneck_stage_wall / 3600)), 2
            ) if completed and bottleneck_stage_wall else None,
        },
        "cpu_runtime_median_seconds": (
            round(statistics.median(cpu_runtimes), 4) if cpu_runtimes else None
        ),
        "cpu_runtime_p95_seconds": percentile(cpu_runtimes, 0.95),
        "end_to_end_median_seconds": (
            round(statistics.median(end_to_end), 4) if end_to_end else None
        ),
        "end_to_end_p95_seconds": percentile(end_to_end, 0.95),
        "document_report": csv_path.name,
        "gpu_worker_submission_report": "gpu_worker_submissions.tsv",
        "finalization_submission_report": "finalization_submissions.tsv",
        "baseline_report": "baseline_report.json",
    }
    if (experiment_root / "source_audit.jsonl").is_file() and (
        experiment_root / "documents.jsonl"
    ).is_file():
        from experiment_status import build_status

        strict_status = build_status(experiment_root)
        summary.update({
            "input_reconciliation_complete": strict_status[
                "input_reconciliation_complete"
            ],
            "processing_complete": strict_status["processing_complete"],
            "pipeline_success": strict_status["pipeline_success"],
            "requested_sample_size_met": strict_status[
                "requested_sample_size_met"
            ],
            "experiment_state": strict_status["experiment_state"],
            "direct_pdfs": strict_status["direct_pdfs"],
            "zip_containers": strict_status["zip_containers"],
            "recovered_pdf_members": strict_status["recovered_pdf_members"],
            "invalid_sources": strict_status["invalid_sources"],
            "unique_documents": strict_status["unique_documents"],
            "cpu_attempt_status": strict_status["cpu"],
            "gpu_task_categories": {
                key: strict_status["gpu"][key]
                for key in (
                    "granite_charts",
                    "granite_photographs",
                    "explicit_chandra_work",
                    "automatic_chandra_shadow_selections",
                    "chandra_failure_fallbacks",
                )
            },
            "separated_timing_seconds": strict_status["timing_seconds"],
        })

    summary_path = experiment_root / "multicluster_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_frozen_report(
        experiment_root / "baseline_report.json",
        {
            "baseline_report_schema_version": "pdf-extraction-baseline-1.0",
            "frozen_epoch": report_created_epoch,
            **summary,
        },
    )
    return summary


def main() -> None:
    """Run the report generator."""

    summary = summarize(parse_args())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
