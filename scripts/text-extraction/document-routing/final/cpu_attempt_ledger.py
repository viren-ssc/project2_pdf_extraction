#!/usr/bin/env python3

"""Durable CPU attempt records and cause-aware retry planning."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


LEDGER_SCHEMA_VERSION = "cpu-attempt-ledger-1.0"
FAILURE_CAUSES = {
    "node_failure",
    "out_of_memory",
    "timeout",
    "docling_timeout_with_missing_page_images",
    "transient_environment",
    "extraction_error",
    "submission_failure",
    "invalid_input",
    "unknown",
}
CLUSTER_ROTATION = ("gpsc5", "gpsc6", "gpsc7", "gpsc8")
DEFAULT_MEMORY_TIERS_GB = (7, 14, 28, 56)
DEFAULT_WALLTIME_TIERS_SECONDS = (3600, 7200, 14400, 28800)
DEFAULT_BACKOFF_SECONDS = (120, 600, 1800)
# These causes already change the retry (bigger tier or clean retry), so waiting adds nothing.
IMMEDIATE_RETRY_CAUSES = {
    "out_of_memory",
    "timeout",
    "docling_timeout_with_missing_page_images",
    "extraction_error",
}
DOCUMENT_LOCK_LEASE_SECONDS = 3600
# Array tasks can start while the submitter is still updating the same records.
DOCUMENT_LOCK_WAIT_SECONDS = 120
DOCUMENT_LOCK_POLL_SECONDS = 0.2
SUBMISSION_LEASE_SECONDS = 300
SUCCESS_CALLBACK_STABILIZATION_SECONDS = 1200
NODE_FAILURE_COOLDOWN_SECONDS = 1800
NODE_FAILURE_STREAK_THRESHOLD = 2


def parse_array_job_id(job_id: object) -> tuple[str, int] | None:
    """Return the parent and index encoded in a supported Slurm ``JobID``."""

    value = str(job_id or "")
    if "." in value or "_" not in value:
        return None
    parent_job_id, array_index = value.rsplit("_", 1)
    if not parent_job_id.isdigit() or not array_index.isdigit():
        return None
    return parent_job_id, int(array_index)


def epoch_now() -> int:
    return int(time.time())


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def write_json_atomically(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".partial"
    )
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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"Expected object at {path}:{line_number}")
        rows.append(value)
    return rows


@contextmanager
def document_lock(root: Path, document_id: str) -> Iterator[None]:
    """Acquire a recoverable owner-token lease for one document."""

    lock = root / "locks" / f"{document_id}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    owner_token = uuid.uuid4().hex
    deadline = time.monotonic() + DOCUMENT_LOCK_WAIT_SECONDS

    while True:
        now_epoch = epoch_now()
        try:
            lock.mkdir()
            write_json_atomically(
                lock / "owner.json",
                {
                    "owner_token": owner_token,
                    "pid": os.getpid(),
                    "acquired_epoch": now_epoch,
                    "expires_epoch": now_epoch + DOCUMENT_LOCK_LEASE_SECONDS,
                },
            )
            break
        except FileExistsError as error:
            try:
                owner = read_json(lock / "owner.json")
                expires_epoch = int(owner.get("expires_epoch", 0))
            except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
                try:
                    expires_epoch = int(lock.stat().st_mtime) + 30
                except FileNotFoundError:
                    continue
            if expires_epoch > now_epoch:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Document is already locked: {document_id}"
                    ) from error
                time.sleep(DOCUMENT_LOCK_POLL_SECONDS)
                continue
            stale = root / "locks" / (
                f"{document_id}.stale-{now_epoch}-{uuid.uuid4().hex}"
            )
            try:
                os.rename(lock, stale)
            except (FileNotFoundError, OSError):
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Could not recover document lock: {document_id}"
                    ) from error
                time.sleep(DOCUMENT_LOCK_POLL_SECONDS)
                continue
            shutil.rmtree(stale, ignore_errors=True)
    try:
        yield
    finally:
        try:
            owner = read_json(lock / "owner.json")
        except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
            owner = {}
        if owner.get("owner_token") == owner_token:
            shutil.rmtree(lock, ignore_errors=True)


def parse_memory_gb(value: str | int) -> int:
    if isinstance(value, int):
        return value
    match = re.fullmatch(r"([1-9][0-9]*)G", value.strip(), re.IGNORECASE)
    if not match:
        raise ValueError(f"Unsupported memory tier: {value}")
    return int(match.group(1))


def parse_max_rss_gb(value: str | int | None) -> float | None:
    """Convert Slurm MaxRSS values such as ``7340032K`` to gigabytes."""

    if value is None or isinstance(value, int):
        return float(value) if value else None
    match = re.fullmatch(
        r"\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT])(?:i?B)?\s*",
        value,
        re.IGNORECASE,
    )
    if not match:
        return None
    amount = float(match.group(1))
    multiplier = {"K": 1 / 1024**2, "M": 1 / 1024, "G": 1.0, "T": 1024.0}
    return amount * multiplier[match.group(2).upper()]


def parse_walltime_seconds(value: str | int) -> int:
    if isinstance(value, int):
        return value
    parts = value.split(":")
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        raise ValueError(f"Unsupported walltime tier: {value}")
    hours, minutes, seconds = (int(part) for part in parts)
    return hours * 3600 + minutes * 60 + seconds


def format_walltime(seconds: int) -> str:
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def normalize_slurm_state(state: str | None) -> str:
    """Return Slurm's stable leading state without suffixes or cancellation IDs."""

    normalized = str(state or "").upper().split("+", 1)[0].split()
    return normalized[0] if normalized else ""


def classify_failure(
    state: str | None,
    exit_code: str | int | None,
    error_text: str = "",
) -> str:
    """Classify one allocation using scheduler state before error text."""

    normalized_state = normalize_slurm_state(state)
    text = error_text.casefold()
    exit_text = str(exit_code or "")

    if normalized_state in {"NODE_FAIL", "BOOT_FAIL", "REVOKED"}:
        return "node_failure"
    if normalized_state == "OUT_OF_MEMORY" or "out of memory" in text or "oom" in text:
        return "out_of_memory"
    if "missing page" in text and any(
        phrase in text for phrase in ("timed out", "timeout", "stuck ocr")
    ):
        return "docling_timeout_with_missing_page_images"
    if normalized_state in {"TIMEOUT", "DEADLINE"} or "timed out" in text:
        return "timeout"
    if normalized_state in {"PREEMPTED"}:
        return "node_failure"
    if normalized_state in {"CANCELLED"} and "coordinator" not in text:
        return "node_failure"
    if any(
        phrase in text
        for phrase in (
            "filesystem",
            "input/output error",
            "stale file handle",
            "container",
            "prolog",
            "environment",
            "module not found",
            "dependency preflight",
        )
    ):
        return "transient_environment"
    if any(phrase in text for phrase in ("invalid pdf", "unsafe input", "encrypted pdf")):
        return "invalid_input"
    if normalized_state == "COMPLETED" and exit_text in {"0", "0:0", "None", ""}:
        return "unknown"
    if normalized_state in {"FAILED", "COMPLETED"} or exit_text not in {"", "0", "0:0"}:
        return "extraction_error"
    return "unknown"


def next_cluster(current: str | None, tried: list[str]) -> str:
    """Rotate deterministically, preferring a cluster not yet tried."""

    start = CLUSTER_ROTATION.index(current) + 1 if current in CLUSTER_ROTATION else 0
    ordered = [
        CLUSTER_ROTATION[(start + offset) % len(CLUSTER_ROTATION)]
        for offset in range(len(CLUSTER_ROTATION))
    ]
    return next((cluster for cluster in ordered if cluster not in tried), ordered[0])


def next_tier(current: int, tiers: tuple[int, ...]) -> int | None:
    return next((tier for tier in tiers if tier > current), None)


def valid_cpu_outputs(run_folder: Path) -> bool:
    """Return whether an interrupted allocation already published CPU outputs."""

    required = (
        run_folder / "routing_manifest.json",
        run_folder / "document.md",
        run_folder / "document.json",
        run_folder / "picture_tasks.jsonl",
        run_folder / "chandra_tasks.jsonl",
    )
    if not all(path.is_file() and path.stat().st_size > 0 for path in required[:3]):
        return False
    if not all(path.is_file() for path in required[3:]):
        return False
    try:
        manifest = read_json(required[0])
        document = read_json(required[2])
        for task_path in required[3:]:
            for line in task_path.read_text(encoding="utf-8").splitlines():
                if line.strip() and not isinstance(json.loads(line), dict):
                    return False
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return bool(
        manifest.get("page_count", 0)
        and manifest.get("source_pdf")
        and isinstance(manifest.get("pages"), list)
        and len(manifest["pages"]) == int(manifest["page_count"])
        and document
    )


@dataclass(frozen=True)
class RetryConfiguration:
    max_attempts: int = 12
    memory_tiers_gb: tuple[int, ...] = DEFAULT_MEMORY_TIERS_GB
    walltime_tiers_seconds: tuple[int, ...] = DEFAULT_WALLTIME_TIERS_SECONDS
    backoff_seconds: tuple[int, ...] = DEFAULT_BACKOFF_SECONDS
    chandra_failure_fallback: bool = False


def tier_at_least(tiers: tuple[int, ...], requested: int) -> int:
    """Return the smallest configured tier meeting a recommendation."""

    return next((tier for tier in tiers if tier >= requested), tiers[-1])


def predict_cpu_resources(
    inspection: dict[str, Any],
    size_bytes: int,
    configuration: RetryConfiguration,
) -> dict[str, Any]:
    """Predict a conservative retry profile from bounded PDF inspection data."""

    pages = inspection.get("pages", [])
    if not isinstance(pages, list):
        pages = []
    page_count = max(int(inspection.get("page_count", 0) or 0), len(pages))
    scanned_pages = int(inspection.get("estimated_scanned_page_count", 0) or 0)
    if not scanned_pages:
        scanned_pages = sum(
            bool(page.get("is_scanned_candidate"))
            for page in pages
            if isinstance(page, dict)
        )
    image_count = int(inspection.get("estimated_image_count", 0) or 0)
    if not image_count:
        image_count = sum(
            int(page.get("image_count", 0) or 0)
            for page in pages
            if isinstance(page, dict)
        )
    widget_count = int(
        inspection.get(
            "estimated_widget_count",
            inspection.get("total_widgets", len(inspection.get("widgets", []))),
        ) or 0
    )
    complexity_units = (
        page_count + 2 * scanned_pages + 0.5 * image_count + 0.1 * widget_count
    )
    size_mb = max(0, size_bytes) / (1024 * 1024)

    requested_memory_gb = (
        56 if complexity_units >= 1000 or size_mb >= 200
        else 28 if complexity_units >= 300 or size_mb >= 75
        else 14 if complexity_units >= 80 or size_mb >= 25
        else 7
    )
    requested_walltime_seconds = (
        28_800 if complexity_units >= 1200
        else 14_400 if complexity_units >= 400
        else 7_200 if complexity_units >= 100
        else 3_600
    )
    memory_gb = tier_at_least(
        configuration.memory_tiers_gb, requested_memory_gb
    )
    walltime_seconds = tier_at_least(
        configuration.walltime_tiers_seconds, requested_walltime_seconds
    )
    return {
        "schema_version": "cpu-resource-prediction-1.0",
        "features": {
            "size_bytes": max(0, size_bytes),
            "page_count": page_count,
            "scanned_page_count": scanned_pages,
            "image_count": image_count,
            "widget_count": widget_count,
            "complexity_units": round(complexity_units, 3),
        },
        "recommended_profile": {
            "cpus": 1,
            "memory_gb": memory_gb,
            "walltime_seconds": walltime_seconds,
        },
        "policy_version": "inspection-thresholds-1.0",
    }


class CpuAttemptLedger:
    """Coordinator-owned durable state for all recoverable documents."""

    def __init__(self, root: Path, configuration: RetryConfiguration):
        self.root = root.resolve()
        self.configuration = configuration

    @classmethod
    def initialize(
        cls,
        root: Path,
        documents_jsonl: Path,
        run_folder_list: Path,
        configuration: RetryConfiguration,
    ) -> "CpuAttemptLedger":
        root = root.resolve()
        if root.exists():
            raise FileExistsError(f"CPU attempt ledger already exists: {root}")
        for name in ("documents", "attempts", "locks", "retry-batches", "archive"):
            (root / name).mkdir(parents=True, exist_ok=True)
        documents = read_jsonl(documents_jsonl)
        run_folders = [
            line.strip()
            for line in run_folder_list.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(documents) != len(run_folders):
            raise ValueError("Document manifest and run-folder list lengths differ")
        metadata = {
            "schema_version": LEDGER_SCHEMA_VERSION,
            "documents_jsonl": str(documents_jsonl.resolve(strict=True)),
            "run_folder_list": str(run_folder_list.resolve(strict=True)),
            "expected_documents": len(documents),
            "max_attempts": configuration.max_attempts,
            "memory_tiers_gb": list(configuration.memory_tiers_gb),
            "walltime_tiers_seconds": list(configuration.walltime_tiers_seconds),
            "backoff_seconds": list(configuration.backoff_seconds),
            "chandra_failure_fallback": configuration.chandra_failure_fallback,
            "created_epoch": epoch_now(),
        }
        write_json_atomically(root / "ledger_metadata.json", metadata)
        ledger = cls(root, configuration)
        for index, (document, run_folder) in enumerate(
            zip(documents, run_folders, strict=True), start=1
        ):
            document_id = str(document["document_id"])
            recommended = document.get("resource_recommendation", {}).get(
                "recommended_profile", {}
            )
            memory_gb = int(recommended.get("memory_gb", 0) or 0)
            walltime_seconds = int(recommended.get("walltime_seconds", 0) or 0)
            if memory_gb not in configuration.memory_tiers_gb:
                memory_gb = configuration.memory_tiers_gb[0]
            if walltime_seconds not in configuration.walltime_tiers_seconds:
                walltime_seconds = configuration.walltime_tiers_seconds[0]
            write_json_atomically(
                ledger.document_path(document_id),
                {
                    "schema_version": LEDGER_SCHEMA_VERSION,
                    "document_index": index,
                    "document_id": document_id,
                    "sha256": document["sha256"],
                    "effective_path": document["effective_path"],
                    "size_bytes": int(document.get("size_bytes", 0) or 0),
                    "resource_inspection": document.get("resource_inspection", {}),
                    "run_folder": run_folder,
                    "status": "pending",
                    "terminal": False,
                    "attempt_count": 0,
                    "tried_clusters": [],
                    "last_allocation_terminal": True,
                    "resource_profile": {
                        "cpus": 1,
                        "memory_gb": memory_gb,
                        "walltime_seconds": walltime_seconds,
                    },
                    "retry_after_epoch": 0,
                    "updated_epoch": metadata["created_epoch"],
                },
            )
        return ledger

    @classmethod
    def open(cls, root: Path) -> "CpuAttemptLedger":
        root = root.resolve(strict=True)
        metadata = read_json(root / "ledger_metadata.json")
        if metadata.get("schema_version") != LEDGER_SCHEMA_VERSION:
            raise ValueError("Unsupported CPU attempt ledger schema")
        configuration = RetryConfiguration(
            max_attempts=int(metadata["max_attempts"]),
            memory_tiers_gb=tuple(int(item) for item in metadata["memory_tiers_gb"]),
            walltime_tiers_seconds=tuple(
                int(item) for item in metadata["walltime_tiers_seconds"]
            ),
            backoff_seconds=tuple(int(item) for item in metadata["backoff_seconds"]),
            chandra_failure_fallback=bool(metadata["chandra_failure_fallback"]),
        )
        return cls(root, configuration)

    def document_path(self, document_id: str) -> Path:
        return self.root / "documents" / f"{document_id}.json"

    def documents(self) -> list[dict[str, Any]]:
        return sorted(
            (read_json(path) for path in (self.root / "documents").glob("*.json")),
            key=lambda item: int(item["document_index"]),
        )

    def node_health(self, now_epoch: int | None = None) -> dict[str, dict[str, Any]]:
        """Derive node health from immutable terminal attempt records."""

        now_epoch = now_epoch or epoch_now()
        attempts = []
        for path in (self.root / "attempts").glob("*/attempt-*.json"):
            attempt = read_json(path)
            if attempt.get("ended_epoch") and str(attempt.get("node") or ""):
                attempts.append(attempt)
        attempts.sort(key=lambda item: (int(item["ended_epoch"]), int(item["attempt"])))

        health: dict[str, dict[str, Any]] = {}
        for attempt in attempts:
            node = str(attempt["node"])
            record = health.setdefault(node, {
                "node": node,
                "cluster": str(attempt.get("cluster") or ""),
                "successes": 0,
                "infrastructure_failures": 0,
                "failure_streak": 0,
                "last_outcome_epoch": 0,
                "cooldown_until_epoch": 0,
            })
            record["cluster"] = str(attempt.get("cluster") or record["cluster"])
            record["last_outcome_epoch"] = int(attempt["ended_epoch"])
            if attempt.get("outcome") in {"success", "recovered_success"}:
                record["successes"] += 1
                record["failure_streak"] = 0
                record["cooldown_until_epoch"] = 0
            elif attempt.get("failure_cause") == "node_failure":
                record["infrastructure_failures"] += 1
                record["failure_streak"] += 1
                if record["failure_streak"] >= NODE_FAILURE_STREAK_THRESHOLD:
                    record["cooldown_until_epoch"] = (
                        int(attempt["ended_epoch"]) + NODE_FAILURE_COOLDOWN_SECONDS
                    )
            else:
                record["failure_streak"] = 0
        for record in health.values():
            record["score"] = record["successes"] - 2 * record[
                "infrastructure_failures"
            ]
            record["cooling_down"] = int(record["cooldown_until_epoch"]) > now_epoch
        return health

    def retry_scheduling_features(
        self, document: dict[str, Any], now_epoch: int
    ) -> dict[str, Any]:
        """Describe retry urgency from progress, age, duration, and failures."""

        attempts = [
            read_json(path)
            for path in (self.root / "attempts" / document["document_id"]).glob(
                "attempt-*.json"
            )
        ]
        durations = [
            int(attempt["ended_epoch"]) - int(attempt["started_epoch"])
            for attempt in attempts
            if attempt.get("ended_epoch") is not None
            and int(attempt["ended_epoch"]) >= int(attempt["started_epoch"])
        ]
        measured_seconds = float(statistics.median(durations)) if durations else 0.0
        page_count = int(
            document.get("resource_inspection", {}).get("page_count", 0) or 0
        )
        checkpoint_root = self.root.parent / "page-checkpoints" / document["sha256"]
        completed_pages = sum(
            any(generation.is_dir() and not generation.name.endswith(".tmp")
                for generation in page_root.glob("g*"))
            for page_root in checkpoint_root.glob("p*")
            if page_root.is_dir()
        )
        completion_fraction = (
            min(completed_pages / page_count, 1.0) if page_count else 0.0
        )
        age_seconds = max(
            0,
            now_epoch - int(document.get("retry_after_epoch", now_epoch) or now_epoch),
        )
        retry_count = int(document.get("attempt_count", 0))
        priority_score = (
            completion_fraction * 1000
            + min(age_seconds / 60, 500)
            + retry_count * 25
            - min(measured_seconds / 60, 500)
        )
        return {
            "completed_pages": completed_pages,
            "page_count": page_count,
            "completion_fraction": round(completion_fraction, 6),
            "age_seconds": age_seconds,
            "measured_attempt_seconds": measured_seconds,
            "retry_count": retry_count,
            "priority_score": round(priority_score, 6),
        }

    def begin_attempt(
        self,
        document_id: str,
        cluster: str,
        slurm_job_id: str,
        array_index: str,
        node: str = "",
        started_epoch: int | None = None,
    ) -> dict[str, Any]:
        started_epoch = started_epoch or epoch_now()
        with document_lock(self.root, document_id):
            document = read_json(self.document_path(document_id))
            if document["terminal"]:
                raise RuntimeError(f"Document is already terminal: {document_id}")
            attempt_number = int(document["attempt_count"]) + 1
            if attempt_number > self.configuration.max_attempts:
                raise RuntimeError(f"CPU attempt limit exhausted: {document_id}")
            attempt = {
                "schema_version": LEDGER_SCHEMA_VERSION,
                "document_id": document_id,
                "document_index": document["document_index"],
                "attempt": attempt_number,
                "resource_profile": document["resource_profile"],
                "cluster": cluster,
                "array_index": str(array_index),
                "slurm_job_id": str(slurm_job_id),
                "slurm_allocation_id": str(slurm_job_id),
                "node": node,
                "started_epoch": started_epoch,
                "scheduled_epoch": int(
                    document.get("scheduled_epoch")
                    or read_json(self.root / "ledger_metadata.json")["created_epoch"]
                ),
                "ended_epoch": None,
                "exit_code": None,
                "state": "RUNNING",
                "max_rss": None,
                "stdout_log": None,
                "stderr_log": None,
                "failure_cause": None,
                "outcome": "running",
                "attempt_kind": (
                    "chandra_failure_fallback"
                    if str(document.get("status", "")).startswith("chandra_fallback")
                    else "docling"
                ),
            }
            attempt_folder = self.root / "attempts" / document_id
            attempt_folder.mkdir(parents=True, exist_ok=True)
            attempt_path = attempt_folder / f"attempt-{attempt_number:04d}.json"
            write_json_atomically(attempt_path, attempt)
            tried = list(document.get("tried_clusters", []))
            if cluster not in tried:
                tried.append(cluster)
            document.update(
                status="running",
                attempt_count=attempt_number,
                active_attempt=str(attempt_path),
                last_allocation_terminal=False,
                tried_clusters=tried,
                updated_epoch=started_epoch,
            )
            write_json_atomically(self.document_path(document_id), document)
            return attempt

    def complete_attempt(
        self,
        document_id: str,
        *,
        success: bool,
        state: str,
        exit_code: str,
        error: str = "",
        failure_cause: str | None = None,
        max_rss: str | None = None,
        stdout_log: str | None = None,
        stderr_log: str | None = None,
        ended_epoch: int | None = None,
        allocation_terminal_confirmed: bool = False,
    ) -> dict[str, Any]:
        ended_epoch = ended_epoch or epoch_now()
        with document_lock(self.root, document_id):
            document = read_json(self.document_path(document_id))
            active_path = Path(str(document.get("active_attempt", "")))
            if not active_path.is_file():
                if success and document.get("terminal") and document.get("status") == "success":
                    attempt_number = int(document.get("attempt_count", 0))
                    completed_path = (
                        self.root / "attempts" / document_id /
                        f"attempt-{attempt_number:04d}.json"
                    )
                    if completed_path.is_file():
                        return {
                            "attempt": read_json(completed_path),
                            "document": document,
                        }
                raise RuntimeError(f"No active attempt for document: {document_id}")
            attempt = read_json(active_path)
            cause = None if success else (
                failure_cause or classify_failure(state, exit_code, error)
            )
            if cause is not None and cause not in FAILURE_CAUSES:
                raise ValueError(f"Unsupported failure cause: {cause}")

            recovered = False
            run_folder = Path(document["run_folder"])
            if not success and valid_cpu_outputs(run_folder):
                success = True
                recovered = True
                cause = None

            attempt.update(
                ended_epoch=ended_epoch,
                exit_code=exit_code,
                state=state,
                max_rss=max_rss,
                stdout_log=stdout_log,
                stderr_log=stderr_log,
                error=error or None,
                failure_cause=cause,
                outcome=("recovered_success" if recovered else "success" if success else "failed"),
            )
            write_json_atomically(active_path, attempt)
            document.pop("active_attempt", None)
            document.pop("successful_terminal_observed_epoch", None)
            document.update(
                last_slurm_job_id=str(attempt["slurm_job_id"]),
                last_array_index=str(attempt["array_index"]),
                last_allocation_terminal=allocation_terminal_confirmed,
            )

            if success:
                document.update(
                    status="success",
                    terminal=True,
                    failure_cause=None,
                    completed_epoch=ended_epoch,
                    updated_epoch=ended_epoch,
                )
            elif attempt.get("attempt_kind") == "chandra_failure_fallback":
                if int(document["attempt_count"]) >= self.configuration.max_attempts:
                    document.update(
                        status="failed",
                        terminal=True,
                        failure_cause=cause,
                        updated_epoch=ended_epoch,
                    )
                else:
                    document.update(
                        status="chandra_fallback_pending",
                        terminal=False,
                        failure_cause=cause,
                        fallback_after_epoch=ended_epoch + 120,
                        updated_epoch=ended_epoch,
                    )
            else:
                self._apply_retry_policy(
                    document, str(cause), ended_epoch, max_rss=attempt.get("max_rss")
                )
            write_json_atomically(self.document_path(document_id), document)
            return {"attempt": attempt, "document": document}

    def _apply_retry_policy(
        self,
        document: dict[str, Any],
        cause: str,
        now_epoch: int,
        *,
        max_rss: str | None = None,
    ) -> None:
        attempts = int(document["attempt_count"])
        profile = dict(document["resource_profile"])
        tried = list(document.get("tried_clusters", []))
        current_cluster = tried[-1] if tried else None
        document["failure_cause"] = cause

        inspection_path = Path(document["run_folder"]) / "pymupdf_inspection.json"
        prediction = None
        if cause in {
            "out_of_memory",
            "timeout",
            "docling_timeout_with_missing_page_images",
        } and inspection_path.is_file():
            try:
                prediction = predict_cpu_resources(
                    read_json(inspection_path),
                    int(document.get("size_bytes", 0) or 0),
                    self.configuration,
                )
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                prediction = None
            if prediction is not None:
                document["resource_prediction"] = prediction

        if cause == "invalid_input" or attempts >= self.configuration.max_attempts:
            document.update(status="failed", terminal=True, updated_epoch=now_epoch)
            return

        if cause in {"out_of_memory", "timeout", "docling_timeout_with_missing_page_images"}:
            # Resource failures advance only the dimension that caused the
            # failure. OOM sizing uses observed RSS when Slurm reported it.
            if cause == "out_of_memory":
                profile_index = min(attempts, len(self.configuration.memory_tiers_gb) - 1)
                observed_gb = parse_max_rss_gb(max_rss)
                if observed_gb is not None:
                    required_gb = observed_gb * 1.25
                    profile_index = next(
                        (
                            index
                            for index, tier in enumerate(self.configuration.memory_tiers_gb)
                            if tier >= required_gb and tier > int(profile["memory_gb"])
                        ),
                        len(self.configuration.memory_tiers_gb) - 1,
                    )
                profile["memory_gb"] = self.configuration.memory_tiers_gb[profile_index]
                profile["walltime_seconds"] = self.configuration.walltime_tiers_seconds[
                    profile_index
                ]
                if prediction is not None:
                    recommended = prediction["recommended_profile"]
                    profile["memory_gb"] = max(
                        int(profile["memory_gb"]), int(recommended["memory_gb"])
                    )
                    profile["walltime_seconds"] = max(
                        int(profile["walltime_seconds"]),
                        int(recommended["walltime_seconds"]),
                    )
            else:
                walltime_index = min(
                    attempts, len(self.configuration.walltime_tiers_seconds) - 1
                )
                profile["walltime_seconds"] = self.configuration.walltime_tiers_seconds[
                    walltime_index
                ]
                if prediction is not None:
                    profile["walltime_seconds"] = max(
                        int(profile["walltime_seconds"]),
                        int(prediction["recommended_profile"]["walltime_seconds"]),
                    )
        elif cause == "extraction_error":
            # Application-level failures are not evidence that more memory is
            # needed. Retry with the same profile before Chandra fallback.
            document["clean_docling_retry"] = True
        elif cause == "transient_environment":
            environment_clusters = {
                str(attempt.get("cluster"))
                for path in (
                    self.root / "attempts" / document["document_id"]
                ).glob("*.json")
                if (attempt := read_json(path)).get("failure_cause")
                == "transient_environment"
            }
            if len(environment_clusters) >= 3:
                document.update(status="failed", terminal=True, updated_epoch=now_epoch)
                return
            document["dependency_preflight_required"] = True
        if cause == "extraction_error":
            failures = sum(
                read_json(path).get("failure_cause") == "extraction_error"
                for path in (self.root / "attempts" / document["document_id"]).glob("*.json")
            )
            failure_limit = 2 if self.configuration.chandra_failure_fallback else 3
            if failures >= failure_limit:
                if self.configuration.chandra_failure_fallback:
                    document.update(
                        status="chandra_fallback_pending",
                        terminal=False,
                        fallback_type="chandra_failure",
                        fallback_after_epoch=now_epoch + 120,
                        updated_epoch=now_epoch,
                    )
                else:
                    document.update(status="failed", terminal=True, updated_epoch=now_epoch)
                return

        failure_count = sum(
            read_json(path).get("outcome") == "failed"
            for path in (self.root / "attempts" / document["document_id"]).glob("*.json")
        )
        backoff = self.configuration.backoff_seconds[
            min(max(failure_count - 1, 0), len(self.configuration.backoff_seconds) - 1)
        ]
        if cause in IMMEDIATE_RETRY_CAUSES:
            backoff = 0
        document.update(
            status="retry_pending",
            terminal=False,
            resource_profile=profile,
            next_cluster=next_cluster(current_cluster, tried),
            retry_after_epoch=now_epoch + backoff,
            updated_epoch=now_epoch,
        )

    def record_unstarted_failure(
        self,
        document_id: str,
        cause: str,
        *,
        cluster: str,
        slurm_job_id: str,
        array_index: str,
        state: str,
        exit_code: str,
        error: str = "",
        now_epoch: int | None = None,
        allocation_terminal_confirmed: bool = False,
    ) -> dict[str, Any]:
        """Create and finish an attempt when the worker shell never started."""

        now_epoch = now_epoch or epoch_now()
        self.begin_attempt(
            document_id, cluster, slurm_job_id, array_index, started_epoch=now_epoch
        )
        return self.complete_attempt(
            document_id,
            success=False,
            state=state,
            exit_code=exit_code,
            error=error,
            failure_cause=cause,
            ended_epoch=now_epoch,
            allocation_terminal_confirmed=allocation_terminal_confirmed,
        )

    def reconcile_allocation_records(
        self,
        records: list[dict[str, Any]],
        index_list: list[int],
        cluster: str,
        parent_job_id: str,
        now_epoch: int | None = None,
        active_job_ids: set[str] | None = None,
    ) -> dict[str, int]:
        """Reconcile allocation-only Slurm rows with documents lacking outcomes."""

        now_epoch = now_epoch or epoch_now()
        documents_by_index = {
            int(document["document_index"]): document
            for document in self.documents()
        }
        reconciled = 0
        skipped = 0
        terminal_states = {
            "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED",
            "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT",
        }
        active_job_ids = active_job_ids or set()

        for record in records:
            if str(record.get("JobID") or "") in active_job_ids:
                skipped += 1
                continue
            state = normalize_slurm_state(
                record.get("State") or record.get("state")
            )
            if state not in terminal_states:
                skipped += 1
                continue
            parsed_job_id = parse_array_job_id(
                record.get("JobID", record.get("job_id_display"))
            )
            try:
                if parsed_job_id is None:
                    raise ValueError("not an array child")
                record_parent_job_id, array_index = parsed_job_id
                document_index = int(index_list[array_index]) + 1
                document = documents_by_index[document_index]
            except (IndexError, KeyError, TypeError, ValueError):
                skipped += 1
                continue
            if document["terminal"]:
                skipped += 1
                continue
            allocation_id = str(
                record.get("JobIDRaw", record.get("job_id", parent_job_id))
            )
            record_matches_last_attempt = bool(
                str(document.get("last_slurm_job_id") or "")
                in {record_parent_job_id, allocation_id}
                and str(document.get("last_array_index") or "")
                == str(array_index)
            )
            if document["status"] in {
                "retry_pending", "retry_planned", "chandra_fallback_pending",
                "chandra_fallback_planned", "chandra_fallback_queued",
            }:
                if record_matches_last_attempt:
                    document["last_allocation_terminal"] = True
                    document["updated_epoch"] = now_epoch
                    write_json_atomically(
                        self.document_path(document["document_id"]), document
                    )
                skipped += 1
                continue
            scheduled_job_id = str(document.get("scheduled_job_id") or "")
            scheduled_array_index = document.get("scheduled_array_index")
            if scheduled_job_id.isdigit() and (
                scheduled_job_id != record_parent_job_id
                or (
                    scheduled_array_index is not None
                    and str(scheduled_array_index) != str(array_index)
                )
            ):
                # A row from an earlier array must not end a newer attempt.
                skipped += 1
                continue
            cause = classify_failure(
                state,
                record.get("ExitCode", record.get("exit_code")),
                str(record.get("Reason", record.get("reason", ""))),
            )
            error = f"Slurm allocation ended as {state}"
            if document["status"] == "running" and document.get("active_attempt"):
                active_attempt = read_json(Path(document["active_attempt"]))
                exit_code = str(record.get("ExitCode", ""))
                successful_allocation = (
                    state == "COMPLETED" and exit_code in {"", "0", "0:0"}
                )
                if (
                    successful_allocation
                    and not valid_cpu_outputs(Path(document["run_folder"]))
                ):
                    observed_epoch = int(
                        document.get("successful_terminal_observed_epoch", 0) or 0
                    )
                    if not observed_epoch:
                        with document_lock(self.root, document["document_id"]):
                            current = read_json(
                                self.document_path(document["document_id"])
                            )
                            if (
                                current.get("status") == "running"
                                and current.get("active_attempt")
                            ):
                                current["successful_terminal_observed_epoch"] = now_epoch
                                current["updated_epoch"] = now_epoch
                                write_json_atomically(
                                    self.document_path(document["document_id"]),
                                    current,
                                )
                        skipped += 1
                        continue
                    if now_epoch < (
                        observed_epoch + SUCCESS_CALLBACK_STABILIZATION_SECONDS
                    ):
                        skipped += 1
                        continue
                fallback_prepared = bool(
                    active_attempt.get("attempt_kind")
                    == "chandra_failure_fallback"
                    and successful_allocation
                    and valid_cpu_outputs(Path(document["run_folder"]))
                )
                if fallback_prepared:
                    self.complete_fallback_preparation(
                        document["document_id"],
                        success=True,
                        now_epoch=now_epoch,
                        allocation_terminal_confirmed=True,
                    )
                else:
                    self.complete_attempt(
                        document["document_id"],
                        success=False,
                        state=state,
                        exit_code=exit_code,
                        error=error,
                        failure_cause=cause,
                        max_rss=str(record.get("MaxRSS") or "") or None,
                        ended_epoch=now_epoch,
                        allocation_terminal_confirmed=True,
                    )
            else:
                self.record_unstarted_failure(
                    document["document_id"],
                    cause,
                    cluster=cluster,
                    slurm_job_id=allocation_id,
                    array_index=str(array_index),
                    state=state,
                    exit_code=str(record.get("ExitCode", "")),
                    error=error,
                    now_epoch=now_epoch,
                    allocation_terminal_confirmed=True,
                )
            reconciled += 1
        return {"reconciled": reconciled, "skipped": skipped}

    def reconcile_slurm_job(
        self,
        cluster: str,
        job_id: str,
        index_path: Path,
    ) -> dict[str, int]:
        """Query only exact experiment allocations using allocation-only sacct."""

        command = [
            "sacct", "-M", cluster, "-X", "-j", job_id, "--array", "-n", "-P",
            "--format=JobID,JobIDRaw,JobName,State,Reason,ExitCode,Elapsed,Start,End,NodeList,MaxRSS",
        ]
        completed = subprocess.run(
            command, check=True, capture_output=True, text=True
        )
        active = subprocess.run(
            [
                "squeue", "-M", cluster, "-h", "-r", "-u",
                str(os.environ.get("USER") or getpass.getuser()), "-o", "%i",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        active_job_ids = {
            value
            for line in active.stdout.splitlines()
            if (value := line.strip())
            and (value == job_id or value.startswith(f"{job_id}_"))
        }
        fields = (
            "JobID", "JobIDRaw", "JobName", "State", "Reason", "ExitCode",
            "Elapsed", "Start", "End", "NodeList", "MaxRSS",
        )
        records = []
        for line in completed.stdout.splitlines():
            if not line.strip():
                continue
            values = line.split("|")
            records.append(dict(zip(fields, values, strict=False)))
        indices = [
            int(line.strip())
            for line in index_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        result = self.reconcile_allocation_records(
            records, indices, cluster, job_id, active_job_ids=active_job_ids
        )
        result["settled"] = self.array_is_settled(
            job_id, records, len(indices), active_job_ids
        )
        return result

    def array_is_settled(
        self,
        job_id: str,
        records: list[dict[str, Any]],
        task_count: int,
        active_job_ids: set[str],
    ) -> bool:
        """Return whether an array can no longer change any document outcome."""

        if active_job_ids:
            return False
        ended_tasks = set()
        for record in records:
            parsed = parse_array_job_id(record.get("JobID"))
            if parsed is None or parsed[0] != job_id:
                continue
            if normalize_slurm_state(record.get("State")) in {
                "PENDING", "RUNNING", "REQUEUED", "RESIZING", "SUSPENDED",
            }:
                return False
            ended_tasks.add(parsed[1])
        if len(ended_tasks) < task_count:
            return False
        return not any(
            str(document.get("scheduled_job_id") or "") == job_id
            and not document["terminal"]
            and document["status"] in {"scheduled", "running"}
            for document in self.documents()
        )

    def archive_partial_run(
        self,
        document_id: str,
        allocation_terminal: bool,
        now_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Recover complete output or atomically preserve a failed run folder."""

        if not allocation_terminal:
            raise RuntimeError("Allocation must be terminal before archiving output")
        now_epoch = now_epoch or epoch_now()
        with document_lock(self.root, document_id):
            document = read_json(self.document_path(document_id))
            run_folder = Path(document["run_folder"])
            if valid_cpu_outputs(run_folder):
                document.update(
                    status="success",
                    terminal=True,
                    recovered_from_partial=True,
                    completed_epoch=now_epoch,
                    updated_epoch=now_epoch,
                )
                write_json_atomically(self.document_path(document_id), document)
                return {"outcome": "recovered_success", "run_folder": str(run_folder)}
            if not run_folder.exists():
                return {"outcome": "no_partial_output", "run_folder": str(run_folder)}
            archive_folder = self.root / "archive" / document_id
            archive_folder.mkdir(parents=True, exist_ok=True)
            attempt = int(document.get("attempt_count", 0))
            target = archive_folder / f"attempt-{attempt:04d}-{now_epoch}"
            if target.exists():
                raise FileExistsError(f"Failed-attempt archive exists: {target}")
            os.replace(run_folder, target)
            return {"outcome": "archived", "archive_path": str(target)}

    def plan_retry_batches(self, now_epoch: int | None = None) -> list[dict[str, Any]]:
        """Reserve ready retries in cluster/resource batches."""

        now_epoch = now_epoch or epoch_now()
        existing = []
        for batch_path in sorted((self.root / "retry-batches").glob("*/batch.json")):
            batch = read_json(batch_path)
            if batch.get("status") in {"planned", "submitting"}:
                existing.append(batch)

        groups: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
        for document in self.documents():
            if (
                document["status"] == "retry_pending"
                and int(document.get("retry_after_epoch", 0)) <= now_epoch
                and bool(document.get("last_allocation_terminal"))
            ):
                if Path(document["run_folder"]).exists():
                    self.archive_partial_run(
                        document["document_id"],
                        bool(document["last_allocation_terminal"]),
                        now_epoch=now_epoch,
                    )
                    document = read_json(
                        self.document_path(document["document_id"])
                    )
                    if document["terminal"]:
                        continue
                profile = document["resource_profile"]
                key = (
                    str(document["next_cluster"]),
                    int(profile["memory_gb"]),
                    int(profile["walltime_seconds"]),
                )
                groups[key].append(document)

        health = self.node_health(now_epoch)
        batches = []
        for (cluster, memory_gb, walltime), documents in sorted(groups.items()):
            scheduling = {
                document["document_id"]: self.retry_scheduling_features(
                    document, now_epoch
                )
                for document in documents
            }
            documents.sort(
                key=lambda document: (
                    -scheduling[document["document_id"]]["priority_score"],
                    int(document["document_index"]),
                )
            )
            reservation_id = f"retry-{now_epoch}-{uuid.uuid4().hex[:10]}"
            folder = self.root / "retry-batches" / reservation_id
            folder.mkdir(parents=True)
            index_path = folder / "document_indices.txt"
            index_path.write_text(
                "".join(f"{int(item['document_index']) - 1}\n" for item in documents),
                encoding="utf-8",
            )
            batch = {
                "schema_version": LEDGER_SCHEMA_VERSION,
                "reservation_id": reservation_id,
                "cluster": cluster,
                "memory_gb": memory_gb,
                "walltime_seconds": walltime,
                "walltime": format_walltime(walltime),
                "document_indices": [item["document_index"] for item in documents],
                "scheduling": {
                    item["document_id"]: scheduling[item["document_id"]]
                    for item in documents
                },
                "dependency_preflight_required": any(
                    bool(item.get("dependency_preflight_required"))
                    for item in documents
                ),
                "excluded_nodes": sorted(
                    node for node, record in health.items()
                    if record["cluster"] == cluster and record["cooling_down"]
                ),
                "excluded_nodes_csv": ",".join(sorted(
                    node for node, record in health.items()
                    if record["cluster"] == cluster and record["cooling_down"]
                )),
                "node_health": {
                    node: record for node, record in health.items()
                    if record["cluster"] == cluster
                },
                "index_path": str(index_path),
                "status": "planned",
                "planned_epoch": now_epoch,
                "submission_lease_expires_epoch": 0,
                "submission_job_name": None,
            }
            write_json_atomically(folder / "batch.json", batch)
            for document in documents:
                document.update(
                    status="retry_planned",
                    retry_reservation_id=reservation_id,
                    updated_epoch=now_epoch,
                )
                write_json_atomically(
                    self.document_path(document["document_id"]), document
                )
            batches.append(batch)
        return existing + batches

    def plan_fallback_batch(self, now_epoch: int | None = None) -> dict[str, Any] | None:
        """Reserve page-image fallback preparation after failed allocations settle."""

        now_epoch = now_epoch or epoch_now()
        for batch_path in sorted(
            (self.root / "fallback-batches").glob("*/batch.json")
        ):
            batch = read_json(batch_path)
            if batch.get("status") in {"planned", "submitting"}:
                return batch

        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for document in self.documents():
            if (
                document["status"] == "chandra_fallback_pending"
                and int(document.get("fallback_after_epoch", 0)) <= now_epoch
                and bool(document.get("last_allocation_terminal"))
            ):
                tried = list(document.get("tried_clusters", []))
                current = str(tried[-1]) if tried else None
                groups[next_cluster(current, tried)].append(document)

        documents: list[dict[str, Any]] = []
        cluster = ""
        for candidate_cluster in CLUSTER_ROTATION:
            candidates = groups.get(candidate_cluster, [])
            if not candidates:
                continue
            cluster = candidate_cluster
            for document in candidates:
                if Path(document["run_folder"]).exists():
                    result = self.archive_partial_run(
                        document["document_id"],
                        bool(document["last_allocation_terminal"]),
                        now_epoch=now_epoch,
                    )
                    if result["outcome"] == "recovered_success":
                        continue
                documents.append(read_json(self.document_path(document["document_id"])))
            if documents:
                break
        if not documents:
            return None
        reservation_id = f"fallback-{now_epoch}-{uuid.uuid4().hex[:10]}"
        folder = self.root / "fallback-batches" / reservation_id
        folder.mkdir(parents=True)
        index_path = folder / "document_indices.txt"
        index_path.write_text(
            "".join(f"{int(item['document_index']) - 1}\n" for item in documents),
            encoding="utf-8",
        )
        batch = {
            "schema_version": LEDGER_SCHEMA_VERSION,
            "reservation_id": reservation_id,
            "cluster": cluster,
            "index_path": str(index_path),
            "document_indices": [item["document_index"] for item in documents],
            "status": "planned",
            "planned_epoch": now_epoch,
            "submission_lease_expires_epoch": 0,
            "submission_job_name": None,
        }
        write_json_atomically(folder / "batch.json", batch)
        for document in documents:
            document.update(
                status="chandra_fallback_planned",
                fallback_reservation_id=reservation_id,
                updated_epoch=now_epoch,
            )
            write_json_atomically(self.document_path(document["document_id"]), document)
        return batch

    def mark_submission_started(
        self,
        batch_kind: str,
        reservation_id: str,
        job_name: str,
        now_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Lease one durable batch while its Slurm submission is in flight."""

        if batch_kind not in {"retry", "fallback"}:
            raise ValueError(f"Unsupported batch kind: {batch_kind}")
        now_epoch = now_epoch or epoch_now()
        folder_name = "retry-batches" if batch_kind == "retry" else "fallback-batches"
        batch_path = self.root / folder_name / reservation_id / "batch.json"
        batch = read_json(batch_path)
        if batch.get("status") not in {"planned", "submitting"}:
            raise RuntimeError(f"Batch is not available for submission: {reservation_id}")
        batch.update(
            status="submitting",
            submission_job_name=job_name,
            submission_started_epoch=now_epoch,
            submission_lease_expires_epoch=now_epoch + SUBMISSION_LEASE_SECONDS,
            submission_attempts=int(batch.get("submission_attempts", 0)) + 1,
        )
        write_json_atomically(batch_path, batch)
        return batch

    def record_fallback_submission(
        self,
        reservation_id: str,
        success: bool,
        job_id: str | None = None,
        error: str = "",
        now_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Commit a fallback preparation array or release it for resubmission."""

        now_epoch = now_epoch or epoch_now()
        batch_path = self.root / "fallback-batches" / reservation_id / "batch.json"
        batch = read_json(batch_path)
        batch.update(
            status="submitted" if success else "submission_failed",
            job_id=job_id,
            error=error or None,
            submitted_epoch=now_epoch,
            submission_lease_expires_epoch=0,
        )
        write_json_atomically(batch_path, batch)
        positions = {
            int(item): position
            for position, item in enumerate(batch["document_indices"])
        }
        for document in self.documents():
            if int(document["document_index"]) not in positions:
                continue
            document.update(
                status=("chandra_fallback_scheduled" if success else "chandra_fallback_pending"),
                fallback_after_epoch=(0 if success else now_epoch + 120),
                fallback_submission_error=error or None,
                scheduled_job_id=job_id,
                scheduled_array_index=positions[int(document["document_index"])],
                scheduled_epoch=now_epoch if success else document.get("scheduled_epoch"),
                updated_epoch=now_epoch,
            )
            write_json_atomically(self.document_path(document["document_id"]), document)
        return batch

    def complete_fallback_preparation(
        self,
        document_id: str,
        success: bool,
        error: str = "",
        now_epoch: int | None = None,
        allocation_terminal_confirmed: bool = False,
    ) -> dict[str, Any]:
        """Finish the fallback preparation attempt without bypassing GPU results."""

        now_epoch = now_epoch or epoch_now()
        with document_lock(self.root, document_id):
            document = read_json(self.document_path(document_id))
            active_path = Path(str(document.get("active_attempt", "")))
            if not active_path.is_file():
                raise RuntimeError(f"No active fallback attempt: {document_id}")
            attempt = read_json(active_path)
            attempt.update(
                ended_epoch=now_epoch,
                exit_code="0:0" if success else "1:0",
                state="COMPLETED" if success else "FAILED",
                error=error or None,
                failure_cause=None if success else "extraction_error",
                outcome="chandra_fallback_queued" if success else "failed",
                method="chandra_failure_fallback_preparation",
            )
            write_json_atomically(active_path, attempt)
            document.pop("active_attempt", None)
            document.update(
                last_slurm_job_id=str(attempt["slurm_job_id"]),
                last_array_index=str(attempt["array_index"]),
                last_allocation_terminal=allocation_terminal_confirmed,
            )
            if success:
                document.update(
                    status="chandra_fallback_queued",
                    terminal=False,
                    failure_cause=None,
                    fallback_prepared_epoch=now_epoch,
                    updated_epoch=now_epoch,
                )
            elif int(document["attempt_count"]) >= self.configuration.max_attempts:
                document.update(
                    status="failed",
                    terminal=True,
                    failure_cause="extraction_error",
                    updated_epoch=now_epoch,
                )
            else:
                document.update(
                    status="chandra_fallback_pending",
                    terminal=False,
                    failure_cause="extraction_error",
                    fallback_after_epoch=now_epoch + 120,
                    updated_epoch=now_epoch,
                )
            write_json_atomically(self.document_path(document_id), document)
            return {"attempt": attempt, "document": document}

    def reconcile_fallback_results(self, queue_root: Path) -> dict[str, int]:
        """Make fallback documents terminal only after every page task validates."""

        completed = 0
        failed = 0
        for document in self.documents():
            if document["status"] != "chandra_fallback_queued":
                continue
            index = int(document["document_index"])
            producer_path = queue_root / "producers" / f"{index:06d}.json"
            if not producer_path.is_file():
                continue
            producer = read_json(producer_path)
            task_ids = list(producer.get("task_ids", []))
            run_folder = Path(document["run_folder"])
            manifest = (
                read_json(run_folder / "routing_manifest.json")
                if (run_folder / "routing_manifest.json").is_file()
                else {}
            )
            expected_tasks = int(manifest.get("chandra_task_count", -1))
            task_set_complete = bool(
                manifest.get("fallback_type") == "chandra_failure"
                and expected_tasks >= 0
                and int(producer.get("task_count", -1)) == expected_tasks
                and len(task_ids) == expected_tasks
                and len(set(task_ids)) == expected_tasks
            )
            if not task_set_complete:
                document.update(
                    status="failed",
                    terminal=True,
                    failure_cause="extraction_error",
                    extraction_method="chandra_failure_fallback",
                    fallback_validated=False,
                    fallback_validation_error="fallback_task_set_mismatch",
                    completed_epoch=epoch_now(),
                    updated_epoch=epoch_now(),
                )
                write_json_atomically(
                    self.document_path(document["document_id"]), document
                )
                failed += 1
                continue
            outcomes: list[bool] = []
            for task_id in task_ids:
                metadata = read_json(queue_root / "queue_metadata.json")
                batch_number = (index - 1) // int(metadata["batch_documents"])
                terminal_path = (
                    queue_root / "batches" / f"batch-{batch_number:06d}"
                    / "terminal" / f"{task_id}.json"
                )
                if not terminal_path.is_file():
                    outcomes = []
                    break
                terminal = read_json(terminal_path)
                output = Path(str(terminal.get("output_folder") or "")) / "result.json"
                result = read_json(output) if output.is_file() else {}
                validation = result.get("output_validation", {})
                outcomes.append(bool(
                    terminal.get("status") == "success"
                    and result.get("status") == "success"
                    and str(result.get("parsed_markdown") or "").strip()
                    and validation.get("nonempty")
                    and validation.get("nonrepetitive")
                    and validation.get("nontruncated")
                ))
            if task_ids and not outcomes:
                continue
            is_success = all(outcomes)
            document.update(
                status="success" if is_success else "failed",
                terminal=True,
                failure_cause=None if is_success else "extraction_error",
                extraction_method="chandra_failure_fallback",
                fallback_validated=True,
                completed_epoch=epoch_now(),
                updated_epoch=epoch_now(),
            )
            write_json_atomically(self.document_path(document["document_id"]), document)
            if is_success:
                completed += 1
            else:
                failed += 1
        return {"completed": completed, "failed": failed}

    def record_retry_submission(
        self,
        reservation_id: str,
        success: bool,
        job_id: str | None = None,
        error: str = "",
        now_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Commit a retry array ID or release its documents after sbatch failure."""

        now_epoch = now_epoch or epoch_now()
        batch_path = self.root / "retry-batches" / reservation_id / "batch.json"
        batch = read_json(batch_path)
        batch.update(
            status="submitted" if success else "submission_failed",
            job_id=job_id,
            submission_error=error or None,
            submitted_epoch=now_epoch,
            submission_lease_expires_epoch=0,
        )
        write_json_atomically(batch_path, batch)
        documents_by_index = {
            int(item["document_index"]): item for item in self.documents()
        }
        for array_index, document_index in enumerate(batch["document_indices"]):
            document = documents_by_index[int(document_index)]
            if success:
                document.update(
                    status="scheduled",
                    scheduled_job_id=job_id,
                    scheduled_array_index=array_index,
                    scheduled_epoch=now_epoch,
                    updated_epoch=now_epoch,
                )
                write_json_atomically(
                    self.document_path(document["document_id"]), document
                )
            else:
                self.record_unstarted_failure(
                    document["document_id"],
                    "submission_failure",
                    cluster=str(batch["cluster"]),
                    slurm_job_id="submission-failed",
                    array_index=str(array_index),
                    state="SUBMISSION_FAILED",
                    exit_code="1:0",
                    error=error or "sbatch failed",
                    now_epoch=now_epoch,
                    allocation_terminal_confirmed=True,
                )
        return batch

    def record_initial_submission(
        self,
        index_path: Path,
        cluster: str,
        job_id: str,
        now_epoch: int | None = None,
    ) -> dict[str, int]:
        """Attach one accepted initial array to its document records."""

        now_epoch = now_epoch or epoch_now()
        documents_by_index = {
            int(item["document_index"]): item for item in self.documents()
        }
        recorded = 0
        for array_index, line in enumerate(
            index_path.read_text(encoding="utf-8").splitlines()
        ):
            if not line.strip():
                continue
            document_id = str(documents_by_index[int(line) + 1]["document_id"])
            with document_lock(self.root, document_id):
                document = read_json(self.document_path(document_id))
                if document["terminal"] or document["status"] not in {
                    "pending", "scheduled", "running"
                }:
                    continue
                status = (
                    "scheduled" if document["status"] == "pending"
                    else document["status"]
                )
                document.update(
                    status=status,
                    scheduled_cluster=cluster,
                    scheduled_job_id=job_id,
                    scheduled_array_index=array_index,
                    scheduled_epoch=int(
                        document.get("scheduled_epoch") or now_epoch
                    ),
                    updated_epoch=now_epoch,
                )
                write_json_atomically(self.document_path(document_id), document)
            recorded += 1
        return {"recorded": recorded}

    def record_submission_failure(
        self,
        index_path: Path,
        cluster: str,
        error: str,
        now_epoch: int | None = None,
    ) -> dict[str, int]:
        """Record an attempt for every document in a rejected array submission."""

        now_epoch = now_epoch or epoch_now()
        documents_by_index = {
            int(item["document_index"]): item for item in self.documents()
        }
        recorded = 0
        for array_index, line in enumerate(
            index_path.read_text(encoding="utf-8").splitlines()
        ):
            if not line.strip():
                continue
            document_index = int(line) + 1
            document = documents_by_index[document_index]
            self.record_unstarted_failure(
                document["document_id"],
                "submission_failure",
                cluster=cluster,
                slurm_job_id="submission-failed",
                array_index=str(array_index),
                state="SUBMISSION_FAILED",
                exit_code="1:0",
                error=error,
                now_epoch=now_epoch,
                allocation_terminal_confirmed=True,
            )
            recorded += 1
        return {"recorded": recorded}

    def sync_producers(
        self,
        queue_root: Path,
        run_folder_list: Path,
        status_folder: Path,
    ) -> dict[str, int]:
        """Publish all terminal ledger outcomes to the GPU queue idempotently."""

        from gpu_task_queue import GpuTaskQueue

        queue = GpuTaskQueue.open(queue_root)
        status_folder.mkdir(parents=True, exist_ok=True)
        published = 0
        failed = 0
        missing = 0
        for document in self.documents():
            if not document["terminal"]:
                continue
            document_index = int(document["document_index"])
            producer_path = queue_root / "producers" / f"{document_index:06d}.json"
            producer_record = read_json(producer_path) if producer_path.is_file() else {}
            expected_status = (
                "success" if document["status"] == "success" else "failed"
            )
            if document.get("producer_publication_terminal"):
                expected_status = "failed"
            if producer_record.get("status") != expected_status:
                producer = {
                    "cluster": "coordinator",
                    "slurm_job_id": str(document.get("scheduled_job_id") or ""),
                    "worker_id": "cpu-ledger-reconciliation",
                }
                try:
                    if document.get("producer_publication_terminal"):
                        run_folder = Path(document["run_folder"])
                        queue.record_producer_failure(
                            document_index,
                            run_folder if run_folder.is_dir() else None,
                            "CPU output publication previously exhausted retries",
                            producer,
                        )
                        failed += 1
                    elif document["status"] == "success":
                        queue.publish_document(
                            document_index,
                            Path(document["run_folder"]),
                            run_folder_list,
                            producer,
                        )
                        published += 1
                    else:
                        run_folder = Path(document["run_folder"])
                        queue.record_producer_failure(
                            document_index,
                            run_folder if run_folder.is_dir() else None,
                            "CPU retry policy exhausted: "
                            f"{document.get('failure_cause') or 'unknown'}",
                            producer,
                        )
                        failed += 1
                except (OSError, RuntimeError, ValueError) as error:
                    with document_lock(self.root, document["document_id"]):
                        current = read_json(
                            self.document_path(document["document_id"])
                        )
                        failures = int(
                            current.get("producer_publication_failures", 0)
                        ) + 1
                        current.update(
                            producer_publication_failures=failures,
                            producer_publication_error=(
                                f"{type(error).__name__}: {error}"
                            ),
                            updated_epoch=epoch_now(),
                        )
                        write_json_atomically(
                            self.document_path(document["document_id"]), current
                        )
                    if failures < 3:
                        missing += 1
                        continue
                    try:
                        run_folder = Path(document["run_folder"])
                        queue.record_producer_failure(
                            document_index,
                            run_folder if run_folder.is_dir() else None,
                            "CPU output publication failed after three attempts: "
                            f"{type(error).__name__}: {error}",
                            producer,
                        )
                        with document_lock(self.root, document["document_id"]):
                            current = read_json(
                                self.document_path(document["document_id"])
                            )
                            current.update(
                                producer_publication_terminal=True,
                                producer_publication_terminal_epoch=epoch_now(),
                                producer_publication_status="failed",
                                updated_epoch=epoch_now(),
                            )
                            write_json_atomically(
                                self.document_path(document["document_id"]), current
                            )
                        failed += 1
                    except (OSError, RuntimeError, ValueError):
                        missing += 1
                        continue

            try:
                producer_record = read_json(producer_path)
            except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
                missing += 1
                continue
            if producer_record.get("status") not in {"success", "failed"}:
                missing += 1
                continue

            value = str(producer_record["status"])
            status_path = status_folder / f"{document_index:06d}.status"
            temporary = status_path.with_name(
                f".{status_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            )
            temporary.write_text(value + "\n", encoding="utf-8")
            os.replace(temporary, status_path)

        return {"published": published, "failed": failed, "missing": missing}

    def status(self) -> dict[str, Any]:
        documents = self.documents()
        counts = Counter(str(item["status"]) for item in documents)
        failures = Counter(
            str(item["failure_cause"])
            for item in documents
            if item.get("failure_cause")
        )
        terminal = sum(bool(item["terminal"]) for item in documents)
        resource_tiers = Counter(
            (
                f"{item['resource_profile']['memory_gb']}G/"
                f"{format_walltime(int(item['resource_profile']['walltime_seconds']))}"
            )
            for item in documents
            if not item["terminal"]
        )
        return {
            "schema_version": LEDGER_SCHEMA_VERSION,
            "expected_documents": len(documents),
            "terminal_documents": terminal,
            "status_counts": dict(counts),
            "failure_categories": dict(failures),
            "retry_pending": counts["retry_pending"],
            "retry_planned": counts["retry_planned"],
            "running": counts["running"],
            "fallback_pending": sum(
                count for state, count in counts.items()
                if state.startswith("chandra_fallback")
            ),
            "retry_tiers": dict(resource_tiers),
            "complete": terminal == len(documents),
        }


def retry_configuration_from_args(args: argparse.Namespace) -> RetryConfiguration:
    return RetryConfiguration(
        max_attempts=args.max_attempts,
        memory_tiers_gb=tuple(parse_memory_gb(item) for item in args.memory_tiers.split(",")),
        walltime_tiers_seconds=tuple(
            parse_walltime_seconds(item) for item in args.walltime_tiers.split(",")
        ),
        backoff_seconds=tuple(int(item) for item in args.backoffs.split(",")),
        chandra_failure_fallback=args.chandra_failure_fallback == "enabled",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    initialize = subparsers.add_parser("initialize")
    initialize.add_argument("--ledger-root", type=Path, required=True)
    initialize.add_argument("--documents-jsonl", type=Path, required=True)
    initialize.add_argument("--run-folder-list", type=Path, required=True)
    initialize.add_argument("--max-attempts", type=int, default=12)
    initialize.add_argument("--memory-tiers", default="7G,14G,28G")
    initialize.add_argument("--walltime-tiers", default="01:00:00,02:00:00,04:00:00")
    initialize.add_argument("--backoffs", default="120,600,1800")
    initialize.add_argument(
        "--chandra-failure-fallback", choices=("disabled", "enabled"), default="disabled"
    )

    begin = subparsers.add_parser("begin")
    begin.add_argument("--ledger-root", type=Path, required=True)
    begin.add_argument("--document-id", required=True)
    begin.add_argument("--cluster", required=True)
    begin.add_argument("--slurm-job-id", required=True)
    begin.add_argument("--array-index", required=True)
    begin.add_argument("--node", default="")

    complete = subparsers.add_parser("complete")
    complete.add_argument("--ledger-root", type=Path, required=True)
    complete.add_argument("--document-id", required=True)
    complete.add_argument("--status", choices=("success", "failed"), required=True)
    complete.add_argument("--state", required=True)
    complete.add_argument("--exit-code", required=True)
    complete.add_argument("--error", default="")
    complete.add_argument("--failure-cause", choices=sorted(FAILURE_CAUSES))
    complete.add_argument("--max-rss")
    complete.add_argument("--stdout-log")
    complete.add_argument("--stderr-log")

    plan = subparsers.add_parser("plan-retries")
    plan.add_argument("--ledger-root", type=Path, required=True)
    plan.add_argument("--summary-lines", action="store_true")

    status = subparsers.add_parser("status")
    status.add_argument("--ledger-root", type=Path, required=True)
    status.add_argument("--summary-line", action="store_true")
    status.add_argument("--complete-only", action="store_true")

    reconcile = subparsers.add_parser("reconcile-slurm")
    reconcile.add_argument("--ledger-root", type=Path, required=True)
    reconcile.add_argument("--cluster", required=True)
    reconcile.add_argument("--job-id", required=True)
    reconcile.add_argument("--index-list", type=Path, required=True)

    retry_submission = subparsers.add_parser("record-retry-submission")
    retry_submission.add_argument("--ledger-root", type=Path, required=True)
    retry_submission.add_argument("--reservation-id", required=True)
    retry_submission.add_argument(
        "--status", choices=("success", "failed"), required=True
    )
    retry_submission.add_argument("--job-id")
    retry_submission.add_argument("--error", default="")

    start_submission = subparsers.add_parser("start-submission")
    start_submission.add_argument("--ledger-root", type=Path, required=True)
    start_submission.add_argument(
        "--batch-kind", choices=("retry", "fallback"), required=True
    )
    start_submission.add_argument("--reservation-id", required=True)
    start_submission.add_argument("--job-name", required=True)

    submission_failure = subparsers.add_parser("record-submission-failure")
    submission_failure.add_argument("--ledger-root", type=Path, required=True)
    submission_failure.add_argument("--index-list", type=Path, required=True)
    submission_failure.add_argument("--cluster", required=True)
    submission_failure.add_argument("--error", required=True)

    initial_submission = subparsers.add_parser("record-initial-submission")
    initial_submission.add_argument("--ledger-root", type=Path, required=True)
    initial_submission.add_argument("--index-list", type=Path, required=True)
    initial_submission.add_argument("--cluster", required=True)
    initial_submission.add_argument("--job-id", required=True)

    sync_producers = subparsers.add_parser("sync-producers")
    sync_producers.add_argument("--ledger-root", type=Path, required=True)
    sync_producers.add_argument("--queue-root", type=Path, required=True)
    sync_producers.add_argument("--run-folder-list", type=Path, required=True)
    sync_producers.add_argument("--status-folder", type=Path, required=True)
    sync_producers.add_argument("--complete-only", action="store_true")

    plan_fallback = subparsers.add_parser("plan-fallback")
    plan_fallback.add_argument("--ledger-root", type=Path, required=True)
    plan_fallback.add_argument("--summary-line", action="store_true")

    fallback_submission = subparsers.add_parser("record-fallback-submission")
    fallback_submission.add_argument("--ledger-root", type=Path, required=True)
    fallback_submission.add_argument("--reservation-id", required=True)
    fallback_submission.add_argument("--status", choices=("success", "failed"), required=True)
    fallback_submission.add_argument("--job-id")
    fallback_submission.add_argument("--error", default="")

    complete_fallback = subparsers.add_parser("complete-fallback")
    complete_fallback.add_argument("--ledger-root", type=Path, required=True)
    complete_fallback.add_argument("--document-id", required=True)
    complete_fallback.add_argument("--status", choices=("success", "failed"), required=True)
    complete_fallback.add_argument("--error", default="")

    reconcile_fallback = subparsers.add_parser("reconcile-fallbacks")
    reconcile_fallback.add_argument("--ledger-root", type=Path, required=True)
    reconcile_fallback.add_argument("--queue-root", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "initialize":
        ledger = CpuAttemptLedger.initialize(
            args.ledger_root,
            args.documents_jsonl,
            args.run_folder_list,
            retry_configuration_from_args(args),
        )
        result: Any = ledger.status()
    else:
        ledger = CpuAttemptLedger.open(args.ledger_root)
        if args.command == "begin":
            result = ledger.begin_attempt(
                args.document_id,
                args.cluster,
                args.slurm_job_id,
                args.array_index,
                args.node,
            )
        elif args.command == "complete":
            result = ledger.complete_attempt(
                args.document_id,
                success=args.status == "success",
                state=args.state,
                exit_code=args.exit_code,
                error=args.error,
                failure_cause=args.failure_cause,
                max_rss=args.max_rss,
                stdout_log=args.stdout_log,
                stderr_log=args.stderr_log,
            )
        elif args.command == "plan-retries":
            result = ledger.plan_retry_batches()
            if args.summary_lines:
                for batch in result:
                    print(
                        "\t".join(
                            str(batch.get(key) if batch.get(key) is not None else "")
                            for key in (
                                "reservation_id",
                                "cluster",
                                "memory_gb",
                                "walltime",
                                "index_path",
                                "dependency_preflight_required",
                                "status",
                                "submission_job_name",
                                "submission_lease_expires_epoch",
                                "excluded_nodes_csv",
                            )
                        )
                    )
                return
        elif args.command == "reconcile-slurm":
            result = ledger.reconcile_slurm_job(
                args.cluster, args.job_id, args.index_list
            )
        elif args.command == "record-retry-submission":
            result = ledger.record_retry_submission(
                args.reservation_id,
                args.status == "success",
                args.job_id,
                args.error,
            )
        elif args.command == "start-submission":
            result = ledger.mark_submission_started(
                args.batch_kind,
                args.reservation_id,
                args.job_name,
            )
        elif args.command == "record-submission-failure":
            result = ledger.record_submission_failure(
                args.index_list, args.cluster, args.error
            )
        elif args.command == "sync-producers":
            result = ledger.sync_producers(
                args.queue_root, args.run_folder_list, args.status_folder
            )
            if args.complete_only and result["missing"]:
                raise SystemExit(3)
        elif args.command == "plan-fallback":
            result = ledger.plan_fallback_batch()
            if args.summary_line:
                if result:
                    print("\t".join(
                        str(result.get(key) if result.get(key) is not None else "")
                        for key in (
                        "reservation_id", "cluster", "index_path", "status",
                        "submission_job_name", "submission_lease_expires_epoch"
                        )
                    ))
                return
        elif args.command == "record-fallback-submission":
            result = ledger.record_fallback_submission(
                args.reservation_id,
                args.status == "success",
                args.job_id,
                args.error,
            )
        elif args.command == "record-initial-submission":
            result = ledger.record_initial_submission(
                args.index_list, args.cluster, args.job_id
            )
        elif args.command == "complete-fallback":
            result = ledger.complete_fallback_preparation(
                args.document_id, args.status == "success", args.error
            )
        elif args.command == "reconcile-fallbacks":
            result = ledger.reconcile_fallback_results(args.queue_root)
        else:
            result = ledger.status()
            if args.summary_line:
                print(
                    f"terminal={result['terminal_documents']}/{result['expected_documents']} "
                    f"running={result['running']} retry_pending={result['retry_pending']} "
                    f"retry_planned={result['retry_planned']}"
                )
                return
            if args.complete_only and not result["complete"]:
                raise SystemExit(3)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
