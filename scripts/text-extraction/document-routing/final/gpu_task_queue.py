"""Coordinate streaming Granite and Chandra tasks on a shared filesystem.

The queue is intentionally implemented with ordinary files and directories so
GPSC5 and GPSC7 can coordinate without cross-cluster Slurm dependencies. Task
publication, claims, result publication, and terminal markers use atomic
filesystem operations. Queue directories are split into bounded document
batches so later experiments can submit and retire batches independently.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import sys
import threading
import time
import traceback
import urllib.error
import uuid
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Iterator


QUEUE_SCHEMA_VERSION = "1.3"
SUPPORTED_QUEUE_SCHEMA_VERSIONS = {"1.1", "1.2", QUEUE_SCHEMA_VERSION}
MODEL_KINDS = ("chandra", "granite")
DEFAULT_TASK_MODELS = {
    "chandra_ocr": "datalab-to/chandra-ocr-2",
    "chandra_table_recovery": "datalab-to/chandra-ocr-2",
    "chart": "ibm-granite/granite-vision-4.1-4b",
    "photograph": "ibm-granite/granite-vision-4.1-4b",
    "map": "ibm-granite/granite-vision-4.1-4b",
}
DEFAULT_BATCH_DOCUMENTS = 1_000
MAX_TASK_FILE_BYTES = 100_000_000
MAX_TASKS_PER_DOCUMENT = 100_000
SAME_WORKER_RETRY_DELAY_SECONDS = 60
SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class TaskProcessingError(RuntimeError):
    """A task failure carrying an explicit queue retry decision."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class PublicationConsistencyError(ValueError):
    """A producer and its document publication came from different updates."""


def epoch_now() -> int:
    """Return the current whole-second Unix time."""

    return int(time.time())


def append_service_request_log(
    task_id: str,
    attempt: int,
    model_kind: str,
    requests: list[dict[str, Any]],
) -> None:
    """Append bounded request correlation records beside the vLLM log."""

    path_value = os.environ.get("SERVICE_REQUEST_LOG")
    if not path_value:
        return
    path = Path(path_value)
    records = []
    for request in requests:
        records.append(json.dumps({
            "schema_version": "vision-request-telemetry-1.0",
            "task_id": task_id,
            "queue_attempt": attempt,
            "model_kind": model_kind,
            "request_id": request.get("request_id"),
            "response_id": request.get("response_id"),
            "request_started_epoch": request.get("request_started_epoch"),
            "request_ended_epoch": request.get("request_ended_epoch"),
            "http_outcome": request.get("http_outcome"),
        }, ensure_ascii=False, separators=(",", ":")))
    if not records:
        return
    payload = ("\n".join(records) + "\n").encode("utf-8")
    try:
        descriptor = os.open(
            path,
            os.O_APPEND | os.O_CREAT | os.O_WRONLY,
            0o600,
        )
        try:
            os.write(descriptor, payload)
        finally:
            os.close(descriptor)
    except OSError:
        # Request telemetry must never change the task outcome.
        return


def failure_is_retryable(error: BaseException) -> bool:
    """Retry transport/runtime failures, but not deterministic task defects."""

    if isinstance(error, TaskProcessingError):
        return error.retryable
    if getattr(error, "retryable", False) is True:
        return True
    if isinstance(error, urllib.error.HTTPError):
        return error.code in {408, 429} or error.code >= 500
    return not isinstance(error, (ImportError, ValueError))


def chandra_failure_from_metadata(metadata: dict[str, Any]) -> TaskProcessingError:
    """Preserve a Chandra worker's failure detail and retry decision."""

    attempts = metadata.get("attempts") or []
    detail = metadata.get("failure_detail") or (
        attempts[-1].get("error")
        if attempts
        else "Chandra OCR task failed without attempt metadata"
    )
    error = TaskProcessingError(
        str(detail), retryable=bool(metadata.get("retryable"))
    )
    setattr(error, "task_telemetry", {
        key: metadata.get(key)
        for key in (
            "image_provenance",
            "preprocessing_seconds",
            "inference_seconds",
            "validation_seconds",
        )
    })
    return error


def model_kind_for_task_type(task_type: str) -> str:
    """Return the sole model family allowed to process one task type."""

    if task_type in {"chandra_ocr", "chandra_table_recovery"}:
        return "chandra"
    if task_type in {"chart", "photograph", "map"}:
        return "granite"
    raise ValueError(f"Unsupported GPU task type: {task_type}")


def read_json_object(path: Path) -> dict[str, Any]:
    """Read one JSON object."""

    value = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")

    return value


def rewrite_tree_paths(value: Any, source_root: Path, target_root: Path) -> Any:
    """Rewrite absolute paths rooted in a checkpoint generation."""

    if isinstance(value, dict):
        return {
            key: rewrite_tree_paths(item, source_root, target_root)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [rewrite_tree_paths(item, source_root, target_root) for item in value]
    if isinstance(value, str):
        source = str(source_root.resolve())
        if value == source or value.startswith(source + os.sep):
            return str(target_root.resolve()) + value[len(source):]
    return value


def read_jsonl_objects(path: Path) -> list[dict[str, Any]]:
    """Read object records from an optional JSON Lines file."""

    if not path.is_file():
        return []
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if any(not isinstance(item, dict) for item in records):
        raise ValueError(f"Expected JSON objects in {path}")
    return records


def write_json_atomically(
    path: Path,
    value: dict[str, Any],
    *,
    create_parent: bool = True,
) -> None:
    """Replace a JSON file atomically after flushing its temporary file."""

    if create_parent:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.partial"
    )
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL

    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW

    descriptor = os.open(temporary, flags, 0o600)

    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(value, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def create_marker_directory(path: Path) -> bool:
    """Create an empty marker directory and report whether this call won."""

    try:
        path.mkdir(mode=0o700)
        return True
    except FileExistsError:
        return False


def remove_empty_directory(path: Path) -> None:
    """Remove an internal marker directory if it is still empty."""

    try:
        path.rmdir()
    except FileNotFoundError:
        pass
    except OSError:
        # A concurrent publisher or diagnostic file can make the marker
        # nonempty. Leaving it in place is safer than recursive removal.
        pass


def path_is_within(path: Path, parent: Path) -> bool:
    """Return whether one resolved path is beneath another."""

    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


_PIPELINE_MODULE: ModuleType | None = None


def load_pipeline_module() -> ModuleType:
    """Load pipeline.py without importing GPU or Docling dependencies."""

    global _PIPELINE_MODULE

    if _PIPELINE_MODULE is not None:
        return _PIPELINE_MODULE

    pipeline_path = Path(__file__).with_name("pipeline.py")
    pipeline_folder = str(pipeline_path.parent)

    # spec_from_file_location does not add the loaded module's folder to the
    # import path. Pipeline has maintained sibling modules such as
    # text_quality.py that must remain importable in queue-worker processes.
    if pipeline_folder not in sys.path:
        sys.path.insert(0, pipeline_folder)

    spec = importlib.util.spec_from_file_location(
        "final_pipeline_for_gpu_queue", pipeline_path
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load pipeline module: {pipeline_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _PIPELINE_MODULE = module
    return module


@dataclass(frozen=True)
class QueueConfiguration:
    """Immutable settings stored with one queue."""

    queue_root: Path
    experiment_root: Path
    trusted_output_root: Path
    run_prefix: str
    expected_producers: int
    max_attempts: int
    lease_seconds: int
    batch_documents: int
    initialized_epoch: int
    schema_version: str


@dataclass(frozen=True)
class TaskPaths:
    """Filesystem paths for one stable task identity."""

    task_id: str
    batch_root: Path
    task_folder: Path
    task_manifest: Path
    pending_marker: Path
    claim_folder: Path
    attempts_folder: Path
    terminal_marker: Path
    publication_lock: Path


@dataclass(frozen=True)
class TaskClaim:
    """One worker's lease-protected task claim."""

    task_id: str
    document_index: int
    attempt: int
    owner_token: str
    claimed_epoch: int
    lease_expires_epoch: int
    cluster: str
    gpu_target: str
    slurm_job_id: str
    worker_id: str


class GpuTaskQueue:
    """Publish, claim, recover, and finish shared Granite tasks."""

    def __init__(self, configuration: QueueConfiguration) -> None:
        self.configuration = configuration
        self.root = configuration.queue_root

    @classmethod
    def initialize(
        cls,
        queue_root: Path,
        experiment_root: Path,
        trusted_output_root: Path,
        run_prefix: str,
        expected_producers: int,
        max_attempts: int,
        lease_seconds: int,
        batch_documents: int = DEFAULT_BATCH_DOCUMENTS,
    ) -> "GpuTaskQueue":
        """Create a new owner-only queue beneath an experiment directory."""

        if not SAFE_IDENTIFIER.fullmatch(run_prefix):
            raise ValueError(f"Unsafe run prefix: {run_prefix}")

        for name, value in (
            ("expected_producers", expected_producers),
            ("max_attempts", max_attempts),
            ("lease_seconds", lease_seconds),
            ("batch_documents", batch_documents),
        ):
            if value < 1:
                raise ValueError(f"{name} must be at least 1")

        experiment_root = experiment_root.expanduser().resolve(strict=True)
        trusted_output_root = trusted_output_root.expanduser().resolve()
        queue_candidate = queue_root.expanduser().absolute()

        if queue_candidate.is_symlink():
            raise ValueError(f"Queue root cannot be a symlink: {queue_candidate}")

        queue_root = queue_candidate.resolve(strict=False)

        if queue_root.parent != experiment_root:
            raise ValueError("Queue root must be directly beneath experiment root")

        queue_root.mkdir(mode=0o700)
        os.chmod(queue_root, 0o700)

        for folder_name in (
            "batches",
            "producers",
            "ready-batches",
            "retired-batches",
            "workers",
            "worker-shell-status",
            "stale-publication-locks",
        ):
            folder = queue_root / folder_name
            folder.mkdir(mode=0o700)
            os.chmod(folder, 0o700)

        for index_name in ("ready-batches", "retired-batches"):
            for model_kind in MODEL_KINDS:
                folder = queue_root / index_name / model_kind
                folder.mkdir(mode=0o700)
                os.chmod(folder, 0o700)

        initialized_epoch = epoch_now()
        metadata = {
            "schema_version": QUEUE_SCHEMA_VERSION,
            "experiment_root": str(experiment_root),
            "trusted_output_root": str(trusted_output_root),
            "run_prefix": run_prefix,
            "expected_producers": expected_producers,
            "max_attempts": max_attempts,
            "lease_seconds": lease_seconds,
            "batch_documents": batch_documents,
            "initialized_epoch": initialized_epoch,
        }
        write_json_atomically(queue_root / "queue_metadata.json", metadata)
        return cls.open(queue_root)

    @classmethod
    def open(cls, queue_root: Path) -> "GpuTaskQueue":
        """Open and validate an initialized queue."""

        queue_root = queue_root.expanduser().resolve(strict=True)

        if not queue_root.is_dir() or queue_root.is_symlink():
            raise ValueError(f"Queue root must be a real directory: {queue_root}")

        metadata = read_json_object(queue_root / "queue_metadata.json")

        schema_version = str(metadata.get("schema_version") or "")

        if schema_version not in SUPPORTED_QUEUE_SCHEMA_VERSIONS:
            raise ValueError("Unsupported GPU queue schema version")

        configuration = QueueConfiguration(
            queue_root=queue_root,
            experiment_root=Path(str(metadata["experiment_root"])).resolve(),
            trusted_output_root=Path(
                str(metadata["trusted_output_root"])
            ).resolve(),
            run_prefix=str(metadata["run_prefix"]),
            expected_producers=int(metadata["expected_producers"]),
            max_attempts=int(metadata["max_attempts"]),
            lease_seconds=int(metadata["lease_seconds"]),
            batch_documents=int(metadata["batch_documents"]),
            initialized_epoch=int(metadata["initialized_epoch"]),
            schema_version=schema_version,
        )

        if configuration.experiment_root != queue_root.parent:
            raise ValueError("Queue metadata does not match its experiment root")

        return cls(configuration)

    @property
    def production_complete_path(self) -> Path:
        """Return the global producer completion marker path."""

        return self.root / "cpu_production_complete.json"

    @property
    def stop_path(self) -> Path:
        """Return the worker stop marker path."""

        return self.root / "stop.json"

    def _producer_path(self, document_index: int) -> Path:
        """Return one CPU producer's terminal record path."""

        return self.root / "producers" / f"{document_index:06d}.json"

    def _document_publication_path(self, document_index: int) -> Path:
        """Return one document's atomically written task-definition path."""

        return (
            self._ensure_batch(document_index)
            / "document-publications"
            / f"{document_index:06d}.json"
        )

    def _document_lock_path(self, document_index: int) -> Path:
        """Return the atomic mutation lock for one document producer."""

        return (
            self._ensure_batch(document_index)
            / "document-locks"
            / f"{document_index:06d}.lock"
        )

    def _batch_number(self, document_index: int) -> int:
        if document_index < 1:
            raise ValueError("document_index must be positive")

        return (document_index - 1) // self.configuration.batch_documents

    def _batch_root(self, document_index: int) -> Path:
        return (
            self.root
            / "batches"
            / f"batch-{self._batch_number(document_index):06d}"
        )

    def _ensure_batch(self, document_index: int) -> Path:
        batch_root = self._batch_root(document_index)
        batch_root.mkdir(mode=0o700, parents=True, exist_ok=True)

        for folder_name in (
            "tasks",
            "document-publications",
            "document-locks",
            "pending",
            "claims",
            "attempts",
            "terminal",
            "publication-locks",
        ):
            (batch_root / folder_name).mkdir(mode=0o700, exist_ok=True)

        return batch_root

    @contextmanager
    def _locked_document_publication(
        self, document_index: int
    ) -> Iterator[None]:
        """Serialize success and failure records for one CPU producer."""

        lock_path = self._document_lock_path(document_index)
        owner_token = uuid.uuid4().hex
        wait_deadline = time.monotonic() + min(
            60, max(5, self.configuration.lease_seconds)
        )

        while True:
            now_epoch = epoch_now()

            if create_marker_directory(lock_path):
                try:
                    write_json_atomically(
                        lock_path / "lock.json",
                        {
                            "document_index": document_index,
                            "owner_token": owner_token,
                            "acquired_epoch": now_epoch,
                        },
                    )
                except Exception:
                    remove_empty_directory(lock_path)
                    raise

                break

            try:
                lock_age = now_epoch - int(lock_path.stat().st_mtime)
            except FileNotFoundError:
                continue

            if lock_age > self.configuration.lease_seconds:
                stale_path = (
                    self.root
                    / "stale-publication-locks"
                    / f"document-{document_index:06d}.{uuid.uuid4().hex}.lock"
                )
                moved_stale_lock = False

                try:
                    os.rename(lock_path, stale_path)
                    moved_stale_lock = True
                except (FileNotFoundError, FileExistsError, OSError):
                    pass

                if moved_stale_lock:
                    continue

            if time.monotonic() >= wait_deadline:
                raise TimeoutError(
                    f"Timed out waiting for document publication lock: "
                    f"{document_index}"
                )

            time.sleep(0.05)

        try:
            yield
        finally:
            try:
                lock = read_json_object(lock_path / "lock.json")
            except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError):
                lock = {}

            if lock.get("owner_token") == owner_token:
                (lock_path / "lock.json").unlink(missing_ok=True)
                remove_empty_directory(lock_path)

    def task_paths(self, document_index: int, task_id: str) -> TaskPaths:
        """Return all paths for a task, creating its bounded batch folders."""

        if not SAFE_IDENTIFIER.fullmatch(task_id):
            raise ValueError(f"Unsafe task ID: {task_id}")

        batch_root = self._ensure_batch(document_index)
        return TaskPaths(
            task_id=task_id,
            batch_root=batch_root,
            task_folder=batch_root / "tasks" / f"{task_id}.task",
            task_manifest=(
                batch_root / "tasks" / f"{task_id}.task" / "task.json"
            ),
            pending_marker=batch_root / "pending" / f"{task_id}.pending",
            claim_folder=batch_root / "claims" / f"{task_id}.claim",
            attempts_folder=batch_root / "attempts" / task_id,
            terminal_marker=batch_root / "terminal" / f"{task_id}.json",
            publication_lock=(
                batch_root / "publication-locks" / f"{task_id}.lock"
            ),
        )

    def paths_for_task_id(self, task_id: str) -> TaskPaths:
        """Find an existing task by its stable ID."""

        matches = list(
            (self.root / "batches").glob(
                f"batch-*/tasks/{task_id}.task/task.json"
            )
        )

        if len(matches) != 1:
            raise ValueError(
                f"Expected one task manifest for {task_id}, found {len(matches)}"
            )

        manifest = read_json_object(matches[0])
        return self.task_paths(int(manifest["document_index"]), task_id)

    def _paths_from_batch_entry(self, entry: Path, task_id: str) -> TaskPaths:
        """Resolve a task directly from a pending or claim batch entry."""

        batch_root = entry.parent.parent
        manifest_path = batch_root / "tasks" / f"{task_id}.task" / "task.json"
        manifest = read_json_object(manifest_path)
        paths = self.task_paths(int(manifest["document_index"]), task_id)

        if paths.batch_root != batch_root:
            raise ValueError(f"Task is stored in the wrong batch: {task_id}")

        return paths

    def _validate_run_folder(
        self,
        run_folder: Path,
        document_index: int,
        run_folder_list: Path,
    ) -> Path:
        """Validate a producer's exact expected output folder."""

        run_folder_list = run_folder_list.expanduser().resolve(strict=True)
        run_lines = [
            line.strip()
            for line in run_folder_list.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        if document_index > len(run_lines):
            raise ValueError(
                f"Document index {document_index} is absent from the run list"
            )

        expected = Path(run_lines[document_index - 1]).expanduser().resolve()
        run_folder = run_folder.expanduser().resolve(strict=True)

        if run_folder != expected:
            raise ValueError(
                f"Run folder does not match document {document_index}: {run_folder}"
            )

        if not path_is_within(
            run_folder, self.configuration.trusted_output_root
        ):
            raise ValueError(f"Run folder escapes trusted output root: {run_folder}")

        if not run_folder.name.startswith(
            f"{self.configuration.run_prefix}_"
        ):
            raise ValueError(f"Run folder has the wrong prefix: {run_folder}")

        return run_folder

    def _read_document_tasks(self, run_folder: Path) -> list[dict[str, Any]]:
        """Read and validate model tasks emitted by one CPU extraction."""

        task_file = run_folder / "picture_tasks.jsonl"

        if not task_file.is_file():
            task_file = run_folder / "chart_tasks.jsonl"

        if not task_file.is_file():
            raise FileNotFoundError(f"Picture task file is missing: {run_folder}")

        if task_file.stat().st_size > MAX_TASK_FILE_BYTES:
            raise ValueError(f"Picture task file exceeds byte limit: {task_file}")

        pipeline = load_pipeline_module()
        tasks: list[dict[str, Any]] = []
        output_folders: set[str] = set()

        for line_number, line in enumerate(
            task_file.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue

            if len(tasks) >= MAX_TASKS_PER_DOCUMENT:
                raise ValueError(
                    f"Task count exceeds {MAX_TASKS_PER_DOCUMENT}: {task_file}"
                )

            try:
                raw_task = json.loads(line)

                if task_file.name == "chart_tasks.jsonl":
                    raw_task = pipeline.normalize_legacy_granite_task(
                        raw_task, run_folder
                    )

                task = pipeline.validate_granite_task(
                    raw_task, {run_folder}
                )
            except Exception as error:
                raise ValueError(
                    f"Invalid picture task at {task_file}:{line_number}: {error}"
                ) from error

            output_folder = str(task["output_folder"])

            if output_folder in output_folders:
                raise ValueError(
                    f"Duplicate picture output folder in {task_file}: "
                    f"{output_folder}"
                )

            output_folders.add(output_folder)
            tasks.append(task)

        chandra_file = run_folder / "chandra_tasks.jsonl"

        if chandra_file.is_file():
            if chandra_file.stat().st_size > MAX_TASK_FILE_BYTES:
                raise ValueError(
                    f"Chandra task file exceeds byte limit: {chandra_file}"
                )

            routing = load_pipeline_module()
            routing_path = Path(routing.__file__).with_name("ocr_routing.py")
            specification = importlib.util.spec_from_file_location(
                "final_ocr_routing", routing_path
            )

            if specification is None or specification.loader is None:
                raise ImportError(f"Cannot load OCR routing module: {routing_path}")

            routing_module = importlib.util.module_from_spec(specification)
            specification.loader.exec_module(routing_module)

            for line_number, line in enumerate(
                chandra_file.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if not line.strip():
                    continue
                if len(tasks) >= MAX_TASKS_PER_DOCUMENT:
                    raise ValueError(
                        f"Task count exceeds {MAX_TASKS_PER_DOCUMENT}: {run_folder}"
                    )
                try:
                    raw_task = json.loads(line)
                    if raw_task.get("task_type") == "chandra_table_recovery":
                        recovery_path = routing_path.with_name("table_recovery.py")
                        recovery_spec = importlib.util.spec_from_file_location(
                            "final_table_recovery", recovery_path
                        )
                        if recovery_spec is None or recovery_spec.loader is None:
                            raise ImportError(
                                f"Cannot load table recovery module: {recovery_path}"
                            )
                        recovery_module = importlib.util.module_from_spec(
                            recovery_spec
                        )
                        recovery_spec.loader.exec_module(recovery_module)
                        task = recovery_module.validate_task(
                            raw_task, {run_folder}
                        )
                    else:
                        task = routing_module.validate_chandra_task(
                            raw_task, {run_folder}
                        )
                except Exception as error:
                    raise ValueError(
                        f"Invalid Chandra task at {chandra_file}:{line_number}: {error}"
                    ) from error
                output_folder = str(task["output_folder"])
                if output_folder in output_folders:
                    raise ValueError(
                        f"Duplicate model output folder: {output_folder}"
                    )
                output_folders.add(output_folder)
                tasks.append(task)

        return tasks

    @staticmethod
    def stable_task_id(
        document_index: int,
        run_folder: Path,
        task: dict[str, Any],
        source_sha256: str | None = None,
    ) -> str:
        """Build a deterministic ID from source and model input content."""

        run_folder = run_folder.resolve()
        image = Path(str(task["image"])).resolve(strict=False)
        if source_sha256 is None:
            source_pdf = Path(str(task.get("source_pdf") or ""))
            source_identity = (
                hashlib.sha256(source_pdf.read_bytes()).hexdigest()
                if source_pdf.is_file()
                else hashlib.sha256(run_folder.name.encode("utf-8")).hexdigest()
            )
        else:
            source_identity = source_sha256
        artifact_sha256 = hashlib.sha256(image.read_bytes()).hexdigest()
        task_type = str(task["task_type"])
        identity = {
            "source_sha256": source_identity,
            "page_number": task["page_number"],
            "artifact_sha256": artifact_sha256,
            "task_type": task_type,
            "model": task.get("model_id") or DEFAULT_TASK_MODELS[task_type],
            "prompt_version": (
                task.get("prompt_version") or task.get("schema_version")
            ),
        }
        digest = hashlib.sha256(
            json.dumps(
                identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()[:24]
        return (
            f"d{document_index:06d}-p{int(task['page_number']):04d}-"
            f"i{int(task.get('picture_number', 0)):04d}-{digest}"
        )

    def _task_manifest(
        self,
        document_index: int,
        run_folder: Path,
        source_pdf: str,
        source_sha256: str,
        task: dict[str, Any],
        producer: dict[str, str],
        published_epoch: int,
        picture_provenance: dict[tuple[int, int], dict[str, Any]],
    ) -> dict[str, Any]:
        """Build one immutable queue task manifest."""

        task_id = self.stable_task_id(
            document_index, run_folder, task, source_sha256
        )
        return {
            "schema_version": QUEUE_SCHEMA_VERSION,
            "task_id": task_id,
            "document_index": document_index,
            "run_name": run_folder.name,
            "source_run_folder": str(run_folder),
            "source_pdf": source_pdf,
            "source_sha256": source_sha256,
            "artifact_sha256": hashlib.sha256(
                Path(str(task["image"])).read_bytes()
            ).hexdigest(),
            "docling_picture_provenance": picture_provenance.get(
                (
                    int(task["page_number"]),
                    int(task.get("picture_number", 0)),
                ),
                {},
            ),
            "published_epoch": published_epoch,
            "producer": producer,
            "task": task,
        }

    @staticmethod
    def _publication_digest(task_manifests: list[dict[str, Any]]) -> str:
        """Hash the immutable task definitions for one document."""

        stable_fields = (
            "schema_version",
            "task_id",
            "document_index",
            "run_name",
            "source_run_folder",
            "source_pdf",
            "source_sha256",
            "artifact_sha256",
            "docling_picture_provenance",
            "task",
        )
        definitions = [
            {field: manifest.get(field) for field in stable_fields}
            for manifest in sorted(
                task_manifests,
                key=lambda item: str(item.get("task_id") or ""),
            )
        ]
        return hashlib.sha256(
            json.dumps(
                definitions,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

    def _read_committed_producer(
        self, document_index: int
    ) -> dict[str, Any] | None:
        """Read a valid document-level commit marker, if one exists."""

        try:
            producer = read_json_object(self._producer_path(document_index))
        except FileNotFoundError:
            return None

        if (
            producer.get("status") != "success"
            or producer.get("publication_state") not in {"open", "committed"}
            or int(producer.get("document_index", 0) or 0) != document_index
        ):
            return None

        task_ids = producer.get("task_ids")

        if not isinstance(task_ids, list) or any(
            not isinstance(task_id, str)
            or not SAFE_IDENTIFIER.fullmatch(task_id)
            for task_id in task_ids
        ):
            raise ValueError(
                f"Producer has invalid task IDs for document {document_index}"
            )

        if (
            len(set(task_ids)) != len(task_ids)
            or int(producer.get("task_count", -1)) != len(task_ids)
        ):
            raise ValueError(
                f"Producer task count is inconsistent for document {document_index}"
            )

        publication_digest = producer.get("publication_digest")

        if not isinstance(publication_digest, str) or not re.fullmatch(
            r"[0-9a-f]{64}", publication_digest
        ):
            raise ValueError(
                f"Producer has no valid publication digest for document "
                f"{document_index}"
            )

        return producer

    def _read_committed_document_publication(
        self, document_index: int
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """Read and verify a committed document's complete task definition."""

        producer = self._read_committed_producer(document_index)

        if producer is None:
            return None

        publication = read_json_object(
            self._document_publication_path(document_index)
        )
        manifests = publication.get("task_manifests")

        if (
            int(publication.get("document_index", 0) or 0) != document_index
            or not isinstance(manifests, list)
            or any(not isinstance(manifest, dict) for manifest in manifests)
        ):
            raise ValueError(
                f"Invalid task publication for document {document_index}"
            )

        for manifest in manifests:
            if (
                int(manifest.get("document_index", 0) or 0) != document_index
                or manifest.get("source_run_folder") != producer.get("run_folder")
            ):
                raise ValueError(
                    f"Task is outside publication for document {document_index}"
                )

        task_ids = [str(manifest.get("task_id") or "") for manifest in manifests]
        digest = self._publication_digest(manifests)

        if (
            task_ids != producer["task_ids"]
            or digest != producer["publication_digest"]
            or int(publication.get("task_count", -1)) != len(manifests)
        ):
            raise PublicationConsistencyError(
                f"Task publication does not match producer commit for document "
                f"{document_index}"
            )

        return producer, publication

    def _task_manifest_is_committed(self, manifest: dict[str, Any]) -> bool:
        """Return whether a task belongs to its document's committed task set."""

        try:
            document_index = int(manifest["document_index"])
            task_id = str(manifest["task_id"])
            producer = self._read_committed_producer(document_index)
        except (KeyError, OSError, json.JSONDecodeError, TypeError, ValueError):
            return False

        return bool(
            producer
            and task_id in producer["task_ids"]
            and manifest.get("source_run_folder") == producer.get("run_folder")
        )

    def _committed_task_ids(self) -> set[str]:
        """Return task IDs from valid document-level commit markers."""

        task_ids: set[str] = set()

        for path in sorted((self.root / "producers").glob("*.json")):
            try:
                document_index = int(path.stem)
                producer = self._read_committed_producer(document_index)
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                continue

            if producer:
                task_ids.update(producer["task_ids"])

        return task_ids

    def _activate_document_publication(
        self, publication: dict[str, Any]
    ) -> int:
        """Materialize and expose every task in one committed publication."""

        activated = 0

        touched_batches: set[Path] = set()
        for manifest in publication["task_manifests"]:
            document_index = int(manifest["document_index"])
            paths = self.task_paths(document_index, str(manifest["task_id"]))
            touched_batches.add(paths.batch_root)

            was_materialized = paths.task_manifest.is_file()
            self._publish_task_manifest(paths, manifest)

            task_type = str(
                manifest.get("task", {}).get("task_type") or ""
            )
            if not paths.terminal_marker.exists() and not paths.claim_folder.exists():
                self._mark_task_pending(
                    paths,
                    task_type,
                )
            else:
                self._remove_task_from_ready_index(paths, task_type)

            if not was_materialized:
                activated += 1

        for batch_root in touched_batches:
            for model_kind in MODEL_KINDS:
                self._retire_ready_batch_if_complete(batch_root, model_kind)

        return activated

    def _publish_task_manifest(
        self,
        paths: TaskPaths,
        manifest: dict[str, Any],
    ) -> None:
        """Publish an immutable task directory without replacing an old one."""

        def same_task(existing: dict[str, Any]) -> bool:
            return all(
                existing.get(field) == manifest.get(field)
                for field in (
                    "schema_version",
                    "task_id",
                    "document_index",
                    "run_name",
                    "source_run_folder",
                    "source_pdf",
                    "source_sha256",
                    "artifact_sha256",
                    "docling_picture_provenance",
                    "task",
                )
            )

        if paths.task_folder.exists():
            existing = read_json_object(paths.task_manifest)

            if not same_task(existing):
                raise ValueError(
                    f"Stable task ID has different content: {paths.task_id}"
                )

            return

        temporary_folder = paths.task_folder.with_name(
            f".{paths.task_folder.name}.{os.getpid()}."
            f"{uuid.uuid4().hex}.partial"
        )
        temporary_folder.mkdir(mode=0o700)

        try:
            write_json_atomically(temporary_folder / "task.json", manifest)

            try:
                os.rename(temporary_folder, paths.task_folder)
            except OSError:
                if not paths.task_folder.is_dir():
                    raise

                existing = read_json_object(paths.task_manifest)

                if not same_task(existing):
                    raise ValueError(
                        f"Concurrent task content differs: {paths.task_id}"
                    )
        finally:
            if temporary_folder.is_dir():
                for child in temporary_folder.iterdir():
                    child.unlink(missing_ok=True)
                remove_empty_directory(temporary_folder)

    def publish_page(
        self,
        document_index: int,
        run_folder: Path,
        run_folder_list: Path,
        page_number: int,
        tasks: list[dict[str, Any]],
        source_pdf: str,
        source_sha256: str,
        producer: dict[str, str],
        picture_provenance: dict[tuple[int, int], dict[str, Any]] | None = None,
        published_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Idempotently publish one checkpoint page while production is open."""

        run_folder = self._validate_run_folder(
            run_folder, document_index, run_folder_list
        )
        if page_number < 1:
            raise ValueError("page_number must be positive")
        if any(int(task.get("page_number", 0)) != page_number for task in tasks):
            raise ValueError(f"Page {page_number} publication contains another page")
        if len(tasks) > MAX_TASKS_PER_DOCUMENT:
            raise ValueError(f"Task count exceeds {MAX_TASKS_PER_DOCUMENT}")
        if not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
            raise ValueError("source_sha256 must be a lowercase SHA-256 digest")
        output_folders: set[Path] = set()
        for task in tasks:
            task_type = str(task.get("task_type") or "")
            model_kind_for_task_type(task_type)
            image = Path(str(task.get("image") or "")).resolve(strict=True)
            output = Path(str(task.get("output_folder") or "")).resolve()
            if not path_is_within(image, run_folder):
                raise ValueError(f"Task image escapes run folder: {image}")
            if not path_is_within(output, run_folder):
                raise ValueError(f"Task output escapes run folder: {output}")
            if output in output_folders:
                raise ValueError(f"Duplicate page task output folder: {output}")
            output_folders.add(output)

        published_epoch = published_epoch or epoch_now()
        provenance = picture_provenance or {}
        page_manifests = [
            self._task_manifest(
                document_index,
                run_folder,
                source_pdf,
                source_sha256,
                task,
                producer,
                published_epoch,
                provenance,
            )
            for task in tasks
        ]
        page_task_ids = [str(item["task_id"]) for item in page_manifests]
        if len(set(page_task_ids)) != len(page_task_ids):
            raise ValueError(f"Page {page_number} contains duplicate GPU tasks")

        with self._locked_document_publication(document_index):
            existing = self._read_committed_document_publication(document_index)
            if existing is None:
                manifests: list[dict[str, Any]] = []
                page_publications: dict[str, list[str]] = {}
                first_published_epoch = published_epoch
            else:
                existing_producer, publication = existing
                manifests = list(publication["task_manifests"])
                page_publications = dict(
                    publication.get("page_publications", {})
                )
                first_published_epoch = int(
                    existing_producer.get("published_epoch") or published_epoch
                )

            page_key = str(page_number)
            prior_task_ids = page_publications.get(page_key)
            if prior_task_ids is not None and prior_task_ids != page_task_ids:
                raise ValueError(
                    f"Published page task set changed: {document_index}/{page_number}"
                )
            existing_by_id = {
                str(manifest["task_id"]): manifest for manifest in manifests
            }
            for manifest in page_manifests:
                task_id = str(manifest["task_id"])
                prior = existing_by_id.get(task_id)
                if prior is not None:
                    if self._publication_digest([prior]) != self._publication_digest(
                        [manifest]
                    ):
                        raise ValueError(
                            f"Stable task ID has different content: {task_id}"
                        )
                    continue
                manifests.append(manifest)
                existing_by_id[task_id] = manifest
            page_publications[page_key] = page_task_ids
            manifests.sort(key=lambda item: str(item["task_id"]))
            task_ids = [str(item["task_id"]) for item in manifests]
            publication_digest = self._publication_digest(manifests)
            publication = {
                "schema_version": QUEUE_SCHEMA_VERSION,
                "document_index": document_index,
                "run_name": run_folder.name,
                "run_folder": str(run_folder),
                "source_pdf": source_pdf,
                "source_sha256": source_sha256,
                "task_count": len(manifests),
                "task_ids": task_ids,
                "page_publications": page_publications,
                "publication_digest": publication_digest,
                "published_epoch": first_published_epoch,
                "producer": producer,
                "task_manifests": manifests,
            }
            producer_record = {
                key: publication[key]
                for key in (
                    "schema_version", "document_index", "run_name",
                    "run_folder", "source_pdf", "source_sha256", "task_count",
                    "task_ids", "page_publications", "publication_digest",
                    "published_epoch", "producer",
                )
            }
            producer_record.update({
                "status": "success",
                "publication_state": "open",
                "producer_closed": False,
            })
            current = self._read_committed_producer(document_index)
            if current and current.get("publication_state") == "committed":
                if current.get("page_publications", {}) != page_publications:
                    raise ValueError(
                        f"Closed producer publication changed: {document_index}"
                    )
                return current
            write_json_atomically(
                self._document_publication_path(document_index), publication
            )
            write_json_atomically(
                self._producer_path(document_index), producer_record
            )

        self._activate_document_publication(publication)
        return producer_record

    def close_producer(
        self,
        document_index: int,
        page_count: int,
        closed_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Close one producer after every authoritative page was published."""

        if page_count < 1:
            raise ValueError("page_count must be positive")
        closed_epoch = closed_epoch or epoch_now()
        with self._locked_document_publication(document_index):
            committed = self._read_committed_document_publication(document_index)
            if committed is None:
                raise ValueError(f"Document {document_index} has no page publications")
            producer, publication = committed
            declared_pages = sorted(
                int(page) for page in publication.get("page_publications", {})
            )
            expected_pages = list(range(1, page_count + 1))
            if declared_pages != expected_pages:
                raise ValueError(
                    f"Producer pages are incomplete: expected={expected_pages} "
                    f"published={declared_pages}"
                )
            declared_task_ids = [
                task_id
                for page in expected_pages
                for task_id in publication["page_publications"][str(page)]
            ]
            if (
                len(set(declared_task_ids)) != len(declared_task_ids)
                or set(declared_task_ids) != set(producer["task_ids"])
            ):
                raise ValueError(
                    f"Producer task declarations are inconsistent: {document_index}"
                )
            if producer.get("publication_state") == "committed":
                if int(producer.get("page_count", 0)) != page_count:
                    raise ValueError(
                        f"Closed producer page count changed: {document_index}"
                    )
                return producer
            closed = {
                **producer,
                "publication_state": "committed",
                "producer_closed": True,
                "page_count": page_count,
                "declared_page_task_ids": publication["page_publications"],
                "closed_epoch": closed_epoch,
            }
            write_json_atomically(self._producer_path(document_index), closed)
            return closed

    def publish_document(
        self,
        document_index: int,
        run_folder: Path,
        run_folder_list: Path,
        producer: dict[str, str],
        published_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Atomically commit, then expose one document's picture tasks."""

        run_folder = self._validate_run_folder(
            run_folder, document_index, run_folder_list
        )
        tasks = self._read_document_tasks(run_folder)
        routing_manifest = read_json_object(
            run_folder / "routing_manifest.json"
        )
        source_pdf = str(routing_manifest.get("source_pdf") or "")

        if not source_pdf:
            raise ValueError(
                f"Routing manifest has no source PDF: {run_folder}"
            )
        source_path = Path(source_pdf).expanduser()
        if not source_path.is_file() and (run_folder / "source.pdf").is_file():
            source_path = run_folder / "source.pdf"
        source_sha256 = (
            hashlib.sha256(source_path.read_bytes()).hexdigest()
            if source_path.is_file()
            else hashlib.sha256(source_pdf.encode("utf-8")).hexdigest()
        )

        picture_provenance: dict[tuple[int, int], dict[str, Any]] = {}

        for page in routing_manifest.get("pages", []):
            if not isinstance(page, dict):
                continue

            page_number = int(page.get("page_number", 0) or 0)

            for picture in page.get("pictures", []):
                if not isinstance(picture, dict):
                    continue

                picture_number = int(
                    picture.get("page_picture_number", 0) or 0
                )
                picture_provenance[(page_number, picture_number)] = picture

        published_epoch = published_epoch or epoch_now()
        task_manifests: list[dict[str, Any]] = []

        for task in tasks:
            task_manifests.append(self._task_manifest(
                document_index,
                run_folder,
                source_pdf,
                source_sha256,
                task,
                producer,
                published_epoch,
                picture_provenance,
            ))

            task_manifests.sort(key=lambda item: str(item["task_id"]))

        task_ids = [str(manifest["task_id"]) for manifest in task_manifests]
        publication_digest = self._publication_digest(task_manifests)
        publication = {
            "schema_version": QUEUE_SCHEMA_VERSION,
            "document_index": document_index,
            "run_name": run_folder.name,
            "run_folder": str(run_folder),
            "source_pdf": source_pdf,
            "source_sha256": source_sha256,
            "task_count": len(task_manifests),
            "task_ids": task_ids,
            "publication_digest": publication_digest,
            "published_epoch": published_epoch,
            "producer": producer,
            "task_manifests": task_manifests,
        }

        producer_record = {
            "schema_version": QUEUE_SCHEMA_VERSION,
            "document_index": document_index,
            "run_name": run_folder.name,
            "run_folder": str(run_folder),
            "source_pdf": source_pdf,
            "source_sha256": source_sha256,
            "status": "success",
            "publication_state": "committed",
            "producer_closed": True,
            "closed_epoch": published_epoch,
            "task_count": len(task_manifests),
            "task_ids": task_ids,
            "publication_digest": publication_digest,
            "published_epoch": published_epoch,
            "producer": producer,
        }
        with self._locked_document_publication(document_index):
            existing = self._read_committed_producer(document_index)

            if existing is not None:
                if (
                    existing.get("task_ids") != task_ids
                    or existing.get("publication_digest") != publication_digest
                    or existing.get("run_folder") != str(run_folder)
                ):
                    raise ValueError(
                        f"Committed document publication changed: "
                        f"{document_index}"
                    )

                committed = self._read_committed_document_publication(
                    document_index
                )

                if committed is None:
                    raise RuntimeError(
                        f"Committed publication disappeared: {document_index}"
                    )

                committed_publication = committed[1]
                if existing.get("publication_state") == "open":
                    result_record = {
                        **existing,
                        "publication_state": "committed",
                        "producer_closed": True,
                        "closed_epoch": published_epoch,
                    }
                    write_json_atomically(
                        self._producer_path(document_index), result_record
                    )
                else:
                    result_record = existing
            else:
                if self.production_complete_path.exists():
                    raise RuntimeError("CPU production is already marked complete")
                # The complete task definition is durable before the producer
                # record atomically commits it. Workers ignore publication files
                # without that document-level success marker.
                write_json_atomically(
                    self._document_publication_path(document_index), publication
                )
                write_json_atomically(
                    self._producer_path(document_index), producer_record
                )
                committed_publication = publication
                result_record = producer_record

        try:
            self._activate_document_publication(committed_publication)
        except OSError:
            # Activation can be retried from the committed publication without
            # rerunning CPU extraction or exposing an incomplete task set.
            pass

        return result_record

    def record_producer_failure(
        self,
        document_index: int,
        run_folder: Path | None,
        error: str,
        producer: dict[str, str],
        failed_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Publish a producer terminal marker when extraction cannot publish."""

        failed_epoch = failed_epoch or epoch_now()
        record = {
            "schema_version": QUEUE_SCHEMA_VERSION,
            "document_index": document_index,
            "run_name": run_folder.name if run_folder else None,
            "run_folder": str(run_folder.resolve()) if run_folder else None,
            "status": "failed",
            "publication_state": "aborted",
            "task_count": 0,
            "task_ids": [],
            "failed_epoch": failed_epoch,
            "error": error,
            "producer": producer,
        }
        path = self._producer_path(document_index)

        with self._locked_document_publication(document_index):
            if path.is_file():
                existing = read_json_object(path)

                if (
                    existing.get("status") == "success"
                    and existing.get("publication_state") == "committed"
                ):
                    return existing

            write_json_atomically(path, record)

        return record

    def mark_production_complete(
        self,
        reason_for_missing: str = "missing_producer_status",
        completed_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Close CPU production after filling any missing producer markers."""

        if self.production_complete_path.is_file():
            record = read_json_object(self.production_complete_path)
            self._materialize_committed_publications()
            self._retire_completed_ready_batches(
                int(record.get("completed_epoch") or epoch_now())
            )
            return record

        completed_epoch = completed_epoch or epoch_now()

        for index in range(1, self.configuration.expected_producers + 1):
            path = self._producer_path(index)

            if not path.is_file():
                self.record_producer_failure(
                    index,
                    None,
                    reason_for_missing,
                    {"cluster": "coordinator", "worker_id": "coordinator"},
                    completed_epoch,
                )

        producer_records = [
            read_json_object(path)
            for path in sorted((self.root / "producers").glob("*.json"))
        ]
        record = {
            "schema_version": QUEUE_SCHEMA_VERSION,
            "completed_epoch": completed_epoch,
            "expected_producers": self.configuration.expected_producers,
            "producer_markers": len(producer_records),
            "producer_successes": sum(
                item.get("status") == "success" for item in producer_records
            ),
            "producer_failures": sum(
                item.get("status") != "success" for item in producer_records
            ),
            "published_task_count": sum(
                int(item.get("task_count", 0) or 0) for item in producer_records
            ),
        }
        write_json_atomically(self.production_complete_path, record)
        self._materialize_committed_publications()
        self._retire_completed_ready_batches(completed_epoch)
        return record

    def request_stop(self, reason: str) -> dict[str, Any]:
        """Publish a shared stop request for allocated workers."""

        record = {
            "schema_version": QUEUE_SCHEMA_VERSION,
            "requested_epoch": epoch_now(),
            "reason": reason,
        }
        write_json_atomically(self.stop_path, record)
        return record

    def _iter_task_manifests(self) -> Iterator[Path]:
        yield from sorted(
            (self.root / "batches").glob("batch-*/tasks/*.task/task.json")
        )

    def _uses_partitioned_ready_index(self) -> bool:
        """Return whether this queue uses model-specific ready indexes."""

        return self.configuration.schema_version in {"1.2", QUEUE_SCHEMA_VERSION}

    def _ready_batch_path(self, batch_root: Path, model_kind: str) -> Path:
        if model_kind not in MODEL_KINDS:
            raise ValueError(f"Unsupported model kind: {model_kind}")
        return (
            self.root
            / "ready-batches"
            / model_kind
            / f"{batch_root.name}.ready"
        )

    def _retired_batch_path(self, batch_root: Path, model_kind: str) -> Path:
        return (
            self.root
            / "retired-batches"
            / model_kind
            / f"{batch_root.name}.json"
        )

    def _ready_task_marker(
        self,
        paths: TaskPaths,
        task_type: str,
    ) -> Path:
        model_kind = model_kind_for_task_type(task_type)
        return (
            self._ready_batch_path(paths.batch_root, model_kind)
            / f"{paths.task_id}.pending"
        )

    def _mark_task_pending(
        self,
        paths: TaskPaths,
        task_type: str,
    ) -> None:
        """Publish canonical pending state and its model-specific index entry."""

        create_marker_directory(paths.pending_marker)
        if not self._uses_partitioned_ready_index():
            create_marker_directory(
                self.root
                / "ready-batches"
                / f"{paths.batch_root.name}.ready"
            )
            return

        model_kind = model_kind_for_task_type(task_type)
        retired_path = self._retired_batch_path(paths.batch_root, model_kind)
        retired_path.unlink(missing_ok=True)
        ready_batch = self._ready_batch_path(paths.batch_root, model_kind)
        ready_batch.mkdir(mode=0o700, parents=True, exist_ok=True)
        create_marker_directory(ready_batch / f"{paths.task_id}.pending")
        retired_path.unlink(missing_ok=True)

    def _remove_task_from_ready_index(
        self,
        paths: TaskPaths,
        task_type: str,
    ) -> None:
        """Remove one task from pending state and its active ready index."""

        remove_empty_directory(paths.pending_marker)
        if self._uses_partitioned_ready_index():
            remove_empty_directory(self._ready_task_marker(paths, task_type))

    def _batch_document_bounds(self, batch_root: Path) -> tuple[int, int]:
        match = re.fullmatch(r"batch-([0-9]+)", batch_root.name)
        if match is None:
            raise ValueError(f"Invalid queue batch name: {batch_root.name}")
        batch_number = int(match.group(1))
        first = batch_number * self.configuration.batch_documents + 1
        last = min(
            first + self.configuration.batch_documents - 1,
            self.configuration.expected_producers,
        )
        return first, last

    def _batch_is_closed(self, batch_root: Path) -> bool:
        first, last = self._batch_document_bounds(batch_root)
        return all(
            self._producer_path(index).is_file()
            for index in range(first, last + 1)
        )

    def _batch_has_open_model_work(
        self,
        batch_root: Path,
        model_kind: str,
    ) -> bool:
        for folder_name, suffix in (("pending", ".pending"), ("claims", ".claim")):
            folder = batch_root / folder_name
            if not folder.is_dir():
                continue
            for entry in folder.iterdir():
                if not entry.name.endswith(suffix):
                    continue
                task_id = entry.name.removesuffix(suffix)
                try:
                    manifest = read_json_object(
                        batch_root / "tasks" / f"{task_id}.task" / "task.json"
                    )
                    task_type = str(
                        manifest.get("task", {}).get("task_type") or ""
                    )
                    task_model_kind = model_kind_for_task_type(task_type)
                except (OSError, json.JSONDecodeError, ValueError):
                    # Keep a questionable batch active so repair tools and
                    # operators can still find its canonical task state.
                    return True
                if task_model_kind == model_kind:
                    return True
        return False

    def _retire_ready_batch_if_complete(
        self,
        batch_root: Path,
        model_kind: str,
        retired_epoch: int | None = None,
    ) -> bool:
        """Remove a closed model batch from the active ready index."""

        if not self._uses_partitioned_ready_index():
            return False
        ready_batch = self._ready_batch_path(batch_root, model_kind)
        if not ready_batch.is_dir() or not self._batch_is_closed(batch_root):
            return False
        try:
            if any(ready_batch.iterdir()):
                return False
        except FileNotFoundError:
            return False
        if self._batch_has_open_model_work(batch_root, model_kind):
            return False
        try:
            ready_batch.rmdir()
        except (FileNotFoundError, OSError):
            return False
        retired_path = self._retired_batch_path(batch_root, model_kind)
        write_json_atomically(
            retired_path,
            {
                "schema_version": QUEUE_SCHEMA_VERSION,
                "batch": batch_root.name,
                "model_kind": model_kind,
                "retired_epoch": retired_epoch or epoch_now(),
            },
        )
        if ready_batch.exists():
            retired_path.unlink(missing_ok=True)
            return False
        return True

    def _retire_completed_ready_batches(
        self,
        retired_epoch: int | None = None,
    ) -> int:
        """Retire every closed model batch that has no remaining work."""

        if not self._uses_partitioned_ready_index():
            return 0
        retired = 0
        for model_kind in MODEL_KINDS:
            ready_root = self.root / "ready-batches" / model_kind
            for ready_batch in sorted(ready_root.glob("batch-*.ready")):
                batch_root = self.root / "batches" / ready_batch.name.removesuffix(
                    ".ready"
                )
                retired += self._retire_ready_batch_if_complete(
                    batch_root,
                    model_kind,
                    retired_epoch,
                )
        return retired

    def _iter_pending_markers(
        self,
        model_kind: str | None = None,
    ) -> Iterator[Path]:
        """Yield canonical pending markers from eligible ready batches."""

        if not self._uses_partitioned_ready_index():
            ready_folder = self.root / "ready-batches"
            for ready_marker in ready_folder.iterdir():
                if not ready_marker.name.endswith(".ready"):
                    continue
                batch_name = ready_marker.name.removesuffix(".ready")
                pending_folder = self.root / "batches" / batch_name / "pending"
                if pending_folder.is_dir():
                    yield from (
                        marker
                        for marker in pending_folder.iterdir()
                        if marker.name.endswith(".pending")
                    )
            return

        model_kinds = (model_kind,) if model_kind else MODEL_KINDS
        yielded: set[Path] = set()
        for indexed_model in model_kinds:
            if indexed_model not in MODEL_KINDS:
                raise ValueError(f"Unsupported model kind: {indexed_model}")
            ready_root = self.root / "ready-batches" / indexed_model
            for ready_batch in sorted(ready_root.glob("batch-*.ready")):
                batch_root = self.root / "batches" / ready_batch.name.removesuffix(
                    ".ready"
                )
                for index_marker in sorted(ready_batch.glob("*.pending")):
                    pending_marker = (
                        batch_root / "pending" / index_marker.name
                    )
                    if pending_marker.is_dir() and pending_marker not in yielded:
                        yielded.add(pending_marker)
                        yield pending_marker

    def _iter_claim_folders(self) -> Iterator[Path]:
        yield from sorted(
            (self.root / "batches").glob("batch-*/claims/*.claim")
        )

    def _iter_terminal_markers(self) -> Iterator[Path]:
        yield from sorted(
            (self.root / "batches").glob("batch-*/terminal/*.json")
        )

    def _read_task_manifest(self, paths: TaskPaths) -> dict[str, Any]:
        return read_json_object(paths.task_manifest)

    def _claim_record(self, paths: TaskPaths) -> dict[str, Any] | None:
        path = paths.claim_folder / "claim.json"

        try:
            return read_json_object(path)
        except (OSError, json.JSONDecodeError, ValueError):
            return None

    def _lease_record(
        self, paths: TaskPaths, owner_token: str
    ) -> dict[str, Any] | None:
        path = paths.claim_folder / f"lease-{owner_token}.json"

        try:
            return read_json_object(path)
        except (OSError, json.JSONDecodeError, ValueError):
            return None

    def _claim_expiry(self, paths: TaskPaths, now_epoch: int) -> tuple[int, bool]:
        claim = self._claim_record(paths)

        if claim is None:
            fallback = int(paths.claim_folder.stat().st_mtime)
            expiry = fallback + self.configuration.lease_seconds
            return expiry, now_epoch > expiry

        owner_token = str(claim.get("owner_token") or "")
        lease = self._lease_record(paths, owner_token)
        expiry = int(claim.get("lease_expires_epoch", 0) or 0)

        if lease is not None:
            expiry = max(
                expiry,
                int(lease.get("lease_expires_epoch", 0) or 0),
            )
        else:
            # A shared filesystem can briefly deny a read while another
            # process replaces the lease file. Recent filesystem activity is
            # conservative evidence that the owner can still be alive.
            try:
                lease_mtime = int(
                    (
                        paths.claim_folder
                        / f"lease-{owner_token}.json"
                    ).stat().st_mtime
                )
                expiry = max(
                    expiry,
                    lease_mtime + self.configuration.lease_seconds,
                )
            except OSError:
                pass

        return expiry, now_epoch > expiry

    def _next_attempt(self, paths: TaskPaths) -> int:
        if not paths.attempts_folder.is_dir():
            return 1

        attempts = []

        for path in paths.attempts_folder.glob("attempt-*.json"):
            match = re.match(r"attempt-([0-9]+)-", path.name)

            if match:
                attempts.append(int(match.group(1)))

        return max(attempts, default=0) + 1

    def _worker_details(
        self,
        cluster: str,
        gpu_target: str,
        slurm_job_id: str,
        worker_id: str,
    ) -> dict[str, str]:
        for name, value in (
            ("cluster", cluster),
            ("gpu_target", gpu_target),
            ("slurm_job_id", slurm_job_id),
            ("worker_id", worker_id),
        ):
            if not value or "\n" in value:
                raise ValueError(f"Unsafe worker field {name}: {value!r}")

        return {
            "cluster": cluster,
            "gpu_target": gpu_target,
            "slurm_job_id": slurm_job_id,
            "worker_id": worker_id,
        }

    def claim_next_task(
        self,
        cluster: str,
        gpu_target: str,
        slurm_job_id: str,
        worker_id: str,
        now_epoch: int | None = None,
        recover_before_claim: bool = True,
        allowed_task_types: set[str] | None = None,
        model_kind: str | None = None,
        model_id: str | None = None,
    ) -> TaskClaim | None:
        """Atomically claim the first available task."""

        now_epoch = now_epoch or epoch_now()
        worker = self._worker_details(
            cluster, gpu_target, slurm_job_id, worker_id
        )

        if recover_before_claim:
            self.recover_expired_claims(worker, now_epoch)

        for pending_marker in self._iter_pending_markers(model_kind):
            task_id = pending_marker.name.removesuffix(".pending")

            try:
                paths = self._paths_from_batch_entry(pending_marker, task_id)
                task_manifest = self._read_task_manifest(paths)
            except (FileNotFoundError, json.JSONDecodeError, ValueError):
                continue

            if not self._task_manifest_is_committed(task_manifest):
                continue

            task_type = str(
                task_manifest.get("task", {}).get("task_type") or ""
            )
            if allowed_task_types is not None and task_type not in allowed_task_types:
                continue

            if paths.terminal_marker.exists():
                self._remove_task_from_ready_index(paths, task_type)
                self._retire_ready_batch_if_complete(
                    paths.batch_root, model_kind_for_task_type(task_type)
                )
                continue

            if not create_marker_directory(paths.claim_folder):
                continue

            attempt = self._next_attempt(paths)

            if attempt > 1:
                prior_paths = sorted(
                    paths.attempts_folder.glob("attempt-*.json")
                )
                prior = read_json_object(prior_paths[-1]) if prior_paths else {}
                retry_delay = now_epoch - int(
                    prior.get("completed_epoch", now_epoch) or now_epoch
                )
                if (
                    prior.get("worker_id") == worker_id
                    and retry_delay < SAME_WORKER_RETRY_DELAY_SECONDS
                ):
                    remove_empty_directory(paths.claim_folder)
                    continue

            if attempt > self.configuration.max_attempts:
                self._terminalize_without_claim(
                    paths,
                    "failed",
                    "Task exceeded its configured maximum attempts",
                    worker,
                    now_epoch,
                )
                remove_empty_directory(paths.claim_folder)
                continue

            owner_token = uuid.uuid4().hex
            lease_expires = now_epoch + self.configuration.lease_seconds
            claim_record = {
                "schema_version": QUEUE_SCHEMA_VERSION,
                "task_id": task_id,
                "task_type": task_type,
                "model_kind": model_kind or (
                    "chandra"
                    if task_type in {"chandra_ocr", "chandra_table_recovery"}
                    else "granite"
                ),
                "model_id": model_id or "unrecorded",
                **worker,
                "owner_token": owner_token,
                "claimed_epoch": now_epoch,
                "lease_expires_epoch": lease_expires,
                "attempt": attempt,
            }
            write_json_atomically(paths.claim_folder / "claim.json", claim_record)
            write_json_atomically(
                paths.claim_folder / f"lease-{owner_token}.json",
                {
                    "task_id": task_id,
                    "owner_token": owner_token,
                    "refreshed_epoch": now_epoch,
                    "lease_expires_epoch": lease_expires,
                },
            )
            self._remove_task_from_ready_index(paths, task_type)
            return TaskClaim(
                task_id=task_id,
                document_index=int(task_manifest["document_index"]),
                attempt=attempt,
                owner_token=owner_token,
                claimed_epoch=now_epoch,
                lease_expires_epoch=lease_expires,
                cluster=cluster,
                gpu_target=gpu_target,
                slurm_job_id=slurm_job_id,
                worker_id=worker_id,
            )

        return None

    def claim_task_manifest(self, claim: TaskClaim) -> dict[str, Any]:
        """Read the immutable task manifest for a claim."""

        paths = self.task_paths(claim.document_index, claim.task_id)
        return self._read_task_manifest(paths)

    def refresh_lease(
        self,
        claim: TaskClaim,
        now_epoch: int | None = None,
    ) -> bool:
        """Refresh a claim lease only while its owner token still matches."""

        now_epoch = now_epoch or epoch_now()
        paths = self.task_paths(claim.document_index, claim.task_id)

        def read_current_owner() -> str | None:
            try:
                current = read_json_object(paths.claim_folder / "claim.json")
            except FileNotFoundError as error:
                raise OSError(
                    f"Claim metadata is temporarily unavailable for "
                    f"{claim.task_id}"
                ) from error
            except (OSError, json.JSONDecodeError, ValueError) as error:
                raise OSError(
                    f"Could not read claim ownership for {claim.task_id}"
                ) from error

            return str(current.get("owner_token") or "") or None

        if read_current_owner() != claim.owner_token:
            return False

        lease_path = paths.claim_folder / f"lease-{claim.owner_token}.json"

        try:
            write_json_atomically(
                lease_path,
                {
                    "task_id": claim.task_id,
                    "owner_token": claim.owner_token,
                    "refreshed_epoch": now_epoch,
                    "lease_expires_epoch": (
                        now_epoch + self.configuration.lease_seconds
                    ),
                },
                create_parent=False,
            )
        except FileNotFoundError as error:
            raise OSError(
                f"Could not write the lease for {claim.task_id}"
            ) from error

        return read_current_owner() == claim.owner_token

    def _materialize_committed_publications(self) -> int:
        """Retry task activation from durable document publications."""

        materialized = 0

        for producer_path in sorted((self.root / "producers").glob("*.json")):
            try:
                document_index = int(producer_path.stem)
                committed = self._read_committed_document_publication(
                    document_index
                )
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                continue

            if committed is None:
                continue

            publication = committed[1]
            missing_before = sum(
                not self.task_paths(
                    int(manifest["document_index"]),
                    str(manifest["task_id"]),
                ).task_manifest.is_file()
                for manifest in publication["task_manifests"]
            )

            try:
                self._activate_document_publication(publication)
            except (OSError, RuntimeError, ValueError):
                pass

            missing_after = sum(
                not self.task_paths(
                    int(manifest["document_index"]),
                    str(manifest["task_id"]),
                ).task_manifest.is_file()
                for manifest in publication["task_manifests"]
            )
            materialized += max(0, missing_before - missing_after)

        return materialized

    def reconcile_orphaned_tasks(
        self,
        reconciler: dict[str, str],
        now_epoch: int | None = None,
    ) -> int:
        """Run bounded orphan maintenance from at most one worker."""

        now_epoch = now_epoch or epoch_now()
        lock_folder = self.root / "reconcile-maintenance.lock"

        if not create_marker_directory(lock_folder):
            try:
                lock_age = now_epoch - int(lock_folder.stat().st_mtime)
            except FileNotFoundError:
                return 0

            if lock_age <= self.configuration.lease_seconds:
                return 0

            stale_folder = (
                self.root
                / "stale-publication-locks"
                / f"reconcile.{uuid.uuid4().hex}.lock"
            )

            try:
                os.rename(lock_folder, stale_folder)
            except (FileNotFoundError, FileExistsError, OSError):
                return 0

            if not create_marker_directory(lock_folder):
                return 0

        write_json_atomically(
            lock_folder / "lock.json",
            {"acquired_epoch": now_epoch, "reconciler": reconciler},
        )

        try:
            state_path = self.root / "reconcile_maintenance.json"
            state = read_json_object(state_path) if state_path.is_file() else {}
            last_epoch = int(state.get("completed_epoch", 0) or 0)
            interval = max(
                5,
                min(30, self.configuration.lease_seconds // 3),
            )

            if now_epoch - last_epoch < interval:
                return 0

            reconciled = self._reconcile_orphaned_tasks_unlocked(
                reconciler, now_epoch
            )
            write_json_atomically(
                state_path,
                {
                    "completed_epoch": now_epoch,
                    "reconciled_tasks": reconciled,
                    "reconciler": reconciler,
                },
            )
            return reconciled
        finally:
            (lock_folder / "lock.json").unlink(missing_ok=True)
            remove_empty_directory(lock_folder)

    def _reconcile_orphaned_tasks_unlocked(
        self,
        reconciler: dict[str, str],
        now_epoch: int | None = None,
    ) -> int:
        """Recover tasks left between two atomic queue transitions."""

        now_epoch = now_epoch or epoch_now()
        reconciled = self._materialize_committed_publications()

        for manifest_path in list(self._iter_task_manifests()):
            task_manifest = read_json_object(manifest_path)

            if not self._task_manifest_is_committed(task_manifest):
                continue

            paths = self.task_paths(
                int(task_manifest["document_index"]),
                str(task_manifest["task_id"]),
            )

            if (
                paths.terminal_marker.exists()
                or paths.pending_marker.exists()
                or paths.claim_folder.exists()
            ):
                continue

            lock_token = f"reconcile-{uuid.uuid4().hex}"

            if not self._acquire_publication_lock(paths, lock_token, now_epoch):
                continue

            try:
                if (
                    paths.terminal_marker.exists()
                    or paths.pending_marker.exists()
                    or paths.claim_folder.exists()
                ):
                    continue

                task = dict(task_manifest["task"])
                output_folder = Path(str(task["output_folder"])).resolve()

                if self.result_is_successful(output_folder, task):
                    self._write_terminal(
                        paths,
                        {
                            "schema_version": QUEUE_SCHEMA_VERSION,
                            "task_id": paths.task_id,
                            "document_index": task_manifest["document_index"],
                            "source_run_folder": task_manifest[
                                "source_run_folder"
                            ],
                            "task_type": task["task_type"],
                            "page_number": task["page_number"],
                            "picture_number": task.get("picture_number", 0),
                            "status": "success",
                            "attempt": 0,
                            "completed_epoch": now_epoch,
                            "output_folder": str(output_folder),
                            "reconciled_orphan": True,
                            **reconciler,
                        },
                    )
                else:
                    self._mark_task_pending(
                        paths,
                        str(task.get("task_type") or ""),
                    )

                reconciled += 1
            finally:
                self._release_publication_lock(paths, lock_token)

        return reconciled

    def _publication_lock_token(self, lock_folder: Path) -> str | None:
        try:
            value = read_json_object(lock_folder / "lock.json")
            return str(value.get("owner_token") or "") or None
        except (FileNotFoundError, json.JSONDecodeError, ValueError):
            return None

    def _acquire_publication_lock(
        self,
        paths: TaskPaths,
        owner_token: str,
        now_epoch: int,
    ) -> bool:
        """Fence result publication and stale-claim recovery."""

        for _ in range(2):
            if create_marker_directory(paths.publication_lock):
                write_json_atomically(
                    paths.publication_lock / "lock.json",
                    {
                        "task_id": paths.task_id,
                        "owner_token": owner_token,
                        "acquired_epoch": now_epoch,
                    },
                )
                return True

            try:
                lock_age = now_epoch - int(paths.publication_lock.stat().st_mtime)
            except FileNotFoundError:
                continue

            if lock_age <= self.configuration.lease_seconds:
                return False

            stale_folder = (
                self.root
                / "stale-publication-locks"
                / f"{paths.task_id}.{uuid.uuid4().hex}.lock"
            )

            try:
                os.rename(paths.publication_lock, stale_folder)
            except (FileNotFoundError, FileExistsError, OSError):
                return False

        return False

    def _release_publication_lock(
        self, paths: TaskPaths, owner_token: str
    ) -> None:
        if self._publication_lock_token(paths.publication_lock) != owner_token:
            return

        (paths.publication_lock / "lock.json").unlink(missing_ok=True)
        remove_empty_directory(paths.publication_lock)

    def _claim_owned(self, paths: TaskPaths, owner_token: str) -> bool:
        claim = self._claim_record(paths)
        return bool(claim and claim.get("owner_token") == owner_token)

    def _attempt_record_path(
        self, paths: TaskPaths, attempt: int, owner_token: str
    ) -> Path:
        paths.attempts_folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        return (
            paths.attempts_folder
            / f"attempt-{attempt:04d}-{owner_token}.json"
        )

    def _archive_claim(
        self,
        paths: TaskPaths,
        claim_record: dict[str, Any],
        attempt_record: dict[str, Any],
    ) -> None:
        owner_token = str(claim_record.get("owner_token") or uuid.uuid4().hex)
        attempt = int(claim_record.get("attempt", 1) or 1)
        write_json_atomically(
            self._attempt_record_path(paths, attempt, owner_token),
            attempt_record,
        )
        archived_claim = (
            paths.attempts_folder
            / f"claim-{attempt:04d}-{owner_token}"
        )

        try:
            os.rename(paths.claim_folder, archived_claim)
        except FileNotFoundError:
            pass

    @staticmethod
    def result_is_successful(
        output_folder: Path,
        task: dict[str, Any],
    ) -> bool:
        """Validate the files finalization requires for a successful result."""

        if task.get("task_type") in {"chandra_ocr", "chandra_table_recovery"}:
            result_path = output_folder / "result.json"
            if not result_path.is_file():
                return False
            try:
                result = read_json_object(result_path)
            except (json.JSONDecodeError, ValueError):
                return False
            if task.get("task_type") == "chandra_table_recovery":
                return bool(
                    result.get("status") == "success"
                    and (
                        isinstance(result.get("table"), dict)
                        or bool(result.get("table_blocks"))
                    )
                    and (output_folder / "table.html").is_file()
                )
            return bool(
                result.get("status") == "success"
                and str(result.get("parsed_markdown") or "").strip()
            )

        metadata_path = output_folder / "granite_metadata.json"

        if not metadata_path.is_file():
            return False

        try:
            metadata = read_json_object(metadata_path)
        except (json.JSONDecodeError, ValueError):
            return False

        if metadata.get("status") != "success":
            return False

        task_type = str(task.get("task_type") or "chart")
        if not load_pipeline_module().granite_result_is_compatible(
            metadata, task_type
        ):
            return False

        if task_type == "chart":
            data_path = output_folder / "chart_data.csv"
            summary_path = output_folder / "chart_summary.txt"
            return bool(
                data_path.is_file()
                and data_path.read_text(encoding="utf-8").strip()
                and summary_path.is_file()
                and summary_path.read_text(encoding="utf-8").strip()
            )

        summary_path = output_folder / "picture_summary.txt"
        return bool(
            summary_path.is_file()
            and summary_path.read_text(encoding="utf-8").strip()
        )

    def _publish_failure_output(
        self,
        paths: TaskPaths,
        task_manifest: dict[str, Any],
        failure: dict[str, Any],
        owner_token: str,
    ) -> None:
        task = dict(task_manifest["task"])
        output_folder = Path(str(task["output_folder"])).resolve()

        if self.result_is_successful(output_folder, task):
            return

        if output_folder.exists():
            return

        temporary = output_folder.parent / (
            f".{output_folder.name}.queue-{owner_token}.failed.partial"
        )

        if temporary.exists():
            return

        temporary.mkdir(mode=0o700)
        metadata = {
            "status": "failed",
            "task_type": task["task_type"],
            "source_run_folder": task["source_run_folder"],
            "source_pdf": task_manifest.get("source_pdf"),
            "docling_picture_provenance": task_manifest.get(
                "docling_picture_provenance", {}
            ),
            "image": task["image"],
            "output_folder": str(output_folder),
            "page_number": task["page_number"],
            "picture_number": task.get("picture_number", 0),
            "queue_task_id": paths.task_id,
            **failure,
        }
        failure_filename = (
            "result.json"
            if task.get("task_type") in {
                "chandra_ocr", "chandra_table_recovery"
            }
            else "granite_metadata.json"
        )
        write_json_atomically(temporary / failure_filename, metadata)

        try:
            os.rename(temporary, output_folder)
        except FileExistsError:
            (temporary / failure_filename).unlink(missing_ok=True)
            remove_empty_directory(temporary)

    def _write_terminal(
        self,
        paths: TaskPaths,
        terminal_record: dict[str, Any],
    ) -> dict[str, Any]:
        if paths.terminal_marker.is_file():
            existing = read_json_object(paths.terminal_marker)

            if existing.get("status") == "success":
                return existing

        write_json_atomically(paths.terminal_marker, terminal_record)
        task_type = str(terminal_record.get("task_type") or "")
        self._remove_task_from_ready_index(paths, task_type)
        self._retire_ready_batch_if_complete(
            paths.batch_root,
            model_kind_for_task_type(task_type),
            int(terminal_record.get("completed_epoch") or epoch_now()),
        )
        return terminal_record

    def complete_claim_success(
        self,
        claim: TaskClaim,
        temporary_output: Path,
        task_runtime: dict[str, Any],
        completed_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Atomically publish a valid result and then its success marker."""

        completed_epoch = completed_epoch or epoch_now()
        paths = self.task_paths(claim.document_index, claim.task_id)
        task_manifest = self._read_task_manifest(paths)
        task = dict(task_manifest["task"])
        output_folder = Path(str(task["output_folder"])).resolve()

        if not self.result_is_successful(temporary_output, task):
            raise ValueError(
                f"Temporary result is incomplete for {claim.task_id}: "
                f"{temporary_output}"
            )

        lock_token = f"complete-{claim.owner_token}"

        if not self._acquire_publication_lock(paths, lock_token, completed_epoch):
            raise RuntimeError(f"Could not acquire publication lock: {claim.task_id}")

        try:
            if not self._claim_owned(paths, claim.owner_token):
                raise RuntimeError(f"Claim ownership was lost: {claim.task_id}")

            already_published = self.result_is_successful(output_folder, task)

            if not already_published:
                if output_folder.exists():
                    raise FileExistsError(
                        f"Refusing to replace existing result: {output_folder}"
                    )

                os.rename(temporary_output, output_folder)

            if not self.result_is_successful(output_folder, task):
                raise ValueError(f"Published result failed validation: {output_folder}")

            claim_record = self._claim_record(paths) or {}
            attempt_record = {
                **claim_record,
                "status": "success",
                "outcome": (
                    "existing_success" if already_published else "success"
                ),
                "completed_epoch": completed_epoch,
                **task_runtime,
            }
            self._archive_claim(paths, claim_record, attempt_record)
            terminal = {
                "schema_version": QUEUE_SCHEMA_VERSION,
                "task_id": claim.task_id,
                "document_index": task_manifest["document_index"],
                "source_run_folder": task_manifest["source_run_folder"],
                "task_type": task["task_type"],
                "page_number": task["page_number"],
                "picture_number": task.get("picture_number", 0),
                "status": "success",
                "attempt": claim.attempt,
                "completed_epoch": completed_epoch,
                "output_folder": str(output_folder),
                "cluster": claim.cluster,
                "gpu_target": claim.gpu_target,
                "slurm_job_id": claim.slurm_job_id,
                "worker_id": claim.worker_id,
                **task_runtime,
            }
            return self._write_terminal(paths, terminal)
        finally:
            self._release_publication_lock(paths, lock_token)

    def complete_claim_failure(
        self,
        claim: TaskClaim,
        error: BaseException | str,
        task_runtime: dict[str, Any] | None = None,
        completed_epoch: int | None = None,
        retryable: bool = True,
    ) -> dict[str, Any]:
        """Record one failed attempt and requeue or terminalize the task."""

        completed_epoch = completed_epoch or epoch_now()
        task_runtime = task_runtime or {}
        paths = self.task_paths(claim.document_index, claim.task_id)
        task_manifest = self._read_task_manifest(paths)
        task = dict(task_manifest["task"])
        lock_token = f"fail-{claim.owner_token}"

        if not self._acquire_publication_lock(paths, lock_token, completed_epoch):
            raise RuntimeError(f"Could not acquire publication lock: {claim.task_id}")

        try:
            if not self._claim_owned(paths, claim.owner_token):
                raise RuntimeError(f"Claim ownership was lost: {claim.task_id}")

            output_folder = Path(str(task["output_folder"])).resolve()

            if self.result_is_successful(output_folder, task):
                claim_record = self._claim_record(paths) or {}
                self._archive_claim(
                    paths,
                    claim_record,
                    {
                        **claim_record,
                        "status": "success",
                        "outcome": "existing_success",
                        "completed_epoch": completed_epoch,
                        **task_runtime,
                    },
                )
                terminal = {
                    "schema_version": QUEUE_SCHEMA_VERSION,
                    "task_id": claim.task_id,
                    "document_index": task_manifest["document_index"],
                    "source_run_folder": task_manifest["source_run_folder"],
                    "task_type": task["task_type"],
                    "page_number": task["page_number"],
                    "picture_number": task.get("picture_number", 0),
                    "status": "success",
                    "attempt": claim.attempt,
                    "completed_epoch": completed_epoch,
                    "output_folder": str(output_folder),
                    "cluster": claim.cluster,
                    "gpu_target": claim.gpu_target,
                    "slurm_job_id": claim.slurm_job_id,
                    "worker_id": claim.worker_id,
                    **task_runtime,
                }
                return self._write_terminal(paths, terminal)

            error_text = str(error)
            error_type = (
                type(error).__name__
                if isinstance(error, BaseException)
                else "WorkerError"
            )
            claim_record = self._claim_record(paths) or {}
            attempt_record = {
                **claim_record,
                "status": "failed",
                "outcome": "failed_attempt",
                "completed_epoch": completed_epoch,
                "error_type": error_type,
                "error": error_text,
                **task_runtime,
                "retryable": retryable,
            }
            self._archive_claim(paths, claim_record, attempt_record)

            if retryable and claim.attempt < self.configuration.max_attempts:
                self._mark_task_pending(paths, str(task["task_type"]))
                return {
                    "status": "retry_pending",
                    "task_id": claim.task_id,
                    "attempt": claim.attempt,
                }

            failure = {
                "error_type": error_type,
                "error": error_text,
                "attempt": claim.attempt,
                "max_attempts": self.configuration.max_attempts,
                "failed_epoch": completed_epoch,
                **task_runtime,
                "retryable": retryable,
            }
            self._publish_failure_output(
                paths, task_manifest, failure, claim.owner_token
            )
            terminal = {
                "schema_version": QUEUE_SCHEMA_VERSION,
                "task_id": claim.task_id,
                "document_index": task_manifest["document_index"],
                "source_run_folder": task_manifest["source_run_folder"],
                "task_type": task["task_type"],
                "page_number": task["page_number"],
                "picture_number": task.get("picture_number", 0),
                "status": "failed",
                "attempt": claim.attempt,
                "completed_epoch": completed_epoch,
                "output_folder": str(output_folder),
                "cluster": claim.cluster,
                "gpu_target": claim.gpu_target,
                "slurm_job_id": claim.slurm_job_id,
                "worker_id": claim.worker_id,
                **failure,
            }
            return self._write_terminal(paths, terminal)
        finally:
            self._release_publication_lock(paths, lock_token)

    def _terminalize_without_claim(
        self,
        paths: TaskPaths,
        status: str,
        error: str,
        worker: dict[str, str],
        completed_epoch: int,
    ) -> dict[str, Any] | None:
        task_manifest = self._read_task_manifest(paths)
        task = dict(task_manifest["task"])
        output_folder = Path(str(task["output_folder"])).resolve()
        lock_token = f"terminal-{uuid.uuid4().hex}"

        if not self._acquire_publication_lock(
            paths, lock_token, completed_epoch
        ):
            # Another worker or a crashed holder owns the lock; a later poll finishes this task.
            return None

        try:
            if self.result_is_successful(output_folder, task):
                status = "success"
            else:
                self._publish_failure_output(
                    paths,
                    task_manifest,
                    {
                        "error_type": "QueueStateError",
                        "error": error,
                        "attempt": self.configuration.max_attempts,
                        "max_attempts": self.configuration.max_attempts,
                        "failed_epoch": completed_epoch,
                    },
                    lock_token,
                )

            terminal = {
                "schema_version": QUEUE_SCHEMA_VERSION,
                "task_id": paths.task_id,
                "document_index": task_manifest["document_index"],
                "source_run_folder": task_manifest["source_run_folder"],
                "task_type": task["task_type"],
                "page_number": task["page_number"],
                "picture_number": task.get("picture_number", 0),
                "status": status,
                "attempt": self.configuration.max_attempts,
                "completed_epoch": completed_epoch,
                "output_folder": str(output_folder),
                "error_type": "QueueStateError" if status == "failed" else None,
                "error": error if status == "failed" else None,
                **worker,
            }
            return self._write_terminal(paths, terminal)
        finally:
            self._release_publication_lock(paths, lock_token)

    def recover_expired_claims(
        self,
        recoverer: dict[str, str],
        now_epoch: int | None = None,
    ) -> int:
        """Archive expired claims and make retryable work pending again."""

        now_epoch = now_epoch or epoch_now()
        recovered = 0

        for claim_folder in list(self._iter_claim_folders()):
            task_id = claim_folder.name.removesuffix(".claim")

            try:
                paths = self._paths_from_batch_entry(claim_folder, task_id)
                task_manifest = self._read_task_manifest(paths)
                _, expired = self._claim_expiry(paths, now_epoch)
            except (FileNotFoundError, json.JSONDecodeError, ValueError):
                continue

            if not self._task_manifest_is_committed(task_manifest):
                continue

            if not expired:
                continue

            lock_token = f"recover-{uuid.uuid4().hex}"

            if not self._acquire_publication_lock(paths, lock_token, now_epoch):
                continue

            try:
                if paths.terminal_marker.exists():
                    continue

                _, still_expired = self._claim_expiry(paths, now_epoch)

                if not still_expired:
                    continue

                claim_record = self._claim_record(paths) or {
                    "task_id": task_id,
                    "attempt": self._next_attempt(paths),
                    "owner_token": f"unknown-{uuid.uuid4().hex}",
                    "claimed_epoch": int(paths.claim_folder.stat().st_mtime),
                }
                attempt = int(claim_record.get("attempt", 1) or 1)
                owner_token = str(
                    claim_record.get("owner_token") or uuid.uuid4().hex
                )
                task = dict(task_manifest["task"])
                output_folder = Path(str(task["output_folder"])).resolve()

                if self.result_is_successful(output_folder, task):
                    self._archive_claim(
                        paths,
                        claim_record,
                        {
                            **claim_record,
                            "status": "success",
                            "outcome": "stale_claim_existing_success",
                            "completed_epoch": now_epoch,
                            "recovered_by": recoverer,
                        },
                    )
                    self._write_terminal(
                        paths,
                        {
                            "schema_version": QUEUE_SCHEMA_VERSION,
                            "task_id": task_id,
                            "document_index": task_manifest["document_index"],
                            "source_run_folder": task_manifest[
                                "source_run_folder"
                            ],
                            "task_type": task["task_type"],
                            "page_number": task["page_number"],
                            "picture_number": task.get("picture_number", 0),
                            "status": "success",
                            "attempt": attempt,
                            "completed_epoch": now_epoch,
                            "output_folder": str(output_folder),
                            "cluster": claim_record.get("cluster", "unknown"),
                            "gpu_target": claim_record.get(
                                "gpu_target", "unknown"
                            ),
                            "slurm_job_id": claim_record.get(
                                "slurm_job_id", "unknown"
                            ),
                            "worker_id": claim_record.get(
                                "worker_id", "unknown"
                            ),
                            "recovered_stale_claim": True,
                        },
                    )
                    recovered += 1
                    continue

                self._archive_claim(
                    paths,
                    claim_record,
                    {
                        **claim_record,
                        "status": "failed",
                        "outcome": "stale_recovered",
                        "completed_epoch": now_epoch,
                        "error_type": "ExpiredClaim",
                        "error": "Claim lease expired before terminal publication",
                        "recovered_by": recoverer,
                    },
                )
                recovered += 1

                if attempt < self.configuration.max_attempts:
                    self._mark_task_pending(paths, str(task["task_type"]))
                else:
                    failure = {
                        "error_type": "ExpiredClaim",
                        "error": "Claim lease expired at maximum attempts",
                        "attempt": attempt,
                        "max_attempts": self.configuration.max_attempts,
                        "failed_epoch": now_epoch,
                        "recovered_stale_claim": True,
                    }
                    self._publish_failure_output(
                        paths, task_manifest, failure, owner_token
                    )
                    self._write_terminal(
                        paths,
                        {
                            "schema_version": QUEUE_SCHEMA_VERSION,
                            "task_id": task_id,
                            "document_index": task_manifest["document_index"],
                            "source_run_folder": task_manifest[
                                "source_run_folder"
                            ],
                            "task_type": task["task_type"],
                            "page_number": task["page_number"],
                            "picture_number": task.get("picture_number", 0),
                            "status": "failed",
                            "attempt": attempt,
                            "completed_epoch": now_epoch,
                            "output_folder": str(output_folder),
                            **recoverer,
                            **failure,
                        },
                    )
            finally:
                self._release_publication_lock(paths, lock_token)

        return recovered

    def fail_open_tasks(
        self,
        reason: str,
        task_types: set[str] | None = None,
    ) -> dict[str, Any]:
        """Terminalize matching nonterminal work after workers have stopped."""

        now_epoch = epoch_now()
        worker = {
            "cluster": "coordinator",
            "gpu_target": "none",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "coordinator"),
            "worker_id": "coordinator",
        }
        failed = 0
        self._materialize_committed_publications()

        for manifest_path in list(self._iter_task_manifests()):
            task_manifest = read_json_object(manifest_path)

            if not self._task_manifest_is_committed(task_manifest):
                continue

            task = dict(task_manifest["task"])

            if task_types is not None and task.get("task_type") not in task_types:
                continue

            paths = self.task_paths(
                int(task_manifest["document_index"]),
                str(task_manifest["task_id"]),
            )

            if paths.terminal_marker.exists():
                continue

            lock_token = f"abort-{uuid.uuid4().hex}"
            lock_check_epoch = now_epoch + self.configuration.lease_seconds + 1

            if not self._acquire_publication_lock(
                paths, lock_token, lock_check_epoch
            ):
                continue

            try:
                output_folder = Path(str(task["output_folder"])).resolve()

                claim_record = self._claim_record(paths)
                claim_attempt = int(
                    (claim_record or {}).get("attempt", 0) or 0
                )

                if self.result_is_successful(output_folder, task):
                    terminal_status = "success"

                    if claim_record:
                        self._archive_claim(
                            paths,
                            claim_record,
                            {
                                **claim_record,
                                "status": "success",
                                "outcome": "coordinator_found_success",
                                "completed_epoch": now_epoch,
                            },
                        )
                else:
                    terminal_status = "failed"

                    if claim_record:
                        self._archive_claim(
                            paths,
                            claim_record,
                            {
                                **claim_record,
                                "status": "failed",
                                "outcome": "coordinator_stopped",
                                "completed_epoch": now_epoch,
                                "error_type": "CoordinatorStop",
                                "error": reason,
                            },
                        )

                    failure = {
                        "error_type": "CoordinatorStop",
                        "error": reason,
                        "attempt": claim_attempt,
                        "max_attempts": self.configuration.max_attempts,
                        "failed_epoch": now_epoch,
                    }
                    self._publish_failure_output(
                        paths,
                        task_manifest,
                        failure,
                        lock_token,
                    )
                    failed += 1

                terminal = {
                    "schema_version": QUEUE_SCHEMA_VERSION,
                    "task_id": paths.task_id,
                    "document_index": task_manifest["document_index"],
                    "source_run_folder": task_manifest["source_run_folder"],
                    "task_type": task["task_type"],
                    "page_number": task["page_number"],
                    "picture_number": task.get("picture_number", 0),
                    "status": terminal_status,
                    "attempt": claim_attempt,
                    "completed_epoch": now_epoch,
                    "output_folder": str(output_folder),
                    **worker,
                }

                if terminal_status == "failed":
                    terminal.update({"error_type": "CoordinatorStop", "error": reason})

                self._write_terminal(paths, terminal)
            finally:
                self._release_publication_lock(paths, lock_token)

        status = self.status()
        status["new_terminal_failures"] = failed
        return status

    def status(self, now_epoch: int | None = None) -> dict[str, Any]:
        """Return a consistent-enough read-only snapshot of queue state."""

        now_epoch = now_epoch or epoch_now()
        task_ids = self._committed_task_ids()
        pending = [
            path
            for path in self._iter_pending_markers()
            if path.name.removesuffix(".pending") in task_ids
        ]
        claims = [
            path
            for path in self._iter_claim_folders()
            if path.name.removesuffix(".claim") in task_ids
        ]
        terminal_paths = list(self._iter_terminal_markers())
        terminals = []

        for path in terminal_paths:
            try:
                terminal = read_json_object(path)
            except (json.JSONDecodeError, ValueError):
                continue

            if str(terminal.get("task_id") or "") in task_ids:
                terminals.append(terminal)

        active_claims = 0
        expired_claims = 0
        active_claim_ids: set[str] = set()
        expired_claim_ids: set[str] = set()

        for claim_folder in claims:
            task_id = claim_folder.name.removesuffix(".claim")

            try:
                paths = self.paths_for_task_id(task_id)
                _, expired = self._claim_expiry(paths, now_epoch)
            except (FileNotFoundError, ValueError):
                expired = True

            if expired:
                expired_claims += 1
                expired_claim_ids.add(task_id)
            else:
                active_claims += 1
                active_claim_ids.add(task_id)

        terminal_ids = {
            str(record.get("task_id")) for record in terminals if record.get("task_id")
        }
        task_types_by_id: dict[str, str] = {}

        for manifest_path in self._iter_task_manifests():
            try:
                task_manifest = read_json_object(manifest_path)
            except (json.JSONDecodeError, OSError, ValueError):
                continue

            if not self._task_manifest_is_committed(task_manifest):
                continue

            task_id = str(task_manifest.get("task_id") or "")
            task_type = str(task_manifest.get("task", {}).get("task_type") or "")

            if task_id in task_ids and task_type:
                task_types_by_id[task_id] = task_type

        task_type_counts: dict[str, int] = {}
        terminal_task_type_counts: dict[str, int] = {}

        for task_id, task_type in task_types_by_id.items():
            task_type_counts[task_type] = task_type_counts.get(task_type, 0) + 1

            if task_id in terminal_ids:
                terminal_task_type_counts[task_type] = (
                    terminal_task_type_counts.get(task_type, 0) + 1
                )

        nonterminal_task_type_counts = {
            task_type: count - terminal_task_type_counts.get(task_type, 0)
            for task_type, count in task_type_counts.items()
            if count - terminal_task_type_counts.get(task_type, 0) > 0
        }
        pending_ids = {
            path.name.removesuffix(".pending") for path in pending
        }

        def counts_for_task_ids(selected_ids: set[str]) -> dict[str, int]:
            counts: Counter[str] = Counter()
            for task_id in selected_ids:
                task_type = task_types_by_id.get(task_id)
                if task_type:
                    counts[task_type] += 1
            return dict(counts)

        def counts_by_model(
            task_type_counts_for_state: dict[str, int],
        ) -> dict[str, int]:
            counts: Counter[str] = Counter()
            for task_type, count in task_type_counts_for_state.items():
                try:
                    model_kind = model_kind_for_task_type(task_type)
                except ValueError:
                    continue
                counts[model_kind] += count
            return dict(counts)

        pending_task_type_counts = counts_for_task_ids(pending_ids)
        active_claim_task_type_counts = counts_for_task_ids(active_claim_ids)
        expired_claim_task_type_counts = counts_for_task_ids(expired_claim_ids)
        ready_batches_by_model: dict[str, int] = {}
        retired_batches_by_model: dict[str, int] = {}
        if self._uses_partitioned_ready_index():
            for model_kind in MODEL_KINDS:
                ready_batches_by_model[model_kind] = sum(
                    1
                    for _ in (
                        self.root / "ready-batches" / model_kind
                    ).glob("batch-*.ready")
                )
                retired_batches_by_model[model_kind] = sum(
                    1
                    for _ in (
                        self.root / "retired-batches" / model_kind
                    ).glob("batch-*.json")
                )
        production_complete = self.production_complete_path.is_file()
        complete = bool(
            production_complete
            and task_ids == terminal_ids
            and not pending
            and not claims
        )
        return {
            "schema_version": QUEUE_SCHEMA_VERSION,
            "observed_epoch": now_epoch,
            "production_complete": production_complete,
            "stop_requested": self.stop_path.is_file(),
            "task_count": len(task_ids),
            "pending_tasks": len(pending),
            "active_claims": active_claims,
            "expired_claims": expired_claims,
            "terminal_tasks": len(terminal_ids),
            "successful_tasks": sum(
                item.get("status") == "success" for item in terminals
            ),
            "failed_tasks": sum(
                item.get("status") == "failed" for item in terminals
            ),
            "task_type_counts": task_type_counts,
            "task_count_by_model": counts_by_model(task_type_counts),
            "pending_task_type_counts": pending_task_type_counts,
            "active_claim_task_type_counts": active_claim_task_type_counts,
            "expired_claim_task_type_counts": expired_claim_task_type_counts,
            "terminal_task_type_counts": terminal_task_type_counts,
            "nonterminal_task_type_counts": nonterminal_task_type_counts,
            "pending_tasks_by_model": counts_by_model(
                pending_task_type_counts
            ),
            "active_claims_by_model": counts_by_model(
                active_claim_task_type_counts
            ),
            "nonterminal_tasks_by_model": counts_by_model(
                nonterminal_task_type_counts
            ),
            "ready_batches_by_model": ready_batches_by_model,
            "retired_batches_by_model": retired_batches_by_model,
            "complete": complete,
        }

    def document_status(self, document_index: int) -> dict[str, Any]:
        """Return authoritative readiness inputs for one committed document."""

        try:
            committed = self._read_committed_document_publication(
                document_index
            )
        except PublicationConsistencyError:
            # Page publication replaces the document record before it updates
            # the producer commit. A reader can briefly observe one version of
            # each file even though both writes are individually atomic.
            with self._locked_document_publication(document_index):
                committed = self._read_committed_document_publication(
                    document_index
                )

        if committed is None:
            return {
                "document_index": document_index,
                "publication_committed": False,
                "gpu_terminal": False,
            }

        producer, publication = committed
        terminals: list[dict[str, Any]] = []
        task_manifests = {
            str(manifest["task_id"]): manifest
            for manifest in publication["task_manifests"]
        }

        for task_id in producer["task_ids"]:
            manifest = task_manifests[task_id]
            paths = self.task_paths(
                int(manifest["document_index"]), task_id
            )

            try:
                terminal = read_json_object(paths.terminal_marker)
            except (FileNotFoundError, OSError, json.JSONDecodeError):
                continue

            if terminal.get("task_id") == task_id and terminal.get("status") in {
                "success",
                "failed",
            }:
                terminals.append(terminal)

        task_count = int(producer["task_count"])
        successful = sum(item.get("status") == "success" for item in terminals)
        failed = sum(item.get("status") == "failed" for item in terminals)
        terminal_epochs = [
            int(item["completed_epoch"])
            for item in terminals
            if item.get("completed_epoch") not in (None, "")
        ]
        return {
            "document_index": document_index,
            "publication_committed": True,
            "producer_closed": (
                producer.get("publication_state") == "committed"
            ),
            "producer_closed_epoch": producer.get("closed_epoch"),
            "publication_epoch": producer.get("published_epoch"),
            "run_folder": producer["run_folder"],
            "run_name": producer.get("run_name"),
            "source_pdf": producer.get("source_pdf"),
            "producer": producer.get("producer", {}),
            "expected_gpu_tasks": task_count,
            "successful_gpu_tasks": successful,
            "terminally_failed_gpu_tasks": failed,
            "terminal_gpu_tasks": len(terminals),
            "gpu_terminal": len(terminals) == task_count,
            "gpu_terminal_epoch": (
                max(terminal_epochs)
                if terminal_epochs
                else producer.get("published_epoch") if task_count == 0 else None
            ),
        }

    def write_worker_record(
        self,
        worker_id: str,
        record: dict[str, Any],
    ) -> Path:
        """Atomically update one worker lifecycle record."""

        if not SAFE_IDENTIFIER.fullmatch(worker_id):
            raise ValueError(f"Unsafe worker ID: {worker_id}")

        path = self.root / "workers" / f"{worker_id}.json"
        write_json_atomically(path, record)
        return path


class LeaseHeartbeat:
    """Refresh one lease while model loading or inference is active."""

    def __init__(self, queue: GpuTaskQueue, claim: TaskClaim) -> None:
        self.queue = queue
        self.claim = claim
        self.interval = max(1, min(60, queue.configuration.lease_seconds // 3))
        self.retry_interval = max(1, min(5, self.interval))
        self.confirmed_lease_expires_epoch = claim.lease_expires_epoch
        self.consecutive_refresh_failures = 0
        self.last_refresh_error: str | None = None
        self.stop_event = threading.Event()
        self.lost_claim = threading.Event()
        self.thread = threading.Thread(
            target=self._run,
            name=f"lease-{claim.task_id}",
            daemon=True,
        )

    def _refresh_once(self, now_epoch: int | None = None) -> bool:
        """Refresh once, retaining ownership through transient read errors."""

        now_epoch = now_epoch or epoch_now()

        try:
            refreshed = self.queue.refresh_lease(self.claim, now_epoch)
        except OSError as error:
            self.consecutive_refresh_failures += 1
            self.last_refresh_error = f"{type(error).__name__}: {error}"

            # The last confirmed lease remains authoritative until it expires.
            # Retry sooner instead of abandoning healthy long-running inference
            # after one metadata-server error.
            if now_epoch >= self.confirmed_lease_expires_epoch:
                self.lost_claim.set()
            return False
        except Exception as error:
            self.last_refresh_error = f"{type(error).__name__}: {error}"
            self.lost_claim.set()
            return False

        if not refreshed:
            self.last_refresh_error = "Claim ownership no longer matches"
            self.lost_claim.set()
            return False

        self.confirmed_lease_expires_epoch = (
            now_epoch + self.queue.configuration.lease_seconds
        )
        self.consecutive_refresh_failures = 0
        self.last_refresh_error = None
        return True

    def _run(self) -> None:
        wait_seconds = self.interval

        while not self.stop_event.wait(wait_seconds):
            now_epoch = epoch_now()
            refreshed = self._refresh_once(now_epoch)

            if self.lost_claim.is_set():
                return

            if refreshed:
                wait_seconds = self.interval
                continue

            remaining = max(1, self.confirmed_lease_expires_epoch - now_epoch)
            wait_seconds = min(self.retry_interval, remaining)

    def __enter__(self) -> "LeaseHeartbeat":
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop_event.set()
        self.thread.join(timeout=max(2, self.interval + 1))


def allowed_task_types_for_model(model_kind: str) -> set[str]:
    """Return the task types exclusively owned by one vision model."""

    if model_kind == "chandra":
        return {"chandra_ocr", "chandra_table_recovery"}
    if model_kind == "granite":
        return {"chart", "photograph", "map"}
    raise ValueError(f"Unsupported model kind: {model_kind}")


def validate_worker_concurrency(args: argparse.Namespace) -> None:
    """Reject unsafe caller layouts before a worker begins processing."""

    if not 1 <= args.client_concurrency <= 32:
        raise ValueError("client_concurrency must be from 1 to 32")
    if not 0 <= args.caller_index < args.client_concurrency:
        raise ValueError("caller_index must identify one configured caller")
    if args.client_concurrency > 1 and not args.model_endpoint:
        raise ValueError(
            "Concurrent callers require an isolated model service endpoint"
        )


def worker_process(args: argparse.Namespace) -> int:
    """Run one queue caller until its assigned model work is done."""

    queue = GpuTaskQueue.open(args.queue_root)
    pipeline = load_pipeline_module()
    allocated_epoch = epoch_now()
    client_concurrency = int(getattr(args, "client_concurrency", 1))
    caller_index = int(getattr(args, "caller_index", 0))
    worker_record: dict[str, Any] = {
        "schema_version": QUEUE_SCHEMA_VERSION,
        "worker_id": args.worker_id,
        "cluster": args.cluster,
        "gpu_target": args.gpu_target,
        "slurm_job_id": args.slurm_job_id,
        "slurm_array_task_id": args.slurm_array_task_id,
        "allocated_epoch": allocated_epoch,
        "model_id": args.model_id,
        "model_kind": getattr(args, "model_kind", "granite"),
        "client_concurrency": client_concurrency,
        "caller_index": caller_index,
        "model_load_seconds": None,
        "first_claim_epoch": None,
        "last_task_epoch": None,
        "claims": 0,
        "task_successes": 0,
        "task_failures": 0,
        "retryable_failures": 0,
        "recovered_stale_claims": 0,
        "status": "running",
    }
    queue.write_worker_record(args.worker_id, worker_record)
    stop_requested = threading.Event()

    def handle_signal(signum: int, _frame: object) -> None:
        worker_record["received_signal"] = signum
        stop_requested.set()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    runtime: dict[str, Any]
    model_kind = getattr(args, "model_kind", "granite")
    model_endpoint = getattr(args, "model_endpoint", None)
    document_detection_cache: dict[Path, dict[str, Any]] = {}
    empty_since: int | None = None
    exit_reason = "unknown"
    worker_identity = {
        "cluster": args.cluster,
        "gpu_target": args.gpu_target,
        "slurm_job_id": args.slurm_job_id,
        "worker_id": args.worker_id,
        "service_identity": getattr(args, "service_identity", None),
        "model_revision": getattr(args, "model_revision", None),
        "gpu_uuid": getattr(args, "gpu_uuid", None),
        "service_generation": getattr(args, "service_generation", None),
        "service_layout": getattr(args, "service_layout", None),
        "client_concurrency": client_concurrency,
        "caller_index": caller_index,
    }

    try:
        if stop_requested.is_set() or queue.stop_path.is_file():
            exit_reason = "stop_requested"
            return 0

        if epoch_now() >= args.worker_deadline_epoch:
            exit_reason = "worker_deadline"
            return 0

        model_load_started = time.perf_counter()

        try:
            if model_kind == "granite" and not model_endpoint:
                runtime = pipeline.load_granite_model(args.model_id)
            else:
                runtime = {
                    "model_load_seconds": 0.0,
                    "model_path": args.model_id,
                    "gpu": "persistent_vllm_service",
                }
        except Exception as error:
            worker_record["model_load_seconds"] = round(
                time.perf_counter() - model_load_started, 4
            )
            worker_record["initialization_error"] = {
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(limit=8),
            }
            exit_reason = "model_initialization_failed"
            return 1

        worker_record["model_load_seconds"] = round(
            float(runtime["model_load_seconds"]), 4
        )
        worker_record["model_loaded_epoch"] = epoch_now()
        queue.write_worker_record(args.worker_id, worker_record)

        while True:
            now_epoch = epoch_now()

            if stop_requested.is_set() or queue.stop_path.is_file():
                exit_reason = "stop_requested"
                break

            if now_epoch >= args.worker_deadline_epoch:
                exit_reason = "worker_deadline"
                break

            if worker_record["claims"] >= args.max_tasks:
                exit_reason = "max_tasks"
                break

            recovered = queue.recover_expired_claims(
                worker_identity,
                now_epoch,
            )
            worker_record["recovered_stale_claims"] += recovered
            claim = queue.claim_next_task(
                args.cluster,
                args.gpu_target,
                args.slurm_job_id,
                args.worker_id,
                now_epoch,
                recover_before_claim=False,
                allowed_task_types=allowed_task_types_for_model(model_kind),
                model_kind=model_kind,
                model_id=args.model_id,
            )

            if claim is None:
                if queue.reconcile_orphaned_tasks(
                    worker_identity, now_epoch
                ):
                    continue

                status = queue.status(now_epoch)

                if status["complete"]:
                    if empty_since is None:
                        empty_since = now_epoch

                    if now_epoch - empty_since >= args.idle_seconds:
                        exit_reason = "queue_complete"
                        break
                else:
                    empty_since = None

                time.sleep(min(args.idle_seconds, 10))
                continue

            empty_since = None
            worker_record["claims"] += 1
            worker_record["first_claim_epoch"] = (
                worker_record["first_claim_epoch"] or claim.claimed_epoch
            )
            queue.write_worker_record(args.worker_id, worker_record)
            task_manifest = queue.claim_task_manifest(claim)
            task = dict(task_manifest["task"])
            output_folder = Path(str(task["output_folder"])).resolve()
            temporary_output = output_folder.parent / (
                f".{output_folder.name}.queue-{claim.owner_token}.partial"
            )
            attempt_started = time.perf_counter()
            task_runtime: dict[str, Any] = {
                "claim_wait_seconds": max(0, epoch_now() - claim.claimed_epoch),
                "queue_wait_seconds": max(
                    0,
                    claim.claimed_epoch
                    - int(task_manifest.get("published_epoch", claim.claimed_epoch)),
                ),
                "task_type": str(task.get("task_type") or "unknown"),
                "model_kind": model_kind,
                "model_id": args.model_id,
                "gpu_target": args.gpu_target,
                "service_identity": getattr(args, "service_identity", None),
                "model_revision": getattr(args, "model_revision", None),
                "gpu_uuid": getattr(args, "gpu_uuid", None),
                "service_generation": getattr(args, "service_generation", None),
                "service_layout": getattr(args, "service_layout", None),
                "client_concurrency": client_concurrency,
                "caller_index": caller_index,
                "request_started_epoch": time.time(),
            }

            try:
                with LeaseHeartbeat(queue, claim) as heartbeat:
                    task_runtime.update(
                        {
                            "model_snapshot": runtime["model_path"],
                            "gpu": runtime["gpu"],
                        }
                    )

                    source_run = Path(
                        str(task["source_run_folder"])
                    ).resolve(strict=True)
                    if model_kind == "chandra" and task.get("task_type") in {
                        "chandra_ocr", "chandra_table_recovery"
                    }:
                        if not model_endpoint:
                            raise ValueError(
                                "Chandra queue workers require --model-endpoint"
                            )
                        worker_path = Path(pipeline.__file__).with_name(
                            "chandra_worker.py"
                        )
                        worker_spec = importlib.util.spec_from_file_location(
                            "final_chandra_worker", worker_path
                        )
                        if worker_spec is None or worker_spec.loader is None:
                            raise ImportError(
                                f"Cannot load Chandra worker: {worker_path}"
                            )
                        chandra = importlib.util.module_from_spec(worker_spec)
                        worker_spec.loader.exec_module(chandra)
                        metadata = chandra.process_task(
                            task,
                            {source_run},
                            endpoint=model_endpoint,
                            model_id=args.model_id,
                            request_id_prefix=claim.task_id,
                            # Queue claims own retries. One request per claim
                            # keeps the document-wide ceiling at three.
                            max_attempts=1,
                        )
                        if metadata.get("status") != "success":
                            attempts = metadata.get("attempts") or []
                            task_runtime["model_requests"] = attempts
                            raise chandra_failure_from_metadata(metadata)
                        temporary_output.mkdir(mode=0o700)
                        pipeline.write_json(
                            temporary_output / "result.json", metadata
                        )
                        pipeline.write_text_secure(
                            temporary_output / "raw.html",
                            str(metadata.get("raw_html") or ""),
                        )
                        if task.get("task_type") == "chandra_table_recovery":
                            pipeline.write_text_secure(
                                temporary_output / "table.html",
                                str(metadata.get("table_html") or ""),
                            )
                        else:
                            pipeline.write_text_secure(
                                temporary_output / "page.md",
                                str(metadata.get("parsed_markdown") or ""),
                            )
                    else:
                        if model_kind != "granite":
                            raise ValueError(
                                "Active picture tasks require a Granite service"
                            )
                        validated = pipeline.validate_granite_task(
                            task, {source_run}
                        )
                        worker_task = dict(validated)
                        worker_task["output_folder"] = str(temporary_output)
                        detection = document_detection_cache.get(source_run)

                        if detection is None:
                            markdown = (
                                pipeline.read_optional_text(
                                    source_run / "document.md"
                                )
                                or ""
                            )
                            detection = pipeline.detect_english_french_language(
                                markdown
                            )
                            document_detection_cache[source_run] = detection

                        if model_endpoint:
                            try:
                                metadata = pipeline.process_granite_endpoint_task(
                                    worker_task,
                                    source_run / "picture_tasks.jsonl",
                                    args.output_language,
                                    detection,
                                    model_endpoint,
                                    args.model_id,
                                    temporary_output,
                                    request_id_prefix=claim.task_id,
                                )
                            except ValueError as error:
                                # The task was validated before inference. A value
                                # error here describes a stochastic model response,
                                # so let another queue attempt request it again.
                                retryable_error = TaskProcessingError(
                                    str(error), retryable=True
                                )
                                raw_summaries = [
                                    raw_path.read_text(encoding="utf-8")
                                    for raw_path in sorted(
                                        temporary_output.glob(
                                            "raw_summary_attempt_*.txt"
                                        )
                                    )
                                ]
                                setattr(
                                    retryable_error,
                                    "raw_summary_attempts",
                                    raw_summaries,
                                )
                                raise retryable_error from error
                            task_runtime["model_requests"] = metadata.get(
                                "model_requests", []
                            )
                        else:
                            metadata = pipeline.process_granite_picture_task(
                                worker_task,
                                source_run / "picture_tasks.jsonl",
                                args.output_language,
                                detection,
                                runtime["model"],
                                runtime["processor"],
                                runtime["torch_module"],
                                runtime["image_module"],
                                args.model_id,
                                runtime["model_path"],
                                0.0,
                            )

                        if metadata.get("status") != "success":
                            error = TaskProcessingError(
                                "Granite output was not publishable: "
                                f"{metadata.get('status') or 'unknown'}",
                                retryable=metadata.get("status") == "language_mismatch",
                            )
                            setattr(
                                error,
                                "model_requests",
                                metadata.get("model_requests") or [],
                            )
                            raw_summaries = []
                            for raw_path in sorted(
                                temporary_output.glob("raw_summary_attempt_*.txt")
                            ):
                                raw_summaries.append(
                                    raw_path.read_text(encoding="utf-8")
                                )
                            setattr(error, "raw_summary_attempts", raw_summaries)
                            raise error

                    if heartbeat.lost_claim.is_set():
                        raise RuntimeError("Claim lease was lost during inference")

                    metadata.update(
                        {
                            "queue_task_id": claim.task_id,
                            "source_run_folder": str(source_run),
                            "source_pdf": task_manifest.get("source_pdf"),
                            "docling_picture_provenance": task_manifest.get(
                                "docling_picture_provenance", {}
                            ),
                            "task_type": task["task_type"],
                            "cluster": args.cluster,
                            "gpu_target": args.gpu_target,
                            "slurm_job_id": args.slurm_job_id,
                            "slurm_array_task_id": args.slurm_array_task_id,
                            "worker_id": args.worker_id,
                            "model_kind": model_kind,
                            "model_id": args.model_id,
                            "service_identity": getattr(
                                args, "service_identity", None
                            ),
                            "model_revision": getattr(
                                args, "model_revision", None
                            ),
                            "gpu_uuid": getattr(args, "gpu_uuid", None),
                            "service_generation": getattr(
                                args, "service_generation", None
                            ),
                            "service_layout": getattr(
                                args, "service_layout", None
                            ),
                            "attempt": claim.attempt,
                            "claimed_epoch": claim.claimed_epoch,
                            "completed_epoch": epoch_now(),
                            "worker_model_load_seconds": worker_record[
                                "model_load_seconds"
                            ],
                        }
                    )
                    output_writing_started = time.perf_counter()
                    if task.get("task_type") in {"chart", "photograph", "map"}:
                        pipeline.write_json(
                            temporary_output / "granite_metadata.json", metadata
                        )
                    else:
                        pipeline.write_json(
                            temporary_output / "result.json", metadata
                        )
                    task_runtime["output_writing_seconds"] = round(
                        time.perf_counter() - output_writing_started
                        + float(metadata.get("output_writing_seconds", 0.0) or 0.0),
                        4,
                    )
                    task_runtime.update(
                        {
                            "inference_seconds": float(
                                metadata.get("inference_seconds", 0.0) or 0.0
                            ),
                            "gpu": metadata.get("gpu"),
                            "model_requests": metadata.get("model_requests")
                            or metadata.get("attempts")
                            or [],
                            "image_provenance": metadata.get(
                                "image_provenance"
                            ) or next((
                                request.get("image_provenance")
                                for request in metadata.get("model_requests", [])
                                if request.get("image_provenance")
                            ), None),
                            "preprocessing_seconds": float(
                                metadata.get("preprocessing_seconds", 0.0)
                                or sum(
                                    float(request.get("preprocessing_seconds", 0.0) or 0.0)
                                    for request in metadata.get("model_requests", [])
                                )
                            ),
                            "validation_seconds": float(
                                metadata.get("validation_seconds", 0.0) or 0.0
                            ),
                        }
                    )
                    append_service_request_log(
                        claim.task_id,
                        claim.attempt,
                        model_kind,
                        list(task_runtime.get("model_requests") or []),
                    )
                    task_runtime["request_ended_epoch"] = time.time()
                    task_runtime["attempt_runtime_seconds"] = round(
                        time.perf_counter() - attempt_started, 4
                    )
                    if not queue.result_is_successful(temporary_output, task):
                        raise TaskProcessingError(
                            "Vision model result files failed validation",
                            retryable=True,
                        )
                    terminal = queue.complete_claim_success(
                        claim, temporary_output, task_runtime
                    )
                    worker_record["task_successes"] += 1
                    worker_record["last_task_epoch"] = terminal[
                        "completed_epoch"
                    ]
            except Exception as error:
                task_runtime["request_ended_epoch"] = time.time()
                task_runtime["attempt_runtime_seconds"] = round(
                    time.perf_counter() - attempt_started, 4
                )
                failure_requests = getattr(error, "model_requests", None)
                if failure_requests:
                    task_runtime["model_requests"] = failure_requests
                    task_runtime["image_provenance"] = next((
                        request.get("image_provenance")
                        for request in failure_requests
                        if request.get("image_provenance")
                    ), None)
                    task_runtime["preprocessing_seconds"] = sum(
                        float(request.get("preprocessing_seconds", 0.0) or 0.0)
                        for request in failure_requests
                    )
                    task_runtime["inference_seconds"] = sum(
                        float(request.get("inference_seconds", 0.0) or 0.0)
                        for request in failure_requests
                    )
                append_service_request_log(
                    claim.task_id,
                    claim.attempt,
                    model_kind,
                    list(task_runtime.get("model_requests") or []),
                )
                task_telemetry = getattr(error, "task_telemetry", None)
                if task_telemetry:
                    task_runtime.update(task_telemetry)
                raw_summary_attempts = getattr(error, "raw_summary_attempts", None)
                if raw_summary_attempts:
                    task_runtime["raw_summary_attempts"] = raw_summary_attempts

                try:
                    outcome = queue.complete_claim_failure(
                        claim,
                        error,
                        task_runtime,
                        retryable=failure_is_retryable(error),
                    )

                    if temporary_output.is_dir():
                        shutil.rmtree(temporary_output)

                    if outcome.get("status") == "retry_pending":
                        worker_record["retryable_failures"] += 1
                    else:
                        worker_record["task_failures"] += 1
                except Exception as completion_error:
                    worker_record["task_failures"] += 1
                    worker_record["last_completion_error"] = {
                        "error_type": type(completion_error).__name__,
                        "error": str(completion_error),
                    }

                worker_record["last_error"] = {
                    "task_id": claim.task_id,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(limit=8),
                }
                worker_record["last_task_epoch"] = epoch_now()

            queue.write_worker_record(args.worker_id, worker_record)
    finally:
        ended_epoch = epoch_now()
        worker_record.update(
            {
                "status": (
                    "failed"
                    if exit_reason in ("unknown", "model_initialization_failed")
                    else "stopped"
                ),
                "exit_reason": exit_reason,
                "ended_epoch": ended_epoch,
                "allocation_lifetime_seconds": max(
                    0, ended_epoch - allocated_epoch
                ),
            }
        )
        queue.write_worker_record(args.worker_id, worker_record)

    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the queue management command-line interface."""

    parser = argparse.ArgumentParser(
        description="Manage a lease-protected shared Granite task queue."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    initialize = subparsers.add_parser("initialize")
    initialize.add_argument("--queue-root", type=Path, required=True)
    initialize.add_argument("--experiment-root", type=Path, required=True)
    initialize.add_argument("--trusted-output-root", type=Path, required=True)
    initialize.add_argument("--run-prefix", required=True)
    initialize.add_argument("--expected-producers", type=int, required=True)
    initialize.add_argument("--max-attempts", type=int, required=True)
    initialize.add_argument("--lease-seconds", type=int, required=True)
    initialize.add_argument(
        "--batch-documents", type=int, default=DEFAULT_BATCH_DOCUMENTS
    )

    publish = subparsers.add_parser("publish-document")
    publish.add_argument("--queue-root", type=Path, required=True)
    publish.add_argument("--document-index", type=int, required=True)
    publish.add_argument("--run-folder", type=Path, required=True)
    publish.add_argument("--run-folder-list", type=Path, required=True)
    publish.add_argument("--cluster", required=True)
    publish.add_argument("--slurm-job-id", required=True)
    publish.add_argument("--worker-id", required=True)

    publish_page = subparsers.add_parser("publish-page")
    publish_page.add_argument("--queue-root", type=Path, required=True)
    publish_page.add_argument("--document-index", type=int, required=True)
    publish_page.add_argument("--page-number", type=int, required=True)
    publish_page.add_argument("--page-folder", type=Path, required=True)
    publish_page.add_argument("--run-folder", type=Path, required=True)
    publish_page.add_argument("--run-folder-list", type=Path, required=True)
    publish_page.add_argument("--source-pdf", required=True)
    publish_page.add_argument("--source-sha256", required=True)
    publish_page.add_argument("--cluster", required=True)
    publish_page.add_argument("--slurm-job-id", required=True)
    publish_page.add_argument("--worker-id", required=True)

    close_producer = subparsers.add_parser("close-producer")
    close_producer.add_argument("--queue-root", type=Path, required=True)
    close_producer.add_argument("--document-index", type=int, required=True)
    close_producer.add_argument("--page-count", type=int, required=True)

    producer_failure = subparsers.add_parser("producer-failed")
    producer_failure.add_argument("--queue-root", type=Path, required=True)
    producer_failure.add_argument("--document-index", type=int, required=True)
    producer_failure.add_argument("--run-folder", type=Path)
    producer_failure.add_argument("--error", required=True)
    producer_failure.add_argument("--cluster", required=True)
    producer_failure.add_argument("--slurm-job-id", required=True)
    producer_failure.add_argument("--worker-id", required=True)

    production_complete = subparsers.add_parser("production-complete")
    production_complete.add_argument("--queue-root", type=Path, required=True)
    production_complete.add_argument(
        "--missing-reason", default="missing_producer_status"
    )

    status = subparsers.add_parser("status")
    status.add_argument("--queue-root", type=Path, required=True)
    status.add_argument("--complete-only", action="store_true")
    status.add_argument("--summary-line", action="store_true")
    status.add_argument(
        "--nonterminal-task-type",
        choices=(
            "chart", "photograph", "chandra_ocr",
            "chandra_table_recovery",
        ),
    )

    stop = subparsers.add_parser("stop")
    stop.add_argument("--queue-root", type=Path, required=True)
    stop.add_argument("--reason", required=True)

    fail_open = subparsers.add_parser("fail-open-tasks")
    fail_open.add_argument("--queue-root", type=Path, required=True)
    fail_open.add_argument("--reason", required=True)
    fail_open.add_argument(
        "--task-type",
        action="append",
        choices=(
            "chart", "photograph", "chandra_ocr",
            "chandra_table_recovery",
        ),
    )

    worker = subparsers.add_parser("worker")
    worker.add_argument("--queue-root", type=Path, required=True)
    worker.add_argument("--cluster", required=True)
    worker.add_argument("--gpu-target", choices=("v100", "a100"), required=True)
    worker.add_argument("--slurm-job-id", required=True)
    worker.add_argument("--slurm-array-task-id", required=True)
    worker.add_argument("--worker-id", required=True)
    worker.add_argument("--max-tasks", type=int, required=True)
    worker.add_argument("--idle-seconds", type=int, required=True)
    worker.add_argument("--worker-deadline-epoch", type=int, required=True)
    worker.add_argument("--model-id", default="ibm-granite/granite-vision-4.1-4b")
    worker.add_argument(
        "--model-kind", choices=("granite", "chandra"), default="granite"
    )
    worker.add_argument("--model-endpoint")
    worker.add_argument("--service-identity")
    worker.add_argument("--model-revision")
    worker.add_argument("--gpu-uuid")
    worker.add_argument("--service-generation", type=int)
    worker.add_argument("--service-layout")
    worker.add_argument("--client-concurrency", type=int, default=1)
    worker.add_argument("--caller-index", type=int, default=0)
    worker.add_argument(
        "--output-language", choices=("auto", "en", "fr"), default="auto"
    )
    return parser


def main() -> None:
    """Dispatch one queue management command."""

    args = build_parser().parse_args()

    if args.command == "initialize":
        queue = GpuTaskQueue.initialize(
            args.queue_root,
            args.experiment_root,
            args.trusted_output_root,
            args.run_prefix,
            args.expected_producers,
            args.max_attempts,
            args.lease_seconds,
            args.batch_documents,
        )
        print(json.dumps(queue.status(), ensure_ascii=False, indent=2))
        return

    queue = GpuTaskQueue.open(args.queue_root)

    if args.command == "publish-page":
        page_folder = args.page_folder.expanduser().resolve(strict=True)
        run_folder = args.run_folder.expanduser().resolve(strict=True)
        tasks = [
            *read_jsonl_objects(page_folder / "picture_tasks.jsonl"),
            *read_jsonl_objects(page_folder / "chandra_tasks.jsonl"),
        ]
        tasks = rewrite_tree_paths(tasks, page_folder, run_folder)
        routing_manifest = rewrite_tree_paths(
            read_json_object(page_folder / "routing_manifest.json"),
            page_folder,
            run_folder,
        )
        picture_provenance = {
            (
                int(page["page_number"]),
                int(picture.get("page_picture_number", 0)),
            ): picture
            for page in routing_manifest.get("pages", [])
            for picture in page.get("pictures", [])
        }
        result = queue.publish_page(
            args.document_index,
            run_folder,
            args.run_folder_list,
            args.page_number,
            tasks,
            args.source_pdf,
            args.source_sha256,
            {
                "cluster": args.cluster,
                "slurm_job_id": args.slurm_job_id,
                "worker_id": args.worker_id,
            },
            picture_provenance,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "close-producer":
        result = queue.close_producer(args.document_index, args.page_count)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "publish-document":
        producer = {
            "cluster": args.cluster,
            "slurm_job_id": args.slurm_job_id,
            "worker_id": args.worker_id,
        }

        try:
            result = queue.publish_document(
                args.document_index,
                args.run_folder,
                args.run_folder_list,
                producer,
            )
        except Exception as error:
            queue.record_producer_failure(
                args.document_index,
                args.run_folder,
                f"{type(error).__name__}: {error}",
                producer,
            )
            raise

        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "producer-failed":
        result = queue.record_producer_failure(
            args.document_index,
            args.run_folder,
            args.error,
            {
                "cluster": args.cluster,
                "slurm_job_id": args.slurm_job_id,
                "worker_id": args.worker_id,
            },
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "production-complete":
        result = queue.mark_production_complete(args.missing_reason)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "status":
        result = queue.status()

        if args.summary_line:
            print(
                "tasks={task_count} pending={pending_tasks} "
                "active={active_claims} expired={expired_claims} "
                "terminal={terminal_tasks} success={successful_tasks} "
                "failed={failed_tasks} production_complete={production_complete}"
                .format(**result)
            )
        elif not args.complete_only:
            print(json.dumps(result, ensure_ascii=False, indent=2))

        if args.complete_only and not result["complete"]:
            raise SystemExit(3)
        if args.nonterminal_task_type and not result[
            "nonterminal_task_type_counts"
        ].get(args.nonterminal_task_type, 0):
            raise SystemExit(3)
    elif args.command == "stop":
        print(json.dumps(queue.request_stop(args.reason), indent=2))
    elif args.command == "fail-open-tasks":
        print(
            json.dumps(
                queue.fail_open_tasks(
                    args.reason,
                    set(args.task_type) if args.task_type else None,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "worker":
        for name in ("max_tasks", "idle_seconds"):
            if getattr(args, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        validate_worker_concurrency(args)

        raise SystemExit(worker_process(args))


if __name__ == "__main__":
    main()
