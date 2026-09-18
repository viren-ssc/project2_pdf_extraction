#!/usr/bin/env python3
"""Manage document-specific readiness and lease-protected finalization work."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gpu_task_queue import GpuTaskQueue


QUEUE_SCHEMA_VERSION = "1.1-finalization-heartbeats"


def epoch_now() -> int:
    """Return an integer timestamp suitable for filesystem queue records."""

    return int(time.time())


def read_json_object(path: Path) -> dict[str, Any]:
    """Read one JSON object and reject other JSON value types."""

    value = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")

    return value


def write_json_atomically(path: Path, value: dict[str, Any]) -> None:
    """Write JSON through a same-directory rename."""

    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def create_marker_directory(path: Path) -> bool:
    """Atomically create a directory marker and report ownership."""

    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        return False

    return True


@dataclass(frozen=True)
class QueueConfiguration:
    """Immutable finalization queue configuration."""

    gpu_queue_root: Path
    run_folder_list: Path
    expected_documents: int
    batch_documents: int
    lease_seconds: int
    max_attempts: int
    submission_lease_seconds: int


@dataclass(frozen=True)
class DocumentPaths:
    """Filesystem paths for one stable document index."""

    batch_root: Path
    task_folder: Path
    task_record: Path
    pending_marker: Path
    claim_folder: Path
    claim_record: Path
    terminal_record: Path
    submission_claim: Path
    attempts_folder: Path
    filesystem_lock: Path


class FinalizationQueue:
    """Sharded queue that makes finalization independent per document."""

    def __init__(self, root: Path, configuration: QueueConfiguration) -> None:
        self.root = root.resolve()
        self.configuration = configuration
        self.gpu_queue = GpuTaskQueue.open(configuration.gpu_queue_root)

    @classmethod
    def initialize(
        cls,
        root: Path,
        gpu_queue_root: Path,
        run_folder_list: Path,
        expected_documents: int,
        batch_documents: int,
        lease_seconds: int,
        max_attempts: int,
        submission_lease_seconds: int,
    ) -> "FinalizationQueue":
        """Create a new queue and its immutable metadata."""

        root = root.expanduser().resolve()

        if root.exists():
            raise FileExistsError(f"Finalization queue already exists: {root}")

        if min(
            expected_documents,
            batch_documents,
            lease_seconds,
            max_attempts,
            submission_lease_seconds,
        ) < 1:
            raise ValueError("Finalization queue limits must be positive")

        root.mkdir(mode=0o700, parents=True)

        for name in ("batches", "submissions", "submission-attempts"):
            (root / name).mkdir(mode=0o700)

        metadata = {
            "schema_version": QUEUE_SCHEMA_VERSION,
            "gpu_queue_root": str(gpu_queue_root.expanduser().resolve(strict=True)),
            "run_folder_list": str(run_folder_list.expanduser().resolve(strict=True)),
            "expected_documents": expected_documents,
            "batch_documents": batch_documents,
            "lease_seconds": lease_seconds,
            "max_attempts": max_attempts,
            "submission_lease_seconds": submission_lease_seconds,
            "created_epoch": epoch_now(),
        }
        write_json_atomically(root / "queue_metadata.json", metadata)
        queue = cls.open(root)

        for document_index in range(1, expected_documents + 1):
            queue._ensure_batch(queue.paths(document_index).batch_root)

        return queue

    @classmethod
    def open(cls, root: Path) -> "FinalizationQueue":
        """Open a queue from validated metadata."""

        root = root.expanduser().resolve(strict=True)
        metadata = read_json_object(root / "queue_metadata.json")

        if metadata.get("schema_version") != QUEUE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported finalization queue metadata: {root}")

        configuration = QueueConfiguration(
            gpu_queue_root=Path(str(metadata["gpu_queue_root"])).resolve(strict=True),
            run_folder_list=Path(str(metadata["run_folder_list"])).resolve(
                strict=True
            ),
            expected_documents=int(metadata["expected_documents"]),
            batch_documents=int(metadata["batch_documents"]),
            lease_seconds=int(metadata["lease_seconds"]),
            max_attempts=int(metadata["max_attempts"]),
            submission_lease_seconds=int(metadata["submission_lease_seconds"]),
        )
        return cls(root, configuration)

    def paths(self, document_index: int) -> DocumentPaths:
        """Return the stable sharded paths for one document."""

        if not 1 <= document_index <= self.configuration.expected_documents:
            raise ValueError(f"Document index is outside the queue: {document_index}")

        batch_number = (document_index - 1) // self.configuration.batch_documents
        batch_root = self.root / "batches" / f"batch-{batch_number:06d}"
        stem = f"{document_index:06d}"
        task_folder = batch_root / "tasks" / f"{stem}.task"
        claim_folder = batch_root / "claims" / f"{stem}.claim"
        return DocumentPaths(
            batch_root=batch_root,
            task_folder=task_folder,
            task_record=task_folder / "task.json",
            pending_marker=batch_root / "pending" / f"{stem}.pending",
            claim_folder=claim_folder,
            claim_record=claim_folder / "claim.json",
            terminal_record=batch_root / "terminal" / f"{stem}.json",
            submission_claim=batch_root / "submission-claims" / f"{stem}.claim",
            attempts_folder=batch_root / "attempts" / stem,
            filesystem_lock=batch_root / "filesystem-locks" / f"{stem}.lock",
        )

    @staticmethod
    def _ensure_batch(batch_root: Path) -> None:
        """Create one batch shard and its bounded-scan folders."""

        batch_root.mkdir(mode=0o700, parents=True, exist_ok=True)

        for name in (
            "tasks",
            "pending",
            "claims",
            "terminal",
            "submission-claims",
            "attempts",
            "filesystem-locks",
        ):
            (batch_root / name).mkdir(mode=0o700, exist_ok=True)

    def _publish_task(self, paths: DocumentPaths, record: dict[str, Any]) -> None:
        """Publish an immutable ready task without replacing prior content."""

        if paths.task_record.is_file():
            existing = read_json_object(paths.task_record)

            if existing != record:
                raise ValueError(
                    f"Finalization readiness changed for document "
                    f"{record['document_index']}"
                )

            return

        temporary = paths.task_folder.with_name(
            f".{paths.task_folder.name}.{os.getpid()}.{uuid.uuid4().hex}.partial"
        )
        temporary.mkdir(mode=0o700)

        try:
            write_json_atomically(temporary / "task.json", record)

            try:
                os.rename(temporary, paths.task_folder)
            except FileExistsError:
                if read_json_object(paths.task_record) != record:
                    raise ValueError(
                        f"Concurrent finalization readiness differs for "
                        f"document {record['document_index']}"
                    )
        finally:
            if temporary.is_dir():
                shutil.rmtree(temporary)

    def reconcile_document(
        self,
        document_index: int,
        now_epoch: int | None = None,
    ) -> dict[str, Any] | None:
        """Publish readiness only after committed CPU and terminal GPU work."""

        now_epoch = now_epoch or epoch_now()
        paths = self.paths(document_index)

        if paths.terminal_record.is_file():
            return read_json_object(paths.terminal_record)

        if paths.task_record.is_file():
            self.recover_expired_claim(document_index, now_epoch)

            if not paths.claim_folder.exists():
                create_marker_directory(paths.pending_marker)

            return read_json_object(paths.task_record)

        gpu_status = self.gpu_queue.document_status(document_index)

        if not gpu_status.get("publication_committed"):
            return None

        if not gpu_status.get("producer_closed"):
            return None

        if not gpu_status.get("gpu_terminal"):
            return None

        failed = int(gpu_status["terminally_failed_gpu_tasks"])
        expected = int(gpu_status["expected_gpu_tasks"])
        record = {
            "schema_version": QUEUE_SCHEMA_VERSION,
            "document_index": document_index,
            "document_id": f"document-{document_index:06d}",
            "source_pdf": gpu_status.get("source_pdf"),
            "run_folder": gpu_status["run_folder"],
            "cpu_producer": gpu_status.get("producer", {}),
            "cpu_publication_epoch": gpu_status.get("publication_epoch"),
            "expected_gpu_tasks": expected,
            "successful_gpu_tasks": int(gpu_status["successful_gpu_tasks"]),
            "terminally_failed_gpu_tasks": failed,
            "gpu_terminal_epoch": gpu_status.get("gpu_terminal_epoch"),
            "readiness_epoch": now_epoch,
            "readiness_reason": (
                "cpu_publication_committed_zero_gpu_tasks"
                if expected == 0
                else "gpu_tasks_terminal_with_failures"
                if failed
                else "gpu_tasks_succeeded"
            ),
            "attempt_count": 0,
        }
        self._publish_task(paths, record)

        if not paths.claim_folder.exists() and not paths.terminal_record.exists():
            create_marker_directory(paths.pending_marker)

        return record

    def reconcile_all(self, now_epoch: int | None = None) -> dict[str, Any]:
        """Reconcile every committed producer using sharded document work."""

        now_epoch = now_epoch or epoch_now()
        published = 0

        for producer_path in sorted(
            (self.configuration.gpu_queue_root / "producers").glob("*.json")
        ):
            if not producer_path.stem.isdigit():
                continue

            document_index = int(producer_path.stem)
            paths = self.paths(document_index)
            producer = read_json_object(producer_path)

            if producer.get("status") != "success":
                if not paths.terminal_record.exists():
                    write_json_atomically(
                        paths.terminal_record,
                        {
                            "schema_version": QUEUE_SCHEMA_VERSION,
                            "document_index": document_index,
                            "document_id": f"document-{document_index:06d}",
                            "run_folder": producer.get("run_folder"),
                            "source_pdf": producer.get("source_pdf"),
                            "terminal_status": "cpu_producer_failed",
                            "finalization_command_success": None,
                            "pipeline_complete": False,
                            "terminal_epoch": now_epoch,
                            "error": producer.get("error"),
                        },
                    )

                continue

            existed = paths.task_record.is_file()
            result = self.reconcile_document(document_index, now_epoch)

            if result is not None and not existed and paths.task_record.is_file():
                published += 1

        status = self.status(now_epoch)
        status["new_ready_tasks"] = published
        return status

    def _claim_is_expired(self, paths: DocumentPaths, now_epoch: int) -> bool:
        """Return whether a finalization claim has passed its lease."""

        try:
            claim = read_json_object(paths.claim_record)
        except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError):
            return True

        return int(claim.get("lease_expires_epoch", 0) or 0) <= now_epoch

    def recover_expired_claim(
        self,
        document_index: int,
        now_epoch: int | None = None,
    ) -> bool:
        """Recover one expired claim unless a successful result exists."""

        now_epoch = now_epoch or epoch_now()
        paths = self.paths(document_index)

        if not paths.claim_folder.is_dir() or not self._claim_is_expired(
            paths, now_epoch
        ):
            return False

        if paths.terminal_record.is_file():
            terminal = read_json_object(paths.terminal_record)

            if terminal.get("finalization_command_success") and terminal.get(
                "pipeline_complete"
            ):
                shutil.rmtree(paths.claim_folder, ignore_errors=True)
                shutil.rmtree(paths.filesystem_lock, ignore_errors=True)
                return True

        stale = paths.claim_folder.with_name(
            f".{paths.claim_folder.name}.{uuid.uuid4().hex}.stale"
        )

        try:
            os.rename(paths.claim_folder, stale)
        except FileNotFoundError:
            return False

        paths.attempts_folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        claim = (
            read_json_object(stale / "claim.json")
            if (stale / "claim.json").is_file()
            else {"document_index": document_index}
        )
        claim.update({"outcome": "stale_recovered", "recovered_epoch": now_epoch})
        claim["command_attempt"] = False
        write_json_atomically(
            paths.attempts_folder
            / f"attempt-{int(claim.get('attempt', 0)):04d}-stale-{uuid.uuid4().hex}.json",
            claim,
        )
        shutil.rmtree(stale, ignore_errors=True)
        shutil.rmtree(paths.filesystem_lock, ignore_errors=True)

        if not paths.terminal_record.exists():
            create_marker_directory(paths.pending_marker)

        return True

    def claim_document(
        self,
        document_index: int,
        worker: dict[str, str],
        now_epoch: int | None = None,
    ) -> dict[str, Any] | None:
        """Atomically claim one ready document for finalization."""

        now_epoch = now_epoch or epoch_now()
        paths = self.paths(document_index)

        if paths.terminal_record.is_file():
            return None

        self.recover_expired_claim(document_index, now_epoch)

        if not paths.pending_marker.is_dir():
            return None

        attempts = [
            read_json_object(path)
            for path in paths.attempts_folder.glob("*.json")
        ]
        command_attempts = sum(
            bool(attempt.get("command_attempt")) for attempt in attempts
        )
        claim = {
            "schema_version": QUEUE_SCHEMA_VERSION,
            "document_index": document_index,
            "owner_token": uuid.uuid4().hex,
            "attempt": command_attempts + 1,
            "claimed_epoch": now_epoch,
            "lease_expires_epoch": now_epoch + self.configuration.lease_seconds,
            **worker,
        }
        temporary_claim = paths.claim_folder.with_name(
            f".{paths.claim_folder.name}.{os.getpid()}.{uuid.uuid4().hex}.partial"
        )
        temporary_claim.mkdir(mode=0o700)

        try:
            write_json_atomically(temporary_claim / "claim.json", claim)

            try:
                os.rename(temporary_claim, paths.claim_folder)
            except OSError:
                if paths.claim_folder.is_dir():
                    return None

                raise

            shutil.rmtree(paths.pending_marker, ignore_errors=True)
            if not create_marker_directory(paths.filesystem_lock):
                raise RuntimeError(
                    f"Finalization filesystem lock exists: {document_index}"
                )
            write_json_atomically(paths.filesystem_lock / "owner.json", claim)
        except Exception:
            shutil.rmtree(paths.claim_folder, ignore_errors=True)
            shutil.rmtree(paths.filesystem_lock, ignore_errors=True)
            raise
        finally:
            shutil.rmtree(temporary_claim, ignore_errors=True)

        return claim

    def refresh_claim(
        self,
        claim: dict[str, Any],
        now_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Renew a finalization lease while retaining filesystem ownership."""

        now_epoch = now_epoch or epoch_now()
        paths = self.paths(int(claim["document_index"]))
        if not self._claim_matches(paths, claim):
            raise RuntimeError("Finalization claim ownership was lost")
        if not paths.filesystem_lock.is_dir():
            raise RuntimeError("Finalization filesystem lock was lost")
        active = read_json_object(paths.claim_record)
        active["heartbeat_epoch"] = now_epoch
        active["lease_expires_epoch"] = now_epoch + self.configuration.lease_seconds
        write_json_atomically(paths.claim_record, active)
        write_json_atomically(paths.filesystem_lock / "owner.json", active)
        return active

    def abandon_claim(
        self,
        claim: dict[str, Any],
        reason: str,
        now_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Release infrastructure-lost work without spending a command attempt."""

        now_epoch = now_epoch or epoch_now()
        paths = self.paths(int(claim["document_index"]))
        if not self._claim_matches(paths, claim):
            raise RuntimeError("Finalization claim ownership was lost")
        paths.attempts_folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        record = {
            **claim,
            "command_attempt": False,
            "outcome": "infrastructure_failure",
            "error": reason,
            "completed_epoch": now_epoch,
        }
        write_json_atomically(
            paths.attempts_folder
            / f"infrastructure-{now_epoch}-{claim['owner_token']}.json",
            record,
        )
        shutil.rmtree(paths.claim_folder, ignore_errors=True)
        shutil.rmtree(paths.filesystem_lock, ignore_errors=True)
        shutil.rmtree(paths.submission_claim, ignore_errors=True)
        create_marker_directory(paths.pending_marker)
        return {**record, "terminal_status": "retry_pending"}

    def _claim_matches(self, paths: DocumentPaths, claim: dict[str, Any]) -> bool:
        """Verify that a completion record still owns the active claim."""

        try:
            active = read_json_object(paths.claim_record)
        except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError):
            return False

        return active.get("owner_token") == claim.get("owner_token")

    def complete_claim(
        self,
        claim: dict[str, Any],
        command_success: bool,
        pipeline_complete: bool | None,
        error: str | None,
        now_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Publish one attempt and either retry or terminal finalization state."""

        now_epoch = now_epoch or epoch_now()
        document_index = int(claim["document_index"])
        paths = self.paths(document_index)

        if paths.terminal_record.is_file():
            terminal = read_json_object(paths.terminal_record)

            if terminal.get("finalization_command_success") and terminal.get(
                "pipeline_complete"
            ):
                return terminal

        if not self._claim_matches(paths, claim):
            raise RuntimeError(f"Finalization claim ownership was lost: {document_index}")

        paths.attempts_folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        effective_success = command_success and pipeline_complete is True
        effective_error = error
        if command_success and pipeline_complete is not True and not effective_error:
            failed_gpu_tasks = int(
                claim.get("terminally_failed_gpu_tasks", 0) or 0
            )
            effective_error = (
                "Finalization did not publish pipeline_complete=true; "
                f"terminally_failed_gpu_tasks={failed_gpu_tasks}"
            )
        attempt = {
            **claim,
            "command_attempt": True,
            "completed_epoch": now_epoch,
            "command_success": command_success,
            "pipeline_complete": pipeline_complete,
            "error": effective_error,
            "outcome": (
                "success"
                if effective_success
                else "pipeline_incomplete"
                if command_success
                else "command_failed"
            ),
        }
        write_json_atomically(
            paths.attempts_folder
            / f"attempt-{int(claim['attempt']):04d}-{claim['owner_token']}.json",
            attempt,
        )

        if effective_success or int(claim["attempt"]) >= self.configuration.max_attempts:
            task = read_json_object(paths.task_record)
            terminal = {
                **task,
                "attempt_count": int(claim["attempt"]),
                "finalization_command_success": command_success,
                "effective_pipeline_success": effective_success,
                "pipeline_complete": pipeline_complete,
                "terminal_status": "success" if effective_success else "failed",
                "terminal_epoch": now_epoch,
                "cluster": claim.get("cluster"),
                "slurm_job_id": claim.get("slurm_job_id"),
                "final_cluster": claim.get("cluster"),
                "final_slurm_job_id": claim.get("slurm_job_id"),
                "error": effective_error,
            }

            if paths.terminal_record.is_file():
                existing = read_json_object(paths.terminal_record)

                if existing.get("finalization_command_success") and existing.get(
                    "pipeline_complete"
                ):
                    return existing

            write_json_atomically(paths.terminal_record, terminal)
            outcome = terminal
        else:
            create_marker_directory(paths.pending_marker)
            outcome = {**attempt, "terminal_status": "retry_pending"}

        shutil.rmtree(paths.claim_folder, ignore_errors=True)
        shutil.rmtree(paths.filesystem_lock, ignore_errors=True)
        shutil.rmtree(paths.submission_claim, ignore_errors=True)
        return outcome

    def _recover_submission_claim(
        self, paths: DocumentPaths, now_epoch: int
    ) -> bool:
        """Release an expired batch reservation for an unfinished document."""

        if not paths.submission_claim.is_dir():
            return False

        record: dict[str, Any] = {}

        try:
            record = read_json_object(paths.submission_claim / "submission.json")
            expired = int(record.get("lease_expires_epoch", 0) or 0) <= now_epoch
        except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError):
            expired = True

        if (
            record.get("status") == "submitted"
            or not expired
            or paths.terminal_record.exists()
        ):
            return False

        shutil.rmtree(paths.submission_claim, ignore_errors=True)
        return True

    def release_submission(
        self,
        reservation_id: str,
        reason: str,
        now_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Release unfinished documents after an exact submitted job ends."""

        now_epoch = now_epoch or epoch_now()
        reservation = self.root / "submissions" / reservation_id
        record = read_json_object(reservation / "submission.json")
        released = 0
        preserved_newer_reservations = 0

        for document_index in record.get("document_indices", []):
            paths = self.paths(int(document_index))

            if paths.terminal_record.exists():
                continue

            try:
                current_submission = read_json_object(
                    paths.submission_claim / "submission.json"
                )
            except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError):
                continue

            if current_submission.get("reservation_id") != reservation_id:
                preserved_newer_reservations += 1
                continue

            shutil.rmtree(paths.submission_claim, ignore_errors=True)
            released += 1

        record.update({
            "status": "ended_with_unfinished_documents" if released else "ended",
            "ended_epoch": now_epoch,
            "released_documents": released,
            "preserved_newer_reservations": preserved_newer_reservations,
            "end_reason": reason,
        })
        write_json_atomically(reservation / "submission.json", record)
        return record

    def write_failure_report(self, output: Path) -> dict[str, Any]:
        """Write authoritative non-success terminal outcomes as TSV."""

        failures = []

        for terminal_path in sorted(
            self.root.glob("batches/batch-*/terminal/*.json")
        ):
            terminal = read_json_object(terminal_path)

            if terminal.get("terminal_status") != "success":
                failures.append(terminal)

        temporary = output.with_name(
            f".{output.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )

        with temporary.open("w", encoding="utf-8", newline="") as report:
            report.write(
                "document_index\tterminal_status\t"
                "finalization_command_success\tpipeline_complete\terror\n"
            )

            for failure in failures:
                values = (
                    failure.get("document_index", ""),
                    failure.get("terminal_status", ""),
                    failure.get("finalization_command_success", ""),
                    failure.get("pipeline_complete", ""),
                    str(failure.get("error") or "").replace("\t", " ").replace(
                        "\n", " "
                    ),
                )
                report.write("\t".join(str(value) for value in values) + "\n")

        os.replace(temporary, output)
        return {"failure_count": len(failures), "output": str(output)}

    def fail_open_documents(
        self,
        reason: str,
        now_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Terminalize unfinished documents after finalization workers settle."""

        now_epoch = now_epoch or epoch_now()
        newly_terminal = 0

        for document_index in range(1, self.configuration.expected_documents + 1):
            paths = self.paths(document_index)

            if paths.terminal_record.exists():
                continue

            task = (
                read_json_object(paths.task_record)
                if paths.task_record.is_file()
                else {
                    "schema_version": QUEUE_SCHEMA_VERSION,
                    "document_index": document_index,
                    "document_id": f"document-{document_index:06d}",
                }
            )
            terminal = {
                **task,
                "terminal_status": "coordinator_cutoff",
                "finalization_command_success": None,
                "pipeline_complete": False,
                "terminal_epoch": now_epoch,
                "error": reason,
            }
            write_json_atomically(paths.terminal_record, terminal)
            shutil.rmtree(paths.pending_marker, ignore_errors=True)
            shutil.rmtree(paths.claim_folder, ignore_errors=True)
            shutil.rmtree(paths.filesystem_lock, ignore_errors=True)
            shutil.rmtree(paths.submission_claim, ignore_errors=True)
            newly_terminal += 1

        status = self.status(now_epoch)
        status["new_cutoff_terminals"] = newly_terminal
        return status

    def plan_batch(
        self,
        cluster: str,
        limit: int,
        now_epoch: int | None = None,
    ) -> dict[str, Any] | None:
        """Atomically reserve at most ``limit`` newly ready documents."""

        if limit < 1:
            raise ValueError("Finalization batch limit must be positive")

        now_epoch = now_epoch or epoch_now()
        reservation_id = f"batch-{now_epoch}-{cluster}-{uuid.uuid4().hex[:12]}"
        selected: list[int] = []

        for batch_root in sorted((self.root / "batches").glob("batch-*")):
            for pending in sorted((batch_root / "pending").glob("*.pending")):
                if len(selected) >= limit:
                    break

                document_index = int(pending.name.removesuffix(".pending"))
                paths = self.paths(document_index)
                self._recover_submission_claim(paths, now_epoch)
                attempted_clusters = {
                    str(attempt.get("cluster"))
                    for path in paths.attempts_folder.glob("*.json")
                    if (attempt := read_json_object(path)).get("command_attempt")
                    and attempt.get("cluster")
                }

                if (
                    cluster in attempted_clusters
                    or paths.terminal_record.exists()
                    or not create_marker_directory(paths.submission_claim)
                ):
                    continue

                submission = {
                    "schema_version": QUEUE_SCHEMA_VERSION,
                    "reservation_id": reservation_id,
                    "document_index": document_index,
                    "cluster": cluster,
                    "reserved_epoch": now_epoch,
                    "lease_expires_epoch": (
                        now_epoch + self.configuration.submission_lease_seconds
                    ),
                    "status": "reserved",
                }
                write_json_atomically(
                    paths.submission_claim / "submission.json", submission
                )
                selected.append(document_index)

            if len(selected) >= limit:
                break

        if not selected:
            return None

        reservation_folder = self.root / "submissions" / reservation_id
        reservation_folder.mkdir(mode=0o700)
        indices_path = reservation_folder / "indices.txt"
        indices_path.write_text(
            "".join(f"{index}\n" for index in selected), encoding="utf-8"
        )
        os.chmod(indices_path, 0o400)
        record = {
            "schema_version": QUEUE_SCHEMA_VERSION,
            "reservation_id": reservation_id,
            "cluster": cluster,
            "document_indices": selected,
            "task_count": len(selected),
            "indices_path": str(indices_path),
            "reserved_epoch": now_epoch,
            "status": "reserved",
        }
        write_json_atomically(reservation_folder / "submission.json", record)
        return record

    def record_submission(
        self,
        reservation_id: str,
        success: bool,
        job_id: str | None,
        error: str | None,
        now_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Commit a batch job ID or release its documents after failure."""

        now_epoch = now_epoch or epoch_now()
        reservation = self.root / "submissions" / reservation_id
        record = read_json_object(reservation / "submission.json")
        record.update(
            {
                "status": "submitted" if success else "submission_failed",
                "job_id": job_id,
                "submission_epoch": now_epoch,
                "error": error,
            }
        )
        write_json_atomically(reservation / "submission.json", record)
        write_json_atomically(
            self.root
            / "submission-attempts"
            / f"{reservation_id}-{now_epoch}.json",
            record,
        )

        for document_index in record["document_indices"]:
            paths = self.paths(int(document_index))

            if not success:
                shutil.rmtree(paths.submission_claim, ignore_errors=True)
                continue

            claim_path = paths.submission_claim / "submission.json"

            if claim_path.is_file():
                claim = read_json_object(claim_path)
                claim.update(
                    {
                        "status": "submitted",
                        "job_id": job_id,
                        "submission_epoch": now_epoch,
                    }
                )
                write_json_atomically(claim_path, claim)

        return record

    def status(self, now_epoch: int | None = None) -> dict[str, Any]:
        """Return readiness, claim, submission, and terminal counts."""

        now_epoch = now_epoch or epoch_now()
        task_paths = list((self.root / "batches").glob("batch-*/tasks/*.task"))
        pending = list((self.root / "batches").glob("batch-*/pending/*.pending"))
        claims = list((self.root / "batches").glob("batch-*/claims/*.claim"))
        terminals = [
            read_json_object(path)
            for path in sorted(
                (self.root / "batches").glob("batch-*/terminal/*.json")
            )
        ]
        producer_count = len(
            list((self.configuration.gpu_queue_root / "producers").glob("*.json"))
        )
        return {
            "schema_version": QUEUE_SCHEMA_VERSION,
            "observed_epoch": now_epoch,
            "expected_documents": self.configuration.expected_documents,
            "committed_cpu_producers": producer_count,
            "ready_documents": len(task_paths),
            "pending_documents": len(pending),
            "active_claims": sum(
                not self._claim_is_expired(
                    self.paths(int(path.name.removesuffix(".claim"))), now_epoch
                )
                for path in claims
            ),
            "expired_claims": sum(
                self._claim_is_expired(
                    self.paths(int(path.name.removesuffix(".claim"))), now_epoch
                )
                for path in claims
            ),
            "terminal_documents": len(terminals),
            "finalization_command_successes": sum(
                bool(item.get("finalization_command_success")) for item in terminals
            ),
            "finalization_command_failures": sum(
                item.get("terminal_status") == "failed"
                and item.get("finalization_command_success") is False
                for item in terminals
            ),
            "pipeline_complete": sum(
                bool(item.get("pipeline_complete")) for item in terminals
            ),
            "complete": len(terminals) == self.configuration.expected_documents,
        }


def build_parser() -> argparse.ArgumentParser:
    """Build the finalization queue command-line interface."""

    parser = argparse.ArgumentParser(
        description="Manage document-specific finalization readiness."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    initialize = subparsers.add_parser("initialize")
    initialize.add_argument("--queue-root", type=Path, required=True)
    initialize.add_argument("--gpu-queue-root", type=Path, required=True)
    initialize.add_argument("--run-folder-list", type=Path, required=True)
    initialize.add_argument("--expected-documents", type=int, required=True)
    initialize.add_argument("--batch-documents", type=int, default=1000)
    initialize.add_argument("--lease-seconds", type=int, default=900)
    initialize.add_argument("--max-attempts", type=int, default=3)
    initialize.add_argument("--submission-lease-seconds", type=int, default=86400)

    reconcile = subparsers.add_parser("reconcile")
    reconcile.add_argument("--queue-root", type=Path, required=True)

    plan = subparsers.add_parser("plan-batch")
    plan.add_argument("--queue-root", type=Path, required=True)
    plan.add_argument("--cluster", required=True)
    plan.add_argument("--limit", type=int, required=True)
    plan.add_argument("--summary-line", action="store_true")

    submission = subparsers.add_parser("record-submission")
    submission.add_argument("--queue-root", type=Path, required=True)
    submission.add_argument("--reservation-id", required=True)
    submission.add_argument("--status", choices=("success", "failed"), required=True)
    submission.add_argument("--job-id")
    submission.add_argument("--error")

    release = subparsers.add_parser("release-submission")
    release.add_argument("--queue-root", type=Path, required=True)
    release.add_argument("--reservation-id", required=True)
    release.add_argument("--reason", required=True)

    fail_open = subparsers.add_parser("fail-open-documents")
    fail_open.add_argument("--queue-root", type=Path, required=True)
    fail_open.add_argument("--reason", required=True)

    failure_report = subparsers.add_parser("write-failure-report")
    failure_report.add_argument("--queue-root", type=Path, required=True)
    failure_report.add_argument("--output", type=Path, required=True)

    claim = subparsers.add_parser("claim")
    claim.add_argument("--queue-root", type=Path, required=True)
    claim.add_argument("--document-index", type=int, required=True)
    claim.add_argument("--cluster", required=True)
    claim.add_argument("--slurm-job-id", required=True)
    claim.add_argument("--worker-id", required=True)
    claim.add_argument("--claim-file", type=Path, required=True)

    complete = subparsers.add_parser("complete")
    complete.add_argument("--queue-root", type=Path, required=True)
    complete.add_argument("--claim-file", type=Path, required=True)
    complete.add_argument("--status", choices=("success", "failed"), required=True)
    complete.add_argument("--pipeline-complete", choices=("true", "false", "unknown"))
    complete.add_argument("--error")
    complete.add_argument("--outcome-file", type=Path)

    heartbeat = subparsers.add_parser("heartbeat")
    heartbeat.add_argument("--queue-root", type=Path, required=True)
    heartbeat.add_argument("--claim-file", type=Path, required=True)

    abandon = subparsers.add_parser("abandon")
    abandon.add_argument("--queue-root", type=Path, required=True)
    abandon.add_argument("--claim-file", type=Path, required=True)
    abandon.add_argument("--reason", required=True)

    status = subparsers.add_parser("status")
    status.add_argument("--queue-root", type=Path, required=True)
    status.add_argument("--complete-only", action="store_true")
    status.add_argument("--summary-line", action="store_true")
    return parser


def main() -> None:
    """Dispatch one finalization queue command."""

    args = build_parser().parse_args()

    if args.command == "initialize":
        queue = FinalizationQueue.initialize(
            args.queue_root,
            args.gpu_queue_root,
            args.run_folder_list,
            args.expected_documents,
            args.batch_documents,
            args.lease_seconds,
            args.max_attempts,
            args.submission_lease_seconds,
        )
        result: dict[str, Any] | None = queue.status()
    else:
        queue = FinalizationQueue.open(args.queue_root)

        if args.command == "reconcile":
            result = queue.reconcile_all()
        elif args.command == "plan-batch":
            result = queue.plan_batch(args.cluster, args.limit)

            if args.summary_line and result is not None:
                print(
                    f"{result['reservation_id']}\t{result['indices_path']}\t"
                    f"{result['task_count']}"
                )
                result = None
        elif args.command == "record-submission":
            result = queue.record_submission(
                args.reservation_id,
                args.status == "success",
                args.job_id,
                args.error,
            )
        elif args.command == "release-submission":
            result = queue.release_submission(args.reservation_id, args.reason)
        elif args.command == "fail-open-documents":
            result = queue.fail_open_documents(args.reason)
        elif args.command == "write-failure-report":
            result = queue.write_failure_report(args.output)
        elif args.command == "claim":
            result = queue.claim_document(
                args.document_index,
                {
                    "cluster": args.cluster,
                    "slurm_job_id": args.slurm_job_id,
                    "worker_id": args.worker_id,
                },
            )

            if result is None:
                raise SystemExit(3)

            write_json_atomically(args.claim_file, result)
        elif args.command == "complete":
            pipeline_complete = (
                None
                if args.pipeline_complete in (None, "unknown")
                else args.pipeline_complete == "true"
            )
            result = queue.complete_claim(
                read_json_object(args.claim_file),
                args.status == "success",
                pipeline_complete,
                args.error,
            )

            if args.outcome_file is not None:
                outcome_value = str(result.get("terminal_status") or "unknown")
                temporary = args.outcome_file.with_name(
                    f".{args.outcome_file.name}.{os.getpid()}.tmp"
                )
                temporary.write_text(outcome_value + "\n", encoding="utf-8")
                os.replace(temporary, args.outcome_file)
        elif args.command == "heartbeat":
            result = queue.refresh_claim(read_json_object(args.claim_file))
        elif args.command == "abandon":
            result = queue.abandon_claim(
                read_json_object(args.claim_file), args.reason
            )
        elif args.command == "status":
            result = queue.status()

            if args.summary_line:
                print(
                    "ready={ready_documents} pending={pending_documents} "
                    "active={active_claims} expired={expired_claims} "
                    "terminal={terminal_documents}/{expected_documents} "
                    "command_success={finalization_command_successes} "
                    "pipeline_complete={pipeline_complete}".format(**result)
                )
                result = None
            elif args.complete_only and not result["complete"]:
                raise SystemExit(3)
        else:
            raise ValueError(f"Unknown command: {args.command}")

    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
