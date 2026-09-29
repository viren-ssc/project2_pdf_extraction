"""Focused tests for the shared Granite worker queue."""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing
import queue as thread_queue
import shutil
import sys
import threading
import unittest
import urllib.error
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any
from unittest import mock


SCRIPT_FOLDER = Path(__file__).resolve().parent

if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

import gpu_task_queue as QUEUE  # noqa: E402
import ocr_routing as ROUTING  # noqa: E402


@contextmanager
def test_directory():
    """Create a writable fixture without Windows temporary-folder ACLs."""

    root = (
        SCRIPT_FOLDER.parents[3]
        / "outputs"
        / "test-temp"
        / f"gpu-{uuid.uuid4().hex[:8]}"
    )
    root.mkdir(parents=True)

    if sys.platform == "win32":
        original_mkdir = QUEUE.os.mkdir
        original_uuid4 = uuid.uuid4

        def portable_mkdir(
            path: str | bytes,
            mode: int = 0o777,
            *,
            dir_fd: int | None = None,
        ) -> None:
            del mode
            if dir_fd is None:
                original_mkdir(path, 0o777)
            else:
                original_mkdir(path, 0o777, dir_fd=dir_fd)

        permissions = mock.patch.object(
            QUEUE.os,
            "mkdir",
            new=portable_mkdir,
        )
        chmod = mock.patch.object(QUEUE.os, "chmod")
        identifiers = mock.patch.object(
            QUEUE.uuid,
            "uuid4",
            side_effect=lambda: type(
                "ShortUuid",
                (),
                {"hex": original_uuid4().hex[:8]},
            )(),
        )
    else:
        permissions = nullcontext()
        chmod = nullcontext()
        identifiers = nullcontext()

    try:
        with permissions, chmod, identifiers:
            yield root.resolve()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def claim_until_empty(
    queue_root: str,
    worker_name: str,
    start_event: Any,
    result_queue: Any,
) -> None:
    """Claim tasks in a child process and return their stable IDs."""

    queue = QUEUE.GpuTaskQueue.open(Path(queue_root))
    start_event.wait(timeout=10)
    claimed = []

    while True:
        claim = queue.claim_next_task(
            "local",
            "a100",
            worker_name,
            worker_name,
        )

        if claim is None:
            break

        claimed.append(claim.task_id)

    result_queue.put(claimed)


class GpuTaskQueueTests(unittest.TestCase):
    """Verify publication, atomic claims, leases, and terminal states."""

    def test_model_workers_have_exclusive_task_ownership(self) -> None:
        self.assertEqual(
            QUEUE.allowed_task_types_for_model("chandra"),
            {"chandra_ocr", "chandra_table_recovery"},
        )
        self.assertEqual(
            QUEUE.allowed_task_types_for_model("granite"),
            {"chart", "photograph", "map"},
        )
        with self.assertRaises(ValueError):
            QUEUE.allowed_task_types_for_model("unknown")

    def test_worker_concurrency_requires_bounded_endpoint_callers(self) -> None:
        """Multiple callers are valid only for one isolated service endpoint."""

        QUEUE.validate_worker_concurrency(argparse.Namespace(
            client_concurrency=32,
            caller_index=31,
            model_endpoint="http://127.0.0.1:8000/v1/chat/completions",
        ))
        for concurrency, caller_index, endpoint, message in (
            (33, 0, "http://127.0.0.1:8000", "must be from 1 to 32"),
            (2, 2, "http://127.0.0.1:8000", "configured caller"),
            (2, 0, None, "isolated model service endpoint"),
        ):
            with self.subTest(
                concurrency=concurrency,
                caller_index=caller_index,
            ):
                with self.assertRaisesRegex(ValueError, message):
                    QUEUE.validate_worker_concurrency(argparse.Namespace(
                        client_concurrency=concurrency,
                        caller_index=caller_index,
                        model_endpoint=endpoint,
                    ))

    def test_retryability_distinguishes_deterministic_failures(self) -> None:
        self.assertFalse(
            QUEUE.failure_is_retryable(
                ModuleNotFoundError("No module named 'chandra'")
            )
        )
        self.assertFalse(
            QUEUE.failure_is_retryable(
                ValueError("Chart CSV requires a nonempty header")
            )
        )
        self.assertFalse(
            QUEUE.failure_is_retryable(
                ValueError("Chandra generation may be truncated: length")
            )
        )
        self.assertTrue(
            QUEUE.failure_is_retryable(TimeoutError("request timed out"))
        )
        self.assertTrue(
            QUEUE.failure_is_retryable(RuntimeError("claim lease was lost"))
        )
        retryable_output = ValueError("truncated generation")
        retryable_output.retryable = True
        self.assertTrue(QUEUE.failure_is_retryable(retryable_output))
        self.assertTrue(
            QUEUE.failure_is_retryable(
                QUEUE.TaskProcessingError("connection failed", retryable=True)
            )
        )
        self.assertFalse(
            QUEUE.failure_is_retryable(
                QUEUE.TaskProcessingError("invalid output", retryable=False)
            )
        )
        self.assertFalse(QUEUE.failure_is_retryable(
            urllib.error.HTTPError("url", 400, "bad request", {}, None)
        ))
        self.assertTrue(QUEUE.failure_is_retryable(
            urllib.error.HTTPError("url", 503, "unavailable", {}, None)
        ))

    def test_chandra_failure_metadata_preserves_queue_disposition(self) -> None:
        transient = QUEUE.chandra_failure_from_metadata({
            "retryable": True,
            "attempts": [{
                "error": "URLError: temporary connection failure",
                "raw_response": {"request_id": "failed-request"},
            }],
        })
        deterministic = QUEUE.chandra_failure_from_metadata({
            "retryable": False,
            "attempts": [{"error": "ValueError: truncated generation"}],
        })

        self.assertTrue(QUEUE.failure_is_retryable(transient))
        self.assertFalse(QUEUE.failure_is_retryable(deterministic))
        self.assertIn("temporary connection failure", str(transient))

    def test_table_recovery_parse_failure_is_final_with_detail(self) -> None:
        error = QUEUE.chandra_failure_from_metadata({
            "retryable": False,
            "failure_detail": "TableRecoveryParseError: no_table_output: no_table_output",
            "attempts": [{"status": "success"}],
        })
        self.assertFalse(QUEUE.failure_is_retryable(error))
        self.assertIn("no_table_output", str(error))

    def test_multi_table_recovery_result_is_successful(self) -> None:
        root = Path(__file__).parent / f".queue-table-test-{uuid.uuid4().hex}"
        root.mkdir()
        try:
            (root / "table.html").write_text("<table></table>", encoding="utf-8")
            task = {"task_type": "chandra_table_recovery"}
            result = {"status": "success", "table": None, "table_blocks": [{"table": {}}]}
            (root / "result.json").write_text(json.dumps(result), encoding="utf-8")
            self.assertTrue(QUEUE.GpuTaskQueue.result_is_successful(root, task))
            result["table_blocks"] = []
            (root / "result.json").write_text(json.dumps(result), encoding="utf-8")
            self.assertFalse(QUEUE.GpuTaskQueue.result_is_successful(root, task))
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def make_queue(
        self,
        root: Path,
        task_count: int = 1,
        max_attempts: int = 3,
        lease_seconds: int = 30,
        publish: bool = True,
    ) -> tuple[QUEUE.GpuTaskQueue, Path, list[dict[str, Any]]]:
        """Create one queue and a synthetic completed CPU run."""

        experiment = root / "experiment"
        output_root = root / "outputs"
        run_folder = output_root / "scale_000001_document"
        experiment.mkdir(mode=0o700)
        (run_folder / "assets").mkdir(parents=True)
        (run_folder / "charts").mkdir()
        (run_folder / "document.md").write_text(
            "Synthetic chart document.\n", encoding="utf-8"
        )
        (run_folder / "routing_manifest.json").write_text(
            json.dumps({"source_pdf": str(root / "source.pdf")}),
            encoding="utf-8",
        )
        tasks = []

        for index in range(1, task_count + 1):
            image = run_folder / "assets" / f"chart_{index:02d}.png"
            image.write_bytes(b"\x89PNG\r\n\x1a\nsynthetic")
            tasks.append(
                {
                    "schema_version": "picture-task-2.0",
                    "task_type": "chart",
                    "source_run_folder": str(run_folder.resolve()),
                    "page_number": index,
                    "picture_number": 1,
                    "classification": "bar_chart",
                    "classification_confidence": 0.95,
                    "image": str(image.resolve()),
                    "output_folder": str(
                        (run_folder / "charts" / f"chart_{index:02d}").resolve()
                    ),
                    "expected_output_language": "en",
                    "language_detection": {"language": "en"},
                }
            )

        (run_folder / "picture_tasks.jsonl").write_text(
            "".join(json.dumps(task) + "\n" for task in tasks),
            encoding="utf-8",
        )
        run_list = experiment / "run_folders.txt"
        run_list.write_text(f"{run_folder.resolve()}\n", encoding="utf-8")
        queue = QUEUE.GpuTaskQueue.initialize(
            experiment / "gpu-queue",
            experiment,
            output_root,
            "scale",
            expected_producers=1,
            max_attempts=max_attempts,
            lease_seconds=lease_seconds,
        )
        if publish:
            queue.publish_document(
                1,
                run_folder,
                run_list,
                {
                    "cluster": "local",
                    "slurm_job_id": "cpu-1",
                    "worker_id": "cpu-1",
                },
                published_epoch=90,
            )
        return queue, run_folder, tasks

    def test_publication_includes_chandra_page_tasks(self) -> None:
        with test_directory() as temporary_folder:
            root = Path(temporary_folder)
            queue, run_folder, _ = self.make_queue(root, publish=False)
            source = run_folder / "source.pdf"
            source.write_bytes(b"pdf")
            image = run_folder / "assets" / "chandra-page.png"
            image.write_bytes(b"png")
            (run_folder / "chandra").mkdir()
            task = {
                "schema_version": ROUTING.CHANDRA_TASK_SCHEMA_VERSION,
                "task_type": "chandra_ocr",
                "source_run_folder": str(run_folder.resolve()),
                "source_pdf": str(source.resolve()),
                "page_number": 2,
                "image": str(image.resolve()),
                "output_folder": str((run_folder / "chandra" / "page_002").resolve()),
                "prompt_name": "ocr_layout",
                "prompt_version": "chandra-packaged-ocr-layout-1",
                "dpi": 200,
                "max_tokens": 12_384,
                "temperature": 0,
                "top_p": 0.1,
                "priority": "quality_fallback",
                "route_class": "printed_scan",
                "expected_language": "unknown",
                "formula_region_hints": [],
            }
            (run_folder / "chandra_tasks.jsonl").write_text(
                json.dumps(task) + "\n", encoding="utf-8"
            )
            publication = queue.publish_document(
                1,
                run_folder,
                root / "experiment" / "run_folders.txt",
                {"cluster": "local", "worker_id": "cpu-1"},
                published_epoch=90,
            )
            self.assertEqual(publication["task_count"], 2)
            committed = queue._read_committed_document_publication(1)
            self.assertIsNotNone(committed)
            assert committed is not None
            _, task_publication = committed
            task_types = {
                manifest["task"]["task_type"]
                for manifest in task_publication["task_manifests"]
            }
            self.assertEqual(task_types, {"chart", "chandra_ocr"})
            batch_name = queue._batch_root(1).name
            granite_index = (
                queue.root / "ready-batches" / "granite" / f"{batch_name}.ready"
            )
            chandra_index = (
                queue.root / "ready-batches" / "chandra" / f"{batch_name}.ready"
            )
            self.assertEqual(len(list(granite_index.glob("*.pending"))), 1)
            self.assertEqual(len(list(chandra_index.glob("*.pending"))), 1)

            with mock.patch.object(
                queue,
                "_paths_from_batch_entry",
                wraps=queue._paths_from_batch_entry,
            ) as chandra_scans:
                chandra_claim = queue.claim_next_task(
                    "local",
                    "a100",
                    "job-1",
                    "chandra-worker",
                    allowed_task_types={"chandra_ocr"},
                    model_kind="chandra",
                    model_id="datalab-to/chandra-ocr-2",
                )
            self.assertEqual(chandra_scans.call_count, 1)
            self.assertIsNotNone(chandra_claim)
            assert chandra_claim is not None
            claimed_manifest = queue.claim_task_manifest(chandra_claim)
            self.assertEqual(
                claimed_manifest["task"]["task_type"], "chandra_ocr"
            )
            claim_record = QUEUE.read_json_object(
                queue.task_paths(
                    chandra_claim.document_index, chandra_claim.task_id
                ).claim_folder
                / "claim.json"
            )
            self.assertEqual(claim_record["task_type"], "chandra_ocr")
            self.assertEqual(claim_record["model_kind"], "chandra")
            self.assertEqual(
                claim_record["model_id"], "datalab-to/chandra-ocr-2"
            )
            granite_claim = queue.claim_next_task(
                "local",
                "a100",
                "job-2",
                "granite-worker",
                allowed_task_types={"chart", "photograph", "map"},
                model_kind="granite",
                model_id="granite-model",
            )
            self.assertIsNotNone(granite_claim)
            assert granite_claim is not None
            queue.mark_production_complete(completed_epoch=100)
            queue.complete_claim_failure(
                chandra_claim,
                ValueError("synthetic Chandra failure"),
                completed_epoch=101,
                retryable=False,
            )
            queue.complete_claim_failure(
                granite_claim,
                ValueError("synthetic Granite failure"),
                completed_epoch=102,
                retryable=False,
            )
            status = queue.status(now_epoch=103)
            self.assertEqual(
                status["terminal_task_type_counts"],
                {"chart": 1, "chandra_ocr": 1},
            )
            self.assertEqual(
                status["ready_batches_by_model"],
                {"chandra": 0, "granite": 0},
            )
            self.assertEqual(
                status["retired_batches_by_model"],
                {"chandra": 1, "granite": 1},
            )

    def test_legacy_shared_ready_index_remains_claimable(self) -> None:
        """Schema 1.1 queues keep their original shared ready-marker layout."""

        with test_directory() as root:
            queue, run_folder, _ = self.make_queue(root, publish=False)
            metadata_path = queue.root / "queue_metadata.json"
            metadata = QUEUE.read_json_object(metadata_path)
            metadata["schema_version"] = "1.1"
            QUEUE.write_json_atomically(metadata_path, metadata)
            queue = QUEUE.GpuTaskQueue.open(queue.root)
            queue.publish_document(
                1,
                run_folder,
                root / "experiment" / "run_folders.txt",
                {"cluster": "local", "worker_id": "cpu-1"},
                published_epoch=90,
            )

            self.assertEqual(queue.configuration.schema_version, "1.1")
            self.assertTrue(
                (
                    queue.root
                    / "ready-batches"
                    / f"{queue._batch_root(1).name}.ready"
                ).is_dir()
            )
            claim = queue.claim_next_task(
                "local",
                "a100",
                "job-1",
                "granite-worker",
                allowed_task_types={"chart", "photograph", "map"},
                model_kind="granite",
            )
            self.assertIsNotNone(claim)

    @staticmethod
    def make_success_result(path: Path, task: dict[str, Any]) -> None:
        """Write the files finalization requires for a chart success."""

        path.mkdir(mode=0o700)
        (path / "chart_data.csv").write_text(
            "category,value\nA,1\n", encoding="utf-8"
        )
        (path / "chart_summary.txt").write_text(
            "The chart shows one value.\n", encoding="utf-8"
        )
        (path / "granite_metadata.json").write_text(
            json.dumps(
                {
                    "schema_version": "picture-result-2.0",
                    "status": "success",
                    "task_type": task["task_type"],
                    "page_number": task["page_number"],
                    "picture_number": task["picture_number"],
                }
            ),
            encoding="utf-8",
        )

    def test_two_processes_never_claim_the_same_task(self) -> None:
        """Atomic claim directories prevent competing process duplication."""

        with test_directory() as temporary_folder:
            root = Path(temporary_folder)
            queue, _, _ = self.make_queue(root, task_count=12, lease_seconds=300)
            context = multiprocessing.get_context("spawn")
            process_workers = True
            try:
                start_event = context.Event()
                results = context.Queue()
            except PermissionError:
                process_workers = False
                start_event = threading.Event()
                results = thread_queue.Queue()
            worker_type = context.Process if process_workers else threading.Thread
            workers = [
                worker_type(
                    target=claim_until_empty,
                    args=(
                        str(queue.root),
                        f"worker-{index}",
                        start_event,
                        results,
                    ),
                )
                for index in range(2)
            ]

            for worker in workers:
                worker.start()

            start_event.set()
            claimed = []

            for _ in workers:
                claimed.extend(results.get(timeout=20))

            for worker in workers:
                worker.join(timeout=20)
                self.assertFalse(worker.is_alive())
                if process_workers:
                    self.assertEqual(worker.exitcode, 0)

            self.assertEqual(len(claimed), 12)
            self.assertEqual(len(set(claimed)), 12)
            self.assertEqual(queue.status()["pending_tasks"], 0)
            self.assertEqual(queue.status()["active_claims"], 12)

    def test_expired_claim_is_recovered_as_next_attempt(self) -> None:
        """A worker crash cannot leave a permanent claim."""

        with test_directory() as temporary_folder:
            queue, _, _ = self.make_queue(
                Path(temporary_folder), lease_seconds=2
            )
            first = queue.claim_next_task(
                "gpsc5", "v100", "job-1", "worker-1", now_epoch=100
            )
            self.assertIsNotNone(first)
            recovered = queue.recover_expired_claims(
                {
                    "cluster": "gpsc7",
                    "gpu_target": "a100",
                    "slurm_job_id": "job-2",
                    "worker_id": "worker-2",
                },
                now_epoch=103,
            )
            second = queue.claim_next_task(
                "gpsc7", "a100", "job-2", "worker-2", now_epoch=104
            )

            self.assertEqual(recovered, 1)
            self.assertIsNotNone(second)
            assert first and second
            self.assertEqual(first.task_id, second.task_id)
            self.assertEqual(second.attempt, 2)
            paths = queue.paths_for_task_id(first.task_id)
            attempt_records = [
                QUEUE.read_json_object(path)
                for path in paths.attempts_folder.glob("attempt-*.json")
            ]
            self.assertEqual(attempt_records[0]["outcome"], "stale_recovered")

    def test_uncommitted_document_tasks_are_not_visible(self) -> None:
        """A failure before the producer commit exposes no usable task."""

        with test_directory() as temporary_folder:
            root = Path(temporary_folder)
            queue, run_folder, _ = self.make_queue(
                root, task_count=3, publish=False
            )
            run_list = root / "experiment" / "run_folders.txt"
            producer = {
                "cluster": "local",
                "slurm_job_id": "cpu-1",
                "worker_id": "cpu-1",
            }
            original_writer = QUEUE.write_json_atomically

            def fail_before_producer_commit(
                path: Path,
                value: dict[str, Any],
                **kwargs: Any,
            ) -> None:
                if path == queue._producer_path(1):
                    raise OSError("synthetic producer commit failure")

                original_writer(path, value, **kwargs)

            with mock.patch.object(
                QUEUE,
                "write_json_atomically",
                side_effect=fail_before_producer_commit,
            ):
                with self.assertRaisesRegex(OSError, "synthetic producer"):
                    queue.publish_document(
                        1,
                        run_folder,
                        run_list,
                        producer,
                        published_epoch=90,
                    )

            publication = QUEUE.read_json_object(
                queue._document_publication_path(1)
            )
            manifest = publication["task_manifests"][0]
            paths = queue.task_paths(1, str(manifest["task_id"]))

            # Simulate an old or interrupted publisher leaving an individual
            # manifest and ready marker. The missing document commit still
            # fences claims, reconciliation, and status accounting.
            queue._publish_task_manifest(paths, manifest)
            QUEUE.create_marker_directory(
                queue.root
                / "ready-batches"
                / f"{paths.batch_root.name}.ready"
            )
            QUEUE.create_marker_directory(paths.pending_marker)

            self.assertIsNone(
                queue.claim_next_task(
                    "gpsc7", "a100", "job-1", "worker-1", now_epoch=100
                )
            )
            self.assertEqual(
                queue.reconcile_orphaned_tasks(producer, now_epoch=100), 0
            )
            status = queue.status(now_epoch=100)
            self.assertEqual(status["task_count"], 0)
            self.assertEqual(status["pending_tasks"], 0)
            queue.record_producer_failure(
                1,
                run_folder,
                "synthetic publication failure",
                producer,
                failed_epoch=101,
            )
            queue.mark_production_complete(completed_epoch=102)
            self.assertTrue(queue.status(now_epoch=102)["complete"])

    def test_interrupted_activation_recovers_all_committed_tasks(self) -> None:
        """A committed document can finish activation after a worker error."""

        with test_directory() as temporary_folder:
            root = Path(temporary_folder)
            queue, run_folder, _ = self.make_queue(
                root, task_count=3, publish=False
            )
            run_list = root / "experiment" / "run_folders.txt"
            producer = {
                "cluster": "local",
                "slurm_job_id": "cpu-1",
                "worker_id": "cpu-1",
            }
            original_publisher = queue._publish_task_manifest
            calls = 0

            def interrupt_after_first_task(
                paths: QUEUE.TaskPaths, manifest: dict[str, Any]
            ) -> None:
                nonlocal calls
                calls += 1

                if calls == 2:
                    raise OSError("synthetic activation interruption")

                original_publisher(paths, manifest)

            with mock.patch.object(
                queue,
                "_publish_task_manifest",
                side_effect=interrupt_after_first_task,
            ):
                record = queue.publish_document(
                    1,
                    run_folder,
                    run_list,
                    producer,
                    published_epoch=90,
                )

            self.assertEqual(record["publication_state"], "committed")
            self.assertEqual(len(list(queue._iter_task_manifests())), 1)
            initial_status = queue.status(now_epoch=100)
            self.assertEqual(initial_status["task_count"], 3)
            self.assertEqual(initial_status["pending_tasks"], 1)
            document_status = queue.document_status(1)
            self.assertTrue(document_status["publication_committed"])
            self.assertEqual(document_status["expected_gpu_tasks"], 3)
            self.assertEqual(document_status["terminal_gpu_tasks"], 0)
            self.assertFalse(document_status["gpu_terminal"])

            reconciled = queue.reconcile_orphaned_tasks(producer, now_epoch=100)
            self.assertGreaterEqual(reconciled, 2)
            self.assertEqual(len(list(queue._iter_task_manifests())), 3)
            self.assertEqual(queue.status(now_epoch=100)["pending_tasks"], 3)

            claimed = {
                claim.task_id
                for index in range(3)
                if (
                    claim := queue.claim_next_task(
                        "gpsc7",
                        "a100",
                        "job-1",
                        f"worker-{index}",
                        now_epoch=101,
                    )
                )
            }
            self.assertEqual(len(claimed), 3)

    def test_document_status_retries_cross_version_publication_read(self) -> None:
        """A transient producer/publication mismatch waits for the writer."""

        with test_directory() as temporary_folder:
            queue, _, _ = self.make_queue(Path(temporary_folder))
            committed = queue._read_committed_document_publication(1)
            mismatch = QUEUE.PublicationConsistencyError(
                "synthetic cross-version publication read"
            )

            with mock.patch.object(
                queue,
                "_read_committed_document_publication",
                side_effect=[mismatch, committed],
            ) as reader:
                status = queue.document_status(1)

            self.assertEqual(reader.call_count, 2)
            self.assertTrue(status["publication_committed"])
            self.assertFalse(status["gpu_terminal"])

            with mock.patch.object(
                queue,
                "_read_committed_document_publication",
                side_effect=[mismatch, mismatch],
            ), self.assertRaises(QUEUE.PublicationConsistencyError):
                queue.document_status(1)

    def test_success_and_failure_publication_are_serialized(self) -> None:
        """A concurrent failure cannot overwrite a committed producer."""

        with test_directory() as temporary_folder:
            root = Path(temporary_folder)
            queue, run_folder, _ = self.make_queue(root, publish=False)
            run_list = root / "experiment" / "run_folders.txt"
            producer = {
                "cluster": "local",
                "slurm_job_id": "cpu-1",
                "worker_id": "cpu-1",
            }
            commit_started = threading.Event()
            release_commit = threading.Event()
            failure_done = threading.Event()
            thread_errors: list[Exception] = []
            failure_result: list[dict[str, Any]] = []
            original_writer = QUEUE.write_json_atomically

            def block_success_commit(
                path: Path,
                value: dict[str, Any],
                **kwargs: Any,
            ) -> None:
                if (
                    path == queue._producer_path(1)
                    and value.get("status") == "success"
                ):
                    commit_started.set()

                    if not release_commit.wait(timeout=5):
                        raise TimeoutError("test did not release producer commit")

                original_writer(path, value, **kwargs)

            def publish_success() -> None:
                try:
                    queue.publish_document(
                        1,
                        run_folder,
                        run_list,
                        producer,
                        published_epoch=90,
                    )
                except Exception as error:
                    thread_errors.append(error)

            def publish_failure() -> None:
                try:
                    failure_result.append(queue.record_producer_failure(
                        1,
                        run_folder,
                        "synthetic concurrent failure",
                        producer,
                        failed_epoch=91,
                    ))
                except Exception as error:
                    thread_errors.append(error)
                finally:
                    failure_done.set()

            with mock.patch.object(
                QUEUE,
                "write_json_atomically",
                side_effect=block_success_commit,
            ):
                success_thread = threading.Thread(target=publish_success)
                failure_thread = threading.Thread(target=publish_failure)
                success_thread.start()
                self.assertTrue(commit_started.wait(timeout=5))
                failure_thread.start()

                # The failure writer must wait for the success transaction.
                self.assertFalse(failure_done.wait(timeout=0.2))
                release_commit.set()
                success_thread.join(timeout=5)
                failure_thread.join(timeout=5)

            self.assertFalse(success_thread.is_alive())
            self.assertFalse(failure_thread.is_alive())
            self.assertEqual(thread_errors, [])
            self.assertEqual(failure_result[0]["status"], "success")
            committed = QUEUE.read_json_object(queue._producer_path(1))
            self.assertEqual(committed["status"], "success")
            self.assertEqual(committed["publication_state"], "committed")

    def test_heartbeat_recovers_after_one_transient_refresh_error(self) -> None:
        """One metadata error does not abandon a healthy inference claim."""

        with test_directory() as temporary_folder:
            queue, _, _ = self.make_queue(Path(temporary_folder))
            claim = queue.claim_next_task(
                "gpsc7", "a100", "job-1", "worker-1", now_epoch=100
            )
            assert claim
            heartbeat = QUEUE.LeaseHeartbeat(queue, claim)

            with mock.patch.object(
                queue,
                "refresh_lease",
                side_effect=[OSError("transient metadata error"), True],
            ):
                self.assertFalse(heartbeat._refresh_once(now_epoch=101))
                self.assertFalse(heartbeat.lost_claim.is_set())
                self.assertEqual(heartbeat.consecutive_refresh_failures, 1)
                self.assertTrue(heartbeat._refresh_once(now_epoch=102))

            self.assertFalse(heartbeat.lost_claim.is_set())
            self.assertEqual(heartbeat.consecutive_refresh_failures, 0)
            self.assertEqual(heartbeat.confirmed_lease_expires_epoch, 132)

    def test_heartbeat_stops_after_claim_owner_replacement(self) -> None:
        """A definitive owner mismatch still fences the original worker."""

        with test_directory() as temporary_folder:
            queue, _, _ = self.make_queue(Path(temporary_folder))
            claim = queue.claim_next_task(
                "gpsc7", "a100", "job-1", "worker-1", now_epoch=100
            )
            assert claim
            paths = queue.paths_for_task_id(claim.task_id)
            replacement = QUEUE.read_json_object(
                paths.claim_folder / "claim.json"
            )
            replacement["owner_token"] = "replacement-owner"
            QUEUE.write_json_atomically(
                paths.claim_folder / "claim.json", replacement
            )
            heartbeat = QUEUE.LeaseHeartbeat(queue, claim)

            self.assertFalse(heartbeat._refresh_once(now_epoch=101))
            self.assertTrue(heartbeat.lost_claim.is_set())
            self.assertEqual(
                heartbeat.last_refresh_error,
                "Claim ownership no longer matches",
            )

    def test_heartbeat_stops_when_transient_errors_reach_lease_expiry(self) -> None:
        """Transient retries remain bounded by the last confirmed lease."""

        with test_directory() as temporary_folder:
            queue, _, _ = self.make_queue(
                Path(temporary_folder), lease_seconds=2
            )
            claim = queue.claim_next_task(
                "gpsc7", "a100", "job-1", "worker-1", now_epoch=100
            )
            assert claim
            heartbeat = QUEUE.LeaseHeartbeat(queue, claim)

            with mock.patch.object(
                queue,
                "refresh_lease",
                side_effect=OSError("persistent metadata error"),
            ):
                self.assertFalse(heartbeat._refresh_once(now_epoch=101))
                self.assertFalse(heartbeat.lost_claim.is_set())
                self.assertFalse(heartbeat._refresh_once(now_epoch=102))

            self.assertTrue(heartbeat.lost_claim.is_set())
            self.assertEqual(heartbeat.consecutive_refresh_failures, 2)

    def test_repeated_document_publication_is_idempotent(self) -> None:
        """A producer retry does not replace stable task definitions."""

        with test_directory() as temporary_folder:
            root = Path(temporary_folder)
            queue, run_folder, tasks = self.make_queue(root, task_count=2)
            run_list = root / "experiment" / "run_folders.txt"
            second = queue.publish_document(
                1,
                run_folder,
                run_list,
                {
                    "cluster": "local",
                    "slurm_job_id": "cpu-2",
                    "worker_id": "cpu-2",
                },
                published_epoch=120,
            )

            self.assertEqual(second["task_count"], 2)
            self.assertEqual(queue.status(now_epoch=120)["task_count"], 2)
            first_task = queue.paths_for_task_id(second["task_ids"][0])
            manifest = QUEUE.read_json_object(first_task.task_manifest)
            self.assertEqual(manifest["published_epoch"], 90)

            queue.mark_production_complete(completed_epoch=121)
            after_close = queue.publish_document(
                1,
                run_folder,
                run_list,
                {
                    "cluster": "local",
                    "slurm_job_id": "cpu-3",
                    "worker_id": "cpu-3",
                },
                published_epoch=122,
            )
            self.assertEqual(after_close, second)

            task_path = run_folder / "picture_tasks.jsonl"
            changed_tasks = [dict(task) for task in tasks]
            changed_tasks[0]["output_language"] = "fr"
            task_path.write_text(
                "".join(json.dumps(task) + "\n" for task in changed_tasks),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError, "Committed document publication changed"
            ):
                queue.publish_document(
                    1,
                    run_folder,
                    run_list,
                    {
                        "cluster": "local",
                        "slurm_job_id": "cpu-4",
                        "worker_id": "cpu-4",
                    },
                    published_epoch=123,
                )

    def test_page_retry_does_not_duplicate_completed_gpu_work(self) -> None:
        """Republishing a checkpoint page retains one completed stable task."""

        with test_directory() as temporary_folder:
            root = Path(temporary_folder)
            queue, run_folder, tasks = self.make_queue(root, publish=False)
            run_list = root / "experiment" / "run_folders.txt"
            producer = {"cluster": "local", "worker_id": "cpu-1"}
            source_sha256 = "a" * 64
            first = queue.publish_page(
                1,
                run_folder,
                run_list,
                1,
                tasks,
                "/source/document.pdf",
                source_sha256,
                producer,
                published_epoch=90,
            )
            task_id = first["task_ids"][0]
            paths = queue.paths_for_task_id(task_id)
            QUEUE.write_json_atomically(paths.terminal_marker, {
                "task_id": task_id,
                "status": "success",
                "completed_epoch": 100,
            })
            paths.pending_marker.rmdir()

            second = queue.publish_page(
                1,
                run_folder,
                run_list,
                1,
                tasks,
                "/source/document.pdf",
                source_sha256,
                {"cluster": "local", "worker_id": "cpu-retry"},
                published_epoch=110,
            )

            self.assertEqual(second["task_ids"], [task_id])
            self.assertEqual(queue.status(now_epoch=110)["task_count"], 1)
            self.assertTrue(paths.terminal_marker.is_file())
            self.assertFalse(paths.pending_marker.exists())
            queue.publish_page(
                1,
                run_folder,
                run_list,
                2,
                [],
                "/source/document.pdf",
                source_sha256,
                producer,
                published_epoch=111,
            )
            closed = queue.close_producer(1, page_count=2, closed_epoch=120)
            self.assertTrue(closed["producer_closed"])
            self.assertEqual(
                closed["declared_page_task_ids"],
                {"1": [task_id], "2": []},
            )

    def test_stable_task_id_uses_content_and_model_identity(self) -> None:
        with test_directory() as temporary_folder:
            root = Path(temporary_folder)
            queue, run_folder, tasks = self.make_queue(root, publish=False)
            task = tasks[0]
            baseline = queue.stable_task_id(1, run_folder, task, "a" * 64)
            variants = []
            for field, value in (
                ("page_number", 2),
                ("task_type", "photograph"),
                ("model_id", "different-model"),
                ("prompt_version", "different-prompt"),
            ):
                changed = {**task, field: value}
                variants.append(
                    queue.stable_task_id(1, run_folder, changed, "a" * 64)
                )
            variants.append(
                queue.stable_task_id(1, run_folder, task, "b" * 64)
            )
            Path(task["image"]).write_bytes(b"different image")
            variants.append(
                queue.stable_task_id(1, run_folder, task, "a" * 64)
            )

            self.assertEqual(len(set([baseline, *variants])), len(variants) + 1)

    def test_completed_task_is_never_claimed_again(self) -> None:
        """A published success takes precedence over queue state."""

        with test_directory() as temporary_folder:
            queue, _, tasks = self.make_queue(Path(temporary_folder))
            claim = queue.claim_next_task(
                "gpsc7", "a100", "job-1", "worker-1", now_epoch=100
            )
            self.assertIsNotNone(claim)
            assert claim
            final_output = Path(tasks[0]["output_folder"])
            temporary_output = final_output.parent / "temporary-result"
            self.make_success_result(temporary_output, tasks[0])
            terminal = queue.complete_claim_success(
                claim,
                temporary_output,
                {"inference_seconds": 4.5, "attempt_runtime_seconds": 5.0},
                completed_epoch=110,
            )
            queue.mark_production_complete(completed_epoch=111)

            self.assertEqual(terminal["status"], "success")
            self.assertTrue(final_output.is_dir())
            self.assertIsNone(
                queue.claim_next_task(
                    "gpsc5", "v100", "job-2", "worker-2", now_epoch=112
                )
            )
            status = queue.status(now_epoch=112)
            self.assertTrue(status["complete"])
            self.assertEqual(status["successful_tasks"], 1)

    def test_queue_rejects_current_result_with_wrong_prompt(self) -> None:
        with test_directory() as temporary_folder:
            queue, _, tasks = self.make_queue(Path(temporary_folder))
            output = Path(tasks[0]["output_folder"])
            self.make_success_result(output, tasks[0])
            metadata_path = output / "granite_metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata.update({
                "schema_version": "picture-result-2.1",
                "prompt_versions": ["granite-photograph-2"],
            })
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

            self.assertFalse(queue.result_is_successful(output, tasks[0]))

    def test_maximum_attempt_failure_is_terminal(self) -> None:
        """Repeated inference errors stop at the configured attempt bound."""

        with test_directory() as temporary_folder:
            queue, _, tasks = self.make_queue(
                Path(temporary_folder), max_attempts=2
            )
            first = queue.claim_next_task(
                "gpsc5", "v100", "job-1", "worker-1", now_epoch=100
            )
            assert first
            first_result = queue.complete_claim_failure(
                first, RuntimeError("first failure"), completed_epoch=101
            )
            second = queue.claim_next_task(
                "gpsc7", "a100", "job-2", "worker-2", now_epoch=102
            )
            assert second
            second_result = queue.complete_claim_failure(
                second, RuntimeError("second failure"), completed_epoch=103
            )
            queue.mark_production_complete(completed_epoch=104)

            self.assertEqual(first_result["status"], "retry_pending")
            self.assertEqual(second_result["status"], "failed")
            self.assertIsNone(
                queue.claim_next_task(
                    "gpsc5", "v100", "job-3", "worker-3", now_epoch=105
                )
            )
            self.assertEqual(queue.status(now_epoch=105)["failed_tasks"], 1)
            failure_metadata = QUEUE.read_json_object(
                Path(tasks[0]["output_folder"]) / "granite_metadata.json"
            )
            self.assertEqual(failure_metadata["status"], "failed")
            self.assertEqual(failure_metadata["attempt"], 2)

    def test_exhausted_task_with_held_lock_is_skipped_not_fatal(self) -> None:
        with test_directory() as temporary_folder:
            queue, _, _ = self.make_queue(
                Path(temporary_folder), max_attempts=2
            )
            first = queue.claim_next_task(
                "gpsc7", "a100", "job-1", "worker-1", now_epoch=100
            )
            assert first
            queue.complete_claim_failure(
                first, RuntimeError("first failure"), completed_epoch=101
            )
            manifest = queue.claim_task_manifest(first)
            paths = queue.task_paths(
                int(manifest["document_index"]), first.task_id
            )
            queue.configuration = dataclasses.replace(
                queue.configuration, max_attempts=1
            )
            paths.publication_lock.mkdir()

            skipped = queue.claim_next_task(
                "gpsc7", "a100", "job-2", "worker-2", now_epoch=102
            )

            self.assertIsNone(skipped)
            self.assertFalse(paths.claim_folder.exists())
            self.assertFalse(paths.terminal_marker.exists())

            paths.publication_lock.rmdir()
            self.assertIsNone(queue.claim_next_task(
                "gpsc7", "a100", "job-2", "worker-2", now_epoch=103
            ))
            self.assertTrue(paths.terminal_marker.exists())

    def test_nonretryable_failure_is_terminal_on_first_attempt(self) -> None:
        """Configuration failures do not repeat under identical conditions."""

        with test_directory() as temporary_folder:
            queue, _, tasks = self.make_queue(
                Path(temporary_folder), max_attempts=3
            )
            claim = queue.claim_next_task(
                "gpsc7", "a100", "job-1", "worker-1", now_epoch=100
            )
            assert claim
            result = queue.complete_claim_failure(
                claim,
                ModuleNotFoundError("No module named 'chandra'"),
                completed_epoch=101,
                retryable=False,
            )

            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["attempt"], 1)
            self.assertFalse(result["retryable"])
            self.assertIsNone(
                queue.claim_next_task(
                    "gpsc7", "a100", "job-2", "worker-2", now_epoch=102
                )
            )
            failure_metadata = QUEUE.read_json_object(
                Path(tasks[0]["output_folder"]) / "granite_metadata.json"
            )
            self.assertFalse(failure_metadata["retryable"])

    def test_retry_prefers_another_healthy_worker(self) -> None:
        with test_directory() as temporary_folder:
            queue, _, _ = self.make_queue(Path(temporary_folder))
            first = queue.claim_next_task(
                "gpsc5", "v100", "job-1", "worker-1", now_epoch=100
            )
            assert first is not None
            queue.complete_claim_failure(
                first, RuntimeError("connection failed"), completed_epoch=101
            )

            same_worker = queue.claim_next_task(
                "gpsc5", "v100", "job-1", "worker-1", now_epoch=102
            )
            alternate_worker = queue.claim_next_task(
                "gpsc7", "a100", "job-2", "worker-2", now_epoch=102
            )

            self.assertIsNone(same_worker)
            self.assertIsNotNone(alternate_worker)

    def test_existing_success_wins_during_stale_recovery(self) -> None:
        """Recovery recognizes a result published before a worker crash."""

        with test_directory() as temporary_folder:
            queue, _, tasks = self.make_queue(
                Path(temporary_folder), lease_seconds=2
            )
            claim = queue.claim_next_task(
                "gpsc5", "v100", "job-1", "worker-1", now_epoch=100
            )
            assert claim
            self.make_success_result(Path(tasks[0]["output_folder"]), tasks[0])
            recovered = queue.recover_expired_claims(
                {
                    "cluster": "gpsc7",
                    "gpu_target": "a100",
                    "slurm_job_id": "job-2",
                    "worker_id": "worker-2",
                },
                now_epoch=103,
            )

            self.assertEqual(recovered, 1)
            status = queue.status(now_epoch=103)
            self.assertEqual(status["successful_tasks"], 1)
            self.assertEqual(status["pending_tasks"], 0)
            self.assertEqual(status["active_claims"], 0)

    def test_no_worker_path_terminalizes_pending_and_claimed_tasks(self) -> None:
        """Both failed pool submissions still produce terminal queue state."""

        with test_directory() as temporary_folder:
            queue, _, _ = self.make_queue(Path(temporary_folder), task_count=2)
            claim = queue.claim_next_task(
                "gpsc5", "v100", "job-1", "worker-1", now_epoch=100
            )
            self.assertIsNotNone(claim)
            queue.mark_production_complete(completed_epoch=101)
            result = queue.fail_open_tasks(
                "No GPU worker pool was submitted successfully"
            )

            self.assertTrue(result["complete"])
            self.assertEqual(result["failed_tasks"], 2)
            self.assertEqual(result["pending_tasks"], 0)
            self.assertEqual(result["active_claims"], 0)

    def test_fail_open_can_terminalize_one_model_family(self) -> None:
        """An exhausted Chandra pool does not fail pending Granite work."""

        with test_directory() as temporary_folder:
            root = Path(temporary_folder)
            queue, run_folder, _ = self.make_queue(
                root, publish=False
            )
            source = run_folder / "source.pdf"
            source.write_bytes(b"pdf")
            image = run_folder / "assets" / "chandra-page.png"
            image.write_bytes(b"png")
            (run_folder / "chandra").mkdir()
            task = {
                "schema_version": ROUTING.CHANDRA_TASK_SCHEMA_VERSION,
                "task_type": "chandra_ocr",
                "source_run_folder": str(run_folder.resolve()),
                "source_pdf": str(source.resolve()),
                "page_number": 2,
                "image": str(image.resolve()),
                "output_folder": str(
                    (run_folder / "chandra" / "page_002").resolve()
                ),
                "prompt_name": "ocr_layout",
                "prompt_version": "chandra-packaged-ocr-layout-1",
                "dpi": 200,
                "max_tokens": 12_384,
                "temperature": 0,
                "top_p": 0.1,
                "priority": "quality_fallback",
                "route_class": "printed_scan",
                "expected_language": "unknown",
                "formula_region_hints": [],
            }
            (run_folder / "chandra_tasks.jsonl").write_text(
                json.dumps(task) + "\n", encoding="utf-8"
            )
            queue.publish_document(
                1,
                run_folder,
                root / "experiment" / "run_folders.txt",
                {"cluster": "local", "worker_id": "cpu-1"},
                published_epoch=90,
            )
            queue.mark_production_complete(completed_epoch=101)

            result = queue.fail_open_tasks(
                "Chandra worker replacement limit exhausted",
                {"chandra_ocr"},
            )

            self.assertFalse(result["complete"])
            self.assertEqual(result["failed_tasks"], 1)
            self.assertEqual(
                result["nonterminal_task_type_counts"], {"chart": 1}
            )
            final = queue.fail_open_tasks(
                "Granite worker replacement limit exhausted",
                {"chart", "photograph"},
            )
            self.assertTrue(final["complete"])
            self.assertEqual(final["failed_tasks"], 2)

    def test_empty_queue_waits_for_production_complete(self) -> None:
        """No pictures is terminal only after all CPU producers are done."""

        with test_directory() as temporary_folder:
            queue, _, _ = self.make_queue(
                Path(temporary_folder), task_count=0
            )

            self.assertFalse(queue.status(now_epoch=100)["complete"])
            marker = queue.mark_production_complete(completed_epoch=101)
            self.assertEqual(marker["published_task_count"], 0)
            self.assertTrue(queue.status(now_epoch=101)["complete"])

    def test_worker_initialization_failure_does_not_claim_tasks(self) -> None:
        """An invalid GPU environment rejects the worker, not queue tasks."""

        class FakeQueue:
            def __init__(self, root: Path) -> None:
                self.stop_path = root / "stop.json"
                self.claim_calls = 0
                self.records: list[dict[str, Any]] = []

            def write_worker_record(
                self, _worker_id: str, record: dict[str, Any]
            ) -> None:
                self.records.append(dict(record))

            def claim_next_task(self, *_args: Any, **_kwargs: Any) -> None:
                self.claim_calls += 1
                return None

        class FailingPipeline:
            @staticmethod
            def load_granite_model(_model_id: str) -> dict[str, Any]:
                raise RuntimeError("unsupported allocated GPU")

        with test_directory() as temporary_folder:
            root = Path(temporary_folder)
            queue = FakeQueue(root)
            args = argparse.Namespace(
                queue_root=root / "gpu-queue",
                worker_id="gpsc5-v100-1-0",
                cluster="gpsc5",
                gpu_target="v100",
                slurm_job_id="1",
                slurm_array_task_id="0",
                worker_deadline_epoch=QUEUE.epoch_now() + 300,
                max_tasks=10,
                idle_seconds=1,
                model_id="synthetic/model",
                output_language="auto",
            )

            with (
                mock.patch.object(
                    QUEUE.GpuTaskQueue, "open", return_value=queue
                ),
                mock.patch.object(
                    QUEUE, "load_pipeline_module", return_value=FailingPipeline()
                ),
                mock.patch.object(QUEUE.signal, "signal"),
            ):
                result = QUEUE.worker_process(args)

            self.assertEqual(result, 1)
            self.assertEqual(queue.claim_calls, 0)
            self.assertEqual(queue.records[-1]["status"], "failed")
            self.assertEqual(queue.records[-1]["client_concurrency"], 1)
            self.assertEqual(queue.records[-1]["caller_index"], 0)
            self.assertEqual(
                queue.records[-1]["exit_reason"],
                "model_initialization_failed",
            )
            self.assertEqual(
                queue.records[-1]["initialization_error"]["error_type"],
                "RuntimeError",
            )

    def test_cuda_validation_accepts_an_a100_only_pytorch_build(self) -> None:
        """An A100 worker does not require unused V100 kernels."""

        class FakeCuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def get_device_capability(_device: int) -> tuple[int, int]:
                return 8, 0

            @staticmethod
            def get_arch_list() -> list[str]:
                return ["sm_80", "sm_86"]

            @staticmethod
            def get_device_name(_device: int) -> str:
                return "Synthetic A100"

        class FakeTorch:
            cuda = FakeCuda()

        pipeline = QUEUE.load_pipeline_module()
        self.assertEqual(
            pipeline.validate_cuda_architecture(FakeTorch()),
            "sm_80",
        )

    def test_cuda_validation_rejects_an_unsupported_allocated_gpu(self) -> None:
        """Architecture validation remains strict for the current device."""

        class FakeCuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def get_device_capability(_device: int) -> tuple[int, int]:
                return 7, 0

            @staticmethod
            def get_arch_list() -> list[str]:
                return ["sm_80"]

            @staticmethod
            def get_device_name(_device: int) -> str:
                return "Synthetic V100"

        class FakeTorch:
            cuda = FakeCuda()

        pipeline = QUEUE.load_pipeline_module()

        with self.assertRaisesRegex(RuntimeError, "sm_70"):
            pipeline.validate_cuda_architecture(FakeTorch())

    def test_scale_scripts_stream_gpu_and_document_finalization(self) -> None:
        """GPU and bounded finalization submission both start before barriers."""

        repository_root = SCRIPT_FOLDER.parents[3]
        coordinator = (
            repository_root
            / "slurm"
            / "scale-experiment"
            / "run_multicluster_coordinator.sh"
        ).read_text(encoding="utf-8")
        cpu_worker = (
            repository_root
            / "slurm"
            / "scale-experiment"
            / "run_scale_cpu_array.sh"
        ).read_text(encoding="utf-8")
        gpu_worker = (
            repository_root
            / "slurm"
            / "scale-experiment"
            / "run_shared_gpu_worker.sh"
        ).read_text(encoding="utf-8")

        first_pool_submission = coordinator.index(
            "submit_gpu_pool",
            coordinator.index("GPU_POOL_SUBMISSIONS="),
        )
        coordination_loop = coordinator.index("while true", coordinator.index("CPU_CLOSED=0"))
        readiness_reconciliation = coordinator.index(
            '"$FINALIZATION_QUEUE_SCRIPT" reconcile'
        )
        bounded_submission = coordinator.index("plan-batch")
        bounded_submission_call = coordinator.index(
            "submit_ready_batches", coordination_loop
        )
        queue_publication = cpu_worker.index("close-producer")
        cpu_status_publication = cpu_worker.index(
            'mv -- "$temporary_status" "$status_file"'
        )

        self.assertLess(first_pool_submission, coordination_loop)
        self.assertGreater(readiness_reconciliation, coordination_loop)
        self.assertLess(bounded_submission, coordination_loop)
        self.assertGreater(bounded_submission_call, coordination_loop)
        self.assertLess(queue_publication, cpu_status_publication)
        self.assertIn('export DOCUMENT_INDEX="$SAMPLE_NUMBER"', cpu_worker)
        self.assertIn('export PRODUCER_WORKER_ID="$PRODUCER_ID"', cpu_worker)
        self.assertIn("GPU_POOL_SUBMISSIONS == 0", coordinator)
        self.assertIn(
            "EXTERNAL_CHANDRA_SERVICES == 0 && \\",
            coordinator,
        )
        self.assertIn(
            "cancel_and_settle_jobs '^(gpu_worker_|chandra_worker$)'",
            coordinator,
        )
        self.assertIn("'^finalize_batch_'", coordinator)
        cleanup_marker = coordinator.index('cleanup_file="$cleanup_folder/$job_id"')
        exact_cancel = coordinator.index('scancel -M "$cluster" "$job_id"')
        self.assertLess(cleanup_marker, exact_cancel)
        self.assertIn('status_value="expected_cleanup"', gpu_worker)
        requeue_check = coordinator.index("now >= REQUEUE_EPOCH")
        self.assertGreater(requeue_check, coordination_loop)
        self.assertIn("checkpoint_and_requeue", coordinator[requeue_check:])
        self.assertIn('scontrol requeue "$SLURM_JOB_ID"', coordinator)
        self.assertIn("coordinator_interrupted.json", coordinator)
        self.assertIn("mark_coordinator_interrupted", coordinator)
        self.assertIn("assert_coordinator_ownership", coordinator)
        self.assertIn(
            'COORDINATOR_JOB_ID="${SLURM_JOB_ID:-manual-${BASHPID}}"',
            coordinator,
        )
        self.assertIn('"$(<"$COORDINATOR_LEASE/job_id")" == "$COORDINATOR_JOB_ID"', coordinator)
        self.assertIn('printf \'%s\\n\' "$COORDINATOR_JOB_ID"', coordinator)
        self.assertIn("recover_reserved_job_id", coordinator)
        self.assertIn("confirmed_absent", coordinator)
        self.assertIn("unavailable", coordinator)
        self.assertIn("squeue_ok == 1 && sacct_ok == 1", coordinator)
        self.assertIn(
            'SACCT_STARTTIME="$(date -d "@$SUBMITTED_EPOCH"',
            coordinator,
        )
        self.assertIn('--starttime="$SACCT_STARTTIME"', coordinator)
        self.assertNotIn('--starttime="$SUBMITTED_EPOCH"', coordinator)
        self.assertGreaterEqual(
            coordinator.count("heartbeat_coordinator_lease"), 4
        )
        self.assertIn("record_queue_snapshot", coordinator)
        self.assertIn("QUEUE_SNAPSHOT_SECONDS", coordinator)
        self.assertNotIn("2>/dev/null || true", coordinator[coordinator.index("recover_reserved_job_id"):coordinator.index("record_recovered_job")])
        self.assertIn("start-submission", coordinator)
        self.assertIn("expected-cleanup/$job_id", coordinator)
        self.assertIn("--format=JobID,JobIDRaw,JobName,State", coordinator)
        self.assertIn("submit_completed_gpu_continuations", coordinator)
        self.assertIn("max_tasks|worker_deadline", coordinator)
        self.assertIn("gpu_exhaustion_recorded", coordinator)
        self.assertIn('gpu_jobs_are_live "$model_kind"', coordinator)
        self.assertIn("--task-type chart --task-type photograph", coordinator)
        self.assertIn("--task-type chandra_ocr", coordinator)
        self.assertIn("record_gpu_exhaustion granite initial-submission", coordinator)
        self.assertIn("MODEL_ENDPOINT=$selected_endpoint", coordinator)
        self.assertIn("replacement_endpoint", coordinator)
        self.assertIn(
            "generic-job:ubuntu24.04",
            coordinator,
        )
        self.assertNotIn("cpu_deadline_missing_producer_status", coordinator)
        self.assertNotIn("coordinator_gpu_deadline", coordinator)
        self.assertNotIn("fail-open-documents", coordinator)
        normal_completion = coordinator.index(
            '"$FINALIZATION_QUEUE_ROOT" --complete-only; then'
        )
        normal_completion_end = coordinator.index("\n    fi", normal_completion)
        normal_block = coordinator[normal_completion:normal_completion_end]
        self.assertIn("settle_recorded_jobs '^finalize_batch_'", normal_block)
        self.assertNotIn("cancel_and_settle_jobs", normal_block)
        self.assertIn(
            "if settle_recorded_jobs '^finalize_batch_'", normal_block
        )
        self.assertIn("release-submission", coordinator)
        self.assertIn("write-failure-report", coordinator)
        self.assertNotIn("build_picture_task_shards.py", coordinator)


if __name__ == "__main__":
    unittest.main()
