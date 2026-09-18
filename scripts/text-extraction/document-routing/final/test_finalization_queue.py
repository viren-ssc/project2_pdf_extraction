"""Focused tests for document-specific finalization readiness and claims."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any


SCRIPT_FOLDER = Path(__file__).resolve().parent

if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

import finalization_queue as FINAL  # noqa: E402
import gpu_task_queue as GPU  # noqa: E402


class FinalizationQueueTests(unittest.TestCase):
    """Verify readiness isolation, leases, retries, and bounded batches."""

    def make_queues(
        self,
        root: Path,
        task_counts: tuple[int, ...],
        lease_seconds: int = 30,
        publish: bool = True,
    ) -> tuple[GPU.GpuTaskQueue, FINAL.FinalizationQueue, list[Path], Path]:
        """Create committed synthetic documents and both shared queues."""

        experiment = root / "experiment"
        output_root = root / "outputs"
        experiment.mkdir()
        run_folders: list[Path] = []

        for document_index, task_count in enumerate(task_counts, start=1):
            run_folder = output_root / f"scale_{document_index:06d}_document"
            (run_folder / "assets").mkdir(parents=True)
            (run_folder / "charts").mkdir()
            (run_folder / "document.md").write_text("Document\n", encoding="utf-8")
            (run_folder / "routing_manifest.json").write_text(
                json.dumps({"source_pdf": f"/public/{document_index}.pdf"}),
                encoding="utf-8",
            )
            tasks: list[dict[str, Any]] = []

            for picture_number in range(1, task_count + 1):
                image = run_folder / "assets" / f"picture_{picture_number}.png"
                image.write_bytes(b"synthetic")
                tasks.append({
                    "schema_version": "picture-task-2.0",
                    "task_type": "chart",
                    "source_run_folder": str(run_folder.resolve()),
                    "page_number": 1,
                    "picture_number": picture_number,
                    "classification": "bar_chart",
                    "classification_confidence": 0.9,
                    "image": str(image.resolve()),
                    "output_folder": str(
                        (run_folder / "charts" / f"chart_{picture_number}").resolve()
                    ),
                    "expected_output_language": "en",
                    "language_detection": {"language": "en"},
                })

            (run_folder / "picture_tasks.jsonl").write_text(
                "".join(json.dumps(task) + "\n" for task in tasks),
                encoding="utf-8",
            )
            run_folders.append(run_folder)

        run_list = experiment / "run_folders.txt"
        run_list.write_text(
            "".join(f"{folder.resolve()}\n" for folder in run_folders),
            encoding="utf-8",
        )
        gpu = GPU.GpuTaskQueue.initialize(
            experiment / "gpu-queue",
            experiment,
            output_root,
            "scale",
            expected_producers=len(task_counts),
            max_attempts=3,
            lease_seconds=lease_seconds,
        )

        if publish:
            for document_index, run_folder in enumerate(run_folders, start=1):
                gpu.publish_document(
                    document_index,
                    run_folder,
                    run_list,
                    {"cluster": "local", "worker_id": f"cpu-{document_index}"},
                    published_epoch=100 + document_index,
                )

        final = FINAL.FinalizationQueue.initialize(
            experiment / "finalize-queue",
            experiment / "gpu-queue",
            run_list,
            expected_documents=len(task_counts),
            batch_documents=2,
            lease_seconds=lease_seconds,
            max_attempts=2,
            submission_lease_seconds=60,
        )
        return gpu, final, run_folders, run_list

    @staticmethod
    def finish_gpu_document(
        gpu: GPU.GpuTaskQueue,
        document_index: int,
        failed: bool = False,
        completed_epoch: int = 150,
    ) -> None:
        """Write valid terminal markers for every task in one publication."""

        status = gpu.document_status(document_index)

        for task_id in gpu._read_committed_producer(document_index)["task_ids"]:
            paths = gpu.paths_for_task_id(task_id)
            GPU.write_json_atomically(
                paths.terminal_marker,
                {
                    "task_id": task_id,
                    "status": "failed" if failed else "success",
                    "completed_epoch": completed_epoch,
                },
            )

    def test_zero_picture_document_ready_after_commit(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _, final, _, _ = self.make_queues(Path(folder), (0,))
            ready = final.reconcile_document(1, now_epoch=120)
            self.assertIsNotNone(ready)
            self.assertEqual(ready["readiness_reason"], "cpu_publication_committed_zero_gpu_tasks")

    def test_pending_gpu_document_is_not_ready(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _, final, _, _ = self.make_queues(Path(folder), (1,))
            self.assertIsNone(final.reconcile_document(1, now_epoch=120))

    def test_streamed_zero_task_page_waits_for_producer_closure(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            gpu, final, run_folders, run_list = self.make_queues(root, (0,))
            producer_path = gpu._producer_path(1)
            publication_path = gpu._document_publication_path(1)
            producer_path.unlink()
            publication_path.unlink()
            gpu.publish_page(
                1,
                run_folders[0],
                run_list,
                1,
                [],
                "/public/1.pdf",
                "b" * 64,
                {"cluster": "local", "worker_id": "cpu-retry"},
                published_epoch=110,
            )

            self.assertIsNone(final.reconcile_document(1, now_epoch=120))
            gpu.close_producer(1, page_count=1, closed_epoch=130)
            ready = final.reconcile_document(1, now_epoch=140)

            self.assertIsNotNone(ready)
            self.assertEqual(ready["expected_gpu_tasks"], 0)

    def test_terminal_streamed_task_waits_for_producer_closure(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            gpu, final, run_folders, run_list = self.make_queues(
                root, (1,), publish=False
            )
            tasks = gpu._read_document_tasks(run_folders[0])
            publication = gpu.publish_page(
                1,
                run_folders[0],
                run_list,
                1,
                tasks,
                "/public/1.pdf",
                "c" * 64,
                {"cluster": "local", "worker_id": "cpu-1"},
                published_epoch=110,
            )
            task_id = publication["task_ids"][0]
            GPU.write_json_atomically(
                gpu.paths_for_task_id(task_id).terminal_marker,
                {
                    "task_id": task_id,
                    "status": "success",
                    "completed_epoch": 120,
                },
            )

            self.assertTrue(gpu.document_status(1)["gpu_terminal"])
            self.assertIsNone(final.reconcile_document(1, now_epoch=125))
            gpu.close_producer(1, page_count=1, closed_epoch=130)
            ready = final.reconcile_document(1, now_epoch=140)

            self.assertIsNotNone(ready)
            self.assertEqual(ready["successful_gpu_tasks"], 1)

    def test_document_ready_after_all_gpu_tasks_succeed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            gpu, final, _, _ = self.make_queues(Path(folder), (2,))
            self.finish_gpu_document(gpu, 1)
            ready = final.reconcile_document(1, now_epoch=160)
            self.assertEqual(ready["successful_gpu_tasks"], 2)
            self.assertEqual(ready["readiness_reason"], "gpu_tasks_succeeded")

    def test_pipeline_incomplete_exit_zero_retries_finalization(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            gpu, final, _, _ = self.make_queues(Path(folder), (1,))
            self.finish_gpu_document(gpu, 1, failed=True)
            ready = final.reconcile_document(1, now_epoch=160)
            self.assertEqual(ready["terminally_failed_gpu_tasks"], 1)
            self.assertEqual(ready["readiness_reason"], "gpu_tasks_terminal_with_failures")
            claim = final.claim_document(
                1,
                {"cluster": "gpsc5", "worker_id": "final"},
                now_epoch=161,
            )
            retry = final.complete_claim(
                claim, True, False, None, now_epoch=162
            )
            self.assertEqual(retry["terminal_status"], "retry_pending")
            self.assertTrue(retry["command_success"])
            self.assertEqual(retry["outcome"], "pipeline_incomplete")
            self.assertFalse(retry["pipeline_complete"])
            self.assertIn("pipeline_complete=true", retry["error"])
            self.assertIn("terminally_failed_gpu_tasks=1", retry["error"])

            self.assertIsNone(final.plan_batch("gpsc5", 1, now_epoch=163))
            batch = final.plan_batch("gpsc6", 1, now_epoch=163)
            self.assertIsNotNone(batch)
            assert batch is not None
            self.assertEqual(batch["document_indices"], [1])

    def test_heartbeat_renews_claim_and_filesystem_lock(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _, final, _, _ = self.make_queues(Path(folder), (0,))
            final.reconcile_all(now_epoch=100)
            claim = final.claim_document(1, {"worker_id": "a"}, now_epoch=101)

            refreshed = final.refresh_claim(claim, now_epoch=110)

            self.assertEqual(refreshed["heartbeat_epoch"], 110)
            self.assertEqual(refreshed["lease_expires_epoch"], 140)
            self.assertTrue(final.paths(1).filesystem_lock.is_dir())

    def test_infrastructure_abandon_does_not_consume_command_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _, final, _, _ = self.make_queues(Path(folder), (0,))
            final.reconcile_all(now_epoch=100)
            first = final.claim_document(1, {"worker_id": "a"}, now_epoch=101)
            abandoned = final.abandon_claim(
                first, "node loss", now_epoch=102
            )
            second = final.claim_document(
                1,
                {
                    "cluster": "gpsc6",
                    "slurm_job_id": "456",
                    "worker_id": "b",
                },
                now_epoch=103,
            )

            self.assertEqual(abandoned["terminal_status"], "retry_pending")
            self.assertEqual(first["attempt"], 1)
            self.assertEqual(second["attempt"], 1)

    def test_one_document_does_not_wait_for_another(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _, final, _, _ = self.make_queues(Path(folder), (0, 1))
            final.reconcile_all(now_epoch=130)
            self.assertTrue(final.paths(1).pending_marker.is_dir())
            self.assertFalse(final.paths(2).pending_marker.exists())

    def test_repeated_reconciliation_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _, final, _, _ = self.make_queues(Path(folder), (0,))
            first = final.reconcile_all(now_epoch=130)
            second = final.reconcile_all(now_epoch=140)
            self.assertEqual(first["new_ready_tasks"], 1)
            self.assertEqual(second["new_ready_tasks"], 0)
            self.assertEqual(second["ready_documents"], 1)

    def test_atomic_claim_allows_one_concurrent_owner(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _, final, _, _ = self.make_queues(Path(folder), (0,))
            final.reconcile_all(now_epoch=130)
            claims: list[dict[str, Any] | None] = []

            def claim(worker: str) -> None:
                claims.append(final.claim_document(
                    1,
                    {"cluster": "local", "worker_id": worker},
                    now_epoch=140,
                ))

            threads = [threading.Thread(target=claim, args=(name,)) for name in ("a", "b")]

            for thread in threads:
                thread.start()

            for thread in threads:
                thread.join()

            self.assertEqual(sum(claim is not None for claim in claims), 1)

    def test_expired_claim_is_recovered(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _, final, _, _ = self.make_queues(Path(folder), (0,), lease_seconds=2)
            final.reconcile_all(now_epoch=100)
            first = final.claim_document(1, {"worker_id": "a"}, now_epoch=101)
            second = final.claim_document(1, {"worker_id": "b"}, now_epoch=104)
            self.assertIsNotNone(first)
            self.assertIsNotNone(second)
            self.assertEqual(second["attempt"], 1)

    def test_successful_finalization_is_never_repeated(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _, final, _, _ = self.make_queues(Path(folder), (0,))
            final.reconcile_all(now_epoch=100)
            claim = final.claim_document(1, {"worker_id": "a"}, now_epoch=101)
            final.complete_claim(claim, True, True, None, now_epoch=102)
            self.assertIsNone(
                final.claim_document(1, {"worker_id": "b"}, now_epoch=200)
            )

    def test_bounded_batch_and_submission_failure_retry(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _, final, _, _ = self.make_queues(Path(folder), (0, 0, 0))
            final.reconcile_all(now_epoch=100)
            batch = final.plan_batch("gpsc5", 2, now_epoch=101)
            self.assertEqual(batch["task_count"], 2)
            final.record_submission(
                batch["reservation_id"], False, None, "sbatch_failed", now_epoch=102
            )
            retry = final.plan_batch("gpsc6", 2, now_epoch=103)
            self.assertEqual(retry["task_count"], 2)

    def test_submitted_reservation_does_not_expire_while_job_is_live(self) -> None:
        """A submitted array remains reserved until explicitly reported ended."""

        with tempfile.TemporaryDirectory() as folder:
            _, final, _, _ = self.make_queues(Path(folder), (0,))
            final.reconcile_all(now_epoch=100)
            batch = final.plan_batch("gpsc5", 1, now_epoch=101)
            final.record_submission(
                batch["reservation_id"], True, "123", None, now_epoch=102
            )
            self.assertIsNone(final.plan_batch("gpsc6", 1, now_epoch=1000))
            final.release_submission(
                batch["reservation_id"], "job_ended", now_epoch=1001
            )
            retry = final.plan_batch("gpsc6", 1, now_epoch=1002)
            self.assertEqual(retry["document_indices"], [1])

    def test_ended_older_batch_preserves_newer_submission(self) -> None:
        """Late cleanup for batch A cannot release batch B's reservation."""

        with tempfile.TemporaryDirectory() as folder:
            _, final, _, _ = self.make_queues(Path(folder), (0,))
            final.reconcile_all(now_epoch=100)
            batch_a = final.plan_batch("gpsc5", 1, now_epoch=101)
            final.record_submission(
                batch_a["reservation_id"], True, "123", None, now_epoch=102
            )
            claim = final.claim_document(
                1, {"worker_id": "batch-a"}, now_epoch=103
            )
            final.complete_claim(
                claim, False, None, "retry", now_epoch=104
            )
            batch_b = final.plan_batch("gpsc6", 1, now_epoch=105)
            final.record_submission(
                batch_b["reservation_id"], True, "456", None, now_epoch=106
            )

            released = final.release_submission(
                batch_a["reservation_id"], "older_job_ended", now_epoch=107
            )
            current = FINAL.read_json_object(
                final.paths(1).submission_claim / "submission.json"
            )

            self.assertEqual(released["released_documents"], 0)
            self.assertEqual(released["preserved_newer_reservations"], 1)
            self.assertEqual(current["reservation_id"], batch_b["reservation_id"])
            self.assertIsNone(final.plan_batch("gpsc7", 1, now_epoch=108))

    def test_maximum_attempt_failure_is_terminal(self) -> None:
        """Only the last failed command attempt becomes terminal."""

        with tempfile.TemporaryDirectory() as folder:
            _, final, _, _ = self.make_queues(Path(folder), (0,))
            final.reconcile_all(now_epoch=100)
            first = final.claim_document(1, {"worker_id": "a"}, now_epoch=101)
            retry = final.complete_claim(
                first, False, None, "first failure", now_epoch=102
            )
            self.assertEqual(retry["terminal_status"], "retry_pending")
            second = final.claim_document(1, {"worker_id": "b"}, now_epoch=103)
            terminal = final.complete_claim(
                second, False, None, "second failure", now_epoch=104
            )
            self.assertEqual(terminal["terminal_status"], "failed")
            self.assertEqual(terminal["cluster"], "gpsc6")
            self.assertEqual(terminal["slurm_job_id"], "456")
            self.assertEqual(final.status()["finalization_command_failures"], 1)

    def test_cpu_failure_is_not_a_finalization_command_failure(self) -> None:
        """A document that never finalized is counted in its own category."""

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            experiment = root / "experiment"
            output_root = root / "outputs"
            experiment.mkdir()
            output_root.mkdir()
            run_list = experiment / "run_folders.txt"
            run_list.write_text(f"{output_root / 'missing'}\n", encoding="utf-8")
            gpu = GPU.GpuTaskQueue.initialize(
                experiment / "gpu-queue",
                experiment,
                output_root,
                "scale",
                expected_producers=1,
                max_attempts=3,
                lease_seconds=30,
            )
            gpu.record_producer_failure(
                1,
                None,
                "CPU failed",
                {"cluster": "local", "worker_id": "cpu"},
                failed_epoch=100,
            )
            final = FINAL.FinalizationQueue.initialize(
                experiment / "finalize-queue",
                experiment / "gpu-queue",
                run_list,
                expected_documents=1,
                batch_documents=10,
                lease_seconds=30,
                max_attempts=2,
                submission_lease_seconds=60,
            )
            status = final.reconcile_all(now_epoch=110)
            terminal = FINAL.read_json_object(final.paths(1).terminal_record)
            self.assertEqual(terminal["terminal_status"], "cpu_producer_failed")
            self.assertIsNone(terminal["finalization_command_success"])
            self.assertEqual(status["finalization_command_failures"], 0)

    def test_final_cutoff_terminalizes_unfinished_document(self) -> None:
        """A settled coordinator cutoff cannot leave the queue incomplete."""

        with tempfile.TemporaryDirectory() as folder:
            _, final, _, _ = self.make_queues(Path(folder), (0,))
            final.reconcile_all(now_epoch=100)
            final.claim_document(1, {"worker_id": "stuck"}, now_epoch=101)
            status = final.fail_open_documents("cutoff", now_epoch=110)
            terminal = FINAL.read_json_object(final.paths(1).terminal_record)
            self.assertTrue(status["complete"])
            self.assertEqual(terminal["terminal_status"], "coordinator_cutoff")
            self.assertIsNone(terminal["finalization_command_success"])

            report_path = Path(folder) / "final_failures.tsv"
            report = final.write_failure_report(report_path)
            report_text = report_path.read_text(encoding="utf-8")
            self.assertEqual(report["failure_count"], 1)
            self.assertIn("coordinator_cutoff", report_text)
            self.assertIn("cutoff", report_text)


if __name__ == "__main__":
    unittest.main()
