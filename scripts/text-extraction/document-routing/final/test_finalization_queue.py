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
                    "output_language": "en",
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

    def test_document_ready_after_all_gpu_tasks_succeed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            gpu, final, _, _ = self.make_queues(Path(folder), (2,))
            self.finish_gpu_document(gpu, 1)
            ready = final.reconcile_document(1, now_epoch=160)
            self.assertEqual(ready["successful_gpu_tasks"], 2)
            self.assertEqual(ready["readiness_reason"], "gpu_tasks_succeeded")

    def test_terminal_gpu_failure_permits_partial_finalization(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            gpu, final, _, _ = self.make_queues(Path(folder), (1,))
            self.finish_gpu_document(gpu, 1, failed=True)
            ready = final.reconcile_document(1, now_epoch=160)
            self.assertEqual(ready["terminally_failed_gpu_tasks"], 1)
            self.assertEqual(ready["readiness_reason"], "gpu_tasks_terminal_with_failures")
            claim = final.claim_document(1, {"worker_id": "final"}, now_epoch=161)
            terminal = final.complete_claim(
                claim, True, False, None, now_epoch=162
            )
            self.assertTrue(terminal["finalization_command_success"])
            self.assertFalse(terminal["pipeline_complete"])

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
            self.assertEqual(second["attempt"], 2)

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


if __name__ == "__main__":
    unittest.main()
