"""Focused tests for the shared Granite worker queue."""

from __future__ import annotations

import json
import multiprocessing
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


SCRIPT_FOLDER = Path(__file__).resolve().parent

if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

import gpu_task_queue as QUEUE  # noqa: E402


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

    def make_queue(
        self,
        root: Path,
        task_count: int = 1,
        max_attempts: int = 3,
        lease_seconds: int = 30,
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
                    "output_language": "en",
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

        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder)
            queue, _, _ = self.make_queue(root, task_count=12, lease_seconds=300)
            context = multiprocessing.get_context("spawn")
            start_event = context.Event()
            results = context.Queue()
            workers = [
                context.Process(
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
                self.assertEqual(worker.exitcode, 0)

            self.assertEqual(len(claimed), 12)
            self.assertEqual(len(set(claimed)), 12)
            self.assertEqual(queue.status()["pending_tasks"], 0)
            self.assertEqual(queue.status()["active_claims"], 12)

    def test_expired_claim_is_recovered_as_next_attempt(self) -> None:
        """A worker crash cannot leave a permanent claim."""

        with tempfile.TemporaryDirectory() as temporary_folder:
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

    def test_repeated_document_publication_is_idempotent(self) -> None:
        """A producer retry does not replace stable task definitions."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder)
            queue, run_folder, _ = self.make_queue(root, task_count=2)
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

    def test_completed_task_is_never_claimed_again(self) -> None:
        """A published success takes precedence over queue state."""

        with tempfile.TemporaryDirectory() as temporary_folder:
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

    def test_maximum_attempt_failure_is_terminal(self) -> None:
        """Repeated inference errors stop at the configured attempt bound."""

        with tempfile.TemporaryDirectory() as temporary_folder:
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

    def test_existing_success_wins_during_stale_recovery(self) -> None:
        """Recovery recognizes a result published before a worker crash."""

        with tempfile.TemporaryDirectory() as temporary_folder:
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

        with tempfile.TemporaryDirectory() as temporary_folder:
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

    def test_empty_queue_waits_for_production_complete(self) -> None:
        """No pictures is terminal only after all CPU producers are done."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            queue, _, _ = self.make_queue(
                Path(temporary_folder), task_count=0
            )

            self.assertFalse(queue.status(now_epoch=100)["complete"])
            marker = queue.mark_production_complete(completed_epoch=101)
            self.assertEqual(marker["published_task_count"], 0)
            self.assertTrue(queue.status(now_epoch=101)["complete"])

    def test_scale_scripts_remove_the_cpu_to_gpu_barrier(self) -> None:
        """Worker pools start early and CPU status follows task publication."""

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

        first_pool_submission = coordinator.index(
            "submit_gpu_pool",
            coordinator.index("GPU_POOL_SUBMISSIONS=0"),
        )
        cpu_wait = coordinator.index("CPU_TIMED_OUT=0")
        queue_publication = cpu_worker.index("publish-document")
        cpu_status_publication = cpu_worker.index(
            'mv -- "$temporary_status" "$status_file"'
        )

        self.assertLess(first_pool_submission, cpu_wait)
        self.assertLess(queue_publication, cpu_status_publication)
        self.assertIn("GPU_POOL_SUBMISSIONS == 0", coordinator)
        self.assertNotIn("build_picture_task_shards.py", coordinator)


if __name__ == "__main__":
    unittest.main()
