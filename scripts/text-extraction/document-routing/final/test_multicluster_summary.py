"""Tests for multi-cluster experiment reporting."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest import mock


SCRIPT_PATH = Path(__file__).with_name("summarize_multicluster_experiment.py")
SPEC = importlib.util.spec_from_file_location("multicluster_summary", SCRIPT_PATH)
assert SPEC and SPEC.loader
SUMMARY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUMMARY)


@contextmanager
def test_directory():
    """Create a writable fixture without Python 3.13 mode-based ACL changes."""

    root = SCRIPT_PATH.parent / f".multicluster-summary-test-{uuid.uuid4().hex}"
    root.mkdir()
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


class MulticlusterSummaryTests(unittest.TestCase):
    """Verify partial and sparse experiment summaries."""

    def make_experiment(self, root: Path, run_count: int) -> tuple[Path, list[Path]]:
        """Create the minimum shared-marker report structure."""

        experiment = root / "experiment"
        experiment.mkdir()
        for folder in (
            "cpu-status",
            "cpu-timing",
            "gpu-status",
            "gpu-timing",
            "final-status",
            "final-timing",
        ):
            (experiment / folder).mkdir()

        run_folders = []
        for index in range(1, run_count + 1):
            run_folder = root / f"run_{index}"
            run_folder.mkdir()
            run_folders.append(run_folder)

        (experiment / "run_folders.txt").write_text(
            "".join(f"{folder}\n" for folder in run_folders),
            encoding="utf-8",
        )
        return experiment, run_folders

    def test_gpu_allocation_seconds_deduplicate_service_callers(self) -> None:
        """Caller processes on one service must not multiply GPU-hours."""

        records = [
            {
                "service_identity": "service-a",
                "cluster": "gpsc7",
                "started_epoch": 100,
                "ended_epoch": 200,
                "runtime_seconds": 100,
            },
            {
                "service_identity": "service-a",
                "cluster": "gpsc7",
                "started_epoch": 105,
                "ended_epoch": 195,
                "runtime_seconds": 90,
            },
            {
                "service_identity": "service-b",
                "cluster": "gpsc7",
                "started_epoch": 120,
                "ended_epoch": 220,
                "runtime_seconds": 100,
            },
            {"cluster": "gpsc5", "runtime_seconds": 50},
        ]

        self.assertEqual(
            SUMMARY.physical_gpu_allocation_seconds(records),
            250.0,
        )
        self.assertEqual(
            SUMMARY.physical_gpu_allocations_by_cluster(records),
            {"gpsc5": 1, "gpsc7": 2},
        )

    @staticmethod
    def write_committed_publication(
        queue_root: Path,
        document_index: int,
        run_folder: Path,
        task_manifests: list[dict[str, object]],
    ) -> None:
        """Write one authoritative producer and document publication pair."""

        batch_number = (document_index - 1) // 1000
        publication_folder = (
            queue_root
            / "batches"
            / f"batch-{batch_number:06d}"
            / "document-publications"
        )
        publication_folder.mkdir(parents=True, exist_ok=True)
        (queue_root / "producers").mkdir(exist_ok=True)
        task_ids = [str(manifest["task_id"]) for manifest in task_manifests]
        digest = f"{document_index:064x}"
        publication = {
            "document_index": document_index,
            "run_folder": str(run_folder.resolve()),
            "task_count": len(task_ids),
            "task_ids": task_ids,
            "publication_digest": digest,
            "task_manifests": task_manifests,
        }
        producer = {
            "document_index": document_index,
            "run_folder": str(run_folder.resolve()),
            "status": "success",
            "publication_state": "committed",
            "task_count": len(task_ids),
            "task_ids": task_ids,
            "publication_digest": digest,
        }
        (publication_folder / f"{document_index:06d}.json").write_text(
            json.dumps(publication), encoding="utf-8"
        )
        (queue_root / "producers" / f"{document_index:06d}.json").write_text(
            json.dumps(producer), encoding="utf-8"
        )

    def test_all_cpu_failed_uses_cpu_makespan(self) -> None:
        """An all-failed run must not report a zero-second experiment."""

        with test_directory() as root:
            experiment, _ = self.make_experiment(root, 2)
            requested_resources = {
                "cpu_cpus_per_pdf": 1,
                "cpu_memory_per_pdf": "7G",
                "cpu_array_concurrency_per_cluster": 1000,
            }
            (experiment / "resource_configuration.json").write_text(
                json.dumps(requested_resources), encoding="utf-8"
            )
            (experiment / "successful_run_folders.txt").write_text(
                "", encoding="utf-8"
            )

            for index, ended in ((1, 110), (2, 120)):
                (experiment / "cpu-status" / f"{index:06d}.status").write_text(
                    "failed\n", encoding="utf-8"
                )
                (experiment / "cpu-timing" / f"{index:06d}.tsv").write_text(
                    f"{index}\tgpsc5\tnode\tjob\t100\t{ended}\tfailed\n",
                    encoding="utf-8",
                )

            with mock.patch.object(SUMMARY.time, "time", return_value=200):
                result = SUMMARY.summarize(argparse.Namespace(
                    experiment_root=experiment,
                    run_folder_list=experiment / "run_folders.txt",
                    original_records=3,
                    submitted_epoch=100,
                    partial=True,
                ))

            self.assertEqual(result["valid_pdfs"], 2)
            self.assertEqual(result["excluded_records"], 1)
            self.assertEqual(result["cpu_successes"], 0)
            self.assertEqual(result["makespan_seconds"], 100)
            self.assertTrue(result["partial_report"])
            self.assertEqual(
                result["requested_resources"], requested_resources
            )
            self.assertEqual(
                result["document_outcomes"],
                {"completed": 0, "partial": 0, "failed": 2},
            )
            self.assertTrue((experiment / "baseline_report.json").is_file())

    def test_sparse_success_maps_finalize_timing(self) -> None:
        """Finalize positions follow the compact successful-run list."""

        with test_directory() as root:
            experiment, runs = self.make_experiment(root, 2)
            (experiment / "successful_run_folders.txt").write_text(
                f"{runs[1]}\n", encoding="utf-8"
            )
            (experiment / "cpu-status" / "000001.status").write_text(
                "failed\n", encoding="utf-8"
            )
            (experiment / "cpu-status" / "000002.status").write_text(
                "success\n", encoding="utf-8"
            )
            (experiment / "final-status" / "000001.status").write_text(
                "success\n", encoding="utf-8"
            )
            (experiment / "final-timing" / "000001.tsv").write_text(
                "1\tgpsc8\tnode8\t88\t130\t140\tsuccess\n",
                encoding="utf-8",
            )
            (runs[1] / "run_summary.json").write_text(
                json.dumps({"pipeline_complete": True, "pages": 4}),
                encoding="utf-8",
            )

            SUMMARY.summarize(argparse.Namespace(
                experiment_root=experiment,
                run_folder_list=experiment / "run_folders.txt",
                original_records=2,
                submitted_epoch=100,
                partial=False,
            ))
            with (experiment / "multicluster_documents.csv").open(
                encoding="utf-8", newline=""
            ) as source:
                rows = list(csv.DictReader(source))

            self.assertEqual(rows[0]["final_status"], "missing")
            self.assertEqual(rows[1]["final_status"], "success")
            self.assertEqual(rows[1]["final_cluster"], "gpsc8")
            self.assertEqual(rows[1]["end_to_end_seconds"], "40")

    def test_shared_queue_metrics_use_tasks_attempts_and_workers(self) -> None:
        """Dynamic reports count actual work instead of assigned shards."""

        with test_directory() as root:
            experiment, runs = self.make_experiment(root, 1)
            (experiment / "successful_run_folders.txt").write_text(
                f"{runs[0]}\n", encoding="utf-8"
            )
            (runs[0] / "run_summary.json").write_text(
                json.dumps({"pipeline_complete": False, "pages": 4}),
                encoding="utf-8",
            )
            (experiment / "cpu-status" / "000001.status").write_text(
                "success\n", encoding="utf-8"
            )
            (experiment / "cpu-timing" / "000001.tsv").write_text(
                "1\tgpsc5\tnode5\t10\t100\t120\tsuccess\n",
                encoding="utf-8",
            )
            (experiment / "final-status" / "000001.status").write_text(
                "success\n", encoding="utf-8"
            )
            (experiment / "final-timing" / "000001.tsv").write_text(
                "1\tgpsc8\tnode8\t20\t190\t200\tsuccess\n",
                encoding="utf-8",
            )
            queue_root = experiment / "gpu-queue"
            batch = queue_root / "batches" / "batch-000000"
            (batch / "terminal").mkdir(parents=True)
            (batch / "attempts" / "task-a").mkdir(parents=True)
            (batch / "attempts" / "task-b").mkdir(parents=True)
            (batch / "attempts" / "task-stale").mkdir(parents=True)
            (batch / "tasks" / "task-a.task").mkdir(parents=True)
            (batch / "tasks" / "task-b.task").mkdir(parents=True)
            (batch / "tasks" / "task-stale.task").mkdir(parents=True)
            (batch / "pending").mkdir()
            (batch / "claims").mkdir()
            (batch / "pending" / "task-stale.pending").mkdir()
            (batch / "claims" / "task-stale.claim").mkdir()
            (queue_root / "workers").mkdir()
            (queue_root / "worker-shell-status").mkdir()
            (queue_root / "queue_metadata.json").write_text(
                json.dumps({
                    "max_attempts": 3,
                    "lease_seconds": 900,
                    "batch_documents": 1000,
                }),
                encoding="utf-8",
            )
            (queue_root / "cpu_production_complete.json").write_text(
                json.dumps({"completed_epoch": 130}), encoding="utf-8"
            )

            authoritative_manifests = [
                {
                    "task_id": task_id,
                    "source_run_folder": str(runs[0].resolve()),
                    "published_epoch": published,
                }
                for task_id, published in (("task-a", 121), ("task-b", 122))
            ]
            self.write_committed_publication(
                queue_root,
                1,
                runs[0],
                authoritative_manifests,
            )

            for manifest in [
                *authoritative_manifests,
                {
                    "task_id": "task-stale",
                    "source_run_folder": str(runs[0].resolve()),
                    "published_epoch": 123,
                },
            ]:
                task_id = str(manifest["task_id"])
                (batch / "tasks" / f"{task_id}.task" / "task.json").write_text(
                    json.dumps(manifest),
                    encoding="utf-8",
                )

            terminals = [
                {
                    "task_id": "task-a",
                    "source_run_folder": str(runs[0].resolve()),
                    "status": "success",
                    "cluster": "gpsc7",
                    "gpu_target": "a100",
                    "completed_epoch": 160,
                    "attempt_runtime_seconds": 30.0,
                },
                {
                    "task_id": "task-b",
                    "source_run_folder": str(runs[0].resolve()),
                    "status": "failed",
                    "cluster": "gpsc5",
                    "gpu_target": "v100",
                    "completed_epoch": 180,
                    "attempt_runtime_seconds": 25.0,
                },
                {
                    "task_id": "task-stale",
                    "source_run_folder": str(runs[0].resolve()),
                    "status": "success",
                    "cluster": "gpsc7",
                    "gpu_target": "a100",
                    "completed_epoch": 181,
                    "attempt_runtime_seconds": 1.0,
                },
            ]

            for terminal in terminals:
                (batch / "terminal" / f"{terminal['task_id']}.json").write_text(
                    json.dumps(terminal), encoding="utf-8"
                )

            attempts = [
                ("task-a", "attempt-0001-a.json", {
                    "task_id": "task-a",
                    "attempt": 1,
                    "outcome": "success",
                    "cluster": "gpsc7",
                    "gpu_target": "a100",
                    "inference_seconds": 20.0,
                }),
                ("task-b", "attempt-0001-b.json", {
                    "task_id": "task-b",
                    "attempt": 1,
                    "outcome": "stale_recovered",
                    "cluster": "gpsc5",
                    "gpu_target": "v100",
                }),
                ("task-b", "attempt-0002-c.json", {
                    "task_id": "task-b",
                    "attempt": 2,
                    "outcome": "failed_attempt",
                    "cluster": "gpsc5",
                    "gpu_target": "v100",
                    "inference_seconds": 15.0,
                }),
                ("task-stale", "attempt-0001-stale.json", {
                    "task_id": "task-stale",
                    "attempt": 1,
                    "outcome": "success",
                    "cluster": "gpsc7",
                    "gpu_target": "a100",
                    "inference_seconds": 1.0,
                }),
            ]

            for task_id, filename, attempt in attempts:
                (batch / "attempts" / task_id / filename).write_text(
                    json.dumps(attempt), encoding="utf-8"
                )

            workers = [
                {
                    "worker_id": "gpsc7-a100-1-0",
                    "cluster": "gpsc7",
                    "gpu_target": "a100",
                    "allocated_epoch": 112,
                    "allocation_lifetime_seconds": 70,
                    "model_load_seconds": 8.0,
                },
                {
                    "worker_id": "gpsc5-v100-2-0",
                    "cluster": "gpsc5",
                    "gpu_target": "v100",
                    "allocated_epoch": 150,
                    "allocation_lifetime_seconds": 40,
                    "model_load_seconds": 10.0,
                },
            ]

            for worker in workers:
                (queue_root / "workers" / f"{worker['worker_id']}.json").write_text(
                    json.dumps(worker), encoding="utf-8"
                )

            (queue_root / "worker-shell-status" / "a100.tsv").write_text(
                "gpsc7-a100-1-0\tgpsc7\ta100\t1\t0\tnode7\t112\t182\tsuccess\n",
                encoding="utf-8",
            )
            (queue_root / "worker-shell-status" / "v100.tsv").write_text(
                "gpsc5-v100-2-0\tgpsc5\tv100\t2\t0\tnode5\t150\t190\tfailed\n",
                encoding="utf-8",
            )
            (experiment / "gpu_worker_submissions.tsv").write_text(
                "stage\tcluster\tgpu_target\tjob_id\trequested_workers\t"
                "submitted_epoch\tstatus\terror\n"
                "gpu_worker_a100\tgpsc7\ta100\t1\t2\t105\tsuccess\t\n"
                "gpu_worker_v100\tgpsc5\tv100\t2\t1\t105\tsuccess\t\n",
                encoding="utf-8",
            )

            with mock.patch.object(SUMMARY.time, "time", return_value=220):
                result = SUMMARY.summarize(argparse.Namespace(
                    experiment_root=experiment,
                    run_folder_list=experiment / "run_folders.txt",
                    original_records=1,
                    submitted_epoch=100,
                    partial=False,
                ))

            self.assertEqual(result["gpu_tasks_published"], 2)
            self.assertEqual(result["gpu_publication_errors"], 0)
            self.assertEqual(result["gpu_task_successes"], 1)
            self.assertEqual(result["gpu_task_failures"], 1)
            self.assertEqual(result["gpu_pending_tasks"], 0)
            self.assertEqual(result["gpu_active_claims"], 0)
            self.assertEqual(result["gpu_retry_count"], 1)
            self.assertEqual(result["gpu_recovered_stale_claims"], 1)
            self.assertEqual(
                result["gpu_tasks_processed_by_gpu_target"],
                {"a100": 1, "v100": 1},
            )
            self.assertEqual(
                result["gpu_queue_wait_seconds_by_cluster"]["gpsc7"][
                    "median_seconds"
                ],
                7.0,
            )
            self.assertEqual(
                result["gpu_worker_job_exit_counts"],
                {"success": 1, "failed": 1},
            )
            self.assertEqual(
                result["baseline_metrics"]["gpu_tasks"]["model:granite"][
                    "created"
                ],
                2,
            )
            self.assertEqual(
                result["baseline_metrics"]["gpu_tasks"]["model:granite"][
                    "logical_tasks"
                ],
                2,
            )
            self.assertEqual(
                result["baseline_metrics"]["gpu_tasks"]["model:granite"][
                    "attempts"
                ],
                3,
            )

    def test_cpu_retry_metrics_measure_repeated_work(self) -> None:
        with test_directory() as experiment:
            attempt_folder = (
                experiment / "cpu-attempt-ledger" / "attempts" / "document-a"
            )
            attempt_folder.mkdir(parents=True)
            attempts = [
                {
                    "document_id": "document-a",
                    "attempt": 1,
                    "started_epoch": 100,
                    "ended_epoch": 110,
                    "outcome": "failed",
                    "failure_cause": "node_failure",
                    "cluster": "gpsc5",
                    "node": "node-a",
                    "max_rss": "1048576K",
                },
                {
                    "document_id": "document-a",
                    "attempt": 2,
                    "started_epoch": 120,
                    "ended_epoch": 140,
                    "outcome": "success",
                    "cluster": "gpsc6",
                    "node": "node-b",
                    "max_rss": "2G",
                },
            ]
            for attempt in attempts:
                (attempt_folder / f"attempt-{attempt['attempt']:04d}.json").write_text(
                    json.dumps(attempt), encoding="utf-8"
                )

            metrics = SUMMARY.cpu_attempt_metrics(experiment)

            self.assertEqual(metrics["attempts"], 2)
            self.assertEqual(metrics["documents_retried"], 1)
            self.assertEqual(metrics["duplicate_attempts"], 1)
            self.assertEqual(metrics["duplicate_runtime_seconds"], 10.0)
            self.assertEqual(metrics["failure_causes"], {"node_failure": 1})
            self.assertEqual(metrics["max_rss_gb"]["max_gb"], 2.0)

    def test_service_gpu_metrics_report_utilization_idle_and_startup(self) -> None:
        with test_directory() as service_root:
            telemetry = service_root / "telemetry"
            accepted = service_root / "accepted"
            telemetry.mkdir()
            accepted.mkdir()
            samples = [
                {
                    "sampled_epoch": epoch,
                    "slot": 0,
                    "model_kind": "granite",
                    "gpu_uuid": "GPU-test",
                    "utilization_percent": utilization,
                }
                for epoch, utilization in ((100, 0), (115, 50), (130, 100))
            ]
            (telemetry / "gpu-0.jsonl").write_text(
                "".join(json.dumps(sample) + "\n" for sample in samples),
                encoding="utf-8",
            )
            (accepted / "slot-0-generation-0001.json").write_text(
                json.dumps({
                    "slot": 0,
                    "server_started_epoch": 88,
                    "recorded_epoch": 100,
                }),
                encoding="utf-8",
            )
            terminals = [{
                "service_identity": "job:0:1:granite:GPU-test",
                "status": "success",
            }]

            metrics = SUMMARY.service_gpu_metrics(service_root, terminals)
            slot = metrics["slots"]["0"]

            self.assertEqual(slot["samples"], 3)
            self.assertEqual(slot["mean_utilization_percent"], 50.0)
            self.assertEqual(slot["observed_seconds"], 45.0)
            self.assertEqual(slot["idle_seconds"], 15.0)
            self.assertEqual(slot["tasks_per_gpu_hour"], 80.0)
            self.assertEqual(
                slot["model_startup_seconds"]["median_seconds"], 12.0
            )

    def test_frozen_baseline_is_never_replaced(self) -> None:
        with test_directory() as root:
            path = root / "baseline_report.json"

            self.assertTrue(SUMMARY.write_frozen_report(path, {"value": 1}))
            self.assertFalse(SUMMARY.write_frozen_report(path, {"value": 2}))
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                {"value": 1},
            )

    def test_committed_tasks_count_before_activation_finishes(self) -> None:
        """Reporting uses the commit even when a task is not materialized yet."""

        with test_directory() as root:
            experiment, runs = self.make_experiment(root, 1)
            (experiment / "successful_run_folders.txt").write_text(
                f"{runs[0]}\n", encoding="utf-8"
            )
            queue_root = experiment / "gpu-queue"
            batch = queue_root / "batches" / "batch-000000"
            (batch / "tasks" / "task-a.task").mkdir(parents=True)
            (batch / "pending" / "task-a.pending").mkdir(parents=True)
            (queue_root / "cpu_production_complete.json").write_text(
                json.dumps({"completed_epoch": 130}), encoding="utf-8"
            )
            manifests = [
                {
                    "task_id": task_id,
                    "source_run_folder": str(runs[0].resolve()),
                    "published_epoch": published_epoch,
                }
                for task_id, published_epoch in (
                    ("task-a", 121),
                    ("task-b", 122),
                )
            ]
            self.write_committed_publication(
                queue_root,
                1,
                runs[0],
                manifests,
            )
            (batch / "tasks" / "task-a.task" / "task.json").write_text(
                json.dumps(manifests[0]), encoding="utf-8"
            )

            with mock.patch.object(SUMMARY.time, "time", return_value=150):
                result = SUMMARY.summarize(argparse.Namespace(
                    experiment_root=experiment,
                    run_folder_list=experiment / "run_folders.txt",
                    original_records=1,
                    submitted_epoch=100,
                    partial=False,
                ))

            self.assertEqual(result["gpu_tasks_published"], 2)
            self.assertEqual(result["gpu_pending_tasks"], 1)
            self.assertEqual(result["gpu_publication_errors"], 0)
            self.assertFalse(result["gpu_queue_complete"])

    def test_streaming_finalization_metrics_separate_command_and_completeness(
        self,
    ) -> None:
        """Early finalization and expected cleanup remain distinct outcomes."""

        with test_directory() as root:
            experiment, runs = self.make_experiment(root, 2)
            (experiment / "successful_run_folders.txt").write_text(
                "".join(f"{run}\n" for run in runs), encoding="utf-8"
            )
            queue_root = experiment / "gpu-queue"
            (queue_root / "worker-shell-status").mkdir(parents=True)
            (queue_root / "queue_metadata.json").write_text(
                json.dumps({"max_attempts": 3, "lease_seconds": 900}),
                encoding="utf-8",
            )
            (queue_root / "cpu_production_complete.json").write_text(
                json.dumps({"completed_epoch": 170}), encoding="utf-8"
            )

            for index, run in enumerate(runs, start=1):
                self.write_committed_publication(queue_root, index, run, [])
                (experiment / "cpu-status" / f"{index:06d}.status").write_text(
                    "success\n", encoding="utf-8"
                )
                (experiment / "cpu-timing" / f"{index:06d}.tsv").write_text(
                    f"{index}\tgpsc5\tnode\t10\t100\t{110 + index}\tsuccess\n",
                    encoding="utf-8",
                )
                (experiment / "final-status" / f"{index:06d}.status").write_text(
                    "success\n", encoding="utf-8"
                )
                (experiment / "final-timing" / f"{index:06d}.tsv").write_text(
                    f"{index}\tgpsc6\tnode\t20\t{120 + index}\t"
                    f"{125 + index}\tsuccess\n",
                    encoding="utf-8",
                )
                (run / "routing_manifest.json").write_text(
                    json.dumps({"source_pdf": f"/public/{index}.pdf"}),
                    encoding="utf-8",
                )
                (run / "run_summary.json").write_text(
                    json.dumps({
                        "pipeline_complete": index == 1,
                        "pages": 1,
                    }),
                    encoding="utf-8",
                )

            final_root = experiment / "finalize-queue"
            submission = final_root / "submissions" / "batch-test"
            submission.mkdir(parents=True)
            (submission / "submission.json").write_text(
                json.dumps({
                    "document_indices": [1, 2],
                    "submission_epoch": 118,
                }),
                encoding="utf-8",
            )

            for index in (1, 2):
                batch = final_root / "batches" / "batch-000000"
                task = batch / "tasks" / f"{index:06d}.task"
                terminal = batch / "terminal"
                attempts = batch / "attempts" / f"{index:06d}"
                task.mkdir(parents=True, exist_ok=True)
                terminal.mkdir(parents=True, exist_ok=True)
                attempts.mkdir(parents=True, exist_ok=True)
                readiness = {
                    "document_index": index,
                    "readiness_epoch": 115 + index,
                    "gpu_terminal_epoch": 115 + index,
                    "readiness_reason": "cpu_publication_committed_zero_gpu_tasks",
                    "terminally_failed_gpu_tasks": 0,
                }
                (task / "task.json").write_text(
                    json.dumps(readiness), encoding="utf-8"
                )
                (terminal / f"{index:06d}.json").write_text(
                    json.dumps({
                        **readiness,
                        "terminal_status": "success",
                        "finalization_command_success": True,
                        "pipeline_complete": index == 1,
                    }),
                    encoding="utf-8",
                )
                (attempts / "attempt-0001.json").write_text(
                    json.dumps({
                        "document_index": index,
                        "outcome": "success",
                    }),
                    encoding="utf-8",
                )

            (queue_root / "worker-shell-status" / "worker.tsv").write_text(
                "worker\tgpsc7\ta100\t30\t0\tnode\t140\t171\t"
                "expected_cleanup\n",
                encoding="utf-8",
            )

            with mock.patch.object(SUMMARY.time, "time", return_value=180):
                result = SUMMARY.summarize(argparse.Namespace(
                    experiment_root=experiment,
                    run_folder_list=experiment / "run_folders.txt",
                    original_records=2,
                    submitted_epoch=100,
                    partial=False,
                ))

            self.assertEqual(result["finalization_command_successes"], 2)
            self.assertEqual(result["pipeline_complete"], 1)
            self.assertEqual(result["finalization_attempts"], 2)
            self.assertEqual(result["gpu_worker_expected_cleanup_count"], 1)
            self.assertEqual(result["gpu_worker_failure_count"], 0)
            self.assertEqual(
                result["documents_finalized_before_global_gpu_completion"],
                2,
            )
            self.assertEqual(
                result["zero_picture_documents_finalized_before_gpu_allocation"],
                2,
            )

    def test_cpu_failure_is_not_counted_as_finalization_command_failure(
        self,
    ) -> None:
        """No command outcome is invented when CPU production failed."""

        with test_directory() as root:
            experiment, runs = self.make_experiment(root, 1)
            (experiment / "successful_run_folders.txt").write_text(
                "", encoding="utf-8"
            )
            (experiment / "cpu-status" / "000001.status").write_text(
                "failed\n", encoding="utf-8"
            )
            (experiment / "cpu-timing" / "000001.tsv").write_text(
                "1\tgpsc5\tnode\t10\t100\t110\tfailed\n",
                encoding="utf-8",
            )
            queue_root = experiment / "gpu-queue"
            (queue_root / "producers").mkdir(parents=True)
            (queue_root / "producers" / "000001.json").write_text(
                json.dumps({
                    "document_index": 1,
                    "status": "failed",
                    "publication_state": "aborted",
                }),
                encoding="utf-8",
            )
            (queue_root / "cpu_production_complete.json").write_text(
                json.dumps({"completed_epoch": 110}), encoding="utf-8"
            )
            terminal_folder = (
                experiment
                / "finalize-queue"
                / "batches"
                / "batch-000000"
                / "terminal"
            )
            terminal_folder.mkdir(parents=True)
            (terminal_folder / "000001.json").write_text(
                json.dumps({
                    "document_index": 1,
                    "terminal_status": "cpu_producer_failed",
                    "finalization_command_success": None,
                    "pipeline_complete": False,
                }),
                encoding="utf-8",
            )

            with mock.patch.object(SUMMARY.time, "time", return_value=120):
                result = SUMMARY.summarize(argparse.Namespace(
                    experiment_root=experiment,
                    run_folder_list=experiment / "run_folders.txt",
                    original_records=1,
                    submitted_epoch=100,
                    partial=False,
                ))

            self.assertEqual(result["finalization_command_successes"], 0)
            self.assertEqual(result["finalization_command_failures"], 0)
            self.assertEqual(result["pipeline_complete"], 0)

    def test_coordinator_cutoff_is_reported_separately(self) -> None:
        """Cutoff terminals remain visible without becoming command failures."""

        with test_directory() as root:
            experiment, _ = self.make_experiment(root, 1)
            terminal_folder = (
                experiment
                / "finalize-queue"
                / "batches"
                / "batch-000000"
                / "terminal"
            )
            terminal_folder.mkdir(parents=True)
            (terminal_folder / "000001.json").write_text(
                json.dumps({
                    "document_index": 1,
                    "terminal_status": "coordinator_cutoff",
                    "finalization_command_success": None,
                    "pipeline_complete": False,
                    "error": "workers did not settle before cutoff",
                }),
                encoding="utf-8",
            )

            with mock.patch.object(SUMMARY.time, "time", return_value=120):
                result = SUMMARY.summarize(argparse.Namespace(
                    experiment_root=experiment,
                    run_folder_list=experiment / "run_folders.txt",
                    original_records=1,
                    submitted_epoch=100,
                    partial=True,
                ))

            with (experiment / "multicluster_documents.csv").open(
                encoding="utf-8", newline=""
            ) as report:
                row = next(csv.DictReader(report))

            self.assertEqual(result["finalization_coordinator_cutoffs"], 1)
            self.assertEqual(result["finalization_command_failures"], 0)
            self.assertEqual(
                row["finalization_terminal_status"], "coordinator_cutoff"
            )
            self.assertEqual(
                row["finalization_terminal_error"],
                "workers did not settle before cutoff",
            )


if __name__ == "__main__":
    unittest.main()
