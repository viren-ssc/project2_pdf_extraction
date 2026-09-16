"""Tests for strict experiment accounting and completion semantics."""

from __future__ import annotations

import json
import shutil
import sys
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest import mock


SCRIPT_FOLDER = Path(__file__).resolve().parent
if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

import cpu_attempt_ledger as CPU  # noqa: E402
import experiment_status as STATUS  # noqa: E402
import finalization_queue as FINAL  # noqa: E402
import gpu_task_queue as GPU  # noqa: E402


@contextmanager
def test_directory():
    root = SCRIPT_FOLDER / f".experiment-status-test-{uuid.uuid4().hex}"
    root.mkdir()
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


@contextmanager
def inherited_acl_operations():
    """Avoid Python 3.13 POSIX-mode ACL replacement in the Windows sandbox."""

    original_mkdir = Path.mkdir

    def inherited_acl_mkdir(
        path: Path,
        mode: int = 0o777,
        parents: bool = False,
        exist_ok: bool = False,
    ) -> None:
        del mode
        original_mkdir(path, parents=parents, exist_ok=exist_ok)

    with mock.patch.object(GPU.os, "chmod"), mock.patch.object(
        GPU.Path, "mkdir", inherited_acl_mkdir
    ):
        yield


class ExperimentStatusTests(unittest.TestCase):
    def make_experiment(
        self, root: Path
    ) -> tuple[Path, CPU.CpuAttemptLedger]:
        experiment = root / "experiment"
        output_root = root / "outputs"
        experiment.mkdir()
        output_root.mkdir()
        (experiment / "input_preparation_sealed").write_text("100\n", encoding="utf-8")
        audits = [
            {
                "source_index": 0,
                "classification": "direct_pdf",
                "members": [],
                "recovered_document_ids": ["doc-1"],
            },
            {
                "source_index": 1,
                "classification": "zip_container",
                "members": [{"classification": "pdf"}],
                "recovered_document_ids": ["doc-2"],
            },
            {
                "source_index": 2,
                "classification": "invalid_source",
                "members": [],
                "recovered_document_ids": [],
            },
        ]
        documents = []
        run_folders = []
        for index in range(1, 3):
            source = root / f"source-{index}.pdf"
            source.write_bytes(b"%PDF-test")
            run = output_root / f"scale_{index:06d}_doc"
            (run / "assets").mkdir(parents=True)
            (run / "charts").mkdir()
            (run / "document.md").write_text("content", encoding="utf-8")
            (run / "document.json").write_text(
                json.dumps({"pages": {"1": {}}}), encoding="utf-8"
            )
            (run / "routing_manifest.json").write_text(
                json.dumps({"page_count": 1, "source_pdf": str(source)}),
                encoding="utf-8",
            )
            (run / "picture_tasks.jsonl").write_text("", encoding="utf-8")
            (run / "routing_decisions.jsonl").write_text("", encoding="utf-8")
            documents.append({
                "document_id": f"doc-{index}",
                "sha256": f"doc-{index}",
                "effective_path": str(source),
                "source_indices": [index - 1],
            })
            run_folders.append(run)
        (experiment / "source_audit.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in audits), encoding="utf-8"
        )
        documents_path = experiment / "documents.jsonl"
        documents_path.write_text(
            "".join(json.dumps(row) + "\n" for row in documents), encoding="utf-8"
        )
        run_list = experiment / "run_folders.txt"
        run_list.write_text(
            "".join(f"{run}\n" for run in run_folders), encoding="utf-8"
        )
        (experiment / "resource_configuration.json").write_text(
            json.dumps({
                "original_source_records": 3,
                "requested_sample_size": 1000,
            }),
            encoding="utf-8",
        )
        ledger = CPU.CpuAttemptLedger.initialize(
            experiment / "cpu-attempt-ledger",
            documents_path,
            run_list,
            CPU.RetryConfiguration(backoff_seconds=(0, 0, 0)),
        )
        (experiment / "gpu-queue").mkdir()
        (experiment / "finalize-queue").mkdir()
        return experiment, ledger

    def complete_experiment(
        self,
        ledger: CPU.CpuAttemptLedger,
    ) -> None:
        for index in range(1, 3):
            document_id = f"doc-{index}"
            ledger.begin_attempt(document_id, "gpsc5", "1", str(index - 1), started_epoch=100)
            ledger.complete_attempt(
                document_id,
                success=True,
                state="COMPLETED",
                exit_code="0:0",
                ended_epoch=110,
            )

    @staticmethod
    def status_with_queues(
        experiment: Path,
        *,
        final_complete: bool = True,
        pipeline_complete: int = 2,
    ) -> dict[str, object]:
        gpu_status = {
            "task_count": 0,
            "pending_tasks": 0,
            "active_claims": 0,
            "terminal_tasks": 0,
            "successful_tasks": 0,
            "failed_tasks": 0,
            "complete": True,
        }
        final_status = {
            "expected_documents": 2,
            "pending_documents": 0 if final_complete else 1,
            "active_claims": 0,
            "terminal_documents": 2 if final_complete else 1,
            "pipeline_complete": pipeline_complete,
            "complete": final_complete,
        }
        fake_gpu = mock.Mock()
        fake_gpu.status.return_value = gpu_status
        fake_final = mock.Mock()
        fake_final.status.return_value = final_status
        with mock.patch.object(STATUS.GpuTaskQueue, "open", return_value=fake_gpu), \
             mock.patch.object(STATUS.FinalizationQueue, "open", return_value=fake_final):
            return STATUS.build_status(experiment)

    def test_strict_success_accounts_for_every_source_and_document(self) -> None:
        with test_directory() as root:
            experiment, ledger = self.make_experiment(root)
            self.complete_experiment(ledger)

            status = self.status_with_queues(experiment)

            self.assertTrue(status["input_reconciliation_complete"])
            self.assertTrue(status["processing_complete"])
            self.assertTrue(status["pipeline_success"])
            self.assertEqual(status["experiment_state"], "complete")
            self.assertFalse(status["requested_sample_size_met"])
            self.assertEqual(status["original_source_records"], 3)
            self.assertEqual(status["unique_documents"], 2)
            self.assertEqual(status["recovered_pdf_members"], 1)

    def test_pipeline_complete_false_makes_overall_success_impossible(self) -> None:
        with test_directory() as root:
            experiment, ledger = self.make_experiment(root)
            self.complete_experiment(ledger)
            status = self.status_with_queues(
                experiment, final_complete=False, pipeline_complete=1
            )

            self.assertFalse(status["processing_complete"])
            self.assertFalse(status["pipeline_success"])
            self.assertEqual(status["experiment_state"], "running")

    def test_terminal_incomplete_pipeline_is_a_failed_experiment(self) -> None:
        with test_directory() as root:
            experiment, ledger = self.make_experiment(root)
            self.complete_experiment(ledger)
            status = self.status_with_queues(
                experiment, final_complete=True, pipeline_complete=1
            )

            self.assertTrue(status["processing_complete"])
            self.assertFalse(status["pipeline_success"])
            self.assertEqual(status["experiment_state"], "failed")

    def test_retry_pending_document_prevents_processing_completion(self) -> None:
        with test_directory() as root:
            experiment, ledger = self.make_experiment(root)
            document = ledger.documents()[0]
            document["run_folder"] = str(root / "incomplete-run")
            CPU.write_json_atomically(
                ledger.document_path("doc-1"), document
            )
            ledger.begin_attempt("doc-1", "gpsc5", "1", "0", started_epoch=100)
            ledger.complete_attempt(
                "doc-1",
                success=False,
                state="NODE_FAIL",
                exit_code="1:0",
                failure_cause="node_failure",
                ended_epoch=101,
            )

            status = self.status_with_queues(
                experiment, final_complete=False, pipeline_complete=0
            )

            self.assertEqual(status["cpu"]["retry_pending"], 1)
            self.assertFalse(status["processing_complete"])
            self.assertFalse(status["pipeline_success"])

    def test_missing_source_audit_row_is_visible(self) -> None:
        with test_directory() as root:
            experiment, _ = self.make_experiment(root)
            audit_path = experiment / "source_audit.jsonl"
            rows = audit_path.read_text(encoding="utf-8").splitlines()
            audit_path.write_text("\n".join(rows[:2]) + "\n", encoding="utf-8")

            status = self.status_with_queues(
                experiment, final_complete=False, pipeline_complete=0
            )

            self.assertFalse(status["input_reconciliation_complete"])
            self.assertFalse(status["pipeline_success"])

    def test_queue_records_and_attempt_timings_use_nested_queue_layout(self) -> None:
        with test_directory() as root:
            experiment, ledger = self.make_experiment(root)
            self.complete_experiment(ledger)
            queue_root = experiment / "gpu-queue"
            task_folder = (
                queue_root
                / "batches"
                / "batch-000000"
                / "tasks"
                / "chart-1.task"
            )
            task_folder.mkdir(parents=True)
            (task_folder / "task.json").write_text(
                json.dumps({"task": {"task_type": "chart"}}),
                encoding="utf-8",
            )
            gpu_attempt = (
                queue_root
                / "batches"
                / "batch-000000"
                / "attempts"
                / "chart-1"
            )
            gpu_attempt.mkdir(parents=True)
            (gpu_attempt / "attempt-0001-test.json").write_text(
                json.dumps({
                    "queue_wait_seconds": 3.5,
                    "inference_seconds": 7.25,
                }),
                encoding="utf-8",
            )
            final_attempt = (
                experiment
                / "finalize-queue"
                / "batches"
                / "batch-000000"
                / "attempts"
                / "000001"
            )
            final_attempt.mkdir(parents=True)
            (final_attempt / "attempt-0001-test.json").write_text(
                json.dumps({"claimed_epoch": 20, "completed_epoch": 31}),
                encoding="utf-8",
            )

            status = self.status_with_queues(experiment)

            self.assertEqual(status["gpu"]["granite_charts"], 1)
            self.assertEqual(status["timing_seconds"]["gpu_wait"], 3.5)
            self.assertEqual(status["timing_seconds"]["gpu_service"], 7.25)
            self.assertEqual(status["timing_seconds"]["finalization"], 11.0)

    def test_queue_snapshot_reports_rates_and_remaining_work(self) -> None:
        previous = {
            "observed_epoch": 100,
            "models": {
                "granite": {"total": 4, "terminal": 1},
                "chandra": {"total": 2, "terminal": 1},
            },
        }
        status = {
            "observed_epoch": 160,
            "experiment_state": "running",
            "cpu": {"expected_documents": 10, "terminal_documents": 5},
            "finalization": {"pipeline_complete": 3},
            "gpu": {
                "production_complete": False,
                "queue_by_task_type": {
                    "chart": {"total": 5, "pending": 3, "active": 0, "terminal": 2},
                    "chandra_ocr": {"total": 3, "pending": 1, "active": 0, "terminal": 2},
                },
                "queue_by_model": {
                    "granite": {"total": 5, "pending": 3, "active": 0, "terminal": 2},
                    "chandra": {"total": 3, "pending": 1, "active": 0, "terminal": 2},
                },
                "duration_seconds_by_model": {
                    "granite": {"count": 2, "mean_seconds": 10.0},
                    "chandra": {"count": 1, "mean_seconds": 30.0},
                },
                "service_layout": {
                    "active_slots": 3,
                    "active_by_model": {"granite": 2, "chandra": 1},
                    "slots": [],
                },
                "model_switch_events": 0,
                "latest_model_switch": None,
            },
        }

        snapshot = STATUS.build_queue_snapshot(status, previous)

        self.assertEqual(
            snapshot["models"]["granite"]["arrival_rate_tasks_per_hour"],
            60.0,
        )
        self.assertEqual(
            snapshot["models"]["granite"]["completion_rate_tasks_per_hour"],
            60.0,
        )
        self.assertEqual(
            snapshot["models"]["granite"]["estimated_remaining_service_seconds"],
            30.0,
        )
        self.assertEqual(
            snapshot["models"]["granite"]["estimated_remaining_wall_seconds"],
            15.0,
        )
        self.assertTrue(snapshot["cpu_producers_open"])

    def test_append_queue_snapshot_uses_previous_durable_sample(self) -> None:
        with test_directory() as root:
            experiment = root / "experiment"
            experiment.mkdir()
            output = experiment / "queue_snapshots.jsonl"

            def status_at(epoch: int, tasks: int, terminal: int) -> dict[str, object]:
                return {
                    "observed_epoch": epoch,
                    "experiment_state": "running",
                    "cpu": {"expected_documents": 2, "terminal_documents": 1},
                    "finalization": {"pipeline_complete": 0},
                    "gpu": {
                        "production_complete": False,
                        "queue_by_task_type": {},
                        "queue_by_model": {
                            "granite": {
                                "total": tasks,
                                "pending": tasks - terminal,
                                "active": 0,
                                "terminal": terminal,
                            },
                            "chandra": {
                                "total": 0, "pending": 0, "active": 0,
                                "terminal": 0,
                            },
                        },
                        "duration_seconds_by_model": {
                            "granite": {"count": 0, "mean_seconds": None},
                            "chandra": {"count": 0, "mean_seconds": None},
                        },
                        "service_layout": {
                            "active_slots": 0, "active_by_model": {}, "slots": [],
                        },
                        "model_switch_events": 0,
                        "latest_model_switch": None,
                    },
                }

            with mock.patch.object(
                STATUS,
                "build_status",
                side_effect=[status_at(100, 1, 0), status_at(160, 2, 1)],
            ):
                STATUS.append_queue_snapshot(experiment, output)
                second = STATUS.append_queue_snapshot(experiment, output)

            records = STATUS.jsonl_rows(output)
            self.assertEqual(len(records), 2)
            self.assertEqual(second["elapsed_since_previous_seconds"], 60)
            self.assertEqual(
                second["models"]["granite"]["arrival_rate_tasks_per_hour"],
                60.0,
            )
            self.assertEqual(
                second["models"]["granite"]["completion_rate_tasks_per_hour"],
                60.0,
            )

    def test_last_snapshot_skips_a_partial_trailing_record(self) -> None:
        with test_directory() as root:
            path = root / "snapshots.jsonl"
            path.write_text(
                '{"observed_epoch":100}\n{"observed_epoch":',
                encoding="utf-8",
            )

            self.assertEqual(
                STATUS.last_jsonl_record(path),
                {"observed_epoch": 100},
            )


if __name__ == "__main__":
    unittest.main()
