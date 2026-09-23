"""Tests for durable CPU attempts and bounded cause-aware retries."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import types
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest import mock


SCRIPT_FOLDER = Path(__file__).resolve().parent
if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

import cpu_attempt_ledger as LEDGER  # noqa: E402


@contextmanager
def test_directory():
    root = SCRIPT_FOLDER / f".cpu-ledger-test-{uuid.uuid4().hex}"
    root.mkdir()
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


class CpuAttemptLedgerTests(unittest.TestCase):
    def make_ledger(
        self,
        root: Path,
        *,
        fallback: bool = False,
        max_attempts: int = 12,
        document_count: int = 1,
        resource_profile: dict[str, int] | None = None,
        backoff_seconds: tuple[int, ...] = (0, 0, 0),
    ) -> LEDGER.CpuAttemptLedger:
        documents = root / "documents.jsonl"
        runs = root / "runs.txt"
        document_rows = []
        run_rows = []
        for index in range(1, document_count + 1):
            document_id = f"doc-{index}"
            source = root / f"{document_id}.pdf"
            source.write_bytes(b"%PDF-test")
            run = root / f"run-{index}"
            document_rows.append({
                "document_id": document_id,
                "sha256": f"hash-{index}",
                "effective_path": str(source),
                "size_bytes": source.stat().st_size,
                **({
                    "resource_recommendation": {
                        "recommended_profile": resource_profile,
                    }
                } if resource_profile else {}),
            })
            run_rows.append(str(run))
        documents.write_text(
            "".join(json.dumps(row) + "\n" for row in document_rows),
            encoding="utf-8",
        )
        runs.write_text("\n".join(run_rows) + "\n", encoding="utf-8")
        return LEDGER.CpuAttemptLedger.initialize(
            root / "ledger",
            documents,
            runs,
            LEDGER.RetryConfiguration(
                max_attempts=max_attempts,
                backoff_seconds=backoff_seconds,
                chandra_failure_fallback=fallback,
            ),
        )

    def fail_attempt(
        self,
        ledger: LEDGER.CpuAttemptLedger,
        cause: str,
        cluster: str = "gpsc5",
        attempt_job: str = "1",
        max_rss: str | None = None,
    ) -> dict[str, object]:
        ledger.begin_attempt("doc-1", cluster, attempt_job, "0", started_epoch=100)
        return ledger.complete_attempt(
            "doc-1",
            success=False,
            state="FAILED",
            exit_code="1:0",
            error=cause,
            failure_cause=cause,
            max_rss=max_rss,
            ended_epoch=101,
            allocation_terminal_confirmed=True,
        )["document"]

    def test_scheduler_failure_classification(self) -> None:
        cases = {
            ("NODE_FAIL", "1:0", ""): "node_failure",
            ("CANCELLED by 1234", "0:15", ""): "node_failure",
            ("OUT_OF_MEMORY", "0:125", ""): "out_of_memory",
            ("TIMEOUT", "0:0", ""): "timeout",
            ("FAILED", "1:0", "Docling timed out with missing page images"): "docling_timeout_with_missing_page_images",
            ("FAILED", "1:0", "stale file handle"): "transient_environment",
            ("FAILED", "1:0", "Docling conversion failed"): "extraction_error",
            ("FAILED", "1:0", "invalid PDF"): "invalid_input",
        }
        for values, expected in cases.items():
            with self.subTest(values=values):
                self.assertEqual(LEDGER.classify_failure(*values), expected)

    def test_slurm_state_normalization(self) -> None:
        self.assertEqual(LEDGER.normalize_slurm_state("COMPLETED+"), "COMPLETED")
        self.assertEqual(
            LEDGER.normalize_slurm_state("CANCELLED by 1234"), "CANCELLED"
        )
        self.assertEqual(LEDGER.normalize_slurm_state(None), "")

    def test_node_failure_rotates_cluster_without_escalating_resources(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            document = self.fail_attempt(ledger, "node_failure")

            self.assertEqual(document["status"], "retry_pending")
            self.assertEqual(document["next_cluster"], "gpsc6")
            self.assertEqual(document["resource_profile"]["memory_gb"], 7)

    def test_initial_profile_uses_valid_manifest_recommendation(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(
                root,
                resource_profile={
                    "cpus": 1,
                    "memory_gb": 28,
                    "walltime_seconds": 14400,
                },
            )

            document = LEDGER.read_json(ledger.document_path("doc-1"))

            self.assertEqual(
                document["resource_profile"],
                {"cpus": 1, "memory_gb": 28, "walltime_seconds": 14400},
            )

    def test_initial_profile_rejects_unconfigured_manifest_tiers(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(
                root,
                resource_profile={
                    "cpus": 8,
                    "memory_gb": 31,
                    "walltime_seconds": 5000,
                },
            )

            document = LEDGER.read_json(ledger.document_path("doc-1"))

            self.assertEqual(
                document["resource_profile"],
                {"cpus": 1, "memory_gb": 7, "walltime_seconds": 3600},
            )

    def test_real_failures_advance_complete_extraction_profiles(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            document = self.fail_attempt(ledger, "out_of_memory")
            self.assertEqual(document["resource_profile"]["memory_gb"], 14)
            self.assertEqual(document["resource_profile"]["walltime_seconds"], 7200)

            document = self.fail_attempt(ledger, "timeout", "gpsc6", "2")
            self.assertEqual(document["resource_profile"]["memory_gb"], 14)
            self.assertEqual(document["resource_profile"]["walltime_seconds"], 14400)

            document = self.fail_attempt(ledger, "out_of_memory", "gpsc7", "3")
            self.assertEqual(document["resource_profile"]["memory_gb"], 56)
            self.assertEqual(document["resource_profile"]["walltime_seconds"], 28800)

    def test_oom_uses_observed_rss_to_skip_insufficient_tiers(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            document = self.fail_attempt(ledger, "out_of_memory", max_rss="13G")

            self.assertEqual(document["resource_profile"]["memory_gb"], 28)
            self.assertEqual(document["resource_profile"]["walltime_seconds"], 14400)

    def test_resource_prediction_uses_inspection_complexity(self) -> None:
        prediction = LEDGER.predict_cpu_resources(
            {
                "page_count": 120,
                "total_widgets": 10,
                "pages": [
                    {"is_scanned_candidate": True, "image_count": 1}
                    for _ in range(120)
                ],
            },
            10 * 1024 * 1024,
            LEDGER.RetryConfiguration(),
        )

        self.assertEqual(prediction["features"]["complexity_units"], 421.0)
        self.assertEqual(
            prediction["recommended_profile"],
            {"cpus": 1, "memory_gb": 28, "walltime_seconds": 14400},
        )

    def test_oom_retry_applies_inspection_resource_prediction(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            run_folder = root / "run-1"
            run_folder.mkdir()
            (run_folder / "pymupdf_inspection.json").write_text(
                json.dumps({
                    "page_count": 400,
                    "pages": [
                        {"is_scanned_candidate": True, "image_count": 1}
                        for _ in range(400)
                    ],
                }),
                encoding="utf-8",
            )

            document = self.fail_attempt(ledger, "out_of_memory")

            self.assertEqual(document["resource_profile"]["memory_gb"], 56)
            self.assertEqual(document["resource_profile"]["walltime_seconds"], 28800)
            self.assertEqual(
                document["resource_prediction"]["policy_version"],
                "inspection-thresholds-1.0",
            )

    def test_timeout_increases_walltime_without_increasing_memory(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            ledger.begin_attempt("doc-1", "gpsc5", "1", "0", started_epoch=100)
            document = ledger.complete_attempt(
                "doc-1",
                success=False,
                state="TIMEOUT",
                exit_code="0:0",
                failure_cause="timeout",
                ended_epoch=101,
                allocation_terminal_confirmed=True,
            )["document"]

            self.assertEqual(document["resource_profile"]["memory_gb"], 7)
            self.assertEqual(document["resource_profile"]["walltime_seconds"], 7200)

    def test_node_failures_have_an_extended_infrastructure_budget(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root, max_attempts=8)
            for attempt in range(1, 4):
                document = self.fail_attempt(
                    ledger,
                    "node_failure",
                    f"gpsc{4 + attempt}",
                    str(attempt),
                )

            self.assertEqual(document["status"], "retry_pending")
            self.assertFalse(document["terminal"])
            self.assertEqual(document["resource_profile"]["memory_gb"], 7)

    def test_environment_failure_requires_preflight_and_three_clusters(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            first = self.fail_attempt(ledger, "transient_environment", "gpsc5", "1")
            self.assertTrue(first["dependency_preflight_required"])
            self.assertFalse(first["terminal"])
            self.fail_attempt(ledger, "transient_environment", "gpsc6", "2")
            third = self.fail_attempt(ledger, "transient_environment", "gpsc7", "3")
            self.assertTrue(third["terminal"])
            self.assertEqual(third["status"], "failed")

    def test_environment_cluster_budget_ignores_other_failure_causes(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            self.fail_attempt(ledger, "node_failure", "gpsc5", "1")
            self.fail_attempt(ledger, "node_failure", "gpsc6", "2")
            document = self.fail_attempt(
                ledger, "transient_environment", "gpsc7", "3"
            )

            self.assertFalse(document["terminal"])
            self.assertEqual(document["status"], "retry_pending")

    def test_two_application_failures_route_to_explicit_fallback(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root, fallback=True)
            first = self.fail_attempt(ledger, "extraction_error", "gpsc5", "1")
            self.assertTrue(first["clean_docling_retry"])
            second = self.fail_attempt(ledger, "extraction_error", "gpsc6", "2")
            self.assertEqual(second["status"], "chandra_fallback_pending")
            self.assertEqual(second["fallback_type"], "chandra_failure")
            self.assertFalse(second["terminal"])

    def test_fallback_is_planned_and_only_terminal_after_gpu_validation(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root, fallback=True)
            self.fail_attempt(ledger, "extraction_error", "gpsc5", "1")
            self.fail_attempt(ledger, "extraction_error", "gpsc6", "2")
            batch = ledger.plan_fallback_batch(now_epoch=500)
            self.assertIsNotNone(batch)
            assert batch is not None
            self.assertEqual(
                Path(batch["index_path"]).read_text(encoding="utf-8"), "0\n"
            )
            ledger.record_fallback_submission(
                batch["reservation_id"], True, "3", now_epoch=501
            )
            ledger.begin_attempt("doc-1", batch["cluster"], "3", "0", started_epoch=502)
            prepared = ledger.complete_fallback_preparation(
                "doc-1", True, now_epoch=503
            )["document"]
            self.assertFalse(prepared["terminal"])

            queue = root / "queue"
            (queue / "producers").mkdir(parents=True)
            (queue / "queue_metadata.json").write_text(
                json.dumps({"batch_documents": 50}), encoding="utf-8"
            )
            (queue / "producers" / "000001.json").write_text(
                json.dumps({
                    "status": "success",
                    "task_count": 0,
                    "task_ids": [],
                }),
                encoding="utf-8",
            )
            (root / "run-1").mkdir()
            (root / "run-1" / "routing_manifest.json").write_text(
                json.dumps({
                    "fallback_type": "chandra_failure",
                    "chandra_task_count": 0,
                }),
                encoding="utf-8",
            )
            result = ledger.reconcile_fallback_results(queue)
            self.assertEqual(result, {"completed": 1, "failed": 0})
            self.assertTrue(ledger.documents()[0]["terminal"])
            self.assertEqual(
                ledger.documents()[0]["extraction_method"],
                "chandra_failure_fallback",
            )

    def test_started_fallback_preparation_failure_is_retryable(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root, fallback=True)
            self.fail_attempt(ledger, "extraction_error", "gpsc5", "1")
            self.fail_attempt(ledger, "extraction_error", "gpsc6", "2")
            batch = ledger.plan_fallback_batch(now_epoch=500)
            assert batch is not None
            ledger.record_fallback_submission(
                batch["reservation_id"], True, "3", now_epoch=501
            )
            ledger.begin_attempt(
                "doc-1", batch["cluster"], "3", "0", started_epoch=502
            )

            document = ledger.complete_fallback_preparation(
                "doc-1", False, "render failed", now_epoch=503
            )["document"]

            self.assertFalse(document["terminal"])
            self.assertEqual(document["status"], "chandra_fallback_pending")
            self.assertEqual(document["attempt_count"], 3)

    def test_completed_fallback_without_marker_reconciles_as_gpu_pending(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root, fallback=True)
            self.fail_attempt(ledger, "extraction_error", "gpsc5", "1")
            self.fail_attempt(ledger, "extraction_error", "gpsc6", "2")
            batch = ledger.plan_fallback_batch(now_epoch=500)
            assert batch is not None
            ledger.record_fallback_submission(
                batch["reservation_id"], True, "3", now_epoch=501
            )
            ledger.begin_attempt(
                "doc-1", batch["cluster"], "3", "0", started_epoch=502
            )
            run = root / "run-1"
            run.mkdir()
            (run / "routing_manifest.json").write_text(
                json.dumps({
                    "page_count": 1,
                    "source_pdf": str(root / "doc-1.pdf"),
                    "pages": [{"page_number": 1}],
                }),
                encoding="utf-8",
            )
            (run / "document.json").write_text(
                json.dumps({"pages": {"1": {}}}), encoding="utf-8"
            )
            (run / "document.md").write_text("pending", encoding="utf-8")
            (run / "picture_tasks.jsonl").write_text("", encoding="utf-8")
            (run / "chandra_tasks.jsonl").write_text("", encoding="utf-8")
            records = [{
                "JobID": "3_0",
                "JobIDRaw": "3001",
                "State": "COMPLETED",
                "Reason": "None",
                "ExitCode": "0:0",
                "MaxRSS": "1G",
            }]

            result = ledger.reconcile_allocation_records(
                records, [0], batch["cluster"], "3", now_epoch=503
            )
            document = ledger.documents()[0]

            self.assertEqual(result, {"reconciled": 1, "skipped": 0})
            self.assertFalse(document["terminal"])
            self.assertEqual(document["status"], "chandra_fallback_queued")

    def test_hard_attempt_limit_is_terminal(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root, max_attempts=2)
            self.fail_attempt(ledger, "node_failure", "gpsc5", "1")
            document = self.fail_attempt(ledger, "node_failure", "gpsc6", "2")
            self.assertTrue(document["terminal"])
            self.assertEqual(document["attempt_count"], 2)

    def test_initial_submission_sets_exact_scheduler_provenance(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            index_path = root / "initial-indices.txt"
            index_path.write_text("0\n", encoding="utf-8")

            result = ledger.record_initial_submission(
                index_path, "gpsc5", "8515000", now_epoch=90
            )
            ledger.begin_attempt(
                "doc-1", "gpsc5", "8515703", "0", started_epoch=100
            )
            attempt = LEDGER.read_json(
                ledger.root / "attempts" / "doc-1" / "attempt-0001.json"
            )

            self.assertEqual(result, {"recorded": 1})
            self.assertEqual(attempt["scheduled_epoch"], 90)
            self.assertEqual(attempt["slurm_allocation_id"], "8515703")

    def test_missing_worker_marker_can_be_reconciled_as_node_failure(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            result = ledger.record_unstarted_failure(
                "doc-1",
                "node_failure",
                cluster="gpsc7",
                slurm_job_id="8515703",
                array_index="0",
                state="NODE_FAIL",
                exit_code="1:0",
                now_epoch=100,
            )
            self.assertEqual(result["attempt"]["failure_cause"], "node_failure")
            self.assertEqual(result["document"]["status"], "retry_pending")

    def test_synchronized_node_fail_rows_reconcile_each_document_once(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root, document_count=2)
            records = [
                {
                    "JobID": f"8515066_{index}",
                    "JobIDRaw": "8515703",
                    "State": "NODE_FAIL",
                    "Reason": "None",
                    "ExitCode": "1:0",
                    "MaxRSS": "",
                }
                for index in range(2)
            ]

            first = ledger.reconcile_allocation_records(
                records, [0, 1], "gpsc7", "8515066", now_epoch=100
            )
            second = ledger.reconcile_allocation_records(
                records, [0, 1], "gpsc7", "8515066", now_epoch=101
            )

            self.assertEqual(first, {"reconciled": 2, "skipped": 0})
            self.assertEqual(second, {"reconciled": 0, "skipped": 2})
            self.assertEqual(
                ledger.status()["failure_categories"], {"node_failure": 2}
            )

    def test_cancelled_by_user_allocation_is_reconciled(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            records = [{
                "JobID": "8515066_0",
                "JobIDRaw": "8515703",
                "State": "CANCELLED by 1234",
                "Reason": "None",
                "ExitCode": "0:15",
                "MaxRSS": "",
            }]

            result = ledger.reconcile_allocation_records(
                records, [0], "gpsc7", "8515066", now_epoch=100
            )

            self.assertEqual(result, {"reconciled": 1, "skipped": 0})
            self.assertEqual(
                ledger.status()["failure_categories"], {"node_failure": 1}
            )

    def test_terminal_accounting_row_is_ignored_while_child_is_active(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            ledger.begin_attempt(
                "doc-1", "gpsc5", "8515066", "0", started_epoch=100
            )
            records = [{
                "JobID": "8515066_0",
                "JobIDRaw": "8515703",
                "State": "COMPLETED",
                "Reason": "None",
                "ExitCode": "0:0",
                "MaxRSS": "",
            }]

            result = ledger.reconcile_allocation_records(
                records,
                [0],
                "gpsc5",
                "8515066",
                now_epoch=101,
                active_job_ids={"8515066_0"},
            )
            document = ledger.documents()[0]

            self.assertEqual(result, {"reconciled": 0, "skipped": 1})
            self.assertEqual(document["status"], "running")
            self.assertEqual(Path(document["active_attempt"]).name, "attempt-0001.json")

    def test_completed_allocation_waits_for_worker_callback(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            ledger.begin_attempt(
                "doc-1", "gpsc5", "8515066", "0", started_epoch=100
            )
            records = [{
                "JobID": "8515066_0",
                "JobIDRaw": "8515703",
                "State": "COMPLETED",
                "Reason": "None",
                "ExitCode": "0:0",
                "MaxRSS": "",
            }]

            result = ledger.reconcile_allocation_records(
                records, [0], "gpsc5", "8515066", now_epoch=127
            )
            document = ledger.documents()[0]

            self.assertEqual(result, {"reconciled": 0, "skipped": 1})
            self.assertEqual(document["status"], "running")
            self.assertFalse(document["terminal"])

    def test_completed_allocation_reconciles_after_callback_deadline(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            ledger.begin_attempt(
                "doc-1", "gpsc5", "8515066", "0", started_epoch=100
            )
            records = [{
                "JobID": "8515066_0",
                "JobIDRaw": "8515703",
                "State": "COMPLETED",
                "Reason": "None",
                "ExitCode": "0:0",
                "MaxRSS": "",
            }]

            first = ledger.reconcile_allocation_records(
                records, [0], "gpsc5", "8515066", now_epoch=5000
            )
            result = ledger.reconcile_allocation_records(
                records,
                [0],
                "gpsc5",
                "8515066",
                now_epoch=5000 + LEDGER.SUCCESS_CALLBACK_STABILIZATION_SECONDS,
            )

            self.assertEqual(first, {"reconciled": 0, "skipped": 1})
            self.assertEqual(result, {"reconciled": 1, "skipped": 0})
            self.assertEqual(ledger.documents()[0]["status"], "retry_pending")

    def test_reconciliation_defers_when_active_job_query_fails(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            index_path = root / "indices.txt"
            index_path.write_text("0\n", encoding="utf-8")
            accounting = mock.Mock(stdout="8515066_0|8515703|job|COMPLETED|None|0:0|||||\n")
            unavailable = subprocess.CalledProcessError(1, ["squeue"])

            with mock.patch.object(
                LEDGER.subprocess,
                "run",
                side_effect=[accounting, unavailable],
            ) as run:
                with self.assertRaises(subprocess.CalledProcessError):
                    ledger.reconcile_slurm_job("gpsc5", "8515066", index_path)

            self.assertTrue(run.call_args_list[1].kwargs["check"])
            self.assertEqual(ledger.documents()[0]["status"], "pending")

    def test_absent_live_job_reconciles_terminal_accounting(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            index_path = root / "indices.txt"
            index_path.write_text("0\n", encoding="utf-8")
            accounting = mock.Mock(
                stdout="8515066_0|8515703|job|FAILED|None|1:0|||||\n"
            )
            live_jobs = mock.Mock(stdout="9999999_0\n")

            with mock.patch.object(
                LEDGER.subprocess,
                "run",
                side_effect=[accounting, live_jobs],
            ):
                result = ledger.reconcile_slurm_job(
                    "gpsc5", "8515066", index_path
                )

            self.assertEqual(
                result, {"reconciled": 1, "skipped": 0, "settled": True}
            )
            self.assertEqual(ledger.documents()[0]["status"], "retry_pending")

    def test_complete_partial_output_is_recovered_before_retry(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            run = root / "run-1"
            run.mkdir()
            (run / "routing_manifest.json").write_text(
                json.dumps({
                    "page_count": 1,
                    "source_pdf": str(root / "doc-1.pdf"),
                    "pages": [{"page_number": 1}],
                }),
                encoding="utf-8",
            )
            (run / "document.json").write_text(
                json.dumps({"pages": {"1": {}}}), encoding="utf-8"
            )
            (run / "document.md").write_text("content", encoding="utf-8")
            (run / "picture_tasks.jsonl").write_text("", encoding="utf-8")
            (run / "chandra_tasks.jsonl").write_text("", encoding="utf-8")
            ledger.begin_attempt("doc-1", "gpsc5", "1", "0", started_epoch=100)
            result = ledger.complete_attempt(
                "doc-1",
                success=False,
                state="NODE_FAIL",
                exit_code="1:0",
                failure_cause="node_failure",
                ended_epoch=101,
            )
            self.assertEqual(result["attempt"]["outcome"], "recovered_success")
            self.assertTrue(result["document"]["terminal"])

    def test_recovered_success_accepts_late_worker_completion(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            run = root / "run-1"
            run.mkdir()
            (run / "routing_manifest.json").write_text(
                json.dumps({
                    "page_count": 1,
                    "source_pdf": str(root / "doc-1.pdf"),
                    "pages": [{"page_number": 1}],
                }),
                encoding="utf-8",
            )
            (run / "document.json").write_text(
                json.dumps({"pages": {"1": {}}}), encoding="utf-8"
            )
            (run / "document.md").write_text("content", encoding="utf-8")
            (run / "picture_tasks.jsonl").write_text("", encoding="utf-8")
            (run / "chandra_tasks.jsonl").write_text("", encoding="utf-8")
            ledger.begin_attempt("doc-1", "gpsc5", "1", "0", started_epoch=100)
            recovered = ledger.complete_attempt(
                "doc-1",
                success=False,
                state="COMPLETED",
                exit_code="0:0",
                ended_epoch=101,
                allocation_terminal_confirmed=True,
            )

            late = ledger.complete_attempt(
                "doc-1",
                success=True,
                state="COMPLETED",
                exit_code="0:0",
                ended_epoch=102,
            )

            self.assertEqual(recovered["attempt"]["outcome"], "recovered_success")
            self.assertEqual(late, recovered)

    def test_incomplete_partial_output_is_archived_not_deleted(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            run = root / "run-1"
            run.mkdir()
            (run / "partial.txt").write_text("keep", encoding="utf-8")
            ledger.begin_attempt("doc-1", "gpsc5", "1", "0", started_epoch=100)

            with self.assertRaisesRegex(RuntimeError, "terminal"):
                ledger.archive_partial_run("doc-1", False, now_epoch=101)
            result = ledger.archive_partial_run("doc-1", True, now_epoch=101)

            archive = Path(str(result["archive_path"]))
            self.assertFalse(run.exists())
            self.assertEqual((archive / "partial.txt").read_text(encoding="utf-8"), "keep")

    def test_resource_failures_retry_without_backoff(self) -> None:
        for cause, expected_delay in (
            ("out_of_memory", 0),
            ("timeout", 0),
            ("extraction_error", 0),
            ("node_failure", 120),
        ):
            with self.subTest(cause=cause), test_directory() as root:
                ledger = self.make_ledger(root, backoff_seconds=(120, 600, 1800))
                document = self.fail_attempt(ledger, cause)

                self.assertEqual(document["status"], "retry_pending")
                self.assertEqual(document["retry_after_epoch"], 101 + expected_delay)

    def test_stale_array_row_does_not_end_newer_attempt(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            document = LEDGER.read_json(ledger.document_path("doc-1"))
            document.update(scheduled_job_id="200", scheduled_array_index=0)
            LEDGER.write_json_atomically(ledger.document_path("doc-1"), document)
            ledger.begin_attempt("doc-1", "gpsc6", "201", "0", started_epoch=100)

            def row(parent: str, state: str) -> dict[str, str]:
                return {
                    "JobID": f"{parent}_0", "JobIDRaw": parent, "State": state,
                    "Reason": "None", "ExitCode": "1:0", "MaxRSS": "",
                }

            stale = ledger.reconcile_allocation_records(
                [row("100", "COMPLETED")], [0], "gpsc5", "100", now_epoch=9000
            )
            self.assertEqual(stale, {"reconciled": 0, "skipped": 1})
            self.assertEqual(ledger.documents()[0]["status"], "running")

            current = ledger.reconcile_allocation_records(
                [row("200", "FAILED")], [0], "gpsc6", "200", now_epoch=9001
            )
            self.assertEqual(current, {"reconciled": 1, "skipped": 0})
            self.assertEqual(ledger.documents()[0]["status"], "retry_pending")

    def test_array_settles_only_when_no_document_depends_on_it(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            document = LEDGER.read_json(ledger.document_path("doc-1"))
            document.update(
                status="running", scheduled_job_id="300", scheduled_array_index=0
            )
            LEDGER.write_json_atomically(ledger.document_path("doc-1"), document)
            ended = [{"JobID": "300_0", "State": "COMPLETED"}]

            self.assertFalse(ledger.array_is_settled("300", ended, 1, set()))
            document["status"] = "retry_pending"
            LEDGER.write_json_atomically(ledger.document_path("doc-1"), document)
            self.assertTrue(ledger.array_is_settled("300", ended, 1, set()))
            self.assertFalse(ledger.array_is_settled("300", ended, 1, {"300_0"}))
            self.assertFalse(ledger.array_is_settled("300", ended, 2, set()))
            self.assertFalse(ledger.array_is_settled(
                "300", [{"JobID": "300_0", "State": "PENDING"}], 1, set()
            ))

    def test_fallback_submission_records_array_positions(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root, document_count=2)
            folder = ledger.root / "fallback-batches" / "fallback-1"
            folder.mkdir(parents=True)
            LEDGER.write_json_atomically(folder / "batch.json", {
                "reservation_id": "fallback-1", "cluster": "gpsc5",
                "document_indices": [2, 1], "status": "planned",
            })

            ledger.record_fallback_submission("fallback-1", True, "400", now_epoch=100)
            positions = {
                item["document_id"]: item["scheduled_array_index"]
                for item in ledger.documents()
            }

            self.assertEqual(positions, {"doc-1": 1, "doc-2": 0})

    def test_retry_plans_batch_documents_by_cluster_and_resource(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root, document_count=2)
            self.fail_attempt(ledger, "out_of_memory", "gpsc5", "1")
            ledger.begin_attempt("doc-2", "gpsc5", "1", "1", started_epoch=100)
            ledger.complete_attempt(
                "doc-2",
                success=False,
                state="OUT_OF_MEMORY",
                exit_code="0:125",
                failure_cause="out_of_memory",
                ended_epoch=101,
                allocation_terminal_confirmed=True,
            )

            batches = ledger.plan_retry_batches(now_epoch=102)

            self.assertEqual(len(batches), 1)
            self.assertEqual(batches[0]["cluster"], "gpsc6")
            self.assertEqual(batches[0]["memory_gb"], 14)
            self.assertEqual(batches[0]["document_indices"], [1, 2])
            self.assertEqual(
                Path(batches[0]["index_path"]).read_text(encoding="utf-8"),
                "0\n1\n",
            )

    def test_repeated_node_failures_add_retry_cooldown_exclusion(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root, document_count=2)
            for document_id, array_index in (("doc-1", "0"), ("doc-2", "1")):
                ledger.begin_attempt(
                    document_id,
                    "gpsc5",
                    "1",
                    array_index,
                    node="node-bad",
                    started_epoch=100,
                )
                ledger.complete_attempt(
                    document_id,
                    success=False,
                    state="NODE_FAIL",
                    exit_code="1:0",
                    failure_cause="node_failure",
                    ended_epoch=101,
                    allocation_terminal_confirmed=True,
                )

            for document in ledger.documents():
                document["next_cluster"] = "gpsc5"
                LEDGER.write_json_atomically(
                    ledger.document_path(document["document_id"]), document
                )

            health = ledger.node_health(now_epoch=102)
            batch = ledger.plan_retry_batches(now_epoch=102)[0]

            self.assertTrue(health["node-bad"]["cooling_down"])
            self.assertEqual(health["node-bad"]["failure_streak"], 2)
            self.assertEqual(batch["excluded_nodes"], ["node-bad"])

    def test_retry_order_prefers_checkpointed_near_complete_document(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root, document_count=2)
            for document_id, array_index in (("doc-1", "0"), ("doc-2", "1")):
                document = LEDGER.read_json(ledger.document_path(document_id))
                document["resource_inspection"] = {"page_count": 10}
                LEDGER.write_json_atomically(ledger.document_path(document_id), document)
                ledger.begin_attempt(
                    document_id, "gpsc5", "1", array_index, started_epoch=50
                )
                ledger.complete_attempt(
                    document_id,
                    success=False,
                    state="NODE_FAIL",
                    exit_code="1:0",
                    failure_cause="node_failure",
                    ended_epoch=100,
                    allocation_terminal_confirmed=True,
                )

            checkpoint_root = root / "page-checkpoints" / "hash-2"
            for page_number in range(1, 10):
                (checkpoint_root / f"p{page_number:06d}" / "g0001").mkdir(
                    parents=True
                )

            batch = ledger.plan_retry_batches(now_epoch=101)[0]

            self.assertEqual(batch["document_indices"], [2, 1])
            features = batch["scheduling"]["doc-2"]
            self.assertEqual(features["completed_pages"], 9)
            self.assertEqual(features["completion_fraction"], 0.9)
            self.assertEqual(features["measured_attempt_seconds"], 50.0)

    def test_retry_waits_for_exact_allocation_terminal_confirmation(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            ledger.begin_attempt(
                "doc-1", "gpsc5", "8515703", "0", started_epoch=100
            )
            ledger.complete_attempt(
                "doc-1",
                success=False,
                state="FAILED",
                exit_code="1:0",
                failure_cause="node_failure",
                ended_epoch=101,
            )

            self.assertEqual(ledger.plan_retry_batches(now_epoch=102), [])
            ledger.reconcile_allocation_records(
                [{
                    "JobID": "8515066_0",
                    "JobIDRaw": "8515703",
                    "State": "COMPLETED",
                    "Reason": "None",
                    "ExitCode": "0:0",
                }],
                [0],
                "gpsc5",
                "8515066",
                now_epoch=103,
            )

            batches = ledger.plan_retry_batches(now_epoch=104)
            self.assertEqual(len(batches), 1)
            self.assertEqual(batches[0]["cluster"], "gpsc6")

    def test_retry_submission_failure_returns_documents_to_bounded_policy(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            self.fail_attempt(ledger, "node_failure", "gpsc5", "1")
            batch = ledger.plan_retry_batches(now_epoch=102)[0]

            ledger.record_retry_submission(
                batch["reservation_id"],
                False,
                error="sbatch rejected request",
                now_epoch=103,
            )
            document = ledger.documents()[0]

            self.assertEqual(document["failure_cause"], "submission_failure")
            self.assertEqual(document["attempt_count"], 2)
            self.assertEqual(document["status"], "retry_pending")

    def test_restart_recovers_inflight_retry_and_fallback_batches(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            self.fail_attempt(ledger, "node_failure")
            retry = ledger.plan_retry_batches(now_epoch=102)[0]
            ledger.mark_submission_started(
                "retry", retry["reservation_id"], "pdf-retry-reservation", 103
            )

            reopened = LEDGER.CpuAttemptLedger.open(root / "ledger")
            planned = reopened.plan_retry_batches(now_epoch=104)
            self.assertEqual(len(planned), 1)
            self.assertEqual(planned[0]["reservation_id"], retry["reservation_id"])
            self.assertEqual(planned[0]["status"], "submitting")

            document = reopened.documents()[0]
            document.update(
                status="chandra_fallback_pending",
                fallback_after_epoch=0,
                last_allocation_terminal=True,
            )
            LEDGER.write_json_atomically(
                reopened.document_path(document["document_id"]), document
            )
            fallback = reopened.plan_fallback_batch(now_epoch=105)
            assert fallback is not None
            reopened.mark_submission_started(
                "fallback",
                fallback["reservation_id"],
                "pdf-fallback-reservation",
                106,
            )
            recovered = LEDGER.CpuAttemptLedger.open(
                root / "ledger"
            ).plan_fallback_batch(now_epoch=107)
            assert recovered is not None
            self.assertEqual(recovered["reservation_id"], fallback["reservation_id"])
            self.assertEqual(recovered["status"], "submitting")

    def test_aborted_success_producer_is_republished(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            document = ledger.documents()[0]
            document.update(status="success", terminal=True)
            LEDGER.write_json_atomically(
                ledger.document_path(document["document_id"]), document
            )
            queue_root = root / "queue"
            producer_path = queue_root / "producers" / "000001.json"
            producer_path.parent.mkdir(parents=True)
            producer_path.write_text(
                json.dumps({"status": "failed", "publication_state": "aborted"}),
                encoding="utf-8",
            )

            class FakeQueue:
                def publish_document(self, *args, **kwargs):
                    producer_path.write_text(
                        json.dumps({"status": "success"}), encoding="utf-8"
                    )

            fake_module = types.SimpleNamespace(
                GpuTaskQueue=types.SimpleNamespace(open=lambda _root: FakeQueue())
            )
            with mock.patch.dict(sys.modules, {"gpu_task_queue": fake_module}):
                result = ledger.sync_producers(
                    queue_root, root / "runs.txt", root / "statuses"
                )

            self.assertEqual(result["published"], 1)
            self.assertEqual(
                (root / "statuses" / "000001.status").read_text(encoding="utf-8"),
                "success\n",
            )

    def test_persistent_producer_publication_failure_is_terminal(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            document = ledger.documents()[0]
            document.update(status="success", terminal=True)
            LEDGER.write_json_atomically(
                ledger.document_path(document["document_id"]), document
            )
            queue_root = root / "queue"
            producer_path = queue_root / "producers" / "000001.json"
            producer_path.parent.mkdir(parents=True)
            publication_calls = 0

            class FakeQueue:
                def publish_document(self, *args, **kwargs):
                    nonlocal publication_calls
                    publication_calls += 1
                    raise OSError("shared filesystem unavailable")

                def record_producer_failure(self, *args, **kwargs):
                    producer_path.write_text(
                        json.dumps({"status": "failed"}), encoding="utf-8"
                    )

            fake_module = types.SimpleNamespace(
                GpuTaskQueue=types.SimpleNamespace(open=lambda _root: FakeQueue())
            )
            with mock.patch.dict(sys.modules, {"gpu_task_queue": fake_module}):
                first = ledger.sync_producers(
                    queue_root, root / "runs.txt", root / "statuses"
                )
                second = ledger.sync_producers(
                    queue_root, root / "runs.txt", root / "statuses"
                )
                third = ledger.sync_producers(
                    queue_root, root / "runs.txt", root / "statuses"
                )
                fourth = ledger.sync_producers(
                    queue_root, root / "runs.txt", root / "statuses"
                )

            self.assertEqual(first["missing"], 1)
            self.assertEqual(second["missing"], 1)
            self.assertEqual(third["missing"], 0)
            self.assertEqual(fourth["missing"], 0)
            self.assertEqual(publication_calls, 3)
            saved = LEDGER.read_json(
                ledger.document_path(document["document_id"])
            )
            self.assertTrue(saved["producer_publication_terminal"])
            self.assertEqual(third["failed"], 1)
            self.assertEqual(
                (root / "statuses" / "000001.status").read_text(encoding="utf-8"),
                "failed\n",
            )

    def test_restart_reads_identical_durable_status(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            self.fail_attempt(ledger, "node_failure")
            before = ledger.status()
            reopened = LEDGER.CpuAttemptLedger.open(root / "ledger")
            self.assertEqual(reopened.status(), before)

    def test_document_lock_rejects_duplicate_coordinator_action(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            with mock.patch.object(LEDGER, "DOCUMENT_LOCK_WAIT_SECONDS", 0):
                with LEDGER.document_lock(ledger.root, "doc-1"):
                    with self.assertRaisesRegex(RuntimeError, "already locked"):
                        with LEDGER.document_lock(ledger.root, "doc-1"):
                            pass

    def test_document_lock_waits_for_short_concurrent_holder(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            acquired = threading.Event()
            release = threading.Event()

            def hold_lock() -> None:
                with LEDGER.document_lock(ledger.root, "doc-1"):
                    acquired.set()
                    release.wait(5)

            holder = threading.Thread(target=hold_lock)
            holder.start()
            self.assertTrue(acquired.wait(5))
            threading.Timer(0.5, release.set).start()
            with LEDGER.document_lock(ledger.root, "doc-1"):
                self.assertTrue(release.is_set())
            holder.join(5)

    def test_expired_document_lock_is_reclaimed(self) -> None:
        with test_directory() as root:
            ledger = self.make_ledger(root)
            lock = ledger.root / "locks" / "doc-1.lock"
            lock.mkdir()
            LEDGER.write_json_atomically(
                lock / "owner.json",
                {"owner_token": "dead", "expires_epoch": 1},
            )

            with LEDGER.document_lock(ledger.root, "doc-1"):
                owner = LEDGER.read_json(lock / "owner.json")
                self.assertNotEqual(owner["owner_token"], "dead")

            self.assertFalse(lock.exists())


if __name__ == "__main__":
    unittest.main()
