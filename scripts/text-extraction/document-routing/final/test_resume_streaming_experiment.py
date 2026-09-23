"""Tests for fail-closed streaming experiment recovery plans."""

from __future__ import annotations

import importlib.util
import json
import shutil
import unittest
import uuid
from argparse import Namespace
from contextlib import contextmanager
from pathlib import Path
from unittest import mock


FINAL = Path(__file__).parent
ROOT = FINAL.parents[3]
spec = importlib.util.spec_from_file_location(
    "resume_streaming_experiment", FINAL / "resume_streaming_experiment.py"
)
assert spec and spec.loader
RESUME = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RESUME)


@contextmanager
def test_directory():
    root = FINAL / f".resume-test-{uuid.uuid4().hex}"
    root.mkdir()
    try:
        yield root.resolve()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


class ResumeStreamingExperimentTests(unittest.TestCase):
    def make_experiment(self, root: Path) -> tuple[Path, Path, Path]:
        experiment = root / "state" / "family_optimized"
        output_parent = root / "outputs"
        output = output_parent / "family_optimized"
        experiment.mkdir(parents=True)
        output.mkdir(parents=True)
        configuration = {
            "schema_version": "scale-recovery-1.0",
            "experiment_phase": "optimized",
            "storage": {
                "experiment_root": str(experiment),
                "output_root": str(output_parent),
                "run_group": "family_optimized",
                "run_output_root": str(output),
            },
            "cpu": {
                "array_concurrency_mode": "unlimited",
                "page_checkpointing": {"schema_version": "page-checkpoint-1.0"},
            },
            "gpu": {
                "worker_replacement_limit": 3,
                "requested_service_count": 8,
                "startup_minimum_services": 2,
                "client_concurrency": {"chandra": 16, "granite": 16},
                "gpu_memory_utilization": 0.9,
                "max_num_seqs": {"chandra": 16, "granite": 16},
                "rebalancing_mode": "enabled",
                "rebalancing_poll_seconds": 60,
                "rebalancing_persistence_samples": 5,
                "rebalancing_min_dwell_seconds": 1800,
                "rebalancing_benefit_multiplier": 2.0,
                "rebalancing_switch_cost_seconds": 300,
                "rebalancing_max_switch_failures": 2,
                "idle_release_seconds": 900,
                "chandra_max_source_pixels": 100000000,
                "chandra_max_input_pixels": 6291456,
                "chandra_max_input_edge": 4096,
                "granite_model_id": "granite",
                "chandra_model_id": "chandra",
            },
            "finalization": {
                "array_concurrency_mode": "25",
                "batch_size": 100,
            },
            "coordinator": {
                "poll_seconds": 30,
                "queue_snapshot_seconds": 60,
                "timeout_seconds": 100800,
            },
            "chandra_routing_mode": "shadow",
            "chandra_failure_fallback": "enabled",
        }
        write_json(experiment / "resource_configuration.json", configuration)
        (experiment / "source_pdf_list.txt").write_text("a\nb\n", encoding="utf-8")
        (experiment / "documents.jsonl").write_text("{}\n{}\n", encoding="utf-8")
        (experiment / "run_folders.txt").write_text(
            f"{output / 'family_optimized_000001_a'}\n"
            f"{output / 'family_optimized_000002_b'}\n",
            encoding="utf-8",
        )
        (experiment / "job_ids.tsv").write_text(
            "stage\tcluster\tjob_id\ncoordinator\tgpsc5\t123\n",
            encoding="utf-8",
        )
        write_json(experiment / "cpu-attempt-ledger/ledger_metadata.json", {
            "schema_version": "cpu-attempt-ledger-1.0",
            "expected_documents": 2,
            "created_epoch": 100,
        })
        write_json(experiment / "gpu-queue/queue_metadata.json", {
            "schema_version": "1.3",
            "experiment_root": str(experiment),
            "trusted_output_root": str(output_parent),
            "run_prefix": "family_optimized",
            "expected_producers": 2,
            "initialized_epoch": 101,
        })
        write_json(experiment / "finalize-queue/queue_metadata.json", {
            "schema_version": "1.1-finalization-heartbeats",
            "gpu_queue_root": str(experiment / "gpu-queue"),
            "run_folder_list": str(experiment / "run_folders.txt"),
            "expected_documents": 2,
            "created_epoch": 102,
        })
        return experiment, output, root / "state" / "service-sessions" / "recovery"

    def arguments(
        self, experiment: Path, output: Path, session: Path, plan: Path
    ) -> Namespace:
        return Namespace(
            project_root=ROOT,
            experiment_root=experiment,
            output_root=output,
            run_family="family",
            service_session_root=session,
            expected_project_commit="commit",
            recovery_id="r1",
            output=plan,
        )

    @mock.patch.object(RESUME, "command_json")
    @mock.patch.object(RESUME, "checkout_is_clean", return_value=True)
    @mock.patch.object(RESUME, "current_commit", return_value="commit")
    def test_plan_preserves_partial_status_and_revalidates(
        self, _commit, _clean, command_json
    ) -> None:
        command_json.side_effect = [
            {"terminal_documents": 1, "running": 1},
            {"successful_tasks": 3, "expired_claims": 1},
            {"pipeline_complete": 1, "pending_documents": 1},
        ] * 3
        with test_directory() as root:
            experiment, output, session = self.make_experiment(root)
            plan_path = experiment / "recoveries/r1/plan.json"
            plan = RESUME.create_plan(
                self.arguments(experiment, output, session, plan_path)
            )
            self.assertEqual(plan["expected_documents"], 2)
            self.assertEqual(plan["status"]["gpu"]["expired_claims"], 1)
            self.assertEqual(plan["status"]["finalization"]["pipeline_complete"], 1)
            verified = RESUME.verify_plan(plan_path)
            self.assertEqual(verified["immutable_sha256"], plan["immutable_sha256"])
            values = RESUME.controller_values(verified)
            self.assertEqual(len(values), 35)
            self.assertEqual(values[33:], ["8", "2"])

            session.mkdir(parents=True)
            write_json(session / "session.json", {
                "schema_version": "vision-service-session-1.1",
                "project_commit": "commit",
                "models": {"chandra": "chandra", "granite": "granite"},
            })
            RESUME.verify_plan(plan_path, allow_existing_session=True)

    @mock.patch.object(RESUME, "command_json", return_value={})
    @mock.patch.object(RESUME, "checkout_is_clean", return_value=True)
    @mock.patch.object(RESUME, "current_commit", return_value="commit")
    def test_plan_rejects_identity_and_safety_mismatches(
        self, _commit, _clean, _status
    ) -> None:
        with test_directory() as root:
            experiment, output, session = self.make_experiment(root)
            with self.assertRaisesRegex(ValueError, "Run family"):
                RESUME.validate_plan_inputs(
                    ROOT, experiment, output, "family-wrong", session, "commit"
                )
            (experiment / "gpu-queue/stop.json").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "Stopped GPU"):
                RESUME.validate_plan_inputs(
                    ROOT, experiment, output, "family", session, "commit"
                )
            (experiment / "gpu-queue/stop.json").unlink()
            session.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "must not already exist"):
                RESUME.validate_plan_inputs(
                    ROOT, experiment, output, "family", session, "commit"
                )

    def test_shell_contract_uses_new_session_and_existing_queues(self) -> None:
        wrapper = (
            ROOT / "slurm/scale-experiment/resume_chandra_streaming_pipeline.sh"
        ).read_text(encoding="utf-8")
        controller = (
            ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh"
        ).read_text(encoding="utf-8")
        submitter = (
            ROOT / "slurm/scale-experiment/submit_resumed_coordinator.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("plan|submit", wrapper)
        self.assertIn("check_no_live_experiment_jobs", wrapper)
        self.assertIn("RECOVERY_PLAN", controller)
        self.assertIn("submit_resumed_coordinator.sh", controller)
        self.assertIn("VISION_GPU_COUNT=${values[33]}", wrapper)
        self.assertIn("VISION_STARTUP_MIN_GPUS=${values[34]}", wrapper)
        self.assertNotIn(" initialize ", submitter)
        self.assertIn("VISION_GPU_COUNT=${settings[16]}", submitter)
        self.assertIn("VISION_STARTUP_MIN_GPUS=${settings[17]}", submitter)
        self.assertIn("cpu-attempt-ledger", submitter)
        self.assertIn("gpu-queue", submitter)
        self.assertIn("finalize-queue", submitter)

    def test_resumed_coordinator_exports_every_required_setting(self) -> None:
        coordinator = (
            ROOT / "slurm/scale-experiment/run_multicluster_coordinator.sh"
        ).read_text(encoding="utf-8")
        submitter = (
            ROOT / "slurm/scale-experiment/submit_resumed_coordinator.sh"
        ).read_text(encoding="utf-8")
        required_block = coordinator.split("for name in ", 1)[1].split("\ndo", 1)[0]
        required = required_block.replace("\\", " ").split()
        export_line = next(
            line for line in submitter.splitlines()
            if line.startswith("export_values=")
        )
        missing = [name for name in required if f"{name}=" not in export_line]
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
