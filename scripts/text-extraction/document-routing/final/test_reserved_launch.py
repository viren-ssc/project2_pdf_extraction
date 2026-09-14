"""Static and pure checks for reserved-allocation launch safety."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[4]
FINAL = Path(__file__).parent
sys.path.insert(0, str(FINAL))
SPEC = importlib.util.spec_from_file_location(
    "preflight_gate", FINAL / "preflight_gate.py"
)
assert SPEC and SPEC.loader
PREFLIGHT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREFLIGHT)


class ReservedLaunchTests(unittest.TestCase):
    def test_launch_fingerprint_allows_only_phase_specific_routing_mode(self) -> None:
        preflight = {
            "cpu": {"array_concurrency_mode": "unlimited"},
            "chandra_routing_mode": "enabled",
        }
        scale = {
            "cpu": {"array_concurrency_mode": "unlimited"},
            "chandra_routing_mode": "shadow",
        }

        self.assertEqual(
            PREFLIGHT.launch_profile_fingerprint(preflight),
            PREFLIGHT.launch_profile_fingerprint(scale),
        )
        scale["cpu"]["array_concurrency_mode"] = "bounded"
        self.assertNotEqual(
            PREFLIGHT.launch_profile_fingerprint(preflight),
            PREFLIGHT.launch_profile_fingerprint(scale),
        )

    def test_supervisor_uses_cross_cluster_srun_and_global_acceptance(self) -> None:
        supervisor = (ROOT / "slurm/scale-experiment/run_reserved_vllm_supervisor.sh").read_text()
        slot = (ROOT / "slurm/scale-experiment/run_reserved_vllm_slot.sh").read_text()
        self.assertIn('squeue -h -M "$RESERVED_ALLOCATION_CLUSTER"', supervisor)
        self.assertIn('srun -M "$RESERVED_ALLOCATION_CLUSTER"', supervisor)
        self.assertEqual(supervisor.count("launch_slot "), 4)
        for port in (8000, 8010, 8011, 8012):
            self.assertIn(str(port), supervisor)
        self.assertIn("services.accepted", supervisor)
        self.assertIn('while [[ ! -f "$accept_file" ]]', slot)
        self.assertIn("fail-open-tasks", supervisor)
        self.assertIn("supervisor.success", supervisor)

    def test_reserved_mode_is_isolated_from_active_entrypoints(self) -> None:
        coordinator = (ROOT / "slurm/scale-experiment/run_multicluster_coordinator.sh").read_text()
        submitter = (ROOT / "slurm/scale-experiment/submit_multicluster_experiment.sh").read_text()
        slot = (ROOT / "slurm/scale-experiment/run_reserved_vllm_slot.sh").read_text()
        self.assertIn("Reserved parent-allocation mode is historical", coordinator)
        self.assertIn("Reserved parent-allocation mode is historical", submitter)
        self.assertIn('bash "$PROJECT_ROOT/slurm/final/run_model_queue_worker.sh"', slot)

    @mock.patch.object(PREFLIGHT, "validate_live_services")
    @mock.patch.object(PREFLIGHT, "read_object")
    def test_preflight_verification_is_bound_to_commit_and_services(
        self, read: mock.Mock, services: mock.Mock
    ) -> None:
        configuration = {"cpu": {"array_concurrency_mode": "unlimited"}}
        artifact = {
            "schema_version": PREFLIGHT.PREFLIGHT_SCHEMA_VERSION,
            "passed": True,
            "service_session_root": str(Path("session").resolve()),
            "project_commit": "abc123",
            "valid_pdfs": PREFLIGHT.PREFLIGHT_DOCUMENTS,
            "cpu_successes": PREFLIGHT.PREFLIGHT_DOCUMENTS,
            "completed_pdfs": 25,
            "successful_gpu_tasks": 3,
            "failed_gpu_tasks": 0,
            "terminal_gpu_tasks": 3,
            "gpu_tasks_published": 3,
            "gpu_success_rate": 1.0,
            "gpu_queue_complete": True,
            "thresholds": {
                "minimum_cpu_successes": PREFLIGHT.MIN_CPU_SUCCESSES,
                "minimum_completed_pdfs": PREFLIGHT.MIN_PIPELINE_COMPLETE,
                "minimum_gpu_success_rate": PREFLIGHT.MIN_GPU_SUCCESS_RATE,
            },
            "successful_task_types": ["chart", "photograph", "chandra_ocr"],
            "service_identities": ["a", "b", "c", "d"],
            "launch_profile_sha256": PREFLIGHT.launch_profile_fingerprint(configuration),
        }
        read.side_effect = [artifact, configuration, artifact]
        services.return_value = [
            {
                "job_id": value,
                "slot": index,
                "generation": 1,
                "gpu_uuid": f"GPU-{index}",
                "model_kind": model_kind,
                "model_id": model_id,
            }
            for index, (value, model_kind, model_id) in enumerate((
                ("a", "chandra", "datalab-to/chandra-ocr-2"),
                ("b", "chandra", "datalab-to/chandra-ocr-2"),
                ("c", "granite", "ibm-granite/granite-vision-4.1-4b"),
                ("d", "granite", "ibm-granite/granite-vision-4.1-4b"),
            ))
        ]
        artifact["service_identities"] = [
            f"{value}:{index}:1"
            for index, value in enumerate(("a", "b", "c", "d"))
        ]
        artifact["gpu_uuids"] = [f"GPU-{index}" for index in range(4)]
        artifact["services"] = [
            {
                "slot": index,
                "identity": f"{value}:{index}:1",
                "gpu_uuid": f"GPU-{index}",
                "model_kind": model_kind,
                "model_id": model_id,
            }
            for index, (value, model_kind, model_id) in enumerate((
                ("a", "chandra", "datalab-to/chandra-ocr-2"),
                ("b", "chandra", "datalab-to/chandra-ocr-2"),
                ("c", "granite", "ibm-granite/granite-vision-4.1-4b"),
                ("d", "granite", "ibm-granite/granite-vision-4.1-4b"),
            ))
        ]
        PREFLIGHT.verify_artifact(
            Path("artifact.json"),
            Path("session"),
            "abc123",
            Path("configuration.json"),
        )
        with self.assertRaises(ValueError):
            PREFLIGHT.verify_artifact(
                Path("artifact.json"),
                Path("session"),
                "different",
                Path("configuration.json"),
            )


if __name__ == "__main__":
    unittest.main()
