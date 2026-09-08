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
            "schema_version": "chandra-streaming-preflight-1.0",
            "passed": True,
            "service_session_root": str(Path("session").resolve()),
            "project_commit": "abc123",
            "completed_pdfs": 25,
            "successful_task_types": ["chart", "photograph", "chandra_ocr"],
            "service_identities": ["a", "b", "c", "d"],
            "launch_profile_sha256": PREFLIGHT.launch_profile_fingerprint(configuration),
        }
        read.side_effect = [artifact, configuration, artifact]
        services.return_value = [
            {"job_id": value, "slot": index, "generation": 1, "gpu_uuid": f"GPU-{index}"}
            for index, value in enumerate(("a", "b", "c", "d"))
        ]
        artifact["service_identities"] = [f"{value}:{index}:1" for index, value in enumerate(("a", "b", "c", "d"))]
        artifact["gpu_uuids"] = [f"GPU-{index}" for index in range(4)]
        artifact["services"] = [
            {
                "slot": index,
                "identity": f"{value}:{index}:1",
                "gpu_uuid": f"GPU-{index}",
            }
            for index, value in enumerate(("a", "b", "c", "d"))
        ]
        PREFLIGHT.verify_artifact(Path("artifact.json"), Path("session"), "abc123", Path("configuration.json"))
        with self.assertRaises(ValueError):
            PREFLIGHT.verify_artifact(Path("artifact.json"), Path("session"), "different", Path("configuration.json"))


if __name__ == "__main__":
    unittest.main()
