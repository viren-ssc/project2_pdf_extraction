"""Tests for durable GPU rebalance observations and requests."""

from __future__ import annotations

import sys
import shutil
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest import mock


FINAL = Path(__file__).parent
sys.path.insert(0, str(FINAL))
import dynamic_gpu_rebalancer as REBALANCER
from reserved_rebalancing import (
    QueueEstimate,
    RebalanceDecision,
    RebalancePolicy,
    RebalanceSettings,
)


@contextmanager
def test_directory():
    root = Path("outputs/test-temp") / f"rebalance-{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True)
    try:
        yield root.resolve()
    finally:
        shutil.rmtree(root, ignore_errors=True)


class DynamicGpuRebalancerTests(unittest.TestCase):
    def test_publish_request_is_idempotent(self) -> None:
        with test_directory() as root:
            (root / "switch-requests").mkdir()
            service = {
                "slot": 2,
                "generation": 3,
                "job_id": "100",
                "gpu_uuid": "GPU-2",
            }
            decision = RebalanceDecision(
                source_model="chandra",
                target_model="granite",
                old_layout={"chandra": 4, "granite": 4},
                new_layout={"chandra": 3, "granite": 5},
                desired_layout={"chandra": 1, "granite": 7},
                current_completion_seconds=1000,
                predicted_completion_seconds=500,
                predicted_seconds_saved=500,
                required_seconds_saved=100,
            )
            path = REBALANCER.publish_request(root, service, decision, 100)
            first = path.read_bytes()
            REBALANCER.publish_request(root, service, decision, 200)
            self.assertEqual(path.read_bytes(), first)
            value = REBALANCER.optional_object(path)
            self.assertEqual(value["target_generation"], 4)
            self.assertEqual(value["gpu_uuid"], "GPU-2")

    def test_active_services_rejects_stale_generation(self) -> None:
        with test_directory() as root:
            (root / "health").mkdir()
            REBALANCER.write_atomic(root / "health" / "slot-0.json", {
                "slot": 0,
                "service_generation": 1,
                "model_kind": "chandra",
                "vllm_metrics_ok": True,
                "sampled_epoch": 100,
                "port": 8000,
                "server_pid": 10,
            })
            with mock.patch.object(REBALANCER, "latest_accepted", return_value={
                "slot": 0,
                "generation": 2,
                "model_kind": "chandra",
                "port": 8000,
                "server_pid": 10,
            }):
                self.assertEqual(REBALANCER.active_services(root, 100), [])

    def test_select_slot_prefers_longest_dwell(self) -> None:
        policy = mock.Mock()
        policy.failed_switches_by_slot = {}
        policy.last_transition_by_slot = {0: 100, 1: 50}
        policy.settings.maximum_switch_failures = 2
        policy.settings.minimum_dwell_seconds = 10
        decision = mock.Mock(source_model="chandra")
        slot = REBALANCER.select_slot(
            [
                {"slot": 0, "model_kind": "chandra"},
                {"slot": 1, "model_kind": "chandra"},
            ],
            decision,
            policy,
            1000,
        )
        self.assertEqual(slot, 1)

    def test_switch_event_is_applied_only_once(self) -> None:
        with test_directory() as root:
            event_root = root / "model-switch-events"
            event_root.mkdir()
            REBALANCER.write_atomic(event_root / "100-slot-2.json", {
                "slot": 2,
                "status": "rolled_back",
                "completed_epoch": 100,
            })
            policy = RebalancePolicy(settings=RebalanceSettings())
            processed = REBALANCER.apply_switch_events(root, policy, {})
            self.assertEqual(policy.failed_switches_by_slot, {2: 1})
            REBALANCER.apply_switch_events(
                root, policy, {"processed_switch_events": processed}
            )
            self.assertEqual(policy.failed_switches_by_slot, {2: 1})

    def test_fifth_observation_publishes_only_one_request(self) -> None:
        with test_directory() as root:
            for name in (
                "switch-requests", "model-switch-events",
                "rebalance-snapshots",
            ):
                (root / name).mkdir()
            services = [
                {
                    "slot": slot,
                    "generation": 1,
                    "job_id": str(100 + slot),
                    "gpu_uuid": f"GPU-{slot}",
                    "model_kind": "chandra" if slot < 4 else "granite",
                }
                for slot in range(8)
            ]
            queue = mock.Mock()
            queue.status.return_value = {"production_complete": False}
            estimates = {
                "chandra": QueueEstimate(1, 0, 1),
                "granite": QueueEstimate(100, 0, 100),
            }
            settings = RebalanceSettings(switch_cost_seconds=1)
            with mock.patch.object(
                REBALANCER.GpuTaskQueue, "open", return_value=queue
            ), mock.patch.object(
                REBALANCER, "active_services", return_value=services
            ), mock.patch.object(
                REBALANCER, "queue_estimates", return_value=estimates
            ):
                for sample in range(5):
                    snapshot = REBALANCER.sample_once(
                        root / "queue", root, settings, 1800 + sample
                    )
            self.assertIsNotNone(snapshot["request"])
            requests = list((root / "switch-requests").glob("slot-*.json"))
            self.assertEqual(len(requests), 1)
            self.assertEqual(
                REBALANCER.optional_object(requests[0])["target_model"],
                "granite",
            )


if __name__ == "__main__":
    unittest.main()
