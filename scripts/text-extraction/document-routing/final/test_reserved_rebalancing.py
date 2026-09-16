"""Tests for time-based dynamic GPU rebalancing policy."""

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent))

from reserved_rebalancing import (
    QueueEstimate,
    RebalancePolicy,
    RebalanceSettings,
)


class ReservedRebalancingTests(unittest.TestCase):
    def estimates(self, chandra: float, granite: float):
        return {
            "chandra": QueueEstimate(1, 0, chandra),
            "granite": QueueEstimate(1, 0, granite),
        }

    def test_requires_five_observations_and_moves_one_slot(self):
        policy = RebalancePolicy(settings=RebalanceSettings(switch_cost_seconds=10))
        estimates = self.estimates(100, 10_000)
        eligible = {"chandra": [0, 1, 2, 3], "granite": [4, 5, 6, 7]}
        for sample in range(4):
            self.assertIsNone(policy.observe(
                estimates, 1800 + sample, production_complete=False,
                eligible_source_slots=eligible,
            ))
        decision = policy.observe(
            estimates, 1804, production_complete=False,
            eligible_source_slots=eligible,
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.new_layout, {"chandra": 3, "granite": 5})

    def test_producers_open_preserves_one_slot_for_each_model(self):
        policy = RebalancePolicy()
        desired = policy.desired_layout(
            self.estimates(0.001, 100_000), production_complete=False
        )
        self.assertEqual(desired, {"chandra": 1, "granite": 7})

    def test_closed_empty_queue_allows_all_eight_slots(self):
        policy = RebalancePolicy()
        estimates = {
            "chandra": QueueEstimate(0, 0, 1),
            "granite": QueueEstimate(1, 0, 100),
        }
        desired = policy.desired_layout(
            estimates, production_complete=True
        )
        self.assertEqual(desired, {"chandra": 0, "granite": 8})

    def test_switch_cost_gate_rejects_small_benefit(self):
        policy = RebalancePolicy(settings=RebalanceSettings(
            persistence_samples=1, switch_cost_seconds=10_000,
        ))
        decision = policy.observe(
            self.estimates(10, 100), 1800, production_complete=False,
            eligible_source_slots={"chandra": [0], "granite": [4]},
        )
        self.assertIsNone(decision)

    def test_dwell_and_two_failures_freeze_slots(self):
        policy = RebalancePolicy(settings=RebalanceSettings(
            persistence_samples=1, switch_cost_seconds=0,
        ))
        policy.last_transition_by_slot[0] = 1700
        policy.record_failure(1)
        policy.record_failure(1)
        decision = policy.observe(
            self.estimates(1, 10_000), 1800, production_complete=False,
            eligible_source_slots={"chandra": [0, 1], "granite": [4]},
        )
        self.assertIsNone(decision)

    def test_retry_and_expected_arrivals_increase_estimate(self):
        estimate = QueueEstimate(
            pending=2, active=1, expected_arrivals=2,
            service_seconds=10, retry_rate=0.2,
        )
        self.assertEqual(estimate.task_seconds, 60)


if __name__ == "__main__":
    unittest.main()
