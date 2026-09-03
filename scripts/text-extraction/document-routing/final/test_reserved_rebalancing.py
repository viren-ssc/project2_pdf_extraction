import unittest

from reserved_rebalancing import QueueEstimate, RebalancePolicy


class ReservedRebalancingTests(unittest.TestCase):
    def test_requires_two_observations_and_moves_one_replica(self):
        policy = RebalancePolicy(last_transition_epoch=0)
        granite = QueueEstimate(100, 0, 10)
        chandra = QueueEstimate(1, 0, 1)
        self.assertIsNone(policy.observe(granite, chandra, 1800))
        self.assertEqual(policy.observe(granite, chandra, 1801), (2, 2))

    def test_dwell_time_blocks_early_switch(self):
        policy = RebalancePolicy(last_transition_epoch=1000)
        estimate = QueueEstimate(100, 0, 10)
        self.assertIsNone(policy.observe(estimate, QueueEstimate(1, 0, 1), 2000))

    def test_sealed_empty_queue_can_drain_to_four(self):
        policy = RebalancePolicy(layout=(2, 2), last_transition_epoch=0)
        empty = QueueEstimate(0, 0, 1)
        busy = QueueEstimate(10, 1, 1)
        self.assertIsNone(policy.observe(empty, busy, 1800, cpu_sealed=True))
        self.assertEqual(policy.observe(empty, busy, 1801, cpu_sealed=True), (1, 3))


if __name__ == "__main__":
    unittest.main()
