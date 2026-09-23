"""Tests for canary and matched scale readiness decisions."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


SCRIPT_FOLDER = Path(__file__).resolve().parent
if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

import scale_readiness_gate as GATE  # noqa: E402


def summary(valid: int, completed: int, throughput: float = 100.0) -> dict:
    return {
    "requested_resources": {"experiment_phase": "canary"},
        "valid_pdfs": valid,
        "pipeline_complete": completed,
        "completed_pdfs_per_hour": throughput,
        "completed_pages_per_hour": throughput * 5,
        "gpu_task_successes": 95,
        "gpu_task_failures": 5,
        "gpu_queue_complete": True,
        "gpu_publication_errors": 0,
        "finalized_with_terminal_gpu_failures": 0,
        "partial_report": False,
        "gpu_retry_count": 2,
        "baseline_metrics": {
            "cpu_attempts": {"retry_attempts": 3},
            "cpu_hours_per_completed_pdf": 0.1,
            "gpu_hours_per_completed_pdf": 0.05,
        },
    }


def quality(score: float, name: str = "controlled-final") -> dict:
    return {
        "evaluation_name": name,
        "results": [
            {"pdf_name": "one.pdf", "content_accuracy": score},
            {"pdf_name": "two.pdf", "content_accuracy": score},
        ],
    }


class ScaleReadinessGateTests(unittest.TestCase):
    def test_canary_accepts_complete_run_of_any_size(self) -> None:
        for valid, completed in ((100, 95), (37, 36)):
            with self.subTest(valid=valid):
                result = GATE.evaluate_canary(summary(valid, completed))

                self.assertTrue(result["passed"])
                self.assertEqual(result["blocking_issues"], [])

    def test_canary_rejects_partial_or_empty_run(self) -> None:
        value = summary(0, 0)
        value["partial_report"] = True

        result = GATE.evaluate_canary(value)

        self.assertFalse(result["passed"])
        self.assertIn("canary_has_no_valid_pdfs", result["blocking_issues"])
        self.assertIn("summary_is_partial", result["blocking_issues"])

    def test_comparison_requires_matching_pdf_counts(self) -> None:
        baseline = summary(928, 900, throughput=100)
        optimized = summary(900, 880, throughput=120)

        result = GATE.evaluate_comparison(
            baseline, optimized, True, quality(0.90), quality(0.91)
        )

        self.assertIn(
            "comparison_requires_matching_valid_pdf_counts",
            result["blocking_issues"],
        )

    def test_matched_1000_pdf_improvement_passes(self) -> None:
        baseline = summary(1000, 950, throughput=100)
        optimized = summary(1000, 960, throughput=120)
        baseline["requested_resources"]["experiment_phase"] = "baseline"
        optimized["requested_resources"]["experiment_phase"] = "optimized"
        optimized["baseline_metrics"]["cpu_hours_per_completed_pdf"] = 0.08
        optimized["baseline_metrics"]["gpu_hours_per_completed_pdf"] = 0.04

        result = GATE.evaluate_comparison(
            baseline, optimized, True, quality(0.90), quality(0.91)
        )

        self.assertTrue(result["passed"])
        self.assertEqual(result["ratios"]["throughput"], 1.2)

    def test_comparison_rejects_unmatched_or_regressed_run(self) -> None:
        baseline = summary(1000, 980, throughput=100)
        optimized = summary(1000, 900, throughput=80)
        baseline["requested_resources"]["experiment_phase"] = "baseline"
        optimized["requested_resources"]["experiment_phase"] = "optimized"
        optimized["gpu_retry_count"] = 20

        result = GATE.evaluate_comparison(
            baseline, optimized, False, quality(0.90), quality(0.85)
        )

        self.assertFalse(result["passed"])
        self.assertIn("document_manifests_do_not_match", result["blocking_issues"])
        self.assertIn("pipeline_success_rate_regressed", result["blocking_issues"])
        self.assertIn(
            "throughput_regressed_more_than_5_percent", result["blocking_issues"]
        )
        self.assertIn(
            "mean_content_accuracy_regressed_more_than_0.01",
            result["blocking_issues"],
        )
        self.assertIn("retry_work_regressed", result["blocking_issues"])


if __name__ == "__main__":
    unittest.main()