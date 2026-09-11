"""Tests for routing metrics and document-level policy calibration."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


SCRIPT_FOLDER = Path(__file__).resolve().parent
if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

import evaluate_ocr_routing as EVALUATOR  # noqa: E402


def evaluation_row(document_id: str, acceptable: bool, confidence: float) -> dict:
    return {
        "document_id": document_id,
        "page_number": 1,
        "formula_expected": False,
        "expected_route": "tesseract" if acceptable else "chandra",
        "tesseract_acceptable": acceptable,
        "tesseract_word_count": 20,
        "tesseract_mean_confidence": confidence,
        "tesseract_median_confidence": confidence,
        "tesseract_low_confidence_fraction": 0.0 if acceptable else 0.8,
        "tesseract_lexicality": 0.4 if acceptable else 0.0,
        "tesseract_suspicious_output": not acceptable,
        "tesseract_execution_succeeded": True,
        "tesseract_empty_line_rate": 0.0,
        "tesseract_text_coverage": 0.02,
        "tesseract_repeated_token_fraction": 0.0,
        "tesseract_cross_output_similarity": 0.9,
        "tesseract_cross_output_comparable": True,
    }


class OcrEvaluatorTests(unittest.TestCase):
    def test_error_rates_detect_word_and_character_changes(self) -> None:
        cer, wer = EVALUATOR.error_rates("alpha beta", "alpha zeta")
        self.assertGreater(cer, 0.0)
        self.assertEqual(wer, 0.5)

    def test_calibration_splits_by_document_and_meets_clear_target(self) -> None:
        rows = [
            evaluation_row(f"good-{index}", True, 96.0)
            for index in range(10)
        ] + [
            evaluation_row(f"bad-{index}", False, 20.0)
            for index in range(10)
        ]
        policy = EVALUATOR.calibrate_policy(rows)
        report = policy["calibration_report"]
        calibration_docs = set(report["document_split"]["calibration"])
        validation_docs = set(report["document_split"]["validation"])
        self.assertFalse(calibration_docs & validation_docs)
        self.assertTrue(report["eligible_rule_found"])
        self.assertEqual(policy["deployment_status"], "production")

    def test_nonblank_zero_yield_always_routes(self) -> None:
        row = evaluation_row("zero-yield", False, 0.0)
        row["tesseract_word_count"] = 0
        thresholds = {
            "minimum_word_count": 0,
            "minimum_mean_confidence": 0.0,
            "minimum_median_confidence": 0.0,
            "maximum_low_confidence_fraction": 1.0,
            "maximum_empty_line_rate": 1.0,
            "minimum_text_coverage": 0.0,
            "minimum_lexicality": 0.0,
            "maximum_repeated_token_fraction": 1.0,
            "minimum_cross_output_similarity": 0.0,
            "maximum_failed_checks": 20,
        }
        self.assertTrue(EVALUATOR.candidate_routes(row, thresholds))


if __name__ == "__main__":
    unittest.main()
