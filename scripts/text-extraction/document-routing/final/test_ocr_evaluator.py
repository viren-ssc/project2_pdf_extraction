"""Tests for routing metrics and document-level policy calibration."""

from __future__ import annotations

import hashlib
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
        "page_class": "printed_scan",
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

    def test_formula_region_recall_requires_spatial_overlap(self) -> None:
        expected = [[0.1, 0.1, 0.4, 0.2], [0.1, 0.4, 0.4, 0.5]]
        actual = [[0.11, 0.1, 0.39, 0.2], [0.7, 0.7, 0.8, 0.8]]
        self.assertEqual(
            EVALUATOR.recalled_formula_regions(expected, actual),
            1,
        )

    def test_formula_region_recall_uses_maximum_distinct_matching(self) -> None:
        expected = [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.6, 1.0]]
        actual = [[0.4, 0.0, 1.0, 1.0], [0.0, 0.0, 0.6, 1.0]]
        self.assertEqual(
            EVALUATOR.recalled_formula_regions(expected, actual),
            2,
        )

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
        self.assertFalse(report["eligible_rule_found"])
        self.assertEqual(policy["deployment_status"], "shadow")
        self.assertEqual(policy["thresholds"]["maximum_failed_checks"], 0)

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

    def test_single_document_calibration_stays_shadow(self) -> None:
        rows = [
            evaluation_row("only-document", True, 96.0),
            evaluation_row("only-document", False, 20.0),
        ]
        policy = EVALUATOR.calibrate_policy(rows)
        report = policy["calibration_report"]

        self.assertEqual(policy["deployment_status"], "shadow")
        self.assertFalse(report["split_is_valid"])
        self.assertFalse(report["held_out_targets_passed"])
        self.assertEqual(report["document_split"]["calibration"], ["only-document"])
        self.assertEqual(report["document_split"]["validation"], [])

    def test_one_class_validation_fold_stays_shadow(self) -> None:
        def validation_bucket(document_id: str) -> bool:
            digest = hashlib.sha256(document_id.encode("utf-8")).hexdigest()
            return int(digest[:8], 16) % 5 == 0

        calibration_ids = [
            f"calibration-{index}" for index in range(100)
            if not validation_bucket(f"calibration-{index}")
        ][:2]
        validation_id = next(
            f"validation-{index}" for index in range(100)
            if validation_bucket(f"validation-{index}")
        )
        rows = [
            evaluation_row(calibration_ids[0], True, 96.0),
            evaluation_row(calibration_ids[1], False, 20.0),
            evaluation_row(validation_id, False, 20.0),
        ]

        policy = EVALUATOR.calibrate_policy(rows)
        report = policy["calibration_report"]

        self.assertEqual(policy["deployment_status"], "shadow")
        self.assertTrue(report["split_is_valid"])
        self.assertTrue(report["validation_has_bad_pages"])
        self.assertFalse(report["validation_has_acceptable_pages"])
        self.assertFalse(report["held_out_targets_passed"])

    def test_calibration_excludes_digital_and_blank_pages(self) -> None:
        rows = [
            evaluation_row(f"good-{index}", True, 96.0)
            for index in range(5)
        ] + [
            evaluation_row(f"bad-{index}", False, 20.0)
            for index in range(5)
        ]
        digital = evaluation_row("digital-document", True, 0.0)
        digital["page_class"] = "digital_text"
        digital["tesseract_execution_succeeded"] = False
        blank = evaluation_row("blank-document", True, 0.0)
        blank["page_class"] = "blank_or_photograph_only"
        blank["tesseract_execution_succeeded"] = False
        policy = EVALUATOR.calibrate_policy(rows + [digital, blank])
        split = policy["calibration_report"]["document_split"]
        included = set(split["calibration"]) | set(split["validation"])
        self.assertNotIn("digital-document", included)
        self.assertNotIn("blank-document", included)


if __name__ == "__main__":
    unittest.main()
