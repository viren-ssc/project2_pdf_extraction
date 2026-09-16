"""Tests for conservative OCR garbage filtering."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


SCRIPT_FOLDER = Path(__file__).resolve().parent
if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

import text_quality as QUALITY  # noqa: E402


class TextQualityTests(unittest.TestCase):
    def test_default_policy_is_complete(self) -> None:
        config, policy = QUALITY.load_config()
        self.assertTrue(config.enabled)
        self.assertEqual(policy["quality_retry"]["max_attempts"], 1)

    def test_obvious_gibberish_is_removed(self) -> None:
        garbage = [
            "||||||||||||||||||||||||||||",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "111111111111111111111111111",
            "xqqz@@@11lll////zzzxq",
            "qzzzz xxxxqqq @@@ lll11///",
            "bad\ufffd\ufffd\ufffd\ufffdtext",
        ]
        result = QUALITY.clean_page("\n".join(garbage), page_number=1)
        self.assertEqual(result.text, "")
        self.assertEqual(result.removed_line_count, len(garbage))
        self.assertIn("TEXT_QUALITY_OCR_FAILURE", result.flags)

    def test_mixed_page_removes_only_corrupt_line(self) -> None:
        source = (
            "Government of Canada\n\n"
            "The department provides digital services to Canadians.\n\n"
            "xjqzz 1l1l1l1 //// qqqpzz @@\n\n"
            "The program was launched in 2025."
        )
        result = QUALITY.clean_page(source, page_number=1)
        self.assertNotIn("xjqzz", result.text)
        self.assertIn("Government of Canada", result.text)
        self.assertIn("The program was launched in 2025.", result.text)
        self.assertNotIn("TEXT_QUALITY_OCR_FAILURE", result.flags)

    def test_unusual_legitimate_lines_survive_without_confidence(self) -> None:
        lines = [
            "Gouvernement du Canada", "TBS/SSC", "GC-1234-AB", "FY 2025-26",
            "$1,234,567.89", "42.7%", "https://www.canada.ca/en.html",
            "firstname.lastname@canada.ca", "Qwen3-VL-8B-Instruct", "UTF-8",
            "ISO/IEC 27001", "1.2.3 Data Governance", "C++", "A/B testing",
            "Les services sont offerts en français.", "2024-25 2025-26 2026-27",
        ]
        result = QUALITY.clean_page("\n".join(lines))
        self.assertEqual(result.text, "\n".join(lines))
        self.assertEqual(result.removed_line_count, 0)

    def test_confidence_is_supporting_not_sufficient_evidence(self) -> None:
        result = QUALITY.clean_page(
            "Government of Canada",
            ocr_confidence={"mean_confidence": 1.0, "low_confidence_fraction": 1.0},
        )
        self.assertEqual(result.text, "Government of Canada")

    def test_document_preserves_page_markers_and_reports_failed_page(self) -> None:
        source = (
            "<!-- page-boundary:start:1 -->\nUseful text.\n"
            "<!-- page-boundary:end:1 -->\n"
            "<!-- page-boundary:start:2 -->\n@@@@@@@@@@@@@@@@@@@@\n"
            "<!-- page-boundary:end:2 -->"
        )
        result = QUALITY.clean_document(source)
        self.assertIn("page-boundary:start:1", result.text)
        self.assertIn("Useful text.", result.text)
        self.assertNotIn("@@@@@@@@", result.text)
        self.assertEqual(result.page_failures, [2])

    def test_clean_retry_scores_higher_than_catastrophic_original(self) -> None:
        original = QUALITY.clean_page(
            "@@@@@@@@@@@@@@@@@@@@\n||||||||||||||||||||\n"
            "aaaaaaaaaaaaaaaaaaaa",
            page_number=3,
        )
        retry = QUALITY.clean_page(
            "Government of Canada\nThe program was launched in 2025.",
            page_number=3,
        )
        self.assertLess(original.quality_score, retry.quality_score)
        self.assertEqual(original.page_failures, [3])


if __name__ == "__main__":
    unittest.main()