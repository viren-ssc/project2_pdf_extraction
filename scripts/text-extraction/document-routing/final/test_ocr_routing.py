"""Tests for selective, explainable Chandra OCR routing."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_FOLDER = Path(__file__).resolve().parent
if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

import ocr_routing as ROUTING  # noqa: E402
import pipeline as PIPELINE  # noqa: E402


class OcrRoutingTests(unittest.TestCase):
    def test_clean_digital_page_does_not_route(self) -> None:
        text = "This is a clean Government of Canada report with useful text."
        features = ROUTING.compute_quality_features(text, text)
        decision = ROUTING.route_page(
            features, mode="enabled", is_scan_candidate=False
        )
        self.assertFalse(decision["selected"])
        self.assertFalse(decision["submit"])

    def test_blank_and_photograph_only_pages_are_excluded(self) -> None:
        features = ROUTING.compute_quality_features("")
        for exclusion in ("is_blank", "is_photograph_only"):
            decision = ROUTING.route_page(
                features,
                mode="enabled",
                is_scan_candidate=True,
                **{exclusion: True},
            )
            self.assertFalse(decision["selected"])

    def test_flattened_form_routes_but_interactive_values_remain_authoritative(self) -> None:
        features = ROUTING.compute_quality_features("Name: ____")
        decision = ROUTING.route_page(
            features,
            mode="enabled",
            is_scan_candidate=True,
            is_flattened_form=True,
            has_interactive_widgets=True,
        )
        self.assertTrue(decision["submit"])
        self.assertTrue(decision["interactive_widgets_authoritative"])

    def test_shadow_records_selection_without_submission(self) -> None:
        features = ROUTING.compute_quality_features("")
        decision = ROUTING.route_page(
            features,
            mode="shadow",
            is_scan_candidate=True,
            extraction_failed=True,
        )
        self.assertTrue(decision["selected"])
        self.assertFalse(decision["submit"])
        self.assertEqual(decision["decision"], "shadow_route")

    def test_low_yield_and_corruption_route(self) -> None:
        features = ROUTING.compute_quality_features("A\ufffd @@@")
        decision = ROUTING.route_page(
            features, mode="enabled", is_scan_candidate=True
        )
        self.assertTrue(decision["submit"])

    def test_task_validation_rejects_path_escape(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            run = root / "run"
            run.mkdir()
            (run / "source.pdf").write_bytes(b"pdf")
            image = run / "page.png"
            image.write_bytes(b"png")
            task = {
                "schema_version": ROUTING.CHANDRA_TASK_SCHEMA_VERSION,
                "task_type": "chandra_ocr",
                "source_run_folder": str(run),
                "source_pdf": str(run / "source.pdf"),
                "page_number": 1,
                "image": str(image),
                "output_folder": str(root / "escaped"),
                "prompt_name": "ocr_layout",
                "prompt_version": "chandra-packaged-ocr-layout-1",
                "dpi": 200,
                "max_tokens": 12_384,
                "temperature": 0,
                "top_p": 0.1,
                "priority": "quality_fallback",
            }
            with self.assertRaisesRegex(ValueError, "escapes source run"):
                ROUTING.validate_chandra_task(task, {run})

    def test_granite_prompts_preserve_tags_and_token_limits(self) -> None:
        csv_prompt, summary_prompt = PIPELINE.chart_prompts("en")
        photograph = PIPELINE.photograph_prompt("fr")
        self.assertEqual(csv_prompt["user"], "<chart2csv>")
        self.assertEqual(csv_prompt["max_tokens"], 1024)
        self.assertEqual(summary_prompt["user"], "<chart2summary>")
        self.assertEqual(summary_prompt["max_tokens"], 256)
        self.assertEqual(photograph["max_tokens"], 192)
        self.assertIn("Never guess identity", photograph["system"])


if __name__ == "__main__":
    unittest.main()
