"""Regression tests for the offline Stage 5B-1 Chandra table taxonomy."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("chandra_table_recovery_taxonomy.py")
SPEC = importlib.util.spec_from_file_location("chandra_table_taxonomy", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load taxonomy module: {SCRIPT}")
TAXONOMY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TAXONOMY)

HTML_FIXTURES = TAXONOMY.PROJECT_ROOT / "data" / "fixtures" / "chandra_table_recovery_html"


class HtmlFixtureReparseTests(unittest.TestCase):
    def test_real_chandra_outputs_match_recorded_block_structure(self) -> None:
        manifest = TAXONOMY.read_json(HTML_FIXTURES / "manifest.json")
        for fixture in manifest["fixtures"]:
            with self.subTest(fixture=fixture["file"]):
                raw = (HTML_FIXTURES / fixture["file"]).read_text(encoding="utf-8")
                outcome = TAXONOMY.reparse_output(raw)
                self.assertEqual(
                    outcome["current_parser"]["accepted"],
                    fixture["current_parser"] == "accepted",
                )
                self.assertEqual(outcome["offline_status"], fixture["offline_status"])
                if "table_blocks" in fixture:
                    self.assertEqual(
                        [
                            {"label": block["label"], "rows": block["rows"], "columns": block["columns"]}
                            for block in outcome["table_blocks"]
                        ],
                        fixture["table_blocks"],
                    )
                if "context_blocks" in fixture:
                    self.assertEqual(
                        [
                            {"label": block["label"], "text": block["text"]}
                            for block in outcome["context_blocks"]
                        ],
                        fixture["context_blocks"],
                    )
                flags = {
                    flag for block in outcome["table_blocks"]
                    for flag in block["normalizer_flags"]
                }
                for flag in fixture.get("normalizer_flags", []):
                    self.assertIn(flag, flags)

    def test_block_parse_error_is_not_reported_as_multi_table(self) -> None:
        raw = (
            '<div data-label="Table"><table><tr><td>a</td></tr></table></div>'
            '<div data-label="Table"><table><tr><td rowspan="x">b</td></tr></table></div>'
        )
        self.assertEqual(TAXONOMY.reparse_output(raw)["offline_status"], "block_parse_error")

    def test_full_width_thead_counterfactual_only_demotes_lone_row(self) -> None:
        parsed = TAXONOMY.parse_chandra_table_html(
            "<table><thead><tr><th colspan='2'>Title</th></tr>"
            "<tr><th>A</th><th>B</th></tr></thead>"
            "<tbody><tr><td>1</td><td>2</td></tr></tbody></table>"
        )
        candidate = TAXONOMY.fixture_table(parsed, parsed["cells"])
        demoted = TAXONOMY.demote_full_width_thead(candidate)
        roles = {
            cell["text"]: (cell["is_column_header"], cell["is_row_section"])
            for cell in demoted["cells"]
        }
        self.assertEqual(roles["Title"], (False, True))
        self.assertEqual(roles["A"], (True, False))


class InferenceOutcomeTests(unittest.TestCase):
    @staticmethod
    def attempt(finish: str | None, error: str | None) -> dict[str, object]:
        return {
            "error": error,
            "raw_response": {"choices": [{"finish_reason": finish}], "usage": {}},
        }

    def test_parser_rejections_are_not_model_failures(self) -> None:
        outcome = TAXONOMY.inference_outcome({
            "status": "failed",
            "attempts": [self.attempt("stop", "ValueError: exactly one")] * 3,
        })
        self.assertEqual(outcome["status"], "complete_output_rejected_by_parser")
        self.assertEqual(outcome["redundant_parse_retries"], 2)

    def test_truncation_is_a_model_failure(self) -> None:
        outcome = TAXONOMY.inference_outcome({
            "status": "failed",
            "attempts": [self.attempt(
                "length",
                "RetryableOutputValidationError: Chandra generation may be truncated: length",
            )],
        })
        self.assertEqual(outcome["status"], "truncated")
        self.assertEqual(outcome["redundant_parse_retries"], 0)


class DecisionMetricTests(unittest.TestCase):
    def test_precision_recall_and_neutral_accepts(self) -> None:
        metrics = TAXONOMY.decision_metrics([
            ("chandra", "chandra"), ("chandra", "original"), ("chandra", "either"),
            ("original", "chandra"), ("original", "original"), ("original", None),
        ])
        self.assertEqual(metrics["true_accepts"], 1)
        self.assertEqual(metrics["false_accepts"], 1)
        self.assertEqual(metrics["neutral_accepts"], 1)
        self.assertEqual(metrics["false_rejects"], 1)
        self.assertEqual(metrics["unlabeled"], 1)
        self.assertEqual(metrics["recovery_precision"], 0.5)
        self.assertEqual(metrics["recovery_recall"], 0.5)

    def test_review_labels_cover_benchmark_and_separate_confirmation(self) -> None:
        labels = TAXONOMY.load_labels(TAXONOMY.LABELS_PATH)
        self.assertEqual(len(labels), 23)
        groups = TAXONOMY.Counter(item["group"] for item in labels.values())
        self.assertEqual(groups, {"weak": 11, "control": 12})
        confirmed = {
            item["case_id"][-12:] for item in labels.values() if item["source"] == "human"
        }
        self.assertEqual(confirmed, {
            "a6a3f7238214", "deb4dbe7b066", "0a712a690610",
            "ce58d8739917", "7fddc698b6be", "b79aeebac94b", "e7c660e88df1",
        })
        self.assertNotIn(None, {item["expected_recommendation"] for item in labels.values()})

    def test_good_raw_output_broken_downstream_is_not_a_model_failure(self) -> None:
        labels = TAXONOMY.load_labels(TAXONOMY.LABELS_PATH)
        stages = {
            item["case_id"][-12:]: TAXONOMY.review_failure_stage(item)
            for item in labels.values()
        }
        self.assertEqual(stages["e7c660e88df1"], "comparator")
        self.assertEqual(stages["693dbc395ea2"], "parser")
        self.assertEqual(stages["342f1f211cbf"], "parser")
        self.assertEqual(stages["46bfc17a0d72"], "routing")
        model_failures = [
            item for item in labels.values() if item["raw_model_output"] == "model_failure"
        ]
        self.assertEqual([item["case_id"] for item in model_failures], ["p0004-t01-46bfc17a0d72"])

    def test_invalid_label_enum_is_rejected(self) -> None:
        value = TAXONOMY.read_json(TAXONOMY.LABELS_PATH)
        value["labels"][0]["raw_model_output"] = "chandra_failure"
        path = Path(__file__).with_name(".invalid-labels.json")
        path.write_text(TAXONOMY.json.dumps(value), encoding="utf-8")
        try:
            with self.assertRaisesRegex(ValueError, "Invalid raw_model_output"):
                TAXONOMY.load_labels(path)
        finally:
            path.unlink()


class SafetyFixtureTests(unittest.TestCase):
    def test_structure_only_variants_use_only_source_tokens(self) -> None:
        fixture = TAXONOMY.read_json(TAXONOMY.GRANITE_STRUCTURE_PATH)
        source = TAXONOMY.Counter(TAXONOMY.normalize_tokens(fixture["evidence_text"]))
        for variant in fixture["variants"]:
            with self.subTest(variant=variant["name"]):
                cells = TAXONOMY.fixture_cells(variant["candidate"]["cells"])
                tokens = TAXONOMY.table_tokens({"cells": cells})
                self.assertFalse(tokens - source)
                self.assertTrue(variant["must_reject"])

    def test_every_granite_fixture_is_rejected_now_and_under_5b1(self) -> None:
        outcomes = TAXONOMY.evaluate_safety_fixtures()
        self.assertGreaterEqual(len(outcomes), 11)
        for outcome in outcomes:
            with self.subTest(fixture=outcome["fixture"], evidence=outcome["evidence"]):
                self.assertTrue(outcome["current_rejected"])
                self.assertTrue(outcome["stage5b1_rejected"])

    def test_structure_only_rejection_does_not_need_invented_tokens(self) -> None:
        for outcome in TAXONOMY.evaluate_safety_fixtures():
            if outcome["fixture"] == "granite_false_accept":
                continue
            with self.subTest(fixture=outcome["fixture"], evidence=outcome["evidence"]):
                self.assertNotIn("unsupported_candidate_values", outcome["stage5b1_reasons"])
                self.assertNotIn("unsupported_empty_row", outcome["stage5b1_reasons"])

    def test_unknown_counterfactual_fix_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown counterfactual"):
            TAXONOMY.counterfactual_reasons({}, {}, {}, None, None, {}, {"enable_replacement"})


if __name__ == "__main__":
    unittest.main()
