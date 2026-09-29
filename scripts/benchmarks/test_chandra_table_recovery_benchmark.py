"""Regression tests for deterministic Chandra table benchmark selection."""

from __future__ import annotations

import copy
import importlib.util
import unittest
from pathlib import Path
from typing import Any


SCRIPT = Path(__file__).with_name("chandra_table_recovery_benchmark.py")
SPEC = importlib.util.spec_from_file_location("chandra_table_benchmark", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load benchmark module: {SCRIPT}")
BENCHMARK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCHMARK)


def record(
    run_name: str,
    page_number: int,
    table_id: str,
    status: str,
    identity: str,
) -> dict[str, Any]:
    """Build the minimum record required by benchmark selection."""

    return {
        "run_name": run_name,
        "source_pdf": f"/{run_name}/source.pdf",
        "source_identity": {
            "identity_sha256": identity,
            "page_number": page_number,
        },
        "table": {
            "table_id": table_id,
            "cells": [],
            "quality": {"status": status, "signals": {}},
        },
    }


class BenchmarkSelectionTests(unittest.TestCase):
    def test_service_uses_pinned_offline_model_snapshot(self) -> None:
        service = (
            BENCHMARK.PROJECT_ROOT / "slurm" / "final" / "run_chandra_vllm.sh"
        ).read_text(encoding="utf-8")

        self.assertIn(
            "af93b47dba1b47b6640c86ccf487ed2260ab9a09", service
        )
        self.assertIn('--model "$MODEL_PATH"', service)
        self.assertIn('--served-model-name "$MODEL_ID"', service)
        self.assertIn("VLLM_USE_FLASHINFER_SAMPLER=0", service)
        self.assertIn("VLLM_CACHE_ROOT", service)

    def test_rejects_heuristic_fixed_selector(self) -> None:
        controls = copy.deepcopy(BENCHMARK.read_json(BENCHMARK.CONTROL_PATH))
        controls["fixed_controls"][-1].pop("run_name")
        controls["fixed_controls"][-1]["source_text_contains"] = (
            "industry classification"
        )

        with self.assertRaisesRegex(ValueError, "exact run and page"):
            BENCHMARK.validate_control_manifest(controls)

    def test_selects_exact_23_cases_from_approved_distribution(self) -> None:
        controls = BENCHMARK.read_json(BENCHMARK.CONTROL_PATH)
        records = [
            record(
                "sample_t1200_14_00e06be328680480", 2,
                "table_0001", "uncertain", "anti-page-2",
            ),
            record(
                "sample_t1200_14_00e06be328680480", 4,
                "table_0002", "accept", "anti-page-4",
            ),
            record(
                "sample_t1200_14_00e06be328680480", 5,
                "table_0003", "uncertain", "anti-page-5",
            ),
            record(
                "sample_t1200_09_000f82e9c9893d3c", 14,
                "table_0008", "accept", "naics-page-14",
            ),
            record(
                "sample_t1200_25_065123c874d5d0c8", 5,
                "table_0025", "uncertain", "granite-false-accept",
            ),
        ]
        records.extend(
            record(
                f"poor-run-{index:02d}", 1, "table_0001", "poor",
                f"poor-{index:02d}",
            )
            for index in range(8)
        )
        records.extend(
            record(
                f"accepted-run-{index:02d}", 1, "table_0001", "accept",
                f"accepted-{index:02d}",
            )
            for index in range(90)
        )

        selected = BENCHMARK.select_benchmark_cases(records, controls)

        statuses = BENCHMARK.Counter(
            item["table"]["quality"]["status"] for item in selected
        )
        self.assertEqual(len(selected), 23)
        self.assertEqual(
            statuses, {"accept": 12, "uncertain": 3, "poor": 8}
        )
        labels = {
            item.get("control_label")
            for item in selected
            if item.get("control_label")
            and item.get("control_label") != "deterministic-coverage"
        }
        self.assertEqual(
            labels,
            {
                "anti-influenza-page-2",
                "anti-influenza-page-4",
                "anti-influenza-page-5",
                "naics-page-14",
                "granite-false-accept",
            },
        )


class Stage5B1ReportTests(unittest.TestCase):
    def test_replay_section_renders_parts_and_escapes_html(self) -> None:
        replay = {
            "inference": {"inference_status": "success"},
            "table_parse": {"status": "multi_table"},
            "table_blocks": [{"label": "Table", "rows": 2, "columns": 2}],
            "context_blocks": [{"label": "Section-Header", "text": "<b>Heading</b>"}],
            "routing_signals": {"form_widget_overlap": 0},
            "evidence": None, "normalizer": {}, "comparator": {},
            "candidate": None, "candidate_part_displays": ["Table\n\nRow 1:"],
        }
        markdown, markup = BENCHMARK.stage5b1_review_section(replay)
        self.assertIn("### Stage 5B-1 multi-table parts (review only)", markdown)
        self.assertIn("[no single-table candidate]", markup)
        self.assertIn("&lt;b&gt;Heading&lt;/b&gt;", markup)
        self.assertEqual(BENCHMARK.stage5b1_review_section(None), ([], ""))

    def test_replay_counts_parse_rejections_as_completed_inference(self) -> None:
        attempt = {
            "error": "ValueError: Chandra output must contain exactly one complete HTML table",
            "raw_response": {"choices": [{"finish_reason": "stop", "message": {"content": "x"}}]},
        }
        replay = BENCHMARK.replay_inference({"status": "failed", "attempts": [attempt] * 3})
        self.assertEqual(replay["inference_status"], "success")
        self.assertEqual((replay["recorded_requests"], replay["requests_under_5b1"]), (3, 1))
        truncated = {
            "error": "RetryableOutputValidationError: Chandra generation may be truncated: length",
            "raw_response": {"choices": [{"finish_reason": "length"}]},
        }
        replay = BENCHMARK.replay_inference({"status": "failed", "attempts": [truncated] * 3})
        self.assertEqual(replay["inference_status"], "failed")
        self.assertEqual(replay["requests_under_5b1"], 3)


class Stage5B2GeometryGateTests(unittest.TestCase):
    def test_geometry_and_structure_only_fixtures_all_pass(self) -> None:
        outcomes = BENCHMARK.geometry_fixture_outcomes()
        self.assertTrue(all(item["passed"] for item in outcomes), [
            item for item in outcomes if not item["passed"]
        ])
        accepted = {item["fixture"] for item in outcomes if item["recommendation"] == "chandra"}
        self.assertEqual(accepted, {"genuine_split_row_join", "genuine_split_row_join_ocr_only"})


if __name__ == "__main__":
    unittest.main()
