"""Focused tests for shadow Chandra table recovery and safety gates."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from collections import Counter
from pathlib import Path


FINAL = Path(__file__).parent
PROJECT_ROOT = FINAL.parents[3]
sys.path.insert(0, str(FINAL))

import pipeline as PIPELINE  # noqa: E402
from canonical_document import evaluate_table_quality  # noqa: E402
from table_recovery import (  # noqa: E402
    RESULT_SCHEMA_VERSION,
    TableRecoveryComparator,
    build_shadow_report,
    candidate_table,
    crop_geometry,
    evidence_from_sources,
    parse_chandra_table_html,
    rebase_task_identity,
    table_source_identity,
    table_is_recovery_eligible,
)


def cell(
    text: str, row: int, column: int, *, column_end: int | None = None,
    column_header: bool = False, row_header: bool = False,
    row_section: bool = False,
) -> dict[str, object]:
    end = column_end if column_end is not None else column + 1
    return {
        "text": text, "row_start": row, "row_end": row + 1,
        "column_start": column, "column_end": end,
        "row_span": 1, "column_span": end - column,
        "is_column_header": column_header,
        "is_row_header": row_header, "is_row_section": row_section,
    }


def table(cells: list[dict[str, object]], rows: int = 2, columns: int = 2) -> dict[str, object]:
    value: dict[str, object] = {
        "table_id": "table_0001", "page_number": 2,
        "source": {"system": "docling", "self_ref": "#/tables/0"},
        "bounding_boxes": [{
            "left": 10.0, "top": 20.0, "right": 110.0, "bottom": 80.0,
            "page_number": 2, "coordinate_origin": "TOPLEFT",
        }],
        "row_count": rows, "column_count": columns, "cells": cells,
    }
    value["quality"] = evaluate_table_quality(value)
    return value


def original_table() -> dict[str, object]:
    return table([
        cell("A", 0, 0, column_header=True),
        cell("alpha", 1, 0),
    ])


def improved_table() -> dict[str, object]:
    return table([
        cell("A", 0, 0, column_header=True),
        cell("B", 0, 1, column_header=True),
        cell("alpha", 1, 0), cell("beta", 1, 1),
    ])


def identities(value: dict[str, object]) -> dict[str, object]:
    return table_source_identity(value, "a" * 64, 1)


def comparison(
    original: dict[str, object], candidate: dict[str, object] | None,
    evidence_text: str, *, result_status: str = "success",
) -> dict[str, object]:
    identity = identities(original)
    task = {"source_identity": identity}
    result = {
        "schema_version": RESULT_SCHEMA_VERSION, "status": result_status,
        "source_identity": copy.deepcopy(identity),
    }
    evidence = evidence_from_sources([{"text": evidence_text}], "")
    return TableRecoveryComparator().compare(
        original, candidate, task, result, evidence, identity
    )


class TableRecoveryTests(unittest.TestCase):
    def test_cli_default_is_off_and_shadow_is_only_other_mode(self) -> None:
        parser = PIPELINE.build_parser()
        args = parser.parse_args([
            "extract", "--pdf", "a.pdf", "--output-folder", "out",
            "--trusted-output-root", "out", "--inspection-json", "i.json",
        ])
        self.assertEqual(args.table_recovery_mode, "off")
        action = next(
            item for item in parser._subparsers._group_actions[0].choices["extract"]._actions
            if item.dest == "table_recovery_mode"
        )
        self.assertEqual(action.choices, ("off", "shadow"))

    def test_only_weak_tables_and_explicit_controls_are_eligible(self) -> None:
        weak = original_table()
        accepted = improved_table()
        self.assertIn(weak["quality"]["status"], {"uncertain", "poor"})
        self.assertEqual(accepted["quality"]["status"], "accept")
        self.assertTrue(table_is_recovery_eligible(weak))
        self.assertFalse(table_is_recovery_eligible(accepted))
        self.assertTrue(table_is_recovery_eligible(accepted, benchmark_only=True))

    def test_identity_is_stable_when_only_final_reference_is_rebased(self) -> None:
        value = original_table()
        full = table_source_identity(value, "a" * 64, 1)
        checkpoint = table_source_identity(
            value, "a" * 64, 1, original_self_ref="#/tables/0",
            final_self_ref="#/tables/7",
        )
        self.assertEqual(full["identity_sha256"], checkpoint["identity_sha256"])
        self.assertNotEqual(full["final_docling_self_ref"], checkpoint["final_docling_self_ref"])
        task = {"task_type": "chandra_table_recovery", "source_identity": full}
        rebase_task_identity(task, 7)
        self.assertEqual(task["source_identity"]["final_docling_self_ref"], "#/tables/7")

    def test_crop_geometry_clamps_margin_and_records_rotation(self) -> None:
        geometry = crop_geometry(
            {"left": 2, "top": 4, "right": 98, "bottom": 196, "coordinate_origin": "TOPLEFT"},
            100, 200, strategy="expanded", margin_points=12, rotation=90,
        )
        self.assertEqual(geometry["expanded_box"], [0.0, 0.0, 100.0, 200.0])
        self.assertEqual(geometry["rotation_normalization"], 270)
        self.assertEqual(geometry["render_dpi"], 200)

    def test_crop_geometry_converts_bottom_left_origin(self) -> None:
        geometry = crop_geometry(
            {"left": 10, "top": 80, "right": 40, "bottom": 20, "coordinate_origin": "BOTTOMLEFT"},
            100, 100, strategy="tight",
        )
        self.assertEqual(geometry["original_box"], [10.0, 20.0, 40.0, 80.0])

    def test_html_parser_handles_realistic_headers_spans_and_empty_cells(self) -> None:
        parsed = parse_chandra_table_html(
            "<table><thead><tr><th rowspan='2'>Region</th>"
            "<th colspan='2'>Revenue</th></tr><tr><th>2025</th><th>2026</th>"
            "</tr></thead><tbody><tr><th>Canada</th><td>10</td><td></td>"
            "</tr></tbody></table>"
        )
        self.assertEqual((parsed["row_count"], parsed["column_count"]), (3, 3))
        self.assertEqual(parsed["cells"][-1]["text"], "")
        self.assertEqual(parsed["cells"][0]["row_span"], 2)
        self.assertTrue(parsed["cells"][0]["is_column_header"])
        self.assertTrue(parsed["cells"][-3]["is_row_header"])

    def test_html_parser_marks_single_full_width_body_cell_as_section(self) -> None:
        parsed = parse_chandra_table_html(
            "<table><thead><tr><th>A</th><th>B</th></tr></thead>"
            "<tbody><tr><td colspan='2'>Section</td></tr></tbody></table>"
        )
        self.assertTrue(parsed["cells"][-1]["is_row_section"])

    def test_html_parser_rejects_multiple_malformed_and_overlapping_tables(self) -> None:
        invalid = [
            "<table><tr><td>A</td></tr></table><table><tr><td>B</td></tr></table>",
            "<table><tr><td rowspan='0'>A</td></tr></table>",
            "<table><tr><td colspan='2'>A</td></tr><tr><td>B</td></tr></table>",
            "not a table",
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_chandra_table_html(value)

    def test_genuine_grounded_improvement_is_recommended_but_not_applied(self) -> None:
        original = original_table()
        candidate = improved_table()
        result = comparison(original, candidate, "A B alpha beta")
        self.assertEqual(result["recommendation"], "chandra")
        self.assertFalse(result["applied"])

    def test_tie_and_missing_failed_or_timeout_results_retain_original(self) -> None:
        original = improved_table()
        tied = copy.deepcopy(original)
        self.assertEqual(comparison(original, tied, "A B alpha beta")["recommendation"], "original")
        for status in ("failed", "timeout"):
            result = comparison(original, None, "A B alpha beta", result_status=status)
            self.assertEqual(result["recommendation"], "original")
            self.assertIn("inference_or_parse_failed", result["reasons"])

    def test_identity_mismatch_fails_closed(self) -> None:
        original = original_table()
        candidate = improved_table()
        identity = identities(original)
        task = {"source_identity": identity}
        result = {"status": "success", "source_identity": {**identity, "identity_sha256": "b" * 64}}
        evidence = evidence_from_sources([{"text": "A B alpha beta"}], "")
        outcome = TableRecoveryComparator().compare(original, candidate, task, result, evidence, identity)
        self.assertIn("identity_mismatch", outcome["reasons"])

    def test_unsupported_text_duplicates_and_empty_structure_are_rejected(self) -> None:
        original = original_table()
        candidate = improved_table()
        candidate["cells"].append(cell("invented", 1, 1))
        candidate["row_count"] = 3
        candidate["quality"] = evaluate_table_quality(candidate)
        outcome = comparison(original, candidate, "A B alpha beta")
        self.assertIn("unsupported_candidate_values", outcome["reasons"])
        self.assertIn("unsupported_empty_row", outcome["reasons"])

    def test_section_header_span_and_value_movement_are_rejected(self) -> None:
        original = table([
            cell("A", 0, 0, column_header=True), cell("B", 0, 1, column_header=True),
            cell("Section", 1, 0, column_end=2, row_section=True),
            cell("x", 2, 0), cell("y", 2, 1),
        ], rows=3)
        candidate = copy.deepcopy(original)
        candidate["cells"] = [
            cell("A", 0, 0, column_header=True), cell("B", 0, 1, column_header=True),
            cell("Section", 1, 0, row_header=True), cell("x", 1, 1),
            cell("y", 2, 0), cell("z", 2, 1),
        ]
        candidate["quality"] = evaluate_table_quality(candidate)
        outcome = comparison(original, candidate, "A B Section x y z")
        self.assertIn("full_width_section_row_destroyed", outcome["reasons"])
        self.assertIn("merged_span_loss_or_rearrangement", outcome["reasons"])
        self.assertIn("shared_value_moved_beneath_different_header", outcome["reasons"])

    def test_uncertain_tesseract_evidence_fails_closed(self) -> None:
        original = original_table()
        candidate = improved_table()
        identity = identities(original)
        evidence = evidence_from_sources([], "bad\ttsv\n")
        outcome = TableRecoveryComparator().compare(
            original, candidate, {"source_identity": identity},
            {"status": "success", "source_identity": identity}, evidence, identity,
        )
        self.assertIn("missing_or_uncertain_source_evidence", outcome["reasons"])

    def test_new_section_requires_an_isolated_source_line(self) -> None:
        original = original_table()
        candidate = improved_table()
        candidate["cells"].append(cell("New Section", 2, 0, column_end=2, row_section=True))
        candidate["row_count"] = 3
        candidate["quality"] = evaluate_table_quality(candidate)
        outcome = comparison(
            original, candidate, "A B alpha beta New Section mixed line"
        )
        self.assertIn("new_section_not_isolated_source_line", outcome["reasons"])

    def test_granite_false_accept_fixture_is_rejected(self) -> None:
        fixture = json.loads((
            PROJECT_ROOT / "data" / "fixtures" /
            "chandra_table_recovery_granite_false_accept.json"
        ).read_text(encoding="utf-8"))
        original = fixture["original"]
        original.update(original_table() | {"cells": fixture["original"]["cells"], "row_count": 4, "column_count": 4})
        original["quality"] = evaluate_table_quality(original)
        candidate = fixture["candidate"]
        candidate.update({key: value for key, value in original.items() if key not in {"cells", "row_count", "column_count", "quality"}})
        candidate["quality"] = evaluate_table_quality(candidate)
        outcome = comparison(original, candidate, fixture["evidence_text"])
        self.assertEqual(outcome["recommendation"], "original")
        self.assertIn("unsupported_empty_row", outcome["reasons"])
        self.assertIn("full_width_section_row_destroyed", outcome["reasons"])

    def test_shadow_report_never_replaces_original(self) -> None:
        original = original_table()
        before = copy.deepcopy(original)
        identity = identities(original)
        report = build_shadow_report([original], [{
            "task_type": "chandra_table_recovery", "source_identity": identity,
            "output_folder": "missing", "evidence_file": "missing",
        }])
        self.assertEqual(original, before)
        self.assertEqual(report["applied_replacement_count"], 0)


if __name__ == "__main__":
    unittest.main()
