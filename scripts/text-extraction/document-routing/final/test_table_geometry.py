"""Regression tests for Stage 5B-2 location-aware table-recovery proofs."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path


FINAL = Path(__file__).parent
PROJECT_ROOT = FINAL.parents[3]
sys.path.insert(0, str(FINAL))

from table_geometry import (  # noqa: E402
    _identifier_pieces,
    geometry_fixture_cases,
    map_cells,
    source_words,
)
from table_recovery import (  # noqa: E402
    COMPARISON_SCHEMA_VERSION,
    EVIDENCE_SCHEMA_VERSION,
    TableRecoveryComparator,
    evidence_from_sources,
    table_source_identity,
)

FIXTURES = PROJECT_ROOT / "data" / "fixtures"


def load(name: str) -> dict[str, object]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def fixture_case(name: str) -> dict[str, object]:
    cases = geometry_fixture_cases(load("chandra_table_recovery_granite_geometry.json"))
    return copy.deepcopy(next(case for case in cases if case["name"] == name))


def compare(case: dict[str, object], *, geometry: bool = True) -> dict[str, object]:
    identity = table_source_identity(case["original"], "a" * 64, 1)
    return TableRecoveryComparator().compare(
        case["original"], case["candidate"], {"source_identity": identity},
        {"status": "success", "source_identity": identity},
        case["evidence"], identity, geometry=geometry,
    )


class GeometryFixtureGateTests(unittest.TestCase):
    def test_every_geometric_fixture_has_its_expected_decision(self) -> None:
        cases = geometry_fixture_cases(load("chandra_table_recovery_granite_geometry.json"))
        self.assertGreaterEqual(len(cases), 10)
        for case in cases:
            with self.subTest(fixture=case["name"]):
                outcome = compare(case)
                self.assertEqual(
                    outcome["recommendation"],
                    "chandra" if case["expected"] == "accept" else "original",
                    outcome["reasons"],
                )
                self.assertFalse(outcome["applied"])

    def test_row_split_regression_is_rejected_by_geometry_itself(self) -> None:
        outcome = compare(fixture_case("row_split_regression"))
        self.assertIn("row_split_not_source_grounded", outcome["reasons"])
        self.assertIn("source_token_coverage_not_strictly_greater", outcome["reasons"])

    def test_false_row_collapse_cannot_use_a_join_or_header_proof(self) -> None:
        outcome = compare(fixture_case("false_row_collapse"))
        self.assertEqual(outcome["recommendation"], "original")
        self.assertEqual(outcome["geometry"]["split_row_join"]["reason"], "no_vector_cell_boundary")
        self.assertEqual(outcome["geometry"]["headers"]["disproven_column_headers"], 0)
        self.assertIn("source_token_coverage_not_strictly_greater", outcome["reasons"])

    def test_genuine_join_is_only_a_recommendation(self) -> None:
        outcome = compare(fixture_case("genuine_split_row_join"))
        self.assertEqual(outcome["recommendation"], "chandra")
        self.assertIn("source_token_coverage_not_strictly_greater:split_row_join", outcome["proofs"])
        self.assertFalse(outcome["applied"])

    def test_structure_only_fixtures_without_geometry_keep_legacy_rejections(self) -> None:
        fixture = load("chandra_table_recovery_granite_structure_only.json")
        case = fixture_case("genuine_split_row_join")
        case["evidence"] = evidence_from_sources([{"text": fixture["evidence_text"]}], "")
        outcome = compare(case)
        self.assertEqual(outcome["geometry"]["status"], "evidence_without_geometry")
        self.assertEqual(outcome["recommendation"], "original")


class GeometryFailClosedTests(unittest.TestCase):
    def test_default_comparator_is_unchanged_and_ignores_geometry(self) -> None:
        outcome = compare(fixture_case("genuine_split_row_join"), geometry=False)
        self.assertEqual(outcome["schema_version"], COMPARISON_SCHEMA_VERSION)
        self.assertNotIn("geometry", outcome)
        self.assertEqual(
            outcome["reasons"],
            ["source_token_coverage_not_strictly_greater", "header_loss_or_rearrangement"],
        )

    def test_missing_vector_boundaries_block_the_join(self) -> None:
        case = fixture_case("genuine_split_row_join")
        case["evidence"]["cell_rectangles"] = []
        outcome = compare(case)
        self.assertEqual(outcome["geometry"]["split_row_join"]["reason"], "no_vector_cell_boundary")
        self.assertEqual(outcome["recommendation"], "original")

    def test_values_on_the_continuation_line_block_the_join(self) -> None:
        case = fixture_case("genuine_split_row_join")
        for word in case["evidence"]["native_words"]:
            if word["text"] in {"10", "20", "30"}:
                word["box"] = [word["box"][0], 140, word["box"][2], 150]
        outcome = compare(case)
        self.assertEqual(outcome["recommendation"], "original")

    def test_unusable_geometry_statuses_fail_closed(self) -> None:
        for status in ("misaligned", "alignment_unverified", "no_words"):
            with self.subTest(status=status):
                case = fixture_case("genuine_split_row_join")
                case["evidence"]["geometry"]["status"] = status
                outcome = compare(case)
                self.assertEqual(outcome["geometry"]["status"], status)
                self.assertEqual(outcome["recommendation"], "original")

    def test_native_and_ocr_disagreement_fails_closed(self) -> None:
        case = fixture_case("genuine_split_row_join")
        case["evidence"]["tesseract_words"] = [
            {**word, "text": "zzz", "tokens": ["zzz"], "confidence": 95.0, "page_box": word["box"]}
            for word in case["evidence"]["native_words"]
        ]
        self.assertEqual(source_words(case["evidence"])["status"], "native_ocr_conflict")
        self.assertEqual(compare(case)["recommendation"], "original")

    def test_ambiguous_cell_mapping_is_incomplete(self) -> None:
        case = fixture_case("genuine_split_row_join")
        case["evidence"]["native_words"].append(
            {"text": "Pandemic", "tokens": ["pandemic"], "box": [10, 182, 50, 192]}
        )
        sources = source_words(case["evidence"])
        mapping = map_cells(case["candidate"], sources["words"])
        self.assertEqual(mapping["status"], "incomplete")
        self.assertEqual(compare(case)["recommendation"], "original")

    def test_tokenless_low_confidence_mark_on_a_ruling_is_ignored(self) -> None:
        case = fixture_case("genuine_split_row_join")
        on_rule = {"text": "|", "tokens": [], "confidence": 20.0, "page_box": [104, 130, 106, 136]}
        off_rule = {"text": "~", "tokens": [], "confidence": 20.0, "page_box": [40, 142, 44, 148]}
        case["evidence"]["tesseract_low_confidence_words"] = [on_rule]
        self.assertEqual(source_words(case["evidence"])["uncertain_regions"], [])
        case["evidence"]["tesseract_low_confidence_words"] = [off_rule]
        case["evidence"]["native_words"] = [
            word for word in case["evidence"]["native_words"] if word["text"] != "Bronchiolitis"
        ]
        self.assertEqual(len(source_words(case["evidence"])["uncertain_regions"]), 1)

    def test_identifier_pieces_keep_signs_currency_and_percent(self) -> None:
        self.assertNotEqual(_identifier_pieces("-10"), _identifier_pieces("10"))
        self.assertNotEqual(_identifier_pieces("$5,000"), _identifier_pieces("5,000"))
        self.assertNotEqual(_identifier_pieces("10.2%"), _identifier_pieces("10.2"))
        self.assertNotEqual(_identifier_pieces("(1,234)"), _identifier_pieces("1,234"))
        self.assertEqual(
            _identifier_pieces("Tariff Treatment - 1992"), _identifier_pieces("Tariff Treatment 1992")
        )
        self.assertEqual(_identifier_pieces("Rate 1988-91 (%)"), _identifier_pieces("Rate 1988-91"))

    def test_low_confidence_ocr_identifier_cannot_ground_a_value(self) -> None:
        case = fixture_case("genuine_split_row_join_ocr_only")
        for word in case["evidence"]["tesseract_words"]:
            if word["text"] == "20":
                word["confidence"] = 70.0
        outcome = compare(case)
        self.assertIn("identifier_mismatch", outcome["reasons"])


class RotatedEvidenceTests(unittest.TestCase):
    @unittest.skipUnless(
        __import__("importlib").util.find_spec("pymupdf"), "PyMuPDF is required"
    )
    def test_rotated_page_native_words_and_drawings_share_the_crop_frame(self) -> None:
        import pymupdf
        from table_recovery import collect_table_evidence, page_drawings

        document = pymupdf.open()
        page = document.new_page(width=300, height=500)
        page.insert_text((50, 100), "Alpha 12", fontsize=12)
        page.draw_rect(pymupdf.Rect(40, 85, 200, 110), color=(0, 0, 0))
        page.set_rotation(90)
        crop_rect = pymupdf.Rect(40, 85, 200, 110) * page.rotation_matrix
        crop = {
            "expanded_box": [crop_rect.x0 - 5, crop_rect.y0 - 5, crop_rect.x1 + 5, crop_rect.y1 + 5],
            "original_box": [crop_rect.x0, crop_rect.y0, crop_rect.x1, crop_rect.y1],
            "render_dpi": 200, "crop_sha256": "0" * 64, "rotation_normalization": 270,
        }
        path = FINAL / f".rotated-evidence-{id(self)}.png"
        try:
            page.get_pixmap(clip=pymupdf.Rect(*crop["expanded_box"]), dpi=200).save(str(path))
            evidence, _tsv = collect_table_evidence(
                page, crop, path, ["eng"], {"widgets": []}, 1, drawings=page_drawings(page),
            )
        finally:
            path.unlink(missing_ok=True)
            document.close()
        self.assertEqual(evidence["schema_version"], EVIDENCE_SCHEMA_VERSION)
        self.assertEqual([word["text"] for word in evidence["native_words"]], ["Alpha", "12"])
        for word in evidence["native_words"]:
            self.assertTrue(pymupdf.Rect(word["box"]).intersects(crop_rect))
        self.assertEqual(evidence["geometry"]["page_rotation"], 90)
        self.assertTrue(evidence["cell_rectangles"])
        self.assertTrue(all(
            pymupdf.Rect(box).intersects(crop_rect) for box in evidence["cell_rectangles"]
        ))


if __name__ == "__main__":
    unittest.main()
