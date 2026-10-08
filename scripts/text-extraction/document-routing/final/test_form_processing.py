"""Focused tests for corpus-scale form extraction semantics."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_FOLDER = Path(__file__).resolve().parent

if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

from forms import analyze_form_structure, is_checkbox_line, run_form_processing  # noqa: E402
import ocr_routing as ROUTING  # noqa: E402
import pipeline as PIPELINE  # noqa: E402


class FormProcessingTests(unittest.TestCase):
    """Verify that form extraction does not depend on a prior schema."""

    def test_generic_form_is_successful_with_unknown_completeness(self) -> None:
        """General extraction succeeds while preserving coverage uncertainty."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            output = Path(temporary_folder)
            forms = output / "forms"
            forms.mkdir()
            page_text = output / "page_001.md"
            page_text.write_text(
                "Name: Ada Lovelace\n[x] Approved\n", encoding="utf-8"
            )
            (output / "document.md").write_text(
                page_text.read_text(encoding="utf-8"), encoding="utf-8"
            )
            (forms / "native_widgets.json").write_text("[]\n", encoding="utf-8")
            manifest = {
                "source_pdf": "/public/form.pdf",
                "page_count": 1,
                "document_language": {"language": "en"},
                "pages": [{
                    "page_number": 1,
                    "form_candidate": True,
                    "docling_text_file": str(page_text),
                    "routes": ["docling_ocr_form_candidate"],
                }],
            }
            (output / "routing_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            run_form_processing(output)

            result = json.loads(
                (forms / "structured_forms.json").read_text(encoding="utf-8")
            )["forms"][0]
            updated_manifest = json.loads(
                (output / "routing_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["field_completeness"], "unknown")
            self.assertFalse(result["schema_applied"])
            self.assertEqual(result["metrics"]["candidate_count"], 2)
            self.assertIn(
                "docling_generic_form_extracted",
                updated_manifest["pages"][0]["routes"],
            )


class FlattenedFormDetectionTests(unittest.TestCase):
    """Weak legal/list/table signals cannot establish a flattened form."""

    def test_legal_headings_and_alphabetical_clauses_are_not_controls(self) -> None:
        text = (
            "PART SIX: ADMINISTRATIVE AND INSTITUTIONAL PROVISIONS\n"
            "Chapter XII: Publication, Notification and Administration of Laws\n"
            "Article XII.1\nContact Points\nEach Party shall:\n"
            "(a) publish its laws;\n(b) notify the Parties;\n(c) respond to requests."
        )
        result = analyze_form_structure(text, 0)
        self.assertFalse(result["is_form_candidate"])
        self.assertEqual(result["signals"]["checkbox_count"], 0)
        for marker in ("(a)", "(b)", "(c)"):
            self.assertFalse(is_checkbox_line(marker + " Each Party shall..."))

    def test_numbered_prose_and_section_titles_are_not_forms(self) -> None:
        for text in (
            "Section 1: Scope\nSection 2: Application\nSection 3: Definitions",
            "1. Scope: Canada\n2. Application: All parties\n3. Definitions: See annex",
            "[1] Legal reference\n[2] Another reference\n[3] Final reference",
        ):
            with self.subTest(text=text):
                self.assertFalse(analyze_form_structure(text, 0)["is_form_candidate"])

    def test_cihr_research_titles_with_short_list_lines_are_not_forms(self) -> None:
        text = (
            "Name / Nom\nDepartment\nInstitution\nTitle\nJOSEPH, Lawrence\n"
            "Applied bayesian biostatistics: Methodological development in diagnostic studies\n"
            "McGill University\nPELLETIER, Jerry M\n"
            "Genetic alterations in cancer: WT1 as a paradigm\nBiochemistry"
        )
        self.assertFalse(analyze_form_structure(text, 0)["is_form_candidate"])
        self.assertFalse(analyze_form_structure(
            "Name | Institution | Research Area\nAda | University | Computing\n"
            "Grace | Institute | Mathematics", 0
        )["is_form_candidate"])

    def test_multiple_short_label_value_lines_remain_candidates(self) -> None:
        for text in (
            "Name: Ada Lovelace\nDepartment: Computing\nLocation: Ottawa",
            "Nom: Marie Curie\nService: Recherche\nVille: Montr\u00e9al",
        ):
            self.assertTrue(analyze_form_structure(text, 0)["is_form_candidate"])

    def test_explicit_checkbox_and_labelled_fill_controls_remain_candidates(self) -> None:
        for text in (
            "[x] Approved\n[ ] Declined",
            "\u2610 Yes\n\u2612 No",
            "Name: __________\nDate: __________",
            "Name:\n__________\nDate:\n__________",
        ):
            with self.subTest(text=text):
                self.assertTrue(analyze_form_structure(text, 0)["is_form_candidate"])

    def test_isolated_separators_and_empty_labels_are_insufficient(self) -> None:
        for text in (
            "__________\n__________", "Heading\n----------\n..........",
            "Name:\nDate:", "[ ] One ambiguous marker", "[ ]\n[x]",
            "Background: This is ordinary prose with many words and no controls.\n"
            "Scope: This is more prose describing the purpose of a report.\n"
            "Conclusion: This is a paragraph about the findings of this report.",
        ):
            self.assertFalse(analyze_form_structure(text, 0)["is_form_candidate"])

    def test_table_geometry_excludes_controls_but_keeps_independent_form(self) -> None:
        table = {"left": 0, "top": 0, "right": 200, "bottom": 200}
        inside = {"left": 10, "top": 20, "right": 190, "bottom": 50}
        regions = [{"text": "[x] A\n[ ] B\nName: Ada\nDate: Today\nCity: Ottawa",
                    "bounding_box": inside}]
        result = analyze_form_structure("unused", 0, text_regions=regions, table_boxes=[table])
        self.assertFalse(result["is_form_candidate"])
        self.assertEqual(result["signals"]["table_regions_excluded"], 1)
        regions.append({"text": "Name: ______\nDate: ______",
                        "bounding_box": {"left": 10, "top": 250, "right": 190, "bottom": 300}})
        self.assertTrue(analyze_form_structure(
            "unused", 0, text_regions=regions, table_boxes=[table]
        )["is_form_candidate"])

    def test_table_without_geometry_cannot_use_colons_alone(self) -> None:
        result = analyze_form_structure(
            "Name: Ada\nDate: Today\nCity: Ottawa", 0,
            table_boxes=[{"left": 0, "top": 0, "right": 200, "bottom": 200}],
        )
        self.assertFalse(result["is_form_candidate"])

    def test_docling_headings_and_unpositioned_table_text_are_not_evidence(self) -> None:
        headings = [{"text": "Scope: Canada", "label": "section_header"},
                    {"text": "Purpose: Research", "label": "section_header"},
                    {"text": "Overview: Today", "label": "title"}]
        self.assertFalse(analyze_form_structure(
            "", 0, text_regions=headings
        )["is_form_candidate"])
        self.assertFalse(analyze_form_structure(
            "", 0, text_regions=[{"text": "[x] A\n[ ] B"}],
            table_boxes=[{"left": 0, "top": 0, "right": 200, "bottom": 200}],
        )["is_form_candidate"])

    def test_bottom_left_table_boxes_and_native_widgets(self) -> None:
        box = {"left": 10, "top": 80, "right": 90, "bottom": 10,
               "coord_origin": "BOTTOMLEFT"}
        result = analyze_form_structure(
            "", 0, text_regions=[{"text": "[x] A\n[ ] B", "bounding_box": box}],
            table_boxes=[box],
        )
        self.assertFalse(result["is_form_candidate"])
        self.assertTrue(analyze_form_structure("ordinary prose", 1)["is_form_candidate"])

    def test_rejected_legal_page_keeps_native_routing_and_chart_eligibility(self) -> None:
        text = "PART ONE: GENERAL PART\nChapter I: Objectives\nEach Party shall:\n(a) cooperate."
        candidate = analyze_form_structure(text, 0)["is_form_candidate"]
        decision = ROUTING.route_page(
            ROUTING.compute_quality_features(text, text), mode="enabled",
            is_scan_candidate=False, is_flattened_form=False,
        )
        self.assertFalse(candidate)
        self.assertFalse(decision["submit"])
        picture = {"classification": {"granite_task_type": "chart", "top_confidence": 0.99},
                   "image_file": "chart.png", "bounding_box": {
                       "left": 0, "top": 0, "right": 80, "bottom": 80}}
        result = PIPELINE.picture_routing_decision(
            picture, decision, ROUTING.load_routing_policy(),
            page_width=100, page_height=100, page_class="digital_text",
            form_candidate=candidate, table_boxes=[],
        )
        self.assertTrue(result["granite_eligible"])

    def test_scanned_explicit_form_still_selects_specialized_route(self) -> None:
        text = "[x] Approved\n[ ] Declined"
        candidate = analyze_form_structure(text, 0)["is_form_candidate"]
        decision = ROUTING.route_page(
            ROUTING.compute_quality_features(text), mode="enabled",
            is_scan_candidate=True, is_flattened_form=candidate,
        )
        self.assertTrue(decision["submit"])
        self.assertEqual(decision["page_class"], "handwriting_or_flattened_form")


if __name__ == "__main__":
    unittest.main()
