"""Focused tests for CanonicalDocument-native assembly and training text."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import canonical_training as TRAINING  # noqa: E402
import document_assembly as ASSEMBLY  # noqa: E402
from text_quality import load_config  # noqa: E402


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def coherent_words(count=900):
    # Distinct content vocabulary plus ordinary English connective words.
    return " ".join("the" if i % 4 == 0 else f"observation{i}" for i in range(count))


class ChandraCompletenessTests(unittest.TestCase):
    def test_cross_page_prose_is_not_a_strong_fallback(self):
        text = coherent_words()
        self.assertFalse(ASSEMBLY.chandra_completeness(text, " ".join(text.split()[:350]),
                         fallback_page_scoped=False)["truncated"])
        element = {"kind": "text", "provenance": {"self_ref": "#/texts/0"}}
        for provenance, expected in (([{"page_no": 1}], True),
                                     ([{"page_no": 1}, {"page_no": 2}], False), ([], False)):
            self.assertEqual(ASSEMBLY.chandra_fallback_page_scoped(
                [element], {"#/texts/0": {"prov": provenance}}, 1), expected)

    def test_matching_prefix_with_coherent_tail_is_rejected(self):
        text = coherent_words()
        result = ASSEMBLY.chandra_completeness(text, " ".join(text.split()[:350]))
        self.assertTrue(result["truncated"])
        self.assertEqual(result["tail_words"], 550)

    def test_shorter_clean_output_does_not_prefer_garbage(self):
        for fallback in ("total " * 900, "the government report " * 300, "@@@ \ufffd " * 450):
            self.assertFalse(ASSEMBLY.chandra_completeness(fallback, coherent_words(350))["truncated"])

    def test_comparable_formatting_and_abrupt_ending_are_allowed(self):
        text = coherent_words(400)
        self.assertFalse(ASSEMBLY.chandra_completeness(text, "\n".join(text.split()[:390]))["truncated"])

    def test_shorter_different_content_is_not_a_truncated_prefix(self):
        self.assertFalse(ASSEMBLY.chandra_completeness(coherent_words(),
            coherent_words(350).replace("observation", "recovered"))["truncated"])

    def test_footer_only_tail_does_not_trigger(self):
        prefix = coherent_words(350)
        footer = " ".join(f"footer{i}" for i in range(550))
        self.assertFalse(ASSEMBLY.chandra_completeness(prefix + " " + footer, prefix)["truncated"])

    def test_short_or_missing_fallback_preserves_candidate(self):
        for fallback in ("", "short incomplete fallback"):
            self.assertFalse(ASSEMBLY.chandra_completeness(fallback, coherent_words(350))["truncated"])


class ChandraParsingTests(unittest.TestCase):
    def test_void_tags_lists_math_and_inputs_keep_all_text(self) -> None:
        raw = (
            '<div data-bbox="100 100 900 200" data-label="Text"><p>Name: A<br/>'
            'File: B<hr/>Line 2<sup>nd</sup></p></div>'
            '<div data-bbox="100 210 900 300" data-label="List-Group"><ul>'
            '<li>first</li><li>second</li></ul><ol><li>alpha</li></ol></div>'
            '<div data-bbox="100 310 900 400" data-label="Equation-Block">'
            '<math display="block">x^2</math></div>'
            '<div data-bbox="100 410 900 500" data-label="Text"><p>Inline '
            '<math>y</math> here <input type="checkbox" checked/> Yes '
            '<input type="checkbox"/> No</p></div>'
            '<div data-bbox="100 510 900 600" data-label="Image">'
            '<img alt="A red maple leaf"/></div>'
        )
        blocks = ASSEMBLY.parse_chandra_blocks(raw)
        self.assertEqual([block["label"] for block in blocks], [
            "Text", "List-Group", "Equation-Block", "Text", "Image",
        ])
        self.assertEqual(blocks[0]["text"], "Name: A\nFile: B\nLine 2^{nd}")
        self.assertEqual(blocks[1]["text"], "- first\n- second\n1. alpha")
        self.assertEqual(blocks[2]["equations"], [("x^2", True)])
        self.assertEqual(blocks[3]["text"], "Inline \\( y \\) here [x] Yes [ ] No")
        self.assertEqual(blocks[4]["text"], "A red maple leaf")
        self.assertEqual(blocks[0]["bounding_box"], [0.1, 0.1, 0.9, 0.2])

    def test_authoritative_table_replaces_matching_model_table(self) -> None:
        blocks = ASSEMBLY.parse_chandra_blocks(
            '<div data-bbox="100 100 900 150" data-label="Text"><p>Intro</p></div>'
            '<div data-bbox="100 200 900 500" data-label="Table"><table><tr>'
            '<td>wrong</td></tr></table></div>'
            '<div data-bbox="100 600 900 700" data-label="Table"><table><tr>'
            '<td>orphan</td></tr></table></div>'
            '<div data-bbox="100 800 900 850" data-label="Text"><p>Outro</p></div>'
        )
        table = {
            "page_number": 1, "kind": "table", "table_id": "table_0001",
            "bounding_box": [0.1, 0.21, 0.9, 0.5],
            "provenance": {"system": "tableformer"},
        }
        unmatched = {
            "page_number": 1, "kind": "table", "table_id": "table_0002",
            "bounding_box": [0.0, 0.0, 0.05, 0.05],
            "provenance": {"system": "tableformer"},
        }
        elements, metadata, _, _ = ASSEMBLY.chandra_page_elements(
            blocks, 1, [table, unmatched], []
        )
        kinds = [(element["kind"], element.get("table_id")) for element in elements]
        self.assertEqual(kinds, [
            ("text", None), ("table", "table_0001"), ("model_table", None),
            ("text", None), ("table", "table_0002"),
        ])
        self.assertEqual(metadata["status"], "merge_partial")
        self.assertNotIn("matched_chandra_block", table["provenance"])


def chandra_block(number: int, label: str, box: list[float], text: str = "") -> dict:
    return {
        "block_number": number, "label": label, "bounding_box": box,
        "heading_level": None, "text": text, "equations": [], "alt_texts": [],
    }


def docling_visual(box: list[float], visual_id: str = "visual_001_01") -> dict:
    return {
        "page_number": 1, "kind": "visual", "label": "picture",
        "visual_id": visual_id, "bounding_box": box,
        "provenance": {"system": "docling"},
    }


class ChandraReconciliationTests(unittest.TestCase):
    def test_picture_replaces_matching_block_between_chandra_text(self) -> None:
        blocks = [
            chandra_block(1, "Text", [0.1, 0.0, 0.9, 0.15], "Introductory text."),
            chandra_block(2, "Picture", [0.1, 0.2, 0.9, 0.6]),
            chandra_block(3, "Text", [0.1, 0.7, 0.9, 0.9], "Chandra prose remains."),
        ]
        elements, metadata, _, _ = ASSEMBLY.chandra_page_elements(
            blocks, 1, [], [docling_visual([0.1, 0.2, 0.9, 0.6])]
        )
        self.assertEqual(
            [(element["kind"], element.get("text") or element.get("visual_id")) for element in elements],
            [("text", "Introductory text."), ("visual", "visual_001_01"),
             ("text", "Chandra prose remains.")],
        )
        self.assertEqual((metadata["status"], metadata["matched_count"]), ("merged", 1))

    def test_docling_bottom_left_box_is_normalized_to_top_left(self) -> None:
        box = {"l": 10, "t": 80, "r": 90, "b": 40, "coord_origin": "BOTTOMLEFT"}
        self.assertEqual(ASSEMBLY.normalized_box(box, 100, 100), [0.1, 0.2, 0.9, 0.6])

    def test_zero_overlap_is_partial_and_keeps_picture(self) -> None:
        elements, metadata, _, _ = ASSEMBLY.chandra_page_elements(
            [chandra_block(1, "Picture", [0.8, 0.8, 1.0, 1.0])],
            1, [], [docling_visual([0.0, 0.0, 0.2, 0.2])],
        )
        self.assertEqual(metadata["status"], "merge_partial")
        self.assertIn("authoritative_block_unmatched", metadata["partial_reasons"])
        self.assertEqual(elements[-1]["visual_id"], "visual_001_01")

    def test_chandra_block_is_not_reused(self) -> None:
        elements, metadata, _, _ = ASSEMBLY.chandra_page_elements(
            [chandra_block(1, "Picture", [0.1, 0.2, 0.9, 0.6])],
            1, [],
            [docling_visual([0.1, 0.2, 0.9, 0.6], "visual_001_01"),
             docling_visual([0.1, 0.2, 0.9, 0.6], "visual_001_02")],
        )
        self.assertEqual(metadata["matched_count"], 1)
        self.assertEqual(metadata["status"], "merge_partial")
        self.assertEqual(
            [element["visual_id"] for element in elements],
            ["visual_001_01", "visual_001_02"],
        )


class TesseractTableTextTests(unittest.TestCase):
    TSV = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        "1\t1\t0\t0\t0\t0\t0\t0\t1000\t1000\t-1\t\n"
        "5\t1\t1\t1\t1\t1\t100\t50\t100\t20\t95\tIntro\n"
        "5\t1\t2\t1\t1\t1\t100\t300\t100\t20\t95\tCell\n"
        "5\t1\t3\t1\t1\t1\t100\t800\t100\t20\t95\tOutro\n"
    )

    def page(self, root: Path) -> dict:
        (root / "pages").mkdir(exist_ok=True)
        (root / "pages" / "page_001.tsv").write_text(self.TSV, encoding="utf-8")
        return {
            "tesseract_probe": {"render": {"width": 1000, "height": 1000}},
            "tesseract_quality": {"raw_tsv_file": str(root / "pages" / "page_001.tsv")},
        }

    def test_words_inside_table_box_are_removed_from_page_text(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            text = ASSEMBLY.parse_tesseract_tsv(self.TSV)["text"]
            table = {"kind": "table", "bounding_box": [0.05, 0.25, 0.5, 0.4]}
            filtered, record = ASSEMBLY.tesseract_text_without_tables(
                root, self.page(root), text, [table], 0
            )
            self.assertEqual(filtered, "Intro\n\nOutro")
            self.assertEqual(record["status"], "applied")
            self.assertEqual(record["words_removed"], 1)

    def test_removal_requires_exact_tsv_reproduction(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            table = {"kind": "table", "bounding_box": [0.05, 0.25, 0.5, 0.4]}
            text, record = ASSEMBLY.tesseract_text_without_tables(
                root, self.page(root), "Edited text", [table], 0
            )
            self.assertEqual(text, "Edited text")
            self.assertEqual(record["reason"], "tsv_does_not_reproduce_selected_text")
            _, rotated = ASSEMBLY.tesseract_text_without_tables(
                root, self.page(root), "Edited text", [table], 90
            )
            self.assertEqual(rotated["reason"], "rotated_page")

    def test_final_empty_word_row_without_trailing_tab_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            page = self.page(root)
            tsv = self.TSV + "5\t1\t4\t1\t1\t1\t100\t900\t100\t20\t95"
            (root / "pages" / "page_001.tsv").write_text(tsv, encoding="utf-8")
            text = ASSEMBLY.parse_tesseract_tsv(tsv)["text"]
            table = {"kind": "table", "bounding_box": [0.05, 0.25, 0.5, 0.4]}
            filtered, record = ASSEMBLY.tesseract_text_without_tables(root, page, text, [table], 0)
            self.assertEqual(filtered, "Intro\n\nOutro")
            self.assertEqual(record["words_removed"], 1)


class TrainingSerializationTests(unittest.TestCase):
    def test_reliable_form_drops_viewer_buttons_and_redacts_passwords(self) -> None:
        form = {
            "uncertainty": {"structure_reliable": True},
            "title": None,
            "fields": [
                {"label": "Name", "field_type": "text", "value": "Ada"},
                {"label": "Secret", "field_type": "text", "value": "pw", "field_flags": 1 << 13},
                {"label": "Print", "field_type": "button", "value": "Print"},
                {"label": "Empty", "field_type": "text", "value": None},
            ],
        }
        text, discarded = TRAINING.form_training_text(form)
        self.assertEqual(discarded, 1)
        self.assertEqual(text, "Form\n\nName: Ada\nSecret: [Redacted password field]")
        flattened = {"uncertainty": {"structure_reliable": False}, "raw_text": "x"}
        self.assertEqual(TRAINING.form_training_text(flattened), ("", 0))

    def test_cleaning_removes_noise_but_never_math(self) -> None:
        config, _ = load_config()
        cleaned, metadata = TRAINING.clean_page_prose(
            ["Readable sentence.\n######################\n\\( a_{1} \\) ~~~~~~~~~~~~~~~~"],
            config,
        )
        self.assertEqual(cleaned, ["Readable sentence.\n\\( a_{1} \\) ~~~~~~~~~~~~~~~~"])
        self.assertEqual(metadata["removed_line_count"], 1)

    def test_table_falls_back_to_lossless_grid_when_cells_would_be_dropped(self) -> None:
        table = {
            "training_text": "Table\n\nRow 1:\nA: 1",
            "cells": [
                {"text": "A", "row_start": 0, "column_start": 0},
                {"text": "1", "row_start": 1, "column_start": 0},
                {"text": "hidden", "row_start": 1, "column_start": 1},
            ],
        }
        text, method = TRAINING.table_training_text(table)
        self.assertEqual(method, "lossless_row_grid")
        self.assertEqual(text, "Table\n\nA\n1 | hidden")


class AssemblyIntegrationTests(unittest.TestCase):
    def build_run(self, root: Path, chandra_status: str) -> Path:
        run = root / "run_0001"
        pages = [
            {
                "page_number": 1, "page_class": "digital_text",
                "selected_text_source": "docling_structure_preserved",
                "routes": ["docling_native_text", "granite_photograph_pending"],
                "route_reason_codes": [], "is_scanned_candidate": False,
                "pictures": [{
                    "page_picture_number": 1, "docling_self_ref": "#/pictures/0",
                    "classification": {"top_class": "photograph", "top_confidence": 0.9},
                    "granite_task_type": "photograph", "image_file": str(run / "assets/p.png"),
                    "granite_output_folder": str(run / "charts/page_001_photograph_01"),
                }],
            },
            {
                "page_number": 2, "page_class": "printed_scan",
                "selected_text_source": "chandra",
                "routes": ["docling_ocr_text", "chandra_pending"],
                "route_reason_codes": [], "is_scanned_candidate": True,
                "pictures": [], "tesseract_quality": {},
            },
        ]
        write_json(run / "routing_manifest.json", {
            "source_pdf": str(run / "source.pdf"), "page_count": 2, "pages": pages,
        })
        (run / "source.pdf").write_bytes(b"%PDF-1.4\nassembly fixture\n")
        box = {"l": 10, "t": 700, "r": 500, "b": 650, "coord_origin": "BOTTOMLEFT"}
        write_json(run / "document.json", {
            "pages": {"1": {"size": {"width": 600, "height": 800}}, "2": {"size": {"width": 600, "height": 800}}},
            "body": {"children": [
                {"$ref": "#/texts/0"}, {"$ref": "#/texts/1"}, {"$ref": "#/pictures/0"},
                {"$ref": "#/texts/2"},
            ]},
            "texts": [
                {"self_ref": "#/texts/0", "label": "page_header", "content_layer": "furniture", "text": "Running header", "prov": [{"page_no": 1, "bbox": box}]},
                {"self_ref": "#/texts/1", "label": "section_header", "level": 1, "text": "Heading", "prov": [{"page_no": 1, "bbox": box}]},
                {"self_ref": "#/texts/2", "label": "text", "text": "Docling scan text", "prov": [{"page_no": 2, "bbox": box}]},
            ],
            "pictures": [{"self_ref": "#/pictures/0", "prov": [{"page_no": 1, "bbox": box}]}],
            "tables": [], "groups": [],
        })
        folder = run / "charts/page_001_photograph_01"
        write_json(folder / "granite_metadata.json", {
            "schema_version": "picture-result-2.1", "status": "success",
            "task_type": "photograph", "prompt_versions": ["granite-photograph-2"],
            "response_language_validation": {"publishable": True, "confident_mismatch": False},
        })
        (folder / "picture_summary.txt").write_text("A bridge at dusk.", encoding="utf-8")
        result = {"status": chandra_status, "output_quality": "complete", "parsed_markdown": "Chandra text"}
        write_json(run / "chandra/page_002/result.json", result)
        (run / "chandra/page_002/raw.html").write_text(
            '<div data-bbox="0 0 1000 100" data-label="Text"><p>Chandra text</p></div>', encoding="utf-8"
        )
        return run

    def test_historical_contaminated_tesseract_recovers_without_artifact_writes(self):
        from test_ocr_routing import integrity_tsv
        for missing_tsv in (False,True):
            with self.subTest(missing_tsv=missing_tsv), tempfile.TemporaryDirectory() as tmp:
                run=self.build_run(Path(tmp),"failed")
                manifest=json.loads((run/"routing_manifest.json").read_text())
                page=manifest["pages"][1];page["routes"]=[];page["selected_text_source"]="tesseract"
                tsv=integrity_tsv();folder=run/"pages/tesseract";folder.mkdir(parents=True)
                txt=folder/"page_002.txt";raw=folder/"page_002.tsv"
                txt.write_text("Normal prose\n"+"\n".join(tsv.splitlines()[2:]));raw.write_text(tsv)
                page["tesseract_quality"]={"raw_text_file":str(txt),"raw_tsv_file":str(raw)}
                write_json(run/"routing_manifest.json",manifest)
                if missing_tsv:raw.unlink()
                before=txt.read_bytes();document=ASSEMBLY.assemble_document(run)
                self.assertEqual(txt.read_bytes(),before)
                self.assertEqual(ASSEMBLY.assemble_document(run),document)
                record=document["pages"][1]
                self.assertTrue(record["tesseract_text_integrity"]["warnings"])
                self.assertNotIn("5\t1\t",document["training_text"])
                if missing_tsv:
                    self.assertEqual(record["final_text_source"],"docling")
                    self.assertEqual(document["assembly"]["status"],"incomplete")
                else:
                    self.assertEqual(record["final_text_source"],"tesseract")
                    self.assertIn("The government of Canada",document["training_text"])

    def test_accepted_chandra_page_and_granite_visual(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            document = ASSEMBLY.assemble_document(self.build_run(Path(temporary), "success"))
        self.assertEqual(document["assembly"]["status"], "complete")
        self.assertEqual(
            [page["final_text_source"] for page in document["pages"]], ["docling", "chandra"]
        )
        self.assertEqual(
            document["training_text"],
            "## Heading\n\nPhotograph: A bridge at dusk.\n\nChandra text\n",
        )
        header = next(element for element in document["elements"] if element.get("furniture"))
        self.assertEqual(header["training"]["reason"], "page_furniture")

    def test_selected_failed_chandra_text_is_used_without_hiding_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = self.build_run(Path(temporary), "failed")
            path = run / "chandra/page_002/result.json"
            result = json.loads(path.read_text())
            result.update(best_effort=True, selected_attempt=1,
                          parsed_markdown="Selected partial OCR", output_quality="partial")
            write_json(path, result)
            (run / "chandra/page_002/raw.html").write_text("Selected partial OCR")
            document = ASSEMBLY.assemble_document(run)
        self.assertIn("Selected partial OCR", document["training_text"])
        self.assertNotIn("Docling scan text", document["training_text"])
        self.assertEqual(document["assembly"]["status"], "incomplete")
        page = document["pages"][1]
        self.assertTrue(page["chandra"]["best_effort"])
        self.assertFalse(page["chandra"]["accepted"])
        self.assertEqual(page["chandra"]["result_status"], "failed")

    def test_embedded_chandra_html_is_authoritative_with_legacy_fallback(self):
        import copy
        for status, best_effort in (("success", False), ("failed", True)):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                run = self.build_run(Path(tmp), status)
                path = run / "chandra/page_002/result.json"
                result = json.loads(path.read_text())
                raw = (path.parent / "raw.html").read_text()
                result.update(best_effort=best_effort, raw_html=raw)
                write_json(path, result)
                expected = ASSEMBLY.assemble_document(run)
                (path.parent / "raw.html").write_text("stale sidecar must not override result")
                self.assertEqual(ASSEMBLY.assemble_document(run), expected)
                (path.parent / "raw.html").unlink()
                self.assertEqual(ASSEMBLY.assemble_document(run), expected)
                result.pop("raw_html");write_json(path, result)
                (path.parent / "raw.html").write_text(raw)
                self.assertEqual(ASSEMBLY.assemble_document(run), expected)

    def test_missing_or_short_fallback_keeps_successful_chandra(self):
        for fallback in ("", "Incomplete fallback"):
            with self.subTest(fallback=fallback), tempfile.TemporaryDirectory() as tmp:
                run = self.build_run(Path(tmp), "success")
                path = run / "document.json"
                doc = json.loads(path.read_text());doc["texts"][2]["text"] = fallback
                write_json(path, doc)
                document = ASSEMBLY.assemble_document(run)
                self.assertEqual(document["pages"][1]["final_text_source"], "chandra")
                self.assertTrue(document["pages"][1]["chandra"]["accepted"])

    def test_truncation_retains_canonical_fallback_and_execution_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.build_run(Path(tmp), "success")
            path = run / "document.json"
            doc = json.loads(path.read_text())
            fallback = coherent_words()
            doc["texts"][2]["text"] = fallback
            write_json(path, doc)
            path = run / "chandra/page_002/result.json"
            result = json.loads(path.read_text())
            prefix = " ".join(fallback.split()[:350])
            result.update(raw_html='<div data-label="Text">' + prefix + '</div>', parsed_markdown=prefix)
            write_json(path, result)
            before = path.read_bytes()
            document = ASSEMBLY.assemble_document(run)
            self.assertEqual(path.read_bytes(), before)
            # Reassembly/recovery repeats the same selection without mutating evidence.
            self.assertEqual(ASSEMBLY.assemble_document(run), document)
        page = document["pages"][1]
        self.assertEqual(page["chandra"]["result_status"], "success")
        self.assertEqual(page["chandra"]["replacement_quality"], "truncated")
        self.assertFalse(page["chandra"]["accepted"])
        self.assertFalse(page["chandra"]["selected"])
        self.assertEqual(page["final_text_source"], "docling_quality_retained")
        self.assertIn("observation899", document["training_text"])
        requirement = document["assembly"]["unsatisfied_requirements"][0]
        self.assertEqual(requirement["status"], "success")
        self.assertIn("truncated", requirement["detail"])

    def test_failed_chandra_falls_back_and_marks_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            document = ASSEMBLY.assemble_document(self.build_run(Path(temporary), "failed"))
        self.assertEqual(document["assembly"]["status"], "incomplete")
        self.assertEqual(document["pages"][1]["final_text_source"], "docling_fallback")
        self.assertIn("Docling scan text", document["training_text"])
        self.assertEqual(
            [item["requirement"] for item in document["assembly"]["unsatisfied_requirements"]],
            ["chandra_page_result"],
        )


class NativeFormDuplicateTests(unittest.TestCase):
    """Deduplicate training only when complete text and geometry prove equivalence."""

    def serialize(self, text: str, box: list[float] | None, *, size: bool = True,
                  password: bool = False) -> tuple[str, dict, dict]:
        field = {"field_id": "field_0001", "field_type": "text", "label": "Name",
                 "value": "Ada Lovelace", "bounding_box": {
                     "left": 10, "top": 10, "right": 60, "bottom": 30},
                 "field_flags": 8192 if password else 0}
        form = {"fields": [field, {"field_id": "field_0002", "field_type": "button",
                "label": "Print", "value": "Print"}],
                "uncertainty": {"structure_reliable": True}}
        elements = [{"element_id": "text_1", "page_number": 1, "kind": "text",
                     "text": text, "bounding_box": box, "training": {"included": True}},
                    {"element_id": "form_1", "page_number": 1, "kind": "form",
                     "form_id": "form_0001", "training": {"included": True}}]
        training, metadata = TRAINING.build_training_text(
            elements, tables={}, forms={"form_0001": form}, visuals={},
            page_sizes={1: (100, 100)} if size else None,
        )
        self.assertEqual(form["fields"][0]["value"], "Ada Lovelace")
        self.assertEqual(metadata["viewer_buttons_discarded"], 1)
        self.assertNotIn("Print", training)
        return training, elements[1], metadata

    def test_exact_contained_duplicate_emitted_once(self) -> None:
        text, element, _ = self.serialize("Ada   Lovelace", [0.15, 0.15, 0.55, 0.25])
        self.assertNotIn("Name: Ada Lovelace", text)
        self.assertEqual(" ".join(text.split()).count("Ada Lovelace"), 1)
        self.assertEqual(element["duplicate_native_field_ids"], ["field_0001"])

    def test_different_partial_or_far_away_text_does_not_remove_value(self) -> None:
        for text, box in (
            ("Ada Lovelace Jr", [0.15, 0.15, 0.55, 0.25]),
            ("ada lovelace", [0.15, 0.15, 0.55, 0.25]),
            ("Ada Lovelace", [0.15, 0.75, 0.55, 0.85]),
            ("Ada Lovelace", [0.05, 0.15, 0.55, 0.25]),
            ("Ada Lovelace", None),
        ):
            with self.subTest(text=text, box=box):
                training, element, _ = self.serialize(text, box)
                self.assertIn("Name: Ada Lovelace", training)
                self.assertEqual(element["duplicate_native_field_ids"], [])

    def test_missing_page_dimensions_retains_native_value(self) -> None:
        text, element, _ = self.serialize("Ada Lovelace", [0.15, 0.15, 0.55, 0.25], size=False)
        self.assertIn("Name: Ada Lovelace", text)
        self.assertEqual(element["duplicate_native_field_ids"], [])

    def test_password_never_uses_duplicate_suppression(self) -> None:
        text, element, _ = self.serialize("Ada Lovelace", [0.15, 0.15, 0.55, 0.25], password=True)
        self.assertIn("Name: [Redacted password field]", text)
        self.assertEqual(element["duplicate_native_field_ids"], [])

    def test_options_and_unreliable_forms_never_deduplicate(self) -> None:
        form = {"uncertainty": {"structure_reliable": True}, "fields": [{
            "field_id": "field_0001", "field_type": "radio", "value": "Yes",
            "bounding_box": {"left": 0, "top": 0, "right": 100, "bottom": 100},
        }]}
        prose = [{"kind": "text", "element_id": "text_1",
                  "bounding_box": [0.1, 0.1, 0.2, 0.2]}]
        self.assertEqual(TRAINING.duplicate_native_field_ids(
            form, prose, {"text_1": "Yes"}, (100, 100)
        ), [])
        form["fields"][0]["field_type"] = "text"
        form["uncertainty"]["structure_reliable"] = False
        self.assertEqual(TRAINING.duplicate_native_field_ids(
            form, prose, {"text_1": "Yes"}, (100, 100)
        ), [])


if __name__ == "__main__":
    unittest.main()
