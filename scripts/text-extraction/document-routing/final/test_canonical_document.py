"""Tests for the canonical record builders and the production finalize path."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


FINAL = Path(__file__).parent
sys.path.insert(0, str(FINAL))
import canonical_training as TRAINING  # noqa: E402
import document_assembly as ASSEMBLY  # noqa: E402
import pipeline as PIPELINE  # noqa: E402
from canonical_document import build_canonical_forms, serialize_canonical_table  # noqa: E402


LEGACY_ARTIFACTS = (
    "document_result.json",
    "document_with_chandra.md",
    "document_with_html_tables.md",
    "document_with_inline_charts.md",
    "document_with_inline_forms.md",
    "training_text.md",
    "evaluation_text.md",
    "combined_result.md",
    "combined_result.jsonl",
)


@contextmanager
def test_directory():
    root = Path("outputs/test-temp") / f"canonical-{uuid.uuid4().hex[:8]}"
    (root / "run").mkdir(parents=True)
    try:
        yield (root / "run").resolve()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def docling_fixture() -> dict[str, object]:
    return {
        "body": {
            "children": [
                {"$ref": "#/texts/0"},
                {"$ref": "#/groups/0"},
                {"$ref": "#/pictures/0"},
            ],
        },
        "groups": [{
            "self_ref": "#/groups/0",
            "children": [
                {"$ref": "#/texts/1"},
                {"$ref": "#/tables/0"},
            ],
        }],
        "texts": [
            {
                "self_ref": "#/texts/0",
                "label": "section_header",
                "text": "Heading",
                "prov": [{"page_no": 1, "bbox": {"l": 1, "t": 2}}],
            },
            {
                "self_ref": "#/texts/1",
                "label": "paragraph",
                "text": "Body text",
                "prov": [{"page_no": 1, "bbox": {"l": 2, "t": 3}}],
            },
        ],
        "tables": [{
            "self_ref": "#/tables/0",
            "label": "table",
            "prov": [{"page_no": 1, "bbox": {
                "l": 3,
                "t": 4,
                "r": 30,
                "b": 40,
                "coord_origin": "TOPLEFT",
            }}],
            "data": {
                "num_rows": 2,
                "num_cols": 2,
                "table_cells": [{
                    "text": "Header",
                    "start_row_offset_idx": 0,
                    "end_row_offset_idx": 1,
                    "start_col_offset_idx": 0,
                    "end_col_offset_idx": 2,
                    "column_header": True,
                    "row_header": False,
                    "row_section": True,
                    "row_span": 1,
                    "col_span": 2,
                    "bbox": [3, 4, 30, 12],
                    "docling_private_field": "not canonical",
                }],
            },
        }],
        "pictures": [{
            "self_ref": "#/pictures/0",
            "label": "picture",
            "prov": [{"page_no": 1, "bbox": {"l": 4, "t": 5}}],
        }],
        "key_value_items": [],
        "form_items": [],
    }


def write_finalize_fixture(output: Path, routes: list[str] | None = None) -> None:
    source_pdf = output / "source.pdf"
    source_pdf.write_bytes(b"%PDF-1.4\nfinalize fixture\n")
    (output / "document.md").write_text("Final source text.\n", encoding="utf-8")
    (output / "document.json").write_text(
        json.dumps(docling_fixture()), encoding="utf-8"
    )
    manifest = {
        "pipeline_version": PIPELINE.PIPELINE_VERSION,
        "source_pdf": str(source_pdf),
        "document_language": {"language": "en"},
        "document_is_scanned_candidate": False,
        "page_count": 1,
        "table_count": 1,
        "picture_count": 1,
        "chart_task_count": 0,
        "photograph_task_count": 0,
        "map_task_count": 0,
        "informative_picture_task_count": 0,
        "picture_crop_failure_count": 0,
        "widget_count": 0,
        "pages": [{
            "page_number": 1,
            "routes": routes or ["docling_native_text"],
            "selected_text_source": "docling",
            "pictures": [{
                "page_picture_number": 1,
                "docling_self_ref": "#/pictures/0",
                "classification": {"top_class": "logo", "is_excluded": True},
                "image_file": None,
            }],
        }],
    }
    (output / "routing_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )


def write_native_form_fixture(output: Path) -> None:
    """Add one native form with a password field and a viewer button."""

    forms_folder = output / "forms"
    forms_folder.mkdir()
    form = {
        "page_number": 1,
        "method": "pymupdf_native_widgets",
        "status": "success",
        "field_completeness": "complete",
        "output_language": "en",
        "fields": {},
    }
    (forms_folder / "structured_forms.json").write_text(
        json.dumps({"form_page_count": 1, "forms": [form]}),
        encoding="utf-8",
    )
    widgets = [{
        "page_number": 1,
        "field_name": "first_name",
        "field_label": "First Name",
        "field_type": "Text",
        "semantic_value": "John",
        "raw_value": "John",
        "field_flags": 0,
        "bbox": [10, 20, 100, 40],
    }, {
        "page_number": 1,
        "field_name": "secret",
        "field_label": "Password",
        "field_type": "Text",
        "semantic_value": "hunter2",
        "raw_value": "hunter2",
        "field_flags": 1 << 13,
        "bbox": [10, 50, 100, 70],
    }, {
        "page_number": 1,
        "field_name": "print_button",
        "field_label": "Print",
        "field_type": "Button",
        "semantic_value": None,
        "field_flags": 0,
        "bbox": [10, 80, 100, 90],
    }]
    (forms_folder / "native_widgets.json").write_text(
        json.dumps(widgets), encoding="utf-8"
    )


def finalize(output: Path, _root: Path) -> None:
    PIPELINE.run_finalize(argparse.Namespace(
        output_folder=output, trusted_output_root=output.parent
    ))


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class CanonicalRecordTests(unittest.TestCase):
    def test_recursive_reading_order_and_table_record(self) -> None:
        with test_directory() as root:
            write_finalize_fixture(root)
            document = ASSEMBLY.assemble_document(root)
            self.assertEqual(
                [element["kind"] for element in document["elements"]],
                ["heading", "text", "table", "visual"],
            )
            self.assertEqual(document["elements"][2]["table_id"], "table_0001")
            self.assertEqual(document["elements"][3]["visual_id"], "visual_001_01")
            table = document["tables"][0]
            self.assertEqual(
                table["source"], {"system": "docling", "self_ref": "#/tables/0"}
            )
            self.assertEqual((table["row_count"], table["column_count"]), (2, 2))
            self.assertEqual(table["bounding_boxes"][0]["right"], 30.0)
            cell = table["cells"][0]
            self.assertTrue(cell["is_column_header"])
            self.assertTrue(cell["is_row_section"])
            self.assertEqual(cell["column_span"], 2)
            self.assertNotIn("docling_private_field", cell)
            self.assertEqual(table["quality"]["schema_version"], "table-quality-1.0")
            self.assertEqual(table["quality"]["status"], "poor")
            self.assertEqual(
                table["training_text"],
                "Table\n\nColumns:\nHeader [column 1] | Header [column 2]",
            )

    def test_interactive_button_states_and_flattened_uncertainty(self) -> None:
        forms = [{
            "page_number": 1,
            "method": "pymupdf_native_widgets",
            "status": "success",
            "field_completeness": "complete",
            "fields": {"consent": {
                "field_name": "consent",
                "field_type": "CheckBox",
                "value": True,
                "raw_value": "Yes",
                "field_flags": 2,
                "bbox": [1, 2, 3, 4],
            }},
        }, {
            "page_number": 1,
            "method": "docling_generic_form_parser",
            "status": "success",
            "readable_text": "Possible flattened form\n\nName: Alex",
            "fields": {"field_001": {"value": "Alex"}},
        }]
        widgets = [{
            "page_number": 1,
            "field_name": "consent",
            "button_states": {"normal": ["Off", "Yes"]},
        }]
        native, flattened = build_canonical_forms(forms, widgets)
        self.assertEqual(native["fields"][0]["button_states"]["normal"], ["Off", "Yes"])
        self.assertEqual(native["fields"][0]["field_type"], "checkbox")
        self.assertEqual(native["training_text"], "Form\n\nconsent: Yes")
        self.assertEqual(flattened["completeness"], "unknown")
        self.assertEqual(flattened["fields"], [])
        self.assertFalse(flattened["uncertainty"]["structure_reliable"])
        self.assertEqual(flattened["raw_text"], "Possible flattened form\n\nName: Alex")

    def test_headerless_table_has_no_synthetic_column_words(self) -> None:
        cells = [
            {"text": "Belgium", "row_start": 0, "row_end": 1, "column_start": 0, "column_end": 1},
            {"text": "Phillips", "row_start": 0, "row_end": 1, "column_start": 1, "column_end": 2},
            {"text": "Japan", "row_start": 1, "row_end": 2, "column_start": 0, "column_end": 1},
            {"text": "349*", "row_start": 1, "row_end": 2, "column_start": 2, "column_end": 3},
            {"text": "", "row_start": 1, "row_end": 2, "column_start": 1, "column_end": 2},
        ]
        table = {"row_count": 2, "column_count": 3, "cells": cells}
        text, method = TRAINING.table_training_text({
            **table, "training_text": serialize_canonical_table(table),
        })
        self.assertEqual(text, "Table\n\nBelgium | Phillips\nJapan |  | 349*")
        self.assertEqual(method, "canonical_header_value")
        self.assertNotRegex(text, r"\bColumn \d+")
        for cell in cells:
            self.assertIn(cell["text"], text)


class FinalizeTests(unittest.TestCase):
    def test_finalize_writes_canonical_document_and_minimal_summary(self) -> None:
        with test_directory() as root:
            write_finalize_fixture(root)
            with patch.object(
                ASSEMBLY, "assemble_document", wraps=ASSEMBLY.assemble_document
            ) as assembler:
                finalize(root, root)
            assembler.assert_called_once_with(root)

            document = read(root / "canonical_document.json")
            summary = read(root / "run_summary.json")
            self.assertEqual(document["schema_version"], "canonical-document-2.0")
            self.assertEqual(
                document["document_id"],
                hashlib.sha256((root / "source.pdf").read_bytes()).hexdigest(),
            )
            self.assertEqual(
                document["source_occurrences"], [{"path": str(root / "source.pdf")}]
            )
            self.assertEqual(
                document["training_text"],
                TRAINING.build_training_text(
                    document["elements"],
                    tables={table["table_id"]: table for table in document["tables"]},
                    forms={},
                    visuals={visual["visual_id"]: visual for visual in document["visuals"]},
                )[0],
            )
            self.assertTrue(summary["pipeline_complete"])
            self.assertEqual(summary["assembly_status"], "complete")
            self.assertEqual(summary["pages"], 1)
            for name in LEGACY_ARTIFACTS:
                self.assertFalse((root / name).exists(), name)

    def test_summary_satisfies_orchestration_contract(self) -> None:
        with test_directory() as root:
            write_finalize_fixture(root)
            finalize(root, root)
            summary_text = (root / "run_summary.json").read_text(encoding="utf-8")
            # Same test as slurm/scale-experiment/run_scale_finalize_array.sh.
            self.assertRegex(summary_text, r'"pipeline_complete"[ \t]*:[ \t]*true')
            summary = json.loads(summary_text)
            for key in (
                "pages", "charts_detected", "charts_completed",
                "photographs_detected", "photographs_completed",
                "granite_model_load_seconds", "granite_inference_seconds",
                "known_component_runtime_seconds",
            ):
                self.assertIn(key, summary)

    def test_missing_chandra_result_is_incomplete_with_exit_success(self) -> None:
        with test_directory() as root:
            write_finalize_fixture(root, routes=["docling_ocr_text", "chandra_pending"])
            finalize(root, root)
            summary = read(root / "run_summary.json")
            document = read(root / "canonical_document.json")
            self.assertFalse(summary["pipeline_complete"])
            self.assertEqual(summary["assembly_status"], "incomplete")
            self.assertEqual(document["pages"][0]["final_text_source"], "docling_fallback")
            self.assertEqual(
                [item["requirement"] for item in document["assembly"]["unsatisfied_requirements"]],
                ["chandra_page_result"],
            )
            self.assertIsNone(
                re.search(r'"pipeline_complete"[ \t]*:[ \t]*true',
                          (root / "run_summary.json").read_text(encoding="utf-8"))
            )

    def test_fatal_assembly_failure_exits_with_error_after_writing_status(self) -> None:
        with test_directory() as root:
            write_finalize_fixture(root)
            with patch.object(TRAINING, "MAX_TRAINING_TEXT_CHARACTERS", 5), \
                    self.assertRaisesRegex(RuntimeError, "training_text_exceeds_size_limit"):
                finalize(root, root)
            summary = read(root / "run_summary.json")
            self.assertFalse(summary["pipeline_complete"])
            self.assertEqual(summary["assembly_status"], "failed")
            self.assertEqual(read(root / "canonical_document.json")["training_text"], "")

    def test_canonical_write_failure_publishes_no_summary(self) -> None:
        with test_directory() as root:
            write_finalize_fixture(root)
            original_write_json = PIPELINE.write_json

            def fail_canonical_write(path: Path, data: object) -> None:
                if path.name == "canonical_document.json":
                    raise OSError("forced canonical write failure")
                original_write_json(path, data)

            with patch.object(PIPELINE, "write_json", side_effect=fail_canonical_write), \
                    self.assertRaisesRegex(OSError, "forced canonical write failure"):
                finalize(root, root)
            self.assertFalse((root / "run_summary.json").exists())

    def test_unresolved_visual_reference_fails_validation(self) -> None:
        with test_directory() as root:
            write_finalize_fixture(root)
            manifest = read(root / "routing_manifest.json")
            manifest["pages"][0]["pictures"] = []
            (root / "routing_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unresolved visual_id"):
                finalize(root, root)
            self.assertFalse((root / "run_summary.json").exists())

    def test_native_form_redacts_password_and_drops_viewer_button(self) -> None:
        with test_directory() as root:
            write_finalize_fixture(root)
            write_native_form_fixture(root)
            finalize(root, root)
            document = read(root / "canonical_document.json")
            self.assertIn("First Name: John", document["training_text"])
            self.assertIn("Password: [Redacted password field]", document["training_text"])
            self.assertNotIn("hunter2", document["training_text"])
            self.assertNotIn("hunter2", (root / "canonical_document.json").read_text(encoding="utf-8"))
            self.assertNotIn("Print", document["training_text"])
            self.assertEqual(document["training_text_metadata"]["viewer_buttons_discarded"], 1)

    def test_chandra_failure_fallback_run_assembles_as_incomplete(self) -> None:
        with test_directory() as root:
            write_finalize_fixture(root, routes=["chandra_pending"])
            pages = [{"page_number": 1, "routes": ["chandra_pending"]}]
            (root / "document.json").write_text(
                json.dumps({"document_id": "fallback", "pages": pages}), encoding="utf-8"
            )
            manifest = read(root / "routing_manifest.json")
            manifest["pages"][0].update(selected_text_source="chandra", pictures=[])
            (root / "routing_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            finalize(root, root)
            summary = read(root / "run_summary.json")
            self.assertEqual(summary["assembly_status"], "incomplete")
            self.assertFalse(summary["pipeline_complete"])

    def test_checkpoint_identity_and_processing_profile_are_reused(self) -> None:
        with test_directory() as root:
            write_finalize_fixture(root)
            (root / "page_checkpoint_summary.json").write_text(json.dumps({
                "source_sha256": "a" * 64,
                "configuration_sha256": "d" * 64,
            }), encoding="utf-8")
            document = ASSEMBLY.assemble_document(root)
            self.assertEqual(document["document_id"], "a" * 64)
            self.assertEqual(document["processing_profile_sha256"], "d" * 64)

    def test_missing_exact_source_identity_fails_clearly(self) -> None:
        with test_directory() as root:
            write_finalize_fixture(root)
            (root / "source.pdf").unlink()
            with self.assertRaisesRegex(
                FileNotFoundError, "Canonical document identity requires"
            ):
                finalize(root, root)

    def test_assembly_is_deterministic(self) -> None:
        with test_directory() as root:
            write_finalize_fixture(root)
            write_native_form_fixture(root)
            first = json.dumps(ASSEMBLY.assemble_document(root), sort_keys=True)
            second = json.dumps(ASSEMBLY.assemble_document(root), sort_keys=True)
            self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
