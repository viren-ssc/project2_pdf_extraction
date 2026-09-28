"""Focused tests for the Stage 1 canonical document layer."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


FINAL = Path(__file__).parent
sys.path.insert(0, str(FINAL))
import pipeline as PIPELINE
from canonical_document import build_canonical_document


@contextmanager
def test_directory():
    root = Path("outputs/test-temp") / f"canonical-{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True)
    try:
        yield root.resolve()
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


def finalized_result(training_flags: list[str] | None = None) -> dict[str, object]:
    return {
        "page_count": 1,
        "pipeline_complete": True,
        "training_text": {"flags": training_flags or []},
        "pages": [{
            "page_number": 1,
            "routes": ["chandra_complete", "granite_chart_complete"],
            "selected_text_source": "chandra",
            "route_reason_codes": ["TEXT_QUALITY_OCR_FAILURE"],
            "merge_status": "merged",
            "quality_retry": {"attempts": 1, "improved": True},
            "chandra_routing": {
                "selected": True,
                "submit": True,
                "priority": 20,
                "reasons": ["TEXT_QUALITY_OCR_FAILURE"],
            },
            "chandra_result": {"status": "success", "output_quality": "complete"},
            "pictures": [{
                "page_picture_number": 1,
                "docling_self_ref": "#/pictures/0",
                "anchor_id": "page_001_picture_01",
                "classification": {"top_class": "bar_chart"},
                "granite_task_type": "chart",
                "granite_result": {
                    "status": "success",
                    "chart_summary": "Values increased.",
                    "metadata": {"model_id": "granite-test"},
                },
            }],
        }],
    }


class CanonicalDocumentTests(unittest.TestCase):
    def build(self, root: Path, **overrides: object) -> dict[str, object]:
        source_pdf = root / "source.pdf"
        source_pdf.write_bytes(b"%PDF-1.4\ncanonical bytes\n")
        values: dict[str, object] = {
            "source_pdf": source_pdf,
            "source_occurrence_path": "/collections/current.pdf",
            "training_text": "Final Chandra text.\n",
            "docling_document": docling_fixture(),
            "document_result": finalized_result(),
            "forms": [],
            "asset_manifest": {"assets": [{
                "relative_path": "assets/page_001_picture_01.png",
                "sha256": "b" * 64,
                "page_number": 1,
                "picture_number": 1,
                "classification": "bar_chart",
                "bounding_box": {"left": 1, "top": 2, "right": 3, "bottom": 4},
                "routed_model": "granite",
                "result_status": "success",
            }, {
                "relative_path": "assets/chandra-pages/page_001.png",
                "sha256": "c" * 64,
                "page_number": 1,
                "picture_number": None,
                "classification": "page_render",
                "routed_model": "chandra",
            }]},
            "native_widgets": [],
            "checkpoint_summary": None,
        }
        values.update(overrides)
        return build_canonical_document(**values)  # type: ignore[arg-type]

    def test_minimal_schema_exact_hash_and_unchanged_training_text(self) -> None:
        with test_directory() as root:
            canonical = self.build(root)
            expected = hashlib.sha256((root / "source.pdf").read_bytes()).hexdigest()
            self.assertEqual(canonical["schema_version"], "canonical-document-1.0")
            self.assertEqual(canonical["document_id"], expected)
            self.assertEqual(canonical["page_count"], 1)
            self.assertEqual(canonical["training_text"], "Final Chandra text.\n")
            self.assertEqual(
                canonical["source_occurrences"],
                [{"path": "/collections/current.pdf"}],
            )

    def test_checkpoint_identity_and_processing_profile_are_reused(self) -> None:
        with test_directory() as root:
            (root / "source.pdf").write_bytes(b"different bytes")
            canonical = self.build(
                root,
                checkpoint_summary={
                    "source_sha256": "a" * 64,
                    "configuration_sha256": "d" * 64,
                },
            )
            self.assertEqual(canonical["document_id"], "a" * 64)
            self.assertEqual(canonical["processing_profile_sha256"], "d" * 64)

    def test_missing_exact_source_identity_fails_clearly(self) -> None:
        with test_directory() as root:
            missing = root / "missing.pdf"
            with self.assertRaisesRegex(
                FileNotFoundError, "Canonical document identity requires"
            ):
                self.build(root, source_pdf=missing)

    def test_recursive_reading_order_table_data_and_asset_association(self) -> None:
        with test_directory() as root:
            canonical = self.build(root)
            elements = canonical["elements"]
            self.assertEqual(
                [element["label"] for element in elements],
                ["section_header", "paragraph", "table", "picture"],
            )
            self.assertEqual(elements[2]["table_id"], "table_0001")
            self.assertEqual(
                elements[3]["semantic_asset_id"], "semantic_asset_0001"
            )
            table = canonical["tables"][0]
            self.assertEqual(
                table["source"],
                {"system": "docling", "self_ref": "#/tables/0"},
            )
            self.assertEqual(table["row_count"], 2)
            self.assertEqual(table["column_count"], 2)
            self.assertEqual(table["bounding_boxes"][0]["right"], 30.0)
            cell = table["cells"][0]
            self.assertTrue(cell["is_column_header"])
            self.assertTrue(cell["is_row_section"])
            self.assertEqual(cell["column_span"], 2)
            self.assertNotIn("docling_private_field", cell)
            self.assertNotIn("data", table)
            self.assertEqual(
                table["quality"]["schema_version"], "table-quality-1.0"
            )
            self.assertEqual(table["quality"]["status"], "poor")
            self.assertIn("no_data_cells", table["quality"]["reasons"])
            self.assertEqual(
                table["training_text"],
                "Table\n\nColumns:\n"
                "Header [column 1] | Header [column 2]",
            )
            self.assertEqual(len(canonical["semantic_assets"]), 1)
            self.assertEqual(
                canonical["semantic_assets"][0]["granite_result"]["chart_summary"],
                "Values increased.",
            )

    def test_interactive_button_states_and_flattened_uncertainty(self) -> None:
        with test_directory() as root:
            forms = [{
                "page_number": 1,
                "method": "pymupdf_native_widgets",
                "status": "success",
                "field_completeness": "complete",
                "readable_text": "[x] Consent",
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
                "fields": {"field_001": {"value": "Alex"}},
            }]
            widgets = [{
                "page_number": 1,
                "field_name": "consent",
                "button_states": {"normal": ["Off", "Yes"]},
            }]
            canonical = self.build(root, forms=forms, native_widgets=widgets)
            field = canonical["forms"][0]["fields"][0]
            self.assertEqual(field["button_states"]["normal"], ["Off", "Yes"])
            self.assertEqual(field["field_type"], "checkbox")
            self.assertEqual(
                canonical["forms"][0]["training_text"],
                "Form\n\nconsent: Yes",
            )
            self.assertEqual(
                canonical["forms"][1]["completeness"], "unknown"
            )
            self.assertEqual(canonical["forms"][1]["fields"], [])
            self.assertFalse(
                canonical["forms"][1]["uncertainty"]["structure_reliable"]
            )

    def test_chandra_routing_and_deterministic_serialization(self) -> None:
        with test_directory() as root:
            canonical = self.build(root)
            page = canonical["routing"][0]
            self.assertEqual(page["selected_text_source"], "chandra")
            self.assertTrue(page["chandra"]["selected"])
            self.assertEqual(page["chandra"]["result_status"], "success")
            first = json.dumps(canonical, ensure_ascii=False, sort_keys=True)
            second = json.dumps(self.build(root), ensure_ascii=False, sort_keys=True)
            self.assertEqual(first, second)

    def test_unresolved_references_become_quality_warnings(self) -> None:
        with test_directory() as root:
            document = docling_fixture()
            document["body"]["children"].append({"$ref": "#/texts/99"})
            canonical = self.build(root, docling_document=document)
            codes = [item["code"] for item in canonical["quality"]["warnings"]]
            self.assertIn("unresolved_docling_reference", codes)


def write_finalize_fixture(output: Path) -> None:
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
        "table_count": 0,
        "picture_count": 0,
        "chart_task_count": 0,
        "photograph_task_count": 0,
        "map_task_count": 0,
        "informative_picture_task_count": 0,
        "picture_crop_failure_count": 0,
        "widget_count": 0,
        "pages": [{
            "page_number": 1,
            "routes": ["docling_native_text"],
            "selected_text_source": "docling",
            "pictures": [],
        }],
    }
    (output / "routing_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )


def write_native_form_fixture(output: Path) -> None:
    """Add one native form to a finalization fixture."""

    forms_folder = output / "forms"
    forms_folder.mkdir()
    form = {
        "page_number": 1,
        "method": "pymupdf_native_widgets",
        "status": "success",
        "field_completeness": "complete",
        "output_language": "en",
        "fields": {
            "first_name": {
                "field_name": "first_name",
                "field_label": "First Name",
                "field_type": "Text",
                "value": "John",
                "raw_value": "John",
                "field_flags": 0,
                "bbox": [10, 20, 100, 40],
            },
        },
    }
    (forms_folder / "structured_forms.json").write_text(
        json.dumps({"form_page_count": 1, "forms": [form]}),
        encoding="utf-8",
    )
    (forms_folder / "native_widgets.json").write_text(
        json.dumps([{
            "page_number": 1,
            "field_name": "first_name",
            "field_label": "First Name",
            "field_type": "Text",
            "semantic_value": "John",
            "raw_value": "John",
            "field_flags": 0,
            "bbox": [10, 20, 100, 40],
            "button_states": None,
        }]),
        encoding="utf-8",
    )


class CanonicalFinalizeIntegrationTests(unittest.TestCase):
    def test_canonical_json_contains_form_training_text_without_legacy_change(
        self,
    ) -> None:
        with test_directory() as root:
            without = root / "without-form-json"
            without.mkdir()
            write_finalize_fixture(without)
            write_native_form_fixture(without)
            PIPELINE.run_finalize(argparse.Namespace(
                output_folder=without,
                trusted_output_root=root,
            ))
            legacy_text = (without / "training_text.md").read_text(
                encoding="utf-8"
            )

            enabled = root / "with-form-json"
            enabled.mkdir()
            write_finalize_fixture(enabled)
            write_native_form_fixture(enabled)
            PIPELINE.run_finalize(argparse.Namespace(
                output_folder=enabled,
                trusted_output_root=root,
                write_canonical_json=True,
            ))
            canonical = json.loads(
                (enabled / "canonical_document.json").read_text(
                    encoding="utf-8"
                )
            )

            self.assertEqual(
                canonical["forms"][0]["training_text"],
                "Form\n\nFirst Name: John",
            )
            self.assertEqual(
                canonical["tables"][0]["quality"]["schema_version"],
                "table-quality-1.0",
            )
            self.assertEqual(
                canonical["tables"][0]["training_text"],
                "Table\n\nColumns:\n"
                "Header [column 1] | Header [column 2]",
            )
            self.assertEqual(
                legacy_text,
                (enabled / "training_text.md").read_text(encoding="utf-8"),
            )

    def test_canonical_json_is_opt_in_and_matches_training_file(self) -> None:
        with test_directory() as root:
            without = root / "without"
            without.mkdir()
            write_finalize_fixture(without)
            PIPELINE.run_finalize(argparse.Namespace(
                output_folder=without,
                trusted_output_root=root,
            ))
            self.assertFalse((without / "canonical_document.json").exists())
            legacy_text = (without / "training_text.md").read_text(encoding="utf-8")

            enabled = root / "enabled"
            enabled.mkdir()
            write_finalize_fixture(enabled)
            PIPELINE.run_finalize(argparse.Namespace(
                output_folder=enabled,
                trusted_output_root=root,
                write_canonical_json=True,
            ))
            canonical = json.loads(
                (enabled / "canonical_document.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                canonical["training_text"],
                (enabled / "training_text.md").read_text(encoding="utf-8"),
            )
            self.assertEqual(
                legacy_text,
                (enabled / "training_text.md").read_text(encoding="utf-8"),
            )

            failure_without = root / "failure-without"
            failure_without.mkdir()
            write_finalize_fixture(failure_without)
            standard_error = io.StringIO()
            with patch(
                "canonical_document.build_canonical_document",
                side_effect=RuntimeError("forced canonical failure"),
            ), patch("sys.stderr", standard_error):
                PIPELINE.run_finalize(argparse.Namespace(
                    output_folder=failure_without,
                    trusted_output_root=root,
                ))
            self.assertTrue((failure_without / "run_summary.json").is_file())
            self.assertFalse(
                (failure_without / "canonical_document.json").exists()
            )
            self.assertIn("forced canonical failure", standard_error.getvalue())

            failure_enabled = root / "failure-enabled"
            failure_enabled.mkdir()
            write_finalize_fixture(failure_enabled)
            with patch(
                "canonical_document.build_canonical_document",
                side_effect=RuntimeError("forced canonical failure"),
            ), self.assertRaisesRegex(RuntimeError, "forced canonical failure"):
                PIPELINE.run_finalize(argparse.Namespace(
                    output_folder=failure_enabled,
                    trusted_output_root=root,
                    write_canonical_json=True,
                ))
            self.assertFalse((failure_enabled / "run_summary.json").exists())
            self.assertFalse(
                (failure_enabled / "canonical_document.json").exists()
            )

            write_failure = root / "write-failure"
            write_failure.mkdir()
            write_finalize_fixture(write_failure)
            original_write_json = PIPELINE.write_json

            def fail_canonical_write(path: Path, data: object) -> None:
                if path.name == "canonical_document.json":
                    raise OSError("forced canonical write failure")
                original_write_json(path, data)

            with patch.object(
                PIPELINE, "write_json", side_effect=fail_canonical_write
            ), self.assertRaisesRegex(OSError, "forced canonical write failure"):
                PIPELINE.run_finalize(argparse.Namespace(
                    output_folder=write_failure,
                    trusted_output_root=root,
                    write_canonical_json=True,
                ))
            self.assertFalse((write_failure / "run_summary.json").exists())
            self.assertFalse(
                (write_failure / "canonical_document.json").exists()
            )


if __name__ == "__main__":
    unittest.main()
