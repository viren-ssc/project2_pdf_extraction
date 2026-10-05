"""Focused standard-library tests for downstream training-text cleanup."""

from __future__ import annotations

import importlib.util
import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path


PIPELINE_PATH = Path(__file__).with_name("pipeline.py")
SPEC = importlib.util.spec_from_file_location("final_pipeline", PIPELINE_PATH)

if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load pipeline module: {PIPELINE_PATH}")

PIPELINE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PIPELINE)
import legacy_rendering as LEGACY_RENDERING  # noqa: E402


class TrainingCleanupTests(unittest.TestCase):
    """Verify that cleanup removes mechanics but retains source meaning."""

    def test_secure_text_write_replaces_regular_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            target = Path(temporary_folder) / "result.txt"
            PIPELINE.write_text_secure(target, "first")
            PIPELINE.write_text_secure(target, "second")

            self.assertEqual(target.read_text(encoding="utf-8"), "second")
            if os.name != "nt":
                self.assertEqual(target.stat().st_mode & 0o777, 0o600)

    def test_atomic_picture_write_preserves_png_format(self) -> None:
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is not installed")

        with tempfile.TemporaryDirectory() as temporary_folder:
            target = Path(temporary_folder) / "picture.png"
            image = Image.new("RGB", (2, 2), "white")
            PIPELINE.replace_output_file(target, image.save)

            with Image.open(target) as saved:
                self.assertEqual(saved.format, "PNG")

    @unittest.skipIf(os.name == "nt", "Reliable symlink tests require POSIX")
    def test_validate_output_tree_rejects_symlinked_entry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder) / "run"
            root.mkdir()
            outside = Path(temporary_folder) / "outside.txt"
            outside.write_text("outside", encoding="utf-8")
            (root / "result.txt").symlink_to(outside)

            with self.assertRaises(ValueError):
                PIPELINE.validate_output_tree(root, Path(temporary_folder))

    @unittest.skipIf(os.name == "nt", "Path aliases require POSIX symlinks")
    def test_validate_output_tree_accepts_trusted_root_alias(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            physical_root = Path(temporary_folder) / "physical"
            physical_root.mkdir()
            alias_parent = Path(temporary_folder) / "alias-parent"
            alias_parent.symlink_to(physical_root.parent, target_is_directory=True)
            alias_root = alias_parent / "physical"
            run = physical_root / "run"
            run.mkdir()

            self.assertEqual(
                PIPELINE.validate_output_tree(run, alias_root),
                run.resolve(),
            )

    def test_simplifies_forms_and_discards_push_buttons(self) -> None:
        form = {
            "page_number": 1,
            "method": "pymupdf_native_widgets",
            "output_language": "en",
            "fields": {
                "name": {
                    "field_label": "Name",
                    "field_type": "Text",
                    "value": "Ada",
                },
                "approved": {
                    "field_label": "Approved",
                    "field_type": "CheckBox",
                    "value": True,
                },
                "submit": {
                    "field_label": "Submit",
                    "field_type": "Button",
                    "value": "",
                },
            },
        }
        semantic_form, _ = PIPELINE.training_form_text(form)

        cleaned, metadata = PIPELINE.build_training_markdown(
            f"Introduction\n\n{semantic_form}\n\nConclusion",
            [form],
        )

        self.assertIn("Name: Ada", cleaned)
        self.assertIn("[x] Approved", cleaned)
        self.assertNotIn("Submit", cleaned)
        self.assertNotIn("Structured form data", cleaned)
        self.assertNotIn("pymupdf_native_widgets", cleaned)
        self.assertNotIn("```json", cleaned)
        self.assertEqual(metadata["action_buttons_discarded"], 1)
        self.assertEqual(metadata["form_blocks_simplified"], 1)

    def test_redacts_passwords_and_retains_meaningful_buttons(self) -> None:
        form = {
            "page_number": 1,
            "method": "pymupdf_native_widgets",
            "output_language": "en",
            "fields": {
                "password": {
                    "field_label": "Password",
                    "field_type": "Text",
                    "field_flags": PIPELINE.PDF_FIELD_IS_PASSWORD,
                    "value": "secret-value",
                },
                "accessibility": {
                    "field_label": "Accessibility information",
                    "field_type": "Button",
                    "field_name": "submit",
                    "value": "",
                },
                "reset": {
                    "field_label": "Reset",
                    "field_type": "Button",
                    "value": "",
                },
            },
        }

        text, discarded_buttons = PIPELINE.training_form_text(form)

        self.assertIn("Password: [Redacted password field]", text)
        self.assertNotIn("secret-value", text)
        self.assertIn("Accessibility information", text)
        self.assertNotIn("Reset", text)
        self.assertEqual(discarded_buttons, 1)

    def test_discards_french_mechanical_buttons(self) -> None:
        form = {
            "method": "pymupdf_native_widgets",
            "output_language": "fr",
            "fields": {
                "print": {
                    "field_label": "Imprimer",
                    "field_type": "Button",
                    "value": "",
                },
                "cancel": {
                    "field_label": "Annuler",
                    "field_type": "Button",
                    "value": "",
                },
                "clear": {
                    "field_label": "Effacer",
                    "field_type": "Button",
                    "value": "",
                },
                "close": {
                    "field_label": "Fermer",
                    "field_type": "Button",
                    "value": "",
                },
                "back": {
                    "field_label": "Retour",
                    "field_type": "Button",
                    "value": "",
                },
            },
        }

        text, discarded_buttons = PIPELINE.training_form_text(form)

        self.assertEqual(text, "")
        self.assertEqual(discarded_buttons, 5)

    def test_docling_form_source_is_not_duplicated(self) -> None:
        source = "# Application\n\nName: Ada\n"
        docling_form = {
            "page_number": 1,
            "method": "docling_generic_form_parser",
            "output_language": "en",
            "fields": {
                "name": {
                    "field_label": "Name",
                    "field_type": "Text",
                    "value": "Ada",
                },
            },
        }

        native_form = {
            "page_number": 1,
            "method": "pymupdf_native_widgets",
            "output_language": "en",
            "fields": {
                "approved": {
                    "field_label": "Approved",
                    "field_type": "CheckBox",
                    "value": True,
                },
            },
        }
        selected = PIPELINE.training_native_widget_forms(
            [docling_form, native_form]
        )
        native_text, _ = PIPELINE.training_form_text(selected[0])
        cleaned, _ = PIPELINE.build_training_markdown(
            f"{source}\n{native_text}",
            selected,
        )

        self.assertEqual(cleaned.count("Name: Ada"), 1)
        self.assertNotIn("Possible flattened form", cleaned)
        self.assertEqual(len(selected), 1)
        self.assertIn("[x] Approved", cleaned)

    def test_backfills_password_flag_from_legacy_widget_output(self) -> None:
        forms = [{
            "page_number": 1,
            "method": "pymupdf_native_widgets",
            "output_language": "en",
            "fields": {
                "password": {
                    "field_name": "password",
                    "field_label": "Password",
                    "field_type": "Text",
                    "value": "secret-value",
                },
            },
        }]
        widgets = [{
            "page_number": 1,
            "field_name": "password",
            "field_flags": PIPELINE.PDF_FIELD_IS_PASSWORD,
        }]

        PIPELINE.backfill_legacy_widget_flags(forms, widgets)
        text, _ = PIPELINE.training_form_text(forms[0])

        self.assertNotIn("secret-value", text)
        self.assertIn("[Redacted password field]", text)

    def test_backfills_unnamed_legacy_password_widget(self) -> None:
        forms = [{
            "page_number": 1,
            "method": "pymupdf_native_widgets",
            "output_language": "en",
            "fields": {
                "unnamed_widget_1": {
                    "field_name": "unnamed_widget_1",
                    "field_label": "Password",
                    "field_type": "Text",
                    "bbox": [10.0, 20.0, 30.0, 40.0],
                    "value": "secret-value",
                },
            },
        }]
        widgets = [{
            "page_number": 1,
            "field_name": "",
            "field_flags": PIPELINE.PDF_FIELD_IS_PASSWORD,
            "bbox": [10.0, 20.0, 30.0, 40.0],
        }]

        PIPELINE.backfill_legacy_widget_flags(forms, widgets)
        text, _ = PIPELINE.training_form_text(forms[0])

        self.assertNotIn("secret-value", text)
        self.assertIn("[Redacted password field]", text)

    def test_skips_form_with_only_mechanical_buttons(self) -> None:
        form = {
            "method": "pymupdf_native_widgets",
            "output_language": "en",
            "fields": {
                "submit": {
                    "field_label": "Submit",
                    "field_type": "Button",
                    "value": "",
                },
            },
        }

        self.assertEqual(PIPELINE.training_native_widget_forms([form]), [])

        with tempfile.TemporaryDirectory() as temporary_folder:
            rendered, metadata = PIPELINE.place_form_results_in_document(
                "Document text\n",
                [form],
                {"pages": [{"page_number": 1}]},
                Path(temporary_folder),
                block_builder=lambda item: PIPELINE.training_form_text(item)[0],
            )

        self.assertEqual(rendered, "Document text\n")
        self.assertEqual(metadata["forms_available"], 0)
        self.assertEqual(metadata["forms_inserted_inline"], 0)

        all_native_forms = [form]
        discarded_buttons = sum(
            PIPELINE.training_form_text(item)[1]
            for item in all_native_forms
        )
        docling_forms = sum(
            item.get("method") != "pymupdf_native_widgets"
            for item in all_native_forms
        )
        self.assertEqual(discarded_buttons, 1)
        self.assertEqual(docling_forms, 0)

    def test_training_size_limit_checks_input_boundary(self) -> None:
        original_limit = LEGACY_RENDERING.MAX_TRAINING_TEXT_CHARACTERS
        LEGACY_RENDERING.MAX_TRAINING_TEXT_CHARACTERS = 10

        try:
            accepted, _ = PIPELINE.build_training_markdown("123456789")
            self.assertEqual(accepted, "123456789\n")

            with self.assertRaises(ValueError):
                PIPELINE.build_training_markdown("12345678901")
        finally:
            LEGACY_RENDERING.MAX_TRAINING_TEXT_CHARACTERS = original_limit

    def test_cumulative_form_size_limit(self) -> None:
        form = {
            "method": "pymupdf_native_widgets",
            "output_language": "en",
            "fields": {
                "name": {
                    "field_label": "Name",
                    "field_type": "Text",
                    "value": "Ada",
                },
            },
        }
        original_limit = LEGACY_RENDERING.MAX_TRAINING_TEXT_CHARACTERS
        form_text, _ = PIPELINE.training_form_text(form)
        LEGACY_RENDERING.MAX_TRAINING_TEXT_CHARACTERS = len(form_text) + 6

        try:
            blocks = PIPELINE.cache_training_form_blocks([form], 4)
            self.assertEqual(blocks[id(form)], form_text)

            with self.assertRaises(ValueError):
                PIPELINE.cache_training_form_blocks([form], 5)
        finally:
            LEGACY_RENDERING.MAX_TRAINING_TEXT_CHARACTERS = original_limit

    def test_picture_classification_routes_photos_and_excludes_logos(self) -> None:
        class Picture:
            def __init__(self, class_name: str) -> None:
                self.annotations = [{
                    "predicted_classes": [{
                        "class_name": class_name,
                        "confidence": 0.99,
                    }],
                }]

        photograph = PIPELINE.picture_classification(Picture("photograph"))
        map_picture = PIPELINE.picture_classification(Picture("map"))
        geographical_map = PIPELINE.picture_classification(
            Picture("geographical_map")
        )
        topographical_map = PIPELINE.picture_classification(
            Picture("topographical_map")
        )
        logo = PIPELINE.picture_classification(Picture("logo"))
        chart = PIPELINE.picture_classification(Picture("bar_chart"))
        flow_chart = PIPELINE.picture_classification(Picture("flow_chart"))

        self.assertEqual(photograph["granite_task_type"], "photograph")
        self.assertTrue(photograph["is_photograph"])
        self.assertEqual(map_picture["granite_task_type"], "map")
        self.assertTrue(map_picture["is_map"])
        self.assertEqual(geographical_map["granite_task_type"], "map")
        self.assertTrue(geographical_map["is_map"])
        self.assertEqual(topographical_map["granite_task_type"], "map")
        self.assertTrue(topographical_map["is_map"])
        self.assertTrue(logo["is_excluded"])
        self.assertIsNone(logo["granite_task_type"])
        self.assertEqual(chart["granite_task_type"], "chart")
        self.assertEqual(flow_chart["granite_task_type"], "chart")

    def test_photograph_summary_is_retained_in_training_text(self) -> None:
        page = {"page_number": 2, "detected_language": {"language": "en"}}
        picture = {
            "page_picture_number": 1,
            "classification": {"top_class": "photograph"},
            "granite_result": {
                "status": "success",
                "task_type": "photograph",
                "output_language": "en",
                "picture_summary": "A scientist examines a water sample.",
            },
        }
        block = PIPELINE.inline_photograph_markdown(page, picture)

        self.assertIsNotNone(block)
        cleaned, _ = PIPELINE.build_training_markdown(str(block))
        self.assertIn("Photograph summary", cleaned)
        self.assertIn("A scientist examines a water sample.", cleaned)

    def test_map_summary_is_retained_in_training_text(self) -> None:
        page = {"page_number": 2, "detected_language": {"language": "en"}}
        picture = {
            "page_picture_number": 1,
            "classification": {"top_class": "map"},
            "granite_result": {
                "status": "success",
                "task_type": "map",
                "output_language": "en",
                "picture_summary": (
                    "The map shows protected areas along the Ottawa River."
                ),
            },
        }

        block = PIPELINE.inline_photograph_markdown(page, picture)

        self.assertIsNotNone(block)
        cleaned, _ = PIPELINE.build_training_markdown(str(block))
        self.assertIn("Map summary", cleaned)
        self.assertIn("protected areas along the Ottawa River", cleaned)
        self.assertNotIn("extracted-picture", cleaned)

    def test_manifest_map_rejects_legacy_photograph_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            output = Path(temporary_folder)
            granite_folder = output / "charts" / "page_001_map_01"
            granite_folder.mkdir(parents=True)
            (granite_folder / "picture_summary.txt").write_text(
                "A legacy photograph description.", encoding="utf-8"
            )
            (granite_folder / "granite_metadata.json").write_text(
                json.dumps({
                    "schema_version": "picture-result-2.0",
                    "status": "success",
                    "task_type": "photograph",
                    "output_language": "en",
                    "prompt_versions": ["granite-photograph-2"],
                }),
                encoding="utf-8",
            )
            page = {
                "page_number": 1,
                "detected_language": {"language": "en"},
                "routes": ["granite_map_pending"],
                "pictures": [{
                    "global_picture_number": 1,
                    "page_picture_number": 1,
                    "classification": {"top_class": "map"},
                    "granite_task_type": "map",
                    "granite_output_folder": str(granite_folder),
                }],
            }
            metadata = json.loads(
                (granite_folder / "granite_metadata.json").read_text(
                    encoding="utf-8"
                )
            )

            self.assertFalse(
                PIPELINE.granite_result_is_compatible(metadata, "map")
            )
            page["pictures"][0]["granite_result"] = {
                "status": "missing",
                "task_type": "map",
                "picture_summary": None,
            }
            rendered, placement = PIPELINE.place_chart_results_in_document(
                "<!-- image -->", {"pages": [page]}, output, "en"
            )

            self.assertEqual(rendered.strip(), "<!-- image -->")
            self.assertEqual(placement["maps_available"], 0)
            self.assertNotIn("legacy photograph", rendered.casefold())

    def test_photograph_replaces_placeholder_without_chart_count(self) -> None:
        page = {
            "page_number": 1,
            "detected_language": {"language": "en"},
            "pictures": [{
                "global_picture_number": 1,
                "page_picture_number": 1,
                "anchor_id": "page_001_picture_01",
                "anchor_status": "exact",
                "classification": {"top_class": "photograph"},
                "granite_result": {
                    "status": "success",
                    "task_type": "photograph",
                    "output_language": "en",
                    "picture_summary": "A research vessel is visible at sea.",
                },
            }],
        }

        rendered, metadata = PIPELINE.place_chart_results_in_document(
            (
                "<!-- page-boundary:start:1 -->\nBefore\n\n"
                "<!-- picture-anchor:page_001_picture_01 -->\n\nAfter\n"
                "<!-- page-boundary:end:1 -->"
            ),
            {"pages": [page]},
            Path("."),
            "en",
        )

        self.assertIn("A research vessel is visible at sea.", rendered)
        self.assertNotIn("<!-- image -->", rendered)
        self.assertEqual(metadata["photographs_inserted_inline"], 1)
        self.assertEqual(metadata["charts_inserted_inline"], 0)

    def test_page_picture_anchors_are_created_only_for_verified_order(self) -> None:
        pictures = [
            {"anchor_id": "page_001_picture_01", "reading_order_index": 4},
            {"anchor_id": "page_001_picture_02", "reading_order_index": 9},
        ]
        markdown, metadata = PIPELINE.anchor_page_picture_markdown(
            "Before\n<!-- image -->\nMiddle\n<!-- image -->\nAfter",
            pictures,
        )

        self.assertEqual(metadata["status"], "exact")
        self.assertIn("picture-anchor:page_001_picture_01", markdown)
        self.assertIn("picture-anchor:page_001_picture_02", markdown)
        self.assertNotIn("<!-- image -->", markdown)

    def test_docling_picture_collection_is_reordered_for_markdown(self) -> None:
        class Item:
            def __init__(self, reference: str) -> None:
                self.self_ref = reference

        first = Item("#/pictures/0")
        second = Item("#/pictures/1")
        text = Item("#/texts/0")

        class Document:
            pictures = [second, first]

            @staticmethod
            def iterate_items():
                return iter([(text, 0), (first, 0), (second, 0)])

        ordered = PIPELINE.docling_pictures_in_reading_order(Document())

        self.assertEqual([item for item, _, _ in ordered], [first, second])
        self.assertEqual([index for _, index, _ in ordered], [1, 2])
        self.assertTrue(all(verified for _, _, verified in ordered))

    def test_placeholder_mismatch_uses_page_fallback_without_guessing(self) -> None:
        pictures = [
            {"anchor_id": "page_001_picture_01", "reading_order_index": 4},
            {"anchor_id": "page_001_picture_02", "reading_order_index": 9},
        ]
        markdown, metadata = PIPELINE.anchor_page_picture_markdown(
            "Before\n<!-- image -->\nAfter",
            pictures,
        )

        self.assertEqual(metadata["status"], "page_fallback")
        self.assertEqual(
            metadata["reason"], "page_placeholder_count_mismatch"
        )
        self.assertNotIn("picture-anchor:", markdown)
        self.assertTrue(all(
            picture["anchor_status"] == "page_fallback"
            for picture in pictures
        ))

    def test_unanchored_summary_falls_back_inside_its_page(self) -> None:
        page = {
            "page_number": 2,
            "detected_language": {"language": "en"},
            "pictures": [{
                "page_picture_number": 1,
                "anchor_id": "page_002_picture_01",
                "anchor_status": "page_fallback",
                "anchor_fallback_reason": "page_placeholder_count_mismatch",
                "classification": {"top_class": "map"},
                "granite_result": {
                    "status": "success",
                    "task_type": "map",
                    "output_language": "en",
                    "picture_summary": "A map of the protected shoreline.",
                },
            }],
        }
        markdown = (
            "<!-- page-boundary:start:1 -->\nFirst page\n"
            "<!-- page-boundary:end:1 -->\n"
            "<!-- page-boundary:start:2 -->\nSecond page\n"
            "<!-- page-boundary:end:2 -->\n"
            "<!-- page-boundary:start:3 -->\nThird page\n"
            "<!-- page-boundary:end:3 -->"
        )

        rendered, metadata = PIPELINE.place_chart_results_in_document(
            markdown, {"pages": [page]}, Path("."), "en"
        )

        page_two_start = rendered.index("<!-- page-boundary:start:2 -->")
        summary_index = rendered.index("A map of the protected shoreline.")
        page_two_end = rendered.index("<!-- page-boundary:end:2 -->")
        self.assertLess(page_two_start, summary_index)
        self.assertLess(summary_index, page_two_end)
        self.assertEqual(metadata["maps_appended_as_fallback"], 1)
        self.assertEqual(metadata["document_fallbacks_inserted"], 0)

    def test_picture_summaries_follow_identity_not_manifest_order(self) -> None:
        page = {
            "page_number": 1,
            "detected_language": {"language": "en"},
            "pictures": [
                {
                    "page_picture_number": 1,
                    "anchor_id": "page_001_picture_01",
                    "anchor_status": "exact",
                    "classification": {"top_class": "photograph"},
                    "granite_result": {
                        "status": "success",
                        "task_type": "photograph",
                        "output_language": "en",
                        "picture_summary": "Photograph summary one.",
                    },
                },
                {
                    "page_picture_number": 2,
                    "anchor_id": "page_001_picture_02",
                    "anchor_status": "exact",
                    "classification": {"top_class": "map"},
                    "granite_result": {
                        "status": "success",
                        "task_type": "map",
                        "output_language": "en",
                        "picture_summary": "Map summary two.",
                    },
                },
            ],
        }
        markdown = (
            "Map context\n<!-- picture-anchor:page_001_picture_02 -->\n"
            "Photograph context\n<!-- picture-anchor:page_001_picture_01 -->"
        )

        rendered, metadata = PIPELINE.place_chart_results_in_document(
            markdown, {"pages": [page]}, Path("."), "en"
        )

        self.assertLess(
            rendered.index("Map summary two."),
            rendered.index("Photograph context"),
        )
        self.assertGreater(
            rendered.index("Photograph summary one."),
            rendered.index("Photograph context"),
        )
        self.assertEqual(metadata["photographs_inserted_inline"], 1)
        self.assertEqual(metadata["maps_inserted_inline"], 1)
        training_markdown, _ = PIPELINE.build_training_markdown(rendered)
        self.assertIn("Map summary two.", training_markdown)
        self.assertIn("Photograph summary one.", training_markdown)
        self.assertNotIn("picture-anchor:", training_markdown)

    def test_finalize_writes_all_required_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            output = Path(temporary_folder)
            (output / "document.md").write_text(
                "# Test document\n\nUseful source text.\n",
                encoding="utf-8",
            )
            (output / "source.pdf").write_bytes(b"%PDF-1.4\n")
            manifest = {
                "pipeline_version": PIPELINE.PIPELINE_VERSION,
                "source_pdf": "/public/test.pdf",
                "output_folder": str(output),
                "document_language": {"language": "en"},
                "document_is_scanned_candidate": False,
                "inspection_runtime_seconds": 0.1,
                "docling_runtime_seconds": 0.2,
                "page_count": 1,
                "table_count": 0,
                "picture_count": 0,
                "chart_task_count": 0,
                "photograph_task_count": 0,
                "informative_picture_task_count": 0,
                "picture_crop_failure_count": 0,
                "widget_count": 0,
                "pages": [{
                    "page_number": 1,
                    "routes": ["docling_native_text"],
                    "pictures": [],
                }],
            }
            (output / "routing_manifest.json").write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )

            PIPELINE.run_finalize(argparse.Namespace(
                output_folder=output,
                trusted_output_root=output.parent,
            ))

            required = {
                "document_with_html_tables.md",
                "document_with_inline_charts.md",
                "document_with_inline_forms.md",
                "document_result.json",
                "training_text.md",
                "combined_result.md",
                "run_summary.json",
            }
            self.assertTrue(
                all((output / filename).is_file() for filename in required)
            )
            result = json.loads(
                (output / "document_result.json").read_text(encoding="utf-8")
            )
            summary = json.loads(
                (output / "run_summary.json").read_text(encoding="utf-8")
            )
            self.assertTrue(result["pipeline_complete"])
            self.assertTrue(summary["pipeline_complete"])
            self.assertNotIn("source_pdf_copy", summary)
            self.assertIn(
                "Useful source text.",
                (output / "training_text.md").read_text(encoding="utf-8"),
            )

    def test_finalize_keeps_partial_chandra_merge_complete(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            output = Path(temporary_folder)
            chandra_folder = output / "chandra" / "page_001"
            chandra_folder.mkdir(parents=True)
            (output / "document.md").write_text(
                "Original Docling text.\n", encoding="utf-8"
            )
            (output / "source.pdf").write_bytes(b"%PDF-1.4\n")
            (output / "document_pages.md").write_text(
                "<!-- page-boundary:start:1 -->\n"
                "Original Docling text.\n"
                "<!-- page-boundary:end:1 -->\n",
                encoding="utf-8",
            )
            (chandra_folder / "result.json").write_text(
                json.dumps({
                    "status": "success",
                    "parsed_markdown": "Readable Chandra text.",
                    "layout_blocks": [],
                }),
                encoding="utf-8",
            )
            manifest = {
                "pipeline_version": PIPELINE.PIPELINE_VERSION,
                "source_pdf": "/public/partial-merge.pdf",
                "output_folder": str(output),
                "document_language": {"language": "en"},
                "document_is_scanned_candidate": True,
                "inspection_runtime_seconds": 0.0,
                "docling_runtime_seconds": 0.0,
                "page_count": 1,
                "table_count": 0,
                "picture_count": 1,
                "chart_task_count": 0,
                "photograph_task_count": 0,
                "map_task_count": 0,
                "informative_picture_task_count": 0,
                "picture_crop_failure_count": 0,
                "widget_count": 0,
                "chandra_task_count": 1,
                "pages": [{
                    "page_number": 1,
                    "routes": ["chandra_pending"],
                    "tables": [],
                    "pictures": [{
                        "global_picture_number": 1,
                        "classification": {"is_excluded": True},
                        "bounding_box": None,
                        "image_file": "excluded.png",
                    }],
                }],
            }
            (output / "routing_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            PIPELINE.run_finalize(argparse.Namespace(
                output_folder=output,
                trusted_output_root=output.parent,
            ))

            result = json.loads(
                (output / "document_result.json").read_text(encoding="utf-8")
            )
            summary = json.loads(
                (output / "run_summary.json").read_text(encoding="utf-8")
            )
            page = result["pages"][0]
            self.assertTrue(result["pipeline_complete"])
            self.assertTrue(summary["pipeline_complete"])
            self.assertEqual(summary["chandra_merge_partial_pages"], 1)
            self.assertEqual(page["merge_status"], "merge_partial")
            self.assertIn("chandra_merge_partial", page["routes"])
            self.assertIn(
                "authoritative_block_missing_bbox",
                page["block_reconciliation"]["partial_reasons"],
            )

    def test_finalize_aggregates_mixed_picture_outcomes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            output = Path(temporary_folder)
            (output / "document.md").write_text(
                "<!-- image -->\n<!-- image -->\n<!-- image -->\n",
                encoding="utf-8",
            )
            pictures = []

            for number, status in enumerate(
                ("success", "success", "failed"), start=1
            ):
                folder = output / "charts" / f"chart_{number}"
                folder.mkdir(parents=True)
                (folder / "granite_metadata.json").write_text(
                    json.dumps({
                        "schema_version": "picture-result-2.0",
                        "status": status,
                        "task_type": "chart",
                        "output_language": "en",
                        "error": "inference failed" if status == "failed" else None,
                    }),
                    encoding="utf-8",
                )

                if number == 1:
                    (folder / "chart_data.csv").write_text(
                        "label,value\nA,1\n", encoding="utf-8"
                    )
                    (folder / "chart_summary.txt").write_text(
                        "A has value 1.\n", encoding="utf-8"
                    )

                pictures.append({
                    "global_picture_number": number,
                    "page_picture_number": number,
                    "classification": {"top_class": "bar_chart"},
                    "granite_task_type": "chart",
                    "granite_output_folder": str(folder),
                })

            manifest = {
                "pipeline_version": PIPELINE.PIPELINE_VERSION,
                "source_pdf": "/public/mixed.pdf",
                "source_pdf_copy": "source.pdf",
                "output_folder": str(output),
                "document_language": {"language": "en"},
                "document_is_scanned_candidate": False,
                "inspection_runtime_seconds": 0.0,
                "docling_runtime_seconds": 0.0,
                "page_count": 1,
                "table_count": 0,
                "picture_count": 3,
                "chart_task_count": 3,
                "photograph_task_count": 0,
                "informative_picture_task_count": 3,
                "picture_crop_failure_count": 0,
                "widget_count": 0,
                "pages": [{
                    "page_number": 1,
                    "routes": ["docling_native_text", "granite_chart_pending"],
                    "pictures": pictures,
                }],
            }
            (output / "routing_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            (output / "source.pdf").write_bytes(b"%PDF-1.4\n")

            PIPELINE.run_finalize(argparse.Namespace(
                output_folder=output,
                trusted_output_root=output.parent,
            ))

            result = json.loads(
                (output / "document_result.json").read_text(encoding="utf-8")
            )
            outcomes = [
                picture["granite_result"]["status"]
                for picture in result["pages"][0]["pictures"]
            ]
            self.assertEqual(outcomes, ["success", "missing", "failed"])
            self.assertIn("granite_chart_failed", result["pages"][0]["routes"])
            self.assertNotIn("granite_chart_complete", result["pages"][0]["routes"])
            self.assertEqual(result["completed_chart_count"], 1)
            self.assertEqual(result["completed_photograph_count"], 0)
            self.assertFalse(result["pipeline_complete"])
            summary = json.loads(
                (output / "run_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["source_pdf_copy"], "source.pdf")
            rendered = (output / "combined_result.md").read_text(
                encoding="utf-8"
            )
            self.assertEqual(rendered.count("<!-- image -->"), 2)

    def test_picture_placeholders_preserve_unknown_and_legacy_content(
        self,
    ) -> None:
        document_result = {
            "pages": [{
                "page_number": 1,
                "pictures": [
                    {
                        "global_picture_number": 1,
                        "page_picture_number": 1,
                        "anchor_id": "page_001_picture_01",
                        "anchor_status": "exact",
                        "classification": {
                            "top_class": "logo",
                            "is_excluded": True,
                        },
                    },
                    {
                        "global_picture_number": 2,
                        "page_picture_number": 2,
                        "anchor_id": "page_001_picture_02",
                        "anchor_status": "exact",
                        "classification": {"top_class": "map"},
                    },
                    {
                        "global_picture_number": 3,
                        "page_picture_number": 3,
                        "anchor_id": "page_001_picture_03",
                        "anchor_status": "exact",
                        "classification": {
                            "top_class": "bar_chart",
                            "is_chart": True,
                        },
                    },
                ],
            }],
        }
        markdown = "\n".join([
            "<!-- picture-anchor:page_001_picture_01 -->",
            "<!-- picture-anchor:page_001_picture_02 -->",
            "<!-- picture-anchor:page_001_picture_03 -->",
        ])

        rendered, metadata = PIPELINE.place_chart_results_in_document(
            markdown,
            document_result,
            Path("."),
            "en",
        )

        self.assertEqual(rendered.count("<!-- image -->"), 2)
        self.assertEqual(metadata["ignored_picture_placeholders_removed"], 1)
        self.assertEqual(
            metadata["unsupported_picture_placeholders_preserved"], 0
        )
        self.assertEqual(
            metadata["informative_picture_placeholders_preserved"], 2
        )

    def test_excluded_picture_labels_are_removed_only_when_standalone(self) -> None:
        document_result = {
            "pages": [{
                "pictures": [
                    {"classification": {"top_class": "logo"}},
                    {"classification": {"top_class": "icon"}},
                ],
            }],
        }
        markdown = "Logo\n\nCanada Logo project\n\nIcon\n\nIconography\n"

        rendered, removed_count = PIPELINE.remove_excluded_picture_labels(
            markdown,
            document_result,
        )

        self.assertEqual(removed_count, 2)
        self.assertNotIn("\nLogo\n", f"\n{rendered}\n")
        self.assertNotIn("\nIcon\n", f"\n{rendered}\n")
        self.assertIn("Canada Logo project", rendered)
        self.assertIn("Iconography", rendered)

    def test_granite_task_rejects_cross_run_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder)
            run = root / "run"
            (run / "assets").mkdir(parents=True)
            (run / "charts").mkdir()
            outside_image = root / "outside.png"
            outside_image.write_bytes(b"image")
            task = {
                "schema_version": PIPELINE.PICTURE_TASK_SCHEMA_VERSION,
                "task_type": "photograph",
                "source_run_folder": str(run),
                "page_number": 1,
                "picture_number": 1,
                "classification": "photograph",
                "image": str(outside_image),
                "output_folder": str(run / "charts" / "photo"),
                "expected_output_language": "unknown",
                "language_detection": {"language": "unknown"},
            }

            with self.assertRaises(ValueError):
                PIPELINE.validate_granite_task(task)

    def test_task_failure_does_not_stop_later_picture(self) -> None:
        tasks = [{"picture_number": 1}, {"picture_number": 2}]

        def process(task: dict[str, int]) -> str:
            if task["picture_number"] == 1:
                raise ValueError("corrupt picture")

            return "success"

        results = list(PIPELINE.isolated_task_results(tasks, process))

        self.assertIsInstance(results[0][2], ValueError)
        self.assertEqual(results[1][1], "success")
        self.assertIsNone(results[1][2])

    def test_missing_picture_is_validated_then_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            run = Path(temporary_folder) / "run"
            (run / "assets").mkdir(parents=True)
            (run / "charts").mkdir()
            missing = run / "assets" / "missing.png"
            task = {
                "schema_version": PIPELINE.PICTURE_TASK_SCHEMA_VERSION,
                "task_type": "photograph",
                "source_run_folder": str(run),
                "page_number": 1,
                "picture_number": 1,
                "classification": "photograph",
                "image": str(missing),
                "output_folder": str(run / "charts" / "photo"),
                "expected_output_language": "unknown",
                "language_detection": {"language": "unknown"},
            }
            validated = PIPELINE.validate_granite_task(task, {run.resolve()})
            results = list(
                PIPELINE.isolated_task_results(
                    [validated],
                    lambda item: PIPELINE.require_files(Path(item["image"])),
                )
            )

            self.assertIsInstance(results[0][2], FileNotFoundError)

    def test_generated_picture_task_matches_gpu_schema(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            run = Path(temporary_folder) / "run"
            (run / "assets").mkdir(parents=True)
            (run / "charts").mkdir()
            image = run / "assets" / "picture.png"
            image.write_bytes(b"image")
            generated_task = {
                "schema_version": PIPELINE.PICTURE_TASK_SCHEMA_VERSION,
                "task_type": "photograph",
                "source_run_folder": str(run),
                "page_number": 2,
                "picture_number": 1,
                "classification": "photograph",
                "classification_confidence": 0.91,
                "image": str(image),
                "output_folder": str(run / "charts" / "photo"),
                "expected_output_language": "fr",
                "language_detection": {
                    "language": "fr",
                    "source": "page_text",
                },
            }

            validated = PIPELINE.validate_granite_task(
                generated_task, {run.resolve()}
            )

            self.assertEqual(validated["expected_output_language"], "fr")
            self.assertIsInstance(validated["language_detection"], dict)

    def test_legacy_chart_task_receives_safe_defaults(self) -> None:
        run = Path("run").resolve()
        legacy = {"page_number": 1}

        normalized = PIPELINE.normalize_legacy_granite_task(legacy, run)

        self.assertEqual(normalized["task_type"], "chart")
        self.assertEqual(normalized["source_run_folder"], str(run))
        self.assertEqual(normalized["expected_output_language"], "unknown")

    def test_unavailable_informative_crop_is_a_failure(self) -> None:
        picture = {
            "image_file": None,
            "image_error": "picture_crop_unavailable",
            "classification": {"granite_task_type": "photograph"},
        }

        self.assertTrue(PIPELINE.informative_picture_crop_failed(picture))

    def test_suppressed_informative_crop_is_not_a_failure(self) -> None:
        picture = {
            "image_file": "assets/page_017_picture_08.png",
            "classification": {"granite_task_type": "chart"},
            "granite_candidate": True,
            "granite_eligible": False,
            "granite_suppression_reasons": [
                "GRANITE_SUPPRESSED_CHANDRA_PAGE"
            ],
        }

        self.assertFalse(PIPELINE.informative_picture_crop_failed(picture))

    def test_removes_unresolved_images_but_preserves_html_tables(self) -> None:
        markdown = """# Report

<!-- image -->

<table>
<tr><th>Year</th><th>Value</th></tr>
<tr><td>2025</td><td>12</td></tr>
</table>

**Extracted chart data:**

```csv
year,value
2025,12
```

<!-- extracted-chart:page_001_picture_01 -->
Chart summary text.
<!-- /extracted-chart:page_001_picture_01 -->

<!-- source-authored comment -->
"""

        cleaned, metadata = PIPELINE.build_training_markdown(markdown, [])

        self.assertNotIn("<!-- image -->", cleaned)
        self.assertNotIn("extracted-chart", cleaned)
        self.assertIn("<table>", cleaned)
        self.assertIn("<td>2025</td><td>12</td>", cleaned)
        self.assertIn("year,value", cleaned)
        self.assertIn("Chart summary text.", cleaned)
        self.assertIn("<!-- source-authored comment -->", cleaned)
        self.assertEqual(
            metadata["unresolved_image_placeholders_discarded"],
            1,
        )
        self.assertTrue(metadata["html_tables_preserved"])


if __name__ == "__main__":
    unittest.main()
