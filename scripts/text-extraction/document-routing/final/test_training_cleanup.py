"""Focused standard-library tests for downstream training-text cleanup."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


PIPELINE_PATH = Path(__file__).with_name("pipeline.py")
SPEC = importlib.util.spec_from_file_location("final_pipeline", PIPELINE_PATH)

if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load pipeline module: {PIPELINE_PATH}")

PIPELINE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PIPELINE)


class TrainingCleanupTests(unittest.TestCase):
    """Verify that cleanup removes mechanics but retains source meaning."""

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
        original_limit = PIPELINE.MAX_TRAINING_TEXT_CHARACTERS
        PIPELINE.MAX_TRAINING_TEXT_CHARACTERS = 10

        try:
            accepted, _ = PIPELINE.build_training_markdown("123456789")
            self.assertEqual(accepted, "123456789\n")

            with self.assertRaises(ValueError):
                PIPELINE.build_training_markdown("12345678901")
        finally:
            PIPELINE.MAX_TRAINING_TEXT_CHARACTERS = original_limit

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
        original_limit = PIPELINE.MAX_TRAINING_TEXT_CHARACTERS
        form_text, _ = PIPELINE.training_form_text(form)
        PIPELINE.MAX_TRAINING_TEXT_CHARACTERS = len(form_text) + 6

        try:
            blocks = PIPELINE.cache_training_form_blocks([form], 4)
            self.assertEqual(blocks[id(form)], form_text)

            with self.assertRaises(ValueError):
                PIPELINE.cache_training_form_blocks([form], 5)
        finally:
            PIPELINE.MAX_TRAINING_TEXT_CHARACTERS = original_limit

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
        logo = PIPELINE.picture_classification(Picture("logo"))
        chart = PIPELINE.picture_classification(Picture("bar_chart"))

        self.assertEqual(photograph["granite_task_type"], "photograph")
        self.assertTrue(photograph["is_photograph"])
        self.assertTrue(logo["is_excluded"])
        self.assertIsNone(logo["granite_task_type"])
        self.assertEqual(chart["granite_task_type"], "chart")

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
        self.assertNotIn("extracted-picture", cleaned)

    def test_photograph_replaces_placeholder_without_chart_count(self) -> None:
        page = {
            "page_number": 1,
            "detected_language": {"language": "en"},
            "pictures": [{
                "global_picture_number": 1,
                "page_picture_number": 1,
                "classification": {"top_class": "photograph"},
                "granite_result": {
                    "status": "success",
                    "task_type": "photograph",
                    "output_language": "en",
                    "picture_summary": "A research vessel is visible at sea.",
                },
            }],
        }

        with tempfile.TemporaryDirectory() as temporary_folder:
            rendered, metadata = PIPELINE.place_chart_results_in_document(
                "Before\n\n<!-- image -->\n\nAfter",
                {"pages": [page]},
                Path(temporary_folder),
                "en",
            )

        self.assertIn("A research vessel is visible at sea.", rendered)
        self.assertNotIn("<!-- image -->", rendered)
        self.assertEqual(metadata["photographs_inserted_inline"], 1)
        self.assertEqual(metadata["charts_inserted_inline"], 0)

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
