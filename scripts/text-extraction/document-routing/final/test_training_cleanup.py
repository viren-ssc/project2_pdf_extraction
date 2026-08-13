"""Focused standard-library tests for downstream training-text cleanup."""

from __future__ import annotations

import importlib.util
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
        form_block = PIPELINE.inline_form_markdown(form)

        cleaned, metadata = PIPELINE.build_training_markdown(
            f"Introduction\n\n{form_block}\n\nConclusion",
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
