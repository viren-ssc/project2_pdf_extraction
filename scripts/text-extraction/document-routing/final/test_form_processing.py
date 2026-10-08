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

from forms import run_form_processing  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
