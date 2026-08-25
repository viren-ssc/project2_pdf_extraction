"""Focused tests for corpus-scale form extraction semantics."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


SCRIPT_FOLDER = Path(__file__).resolve().parent

if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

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

            PIPELINE.run_form_processing(output)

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

    def test_legacy_generic_partial_is_upgraded_without_losing_uncertainty(
        self,
    ) -> None:
        """Older generic results no longer make finalization incomplete."""

        prepared = PIPELINE.prepare_forms_for_finalize(
            [{
                "page_number": 1,
                "status": "partial",
                "method": "docling_generic_form_parser",
                "fields": {},
            }],
            {
                "document_language": {"language": "en"},
                "pages": [{"page_number": 1}],
            },
        )[0]
        self.assertEqual(prepared["status"], "success")
        self.assertEqual(prepared["field_completeness"], "unknown")
        self.assertFalse(prepared["schema_applied"])

    def test_extract_cli_has_no_form_schema_argument(self) -> None:
        """The active CLI does not expose template-driven extraction."""

        parser = PIPELINE.build_parser()

        with mock.patch("sys.stderr"), self.assertRaises(SystemExit) as raised:
            parser.parse_args([
                "extract",
                "--pdf",
                "input.pdf",
                "--output-folder",
                "output",
                "--trusted-output-root",
                "output",
                "--inspection-json",
                "inspection.json",
                "--form-schema",
                "schema.json",
            ])

        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
