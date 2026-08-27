"""Tests for the Chandra OCR 2 runner and Qwen comparison helpers."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))


def load_script(name: str):
    """Load one sibling benchmark script without installing it as a package."""

    path = SCRIPT_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHANDRA = load_script("chandra_ocr2_benchmark")
COMPARE = load_script("compare_qwen_chandra")


def qwen_record(page_id: str = "page-01") -> dict[str, object]:
    """Return one measured Qwen record at the selected operating point."""

    return {
        "page_id": page_id,
        "is_warmup": False,
        "visual_pixel_budget": 1_300_000,
        "pdf_manifest_value": "sample.pdf",
        "page_number": 1,
        "render_dpi": 200,
        "rendered_width": 1654,
        "rendered_height": 2339,
        "raw_transcription": "Name\nName\nValue",
        "output_tokens": 10,
        "total_page_seconds": 2.0,
        "truncated": False,
        "error": None,
    }


def chandra_record(page_id: str = "page-01") -> dict[str, object]:
    """Return one measured Chandra record for the same source render."""

    return {
        "page_id": page_id,
        "is_warmup": False,
        "pdf_manifest_value": "sample.pdf",
        "page_number": 1,
        "render_dpi": 200,
        "source_width": 1654,
        "source_height": 2339,
        "markdown": "Name\nValue",
        "output_tokens": 8,
        "total_page_seconds": 1.0,
        "retry_count": 0,
        "truncated": False,
        "repetition_detected": False,
        "error": None,
    }


class ChandraBenchmarkTests(unittest.TestCase):
    """Verify fixed model provenance and generation-attempt capture."""

    def test_model_revision_is_pinned(self) -> None:
        """The benchmark does not silently follow later weight changes."""

        self.assertEqual(len(CHANDRA.MODEL_REVISION), 40)
        self.assertEqual(CHANDRA.DEFAULT_MAX_OUTPUT_TOKENS, 12_384)

    def test_generate_attempt_preserves_finish_reason_and_raw_output(self) -> None:
        """One request retains server output before Markdown parsing."""

        completion = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content="raw response"),
                finish_reason="length",
            )],
            usage=SimpleNamespace(completion_tokens=22),
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=mock.Mock(return_value=completion))
            )
        )
        fake_vllm = SimpleNamespace(image_to_base64=lambda image: "encoded")
        fake_model = SimpleNamespace(vllm=fake_vllm)
        fake_chandra = SimpleNamespace(model=fake_model)
        with mock.patch.dict(
            sys.modules,
            {
                "chandra": fake_chandra,
                "chandra.model": fake_model,
                "chandra.model.vllm": fake_vllm,
            },
        ), mock.patch.object(CHANDRA, "repeated_output", return_value=True):
            result = CHANDRA.generate_attempt(
                client, "model", object(), "prompt", 100, 0.0, 0.1
            )

        self.assertEqual(result["raw_output"], "raw response")
        self.assertEqual(result["finish_reason"], "length")
        self.assertEqual(result["output_tokens"], 22)
        self.assertTrue(result["repetition_detected"])


class ComparisonTests(unittest.TestCase):
    """Verify pairing, source checks, and neutral diagnostics."""

    def test_repetition_ratio_counts_duplicate_lines(self) -> None:
        """Repeated non-empty lines are measured without text correction."""

        self.assertAlmostEqual(
            COMPARE.repetition_ratio("A\nA\nB\n"), 1 / 3, places=6
        )

    def test_source_validation_accepts_native_model_resizing(self) -> None:
        """Only the common source render must match between model pipelines."""

        errors = COMPARE.validate_inputs([qwen_record()], [chandra_record()])

        self.assertEqual(errors, [])

    def test_source_validation_rejects_different_render_dimensions(self) -> None:
        """A source-image mismatch prevents a valid comparison report."""

        chandra = chandra_record()
        chandra["source_width"] = 1200

        errors = COMPARE.validate_inputs([qwen_record()], [chandra])

        self.assertIn("page-01: rendered width differs", errors)

    def test_qwen_selection_excludes_higher_pixel_budget(self) -> None:
        """The report uses only the provisional 1.3M Qwen configuration."""

        higher = qwen_record("page-02")
        higher["visual_pixel_budget"] = 2_600_000

        selected = COMPARE.select_qwen_records([qwen_record(), higher])

        self.assertEqual([record["page_id"] for record in selected], ["page-01"])

    def test_similarity_is_labeled_as_agreement_not_accuracy(self) -> None:
        """The report warns that matching model outputs are not ground truth."""

        summary = {
            "validation_errors": [],
            "backends": {
                "qwen_vllm_1.3m": {},
                "chandra_vllm": {},
            },
        }

        report = COMPARE.markdown_report(summary)

        self.assertIn("agreement only", report)
        self.assertIn("does not establish", report)


if __name__ == "__main__":
    unittest.main()
