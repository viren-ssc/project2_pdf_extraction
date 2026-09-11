"""Tests for exact Markdown and JSONL formula preservation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


SCRIPT_FOLDER = Path(__file__).resolve().parent
if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

import markdown_jsonl as CONVERTER  # noqa: E402


class MarkdownJsonlTests(unittest.TestCase):
    def test_byte_equivalent_formula_and_page_boundary_round_trip(self) -> None:
        markdown = (
            "<!-- page-boundary:start:1 -->\n"
            "Énergie: \\( E = mc^2 \\)\n"
            "\\[ \\frac{é_1}{\\alpha + 2} \\]\n"
            "<!-- page-boundary:end:1 -->\n"
        )
        restored = CONVERTER.jsonl_to_markdown(
            CONVERTER.markdown_to_jsonl(markdown)
        )
        self.assertEqual(restored.encode("utf-8"), markdown.encode("utf-8"))

    def test_schema_rejection(self) -> None:
        with self.assertRaises(ValueError):
            CONVERTER.jsonl_to_markdown('{"markdown":"x"}\n')


if __name__ == "__main__":
    unittest.main()
