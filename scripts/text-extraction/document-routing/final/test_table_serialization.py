"""Focused tests for canonical table training-text serialization."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any


FINAL = Path(__file__).parent
sys.path.insert(0, str(FINAL))
from canonical_document import serialize_canonical_table


def cell(
    text: str,
    row: int,
    column: int,
    *,
    row_end: int | None = None,
    column_end: int | None = None,
    column_header: bool = False,
    row_header: bool = False,
    row_section: bool = False,
) -> dict[str, Any]:
    """Build the canonical fields used by the serializer tests."""

    final_row = row_end if row_end is not None else row + 1
    final_column = column_end if column_end is not None else column + 1
    return {
        "text": text,
        "row_start": row,
        "row_end": final_row,
        "column_start": column,
        "column_end": final_column,
        "row_span": final_row - row,
        "column_span": final_column - column,
        "is_column_header": column_header,
        "is_row_header": row_header,
        "is_row_section": row_section,
    }


def table(
    row_count: int,
    column_count: int,
    cells: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "row_count": row_count,
        "column_count": column_count,
        "cells": cells,
    }


class CanonicalTableSerializationTests(unittest.TestCase):
    def test_simple_table_maps_each_header_to_its_value(self) -> None:
        value = table(2, 2, [
            cell("Name", 0, 0, column_header=True),
            cell("Status", 0, 1, column_header=True),
            cell("Olivier H-01", 1, 0),
            cell("Drilling", 1, 1),
        ])

        self.assertEqual(
            serialize_canonical_table(value),
            "Table\n\nColumns:\nName | Status\n\n"
            "Row 1:\nName: Olivier H-01\nStatus: Drilling",
        )

    def test_multi_level_merged_headers_retain_the_full_path(self) -> None:
        value = table(4, 5, [
            cell("Revenue", 0, 1, column_end=5, column_header=True),
            cell("2025", 1, 1, column_end=3, column_header=True),
            cell("2026", 1, 3, column_end=5, column_header=True),
            cell("Q1", 2, 1, column_header=True),
            cell("Q2", 2, 2, column_header=True),
            cell("Q1", 2, 3, column_header=True),
            cell("Q2", 2, 4, column_header=True),
            cell("Canada", 3, 0, row_header=True),
            cell("10", 3, 1),
            cell("15", 3, 2),
            cell("17", 3, 3),
            cell("21", 3, 4),
        ])

        result = serialize_canonical_table(value)

        self.assertIn(
            "Columns:\nRevenue > 2025 > Q1 | Revenue > 2025 > Q2 | "
            "Revenue > 2026 > Q1 | Revenue > 2026 > Q2",
            result,
        )
        self.assertNotIn("Column 1", result)
        self.assertIn("Row: Canada", result)
        self.assertIn("Revenue > 2025 > Q1: 10", result)
        self.assertIn("Revenue > 2025 > Q2: 15", result)
        self.assertIn("Revenue > 2026 > Q1: 17", result)
        self.assertIn("Revenue > 2026 > Q2: 21", result)
        self.assertEqual(result.count("Revenue > 2025 > Q1: 10"), 1)

    def test_duplicate_and_blank_headers_keep_positional_values(self) -> None:
        value = table(2, 4, [
            cell("Name", 0, 0, column_header=True),
            cell("Value", 0, 1, column_header=True),
            cell("Value", 0, 2, column_header=True),
            cell("", 0, 3, column_header=True),
            cell("A", 1, 0),
            cell("10", 1, 1),
            cell("20", 1, 2),
            cell("30", 1, 3),
        ])

        result = serialize_canonical_table(value)

        self.assertIn("Value [column 2]: 10", result)
        self.assertIn("Value [column 3]: 20", result)
        self.assertIn("Column 4: 30", result)

    def test_missing_headers_use_compact_rows_without_synthetic_labels(self) -> None:
        value = table(2, 3, [
            cell("Alpha", 0, 0), cell("Beta", 0, 1),
            cell("Gamma", 1, 0), cell("Delta", 1, 2),
        ])

        self.assertEqual(
            serialize_canonical_table(value),
            "Table\n\nAlpha | Beta\nGamma |  | Delta",
        )

    def test_row_sections_and_row_headers_are_preserved(self) -> None:
        value = table(4, 2, [
            cell("Site", 0, 0, column_header=True),
            cell("Value", 0, 1, column_header=True),
            cell("Northern Region", 1, 0, column_end=2, row_section=True),
            cell("Site A", 2, 0, row_header=True),
            cell("10", 2, 1),
            cell("Site B", 3, 0, row_header=True),
            cell("20", 3, 1),
        ])

        result = serialize_canonical_table(value)

        self.assertIn("Section: Northern Region", result)
        self.assertIn("Row: Site A\nValue: 10", result)
        self.assertIn("Row: Site B\nValue: 20", result)

    def test_empty_cells_are_omitted_without_shifting_later_columns(self) -> None:
        value = table(2, 3, [
            cell("A", 0, 0, column_header=True),
            cell("B", 0, 1, column_header=True),
            cell("C", 0, 2, column_header=True),
            cell("first", 1, 0),
            cell("", 1, 1),
            cell("third", 1, 2),
        ])

        result = serialize_canonical_table(value)

        self.assertIn("A: first", result)
        self.assertIn("C: third", result)
        self.assertNotIn("B: ", result)

    def test_unicode_and_special_characters_remain_plain_text(self) -> None:
        value = table(2, 2, [
            cell("Nom | Name", 0, 0, column_header=True),
            cell("Valeur", 0, 1, column_header=True),
            cell("Énergie <Nord> & 'Sud'", 1, 0),
            cell('"10 | 20"', 1, 1),
        ])

        result = serialize_canonical_table(value)

        self.assertIn("Nom | Name: Énergie <Nord> & 'Sud'", result)
        self.assertIn('Valeur: "10 | 20"', result)
        self.assertNotIn("&lt;", result)
        self.assertNotIn("&amp;", result)

    def test_row_spanning_header_is_not_rendered_as_a_value(self) -> None:
        value = table(3, 2, [
            cell("Region", 0, 0, column_header=True),
            cell("Cost", 0, 1, column_header=True),
            cell("Canada", 1, 0, row_end=3, row_header=True),
            cell("50", 1, 1),
            cell("60", 2, 1),
        ])

        result = serialize_canonical_table(value)

        self.assertEqual(result.count("Row: Canada"), 2)
        self.assertEqual(result.count("Canada:"), 0)
        self.assertIn("Cost: 50", result)
        self.assertIn("Cost: 60", result)


if __name__ == "__main__":
    unittest.main()
