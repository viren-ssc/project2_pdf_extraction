"""Focused tests for canonical table structural quality evaluation."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from typing import Any


FINAL = Path(__file__).parent
sys.path.insert(0, str(FINAL))
from canonical_document import (  # noqa: E402
    evaluate_table_quality,
    serialize_canonical_table,
)


def cell(
    text: str,
    row: int,
    column: int,
    *,
    row_end: int | None = None,
    column_end: int | None = None,
    row_span: int | None = None,
    column_span: int | None = None,
    column_header: bool = False,
    row_header: bool = False,
    row_section: bool = False,
) -> dict[str, Any]:
    """Build a canonical cell with optionally malformed declared spans."""

    final_row = row_end if row_end is not None else row + 1
    final_column = column_end if column_end is not None else column + 1
    return {
        "text": text,
        "row_start": row,
        "row_end": final_row,
        "column_start": column,
        "column_end": final_column,
        "row_span": row_span if row_span is not None else final_row - row,
        "column_span": (
            column_span
            if column_span is not None
            else final_column - column
        ),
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


class CanonicalTableQualityTests(unittest.TestCase):
    def test_simple_complete_table_is_accepted(self) -> None:
        value = table(2, 2, [
            cell("Name", 0, 0, column_header=True),
            cell("Value", 0, 1, column_header=True),
            cell("A", 1, 0),
            cell("10", 1, 1),
        ])

        quality = evaluate_table_quality(value)

        self.assertEqual(quality["schema_version"], "table-quality-1.0")
        self.assertEqual(quality["status"], "accept")
        self.assertEqual(quality["reasons"], [])
        self.assertEqual(quality["signals"]["column_header_coverage"], 1.0)
        self.assertEqual(quality["signals"]["minimum_row_occupancy"], 1.0)

    def test_merged_headers_cover_each_logical_column(self) -> None:
        value = table(2, 4, [
            cell(
                "Measurements", 0, 0, column_end=4, column_header=True
            ),
            *[cell(str(column), 1, column) for column in range(4)],
        ])

        signals = evaluate_table_quality(value)["signals"]

        self.assertEqual(signals["column_header_cell_count"], 1)
        self.assertEqual(signals["header_covered_column_count"], 4)
        self.assertEqual(signals["column_header_coverage"], 1.0)

    def test_five_column_section_row_does_not_reduce_occupancy(self) -> None:
        value = table(3, 5, [
            *[
                cell(f"H{column}", 0, column, column_header=True)
                for column in range(5)
            ],
            cell("Section", 1, 0, column_end=5, row_section=True),
            *[cell(str(column), 2, column) for column in range(5)],
        ])

        quality = evaluate_table_quality(value)

        self.assertEqual(quality["status"], "accept")
        self.assertTrue(quality["signals"]["structural_valid"])
        self.assertEqual(quality["signals"]["data_row_count"], 1)
        self.assertEqual(quality["signals"]["minimum_row_occupancy"], 1.0)

    def test_row_header_is_excluded_from_header_coverage_not_occupancy(self) -> None:
        value = table(2, 3, [
            cell("2025", 0, 1, column_header=True),
            cell("2026", 0, 2, column_header=True),
            cell("Canada", 1, 0, row_header=True),
            cell("10", 1, 1),
            cell("20", 1, 2),
        ])

        quality = evaluate_table_quality(value)

        self.assertEqual(quality["status"], "accept")
        self.assertEqual(
            quality["signals"]["header_eligible_column_count"], 2
        )
        self.assertEqual(quality["signals"]["column_header_coverage"], 1.0)
        self.assertEqual(quality["signals"]["minimum_row_occupancy"], 1.0)

    def test_five_column_partial_headers_are_uncertain(self) -> None:
        value = table(2, 5, [
            *[
                cell(f"H{column}", 0, column, column_header=True)
                for column in range(4)
            ],
            *[cell(str(column), 1, column) for column in range(5)],
        ])

        quality = evaluate_table_quality(value)

        self.assertEqual(quality["status"], "uncertain")
        self.assertEqual(quality["reasons"], ["partial_column_headers"])
        self.assertEqual(quality["signals"]["column_header_coverage"], 0.8)

    def test_no_headers_and_optional_empty_column_can_be_accepted(self) -> None:
        value = table(2, 3, [
            cell("A", 0, 0),
            cell("B", 0, 1),
            cell("C", 1, 0),
            cell("D", 1, 1),
        ])

        quality = evaluate_table_quality(value)

        self.assertEqual(quality["status"], "accept")
        self.assertEqual(quality["signals"]["column_header_coverage"], 0.0)
        self.assertEqual(quality["signals"]["empty_data_column_count"], 1)

    def test_occasional_blank_positions_do_not_make_table_uncertain(self) -> None:
        value = table(2, 3, [
            *[cell(f"H{column}", 0, column, column_header=True)
              for column in range(3)],
            cell("A", 1, 0),
            cell("C", 1, 2),
        ])

        quality = evaluate_table_quality(value)

        self.assertEqual(quality["status"], "accept")
        self.assertEqual(
            quality["signals"]["empty_data_position_ratio"], 0.333333
        )

    def test_high_sparse_row_fraction_is_uncertain(self) -> None:
        value = table(5, 5, [
            *[cell(f"H{column}", 0, column, column_header=True)
              for column in range(5)],
            *[
                cell(f"R{row}A", row, 0)
                for row in range(1, 5)
            ],
            *[
                cell(f"R{row}B", row, 1)
                for row in range(1, 5)
            ],
        ])

        quality = evaluate_table_quality(value)

        self.assertEqual(quality["status"], "uncertain")
        self.assertEqual(quality["reasons"], ["high_sparse_row_fraction"])
        self.assertEqual(quality["signals"]["sparse_row_fraction"], 1.0)

    def test_empty_table_is_poor(self) -> None:
        quality = evaluate_table_quality(table(2, 2, []))

        self.assertEqual(quality["status"], "poor")
        self.assertEqual(quality["reasons"], ["no_data_cells"])
        self.assertTrue(quality["signals"]["structural_valid"])

    def test_invalid_dimensions_are_poor(self) -> None:
        quality = evaluate_table_quality(table(0, 2, []))

        self.assertEqual(quality["status"], "poor")
        self.assertEqual(
            quality["reasons"],
            ["invalid_table_dimensions", "no_data_cells"],
        )
        self.assertFalse(quality["signals"]["structural_valid"])

    def test_invalid_coordinates_and_spans_are_recorded(self) -> None:
        coordinate_value = table(1, 1, [cell("outside", 1, 0)])
        span_value = table(1, 1, [cell("bad span", 0, 0, row_span=2)])

        coordinate_quality = evaluate_table_quality(coordinate_value)
        span_quality = evaluate_table_quality(span_value)

        self.assertIn("invalid_cell_coordinates", coordinate_quality["reasons"])
        self.assertEqual(
            coordinate_quality["signals"]["invalid_coordinate_cell_count"], 1
        )
        self.assertIn("invalid_cell_span", span_quality["reasons"])
        self.assertEqual(
            span_quality["signals"]["invalid_span_cell_count"], 1
        )

    def test_duplicate_rectangles_are_poor(self) -> None:
        value = table(1, 1, [cell("A", 0, 0), cell("B", 0, 0)])

        quality = evaluate_table_quality(value)

        self.assertEqual(quality["status"], "poor")
        self.assertIn("duplicate_cell_position", quality["reasons"])
        self.assertEqual(
            quality["signals"]["duplicate_cell_position_count"], 1
        )
        self.assertEqual(
            quality["signals"]["overlapping_cell_position_count"], 0
        )

    def test_nonidentical_intersections_are_poor(self) -> None:
        value = table(2, 2, [
            cell("merged", 0, 0, row_end=2, column_end=2),
            cell("intersecting", 1, 1),
        ])

        quality = evaluate_table_quality(value)

        self.assertEqual(quality["status"], "poor")
        self.assertIn("overlapping_cell_position", quality["reasons"])
        self.assertEqual(
            quality["signals"]["overlapping_cell_position_count"], 1
        )

    def test_evaluation_is_deterministic_and_does_not_change_serialization(
        self,
    ) -> None:
        value = table(2, 2, [
            cell("A", 0, 0, column_header=True),
            cell("B", 0, 1, column_header=True),
            cell("1", 1, 0),
            cell("2", 1, 1),
        ])
        original = copy.deepcopy(value)
        serialized_before = serialize_canonical_table(value)

        first = evaluate_table_quality(value)
        second = evaluate_table_quality(value)

        self.assertEqual(first, second)
        self.assertEqual(value, original)
        self.assertEqual(serialize_canonical_table(value), serialized_before)


if __name__ == "__main__":
    unittest.main()
