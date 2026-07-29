"""
Evaluate unified PDF-pipeline outputs against the controlled synthetic ground truth.

The script uses only the Python standard library.

Generated files:
- evaluation_results.csv
- evaluation_results.json
- evaluation_summary.md
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable


CSV_COLUMNS = [
    "pdf_name",
    "run_name",
    "expected_document_type",
    "detected_document_type",
    "expected_scanned",
    "detected_scanned",
    "scan_classification_correct",
    "document_type_correct",
    "pipeline_complete",
    "text_word_accuracy",
    "text_character_similarity",
    "table_detected",
    "table_header_accuracy",
    "table_cell_accuracy",
    "table_title_found",
    "form_detected",
    "form_field_accuracy",
    "form_fields_matched",
    "form_fields_expected",
    "chart_detected",
    "chart_completed",
    "chart_type_accuracy",
    "chart_title_found",
    "chart_category_accuracy",
    "chart_series_accuracy",
    "chart_value_accuracy",
    "docling_runtime_seconds",
    "granite_model_load_seconds",
    "granite_inference_seconds",
    "known_component_runtime_seconds",
    "content_accuracy",
    "evaluation_status",
    "notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--page-labels", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-folder", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_load_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        return load_json(path)
    except (OSError, json.JSONDecodeError):
        return None


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(
        character
        for character in text
        if not unicodedata.combining(character)
    )
    text = text.replace("’", "'").replace("–", "-").replace("—", "-")
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_token(value: Any) -> str:
    text = normalize_text(value)
    return re.sub(r"[^a-z0-9%$.,'-]+", "", text)


def tokenize(value: Any) -> list[str]:
    return [
        token
        for token in (
            normalize_token(item)
            for item in re.findall(
                r"[A-Za-z0-9À-ÿ$%.,'-]+",
                unicodedata.normalize("NFKC", str(value or "")),
            )
        )
        if token
    ]


def levenshtein(sequence_a: list[str], sequence_b: list[str]) -> int:
    if len(sequence_a) < len(sequence_b):
        sequence_a, sequence_b = sequence_b, sequence_a

    previous = list(range(len(sequence_b) + 1))

    for row_index, item_a in enumerate(sequence_a, start=1):
        current = [row_index]

        for column_index, item_b in enumerate(sequence_b, start=1):
            insert_cost = current[column_index - 1] + 1
            delete_cost = previous[column_index] + 1
            substitute_cost = (
                previous[column_index - 1]
                + (0 if item_a == item_b else 1)
            )
            current.append(
                min(insert_cost, delete_cost, substitute_cost)
            )

        previous = current

    return previous[-1]


def best_text_metrics(
    expected_text: str,
    actual_text: str,
) -> tuple[float, float]:
    expected_tokens = tokenize(expected_text)
    actual_tokens = tokenize(actual_text)

    if not expected_tokens:
        return 1.0, 1.0

    if not actual_tokens:
        return 0.0, 0.0

    expected_length = len(expected_tokens)
    min_window = max(1, expected_length - 20)
    max_window = min(
        len(actual_tokens),
        expected_length + 25,
    )

    best_word_accuracy = 0.0
    best_character_similarity = 0.0

    if len(actual_tokens) <= max_window:
        windows = [actual_tokens]
    else:
        windows = []
        for window_length in range(min_window, max_window + 1):
            for start in range(
                0,
                len(actual_tokens) - window_length + 1,
            ):
                windows.append(
                    actual_tokens[start : start + window_length]
                )

    expected_joined = " ".join(expected_tokens)

    for window in windows:
        distance = levenshtein(expected_tokens, window)
        word_accuracy = max(
            0.0,
            1.0 - distance / max(len(expected_tokens), len(window)),
        )
        character_similarity = SequenceMatcher(
            None,
            expected_joined,
            " ".join(window),
        ).ratio()

        candidate = (
            word_accuracy,
            character_similarity,
        )
        current_best = (
            best_word_accuracy,
            best_character_similarity,
        )

        if candidate > current_best:
            best_word_accuracy = word_accuracy
            best_character_similarity = character_similarity

    return (
        round(best_word_accuracy, 4),
        round(best_character_similarity, 4),
    )


def read_page_labels(path: Path) -> dict[str, dict[str, str]]:
    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        return {
            row["pdf_name"]: row
            for row in csv.DictReader(handle)
        }


def parse_bool(value: Any) -> bool:
    return normalize_text(value) in {
        "true",
        "1",
        "yes",
        "y",
    }


def detect_document_type(summary: dict[str, Any]) -> str:
    has_table = int(summary.get("tables", 0) or 0) > 0
    has_chart = int(summary.get("charts_detected", 0) or 0) > 0
    has_form = int(
        summary.get("form_pages_structured", 0) or 0
    ) > 0

    detected_count = sum((has_table, has_chart, has_form))

    if detected_count > 1:
        return "mixed"
    if has_form:
        return "form"
    if has_chart:
        return "chart"
    if has_table:
        return "table"
    return "normal_text"


def find_first_file(
    folder: Path,
    patterns: Iterable[str],
) -> Path | None:
    for pattern in patterns:
        matches = sorted(folder.rglob(pattern))
        if matches:
            return matches[0]
    return None


def clean_csv_text(text: str) -> str:
    lines = text.strip().splitlines()

    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]

    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]

    return "\n".join(lines).strip()


def read_csv_grid(path: Path) -> list[list[str]]:
    text = clean_csv_text(
        path.read_text(
            encoding="utf-8-sig"
        )
    )

    if not text:
        return []

    return [
        [cell.strip() for cell in row]
        for row in csv.reader(text.splitlines())
        if any(cell.strip() for cell in row)
    ]


def canonical_cell(value: Any) -> tuple[str, Any]:
    text = normalize_text(value)
    compact = text.replace(",", "")

    numeric_match = re.fullmatch(
        r"(?P<currency>\$)?"
        r"(?P<number>-?\d+(?:\.\d+)?)"
        r"(?P<percent>%)?",
        compact,
    )

    if numeric_match:
        return (
            "number",
            (
                bool(numeric_match.group("currency")),
                float(numeric_match.group("number")),
                bool(numeric_match.group("percent")),
            ),
        )

    return ("text", text)


def grid_accuracy(
    expected_grid: list[list[Any]],
    actual_grid: list[list[Any]],
) -> float:
    expected_flat = [
        canonical_cell(cell)
        for row in expected_grid
        for cell in row
    ]
    actual_flat = [
        canonical_cell(cell)
        for row in actual_grid
        for cell in row
    ]

    denominator = max(
        len(expected_flat),
        len(actual_flat),
        1,
    )
    matches = sum(
        expected == actual
        for expected, actual in zip(
            expected_flat,
            actual_flat,
        )
    )

    return round(matches / denominator, 4)


def text_contains(
    document_text: str,
    expected_value: Any,
) -> bool:
    return (
        normalize_text(expected_value)
        in normalize_text(document_text)
    )


def evaluate_table(
    expected: dict[str, Any],
    run_folder: Path,
    document_text: str,
) -> dict[str, Any]:
    table_path = find_first_file(
        run_folder / "tables",
        ("*.csv",),
    )

    if table_path is None:
        return {
            "table_detected": False,
            "table_header_accuracy": 0.0,
            "table_cell_accuracy": 0.0,
            "table_title_found": False,
        }

    actual_grid = read_csv_grid(table_path)
    expected_grid = [
        expected["headers"],
        *expected["rows"],
    ]

    actual_headers = (
        actual_grid[0]
        if actual_grid
        else []
    )

    return {
        "table_detected": True,
        "table_header_accuracy": grid_accuracy(
            [expected["headers"]],
            [actual_headers],
        ),
        "table_cell_accuracy": grid_accuracy(
            expected_grid,
            actual_grid,
        ),
        "table_title_found": text_contains(
            document_text,
            expected.get("title", ""),
        ),
        "table_file": str(table_path),
        "actual_table": actual_grid,
    }


def extract_form_fields(
    structured_forms: dict[str, Any],
) -> dict[str, Any]:
    forms = structured_forms.get("forms", [])

    if not forms:
        return {}

    fields = forms[0].get("fields", {})

    return {
        field_name: (
            field_data.get("value")
            if isinstance(field_data, dict)
            else field_data
        )
        for field_name, field_data in fields.items()
    }


def values_equal(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool):
        return isinstance(actual, bool) and expected is actual

    if isinstance(expected, (int, float)):
        try:
            return float(expected) == float(actual)
        except (TypeError, ValueError):
            return False

    return normalize_text(expected) == normalize_text(actual)


def evaluate_form(
    expected_fields: dict[str, Any],
    run_folder: Path,
) -> dict[str, Any]:
    structured_path = (
        run_folder
        / "forms"
        / "structured_forms.json"
    )
    structured_forms = safe_load_json(structured_path)

    if not structured_forms:
        return {
            "form_detected": False,
            "form_field_accuracy": 0.0,
            "form_fields_matched": 0,
            "form_fields_expected": len(expected_fields),
        }

    actual_fields = extract_form_fields(
        structured_forms
    )
    matched = sum(
        values_equal(
            expected_value,
            actual_fields.get(field_name),
        )
        for field_name, expected_value in expected_fields.items()
    )

    return {
        "form_detected": True,
        "form_field_accuracy": round(
            matched / max(len(expected_fields), 1),
            4,
        ),
        "form_fields_matched": matched,
        "form_fields_expected": len(expected_fields),
        "actual_form_fields": actual_fields,
        "structured_form_file": str(structured_path),
    }


def expected_chart_grid(
    chart: dict[str, Any],
) -> tuple[list[str], list[str], list[list[Any]]]:
    series = chart.get("series", {})
    series_names = list(series.keys())

    categories: list[str] = []

    if series_names:
        categories = list(
            series[series_names[0]].keys()
        )

    value_rows = [
        [
            series[series_name].get(category)
            for series_name in series_names
        ]
        for category in categories
    ]

    return categories, series_names, value_rows


def normalize_chart_type(value: Any) -> str | None:
    text = normalize_text(value)

    if "line" in text:
        return "line"
    if "bar" in text:
        return "grouped_bar"
    if "pie" in text:
        return "pie"
    if "scatter" in text:
        return "scatter"

    return text or None


def classification_from_picture(
    picture: dict[str, Any],
) -> str | None:
    keys = (
        "classification",
        "classification_label",
        "class_label",
        "predicted_class",
        "chart_type",
        "label",
    )

    for key in keys:
        value = picture.get(key)

        if isinstance(value, str):
            normalized = normalize_chart_type(value)
            if normalized:
                return normalized

        if isinstance(value, dict):
            for inner_key in (
                "label",
                "class_name",
                "name",
                "prediction",
            ):
                inner_value = value.get(inner_key)
                if isinstance(inner_value, str):
                    normalized = normalize_chart_type(
                        inner_value
                    )
                    if normalized:
                        return normalized

    return None


def detected_chart_type(
    document_result: dict[str, Any] | None,
) -> str | None:
    if not document_result:
        return None

    for page in document_result.get("pages", []):
        for picture in page.get("pictures", []):
            result = classification_from_picture(
                picture
            )
            if result:
                return result

    return None


def evaluate_chart(
    expected: dict[str, Any],
    run_folder: Path,
    document_text: str,
    summary: dict[str, Any],
    document_result: dict[str, Any] | None,
) -> dict[str, Any]:
    chart_path = find_first_file(
        run_folder / "charts",
        ("chart_data.csv", "chart_data.txt"),
    )

    chart_detected = int(
        summary.get("charts_detected", 0) or 0
    ) > 0
    chart_completed = int(
        summary.get("charts_completed", 0) or 0
    ) > 0

    expected_type = normalize_chart_type(
        expected.get("chart_type")
    )
    actual_type = detected_chart_type(
        document_result
    )

    base = {
        "chart_detected": chart_detected,
        "chart_completed": chart_completed,
        "chart_type_accuracy": (
            1.0
            if expected_type
            and actual_type == expected_type
            else 0.0
        ),
        "chart_title_found": text_contains(
            document_text,
            expected.get("title", ""),
        ),
        "detected_chart_type": actual_type,
    }

    if chart_path is None:
        return {
            **base,
            "chart_category_accuracy": 0.0,
            "chart_series_accuracy": 0.0,
            "chart_value_accuracy": 0.0,
        }

    actual_grid = read_csv_grid(chart_path)

    if len(actual_grid) < 2:
        return {
            **base,
            "chart_category_accuracy": 0.0,
            "chart_series_accuracy": 0.0,
            "chart_value_accuracy": 0.0,
            "chart_file": str(chart_path),
            "actual_chart": actual_grid,
        }

    actual_headers = actual_grid[0]
    actual_categories = [
        row[0]
        for row in actual_grid[1:]
        if row
    ]
    actual_value_rows = [
        row[1:]
        for row in actual_grid[1:]
        if row
    ]

    (
        expected_categories,
        expected_series,
        expected_value_rows,
    ) = expected_chart_grid(expected)

    category_accuracy = grid_accuracy(
        [expected_categories],
        [actual_categories],
    )
    series_accuracy = grid_accuracy(
        [expected_series],
        [actual_headers[1:]],
    )
    value_accuracy = grid_accuracy(
        expected_value_rows,
        actual_value_rows,
    )

    return {
        **base,
        "chart_category_accuracy": category_accuracy,
        "chart_series_accuracy": series_accuracy,
        "chart_value_accuracy": value_accuracy,
        "chart_file": str(chart_path),
        "actual_chart": actual_grid,
    }


def find_numeric_by_key(
    value: Any,
    terms: tuple[str, ...],
) -> list[float]:
    found: list[float] = []

    if isinstance(value, dict):
        for key, child in value.items():
            normalized_key = normalize_text(key)

            if (
                all(term in normalized_key for term in terms)
                and isinstance(child, (int, float))
            ):
                found.append(float(child))

            found.extend(
                find_numeric_by_key(
                    child,
                    terms,
                )
            )

    elif isinstance(value, list):
        for child in value:
            found.extend(
                find_numeric_by_key(
                    child,
                    terms,
                )
            )

    return found


def granite_runtimes(
    run_folder: Path,
) -> tuple[float, float]:
    load_seconds = 0.0
    inference_seconds = 0.0

    for metadata_path in run_folder.rglob(
        "granite_metadata.json"
    ):
        metadata = safe_load_json(metadata_path)

        if metadata is None:
            continue

        load_candidates = (
            find_numeric_by_key(
                metadata,
                ("load", "second"),
            )
            or find_numeric_by_key(
                metadata,
                ("model", "load"),
            )
        )
        inference_candidates = (
            find_numeric_by_key(
                metadata,
                ("inference", "second"),
            )
            or find_numeric_by_key(
                metadata,
                ("generation", "second"),
            )
        )

        if load_candidates:
            load_seconds += max(load_candidates)

        if inference_candidates:
            inference_seconds += max(
                inference_candidates
            )

    return (
        round(load_seconds, 4),
        round(inference_seconds, 4),
    )


def blank_result(
    pdf_name: str,
    run_name: str,
    expected_type: str,
    expected_scanned: bool,
    note: str,
) -> dict[str, Any]:
    result = {
        column: None
        for column in CSV_COLUMNS
    }

    result.update(
        {
            "pdf_name": pdf_name,
            "run_name": run_name,
            "expected_document_type": expected_type,
            "expected_scanned": expected_scanned,
            "pipeline_complete": False,
            "evaluation_status": "missing",
            "notes": note,
        }
    )

    return result


def mean(values: list[float]) -> float | None:
    if not values:
        return None

    return round(sum(values) / len(values), 4)


def evaluate_one(
    run_entry: dict[str, Any],
    expected_content: dict[str, Any],
    labels: dict[str, dict[str, str]],
    runs_root: Path,
) -> dict[str, Any]:
    pdf_name = run_entry["pdf_name"]
    run_name = run_entry["run_name"]
    expected = expected_content[pdf_name]
    expected_type = expected["document_type"]
    expected_scanned = parse_bool(
        labels[pdf_name]["is_scanned"]
    )
    run_folder = runs_root / run_name

    summary_path = run_folder / "run_summary.json"

    if not summary_path.is_file():
        return blank_result(
            pdf_name,
            run_name,
            expected_type,
            expected_scanned,
            f"Missing {summary_path}",
        )

    summary = load_json(summary_path)
    document_result = safe_load_json(
        run_folder / "document_result.json"
    )
    document_text_path = run_folder / "document.md"
    document_text = (
        document_text_path.read_text(
            encoding="utf-8"
        )
        if document_text_path.is_file()
        else ""
    )

    detected_type = detect_document_type(
        summary
    )
    detected_scanned = bool(
        summary.get(
            "document_is_scanned_candidate",
            False,
        )
    )
    pipeline_complete = bool(
        summary.get("pipeline_complete", False)
    )

    result: dict[str, Any] = {
        "pdf_name": pdf_name,
        "run_name": run_name,
        "expected_document_type": expected_type,
        "detected_document_type": detected_type,
        "expected_scanned": expected_scanned,
        "detected_scanned": detected_scanned,
        "scan_classification_correct": (
            detected_scanned == expected_scanned
        ),
        "document_type_correct": (
            detected_type == expected_type
        ),
        "pipeline_complete": pipeline_complete,
        "text_word_accuracy": None,
        "text_character_similarity": None,
        "table_detected": None,
        "table_header_accuracy": None,
        "table_cell_accuracy": None,
        "table_title_found": None,
        "form_detected": None,
        "form_field_accuracy": None,
        "form_fields_matched": None,
        "form_fields_expected": None,
        "chart_detected": None,
        "chart_completed": None,
        "chart_type_accuracy": None,
        "chart_title_found": None,
        "chart_category_accuracy": None,
        "chart_series_accuracy": None,
        "chart_value_accuracy": None,
        "docling_runtime_seconds": round(
            float(
                summary.get(
                    "docling_runtime_seconds",
                    0.0,
                )
                or 0.0
            ),
            4,
        ),
        "notes": "",
    }

    content_scores: list[float] = []

    if expected_type == "normal_text":
        (
            word_accuracy,
            character_similarity,
        ) = best_text_metrics(
            expected["expected_text"],
            document_text,
        )
        result["text_word_accuracy"] = word_accuracy
        result[
            "text_character_similarity"
        ] = character_similarity
        content_scores.append(word_accuracy)

    if "table" in expected:
        table_metrics = evaluate_table(
            expected["table"],
            run_folder,
            document_text,
        )
        result.update(
            {
                key: value
                for key, value in table_metrics.items()
                if key in CSV_COLUMNS
            }
        )
        result["table_details"] = table_metrics
        content_scores.append(
            float(
                table_metrics[
                    "table_cell_accuracy"
                ]
            )
        )

    if "form_fields" in expected:
        form_metrics = evaluate_form(
            expected["form_fields"],
            run_folder,
        )
        result.update(
            {
                key: value
                for key, value in form_metrics.items()
                if key in CSV_COLUMNS
            }
        )
        result["form_details"] = form_metrics
        content_scores.append(
            float(
                form_metrics[
                    "form_field_accuracy"
                ]
            )
        )

    if "chart" in expected:
        chart_metrics = evaluate_chart(
            expected["chart"],
            run_folder,
            document_text,
            summary,
            document_result,
        )
        result.update(
            {
                key: value
                for key, value in chart_metrics.items()
                if key in CSV_COLUMNS
            }
        )
        result["chart_details"] = chart_metrics
        content_scores.append(
            float(
                chart_metrics[
                    "chart_value_accuracy"
                ]
            )
        )

    (
        granite_load,
        granite_inference,
    ) = granite_runtimes(run_folder)

    result[
        "granite_model_load_seconds"
    ] = granite_load
    result[
        "granite_inference_seconds"
    ] = granite_inference
    result[
        "known_component_runtime_seconds"
    ] = round(
        result["docling_runtime_seconds"]
        + granite_load
        + granite_inference,
        4,
    )
    result["content_accuracy"] = mean(
        content_scores
    )

    critical_checks = [
        pipeline_complete,
        result["scan_classification_correct"],
        result["document_type_correct"],
        (
            result["content_accuracy"] is not None
            and result["content_accuracy"] >= 0.98
        ),
    ]

    if "table" in expected:
        critical_checks.append(
            bool(result["table_detected"])
        )

    if "form_fields" in expected:
        critical_checks.append(
            bool(result["form_detected"])
        )

    if "chart" in expected:
        critical_checks.extend(
            [
                bool(result["chart_detected"]),
                bool(result["chart_completed"]),
            ]
        )

    result["evaluation_status"] = (
        "pass"
        if all(critical_checks)
        else "fail"
    )

    notes: list[str] = []

    if (
        result.get("chart_series_accuracy")
        is not None
        and result["chart_series_accuracy"] < 1.0
    ):
        notes.append(
            "Chart values may be correct while the extracted series header differs."
        )

    if not pipeline_complete:
        notes.append(
            "Pipeline reported incomplete."
        )

    result["notes"] = " ".join(notes)

    return result


def csv_safe(value: Any) -> Any:
    if isinstance(value, bool):
        return str(value).lower()

    if isinstance(value, (dict, list)):
        return json.dumps(
            value,
            ensure_ascii=False,
        )

    return value


def markdown_percent(value: Any) -> str:
    if value is None:
        return "—"

    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return str(value)


def markdown_seconds(value: Any) -> str:
    if value is None:
        return "—"

    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)


def write_summary(
    path: Path,
    results: list[dict[str, Any]],
) -> None:
    passed = sum(
        result["evaluation_status"] == "pass"
        for result in results
    )
    complete = sum(
        bool(result.get("pipeline_complete"))
        for result in results
    )

    content_values = [
        float(result["content_accuracy"])
        for result in results
        if result.get("content_accuracy")
        is not None
    ]
    runtime_values = [
        float(
            result[
                "known_component_runtime_seconds"
            ]
        )
        for result in results
        if result.get(
            "known_component_runtime_seconds"
        )
        is not None
    ]

    lines = [
        "# Synthetic Unified-Pipeline Evaluation",
        "",
        "## Overall result",
        "",
        f"- PDFs evaluated: **{len(results)}**",
        f"- Passing evaluations: **{passed}/{len(results)}**",
        f"- Complete pipeline runs: **{complete}/{len(results)}**",
        (
            "- Mean content accuracy: "
            f"**{markdown_percent(mean(content_values))}**"
        ),
        (
            "- Mean known component runtime: "
            f"**{markdown_seconds(mean(runtime_values))} seconds**"
        ),
        "",
        "> Runtime includes recorded Docling time and any recorded Granite "
        "model-load and inference time. It is not a full wall-clock runtime.",
        "",
        "## Per-document results",
        "",
        (
            "| PDF | Expected | Detected | Scan | Content accuracy | "
            "Known runtime (s) | Status |"
        ),
        "|---|---|---|---:|---:|---:|---|",
    ]

    for result in results:
        scan_mark = (
            "✓"
            if result.get(
                "scan_classification_correct"
            )
            else "✗"
        )

        lines.append(
            "| "
            + " | ".join(
                [
                    result["pdf_name"],
                    str(
                        result[
                            "expected_document_type"
                        ]
                    ),
                    str(
                        result.get(
                            "detected_document_type"
                        )
                        or "missing"
                    ),
                    scan_mark,
                    markdown_percent(
                        result.get(
                            "content_accuracy"
                        )
                    ),
                    markdown_seconds(
                        result.get(
                            "known_component_runtime_seconds"
                        )
                    ),
                    str(
                        result[
                            "evaluation_status"
                        ]
                    ).upper(),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Metric interpretation",
            "",
            "- **Text accuracy** uses the best matching token window so document "
            "headings and boilerplate do not unfairly reduce the score.",
            "- **Table accuracy** compares headers and all expected cells by position.",
            "- **Form accuracy** compares every expected field and checkbox value.",
            "- **Chart value accuracy** compares all categories and numerical values. "
            "Series-header accuracy is reported separately.",
            "- Semantic summaries are not automatically scored because that requires "
            "a separate human or model-based evaluation.",
            "",
        ]
    )

    failures = [
        result
        for result in results
        if result["evaluation_status"] != "pass"
    ]

    if failures:
        lines.extend(
            [
                "## Items requiring review",
                "",
            ]
        )

        for result in failures:
            lines.append(
                f"- **{result['pdf_name']}**: "
                f"{result.get('notes') or 'One or more required metrics failed.'}"
            )

        lines.append("")

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()

    project_root = (
        args.project_root.expanduser().resolve()
    )
    manifest_path = (
        args.manifest.expanduser().resolve()
    )
    ground_truth_path = (
        args.ground_truth.expanduser().resolve()
    )
    page_labels_path = (
        args.page_labels.expanduser().resolve()
    )
    runs_root = (
        args.runs_root.expanduser().resolve()
    )
    output_folder = (
        args.output_folder.expanduser().resolve()
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = load_json(manifest_path)
    expected_content = load_json(
        ground_truth_path
    )
    labels = read_page_labels(
        page_labels_path
    )

    results = [
        evaluate_one(
            run_entry,
            expected_content,
            labels,
            runs_root,
        )
        for run_entry in manifest["runs"]
    ]

    csv_path = (
        output_folder
        / "evaluation_results.csv"
    )

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=CSV_COLUMNS,
        )
        writer.writeheader()

        for result in results:
            writer.writerow(
                {
                    column: csv_safe(
                        result.get(column)
                    )
                    for column in CSV_COLUMNS
                }
            )

    json_path = (
        output_folder
        / "evaluation_results.json"
    )
    json_path.write_text(
        json.dumps(
            {
                "evaluation_name": manifest.get(
                    "evaluation_name"
                ),
                "project_root": str(project_root),
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary_path = (
        output_folder
        / "evaluation_summary.md"
    )
    write_summary(
        summary_path,
        results,
    )

    passed = sum(
        result["evaluation_status"] == "pass"
        for result in results
    )

    print("Synthetic evaluation completed.")
    print(f"Passing: {passed}/{len(results)}")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
