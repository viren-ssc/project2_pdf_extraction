"""Read-only evaluation of page routing, OCR quality, formulas, and language."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ocr_routing import normalize_for_comparison


LABEL_SCHEMA_VERSION = "ocr-page-label-1.0"
EXPECTED_ROUTES = {
    "native", "tesseract", "chandra", "blank", "formula",
    "handwriting", "flattened_form", "manual",
}


def read_json(path: Path) -> Any:
    """Read one UTF-8 JSON object."""

    return json.loads(path.read_text(encoding="utf-8"))


def read_labels(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Read strict human page labels keyed by document and page."""

    labels: dict[tuple[str, int], dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        required = {
            "schema_version", "document_id", "page_number",
            "tesseract_acceptable", "expected_route", "issue_tags",
        }
        optional = {
            "corrected_text", "formula_page", "expected_language",
            "expected_equations",
        }
        if not isinstance(row, dict) or set(row) - required - optional or required - set(row):
            raise ValueError(f"Invalid label fields at line {line_number}")
        if row["schema_version"] != LABEL_SCHEMA_VERSION:
            raise ValueError(f"Unsupported label schema at line {line_number}")
        if not isinstance(row["document_id"], str) or not row["document_id"].strip():
            raise ValueError(f"document_id must be nonempty text at line {line_number}")
        if type(row["page_number"]) is not int or row["page_number"] < 1:
            raise ValueError(f"page_number must be a positive integer at line {line_number}")
        if type(row["tesseract_acceptable"]) is not bool:
            raise ValueError(f"tesseract_acceptable must be boolean at line {line_number}")
        if row["expected_route"] not in EXPECTED_ROUTES:
            raise ValueError(f"expected_route is unsupported at line {line_number}")
        if not isinstance(row["issue_tags"], list) or not all(
            isinstance(tag, str) for tag in row["issue_tags"]
        ):
            raise ValueError(f"issue_tags must be a text list at line {line_number}")
        if "corrected_text" in row and not isinstance(row["corrected_text"], str):
            raise ValueError(f"corrected_text must be text at line {line_number}")
        if "formula_page" in row and type(row["formula_page"]) is not bool:
            raise ValueError(f"formula_page must be boolean at line {line_number}")
        if row.get("expected_language", "unknown") not in {"en", "fr", "unknown"}:
            raise ValueError(f"expected_language is unsupported at line {line_number}")
        if "expected_equations" in row and (
            not isinstance(row["expected_equations"], list)
            or not all(isinstance(value, str) for value in row["expected_equations"])
        ):
            raise ValueError(f"expected_equations must be a text list at line {line_number}")
        key = (str(row["document_id"]), int(row["page_number"]))
        if key in labels:
            raise ValueError(f"Duplicate page label: {key}")
        labels[key] = row
    return labels


def edit_distance(left: list[str], right: list[str]) -> int:
    """Return Levenshtein distance for character or word token lists."""

    previous = list(range(len(right) + 1))
    for left_index, left_value in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_value in enumerate(right, start=1):
            current.append(min(
                current[-1] + 1,
                previous[right_index] + 1,
                previous[right_index - 1] + (left_value != right_value),
            ))
        previous = current
    return previous[-1]


def error_rates(actual: str, expected: str) -> tuple[float, float]:
    """Return neutrally normalized character and word error rates."""

    actual_normalized = normalize_for_comparison(actual)
    expected_normalized = normalize_for_comparison(expected)
    cer = edit_distance(
        list(actual_normalized), list(expected_normalized)
    ) / max(len(expected_normalized), 1)
    wer = edit_distance(
        actual_normalized.split(), expected_normalized.split()
    ) / max(len(expected_normalized.split()), 1)
    return cer, wer


def latex_token_error(actual: str, expected: str) -> float:
    """Return token error without Unicode or LaTeX normalization."""

    pattern = re.compile(r"\\[A-Za-z]+|[{}_^]|[^\s]")
    actual_tokens = pattern.findall(actual)
    expected_tokens = pattern.findall(expected)
    return edit_distance(actual_tokens, expected_tokens) / max(
        len(expected_tokens), 1
    )


def selected_page_text(page: dict[str, Any], run_folder: Path) -> str:
    """Read the retained raw text for the page's selected source."""

    source = page.get("selected_text_source")
    page_number = int(page["page_number"])
    if source == "tesseract":
        path = run_folder / "pages" / "tesseract" / f"page_{page_number:03d}.txt"
    elif source == "chandra":
        path = (
            run_folder / "chandra"
            / f"page_{page_number:03d}" / "page.md"
        )
    elif source == "native":
        path = (
            run_folder / "pages" / "native-text"
            / f"page_{page_number:03d}.txt"
        )
    else:
        path = (
            run_folder / "pages" / "docling-text"
            / f"page_{page_number:03d}.txt"
        )
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def evaluate(
    run_folders: list[Path],
    labels: dict[tuple[str, int], dict[str, Any]],
    cluster_workers: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate all labeled pages from the supplied run folders."""

    rows: list[dict[str, Any]] = []
    runtimes = 0.0
    tesseract_probe_runtime = 0.0
    chandra_runtime = 0.0
    peak_memory = 0.0
    processed_pages = 0
    language_mismatches = 0
    for run_folder in run_folders:
        finalized_path = run_folder / "document_result.json"
        manifest = read_json(
            finalized_path
            if finalized_path.is_file()
            else run_folder / "routing_manifest.json"
        )
        document_id = run_folder.name
        processed_pages += len(manifest.get("pages", []))
        summary_path = run_folder / "run_summary.json"
        summary = read_json(summary_path) if summary_path.is_file() else {}
        runtimes += float(summary.get("known_component_runtime_seconds", 0.0) or 0.0)
        tesseract_probe_runtime += float(
            summary.get("tesseract_probe_runtime_seconds", 0.0) or 0.0
        )
        chandra_runtime += float(
            summary.get("chandra_runtime_seconds", 0.0) or 0.0
        )
        peak_memory = max(peak_memory, float(summary.get("peak_memory_mb", 0.0) or 0.0))
        for page in manifest.get("pages", []):
            key = (document_id, int(page["page_number"]))
            label = labels.get(key)
            if not label:
                continue
            routed = bool(page.get("chandra_routing", {}).get("selected"))
            acceptable = bool(label["tesseract_acceptable"])
            if not acceptable and routed:
                confusion = "true_escalation"
            elif not acceptable:
                confusion = "missed_bad_page"
            elif routed:
                confusion = "false_escalation"
            else:
                confusion = "true_tesseract_acceptance"
            actual = selected_page_text(page, run_folder)
            corrected = str(label.get("corrected_text") or "")
            cer, wer = error_rates(actual, corrected) if corrected else (None, None)
            formula_expected = bool(label.get("formula_page", False))
            formula_detected = page.get("page_class") == "formula_page"
            actual_equations = [
                str(equation.get("latex") or "")
                for equation in (page.get("chandra_result") or {}).get(
                    "equations", []
                )
            ]
            expected_equations = [
                str(equation)
                for equation in label.get("expected_equations", [])
            ]
            equation_errors = [
                (
                    latex_token_error(actual_equations[index], expected)
                    if index < len(actual_equations)
                    else 1.0
                )
                for index, expected in enumerate(expected_equations)
            ]
            expected_equation_count = (
                max(len(expected_equations), 1) if formula_expected else 0
            )
            recalled_equation_count = min(
                len(actual_equations), expected_equation_count
            )
            rows.append({
                "document_id": document_id,
                "page_number": page["page_number"],
                "page_class": page.get("page_class"),
                "selected_text_source": page.get("selected_text_source"),
                "tesseract_acceptable": acceptable,
                "chandra_selected": routed,
                "confusion_category": confusion,
                "cer": cer,
                "wer": wer,
                "formula_expected": formula_expected,
                "formula_detected": formula_detected,
                "formula_routed": routed,
                "expected_equation_count": expected_equation_count,
                "equation_count": len(actual_equations),
                "equation_regions_recalled_count": recalled_equation_count,
                "equation_region_recalled": (
                    recalled_equation_count == expected_equation_count
                ),
                "latex_token_error": (
                    sum(equation_errors) / len(equation_errors)
                    if equation_errors else None
                ),
                "merge_status": page.get("merge_status"),
                "expected_route": label["expected_route"],
                "issue_tags": ";".join(str(tag) for tag in label["issue_tags"]),
                "tesseract_word_count": page.get(
                    "tesseract_quality", {}
                ).get("word_count", 0),
                "tesseract_mean_confidence": page.get(
                    "tesseract_quality", {}
                ).get("mean_confidence", 0.0),
                "tesseract_median_confidence": page.get(
                    "tesseract_quality", {}
                ).get("median_confidence", 0.0),
                "tesseract_low_confidence_fraction": page.get(
                    "tesseract_quality", {}
                ).get("low_confidence_fraction", 1.0),
                "tesseract_lexicality": page.get(
                    "tesseract_quality", {}
                ).get("lexicality", 0.0),
                "tesseract_suspicious_output": page.get(
                    "tesseract_quality", {}
                ).get("suspicious_output", False),
                "tesseract_execution_succeeded": page.get(
                    "tesseract_quality", {}
                ).get("execution_succeeded", False),
                "tesseract_empty_line_rate": page.get(
                    "tesseract_quality", {}
                ).get("empty_line_rate", 1.0),
                "tesseract_text_coverage": page.get(
                    "tesseract_quality", {}
                ).get("recognized_text_coverage", 0.0),
                "tesseract_repeated_token_fraction": page.get(
                    "tesseract_quality", {}
                ).get("repeated_token_fraction", 0.0),
                "tesseract_cross_output_similarity": max(
                    value for value in (
                        page.get("chandra_routing", {}).get("features", {}).get(
                            "tesseract_docling_edit_similarity"
                        ),
                        page.get("chandra_routing", {}).get("features", {}).get(
                            "tesseract_native_edit_similarity"
                        ),
                        0.0,
                    ) if value is not None
                ),
                "tesseract_cross_output_comparable": any(
                    value is not None for value in (
                        page.get("chandra_routing", {}).get("features", {}).get(
                            "tesseract_docling_edit_similarity"
                        ),
                        page.get("chandra_routing", {}).get("features", {}).get(
                            "tesseract_native_edit_similarity"
                        ),
                    )
                ),
            })
            for picture in page.get("pictures", []):
                metadata = (picture.get("granite_result") or {}).get("metadata") or {}
                language_mismatches += metadata.get("status") == "language_mismatch"
    confusion = Counter(row["confusion_category"] for row in rows)
    bad_pages = sum(not row["tesseract_acceptable"] for row in rows)
    acceptable_pages = sum(row["tesseract_acceptable"] for row in rows)
    formula_pages = sum(row["formula_expected"] for row in rows)
    expected_equation_regions = sum(
        row["expected_equation_count"] for row in rows
    )
    cer_values = [row["cer"] for row in rows if row["cer"] is not None]
    wer_values = [row["wer"] for row in rows if row["wer"] is not None]
    latex_errors = [
        row["latex_token_error"]
        for row in rows
        if row["latex_token_error"] is not None
    ]
    report = {
        "schema_version": "ocr-routing-evaluation-1.0",
        "labeled_page_count": len(rows),
        "processed_page_count": processed_pages,
        "confusion_matrix": dict(confusion),
        "bad_page_recall": (
            confusion["true_escalation"] / bad_pages if bad_pages else None
        ),
        "false_escalation_rate": (
            confusion["false_escalation"] / acceptable_pages
            if acceptable_pages else None
        ),
        "chandra_page_rate": (
            sum(row["chandra_selected"] for row in rows) / len(rows)
            if rows else None
        ),
        "mean_cer": sum(cer_values) / len(cer_values) if cer_values else None,
        "mean_wer": sum(wer_values) / len(wer_values) if wer_values else None,
        "formula_page_recall": (
            sum(
                row["formula_expected"] and row["formula_detected"]
                for row in rows
            ) / formula_pages if formula_pages else None
        ),
        "formula_routing_recall": (
            sum(
                row["formula_expected"] and row["formula_routed"]
                for row in rows
            ) / formula_pages if formula_pages else None
        ),
        "equation_region_recall": (
            sum(
                row["equation_regions_recalled_count"]
                for row in rows
            ) / expected_equation_regions if expected_equation_regions else None
        ),
        "mean_latex_token_error": (
            sum(latex_errors) / len(latex_errors) if latex_errors else None
        ),
        "language_mismatch_count": language_mismatches,
        "known_runtime_seconds": round(runtimes, 4),
        "tesseract_probe_runtime_seconds": round(tesseract_probe_runtime, 4),
        "chandra_runtime_seconds": round(chandra_runtime, 4),
        "peak_memory_mb": peak_memory,
        "observed_pages_per_hour": (
            processed_pages * 3600 / runtimes if runtimes else None
        ),
        "projected_cluster_pages_per_hour": (
            processed_pages * 3600 * cluster_workers / runtimes
            if runtimes else None
        ),
        "acceptance_targets": {
            "bad_page_recall_at_least_0_95": (
                bad_pages > 0
                and confusion["true_escalation"] / bad_pages >= 0.95
            ),
            "false_escalation_at_most_0_10": (
                acceptable_pages > 0
                and confusion["false_escalation"] / acceptable_pages <= 0.10
            ),
        },
    }
    return report, rows


def candidate_routes(row: dict[str, Any], thresholds: dict[str, Any]) -> bool:
    """Apply a compact threshold candidate to an ordinary printed page."""

    if not row.get("tesseract_execution_succeeded", True):
        return True
    if int(row.get("tesseract_word_count", 0) or 0) == 0:
        return True
    failures = sum((
        int(row["tesseract_word_count"] or 0)
        < thresholds["minimum_word_count"],
        float(row["tesseract_mean_confidence"] or 0.0)
        < thresholds["minimum_mean_confidence"],
        float(row["tesseract_median_confidence"] or 0.0)
        < thresholds["minimum_median_confidence"],
        float(row["tesseract_low_confidence_fraction"] or 0.0)
        > thresholds["maximum_low_confidence_fraction"],
        float(row.get("tesseract_empty_line_rate", 0.0) or 0.0)
        > thresholds["maximum_empty_line_rate"],
        float(row.get("tesseract_text_coverage", 1.0) or 0.0)
        < thresholds["minimum_text_coverage"],
        float(row["tesseract_lexicality"] or 0.0)
        < thresholds["minimum_lexicality"],
        float(row.get("tesseract_repeated_token_fraction", 0.0) or 0.0)
        > thresholds["maximum_repeated_token_fraction"],
        row.get("tesseract_cross_output_comparable", False)
        and float(row.get("tesseract_cross_output_similarity", 1.0) or 0.0)
        < thresholds["minimum_cross_output_similarity"],
        bool(row["tesseract_suspicious_output"]),
    ))
    return failures > thresholds["maximum_failed_checks"]


def candidate_metrics(
    rows: list[dict[str, Any]], thresholds: dict[str, Any]
) -> dict[str, float]:
    """Measure one candidate policy against labeled ordinary pages."""

    bad = [row for row in rows if not row["tesseract_acceptable"]]
    acceptable = [row for row in rows if row["tesseract_acceptable"]]
    routed = [row for row in rows if candidate_routes(row, thresholds)]
    return {
        "bad_page_recall": (
            sum(candidate_routes(row, thresholds) for row in bad) / len(bad)
            if bad else 0.0
        ),
        "false_escalation_rate": (
            sum(candidate_routes(row, thresholds) for row in acceptable)
            / len(acceptable) if acceptable else 0.0
        ),
        "chandra_page_rate": len(routed) / len(rows) if rows else 0.0,
    }


def calibrate_policy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Search explainable rules by document split and retain weak rules in shadow."""

    ordinary = [
        row for row in rows
        if not row["formula_expected"]
        and row["expected_route"] not in {
            "formula", "handwriting", "flattened_form", "manual"
        }
    ]
    document_ids = sorted({str(row["document_id"]) for row in ordinary})
    validation_documents = {
        document_id for document_id in document_ids
        if int(
            hashlib.sha256(document_id.encode("utf-8")).hexdigest()[:8], 16
        ) % 5 == 0
    }
    if not validation_documents or validation_documents == set(document_ids):
        validation_documents = set(document_ids[-max(1, len(document_ids) // 5):])
    calibration = [row for row in ordinary if row["document_id"] not in validation_documents]
    validation = [row for row in ordinary if row["document_id"] in validation_documents]
    if not calibration:
        calibration = ordinary
    if not validation:
        validation = ordinary
    candidates = itertools.product(
        (1, 4, 8, 12),
        (55.0, 65.0, 72.0, 80.0),
        (60.0, 70.0, 76.0, 84.0),
        (0.2, 0.3, 0.4, 0.5),
        (0.0, 0.04, 0.08),
        (0, 1, 2, 3),
    )
    eligible: list[tuple[float, dict[str, Any], dict[str, float]]] = []
    for word_count, mean, median, low_fraction, lexicality, failed_checks in candidates:
        thresholds = {
            "minimum_word_count": word_count,
            "minimum_mean_confidence": mean,
            "minimum_median_confidence": median,
            "maximum_low_confidence_fraction": low_fraction,
            "maximum_empty_line_rate": 0.55,
            "minimum_text_coverage": 0.002,
            "minimum_lexicality": lexicality,
            "maximum_repeated_token_fraction": 0.12,
            "minimum_cross_output_similarity": 0.35,
            "maximum_failed_checks": failed_checks,
        }
        metrics = candidate_metrics(calibration, thresholds)
        if metrics["bad_page_recall"] >= 0.95 and metrics["false_escalation_rate"] <= 0.10:
            eligible.append((metrics["chandra_page_rate"], thresholds, metrics))
    if eligible:
        _, thresholds, calibration_metrics = min(eligible, key=lambda item: item[0])
    else:
        from ocr_routing import load_routing_policy
        thresholds = load_routing_policy()["thresholds"]
        calibration_metrics = candidate_metrics(calibration, thresholds)
    validation_metrics = candidate_metrics(validation, thresholds)
    passes = (
        validation_metrics["bad_page_recall"] >= 0.95
        and validation_metrics["false_escalation_rate"] <= 0.10
    )
    return {
        "schema_version": "ocr-routing-policy-1.0",
        "policy_version": "cpu-first-ocr-2.0-calibrated",
        "deployment_status": "production" if eligible and passes else "shadow",
        "thresholds": thresholds,
        "calibration_report": {
            "document_split": {
                "calibration": sorted(set(document_ids) - validation_documents),
                "validation": sorted(validation_documents),
            },
            "calibration_metrics": calibration_metrics,
            "validation_metrics": validation_metrics,
            "eligible_rule_found": bool(eligible),
            "held_out_targets_passed": passes,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the read-only evaluator command-line parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-folder", type=Path, action="append", required=True)
    parser.add_argument("--labels-jsonl", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--cluster-workers", type=int, default=1)
    parser.add_argument("--calibrated-policy-output", type=Path)
    return parser


def main() -> None:
    """Write page-level CSV and aggregate JSON evaluation reports."""

    args = build_parser().parse_args()
    if args.cluster_workers < 1:
        raise ValueError("cluster-workers must be positive")
    run_folders = [
        path.expanduser().resolve(strict=True) for path in args.run_folder
    ]
    report, rows = evaluate(
        run_folders, read_labels(args.labels_jsonl), args.cluster_workers
    )
    if args.calibrated_policy_output:
        calibrated = calibrate_policy(rows)
        # The runtime policy loader accepts only deployable policy fields.
        deployable = {
            key: calibrated[key]
            for key in (
                "schema_version", "policy_version",
                "deployment_status", "thresholds",
            )
        }
        args.calibrated_policy_output.write_text(
            json.dumps(deployable, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        report["calibration"] = calibrated["calibration_report"]
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with args.output_csv.open("w", encoding="utf-8", newline="") as output:
        fieldnames = (
            list(rows[0]) if rows else ["document_id", "page_number"]
        )
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
