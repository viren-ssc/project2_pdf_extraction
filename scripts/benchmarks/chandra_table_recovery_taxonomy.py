"""Offline Stage 5B-1 reparse and failure taxonomy for the Chandra table benchmark.

Evaluation only: reads existing benchmark artifacts, never calls Chandra, and
never changes production table-recovery behavior. Counterfactual gates model
proposed Stage 5B-1 fixes so their effect can be reviewed before implementation.
"""

from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FINAL = PROJECT_ROOT / "scripts" / "text-extraction" / "document-routing" / "final"
sys.path.insert(0, str(FINAL))

from canonical_document import evaluate_table_quality  # noqa: E402
from table_recovery import (  # noqa: E402
    CONTEXT_BLOCK_LABELS,
    TABLE_BLOCK_LABELS,
    TableRecoveryComparator,
    _sections,
    _value_header_paths,
    evidence_from_sources,
    normalize_tokens,
    parse_chandra_table_html,
    split_layout_blocks,
    table_source_identity,
    table_tokens,
)


TAXONOMY_SCHEMA_VERSION = "chandra-table-recovery-taxonomy-1.0"
LABELS_SCHEMA_VERSION = "chandra-table-recovery-human-review-1.1"
LABELS_PATH = (
    PROJECT_ROOT / "data" / "evaluation" /
    "chandra_table_recovery_stage5_review_labels.json"
)
GRANITE_PATH = (
    PROJECT_ROOT / "data" / "fixtures" /
    "chandra_table_recovery_granite_false_accept.json"
)
GRANITE_STRUCTURE_PATH = (
    PROJECT_ROOT / "data" / "fixtures" /
    "chandra_table_recovery_granite_structure_only.json"
)
HUMAN_CATEGORIES = {
    "chandra_clearly_better", "original_clearly_better", "roughly_equivalent",
    "both_bad", "not_a_table_routing", "parser_failure_useful_output",
    "model_failure", "normalizer_failure", "unreviewed",
}
FIXES_5B1 = (
    "evidence_global_veto_removed",
    "token_loss_grounded_only",
    "header_column_tokens",
    "header_restoration_not_move",
    "normalizer_full_width_thead",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def table_normalizer_flags(parsed: dict[str, Any]) -> list[str]:
    """Return evaluation-only flags for HTML semantics that stress normalization."""

    cells = parsed["cells"]
    width = int(parsed["column_count"])
    flags = []
    if width > 1 and any(
        cell.get("source_tag", "th" if cell["is_column_header"] else "") == "th"
        and cell.get("source_section", "thead" if cell["is_column_header"] else "") == "thead"
        and cell["column_start"] == 0 and cell["column_end"] == width
        and cell["row_span"] == 1
        for cell in cells
    ):
        flags.append("full_width_thead_header")
    if not any(cell["is_column_header"] for cell in cells):
        flags.append("no_column_headers")
    if width == 1:
        flags.append("single_column_table")
    body = [
        cell for cell in cells
        if not cell["is_column_header"] and not cell["is_row_section"]
    ]
    body_rows = {cell["row_start"] for cell in body}
    if len(body_rows) >= 3 and not any(str(cell["text"]).strip() for cell in body):
        flags.append("blank_template_output")
    return flags


def reparse_output(raw_html: str) -> dict[str, Any]:
    """Classify an existing raw output with the current and block-level parsers."""

    try:
        parse_chandra_table_html(raw_html)
        current = {"accepted": True, "error": None}
    except ValueError as error:
        current = {"accepted": False, "error": str(error)}
    layout = split_layout_blocks(raw_html)
    tables: list[dict[str, Any]] = []
    context: list[dict[str, Any]] = []
    other_labels: list[str] = []
    for index, block in enumerate(layout["blocks"]):
        is_table = block["label"] in TABLE_BLOCK_LABELS or block["table_tag_count"]
        if not is_table:
            if block["label"] in CONTEXT_BLOCK_LABELS and block["text"]:
                context.append({"index": index, "label": block["label"], "text": block["text"]})
            other_labels.append(str(block["label"]))
            continue
        entry: dict[str, Any] = {
            "index": index, "label": block["label"], "bbox": block["bbox"],
            "complete": block["complete"], "table_tag_count": block["table_tag_count"],
        }
        try:
            parsed = parse_chandra_table_html(block["html"])
            entry.update({
                "rows": parsed["row_count"], "columns": parsed["column_count"],
                "normalizer_flags": table_normalizer_flags(parsed), "error": None,
            })
        except ValueError as error:
            entry.update({"rows": None, "columns": None, "normalizer_flags": [], "error": str(error)})
        tables.append(entry)
    if any(not block["complete"] for block in layout["blocks"]) or layout["unmatched_closing_divs"]:
        status = "incomplete_output"
    elif not tables:
        status = "no_table_output"
    elif any(entry["error"] for entry in tables):
        status = "block_parse_error"
    else:
        status = "single_table" if len(tables) == 1 else "multi_table"
    return {
        "current_parser": current,
        "offline_status": status,
        "table_blocks": tables,
        "context_blocks": context,
        "other_block_labels": sorted(set(other_labels)),
        "text_outside_blocks": layout["text_outside_blocks"],
    }


def inference_outcome(result: dict[str, Any] | None) -> dict[str, Any]:
    """Separate model/transport outcomes from later parser rejections."""

    if not result:
        return {"status": "missing_result", "requests": 0, "redundant_parse_retries": 0}
    attempts = result.get("attempts") or []
    finish = [
        ((attempt.get("raw_response") or {}).get("choices") or [{}])[0].get("finish_reason")
        for attempt in attempts
    ]
    errors = [str(attempt.get("error") or "") for attempt in attempts]
    parse_rejections = [
        index for index, (reason, error) in enumerate(zip(finish, errors))
        if reason in {"stop", "eos_token"} and error.startswith("ValueError")
    ]
    if result.get("status") == "success":
        status = "success"
    elif any("truncated" in error for error in errors):
        status = "truncated"
    elif parse_rejections and len(parse_rejections) == len(attempts):
        status = "complete_output_rejected_by_parser"
    else:
        status = "request_failure"
    return {
        "status": status,
        "requests": len(attempts),
        "finish_reasons": finish,
        "completion_tokens": [
            ((attempt.get("raw_response") or {}).get("usage") or {}).get("completion_tokens")
            for attempt in attempts
        ],
        "redundant_parse_retries": max(len(parse_rejections) - 1, 0),
    }


def widget_overlap(source_run: Path, task: dict[str, Any]) -> int:
    """Count native form widgets intersecting the table box on its page."""

    path = source_run / "pymupdf_inspection.json"
    if not path.is_file():
        return 0
    left, top, right, bottom = task["crop"]["original_box"]
    count = 0
    for widget in read_json(path).get("widgets") or []:
        box = widget.get("bbox")
        if int(widget.get("page_number") or 0) != int(task["page_number"]) or not box:
            continue
        if box[0] < right and left < box[2] and box[1] < bottom and top < box[3]:
            count += 1
    return count


def low_confidence_words(tsv_path: Path) -> list[str]:
    """Return Tesseract words that currently mark the whole evidence uncertain."""

    if not tsv_path.is_file() or not tsv_path.read_text(encoding="utf-8").strip():
        return []
    words: list[str] = []
    for row in csv.DictReader(io.StringIO(tsv_path.read_text(encoding="utf-8")), delimiter="\t"):
        text = str(row.get("text") or "").strip()
        try:
            confidence = float(row.get("conf") or -1)
        except ValueError:
            continue
        if text and confidence < 60:
            words.append(text)
    return words


def demote_full_width_thead(candidate: dict[str, Any]) -> dict[str, Any]:
    """Counterfactual normalizer: a lone full-width header row is a section."""

    value = copy.deepcopy(candidate)
    width = int(value.get("column_count", 0))
    cells = value.get("cells") or []
    owners = Counter(
        row for cell in cells
        for row in range(int(cell["row_start"]), int(cell["row_end"]))
    )
    for cell in cells:
        if (
            cell.get("is_column_header") and width > 1
            and int(cell["column_start"]) == 0 and int(cell["column_end"]) == width
            and int(cell["row_span"]) == 1 and owners[int(cell["row_start"])] == 1
        ):
            cell["is_column_header"] = False
            cell["is_row_header"] = False
            cell["is_row_section"] = True
    value["quality"] = evaluate_table_quality(value)
    return value


def _column_header_tokens(table: dict[str, Any]) -> Counter[str]:
    return Counter(
        token for cell in table.get("cells") or [] if cell.get("is_column_header")
        for token in normalize_tokens(str(cell.get("text") or ""))
    )


def _section_tokens(table: dict[str, Any]) -> Counter[str]:
    return Counter(token for section in _sections(table) for token in section.split())


def _moved_between_non_empty_headers(original: dict[str, Any], candidate: dict[str, Any]) -> bool:
    original_paths = _value_header_paths(original)
    candidate_paths = _value_header_paths(candidate)
    for value, paths in original_paths.items():
        if value not in candidate_paths:
            continue
        before = {path for path in paths if path}
        after = {path for path in candidate_paths[value] if path}
        if before and before != after:
            return True
    return False


def counterfactual_reasons(
    original: dict[str, Any],
    candidate: dict[str, Any],
    task: dict[str, Any],
    result: dict[str, Any] | None,
    evidence: dict[str, Any] | None,
    identity: dict[str, Any],
    fixes: set[str],
) -> list[str]:
    """Apply only the named proposed gate changes; every other gate is unchanged."""

    unknown = fixes - set(FIXES_5B1)
    if unknown:
        raise ValueError(f"Unknown counterfactual fixes: {sorted(unknown)}")
    if "normalizer_full_width_thead" in fixes:
        candidate = demote_full_width_thead(candidate)
    reasons = list(TableRecoveryComparator().compare(
        original, candidate, task, result, evidence, identity
    )["reasons"])

    def drop(reason: str) -> None:
        if reason in reasons:
            reasons.remove(reason)

    source = Counter((evidence or {}).get("grounded_tokens") or {})
    if "evidence_global_veto_removed" in fixes and source and not (
        (evidence or {}).get("tesseract_error") and not (evidence or {}).get("native_tokens")
    ):
        drop("missing_or_uncertain_source_evidence")
    if "token_loss_grounded_only" in fixes:
        if not ((table_tokens(original) & source) - table_tokens(candidate)):
            drop("source_token_loss_relative_to_original")
    if "header_column_tokens" in fixes:
        available = _column_header_tokens(candidate) + _section_tokens(candidate)
        if not (_column_header_tokens(original) - available):
            drop("header_loss_or_rearrangement")
    if "header_restoration_not_move" in fixes:
        if not _moved_between_non_empty_headers(original, candidate):
            drop("shared_value_moved_beneath_different_header")
    return reasons


def load_labels(path: Path) -> dict[str, dict[str, Any]]:
    """Load two-axis review labels, validating every field against its enum."""

    value = read_json(path)
    if value.get("schema_version") != LABELS_SCHEMA_VERSION:
        raise ValueError("Unsupported review label schema")
    enums = value["enums"]
    labels = {}
    for item in value["labels"]:
        for field, allowed in enums.items():
            if item.get(field) not in allowed:
                raise ValueError(f"Invalid {field} for {item['case_id']}: {item.get(field)}")
        if item["review_category"] not in HUMAN_CATEGORIES:
            raise ValueError(f"Unknown review category for {item['case_id']}")
        confirmed = item["review_status"] == "human_confirmed"
        labels[item["identity_sha256"]] = {
            "case_id": item["case_id"],
            "group": item["group"],
            "category": item["review_category"],
            "raw_model_output": item["raw_model_output"],
            "normalized_candidate": item["normalized_candidate"],
            "downstream_failure_stage": item["downstream_failure_stage"],
            "routing_issue": item["routing_issue"],
            "expected_recommendation": item["expected_recommendation"],
            "confidence": item.get("confidence"),
            "source": "human" if confirmed else "provisional_artifact_audit",
        }
    return labels


def review_failure_stage(label: dict[str, Any]) -> str | None:
    """Attribute a failure to routing, the model, or the downstream stage that broke good output."""

    if label["routing_issue"]:
        return "routing"
    if label["raw_model_output"] == "model_failure":
        return "model"
    return label["downstream_failure_stage"]


def decision_metrics(rows: list[tuple[str, str | None]]) -> dict[str, Any]:
    """Score (recommendation, expected) pairs; 'either' accepts are neutral."""

    counts = Counter()
    for recommendation, expected in rows:
        if expected is None:
            counts["unlabeled"] += 1
        elif recommendation == "chandra":
            counts[{"chandra": "true_accepts", "original": "false_accepts", "either": "neutral_accepts"}[expected]] += 1
        else:
            counts["false_rejects" if expected == "chandra" else "true_rejects"] += 1
    true_accepts, false_accepts = counts["true_accepts"], counts["false_accepts"]
    false_rejects = counts["false_rejects"]
    return {
        **{key: counts[key] for key in (
            "true_accepts", "false_accepts", "neutral_accepts",
            "true_rejects", "false_rejects", "unlabeled",
        )},
        "recommend_chandra": sum(item[0] == "chandra" for item in rows),
        "recommend_original": sum(item[0] != "chandra" for item in rows),
        "recovery_precision": (
            round(true_accepts / (true_accepts + false_accepts), 4)
            if true_accepts + false_accepts else None
        ),
        "recovery_recall": (
            round(true_accepts / (true_accepts + false_rejects), 4)
            if true_accepts + false_rejects else None
        ),
    }


def failure_stages(case: dict[str, Any]) -> list[str]:
    """Order automated failure stages from root cause to final gate."""

    stages = []
    routing = case["routing_signals"]
    if routing["widgets_in_table"] or routing["blank_template_output"]:
        stages.append("routing")
    if case["inference"]["status"] not in {"success", "complete_output_rejected_by_parser"}:
        stages.append("model")
    elif case["inference"]["status"] == "complete_output_rejected_by_parser":
        stages.append("parser")
    if case["reparse"]["context_blocks"] and case["candidate_available"]:
        stages.append("parser")
    if set(case["candidate_normalizer_flags"]) & {"full_width_thead_header", "single_column_table"}:
        stages.append("normalizer")
    if case["candidate_available"] and case["recorded"]["recommendation"] == "original":
        stages.append("comparator")
    return list(dict.fromkeys(stages))


def fixture_cells(rows: list[list[Any]]) -> list[dict[str, Any]]:
    return [{
        "text": text, "row_start": row_start, "row_end": row_end,
        "column_start": column_start, "column_end": column_end,
        "row_span": row_end - row_start, "column_span": column_end - column_start,
        "is_column_header": role == "column_header",
        "is_row_header": role == "row_header",
        "is_row_section": role == "row_section",
    } for text, row_start, row_end, column_start, column_end, role in rows]


def fixture_table(value: dict[str, Any], cells: list[dict[str, Any]]) -> dict[str, Any]:
    table = {
        "table_id": "fixture", "page_number": 1,
        "source": {"system": "fixture", "self_ref": "#/tables/0"},
        "bounding_boxes": [{
            "left": 0, "top": 0, "right": 100, "bottom": 100,
            "page_number": 1, "coordinate_origin": "TOPLEFT",
        }],
        "row_count": value["row_count"], "column_count": value["column_count"],
        "cells": cells,
    }
    table["quality"] = evaluate_table_quality(table)
    return table


def synthetic_tsv(lines: list[str]) -> str:
    """Render confident one-line-per-row Tesseract TSV for fixture evidence."""

    header = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
    rows = [header]
    for line_number, line in enumerate(lines, start=1):
        for word_number, word in enumerate(line.split(), start=1):
            rows.append(f"5\t1\t1\t1\t{line_number}\t{word_number}\t0\t0\t1\t1\t95\t{word}")
    return "\n".join(rows) + "\n"


def evaluate_safety_fixtures() -> list[dict[str, Any]]:
    """Run every Granite fixture through the current and 5B-1 counterfactual gates."""

    cases: list[tuple[str, dict[str, Any], dict[str, Any], list[str], str, list[str]]] = []
    legacy = read_json(GRANITE_PATH)
    cases.append((
        "granite_false_accept", legacy["original"], legacy["candidate"],
        legacy["original"]["cells"], legacy["evidence_text"], [],
    ))
    structure = read_json(GRANITE_STRUCTURE_PATH)
    original_cells = fixture_cells(structure["original"]["cells"])
    for variant in structure["variants"]:
        cases.append((
            variant["name"], structure["original"], variant["candidate"],
            original_cells, structure["evidence_text"], structure["evidence_lines"],
        ))
    outcomes = []
    for name, original_value, candidate_value, original_cells_value, text, lines in cases:
        original = fixture_table(original_value, copy.deepcopy(original_cells_value))
        candidate_cells = candidate_value["cells"]
        if candidate_cells and isinstance(candidate_cells[0], list):
            candidate_cells = fixture_cells(candidate_cells)
        candidate = fixture_table(candidate_value, copy.deepcopy(candidate_cells))
        identity = table_source_identity(original, "a" * 64, 1)
        task = {"source_identity": identity}
        result = {"status": "success", "source_identity": identity}
        evidences = {"flat_text": evidence_from_sources([{"text": text}], "")}
        if lines:
            evidences["confident_tsv_lines"] = evidence_from_sources([], synthetic_tsv(lines))
        for evidence_name, evidence in evidences.items():
            current = TableRecoveryComparator().compare(
                original, candidate, task, result, evidence, identity
            )["reasons"]
            proposed = counterfactual_reasons(
                original, candidate, task, result, evidence, identity, set(FIXES_5B1)
            )
            outcomes.append({
                "fixture": name, "evidence": evidence_name,
                "current_reasons": current, "stage5b1_reasons": proposed,
                "current_rejected": bool(current), "stage5b1_rejected": bool(proposed),
            })
    return outcomes


def build_taxonomy(root: Path, labels_path: Path = LABELS_PATH) -> dict[str, Any]:
    """Rebuild the complete offline taxonomy from benchmark artifacts."""

    labels = load_labels(labels_path)
    reconciliation = {
        row["identity"]["identity_sha256"]: row
        for row in read_json(root / "reconciliation_report.json")["cases"]
    }
    cases = []
    for prepared in read_json(root / "cases.json")["cases"]:
        task = prepared["task"]
        digest = task["source_identity"]["identity_sha256"]
        case_id = Path(task["output_folder"]).name
        row = reconciliation[digest]
        label = labels.get(digest)
        if label is None or label["case_id"] != case_id:
            raise ValueError(f"Missing or mismatched review label for {case_id}")
        result_path = Path(task["output_folder"]) / "result.json"
        result = read_json(result_path) if result_path.is_file() else None
        raw_path = Path(task["output_folder"]) / "raw.html"
        raw = raw_path.read_text(encoding="utf-8") if raw_path.is_file() else ""
        evidence = read_json(Path(task["evidence_file"]))
        original, candidate = row["original"], row["candidate"]
        group = "control" if original["quality"]["status"] == "accept" else "weak"
        if group != label["group"]:
            raise ValueError(f"Review label group differs from Stage 4 quality for {case_id}")
        identity = task["source_identity"]
        current_identity = table_source_identity(
            original, str(identity.get("document_sha256") or ""),
            int(identity.get("page_table_number") or 0),
            original_self_ref=str(identity.get("original_docling_self_ref") or ""),
            final_self_ref=str((original.get("source") or {}).get("self_ref") or ""),
        )
        reparse = reparse_output(raw)
        recorded_reasons = row["comparison"]["reasons"]
        rerun_reasons = TableRecoveryComparator().compare(
            original, candidate, task, result, evidence, current_identity
        )["reasons"]
        counterfactual: dict[str, Any] = {}
        if candidate is not None:
            for fix in FIXES_5B1:
                counterfactual[fix] = counterfactual_reasons(
                    original, candidate, task, result, evidence, current_identity, {fix}
                )
            counterfactual["all_5b1"] = counterfactual_reasons(
                original, candidate, task, result, evidence, current_identity, set(FIXES_5B1)
            )
        candidate_flags: list[str] = []
        if candidate is not None and reparse["table_blocks"]:
            candidate_flags = sorted({
                flag for block in reparse["table_blocks"] for flag in block["normalizer_flags"]
            })
        low_words = low_confidence_words(Path(task["evidence_file"]).with_suffix(".tsv"))
        signals = original["quality"]["signals"]
        case = {
            "case_id": case_id,
            "identity_sha256": digest,
            "group": group,
            "control_label": prepared.get("control_label"),
            "stage4_quality": original["quality"]["status"],
            "stage4_reasons": original["quality"]["reasons"],
            "original_shape": [original["row_count"], original["column_count"]],
            "candidate_shape": (
                [candidate["row_count"], candidate["column_count"]] if candidate else None
            ),
            "candidate_available": candidate is not None,
            "inference": inference_outcome(result),
            "reparse": reparse,
            "candidate_normalizer_flags": candidate_flags,
            "routing_signals": {
                "widgets_in_table": widget_overlap(Path(prepared["source_run"]), task),
                "original_has_no_data_rows": int(signals.get("data_row_count", 0)) == 0,
                "blank_template_output": any(
                    "blank_template_output" in block["normalizer_flags"]
                    for block in reparse["table_blocks"]
                ),
            },
            "evidence": {
                "native_tokens": len(evidence.get("native_tokens") or []),
                "tesseract_tokens": len(evidence.get("tesseract_tokens") or []),
                "tesseract_low_confidence_words": len(low_words),
                "tesseract_low_confidence_words_without_tokens": sum(
                    not normalize_tokens(word) for word in low_words
                ),
                "tesseract_uncertain": bool(evidence.get("tesseract_uncertain")),
            },
            "recorded": {
                "result_status": (result or {}).get("status"),
                "recommendation": row["comparison"]["recommendation"],
                "reasons": recorded_reasons,
                "rerun_reasons_match": rerun_reasons == recorded_reasons,
            },
            "counterfactual_5b1": counterfactual,
            "review": label,
        }
        case["automated_failure_stages"] = failure_stages(case)
        case["review_failure_stage"] = review_failure_stage(label)
        cases.append(case)
    return {
        "schema_version": TAXONOMY_SCHEMA_VERSION,
        "benchmark_root": str(root),
        "labels_file": str(labels_path),
        "label_sources": dict(Counter(case["review"]["source"] for case in cases)),
        "fixes_5b1": list(FIXES_5B1),
        "summary": {
            group: summarize([case for case in cases if group == "all" or case["group"] == group])
            for group in ("weak", "control", "all")
        },
        "fix_effects": fix_effects(cases),
        "safety_fixtures": evaluate_safety_fixtures(),
        "cases": cases,
    }


def summarize(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate one benchmark group without mixing weak tables and controls."""

    parsed = [case for case in cases if case["candidate_available"]]

    def proposed(case: dict[str, Any]) -> str:
        if not case["candidate_available"]:
            return "original"
        return "original" if case["counterfactual_5b1"]["all_5b1"] else "chandra"

    return {
        "cases": len(cases),
        "inference": dict(Counter(case["inference"]["status"] for case in cases)),
        "model_complete_outputs": sum(
            case["inference"]["status"] in {"success", "complete_output_rejected_by_parser"}
            for case in cases
        ),
        "recorded_parse_success": len(parsed),
        "offline_reparse": dict(Counter(case["reparse"]["offline_status"] for case in cases)),
        "parser_policy_failures": sum(
            case["inference"]["status"] == "complete_output_rejected_by_parser"
            and case["reparse"]["offline_status"] in {"single_table", "multi_table"}
            for case in cases
        ),
        "context_blocks_dropped": sum(bool(case["reparse"]["context_blocks"]) for case in parsed),
        "normalizer_flags": dict(Counter(
            flag for case in parsed for flag in case["candidate_normalizer_flags"]
        )),
        "routing": {
            "widgets_in_table": sum(bool(case["routing_signals"]["widgets_in_table"]) for case in cases),
            "blank_template_output": sum(case["routing_signals"]["blank_template_output"] for case in cases),
        },
        "evidence_uncertain": sum(case["evidence"]["tesseract_uncertain"] for case in cases),
        "evidence_uncertain_only_from_tokenless_words": sum(
            case["evidence"]["tesseract_uncertain"]
            and case["evidence"]["tesseract_low_confidence_words"]
            == case["evidence"]["tesseract_low_confidence_words_without_tokens"] > 0
            for case in cases
        ),
        "redundant_parse_retries": sum(case["inference"]["redundant_parse_retries"] for case in cases),
        "rerun_reasons_match": sum(case["recorded"]["rerun_reasons_match"] for case in cases),
        "automated_primary_stage": dict(Counter(
            (case["automated_failure_stages"] or ["none"])[0] for case in cases
        )),
        "review_categories": dict(Counter(case["review"]["category"] for case in cases)),
        "review_failure_stage": dict(Counter(
            str(case["review_failure_stage"]) for case in cases
        )),
        "rejection_reasons": dict(Counter(
            reason for case in parsed for reason in case["recorded"]["reasons"]
        ).most_common()),
        "decisions_recorded": decision_metrics([
            (case["recorded"]["recommendation"], case["review"]["expected_recommendation"])
            for case in cases
        ]),
        "decisions_counterfactual_5b1": decision_metrics([
            (proposed(case), case["review"]["expected_recommendation"]) for case in cases
        ]),
    }


def fix_effects(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Report exactly which reasons each proposed fix removes, per case."""

    effects: dict[str, Any] = {}
    for fix in (*FIXES_5B1, "all_5b1"):
        changed = []
        for case in cases:
            if not case["candidate_available"]:
                continue
            after = case["counterfactual_5b1"][fix]
            before = case["recorded"]["reasons"]
            if after != before:
                changed.append({
                    "case_id": case["case_id"], "group": case["group"],
                    "removed": [reason for reason in before if reason not in after],
                    "added": [reason for reason in after if reason not in before],
                    "remaining": after,
                    "becomes_recommend_chandra": not after,
                    "expected_recommendation": case["review"]["expected_recommendation"],
                })
        effects[fix] = changed
    return effects


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=LABELS_PATH)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.benchmark_root.resolve(strict=True)
    taxonomy = build_taxonomy(root, args.labels)
    output = args.output or root / "stage5b1_taxonomy.json"
    output.write_text(json.dumps(taxonomy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "label_sources": taxonomy["label_sources"],
        "summary": taxonomy["summary"],
        "safety_fixtures_rejected": all(
            item["current_rejected"] and item["stage5b1_rejected"]
            for item in taxonomy["safety_fixtures"]
        ),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
