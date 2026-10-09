"""Conservative, evidence-based coverage, separate from processing completion.

No routing or extraction decisions are made here. Counts explain representation;
no character threshold certifies content. Unknown means adequacy is unproven.
"""
from __future__ import annotations

import copy
from collections import Counter
from typing import Any

from canonical_training import training_visual_description

COVERAGE_VERSION = "content-coverage-1.0"
CONTENT_STATUSES = {"complete", "partial", "missing", "unknown", "not_applicable"}
EXECUTION_STATUSES = {"complete", "partial", "failed", "not_requested"}


def error_category(error: str | None) -> str | None:
    """Classify only directly evidenced failures, leaving ambiguous errors unknown."""
    text = str(error or "").lower()
    if not text:
        return None
    if any(s in text for s in ("http", "urlerror", "connection", "timeout", "timed out", "server")):
        return "infrastructure"
    if any(s in text for s in ("truncat", "repetition", "refusal", "empty", "parse", "description", "csv", "finish reason")):
        return "output_validation"
    return "unknown"


def compact_model_evidence(result: dict[str, Any], kind: str) -> dict[str, Any]:
    """Explicit allowlist: no prompts, endpoint credentials, HTML or image bytes."""
    attempts = result.get("attempts") or result.get("model_requests") or []
    last = attempts[-1] if attempts else {}
    error = result.get("error") or last.get("error") or last.get("validation_error")
    if not error and last.get("status") == "repetition":
        error = "pathological repetition"
    evidence = {
        "execution_status": result.get("status", "missing"),
        "output_quality": result.get("output_quality"),
        "warnings": [{"code": w.get("code"), "detail": str(w.get("detail") or "")[:512]}
                     for w in result.get("output_warnings", [])],
        "attempt_count": len(attempts) if kind == "chandra" else result.get("worker_attempt_count", 1 if result else 0),
        "request_count": len(result.get("model_requests") or []) if kind == "granite" else len(attempts),
        "error_category": error_category(error),
        "error": str(error)[:512] if error else None,
        "retryable": result.get("retryable"),
        "validation": result.get("output_validation") if kind == "chandra" else result.get("description_validation"),
        "attempts": [{key: a.get(key) for key in (
            "status", "finish_reason", "http_outcome", "retryable", "error", "validation_error"
        ) if a.get(key) is not None} for a in attempts[-4:]],
    }
    for attempt in evidence["attempts"]:
        for key in ("error", "validation_error"):
            if key in attempt:
                attempt[key] = str(attempt[key])[:512]
    if kind == "granite":
        evidence["worker_attempts"] = result.get("worker_attempts", [])[-3:]
    if kind == "chandra":
        parsed = str(result.get("parsed_markdown") or "")
        evidence["parsed_characters"] = len(parsed)
        # Bounded rejected/partial diagnostic text never automatically enters training.
        if result.get("status") != "success" or result.get("output_quality") == "partial":
            evidence["parsed_excerpt"] = parsed[:2000]
            evidence["parsed_excerpt_truncated"] = len(parsed) > 2000
    else:
        for key in ("description_status", "description_failure_reason", "structured_data_status",
                    "structured_data_failure_reason", "response_language_validation",
                    "rejected_description_excerpt", "rejected_description_characters"):
            evidence[key] = result.get(key)
    return evidence


def aggregate_content(statuses: list[str]) -> str:
    applicable = [s for s in statuses if s != "not_applicable"]
    if not applicable:
        return "not_applicable"
    if all(s == "complete" for s in applicable):
        return "complete"
    if all(s == "missing" for s in applicable):
        return "missing"
    if "missing" in applicable or "partial" in applicable:
        return "partial"
    return "unknown"


def aggregate_execution(statuses: list[str]) -> str:
    if not statuses:
        return "not_requested"
    success = sum(s == "success" for s in statuses)
    return "complete" if success == len(statuses) else "failed" if not success else "partial"


def build_coverage(document: dict[str, Any]) -> dict[str, Any]:
    """Attach explainable page/visual coverage after final training decisions."""
    elements = document.get("elements", [])
    metadata = document.get("training_text_metadata", {})
    by_page = metadata.get("pages", {})
    visuals = document.get("visuals", [])
    execution = []
    visual_statuses, data_statuses = [], []
    for visual in visuals:
        rep = visual.setdefault("representation", {})
        informative = not visual.get("excluded")
        # Unclassified/table-like full-page images are not proven decorative.
        description = visual.get("description") or {}
        linked = any(e.get("visual_id") == visual["visual_id"] for e in elements)
        serialized = any(e.get("visual_id") == visual["visual_id"] and e.get("training", {}).get("characters", 0) > 0 for e in elements)
        if description.get("source") == "chandra":
            rep["description_source"] = "chandra"
            rep["description_status"] = "complete" if linked else "missing"
        elif rep.get("description_status") == "complete" and (not linked or not description):
            rep["description_status"] = "missing"
            rep["description_failure_reason"] = "description_not_represented"
        rep["textually_represented"] = bool(description and linked)
        rep["description_serialized"] = bool(serialized and training_visual_description(visual).get("summary"))
        rep["image_available"] = bool(visual.get("image_available") or visual.get("asset"))
        # Validators establish publication eligibility, not semantic faithfulness.
        rep["core_status"] = "unknown" if informative else "not_applicable"
        rep["core_reason"] = "visual_semantic_coverage_unverified" if informative else "excluded_or_noninformative"
        if informative:
            desc_status = rep.get("description_status", "missing")
            visual_statuses.append("complete" if desc_status == "complete" else "missing")
        if visual.get("granite_task_type") == "chart" and visual.get("granite", {}).get("status") != "not_routed":
            data_statuses.append("complete" if rep.get("structured_data_status") == "complete" else "missing")
        g = visual.get("granite") or {}
        if g.get("status") and g["status"] != "not_routed":
            execution.append((g.get("evidence") or {}).get("execution_status", "missing"))

    for page in document.get("pages", []):
        pn = page["page_number"]
        stats = by_page.get(str(pn), {})
        quality = stats.get("prose_quality", {})
        es = [e for e in elements if e.get("page_number") == pn]
        included = [e for e in es if e.get("training", {}).get("characters", 0) > 0]
        # Retained canonical descriptions count as textual representation even
        # when their training publication is withheld. Counts still measure
        # actual serialization; this never certifies visual semantics.
        represented = bool(included) or any(
            v.get("page_number") == pn and v["representation"]["textually_represented"]
            and not v.get("excluded") for v in visuals
        )
        tables = [t for t in document.get("tables", []) if t.get("page_number") == pn]
        forms = [f for f in document.get("forms", []) if f.get("page_number") == pn]
        pv = [v for v in visuals if v.get("page_number") == pn and v["representation"]["core_status"] != "not_applicable"]
        evidence = page.get("coverage_evidence") or {}
        reasons = []
        status = "complete" if represented else "missing"
        if evidence.get("blank_confirmed") and not represented and not pv and not tables and not forms:
            status = "not_applicable"
            reasons.append("routing_confirmed_blank")
        elif not represented:
            reasons.append("no_serialized_content")
            if page.get("page_class") == "blank_or_photograph_only" and not evidence.get("blank_confirmed"):
                status = "unknown"
                reasons.append("excluded_content_not_proven_blank")
        if represented and quality.get("page_failure"):
            status = "partial"
            reasons.append("serializer_prose_quality_failure")
        elif represented and quality.get("removed_line_count", 0):
            status = "unknown"
            reasons.append("prose_cleaning_removed_content")
        for table in tables:
            tq = (table.get("quality") or {}).get("status")
            if tq != "accept":
                status = "partial" if represented else "missing"
                reasons.append("table_quality_" + str(tq or "unknown"))
        if any(not (f.get("uncertainty") or {}).get("structure_reliable") for f in forms):
            if represented and status == "complete":
                status = "unknown"
            reasons.append("form_relationships_unverified")
        chandra = page.get("chandra") or {}
        if chandra.get("routed"):
            execution.append((chandra.get("evidence") or {}).get("execution_status", chandra.get("result_status", "missing")))
            if not chandra.get("accepted"):
                if represented and status == "complete":
                    status = "unknown"
                reasons.append("specialized_replacement_unavailable_fallback_adequacy_unverified")
            if evidence.get("formula_expected") and not any(e.get("kind") == "formula" for e in included):
                status = "partial" if represented else "missing"
                reasons.append("expected_formula_not_represented")
            reconciliation = chandra.get("reconciliation") or {}
            if reconciliation.get("status") == "merge_partial":
                if represented and status == "complete":
                    status = "unknown"
                reasons.append("model_layout_reconciliation_partial")
        if pv:
            if not represented:
                status = "missing"
                reasons.append("informative_visual_without_textual_representation")
            elif status == "complete":
                status = "unknown"
            reasons.append("visual_semantic_coverage_unverified")
        if represented and not chandra.get("accepted") and page.get("is_scanned_candidate") and not chandra.get("routed") and any(e.get("kind") in {"text", "heading", "list_item"} for e in included):
            # Passing the existing Tesseract gate is evidence; absent gate is uncertainty.
            if (evidence.get("tesseract_acceptance") or {}).get("accepted") is not True and status == "complete":
                status = "unknown"
                reasons.append("ocr_adequacy_not_established")
        page["coverage"] = {
            "core_content_status": status, "reasons": list(dict.fromkeys(reasons)),
            "authoritative_source": page.get("final_text_source"),
            "serialized_element_characters": stats.get("serialized_element_characters", 0),
            "characters_by_kind": stats.get("characters_by_kind", {}),
            "prose_quality": quality,
            "table_statuses": dict(Counter((t.get("quality") or {}).get("status", "unknown") for t in tables)),
            "reliable_forms": sum(bool((f.get("uncertainty") or {}).get("structure_reliable")) for f in forms),
            "visuals_textually_represented": sum(v["representation"]["textually_represented"] for v in pv),
        }
    statuses = [p["coverage"]["core_content_status"] for p in document.get("pages", [])]
    core = aggregate_content(statuses) if statuses else "unknown"
    if document.get("assembly", {}).get("fatal_errors"):
        core = "missing"
    return {
        "version": COVERAGE_VERSION, "structural_status": "valid",
        "core_content_status": core,
        "visual_description_status": aggregate_content(visual_statuses),
        "structured_data_status": aggregate_content(data_statuses),
        "model_execution_status": aggregate_execution(execution),
        "page_status_counts": dict(Counter(statuses)),
    }


def validate_coverage(document: dict[str, Any]) -> list[str]:
    """Coverage consistency supplements, never replaces structural invariants."""
    coverage = document.get("coverage") or {}
    errors = []
    if coverage.get("version") != COVERAGE_VERSION or coverage.get("structural_status") != "valid":
        errors.append("invalid coverage version/structural status")
    for key in ("core_content_status", "visual_description_status", "structured_data_status"):
        if coverage.get(key) not in CONTENT_STATUSES:
            errors.append(f"invalid coverage {key}")
    if coverage.get("model_execution_status") not in EXECUTION_STATUSES:
        errors.append("invalid model execution status")
    statuses = [(p.get("coverage") or {}).get("core_content_status") for p in document.get("pages", [])]
    if any(s not in CONTENT_STATUSES for s in statuses):
        errors.append("invalid page coverage status")
    if document.get("page_count") != len(document.get("pages", [])):
        errors.append("page count differs from coverage pages")
    if coverage.get("page_status_counts") != dict(Counter(statuses)):
        errors.append("coverage page counts disagree")
    expected = "missing" if document.get("assembly", {}).get("fatal_errors") else aggregate_content(statuses) if statuses else "unknown"
    if coverage.get("core_content_status") != expected:
        errors.append("document core coverage disagrees with pages")
    checked_document = copy.deepcopy(document)
    derived = build_coverage(checked_document)
    for page, checked in zip(document.get("pages", []), checked_document.get("pages", [])):
        if page.get("coverage") != checked.get("coverage"):
            errors.append(f"page {page.get('page_number')} coverage disagrees with retained evidence")
    for key in ("core_content_status", "visual_description_status", "structured_data_status", "model_execution_status"):
        if coverage.get(key) != derived[key]:
            errors.append(f"document {key} disagrees with component evidence")
    if coverage.get("core_content_status") == "complete" and not str(document.get("training_text") or "").strip():
        errors.append("core complete cannot have empty training text")
    return errors
