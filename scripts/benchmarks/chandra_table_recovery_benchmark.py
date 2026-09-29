"""Prepare, reconcile, and report the Stage 5 Chandra table benchmark."""

from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FINAL = PROJECT_ROOT / "scripts" / "text-extraction" / "document-routing" / "final"
sys.path.insert(0, str(FINAL))

from canonical_document import (  # noqa: E402
    build_canonical_tables,
    evaluate_table_quality,
    serialize_canonical_table,
)
from table_recovery import (  # noqa: E402
    PARSED_TABLE_STATUSES,
    TableRecoveryComparator,
    build_shadow_tasks,
    candidate_table,
    collect_table_evidence,
    review_candidate_parts,
    table_recovery_result_fields,
    table_source_identity,
)


CONTROL_PATH = PROJECT_ROOT / "data" / "evaluation" / "chandra_table_recovery_controls.json"
FALSE_ACCEPT_PATH = (
    PROJECT_ROOT / "data" / "fixtures" /
    "chandra_table_recovery_granite_false_accept.json"
)
STRUCTURE_ONLY_PATH = (
    PROJECT_ROOT / "data" / "fixtures" /
    "chandra_table_recovery_granite_structure_only.json"
)
GEOMETRY_FIXTURE_PATH = (
    PROJECT_ROOT / "data" / "fixtures" /
    "chandra_table_recovery_granite_geometry.json"
)
EVIDENCE_1_1_FOLDER = Path("artifacts") / "evidence-1.1"
EVIDENCE_1_2_FOLDER = Path("artifacts") / "evidence-1.2"
STAGE5B1_RECONCILIATION = "stage5b1_reconciliation.json"
STAGE5B2_GEOMETRY_REPLAY = "stage5b2_geometry_replay.json"
# Messages raised by the Stage 5 in-loop table parser; anything else is inference.
TABLE_PARSE_ERROR_PREFIXES = (
    "ValueError: Chandra output must contain",
    "ValueError: Chandra output does not contain",
    "ValueError: Chandra table",
    "ValueError: Table spans",
    "ValueError: Nested table rows",
    "ValueError: Malformed table cell",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def source_pdf_for_run(run: Path, manifest: dict[str, Any]) -> Path:
    copied = run / str(manifest.get("source_pdf_copy") or "source.pdf")
    if copied.is_file():
        return copied
    source = Path(str(manifest.get("source_pdf") or ""))
    if source.is_file():
        return source
    raise FileNotFoundError(f"No source PDF for {run}")


def discover_run_manifests(source_root: Path) -> list[Path]:
    """Return finalized immediate sample runs from the approved benchmark."""

    # The root also contains smoke runs and incomplete sample attempts. Stage 4
    # evaluated only finalized sample runs, which form the 103-table corpus.
    manifests = sorted(source_root.glob("sample_*/routing_manifest.json"))
    return [
        manifest
        for manifest in manifests
        if (manifest.parent / "canonical_document.json").is_file()
    ]


def inventory(source_root: Path) -> list[dict[str, Any]]:
    """Read Stage 3/4 runs and deduplicate exact table occurrences."""

    records: dict[tuple[str, int, int], dict[str, Any]] = {}
    for manifest_path in discover_run_manifests(source_root):
        run = manifest_path.parent
        document_path = run / "document.json"
        if not document_path.is_file():
            continue
        manifest = read_json(manifest_path)
        pdf = source_pdf_for_run(run, manifest)
        document = read_json(document_path)
        tables, _references = build_canonical_tables(document)
        digest = __import__("hashlib").sha256(pdf.read_bytes()).hexdigest()
        page_counts: dict[int, int] = defaultdict(int)
        for table in tables:
            page = int(table.get("page_number", 0) or 0)
            page_counts[page] += 1
            identity = table_source_identity(table, digest, page_counts[page])
            key = (digest, page, page_counts[page])
            if key in records:
                continue
            records[key] = {
                "run": str(run), "run_name": run.name, "source_pdf": str(pdf),
                "table": table, "source_identity": identity,
            }
    return sorted(records.values(), key=lambda item: item["source_identity"]["identity_sha256"])


def selector_matches(item: dict[str, Any], selector: dict[str, Any]) -> bool:
    """Return whether a benchmark record satisfies a control selector."""

    identity = item["source_identity"]
    if selector.get("run_name") and item["run_name"] != selector["run_name"]:
        return False
    if selector.get("source_contains") and selector["source_contains"].casefold() not in (item["run_name"] + " " + item["source_pdf"]).casefold():
        return False
    if selector.get("source_text_contains") and selector["source_text_contains"].casefold() not in serialize_canonical_table(item["table"]).casefold():
        return False
    if selector.get("page_number") and identity["page_number"] != selector["page_number"]:
        return False
    if selector.get("table_id") and item["table"].get("table_id") != selector["table_id"]:
        return False
    return True


def validate_control_manifest(controls: dict[str, Any]) -> None:
    """Reject incomplete or unstable benchmark selectors before preparation."""

    expected = controls["expected_corpus"]
    difficult_count = (
        expected["quality_counts"]["uncertain"]
        + expected["quality_counts"]["poor"]
    )
    if difficult_count != expected["difficult_count"]:
        raise ValueError("Control manifest difficult count is inconsistent")
    if (
        difficult_count + expected["accepted_control_count"]
        != expected["task_count"]
    ):
        raise ValueError("Control manifest task count is inconsistent")

    selectors = [*controls["fixed_controls"], controls["regression_reference"]]
    labels = [str(selector.get("label") or "") for selector in selectors]
    if not all(labels) or len(labels) != len(set(labels)):
        raise ValueError("Control selector labels must be present and unique")
    for selector in selectors:
        if not selector.get("run_name") or not selector.get("page_number"):
            raise ValueError(
                f"Control selector must use an exact run and page: "
                f"{selector['label']}"
            )


def select_controls(
    records: list[dict[str, Any]], controls: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    accepted = [item for item in records if item["table"]["quality"]["status"] == "accept"]
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    labels: dict[str, str] = {}
    selectors = [*controls["fixed_controls"], controls["regression_reference"]]
    for selector in selectors:
        matches = [item for item in records if selector_matches(item, selector)]
        if not matches:
            raise ValueError(f"Required benchmark case was not found: {selector['label']}")
        choice = matches[0]
        digest = choice["source_identity"]["identity_sha256"]
        labels[digest] = selector["label"]
        if choice["table"]["quality"]["status"] != "accept":
            continue
        if digest not in used:
            choice = {**choice, "control_label": selector["label"]}
            selected.append(choice)
            used.add(digest)
    def feature_score(item: dict[str, Any]) -> tuple[int, str]:
        cells = item["table"].get("cells") or []
        signals = item["table"]["quality"]["signals"]
        score = sum((
            any(int(cell.get("row_span", 1)) > 1 or int(cell.get("column_span", 1)) > 1 for cell in cells),
            any(cell.get("is_row_section") for cell in cells),
            float(signals.get("empty_data_position_ratio", 0)) > 0,
        ))
        return (-score, item["source_identity"]["identity_sha256"])
    for item in sorted(accepted, key=feature_score):
        digest = item["source_identity"]["identity_sha256"]
        if digest in used:
            continue
        selected.append({**item, "control_label": "deterministic-coverage"})
        used.add(digest)
        if len(selected) == 12:
            break
    if len(selected) != 12:
        raise ValueError(f"Expected 12 accepted controls, found {len(selected)}")
    return selected, labels


def select_benchmark_cases(
    records: list[dict[str, Any]], controls: dict[str, Any]
) -> list[dict[str, Any]]:
    """Validate the corpus and select the complete deterministic benchmark."""

    validate_control_manifest(controls)
    expected = controls["expected_corpus"]
    counts = Counter(item["table"]["quality"]["status"] for item in records)
    if (
        len(records) != expected["table_count"]
        or dict(counts) != expected["quality_counts"]
    ):
        raise ValueError(
            f"Corpus invariant failed: tables={len(records)} quality={dict(counts)}"
        )
    accepted_controls, fixed_labels = select_controls(records, controls)
    difficult = [
        {
            **item,
            "control_label": fixed_labels.get(
                item["source_identity"]["identity_sha256"]
            ),
        }
        for item in records
        if item["table"]["quality"]["status"] in {"uncertain", "poor"}
    ]
    selected = difficult + accepted_controls
    if len(selected) != expected["task_count"]:
        raise ValueError(
            f"Expected {expected['task_count']} benchmark tasks, "
            f"selected {len(selected)}"
        )
    return selected


def prepare(args: argparse.Namespace) -> None:
    source_root = args.source_root.resolve(strict=True)
    benchmark_root = args.benchmark_root.resolve()
    benchmark_root.mkdir(parents=True, exist_ok=True)
    controls = read_json(CONTROL_PATH)
    records = inventory(source_root)
    selected = select_benchmark_cases(records, controls)
    all_tasks: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    for item in selected:
        identity = item["source_identity"]
        tasks = build_shadow_tasks(
            [item["table"]], Path(item["source_pdf"]), benchmark_root,
            read_json(Path(item["run"]) / "pymupdf_inspection.json"), ["eng", "fra"],
            benchmark_only_ids={identity["identity_sha256"]},
            work_root=benchmark_root,
            identity_overrides={str(item["table"]["table_id"]): identity},
        )
        if len(tasks) != 1:
            raise ValueError(f"Could not prepare table {identity['identity_sha256']}")
        task = tasks[0]
        task["source_pdf"] = item["source_pdf"]
        task["priority"] = "table_recovery_benchmark"
        task["source_identity"] = identity
        task["benchmark_only"] = item["table"]["quality"]["status"] == "accept"
        all_tasks.append(task)
        cases.append({
            "task": task, "original": item["table"], "source_run": item["run"],
            "control_label": item.get("control_label"),
        })
    task_text = "".join(json.dumps(task, ensure_ascii=False) + "\n" for task in all_tasks)
    (benchmark_root / "chandra_table_recovery_tasks.jsonl").write_text(task_text, encoding="utf-8")
    write_json(benchmark_root / "cases.json", {"cases": cases})
    write_json(benchmark_root / "review_labels.json", {
        "schema_version": "chandra-table-recovery-review-labels-1.0",
        "labels": [{"identity_sha256": case["task"]["source_identity"]["identity_sha256"], "human_outcome": None, "notes": ""} for case in cases],
    })
    print(f"Prepared {len(all_tasks)} Chandra table tasks in {benchmark_root}")


def current_original(case: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the case's canonical table from its source run, as reconcile does."""

    prepared = case["original"]
    tables, _references = build_canonical_tables(
        read_json(Path(case["source_run"]) / "document.json")
    )
    return next(
        (table for table in tables if table.get("table_id") == prepared.get("table_id")),
        prepared,
    )


def case_identity(original: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    identity = task["source_identity"]
    return table_source_identity(
        original,
        str(identity.get("document_sha256") or ""),
        int(identity.get("page_table_number") or 0),
        original_self_ref=str(identity.get("original_docling_self_ref") or ""),
        final_self_ref=str((original.get("source") or {}).get("self_ref") or ""),
    )


def regenerate_evidence(args: argparse.Namespace) -> None:
    """Write current-schema evidence from existing crops beside, never over, older evidence."""

    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf
    from table_recovery import EVIDENCE_SCHEMA_VERSION, page_drawings

    root = args.benchmark_root.resolve(strict=True)
    output = root / "artifacts" / f"evidence-{EVIDENCE_SCHEMA_VERSION.rsplit('-', 1)[1]}"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Evidence already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    cases = read_json(root / "cases.json")["cases"]
    for case in cases:
        task = case["task"]
        crop_path = Path(task["image"])
        if hashlib.sha256(crop_path.read_bytes()).hexdigest() != task["crop"]["crop_sha256"]:
            raise ValueError(f"Crop digest changed: {crop_path}")
        inspection = read_json(Path(case["source_run"]) / "pymupdf_inspection.json")
        with pymupdf.open(task["source_pdf"]) as document:
            page = document[int(task["page_number"]) - 1]
            evidence, tsv = collect_table_evidence(
                page, task["crop"], crop_path,
                ["eng", "fra"], inspection, int(task["page_number"]),
                drawings=page_drawings(page),
            )
        evidence["source_identity"] = task["source_identity"]
        case_id = Path(task["output_folder"]).name
        (output / f"{case_id}.tsv").write_text(tsv, encoding="utf-8")
        write_json(output / f"{case_id}.json", evidence)
    print(f"Wrote {EVIDENCE_SCHEMA_VERSION} for {len(cases)} cases to {output}")


def replay_inference(result: dict[str, Any] | None) -> dict[str, Any]:
    """Replay recorded attempts under the 5B-1 rule that parsing happens once, after inference."""

    attempts = (result or {}).get("attempts") or []
    recorded = {"recorded_status": (result or {}).get("status"), "recorded_requests": len(attempts)}
    for number, attempt in enumerate(attempts, start=1):
        response = attempt.get("raw_response") or {}
        finish = ((response.get("choices") or [{}])[0]).get("finish_reason")
        error = str(attempt.get("error") or "")
        table_parse_rejection = error.startswith(TABLE_PARSE_ERROR_PREFIXES)
        if attempt.get("status") == "success" or (
            finish in {"stop", "eos_token"} and table_parse_rejection
        ):
            content = ((response.get("choices") or [{}])[0].get("message") or {}).get("content")
            return {
                **recorded, "inference_status": "success", "requests_under_5b1": number,
                "output_text": content if isinstance(content, str) else None,
            }
    return {
        **recorded, "inference_status": "failed",
        "requests_under_5b1": len(attempts), "output_text": None,
    }


def _roles(table: dict[str, Any] | None) -> list[tuple[int, int, str]]:
    return sorted(
        (
            int(cell["row_start"]), int(cell["column_start"]),
            "row_section" if cell.get("is_row_section")
            else "column_header" if cell.get("is_column_header")
            else "row_header" if cell.get("is_row_header") else "data",
        )
        for cell in (table or {}).get("cells") or []
    )


def _evidence_delta(before: dict[str, Any], after: dict[str, Any] | None) -> dict[str, Any] | None:
    if after is None:
        return None
    return {
        "grounded_tokens_identical": before.get("grounded_tokens") == after.get("grounded_tokens"),
        "native_tokens_identical": before.get("native_tokens") == after.get("native_tokens"),
        "tesseract_tokens_identical": before.get("tesseract_tokens") == after.get("tesseract_tokens"),
        "tesseract_uncertain_identical": (
            before.get("tesseract_uncertain") == after.get("tesseract_uncertain")
        ),
        "native_words_with_boxes": sum(bool(word.get("box")) for word in after.get("native_words") or []),
        "tesseract_words": len(after.get("tesseract_words") or []),
        "tesseract_low_confidence_words": len(after.get("tesseract_low_confidence_words") or []),
        "tesseract_uncertainty_reasons": after.get("tesseract_uncertainty_reasons"),
    }


def replay_case(case: dict[str, Any]) -> dict[str, Any]:
    """Replay the current worker, parser, and normalizer on one stored raw output."""

    task = case["task"]
    result_path = Path(task["output_folder"]) / "result.json"
    result = read_json(result_path) if result_path.is_file() else None
    raw_path = Path(task["output_folder"]) / "raw.html"
    raw = raw_path.read_text(encoding="utf-8") if raw_path.is_file() else ""
    inference = replay_inference(result)
    output_text = inference.pop("output_text")
    inference["raw_html_matches_replayed_attempt"] = (
        output_text == raw if output_text is not None else None
    )
    fields = table_recovery_result_fields(raw)
    parsed_ok = (
        inference["inference_status"] == "success"
        and fields["table_parse"]["status"] in PARSED_TABLE_STATUSES
    )
    replayed = {
        **(result or {}),
        "status": "success" if parsed_ok else "failed",
        "inference_status": inference["inference_status"],
        "table_parse": fields["table_parse"] if inference["inference_status"] == "success" else None,
        "table": fields["table"] if parsed_ok else None,
        "table_blocks": fields["table_blocks"] if parsed_ok else [],
        "context_blocks": fields["context_blocks"],
    }
    original = current_original(case)
    candidate = (
        candidate_table(original, replayed["table"], task["source_identity"])
        if isinstance(replayed["table"], dict) else None
    )
    return {
        "case_id": Path(task["output_folder"]).name,
        "identity_sha256": task["source_identity"]["identity_sha256"],
        "group": "control" if original["quality"]["status"] == "accept" else "weak",
        "task": task,
        "inference": inference,
        "fields": fields,
        "replayed": replayed,
        "original": original,
        "identity": case_identity(original, task),
        "candidate": candidate,
        "parts": review_candidate_parts(original, replayed, task["source_identity"]),
    }


def reparse(args: argparse.Namespace) -> None:
    """Replay Stage 5B-1 worker, parser, normalizer, and evidence on recorded outputs."""

    root = args.benchmark_root.resolve(strict=True)
    cases = read_json(root / "cases.json")["cases"]
    recorded = {
        row["identity"]["identity_sha256"]: row
        for row in read_json(root / "reconciliation_report.json")["cases"]
    }
    comparator = TableRecoveryComparator()
    rows = []
    for case in cases:
        replay = replay_case(case)
        task, case_id, digest = replay["task"], replay["case_id"], replay["identity_sha256"]
        inference, fields, replayed = replay["inference"], replay["fields"], replay["replayed"]
        original, identity = replay["original"], replay["identity"]
        candidate, parts = replay["candidate"], replay["parts"]
        evidence_1_0 = read_json(Path(task["evidence_file"]))
        evidence_path = root / EVIDENCE_1_1_FOLDER / f"{case_id}.json"
        evidence_1_1 = read_json(evidence_path) if evidence_path.is_file() else None
        before = recorded[digest]
        comparison_1_0 = comparator.compare(
            original, candidate, task, replayed, evidence_1_0, identity
        )
        comparison_1_1 = (
            comparator.compare(original, candidate, task, replayed, evidence_1_1, identity)
            if evidence_1_1 is not None else None
        )
        old_roles, new_roles = _roles(before["candidate"]), _roles(candidate)
        rows.append({
            "case_id": case_id,
            "identity_sha256": digest,
            "group": "control" if original["quality"]["status"] == "accept" else "weak",
            "inference": inference,
            "table_parse": replayed["table_parse"],
            "table_blocks": [
                {
                    key: block[key]
                    for key in ("block_index", "reading_order", "label", "bbox")
                } | {
                    "rows": block["table"]["row_count"],
                    "columns": block["table"]["column_count"],
                }
                for block in replayed["table_blocks"]
            ],
            "context_blocks": fields["context_blocks"],
            "recorded_candidate_available": before["candidate"] is not None,
            "candidate_available": candidate is not None,
            "candidate_parts": len(parts),
            "normalizer": {
                "role_changes": [
                    list(item) for item in sorted(set(new_roles) - set(old_roles))
                ] if before["candidate"] is not None and candidate is not None else [],
                "derived_roles": dict(Counter(
                    cell["derived_role"] for cell in (candidate or {}).get("cells") or []
                )),
                "emphasized_cells": sum(
                    bool(cell.get("source_emphasis")) for cell in (candidate or {}).get("cells") or []
                ),
            },
            "evidence": _evidence_delta(evidence_1_0, evidence_1_1),
            "routing_signals": (evidence_1_1 or {}).get("routing_signals"),
            "comparator": {
                "recorded_recommendation": before["comparison"]["recommendation"],
                "recorded_reasons": before["comparison"]["reasons"],
                "evidence_1_0_recommendation": comparison_1_0["recommendation"],
                "evidence_1_0_reasons": comparison_1_0["reasons"],
                "evidence_1_1_recommendation": (comparison_1_1 or {}).get("recommendation"),
                "evidence_1_1_reasons": (comparison_1_1 or {}).get("reasons"),
            },
            "candidate": candidate,
            "candidate_part_displays": [
                serialize_canonical_table(part) for part in parts
            ],
        })
    summary = {
        group: stage5b1_summary([row for row in rows if group == "all" or row["group"] == group])
        for group in ("weak", "control", "all")
    }
    write_json(root / STAGE5B1_RECONCILIATION, {
        "schema_version": "chandra-table-recovery-stage5b1-replay-1.0",
        "summary": summary,
        "cases": rows,
    })
    print(json.dumps(summary, indent=2))


def geometry_fixture_outcomes() -> list[dict[str, Any]]:
    """Run every geometric and structure-only Granite fixture with geometry enabled."""

    from table_geometry import geometry_fixture_cases
    from table_recovery import evidence_from_sources

    outcomes = []
    cases = geometry_fixture_cases(read_json(GEOMETRY_FIXTURE_PATH))
    for case in cases:
        identity = table_source_identity(case["original"], "a" * 64, 1)
        outcome = TableRecoveryComparator().compare(
            case["original"], case["candidate"], {"source_identity": identity},
            {"status": "success", "source_identity": identity},
            case["evidence"], identity, geometry=True,
        )
        outcomes.append({
            "fixture": case["name"], "expected": case["expected"],
            "recommendation": outcome["recommendation"],
            "reasons": outcome["reasons"], "proofs": outcome["proofs"],
            "passed": (outcome["recommendation"] == "chandra") == (case["expected"] == "accept"),
        })
    structure = read_json(STRUCTURE_ONLY_PATH)
    flat = evidence_from_sources([{"text": structure["evidence_text"]}], "")
    for name, reasons in structure_only_fixture_outcomes(evidence=flat, geometry=True).items():
        outcomes.append({
            "fixture": f"structure_only:{name}", "expected": "reject",
            "recommendation": "original" if reasons else "chandra",
            "reasons": reasons, "proofs": [], "passed": bool(reasons),
        })
    return outcomes


def geometry_replay(args: argparse.Namespace) -> None:
    """Score the location-aware comparator offline on stored outputs and evidence 1.2."""

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from chandra_table_recovery_taxonomy import LABELS_PATH, decision_metrics, load_labels

    root = args.benchmark_root.resolve(strict=True)
    labels = load_labels(LABELS_PATH)
    baseline_path = root / STAGE5B1_RECONCILIATION
    baseline = {
        row["identity_sha256"]: row for row in read_json(baseline_path)["cases"]
    } if baseline_path.is_file() else {}
    comparator = TableRecoveryComparator()
    rows = []
    for case in read_json(root / "cases.json")["cases"]:
        replay = replay_case(case)
        evidence_path = root / EVIDENCE_1_2_FOLDER / f"{replay['case_id']}.json"
        if not evidence_path.is_file():
            raise FileNotFoundError(f"Run regenerate-evidence first: {evidence_path}")
        evidence = read_json(evidence_path)
        arguments = (
            replay["original"], replay["candidate"], replay["task"],
            replay["replayed"], evidence, replay["identity"],
        )
        legacy = comparator.compare(*arguments)
        located = comparator.compare(*arguments, geometry=True)
        label = labels[replay["identity_sha256"]]
        rows.append({
            "case_id": replay["case_id"],
            "identity_sha256": replay["identity_sha256"],
            "group": replay["group"],
            "table_parse": (replay["replayed"]["table_parse"] or {}).get("status"),
            "evidence_geometry": evidence.get("geometry"),
            "vector_shapes": {
                "rulings": len(evidence.get("rulings") or []),
                "cell_rectangles": len(evidence.get("cell_rectangles") or []),
            },
            "native_words": len(evidence.get("native_words") or []),
            "stage5b1_recommendation": (
                (baseline.get(replay["identity_sha256"]) or {}).get("comparator") or {}
            ).get("evidence_1_0_recommendation"),
            "legacy_evidence_1_2": {"recommendation": legacy["recommendation"], "reasons": legacy["reasons"]},
            "geometry": {
                "recommendation": located["recommendation"],
                "reasons": located["reasons"],
                "proofs": located["proofs"],
                "analysis": located["geometry"],
            },
            "review": {
                "expected_recommendation": label["expected_recommendation"],
                "source": label["source"],
                "category": label["category"],
            },
        })

    def metrics(selected: list[dict[str, Any]], key: str) -> dict[str, Any]:
        return decision_metrics([
            (
                row["stage5b1_recommendation"] if key == "stage5b1" else row[key]["recommendation"],
                row["review"]["expected_recommendation"],
            )
            for row in selected
        ])

    summary = {}
    for group in ("weak", "control", "all"):
        selected = [row for row in rows if group == "all" or row["group"] == group]
        summary[group] = {
            "cases": len(selected),
            "evidence_geometry_status": dict(Counter(
                (row["evidence_geometry"] or {}).get("status") for row in selected
            )),
            "analysis_status": dict(Counter(
                row["geometry"]["analysis"].get("status") for row in selected
            )),
            "proofs": dict(Counter(
                proof.split(":", 1)[1] for row in selected for proof in row["geometry"]["proofs"]
            )),
            "hard_geometry_reasons": dict(Counter(
                reason for row in selected
                for reason in (row["geometry"]["analysis"].get("hard_reasons") or [])
            )),
            "stage5b1": metrics(selected, "stage5b1"),
            "legacy_evidence_1_2": metrics(selected, "legacy_evidence_1_2"),
            "geometry": metrics(selected, "geometry"),
            "recommend_chandra_cases": [
                row["case_id"] for row in selected if row["geometry"]["recommendation"] == "chandra"
            ],
        }
    fixtures = geometry_fixture_outcomes()
    write_json(root / STAGE5B2_GEOMETRY_REPLAY, {
        "schema_version": "chandra-table-recovery-stage5b2-geometry-replay-1.0",
        "summary": summary,
        "safety_fixtures": fixtures,
        "cases": rows,
    })
    print(json.dumps({
        "summary": summary,
        "safety_fixtures_passed": all(item["passed"] for item in fixtures),
    }, indent=2))


def stage5b1_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Count Stage 5B-1 changes per layer without scoring recovery quality."""

    with_evidence = [row for row in rows if row["evidence"] is not None]
    return {
        "cases": len(rows),
        "inference": {
            "recorded_success": sum(row["inference"]["recorded_status"] == "success" for row in rows),
            "inference_success_5b1": sum(row["inference"]["inference_status"] == "success" for row in rows),
            "requests_recorded": sum(row["inference"]["recorded_requests"] for row in rows),
            "requests_5b1": sum(row["inference"]["requests_under_5b1"] for row in rows),
            "raw_html_mismatches": sum(
                row["inference"]["raw_html_matches_replayed_attempt"] is False for row in rows
            ),
        },
        "parser": {
            "status": dict(Counter(
                (row["table_parse"] or {}).get("status", "not_parsed_inference_failed")
                for row in rows
            )),
            "recorded_candidates": sum(row["recorded_candidate_available"] for row in rows),
            "single_table_candidates": sum(row["candidate_available"] for row in rows),
            "multi_table_review_parts": sum(row["candidate_parts"] for row in rows),
            "cases_with_context_blocks": sum(bool(row["context_blocks"]) for row in rows),
        },
        "normalizer": {
            "cases_with_role_changes": [
                row["case_id"] for row in rows if row["normalizer"]["role_changes"]
            ],
            "derived_roles": dict(sum(
                (Counter(row["normalizer"]["derived_roles"]) for row in rows), Counter()
            )),
            "emphasized_cells": sum(row["normalizer"]["emphasized_cells"] for row in rows),
        },
        "evidence": {
            "regenerated": len(with_evidence),
            "grounded_tokens_identical": sum(
                row["evidence"]["grounded_tokens_identical"] for row in with_evidence
            ),
            "tesseract_uncertain_identical": sum(
                row["evidence"]["tesseract_uncertain_identical"] for row in with_evidence
            ),
            "low_confidence_words": sum(
                row["evidence"]["tesseract_low_confidence_words"] for row in with_evidence
            ),
        },
        "routing": {
            "form_widget_overlap_cases": [
                row["case_id"] for row in rows
                if (row["routing_signals"] or {}).get("form_widget_overlap")
            ],
        },
        "comparator_unchanged_logic": {
            "recorded_recommend_chandra": sum(
                row["comparator"]["recorded_recommendation"] == "chandra" for row in rows
            ),
            "evidence_1_0_recommend_chandra": sum(
                row["comparator"]["evidence_1_0_recommendation"] == "chandra" for row in rows
            ),
            "evidence_1_1_recommend_chandra": sum(
                row["comparator"]["evidence_1_1_recommendation"] == "chandra" for row in rows
            ),
            "cases_with_changed_reasons": [
                row["case_id"] for row in rows
                if row["comparator"]["evidence_1_0_reasons"] != row["comparator"]["recorded_reasons"]
            ],
        },
    }


def reconcile(args: argparse.Namespace) -> None:
    root = args.benchmark_root.resolve(strict=True)
    cases = read_json(root / "cases.json")["cases"]
    comparator = TableRecoveryComparator()
    rows = []
    for case in cases:
        task = case["task"]
        result_path = Path(task["output_folder"]) / "result.json"
        result = read_json(result_path) if result_path.is_file() else None
        evidence = read_json(Path(task["evidence_file"]))
        prepared_original = case["original"]
        current_tables, _references = build_canonical_tables(
            read_json(Path(case["source_run"]) / "document.json")
        )
        original = next(
            (
                table for table in current_tables
                if table.get("table_id") == prepared_original.get("table_id")
            ),
            prepared_original,
        )
        identity = task["source_identity"]
        current_identity = table_source_identity(
            original,
            str(identity.get("document_sha256") or ""),
            int(identity.get("page_table_number") or 0),
            original_self_ref=str(
                identity.get("original_docling_self_ref") or ""
            ),
            final_self_ref=str(
                (original.get("source") or {}).get("self_ref") or ""
            ),
        )
        candidate = None
        parse_error = None
        if result and result.get("status") == "success" and isinstance(result.get("table"), dict):
            try:
                candidate = candidate_table(original, result["table"], task["source_identity"])
            except (KeyError, TypeError, ValueError) as error:
                parse_error = f"{type(error).__name__}: {error}"
        comparison = comparator.compare(
            original, candidate, task, result, evidence, current_identity
        )
        if parse_error:
            comparison["reasons"].append("candidate_normalization_failed")
            comparison["parse_error"] = parse_error
        rows.append({
            "identity": task["source_identity"], "task": task,
            "original": original, "candidate": candidate,
            "original_quality": original["quality"],
            "candidate_quality": candidate.get("quality") if candidate else None,
            "comparison": comparison,
            "original_display": serialize_canonical_table(original),
            "candidate_display": serialize_canonical_table(candidate) if candidate else None,
            "control_label": case.get("control_label"),
        })
    write_json(root / "reconciliation_report.json", {
        "schema_version": "chandra-table-recovery-reconciliation-1.0",
        "case_count": len(rows), "cases": rows,
    })
    print(f"Reconciled {len(rows)} cases")


def report(args: argparse.Namespace) -> None:
    root = args.benchmark_root.resolve(strict=True)
    report_value = read_json(root / "reconciliation_report.json")
    rows = report_value["cases"]
    labels_path = root / "review_labels.json"
    labels = read_json(labels_path)["labels"] if labels_path.is_file() else []
    label_map = {item["identity_sha256"]: item for item in labels}
    human_counts = Counter(
        str(item.get("human_outcome")) for item in labels if item.get("human_outcome")
    )
    false_accepts = sum(
        row["comparison"]["recommendation"] == "chandra"
        and label_map.get(row["identity"]["identity_sha256"], {}).get("human_outcome") == "regression"
        for row in rows
    )
    false_rejects = sum(
        row["comparison"]["recommendation"] == "original"
        and label_map.get(row["identity"]["identity_sha256"], {}).get("human_outcome") == "improvement"
        for row in rows
    )
    summary = {
        "cases": len(rows),
        "recommend_chandra": sum(row["comparison"]["recommendation"] == "chandra" for row in rows),
        "recommend_original": sum(row["comparison"]["recommendation"] == "original" for row in rows),
        "human_labels": dict(human_counts), "false_accepts": false_accepts,
        "false_rejects": false_rejects, "safety_gate_passed": false_accepts == 0,
    }
    replay_path = root / STAGE5B1_RECONCILIATION
    replay = read_json(replay_path) if replay_path.is_file() else None
    replay_rows = {
        item["identity_sha256"]: item for item in (replay or {}).get("cases") or []
    }
    if replay:
        summary["stage5b1_replay"] = replay["summary"]["all"]
    md = ["# Chandra table recovery shadow review", "", json.dumps(summary, indent=2), ""]
    html_rows = []
    for row in rows:
        identity = row["identity"]["identity_sha256"]
        crop = Path(row["task"]["image"]).relative_to(root).as_posix()
        md.extend([
            f"## {identity}", "", f"- Crop: [{crop}]({crop})",
            f"- Recommendation: {row['comparison']['recommendation']}",
            f"- Reasons: {', '.join(row['comparison']['reasons']) or 'none'}", "",
            "### Original", "", "```text", row["original_display"], "```", "",
            "### Chandra", "", "```text", row["candidate_display"] or "[unavailable]", "```", "",
        ])
        replay_md, replay_html = stage5b1_review_section(replay_rows.get(identity))
        md.extend(replay_md)
        html_rows.append(
            "<section><h2>" + html.escape(identity) + "</h2>"
            f'<img src="../{html.escape(crop)}" style="max-width:100%">'
            "<h3>Original</h3><pre>" + html.escape(row["original_display"]) + "</pre>"
            "<h3>Chandra</h3><pre>" + html.escape(row["candidate_display"] or "[unavailable]") + "</pre>"
            "<h3>Quality and comparison</h3><pre>" + html.escape(json.dumps({
                "original_quality": row["original_quality"],
                "candidate_quality": row["candidate_quality"],
                "comparison": row["comparison"],
            }, ensure_ascii=False, indent=2)) + "</pre>"
            "<p>Recommendation: "
            + html.escape(row["comparison"]["recommendation"])
            + "</p>" + replay_html + "</section>"
        )
    (root / "review.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    review_root = root / "review"
    review_root.mkdir(exist_ok=True)
    (review_root / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Chandra table recovery review</title>"
        "<h1>Chandra table recovery shadow review</h1><pre>" + html.escape(json.dumps(summary, indent=2)) + "</pre>" + "".join(html_rows),
        encoding="utf-8",
    )
    write_json(root / "review_summary.json", summary)
    print(json.dumps(summary, indent=2))


def stage5b1_review_section(replay: dict[str, Any] | None) -> tuple[list[str], str]:
    """Render one case's Stage 5B-1 replay for review; empty when no replay exists."""

    if replay is None:
        return [], ""
    details = {
        "inference": replay["inference"],
        "table_parse": replay["table_parse"],
        "table_blocks": replay["table_blocks"],
        "context_blocks": replay["context_blocks"],
        "routing_signals": replay["routing_signals"],
        "evidence_1_1": replay["evidence"],
        "normalizer": replay["normalizer"],
        "comparator_unchanged_logic": replay["comparator"],
    }
    candidate = (replay.get("candidate") or {}).get("training_text") or "[no single-table candidate]"
    parts = replay.get("candidate_part_displays") or []
    part_text = "\n\n".join(
        f"[review-only part {index}]\n{text}" for index, text in enumerate(parts, start=1)
    )
    details_text = json.dumps(details, ensure_ascii=False, indent=2)
    markdown = [
        "### Stage 5B-1 replay", "", "```json", details_text, "```", "",
        "### Stage 5B-1 candidate", "", "```text", candidate, "```", "",
    ]
    if parts:
        markdown.extend(["### Stage 5B-1 multi-table parts (review only)", "", "```text", part_text, "```", ""])
    markup = (
        "<h3>Stage 5B-1 replay</h3><pre>" + html.escape(details_text) + "</pre>"
        "<h3>Stage 5B-1 candidate</h3><pre>" + html.escape(candidate) + "</pre>"
        + (
            "<h3>Stage 5B-1 multi-table parts (review only)</h3><pre>"
            + html.escape(part_text) + "</pre>"
            if parts else ""
        )
    )
    return markdown, markup


def preflight(_args: argparse.Namespace) -> None:
    """Validate tracked benchmark contracts without source PDFs or model output."""

    from table_recovery import evidence_from_sources

    controls = read_json(CONTROL_PATH)
    validate_control_manifest(controls)
    expected = controls["expected_corpus"]
    if expected["difficult_count"] + expected["accepted_control_count"] != expected["task_count"]:
        raise ValueError("Tracked benchmark task counts are inconsistent")
    fixture = read_json(FALSE_ACCEPT_PATH)
    original = fixture["original"]
    candidate = fixture["candidate"]
    for value in (original, candidate):
        value.update({
            "table_id": "fixture", "page_number": 1,
            "source": {"system": "fixture", "self_ref": "#/tables/0"},
            "bounding_boxes": [{
                "left": 0, "top": 0, "right": 100, "bottom": 100,
                "page_number": 1, "coordinate_origin": "TOPLEFT",
            }],
        })
        value["quality"] = evaluate_table_quality(value)
    identity = table_source_identity(original, "a" * 64, 1)
    outcome = TableRecoveryComparator().compare(
        original, candidate, {"source_identity": identity},
        {"status": "success", "source_identity": identity},
        evidence_from_sources([{"text": fixture["evidence_text"]}], ""),
        identity,
    )
    if outcome["recommendation"] != "original":
        raise ValueError("Granite false-accept fixture was not rejected")
    structure_outcomes = structure_only_fixture_outcomes()
    accepted = [name for name, reasons in structure_outcomes.items() if not reasons]
    if accepted:
        raise ValueError(f"Structure-only Granite fixtures were accepted: {accepted}")
    geometry_outcomes = geometry_fixture_outcomes()
    failed = [item["fixture"] for item in geometry_outcomes if not item["passed"]]
    if failed:
        raise ValueError(f"Geometry regression fixtures failed: {failed}")
    print(json.dumps({
        "status": "passed", "expected_tasks": expected["task_count"],
        "false_accept_recommendation": outcome["recommendation"],
        "reasons": outcome["reasons"],
        "structure_only_reasons": structure_outcomes,
        "geometry_fixtures": {
            item["fixture"]: item["recommendation"] for item in geometry_outcomes
        },
    }, indent=2))


def structure_only_fixture_outcomes(
    *, evidence: dict[str, Any] | None = None, geometry: bool = False,
) -> dict[str, list[str]]:
    """Return comparator reasons for every structure-only Granite variant."""

    from table_recovery import evidence_from_sources

    fixture = read_json(STRUCTURE_ONLY_PATH)

    def build(value: dict[str, Any]) -> dict[str, Any]:
        table = {
            "table_id": "fixture", "page_number": 1,
            "source": {"system": "fixture", "self_ref": "#/tables/0"},
            "bounding_boxes": [{
                "left": 0, "top": 0, "right": 100, "bottom": 100,
                "page_number": 1, "coordinate_origin": "TOPLEFT",
            }],
            "row_count": value["row_count"], "column_count": value["column_count"],
            "cells": [{
                "text": text, "row_start": row_start, "row_end": row_end,
                "column_start": column_start, "column_end": column_end,
                "row_span": row_end - row_start,
                "column_span": column_end - column_start,
                "is_column_header": role == "column_header",
                "is_row_header": role == "row_header",
                "is_row_section": role == "row_section",
            } for text, row_start, row_end, column_start, column_end, role in value["cells"]],
        }
        table["quality"] = evaluate_table_quality(table)
        return table

    original = build(fixture["original"])
    identity = table_source_identity(original, "a" * 64, 1)
    evidence = evidence or evidence_from_sources([{"text": fixture["evidence_text"]}], "")
    return {
        variant["name"]: TableRecoveryComparator().compare(
            original, build(variant["candidate"]), {"source_identity": identity},
            {"status": "success", "source_identity": identity}, evidence, identity,
            geometry=geometry,
        )["reasons"]
        for variant in fixture["variants"]
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("preflight")
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--source-root", type=Path, required=True)
    prepare_parser.add_argument("--benchmark-root", type=Path, required=True)
    for name in ("reconcile", "report", "regenerate-evidence", "reparse", "geometry-replay"):
        command = subparsers.add_parser(name)
        command.add_argument("--benchmark-root", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    {
        "preflight": preflight, "prepare": prepare,
        "reconcile": reconcile, "report": report,
        "regenerate-evidence": regenerate_evidence, "reparse": reparse,
        "geometry-replay": geometry_replay,
    }[args.command](args)


if __name__ == "__main__":
    main()
