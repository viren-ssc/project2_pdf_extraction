"""Prepare, reconcile, and report the Stage 5 Chandra table benchmark."""

from __future__ import annotations

import argparse
import copy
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
    TableRecoveryComparator,
    build_shadow_tasks,
    candidate_table,
    table_source_identity,
)


CONTROL_PATH = PROJECT_ROOT / "data" / "evaluation" / "chandra_table_recovery_controls.json"
FALSE_ACCEPT_PATH = (
    PROJECT_ROOT / "data" / "fixtures" /
    "chandra_table_recovery_granite_false_accept.json"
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
            + "</p></section>"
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
    print(json.dumps({
        "status": "passed", "expected_tasks": expected["task_count"],
        "false_accept_recommendation": outcome["recommendation"],
        "reasons": outcome["reasons"],
    }, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("preflight")
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--source-root", type=Path, required=True)
    prepare_parser.add_argument("--benchmark-root", type=Path, required=True)
    for name in ("reconcile", "report"):
        command = subparsers.add_parser(name)
        command.add_argument("--benchmark-root", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    {
        "preflight": preflight, "prepare": prepare,
        "reconcile": reconcile, "report": report,
    }[args.command](args)


if __name__ == "__main__":
    main()
