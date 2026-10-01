"""Select, prepare, blind-review, and score the expanded Chandra table-recovery evaluation.

Selection never runs the comparator: cases are chosen from Stage 4 quality and
structural features only, so the benchmark cannot be tuned to Stage 5B-2.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import html
import json
import os
import re
import secrets
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


sys.path.insert(0, str(Path(__file__).resolve().parent))
import chandra_table_recovery_benchmark as benchmark  # noqa: E402
from chandra_table_recovery_benchmark import (  # noqa: E402
    PROJECT_ROOT, build_canonical_tables, read_json, serialize_canonical_table,
    table_source_identity, write_json,
)
from table_recovery import normalized_boxes  # noqa: E402


SELECTION_PATH = PROJECT_ROOT / "data" / "evaluation" / "chandra_table_recovery_eval_selection.json"
LABELS_PATH = PROJECT_ROOT / "data" / "evaluation" / "chandra_table_recovery_eval_labels.json"
SELECTION_SCHEMA = "chandra-table-recovery-eval-selection-1.0"
LABELS_SCHEMA = "chandra-table-recovery-review-labels-1.2"
DEFAULT_SEED = "stage5b3-eval-v1"
PRIOR_BENCHMARK_ROOTS = (
    Path("/gpfs/fs7/ssc/ssc_dsai/.cache/project2-chandra-table-stage5/96742c0b1509830c2a52c34fd88dff29abb81314"),
)
# Default GPU_TASK_MAX_ATTEMPTS in slurm/scale-experiment/submit_multicluster_experiment.sh.
QUEUE_MAX_ATTEMPTS = 3

# (set name, source quality, target size)
SET_TARGETS = (("weak", {"uncertain", "poor"}, 80), ("control", {"accept"}, 20))
MAX_PER_DOCUMENT = 2
MAX_PER_FAMILY = 3
MAX_PER_TEMPLATE = 3
WEAK_COVERAGE_TARGET = 5
CONTROL_COVERAGE_TARGET = 2
WEAK_COVERAGE_TAGS = (
    "quality:uncertain", "quality:poor", "scan:scanned", "scan:digital",
    "rotation:rotated", "border:bordered", "border:rules_only", "border:borderless",
    "struct:multi_level_header", "struct:spans", "struct:sections", "struct:sparse",
    "struct:numeric_heavy", "struct:money_percent", "struct:identifier_heavy",
    "struct:long_text_first_column", "struct:long_cells", "struct:large", "struct:small",
    "page:multi_table", "page:form_adjacent", "page:caption",
)
CONTROL_COVERAGE_TAGS = (
    "scan:scanned", "rotation:rotated", "border:bordered", "border:borderless",
    "struct:multi_level_header", "struct:spans", "struct:sections", "struct:sparse",
    "struct:numeric_heavy", "struct:identifier_heavy",
)
# Real known-edge-case categories, drawn from weak tables not already selected.
EDGE_CATEGORIES = (
    ("multi_table_page", ("page:multi_table",), 3),
    ("form_adjacent", ("page:form_adjacent",), 3),
    ("scanned_identifiers", ("scan:scanned", "struct:numeric_heavy"), 3),
    ("rotated", ("rotation:rotated",), 3),
    ("money_percent", ("struct:money_percent",), 3),
    ("overlapping_cells", ("reason:overlapping_cell_position",), 3),
    ("long_text_rows", ("struct:long_text_first_column",), 2),
)
BLIND_CHOICES = (
    "A_better", "B_better", "equivalent", "both_wrong", "not_a_table", "cannot_determine",
)
RAW_MODEL_QUALITY = ("good", "partial", "bad", "no_output", "not_applicable")
FAILURE_STAGES = ("routing", "model", "parser", "normalizer", "comparator", "none")
BREAKDOWN_PREFIXES = ("scan:", "border:", "rotation:", "struct:", "page:", "quality:", "evidence:")

_DIGIT = re.compile(r"\d")
_MONEY = re.compile(r"[$€£¥]|%")
_IDENTIFIER = re.compile(r"\b(?=[A-Za-z0-9-]*\d)(?=[A-Za-z0-9-]*[A-Za-z])[A-Za-z0-9-]{3,}\b")
_WORDS = re.compile(r"[a-zà-ÿ]+")


def seeded_rank(seed: str, identity: str) -> str:
    return hashlib.sha256(f"{seed}:{identity}".encode()).hexdigest()


def text_fingerprint(text: str, *, keep_digits: bool) -> str:
    value = text.casefold()
    if not keep_digits:
        value = _DIGIT.sub("", value)
    return hashlib.sha256(" ".join(re.findall(r"\w+", value)).encode()).hexdigest()[:16]


def family_key(title: str, document_sha256: str) -> str:
    """Group documents by normalized title words; fall back to the document itself."""

    words = _WORDS.findall(title.casefold())[:6]
    return "title:" + " ".join(words) if len(words) >= 2 else f"doc:{document_sha256[:12]}"


def upright_box(table: dict[str, Any], page_height: float) -> list[float] | None:
    boxes = normalized_boxes(table)
    if not boxes:
        return None
    result = []
    for box in boxes:
        top, bottom = float(box["top"]), float(box["bottom"])
        if box["coordinate_origin"] == "BOTTOMLEFT":
            top, bottom = page_height - max(top, bottom), page_height - min(top, bottom)
        result.append([min(box["left"], box["right"]), min(top, bottom), max(box["left"], box["right"]), max(top, bottom)])
    return [min(b[0] for b in result), min(b[1] for b in result), max(b[2] for b in result), max(b[3] for b in result)]


def border_class(drawings: list[dict[str, Any]] | None, box: list[float] | None) -> str:
    if drawings is None or box is None:
        return "border:unknown"
    left, top, right, bottom = box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3
    inside = [
        shape for shape in drawings
        if shape["box"][0] >= left and shape["box"][1] >= top
        and shape["box"][2] <= right and shape["box"][3] <= bottom
    ]
    horizontal = sum(shape.get("orientation") == "horizontal" for shape in inside)
    vertical = sum(shape.get("orientation") == "vertical" for shape in inside)
    rectangles = sum(shape["kind"] == "cell_rectangle" for shape in inside)
    if rectangles >= 2 or (horizontal >= 2 and vertical >= 2):
        return "border:bordered"
    if horizontal >= 2:
        return "border:rules_only"
    return "border:borderless"


def table_features(
    table: dict[str, Any],
    page: dict[str, Any],
    *,
    page_table_count: int,
    border: str,
) -> list[str]:
    """Return comparator-independent descriptive tags for one canonical table."""

    quality = table["quality"]
    signals = quality.get("signals") or {}
    cells = table.get("cells") or []
    data = [
        cell for cell in cells
        if not (cell.get("is_column_header") or cell.get("is_row_header") or cell.get("is_row_section"))
        and str(cell.get("text") or "").strip()
    ]
    texts = [str(cell.get("text") or "") for cell in data]
    header_rows = {int(cell["row_start"]) for cell in cells if cell.get("is_column_header")}
    first_column = [len(str(cell.get("text") or "")) for cell in cells if int(cell.get("column_start", -1)) == 0 and not cell.get("is_column_header")]

    def share(predicate: Any) -> float:
        return sum(bool(predicate(text)) for text in texts) / len(texts) if texts else 0.0

    tags = [f"quality:{quality['status']}", *(f"reason:{reason}" for reason in quality.get("reasons") or [])]
    tags.append("scan:scanned" if page.get("is_scanned_candidate") else "scan:digital")
    tags.append("rotation:rotated" if int(page.get("rotation") or 0) % 360 else "rotation:upright")
    tags.append(border)
    rows = int(table.get("row_count") or 0)
    checks = {
        "struct:multi_level_header": len(header_rows) > 1,
        "struct:spans": any(int(cell.get("row_span", 1)) > 1 or int(cell.get("column_span", 1)) > 1 for cell in cells),
        "struct:sections": any(cell.get("is_row_section") for cell in cells),
        "struct:sparse": float(signals.get("empty_data_position_ratio", 0) or 0) > 0.3,
        "struct:numeric_heavy": share(_DIGIT.search) > 0.5,
        "struct:money_percent": share(_MONEY.search) > 0.2,
        "struct:identifier_heavy": share(_IDENTIFIER.search) > 0.3,
        "struct:long_text_first_column": bool(first_column) and sum(first_column) / len(first_column) > 40,
        "struct:long_cells": any(len(text) > 80 for text in texts),
        "struct:large": rows >= 20,
        "struct:small": rows <= 3,
        "page:multi_table": page_table_count > 1,
        "page:form_adjacent": int(page.get("widget_count") or 0) > 0 or bool(page.get("form_candidate")),
        "page:caption": bool(table.get("caption") or table.get("captions")),
    }
    tags.extend(tag for tag, present in checks.items() if present)
    return sorted(set(tags))


def inventory_run(run: Path) -> list[dict[str, Any]]:
    """Inventory every canonical table of one finalized scale run (CPU only)."""

    try:
        import pymupdf
    except ImportError:  # pragma: no cover - environment dependent
        pymupdf = None
    from table_recovery import page_drawings

    manifest = read_json(run / "routing_manifest.json")
    pdf = benchmark.source_pdf_for_run(run, manifest)
    document_sha256 = hashlib.sha256(pdf.read_bytes()).hexdigest()
    tables, _references = build_canonical_tables(read_json(run / "document.json"))
    inspection = read_json(run / "pymupdf_inspection.json")
    pages = {int(page["page_number"]): page for page in inspection.get("pages") or []}
    routing_pages = {int(page["page_number"]): page for page in manifest.get("pages") or [] if isinstance(page, dict)}
    per_page = Counter(int(table.get("page_number", 0) or 0) for table in tables)
    title = ""
    drawings: dict[int, list[dict[str, Any]] | None] = {}
    document = pymupdf.open(pdf) if pymupdf is not None else None
    try:
        if document is not None:
            title = str((document.metadata or {}).get("title") or "")
            if len(_WORDS.findall(title.casefold())) < 2 and len(document):
                title = document[0].get_text()[:300]
        records = []
        ordinals: dict[int, int] = defaultdict(int)
        for table in tables:
            number = int(table.get("page_number", 0) or 0)
            ordinals[number] += 1
            identity = table_source_identity(table, document_sha256, ordinals[number])
            page = {**routing_pages.get(number, {}), **pages.get(number, {})}
            if number not in drawings:
                drawings[number] = (
                    page_drawings(document[number - 1])
                    if document is not None and 1 <= number <= len(document) else None
                )
            box = upright_box(table, float(page.get("height") or 0))
            header_text = " ".join(
                str(cell.get("text") or "") for cell in table.get("cells") or [] if cell.get("is_column_header")
            )
            records.append({
                "identity_sha256": identity["identity_sha256"],
                "document_sha256": document_sha256,
                "run": str(run),
                "table_id": table.get("table_id"),
                "page_number": number,
                "page_table_number": ordinals[number],
                "status": table["quality"]["status"],
                "shape": [int(table.get("row_count") or 0), int(table.get("column_count") or 0)],
                "tags": table_features(
                    table, page, page_table_count=per_page[number],
                    border=border_class(drawings[number], box),
                ),
                "family": family_key(title, document_sha256),
                "template": (
                    f"header:{text_fingerprint(header_text, keep_digits=False)}:{table.get('column_count')}"
                    if len(re.findall(r'\w+', header_text)) >= 2 else None
                ),
                "content": text_fingerprint(serialize_canonical_table(table), keep_digits=True),
            })
        return records
    finally:
        if document is not None:
            document.close()


INVENTORY_SCHEMA = "chandra-table-recovery-eval-inventory-1.0"
INVENTORY_FIELDS = (
    "identity_sha256", "document_sha256", "run", "table_id", "page_number",
    "page_table_number", "status", "shape", "tags", "family", "template", "content",
)


def validate_inventory(records: list[dict[str, Any]], completion: dict[str, Any]) -> None:
    """Reject an inventory whose records disagree with its completion record."""

    if completion.get("schema_version") != INVENTORY_SCHEMA or not completion.get("complete"):
        raise ValueError("Inventory has no completion record")
    if len(records) != completion["record_count"]:
        raise ValueError(f"Inventory has {len(records)} records, completion says {completion['record_count']}")
    if not records:
        raise ValueError("Inventory is empty")
    for record in records:
        missing = [field for field in INVENTORY_FIELDS if field not in record]
        if missing:
            raise ValueError(f"Inventory record lacks {missing}")
    if dict(Counter(record["status"] for record in records)) != completion["status_counts"]:
        raise ValueError("Inventory status counts disagree with completion record")
    if len({record["run"] for record in records}) != completion["runs_with_tables"]:
        raise ValueError("Inventory run coverage disagrees with completion record")
    if completion["runs_with_tables"] + len(completion["failures"]) > completion["runs_scanned"]:
        raise ValueError("Inventory reports more runs than were scanned")


def inventory(args: argparse.Namespace) -> None:
    run_root = args.run_root.resolve(strict=True)
    eval_root = args.eval_root.resolve()
    eval_root.mkdir(parents=True, exist_ok=True)
    runs = [path.parent for path in sorted(run_root.glob("*/document.json"))]
    output = eval_root / "inventory.jsonl"
    completion_path = eval_root / "inventory_complete.json"
    partial = eval_root / f".inventory.jsonl.partial-{os.getpid()}"
    failures: list[dict[str, str]] = []
    records: list[dict[str, Any]] = []
    runs_with_tables = 0
    try:
        with partial.open("w", encoding="utf-8") as handle:
            for index, run in enumerate(runs, start=1):
                try:
                    found = inventory_run(run)
                except Exception as error:  # noqa: BLE001 - reported, never silently dropped
                    failures.append({"run": str(run), "error": f"{type(error).__name__}: {error}"})
                    found = []
                runs_with_tables += bool(found)
                for record in found:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                records.extend(found)
                if index % 100 == 0:
                    print(f"inventoried {index}/{len(runs)} runs", flush=True)
            handle.flush()
            os.fsync(handle.fileno())
        completion = {
            "schema_version": INVENTORY_SCHEMA,
            "complete": True,
            "run_root": str(run_root),
            "runs_scanned": len(runs),
            "runs_with_tables": runs_with_tables,
            "record_count": len(records),
            "status_counts": dict(Counter(record["status"] for record in records)),
            "failures": failures,
        }
        validate_inventory(records, completion)
        # The completion record is removed first so a crash between renames never pairs old metadata with new data.
        completion_path.unlink(missing_ok=True)
        os.replace(partial, output)
        write_json(completion_path, completion)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Wrote {output} from {len(runs)} runs ({len(records)} tables, {len(failures)} failures)")


def load_inventory(eval_root: Path) -> list[dict[str, Any]]:
    completion_path = eval_root / "inventory_complete.json"
    if not completion_path.is_file():
        raise ValueError(f"Inventory in {eval_root} is incomplete; rerun the inventory command")
    with (eval_root / "inventory.jsonl").open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    validate_inventory(records, read_json(completion_path))
    return records


def deduplicate(records: list[dict[str, Any]], seed: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Drop exact identity repeats and identical table content, keeping a seeded representative."""

    kept: list[dict[str, Any]] = []
    seen_identity: set[str] = set()
    seen_content: set[str] = set()
    dropped = Counter()
    for record in sorted(records, key=lambda item: seeded_rank(seed, item["identity_sha256"])):
        if record["identity_sha256"] in seen_identity:
            dropped["identity_repeat"] += 1
            continue
        if record["content"] in seen_content:
            dropped["identical_content"] += 1
            continue
        seen_identity.add(record["identity_sha256"])
        seen_content.add(record["content"])
        kept.append(record)
    return kept, dict(dropped)


class DiversityLedger:
    """Shared per-document, per-family and per-template counts across every selected set."""

    def __init__(self) -> None:
        self.documents: Counter[str] = Counter()
        self.families: Counter[str] = Counter()
        self.templates: Counter[str] = Counter()

    def allows(self, record: dict[str, Any]) -> bool:
        return (
            self.documents[record["document_sha256"]] < MAX_PER_DOCUMENT
            and self.families[record["family"]] < MAX_PER_FAMILY
            and (record["template"] is None or self.templates[record["template"]] < MAX_PER_TEMPLATE)
        )

    def add(self, record: dict[str, Any]) -> None:
        self.documents[record["document_sha256"]] += 1
        self.families[record["family"]] += 1
        if record["template"] is not None:
            self.templates[record["template"]] += 1


def select_set(
    pool: list[dict[str, Any]],
    ledger: DiversityLedger,
    *,
    size: int | None,
    coverage_tags: Iterable[str],
    coverage_target: int,
    seed: str,
) -> list[dict[str, Any]]:
    """Document/family-first greedy selection with coverage for under-represented tags.

    Ordering: fewest picks from the same document, then family, then template;
    then the number of still under-covered tags; then a seeded hash. Once all
    coverage targets are met the order is the seeded hash alone.
    """

    coverage_tags = tuple(coverage_tags)
    covered: Counter[str] = Counter()
    remaining = sorted(pool, key=lambda item: seeded_rank(seed, item["identity_sha256"]))
    selected: list[dict[str, Any]] = []
    while remaining and (size is None or len(selected) < size):
        eligible = [record for record in remaining if ledger.allows(record)]
        if not eligible:
            break

        def gaps(record: dict[str, Any]) -> list[str]:
            return [tag for tag in coverage_tags if tag in record["tags"] and covered[tag] < coverage_target]

        choice = min(eligible, key=lambda record: (
            ledger.documents[record["document_sha256"]],
            ledger.families[record["family"]],
            ledger.templates[record["template"]] if record["template"] else 0,
            -len(gaps(record)),
            seeded_rank(seed, record["identity_sha256"]),
        ))
        filled = gaps(choice)
        reason = (
            "coverage:" + ",".join(filled) if filled else "seeded_fill"
        )
        first_in = [
            name for name, count in (
                ("document", ledger.documents[choice["document_sha256"]]),
                ("family", ledger.families[choice["family"]]),
            ) if count == 0
        ]
        if ledger.documents[choice["document_sha256"]]:
            reason += ";second_table_in_document"
        ledger.add(choice)
        covered.update(choice["tags"])
        remaining.remove(choice)
        selected.append({
            **choice, "selection_reason": reason,
            "selection_profile": describe(choice, first_in),
        })
    return selected


def describe(record: dict[str, Any], first_in: list[str]) -> str:
    """Readable inclusion profile, e.g. 'poor + digital + borderless + spans; unique document and family'."""

    tags = record["tags"]
    parts = [record["status"] if record["status"] != "accept" else "accepted control"]
    parts += [tag.split(":", 1)[1] for tag in tags if tag.startswith(("scan:", "border:"))]
    if "rotation:rotated" in tags:
        parts.append("rotated")
    parts += [tag.split(":", 1)[1] for tag in tags if tag.startswith(("struct:", "page:"))]
    parts += ["stage4:" + tag.split(":", 1)[1] for tag in tags if tag.startswith("reason:")]
    novelty = (
        "unique document and family" if first_in == ["document", "family"]
        else f"first in its {first_in[0]}" if first_in
        else "repeat document and family (within caps)"
    )
    return " + ".join(parts) + "; " + novelty


def select_edge_cases(
    pool: list[dict[str, Any]], ledger: DiversityLedger, seed: str,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    for name, required, count in EDGE_CATEGORIES:
        candidates = [
            record for record in pool
            if record["identity_sha256"] not in used and all(tag in record["tags"] for tag in required)
        ]
        picks = select_set(
            candidates, ledger, size=count, coverage_tags=(), coverage_target=0,
            seed=f"{seed}:{name}",
        )
        for pick in picks:
            used.add(pick["identity_sha256"])
            selected.append({**pick, "selection_reason": f"edge:{name};" + pick["selection_reason"]})
    return selected


def capped_capacity(pool: list[dict[str, Any]], seed: str) -> int:
    """How many tables the diversity caps admit if selection ran to exhaustion."""

    return len(select_set(
        pool, DiversityLedger(), size=None, coverage_tags=(), coverage_target=0, seed=seed,
    ))


def build_selection(records: list[dict[str, Any]], seed: str) -> dict[str, Any]:
    """Freeze the evaluation cases from inventory records alone."""

    report: dict[str, Any] = {"seed": seed, "pools": {}}
    ledger = DiversityLedger()
    selected: dict[str, list[dict[str, Any]]] = {}
    deduplicated: dict[str, list[dict[str, Any]]] = {}
    for name, statuses, size in SET_TARGETS:
        raw = [record for record in records if record["status"] in statuses]
        kept, dropped = deduplicate(raw, seed)
        deduplicated[name] = kept
        report["pools"][name] = {
            "discovered": len(raw),
            "documents": len({record["document_sha256"] for record in raw}),
            "after_deduplication": len(kept),
            "deduplication_dropped": dropped,
            "after_diversity_caps": capped_capacity(kept, seed),
            "families": len({record["family"] for record in kept}),
            "templates": len({record["template"] for record in kept if record["template"]}),
            "target": size,
        }
    for name, _statuses, size in SET_TARGETS:
        is_weak = name == "weak"
        selected[name] = select_set(
            deduplicated[name], ledger, size=size,
            coverage_tags=WEAK_COVERAGE_TAGS if is_weak else CONTROL_COVERAGE_TAGS,
            coverage_target=WEAK_COVERAGE_TARGET if is_weak else CONTROL_COVERAGE_TARGET,
            seed=f"{seed}:{name}",
        )
    taken = {record["identity_sha256"] for cases in selected.values() for record in cases}
    edge_pool = [record for record in deduplicated["weak"] if record["identity_sha256"] not in taken]
    selected["edge"] = select_edge_cases(edge_pool, ledger, seed)
    report["pools"]["edge"] = {
        "discovered": len(edge_pool), "target": sum(count for _n, _t, count in EDGE_CATEGORIES),
    }
    cases = [
        {
            "set": name,
            **{key: record[key] for key in (
                "identity_sha256", "document_sha256", "run", "table_id", "page_number",
                "page_table_number", "status", "shape", "tags", "family", "template",
                "selection_reason", "selection_profile",
            )},
        }
        for name in ("weak", "control", "edge") for record in selected[name]
    ]
    return {
        "schema_version": SELECTION_SCHEMA,
        "selection_uses_comparator": False,
        "caps": {
            "per_document": MAX_PER_DOCUMENT, "per_family": MAX_PER_FAMILY,
            "per_template": MAX_PER_TEMPLATE,
        },
        "family_definition": "normalized PDF title (or page-1 text) first 6 words; source URLs not used",
        "report": report,
        "summary": summarize_selection(cases),
        "cases": cases,
    }


def summarize_selection(cases: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    for name in ("weak", "control", "edge"):
        chosen = [case for case in cases if case["set"] == name]
        summary[name] = {
            "cases": len(chosen),
            "documents": len({case["document_sha256"] for case in chosen}),
            "families": len({case["family"] for case in chosen}),
            "max_per_family": max(Counter(case["family"] for case in chosen).values(), default=0),
            "status": dict(Counter(case["status"] for case in chosen)),
            "tags": dict(sorted(Counter(
                tag for case in chosen for tag in case["tags"] if tag.startswith(BREAKDOWN_PREFIXES)
            ).items())),
            "reasons": dict(Counter(case["selection_reason"].split(":", 1)[0] for case in chosen)),
        }
    summary["all"] = {
        "cases": len(cases),
        "documents": len({case["document_sha256"] for case in cases}),
        "families": len({case["family"] for case in cases}),
    }
    return summary


def reusable_outputs(cases: list[dict[str, Any]], roots: Iterable[Path]) -> dict[str, str]:
    """Map selected identities to prior benchmark results that already hold a Chandra table output."""

    wanted = {case["identity_sha256"] for case in cases}
    found: dict[str, str] = {}
    for root in roots:
        cases_path = root / "cases.json"
        if not cases_path.is_file():
            continue
        for prior in read_json(cases_path)["cases"]:
            identity = prior["task"]["source_identity"]["identity_sha256"]
            result = Path(prior["task"]["output_folder"]) / "result.json"
            if identity in wanted and result.is_file() and (Path(prior["task"]["output_folder"]) / "raw.html").is_file():
                found.setdefault(identity, str(result))
    return found


def inference_plan(cases: list[dict[str, Any]], reusable: dict[str, str]) -> dict[str, Any]:
    from chandra_worker import MAX_ATTEMPTS

    new = [case for case in cases if case["identity_sha256"] not in reusable]
    return {
        "selected_cases": len(cases),
        "reusable_existing_chandra_output": len(reusable),
        "need_new_chandra_inference": len(new),
        "new_by_set": dict(Counter(case["set"] for case in new)),
        "minimum_expected_calls": len(new),
        "worker_max_attempts_per_task": MAX_ATTEMPTS,
        "maximum_calls_single_queue_attempt": len(new) * MAX_ATTEMPTS,
        "maximum_calls_if_queue_retries": len(new) * MAX_ATTEMPTS * QUEUE_MAX_ATTEMPTS,
        "queue_max_attempts_assumed": QUEUE_MAX_ATTEMPTS,
        "note": "Parse failures never re-request; only truncation, repetition and transport errors retry.",
    }


def select(args: argparse.Namespace) -> None:
    eval_root = args.eval_root.resolve(strict=True)
    if SELECTION_PATH.exists() and not args.overwrite:
        raise FileExistsError(f"Selection is frozen: {SELECTION_PATH} (use --overwrite)")
    selection = build_selection(load_inventory(eval_root), args.seed)
    selection["inference_plan"] = inference_plan(
        selection["cases"], reusable_outputs(selection["cases"], PRIOR_BENCHMARK_ROOTS),
    )
    write_json(SELECTION_PATH, selection)
    write_json(eval_root / "selection_report.json", selection)
    print(json.dumps({
        "report": selection["report"], "summary": selection["summary"],
        "inference_plan": selection["inference_plan"],
    }, indent=2))


def prepare(args: argparse.Namespace) -> None:
    """Render crops and evidence for frozen cases and write the Chandra task file."""

    from table_recovery import build_shadow_tasks

    eval_root = args.eval_root.resolve(strict=True)
    selection = read_json(SELECTION_PATH)
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in selection["cases"]:
        by_run[case["run"]].append(case)
    tasks, cases = [], []
    for run_name, chosen in sorted(by_run.items()):
        run = Path(run_name)
        manifest = read_json(run / "routing_manifest.json")
        pdf = benchmark.source_pdf_for_run(run, manifest)
        tables, _references = build_canonical_tables(read_json(run / "document.json"))
        wanted = {case["identity_sha256"]: case for case in chosen}
        ordinals: dict[int, int] = defaultdict(int)
        matched, overrides, originals = [], {}, {}
        for table in tables:
            number = int(table.get("page_number", 0) or 0)
            ordinals[number] += 1
            identity = table_source_identity(table, chosen[0]["document_sha256"], ordinals[number])
            if identity["identity_sha256"] in wanted:
                matched.append(table)
                overrides[str(table["table_id"])] = identity
                originals[identity["identity_sha256"]] = table
        if len(matched) != len(wanted):
            raise ValueError(f"Selected tables changed in {run}")
        built = build_shadow_tasks(
            matched, pdf, eval_root, read_json(run / "pymupdf_inspection.json"), ["eng", "fra"],
            benchmark_only_ids=set(originals), work_root=eval_root, identity_overrides=overrides,
        )
        if len(built) != len(matched):
            raise ValueError(f"Could not prepare every selected table in {run}")
        for task in built:
            digest = task["source_identity"]["identity_sha256"]
            case, table = wanted[digest], originals[digest]
            task["source_pdf"] = str(pdf)
            task["priority"] = "table_recovery_benchmark"
            task["benchmark_only"] = table["quality"]["status"] == "accept"
            tasks.append(task)
            cases.append({
                "task": task, "original": table, "source_run": str(run),
                "control_label": f"{case['set']}:{case['selection_reason']}",
                "set": case["set"], "tags": case["tags"],
            })
    (eval_root / "chandra_table_recovery_tasks.jsonl").write_text(
        "".join(json.dumps(task, ensure_ascii=False) + "\n" for task in tasks), encoding="utf-8",
    )
    write_json(eval_root / "cases.json", {"cases": cases})
    print(f"Prepared {len(tasks)} Chandra tasks for {len(selection['cases'])} selected cases")


def blinding_key(eval_root: Path) -> bytes:
    path = eval_root / "private" / "blinding_key"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(path.parent, 0o700)
        path.write_bytes(secrets.token_bytes(32))
        os.chmod(path, 0o600)
    return path.read_bytes()


def blind_assignment(key: bytes, identity: str) -> dict[str, str]:
    digest = hmac.new(key, identity.encode(), hashlib.sha256).hexdigest()
    chandra_is_a = int(digest[0], 16) % 2 == 1
    return {
        "token": digest[:16],
        "A": "chandra" if chandra_is_a else "original",
        "B": "original" if chandra_is_a else "chandra",
    }


def render_table_html(table: dict[str, Any] | None) -> str:
    """Render canonical cells as a grid; identical styling for either source."""

    if not table:
        return "<p class=empty>[no table produced]</p>"
    covered: set[tuple[int, int]] = set()
    by_start = {(int(cell["row_start"]), int(cell["column_start"])): cell for cell in table.get("cells") or []}
    rows = []
    for row in range(int(table.get("row_count") or 0)):
        parts = []
        for column in range(int(table.get("column_count") or 0)):
            if (row, column) in covered:
                continue
            cell = by_start.get((row, column))
            if cell is None:
                parts.append("<td></td>")
                continue
            row_span, column_span = int(cell.get("row_span", 1)), int(cell.get("column_span", 1))
            covered.update((r, c) for r in range(row, row + row_span) for c in range(column, column + column_span))
            role = (
                "section" if cell.get("is_row_section") else
                "header" if cell.get("is_column_header") or cell.get("is_row_header") else "data"
            )
            tag = "th" if role != "data" else "td"
            parts.append(
                f'<{tag} class={role} rowspan={row_span} colspan={column_span}>'
                f'{html.escape(str(cell.get("text") or ""))}</{tag}>'
            )
        rows.append("<tr>" + "".join(parts) + "</tr>")
    return "<table>" + "".join(rows) + "</table>"


def render_candidate(value: dict[str, Any] | list[dict[str, Any]] | None) -> str:
    parts = value if isinstance(value, list) else [value]
    return "".join(f"<p class=part>Table {index}</p>{render_table_html(part)}" for index, part in enumerate(parts, 1))


BLIND_STYLE = (
    "body{font-family:sans-serif;margin:1em}section{border-top:3px solid #333;padding:1em 0}"
    "table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #999;padding:2px 4px;vertical-align:top}"
    "th.header{background:#eef}th.section{background:#efe}.pair{display:flex;gap:1em}.pair>div{flex:1;overflow:auto}"
    "img{max-width:100%;border:1px solid #ccc}"
)
BLIND_SCRIPT = """
function exportLabels(){const out=[];document.querySelectorAll('section[data-token]').forEach(s=>{
const c=s.querySelector('input[type=radio]:checked');if(!c)return;
out.push({token:s.dataset.token,choice:c.value,notes:s.querySelector('textarea').value,
reviewer:document.getElementById('reviewer').value,reviewed_at:new Date().toISOString()});});
const blob=new Blob([JSON.stringify({schema_version:'blind-judgments-1.0',batch:document.body.dataset.batch,judgments:out},null,2)],{type:'application/json'});
const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=document.body.dataset.batch+'-judgments.json';a.click();}
"""


def render_blind_case(token: str, crop_png: bytes, table_a: Any, table_b: Any) -> str:
    """One blinded review case: source crop and two anonymous candidates, no recommendation."""

    image = base64.b64encode(crop_png).decode()
    choices = "".join(
        f'<label><input type=radio name="{token}" value="{choice}"> {choice.replace("_", " ")}</label> '
        for choice in BLIND_CHOICES
    )
    return (
        f'<section data-token="{token}"><h2>Case {token}</h2>'
        f'<img src="data:image/png;base64,{image}">'
        f'<div class=pair><div><h3>Candidate A</h3>{render_candidate(table_a)}</div>'
        f'<div><h3>Candidate B</h3>{render_candidate(table_b)}</div></div>'
        f'<p>{choices}</p><textarea rows=2 cols=80 placeholder=notes></textarea></section>'
    )


def replay_candidates(case: dict[str, Any]) -> dict[str, Any]:
    """Current parser/normalizer output for one case; no comparator involved."""

    replay = benchmark.replay_case(case)
    return {
        "replay": replay,
        "chandra_view": replay["candidate"] or (replay["parts"] or None),
    }


def review_bundle(args: argparse.Namespace) -> None:
    eval_root = args.eval_root.resolve(strict=True)
    key = blinding_key(eval_root)
    cases = read_json(eval_root / "cases.json")["cases"]
    mapping_path = eval_root / "private" / "blinding_map.json"
    mapping = read_json(mapping_path) if mapping_path.is_file() else {}
    ordered = sorted(cases, key=lambda case: blind_assignment(key, case["task"]["source_identity"]["identity_sha256"])["token"])
    output = eval_root / "review" / "blind"
    output.mkdir(parents=True, exist_ok=True)
    reviewable, skipped = [], []
    for case in ordered:
        replayed = replay_candidates(case)
        if replayed["chandra_view"] is None:
            # A missing candidate would reveal which side is Chandra, so it is not blind-reviewable.
            inference = replayed["replay"]["inference"]["inference_status"]
            parse = (replayed["replay"]["replayed"]["table_parse"] or {}).get("status")
            skipped.append({
                "identity_sha256": case["task"]["source_identity"]["identity_sha256"],
                "set": case.get("set"),
                "reason": f"inference:{inference}" if inference != "success" else f"parser:{parse}",
            })
            continue
        reviewable.append((case, replayed))
    for start in range(0, len(reviewable), args.batch_size):
        batch = f"batch-{start // args.batch_size + 1:02d}"
        sections = []
        for case, replayed in reviewable[start:start + args.batch_size]:
            identity = case["task"]["source_identity"]["identity_sha256"]
            assignment = blind_assignment(key, identity)
            views = {"original": replayed["replay"]["original"], "chandra": replayed["chandra_view"]}
            candidate_hash = hashlib.sha256(json.dumps(views["chandra"], sort_keys=True, default=str).encode()).hexdigest()
            mapping[assignment["token"]] = {
                "identity_sha256": identity, "set": case.get("set"), "A": assignment["A"],
                "B": assignment["B"], "candidate_sha256": candidate_hash, "batch": batch,
                "multi_table": isinstance(views["chandra"], list),
            }
            sections.append(render_blind_case(
                assignment["token"], Path(case["task"]["image"]).read_bytes(),
                views[assignment["A"]], views[assignment["B"]],
            ))
        (output / f"{batch}.html").write_text(
            f"<!doctype html><meta charset=utf-8><title>{batch}</title><style>{BLIND_STYLE}</style>"
            f"<script>{BLIND_SCRIPT}</script><body data-batch={batch}><h1>Blind table review {batch}</h1>"
            "<p>Reviewer: <input id=reviewer> <button onclick=exportLabels()>Export judgments</button></p>"
            + "".join(sections) + "</body>",
            encoding="utf-8",
        )
    write_json(mapping_path, mapping)
    os.chmod(mapping_path, 0o600)
    write_json(eval_root / "review" / "not_reviewable.json", {"cases": skipped})
    print(f"Wrote {len(reviewable)} blinded cases to {output}; {len(skipped)} not reviewable")


def load_labels() -> dict[str, Any]:
    if LABELS_PATH.is_file():
        return read_json(LABELS_PATH)
    return {"schema_version": LABELS_SCHEMA, "labels": {}}


def preference(choice: str, assignment: dict[str, str]) -> str:
    if choice in {"A_better", "B_better"}:
        return f"{assignment[choice[0]]}_better"
    return choice


def import_judgments(
    labels: dict[str, Any], judgments: list[dict[str, Any]], mapping: dict[str, Any],
) -> int:
    """Merge blind judgments; the A/B → source mapping is applied only here."""

    count = 0
    for judgment in judgments:
        if judgment["choice"] not in BLIND_CHOICES:
            raise ValueError(f"Unknown choice: {judgment['choice']}")
        assignment = mapping[judgment["token"]]
        entry = labels["labels"].setdefault(assignment["identity_sha256"], {})
        entry.update({
            "set": assignment["set"],
            "blinded": True,
            "blind_choice": judgment["choice"],
            "human_preference": preference(judgment["choice"], assignment),
            "candidate_sha256": assignment["candidate_sha256"],
            "reviewer": judgment.get("reviewer") or None,
            "reviewed_at": judgment.get("reviewed_at"),
            "notes": judgment.get("notes") or "",
        })
        entry.setdefault("raw_model_quality", None)
        entry.setdefault("downstream_failure_stage", None)
        count += 1
    return count


def import_attribution(labels: dict[str, Any], rows: list[dict[str, Any]]) -> int:
    """Merge post-reveal attribution; only for cases already judged blind."""

    for row in rows:
        entry = labels["labels"].get(row["identity_sha256"])
        if not entry or "human_preference" not in entry:
            raise ValueError(f"Attribution before blind judgment: {row['identity_sha256']}")
        if row["raw_model_quality"] not in RAW_MODEL_QUALITY or row["downstream_failure_stage"] not in FAILURE_STAGES:
            raise ValueError(f"Invalid attribution: {row}")
        entry["raw_model_quality"] = row["raw_model_quality"]
        entry["downstream_failure_stage"] = row["downstream_failure_stage"]
    return len(rows)


def import_labels(args: argparse.Namespace) -> None:
    eval_root = args.eval_root.resolve(strict=True)
    labels = load_labels()
    value = read_json(args.file)
    if "judgments" in value:
        count = import_judgments(labels, value["judgments"], read_json(eval_root / "private" / "blinding_map.json"))
    else:
        count = import_attribution(labels, value["attributions"])
    write_json(LABELS_PATH, labels)
    print(f"Imported {count} entries into {LABELS_PATH}")


def score(args: argparse.Namespace) -> None:
    """Replay stored Chandra results and run both comparators; written apart from labels."""

    from table_recovery import TableRecoveryComparator

    eval_root = args.eval_root.resolve(strict=True)
    comparator = TableRecoveryComparator()
    rows = []
    for case in read_json(eval_root / "cases.json")["cases"]:
        replay = benchmark.replay_case(case)
        evidence = read_json(Path(replay["task"]["evidence_file"]))
        arguments = (
            replay["original"], replay["candidate"], replay["task"],
            replay["replayed"], evidence, replay["identity"],
        )
        default = comparator.compare(*arguments)
        located = comparator.compare(*arguments, geometry=True)
        native = len(evidence.get("native_words") or [])
        ocr = len(evidence.get("tesseract_words") or [])
        rows.append({
            "identity_sha256": replay["identity_sha256"],
            "set": case.get("set"),
            "tags": sorted(set(case.get("tags") or []) | {
                "evidence:native" if native and not ocr else
                "evidence:ocr_only" if ocr and not native else
                "evidence:mixed" if native and ocr else "evidence:none",
            }),
            "inference_status": replay["inference"]["inference_status"],
            "table_parse": (replay["replayed"]["table_parse"] or {}).get("status"),
            "default": {"recommendation": default["recommendation"], "reasons": default["reasons"]},
            "geometry": {
                "recommendation": located["recommendation"], "reasons": located["reasons"],
                "proofs": located["proofs"],
            },
        })
    write_json(eval_root / "eval_scores.json", {"schema_version": "chandra-table-recovery-eval-scores-1.0", "cases": rows})
    print(f"Scored {len(rows)} cases")


def decision(recommendation: str, human: str | None) -> str | None:
    """Only 'chandra_better' justifies replacement; anything else accepted is a false accept."""

    if human in {None, "cannot_determine"}:
        return None
    if recommendation == "chandra":
        return "true_accept" if human == "chandra_better" else "false_accept"
    return "false_reject" if human == "chandra_better" else "true_reject"


def group_metrics(rows: list[dict[str, Any]], labels: dict[str, Any], key: str) -> dict[str, Any]:
    humans = [(labels.get(row["identity_sha256"]) or {}).get("human_preference") for row in rows]
    outcomes = Counter(
        decision(row[key]["recommendation"], human) for row, human in zip(rows, humans)
    )
    ta, fa, fr = outcomes["true_accept"], outcomes["false_accept"], outcomes["false_reject"]
    return {
        "cases": len(rows),
        "chandra_inference_success": sum(row["inference_status"] == "success" for row in rows),
        "parser_success": sum(row["table_parse"] in {"single_table", "multi_table"} for row in rows),
        "single_table": sum(row["table_parse"] == "single_table" for row in rows),
        "multi_table": sum(row["table_parse"] == "multi_table" for row in rows),
        "human": dict(Counter(human or "unlabeled" for human in humans)),
        "routing_or_non_table": sum(
            human == "not_a_table"
            or (labels.get(row["identity_sha256"]) or {}).get("downstream_failure_stage") == "routing"
            for row, human in zip(rows, humans)
        ),
        "recommend_chandra": sum(row[key]["recommendation"] == "chandra" for row in rows),
        "true_accepts": ta, "false_accepts": fa, "false_rejects": fr,
        "true_rejects": outcomes["true_reject"], "excluded_unlabeled_or_undetermined": outcomes[None],
        "recovery_precision": round(ta / (ta + fa), 4) if ta + fa else None,
        "recovery_recall": round(ta / (ta + fr), 4) if ta + fr else None,
    }


def compute_metrics(rows: list[dict[str, Any]], labels: dict[str, Any]) -> dict[str, Any]:
    groups = {name: [row for row in rows if row["set"] == name] for name in ("weak", "control", "edge")}
    result: dict[str, Any] = {
        key: {name: group_metrics(group, labels, key) for name, group in groups.items()}
        for key in ("default", "geometry")
    }
    breakdown: dict[str, dict[str, Any]] = {}
    for name, group in groups.items():
        tags = sorted({tag for row in group for tag in row["tags"] if tag.startswith(BREAKDOWN_PREFIXES)})
        breakdown[name] = {}
        for tag in tags:
            metrics = group_metrics([row for row in group if tag in row["tags"]], labels, "geometry")
            breakdown[name][tag] = {
                key: metrics[key] for key in (
                    "cases", "recommend_chandra", "true_accepts", "false_accepts",
                    "false_rejects", "recovery_precision", "recovery_recall",
                )
            } | {"small_sample": metrics["cases"] < 5}
    result["geometry_breakdown"] = breakdown
    result["safety_gate_zero_false_accepts"] = all(
        result["geometry"][name]["false_accepts"] == 0 for name in groups
    )
    return result


def metrics(args: argparse.Namespace) -> None:
    eval_root = args.eval_root.resolve(strict=True)
    rows = read_json(eval_root / "eval_scores.json")["cases"]
    value = compute_metrics(rows, load_labels()["labels"])
    write_json(eval_root / "eval_metrics.json", value)
    print(json.dumps({key: value[key] for key in ("default", "geometry", "safety_gate_zero_false_accepts")}, indent=2))


def reveal(args: argparse.Namespace) -> None:
    """After blind judgment only: show identities, recommendation and an attribution form."""

    eval_root = args.eval_root.resolve(strict=True)
    labels = load_labels()["labels"]
    scores = {row["identity_sha256"]: row for row in read_json(eval_root / "eval_scores.json")["cases"]}
    sections = []
    for identity, entry in sorted(labels.items()):
        if "human_preference" not in entry or identity not in scores:
            continue
        row = scores[identity]
        options = lambda name, values: "".join(  # noqa: E731
            f'<label><input type=radio name="{name}-{identity}" value="{value}"> {value}</label> ' for value in values
        )
        sections.append(
            f'<section data-identity="{identity}"><h2>{identity[:16]}</h2>'
            f"<p>Your judgment: <b>{html.escape(entry['human_preference'])}</b> (blind choice {entry['blind_choice']})</p>"
            f"<pre>{html.escape(json.dumps(row, indent=2))}</pre>"
            f"<p>Raw Chandra output: {options('raw', RAW_MODEL_QUALITY)}</p>"
            f"<p>Downstream failure stage: {options('stage', FAILURE_STAGES)}</p></section>"
        )
    script = """
function exportAttribution(){const out=[];document.querySelectorAll('section[data-identity]').forEach(s=>{
const r=s.querySelector('input[name^=raw]:checked'),t=s.querySelector('input[name^=stage]:checked');
if(r&&t)out.push({identity_sha256:s.dataset.identity,raw_model_quality:r.value,downstream_failure_stage:t.value});});
const blob=new Blob([JSON.stringify({attributions:out},null,2)],{type:'application/json'});
const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='attribution.json';a.click();}"""
    output = eval_root / "review" / "reveal.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        f"<!doctype html><meta charset=utf-8><style>{BLIND_STYLE}</style><script>{script}</script>"
        "<h1>Post-judgment reveal</h1><button onclick=exportAttribution()>Export attribution</button>"
        + "".join(sections), encoding="utf-8",
    )
    print(f"Revealed {len(sections)} judged cases in {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("inventory")
    command.add_argument("--run-root", type=Path, required=True)
    command.add_argument("--eval-root", type=Path, required=True)
    command = commands.add_parser("select")
    command.add_argument("--eval-root", type=Path, required=True)
    command.add_argument("--seed", default=DEFAULT_SEED)
    command.add_argument("--overwrite", action="store_true")
    command = commands.add_parser("review-bundle")
    command.add_argument("--eval-root", type=Path, required=True)
    command.add_argument("--batch-size", type=int, default=25)
    command = commands.add_parser("import-labels")
    command.add_argument("--eval-root", type=Path, required=True)
    command.add_argument("--file", type=Path, required=True)
    for name in ("prepare", "score", "metrics", "reveal"):
        commands.add_parser(name).add_argument("--eval-root", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    {
        "inventory": inventory, "select": select, "prepare": prepare,
        "review-bundle": review_bundle, "import-labels": import_labels,
        "score": score, "metrics": metrics, "reveal": reveal,
    }[args.command](args)


if __name__ == "__main__":
    main()
