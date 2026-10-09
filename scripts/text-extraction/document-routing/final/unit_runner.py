"""Work-unit stages: CPU extraction, batched model inference, durable commit.

Each stage is idempotent and resumes from the unit journal:

* ``run_cpu``     materialize -> inspect -> extract -> append model task batch
* ``run_models``  process one model kind's batched tasks against an endpoint
* ``run_commit``  assemble -> validate -> Parquet/TAR segment -> verify ->
                  journal ``complete`` -> delete scratch; ``commit.json`` once
                  every document is terminal

The existing pipeline still expects one run folder per document, so the
document scratch folder is that folder; it is deleted after durable commit.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from work_units import (
    DEFAULT_MAX_ATTEMPTS,
    LEASE_SECONDS,
    UnitLease,
    WorkUnit,
    append_jsonl,
    default_owner,
    read_jsonl,
    write_json,
)

FINAL = Path(__file__).resolve().parent
MODEL_KINDS = {"chandra": "chandra_tasks.jsonl", "granite": "picture_tasks.jsonl"}
DOCLING_PYTHON = os.environ.get(
    "S1_DOCLING_PYTHON", "/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-docling/bin/python"
)


def source_uri(source: dict[str, Any]) -> str:
    uri = f"{source['archive']}#offset={source['record_offset']}"
    return f"{uri}!{source['zip_member']}" if source.get("zip_member") else uri


def task_key(document_id: str, kind: str, task: dict[str, Any]) -> str:
    return f"{document_id}:{kind}:{task['page_number']}:{task.get('picture_number', 0)}"


def document_stage(entry: dict[str, Any] | None) -> str:
    return (entry or {}).get("stage", "") if (entry or {}).get("state") == "running" else ""


# ---------------------------------------------------------------------------
# CPU stage
# ---------------------------------------------------------------------------


def _materialize_and_inspect(unit: WorkUnit, document: dict[str, Any], protected: list[Path]) -> None:
    from inspection import run_inspection
    from warc_sources import ensure_outside, materialize, materialize_file

    folder = unit.scratch / document["document_id"]
    ensure_outside(folder, protected)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(mode=0o700, parents=True)
    source = document["sources"][0]
    is_archive = source["archive"].endswith((".warc.gz", ".warc", ".arc.gz", ".arc"))
    (materialize if is_archive else materialize_file)(source, folder / "source.pdf")
    run_inspection(folder / "source.pdf", folder, unit.scratch)


def _classify_cpu_error(error: BaseException, stage: str) -> str:
    if isinstance(error, MemoryError):
        return "resource_failure"
    if stage == "materialize":
        return "invalid_input" if "source_hash_mismatch" in str(error) or isinstance(error, (KeyError, ValueError)) else "transient_failure"
    if stage == "inspect":
        return "invalid_input"
    return "extraction_failure"


RESULT_PREFIX = "S1RESULT "
DOCLING_MIN_TIMEOUT = 600
DOCLING_SECONDS_PER_PAGE = 60


def _extract(unit: WorkUnit, document_ids: list[str], workers: int,
             on_result: Any) -> None:
    """Run Docling extraction in persistent docling-env worker processes.

    Each result is handed to ``on_result`` as soon as it arrives. A worker
    that dies is replaced; the document it was processing is marked a
    resource failure and the remaining documents continue.
    """

    lock = threading.Lock()
    partitions = [document_ids[index::workers] for index in range(workers)]

    def deliver(result: dict[str, Any]) -> None:
        with lock:
            on_result(result)

    def drive(partition: list[str]) -> None:
        remaining = list(partition)
        while remaining:
            process = subprocess.Popen(
                [DOCLING_PYTHON, str(Path(__file__).resolve()), "extract-worker", "--scratch", str(unit.scratch)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            assert process.stdin and process.stdout
            process.stdin.write("".join(f"{document_id}\n" for document_id in remaining))
            process.stdin.close()
            for line in process.stdout:
                if not line.startswith(RESULT_PREFIX):
                    continue
                result = json.loads(line[len(RESULT_PREFIX):])
                remaining.remove(result["doc"])
                deliver(result)
            code = process.wait()
            if remaining:
                deliver({"doc": remaining.pop(0), "ok": False, "state": "resource_failure",
                         "error": f"extraction worker exited with {code}"})

    threads = [threading.Thread(target=drive, args=(partition,)) for partition in partitions if partition]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def extract_worker(scratch: Path) -> None:
    """Docling-env worker: extract each document ID read from stdin."""

    from pipeline import create_docling_converter, read_json, run_docling_extraction
    from forms import run_form_processing

    converters: dict[tuple[bool, int], Any] = {}
    for line in sys.stdin:
        document_id = line.strip()
        if not document_id:
            continue
        folder = scratch / document_id
        started = time.perf_counter()
        try:
            inspection = folder / "pymupdf_inspection.json"
            details = read_json(inspection)
            scanned = bool(details.get("document_is_scanned_candidate"))
            # Docling's timeout covers the whole document and silently drops
            # the remaining pages, so the budget must grow with page count.
            budget = DOCLING_MIN_TIMEOUT
            while budget < DOCLING_SECONDS_PER_PAGE * int(details.get("page_count") or 0):
                budget *= 2
            if (scanned, budget) not in converters:
                converters[(scanned, budget)] = create_docling_converter(["eng", "fra"], scanned, budget)
            run_docling_extraction(
                pdf_path=folder / "source.pdf", output_folder=folder, inspection_path=inspection,
                languages=["eng", "fra"], chandra_routing_mode="enabled", force_chandra_pages=set(),
                converter=converters[(scanned, budget)],
            )
            run_form_processing(output_folder=folder)
            result = {"doc": document_id, "ok": True}
        except MemoryError as error:
            result = {"doc": document_id, "ok": False, "state": "resource_failure", "error": repr(error)}
        except Exception as error:
            result = {"doc": document_id, "ok": False, "state": "extraction_failure",
                      "error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()[-2000:]}
        result["seconds"] = round(time.perf_counter() - started, 3)
        print(RESULT_PREFIX + json.dumps(result), flush=True)


def append_model_tasks(unit: WorkUnit, document_ids: list[str]) -> dict[str, int]:
    """Copy each document's model tasks into one batch file per model kind."""

    counts = {}
    for kind, filename in MODEL_KINDS.items():
        batch = unit.folder / "models" / f"{kind}.tasks.jsonl"
        known = {entry["key"] for entry in read_jsonl(batch)}
        new = []
        for document_id in document_ids:
            for task in read_jsonl(unit.scratch / document_id / filename):
                key = task_key(document_id, kind, task)
                if key not in known:
                    new.append({"key": key, "doc": document_id, "task": task})
        append_jsonl(batch, new)
        counts[kind] = len(new)
    return counts


def run_cpu(unit: WorkUnit, protected: list[Path], workers: int = 4) -> dict[str, Any]:
    """Bring every workable document of the unit to the ``extracted`` stage."""

    started = time.time()
    with unit.lease():
        unit.event("cpu_start", owner=os.environ.get("SLURM_JOB_ID"))
        states = unit.states()
        to_extract: list[str] = []
        for document in unit.workable():
            document_id = document["document_id"]
            if document.get("duplicate_of_unit"):
                unit.record(document_id, "duplicate", duplicate_of_unit=document["duplicate_of_unit"])
                continue
            stage = document_stage(states.get(document_id))
            folder = unit.scratch / document_id
            if stage in ("extracted",) and (folder / "routing_manifest.json").exists():
                continue
            if stage == "inspected" and (folder / "pymupdf_inspection.json").exists():
                to_extract.append(document_id)
                continue
            try:
                _materialize_and_inspect(unit, document, protected)
            except Exception as error:
                state = _classify_cpu_error(error, "materialize" if not (folder / "source.pdf").exists() else "inspect")
                unit.record(document_id, state, stage="inspect", error=f"{type(error).__name__}: {error}")
                continue
            unit.record(document_id, "running", stage="inspected")
            to_extract.append(document_id)
        counts = {"extracted": 0, "failed": 0}
        task_counts = {kind: 0 for kind in MODEL_KINDS}

        def on_result(result: dict[str, Any]) -> None:
            if not result["ok"]:
                unit.record(result["doc"], result["state"], stage="extract", error=result.get("error"),
                            seconds=result.get("seconds"))
                counts["failed"] += 1
                return
            for kind, added in append_model_tasks(unit, [result["doc"]]).items():
                task_counts[kind] += added
            unit.record(result["doc"], "running", stage="extracted", seconds=result.get("seconds"))
            counts["extracted"] += 1

        if to_extract:
            _extract(unit, to_extract, workers, on_result)
        unit.event("cpu_done", **counts, model_tasks=task_counts, seconds=round(time.time() - started, 1))
    return {**counts, "model_tasks": task_counts}


# ---------------------------------------------------------------------------
# Model stage (runs in the model client environment)
# ---------------------------------------------------------------------------


def _model_results(unit: WorkUnit, kind: str) -> dict[str, dict[str, Any]]:
    latest = {}
    for entry in read_jsonl(unit.folder / "models" / f"{kind}.results.jsonl"):
        latest[entry["key"]] = entry
    return latest


def _run_chandra_task(item: dict[str, Any], endpoint: str, model_id: str) -> dict[str, Any]:
    import chandra_worker

    task = item["task"]
    run_folder = Path(task["source_run_folder"]).resolve()
    result = chandra_worker.process_task(task, {run_folder}, endpoint=endpoint, model_id=model_id,
                                         request_id_prefix=item["key"])
    chandra_worker.write_result(task, result)
    from content_coverage import compact_model_evidence
    return {"status": result.get("status"), "error": result.get("error"),
            "evidence": compact_model_evidence(result, "chandra")}


def _run_granite_task(item: dict[str, Any], endpoint: str, model_id: str) -> dict[str, Any]:
    from common import detect_english_french_language, read_optional_text, write_json as write_run_json
    from vision import process_granite_endpoint_task, validate_granite_task

    task = validate_granite_task(item["task"], {Path(item["task"]["source_run_folder"]).resolve()})
    run_folder = Path(task["source_run_folder"])
    output = Path(task["output_folder"])
    detection = detect_english_french_language(read_optional_text(run_folder / "document.md") or "")
    metadata: dict[str, Any] = {}
    worker_attempts = []
    for attempt in range(1, DEFAULT_MAX_ATTEMPTS + 1):
        temporary = output.with_name(f".{output.name}.attempt")
        shutil.rmtree(temporary, ignore_errors=True)
        try:
            metadata = process_granite_endpoint_task(
                {**task, "output_folder": str(temporary)}, run_folder / "picture_tasks.jsonl",
                "auto", detection, endpoint, model_id, temporary, request_id_prefix=f"{item['key']}:{attempt}",
            )
        except ValueError as error:
            metadata = {"status": "failed", "error": f"{type(error).__name__}: {error}",
                        **getattr(error, "component_evidence", {}),
                        "model_requests": getattr(error, "model_requests", []),
                        "output_warnings": getattr(error, "output_warnings", [])}
            raw_summaries = getattr(error, "raw_summary_attempts", [])
            metadata["description_failure_reason"] = metadata["error"]
            if raw_summaries:
                metadata["description_status"] = "invalid"
                metadata["rejected_description_excerpt"] = str(raw_summaries[-1])[:2000]
                metadata["rejected_description_characters"] = len(str(raw_summaries[-1]))
        from content_coverage import compact_model_evidence
        current_evidence = compact_model_evidence(metadata, "granite")
        worker_attempts.append({key: current_evidence.get(key) for key in (
            "execution_status", "error", "error_category", "request_count", "warnings")})
        if metadata.get("status") == "success" or attempt == DEFAULT_MAX_ATTEMPTS:
            break
    metadata["worker_attempt_count"] = len(worker_attempts)
    metadata["worker_attempts"] = worker_attempts
    temporary.mkdir(parents=True, exist_ok=True)
    write_run_json(temporary / "granite_metadata.json", metadata)
    shutil.rmtree(output, ignore_errors=True)
    os.rename(temporary, output)
    from content_coverage import compact_model_evidence
    return {"status": metadata.get("status"), "error": metadata.get("error"),
            "evidence": compact_model_evidence(metadata, "granite")}


def run_models(unit: WorkUnit, kind: str, endpoint: str, model_id: str, concurrency: int = 8,
               retry_failed: bool = False) -> dict[str, int]:
    """Process all unresolved tasks of one model kind; one results line per task.

    ``retry_failed`` also re-runs tasks whose final result was not a success
    (e.g. after an infrastructure fault such as a wrong endpoint).
    """

    runner = _run_chandra_task if kind == "chandra" else _run_granite_task
    with UnitLease(unit.folder / f"lease-{kind}.json", default_owner(), LEASE_SECONDS):
        done = _model_results(unit, kind)

        def unresolved(key: str) -> bool:
            result = done.get(key, {})
            return result.get("final") is not True or (retry_failed and result.get("status") != "success")

        pending = [item for item in read_jsonl(unit.folder / "models" / f"{kind}.tasks.jsonl")
                   if unresolved(item["key"])]
        results_path = unit.folder / "models" / f"{kind}.results.jsonl"
        lock = threading.Lock()
        counts = {"processed": 0, "failed": 0, "transient": 0}

        def process(item: dict[str, Any]) -> None:
            started = time.perf_counter()
            previous = done.get(item["key"], {})
            attempt = int(previous.get("attempt", 0)) + 1
            try:
                outcome = runner(item, endpoint, model_id)
                final = True
            except Exception as error:
                from content_coverage import compact_model_evidence
                outcome = {"status": "transient_failure", "error": f"{type(error).__name__}: {error}"}
                outcome["evidence"] = compact_model_evidence({**outcome,
                    "model_requests": getattr(error, "model_requests", []),
                    "output_warnings": getattr(error, "output_warnings", []),
                    **getattr(error, "component_evidence", {})}, kind)
                final = attempt - int(previous.get("retry_base", 0)) >= DEFAULT_MAX_ATTEMPTS
            entry = {"key": item["key"], "doc": item["doc"], "attempt": attempt, "final": final,
                     "seconds": round(time.perf_counter() - started, 3), **outcome}
            if previous.get("final") is True:
                entry["retry_base"] = attempt - 1
            elif "retry_base" in previous:
                entry["retry_base"] = previous["retry_base"]
            with lock:
                append_jsonl(results_path, [entry])
                counts["processed"] += 1
                counts["failed"] += outcome.get("status") != "success"
                counts["transient"] += not final

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            list(executor.map(process, pending))
    return counts


# ---------------------------------------------------------------------------
# Commit stage
# ---------------------------------------------------------------------------


def _ready_for_commit(document_id: str, tasks: dict[str, set[str]],
                      results: dict[str, dict[str, Any]]) -> bool:
    return all(results.get(key, {}).get("final") is True for key in tasks.get(document_id, ()))


def _reconcile_segments(unit: WorkUnit, states: dict[str, dict[str, Any]]) -> set[str]:
    """Journal documents that are in a verified segment but not yet complete."""

    from dataset_output import verify_documents

    recorded: set[str] = set()
    for manifest_path in sorted((unit.folder / "segments").glob("seg-*.json")):
        manifest = json.loads(manifest_path.read_text())
        recorded.update(manifest.get("duplicate_ids", []))
        missing = [doc for doc in manifest["document_ids"] if states.get(doc, {}).get("state") != "complete"]
        if missing:
            verify_documents(unit.folder / "segments" / manifest["documents_file"], manifest["document_ids"])
            unit.record_many((doc, "complete", {"segment": manifest["segment"], "recovered": True}) for doc in missing)
        for doc in manifest["document_ids"]:
            shutil.rmtree(unit.scratch / doc, ignore_errors=True)
    return recorded


def run_commit(unit: WorkUnit, segment_size: int = 100) -> dict[str, Any]:
    """Durably commit every document whose extraction and model results are ready."""

    from document_assembly import assemble_document, validate_document
    from dataset_output import attach_assets, document_row, write_segment

    started = time.time()
    with unit.lease():
        plan = {document["document_id"]: document for document in unit.documents()}
        states = unit.states()
        provenance_done = _reconcile_segments(unit, states)
        states = unit.states()
        tasks: dict[str, set[str]] = {}
        results: dict[str, dict[str, Any]] = {}
        for kind in MODEL_KINDS:
            for item in read_jsonl(unit.folder / "models" / f"{kind}.tasks.jsonl"):
                tasks.setdefault(item["doc"], set()).add(item["key"])
            results.update(_model_results(unit, kind))
        ready = [doc for doc, entry in states.items()
                 if document_stage(entry) == "extracted" and _ready_for_commit(doc, tasks, results)]
        duplicates = [doc for doc, entry in states.items()
                      if entry["state"] == "duplicate" and doc not in provenance_done]
        # Numbers must never repeat: published segments keep their manifests,
        # and a reopened unit remembers its earlier commit in commit.prev.json.
        used = [int(path.stem.split("-")[1]) for path in (unit.folder / "segments").glob("seg-*.json")]
        previous = unit.folder / "commit.prev.json"
        if previous.exists():
            used += [int(s["segment"].split("-")[1]) for s in json.loads(previous.read_text())["segments"]]
        segment_number = max(used, default=-1) + 1
        committed = failed = 0
        batches = [ready[index:index + segment_size] for index in range(0, len(ready), segment_size)] or ([[]] if duplicates else [])
        for batch_index, batch in enumerate(batches):
            name = f"seg-{segment_number:05d}"
            rows, members, provenance_rows, ok_ids = [], {}, [], []
            for document_id in batch:
                folder = unit.scratch / document_id
                sources = plan[document_id]["sources"]
                try:
                    document = assemble_document(folder, source_occurrence_path=source_uri(sources[0]),
                                                 model_results={key: results[key] for key in tasks.get(document_id, set())})
                    validate_document(document)
                    if document["document_id"] != document_id:
                        raise ValueError(f"document_id {document['document_id']} differs from planned hash")
                    if document["assembly"]["status"] == "failed":
                        raise ValueError("assembly failed: " + ", ".join(document["assembly"]["fatal_errors"]))
                    document["source_occurrences"] = [{"path": source_uri(source)} for source in sources]
                    assets = attach_assets(document, folder, f"{unit.unit_id}/{name}.tar", members)
                except Exception as error:
                    unit.record(document_id, "validation_failure", stage="commit", error=f"{type(error).__name__}: {error}",
                                trace=traceback.format_exc()[-2000:])
                    failed += 1
                    continue
                rows.append(document_row(document, sources, assets, unit.unit_id))
                provenance_rows.extend({"document_id": document_id, "work_unit": unit.unit_id, "duplicate": False,
                                        **source} for source in sources)
                ok_ids.append(document_id)
            segment_duplicates = duplicates if batch_index == 0 else []
            for document_id in segment_duplicates:
                provenance_rows.extend({"document_id": document_id, "work_unit": unit.unit_id, "duplicate": True,
                                        **source} for source in plan[document_id]["sources"])
            if not ok_ids and not segment_duplicates:
                continue
            manifest = write_segment(unit.folder / "segments", name, rows, members, provenance_rows)
            manifest["duplicate_ids"] = segment_duplicates
            write_json(unit.folder / "segments" / f"{name}.json", manifest)
            unit.record_many((doc, "complete", {"segment": name, "assembly_status": row["assembly_status"]})
                             for doc, row in zip(ok_ids, rows))
            for document_id in ok_ids:
                shutil.rmtree(unit.scratch / document_id, ignore_errors=True)
            committed += len(ok_ids)
            segment_number += 1
        summary = unit.summary()
        nonterminal = {state: count for state, count in summary.items()
                       if state in ("pending", "running", "transient_failure", "resource_failure")}
        if not unit.workable() and not unit.is_committed():
            _write_commit(unit, plan)
        unit.event("commit_pass", committed=committed, failed=failed, seconds=round(time.time() - started, 1),
                   nonterminal=nonterminal)
    return {"committed": committed, "validation_failures": failed, "summary": summary}


def _write_commit(unit: WorkUnit, plan: dict[str, dict[str, Any]]) -> None:
    states = unit.states()
    segments = [json.loads(path.read_text()) for path in sorted((unit.folder / "segments").glob("seg-*.json"))]
    failures = [{"document_id": doc, "state": entry["state"], "error": entry.get("error"),
                 "sources": plan[doc]["sources"]}
                for doc, entry in sorted(states.items()) if entry["state"] not in ("complete", "duplicate")]
    write_json(unit.folder / "commit.json", {
        "unit": unit.unit_id,
        "documents": len(plan),
        "states": unit.summary(),
        "segments": [{key: segment[key] for key in ("segment", "documents_file", "tar_file", "provenance_file",
                                                     "document_ids", "duplicate_ids", "asset_index")}
                     for segment in segments],
        "failures": failures,
        "committed_epoch": int(time.time()),
    })
    shutil.rmtree(unit.scratch, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    worker = sub.add_parser("extract-worker")
    worker.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "extract-worker":
        extract_worker(args.scratch)


if __name__ == "__main__":
    main()
