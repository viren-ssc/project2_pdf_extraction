"""S1 command line: WARC -> work units -> CanonicalDocument -> Parquet/TAR.

Every command is idempotent and resumable. Archive directories are opened
read-only and no output path may be inside them.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

from work_units import (RETRYABLE_STATES, TERMINAL_STATES, LeaseHeld, WorkUnit, append_jsonl, list_units,
                        plan_generation, read_jsonl, write_json)

ARCHIVE_ROOTS = [Path(f"/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_{name}") for name in ("10408", "3935", "7084", "test")]


def protected_roots() -> list[Path]:
    extra = os.environ.get("S1_PROTECTED_ROOTS", "")
    return ARCHIVE_ROOTS + [Path(value) for value in extra.split(":") if value]


def checked_root(value: str) -> Path:
    from warc_sources import ensure_outside

    root = Path(value).expanduser().resolve()
    ensure_outside(root, protected_roots())
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def command_discover(args: argparse.Namespace) -> None:
    from warc_sources import directory_candidates, discover_into_shard, ensure_outside, list_archives

    root = checked_root(args.root)
    shard = root / "discovery" / args.label / f"{args.input.name}.jsonl"
    ensure_outside(shard, protected_roots())
    started = time.time()
    if args.plain_files:
        shard.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps({"type": "candidate", **candidate}) for candidate in directory_candidates(args.input)]
        lines.append(json.dumps({"type": "archive_done", "archive": str(args.input), "candidates": len(lines)}))
        shard.write_text("\n".join(lines) + "\n", encoding="utf-8")
        counts = {"candidates": len(lines) - 1}
    else:
        archives = list_archives(args.input)
        if args.limit:
            archives = archives[: args.limit]
        counts = discover_into_shard(archives, shard, protected_roots())
    print(json.dumps({"shard": str(shard), **counts, "seconds": round(time.time() - started, 1)}))


def command_plan(args: argparse.Namespace) -> None:
    root = checked_root(args.root)
    shards = sorted({path for pattern in args.shards for path in root.glob(pattern)})
    if not shards:
        raise SystemExit("No discovery shards matched")
    print(json.dumps(plan_generation(root, args.generation, shards, args.unit_size), indent=1))


def selected_units(root: Path, values: list[str] | None) -> list[WorkUnit]:
    units = list_units(root)
    if values:
        wanted = set(values)
        units = [unit for unit in units if unit.unit_id in wanted]
    return units


def command_cpu(args: argparse.Namespace) -> None:
    from unit_runner import run_cpu

    root = checked_root(args.root)
    for unit in selected_units(root, args.unit):
        if not unit.is_committed():
            print(json.dumps({"unit": unit.unit_id, **run_cpu(unit, protected_roots(), args.workers)}))


def endpoint_from(value: str) -> str:
    """Return a chat-completions URL from a URL, host:port, or endpoint.ready file."""

    path = Path(value)
    if path.is_file():
        value = path.read_text().split()[0]
    if not value.startswith("http"):
        value = f"http://{value}"
    return value if "/v1/" in value else f"{value.rstrip('/')}/v1/chat/completions"


def verify_endpoint_model(endpoint: str, model_id: str) -> None:
    """Refuse an endpoint that does not serve ``model_id`` (e.g. another job's server)."""

    import urllib.request

    models_url = endpoint.split("/v1/", 1)[0] + "/v1/models"
    with urllib.request.urlopen(models_url, timeout=30) as response:
        served = {entry.get("id") for entry in json.load(response).get("data", [])}
    if model_id not in served:
        raise SystemExit(f"Endpoint {models_url} serves {sorted(served)}, not {model_id}")


def command_models(args: argparse.Namespace) -> None:
    from unit_runner import run_models

    root = checked_root(args.root)
    endpoint = endpoint_from(args.endpoint)
    verify_endpoint_model(endpoint, args.model_id)
    for unit in selected_units(root, args.unit):
        if unit.is_committed() or not (unit.folder / "models" / f"{args.kind}.tasks.jsonl").exists():
            continue
        try:
            result = run_models(unit, args.kind, endpoint, args.model_id, args.concurrency, args.retry_failed)
        except LeaseHeld as error:
            print(json.dumps({"unit": unit.unit_id, "kind": args.kind, "skipped": str(error)}))
            continue
        print(json.dumps({"unit": unit.unit_id, "kind": args.kind, **result}))


def command_commit(args: argparse.Namespace) -> None:
    from unit_runner import run_commit

    root = checked_root(args.root)
    for unit in selected_units(root, args.unit):
        if not unit.is_committed():
            print(json.dumps({"unit": unit.unit_id, **run_commit(unit, args.segment_size)}))


def command_publish(args: argparse.Namespace) -> None:
    """Compact committed segments into large shards; delete their data files afterwards.

    Publication is tracked per segment (``unit/seg-NNNNN``) so that a unit
    reopened after a fix can publish its new segments later. Segment
    manifests (``seg-NNNNN.json``) are kept so segment numbers stay unique.
    """

    from dataset_output import publish_shard

    root = checked_root(args.root)
    dataset = root / "dataset"
    manifest_path = dataset / "published.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"shards": [], "assets": {}}
    for shard in manifest["shards"]:
        if "segments" not in shard:  # shards published before per-segment tracking
            shard["segments"] = [f"{unit_id}/{segment['segment']}" for unit_id in shard["units"]
                                 for segment in _first_commit(root / "units" / unit_id)["segments"]]
    published = {segment for shard in manifest["shards"] for segment in shard.get("segments", [])}
    pending: list[tuple[str, Path, dict]] = []
    pending_documents = 0
    for unit in list_units(root):
        segments = unit.folder / "segments"
        if not unit.is_committed():
            continue
        commit = json.loads((unit.folder / "commit.json").read_text())
        for segment in commit["segments"]:
            if f"{unit.unit_id}/{segment['segment']}" in published:
                _delete_segment_data(segments, segment)
                continue
            pending.append((unit.unit_id, segments, segment))
            pending_documents += len(segment["document_ids"])
        if pending_documents >= args.target_documents:
            _publish(dataset, manifest, manifest_path, pending, publish_shard)
            pending, pending_documents = [], 0
    if pending and args.flush:
        _publish(dataset, manifest, manifest_path, pending, publish_shard)
    print(json.dumps({"shards": len(manifest["shards"]), "documents": sum(s["documents"] for s in manifest["shards"])}))


def _first_commit(folder: Path) -> dict:
    path = folder / "commit.prev.json"
    return json.loads((path if path.exists() else folder / "commit.json").read_text())


def _delete_segment_data(folder: Path, segment: dict) -> None:
    for key in ("documents_file", "provenance_file", "tar_file"):
        if segment.get(key):
            (folder / segment[key]).unlink(missing_ok=True)


def _publish(dataset: Path, manifest: dict, manifest_path: Path, pending: list, publish_shard) -> None:
    name = f"part-{len(manifest['shards']):05d}"
    shard = publish_shard(dataset, name, pending, manifest["assets"])
    shard["segments"] = [f"{unit_id}/{segment['segment']}" for unit_id, _, segment in pending]
    manifest["shards"].append(shard)
    write_json(manifest_path, manifest)
    for _, folder, segment in pending:
        _delete_segment_data(folder, segment)
    print(json.dumps(shard))


def command_retry(args: argparse.Namespace) -> None:
    """Re-queue terminal failures (e.g. after a code fix).

    Committed units are skipped unless ``--reopen``; reopening moves
    ``commit.json`` to ``commit.prev.json`` so the unit commits again and
    publishes only its new segments.
    """

    root = checked_root(args.root)
    for unit in selected_units(root, args.unit):
        if unit.is_committed() and not args.reopen:
            continue
        with unit.lease():
            states = unit.states()
            chosen = [doc for doc, entry in sorted(states.items()) if entry["state"] in args.states]
            if not chosen:
                continue
            if unit.is_committed():
                os.replace(unit.folder / "commit.json", unit.folder / "commit.prev.json")
            for document_id in chosen:
                shutil.rmtree(unit.scratch / document_id, ignore_errors=True)
            _reopen_model_tasks(unit, set(chosen))
            unit.record_many((doc, "pending", {"retry_of": states[doc]["state"], "reason": args.reason})
                             for doc in chosen)
        print(json.dumps({"unit": unit.unit_id, "requeued": len(chosen)}))


def _reopen_model_tasks(unit: WorkUnit, documents: set[str]) -> None:
    """Mark model results of re-queued documents non-final; their outputs were deleted."""

    from unit_runner import MODEL_KINDS, _model_results

    for kind in MODEL_KINDS:
        tasks = [item for item in read_jsonl(unit.folder / "models" / f"{kind}.tasks.jsonl") if item["doc"] in documents]
        if not tasks:
            continue
        latest = _model_results(unit, kind)
        append_jsonl(unit.folder / "models" / f"{kind}.results.jsonl", [
            {"key": item["key"], "doc": item["doc"], "attempt": latest.get(item["key"], {}).get("attempt", 0),
             "final": False, "status": "requeued", "retry_base": latest.get(item["key"], {}).get("attempt", 0)}
            for item in tasks])


def command_status(args: argparse.Namespace) -> None:
    root = checked_root(args.root)
    totals: dict[str, int] = {}
    units = list_units(root)
    committed = 0
    for unit in units:
        committed += unit.is_committed()
        for state, count in unit.summary().items():
            totals[state] = totals.get(state, 0) + count
    files = sum(len(names) for _, _, names in os.walk(root))
    print(json.dumps({"units": len(units), "committed_units": committed, "documents": totals,
                      "files_under_root": files}, indent=1))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="S1 state/output root (outside archives)")
    sub = parser.add_subparsers(dest="command", required=True)
    discover = sub.add_parser("discover", help="Scan one archive directory into a discovery shard")
    discover.add_argument("--label", required=True)
    discover.add_argument("--input", type=Path, required=True)
    discover.add_argument("--limit", type=int, default=0)
    discover.add_argument("--plain-files", action="store_true", help="Input holds PDF/ZIP files, not WARCs")
    plan = sub.add_parser("plan", help="Plan one generation of work units")
    plan.add_argument("--generation", type=int, required=True)
    plan.add_argument("--shards", nargs="+", required=True, help="Glob(s) relative to the root")
    plan.add_argument("--unit-size", type=int, default=500)
    cpu = sub.add_parser("cpu", help="Materialize, inspect and extract unit documents")
    cpu.add_argument("--unit", nargs="*")
    cpu.add_argument("--workers", type=int, default=4)
    models = sub.add_parser("models", help="Run one model kind over unit task batches")
    models.add_argument("--unit", nargs="*")
    models.add_argument("--kind", choices=("chandra", "granite"), required=True)
    models.add_argument("--endpoint", required=True, help="host:port, URL, or endpoint.ready file")
    models.add_argument("--model-id", required=True)
    models.add_argument("--concurrency", type=int, default=8)
    models.add_argument("--retry-failed", action="store_true",
                        help="Also re-run tasks whose final result was a failure")
    commit = sub.add_parser("commit", help="Assemble and durably commit ready documents")
    commit.add_argument("--unit", nargs="*")
    commit.add_argument("--segment-size", type=int, default=100)
    publish = sub.add_parser("publish", help="Compact committed units into dataset shards")
    publish.add_argument("--target-documents", type=int, default=25000)
    publish.add_argument("--flush", action="store_true", help="Also publish a final partial shard")
    retry = sub.add_parser("retry", help="Re-queue failed documents of uncommitted units")
    retry.add_argument("--unit", nargs="*")
    retry.add_argument("--states", nargs="+", default=["extraction_failure"],
                       choices=sorted(TERMINAL_STATES - {"complete", "duplicate"} | RETRYABLE_STATES))
    retry.add_argument("--reason", required=True)
    retry.add_argument("--reopen", action="store_true", help="Also reopen committed units")
    sub.add_parser("status")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    handlers = {"discover": command_discover, "plan": command_plan, "cpu": command_cpu,
                "models": command_models, "commit": command_commit, "publish": command_publish,
                "retry": command_retry, "status": command_status}
    handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
