"""S1 command line: WARC -> work units -> CanonicalDocument -> Parquet/TAR.

Every command is idempotent and resumable. Archive directories are opened
read-only and no output path may be inside them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from publication_manifest import load_publication_manifest

from resource_admission import Admission, AdmissionBlocked, ResourcePaused, cleanup, fsync_directory, mutation
from work_units import (RETRYABLE_STATES, TERMINAL_STATES, LEASE_SECONDS, UnitLease, default_owner, LeaseHeld, WorkUnit, append_jsonl, list_units,
                        plan_generation, read_jsonl, write_json, unit_ids)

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
        count = 0
        with shard.open("w", encoding="utf-8") as output:
            for candidate in directory_candidates(args.input):
                output.write(json.dumps({"type": "candidate", **candidate}) + "\n")
                count += 1
            output.write(json.dumps({"type": "archive_done", "archive": str(args.input), "candidates": count}) + "\n")
            output.flush()
            os.fsync(output.fileno())
        counts = {"candidates": count}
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


def command_units(args):
    """Stream logical unit IDs for existing Slurm selectors without materialization."""
    root = checked_root(args.root)
    from exact_hash_index import dataset_lock
    with dataset_lock(root/'plan'):
        for path in sorted((root/'plan').glob('generation-*.json')):
            manifest = json.loads(path.read_text())
            if args.generation is None or manifest['generation'] == args.generation:
                for name in unit_ids(manifest):
                    print(name)


def selected_units(root: Path, values: list[str] | None) -> list[WorkUnit]:
    units = list_units(root)
    if values:
        wanted = set(values)
        def selected_owned(unit):
            marker = unit.folder / '.q3d-retry.json'
            origin = json.loads(marker.read_text())['unit'] if marker.exists() else None
            return unit.unit_id in wanted or origin in wanted
        def selected(unit):
            from control_state import HistoricalUnitState
            with HistoricalUnitState(root, unit.unit_id).read() as logical:
                return not logical.compact and selected_owned(unit)
        units = [unit for unit in units if selected(unit)]
    return units


def stage_exit(result):
    """Capacity is resumable (3); accounting/durability faults need review (4)."""
    if (result.get('state') == 'resource_paused' and
            result.get('reason') not in ('inflight_high_water', 'active_work_budget')):
        return 4
    return 3 if (result.get('state') in ('admission_blocked','resource_paused') or
                 result.get('paused',0)) else 0


def command_cpu(args: argparse.Namespace) -> None:
    from cpu_scheduler import run_cpu_pool

    root = checked_root(args.root)
    import os
    import threading
    from memory_guard import Config, actor_watchdog, supervised_cpu
    if os.environ.get('SLURM_JOB_ID') and args.workers != 24:
        raise ValueError('Elastic lanes require exactly 24 workers')
    actor = os.environ.get('PDF_MEMORY_ACTOR')
    if os.environ.get('SLURM_JOB_ID') and not actor:
        return supervised_cpu(root)
    stopped = threading.Event()
    if actor:
        binding = json.loads(actor)
        from resource_admission import Admission
        registered = Admission(root).read_state().get('memory_guards', {}).get(os.environ.get('SLURM_JOB_ID'))
        if (not registered or registered['token'] != binding['token'] or
                registered['path'] != binding['path'] or os.getpid() != os.getpgrp() or
                os.getsid(0) != os.getpid()):
            raise RuntimeError('Unverified CPU memory-guard actor binding')
        threading.Thread(target=actor_watchdog,
                         args=(binding['path'], binding['token'], Config(**binding['config']), stopped),
                         daemon=True).start()
    result = run_cpu_pool(root, protected_roots(), args.workers,
                          getattr(args, 'capacity_wait', 0), args.unit)
    stopped.set()
    print(json.dumps(result))
    return stage_exit(result)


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
    from unit_runner import run_model_pool

    root = checked_root(args.root)
    endpoint = endpoint_from(args.endpoint)
    service_record = getattr(args, 'service_record', None)
    if service_record:
        from model_services import current_record, Endpoint, locked, read
        record = current_record(Path(service_record).parent)
        if record is None: return 0
        budget = read(Path(service_record).parent.parent.parent/'client-budget.json')
        cap = 8 if budget == {'aggregate_endpoint_concurrency': 8} else 1
        if record['model_id'] != args.model_id or not 1 <= args.concurrency <= cap:
            raise ValueError('Dynamic service requires expected model identity and shared client budget')
        endpoint = Endpoint(record, Path(service_record).parent)
        if not endpoint.valid(force=True):
            from resource_admission import Admission
            Admission(root).endpoint_lost(endpoint)
            return 0
    else:
        verify_endpoint_model(endpoint, args.model_id)
    exit_code = 0
    def units():
        return [unit for unit in selected_units(root, args.unit)
                if not unit.is_committed() and
                (unit.folder / "models" / f"{args.kind}.tasks.jsonl").exists()]
    def report(unit, result):
        nonlocal exit_code
        print(json.dumps({"unit": unit.unit_id, "kind": args.kind, **result}), flush=True)
        exit_code = max(exit_code, stage_exit(result))
    if service_record:
        try:
            with locked(root/'locks'/f"endpoint-{args.kind}-{record['replica']}.lock", blocking=False):
                run_model_pool(units, args.kind, endpoint, args.model_id,
                               args.concurrency, args.retry_failed, on_result=report)
        except BlockingIOError:
            return 0
    else:
        run_model_pool(units, args.kind, endpoint, args.model_id,
                       args.concurrency, args.retry_failed, on_result=report)
    return exit_code


def command_commit(args: argparse.Namespace) -> None:
    from unit_runner import run_commit

    root = checked_root(args.root)
    exit_code = 0
    for unit in selected_units(root, args.unit):
        if not unit.is_committed():
            result = run_commit(unit, args.segment_size)
            print(json.dumps({"unit": unit.unit_id, **result}))
            exit_code = max(exit_code, stage_exit(result))
            if exit_code == 4:
                break
    return exit_code


def command_publish(args: argparse.Namespace) -> None:
    root = checked_root(args.root)
    from exact_hash_index import dataset_lock
    from control_state import compactor_lock
    # Publication's incremental reclamation uses the same outer ownership order
    # as maintenance/retry; never take compactor ownership inside a dataset lock.
    with compactor_lock(root):
        with dataset_lock(root / 'dataset'):
            _command_publish(args)
        for unit in list_units(root):
            if unit.is_committed():
                if unit.scratch.exists():
                    cleanup(unit.scratch)
                Admission(root).retire(unit)
        _automatic_compaction(root)


def _automatic_compaction(root):
    from unit_compaction import compact_available
    try:
        result = compact_available(root)
    except (Exception, ResourcePaused) as error:
        print(json.dumps({'compaction': {'failed': True, 'reason': str(error)}}))
        return
    if result['compacted'] or result['failed'] or result['skipped']:
        print(json.dumps({'compaction': result}))


def command_compact(args):
    from unit_compaction import compact_available, compact_unit
    from control_state import checked_run
    root = checked_root(str(checked_run(args.root)))
    failed = False
    if args.unit:
        for unit in args.unit:
            result = compact_unit(root, unit)
            print(json.dumps(result))
            failed |= bool(result.get('failed')) or result.get('state') == 'compaction_failed'
    else:
        result = compact_available(root, args.limit)
        print(json.dumps(result))
        failed = bool(result.get('failed'))
    return 1 if failed else 0


def _command_publish(args: argparse.Namespace) -> None:
    """Compact committed segments into large shards; delete their data files afterwards.

    Publication is tracked per segment (``unit/seg-NNNNN``) so that a unit
    reopened after a fix can publish its new segments later. Segment
    manifests (``seg-NNNNN.json``) are kept so segment numbers stay unique.
    """

    from dataset_output import publish_shard, sync_image_index
    from functools import partial
    publish_shard = partial(publish_shard, batch_size=getattr(args, 'row_batch_size', 128),
                            batch_bytes=getattr(args, 'row_batch_bytes', 32 * 1024 * 1024))

    root = checked_root(args.root)
    dataset = root / "dataset"
    manifest_path = dataset / "published.json"
    manifest = load_publication_manifest(manifest_path)
    Admission(root).published(len(manifest['shards']))
    # Ownership excludes other writers. Manifest-sealed shards are permanent;
    # abandoned private indexes and outputs are discarded before new allocation.
    current_shard = f"part-{len(manifest['shards']):05d}"
    orphan_outputs = {
        dataset / 'documents' / f'{current_shard}.parquet',
        dataset / 'provenance' / f'{current_shard}.parquet',
        dataset / 'assets' / f'{current_shard}.tar',
        dataset / 'assets' / f'{current_shard}.index.parquet',
    }
    for temporary in [*dataset.glob('*/*'), *dataset.glob('.*')]:
        if temporary.is_file() and (temporary in orphan_outputs or '.partial' in temporary.name
                                    or temporary.name.endswith('.tmp')):
            with mutation(temporary):
                temporary.unlink()
                fsync_directory(temporary.parent)
    for staging in (root / 'q3c-staging').glob(f'publish-{dataset.name}-*'):
        cleanup(staging)
    with sync_image_index(dataset, manifest):
        pass
    manifest.pop('assets', None)
    manifest['publication_layout'] = 'publication-layout-2'
    manifest['image_index'] = 'exact-hash-index-1'
    for shard in manifest["shards"]:
        if "segments" not in shard:  # shards published before per-segment tracking
            shard["segments"] = [f"{unit_id}/{segment['segment']}" for unit_id in shard["units"]
                                 for segment in _first_commit(root / "units" / unit_id)["segments"]]
    published = {segment for shard in manifest["shards"] for segment in shard.get("segments", [])}
    pending: list[tuple[str, Path, dict]] = []
    pending_documents = 0
    for unit in list_units(root):
        segments = unit.folder / "segments"
        from control_state import HistoricalUnitState
        if HistoricalUnitState(root, unit.unit_id).compact:
            continue
        Admission(root).ensure_unit(unit)
        if unit.is_committed():
            candidates=json.loads((unit.folder/'commit.json').read_text())['segments']
        else:
            # Existing immutable segment + completed journal entries are the
            # boundary. Unit completion is not needed to publish an unrelated
            # verified segment, and manifest authority/duplicate indexes stay
            # exactly the same as for reopened units.
            states=unit.states();ledger=Admission(root).read_state();candidates=[]
            for path in sorted(segments.glob('seg-*.json')):
                segment=json.loads(path.read_text());ids=segment['document_ids'];duplicates=segment.get('duplicate_ids',[])
                if any(states.get(doc,{}).get('state')!='complete' or states[doc].get('segment')!=segment['segment'] for doc in ids):continue
                if any(states.get(doc,{}).get('state')!='duplicate' for doc in duplicates):continue
                if any(ledger['active'].get(doc,{}).get('claim') or ledger['active'].get(doc,{}).get('write_in_progress') for doc in ids+duplicates):continue
                if any((unit.scratch/doc).exists() for doc in ids):continue
                candidates.append(segment)
        for segment in candidates:
            if f"{unit.unit_id}/{segment['segment']}" in published:
                _delete_segment_data(segments, segment)
                continue
            # Keep only bounded segment locators in the shard queue. Full
            # asset metadata is loaded one source segment at a time.
            pending.append((unit.unit_id, segments, {'segment': segment['segment'],
                            'manifest_file': f"{segment['segment']}.json"}))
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
    from dataset_output import segment_metadata
    segment = segment_metadata(folder, segment)
    with mutation(folder):
        for key in ("documents_file", "provenance_file", "tar_file"):
            if segment.get(key):
                try:
                    (folder / segment[key]).unlink(missing_ok=True)
                    fsync_directory(folder)
                except OSError as error:
                    raise ResourcePaused('cleanup_incomplete', path=str(folder / segment[key]), error=str(error)) from error


def _publish(dataset: Path, manifest: dict, manifest_path: Path, pending: list, publish_shard) -> None:
    name = f"part-{len(manifest['shards']):05d}"
    shard = publish_shard(dataset, name, pending)
    shard["segments"] = [f"{unit_id}/{segment['segment']}" for unit_id, _, segment in pending]
    manifest["shards"].append(shard)
    write_json(manifest_path, manifest)
    # Manifest is the visibility boundary. Crash during index import is
    # completed from durable per-shard indexes before the next publication.
    from dataset_output import sync_image_index
    with sync_image_index(dataset, manifest):
        pass
    Admission(dataset.parent).published(len(manifest["shards"]))
    for _, folder, segment in pending:
        _delete_segment_data(folder, segment)
    print(json.dumps(shard))
    _automatic_compaction(dataset.parent)


def command_retry(args: argparse.Namespace) -> None:
    from control_state import compactor_lock
    from unit_compaction import retry_compacted
    root = checked_root(args.root)
    with compactor_lock(root):
        retry_compacted(root, args)
        _retry_legacy(args)


def _retry_legacy(args: argparse.Namespace) -> None:
    """Re-queue terminal failures (e.g. after a code fix).

    Committed units are skipped unless ``--reopen``; reopening moves
    ``commit.json`` to ``commit.prev.json`` so the unit commits again and
    publishes only its new segments.
    """

    root = checked_root(args.root)
    for unit in selected_units(root, args.unit):
        if unit.is_committed() and not args.reopen:
            continue
        if not any(entry['state'] in args.states for entry in unit.states().values()):
            continue
        requeued = 0
        with unit.lease():
            plan = {d['document_id']:d for d in unit.documents()}
            states = unit.states()
            selected = getattr(args,'document',None)
            chosen = [doc for doc,entry in sorted(states.items()) if entry['state'] in args.states and (not selected or doc in selected)]
            for doc in chosen:
                try:
                    with Admission(root).claim(unit,plan[doc],'retrying',reopen=args.reopen):
                        if unit.is_committed():
                            os.replace(unit.folder/'commit.json',unit.folder/'commit.prev.json')
                            fsync_directory(unit.folder)
                        cleanup(unit.scratch/doc)
                        _reopen_model_tasks(unit,{doc})
                        unit.record(doc,'pending',retry_of=states[doc]['state'],reason=args.reason)
                        Admission(root).transition(unit,doc,'admitted')
                        requeued += 1
                except AdmissionBlocked as error:
                    print(json.dumps({'unit':unit.unit_id,'document':doc,**error.detail}))
                except LeaseHeld as error:
                    print(json.dumps({'unit':unit.unit_id,'document':doc,'state':'admission_blocked','reason':'document_busy','detail':str(error)}))
        print(json.dumps({'unit':unit.unit_id,'requeued':requeued}))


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


def command_admission(args: argparse.Namespace) -> None:
    controller = Admission(checked_root(args.root))
    changes = {}
    for item in args.set:
        key, value = item.split('=', 1)
        changes[key] = int(value)
    if changes:
        controller.configure(changes)
    print(json.dumps(controller.snapshot(), indent=1))


def command_status(args: argparse.Namespace) -> None:
    root = checked_root(args.root)
    totals: dict[str, int] = {}
    from control_state import ControlState
    from control_state import unit_read_lock
    with unit_read_lock(root):
        compact = ControlState(root).snapshot()
        totals.update(compact['documents'])
        units = list_units(root)
        committed = compact.get('committed_original_units', 0)
        legacy_terminal = sum(unit.is_committed() for unit in units)
        compact['terminal_uncompacted'] = legacy_terminal
        for unit in units:
            if (unit.folder / '.q3d-retry.json').exists():
                continue
            committed += unit.is_committed()
            for state, count in unit.summary().items():
                totals[state] = totals.get(state, 0) + count
    from generation_plan import planning_snapshot
    planning = planning_snapshot(root)
    if planning['unmaterialized_documents']:
        totals['pending'] = totals.get('pending', 0) + planning['unmaterialized_documents']
    files = sum(len(names) for _, _, names in os.walk(root))
    print(json.dumps({"units": len(units) + compact.get("original_units", 0) + planning["unmaterialized_units"], "committed_units": committed, "documents": totals,
                      "files_under_root": files, "planning": planning, "compaction": compact, "active_or_legacy_units": len(units), "admission": Admission(root).snapshot()}, indent=1))


def command_heartbeat(args: argparse.Namespace) -> None:
    print(json.dumps(Admission(checked_root(args.root)).heartbeat()))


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
    names = sub.add_parser('units', help='Stream logically planned unit IDs, including future units')
    names.add_argument('--generation', type=int)
    cpu = sub.add_parser("cpu", help="Materialize, inspect and extract unit documents")
    cpu.add_argument("--unit", nargs="*")
    cpu.add_argument("--workers", type=int, default=24)
    cpu.add_argument("--capacity-wait", type=float, default=5, help="Wait at most 0–60 seconds for document capacity before exiting blocked")
    models = sub.add_parser("models", help="Run one model kind over unit task batches")
    models.add_argument("--unit", nargs="*")
    models.add_argument("--kind", choices=("chandra", "granite"), required=True)
    models.add_argument("--service-record", type=Path)
    models.add_argument("--endpoint", required=True, help="host:port, URL, or endpoint.ready file")
    models.add_argument("--model-id", required=True)
    models.add_argument("--concurrency", type=int, default=1,
                        help="Maximum simultaneous PDF request chains at this endpoint (1..32; default 1)")
    models.add_argument("--retry-failed", action="store_true",
                        help="Also re-run tasks whose final result was a failure")
    commit = sub.add_parser("commit", help="Assemble and durably commit ready documents")
    commit.add_argument("--unit", nargs="*")
    commit.add_argument("--segment-size", type=int, default=100)
    publish = sub.add_parser("publish", help="Compact committed units into dataset shards")
    publish.add_argument("--row-batch-bytes", type=int, default=32 * 1024 * 1024)
    publish.add_argument("--row-batch-size", type=int, default=128)
    publish.add_argument("--target-documents", type=int, default=25000)
    publish.add_argument("--flush", action="store_true", help="Also publish a final partial shard")
    retry = sub.add_parser("retry", help="Re-queue failed documents of uncommitted units")
    retry.add_argument("--unit", nargs="*")
    retry.add_argument("--document", nargs="*", help="Reopen only selected document IDs")
    retry.add_argument("--states", nargs="+", default=["extraction_failure"],
                       choices=sorted(TERMINAL_STATES - {"complete", "duplicate"} | RETRYABLE_STATES | {"resource_paused"}))
    retry.add_argument("--reason", required=True)
    retry.add_argument("--reopen", action="store_true", help="Also reopen committed units")
    admission = sub.add_parser('admission', help='Inspect ledger or configure run-local limits')
    admission.add_argument('--set', nargs='*', default=[], metavar='NAME=INTEGER')
    compact = sub.add_parser('compact', help='Recover/reclaim safely published terminal unit control state')
    compact.add_argument('--unit', nargs='*')
    compact.add_argument('--limit', type=int, default=512)
    sub.add_parser("status")
    sub.add_parser("heartbeat", help="Read durable progress without worker locks or census")
    return parser


def main() -> None:
    from lane_contract import LaneContractError
    args = build_parser().parse_args()
    handlers = {"discover": command_discover, "plan": command_plan, "cpu": command_cpu,
                "units": command_units, "models": command_models, "commit": command_commit, "publish": command_publish,
                "retry": command_retry, "status": command_status, "heartbeat": command_heartbeat, "admission": command_admission, "compact": command_compact}
    try:
        return handlers[args.command](args)
    except LaneContractError as error:
        print(json.dumps(error.detail))
        return 4
    except (AdmissionBlocked, ResourcePaused) as error:
        print(json.dumps(error.detail))
        return stage_exit(error.detail)
    except LeaseHeld as error:
        print(json.dumps({"state":"admission_blocked", "reason":"stage_busy", "detail":str(error)}))
        return 3


if __name__ == "__main__":
    sys.exit(main())
