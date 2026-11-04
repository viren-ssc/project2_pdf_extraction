"""Incremental Q3D reclamation; durable authority first, fd-relative cleanup second."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import sqlite3
import time
from pathlib import Path

from control_state import (BATCH, BATCH_BYTES, ControlState, HistoricalUnitState,
                           checked_run, checked_unit, compactor_lock, plan_source_records)
from exact_hash_index import dataset_lock
from publication_manifest import iter_top_level_objects, load_publication_manifest
from resource_admission import Admission, AdmissionBlocked, ResourcePaused, _atomic, fsync_directory
from work_units import (DEFAULT_MAX_ATTEMPTS, RETRYABLE_STATES, TERMINAL_STATES,
                        WorkUnit, append_jsonl, read_jsonl, read_plan_memberships, write_atomic, unit_ids)


class NotCompactable(Exception):
    pass


def validate_tree(root, unit):
    """Only an exact managed unit layout may be reclaimed; no symlinks anywhere."""
    folder = checked_unit(root, unit)
    if not folder.exists():
        return folder
    allowed = {'plan.jsonl.gz', 'journal.jsonl', 'commit.json', 'commit.prev.json',
               'admission-retired.json', '.q3d-retry.json'}
    for base, dirs, files in os.walk(folder, followlinks=False):
        relative = Path(base).relative_to(folder)
        if relative == Path('.'):
            if any(d not in {'models', 'segments'} for d in dirs):
                raise ValueError('Unexpected work-unit directory')
            if any(f not in allowed for f in files):
                raise ValueError('Unexpected work-unit file/lease')
        elif relative == Path('models'):
            if dirs or any(not re.fullmatch(r'(chandra|granite)\.(tasks|results)\.jsonl', f) for f in files):
                raise ValueError('Unexpected model artifact')
        elif relative == Path('segments'):
            if dirs or any(not re.fullmatch(r'seg-\d+\.json', f) for f in files):
                raise ValueError('Unpublished or unexpected segment artifact')
        else:
            raise ValueError('Unexpected work-unit subdirectory')
        for name in dirs + files:
            path = Path(base) / name
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ValueError(f'Unsafe work-unit entry: {path}')
    return folder


def remove_tree(root, unit, checkpoint=lambda stage: None):
    folder = validate_tree(root, unit)
    if not folder.exists():
        return
    # O_NOFOLLOW and dir_fd prevent link swaps from redirecting traversal. No
    # path taken from database content is accepted other than a validated unit ID.
    parent = os.open(folder.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    reported = False
    def remove(fd):
        nonlocal reported
        with os.scandir(fd) as entries:
            for entry in entries:
                if entry.is_symlink():
                    raise ValueError('Symlink appeared during cleanup')
                if entry.is_dir(follow_symlinks=False):
                    child = os.open(entry.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                    try:
                        remove(child)
                    finally:
                        os.close(child)
                    os.rmdir(entry.name, dir_fd=fd)
                elif entry.is_file(follow_symlinks=False):
                    os.unlink(entry.name, dir_fd=fd)
                else:
                    raise ValueError('Nonregular cleanup entry')
                os.fsync(fd)
                if not reported:
                    reported = True
                    checkpoint('during_cleanup')
    try:
        fd = os.open(unit, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        try:
            remove(fd)
        finally:
            os.close(fd)
        os.rmdir(unit, dir_fd=parent)
        os.fsync(parent)
    finally:
        os.close(parent)


def control_fingerprint(unit):
    # Eligibility excludes registered artifact writers under admission ownership.
    # Capture identity there and recheck eligibility/fingerprints before sealing,
    # so concurrent source/attempt/failure changes cannot go unnoticed.
    result = {}
    for base, _, files in os.walk(unit.folder, followlinks=False):
        for name in files:
            path = Path(base) / name
            stat = path.stat(follow_symlinks=False)
            result[str(path.relative_to(unit.folder))] = (
                stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
                stat.st_ctime_ns)
    return result


def _index_complete(path, group):
    if not path.is_file() or path.resolve() != path or Path(str(path) + '-journal').exists():
        return False
    with sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True) as db:
        db.execute('PRAGMA cache_size=-8192')
        db.execute('PRAGMA mmap_size=0')
        row_format = db.execute('SELECT format FROM metadata').fetchone()
        if not row_format or row_format[0] != 'exact-hash-index-1':
            return False
        row = db.execute('SELECT complete FROM groups WHERE name=?', (group,)).fetchone()
        return bool(row and row[0] == 1)


def _fingerprint(path):
    stat = path.stat()
    return [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns]


def _generation_manifest(root, generation):
    path = root/'plan'/f'generation-{generation:04d}.json'
    if not path.is_file() or path.is_symlink():
        raise NotCompactable('no_durable_generation')
    identity = (str(root),generation,_fingerprint(path))
    cached = getattr(_pass_local,'manifest',None)
    if cached and cached[0] == identity:
        return cached[1]
    manifest = json.loads(path.read_text())
    _pass_local.manifest = (identity,manifest)  # one generation, never corpus history
    return manifest


def _validate_pdf_recovery(root,generation,manifest):
    delta = manifest.get('pdf_index_delta')
    if not delta:
        raise NotCompactable('no_reconstructible_pdf_delta')
    path = root/'plan'/delta['file']
    if path.parent != root/'plan' or path.is_symlink() or not path.is_file():
        raise NotCompactable('unsafe_or_missing_pdf_delta')
    fingerprint = {'delta':_fingerprint(path),'manifest':_fingerprint(root/'plan'/f'generation-{generation:04d}.json'),'sha256':delta['sha256']}
    key = f'validated-pdf-delta:{generation}'
    store = ControlState(root)
    with store.connection(create=True) as db:
        row = db.execute('SELECT value FROM metadata WHERE key=?',(key,)).fetchone()
    if row and json.loads(row[0]) == fingerprint:
        return
    from work_units import pdf_delta_records
    for _ in pdf_delta_records(root,manifest):
        pass
    if fingerprint['delta'] != _fingerprint(path):
        raise NotCompactable('pdf_delta_changed_during_verification')
    with store.connection() as db,db:
        db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',(key,json.dumps(fingerprint)))


def _eligibility_guards(unit, admission):
    """Cheap final exclusion checks; caller owns the admission barrier."""
    if admission.get('units', {}).get(unit.unit_id, {}).get('materialization'):
        raise NotCompactable('materialization_intent_pending')
    if admission.get('units', {}).get(unit.unit_id, {}).get('write_in_progress'):
        raise NotCompactable('artifact_writer_in_progress')
    if not (unit.folder / 'commit.json').is_file():
        raise NotCompactable('unit_nonterminal')
    if unit.scratch.exists() or unit.scratch.is_symlink():
        raise NotCompactable('scratch_or_cleanup_pending')
    if any(item['unit_id'] == unit.unit_id for item in admission['active'].values()):
        raise NotCompactable('active_document_reservation_or_claim')
    if any((unit.folder / name).exists() for name in ('lease.json', 'lease-chandra.json', 'lease-granite.json')):
        raise NotCompactable('stage_lease_or_commit_owner')
    if (unit.folder / '.q3c-planning.json').exists():
        raise NotCompactable('planning_visibility_pending')


def eligibility(unit, admission):
    """Prepare an eligibility proof; all its input identities are revalidated."""
    _eligibility_guards(unit, admission)
    validate_tree(unit.root, unit.unit_id)
    with (unit.folder / 'commit.json').open() as handle:
        commit = next(iter_top_level_objects(handle, skip={'failures'}))
    states = unit._legacy_states()
    with gzip.open(unit.folder / 'plan.jsonl.gz', 'rt', encoding='utf-8') as handle:
        documents = list(iter_top_level_objects(handle, skip={'sources'}))
    if len({d['document_id'] for d in documents}) != len(documents):
        raise NotCompactable('duplicate_plan_membership')
    counts = {}
    for document in documents:
        doc = document['document_id']
        entry = states.get(doc, {})
        state = entry.get('state')
        if state not in TERMINAL_STATES and not (state in RETRYABLE_STATES and entry.get('failures', 0) >= DEFAULT_MAX_ATTEMPTS):
            raise NotCompactable('journal_nonterminal_or_retryable')
        counts[state] = counts.get(state, 0) + 1
    if commit.get('unit') != unit.unit_id or commit.get('documents') != len(documents) or commit.get('states') != counts:
        raise NotCompactable('commit_journal_plan_mismatch')
    retry = unit.folder / '.q3d-retry.json'
    generation = None
    if retry.exists():
        origin = json.loads(retry.read_text())
        checked_unit(unit.root, origin['unit'])
        exception = ControlState(unit.root).exception(origin['unit'], origin['doc'])
        if not exception or exception['retry_unit'] != unit.unit_id:
            raise NotCompactable('retry_origin_not_authoritative')
    else:
        match = re.fullmatch(r'g(\d+)-u(\d+)', unit.unit_id)
        if not match:
            raise NotCompactable('no_reconstructible_generation')
        generation = int(match[1])
        manifest = _generation_manifest(unit.root,generation)
        number = int(match[2])
        if number >= len(unit_ids(manifest)) or unit_ids(manifest)[number] != unit.unit_id:
            raise NotCompactable('generation_unit_locator_mismatch')
        _validate_pdf_recovery(unit.root,generation,manifest)
        if not _index_complete(unit.root / 'plan/pdf-exact.sqlite', f'generation-{generation:04d}'):
            raise NotCompactable('pdf_exact_import_pending')
        index_path = unit.root / 'plan/pdf-exact.sqlite'
        with sqlite3.connect(f'{index_path.as_uri()}?mode=ro', uri=True) as index:
            index.execute('PRAGMA cache_size=-8192');index.execute('PRAGMA mmap_size=0')
            for document in documents:
                value = index.execute('SELECT value FROM hashes h JOIN groups g ON h.owner=g.name WHERE digest=? AND complete=1', (bytes.fromhex(document['document_id']),)).fetchone()
                expected = document.get('duplicate_of_unit', unit.unit_id)
                if not value or json.loads(value[0]).get('unit') != expected:
                    raise NotCompactable('pdf_exact_membership_mismatch')
    publication_path = unit.root / 'dataset/published.json'
    if publication_path.is_symlink():
        raise NotCompactable('unsafe_publication_manifest')
    publication = load_publication_manifest(publication_path)
    if admission.get('published_shards', 0) != len(publication['shards']):
        raise NotCompactable('publication_cursor_pending')
    segment_keys = {f"{unit.unit_id}/{s['segment']}" for s in commit['segments']}
    matched = []
    visible = set()
    for shard in publication['shards']:
        if 'segments' not in shard:
            raise NotCompactable('legacy_publication_needs_segment_upgrade')
        owned = segment_keys.intersection(shard['segments'])
        if not owned:
            continue
        name = shard['shard']
        if not re.fullmatch(r'part-\d+', name):
            raise NotCompactable('unsafe_final_shard_locator')
        dataset = unit.root / 'dataset'
        files = [dataset / 'provenance' / f'{name}.parquet', dataset / 'documents' / f'{name}.parquet',
                 dataset / 'assets' / f'{name}.tar', dataset / 'assets' / f'{name}.index.parquet']
        for path in files:
            if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
                raise NotCompactable('final_artifact_missing_or_unsafe')
        if any(path.stat().st_size <= 0 for path in files):
            raise NotCompactable('final_artifact_empty')
        for path, field in ((files[1], 'document_bytes'), (files[2], 'tar_bytes')):
            if field in shard and path.stat().st_size != shard[field]:
                raise NotCompactable('final_artifact_size_mismatch')
        # Reopen final Parquet footers: manifest visibility alone is insufficient
        # if final files are missing/truncated or their row counts disagree.
        receipt_cache = getattr(_pass_local, 'receipts', None)
        receipt = (str(dataset), name, shard.get('document_bytes'), shard.get('tar_bytes'))
        if receipt_cache is None or receipt not in receipt_cache:
            import pyarrow.parquet as pq
            for path, field in ((files[0], 'provenance_rows'), (files[1], 'documents'), (files[3], 'assets')):
                if pq.ParquetFile(path).metadata.num_rows != shard[field]:
                    raise NotCompactable('final_parquet_count_mismatch')
            if receipt_cache is not None:
                receipt_cache.add(receipt)
        if not _index_complete(dataset / 'indexes/images.sqlite', name):
            raise NotCompactable('image_exact_import_pending')
        matched.append(name)
        visible.update(owned)
    if segment_keys != visible:
        raise NotCompactable('unpublished_segments')
    listed = set()
    duplicate_listed = set()
    for segment in commit['segments']:
        if not re.fullmatch(r'seg-\d+', segment['segment']):
            raise NotCompactable('unsafe_segment_locator')
        manifest_path = unit.folder / 'segments' / f"{segment['segment']}.json"
        if not manifest_path.is_file():
            raise NotCompactable('missing_verified_segment')
        metadata = json.loads(manifest_path.read_text())
        if metadata.get('document_ids') != segment.get('document_ids') or metadata.get('duplicate_ids', []) != segment.get('duplicate_ids', []):
            raise NotCompactable('segment_commit_mismatch')
        listed.update(segment['document_ids'])
        duplicate_listed.update(segment.get('duplicate_ids', []))
    if {d['document_id'] for d in documents if states[d['document_id']]['state'] == 'complete'} != listed:
        raise NotCompactable('success_segment_membership_mismatch')
    if {d['document_id'] for d in documents if states[d['document_id']]['state'] == 'duplicate'} != duplicate_listed:
        raise NotCompactable('duplicate_provenance_not_published')
    events = {}
    for entry in read_jsonl(unit.journal_path):
        if entry.get('event'):
            metric = events.setdefault(entry['event'], {'count':0,'seconds':0,'last_epoch':0})
            metric['count'] += 1
            if isinstance(entry.get('seconds'), (int,float)):
                metric['seconds'] += entry['seconds']
            metric['last_epoch'] = max(metric['last_epoch'], entry.get('epoch',0))
    return dict(unit=unit.unit_id, generation=generation, documents=len(documents), states=counts,
                journal_events=events, historical_failure_attempts=sum(e.get('failures',0) for e in states.values()),
                default_state='duplicate' if counts.get('duplicate') == len(documents) else 'complete',
                committed_epoch=commit['committed_epoch'], shards=matched,
                segments=sorted(segment_keys), compacted_epoch=time.time()), documents, states


import threading
_pass_local = threading.local()


def _stage(unit, summary, documents, states, checkpoint):
    store = ControlState(unit.root)
    exceptional = {i: d for i, d in enumerate(documents) if states[d['document_id']]['state'] != summary['default_state']}
    with store.connection(create=True):
        pass
    store.reclaim_rows(unit.unit_id,staged=True)
    with store.connection() as db:
        with db:
            db.execute('DELETE FROM exceptions WHERE unit=?', (unit.unit_id,))
            db.execute('INSERT OR REPLACE INTO units VALUES (?,?,?,0,0,?,NULL,?)',
                       (unit.unit_id, summary['generation'], json.dumps(summary), time.time(), 'retry' if (unit.folder / '.q3d-retry.json').exists() else 'original'))
            for document in exceptional.values():
                doc = document['document_id']
                db.execute('INSERT INTO exceptions VALUES (?,?,?,?,NULL)',
                           (unit.unit_id, doc, json.dumps(states[doc]), json.dumps(document)))
            checkpoint('during_transaction')
    batch = []
    size = 0
    ordinals = {}
    def flush():
        nonlocal size
        if batch:
            with store.connection() as db, db:
                db.executemany('INSERT INTO sources VALUES (?,?,?,?)', batch)
            batch.clear(); size = 0
    for number, source in (plan_source_records(unit.folder / 'plan.jsonl.gz') if exceptional else ()):
        if number not in exceptional or states[exceptional[number]['document_id']]['state'] == 'duplicate':
            continue
        doc = exceptional[number]['document_id']
        ordinal = ordinals.get(doc, 0)
        value = json.dumps(source, ensure_ascii=False)
        batch.append((unit.unit_id, doc, ordinal, value))
        ordinals[doc] = ordinal + 1
        size += len(value.encode())
        if len(batch) >= BATCH or size >= BATCH_BYTES:
            flush()
    flush()
    for document in exceptional.values():
        if states[document['document_id']]['state'] != 'duplicate' and not ordinals.get(document['document_id']):
            raise NotCompactable('exception_source_missing')
    # Task attempt counts survive explicit reopen; quality/output payloads do not.
    for kind in ('chandra', 'granite'):
        latest = {}
        path = unit.folder / 'models' / f'{kind}.results.jsonl'
        if path.exists():
            with path.open() as handle:
                for result in iter_top_level_objects(handle, keep={'key','doc','attempt','final'}):
                    latest[result['key']] = result
        exceptional_docs = {d['document_id'] for d in exceptional.values()}
        for task in read_jsonl(unit.folder / 'models' / f'{kind}.tasks.jsonl'):
            result = latest.get(task['key'], {})
            if result.get('doc') != task['doc'] and result:
                raise NotCompactable('model_result_owner_mismatch')
            if result.get('final') is not True:
                raise NotCompactable('model_task_not_final')
        batch = []
        for key,result in latest.items():
            if result.get('doc') not in exceptional_docs:
                continue
            batch.append((unit.unit_id,result['doc'],kind,key,result.get('attempt',0)))
            if len(batch) >= BATCH:
                with store.connection() as db,db:
                    db.executemany('INSERT OR REPLACE INTO attempts VALUES (?,?,?,?,?)',batch)
                batch.clear()
        if batch:
            with store.connection() as db,db:
                db.executemany('INSERT OR REPLACE INTO attempts VALUES (?,?,?,?,?)',batch)


def _finish_cleanup(store, unit, checkpoint):
    with Admission(store.root).locked() as admission:
        if any(x['unit_id'] == unit for x in admission['active'].values()):
            raise ValueError('Compacted unit unexpectedly owns active reservations')
        if admission['units'].pop(unit, None) is not None:
            admission['retirements'] += 1
            _atomic(Admission(store.root).path, admission)
    remove_tree(store.root, unit, checkpoint)
    checkpoint('after_cleanup')
    summary = store.get(unit)
    seen = set()
    for pair in summary.get('reclaim_sources', [])+summary.get('reclaim_attempts', []):
        key = (pair['unit'],pair['doc'])
        if key not in seen:
            store.reclaim_rows(pair['unit'],doc=pair['doc'])
            seen.add(key)
    with store.connection() as db, db:
        db.execute('UPDATE units SET cleanup_pending=0,error=NULL,updated=? WHERE unit=? AND authoritative=1', (time.time(), unit))
        db.execute('DELETE FROM backlog WHERE unit=?', (unit,))


def _eligibility_inputs(unit, summary):
    """Only files consumed by this bounded proof, never a full dataset census."""
    root = unit.root
    paths = [root/'dataset/published.json', root/'plan/pdf-exact.sqlite',
             root/'dataset/indexes/images.sqlite']
    generation = summary['generation']
    if generation is not None:
        manifest_path = root/'plan'/f'generation-{generation:04d}.json'
        manifest = _generation_manifest(root, generation)
        paths.extend((manifest_path, root/'plan'/manifest['pdf_index_delta']['file']))
    for name in summary['shards']:
        paths.extend((root/'dataset/provenance'/f'{name}.parquet',
                      root/'dataset/documents'/f'{name}.parquet',
                      root/'dataset/assets'/f'{name}.tar',
                      root/'dataset/assets'/f'{name}.index.parquet'))
    return {str(path): _fingerprint(path) if path.exists() else None for path in paths}


def compact_unit(root, unit_id, checkpoint=lambda stage: None):
    root = checked_run(root)
    checked_unit(root, unit_id)
    store = ControlState(root)
    with compactor_lock(root):
        try:
            if store.get(unit_id):
                _finish_cleanup(store, unit_id, checkpoint)
                return {'unit': unit_id, 'state': 'compacted', 'recovered': True}
            unit = WorkUnit(root, unit_id)
            # C excludes publication, maintenance and retry. Workers may still
            # mutate physical files: bracket the entire proof with fingerprints,
            # then revalidate them under the final admission mutation barrier.
            fingerprint = control_fingerprint(unit)
            with Admission(root).locked() as admission:
                _eligibility_guards(unit, admission)
            match = re.fullmatch(r'g(\d+)-u(\d+)', unit_id)
            generation = int(match[1]) if match else None
            proof_inputs = _eligibility_inputs(unit, dict(generation=generation, shards=[]))
            published_cursor = admission.get('published_shards', 0)
            if generation is not None and (root/'plan'/f'generation-{generation:04d}.json').is_file():
                _validate_pdf_recovery(root, generation, _generation_manifest(root, generation))
            # No broad ownership through gzip, Parquet, generation checksum or
            # staging. Final ownership revalidates inputs and admission barriers.
            summary, documents, states = eligibility(unit, admission)
            inputs = _eligibility_inputs(unit, summary)
            if (control_fingerprint(unit) != fingerprint or
                    any(inputs.get(path) != value for path, value in proof_inputs.items())):
                raise NotCompactable('unit_changed_during_staging')
            checkpoint('before_transaction')
            store.mark_terminal(unit_id)
            _stage(unit, summary, documents, states, checkpoint)
            # Preserve compact controller telemetry before journal cleanup.
            from capacity_observations import record as record_capacity
            record_capacity(root, unit_id, {kind: dict(
                tasks=list(read_jsonl(unit.folder / 'models' / f'{kind}.tasks.jsonl')),
                results=list(read_jsonl(unit.folder / 'models' / f'{kind}.results.jsonl')))
                for kind in ('chandra', 'granite')})
            with dataset_lock(root / 'dataset'), dataset_lock(root / 'plan'), Admission(root).locked() as admission:
                _eligibility_guards(unit, admission)
                if (control_fingerprint(unit) != fingerprint or
                        _eligibility_inputs(unit, summary) != inputs):
                    raise NotCompactable('unit_changed_during_staging')
                if admission.get('published_shards', 0) != published_cursor:
                    raise NotCompactable('publication_cursor_pending')
                with store.connection() as db, db:
                    db.execute('UPDATE units SET authoritative=1,cleanup_pending=1,updated=? WHERE unit=?', (time.time(), unit_id))
                    # Retry publication resolves exactly one original exception;
                    # successful origins shed all source/attempt rows again.
                    marker = unit.folder / '.q3d-retry.json'
                    if marker.exists():
                        origin = json.loads(marker.read_text())
                        old = db.execute('SELECT summary FROM units WHERE unit=? AND authoritative=1', (origin['unit'],)).fetchone()
                        entry = db.execute('SELECT entry FROM exceptions WHERE unit=? AND doc=? AND retry_unit=?', (origin['unit'], origin['doc'], unit_id)).fetchone()
                        if not old or not entry:
                            raise NotCompactable('retry_origin_changed')
                        old_summary = json.loads(old[0]); old_entry = json.loads(entry[0]); old_state = old_entry['state']
                        new_state = states[origin['doc']]['state']
                        old_summary['historical_failure_attempts'] = old_summary.get('historical_failure_attempts',0) + max(0,states[origin['doc']].get('failures',0)-old_entry.get('failures',0))
                        old_summary['states'][old_state] -= 1
                        old_summary['states'][new_state] = old_summary['states'].get(new_state, 0) + 1
                        old_summary['states'] = {k: v for k, v in old_summary['states'].items() if v}
                        db.execute('UPDATE units SET summary=? WHERE unit=?', (json.dumps(old_summary), origin['unit']))
                        if new_state == old_summary['default_state']:
                            db.execute('DELETE FROM exceptions WHERE unit=? AND doc=?', (origin['unit'], origin['doc']))
                        else:
                            db.execute('UPDATE exceptions SET entry=?,retry_unit=NULL WHERE unit=? AND doc=?', (json.dumps(dict(states[origin['doc']],model_attempt_unit=unit_id)), origin['unit'], origin['doc']))
                    if marker.exists():
                        # Origin is the only retry/provenance authority. A bounded
                        # retry item retains its aggregate outcome, without a second
                        # copy of the same exceptional document/source history.
                        retry_summary = dict(summary, default_state=new_state, retry_origin={'unit':origin['unit'],'doc':origin['doc'],'previous_entry':old_entry,'reason':origin.get('reason')})
                        db.execute('UPDATE units SET summary=? WHERE unit=?', (json.dumps(retry_summary), unit_id))
                        retry_summary['reclaim_sources'] = [{'unit':unit_id,'doc':origin['doc']}]
                        if new_state == old_summary['default_state']:
                            retry_summary['reclaim_sources'].append({'unit':origin['unit'],'doc':origin['doc']})
                        retry_summary['reclaim_attempts'] = [{'unit':old_entry.get('model_attempt_unit',origin['unit']),'doc':origin['doc']}]
                        if new_state == old_summary['default_state']:
                            retry_summary['reclaim_attempts'].append({'unit':unit_id,'doc':origin['doc']})
                        db.execute('UPDATE units SET summary=? WHERE unit=?', (json.dumps(retry_summary),unit_id))
                        db.execute('DELETE FROM exceptions WHERE unit=?', (unit_id,))
                    checkpoint('authority_transaction')
                fsync_directory(store.path.parent)
                # Crash between the authoritative DB and this ledger update is
                # recoverable: cleanup recovery also reconciles admission below.
                if admission['units'].pop(unit_id, None) is not None:
                    admission['retirements'] += 1
                    _atomic(Admission(root).path, admission)
            checkpoint('after_commit')
            _finish_cleanup(store, unit_id, checkpoint)
            return {'unit': unit_id, 'state': 'compacted'}
        except (Exception, ResourcePaused) as error:
            store.note_error(unit_id, error)
            return {'unit': unit_id, 'state': 'skipped' if isinstance(error, NotCompactable) else 'compaction_failed', 'reason': str(error)}


def compact_available(root, limit=512):
    """Stream candidates, recover cleanup first, and keep returned diagnostics bounded."""
    if limit <= 0:
        raise ValueError('Compaction limit must be positive')
    root = checked_run(root)
    store = ControlState(root)
    result = {'compacted': 0, 'skipped': 0, 'failed': 0, 'reasons': {}}
    _pass_local.receipts = set()
    try:
        with store.connection() as db:
            pending = [r[0] for r in db.execute('SELECT unit FROM units WHERE authoritative=1 AND cleanup_pending=1 ORDER BY updated LIMIT ?', (limit,))] if db else []
            queued = [r[0] for r in db.execute("SELECT unit FROM backlog WHERE phase='terminal' ORDER BY updated LIMIT ?", (limit,)) if r[0] not in pending] if db else []
        def candidates():
            yield from pending
            yield from queued
            with os.scandir(root / 'units') if (root / 'units').exists() else _empty_entries() as entries:
                for entry in entries:
                    if entry.name not in pending and entry.name not in queued and entry.is_dir(follow_symlinks=False) and (Path(entry.path) / 'commit.json').is_file():
                        yield entry.name
        for number, unit in enumerate(candidates()):
            if number >= limit:
                break
            # Complete DB-before-ledger crashes under the same admission lock.
            if store.get(unit):
                with Admission(root).locked() as admission:
                    if any(x['unit_id'] == unit for x in admission['active'].values()):
                        raise ValueError('Compacted unit unexpectedly owns active reservations')
                    if admission['units'].pop(unit, None) is not None:
                        admission['retirements'] += 1
                        _atomic(Admission(root).path, admission)
            item = compact_unit(root, unit)
            counter = {'compacted':'compacted','skipped':'skipped'}.get(item['state'], 'failed')
            result[counter] += 1
            if item.get('reason'):
                reason = item['reason']
                result['reasons'][reason] = result['reasons'].get(reason, 0) + 1
        return result
    finally:
        _pass_local.receipts = None


from contextlib import contextmanager
@contextmanager
def _empty_entries():
    yield ()


def retry_compacted(root, args):
    """Same explicit retry policy, one bounded new item per selected exception."""
    from control_state import retry_ready
    from work_units import write_json
    from resource_admission import ChargedFile
    store = ControlState(root)
    wanted = set(args.unit) if args.unit else None
    selected = set(args.document) if getattr(args, 'document', None) else None
    if not args.reopen:
        return
    with compactor_lock(root):
        for unit_id, doc in store.exception_keys(wanted):
            if selected and doc not in selected:
                continue
            exception = store.exception(unit_id, doc)
            current = HistoricalUnitState(root, unit_id).state(doc)
            if not exception or current['state'] not in args.states:
                continue
            if exception['retry_unit'] and retry_ready(root, exception['retry_unit']):
                continue  # normal legacy retry handles a completed existing target
            number = hashlib.sha256((unit_id + doc + exception['entry'].__repr__()).encode()).hexdigest()[:24]
            retry = WorkUnit(root, exception['retry_unit'] or f'retry-{number}')
            try:
                # Reserve the PDF before ANY retry files/journal are written.
                Admission(root).admit(retry, {'document_id':doc}, reopen=True)
                with store.connection() as db, db:
                    db.execute('UPDATE exceptions SET retry_unit=? WHERE unit=? AND doc=?', (retry.unit_id, unit_id, doc))
                with Admission(root).claim(retry, {'document_id':doc}, 'retrying', reopen=True):
                    write_json(retry.folder / '.q3d-retry.json', {'unit':unit_id,'doc':doc,'ready':False,'reason':args.reason})
                    staging = store.root / 'q3c-staging' / f'retry-{retry.unit_id}.gz'
                    with ChargedFile(staging) as raw, io.BufferedWriter(raw,buffer_size=65536) as buffered:
                        with gzip.GzipFile(fileobj=buffered,filename='',mode='wb',mtime=0) as output:
                            output.write((json.dumps(exception['plan'])[:-1] + ',"sources":[').encode())
                            for i, source in enumerate(store.sources(unit_id, doc)):
                                output.write(((',' if i else '') + json.dumps(source, ensure_ascii=False)).encode())
                            output.write(b']}\n')
                        buffered.flush();raw.durable()
                    os.replace(staging, retry.folder / 'plan.jsonl.gz')
                    fsync_directory(staging.parent)
                    fsync_directory(retry.folder)
                    # Stream sparse attempt counters, keeping reopen's retry_base.
                    for kind in ('chandra','granite'):
                        path = retry.folder / 'models' / f'{kind}.results.jsonl'
                        if path.exists():
                            path.unlink()
                        last = ''
                        while True:
                            with store.connection() as db:
                                rows = db.execute('SELECT key,attempt FROM attempts WHERE unit=? AND doc=? AND kind=? AND key>? ORDER BY key LIMIT ?', (exception['entry'].get('model_attempt_unit',unit_id),doc,kind,last,BATCH)).fetchall()
                            if not rows:
                                break
                            append_jsonl(path, [dict(key=key,doc=doc,attempt=attempt,final=False,status='requeued',retry_base=attempt) for key,attempt in rows])
                            last = rows[-1][0]
                    retry.record(doc,'pending',retry_of=current['state'],reason=args.reason,prior_failures=exception['entry'].get('failures',0))
                    write_json(retry.folder / '.q3d-retry.json', {'unit':unit_id,'doc':doc,'ready':True,'reason':args.reason})
                    Admission(root).transition(retry,doc,'admitted')
                print(json.dumps({'unit':unit_id,'retry_unit':retry.unit_id,'document':doc,'requeued':1}))
            except AdmissionBlocked as error:
                print(json.dumps({'unit':unit_id,'document':doc,**error.detail}))
