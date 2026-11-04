"""Persistent admission with durable, scoped artifact reservations.

The run lock protects capacity transfers, not document I/O. Physical usage is
reconciled under a bounded scope lock; unfinished writes retain their durable
upper bound after process death. See resource_accounting for the protocol.
"""
from __future__ import annotations

import fcntl
import io
import json
import os
import shutil
import stat as stat_mode
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from posix_locks import acquire_exclusive
from publication_manifest import load_publication_manifest
from typing import Any

DEFAULTS = {
    # Emergency bookkeeping ceiling: twice the default document window.
    "max_open_units": 200,
    "max_uncompacted_units": 1000,
    "max_staging_entries": 50_000,
    "max_staging_bytes": 20_000_000_000,
    "max_active_documents": 100,
    "max_temp_entries": 200_000,
    "max_temp_bytes": 100_000_000_000,
    "reserve_entries_per_document": 1200,
    "reserve_bytes_per_document": 300_000_000,
    "safety_entries": 32,
    "safety_bytes": 128 * 1024 * 1024,
    "max_artifact_bytes": 512 * 1024 * 1024,
    # Upper allowance per new/rewritten file for GPFS block rounding.
    "allocation_quantum": 8 * 1024 * 1024,
}
SCHEMA = "work-admission-3"
_local = threading.local()
_thread_locks: dict[Path, threading.Lock] = {}
_thread_locks_guard = threading.Lock()


class AdmissionBlocked(Exception):
    def __init__(self, reason: str, **detail: Any):
        self.detail = {"state": "admission_blocked", "reason": reason, **detail}
        super().__init__(json.dumps(self.detail))


class ResourcePaused(BaseException):
    """Control-flow pause: never swallowed as a PDF/model quality failure."""
    def __init__(self, reason: str, **detail: Any):
        self.detail = {"state": "resource_paused", "reason": reason, **detail}
        super().__init__(json.dumps(self.detail))


def fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_directory(path.parent)
    if path.name == 'admission.json':
        from lane_telemetry import observe
        observe('rewrite')


def census(paths: list[Path]) -> dict[str, int]:
    counts = {"entries": 0, "logical_bytes": 0, "allocated_bytes": 0}
    for path in paths:
        try:
            initial = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        if stat_mode.S_ISLNK(initial.st_mode):
            raise ValueError(f"Charged tree is a symlink: {path}")
        counts['entries'] += 1
        counts['allocated_bytes'] += initial.st_blocks * 512
        pending = [path] if stat_mode.S_ISDIR(initial.st_mode) else []
        if stat_mode.S_ISREG(initial.st_mode):
            counts['logical_bytes'] += initial.st_size
        while pending:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    try:
                        measured = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if stat_mode.S_ISLNK(measured.st_mode):
                        raise ValueError(f'Charged entry is a symlink: {entry.path}')
                    counts['entries'] += 1
                    counts['allocated_bytes'] += measured.st_blocks * 512
                    if stat_mode.S_ISREG(measured.st_mode):
                        counts['logical_bytes'] += measured.st_size
                    elif stat_mode.S_ISDIR(measured.st_mode):
                        pending.append(Path(entry.path))
    return counts


class Admission:
    def __init__(self, root: Path):
        self.root = root.resolve()
        from warc_sources import ensure_outside
        from warc_pipeline import protected_roots
        ensure_outside(self.root, protected_roots())
        self.path = self.root / "admission.json"
        self.lock_path = self.root / ".admission.lock"

    @contextmanager
    def locked(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with _thread_locks_guard:
            process_lock = _thread_locks.setdefault(self.root, threading.Lock())
        # POSIX record locks coordinate GPFS nodes; the mutex is also required
        # because record locks are process-owned and do not exclude threads.
        waiting = time.monotonic()
        with process_lock, self.lock_path.open("a+b") as lock:
            acquire_exclusive(lock)
            waited = time.monotonic()-waiting
            try:
                state = json.loads(self.path.read_text()) if self.path.exists() else {
                    "schema": SCHEMA, "limits": dict(DEFAULTS), "active": {}, "units": {}, "released_documents": 0, "retirements": 0, "published_shards": 0,
                }
                if not self.path.exists():
                    state["limits"]["allocation_quantum"] = max(DEFAULTS["allocation_quantum"], 2*os.statvfs(self.root).f_frsize)
                if state.get("schema") != SCHEMA:
                    raise ValueError("Unsupported admission ledger")
                yield state
            finally:
                fcntl.lockf(lock, fcntl.LOCK_UN)
                from lane_telemetry import observe
                observe('lock', phase=waited)

    def configure(self, changes: dict[str, int]) -> None:
        with self.locked() as state:
            limits = {**DEFAULTS, **state['limits']}
            for key, value in changes.items():
                if key not in DEFAULTS or type(value) is not int or value < 0:
                    raise ValueError(f'Invalid admission limit {key}={value}')
                limits[key] = value
            if limits['allocation_quantum'] < 2 * os.statvfs(self.root).f_frsize:
                raise ValueError('Allocation allowance below filesystem minimum')
            if any(limits[k] == 0 for k in DEFAULTS if not k.startswith('safety_')):
                raise ValueError('Non-safety limits must be positive')
            if limits['safety_bytes'] >= limits['max_temp_bytes'] or limits['safety_entries'] >= limits['max_temp_entries']:
                raise ValueError('Safety reserve must be smaller than budget')
            state['limits'] = limits
            for item in state['active'].values():
                item['reserved_bytes'] = max(item['reserved_bytes'], limits['reserve_bytes_per_document'])
                item['reserved_entries'] = max(item['reserved_entries'], limits['reserve_entries_per_document'])
            self._check_reservations(state)
            _atomic(self.path, state)

    def _paths(self, state):
        return [p for unit in state['units'] for p in
                (self.root/'scratch'/unit, self.root/'units'/unit)]

    def _pools(self, state):
        from resource_accounting import pools
        return pools(self, state)

    def _system_staging(self, state):
        """Planning/publication scope; never walk document or unit trees."""
        index_staging = census([self.root / 'q3c-staging'])
        for pending in (self.root / 'q3c-staging').glob('*/plan-commit.json'):
            transaction = json.loads(pending.read_text())
            manifest = self.root / 'plan' / f"generation-{transaction['generation']:04d}.json"
            if not manifest.exists():
                partial_units = census([] if transaction.get('unit_plan') else [self.root / 'units' / unit for unit in transaction['units']])
                for key in index_staging:
                    index_staging[key] += partial_units[key]
                generation = transaction['generation']
                for suffix in ('ids', 'hashes', 'rejected.jsonl.gz', 'plans.gz', 'locators.sqlite'):
                    path = self.root / 'plan' / f'generation-{generation:04d}.{suffix}'
                    if path.exists():
                        stat = path.stat()
                        index_staging['entries'] += 1
                        index_staging['logical_bytes'] += stat.st_size
                        index_staging['allocated_bytes'] += stat.st_blocks * 512
        for path in self._publication_files(state):
            try:
                stat = path.stat()
            except FileNotFoundError:
                if path.name.endswith(('-journal', '-wal', '-shm')):
                    # An independently charged locator journal can disappear
                    # during a detached census. The ticket epoch is revalidated
                    # under admission before this measurement is authoritative.
                    continue
                raise
            index_staging['entries'] += 1
            index_staging['logical_bytes'] += stat.st_size
            index_staging['allocated_bytes'] += stat.st_blocks * 512
        return index_staging

    def _usage(self, state):
        processing, staging = self._pools(state)
        return {key: processing[key]+staging[key] for key in processing}

    def _publication_files(self, state):
        dataset = self.root / 'dataset'
        current = f"part-{state.get('published_shards', 0):05d}"
        files = set(dataset.glob(f'*/{current}.*'))
        files.update(p for p in dataset.glob('*/*') if '.partial' in p.name or p.name.endswith('.tmp'))
        files.update(p for p in dataset.glob('.*') if '.partial' in p.name or p.name.endswith('.tmp'))
        files.update(p for p in dataset.glob('indexes/*') if p.name.endswith(('-journal', '-wal', '-shm')))
        # Locator journals have independent durable tickets and may change
        # without the system stripe. Counting them in this scope would make an
        # unrelated system writer falsely exceed its own operation allowance.
        # The ticket remains in _pools until FULL commit and journal cleanup.
        covered = set()
        for item in state.get('units', {}).values():
            intent = item.get('materialization', {})
            name = intent.get('identity', {}).get('index_name')
            if name and intent.get('locator_reservation'):
                index = self.root/'plan'/name
                if index.parent != self.root/'plan':
                    raise ValueError('Unsafe reserved locator index')
                covered.update(str(index)+suffix for suffix in ('-journal','-wal','-shm'))
        files.update(p for p in (self.root / 'plan').glob('*.sqlite-*') if str(p) not in covered)
        return [p for p in files if p.is_file()]

    def published(self, count):
        """Called only after the fsynced publication manifest is persisted."""
        with mutation(self.root/'dataset'/'published.json'), self.locked() as state:
            manifest = self.root / 'dataset' / 'published.json'
            actual = len(load_publication_manifest(manifest)['shards']) if manifest.exists() else 0
            if count != actual:
                raise ValueError('Publication cursor must match durable manifest')
            if state['published_shards'] == count:
                return
            state['published_shards'] = count
            _atomic(self.path, state)

    def _check_reservations(self, state, path=None, operation_bytes=0, operation_entries=0, new_document=False):
        limits = state['limits']
        if new_document:
            self.check_memory(state)
        if new_document and state.get('model_services') and len(state['active']) > self.cpu_admission_limit(state):
            raise AdmissionBlocked('active_work_budget', counter='model_backlog',
                                   pressure=state.get('model_pressure', {}).get('state'),
                                   limit=self.cpu_admission_limit(state))
        processing, staging = self._pools(state)
        # Separate document reservations from shared unit state and staging.
        estimated = dict(processing)
        doc_path = None
        if path is not None:
            for doc, item in state['active'].items():
                candidate = self.root/'scratch'/item['unit_id']/doc
                if path == candidate or candidate in path.parents:
                    doc_path = doc
                    break
        for doc, item in state['active'].items():
            actual = item['usage']
            extra_bytes = operation_bytes if doc == doc_path else 0
            extra_entries = operation_entries if doc == doc_path else 0
            estimated['allocated_bytes'] += max(item['reserved_bytes'], actual['allocated_bytes']+extra_bytes)-actual['allocated_bytes']
            estimated['entries'] += max(item['reserved_entries'], actual['entries']+extra_entries)-actual['entries']
        if path is not None and doc_path is None:
            target = staging if 'segments' in path.relative_to(self.root).parts or 'dataset' in path.relative_to(self.root).parts or 'q3c-staging' in path.relative_to(self.root).parts or path.name.startswith('pdf-exact.sqlite') or path.name.endswith('locators.sqlite') else estimated
            target['allocated_bytes'] += operation_bytes
            target['entries'] += operation_entries
        tests = {
            'open_units': (len(state['units']), limits['max_open_units']),
            'active_documents': (len(state['active']), limits['max_active_documents']),
            'staging_entries': (staging['entries'], limits['max_staging_entries']),
            'staging_bytes': (staging['allocated_bytes'], limits['max_staging_bytes']),
            'reserved_entries': (estimated['entries']+staging['entries']+limits['safety_entries'], limits['max_temp_entries']),
            'reserved_bytes': (estimated['allocated_bytes']+staging['allocated_bytes']+limits['safety_bytes'], limits['max_temp_bytes']),
        }
        for key, (value, limit) in tests.items():
            if value > limit or new_document and key in ('staging_entries','staging_bytes') and value >= limit:
                raise AdmissionBlocked('active_work_budget', counter=key, proposed=value, limit=limit)

    def _open(self, state, unit):
        if unit.unit_id in state['units']:
            return
        # An incompatible/legacy backlog is never silently claimed as bounded.
        if not self.path.exists():
            untracked = [p.name for p in (self.root/'scratch').glob('*') if p.name != unit.unit_id]
            untracked += [p.parent.name for p in (self.root/'units').glob('*/segments')
                          if p.parent.name != unit.unit_id and any(x.suffix != '.json' for x in p.iterdir())]
            if untracked:
                raise AdmissionBlocked('unaccounted_existing_work', units=sorted(set(untracked)))
        untracked = [p.name for p in (self.root/'scratch').glob('*') if p.name not in state['units'] and p.name != unit.unit_id]
        if untracked:
            raise AdmissionBlocked('unaccounted_existing_work', units=sorted(set(untracked)))
        from control_state import ControlState
        ControlState(self.root).reserve(unit.unit_id, state['limits'].get('max_uncompacted_units', DEFAULTS['max_uncompacted_units']), create_ticket=False)
        state['units'][unit.unit_id] = {'opened_at':int(time.time())}

    def ensure_unit(self, unit, *, materializing=False):
        from control_state import HistoricalUnitState
        if HistoricalUnitState(self.root, unit.unit_id).compact:
            return {'state': 'retired'}
        with self.locked() as state:
            if materializing:
                self.check_memory(state)
            if unit.unit_id in state['units']:
                return {'state':'open'}
            if unit.is_committed() and self._retirable(unit):
                return {'state':'retired'}
            if materializing and len(state['active']) >= state['limits']['max_active_documents']:
                raise AdmissionBlocked('active_work_budget', counter='active_documents', proposed=len(state['active'])+1, limit=state['limits']['max_active_documents'])
            self._open(state, unit)
            self._check_reservations(state, new_document=materializing)
            from control_state import ControlState
            ControlState(self.root).reserve(unit.unit_id, state['limits'].get('max_uncompacted_units', DEFAULTS['max_uncompacted_units']))
            _atomic(self.path, state)
            return {'state':'open'}

    def admit(self, unit, document=None, *, reopen=False):
        """Reserve one document. Bulk form is for bounded fixture/import setup only."""
        from control_state import HistoricalUnitState
        if HistoricalUnitState(self.root, unit.unit_id).compact:
            raise AdmissionBlocked('unit_compacted', unit=unit.unit_id)
        from generation_plan import materialization_ready
        if not materialization_ready(self.root, unit.unit_id):
            raise AdmissionBlocked('unit_materializing', unit=unit.unit_id)
        documents = unit.documents() if document is None else [document]
        with self.locked() as state:
            if state['units'].get(unit.unit_id, {}).get('materialization'):
                raise AdmissionBlocked('unit_materializing', unit=unit.unit_id)
            if document is not None and document['document_id'] in state['active'] and state['active'][document['document_id']]['unit_id']==unit.unit_id:
                return state['active'][document['document_id']]
            if unit.is_committed() and not reopen and self._retirable(unit):
                return {'state':'retired'}
            self._open(state, unit)
            result = None
            added = False
            for document in documents:
                doc = document['document_id']
                if document.get('duplicate_of_unit'):
                    continue
                if not reopen and unit.states().get(doc,{}).get('state')=='complete' and not (unit.scratch/doc).exists():
                    continue
                if doc in state['active']:
                    if state['active'][doc]['unit_id'] != unit.unit_id:
                        raise AdmissionBlocked('document_owned_by_another_unit', document=doc)
                    result = state['active'][doc]
                    continue
                result = {'unit_id':unit.unit_id, 'state':'admitted',
                          'reserved_entries':state['limits']['reserve_entries_per_document'],
                          'reserved_bytes':state['limits']['reserve_bytes_per_document'],
                          'observed_pages':0, 'observed_tasks':0, 'admitted_at':int(time.time()),
                          'admitted_epoch':time.time()}
                state['active'][doc] = result
                added = True
            self._check_reservations(state,new_document=added)
            from control_state import ControlState
            ControlState(self.root).reserve(unit.unit_id, state['limits'].get('max_uncompacted_units', DEFAULTS['max_uncompacted_units']))
            _atomic(self.path, state)
            return result or {'state':'open'}

    @staticmethod
    def check_memory(state):
        from memory_guard import admission_status, NORMAL
        status = admission_status(state)
        if status != NORMAL:
            raise AdmissionBlocked('memory_pressure', pressure=status)
        from elastic_capacity import check_admission
        if state.get('pipeline_fault'):raise AdmissionBlocked('pipeline_integrity_fault',detail=state['pipeline_fault'])
        check_admission(state)

    @contextmanager
    def claim(self, unit, document, role, *, reopen=False, model_kind=None, endpoint=None):
        """Exclusive document ownership in the bounded ledger, no lease file forest."""
        from work_units import owner_is_alive, default_owner, LeaseHeld
        import uuid
        doc = document['document_id']; token = uuid.uuid4().hex
        from control_state import HistoricalUnitState
        with HistoricalUnitState(unit.root, unit.unit_id).read():
            if not reopen:
                from work_units import TERMINAL_STATES, RETRYABLE_STATES, DEFAULT_MAX_ATTEMPTS
                latest = unit.states().get(doc,{})
                if role in ('cpu_processing','model_running') and (unit.is_committed() or
                        role=='cpu_processing' and (latest.get('state') in TERMINAL_STATES or
                        latest.get('state') in RETRYABLE_STATES and latest.get('failures',0)>=DEFAULT_MAX_ATTEMPTS)):
                    raise LeaseHeld('Document is already terminal')
        existing=self.read_state()['active'].get(doc)
        if not existing or existing['unit_id']!=unit.unit_id:
            self.admit(unit, document, reopen=reopen)
        while True:
            item = self.read_state()['active'].get(doc)
            if item is None:
                raise LeaseHeld('Document was released before claim')
            holder = dict(item['claim']) if item.get('claim') else None
            alive = bool(holder and owner_is_alive(holder['owner']))
            if alive:
                raise LeaseHeld(f'Document {doc} is owned by {holder["role"]}')
            from resource_accounting import scope_lock, recover_pending
            scope=('document',unit.unit_id,doc)
            with scope_lock(self,scope):
                if item.get('document_envelope') or item.get('write_in_progress'):
                    recovery=self.read_state()
                    if recovery['active'].get(doc,{}).get('claim')!=holder:
                        continue
                    recover_pending(self,recovery,scope)
                with self.locked() as state:
                    if state['units'].get(unit.unit_id,{}).get('materialization'):
                        raise AdmissionBlocked('unit_materializing',unit=unit.unit_id)
                    if role == 'cpu_processing':
                        self.check_memory(state)
                    item = state['active'].get(doc)
                    if item is None:
                        raise LeaseHeld('Document was released before claim')
                    if item['unit_id']!=unit.unit_id:
                        raise LeaseHeld('Document moved to another unit')
                    if item.get('claim') != holder:
                        continue
                    if alive:
                        raise LeaseHeld(f'Document {doc} is owned by {holder["role"]}')
                    item['claim'] = {'owner':default_owner(), 'role':role, 'token':token,
                                     'claimed_epoch':time.time()}
                    if model_kind is not None:
                        item['claim'].update(model_kind=model_kind, endpoint=endpoint)
                        if hasattr(endpoint, 'record'):
                            item['claim'].update(endpoint_generation=endpoint.record['generation'],
                                                 logical_service=endpoint.record['logical_service'])
                    item['state'] = role
                    # The existing document reservation already charges this entire
                    # envelope globally. Scratch writes can spend it independently.
                    if not item.get('write_in_progress'):
                        item['document_envelope'] = token
                        item['usage']['entries'] = max(item['usage']['entries'], item['reserved_entries'])
                        item['usage']['allocated_bytes'] = max(item['usage']['allocated_bytes'], item['reserved_bytes'])
                    guard = state.get('memory_guards', {}).get(os.environ.get('SLURM_JOB_ID'))
                    if role == 'cpu_processing' and guard:
                        guard['last_cpu_claim_epoch'] = item['claim']['claimed_epoch']
                        guard['cpu_claim_count'] = guard.get('cpu_claim_count', 0)+1
                    _atomic(self.path, state)
                    break
        claims = getattr(_local, 'claims', {})
        previous_claim = claims.get(doc)
        _local.claims = {**claims, doc:token}
        _local.claim_phases = {**getattr(_local,'claim_phases',{}),doc:role}
        from lane_telemetry import observe
        if role == 'cpu_processing':
            observe('claim', doc, token=token)
            from worker_progress import start
            start(doc, token, sample="thread")
        try:
            yield
        finally:
            final_phase=getattr(_local,'claim_phases',{}).pop(doc,role)
            _local.claims = {key:value for key,value in getattr(_local,'claims',{}).items() if key!=doc}
            if previous_claim is not None:
                _local.claims[doc]=previous_claim
            if role == 'cpu_processing':
                from worker_progress import close
                close()
                observe('release', doc)
            # Scope ownership excludes artifact I/O before reducing its charged
            # envelope. On crash the full durable envelope remains accounted.
            from resource_accounting import scope_lock, forget_envelope, envelope_pending, recover_pending
            with scope_lock(self, ('document',unit.unit_id,doc)):
                if envelope_pending(self,doc,token):
                    recover_pending(self,self.read_state(),('document',unit.unit_id,doc))
                measured = census([unit.scratch/doc])
                with self.locked() as state:
                    item = state['active'].get(doc)
                    if item and item.get('claim',{}).get('token') == token:
                        if item.pop('document_envelope',None)==token:
                            item['usage']=measured
                        item['state']=final_phase
                        if role=='cpu_processing' and final_phase in ('waiting_models','ready_to_commit'):
                            item['runnable_epoch']=time.time()
                        del item['claim']
                        _atomic(self.path, state)
                forget_envelope(self,doc,token)

    def transition(self, unit, doc, phase, *, model_kind=None, model_finals=0):
        token=getattr(_local,'claims',{}).get(doc)
        if token and not model_finals:
            item=self.read_state()['active'].get(doc,{})
            claim=item.get('claim',{})
            if claim.get('token')!=token:
                raise ResourcePaused('claim_generation_mismatch',document=doc)
            if claim.get('role')=='cpu_processing':
                # The fsynced unit journal owns stage completion. This field is
                # an observation; publish its last value with claim release.
                _local.claim_phases[doc]=phase
                from lane_telemetry import observe
                observe('transition',doc,phase)
                return
        with self.locked() as state:
            item = state['active'].get(doc)
            if item and item['unit_id'] == unit.unit_id:
                item['state'] = phase
                if model_kind and model_finals and state.get('model_services'):
                    now = time.time(); history = state.setdefault('model_terminal_bins', {}).setdefault(model_kind, {})
                    bucket = str(int(now//10)); ready = state.get('model_pressure', {}).get('models', {}).get(model_kind, {}).get('ready', 0)
                    history.setdefault(bucket, dict(count=0, ready=ready))['count'] += model_finals
                    for key in list(history):
                        if now-int(key)*10 > 300: del history[key]
                _atomic(self.path, state)

        from lane_telemetry import observe
        observe('transition', doc, phase)

    @staticmethod
    def cpu_admission_limit(state):
        cap = state['limits']['max_active_documents']
        if not state.get('model_services'): return cap
        p = state.get('model_pressure', {})
        if state.get('elastic_controller'):
            # The generation-fenced elastic gate is the final CPU authority.
            # Pressure is telemetry here, not an independent zero-admission loop.
            return cap
        if time.time()-p.get('observed_at', 0) > 75 or p.get('state') == 'PAUSED': return 0
        return max(1, cap//2) if p.get('state') == 'THROTTLED' else cap

    def bind_model_services(self, root, **thresholds):
        config = dict(root=str(Path(root).resolve()), throttle_minutes=10, pause_minutes=30,
                      pause_resume_minutes=15, resume_minutes=5, rate_started_at=time.time())
        if any(k not in config or k in ('root','rate_started_at') or not isinstance(v, (int,float)) or v <= 0 for k,v in thresholds.items()):
            raise ValueError('Invalid model pressure thresholds')
        config.update(thresholds)
        if not config['resume_minutes'] < config['throttle_minutes'] < config['pause_resume_minutes'] < config['pause_minutes']:
            raise ValueError('Pressure hysteresis thresholds must be ordered')
        with self.locked() as state:
            prior = state.get('model_services')
            if prior:
                if prior['root'] != config['root']: raise ValueError('Model service deployment cannot change within a run')
                return
            state['model_services'] = config
            state['model_pressure'] = dict(state='PAUSED', observed_at=0, models={})
            _atomic(self.path, state)

    def endpoint_lost(self, endpoint):
        with self.locked() as state:
            losses = state.setdefault('model_endpoint_losses', {})
            key = endpoint.record['logical_service']
            losses[key] = dict(generation=endpoint.record['generation'], retry_after=time.time()+30)
            _atomic(self.path, state)

    def refresh_model_pressure(self, pending):
        from model_services import discover, pressure, event
        state = self.read_state(); config = state.get('model_services')
        if not config: return None
        now = time.time()
        if now-state.get('model_pressure', {}).get('observed_at', 0) < 15: return state['model_pressure']
        ready = {k:len(discover(config['root'], k)) for k in ('chandra','granite')}
        with self.locked() as state:
            if now-state.get('model_pressure', {}).get('observed_at', 0) < 15: return state['model_pressure']
            prior = state.get('model_pressure', {}).get('state', 'NORMAL')
            value = pressure(prior, pending, ready, state.get('model_terminal_bins', {}), now, config)
            state['model_pressure'] = value
            _atomic(self.path, state)
        if prior != value['state']: event(config['root'], 'admission_pressure', run_root=str(self.root), **value)
        return value

    def pause(self, unit, detail):
        with self.locked() as state:
            for doc,item in state['active'].items():
                if item['unit_id'] == unit.unit_id and (not detail.get('document') or detail['document']==doc):
                    item['state'] = 'resource_paused'; item['pause'] = detail
            _atomic(self.path, state)

    def release(self, unit, doc):
        """Transfer verified output to staging only after durable scratch removal."""
        from work_units import read_jsonl
        with self.locked() as state:
            item = state['active'].get(doc)
            if not item or item['unit_id'] != unit.unit_id or item.get('write_in_progress') or (unit.scratch/doc).exists():
                return False
            entry = unit.states().get(doc, {})
            if entry.get('state') != 'complete':
                return False
            # Verified segment manifest + durable complete journal is the proof.
            manifest = unit.folder/'segments'/f'{entry["segment"]}.json'
            if not manifest.exists() or doc not in json.loads(manifest.read_text())['document_ids']:
                return False
            del state['active'][doc]
            state['released_documents'] += 1
            _atomic(self.path, state)
            return True

    def has_claims(self, unit):
        with self.locked() as state:
            return any(x['unit_id']==unit.unit_id and x.get('claim') for x in state['active'].values())

    def release_terminal(self, unit):
        # Exhausted/terminal failures have no segment; the durable unit commit
        # preserves their provenance. Never release a paused or live document.
        with self.locked() as state:
            if not unit.is_committed() or unit.scratch.exists() or unit.workable():
                return
            for doc,item in list(state['active'].items()):
                if item['unit_id']==unit.unit_id and not item.get('claim') and not item.get('write_in_progress'):
                    del state['active'][doc]; state['released_documents'] += 1
            _atomic(self.path,state)

    def _retirable(self, unit):
        state = json.loads(self.path.read_text()) if self.path.exists() else {'published_shards':0}
        if state.get('units', {}).get(unit.unit_id, {}).get('write_in_progress'):
            return False
        if self._publication_files(state):
            return False
        if not unit.is_committed() or unit.scratch.exists() or unit.workable():
            return False
        if any((unit.folder / name).exists() for name in ['lease.json','lease-chandra.json','lease-granite.json']):
            return False
        from work_units import read_jsonl
        from control_state import HistoricalUnitState
        if HistoricalUnitState(self.root, unit.unit_id).compact:
            return True
        commit = json.loads((unit.folder / 'commit.json').read_text())
        published_path = self.root / 'dataset' / 'published.json'
        published = load_publication_manifest(published_path)
        keys = {k for shard in published['shards'] for k in shard.get('segments', [])}
        for segment in commit['segments']:
            if f"{unit.unit_id}/{segment['segment']}" not in keys:
                return False
        # Manifests transfer to permanent unit state; all other staged entries,
        # including orphan partials, must have disappeared.
        folder = unit.folder / 'segments'
        return not folder.exists() or all(p.is_file() and p.name.startswith('seg-') and p.suffix == '.json' for p in folder.iterdir())

    def retire(self, unit):
        with self.locked() as state:
            if unit.unit_id not in state['units'] or any(x['unit_id']==unit.unit_id for x in state['active'].values()) or not self._retirable(unit):
                return False
            item = state['units'].pop(unit.unit_id)
            item.update(state='retired', retired_at=int(time.time()))
            _atomic(unit.folder / 'admission-retired.json', item)
            state['retirements'] += 1
            _atomic(self.path, state)
            return True

    def read_state(self):
        """One coherent atomic ledger version; no reconciliation or shared lock."""
        try:
            with self.path.open() as handle:
                state = json.load(handle)
        except FileNotFoundError:
            state = dict(schema=SCHEMA, limits=dict(DEFAULTS), active={}, units={},
                         released_documents=0, retirements=0, published_shards=0)
        if state.get('schema') != SCHEMA:
            raise ValueError('Unsupported admission ledger')
        return state

    def heartbeat(self):
        """Bounded by configured active windows, independent of historical units.

        The ledger is atomically replaced after fsync. A heartbeat reports only
        persisted observations, never freshness inferred from scheduler queries.
        Older ledgers explicitly report no progress receipt yet.
        """
        state = self.read_state()
        return dict(progress=state.get('durable_progress'),
                    released_documents=state.get('released_documents', 0),
                    published_shards=state.get('published_shards', 0),
                    fatal_error=state.get('fatal_error'),
                    fatal_error_reporting='unavailable' if 'fatal_error' not in state else 'reported')

    def snapshot(self):
        # Read observational page/task metadata without admission ownership.
        # Capacity comes from one coherent durable ledger version.
        from work_units import read_jsonl
        view = self.read_state()
        observed = {}
        batches = {}
        for unit in {item['unit_id'] for item in view['active'].values()}:
            folder = self.root/'units'/unit/'models'
            for kind in ('chandra','granite'):
                try:
                    done = {r['key']:r for r in read_jsonl(folder/f'{kind}.results.jsonl')}
                    by_doc = {}
                    for row in read_jsonl(folder/f'{kind}.tasks.jsonl'):
                        by_doc.setdefault(row['doc'],set()).add(row['key'])
                except FileNotFoundError:
                    done, by_doc = {}, {}
                batches[unit,kind] = done, by_doc
        for doc,item in view['active'].items():
            inspection = self.root/'scratch'/item['unit_id']/doc/'pymupdf_inspection.json'
            try:
                pages = int(json.loads(inspection.read_text()).get('page_count') or 0)
            except (FileNotFoundError, NotADirectoryError):
                # Optional telemetry from an unlocked, possibly stale ledger view.
                # Commit cleanup can remove the scratch hierarchy while observed.
                # ENOTDIR is equivalent to ENOENT only for this observation;
                # permission/I/O errors and malformed data must still propagate.
                pages = 0
            tasks = pending = 0
            for kind in ('chandra','granite'):
                done, by_doc = batches[item['unit_id'],kind]
                keys = by_doc.get(doc,())
                tasks += len(keys)
                pending += sum(done.get(key,{}).get('final') is not True for key in keys)
            observed[doc] = pages,tasks,pending
        state = view
        pages = tasks = pending = 0
        for doc,item in state['active'].items():
            p,t,n = observed.get(doc,(0,0,0))
            pages += p; tasks += t; pending += n
            item['observed_pages'] = max(item['observed_pages'],p)
            item['observed_tasks'] = max(item['observed_tasks'],t)
        processing, staging = self._pools(state)
        state['telemetry'] = {'active_units':len({v['unit_id'] for v in state['active'].values()}),
                              'open_units':len(state['units']), 'active_documents':len(state['active']),
                              'pages_in_scratch':pages, 'model_tasks':tasks, 'pending_tasks':pending,
                              'processing':processing,'staging':staging,
                              'usage':{k:processing[k]+staging[k] for k in processing},
                              'usage_basis':'durable upper bounds; in-flight writes remain reserved'}
        return state


def charged_path(path: Path):
    """Locate a production work-unit tree, without ambient/global run settings."""
    path = path.absolute()
    parts = path.parts
    for i in range(len(parts)-2, 0, -1):
        if parts[i] in ('scratch', 'units'):
            root = Path(*parts[:i]); unit = parts[i+1]
            if parts[i]=='scratch' and (root/'admission.json').exists():
                # Retired plans must not turn a stale extractor into an
                # unaccounted writer. The scope guard rejects missing authority.
                return Admission(root),unit
            if (root / 'units' / unit / 'plan.jsonl.gz').exists() or ((root / 'admission.json').exists() and unit in json.loads((root / 'admission.json').read_text()).get('units', {})):
                if parts[i] == 'units' and 'models' not in parts[i+2:] and 'segments' not in parts[i+2:]:
                    if not (root / 'admission.json').exists() or unit not in json.loads((root / 'admission.json').read_text()).get('units',{}):
                        return None  # Permanent plan/journal state is a separate future index milestone.
                return Admission(root), unit
    for i in range(len(parts)-1, 0, -1):
        if parts[i] == 'q3c-staging' or (parts[i] == 'plan' and (path.name.startswith('pdf-exact.sqlite') or path.name.endswith('locators.sqlite'))):
            root = Path(*parts[:i])
            if (root / 'admission.json').exists():
                return Admission(root), None
    for i in range(len(parts)-2, 0, -1):
        if parts[i] == 'dataset':
            root = Path(*parts[:i])
            if (root / 'admission.json').exists():
                return Admission(root), None  # Publication ownership is independent of unit retirement.
    return None


@contextmanager
def artifact(path: Path, logical_bytes: int, entries: int = 1, *, exclusive=False):
    """Persist capacity before I/O; reconcile only this writer's scope after it.

    Exclusive mode is reserved for terminal commit's claim/finalization barrier.
    Ordinary document, unit and publication writes release the admission lock.
    """
    path = Path(path)
    held_root = getattr(_local, 'root', None)
    if held_root is not None and path.absolute().is_relative_to(held_root):
        from resource_accounting import check_nested
        check_nested(path)
        yield
        return
    found = charged_path(path)
    if found is None:
        yield
        return
    from resource_accounting import operation
    with operation(found[0], path, logical_bytes, entries, exclusive=exclusive):
        yield


def artifact_limit(path: Path):
    found = charged_path(path)
    if not found:
        return None
    if getattr(_local, 'root', None) == found[0].root:
        return _local.limits['max_artifact_bytes']
    return json.loads(found[0].path.read_text())['limits']['max_artifact_bytes']


class BoundedBuffer(io.BytesIO):
    """Library encoders write to a capped RAM buffer before GPFS admission."""
    def __init__(self, path: Path):
        super().__init__()
        self.name = str(path)
        self.limit = artifact_limit(path)

    def write(self, data):
        end = self.tell() + len(data)
        if self.limit is not None and end > self.limit:
            raise ResourcePaused('oversized_artifact', path=self.name, bytes=end, limit=self.limit)
        return super().write(data)


def mkdir(path: Path, **kwargs):
    if path.exists():
        return
    missing = [p for p in [path, *path.parents] if not p.exists()]
    with artifact(path, 0, 1):
        path.mkdir(**kwargs)
        for p in missing:
            fsync_directory(p)
            fsync_directory(p.parent)


@contextmanager
def mutation(path: Path, *, historical_unit=None):
    """Serialize deletion with its scope's writer, without blocking other PDFs."""
    found = charged_path(path)
    def guard():
        if historical_unit is not None:
            from control_state import ControlState
            if ControlState(historical_unit[0]).get(historical_unit[1]):
                from work_units import LeaseHeld
                raise LeaseHeld('Unit control state is compacted; use compact retry')
    if found is None or getattr(_local, 'root', None) == found[0].root:
        if historical_unit is not None and found is None:
            # Historical journal mutation must still exclude compaction's final
            # authority transaction, even after active accounting was retired.
            with Admission(historical_unit[0]).locked():
                guard()
                yield
        else:
            if found is not None:
                from resource_accounting import check_nested
                check_nested(Path(path))
            guard()
            yield
        return
    from resource_accounting import operation
    # Terminal unit cleanup needs the same new-claim barrier as final commit.
    relative = Path(path).absolute().relative_to(found[0].root).parts
    if relative[0] == 'units':
        with found[0].locked() as state:
            if relative[1] not in state['units']:
                # Idempotent removal of already-published segment data after
                # retirement. New artifact writes to a retired unit are refused.
                guard()
                yield
                return
    exclusive = relative[0] == 'scratch' and len(relative) == 2
    with operation(found[0], Path(path), deleting=True, exclusive=exclusive):
        guard()
        yield


def rename(source: Path, destination: Path):
    """Rename within one scope, reserving parent-directory allocation first."""
    from resource_accounting import scope_for
    source, destination = Path(source), Path(destination)
    found = charged_path(destination)
    if found and scope_for(found[0].root, source) != scope_for(found[0].root, destination):
        raise ValueError('Rename escapes its reserved accounting scope')
    # One metadata entry allowance covers directory block growth; the source
    # inode/data are already charged. No payload is written or duplicated.
    with artifact(destination, 0):
        os.rename(source, destination)
        fsync_directory(destination.parent)
        if source.parent != destination.parent:
            fsync_directory(source.parent)


def cleanup(path: Path):
    with mutation(path):
        _cleanup(path)


def _cleanup(path: Path):
    """Idempotent, observable cleanup; callers must retain admission on failure."""
    if path.exists():
        try:
            shutil.rmtree(path)
        except OSError as error:
            raise ResourcePaused('cleanup_incomplete', path=str(path), error=str(error)) from error
    if path.exists():
        raise ResourcePaused('cleanup_incomplete', path=str(path))
    if path.parent.exists():
        fsync_directory(path.parent)


def controlled_stage(function):
    """Every production stage imports/reuses admission; pauses aren't failures."""
    from functools import wraps
    @wraps(function)
    def run(unit, *args, **kwargs):
        from work_units import LeaseHeld
        if function.__name__ == 'run_cpu':
            from warc_sources import ensure_outside
            ensure_outside(unit.root, args[0] if args else kwargs.get('protected', []))
        controller = Admission(unit.root)
        try:
            admitted = {'state':'open'} if function.__name__=='run_cpu' else controller.ensure_unit(unit)
            if admitted['state'] == 'retired':
                return {'state':'retired'}
            return function(unit, *args, **kwargs)
        except AdmissionBlocked as error:
            if error.detail.get('reason') == 'unit_compacted':
                return {'state':'retired'}
            return error.detail
        except LeaseHeld:
            from control_state import HistoricalUnitState
            if HistoricalUnitState(unit.root, unit.unit_id).compact:
                return {'state':'retired'}
            raise
        except ResourcePaused as error:
            controller.pause(unit, error.detail)
            return error.detail
    return run


class ChargedFile(io.FileIO):
    """Write directly to disk, reserving each buffer through Q3B admission."""
    def __init__(self, path):
        self.path = Path(path)
        self.limit = artifact_limit(self.path)
        mkdir(self.path.parent, parents=True, exist_ok=True)
        with artifact(self.path, 0):
            super().__init__(self.path, 'w+b')
        os.chmod(self.path, 0o600)

    def write(self, data):
        if not data:
            return 0
        end = self.tell() + len(data)
        if self.limit is not None and end > self.limit:
            raise ResourcePaused('oversized_artifact', path=str(self.path), bytes=end, limit=self.limit)
        with artifact(self.path, len(data)):
            from resource_accounting import dirty_file
            # Register before write: partial writes/exceptions need durability too.
            dirty_file(self)
            return super().write(data)

    def durable(self):
        self.flush()
        os.fsync(self.fileno())
