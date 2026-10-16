"""Q3C generation packs and Q3B-admitted lazy unit materialization.

One seekable gzip member per logical unit inside a single generation file, with
SQLite byte locators. Future units consume rows, never filesystem entries.
Generation/locator changes use the existing POSIX plan lock, including SQLite
rollback recovery. Completed authority remains exclusively in Q3D ControlState.
"""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import uuid

from exact_hash_index import dataset_lock
from resource_admission import Admission, ChargedFile, artifact, fsync_directory, mkdir, rename


class UnitIds(Sequence):
    def __init__(self, generation, count):
        self.generation, self.count = generation, count

    def __len__(self):
        return self.count

    def __getitem__(self, number):
        if isinstance(number, slice):
            return [self[i] for i in range(*number.indices(self.count))]
        if number < 0:
            number += self.count
        if not 0 <= number < self.count:
            raise IndexError(number)
        return f'g{self.generation:04d}-u{number:05d}'

    def __contains__(self, value):
        match = re.fullmatch(r'g(\d+)-u(\d+)', value)
        return bool(match and int(match[1]) == self.generation and
                    int(match[2]) < self.count and self[int(match[2])] == value)


class MemberWriter:
    def __init__(self, pack):
        self.pack = pack
        self.digest = hashlib.sha256()

    def write(self, data):
        self.digest.update(data)
        return self.pack.write(data)

    def flush(self):
        self.pack.flush()


class PlanBuilder:
    """Rebuild-only spool extension; no unit-sized buffers or per-unit files."""
    def __init__(self, staging):
        self.pack_path = staging / 'plans.gz'
        self.index_path = staging / 'locators.sqlite'
        raw = ChargedFile(self.pack_path)
        # Generation aggregates may exceed the per-PDF artifact ceiling. Every
        # bounded write still goes through Q3B's byte/entry staging accounting.
        raw.limit = None
        self.pack = io.BufferedWriter(raw, buffer_size=65536)
        with artifact(self.index_path, 65536):
            self.db = sqlite3.connect(self.index_path)
            self.db.executescript('''PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;
                PRAGMA cache_size=-8192; PRAGMA mmap_size=0; PRAGMA temp_store=FILE;
                CREATE TABLE units(number INTEGER PRIMARY KEY, offset INTEGER NOT NULL,
                    length INTEGER NOT NULL, documents INTEGER NOT NULL,
                    sha256 TEXT NOT NULL, phase TEXT NOT NULL);
                CREATE INDEX next_unit ON units(phase,number);
                PRAGMA user_version=1;''')
        self.output = None

    def begin(self):
        self.start = self.pack.tell()
        self.member = MemberWriter(self.pack)
        self.output = gzip.GzipFile(fileobj=self.member, filename='', mode='wb', mtime=0)
        return self.output

    def end(self, number, documents):
        self.output.close()
        self.output = None
        with artifact(self.index_path, 65536):
            self.db.execute('INSERT INTO units VALUES (?,?,?,?,?,?)',
                            (number, self.start, self.pack.tell()-self.start,
                             documents, self.member.digest.hexdigest(), 'planned'))
            if number % 256 == 255:
                self.db.commit()

    def finish(self):
        with artifact(self.index_path, 65536):
            self.db.commit()
            self.db.execute('PRAGMA journal_mode=DELETE')
            self.db.execute('PRAGMA synchronous=FULL')
        self.close()
        for path in (self.pack_path, self.index_path):
            with path.open('rb') as handle:
                os.fsync(handle.fileno())
        fsync_directory(self.pack_path.parent)

    def close(self):
        if self.output is not None:
            self.output.close()
            self.output = None
        if not self.pack.closed:
            self.pack.flush()
            os.fsync(self.pack.fileno())
            self.pack.close()
        self.db.close()


@contextmanager
def locator_db(root, manifest):
    """Caller holds plan ownership, also for hot rollback-journal recovery."""
    info = manifest['unit_plan']
    if info.get('format') != 'packed-gzip-units-1':
        raise ValueError('Unsupported packed generation plan')
    paths = [root/'plan'/info[key] for key in ('index', 'pack')]
    for path in paths:
        if path.parent != root/'plan' or path.is_symlink() or not path.is_file():
            raise ValueError('Unsafe or missing generation pack/index')
    for suffix in ('-journal', '-wal', '-shm'):
        if Path(str(paths[0])+suffix).is_symlink():
            raise ValueError('Unsafe generation locator companion')
    db = sqlite3.connect(paths[0], timeout=60)
    try:
        db.executescript('PRAGMA cache_size=-8192; PRAGMA mmap_size=0; PRAGMA temp_store=FILE; PRAGMA synchronous=FULL;')
        if db.execute('PRAGMA user_version').fetchone()[0] != 1:
            raise ValueError('Unsupported generation locator schema')
        yield db, paths[1]
    finally:
        db.close()


def unit_manifest(root, unit):
    match = re.fullmatch(r'g(\d+)-u(\d+)', unit)
    if not match:
        return None
    generation, number = map(int, match.groups())
    path = root/'plan'/f'generation-{generation:04d}.json'
    if not path.exists():
        return None
    manifest = json.loads(path.read_text())
    from work_units import unit_ids
    if not manifest.get('unit_plan') or unit not in unit_ids(manifest):
        return None
    return manifest, number


def member_blocks(pack, row):
    offset, length, _, digest, _ = row
    actual = hashlib.sha256()
    with pack.open('rb') as handle:
        handle.seek(offset)
        remaining = length
        while remaining:
            block = handle.read(min(65536, remaining))
            if not block:
                raise ValueError('Truncated generation plan member')
            remaining -= len(block)
            actual.update(block)
            yield block
    if actual.hexdigest() != digest:
        raise ValueError('Generation unit plan checksum mismatch')


class MemberReader(io.RawIOBase):
    def __init__(self, blocks):
        self.blocks = iter(blocks)
        self.pending = b''

    def readable(self):
        return True

    def readinto(self, buffer):
        if not self.pending:
            self.pending = next(self.blocks, b'')
        n = min(len(buffer), len(self.pending))
        buffer[:n] = self.pending[:n]
        self.pending = self.pending[n:]
        return n


def _located(root, unit_id):
    """Detached immutable identity; caller owns plan, never yield an open DB."""
    found = unit_manifest(root, unit_id)
    if not found:
        return None
    manifest, number = found
    with locator_db(root, manifest) as (db, pack):
        row = db.execute('SELECT offset,length,documents,sha256,phase FROM units WHERE number=?', (number,)).fetchone()
        if row is None:
            raise ValueError('Missing unit locator')
    index = root/'plan'/manifest['unit_plan']['index']
    stat = pack.stat()
    identity = dict(generation=manifest['generation'], number=number,
                    manifest=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
                    locator=list(row[:4]), index_name=manifest['unit_plan']['index'],
                    index=[index.stat().st_dev, index.stat().st_ino],
                    pack=[stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns])
    return manifest, number, row, pack, identity


def logical_documents(root, unit):
    """Capture a locator under plan ownership; decode immutable bytes outside."""
    from control_state import checked_run, ControlState
    root = checked_run(root)
    with dataset_lock(root/'plan'):
        if ControlState(root).get(unit):
            return
        located = _located(root, unit)
    if not located:
        return
    _, _, row, pack, _ = located
    with io.BufferedReader(MemberReader(member_blocks(pack, row))) as raw:
        with gzip.open(raw, 'rt', encoding='utf-8') as handle:
            for line in handle:
                yield json.loads(line)


def materializer_lock(root, unit, *, blocking=True):
    """Bounded permanent POSIX stripes; death, never elapsed time, permits resume."""
    from control_state import record_lock
    stripe = int.from_bytes(hashlib.sha256(unit.encode()).digest()[:2], 'big') % 256
    return record_lock(root, f'.materialize-{stripe:03d}.lock', blocking=blocking)


def _intent(controller, unit, identity):
    from control_state import ControlState
    from resource_admission import _atomic, AdmissionBlocked
    with controller.locked() as state:
        if ControlState(unit.root).get(unit.unit_id):
            raise AdmissionBlocked('unit_compacted', unit=unit.unit_id)
        item = state['units'][unit.unit_id]
        intent = item.get('materialization')
        if intent:
            if intent['identity'] != identity:
                raise ValueError('Materialization intent identity changed')
            return intent
        quantum = state['limits']['allocation_quantum']
        intent = dict(token=uuid.uuid4().hex, identity=identity, phase='reserved',
                      locator_reservation=dict(entries=4, logical_bytes=65536,
                                               allocated_bytes=65536+4*quantum))
        item['materialization'] = intent
        state['materialization_epoch'] = state.get('materialization_epoch', 0)+1
        # This charge is separate from mutable system census: another system
        # writer cannot reconcile away a locator writer's pending allowance.
        controller._check_reservations(state)
        _atomic(controller.path, state)
        return intent


def _intent_phase(controller, unit_id, token, phase):
    from resource_admission import _atomic
    with controller.locked() as state:
        intent = state['units'][unit_id]['materialization']
        if intent['token'] != token:
            raise ValueError('Materialization token changed')
        intent['phase'] = phase
        _atomic(controller.path, state)


def _validate_intent(controller, unit_id, intent):
    # Atomic admission replacement gives a complete read. Only the M holder may
    # change this token; Q3D refuses it under its own admission barrier. Avoid
    # waiting for global admission while holding broad plan ownership.
    state = json.loads(controller.path.read_text())
    current = state['units'].get(unit_id, {}).get('materialization')
    if current != intent:
        raise ValueError('Materialization reservation or token changed')


def _advance(root, unit_id, identity, intent, phase):
    from control_state import ControlState
    controller = Admission(root)
    with dataset_lock(root/'plan'):
        located = _located(root, unit_id)
        if not located or located[4] != identity:
            raise ValueError('Materialization locator changed')
        if ControlState(root).get(unit_id):
            raise ValueError('Compact authority superseded materialization')
        _validate_intent(controller, unit_id, intent)
        manifest, number, row, _, _ = located
        if row[4] == 'materialized':
            return
        if row[4] not in ('planned', 'materializing'):
            raise ValueError('Unexpected materialization phase')
        # Durable staging allowance was charged BEFORE acquiring plan. No
        # artifact stripe, admission, census or accounting transaction here.
        with locator_db(root, manifest) as (db, _):
            db.execute('UPDATE units SET phase=? WHERE number=?', (phase, number))
            db.commit()  # FULL SQLite commit is the visibility authority.


def _matches(path, row):
    if not path.is_file() or path.is_symlink() or path.stat().st_size != row[1]:
        return False
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(65536), b''):
            digest.update(block)
    return digest.hexdigest() == row[3]


def _finish_intent(controller, unit_id, intent):
    from resource_admission import _atomic
    with controller.locked() as state:
        item = state['units'].get(unit_id, {})
        current = item.get('materialization')
        if current is None:
            return
        if current['token'] != intent['token']:
            raise ValueError('Materialization token changed during settlement')
        del item['materialization']
        state['materialization_epoch'] = state.get('materialization_epoch', 0)+1
        _atomic(controller.path, state)


def materialize_unit(root, unit_id, checkpoint=lambda stage: None, *, blocking=True):
    """Durable intent -> private preparation -> durable install -> visibility.

    M excludes duplicate owners and permits crash takeover across hosts. The
    admission intent excludes Q3D even when no broad lock is held. Keep it until
    locator commit AND marker cleanup; never revoke capacity because of age.
    """
    from control_state import checked_run, checked_unit, ControlState
    from work_units import WorkUnit, write_json
    from resource_admission import AdmissionBlocked, mutation, _local
    from exact_hash_index import _publisher_local
    if getattr(_local, 'root', None) is not None or getattr(_publisher_local, 'held', set()):
        raise RuntimeError('Materialization must start outside artifact/dataset/plan ownership')
    root = checked_run(root)
    folder = checked_unit(root, unit_id)
    controller = Admission(root)
    with materializer_lock(root, unit_id, blocking=blocking):
        for name in ('plan.jsonl.gz', '.plan.jsonl.gz.tmp', '.q3c-planning.json'):
            if (folder/name).is_symlink():
                raise ValueError('Unsafe materialization entry')
        with dataset_lock(root/'plan'):
            if ControlState(root).get(unit_id):
                return None
            located = _located(root, unit_id)
            if not located:
                return WorkUnit(root, unit_id) if (folder/'plan.jsonl.gz').exists() else None
            if located[2][4] == 'materialized':
                if not (folder/'plan.jsonl.gz').is_file():
                    raise ValueError('Materialized unit missing plan and compact authority')
                pending = controller.read_state()['units'].get(unit_id, {}).get('materialization')
                if not pending and not (folder/'.q3c-planning.json').exists():
                    return WorkUnit(root, unit_id)
        manifest, number, row, pack, identity = located
        unit = WorkUnit(root, unit_id)
        final = folder/'plan.jsonl.gz'
        marker = folder/'.q3c-planning.json'
        if row[4] == 'materialized':
            if not _matches(final, row):
                raise ValueError('Materialized unit missing or corrupt plan')
            if marker.exists():
                with mutation(marker):
                    marker.unlink()
                    fsync_directory(folder)
            if controller.path.exists():
                pending = json.loads(controller.path.read_text())['units'].get(unit_id, {}).get('materialization')
                if pending:
                    _finish_intent(controller, unit_id, pending)
            return unit
        # No broad ownership across Q3B/Q3D reservation or accounting fsync.
        if controller.ensure_unit(unit, materializing=True)['state'] == 'retired':
            return None
        checkpoint('admission_reserved')
        try:
            intent = _intent(controller, unit, identity)
        except AdmissionBlocked as error:
            if error.detail['reason'] == 'unit_compacted':
                return None
            raise
        checkpoint('intent_persisted')
        _advance(root, unit_id, identity, intent, 'materializing')
        checkpoint('materialization_intent')
        temporary = folder/'.plan.jsonl.gz.tmp'
        if not _matches(final, row):
            # One conservative unit allowance batches nested marker/stream/fsync
            # operations. It never encloses a plan/dataset lock acquisition.
            with artifact(temporary, row[1]+4096, entries=4):
                mkdir(folder, parents=True, exist_ok=True)
                write_json(marker, dict(generation=manifest['generation'], token=intent['token']))
                with ChargedFile(temporary) as handle:
                    for block in member_blocks(pack, row):
                        handle.write(block)
                        checkpoint('streaming_plan')
                    handle.durable()
                checkpoint('temporary_fsynced')
        if not _matches(temporary if temporary.exists() else final, row):
            raise ValueError('Prepared materialization hash/size mismatch')
        _intent_phase(controller, unit_id, intent['token'], 'prepared')
        intent['phase'] = 'prepared'
        checkpoint('before_final_lock')
        # Revalidation is short. The durable token and M retain exclusive
        # installation rights after this lock is released for rename/fsync.
        with dataset_lock(root/'plan'):
            current = _located(root, unit_id)
            if not current or current[4] != identity or ControlState(root).get(unit_id):
                raise ValueError('Materialization identity superseded')
            _validate_intent(controller, unit_id, intent)
        checkpoint('before_plan_rename')
        if temporary.exists():
            rename(temporary, final)
        if not _matches(final, row):
            raise ValueError('Installed materialization hash/size mismatch')
        fsync_directory(folder)
        checkpoint('unit_plan_renamed')
        _advance(root, unit_id, identity, intent, 'materialized')
        checkpoint('locator_advanced')
        if marker.exists():
            with mutation(marker):
                marker.unlink()
                fsync_directory(folder)
        fsync_directory(root/'plan')
        checkpoint('before_intent_cleanup')
        _finish_intent(controller, unit_id, intent)
        checkpoint('reservation_released')
        return unit


def next_planned_unit(root, *, exclude=()):
    """One indexed lookup per generation, including bounded interrupted intents."""
    from control_state import checked_run
    root = checked_run(root)
    with dataset_lock(root/'plan'):
        for path in sorted((root/'plan').glob('generation-*.json')):
            manifest = json.loads(path.read_text())
            if not manifest.get('unit_plan'):
                continue
            with locator_db(root, manifest) as (db, _):
                # Separate equality probes use (phase,number), without sorting the
                # remaining generation or scanning millions of source objects.
                prefix = f"g{manifest['generation']:04d}-u"
                omitted = sorted(int(name[len(prefix):]) for name in exclude
                                 if name.startswith(prefix) and name[len(prefix):].isdigit())
                clause = ' AND number NOT IN ('+','.join('?' for _ in omitted)+')' if omitted else ''
                rows = [db.execute('SELECT number FROM units WHERE phase=?'+clause+
                                   ' ORDER BY number LIMIT 1', (phase, *omitted)).fetchone()
                        for phase in ('planned', 'materializing')]
                numbers = [r[0] for r in rows if r]
                if numbers:
                    return UnitIds(manifest['generation'], manifest['units']['count'])[min(numbers)]
    return None


def planning_snapshot(root):
    result = dict(logical_units=0, unmaterialized_units=0, unmaterialized_documents=0, materializing_units=0)
    from control_state import checked_run
    root = checked_run(root)
    with dataset_lock(root/'plan'):
        for path in sorted((root/'plan').glob('generation-*.json')):
            manifest = json.loads(path.read_text())
            if not manifest.get('unit_plan'):
                continue
            result['logical_units'] += manifest['units']['count']
            with locator_db(root, manifest) as (db, _):
                for phase, count, documents in db.execute('SELECT phase,count(*),sum(documents) FROM units GROUP BY phase'):
                    if phase in ('planned', 'materializing'):
                        result['unmaterialized_units'] += count
                        result['unmaterialized_documents'] += documents
                        if phase == 'materializing':
                            result['materializing_units'] += count
    return result


def materialization_ready(root, unit):
    from control_state import checked_run
    root = checked_run(root)
    with dataset_lock(root/'plan'):
        found = unit_manifest(root, unit)
        if not found:
            return True  # old eager generation visibility is manifest-based
        manifest, number = found
        with locator_db(root, manifest) as (db, _):
            row = db.execute('SELECT phase FROM units WHERE number=?', (number,)).fetchone()
            return bool(row and row[0] == 'materialized')
