"""Q3D historical authority: one unit summary, sparse exceptions, streamed sources.

All SQLite access shares a cross-host POSIX record lock, including recovery of a
hot rollback journal. A separate compactor lock excludes maintenance/retry, not
CPU work. Lock order: compactor -> dataset -> plan -> admission -> state.
"""
from __future__ import annotations

import fcntl
import gzip
import json
import os
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from posix_locks import acquire_exclusive

from resource_admission import fsync_directory

SCHEMA = 1
UNIT_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z')
BATCH = 256
BATCH_BYTES = 4 * 1024 * 1024
_mutexes = {}
_mutex_guard = threading.Lock()
_local = threading.local()


def checked_run(root):
    from warc_pipeline import protected_roots
    from warc_sources import ensure_outside
    if isinstance(root, str) and not root.strip():
        raise ValueError('Refusing an empty control path')
    root = Path(root).expanduser().resolve()
    if len(root.parts) < 3:
        raise ValueError('Refusing a root-like control path')
    ensure_outside(root, protected_roots())
    for name in ('control', 'units', 'scratch', 'plan', 'dataset'):
        if (root / name).is_symlink():
            raise ValueError(f'Symlinked managed parent: {root / name}')
    return root


def checked_unit(root, unit_id):
    root = checked_run(root)
    if not isinstance(unit_id, str) or not UNIT_NAME.fullmatch(unit_id):
        raise ValueError(f'Invalid work-unit locator: {unit_id!r}')
    path = root / 'units' / unit_id
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f'Symlinked work unit: {path}')
    return path


@contextmanager
def record_lock(root, name, *, blocking=True):
    root = checked_run(root)
    control = root / 'control'
    control.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = control / name
    if path.is_symlink():
        raise ValueError(f'Symlinked lock: {path}')
    with _mutex_guard:
        mutex = _mutexes.setdefault(path, threading.RLock())
    if not mutex.acquire(blocking=blocking):
        raise BlockingIOError('Record lock is busy')
    try:
        held = getattr(_local, 'held', set())
        if path in held:
            yield
            return
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            created = True
        except FileExistsError:
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
            created = False
        with os.fdopen(fd, 'a+b') as handle:
            if created:
                os.fsync(handle.fileno())
                fsync_directory(control)
            if blocking:
                acquire_exclusive(handle)
            else:
                fcntl.lockf(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _local.held = held | {path}
            try:
                yield
            finally:
                _local.held = held
                fcntl.lockf(handle, fcntl.LOCK_UN)

    finally:
        mutex.release()


def compactor_lock(root):
    return record_lock(root, '.compact.lock')


@contextmanager
def unit_read_lock(root):
    """Freeze legacy/compact authority without waiting for compaction staging.

    Q3D seals authority under plan -> admission -> state. Shared plan ownership
    prevents that seal; once sealed, readers use compact authority exclusively,
    so cleanup need not wait for them. Read contexts must not acquire admission
    or do any work. Plan ownership also permits legacy logical-plan fallback.
    """
    from exact_hash_index import dataset_lock
    # Plan ownership alone excludes the compaction seal and cleanup. Database
    # queries retain their brief state lock; unrelated unit reads share plan.
    with dataset_lock(checked_run(root) / 'plan', shared=True):
        yield


class ControlState:
    def __init__(self, root):
        self.root = checked_run(root)
        self.path = self.root / 'control/state.sqlite'

    @contextmanager
    def connection(self, *, create=False):
        if not create and not self.path.exists():
            yield None
            return
        with record_lock(self.root, '.state.lock'):
            if any(Path(str(self.path) + suffix).is_symlink()
                   for suffix in ('', '-journal', '-wal', '-shm')):
                raise ValueError('Symlinked compact database')
            # Read queries use a writable connection for rollback-journal recovery,
            # but never initialize/migrate absent historical state as a side effect.
            db = sqlite3.connect(self.path, timeout=60)
            try:
                db.execute('PRAGMA cache_size=-8192')
                db.execute('PRAGMA mmap_size=0')
                db.execute('PRAGMA temp_store=FILE')
                db.execute('PRAGMA synchronous=FULL')
                version = db.execute('PRAGMA user_version').fetchone()[0]
                if version not in (0, SCHEMA):
                    raise ValueError(f'Unsupported compact-state schema {version}')
                if version == 0:
                    if db.execute("SELECT count(*) FROM sqlite_master WHERE type='table'").fetchone()[0]:
                        raise ValueError('Unversioned compact database')
                    if not create:
                        # Interrupted first initialization has no authority.
                        # Readers keep using legacy history; the next writer
                        # can initialize the empty database transactionally.
                        yield None
                        return
                    db.execute('PRAGMA journal_mode=DELETE')
                    db.executescript('''
                        BEGIN IMMEDIATE;
                        CREATE TABLE units(unit TEXT PRIMARY KEY, generation INTEGER,
                          summary TEXT NOT NULL, authoritative INTEGER NOT NULL DEFAULT 0,
                          cleanup_pending INTEGER NOT NULL DEFAULT 0, updated REAL NOT NULL,
                          error TEXT, kind TEXT NOT NULL DEFAULT 'original') WITHOUT ROWID;
                        CREATE INDEX pending_cleanup ON units(cleanup_pending,unit);
                        CREATE TABLE exceptions(unit TEXT, doc TEXT, entry TEXT NOT NULL,
                          plan TEXT NOT NULL, retry_unit TEXT,
                          PRIMARY KEY(unit,doc)) WITHOUT ROWID;
                        CREATE INDEX retry_targets ON exceptions(retry_unit);
                        CREATE TABLE sources(unit TEXT, doc TEXT, ordinal INTEGER, value TEXT NOT NULL,
                          PRIMARY KEY(unit,doc,ordinal)) WITHOUT ROWID;
                        CREATE TABLE attempts(unit TEXT, doc TEXT, kind TEXT, key TEXT,
                          attempt INTEGER NOT NULL, PRIMARY KEY(unit,doc,kind,key)) WITHOUT ROWID;
                        CREATE TABLE backlog(unit TEXT PRIMARY KEY, phase TEXT NOT NULL,
                          error TEXT, updated REAL NOT NULL) WITHOUT ROWID;
                        CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL) WITHOUT ROWID;
                        PRAGMA user_version=1;
                        COMMIT;
                    ''')
                    db.commit()
                    fsync_directory(self.path.parent)
                if db.execute('PRAGMA journal_mode').fetchone()[0].lower() != 'delete':
                    raise ValueError('Compact database requires rollback journal mode DELETE')
                yield db
            finally:
                db.close()

    def reclaim_rows(self, unit, *, staged=False, doc=None):
        """Bounded sparse reclamation; never remove a current exception's sources
        or its latest model-attempt owner, including owners in compact retry units.
        """
        checked_unit(self.root, unit)
        with self.connection() as db:
            if db is None:
                return
            if staged and db.execute('SELECT 1 FROM units WHERE unit=? AND authoritative=1',(unit,)).fetchone():
                raise ValueError('Cannot reclaim authoritative rows as staging')
        for table in ('sources','attempts','exceptions') if staged else ('sources','attempts'):
            if table == 'sources':
                keys = ('doc','ordinal'); size = 'length(value)'
                authority = 'NOT EXISTS (SELECT 1 FROM exceptions e WHERE e.unit=t.unit AND e.doc=t.doc)'
            elif table == 'attempts':
                keys = ('doc','kind','key'); size = '128'
                authority = "NOT EXISTS (SELECT 1 FROM exceptions e WHERE e.doc=t.doc AND coalesce(json_extract(e.entry,'$.model_attempt_unit'),e.unit)=t.unit)"
            else:
                keys = ('doc',);size = 'length(entry)+length(plan)';authority = '1'
            where = 't.unit=?'; params = [unit]
            if doc is not None:
                where += ' AND t.doc=?';params.append(doc)
            if not staged:
                where += ' AND '+authority
            while True:
                with self.connection() as db:
                    rows = db.execute('SELECT '+','.join(keys)+','+size+' FROM '+table+' t WHERE '+where+' LIMIT ?',(*params,BATCH)).fetchall()
                    if not rows:
                        break
                    batch = [];total = 0
                    for row in rows:
                        batch.append((unit,*row[:-1]));total += row[-1]
                        if total >= BATCH_BYTES:
                            break
                    with db:
                        db.executemany('DELETE FROM '+table+' WHERE unit=? AND '+' AND '.join(key+'=?' for key in keys),batch)

    def get(self, unit):
        checked_unit(self.root, unit)
        with self.connection() as db:
            row = db.execute('SELECT summary,cleanup_pending,error,kind FROM units WHERE unit=? AND authoritative=1', (unit,)).fetchone() if db else None
        if row is None:
            return None
        return {**json.loads(row[0]), 'cleanup_pending': bool(row[1]), 'compaction_error': row[2], 'kind': row[3]}

    def reserve(self, unit, limit, *, create_ticket=True):
        """Called under admission ownership, before creating any new active work."""
        from resource_admission import AdmissionBlocked
        checked_unit(self.root, unit)
        with self.connection(create=True) as db:
            if db.execute('SELECT 1 FROM units WHERE unit=? AND authoritative=1', (unit,)).fetchone():
                raise AdmissionBlocked('unit_compacted', unit=unit)
            if db.execute('SELECT 1 FROM backlog WHERE unit=?', (unit,)).fetchone():
                return
            # One streaming import of pre-Q3D terminal control state. Keep older
            # roots readable; admission is conservative until maintenance catches up.
            if not db.execute("SELECT 1 FROM metadata WHERE key='legacy_census'").fetchone():
                units = self.root / 'units'
                if units.exists():
                    with os.scandir(units) as entries:
                        for entry in entries:
                            if entry.is_dir(follow_symlinks=False) and (Path(entry.path) / 'commit.json').is_file():
                                checked_unit(self.root, entry.name)
                                if not db.execute('SELECT 1 FROM units WHERE unit=? AND authoritative=1', (entry.name,)).fetchone():
                                    db.execute('INSERT OR IGNORE INTO backlog VALUES (?,?,NULL,?)', (entry.name, 'terminal', time.time()))
                                    if db.total_changes % BATCH == 0:
                                        db.commit()
                db.execute("INSERT INTO metadata VALUES ('legacy_census','done')")
                db.commit()
            # A death between ticket commit and admission commit leaves no active
            # work. Reclaim such bounded open intents before accepting another unit.
            ledger = self.root / 'admission.json'
            owned = json.loads(ledger.read_text()).get('units', {}) if ledger.exists() else {}
            for (candidate,) in db.execute("SELECT unit FROM backlog WHERE phase='open'").fetchall():
                checked_unit(self.root, candidate)
                if candidate not in owned and not (self.root/'scratch'/candidate).exists() and not (self.root/'units'/candidate/'commit.json').exists():
                    db.execute('DELETE FROM backlog WHERE unit=?', (candidate,))
            db.commit()
            count = db.execute('SELECT count(*) FROM backlog').fetchone()[0]
            if count >= limit:
                raise AdmissionBlocked('control_state_high_water', backlog=count, limit=limit)
            if create_ticket:
                db.execute('INSERT INTO backlog VALUES (?,?,NULL,?)', (unit, 'open', time.time()))
                db.commit()

    def mark_terminal(self, unit):
        with self.connection(create=True) as db:
            db.execute('INSERT INTO backlog VALUES (?,?,NULL,?) ON CONFLICT(unit) DO UPDATE SET phase=excluded.phase,updated=excluded.updated', (unit, 'terminal', time.time()))
            db.commit()

    def note_error(self, unit, error):
        checked_unit(self.root, unit)
        with self.connection(create=True) as db:
            db.execute('INSERT INTO backlog VALUES (?,?,?,?) ON CONFLICT(unit) DO UPDATE SET error=excluded.error,updated=excluded.updated', (unit, 'terminal', str(error)[:2000], time.time()))
            db.execute('UPDATE units SET error=? WHERE unit=?', (str(error)[:2000], unit))
            db.commit()

    def snapshot(self):
        # Retry overlays may still use physical journals/ready markers.
        with unit_read_lock(self.root):
            return self._snapshot()

    def _snapshot(self):
        with self.connection() as db:
            if db is None:
                return dict(compacted_units=0, original_units=0,
                            committed_original_units=0, cleanup_pending=0,
                            sparse_exceptions=0, backlog=0, db_bytes=0,
                            terminal_uncompacted=0, skipped_units=0,
                            last_progress=None, documents={})
            totals = {state: count for state, count in db.execute("SELECT j.key,SUM(j.value) FROM units u,json_each(u.summary,'$.states') j WHERE authoritative=1 AND kind='original' GROUP BY j.key")}
            result = dict(compacted_units=db.execute('SELECT count(*) FROM units WHERE authoritative=1').fetchone()[0],
                        original_units=db.execute("SELECT count(*) FROM units WHERE authoritative=1 AND kind='original'").fetchone()[0],
                        cleanup_pending=db.execute('SELECT count(*) FROM units WHERE cleanup_pending=1 AND authoritative=1').fetchone()[0],
                        sparse_exceptions=db.execute('SELECT count(*) FROM exceptions e JOIN units u ON e.unit=u.unit WHERE authoritative=1').fetchone()[0],
                        backlog=db.execute('SELECT count(*) FROM backlog').fetchone()[0],
                        terminal_uncompacted=db.execute("SELECT count(*) FROM backlog b LEFT JOIN units u ON b.unit=u.unit WHERE b.phase='terminal' AND coalesce(u.authoritative,0)=0").fetchone()[0],
                        skipped_units=db.execute('SELECT count(*) FROM backlog WHERE error IS NOT NULL').fetchone()[0],
                        last_progress=db.execute('SELECT max(updated) FROM units WHERE authoritative=1').fetchone()[0],
                        db_bytes=self.path.stat().st_size, documents=totals)
            reopened = set()
            for unit, doc in self.exception_keys(only_retries=True):
                exception = self.exception(unit, doc)
                if exception and exception['retry_unit'] and retry_ready(self.root, exception['retry_unit']):
                    current = HistoricalUnitState(self.root, exception['retry_unit']).state(doc)['state']
                    previous = exception['entry']['state']
                    totals[previous] -= 1
                    totals[current] = totals.get(current, 0) + 1
                    if not HistoricalUnitState(self.root, exception['retry_unit']).committed():
                        reopened.add(unit)
            result['documents'] = {state: count for state, count in totals.items() if count}
            result['committed_original_units'] = result['original_units'] - len(reopened)
            return result

    def exception(self, unit, doc):
        with self.connection() as db:
            row = db.execute('SELECT entry,plan,retry_unit FROM exceptions WHERE unit=? AND doc=?', (unit, doc)).fetchone() if db else None
        return dict(entry=json.loads(row[0]), plan=json.loads(row[1]), retry_unit=row[2]) if row else None

    def exception_keys(self, units=None, *, only_retries=False):
        # Keyset pagination closes each brief lock before callers retry/mutate.
        last = ('', '')
        while True:
            with self.connection() as db:
                condition = ' AND e.retry_unit IS NOT NULL' if only_retries else ''
                params = list(last)
                if units is not None:
                    if not units:
                        return
                    condition += ' AND e.unit IN (' + ','.join('?' for _ in units) + ')'
                    params.extend(sorted(units))
                rows = db.execute('SELECT e.unit,e.doc FROM exceptions e JOIN units u ON e.unit=u.unit WHERE u.authoritative=1 AND (e.unit,e.doc)>(?,?)' + condition + ' ORDER BY e.unit,e.doc LIMIT ?', (*params, BATCH)).fetchall() if db else []
            if not rows:
                return
            for unit, doc in rows:
                last = (unit, doc)
                if units is None or unit in units:
                    yield unit, doc

    def sources(self, unit, doc):
        ordinal = -1
        while True:
            with self.connection() as db:
                rows = db.execute('SELECT ordinal,value FROM sources WHERE unit=? AND doc=? AND ordinal>? ORDER BY ordinal LIMIT ?', (unit, doc, ordinal, BATCH)).fetchall() if db else []
            if not rows:
                return
            for ordinal, value in rows:
                yield json.loads(value)


class HistoricalUnitState:
    """The sole legacy/compact resolver. Successful documents use a unit default.

    PDF membership is still supplied by Q3C's exact first-owner index; this
    resolver does not claim that arbitrary unknown hashes belong to a unit.
    """
    def __init__(self, root, unit):
        self.store = ControlState(root)
        self.unit = unit
        self.compact = self.store.get(unit)

    @contextmanager
    def read(self):
        """Brief legacy/compact read ownership; never enclose work or inference.

        Enumeration and this resolver's construction are advisory. Refresh after
        acquiring ownership, then copy physical values before releasing it.
        The existing plan/state locks exclude authority commit. Cleanup can
        proceed after authority is visible; compact readers need no unit files.
        """
        with unit_read_lock(self.store.root):
            self.compact = self.store.get(self.unit)
            yield self

    def commit(self):
        """Logical commit receipt, valid even after legacy files are reclaimed.

        Segment locators are deliberately absent: historical units have already
        published. Callers needing active segment files must hold read ownership.
        """
        with self.read():
            if self.compact:
                return {key: self.compact[key] for key in
                        ('unit', 'documents', 'states', 'committed_epoch')}
            path = self.store.root / 'units' / self.unit / 'commit.json'
            return json.loads(path.read_text()) if path.is_file() else None

    def refill_snapshot(self):
        """Copy one bounded unit's logical scheduling values under ownership."""
        from work_units import WorkUnit, read_jsonl
        with self.read():
            if self.compact:
                return dict(compacted=True, committed=self.committed(), states={},
                            workable=[], models={}, unpublished_segments=0)
            unit = WorkUnit(self.store.root, self.unit)
            states = unit.states()
            commit = self.commit()
            models = {kind: dict(
                tasks=list(read_jsonl(unit.folder / f'models/{kind}.tasks.jsonl')),
                results=list(read_jsonl(unit.folder / f'models/{kind}.results.jsonl')))
                for kind in ('chandra', 'granite')}
            unpublished = sum(
                any(segment.get(key) and (unit.folder / 'segments' / segment[key]).exists()
                    for key in ('documents_file', 'provenance_file', 'tar_file'))
                for segment in commit['segments']) if commit else 0
            return dict(compacted=False, committed=commit is not None, states=states,
                        workable=unit.workable(), models=models,
                        unpublished_segments=unpublished)

    def summary(self):
        if self.compact:
            counts = dict(self.compact['states'])
            for _, doc in self.store.exception_keys({self.unit}):
                exception = self.store.exception(self.unit, doc)
                if exception and exception['retry_unit']:
                    original = exception['entry']['state']
                    current = self.state(doc)['state']
                    counts[original] -= 1
                    counts[current] = counts.get(current, 0) + 1
            return {key: value for key, value in counts.items() if value}
        from work_units import WorkUnit
        return WorkUnit(self.store.root, self.unit)._legacy_summary()

    def state(self, doc):
        if self.compact:
            exception = self.store.exception(self.unit, doc)
            if exception:
                if exception['retry_unit'] and retry_ready(self.store.root, exception['retry_unit']):
                    return HistoricalUnitState(self.store.root, exception['retry_unit']).state(doc)
                return exception['entry']
            return {'state': self.compact['default_state'], 'failures': 0}
        from work_units import WorkUnit
        return WorkUnit(self.store.root, self.unit)._legacy_states().get(doc, {'state': 'pending'})

    def committed(self):
        if self.compact:
            for _, doc in self.store.exception_keys({self.unit}):
                exception = self.store.exception(self.unit, doc)
                if exception and exception['retry_unit'] and retry_ready(self.store.root, exception['retry_unit']) and not HistoricalUnitState(self.store.root, exception['retry_unit']).committed():
                    return False
            return True
        return (self.store.root / 'units' / self.unit / 'commit.json').is_file()


def plan_source_records(path):
    """Yield (plan ordinal, one source) without loading a document's source array.

    Supports arbitrary object-key order in historical JSONL plans. The ordinal
    joins the bounded membership pass; a giant sources array is never a blob.
    """
    def characters(handle):
        while block := handle.read(65536):
            yield from block

    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        chars = iter(characters(handle))
        def nonspace(required=True):
            for c in chars:
                if not c.isspace():
                    return c
            if required:
                raise ValueError('Truncated plan')
            return None
        def value(first, retain):
            data = []
            quoted = escaped = False
            depth = 0
            c = first
            while True:
                if not quoted and not depth and c in ',]}':
                    return (json.loads(''.join(data)) if retain else None), c
                if retain:
                    data.append(c)
                if quoted:
                    if c == '"' and not escaped:
                        quoted = False
                    escaped = c == '\\' and not escaped
                elif c == '"':
                    quoted = True
                elif c in '[{':
                    depth += 1
                elif c in ']}':
                    depth -= 1
                    if depth < 0:
                        raise ValueError('Invalid plan nesting')
                c = next(chars, None)
                if c is None:
                    raise ValueError('Truncated plan value')
        ordinal = 0
        while (c := nonspace(False)) is not None:
            if c != '{':
                raise ValueError('Expected plan object')
            c = nonspace()
            while c != '}':
                if c != '"':
                    raise ValueError('Invalid plan key')
                key_chars = ['"']; escaped = False
                for c in chars:
                    key_chars.append(c)
                    if c == '"' and not escaped:
                        break
                    escaped = c == '\\' and not escaped
                else:
                    raise ValueError('Truncated plan key')
                key = json.loads(''.join(key_chars))
                if nonspace() != ':':
                    raise ValueError('Invalid plan delimiter')
                c = nonspace()
                if key == 'sources':
                    if c != '[':
                        raise ValueError('Expected source array')
                    c = nonspace()
                    while c != ']':
                        source, delimiter = value(c, True)
                        if not isinstance(source, dict):
                            raise ValueError('Invalid source occurrence')
                        yield ordinal, source
                        if delimiter == ']':
                            break
                        if delimiter != ',':
                            raise ValueError('Invalid source delimiter')
                        c = nonspace()
                        if c == ']':
                            raise ValueError('Trailing source comma')
                    c = nonspace()
                else:
                    _, c = value(c, False)
                if c == ',':
                    c = nonspace()
                    if c == '}':
                        raise ValueError('Trailing plan comma')
                elif c != '}':
                    raise ValueError('Invalid plan object delimiter')
            ordinal += 1


def retry_ready(root, unit):
    if ControlState(root).get(unit):
        return True
    marker = checked_unit(root, unit) / '.q3d-retry.json'
    return marker.exists() and json.loads(marker.read_text()).get('ready', False)
