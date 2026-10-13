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

from exact_hash_index import dataset_lock
from resource_admission import Admission, ChargedFile, artifact, fsync_directory, mkdir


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


def logical_documents(root, unit):
    """Read one logical unit for inspection without admitting/materializing it."""
    from control_state import checked_run, ControlState
    root = checked_run(root)
    if ControlState(root).get(unit):
        return  # Preserve Q3D's sparse history API; never resurrect successes.
    with dataset_lock(root/'plan'):
        found = unit_manifest(root, unit)
        if not found:
            return
        manifest, number = found
        with locator_db(root, manifest) as (db, pack):
            row = db.execute('SELECT offset,length,documents,sha256,phase FROM units WHERE number=?', (number,)).fetchone()
            if not row:
                raise ValueError('Missing unit locator')
            with io.BufferedReader(MemberReader(member_blocks(pack, row))) as raw:
                with gzip.open(raw, 'rt', encoding='utf-8') as handle:
                    for line in handle:
                        yield json.loads(line)


def materialize_unit(root, unit_id, checkpoint=lambda stage: None):
    """Reserve Q3B/Q3D capacity before creating any unit directory or file."""
    from control_state import checked_run, checked_unit, ControlState
    from work_units import WorkUnit, write_json
    root = checked_run(root)
    folder = checked_unit(root, unit_id)
    for name in ('plan.jsonl.gz', '.plan.jsonl.gz.tmp', '.q3c-planning.json'):
        if (folder/name).is_symlink():
            raise ValueError('Unsafe materialization entry')
    with dataset_lock(root/'plan'):
        found = unit_manifest(root, unit_id)
        if not found:
            return WorkUnit(root, unit_id) if (folder/'plan.jsonl.gz').exists() else None
        if ControlState(root).get(unit_id):
            return None
        manifest, number = found
        with locator_db(root, manifest) as (db, pack):
            row = db.execute('SELECT offset,length,documents,sha256,phase FROM units WHERE number=?', (number,)).fetchone()
            if row is None:
                raise ValueError('Missing unit locator')
            unit = WorkUnit(root, unit_id)
            final = folder/'plan.jsonl.gz'
            if row[4] == 'materialized':
                if not final.is_file():
                    raise ValueError('Materialized unit missing plan and compact authority')
                marker = folder/'.q3c-planning.json'
                if marker.exists():
                    marker.unlink()
                    fsync_directory(folder)
                return unit
            Admission(root).ensure_unit(unit, materializing=True)
            checkpoint('admission_reserved')
            with artifact(root/'plan'/manifest['unit_plan']['index'], 65536):
                db.execute("UPDATE units SET phase='materializing' WHERE number=?", (number,))
                db.commit()
            checkpoint('materialization_intent')
            mkdir(folder, parents=True, exist_ok=True)
            write_json(folder/'.q3c-planning.json', {'generation': manifest['generation']})
            temporary = folder/'.plan.jsonl.gz.tmp'
            with ChargedFile(temporary) as handle:
                for block in member_blocks(pack, row):
                    handle.write(block)
                handle.durable()
            os.replace(temporary, final)
            fsync_directory(folder)
            checkpoint('unit_plan_renamed')
            with artifact(root/'plan'/manifest['unit_plan']['index'], 65536):
                db.execute("UPDATE units SET phase='materialized' WHERE number=?", (number,))
                db.commit()
            checkpoint('locator_advanced')
            (folder/'.q3c-planning.json').unlink()
            fsync_directory(folder)
            return unit


def next_planned_unit(root):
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
                rows = [db.execute('SELECT number FROM units WHERE phase=? ORDER BY number LIMIT 1', (phase,)).fetchone()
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
