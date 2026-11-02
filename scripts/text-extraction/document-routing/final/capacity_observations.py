"""Advisory cumulative LOGICAL-task counters, never task/claim authority.

Inputs are authority-resolved journal copies (or verified compaction inputs).
Terminalization means EVER final=True for an existing logical task, not the
current-result gauge and not terminal attempt throughput. Production's current
result remains unit_runner._model_results (last journal row per key).

Schema 2 retains a compact key/terminal bit so reopen, partial copies, compact
retry units and cleanup cannot manufacture a second logical completion. Snapshot
created/finals aliases are retained for the existing controller wire protocol.
"""
import hashlib
import json
import sqlite3
import uuid
from pathlib import Path
from contextlib import contextmanager

SCHEMA_VERSION = 2
COUNTER_SEMANTICS_VERSION = 'logical-ever-terminal-v2'
KINDS = ('chandra', 'granite')


class IncompatibleTelemetry(ValueError):
    pass


def counter_error(row):
    """Validate cumulative logical counters, not per-window delta ordering."""
    if not row.get('counter_valid', True):
        return '; '.join(row.get('counter_diagnostics', [])) or 'invalid_logical_counter'
    values = [row.get('created'), row.get('finals')]
    if any(type(value) is not int or value < 0 for value in values):
        return 'logical_counters_must_be_nonnegative_integers'
    if values[1] > values[0]:
        return 'logical_finals_exceed_created'
    return None


@contextmanager
def database(root):
    path = Path(root) / '.capacity-observations.sqlite3'
    if path.is_symlink():
        raise ValueError('Symlinked capacity telemetry database')
    db = sqlite3.connect(path, timeout=30)
    try:
        # Serialize schema discovery as well as migration, including first open.
        with db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)')
            metadata = dict(db.execute('SELECT key,value FROM metadata'))
            version = metadata.get('schema_version')
            if version not in (None, str(SCHEMA_VERSION)):
                raise IncompatibleTelemetry('unsupported_capacity_schema:' + str(version))
            if version is not None and metadata.get('counter_semantics_version') != COUNTER_SEMANTICS_VERSION:
                raise IncompatibleTelemetry('incompatible_counter_semantics')
            db.execute('CREATE TABLE IF NOT EXISTS logical_tasks (origin TEXT, kind TEXT, task_key TEXT, terminal_logical INTEGER NOT NULL CHECK(terminal_logical IN (0,1)), PRIMARY KEY(origin,kind,task_key))')
            db.execute('CREATE TABLE IF NOT EXISTS sources (unit TEXT PRIMARY KEY, origin TEXT, plan_hash TEXT, diagnostic TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS rebuild_units (unit TEXT PRIMARY KEY)')
            if version is None:
                legacy = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='totals'").fetchone()
                if legacy:
                    # Attempt-counted totals cannot be converted without keys.
                    db.execute('INSERT OR IGNORE INTO rebuild_units SELECT DISTINCT unit FROM totals')
                    db.execute('DROP TABLE totals')
                db.executemany('INSERT OR REPLACE INTO metadata VALUES (?,?)', [
                    ('schema_version', str(SCHEMA_VERSION)),
                    ('counter_semantics_version', COUNTER_SEMANTICS_VERSION),
                    ('source_generation', uuid.uuid4().hex)])
        yield db
    finally:
        db.close()


def _origin(root, unit, db):
    """Use production compact-retry ancestry; never create a new task owner."""
    seen = set()
    while unit not in seen:
        if Path(unit).name != unit or unit in ('.', '..'):
            raise ValueError('invalid_retry_ancestry')
        seen.add(unit)
        marker = Path(root) / 'units' / unit / '.q3d-retry.json'
        if marker.exists():
            unit = json.loads(marker.read_text())['unit']
            continue
        stored = db.execute('SELECT origin FROM sources WHERE unit=?', (unit,)).fetchone()
        if stored and stored[0] != unit:
            unit = stored[0]
            continue
        return unit
    raise ValueError('cyclic_retry_ancestry')


def record(root, unit, models):
    """Union logical keys/ever-terminal bits; no latest-result resolver here."""
    try:
        with database(root) as db, db:
            db.execute('BEGIN IMMEDIATE')
            try:
                origin = _origin(root, unit, db)
            except (ValueError, KeyError) as error:
                db.execute('INSERT OR REPLACE INTO sources VALUES (?,?,?,?)',
                           (unit, unit, None, str(error)))
                return
            plan = Path(root) / 'units' / unit / 'plan.jsonl.gz'
            fingerprint = hashlib.sha256(plan.read_bytes()).hexdigest() if plan.exists() else None
            old = db.execute('SELECT origin,plan_hash,diagnostic FROM sources WHERE unit=?', (unit,)).fetchone()
            if old and (old[:2] != (origin, fingerprint) or old[2] == 'source_plan_identity_changed'):
                db.execute("UPDATE sources SET diagnostic='source_plan_identity_changed' WHERE unit=?", (unit,))
                return  # Incompatible plan namespaces are never merged.
            diagnostics = []
            for kind, rows in models.items():
                if kind not in KINDS:
                    diagnostics.append('unknown_model_family:' + str(kind))
                    continue
                tasks = {}
                for task in rows['tasks']:
                    key = task['key']
                    if key in tasks and tasks[key].get('doc') != task.get('doc'):
                        diagnostics.append('task_owner_mismatch:' + kind + ':' + key)
                    tasks[key] = task
                # Historical final events are monotonic facts even when the
                # production last-row resolver now says nonfinal after reopen.
                terminal = set()
                for result in rows['results']:
                    if result.get('final') is not True:
                        continue
                    key = result['key']
                    if key not in tasks or result.get('doc') != tasks[key].get('doc'):
                        diagnostics.append('terminal_without_matching_created_task:' + kind + ':' + key)
                        continue
                    terminal.add(key)
                db.executemany('INSERT INTO logical_tasks VALUES (?,?,?,?) ON CONFLICT(origin,kind,task_key) DO UPDATE SET terminal_logical=max(terminal_logical,excluded.terminal_logical)',
                               [(origin, kind, key, int(key in terminal)) for key in tasks])
            db.execute('INSERT OR REPLACE INTO sources VALUES (?,?,?,?)',
                       (unit, origin, fingerprint, '; '.join(diagnostics) or None))
            if not diagnostics:
                db.execute('DELETE FROM rebuild_units WHERE unit=?', (unit,))
    except IncompatibleTelemetry:
        # Unsupported telemetry cannot block document processing/compaction.
        return


def snapshot(root):
    def empty(diagnostic):
        return {kind: dict(created=0, finals=0, counter_valid=False,
                           counter_diagnostics=[diagnostic],
                           counter_semantics_version=COUNTER_SEMANTICS_VERSION) for kind in KINDS}
    try:
        with database(root) as db, db:
            db.execute('BEGIN')
            generation = db.execute("SELECT value FROM metadata WHERE key='source_generation'").fetchone()[0]
            diagnostics = [unit + ':' + reason for unit, reason in db.execute('SELECT unit,diagnostic FROM sources WHERE diagnostic IS NOT NULL')]
            pending = [row[0] for row in db.execute('SELECT unit FROM rebuild_units ORDER BY unit')]
            if pending:
                diagnostics.append('legacy_logical_rebuild_required:' + ','.join(pending))
            totals = {kind: dict(created=0, finals=0, counter_valid=not diagnostics,
                                counter_diagnostics=list(diagnostics),
                                counter_semantics_version=COUNTER_SEMANTICS_VERSION) for kind in KINDS}
            for kind, created, finals in db.execute('SELECT kind,count(*),sum(terminal_logical) FROM logical_tasks GROUP BY kind'):
                if kind not in totals:
                    for row in totals.values():
                        row['counter_valid'] = False
                        row['counter_diagnostics'].append('unknown_stored_model_family')
                    continue
                row = totals[kind]
                row.update(created=created, finals=finals)
                error = counter_error(dict(created=created, finals=finals))
                if error:
                    row['counter_valid'] = False
                    row['counter_diagnostics'].append(error)
            return generation, totals
    except IncompatibleTelemetry as error:
        return 'incompatible-capacity-schema', empty(str(error))
