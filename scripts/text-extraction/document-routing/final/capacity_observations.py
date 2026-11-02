"""Compact, reconstructable telemetry; never grants task or document authority.

Per-unit monotonic totals survive journal cleanup. Writers consume only resolved
journal copies or verified compaction inputs. Unit IDs include source generation.
No task payloads or individual recent events are retained here.
"""
import sqlite3
import uuid
from pathlib import Path
from contextlib import contextmanager

@contextmanager
def database(root):
    path = Path(root) / '.capacity-observations.sqlite3'
    if path.is_symlink():raise ValueError('Symlinked capacity telemetry database')
    db = sqlite3.connect(path, timeout=30)
    try:
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)')
            db.execute('INSERT OR IGNORE INTO metadata VALUES (?,?)', ('source_generation',uuid.uuid4().hex))
            db.execute('CREATE TABLE IF NOT EXISTS totals (unit TEXT, kind TEXT, created INTEGER, finals INTEGER, PRIMARY KEY(unit,kind))')
        yield db
    finally:
        db.close()

def record(root, unit, models):
    with database(root) as db, db:
        for kind, rows in models.items():
            created = len({r['key'] for r in rows['tasks']})
            finals = len({(r['key'],r.get('finished_epoch'),r.get('attempt')) for r in rows['results'] if r.get('final') is True})
            db.execute('INSERT INTO totals VALUES (?,?,?,?) ON CONFLICT(unit,kind) DO UPDATE SET created=max(created,excluded.created), finals=max(finals,excluded.finals)', (unit,kind,created,finals))

def snapshot(root):
    with database(root) as db, db:
        generation = db.execute("SELECT value FROM metadata WHERE key='source_generation'").fetchone()[0]
        totals = {k:dict(created=0,finals=0) for k in ('chandra','granite')}
        for k,c,f in db.execute('SELECT kind,sum(created),sum(finals) FROM totals GROUP BY kind'):
            totals[k] = dict(created=c,finals=f)
        return generation, totals
