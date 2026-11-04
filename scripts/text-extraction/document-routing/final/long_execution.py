"""Durable advisory long-route locators; the unit journal/claim remains authority."""
import json
from pathlib import Path
import sqlite3
from capacity_observations import database


def record_route(unit,doc,detail):
    with database(unit.root) as db,db:
        db.execute('CREATE TABLE IF NOT EXISTS long_routes (unit TEXT,doc TEXT,detail TEXT,PRIMARY KEY(unit,doc))')
        db.execute('INSERT OR REPLACE INTO long_routes VALUES (?,?,?)',(unit.unit_id,doc,json.dumps(detail)))


def remove_route(unit,doc):
    with database(unit.root) as db,db:
        db.execute('CREATE TABLE IF NOT EXISTS long_routes (unit TEXT,doc TEXT,detail TEXT,PRIMARY KEY(unit,doc))')
        db.execute('DELETE FROM long_routes WHERE unit=? AND doc=?',(unit.unit_id,doc))


def candidates(root):
    path=Path(root)/'.capacity-observations.sqlite3';db=None
    if not path.exists():return []
    try:
        db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=.05)
        return [dict(json.loads(detail),root=str(root),unit=unit,document_id=doc) for unit,doc,detail in db.execute('SELECT unit,doc,detail FROM long_routes ORDER BY unit,doc LIMIT 256')]
    except (sqlite3.Error,OSError,ValueError):return []
    finally:
        if db is not None:db.close()


def record_execution_start(root, unit, doc, worker_generation):
    """Durable launch audit at actual worker Docling initialization, not submit.

    This does not authorize claims or finalize a document. Allocation retries
    remain capped independently; launcher failures cannot fabricate extraction.
    """
    import os,time
    with database(root) as db,db:
        db.execute('CREATE TABLE IF NOT EXISTS long_execution_starts (unit TEXT,doc TEXT,worker_generation TEXT,detail TEXT NOT NULL,PRIMARY KEY(unit,doc,worker_generation))')
        detail=dict(timestamp=time.time(),job_id=os.environ.get('SLURM_JOB_ID'),
            lane_identity=os.environ.get('OCR_LANE_ID'),lane_generation=os.environ.get('OCR_LANE_GENERATION'),
            worker_generation=worker_generation,worker_pid=os.getpid(),stage='docling_initializing')
        db.execute('INSERT OR IGNORE INTO long_execution_starts VALUES (?,?,?,?)',(unit,doc,worker_generation,json.dumps(detail)))


def execution_starts(root, unit, doc):
    with database(root) as db,db:
        db.execute('CREATE TABLE IF NOT EXISTS long_execution_starts (unit TEXT,doc TEXT,worker_generation TEXT,detail TEXT NOT NULL,PRIMARY KEY(unit,doc,worker_generation))')
        return [json.loads(row[0]) for row in db.execute('SELECT detail FROM long_execution_starts WHERE unit=? AND doc=? ORDER BY worker_generation',(unit,doc))]
