"""Deterministic work units, compact journals, leases and generation planning.

State layout below one S1 root (never inside archive storage)::

    discovery/<label>/<shard>.jsonl     append-only candidate shards
    plan/generation-NNNN.json           generation manifest (numbered range, counts)
    plan/generation-NNNN.ids            sorted document IDs first planned here
    plan/generation-NNNN.plans.gz       packed future unit membership + sources
    plan/generation-NNNN.locators.sqlite byte offsets + durable admission intents
    units/<unit>/plan.jsonl.gz          admitted unit membership + sources
    units/<unit>/journal.jsonl          append-only per-document states
    units/<unit>/lease.json             single-owner lease while a stage runs
    units/<unit>/models/*.jsonl         batched model tasks and results
    units/<unit>/segments/*             verified Parquet/TAR output segments
    units/<unit>/commit.json            written once every document is terminal
    scratch/<unit>/<document>/          temporary run folders (deleted on commit)

Only one process owns a unit at a time (lease), so the journal has a single
appender and needs no shared locking.
"""

from __future__ import annotations

import gzip
import hashlib
import struct
import io
import json
import os
import socket
import threading
import time
from resource_admission import artifact, artifact_limit, ResourcePaused, fsync_directory, mkdir, mutation
from pathlib import Path
from typing import Any, Iterable, Iterator

PLAN_SCHEMA = "s1-work-unit-plan-1.0"
TERMINAL_STATES = {"complete", "duplicate", "invalid_input", "extraction_failure", "validation_failure", "execution_exhausted"}
RETRYABLE_STATES = {"transient_failure", "resource_failure"}
STATES = TERMINAL_STATES | RETRYABLE_STATES | {"pending", "running", "resource_paused"}
DEFAULT_MAX_ATTEMPTS = 3
LEASE_SECONDS = 900


# ---------------------------------------------------------------------------
# Small durable-file helpers
# ---------------------------------------------------------------------------


def write_atomic(path: Path, data: bytes) -> None:
    with artifact(path, len(data)):
        mkdir(path.parent, parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            with temporary.open("wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            fsync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    write_atomic(path, (json.dumps(value, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield complete JSON lines; a torn final line from a crash is ignored."""

    if not path.exists():
        return
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.endswith("\n"):
                return
            yield json.loads(line)


class DurableGzip(gzip.GzipFile):
    """Charge actual compressed buffers, including close-time footer writes."""
    def __init__(self, path):
        from resource_admission import ChargedFile
        self.raw_output = ChargedFile(path)
        super().__init__(fileobj=self.raw_output, filename='', mode='wb', mtime=0)

    def close(self):
        if self.closed:
            return
        try:
            super().close()
            self.raw_output.durable()
        finally:
            self.raw_output.close()


def truncate_torn_line(path: Path) -> None:
    """Find the last newline by bounded backward blocks, including an all-torn file."""
    with path.open('r+b') as handle:
        position = handle.seek(0, os.SEEK_END)
        while position:
            start = max(0, position - 65536)
            handle.seek(start)
            data = handle.read(position - start)
            found = data.rfind(b'\n')
            if found >= 0:
                handle.truncate(start + found + 1)
                return
            position = start
        handle.truncate(0)


def append_jsonl(path: Path, entries: Iterable[dict[str, Any]], *, historical_unit=None) -> None:
    payload = "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries).encode()
    if not payload:
        return
    limit = artifact_limit(path)
    if limit is not None and (path.stat().st_size if path.exists() else 0) + len(payload) > limit:
        raise ResourcePaused("oversized_artifact", path=str(path))
    with artifact(path, len(payload)), mutation(path, historical_unit=historical_unit):
        mkdir(path.parent, parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size:
            with path.open("rb") as handle:
                handle.seek(-1, os.SEEK_END)
                torn = handle.read(1) != b"\n"
            if torn:
                truncate_torn_line(path)
        with path.open("ab") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        fsync_directory(path.parent)


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


class WorkUnit:
    """One immutable set of documents with an append-only state journal."""

    def __init__(self, root: Path, unit_id: str) -> None:
        self.root = root
        self.unit_id = unit_id
        self.folder = root / "units" / unit_id
        self.scratch = root / "scratch" / unit_id
        self.journal_path = self.folder / "journal.jsonl"

    # Plan ------------------------------------------------------------------

    def documents(self) -> list[dict[str, Any]]:
        path = self.folder / "plan.jsonl.gz"
        if path.exists():
            return list(read_jsonl(path))
        from generation_plan import logical_documents
        return list(logical_documents(self.root, self.unit_id))

    def _materialize_for_mutation(self):
        if not (self.folder/'plan.jsonl.gz').exists() or (self.folder/'.q3c-planning.json').exists():
            from generation_plan import unit_manifest, materialize_unit
            if unit_manifest(self.root, self.unit_id):
                materialize_unit(self.root, self.unit_id)

    # Journal ---------------------------------------------------------------

    def record(self, document_id: str, state: str, **detail: Any) -> None:
        self.record_many([(document_id, state, detail)])

    def record_many(self, entries: Iterable[tuple[str, str, dict[str, Any]]]) -> None:
        self._materialize_for_mutation()
        now = int(time.time())
        lines = []
        for document_id, state, detail in entries:
            if state not in STATES:
                raise ValueError(f"Unknown document state: {state}")
            lines.append({"doc": document_id, "state": state, "epoch": now, **detail})
        append_jsonl(self.journal_path, lines, historical_unit=(self.root, self.unit_id))

    def event(self, name: str, **detail: Any) -> None:
        self._materialize_for_mutation()
        append_jsonl(self.journal_path, [{"event": name, "epoch": int(time.time()), **detail}],
                     historical_unit=(self.root, self.unit_id))

    def states(self) -> dict[str, dict[str, Any]]:
        from control_state import HistoricalUnitState
        historical = HistoricalUnitState(self.root, self.unit_id)
        if historical.compact:
            return {doc: historical.state(doc) for _, doc in historical.store.exception_keys({self.unit_id})}
        return self._legacy_states()

    def _legacy_states(self) -> dict[str, dict[str, Any]]:
        """Return the latest journal entry per document, with attempt counts."""

        latest: dict[str, dict[str, Any]] = {}
        attempts: dict[str, int] = {}
        for entry in read_jsonl(self.journal_path):
            document_id = entry.get("doc")
            if not document_id:
                continue
            if 'prior_failures' in entry:
                attempts[document_id] = max(attempts.get(document_id, 0), entry['prior_failures'])
            if entry["state"] in RETRYABLE_STATES or entry["state"] in TERMINAL_STATES - {"complete", "duplicate"}:
                attempts[document_id] = attempts.get(document_id, 0) + 1
            latest[document_id] = entry
        for document_id, entry in latest.items():
            entry["failures"] = attempts.get(document_id, 0)
        return latest

    def workable(self, max_attempts: int = DEFAULT_MAX_ATTEMPTS) -> list[dict[str, Any]]:
        """Plan entries that still need work (pending, running or retryable)."""

        from control_state import HistoricalUnitState
        if HistoricalUnitState(self.root, self.unit_id).compact:
            return []
        states = self.states()
        result = []
        for document in self.documents():
            entry = states.get(document["document_id"])
            if entry is None or entry["state"] in ("pending", "running", "resource_paused"):
                result.append(document)
            elif entry["state"] in RETRYABLE_STATES and entry["failures"] < max_attempts:
                result.append(document)
        return result

    def summary(self) -> dict[str, int]:
        from control_state import HistoricalUnitState
        return HistoricalUnitState(self.root, self.unit_id).summary()

    def _legacy_summary(self) -> dict[str, int]:
        states = self.states()
        counts: dict[str, int] = {}
        for document in self.documents():
            state = states.get(document["document_id"], {}).get("state", "pending")
            counts[state] = counts.get(state, 0) + 1
        return counts

    def is_committed(self) -> bool:
        from control_state import HistoricalUnitState
        return HistoricalUnitState(self.root, self.unit_id).committed()

    # Lease -----------------------------------------------------------------

    def lease(self, owner: str | None = None, seconds: int = LEASE_SECONDS) -> "UnitLease":
        return UnitLease(self.folder / "lease.json", owner or default_owner(), seconds)


def pid_namespace() -> str:
    """PID numbers are meaningful only within the same kernel PID namespace."""
    try: return str(os.stat('/proc/self/ns/pid').st_ino)
    except OSError: return 'unknown'


def default_owner() -> str:
    array, task = os.environ.get("SLURM_ARRAY_JOB_ID"), os.environ.get("SLURM_ARRAY_TASK_ID")
    job = f"{array}_{task}" if array and task else os.environ.get("SLURM_JOB_ID", "local")
    cluster = os.environ.get("SLURM_CLUSTER_NAME", "")
    return f"{socket.gethostname()}:{os.getpid()}:{job}:{cluster}:pidns={pid_namespace()}"


def owner_is_alive(owner: str) -> bool:
    """Return False only when the lease owner provably no longer runs."""

    parts = owner.split(":")
    if len(parts) < 4:
        return True
    host, pid, job, cluster = parts[:4]
    namespace = pid_namespace()
    same_namespace = (namespace != 'unknown' and len(parts) > 4 and
                      parts[4] == f'pidns={namespace}')
    if host == socket.gethostname() and same_namespace:
        try:
            os.kill(int(pid), 0)
            return True
        except ProcessLookupError: return False
        except (PermissionError, ValueError): pass
    if job != "local":
        import subprocess

        command = ["squeue", "-h", "-j", job] + (["-M", cluster] if cluster else [])
        try:
            listed = subprocess.run(command, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return True
        if "Invalid job id" in listed.stderr:
            return False
        return listed.returncode != 0 or job in listed.stdout
    if host != socket.gethostname() or (len(parts) > 4 and not same_namespace):
        return True
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, ValueError):
        return True
    return True


class LeaseHeld(RuntimeError):
    """Another live worker holds the lease."""


class UnitLease:
    """Exclusive unit ownership by ``O_EXCL`` create with heartbeat renewal.

    A lease whose heartbeat is older than ``seconds`` is stale; it is taken
    over by an atomic rename, so at most one contender succeeds.
    """

    def __init__(self, path: Path, owner: str, seconds: int) -> None:
        self.path = path
        self.owner = owner
        self.seconds = seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _create(self) -> bool:
        parent = self.path.parent
        historical = (parent.parent.parent, parent.name) if parent.parent.name == 'units' else None
        if historical:
            WorkUnit(*historical)._materialize_for_mutation()
        with artifact(self.path, 4096), mutation(self.path, historical_unit=historical):
            return self._create_owned()

    def _create_owned(self) -> bool:
        with artifact(self.path, 4096):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                return False
            with os.fdopen(descriptor, "w") as handle:
                json.dump({"owner": self.owner, "acquired_epoch": int(time.time())}, handle)
            return True

    def acquire(self) -> None:
        if self._create():
            self._start_heartbeat()
            return
        try:
            age = time.time() - self.path.stat().st_mtime
            holder = json.loads(self.path.read_text()).get("owner", "")
        except (FileNotFoundError, json.JSONDecodeError):
            age, holder = self.seconds + 1, ""
        if age <= self.seconds and (not holder or owner_is_alive(holder)):
            raise LeaseHeld(f"Unit is leased by another worker: {self.path}")
        stale = self.path.with_name(f"lease.stale.{os.getpid()}.{int(time.time())}")
        try:
            os.rename(self.path, stale)
        except FileNotFoundError:
            pass
        else:
            stale.unlink(missing_ok=True)
        if not self._create():
            raise LeaseHeld(f"Lost lease takeover race: {self.path}")
        self._start_heartbeat()

    def _start_heartbeat(self) -> None:
        def beat() -> None:
            while not self._stop.wait(min(60, self.seconds / 3)):
                try:
                    os.utime(self.path)
                except FileNotFoundError:
                    return

        self._thread = threading.Thread(target=beat, daemon=True)
        self._thread.start()

    def release(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        with mutation(self.path):
            try:
                if json.loads(self.path.read_text()).get("owner") == self.owner:
                    self.path.unlink()
                    fsync_directory(self.path.parent)
            except (FileNotFoundError, json.JSONDecodeError):
                pass

    def __enter__(self) -> "UnitLease":
        self.acquire()
        return self

    def __exit__(self, *_: Any) -> None:
        self.release()


def list_units(root: Path) -> list[WorkUnit]:
    folder = root / "units"
    if not folder.is_dir():
        return []
    def visible_owned(path):
        if not (path / 'plan.jsonl.gz').is_file():
            return False
        retry = path / '.q3d-retry.json'
        if retry.exists() and not json.loads(retry.read_text()).get('ready', False):
            return False
        if not (path / 'plan.jsonl.gz').exists():
            return False
        marker = path / '.q3c-planning.json'
        if not marker.exists():
            return True  # historical roots / existing fixture API
        generation = json.loads(marker.read_text())['generation']
        manifest = root / 'plan' / f'generation-{generation:04d}.json'
        from generation_plan import materialization_ready
        return manifest.exists() and path.name in unit_ids(json.loads(manifest.read_text())) and materialization_ready(root, path.name)
    def visible(path):
        from control_state import HistoricalUnitState
        with HistoricalUnitState(root, path.name).read() as logical:
            return not logical.compact and visible_owned(path)
    return [WorkUnit(root, path.name) for path in sorted(folder.iterdir()) if visible(path)]


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def source_key(source: dict[str, Any]) -> tuple[str, int, str]:
    return (source["archive"], int(source["record_offset"]), source.get("zip_member") or "")


def provenance(candidate: dict[str, Any]) -> dict[str, Any]:
    keys = ("archive", "record_offset", "record_id", "url", "content_type",
            "record_date", "filename", "zip_member", "size_bytes")
    return {key: candidate.get(key) for key in keys} | {"sha256": candidate["sha256"]}



PDF_DELTA_HEADER = b'Q3CPDF1\0'
PDF_DELTA_RECORD = struct.Struct('>32sI')


def read_plan_memberships(path: Path):
    from publication_manifest import iter_top_level_objects
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        yield from iter_top_level_objects(handle, keep={'document_id', 'duplicate_of_unit'})


def unit_ids(manifest):
    """Constant-memory names for packed plans; read old manifest arrays unchanged."""
    from generation_plan import UnitIds
    value = manifest['units']
    if isinstance(value, dict):
        if value.get('format') != 'numbered-range-1' or type(value.get('count')) is not int or value['count'] < 0:
            raise ValueError('Unsupported generation unit range')
        return UnitIds(manifest['generation'], value['count'])
    return value


def pdf_delta_records(root: Path, manifest: dict):
    delta = manifest['pdf_index_delta']
    path = root / 'plan' / delta['file']
    if delta.get('record_bytes') != PDF_DELTA_RECORD.size:
        raise ValueError('Unsupported PDF index delta record size')
    expected = len(PDF_DELTA_HEADER) + delta['records'] * PDF_DELTA_RECORD.size
    if path.stat().st_size != expected:
        raise ValueError('PDF index delta length mismatch')
    digest = hashlib.sha256()
    count = 0
    with path.open('rb') as handle:
        header = handle.read(len(PDF_DELTA_HEADER))
        if header != PDF_DELTA_HEADER:
            raise ValueError('Unsupported PDF index delta format')
        digest.update(header)
        while record := handle.read(PDF_DELTA_RECORD.size):
            if len(record) != PDF_DELTA_RECORD.size:
                raise ValueError('Torn PDF index delta')
            digest.update(record)
            sha, unit_number = PDF_DELTA_RECORD.unpack(record)
            unit = f"g{manifest['generation']:04d}-u{unit_number:05d}"
            if unit_number >= len(unit_ids(manifest)) or unit_ids(manifest)[unit_number] != unit:
                raise ValueError('PDF index delta unit locator mismatch')
            count += 1
            yield sha, {'unit': f"g{manifest['generation']:04d}-u{unit_number:05d}", 'status': 'planned'}
    if count != manifest['new_documents'] or digest.hexdigest() != delta['sha256']:
        raise ValueError('PDF index delta checksum/count mismatch')

def sync_pdf_index(root: Path, generation: int):
    """Import only durable earlier manifests; journals remain status authority.

    First-planned unit membership is NOT proof of successful processing. Keeping
    the unit locator preserves retry/reopen on the original production unit.
    """
    from exact_hash_index import ExactHashIndex
    index = ExactHashIndex(root / "plan" / "pdf-exact.sqlite")
    try:
        for number in range(1, generation):
            path = root / "plan" / f"generation-{number:04d}.json"
            if not path.exists():
                continue
            name = f"generation-{number:04d}"
            if index.complete(name):
                continue
            manifest = json.loads(path.read_text())
            def records():
                count = 0
                for unit_id in unit_ids(manifest):
                    for document in read_plan_memberships(root / "units" / unit_id / "plan.jsonl.gz"):
                        if not document.get("duplicate_of_unit"):
                            count += 1
                            yield document["document_id"], {"unit": unit_id, "status": "planned"}
                if count != manifest.get('new_documents', count):
                    raise ValueError('Historical plan document count mismatch')
            stream = pdf_delta_records(root, manifest) if manifest.get('pdf_index_delta') else records()
            index.merge_generation_delta(name, stream)
        index.pdf_before_generation = generation
        return index
    except BaseException:
        index.close()
        raise


def pdf_status(root: Path, membership: dict, digest: str) -> dict:
    """Resolve mutable processing state without a corpus-wide status snapshot."""
    unit = WorkUnit(root, membership['unit'])
    from control_state import HistoricalUnitState
    entry = HistoricalUnitState(root, membership['unit']).state(digest)
    state = entry['state']
    category = ('committed' if state == 'complete' else
                'duplicate/reference' if state == 'duplicate' else
                'terminal invalid' if state == 'invalid_input' else
                'retryable/reopenable' if state in RETRYABLE_STATES | {'extraction_failure', 'validation_failure'} else
                'planned')
    return {**membership, 'status': category, 'state': state, 'unit_committed': unit.is_committed()}


def previously_planned(root: Path, generation: int):
    """Return a closeable bounded index, rather than a historical Python map."""
    return sync_pdf_index(root, generation)


def plan_generation(root: Path, generation: int, shards: list[Path], unit_size: int, checkpoint=lambda stage: None) -> dict[str, Any]:
    from exact_hash_index import dataset_lock
    if unit_size <= 0:
        raise ValueError('unit_size must be positive')
    with dataset_lock(root / 'plan'):
        for staging in (root / 'q3c-staging').glob('plan-*'):
            suffix = staging.name.removeprefix('plan-')
            if not suffix.isdigit():
                continue
            number = int(suffix)
            if (root / 'plan' / f'generation-{number:04d}.json').exists():
                discard_incomplete_plan(root, staging)
        return _plan_generation(root, generation, shards, unit_size, checkpoint)



def discard_incomplete_plan(root: Path, staging: Path) -> None:
    """Remove only marker-owned units from a manifest-less interrupted commit."""
    from resource_admission import cleanup
    pending = staging / 'plan-commit.json'
    if pending.exists():
        transaction = json.loads(pending.read_text())
        generation = transaction['generation']
        if not (root / 'plan' / f'generation-{generation:04d}.json').exists():
            for unit_id in (() if transaction.get("unit_plan") else unit_ids(transaction)):
                folder = root / 'units' / unit_id
                marker = folder / '.q3c-planning.json'
                if marker.exists() and json.loads(marker.read_text()).get('generation') == generation:
                    cleanup(folder)
            with mutation(staging):
                for suffix in ('ids', 'hashes', 'rejected.jsonl.gz', 'plans.gz', 'locators.sqlite'):
                    (root / 'plan' / f'generation-{generation:04d}.{suffix}').unlink(missing_ok=True)
                fsync_directory(root / 'plan')
    cleanup(staging)

def _plan_generation(root, generation, shards, unit_size, checkpoint):
    """Disk ordered provenance, streamed immutable units, bounded SQLite cache.

    Binary digest order matches historical hex ordering. New units precede
    duplicate units, and source_key ordering / last-occurrence wins are unchanged.
    Partial plans without a manifest are overwritten on restart. Only manifests
    authorize historical index imports, so a crash cannot invent membership.
    """
    import sqlite3
    from resource_admission import Admission, ChargedFile
    with Admission(root).locked():
        pass
    from exact_hash_index import BATCH
    from resource_admission import cleanup
    manifest_path = root / 'plan' / f'generation-{generation:04d}.json'
    if manifest_path.exists():
        # Finish any interrupted import before returning the durable plan.
        with sync_pdf_index(root, generation + 1):
            pass
        manifest = json.loads(manifest_path.read_text())
        for unit_id in (() if manifest.get("unit_plan") else unit_ids(manifest)):
            marker = root / 'units' / unit_id / '.q3c-planning.json'
            marker.unlink(missing_ok=True)
        return manifest
    shard_names = {str(shard) for shard in shards}
    for path in sorted((root / 'plan').glob('generation-*.json')):
        used = set(json.loads(path.read_text())['shards']) & shard_names
        if used:
            raise ValueError(f'Shards already planned by {path.name}: {sorted(used)}')
    staging = root / 'q3c-staging' / f'plan-{generation:04d}'
    if staging.exists():
        discard_incomplete_plan(root, staging)
    mkdir(staging, parents=True, exist_ok=True)
    dbpath = staging / 'sources.sqlite'
    with artifact(dbpath, 65536):
        db = sqlite3.connect(dbpath)
        db.execute('PRAGMA journal_mode=OFF')
        db.execute('PRAGMA synchronous=OFF')
        # Rebuild-only staging: a restart discards it before reading any records.
        # Durable unit files and manifests still require fsync.
        db.execute('PRAGMA cache_size=-8192')
        db.execute('PRAGMA temp_store=FILE')
        db.execute('PRAGMA mmap_size=0')
        db.execute('CREATE TABLE sources(digest BLOB, archive TEXT, offset INTEGER, member TEXT, value TEXT, '
                   'PRIMARY KEY(digest,archive,offset,member)) WITHOUT ROWID')
    rejected = 0
    reject_path = staging / 'rejected.jsonl.gz'
    try:
        with DurableGzip(reject_path) as rejects:
            batch = []
            batch_bytes = 0
            def flush():
                nonlocal batch_bytes
                if batch:
                    with artifact(dbpath, max(65536, sum(2 * len(r[4].encode()) + 32768 for r in batch))):
                        db.executemany('INSERT OR REPLACE INTO sources VALUES (?,?,?,?,?)', batch)
                        db.commit()
                    batch.clear()
                    batch_bytes = 0
            for shard in shards:
                for entry in read_jsonl(shard):
                    if entry.get('type') != 'candidate':
                        continue
                    if entry['kind'] == 'invalid':
                        data = (json.dumps(entry) + '\n').encode()
                        rejects.write(data)
                        rejected += 1
                        continue
                    archive, offset, member = source_key(entry)
                    batch.append((bytes.fromhex(entry['sha256']), archive, offset, member,
                                  json.dumps(provenance(entry), ensure_ascii=False)))
                    batch_bytes += len(batch[-1][4].encode('utf-8'))
                    if len(batch) == BATCH or batch_bytes >= 4 * 1024 * 1024:
                        flush()
            flush()
        with sync_pdf_index(root, generation) as history:
            history.prepare_candidates(db)
            from generation_plan import PlanBuilder
            builder = PlanBuilder(staging)
            unit_count = 0
            counts = [0, 0]
            ids_path = root / 'plan' / f'generation-{generation:04d}.ids'
            ids_tmp = staging / 'new.ids'
            delta_tmp = staging / 'new.hashes'
            delta_name = f'generation-{generation:04d}.hashes'
            delta_digest = hashlib.sha256(PDF_DELTA_HEADER)
            with io.BufferedWriter(ChargedFile(delta_tmp), buffer_size=65536) as delta, io.BufferedWriter(ChargedFile(ids_tmp), buffer_size=65536) as ids:
                delta.write(PDF_DELTA_HEADER)
                for duplicate in (False, True):
                    output = None
                    in_unit = 0
                    try:
                        for digest, locator in history.candidate_hashes(db, duplicate=duplicate):
                            if in_unit == 0:
                                unit_count += 1
                                output = builder.begin()
                            def emit(data):
                                output.write(data)
                            doc = digest.hex()
                            emit(('{' + '"schema":' + json.dumps(PLAN_SCHEMA) + ',"document_id":' + json.dumps(doc)
                                  + ',"sources":[').encode())
                            first = True
                            for (value,) in db.execute('SELECT value FROM sources WHERE digest=? ORDER BY archive,offset,member', (digest,)):
                                emit((('' if first else ',') + value).encode())
                                first = False
                            tail = ']'
                            if duplicate:
                                tail += ',"duplicate_of_unit":' + json.dumps(json.loads(locator)['unit'])
                            emit((tail + '}\n').encode())
                            if not duplicate:
                                ids.write((doc + '\n').encode())
                                record = PDF_DELTA_RECORD.pack(digest, unit_count - 1)
                                delta.write(record)
                                delta_digest.update(record)
                            counts[int(duplicate)] += 1
                            in_unit += 1
                            if in_unit == unit_size:
                                builder.end(unit_count - 1, in_unit)
                                output = None
                                in_unit = 0
                        if output:
                            builder.end(unit_count - 1, in_unit)
                            output = None
                            in_unit = 0
                    finally:
                        if output:
                            output.close()
                ids.flush(); os.fsync(ids.fileno())
                delta.flush(); os.fsync(delta.fileno())
            builder.finish()
            checkpoint('pdf_delta_written')
            manifest = {'generation': generation, 'shards': [str(shard) for shard in shards],
                        'unit_size': unit_size, 'units': {'format': 'numbered-range-1', 'count': unit_count},
                        'unit_plan': {'format': 'packed-gzip-units-1',
                                      'pack': f'generation-{generation:04d}.plans.gz',
                                      'index': f'generation-{generation:04d}.locators.sqlite'},
                        'source_occurrences': db.execute('SELECT count(*) FROM sources').fetchone()[0],
                        'unique_documents': sum(counts), 'new_documents': counts[0],
                        'duplicates_of_earlier_generations': counts[1], 'rejected_candidates': rejected,
                        'planned_epoch': int(time.time()), 'index_layout': 'exact-hash-index-1',
                        'pdf_index_delta': {'file': delta_name, 'records': counts[0],
                                            'record_bytes': PDF_DELTA_RECORD.size, 'sha256': delta_digest.hexdigest()}}
            # The manifest is the visibility boundary for a constant-file pack.
            write_json(staging / 'plan-commit.json', manifest)
            checkpoint('plans_verified')
            with artifact(staging / 'commit-reservation', 0, entries=5):
                for temporary, name in ((builder.pack_path, manifest['unit_plan']['pack']),
                                        (builder.index_path, manifest['unit_plan']['index']),
                                        (delta_tmp, delta_name), (ids_tmp, ids_path.name)):
                    os.replace(temporary, root / 'plan' / name)
                fsync_directory(root / 'plan')
                checkpoint('unit_plan_renamed')  # legacy checkpoint: pack, not units
                if rejected:
                    os.replace(reject_path, root / 'plan' / f'generation-{generation:04d}.rejected.jsonl.gz')
                    fsync_directory(root / 'plan')
                write_json(manifest_path, manifest)
                checkpoint('plan_manifest_advanced')
            db.commit()
        with sync_pdf_index(root, generation + 1):
            pass
        checkpoint('pdf_index_advanced')
        return manifest
    finally:
        if 'builder' in locals():
            builder.close()
        db.close()
        discard_incomplete_plan(root, staging)
