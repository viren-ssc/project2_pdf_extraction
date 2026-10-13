"""Deterministic work units, compact journals, leases and generation planning.

State layout below one S1 root (never inside archive storage)::

    discovery/<label>/<shard>.jsonl     append-only candidate shards
    plan/generation-NNNN.json           generation manifest (units, counts)
    plan/generation-NNNN.ids            sorted document IDs first planned here
    units/<unit>/plan.jsonl.gz          immutable unit membership + sources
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
import json
import os
import socket
import threading
import time
from resource_admission import artifact, artifact_limit, ResourcePaused, fsync_directory, mkdir, mutation
from pathlib import Path
from typing import Any, Iterable, Iterator

PLAN_SCHEMA = "s1-work-unit-plan-1.0"
TERMINAL_STATES = {"complete", "duplicate", "invalid_input", "extraction_failure", "validation_failure"}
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


def append_jsonl(path: Path, entries: Iterable[dict[str, Any]]) -> None:
    payload = "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries).encode()
    if not payload:
        return
    limit = artifact_limit(path)
    if limit is not None and (path.stat().st_size if path.exists() else 0) + len(payload) > limit:
        raise ResourcePaused("oversized_artifact", path=str(path))
    with artifact(path, len(payload)):
        mkdir(path.parent, parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size:
            with path.open("rb") as handle:
                handle.seek(-1, os.SEEK_END)
                torn = handle.read(1) != b"\n"
            if torn:
                data = path.read_bytes()
                with path.open("r+b") as handle:
                    handle.truncate(data.rfind(b"\n") + 1)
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
        return list(read_jsonl(self.folder / "plan.jsonl.gz"))

    # Journal ---------------------------------------------------------------

    def record(self, document_id: str, state: str, **detail: Any) -> None:
        self.record_many([(document_id, state, detail)])

    def record_many(self, entries: Iterable[tuple[str, str, dict[str, Any]]]) -> None:
        now = int(time.time())
        lines = []
        for document_id, state, detail in entries:
            if state not in STATES:
                raise ValueError(f"Unknown document state: {state}")
            lines.append({"doc": document_id, "state": state, "epoch": now, **detail})
        append_jsonl(self.journal_path, lines)

    def event(self, name: str, **detail: Any) -> None:
        append_jsonl(self.journal_path, [{"event": name, "epoch": int(time.time()), **detail}])

    def states(self) -> dict[str, dict[str, Any]]:
        """Return the latest journal entry per document, with attempt counts."""

        latest: dict[str, dict[str, Any]] = {}
        attempts: dict[str, int] = {}
        for entry in read_jsonl(self.journal_path):
            document_id = entry.get("doc")
            if not document_id:
                continue
            if entry["state"] in RETRYABLE_STATES or entry["state"] in TERMINAL_STATES - {"complete", "duplicate"}:
                attempts[document_id] = attempts.get(document_id, 0) + 1
            latest[document_id] = entry
        for document_id, entry in latest.items():
            entry["failures"] = attempts.get(document_id, 0)
        return latest

    def workable(self, max_attempts: int = DEFAULT_MAX_ATTEMPTS) -> list[dict[str, Any]]:
        """Plan entries that still need work (pending, running or retryable)."""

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
        states = self.states()
        counts: dict[str, int] = {}
        for document in self.documents():
            state = states.get(document["document_id"], {}).get("state", "pending")
            counts[state] = counts.get(state, 0) + 1
        return counts

    def is_committed(self) -> bool:
        return (self.folder / "commit.json").exists()

    # Lease -----------------------------------------------------------------

    def lease(self, owner: str | None = None, seconds: int = LEASE_SECONDS) -> "UnitLease":
        return UnitLease(self.folder / "lease.json", owner or default_owner(), seconds)


def default_owner() -> str:
    array, task = os.environ.get("SLURM_ARRAY_JOB_ID"), os.environ.get("SLURM_ARRAY_TASK_ID")
    job = f"{array}_{task}" if array and task else os.environ.get("SLURM_JOB_ID", "local")
    cluster = os.environ.get("SLURM_CLUSTER_NAME", "")
    return f"{socket.gethostname()}:{os.getpid()}:{job}:{cluster}"


def owner_is_alive(owner: str) -> bool:
    """Return False only when the lease owner provably no longer runs."""

    parts = owner.split(":")
    if len(parts) < 4:
        return True
    host, pid, job, cluster = parts[:4]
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
    if host != socket.gethostname():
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
    return [WorkUnit(root, path.name) for path in sorted(folder.iterdir()) if (path / "plan.jsonl.gz").exists()]


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def source_key(source: dict[str, Any]) -> tuple[str, int, str]:
    return (source["archive"], int(source["record_offset"]), source.get("zip_member") or "")


def provenance(candidate: dict[str, Any]) -> dict[str, Any]:
    keys = ("archive", "record_offset", "record_id", "url", "content_type",
            "record_date", "filename", "zip_member", "size_bytes")
    return {key: candidate.get(key) for key in keys} | {"sha256": candidate["sha256"]}


def previously_planned(root: Path, generation: int) -> dict[str, str]:
    """Map document IDs planned by earlier generations to their unit IDs."""

    planned: dict[str, str] = {}
    for number in range(1, generation):
        manifest_path = root / "plan" / f"generation-{number:04d}.json"
        if not manifest_path.exists():
            continue
        for unit_id in json.loads(manifest_path.read_text())["units"]:
            for document in read_jsonl(root / "units" / unit_id / "plan.jsonl.gz"):
                if not document.get("duplicate_of_unit"):
                    planned.setdefault(document["document_id"], unit_id)
    return planned


def plan_generation(
    root: Path,
    generation: int,
    shards: list[Path],
    unit_size: int,
) -> dict[str, Any]:
    """Group discovery candidates by exact hash and write immutable units.

    Documents first seen in this generation are sorted by ID and chunked into
    units of ``unit_size``. Hashes already planned by an earlier generation are
    placed in a duplicates unit so their provenance is kept without new work.
    """

    manifest_path = root / "plan" / f"generation-{generation:04d}.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    for path in sorted((root / "plan").glob("generation-*.json")):
        used = set(json.loads(path.read_text())["shards"]) & {str(shard) for shard in shards}
        if used:
            raise ValueError(f"Shards already planned by {path.name}: {sorted(used)}")
    sources: dict[str, dict[tuple, dict[str, Any]]] = {}
    rejected: list[dict[str, Any]] = []
    for shard in shards:
        for entry in read_jsonl(shard):
            if entry.get("type") != "candidate":
                continue
            if entry["kind"] == "invalid":
                rejected.append(entry)
                continue
            sources.setdefault(entry["sha256"], {})[source_key(entry)] = provenance(entry)
    earlier = previously_planned(root, generation)
    new_ids = sorted(document_id for document_id in sources if document_id not in earlier)
    duplicate_ids = sorted(document_id for document_id in sources if document_id in earlier)

    def entry(document_id: str) -> dict[str, Any]:
        found = sorted(sources[document_id].values(), key=source_key)
        record = {"schema": PLAN_SCHEMA, "document_id": document_id, "sources": found}
        if document_id in earlier:
            record["duplicate_of_unit"] = earlier[document_id]
        return record

    units = []
    chunks = [new_ids[start:start + unit_size] for start in range(0, len(new_ids), unit_size)]
    if duplicate_ids:
        chunks.extend(duplicate_ids[start:start + unit_size] for start in range(0, len(duplicate_ids), unit_size))
    for index, chunk in enumerate(chunks):
        unit_id = f"g{generation:04d}-u{index:05d}"
        payload = "".join(json.dumps(entry(document_id), ensure_ascii=False) + "\n" for document_id in chunk)
        write_atomic(root / "units" / unit_id / "plan.jsonl.gz", gzip.compress(payload.encode("utf-8"), mtime=0))
        units.append(unit_id)
    write_atomic(root / "plan" / f"generation-{generation:04d}.ids", "".join(f"{i}\n" for i in new_ids).encode())
    if rejected:
        write_atomic(
            root / "plan" / f"generation-{generation:04d}.rejected.jsonl.gz",
            gzip.compress("".join(json.dumps(item) + "\n" for item in rejected).encode(), mtime=0),
        )
    manifest = {
        "generation": generation,
        "shards": [str(shard) for shard in shards],
        "unit_size": unit_size,
        "units": units,
        "source_occurrences": sum(len(found) for found in sources.values()),
        "unique_documents": len(sources),
        "new_documents": len(new_ids),
        "duplicates_of_earlier_generations": len(duplicate_ids),
        "rejected_candidates": len(rejected),
        "planned_epoch": int(time.time()),
    }
    write_json(manifest_path, manifest)
    return manifest
