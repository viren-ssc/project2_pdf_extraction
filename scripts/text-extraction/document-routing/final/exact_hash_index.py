"""Bounded exact SHA indexes: binary B-tree keys, fixed 8 MiB page cache.

SQLite supplies external ordering and crash-safe page transactions. Incomplete
imports are invisible: a group is queryable only after its completion marker is
committed. The caller imports only durable plan/publication manifests. Journals
remain beside the index, under the authorized root; never beside source data.
"""

from __future__ import annotations
import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from posix_locks import acquire_exclusive, acquire_shared
from resource_admission import artifact, mkdir, fsync_directory

FORMAT = "exact-hash-index-1"
CACHE_KIB = 8192
BATCH = 1024


class ExactHashIndex:
    def __init__(self, path: Path):
        self.path = Path(path)
        mkdir(self.path.parent, parents=True, exist_ok=True)
        with artifact(self.path, 65536, entries=2):
            self.db = sqlite3.connect(self.path, timeout=60)
            self.db.execute("PRAGMA cache_size=-8192")
            self.db.execute("PRAGMA temp_store=FILE")
            self.db.execute("PRAGMA mmap_size=0")
            self.db.execute("PRAGMA journal_mode=DELETE")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.executescript(
                """
                CREATE TABLE IF NOT EXISTS metadata (format TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS groups (name TEXT PRIMARY KEY, complete INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS hashes (
                    digest BLOB PRIMARY KEY CHECK(length(digest)=32),
                    owner TEXT NOT NULL, value TEXT NOT NULL
                ) WITHOUT ROWID;
            """
            )
            row = self.db.execute("SELECT format FROM metadata").fetchone()
            if row and row[0] != FORMAT:
                raise ValueError("Unsupported exact hash index format")
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES (?)", (FORMAT,))
            self.db.commit()
        fsync_directory(self.path.parent)

    @staticmethod
    def binary(digest):
        value = bytes.fromhex(digest) if isinstance(digest, str) else bytes(digest)
        if len(value) != 32:
            raise ValueError("Expected a 32-byte SHA-256")
        return value

    def lookup(self, digest):
        cutoff = getattr(self, "pdf_before_generation", None)
        condition = (
            " AND CAST(substr(name,12) AS INTEGER) < ?" if cutoff is not None else ""
        )
        args = (
            (self.binary(digest), cutoff)
            if cutoff is not None
            else (self.binary(digest),)
        )
        row = self.db.execute(
            "SELECT value FROM hashes JOIN groups ON owner=name "
            "WHERE digest=? AND complete=1" + condition,
            args,
        ).fetchone()
        return json.loads(row[0]) if row else None

    def begin_read_snapshot(self):
        self.db.execute("BEGIN")

    def prepare_candidates(self, connection):
        """Attach historical membership to a disk source-occurrence spool."""
        connection.execute("ATTACH DATABASE ? AS q3c_history", (str(self.path),))
        connection.execute(f"PRAGMA q3c_history.cache_size=-{CACHE_KIB}")
        connection.execute("BEGIN")

    def candidate_hashes(self, connection, *, duplicate):
        """Yield ordered binary candidates and compact owners without Python sets."""
        cutoff = self.pdf_before_generation
        membership = (
            "SELECT h.value FROM q3c_history.hashes h "
            "JOIN q3c_history.groups g ON h.owner=g.name "
            "WHERE h.digest=s.digest AND g.complete=1 "
            "AND CAST(substr(g.name,12) AS INTEGER) < ?"
        )
        condition = ("EXISTS" if duplicate else "NOT EXISTS") + "(" + membership + ")"
        query = (
            "SELECT s.digest,("
            + membership
            + ") FROM sources s WHERE "
            + condition
            + " GROUP BY s.digest ORDER BY s.digest"
        )
        yield from connection.execute(query, (cutoff, cutoff))

    def contains(self, digest):
        return self.lookup(digest) is not None

    def complete(self, name):
        return (
            self.db.execute(
                "SELECT 1 FROM groups WHERE name=? AND complete=1", (name,)
            ).fetchone()
            is not None
        )

    def iterate_bucket(self, prefix: int):
        if not 0 <= prefix <= 255:
            raise ValueError("Prefix must be a byte")
        lower = bytes([prefix]) + bytes(31)
        upper = bytes([prefix + 1]) + bytes(31) if prefix < 255 else None
        query = "SELECT digest,value FROM hashes JOIN groups ON owner=name WHERE complete=1 AND digest>=?"
        args = [lower]
        if upper:
            query += " AND digest<?"
            args.append(upper)
        cutoff = getattr(self, "pdf_before_generation", None)
        if cutoff is not None:
            query += " AND CAST(substr(name,12) AS INTEGER) < ?"
            args.append(cutoff)
        for digest, value in self.db.execute(query + " ORDER BY digest", args):
            yield digest, json.loads(value)

    @contextmanager
    def transaction(self, estimate=8 * 1024 * 1024):
        # Charge rollback journal + anticipated growth before writing pages.
        with artifact(self.path, estimate):
            try:
                yield
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise

    def merge_generation_delta(self, name, records, checkpoint=lambda stage: None):
        """Idempotent import. Records are (binary/hex digest, compact metadata).

        The group remains invisible across batch commits until the final marker.
        Retrying consumes the original stream; first-owner semantics are retained.
        """
        if self.complete(name):
            return
        with self.transaction():
            self.db.execute("INSERT OR IGNORE INTO groups VALUES (?,0)", (name,))
        checkpoint("delta_created")
        batch = []
        batch_bytes = 0
        for digest, value in records:
            batch.append(
                (self.binary(digest), name, json.dumps(value, separators=(",", ":")))
            )
            batch_bytes += len(batch[-1][2].encode("utf-8"))
            if len(batch) == BATCH or batch_bytes >= 4 * 1024 * 1024:
                self._insert(batch)
                batch.clear()
                batch_bytes = 0
        if batch:
            self._insert(batch)
        checkpoint("delta_verified")
        with self.transaction():
            self.db.execute("UPDATE groups SET complete=1 WHERE name=?", (name,))
            checkpoint("before_metadata_advance")
        fsync_directory(self.path.parent)
        checkpoint("metadata_advanced")

    def _insert(self, batch):
        estimate = max(
            8 * 1024 * 1024, sum(len(value.encode()) + 32768 for _, _, value in batch)
        )
        with self.transaction(estimate):
            self.db.executemany(
                """INSERT INTO hashes VALUES (?,?,?) ON CONFLICT(digest) DO UPDATE SET
                owner=excluded.owner,value=excluded.value
                WHERE excluded.owner LIKE 'generation-%' AND hashes.owner LIKE 'generation-%'
                AND CAST(substr(excluded.owner,12) AS INTEGER) < CAST(substr(hashes.owner,12) AS INTEGER)""",
                batch,
            )

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class ImageHashIndex(ExactHashIndex):
    """Compact canonical image locators; digest bytes are stored once.

    The normal member path and SHA text are reconstructed at lookup. Legacy
    unusual member names remain losslessly stored in full.
    """

    def merge_generation_delta(self, name, records, checkpoint=lambda stage: None):
        def compact():
            for digest, record in records:
                binary = self.binary(digest)
                member = record["tar_member"]
                prefix = "images/" + binary.hex()
                value = dict(record)
                value.pop("sha256", None)
                if member.startswith(prefix):
                    value.pop("tar_member")
                    value["member_suffix"] = member[len(prefix) :]
                yield binary, value

        return super().merge_generation_delta(name, compact(), checkpoint)

    @staticmethod
    def expand(digest, value):
        if value is None:
            return None
        value["sha256"] = ExactHashIndex.binary(digest).hex()
        if "member_suffix" in value:
            value["tar_member"] = (
                "images/" + value["sha256"] + value.pop("member_suffix")
            )
        return value

    def lookup(self, digest):
        return self.expand(digest, super().lookup(digest))

    def iterate_bucket(self, prefix):
        for digest, value in super().iterate_bucket(prefix):
            yield digest, self.expand(digest, value)


class PublicationAssetIndex(ExactHashIndex):
    """Private transaction membership and deduplicated historical references."""

    def __init__(self, path):
        super().__init__(path)
        self._assets = {}
        self._references = {}
        self._asset_bytes = 0
        self._reference_bytes = 0
        with self.transaction(65536):
            self.db.execute("INSERT INTO groups VALUES ('current',1)")
            self.db.execute(
                "CREATE TABLE refs(digest BLOB PRIMARY KEY,value TEXT) WITHOUT ROWID"
            )

    METADATA_BATCH = 256
    METADATA_BYTES = 4 * 1024 * 1024

    def add(self, digest, value):
        digest = self.binary(digest)
        # Only compact locators are buffered. Pending membership participates in
        # SHA-first dedup before the bounded batch reaches SQLite.
        if self.lookup(digest) is None:
            encoded = json.dumps(value)
            self._assets[digest] = encoded
            self._asset_bytes += len(encoded.encode())
        if (
            len(self._assets) >= self.METADATA_BATCH
            or self._asset_bytes >= self.METADATA_BYTES
        ):
            self.flush_assets()

    def lookup(self, digest):
        encoded = self._assets.get(self.binary(digest))
        return json.loads(encoded) if encoded is not None else super().lookup(digest)

    def flush_assets(self):
        if self._assets:
            self._insert(
                [(digest, "current", value) for digest, value in self._assets.items()]
            )
            self._assets.clear()
            self._asset_bytes = 0

    def flush_references(self):
        if self._references:
            estimate = max(
                65536,
                sum(len(value.encode()) + 32768 for value in self._references.values()),
            )
            with self.transaction(estimate):
                self.db.executemany(
                    "INSERT OR IGNORE INTO refs VALUES (?,?)", self._references.items()
                )
            self._references.clear()
            self._reference_bytes = 0

    def resolve(self, digest, history):
        digest = self.binary(digest)
        if not self.db.in_transaction:
            self.begin_read_snapshot()
        value = self.lookup(digest)
        if value is None:
            encoded = self._references.get(digest)
            cached = (
                self.db.execute(
                    "SELECT value FROM refs WHERE digest=?", (digest,)
                ).fetchone()
                if encoded is None
                else None
            )
            if encoded is not None or cached:
                value = json.loads(encoded if encoded is not None else cached[0])
            else:
                value = history.lookup(digest)
                if value is not None:
                    encoded = json.dumps(value)
                    self._references[digest] = encoded
                    self._reference_bytes += len(encoded.encode())
                    if (
                        len(self._references) >= self.METADATA_BATCH
                        or self._reference_bytes >= self.METADATA_BYTES
                    ):
                        self.flush_references()
        return value

    def records(self):
        self.flush_assets()
        for (value,) in self.db.execute("SELECT value FROM hashes ORDER BY digest"):
            yield json.loads(value)

    def references(self):
        self.flush_references()
        for (value,) in self.db.execute("SELECT value FROM refs"):
            yield json.loads(value)

    def __exit__(self, exc_type, *args):
        try:
            if exc_type is None:
                self.flush_assets()
                self.flush_references()
        finally:
            self.close()


_publisher_mutex = threading.RLock()
_publisher_local = threading.local()
_durable_lock_paths = set()


@contextmanager
def dataset_lock(dataset: Path, *, shared=False):
    """Persistent POSIX inode; shared readers and exclusive writers.

    Reentrant on one thread, serialized across threads/processes. No time-based
    expiry can let a slow writer lose ownership. Never unlink the lock inode.
    Uses POSIX record locks: GPFS may configure flock as node-local.
    Requires coherent cross-host POSIX locking on the dataset filesystem.
    """
    import fcntl

    dataset = Path(dataset).resolve()
    with _publisher_mutex:
        held = getattr(_publisher_local, "held", set())
        if dataset in held:
            yield
            return
        mkdir(dataset, parents=True, exist_ok=True)
        lock_path=dataset/'.publisher.lock'
        try:
            fd=os.open(lock_path,os.O_RDWR|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            created=True
        except FileExistsError:
            fd=os.open(lock_path,os.O_RDWR|os.O_NOFOLLOW);created=False
        with os.fdopen(fd,'a+b') as handle:
            if created or lock_path not in _durable_lock_paths:
                # First use also closes the race with a creator that dies
                # before syncing its directory; later acquisitions reuse proof.
                os.fsync(handle.fileno());fsync_directory(dataset)
                _durable_lock_paths.add(lock_path)
            (acquire_shared if shared else acquire_exclusive)(handle)
            _publisher_local.held = held | {dataset}
            try:
                yield
            finally:
                _publisher_local.held = held
                fcntl.lockf(handle, fcntl.LOCK_UN)
