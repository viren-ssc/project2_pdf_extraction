"""CPU-only two-host production ownership/index failure validation on GPFS.

Prepare two committed fixture roots, then launch roles A/B on distinct Slurm
nodes. Signals and event logs live only in the fresh authorized validation root.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from exact_hash_index import ExactHashIndex, dataset_lock
from publication_manifest import load_publication_manifest
from work_units import write_json


def digest(i):
    return hashlib.sha256(f"cross-host-{i}".encode()).hexdigest()


def emit(root, name, **detail):
    value = dict(
        event=name,
        host=socket.gethostname(),
        pid=os.getpid(),
        job_id=os.environ.get("SLURM_JOB_ID"),
        step_id=os.environ.get("SLURM_STEP_ID"),
        epoch=time.time(),
        **detail,
    )
    write_json(root / f"{name}.json", value)
    print(json.dumps(value), flush=True)
    return value


def await_signal(root, name, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        path = root / f"{name}.json"
        if path.exists():
            return json.loads(path.read_text())
        if (root / "failure-A.json").exists() or (root / "failure-B.json").exists():
            raise RuntimeError("Peer failed")
        time.sleep(0.1)
    raise TimeoutError(name)


def publish(root):
    from warc_pipeline import command_publish

    command_publish(
        argparse.Namespace(
            root=str(root),
            target_documents=3,
            flush=True,
            row_batch_size=2,
            row_batch_bytes=32 * 1024 * 1024,
        )
    )


def verify(root):
    import dataset_output as out

    manifest = load_publication_manifest(root / "dataset/published.json")
    assert len(manifest["shards"]) == 1
    shard = manifest["shards"][0]
    assert shard["documents"] == 3 and shard["assets"] == 1
    assert len(list((root / "dataset/documents").glob("*.parquet"))) == 1
    assert len(list((root / "dataset/assets").glob("*.tar"))) == 1
    assets = list(out.parquet_rows(root / "dataset/assets/part-00000.index.parquet"))
    out.verify_tar(root / "dataset/assets/part-00000.tar", assets)
    with out.sync_image_index(root / "dataset", manifest) as index:
        assert index.db.execute("PRAGMA synchronous").fetchone()[0] == 2
        assert index.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert index.db.execute("SELECT count(*) FROM hashes").fetchone()[0] == 1
        assert index.lookup(assets[0]["sha256"]) is not None
    for row in out.parquet_rows(root / "dataset/documents/part-00000.parquet"):
        for asset in row["assets"]:
            data = out.read_asset(
                root / "dataset/assets" / asset["tar_shard"], asset["tar_member"]
            )
            assert hashlib.sha256(data).hexdigest() == asset["sha256"]
    return dict(
        shards=1, documents=3, images=1, image_integrity="ok", references_valid=True
    )


def crash_owner(root):
    run = root / "death"
    # Same lock order as production operations; there is one data writer.
    with dataset_lock(run / "dataset"), dataset_lock(run / "plan"):
        with ExactHashIndex(run / "plan/pdf-exact.sqlite") as index:

            def interrupted(stage):
                if stage == "tar_complete":
                    with index.transaction():
                        index.db.execute(
                            "INSERT INTO hashes VALUES (?,?,?)",
                            (bytes.fromhex(digest(9999)), "generation-0001", "{}"),
                        )
                        # Force dirty pages/rollback journal onto the shared FS.
                        index.db.execute("PRAGMA cache_size=1")
                        for i in range(10000, 12000):
                            index.db.execute(
                                "INSERT INTO hashes VALUES (?,?,?)",
                                (bytes.fromhex(digest(i)), "generation-0001", "{}"),
                            )
                        assert (Path(str(index.path) + "-journal")).exists()
                        emit(
                            root,
                            "crash-owner-ready",
                            journal=True,
                            private_tar_complete=True,
                        )
                        await_signal(root, "never-release", timeout=90)

            import dataset_output as out
            from work_units import list_units

            entries = []
            for unit in list_units(run):
                commit = json.loads((unit.folder / "commit.json").read_text())
                entries.extend(
                    (unit.unit_id, unit.folder / "segments", s)
                    for s in commit["segments"]
                )
            out.publish_shard(
                run / "dataset", "part-00000", entries, checkpoint=interrupted
            )


def role_a(root):
    emit(root, "started-A")
    with dataset_lock(root / "normal/dataset"):
        emit(root, "normal-owner-A")
        await_signal(root, "normal-attempt-B")
        time.sleep(0.7)
        assert not (root / "normal-acquired-B.json").exists()
        publish(root / "normal")
        emit(root, "normal-release-A")
    await_signal(root, "normal-finished-B")
    with dataset_lock(root / "death/plan"):
        with ExactHashIndex(root / "death/plan/pdf-exact.sqlite") as index:
            index.merge_generation_delta(
                "generation-0001",
                ((digest(i), {"unit": "u", "status": "planned"}) for i in range(2048)),
            )
            assert index.db.execute("PRAGMA synchronous").fetchone()[0] == 2
        emit(root, "committed-index-A", records=2048)
        await_signal(root, "reader-finished-B")
    child = subprocess.Popen([sys.executable, __file__, str(root), "crash-owner"])
    try:
        await_signal(root, "crash-owner-ready")
        await_signal(root, "takeover-attempt-B")
        time.sleep(0.7)
        assert not (root / "takeover-acquired-B.json").exists()
        emit(root, "owner-kill-A", child_pid=child.pid, signal="SIGKILL")
        child.send_signal(signal.SIGKILL)
        assert child.wait(timeout=10) == -signal.SIGKILL
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    await_signal(root, "takeover-finished-B")
    emit(
        root, "finished-A", normal=verify(root / "normal"), death=verify(root / "death")
    )


def role_b(root):
    emit(root, "started-B")
    owner = await_signal(root, "normal-owner-A")
    assert owner["host"] != socket.gethostname(), "Two distinct compute hosts required"
    emit(root, "normal-attempt-B")
    started = time.monotonic()
    with dataset_lock(root / "normal/dataset"):
        emit(root, "normal-acquired-B", waited_seconds=time.monotonic() - started)
        publish(root / "normal")
    emit(
        root,
        "normal-finished-B",
        seconds=time.monotonic() - started,
        **verify(root / "normal"),
    )
    await_signal(root, "committed-index-A")
    with ExactHashIndex(root / "death/plan/pdf-exact.sqlite") as index:
        assert all(index.contains(digest(i)) for i in [0, 1, 1024, 2047])
        assert not index.contains(digest(9999))
        assert index.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    emit(root, "reader-finished-B", committed_present=True, absent=True, integrity="ok")
    await_signal(root, "crash-owner-ready")
    emit(root, "takeover-attempt-B")
    started = time.monotonic()
    with dataset_lock(root / "death/dataset"), dataset_lock(root / "death/plan"):
        emit(root, "takeover-acquired-B", waited_seconds=time.monotonic() - started)
        with ExactHashIndex(root / "death/plan/pdf-exact.sqlite") as index:
            assert index.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert all(index.contains(digest(i)) for i in [0, 1, 1024, 2047])
            assert not index.contains(digest(9999))
            assert not index.contains(digest(11999))
            index.merge_generation_delta(
                "generation-0002",
                [(digest(9999), {"unit": "recovered", "status": "planned"})],
            )
            assert index.contains(digest(9999)) and not index.contains(digest(12000))
            assert index.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert index.db.execute("PRAGMA synchronous").fetchone()[0] == 2
        # CLI discards the dead owner's TAR/private index, then publishes once.
        publish(root / "death")
    emit(
        root,
        "takeover-finished-B",
        seconds=time.monotonic() - started,
        pdf_integrity="ok",
        uncommitted_records_rolled_back=True,
        recovered_present=True,
        **verify(root / "death"),
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("role", choices=["prepare", "A", "B", "crash-owner"])
    args = parser.parse_args()
    try:
        if args.role == "prepare":
            from test_q3c_bounded import StreamingPublisherTests

            args.root.mkdir(parents=True, exist_ok=False)
            for name in ["normal", "death"]:
                StreamingPublisherTests().fixture(args.root / name, 3)
        elif args.role == "A":
            role_a(args.root)
        elif args.role == "B":
            role_b(args.root)
        else:
            crash_owner(args.root)
    except BaseException as error:
        if args.role in ["A", "B"]:
            emit(args.root, f"failure-{args.role}", error=repr(error))
        raise
