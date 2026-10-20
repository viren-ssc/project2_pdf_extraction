"""Q3C exact-index, crash recovery, bounded publication and ownership tests."""

from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import multiprocessing

mp = multiprocessing.get_context("spawn")
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import pyarrow.parquet as pq
import dataset_output as output
from exact_hash_index import ExactHashIndex, PublicationAssetIndex, dataset_lock
from publication_manifest import load_publication_manifest
from work_units import (
    WorkUnit,
    unit_ids,
    list_units,
    plan_generation,
    previously_planned,
    pdf_status,
    write_json,
    write_atomic,
    truncate_torn_line,
)
import test_s1_pipeline as fixtures


def hash_of(i):
    return hashlib.sha256(str(i).encode()).hexdigest()


def candidate(i, offset=None, member=None):
    return {
        "type": "candidate",
        "kind": "zip_member" if member else "pdf",
        "sha256": hash_of(i),
        "archive": "a.warc",
        "record_offset": i if offset is None else offset,
        "zip_member": member,
        "url": f"https://x/{i}",
        "size_bytes": 100,
    }


def write_candidates(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for entry in entries:
            handle.write(json.dumps(entry) + "\n")


def index_crash(path, stage):
    with ExactHashIndex(Path(path)) as index:
        index.merge_generation_delta(
            "g",
            ((hash_of(i), {"unit": "u", "status": "planned"}) for i in range(2100)),
            lambda here: os._exit(17) if here == stage else None,
        )


def planner_crash(root, stage):
    root = Path(root)
    plan_generation(
        root,
        1,
        [root / "discovery/x.jsonl"],
        2,
        lambda here: os._exit(17) if here == stage else None,
    )


def publisher_crash(root, entries, stage):
    output.publish_shard(
        Path(root) / "dataset",
        "part-00000",
        entries,
        batch_size=1,
        checkpoint=lambda here: os._exit(17) if here == stage else None,
    )


def publisher_command(root):
    from warc_pipeline import command_publish

    command_publish(argparse.Namespace(root=root, target_documents=25000, flush=True))


def commit_cleanup_crash(root):
    import resource_admission as admission
    from unit_runner import run_commit

    remove = admission._cleanup
    def interrupted(path):
        remove(path)
        os._exit(17)  # Deleted scratch, before accounting settlement/release.
    with patch.object(admission, '_cleanup', interrupted):
        run_commit(WorkUnit(Path(root), 'g0001-u00000'))


def hold_lock(root, ready, release):
    with dataset_lock(Path(root)):
        ready.set()
        release.wait(10)


def enter_lock(root, acquired):
    with dataset_lock(Path(root)):
        acquired.set()


class PrivateMetadataBatchTests(unittest.TestCase):
    def test_bounded_asset_and_reference_batches_preserve_first_owner(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with ExactHashIndex(
                root / "history.sqlite"
            ) as history, PublicationAssetIndex(root / "private.sqlite") as current:
                history.merge_generation_delta(
                    "old",
                    ((hash_of(i), {"owner": "old", "n": i}) for i in range(600, 1200)),
                )
                trace = []
                current.db.set_trace_callback(trace.append)
                for i in range(600):
                    current.add(hash_of(i), {"owner": "first", "n": i})
                    current.add(hash_of(i), {"owner": "later", "n": i})
                    self.assertEqual(current.lookup(hash_of(i))["owner"], "first")
                    self.assertLess(len(current._assets), 256)
                for i in range(600, 1200):
                    self.assertEqual(
                        current.resolve(hash_of(i), history)["owner"], "old"
                    )
                    self.assertLess(len(current._references), 256)
                self.assertEqual(len(list(current.records())), 600)
                self.assertEqual(len(list(current.references())), 600)
                self.assertEqual(
                    current.db.execute("PRAGMA synchronous").fetchone()[0], 2
                )
                self.assertEqual(
                    current.db.execute("PRAGMA integrity_check").fetchone()[0], "ok"
                )
                self.assertEqual(sum(sql == "COMMIT" for sql in trace), 6)

    def test_metadata_byte_limit_flushes_without_payload_buffer(self):
        with tempfile.TemporaryDirectory() as folder, PublicationAssetIndex(
            Path(folder) / "private.sqlite"
        ) as current:
            current.METADATA_BYTES = 128
            current.add(hash_of(1), {"tar_member": "x" * 200})
            self.assertEqual(current._assets, {})
            self.assertEqual(current.lookup(hash_of(1))["tar_member"], "x" * 200)

    def test_failed_private_batch_is_not_historical_membership(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "private.sqlite"
            with self.assertRaises(RuntimeError):
                with PublicationAssetIndex(path) as current:
                    current.add(hash_of(1), {"n": 1})
                    raise RuntimeError("pre-manifest failure")
            with ExactHashIndex(path) as reopened:
                self.assertFalse(reopened.contains(hash_of(1)))
                self.assertEqual(
                    reopened.db.execute("PRAGMA integrity_check").fetchone()[0], "ok"
                )


class IndexTests(unittest.TestCase):
    def test_exact_lookup_duplicates_boundaries_and_multiple_merges(self):
        with tempfile.TemporaryDirectory() as folder, ExactHashIndex(
            Path(folder) / "index.sqlite"
        ) as index:
            values = [
                bytes(32),
                bytes([255]) * 32,
                bytes([1]) + bytes(31),
                bytes([254]) + bytes([255]) * 31,
            ]
            index.merge_generation_delta(
                "g1", ((digest, {"n": i}) for i, digest in enumerate(values))
            )
            index.merge_generation_delta(
                "g2", [(values[0], {"n": 99}), (hash_of(4), {"n": 4})]
            )
            for i, digest in enumerate(values):
                self.assertEqual(index.lookup(digest), {"n": i})
                self.assertTrue(index.contains(digest))
            self.assertFalse(index.contains(hash_of(5)))
            for prefix in [0, 1, 254, 255]:
                self.assertEqual(len(list(index.iterate_bucket(prefix))), 1)
            self.assertEqual(index.db.execute("PRAGMA cache_size").fetchone()[0], -8192)
            self.assertEqual(index.db.execute("PRAGMA mmap_size").fetchone()[0], 0)
            self.assertEqual(
                index.db.execute("SELECT count(*) FROM hashes").fetchone()[0], 5
            )
            with self.assertRaises(ValueError):
                index.lookup("aa")

    def test_process_death_at_each_delta_boundary(self):
        for stage in [
            "delta_created",
            "delta_verified",
            "before_metadata_advance",
            "metadata_advanced",
        ]:
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "index.sqlite"
                child = mp.Process(target=index_crash, args=(str(path), stage))
                child.start()
                child.join(20)
                self.assertEqual(child.exitcode, 17)
                with ExactHashIndex(path) as index:
                    self.assertEqual(
                        index.contains(hash_of(0)), stage == "metadata_advanced"
                    )
                    index.merge_generation_delta(
                        "g",
                        (
                            (hash_of(i), {"unit": "u", "status": "planned"})
                            for i in range(2100)
                        ),
                    )
                    self.assertEqual(
                        index.db.execute("PRAGMA integrity_check").fetchone()[0], "ok"
                    )
                    self.assertEqual(
                        index.db.execute("SELECT count(*) FROM hashes").fetchone()[0],
                        2100,
                    )
                    self.assertTrue(index.contains(hash_of(2099)))


class PlanningTests(unittest.TestCase):
    def test_deterministic_zip_provenance_last_occurrence_and_failed_owner(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shard = root / "discovery/x.jsonl"
            entries = [
                candidate(1),
                candidate(2),
                candidate(1, 3, "inner.pdf"),
                {**candidate(1), "url": "https://last"},
                {"type": "candidate", "kind": "invalid", "reason": "bad"},
            ]
            write_candidates(shard, entries)
            first = plan_generation(root, 1, [shard], 1)
            docs = [d for name in unit_ids(first) for d in WorkUnit(root, name).documents()]
            self.assertEqual(first["source_occurrences"], 3)
            doc = next(d for d in docs if d["document_id"] == hash_of(1))
            self.assertEqual(
                [s["zip_member"] for s in doc["sources"]], [None, "inner.pdf"]
            )
            self.assertEqual(doc["sources"][0]["url"], "https://last")
            owner = next(
                u
                for u in (WorkUnit(root, name) for name in unit_ids(first))
                if any(d["document_id"] == hash_of(1) for d in u.documents())
            )
            from generation_plan import materialize_unit
            materialize_unit(root, owner.unit_id)
            owner.record(hash_of(1), "validation_failure")
            second_shard = root / "discovery/y.jsonl"
            write_candidates(second_shard, [candidate(1, 8, "late.pdf")])
            second = plan_generation(root, 2, [second_shard], 1)
            duplicate = WorkUnit(root, unit_ids(second)[0]).documents()[0]
            self.assertEqual(duplicate["duplicate_of_unit"], owner.unit_id)
            with previously_planned(root, 3) as history:
                self.assertEqual(
                    pdf_status(root, history.lookup(hash_of(1)), hash_of(1))["status"],
                    "retryable/reopenable",
                )
            owner.record(hash_of(1), "running")
            self.assertIn(hash_of(1), [d["document_id"] for d in owner.workable()])
            other = root / "other"
            write_candidates(other / "discovery/x.jsonl", entries)
            repeat = plan_generation(other, 1, [other / "discovery/x.jsonl"], 1)
            self.assertEqual(list(unit_ids(first)), list(unit_ids(repeat)))
            self.assertEqual(
                docs, [d for name in unit_ids(repeat) for d in WorkUnit(other, name).documents()]
            )

    def test_planner_process_death_visibility_and_recovery(self):
        for stage in [
            "pdf_delta_written",
            "plans_verified",
            "unit_plan_renamed",
            "plan_manifest_advanced",
            "pdf_index_advanced",
        ]:
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                shard = root / "discovery/x.jsonl"
                write_candidates(shard, (candidate(i) for i in range(5)))
                child = mp.Process(target=planner_crash, args=(folder, stage))
                child.start()
                child.join(20)
                self.assertEqual(child.exitcode, 17)
                self.assertEqual(list_units(root), [])
                self.assertFalse(any((root / "units").glob("*")))
                with previously_planned(root, 2) as history:
                    self.assertEqual(
                        history.contains(hash_of(0)),
                        stage
                        not in {
                            "pdf_delta_written",
                            "plans_verified",
                            "unit_plan_renamed",
                        },
                    )
                plan = plan_generation(root, 1, [shard], 2)
                self.assertEqual(plan["new_documents"], 5)
                self.assertEqual(sum(len(WorkUnit(root, name).documents()) for name in unit_ids(plan)), 5)
                self.assertFalse((root / "q3c-staging/plan-1").exists())

    def test_legacy_membership_does_not_decode_large_provenance(self):
        from work_units import read_plan_memberships

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plan.jsonl.gz"
            with gzip.open(path, "wt") as handle:
                handle.write(
                    '{"document_id":' + json.dumps(hash_of(1)) + ',"sources":['
                )
                for i in range(20000):
                    handle.write(
                        ("," if i else "")
                        + json.dumps(
                            {
                                "archive": "archive.warc",
                                "record_offset": i,
                                "url": "x" * 100,
                            }
                        )
                    )
                handle.write('],"duplicate_of_unit":"original"}\n')
            original = json.loads

            def bounded(value, *args, **kwargs):
                self.assertLess(len(value), 100)
                return original(value, *args, **kwargs)

            with patch("publication_manifest.json.loads", side_effect=bounded):
                self.assertEqual(
                    list(read_plan_memberships(path)),
                    [{"document_id": hash_of(1), "duplicate_of_unit": "original"}],
                )

    def test_corrupt_binary_delta_never_marks_import_complete(self):
        from work_units import sync_pdf_index

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shard = root / "discovery/x.jsonl"
            write_candidates(shard, [candidate(1), candidate(2)])
            manifest = plan_generation(root, 1, [shard], 1)
            (root / "plan/pdf-exact.sqlite").unlink()
            delta = root / "plan" / manifest["pdf_index_delta"]["file"]
            with delta.open("r+b") as handle:
                handle.seek(8)
                handle.write(b"broken")
            with self.assertRaises(ValueError):
                sync_pdf_index(root, 2)
            with ExactHashIndex(root / "plan/pdf-exact.sqlite") as index:
                self.assertFalse(index.complete("generation-0001"))
                self.assertFalse(index.contains(hash_of(1)))
                self.assertFalse(index.contains(hash_of(2)))

    def test_torn_tail_is_repaired_with_block_reads(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "lines"
            path.write_bytes(b"ok\n" + b"x" * 200000)
            truncate_torn_line(path)
            self.assertEqual(path.read_bytes(), b"ok\n")
            path.write_bytes(b"x" * 200000)
            truncate_torn_line(path)
            self.assertEqual(path.stat().st_size, 0)


class ManifestAndOwnershipTests(unittest.TestCase):
    def test_legacy_assets_are_streamed_away_and_other_fields_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "published.json"
            value = {
                "shards": [{"shard": "part-00000", "text": 'x,}\\"'}],
                "assets": {hash_of(i): "part.tar" for i in range(3000)},
                "count": 3000,
                "nested": {"a": [1, True, None]},
            }
            path.write_text(json.dumps(value))
            with patch.object(
                Path, "read_text", side_effect=AssertionError("whole file read")
            ):
                self.assertEqual(
                    load_publication_manifest(path),
                    {k: v for k, v in value.items() if k != "assets"},
                )
            for text in ['{"shards":[]', '{"shards":[],}', '{"shards":[]} rubbish']:
                path.write_text(text)
                with self.assertRaises(ValueError):
                    load_publication_manifest(path)

    def test_kernel_lock_blocks_competitor_and_releases_after_death(self):
        with tempfile.TemporaryDirectory() as folder:
            ready, release, acquired = mp.Event(), mp.Event(), mp.Event()
            first = mp.Process(target=hold_lock, args=(folder, ready, release))
            first.start()
            self.assertTrue(ready.wait(5))
            second = mp.Process(target=enter_lock, args=(folder, acquired))
            second.start()
            self.assertFalse(acquired.wait(0.2))
            first.terminate()
            first.join(5)
            self.assertTrue(acquired.wait(5))
            second.join(5)
            self.assertEqual(second.exitcode, 0)
            self.assertTrue((Path(folder) / ".publisher.lock").exists())


class StreamingPublisherTests(unittest.TestCase):
    def test_completed_document_recovers_interrupted_scratch_deletion(self):
        from resource_admission import Admission
        from unit_runner import run_commit
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            unit, ids = fixtures.CommitAndPublishTests().prepare(root, 1)
            child = mp.Process(target=commit_cleanup_crash, args=(root,))
            child.start()
            child.join(20)
            if child.is_alive():
                child.terminate(); child.join(5)
                self.fail('Commit cleanup did not reach the crash boundary')
            self.assertEqual(child.exitcode, 17)
            self.assertEqual(unit.states()[ids[0]]['state'], 'complete')
            self.assertFalse((unit.scratch / ids[0]).exists())
            self.assertIn('write_in_progress', Admission(root).read_state()['active'][ids[0]])
            result = run_commit(unit)
            self.assertEqual(result['committed'], 0)  # Reconcile, never duplicate.
            self.assertTrue(unit.is_committed())
            self.assertNotIn(ids[0], Admission(root).read_state()['active'])
            segments = list((unit.folder / 'segments').glob('seg-*.json'))
            self.assertEqual(len(segments), 1)
            manifest = json.loads(segments[0].read_text())
            output.verify_documents(unit.folder / 'segments' / manifest['documents_file'], ids)
            output.verify_tar(unit.folder / 'segments' / manifest['tar_file'], manifest['asset_index'])

    def fixture(self, root, n=3):
        from unit_runner import run_commit

        fixture = fixtures.CommitAndPublishTests()
        unit, ids = fixture.prepare(root, n)
        run_commit(unit, segment_size=1)
        commit = json.loads((unit.folder / "commit.json").read_text())
        return (
            unit,
            [(unit.unit_id, unit.folder / "segments", s) for s in commit["segments"]],
            ids,
        )

    def test_publication_tar_batches_keep_sqlite_allowances_independent(self):
        import resource_admission as admission
        from resource_accounting import operation
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            unit = WorkUnit(root, 'g0001-u00000')
            write_atomic(unit.folder / 'plan.jsonl.gz', gzip.compress(
                (json.dumps({'document_id': hash_of(0), 'sources': []}) + '\n').encode()))
            admission.Admission(root).admit(unit)
            source = unit.folder / 'segments/source.tar'
            members = {}
            for i in range(260):
                data = str(i).encode() * 400
                members['images/' + hashlib.sha256(data).hexdigest() + '.bin'] = data
            index = output.write_tar(source, members)
            provenance = source.with_suffix('.parquet')
            output.write_parquet(provenance, [], output.PROVENANCE_SCHEMA)
            descriptor = dict(tar_file=source.name, asset_index=index + [index[0]],
                              documents_file=None, provenance_file=provenance.name)
            target = root / 'dataset/assets/part-00000.tar.partial'
            operations, writes, metadata = [], [], []
            real_write = admission.ChargedFile.write
            real_flush = PublicationAssetIndex.flush_assets
            def transaction(controller, path, *args, **kwargs):
                if path == target:
                    operations.append(path)
                return operation(controller, path, *args, **kwargs)
            def write(handle, data):
                if handle.path == target:
                    writes.append(len(data))
                return real_write(handle, data)
            def flush(current):
                if current._assets:
                    self.assertIsNone(getattr(admission._local, 'root', None))
                    metadata.append(True)
                return real_flush(current)
            with patch('resource_accounting.operation', transaction), patch.object(
                    admission.ChargedFile, 'write', write), patch.object(
                    PublicationAssetIndex, 'flush_assets', flush):
                result = output.publish_shard(root / 'dataset', 'part-00000',
                    [(unit.unit_id, source.parent, descriptor)])
            self.assertEqual(len(operations), 2 + 3)  # open, three batches, EOF
            self.assertGreater(len(writes), 500)
            self.assertTrue(metadata)
            self.assertEqual(result['assets'], 260)
            final = target.with_suffix('')
            self.assertEqual(final.read_bytes(), source.read_bytes())
            published_index = list(output.parquet_rows(final.with_suffix('.index.parquet')))
            self.assertEqual(published_index, sorted(index, key=lambda item: item['sha256']))
            output.verify_tar(final, published_index)

    def test_publication_tar_still_enforces_cumulative_artifact_limit(self):
        from resource_admission import Admission, ResourcePaused
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            limit = 8 * 1024 * 1024
            Admission(root).configure({'max_artifact_bytes': limit})
            source = root / 'input/source.tar'
            data = b'x' * limit
            digest = hashlib.sha256(data).hexdigest()
            index = output.write_tar(source, {'images/' + digest + '.bin': data})
            provenance = source.with_suffix('.parquet')
            output.write_parquet(provenance, [], output.PROVENANCE_SCHEMA)
            descriptor = dict(tar_file=source.name, asset_index=index,
                              documents_file=None, provenance_file=provenance.name)
            with self.assertRaises(ResourcePaused) as caught:
                output.publish_shard(root / 'dataset', 'part-00000',
                    [('input', source.parent, descriptor)])
            self.assertEqual(caught.exception.detail['reason'], 'oversized_artifact')
            self.assertFalse((root / 'dataset/assets/part-00000.tar').exists())
            partial = root / 'dataset/assets/part-00000.tar.partial'
            self.assertLessEqual(partial.stat().st_size, limit)
            self.assertFalse(load_publication_manifest(root / 'dataset/published.json')['shards'])
            state = json.loads((root / 'admission.json').read_text())
            self.assertNotIn('write_in_progress', state['accounting']['system'])

    def test_bounded_batches_reuse_suffix_and_canonical_parity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            unit, entries, ids = self.fixture(root)
            before = [
                r
                for _, p, s in entries
                for r in output.parquet_rows(p / s["documents_file"])
            ]
            with patch.object(
                pq, "read_table", side_effect=AssertionError("whole parquet read")
            ), patch.object(
                output, "read_asset", side_effect=AssertionError("whole asset read")
            ):
                result = output.publish_shard(
                    root / "dataset", "part-00000", entries, batch_size=1
                )
            self.assertEqual(result["assets"], 1)
            parquet = pq.ParquetFile(root / "dataset/documents/part-00000.parquet")
            self.assertEqual(parquet.metadata.num_row_groups, 3)
            self.assertEqual(
                [parquet.metadata.row_group(i).num_rows for i in range(3)], [1] * 3
            )
            after = list(
                output.parquet_rows(root / "dataset/documents/part-00000.parquet")
            )
            for old, new in zip(before, after):
                d1 = output.row_to_document(old)
                d2 = output.row_to_document(new)
                for visual in d1["visuals"]:
                    if visual.get("asset"):
                        visual["asset"]["tar_shard"] = "part-00000.tar"
                self.assertEqual(d1, d2)
            write_json(root / "dataset/published.json", {"shards": [result]})
            result2 = output.publish_shard(
                root / "dataset", "part-00001", entries, batch_size=2
            )
            self.assertEqual(result2["assets"], 0)
            for row in output.parquet_rows(
                root / "dataset/documents/part-00001.parquet"
            ):
                self.assertEqual(row["assets"][0]["tar_shard"], "part-00000.tar")
            self.assertNotIn(
                "assets", load_publication_manifest(root / "dataset/published.json")
            )
            with self.assertRaises(ValueError):
                output.publish_shard(root / "dataset", "part-00000", entries)

    def test_identical_bytes_with_different_suffix_reuse_first_member(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _, entries, _ = self.fixture(root, 1)
            first = output.publish_shard(root / "dataset", "part-00000", entries)
            write_json(root / "dataset/published.json", {"shards": [first]})
            _, source, segment = entries[0]
            item = segment["asset_index"][0]
            data = output.read_asset(source / segment["tar_file"], item["tar_member"])
            member = "images/" + item["sha256"] + ".bin"
            replacement = root / "suffix"
            replacement.mkdir()
            index = output.write_tar(replacement / "source.tar", {member: data})
            row = next(output.parquet_rows(source / segment["documents_file"]))
            for asset in row["assets"]:
                asset["tar_member"] = member
            visuals = json.loads(row["visuals_json"])
            for visual in visuals:
                if visual.get("asset"):
                    visual["asset"]["tar_member"] = member
            row["visuals_json"] = json.dumps(visuals)
            output.write_parquet(
                replacement / "source.parquet", [row], output.DOCUMENT_SCHEMA
            )
            output.write_parquet(
                replacement / "provenance.parquet", [], output.PROVENANCE_SCHEMA
            )
            descriptor = {
                "segment": "suffix",
                "documents_file": "source.parquet",
                "provenance_file": "provenance.parquet",
                "tar_file": "source.tar",
                "asset_index": index,
            }
            second = output.publish_shard(
                root / "dataset", "part-00001", [("suffix", replacement, descriptor)]
            )
            self.assertEqual(second["assets"], 0)
            result = next(
                output.parquet_rows(root / "dataset/documents/part-00001.parquet")
            )
            self.assertEqual(result["assets"][0]["tar_member"], item["tar_member"])
            self.assertEqual(result["assets"][0]["tar_shard"], "part-00000.tar")

    def test_mixed_historical_and_new_images(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _, entries, _ = self.fixture(root, 3)
            first = output.publish_shard(root / "dataset", "part-00000", entries[:1])
            write_json(root / "dataset/published.json", {"shards": [first]})
            _, source, segment = entries[2]
            item = segment["asset_index"][0]
            data = (
                output.read_asset(source / segment["tar_file"], item["tar_member"])
                + b"new"
            )
            sha = hashlib.sha256(data).hexdigest()
            member = "images/" + sha + ".png"
            segment["asset_index"] = output.write_tar(
                source / segment["tar_file"], {member: data}
            )
            row = next(output.parquet_rows(source / segment["documents_file"]))
            fields = {"sha256": sha, "tar_member": member, "size_bytes": len(data)}
            for asset in row["assets"]:
                asset.update(fields)
            visuals = json.loads(row["visuals_json"])
            for visual in visuals:
                if visual.get("asset"):
                    visual["asset"].update(fields)
            row["visuals_json"] = json.dumps(visuals)
            output.write_parquet(
                source / segment["documents_file"], [row], output.DOCUMENT_SCHEMA
            )
            second = output.publish_shard(root / "dataset", "part-00001", entries[1:])
            self.assertEqual(second["assets"], 1)
            rows = list(
                output.parquet_rows(root / "dataset/documents/part-00001.parquet")
            )
            self.assertEqual(
                [row["assets"][0]["tar_shard"] for row in rows],
                ["part-00000.tar", "part-00001.tar"],
            )
            output.verify_tar(
                root / "dataset/assets/part-00001.tar",
                output.parquet_rows(root / "dataset/assets/part-00001.index.parquet"),
            )

    def test_pax_member_verification_is_bounded(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "assets.tar"
            data = b"encoded image bytes"
            member = "images/" + hashlib.sha256(data).hexdigest() + "." + "é" * 80
            index = output.write_tar(path, {member: data})
            output.verify_tar(path, iter(index))
            self.assertEqual(output.read_asset(path, member), data)

    def test_missing_or_corrupt_image_prevents_durable_publication(self):
        for corruption in ["bytes", "reference"]:
            with self.subTest(
                corruption=corruption
            ), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                _, entries, _ = self.fixture(root, 1)
                _, source, segment = entries[0]
                if corruption == "bytes":
                    with (source / segment["tar_file"]).open("r+b") as handle:
                        handle.seek(segment["asset_index"][0]["offset_data"])
                        handle.write(b"broken")
                else:
                    row = next(output.parquet_rows(source / segment["documents_file"]))
                    row["assets"][0]["sha256"] = hash_of(999)
                    output.write_parquet(
                        source / segment["documents_file"],
                        [row],
                        output.DOCUMENT_SCHEMA,
                    )
                with self.assertRaises(ValueError):
                    output.publish_shard(root / "dataset", "part-00000", entries)
                self.assertFalse((root / "dataset/published.json").exists())
                self.assertFalse(
                    (root / "dataset/documents/part-00000.parquet").exists()
                )

    def test_process_death_at_all_output_stages_restarts_without_false_history(self):
        for stage in [
            "tar_asset_written",
            "tar_complete",
            "parquet_complete",
            "outputs_verified",
            "outputs_renamed",
        ]:
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                _, entries, _ = self.fixture(root, 2)
                child = mp.Process(
                    target=publisher_crash, args=(folder, entries, stage)
                )
                child.start()
                child.join(20)
                self.assertEqual(child.exitcode, 17)
                self.assertFalse((root / "dataset/published.json").exists())
                with output.sync_image_index(
                    root / "dataset", {"shards": []}
                ) as history:
                    self.assertEqual(
                        history.db.execute("SELECT count(*) FROM hashes").fetchone()[0],
                        0,
                    )
                result = output.publish_shard(
                    root / "dataset", "part-00000", entries, batch_size=1
                )
                self.assertEqual(result["assets"], 1)
                index = list(
                    output.parquet_rows(
                        root / "dataset/assets/part-00000.index.parquet"
                    )
                )
                output.verify_tar(root / "dataset/assets/part-00000.tar", index)

    def test_restart_discards_unpublished_outputs_before_allocating(self):
        from dataset_output import sync_image_index

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root, 2)
            paths = [
                root / "dataset/assets/part-00000.tar",
                root / "dataset/documents/part-00000.parquet.partial",
            ]
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"orphan")
            first_call = True

            def checked_sync(*args, **kwargs):
                nonlocal first_call
                if first_call:
                    self.assertTrue(all(not path.exists() for path in paths))
                    first_call = False
                return sync_image_index(*args, **kwargs)

            with patch("dataset_output.sync_image_index", side_effect=checked_sync):
                publisher_command(folder)
            self.assertEqual(
                len(
                    load_publication_manifest(root / "dataset/published.json")["shards"]
                ),
                1,
            )

    def test_manifest_crash_before_and_after_visibility(self):
        from warc_pipeline import _publish

        for after in [False, True]:
            with self.subTest(after=after), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                _, entries, _ = self.fixture(root, 2)
                manifest = {"shards": []}
                real = write_json

                def interrupted(path, value):
                    if after:
                        real(path, value)
                    raise RuntimeError("crash")

                with patch("warc_pipeline.write_json", side_effect=interrupted):
                    with self.assertRaises(RuntimeError):
                        _publish(
                            root / "dataset",
                            manifest,
                            root / "dataset/published.json",
                            entries,
                            output.publish_shard,
                        )
                publisher_command(folder)
                durable = load_publication_manifest(root / "dataset/published.json")
                self.assertEqual(len(durable["shards"]), 1)
                self.assertEqual(durable["shards"][0]["documents"], 2)
                self.assertEqual(durable["shards"][0]["assets"], 1)

    def test_crash_during_image_import_after_manifest_is_recovered(self):
        from exact_hash_index import ImageHashIndex
        from warc_pipeline import _publish

        for stage in [
            "delta_created",
            "delta_verified",
            "before_metadata_advance",
            "metadata_advanced",
        ]:
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                _, entries, _ = self.fixture(root, 1)
                original = ImageHashIndex.merge_generation_delta

                def fail(index, name, records, checkpoint=lambda here: None):
                    def interrupted(here):
                        if here == stage:
                            raise RuntimeError("injected image import crash")

                    return original(index, name, records, interrupted)

                with patch.object(ImageHashIndex, "merge_generation_delta", fail):
                    with self.assertRaises(RuntimeError):
                        _publish(
                            root / "dataset",
                            {"shards": []},
                            root / "dataset/published.json",
                            entries,
                            output.publish_shard,
                        )
                publisher_command(folder)
                durable = load_publication_manifest(root / "dataset/published.json")
                self.assertEqual(len(durable["shards"]), 1)
                with output.sync_image_index(root / "dataset", durable) as history:
                    self.assertEqual(
                        history.db.execute("SELECT count(*) FROM hashes").fetchone()[0],
                        1,
                    )
                output.verify_tar(
                    root / "dataset/assets/part-00000.tar",
                    output.parquet_rows(
                        root / "dataset/assets/part-00000.index.parquet"
                    ),
                )

    def test_two_publishers_write_one_shard(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root, 3)
            children = [
                mp.Process(target=publisher_command, args=(folder,)) for _ in range(2)
            ]
            for child in children:
                child.start()
            for child in children:
                child.join(30)
                self.assertEqual(child.exitcode, 0)
            manifest = load_publication_manifest(root / "dataset/published.json")
            self.assertEqual(len(manifest["shards"]), 1)
            self.assertEqual(manifest["shards"][0]["documents"], 3)
            with output.sync_image_index(root / "dataset", manifest) as index:
                self.assertEqual(
                    index.db.execute("SELECT count(*) FROM hashes").fetchone()[0], 1
                )
            output.verify_tar(
                root / "dataset/assets/part-00000.tar",
                output.parquet_rows(root / "dataset/assets/part-00000.index.parquet"),
            )


if __name__ == "__main__":
    unittest.main()
