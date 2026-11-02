"""Tests for the S1 WARC -> work unit -> Parquet/TAR path (needs warcio and pyarrow)."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import shutil
import sys
import unittest
import uuid
import zipfile
from contextlib import contextmanager
from pathlib import Path

FINAL = Path(__file__).parent
sys.path.insert(0, str(FINAL))

try:
    import pyarrow.parquet as pq
    from warcio.statusandheaders import StatusAndHeaders
    from warcio.warcwriter import WARCWriter
except ImportError:  # pragma: no cover - environment without S1 libraries
    pq = None

import work_units as UNITS  # noqa: E402
from test_canonical_document import write_finalize_fixture  # noqa: E402


def pdf_bytes(label: str) -> bytes:
    return b"%PDF-1.4\n% " + label.encode() + b"\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"


def zip_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def write_warc(path: Path, payloads: list[tuple[str, bytes, str]]) -> None:
    with path.open("wb") as output:
        writer = WARCWriter(output, gzip=True)
        for url, payload, content_type in payloads:
            headers = StatusAndHeaders("200 OK", [("Content-Type", content_type)], protocol="HTTP/1.0")
            writer.write_record(writer.create_warc_record(url, "response", payload=io.BytesIO(payload),
                                                          http_headers=headers))


@contextmanager
def workspace():
    root = Path("outputs/test-temp") / f"s1-{uuid.uuid4().hex[:8]}"
    (root / "archives").mkdir(parents=True)
    try:
        yield root.resolve()
    finally:
        shutil.rmtree(root, ignore_errors=True)


@unittest.skipIf(pq is None, "warcio/pyarrow are not installed")
class DiscoveryAndPlanningTests(unittest.TestCase):
    def build(self, root: Path) -> Path:
        shared = pdf_bytes("shared")
        archive = root / "archives" / "dir_0001"
        archive.mkdir()
        write_warc(archive / "a.warc.gz", [
            ("http://x/a.pdf", shared, "application/pdf"),
            ("http://x/page.html", b"<html>not a pdf</html>", "text/html"),
            ("http://x/bundle.pdf", zip_bytes({"docs/inner.pdf": pdf_bytes("inner"),
                                               "../evil.pdf": pdf_bytes("evil"),
                                               "copy.pdf": shared, "readme.txt": b"x"}), "application/pdf"),
        ])
        write_warc(archive / "b.warc.gz", [("http://y/again.pdf", shared, "application/octet-stream")])
        return archive

    def test_duplicates_zip_members_traversal_and_materialization(self) -> None:
        import warc_sources as SOURCES

        with workspace() as root:
            archive = self.build(root)
            before = {path.name: (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
                      for path in archive.iterdir()}
            state = root / "state"
            shard = state / "discovery" / "t" / "dir_0001.jsonl"
            counts = SOURCES.discover_into_shard(SOURCES.list_archives(archive), shard, [root / "archives"])
            self.assertEqual(counts["archives"], 2)
            again = SOURCES.discover_into_shard(SOURCES.list_archives(archive), shard, [root / "archives"])
            self.assertEqual(again["skipped"], 2)
            manifest = UNITS.plan_generation(state, 1, [shard], unit_size=2)
            self.assertEqual(manifest["unique_documents"], 2)
            self.assertEqual(manifest["source_occurrences"], 4)
            self.assertEqual(manifest["rejected_candidates"], 1)
            documents = {d["document_id"]: d for unit in UNITS.unit_ids(manifest)
                         for d in UNITS.WorkUnit(state, unit).documents()}
            shared_id = hashlib.sha256(pdf_bytes("shared")).hexdigest()
            sources = documents[shared_id]["sources"]
            self.assertEqual(len(sources), 3)
            self.assertEqual({s["zip_member"] for s in sources}, {None, "copy.pdf"})
            inner = documents[hashlib.sha256(pdf_bytes("inner")).hexdigest()]
            self.assertEqual(inner["sources"][0]["zip_member"], "docs/inner.pdf")
            target = state / "scratch" / "inner.pdf"
            SOURCES.materialize(inner["sources"][0], target)
            self.assertEqual(target.read_bytes(), pdf_bytes("inner"))
            with self.assertRaises(ValueError):
                SOURCES.ensure_outside(archive / "x.jsonl", [root / "archives"])
            after = {path.name: (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
                     for path in archive.iterdir()}
            self.assertEqual(before, after)

            later = state / "discovery" / "t" / "dir_0002.jsonl"
            archive_two = root / "archives" / "dir_0002"
            archive_two.mkdir()
            write_warc(archive_two / "c.warc.gz", [("http://z/late.pdf", pdf_bytes("shared"), "application/pdf")])
            SOURCES.discover_into_shard(SOURCES.list_archives(archive_two), later, [root / "archives"])
            second = UNITS.plan_generation(state, 2, [later], unit_size=2)
            self.assertEqual(second["duplicates_of_earlier_generations"], 1)
            duplicate = UNITS.WorkUnit(state, UNITS.unit_ids(second)[0]).documents()[0]
            self.assertIn(duplicate["duplicate_of_unit"], UNITS.unit_ids(manifest))


class JournalAndLeaseTests(unittest.TestCase):
    def test_torn_journal_tail_and_retry_limits(self) -> None:
        with workspace() as root:
            unit = UNITS.WorkUnit(root, "g0001-u00000")
            plan = "".join(json.dumps({"document_id": f"d{i}", "sources": []}) + "\n" for i in range(3))
            UNITS.write_atomic(unit.folder / "plan.jsonl.gz", gzip.compress(plan.encode()))
            unit.record("d0", "complete")
            for _ in range(UNITS.DEFAULT_MAX_ATTEMPTS):
                unit.record("d1", "transient_failure")
            with unit.journal_path.open("a") as handle:
                handle.write('{"doc": "d2", "sta')
            self.assertEqual([d["document_id"] for d in unit.workable()], ["d2"])
            unit.record("d2", "running", stage="extracted")
            self.assertEqual(unit.states()["d2"]["stage"], "extracted")
            self.assertEqual(unit.summary(), {"complete": 1, "transient_failure": 1, "running": 1})

    def test_retry_requeues_terminal_failures_and_clears_scratch(self) -> None:
        import argparse

        import warc_pipeline

        with workspace() as root:
            unit = UNITS.WorkUnit(root, "g0001-u00000")
            plan = "".join(json.dumps({"document_id": f"d{i}", "sources": []}) + "\n" for i in range(3))
            UNITS.write_atomic(unit.folder / "plan.jsonl.gz", gzip.compress(plan.encode()))
            unit.record("d0", "complete")
            unit.record("d1", "extraction_failure", error="truncated")
            unit.record("d2", "validation_failure")
            (unit.scratch / "d1").mkdir(parents=True)
            (unit.scratch / "d1" / "partial.json").write_text("{}")
            from resource_admission import Admission
            Admission(root).admit(unit)
            UNITS.append_jsonl(unit.folder / "models" / "granite.tasks.jsonl", [
                {"key": "d1:granite:1:1", "doc": "d1", "task": {}}, {"key": "d0:granite:1:1", "doc": "d0", "task": {}}])
            UNITS.append_jsonl(unit.folder / "models" / "granite.results.jsonl", [
                {"key": "d1:granite:1:1", "doc": "d1", "attempt": 1, "final": True, "status": "success"},
                {"key": "d0:granite:1:1", "doc": "d0", "attempt": 1, "final": True, "status": "success"}])
            warc_pipeline.command_retry(argparse.Namespace(
                root=str(root), unit=None, states=["extraction_failure"], reason="fix", reopen=False))
            self.assertEqual([d["document_id"] for d in unit.workable()], ["d1"])
            self.assertEqual(unit.states()["d1"]["retry_of"], "extraction_failure")
            self.assertFalse((unit.scratch / "d1").exists())
            self.assertEqual(unit.states()["d2"]["state"], "validation_failure")
            import unit_runner
            results = unit_runner._model_results(unit, "granite")
            self.assertFalse(results["d1:granite:1:1"]["final"])
            self.assertTrue(results["d0:granite:1:1"]["final"])

    def test_chandra_final_results_are_never_retried(self) -> None:
        from unittest import mock

        import unit_runner

        with workspace() as root:
            unit = UNITS.WorkUnit(root, "g0001-u00000")
            plan = ''.join(json.dumps({'document_id':f'd{i}','sources':[]})+'\n' for i in range(3))
            UNITS.write_atomic(unit.folder/'plan.jsonl.gz',gzip.compress(plan.encode()))
            from resource_admission import Admission
            Admission(root).admit(unit)
            tasks = [{"key": f"d{i}:chandra:1:0", "doc": f"d{i}", "task": {}} for i in range(3)]
            UNITS.append_jsonl(unit.folder / "models" / "chandra.tasks.jsonl", tasks)
            UNITS.append_jsonl(unit.folder / "models" / "chandra.results.jsonl", [
                {"key": "d0:chandra:1:0", "doc": "d0", "attempt": 1, "final": True, "status": "success"},
                {"key": "d1:chandra:1:0", "doc": "d1", "attempt": 1, "final": True, "status": "failed"},
            ])
            calls = []

            def fake(item, endpoint, model_id):
                calls.append(item["key"])
                return {"status": "success", "error": None}

            with mock.patch.object(unit_runner, "_run_chandra_task", fake):
                unit_runner.run_models(unit, "chandra", "http://x/v1/chat/completions", "m", 2)
                self.assertEqual(calls, ["d2:chandra:1:0"])
                calls.clear()
                unit_runner.run_models(unit, "chandra", "http://x/v1/chat/completions", "m", 2, retry_failed=True)
                self.assertEqual(calls, [])
            latest = unit_runner._model_results(unit, "chandra")
            self.assertEqual({key: value["status"] for key, value in latest.items()},
                             {t["key"]: "failed" if t["doc"] == "d1" else "success" for t in tasks})
            self.assertEqual(latest["d1:chandra:1:0"]["attempt"], 1)

    def test_lease_is_exclusive_and_stale_lease_is_taken_over(self) -> None:
        import os

        with workspace() as root:
            unit = UNITS.WorkUnit(root, "u")
            first = unit.lease(owner="a")
            first.acquire()
            with self.assertRaises(RuntimeError):
                unit.lease(owner="b").acquire()
            first.release()
            stale = unit.lease(owner="c", seconds=1)
            stale.acquire()
            stale._stop.set()
            old = unit.folder / "lease.json"
            os.utime(old, (0, 0))
            takeover = unit.lease(owner="d", seconds=1)
            takeover.acquire()
            self.assertEqual(json.loads(old.read_text())["owner"], "d")
            takeover.release()


@unittest.skipIf(pq is None, "warcio/pyarrow are not installed")
class CommitAndPublishTests(unittest.TestCase):
    def prepare(self, root: Path, count: int) -> tuple[UNITS.WorkUnit, list[str]]:
        unit = UNITS.WorkUnit(root, "g0001-u00000")
        ids = []
        plan = []
        for index in range(count):
            folder = root / "staging" / str(index)
            folder.mkdir(mode=0o700, parents=True)
            write_finalize_fixture(folder)
            (folder / "source.pdf").write_bytes(pdf_bytes(f"doc{index}"))
            document_id = hashlib.sha256(pdf_bytes(f"doc{index}")).hexdigest()
            target = unit.scratch / document_id
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            shutil.move(folder, target)
            manifest = json.loads((target / "routing_manifest.json").read_text())
            manifest["source_pdf"] = str(target / "source.pdf")
            manifest["pages"][0]["pictures"][0].update(
                classification={"top_class": "photograph"}, image_file=str(target / "assets" / "p.png"))
            (target / "assets").mkdir(exist_ok=True)
            (target / "assets" / "p.png").write_bytes(b"\x89PNG same image")
            (target / "routing_manifest.json").write_text(json.dumps(manifest))
            ids.append(document_id)
            plan.append({"document_id": document_id, "sources": [{
                "archive": f"/archives/w{index}.warc.gz", "record_offset": 10 * index, "record_id": None,
                "url": f"http://x/{index}.pdf", "content_type": "application/pdf", "record_date": None,
                "filename": f"{index}.pdf", "zip_member": None, "size_bytes": 1, "sha256": document_id}]})
        UNITS.write_atomic(unit.folder / "plan.jsonl.gz",
                           gzip.compress("".join(json.dumps(p) + "\n" for p in plan).encode()))
        from resource_admission import Admission
        Admission(root).admit(unit)
        unit.record_many((document_id, "running", {"stage": "extracted"}) for document_id in ids)
        return unit, ids

    def test_commit_requires_every_planned_model_final(self) -> None:
        import unit_runner as RUNNER
        with workspace() as root:
            unit, ids = self.prepare(root, 1)
            doc = ids[0]
            keys = [f"{doc}:granite:28:1", f"{doc}:granite:29:1"]
            UNITS.append_jsonl(unit.folder / 'models/granite.tasks.jsonl',
                              [{'key': key, 'doc': doc, 'task': {}} for key in keys])
            for entries in ([], [{'key': keys[0], 'doc': doc, 'final': True}],
                            [{'key': keys[1], 'doc': doc, 'final': False}]):
                if entries:
                    UNITS.append_jsonl(unit.folder / 'models/granite.results.jsonl', entries)
                self.assertEqual(RUNNER.run_commit(unit)['committed'], 0)
                self.assertTrue((unit.scratch / doc).exists())
                self.assertFalse(list((unit.folder / 'segments').glob('*.parquet')))
            UNITS.append_jsonl(unit.folder / 'models/granite.results.jsonl',
                              [{'key': keys[1], 'doc': doc, 'final': True, 'status': 'failed'}])
            # Terminal model failure is final, independently of content quality.
            self.assertEqual(RUNNER.run_commit(unit)['committed'], 1)

    def test_q2_evidence_survives_commit_cleanup(self) -> None:
        import content_coverage as COVERAGE
        import dataset_output as OUTPUT
        import unit_runner as RUNNER

        with workspace() as root:
            unit, ids = self.prepare(root, 1)
            did = ids[0]
            folder = unit.scratch / did
            path = folder / "routing_manifest.json"
            manifest = json.loads(path.read_text())
            page = manifest["pages"][0]
            page["routes"] = ["chandra_pending"]
            picture = page["pictures"][0]
            picture.update(granite_task_type="chart", granite_output_folder=str(folder / "charts/v"))
            picture["classification"] = {"top_class": "flow_chart", "granite_task_type": "chart"}
            path.write_text(json.dumps(manifest))
            result = {"status": "failed", "output_quality": "complete", "attempts": [
                {"status": "request_failure", "error": "URLError: connection refused", "retryable": True}]}
            chandra = folder / "chandra/page_001"
            chandra.mkdir(parents=True)
            (chandra / "result.json").write_text(json.dumps(result))
            metadata = {"schema_version": "picture-result-2.1", "status": "success", "task_type": "chart",
                        "prompt_versions": ["granite-chart-csv-1", "granite-chart-summary-2"],
                        "response_language_validation": {"publishable": True},
                        "output_quality": "partial", "output_warnings": [
                            {"code": "chart_csv_rejected", "detail": "Chart CSV requires a nonempty header"}]}
            granite = folder / "charts/v"
            granite.mkdir(parents=True)
            (granite / "granite_metadata.json").write_text(json.dumps(metadata))
            (granite / "chart_summary.txt").write_text("The process moves from preparation to production.")
            for kind, value in (("chandra", result), ("granite", metadata)):
                key = f"{did}:{kind}:1:{0 if kind == 'chandra' else 1}"
                UNITS.append_jsonl(unit.folder / "models" / f"{kind}.tasks.jsonl", [{"key": key, "doc": did, "task": {}}])
                UNITS.append_jsonl(unit.folder / "models" / f"{kind}.results.jsonl", [{"key": key, "doc": did,
                    "status": value["status"], "final": True, "evidence": COVERAGE.compact_model_evidence(value, kind)}])
            self.assertEqual(RUNNER.run_commit(unit)["committed"], 1)
            self.assertFalse(unit.scratch.exists())
            row = pq.read_table(unit.folder / "segments/seg-00000.parquet").to_pylist()[0]
            document = OUTPUT.row_to_document(row)
            self.assertNotIn("preparation to production", document["training_text"])
            self.assertIn("preparation to production", document["visuals"][0]["description"]["summary"])
            self.assertEqual(document["visuals"][0]["representation"]["description_status"], "complete")
            self.assertFalse(document["visuals"][0]["representation"]["description_serialized"])
            self.assertEqual(document["training_text_metadata"]["visual_descriptions_used"], 0)
            self.assertEqual(document["visuals"][0]["representation"]["structured_data_status"], "invalid")
            self.assertEqual(document["visuals"][0]["granite"]["evidence"]["warnings"][0]["code"], "chart_csv_rejected")
            self.assertEqual(document["pages"][0]["chandra"]["evidence"]["error_category"], "infrastructure")
            self.assertEqual(document["pages"][0]["chandra"]["fallback_source"], "docling_fallback")
            self.assertEqual(document["coverage"]["structural_status"], "valid")

    def test_commit_verifies_segments_cleans_scratch_and_publishes(self) -> None:
        import dataset_output as OUTPUT
        import unit_runner as RUNNER

        with workspace() as root:
            unit, ids = self.prepare(root, 3)
            result = RUNNER.run_commit(unit, segment_size=2)
            self.assertEqual(result["committed"], 3)
            self.assertTrue(unit.is_committed())
            self.assertFalse(unit.scratch.exists())
            segments = sorted((unit.folder / "segments").glob("seg-*.parquet"))
            self.assertEqual(len([s for s in segments if "provenance" not in s.name]), 2)
            rows = pq.read_table(unit.folder / "segments" / "seg-00000.parquet").to_pylist()
            document = OUTPUT.row_to_document(rows[0])
            self.assertEqual(document["document_id"], rows[0]["document_id"])
            asset = document["visuals"][0]["asset"]
            data = OUTPUT.read_asset(unit.folder / "segments" / "seg-00000.tar", asset["tar_member"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), asset["sha256"])
            self.assertNotIn("image_file", document["visuals"][0])
            self.assertTrue(document["source_occurrences"][0]["path"].startswith("/archives/"))

            dataset = root / "dataset"
            commit = json.loads((unit.folder / "commit.json").read_text())
            entries = [(unit.unit_id, unit.folder / "segments", segment) for segment in commit["segments"]]
            known: dict[str, str] = {}
            shard = OUTPUT.publish_shard(dataset, "part-00000", entries, known)
            self.assertEqual(shard["documents"], 3)
            self.assertEqual(shard["assets"], 1)
            published = pq.read_table(dataset / "documents" / "part-00000.parquet").to_pylist()
            OUTPUT.verify_documents(dataset / "documents" / "part-00000.parquet", ids)
            for row in published:
                member = row["assets"][0]
                self.assertEqual(member["tar_shard"], "part-00000.tar")
                data = OUTPUT.read_asset(dataset / "assets" / member["tar_shard"], member["tar_member"])
                self.assertEqual(hashlib.sha256(data).hexdigest(), member["sha256"])

    def test_reopened_unit_publishes_only_new_segments(self) -> None:
        import argparse

        import unit_runner as RUNNER
        import warc_pipeline

        with workspace() as root:
            unit, ids = self.prepare(root, 3)
            broken = unit.scratch / ids[2]
            saved = root / "saved"
            shutil.copytree(broken, saved)
            (broken / "routing_manifest.json").unlink()
            RUNNER.run_commit(unit, segment_size=10)
            self.assertEqual(unit.summary(), {"complete": 2, "validation_failure": 1})
            publish = argparse.Namespace(root=str(root), target_documents=25000, flush=True)
            warc_pipeline.command_publish(publish)
            self.assertTrue((unit.folder / "segments" / "seg-00000.json").exists())
            self.assertFalse((unit.folder / "segments" / "seg-00000.parquet").exists())

            warc_pipeline.command_retry(argparse.Namespace(
                root=str(root), unit=None, states=["validation_failure"], reason="fix", reopen=True))
            self.assertFalse(unit.is_committed())
            shutil.copytree(saved, broken)  # stands in for the CPU/model stages rerunning
            unit.record(ids[2], "running", stage="extracted")
            RUNNER.run_commit(unit, segment_size=10)
            self.assertEqual(unit.summary(), {"complete": 3})
            self.assertTrue((unit.folder / "segments" / "seg-00001.json").exists())
            warc_pipeline.command_publish(publish)
            warc_pipeline.command_publish(publish)  # idempotent
            manifest = json.loads((root / "dataset" / "published.json").read_text())
            self.assertEqual([shard["segments"] for shard in manifest["shards"]],
                             [[f"{unit.unit_id}/seg-00000"], [f"{unit.unit_id}/seg-00001"]])
            first = pq.read_table(root / "dataset" / "documents" / "part-00000.parquet").column("document_id")
            second = pq.read_table(root / "dataset" / "documents" / "part-00001.parquet").column("document_id")
            self.assertEqual(sorted(first.to_pylist() + second.to_pylist()), sorted(ids))

    def test_compact_model_outputs_restart_with_one_authoritative_final(self):
        import subprocess
        from unittest.mock import patch
        import unit_runner as runner
        import chandra_worker
        from common import write_json, write_text_secure
        from content_coverage import compact_model_evidence
        from resource_admission import Admission
        for kind in ("chandra", "granite"):
            for boundary in ("before_payload", "after_payload"):
                with self.subTest(kind=kind, boundary=boundary), workspace() as root:
                    unit, ids = self.prepare(root, 1);doc = ids[0]
                    folder = unit.scratch / doc
                    output = folder / ("chandra/page_001" if kind == "chandra" else "charts/chart")
                    result = {"status": "success", "raw_html": "<p>Recovered OCR</p>", "parsed_markdown": "Recovered OCR",
                              "layout_blocks": [], "equations": [], "best_effort": False}
                    task = {"source_run_folder": str(folder), "output_folder": str(output)}
                    key = f"{doc}:{kind}:1:0"
                    UNITS.append_jsonl(unit.folder / f"models/{kind}.tasks.jsonl", [{"key":key,"doc":doc,"task":task}])
                    code = """
import os,json
from pathlib import Path
import unit_runner as r
from work_units import WorkUnit
from common import write_json,write_text_secure
import chandra_worker
unit=WorkUnit(Path(sys.argv[2]),'g0001-u00000');kind=sys.argv[3];boundary=sys.argv[4]
result=json.loads(sys.argv[5])
original=getattr(r,'_run_'+kind+'_task')
chandra_worker.process_task=lambda *a,**k:result
import vision
vision.validate_granite_task=lambda task,*a:task
def granite(task,*args,**kwargs):
 output=Path(task['output_folder'])
 write_text_secure(output/'chart_data.csv','Year,Total\\n2025,10')
 return result
vision.process_granite_endpoint_task=granite
def run(item,*args):
 if boundary=='before_payload':os._exit(73)
 original(item,*args)
 os._exit(73)
setattr(r,'_run_'+kind+'_task',run)
r.run_models(unit,kind,'http://fixture','model')
"""
                    proc = subprocess.run([sys.executable, "-B", "-c", "import sys;sys.path.insert(0,sys.argv[1]);"+code,
                        str(FINAL), str(root), kind, boundary, json.dumps(result)], capture_output=True, text=True, timeout=20)
                    self.assertEqual(proc.returncode, 73, proc.stderr)
                    self.assertEqual(list(UNITS.read_jsonl(unit.folder / f"models/{kind}.results.jsonl")), [])
                    def finish(item, *args):
                        if kind == "chandra":
                            chandra_worker.write_result(item["task"], result)
                            self.assertEqual(json.loads((output / "result.json").read_text()), result)
                            self.assertEqual({p.name for p in output.iterdir()}, {"result.json", "page.md"})
                        else:
                            write_text_secure(output / "chart_data.csv", "Year,Total\n2025,10")
                            write_json(output / "granite_metadata.json", result)
                            self.assertFalse((output / "chart_data.txt").exists())
                        return {"status": "success", "evidence": compact_model_evidence(result, kind)}
                    with patch.object(runner, "_run_"+kind+"_task", side_effect=finish) as model:
                        runner.run_models(unit, kind, "http://fixture", "model")
                        runner.run_models(unit, kind, "http://fixture", "model")
                        self.assertEqual(model.call_count, 1)
                    finals = list(UNITS.read_jsonl(unit.folder / f"models/{kind}.results.jsonl"))
                    self.assertEqual(len(finals), 1)
                    self.assertTrue(finals[0]["final"])
                    self.assertEqual(runner.run_commit(unit)["committed"], 1)
                    self.assertEqual(runner.run_commit(unit)["committed"], 0)

    def test_crash_after_segment_before_journal_is_recovered_without_rewrite(self) -> None:
        import unit_runner as RUNNER

        from canonical_document import write_docling_intermediate
        from unittest.mock import patch
        with workspace() as root:
            unit, ids = self.prepare(root, 2)
            for doc in ids:
                folder = unit.scratch / doc
                exported = json.loads((folder / "document.json").read_text())
                exported["pages"] = {"1": {"image": {"uri": "x" * 65536}}}
                metadata = write_docling_intermediate(folder / "document.json", exported)
                manifest = json.loads((folder / "routing_manifest.json").read_text())
                manifest["docling_intermediate"] = metadata
                (folder / "routing_manifest.json").write_text(json.dumps(manifest))
            UNITS.append_jsonl(unit.folder / "models/chandra.tasks.jsonl", [
                {"key": ids[0] + ":chandra:1:0", "doc": ids[0], "task": {}}])
            with patch.object(RUNNER, "_run_chandra_task", return_value={"status": "success"}) as model:
                RUNNER.run_models(unit, "chandra", "http://fixture", "m")
                self.assertEqual(model.call_count, 1)
            original = unit.record_many
            calls = []

            def crash(entries):
                entries = list(entries)
                if entries and entries[0][1] == "complete" and not calls:
                    calls.append(1)
                    raise SystemExit("simulated crash")
                original(entries)

            unit.record_many = crash
            with self.assertRaises(SystemExit):
                RUNNER.run_commit(unit, segment_size=10)
            unit.record_many = original
            (unit.folder / "lease.json").unlink(missing_ok=True)
            result = RUNNER.run_commit(unit, segment_size=10)
            self.assertEqual(result["committed"], 0)
            self.assertEqual(unit.summary(), {"complete": 2})
            self.assertEqual(len(list((unit.folder / "segments").glob("seg-*.json"))), 1)
            self.assertTrue(unit.is_committed())
            # Restart finds authoritative CPU/model/commit results; no repeated work.
            with patch.object(RUNNER, "_extract") as cpu, patch.object(RUNNER, "_run_chandra_task") as model:
                RUNNER.run_cpu(unit, [], workers=1)
                self.assertEqual(cpu.call_args.args[1], [])
                RUNNER.run_models(unit, "chandra", "http://fixture", "m")
                model.assert_not_called()
                self.assertEqual(RUNNER.run_commit(unit)["committed"], 0)
            finals = list(UNITS.read_jsonl(unit.folder / "models/chandra.results.jsonl"))
            self.assertEqual(sum(row.get("final") is True for row in finals), 1)


if __name__ == "__main__":
    unittest.main()
