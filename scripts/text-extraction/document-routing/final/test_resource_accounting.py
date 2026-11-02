"""Independent I/O, durable crash allowances and bounded scope-only censuses."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
from common import write_bytes_secure
from resource_admission import Admission, ResourcePaused, artifact, census, cleanup, mkdir
from work_units import WorkUnit, write_atomic


class AccountingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.admission = Admission(self.root)
        self.admission.configure({'reserve_bytes_per_document':1, 'reserve_entries_per_document':1,
                                  'safety_bytes':0, 'safety_entries':0,
                                  'allocation_quantum':2*os.statvfs(self.root).f_frsize})
        self.unit = WorkUnit(self.root, 'g0001-u00000')
        self.docs = [{'document_id':hashlib.sha256(str(i).encode()).hexdigest(), 'sources':[]}
                     for i in range(2)]
        write_atomic(self.unit.folder/'plan.jsonl.gz', gzip.compress(
            ''.join(json.dumps(d)+'\n' for d in self.docs).encode()))
        self.admission.admit(self.unit)
        self.folders = [self.unit.scratch/d['document_id'] for d in self.docs]
        for folder in self.folders:
            mkdir(folder, parents=True)

    def test_large_docling_projection_interruption_and_bounded_restart(self):
        from canonical_document import read_docling_intermediate, write_docling_intermediate
        from common import write_json
        self.admission.configure({'max_artifact_bytes': 4096})
        path = self.folders[0] / 'document.json'
        logical = {'pages': {'1': {'size': {'width': 600, 'height': 800},
                                   'image': {'uri': 'x' * 65536}}}, 'texts': []}
        self.assertGreater(len(json.dumps(logical)), 4096)
        child = self.child("from pathlib import Path;from canonical_document import write_docling_intermediate;"
                           "import json,os;write_docling_intermediate(Path(sys.argv[2]),json.loads(sys.argv[3]));"
                           "os._exit(73)", path, json.dumps(logical))
        self.assertEqual(child.wait(10), 73)
        self.assertTrue(path.is_file())
        self.assertFalse((path.parent / 'routing_manifest.json').exists())
        metadata = write_docling_intermediate(path, logical)
        write_json(path.parent / 'routing_manifest.json', {'docling_intermediate': metadata})
        self.assertEqual(read_docling_intermediate(path, metadata)['pages']['1']['size'],
                         logical['pages']['1']['size'])
        self.assertTrue(all(p.stat().st_size <= 4096 for p in path.parent.iterdir() if p.is_file()))
        item = self.admission.read_state()['active'][self.docs[0]['document_id']]
        self.assertEqual(item['usage'], census([path.parent]))

    def test_cpu_checkpoints_restart_without_table_csv_or_routing_jsonl(self):
        from types import SimpleNamespace
        import pipeline
        from test_pipeline_io import artifact_fixture
        from document_assembly import assemble_document
        for folder, boundary in zip(self.folders, ("document.json", "routing_manifest.json")):
            with self.subTest(boundary=boundary):
                code = """
from pathlib import Path
from types import SimpleNamespace
import os,pipeline
from test_pipeline_io import artifact_fixture
run=Path(sys.argv[2]);boundary=sys.argv[3]
doc,_=artifact_fixture(run,tables=True)
if boundary=='document.json':
 original=pipeline.write_docling_intermediate
 def stop(path,data):
  result=original(path,data);os._exit(73)
 pipeline.write_docling_intermediate=stop
else:
 original=pipeline.write_json
 def stop(path,data):
  original(path,data)
  if path.name==boundary:os._exit(73)
 pipeline.write_json=stop
pipeline.run_docling_extraction(run/'source.pdf',run,run/'pymupdf_inspection.json',['eng','fra'],'enabled',set(),converter=SimpleNamespace(convert=lambda p:SimpleNamespace(document=doc)))
"""
                proc = self.child(code, folder, boundary)
                out, err = proc.communicate(timeout=20)
                self.assertEqual(proc.returncode, 73, err)
                self.assertTrue((folder / boundary).exists())
                doc, _ = artifact_fixture(folder, tables=True)
                pipeline.run_docling_extraction(folder / "source.pdf", folder, folder / "pymupdf_inspection.json",
                    ["eng", "fra"], "enabled", set(), converter=SimpleNamespace(convert=lambda p:SimpleNamespace(document=doc)))
                self.assertFalse((folder / "tables").exists())
                self.assertFalse((folder / "routing_decisions.jsonl").exists())
                self.assertEqual(len(assemble_document(folder)["tables"]), 4)
                item = self.admission.read_state()["active"][self.docs[self.folders.index(folder)]["document_id"]]
                self.assertEqual(item["usage"], census([folder]))

    def child(self, code, *args):
        proc = subprocess.Popen([sys.executable, '-B', '-c',
                                 'import sys;sys.path.insert(0,sys.argv[1]);'+code,
                                 str(Path(__file__).parent), *map(str, args)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        def stop():
            if proc.poll() is None:
                proc.kill()
            proc.communicate(timeout=10)
        self.addCleanup(stop)
        return proc

    def wait_for(self, *paths):
        deadline = time.monotonic()+10
        while not all(p.exists() for p in paths):
            if time.monotonic() >= deadline:
                self.fail('Independent writer did not enter its artifact scope')
            time.sleep(.01)

    def test_independent_document_io_overlaps_and_status_does_not_wait(self):
        code = '''
from pathlib import Path
import time
from resource_admission import artifact
target,ready,release=map(Path,sys.argv[2:])
with artifact(target,1024):
    ready.touch()
    deadline=time.monotonic()+15
    while not release.exists():
        if time.monotonic()>deadline:raise RuntimeError('gate timeout')
        time.sleep(.01)
    target.write_bytes(b'document')
'''
        release=self.root/'release'
        ready=[self.root/f'ready-{i}' for i in range(2)]
        procs=[self.child(code,folder/'output',ready[i],release) for i,folder in enumerate(self.folders)]
        try:
            self.wait_for(*ready)
            status=self.child("from pathlib import Path;from resource_admission import Admission;"
                              "print(len(Admission(Path(sys.argv[2])).snapshot()['active']))",self.root)
            out,err=status.communicate(timeout=5)
            self.assertEqual(status.returncode,0,err)
            self.assertEqual(out.strip(),'2')
            state=json.loads(self.admission.path.read_text())
            self.assertTrue(all(d.get('write_in_progress') for d in state['active'].values()))
        finally:
            release.touch()
        for proc in procs:
            out,err=proc.communicate(timeout=10)
            self.assertEqual(proc.returncode,0,err)
        self.assertTrue(all((folder/'output').read_bytes()==b'document' for folder in self.folders))

    def test_active_document_writers_do_not_wait_for_unrelated_control_state(self):
        from control_state import record_lock
        code = """
from pathlib import Path
from common import write_bytes_secure
write_bytes_secure(Path(sys.argv[2]),b'independent document')
Path(sys.argv[3]).touch()
"""
        targets = [folder/'output' for folder in self.folders] + [self.unit.folder/'shared-output']
        ready = [self.root/f'control-ready-{i}' for i in range(len(targets))]
        with record_lock(self.root, '.state.lock'):
            procs = [self.child(code, target, ready[i]) for i, target in enumerate(targets)]
            self.wait_for(*ready)
        for proc in procs:
            _, error = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 0, error)
        state = self.admission.read_state()
        self.assertEqual(len(state['active']), 2)
        self.assertTrue(all(not item.get('write_in_progress') for item in state['active'].values()))
        self.assertTrue(all(target.read_bytes() == b'independent document' for target in targets))
        self.assertFalse(state['units'][self.unit.unit_id].get('write_in_progress'))

    def test_inactive_or_wrong_unit_document_still_checks_compact_authority(self):
        from resource_accounting import _guard
        from work_units import LeaseHeld
        doc = self.docs[0]['document_id']
        # A stale path must never borrow another unit's reservation.
        for state in ({'active': {}}, {'active': {doc: {'unit_id': 'g0001-u00001'}}}):
            with self.subTest(state=state), patch('control_state.ControlState.get', return_value={'authoritative': True}):
                with self.assertRaises(LeaseHeld):
                    _guard(self.admission, ('document', self.unit.unit_id, doc), state)
                with self.assertRaises(LeaseHeld):
                    _guard(self.admission, ('unit', self.unit.unit_id), state)

    def test_killed_writer_cannot_free_or_double_spend_reserved_capacity(self):
        quantum=2*os.statvfs(self.root).f_frsize
        self.admission.configure({'reserve_bytes_per_document':1,'reserve_entries_per_document':1,
                                  'safety_bytes':0,'safety_entries':0,'allocation_quantum':quantum})
        initial=self.admission.snapshot()['telemetry']['usage']['allocated_bytes']
        self.admission.configure({'max_temp_bytes':initial+2*quantum+180000+1000})
        ready=self.root/'ready'
        code='''
from pathlib import Path
import time
from resource_admission import artifact
target,ready=map(Path,sys.argv[2:])
with artifact(target,180000):
    target.write_bytes(b'partial')
    ready.touch()
    time.sleep(30)
'''
        proc=self.child(code,self.folders[0]/'partial',ready)
        self.wait_for(ready)
        proc.kill();proc.communicate(timeout=10)
        state=json.loads(self.admission.path.read_text())
        self.assertIn('write_in_progress',state['active'][self.docs[0]['document_id']])
        with self.assertRaises(ResourcePaused):
            write_bytes_secure(self.folders[1]/'other',b'x'*180000)
        self.assertFalse((self.folders[1]/'other').exists())
        # Only scope ownership plus physical reconciliation can reclaim it.
        cleanup(self.folders[0])
        write_bytes_secure(self.folders[1]/'other',b'x'*180000)
        snap=self.admission.snapshot()
        self.assertLessEqual(snap['telemetry']['usage']['allocated_bytes'],snap['limits']['max_temp_bytes'])

    def test_artifact_scans_only_its_document_and_status_scans_no_trees(self):
        with patch('resource_admission.census',wraps=census) as scan:
            write_bytes_secure(self.folders[0]/'output',b'x')
            paths=[path for call in scan.call_args_list for path in call.args[0]]
            self.assertTrue(paths)
            self.assertEqual(set(paths),{self.folders[0]})
        with patch('resource_admission.census',side_effect=AssertionError('global tree scan')):
            self.admission.snapshot()
            self.admission._check_reservations(json.loads(self.admission.path.read_text()))

    def test_exception_reconciles_partial_output_and_preserves_admission(self):
        target=self.folders[0]/'partial'
        with self.assertRaises(SystemExit):
            with artifact(target,1024):
                target.write_bytes(b'partial')
                raise SystemExit('interrupted')
        item=json.loads(self.admission.path.read_text())['active'][self.docs[0]['document_id']]
        self.assertNotIn('write_in_progress',item)
        self.assertEqual(item['usage'],census([self.folders[0]]))

    def test_nested_writer_cannot_spend_another_documents_allowance(self):
        with artifact(self.folders[0]/'output',1024):
            with self.assertRaisesRegex(ValueError,'reserved accounting scope'):
                write_bytes_secure(self.folders[1]/'escape',b'x')
        self.assertFalse((self.folders[1]/'escape').exists())

    def test_stream_allocation_is_fsynced_before_scope_settlement(self):
        from resource_admission import ChargedFile
        target = self.unit.folder/'segments/seg-00000.parquet'
        observations = []
        real_fsync = os.fsync
        def sync(fd):
            if os.readlink(f'/proc/self/fd/{fd}') == str(target):
                state = json.loads(self.admission.path.read_text())
                observations.append(bool(state['units'][self.unit.unit_id].get('write_in_progress')))
            return real_fsync(fd)
        with ChargedFile(target) as handle, patch('os.fsync', side_effect=sync):
            handle.write(b'x'*4096)
        self.assertTrue(observations)
        self.assertTrue(all(observations))
        state = json.loads(self.admission.path.read_text())
        self.assertEqual(state['units'][self.unit.unit_id]['usage']['staging'],
                         census([target.parent]))

    def test_nested_encoder_batches_fsync_and_handles_closed_descriptor(self):
        from resource_admission import ChargedFile
        target = self.unit.folder/'segments/seg-00000.parquet'
        real_fsync = os.fsync
        synced = []
        def sync(fd):
            if os.readlink(f'/proc/self/fd/{fd}') == str(target):
                synced.append(fd)
            return real_fsync(fd)
        with patch('os.fsync', side_effect=sync):
            with artifact(target, 20000):
                with ChargedFile(target) as handle:
                    for _ in range(10):
                        handle.write(b'x'*100)
        self.assertEqual(len(synced), 1)
        self.assertEqual(target.stat().st_size, 1000)

    def test_tar_stream_batches_callbacks_and_preserves_bytes_offsets_and_sha(self):
        import io
        import tarfile
        import dataset_output as output
        from resource_accounting import operation
        from resource_admission import ChargedFile
        for size in (65537, 524289):
            with self.subTest(size=size):
                data = b'x' * size
                name = 'images/' + 'pax/' * 30 + hashlib.sha256(data).hexdigest() + '.bin'
                target = self.unit.folder / f'segments/{size}.tar'
                expected = io.BytesIO()
                with tarfile.open(fileobj=expected, mode='w', format=tarfile.PAX_FORMAT) as archive:
                    info = tarfile.TarInfo(name)
                    info.size = len(data); info.mtime = 0; info.mode = 0o600
                    archive.addfile(info, io.BytesIO(data))
                writes = []
                real_write = ChargedFile.write
                def write(handle, data):
                    writes.append(len(data))
                    return real_write(handle, data)
                with patch('resource_accounting.operation', wraps=operation) as transactions, patch.object(
                        ChargedFile, 'write', write):
                    index = output.write_tar(target, {name: data})
                self.assertGreater(len(writes), size // 16384)
                self.assertEqual(transactions.call_count, 1)
                self.assertEqual(target.read_bytes(), expected.getvalue())
                output.verify_tar(target, index)
                state = json.loads(self.admission.path.read_text())['units'][self.unit.unit_id]
                self.assertNotIn('write_in_progress', state)
                self.assertEqual(state['usage']['staging'], census([target.parent]))

    def test_tar_cumulative_artifact_limit_includes_eof_padding(self):
        from dataset_output import write_tar
        self.admission.configure({'max_artifact_bytes': 20000})
        target = self.unit.folder / 'segments/oversized.tar'
        # The payload fits, but TAR record padding exceeds the cumulative cap.
        with self.assertRaises(ResourcePaused) as caught:
            write_tar(target, {'member': b'x' * 19000})
        self.assertEqual(caught.exception.detail['reason'], 'oversized_artifact')
        self.assertLessEqual(target.stat().st_size, 20000)
        state = json.loads(self.admission.path.read_text())['units'][self.unit.unit_id]
        self.assertNotIn('write_in_progress', state)
        self.assertEqual(state['usage']['staging'], census([target.parent]))

    def test_tar_capacity_refusal_precedes_creation_or_truncation(self):
        from dataset_output import write_tar
        target = self.unit.folder / 'segments/existing.tar'
        write_tar(target, {})
        before = target.read_bytes()
        self.admission.configure({'max_staging_bytes': 1000000})
        for path in (target, target.with_name('new.tar')):
            with self.subTest(path=path), self.assertRaises(ResourcePaused) as caught:
                write_tar(path, {})
            self.assertEqual(caught.exception.detail['reason'], 'inflight_high_water')
        self.assertEqual(target.read_bytes(), before)
        self.assertFalse(target.with_name('new.tar').exists())

    def test_tar_interruption_syncs_partial_stream_before_reconciliation(self):
        from dataset_output import write_tar
        from resource_admission import ChargedFile
        target = self.unit.folder / 'segments/interrupted.tar'
        real_write = ChargedFile.write
        interrupted = []
        def write(handle, data):
            result = real_write(handle, data)
            if not interrupted:
                interrupted.append(True)
                raise SystemExit('interrupted encoder')
            return result
        with patch.object(ChargedFile, 'write', write), self.assertRaises(SystemExit):
            write_tar(target, {'member': b'x' * 65536})
        state = json.loads(self.admission.path.read_text())['units'][self.unit.unit_id]
        self.assertNotIn('write_in_progress', state)
        self.assertEqual(state['usage']['staging'], census([target.parent]))

    def test_tar_failed_fsync_retains_upper_until_recovery(self):
        from dataset_output import write_tar
        target = self.unit.folder / 'segments/unsynced.tar'
        real_fsync = os.fsync
        def sync(fd):
            if os.readlink(f'/proc/self/fd/{fd}') == str(target):
                raise OSError('simulated TAR fsync failure')
            return real_fsync(fd)
        with patch('os.fsync', side_effect=sync), self.assertRaises(ResourcePaused) as caught:
            write_tar(target, {'member': b'x' * 65536})
        self.assertEqual(caught.exception.detail['reason'], 'durability_incomplete')
        state = json.loads(self.admission.path.read_text())['units'][self.unit.unit_id]
        self.assertIn('write_in_progress', state)
        self.assertGreaterEqual(state['usage']['staging']['logical_bytes'], 512 * 1024 * 1024)
        write_bytes_secure(target.with_name('recovered'), b'ok')
        state = json.loads(self.admission.path.read_text())['units'][self.unit.unit_id]
        self.assertNotIn('write_in_progress', state)
        self.assertEqual(state['usage']['staging'], census([target.parent]))

    def test_granite_three_file_temporary_rename_preserves_charge(self):
        from resource_admission import rename
        from work_units import write_atomic
        parent = self.folders[0]/'charts'
        # GPFS converts its parent directory from inline to 8 KiB during one
        # of these renames; the pre-fix zero-allowance mutation fails at that
        # point. Local filesystems exercise the same production artifact path.
        for i in range(70):
            output = parent/f'page_{i:03d}_photograph_01'
            temporary = output.with_name(f'.{output.name}.attempt')
            for name, size in [('raw_summary_attempt_1.txt',400),
                               ('picture_summary.txt',400),('granite_metadata.json',6000)]:
                write_atomic(temporary/name, b'x'*size)
            cleanup(output)
            rename(temporary, output)
            self.assertFalse(temporary.exists())
            self.assertEqual((output/'granite_metadata.json').stat().st_size, 6000)
        item = json.loads(self.admission.path.read_text())['active'][self.docs[0]['document_id']]
        self.assertEqual(item['usage'], census([self.folders[0]]))

    def test_segment_directory_reserves_its_processing_parent_metadata(self):
        from resource_accounting import measure
        target = self.unit.folder/'segments'
        before = measure(self.admission, json.loads(self.admission.path.read_text()),
                         ('unit',self.unit.unit_id))
        with artifact(target, 0):
            state = json.loads(self.admission.path.read_text())
            upper = state['units'][self.unit.unit_id]['usage']
            self.assertGreater(upper['processing']['allocated_bytes'],
                               before['processing']['allocated_bytes'])
            self.assertGreater(upper['staging']['allocated_bytes'],
                               before['staging']['allocated_bytes'])
            target.mkdir(exist_ok=True)

    def test_unit_and_document_artifact_writers_overlap(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        entered, release = threading.Event(), threading.Event()
        def unit_write():
            with artifact(self.unit.folder/'models/chandra.results.jsonl', 1024):
                entered.set()
                if not release.wait(5): raise TimeoutError('document writer blocked')
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(unit_write)
            try:
                self.assertTrue(entered.wait(2))
                write_bytes_secure(self.folders[0]/'chandra/result.json', b'{}')
                self.admission.snapshot()
            finally:
                release.set()
            future.result(timeout=5)

    def test_failed_fsync_retains_allowance_until_scope_recovery(self):
        from resource_admission import ChargedFile
        target = self.folders[0]/'partial'
        real_fsync = os.fsync
        def sync(fd):
            if os.readlink(f'/proc/self/fd/{fd}') == str(target):
                raise OSError('simulated durability interruption')
            return real_fsync(fd)
        with ChargedFile(target) as handle:
            with patch('os.fsync',side_effect=sync), self.assertRaises(ResourcePaused) as caught:
                handle.write(b'x'*4096)
        self.assertEqual(caught.exception.detail['reason'],'durability_incomplete')
        state = json.loads(self.admission.path.read_text())
        self.assertIn('write_in_progress',state['active'][self.docs[0]['document_id']])
        # Taking the scope fsyncs the abandoned file before releasing capacity.
        write_bytes_secure(self.folders[0]/'recovered', b'ok')
        state = json.loads(self.admission.path.read_text())
        self.assertNotIn('write_in_progress',state['active'][self.docs[0]['document_id']])
        self.assertEqual(state['active'][self.docs[0]['document_id']]['usage'],census([self.folders[0]]))

    def test_new_sqlite_index_and_rollback_journal_fit_inflight_entries(self):
        import sqlite3
        from exact_hash_index import ExactHashIndex
        target = self.root/'q3c-staging/pack/index.sqlite'
        real = sqlite3.connect
        observed = []
        case = self
        class Connection(sqlite3.Connection):
            def commit(connection):
                physical = census([case.root/'q3c-staging'])
                state = json.loads(case.admission.path.read_text())
                charged = state['accounting']['system']['usage']['staging']
                observed.append(Path(str(target)+'-journal').exists())
                case.assertLessEqual(physical['entries'],charged['entries'])
                case.assertLessEqual(physical['allocated_bytes'],charged['allocated_bytes'])
                return super().commit()
        with patch('exact_hash_index.sqlite3.connect',
                   side_effect=lambda *args,**kwargs:real(*args,**kwargs,factory=Connection)):
            with ExactHashIndex(target):pass
        self.assertTrue(any(observed),'Transient rollback journal was not observed')

    def test_previous_schema_is_rejected_without_migration(self):
        state=json.loads(self.admission.path.read_text());state['schema']='work-admission-2'
        self.admission.path.write_text(json.dumps(state))
        before=self.admission.path.read_bytes()
        with self.assertRaisesRegex(ValueError,'Unsupported admission ledger'):
            self.admission.configure({})
        self.assertEqual(self.admission.path.read_bytes(),before)


    def test_prepared_writes_barriers_follow_batches_and_exact_scope_census(self):
        from resource_accounting import PreparedWrites
        from resource_admission import _atomic
        batch = PreparedWrites()
        with patch('resource_admission._atomic', wraps=_atomic) as atomic, \
                patch('resource_admission.census', wraps=census) as scan:
            for i in range(100):
                batch.add(self.folders[0]/'new'/'nested'/str(i), b'prepared text')
            batch.flush()
        self.assertEqual(atomic.call_count, 8)  # four <=32-file batches, reserve+settle
        self.assertEqual(scan.call_count, 8)  # existing pre/post census protocol
        state = json.loads(self.admission.path.read_text())
        item = state['active'][self.docs[0]['document_id']]
        self.assertNotIn('write_in_progress', item)
        self.assertEqual(item['usage'], census([self.folders[0]]))
        self.assertEqual(len(list((self.folders[0]/'new/nested').iterdir())), 100)

    def test_prepared_scope_escape_and_individual_size_refused_before_any_write(self):
        from resource_accounting import PreparedWrites
        for destination in (self.folders[1]/'other', self.unit.folder/'models/other',
                            self.root/'dataset/other', self.root/'plan/other',
                            self.folders[0]/'..'/self.docs[1]['document_id']/'other'):
            batch = PreparedWrites()
            batch.add(self.folders[0]/'first', b'a')
            with self.assertRaises(ValueError):
                batch.add(destination, b'b')
                batch.flush()
            self.assertFalse((self.folders[0]/'first').exists())
            self.assertFalse(destination.exists())
        self.admission.configure({'max_artifact_bytes': 8})
        batch = PreparedWrites()
        batch.add(self.folders[0]/'small', b'a')
        batch.add(self.folders[0]/'large', b'x'*9)
        with self.assertRaises(ResourcePaused): batch.flush()
        self.assertFalse((self.folders[0]/'small').exists())
        self.assertFalse((self.folders[0]/'large').exists())

    def test_prepared_topup_is_durable_before_write_and_capacity_failure_writes_nothing(self):
        from resource_accounting import PreparedWrites
        import common
        original = common.write_bytes_secure
        def checked(path, data):
            state = json.loads(self.admission.path.read_text())
            item = state['active'][self.docs[0]['document_id']]
            marker = item['write_in_progress']
            self.assertEqual(marker['upper'], item['usage'])
            self.assertGreater(marker['bytes'], len(data))
            self.assertGreater(marker['entries'], 1)
            return original(path, data)
        batch = PreparedWrites()
        for i in range(4): batch.add(self.folders[0]/str(i), b'x'*1024)
        with patch('common.write_bytes_secure', side_effect=checked): batch.flush()
        usage = self.admission.snapshot()['telemetry']['usage']['allocated_bytes']
        self.admission.configure({'max_temp_bytes': usage+1})
        batch.add(self.folders[1]/'refused', b'x'*10000)
        with self.assertRaises(ResourcePaused): batch.flush()
        self.assertFalse((self.folders[1]/'refused').exists())

    def test_prepared_compute_has_no_lock_and_each_flush_releases_stripe(self):
        from resource_accounting import PreparedWrites
        from resource_admission import _local
        import resource_accounting
        original = resource_accounting.scope_lock
        batch = PreparedWrites()
        with patch('resource_accounting.scope_lock', wraps=original) as stripe:
            batch.add(self.folders[0]/'first', b'a')
            self.assertEqual(stripe.call_count, 0)
            self.assertIsNone(getattr(_local, 'root', None))
            batch.flush()
            self.assertEqual(stripe.call_count, 1)
            self.assertIsNone(getattr(_local, 'root', None))
        self.assertFalse(self.admission.retire(self.unit))

    def test_prepared_process_death_bound_survives_and_recovery_is_exact(self):
        from resource_accounting import PreparedWrites
        stages = ('before_reserve', 'after_reserve', 'first_file', 'mid_files',
                  'payload_before_fsync', 'some_fsynced', 'before_census',
                  'after_census', 'final_replace', 'topup')
        code = r'''
from pathlib import Path
import os,json
import common,resource_accounting as acc,resource_admission as adm
stage,folder=sys.argv[2],Path(sys.argv[3]); controller=adm.Admission(Path(sys.argv[4]))
atomic,measure,write,fsync,replace=adm._atomic,acc.measure,common.write_bytes_secure,os.fsync,os.replace
counts={'atomic':0,'measure':0,'write':0}
def die():os._exit(73)
def a(path,state):
    counts['atomic']+=1
    if counts['atomic']==1 and stage=='before_reserve':die()
    if counts['atomic']==2 and stage=='after_census':die()
    value=atomic(path,state)
    if counts['atomic']==1 and stage in ('after_reserve','topup'):die()
    return value
def m(*args,**kwargs):
    counts['measure']+=1
    if counts['measure']==2 and stage=='before_census':die()
    return measure(*args,**kwargs)
def w(path,data):
    value=write(path,data);counts['write']+=1
    if stage=='first_file' and counts['write']==1:die()
    if stage=='mid_files' and counts['write']==2:die()
    return value
def sync(fd):
    name=os.readlink('/proc/self/fd/'+str(fd))
    if '.partial' in name and stage=='payload_before_fsync':die()
    value=fsync(fd)
    if '.partial' in name and stage=='some_fsynced':die()
    return value
def rename(source,destination):
    if Path(destination)==controller.path and counts['atomic']==2 and stage=='final_replace':die()
    return replace(source,destination)
adm._atomic=a;acc.measure=m;common.write_bytes_secure=w;os.fsync=sync;os.replace=rename
batch=acc.PreparedWrites()
for i in range(4):batch.add(folder/str(i),b'x'*20000)
batch.flush()
raise AssertionError('crash point not reached')
'''
        for stage in stages:
            with self.subTest(stage=stage):
                folder = self.folders[0]/stage
                proc = self.child(code, stage, folder, self.root)
                out, err = proc.communicate(timeout=20)
                self.assertEqual(proc.returncode, 73, err)
                state = json.loads(self.admission.path.read_text())
                item = state['active'][self.docs[0]['document_id']]
                if stage != 'before_reserve':
                    self.assertIn('write_in_progress', item)
                    physical = census([self.folders[0]])
                    for key in ('entries','allocated_bytes'):
                        self.assertLessEqual(physical[key], item['usage'][key])
                self.assertFalse(self.admission.retire(self.unit))
                batch = PreparedWrites()
                for i in range(4): batch.add(folder/str(i), b'x'*20000)
                batch.flush()
                item = json.loads(self.admission.path.read_text())['active'][self.docs[0]['document_id']]
                self.assertNotIn('write_in_progress', item)
                self.assertEqual(item['usage'], census([self.folders[0]]))
                # Interrupted atomic temp files stay charged until normal cleanup.
                self.assertEqual([(folder/str(i)).read_bytes() for i in range(4)], [b'x'*20000]*4)
                cleanup(folder)


    def test_prepared_parent_removal_between_preparation_and_scope_ownership(self):
        from contextlib import contextmanager
        import resource_accounting as accounting
        from resource_accounting import PreparedWrites
        deep = self.folders[0]/'a'/'b'/'c'/'d'/'e'/'f'/'g'/'h'
        mkdir(deep, parents=True, mode=0o700)
        batch = PreparedWrites()
        batch.add(self.folders[0]/'first', b'first')
        batch.add(deep/'second', b'second')
        original = accounting.scope_lock
        removed = []
        @contextmanager
        def competing_mutation(controller, scope):
            if not removed:
                removed.append(True)
                # Another authorized same-scope operation wins the stripe
                # after preparation, before this batch acquires ownership.
                cleanup(self.folders[0]/'a')
            with original(controller, scope): yield
        with patch('resource_accounting.scope_lock', side_effect=competing_mutation):
            batch.flush()
        self.assertEqual((self.folders[0]/'first').read_bytes(), b'first')
        self.assertEqual((deep/'second').read_bytes(), b'second')
        item = json.loads(self.admission.path.read_text())['active'][self.docs[0]['document_id']]
        self.assertEqual(item['usage'], census([self.folders[0]]))
        self.assertNotIn('write_in_progress', item)


if __name__ == '__main__':
    unittest.main()
