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


if __name__ == '__main__':
    unittest.main()
