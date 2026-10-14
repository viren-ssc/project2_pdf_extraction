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
        self.admission.configure({'max_temp_bytes':initial+quantum+180000+1000})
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

    def test_previous_schema_is_rejected_without_migration(self):
        state=json.loads(self.admission.path.read_text());state['schema']='work-admission-2'
        self.admission.path.write_text(json.dumps(state))
        before=self.admission.path.read_bytes()
        with self.assertRaisesRegex(ValueError,'Unsupported admission ledger'):
            self.admission.configure({})
        self.assertEqual(self.admission.path.read_bytes(),before)


if __name__ == '__main__':
    unittest.main()
