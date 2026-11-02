"""Document windows, independent stage ownership, JIT workers and resource transfer."""
import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).parent))
from resource_admission import Admission, AdmissionBlocked, ResourcePaused, mkdir
from work_units import WorkUnit, write_atomic, append_jsonl, read_jsonl, LeaseHeld
from common import write_bytes_secure
from unit_runner import run_cpu, run_commit, run_models
from warc_pipeline import command_publish, command_retry
from test_canonical_document import write_finalize_fixture
from test_s1_pipeline import pdf_bytes


def planned_unit(root, name, labels):
    """Deterministic partial generation; tiny synthetic bytes, not quality input."""
    unit = WorkUnit(root,name); plan=[]
    for label in labels:
        payload = pdf_bytes(name+'-'+label)
        doc = hashlib.sha256(payload).hexdigest()
        source = root/'inputs'/f'{doc}.pdf'
        write_bytes_secure(source,payload)
        plan.append({'document_id':doc,'label':label,'sources':[{'archive':str(source),'record_offset':0,
                     'sha256':doc,'size_bytes':len(payload),'zip_member':None}]})
    write_atomic(unit.folder/'plan.jsonl.gz',gzip.compress(''.join(json.dumps(d)+'\n' for d in plan).encode(),mtime=0))
    return unit, {d['label']:d for d in plan}


def fixture_materialize(unit, document, protected):
    """Use the secure production writer, after the production claim, for simulation."""
    folder = unit.scratch/document['document_id']
    mkdir(folder,parents=True,mode=0o700)
    write_bytes_secure(folder/'source.pdf',Path(document['sources'][0]['archive']).read_bytes())
    native = folder/'pages/native-text/page_001.txt'
    write_bytes_secure(native,b'fixture native text')
    write_bytes_secure(folder/'forms/native_widgets.json',b'[]')
    write_bytes_secure(folder/'pymupdf_inspection.json',json.dumps({'page_count':1,'document_is_scanned_candidate':False,
        'pages':[{'page_number':1,'native_text_file':str(native)}],'widgets':[],'total_widgets':0}).encode())


def fixture_extract(unit, doc):
    """Encode canonical test fixtures outside scratch, then guard every managed write."""
    folder = unit.scratch/doc
    source = (folder/'source.pdf').read_bytes()
    with tempfile.TemporaryDirectory() as td:
        template = Path(td); write_finalize_fixture(template)
        (template/'source.pdf').write_bytes(source)
        manifest = json.loads((template/'routing_manifest.json').read_text())
        manifest['source_pdf'] = str(folder/'source.pdf')
        manifest['pages'][0]['pictures'][0].update(classification={'top_class':'photograph'},image_file=str(folder/'assets/p.png'))
        (template/'routing_manifest.json').write_text(json.dumps(manifest))
        (template/'assets').mkdir(exist_ok=True)
        (template/'assets/p.png').write_bytes(b'\x89PNG rolling synthetic fixture')
        # Fixtures include unrelated files; every copy is still guarded.
        for p in sorted(template.rglob('*')):
            if p.is_file():write_bytes_secure(folder/p.relative_to(template),p.read_bytes())
    write_bytes_secure(folder/'chandra_tasks.jsonl',b'')
    write_bytes_secure(folder/'picture_tasks.jsonl',b'')


def simulated_extract(unit, ids, workers, callback, prepare=None):
    def process(doc):
        with ExitStack() as ownership:
            if prepare and not prepare(doc,ownership):return
            fixture_extract(unit,doc)
            callback({'doc':doc,'ok':True,'seconds':0})
    with ThreadPoolExecutor(max_workers=workers) as executor:list(executor.map(process,ids))


class RollingTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.a=Admission(self.root)
        self.a.configure({'max_active_documents':4})

    def cpu(self, unit):
        with patch('unit_runner._materialize_and_inspect',fixture_materialize),patch('unit_runner._extract',simulated_extract):
            return run_cpu(unit,[],workers=2)

    def publish(self):
        command_publish(argparse.Namespace(root=str(self.root),target_documents=25000,flush=True))

    def test_freed_slots_from_open_unit_fill_with_later_unit(self):
        first,one=planned_unit(self.root,'g0001-u00000','ABCD');second,two=planned_unit(self.root,'g0002-u00000','EFGH')
        self.cpu(first)
        for label in 'AD':
            doc=one[label]['document_id'];append_jsonl(first.folder/'models/chandra.tasks.jsonl',[{'doc':doc,'key':doc+':slow','task':{}}])
        self.assertEqual(run_commit(first)['committed'],2)
        self.assertFalse(first.is_committed())
        self.assertEqual(self.a.snapshot()['telemetry']['active_documents'],2)
        result=self.cpu(second)
        self.assertEqual(result['extracted'],2);self.assertEqual(result['blocked'],2)
        snap=self.a.snapshot();self.assertEqual(len(snap['active']),4)
        self.assertEqual({v['unit_id'] for v in snap['active'].values()},{first.unit_id,second.unit_id})
        self.assertGreater(snap['telemetry']['staging']['allocated_bytes'],0)
        for doc in [one['A']['document_id'],one['D']['document_id']]:self.assertIn(doc,snap['active'])

    def test_slow_document_many_other_documents_flow_around_it(self):
        first,one=planned_unit(self.root,'g0001-u00000','ABCD');self.cpu(first)
        slow=one['A']['document_id'];append_jsonl(first.folder/'models/chandra.tasks.jsonl',[{'doc':slow,'key':slow+':slow','task':{}}])
        run_commit(first)
        for generation in range(2,6):
            unit,_=planned_unit(self.root,f'g{generation:04d}-u00000','EFG')
            self.assertEqual(self.cpu(unit)['extracted'],3);run_commit(unit)
            self.assertEqual(set(self.a.snapshot()['active']),{slow})
        self.assertFalse(first.is_committed());self.assertEqual(self.a.snapshot()['released_documents'],15)

    def test_stage_ownership_allows_cpu_models_and_commit_in_same_unit(self):
        unit,docs=planned_unit(self.root,'g0001-u00000','ABCD')
        for label in 'BCD':
            self.a.admit(unit,docs[label]);fixture_materialize(unit,docs[label],[]);fixture_extract(unit,docs[label]['document_id'])
            unit.record(docs[label]['document_id'],'running',stage='extracted')
        pending=docs['D']['document_id'];append_jsonl(unit.folder/'models/chandra.tasks.jsonl',[{'doc':pending,'key':pending+':slow','task':{}}])
        with self.a.claim(unit,docs['A'],'cpu_processing'),self.a.claim(unit,docs['B'],'model_running'):
            fixture_materialize(unit,docs['A'],[])
            # C can commit while unrelated A/B hold their document claims.
            self.assertEqual(run_commit(unit)['committed'],1)
            snap=self.a.snapshot();self.assertEqual(len(snap['active']),3)
            self.assertGreater(snap['telemetry']['staging']['allocated_bytes'],0)
            self.assertNotIn(docs['C']['document_id'],snap['active'])
            self.assertIn(docs['D']['document_id'],snap['active'])

    def test_competing_processes_claim_one_document_once(self):
        unit,docs=planned_unit(self.root,'g0001-u00000','A');doc=docs['A']
        code='''import json,sys,time
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from resource_admission import Admission
from work_units import WorkUnit,LeaseHeld
u=WorkUnit(Path(sys.argv[2]),sys.argv[3]);d=u.documents()[0]
try:
 with Admission(u.root).claim(u,d,'cpu_processing'):
  print('claimed',flush=True);time.sleep(.6)
except LeaseHeld: print('busy',flush=True)
'''
        processes=[subprocess.Popen([sys.executable,'-B','-c',code,str(Path(__file__).parent),str(self.root),unit.unit_id],stdout=subprocess.PIPE,text=True) for _ in range(2)]
        outcomes=[p.communicate(timeout=10)[0].strip() for p in processes]
        self.assertEqual(sorted(outcomes),['busy','claimed']);self.assertEqual(len(self.a.snapshot()['active']),1)
        self.assertNotIn('claim',self.a.snapshot()['active'][doc['document_id']])

    def test_dead_process_claim_recovered_same_reservation(self):
        unit,docs=planned_unit(self.root,'g0001-u00000','A')
        code='''import os,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from resource_admission import Admission
from work_units import WorkUnit
u=WorkUnit(Path(sys.argv[2]),sys.argv[3]);ctx=Admission(u.root).claim(u,u.documents()[0],'cpu_processing');ctx.__enter__();os._exit(0)
'''
        subprocess.run([sys.executable,'-B','-c',code,str(Path(__file__).parent),str(self.root),unit.unit_id],check=True)
        before=self.a.snapshot()['active'][docs['A']['document_id']]['admitted_at']
        with self.a.claim(unit,docs['A'],'cpu_processing'):pass
        self.assertEqual(self.a.snapshot()['active'][docs['A']['document_id']]['admitted_at'],before)
        self.assertEqual(len(self.a.snapshot()['active']),1)

    def test_frozen_downstream_window_fills_without_materializing_more(self):
        unit,docs=planned_unit(self.root,'g0001-u00000','ABCDEF')
        result=self.cpu(unit);self.assertEqual(result['extracted'],4);self.assertEqual(result['blocked'],2)
        before=self.a.snapshot()['telemetry']['usage']
        for _ in range(3):self.assertEqual(self.cpu(unit)['extracted'],0)
        self.assertEqual(self.a.snapshot()['telemetry']['usage']['entries'],before['entries'])
        self.assertEqual(len(list(unit.scratch.iterdir())),4)

    def test_staging_cap_independently_stops_admission(self):
        unit,_=planned_unit(self.root,'g0001-u00000','AB');self.cpu(unit);run_commit(unit)
        snap=self.a.snapshot();self.assertEqual(snap['active'],{})
        used=snap['telemetry']['staging']['allocated_bytes']
        self.a.configure({'max_staging_bytes':used})
        later,docs=planned_unit(self.root,'g0002-u00000','C')
        # Existing staging at its cap permits no next staged artifact.
        with self.assertRaises(AdmissionBlocked):self.a.admit(later,docs['C'])
        with self.assertRaises(ResourcePaused):write_bytes_secure(unit.folder/'segments/next.tar',b'x')
        self.assertFalse((unit.folder/'segments/next.tar').exists())

    def test_retry_only_selected_pdf_not_whole_unit(self):
        unit,docs=planned_unit(self.root,'g0001-u00000','ABCD');self.cpu(unit)
        unit.record(docs['B']['document_id'],'validation_failure',error='fixture reopen')
        unit.record(docs['C']['document_id'],'validation_failure',error='fixture leave untouched')
        run_commit(unit);self.publish()
        command_retry(argparse.Namespace(root=str(self.root),unit=[unit.unit_id],document=[docs['B']['document_id']],states=['validation_failure'],reason='fixture',reopen=True))
        self.assertEqual(set(self.a.snapshot()['active']),{docs['B']['document_id']})
        self.assertEqual(unit.states()[docs['C']['document_id']]['state'],'validation_failure')
        self.assertEqual(self.cpu(unit)['extracted'],1)
        self.assertEqual(run_commit(unit)['committed'],1)
        self.publish();self.assertEqual(self.a.snapshot()['active'],{})

    def test_unadmitted_scratch_writer_cannot_use_open_unit(self):
        unit,docs=planned_unit(self.root,'g0001-u00000','AB');self.a.admit(unit,docs['A'])
        with self.assertRaises(ResourcePaused):write_bytes_secure(unit.scratch/docs['B']['document_id']/'page.png',b'x')
        self.assertFalse((unit.scratch/docs['B']['document_id']).exists())

    def test_jit_driver_prepares_only_after_worker_requests_next_pdf(self):
        import unit_runner
        unit,_=planned_unit(self.root,'g0001-u00000','ABC')
        events=[];launches=[];original=subprocess.Popen
        worker = "import sys,json;\nfor line in sys.stdin:\n print('S1RESULT '+json.dumps({'doc':line.strip(),'ok':True}),flush=True)"
        def launch(command,**kwargs):
            launches.append(command)
            return original([sys.executable,'-u','-c',worker],**kwargs)
        def prepare(doc,ownership):events.append(('prepare',doc));return True
        with patch('unit_runner.subprocess.Popen',launch):
            unit_runner._extract(unit,['A','B','C'],1,lambda result:events.append(('result',result['doc'])),prepare)
        self.assertEqual(events,[('prepare','A'),('result','A'),('prepare','B'),('result','B'),('prepare','C'),('result','C')])
        self.assertEqual(len(launches),1)

    def test_bounded_wait_exits_without_materializing_or_journal_growth(self):
        full,_=planned_unit(self.root,'g0001-u00000','ABCD');self.a.admit(full)
        pending,_=planned_unit(self.root,'g0002-u00000','EF')
        start=time.monotonic()
        with patch('unit_runner._materialize_and_inspect') as materialize:
            result=run_cpu(pending,[],2,capacity_wait=.1)
        self.assertEqual(result['state'],'admission_blocked');materialize.assert_not_called()
        self.assertGreaterEqual(time.monotonic()-start,.1)
        self.assertLess(time.monotonic()-start,2)
        self.assertFalse(pending.journal_path.exists());self.assertFalse(pending.scratch.exists())

    def test_cleanup_waits_for_independent_census_lock(self):
        from resource_admission import cleanup
        unit,docs=planned_unit(self.root,'g0001-u00000','A');self.a.admit(unit,docs['A'])
        fixture_materialize(unit,docs['A'],[])
        path=unit.scratch/docs['A']['document_id'];started=threading.Event()
        def delete():started.set();cleanup(path)
        with ThreadPoolExecutor(max_workers=1) as executor:
            with self.a.locked():
                future=executor.submit(delete);self.assertTrue(started.wait(1))
                time.sleep(.05);self.assertTrue(path.exists());self.assertFalse(future.done())
            future.result(timeout=2)
        self.assertFalse(path.exists());self.assertIn(docs['A']['document_id'],self.a.snapshot()['active'])

    def test_model_pass_discovers_later_cpu_task_while_slow_request_runs(self):
        unit,docs=planned_unit(self.root,'g0001-u00000','AB')
        first=docs['A'];second=docs['B'];gate=threading.Event();started=threading.Event();later_done=threading.Event()
        self.a.admit(unit,first);fixture_materialize(unit,first,[]);fixture_extract(unit,first['document_id'])
        unit.record(first['document_id'],'running',stage='extracted')
        append_jsonl(unit.folder/'models/chandra.tasks.jsonl',[{'doc':first['document_id'],'key':'A:model','task':{}}])
        def model(item,endpoint,model):
            if item['doc']==first['document_id']:
                started.set();self.assertTrue(gate.wait(5))
            else:later_done.set()
            return {'status':'success'}
        with patch('unit_runner._run_chandra_task',model),ThreadPoolExecutor(max_workers=1) as executor:
            future=executor.submit(run_models,unit,'chandra','unused','sim',2)
            try:
                self.assertTrue(started.wait(2))
                self.assertEqual(self.cpu(unit)['extracted'],1)
                append_jsonl(unit.folder/'models/chandra.tasks.jsonl',[{'doc':second['document_id'],'key':'B:model','task':{}}])
                self.assertTrue(later_done.wait(2));self.assertFalse(gate.is_set())
            finally:gate.set()
            self.assertEqual(future.result()['processed'],2)

    def test_old_schema_rejected_without_rewriting_root(self):
        path=self.root/'admission.json';value={'schema':'work-admission-1','active':{}}
        path.write_text(json.dumps(value));before=path.read_bytes()
        with self.assertRaises(ValueError):self.a.snapshot()
        self.assertEqual(path.read_bytes(),before)

    def test_document_release_does_not_wait_for_publication(self):
        unit,_=planned_unit(self.root,'g0001-u00000','AB');self.cpu(unit);run_commit(unit)
        snap=self.a.snapshot();self.assertEqual(snap['active'],{});self.assertEqual(snap['released_documents'],2)
        self.assertGreater(snap['telemetry']['staging']['allocated_bytes'],0)
        self.publish();self.publish();snap=self.a.snapshot()
        self.assertEqual(snap['retirements'],1);self.assertEqual(snap['telemetry']['usage']['allocated_bytes'],0)


if __name__=='__main__':unittest.main()
