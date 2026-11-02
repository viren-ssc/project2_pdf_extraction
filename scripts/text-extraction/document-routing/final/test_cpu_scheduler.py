"""P3A long tails, bounded supply, claims, retries and crash recovery."""
import os
from generation_plan import materialize_unit
from test_rolling_admission import fixture_extract, fixture_materialize
from work_units import WorkUnit, unit_ids
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import argparse
import contextlib
import hashlib
import io
import json
import multiprocessing
from pathlib import Path
import signal
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import cpu_scheduler
from cpu_scheduler import CPUScheduler, run_cpu_pool
from control_state import HistoricalUnitState
from generation_plan import materialize_unit, next_planned_unit
from resource_admission import Admission
from test_q3c_bounded import write_candidates
from test_rolling_admission import fixture_materialize, fixture_extract
from test_s1_pipeline import pdf_bytes
from test_unit_compaction import sealed
from unit_compaction import compact_unit
from unit_runner import run_cpu, run_commit
from work_units import WorkUnit, list_units, plan_generation, unit_ids


def make_plan(root, count=12, size=4):
    rows=[]
    for i in range(count):
        payload=pdf_bytes(f'p3a-input-{i}');doc=hashlib.sha256(payload).hexdigest()
        source=root/'inputs'/f'{doc}.pdf';source.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        source.write_bytes(payload)
        rows.append(dict(type='candidate',kind='pdf',sha256=doc,archive=str(source),
                         record_offset=0,zip_member=None,size_bytes=len(payload),url=f'https://fixture/{i}'))
    shard=root/'discovery/x.jsonl';write_candidates(shard,rows)
    return plan_generation(root,1,[shard],size)


def simulated_jobs(extract):
    """Only extraction is stubbed; production preparation/claim/results run."""
    def drive(next_job, workers, **kwargs):
        def worker():
            while (job:=next_job()) is not None:
                unit,doc,prepare,on_result,release=job
                try:
                    with ExitStack() as ownership:
                        if not prepare(doc,ownership):continue
                        result=extract(unit,doc)
                        on_result(dict(doc=doc,ok=True,seconds=0) if result is None else result)
                finally:release()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for future in [pool.submit(worker) for _ in range(workers)]:future.result()
    return drive


def killed_pool(root,ready):
    def extract(unit,doc):ready.set();time.sleep(60)
    with patch('unit_runner._materialize_and_inspect',fixture_materialize),patch('cpu_scheduler._extract_jobs',simulated_jobs(extract)):
        run_cpu_pool(Path(root),[],2,emit=lambda row:None)


class CPUSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.a=Admission(self.root)

    def pool(self,extract=lambda u,d:None,workers=4,units=None,wait=0):
        with patch('unit_runner._materialize_and_inspect',fixture_materialize),patch('cpu_scheduler._extract_jobs',simulated_jobs(extract)):
            return run_cpu_pool(self.root,[],workers,wait,units,emit=lambda row:None)

    def test_three_32_pdf_units_refill_before_slow_first_unit_finishes(self):
        manifest=make_plan(self.root,96,32);names=list(unit_ids(manifest))
        before={n:WorkUnit(self.root,n).documents() for n in names};slow=before[names[0]][0]['document_id']
        gate=threading.Event();began=threading.Event();later=threading.Event();initial=threading.Barrier(4);seen=[];peak=[0];lock=threading.Lock()
        def extract(unit,doc):
            with lock:
                self.assertNotIn(doc,seen);seen.append(doc)
                peak[0]=max(peak[0],sum(bool(x.get('claim')) for x in self.a.read_state()['active'].values()))
                if unit.unit_id!=names[0]:later.set()
                startup=len(seen)<=4
            # Prove all four slots can start. A 5ms synthetic job can finish
            # before its peer prepares, making peak sampling scheduler-dependent.
            if startup:initial.wait(timeout=5)
            if doc==slow:began.set();self.assertTrue(gate.wait(20))
            else:time.sleep(.005)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(self.pool,extract)
            try:
                self.assertTrue(began.wait(5));self.assertTrue(later.wait(15));self.assertFalse(future.done())
                self.assertIn('claim',self.a.read_state()['active'][slow])
                self.assertFalse(WorkUnit(self.root,names[0]).is_committed())
                self.assertIn(slow,[d['document_id'] for d in WorkUnit(self.root,names[0]).workable()])
            finally:gate.set()
            self.assertEqual(future.result(timeout=30)['extracted'],96)
        self.assertEqual(peak[0],4);self.assertEqual(len(seen),len(set(seen)))
        self.assertEqual({n:WorkUnit(self.root,n).documents() for n in names},before)

    def test_old_dispatcher_strands_capacity_at_unit_tail(self):
        names=list(unit_ids(make_plan(self.root,8,4)));slow=WorkUnit(self.root,names[0]).documents()[0]['document_id']
        gate=threading.Event();tail=threading.Event();started=[];fast_done=[]
        def old_extract(unit,ids,workers,callback,prepare=None):
            def extract(u,d):
                started.append((u.unit_id,d))
                if d==slow:self.assertTrue(gate.wait(10))
                else:
                    fast_done.append(d)
                    if len(fast_done)==3:tail.set()
            iterator=iter(ids);lock=threading.Lock()
            def next_job():
                with lock:doc=next(iterator,None)
                return None if doc is None else (unit,doc,prepare,callback,lambda:None)
            simulated_jobs(extract)(next_job,workers)
        def old():
            with patch('unit_runner._materialize_and_inspect',fixture_materialize),patch('unit_runner._extract',old_extract):
                for name in names:run_cpu(WorkUnit(self.root,name),[],4)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(old)
            try:
                self.assertTrue(tail.wait(5));self.assertEqual({n for n,_ in started},{names[0]})
                self.assertFalse((self.root/'units'/names[1]).exists())
            finally:gate.set()
            future.result(timeout=10)
        self.assertEqual(len(started),8)

    def test_active_cap_four_and_frozen_calls_do_not_grow(self):
        make_plan(self.root);self.a.configure({'max_active_documents':4});peak=[]
        self.pool(lambda u,d:peak.append(len(self.a.read_state()['active'])),8)
        before={str(p.relative_to(self.root)) for p in self.root.rglob('*')}
        for _ in range(3):self.assertEqual(self.pool()['extracted'],0)
        self.assertEqual(before,{str(p.relative_to(self.root)) for p in self.root.rglob('*')})
        self.assertEqual(max(peak),4);self.assertEqual(len(list_units(self.root)),1)

    def test_capacity_release_refills_before_older_pdf_finishes(self):
        make_plan(self.root,8,4);self.a.configure({'max_active_documents':4})
        first=WorkUnit(self.root,'g0001-u00000');slow=first.documents()[0]['document_id']
        gate=threading.Event();full=threading.Event();later=threading.Event()
        def extract(u,d):
            if d==slow:self.assertTrue(gate.wait(20))
            else:
                fixture_extract(u,d)
                if u.unit_id!=first.unit_id:later.set()
                if len(self.a.read_state()['active'])==4:full.set()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(self.pool,extract)
            try:
                self.assertTrue(full.wait(8));deadline=time.monotonic()+8
                while sum(x.get('stage')=='extracted' for x in first.states().values())<3 and time.monotonic()<deadline:time.sleep(.01)
                self.assertEqual(run_commit(first)['committed'],3)
                self.assertTrue(later.wait(8));self.assertIn('claim',self.a.read_state()['active'][slow]);self.assertFalse(first.is_committed())
            finally:gate.set()
            future.result(timeout=20)
        self.assertLessEqual(len(self.a.read_state()['active']),4)

    def test_open_unit_and_control_backlog_caps(self):
        for setting,reason in [({'max_open_units':1},'active_work_budget'),({'max_uncompacted_units':1},'control_state_high_water')]:
            with self.subTest(setting=setting),tempfile.TemporaryDirectory() as td:
                root=Path(td);make_plan(root);Admission(root).configure(setting)
                with patch('unit_runner._materialize_and_inspect',fixture_materialize),patch('cpu_scheduler._extract_jobs',simulated_jobs(lambda u,d:None)):
                    result=run_cpu_pool(root,[],4,emit=lambda row:None)
                self.assertEqual(result['reason'],reason);self.assertEqual(len(list_units(root)),1)
                self.assertFalse((root/'units/g0001-u00001').exists())

    def test_staging_and_scratch_capacity_cannot_be_bypassed(self):
        for setting in ({'max_staging_bytes':1},{'max_temp_entries':40},{'max_temp_bytes':134217729}):
            with self.subTest(setting=setting),tempfile.TemporaryDirectory() as td:
                root=Path(td);make_plan(root);Admission(root).configure(setting)
                with patch('unit_runner._materialize_and_inspect') as inspect:result=run_cpu_pool(root,[],4,emit=lambda row:None)
                self.assertIn(result.get('state'),('admission_blocked','resource_paused'))
                inspect.assert_not_called();self.assertFalse((root/'scratch').exists())

    def test_live_peer_claim_not_stolen(self):
        make_plan(self.root,8,4);unit=materialize_unit(self.root,'g0001-u00000');doc=unit.documents()[0]
        with self.a.claim(unit,doc,'cpu_processing'):
            token=self.a.read_state()['active'][doc['document_id']]['claim']['token'];seen=[]
            self.assertEqual(self.pool(lambda u,d:seen.append(d))['extracted'],7)
            self.assertNotIn(doc['document_id'],seen)
            self.assertEqual(self.a.read_state()['active'][doc['document_id']]['claim']['token'],token)

    def test_unreadable_cpu_exception_and_retryable_failure_do_not_block(self):
        make_plan(self.root,8,4);unit=WorkUnit(self.root,'g0001-u00000');docs=unit.documents();seen=[]
        def inspect(u,d,p):
            if d['document_id']==docs[0]['document_id']:raise ValueError('source_hash_mismatch')
            fixture_materialize(u,d,p)
        def extract(u,d):
            seen.append(d)
            if d==docs[1]['document_id']:return dict(doc=d,ok=False,state='extraction_failure',error='CPU exception')
            if d==docs[2]['document_id']:return dict(doc=d,ok=False,state='resource_failure',error='killed extractor')
        with patch('unit_runner._materialize_and_inspect',inspect),patch('cpu_scheduler._extract_jobs',simulated_jobs(extract)):
            result=run_cpu_pool(self.root,[],4,emit=lambda row:None)
        self.assertEqual(result['failed'],3);self.assertEqual(result['extracted'],5)
        self.assertEqual(unit.states()[docs[0]['document_id']]['state'],'invalid_input')
        self.assertEqual(seen.count(docs[2]['document_id']),1)
        self.assertEqual(self.pool()['extracted'],1)

    def test_sigkill_restart_recovers_claims_without_repeating_completed_work(self):
        make_plan(self.root);self.pool(workers=2,units=['g0001-u00002'])
        completed=set(WorkUnit(self.root,'g0001-u00002').states())
        ctx=multiprocessing.get_context('spawn');ready=ctx.Event();child=ctx.Process(target=killed_pool,args=(str(self.root),ready));child.start()
        try:
            self.assertTrue(ready.wait(60), f'Spawned test child did not reach claimed work; exitcode={child.exitcode}')
            self.assertTrue(any(v.get('claim') for v in self.a.read_state()['active'].values()))
            child.kill();child.join(10);self.assertEqual(child.exitcode,-signal.SIGKILL)
            seen=[];self.assertEqual(self.pool(lambda u,d:seen.append(d))['extracted'],8)
            self.assertFalse(completed.intersection(seen));self.assertEqual(len(seen),len(set(seen)))
            self.assertFalse(any(v.get('claim') for v in self.a.read_state()['active'].values()))
            self.assertEqual(len(self.a.read_state()['active']),12)
        finally:
            if child.is_alive():child.kill();child.join(10)

    def test_compacted_original_with_active_retry_selection(self):
        original,ids=sealed(self.root,failures={0:'extraction_failure'},count=1)
        self.assertEqual(compact_unit(self.root,original.unit_id)['state'],'compacted')
        from warc_pipeline import command_retry
        with contextlib.redirect_stdout(io.StringIO()):command_retry(argparse.Namespace(root=str(self.root),unit=[original.unit_id],states=['extraction_failure'],reopen=True,document=None,reason='P3A'))
        def prepare_saved(unit,document,protected):
            source=self.root/'saved'/document['document_id']/'source.pdf'
            document={**document,'sources':[{**document['sources'][0],'archive':str(source),'size_bytes':source.stat().st_size}]}
            fixture_materialize(unit,document,protected)
        with patch('unit_runner._materialize_and_inspect',prepare_saved),patch('cpu_scheduler._extract_jobs',simulated_jobs(lambda u,d:None)):
            result=run_cpu_pool(self.root,[],2,units=[original.unit_id],emit=lambda row:None)
        self.assertEqual(result['extracted'],1);self.assertFalse(original.folder.exists())
        self.assertEqual(list_units(self.root)[0].documents()[0]['document_id'],ids[0])

    def test_compaction_after_enumeration_uses_historical_authority(self):
        original,_=sealed(self.root,count=1)
        # Use another generation to preserve the original's generation proof.
        from test_rolling_admission import planned_unit
        planned_unit(self.root,'g0002-u00000','ABCD');real=list_units;once=[]
        def enumerate_then_compact(root):
            units=real(root)
            if not once:once.append(True);compact_unit(root,original.unit_id)
            return units
        with patch('cpu_scheduler.list_units',enumerate_then_compact):result=self.pool()
        self.assertFalse(original.folder.exists());self.assertEqual(result['extracted'],4)

    def test_slow_p2_preparation_does_not_block_other_units(self):
        make_plan(self.root,8,4);materialize_unit(self.root,'g0001-u00001')
        from test_generation_plan import gated_materializer
        ctx=multiprocessing.get_context('spawn');ready,gate=ctx.Event(),ctx.Event();child=ctx.Process(target=gated_materializer,args=(str(self.root),ready,gate));child.start()
        try:
            self.assertTrue(ready.wait(10));self.assertEqual(self.pool()['extracted'],4);self.assertTrue(child.is_alive())
            self.assertIn('materialization',self.a.read_state()['units']['g0001-u00000'])
        finally:
            gate.set();child.join(10)
            if child.is_alive():child.kill();child.join(10)

    def test_nonblocking_materializer_uses_same_process_mutex(self):
        from generation_plan import materializer_lock
        make_plan(self.root,4,4)
        with materializer_lock(self.root,'g0001-u00000'),ThreadPoolExecutor(max_workers=1) as pool:
            job=pool.submit(materialize_unit,self.root,'g0001-u00000',blocking=False)
            with self.assertRaises(BlockingIOError):job.result(timeout=2)
        self.assertIsNotNone(materialize_unit(self.root,'g0001-u00000',blocking=False))

    def test_indexed_future_selection_no_document_scan(self):
        make_plan(self.root,1000,1)
        with patch.object(WorkUnit,'documents',side_effect=AssertionError('corpus scan')):
            self.assertEqual(next_planned_unit(self.root,exclude=['g0001-u00000','g0001-u00001']),'g0001-u00002')
        self.assertFalse((self.root/'units').exists())

    def test_empty_work_bounded_wait_no_busy_spin(self):
        self.a.configure({});calls=[];original=cpu_scheduler.next_planned_unit;began=time.monotonic()
        def lookup(*a,**k):calls.append(1);return original(*a,**k)
        with patch('cpu_scheduler.next_planned_unit',lookup):result=self.pool(workers=2,wait=.05)
        self.assertEqual(result['extracted'],0);self.assertLessEqual(len(calls),6);self.assertLess(time.monotonic()-began,3)

    def test_competing_lanes_do_not_duplicate_extraction(self):
        make_plan(self.root,16,4);seen=[];lock=threading.Lock()
        def extract(u,d):
            with lock:self.assertNotIn(d,seen);seen.append(d)
            time.sleep(.01)
        with patch('unit_runner._materialize_and_inspect',fixture_materialize),patch('cpu_scheduler._extract_jobs',simulated_jobs(extract)):
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs=[pool.submit(run_cpu_pool,self.root,[],3,0,None,lambda row:None) for _ in range(2)]
                for job in jobs:job.result(timeout=25)
        self.assertEqual(len(seen),16);self.assertFalse(any(v.get('claim') for v in self.a.read_state()['active'].values()))

    def test_sigkill_extractor_records_failure_then_other_units_continue(self):
        import subprocess,sys,unit_runner
        make_plan(self.root,8,4)
        target=WorkUnit(self.root,'g0001-u00000').documents()[0]['document_id']
        original=subprocess.Popen
        program="import os,sys,json,signal\nfor line in sys.stdin:\n j=json.loads(line)\n if j['doc']==sys.argv[1]:os.kill(os.getpid(),signal.SIGKILL)\n print('S1RESULT '+json.dumps(dict(doc=j['doc'],ok=True)),flush=True)"
        def launch(command,**kwargs):return original([sys.executable,'-u','-c',program,target],**kwargs)
        with patch('unit_runner._materialize_and_inspect',fixture_materialize),patch('unit_runner.subprocess.Popen',launch):
            result=run_cpu_pool(self.root,[],2,emit=lambda row:None)
        self.assertEqual(result['failed'],1);self.assertEqual(result['extracted'],7)
        self.assertEqual(WorkUnit(self.root,'g0001-u00000').states()[target]['state'],'resource_failure')
        self.assertFalse(any(v.get('claim') for v in self.a.read_state()['active'].values()))

    def test_slow_result_persistence_does_not_hold_other_cpu_slots(self):
        import subprocess, sys, unit_runner
        make_plan(self.root, 2, 2)
        unit = WorkUnit(self.root, 'g0001-u00000')
        blocked, peer = [d['document_id'] for d in unit.documents()]
        entered, proceed, peer_persisted = threading.Event(), threading.Event(), threading.Event()
        original_process, original_append = subprocess.Popen, unit_runner.append_model_tasks
        program = "import sys,json\nfor line in sys.stdin:\n j=json.loads(line)\n print('S1RESULT '+json.dumps(dict(doc=j['doc'],ok=True)),flush=True)"
        def launch(command, **kwargs):
            return original_process([sys.executable, '-u', '-c', program], **kwargs)
        def append(unit, documents):
            if documents == [blocked]:
                entered.set()
                if not proceed.wait(8):
                    raise RuntimeError('result persistence gate timed out')
            value = original_append(unit, documents)
            if documents == [peer]:
                peer_persisted.set()
            return value
        with patch('unit_runner._materialize_and_inspect', fixture_materialize), \
             patch('unit_runner.subprocess.Popen', launch), \
             patch('unit_runner.append_model_tasks', append), ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(run_cpu_pool, self.root, [], 2, emit=lambda row: None)
            try:
                self.assertTrue(entered.wait(5))
                self.assertTrue(peer_persisted.wait(3), 'independent result waited for lane-wide persistence')
                deadline = time.monotonic()+5
                while self.a.read_state()['active'][peer].get('claim') and time.monotonic() < deadline:
                    time.sleep(.01)
                state = self.a.read_state()
                self.assertNotIn('claim', state['active'][peer])
                self.assertIn('claim', state['active'][blocked])
                self.assertEqual(unit.states()[peer]['stage'], 'extracted')
                self.assertEqual(len(state['active']), 2)
                self.assertTrue(all((unit.scratch/doc).exists() for doc in (blocked, peer)))
            finally:
                proceed.set()
                result = future.result(timeout=10)
        self.assertEqual(result['extracted'], 2)
        self.assertFalse(any(item.get('claim') for item in self.a.read_state()['active'].values()))

    def test_persistent_extractor_protocol_keeps_each_units_scratch(self):
        import unit_runner
        first=self.root/'scratch/g0001-u00000';second=self.root/'scratch/g0001-u00001';paths=[]
        stream=io.StringIO(json.dumps(dict(doc='a',scratch=str(first)))+'\n'+json.dumps(dict(doc='b',scratch=str(second)))+'\n')
        with patch('sys.stdin',stream),patch('pipeline.create_docling_converter',return_value=object()) as converter, \
             patch('pipeline.read_json',return_value=dict(page_count=1,document_is_scanned_candidate=False)), \
             patch('pipeline.run_docling_extraction',side_effect=lambda **kw:paths.append(kw['output_folder'])), \
             patch('forms.run_form_processing'),contextlib.redirect_stdout(io.StringIO()):
            unit_runner.extract_worker(first)
        self.assertEqual(paths,[first/'a',second/'b']);self.assertEqual(converter.call_count,1)

    def test_compacted_completed_stage_retires_without_writing_cpu_done(self):
        # Another process may publish/compact before this lane's pass event.
        make_plan(self.root, 8, 4)
        emitted = []
        scheduler = cpu_scheduler.CPUScheduler(self.root, [], emit=emitted.append)
        with patch('unit_runner._materialize_and_inspect', fixture_materialize):
            simulated_jobs(lambda u, d: fixture_extract(u, d))(scheduler.next_job, 2)
        units = list_units(self.root)
        for unit in units:
            self.assertEqual(run_commit(unit)['committed'], 4)
        from warc_pipeline import command_publish
        with contextlib.redirect_stdout(io.StringIO()):
            command_publish(argparse.Namespace(root=str(self.root), target_documents=25000, flush=True))
        self.assertTrue(all(HistoricalUnitState(self.root, u.unit_id).compact for u in units))
        self.assertEqual(scheduler.finish()['extracted'], 8)
        self.assertEqual(sum(row['extracted'] for row in emitted), 8)
        self.assertFalse(list_units(self.root))
        self.assertFalse(self.a.read_state()['active'])
        self.assertFalse(self.a.read_state()['units'])
        self.assertTrue(all(not unit.folder.exists() for unit in units))

    def test_live_stage_ownership_failure_is_not_hidden(self):
        make_plan(self.root, 1, 1)
        scheduler = cpu_scheduler.CPUScheduler(self.root, [], emit=lambda row: None)
        with patch('unit_runner._materialize_and_inspect', fixture_materialize):
            simulated_jobs(lambda u, d: None)(scheduler.next_job, 1)
        from work_units import LeaseHeld
        with patch.object(WorkUnit, 'event', side_effect=LeaseHeld('live writer busy')):
            with self.assertRaisesRegex(LeaseHeld, 'live writer busy'):
                scheduler.finish()
        self.assertFalse(HistoricalUnitState(self.root, 'g0001-u00000').compact)

    def test_materialization_refusal_summary_with_unit_detail_keeps_identity(self):
        name = next(iter(unit_ids(make_plan(self.root, 1, 1))))
        ready, gate = threading.Event(), threading.Event()
        emitted = []
        def checkpoint(phase):
            if phase == 'before_intent_cleanup':
                ready.set()
                if not gate.wait(15):
                    raise TimeoutError('P2 intent cleanup gate')
        with ThreadPoolExecutor(max_workers=1) as pool:
            materializer = pool.submit(materialize_unit, self.root, name, checkpoint)
            try:
                self.assertTrue(ready.wait(10))
                scheduler = CPUScheduler(self.root, [], emit=emitted.append)
                stage, doc = scheduler._candidate(scheduler.controller.read_state())
                with ExitStack() as ownership:
                    self.assertFalse(stage.prepare(doc, ownership))
                self.assertEqual(stage.blocked_detail[-1]['reason'], 'unit_materializing')
                self.assertEqual(stage.blocked_detail[-1]['unit'], name)
                scheduler._release(stage, doc)
                self.assertEqual(scheduler.finish()['blocked'], 1)
                self.assertEqual(emitted[0]['unit'], name)
                self.assertEqual(emitted[0]['reason'], 'unit_materializing')
                self.assertEqual(emitted[0]['blocked'], 1)
                self.assertIn('materialization', Admission(self.root).read_state()['units'][name])
                self.assertFalse(Admission(self.root).read_state()['active'])
            finally:
                gate.set()
                materializer.result(timeout=10)


def claim_until_killed(root, ready):
    scheduler = CPUScheduler(Path(root), [], lane_hint=5, emit=lambda row: None)
    with patch('unit_runner._materialize_and_inspect', fixture_materialize):
        _, doc, prepare, _, _ = scheduler.next_job()
        with ExitStack() as ownership:
            assert prepare(doc, ownership)
            ready.set()
            time.sleep(60)



class DiversificationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def concurrent_rounds(self, root, count, size, hints):
        """Freeze each advisory round, then hold winners through all attempts.

        Common front orders collide deterministically; real claims and CPU
        callbacks execute without random inputs or fake ownership.
        """
        names = list(unit_ids(make_plan(root, count, size)))
        before = {n: WorkUnit(root, n).documents() for n in names}
        for name in names:
            materialize_unit(root, name)
        schedulers = [CPUScheduler(root, [], lane_hint=h, emit=lambda row: None) for h in hints]
        barrier = threading.Barrier(len(hints), timeout=30)
        selected = [None] * len(hints)
        seen, tokens = [], []
        progress = [0] * len(hints)
        mutex = threading.Lock()
        def lane(index):
            scheduler = schedulers[index]
            for _ in range(count + 1):
                with scheduler.lock:
                    selected[index] = scheduler._candidate(scheduler.controller.read_state())
                barrier.wait()
                if not any(selected):
                    break
                job = selected[index]
                with ExitStack() as ownership:
                    prepared = job is not None and job[0].prepare(job[1], ownership)
                    barrier.wait()
                    if prepared:
                        stage, doc = job
                        token = Admission(root).read_state()['active'][doc]['claim']['token']
                        with mutex:
                            self.assertNotIn(doc, seen)
                            seen.append(doc)
                            tokens.append(token)
                            progress[index] += 1
                        fixture_extract(stage.unit, doc)
                        stage.on_result(dict(doc=doc, ok=True, seconds=0))
                    barrier.wait()
                if job:
                    scheduler._release(*job)
                barrier.wait()
            else:
                self.fail('bounded cohort did not drain')
            return scheduler.finish()
        with patch('unit_runner._materialize_and_inspect', fixture_materialize):
            with ThreadPoolExecutor(max_workers=len(hints)) as pool:
                results = list(pool.map(lane, range(len(hints))))
        self.assertEqual(len(seen), count)
        self.assertEqual(len(set(tokens)), count)
        self.assertFalse(any(v.get('claim') for v in Admission(root).read_state()['active'].values()))
        self.assertEqual({n: WorkUnit(root, n).documents() for n in names}, before)
        self.assertTrue(all(not s.orders and not s.cursors for s in schedulers))
        return sum(r['busy'] for r in results), progress

    def test_six_simultaneous_lanes_reduce_front_order_races(self):
        with tempfile.TemporaryDirectory() as control:
            baseline, _ = self.concurrent_rounds(Path(control), 36, 12, [0] * 6)
        candidate, progress = self.concurrent_rounds(self.root, 36, 12, list(range(6)))
        self.assertEqual(baseline, 36 * 5)
        self.assertLess(candidate, baseline / 3)
        self.assertTrue(all(progress), progress)

    def test_six_lanes_fallback_to_one_remaining_unit(self):
        collisions, progress = self.concurrent_rounds(self.root, 24, 24, list(range(6)))
        self.assertLess(collisions, 24 * 5 / 2)
        self.assertTrue(all(progress), progress)

    def test_single_lane_nonzero_hint_consumes_all_units(self):
        names = list(unit_ids(make_plan(self.root, 20, 4)))
        before = {n: WorkUnit(self.root, n).documents() for n in names}
        seen = []
        with patch('unit_runner._materialize_and_inspect', fixture_materialize), \
             patch('cpu_scheduler._extract_jobs', simulated_jobs(lambda u, d: seen.append(d))):
            result = run_cpu_pool(self.root, [], 3, lane_hint=17, emit=lambda row: None)
        self.assertEqual(result['extracted'], 20)
        self.assertEqual(len(set(seen)), 20)
        self.assertEqual({n: WorkUnit(self.root, n).documents() for n in names}, before)

    def test_lane_hint_precedence_and_safe_single_lane_default(self):
        cases = [({}, 0), ({'SLURM_PROCID': '4'}, 4),
                 ({'SLURM_PROCID': '0', 'SLURM_ARRAY_TASK_ID': '3'}, 3),
                 ({'S1_CPU_LANE_HINT': '8', 'SLURM_ARRAY_TASK_ID': '3'}, 8)]
        for env, expected in cases:
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                self.assertEqual(CPUScheduler(self.root, []).lane_hint, expected)
                self.assertEqual(CPUScheduler(self.root, [], lane_hint=11).lane_hint, 11)
        with self.assertRaises(ValueError):
            CPUScheduler(self.root, [], lane_hint=-1)

    def test_hint_order_is_repeatable_and_selection_advances_cursor(self):
        materialize_unit(self.root, next(iter(unit_ids(make_plan(self.root, 16, 16)))))
        schedulers = [CPUScheduler(self.root, [], lane_hint=3) for _ in range(2)]
        first = [s._candidate(s.controller.read_state()) for s in schedulers]
        self.assertEqual(first[0][1], first[1][1])
        for scheduler, job in zip(schedulers, first):
            scheduler._release(*job)
        second = [s._candidate(s.controller.read_state()) for s in schedulers]
        self.assertEqual(second[0][1], second[1][1])
        self.assertNotEqual(first[0][1], second[0][1])
        for scheduler, job in zip(schedulers, second):
            scheduler._release(*job)
            scheduler.finish()

    def test_killed_preferred_lane_survivors_drain_and_restart_skips_completed(self):
        names = list(unit_ids(make_plan(self.root, 24, 12)))
        before = {n: WorkUnit(self.root, n).documents() for n in names}
        for name in names:
            materialize_unit(self.root, name)
        context = multiprocessing.get_context('spawn')
        ready = context.Event()
        child = context.Process(target=claim_until_killed, args=(str(self.root), ready))
        child.start()
        try:
            self.assertTrue(ready.wait(15))
            self.assertTrue(any(v.get('claim') for v in Admission(self.root).read_state()['active'].values()))
            child.kill()
            child.join(10)
            self.assertEqual(child.exitcode, -signal.SIGKILL)
            seen = []
            mutex = threading.Lock()
            def extract(unit, doc):
                with mutex:
                    self.assertNotIn(doc, seen)
                    seen.append(doc)
            with patch('unit_runner._materialize_and_inspect', fixture_materialize), \
                 patch('cpu_scheduler._extract_jobs', simulated_jobs(extract)):
                with ThreadPoolExecutor(max_workers=5) as pool:
                    futures = [pool.submit(run_cpu_pool, self.root, [], 2,
                                           lane_hint=i, emit=lambda row: None) for i in range(5)]
                    self.assertEqual(sum(f.result(timeout=30)['extracted'] for f in futures), 24)
                self.assertEqual(run_cpu_pool(self.root, [], 2, lane_hint=5,
                                             emit=lambda row: None)['extracted'], 0)
            self.assertEqual(len(seen), 24)
            self.assertFalse(any(v.get('claim') for v in Admission(self.root).read_state()['active'].values()))
            self.assertEqual({n: WorkUnit(self.root, n).documents() for n in names}, before)
        finally:
            if child.is_alive():
                child.kill()
                child.join(10)

    def test_long_pdf_in_each_preferred_unit_does_not_strand_other_workers(self):
        names = list(unit_ids(make_plan(self.root, 24, 4)))
        for name in names:
            materialize_unit(self.root, name)
        slow = set()
        for hint in range(6):
            scheduler = CPUScheduler(self.root, [], lane_hint=hint)
            stage, doc = scheduler._candidate(scheduler.controller.read_state())
            slow.add(doc)
            scheduler._release(stage, doc)
            scheduler.finish()
        self.assertEqual(len(slow), 6)
        gate, all_slow, all_fast = threading.Event(), threading.Event(), threading.Event()
        seen_slow, seen_fast = set(), set()
        mutex = threading.Lock()
        def extract(unit, doc):
            with mutex:
                (seen_slow if doc in slow else seen_fast).add(doc)
                if len(seen_slow) == 6:
                    all_slow.set()
                if len(seen_fast) == 18:
                    all_fast.set()
            if doc in slow:
                self.assertTrue(gate.wait(30))
        with patch('unit_runner._materialize_and_inspect', fixture_materialize), \
             patch('cpu_scheduler._extract_jobs', simulated_jobs(extract)):
            with ThreadPoolExecutor(max_workers=6) as pool:
                futures = [pool.submit(run_cpu_pool, self.root, [], 2,
                                       lane_hint=i, emit=lambda row: None) for i in range(6)]
                try:
                    self.assertTrue(all_slow.wait(15))
                    self.assertTrue(all_fast.wait(15))
                finally:
                    gate.set()
                self.assertEqual(sum(f.result(timeout=30)['extracted'] for f in futures), 24)


    def test_busy_preferred_unit_falls_back_without_claim_theft(self):
        names = list(unit_ids(make_plan(self.root, 8, 4)))
        units = [materialize_unit(self.root, n) for n in names]
        scheduler = CPUScheduler(self.root, [], lane_hint=1, emit=lambda row: None)
        with ExitStack() as ownership:
            for document in units[1].documents():
                ownership.enter_context(Admission(self.root).claim(units[1], document, 'cpu_processing'))
            stage, doc = scheduler._candidate(scheduler.controller.read_state())
            self.assertEqual(stage.unit.unit_id, units[0].unit_id)
            scheduler._release(stage, doc)
            scheduler.finish()
        self.assertFalse(any(v.get('claim') for v in Admission(self.root).read_state()['active'].values()))



if __name__ == '__main__':
    unittest.main()
