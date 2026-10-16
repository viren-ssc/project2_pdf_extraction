"""Bounded production-CLI refill: resume, capacity, terminal and wall time."""
import gzip
import hashlib
import multiprocessing
import os
import signal
from concurrent.futures import ThreadPoolExecutor
from control_state import HistoricalUnitState
from pipeline_refill import parser, run, work_view
from resource_admission import Admission, AdmissionBlocked
from test_unit_compaction import sealed, generation_proof, crash
from unit_compaction import compact_unit
from unit_runner import run_commit, run_models
from warc_pipeline import command_models
from work_units import WorkUnit, append_jsonl, list_units, read_jsonl, write_atomic
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from pipeline_refill import run, parser, invoke, work_view


def view(**changes):
    value=dict(cpu=1,committed=0,extracted=0,final_tasks=0,nonterminal_units=1,
               commit_ready=0,terminal_units=0,unpublished_segments=0,
               published_shards=0,compacted_units=0,compaction_backlog=0,
               live_claims=0,cpu_claims=0,terminal=False,
               models={k:dict(total_tasks=0,runnable_documents=0,owned_documents=0)
                       for k in ('chandra','granite')})
    value.update(changes);return value


class RefillTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def args(self,role='cpu',**changes):
        args=parser().parse_args(['--root',str(self.root),'--role',role,
                                 '--budget-seconds','60','--stop-margin','5',
                                 '--interval','1','--max-passes','4'])
        for key,value in changes.items():setattr(args,key,value)
        return args

    def execute(self,args,snapshots,codes):
        calls=[];delays=[];out=io.StringIO();values=iter(snapshots);statuses=iter(codes)
        def stage(command,deadline,stop):calls.append(command);return next(statuses)
        with contextlib.redirect_stdout(out):
            code=run(args,snapshot=lambda _:next(values),execute=stage,sleep=delays.append,clock=lambda:0)
        return code,calls,delays,[json.loads(line) for line in out.getvalue().splitlines()]

    def test_capacity_three_waits_and_resumes_to_terminal(self):
        a=view();b=view(cpu=0,extracted=1,commit_ready=1)
        code,calls,delays,records=self.execute(self.args(),[a,a,a,b,view(terminal=True)],[3,0])
        self.assertEqual(code,0);self.assertEqual(len(calls),2);self.assertEqual(delays,[1])
        self.assertTrue(any(r.get('capacity') for r in records if r['event']=='refill_wait'))
        self.assertEqual(records[-1]['reason'],'terminal')

    def test_model_idle_lane_waits_for_later_cpu_then_refills(self):
        a=view(live_claims=1,cpu_claims=1)
        b=view(cpu=0,models={'chandra':dict(total_tasks=1,runnable_documents=1,owned_documents=0),
                            'granite':dict(total_tasks=0,runnable_documents=0,owned_documents=0)})
        code,calls,delays,records=self.execute(self.args('models',kind='chandra',endpoint='ready',model_id='m'),
                                               [a,a,b,view(terminal=True)],[0])
        self.assertEqual(code,0);self.assertEqual(len(calls),1);self.assertEqual(delays,[1])
        self.assertIn('--concurrency',calls[0]);self.assertEqual(calls[0][-1],'1')

    def test_no_work_exit_does_not_spin_or_invoke_cli(self):
        code,calls,delays,rows=self.execute(self.args('models',kind='granite',endpoint='ready',model_id='m'),
                                           [view(cpu=0)],[])
        self.assertEqual(code,0);self.assertFalse(calls);self.assertFalse(delays)
        self.assertEqual(rows[-1]['reason'],'no_runnable_work')

    def test_real_stage_error_propagates(self):
        code,calls,_,_=self.execute(self.args(),[view()],[7])
        self.assertEqual(code,7);self.assertEqual(len(calls),1)

    def test_restart_uses_existing_state_and_records_new_invocation(self):
        first=self.execute(self.args(),[view()],[124])
        second=self.execute(self.args(),[view(terminal=True)],[])
        self.assertEqual(first[0],0);self.assertEqual(second[0],0)
        self.assertNotEqual(first[3][0]['invocation'],second[3][0]['invocation'])
        self.assertEqual(first[3][-1]['reason'],'wall_time_or_signal')
        self.assertEqual(second[3][-1]['reason'],'terminal')

    def test_expired_budget_starts_no_child(self):
        times=iter([0,60])
        with contextlib.redirect_stdout(io.StringIO()):
            code=run(self.args(),clock=lambda:next(times),
                     snapshot=lambda _:self.fail('snapshot beyond wall-time budget'))
        self.assertEqual(code,0)

    def test_process_group_stops_at_wall_time(self):
        started=time.monotonic()
        code=invoke([sys.executable,'-c','import time;time.sleep(60)'],started+.15,threading.Event())
        self.assertEqual(code,124);self.assertLess(time.monotonic()-started,3)

    def test_stalled_downstream_preserves_capacity_exit_three(self):
        a=view(cpu=0,commit_ready=1)
        code,calls,delays,rows=self.execute(self.args('downstream'),[a,a],[3,0,0])
        self.assertEqual(code,3);self.assertEqual(len(calls),3);self.assertFalse(delays)
        self.assertEqual(rows[-1]['reason'],'capacity_stalled')

    def test_accounting_fault_is_not_treated_as_capacity(self):
        from warc_pipeline import stage_exit
        self.assertEqual(stage_exit(dict(state='resource_paused',reason='allocation_allowance_exceeded')),4)
        self.assertEqual(stage_exit(dict(state='resource_paused',reason='cleanup_incomplete')),4)
        self.assertEqual(stage_exit(dict(state='resource_paused',reason='inflight_high_water')),3)
        self.assertEqual(stage_exit(dict(state='admission_blocked',reason='active_work_budget')),3)

    def test_exhausted_terminal_task_backlog_does_not_keep_model_lane_alive(self):
        terminal_backlog=view(cpu=0,models={
            'chandra':dict(total_tasks=3,runnable_documents=0,owned_documents=0),
            'granite':dict(total_tasks=0,runnable_documents=0,owned_documents=0)})
        code,calls,delays,rows=self.execute(self.args('models',kind='chandra',endpoint='ready',model_id='m'),
                                           [terminal_backlog],[])
        self.assertEqual(code,0);self.assertFalse(calls);self.assertFalse(delays)
        self.assertEqual(rows[-1]['reason'],'no_runnable_work')

    def test_work_view_distinguishes_total_from_runnable_owned_documents(self):
        from test_model_distribution import DistributionTests
        from resource_admission import Admission
        from work_units import append_jsonl
        case=DistributionTests();case.setUp()
        self.addCleanup(case.doCleanups)
        case.tasks('chandra','A',3);case.tasks('chandra','B',1)
        with Admission(case.root).claim(case.unit,case.documents[0],'model_running',
                                       model_kind='chandra',endpoint='c0'):
            with patch('publication_manifest.load_publication_manifest',
                       side_effect=AssertionError('Unbounded publication history read')):
                current=work_view(case.root)
            self.assertEqual(current['models']['chandra']['total_tasks'],4)
            self.assertEqual(current['models']['chandra']['runnable_documents'],1)
            self.assertEqual(current['models']['chandra']['owned_documents'],1)
            self.assertEqual(current['model_claims'][0]['endpoint'],'c0')


def runnable(root, kind, name='g0002-u00000', count=2):
    unit = WorkUnit(root, name)
    docs = [dict(document_id=hashlib.sha256(f'{name}-{kind}-{i}'.encode()).hexdigest(), sources=[])
            for i in range(count)]
    write_atomic(unit.folder/'plan.jsonl.gz', gzip.compress(
        ''.join(json.dumps(d)+'\n' for d in docs).encode()))
    Admission(root).admit(unit)
    for doc in docs:
        unit.record(doc['document_id'], 'running', stage='extracted')
    append_jsonl(unit.folder/f'models/{kind}.tasks.jsonl', [
        dict(key=f"{d['document_id']}:{kind}",doc=d['document_id'],task={}) for d in docs])
    return unit, docs



def many_terminal(root, count=12):
    """Real Q3D-eligible terminal failures, including final model evidence."""
    units=[]
    for i in range(count):
        unit=WorkUnit(root,f'g0003-u{i:05d}')
        doc=hashlib.sha256(f'failed-{i}'.encode()).hexdigest()
        write_atomic(unit.folder/'plan.jsonl.gz',gzip.compress((json.dumps(dict(
            document_id=doc,sources=[dict(archive='/fixture.warc',record_offset=i)]))+'\n').encode()))
        Admission(root).admit(unit)
        unit.record(doc,'extraction_failure',stage='extract',error='fixture')
        if i%2:
            for kind in ('chandra','granite'):
                append_jsonl(unit.folder/f'models/{kind}.tasks.jsonl',[dict(key=doc,doc=doc,task={})])
                append_jsonl(unit.folder/f'models/{kind}.results.jsonl',[dict(key=doc,doc=doc,final=True,attempt=1)])
        run_commit(unit)
        units.append(unit)
    generation_proof(root,units,3)
    return units



def hold_snapshot(root, ready):
    with HistoricalUnitState(Path(root),'g0001-u00000').read():
        ready.set()
        time.sleep(60)



class RefillCompactionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def compact(self,unit):
        result=compact_unit(self.root,unit.unit_id)
        self.assertEqual(result['state'],'compacted',result)
        self.assertFalse(unit.folder.exists())

    def race_lane(self,kind):
        old,_=sealed(self.root,count=1)
        active,docs=runnable(self.root,kind)
        original=list_units;observed=[];executed=[];rows=[]
        def enumerate_then_compact(root):
            candidates=original(root)
            if not observed:
                self.assertIn(old.unit_id,[u.unit_id for u in candidates])
                observed.append(old.unit_id);self.compact(old)
                self.assertTrue(HistoricalUnitState(root,old.unit_id).refill_snapshot()['committed'])
            return candidates
        def execute(command,deadline,stop):
            args=argparse.Namespace(root=str(self.root),unit=None,kind=kind,endpoint='http://fixture',
                                    model_id='fixture',concurrency=1,retry_failed=False)
            return command_models(args)
        def infer(item,*_):executed.append(item['doc']);return dict(status='success')
        args=parser().parse_args(['--root',str(self.root),'--role','models','--kind',kind,
                                 '--endpoint','http://fixture','--model-id','fixture',
                                 '--budget-seconds','30','--stop-margin','1','--max-passes','3'])
        output=io.StringIO()
        with patch('pipeline_refill.list_units',enumerate_then_compact), \
             patch('warc_pipeline.verify_endpoint_model'), \
             patch(f'unit_runner._run_{kind}_task',infer),contextlib.redirect_stdout(output):
            self.assertEqual(run(args,execute=execute),0)
        self.assertEqual(set(executed),{d['document_id'] for d in docs})
        results=list(read_jsonl(active.folder/f'models/{kind}.results.jsonl'))
        self.assertEqual(len(results),len(docs));self.assertEqual(len({r['key'] for r in results}),len(docs))
        self.assertTrue(all(r['final'] and r['attempt']==1 for r in results))
        rows=[json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(rows[-1]['reason'],'no_runnable_work')

    def test_chandra_refill_compaction_after_enumeration(self):self.race_lane('chandra')
    def test_granite_refill_compaction_after_enumeration(self):self.race_lane('granite')

    def test_commit_receipt_survives_physical_deletion(self):
        unit,_=sealed(self.root,count=1)
        resolver=HistoricalUnitState(self.root,unit.unit_id)
        receipt=resolver.commit();self.compact(unit)
        logical=resolver.commit()
        self.assertEqual(logical,{k:receipt[k] for k in logical})
        self.assertTrue(resolver.compact)

    def test_compacted_unit_has_no_runnable_work_or_resurrection(self):
        unit,_=sealed(self.root,count=1);self.compact(unit)
        snapshot=HistoricalUnitState(self.root,unit.unit_id).refill_snapshot()
        self.assertTrue(snapshot['committed']);self.assertTrue(snapshot['compacted'])
        self.assertEqual(snapshot['workable'],[]);self.assertEqual(snapshot['models'],{})
        for kind in ('chandra','granite'):
            self.assertEqual(run_models(unit,kind,'fixture','fixture'),{'state':'retired'})
        self.assertFalse(unit.folder.exists())

    def test_active_physical_snapshot_is_detached(self):
        unit,docs=runnable(self.root,'granite')
        snapshot=HistoricalUnitState(self.root,unit.unit_id).refill_snapshot()
        self.assertFalse(snapshot['committed']);self.assertFalse(snapshot['compacted'])
        self.assertEqual(len(snapshot['workable']),2)
        unit.record(docs[0]['document_id'],'extraction_failure')
        self.assertEqual(snapshot['states'][docs[0]['document_id']]['state'],'running')

    def test_many_compacted_stale_candidates(self):
        units=many_terminal(self.root);candidates=list_units(self.root)
        for unit in units:self.compact(unit)
        with patch('pipeline_refill.list_units',return_value=candidates):
            current=work_view(self.root)
        self.assertEqual(current['cpu'],0);self.assertEqual(current['commit_ready'],0)
        self.assertTrue(current['terminal'])
        self.assertTrue(all(not u.folder.exists() for u in units))


    def test_killed_compactor_snapshot_restart(self):
        unit,_=sealed(self.root,count=1)
        context=multiprocessing.get_context('spawn')
        child=context.Process(target=crash,args=(str(self.root),'after_commit'))
        child.start();child.join(15)
        if child.is_alive():child.kill();child.join();self.fail('compactor hung')
        self.assertEqual(child.exitcode,-signal.SIGKILL)
        self.assertTrue(unit.folder.exists())
        logical=HistoricalUnitState(self.root,unit.unit_id).refill_snapshot()
        self.assertTrue(logical['committed']);self.assertTrue(logical['compacted'])
        self.compact(unit);self.assertTrue(work_view(self.root)['terminal'])

    def test_commit_lane_compacted_before_lease_is_normal(self):
        from warc_pipeline import command_commit
        unit,_=sealed(self.root,count=1)
        # Match the real gap after the CLI's uncommitted advisory check.
        lease = WorkUnit.lease
        def acquire_after_compaction(candidate, *args, **kwargs):
            self.compact(candidate)
            return lease(candidate, *args, **kwargs)
        with patch.object(WorkUnit,'is_committed',return_value=False), \
             patch.object(WorkUnit,'lease',acquire_after_compaction):
            self.assertEqual(command_commit(argparse.Namespace(root=str(self.root),unit=None,segment_size=100)),0)
        self.assertFalse(unit.folder.exists())

    def test_unrelated_compaction_finishes_during_live_model_request(self):
        historical,_=sealed(self.root,count=1)
        active,_=runnable(self.root,'granite',count=1)
        entered=threading.Event();release=threading.Event()
        def inference(*args):
            entered.set()
            if not release.wait(10):raise TimeoutError('model request gate')
            return {'status':'success'}
        with patch('unit_runner._run_granite_task',inference),ThreadPoolExecutor(max_workers=2) as pool:
            model=pool.submit(run_models,active,'granite','g0','fixture')
            try:
                self.assertTrue(entered.wait(5))
                compact=pool.submit(compact_unit,self.root,historical.unit_id)
                self.assertEqual(compact.result(timeout=5)['state'],'compacted')
                self.assertFalse(historical.folder.exists());self.assertFalse(model.done())
            finally:release.set()
            self.assertEqual(model.result(timeout=5)['processed'],1)

    def test_sigkill_snapshot_reader_releases_cross_process_ownership(self):
        unit,_=sealed(self.root,count=1)
        context=multiprocessing.get_context('spawn');ready=context.Event()
        child=context.Process(target=hold_snapshot,args=(str(self.root),ready));child.start()
        try:
            self.assertTrue(ready.wait(10))
            child.kill();child.join(10)
            self.assertEqual(child.exitcode,-signal.SIGKILL)
            self.compact(unit)
            self.assertTrue(HistoricalUnitState(self.root,unit.unit_id).refill_snapshot()['committed'])
            self.assertTrue(work_view(self.root)['terminal'])
        finally:
            if child.is_alive():child.kill();child.join(10)

    def test_retry_snapshot_follows_active_retry_without_original_work(self):
        from warc_pipeline import command_retry
        unit,ids=sealed(self.root,failures={0:'extraction_failure'},count=1);self.compact(unit)
        with contextlib.redirect_stdout(io.StringIO()):
            command_retry(argparse.Namespace(root=str(self.root),unit=[unit.unit_id],states=['extraction_failure'],
                                            reopen=True,document=None,reason='race test'))
        original=HistoricalUnitState(self.root,unit.unit_id).refill_snapshot()
        self.assertTrue(original['compacted']);self.assertFalse(original['committed'])
        self.assertEqual(original['workable'],[])
        retries=list_units(self.root);self.assertEqual(len(retries),1)
        self.assertFalse(HistoricalUnitState(self.root,retries[0].unit_id).refill_snapshot()['compacted'])



if __name__ == '__main__':
    unittest.main()
