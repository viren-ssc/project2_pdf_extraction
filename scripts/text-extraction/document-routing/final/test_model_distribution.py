"""Endpoint distribution, durable retry ownership and process-death recovery."""
import gzip
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from resource_admission import Admission
from work_units import WorkUnit, append_jsonl, write_atomic, read_jsonl
from unit_runner import run_models


class DistributionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.unit = WorkUnit(self.root, 'g0001-u00000')
        self.available = {}
        self.documents = [dict(document_id=label, sources=[]) for label in 'ABCDEFGHXYZ']
        write_atomic(self.unit.folder/'plan.jsonl.gz', gzip.compress(
            ''.join(json.dumps(d)+'\n' for d in self.documents).encode()))
        Admission(self.root).admit(self.unit)
        for doc in self.documents:
            self.unit.record(doc['document_id'], 'running', stage='extracted')

    def tasks(self, kind, doc, count=1):
        self.available.setdefault((kind,doc),time.monotonic())
        append_jsonl(self.unit.folder/f'models/{kind}.tasks.jsonl',
                     [dict(key=f'{doc}:{kind}:{i}',doc=doc,task={},created_epoch=time.time()) for i in range(count)])

    def test_six_chandra_two_granite_endpoints_share_one_uneven_unit(self):
        for doc, count in zip('ABCDEF', [4,2,2,1,1,1]): self.tasks('chandra',doc,count)
        self.tasks('granite','X',3); self.tasks('granite','Y',2)
        gate = threading.Event(); initial = threading.Condition()
        entered = {}; running = set(); rows = []; duplicate = []
        def runner(item, endpoint, model):
            doc = item['doc']; kind = item['key'].split(':')[1]
            started = time.monotonic()
            with initial:
                if doc in running: duplicate.append(doc)
                running.add(doc); entered.setdefault(doc,endpoint); initial.notify_all()
            try:
                if doc in 'AX':
                    if not gate.wait(10): raise TimeoutError('peer endpoints did not progress')
                else:
                    # Keep the controlled initial backlog runnable long enough
                    # for every client to start; tiny tasks must not finish
                    # before the sixth thread is even scheduled by the OS.
                    required = 'ABCDEF' if kind=='chandra' else 'XY'
                    with initial:
                        if not initial.wait_for(lambda:all(d in entered for d in required),timeout=8):
                            raise TimeoutError('Initial independent documents were not distributed')
                    # Refill while slow A/X still own their documents.
                    if doc=='B' and item['key'].endswith(':0'): self.tasks('chandra','G')
                    if doc=='Y' and item['key'].endswith(':0'): self.tasks('granite','Z')
                    time.sleep(.03)
            finally:
                with initial:
                    running.remove(doc)
                    rows.append(dict(doc=doc,endpoint=endpoint,start=started,end=time.monotonic()))
                    initial.notify_all()
            return {'status':'success'}
        with patch('unit_runner._run_chandra_task',runner), patch('unit_runner._run_granite_task',runner):
            with ThreadPoolExecutor(max_workers=8) as executor:
                futures = [executor.submit(run_models,self.unit,'chandra',f'c{i}','sim',1) for i in range(6)]
                futures += [executor.submit(run_models,self.unit,'granite',f'g{i}','sim',1) for i in range(2)]
                try:
                    deadline = time.monotonic()+8
                    with initial:
                        while not all(doc in entered for doc in 'ABCDEFGXYZ'):
                            remaining=deadline-time.monotonic()
                            if remaining<=0: break
                            initial.wait(remaining)
                    self.assertTrue(all(doc in entered for doc in 'ABCDEFGXYZ'),entered)
                    self.assertEqual(len({entered[d] for d in 'ABCDEF'}),6)
                    self.assertEqual(len({entered[d] for d in 'XY'}),2)
                    self.assertNotEqual(entered['A'],entered['G'])
                    self.assertNotEqual(entered['X'],entered['Z'])
                    self.assertFalse(gate.is_set())
                finally: gate.set()
                results=[f.result(timeout=10) for f in futures]
        self.assertFalse(duplicate,duplicate)
        for kind in ('chandra','granite'):
            tasks=list(read_jsonl(self.unit.folder/f'models/{kind}.tasks.jsonl'))
            results=list(read_jsonl(self.unit.folder/f'models/{kind}.results.jsonl'))
            self.assertEqual(len(results),len(tasks))
            self.assertEqual(len({r['key'] for r in results}),len(tasks))
            self.assertTrue(all(r['attempt']==1 and r['final'] for r in results))
        start=min(r['start'] for r in rows);end=max(r['end'] for r in rows)
        first={doc:min(r['start'] for r in rows if r['doc']==doc) for doc in entered}
        boundaries=sorted({start,end,*[r[k] for r in rows for k in ('start','end')],
                           *[v for v in self.available.values() if start<v<end]})
        metrics={}
        for kind,prefix,count in [('chandra','c',6),('granite','g',2)]:
            endpoints=[f'{prefix}{i}' for i in range(count)]
            idle=[]
            for left,right in zip(boundaries,boundaries[1:]):
                midpoint=(left+right)/2
                runnable=[doc for (model,doc),available in self.available.items()
                          if model==kind and available<=midpoint<first[doc]]
                if not runnable:continue
                for endpoint in endpoints:
                    if not any(r['endpoint']==endpoint and r['start']<=midpoint<r['end'] for r in rows):
                        idle.append(dict(endpoint=endpoint,start_seconds=left-start,end_seconds=right-start,
                                         seconds=right-left,runnable_documents=runnable))
            kind_rows=[r for r in rows if r['endpoint'] in endpoints]
            pool_ready=max(min(r['start'] for r in rows if r['endpoint']==e) for e in endpoints)
            metrics[kind]=dict(
                endpoints={endpoint:dict(tasks=sum(r['endpoint']==endpoint for r in rows),
                    busy_fraction=sum(r['end']-r['start'] for r in rows if r['endpoint']==endpoint)/(end-start),
                    documents=sorted({r['doc'] for r in rows if r['endpoint']==endpoint})) for endpoint in endpoints},
                task_throughput_per_second=len(kind_rows)/(end-start),
                claim_wait_seconds={doc:first[doc]-available for (model,doc),available in self.available.items() if model==kind},
                claim_duration_seconds={doc:max(r['end'] for r in kind_rows if r['doc']==doc)-first[doc]
                                        for doc in entered if any(r['doc']==doc for r in kind_rows)},
                pool_ready_seconds=pool_ready-start,
                startup_idle_with_independent_backlog_seconds=sum(
                    max(0,min(r['end_seconds'],pool_ready-start)-r['start_seconds']) for r in idle),
                steady_idle_with_independent_backlog_seconds=sum(
                    max(0,r['end_seconds']-max(r['start_seconds'],pool_ready-start)) for r in idle),
                idle_with_independent_backlog_seconds=sum(r['seconds'] for r in idle),
                idle_with_independent_backlog_intervals=idle,duplicate_final_results=0)
        self.distribution_metrics=dict(window_seconds=end-start,models=metrics,
                                       note='Fake runner call intervals; includes scheduling/startup gaps, excludes server load. No GPU utilization claim.')

    def test_stale_snapshot_cannot_repeat_a_final_task(self):
        self.tasks('chandra','A')
        from control_state import HistoricalUnitState
        real = HistoricalUnitState.read
        calls = []
        captured = threading.Event(); release = threading.Event()
        @contextmanager
        def snapshot(logical):
            with real(logical):
                yield logical
            # Pause after read ownership is released, before claim arbitration.
            if threading.current_thread().name=='stale-client' and not captured.is_set():
                captured.set()
                if not release.wait(5): raise TimeoutError('snapshot gate')
        def runner(item,endpoint,model): calls.append(endpoint);return {'status':'success'}
        failures=[]
        def stale():
            try: run_models(self.unit,'chandra','stale','sim',1)
            except BaseException as error:failures.append(error)
        with patch.object(HistoricalUnitState,'read',snapshot),patch('unit_runner._run_chandra_task',runner):
            client=threading.Thread(target=stale,name='stale-client');client.start()
            try:
                self.assertTrue(captured.wait(2))
                run_models(self.unit,'chandra','fresh','sim',1)
            finally: release.set()
            client.join(5)
        self.assertFalse(client.is_alive());self.assertFalse(failures,failures)
        self.assertEqual(calls,['fresh'])
        self.assertEqual(len(list(read_jsonl(self.unit.folder/'models/chandra.results.jsonl'))),1)

    def test_dead_endpoint_document_claim_recovered_without_duplicate_final(self):
        self.tasks('chandra','A')
        ready=self.root/'ready'
        code='''
import sys,time
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import unit_runner
from work_units import WorkUnit
def run(item,endpoint,model):
 Path(sys.argv[3]).touch();time.sleep(60);return {'status':'success'}
unit_runner._run_chandra_task=run
unit_runner.run_models(WorkUnit(Path(sys.argv[2]),'g0001-u00000'),'chandra','dead','sim',1)
'''
        child=subprocess.Popen([sys.executable,'-B','-c',code,str(Path(__file__).parent),str(self.root),str(ready)],
                               stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            deadline=time.monotonic()+5
            while not ready.exists() and time.monotonic()<deadline:time.sleep(.01)
            self.assertTrue(ready.exists())
            with patch('unit_runner._run_chandra_task',side_effect=AssertionError('live claim stolen')):
                self.assertEqual(run_models(self.unit,'chandra','peer','sim',1)['processed'],0)
            child.kill();child.communicate(timeout=5)
            with patch('unit_runner._run_chandra_task',return_value={'status':'success'}):
                self.assertEqual(run_models(self.unit,'chandra','recovered','sim',1)['processed'],1)
            rows=list(read_jsonl(self.unit.folder/'models/chandra.results.jsonl'))
            self.assertEqual(len(rows),1);self.assertEqual(rows[0]['endpoint'],'recovered')
        finally:
            if child.poll() is None:child.kill()
            child.communicate(timeout=5)

    def test_retry_attempts_and_retry_base_keep_document_ownership(self):
        self.tasks('granite','X')
        with patch('unit_runner._run_granite_task',side_effect=OSError('endpoint lost')):
            for _ in range(3):run_models(self.unit,'granite','bad','sim',1)
        rows=list(read_jsonl(self.unit.folder/'models/granite.results.jsonl'))
        self.assertEqual([r['attempt'] for r in rows],[1,2,3])
        self.assertEqual([r['final'] for r in rows],[False,False,True])
        with patch('unit_runner._run_granite_task',return_value={'status':'success'}):
            self.assertEqual(run_models(self.unit,'granite','peer','sim',1)['processed'],0)
            self.assertEqual(run_models(self.unit,'granite','retry','sim',1,True)['processed'],1)
        row=list(read_jsonl(self.unit.folder/'models/granite.results.jsonl'))[-1]
        self.assertEqual(row['attempt'],4);self.assertEqual(row['retry_base'],3)


if __name__=='__main__':unittest.main()
