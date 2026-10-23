"""Service turnover, durable transport recovery and bounded admission regression tests."""
import argparse
import gzip
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

import model_services as services
from resource_admission import Admission, AdmissionBlocked, ResourcePaused
from work_units import WorkUnit, append_jsonl, read_jsonl, write_atomic, owner_is_alive
from unit_runner import run_models
import test_chandra_worker
import chandra_worker


class ServicesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def ready(self, kind='chandra', replica=0, generation='first'):
        folder = self.root/'services'/kind/f'replica-{replica}'
        r = dict(kind=kind, logical_service=f'{kind}-{replica}', replica=replica,
                 job_id=str(replica+100), deployment='test', generation=generation,
                 host='localhost', port=8000+replica, model_id=services.MODELS[kind],
                 state='READY', ready_at=time.time(), last_health_at=time.time())
        services.atomic(folder/'state.json', r)
        return services.Endpoint(r, folder)

    def unit(self):
        unit = WorkUnit(self.root/'run', 'g0001-u00000')
        doc = dict(document_id='A', sources=[])
        write_atomic(unit.folder/'plan.jsonl.gz', gzip.compress((json.dumps(doc)+'\n').encode()))
        Admission(unit.root).admit(unit)
        unit.record('A', 'running', stage='extracted')
        append_jsonl(unit.folder/'models/chandra.tasks.jsonl', [dict(key='A:chandra:0', doc='A', task={})])
        return unit

    def test_pool_loses_two_and_rejoins_fresh_generations(self):
        endpoints = [self.ready(replica=i) for i in range(6)]
        for i in [1,4]:
            p=endpoints[i].folder/'state.json';r=services.read(p);r['state']='LOST';services.atomic(p,r)
        self.assertEqual([e.record['replica'] for e in services.discover(self.root/'services','chandra')], [0,2,3,5])
        for i in [1,4]:self.ready(replica=i, generation='replacement')
        self.assertEqual(len(services.discover(self.root/'services','chandra')),6)
        self.assertFalse(endpoints[1].valid(force=True))

    def test_stale_heartbeat_and_scheduler_generation_are_not_dispatchable(self):
        e=self.ready();r=services.read(e.folder/'state.json');r['last_health_at']-=60;services.atomic(e.folder/'state.json',r)
        self.assertEqual(services.discover(self.root/'services','chandra'),[])
        e=self.ready()
        services.atomic(self.root/'services/services.json', dict(deployment='different',user='x',slots={}))
        self.assertIsNone(services.current_record(e.folder))

    def test_inflight_generation_loss_releases_claim_without_semantic_attempt(self):
        unit=self.unit();e=self.ready();entered=threading.Event();release=threading.Event();result=[]
        def sender():entered.set();release.wait(10);return {'choices':[]}
        def runner(*_):return services.guarded_request(e,sender)
        with patch('unit_runner._run_chandra_task', runner):
            thread=threading.Thread(target=lambda:result.append(run_models(unit,'chandra',e,'m',1)));thread.start()
            try:
                self.assertTrue(entered.wait(3));self.ready(generation='next')
                thread.join(5);self.assertFalse(thread.is_alive())
            finally:release.set();thread.join(5)
        rows=list(read_jsonl(unit.folder/'models/chandra.results.jsonl'))
        self.assertEqual(len(rows),1);self.assertFalse(rows[0]['final']);self.assertEqual(rows[0]['attempt'],0)
        self.assertEqual(rows[0]['semantic_model_attempts'],0)
        self.assertNotIn('claim',Admission(unit.root).read_state()['active']['A'])
        with patch('unit_runner._run_chandra_task',return_value={'status':'success'}):
            run_models(unit,'chandra',self.ready(generation='next'),'m',1)
            run_models(unit,'chandra',self.ready(replica=1),'m',1)
        rows=list(read_jsonl(unit.folder/'models/chandra.results.jsonl'))
        self.assertEqual(sum(r['final'] for r in rows),1)
        self.assertEqual(rows[-1]['attempt'],1)

    def test_durable_semantic_progress_survives_delivery_loss_and_success_final_is_not_retried(self):
        unit=self.unit();e=self.ready()
        def partial(item,*_):
            item['on_semantic_attempt']([dict(raw_response={'choices':[]},status='repetition')])
            raise services.ServiceLost('preempted on next request')
        with patch('unit_runner._run_chandra_task',partial):run_models(unit,'chandra',e,'m',1)
        resumed=[]
        def recover(item,*_):resumed.extend(item['semantic_attempts']);return {'status':'success'}
        with patch('unit_runner._run_chandra_task',recover):run_models(unit,'chandra',self.ready(generation='second'),'m',1)
        self.assertEqual(len(resumed),1)
        with patch('unit_runner._run_chandra_task',side_effect=AssertionError('already final')):
            run_models(unit,'chandra',self.ready(generation='third'),'m',1)
        self.assertEqual(sum(r.get('final',False) for r in read_jsonl(unit.folder/'models/chandra.results.jsonl')),1)

    def test_semantic_replay_does_not_send_a_third_model_request(self):
        run=self.root/'page';run.mkdir();task=test_chandra_worker.ChandraWorkerTests().make_task(run)
        bad={'choices':[dict(message={'content':'Valid but truncated OCR text'},finish_reason='length')]}
        good={'choices':[dict(message={'content':'Readable complete OCR text'},finish_reason='stop')]}
        calls=[];saved=[]
        def sender(*_):calls.append(True);return good
        with patch.object(chandra_worker,'load_packaged_ocr_layout_prompt',return_value='p'), \
             patch.object(chandra_worker,'prepare_image',return_value=(b'png',dict(input_width=1,input_height=1))), \
             patch.dict(sys.modules,{'chandra.output':types.SimpleNamespace(parse_markdown=lambda s:s)}):
            r=chandra_worker.process_task(task,{run},endpoint='http://unused',model_id='m',sender=sender,
                                         previous_attempts=[dict(raw_response=bad)],on_attempt=lambda a:saved.append(list(a)))
        self.assertEqual(len(calls),1);self.assertEqual(len(r['attempts']),2);self.assertEqual(r['status'],'success')
        self.assertEqual(len(saved),1)

    def test_progress_persistence_failure_is_fatal_not_semantic_failure(self):
        unit=self.unit();e=self.ready()
        def runner(item,*_):item['on_semantic_attempt']([{}]);return {'status':'success'}
        real=append_jsonl
        def fail(path,rows):
            if any(r.get('status')=='semantic_progress' for r in rows):raise OSError('fsync failed')
            return real(path,rows)
        with patch('unit_runner._run_chandra_task',runner),patch('unit_runner.append_jsonl',fail):
            result=run_models(unit,'chandra',e,'m',1)
        self.assertEqual(result['state'],'resource_paused')
        self.assertEqual(result['reason'],'model_progress_durability')
        self.assertEqual(list(read_jsonl(unit.folder/'models/chandra.results.jsonl')),[])

    def test_zero_capacity_pause_and_recovery_only_gates_new_documents(self):
        unit=self.unit();a=Admission(unit.root);a.bind_model_services(self.root/'services')
        state=a.read_state();self.assertEqual(a.cpu_admission_limit(state),0)
        a.admit(unit,dict(document_id='A',sources=[])) # Existing work is allowed.
        with self.assertRaises(AdmissionBlocked):a.admit(unit,dict(document_id='B',sources=[]))
        self.ready();self.ready(kind='granite')
        p=a.refresh_model_pressure(dict(chandra=0,granite=0));self.assertEqual(p['state'],'NORMAL')
        self.assertGreater(a.cpu_admission_limit(a.read_state()),0)
        a.admit(unit,dict(document_id='B',sources=[]))

    def test_hysteresis_loss_and_backlog_recovery(self):
        config=dict(throttle_minutes=10,pause_minutes=30,pause_resume_minutes=15,resume_minutes=5,rate_started_at=0)
        ready=dict(chandra=6,granite=2);pending=dict(chandra=0,granite=0)
        state=services.pressure('NORMAL',pending,ready,{},100,config);self.assertEqual(state['state'],'NORMAL')
        ready['chandra']=4;pending['chandra']=100
        state=services.pressure('NORMAL',pending,ready,{},100,config);self.assertEqual(state['state'],'THROTTLED')
        ready['chandra']=0;state=services.pressure(state['state'],pending,ready,{},100,config);self.assertEqual(state['state'],'PAUSED');self.assertIsNone(state['models']['chandra']['backlog_minutes'])
        ready['chandra']=6;state=services.pressure(state['state'],pending,ready,{},100,config);self.assertEqual(state['state'],'NORMAL')
        ready['granite']=0;state=services.pressure('NORMAL',pending,ready,{},100,config);self.assertTrue(state['models']['granite']['zero_capacity']);self.assertFalse(state['models']['chandra']['zero_capacity'])

    def slots(self):
        root=self.root/'services';slots={}
        for kind,n in services.DESIRED.items():
            for i in range(n):slots[f'{kind}-{i}']=dict(kind=kind,replica=i,job_id=str(len(slots)+100),name='test-'+str(len(slots)),failures=0,next_submit=0)
        config=dict(deployment='d',user=services.getpass.getuser(),slots=slots)
        services.atomic(root/'services.json',config);return root,config

    def test_reconciler_counts_pending_and_requeued_and_replaces_one_dead_slot(self):
        for states,expected in [(['RUNNING']*4+['PENDING']*2,0),(['RUNNING']*4+['PENDING','FAILED'],1),(['RUNNING']*5+['FAILED'],1),(['RUNNING']*4+['REQUEUED']*2,0)]:
            root,config=self.slots();query={};submits=[]
            for j,(logical,slot) in enumerate(config['slots'].items()):query[slot['job_id']]=dict(state=states[j] if j<6 else 'RUNNING',user=config['user'],name=slot['name'],node='n')
            query['unrelated']=dict(state='RUNNING',user='someone-else',name='other',node='n')
            def submit(args):submits.append(args);return types.SimpleNamespace(returncode=0,stdout='999;gpsc7',stderr='')
            services.reconcile_once(root,self.root,query=lambda _:query,submit=submit,now=100)
            self.assertEqual(len(submits),expected)
            if submits:self.assertIn('--requeue',submits[0]);self.assertNotIn('--nodelist',str(submits[0]))

    def test_reconciler_submission_failure_backs_off_and_unknown_job_never_duplicates(self):
        root,config=self.slots();slot=config['slots']['chandra-0'];query={s['job_id']:dict(state='RUNNING',user=config['user'],name=s['name'],node='n') for s in config['slots'].values()};query[slot['job_id']]['state']='FAILED';calls=[]
        def submit(args):calls.append(args);return types.SimpleNamespace(returncode=1,stdout='',stderr='qos temporarily unavailable')
        services.reconcile_once(root,self.root,query=lambda _:query,submit=submit,now=100)
        services.reconcile_once(root,self.root,query=lambda _:query,submit=submit,now=130)
        self.assertEqual(len(calls),1)
        services.reconcile_once(root,self.root,query=lambda _:query,submit=submit,now=161)
        self.assertEqual(len(calls),2)
        query.pop(slot['job_id']);services.reconcile_once(root,self.root,query=lambda _:query,submit=submit,now=1000);self.assertEqual(len(calls),2)

    def test_reconciler_refuses_foreign_owned_job(self):
        root,config=self.slots();slot=config['slots']['chandra-0']
        with self.assertRaises(PermissionError):services.reconcile_once(root,self.root,query=lambda _:{slot['job_id']:dict(state='RUNNING',user='other',name=slot['name'],node='n')},submit=lambda _:self.fail('submission'))

    def test_dead_local_child_is_not_kept_alive_by_parent_slurm_job(self):
        child=subprocess.Popen([sys.executable,'-c','pass']);child.wait()
        with patch('subprocess.run',side_effect=AssertionError('must check dead local PID first')):
            self.assertFalse(owner_is_alive(f'{socket.gethostname()}:{child.pid}:123:gpsc7:pidns={services.os.stat('/proc/self/ns/pid').st_ino}'))

    def test_ambiguous_submission_adopts_existing_owned_job_without_resubmission(self):
        root,config=self.slots();slot=config['slots']['chandra-0']
        slot.update(submission_uncertain=True,submission_name='unique',submission_started=100)
        services.atomic(root/'services.json',config)
        result=services.reconcile_once(root,self.root,query=lambda _:{},
            submit=lambda _:self.fail('duplicate submission'),now=200,find=lambda *args:'888')
        self.assertEqual(result['slots']['chandra-0']['job_id'],'888')
        self.assertFalse(result['slots']['chandra-0']['submission_uncertain'])

    def test_corrupt_readiness_is_unavailable_without_losing_task_authority(self):
        e=self.ready();(e.folder/'state.json').write_text('{bad json')
        self.assertEqual(services.discover(self.root/'services','chandra'),[])
        self.assertFalse(e.valid())

    def test_service_timeout_replacement_and_requeue_confirmation_are_bounded(self):
        root,config=self.slots();slot=config['slots']['chandra-0'];calls=[]
        query={s['job_id']:dict(state='RUNNING',user=config['user'],name=s['name'],node='n') for s in config['slots'].values()}
        query[slot['job_id']]['state']='PREEMPTED'
        def submit(args):calls.append(args);return types.SimpleNamespace(returncode=0,stdout='999',stderr='')
        services.reconcile_once(root,self.root,query=lambda _:query,submit=submit,now=100)
        self.assertEqual(calls,[])
        query[slot['job_id']]['state']='PENDING'
        services.reconcile_once(root,self.root,query=lambda _:query,submit=submit,now=161)
        self.assertEqual(calls,[])
        query[slot['job_id']]['state']='TIMEOUT'
        services.reconcile_once(root,self.root,query=lambda _:query,submit=submit,now=222)
        self.assertEqual(len(calls),1)

    def test_successful_checkpoint_finalization_cleans_file_without_resource_pause(self):
        unit=self.unit();e=self.ready()
        def runner(item,*_):
            item['on_semantic_attempt']([dict(raw_response={'choices':[]})])
            return dict(status='success',evidence=dict(attempt_count=1))
        with patch('unit_runner._run_chandra_task',runner):result=run_models(unit,'chandra',e,'m',1)
        self.assertEqual(result.get('processed'),1)
        self.assertNotIn('state',result)
        self.assertEqual(list((unit.scratch/'A/model_progress').glob('*.json')),[])
        self.assertEqual(len([r for r in read_jsonl(unit.folder/'models/chandra.results.jsonl') if r.get('final')]),1)

    def test_visible_same_namespace_process_is_alive_without_scheduler_rpc(self):
        owner=f'{socket.gethostname()}:{os.getpid()}:234:gpsc7:pidns={os.stat("/proc/self/ns/pid").st_ino}'
        with patch('subprocess.run',side_effect=AssertionError('visible PID needs no scheduler lookup')):
            self.assertTrue(owner_is_alive(owner))

    def test_same_host_other_container_pid_is_not_evidence_of_dead_owner(self):
        owner=f'{socket.gethostname()}:9999999:234:gpsc7:pidns=other-container'
        live=types.SimpleNamespace(returncode=0,stdout='234 RUNNING',stderr='')
        with patch('os.kill',side_effect=AssertionError('foreign PID namespace')),patch('subprocess.run',return_value=live):
            self.assertTrue(owner_is_alive(owner))
            self.assertTrue(owner_is_alive(f'{socket.gethostname()}:9999999:234:gpsc7'))

    def test_live_cross_container_document_claim_cannot_be_stolen_and_dead_job_recovers(self):
        unit=self.unit();a=Admission(unit.root)
        owner=f'{socket.gethostname()}:9999999:234:gpsc7:pidns=other-container'
        with a.locked() as state:
            state['active']['A']['claim']=dict(owner=owner,role='model_running',token='foreign',claimed_epoch=time.time())
            from resource_admission import _atomic
            _atomic(a.path,state)
        live=types.SimpleNamespace(returncode=0,stdout='234 RUNNING',stderr='')
        with patch('os.kill',side_effect=ProcessLookupError()),patch('subprocess.run',return_value=live),patch('unit_runner._run_chandra_task',side_effect=AssertionError('live claim stolen')):
            self.assertEqual(run_models(unit,'chandra','other','m',1)['processed'],0)
        dead=types.SimpleNamespace(returncode=0,stdout='',stderr='')
        with patch('subprocess.run',return_value=dead),patch('unit_runner._run_chandra_task',return_value={'status':'success'}):
            self.assertEqual(run_models(unit,'chandra','other','m',1)['processed'],1)
        finals=[r for r in read_jsonl(unit.folder/'models/chandra.results.jsonl') if r.get('final')]
        self.assertEqual(len(finals),1)

    def test_same_job_same_host_old_restart_readiness_is_fenced(self):
        e=self.ready();root=self.root/'services';user=services.getpass.getuser()
        services.atomic(root/'services.json',dict(deployment='test',user=user,slots={'chandra-0':dict(job_id='100',name='owned')}))
        services.atomic(root/'scheduler.json',dict(observed_at=time.time(),jobs={'100':dict(user=user,name='owned',state='RUNNING',node='localhost',restart_count=1)}))
        self.assertIsNone(services.current_record(e.folder))
        r=services.read(e.folder/'state.json');r['restart_count']=1;services.atomic(e.folder/'state.json',r)
        self.assertIsNotNone(services.current_record(e.folder))

    def test_current_scheduler_requeue_overrides_historical_preemption(self):
        history=types.SimpleNamespace(returncode=0,stdout='100|u|n|PREEMPTED|host\n',stderr='')
        live=types.SimpleNamespace(returncode=0,stdout='CLUSTER: gpsc7\n'+json.dumps(dict(jobs=[dict(job_id=100,user_name='u',name='n',job_state=['PENDING'],nodes='',restart_cnt=1)])),stderr='')
        with patch('model_services.subprocess.run',side_effect=[history,live]):result=services.scheduler(['100'])
        self.assertEqual(result['100']['state'],'PENDING');self.assertEqual(result['100']['restart_count'],1)

    def test_real_service_wrapper_restart_replaces_generation_and_invalidates_old_readiness(self):
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        folder=self.root/'services/chandra/replica-0'
        code="""import http.server,json,sys
class H(http.server.BaseHTTPRequestHandler):
 def do_GET(self):
  self.send_response(200);self.end_headers();self.wfile.write(json.dumps({'data':[{'id':'datalab-to/chandra-ocr-2'}]}).encode())
http.server.HTTPServer(('0.0.0.0',int(sys.argv[1])),H).serve_forever()
"""
        generations=[]
        for restart in [0,1]:
            env=dict(os.environ,SLURM_JOB_ID='123',SLURM_RESTART_COUNT=str(restart))
            p=subprocess.Popen([sys.executable,'-B',str(Path(services.__file__)),'serve','--folder',str(folder),'--kind','chandra','--replica','0','--port',str(port),'--model-id',services.MODELS['chandra'],'--',sys.executable,'-c',code,str(port)],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
            try:
                deadline=time.monotonic()+8;r=None
                while time.monotonic()<deadline:
                    r=services.current_record(folder)
                    if r and r['restart_count']==restart:break
                    time.sleep(.05)
                self.assertTrue(r,p.poll());self.assertEqual(r['restart_count'],restart);generations.append(r['generation'])
            finally:
                p.terminate();p.communicate(timeout=25)
            self.assertFalse((folder/'endpoint.ready').exists());self.assertIsNone(services.current_record(folder))
        self.assertNotEqual(*generations)


if __name__=='__main__':unittest.main()
