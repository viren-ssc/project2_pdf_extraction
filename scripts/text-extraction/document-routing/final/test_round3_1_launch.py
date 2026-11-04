"""Real wrapper/entrypoint/scheduler boundary plus bounded long launch recovery."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock,patch

from lane_contract import numeric_lane_hint,LaneContractError
from cpu_scheduler import CPUScheduler
from failure_policy import classify_failure

F=Path(__file__).resolve().parent
PROJECT=F.parents[3]
EVIDENCE={}

class HintContractTests(unittest.TestCase):
    def test_identity_is_opaque_and_not_a_hint(self):
        for identity in ['12','L12','long-test123','non/numeric identity']:
            env=dict(OCR_LANE_ID=identity)
            self.assertEqual(numeric_lane_hint(env=env),0)
    def test_explicit_integer_and_existing_environment_precedence(self):
        cases=[({},0),({'SLURM_PROCID':'4'},4),({'SLURM_PROCID':'0','SLURM_ARRAY_TASK_ID':'3'},3),({'S1_CPU_LANE_HINT':'8','SLURM_ARRAY_TASK_ID':'3'},8),({'OCR_LANE_HINT':'12','S1_CPU_LANE_HINT':'8'},12)]
        for env,expected in cases:
            self.assertEqual(numeric_lane_hint(env=env),expected);self.assertEqual(numeric_lane_hint(7,env),7)
    def test_empty_export_clears_inheritance(self):
        self.assertEqual(numeric_lane_hint(env=dict(OCR_LANE_HINT='',S1_CPU_LANE_HINT='',SLURM_PROCID='0')),0)
    def test_malformed_is_typed_and_has_full_launch_identity(self):
        for value in ['long-test123','L12','1.5','-1',True,1.25,{},[]]:
            with self.subTest(value=value),self.assertRaises(LaneContractError) as caught:
                numeric_lane_hint(value,dict(OCR_LANE_ID='long-test123',OCR_LANE_GENERATION='2',SLURM_JOB_ID='77'))
            d=caught.exception.detail;self.assertEqual(d['lane_identity'],'long-test123');self.assertEqual(d['lane_generation'],'2');self.assertEqual(d['job_id'],'77');self.assertEqual(d['provided_lane_hint'],value)
            self.assertEqual(classify_failure(caught.exception,'launch')['failure_category'],'PIPELINE_BUG')
            self.assertNotIn('invalid literal for int()',str(caught.exception))
    def test_no_process_seed_dependent_hint(self):
        for seed in ['1','927']:
            p=subprocess.run([sys.executable,'-c',"from lane_contract import numeric_lane_hint; print(numeric_lane_hint(env={'OCR_LANE_ID':'long-test123'}))"],env=dict(os.environ,PYTHONHASHSEED=seed,PYTHONPATH=str(F)),capture_output=True,text=True,check=True,timeout=30)
            self.assertEqual(p.stdout.strip(),'0')

# These fixtures replace only expensive extraction AFTER real initialization and
# the memory sampler for a fake Slurm allocation. Hint parsing, shell exports,
# elastic_lane, refill, CLI, memory-guard binding and CPUScheduler remain real.
INSTRUMENTATION='''
import os,sys,time,json
from pathlib import Path
sys.path.insert(0,os.environ['ROUND31_SOURCE'])
import memory_guard
memory_guard.Sampler.sample=lambda self:dict(timestamp=time.time(),current=50000000,peak=50000000,limit=150994944000,source='pss',node_available=200000000000)
import cpu_scheduler
original=cpu_scheduler.CPUScheduler.__init__
def initialized(self,*args,**kwargs):
 original(self,*args,**kwargs)
 with Path(os.environ['ROUND31_TRACE']).open('a') as f:
  f.write(json.dumps(dict(identity=self.lane_identity,hint=self.lane_hint,generation=os.environ.get('OCR_LANE_GENERATION'),opaque_env=os.environ.get('OCR_LANE_ID'),numeric_env=os.environ.get('OCR_LANE_HINT')))+'\\n')
cpu_scheduler.CPUScheduler.__init__=initialized
def fail_after_initialization(*args,**kwargs):
 raise RuntimeError('ROUND31_INJECTED_AFTER_REAL_SCHEDULER_INITIALIZATION')
cpu_scheduler._extract_jobs=fail_after_initialization
'''

class WrapperBoundaryTests(unittest.TestCase):
    def wrapper(self,identity,expected,*,hint=None,execution_class='normal',generation='1'):
        from test_cpu_scheduler import make_plan
        from resource_admission import Admission
        with tempfile.TemporaryDirectory() as temporary:
            t=Path(temporary);root=t/'root';root.mkdir();make_plan(root,1,1)
            home=t/'home';home.mkdir();(home/'shared_cache_env.sh').write_text(':\n')
            hooks=t/'hooks';hooks.mkdir();(hooks/'sitecustomize.py').write_text(INSTRUMENTATION)
            controller=t/'controller';controller.mkdir();services=t/'services';services.mkdir();trace=t/'trace.jsonl'
            env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','OCR_','S1_','PDF_MEMORY_'))}
            env.update(HOME=str(home),PROJECT_ROOT=str(PROJECT),OCR_CONTROLLER=str(controller),OCR_LANE_ID=identity,OCR_LANE_GENERATION=generation,S1_ROOT=str(root),MODEL_SERVICES_ROOT=str(services),OCR_EXECUTION_CLASS=execution_class,SLURM_JOB_ID='987654',SLURM_PROCID='0',SLURM_JOB_START_TIME=str(int(time.time())),REFILL_BUDGET_SECONDS='50',PYTHONPATH=str(hooks),ROUND31_SOURCE=str(F),ROUND31_TRACE=str(trace),PYTHONDONTWRITEBYTECODE='1')
            if hint is not None:env['OCR_LANE_HINT']=hint
            p=subprocess.run(['bash',str(PROJECT/'slurm/s1/run_elastic_lane.sh')],env=env,capture_output=True,text=True,timeout=45)
            if hint=='malformed':
                self.assertEqual(p.returncode,4,p.stdout+p.stderr);self.assertFalse(trace.exists())
                finished=json.loads((controller/'lanes'/f'{identity}.finished.json').read_text());self.assertEqual(finished['failure_category'],'PIPELINE_BUG');self.assertEqual(finished['launch_diagnostic']['provided_lane_hint'],hint)
                result=dict(identity=identity,typed_rejection=True,exit_code=p.returncode)
            else:
                self.assertEqual(p.returncode,1,p.stdout+p.stderr);self.assertIn('ROUND31_INJECTED_AFTER_REAL_SCHEDULER_INITIALIZATION',p.stderr)
                records=[json.loads(l) for l in trace.read_text().splitlines()];self.assertEqual(len(records),1);record=records[0]
                self.assertEqual(record['identity'],identity);self.assertEqual(record['opaque_env'],identity);self.assertEqual(record['hint'],expected);self.assertEqual(record['generation'],generation)
                finished=json.loads((controller/'lanes'/f'{identity}.finished.json').read_text());self.assertEqual(finished['exit_code'],1)
                self.assertFalse(any(x.get('claim') for x in Admission(root).read_state()['active'].values()))
                result=dict(**record,real_wrapper=True,real_entrypoint=True,real_refill=True,real_scheduler=True,injected_only_after_scheduler=True,owned_parent_finished=True)
            EVIDENCE.setdefault('wrapper',[]).append(result)
    def test_actual_long_wrapper_to_real_scheduler(self):self.wrapper('long-test123',0,execution_class='long')
    def test_normal_P0_L12_preserves_placement(self):self.wrapper('P0-L12',12)
    def test_normal_L12_compatibility(self):self.wrapper('L12',12)
    def test_normal_numeric_compatibility(self):self.wrapper('12',12)
    def test_normal_zero_compatibility(self):self.wrapper('0',0)
    def test_normal_one_compatibility(self):self.wrapper('1',1)
    def test_explicit_hint_separate_from_opaque_identity(self):self.wrapper('long-test123',9,hint='9',execution_class='long')
    def test_long_restart_new_generation_same_identity(self):self.wrapper('long-test123',0,execution_class='long',generation='2')
    def test_wrapper_malformed_hint_is_typed_before_children(self):self.wrapper('long-test123',None,hint='malformed',execution_class='long')

class LongRecoveryTests(unittest.TestCase):
    def fixture(self):
        from test_round3_hardening import LongRouteTests
        case=LongRouteTests();case.setUp();self.addCleanup(case.doCleanups);item=case.deferred();adapter,s=case.adapter(item);return case,item,adapter,s
    def test_long_launcher_clears_inherited_hints(self):
        case,item,adapter,s=self.fixture()
        with patch.dict(os.environ,OCR_LANE_HINT='999',S1_CPU_LANE_HINT='999'),patch('elastic_runtime.command',return_value=Mock(stdout='321;gpsc6')) as submit:adapter.submit_long(s,lambda:None)
        export=next(x for x in submit.call_args.args[0] if x.startswith('--export='));self.assertIn(',OCR_LANE_HINT=,S1_CPU_LANE_HINT=,',export)
        lane=next(iter(s['long_jobs'].values()));self.assertEqual(lane['attempt_accounting_version'],2);self.assertEqual(lane['document_processing_attempts'],0)
    def test_normal_launcher_exports_real_numeric_slot(self):
        from elastic_capacity import initial,Config
        case,item,adapter,s=self.fixture();s['root_cpu_supply']={str(case.root):True}
        with patch('elastic_runtime.command',return_value=Mock(stdout='321;gpsc6')) as submit:adapter.allocate(s,1,lambda:None)
        lane=next(iter(s['lanes'].values()));self.assertEqual(lane['lane_hint'],0);self.assertIn('OCR_LANE_HINT=0',next(x for x in submit.call_args.args[0] if x.startswith('--export=')))
    def test_three_pre_extraction_launches_are_not_semantic_exhaustion(self):
        from long_execution import candidates
        case,item,adapter,s=self.fixture()
        with patch('elastic_runtime.command',return_value=Mock(stdout='321;gpsc6')):adapter.submit_long(s,lambda:None)
        name,lane=next(iter(s['long_jobs'].items()));lane.update(attempt=3,allocation_attempts=3,scheduler_state='FAILED')
        (adapter.directory/'lanes').mkdir();(adapter.directory/'lanes'/f'{name}.finished.json').write_text(json.dumps(dict(job_id='321',generation=1,failure_category='PIPELINE_BUG',launch_diagnostic=dict(reason='invalid_numeric_lane_hint'))))
        with patch('elastic_runtime.command') as submit:adapter.submit_long(s,lambda:None)
        submit.assert_not_called();row=case.unit.states()[case.doc];self.assertEqual(row['state'],'resource_paused');self.assertEqual(row['stage'],'long_launch_exhausted');self.assertEqual(row['document_processing_attempts'],0);self.assertEqual(row['long_attempts'],3);self.assertEqual(row['failure_category'],'PIPELINE_BUG');self.assertEqual(row['failures'],0);self.assertEqual(candidates(case.root),[])
        before=case.unit.journal_path.read_bytes()
        adapter.submit_long(s,lambda:None)
        self.assertEqual(case.unit.journal_path.read_bytes(),before)
        EVIDENCE['startup_exhaustion']=row
    def test_start_records_are_idempotent_and_generation_bound(self):
        from long_execution import record_execution_start,execution_starts
        case,item,adapter,s=self.fixture()
        with patch.dict(os.environ,SLURM_JOB_ID='1',OCR_LANE_ID='long-test123',OCR_LANE_GENERATION='1'):
            record_execution_start(case.root,case.unit.unit_id,case.doc,'worker1');record_execution_start(case.root,case.unit.unit_id,case.doc,'worker1')
        with patch.dict(os.environ,SLURM_JOB_ID='2',OCR_LANE_ID='long-test123',OCR_LANE_GENERATION='2'):record_execution_start(case.root,case.unit.unit_id,case.doc,'worker2')
        xs=execution_starts(case.root,case.unit.unit_id,case.doc);self.assertEqual(len(xs),2);self.assertEqual({x['job_id'] for x in xs},{'1','2'});self.assertEqual({x['lane_identity'] for x in xs},{'long-test123'})
    def test_stale_long_generation_cannot_admit_or_supply_progress(self):
        from elastic_capacity import admission
        from lane_telemetry import observe,snapshot
        from worker_progress import Progress
        with tempfile.TemporaryDirectory() as temporary:
            t=Path(temporary);path=t/'state.json';now=time.time();state=dict(run_id='r',deployment='d',observed_at=now,config=dict(lease_fresh=20),ready=dict(chandra=['c'],granite=['g']),long_jobs={'long-test123':dict(root=str(t),generation=2,job_id='new',status='ACTIVE',scheduler_state='RUNNING')})
            path.write_text(json.dumps(state));ledger=dict(elastic_controller=dict(path=str(path),run_id='r',deployment='d',root=str(t)))
            with patch.dict(os.environ,OCR_EXECUTION_CLASS='long',OCR_LANE_ID='long-test123',OCR_LANE_GENERATION='1',SLURM_JOB_ID='old',OCR_LOCAL_TELEMETRY=str(t)):
                self.assertEqual(admission(ledger,now),'generation_mismatch');observe('claim','doc',token='token');p=Progress('doc','token','worker1');observe('assignment','doc',worker_pid=os.getpid(),worker_generation='worker1');p.flush(time.time());self.assertEqual(len(snapshot(t)['workers']),1)
            with patch.dict(os.environ,OCR_EXECUTION_CLASS='long',OCR_LANE_ID='long-test123',OCR_LANE_GENERATION='2',SLURM_JOB_ID='new',OCR_LOCAL_TELEMETRY=str(t)):
                self.assertEqual(admission(ledger,now),'active');self.assertEqual(snapshot(t)['workers'],[])
            EVIDENCE['restart']=dict(opaque_identity_preserved=True,new_generation_active=True,old_generation_rejected=True,stale_progress_rejected=True)
    def test_failure_after_scheduler_init_cleans_real_escaped_child_and_releases_lease(self):
        import execution_safety as safety
        from elastic_capacity import deployment_lease
        from resource_admission import Admission
        from work_units import WorkUnit
        from test_cpu_scheduler import make_plan
        safety.enable_subreaper()
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);make_plan(root,1,1);CPUScheduler(root,[],lane_hint=0)
            from generation_plan import materialize_unit
            unit=materialize_unit(root,'g0001-u00000');document=unit.documents()[0];doc=document['document_id'];generation='round31-cleanup'
            code="import sys,subprocess,time,json;sys.stdin.readline();subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True);time.sleep(.1);print('S1RESULT '+json.dumps(dict(doc='wrong',ok=True)),flush=True)"
            with deployment_lease(root/'services'):
                with Admission(root).claim(unit,document,'cpu_processing'):
                    p=subprocess.Popen([sys.executable,'-u','-c',code],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,start_new_session=True,env=dict(os.environ,OCR_DOCUMENT_GENERATION=generation))
                    try:
                        with self.assertRaises(safety.PipelineContractError):safety.run_isolated(p,doc,json.dumps(dict(doc=doc)),3,generation)
                    finally:
                        for stream in [p.stdin,p.stdout]:stream.close()
                        p.wait(timeout=5)
                self.assertFalse(Admission(root).read_state()['active'][doc].get('claim'))
            with deployment_lease(root/'services'):pass
            self.assertEqual(safety.marker_processes(generation),[]);self.assertNotEqual(unit.states().get(doc,{}).get('state'),'complete');self.assertIn(doc,{d['document_id'] for d in unit.workable()})
            EVIDENCE['cleanup']=dict(real_scheduler_initialized=True,escaped_child_tree_gone=True,lease_released=True,claim_released=True,document_retryable=True,false_completion=False)

class ReadinessClockTests(unittest.TestCase):
    def evaluate(self,heartbeat,now,*,clock=None):
        from client_readiness import evaluate
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'P0';root.mkdir();(Path(temporary)/'P0.consumers.json').write_text(json.dumps(dict(timestamp=heartbeat,job_id='owner',roles=['downstream','chandra-0','granite-0'],attached_generations=dict(chandra0='c'))).replace('"chandra0"','"chandra-0"'))
            # Exact generation binding for both model families.
            p=Path(temporary)/'P0.consumers.json';beat=json.loads(p.read_text());beat['attached_generations']={'chandra-0':'c','granite-0':'g'};p.write_text(json.dumps(beat))
            endpoints={'chandra':[Mock(record=dict(kind='chandra',replica=0,generation='c'))],'granite':[Mock(record=dict(kind='granite',replica=0,generation='g'))]};diagnostics={};result=evaluate(temporary,[str(root)],dict(support_jobs={'support-P0':dict(job_id='owner')}),endpoints,{str(root):True},now,clock=clock,diagnostics=diagnostics);return result,diagnostics
    def test_heartbeat_written_during_controller_collect_is_not_future(self):
        old,_=self.evaluate(100.1,100);self.assertFalse(old[1]);fixed,diag=self.evaluate(100.1,100,clock=lambda:100.2);self.assertTrue(fixed[1]);self.assertEqual(fixed[0],dict(chandra=['c'],granite=['g']));self.assertAlmostEqual(next(iter(diag.values()))['age'],.1)
        EVIDENCE['readiness_clock']=dict(old_tick_rejected_fresh_heartbeat=True,post_read_clock_keeps_existing_fleet_usable=True,ttl_seconds_unchanged=20)
    def test_actually_future_heartbeat_still_fails_closed(self):self.assertFalse(self.evaluate(101,100,clock=lambda:100.2)[0][1])
    def test_stale_heartbeat_still_fails_closed(self):self.assertFalse(self.evaluate(79,100,clock=lambda:100.2)[0][1])

if __name__=='__main__':unittest.main()
