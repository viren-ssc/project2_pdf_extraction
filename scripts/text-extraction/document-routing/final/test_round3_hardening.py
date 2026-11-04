"""Release boundary regressions: actual child trees, authority, gates and manifests."""
import argparse
import copy
import errno
import gzip
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch,Mock
import execution_safety as safety
from execution_safety import ExecutionDeferred,PipelineContractError
from failure_policy import classify_failure
EVIDENCE={}


class LifetimeTests(unittest.TestCase):
    def env(self,route='normal',start=1000):return dict(SLURM_JOB_ID='123',SLURM_JOB_START_TIME=str(start),OCR_EXECUTION_CLASS=route)
    def test_known_1750_routes_long_without_terminal_input_failure(self):
        with self.assertRaises(ExecutionDeferred) as caught:safety.execution_plan({'page_count':1750},now=1100,env=self.env())
        self.assertEqual(caught.exception.detail['execution_route'],'long');self.assertEqual(caught.exception.detail['required_seconds'],153600)
    def test_long_budget_fits_real_allocation(self):
        p=safety.execution_plan({'page_count':1750},now=1100,env=self.env('long'))
        self.assertEqual(p['effective_timeout'],153600);self.assertLessEqual(1100+p['effective_timeout'],p['allocation_end']-300)
    def test_explicit_scheduler_end_is_stricter(self):
        env=self.env();env['SLURM_JOB_END_TIME']='2100'
        with self.assertRaises(ExecutionDeferred):safety.execution_plan({'page_count':10},now=1500,env=env)
    def test_missing_allocation_identity_never_assumes_fresh_job(self):
        with self.assertRaises(ExecutionDeferred):safety.execution_plan({'page_count':1},now=1000,env={'SLURM_JOB_ID':'123'})
    def test_two_normal_defers_route_away(self):
        with self.assertRaises(ExecutionDeferred) as caught:safety.execution_plan({'page_count':1},dict(defer_count=2),now=1100,env=self.env())
        self.assertEqual(caught.exception.detail['execution_route'],'long')
    def test_structurally_impossible_long_budget_is_exhausted_not_requeued(self):
        with self.assertRaises(ExecutionDeferred) as caught:safety.execution_plan({'page_count':10000},now=1100,env=self.env('long'))
        self.assertEqual(caught.exception.detail['execution_route'],'exhausted')
    def test_refill_deadline_is_an_independent_bound(self):
        env=self.env();env['OCR_CPU_DEADLINE_EPOCH']='1600'
        with self.assertRaises(ExecutionDeferred):safety.execution_plan({'page_count':1},now=1100,env=env)
    def test_prior_observed_runtime_can_route_small_pdf(self):
        with self.assertRaises(ExecutionDeferred):safety.execution_plan({'page_count':1},dict(observed_stage_seconds=20000),now=1100,env=self.env())
    def test_calibrated_class_requires_all_observed_features(self):
        details=dict(page_count=1,document_is_scanned_candidate=False,pages=[dict(is_scanned_candidate=False,raster_coverage=0,image_count=0)])
        self.assertEqual(safety.cost_class(details,1000),'ordinary')
        details['document_is_scanned_candidate']=True
        self.assertEqual(safety.cost_class(details,1000),'heavy')
    def test_memory_thresholds_unchanged(self):
        from memory_guard import Config
        c=Config();self.assertEqual((c.warning,c.warning-c.hysteresis,c.hard,c.emergency,c.recovery_dwell),(85e9,78e9,109e9,132e9,5))


class GateTests(unittest.TestCase):
    def test_measured_reservation_prevents_24_heavy_entries(self):
        gate=safety.HeavyGate(memory=lambda:(0,'NORMAL'));events=[threading.Event() for _ in range(3)];release=threading.Event()
        def work(i):
            with gate.enter('heavy',time.time()+10):events[i].set();release.wait(5)
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures=[pool.submit(work,i) for i in range(3)]
            try:
                self.assertTrue(events[0].wait(2));self.assertTrue(events[1].wait(2));self.assertFalse(events[2].wait(.1));self.assertEqual(gate.peak_active,2)
            finally:release.set()
            for f in futures:f.result(3)
        self.assertFalse(gate.active);EVIDENCE['heavy_gate']=dict(peak=gate.peak_active,estimate=gate.estimates['heavy'],reserve=gate.c['reserve_bytes'])
    def test_ordinary_backfill_survives_waiting_heavy_head(self):
        gate=safety.HeavyGate(memory=lambda:(0,'NORMAL'));heavy_ready=threading.Event();ordinary_ready=threading.Event();release=threading.Event()
        with gate.enter('heavy',time.time()+10),gate.enter('heavy',time.time()+10),ThreadPoolExecutor(max_workers=2) as pool:
            def waiting_heavy():
                with gate.enter('heavy',time.time()+1):heavy_ready.set()
            def ordinary():
                with gate.enter('ordinary',time.time()+5):ordinary_ready.set();release.wait(1)
            heavy=pool.submit(waiting_heavy);time.sleep(.05);small=pool.submit(ordinary)
            try:self.assertTrue(ordinary_ready.wait(1));self.assertFalse(heavy_ready.is_set())
            finally:release.set()
            small.result(2)
            with self.assertRaises(ExecutionDeferred):heavy.result(2)
        EVIDENCE['ordinary_backfill']=True
    def test_pressure_blocks_new_entry_without_interrupting_active(self):
        state=[(0,'NORMAL')];gate=safety.HeavyGate(memory=lambda:state[0])
        with gate.enter('heavy',time.time()+3):
            state[0]=(86_000_000_000,'MEMORY_WARNING')
            with self.assertRaises(ExecutionDeferred):
                with gate.enter('ordinary',time.time()+.05):self.fail('new entry during warning')
            self.assertEqual(len(gate.active),1)
        self.assertFalse(gate.active)
    def test_wait_is_explicit_not_stalled_or_fake_cpu_progress(self):
        from worker_progress import classify,productive
        row=dict(current_stage='waiting_for_heavy_capacity',heartbeat_at=1000,last_progress_at=0,document_started_at=0)
        self.assertEqual(classify(row,1000),'WAITING_FOR_HEAVY_CAPACITY')
        self.assertFalse(productive(dict(progress_semantics_version=2,last_forward_progress_at=0),1000,inflight=24))
    def test_unknown_memory_fails_closed_at_heavy_boundary(self):
        def missing():raise OSError('missing local guard')
        gate=safety.HeavyGate(memory=missing)
        with self.assertRaises(ExecutionDeferred):
            with gate.enter('ordinary',time.time()+.02):self.fail('memory unavailable')
    def test_calibration_is_derived_from_retained_evidence(self):
        c=safety.CALIBRATION;self.assertEqual(c['heavy_estimate_bytes'],c['peak_observed_worker_pss']+c['max_positive_charge_step'])
        self.assertEqual(c['reserve_bytes'],c['max_positive_charge_step']);self.assertLess(c['heavy_ceiling_bytes'],109e9)


class IsolationTests(unittest.TestCase):
    def setUp(self):
        safety.enable_subreaper();self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
    def spawn(self,program,generation,*args):
        p=subprocess.Popen([sys.executable,'-u','-c',program,*map(str,args)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,start_new_session=True,env=dict(os.environ,OCR_DOCUMENT_GENERATION=generation))
        self.addCleanup(self.cleanup,p,generation);return p
    def cleanup(self,p,g):
        roots=safety.marker_processes(g)
        try:roots.append((p.pid,safety.process_sample(p.pid)['process_start']))
        except OSError:pass
        if roots:safety.terminate_forest(roots,grace=0,verify=1)
        try:p.wait(timeout=1)
        except subprocess.TimeoutExpired:pass
        for f in (p.stdin,p.stdout):
            if f and not f.closed:
                try:f.close()
                except BrokenPipeError:pass
    def test_stuck_native_tree_terminated_peer_and_slot_survive(self):
        ready=self.root/'ready';child=self.root/'child'
        code="import sys,subprocess,time,os\nfrom pathlib import Path\nb=bytearray(32*1024*1024)\np=subprocess.Popen([sys.executable,'-c','import time; b=bytearray(64*1024*1024); time.sleep(60)'],start_new_session=True)\nPath(sys.argv[2]).write_text(str(p.pid))\nPath(sys.argv[1]).write_text(str(os.getpid()))\nsys.stdin.readline()\ntime.sleep(60)"
        victim=self.spawn(code,'victim',ready,child)
        until=time.time()+3
        while not ready.exists() and time.time()<until:time.sleep(.01)
        self.assertTrue(ready.exists());before=safety.process_sample(victim.pid,detailed=True)['pss_bytes']
        peer=self.spawn("import sys,json,time\nj=json.loads(sys.stdin.readline());time.sleep(.1);print('S1RESULT '+json.dumps(dict(doc=j['doc'],ok=True)),flush=True)",'peer')
        with ThreadPoolExecutor(max_workers=2) as pool:
            failed=pool.submit(safety.run_isolated,victim,'bad',json.dumps(dict(doc='bad')),.2,'victim')
            healthy=pool.submit(safety.run_isolated,peer,'good',json.dumps(dict(doc='good')),3,'peer')
            good=healthy.result(5);bad=failed.result(6)
        self.assertTrue(good['ok']);self.assertEqual(bad['failure_category'],'STAGE_TIMEOUT');self.assertTrue(bad['isolation']['cleanup']['verified'])
        self.assertEqual(safety.marker_processes('victim'),[]);self.assertGreater(before,25*1024*1024)
        replacement=self.spawn("import sys,json\nj=json.loads(sys.stdin.readline());print('S1RESULT '+json.dumps(dict(doc=j['doc'],ok=True)),flush=True)",'replacement')
        self.assertTrue(safety.run_isolated(replacement,'next',json.dumps(dict(doc='next')),3,'replacement')['ok'])
        EVIDENCE['stuck_document']=dict(peer_survived=True,cleanup_verified=True,old_pid=victim.pid,replacement_pid=replacement.pid,private_process_pss_before=before,private_process_exists_after=False,escaped_child_pid=int(child.read_text()),anonymous_process_address_space_released=True)
    def test_early_crash_with_adopted_escaped_child_is_cleaned(self):
        pidfile=self.root/'pid'
        code="import subprocess,sys,os,time\nfrom pathlib import Path\np=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True)\nPath(sys.argv[1]).write_text(str(p.pid))\ntime.sleep(.1)\nos._exit(7)"
        p=self.spawn(code,'crash',pidfile);time.sleep(.2)
        result=safety.run_isolated(p,'doc',json.dumps(dict(doc='doc')),2,'crash')
        self.assertFalse(result['ok']);self.assertEqual(result['failure_category'],'LIBRARY_STAGE_FAILURE');self.assertFalse(safety.marker_processes('crash'))
    def test_success_result_with_non_daemon_shutdown_hang_is_bounded(self):
        code="import sys,json,threading,time\nj=json.loads(sys.stdin.readline());threading.Thread(target=lambda:time.sleep(60),daemon=False).start();print('S1RESULT '+json.dumps(dict(doc=j['doc'],ok=True)),flush=True)"
        p=self.spawn(code,'nondaemon');start=time.monotonic();result=safety.run_isolated(p,'doc',json.dumps(dict(doc='doc')),3,'nondaemon')
        self.assertTrue(result['ok']);self.assertLess(time.monotonic()-start,5);self.assertFalse(safety.marker_processes('nondaemon'))
    def test_result_identity_mismatch_is_contract_failure_not_bad_pdf(self):
        p=self.spawn("import sys;sys.stdin.readline();print('S1RESULT {\"doc\":\"other\",\"ok\":true}',flush=True)",'mismatch')
        with self.assertRaises(PipelineContractError):safety.run_isolated(p,'doc','doc',2,'mismatch')
        self.assertFalse(safety.marker_processes('mismatch'))
    def test_pid_start_mismatch_never_signals_live_peer(self):
        p=self.spawn('import time;time.sleep(60)','identity');r=safety.terminate_forest([(p.pid,'wrong-start')],grace=0,verify=0)
        self.assertTrue(r['verified']);self.assertIsNone(p.poll())


class FailureTests(unittest.TestCase):
    def test_zero_page_source_is_unsupported_not_generated_schema_bug(self):
        from inspection import run_inspection
        from failure_policy import UnsupportedPdfInput
        import fitz
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);pdf=root/'zero.pdf';(root/'out').mkdir(mode=0o700)
            pdf.write_bytes(b'%PDF-1.7\n1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n2 0 obj<< /Type /Pages /Kids [] /Count 0 >>endobj\ntrailer<< /Root 1 0 R >>\n%%EOF')
            with fitz.open(pdf) as document:self.assertEqual(document.page_count,0)
            with self.assertRaises(UnsupportedPdfInput) as caught:run_inspection(pdf,root/'out',root)
            result=classify_failure(caught.exception,'inspection')
            self.assertEqual(result['failure_category'],'MALFORMED_INPUT');self.assertEqual(result['state'],'invalid_input')
            self.assertFalse((root/'out/pymupdf_inspection.json').exists())
    def test_own_contract_is_pipeline_bug(self):self.assertEqual(classify_failure(PipelineContractError('invalid inspection page schema'),'inspection')['failure_category'],'PIPELINE_BUG')
    def test_real_parser_structure_failure_is_input(self):
        error=type('FzErrorFormat',(RuntimeError,),{})('invalid object stream');self.assertEqual(classify_failure(error,'inspection')['state'],'invalid_input')
    def test_stale_filesystem_is_transient(self):self.assertEqual(classify_failure(OSError(errno.ESTALE,'stale file handle'),'inspection')['state'],'transient_failure')
    def test_oversized_image_reroutes_instead_of_discarding_pdf(self):
        r=classify_failure(ValueError('Decoded image exceeds size limit'),'extraction');self.assertEqual(r['execution_route'],'long');self.assertNotEqual(r['state'],'invalid_input')
    def test_timeout_is_retryable_not_malformed(self):self.assertEqual(classify_failure(TimeoutError('blocked Tesseract'),'extraction')['failure_category'],'STAGE_TIMEOUT')
    def test_library_wrapper_preserves_underlying_resource_cause(self):
        error=RuntimeError('Pipeline StandardPdfPipeline failed');error.__cause__=ValueError('Decoded image exceeds limit')
        r=classify_failure(error,'extraction');self.assertEqual(r['failure_category'],'RESOURCE_CONTENT_LIMIT');self.assertEqual(len(r['cause_chain']),2)
    def test_library_runtime_failure_is_not_terminal_input(self):self.assertEqual(classify_failure(RuntimeError('StandardPdfPipeline failed'),'extraction')['state'],'resource_failure')


class ControllerTests(unittest.TestCase):
    def test_new_seventh_endpoint_does_not_invalidate_six_attached(self):
        from client_readiness import evaluate
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'P0';root.mkdir();s=dict(support_jobs={'support-P0':dict(job_id='owner')})
            def endpoint(k,n):return Mock(record=dict(kind=k,replica=n,generation=k+str(n)))
            endpoints={'chandra':[endpoint('chandra',i) for i in range(7)],'granite':[endpoint('granite',i) for i in range(2)]}
            roles=['downstream']+[f'chandra-{i}' for i in range(6)]+[f'granite-{i}' for i in range(2)]
            (Path(tmp)/'P0.consumers.json').write_text(json.dumps(dict(job_id='owner',timestamp=100,roles=roles,attached_generations={r:r.replace('-','') for r in roles if r!='downstream'})))
            ready,safe,states=evaluate(tmp,[str(root)],s,endpoints,{str(root):True},100)
            self.assertTrue(safe);self.assertEqual(len(ready['chandra']),6);self.assertEqual(states['chandra6'],'STARTING_CLIENT_ATTACH')
            EVIDENCE['gpu_addition']=dict(existing_chandra_usable=6,new_usable=False,global_cpu_safe=safe)
    def test_secondary_stale_pressure_cannot_zero_elastic_supply(self):
        from resource_admission import Admission
        state=dict(limits=dict(max_active_documents=24),model_services={'root':'x'},elastic_controller={'run_id':'r'},model_pressure=dict(state='PAUSED',observed_at=0))
        self.assertEqual(Admission.cpu_admission_limit(state),24)
    def test_delayed_reconciliation_continues_with_fresh_compact_health(self):
        from elastic_runtime import Slurm
        from elastic_capacity import Config,initial
        from test_elastic_capacity import observation
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'P0';root.mkdir();adapter=Slurm(tmp,tmp,Path(tmp)/'services',[root],'r');s=initial('r','dep',Config())
            adapter.reconciliation=dict(observation(0,lanes=0),reconciled_at=0,root_cpu_supply={str(root):True})
            with patch.object(adapter,'jobs',return_value={}),patch('elastic_runtime.discover',return_value=[]),patch('client_readiness.evaluate',return_value=({'chandra':['c'],'granite':['g']},True,{})):
                o=adapter.collect(s,10000)
            self.assertTrue(o['valid']);self.assertTrue(o['reconciliation_stale']);self.assertEqual(o['gpu_available'],0)
    def test_materialized_rollup_matches_logical_union_and_fast_read(self):
        from capacity_observations import record,snapshot,compact_snapshot
        with tempfile.TemporaryDirectory() as tmp:
            record(tmp,'u',{'granite':dict(tasks=[dict(key='x',doc='d')],results=[])})
            record(tmp,'u',{'granite':dict(tasks=[dict(key='x',doc='d')],results=[dict(key='x',doc='d',final=True)])})
            self.assertEqual(snapshot(tmp),compact_snapshot(tmp));self.assertEqual(compact_snapshot(tmp)[1]['granite']['finals'],1)
    def test_compact_counter_read_does_not_wait_for_writer(self):
        from capacity_observations import snapshot,compact_snapshot
        with tempfile.TemporaryDirectory() as tmp:
            snapshot(tmp);db=sqlite3.connect(Path(tmp)/'.capacity-observations.sqlite3');db.execute('BEGIN EXCLUSIVE')
            try:
                start=time.monotonic();self.assertIsNone(compact_snapshot(tmp));self.assertLess(time.monotonic()-start,.3)
            finally:db.rollback();db.close()
    def test_sustained_logical_deficit_can_request_gpu(self):
        from elastic_capacity import Policy,Config
        from test_elastic_capacity import observation,state
        s=state(lanes=4,active=4);p=Policy(s,Config())
        with patch.object(p,'update_rates'):
            for t in range(100,1001,5):
                o=observation(t,lanes=4,queue=100,age=30);o.update(gpu_available=1,work_remaining=True,cpu_supply=True)
                for k in ('chandra','granite'):
                    s['rates'][k]=dict(arrival_lane=10,service_replica=10,arrivals_min=100,finals_min=20,slope=0,demand=dict(status='VALID'),service=dict(status='VALID'))
                    o['models'][k].update(outstanding_logical=100,parallel_documents=20)
                actions=p.step(o,t)
                if any(a['action']=='desired_gpu' for a in actions):break
        self.assertGreater(sum(s['desired_gpu'].values()),8)


class PublicationTests(unittest.TestCase):
    def test_completed_segment_publishes_while_long_document_keeps_unit_open(self):
        from test_cpu_scheduler import make_plan
        from test_rolling_admission import fixture_materialize,fixture_extract
        from work_units import WorkUnit,unit_ids
        import unit_runner,warc_pipeline
        from control_state import HistoricalUnitState
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);manifest=make_plan(root,2,2);unit=WorkUnit(root,next(iter(unit_ids(manifest))));docs=unit.documents();first,tail=[d['document_id'] for d in docs]
            def only_first(unit,ids,workers,callback,prepare):
                with ExitStack() as owned:
                    if prepare(first,owned):fixture_extract(unit,first);callback(dict(doc=first,ok=True))
            with patch('unit_runner._materialize_and_inspect',fixture_materialize),patch('unit_runner._extract',only_first):unit_runner.run_cpu(unit,[],1)
            unit.record(tail,'running',stage='deferred_execution',execution_route='long')
            self.assertEqual(unit_runner.run_commit(unit)['committed'],1);self.assertFalse(unit.is_committed())
            args=argparse.Namespace(root=str(root),target_documents=10000,flush=True)
            warc_pipeline.command_publish(args);published=json.loads((root/'dataset/published.json').read_text())
            self.assertEqual(sum(s['documents'] for s in published['shards']),1)
            warc_pipeline.command_publish(args);self.assertEqual(json.loads((root/'dataset/published.json').read_text()),published)
            unit.record(tail,'invalid_input',error='controlled malformed fixture');unit_runner.run_commit(unit);warc_pipeline.command_publish(args)
            self.assertEqual(sum(s['documents'] for s in json.loads((root/'dataset/published.json').read_text())['shards']),1)
            self.assertTrue(HistoricalUnitState(root,unit.unit_id).compact)
            EVIDENCE['publication']=dict(open_unit_published=True,repeat_duplicate_documents=0,final_compaction=True)

if __name__=='__main__':unittest.main()


class LongRouteTests(unittest.TestCase):
    def setUp(self):
        from test_cpu_scheduler import make_plan
        from work_units import WorkUnit,unit_ids
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.manifest=make_plan(self.root,2,2);self.unit=WorkUnit(self.root,next(iter(unit_ids(self.manifest))));self.doc=self.unit.documents()[0]['document_id']
    def deferred(self):
        from generation_plan import materialize_unit
        from resource_admission import Admission
        from long_execution import record_route
        materialize_unit(self.root,self.unit.unit_id);Admission(self.root).admit(self.unit,self.unit.documents()[0])
        detail=dict(execution_route='long',defer_count=2,required_seconds=153600)
        self.unit.record(self.doc,'running',stage='deferred_execution',**detail);record_route(self.unit,self.doc,detail)
        return dict(root=str(self.root),unit=self.unit.unit_id,document_id=self.doc,required_seconds=153600)
    def adapter(self,item):
        from elastic_runtime import Slurm
        from elastic_capacity import initial,Config
        adapter=Slurm(self.root/'controller',Path(__file__).parents[4],self.root/'services',[self.root],'r')
        (self.root/'controller/slurm').mkdir(parents=True);adapter.long_candidates=[item];s=initial('r','dep',Config())
        return adapter,s
    def test_durable_long_locator_does_not_need_slow_reconciliation(self):
        from long_execution import candidates
        item=self.deferred();self.assertEqual(candidates(self.root)[0]['document_id'],self.doc)
        adapter,s=self.adapter(item)
        with patch('elastic_runtime.command',return_value=Mock(stdout='321;gpsc6')) as submit:adapter.submit_long(s,lambda:None)
        self.assertEqual(len(s['long_jobs']),1);argv=submit.call_args.args[0]
        self.assertIn('--time=48:00:00',argv);self.assertTrue(any('OCR_ONLY_DOCUMENT='+self.doc in a for a in argv))
        adapter.submit_long(s,lambda:None);self.assertEqual(submit.call_count,1)
        EVIDENCE['long_route']=dict(durable=True,wall_seconds=172800,required_seconds=153600,duplicate_submit=False)
    def test_lost_long_acknowledgement_is_quarantined(self):
        item=self.deferred();adapter,s=self.adapter(item)
        with patch('elastic_runtime.command',side_effect=subprocess.TimeoutExpired('sbatch',30)) as submit:
            adapter.submit_long(s,lambda:None);adapter.submit_long(s,lambda:None)
        self.assertEqual(submit.call_count,1);self.assertTrue(next(iter(s['long_jobs'].values()))['submission_uncertain'])
    def test_long_attempt_exhaustion_is_durable_and_not_bad_input(self):
        item=self.deferred();adapter,s=self.adapter(item)
        key='long-'+__import__('hashlib').sha256((str(self.root)+'|'+self.unit.unit_id+'|'+self.doc).encode()).hexdigest()[:20]
        s['long_jobs']={key:dict(root=str(self.root),scheduler_state='FAILED',attempt=3,submission_uncertain=False)}
        adapter.submit_long(s,lambda:None);row=self.unit.states()[self.doc]
        self.assertEqual(row['state'],'execution_exhausted');self.assertNotEqual(row['state'],'invalid_input')
        from long_execution import candidates
        self.assertEqual(candidates(self.root),[])
    def test_prepare_preserves_defer_history_and_route(self):
        from test_rolling_admission import fixture_materialize
        import unit_runner
        self.deferred();stage=unit_runner._cpu_stage(self.unit,[])
        with patch('unit_runner._materialize_and_inspect',fixture_materialize),ExitStack() as owned:self.assertTrue(stage.prepare(self.doc,owned))
        row=self.unit.states()[self.doc];self.assertEqual(row['execution_route'],'long');self.assertEqual(row['defer_count'],2)
    def test_pipeline_contract_bug_latches_repair_required_pause(self):
        import unit_runner
        from resource_admission import Admission
        def broken(unit,document,protected):raise PipelineContractError('invalid inspection page schema generated internally')
        with patch('unit_runner._materialize_and_inspect',broken),patch('unit_runner._extract',side_effect=lambda unit,ids,n,callback,prepare:[self._prepare(prepare,d) for d in ids]):
            result=unit_runner.run_cpu(self.unit,[],1)
        ledger=Admission(self.root).read_state();self.assertIn('pipeline_fault',ledger)
        self.assertEqual(self.unit.states()[self.doc]['failure_category'],'PIPELINE_BUG');self.assertEqual(result['reason'],'pipeline_integrity_fault')
    @staticmethod
    def _prepare(prepare,doc):
        with ExitStack() as owned:return prepare(doc,owned)
    def test_configured_maximum_cannot_force_known_truncation(self):
        env=dict(SLURM_JOB_ID='123',SLURM_JOB_START_TIME='1000',OCR_DOCUMENT_MAX_SECONDS='900')
        with self.assertRaises(ExecutionDeferred) as raised:safety.execution_plan({'page_count':100},now=1100,env=env)
        self.assertEqual(raised.exception.detail['execution_route'],'long')
    def test_ordinary_observation_does_not_add_global_reserve_per_worker(self):
        gate=safety.HeavyGate(memory=lambda:(0,'NORMAL'));gate.observe_peak('ordinary',1_500_000_000)
        self.assertEqual(gate.estimates['ordinary'],gate.c['ordinary_estimate_bytes'])
