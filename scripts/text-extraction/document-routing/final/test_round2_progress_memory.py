import copy
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from worker_progress import Progress, classify, productive, process_sample
from memory_diagnostics import Diagnostics, capture, memory_type
from lane_telemetry import observe, snapshot


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir='/dev/shm')
        self.env=patch.dict(os.environ,OCR_LOCAL_TELEMETRY=self.tmp.name,OCR_LANE_ID='L1',OCR_LANE_GENERATION='2',SLURM_JOB_ID='123')
        self.env.start();self.addCleanup(self.env.stop);self.addCleanup(self.tmp.cleanup)

    def row(self):
        return dict(heartbeat_at=3600,last_progress_at=3599,document_started_at=0,total_pages=1750,current_stage='docling')

    def test_long_working(self):
        row=self.row();self.assertEqual(classify(row,3600),'LONG_RUNNING_WORKING')
        self.assertTrue(productive(dict(progress_semantics_version=2,last_forward_progress_at=3599),3600))

    def test_heartbeat_only_stalls(self):
        row=self.row();row['last_progress_at']=0
        self.assertEqual(classify(row,3600),'POSSIBLY_STALLED')
        self.assertFalse(productive(dict(progress_semantics_version=2,last_forward_progress_at=0),3600,inflight=24))

    def test_missing_progress_not_productive(self):
        self.assertFalse(productive(dict(progress_semantics_version=2),3600,inflight=24))

    def test_future_progress_rejected(self):
        self.assertFalse(productive(dict(progress_semantics_version=2,last_forward_progress_at=3601),3600))

    def test_recent_completion_productive(self):
        self.assertTrue(productive(dict(progress_semantics_version=2,last_productive=3599),3600))

    def test_stage_and_page_advance(self):
        p=Progress('doc','token');old=p.row['last_progress_at']
        with patch('worker_progress.time.time',return_value=old+1):p.update('inspecting',page=1,total_pages=1750)
        self.assertEqual(p.row['last_progress_at'],old+1)
        with patch('worker_progress.time.time',return_value=old+2):p.update('inspecting',page=1)
        self.assertEqual(p.row['last_progress_at'],old+1)

    def test_cpu_and_io_thresholds(self):
        p=Progress('doc','token');start=p.row['last_progress_at']
        def row(cpu,io):return dict(pid=1,process_start='a',cpu_time_seconds=cpu,io_read_bytes=io)
        with patch('worker_progress.process_sample',return_value=row(0,0)),patch('worker_progress.process_tree',return_value=[row(0,0)]):p.sample(start+5)
        self.assertEqual(p.row['last_progress_at'],start)
        with patch('worker_progress.process_sample',return_value=row(.2,0)),patch('worker_progress.process_tree',return_value=[row(.2,0)]):p.sample(start+10)
        self.assertEqual(p.row['last_progress_at'],start+10)
        with patch('worker_progress.process_sample',return_value=row(.2,4096)),patch('worker_progress.process_tree',return_value=[row(.2,4096)]):p.sample(start+15)
        self.assertEqual(p.row['last_progress_at'],start+15)

    def test_replaced_subprocess_no_false_delta(self):
        p=Progress('doc','token');start=p.row['last_progress_at']
        p.baseline={(1,'old'):dict(cpu_time_seconds=0)}
        row=dict(pid=1,process_start='new',cpu_time_seconds=1000)
        with patch('worker_progress.process_sample',return_value=row),patch('worker_progress.process_tree',return_value=[row]):p.sample(start+5)
        self.assertEqual(p.row['last_progress_at'],start)

    def bound(self):
        observe('claim','doc',token='token');p=Progress('doc','token','g1')
        observe('assignment','doc',worker_pid=os.getpid(),worker_generation='g1');p.flush(time.time())
        return p

    def test_valid_binding(self):
        self.bound();self.assertEqual(len(snapshot(self.tmp.name)['workers']),1)

    def test_dead_worker_replacement_same_slot(self):
        self.bound();observe('assignment','doc',worker_pid=os.getpid(),worker_generation='g2')
        self.assertEqual(snapshot(self.tmp.name)['workers'],[])

    def test_stale_claim_rejected(self):
        p=self.bound();p.row['claim_token']='old';p.flush(time.time())
        self.assertEqual(snapshot(self.tmp.name)['workers'],[])

    def test_lane_restart_rejected(self):
        self.bound()
        with patch.dict(os.environ,OCR_LANE_GENERATION='3'):self.assertEqual(snapshot(self.tmp.name)['workers'],[])

    def test_pid_reuse_rejected(self):
        p=self.bound();p.row['process_start']='wrong';p.flush(time.time())
        self.assertEqual(snapshot(self.tmp.name)['workers'],[])

    def test_release_cleans_local_record(self):
        self.bound();observe('release','doc');s=snapshot(self.tmp.name)
        self.assertEqual(s['inflight'],0);self.assertEqual(len(s['completed_workers']),1)
        self.assertFalse((Path(self.tmp.name)/'worker-token.json').exists())

    def test_pss_available(self):
        row=process_sample(os.getpid(),detailed=True)
        self.assertGreater(row['pss_bytes'],0);self.assertGreaterEqual(row['uss_bytes'],0)

    def test_productive_lane_seconds_uses_progress(self):
        from elastic_capacity import Policy,Config
        from test_elastic_capacity import state,observation
        s=state(lanes=1,active=1);p=Policy(s,Config())
        o=observation(3600,lanes=1)
        for job in o['jobs'].values():job.update(inflight=1,progress=dict(progress_semantics_version=2,last_forward_progress_at=3599))
        p.update_rates(o,3600,{'chandra':1,'granite':1})
        self.assertEqual(s['exposure_samples'][-1]['productive'],1)
        for job in o['jobs'].values():job['progress']['last_forward_progress_at']=0
        p.update_rates(o,3605,{'chandra':1,'granite':1})
        self.assertEqual(s['exposure_samples'][-1]['productive'],0)

    def test_controller_activity_long_and_stalled(self):
        from elastic_capacity import Policy,Config
        from test_elastic_capacity import state,observation
        for last,expected in [(3599,'PRODUCTIVE'),(0,'STALLED')]:
            s=state(lanes=1,active=1);p=Policy(s,Config());o=observation(3600,lanes=1)
            for job in o['jobs'].values():job.update(inflight=1,progress=dict(progress_semantics_version=2,last_forward_progress_at=last,oldest_claim=0))
            p.step(o,3600)
            self.assertEqual(next(iter(s['lanes'].values()))['activity'],expected)

    def test_external_cpu_observes_worker_when_python_sampler_stale(self):
        p=self.bound();p.row.update(last_progress_at=time.time()-1000,heartbeat_at=time.time()-1000);p.flush(time.time())
        snapshot(self.tmp.name)
        actual=process_sample(os.getpid());actual['cpu_time_seconds']+=1
        with patch('worker_progress.process_sample',return_value=actual):s=snapshot(self.tmp.name)
        self.assertEqual(s['workers'][0]['progress_evidence'],'external_cpu')
        self.assertGreater(s['last_forward_progress_at'],time.time()-1)

    def test_simulated_hour_cpu_bound_without_page_callbacks(self):
        from elastic_capacity import Policy,Config
        from test_elastic_capacity import state,observation
        with patch('worker_progress.time.time',return_value=0):p=Progress('doc','token')
        p.row.update(current_stage='docling',document_started_at=0,last_progress_at=0)
        s=state(lanes=1,active=1);controller=Policy(s,Config())
        for t in range(0,3606,5):
            live=dict(pid=1,process_start='one',cpu_time_seconds=t*.5,io_read_bytes=0,io_write_bytes=0)
            with patch('worker_progress.process_sample',return_value=live),patch('worker_progress.process_tree',return_value=[live]):p.sample(t)
            progress=dict(progress_semantics_version=2,last_forward_progress_at=p.row['last_progress_at'],oldest_claim=0)
            o=observation(t,lanes=1)
            for job in o['jobs'].values():job.update(inflight=1,progress=progress)
            controller.step(o,t)
            self.assertEqual(next(iter(s['lanes'].values()))['activity'],'PRODUCTIVE')
            self.assertEqual(s['exposure_samples'][-1]['productive'],1)
        self.assertEqual(classify(p.row,3605),'LONG_RUNNING_WORKING')
        self.assertEqual(p.row['pages_processed'],0)

    def test_simulated_sleeping_worker_heartbeat_does_not_advance(self):
        with patch('worker_progress.time.time',return_value=0):p=Progress('doc','token')
        live=dict(pid=1,process_start='one',cpu_time_seconds=1,io_read_bytes=0,io_write_bytes=0,process_state='S')
        for t in range(0,1206,5):
            with patch('worker_progress.process_sample',return_value=live),patch('worker_progress.process_tree',return_value=[live]):p.sample(t)
        self.assertEqual(p.row['last_progress_at'],0)
        self.assertEqual(classify(p.row,1205),'POSSIBLY_STALLED')
        self.assertFalse(productive(dict(progress_semantics_version=2,last_forward_progress_at=0),1205,inflight=1))

    def test_local_sampling_cpu_is_not_progress(self):
        p=Progress('doc','token');p.row['sampler_tid']=99;start=p.row['last_progress_at']
        def own(cpu):return dict(pid=os.getpid(),process_start='one',cpu_time_seconds=cpu,io_read_bytes=0,io_write_bytes=0)
        for t in (0,5,10,600):
            def read(pid,*args,**kwargs):return own(100+t) if pid==os.getpid() else own(t)
            with patch('worker_progress.process_sample',side_effect=read),patch('worker_progress.process_tree',return_value=[own(100+t)]):p.sample(start+t)
        self.assertEqual(p.row['last_progress_at'],start)

    def test_external_sampling_cpu_is_not_progress(self):
        p=self.bound();old=time.time()-1000;p.row.update(sampler_tid=99,last_progress_at=old,heartbeat_at=time.time());p.flush(time.time())
        actual=process_sample(os.getpid())
        def read0(pid,*args,**kwargs):return dict(actual,cpu_time_seconds=100 if pid==os.getpid() else 0)
        with patch('worker_progress.process_sample',side_effect=read0):snapshot(self.tmp.name)
        def read1(pid,*args,**kwargs):return dict(actual,cpu_time_seconds=110 if pid==os.getpid() else 10)
        with patch('worker_progress.process_sample',side_effect=read1):s=snapshot(self.tmp.name)
        self.assertEqual(s['last_forward_progress_at'],old)
        self.assertEqual(s['workers'][0]['classification'],'POSSIBLY_STALLED')

    def test_reaped_short_lived_child_cpu_is_progress(self):
        p=Progress('doc','token');start=p.row['last_progress_at']
        for t,child_cpu in [(0,0),(5,2)]:
            live=dict(pid=os.getpid(),process_start='one',cpu_time_seconds=1,children_cpu_time_seconds=child_cpu)
            with patch('worker_progress.process_sample',return_value=live),patch('worker_progress.process_tree',return_value=[live]):p.sample(start+t)
        self.assertEqual(p.row['last_progress_at'],start+5)

    def test_dead_claim_parent_rejects_live_orphan_worker(self):
        self.bound();path=Path(self.tmp.name)/'progress.json';state=json.loads(path.read_text())
        state['active']['doc']['claim_owner_start']='dead-parent-generation';path.write_text(json.dumps(state))
        self.assertEqual(snapshot(self.tmp.name)['workers'],[])

    def test_telemetry_setup_failure_is_advisory(self):
        from worker_progress import start,close
        with patch('worker_progress.Progress',side_effect=OSError('unavailable local storage')):
            self.assertIsNone(start('doc','token',sample=True))
        close()

    def test_preparation_thread_sampler(self):
        p=Progress('doc','token',sample='thread')
        try:
            self.assertIn('thread_cpu_time_seconds',p.row)
            self.assertIsNotNone(p.thread)
        finally:p.close()


class MemoryTests(unittest.TestCase):
    def test_process_dominant(self):self.assertEqual(memory_type(dict(anon=90,file=5,kernel=5)),'PROCESS_RESIDENT_DOMINANT')
    def test_file_cache_dominant(self):self.assertEqual(memory_type(dict(anon=5,file=90,kernel=5)),'FILE_CACHE_DOMINANT')
    def test_kernel_dominant(self):self.assertEqual(memory_type(dict(anon=5,file=5,kernel=90)),'KERNEL_DOMINANT')
    def test_mixed(self):self.assertEqual(memory_type(dict(anon=40,file=40,kernel=20)),'MIXED')
    def test_missing_evidence(self):self.assertEqual(memory_type({}),'INSUFFICIENT_EVIDENCE')

    def test_zero_inflight_and_recovery(self):
        d=Diagnostics();p=dict(inflight=24,extracted=0)
        self.assertIn('lane_start',d.observe(dict(state='NORMAL',current=70),p,0))
        self.assertIn('warning_crossing',d.observe(dict(state='MEMORY_WARNING',current=86),p,5))
        reasons=d.observe(dict(state='MEMORY_WARNING',current=84.7),dict(inflight=0,extracted=24),10)
        self.assertIn('zero_inflight_warning',reasons);self.assertIn('completion_while_warning',reasons)
        self.assertIn('recovery',d.observe(dict(state='NORMAL',current=78),dict(inflight=0,extracted=24),15))

    def test_interval_bounded(self):
        d=Diagnostics();p=dict(inflight=1,extracted=0)
        d.observe(dict(state='MEMORY_WARNING'),p,0)
        self.assertEqual(d.observe(dict(state='MEMORY_WARNING'),p,1),[])
        self.assertIn('warning_periodic',d.observe(dict(state='MEMORY_WARNING'),p,60))

    def test_hard_emergency(self):
        d=Diagnostics();r=d.observe(dict(state='MEMORY_HARD_STOP',current=132_000_000_000),dict(inflight=1),0)
        self.assertIn('hard',r);self.assertIn('emergency',r)

    def test_capture_stat_events_pressure_and_pss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,value in {'memory.current':'84700000000','memory.peak':'90000000000','memory.stat':'anon 5000000000\nfile 78000000000\nkernel 1700000000\ninactive_file 77000000000\nslab 1000000\nworkingset_refault_file 123','memory.events':'oom 0\nhigh 1','memory.pressure':'some avg10=0.00 total=0'}.items():(root/name).write_text(value)
            r=capture(root,os.getpid(),dict(inflight=0))
            self.assertEqual(r['classification'],'FILE_CACHE_DOMINANT')
            self.assertTrue(r['pss_complete']);self.assertIn('workingset_refault_file',r['memory.stat'])
            self.assertIn('memory.events',r);self.assertIn('memory.pressure',r)

    def test_one_large_worker_and_distributed_growth(self):
        from unittest.mock import patch
        d=Diagnostics()
        def sample(values):
            return dict(processes=[dict(pid=i,process_start='a',pss_bytes=v,role='extraction_worker') for i,v in enumerate(values)],timestamp=0,classification='PROCESS_RESIDENT_DOMINANT',sampling_seconds=0)
        with tempfile.TemporaryDirectory() as tmp:
            with patch('memory_diagnostics.capture',return_value=sample([90]+[1]*23)):one=d.write(tmp,None,1,{},['periodic'])
            self.assertGreater(one['worker_pss_distribution']['largest_share'],.7)
            with patch('memory_diagnostics.capture',return_value=sample([91]+[2]*23)):all_workers=d.write(tmp,None,1,{},['periodic'])
            self.assertEqual(all_workers['worker_pss_distribution']['growing_workers'],24)
            d=Diagnostics()
            with patch('memory_diagnostics.capture',return_value=sample([30]*24)):distributed=d.write(tmp,None,1,{},['periodic'])
            self.assertAlmostEqual(distributed['worker_pss_distribution']['largest_share'],1/24)

    def test_actual_warning_crossing_after_predictive_warning(self):
        d=Diagnostics();p=dict(inflight=1,extracted=0)
        d.observe(dict(state='MEMORY_WARNING',current=80_000_000_000),p,0)
        self.assertIn('warning_threshold_crossing',d.observe(dict(state='MEMORY_WARNING',current=86_000_000_000),p,5))

    def test_baseline_survives_periodic_ring_wrap(self):
        d=Diagnostics()
        sample=dict(timestamp=0,processes=[],classification='INSUFFICIENT_EVIDENCE',sampling_seconds=0)
        with tempfile.TemporaryDirectory() as tmp,patch('memory_diagnostics.capture',return_value=sample):
            d.write(tmp,None,1,{},['lane_start'])
            for _ in range(70):d.write(tmp,None,1,{},['periodic'])
            self.assertEqual(json.loads((Path(tmp)/'first-lane_start.json').read_text())['sequence'],1)
            self.assertEqual(len(list(Path(tmp).glob('snapshot-*.json'))),64)

    def test_recovery_policy_unchanged(self):
        from memory_guard import Policy,Config
        p=Policy(Config())
        for t,n,expected in [(0,86,'MEMORY_WARNING'),(1,78,'MEMORY_WARNING'),(5.9,78,'MEMORY_WARNING'),(6,78,'NORMAL')]:
            self.assertEqual(p.update(dict(timestamp=t,current=int(n*1e9)),t),expected)

if __name__=='__main__':unittest.main()
