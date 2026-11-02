"""Deterministic memory safety tests; no dependency on host cgroups."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from memory_guard import *
from resource_admission import Admission, AdmissionBlocked, _atomic

class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.proc=self.root/'proc';self.mount=self.root/'cg'
        self.member='/system.slice/slurmstepd.scope/job_123/step_batch/user/task_0'
        self.job=self.mount/'system.slice/slurmstepd.scope/job_123'
        leaf=self.mount/self.member.lstrip('/');leaf.mkdir(parents=True)
        node=leaf
        while node!=self.job:
            (node/'memory.max').write_text('max');node=node.parent
        for ancestor in (self.job.parent,self.job.parent.parent):
            (ancestor/'memory.max').write_text('max')
        (self.job/'memory.max').write_text('150994944000')
        (self.job/'memory.current').write_text('123456')
        for pid in (1,2):
            p=self.proc/str(pid);p.mkdir(parents=True)
            (p/'cgroup').write_text('0::'+self.member+'\n')
            (p/'mountinfo').write_text(f'27 21 0:24 / {self.mount} rw - cgroup2 cgroup rw\n')
    def test_exact_job_unbounded_leaf_bounded_ancestor(self):
        scope=discover('123',[1,2],self.proc)
        self.assertEqual(scope.path,self.job);self.assertEqual(scope.limit,150994944000)
    def test_wrong_job(self):
        with self.assertRaises(ValueError):discover('124',[1,2],self.proc)
    def test_second_process_other_job(self):
        (self.proc/'2/cgroup').write_text('0::/system.slice/job_124/task_0')
        with self.assertRaises(ValueError):discover('123',[1,2],self.proc)
    def test_missing_membership(self):
        (self.proc/'1/cgroup').unlink()
        with self.assertRaises(OSError):discover('123',[1],self.proc)
    def test_unbounded_job(self):
        (self.job/'memory.max').write_text('max')
        with self.assertRaises(ValueError):discover('123',[1],self.proc)
    def test_malformed_limit(self):
        (self.job/'memory.max').write_text('12MiB')
        with self.assertRaises(ValueError):discover('123',[1],self.proc)
    def test_stricter_worker_scope(self):
        (self.mount/self.member.lstrip('/')/'memory.max').write_text('100')
        with self.assertRaises(ValueError):discover('123',[1],self.proc)
    def test_root_scope_rejected(self):
        (self.proc/'1/mountinfo').write_text(f'27 21 0:24 /system.slice/slurmstepd.scope/job_123 {self.mount} rw - cgroup2 cgroup rw\n')
        with self.assertRaises(ValueError):discover('123',[1],self.proc)
    def test_wrong_hierarchy(self):
        (self.proc/'1/mountinfo').write_text('27 21 0:24 / /tmp rw - cgroup cgroup rw\n')
        with self.assertRaises(ValueError):discover('123',[1],self.proc)
    def test_current_bytes_and_malformed(self):
        with patch('memory_guard.os.getpid',return_value=1):
            sampler=Sampler('123',2,proc=self.proc)
            self.assertEqual(sampler.cgroup()['current'],123456)
            (self.job/'memory.current').write_text('-1')
            with self.assertRaises(ValueError):sampler.cgroup()
        self.assertEqual(byte_value(' 150994944000\n'),150994944000)

class PolicyTests(unittest.TestCase):
    def setUp(self):self.p=Policy(Config(warning=100,hard=200,hysteresis=20,recovery_dwell=5,node_floor=1))
    def sample(self,v,t):return dict(timestamp=t,current=v,limit=300)
    def test_normal_warning_hysteresis_recovery(self):
        for value,t,state in [(99,0,NORMAL),(100,1,WARNING),(90,2,WARNING),(80,3,WARNING),(81,7,WARNING),(79,8,WARNING),(79,13,NORMAL)]:
            self.assertEqual(self.p.update(self.sample(value,t),t),state)
    def test_hard_latched(self):
        self.assertEqual(self.p.update(self.sample(200,0),0),HARD)
        self.assertEqual(self.p.update(self.sample(0,1),1),HARD)
    def test_missing_pause_bounded_stop(self):
        for t,s in [(0,WARNING),(4,WARNING),(5,HARD)]:self.assertEqual(self.p.update(None,t),s)
    def test_stale_low_is_not_healthy(self):
        self.assertEqual(self.p.update(self.sample(0,0),4),WARNING)
        self.assertEqual(self.p.update(self.sample(0,0),14),HARD)
    def test_missing_recovers_only_after_dwell(self):
        self.p.update(None,0)
        self.assertEqual(self.p.update(self.sample(0,1),1),WARNING)
        self.assertEqual(self.p.update(self.sample(0,6),6),NORMAL)
    def test_node_secondary_floor(self):self.assertEqual(self.p.update(dict(timestamp=0,current=0,node_available=0),0),HARD)
    def test_cannot_raise_emergency(self):
        with self.assertRaises(ValueError):Config(emergency=133_000_000_000)
        with self.assertRaises(ValueError):Config(hard=151_000_000_000)
    def test_enforced_limit_is_upper_bound(self):self.assertEqual(self.p.update(dict(timestamp=0,current=150,limit=150),0),HARD)

class SourceTests(unittest.TestCase):
    def good(self):return dict(timestamp=10,current=42)
    def bad(self):raise ValueError('invalid scope')
    def test_cgroup_priority(self):
        def expensive():self.fail('No fallback while cgroup is valid')
        self.assertEqual(select_source(self.good,expensive,expensive,10)['source'],'cgroup')
    def test_pss(self):
        result=select_source(self.bad,self.good,self.good,10)
        self.assertEqual(result['source'],'pss');self.assertIn('invalid scope',result['fallback_reason'])
    def test_rss(self):self.assertEqual(select_source(self.bad,self.bad,self.good,10)['source'],'rss_fallback')
    def test_stale_pss(self):self.assertEqual(select_source(self.bad,lambda:dict(timestamp=0,current=1),self.good,10)['source'],'rss_fallback')
    def test_all_missing(self):self.assertNotIn('current',select_source(self.bad,self.bad,self.bad,10))

class AdmissionMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.path=self.root/'memory.json'
        self.state=dict(memory_guards={'123':dict(path=str(self.path),token='abc',stale=3)})
        self.env=patch.dict(os.environ,SLURM_JOB_ID='123');self.env.start();self.addCleanup(self.env.stop)
    def observe(self,status,timestamp=10,token='abc'):atomic(self.path,dict(state=status,timestamp=timestamp,token=token,job='123'))
    def test_unbound_compatible(self):self.assertEqual(admission_status({},10),NORMAL)
    def test_warning_hard_missing_stale_bad_token(self):
        for status in (WARNING,HARD):
            self.observe(status);self.assertEqual(admission_status(self.state,10),status)
        self.observe(NORMAL,token='wrong');self.assertEqual(admission_status(self.state,10),WARNING)
        self.observe(NORMAL);self.assertEqual(admission_status(self.state,14),WARNING)
        self.path.unlink();self.assertEqual(admission_status(self.state,10),WARNING)
    def test_cpu_claim_gates_existing_candidate_without_failure(self):
        from test_resource_admission import AdmissionTests
        fixture=AdmissionTests();fixture.root=self.root
        unit=fixture.unit();controller=Admission(self.root);controller.admit(unit)
        before=controller.read_state()['active']
        with controller.locked() as state:state.update(self.state);_atomic(controller.path,state)
        self.observe(WARNING,timestamp=100)
        with patch('memory_guard.time.time',return_value=100):
            with self.assertRaises(AdmissionBlocked):
                with controller.claim(unit,unit.documents()[0],'cpu_processing'):pass
        self.assertEqual(controller.read_state()['active'],before)
        with controller.claim(unit,unit.documents()[0],'model_running'):pass
        self.assertEqual(controller.read_state()['active'][unit.documents()[0]['document_id']]['state'],'model_running')
    def test_monitor_death_owned_group_fake_time(self):
        class Event:
            count=0
            def wait(self,interval):self.count+=1;return self.count>3
        with patch('memory_guard.time.time',side_effect=[0,4,5]),patch('memory_guard.os.getpid',return_value=99),patch('memory_guard.os.getpgrp',return_value=99),patch('memory_guard.os.getsid',return_value=99),patch('memory_guard.os.killpg') as kill:
            actor_watchdog(self.path,'abc',Config(),Event());kill.assert_called_once_with(99,9)

if __name__=='__main__':unittest.main()

class DispatchRaceTests(unittest.TestCase):
    def test_warning_prevents_selection_and_materialization_then_recovers(self):
        from cpu_scheduler import CPUScheduler
        from types import SimpleNamespace
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as directory:
            scheduler=CPUScheduler(Path(directory),[],capacity_wait=0)
            scheduler.controller.check_memory=Mock(side_effect=[AdmissionBlocked('memory_pressure'),None])
            stage=SimpleNamespace(unit='unit',prepare='prepare',on_result='result')
            scheduler._candidate=Mock(return_value=(stage,'document'))
            scheduler._materialize_next=Mock(side_effect=AssertionError('No materialization'))
            with patch.object(scheduler.lock,'wait') as wait:
                result=scheduler.next_job()
            wait.assert_called_once_with(timeout=.25)
            scheduler._candidate.assert_called_once()
            self.assertEqual(result[:4],('unit','document','prepare','result'))

    def test_warning_blocks_new_document_before_scratch_or_claim(self):
        from test_resource_admission import AdmissionTests
        with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,SLURM_JOB_ID='123'):
            root=Path(directory);fixture=AdmissionTests();fixture.root=root
            unit=fixture.unit();controller=Admission(root);path=root/'metric.json'
            with controller.locked() as state:
                state['memory_guards']={'123':dict(path=str(path),token='x',stale=3)}
                _atomic(controller.path,state)
            atomic(path,dict(timestamp=100,state=WARNING,job='123',token='x'))
            with patch('memory_guard.time.time',return_value=100):
                with self.assertRaises(AdmissionBlocked):controller.admit(unit)
            self.assertEqual(controller.read_state()['active'],{})
            self.assertFalse(unit.scratch.exists())

class AdditionalSafetyTests(unittest.TestCase):
    def test_fallback_freshness_is_separate_from_fast_heartbeat(self):
        c=Config(warning=100,hard=200,hysteresis=20,node_floor=1)
        p=Policy(c)
        self.assertEqual(p.update(dict(source='pss',timestamp=0,current=1),5),NORMAL)
        self.assertEqual(p.update(dict(source='pss',timestamp=0,current=1),11),WARNING)

    def test_warning_hard_observation_has_no_dependency_on_ack_file(self):
        with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,SLURM_JOB_ID='123'):
            path=Path(directory)/'metric.json'
            state=dict(memory_guards={'123':dict(path=str(path),token='x',stale=3)})
            atomic(path,dict(token='x',job='123',timestamp=10,state=WARNING))
            self.assertEqual(admission_status(state,10),WARNING)
            self.assertFalse(Path(str(path)+'.ack').exists())
            with patch('memory_guard.time.time',return_value=10):
                with self.assertRaises(AdmissionBlocked):Admission.check_memory(state)

    def test_monitor_hard_observation_stops_session_without_waiting_for_parent(self):
        class Event:
            def wait(self,interval):return False
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'metric.json'
            atomic(path,dict(timestamp=10,token='abc',state=HARD))
            with patch('memory_guard.time.time',return_value=10),patch('memory_guard.os.getpid',return_value=99),patch('memory_guard.os.getpgrp',return_value=99),patch('memory_guard.os.getsid',return_value=99),patch('memory_guard.os.killpg') as kill:
                actor_watchdog(path,'abc',Config(),Event());kill.assert_called_once_with(99,9)

class PendingAdmissionTests(unittest.TestCase):
    def test_pending_claim_consumes_refill_slot_before_materialization(self):
        from cpu_scheduler import CPUScheduler
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);Admission(root).configure({'max_active_documents':1})
            scheduler=CPUScheduler(root,[])
            scheduler.assigned.add(('unit','preparing-document'))
            scheduler._candidate=Mock(return_value=None)
            scheduler._materialize_next=Mock(side_effect=AssertionError('Prepared claim still owns refill slot'))
            scheduler._wait=Mock(return_value=False)
            self.assertIsNone(scheduler.next_job())
            scheduler._materialize_next.assert_not_called()

class ParentDeathTests(unittest.TestCase):
    def test_dead_guard_pid_closes_admission_even_with_fresh_normal_observation(self):
        with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,SLURM_JOB_ID='123'):
            path=Path(directory)/'metric.json'
            atomic(path,dict(timestamp=10,state=NORMAL,token='x',job='123'))
            state=dict(memory_guards={'123':dict(path=str(path),token='x',stale=3,pid=77)})
            with patch('memory_guard.os.kill',side_effect=ProcessLookupError):
                self.assertEqual(admission_status(state,10),WARNING)

    def test_reparented_actor_stops_despite_fresh_heartbeat(self):
        class Event:
            def wait(self,interval):return False
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'metric.json'
            atomic(path,dict(timestamp=5,token='abc',state=NORMAL,monitor_pid=77))
            with patch('memory_guard.time.time',side_effect=[5,9,10]),patch('memory_guard.os.getppid',return_value=88),patch('memory_guard.os.getpid',return_value=99),patch('memory_guard.os.getpgrp',return_value=99),patch('memory_guard.os.getsid',return_value=99),patch('memory_guard.os.killpg') as kill:
                actor_watchdog(path,'abc',Config(),Event());kill.assert_called_once_with(99,9)

class ElasticMemoryTests(unittest.TestCase):
    def test_decimal_threshold_boundaries_and_five_second_recovery(self):
        p=Policy();self.assertEqual(p.config.warning,85_000_000_000)
        for value,t,expected in [(84_999_999_999,0,NORMAL),(85_000_000_000,1,WARNING),
                (78_000_000_000,2,WARNING),(78_000_000_001,6,WARNING),
                (78_000_000_000,7,WARNING),(78_000_000_000,11.9,WARNING),(78_000_000_000,12,NORMAL),
                (109_000_000_000,13,HARD),(132_000_000_000,14,HARD)]:
            self.assertEqual(p.update(dict(timestamp=t,current=value),t),expected)

    def test_predictive_pause_requires_smoothed_sustained_growth(self):
        p=Policy()
        for t in range(31):
            value=40_000_000_000+t*1_400_000_000
            result=p.update(dict(timestamp=t,current=value),t)
            if result==WARNING:break
        self.assertEqual(result,WARNING)
        self.assertLess(value,85_000_000_000)
        self.assertTrue(p.predictive)
        for j in range(31,70):p.update(dict(timestamp=j,current=60_000_000_000),j)
        self.assertEqual(p.state,NORMAL)

    def test_noisy_single_jump_does_not_predict_or_cached_sample_inflate_slope(self):
        p=Policy()
        for t in range(20):p.update(dict(timestamp=t,current=40_000_000_000+(1_000_000_000 if t%2 else 0)),t)
        self.assertEqual(p.state,NORMAL)
        before=p.slope
        for _ in range(10):p.update(dict(timestamp=19,current=41_000_000_000),19)
        self.assertEqual(p.slope,before)
