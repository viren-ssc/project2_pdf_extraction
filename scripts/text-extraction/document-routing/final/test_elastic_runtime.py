"""Scheduler delivery ambiguity, restart, drain, and resource-shape integration."""
import dataclasses
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch, Mock

from elastic_capacity import Config, initial, Policy, admission
from elastic_runtime import Slurm, node_capacity
from model_services import atomic
from test_elastic_capacity import observation, state


class RuntimeFixture(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.service=self.root/'services';self.service.mkdir()
        atomic(self.service/'services.json',dict(deployment='dep',slots={}))
        self.adapter=Slurm(self.root,self.root,self.service,[self.root/'P0'],'run')
        self.s=initial('run','dep',Config());self.persist=lambda:atomic(self.root/'controller-state.json',self.s)

class RuntimeTests(RuntimeFixture):
    def test_lost_sbatch_ack_restart_adopts_once_without_resubmit(self):
        calls=[]
        def ambiguous(argv):calls.append(argv);raise subprocess.TimeoutExpired(argv,30)
        with patch('elastic_runtime.command',side_effect=ambiguous):self.adapter.allocate(self.s,2,self.persist)
        self.assertEqual(len(calls),1)
        saved=json.loads((self.root/'controller-state.json').read_text());lane=saved['lanes']['P0-L0']
        self.assertTrue(lane['submission_uncertain'])
        name=lane['submission_name']
        def find(argv):
            self.assertNotEqual(argv[0],'sbatch')
            return Mock(stdout=f'321|{os.environ.get("USER","vib000")}|{name}\n' if argv[2]=='gpsc5' else '')
        with patch('elastic_runtime.command',side_effect=find):self.adapter.recover_intents(saved)
        self.assertEqual(saved['lanes']['P0-L0']['job_id'],'321')
        self.assertFalse(saved['lanes']['P0-L0']['submission_uncertain'])
        with patch('elastic_runtime.command',side_effect=AssertionError('Recovered intent should not query or submit again')):
            self.adapter.recover_intents(saved)

    def test_missing_intent_result_remains_quarantined(self):
        with patch('elastic_runtime.command',side_effect=subprocess.TimeoutExpired('sbatch',30)):
            self.adapter.allocate(self.s,1,self.persist)
        with patch('elastic_runtime.command',return_value=Mock(stdout='')):
            self.adapter.apply(self.s,[dict(action='allocate_cpu',count=2)],self.persist)
        self.assertEqual(len(self.s['lanes']),1)
        self.assertTrue(self.s['lanes']['P0-L0']['submission_uncertain'])

    def test_no_submission_before_durable_intent(self):
        def fail():raise OSError('fsync failure')
        with patch('elastic_runtime.command') as run:
            with self.assertRaises(OSError):self.adapter.allocate(self.s,1,fail)
            run.assert_not_called()

    def test_replacement_requires_proven_dead_generation(self):
        self.s['lanes']['P0-L0']=dict(root=str(self.root/'P0'),generation=4,job_id='100',
                            scheduler_state='PREEMPTED',status='LOST')
        with patch('elastic_runtime.command',return_value=Mock(stdout='201;gpsc6')) as run:
            self.adapter.allocate(self.s,1,self.persist)
        self.assertEqual(len(self.s['lanes']),1)
        self.assertEqual(self.s['lanes']['P0-L0']['generation'],5)
        self.assertEqual(self.s['lanes']['P0-L0']['job_id'],'201')
        self.assertIn('--mem=144000M',run.call_args.args[0])
        self.assertIn('--cpus-per-task=40',run.call_args.args[0])

    def test_node_capacity_requires_memory_and_correct_partition(self):
        def node(cpus,memory,partition='standard',states=['IDLE']):
            return dict(state=states,cpus=cpus,alloc_cpus=0,real_memory=memory,alloc_memory=0,partitions=[partition])
        result=node_capacity([node(1000,1000),node(80,288000),node(4000,2000000,'standard_testing'),node(40,144000,states=['IDLE','DRAIN'])])
        self.assertEqual(result['schedulable_free_lanes'],2)
        result=node_capacity([dict(node(64,512000,'gpu_a100'),gres='gpu:a100:4',gres_used='gpu:a100:2(IDX:0-1)')])
        self.assertEqual(result['gpu_available'],2)

    def test_draining_dispatch_returns_without_selecting_new_pdf(self):
        from cpu_scheduler import CPUScheduler
        from resource_admission import AdmissionBlocked
        scheduler=CPUScheduler(self.root,[])
        scheduler.controller.check_memory=Mock(side_effect=AdmissionBlocked('elastic_draining'))
        scheduler._candidate=Mock(side_effect=AssertionError('No selection after drain'))
        self.assertIsNone(scheduler.next_job())
        scheduler._candidate.assert_not_called()

    def test_intentional_drain_terminal_is_retired_and_never_new_claim_authority(self):
        s=state(lanes=1,active=0);s['lanes']['P0-L0']['status']='DRAINING';p=Policy(s,Config())
        for now in (100,135):
            obs=observation(now,lanes=1);obs['jobs']['P0-L0']['state']='COMPLETED';p.step(obs,now)
        self.assertEqual(s['lanes']['P0-L0']['status'],'RETIRED')

    def test_startup_floor_blocks_admission_and_allocations(self):
        s=state(lanes=0,active=0);p=Policy(s,Config())
        for now in range(100,601,5):
            obs=observation(now,lanes=0);obs['storage']['free_bytes']=2_300_000_000_000
            actions=p.step(obs,now)
            self.assertFalse(any(a['action']=='allocate_cpu' for a in actions))
        self.assertFalse(s.get('startup_verified',False))



class SupportLifecycleTests(RuntimeFixture):
    def test_support_ack_loss_is_adopted_without_duplicate_allocation(self):
        with patch('elastic_runtime.command',side_effect=subprocess.TimeoutExpired('sbatch',30)):
            self.adapter.ensure_support(self.s,self.persist)
        lane=self.s['support_jobs']['support-P0'];self.assertTrue(lane['submission_uncertain'])
        name=lane['submission_name']
        def recover(argv):
            if argv[0]=='sbatch':raise AssertionError('Support job must be adopted')
            if argv[0]=='sacct' and '--name='+name in argv:
                return Mock(stdout=f'345|{os.environ.get("USER","vib000")}|{name}\n' if argv[2]=='gpsc5' else '')
            if argv[0]=='sacct' and '-j' in argv:return Mock(stdout=f'345|{os.environ.get("USER","vib000")}|{name}|RUNNING\n')
            return Mock(stdout='')
        with patch('elastic_runtime.command',side_effect=recover):self.adapter.ensure_support(self.s,self.persist)
        self.assertFalse(lane['submission_uncertain']);self.assertEqual(lane['job_id'],'345')

    def test_published_desired_fleet_recovers_after_restart_before_action(self):
        self.s['desired_gpu']=dict(chandra=7,granite=3)
        with patch.object(self.adapter,'ensure_support'),patch.object(self.adapter,'retire_services'):
            self.adapter.apply(self.s,[],self.persist)
        self.assertEqual(json.loads((self.service/'services.json').read_text())['desired'],dict(chandra=7,granite=3))

class FinishedRootTests(RuntimeFixture):
    def test_finished_root_needs_no_model_consumer_heartbeat(self):
        with patch.object(self.adapter,'resources_snapshot',return_value={k:dict(schedulable_free_lanes=1,gpu_available=0) for k in ('gpsc5','gpsc6','gpsc7','gpsc8')}), \
             patch.object(self.adapter,'jobs',return_value={}), \
             patch('elastic_runtime.discover',return_value=[]), \
             patch('generation_plan.planning_snapshot',return_value=dict(unmaterialized_documents=0)):
            obs=self.adapter.reconcile(self.s,100)
        self.assertTrue(obs['clients_safe']);self.assertFalse(obs['work_remaining'])
        self.assertFalse(any(obs['root_cpu_supply'].values()))

class ConsumerHeartbeatTests(unittest.TestCase):
    def test_blocked_planning_snapshot_does_not_block_consumer_heartbeat(self):
        import elastic_consumers as consumers
        import threading,signal
        blocked=threading.Event();release=threading.Event();heartbeats=[]
        def view(root):
            blocked.set();release.wait(5);return dict(terminal=False)
        def heartbeat(path,value):
            if str(path).endswith('.consumers.json'):
                self.assertFalse(blocked.is_set())
                heartbeats.append(value);release.set();raise StopIteration('test exit after heartbeat')
        child=Mock();child.poll.return_value=None;child.pid=987654
        old={s:signal.getsignal(s) for s in (signal.SIGTERM,signal.SIGINT)}
        try:
            with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,OCR_CONTROLLER=directory,S1_ROOT=directory+'/P0',MODEL_SERVICES_ROOT=directory+'/services',SLURM_JOB_ID='123'), \
                 patch.object(consumers,'work_view',side_effect=view),patch.object(consumers,'discover',return_value=[]), \
                 patch.object(consumers.subprocess,'Popen',return_value=child),patch.object(consumers.os,'killpg'), \
                 patch.object(consumers,'telemetry_atomic',side_effect=heartbeat):
                with self.assertRaises(StopIteration):consumers.main()
            self.assertEqual(len(heartbeats),1)
            self.assertIn('downstream',heartbeats[0]['roles'])
        finally:
            release.set()
            for sig,handler in old.items():signal.signal(sig,handler)

class FinalTelemetryTests(RuntimeFixture):
    def test_task_final_is_observed_before_pdf_batch_ends_and_survives_compaction(self):
        from types import SimpleNamespace
        logical=dict(compacted=False,states={},workable=[],committed=False,unpublished_segments=0,
            models={k:dict(tasks=[],results=[]) for k in ('chandra','granite')})
        logical['models']['chandra']['results']=[dict(key='pdf:chandra:0',final=True,finished_epoch=99)]
        with patch.object(self.adapter,'resources_snapshot',return_value={k:dict(schedulable_free_lanes=1,gpu_available=0) for k in ('gpsc5','gpsc6','gpsc7','gpsc8')}), \
             patch.object(self.adapter,'jobs',return_value={}),patch('elastic_runtime.discover',return_value=[]), \
             patch('generation_plan.planning_snapshot',return_value=dict(unmaterialized_documents=0)), \
             patch('work_units.list_units',return_value=[SimpleNamespace(unit_id='unit')]), \
             patch('control_state.HistoricalUnitState') as history:
            history.return_value.refill_snapshot.side_effect=lambda:logical
            self.assertEqual(self.adapter.reconcile(self.s,100)['models']['chandra']['finals_per_min'],1)
            logical['compacted']=True
            self.assertEqual(self.adapter.reconcile(self.s,105)['models']['chandra']['finals_per_min'],1)
            self.assertEqual(self.adapter.reconcile(self.s,170)['models']['chandra']['finals_per_min'],0)

if __name__=='__main__':unittest.main()

class RecoveryBackoffTests(RuntimeFixture):
    def test_unresolved_submission_queries_back_off_and_remain_quarantined(self):
        lane=dict(submission_uncertain=True,submission_name='unique',submission_started=0,recovery_attempts=4)
        s=dict(lanes=dict(lane=lane))
        with patch('elastic_runtime.time.time',return_value=400),patch('elastic_runtime.command',return_value=Mock(stdout='')) as query:
            self.adapter.recover_intents(s);self.assertTrue(lane['needs_guidance'])
            n=query.call_count;self.adapter.recover_intents(s)
            self.assertEqual(query.call_count,n)
        self.assertTrue(lane['submission_uncertain'])
        self.assertGreater(lane['next_recovery'],400)

class PhysicalHeadroomTests(RuntimeFixture):
    def test_lane_ceiling_respects_reserved_pdf_burst_above_hard_floors(self):
        from resource_admission import Admission
        from types import SimpleNamespace
        root=Path(self.adapter.roots[0]);Admission(root).configure(dict(reserve_entries_per_document=500,reserve_bytes_per_document=300_000_000))
        free=SimpleNamespace(f_frsize=1,f_bavail=2_000_000_000_000+7_200_000_000,f_favail=249225+12000)
        with patch.object(self.adapter,'resources_snapshot',return_value={k:dict(schedulable_free_lanes=1,gpu_available=0) for k in ('gpsc5','gpsc6','gpsc7','gpsc8')}), \
             patch.object(self.adapter,'jobs',return_value={'retired':dict(state='COMPLETED',memory=dict(timestamp=100,current=123456))}),patch('elastic_runtime.discover',return_value=[]), \
             patch('generation_plan.planning_snapshot',return_value=dict(unmaterialized_documents=0)),patch('elastic_runtime.os.statvfs',return_value=free):
            obs=self.adapter.reconcile(self.s,100)
            self.assertEqual(obs['storage_lane_cap'],1);self.assertEqual(obs['inode_lane_cap'],1)
            self.assertEqual(obs['charged_memory_sum'],0)
            free.f_favail-=1
            self.assertEqual(self.adapter.reconcile(self.s,105)['inode_lane_cap'],0)
