"""Incident regressions for local supervision, accounting and fast observation."""
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from resource_admission import Admission, _atomic
from resource_accounting import envelope_budget
import test_resource_admission as admission_fixtures
from common import write_bytes_secure
from work_units import LeaseHeld


class OptimizationTests(unittest.TestCase):
    def fixture(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        root=Path(temporary.name);fixture=admission_fixtures.AdmissionTests();fixture.root=root
        unit=fixture.unit();controller=Admission(root);controller.admit(unit)
        return controller,unit,unit.documents()[0]

    def test_scheduler_query_can_acquire_admission_from_another_thread(self):
        controller,unit,doc=self.fixture()
        with controller.locked() as state:
            state['active'][doc['document_id']]['claim']=dict(owner='remote:1:123:cluster',role='cpu_processing',token='old')
            _atomic(controller.path,state)
        def liveness(owner):
            acquired=threading.Event()
            def probe():
                with controller.locked():acquired.set()
            thread=threading.Thread(target=probe);thread.start()
            self.assertTrue(acquired.wait(2),'Scheduler query held root authority')
            thread.join();return False
        with patch('work_units.owner_is_alive',side_effect=liveness):
            with controller.claim(unit,doc,'cpu_processing'):pass

    def test_claim_generation_changed_during_liveness_is_not_overwritten(self):
        controller,unit,doc=self.fixture();key=doc['document_id']
        with controller.locked() as state:
            state['active'][key]['claim']=dict(owner='old',role='cpu_processing',token='old')
            _atomic(controller.path,state)
        def liveness(owner):
            if owner=='old':
                with controller.locked() as state:
                    state['active'][key]['claim']=dict(owner='new',role='cpu_processing',token='new')
                    _atomic(controller.path,state)
                return False
            return True
        with patch('work_units.owner_is_alive',side_effect=liveness):
            with self.assertRaises(LeaseHeld):
                with controller.claim(unit,doc,'cpu_processing'):pass
        self.assertEqual(controller.read_state()['active'][key]['claim']['token'],'new')

    def test_claimed_artifact_batch_has_zero_root_transactions(self):
        controller,unit,doc=self.fixture();key=doc['document_id']
        with controller.claim(unit,doc,'cpu_processing'):
            before=controller.path.read_bytes()
            with patch.object(Admission,'locked',side_effect=AssertionError('Artifact took root lock')):
                for number in range(32):
                    write_bytes_secure(unit.scratch/key/f'part-{number}.txt',b'payload')
            self.assertEqual(controller.path.read_bytes(),before)
        from resource_admission import census
        item=controller.read_state()['active'][key]
        self.assertEqual(item['usage'],census([unit.scratch/key]))
        self.assertNotIn('document_envelope',item)

    def test_document_artifacts_progress_while_unrelated_root_transaction_waits(self):
        controller,unit,doc=self.fixture();locked=threading.Event();release=threading.Event()
        with controller.claim(unit,doc,'cpu_processing'):
            def hold():
                with controller.locked():locked.set();release.wait(5)
            thread=threading.Thread(target=hold);thread.start();self.assertTrue(locked.wait(2))
            try:
                write_bytes_secure(unit.scratch/doc['document_id']/'independent.txt',b'payload')
                self.assertFalse(release.is_set())
            finally:
                release.set();thread.join()

    def test_stale_envelope_token_cannot_bypass_accounting(self):
        from resource_admission import _local
        controller,unit,doc=self.fixture();key=doc['document_id']
        with controller.claim(unit,doc,'cpu_processing'):
            token=_local.claims[key];_local.claims[key]='stale'
            try:
                view=controller.read_state()
                from resource_admission import ResourcePaused
                with self.assertRaises(ResourcePaused):
                    envelope_budget(controller,view,('document',unit.unit_id,key),unit.scratch/key/'x',1,1,False)
            finally:_local.claims[key]=token

    def test_fast_collect_uses_only_compact_snapshot(self):
        from elastic_runtime import Slurm
        from elastic_capacity import initial,Config
        from model_services import atomic
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'P0').mkdir();adapter=Slurm(root,root,root/'services',[root/'P0'],'run')
            state=initial('run','dep',Config())
            adapter.reconciliation=dict(valid=True,deployment='dep',reconciled_at=100,root_cpu_supply={},jobs={})
            with patch.object(adapter,'jobs',return_value={}),patch('elastic_runtime.discover',return_value=[]), \
                 patch('resource_admission.Admission.read_state',side_effect=AssertionError('Root ledger read')), \
                 patch('control_state.HistoricalUnitState.refill_snapshot',side_effect=AssertionError('Unit scan')):
                self.assertTrue(adapter.collect(state,105)['valid'])
                dead=dict(state='COMPLETED',memory=dict(timestamp=105),progress=dict(last_productive=104,extracted=1))
                with patch.object(adapter,'jobs',return_value={'dead':dead}):
                    self.assertEqual(adapter.collect(state,105)['productive_lanes'],0)
                self.assertFalse(adapter.collect(state,400)['valid'])

    def test_zero_productivity_blocks_new_cpu_allocations(self):
        from elastic_capacity import Policy,Config
        from test_elastic_capacity import observation,state
        s=state(lanes=12,active=12);policy=Policy(s,Config())
        for now in range(100,900,5):
            obs=observation(now,gpus=24,lanes=12);obs['productive_lanes']=0
            actions=policy.step(obs,now)
            self.assertFalse(any(a['action']=='allocate_cpu' for a in actions))
        seen=False
        for now in range(900,1400,5):
            actions=policy.step(observation(now,gpus=24,lanes=12),now)
            seen |= any(a['action']=='allocate_cpu' for a in actions)
        self.assertTrue(seen)

    def test_created_cpu_owned_tasks_are_not_runnable_backlog(self):
        from elastic_runtime import Slurm
        from elastic_capacity import initial,Config,KINDS
        from types import SimpleNamespace
        controller,unit,doc=self.fixture();key=doc['document_id']
        logical=dict(compacted=False,committed=False,states={key:dict(state='running',stage='inspected',epoch=100)},
            workable=[doc],unpublished_segments=0,models={k:dict(tasks=[],results=[]) for k in KINDS})
        logical['models']['chandra']['tasks']=[dict(key='task',doc=key,created_epoch=1)]
        adapter=Slurm(controller.root,controller.root,controller.root/'services',[controller.root],'run')
        state=initial('run','dep',Config())
        with patch.object(adapter,'resources_snapshot',return_value={k:dict(schedulable_free_lanes=0,gpu_available=0) for k in ('gpsc5','gpsc6','gpsc7','gpsc8')}), \
             patch.object(adapter,'jobs',return_value={}),patch('elastic_runtime.discover',return_value=[]), \
             patch('generation_plan.planning_snapshot',return_value=dict(unmaterialized_documents=0)), \
             patch('work_units.list_units',return_value=[unit]),patch('control_state.HistoricalUnitState') as history:
            history.return_value.refill_snapshot.return_value=logical
            self.assertEqual(adapter.reconcile(state,100)['models']['chandra']['queue'],0)
            logical['states'][key]['stage']='extracted'
            with controller.locked() as ledger:
                ledger['active'][key]['claim']=dict(role='cpu_processing',owner='cpu',token='cpu')
                _atomic(controller.path,ledger)
            self.assertEqual(adapter.reconcile(state,100)['models']['chandra']['queue'],0)
            with controller.locked() as ledger:
                ledger['active'][key].pop('claim');ledger['active'][key]['runnable_epoch']=102;_atomic(controller.path,ledger)
            logical['states'][key]['epoch']=104
            row=adapter.reconcile(state,105)['models']['chandra']
            self.assertEqual(row['queue'],1);self.assertEqual(row['oldest_age'],3)

    def test_independent_processes_share_unit_read_ownership(self):
        import subprocess,sys
        from control_state import unit_read_lock
        with tempfile.TemporaryDirectory() as directory:
            with unit_read_lock(Path(directory)):
                code="from pathlib import Path;from control_state import unit_read_lock;import sys;\nwith unit_read_lock(Path(sys.argv[1])): print('shared')"
                child=subprocess.run([sys.executable,'-B','-c',code,directory],capture_output=True,text=True,timeout=5,
                    env={**os.environ,'PYTHONPATH':str(Path(__file__).parent)})
                self.assertEqual(child.returncode,0,child.stderr)
                self.assertIn('shared',child.stdout)

    def test_dead_writer_envelope_stays_charged_and_recovers_under_new_claim(self):
        import subprocess,sys
        from resource_admission import census
        controller,unit,doc=self.fixture();key=doc['document_id']
        code="""import os,sys
from pathlib import Path
from resource_admission import Admission
from work_units import WorkUnit
from common import write_bytes_secure
root=Path(sys.argv[1]);unit=WorkUnit(root,sys.argv[2]);doc=unit.documents()[0]
with Admission(root).claim(unit,doc,'cpu_processing'):
 write_bytes_secure(unit.scratch/doc['document_id']/'crash.txt',b'payload')
 os._exit(73)
"""
        child=subprocess.run([sys.executable,'-B','-c',code,str(controller.root),unit.unit_id],capture_output=True,text=True,
            timeout=10,env={**os.environ,'PYTHONPATH':str(Path(__file__).parent)})
        self.assertEqual(child.returncode,73,child.stderr)
        item=controller.read_state()['active'][key]
        self.assertEqual(item['usage']['allocated_bytes'],item['reserved_bytes'])
        self.assertTrue(item.get('claim'));self.assertTrue(item.get('document_envelope'))
        with controller.claim(unit,doc,'cpu_processing'):
            write_bytes_secure(unit.scratch/key/'recovered.txt',b'next')
        self.assertEqual(controller.read_state()['active'][key]['usage'],census([unit.scratch/key]))

    def test_lane_heartbeat_reads_local_progress_at_five_seconds(self):
        import elastic_lane as lane
        import signal
        from unittest.mock import Mock
        old={sig:signal.getsignal(sig) for sig in (signal.SIGTERM,signal.SIGINT)}
        child=Mock(pid=123,returncode=0);polls=iter([None,0])
        child.poll.side_effect=lambda:next(polls,0)
        sampler=Mock();sampler.sample.return_value=dict(timestamp=time.time(),current=1_000_000_000,source='cgroup')
        sampler.scope=None
        event=Mock();event.is_set.return_value=False
        try:
            with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,OCR_CONTROLLER=directory,OCR_LANE_ID='P0-L0',OCR_LANE_GENERATION='1',SLURM_JOB_ID='123',S1_ROOT=directory+'/absent-root',MODEL_SERVICES_ROOT=directory+'/services'), \
                 patch.object(lane.subprocess,'Popen',return_value=child),patch.object(lane,'Sampler',return_value=sampler), \
                 patch.object(lane.threading,'Event',return_value=event),patch.object(lane,'atomic') as publish:
                self.assertEqual(lane.main(),0)
                event.wait.assert_called_once_with(5)
                self.assertFalse((Path(directory)/'absent-root/admission.json').exists())
                self.assertIn('progress',publish.call_args_list[0].args[1])
        finally:
            for sig,handler in old.items():signal.signal(sig,handler)

    def test_failed_artifact_sync_is_recovered_before_envelope_reduction(self):
        import resource_accounting as accounting
        from resource_admission import ResourcePaused
        controller,unit,doc=self.fixture();key=doc['document_id']
        original=accounting.sync_dirty_files;calls=[0]
        def uncertain():
            original();calls[0]+=1
            if calls[0]==1:raise ResourcePaused('durability_incomplete')
        with patch.object(accounting,'recover_pending',wraps=accounting.recover_pending) as recover:
            with controller.claim(unit,doc,'cpu_processing'):
                with patch.object(accounting,'sync_dirty_files',side_effect=uncertain):
                    with self.assertRaises(ResourcePaused):
                        write_bytes_secure(unit.scratch/key/'sync.txt',b'payload')
                item=controller.read_state()['active'][key]
                self.assertEqual(item['usage']['allocated_bytes'],item['reserved_bytes'])
            self.assertTrue(recover.called)
        from resource_admission import census
        self.assertEqual(controller.read_state()['active'][key]['usage'],census([unit.scratch/key]))

    def test_large_materialization_upper_bound_restores_document_envelope(self):
        from resource_admission import artifact
        controller,unit,doc=self.fixture();key=doc['document_id']
        with controller.claim(unit,doc,'cpu_processing'):
            write_bytes_secure(unit.scratch/key/'seed.txt',b'create a cached accounting batch')
            path=unit.scratch/key/'source.pdf'
            with artifact(path,512*1024*1024,entries=3):
                write_bytes_secure(path,b'small actual PDF')
            item=controller.read_state()['active'][key]
            self.assertEqual(item['document_envelope'],item['claim']['token'])
            import resource_accounting as accounting
            with patch.object(Admission,'locked',side_effect=AssertionError('Did not return to envelope')),patch.object(accounting,'measure',wraps=accounting.measure) as census:
                write_bytes_secure(unit.scratch/key/'inspection.json',b'{}')
                self.assertEqual(census.call_count,1,'Expanded I/O must invalidate the old cached allowance')

    def test_stale_generation_cannot_delete_new_owner_artifacts(self):
        from resource_admission import _local,cleanup,ResourcePaused
        controller,unit,doc=self.fixture();key=doc['document_id']
        with controller.claim(unit,doc,'cpu_processing'):
            path=unit.scratch/key/'keep.txt';write_bytes_secure(path,b'new owner')
            token=_local.claims[key];_local.claims[key]='stale'
            try:
                with self.assertRaises(ResourcePaused):cleanup(path)
            finally:_local.claims[key]=token
            self.assertEqual(path.read_bytes(),b'new owner')

    def test_missing_retired_plan_does_not_uncharge_stale_scratch_writes(self):
        from resource_admission import ResourcePaused
        controller,unit,doc=self.fixture();key=doc['document_id']
        with controller.locked() as state:
            state['active'].clear();state['units'].clear();_atomic(controller.path,state)
        (unit.folder/'plan.jsonl.gz').unlink()
        with self.assertRaises(ResourcePaused):
            write_bytes_secure(unit.scratch/key/'stale.txt',b'must not appear')
        self.assertFalse((unit.scratch/key/'stale.txt').exists())


if __name__=='__main__':unittest.main()
