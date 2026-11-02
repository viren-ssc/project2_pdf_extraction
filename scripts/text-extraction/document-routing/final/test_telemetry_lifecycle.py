"""Application readiness, local staleness and bounded fleet escalation replays."""
import copy,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock
from elastic_capacity import Config,Policy,admission
from memory_guard import Config as MemoryConfig,Policy as MemoryPolicy,HARD
from telemetry_lifecycle import update
from model_services import atomic
from test_elastic_capacity import state,observation
from test_elastic_runtime import RuntimeFixture


class TelemetryLifecycleTests(unittest.TestCase):
    def setup_policy(self,total=7,active=5):
        c=Config();s=state(c,lanes=total,active=active)
        s.update(healthy_since=-1000,ready_since=-1000,ready=observation(100)['ready'])
        for i,l in enumerate(s['lanes'].values()):
            if i<active:l['first_running_at']=-1000
        return c,s,Policy(s,c)

    def obs(self,now,total=7,ready=5):
        o=observation(now,lanes=total);o['productive_lanes']=ready
        for k in o['models']:o['models'][k]['finals']=0
        for i,j in enumerate(o['jobs'].values()):
            j.update(heartbeat_identity_valid=i<ready,node='node-'+str(i),inflight=1 if i<ready else 0)
            if i<ready:j['progress']=dict(last_productive=now,oldest_claim=now)
            else:j.update(memory={},progress={})
        return o

    def stale(self,o,indices):
        for i,j in enumerate(o['jobs'].values()):
            if i in indices:j.update(memory={},heartbeat_identity_valid=False,node=None)
        return o

    def test_five_healthy_plus_two_running_without_heartbeat_keep_admitting(self):
        c,s,p=self.setup_policy();p.step(self.obs(100),100)
        self.assertEqual(s['active'],5);self.assertEqual(s['effective_supply'],5)
        self.assertEqual(s['healthy_since'],-1000);self.assertFalse(s['fleet_memory']['systemic'])
        self.assertEqual(s['lane_state_counts']['STARTING_UNREADY'],2)
        self.assertEqual(s['fleet_memory']['established_lanes'],5)
        self.assertEqual(s['fleet_memory']['telemetry_stale_lanes'],0)
        for l in list(s['lanes'].values())[5:]:self.assertEqual(l['status'],'STARTING_UNREADY')
        p.step(self.obs(135,ready=7),135)
        self.assertEqual(s['active'],7);self.assertEqual(s['lane_state_counts']['HEALTHY'],7)

    def test_ten_healthy_plus_six_starting_are_not_monitoring_loss(self):
        c,s,p=self.setup_policy(16,10);p.step(self.obs(100,16,10),100)
        self.assertEqual(s['active'],10);self.assertEqual(s['effective_supply'],10)
        self.assertEqual(s['fleet_memory']['established_lanes'],10)
        self.assertEqual(s['fleet_memory']['starting_unready_lanes'],6)
        self.assertEqual(s['fleet_memory']['persistent_stale_fraction'],0)
        self.assertFalse(s['fleet_memory']['systemic'])

    def test_brief_established_gap_is_local_and_no_global_dwell_penalty(self):
        c,s,p=self.setup_policy(5,5);p.step(self.obs(100,5,5),100)
        p.step(self.stale(self.obs(115,5,5),{0}),115)
        self.assertEqual(s['active'],4);self.assertEqual(s['healthy_since'],-1000)
        self.assertEqual(next(iter(s['lanes'].values()))['status'],'TELEMETRY_STALE')
        self.assertFalse(s['fleet_memory']['systemic'])
        p.step(self.obs(135,5,5),135)
        self.assertEqual(s['active'],5);self.assertEqual(s['healthy_since'],-1000)

    def test_persistent_single_loss_drains_only_affected_lane(self):
        c,s,p=self.setup_policy(5,5);p.step(self.obs(100,5,5),100)
        p.step(self.stale(self.obs(115,5,5),{0}),115)
        actions=p.step(self.stale(self.obs(300,5,5),{0}),300)
        self.assertFalse(s['fleet_memory']['systemic']);self.assertEqual(s['active'],4)
        self.assertEqual(s['healthy_since'],-1000)
        self.assertTrue(any(a['action']=='drain' for a in actions))
        self.assertEqual(next(iter(s['lanes'].values()))['status'],'DRAINING')

    def test_widespread_established_loss_requires_persistence_then_protects_fleet(self):
        c,s,p=self.setup_policy(5,5);p.step(self.obs(100,5,5),100)
        p.step(self.stale(self.obs(115,5,5),{0,1,2}),115)
        self.assertFalse(s['fleet_memory']['systemic']);self.assertEqual(s['active'],2)
        p.step(self.stale(self.obs(160,5,5),{0,1,2}),160)
        self.assertTrue(s['fleet_memory']['systemic']);self.assertIsNone(s['healthy_since'])
        self.assertIn('widespread_persistent_established_telemetry_loss',s['fleet_memory']['reasons'])

    def test_startup_timeout_never_admits_and_does_not_stop_peers(self):
        c,s,p=self.setup_policy();p.step(self.obs(100),100)
        p.step(self.obs(100+c.startup_telemetry_grace),100+c.startup_telemetry_grace)
        self.assertEqual(s['active'],5);self.assertFalse(s['fleet_memory']['systemic'])
        self.assertEqual(s['lane_state_counts']['STARTUP_FAILED'],2)
        for l in list(s['lanes'].values())[5:]:
            self.assertTrue(l['startup_retirement_due']);self.assertFalse(l.get('admission_ever_granted',False))

    def test_identity_mismatch_cannot_establish_readiness(self):
        c,s,p=self.setup_policy(6,5);o=self.obs(100,6,6);last=list(o['jobs'].values())[-1];last['heartbeat_identity_valid']=False
        p.step(o,100);self.assertEqual(s['active'],5)
        l=list(s['lanes'].values())[-1];self.assertEqual(l['telemetry_state'],'STARTING_UNREADY');self.assertNotIn('memory_ready_at',l)
        self.assertFalse(s['fleet_memory']['systemic'])

    def test_new_generation_does_not_inherit_old_telemetry_readiness(self):
        c,s,p=self.setup_policy(1,1);p.step(self.obs(100,1,1),100)
        l=next(iter(s['lanes'].values()));l['generation']=2;l['job_id']='replacement';o=self.obs(115,1,0);j=next(iter(o['jobs'].values()));j.update(job_id='replacement',generation=2)
        p.step(o,115);self.assertEqual(l['telemetry_state'],'STARTING_UNREADY');self.assertNotIn('memory_ready_at',l);self.assertEqual(s['active'],0)

    def test_first_valid_warning_is_memory_throttled(self):
        c,s,p=self.setup_policy(6,5);o=self.obs(100,6,6);last=list(o['jobs'].values())[-1];last['memory'].update(current=90_000_000_000,state='MEMORY_WARNING')
        p.step(o,100);self.assertEqual(s['active'],5)
        self.assertEqual(list(s['lanes'].values())[-1]['telemetry_state'],'MEMORY_THROTTLED');self.assertFalse(s['fleet_memory']['systemic'])

    def test_first_valid_hard_and_emergency_remain_strong(self):
        for current,expected in [(109_000_000_000,'MEMORY_HARD_STOP'),(132_000_000_000,'MEMORY_EMERGENCY')]:
            c,s,p=self.setup_policy(6,5);o=self.obs(100,6,6);last=list(o['jobs'].values())[-1];last['memory'].update(current=current,state='MEMORY_HARD_STOP');p.step(o,100)
            self.assertEqual(list(s['lanes'].values())[-1]['telemetry_state'],expected);self.assertTrue(s['fleet_memory']['systemic'])
            self.assertEqual(MemoryPolicy().update(dict(timestamp=100,current=current,node_available=100_000_000_000),100),HARD)

    def test_normal_one_three_five_seven_nine_ramp_with_heartbeat_delays(self):
        c,s,p=self.setup_policy(1,1);p.step(self.obs(100,1,1),100);now=100
        for previous in (1,3,5,7):
            for i in range(previous,previous+2):s['lanes'][f'P{i%4}-L{i}']=dict(root=f'/tmp/P{i%4}',generation=1,job_id=str(100+i),status='PAUSED',scheduler_state='RUNNING')
            now+=35;p.step(self.obs(now,previous+2,previous),now)
            self.assertEqual(s['active'],previous);self.assertEqual(s['healthy_since'],-1000);self.assertFalse(s['fleet_memory']['systemic'])
            now+=35;p.step(self.obs(now,previous+2,previous+2),now)
            self.assertEqual(s['active'],previous+2)

    def test_freshness_and_stale_grace_boundaries(self):
        c=Config();l=dict(generation=1,job_id='j',scheduler_state='RUNNING',status='ACTIVE',memory=dict(timestamp=100,current=40_000_000_000,state='NORMAL'))
        self.assertEqual(update(l,100,c,MemoryConfig()),'HEALTHY')
        self.assertEqual(update(l,110,c,MemoryConfig()),'HEALTHY')
        self.assertEqual(update(l,110.01,c,MemoryConfig()),'TELEMETRY_STALE')
        l['memory']['timestamp']=111;self.assertEqual(update(l,111,c,MemoryConfig()),'HEALTHY')
        self.assertNotIn('telemetry_stale_since',l)

    def test_first_heartbeat_grace_exact_boundary(self):
        c=Config();l=dict(generation=1,job_id='j',scheduler_state='RUNNING',status='PAUSED',memory={})
        self.assertEqual(update(l,100,c,MemoryConfig()),'STARTING_UNREADY')
        self.assertEqual(update(l,100+c.startup_telemetry_grace-.001,c,MemoryConfig()),'STARTING_UNREADY')
        self.assertEqual(update(l,100+c.startup_telemetry_grace,c,MemoryConfig()),'STARTUP_FAILED')

    def test_starting_lanes_excluded_from_stale_denominator(self):
        c,s,p=self.setup_policy(12,5);p.step(self.obs(100,12,5),100)
        p.step(self.stale(self.obs(115,12,5),{0}),115)
        self.assertEqual(s['fleet_memory']['established_lanes'],5);self.assertEqual(s['fleet_memory']['starting_unready_lanes'],7)
        self.assertFalse(s['fleet_memory']['systemic'])

    def test_restart_preserves_established_state(self):
        c,s,p=self.setup_policy(5,5);p.step(self.obs(100,5,5),100);saved=json.loads(json.dumps(s));p=Policy(saved,c)
        p.step(self.stale(self.obs(115,5,5),{0}),115)
        self.assertEqual(next(iter(saved['lanes'].values()))['telemetry_state'],'TELEMETRY_STALE');self.assertEqual(saved['healthy_since'],-1000)

    def test_never_ready_lane_is_fail_closed_in_admission_authority(self):
        c,s,p=self.setup_policy();p.step(self.obs(100),100);name=list(s['lanes'])[-1];l=s['lanes'][name]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'state.json';atomic(path,s);ledger=dict(elastic_controller=dict(path=str(path),run_id='run',deployment='dep',root=l['root']))
            with patch.dict(os.environ,OCR_LANE_ID=name,OCR_LANE_GENERATION='1',SLURM_JOB_ID=l['job_id']):self.assertEqual(admission(ledger,100),'paused')

    def test_correlated_persistent_node_loss_can_escalate(self):
        c,s,p=self.setup_policy(10,10);o=self.obs(100,10,10)
        for j in list(o['jobs'].values())[:2]:j['node']='shared-node'
        p.step(o,100)
        for now in (115,160):p.step(self.stale(self.obs(now,10,10),{0,1}),now)
        self.assertIn('correlated_persistent_node_telemetry_loss',s['fleet_memory']['reasons'])


class TelemetryRuntimeTests(RuntimeFixture):
    def lane(self):
        l=dict(root=str(self.root/'P0'),generation=1,job_id='100',cluster='gpsc5',submission_name='owned',scheduler_state='RUNNING',status='PAUSED')
        self.s['lanes']['P0-L0']=l;return l

    def commands(self,argv):
        return Mock(stdout='100|'+os.environ.get('USER','vib000')+'|owned|RUNNING\n')

    def test_job_and_generation_mismatch_rejected_in_runtime_cache(self):
        self.lane();p=self.root/'lanes/P0-L0.json'
        for job,generation in [('other',1),('100',2)]:
            atomic(p,dict(job_id=job,generation=generation,memory=dict(timestamp=100,current=40_000_000_000,state='NORMAL')))
            with patch('elastic_runtime.command',side_effect=self.commands),patch('elastic_runtime.time.time',return_value=100):r=self.adapter.jobs(self.s)['P0-L0']
            self.assertFalse(r['heartbeat_identity_valid']);self.assertEqual(r['memory'],{})

    def test_corrupt_single_heartbeat_is_local_unready(self):
        self.lane();p=self.root/'lanes/P0-L0.json';p.parent.mkdir();p.write_text('{broken')
        with patch('elastic_runtime.command',side_effect=self.commands),patch('elastic_runtime.time.time',return_value=100):r=self.adapter.jobs(self.s)['P0-L0']
        self.assertFalse(r['heartbeat_identity_valid']);self.assertEqual(r['memory'],{})

    def test_failed_startup_retirement_checks_owner_and_never_admitted(self):
        l=self.lane();l.update(startup_retirement_due=True,telemetry_state='STARTUP_FAILED')
        with patch('elastic_runtime.command',side_effect=self.commands) as run:self.adapter.retire_failed_startups(self.s,self.persist)
        self.assertTrue(any(call.args[0][0]=='scancel' for call in run.call_args_list));self.assertEqual(l['status'],'DRAINING')

    def test_retirement_never_cancels_previously_admitted_lane(self):
        l=self.lane();l.update(startup_retirement_due=True,admission_ever_granted=True)
        with patch('elastic_runtime.command') as run:self.adapter.retire_failed_startups(self.s,self.persist)
        run.assert_not_called()

if __name__=='__main__':unittest.main()
