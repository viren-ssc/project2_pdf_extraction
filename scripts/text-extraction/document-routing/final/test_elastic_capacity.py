"""Deterministic capacity replay and actual multiprocess ownership tests."""
import copy
import dataclasses
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from elastic_capacity import *


def observation(now, gpus=8, lanes=24, queue=0, age=0):
    g=gpus//4;c=gpus-g
    return dict(valid=True,timestamp=now,deployment='dep',productive_lanes=lanes,lock_wait_p95=.01,
        ready=dict(chandra=['c'+str(i) for i in range(c)],granite=['g'+str(i) for i in range(g)]),
        models={k:dict(queue=queue,oldest_age=age,finals=now*100) for k in KINDS},
        jobs={f'P{i%4}-L{i}':dict(job_id=str(100+i),generation=1,state='RUNNING',inflight=0,
                memory=dict(timestamp=now,state='NORMAL',current=40_000_000_000)) for i in range(lanes)},
        storage=dict(free_bytes=40_000_000_000_000,free_inodes=5_000_000),
        cpu_schedulable=104,schedulable_free_lanes=104,gpu_available=0,cpu_supply=True,work_remaining=True)


def state(config=Config(), lanes=24, active=18):
    s=initial('run','dep',config)
    s['lanes']={f'P{i%4}-L{i}':dict(root=f'/tmp/P{i%4}',generation=1,job_id=str(100+i),
                 status='ACTIVE' if i<active else 'PAUSED',scheduler_state='RUNNING') for i in range(lanes)}
    return s


def contender(path, result):
    try:
        with deployment_lease(path):result.put('acquired')
    except BlockingIOError:result.put('excluded')


class CapacityTests(unittest.TestCase):
    def test_tiers_conservative_interpolation(self):
        for n,value in TIERS:self.assertEqual(interpolate(n),value)
        for n in range(49):
            self.assertLessEqual(interpolate(n,BOOT),interpolate(n))
        self.assertEqual(interpolate(6),17)
        with self.assertRaises(ValueError):Config(max_gpus=49)
        with self.assertRaises(ValueError):Config(workers=32)

    def test_real_24_worker_rates_bound_chandra(self):
        rates=dict(chandra=dict(service_replica=62.3/6,arrival_lane=72.3/24),
                   granite=dict(service_replica=99/2,arrival_lane=101.3/24))
        self.assertEqual(model_limit(dict(chandra=6,granite=2),rates),17)
        self.assertEqual(model_limit(dict(chandra=0,granite=2),rates),0)
        rates['chandra']['arrival_lane']=0
        self.assertIsNone(model_limit(dict(chandra=6,granite=2),rates))

    def test_preemption_immediate_admission_slow_allocation_release(self):
        s=state(lanes=40,active=40);p=Policy(s,Config())
        p.step(observation(100,16,40),100)
        p.step(observation(105,8,40),105)
        self.assertLessEqual(s['active'],18)
        self.assertEqual(s['allocated'],40)
        self.assertEqual(s['draining'],0)
        for now in range(110,601,5):p.step(observation(now,8,40),now)
        self.assertGreater(s['draining'],0)
        self.assertTrue(all(s['lanes'][n]['status']!='ACTIVE' for n in s['lanes'] if s['lanes'][n]['status']=='DRAINING'))

    def test_zero_and_missing_model_capacity(self):
        s=state();p=Policy(s,Config());o=observation(100)
        o['ready']['granite']=[];p.step(o,100)
        self.assertEqual(s['active'],0)
        self.assertEqual(len(s['lanes']),24)

    def test_recovery_requires_dwell_and_bounded_ramp(self):
        s=state(active=0);p=Policy(s,Config())
        for now in range(100,281,5):
            old=s.get('active',0);p.step(observation(now),now)
            self.assertLessEqual(s['active']-old,2)
            if now<280:self.assertEqual(s['active'],0)
        self.assertEqual(s['active'],2)
        for now in range(285,601,5):
            old=s['active'];p.step(observation(now),now)
            self.assertLessEqual(s['active']-old,2)
        self.assertGreater(s['active'],2)

    def test_transient_query_failure_no_loss_or_submission(self):
        s=state();p=Policy(s,Config());p.step(observation(100),100)
        before=s['active'];jobs=copy.deepcopy(s['lanes'])
        self.assertEqual(p.step(dict(valid=False,deployment="dep"),105),[])
        self.assertEqual(s['active'],before)
        self.assertEqual(s['lanes'],jobs)
        p.step(dict(valid=False,deployment="dep"),155)
        self.assertEqual(s['active_target'],0)
        self.assertEqual(s['active'],0)
        self.assertFalse(s['telemetry_valid'])
        self.assertFalse(any(l['status']=='LOST' for l in s['lanes'].values()))
        self.assertFalse(any(l['status']=='ACTIVE' for l in s['lanes'].values()))

    def test_stale_health_fast_pause_no_unbounded_grace(self):
        s=state();p=Policy(s,Config());p.step(observation(100),100)
        p.step(observation(105,0),105)
        self.assertEqual(s['active'],0)

    def test_queue_age_and_sustained_growth(self):
        s=state();p=Policy(s,Config())
        for now in range(100,301,5):p.step(observation(now,queue=now*5),now)
        self.assertEqual(s['active'],1)  # Performance pressure retains recovery supply.
        self.assertTrue(any(e['event']=='model_backlog_throttle' for e in s['events']))
        s=state();p=Policy(s,Config());p.step(observation(100,queue=1,age=1300),100)
        self.assertEqual(s['active'],1)  # Performance pressure retains recovery supply.

    def test_dynamic_mix_does_not_change_healthy_slots(self):
        self.assertEqual(next_gpu(dict(chandra=6,granite=2),dict(chandra=.4,granite=.1)),'chandra')
        self.assertEqual(next_gpu(dict(chandra=6,granite=2),dict(chandra=.1,granite=.4)),'granite')
        desired=dict(chandra=0,granite=0)
        for _ in range(16):desired[next_gpu(desired,dict(chandra=0,granite=0))]+=1
        self.assertEqual(desired,dict(chandra=12,granite=4))

    def test_cpu_loss_requires_proven_terminal_dwell(self):
        s=state();p=Policy(s,Config());o=observation(100)
        o['jobs']['P0-L0']['state']='PREEMPTED';p.step(o,100)
        self.assertNotEqual(s['lanes']['P0-L0']['status'],'LOST')
        o=observation(135);o['jobs']['P0-L0']['state']='PREEMPTED';p.step(o,135)
        self.assertEqual(s['lanes']['P0-L0']['status'],'LOST')
        o=observation(140);del o['jobs']['P1-L1'];p.step(o,140)
        self.assertEqual(s['lanes']['P1-L1']['scheduler_state'],'UNKNOWN')
        self.assertNotEqual(s['lanes']['P1-L1']['status'],'LOST')

    def test_restart_preserves_generations_and_cooldowns(self):
        s=state();p=Policy(s,Config());p.step(observation(100),100)
        encoded=json.dumps(s);a=json.loads(encoded);b=json.loads(encoded)
        self.assertEqual(Policy(a,Config()).step(observation(105),105),Policy(b,Config()).step(observation(105),105))
        self.assertEqual(a,b)

    def test_fairness(self):
        s=state(active=8);p=Policy(s,Config());p.step(observation(100),100)
        counts={root:sum(l['status']=='ACTIVE' and l['root']==root for l in s['lanes'].values()) for root in {l['root'] for l in s['lanes'].values()}}
        self.assertLessEqual(max(counts.values())-min(counts.values()),1)

    def test_predictive_storage_and_inode(self):
        for field,first,last in [('free_bytes',2_700_000_000_000,2_610_000_000_000),('free_inodes',1_200_000,1_000_000)]:
            s=state();p=Policy(s,Config());a=observation(100);a['storage'][field]=first;p.step(a,100)
            b=observation(105);b['storage'][field]=last;p.step(b,105)
            self.assertLess(s['active'],18)
            self.assertTrue(any(e['event'] in ('storage_throttle','inode_throttle') for e in s['events']))


class AuthorityTests(unittest.TestCase):
    def test_split_brain_process_and_thread_exclusion_and_restart(self):
        with tempfile.TemporaryDirectory() as root:
            ctx=mp.get_context('spawn');q=ctx.Queue()
            with deployment_lease(root):
                with self.assertRaises(BlockingIOError):
                    with deployment_lease(root):pass
                p=ctx.Process(target=contender,args=(root,q));p.start();p.join(10)
                self.assertEqual(p.exitcode,0);self.assertEqual(q.get(timeout=2),'excluded')
            p=ctx.Process(target=contender,args=(root,q));p.start();p.join(10)
            self.assertEqual(p.exitcode,0);self.assertEqual(q.get(timeout=2),'acquired')

    def test_admission_generation_fencing_stale_controller_and_safe_drain(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'state.json';s=state(active=1);s['observed_at']=100;atomic(path,s)
            ledger=dict(elastic_controller=dict(path=str(path),run_id='run',deployment='dep',root='/tmp/P0'))
            with patch.dict(os.environ,OCR_LANE_ID='P0-L0',OCR_LANE_GENERATION='1',SLURM_JOB_ID='100'):
                self.assertEqual(admission(ledger,100),'active')
                self.assertEqual(admission(ledger,121),'controller_stale')
                with patch.dict(os.environ,OCR_LANE_GENERATION='2'):self.assertEqual(admission(ledger,100),'generation_mismatch')
                s['lanes']['P0-L0']['status']='DRAINING';atomic(path,s)
                self.assertEqual(admission(ledger,100),'draining')
            self.assertEqual(admission({},100),'fixed')

    def test_simulated_transitions(self):
        s=state(lanes=40,active=18);p=Policy(s,Config());trace=[];now=100
        for count in (8,16,12,4,0,8,24):
            for offset in range(0,420,5):
                t=now+offset;old=s.get('active',18);p.step(observation(t,count,40),t)
                self.assertLessEqual(s['active']-old,2)
                self.assertLessEqual(s['active'],interpolate(count))
                if count==0:self.assertEqual(s['active'],0)
            trace.append(dict(gpus=count,active=s['active'],allocated=s['allocated'],draining=s['draining']))
            now+=420
        self.assertEqual(len(trace),7)



class ScalingActionTests(unittest.TestCase):
    def test_sustained_backlog_requests_more_pressured_gpu_without_restarting_old(self):
        config=Config(max_gpus=16,max_lanes=40);s=state(config);p=Policy(s,config);actions=[]
        for now in range(100,501,5):
            o=observation(now,queue=now*2);o['models']['granite']['queue']=0;o['gpu_available']=4
            actions+=p.step(o,now)
        self.assertTrue(any(a['action']=='desired_gpu' for a in actions))
        self.assertGreater(s['desired_gpu']['chandra'],6)
        self.assertLessEqual(sum(s['desired_gpu'].values()),16)
        self.assertEqual({l['generation'] for l in s['lanes'].values()},{1})

    def test_missing_consumers_closes_admission(self):
        s=state();p=Policy(s,Config());o=observation(100);o['clients_safe']=False
        p.step(o,100);self.assertEqual(s['active'],0)

class TelemetryWarmupTests(unittest.TestCase):
    def test_idle_time_is_not_observed_service_capacity(self):
        s=state(active=0);p=Policy(s,Config())
        for now in range(100,301,5):p.step(observation(now),now)
        self.assertFalse(any(r.get('service_seconds',0)>=60 for r in s['rates'].values()))
        for now in range(305,331,5):
            o=observation(now,queue=10);o['models']['chandra']['finals_per_min']=1;o['models']['granite']['finals_per_min']=1
            p.step(o,now)
        self.assertLess(s['rates']['chandra'].get('service_seconds',0),60)
        self.assertGreater(s['active_target'],0)

class OpportunisticDemandTests(unittest.TestCase):
    def test_idle_gpu_headroom_and_source_supply_are_not_a_fleet_target(self):
        s=state(active=2);p=Policy(s,Config());actions=[]
        for now in range(100,901,5):
            o=observation(now);o['gpu_available']=40;actions+=p.step(o,now)
        self.assertFalse(any(a['action']=='desired_gpu' for a in actions))
        self.assertEqual(s['desired_gpu'],dict(chandra=6,granite=2))

class SparseTelemetryTests(unittest.TestCase):
    def test_sparse_queue_is_normalized_by_bootstrap_not_idle_final_rate(self):
        s=state(active=0);p=Policy(s,Config())
        for now in range(100,401,5):
            o=observation(now,queue=min(4,(now-100)//60));o['models']['granite']['queue']=1
            for k in KINDS:o['models'][k]['finals_per_min']=1
            p.step(o,now)
        self.assertIsNotNone(s['healthy_since'])
        self.assertEqual(s['rates']['chandra'].get('service_seconds',0),0)
        self.assertGreater(s['active_target'],0)

class SerialDocumentTailTests(unittest.TestCase):
    def test_single_pdf_tail_does_not_recalibrate_idle_replicas_or_request_more(self):
        s=state(active=0);p=Policy(s,Config());actions=[]
        for now in range(100,901,5):
            o=observation(now,queue=100,age=700);o['gpu_available']=8
            for k in KINDS:o['models'][k].update(parallel_documents=1,busy_replicas=1,finals_per_min=1)
            actions+=p.step(o,now)
        self.assertFalse(any(a['action']=='desired_gpu' for a in actions))
        self.assertEqual(s['rates']['chandra'].get('service_seconds',0),0)
        self.assertEqual(s['rates']['granite'].get('service_seconds',0),0)



class IdleRetirementTests(unittest.TestCase):
    def test_idle_retirement_keeps_base_fleet_and_retires_only_surplus_slots(self):
        s=state(active=0);s['desired_gpu']=dict(chandra=8,granite=2);p=Policy(s,Config());actions=[]
        for now in range(100,1201,5):
            o=observation(now);o['work_remaining']=False;actions+=p.step(o,now)
        retired=[a for a in actions if a['action']=='retire_gpu']
        self.assertEqual({(r['kind'],r['replica']) for r in retired},{('chandra',6),('chandra',7)})
        self.assertEqual(s['desired_gpu'],dict(chandra=6,granite=2))

class AsymmetricPreemptionTests(unittest.TestCase):
    def test_bootstrap_tracks_model_mix_when_most_granite_replicas_disappear(self):
        s=state(lanes=40,active=34);p=Policy(s,Config());p.step(observation(100,16,40),100)
        o=observation(105,16,40);o['ready']['granite']=o['ready']['granite'][:1]
        p.step(o,105)
        self.assertLessEqual(s['active'],9)
        self.assertLessEqual(s['desired_allocated'],14)
        self.assertEqual(s['allocated'],40)
        self.assertEqual(s['draining'],0)

class AdoptedBaselineTests(unittest.TestCase):
    def test_idle_retirement_preserves_adopted_eight_chandra_baseline(self):
        s=state(active=0);s['desired_gpu']=dict(chandra=10,granite=3);s['retained_gpu']=dict(chandra=8,granite=2)
        p=Policy(s,Config());actions=[]
        for now in range(100,2001,5):
            o=observation(now);o['work_remaining']=False;actions+=p.step(o,now)
        self.assertEqual(s['desired_gpu'],dict(chandra=8,granite=2))
        self.assertFalse(any(a['action']=='retire_gpu' and a['kind']=='chandra' and a['replica']<8 for a in actions))



class SlowActionCooldownTests(unittest.TestCase):
    def test_empty_checks_do_not_postpone_first_healthy_allocation(self):
        s=state(lanes=0,active=0);p=Policy(s,Config());first=None
        for now in range(100,301,5):
            o=observation(now,lanes=0);o['clients_safe']=now>=110
            actions=p.step(o,now)
            if any(a['action']=='allocate_cpu' for a in actions):
                first=now;break
        self.assertEqual(first,290)
        self.assertEqual(s['last_slow'],290)

if __name__=='__main__':unittest.main()
