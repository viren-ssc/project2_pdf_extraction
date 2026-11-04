"""Recorded commissioning replay and deterministic estimator/liveness regressions."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from elastic_capacity import Config,Policy,KINDS,model_limit
from test_elastic_capacity import state,observation
from capacity_observations import record,snapshot

FIXTURE=json.loads((Path(__file__).parent/'testdata/round1-failed-run.json').read_text())

def counters(now,created=0,finals=0,lanes=12,at=None):
    o=observation(now,lanes=lanes,queue=100)
    for k in KINDS:
        o['models'][k].update(created=created,finals=finals,observed_at=now if at is None else at,
            source_generation='root-generation-1',busy_replicas=len(o['ready'][k]))
    for j in o['jobs'].values():j.update(inflight=1,progress=dict(last_productive=now))
    return o

class EstimatorTests(unittest.TestCase):
    def window(self,active=12):
        s=state(lanes=12,active=active);p=Policy(s,Config())
        for t in range(0,181,5):
            o=counters(t,90 if t==180 else 0,90 if t==180 else 0,at=180 if t==180 else 0)
            p.step(o,t)
        return s,p

    def test_slow_180_snapshot_fast_5_tick(self):
        s,p=self.window()
        for k in KINDS:
            r=s['rates'][k]
            self.assertAlmostEqual(r['arrivals_min']/60,.5)
            self.assertEqual(r['demand']['window_seconds'],180)
            self.assertEqual(r['demand']['created_count'],90)
            self.assertEqual(r['demand']['productive_lane_seconds'],12*180)
            self.assertAlmostEqual(r['arrival_lane'],2.5)
            self.assertEqual(r['demand']['status'],'VALID')
            self.assertEqual(r['service']['window_start'],r['demand']['window_start'])
            self.assertEqual(r['service']['window_end'],r['demand']['window_end'])

    def test_shrinking_active_does_not_triple_demand(self):
        full,_=self.window(12);shrunk,_=self.window(4)
        for k in KINDS:self.assertEqual(full['rates'][k]['arrival_lane'],shrunk['rates'][k]['arrival_lane'])

    def test_reused_snapshot_is_not_new_evidence(self):
        s,p=self.window();before=copy.deepcopy(s['rates'])
        p.step(counters(185,90,90,at=180),185)
        self.assertEqual(s['rates']['granite']['demand']['sample_count'],before['granite']['demand']['sample_count'])
        self.assertEqual(s['rates']['granite']['demand']['age'],5)

    def test_generation_reset_is_invalid(self):
        s,p=self.window();o=counters(185,0,0)
        for k in KINDS:o['models'][k]['source_generation']='new-root'
        p.step(o,185)
        self.assertEqual(s['rates']['granite']['demand']['status'],'INVALID')
        self.assertGreater(s['active_target'],0)

    def test_stale_values_retained_only_as_diagnostics(self):
        s,p=self.window();value=s['rates']['granite']['arrival_lane']
        for t in range(185,901,5):p.step(counters(t,90,90,at=180),t)
        self.assertEqual(s['rates']['granite']['demand']['status'],'STALE')
        self.assertEqual(s['rates']['granite']['arrival_lane'],value)
        self.assertGreaterEqual(s['active_target'],1)

    def test_zero_exposure_does_not_preserve_authoritative_demand(self):
        s=state(lanes=0,active=0);p=Policy(s,Config())
        p.step(counters(0,lanes=0),0);p.step(counters(180,90,90,lanes=0),180)
        self.assertNotEqual(s['rates']['granite']['demand']['status'],'VALID')
        self.assertGreaterEqual(s['active_target'],1)

    def test_one_completion_is_not_confident_capacity(self):
        s=state(lanes=12);p=Policy(s,Config())
        for t in range(0,181,5):p.step(counters(t,int(t==180),int(t==180),at=180 if t==180 else 0),t)
        self.assertEqual(s['rates']['granite']['service']['status'],'WARMING')

    def test_idle_service_unknown_not_measured_zero(self):
        s,p=self.window();old=s['rates']['granite']['service_replica']
        o=counters(360,90,90)
        for k in KINDS:o['models'][k].update(queue=0,busy_replicas=0)
        p.step(o,360)
        self.assertEqual(s['rates']['granite']['service_replica'],old)
        self.assertNotEqual(s['rates']['granite']['service']['status'],'VALID')

    def test_monotonic_finals_survive_delay_cleanup_restart(self):
        with tempfile.TemporaryDirectory() as root:
            rows={k:dict(tasks=[dict(key='task')],results=[dict(key='task',final=True,finished_epoch=1,attempt=1)]) for k in KINDS}
            record(root,'g0001-u00000',rows)
            generation,first=snapshot(root)
            # Delay exceeds old 120s retention. No journal/event TTL is used.
            generation2,late=snapshot(root)
            self.assertEqual(generation,generation2);self.assertEqual(first,late)
            self.assertEqual(late['granite']['finals'],1)
            record(root,'g0001-u00000',rows)
            self.assertEqual(snapshot(root)[1],first)

    def test_late_final_remains_in_service_measurement(self):
        s=state(lanes=12);p=Policy(s,Config())
        for t in range(0,181,5):
            o=counters(t,1 if t==180 else 0,1 if t==180 else 0,at=180 if t==180 else 0)
            p.step(o,t)
        self.assertEqual(s['rates']['granite']['service']['final_count'],1)
        self.assertGreater(s['rates']['granite']['service_replica'],0)
        self.assertEqual(s['rates']['granite']['service']['window_seconds'],180)

    def test_counter_read_jitter_requires_bounded_overlap(self):
        s,p=self.window();o=counters(360,180,180)
        for k in KINDS:o['models'][k]['observation_span_seconds']=30
        p.step(o,360)
        self.assertEqual(s['rates']['granite']['demand']['status'],'INVALID')
        self.assertGreaterEqual(s['active_target'],1)

    def test_legacy_restart_estimates_are_not_trusted(self):
        s=state();s['capacity_estimator_version']=3;s['rates']=copy.deepcopy(FIXTURE['rates'])
        p=Policy(s,Config());p.step(observation(100),100)
        self.assertEqual(s['rates']['granite']['demand']['status'],'INVALID')
        self.assertEqual(s['capacity_estimator_version'],4)
        self.assertGreaterEqual(s['active_target'],1)

    def test_final_totals_survive_real_authoritative_compaction(self):
        from test_unit_compaction import sealed
        from unit_compaction import compact_unit
        from work_units import read_jsonl,append_jsonl
        from test_unit_compaction import fixtures
        from unittest.mock import patch
        original=fixtures.CommitAndPublishTests.prepare
        def prepare(case,root,count):
            unit,ids=original(case,root,count)
            for k in KINDS:
                append_jsonl(unit.folder/'models'/f'{k}.tasks.jsonl',[dict(key='task',doc=ids[0],created_epoch=1)])
                append_jsonl(unit.folder/'models'/f'{k}.results.jsonl',[dict(key='task',doc=ids[0],final=True,status='success',finished_epoch=2,attempt=1)])
            return unit,ids
        with tempfile.TemporaryDirectory() as root,patch.object(fixtures.CommitAndPublishTests,'prepare',prepare):
            unit,ids=sealed(Path(root),count=1)
            expected={k:len({(r['key'],r.get('finished_epoch'),r.get('attempt')) for r in read_jsonl(unit.folder/'models'/f'{k}.results.jsonl') if r.get('final') is True}) for k in KINDS}
            compact_unit(Path(root),unit.unit_id)
            counts=snapshot(root)[1]
            for k in KINDS:
                self.assertEqual(expected[k],1)
                self.assertEqual(counts[k]['finals'],expected[k])
                self.assertEqual(counts[k]['created'],1)

class LivenessTests(unittest.TestCase):
    def inject(self,s,now):
        s['rates']=copy.deepcopy(FIXTURE['rates'])
        for k in KINDS:
            for name,field in [('demand','arrival_lane'),('service','service_replica')]:
                s['rates'][k][name]=dict(value=s['rates'][k][field],status='VALID',last_qualified_at=now,
                    observed_at=now,window_start=now-180,window_end=now,window_seconds=180,
                    sample_count=36,qualifying_work_count=100,source_generation='recorded')

    def test_exact_granite_0989_floor_and_allocation(self):
        s=state(lanes=12,active=12);p=Policy(s,Config());self.inject(s,100)
        p.step(observation(100,lanes=12),100)
        d=s['capacity_decision']
        self.assertAlmostEqual(d['raw_capacity']['granite'],.9890071109552073)
        self.assertEqual(d['integer_capacity']['granite'],0)
        self.assertEqual(d['candidate_performance_target'],0)
        self.assertEqual(d['performance_target'],1)
        self.assertEqual(d['liveness_floor'],1)
        self.assertEqual(s['active_target'],1);self.assertGreaterEqual(s['desired_allocated'],1)
        self.assertGreaterEqual(s['active'],1)
        self.assertIsNone(s['zero_target_reason'])

    def test_corrupted_nonfinite_estimator_cannot_deadlock(self):
        s=state(lanes=12);p=Policy(s,Config());self.inject(s,100)
        for k in KINDS:s['rates'][k]['demand']['value']=float('inf')
        p.step(observation(100,lanes=12),100)
        self.assertGreaterEqual(s['active_target'],1)
        self.assertEqual(s['rates']['granite']['demand']['status'],'INVALID')

    def test_recorded_timeline_old_zero_new_live(self):
        self.assertEqual(model_limit(dict(chandra=6,granite=2),FIXTURE['rates']),0)
        self.assertEqual(FIXTURE['stop']['active_target'],0)
        self.assertEqual(FIXTURE['stop']['desired_allocated'],0)
        self.assertTrue(any(r['draining'] for r in FIXTURE['timeline']))
        s=state(lanes=17,active=9);p=Policy(s,Config())
        self.inject(s,FIXTURE['timeline'][0]['timestamp'])
        for row in FIXTURE['timeline']:
            t=row['timestamp'];o=observation(t,lanes=17)
            o.update(models=row['models'],storage=row['storage'],productive_lanes=row['healthy_productive_lanes'] or 0)
            p.step(o,t)
            self.assertGreaterEqual(s['active_target'],1)
            self.assertGreaterEqual(s['desired_allocated'],1)
        self.assertFalse(any(l['status']=='DRAINING' for l in s['lanes'].values()))

    def test_bad_measurement_replaced_automatically(self):
        s=state(lanes=12,active=12);p=Policy(s,Config());self.inject(s,0)
        for t in range(0,1081,5):
            p.step(counters(t,600*(t//180),600*(t//180),at=180*(t//180)),t)
            self.assertGreaterEqual(s['active_target'],1)
        self.assertGreater(s['active_target'],1)
        self.assertEqual(s['rates']['granite']['demand']['status'],'VALID')

    def test_true_safety_zero_reasons(self):
        cases=[('operator_shutdown',lambda o:o.update(shutdown_requested=True)),
          ('integrity_unsafe',lambda o:o.update(authority_uncertain=True)),
          ('integrity_unsafe',lambda o:o.update(clients_safe=False)),
          ('no_required_model_service',lambda o:o['ready'].update(granite=[])),
          ('storage_hard_floor',lambda o:o['storage'].update(free_bytes=1)),
          ('inode_hard_floor',lambda o:o['storage'].update(free_inodes=1)),
          ('scheduler_capacity',lambda o:o.update(cpu_schedulable=0)),
          ('systemic_control_failure',lambda o:o.update(systemic_control_failure=True)),
          ('hard_memory',lambda o:[j['memory'].update(state='MEMORY_HARD_STOP',current=120_000_000_000) for j in o['jobs'].values()])]
        for reason,mutate in cases:
            with self.subTest(reason=reason):
                s=state(lanes=12);p=Policy(s,Config());o=observation(100,lanes=12);mutate(o);p.step(o,100)
                self.assertEqual(s['active_target'],0);self.assertEqual(s['zero_target_reason'],reason)

    def test_empty_queue_with_unfinished_work_keeps_supply(self):
        s=state(lanes=12,active=0);p=Policy(s,Config());self.inject(s,100)
        for t in range(100,701,5):p.step(observation(t,lanes=12,queue=0),t)
        self.assertGreaterEqual(s['active_target'],1)

    def test_several_simulated_hours_with_jitter_and_measurement_faults(self):
        s=state(lanes=12,active=0);p=Policy(s,Config());created=finals=0;at=0
        for t in range(0,14401,5):
            if t%185==0:created+=90;finals+=90;at=t
            o=counters(t,created,finals,at=at)
            if 1200<=t<1800:
                for k in KINDS:o['models'][k]['queue']=400
            if 2000<=t<2500:
                for j in list(o['jobs'].values())[:2]:j['memory'].update(state='MEMORY_WARNING',current=90_000_000_000)
            if t==3000:self.inject(s,t)
            if 4000<=t<4600:
                for k in KINDS:o['models'][k]['observed_at']=at-1000
            if 6000<=t<6100:o['ready']['granite']=[]
            p.step(o,t)
            if o['ready']['granite']:self.assertGreaterEqual(s['active_target'],1)
        self.assertGreater(s['active_target'],1)

    def test_backlog_with_no_allocations_can_allocate_probe(self):
        s=state(lanes=0,active=0);p=Policy(s,Config())
        o=observation(100,lanes=0,queue=10000,age=1300)
        actions=[]
        for t in range(100,191,5):
            o['timestamp']=t;actions+=p.step(o,t)
        self.assertGreaterEqual(s['active_target'],1)
        self.assertTrue(any(a['action']=='allocate_cpu' for a in actions))

    def test_closed_loop_four_hours_model_delay_and_recovery(self):
        s=state(lanes=12,active=0);p=Policy(s,Config())
        claims={};last={};delayed=[];queue={k:0 for k in KINDS}
        created={k:0 for k in KINDS};finals={k:0 for k in KINDS};completed=0
        snapshot_rows=None;at=0;seen=[];maxqueue=0
        for t in range(0,14401,5):
            for name,l in s['lanes'].items():
                if l['status']=='ACTIVE' and name not in claims:claims[name]=t+30
            for name,end in list(claims.items()):
                if end<=t:
                    claims.pop(name);last[name]=t;completed+=1
                    delayed.append((t+40,dict(chandra=3,granite=4)))
            for when,tasks in list(delayed):
                if when<=t:
                    for k,n in tasks.items():created[k]+=n;queue[k]+=n
                    delayed.remove((when,tasks))
            service_slow=1200<=t<2400
            for k in KINDS:
                supply=1 if service_slow else 20
                done=min(queue[k],supply);queue[k]-=done;finals[k]+=done
            maxqueue=max(maxqueue,max(queue.values()))
            o=observation(t,lanes=12);o['productive_lanes']=len(claims)
            for name,j in o['jobs'].items():
                j.update(inflight=int(name in claims),progress=dict(last_productive=last.get(name),extracted=completed))
                if name=='P0-L0' and t<60:j.update(state='PENDING',memory={})
                if name in ('P1-L1','P2-L2') and 2600<=t<3200:j['memory'].update(state='MEMORY_WARNING',current=90_000_000_000)
            if snapshot_rows is None or t-at>=185+(t//185)%3*5:
                at=t;snapshot_rows={k:dict(queue=queue[k],oldest_age=0,created=created[k],finals=finals[k],observed_at=t,source_generation='sim',busy_replicas=len(o['ready'][k]) if queue[k]>0 else 0) for k in KINDS}
            o['models']=copy.deepcopy(snapshot_rows)
            if t==3600:self.inject(s,t)
            if 5400<=t<5500:o['ready']['granite']=[]
            actions=p.step(o,t)
            # Real allocation release is modelled only after all claims drain.
            for a in actions:
                if a['action']=='drain' and a['lane'] not in claims:
                    s['lanes'][a['lane']]['status']='RETIRED'
            seen.append((t,s['active_target'],completed,len(claims)))
            if o['ready']['granite']:self.assertGreaterEqual(s['active_target'],1)
        self.assertGreater(completed,100)
        self.assertGreater(maxqueue,0)
        self.assertGreater(seen[-1][2],next(n for t,_,n,_ in seen if t==3600))
        self.assertTrue(any(target>1 for t,target,_,_ in seen if t>4200))

    def test_stale_service_cannot_supply_utilization_evidence(self):
        s=state(lanes=24,active=18);p=Policy(s,Config());self.inject(s,0)
        o=observation(1000,lanes=24);s.update(ready=o['ready'],ready_since=0)
        for k in KINDS:s['rates'][k]['arrivals_min']=10000
        actions=[]
        for t in range(1000,1601,5):
            o=observation(t,lanes=24);o['gpu_available']=4
            for k in KINDS:o['models'][k]['observed_at']=1000
            actions+=p.step(o,t)
        self.assertTrue(all(s['rates'][k]['service']['status']=='STALE' for k in KINDS))
        self.assertFalse(any(a['action']=='desired_gpu' for a in actions))


class RetirementTests(unittest.TestCase):
    def test_performance_retirement_reversed_before_release(self):
        s=state(lanes=12,active=12);p=Policy(s,Config())
        # Healthy counters establish learned capacity six, then ten.
        for t in range(0,1261,5):
            o=counters(t,120 if t>=180 else 0,120 if t>=180 else 0,at=180 if t>=180 else 0)
            if t>=360:
                for k in KINDS:
                    r=s['rates'][k]
                    r['arrival_lane']=100;r['service_replica']=10
                    r['demand'].update(value=100,status='VALID',last_qualified_at=t)
                    r['service'].update(value=10,status='VALID',last_qualified_at=t)
            p.step(o,t)
        pending=[l for l in s['lanes'].values() if l.get('retire_pending_since') is not None]
        self.assertTrue(pending)
        self.assertFalse(any(l['status']=='DRAINING' for l in pending))
        for r in s['rates'].values():
            r['arrival_lane']=1;r['demand'].update(value=1,status='VALID',last_qualified_at=1265)
        for t in range(1265,1501,5):p.step(counters(t,120,120,at=180),t)
        self.assertLess(sum(l.get('retire_pending_since') is not None for l in s['lanes'].values()),len(pending))

    def test_twelve_to_six_to_ten_cancels_four_pending(self):
        s=state(lanes=12,active=12);p=Policy(s,Config());helper=LivenessTests()
        o=counters(100,at=100);s.update(ready=o['ready'],ready_since=0,healthy_since=0)
        helper.inject(s,100)
        for k in KINDS:s['rates'][k].update(arrival_lane=.85*2*10/6.1,service_replica=10)
        p.step(o,100)
        self.assertEqual(s['active_target'],6)
        self.assertEqual(sum(l['status']=='RETIRE_PENDING' for l in s['lanes'].values()),6)
        for k in KINDS:s['rates'][k]['arrival_lane']=.85*2*10/10.1
        p.step(counters(105,at=100),105)
        self.assertEqual(s['active_target'],10)
        self.assertEqual(sum(l['status']=='RETIRE_PENDING' for l in s['lanes'].values()),2)
        self.assertEqual(sum(e['event']=='retirement_cancelled' for e in s['events']),4)

    def test_unsafe_pending_lane_cannot_return_to_admission(self):
        s=state(lanes=12,active=0);p=Policy(s,Config())
        lane=s['lanes']['P0-L0'];lane.update(status='RETIRE_PENDING',retire_pending_since=0)
        for t in range(100,401,5):
            o=counters(t);o['jobs']['P0-L0']['memory'].update(state='MEMORY_WARNING',current=90_000_000_000)
            p.step(o,t)
            self.assertNotEqual(lane['status'],'ACTIVE')

if __name__=='__main__':unittest.main()
