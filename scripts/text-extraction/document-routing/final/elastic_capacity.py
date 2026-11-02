"""Durable elastic OCR policy and admission authority; document journals stay authoritative.

The controller owns one POSIX lease per service deployment for its entire lifetime.
No timeout steals a lease. A stale controller closes admission, not document claims.
All time arguments are UTC epoch seconds; the policy is deterministic for replay.
"""
from __future__ import annotations
import dataclasses
import fcntl
import json
import math
import os
from pathlib import Path
import threading
import time
import uuid
from contextlib import contextmanager

from model_services import atomic, read, DEAD_STATES, DESIRED

KINDS = ('chandra', 'granite')
TIERS = ((0,0),(3,0),(4,10),(8,24),(12,32),(16,40),(20,48),(24,56),(32,72),(40,88),(48,104))
BOOT = ((0,0),(3,0),(4,7),(8,18),(12,26),(16,34),(20,42),(24,50),(32,64),(40,80),(48,94))
_mutex = threading.Lock()
_leases = set()


@dataclasses.dataclass(frozen=True)
class Config:
    mode: str = 'elastic'
    max_gpus: int = 48
    max_lanes: int = 104
    workers: int = 24
    fast_seconds: float = 5
    slow_seconds: float = 180
    lease_fresh: float = 20
    telemetry_grace: float = 45
    recovery_dwell: float = 90
    healthy_dwell: float = 180
    deficit_dwell: float = 240
    ramp_interval: float = 30
    lane_batch: int = 2
    allocation_headroom_factor: float = .8
    allocation_reserve_lanes: int = 2
    gpu_batch: int = 2
    gpu_cooldown: float = 300
    safety: float = .85
    ewma_tau: float = 120
    bootstrap_service_chandra: float = 62.3/6
    bootstrap_service_granite: float = 99./2
    bootstrap_arrival_chandra: float = 72.3/24
    bootstrap_arrival_granite: float = 101.3/24
    rate_warmup: float = 60
    queue_dwell: float = 120
    queue_growth_fraction: float = .05
    queue_material_fraction: float = .10
    queue_severe_fraction: float = .5
    queue_high_chandra: int = 1000
    queue_high_granite: int = 2000
    queue_age_high: float = 600
    queue_age_severe: float = 1200
    startup_bytes: int = 2_600_000_000_000
    startup_inodes: int = 1_149_225
    floor_bytes: int = 2_000_000_000_000
    floor_inodes: int = 249_225
    storage_horizon: float = 900
    storage_severe_horizon: float = 300
    gpu_idle_retire_dwell: float = 900
    dead_dwell: float = 30
    # Twice the historical ~149s preparation+extraction median permits startup.
    productivity_window: float = 300
    lock_wait_high: float = 1
    lock_wait_severe: float = 5
    fleet_memory_warning_fraction: float = .5
    fleet_memory_min_lanes: int = 3
    fleet_memory_headroom_fraction: float = .5
    memory_fresh_seconds: float = 10
    startup_telemetry_grace: float = 150
    telemetry_stale_grace: float = 45
    fleet_telemetry_stale_fraction: float = .5

    def __post_init__(self):
        if self.mode not in ('elastic','fixed') or not 0 < self.max_gpus <= 48 or not 0 < self.max_lanes <= 104 or self.workers != 24:
            raise ValueError('Invalid mode or global resource caps')
        if not 0 < self.safety < 1 or not 1 <= self.lane_batch <= 4 or not 1 <= self.gpu_batch <= 4:
            raise ValueError('Invalid safety/ramp configuration')
        numeric = dataclasses.asdict(self)
        if any(not math.isfinite(v) or v <= 0 for k,v in numeric.items() if isinstance(v,(int,float))):
            raise ValueError('Configuration values must be positive and finite')
        if not .5 <= self.fleet_memory_warning_fraction < 1 or not 0 < self.fleet_memory_headroom_fraction < 1 or self.fleet_memory_min_lanes < 3:
            raise ValueError('Invalid evidence-based fleet memory configuration')
        if not .5 <= self.fleet_telemetry_stale_fraction < 1 or self.telemetry_stale_grace <= self.memory_fresh_seconds or self.startup_telemetry_grace < self.telemetry_stale_grace:
            raise ValueError('Invalid telemetry lifecycle timing/breadth')
        if not 0<self.allocation_headroom_factor<=1:raise ValueError('Invalid allocation headroom')
        if self.lease_fresh <= 2*self.fast_seconds or self.floor_bytes >= self.startup_bytes or self.floor_inodes >= self.startup_inodes:
            raise ValueError('Invalid freshness or storage floors')


def interpolate(n, table=TIERS):
    n = max(0, min(48, n))
    for (x,a),(y,b) in zip(table,table[1:]):
        if x <= n <= y: return math.floor(a+(b-a)*(n-x)/(y-x))
    return table[-1][1]


@contextmanager
def deployment_lease(service_root):
    """Cross-host process-lifetime lock, with in-process exclusion too."""
    root = Path(service_root).resolve(); root.mkdir(parents=True, exist_ok=True)
    key = str(root)
    with _mutex:
        if key in _leases: raise BlockingIOError('Elastic controller already owns deployment')
        _leases.add(key)
    try:
        with (root/'elastic-owner.lock').open('a+b') as handle:
            fcntl.lockf(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try: yield uuid.uuid4().hex
            finally: fcntl.lockf(handle, fcntl.LOCK_UN)
    finally:
        with _mutex: _leases.remove(key)


def bind_root(root, state_path, run_id, deployment):
    from resource_admission import Admission, _atomic
    a = Admission(Path(root))
    binding = dict(path=str(Path(state_path).resolve()), run_id=run_id, deployment=deployment, root=str(Path(root).resolve()))
    with a.locked() as ledger:
        prior = ledger.get('elastic_controller')
        if prior and prior != binding: raise ValueError('Root already belongs to another elastic run')
        ledger['elastic_controller'] = binding
        _atomic(a.path, ledger)


def admission(state, now=None):
    """Return a fail-closed lane gate; immutable job/generation env binds each actor."""
    binding = state.get('elastic_controller')
    if not binding: return 'fixed'
    now = time.time() if now is None else now
    try:
        s = read(binding['path'])
        if s['run_id'] != binding['run_id'] or s['deployment'] != binding['deployment']:
            return 'ownership_mismatch'
        lane = s['lanes'][os.environ['OCR_LANE_ID']]
        if (lane['root'] != binding['root'] or str(lane['generation']) != os.environ['OCR_LANE_GENERATION']
                or lane.get('job_id') != os.environ['SLURM_JOB_ID']): return 'generation_mismatch'
        if lane['status'] in ('DRAINING','RETIRED','LOST'): return 'draining'
        if not 0 <= now-s['observed_at'] <= s['config']['lease_fresh']: return 'controller_stale'
        if lane.get('scheduler_state') != 'RUNNING': return 'scheduler_unconfirmed'
        return 'active' if lane['status'] == 'ACTIVE' else 'paused'
    except (OSError, ValueError, KeyError, TypeError): return 'unavailable'


def check_admission(ledger):
    from resource_admission import AdmissionBlocked
    status = admission(ledger)
    if status not in ('active','fixed'): raise AdmissionBlocked('elastic_'+status)


def ewma(previous, value, dt, tau):
    return value if previous is None else previous+(1-math.exp(-max(0,dt)/tau))*(value-previous)


def initial(run_id, deployment, config):
    return dict(schema='elastic-ocr-1', run_id=run_id, deployment=deployment,
                config=dataclasses.asdict(config), observed_at=0, lanes={}, rates={},
                desired_gpu=dict(DESIRED), retained_gpu=dict(DESIRED), ready={}, healthy_since=None, deficit_since=None,
                last_ramp=0, last_slow=0, last_gpu=0, rotation=0, last_rotation=0,
                desired_allocated=0, active_target=0, pending_actions=[], events=[], capacity_estimator_version=3)


def model_limit(ready, rates, safety=.85):
    limits=[]
    for k in KINDS:
        r=rates[k]
        if ready[k] <= 0: return 0
        # Zero observed demand doesn't license infinite capacity: bootstrap fallback.
        if r.get('arrival_lane',0) <= 0 or r.get('service_replica',0) <= 0: return None
        limits.append(ready[k]*r['service_replica']/r['arrival_lane'])
    return math.floor(safety*min(limits))


def next_gpu(desired, pressure):
    # Sustained normalized demand beats the initial 3:1 ratio. Never reload to rebalance.
    if max(pressure.values(), default=0) > 0:
        return max(KINDS, key=lambda k:(pressure[k], k=='chandra'))
    return 'granite' if desired['chandra'] >= 3*(desired['granite']+1) else 'chandra'


class Policy:
    def __init__(self, state, config):
        self.s, self.c = state, config
        # Backfill only newly introduced default calibration fields; existing
        # configured limits cannot change during restart.
        for key in ('bootstrap_service_chandra','bootstrap_service_granite','bootstrap_arrival_chandra','bootstrap_arrival_granite','allocation_headroom_factor','allocation_reserve_lanes','productivity_window','lock_wait_high','lock_wait_severe'):
            if key not in state['config'] and getattr(config,key)==getattr(Config(),key):
                state['config'][key]=getattr(config,key)
        if state.get('capacity_estimator_version',1)<3:
            for rate in state['rates'].values():
                rate.pop('service_replica',None);rate['service_seconds']=0
            state['capacity_estimator_version']=3
        if state['config'] != dataclasses.asdict(config): raise ValueError('Restart configuration differs from durable policy')

    def event(self, name, now, **detail):
        self.s['events'].append(dict(timestamp=now,event=name,**detail))

    def update_rates(self, obs, now, ready):
        s,c=self.s,self.c
        prior=s.get('previous_observation'); dt=now-prior['timestamp'] if prior else 0
        if dt <= 0: return
        lanes=prior.get('active',0)
        for k in KINDS:
            row=obs['models'][k]; old=prior['models'][k]
            r=s['rates'].setdefault(k,{})
            # Collector supplies rates from compact durable bins, never summed RSS or 32-worker baselines.
            if 'finals_per_min' in row:
                finals=max(0,row['finals_per_min'])
                arrivals=max(0,finals+(row['queue']-old['queue'])*60/dt)
            else:
                delta=row['finals']-old['finals']
                if delta < 0: continue  # reset/compaction is not negative work
                finals=delta*60/dt
                arrivals=max(0,(row['queue']-old['queue'])*60/dt+finals)
            previous_ready=prior['ready'].get(k,0)
            if (previous_ready and finals>0 and min(old['queue'],row['queue'])>=previous_ready
                    and min(old.get('busy_replicas',previous_ready),row.get('busy_replicas',previous_ready))>=previous_ready):
                r['service_seconds']=r.get('service_seconds',0)+dt
                r['service_replica']=ewma(r.get('service_replica'),finals/previous_ready,dt,c.ewma_tau)
            if lanes and arrivals>0:
                r['demand_seconds']=r.get('demand_seconds',0)+dt
                r['arrival_lane']=ewma(r.get('arrival_lane'),arrivals/lanes,dt,c.ewma_tau)
            r['arrivals_min']=ewma(r.get('arrivals_min'),arrivals,dt,c.ewma_tau)
            r['finals_min']=ewma(r.get('finals_min'),finals,dt,c.ewma_tau)
            r['slope']=ewma(r.get('slope'),(row['queue']-old['queue'])*60/dt,dt,c.ewma_tau)
            r.setdefault('started',now)

    def step(self, obs, now):
        s,c=self.s,self.c; s['events']=[]; actions=[]
        if now < s.get('observed_at',0): raise ValueError('Controller clock moved backwards')
        if obs.get('deployment') != s['deployment']: raise ValueError('Deployment ownership mismatch')
        fresh=bool(obs.get('valid')) and 0 <= now-obs.get('timestamp',-1e99) <= c.telemetry_grace
        s['telemetry_valid']=fresh
        if not fresh:
            s['healthy_since']=None
            if s.get('missing_since') is None: s['missing_since']=now
            # A single failed scheduler query preserves jobs but cannot scale up.
            if now-s['missing_since'] >= c.telemetry_grace:
                for lane in s['lanes'].values():
                    if lane['status']=='ACTIVE': lane['status']='PAUSED'
                s['active_target']=0
                self.event('stale_telemetry_throttle',now)
            s['active']=sum(l['status']=='ACTIVE' for l in s['lanes'].values())
            s['paused']=sum(l['status']=='PAUSED' for l in s['lanes'].values())
            s['pending_actions']=[]
            s['observed_at']=now
            return actions
        s.pop('missing_since',None)
        ready={k:len(obs['ready'].get(k,[])) for k in KINDS}
        previous=s.get('ready',{})
        changed=obs['ready'] != previous
        if changed:
            s['ready_since']=now
            for k in KINDS:
                for generation in set(previous.get(k,[]))-set(obs['ready'].get(k,[])):
                    self.event('GPU_replica_lost',now,kind=k,generation=generation)
                for generation in set(obs['ready'].get(k,[]))-set(previous.get(k,[])):
                    self.event('GPU_replica_restored',now,kind=k,generation=generation)
        s['ready']=obs['ready']
        if 'root_cpu_supply' in obs:s['root_cpu_supply']=obs['root_cpu_supply']
        self.update_rates(obs,now,ready)
        total=sum(ready.values()); ceiling=min(c.max_lanes,interpolate(total))
        warm=all(k in s['rates'] and min(s['rates'][k].get('service_seconds',0),s['rates'][k].get('demand_seconds',0))>=c.rate_warmup for k in KINDS)
        prior_rates={k:dict(service_replica=getattr(c,'bootstrap_service_'+k),
                             arrival_lane=getattr(c,'bootstrap_arrival_'+k)) for k in KINDS}
        bootstrap_limit=model_limit(ready,prior_rates,c.safety)
        limit=model_limit(ready,s['rates'],c.safety) if warm else None
        target=min(ceiling,limit if limit is not None else min(interpolate(total,BOOT),bootstrap_limit))
        if not all(ready.values()): target=0
        pressure={}; growth=False; severe=False; material=False
        for k in KINDS:
            r=s['rates'].get(k,{})
            observed=r.get('service_seconds',0)>=c.rate_warmup
            service=max(1,ready[k]*(r.get('service_replica',getattr(c,'bootstrap_service_'+k)) if observed else getattr(c,'bootstrap_service_'+k)))
            slope=r.get('slope',0); q=obs['models'][k]
            fraction=slope/service
            key=k+'_pressure_since'
            positive=fraction >= c.queue_growth_fraction
            if positive:
                if s.get(key) is None: s[key]=now
            else: s[key]=None
            sustained=s.get(key) is not None and now-s[key]>=c.queue_dwell
            growth |= sustained or q['oldest_age']>=c.queue_age_high
            material |= sustained and fraction>=c.queue_material_fraction
            severe |= (q['queue']>=getattr(c,'queue_high_'+k) or q['oldest_age']>=c.queue_age_severe or
                       sustained and fraction>=c.queue_severe_fraction)
            pressure[k]=max(max(0,fraction) if sustained else 0, q['oldest_age']/c.queue_age_high if q['oldest_age']>=c.queue_age_high else 0)
        current=sum(x['status']=='ACTIVE' for x in s['lanes'].values())
        productive=obs.get('productive_lanes',0)>0
        lock_wait=obs.get('lock_wait_p95')
        control_healthy=lock_wait is not None and lock_wait<c.lock_wait_high
        # At most one bootstrap admission lane until real extraction progress.
        productivity_cap=current if current else 1
        if not productive or not control_healthy:
            target=min(target,productivity_cap)
        if lock_wait is not None and lock_wait>=c.lock_wait_severe:
            target=min(target,max(0,current//2))
        if growth: target=min(target,current)
        if material: target=min(target,max(0,math.floor(current*.8)))
        if severe: target=0
        safe=obs['storage']['free_bytes']>=c.floor_bytes and obs['storage']['free_inodes']>=c.floor_inodes
        storage_warning=False
        prior=s.get('previous_observation')
        if prior and now>prior['timestamp']:
            dt=now-prior['timestamp']
            for field,floor in [('free_bytes',c.floor_bytes),('free_inodes',c.floor_inodes)]:
                burn=max(0,(prior['storage'][field]-obs['storage'][field])/dt)
                key=field+'_burn'
                s[key]=ewma(s.get(key),burn,dt,c.ewma_tau)
                remain=(obs['storage'][field]-floor)/s[key] if s[key]>0 else None
                s[field+'_seconds_to_floor']=remain
                if remain is not None and remain<c.storage_horizon:
                    storage_warning=True
                    target=min(target,math.floor(current*.75))
                    self.event('storage_throttle' if field=='free_bytes' else 'inode_throttle',now,seconds_to_floor=remain)
                if remain is not None and remain<c.storage_severe_horizon: target=0
        startup_safe=obs['storage']['free_bytes']>=c.startup_bytes and obs['storage']['free_inodes']>=c.startup_inodes
        if not s.get('startup_verified') and startup_safe:s['startup_verified']=True
        if not s.get('startup_verified'):safe=False
        if not safe:
            target=0; self.event('storage_floor_throttle',now)
        target=min(target,obs.get('cpu_schedulable',0),obs.get('storage_lane_cap',c.max_lanes),obs.get('inode_lane_cap',c.max_lanes))
        jobs=obs['jobs']
        for name,lane in s['lanes'].items():
            record=jobs.get(name)
            if record and record.get('job_id')==lane.get('job_id') and record.get('generation')==lane['generation']:
                lane['scheduler_state']=record['state']
                if record['state'] in DEAD_STATES:
                    if lane.get('dead_since') is None: lane['dead_since']=now
                    if now-lane['dead_since']>=c.dead_dwell and lane['status']!='RETIRED':
                        if lane['status']=='DRAINING':
                            lane['status']='RETIRED';self.event('CPU_lane_retired',now,lane=name)
                        else:
                            if lane['status']!='LOST': self.event('CPU_lane_lost',now,lane=name)
                            lane['status']='LOST'
                    continue
                lane.pop('dead_since',None)
                memory=record.get('memory',{})
                lane['memory']=memory
                lane['heartbeat_identity_valid']=record.get('heartbeat_identity_valid',True)
                if record.get('node'):lane['node']=record['node']
                lane['inflight']=record.get('inflight',0)
                progress=record.get('progress',{})
                lane['progress']=progress
                last=progress.get('last_productive')
                age=now-last if last is not None else None
                if lane['status']=='DRAINING':activity='DRAINING'
                elif record['state']!='RUNNING':activity='ALLOCATED'
                elif not lane['inflight']:activity='PRODUCTIVE' if age is not None and age<=c.productivity_window else 'ALLOCATED'
                elif age is not None and age<=c.productivity_window/2:activity='PRODUCTIVE'
                elif age is not None and age<=c.productivity_window:activity='DEGRADED'
                elif now-progress.get('oldest_claim',now)>=c.productivity_window:activity='STALLED'
                else:activity='ACTIVE'
                if memory.get('state')=='MEMORY_WARNING' and lane['status']!='DRAINING':activity='MEMORY_THROTTLED'
                lane['activity']=activity
                if lane['status']=='DRAINING': continue
                if record['state']!='RUNNING' or memory.get('state')!='NORMAL' or now-memory.get('timestamp',0)>10:
                    lane['status']='MEMORY_THROTTLED' if memory.get('state')=='MEMORY_WARNING' else 'PAUSED'
            elif lane.get('job_id'):
                # Missing sacct rows are UNKNOWN, never proof an allocation died.
                lane['scheduler_state']='UNKNOWN';lane['status']='DRAINING' if lane['status']=='DRAINING' else 'PAUSED'
        from fleet_memory import evaluate as fleet_memory
        prior_telemetry_states={name:lane.get('telemetry_state') for name,lane in s['lanes'].items()}
        memory_pressure=fleet_memory(s,s['lanes'],now,c)
        memory_healthy=not memory_pressure['systemic']
        s['fleet_memory']=memory_pressure
        for name,lane in s['lanes'].items():
            lifecycle=lane.get('telemetry_state')
            if lifecycle!=prior_telemetry_states.get(name):self.event('lane_telemetry_transition',now,lane=name,previous=prior_telemetry_states.get(name),state=lifecycle,generation=lane['generation'])
            if lane['status'] in ('DRAINING','LOST','RETIRED'):continue
            if lifecycle in ('STARTING_UNREADY','TELEMETRY_STALE','STARTUP_FAILED','MEMORY_THROTTLED'):
                lane['status']=lifecycle;lane['activity']=lifecycle
            elif lifecycle in ('MEMORY_HARD_STOP','MEMORY_EMERGENCY'):
                lane['status']='PAUSED';lane['activity']=lifecycle
        if not memory_healthy:target=min(target,max(0,current//2))
        # Count useful healthy supply separately from scheduler allocations.
        healthy_lanes=[l for l in s['lanes'].values() if l['status'] not in ('DRAINING','LOST','RETIRED') and l.get('telemetry_state')=='HEALTHY'
                       and l.get('scheduler_state')=='RUNNING' and l.get('memory',{}).get('state')=='NORMAL'
                       and 0<=now-l['memory'].get('timestamp',0)<=c.memory_fresh_seconds]
        effective=sum(l['status']=='ACTIVE' or l.get('activity')=='PRODUCTIVE' for l in healthy_lanes)
        healthy_productive=sum(l.get('activity')=='PRODUCTIVE' for l in healthy_lanes)
        # Runtime supplies per-lane progress; legacy replay fixtures may supply
        # only the already validated fleet productivity observation.
        if any(l.get('progress') for l in s['lanes'].values()):productive=healthy_productive>0
        else:productive=productive and bool(healthy_lanes or not s['lanes'])
        pending=sum(l['status'] not in ('DRAINING','LOST','RETIRED','MEMORY_THROTTLED','TELEMETRY_STALE','STARTUP_FAILED')
                    and (l.get('telemetry_state')=='STARTING_UNREADY' or l.get('scheduler_state') in ('PENDING','CONFIGURING') or
                         l in healthy_lanes and l['status']!='ACTIVE' and l.get('activity')!='PRODUCTIVE'
                         and now-l.get('first_running_at',now)<=c.productivity_window)
                    for l in s['lanes'].values())
        s.update(effective_supply=effective,healthy_productive_lanes=healthy_productive,pending_healthy_lanes=pending,
                 memory_throttled_lanes=memory_pressure['warning_lanes'])
        if not productive:target=min(target,current if current else 1)
        if not obs.get('clients_safe',True) or obs.get('authority_uncertain',False):target=0
        target=max(0,int(target))
        reason='healthy'
        if not all(ready.values()) or total<4: reason='minimum_model_capacity'
        elif not productive:reason='CPU_productivity_unproven'
        elif not control_healthy:reason='control_plane_health_unproven'
        elif changed: reason='GPU_capacity_change'
        elif severe or material or growth: reason='model_backlog'
        elif not safe or storage_warning: reason='storage_or_inode_pressure'
        elif not memory_healthy:reason='systemic_memory_pressure'
        elif obs.get('authority_uncertain',False):reason='submission_authority_unresolved'
        elif not obs.get('clients_safe',True):reason='consumer_health'
        healthy=safe and not obs.get('authority_uncertain',False) and obs.get('clients_safe',True) and not (growth or severe or storage_warning) and memory_healthy and all(ready.values())
        if healthy:
            if s['healthy_since'] is None: s['healthy_since']=now
        else: s['healthy_since']=None
        stable=now-s.get('ready_since',now)>=c.recovery_dwell
        healthy_long=s['healthy_since'] is not None and now-s['healthy_since']>=c.healthy_dwell
        # Immediate downward admission; bounded upward admission after READY dwell.
        allowed=current
        if target<current: allowed=target
        elif target>current and stable and healthy_long and now-s['last_ramp']>=c.ramp_interval:
            allowed=min(target,current+c.lane_batch);s['last_ramp']=now
        eligible=[(name,l) for name,l in s['lanes'].items() if l['status'] not in ('DRAINING','RETIRED','LOST')
                  and l.get('scheduler_state')=='RUNNING' and l.get('telemetry_state')=='HEALTHY'
                  and 0<=now-l['memory'].get('timestamp',0)<=c.memory_fresh_seconds]
        # Rotate fairly between roots; favor low-memory lanes and then existing active
        # work within a root. Rotation occurs slowly, never on every fast tick.
        roots=sorted({l['root'] for _,l in eligible})
        if now-s['last_rotation']>=c.slow_seconds:
            s['rotation']+=1;s['last_rotation']=now
        if roots:
            offset=s['rotation']%len(roots);roots=roots[offset:]+roots[:offset]
        groups={root:sorted([(n,l) for n,l in eligible if l['root']==root],
                           key=lambda x:(x[1]['memory'].get('current',0),-x[1].get('inflight',0),x[0])) for root in roots}
        selected=[]
        while groups and len(selected)<allowed:
            for root in list(groups):
                if len(selected)>=allowed: break
                selected.append(groups[root].pop(0)[0])
                if not groups[root]: del groups[root]
        selected=set(selected)
        for name,lane in s['lanes'].items():
            if lane['status'] not in ('DRAINING','RETIRED','LOST'):
                lifecycle=lane.get('telemetry_state')
                lane['status']='ACTIVE' if name in selected else lifecycle if lifecycle in ('STARTING_UNREADY','TELEMETRY_STALE','STARTUP_FAILED','MEMORY_THROTTLED') else 'PAUSED'
                if name in selected:lane['admission_ever_granted']=True
        active=len(selected);s['active_target']=target
        allocated=sum(l['status'] not in ('LOST','RETIRED') for l in s['lanes'].values())
        model_allocation_cap=math.ceil(target/c.allocation_headroom_factor)+c.allocation_reserve_lanes if target else 0
        allocation_target=min(ceiling,model_allocation_cap,obs.get('cpu_schedulable',0),obs.get('storage_lane_cap',c.max_lanes),obs.get('inode_lane_cap',c.max_lanes))
        if not productive or not control_healthy:allocation_target=min(allocation_target,max(allocated,1))
        if not all(ready.values()) or not safe: allocation_target=0
        s['desired_allocated']=allocation_target
        s['healthy_capacity_deficit']=max(0,target-effective)
        s['provisioning_deficit']=max(0,target-effective-pending)
        s['paused_allocation_overhead']=max(0,allocated-effective-pending)
        s['allocation_overhead_budget']=max(0,allocation_target-target)
        deficit=allocated>allocation_target
        if deficit:
            if s['deficit_since'] is None:s['deficit_since']=now
        else:s['deficit_since']=None
        utilized=(current>=max(1,math.floor(.8*max(target,1))) and any(
            s['rates'].get(k,{}).get('arrivals_min',0) >= .75*ready[k]*s['rates'].get(k,{}).get('service_replica',float('inf'))
            for k in KINDS))
        model_demand=any(v>0 and obs['models'][k].get('parallel_documents',float('inf'))>ready[k] for k,v in pressure.items()) or utilized
        gpu_demand=(model_demand and not obs.get('authority_uncertain',False) and safe and obs.get('clients_safe',True) and not storage_warning and obs.get('work_remaining',False) and
                    obs.get('cpu_supply',False) and all(ready.values()))
        if gpu_demand:
            if s.get('gpu_demand_since') is None:s['gpu_demand_since']=now
        else:s['gpu_demand_since']=None
        demand_long=s.get('gpu_demand_since') is not None and now-s['gpu_demand_since']>=c.healthy_dwell
        if not obs.get('work_remaining',False):
            if s.get('idle_since') is None:s['idle_since']=now
        else:s['idle_since']=None
        for name,lane in s['lanes'].items():
            if lane.get('telemetry_state')=='STARTUP_FAILED' and not lane.get('admission_ever_granted'):
                if not lane.get('startup_retirement_due'):
                    lane['startup_retirement_due']=True
                    self.event('startup_telemetry_failed',now,lane=name,grace=c.startup_telemetry_grace)
        if now-s['last_slow']>=c.slow_seconds:
            for name,lane in s['lanes'].items():
                if (lane.get('telemetry_state')=='TELEMETRY_STALE' and lane['status'] not in ('DRAINING','LOST','RETIRED')
                        and now-lane.get('telemetry_stale_since',now)>=c.telemetry_stale_grace):
                    lane['status']='DRAINING';actions.append(dict(action='drain',lane=name))
                    self.event('persistent_telemetry_lane_drain',now,lane=name)
            if deficit and now-s['deficit_since']>=c.deficit_dwell:
                excess=allocated-allocation_target
                candidates=sorted([(n,l) for n,l in s['lanes'].items() if l['status']=='PAUSED' or l['status']=='MEMORY_THROTTLED' and l.get('inflight',0)==0],key=lambda x:(-x[1].get('memory',{}).get('current',0),x[0]))
                for name,lane in candidates[:min(c.lane_batch,excess)]:
                    lane['status']='DRAINING'; actions.append(dict(action='drain',lane=name));self.event('scale_down',now,lane=name)
            elif allocated<allocation_target and (s['provisioning_deficit']>0 or not s['lanes']) and healthy_long and stable and not any(l.get('scheduler_state') not in ('RUNNING',*DEAD_STATES) and l['status'] not in ('LOST','RETIRED') for l in s['lanes'].values()) and obs.get('schedulable_free_lanes',0)>0 and any(s.get('root_cpu_supply',{'bootstrap':True}).values()):
                count=min(c.lane_batch,allocation_target-allocated,max(1,s['provisioning_deficit']),obs['schedulable_free_lanes'])
                actions.append(dict(action='allocate_cpu',count=count));self.event('scale_up',now,lanes=count)
            if (now-s['last_gpu']>=c.gpu_cooldown and demand_long and stable and
                    sum(s['desired_gpu'].values())<=total and
                    obs.get('gpu_available',0)>0 and obs.get('cpu_supply',False) and obs.get('work_remaining',False)
                    and sum(s['desired_gpu'].values())<c.max_gpus):
                count=min(c.gpu_batch,obs['gpu_available'],c.max_gpus-sum(s['desired_gpu'].values()))
                for _ in range(count):s['desired_gpu'][next_gpu(s['desired_gpu'],pressure)]+=1
                s['last_gpu']=now;actions.append(dict(action='desired_gpu',desired=dict(s['desired_gpu'])))
                self.event('GPU_scale_up',now,desired=s['desired_gpu'])
            elif (s.get('idle_since') is not None and now-s['idle_since']>=c.gpu_idle_retire_dwell
                  and now-s['last_gpu']>=c.gpu_cooldown):
                for k in KINDS:
                    count=max(0,s['desired_gpu'][k]-s.get('retained_gpu',DESIRED)[k])
                    if count:
                        retire=min(count,c.gpu_batch)
                        for i in range(s['desired_gpu'][k]-retire,s['desired_gpu'][k]):
                            actions.append(dict(action='retire_gpu',kind=k,replica=i))
                        s['desired_gpu'][k]-=retire;s['last_gpu']=now
                        self.event('GPU_scale_down',now,kind=k,count=retire)
                        break
            if actions:s['last_slow']=now
        if active<current:self.event('admission_throttle',now,previous=current,active=active,reason=reason)
        elif active>current:self.event('admission_ramp',now,previous=current,active=active)
        if not obs.get('clients_safe',True):self.event('consumer_health_throttle',now)
        if not memory_healthy:self.event('systemic_memory_throttle',now,pressure=memory_pressure)
        if growth:self.event('model_backlog_throttle',now)
        s.update(observed_at=now,scale_reason=reason,allocated=allocated,active=active,
                 paused=sum(l['status']=='PAUSED' for l in s['lanes'].values()),
                 draining=sum(l['status']=='DRAINING' for l in s['lanes'].values()),
                 previous_observation=dict(timestamp=now,active=active,ready=ready,models=obs['models'],storage=obs['storage']))
        gates=[]
        if not all(ready.values()):gates.append('gpu_readiness')
        if growth or severe or material:gates.append('gpu_pressure')
        if not productive:gates.append('insufficient_productivity')
        if not control_healthy:gates.append('lock_health')
        if not safe or storage_warning:gates.append('storage_guard')
        if not memory_healthy:gates.append('fleet_memory_systemic')
        if not obs.get('clients_safe',True):gates.append('consumer_health')
        if obs.get('authority_uncertain',False):gates.append('scheduler_authority')
        if not stable or not healthy_long:gates.append('dwell')
        if obs.get('schedulable_free_lanes',0)<=0:gates.append('scheduler_capacity')
        if allocated>=allocation_target:gates.append('allocation_envelope')
        if s['provisioning_deficit']<=0:gates.append('healthy_or_pending_capacity_sufficient')
        if now-s['last_slow']<c.slow_seconds:gates.append('slow_loop_cooldown')
        s['scale_up_blockers']=gates
        s['cpu_scale_decision']='scale_out' if any(a['action']=='allocate_cpu' for a in actions) else 'blocked' if target>effective else 'capacity_sufficient'
        s['admission_blockers']=([g for g in gates if g not in ('allocation_envelope','slow_loop_cooldown','healthy_or_pending_capacity_sufficient')]
                                  +(['ramp_interval'] if now-s['last_ramp']<c.ramp_interval else [])
                                  +(['no_additional_ready_lanes'] if len(eligible)<=active and target>active else []))
        s['lane_state_counts']={name:sum((l['status'] if l['status'] in ('DRAINING','LOST','RETIRED') else l.get('telemetry_state','ALLOCATED'))==name for l in s['lanes'].values())
                                for name in ('HEALTHY','STARTING_UNREADY','TELEMETRY_STALE','MEMORY_THROTTLED','STARTUP_FAILED','DRAINING','LOST','RETIRED','ALLOCATED','MEMORY_HARD_STOP','MEMORY_EMERGENCY')}
        s['pending_actions']=actions
        return actions
