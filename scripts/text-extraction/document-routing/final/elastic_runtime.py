"""Slurm and telemetry adapter for elastic_capacity. No archive discovery or OCR policy.

Submission intent is fsynced before sbatch. Uncertain deliveries stay quarantined
until scheduler identity is recovered. Only confirmed terminal CPU jobs can be
replaced. Active PDFs finish through their existing claims and output journals.
"""
from __future__ import annotations
from worker_progress import productive as lane_productive
import argparse
import copy
import dataclasses
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import uuid

from elastic_capacity import (Config, Policy, initial, deployment_lease, bind_root, KINDS)
from model_services import atomic, read, discover, reconcile_once, locked, DEAD_STATES

CLUSTERS=('gpsc5','gpsc6','gpsc7','gpsc8')
FINAL=Path(__file__).resolve().parent


def command(argv):
    return subprocess.run(list(map(str,argv)),capture_output=True,text=True,check=True,timeout=30)


def append(path, row, max_bytes=32*1024*1024):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.stat().st_size>max_bytes:os.replace(path,path.with_suffix('.previous'+path.suffix))
    with path.open('a') as f:f.write(json.dumps(row,default=str)+'\n');f.flush()


def lane_heartbeat(path):
    try:
        value=read(path,{})
        return value if isinstance(value,dict) else {}
    except (OSError,ValueError,TypeError):return {}


def node_capacity(rows):
    """Account for per-node CPU AND Slurm memory headroom and partition/state."""
    cpu=0;gpu=0;idle=0;nodes=0
    for r in rows:
        states=set(r['state'])
        if not states.intersection({'IDLE','MIXED','ALLOCATED'}) or states.intersection({'DOWN','DRAIN','DRAINING','FAIL','NO_RESPOND','RESERVED'}):continue
        available=max(0,r['cpus']-r['alloc_cpus'])
        idle+=available;nodes+=1
        memory=max(0,r['real_memory']-r['alloc_memory'])
        if 'standard' in r['partitions']:
            cpu+=min(available//40,memory//144000)
        if 'gpu_a100' in r['partitions']:
            count=sum(int(x) for x in re.findall(r'gpu(?::[^:,()]+)?:([0-9]+)',r.get('gres','')))
            used=sum(int(x) for x in re.findall(r'gpu(?::[^:,()]+)?:([0-9]+)',r.get('gres_used','')))
            gpu+=min(max(0,count-used),available//8,memory//65536)
    return dict(schedulable_free_lanes=cpu,gpu_available=gpu,idle_cpus=idle,available_nodes=nodes)


class Slurm:
    def __init__(self, directory, project, services, roots, run_id, python=sys.executable):
        self.directory,self.project,self.services=Path(directory),Path(project),Path(services).resolve()
        self.roots=[str(Path(r).resolve()) for r in roots];self.run_id=run_id;self.python=python
        self.last_resources=0;self.resources=None
        self.last_jobs=0;self.cached_jobs=None;self.job_keys=None
        self.reconciliation=None;self.reconcile_thread=None;self.last_reconciliation=0
        self.reconcile_error=None
        self.fast_capacity=None;self.fast_capacity_at=None;self.long_candidates=[]

    def resources_snapshot(self,now):
        if self.resources is not None and now-self.last_resources<300:return self.resources
        result={}
        for cluster in CLUSTERS:
            p=command(['scontrol','-M',cluster,'show','nodes','--json'])
            result[cluster]=node_capacity(json.loads(p.stdout)['nodes'])
        self.resources=result;self.last_resources=now
        return result

    def jobs(self,s):
        lanes={**s['lanes'],**s.get('long_jobs',{})}
        now=time.time();keys=sorted((n,l.get('job_id'),l['generation']) for n,l in lanes.items())
        if self.cached_jobs is not None and keys==self.job_keys and now-self.last_jobs<30:
            result=json.loads(json.dumps(self.cached_jobs))
            for name,row in result.items():
                lane=lanes[name];heartbeat=lane_heartbeat(self.directory/'lanes'/f'{name}.json')
                if heartbeat.get('generation')==lane['generation'] and heartbeat.get('job_id')==lane.get('job_id'):
                    row.update(memory=heartbeat.get('memory',{}),inflight=heartbeat.get('inflight',0),progress=heartbeat.get('progress',{}),heartbeat_identity_valid=True,node=heartbeat.get('node'))
                else:row.update(memory={},heartbeat_identity_valid=False)
            return result
        result={}
        for cluster in CLUSTERS:
            owned={l['job_id']:(n,l) for n,l in lanes.items() if l.get('job_id') and l.get('cluster')==cluster}
            if not owned:continue
            p=command(['sacct','-M',cluster,'-j',','.join(owned),'-X','-n','-P','--format=JobIDRaw,User,JobName%100,State'])
            records={}
            for line in p.stdout.splitlines():
                f=line.split('|')
                if len(f)>=4 and f[0] in owned:records[f[0]]=dict(user=f[1],name=f[2],state=f[3].split()[0].split('+')[0])
            p=command(['squeue','-M',cluster,'-h','-u',getpass.getuser(),'-o','%i|%u|%j|%T'])
            for line in p.stdout.splitlines():
                f=line.split('|')
                if len(f)==4 and f[0] in owned:records[f[0]]=dict(user=f[1],name=f[2],state=f[3])
            for job,record in records.items():
                name,lane=owned[job]
                if record['user']!=getpass.getuser() or record['name']!=lane['submission_name']:raise PermissionError('CPU scheduler ownership mismatch')
                heartbeat=lane_heartbeat(self.directory/'lanes'/f'{name}.json')
                valid=(heartbeat.get('generation')==lane['generation'] and heartbeat.get('job_id')==job)
                result[name]=dict(job_id=job,generation=lane['generation'],state=record['state'],heartbeat_identity_valid=valid,node=heartbeat.get('node') if valid else None,
                    memory=heartbeat.get('memory',{}) if valid else {},inflight=heartbeat.get('inflight',0) if valid else 0,
                    progress=heartbeat.get('progress',{}) if valid else {})
        for name,lane in s.get('long_jobs',{}).items():
            row=result.get(name,{})
            if row.get('state')=='RUNNING':lane.update(status='ACTIVE',scheduler_state='RUNNING')
            elif row.get('state') in DEAD_STATES:lane.update(status='RETIRED',scheduler_state=row['state'])
        self.cached_jobs=result;self.last_jobs=now;self.job_keys=keys
        return result

    def schedule_reconciliation(self,s,now):
        """One slow producer feeds controller and watchers; never duplicate scans."""
        if self.reconcile_thread is not None and self.reconcile_thread.is_alive():
            return
        if self.last_reconciliation and now-self.last_reconciliation < s['config']['slow_seconds']:
            return
        frozen=copy.deepcopy(s)
        def refresh():
            try:
                snapshot=self.reconcile(frozen,time.time())
                snapshot['reconciled_at']=time.time()
                atomic(self.directory/'reconciliation.json',snapshot)
                self.reconciliation=snapshot;self.reconcile_error=None
            except Exception as error:
                self.reconcile_error=repr(error)
            finally:
                self.last_reconciliation=time.time()
        self.reconcile_thread=threading.Thread(target=refresh,daemon=True,name='slow-reconciliation')
        self.reconcile_thread.start()

    def collect(self,s,now):
        """Fast compact observation: no admission reads, unit locks, or journals."""
        snapshot=self.reconciliation
        if snapshot is None:
            return dict(valid=False,timestamp=now,deployment=s['deployment'])
        obs=copy.deepcopy(snapshot)
        # Legacy/minimal snapshots lack model observations; never invent demand.
        has_models=isinstance(obs.get('models'),dict) and all(k in obs['models'] for k in KINDS)
        if not has_models:
            obs['models']={k:{} for k in KINDS}
            if now-snapshot.get('reconciled_at',0)>s['config']['slow_seconds']+s['config']['telemetry_grace']:
                obs['valid']=False
        obs.update(timestamp=now,jobs=self.jobs(s),ready={k:[e.record['generation'] for e in discover(self.services,k)] for k in KINDS})
        fs=os.statvfs(self.roots[0])
        obs['storage']=dict(free_bytes=fs.f_bavail*fs.f_frsize,free_inodes=fs.f_favail)
        memories=[j['memory']['current'] for j in obs['jobs'].values() if j['state']=='RUNNING' and 'current' in j.get('memory',{}) and 0<=now-j['memory'].get('timestamp',0)<=15]
        obs.update(charged_memory_sum=sum(memories),charged_memory_max=max(memories,default=0))
        waits=[j.get('progress',{}).get('lock_wait_p95') for j in obs['jobs'].values() if j['state']=='RUNNING']
        obs['lock_wait_p95']=max((w for w in waits if w is not None),default=None)
        obs['cpu_observed_at']=now
        obs['extracted_pdfs']=sum(j.get('progress',{}).get('extracted',0) for j in obs['jobs'].values())
        obs['productive_lanes']=sum(lane_productive(j.get('progress',{}),now,s['config'].get('productivity_window',300)) for j in obs['jobs'].values() if j['state']=='RUNNING' and 0<=now-j.get('memory',{}).get('timestamp',0)<=15)
        # Consumer liveness is always fast/fresh, even while slow scans stall.
        safe=True
        for root in self.roots:
            if read(self.directory/f'{Path(root).name}.consumer-fault.json',{}).get('category')=='D':
                raise PermissionError('Consumer integrity fault requires admission pause')
            if not obs.get('root_cpu_supply',{}).get(root):continue
            beat=read(self.directory/f'{Path(root).name}.consumers.json',{})
            owner=s.get('support_jobs',{}).get('support-'+Path(root).name,{})
            wanted={'downstream'}|{f'{k}-{e.record["replica"]}' for k in KINDS for e in discover(self.services,k)}
            safe &= beat.get('job_id')==owner.get('job_id') and 0<=now-beat.get('timestamp',0)<=20 and wanted<=set(beat.get('roles',[]))
        for root in self.roots:
            ledger=read(Path(root)/'admission.json',{})
            if ledger.get('pipeline_fault'):raise PermissionError('CPU pipeline integrity fault requires repair')
            binding=ledger.get('elastic_controller')
            if binding and (binding.get('run_id')!=s['run_id'] or binding.get('deployment')!=s['deployment']):
                raise PermissionError('Root controller authority changed')
        from client_readiness import evaluate
        endpoints={k:discover(self.services,k) for k in KINDS}
        obs['client_readiness']={}
        obs['ready'],obs['clients_safe'],obs['endpoint_client_states']=evaluate(self.directory,self.roots,s,endpoints,obs.get('root_work_remaining',obs.get('root_cpu_supply',{})),now,clock=time.time,diagnostics=obs['client_readiness'])
        obs['service_ready']={k:[e.record['generation'] for e in endpoints[k]] for k in KINDS}
        obs['reconciliation_stale']=now-snapshot.get('reconciled_at',0)>s['config']['slow_seconds']+s['config']['telemetry_grace']
        # Keep Round 1 matched counter windows >= rate_warmup. Fast worker
        # health must not manufacture five-second estimator warmup windows.
        cadence=max(60,s['config'].get('rate_warmup',60))
        if self.fast_capacity is None or now-self.fast_capacity_at>=cadence:
            from capacity_observations import compact_snapshot as capacity_snapshot
            measured=time.monotonic()
            totals={k:dict(created=0,finals=0,counter_valid=True,counter_diagnostics=[],counter_semantics_version='logical-ever-terminal-v2') for k in KINDS};generations=[]
            for root in self.roots:
                compact=capacity_snapshot(root)
                if compact is None:
                    totals=None;break
                generation,counts=compact;generations.append((root,generation))
                for kind in KINDS:
                    totals[kind]['created']+=counts[kind]['created'];totals[kind]['finals']+=counts[kind]['finals']
                    totals[kind]['counter_valid'] &= counts[kind]['counter_valid']
                    totals[kind]['counter_diagnostics'].extend(counts[kind]['counter_diagnostics'])
            if totals is not None:
                for kind in KINDS:totals[kind].update(observed_at=now,source_generation=generations,observation_span_seconds=time.monotonic()-measured)
                self.fast_capacity=totals;self.fast_capacity_at=now
            else:obs['compact_counters_unavailable']=True
        for kind in KINDS:
            if self.fast_capacity is not None:obs['models'][kind].update(self.fast_capacity[kind])
            row=obs['models'][kind]
            row['outstanding_logical']=max(0,row.get('created',0)-row.get('finals',0)) if row.get('counter_valid',False) else 0
        from long_execution import candidates
        indexed=[item for root in self.roots for item in candidates(root)]
        self.long_candidates=indexed or self.long_candidates
        obs['long_documents']=indexed
        if obs['reconciliation_stale']:
            # Keep existing conservative supply; stale resource estimates cannot
            # authorize new allocations. Slow repair is not a global stop signal.
            obs['schedulable_free_lanes']=0;obs['gpu_available']=0
        return obs

    def reconcile(self,s,now):
        from resource_admission import Admission
        from work_units import list_units
        from control_state import HistoricalUnitState, ControlState
        resources=self.resources_snapshot(now)
        ready={k:[e.record['generation'] for e in discover(self.services,k)] for k in KINDS}
        models={k:dict(queue=0,oldest_age=0,finals_per_min=0,parallel_documents=0,busy_replicas=0) for k in KINDS}
        busy={k:set() for k in KINDS}
        epochs=s.setdefault('model_final_epochs',{k:{} for k in KINDS})
        for k in KINDS:epochs[k]={key:t for key,t in epochs.get(k,{}).items() if now-120<=t<=now+5}
        durable=0;admitted=0;remaining=False;clients_safe=True;root_supply={};root_remaining_map={};long_documents=[]
        outstanding_bytes=0;outstanding_inodes=0;reserve_bytes=0;reserve_inodes=0
        memories=[]
        counter_generations=[]
        counter_totals={k:dict(created=0,finals=0,counter_valid=True,counter_diagnostics=[],counter_semantics_version='logical-ever-terminal-v2') for k in KINDS}
        from capacity_observations import record as record_capacity, snapshot as capacity_snapshot
        for root in self.roots:
            fault=read(self.directory/f'{Path(root).name}.consumer-fault.json')
            if fault and fault.get('category')=='D':raise PermissionError('Consumer integrity fault requires admission pause')
            consumers=read(self.directory/f'{Path(root).name}.consumers.json',{})
            wanted={'downstream'}
            for k in KINDS:
                wanted.update(f'{k}-{e.record["replica"]}' for e in discover(self.services,k))
            root_remaining=False;cpu_supply=False
            a=Admission(Path(root));ledger=a.read_state()
            reserve_bytes=max(reserve_bytes,ledger['limits']['reserve_bytes_per_document'])
            reserve_inodes=max(reserve_inodes,ledger['limits']['reserve_entries_per_document'])
            for item in ledger['active'].values():
                usage=item.get('usage',{})
                outstanding_bytes+=max(0,item.get('reserved_bytes',0)-usage.get('allocated_bytes',0))
                outstanding_inodes+=max(0,item.get('reserved_entries',0)-usage.get('entries',0))
            for item in ledger['active'].values():
                claim=item.get('claim',{});kind=claim.get('model_kind')
                if kind in KINDS and claim.get('endpoint_generation') in ready[kind]:
                    busy[kind].add(claim.get('logical_service'))
                    models[kind]['owned_documents']=models[kind].get('owned_documents',0)+1
            admitted+=len(ledger['active'])+ledger.get('released_documents',0)
            durable+=ControlState(Path(root)).snapshot()['documents'].get('complete',0)
            for unit in list_units(Path(root)):
                logical=HistoricalUnitState(Path(root),unit.unit_id).refill_snapshot()
                if logical['compacted']:continue
                record_capacity(root, unit.unit_id, logical['models'])
                states=logical['states']
                durable+=sum(row.get('state')=='complete' for row in states.values())
                root_remaining |= bool(logical['workable']) or not logical['committed'] or bool(logical['unpublished_segments'])
                for d in logical['workable']:
                    row=states.get(d['document_id'],{})
                    if row.get('execution_route')=='long' and row.get('stage')!='extracted' and not ledger['active'].get(d['document_id'],{}).get('claim'):
                        long_documents.append(dict(root=root,unit=unit.unit_id,document_id=d['document_id'],required_seconds=row.get('required_seconds'),failures=row.get('failures',0)))
                cpu_supply |= any(states.get(d['document_id'],{}).get('execution_route')!='long' and states.get(d['document_id'],{}).get('stage')!='extracted' and states.get(d['document_id'],{}).get('state')!='complete' for d in logical['workable'])
                for kind in KINDS:
                    for result in logical['models'][kind]['results']:
                        finished=result.get('finished_epoch',0)
                        if result.get('final') is True and now-120<=finished<=now+5:
                            identity=hashlib.sha256(f'{root}|{unit.unit_id}|{kind}|{result["key"]}|{finished}'.encode()).hexdigest()
                            epochs[kind][identity]=finished
                    done={r['key'] for r in logical['models'][kind]['results'] if r.get('final') is True}
                    pending=[r for r in logical['models'][kind]['tasks'] if r['key'] not in done
                             and states.get(r['doc'],{}).get('stage')=='extracted'
                             and states.get(r['doc'],{}).get('state')!='complete'
                             and not ledger['active'].get(r['doc'],{}).get('claim')]
                    models[kind]['queue']+=len(pending)
                    models[kind]['parallel_documents']+=len({r['doc'] for r in pending})
                    models[kind]['oldest_age']=max(models[kind]['oldest_age'],max((max(0,now-max(r.get('created_epoch',now),ledger['active'].get(r['doc'],{}).get('runnable_epoch',states.get(r['doc'],{}).get('epoch',now)))) for r in pending),default=0))
            # Remaining source plans can exist without materialized units.
            from generation_plan import planning_snapshot
            unplanned=planning_snapshot(Path(root))['unmaterialized_documents']>0
            root_remaining |= unplanned;cpu_supply |= unplanned
            root_supply[root]=cpu_supply;root_remaining_map[root]=root_remaining;remaining |= root_remaining
            if root_remaining:
                owned=s.get('support_jobs',{}).get('support-'+Path(root).name,{})
                clients_safe &= (consumers.get('job_id')==owned.get('job_id') and
                    0<=time.time()-consumers.get('timestamp',0)<=20 and wanted<=set(consumers.get('roles',[])))
        counter_read_start=time.time()
        for root in self.roots:
            generation,counts=capacity_snapshot(root)
            counter_generations.append((root,generation))
            for kind in KINDS:
                for field in ('created','finals'):counter_totals[kind][field]+=counts[kind][field]
                counter_totals[kind]['counter_valid'] &= counts[kind]['counter_valid']
                counter_totals[kind]['counter_diagnostics'].extend(str(root)+':'+reason for reason in counts[kind]['counter_diagnostics'])
        for k in KINDS:
            models[k]['busy_replicas']=len(busy[k])
            models[k]['finals_per_min']=sum(now-60<=t<=now+5 for t in epochs[k].values())
        counter_at=time.time()
        for k in KINDS:
            models[k].update(counter_totals[k],observed_at=counter_at,observation_span_seconds=counter_at-counter_read_start,
                source_generation=counter_generations)
        jobs=self.jobs(s)
        memories=[j['memory']['current'] for j in jobs.values() if j['state']=='RUNNING' and 'current' in j['memory'] and -1<=time.time()-j['memory'].get('timestamp',0)<=10]
        fs=os.statvfs(self.roots[0]);free=sum(r['schedulable_free_lanes'] for r in resources.values())
        live=sum(j['state'] not in DEAD_STATES for j in jobs.values())
        # Leave room for already-reserved writes and a full 24-PDF admission
        # burst per new lane. Storage is independent of allocation RAM.
        cfg=s['config'];workers=cfg['workers']
        storage_cap=max(0,(fs.f_bavail*fs.f_frsize-cfg['floor_bytes']-outstanding_bytes)//max(1,workers*reserve_bytes))
        inode_cap=max(0,(fs.f_favail-cfg['floor_inodes']-outstanding_inodes)//max(1,workers*reserve_inodes))
        return dict(valid=True,timestamp=now,deployment=s['deployment'],ready=ready,models=models,jobs=jobs,
                    storage=dict(free_bytes=fs.f_bavail*fs.f_frsize,free_inodes=fs.f_favail),
                    storage_lane_cap=min(104,storage_cap),inode_lane_cap=min(104,inode_cap),
                    outstanding_reserved_bytes=outstanding_bytes,outstanding_reserved_inodes=outstanding_inodes,
                    cpu_schedulable=min(104,free+live),schedulable_free_lanes=free,
                    gpu_available=resources['gpsc7']['gpu_available'],cpu_supply=free>0,
                    long_documents=long_documents,root_work_remaining=root_remaining_map,root_cpu_supply=root_supply,clients_safe=clients_safe,work_remaining=remaining,durable_pdfs=durable,admitted_pdfs=admitted,
                    charged_memory_sum=sum(memories),charged_memory_max=max(memories,default=0),resources=resources)

    def recover_intents(self,s):
        """Read both live and accounting state; an absent result never retries blindly."""
        for lane in [*s['lanes'].values(),*s.get('long_jobs',{}).values()]:
            if not lane.get('submission_uncertain'):continue
            now=time.time()
            if now<lane.get('next_recovery',0):continue
            attempt=lane.get('recovery_attempts',0)+1;lane['recovery_attempts']=attempt
            lane['next_recovery']=now+min(300,10*2**min(attempt-1,5))
            found=set()
            since=time.strftime('%Y-%m-%dT%H:%M:%S',time.gmtime(lane['submission_started']-60))
            for cluster in CLUSTERS:
                for argv in ([ 'sacct','-M',cluster,'-X','-n','-P','--name='+lane['submission_name'],'-S',since,'--format=JobIDRaw,User,JobName%100'],
                             ['squeue','-M',cluster,'-h','-u',getpass.getuser(),'-n',lane['submission_name'],'-o','%i|%u|%j']):
                    p=command(argv)
                    for line in p.stdout.splitlines():
                        f=line.split('|')
                        if len(f)>=3 and f[0].isdigit() and f[1:3]==[getpass.getuser(),lane['submission_name']]:found.add((cluster,f[0]))
            if len(found)>1:raise RuntimeError('Duplicate CPU submission identity')
            if found:
                lane['cluster'],lane['job_id']=next(iter(found));lane['submission_uncertain']=False;lane.pop('needs_guidance',None);lane.pop('needs_guidance',None)
                append(self.directory/'incident-log.jsonl',dict(event='authority_recovery',lane=lane['submission_name'],job_id=lane['job_id'],timestamp=time.time()))
            elif attempt>=5 and now-lane['submission_started']>=300 and not lane.get('needs_guidance'):
                lane['needs_guidance']=True
                append(self.directory/'incident-log.jsonl',dict(timestamp=now,event='submission_authority_unresolved',category='E',
                    submission=lane['submission_name'],decision='Resolve accepted-job identity before allowing further CPU admission; never blindly resubmit'))

    def allocate(self,s,count,persist):
        roots=[r for r in self.roots if s.get('root_cpu_supply',{}).get(r,True)]
        if not roots:return
        for _ in range(count):
            # Never replace a live/draining/unknown generation. LOST requires proven terminal allocation.
            reusable=next(((n,l) for n,l in s['lanes'].items() if l['status'] in ('LOST','RETIRED') and l.get('scheduler_state') in DEAD_STATES and l['root'] in roots),None)
            if reusable:
                name,old=reusable;generation=old['generation']+1;root=old['root']
            else:
                i=len(s['lanes'])
                root=min(roots,key=lambda r:(sum(l['root']==r and l['status'] not in ('LOST','RETIRED') for l in s['lanes'].values()),r))
                name=f'P{self.roots.index(root)}-L{i}';generation=1
            job_name=f'ocr-{s["deployment"]}-{name}-g{generation}-{uuid.uuid4().hex[:8]}'
            lane=dict(root=root,generation=generation,status='PAUSED',scheduler_state='UNKNOWN',
                      lane_hint=old.get('lane_hint') if reusable else i,
                      submission_name=job_name,submission_started=time.time(),submission_uncertain=True)
            s['lanes'][name]=lane;persist()
            argv=['sbatch','--parsable','--clusters='+','.join(CLUSTERS),'--partition=standard','--account=ssc_dsai',
                  '--qos=low','--nodes=1','--ntasks=1','--cpus-per-task=40','--mem=144000M','--time=04:00:00','--no-requeue',
                  '--signal=B:TERM@120','--job-name='+job_name,
                  '--comment=image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04',
                  '--output='+str(self.directory/'slurm'/'%x-%j.out'),'--error='+str(self.directory/'slurm'/'%x-%j.err'),
                  '--export=ALL,PROJECT_ROOT='+str(self.project)+',OCR_CONTROLLER='+str(self.directory)+',OCR_LANE_ID='+name+
                    ',OCR_LANE_GENERATION='+str(generation)+',OCR_LANE_HINT='+str(lane.get('lane_hint') if lane.get('lane_hint') is not None else '')+
                    ',S1_CPU_LANE_HINT=,OCR_EXECUTION_CLASS=normal,OCR_JOB_WALL_SECONDS=14400,S1_ROOT='+root+',MODEL_SERVICES_ROOT='+str(self.services),
                  str(self.project/'slurm/s1/run_elastic_lane.sh')]
            try:
                p=command(argv);f=p.stdout.strip().split(';')
                if len(f)!=2 or not f[0].isdigit() or f[1] not in CLUSTERS:raise ValueError('Ambiguous CPU sbatch acknowledgement')
                lane.update(job_id=f[0],cluster=f[1],submission_uncertain=False);persist()
            except subprocess.CalledProcessError as exc:
                # Nonzero does not prove rejection after a controller/network failure.
                append(self.directory/'incident-log.jsonl',dict(event='submission_uncertain',timestamp=time.time(),error=str(exc)))
                persist();break
            except (OSError,ValueError,subprocess.TimeoutExpired) as exc:
                append(self.directory/'incident-log.jsonl',dict(event='submission_uncertain',timestamp=time.time(),error=str(exc)))
                persist();break

    def submit_long(self,s,persist):
        """One isolated long job per root; normal lane admission remains separate."""
        from work_units import WorkUnit,DEFAULT_MAX_ATTEMPTS
        from resource_admission import Admission
        owned=s.setdefault('long_jobs',{})
        locators={ (x['root'],x['unit'],x['document_id']):x for x in [*(self.reconciliation or {}).get('long_documents',[]),*self.long_candidates]}
        for item in locators.values():
            key=hashlib.sha256((item['root']+'|'+item['unit']+'|'+item['document_id']).encode()).hexdigest()[:20]
            old=owned.get('long-'+key)
            if old and (old.get('submission_uncertain') or old.get('allocation_exhausted')):continue
            if old and old.get('scheduler_state') not in DEAD_STATES:continue
            unit=WorkUnit(Path(item['root']),item['unit']);current=unit.states().get(item['document_id'],{})
            if current.get('stage')=='extracted' or current.get('state') in ('complete','execution_exhausted') or item['document_id'] not in {d['document_id'] for d in unit.workable()}:
                from long_execution import remove_route
                remove_route(unit,item['document_id']);continue
            attempts=old.get('attempt',0) if old else 0
            starts=[];history=list(old.get('allocation_history',[])) if old else []
            if old and old.get('attempt_accounting_version')==2:
                from long_execution import execution_starts
                starts=execution_starts(unit.root,unit.unit_id,item['document_id'])
                finished=read(self.directory/'lanes'/('long-'+key+'.finished.json'),{})
                if finished.get('job_id')==old.get('job_id') and finished.get('generation')==old['generation']:
                    old['launch_diagnostic']=finished.get('launch_diagnostic')
                    old['failure_category']=finished.get('failure_category')
                old['document_processing_attempts']=len(starts)
                if not any(x.get('job_id')==old.get('job_id') for x in history):
                    history.append({k:old.get(k) for k in ('job_id','generation','attempt','scheduler_state','failure_category','launch_diagnostic')})
            if attempts>=DEFAULT_MAX_ATTEMPTS:
                document=next(d for d in unit.documents() if d['document_id']==item['document_id'])
                with Admission(unit.root).claim(unit,document,'execution_recovery'):
                    if unit.states().get(item['document_id'],{}).get('stage')!='extracted':
                        # Preserve the accepted allocation cap and legacy records.
                        # A known pre-extraction launch failure consumes allocation
                        # budget, not a nonexistent document processing opportunity.
                        unstarted=attempts-len({x.get('job_id') for x in starts})
                        if old.get('attempt_accounting_version')==2 and unstarted>0 and len(starts)<DEFAULT_MAX_ATTEMPTS:
                            category='PIPELINE_BUG' if any(x.get('failure_category')=='PIPELINE_BUG' for x in history) else 'INFRASTRUCTURE_LAUNCH_FAILURE'
                            unit.record(item['document_id'],'resource_paused',stage='long_launch_exhausted',execution_route='long',
                                failure_category=category,error='Bounded long allocation launch budget exhausted; document processing budget not exhausted',
                                long_attempts=attempts,document_processing_attempts=len(starts),allocation_history=history)
                        else:
                            unit.record(item['document_id'],'execution_exhausted',stage='long_execution',failure_category='TRANSIENT_INFRASTRUCTURE',error='Long allocation attempts exhausted',long_attempts=attempts,
                                        document_processing_attempts=len(starts) if old.get('attempt_accounting_version')==2 else None,allocation_history=history)
                old['allocation_exhausted']=True;old['allocation_history']=history;persist()
                from long_execution import remove_route
                remove_route(unit,item['document_id'])
                continue
            if any(l['root']==item['root'] and l.get('scheduler_state') not in DEAD_STATES for l in owned.values()):continue
            name='long-'+key;generation=attempts+1;job_name=f"ocr-{s['deployment']}-{name}-g{generation}-{uuid.uuid4().hex[:8]}"
            lane=dict(root=item['root'],unit=item['unit'],document_id=item['document_id'],generation=generation,attempt=generation,
                      status='PAUSED',scheduler_state='UNKNOWN',submission_name=job_name,submission_started=time.time(),submission_uncertain=True,
                      attempt_accounting_version=2,allocation_attempts=generation,document_processing_attempts=len(starts),allocation_history=history)
            owned[name]=lane;persist()
            argv=['sbatch','--parsable','--clusters='+','.join(CLUSTERS),'--partition=standard','--account=ssc_dsai','--qos=low',
                '--nodes=1','--ntasks=1','--cpus-per-task=40','--mem=144000M','--time=48:00:00','--no-requeue','--signal=B:TERM@120',
                '--job-name='+job_name,'--comment=image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04',
                '--output='+str(self.directory/'slurm'/'%x-%j.out'),'--error='+str(self.directory/'slurm'/'%x-%j.err'),
                '--export=ALL,PROJECT_ROOT='+str(self.project)+',OCR_CONTROLLER='+str(self.directory)+',OCR_LANE_ID='+name+
                ',OCR_LANE_GENERATION='+str(generation)+',S1_ROOT='+item['root']+',MODEL_SERVICES_ROOT='+str(self.services)+
                ',OCR_LANE_HINT=,S1_CPU_LANE_HINT=,OCR_ONLY_DOCUMENT='+item['document_id']+',OCR_EXECUTION_CLASS=long,OCR_JOB_WALL_SECONDS=172800,REFILL_BUDGET_SECONDS=172400',
                str(self.project/'slurm/s1/run_elastic_lane.sh')]
            try:
                value=command(argv).stdout.strip().split(';')
                if len(value)!=2 or not value[0].isdigit() or value[1] not in CLUSTERS:raise ValueError('Ambiguous long-job acknowledgement')
                lane.update(job_id=value[0],cluster=value[1],submission_uncertain=False);persist()
            except (OSError,ValueError,subprocess.SubprocessError) as error:
                lane['submission_error']=repr(error);persist()

    def apply(self,s,actions,persist):
        self.retire_failed_startups(s,persist)
        self.ensure_support(s,persist)
        self.recover_intents(s);persist()
        self.submit_long(s,persist)
        # Desired fleet is durable intent, so a crash before publishing it cannot
        # strand a scale action. Retirement intent is reconstructed as well.
        with locked(self.services/'reconcile.lock'):
            registry=read(self.services/'services.json')
            if registry['deployment']!=s['deployment']:raise PermissionError('GPU deployment changed')
            registry['desired']=dict(s['desired_gpu'])
            for slot in registry['slots'].values():
                if slot['replica']>=s['desired_gpu'][slot['kind']]:
                    slot.setdefault('retiring_since',time.time());slot['retiring']=True
            atomic(self.services/'services.json',registry)
        self.retire_services(s)
        if any(l.get('submission_uncertain') for l in s['lanes'].values()):return
        for action in actions:
            if action['action']=='allocate_cpu':self.allocate(s,action['count'],persist)
            elif action['action']=='desired_gpu':
                with locked(self.services/'reconcile.lock'):
                    registry=read(self.services/'services.json')
                    if registry['deployment']!=s['deployment']:raise PermissionError('GPU deployment changed')
                    registry['desired']=action['desired'];atomic(self.services/'services.json',registry)
            elif action['action']=='retire_gpu':
                with locked(self.services/'reconcile.lock'):
                    registry=read(self.services/'services.json')
                    if registry['deployment']!=s['deployment']:raise PermissionError('GPU deployment changed')
                    slot=registry['slots'].get(f'{action["kind"]}-{action["replica"]}')
                    if slot is None:continue
                    slot['retiring']=True;slot['retiring_since']=time.time()
                    registry['desired']=s['desired_gpu'];atomic(self.services/'services.json',registry)
            # drain is consumed by lane admission. Never scancel a running PDF.


    def retire_failed_startups(self,s,persist):
        # Only generations that have NEVER been admitted can be cancelled for
        # missing startup telemetry. Established lanes use graceful drain only.
        for lane in s['lanes'].values():
            if not lane.get('startup_retirement_due') or lane.get('startup_retirement_requested'):continue
            if lane.get('memory_ready_at') is not None or lane.get('admission_ever_granted'):
                lane.pop('startup_retirement_due',None);persist();continue
            if not lane.get('job_id') or lane.get('submission_uncertain'):continue
            output=command(['squeue','-M',lane['cluster'],'-h','-j',lane['job_id'],'-o','%i|%u|%j|%T']).stdout
            for line in output.splitlines():
                fields=line.split('|')
                if fields[:3]!=[lane['job_id'],getpass.getuser(),lane['submission_name']]:raise PermissionError('Startup retirement ownership mismatch')
                command(['scancel','-M',lane['cluster'],lane['job_id']])
            lane.update(status='DRAINING',startup_retirement_requested=time.time());persist()


    def ensure_support(self,s,persist):
        """One owned Slurm consumer/downstream allocation per root, recovered by name."""
        support=s.setdefault('support_jobs',{})
        self.recover_intents(dict(lanes=support));persist()
        if any(l.get('submission_uncertain') for l in support.values()):return
        now=time.time()
        for index,root in enumerate(self.roots):
            key='support-'+Path(root).name;old=support.get(key)
            if old and old.get('job_id'):
                if now-old.get('last_query',0)<30:continue
                p=command(['sacct','-M',old['cluster'],'-j',old['job_id'],'-X','-n','-P','--format=JobIDRaw,User,JobName%100,State'])
                rows=[line.split('|') for line in p.stdout.splitlines()]
                rows=[r for r in rows if len(r)>=4 and r[0]==old['job_id']]
                live=command(['squeue','-M',old['cluster'],'-h','-u',getpass.getuser(),'-n',old['submission_name'],'-o','%i|%u|%j|%T'])
                current=[line.split('|') for line in live.stdout.splitlines()]
                current=[r for r in current if len(r)>=4 and r[0]==old['job_id']]
                if current:rows=current
                old['last_query']=now
                if not rows:continue
                r=rows[-1]
                if r[1]!=getpass.getuser() or r[2]!=old['submission_name']:raise PermissionError('Support job ownership mismatch')
                status=r[3].split()[0].split('+')[0]
                if status not in DEAD_STATES:
                    old.pop('dead_since',None);continue
                old.setdefault('dead_since',now)
                if now-old['dead_since']<30:continue
                # A terminal cohort needs no replacement consumers.
                from pipeline_refill import work_view
                if work_view(Path(root))['terminal']:continue
            if (self.directory/'DRAIN').exists() and not old:continue
            generation=old['generation']+1 if old else 1
            name=f'ocr-{s["deployment"]}-{key}-g{generation}-{uuid.uuid4().hex[:8]}'
            lane=dict(root=root,generation=generation,status='SUPPORT',submission_name=name,
                      submission_started=now,submission_uncertain=True)
            support[key]=lane;persist()
            argv=['sbatch','--parsable','--clusters='+','.join(CLUSTERS),'--partition=standard','--account=ssc_dsai','--qos=low',
                  '--nodes=1','--ntasks=1','--cpus-per-task=8','--mem=64G','--time=04:00:00','--no-requeue',
                  '--job-name='+name,'--comment=image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04',
                  '--output='+str(self.directory/'slurm'/'%x-%j.out'),'--error='+str(self.directory/'slurm'/'%x-%j.err'),
                  '--export=ALL,PROJECT_ROOT='+str(self.project)+',OCR_CONTROLLER='+str(self.directory)+',S1_ROOT='+root+
                    ',MODEL_SERVICES_ROOT='+str(self.services),str(self.project/'slurm/s1/run_elastic_consumers.sh')]
            try:
                p=command(argv);f=p.stdout.strip().split(';')
                if len(f)!=2 or not f[0].isdigit() or f[1] not in CLUSTERS:raise ValueError('Ambiguous support sbatch acknowledgement')
                lane.update(job_id=f[0],cluster=f[1],submission_uncertain=False);persist()
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                append(self.directory/'incident-log.jsonl',dict(event='support_submission_uncertain',timestamp=now,error=repr(exc),category='B'))
                persist();return


    def retire_services(self,s):
        # First remove from discovery, then allow all generation-bound claims to
        # drain. Never cancel an endpoint merely to rebalance a healthy mix.
        from resource_admission import Admission
        registry=read(self.services/'services.json')
        for logical,slot in registry['slots'].items():
            if not slot.get('retiring') or time.time()-slot['retiring_since']<30 or slot.get('retired'):continue
            busy=False
            for root in self.roots:
                ledger=Admission(Path(root)).read_state()
                busy |= any(x.get('claim',{}).get('logical_service')==logical for x in ledger['active'].values())
            if busy:continue
            record=read(self.services/slot['kind']/f'replica-{slot["replica"]}'/'state.json',{})
            if record.get('deployment')!=s['deployment'] or record.get('job_id')!=slot.get('job_id'):continue
            # Recheck scheduler ownership immediately before cancellation.
            from model_services import scheduler
            job=scheduler([slot['job_id']]).get(slot['job_id'])
            if not job or job['user']!=getpass.getuser() or job['name']!=slot['name']:continue
            if job['state'] not in DEAD_STATES:command(['scancel','-M','gpsc7',slot['job_id']])
            with locked(self.services/'reconcile.lock'):
                current=read(self.services/'services.json')
                if current['slots'][logical].get('job_id')==slot['job_id']:
                    current['slots'][logical]['retired']=True;atomic(self.services/'services.json',current)


def run(directory,services,project,roots,config,budget,*,mutate=False):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True);(directory/'slurm').mkdir(exist_ok=True)
    stop=threading.Event()
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stop.set())
    with deployment_lease(services) as token:
        registry=read(Path(services)/'services.json')
        if not registry or registry['user']!=getpass.getuser():raise PermissionError('Owned deployment registry required')
        state_path=directory/'controller-state.json';s=read(state_path)
        restart=s is not None
        if not s:s=initial(directory.name,registry['deployment'],config)
        if s['deployment']!=registry['deployment']:raise ValueError('Deployment changed on restart')
        s['owner_token']=token;s['controller_pid']=os.getpid()
        # Freeze durable desired state to actual registered fleet on first adoption.
        if not restart:
            s['desired_gpu']=dict(registry['desired'])
            s['retained_gpu']=dict(registry['desired'])
        if sum(s['desired_gpu'].values())>config.max_gpus:raise ValueError('Existing fleet exceeds configured cap')
        if mutate:
            for root in roots:bind_root(root,state_path,s['run_id'],s['deployment'])
        adapter=Slurm(directory,project,services,roots,s['run_id'])
        if config.mode!='elastic':raise ValueError('Use existing fixed commissioning harness for fixed mode')
        policy=Policy(s,config);deadline=time.monotonic()+budget
        append(directory/'incident-log.jsonl',dict(timestamp=time.time(),event='controller_restart' if restart else 'controller_start',mutate=mutate))
        last_history=0
        def persist():atomic(state_path,s)
        persist()
        try:
            while not stop.is_set() and time.monotonic()<deadline:
                start=time.monotonic();now=time.time()
                try:
                    adapter.schedule_reconciliation(s,now)
                    obs=adapter.collect(s,now)
                    obs['authority_uncertain']=any(l.get('needs_guidance') for group in (s['lanes'],s.get('support_jobs',{}),s.get('long_jobs',{})) for l in group.values())
                    mask=read(directory/'health-mask.json')
                    if mask and 0<=now-mask.get('timestamp',0)<=300:
                        for k in KINDS:
                            n=mask.get(k,len(obs['ready'][k]))
                            if type(n) is not int or n<0:raise ValueError('Invalid reduction-only health mask')
                            obs['ready'][k]=obs['ready'][k][:n]
                        obs['health_mask']=True
                    if (directory/'DRAIN').exists():
                        obs['shutdown_requested']=True
                        for lane in s['lanes'].values():
                            if lane['status'] not in ('LOST','RETIRED'):lane['status']='DRAINING'
                        obs['cpu_schedulable']=0
                        obs['schedulable_free_lanes']=0
                        obs['gpu_available']=0
                except PermissionError as exc:
                    append(directory/'incident-log.jsonl',dict(timestamp=now,event='ownership_fault',error=repr(exc),category='D'))
                    raise
                except (OSError,ValueError,subprocess.SubprocessError) as exc:
                    obs=dict(valid=False,timestamp=now,deployment=s['deployment'])
                    append(directory/'incident-log.jsonl',dict(timestamp=now,event='infrastructure_query_failure',error=repr(exc),category='B'))
                actions=policy.step(obs,now);persist()
                for ev in s['events']:append(directory/'incident-log.jsonl',ev)
                if s.get('capacity_decision'):append(directory/'capacity-decisions.jsonl',s['capacity_decision'])
                prior=s.get('throughput_observation');rates={}
                if obs.get('valid'):
                    counter_time=obs.get('reconciled_at',obs['timestamp'])
                    if prior and counter_time>prior['timestamp']:
                        for field in ('durable_pdfs','admitted_pdfs'):
                            delta=obs[field]-prior[field]
                            rates[field+'_per_min']=max(0,delta)*60/(counter_time-prior['timestamp'])
                    s['throughput_observation']=dict(timestamp=counter_time,durable_pdfs=obs['durable_pdfs'],admitted_pdfs=obs['admitted_pdfs'])
                append(directory/'telemetry.jsonl',dict(timestamp=now,valid=obs.get('valid',False),ready={k:len(s['ready'].get(k,[])) for k in KINDS},desired=s['desired_gpu'],
                    allocated=s.get('allocated',0),active=s.get('active',0),paused=s.get('paused',0),draining=s.get('draining',0),
                    decision=s.get('capacity_decision'),rates=s['rates'],throughput=rates,models=obs.get('models'),client_readiness=obs.get('client_readiness'),storage=obs.get('storage'),durable_pdfs=obs.get('durable_pdfs'),admitted_pdfs=obs.get('admitted_pdfs'),
                    memory_sum=obs.get('charged_memory_sum'),memory_max=obs.get('charged_memory_max'),actions=actions,reason=s.get('scale_reason'),fleet_memory=s.get('fleet_memory'),effective_supply=s.get('effective_supply'),healthy_productive_lanes=s.get('healthy_productive_lanes'),memory_throttled_lanes=s.get('memory_throttled_lanes'),healthy_capacity_deficit=s.get('healthy_capacity_deficit'),paused_allocation_overhead=s.get('paused_allocation_overhead'),allocation_overhead_budget=s.get('allocation_overhead_budget'),lane_state_counts=s.get('lane_state_counts'),scale_up_blockers=s.get('scale_up_blockers'),provisioning_deficit=s.get('provisioning_deficit'),admission_blockers=s.get('admission_blockers'),cpu_scale_decision=s.get('cpu_scale_decision'),health_mask=obs.get('health_mask',False)))
                if now-last_history>=300 and obs.get('valid'):
                    append(directory/'resource-history.jsonl',dict(timestamp=now,clusters=obs['resources'],ready=obs['ready'],active=s.get('active',0),durable_pdfs=obs['durable_pdfs']))
                    last_history=now
                if mutate and obs.get('valid'):
                    try:adapter.apply(s,actions,persist)
                    except PermissionError:raise
                    except (subprocess.SubprocessError,RuntimeError) as exc:
                        append(directory/'incident-log.jsonl',dict(timestamp=now,event='scheduler_action_retry',error=repr(exc),category='B'))
                stop.wait(max(0,config.fast_seconds-(time.monotonic()-start)))
        finally:
            # Preserve services and durable claims. Exit closes all new CPU admissions.
            for l in s['lanes'].values():
                if l['status'] not in ('LOST','RETIRED'):l['status']='DRAINING'
            s['observed_at']=0;s['controller_stopped_at']=time.time();persist()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True);p.add_argument('--services',type=Path,required=True)
    p.add_argument('--project',type=Path,default=FINAL.parents[3]);p.add_argument('--root',type=Path,action='append',required=True)
    p.add_argument('--policy',type=Path);p.add_argument('--budget-seconds',type=float,default=900)
    p.add_argument('--apply',action='store_true',help='Reconcile CPU allocations and admission (default is read-only observation)')
    a=p.parse_args();config=Config(**read(a.policy)) if a.policy else Config(max_gpus=16,max_lanes=40)
    if a.budget_seconds<=0:raise ValueError('Positive runtime budget required')
    run(a.directory,a.services,a.project.resolve(),a.root,config,a.budget_seconds,mutate=a.apply)


if __name__=='__main__':main()
