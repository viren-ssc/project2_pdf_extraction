"""Bounded, resubmittable stage refill using production CLI and durable state.

Run independent CPU lanes, one model lane per resident endpoint, and one
downstream lane. This command never submits jobs, starts servers or stores
scheduler state. JSONL stdout is the durable Slurm invocation/pass record.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import uuid

from resource_admission import Admission
from work_units import list_units, owner_is_alive
from control_state import HistoricalUnitState

CLI = Path(__file__).with_name('warc_pipeline.py')


def work_view(root):
    """Read bounded queues and refresh configured admission pressure, without census."""
    from generation_plan import planning_snapshot
    from control_state import ControlState
    state = Admission(root).snapshot()
    planning = planning_snapshot(root)
    control = ControlState(root).snapshot()
    owners = {}
    def busy(doc):
        claim = state['active'].get(doc, {}).get('claim')
        if not claim: return False
        owner = claim['owner']
        if owner not in owners: owners[owner] = owner_is_alive(owner)
        return owners[owner]
    totals = dict(cpu=planning['unmaterialized_documents'], committed=0,
                  extracted=0, final_tasks=0, nonterminal_units=planning['unmaterialized_units'],
                  commit_ready=0, terminal_units=0, unpublished_segments=0)
    backlog = {kind:dict(total_tasks=0,runnable_tasks=0,runnable_documents=0,owned_documents=0)
               for kind in ('chandra','granite')}
    for unit in list_units(root):
        logical = HistoricalUnitState(root, unit.unit_id).refill_snapshot()
        if logical['compacted']:
            continue
        states = logical['states']
        terminal = logical['committed']
        totals['terminal_units'] += terminal
        totals['nonterminal_units'] += not terminal
        pending = {}
        for kind in backlog:
            done = {r['key']:r for r in logical['models'][kind]['results']}
            totals['final_tasks'] += sum(r.get('final') is True for r in done.values())
            groups = {}
            for task in logical['models'][kind]['tasks']:
                if states.get(task['doc'],{}).get('state')=='complete':continue
                if done.get(task['key'],{}).get('final') is not True:
                    groups.setdefault(task['doc'],set()).add(task['key'])
                    pending.setdefault(task['doc'],set()).add(task['key'])
            backlog[kind]['total_tasks'] += sum(map(len,groups.values()))
            if not terminal:
                runnable={doc:keys for doc,keys in groups.items() if states.get(doc,{}).get('stage')=='extracted' and not busy(doc)}
                backlog[kind]['runnable_documents'] += len(runnable)
                backlog[kind]['runnable_tasks'] += sum(map(len,runnable.values()))
                backlog[kind]['owned_documents'] += sum(busy(doc) for doc in groups)
        for doc,entry in states.items():
            totals['committed'] += entry.get('state')=='complete'
            totals['extracted'] += entry.get('state')=='complete' or entry.get('stage')=='extracted'
        for document in logical['workable']:
            doc=document['document_id'];entry=states.get(doc,{})
            extracted = entry.get('state')=='running' and entry.get('stage')=='extracted'
            if extracted:
                totals['commit_ready'] += not pending.get(doc) and not busy(doc)
            elif not busy(doc): totals['cpu'] += 1
        if not terminal and not logical['workable']:totals['commit_ready'] += 1
        totals['unpublished_segments'] += logical['unpublished_segments']
    live_claims=sum(busy(doc) for doc in state['active'])
    cpu_claims=sum(busy(doc) and item.get('claim',{}).get('role')=='cpu_processing'
                   for doc,item in state['active'].items())
    model_claims=[dict(document=doc,unit=item['unit_id'],**item['claim'])
                  for doc,item in state['active'].items()
                  if busy(doc) and item.get('claim',{}).get('role')=='model_running']
    terminal = (totals['nonterminal_units']==0 and not state['active'] and
                totals['unpublished_segments']==0 and control['backlog']==0 and
                control['cleanup_pending']==0 and not state['units'])
    model_pressure = Admission(root).refresh_model_pressure({k:v['runnable_tasks'] for k,v in backlog.items()})
    return dict(**totals,models=backlog,model_pressure=model_pressure,live_claims=live_claims,
                cpu_claims=cpu_claims,model_claims=model_claims,
                active_documents=len(state['active']),published_shards=state.get('published_shards',0),
                compacted_units=control['compacted_units'],compaction_backlog=control['backlog'],
                cleanup_pending=control['cleanup_pending'],terminal=terminal)


def commands(args, view):
    prefix=[args.python,str(CLI),'--root',str(args.root)]
    selected=['--unit',*args.unit] if args.unit else []
    if args.role=='cpu':
        return [prefix+['cpu',*selected,'--workers',str(args.workers),'--capacity-wait','0']] if view['cpu'] else []
    if args.role=='models':
        service = []
        if getattr(args, 'service_root', None):
            from model_services import discover
            found = [e for e in discover(args.service_root, args.kind) if e.record['replica'] == args.replica]
            if not found: return []
            blocked = Admission(args.root).read_state().get('model_endpoint_losses', {}).get(found[0].record['logical_service'], {})
            if blocked.get('generation') == found[0].record['generation'] and time.time() < blocked.get('retry_after', 0):
                return []
            args.endpoint = str(found[0])
            service = ['--service-record', str(found[0].folder/'state.json')]
        return [prefix+['models',*selected,'--kind',args.kind,'--endpoint',args.endpoint,
                        '--model-id',args.model_id,'--concurrency',str(args.chandra_concurrency if args.kind=='chandra'
                            else args.granite_concurrency)]+service] if view['models'][args.kind]['runnable_documents'] else []
    # Existing commit/publish/compact transactions remain the only authority.
    # Flush terminal units so a small staged tail cannot block rolling admission.
    return [prefix+['commit',*selected],prefix+['publish','--flush'],prefix+['compact']]


def emit(**row):
    print(json.dumps(dict(epoch=time.time(),**row)),flush=True)


def invoke(command, deadline, stop):
    """Bound a process group, including CPU extractors, by allocation wall time."""
    environment=dict(os.environ)
    if 'cpu' in command:environment['OCR_CPU_DEADLINE_EPOCH']=str(time.time()+max(0,deadline-time.monotonic()))
    child=subprocess.Popen(command,start_new_session=True,env=environment)
    try:
        while child.poll() is None:
            if stop.is_set() or time.monotonic()>=deadline:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
                return 124
            stop.wait(min(.25,max(0,deadline-time.monotonic())))
        return child.returncode
    finally:
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)


def progress(view):
    return tuple(view.get(k,0) for k in ('cpu','committed','extracted','final_tasks',
                 'nonterminal_units','published_shards','compacted_units','unpublished_segments'))


def run(args, *, snapshot=work_view, execute=invoke, sleep=time.sleep, clock=time.monotonic, stop=None):
    if args.budget_seconds<=args.stop_margin or args.interval<1 or args.max_passes<1:
        raise ValueError('Budget must exceed stop margin; interval/max passes must be positive')
    if os.environ.get('SLURM_JOB_ID') and args.role=='cpu' and args.workers != 24:
        raise ValueError('Elastic lanes require exactly 24 workers')
    if args.role=='models' and not all((args.kind,args.endpoint or getattr(args, 'service_root', None),args.model_id)):
        raise ValueError('A model lane requires kind, endpoint and model ID')
    if not all(1 <= cap <= 32 for cap in (args.chandra_concurrency,args.granite_concurrency)):
        raise ValueError('Endpoint concurrency must be in 1..32')
    from control_state import checked_run
    args.root=checked_run(args.root)
    if getattr(args, 'service_root', None):
        Admission(args.root).bind_model_services(args.service_root)
    stop=stop or threading.Event()
    invocation=uuid.uuid4().hex
    deadline=clock()+args.budget_seconds-args.stop_margin
    emit(event='refill_start',invocation=invocation,role=args.role,pid=os.getpid(),
         job=os.environ.get('SLURM_JOB_ID'),budget_seconds=args.budget_seconds)
    for number in range(1,args.max_passes+1):
        if stop.is_set() or clock()>=deadline:
            emit(event='refill_exit',invocation=invocation,reason='wall_time_or_signal');return 0
        if args.role=='cpu':
            from elastic_capacity import admission
            status=admission(Admission(args.root).read_state())
            if status in ('draining','generation_mismatch','ownership_mismatch'):
                emit(event='refill_exit',reason='elastic_'+status);return 0
            if status not in ('active','fixed'):
                stop.wait(args.interval);continue
        view=snapshot(args.root)
        emit(event='refill_status',invocation=invocation,pass_number=number,view=view)
        if view['terminal']:
            emit(event='refill_exit',invocation=invocation,reason='terminal');return 0
        eligible=commands(args,view)
        if not eligible:
            # Keep idle model lanes ready while CPU or peer claims can produce
            # later work. Never spin solely on an exhausted/nonexistent queue.
            upstream=(view['cpu'] or view.get('cpu_claims',0) or
                      view['models'][args.kind]['owned_documents']) if args.role=='models' else view['live_claims']
            if not upstream:
                emit(event='refill_exit',invocation=invocation,reason='no_runnable_work');return 0
        capacity=False
        for command in eligible:
            if stop.is_set() or clock()>=deadline:break
            emit(event='refill_pass_start',invocation=invocation,pass_number=number,command=command)
            code=execute(command,deadline,stop)
            emit(event='refill_pass_end',invocation=invocation,pass_number=number,exit_code=code)
            if code==124:
                emit(event='refill_exit',invocation=invocation,reason='wall_time_or_signal');return 0
            if code not in (0,3):return code if code>0 else 1
            capacity |= code==3
        after=snapshot(args.root)
        changed=progress(after)!=progress(view)
        if after['terminal']:
            emit(event='refill_exit',invocation=invocation,reason='terminal');return 0
        if not changed:
            if not (after['cpu'] or after['live_claims'] or after['commit_ready'] or
                    any(m['total_tasks'] for m in after['models'].values())):
                emit(event='refill_exit',invocation=invocation,reason='no_runnable_work');return 0
            # A full stalled downstream pass with no owners needs operator
            # attention; preserve capacity exit 3 rather than hide a stuck run.
            if args.role=='downstream' and not after['live_claims'] and capacity:
                emit(event='refill_exit',invocation=invocation,reason='capacity_stalled');return 3
            delay=min(args.interval,max(0,deadline-clock()))
            emit(event='refill_wait',invocation=invocation,seconds=delay,capacity=capacity)
            if sleep is time.sleep:stop.wait(delay)
            else:sleep(delay)
    emit(event='refill_exit',invocation=invocation,reason='pass_budget');return 0


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--role',choices=('cpu','models','downstream'),required=True)
    p.add_argument('--budget-seconds',type=float,required=True)
    p.add_argument('--stop-margin',type=float,default=30)
    p.add_argument('--interval',type=float,default=5)
    p.add_argument('--max-passes',type=int,default=1000)
    p.add_argument('--python',default=sys.executable)
    p.add_argument('--unit',nargs='*')
    p.add_argument('--workers',type=int,default=24)
    p.add_argument('--kind',choices=('chandra','granite'))
    p.add_argument('--endpoint')
    p.add_argument('--service-root', type=Path)
    p.add_argument('--replica', type=int, default=0)
    p.add_argument('--model-id')
    p.add_argument('--chandra-concurrency',type=int,default=1,
                   help='Maximum in-flight Chandra PDF request chains per endpoint (1..32)')
    p.add_argument('--granite-concurrency',type=int,default=1,
                   help='Maximum in-flight Granite PDF request chains per endpoint (1..32)')
    return p


def main():
    args=parser().parse_args();stop=threading.Event()
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stop.set())
    return run(args,stop=stop)


if __name__=='__main__':sys.exit(main())
