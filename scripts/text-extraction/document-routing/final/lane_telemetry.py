"""Node-local lane observations. No document authority or shared-filesystem I/O."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import threading
import time

_mutex = threading.Lock()
_process_deltas = {}


def observe(event, document=None, phase=None, **metadata):
    directory = os.environ.get('OCR_LOCAL_TELEMETRY')
    if not directory:
        return
    try:
        root = Path(directory)
        with _mutex, (root/'progress.lock').open('a+b') as lock:
            fcntl.lockf(lock, fcntl.LOCK_EX)
            path = root/'progress.json'
            state = json.loads(path.read_text()) if path.exists() else dict(
                active={}, admitted=0, inspected=0, extracted=0, last_productive=None)
            now = time.time()
            if event in ('lock', 'rewrite'):
                metrics=state.setdefault('control',dict(locks=0,rewrites=0,fsyncs=0,waits=[]))
                if event=='lock':
                    metrics['locks']+=1;metrics['waits'].append(phase)
                    metrics['waits']=metrics['waits'][-256:]
                else:
                    metrics['rewrites']+=1;metrics['fsyncs']+=2
            elif event == 'claim':
                from worker_progress import process_sample
                owner=process_sample(os.getpid())
                state['active'][document] = dict(started=now, phase='preparing', extracted=False, claim_token=metadata.get('token'),claim_owner_pid=os.getpid(),claim_owner_start=owner['process_start'])
                state['admitted'] += 1
            elif event == 'assignment' and document in state['active']:
                state['active'][document].update(metadata)
            elif event == 'release':
                state['released']=state.get('released',0)+1
                binding=state['active'].pop(document, None)
                if binding and binding.get('claim_token'):
                    worker_path=root/('worker-'+binding['claim_token']+'.json')
                    try:
                        completed=json.loads(worker_path.read_text())
                        expected={k:binding[k] for k in ('claim_token','worker_pid','worker_generation') if k in binding}
                        if all(completed.get(k)==v for k,v in expected.items()):
                            completed['released_at']=now
                            state['completed_workers']=(state.get('completed_workers',[])+[completed])[-64:]
                        worker_path.unlink(missing_ok=True)
                    except (OSError,ValueError):pass
            elif event == 'transition' and document in state['active']:
                row = state['active'][document]
                if phase == 'cpu_processing' and row['phase'] != phase:
                    state['inspected'] += 1
                if phase in ('waiting_models', 'ready_to_commit') and not row['extracted']:
                    state['extracted'] += 1
                    row['extracted'] = True
                    state['last_productive'] = now
                row['phase'] = phase
            state['timestamp'] = now
            tmp = root/f'progress.{os.getpid()}.tmp'
            tmp.write_text(json.dumps(state)); os.replace(tmp, path)
    except (OSError, ValueError, KeyError, TypeError):
        # Missing telemetry closes scale-up; it cannot alter an OCR outcome.
        return


def snapshot(directory):
    try:
        state = json.loads((Path(directory)/'progress.json').read_text())
        active = state.pop('active')
        waits=sorted(state.get('control',{}).get('waits',[]))
        state.get('control',{}).pop('waits',None)
        state['lock_wait_p95']=waits[min(len(waits)-1,int(len(waits)*.95))] if waits else None
        state['lock_wait_samples']=len(waits)
        from worker_progress import identity, process_sample, classify
        now=time.time();workers=[];seen=set();owners={}
        for doc,binding in active.items():
            token=binding.get('claim_token')
            if not token:continue
            try:
                owner_key=(binding.get('claim_owner_pid'),binding.get('claim_owner_start'))
                if owner_key not in owners:
                    holder=process_sample(owner_key[0])
                    owners[owner_key]=holder['process_start']==owner_key[1] and holder['process_state']!='Z'
                if not owners[owner_key]:continue
                row=json.loads((Path(directory)/('worker-'+token+'.json')).read_text())
                expected=dict(identity(),document_id=doc,claim_token=token)
                expected.update({k:binding[k] for k in ('worker_pid','worker_generation') if k in binding})
                if any(row.get(k)!=v for k,v in expected.items()):continue
                live=process_sample(row['worker_pid'])
                if live['process_start']!=row.get('process_start') or live['process_state']=='Z':continue
                # Observe the assigned subprocess independently of its Python GIL.
                # Parent preparation uses its own thread sampler; other dispatch
                # threads must never manufacture its forward progress.
                if 'worker_pid' in binding:
                    key=(str(directory),token,row['worker_generation'],row['worker_pid'],row['process_start'])
                    seen.add(key);previous=_process_deltas.get(key)
                    cpu_value=live['cpu_time_seconds']+live.get('children_cpu_time_seconds',0)
                    if row.get('sampler_tid'):
                        try:
                            sampler=process_sample(row['sampler_tid'],Path('/proc')/str(row['worker_pid'])/'task')
                            cpu_value=max(0,cpu_value-sampler['cpu_time_seconds'])
                        except (OSError,ValueError):cpu_value=0

                    last=row.get('last_progress_at',0)
                    if previous:
                        cpu=cpu_value-previous['cpu']
                        io=sum(max(0,live.get(k,0)-previous.get(k,0)) for k in ('io_read_bytes','io_write_bytes'))
                        if cpu>=.1 or io>=4096:
                            last=now;row['progress_evidence']='external_cpu' if cpu>=.1 else 'external_io'
                            previous=None
                        else:last=max(last,previous['last_progress_at'])
                    if previous is None:
                        _process_deltas[key]=dict(cpu=cpu_value,last_progress_at=last,
                            **{k:live.get(k,0) for k in ('io_read_bytes','io_write_bytes')})
                    else:previous['last_progress_at']=last
                    row.update(last_progress_at=last,process_observed_at=now,
                        cpu_time_seconds=live['cpu_time_seconds'],rss_bytes=live['rss_bytes'],
                        process_state=live['process_state'])
                elif not 0<=now-row.get('heartbeat_at',0)<=15:continue
                row.update(claim_owner_pid=owner_key[0],claim_owner_start=owner_key[1])
                row['classification']=classify(row,now);workers.append(row)
            except (OSError,ValueError,KeyError,TypeError):continue
        for key in list(_process_deltas):
            if key not in seen:_process_deltas.pop(key,None)
        state.update(progress_semantics_version=2,workers=workers,
            last_forward_progress_at=max((x['last_progress_at'] for x in workers),default=None))
        state['inflight'] = len(active)
        state['oldest_claim'] = min((x['started'] for x in active.values()), default=None)
        return state
    except (OSError, ValueError, KeyError, TypeError):
        return dict(available=False, inflight=0)
