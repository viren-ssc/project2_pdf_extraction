"""Node-local lane observations. No document authority or shared-filesystem I/O."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import threading
import time

_mutex = threading.Lock()


def observe(event, document=None, phase=None):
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
                state['active'][document] = dict(started=now, phase='preparing', extracted=False)
                state['admitted'] += 1
            elif event == 'release':
                state['active'].pop(document, None)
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
        state['inflight'] = len(active)
        state['oldest_claim'] = min((x['started'] for x in active.values()), default=None)
        return state
    except (OSError, ValueError, KeyError, TypeError):
        return dict(available=False, inflight=0)
