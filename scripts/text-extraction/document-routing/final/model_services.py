"""Small filesystem/Slurm service registry; task authority stays in unit journals.

One durable owned slot per logical replica, one incarnation record per running
service. Registry/telemetry never authorize document/task finalization.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import getpass
import json
import os
from pathlib import Path
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

DESIRED = {'chandra': 6, 'granite': 2}
MODELS = {'chandra': 'datalab-to/chandra-ocr-2', 'granite': 'ibm-granite/granite-vision-4.1-4b'}
FRESH_SECONDS = 45
LIVE_STATES = {'RUNNING', 'PENDING', 'REQUEUED', 'REQUEUE_FED', 'REQUEUE_HOLD', 'CONFIGURING', 'COMPLETING', 'SUSPENDED', 'RESIZING', 'SIGNALING', 'STAGE_OUT'}
DEAD_STATES = {'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'PREEMPTED', 'COMPLETED', 'NODE_FAIL', 'BOOT_FAIL', 'DEADLINE', 'REVOKED'}


class ServiceLost(BaseException):
    """Infrastructure control flow; never swallowed as OCR/vision invalidity."""


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.'+path.name+'.'+uuid.uuid4().hex)
    try:
        with temporary.open('w') as f:
            json.dump(value, f); f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(temporary, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)
    finally: temporary.unlink(missing_ok=True)


def read(path, default=None):
    try: return json.loads(Path(path).read_text())
    except FileNotFoundError: return default


@contextmanager
def locked(path, blocking=True):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try: yield
        finally: fcntl.flock(f, fcntl.LOCK_UN)


def event(root, name, **fields):
    """Bounded, optional observability; its loss never cancels processing."""
    try:
        root = Path(root)
        with locked(root/'events.lock'):
            p = root/'events.jsonl'
            if p.exists() and p.stat().st_size > 16*1024*1024:
                os.replace(p, root/'events.previous.jsonl')
            with p.open('a') as f:
                f.write(json.dumps(dict(epoch=time.time(), event=name, **fields))+'\n')
    except OSError: pass


def health(endpoint, model):
    try:
        url = str(endpoint).split('/v1/', 1)[0].rstrip('/')+'/v1/models'
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=3) as response:
            return model in {item.get('id') for item in json.load(response).get('data', [])}
    except (OSError, ValueError, urllib.error.URLError): return False


def _current_record(folder, *, now=None):
    """Fail closed on absent/stale generation, scheduler loss, or owner mismatch."""
    folder = Path(folder); now = time.time() if now is None else now
    r = read(folder/'state.json')
    if not r or r.get('state') != 'READY' or not 0 <= now-r.get('last_health_at', 0) <= FRESH_SECONDS:
        return None
    root = folder.parent.parent; config = read(root/'services.json')
    if config:
        slot = config.get('slots', {}).get(r['logical_service'], {})
        s = read(root/'scheduler.json', {})
        job = s.get('jobs', {}).get(r['job_id'], {})
        if (config['deployment'] != r.get('deployment') or slot.get('job_id') != r['job_id'] or slot.get('retiring') or
                now-s.get('observed_at', 0) > 90 or job.get('state') != 'RUNNING' or
                job.get('user') != config['user'] or job.get('name') != slot.get('name') or
                job.get('node') != r['host'] or
                job.get('restart_count') != r.get('restart_count', 0)):
            return None
    return r


def current_record(folder, *, now=None):
    try: return _current_record(folder, now=now)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError): return None


def find_submission(name, user, started_at):
    """Adopt a uniquely named accepted allocation after lost sbatch acknowledgement."""
    import datetime
    since = datetime.datetime.fromtimestamp(started_at, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')
    p = subprocess.run(['sacct', '-M', 'gpsc7', '-X', '-n', '-P', '--name='+name, '-S', since,
                        '--format=JobIDRaw,User,JobName%100'], capture_output=True, text=True, timeout=30, check=True)
    jobs = set()
    for line in p.stdout.splitlines():
        parts = line.split('|')
        if len(parts) >= 3 and parts[1:3] == [user, name] and parts[0].isdigit(): jobs.add(parts[0])
    live = subprocess.run(['squeue', '-M', 'gpsc7', '-h', '-u', user, '-n', name, '-o', '%i|%u|%j'],
                           capture_output=True, text=True, timeout=30, check=True)
    for line in live.stdout.splitlines():
        parts = line.split('|')
        if len(parts) == 3 and parts[1:] == [user, name] and parts[0].isdigit(): jobs.add(parts[0])
    if len(jobs) > 1: raise ValueError('Duplicate allocations for a submission identity')
    return next(iter(jobs), None)


class Endpoint(str):
    """A generation-bound URL; never silently follows a replacement mid-request."""
    def __new__(cls, record, folder):
        value = f"http://{record['host']}:{record['port']}/v1/chat/completions"
        obj = str.__new__(cls, value); obj.record = record; obj.folder = Path(folder)
        obj.checked = 0.; obj.ok = True
        return obj

    def valid(self, force=False):
        now = time.monotonic()
        if not force and now-self.checked < 2: return self.ok
        r = current_record(self.folder)
        self.ok = bool(r and r['generation'] == self.record['generation'])
        if force and self.ok: self.ok = health(self, self.record['model_id'])
        self.checked = now
        return self.ok


def desired_fleet(config):
    desired = config.get('desired', DESIRED)
    if (set(desired) != set(DESIRED) or any(type(n) is not int or n < 0 for n in desired.values())
            or sum(desired.values()) > 48):
        raise ValueError('Invalid desired model fleet')
    return desired


def discover(root, kind):
    root = Path(root); result = []
    for folder in sorted((root/kind).glob('replica-*')):
        r = current_record(folder)
        if r and r.get('kind') == kind and r.get('model_id') == MODELS[kind]:
            result.append(Endpoint(r, folder))
    return result


@contextmanager
def endpoint_client_slot(endpoint):
    """Cross-process, cross-root transport budget, including draining requests.

    flock is tied to an independently opened descriptor, so threads and restarted
    consumers share the same eight slots. Never unlink these stable lock files.
    A lost generation fences waiters; an in-flight transport keeps its slot until
    the HTTP action actually exits, even if its caller has already been fenced.
    """
    config = read(endpoint.folder.parent.parent/'client-budget.json')
    if config is None:
        yield
        return
    if config != {'aggregate_endpoint_concurrency': 8}:
        raise ValueError('Invalid aggregate endpoint client budget')
    folder = endpoint.folder/'client-slots'
    folder.mkdir(exist_ok=True)
    held = None
    try:
        while held is None:
            if not endpoint.valid():
                raise ServiceLost('Endpoint lost while awaiting shared client slot')
            for index in range(8):
                handle = (folder/f'{index}.lock').open('a+')
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                    continue
                held = handle
                break
            if held is None:
                time.sleep(.05)
        if not endpoint.valid():
            raise ServiceLost('Endpoint lost before shared-budget dispatch')
        yield
    finally:
        if held is not None:
            held.close()


def guarded_request(endpoint, action):
    """Only the network action runs in a disposable daemon, never output writes.

    Generation loss releases the task promptly. The CLI then exits that endpoint
    pool; abandoned network threads cannot write results and die with the CLI.
    The original HTTP timeout remains unchanged.
    """
    if not isinstance(endpoint, Endpoint): return action()
    if not endpoint.valid(): raise ServiceLost('Endpoint incarnation unavailable before request')
    result = queue.Queue(maxsize=1)
    def request():
        try:
            with endpoint_client_slot(endpoint):
                value = action()
            result.put((True, value))
        except BaseException as exc: result.put((False, exc))
    threading.Thread(target=request, daemon=True, name='model-transport').start()
    while True:
        try: ok, value = result.get(timeout=1)
        except queue.Empty:
            if not endpoint.valid(): raise ServiceLost('Endpoint generation/heartbeat lost in flight')
            continue
        if ok: return value  # A returned response is a semantic attempt even at turnover.
        if isinstance(value, (OSError, urllib.error.URLError)) and not endpoint.valid(force=True):
            raise ServiceLost(f'Confirmed service loss: {value}') from value
        raise value


def serve(args):
    """Hold a per-slot process lock across startup, heartbeats and cleanup."""
    folder = args.folder; folder.mkdir(parents=True, exist_ok=True)
    generation = f"{os.environ.get('SLURM_RESTART_COUNT', '0')}-{uuid.uuid4().hex}"
    logical = f'{args.kind}-{args.replica}'; root = folder.parent.parent
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, lambda *_: stop.set())
    with locked(folder/'service.lock', blocking=False):
        state = dict(schema='model-service-1', kind=args.kind, logical_service=logical,
                     replica=args.replica, deployment=os.environ.get('SERVICE_DEPLOYMENT_ID', 'standalone'),
                     job_id=os.environ.get('SLURM_JOB_ID', 'local'), restart_count=int(os.environ.get('SLURM_RESTART_COUNT', '0')),
                     generation=generation, host=socket.gethostname(), port=args.port,
                     model_id=args.model_id, revision=args.revision, started_at=time.time(),
                     ready_at=None, last_health_at=0, state='STARTING')
        atomic(folder/'state.json', state); (folder/'endpoint.ready').unlink(missing_ok=True)
        event(root, 'service_generation', **state)
        command = args.command[1:] if args.command[:1] == ['--'] else args.command
        child = None
        try:
            with (folder/'server.log').open('a') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                deadline = time.monotonic()+args.startup_timeout
                while not stop.is_set() and child.poll() is None:
                    if health(f"http://{state['host']}:{args.port}", args.model_id):
                        state['state'] = 'READY'; state['ready_at'] = state['ready_at'] or time.time()
                        state['last_health_at'] = time.time(); atomic(folder/'state.json', state)
                        # Legacy marker is compatibility-only, not dynamic discovery authority.
                        marker = folder/'endpoint.ready'; tmp = folder/'endpoint.ready.tmp'
                        tmp.write_text(f"{state['host']}:{args.port}\t{state['job_id']}\n"); os.replace(tmp, marker)
                    elif state['state'] == 'READY':
                        state['state'] = 'LOST'; atomic(folder/'state.json', state)
                        (folder/'endpoint.ready').unlink(missing_ok=True)
                    if state['ready_at'] is None and time.monotonic() > deadline:
                        raise TimeoutError('Model startup readiness timeout')
                    stop.wait(2 if state['state'] != 'READY' else 10)
                if not stop.is_set(): raise RuntimeError(f'Model process exited: {child.poll()}')
        finally:
            # Lock prevents an old cleanup from deleting a new incarnation.
            try:
                state['state'] = 'STOPPING'; atomic(folder/'state.json', state)
                (folder/'endpoint.ready').unlink(missing_ok=True)
            finally:
                if child is not None and child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try: child.wait(timeout=20)
                    except subprocess.TimeoutExpired: os.killpg(child.pid, signal.SIGKILL); child.wait()
            state['state'] = 'LOST'; atomic(folder/'state.json', state)
            event(root, 'service_lost', logical_service=logical, generation=generation)


def scheduler(jobs):
    if not jobs: return {}
    p = subprocess.run(['sacct', '-M', 'gpsc7', '-j', ','.join(jobs), '-X', '-n', '-P',
                        '--format=JobIDRaw,User,JobName%100,State,NodeList'], capture_output=True, text=True, timeout=30, check=True)
    result = {}
    for line in p.stdout.splitlines():
        fields = line.split('|')
        if len(fields) >= 5:
            job, user, name, state, node = fields[:5]
            if job in jobs: result[job] = dict(user=user, name=name, state=state.split()[0].split('+')[0], node=node)
    # Current scheduler state takes precedence over historical PREEMPTED rows
    # when Slurm has already requeued the same logical allocation.
    live = subprocess.run(['squeue', '-M', 'gpsc7', '-j', ','.join(jobs), '--json'],
                           capture_output=True, text=True, timeout=30)
    if live.returncode != 0 and 'Invalid job id' not in live.stderr:
        raise RuntimeError(live.stderr)
    if '{' in live.stdout:
        data = json.loads(live.stdout[live.stdout.index('{'):])
        for row in data.get('jobs', []):
            job = str(row['job_id'])
            if job in jobs:
                state = row['job_state']; state = state[0] if isinstance(state, list) else state
                result[job] = dict(user=row['user_name'], name=row['name'], state=state,
                                   node=row['nodes'], restart_count=row['restart_cnt'])
    return result


def reconcile_once(root, project, *, query=scheduler, submit=None, now=None, find=find_submission):
    """One serialized reconciliation. Unknown/ambiguous submissions never resubmit."""
    root = Path(root); now = time.time() if now is None else now
    with locked(root/'reconcile.lock'):
        config = read(root/'services.json')
        if config is None:
            config = dict(schema='owned-model-services-1', deployment=uuid.uuid4().hex[:12], user=getpass.getuser(), desired=DESIRED, slots={})
            atomic(root/'services.json', config)
        if config['user'] != getpass.getuser(): raise PermissionError('Service deployment belongs to another user')
        desired = desired_fleet(config)
        ids = [s['job_id'] for s in config['slots'].values() if s.get('job_id')]
        states = query(ids); atomic(root/'scheduler.json', dict(observed_at=now, jobs=states))
        for kind, count in desired.items():
            for i in range(count):
                logical = f'{kind}-{i}'; slot = config['slots'].setdefault(logical, dict(kind=kind, replica=i, failures=0, next_submit=0))
                if slot.get('submission_uncertain'):
                    found = find(slot['submission_name'], config['user'], slot['submission_started'])
                    if found:
                        slot.update(job_id=found, name=slot['submission_name'], submission_uncertain=False)
                        atomic(root/'services.json', config)
                        event(root, 'submission_adopted', logical_service=logical, job_id=found)
                    else: continue
                old = states.get(slot.get('job_id'), {})
                if old and (old['user'] != config['user'] or old['name'] != slot.get('name')):
                    raise PermissionError('Scheduler ownership mismatch for '+logical)
                if slot.get('job_id') and (not old or old['state'] not in DEAD_STATES): continue
                if old.get('state') == 'PREEMPTED':
                    if 'preempted_seen_at' not in slot:
                        slot['preempted_seen_at'] = now; atomic(root/'services.json', config)
                    if now-slot['preempted_seen_at'] < 60: continue
                else:
                    slot.pop('preempted_seen_at', None)
                if slot.get('submission_uncertain') or now < slot['next_submit']: continue
                name = 'elastic-'+config['deployment']+'-'+logical+'-'+uuid.uuid4().hex[:8]
                folder = root/kind/f'replica-{i}'; folder.mkdir(parents=True, exist_ok=True)
                args = ['sbatch', '--parsable', '--clusters=gpsc7', '--partition=gpu_a100',
                        '--account=ssc_dsai__gpu_a100', '--nodes=1', '--ntasks=1', '--cpus-per-task=8', '--mem=64G',
                        '--gres=gpu:1', '--time=18:00:00', '--requeue', '--signal=B:TERM@120', '--job-name='+name,
                        '--comment=image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu24.04',
                        '--output='+str(folder/'slurm-%j.out'), '--error='+str(folder/'slurm-%j.err'),
                        '--export=ALL,PROJECT_ROOT='+str(Path(project).resolve())+',SERVICE_ROOT='+str(root/kind)+',MODEL_REPLICA='+str(i)+',SERVICE_DEPLOYMENT_ID='+config['deployment'],
                        str(Path(project)/'slurm/final'/f'run_{kind}_vllm.sh')]
                slot.pop('retiring', None); slot.pop('retired', None); slot.pop('retiring_since', None)
                slot.update(submission_name=name, submission_started=now, submission_uncertain=True); atomic(root/'services.json', config)
                # Crash after scheduler acceptance must not blindly duplicate capacity.
                # Unknown delivery remains quarantined for operator reconciliation.
                try:
                    p = submit(args) if submit else subprocess.run(args, capture_output=True, text=True, timeout=30)
                    if p.returncode != 0:
                        slot['submission_uncertain'] = False; raise RuntimeError(p.stderr)
                    job = p.stdout.strip().split(';')[0]
                    if not job.isdigit(): raise ValueError('Ambiguous sbatch acknowledgement')
                    slot.update(job_id=job, name=name, submission_uncertain=False, next_submit=now+60)
                    event(root, 'service_submitted', logical_service=logical, job_id=job)
                except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    slot['failures'] += 1; slot['next_submit'] = now+min(1800, 60*2**min(slot['failures']-1, 5))
                    event(root, 'submission_failed', logical_service=logical, error=str(exc), uncertain=slot['submission_uncertain'])
                atomic(root/'services.json', config)
        capacity = {}
        for kind, count in desired.items():
            owned = [states.get(slot.get('job_id'), {}).get('state', 'UNKNOWN')
                     for slot in config['slots'].values() if slot['kind'] == kind]
            capacity[kind] = dict(desired=count, ready=len(discover(root, kind)),
                                 running=owned.count('RUNNING'),
                                 pending_requeued=sum(state in ('PENDING','REQUEUED','REQUEUE_FED','REQUEUE_HOLD','CONFIGURING') for state in owned))
        try: prior = read(root/'capacity.json', {})
        except (OSError, ValueError): prior = {}
        if capacity != prior: event(root, 'service_capacity', models=capacity)
        try: atomic(root/'capacity.json', capacity)
        except OSError: pass
        return config


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    s = sub.add_parser('serve'); s.add_argument('--folder', type=Path, required=True); s.add_argument('--kind', choices=DESIRED, required=True)
    s.add_argument('--replica', type=int, required=True); s.add_argument('--port', type=int, required=True); s.add_argument('--model-id', required=True)
    s.add_argument('--revision', default=''); s.add_argument('--startup-timeout', type=float, default=3600); s.add_argument('command', nargs=argparse.REMAINDER)
    r = sub.add_parser('reconcile'); r.add_argument('--root', type=Path, required=True); r.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[4]); r.add_argument('--once', action='store_true')
    a = p.parse_args()
    if a.action == 'serve': return serve(a)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM): signal.signal(sig, lambda *_: stop.set())
    while not stop.is_set():
        try: reconcile_once(a.root, a.project)
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc: event(a.root, 'scheduler_unavailable', error=str(exc))
        if a.once: break
        stop.wait(60)




def pressure(previous, pending, ready, bins, now, config):
    """Per-root five-minute rates; conservative bootstrap and hysteresis.

    Until 5 terminals and 60 seconds are observed, provisional per-endpoint,
    per-root rates are 2 Chandra / 8 Granite tasks per minute (four-root use).
    No-rate capacity is never interpreted as infinite processing capacity.
    """
    families = {}; severity = 0
    for kind in DESIRED:
        recent = [v for k, v in bins.get(kind, {}).items() if now-float(k)*10 < 300]
        n = sum(v['count'] for v in recent)
        duration = min(300, max(0, now-config.get('rate_started_at', now)))
        rate = n*60/duration if duration >= 60 and n >= 5 else None
        average_ready = sum(v['ready']*v['count'] for v in recent)/n if n else ready[kind]
        if rate is not None and average_ready:
            rate *= min(1, ready[kind]/average_ready)
        if rate is None: rate = ready[kind]*config.get(kind+'_bootstrap_rate', 2 if kind == 'chandra' else 8)
        if ready[kind] == 0: rate = 0
        minutes = pending[kind]/rate if rate > 0 else None
        if ready[kind] == 0 or (minutes is not None and minutes >= config['pause_minutes']): level = 2
        elif minutes is not None and minutes >= config['throttle_minutes']: level = 1
        else: level = 0
        # Retain pressure until it falls below its recovery threshold.
        if previous == 'PAUSED' and level < 2 and minutes is not None and minutes >= config['pause_resume_minutes']: level = 2
        if previous == 'THROTTLED' and level == 0 and minutes is not None and minutes >= config['resume_minutes']: level = 1
        severity = max(severity, level)
        families[kind] = dict(desired=DESIRED[kind], ready=ready[kind], pending=pending[kind],
                              terminal_per_minute=rate, rate_is_bootstrap=duration < 60 or n < 5,
                              backlog_minutes=minutes, zero_capacity=ready[kind] == 0)
    return dict(observed_at=now, state=['NORMAL','THROTTLED','PAUSED'][severity], models=families)


if __name__ == "__main__": main()
