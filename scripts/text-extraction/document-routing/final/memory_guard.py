"""Allocation-scoped CPU memory safety; observation files carry no document authority."""
from __future__ import annotations

import dataclasses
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
import tempfile

NORMAL = 'NORMAL'
WARNING = 'MEMORY_WARNING'
HARD = 'MEMORY_HARD_STOP'


@dataclasses.dataclass(frozen=True)
class Config:
    warning: int = 85_000_000_000
    hard: int = 109_000_000_000
    emergency: int = 132_000_000_000
    interval: float = .25
    stale: float = 3.
    fallback_interval: float = 5.
    fallback_stale: float = 10.
    unavailable_grace: float = 5.
    hysteresis: int = 7_000_000_000
    recovery_dwell: float = 5.
    stop_grace: float = 2.
    node_floor: int = 20_000_000_000
    predictive_horizon: float = 25.
    slope_window: float = 5.
    slope_tau: float = 5.
    slope_bound: float = 4_000_000_000.
    predictive_min_slope: float = 100_000_000.
    predictive_dwell: float = 2.

    def __post_init__(self):
        if not (0 < self.warning < self.hard <= self.emergency <= 132_000_000_000):
            raise ValueError('Invalid memory thresholds')
        if not (0 < self.fallback_interval < self.fallback_stale and
                0 < self.interval <= 1 and self.stale > self.interval and
                self.unavailable_grace > self.stale and self.stop_grace > 0 and
                0 <= self.hysteresis < self.warning and self.recovery_dwell >= 0):
            raise ValueError('Invalid memory timing/hysteresis')
        if min(self.predictive_horizon, self.slope_window, self.slope_tau,
               self.slope_bound, self.predictive_min_slope, self.predictive_dwell) <= 0:
            raise ValueError('Invalid predictive memory configuration')


def byte_value(text):
    value = text.strip()
    if not re.fullmatch(r'[0-9]+', value):
        raise ValueError('Not a bounded byte count')
    return int(value)


def membership(pid, proc=Path('/proc')):
    for line in (proc/str(pid)/'cgroup').read_text().splitlines():
        if line.startswith('0::/'):
            path = Path(line[3:])
            if '..' in path.parts:
                raise ValueError('Invalid cgroup membership')
            return path
    raise ValueError('No unified cgroup membership')


def unescape_mount(value):
    return re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), value)


@dataclasses.dataclass(frozen=True)
class Scope:
    path: Path
    membership: Path
    job: str
    limit: int


def discover(job, pids, proc=Path('/proc')):
    """Select the exact job ancestor, never a worker, step, mount or node root."""
    if not re.fullmatch(r'[0-9]+', str(job)) or not pids:
        raise ValueError('Exact Slurm allocation identity required')
    members = [membership(pid, proc) for pid in pids]
    exact = 'job_' + str(job)
    ancestors = []
    for member in members:
        jobs = [part for part in member.parts if re.fullmatch(r'job_[0-9]+', part)]
        if jobs != [exact]:
            raise ValueError('Unexpected Slurm job membership')
        ancestors.append(Path(*member.parts[:member.parts.index(exact)+1]))
    if len(set(ancestors)) != 1:
        raise ValueError('Processes span job boundaries')
    job_path = ancestors[0]
    for line in (proc/str(pids[0])/'mountinfo').read_text().splitlines():
        left, sep, right = line.partition(' - ')
        if not sep or right.split()[0] != 'cgroup2':
            continue
        fields = left.split()
        mount_root, mount = Path(unescape_mount(fields[3])), Path(unescape_mount(fields[4]))
        if job_path == mount_root or mount_root not in job_path.parents:
            continue
        actual = mount/job_path.relative_to(mount_root)
        limit = byte_value((actual/'memory.max').read_text())
        if limit <= 0:
            raise ValueError('Nonpositive job limit')
        parent = actual.parent
        while parent != mount and mount in parent.parents:
            raw = (parent/'memory.max').read_text().strip()
            if raw != 'max' and byte_value(raw) < limit:
                raise ValueError('Stricter ancestor memory boundary')
            parent = parent.parent
        # A stricter descendant limit must not be hidden by the job measurement.
        for member in members:
            node = mount/member.relative_to(mount_root)
            while node != actual:
                raw = (node/'memory.max').read_text().strip()
                if raw != 'max' and byte_value(raw) < limit:
                    raise ValueError('Stricter descendant memory boundary')
                node = node.parent
        return Scope(actual, job_path, str(job), limit)
    raise ValueError('No verifiable bounded job cgroup mount')


class Policy:
    def __init__(self, config=Config()):
        self.config = config
        self.state = NORMAL
        self.missing_since = None
        self.recovery_since = None
        self.history = []
        self.slope = 0.
        self.predictive_since = None
        self.source = None
        self.last_metric = None
        self.predictive = False

    def predict(self, sample, hard):
        import math
        t, current = sample['timestamp'], sample['current']
        source = sample.get('source', 'cgroup')
        if source != self.source or (self.last_metric is not None and
                (t < self.last_metric or t-self.last_metric > self.config.fallback_stale)):
            self.history = []; self.slope = 0.; self.predictive_since = None
        self.source = source
        if self.last_metric == t:
            return self.predictive  # cached PSS/RSS is not another measurement
        self.last_metric = t
        self.history.append((t, current))
        c = self.config
        while len(self.history) > 2 and t-self.history[1][0] >= c.slope_window:
            self.history.pop(0)
        span = t-self.history[0][0]
        if span < c.slope_window:
            self.predictive = False
            return False
        raw = max(-c.slope_bound, min(c.slope_bound, (current-self.history[0][1])/span))
        dt = t-self.history[-2][0]
        self.slope += (1-math.exp(-dt/c.slope_tau))*(raw-self.slope)
        projected = self.slope >= c.predictive_min_slope and current+self.slope*c.predictive_horizon >= hard
        if projected:
            if self.predictive_since is None: self.predictive_since = t
        else:
            self.predictive_since = None
        self.predictive = self.predictive_since is not None and t-self.predictive_since >= c.predictive_dwell
        return self.predictive

    def update(self, sample, now):
        c = self.config
        freshness = c.fallback_stale if sample and sample.get('source') in ('pss', 'rss_fallback') else c.stale
        valid = (sample is not None and 0 <= now-sample.get('timestamp', -1e99) <= freshness
                 and isinstance(sample.get('current'), int) and sample['current'] >= 0)
        if self.state == HARD:
            return HARD
        if sample and sample.get('node_available', c.node_floor) < c.node_floor:
            self.state = HARD
            return HARD
        if not valid:
            if self.missing_since is None:
                self.missing_since = now
            self.recovery_since = None
            self.state = HARD if now-self.missing_since >= c.unavailable_grace else WARNING
            return self.state
        self.missing_since = None
        current = sample['current']
        limit = sample.get('limit')
        hard = min(c.hard, c.emergency, limit) if limit else min(c.hard, c.emergency)
        predictive = self.predict(sample, hard)
        if current >= hard or sample.get('node_available', c.node_floor) < c.node_floor:
            self.state = HARD
        elif current >= c.warning or predictive:
            self.state = WARNING
            self.recovery_since = None
        elif self.state == WARNING:
            if current <= c.warning-c.hysteresis:
                if self.recovery_since is None:
                    self.recovery_since = now
                if now-self.recovery_since >= c.recovery_dwell:
                    self.state = NORMAL
            else:
                self.recovery_since = None
        return self.state


def select_source(cgroup, pss, rss, now=None, stale=3., fallback_stale=None):
    reasons = []
    for name, read in [('cgroup', cgroup), ('pss', pss), ('rss_fallback', rss)]:
        try:
            result = read()
            measured_now = time.time() if now is None else now
            if (not isinstance(result['current'], int) or result['current'] < 0 or
                    not 0 <= measured_now-result['timestamp'] <= (fallback_stale if name != 'cgroup' and fallback_stale is not None else stale)):
                raise ValueError('Invalid or stale sample')
            return dict(result, source=name, fallback_reason='; '.join(reasons))
        except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
            reasons.append(name+': '+str(error))
    return dict(timestamp=time.time() if now is None else now, source='unavailable', fallback_reason='; '.join(reasons))


def process_family(root, proc=Path('/proc')):
    """Snapshot descendants with start identities to reject PID reuse during scans."""
    records = {}
    for entry in proc.iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry/'stat').read_text().rsplit(')', 1)[1].split()
                records[int(entry.name)] = (int(fields[1]), fields[19], int(fields[21]))
            except (OSError, ValueError, IndexError):
                continue
    found = {root}
    while True:
        extra = {pid for pid, (parent, _, _) in records.items() if parent in found}
        if extra <= found:
            break
        found |= extra
    return {pid: records[pid] for pid in found if pid in records}


class Sampler:
    def __init__(self, job, actor, config=Config(), proc=Path('/proc')):
        self.job, self.actor, self.config, self.proc = job, actor, config, proc
        self.cache = {}
        self.scope = None

    def cgroup(self):
        self.scope = discover(self.job, [os.getpid(), self.actor], self.proc)
        path = self.scope.path
        current = byte_value((path/'memory.current').read_text())
        try:
            peak = byte_value((path/'memory.peak').read_text())
        except OSError:
            peak = None
        return dict(timestamp=time.time(), current=current, peak=peak, limit=self.scope.limit,
                    cgroup=str(path))

    def processes(self, kind):
        now = time.time()
        if kind in self.cache and now-self.cache[kind]['timestamp'] < self.config.fallback_interval:
            return self.cache[kind]
        records = process_family(os.getpid(), self.proc)
        if self.actor not in records:
            raise ValueError('Actor identity unavailable')
        total = 0
        for pid, (_, start, rss) in records.items():
            if kind == 'pss':
                values = (self.proc/str(pid)/'smaps_rollup').read_text().splitlines()
                total += next(int(line.split()[1])*1024 for line in values if line.startswith('Pss:'))
            else:
                total += rss*os.sysconf('SC_PAGE_SIZE')
            check = (self.proc/str(pid)/'stat').read_text().rsplit(')', 1)[1].split()[19]
            if start != check:
                raise ValueError('PID identity changed')
        sample = dict(timestamp=now, current=total, peak=None, limit=None)
        self.cache[kind] = sample
        return sample

    def sample(self):
        sample = select_source(self.cgroup, lambda: self.processes('pss'),
                               lambda: self.processes('rss'), None, self.config.stale, self.config.fallback_stale)
        try:
            sample['node_available'] = next(int(x.split()[1])*1024 for x in
                (self.proc/'meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
        except (OSError, StopIteration, ValueError):
            pass
        return sample


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(value))
    os.replace(tmp, path)


def admission_status(state, now=None):
    """Only the current allocation's ledger-bound observation can open admission."""
    job = os.environ.get('SLURM_JOB_ID')
    binding = state.get('memory_guards', {}).get(job)
    if not binding:
        return NORMAL
    now = time.time() if now is None else now
    try:
        if binding.get('pid') is not None:
            os.kill(binding['pid'], 0)
        observation = json.loads(Path(binding['path']).read_text())
        if (observation['token'] != binding['token'] or observation['job'] != job or
                not 0 <= now-observation['timestamp'] <= binding['stale']):
            return WARNING
        return observation['state'] if observation['state'] in (NORMAL, WARNING, HARD) else WARNING
    except (OSError, ValueError, KeyError, TypeError):
        return WARNING


def actor_watchdog(path, token, config, stop_event):
    """Fail closed after supervisor loss; kill only our own dedicated CPU session."""
    missing = None
    def stop_documents():
        from execution_safety import registered_roots, terminate_forest
        roots=registered_roots(path,token,os.getpid())
        if roots:terminate_forest(roots)
    while not stop_event.wait(config.interval):
        now = time.time()
        try:
            observation = json.loads(Path(path).read_text())
            healthy = (observation['token'] == token and
                       0 <= now-observation['timestamp'] <= config.stale and
                       (observation.get('monitor_pid') is None or
                        os.getppid() == observation['monitor_pid']))
        except (OSError, ValueError, KeyError):
            healthy = False
        if healthy:
            missing = None
            try:
                atomic(str(path)+'.ack', dict(timestamp=now, token=token, state=observation['state']))
            except OSError:
                # Admission independently rejects stale observations; acknowledgement
                # I/O failure must not kill the monitor-loss watchdog.
                pass
        if healthy and observation['state'] == HARD:
            stop_documents()
            if os.getpid() == os.getpgrp() == os.getsid(0):
                os.killpg(os.getpid(), signal.SIGKILL)
            return
        if not healthy:
            if missing is None:
                missing = now
            if now-missing >= config.unavailable_grace:
                stop_documents()
                if os.getpid() == os.getpgrp() == os.getsid(0):
                    # SIGKILL includes the actor: no result handlers can invent failures.
                    os.killpg(os.getpid(), signal.SIGKILL)
                return


def supervised_cpu(root, argv=None, config=Config()):
    """Public CPU command supervisor. GPU service processes are never descendants."""
    from resource_admission import Admission, _atomic
    job = os.environ['SLURM_JOB_ID']
    token = uuid.uuid4().hex
    # IPC is allocation-local. Never accept TMPDIR without proving its mount
    # is node-local; /dev/shm is a Linux tmpfs shared by this job's processes.
    local = Path('/dev/shm')
    if not local.is_dir() or not os.access(local, os.W_OK):
        raise RuntimeError('Node-local /dev/shm is required for memory supervision')
    run = __import__('hashlib').sha256(str(Path(root).resolve()).encode()).hexdigest()[:16]
    lane = __import__('hashlib').sha256(os.environ.get('OCR_LANE_ID', job).encode()).hexdigest()[:16]
    generation = os.environ.get('OCR_LANE_GENERATION', '0')
    directory = Path(tempfile.mkdtemp(prefix=f'ocr-guard-{run}-{lane}-{generation}-', dir=local))
    path = directory/'observation.json'
    timeline = path.with_suffix('.jsonl')
    binding = dict(path=str(path), token=token, stale=config.stale)
    observation = dict(timestamp=time.time(), job=job, token=token, monitor_pid=os.getpid(), state=WARNING,
                       reason='initializing', **dataclasses.asdict(config))
    controller = Admission(root)
    with controller.locked() as state:
        # Slurm allocation IDs are unique; never replace a live guard in this job.
        previous = state.setdefault('memory_guards', {}).get(job)
        if previous:
            try:
                os.kill(previous['pid'], 0)
            except (OSError, KeyError):
                pass
            else:
                raise RuntimeError('Live memory guard already owns this allocation/root')
        atomic(path, observation)
        state['memory_guards'][job] = dict(binding, pid=os.getpid())
        _atomic(controller.path, state)
    env = dict(os.environ, PDF_MEMORY_ACTOR=json.dumps(dict(path=str(path), token=token,
                                                         config=dataclasses.asdict(config))))
    # Adopt orphaned workers after the actor exits so group-stop completion can
    # be proven without waiting for an unrelated init process to reap zombies.
    import ctypes
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
        raise OSError('Cannot establish CPU supervisor subreaper')
    child = subprocess.Popen(argv or [sys.executable, *sys.argv], env=env, start_new_session=True)
    sampler, policy = Sampler(job, child.pid, config), Policy(config)
    stop_requested = None
    actor_exit_observed = None
    started_cpu = time.process_time()
    samples = 0
    interrupted = []
    old_handlers = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        old_handlers[sig] = signal.signal(sig, lambda signum, frame: interrupted.append(signum))
    try:
        with timeline.open('w') as log:
            while True:
                start = time.monotonic()
                sample = sampler.sample()
                now = time.time()
                status = policy.update(sample if 'current' in sample else None, now)
                if interrupted:
                    status = HARD
                observation = dict(sample, timestamp=now, metric_timestamp=sample['timestamp'],
                    job=job, token=token, monitor_pid=os.getpid(), state=status, root=str(root), actor_pid=child.pid,
                    warning=config.warning, hard=config.hard, emergency=config.emergency,
                    sample_cost=time.monotonic()-start, memory_slope_bytes_sec=policy.slope,
                    predictive_pause=policy.predictive, recovery=config.warning-config.hysteresis)
                if sample.get('limit') is not None and sample.get('current') is not None:
                    observation['allocation_headroom'] = sample['limit']-sample['current']
                    observation['hard_headroom'] = config.hard-sample['current']
                # Fast memory safety is independent of shared authority and telemetry.
                atomic(path, observation)
                # Bounded telemetry: retain at most 10k samples per allocation/root.
                if samples and samples % 10000 == 0:
                    log.seek(0); log.truncate()
                log.write(json.dumps(observation)+'\n'); log.flush()
                samples += 1
                if status == HARD and stop_requested is None:
                    stop_requested = now
                    atomic(str(path)+'.stop', dict(timestamp=now, observation=observation))
                    from execution_safety import registered_roots,terminate_forest
                    roots=registered_roots(path,token,child.pid)
                    if roots:terminate_forest(roots,grace=0,verify=2)
                    try:
                        os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                if stop_requested is not None and now-stop_requested >= config.stop_grace:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                code = child.poll()
                if code is not None and actor_exit_observed is None:
                    actor_exit_observed = time.time()
                if code is not None:
                    while True:
                        try:
                            reaped, _ = os.waitpid(-child.pid, os.WNOHANG)
                        except ChildProcessError:
                            break
                        if reaped == 0:
                            break
                # The leader can exit before workers. Prove the owned group is gone.
                group_alive = True
                try:
                    os.killpg(child.pid, 0)
                except ProcessLookupError:
                    group_alive = False
                if code is not None and (stop_requested is None or not group_alive):
                    atomic(str(path)+'.finished', dict(timestamp=time.time(), code=code,
                        stop_requested=stop_requested, actor_exit_observed=actor_exit_observed, guard_cpu_seconds=time.process_time()-started_cpu,
                        samples=samples))
                    return 4 if stop_requested else code
                time.sleep(max(0, config.interval-(time.monotonic()-start)))
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        from execution_safety import registered_roots,terminate_forest
        roots=registered_roots(path,token,child.pid)
        if roots:terminate_forest(roots,grace=0,verify=3)
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait(timeout=5)
