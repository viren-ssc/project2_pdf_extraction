"""One immutable Slurm lane generation. Memory telemetry covers the whole allocation.

The production CPU command retains its validated memory supervisor. The lane
heartbeat additionally observes cgroup charge while admission is paused or idle.
"""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import tempfile
from lane_telemetry import snapshot
from lane_contract import numeric_lane_hint, LaneContractError
import time

from memory_guard import Sampler, Policy, Config, atomic
from memory_diagnostics import Diagnostics


def main():
    actor_started_at=time.time();first_heartbeat_at=None;first_valid_heartbeat_at=None
    directory=Path(os.environ['OCR_CONTROLLER']);name=os.environ['OCR_LANE_ID']
    generation=int(os.environ['OCR_LANE_GENERATION']);job=os.environ['SLURM_JOB_ID']
    try:
        lane_hint=numeric_lane_hint()
    except LaneContractError as error:
        atomic(directory/'lanes'/f'{name}.finished.json',dict(timestamp=time.time(),job_id=job,
            generation=generation,exit_code=4,failure_category='PIPELINE_BUG',launch_diagnostic=error.detail))
        print(json.dumps(error.detail),flush=True)
        return 4
    root=Path(os.environ['S1_ROOT']);stop=threading.Event()
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stop.set())
    argv=[sys.executable,'-B',str(Path(__file__).with_name('pipeline_refill.py')),'--root',str(root),
          '--role','cpu','--workers','24','--budget-seconds',os.environ.get('REFILL_BUDGET_SECONDS','14000'),
          '--max-passes','1000000','--service-root',os.environ['MODEL_SERVICES_ROOT']]
    local=tempfile.TemporaryDirectory(prefix=f'ocr-lane-{job}-{generation}-',dir='/dev/shm')
    child=subprocess.Popen(argv,start_new_session=True,env=dict(os.environ,OCR_LOCAL_TELEMETRY=local.name))
    sampler=Sampler(job,child.pid);memory_supervisor_started_at=time.time();policy=Policy(Config());previous_cpu=None;previous_time=None
    diagnostics=Diagnostics()
    peak=0;warning_seconds=0.;predictive_seconds=0.;hard_events=0;emergency_events=0;last_status=None;last_tick=time.time()
    try:
        while child.poll() is None:
            sample=sampler.sample();now=time.time()
            status=policy.update(sample if 'current' in sample else None,now)
            sample.update(state=status)
            progress=snapshot(local.name)
            elapsed=max(0,now-last_tick);last_tick=now
            peak=max(peak,sample.get('current',0))
            warning_seconds+=elapsed if status=='MEMORY_WARNING' else 0
            predictive_seconds+=elapsed if policy.predictive else 0
            hard_events+=int(status=='MEMORY_HARD_STOP' and last_status!=status)
            emergency_events+=int(sample.get('current',0)>=132_000_000_000 and last_status!=status)
            last_status=status;cpu_cores=None;cpu_seconds=None
            try:
                values=dict(line.split() for line in (sampler.scope.path/'cpu.stat').read_text().splitlines())
                cpu_seconds=int(values['usage_usec'])/1e6
                if previous_cpu is not None and now>previous_time and cpu_seconds>=previous_cpu:
                    cpu_cores=(cpu_seconds-previous_cpu)/(now-previous_time)
                previous_cpu,previous_time=cpu_seconds,now
            except (OSError,AttributeError,ValueError,KeyError):pass
            inflight=progress['inflight']
            reasons=diagnostics.observe(sample,progress,now)
            if reasons:
                diagnostics.write(directory/'memory-diagnostics'/f'{name}-{job}-{generation}',
                    sampler.scope.path if sampler.scope else None,os.getpid(),progress,reasons)
            sample['diagnostics']=diagnostics.latest
            if first_heartbeat_at is None:first_heartbeat_at=now
            if first_valid_heartbeat_at is None and isinstance(sample.get('current'),int) and sample.get('state') in ('NORMAL','MEMORY_WARNING','MEMORY_HARD_STOP'):first_valid_heartbeat_at=now
            atomic(directory/'lanes'/f'{name}.json',dict(timestamp=now,node=socket.gethostname(),first_valid_heartbeat_at=first_valid_heartbeat_at,actor_started_at=actor_started_at,memory_supervisor_started_at=memory_supervisor_started_at,first_heartbeat_at=first_heartbeat_at,slurm_job_start_time=os.environ.get('SLURM_JOB_START_TIME'),job_id=job,generation=generation,lane_identity=name,lane_hint=lane_hint,memory=sample,inflight=inflight,progress=progress,cpu_seconds=cpu_seconds,cpu_cores=cpu_cores,
                max_charged_memory=peak,warning_seconds=warning_seconds,predictive_pause_seconds=predictive_seconds,
                hard_stop_events=hard_events,emergency_events=emergency_events))
            if stop.is_set():
                # Request graceful retirement through controller state; the Slurm TERM
                # wall-time boundary is still enforced by refill's own deadline.
                child.send_signal(signal.SIGTERM)
            stop.wait(5)
        return child.returncode
    finally:
        if child.poll() is None:
            child.terminate()
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
        local.cleanup()
        atomic(directory/'lanes'/f'{name}.finished.json',dict(timestamp=time.time(),job_id=job,generation=generation,exit_code=child.returncode))


if __name__=='__main__':sys.exit(main())
