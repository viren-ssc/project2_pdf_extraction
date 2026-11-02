"""Independent read-only five-minute HPC resource history. Never owns/scales jobs."""
import argparse
import json
from pathlib import Path
import signal
import sys
import threading
import time

from elastic_runtime import Slurm, append
from model_services import discover, read


def last_row(path):
    try:
        with Path(path).open('rb') as f:
            f.seek(0,2);size=f.tell();f.seek(max(0,size-65536))
            return json.loads(f.read().splitlines()[-1])
    except (OSError,ValueError,IndexError):return {}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--services',type=Path,required=True)
    p.add_argument('--controller',type=Path)
    p.add_argument('--interval-seconds',type=float,default=300)
    p.add_argument('--budget-seconds',type=float,default=3600)
    p.add_argument('--once',action='store_true');a=p.parse_args()
    if a.interval_seconds<300 or a.budget_seconds<=0:raise ValueError('Resource queries require >=300-second intervals and a positive budget')
    a.directory.mkdir(parents=True,exist_ok=True);stop=threading.Event()
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:stop.set())
    adapter=Slurm(a.directory,Path(__file__).resolve().parents[4],a.services,[],'read-only-history')
    deadline=time.monotonic()+a.budget_seconds
    while not stop.is_set() and time.monotonic()<deadline:
        now=time.time()
        try:
            resources=adapter.resources_snapshot(now)
            state=read(a.controller/'controller-state.json',{}) if a.controller else {}
            fresh=0<=time.time()-state.get('observed_at',0)<=state.get('config',{}).get('lease_fresh',20)
            row=last_row(a.controller/'telemetry.jsonl') if a.controller else {}
            append(a.directory/'resource-history.jsonl',dict(timestamp=now,clusters=resources,
                ready={k:len(discover(a.services,k)) for k in ('chandra','granite')},
                active_cpu_lanes=state.get('active',0) if fresh else 0,controller_fresh=fresh,
                throughput=row.get('throughput'),durable_pdfs=row.get('durable_pdfs')))
        except Exception as exc:
            append(a.directory/'resource-history.jsonl',dict(timestamp=now,event='resource_history_unavailable',category='B',error=repr(exc)))
        if a.once:break
        stop.wait(min(a.interval_seconds,max(0,deadline-time.monotonic())))


if __name__=='__main__':main()
