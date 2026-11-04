"""Bounded per-root model/downstream supervisor following registered READY replicas.

Each existing endpoint gets one production refill client per root at concurrency
two when the shared endpoint budget is enabled. Model results, retries, commit, and publication retain existing authorities.
"""
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from model_services import discover, atomic, MODELS, read
from pipeline_refill import work_view
from memory_guard import atomic as telemetry_atomic

PYTHONS={'chandra':'/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2/bin/python',
         'granite':'/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-qwen3-vl/bin/python',
         'downstream':'/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python'}


def main():
    directory=Path(os.environ['OCR_CONTROLLER']);root=Path(os.environ['S1_ROOT'])
    services=Path(os.environ['MODEL_SERVICES_ROOT']);name=root.name;stop=threading.Event()
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stop.set())
    budget=float(os.environ.get('REFILL_BUDGET_SECONDS','14000'));deadline=time.monotonic()+budget
    children={};refill=Path(__file__).with_name('pipeline_refill.py');fault=None
    terminal=[False];attached=[{}]
    def attachment_observer():
        from concurrent.futures import ThreadPoolExecutor,as_completed
        from model_services import health
        with ThreadPoolExecutor(max_workers=8) as pool:
            while not stop.is_set():
                endpoints=[e for k in MODELS for e in discover(services,k)]
                jobs={pool.submit(health,e,e.record['model_id']):e for e in endpoints}
                result={}
                for future in as_completed(jobs):
                    e=jobs[future];role=f"{e.record['kind']}-{e.record['replica']}"
                    child=children.get(role)
                    if future.result() and child is not None and child.poll() is None:
                        result[role]=e.record['generation']
                attached[0]=result
                if stop.wait(5):return
    threading.Thread(target=attachment_observer,daemon=True,name='endpoint-attachments').start()
    def terminal_observer():
        # Planning/compaction ownership may be contended by CPU preparation.
        # Never hold the supervisor heartbeat behind that advisory snapshot.
        while not stop.is_set():
            try:
                summary=read(directory/'reconciliation.json',{})
                terminal[0]=(0<=time.time()-summary.get('reconciled_at',0)<=225 and summary.get('work_remaining') is False)
            except (OSError,ValueError):pass
            if terminal[0] or stop.wait(15):return
    threading.Thread(target=terminal_observer,daemon=True,name='terminal-observer').start()
    try:
        while not stop.is_set() and time.monotonic()<deadline:
            wanted={'downstream':('downstream',None)}
            for k in MODELS:
                for e in discover(services,k):wanted[f'{k}-{e.record["replica"]}']=(k,e.record['replica'])
            for logical,child in list(children.items()):
                code=child.poll()
                if code is not None:
                    del children[logical]
                    if code not in (0,3):
                        fault=dict(timestamp=time.time(),event='consumer_failure',role=logical,exit_code=code,category='D' if code==4 else 'B')
                        atomic(directory/f'{name}.consumer-fault.json',fault)
                        if code==4:return 4
            remaining=deadline-time.monotonic()
            for logical,(kind,replica) in wanted.items():
                if logical in children or remaining<60:continue
                argv=[PYTHONS[kind],'-B',str(refill),'--root',str(root),'--role','downstream' if kind=='downstream' else 'models',
                      '--budget-seconds',str(remaining),'--max-passes','1000000','--service-root',str(services)]
                if kind!='downstream':
                    cap = 2 if read(services/'client-budget.json') == {'aggregate_endpoint_concurrency': 8} else 1
                    argv+=['--kind',kind,'--replica',str(replica),'--model-id',MODELS[kind],
                           '--chandra-concurrency',str(cap),'--granite-concurrency',str(cap)]
                env=dict(os.environ)
                for key in ('OCR_LANE_ID','OCR_LANE_GENERATION','PDF_MEMORY_ACTOR'):env.pop(key,None)
                env['NO_PROXY']='*';env['no_proxy']='*'
                for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):env.pop(key,None)
                children[logical]=subprocess.Popen(argv,env=env,start_new_session=True)
            telemetry_atomic(directory/f'{name}.consumers.json',dict(timestamp=time.time(),job_id=os.environ['SLURM_JOB_ID'],
                roles=sorted(children),attached_generations=dict(attached[0]),desired=sorted(wanted),root=str(root)))
            if terminal[0]:return 0
            stop.wait(5)
        return 0
    finally:
        stop.set()
        for child in children.values():
            if child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
        for child in children.values():
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5)


if __name__=='__main__':sys.exit(main())
