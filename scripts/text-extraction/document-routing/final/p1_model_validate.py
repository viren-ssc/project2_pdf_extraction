"""Two resident A100 endpoints, one shared unit, preserved/copied model inputs.

The client wrapper only records claim/HTTP intervals and gates first requests
until both clients own independent PDFs. All inference, validation and result
writing use the production runner unchanged. No attempt root is resumed.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

from common import write_bytes_secure
from resource_admission import Admission
from work_units import WorkUnit, append_jsonl, read_jsonl, write_atomic, write_json


def prepare(base, evidence):
    root=base/'model-work';a=Admission(root);a.configure({})
    selected=[];documents=[];tasks=[]
    for path in sorted((evidence/'units').glob('*/models/chandra.tasks.jsonl')):
        original=WorkUnit(evidence,path.parent.parent.name)
        done={r['key']:r for r in read_jsonl(path.with_name('chandra.results.jsonl'))}
        plans={d['document_id']:d for d in original.documents()}
        for row in read_jsonl(path):
            task=row['task'];folder=Path(task['source_run_folder'])
            if row['doc'] in {r['doc'] for r in selected}:continue
            if done.get(row['key'],{}).get('status')!='success':continue
            if not all(Path(task[k]).is_file() for k in ('source_pdf','image')):continue
            if Path(task['source_pdf']).stat().st_size>50_000_000:continue
            selected.append(row);documents.append(plans[row['doc']])
            if len(selected)==2:break
        if len(selected)==2:break
    if len(selected)!=2:raise RuntimeError('Need two retained successful task inputs')
    unit=WorkUnit(root,'g0001-u00000')
    write_atomic(unit.folder/'plan.jsonl.gz',gzip.compress(
        ''.join(json.dumps(d)+'\n' for d in documents).encode()))
    a.admit(unit)
    provenance=[]
    for row in selected:
        original=Path(row['task']['source_run_folder']);folder=unit.scratch/row['doc']
        task=json.loads(json.dumps(row['task']).replace(str(original),str(folder)))
        for key in ('source_pdf','image'):
            payload=Path(row['task'][key]).read_bytes()
            write_bytes_secure(Path(task[key]),payload)
            if key=='source_pdf':assert hashlib.sha256(payload).hexdigest()==row['doc']
        tasks.append(dict(row,task=task,created_epoch=time.time()))
        unit.record(row['doc'],'running',stage='extracted',validation_input_copy=True)
        provenance.append(dict(key=row['key'],document=row['doc'],source_task=row['task'],
                               copied_task=task,sources=next(d['sources'] for d in documents if d['document_id']==row['doc'])))
    append_jsonl(unit.folder/'models/chandra.tasks.jsonl',tasks)
    write_json(base/'model-input-provenance.json',provenance)


def client(base, replica):
    import unit_runner
    from warc_pipeline import endpoint_from, verify_endpoint_model
    root=base/'model-work';unit=WorkUnit(root,'g0001-u00000')
    service=Path(os.environ.get('P1_SERVICE_ROOT',str(base/'services/chandra')))
    endpoint=endpoint_from(str(service/f'replica-{replica}/endpoint.ready'))
    model='datalab-to/chandra-ocr-2';verify_endpoint_model(endpoint,model)
    original=unit_runner._run_chandra_task
    events=[]
    def runner(item,url,model_id):
        started=time.time()
        write_json(base/f'gpu-client-{replica}-claimed.json',dict(
            document=item['doc'],key=item['key'],endpoint=url,host=socket.gethostname(),
            job=os.environ.get('SLURM_JOB_ID'),claimed_epoch=started))
        deadline=time.monotonic()+120
        while not all((base/f'gpu-client-{i}-claimed.json').exists() for i in range(2)):
            if time.monotonic()>deadline:raise TimeoutError('Peer did not obtain independent document')
            time.sleep(.05)
        result=original(item,url,model_id)
        events.append(dict(document=item['doc'],endpoint=url,start_epoch=started,
                           finish_epoch=time.time(),status=result.get('status')))
        return result
    unit_runner._run_chandra_task=runner
    result=unit_runner.run_models(unit,'chandra',endpoint,model,1)
    write_json(base/f'gpu-client-{replica}-complete.json',dict(
        host=socket.gethostname(),job=os.environ.get('SLURM_JOB_ID'),events=events,result=result))


def report(base):
    claims=[json.loads((base/f'gpu-client-{i}-claimed.json').read_text()) for i in range(2)]
    clients=[json.loads((base/f'gpu-client-{i}-complete.json').read_text()) for i in range(2)]
    results=list(read_jsonl(base/'model-work/units/g0001-u00000/models/chandra.results.jsonl'))
    assert len({c['document'] for c in claims})==2,claims
    assert len({c['endpoint'] for c in claims})==2,claims
    assert len(results)==2 and len({r['key'] for r in results})==2,results
    assert all(r['attempt']==1 and r['final'] for r in results),results
    assert all(c['events'] for c in clients),clients
    write_json(base/'real-multi-gpu-report.json',dict(claims=claims,clients=clients,results=results,
                                                   independent_documents=2,duplicate_final_results=0))
    print(json.dumps(dict(independent_documents=2,duplicate_final_results=0,
                         statuses=[r['status'] for r in results])))


if __name__=='__main__':
    os.umask(0o077)
    role=sys.argv[1];base=Path(sys.argv[2])
    if role=='prepare':prepare(base,Path(sys.argv[3]))
    elif role=='client':client(base,int(sys.argv[3]))
    elif role=='report':report(base)
    else:raise ValueError(role)
