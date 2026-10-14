"""Small two-node GPFS validation of scoped writes and crash allowances."""
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import write_bytes_secure
from resource_admission import Admission, ResourcePaused, artifact, census, mkdir, mutation, rename
from work_units import WorkUnit, write_atomic

from contextlib import contextmanager
import resource_accounting as accounting
metrics={'scope_census':[], 'global_wait':[], 'artifact':[]}
peaks={}
original_measure=accounting.measure
def measured(controller,state,scope):
    started=time.monotonic()
    try:return original_measure(controller,state,scope)
    finally:metrics['scope_census'].append(time.monotonic()-started)
accounting.measure=measured
original_locked=Admission.locked
@contextmanager
def locked(self):
    started=time.monotonic()
    with original_locked(self) as state:
        metrics['global_wait'].append(time.monotonic()-started)
        yield state
Admission.locked=locked
original_operation=accounting.operation
@contextmanager
def operation(*args,**kwargs):
    started=time.monotonic()
    try:
        with original_operation(*args,**kwargs):yield
    finally:
        metrics['artifact'].append(time.monotonic()-started)
        if 'work' in globals():
            physical=census([work/'scratch/g0001-u00000',work/'units/g0001-u00000'])
            for key in ('entries','allocated_bytes'):
                peaks['physical_'+key]=max(peaks.get('physical_'+key,0),physical[key])
accounting.operation=operation
import resource_admission as admission_module
original_atomic=admission_module._atomic
def atomic(path,state):
    if path.name=='admission.json':
        usage={key:0 for key in ('entries','allocated_bytes')}
        for item in [*state.get('units',{}).values(),state.get('accounting',{}).get('system',{})]:
            for pool in item.get('usage',{}).values():
                for key in usage:usage[key]+=pool[key]
        for item in state.get('active',{}).values():
            actual=item.get('usage',{})
            usage['entries']+=max(item['reserved_entries'],actual.get('entries',0))
            usage['allocated_bytes']+=max(item['reserved_bytes'],actual.get('allocated_bytes',0))
        usage['entries']+=state['limits']['safety_entries']
        usage['allocated_bytes']+=state['limits']['safety_bytes']
        assert usage['entries']<=state['limits']['max_temp_entries'],usage
        assert usage['allocated_bytes']<=state['limits']['max_temp_bytes'],usage
        for key,value in usage.items():
            peaks['charged_'+key]=max(peaks.get('charged_'+key,0),value)
    return original_atomic(path,state)
admission_module._atomic=atomic

base=Path(sys.argv[1]); role=sys.argv[2]
os.umask(0o077)
if role=='worker': role='A' if os.environ['SLURM_PROCID']=='0' else 'B'
work=base/'work'; a=Admission(work)
docs=[hashlib.sha256(str(i).encode()).hexdigest() for i in range(2)]
folders=[work/'scratch/g0001-u00000'/doc for doc in docs]

def emit(name, **extra):
    value={'host':socket.gethostname(),'pid':os.getpid(),'epoch':time.time(),
           'job':os.environ.get('SLURM_JOB_ID'),
           'latencies':{k:dict(count=len(v),max_seconds=max(v,default=0),sum_seconds=sum(v)) for k,v in metrics.items()},**extra}
    if role!='prepare':
        snap=a.snapshot();usage=snap['telemetry']['usage']
        actual=census([work/'scratch/g0001-u00000',work/'units/g0001-u00000'])
        assert actual['entries']<=usage['entries']<=snap['limits']['max_temp_entries'],(actual,usage)
        assert actual['allocated_bytes']<=usage['allocated_bytes']<=snap['limits']['max_temp_bytes'],(actual,usage)
        value.update(sampled_physical=actual,sampled_charged=usage,peaks=dict(peaks))
    temporary=base/(name+'.tmp');temporary.write_text(json.dumps(value));os.replace(temporary,base/(name+'.json'))

def wait(name):
    deadline=time.monotonic()+90
    while not (base/(name+'.json')).exists():
        if list(base.glob('failure-*.json')):raise RuntimeError('peer failed')
        if time.monotonic()>deadline:raise TimeoutError(name)
        time.sleep(.05)
    return json.loads((base/(name+'.json')).read_text())

def blocked():
    try:
        write_bytes_secure(folders[1]/'budget',b'x'*(4*1024*1024))
    except ResourcePaused as error:
        assert error.detail['reason']=='inflight_high_water',error.detail
        return
    raise AssertionError('competing writer spent reserved headroom')

def prepare():
    work.mkdir(mode=0o700)
    a.configure({'reserve_bytes_per_document':1,'reserve_entries_per_document':1,
                 'safety_bytes':0,'safety_entries':0})
    unit=WorkUnit(work,'g0001-u00000')
    write_atomic(unit.folder/'plan.jsonl.gz',gzip.compress(''.join(
        json.dumps({'document_id':doc,'sources':[]})+'\n' for doc in docs).encode()))
    a.admit(unit)
    for folder in folders:mkdir(folder,parents=True)
    emit('prepared')

def first():
    started=time.monotonic()
    with artifact(folders[0]/'parallel',4096):
        emit('A-entered')
        peer=wait('B-entered');assert peer['host']!=socket.gethostname()
        wait('B-status')
        (folders[0]/'parallel').write_bytes(b'A')
    emit('A-finished',overlap_seconds=time.monotonic()-started)
    wait('B-finished')
    # Actual Granite artifact pattern: parent directory can grow on rename.
    directory_growth=[]
    for i in range(70):
        output=folders[0]/'charts'/f'page_{i:03d}_photograph_01'
        temporary=output.with_name(f'.{output.name}.attempt')
        for name,size in [('raw_summary_attempt_1.txt',400),('picture_summary.txt',400),
                          ('granite_metadata.json',6000)]:
            write_bytes_secure(temporary/name,b'x'*size)
        before=output.parent.stat().st_blocks*512
        rename(temporary,output)
        after=output.parent.stat().st_blocks*512
        if after>before:directory_growth.append(dict(task=i,before=before,after=after))
    from resource_admission import cleanup, ChargedFile
    with ChargedFile(work/'units/g0001-u00000/segments/seg-00000.parquet') as stream:
        stream.write(b'x'*4096)
        charged=json.loads(a.path.read_text())['units']['g0001-u00000']['usage']['staging']
        actual=census([stream.path.parent])
        assert charged==actual,(charged,actual)
        stream.durable()
    emit('artifact-patterns-complete',granite_renames=70,segment_usage=charged,directory_growth=directory_growth)
    cleanup(folders[0]/'charts')
    snap=a.snapshot();quantum=snap['limits']['allocation_quantum']
    a.configure({'max_temp_bytes':snap['telemetry']['usage']['allocated_bytes']+2*quantum+4*1024*1024+1024})
    child=subprocess.Popen([sys.executable,__file__,str(base),'crash'])
    try:
        wait('crash-entered');wait('B-blocked-before-death')
        child.kill();child.wait(timeout=10);assert child.returncode==-signal.SIGKILL
        emit('owner-dead')
        wait('B-complete')
    finally:
        if child.poll() is None:child.kill();child.wait(timeout=10)
    emit('A-complete')

def second():
    wait('A-entered')
    with artifact(folders[1]/'parallel',4096):
        emit('B-entered')
        started=time.monotonic();snap=a.snapshot()
        emit('B-status',status_seconds=time.monotonic()-started,active=len(snap['active']))
        (folders[1]/'parallel').write_bytes(b'B')
    emit('B-finished')
    wait('crash-entered');blocked();emit('B-blocked-before-death')
    wait('owner-dead');blocked()
    state=json.loads(a.path.read_text());assert state['active'][docs[0]]['write_in_progress']
    with mutation(folders[0]/'partial'):(folders[0]/'partial').unlink()
    write_bytes_secure(folders[1]/'budget',b'x'*(4*1024*1024))
    snap=a.snapshot();actual=census([work/'scratch/g0001-u00000',work/'units/g0001-u00000'])
    usage=snap['telemetry']['usage']
    assert actual['allocated_bytes']<=usage['allocated_bytes']<=snap['limits']['max_temp_bytes']
    assert actual['entries']<=usage['entries']<=snap['limits']['max_temp_entries']
    emit('B-complete',physical=actual,charged=usage,cap=snap['limits']['max_temp_bytes'],
         crash_allowance_retained=True,recovered_after_scope_ownership=True)

def crash():
    with artifact(folders[0]/'partial',4*1024*1024):
        (folders[0]/'partial').write_bytes(b'partial')
        emit('crash-entered')
        time.sleep(120)

try:
    {'prepare':prepare,'A':first,'B':second,'crash':crash}[role]()
except BaseException as error:
    emit('failure-'+role,error=repr(error))
    raise
