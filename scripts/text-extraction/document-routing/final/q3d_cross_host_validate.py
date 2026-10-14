"""CPU-only GPFS two-host Q3D ownership, SIGKILL and rollback recovery."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from control_state import ControlState, compactor_lock
from unit_compaction import compact_unit
from test_unit_compaction import sealed, output_hashes
from work_units import write_json


def emit(root,name,**detail):
    value=dict(event=name,host=socket.gethostname(),pid=os.getpid(),job=os.environ.get('SLURM_JOB_ID'),
               step=os.environ.get('SLURM_STEP_ID'),epoch=time.time(),**detail)
    write_json(root/f'{name}.json',value);print(json.dumps(value),flush=True);return value


def wait(root,name,timeout=120):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        path=root/f'{name}.json'
        if path.exists():return json.loads(path.read_text())
        if any((root/f'failure-{role}.json').exists() for role in ('A','B')):raise RuntimeError('Peer failed')
        time.sleep(.1)
    raise TimeoutError(name)


def verify(root,run):
    store=ControlState(root/run)
    summary=store.get('g0001-u00000')
    assert summary['states']=={'complete':1,'extraction_failure':1,'invalid_input':1}
    assert summary['cleanup_pending'] is False
    assert not (root/run/'units/g0001-u00000').exists()
    expected=json.loads((root/f'{run}-hashes.json').read_text())
    assert output_hashes(root/run)==expected
    with store.connection() as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        assert db.execute('PRAGMA synchronous').fetchone()[0]==2
    assert store.snapshot()['sparse_exceptions']==2
    return dict(integrity='ok',exceptions=2,final_bytes_unchanged=True,legacy_directory_removed=True)


def prepare(root):
    root.mkdir(parents=True,exist_ok=False)
    for run in ('normal','death'):
        (root/run).mkdir();sealed(root/run,{1:'extraction_failure',2:'invalid_input'})
        write_json(root/f'{run}-hashes.json',output_hashes(root/run))


def crash_owner(root):
    def stage(name):
        if name=='during_transaction':
            assert (root/'death/control/state.sqlite-journal').exists()
            emit(root,'death-owner-ready',rollback_journal=True)
            wait(root,'never-release',90)
    compact_unit(root/'death','g0001-u00000',stage)


def role_a(root):
    with compactor_lock(root/'normal'):
        emit(root,'normal-owner-A')
        wait(root,'normal-attempt-B');time.sleep(.8)
        assert not (root/'normal-acquired-B.json').exists()
        assert compact_unit(root/'normal','g0001-u00000')['state']=='compacted'
        emit(root,'normal-release-A')
    wait(root,'normal-finished-B')
    with ControlState(root/'normal').connection() as db:
        emit(root,'state-owner-A')
        wait(root,'state-attempt-B');time.sleep(.8)
        assert not (root/'state-acquired-B.json').exists()
        emit(root,'state-release-A')
    wait(root,'state-finished-B')
    child=subprocess.Popen([sys.executable,__file__,str(root),'crash-owner'])
    wait(root,'death-owner-ready');wait(root,'death-attempt-B');time.sleep(.8)
    assert not (root/'death-acquired-B.json').exists()
    emit(root,'death-kill-A',child_pid=child.pid)
    os.kill(child.pid,signal.SIGKILL);child.wait(15)
    assert child.returncode==-signal.SIGKILL
    wait(root,'death-finished-B')
    emit(root,'finished-A')


def role_b(root):
    owner=wait(root,'normal-owner-A');attempt=emit(root,'normal-attempt-B')
    assert owner['host']!=socket.gethostname()
    with compactor_lock(root/'normal'):
        acquired=emit(root,'normal-acquired-B',wait_seconds=time.time()-attempt['epoch'])
        release=wait(root,'normal-release-A')
        assert acquired['epoch']>=release['epoch']
        assert compact_unit(root/'normal','g0001-u00000')['state']=='compacted'
    emit(root,'normal-finished-B',**verify(root,'normal'))
    wait(root,'state-owner-A');attempt=emit(root,'state-attempt-B')
    with ControlState(root/'normal').connection() as db:
        acquired=emit(root,'state-acquired-B',wait_seconds=time.time()-attempt['epoch'])
        assert acquired['epoch']>=wait(root,'state-release-A')['epoch']
        db.execute("INSERT OR REPLACE INTO metadata VALUES ('cross_host_mutation','serialized')");db.commit()
        assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
    emit(root,'state-finished-B',single_writer=True)
    wait(root,'death-owner-ready');attempt=emit(root,'death-attempt-B')
    with compactor_lock(root/'death'):
        acquired=emit(root,'death-acquired-B',wait_seconds=time.time()-attempt['epoch'])
        killed=wait(root,'death-kill-A');assert acquired['epoch']>=killed['epoch']
        assert compact_unit(root/'death','g0001-u00000')['state']=='compacted'
    emit(root,'death-finished-B',**verify(root,'death'))


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('role',choices=['prepare','A','B','crash-owner']);args=parser.parse_args()
    try:{'prepare':prepare,'A':role_a,'B':role_b,'crash-owner':crash_owner}[args.role](args.root)
    except BaseException as error:
        if args.root.exists():emit(args.root,f'failure-{args.role}',error=repr(error))
        raise
