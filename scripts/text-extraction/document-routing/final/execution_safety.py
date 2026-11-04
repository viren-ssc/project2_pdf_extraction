"""CPU-only resource admission and disposable document process containment.

Document claims remain in Admission. All gate/registry I/O is allocation-local;
only the existing unit journal records routing, attempts and outcomes.
"""
from __future__ import annotations
import ctypes
import json
import math
import os
from pathlib import Path
import queue
import signal
import subprocess
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from worker_progress import process_sample, process_tree

CALIBRATION = json.loads(Path(__file__).with_name('heavy-stage-calibration.json').read_text())
CLEANUP_SECONDS = 300.
NORMAL_WALL_SECONDS = 14400.
LONG_WALL_SECONDS = 172800.
_registry_lock = threading.Lock()


class ExecutionDeferred(Exception):
    def __init__(self, reason, **detail):
        self.detail=dict(reason=reason,**detail)
        super().__init__(reason)


class PipelineContractError(ValueError):
    pass


def content_timeout(pages):
    value=600
    while value<60*max(0,int(pages or 0)):value*=2
    return value


def allocation_deadline(now=None, env=None):
    now=time.time() if now is None else now;env=os.environ if env is None else env
    long=env.get('OCR_EXECUTION_CLASS')=='long'
    wall=float(env.get('OCR_JOB_WALL_SECONDS',LONG_WALL_SECONDS if long else NORMAL_WALL_SECONDS))
    if env.get('SLURM_JOB_ID') and not any(env.get(k) for k in ('SLURM_JOB_START_TIME','OCR_JOB_STARTED_AT','SLURM_JOB_END_TIME')):
        raise ExecutionDeferred('ALLOCATION_LIFETIME_UNAVAILABLE',execution_route='long')
    start=float(env.get('SLURM_JOB_START_TIME',env.get('OCR_JOB_STARTED_AT',float(env['SLURM_JOB_END_TIME'])-wall if env.get('SLURM_JOB_END_TIME') else now)))
    ends=[start+wall-CLEANUP_SECONDS]
    if env.get('SLURM_JOB_END_TIME'):ends.append(float(env['SLURM_JOB_END_TIME'])-CLEANUP_SECONDS)
    if env.get('OCR_CPU_DEADLINE_EPOCH'):ends.append(float(env['OCR_CPU_DEADLINE_EPOCH']))
    return min(ends),start,wall


def execution_plan(details, prior=None, now=None, env=None):
    now=time.time() if now is None else now;env=os.environ if env is None else env;prior=prior or {}
    end,start,wall=allocation_deadline(now,env);required=content_timeout(details.get('page_count'))
    normal_capacity=NORMAL_WALL_SECONDS-CLEANUP_SECONDS
    # Content budget and observed work both constrain routing. No page-only cut.
    required=max(required,float(prior.get('observed_stage_seconds') or (prior.get('isolation') or {}).get('seconds') or 0))
    route=env.get('OCR_EXECUTION_CLASS','normal');deferred=int(prior.get('defer_count',0))
    production_max=float(env.get('OCR_DOCUMENT_MAX_SECONDS',LONG_WALL_SECONDS-CLEANUP_SECONDS if route=='long' else normal_capacity))
    if route!='long' and (prior.get('execution_route')=='long' or required>min(normal_capacity,production_max) or deferred>=2):
        raise ExecutionDeferred('LONG_DOCUMENT_REQUIRED',execution_route='long',required_seconds=required,defer_count=deferred+1)
    if route=='long' and required>min(wall-CLEANUP_SECONDS,production_max):
        raise ExecutionDeferred('UNSUPPORTED_DOCUMENT_LIFETIME',execution_route='exhausted',required_seconds=required,defer_count=deferred+1)
    remaining=max(0,end-now)
    if required>remaining:
        raise ExecutionDeferred('DEFERRED_INSUFFICIENT_JOB_LIFETIME',execution_route='long' if deferred>=1 else route,
            required_seconds=required,defer_count=deferred+1,deferred_job=env.get('SLURM_JOB_ID','local'))
    return dict(required_seconds=required,effective_timeout=min(required,remaining,production_max),
        deadline_epoch=min(end,now+production_max),allocation_start=start,allocation_end=start+wall,
        cleanup_margin_seconds=CLEANUP_SECONDS,execution_route=route)


def cost_class(details, source_bytes):
    limits=CALIBRATION['ordinary_limits'];pages=details.get('pages')
    count=details.get('page_count')
    if not isinstance(pages,list) or not count or len(pages)!=count or source_bytes is None:return 'heavy'
    scanned=sum(bool(p.get('is_scanned_candidate')) for p in pages)/count
    raster=sum(p.get('raster_coverage',0) for p in pages)/count
    images=sum(p.get('image_count',0) for p in pages)
    light=(count<=limits['pages'] and source_bytes<=limits['source_bytes'] and not details.get('document_is_scanned_candidate')
           and scanned<=limits['scanned_ratio'] and raster<=limits['raster_coverage'] and images<=limits['image_references'])
    return 'ordinary' if light else 'heavy'


def charged_memory():
    binding=os.environ.get('PDF_MEMORY_ACTOR')
    if binding:
        value=json.loads(binding);sample=json.loads(Path(value['path']).read_text());now=time.time()
        if sample.get('token')!=value['token'] or sample.get('job')!=os.environ.get('SLURM_JOB_ID') or not 0<=now-sample.get('timestamp',0)<=3:
            raise OSError('Stale or mismatched allocation memory observation')
        if sample.get('source')!='cgroup':raise OSError('Heavy entry requires verified cgroup charge')
        return sample['current'],sample['state']
    if os.environ.get('SLURM_JOB_ID'):raise OSError('CPU memory guard binding required')
    # Local non-Slurm compatibility/tests still reserve the measured peak cost.
    return sum(p['rss_bytes'] for p in process_tree(os.getpid())), 'NORMAL'


class HeavyGate:
    def __init__(self, memory=charged_memory, calibration=None):
        self.c=calibration or CALIBRATION;self.memory=memory;self.cv=threading.Condition();self.waiters=deque();self.waiter_kinds={};self.active={};self.pss_at=-1e99;self.aborted=False
        self.estimates={k:self.c[k+'_estimate_bytes'] for k in ('ordinary','heavy')};self.peak_active=0;self.entries=0

    @contextmanager
    def enter(self, kind, deadline, on_wait=lambda **kw:None):
        ticket=uuid.uuid4().hex;began=time.monotonic();granted=False
        with self.cv:self.waiters.append(ticket);self.waiter_kinds[ticket]=kind
        try:
            while True:
                with self.cv:
                    if self.aborted:raise PipelineContractError('Heavy admission quarantined after unverified process cleanup')
                    try:current,state=self.memory()
                    except (OSError,ValueError,KeyError,TypeError):current,state=None,'UNAVAILABLE'
                    if time.monotonic()-self.pss_at>=5:
                        for active in self.active.values():
                            try:
                                live=process_sample(active['pid'],detailed=True)
                                active['credited_anon']=live.get('pss_anon_bytes',0) if live['process_start']==active['start'] else 0
                            except (OSError,ValueError,KeyError):active['credited_anon']=0
                        self.pss_at=time.monotonic()
                    cost=self.estimates[kind]
                    reserved=sum(max(0,self.estimates[x['kind']]-x.get('credited_anon',0)) for x in self.active.values())
                    available=self.c['heavy_ceiling_bytes']-(current if current is not None else self.c['heavy_ceiling_bytes'])-reserved-self.c['reserve_bytes']
                    # First-fit backfill keeps a queued heavy request from
                    # blocking ordinary work which fits the remaining budget.
                    first=next((t for t in self.waiters if self.estimates[self.waiter_kinds[t]]<=available),None)
                    if first==ticket and state=='NORMAL':
                        self.waiters.remove(ticket);self.waiter_kinds.pop(ticket,None);self.active[ticket]=dict(kind=kind,cost=cost);granted=True
                        self.entries+=1;self.peak_active=max(self.peak_active,len(self.active));self.cv.notify_all();break
                    if time.time()>=deadline:raise ExecutionDeferred('DEFERRED_INSUFFICIENT_JOB_LIFETIME',execution_route='long',defer_count=1)
                    on_wait(heavy_active=len(self.active),heavy_waiters=len(self.waiters),heavy_estimated_cost=cost,
                            heavy_reserved_bytes=reserved,heavy_charged_bytes=current,heavy_wait_seconds=time.monotonic()-began)
                    self.cv.wait(timeout=.5)
            yield dict(ticket=ticket,wait_seconds=time.monotonic()-began,estimated_cost=cost,kind=kind)
        finally:
            with self.cv:
                if ticket in self.waiters:self.waiters.remove(ticket)
                self.waiter_kinds.pop(ticket,None)
                if granted:self.active.pop(ticket,None)
                self.cv.notify_all()

    def abort(self):
        with self.cv:self.aborted=True;self.cv.notify_all()

    def bind(self,ticket,pid):
        with self.cv:
            row=process_sample(pid);self.active[ticket].update(pid=pid,start=row['process_start'],credited_anon=0)

    def observe_peak(self,kind,pss):
        if isinstance(pss,(int,float)) and pss>0:
            with self.cv:
                allowance=self.c['ordinary_growth_allowance'] if kind=='ordinary' else self.c['max_positive_charge_step']
                self.estimates[kind]=max(self.estimates[kind],int(pss)+allowance)


def registry_path():
    binding=os.environ.get('PDF_MEMORY_ACTOR')
    if not binding:return None,None
    value=json.loads(binding)
    return Path(value['path']).with_name('document-groups.json'),value['token']


def register_document(process, document, generation):
    path,token=registry_path()
    if path is None:return
    from memory_guard import atomic
    row=process_sample(process.pid);owner=process_sample(os.getpid())
    with _registry_lock:
        try:value=json.loads(path.read_text())
        except (OSError,ValueError):value=dict(token=token,groups={})
        if value.get('token')!=token:raise RuntimeError('Document registry identity mismatch')
        value['groups'][generation]=dict(pid=process.pid,process_start=row['process_start'],owner_pid=os.getpid(),owner_start=owner['process_start'],document_id=document)
        atomic(path,value)


def unregister_document(generation):
    path,token=registry_path()
    if path is None:return
    from memory_guard import atomic
    with _registry_lock:
        try:value=json.loads(path.read_text())
        except (OSError,ValueError):return
        if value.get('token')!=token:return
        value.get('groups',{}).pop(generation,None);atomic(path,value)


def registered_roots(path, token, owner_pid):
    try:value=json.loads(Path(path).with_name('document-groups.json').read_text())
    except (OSError,ValueError):return []
    if value.get('token')!=token:return []
    result=[]
    for generation,row in list(value.get('groups',{}).items())[:256]:
        if row.get('owner_pid')!=owner_pid:continue
        try:
            live=process_sample(row['pid'])
            if live['process_start']==row['process_start']:result.append((row['pid'],row['process_start']))
        except (OSError,ValueError):pass
        result.extend(marker_processes(generation))
    return list(set(result))


def live_identity(pid,start):
    try:
        value=process_sample(pid)
        return value if value['process_start']==start and value['process_state']!='Z' else None
    except (OSError,ValueError):return None


def terminate_forest(roots, grace=2., verify=3.):
    """Signal only fenced roots/descendants; peer document sessions are excluded."""
    known={};groups=set()
    for pid,start in roots:
        if not live_identity(pid,start):continue
        for row in process_tree(pid):known[(row['pid'],row['process_start'])]=row
        try:
            group=os.getpgid(pid)
            if group==pid:groups.add(group)
        except ProcessLookupError:pass
    for sig,delay in ((signal.SIGTERM,grace),(signal.SIGKILL,verify)):
        # Refresh descendants before escalating, including escaped child sessions.
        for pid,start in list(known):
            if live_identity(pid,start):
                for row in process_tree(pid):known[(row['pid'],row['process_start'])]=row
        for group in groups:
            if any(live_identity(pid,start) and _group(pid)==group for pid,start in known):
                try:os.killpg(group,sig)
                except ProcessLookupError:pass
        for pid,start in known:
            if live_identity(pid,start):
                try:os.kill(pid,sig)
                except ProcessLookupError:pass
        until=time.monotonic()+delay
        while time.monotonic()<until:
            if not any(live_identity(pid,start) for pid,start in known):break
            time.sleep(.02)
    survivors=[dict(pid=pid,process_start=start) for pid,start in known if live_identity(pid,start)]
    # CPU actors opt into subreaping. Only reap this document's adopted children.
    for pid,start in known:
        try:os.waitpid(pid,os.WNOHANG)
        except (ChildProcessError,ProcessLookupError):pass
    return dict(verified=not survivors,survivors=survivors,processes=len(known))


def _group(pid):
    try:return os.getpgid(pid)
    except ProcessLookupError:return None


def enable_subreaper():
    if ctypes.CDLL(None,use_errno=True).prctl(36,1,0,0,0)!=0:raise OSError('CPU actor subreaper unavailable')


def run_isolated(process, document, payload, timeout, generation, prefix='S1RESULT ', on_cleanup_failure=None):
    started=time.monotonic();root=process_sample(process.pid);messages=queue.Queue(maxsize=2);result=None;timed_out=False
    def read():
        try:
            for line in process.stdout:
                if line.startswith(prefix):
                    value=json.loads(line[len(prefix):])
                    messages.put(value,timeout=1);break
        except (OSError,ValueError,queue.Full):pass
    reader=threading.Thread(target=read,daemon=True);reader.start()
    try:
        register_document(process,document,generation)
        try:process.stdin.write(payload+'\n');process.stdin.flush()
        except BrokenPipeError:pass
        try:process.stdin.close()
        except BrokenPipeError:pass
        deadline=started+timeout
        while time.monotonic()<deadline:
            try:result=messages.get(timeout=min(.25,max(.001,deadline-time.monotonic())));break
            except queue.Empty:
                if process.poll() is not None:
                    reader.join(timeout=.25)
                    try:result=messages.get_nowait()
                    except queue.Empty:pass
                    break
        timed_out=result is None and process.poll() is None
        if result is None:
            result=dict(doc=document,ok=False,state='resource_failure',failure_category='STAGE_TIMEOUT' if timed_out else 'LIBRARY_STAGE_FAILURE',
                        error='isolated document deadline expired' if timed_out else f'extraction process exited {process.poll()}',execution_route='long' if timed_out else os.environ.get('OCR_EXECUTION_CLASS','normal'))
        if result.get('doc')!=document:raise PipelineContractError('Worker result document identity mismatch')
        owned=marker_processes(generation)
        try:process.wait(timeout=2)
        except subprocess.TimeoutExpired:pass
        cleanup=terminate_forest(list(set(owned+marker_processes(generation)+[(process.pid,root['process_start'])])),grace=.25 if result.get('ok') else 2)
        try:process.wait(timeout=3)
        except subprocess.TimeoutExpired:cleanup['verified']=False
        reader.join(timeout=1)
        leftovers=marker_processes(generation)
        if leftovers:
            extra=terminate_forest(leftovers,grace=0,verify=1);cleanup['verified'] &= extra['verified']
        if not cleanup['verified']:
            if on_cleanup_failure:on_cleanup_failure()
            raise PipelineContractError('Unverified document process cleanup')
        result['isolation']=dict(pid=process.pid,process_start=root['process_start'],generation=generation,
            seconds=time.monotonic()-started,timeout_seconds=timeout,timed_out=timed_out,cleanup=cleanup)
        return result
    finally:
        if process.poll() is None or marker_processes(generation):terminate_forest(marker_processes(generation)+[(process.pid,root['process_start'])])
        if process.poll() is not None and not marker_processes(generation):unregister_document(generation)
        for stream in (process.stdin,process.stdout):
            # TextIO.close can wait on a reader lock held by an unkillable child.
            if stream is process.stdout and reader.is_alive():continue
            if stream and not stream.closed:stream.close()


def marker_processes(generation):
    """Match only our adopted descendants' private execution marker; never log env."""
    marker=('OCR_DOCUMENT_GENERATION='+generation).encode()
    found=[]
    for row in process_tree(os.getpid()):
        if row['pid']==os.getpid():continue
        try:
            if marker in (Path('/proc')/str(row['pid'])/'environ').read_bytes().split(b'\0'):
                found.append((row['pid'],row['process_start']))
        except OSError:pass
    return found


def legacy_result(process, document, timeout):
    """Bounded compatibility protocol for claimless historical helper callers."""
    messages=queue.Queue(maxsize=1)
    def read_one():
        try:
            for line in process.stdout:
                if line.startswith('S1RESULT '):messages.put(json.loads(line[9:]),timeout=1);return
        except (OSError,ValueError,queue.Full):pass
        try:messages.put(None,timeout=1)
        except queue.Full:pass
    thread=threading.Thread(target=read_one,daemon=True);thread.start()
    process.stdin.write(document+'\n');process.stdin.flush()
    try:result=messages.get(timeout=timeout)
    except queue.Empty:result=None
    if result is None:
        live=process_sample(process.pid);terminate_forest([(process.pid,live['process_start'])]);process.wait(timeout=3)
        return dict(doc=document,ok=False,state='resource_failure',failure_category='STAGE_TIMEOUT')
    if result.get('doc')!=document:raise PipelineContractError('Legacy worker result identity mismatch')
    return result
