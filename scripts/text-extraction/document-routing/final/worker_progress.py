"""Advisory node-local progress. No locks/fsync or document authority on shared storage."""
import json
import os
from pathlib import Path
import threading
import time
import uuid

LOCAL_INTERVAL = 5.
PROGRESS_WINDOW = 300.
_tls = threading.local()
_pss_cache = {}


def process_sample(pid, proc=Path('/proc'), detailed=False):
    root = proc/str(pid)
    before = (root/'stat').read_text().rsplit(')', 1)[1].split()
    result = dict(pid=int(pid), ppid=int(before[1]), process_state=before[0],
                  process_start=before[19], cpu_time_seconds=(int(before[11])+int(before[12]))/os.sysconf('SC_CLK_TCK'),
                  rss_bytes=int(before[21])*os.sysconf('SC_PAGE_SIZE'),
                  children_cpu_time_seconds=(int(before[13])+int(before[14]))/os.sysconf('SC_CLK_TCK'))
    try:
        io = dict(line.split(':', 1) for line in (root/'io').read_text().splitlines())
        result.update(io_read_bytes=int(io['read_bytes']), io_write_bytes=int(io['write_bytes']))
    except (OSError, KeyError, ValueError):
        pass
    if detailed:
        try:
            values = {line.split(':')[0]:int(line.split()[1])*1024 for line in (root/'smaps_rollup').read_text().splitlines() if ':' in line and line.split()[1].isdigit()}
            result.update(pss_anon_bytes=values.get('Pss_Anon',0), pss_bytes=values['Pss'], uss_bytes=sum(values.get(k,0) for k in ('Private_Clean','Private_Dirty','Private_Hugetlb')))
        except (OSError, KeyError, ValueError, IndexError):
            pass
        try:
            result['command'] = (root/'comm').read_text().strip()[:128]
            uptime = float((proc/'uptime').read_text().split()[0])
            result['elapsed_seconds'] = max(0, uptime-int(before[19])/os.sysconf('SC_CLK_TCK'))
        except (OSError, ValueError):
            pass
    after = (root/'stat').read_text().rsplit(')', 1)[1].split()
    if after[19] != before[19]:
        raise ValueError('process identity changed')
    return result


def process_tree(pid, proc=Path('/proc'), limit=256):
    """Follow only this process's children; bounded, no full-system census."""
    pending=[int(pid)];found=[];seen=set()
    while pending and len(found)<limit:
        current=pending.pop()
        if current in seen:continue
        seen.add(current)
        try:
            row=process_sample(current,proc)
            found.append(row)
            # All threads: native runtimes may spawn subprocesses from a helper.
            for task in (proc/str(current)/'task').iterdir():
                pending.extend(map(int,(task/'children').read_text().split()))
        except (OSError,ValueError):continue
    return found


def identity():
    return dict(lane_id=os.environ.get('OCR_LANE_ID'), job_id=os.environ.get('SLURM_JOB_ID'),
                lane_generation=os.environ.get('OCR_LANE_GENERATION'))


class Progress:
    def __init__(self, document, token, generation=None, sample=False):
        self.directory=os.environ.get('OCR_LOCAL_TELEMETRY')
        self.sample_tid=threading.get_native_id() if sample=='thread' else None
        self.lock=threading.RLock();self.stop=threading.Event();self.thread=None
        self.last_write=0.;self.baseline=None;self.last_detail=0.
        now=time.time()
        self.row=dict(identity(), document_id=document,claim_token=token,worker_pid=os.getpid(),
            worker_generation=generation or uuid.uuid4().hex,current_stage='claimed',stage_started_at=now,
            last_progress_at=now,document_started_at=now,heartbeat_at=now,progress_evidence='claim',
            current_page=None,total_pages=None,pages_processed=0,stage_durations={})
        if not self.directory or not token:return
        self.path=Path(self.directory)/('worker-'+token+'.json')
        try:
            old=json.loads(self.path.read_text())
            if old.get('claim_token')==token and all(old.get(k)==v for k,v in identity().items()):
                keep={k:v for k,v in old.items() if k not in ('worker_pid','worker_generation','process_start','heartbeat_at')}
                self.row.update(keep)
        except (OSError,ValueError,KeyError):pass
        try:self.row['process_start']=process_sample(os.getpid())['process_start']
        except (OSError,ValueError):pass
        self.flush(now)
        if sample:
            self.sample(now, detailed=True)
            if not self.sample_tid and "pss_bytes" in self.row:self.row["worker_starting_pss"]=self.row["pss_bytes"]
            self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
            self.row['sampler_tid']=self.thread.native_id

    def flush(self, now):
        if not self.directory or not self.row['claim_token']:return
        try:
            tmp=self.path.with_suffix('.'+str(os.getpid())+'.tmp')
            tmp.write_text(json.dumps(self.row));os.replace(tmp,self.path);self.last_write=now
        except (OSError,ValueError,TypeError):pass

    def advanced(self, now, evidence):
        self.row['max_progress_gap_seconds']=max(self.row.get('max_progress_gap_seconds',0),max(0,now-self.row['last_progress_at']))
        self.row['progress_events']=self.row.get('progress_events',0)+1
        self.row.update(last_progress_at=now,progress_evidence=evidence)

    def update(self, stage=None, page=None, **fields):
        with self.lock:
            now=time.time();advanced=False
            if stage and stage!=self.row['current_stage']:
                durations=self.row['stage_durations'];old=self.row['current_stage']
                durations[old]=durations.get(old,0)+max(0,now-self.row['stage_started_at'])
                self.row.update(current_stage=stage,stage_started_at=now);advanced=True
            if page is not None and page>self.row.get('pages_processed',0):
                self.row.update(current_page=page,pages_processed=page);advanced=True
            self.row.update(fields,heartbeat_at=now)
            if advanced:self.advanced(now,'stage_or_page')
            if now-self.last_write>=LOCAL_INTERVAL:self.flush(now)

    def sample(self, now, detailed=False):
        with self.lock:
            try:
                values=process_sample(os.getpid(),detailed=not self.sample_tid and (detailed or now-_pss_cache.get('timestamp',-1e99)>=60))
                if 'pss_bytes' in values:
                    _pss_cache.update(timestamp=now,pss_bytes=values['pss_bytes'],peak=max(_pss_cache.get('peak',0),values['pss_bytes']))
                if _pss_cache:
                    self.row.update(pss_bytes=_pss_cache['pss_bytes'],pss_sampled_at=_pss_cache['timestamp'],worker_peak_pss=_pss_cache['peak'])
                if self.sample_tid:
                    thread=process_sample(self.sample_tid,Path('/proc')/str(os.getpid())/'task')
                    # Parent preparation CPU belongs to this dispatch thread only.
                    thread.pop('io_read_bytes',None);thread.pop('io_write_bytes',None)
                    family=[thread]
                    values['thread_cpu_time_seconds']=thread['cpu_time_seconds']
                else:family=process_tree(os.getpid())
                # Key by start identity so a replaced child cannot fabricate deltas.
                current={(x['pid'],x['process_start']):dict(x) for x in family}
                if not self.sample_tid and self.row.get('sampler_tid'):
                    try:
                        sampler=process_sample(self.row['sampler_tid'],Path('/proc')/str(os.getpid())/'task')
                        for x in current.values():
                            if x['pid']==os.getpid():
                                x['cpu_time_seconds']=max(0,x['cpu_time_seconds']-sampler['cpu_time_seconds'])
                    except (OSError,ValueError):
                        # Without a verifiable sampler identity, do not credit
                        # process CPU; page/stage/I/O evidence still applies.
                        for x in current.values():
                            if x['pid']==os.getpid():x['cpu_time_seconds']=0

                for x in current.values():x['cpu_time_seconds']+=x.get('children_cpu_time_seconds',0)
                if self.baseline is not None:
                    cpu=sum(max(0,x['cpu_time_seconds']-self.baseline[k]['cpu_time_seconds']) for k,x in current.items() if k in self.baseline)
                    io=sum(max(0,x.get(f,0)-self.baseline[k].get(f,0)) for k,x in current.items() if k in self.baseline for f in ('io_read_bytes','io_write_bytes'))
                    if self.row.get('current_stage')!='waiting_for_heavy_capacity' and (cpu>=.1 or io>=4096):
                        self.advanced(now,'cpu' if cpu>=.1 else 'io')
                        self.baseline=current
                else:self.baseline=current
                self.row.update(values,heartbeat_at=now,subprocess_count=max(0,len(family)-1))
            except (OSError,ValueError,KeyError):pass
            self.flush(now)

    def run(self):
        while not self.stop.wait(LOCAL_INTERVAL):self.sample(time.time())

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=LOCAL_INTERVAL)
            if not self.sample_tid:
                self.sample(time.time(), detailed=True)
                if 'pss_bytes' in self.row:self.row['worker_final_pss']=self.row['pss_bytes']
        with self.lock:self.flush(time.time())


def start(document, token, generation=None, sample=False):
    close()
    try:_tls.progress=Progress(document,token,generation,sample)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError):_tls.progress=None
    return _tls.progress


def update(stage=None,page=None,**fields):
    progress=getattr(_tls,'progress',None)
    if progress:
        try:progress.update(stage,page,**fields)
        except (OSError,ValueError,KeyError,TypeError,RuntimeError):pass


def close():
    progress=getattr(_tls,'progress',None)
    if progress:
        try:progress.close()
        except (OSError,ValueError,KeyError,TypeError,RuntimeError):pass
        finally:_tls.progress=None


def classify(row, now, window=PROGRESS_WINDOW):
    if not 0<=now-row.get('process_observed_at',row.get('heartbeat_at',0))<=15:return 'PROGRESS_STALE'
    if row.get('current_stage')=='waiting_for_heavy_capacity':return 'WAITING_FOR_HEAVY_CAPACITY'
    age=now-row.get('last_progress_at',0)
    if not 0<=age<=window:
        return 'POSSIBLY_STALLED' if age>=2*window else 'PROGRESS_STALE'
    # CPU movement proves activity, not semantic correctness; never auto-kill.
    return 'LONG_RUNNING_WORKING' if now-row['document_started_at']>=1800 else 'WORKING'


def productive(progress, now, window=PROGRESS_WINDOW, inflight=0):
    if progress.get('progress_semantics_version')==2:
        return any(0<=now-x<=window for x in (progress.get('last_forward_progress_at'),progress.get('last_productive')) if isinstance(x,(int,float)))
    # Historical replay/legacy records keep their original interpretation.
    last=progress.get('last_productive')
    return inflight>0 or (isinstance(last,(int,float)) and 0<=now-last<=window)


def dispatched_stage(token, stage, pid, generation):
    directory=os.environ.get('OCR_LOCAL_TELEMETRY')
    if not directory or not token:return
    try:
        path=Path(directory)/('worker-'+token+'.json')
        row=json.loads(path.read_text())
        if (row.get('worker_pid'),row.get('worker_generation'),row.get('claim_token'))!=(pid,generation,token):return
        if any(row.get(k)!=v for k,v in identity().items()):return
        now=time.time();old=row['current_stage'];durations=row['stage_durations']
        durations[old]=durations.get(old,0)+max(0,now-row['stage_started_at'])
        row.update(current_stage=stage,stage_started_at=now,last_progress_at=now,progress_evidence='stage',heartbeat_at=now)
        tmp=path.with_suffix('.parent.tmp');tmp.write_text(json.dumps(row));os.replace(tmp,path)
    except (OSError,ValueError,KeyError,TypeError):pass


def file_size(path):
    try:return Path(path).stat().st_size
    except OSError:return None
