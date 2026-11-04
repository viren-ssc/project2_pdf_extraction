"""Bounded allocation-only retained-memory diagnostics; never admission policy."""
import json
import os
from pathlib import Path
import time
from worker_progress import process_tree, process_sample


def counters(path):
    return {k:int(v) for k,v in (line.split() for line in Path(path).read_text().splitlines())}


def memory_type(stat):
    # anon/file/kernel are top-level categories. slab/shmem/etc overlap them.
    values=[stat.get(k) for k in ('anon','file','kernel')]
    if any(type(x) is not int or x<0 for x in values) or sum(values)<=0:return 'INSUFFICIENT_EVIDENCE'
    total=sum(values);largest=max(values)
    if largest/total<.6:return 'MIXED'
    return ('PROCESS_RESIDENT_DOMINANT','FILE_CACHE_DOMINANT','KERNEL_DOMINANT')[values.index(largest)]


def capture(scope, root_pid, progress, proc=Path('/proc')):
    now=time.time();result=dict(timestamp=now,scope=str(scope) if scope else None,
        inflight=progress.get('inflight'),processes=[],unavailable={})
    if scope:
        for name in ('memory.current','memory.peak','memory.stat','memory.events','memory.pressure'):
            try:
                raw=(Path(scope)/name).read_text()
                result[name]=(int(raw) if name in ('memory.current','memory.peak') else
                    counters(Path(scope)/name) if name in ('memory.stat','memory.events') else raw.strip())
            except (OSError,ValueError) as error:result['unavailable'][name]=type(error).__name__
    else:result['unavailable']['cgroup']='verified allocation scope unavailable'
    metadata={x['worker_pid']:x for x in progress.get('completed_workers',[])+progress.get('workers',[]) if 'worker_pid' in x}
    family=process_tree(root_pid,proc)
    for record in family:
        try:
            row=process_sample(record['pid'],proc,detailed=True)
            if row['process_start']!=record['process_start']:continue
            meta=metadata.get(row['pid'],{})
            if meta.get('process_start')!=row['process_start']:meta={}
            row.update(role='lane_parent' if row['pid']==root_pid else 'extraction_worker' if meta else 'descendant',
                worker_diagnostics={k:meta.get(k) for k in ('document_id','worker_generation','worker_documents_processed',
                'total_pages','scanned','converter_cache_entries','converter_cache_keys','worker_peak_pss')})
            result['processes'].append(row)
        except (OSError,ValueError):continue
    result['subprocess_count']=max(0,len(family)-1)
    result['classification']=memory_type(result.get('memory.stat',{}))
    result['process_pss_bytes']=sum(x.get('pss_bytes',0) for x in result['processes'])
    result['census_truncated']=len(family)>=256
    result['pss_complete']=not result['census_truncated'] and bool(family) and len(result['processes'])==len(family) and all('pss_bytes' in x for x in result['processes'])
    result['sampling_seconds']=time.time()-now
    return result


class Diagnostics:
    def __init__(self):
        self.milestones=set()
        self.previous_processes={}
        self.last=None;self.last_time=-1e99;self.sequence=0;self.pending=set();self.latest=None

    def observe(self, sample, progress, now):
        state=sample.get('state');old=self.last
        if old is None:self.pending.add('lane_start')
        if sample.get('current',0)>=85_000_000_000 and (old is None or old.get('current',0)<85_000_000_000):
            self.pending.add('warning_threshold_crossing')
        if old is not None and state!=old['state']:
            if state=='MEMORY_WARNING':self.pending.add('warning_crossing')
            if old['state']=='MEMORY_WARNING' and state=='NORMAL':self.pending.add('recovery')
        if state=='MEMORY_HARD_STOP' and (old is None or old['state']!=state):self.pending.add('hard')
        emergency=sample.get('current',0)>=132_000_000_000
        if emergency and (old is None or not old['emergency']):self.pending.add('emergency')
        if state=='MEMORY_WARNING':
            if old is None or progress.get('released',progress.get('extracted',0))>old['extracted']:self.pending.add('completion_while_warning')
            if progress.get('inflight')==0 and (old is None or old['inflight']!=0 or old['state']!=state):self.pending.add('zero_inflight_warning')
        interval=60 if state=='MEMORY_WARNING' else 300
        if now-self.last_time>=interval:self.pending.add('warning_periodic' if state=='MEMORY_WARNING' else 'periodic')
        self.last=dict(state=state,current=sample.get('current',0),emergency=emergency,inflight=progress.get('inflight'),extracted=progress.get('released',progress.get('extracted',0)))
        if self.pending and now-self.last_time>=5:
            reasons=sorted(self.pending);self.pending.clear();self.last_time=now
            return reasons
        return []

    def write(self, directory, scope, root_pid, progress, reasons):
        from memory_guard import atomic
        result=capture(scope,root_pid,progress);result['triggers']=reasons
        for row in result['processes']:
            key=(row['pid'],row['process_start']);previous=self.previous_processes.get(key)
            if previous and 'pss_bytes' in row and 'pss_bytes' in previous:
                row['pss_delta_bytes']=row['pss_bytes']-previous['pss_bytes']
            self.previous_processes[key]=row
        self.previous_processes={(x['pid'],x['process_start']):x for x in result['processes']}
        workers=[x.get('pss_bytes',0) for x in result['processes'] if x['role']=='extraction_worker']
        result['worker_pss_distribution']=dict(count=len(workers),total=sum(workers),
            maximum=max(workers,default=None),mean=sum(workers)/len(workers) if workers else None,
            largest_share=max(workers)/sum(workers) if sum(workers)>0 else None,
            growing_workers=sum(x.get('pss_delta_bytes',0)>0 for x in result['processes'] if x['role']=='extraction_worker'))
        self.sequence+=1;result['sequence']=self.sequence
        path=Path(directory)/('snapshot-%02d.json'%(self.sequence%64))
        try:
            atomic(path,result)
            self.latest=dict(path=str(path),timestamp=result['timestamp'],classification=result['classification'],sampling_seconds=result['sampling_seconds'])
            # Keep a bounded set of first-transition baselines even when the
            # periodic ring wraps during a four-hour lane lifetime.
            for reason in ('lane_start','warning_crossing','warning_threshold_crossing','zero_inflight_warning','recovery','hard','emergency'):
                if reason in reasons and reason not in self.milestones:
                    atomic(Path(directory)/('first-'+reason+'.json'),result)
                    self.milestones.add(reason)
        except OSError:pass
        return result
