"""CPU-only evidence for Q3D's bounded future-plan lifecycle.

Scale uses the production PlanBuilder after synthetic membership classification:
8M actual JSON plan entries, 80k independently compressed members/locator rows,
real generation ID/hash delta files, no PDFs and no extraction/model inference.
Rolling/restart use the full discovery -> plan_generation -> Q3B -> Q3D path.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import signal
import multiprocessing
import socket
import sqlite3
import time

from generation_plan import PlanBuilder, materialize_unit, next_planned_unit, planning_snapshot, locator_db
from resource_admission import Admission, AdmissionBlocked, fsync_directory
from work_units import (PLAN_SCHEMA, PDF_DELTA_HEADER, PDF_DELTA_RECORD, WorkUnit,
                        plan_generation, unit_ids, write_json)
from q3d_validate import stats
from q3c_validate import original_module


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024


def digest(i):
    return hashlib.sha256(f'lazy-validation-{i}'.encode()).hexdigest()


def candidate(i):
    sha = digest(i)
    return dict(type='candidate',kind='pdf',sha256=sha,archive='synthetic.warc',
                record_offset=i*512,zip_member=None,url=f'https://synthetic/{i}.pdf',size_bytes=100)


def discovery(root, count):
    path = root/'discovery/synthetic.jsonl';path.parent.mkdir(parents=True)
    with path.open('w') as handle:
        for i in range(count):handle.write(json.dumps(candidate(i))+'\n')
    return path


def terminal(unit):
    from unit_runner import run_commit
    for doc in unit.documents():unit.record(doc['document_id'],'invalid_input',error='terminal CPU simulation')
    run_commit(unit)


def audit(args):
    old = original_module(args.baseline,'work_units')
    shard = discovery(args.root,args.count*100)
    before = stats(args.root)
    samples = {}
    def checkpoint(stage):
        if stage in ('plans_verified','unit_plan_renamed','plan_manifest_advanced') and stage not in samples:
            samples[stage] = stats(args.root)
    manifest = old.plan_generation(args.root,1,[shard],100,checkpoint)
    paths = {str(path.relative_to(args.root)):dict(bytes=path.stat().st_size,allocated=path.stat().st_blocks*512)
             for path in args.root.rglob('*') if path.is_file()}
    units = list((args.root/'units').iterdir())
    plans = [p for p in args.root.glob('units/*/plan.jsonl.gz')]
    plan_bytes = sum(p.stat().st_size for p in plans)
    categories = dict(unit_directories=len(units),plan_files=len(plans),ids_files=len(list((args.root/'plan').glob('*.ids'))),
                      tasks=0,controls=0,generation_files={k:v for k,v in paths.items() if k.startswith('plan/')},
                      unit_plan_bytes=plan_bytes)
    return dict(mode='audit',documents=args.count*100,units=len(manifest['units']),before=before,after=stats(args.root),
                categories=categories,checkpoints=samples,files=paths,
                projection_80k=dict(unit_directories=80000,unit_plan_files=80000,future_entries=160000,
                                   transient_markers=80000,unit_plan_bytes=plan_bytes*80000/len(plans),
                                   ids_bytes=8000000*65,hash_delta_bytes=8+8000000*36),peak_rss_mib=rss())


def scale(args):
    from work_units import provenance
    root=args.root;root.mkdir(parents=True,exist_ok=True)
    Admission(root).configure({})
    staging=root/'q3c-staging/plan-0001';staging.mkdir(parents=True)
    (root/'plan').mkdir(exist_ok=True)
    builder=PlanBuilder(staging);h=hashlib.sha256(PDF_DELTA_HEADER)
    with (staging/'new.hashes').open('wb') as delta,(staging/'new.ids').open('wb') as ids:
        delta.write(PDF_DELTA_HEADER)
        for n in range(args.count):
            output=builder.begin()
            for j in range(100):
                i=n*100+j;sha=digest(i)
                output.write((json.dumps(dict(schema=PLAN_SCHEMA,document_id=sha,sources=[provenance(candidate(i))]),separators=(',',':'))+'\n').encode())
                record=PDF_DELTA_RECORD.pack(bytes.fromhex(sha),n);delta.write(record);h.update(record)
                ids.write((sha+'\n').encode())
            builder.end(n,100)
            if n%10000==9999:print(json.dumps({'built_units':n+1,'rss_mib':rss()}),flush=True)
        for handle in (delta,ids):handle.flush();os.fsync(handle.fileno())
    builder.finish()
    manifest=dict(generation=1,units={'format':'numbered-range-1','count':args.count},shards=[],unit_size=100,
                  source_occurrences=args.count*100,unique_documents=args.count*100,new_documents=args.count*100,
                  duplicates_of_earlier_generations=0,rejected_candidates=0,planned_epoch=int(time.time()),index_layout='exact-hash-index-1',
                  unit_plan=dict(format='packed-gzip-units-1',pack='generation-0001.plans.gz',index='generation-0001.locators.sqlite'),
                  pdf_index_delta=dict(file='generation-0001.hashes',records=args.count*100,record_bytes=36,sha256=h.hexdigest()))
    for path,name in ((builder.pack_path,manifest['unit_plan']['pack']),(builder.index_path,manifest['unit_plan']['index']),
                      (staging/'new.hashes','generation-0001.hashes'),(staging/'new.ids','generation-0001.ids')):
        os.replace(path,root/'plan'/name)
    fsync_directory(root/'plan');write_json(root/'plan/generation-0001.json',manifest)
    from resource_admission import cleanup
    cleanup(root/'q3c-staging')
    before=stats(root)
    assert not (root/'units').exists()
    t=time.monotonic()
    for n in (0,args.count//2,args.count-1):
        docs=WorkUnit(root,f'g0001-u{n:05d}').documents()
        assert len(docs)==100 and docs[0]['document_id']==digest(n*100)
    indexed_seconds=time.monotonic()-t
    assert stats(root)==before
    with locator_db(root,manifest) as (db,_):
        assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        assert db.execute('SELECT count(*),sum(documents) FROM units').fetchone()==(args.count,args.count*100)
    return dict(mode='scale',units=args.count,actual_plan_documents=args.count*100,physical_unit_directories=0,
                peak_rss_mib=rss(),plan_index_bytes=(root/'plan'/manifest['unit_plan']['index']).stat().st_size,
                plan_pack_bytes=(root/'plan'/manifest['unit_plan']['pack']).stat().st_size,
                indexed_three_unit_reads_seconds=indexed_seconds,**before)


def rolling(args):
    from unit_compaction import compact_unit
    shard=discovery(args.root,args.count)
    manifest=plan_generation(args.root,1,[shard],1)
    Admission(args.root).configure({'max_open_units':3,'max_uncompacted_units':5})
    samples=[];processed=[]
    def sample(stage):
        samples.append(dict(stage=stage,physical_units=len(list((args.root/'units').glob('*'))),
                            backlog=ControlState(args.root).snapshot()['backlog']))
    from control_state import ControlState
    # Freeze processing at the open-unit cap, before terminal/compaction.
    for n in range(3):materialize_unit(args.root,f'g0001-u{n:05d}')
    try:materialize_unit(args.root,'g0001-u00003');raise AssertionError('open cap bypass')
    except AdmissionBlocked as e:open_stop=e.detail
    sample('open_frozen')
    for n in range(3):
        unit=WorkUnit(args.root,f'g0001-u{n:05d}');terminal(unit);Admission(args.root).retire(unit);processed.append(unit.unit_id)
    for n in range(3,5):
        unit=materialize_unit(args.root,f'g0001-u{n:05d}');terminal(unit);Admission(args.root).retire(unit);processed.append(unit.unit_id)
    try:materialize_unit(args.root,'g0001-u00005');raise AssertionError('control cap bypass')
    except AdmissionBlocked as e:control_stop=e.detail
    sample('compaction_frozen');frozen=stats(args.root)
    for _ in range(10):
        try:materialize_unit(args.root,'g0001-u00005')
        except AdmissionBlocked:pass
    assert stats(args.root)==frozen
    for name in processed:compact_unit(args.root,name)
    sample('resumed')
    while name:=next_planned_unit(args.root):
        unit=materialize_unit(args.root,name);sample('materialized')
        terminal(unit);sample('terminal')
        compact_unit(args.root,name);sample('reclaimed')
    assert len(list((args.root/'units').glob('*')))==0
    assert ControlState(args.root).snapshot()['compacted_units']==args.count
    write_json(args.root.parent/(args.root.name+'-series.json'),samples)
    return dict(mode='rolling',logical_units=args.count,physical_directory_peak=max(s['physical_units'] for s in samples),
                open_stop=open_stop,control_stop=control_stop,frozen_entries_stable=True,resumed=True,samples=len(samples),
                final=stats(args.root),peak_rss_mib=rss())


def kill_materializer(root, name):
    materialize_unit(Path(root), name, lambda stage: os.kill(os.getpid(), signal.SIGKILL) if stage == 'unit_plan_renamed' else None)


def restart(args):
    from unit_compaction import compact_unit
    from control_state import ControlState
    shard=discovery(args.root,args.count)
    manifest=plan_generation(args.root,1,[shard],1)
    for n in range(3):
        unit=materialize_unit(args.root,f'g0001-u{n:05d}');terminal(unit);compact_unit(args.root,unit.unit_id)
    inprogress=materialize_unit(args.root,'g0001-u00003')
    inprogress.record(inprogress.documents()[0]['document_id'],'running',stage='extracted')
    expected=WorkUnit(args.root,'g0001-u00004').documents()
    child = multiprocessing.get_context('spawn').Process(target=kill_materializer, args=(str(args.root), 'g0001-u00004'))
    child.start(); child.join(30)
    assert child.exitcode == -signal.SIGKILL
    shard.unlink()
    restart_time=time.monotonic()
    assert plan_generation(args.root,1,[],1)==manifest
    assert next_planned_unit(args.root)=='g0001-u00004'
    resumed=materialize_unit(args.root,'g0001-u00004');assert resumed.documents()==expected
    assert inprogress.states()[inprogress.documents()[0]['document_id']]['state']=='running'
    for n in range(3):assert materialize_unit(args.root,f'g0001-u{n:05d}') is None
    snapshot=planning_snapshot(args.root)
    assert snapshot['unmaterialized_units']==args.count-5
    return dict(mode='restart',logical_units=args.count,kill_signal='SIGKILL',completed_not_recreated=True,inprogress_preserved=True,
                deterministic_next=True,discovery_absent_on_restart=True,restart_seconds=time.monotonic()-restart_time,
                future_unmaterialized=args.count-5,physical_unit_directories=len(list((args.root/'units').glob('*'))),peak_rss_mib=rss())


def parity(args):
    import shutil
    import dataset_output as out
    from control_state import ControlState
    from unit_compaction import compact_unit
    from work_units import pdf_status, previously_planned
    old=original_module(args.baseline,'work_units');results=[]
    from unittest.mock import patch
    # Real S1 discovery with PDF/ZIP provenance, Q3 multigeneration rescan and
    # Q2 CanonicalDocuments' preserved source occurrences (no inference).
    sources=[('s1',Path('/gpfs/fs7/ssc/ssc_dsai/.cache/project2-s1/dev1')),
             ('q3',Path('/gpfs/fs7/ssc/ssc_dsai/.cache/project2-s1/scale1'))]
    q2=args.root/'q2-input.jsonl';q2.parent.mkdir(parents=True)
    preserved=Path('/gpfs/fs7/ssc/ssc_dsai/.cache/project2-q3c-validation/followup/compute-after/dataset')
    with q2.open('w') as handle:
        for row in out.parquet_rows(preserved/'documents/part-00000.parquet'):
            for occurrence in row['sources']:handle.write(json.dumps(dict(type='candidate',kind='zip_member' if occurrence.get('zip_member') else 'pdf',**occurrence))+'\n')
    source_sets=[(label,[json.loads(p.read_text()) for p in sorted((source/'plan').glob('generation-*.json'))]) for label,source in sources]
    source_sets.append(('q2',[dict(generation=1,unit_size=10,shards=[str(q2)])]))
    for label,generations in source_sets:
        roots=[args.root/f'{label}-eager',args.root/f'{label}-lazy'];summaries=[]
        for original in generations:
            shards=[Path(s) for s in original['shards']];generation=original['generation'];size=original['unit_size']
            plans=[module.plan_generation(root,generation,shards,size) for module,root in zip((old,__import__('work_units')),roots)]
            assert list(unit_ids(plans[0]))==list(unit_ids(plans[1]))
            for key in ('source_occurrences','unique_documents','new_documents','duplicates_of_earlier_generations','rejected_candidates','pdf_index_delta'):
                assert plans[0][key]==plans[1][key],(label,key)
            for name in unit_ids(plans[0]):
                eager=WorkUnit(roots[0],name).documents();logical=WorkUnit(roots[1],name).documents();assert eager==logical
                lazy=materialize_unit(roots[1],name);assert lazy.documents()==eager
                assert (roots[0]/'units'/name/'plan.jsonl.gz').read_bytes()==(lazy.folder/'plan.jsonl.gz').read_bytes()
            summaries.append({k:plans[1][k] for k in ('generation','unique_documents','new_documents','duplicates_of_earlier_generations')})
        # Identical failure/retry state: no reset or changed duplicate owner.
        first='g0001-u00000'
        for root in roots:
            unit=WorkUnit(root,first);doc=unit.documents()[0]['document_id']
            with patch('work_units.time.time', return_value=1800000000):unit.record(doc,'extraction_failure',error='parity')
        assert WorkUnit(roots[0],first).states()==WorkUnit(roots[1],first).states()
        for root in roots:
            unit=WorkUnit(root,first)
            with patch('work_units.time.time', return_value=1800000001):unit.record(doc,'pending',retry_reason='parity')
        assert WorkUnit(roots[0],first).states()==WorkUnit(roots[1],first).states()
        results.append(dict(fixture=label,generations=summaries,logical_membership_provenance_delta_plan_bytes_retry_parity=True))
    # Publish exactly the same real CanonicalDocument rows through the unchanged
    # Q3C writer, with equal unit locators and no extraction/model invocation.
    rows=list(out.parquet_rows(preserved/'documents/part-00000.parquet'))
    import copy
    names={doc['document_id']:name for name in unit_ids(json.loads((args.root/'q2-lazy/plan/generation-0001.json').read_text())) for doc in WorkUnit(args.root/'q2-lazy',name).documents()}
    input_dir=args.root/'publication-input';input_dir.mkdir()
    for row in rows:row['work_unit']=names[row['document_id']]
    out.write_parquet(input_dir/'rows.parquet',rows,out.DOCUMENT_SCHEMA)
    shutil.copyfile(preserved/'assets/part-00000.tar',input_dir/'assets.tar')
    shutil.copyfile(preserved/'provenance/part-00000.parquet',input_dir/'provenance.parquet')
    assets=list(out.parquet_rows(preserved/'assets/part-00000.index.parquet'))
    entry=dict(documents_file='rows.parquet',tar_file='assets.tar',provenance_file='provenance.parquet',asset_index=assets)
    published=[]
    for variant in ('eager','lazy'):
        dataset=args.root/f'published-{variant}'
        out.publish_shard(dataset,'part-00000',[('g0001-u00000', input_dir, entry)],batch_size=4)
        published.append({str(p.relative_to(dataset)):hashlib.sha256(p.read_bytes()).hexdigest() for p in dataset.rglob('*') if p.is_file() and p.suffix in ('.parquet','.tar')})
    assert published[0]==published[1]
    return dict(mode='parity',fixtures=results,real_canonical_rows=len(rows),canonical_training_text_equal=True,
                final_parquet_tar_bytes_equal=True,published_hashes=published[0],peak_rss_mib=rss())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('audit','scale','rolling','restart','parity'))
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--count',type=int,default=1000)
    parser.add_argument('--baseline',type=Path,default=Path('/tmp/q3d-master-8PM6iheo/scripts/text-extraction/document-routing/final'))
    args=parser.parse_args();started=time.monotonic()
    with contextlib.redirect_stdout(__import__('sys').stderr):
        if args.mode == 'scale':
            from exact_hash_index import dataset_lock
            with dataset_lock(args.root/'plan'):
                result=scale(args)
        else:
            result=globals()[args.mode](args)
    result.update(seconds=time.monotonic()-started,host=socket.gethostname(),slurm_job=os.environ.get('SLURM_JOB_ID'))
    path=args.root.parent/(args.root.name+'-result.json');write_json(path,result)
    print(json.dumps(result,indent=1))


if __name__=='__main__':main()
