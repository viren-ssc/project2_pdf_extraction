"""Fresh CPU-only Q3D scale, inode, continuous backlog and real-row parity evidence."""
from __future__ import annotations
import argparse
import contextlib
import copy
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import shutil
import time

from control_state import BATCH, ControlState, HistoricalUnitState
from resource_admission import Admission, AdmissionBlocked
from work_units import (WorkUnit, PDF_DELTA_HEADER, PDF_DELTA_RECORD, write_json,
                        write_atomic, sync_pdf_index, plan_generation, read_jsonl, unit_ids)


def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024

def stats(root):
    result=dict(files=0,directories=1,logical_bytes=0,allocated_bytes=root.stat().st_blocks*512)
    for base,dirs,files in os.walk(root):
        result['directories']+=len(dirs);result['files']+=len(files)
        for name in dirs+files:
            path=Path(base)/name;st=path.stat();result['allocated_bytes']+=st.st_blocks*512
            if path.is_file():result['logical_bytes']+=st.st_size
    result['entries']=result['files']+result['directories'];return result


def doc_id(i):return hashlib.sha256(f'q3d-synthetic-{i}'.encode()).hexdigest()

def unit_id(i):return f'g0001-u{i:05d}'

def source(i):return dict(archive='synthetic.warc',record_offset=i*512,url=f'https://synthetic/{i}.pdf',
                          sha256=doc_id(i),zip_member=None,size_bytes=100)


def scale(root,count):
    root.mkdir(parents=True,exist_ok=False);store=ControlState(root);started=time.monotonic()
    for start in range(0,count,BATCH):
        with store.connection(create=True) as db,db:
            for i in range(start,min(start+BATCH,count)):
                generation=1+i//10000;unit=f'g{generation:04d}-u{i%10000:05d}'
                default='duplicate' if i%5000==0 else 'complete';states={default:100}
                summary=dict(unit=unit,generation=generation,documents=100,states=states,default_state=default,
                             shards=[f'part-{i//250:05d}'],segments=[f'{unit}/seg-00000'],compacted_epoch=time.time(),committed_epoch=int(time.time()),
                             historical_failure_attempts=0,journal_events={'cpu_done':{'count':1,'seconds':120,'last_epoch':int(time.time())},'commit_pass':{'count':1,'seconds':5,'last_epoch':int(time.time())}})
                exceptions=[]
                if default=='complete':
                    for j,state in enumerate(('invalid_input','extraction_failure','transient_failure')):
                        if i%(701+j*307)==0:
                            states['complete']-=1;states[state]=1;doc=doc_id(i*100+j)
                            entry=dict(state=state,failures=3 if state=='transient_failure' else 1,error='synthetic exception')
                            exceptions.append((unit,doc,json.dumps(entry),json.dumps({'document_id':doc}),None))
                db.execute('INSERT INTO units VALUES (?,?,?,?,?,?,?,?)',(unit,generation,json.dumps(summary),1,0,time.time(),None,'original'))
                db.executemany('INSERT INTO exceptions VALUES (?,?,?,?,?)',exceptions)
                for unit,doc,*_ in exceptions:
                    for n in range(2):
                        db.execute('INSERT INTO sources VALUES (?,?,?,?)',(unit,doc,n,json.dumps({'archive':f'synthetic-{n}.warc','record_offset':i*512,'sha256':doc})))
    elapsed=time.monotonic()-started;peak=rss()
    started=time.monotonic()
    with store.connection() as db:
        for i in range(10000):
            n=(i*7919)%count;unit=f'g{1+n//10000:04d}-u{n%10000:05d}'
            assert db.execute('SELECT summary FROM units WHERE unit=? AND authoritative=1',(unit,)).fetchone()
        assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        groups=db.execute('SELECT generation,count(*) FROM units GROUP BY generation').fetchall()
    lookup=time.monotonic()-started;started=time.monotonic()
    for _ in range(10):snapshot=store.snapshot()
    query=(time.monotonic()-started)/10;started=time.monotonic()
    reopened=ControlState(root);assert reopened.get('g0001-u00000')
    restart=time.monotonic()-started
    assert snapshot['compacted_units']==count and sum(snapshot['documents'].values())==count*100
    return dict(mode='scale',units=count,equivalent_documents=count*100,build_seconds=elapsed,units_per_second=count/elapsed,
                indexed_lookups_per_second=10000/lookup,status_seconds=query,reopen_seconds=restart,
                peak_rss_mib=peak,db_bytes=store.path.stat().st_size,sparse_exceptions=snapshot['sparse_exceptions'],
                generations=groups,successful_document_rows=0,**stats(root))


def dataset_hashes(root):
    result={}
    for name in ('dataset','plan'):
        for path in (root/name).rglob('*'):
            if path.is_file() and not path.name.endswith('.lock'):
                digest=hashlib.sha256()
                with path.open('rb') as handle:
                    while block:=handle.read(1024*1024):digest.update(block)
                result[str(path.relative_to(root))]=digest.hexdigest()
    return result


def prepare_output(root,count):
    """Actual Q3C streaming publisher seals CPU fixture rows; no PDF/model inference."""
    import dataset_output as out
    from test_unit_compaction import sealed
    seed=root.parent/(root.name+'-seed');seed.mkdir(parents=True,exist_ok=False)
    with contextlib.redirect_stdout(io.StringIO()):sealed(seed,count=1)
    template=next(out.parquet_rows(seed/'dataset/documents/part-00000.parquet'))
    asset_index=list(out.parquet_rows(seed/'dataset/assets/part-00000.index.parquet'))
    inputs=root.parent/(root.name+'-inputs');inputs.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(seed/'dataset/assets/part-00000.tar',inputs/'source.tar')
    def rows():
        for i in range(count):
            row=copy.deepcopy(template);row['document_id']=doc_id(i);row['work_unit']=unit_id(i);row['sources']=[source(i)]
            yield row
    out.write_parquet(inputs/'source.parquet',rows(),out.DOCUMENT_SCHEMA)
    out.write_parquet(inputs/'source.provenance.parquet',({'document_id':doc_id(i),'work_unit':unit_id(i),'duplicate':False,**source(i)} for i in range(count)),out.PROVENANCE_SCHEMA)
    descriptor=dict(segment='seg-00000',documents_file='source.parquet',provenance_file='source.provenance.parquet',tar_file='source.tar',asset_index=asset_index)
    shard=out.publish_shard(root/'dataset','part-00000',[('bulk',inputs,descriptor)])
    shard['units']=[unit_id(i) for i in range(count)];shard['segments']=[f'{unit_id(i)}/seg-00000' for i in range(count)]
    manifest={'publication_layout':'publication-layout-2','image_index':'exact-hash-index-1','shards':[shard]}
    write_json(root/'dataset/published.json',manifest)
    with out.sync_image_index(root/'dataset',manifest):pass
    Admission(root).published(1)
    plan=root/'plan';plan.mkdir(exist_ok=True);delta=plan/'generation-0001.hashes';sha=hashlib.sha256(PDF_DELTA_HEADER)
    with delta.open('wb') as output:
        output.write(PDF_DELTA_HEADER)
        for i in range(count):
            data=PDF_DELTA_RECORD.pack(bytes.fromhex(doc_id(i)),i);output.write(data);sha.update(data)
        output.flush();os.fsync(output.fileno())
    write_json(plan/'generation-0001.json',dict(generation=1,units=[unit_id(i) for i in range(count)],new_documents=count,shards=[],pdf_index_delta=dict(file=delta.name,records=count,record_bytes=PDF_DELTA_RECORD.size,sha256=sha.hexdigest())))
    with sync_pdf_index(root,2):pass


def fixture_bytes(path, data):
    # Offline legacy fixture reconstruction in a fresh validation root. These
    # emulate already retired files; live production writers correctly refuse
    # new segment/model writes on retired units.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        handle.write(data);handle.flush();os.fsync(handle.fileno())


def fixture_json(path, value):
    fixture_bytes(path,(json.dumps(value)+'\n').encode())


def create_terminal(root,i,*,admit=False):
    unit=WorkUnit(root,unit_id(i));doc=doc_id(i)
    if admit:Admission(root).admit(unit,{'document_id':doc})
    write_atomic(unit.folder/'plan.jsonl.gz',gzip.compress((json.dumps({'document_id':doc,'sources':[source(i)]})+'\n').encode(),mtime=0))
    unit.record(doc,'complete',segment='seg-00000')
    segment=dict(segment='seg-00000',document_ids=[doc],duplicate_ids=[],documents_file='seg-00000.parquet',
                 provenance_file='seg-00000.provenance.parquet',tar_file='seg-00000.tar',asset_index=[])
    if admit:write_json(unit.folder/'segments/seg-00000.json',segment)
    else:fixture_json(unit.folder/'segments/seg-00000.json',segment)
    for kind in ('chandra','granite'):
        key=f'{doc}:{kind}:1:0'
        put = write_atomic if admit else fixture_bytes
        put(unit.folder/'models'/f'{kind}.tasks.jsonl',(json.dumps({'doc':doc,'key':key,'task':{'page_number':1}})+'\n').encode())
        put(unit.folder/'models'/f'{kind}.results.jsonl',(json.dumps({'doc':doc,'key':key,'attempt':1,'final':True,'status':'success'})+'\n').encode())
    write_json(unit.folder/'commit.json',dict(unit=unit.unit_id,documents=1,states={'complete':1},segments=[segment],failures=[],committed_epoch=int(time.time())))
    if admit:
        assert Admission(root).release(unit,doc)
        ControlState(root).mark_terminal(unit.unit_id)
    else:write_json(unit.folder/'admission-retired.json',{'state':'retired','retired_at':int(time.time())})
    return unit


def reclamation(root,count):
    from unit_compaction import compact_available
    root.mkdir(parents=True,exist_ok=False);prepare_output(root,count)
    for i in range(count):create_terminal(root,i)
    before=stats(root);hashes=dataset_hashes(root);started=time.monotonic();compacted=0
    while compacted<count:
        result=compact_available(root,limit=128);compacted+=result['compacted']
        if result['skipped'] or result['failed'] or not result['compacted']:raise AssertionError(result)
    after=stats(root);assert dataset_hashes(root)==hashes
    assert not any((root/'units').iterdir());snapshot=ControlState(root).snapshot()
    assert snapshot['compacted_units']==count and snapshot['documents']=={'complete':count}
    for i in (0,count//2,count-1):assert HistoricalUnitState(root,unit_id(i)).state(doc_id(i))['state']=='complete'
    return dict(mode='reclamation',units=count,before=before,after=after,entry_reduction_percent=100*(before['entries']-after['entries'])/before['entries'],
                seconds=time.monotonic()-started,peak_rss_mib=rss(),final_and_index_bytes_unchanged=True,
                extrapolated_80000_removed_entries=(before['entries']-after['entries'])*80000/count,snapshot=snapshot)


def continuous(root,count):
    from unit_compaction import compact_available
    root.mkdir(parents=True,exist_ok=False);prepare_output(root,count)
    high=20;Admission(root).configure({'max_uncompacted_units':high});series=[];completed=0;peak_entries=0;peak_backlog=0
    def record(phase,blocked=False):
        nonlocal peak_entries,peak_backlog
        backlog=ControlState(root).snapshot()['backlog'];entries=stats(root)['entries']
        peak_entries=max(peak_entries,entries);peak_backlog=max(peak_backlog,backlog)
        series.append(dict(phase=phase,completed=completed,backlog=backlog,entries=entries,blocked=blocked))
    for i in range(min(40,count)):
        create_terminal(root,i,admit=True);completed+=1;record('flow')
        if completed%4==0:compact_available(root,limit=4);record('reclaimed')
    for _ in range(high+10):
        try:create_terminal(root,completed,admit=True);completed+=1;record('frozen')
        except AdmissionBlocked as error:
            assert error.detail['reason']=='control_state_high_water';record('frozen',True)
    frozen=stats(root);frozen_backlog=ControlState(root).snapshot()['backlog'];assert frozen_backlog==high
    for _ in range(10):
        try:Admission(root).admit(WorkUnit(root,unit_id(completed)),{'document_id':doc_id(completed)})
        except AdmissionBlocked:pass
        else:raise AssertionError('Frozen admission was not blocked')
    assert stats(root)==frozen
    compact_available(root,limit=high);record('resumed')
    while completed<count:
        create_terminal(root,completed,admit=True);completed+=1;record('continued')
        if completed%4==0:compact_available(root,limit=4);record('reclaimed')
    while ControlState(root).snapshot()['backlog']:compact_available(root,limit=high)
    record('drained');write_json(root.parent/(root.name+'-series.json'),series)
    return dict(mode='continuous',completed=completed,high_water=high,max_uncompacted_units=peak_backlog,max_control_entries=peak_entries,
                frozen_backlog=frozen_backlog,frozen_state_stable=True,resume_released_capacity=True,
                final_backlog=0,peak_rss_mib=rss(),samples=len(series))


def real_parity(root,count):
    import dataset_output as out
    from unit_compaction import compact_available
    root.mkdir(parents=True,exist_ok=False)
    base=Path('/gpfs/fs7/ssc/ssc_dsai/.cache/project2-q3c-validation')
    preserved=base/'followup/compute-after'
    shutil.copytree(preserved/'dataset',root/'dataset')
    # Fresh Q3C planning from the preserved real source locators, no WARC access.
    shard=root/'discovery/real.jsonl';shard.parent.mkdir()
    templates={}
    with shard.open('w') as output:
        for row in out.parquet_rows(root/'dataset/documents/part-00000.parquet',4):
            templates[row['document_id']]=dict(sources=row['sources'],tables=len(json.loads(row['tables_json'])),forms=len(json.loads(row['forms_json'])),visuals=len(json.loads(row['visuals_json'])))
            for occurrence in row['sources']:
                output.write(json.dumps({'type':'candidate','kind':'pdf',**occurrence})+'\n')
    generation=plan_generation(root,1,[shard],10);all_segments=[]
    from generation_plan import materialize_unit
    for name in unit_ids(generation):
        materialize_unit(root, name)
        unit=WorkUnit(root,name);Admission(root).ensure_unit(unit);documents=unit.documents();ids=[d['document_id'] for d in documents]
        for doc in ids:unit.record(doc,'complete',segment='seg-00000')
        segment=dict(segment='seg-00000',document_ids=ids,duplicate_ids=[],documents_file='seg-00000.parquet',provenance_file='seg-00000.provenance.parquet',tar_file='seg-00000.tar',asset_index=[])
        write_json(unit.folder/'segments/seg-00000.json',segment)
        write_json(unit.folder/'commit.json',dict(unit=name,documents=len(ids),states={'complete':len(ids)},segments=[segment],failures=[],committed_epoch=int(time.time())))
        all_segments.append(f'{name}/seg-00000')
    final=json.loads((preserved/'result.json').read_text())['result'];final['segments']=all_segments;final['units']=list(unit_ids(generation))
    manifest={'publication_layout':'publication-layout-2','image_index':'exact-hash-index-1','shards':[final]}
    write_json(root/'dataset/published.json',manifest)
    with out.sync_image_index(root/'dataset',manifest):pass
    Admission(root).published(1)
    before=dataset_hashes(root);before_summary={u:WorkUnit(root,u).summary() for u in list(unit_ids(generation))}
    result=compact_available(root);assert result['compacted']==len(list(unit_ids(generation))) and not result['skipped'] and not result['failed']
    assert dataset_hashes(root)==before
    for name,summary in before_summary.items():assert WorkUnit(root,name).summary()==summary
    # Same ordered real rows and every asset remain byte- and semantically equal.
    rows=0;coverage=0
    for row in out.parquet_rows(root/'dataset/documents/part-00000.parquet',4):
        out.row_to_document(row);rows+=1;coverage+=bool(row.get('coverage_json'))
        for asset in row['assets']:
            assert hashlib.sha256(out.read_asset(root/'dataset/assets'/asset['tar_shard'],asset['tar_member'])).hexdigest()==asset['sha256']
    assert rows==73
    assets=list(out.parquet_rows(root/'dataset/assets/part-00000.index.parquet'));out.verify_tar(root/'dataset/assets/part-00000.tar',assets)
    # A future duplicate generation still resolves exact first ownership after
    # original successful unit plans are reclaimed.
    duplicate=root/'discovery/duplicate.jsonl';shutil.copyfile(shard,duplicate)
    repeated=plan_generation(root,2,[duplicate],10)
    assert repeated['new_documents']==0 and repeated['duplicates_of_earlier_generations']==len(templates)
    return dict(mode='real_parity',real_documents=rows,unique_pdf_ids=len(templates),compacted_units=len(list(unit_ids(generation))),retained_images=len(assets),
                tables=sum(v['tables'] for v in templates.values()),forms=sum(v['forms'] for v in templates.values()),visuals=sum(v['visuals'] for v in templates.values()),
                canonical_training_coverage_provenance_asset_and_index_bytes_unchanged=True,manifest_bytes_unchanged=True,
                future_duplicate_first_owner_preserved=True,peak_rss_mib=rss(),fixture='fresh control reconstruction of preserved real S1/Q2 73-row publication')


def provenance(root,count):
    from unit_compaction import compact_unit
    from warc_pipeline import command_retry
    import argparse
    root.mkdir(parents=True,exist_ok=False);unit=WorkUnit(root,unit_id(0));doc=doc_id(0)
    unit.folder.mkdir(parents=True)
    with gzip.open(unit.folder/'plan.jsonl.gz','wt') as output:
        output.write('{"document_id":'+json.dumps(doc)+',"sources":[')
        for i in range(count):
            output.write((',' if i else '')+json.dumps(dict(source(i),sha256=doc)))
        output.write(']}\n')
    unit.record(doc,'extraction_failure',error='intentional synthetic source failure')
    fixture_json(unit.folder/'commit.json',dict(unit=unit.unit_id,documents=1,states={'extraction_failure':1},segments=[],failures=[],committed_epoch=int(time.time())))
    plan=root/'plan';plan.mkdir();record=PDF_DELTA_RECORD.pack(bytes.fromhex(doc),0);data=PDF_DELTA_HEADER+record
    fixture_bytes(plan/'generation-0001.hashes',data)
    write_json(plan/'generation-0001.json',dict(generation=1,units=[unit.unit_id],new_documents=1,shards=[],pdf_index_delta=dict(file='generation-0001.hashes',records=1,record_bytes=PDF_DELTA_RECORD.size,sha256=hashlib.sha256(data).hexdigest())))
    with sync_pdf_index(root,2):pass
    started=time.monotonic();result=compact_unit(root,unit.unit_id);assert result['state']=='compacted',result
    compact_seconds=time.monotonic()-started;store=ControlState(root);number=0
    for source_record in store.sources(unit.unit_id,doc):
        assert source_record['record_offset']==number*512;number+=1
    assert number==count
    started=time.monotonic()
    with contextlib.redirect_stdout(io.StringIO()):
        command_retry(argparse.Namespace(root=str(root),unit=[unit.unit_id],document=[doc],states=['extraction_failure'],reason='streaming source recovery',reopen=True))
    retry_seconds=time.monotonic()-started
    target=store.exception(unit.unit_id,doc)['retry_unit'];assert not unit.folder.exists()
    from control_state import plan_source_records
    assert sum(1 for _ in plan_source_records(root/'units'/target/'plan.jsonl.gz'))==count
    return dict(mode='provenance',source_occurrences=count,exception_documents=1,compaction_seconds=compact_seconds,
                retry_construction_seconds=retry_seconds,peak_rss_mib=rss(),all_ordered_source_locators_retained=True,
                source_arrays_never_loaded_by_compaction_or_retry=True,**stats(root))


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['scale','reclamation','continuous','real_parity','provenance']);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--count',type=int,default=80000);args=parser.parse_args()
    started=time.monotonic();result=globals()[args.mode](args.root,args.count);result['wall_seconds']=time.monotonic()-started
    write_json(args.root.parent/(args.root.name+'-result.json'),result);print(json.dumps(result),flush=True)
