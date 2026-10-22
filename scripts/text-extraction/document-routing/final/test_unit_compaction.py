"""Q3D production boundaries, sparse retry parity, crash recovery and path refusal."""
from __future__ import annotations
import argparse
import contextlib
import gzip
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

from control_state import ControlState, HistoricalUnitState, compactor_lock, plan_source_records
from exact_hash_index import dataset_lock
from resource_admission import Admission, AdmissionBlocked
from unit_compaction import compact_available, compact_unit, remove_tree
from unit_runner import run_commit
from work_units import (PDF_DELTA_HEADER, PDF_DELTA_RECORD, WorkUnit, write_atomic, read_jsonl,
                        write_json, sync_pdf_index, pdf_status)
from warc_pipeline import command_publish, command_retry, command_status, selected_units
import test_s1_pipeline as fixtures


def generation_proof(root, units, generation=1):
    """Exact production recovery format, without discovery or any model inference."""
    records = 0
    path = root / 'plan' / f'generation-{generation:04d}.hashes'
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(PDF_DELTA_HEADER)
    with path.open('wb') as output:
        output.write(PDF_DELTA_HEADER)
        for i, unit in enumerate(units):
            for document in unit.documents():
                if document.get('duplicate_of_unit'):
                    continue
                data = PDF_DELTA_RECORD.pack(bytes.fromhex(document['document_id']), i)
                output.write(data); digest.update(data); records += 1
        output.flush(); os.fsync(output.fileno())
    write_json(root / 'plan' / f'generation-{generation:04d}.json',
               dict(generation=generation,units=[u.unit_id for u in units],shards=[],new_documents=records,
                    pdf_index_delta=dict(file=path.name,records=records,record_bytes=PDF_DELTA_RECORD.size,sha256=digest.hexdigest())))
    with sync_pdf_index(root,generation+1):
        pass


def sealed(root, failures=None, count=3):
    unit, ids = fixtures.CommitAndPublishTests().prepare(root,count)
    saved = root / 'saved'
    saved.mkdir()
    for doc in ids:
        shutil.copytree(unit.scratch/doc,saved/doc)
    for index,state in (failures or {}).items():
        unit.record(ids[index],state,error='intentional fixture failure',stage='extract')
    generation_proof(root,[unit])
    run_commit(unit)
    with patch('warc_pipeline._automatic_compaction'), contextlib.redirect_stdout(io.StringIO()):
        command_publish(argparse.Namespace(root=str(root),target_documents=25000,flush=True))
    return unit,ids


def output_hashes(root):
    result={}
    for path in (root/'dataset').rglob('*'):
        if path.is_file() and path.suffix in {'.parquet','.tar','.json','.sqlite'}:
            result[str(path.relative_to(root))]=hashlib.sha256(path.read_bytes()).hexdigest()
    result['pdf-index']=hashlib.sha256((root/'plan/pdf-exact.sqlite').read_bytes()).hexdigest()
    return result


def crash(root, stage):
    compact_unit(Path(root),'g0001-u00000',lambda at: os.kill(os.getpid(),signal.SIGKILL) if at==stage else None)


def hold(root, ready, release):
    with compactor_lock(root):
        ready.set();release.wait(20)


def wait_for_owner(root, entered):
    with compactor_lock(root):
        entered.set()


class CompactTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def test_insert_read_version_and_conservative_settings(self):
        store=ControlState(self.root)
        with store.connection(create=True) as db,db:
            for pragma,expected in [('cache_size',-8192),('mmap_size',0),('synchronous',2),('journal_mode','delete')]:
                self.assertEqual(db.execute('PRAGMA '+pragma).fetchone()[0],expected)
            db.execute('INSERT INTO units VALUES (?,?,?,?,?,?,?,?)',('g0001-u00000',1,json.dumps({'states':{'complete':100},'default_state':'complete'}),1,0,time.time(),None,'original'))
        self.assertEqual(store.get('g0001-u00000')['states'],{'complete':100})
        self.assertEqual(store.snapshot()['documents'],{'complete':100})
        with store.connection() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM exceptions').fetchone()[0],0)
            db.execute('PRAGMA user_version=99')
        with self.assertRaisesRegex(ValueError,'Unsupported'):
            store.get('g0001-u00000')

    def test_fresh_and_legacy_status_without_compact_database(self):
        store = ControlState(self.root)
        self.assertEqual(store.snapshot()['documents'], {})
        self.assertFalse(store.path.exists())
        legacy = WorkUnit(self.root, 'g0001-u00000')
        write_atomic(legacy.folder/'plan.jsonl.gz', gzip.compress(
            (json.dumps({'document_id': '0'*64, 'sources': []})+'\n').encode()))
        legacy.record('0'*64, 'invalid_input', error='intentional')
        write_json(legacy.folder/'commit.json', {'unit': legacy.unit_id})
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            command_status(argparse.Namespace(root=str(self.root)))
        status = json.loads(output.getvalue())
        self.assertEqual(status['documents'], {'invalid_input': 1})
        self.assertEqual(status['compaction']['terminal_uncompacted'], 1)
        self.assertEqual(status['committed_units'], 1)
        self.assertFalse(store.path.exists())

    def test_schema_initialization_failure_rolls_back(self):
        connect = sqlite3.connect
        def denied(*args, **kwargs):
            db = connect(*args, **kwargs)
            db.set_authorizer(lambda action, *unused:
                sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_CREATE_INDEX
                else sqlite3.SQLITE_OK)
            return db
        store = ControlState(self.root)
        with patch('control_state.sqlite3.connect', denied):
            with self.assertRaises(sqlite3.DatabaseError):
                with store.connection(create=True):
                    pass
        self.assertIsNone(store.get('g0001-u00000'))
        self.assertEqual(store.snapshot()['documents'], {})
        with store.connection(create=True) as db:
            self.assertEqual(db.execute('PRAGMA integrity_check').fetchone()[0], 'ok')
            self.assertEqual(db.execute('PRAGMA user_version').fetchone()[0], 1)

    def test_sqlite_companion_symlink_is_refused(self):
        store = ControlState(self.root)
        with store.connection(create=True):
            pass
        precious = self.root/'precious'
        precious.write_text('keep')
        companion = Path(str(store.path)+'-journal')
        companion.symlink_to(precious)
        with self.assertRaisesRegex(ValueError, 'Symlinked'):
            store.snapshot()
        self.assertEqual(precious.read_text(), 'keep')

    def test_changed_failure_details_during_staging_refused(self):
        unit, ids = sealed(self.root, {1: 'extraction_failure'})
        def change(stage):
            if stage == 'before_transaction':
                unit.record(ids[1], 'extraction_failure', error='new evidence')
        item = compact_unit(self.root, unit.unit_id, change)
        self.assertEqual(item['reason'], 'unit_changed_during_staging')
        self.assertIsNone(ControlState(self.root).get(unit.unit_id))
        self.assertTrue(unit.folder.exists())
        self.assertEqual(compact_unit(self.root, unit.unit_id)['state'], 'compacted')
        entry = HistoricalUnitState(self.root, unit.unit_id).state(ids[1])
        self.assertEqual(entry['failures'], 2)
        self.assertEqual(entry['error'], 'new evidence')

    def test_changed_source_plan_during_staging_refused(self):
        unit, ids = sealed(self.root, {1: 'extraction_failure'})
        def change(stage):
            if stage == 'before_transaction':
                documents = unit.documents()
                documents[1]['sources'].append({**documents[1]['sources'][0],
                                               'record_offset': 999})
                write_atomic(unit.folder/'plan.jsonl.gz', gzip.compress(
                    ''.join(json.dumps(d)+'\n' for d in documents).encode()))
        item = compact_unit(self.root, unit.unit_id, change)
        self.assertEqual(item['reason'], 'unit_changed_during_staging')
        self.assertTrue(unit.folder.exists())
        self.assertEqual(compact_unit(self.root, unit.unit_id)['state'], 'compacted')
        self.assertEqual(len(list(ControlState(self.root).sources(unit.unit_id, ids[1]))), 2)

    def test_large_staged_and_resolved_sources_reclaimed_in_batches(self):
        from control_state import BATCH
        store = ControlState(self.root)
        unit = 'g0001-u00000'
        with store.connection(create=True) as db, db:
            db.execute('INSERT INTO units VALUES (?,?,?,?,?,?,?,?)',
                       (unit, 1, '{}', 0, 0, time.time(), None, 'original'))
            db.execute('INSERT INTO exceptions VALUES (?,?,?,?,NULL)',
                       (unit, 'doc', '{}', '{}'))
            db.executemany('INSERT INTO sources VALUES (?,?,?,?)',
                           ((unit, 'doc', n, '{}') for n in range(BATCH*3+1)))
        with compactor_lock(self.root):
            store.reclaim_rows(unit)
        self.assertEqual(sum(1 for _ in store.sources(unit, 'doc')), BATCH*3+1)
        with store.connection() as db, db:
            db.execute('DELETE FROM exceptions')
        with compactor_lock(self.root):
            store.reclaim_rows(unit)
        self.assertEqual(list(store.sources(unit, 'doc')), [])
        with store.connection() as db, db:
            db.executemany('INSERT INTO sources VALUES (?,?,?,?)',
                           ((unit, 'doc', n, '{}') for n in range(BATCH*3+1)))
        with compactor_lock(self.root):
            store.reclaim_rows(unit, staged=True)
        self.assertEqual(list(store.sources(unit, 'doc')), [])

    def test_success_default_no_document_rows_and_final_bytes(self):
        unit,ids=sealed(self.root)
        before=output_hashes(self.root)
        self.assertEqual(compact_unit(self.root,unit.unit_id)['state'],'compacted')
        self.assertFalse(unit.folder.exists())
        self.assertEqual(unit.summary(),{'complete':3})
        self.assertTrue(unit.is_committed())
        self.assertEqual(unit.workable(),[])
        self.assertEqual(unit.states(),{})
        self.assertEqual(output_hashes(self.root),before)
        store=ControlState(self.root)
        with store.connection() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM units').fetchone()[0],1)
            for table in ('exceptions','sources','attempts'):
                self.assertEqual(db.execute('SELECT count(*) FROM '+table).fetchone()[0],0)
        for doc in ids:
            self.assertEqual(pdf_status(self.root,{'unit':unit.unit_id},doc)['status'],'committed')
        # Remove only a validation copy of the PDF index; generation delta rebuilds.
        (self.root/'plan/pdf-exact.sqlite').unlink()
        with sync_pdf_index(self.root,2) as index:
            for doc in ids:self.assertEqual(index.lookup(doc)['unit'],unit.unit_id)

    def test_sparse_exceptions_attempts_and_multisource(self):
        unit,ids=fixtures.CommitAndPublishTests().prepare(self.root,3)
        docs=unit.documents()
        docs[1]['sources'] += [{**docs[1]['sources'][0],'archive':'second.warc','record_offset':999,'zip_member':'docs/f.pdf'}]
        write_atomic(unit.folder/'plan.jsonl.gz',gzip.compress(''.join(json.dumps(d)+'\n' for d in docs).encode()))
        unit.record(ids[1],'extraction_failure',error='read error')
        unit.record(ids[2],'invalid_input',error='invalid')
        generation_proof(self.root,[unit]);run_commit(unit)
        with patch('warc_pipeline._automatic_compaction'),contextlib.redirect_stdout(io.StringIO()):
            command_publish(argparse.Namespace(root=str(self.root),target_documents=25000,flush=True))
        unit.record(ids[1],'extraction_failure',error='second read error')
        # Count/state in commit is unchanged; accumulated attempts must survive.
        self.assertEqual(compact_unit(self.root,unit.unit_id)['state'],'compacted')
        store=ControlState(self.root)
        self.assertEqual(store.snapshot()['sparse_exceptions'],2)
        self.assertEqual(list(store.sources(unit.unit_id,ids[1])),docs[1]['sources'])
        self.assertEqual(HistoricalUnitState(self.root,unit.unit_id).state(ids[1])['failures'],2)
        self.assertEqual(pdf_status(self.root,{'unit':unit.unit_id},ids[2])['status'],'terminal invalid')

    def test_streamed_pathological_provenance_and_arbitrary_key_order(self):
        path=self.root/'plan.gz'
        with gzip.open(path,'wt') as output:
            output.write('{"sources":[')
            for i in range(20000):output.write((',' if i else '')+json.dumps({'record_offset':i,'url':'escaped\\"url'}))
            output.write('],"document_id":"abc"}\n')
        count=0
        for ordinal,source in plan_source_records(path):
            self.assertEqual(ordinal,0);self.assertEqual(source['record_offset'],count);count+=1
        self.assertEqual(count,20000)

    def test_nonterminal_complete_marker_is_insufficient(self):
        unit,_=sealed(self.root)
        unit.record(unit.documents()[0]['document_id'],'pending')
        item=compact_unit(self.root,unit.unit_id)
        self.assertEqual(item['reason'],'journal_nonterminal_or_retryable');self.assertTrue(unit.folder.exists())

    def test_active_reservation_or_claim_refused(self):
        unit,ids=sealed(self.root)
        Admission(self.root).admit(unit,{'document_id':ids[0]},reopen=True)
        with Admission(self.root).claim(unit,{'document_id':ids[0]},'retrying',reopen=True):
            self.assertEqual(compact_unit(self.root,unit.unit_id)['reason'],'active_document_reservation_or_claim')
        self.assertTrue(unit.folder.exists())

    def test_prepared_batch_excludes_compaction_until_normal_release(self):
        from resource_accounting import PreparedWrites
        from resource_admission import mkdir, cleanup
        import common
        unit, ids = sealed(self.root)
        admission = Admission(self.root)
        admission.admit(unit, {'document_id':ids[0]}, reopen=True)
        folder = unit.scratch/ids[0]
        mkdir(folder, parents=True, mode=0o700)
        original = common.write_bytes_secure
        observed = []
        def write(path, data):
            state = json.loads(admission.path.read_text())
            self.assertIn('write_in_progress', state['active'][ids[0]])
            result = compact_unit(self.root, unit.unit_id)
            self.assertIn(result['reason'], ('scratch_or_cleanup_pending',
                                             'active_document_reservation_or_claim'))
            observed.append(result)
            return original(path, data)
        batch = PreparedWrites()
        batch.add(folder/'a', b'a')
        batch.add(folder/'b', b'b')
        with patch('common.write_bytes_secure', side_effect=write): batch.flush()
        self.assertEqual(len(observed), 2)
        cleanup(folder)
        self.assertTrue(admission.release(unit, ids[0]))
        cleanup(unit.scratch)
        self.assertEqual(compact_unit(self.root, unit.unit_id)['state'], 'compacted')

    def test_model_and_commit_lease_refused(self):
        unit,_=sealed(self.root)
        for name in ('lease.json','lease-chandra.json','lease-granite.json'):
            path=unit.folder/name;path.write_text('{}')
            self.assertEqual(compact_unit(self.root,unit.unit_id)['reason'],'stage_lease_or_commit_owner')
            path.unlink()

    def test_unpublished_and_partial_segments_refused(self):
        unit,_=sealed(self.root)
        path=unit.folder/'segments/orphan.partial';path.write_bytes(b'pending')
        self.assertIn('Unpublished',compact_unit(self.root,unit.unit_id)['reason']);path.unlink()
        published=self.root/'dataset/published.json';manifest=json.loads(published.read_text())
        manifest['shards'][0]['segments']=[];write_json(published,manifest)
        self.assertEqual(compact_unit(self.root,unit.unit_id)['reason'],'unpublished_segments')

    def test_index_cursor_and_final_durability_refused(self):
        unit,_=sealed(self.root)
        path=self.root/'dataset/assets/part-00000.tar';data=path.read_bytes();path.write_bytes(data[:-1])
        self.assertEqual(compact_unit(self.root,unit.unit_id)['reason'],'final_artifact_size_mismatch');path.write_bytes(data)
        with sqlite3.connect(self.root/'dataset/indexes/images.sqlite') as db:db.execute('UPDATE groups SET complete=0')
        self.assertEqual(compact_unit(self.root,unit.unit_id)['reason'],'image_exact_import_pending')

    def test_missing_recovery_delta_refused(self):
        unit,_=sealed(self.root)
        (self.root/'plan/generation-0001.hashes').unlink()
        self.assertEqual(compact_unit(self.root,unit.unit_id)['reason'],'unsafe_or_missing_pdf_delta')

    def test_retry_after_compaction_through_same_production_command(self):
        unit,ids=sealed(self.root,{1:'extraction_failure',2:'invalid_input'})
        self.assertEqual(compact_unit(self.root,unit.unit_id)['state'],'compacted')
        args=argparse.Namespace(root=str(self.root),unit=[unit.unit_id],document=None,states=['extraction_failure'],reason='test',reopen=True)
        with contextlib.redirect_stdout(io.StringIO()):command_retry(args)
        retries=selected_units(self.root,[unit.unit_id]);self.assertEqual(len(retries),1)
        retry=retries[0];self.assertEqual([d['document_id'] for d in retry.documents()],[ids[1]])
        self.assertEqual(HistoricalUnitState(self.root,unit.unit_id).state(ids[1])['state'],'pending')
        self.assertEqual(HistoricalUnitState(self.root,unit.unit_id).state(ids[2])['state'],'invalid_input')
        self.assertFalse(unit.folder.exists());self.assertFalse(unit.is_committed())
        self.assertEqual(set(Admission(self.root).snapshot()['active']),{ids[1]})
        target=retry.scratch/ids[1];shutil.copytree(self.root/'saved'/ids[1],target)
        manifest=json.loads((target/'routing_manifest.json').read_text());manifest['source_pdf']=str(target/'source.pdf')
        manifest['pages'][0]['pictures'][0]['image_file']=str(target/'assets/p.png')
        (target/'routing_manifest.json').write_text(json.dumps(manifest))
        retry.record(ids[1],'running',stage='extracted');self.assertEqual(run_commit(retry)['committed'],1)
        with contextlib.redirect_stdout(io.StringIO()):command_publish(argparse.Namespace(root=str(self.root),target_documents=25000,flush=True))
        self.assertFalse(retry.folder.exists())
        self.assertEqual(unit.summary(),{'complete':2,'invalid_input':1})
        self.assertTrue(unit.is_committed())
        self.assertEqual(ControlState(self.root).snapshot()['sparse_exceptions'],1)
        self.assertEqual(list(ControlState(self.root).sources(unit.unit_id,ids[1])),[])

    def test_terminal_invalid_default_retry_does_not_reopen(self):
        unit,ids=sealed(self.root,{1:'invalid_input'});compact_unit(self.root,unit.unit_id)
        with contextlib.redirect_stdout(io.StringIO()):command_retry(argparse.Namespace(root=str(self.root),unit=None,document=None,states=['extraction_failure'],reason='test',reopen=True))
        self.assertEqual(selected_units(self.root,None),[])
        self.assertEqual(HistoricalUnitState(self.root,unit.unit_id).state(ids[1])['state'],'invalid_input')

    def test_retry_requires_reopen_and_preserves_blocked_state(self):
        unit,ids=sealed(self.root,{1:'extraction_failure'});compact_unit(self.root,unit.unit_id)
        args=argparse.Namespace(root=str(self.root),unit=None,document=None,states=['extraction_failure'],reason='test',reopen=False)
        command_retry(args);self.assertEqual(list((self.root/'units').glob('retry-*')),[])
        args.reopen=True
        Admission(self.root).configure({'max_uncompacted_units':1})
        Admission(self.root).admit(WorkUnit(self.root,'other'),{'document_id':'f'*64})
        with contextlib.redirect_stdout(io.StringIO()):command_retry(args)
        self.assertEqual(HistoricalUnitState(self.root,unit.unit_id).state(ids[1])['state'],'extraction_failure')
        self.assertEqual(selected_units(self.root,None),[])

    def test_mixed_status_and_legacy_read(self):
        unit,_=sealed(self.root);compact_unit(self.root,unit.unit_id)
        legacy=WorkUnit(self.root,'g0002-u00000')
        write_atomic(legacy.folder/'plan.jsonl.gz',gzip.compress((json.dumps({'document_id':'0'*64,'sources':[]})+'\n').encode()))
        self.assertEqual(legacy.summary(),{'pending':1})
        output=io.StringIO()
        with contextlib.redirect_stdout(output):command_status(argparse.Namespace(root=str(self.root)))
        result=json.loads(output.getvalue());self.assertEqual(result['documents'],{'complete':3,'pending':1})
        self.assertEqual(result['units'],2)

    def test_all_crash_boundaries_recover_idempotently(self):
        for stage in ('before_transaction','during_transaction','authority_transaction','after_commit','during_cleanup','after_cleanup'):
            with self.subTest(stage=stage),tempfile.TemporaryDirectory() as folder:
                root=Path(folder);unit,ids=sealed(root,{1:'extraction_failure',2:'invalid_input'});before=output_hashes(root)
                process=multiprocessing.get_context('spawn').Process(target=crash,args=(str(root),stage));process.start();process.join(30)
                self.assertEqual(process.exitcode,-signal.SIGKILL)
                authoritative=ControlState(root).get(unit.unit_id)
                if stage in ('before_transaction','during_transaction','authority_transaction'):
                    self.assertIsNone(authoritative);self.assertTrue((unit.folder/'plan.jsonl.gz').exists())
                else:self.assertIsNotNone(authoritative)
                self.assertEqual(compact_unit(root,unit.unit_id)['state'],'compacted')
                self.assertEqual(compact_unit(root,unit.unit_id)['state'],'compacted')
                self.assertEqual(output_hashes(root),before)
                self.assertEqual(unit.summary(),{'complete':1,'extraction_failure':1,'invalid_input':1})
                self.assertEqual(HistoricalUnitState(root,unit.unit_id).state(ids[1])['state'],'extraction_failure')
                self.assertFalse(unit.folder.exists())

    def test_transaction_failure_keeps_legacy_authority(self):
        unit,_=sealed(self.root)
        def fail(stage):
            if stage=='during_transaction':raise sqlite3.OperationalError('injected disk failure')
        item=compact_unit(self.root,unit.unit_id,fail)
        self.assertEqual(item['state'],'compaction_failed');self.assertIsNone(ControlState(self.root).get(unit.unit_id))
        self.assertTrue(unit.folder.exists());self.assertEqual(compact_unit(self.root,unit.unit_id)['state'],'compacted')

    def test_partial_cleanup_failure_visible_and_recoverable(self):
        unit,_=sealed(self.root)
        def fail(stage):
            if stage=='during_cleanup':raise OSError('injected cleanup failure')
        self.assertEqual(compact_unit(self.root,unit.unit_id,fail)['state'],'compaction_failed')
        snapshot=ControlState(self.root).snapshot();self.assertEqual(snapshot['cleanup_pending'],1);self.assertEqual(snapshot['backlog'],1)
        self.assertEqual(compact_available(self.root)['compacted'],1)
        self.assertEqual(ControlState(self.root).snapshot()['cleanup_pending'],0)

    def test_unsafe_and_symlink_paths_refused(self):
        unit,_=sealed(self.root)
        for name in ('','..','../dataset','/tmp/escape','x/y'):
            with self.assertRaises(ValueError):remove_tree(self.root,name)
        for root in ('', '   ', '/', '/tmp'):
            with self.assertRaises(ValueError):remove_tree(root, unit.unit_id)
        external=self.root/'external';external.mkdir();(external/'precious').write_text('keep')
        (unit.folder/'models').mkdir(exist_ok=True)
        (unit.folder/'models/link').symlink_to(external)
        self.assertEqual(compact_unit(self.root,unit.unit_id)['state'],'compaction_failed')
        self.assertEqual((external/'precious').read_text(),'keep')
        (unit.folder/'models/link').unlink()
        original=unit.folder;renamed=self.root/'old';original.rename(renamed);original.symlink_to(renamed,target_is_directory=True)
        with self.assertRaises(ValueError):remove_tree(self.root,unit.unit_id)
        self.assertTrue((renamed/'plan.jsonl.gz').exists())

    def test_protected_root_and_parent_link_refused_without_mutation(self):
        protected=self.root/'archive';protected.mkdir();(protected/'source.warc').write_text('protected')
        with patch.dict(os.environ,{'S1_PROTECTED_ROOTS':str(protected)}):
            with self.assertRaises(ValueError):ControlState(protected)
            with self.assertRaises(ValueError):remove_tree(protected,'g0001-u00000')
        external=self.root/'elsewhere';external.mkdir();(self.root/'units').symlink_to(external,target_is_directory=True)
        with self.assertRaises(ValueError):ControlState(self.root)
        self.assertEqual((protected/'source.warc').read_text(),'protected')

    def test_backlog_high_water_and_resume(self):
        unit,_=sealed(self.root)
        Admission(self.root).configure({'max_uncompacted_units':1})
        other=WorkUnit(self.root,'g0002-u00000')
        with self.assertRaisesRegex(AdmissionBlocked,'control_state_high_water'):Admission(self.root).admit(other,{'document_id':'f'*64})
        self.assertEqual(ControlState(self.root).snapshot()['backlog'],1)
        compact_unit(self.root,unit.unit_id)
        Admission(self.root).admit(other,{'document_id':'f'*64})
        self.assertEqual(set(Admission(self.root).snapshot()['active']),{'f'*64})

    def test_automatic_publish_compacts_real_generation(self):
        unit,ids=fixtures.CommitAndPublishTests().prepare(self.root,2);generation_proof(self.root,[unit]);run_commit(unit)
        with contextlib.redirect_stdout(io.StringIO()):command_publish(argparse.Namespace(root=str(self.root),target_documents=25000,flush=True))
        self.assertFalse(unit.folder.exists());self.assertEqual(unit.summary(),{'complete':2})

    def test_rejected_admission_does_not_leak_control_tickets(self):
        Admission(self.root).configure({'max_active_documents':1})
        Admission(self.root).admit(WorkUnit(self.root,'first'),{'document_id':'0'*64})
        for i in range(5):
            with self.assertRaises(AdmissionBlocked):
                Admission(self.root).admit(WorkUnit(self.root,f'blocked-{i}'),{'document_id':f'{i+1:064x}'})
        self.assertEqual(ControlState(self.root).snapshot()['backlog'],1)
        self.assertEqual(set(Admission(self.root).snapshot()['units']),{'first'})

    def test_abandoned_pre_admission_ticket_is_recovered(self):
        ControlState(self.root).reserve('abandoned',1)
        Admission(self.root).configure({'max_uncompacted_units':1})
        Admission(self.root).admit(WorkUnit(self.root,'live'),{'document_id':'0'*64})
        self.assertEqual(ControlState(self.root).snapshot()['backlog'],1)
        with ControlState(self.root).connection() as db:
            self.assertEqual(db.execute('SELECT unit FROM backlog').fetchone()[0],'live')

    def test_compact_authority_refuses_stale_writers_and_leases(self):
        from work_units import LeaseHeld
        unit,ids=sealed(self.root);compact_unit(self.root,unit.unit_id)
        with self.assertRaises(LeaseHeld):unit.record(ids[0],'pending')
        with self.assertRaises(LeaseHeld):unit.event('stale')
        with self.assertRaises(LeaseHeld):unit.lease().acquire()
        with self.assertRaises(AdmissionBlocked):Admission(self.root).admit(unit,{'document_id':ids[0]},reopen=True)
        self.assertFalse(unit.folder.exists())

    def test_exact_membership_mismatch_and_nonfinal_model_refused(self):
        unit,ids=sealed(self.root)
        with sqlite3.connect(self.root/'plan/pdf-exact.sqlite') as db:
            db.execute('UPDATE hashes SET value=? WHERE digest=?',(json.dumps({'unit':'wrong'}),bytes.fromhex(ids[0])))
        self.assertEqual(compact_unit(self.root,unit.unit_id)['reason'],'pdf_exact_membership_mismatch')
        with sqlite3.connect(self.root/'plan/pdf-exact.sqlite') as db:
            db.execute('UPDATE hashes SET value=? WHERE digest=?',(json.dumps({'unit':unit.unit_id}),bytes.fromhex(ids[0])))
        (unit.folder/'models').mkdir()
        (unit.folder/'models/chandra.tasks.jsonl').write_text(json.dumps({'key':'not-final','doc':ids[0],'task':{}})+'\n')
        self.assertEqual(compact_unit(self.root,unit.unit_id)['reason'],'model_task_not_final')
        self.assertIsNone(ControlState(self.root).get(unit.unit_id))

    def test_compaction_overlaps_unrelated_active_work_and_status(self):
        import threading
        unit,_=sealed(self.root)
        staged=threading.Event();proceed=threading.Event();result=[]
        def checkpoint(stage):
            if stage=='before_transaction':staged.set();proceed.wait(10)
        thread=threading.Thread(target=lambda:result.append(compact_unit(self.root,unit.unit_id,checkpoint)))
        thread.start();self.assertTrue(staged.wait(10))
        other=WorkUnit(self.root,'g0002-u00000')
        Admission(self.root).admit(other,{'document_id':'f'*64})
        output=io.StringIO()
        started=time.monotonic()
        with contextlib.redirect_stdout(output):command_status(argparse.Namespace(root=str(self.root)))
        self.assertEqual(json.loads(output.getvalue())['documents']['complete'],3)
        self.assertLess(time.monotonic()-started,5)
        proceed.set();thread.join(15);self.assertFalse(thread.is_alive())
        self.assertEqual(result[0]['state'],'compacted')
        self.assertEqual(set(Admission(self.root).snapshot()['active']),{'f'*64})

    def test_malformed_database_cleanup_locator_refused(self):
        unit,_=sealed(self.root);compact_unit(self.root,unit.unit_id)
        before=output_hashes(self.root)
        with ControlState(self.root).connection() as db,db:
            db.execute("UPDATE units SET unit='../dataset',cleanup_pending=1")
        with self.assertRaises(ValueError):compact_available(self.root)
        self.assertEqual(output_hashes(self.root),before)

    def test_duplicate_unit_default_and_zero_document_control_rows(self):
        from work_units import plan_generation, unit_ids
        unit,ids=sealed(self.root)
        stream=self.root/'discovery/again.jsonl';stream.parent.mkdir()
        with stream.open('w') as output:
            for document in unit.documents():
                for source in document['sources']:
                    output.write(json.dumps({'type':'candidate','kind':'pdf',**source})+'\n')
        manifest=plan_generation(self.root,2,[stream],10)
        from generation_plan import materialize_unit
        duplicate=materialize_unit(self.root,unit_ids(manifest)[0])
        for document in duplicate.documents():duplicate.record(document['document_id'],'duplicate',duplicate_of_unit=document['duplicate_of_unit'])
        run_commit(duplicate)
        with contextlib.redirect_stdout(io.StringIO()):command_publish(argparse.Namespace(root=str(self.root),target_documents=25000,flush=True))
        self.assertFalse(duplicate.folder.exists());self.assertEqual(duplicate.summary(),{'duplicate':3})
        self.assertEqual(ControlState(self.root).snapshot()['sparse_exceptions'],0)

    def test_retry_construction_never_loads_full_source_arrays(self):
        unit,_=sealed(self.root,{1:'extraction_failure'});compact_unit(self.root,unit.unit_id)
        with patch.object(WorkUnit,'documents',side_effect=AssertionError('full source array load')),contextlib.redirect_stdout(io.StringIO()):
            command_retry(argparse.Namespace(root=str(self.root),unit=[unit.unit_id],document=None,states=['extraction_failure'],reason='streaming',reopen=True))
        self.assertEqual(ControlState(self.root).snapshot()['documents'],{'complete':2,'pending':1})

    def test_model_retry_attempt_counts_and_retry_base_survive(self):
        from work_units import append_jsonl
        unit,ids=sealed(self.root,{1:'extraction_failure'})
        folder=unit.folder/'models';folder.mkdir()
        key=ids[1]+':chandra:1:0'
        (folder/'chandra.tasks.jsonl').write_text(json.dumps({'key':key,'doc':ids[1],'task':{'page_number':1}})+'\n')
        (folder/'chandra.results.jsonl').write_text(json.dumps({'key':key,'doc':ids[1],'attempt':3,'final':True,'status':'failed'})+'\n')
        compact_unit(self.root,unit.unit_id)
        with contextlib.redirect_stdout(io.StringIO()):command_retry(argparse.Namespace(root=str(self.root),unit=[unit.unit_id],document=None,states=['extraction_failure'],reason='attempt parity',reopen=True))
        retry=selected_units(self.root,[unit.unit_id])[0]
        result=list(read_jsonl(retry.folder/'models/chandra.results.jsonl'))[-1]
        self.assertEqual(result['attempt'],3);self.assertEqual(result['retry_base'],3);self.assertFalse(result['final'])
        self.assertEqual(HistoricalUnitState(self.root,unit.unit_id).state(ids[1])['failures'],1)

    def test_repeated_failed_retries_keep_latest_model_attempt_owner(self):
        unit, ids = sealed(self.root, {1: 'extraction_failure'})
        doc = ids[1]
        key = doc+':chandra:1:0'
        folder = unit.folder/'models'
        folder.mkdir()
        (folder/'chandra.tasks.jsonl').write_text(
            json.dumps({'key': key, 'doc': doc, 'task': {}})+'\n')
        (folder/'chandra.results.jsonl').write_text(json.dumps(
            {'key': key, 'doc': doc, 'attempt': 3, 'final': True,
             'status': 'failed'})+'\n')
        self.assertEqual(compact_unit(self.root, unit.unit_id)['state'], 'compacted')
        args = argparse.Namespace(root=str(self.root), unit=[unit.unit_id],
            document=[doc], states=['extraction_failure'], reason='repeat', reopen=True)
        store = ControlState(self.root)
        original_sources = list(store.sources(unit.unit_id, doc))
        for failures in (2, 3):
            with contextlib.redirect_stdout(io.StringIO()):
                command_retry(args)
            retry = selected_units(self.root, [unit.unit_id])[0]
            result = list(read_jsonl(retry.folder/'models/chandra.results.jsonl'))[-1]
            self.assertEqual(result['attempt'], 3)
            self.assertEqual(result['retry_base'], 3)
            retry.record(doc, 'extraction_failure', error='still intentionally failed')
            run_commit(retry)
            with contextlib.redirect_stdout(io.StringIO()):
                command_publish(argparse.Namespace(root=str(self.root),
                    target_documents=25000, flush=True))
            exception = store.exception(unit.unit_id, doc)
            self.assertEqual(exception['entry']['failures'], failures)
            self.assertEqual(exception['entry']['model_attempt_unit'], retry.unit_id)
            self.assertFalse(retry.folder.exists())
            self.assertEqual(list(store.sources(unit.unit_id, doc)), original_sources)
            with store.connection() as db:
                self.assertEqual(db.execute('SELECT unit,attempt FROM attempts').fetchall(),
                                 [(retry.unit_id, 3)])
            self.assertEqual(unit.summary(), {'complete': 2, 'extraction_failure': 1})
        with contextlib.redirect_stdout(io.StringIO()):
            command_retry(args)
        retry = selected_units(self.root, [unit.unit_id])[0]
        self.assertEqual(list(read_jsonl(retry.folder/'models/chandra.results.jsonl'))[-1]['attempt'], 3)
        self.assertEqual(HistoricalUnitState(self.root, unit.unit_id).state(doc)['failures'], 3)

    def test_compact_status_and_retry_adjustment_share_state_ownership(self):
        import threading
        unit, ids = sealed(self.root, {1: 'extraction_failure'})
        doc = ids[1]
        compact_unit(self.root, unit.unit_id)
        args = argparse.Namespace(root=str(self.root), unit=[unit.unit_id],
            document=[doc], states=['extraction_failure'], reason='status', reopen=True)
        with contextlib.redirect_stdout(io.StringIO()):
            command_retry(args)
        store = ControlState(self.root)
        keys = store.exception_keys
        acquired = threading.Event()
        started = threading.Event()
        def writer():
            started.set()
            with store.connection() as db, db:
                acquired.set()
                summary = json.loads(db.execute(
                    'SELECT summary FROM units WHERE unit=?', (unit.unit_id,)).fetchone()[0])
                summary['states'] = {'complete': 2, 'invalid_input': 1}
                entry = json.loads(db.execute(
                    'SELECT entry FROM exceptions WHERE unit=? AND doc=?',
                    (unit.unit_id, doc)).fetchone()[0])
                entry['state'] = 'invalid_input'
                db.execute('UPDATE units SET summary=? WHERE unit=?',
                           (json.dumps(summary), unit.unit_id))
                db.execute('UPDATE exceptions SET entry=? WHERE unit=? AND doc=?',
                           (json.dumps(entry), unit.unit_id, doc))
        thread = threading.Thread(target=writer)
        def wait_for_writer(*args, **kwargs):
            thread.start()
            self.assertTrue(started.wait(2))
            self.assertFalse(acquired.wait(.1))
            yield from keys(*args, **kwargs)
        with patch.object(store, 'exception_keys', wait_for_writer):
            self.assertEqual(store.snapshot()['documents'], {'complete': 2, 'pending': 1})
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertTrue(acquired.is_set())
        self.assertEqual(store.snapshot()['documents'], {'complete': 2, 'pending': 1})

    def test_cross_process_ownership_normal_and_sigkill(self):
        context=multiprocessing.get_context('spawn')
        for kill in (False,True):
            ready=context.Event();release=context.Event();entered=context.Event()
            a=context.Process(target=hold,args=(str(self.root),ready,release));a.start();self.assertTrue(ready.wait(10))
            b=context.Process(target=wait_for_owner,args=(str(self.root),entered));b.start();self.assertFalse(entered.wait(.4))
            if kill:os.kill(a.pid,signal.SIGKILL)
            else:release.set()
            a.join(10);self.assertTrue(entered.wait(10));b.join(10);self.assertEqual(b.exitcode,0)


if __name__=='__main__':unittest.main()
