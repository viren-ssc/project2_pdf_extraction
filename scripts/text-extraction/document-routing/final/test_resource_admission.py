"""Admission, real artifact budgets, process races and lifecycle interruption."""
import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
from resource_admission import Admission, AdmissionBlocked, ResourcePaused, BoundedBuffer, census
from work_units import WorkUnit, write_atomic, append_jsonl, read_jsonl
from common import write_bytes_secure
from unit_runner import run_cpu, run_models, run_commit
from warc_pipeline import command_publish, command_retry
import test_s1_pipeline as s1_tests


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.a = Admission(self.root)

    def unit(self, name='g0001-u00000', count=1):
        unit = WorkUnit(self.root, name)
        docs = [{'document_id':hashlib.sha256(f'{name}-{i}'.encode()).hexdigest(),
                 'sources':[{'archive':'/protected/source.warc.gz','record_offset':i,'sha256':'unused','size_bytes':1}]} for i in range(count)]
        write_atomic(unit.folder / 'plan.jsonl.gz', gzip.compress(''.join(json.dumps(x)+'\n' for x in docs).encode()))
        return unit

    def prepared(self):
        return s1_tests.CommitAndPublishTests().prepare(self.root, 1)

    def publish(self):
        command_publish(argparse.Namespace(root=str(self.root), target_documents=25000, flush=True))

    def test_admit_idempotent_restart_and_block_second(self):
        self.a.configure({'max_active_documents':1})
        first = self.unit(); second = self.unit('g0002-u00000')
        original = self.a.admit(first)
        self.assertEqual(Admission(self.root).admit(first), original)
        with self.assertRaises(AdmissionBlocked):
            Admission(self.root).admit(second)
        self.assertFalse(second.scratch.exists())
        self.assertEqual(self.a.snapshot()['telemetry']['active_units'], 1)

    def test_snapshot_optional_inspection_parent_replaced_after_ledger_read(self):
        import shutil
        unit = self.unit()
        self.a.admit(unit)
        doc = next(iter(self.a.read_state()['active']))
        folder = unit.scratch / doc
        folder.mkdir(parents=True, exist_ok=True)
        inspection = folder / 'pymupdf_inspection.json'
        inspection.write_text('{"page_count": 4}')
        before = self.a.path.read_bytes()
        self.assertEqual(self.a.snapshot()['telemetry']['pages_in_scratch'], 4)
        original = self.a.read_state
        def stale_view():
            view = original()
            # A real filesystem ENOTDIR, not a mocked raised exception. The
            # observation sees a stale hierarchy after reading its ledger view.
            shutil.rmtree(folder)
            folder.write_text('replacement object')
            return view
        with patch.object(self.a, 'read_state', side_effect=stale_view):
            view = self.a.snapshot()
        self.assertEqual(view['telemetry']['pages_in_scratch'], 0)
        self.assertEqual(self.a.path.read_bytes(), before)
        self.assertIsNone(view.get('fatal_error'))
        self.assertEqual(set(view['active']), {doc})

    def test_snapshot_optional_inspection_unexpected_errors_propagate(self):
        import errno
        unit = self.unit()
        self.a.admit(unit)
        doc = next(iter(self.a.read_state()['active']))
        target = unit.scratch / doc / 'pymupdf_inspection.json'
        original = Path.read_text
        before = self.a.path.read_bytes()
        for error in (PermissionError(errno.EACCES, 'denied'),
                      PermissionError(errno.EPERM, 'forbidden'),
                      OSError(errno.EIO, 'I/O failure'),
                      OSError(errno.ENOSPC, 'no space')):
            def read(path, *args, **kwargs):
                if path == target:
                    raise error
                return original(path, *args, **kwargs)
            with self.subTest(errno=error.errno), patch.object(Path, 'read_text', read):
                with self.assertRaises(type(error)) as caught:
                    self.a.snapshot()
                self.assertEqual(caught.exception.errno, error.errno)
            self.assertEqual(self.a.path.read_bytes(), before)

    def test_snapshot_optional_inspection_malformed_data_propagates(self):
        unit = self.unit()
        self.a.admit(unit)
        doc = next(iter(self.a.read_state()['active']))
        folder = unit.scratch / doc
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'pymupdf_inspection.json').write_text('{broken')
        before = self.a.path.read_bytes()
        with self.assertRaises(json.JSONDecodeError):
            self.a.snapshot()
        self.assertEqual(self.a.path.read_bytes(), before)

    def test_process_reconstruction_and_concurrent_admission(self):
        self.a.configure({'max_active_documents':1})
        first = self.unit(); second = self.unit('g0002-u00000')
        code = """import sys,json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from resource_admission import Admission,AdmissionBlocked
from work_units import WorkUnit
try:r=Admission(Path(sys.argv[2])).admit(WorkUnit(Path(sys.argv[2]),sys.argv[3]));print('admitted')
except AdmissionBlocked:print('blocked')
"""
        procs=[subprocess.Popen([sys.executable,'-B','-c',code,str(Path(__file__).parent),str(self.root),u.unit_id],stdout=subprocess.PIPE,text=True) for u in [first,second]]
        outcomes=[p.communicate(timeout=30)[0].strip() for p in procs]
        self.assertEqual(sorted(outcomes), ['admitted','blocked'])
        self.assertEqual(len(self.a.snapshot()['active']),1)

    def test_active_document_limit_does_not_mark_pdf_failed(self):
        unit=self.unit(count=101)
        # A large bookkeeping unit no longer requires bulk CPU admission.
        with self.assertRaises(AdmissionBlocked) as caught:self.a.admit(unit)
        self.assertEqual(caught.exception.detail['counter'],'active_documents')
        self.assertEqual(unit.states(),{})
        self.assertFalse(unit.scratch.exists())

    def test_entry_reservations_existing_plus_proposed(self):
        self.a.configure({'max_temp_entries':2000,'safety_entries':0})
        first=self.unit();second=self.unit('g0002-u00000')
        self.a.admit(first)
        with self.assertRaises(AdmissionBlocked) as caught:self.a.admit(second)
        self.assertEqual(caught.exception.detail['counter'],'reserved_entries')

    def test_byte_reservations_existing_plus_proposed(self):
        self.a.configure({'max_temp_bytes':500_000_000,'safety_bytes':0})
        self.a.admit(self.unit())
        with self.assertRaises(AdmissionBlocked) as caught:self.a.admit(self.unit('g0002-u00000'))
        self.assertEqual(caught.exception.detail['counter'],'reserved_bytes')

    def test_safety_reserve_is_not_available_for_admission(self):
        self.a.configure({'max_temp_bytes':350_000_000,'safety_bytes':100_000_000})
        with self.assertRaises(AdmissionBlocked):self.a.admit(self.unit())
        self.assertEqual(self.a.snapshot()['active'],{})

    def test_oversized_unit_detected_before_any_materialization(self):
        unit=self.unit(count=2)
        self.a.configure({'max_temp_entries':2000,'safety_entries':0})
        with patch('unit_runner._materialize_and_inspect') as materialize:
            with self.assertRaises(AdmissionBlocked):self.a.admit(unit)
        materialize.assert_not_called()
        self.assertEqual(self.a.snapshot()['active'],{})

    def test_buffer_caps_image_or_parquet_before_disk_creation(self):
        unit=self.unit();self.a.admit(unit);self.a.configure({'max_artifact_bytes':64})
        target=unit.scratch/unit.documents()[0]['document_id']/'image.png'
        with self.assertRaises(ResourcePaused):
            with BoundedBuffer(target) as output:output.write(b'x'*65)
        self.assertFalse(target.exists())
        self.assertEqual(len(self.a.snapshot()['active']),1)

    def test_inflight_entry_limit_blocks_before_new_directory(self):
        unit=self.unit()
        self.a.configure({'max_temp_entries':4,'reserve_entries_per_document':1,'safety_entries':0})
        self.a.admit(unit)
        target=unit.scratch/unit.documents()[0]['document_id']/'crop.png'
        with self.assertRaises(ResourcePaused):write_bytes_secure(target,b'x')
        self.assertFalse(unit.scratch.exists())


    def test_actual_high_water_stops_writes_without_source_mutation(self):
        unit=self.unit();source=self.root/'source.pdf';source.write_bytes(b'%PDF immutable')
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        self.a.configure({'reserve_bytes_per_document':1,'reserve_entries_per_document':1,
                          'safety_entries':0,'safety_bytes':0,'allocation_quantum':2*os.statvfs(self.root).f_frsize,
                          'max_temp_bytes':100000,'max_artifact_bytes':100000})
        self.a.admit(unit)
        target=unit.scratch/unit.documents()[0]['document_id']/'crop.png'
        with self.assertRaises(ResourcePaused):write_bytes_secure(target,b'x'*100000)
        self.assertFalse(target.exists());self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),digest)

    def test_concurrent_writers_cannot_both_spend_same_headroom(self):
        unit=self.unit();quantum=2*os.statvfs(self.root).f_frsize
        self.a.configure({'reserve_bytes_per_document':1,'reserve_entries_per_document':1,
                          'safety_entries':0,'safety_bytes':0,'allocation_quantum':quantum,
                          'max_temp_bytes':100000000,'max_artifact_bytes':200000})
        self.a.admit(unit)
        from resource_admission import mkdir
        mkdir(unit.scratch/unit.documents()[0]['document_id'], parents=True)
        initial=self.a.snapshot()['telemetry']['usage']['allocated_bytes']
        cap=initial+2*quantum+180000+1000
        self.a.configure({'max_temp_bytes':cap})
        code="""import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from common import write_bytes_secure
from resource_admission import ResourcePaused
try:write_bytes_secure(Path(sys.argv[2]),b'x'*180000);print('written')
except ResourcePaused:print('paused')
"""
        procs=[subprocess.Popen([sys.executable,'-B','-c',code,str(Path(__file__).parent),str(unit.scratch/unit.documents()[0]['document_id']/f'crop{i}.png')],stdout=subprocess.PIPE,text=True) for i in range(2)]
        outcomes=[p.communicate(timeout=30)[0].strip() for p in procs]
        self.assertEqual(sorted(outcomes),['paused','written'])
        self.assertLessEqual(self.a.snapshot()['telemetry']['usage']['allocated_bytes'],cap)

    def test_cpu_finishes_gpu_never_starts_commit_never_runs(self):
        self.a.configure({'max_active_documents':1})
        unit,ids=self.prepared();second=self.unit('g0002-u00000')
        key=ids[0]+':chandra:1:0'
        append_jsonl(unit.folder/'models/chandra.tasks.jsonl',[{'key':key,'doc':ids[0],'task':{}}])
        snapshot=Admission(self.root).snapshot()
        self.assertEqual(snapshot['telemetry']['pending_tasks'],1)
        with self.assertRaises(AdmissionBlocked):self.a.admit(second)
        self.assertEqual(run_commit(unit)['committed'],0)
        self.assertTrue(unit.scratch.exists());self.assertFalse(unit.is_committed())

    def test_gpu_cancellation_and_terminal_failed_model_results(self):
        unit,ids=self.prepared();key=ids[0]+':chandra:1:0'
        append_jsonl(unit.folder/'models/chandra.tasks.jsonl',[{'key':key,'doc':ids[0],'task':{}}])
        with patch('unit_runner._run_chandra_task',side_effect=SystemExit('cancel')):
            with self.assertRaises(SystemExit):run_models(unit,'chandra','unused','unused',1)
        self.assertEqual(len(Admission(self.root).snapshot()['active']),1)
        with patch('unit_runner._run_chandra_task',return_value={'status':'failed'}):
            result=run_models(unit,'chandra','unused','unused',1)
        self.assertEqual(result['failed'],1)
        self.assertEqual(self.a.snapshot()['telemetry']['pending_tasks'],0)
        # Model finality alone must not retire.
        self.assertFalse(self.a.retire(unit));self.assertTrue(unit.scratch.exists())
        self.assertEqual(run_commit(unit)['committed'],1)
        self.assertFalse(self.a.retire(unit));self.publish()
        self.assertEqual(self.a.snapshot()['active'],{})

    def test_committed_staging_remains_charged_until_publish(self):
        unit,ids=self.prepared();second=self.unit('g0002-u00000')
        self.assertEqual(run_commit(unit)['committed'],1)
        self.assertFalse(unit.scratch.exists());self.assertTrue(unit.is_committed())
        snap=self.a.snapshot();self.assertGreater(snap['telemetry']['staging']['allocated_bytes'],0)
        self.assertFalse(self.a.retire(unit))
        # Processing capacity is released; unpublished staging remains charged.
        self.assertEqual(self.a.snapshot()['active'],{})
        self.assertGreater(self.a.snapshot()['telemetry']['staging']['allocated_bytes'],0)
        self.publish();snap=self.a.snapshot();self.assertEqual(snap['active'],{})
        self.assertEqual(snap['retirements'],1);self.assertFalse(self.a.retire(unit))
        self.a.admit(second)

    def test_publication_target_without_flush_does_not_retire(self):
        unit,_=self.prepared();run_commit(unit)
        command_publish(argparse.Namespace(root=str(self.root),target_documents=25000,flush=False))
        self.assertEqual(self.a.snapshot()['active'],{})
        self.assertIn(unit.unit_id,self.a.snapshot()['units'])
        self.publish();self.assertEqual(self.a.snapshot()['active'],{})

    def test_segment_before_journal_interruption_recovers_and_stays_charged(self):
        unit,ids=self.prepared();original=unit.record_many
        def interrupt(entries):
            entries=list(entries)
            if any(state=='complete' for _,state,_ in entries):raise SystemExit('crash')
            return original(entries)
        unit.record_many=interrupt
        with self.assertRaises(SystemExit):run_commit(unit)
        self.assertEqual(len(Admission(self.root).snapshot()['active']),1)
        unit.record_many=original
        self.assertEqual(run_commit(unit)['committed'],0)
        self.assertEqual(unit.states()[ids[0]]['state'],'complete')
        self.assertFalse(self.a.retire(unit));self.publish();self.assertEqual(self.a.snapshot()['active'],{})

    def test_partial_cleanup_failure_retains_reservation_and_retries(self):
        unit,ids=self.prepared()
        import shutil
        original=shutil.rmtree
        def fail(path,*args,**kwargs):
            if Path(path)==unit.scratch/ids[0]:
                next(Path(path).glob('*.json')).unlink()
                raise PermissionError('simulated cleanup refusal')
            return original(path,*args,**kwargs)
        with patch('resource_admission.shutil.rmtree',side_effect=fail):result=run_commit(unit)
        self.assertEqual(result['reason'],'cleanup_incomplete')
        self.assertEqual(len(self.a.snapshot()['active']),1);self.assertTrue(unit.scratch.exists())
        run_commit(unit);self.publish();self.assertFalse(unit.scratch.exists());self.assertEqual(self.a.snapshot()['active'],{})

    def test_retry_reopen_reacquires_and_blocks_if_another_unit_active(self):
        self.a.configure({'max_active_documents':1})
        unit,ids=self.prepared();run_commit(unit);self.publish()
        unit.record(ids[0],'validation_failure',error='explicit reopen test')
        second=self.unit('g0002-u00000');self.a.admit(second)
        args=argparse.Namespace(root=str(self.root),unit=[unit.unit_id],states=['validation_failure'],reason='test',reopen=True)
        command_retry(args)
        self.assertTrue(unit.is_committed());self.assertEqual(unit.states()[ids[0]]['state'],'validation_failure')
        # Fresh capacity via terminal empty second unit.
        second.record(second.documents()[0]['document_id'],'invalid_input',error='fixture')
        run_commit(second);self.publish();command_retry(args)
        self.assertFalse(unit.is_committed());self.assertEqual(unit.states()[ids[0]]['state'],'pending')
        self.assertIn(unit.unit_id,self.a.snapshot()['units'])

    def test_oversized_source_is_retryable_pause_not_invalid_input(self):
        unit=self.unit();self.a.configure({'max_artifact_bytes':4096})
        # Source must never be opened when its declared size exceeds capacity.
        doc=unit.documents()[0];doc['sources'][0]['size_bytes']=10000
        write_atomic(unit.folder/'plan.jsonl.gz',gzip.compress((json.dumps(doc)+'\n').encode()))
        with patch('warc_sources.materialize') as materialize:
            result=run_cpu(unit,[])
        self.assertEqual(result['reason'],'oversized_document');materialize.assert_not_called()
        self.assertFalse(any(x['state'] in ('invalid_input','resource_failure') for x in unit.states().values()))
        self.assertIn(unit.unit_id,self.a.snapshot()['units'])

    def test_orphan_staged_partial_prevents_retirement(self):
        unit,_=self.prepared();run_commit(unit)
        partial=unit.folder/'segments/.seg-orphan.partial';write_bytes_secure(partial,b'partial')
        self.publish();self.assertFalse(self.a.retire(unit));self.assertIn(unit.unit_id,self.a.snapshot()['units'])
        partial.unlink();self.assertTrue(self.a.retire(unit))

    def test_renamed_unpublished_shard_is_charged_until_manifest(self):
        unit=self.unit();self.a.admit(unit)
        final=self.root/'dataset/documents/part-00000.parquet'
        write_bytes_secure(final,b'x'*10000)
        before=self.a.snapshot()['telemetry']['usage']['allocated_bytes']
        from work_units import write_json
        write_json(self.root/'dataset/published.json', {'shards':[{'shard':'part-00000','segments':[]}], 'assets':{}})
        self.a.published(1)
        after=self.a.snapshot()['telemetry']['usage']['allocated_bytes']
        self.assertGreater(before,after)

    def test_protected_root_refused_before_ledger_lock_or_source_write(self):
        protected=self.root/'protected';protected.mkdir()
        with patch.dict(os.environ, {'S1_PROTECTED_ROOTS':str(protected)}):
            with self.assertRaises(ValueError):Admission(protected)
        self.assertEqual(list(protected.iterdir()), [])

    def test_image_encoder_keeps_exact_png_bytes(self):
        from PIL import Image
        from common import replace_output_file
        unit=self.unit();self.a.admit(unit)
        image=Image.new('RGB',(17,23),(20,70,190))
        golden=self.root/'golden.png';image.save(golden)
        output=unit.scratch/unit.documents()[0]['document_id']/'crop.png'
        replace_output_file(output,image.save)
        self.assertEqual(output.read_bytes(),golden.read_bytes())

    def test_pdf_render_buffer_keeps_exact_png_bytes(self):
        import pymupdf
        from common import replace_output_file
        unit=self.unit();self.a.admit(unit)
        with pymupdf.open() as pdf:
            page=pdf.new_page(width=100,height=100);page.insert_text((10,30),'audit')
            pixmap=page.get_pixmap(dpi=150,alpha=False)
            golden=self.root/'golden.png';pixmap.save(golden)
            output=unit.scratch/unit.documents()[0]['document_id']/'page.png'
            replace_output_file(output,lambda handle:handle.write(pixmap.tobytes('png')))
        self.assertEqual(output.read_bytes(),golden.read_bytes())

    def test_explicit_protected_root_keyword_refused_before_admission(self):
        protected=self.root/'extra-protected';protected.mkdir()
        unit=WorkUnit(protected,'g0001-u00000')
        with self.assertRaises(ValueError):run_cpu(unit,protected=[protected])
        self.assertEqual(list(protected.iterdir()),[])

    def test_legacy_untracked_scratch_fails_closed(self):
        first=self.unit();second=self.unit('g0002-u00000');second.scratch.mkdir(parents=True)
        with self.assertRaises(AdmissionBlocked) as caught:self.a.admit(first)
        self.assertEqual(caught.exception.detail['reason'],'unaccounted_existing_work')
        self.assertFalse(first.scratch.exists())


if __name__=='__main__':unittest.main()
