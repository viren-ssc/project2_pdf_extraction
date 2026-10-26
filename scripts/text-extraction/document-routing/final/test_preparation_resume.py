"""Preparation interruption at the real durable inspection/widgets boundary."""
import gzip
import hashlib
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from common import write_bytes_secure
from resource_admission import Admission
from work_units import WorkUnit, write_atomic, read_jsonl
import inspection
import unit_runner

class Interrupted(BaseException):
    pass

class PreparationResumeTests(unittest.TestCase):
    def setUp(self):
        import fitz
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        pdf = fitz.open(); page = pdf.new_page(); page.insert_text((30,30),'Preparation recovery document')
        data = pdf.tobytes(); pdf.close()
        self.doc = hashlib.sha256(data).hexdigest()
        src = self.root/'input.pdf'; write_bytes_secure(src,data)
        self.unit = WorkUnit(self.root,'g0001-u00000')
        self.document = dict(document_id=self.doc,sources=[dict(archive=str(src),record_offset=0,sha256=self.doc,size_bytes=len(data))])
        write_atomic(self.unit.folder/'plan.jsonl.gz',gzip.compress((json.dumps(self.document)+'\n').encode()))
        Admission(self.root).configure(dict(max_active_documents=4))
        self.folder = self.unit.scratch/self.doc

    def run_cpu(self, stop=False, fail=False):
        original = inspection.write_json
        def write(path,value):
            original(path,value)
            if stop and path.name=='pymupdf_inspection.json':
                raise Interrupted()
        def extract(unit,ids,workers,callback,prepare):
            for doc in ids:
                with ExitStack() as ownership:
                    if not prepare(doc,ownership):continue
                    try:
                        json.loads((unit.scratch/doc/'forms/native_widgets.json').read_text())
                        if fail:raise RuntimeError('genuine extraction error')
                        callback(dict(doc=doc,ok=True))
                    except Exception as error:
                        callback(dict(doc=doc,ok=False,state='extraction_failure',error=str(error)))
        with patch('inspection.write_json',write),patch('unit_runner._extract',extract):
            return unit_runner.run_cpu(self.unit,[],workers=1)

    def test_real_interruption_before_widgets_replays_without_false_failure(self):
        with self.assertRaises(Interrupted):self.run_cpu(stop=True)
        self.assertTrue((self.folder/'pymupdf_inspection.json').is_file())
        self.assertFalse((self.folder/'forms/native_widgets.json').exists())
        result=self.run_cpu()
        self.assertEqual(result['failed'],0)
        self.assertEqual(result['extracted'],1)
        self.assertTrue((self.folder/'forms/native_widgets.json').is_file())

    def prepare_only(self):
        stage=unit_runner._cpu_stage(self.unit,[],0)
        with ExitStack() as ownership:
            self.assertTrue(stage.prepare(self.doc,ownership))
        return self.unit.states()[self.doc]

    def test_repeated_interruption_then_success_has_one_cpu_success(self):
        for _ in range(2):
            with self.assertRaises(Interrupted):self.run_cpu(stop=True)
            self.assertEqual(self.unit.states()[self.doc]['stage'],'preparing')
        self.assertEqual(self.run_cpu()['extracted'],1)
        self.assertEqual(self.run_cpu()['extracted'],0)
        success=[r for r in read_jsonl(self.unit.journal_path) if r.get('stage')=='extracted']
        self.assertEqual(len(success),1)

    def test_completed_preparation_is_reused(self):
        entry=self.prepare_only()
        self.assertEqual(entry['preparation']['version'],1)
        with patch('unit_runner._materialize_and_inspect',side_effect=AssertionError('unnecessary replay')):
            self.assertEqual(self.run_cpu()['extracted'],1)

    def test_historical_inspected_with_valid_sidecars_is_reused(self):
        self.prepare_only()
        self.unit.record(self.doc,'running',stage='inspected')
        with patch('unit_runner._materialize_and_inspect',side_effect=AssertionError('legacy replay')):
            self.assertEqual(self.run_cpu()['extracted'],1)

    def test_two_valid_files_without_authority_are_replayed(self):
        self.prepare_only();self.unit.record(self.doc,'running',stage='preparing')
        with patch('unit_runner._materialize_and_inspect',wraps=unit_runner._materialize_and_inspect) as replay:
            self.assertEqual(self.run_cpu()['extracted'],1)
            self.assertEqual(replay.call_count,1)

    def test_widgets_only_replays(self):
        self.prepare_only()
        (self.folder/'pymupdf_inspection.json').unlink()
        self.assertEqual(self.run_cpu()['extracted'],1)

    def test_invalid_required_outputs_replay(self):
        for name,payload in [('pymupdf_inspection.json',b''),('pymupdf_inspection.json',b'{'),
             ('pymupdf_inspection.json',b'[]'),('forms/native_widgets.json',b''),
             ('forms/native_widgets.json',b'{'),('forms/native_widgets.json',b'{}'),
             ('forms/native_widgets.json',b'[1]'),('forms/native_widgets.json',b'[{"page_number":"one"}]')]:
            with self.subTest(name=name,payload=payload):
                self.prepare_only()
                write_bytes_secure(self.folder/name,payload)
                self.prepare_only()
                self.assertTrue(unit_runner.reusable_preparation(self.unit.states()[self.doc],self.folder,self.doc))

    def test_native_text_corruption_and_source_mismatch_are_rejected(self):
        entry=self.prepare_only()
        write_bytes_secure(self.folder/'pages/native-text/page_001.txt',b'changed')
        self.assertFalse(unit_runner.reusable_preparation(entry,self.folder,self.doc))
        self.prepare_only()
        write_bytes_secure(self.folder/'source.pdf',b'wrong PDF')
        self.assertFalse(unit_runner.reusable_preparation(self.unit.states()[self.doc],self.folder,self.doc))

    def test_repair_retains_unrelated_document_state(self):
        with self.assertRaises(Interrupted):self.run_cpu(stop=True)
        write_bytes_secure(self.folder/'unrelated-evidence.json',b'authoritative elsewhere')
        self.assertEqual(self.run_cpu()['extracted'],1)
        self.assertEqual((self.folder/'unrelated-evidence.json').read_bytes(),b'authoritative elsewhere')

    def test_genuine_extraction_failure_keeps_retry_limit(self):
        result=self.run_cpu(fail=True)
        self.assertEqual(result['failed'],1)
        self.assertEqual(self.run_cpu(fail=True)['failed'],0)
        self.assertEqual(self.unit.states()[self.doc]['state'],'extraction_failure')

    def test_genuine_inspection_failure_never_marks_complete(self):
        with patch('unit_runner._materialize_and_inspect',side_effect=ValueError('bad PDF')):
            self.assertEqual(self.run_cpu()['failed'],1)
        self.assertNotEqual(self.unit.states()[self.doc].get('stage'),'inspected')
