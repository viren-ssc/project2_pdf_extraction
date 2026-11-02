"""Q2 publication, coverage, compatibility and durable evidence regressions."""
from __future__ import annotations
import copy
import json
import tempfile
import unittest
from pathlib import Path
import content_coverage as C
import document_assembly as A
from test_document_assembly import AssemblyIntegrationTests, write_json

class VisualPublicationTests(unittest.TestCase):

    def visual(self, root, summary='The chart compares annual sales.', data='Year,Sales\n2020,10\n2021,20', **changes):
        folder = root / 'charts/v'
        folder.mkdir(parents=True, exist_ok=True)
        meta = {'schema_version': 'picture-result-2.1', 'status': 'success', 'task_type': 'chart', 'prompt_versions': ['granite-chart-csv-1', 'granite-chart-summary-2'], 'response_language_validation': {'publishable': True, 'confident_mismatch': False}, **changes}
        write_json(folder / 'granite_metadata.json', meta)
        if summary is not None:
            (folder / 'chart_summary.txt').write_text(summary)
        if data is not None:
            (folder / 'chart_data.csv').write_text(data)
        picture = {'page_picture_number': 1, 'granite_task_type': 'chart', 'granite_output_folder': str(folder), 'image_file': 'assets/chart.png', 'classification': {'top_class': 'line_chart', 'granite_task_type': 'chart'}}
        return A.granite_visual(root, 1, picture)

    def test_description_and_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = self.visual(Path(tmp))
            self.assertEqual(v['representation']['description_status'], 'complete')
            self.assertEqual(v['structured_data']['status'], 'complete')
            from canonical_training import serialize_visual
            self.assertEqual(serialize_visual(v), 'Chart (line chart)\n\nThe chart compares annual sales.\n\nChart data:\nYear,Sales\n2020,10\n2021,20')

    def test_legacy_chart_txt_matches_csv_and_cannot_hide_invalid_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = self.visual(root)
            folder = root / "charts/v"
            (folder / "chart_data.csv").rename(folder / "chart_data.txt")
            # Reuse existing metadata without manufacturing a new CSV.
            picture = {"page_picture_number": 1, "granite_task_type": "chart",
                       "granite_output_folder": str(folder), "image_file": "assets/chart.png",
                       "classification": {"top_class": "line_chart", "granite_task_type": "chart"}}
            self.assertEqual(A.granite_visual(root, 1, picture), expected)
            meta_path = folder / "granite_metadata.json"
            metadata = json.loads(meta_path.read_text())
            metadata.update(structured_data_status="invalid", structured_data_failure_reason="rejected original CSV")
            write_json(meta_path, metadata)
            invalid_legacy = A.granite_visual(root, 1, picture)
            self.assertEqual(invalid_legacy["structured_data"]["status"], "invalid")
            self.assertIsNone(invalid_legacy["structured_data"]["data"])
            self.assertEqual(invalid_legacy["description"]["summary"], expected["description"]["summary"])
            (folder / "chart_data.csv").write_text("not CSV")
            rejected = A.granite_visual(root, 1, picture)
            self.assertEqual(rejected["structured_data"]["status"], "invalid")
            self.assertIsNone(rejected["structured_data"]["data"])

    def test_description_survives_csv_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = self.visual(Path(tmp), data=None, output_warnings=[{'code': 'chart_csv_rejected', 'detail': 'Chart CSV rows have inconsistent column counts'}])
            self.assertEqual(v['granite']['status'], 'success')
            self.assertEqual(v['description']['summary'], 'The chart compares annual sales.')
            self.assertIsNone(v['description']['chart_data'])
            self.assertEqual(v['structured_data']['status'], 'invalid')
            self.assertIsNone(v['structured_data']['data'])
            self.assertEqual(v['representation']['description_status'], 'complete')
            self.assertEqual(v['representation']['structured_data_status'], 'invalid')
            self.assertEqual(v['granite']['evidence']['execution_status'], 'success')
            self.assertEqual(v['granite']['evidence']['warnings'][0]['code'], 'chart_csv_rejected')
            self.assertIn('inconsistent column counts', v['structured_data']['failure_reason'])

    def test_result_status_negative_cases(self):
        cases = [
            ({'status': 'failed'}, 'failed'),
            ({'status': 'language_mismatch'}, 'language_mismatch'),
            ({'response_language_validation': {'publishable': False, 'confident_mismatch': True}}, 'language_mismatch'),
            ({'prompt_versions': ['incompatible']}, 'missing'),
            ({'summary': None}, 'missing'),
            ({'summary': '```broken```'}, 'missing'),
        ]
        for changes, expected in cases:
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(self.visual(Path(tmp), **changes)['granite']['status'], expected)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.visual(root)
            (root / 'charts/v/granite_metadata.json').unlink()
            picture = {'page_picture_number': 1, 'granite_task_type': 'chart',
                       'granite_output_folder': str(root / 'charts/v')}
            self.assertEqual(A.granite_visual(root, 1, picture)['granite']['status'], 'missing')

    def test_rejected_csv_satisfies_execution_requirement(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = AssemblyIntegrationTests().build_run(Path(tmp), 'success')
            v = self.visual(run, data=None, output_warnings=[
                {'code': 'chart_csv_rejected', 'detail': 'Chart CSV rows have inconsistent column counts'}])
            manifest = json.loads((run / 'routing_manifest.json').read_text())
            manifest['pages'][0]['pictures'][0].update(
                granite_task_type='chart', granite_output_folder=str(run / 'charts/v'))
            write_json(run / 'routing_manifest.json', manifest)
            d = A.assemble_document(run)
            self.assertFalse(d['assembly']['unsatisfied_requirements'])
            self.assertEqual(d['visuals'][0]['granite']['status'], 'success')
            self.assertEqual(d['assembly']['status'], 'complete')
            self.assertEqual(d['visuals'][0]['structured_data']['status'], 'invalid')
            self.assertIsNone(d['visuals'][0]['structured_data']['data'])
            self.assertEqual(d['visuals'][0]['description'], v['description'])

    def test_retained_description_without_data_is_not_training(self):
        from canonical_training import serialize_visual
        for data in (None, 'not CSV'):
            with self.subTest(data=data), tempfile.TemporaryDirectory() as tmp:
                v = self.visual(Path(tmp), data=data)
                self.assertEqual(v['representation']['description_status'], 'complete')
                self.assertEqual(v['description']['summary'], 'The chart compares annual sales.')
                self.assertEqual(serialize_visual(v), '')
                d = document(kind='visual', chars=0)
                d['elements'][0]['visual_id'] = v['visual_id']
                d['visuals'] = [v]
                c = C.build_coverage(d)
                self.assertEqual(c['visual_description_status'], 'complete')
                self.assertEqual(c['structured_data_status'], 'missing')
                self.assertEqual(c['core_content_status'], 'unknown')
                self.assertTrue(v['representation']['textually_represented'])
                self.assertFalse(v['representation']['description_serialized'])

    def test_withheld_granite_keeps_existing_chandra_training(self):
        from canonical_training import serialize_visual
        with tempfile.TemporaryDirectory() as tmp:
            v = self.visual(Path(tmp), data=None)
            v['chandra_description'] = 'Existing model description'
            self.assertEqual(serialize_visual(v), 'Figure: Existing model description')
            self.assertEqual(v['description']['source'], 'granite')

    def test_invalid_description_independent_of_data(self):
        for data in ['X,Y\na,1', 'not CSV']:
            with self.subTest(data=data), tempfile.TemporaryDirectory() as tmp:
                v = self.visual(Path(tmp), summary='```broken```', data=data)
                self.assertIsNone(v['description'])
                self.assertEqual(v['representation']['description_status'], 'invalid')
                self.assertEqual(v['structured_data']['status'], 'complete' if ',' in data else 'invalid')

    def test_valid_csv_serializes_when_description_is_rejected(self):
        from canonical_training import serialize_visual
        with tempfile.TemporaryDirectory() as tmp:
            v = self.visual(Path(tmp), summary='```broken```', data='X,Y\na,1')
            text = serialize_visual(v)
            self.assertIn('X,Y\na,1', text)
            self.assertNotIn('broken', text)
            self.assertIsNone(v['description'])

    def test_chandra_alternative_does_not_suppress_valid_csv(self):
        from canonical_training import serialize_visual
        v = {'classification': 'flow_chart',
             'description': {'source': 'chandra', 'task_type': 'model_description', 'summary': 'An ordered process'},
             'structured_data': {'status': 'complete', 'data': 'X,Y\na,1'}}
        text = serialize_visual(v)
        self.assertIn('An ordered process', text)
        self.assertIn('X,Y\na,1', text)

    def test_wrong_language_is_retained_not_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = self.visual(Path(tmp), response_language_validation={'publishable': False, 'confident_mismatch': True})
            self.assertIsNone(v['description'])
            self.assertIn('language_mismatch', v['representation']['description_failure_reason'])
            self.assertTrue(v['representation']['rejected_description_excerpt'])

    def test_missing_language_is_not_assumed_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(self.visual(Path(tmp), response_language_validation={})['description'])

    def test_failed_model_no_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(self.visual(Path(tmp), status='failed')['description'])

    def test_truncated_description_not_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = self.visual(Path(tmp), description_status='invalid', description_failure_reason='description_generation_truncated')
            self.assertIsNone(v['description'])

    def test_empty_description_with_valid_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = self.visual(Path(tmp), summary='')
            self.assertIsNone(v['description'])
            self.assertEqual(v['structured_data']['status'], 'complete')

def document(kind='text', chars=50, **page_changes):
    page = {'page_number': 1, 'final_text_source': 'native', 'page_class': 'digital_text', 'is_scanned_candidate': False, 'routing_reasons': [], **page_changes}
    return {'schema_version': A.SCHEMA_VERSION, 'page_count': 1, 'training_text': 'Useful content' if chars else '', 'assembly': {'status': 'complete', 'complete': True, 'fatal_errors': []}, 'pages': [page], 'elements': [{'element_id': 'element_00001', 'order': 1, 'page_number': 1, 'kind': kind, 'training': {'included': bool(chars), 'characters': chars}}], 'tables': [], 'forms': [], 'visuals': [], 'training_text_metadata': {'pages': {'1': {'characters_by_kind': {kind: chars}, 'serialized_element_characters': chars, 'prose_quality': {'removed_line_count': 0, 'page_failure': False}}}}}

class CoreCoverageTests(unittest.TestCase):

    def coverage(self, d):
        d['coverage'] = C.build_coverage(d)
        return d['coverage']

    def test_ordinary_text_is_complete_without_threshold(self):
        self.assertEqual(self.coverage(document(chars=1))['core_content_status'], 'complete')

    def test_blank_is_not_applicable(self):
        self.assertEqual(self.coverage(document(chars=0, coverage_evidence={'blank_confirmed': True}))['core_content_status'], 'not_applicable')

    def test_empty_extraction_is_missing(self):
        self.assertEqual(self.coverage(document(chars=0))['core_content_status'], 'missing')

    def test_excluded_image_not_proven_blank(self):
        self.assertEqual(self.coverage(document(chars=0, page_class='blank_or_photograph_only'))['core_content_status'], 'unknown')

    def test_table_only_accepted_preserved(self):
        d = document(kind='table', is_scanned_candidate=True)
        d['tables'] = [{'table_id': 't', 'page_number': 1, 'quality': {'status': 'accept'}, 'cells': [{'text': 'A'}]}]
        self.assertEqual(self.coverage(d)['core_content_status'], 'complete')
        self.assertEqual(d['tables'][0]['cells'][0]['text'], 'A')

    def test_poor_table_is_partial(self):
        d = document(kind='table')
        d['tables'] = [{'page_number': 1, 'quality': {'status': 'poor'}}]
        self.assertEqual(self.coverage(d)['core_content_status'], 'partial')

    def test_native_form_complete_flattened_unknown(self):
        for reliable in [True, False]:
            d = document(kind='form')
            d['forms'] = [{'page_number': 1, 'uncertainty': {'structure_reliable': reliable}}]
            self.assertEqual(self.coverage(d)['core_content_status'], 'complete' if reliable else 'unknown')

    def test_chandra_failed_fallback_not_labeled_missing(self):
        d = document(chandra={'routed': True, 'accepted': False, 'result_status': 'failed'}, final_text_source='docling_fallback')
        c = self.coverage(d)
        self.assertEqual(c['core_content_status'], 'unknown')
        self.assertEqual(c['model_execution_status'], 'failed')

    def test_chandra_failed_empty_is_missing(self):
        d = document(chars=0, chandra={'routed': True, 'accepted': False, 'result_status': 'failed'})
        self.assertEqual(self.coverage(d)['core_content_status'], 'missing')

    def test_formula_failed_retained_prose_is_partial(self):
        d = document(chandra={'routed': True, 'accepted': False, 'result_status': 'failed'}, coverage_evidence={'formula_expected': True})
        self.assertEqual(self.coverage(d)['core_content_status'], 'partial')

    def test_partial_form_reason_is_preserved(self):
        e = C.compact_model_evidence({'status': 'success', 'output_quality': 'partial', 'parsed_markdown': 'Readable prose', 'output_warnings': [{'code': 'form_structure_not_detected', 'detail': 'No fields'}]}, 'chandra')
        self.assertEqual(e['warnings'][0]['code'], 'form_structure_not_detected')
        self.assertEqual(e['parsed_excerpt'], 'Readable prose')

    def test_chart_only_and_image_retained_missing_text(self):
        d = document(chars=0)
        d['visuals'] = [{'visual_id': 'v', 'page_number': 1, 'granite_task_type': 'chart', 'informative_candidate': True, 'image_available': True, 'granite': {'status': 'missing'}, 'representation': {'description_status': 'missing', 'structured_data_status': 'missing'}}]
        c = self.coverage(d)
        self.assertEqual(c['core_content_status'], 'missing')
        self.assertEqual(c['visual_description_status'], 'missing')
        self.assertTrue(d['visuals'][0]['representation']['image_available'])

    def test_chandra_visual_alternative_keeps_execution_failure(self):
        d = document(kind='visual')
        d['elements'][0]['visual_id'] = 'v'
        d['visuals'] = [{'visual_id': 'v', 'page_number': 1, 'informative_candidate': True, 'granite_task_type': 'chart', 'granite': {'status': 'failed', 'evidence': {'execution_status': 'failed'}}, 'description': {'source': 'chandra', 'summary': 'An ordered process'}, 'representation': {'structured_data_status': 'missing'}}]
        c = self.coverage(d)
        self.assertEqual(c['visual_description_status'], 'complete')
        self.assertEqual(c['model_execution_status'], 'failed')
        self.assertEqual(c['core_content_status'], 'unknown')

    def test_diagram_csv_does_not_control_core(self):
        d = document(kind='visual')
        d['elements'][0]['visual_id'] = 'v'
        d['visuals'] = [{'visual_id': 'v', 'page_number': 1, 'informative_candidate': True, 'granite_task_type': 'chart', 'granite': {'status': 'missing', 'evidence': {'execution_status': 'success'}}, 'description': {'source': 'granite', 'summary': 'An ordered process'}, 'representation': {'description_status': 'complete', 'structured_data_status': 'invalid', 'semantic_kind': 'diagram'}}]
        c = self.coverage(d)
        self.assertEqual(c['visual_description_status'], 'complete')
        self.assertEqual(c['structured_data_status'], 'missing')
        self.assertEqual(c['model_execution_status'], 'complete')
        self.assertEqual(c['core_content_status'], 'unknown')

    def test_mixed_uncertain_page_is_unknown(self):
        d = document()
        p = copy.deepcopy(d['pages'][0])
        p.update(page_number=2, chandra={'routed': True, 'accepted': False, 'result_status': 'failed'})
        d['pages'].append(p)
        d['page_count'] = 2
        e = copy.deepcopy(d['elements'][0])
        e.update(page_number=2, element_id='element_00002', order=2)
        d['elements'].append(e)
        d['training_text_metadata']['pages']['2'] = d['training_text_metadata']['pages']['1']
        self.assertEqual(self.coverage(d)['core_content_status'], 'unknown')

    def test_broken_reference_still_blocking(self):
        d = document(kind='table')
        d['elements'][0]['table_id'] = 'missing'
        self.coverage(d)
        with self.assertRaisesRegex(ValueError, 'unresolved table_id'):
            A.validate_document(d)

    def test_coverage_tampering_still_blocking(self):
        d = document(chars=0)
        self.coverage(d)
        d['coverage']['core_content_status'] = 'complete'
        with self.assertRaisesRegex(ValueError, 'core coverage disagrees'):
            A.validate_document(d)

    def test_page_coverage_cannot_certify_unrepresented_formula(self):
        d = document(chandra={'routed': True, 'accepted': False, 'result_status': 'failed'},
                     coverage_evidence={'formula_expected': True})
        self.coverage(d)
        d['pages'][0]['coverage']['core_content_status'] = 'complete'
        d['coverage']['core_content_status'] = 'complete'
        d['coverage']['page_status_counts'] = {'complete': 1}
        with self.assertRaisesRegex(ValueError, 'coverage disagrees with retained evidence'):
            A.validate_document(d)

    def test_evidence_failure_and_bounds(self):
        e = C.compact_model_evidence({'status': 'failed', 'raw_html': 'secret' * 10000, 'attempts': [{'status': 'request_failure', 'error': 'URLError: connection refused', 'raw_response': {'huge': 'x'}}]}, 'chandra')
        self.assertEqual(e['error_category'], 'infrastructure')
        self.assertNotIn('raw_response', e['attempts'][0])
        self.assertNotIn('raw_html', e)

class AssemblyCoverageTests(unittest.TestCase):

    def test_selected_chandra_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = AssemblyIntegrationTests().build_run(Path(tmp), 'success')
            d = A.assemble_document(run)
            self.assertEqual(d['pages'][1]['final_text_source'], 'chandra')
            self.assertEqual(d['pages'][1]['coverage']['core_content_status'], 'complete')

    def test_success_but_original_quality_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = AssemblyIntegrationTests().build_run(Path(tmp), 'success')
            p = run / 'routing_manifest.json'
            m = json.loads(p.read_text())
            m['pages'][1]['route_reason_codes'] = ['TEXT_QUALITY_OCR_FAILURE']
            p.write_text(json.dumps(m))
            d = A.assemble_document(run)
            self.assertEqual(d['pages'][1]['final_text_source'], 'docling_quality_retained')
            self.assertTrue(d['pages'][1]['chandra']['accepted'])

    def test_empty_chandra_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = AssemblyIntegrationTests().build_run(Path(tmp), 'success')
            p = run / 'chandra/page_002/result.json'
            r = json.loads(p.read_text())
            r['parsed_markdown'] = ''
            p.write_text(json.dumps(r))
            d = A.assemble_document(run)
            self.assertFalse(d['pages'][1]['chandra']['accepted'])
            self.assertEqual(d['pages'][1]['coverage']['core_content_status'], 'unknown')

    def test_description_metadata_counts_actual_training(self):
        from unittest.mock import patch
        for data, summary, count in ((None, 'The chart compares annual sales.', 0),
                                     ('X,Y\na,1', 'The chart compares annual sales.', 1),
                                     ('X,Y\na,1', '```broken```', 0)):
            with self.subTest(data=data, summary=summary), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run = AssemblyIntegrationTests().build_run(root, 'success')
                visual = VisualPublicationTests().visual(root / 'chart-case', summary=summary, data=data)
                # Use the existing production fixture's visual identifier/geometry.
                original = A.granite_visual
                def chart_visual(folder, page_number, picture):
                    v = original(folder, page_number, picture)
                    for key in ('description', 'structured_data', 'representation', 'granite', 'granite_task_type'):
                        v[key] = copy.deepcopy(visual[key])
                    return v
                with patch.object(A, 'granite_visual', side_effect=chart_visual):
                    d = A.assemble_document(run)
                self.assertEqual(d['training_text_metadata']['visual_descriptions_used'], count)
                if data is None:
                    self.assertNotIn(summary, d['training_text'])
                    self.assertEqual(d['visuals'][0]['description']['summary'], summary)
                else:
                    self.assertIn(data, d['training_text'])

    def test_unretained_crop_is_not_reported_as_durable_image(self):
        try:
            import dataset_output as O
        except ImportError:
            self.skipTest("requires pyarrow")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'crop.png').write_bytes(b'crop')
            visual = {'source': 'docling', 'classification': 'table',
                      'image_file': 'crop.png', 'image_available': True,
                      'representation': {'image_available': True}}
            O.attach_assets({'visuals': [visual]}, root, 'assets.tar', {})
            self.assertFalse(visual['image_available'])
            self.assertFalse(visual['representation']['image_available'])
            self.assertNotIn('asset', visual)

    def test_durable_row_version_and_old_reader(self):
        try:
            import dataset_output as O
        except ImportError:
            self.skipTest('requires pyarrow')
        with tempfile.TemporaryDirectory() as tmp:
            d = A.assemble_document(AssemblyIntegrationTests().build_run(Path(tmp), 'failed'))
            row = O.document_row(d, [], [], 'u')
            loaded = O.row_to_document(row)
            self.assertEqual(loaded['coverage'], d['coverage'])
            row['row_schema_version'] = 's1-canonical-row-1.0'
            row['schema_version'] = 'canonical-document-2.0'
            row.pop('coverage_json')
            self.assertNotIn('coverage', O.row_to_document(row))
            row['row_schema_version'] = 'future'
            with self.assertRaisesRegex(ValueError, 'Unsupported'):
                O.row_to_document(row)
class ParquetCoverageTests(unittest.TestCase):
    def test_roundtrip_filter_compatibility_and_mismatches(self):
        try:
            import dataset_output as O
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest('requires pyarrow')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = A.assemble_document(AssemblyIntegrationTests().build_run(root, 'failed'))
            row = O.document_row(d, [], [], 'u')
            path = root / 'documents.parquet'
            O.write_parquet(path, [row], O.DOCUMENT_SCHEMA)
            O.verify_documents(path, [d['document_id']])
            loaded = pq.read_table(path).to_pylist()[0]
            self.assertEqual(O.row_to_document(loaded), d)
            for column, key in O.COVERAGE_COLUMNS.items():
                self.assertEqual(O.DOCUMENT_SCHEMA.field(column).type, pa.string())
                self.assertEqual(loaded[column], d['coverage'][key])
                for bad in ('different', None):
                    changed = {**loaded, column: bad}
                    with self.subTest(column=column, bad=bad), self.assertRaisesRegex(ValueError, 'Scalar coverage'):
                        O.row_to_document(changed)
                changed = dict(loaded)
                del changed[column]
                with self.assertRaisesRegex(ValueError, 'Scalar coverage'):
                    O.row_to_document(changed)
                changed = copy.deepcopy(d)
                changed['coverage'][key] = 'different'
                altered = {**loaded, 'coverage_json': json.dumps(changed['coverage'])}
                with self.assertRaisesRegex(ValueError, 'Scalar coverage'):
                    O.row_to_document(altered)
            self.assertEqual(pq.read_table(path, columns=['document_id'],
                filters=[('core_content_status', '=', d['coverage']['core_content_status'])]).num_rows, 1)
            old_q2 = {k: v for k, v in loaded.items() if k not in O.COVERAGE_COLUMNS}
            old_q2['row_schema_version'] = 's1-canonical-row-1.1'
            self.assertEqual(O.row_to_document(old_q2), d)
            legacy = copy.deepcopy(d)
            legacy['schema_version'] = 'canonical-document-2.0'
            del legacy['coverage']
            legacy_row = O.document_row(legacy, [], [], 'u')
            self.assertTrue(all(legacy_row[k] is None for k in O.COVERAGE_COLUMNS))
            self.assertNotIn('coverage', O.row_to_document(legacy_row))
            legacy_row['row_schema_version'] = 's1-canonical-row-1.0'
            legacy_row.pop('coverage_json')
            for column in O.COVERAGE_COLUMNS:
                legacy_row.pop(column)
            self.assertNotIn('coverage', O.row_to_document(legacy_row))
            invalid = copy.deepcopy(d)
            invalid['coverage']['core_content_status'] = 'complete'
            with self.assertRaisesRegex(ValueError, 'Invalid canonical coverage'):
                O.document_row(invalid, [], [], 'u')

if __name__ == '__main__':
    unittest.main()
