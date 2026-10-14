"""Lazy planning preserves logical membership, bounded admission and crash state."""
from __future__ import annotations
import argparse
import contextlib
import gzip
import io
import json
import multiprocessing
import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

from control_state import ControlState
from generation_plan import materialize_unit, next_planned_unit, planning_snapshot
from resource_admission import Admission, AdmissionBlocked
from unit_compaction import compact_unit
from unit_runner import run_commit
from work_units import WorkUnit, list_units, plan_generation, unit_ids
from test_q3c_bounded import candidate, write_candidates
from warc_pipeline import command_cpu, command_status

mp = multiprocessing.get_context('spawn')


def kill_materializer(root, name, stage):
    materialize_unit(Path(root), name, lambda here: os.kill(os.getpid(), signal.SIGKILL) if here == stage else None)


def complete_invalid(unit):
    for doc in unit.documents():
        unit.record(doc['document_id'], 'invalid_input', error='CPU validation simulation')
    run_commit(unit)


class LazyGenerationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def plan(self, count=11, size=2):
        shard = self.root/'discovery/x.jsonl'
        write_candidates(shard, (candidate(i) for i in range(count)))
        return plan_generation(self.root, 1, [shard], size)

    def test_future_membership_has_no_unit_entries(self):
        manifest = self.plan()
        self.assertEqual(len(unit_ids(manifest)), 6)
        self.assertEqual(list_units(self.root), [])
        self.assertFalse((self.root/'units').exists())
        docs = [doc for name in unit_ids(manifest) for doc in WorkUnit(self.root, name).documents()]
        self.assertEqual(len(docs), 11)
        self.assertFalse((self.root/'units').exists())
        self.assertEqual(planning_snapshot(self.root)['unmaterialized_documents'], 11)
        self.assertEqual(len(list((self.root/'plan').glob('generation-0001.*'))), 5)

    def test_exact_member_bytes_and_logical_order_survive_admission(self):
        manifest = self.plan()
        for name in unit_ids(manifest):
            before = WorkUnit(self.root, name).documents()
            unit = materialize_unit(self.root, name)
            self.assertEqual(unit.documents(), before)
            self.assertEqual(list_units(self.root)[-1].unit_id, name)
        self.assertIsNone(next_planned_unit(self.root))

    def test_open_limit_blocks_before_directory_creation(self):
        self.plan()
        Admission(self.root).configure({'max_open_units': 2})
        materialize_unit(self.root, 'g0001-u00000')
        materialize_unit(self.root, 'g0001-u00001')
        with self.assertRaises(AdmissionBlocked):
            materialize_unit(self.root, 'g0001-u00002')
        self.assertEqual(len(list((self.root/'units').iterdir())), 2)
        self.assertEqual(next_planned_unit(self.root), 'g0001-u00002')

    def test_active_window_blocks_future_unit_without_whole_unit_reservation(self):
        self.plan()
        Admission(self.root).configure({'max_active_documents': 1})
        unit = materialize_unit(self.root, 'g0001-u00000')
        self.assertEqual(Admission(self.root).snapshot()['telemetry']['active_documents'], 0)
        Admission(self.root).admit(unit, unit.documents()[0])
        with self.assertRaises(AdmissionBlocked):
            materialize_unit(self.root, 'g0001-u00001')
        self.assertFalse((self.root/'units/g0001-u00001').exists())

    def test_terminal_control_freeze_then_reclaim_allows_next_unit(self):
        self.plan()
        Admission(self.root).configure({'max_uncompacted_units': 2})
        for number in range(2):
            unit = materialize_unit(self.root, f'g0001-u{number:05d}')
            complete_invalid(unit)
            Admission(self.root).retire(unit)
        with self.assertRaises(AdmissionBlocked) as blocked:
            materialize_unit(self.root, 'g0001-u00002')
        self.assertEqual(blocked.exception.detail['reason'], 'control_state_high_water')
        compact_unit(self.root, 'g0001-u00000')
        self.assertIsNone(materialize_unit(self.root, 'g0001-u00000'))
        self.assertFalse((self.root/'units/g0001-u00000').exists())
        materialize_unit(self.root, 'g0001-u00002')

    def test_sigkill_each_materialization_boundary_then_resume(self):
        for stage in ('admission_reserved', 'materialization_intent', 'unit_plan_renamed', 'locator_advanced'):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shard = root/'discovery/x.jsonl'
                write_candidates(shard, (candidate(i) for i in range(6)))
                manifest = plan_generation(root, 1, [shard], 2)
                name = unit_ids(manifest)[0]
                expected = WorkUnit(root, name).documents()
                child = mp.Process(target=kill_materializer, args=(str(root), name, stage))
                child.start(); child.join(20)
                self.assertEqual(child.exitcode, -signal.SIGKILL)
                self.assertEqual(len(list_units(root)), int(stage == 'locator_advanced'))
                unit = materialize_unit(root, name)
                self.assertEqual(unit.documents(), expected)
                self.assertEqual(len(list_units(root)), 1)
                self.assertEqual(next_planned_unit(root), 'g0001-u00001')
                self.assertFalse((unit.folder/'.q3c-planning.json').exists())

    def test_restart_does_not_read_discovery_or_recreate_compacted_units(self):
        manifest = self.plan(101, 1)
        unit = materialize_unit(self.root, unit_ids(manifest)[0])
        complete_invalid(unit); compact_unit(self.root, unit.unit_id)
        (self.root/'discovery/x.jsonl').unlink()
        with patch('work_units.read_jsonl', side_effect=AssertionError('rediscovery')):
            resumed = plan_generation(self.root, 1, [], 1)
        self.assertEqual(resumed, manifest)
        self.assertEqual(next_planned_unit(self.root), 'g0001-u00001')
        self.assertIsNone(materialize_unit(self.root, unit.unit_id))

    def test_corrupt_pack_is_not_made_visible(self):
        manifest = self.plan()
        path = self.root/'plan'/manifest['unit_plan']['pack']
        with path.open('r+b') as handle:
            handle.write(b'BAD')
        with self.assertRaises(ValueError):
            materialize_unit(self.root, 'g0001-u00000')
        self.assertEqual(list_units(self.root), [])
        self.assertEqual(next_planned_unit(self.root), 'g0001-u00000')

    def test_status_counts_future_units_without_source_decode(self):
        self.plan(101, 1)
        with patch.object(WorkUnit, 'documents', side_effect=AssertionError('future scan')), contextlib.redirect_stdout(io.StringIO()) as output:
            command_status(argparse.Namespace(root=str(self.root)))
        value = json.loads(output.getvalue())
        self.assertEqual(value['units'], 101)
        self.assertEqual(value['documents'], {'pending': 101})
        self.assertEqual(value['active_or_legacy_units'], 0)

    def test_cpu_selection_admits_logical_unit_and_reports_capacity_stop(self):
        self.plan()
        Admission(self.root).configure({'max_open_units': 1})
        visited = []
        def cpu(unit, *args):
            self.assertTrue((unit.folder/'plan.jsonl.gz').is_file())
            visited.append(unit.unit_id)
            return {'state': 'awaiting_models'}
        with patch('unit_runner.run_cpu', side_effect=cpu), contextlib.redirect_stdout(io.StringIO()):
            result = command_cpu(argparse.Namespace(root=str(self.root), unit=None, workers=1))
        self.assertEqual(result, 3)
        self.assertEqual(visited, ['g0001-u00000'])
        self.assertFalse((self.root/'units/g0001-u00001').exists())

    def test_legacy_eager_manifest_remains_readable(self):
        from test_unit_compaction import sealed
        unit, _ = sealed(self.root)
        self.assertEqual(materialize_unit(self.root, unit.unit_id).documents(), unit.documents())
        self.assertIsNone(next_planned_unit(self.root))

    def test_direct_journal_mutation_cannot_bypass_lazy_admission(self):
        self.plan()
        Admission(self.root).configure({'max_open_units': 1})
        materialize_unit(self.root, 'g0001-u00000')
        future = WorkUnit(self.root, 'g0001-u00001')
        with self.assertRaises(AdmissionBlocked):
            future.record(future.documents()[0]['document_id'], 'running')
        with self.assertRaises(AdmissionBlocked):
            with future.lease():
                pass
        self.assertFalse(future.folder.exists())

    def test_logical_id_enumeration_does_not_create_future_entries(self):
        from warc_pipeline import command_units
        self.plan(101, 1)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            command_units(argparse.Namespace(root=str(self.root), generation=1))
        self.assertEqual(output.getvalue().splitlines(), [f'g0001-u{i:05d}' for i in range(101)])
        self.assertFalse((self.root/'units').exists())

    def test_symlink_locator_and_unit_are_refused(self):
        manifest = self.plan()
        path = self.root/'plan'/manifest['unit_plan']['index']
        target = self.root/'moved.sqlite'; path.rename(target); path.symlink_to(target)
        with self.assertRaises(ValueError):
            materialize_unit(self.root, 'g0001-u00000')
        path.unlink(); target.rename(path)
        folder = self.root/'units/g0001-u00000'
        folder.parent.mkdir(); folder.symlink_to(self.root/'plan')
        with self.assertRaises(ValueError):
            materialize_unit(self.root, 'g0001-u00000')
        folder.unlink(); folder.mkdir()
        victim = self.root/'victim'; victim.write_bytes(b'untouched')
        (folder/'.plan.jsonl.gz.tmp').symlink_to(victim)
        with self.assertRaises(ValueError):
            materialize_unit(self.root, 'g0001-u00000')
        self.assertEqual(victim.read_bytes(), b'untouched')


if __name__ == '__main__':
    unittest.main()
