"""Lazy planning preserves logical membership, bounded admission and crash state."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import threading
import time
from exact_hash_index import dataset_lock
from resource_admission import Admission, AdmissionBlocked, _atomic
from test_unit_compaction import sealed
from unit_compaction import compact_unit, eligibility, NotCompactable
from work_units import WorkUnit, list_units, plan_generation
from warc_pipeline import command_status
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
        from unit_runner import _cpu_stage
        def cpu(unit, *args):
            self.assertTrue((unit.folder/'plan.jsonl.gz').is_file())
            visited.append(unit.unit_id)
            stage = _cpu_stage(unit, *args)
            stage.plan = {}  # No CPU candidates, as if all awaited models.
            return stage
        with patch('cpu_scheduler._cpu_stage', side_effect=cpu), contextlib.redirect_stdout(io.StringIO()):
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


def gated_materializer(root, ready, release):
    def checkpoint(stage):
        if stage == 'materialization_intent':
            ready.set()
            if not release.wait(30):
                raise TimeoutError('preparation gate')
    materialize_unit(Path(root), 'g0001-u00000', checkpoint)



class MaterializationCriticalSectionsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def plan(self):
        shard = self.root/'discovery/x.jsonl'
        write_candidates(shard, (candidate(i) for i in range(6)))
        return plan_generation(self.root, 1, [shard], 2)

    def test_preparing_intent_excludes_compaction_and_duplicate_without_blocking_unrelated_work(self):
        self.plan()
        other = materialize_unit(self.root, 'g0001-u00001')
        document = other.documents()[0]
        ctx = multiprocessing.get_context('spawn')
        ready, release = ctx.Event(), ctx.Event()
        child = ctx.Process(target=gated_materializer, args=(str(self.root), ready, release))
        child.start()
        try:
            self.assertTrue(ready.wait(10))
            ledger = Admission(self.root).read_state()
            intent = ledger['units']['g0001-u00000']['materialization']
            self.assertEqual(intent['phase'], 'reserved')
            preparing = WorkUnit(self.root, 'g0001-u00000')
            with self.assertRaises(AdmissionBlocked) as blocked:
                with Admission(self.root).claim(preparing, preparing.documents()[0], 'cpu_processing'): pass
            self.assertEqual(blocked.exception.detail['reason'], 'unit_materializing')
            with self.assertRaisesRegex(NotCompactable, 'materialization_intent_pending'):
                eligibility(WorkUnit(self.root, 'g0001-u00000'), ledger)
            duplicate_entered = threading.Event()
            def duplicate():
                result = materialize_unit(self.root, 'g0001-u00000')
                duplicate_entered.set()
                return result
            def unrelated():
                with dataset_lock(self.root/'plan'):
                    self.assertEqual(next_planned_unit(self.root), 'g0001-u00000')
                with Admission(self.root).claim(other, document, 'cpu_processing'):
                    self.assertTrue(Admission(self.root).heartbeat())
                    self.assertIn('telemetry', Admission(self.root).snapshot())
                with contextlib.redirect_stdout(io.StringIO()):
                    command_status(argparse.Namespace(root=str(self.root)))
                return planning_snapshot(self.root)
            with ThreadPoolExecutor(max_workers=2) as pool:
                waiter = pool.submit(duplicate)
                try:
                    result = pool.submit(unrelated).result(timeout=5)
                    self.assertEqual(result['materializing_units'], 1)
                    self.assertFalse(duplicate_entered.is_set())
                    self.assertNotIn('g0001-u00000', [u.unit_id for u in list_units(self.root)])
                    self.assertEqual(Admission(self.root).read_state()['units']['g0001-u00000']['materialization'], intent)
                finally:
                    release.set()
                self.assertEqual(waiter.result(timeout=10).unit_id, 'g0001-u00000')
        finally:
            release.set()
            child.join(15)
            if child.is_alive(): child.kill(); child.join(5)
        self.assertEqual(child.exitcode, 0)
        self.assertEqual(len(list_units(self.root)), 2)
        self.assertNotIn('materialization', Admission(self.root).read_state()['units']['g0001-u00000'])

    def test_sigkill_all_new_boundaries_recover_one_plan_and_ticket(self):
        stages = ('admission_reserved', 'intent_persisted', 'materialization_intent',
                  'streaming_plan', 'temporary_fsynced', 'before_final_lock',
                  'before_plan_rename', 'unit_plan_renamed', 'locator_advanced',
                  'before_intent_cleanup', 'reservation_released')
        ctx = multiprocessing.get_context('spawn')
        for stage in stages:
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as folder:
                root = Path(folder); shard = root/'discovery/x.jsonl'
                write_candidates(shard, (candidate(i) for i in range(2)))
                plan_generation(root, 1, [shard], 2)
                expected = WorkUnit(root, 'g0001-u00000').documents()
                child = ctx.Process(target=kill_materializer, args=(str(root), 'g0001-u00000', stage))
                child.start(); child.join(15)
                if child.is_alive(): child.kill(); child.join(5)
                self.assertEqual(child.exitcode, -signal.SIGKILL)
                unit = materialize_unit(root, 'g0001-u00000')
                self.assertEqual(unit.documents(), expected)
                self.assertEqual([p.name for p in (root/'units').iterdir()], [unit.unit_id])
                state = Admission(root).read_state()
                self.assertEqual(list(state['units']), [unit.unit_id])
                self.assertNotIn('materialization', state['units'][unit.unit_id])
                self.assertNotIn('write_in_progress', state['units'][unit.unit_id])
                self.assertFalse((unit.folder/'.plan.jsonl.gz.tmp').exists())
                self.assertFalse((unit.folder/'.q3c-planning.json').exists())
                with ControlState(root).connection() as db:
                    self.assertEqual(db.execute('SELECT count(*) FROM backlog').fetchone()[0], 1)
                complete_invalid(unit)
                self.assertEqual(compact_unit(root, unit.unit_id)['state'], 'compacted')
                self.assertEqual(Admission(root).read_state()['units'], {})
                self.assertEqual(ControlState(root).snapshot()['backlog'], 0)

    def test_compact_authority_first_refuses_without_directory_or_ticket(self):
        self.plan(); unit = materialize_unit(self.root, 'g0001-u00000')
        complete_invalid(unit)
        self.assertEqual(compact_unit(self.root, unit.unit_id)['state'], 'compacted')
        for _ in range(2):
            self.assertIsNone(materialize_unit(self.root, unit.unit_id))
            self.assertFalse(unit.folder.exists())
            self.assertNotIn(unit.unit_id, Admission(self.root).read_state()['units'])

    def test_snapshot_and_heartbeat_do_not_lock_persist_or_reconcile(self):
        self.plan(); materialize_unit(self.root, 'g0001-u00000')
        admission = Admission(self.root); before = admission.path.read_bytes()
        with patch.object(Admission, 'locked', side_effect=AssertionError('worker lock')), \
             patch('resource_admission._atomic', side_effect=AssertionError('persist')), \
             patch('resource_admission.census', side_effect=AssertionError('census')):
            admission.snapshot(); admission.heartbeat()
        self.assertEqual(admission.path.read_bytes(), before)

    def test_locator_capacity_cannot_be_reconciled_away_by_system_writer(self):
        from resource_admission import artifact
        self.plan()
        def verify(stage):
            if stage != 'materialization_intent': return
            admission = Admission(self.root)
            reservation = admission.read_state()['units']['g0001-u00000']['materialization']['locator_reservation']
            with artifact(self.root/'q3c-staging/probe', 10):
                state = admission.read_state()
                processing, staging = admission._pools(state)
                self.assertGreaterEqual(staging['allocated_bytes'], reservation['allocated_bytes'])
            state = admission.read_state()
            self.assertEqual(state['units']['g0001-u00000']['materialization']['locator_reservation'], reservation)
        materialize_unit(self.root, 'g0001-u00000', verify)

    def test_failed_intent_settlement_is_retryable_without_rewriting_final(self):
        self.plan()
        real = _atomic
        def fail(path, state):
            if path.name == 'admission.json' and 'g0001-u00000' in state['units'] and \
                    not state['units']['g0001-u00000'].get('materialization') and \
                    (self.root/'units/g0001-u00000/plan.jsonl.gz').exists() and \
                    not (self.root/'units/g0001-u00000/.q3c-planning.json').exists():
                raise OSError('settlement failure')
            return real(path, state)
        with patch('resource_admission._atomic', side_effect=fail), self.assertRaisesRegex(OSError, 'settlement failure'):
            materialize_unit(self.root, 'g0001-u00000')
        final = self.root/'units/g0001-u00000/plan.jsonl.gz'; inode = final.stat().st_ino
        self.assertIn('materialization', Admission(self.root).read_state()['units']['g0001-u00000'])
        materialize_unit(self.root, 'g0001-u00000')
        self.assertEqual(final.stat().st_ino, inode)
        self.assertNotIn('materialization', Admission(self.root).read_state()['units']['g0001-u00000'])

    def test_direct_lease_and_journal_wait_until_visibility(self):
        self.plan(); unit = WorkUnit(self.root, 'g0001-u00000')
        doc = unit.documents()[0]['document_id']
        unit.record(doc, 'running')
        self.assertEqual(planning_snapshot(self.root)['materializing_units'], 0)
        self.assertEqual(unit.states()[doc]['state'], 'running')
        with unit.lease(): self.assertTrue(unit.folder.joinpath('plan.jsonl.gz').exists())

    def test_compaction_checksum_preparation_does_not_hold_plan_or_dataset(self):
        import unit_compaction
        unit, _ = sealed(self.root)
        original = unit_compaction._validate_pdf_recovery
        entered, release = threading.Event(), threading.Event()
        def slow(*args):
            entered.set()
            if not release.wait(10): raise TimeoutError('proof preparation')
            return original(*args)
        with patch('unit_compaction._validate_pdf_recovery', slow), ThreadPoolExecutor(max_workers=2) as pool:
            future = pool.submit(compact_unit, self.root, unit.unit_id)
            try:
                self.assertTrue(entered.wait(5))
                def read():
                    with dataset_lock(self.root/'dataset'), dataset_lock(self.root/'plan'):
                        return True
                self.assertTrue(pool.submit(read).result(timeout=3))
            finally: release.set()
            self.assertEqual(future.result(timeout=10)['state'], 'compacted')

    def test_materialization_never_reserves_artifacts_or_admission_under_broad_lock(self):
        import exact_hash_index
        import resource_accounting
        self.plan()
        original_operation = resource_accounting.operation
        original_locked = Admission.locked
        @contextlib.contextmanager
        def checked_operation(*args, **kwargs):
            self.assertFalse(getattr(exact_hash_index._publisher_local, 'held', set()))
            with original_operation(*args, **kwargs): yield
        @contextlib.contextmanager
        def checked_locked(controller):
            self.assertFalse(getattr(exact_hash_index._publisher_local, 'held', set()))
            with original_locked(controller) as value: yield value
        with patch('resource_accounting.operation', checked_operation), patch.object(Admission, 'locked', checked_locked):
            materialize_unit(self.root, 'g0001-u00000')

    def test_heartbeat_advances_only_after_durable_worker_artifact(self):
        from resource_admission import artifact
        self.plan(); unit=materialize_unit(self.root,'g0001-u00000')
        admission=Admission(self.root)
        initial=admission.heartbeat()['progress']
        with artifact(unit.folder/'unrelated', 10): pass
        self.assertEqual(admission.heartbeat()['progress'], initial)
        document=unit.documents()[0]['document_id']
        unit.record(document, 'running', stage='inspected')
        first=admission.heartbeat()['progress']
        self.assertIsNotNone(first)
        self.assertEqual(first['artifact'],'journal.jsonl')
        unit.record(document, 'running', stage='extracted')
        second=admission.heartbeat()['progress']
        self.assertGreater(second['sequence'], first['sequence'])
        self.assertGreaterEqual(second['epoch'], first['epoch'])


    def test_direct_claim_on_unmaterialized_logical_unit_cannot_expose_work(self):
        self.plan();unit=WorkUnit(self.root,'g0001-u00000')
        document=unit.documents()[0]
        with self.assertRaises(AdmissionBlocked) as blocked:
            with Admission(self.root).claim(unit, document, 'cpu_processing'): pass
        self.assertEqual(blocked.exception.detail['reason'], 'unit_materializing')
        self.assertEqual(Admission(self.root).read_state()['active'], {})
        self.assertFalse(unit.folder.exists())


    def test_materialization_rejects_reverse_lock_entry(self):
        from resource_admission import artifact
        self.plan()
        with dataset_lock(self.root/'plan'):
            with self.assertRaisesRegex(RuntimeError, 'outside artifact/dataset/plan'):
                materialize_unit(self.root,'g0001-u00000')
        unit=materialize_unit(self.root,'g0001-u00001')
        with artifact(unit.folder/'probe', 10):
            with self.assertRaisesRegex(RuntimeError, 'outside artifact/dataset/plan'):
                materialize_unit(self.root,'g0001-u00000')


    def test_locator_journal_and_system_cleanup_have_independent_durable_charges(self):
        import sqlite3
        from resource_admission import mutation, census
        self.plan()
        Admission(self.root).configure({})
        real=sqlite3.connect
        entered,release=threading.Event(),threading.Event()
        journal=self.root/'plan/generation-0001.locators.sqlite-journal'
        class Connection(sqlite3.Connection):
            def commit(connection):
                if connection.in_transaction and journal.exists() and not entered.is_set():
                    entered.set()
                    if not release.wait(10): raise TimeoutError('locator journal gate')
                return super().commit()
        def connect(path,*args,**kwargs):
            if str(path).endswith('generation-0001.locators.sqlite'):
                kwargs['factory']=Connection
            return real(path,*args,**kwargs)
        with patch('generation_plan.sqlite3.connect',connect), ThreadPoolExecutor(max_workers=1) as pool:
            try:
                # Start with a zero-growth system cleanup, then create a charged
                # locator journal while that system operation is in progress.
                with mutation(self.root/'dataset/published.json'):
                    future=pool.submit(materialize_unit,self.root,'g0001-u00000')
                    self.assertTrue(entered.wait(5))
                    self.assertTrue(journal.exists())
                    state=Admission(self.root).read_state()
                    reservation=state['units']['g0001-u00000']['materialization']['locator_reservation']
                    physical=census([journal])
                    self.assertGreaterEqual(reservation['allocated_bytes'],physical['allocated_bytes'])
                    self.assertGreaterEqual(reservation['entries'],physical['entries'])
                    self.assertNotIn(journal,Admission(self.root)._publication_files(state))
                    self.assertGreaterEqual(Admission(self.root)._pools(state)[1]['allocated_bytes'],physical['allocated_bytes'])
                # System settlement succeeded while the journal was still live.
                self.assertTrue(journal.exists())
            finally: release.set()
            self.assertEqual(future.result(timeout=10).unit_id,'g0001-u00000')
        self.assertFalse(journal.exists())
        self.assertNotIn('materialization',Admission(self.root).read_state()['units']['g0001-u00000'])


    def test_ticket_appearing_during_detached_system_census_is_revalidated(self):
        import sqlite3
        import resource_accounting
        from resource_admission import mutation
        self.plan();Admission(self.root).configure({})
        real_connect=sqlite3.connect;real_measure=resource_accounting.measure
        entered,release=threading.Event(),threading.Event()
        journal=self.root/'plan/generation-0001.locators.sqlite-journal'
        main_thread=threading.get_ident();armed=[False];futures=[];fallback=[]
        class Connection(sqlite3.Connection):
            def commit(connection):
                if connection.in_transaction and journal.exists() and not entered.is_set():
                    entered.set()
                    if not release.wait(10):raise TimeoutError('journal gate')
                return super().commit()
        def connect(path,*args,**kwargs):
            if str(path).endswith('generation-0001.locators.sqlite'):kwargs['factory']=Connection
            return real_connect(path,*args,**kwargs)
        with ThreadPoolExecutor(max_workers=1) as pool:
            def measure(controller,view,scope):
                if scope==('system',) and threading.get_ident()==main_thread:
                    if armed[0]:
                        armed[0]=False
                        self.assertEqual(view.get('materialization_epoch',0),0)
                        futures.append(pool.submit(materialize_unit,self.root,'g0001-u00000'))
                        self.assertTrue(entered.wait(5))
                        # This old detached view cannot exclude the new journal.
                        self.assertIn(journal,controller._publication_files(view))
                    elif futures and view.get('materialization_epoch',0)>0:
                        fallback.append(True)
                return real_measure(controller,view,scope)
            try:
                with patch('generation_plan.sqlite3.connect',connect), patch('resource_accounting.measure',measure):
                    with mutation(self.root/'dataset/published.json'):armed[0]=True
                    self.assertTrue(fallback,'stale detached census was trusted')
                    self.assertTrue(journal.exists())
            finally:release.set()
            self.assertEqual(futures[0].result(timeout=10).unit_id,'g0001-u00000')



if __name__ == '__main__':
    unittest.main()
