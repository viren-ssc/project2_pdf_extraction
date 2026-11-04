"""Logical counter lifecycle, migration, compaction and estimator regressions."""
import copy
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from capacity_observations import record,snapshot,SCHEMA_VERSION,COUNTER_SEMANTICS_VERSION
from elastic_capacity import Policy,Config,KINDS
from test_elastic_capacity import state,observation
from test_round1_controller import counters
from unit_runner import _model_results
from work_units import WorkUnit


def task(key='X',doc='doc'):
    return dict(key=key,doc=doc,created_epoch=0)


def result(attempt=1,final=True,status='success',key='X',doc='doc'):
    return dict(key=key,doc=doc,attempt=attempt,final=final,status=status,finished_epoch=attempt)


def rows(tasks=None,results=None):
    return {k:dict(tasks=[task()] if tasks is None else tasks,results=[] if results is None else results) for k in KINDS}


class LogicalCounterTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.unit='g0001-u00000'

    def check(self,created,finals,valid=True):
        generation,counts=snapshot(self.root)
        for k in KINDS:
            self.assertEqual(counts[k]['created'],created)
            self.assertEqual(counts[k]['finals'],finals)
            self.assertEqual(counts[k]['counter_valid'],valid)
            self.assertLessEqual(counts[k]['finals'],counts[k]['created'])
        return generation,counts

    def test_created_nonterminal(self):
        record(self.root,self.unit,rows());self.check(1,0)

    def test_multiple_nonfinal_attempts_then_success(self):
        record(self.root,self.unit,rows(results=[result(1,False),result(2,False),result(3)]));self.check(1,1)

    def test_final_failure_then_success_and_authoritative_latest(self):
        attempts=[result(1,False,'failed'),result(2,False,'failed'),result(3,True,'failed'),result(4)]
        folder=WorkUnit(self.root,self.unit).folder/'models';folder.mkdir(parents=True)
        for k in KINDS:
            (folder/f'{k}.results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in attempts))
            self.assertEqual(_model_results(WorkUnit(self.root,self.unit),k)['X']['attempt'],4)
            self.assertEqual(_model_results(WorkUnit(self.root,self.unit),k)['X']['status'],'success')
        record(self.root,self.unit,rows(results=attempts));self.check(1,1)

    def test_reopen_nonfinal_current_gauge_does_not_decrease_cumulative(self):
        record(self.root,self.unit,rows(results=[result(3,True,'failed')]));self.check(1,1)
        reopened=[result(3,True,'failed'),result(4,False,'requeued')]
        folder=WorkUnit(self.root,self.unit).folder/'models';folder.mkdir(parents=True)
        for k in KINDS:
            (folder/f'{k}.results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in reopened))
            self.assertFalse(_model_results(WorkUnit(self.root,self.unit),k)['X']['final'])
        record(self.root,self.unit,rows(results=reopened));self.check(1,1)
        record(self.root,self.unit,rows(results=[result(5)]));self.check(1,1)

    def test_multiple_terminal_failures_count_once(self):
        record(self.root,self.unit,rows(results=[result(i,True,'failed') for i in (1,2,3)]));self.check(1,1)

    def test_multiple_logical_keys_retries(self):
        tasks=[task(k) for k in 'XYZ']
        finals=[result(i,i==4,'failed' if k=='Z' else 'success',key=k) for k in 'XZ' for i in range(1,5)]+[result(key='Y')]
        record(self.root,self.unit,rows(tasks,finals));self.check(3,3)

    def test_duplicate_tasks_and_results_idempotent(self):
        data=rows([task(),task()],[result(),result(),result()])
        record(self.root,self.unit,data);record(self.root,self.unit,data);self.check(1,1)

    def test_latest_resolver_uses_order_not_maximum_attempt(self):
        folder=WorkUnit(self.root,self.unit).folder/'models';folder.mkdir(parents=True)
        history=[result(4),result(3,True,'failed')]
        (folder/'granite.results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in history))
        self.assertEqual(_model_results(WorkUnit(self.root,self.unit),'granite')['X']['attempt'],3)
        record(self.root,self.unit,rows(results=history));self.check(1,1)

    def test_orphan_final_is_invalid_without_manufacturing_created(self):
        record(self.root,self.unit,rows([], [result()]));_,counts=self.check(0,0,False)
        self.assertIn('terminal_without_matching_created_task',str(counts))

    def test_result_owner_mismatch_is_invalid(self):
        record(self.root,self.unit,rows(results=[result(doc='other-doc')]));self.check(1,0,False)

    def test_endpoint_claim_generation_does_not_create_a_logical_task(self):
        history=[dict(result(3,True,'failed'),endpoint_generation='A'),dict(result(4),endpoint_generation='B')]
        record(self.root,self.unit,rows(results=history));self.check(1,1)

    def test_nonfinal_compact_retry_seed_without_tasks_is_not_completion(self):
        record(self.root,self.unit,rows([], [result(3,False,'requeued')]));self.check(0,0)

    def test_terminal_key_union_survives_partial_reopen_copies(self):
        tasks=[task('X'),task('Y')]
        record(self.root,self.unit,rows(tasks,[result(key='X')]));self.check(2,1)
        record(self.root,self.unit,rows(tasks,[result(key='Y')]));self.check(2,2)
        record(self.root,self.unit,rows([task('X')],[]));self.check(2,2)

    def test_process_restart_and_repeated_record(self):
        data=rows(results=[result(3,True,'failed'),result(4)])
        record(self.root,self.unit,data);generation,_=self.check(1,1)
        code='from capacity_observations import snapshot; import json,sys; print(json.dumps(snapshot(sys.argv[1])))'
        output=subprocess.check_output([sys.executable,'-B','-c',code,str(self.root)],cwd=Path(__file__).parent,text=True)
        self.assertEqual(json.loads(output)[0],generation)
        record(self.root,self.unit,data);self.assertEqual(self.check(1,1)[0],generation)

    def test_fresh_root_isolates_source_generation(self):
        record(self.root,self.unit,rows(results=[result()]));generation,_=self.check(1,1)
        with tempfile.TemporaryDirectory() as other:
            record(other,self.unit,rows())
            new,counts=snapshot(other);self.assertNotEqual(new,generation)
            self.assertEqual(counts['granite']['finals'],0)

    def test_unit_plan_generation_keys_are_separate_namespaces(self):
        record(self.root,self.unit,rows(results=[result()]))
        record(self.root,'g0002-u00000',rows())
        self.check(2,1)
        with sqlite3.connect(self.root/'.capacity-observations.sqlite3') as db:
            self.assertEqual(db.execute('SELECT count(DISTINCT origin) FROM logical_tasks').fetchone()[0],2)

    def test_plan_replacement_invalidates_without_merging(self):
        folder=WorkUnit(self.root,self.unit).folder;folder.mkdir(parents=True)
        plan=folder/'plan.jsonl.gz';plan.write_bytes(b'plan-A')
        record(self.root,self.unit,rows(results=[result()]));self.check(1,1)
        plan.write_bytes(b'plan-B');record(self.root,self.unit,rows([task('Y')],[result(key='Y')]))
        _,counts=self.check(1,1,False)
        self.assertIn('source_plan_identity_changed',str(counts))

    def test_compact_retry_ancestry_does_not_increment_again(self):
        record(self.root,self.unit,rows(results=[result(3,True,'failed')]))
        retry='retry-fixture';folder=WorkUnit(self.root,retry).folder;folder.mkdir(parents=True)
        (folder/'.q3d-retry.json').write_text(json.dumps(dict(unit=self.unit,doc='doc',ready=True)))
        record(self.root,retry,rows(results=[result(4)]));self.check(1,1)
        (folder/'.q3d-retry.json').unlink()
        # Persisted ancestry still fences identity after cleanup/restart.
        record(self.root,retry,rows(results=[result(5)]));self.check(1,1)

    def legacy(self):
        with sqlite3.connect(self.root/'.capacity-observations.sqlite3') as db:
            db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY,value TEXT)')
            db.execute("INSERT INTO metadata VALUES ('source_generation','old-attempt-generation')")
            db.execute('CREATE TABLE totals (unit TEXT,kind TEXT,created INTEGER,finals INTEGER,PRIMARY KEY(unit,kind))')
            db.execute('INSERT INTO totals VALUES (?,?,?,?)',(self.unit,'granite',1,2))

    def test_legacy_attempt_totals_invalidate_and_rebuild(self):
        self.legacy();generation,counts=self.check(0,0,False)
        self.assertNotEqual(generation,'old-attempt-generation')
        record(self.root,self.unit,rows(results=[result(3,True,'failed'),result(4)]));self.check(1,1)
        with sqlite3.connect(self.root/'.capacity-observations.sqlite3') as db:
            meta=dict(db.execute('SELECT key,value FROM metadata'))
            self.assertEqual(meta['schema_version'],str(SCHEMA_VERSION))
            self.assertEqual(meta['counter_semantics_version'],COUNTER_SEMANTICS_VERSION)
            self.assertIsNone(db.execute("SELECT name FROM sqlite_master WHERE name='totals'").fetchone())

    def test_unreconstructable_legacy_compact_totals_remain_invalid(self):
        self.legacy();snapshot(self.root)
        record(self.root,'g0002-u00000',rows(results=[result()]))
        _,counts=self.check(1,1,False)
        self.assertIn('legacy_logical_rebuild_required',str(counts))

    def test_unsupported_schema_does_not_crash_processing(self):
        with sqlite3.connect(self.root/'.capacity-observations.sqlite3') as db:
            db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY,value TEXT)')
            db.execute("INSERT INTO metadata VALUES ('schema_version','999')")
        record(self.root,self.unit,rows(results=[result()]))
        _,counts=snapshot(self.root)
        self.assertFalse(counts['granite']['counter_valid'])

    def test_corrupted_stored_invariant_is_diagnostic(self):
        record(self.root,self.unit,rows(results=[result()]))
        with sqlite3.connect(self.root/'.capacity-observations.sqlite3') as db:
            db.execute('PRAGMA ignore_check_constraints=ON')
            db.execute('UPDATE logical_tasks SET terminal_logical=2')
        _,counts=snapshot(self.root)
        self.assertFalse(counts['granite']['counter_valid'])
        self.assertIn('logical_finals_exceed_created',str(counts))


class LogicalCompactionTests(unittest.TestCase):
    def test_retry_history_record_compact_cleanup_restart_repeat(self):
        from test_unit_compaction import sealed,fixtures
        from unit_compaction import compact_unit
        from work_units import append_jsonl,read_jsonl
        original=fixtures.CommitAndPublishTests.prepare
        def prepare(case,root,count):
            unit,ids=original(case,root,count)
            for kind in KINDS:
                append_jsonl(unit.folder/'models'/f'{kind}.tasks.jsonl',[task(doc=ids[0])])
                append_jsonl(unit.folder/'models'/f'{kind}.results.jsonl',[
                    result(1,False,'failed',doc=ids[0]),result(2,False,'failed',doc=ids[0]),
                    result(3,True,'failed',doc=ids[0]),result(4,doc=ids[0])])
            return unit,ids
        with tempfile.TemporaryDirectory() as directory,patch.object(fixtures.CommitAndPublishTests,'prepare',prepare):
            root=Path(directory);unit,ids=sealed(root,count=1)
            models={k:dict(tasks=list(read_jsonl(unit.folder/'models'/f'{k}.tasks.jsonl')),results=list(read_jsonl(unit.folder/'models'/f'{k}.results.jsonl'))) for k in KINDS}
            for k in KINDS:self.assertEqual(_model_results(unit,k)['X']['attempt'],4)
            record(root,unit.unit_id,models);before=snapshot(root)
            compact_unit(root,unit.unit_id)
            self.assertFalse((unit.folder/'models').exists())
            self.assertEqual(snapshot(root),before)
            compact_unit(root,unit.unit_id)
            self.assertEqual(snapshot(root),before)
            for k in KINDS:self.assertEqual(before[1][k]['created'],1);self.assertEqual(before[1][k]['finals'],1)


class LogicalEstimatorTests(unittest.TestCase):
    def test_retry_heavy_100_created_60_terminal_window(self):
        with tempfile.TemporaryDirectory() as directory:
            tasks=[task(str(i)) for i in range(100)]
            record(directory,'g0001-u00000',rows([],[]))
            generation,baseline=snapshot(directory)
            s=state(lanes=12,active=12);p=Policy(s,Config())
            many=[result(a,True,'failed' if a<4 else 'success',key=str(i)) for i in range(60) for a in range(1,5)]
            # 240 terminal attempt records represent just 60 terminal keys.
            for t in range(0,181,5):
                if t==180:record(directory,'g0001-u00000',rows(tasks,many))
                generation,counts=snapshot(directory)
                o=counters(t,at=180 if t==180 else 0)
                for k in KINDS:o['models'][k].update(counts[k],source_generation=generation)
                p.step(o,t)
            for k,replicas in [('chandra',6),('granite',2)]:
                r=s['rates'][k]
                self.assertEqual(r['service']['final_count'],60)
                self.assertEqual(r['demand']['created_count'],100)
                self.assertAlmostEqual(r['service_replica'],60*60/(replicas*180))
                self.assertAlmostEqual(r['arrival_lane'],100*60/(12*180))
                self.assertAlmostEqual(s['capacity_decision']['raw_capacity'][k],6.12)
            self.assertEqual(s['active_target'],6)

    def test_invalid_totals_cannot_reuse_valid_capacity_same_timestamp(self):
        s=state(lanes=12);p=Policy(s,Config())
        for t in range(0,181,5):p.step(counters(t,90 if t==180 else 0,90 if t==180 else 0,at=180 if t==180 else 0),t)
        self.assertEqual(s['rates']['granite']['service']['status'],'VALID')
        o=counters(185,90,91,at=180);p.step(o,185)
        self.assertEqual(s['rates']['granite']['service']['status'],'INVALID')
        self.assertEqual(s['capacity_decision']['estimator_source'],'bootstrap_fallback')
        self.assertGreaterEqual(s['active_target'],1)
        self.assertTrue(any(e['event']=='invalid_logical_capacity_counters' for e in s['events']))

    def test_invalid_new_window_and_initial_counter(self):
        for first in (True,False):
            with self.subTest(first=first):
                s=state(lanes=12);p=Policy(s,Config())
                if not first:p.step(counters(0),0)
                p.step(counters(180,10,11),180)
                for k in KINDS:self.assertEqual(s['rates'][k]['service']['status'],'INVALID')
                self.assertGreaterEqual(s['active_target'],1)
                self.assertGreaterEqual(s['desired_allocated'],1)

    def test_completion_delta_may_exceed_creation_delta(self):
        s=state(lanes=12);p=Policy(s,Config())
        for t in range(0,181,5):p.step(counters(t,100,60 if t==180 else 0,at=180 if t==180 else 0),t)
        self.assertEqual(s['rates']['granite']['service']['status'],'VALID')
        self.assertEqual(s['rates']['granite']['service']['final_count'],60)

    def test_generation_change_rejects_cross_schema_delta(self):
        s=state(lanes=12);p=Policy(s,Config());p.step(counters(0,100,90),0)
        o=counters(180,100,60)
        for k in KINDS:o['models'][k].update(source_generation='new-logical-schema',counter_semantics_version=COUNTER_SEMANTICS_VERSION)
        p.step(o,180)
        self.assertEqual(s['rates']['granite']['service']['status'],'INVALID')
        self.assertGreaterEqual(s['active_target'],1)

    def test_invalid_database_flag_reaches_estimator(self):
        s=state(lanes=12);p=Policy(s,Config());o=counters(100,10,5)
        for k in KINDS:o['models'][k].update(counter_valid=False,counter_diagnostics=['legacy_logical_rebuild_required'])
        p.step(o,100)
        self.assertEqual(s['rates']['granite']['service']['status'],'INVALID')
        self.assertIn('legacy_logical_rebuild_required',s['rates']['granite']['service']['diagnostic'])


from test_elastic_runtime import RuntimeFixture

class LogicalRuntimePropagationTests(RuntimeFixture):
    def test_invalid_counter_diagnostic_reaches_reconciliation(self):
        from types import SimpleNamespace
        logical=dict(compacted=False,states={},workable=[],committed=False,unpublished_segments=0,
            models=rows([], [result()]))
        with patch.object(self.adapter,'resources_snapshot',return_value={k:dict(schedulable_free_lanes=1,gpu_available=0) for k in ('gpsc5','gpsc6','gpsc7','gpsc8')}), \
             patch.object(self.adapter,'jobs',return_value={}),patch('elastic_runtime.discover',return_value=[]), \
             patch('generation_plan.planning_snapshot',return_value=dict(unmaterialized_documents=0)), \
             patch('work_units.list_units',return_value=[SimpleNamespace(unit_id='unit')]), \
             patch('control_state.HistoricalUnitState') as history:
            history.return_value.refill_snapshot.return_value=logical
            obs=self.adapter.reconcile(self.s,100)
        for k in KINDS:
            self.assertFalse(obs['models'][k]['counter_valid'])
            self.assertIn('terminal_without_matching_created_task',str(obs['models'][k]['counter_diagnostics']))
            self.assertEqual(obs['models'][k]['counter_semantics_version'],COUNTER_SEMANTICS_VERSION)


if __name__=='__main__':unittest.main()
