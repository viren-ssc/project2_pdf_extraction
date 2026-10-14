"""Bounded production-CLI refill: resume, capacity, terminal and wall time."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from pipeline_refill import run, parser, invoke, work_view


def view(**changes):
    value=dict(cpu=1,committed=0,extracted=0,final_tasks=0,nonterminal_units=1,
               commit_ready=0,terminal_units=0,unpublished_segments=0,
               published_shards=0,compacted_units=0,compaction_backlog=0,
               live_claims=0,cpu_claims=0,terminal=False,
               models={k:dict(total_tasks=0,runnable_documents=0,owned_documents=0)
                       for k in ('chandra','granite')})
    value.update(changes);return value


class RefillTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def args(self,role='cpu',**changes):
        args=parser().parse_args(['--root',str(self.root),'--role',role,
                                 '--budget-seconds','60','--stop-margin','5',
                                 '--interval','1','--max-passes','4'])
        for key,value in changes.items():setattr(args,key,value)
        return args

    def execute(self,args,snapshots,codes):
        calls=[];delays=[];out=io.StringIO();values=iter(snapshots);statuses=iter(codes)
        def stage(command,deadline,stop):calls.append(command);return next(statuses)
        with contextlib.redirect_stdout(out):
            code=run(args,snapshot=lambda _:next(values),execute=stage,sleep=delays.append,clock=lambda:0)
        return code,calls,delays,[json.loads(line) for line in out.getvalue().splitlines()]

    def test_capacity_three_waits_and_resumes_to_terminal(self):
        a=view();b=view(cpu=0,extracted=1,commit_ready=1)
        code,calls,delays,records=self.execute(self.args(),[a,a,a,b,view(terminal=True)],[3,0])
        self.assertEqual(code,0);self.assertEqual(len(calls),2);self.assertEqual(delays,[1])
        self.assertTrue(any(r.get('capacity') for r in records if r['event']=='refill_wait'))
        self.assertEqual(records[-1]['reason'],'terminal')

    def test_model_idle_lane_waits_for_later_cpu_then_refills(self):
        a=view(live_claims=1,cpu_claims=1)
        b=view(cpu=0,models={'chandra':dict(total_tasks=1,runnable_documents=1,owned_documents=0),
                            'granite':dict(total_tasks=0,runnable_documents=0,owned_documents=0)})
        code,calls,delays,records=self.execute(self.args('models',kind='chandra',endpoint='ready',model_id='m'),
                                               [a,a,b,view(terminal=True)],[0])
        self.assertEqual(code,0);self.assertEqual(len(calls),1);self.assertEqual(delays,[1])
        self.assertIn('--concurrency',calls[0]);self.assertEqual(calls[0][-1],'1')

    def test_no_work_exit_does_not_spin_or_invoke_cli(self):
        code,calls,delays,rows=self.execute(self.args('models',kind='granite',endpoint='ready',model_id='m'),
                                           [view(cpu=0)],[])
        self.assertEqual(code,0);self.assertFalse(calls);self.assertFalse(delays)
        self.assertEqual(rows[-1]['reason'],'no_runnable_work')

    def test_real_stage_error_propagates(self):
        code,calls,_,_=self.execute(self.args(),[view()],[7])
        self.assertEqual(code,7);self.assertEqual(len(calls),1)

    def test_restart_uses_existing_state_and_records_new_invocation(self):
        first=self.execute(self.args(),[view()],[124])
        second=self.execute(self.args(),[view(terminal=True)],[])
        self.assertEqual(first[0],0);self.assertEqual(second[0],0)
        self.assertNotEqual(first[3][0]['invocation'],second[3][0]['invocation'])
        self.assertEqual(first[3][-1]['reason'],'wall_time_or_signal')
        self.assertEqual(second[3][-1]['reason'],'terminal')

    def test_expired_budget_starts_no_child(self):
        times=iter([0,60])
        with contextlib.redirect_stdout(io.StringIO()):
            code=run(self.args(),clock=lambda:next(times),
                     snapshot=lambda _:self.fail('snapshot beyond wall-time budget'))
        self.assertEqual(code,0)

    def test_process_group_stops_at_wall_time(self):
        started=time.monotonic()
        code=invoke([sys.executable,'-c','import time;time.sleep(60)'],started+.15,threading.Event())
        self.assertEqual(code,124);self.assertLess(time.monotonic()-started,3)

    def test_stalled_downstream_preserves_capacity_exit_three(self):
        a=view(cpu=0,commit_ready=1)
        code,calls,delays,rows=self.execute(self.args('downstream'),[a,a],[3,0,0])
        self.assertEqual(code,3);self.assertEqual(len(calls),3);self.assertFalse(delays)
        self.assertEqual(rows[-1]['reason'],'capacity_stalled')

    def test_accounting_fault_is_not_treated_as_capacity(self):
        from warc_pipeline import stage_exit
        self.assertEqual(stage_exit(dict(state='resource_paused',reason='allocation_allowance_exceeded')),4)
        self.assertEqual(stage_exit(dict(state='resource_paused',reason='cleanup_incomplete')),4)
        self.assertEqual(stage_exit(dict(state='resource_paused',reason='inflight_high_water')),3)
        self.assertEqual(stage_exit(dict(state='admission_blocked',reason='active_work_budget')),3)

    def test_exhausted_terminal_task_backlog_does_not_keep_model_lane_alive(self):
        terminal_backlog=view(cpu=0,models={
            'chandra':dict(total_tasks=3,runnable_documents=0,owned_documents=0),
            'granite':dict(total_tasks=0,runnable_documents=0,owned_documents=0)})
        code,calls,delays,rows=self.execute(self.args('models',kind='chandra',endpoint='ready',model_id='m'),
                                           [terminal_backlog],[])
        self.assertEqual(code,0);self.assertFalse(calls);self.assertFalse(delays)
        self.assertEqual(rows[-1]['reason'],'no_runnable_work')

    def test_work_view_distinguishes_total_from_runnable_owned_documents(self):
        from test_model_distribution import DistributionTests
        from resource_admission import Admission
        from work_units import append_jsonl
        case=DistributionTests();case.setUp()
        self.addCleanup(case.doCleanups)
        case.tasks('chandra','A',3);case.tasks('chandra','B',1)
        with Admission(case.root).claim(case.unit,case.documents[0],'model_running',
                                       model_kind='chandra',endpoint='c0'):
            with patch('publication_manifest.load_publication_manifest',
                       side_effect=AssertionError('Unbounded publication history read')):
                current=work_view(case.root)
            self.assertEqual(current['models']['chandra']['total_tasks'],4)
            self.assertEqual(current['models']['chandra']['runnable_documents'],1)
            self.assertEqual(current['models']['chandra']['owned_documents'],1)
            self.assertEqual(current['model_claims'][0]['endpoint'],'c0')


if __name__=='__main__':unittest.main()
