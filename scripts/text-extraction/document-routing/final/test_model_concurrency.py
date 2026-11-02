"""Bounded endpoint HTTP overlap, independent completion and durable recovery."""
import contextlib
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from chandra_worker import post_json
from pipeline_refill import commands, parser
from resource_admission import Admission
from unit_runner import run_model_pool, run_models
from work_units import WorkUnit, append_jsonl, owner_is_alive, read_jsonl, write_atomic


class EndpointPoolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def unit(self, number, kind, docs, tasks=1):
        unit = WorkUnit(self.root, f'g0001-u{number:05d}')
        documents = [dict(document_id=d, sources=[]) for d in docs]
        write_atomic(unit.folder/'plan.jsonl.gz', gzip.compress(
            ''.join(json.dumps(d)+'\n' for d in documents).encode()))
        Admission(self.root).admit(unit)
        for doc in docs: unit.record(doc, 'running', stage='extracted')
        append_jsonl(unit.folder/f'models/{kind}.tasks.jsonl', [
            dict(key=f'{doc}:{kind}:{i}:0', doc=doc, task={}) for doc in docs for i in range(tasks)])
        return unit

    def rows(self, units, kind):
        return [r for u in units for r in read_jsonl(u.folder/f'models/{kind}.results.jsonl')]

    @contextlib.contextmanager
    def server(self, respond):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                value = respond(self.headers['X-Request-Id'])
                data = json.dumps(value).encode()
                self.send_response(200); self.send_header('Content-Length', str(len(data)))
                self.end_headers(); self.wfile.write(data)
            def log_message(self, *_): pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever); thread.start()
        try: yield f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
        finally: server.shutdown(); server.server_close(); thread.join(5)

    def test_real_http_caps_cross_unit_refill_identity_and_drain(self):
        for kind in ('chandra', 'granite'):
            for cap in (1, 2, 4):
                with self.subTest(kind=kind, cap=cap), tempfile.TemporaryDirectory() as folder:
                    self.root = Path(folder)
                    units = [self.unit(i, kind, [f'd{i}']) for i in range(10)]
                    condition = threading.Condition(); release = threading.Event()
                    active = set(); peak = [0]; duplicate = []
                    def respond(key):
                        with condition:
                            doc = key.split(':')[0]
                            if doc in active: duplicate.append(doc)
                            active.add(doc); peak[0] = max(peak[0], len(active)); condition.notify_all()
                        try:
                            if not release.wait(8): raise TimeoutError('HTTP cap gate')
                            time.sleep(.01)
                            return dict(choices=[dict(message=dict(content=key), finish_reason='stop')])
                        finally:
                            with condition: active.remove(doc); condition.notify_all()
                    def infer(item, endpoint, _):
                        if kind == 'chandra':
                            value = post_json(endpoint, {}, 5, request_id=item['key'])
                            content = value['choices'][0]['message']['content']
                        else:
                            from vision import granite_service_request_record
                            content, _ = granite_service_request_record(endpoint, 'fixture', image,
                                dict(system='fixture', user=item['key'], max_tokens=8), request_id=item['key'])
                        return dict(status='success', association=content)
                    if kind == 'granite':
                        from PIL import Image
                        image = self.root/'image.png'; Image.new('RGB', (2,2)).save(image)
                    before = {t.ident for t in threading.enumerate()}
                    with self.server(respond) as endpoint, patch(f'unit_runner._run_{kind}_task', infer):
                        with ThreadPoolExecutor(max_workers=1) as caller:
                            future = caller.submit(run_model_pool, units, kind, endpoint, 'fixture', cap)
                            try:
                                with condition: self.assertTrue(condition.wait_for(lambda:len(active)==cap, 5))
                            finally: release.set()
                            results = future.result(15)
                    self.assertEqual(peak[0], cap); self.assertFalse(active); self.assertFalse(duplicate)
                    self.assertEqual(sum(c['processed'] for _,c in results), 10)
                    rows = self.rows(units, kind)
                    self.assertEqual(len(rows), 10); self.assertEqual(len({r['key'] for r in rows}), 10)
                    self.assertTrue(all(r['final'] and r['association']==r['key'] for r in rows))
                    self.assertFalse([t for t in threading.enumerate() if t.ident not in before])

    def test_slow_first_document_does_not_block_later_unit_finals(self):
        units = [self.unit(i, 'chandra', [f'd{i}'], tasks=2) for i in range(4)]
        release = threading.Event(); fast = threading.Event(); running = set(); duplicate = []
        def infer(item, *_):
            if item['doc'] in running: duplicate.append(item['doc'])
            running.add(item['doc'])
            try:
                if item['doc']=='d0':
                    if not release.wait(8): raise TimeoutError('slow request gate')
                return dict(status='success', association=item['key'])
            finally: running.remove(item['doc'])
        real = append_jsonl
        def persist(path, entries, **kwargs):
            real(path, entries, **kwargs)
            if len(self.rows(units[1:], 'chandra'))==6: fast.set()
        with patch('unit_runner._run_chandra_task', infer), patch('unit_runner.append_jsonl', persist):
            with ThreadPoolExecutor(max_workers=1) as caller:
                future = caller.submit(run_model_pool, units, 'chandra', 'endpoint', 'fixture', 2)
                try:
                    self.assertTrue(fast.wait(6)); self.assertFalse(future.done())
                    self.assertEqual(self.rows(units[:1], 'chandra'), [])
                finally: release.set()
                future.result(10)
        self.assertFalse(duplicate); self.assertEqual(len(self.rows(units, 'chandra')), 8)

    def test_refreshed_window_fills_new_and_previously_drained_units(self):
        for existing in (False, True):
            with self.subTest(existing=existing), tempfile.TemporaryDirectory() as folder:
                self.root = Path(folder)
                first = self.unit(0, 'chandra', ['slow'])
                selected = [first]; release = threading.Event(); fast = threading.Event(); reports = []
                if existing:
                    later = self.unit(1, 'chandra', ['done','late'], tasks=0)
                    append_jsonl(later.folder/'models/chandra.tasks.jsonl',
                                 [dict(key='done:chandra:0:0',doc='done',task={})])
                    append_jsonl(later.folder/'models/chandra.results.jsonl',
                                 [dict(key='done:chandra:0:0',doc='done',final=True,status='success')])
                    selected.append(later)
                def infer(item, *_):
                    if item['doc']=='slow':
                        if existing:
                            append_jsonl(later.folder/'models/chandra.tasks.jsonl',
                                         [dict(key='late:chandra:0:0',doc='late',task={})])
                        else:
                            selected.append(self.unit(1, 'chandra', ['late']))
                        if not release.wait(8): raise TimeoutError('late-unit gate')
                    else: fast.set()
                    return dict(status='success')
                with patch('unit_runner._run_chandra_task', infer), ThreadPoolExecutor(max_workers=1) as caller:
                    future = caller.submit(run_model_pool, lambda:list(selected), 'chandra', 'endpoint',
                                           'fixture', 2, on_result=lambda unit,counts:reports.append((unit,counts)))
                    try:
                        self.assertTrue(fast.wait(6)); self.assertFalse(future.done())
                    finally: release.set()
                    future.result(10)
                self.assertEqual(sum(counts['processed'] for _,counts in reports),2)
                rows = self.rows(selected, 'chandra')
                self.assertEqual(len(rows),3 if existing else 2)
                self.assertEqual(len(rows),len({row['key'] for row in rows}))

    def test_refreshed_window_streams_retired_counts_while_slow_request_runs(self):
        first = self.unit(0, 'chandra', ['slow'])
        second = self.unit(1, 'chandra', ['fast'])
        selected = [first,second]; moved = []; reports = []; release = threading.Event()
        retired = threading.Event(); later = threading.Event()
        def select():
            if not moved and self.rows([second], 'chandra'):
                # A refreshed physical/selected window may retire a completed
                # unit while another unit retains a live document claim.
                third = self.unit(2, 'chandra', ['later'])
                moved.append(third); selected[:] = [first,third]
            return list(selected)
        def report(unit, counts):
            reports.append((unit,dict(counts)))
            if unit.unit_id==second.unit_id: retired.set()
        def infer(item,*_):
            if item['doc']=='slow':
                if not release.wait(8): raise TimeoutError('window retirement gate')
            if item['doc']=='later':later.set()
            return dict(status='success')
        with patch('unit_runner._run_chandra_task',infer), ThreadPoolExecutor(max_workers=1) as caller:
            future = caller.submit(run_model_pool,select,'chandra','endpoint','fixture',2,on_result=report)
            try:
                self.assertTrue(retired.wait(6));self.assertTrue(later.wait(6));self.assertFalse(future.done())
            finally:release.set()
            current = future.result(10)
        self.assertEqual({u.unit_id for u,_ in current},{u.unit_id for u in selected})
        self.assertEqual(len(reports),3);self.assertEqual(sum(c['processed'] for _,c in reports),3)
        self.assertEqual(len({u.unit_id for u,_ in reports}),3)

    def test_request_failures_are_isolated_with_kind_specific_finality(self):
        for kind in ('chandra', 'granite'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as folder:
                self.root = Path(folder)
                unit = self.unit(0, kind, ['timeout','connection','malformed','ok'])
                errors = {'timeout':TimeoutError('timeout'), 'connection':urllib.error.URLError('lost'),
                          'malformed':ValueError('malformed response')}
                def infer(item, *_):
                    if item['doc'] in errors: raise errors[item['doc']]
                    return dict(status='success')
                with patch(f'unit_runner._run_{kind}_task', infer):
                    for _ in range(3): run_models(unit, kind, 'endpoint', 'fixture', 2)
                    self.assertEqual(run_models(unit, kind, 'endpoint', 'fixture', 2)['processed'], 0)
                rows = self.rows([unit], kind)
                self.assertEqual(sum(r['doc']=='ok' for r in rows), 1)
                for doc in errors:
                    history = [r for r in rows if r['doc']==doc]
                    self.assertEqual([r['attempt'] for r in history], [1] if kind == 'chandra' else [1,2,3])
                    self.assertEqual([r['final'] for r in history], [True] if kind == 'chandra' else [False,False,True])
                    self.assertTrue(all(r['status']==('failed' if kind == 'chandra' else 'transient_failure') for r in history))

    def test_internal_granite_retries_keep_one_document_slot(self):
        unit = self.unit(0, 'granite', ['a','b','c','d'])
        documents = {d:unit.scratch/d for d in 'abcd'}
        task_path = unit.folder/'models/granite.tasks.jsonl'
        task_path.unlink()
        for doc, folder in documents.items():
            folder.mkdir(parents=True)
            append_jsonl(task_path, [dict(key=f'{doc}:granite:1:1', doc=doc,
                task=dict(source_run_folder=str(folder), output_folder=str(folder/'charts/picture'), image='unused'))])
        attempts = {}; active = set(); peak = [0]; lock = threading.Lock()
        def request(task, *_args, **_kwargs):
            doc = Path(task['source_run_folder']).name
            with lock:
                active.add(doc); peak[0] = max(peak[0],len(active))
                attempts[doc] = attempts.get(doc,0)+1
            time.sleep(.02)
            with lock: active.remove(doc)
            if attempts[doc]<3: raise ValueError('malformed response')
            return dict(status='success')
        with patch('vision.validate_granite_task',side_effect=lambda task,_:task), \
             patch('vision.process_granite_endpoint_task',request):
            result = run_models(unit, 'granite', 'endpoint', 'fixture', 2)
        self.assertEqual(result['processed'],4); self.assertEqual(attempts,dict.fromkeys('abcd',3))
        self.assertEqual(peak[0],2); self.assertFalse(active)
        self.assertTrue(all(r['attempt']==1 and r['final'] for r in self.rows([unit],'granite')))

    def test_two_endpoint_pools_preserve_unique_document_finals(self):
        unit = self.unit(0, 'chandra', [f'd{i}' for i in range(12)], tasks=2)
        active = set(); lock = threading.Lock(); duplicate = []; peaks = {}; live = {}
        def infer(item, endpoint, _):
            with lock:
                if item['doc'] in active: duplicate.append(item['doc'])
                active.add(item['doc']); live[endpoint] = live.get(endpoint,0)+1
                peaks[endpoint] = max(peaks.get(endpoint,0),live[endpoint])
            time.sleep(.03)
            with lock: active.remove(item['doc']); live[endpoint] -= 1
            return dict(status='success')
        with patch('unit_runner._run_chandra_task', infer), ThreadPoolExecutor(max_workers=2) as clients:
            calls = [clients.submit(run_models, unit, 'chandra', e, 'fixture', 2) for e in ('c0','c1')]
            for future in calls: future.result(15)
        rows = self.rows([unit], 'chandra')
        self.assertFalse(duplicate); self.assertEqual(len(rows), 24)
        self.assertEqual(len({r['key'] for r in rows}), 24)
        self.assertEqual(set(peaks), {'c0','c1'}); self.assertTrue(all(n<=2 for n in peaks.values()))

    def test_killed_pool_recovers_durable_returned_and_outstanding_work(self):
        unit = self.unit(0, 'chandra', ['durable','returned','inflight'])
        code = '''
import sys,time,threading
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import unit_runner
from work_units import WorkUnit
root=Path(sys.argv[2]); original=unit_runner.append_jsonl
original_transition=unit_runner.Admission.transition
def infer(item,*_):
 doc=item['doc']
 if doc=='returned':
  while not (root/'durable').exists():time.sleep(.01)
 if doc=='inflight':
  (root/'inflight').touch();time.sleep(60)
 return {'status':'success'}
def persist(path,entries,**kwargs):
 entries=list(entries);doc=entries[0]['doc']
 if doc=='returned':
  (root/'returned').touch();time.sleep(60)
 original(path,entries,**kwargs)
 if doc=='durable':(root/'durable').touch()
def transition(self,unit,doc,phase):
 original_transition(self,unit,doc,phase)
 if doc=='durable' and phase=='ready_to_commit':
  # Crash after the durable final, before this document's claim is released.
  (root/'durable_claim_held').touch();threading.Event().wait()
unit_runner.Admission.transition=transition
unit_runner._run_chandra_task=infer;unit_runner.append_jsonl=persist
unit_runner.run_models(WorkUnit(root,'g0001-u00000'),'chandra','dead','fixture',3)
'''
        child = subprocess.Popen([sys.executable,'-B','-c',code,str(Path(__file__).parent),str(self.root)],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic()+30
            markers = ('durable','durable_claim_held','returned','inflight')
            while not all((self.root/d).exists() for d in markers) and time.monotonic()<deadline:
                time.sleep(.02)
            self.assertTrue(all((self.root/d).exists() for d in markers))
            child.kill(); child.communicate(timeout=5)
            recovered = []
            def infer(item,*_): recovered.append(item['doc']); return dict(status='success')
            with patch('unit_runner._run_chandra_task', infer):
                run_models(unit, 'chandra', 'recovered', 'fixture', 3)
                self.assertEqual(run_models(unit, 'chandra', 'recovered', 'fixture', 3)['processed'],0)
            self.assertEqual(set(recovered), {'returned','inflight'})
            rows = self.rows([unit], 'chandra')
            self.assertEqual(len(rows),3); self.assertEqual(len({r['key'] for r in rows}),3)
            self.assertTrue(all(r['final'] and r['status']=='success' for r in rows))
            controller = Admission(self.root)
            active = controller.snapshot()['active']
            self.assertEqual({doc for doc,item in active.items() if item.get('claim')}, {'durable'})
            stale = active['durable']['claim']
            self.assertEqual(stale['role'],'model_running')
            self.assertFalse(owner_is_alive(stale['owner']))
            self.assertEqual(active['durable']['state'],'ready_to_commit')
            # Snapshot is observational; models skip this already-final task.
            # Commit takes over its dead claim through the same claim authority.
            document = next(d for d in unit.documents() if d['document_id']=='durable')
            with controller.claim(unit,document,'committing'):
                current = controller.snapshot()['active']['durable']
                self.assertNotEqual(current['claim']['token'],stale['token'])
                self.assertTrue(owner_is_alive(current['claim']['owner']))
                self.assertEqual(current['admitted_at'],active['durable']['admitted_at'])
            self.assertFalse(any(v.get('claim') for v in Admission(self.root).snapshot()['active'].values()))
            self.assertEqual(self.rows([unit], 'chandra'),rows)
        finally:
            if child.poll() is None: child.kill()
            child.communicate(timeout=5)

    def test_model_controls_are_independent_and_bounded(self):
        for kind, cap in (('chandra',2),('granite',4)):
            args = parser().parse_args(['--root',str(self.root),'--role','models','--budget-seconds','60',
                                      '--kind',kind,'--endpoint','ready','--model-id','fixture',
                                      '--chandra-concurrency','2','--granite-concurrency','4'])
            cmd = commands(args, dict(models={kind:dict(runnable_documents=1)}))[0]
            self.assertEqual(cmd[cmd.index('--concurrency')+1],str(cap))
        for cap in (0,-1,33):
            with self.assertRaises(ValueError): run_model_pool([], 'chandra', 'unused', 'fixture', cap)


if __name__=='__main__': unittest.main()
