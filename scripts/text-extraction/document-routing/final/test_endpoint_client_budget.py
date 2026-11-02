"""Shared transport admission across roots, threads and consumer restarts."""
import multiprocessing as mp
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import model_services as services


def contender(folder, active, peak, gate, release, failed=False):
    endpoint=services.Endpoint(dict(host='localhost',port=1,generation='test'),folder)
    with patch.object(services.Endpoint,'valid',return_value=True):
        gate.wait(10)
        with services.endpoint_client_slot(endpoint):
            with active.get_lock():
                active.value+=1;peak.value=max(peak.value,active.value)
            try:
                release.wait(10)
                if failed: raise RuntimeError('request failure')
            finally:
                with active.get_lock():active.value-=1


class EndpointBudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name)/'services/chandra/replica-0';self.folder.mkdir(parents=True)
        services.atomic(self.folder.parent.parent/'client-budget.json',{'aggregate_endpoint_concurrency':8})
        self.endpoint=services.Endpoint(dict(host='localhost',port=1,generation='test'),self.folder)

    def test_four_roots_and_extra_consumers_share_eight_slots(self):
        ctx=mp.get_context('fork');active=ctx.Value('i',0);peak=ctx.Value('i',0);gate=ctx.Event();release=ctx.Event()
        children=[ctx.Process(target=contender,args=(self.folder,active,peak,gate,release)) for _ in range(16)]
        for p in children:p.start()
        try:
            gate.set();deadline=time.monotonic()+10
            while peak.value<8 and time.monotonic()<deadline:time.sleep(.02)
            self.assertEqual(peak.value,8);self.assertEqual(active.value,8)
            release.set()
            for p in children:p.join(10);self.assertEqual(p.exitcode,0)
            self.assertLessEqual(peak.value,8);self.assertEqual(active.value,0)
        finally:
            release.set()
            for p in children:
                if p.is_alive():p.kill()
                p.join()

    def test_success_and_exception_release_slots(self):
        with patch.object(services.Endpoint,'valid',return_value=True):
            for _ in range(12):
                with self.assertRaises(RuntimeError):
                    with services.endpoint_client_slot(self.endpoint):raise RuntimeError('failed transport')
                self.assertEqual(services.guarded_request(self.endpoint,lambda:42),42)

    def test_consumer_exit_releases_locks_for_restart(self):
        ctx=mp.get_context('fork');active=ctx.Value('i',0);peak=ctx.Value('i',0);gate=ctx.Event();release=ctx.Event()
        child=ctx.Process(target=contender,args=(self.folder,active,peak,gate,release));child.start();gate.set()
        try:
            deadline=time.monotonic()+10
            while active.value<1 and time.monotonic()<deadline:time.sleep(.02)
            self.assertEqual(active.value,1);child.kill();child.join(5)
            with patch.object(services.Endpoint,'valid',return_value=True):
                handles=[]
                try:
                    for _ in range(8):
                        context=services.endpoint_client_slot(self.endpoint);context.__enter__();handles.append(context)
                    self.assertEqual(len(handles),8)
                finally:
                    for context in handles:context.__exit__(None,None,None)
        finally:
            if child.is_alive():child.kill();child.join()

    def test_generation_loss_fences_waiter_and_releases_after_exception(self):
        valid=threading.Event();valid.set();handles=[]
        with patch.object(services.Endpoint,'valid',side_effect=lambda *a,**k:valid.is_set()):
            try:
                for _ in range(8):
                    context=services.endpoint_client_slot(self.endpoint);context.__enter__();handles.append(context)
                outcome=[]
                def wait():
                    try:
                        with services.endpoint_client_slot(self.endpoint):outcome.append('dispatched')
                    except services.ServiceLost:outcome.append('fenced')
                thread=threading.Thread(target=wait);thread.start();time.sleep(.1);valid.clear();thread.join(3)
                self.assertFalse(thread.is_alive());self.assertEqual(outcome,['fenced'])
            finally:
                for context in handles:context.__exit__(None,None,None)
            valid.set()
            with services.endpoint_client_slot(self.endpoint):pass

    def test_invalid_budget_fails_closed(self):
        services.atomic(self.folder.parent.parent/'client-budget.json',{'aggregate_endpoint_concurrency':32})
        with self.assertRaises(ValueError):
            with services.endpoint_client_slot(self.endpoint):self.fail('dispatched')
