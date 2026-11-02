"""Thread/process dependency cycles must not become kernel EDEADLK failures."""
import errno
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import posix_locks
from control_state import record_lock
from exact_hash_index import dataset_lock
from resource_admission import Admission


def _emit(root, name, **value):
    target = root / name
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps({'host': socket.gethostname(), **value}))
    os.replace(temporary, target)


def _wait(root, name):
    deadline = time.monotonic() + 20
    while not (root / name).exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(name)
        time.sleep(.005)


def dependency_worker(root, role, kind):
    """B's owner never waits for B's scope waiter while holding admission.

    A owns scope, requests admission; B owns admission, another B thread requests
    scope. A blocking kernel waiter sees a process cycle despite no thread cycle.
    Also usable unchanged in a two-host GPFS validation job.
    """
    root = Path(root)
    admission = Admission(root)
    scope = (lambda: record_lock(root, '.regression-scope.lock')) if kind == 'record' else (
        lambda: dataset_lock(root / 'dataset'))
    if role == 'A':
        _wait(root, 'global-held')
        with scope():
            _emit(root, 'scope-held')
            original = posix_locks.acquire_exclusive
            def requesting(handle):
                _emit(root, 'A-requesting')
                return original(handle)
            with patch('resource_admission.acquire_exclusive', requesting):
                with admission.locked():
                    _emit(root, 'A-result', acquired=True)
    else:
        errors = []
        requesting_event = threading.Event()
        original = posix_locks.acquire_exclusive
        def requesting(handle):
            requesting_event.set()
            return original(handle)
        def other_thread():
            try:
                module = 'control_state' if kind == 'record' else 'exact_hash_index'
                with patch(module + '.acquire_exclusive', requesting):
                    with scope():
                        _emit(root, 'B-result', acquired=True)
            except BaseException as error:
                errors.append(error)
        with admission.locked():
            _emit(root, 'global-held')
            _wait(root, 'scope-held')
            _wait(root, 'A-requesting')
            # Let A enter its acquisition before B introduces the reverse edge.
            time.sleep(.15)
            thread = threading.Thread(target=other_thread, daemon=True)
            thread.start()
            if not requesting_event.wait(10):
                raise TimeoutError('scope request')
            time.sleep(.15)
        # The admission owner releases independently, before joining its waiter.
        thread.join(20)
        if thread.is_alive():
            raise TimeoutError('scope acquisition after admission release')
        if errors:
            raise errors[0]


class PosixLockTests(unittest.TestCase):
    def test_contention_retries_are_capped_and_do_not_use_blocking_waiters(self):
        errors = [OSError(code, 'contention') for code in
                  [errno.EAGAIN, errno.EACCES, errno.EINTR] * 3]
        with patch('posix_locks.fcntl.lockf', side_effect=[*errors, None]) as lock, \
                patch('posix_locks.time.sleep') as sleep:
            posix_locks.acquire_exclusive(123)
        self.assertTrue(all(call.args == (123, posix_locks.fcntl.LOCK_EX |
                                           posix_locks.fcntl.LOCK_NB)
                            for call in lock.call_args_list))
        for call,cap in zip(sleep.call_args_list,[.005,.01,.02,.04,.05,.05,.05,.05,.05]):
            self.assertGreaterEqual(call.args[0],cap/2)
            self.assertLessEqual(call.args[0],cap)

    def test_unexpected_errors_and_cancellation_propagate(self):
        for code in (errno.EBADF, errno.EDEADLK, errno.ENOLCK):
            with self.subTest(errno=code), \
                    patch('posix_locks.fcntl.lockf', side_effect=OSError(code, 'fatal')), \
                    patch('posix_locks.time.sleep') as sleep:
                with self.assertRaises(OSError) as caught:
                    posix_locks.acquire_exclusive(123)
                self.assertEqual(caught.exception.errno, code)
                sleep.assert_not_called()
        with patch('posix_locks.fcntl.lockf', side_effect=BlockingIOError(errno.EAGAIN, 'busy')), \
                patch('posix_locks.time.sleep', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                posix_locks.acquire_exclusive(123)

    def test_thread_process_dependency_cycle_completes_for_both_scope_locks(self):
        for kind in ('record', 'dataset'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                procs = [subprocess.Popen([sys.executable, '-B', __file__, '--worker',
                                          kind, str(root), role], stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, text=True)
                         for role in ('B', 'A')]
                try:
                    for proc in procs:
                        out, err = proc.communicate(timeout=30)
                        self.assertEqual(proc.returncode, 0, out + err)
                    for role in ('A', 'B'):
                        self.assertTrue(json.loads((root / (role + '-result')).read_text())['acquired'])
                finally:
                    for proc in procs:
                        if proc.poll() is None:
                            proc.kill()
                        proc.communicate(timeout=10)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        kind, root, role = sys.argv[2:]
        if role == 'worker':
            role = 'A' if os.environ['SLURM_PROCID'] == '0' else 'B'
        dependency_worker(root, role, kind)
    else:
        unittest.main()
