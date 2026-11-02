"""Cross-host POSIX lock acquisition without process-wide blocking wait edges."""
from __future__ import annotations

import errno
import fcntl
import random
import time


def acquire_exclusive(handle):
    """Wait for kernel ownership, polling with a capped, interruptible delay.

    Blocking record locks use a process-owned deadlock graph. Independent
    threads waiting for different locks can form a false cycle in that graph,
    producing EDEADLK even when an owner thread will release unconditionally.
    Nonblocking attempts avoid inserting those kernel wait edges. Callers must
    still serialize threads locally and obey the application lock order.

    Ownership remains a POSIX record lock: cross-host exclusion and automatic
    release on process death are unchanged. There is no age-based lock theft or
    acquisition timeout. Unexpected errors and cancellation propagate.
    """
    delay = 0.005
    while True:
        try:
            fcntl.lockf(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EINTR):
                raise
        time.sleep(random.uniform(delay/2,delay))
        delay = min(delay * 2, 0.05)


def acquire_shared(handle):
    """Shared readers use the same persistent POSIX inode as exclusive writers."""
    delay=.005
    while True:
        try:
            fcntl.lockf(handle,fcntl.LOCK_SH|fcntl.LOCK_NB)
            return
        except OSError as error:
            if error.errno not in (errno.EACCES,errno.EAGAIN,errno.EINTR):raise
        time.sleep(random.uniform(delay/2,delay))
        delay=min(delay*2,.05)
