# POSIX acquisition correction after commissioning attempt 2

Attempt 2 exposed `OSError(35, "Resource deadlock avoided")` during extraction
and commit. It was canceled at the user's request on 2026-10-14 at
14:54:52 UTC. Its root remains preserved:
`/gpfs/fs7/ssc/ssc_dsai/.cache/project2-commissioning-10k-attempt2-20261014T142451Z`.
Attempt 1 also remains preserved; neither attempt is resumed by this change.

POSIX record locks belong to processes. One process can hold admission on one
thread while another thread waits for a scope held by a different process that
is waiting for admission. The independent admission owner can release without
waiting for its scope waiter, so there is no application thread deadlock. The
kernel's process-level blocking-wait graph nevertheless reports a cycle and
rejects an acquisition with EDEADLK. Both extraction and commit hit this pattern.

`posix_locks.acquire_exclusive` uses `LOCK_EX | LOCK_NB` attempts with interruptible
backoff from 5 ms to a 50 ms cap. This avoids adding blocking kernel wait edges.
Admission, control/scope and dataset locks all use it. Local thread exclusion,
reentrancy, application lock order, permanent lock inodes, cross-host POSIX
ownership and release on process death are retained. Contention and interrupted
system calls retry; other errors and cancellation propagate. Acquisition has no
timeout and never steals an old owner's lock. This is not a remedy for genuine
application lock-order violations or a fairness guarantee.

The ledger stays `work-admission-3`. No production safety defaults, reservations,
or capacity decisions change.

Validation:

- Full documented suite: **317 tests passed** in 123.116 seconds.
  `git diff --check` passed.
- New regressions cover the actual thread/process dependency cycle for both
  control/scope and dataset locks, capped contention retries, unexpected errors
  and cancellation.
- Negative controls restoring blocking acquisition reproduce EDEADLK for both
  lock types.
- Two GPFS hosts (`ib12be-036`, `ib12be-037`) completed five cycles per lock type,
  ten total, with both owners acquiring successfully in every cycle.
- The same two hosts passed concurrent artifact writes and SIGKILL allowance
  retention/recovery. Status took 0.0040 seconds during an open artifact write.
- Slurm validation job `6352815;gpsc5` completed with exit 0:0. Raw stderr retains
  a scheduler prolog warning; both hosts and both validation steps completed.

Evidence, harnesses and full-suite output are retained under
`/gpfs/fs7/ssc/ssc_dsai/.cache/project2-posix-lock-fix-validation-20261014T150020Z`.

Attempt 2 ended with 39 successful CPU extractions, 7 committed PDFs and none
published. Its document scope census p95 was at most 5 ms, but admission-context
acquisition reached 248.5 seconds. Durable ledger persistence remains a measured
performance concern. These lock-correctness checks do not establish acceptable
108-worker extraction throughput or satisfy the commissioning no-long-waits
criterion. A subsequent commissioning validation must measure that explicitly;
production has not been restarted.
