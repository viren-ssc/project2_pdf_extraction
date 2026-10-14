# Admission lock performance correction

The 2026-10-14 10k commissioning run was canceled at the user's request.
All CPU/model-client/commit jobs and all eight GPU servers were canceled;
logs, journals, provenance and partial outputs remain in the original run root.
The production workload has not been restarted.

Process snapshots found CPU, model and commit workers waiting on the same
`.admission.lock`, while all eight GPU request queues were empty. An active-tree
census took 17.695 seconds. Artifact operations repeated that census under
global ownership and retained ownership across materialization and I/O.

`resource_accounting.py` replaces that write path with durable scope allowances:
reserve capacity atomically before I/O, release global ownership, perform the
operation and scope-only census, then atomically reconcile physical usage.
The scope lock excludes live writers before recovering an abandoned allowance.
The lock set is capped at 256 permanent stripes; scope records live only in the
bounded active ledger. Status metadata reads also occur outside global ownership.
Compaction/retirement exclude registered unit writers; terminal commit keeps its
existing exclusive claim/finalization barrier. Production safety defaults are
byte-for-byte equivalent syntax trees to the pre-fix defaults.

The new ledger schema is `work-admission-3`. A restart requires a **fresh root**;
schema-1/2 roots are rejected rather than silently migrated or mixed with old
writers. Usage telemetry includes conservative in-flight allowances and one
scratch-parent allocation allowance per open unit. See
[active-work-admission.md](active-work-admission.md) for the protocol and bounds.

Validation:

- Full documented suite: **314 tests passed** in 119.824 seconds, including six
  new regressions for overlapping writers, status availability, SIGKILL capacity
  retention/recovery, scope-only scans, interrupted writes and schema rejection.
- Two GPFS hosts, `ib12be-037` and `ib12be-038`: writers overlapped; status returned
  in **0.0124 seconds** while a writer remained inside its artifact operation.
- A killed writer's allowance prevented a competing host from spending the same
  headroom, including after the kill. Scope ownership/reconciliation reclaimed it
  and allowed the competing write. Physical and charged usage stayed below caps.
- Slurm validation job `6352775;gpsc5`: **COMPLETED, exit 0:0**. A scheduler prolog
  warning is retained in raw stderr; both distinct-host workers completed.
- `git diff --check` passed. No production limits were increased.

Evidence: `/gpfs/fs7/ssc/ssc_dsai/.cache/project2-admission-lock-fix-validation-20261014T141003Z/validation-report.json`
and `full-tests.log`, alongside the two-host harness and raw Slurm logs.
These synthetic checks validated scoped I/O overlap and crash safety. Attempt 2
subsequently exposed process-level POSIX deadlock detection and long admission
waits under production concurrency; removal of the production serialization has
not been established. See [posix-lock-acquisition-fix.md](posix-lock-acquisition-fix.md)
for the follow-up correction and validation limits.
