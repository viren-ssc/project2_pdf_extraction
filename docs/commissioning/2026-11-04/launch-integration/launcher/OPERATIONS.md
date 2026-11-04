# Original 10K executable launch integration

Entrypoint: `launch.py submit --execute`. It invokes the accepted continuation adapter; it does not replace or edit its implementation. No source, routing, concurrency, memory, identity, claim or publication changes are made. The original operator-config and original controller remain authoritative.

```
/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python -B /home/vib000/canai_projects/outputs/10k-launch-integration-20261104/launch.py preflight
/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python -B /home/vib000/canai_projects/outputs/10k-launch-integration-20261104/launch.py submit --execute
```

Submission remains blocked until authentic SHA256-bound clearance for all three long documents and stopped recovery controllers/terminal jobs/no claims are verified. The approved retain_exhausted disposition stays in the original release-gates.json. No 10K GPU warmup occurs until the accepted controller job starts and repeats clearance, resource and ownership checks. It provisions through original deployment 80c5599ce1e8, then requires healthy pinned six/two endpoints before running accepted continuation. Failures remain blocked. This package is ready for invocation, not an armed background watcher.

Transport replaces only the script token with `--wrap=exec /bin/bash <real immutable script path>`. Both CPU command submissions and model reconciliation are covered. All original resource/export options are retained. Supervisor wrapper contract inputs are provided here: byte-identical original run-config, an explicitly false launch-gate presence record, and the external supervisor entrypoint. Actual authority remains the original release-gates and accepted guarded lease. Tests run the real supervisor shell wrapper from a simulated Slurm spool script; execute actual accepted launch contracts for CPU, consumers, models and supervisor; and run real accepted GPU reconciliation against disposable registries. No actual production scheduler execution is claimed from these tests.

Submission has one stable cross-process lock and fsynced atomic intent. Every nonzero, malformed, missing or lost acknowledgement retains the intent and forbids another sbatch. Never remove `submission.json` or lock files to retry. Use exact-name/user accounting reconciliation:

```
/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python -B /home/vib000/canai_projects/outputs/10k-launch-integration-20261104/launch.py reconcile
```

No match, unavailable accounting or multiple matches stays blocked. Reconciliation never submits a replacement. After queue delay, the supervisor repeats preflight and holds the two existing recovery ownership leases throughout 10K execution, preventing bridge restart. It neither takes ownership from a live owner nor touches recovery jobs/claims. Loss of those existing leases signals accepted controller shutdown. This is reuse of established owner locks, not a new document locking system. The model submission wrapper also keeps ambiguous/nonzero acknowledgements quarantined under accepted registry recovery instead of blindly retrying.

The supervisor records early operational checkpoints at 60-second intervals after CPU controller startup, requiring fresh controller authority, exact scheduler worker identities, pinned healthy endpoints and new durable publications before `real_processing_verified:true`. Original publication hashes/commit identities must be preserved. Queueing or CPU admission alone is never success. A checkpoint query/consistency failure is recorded as pending, not success; accepted controller retains its own independent supervision and telemetry. Full stopped semantic/output validation remains required after commissioning.

```
/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python -B /home/vib000/canai_projects/outputs/10k-launch-integration-20261104/launch.py checkpoint
```

Post-recovery identity handling is root-scoped. Accepted publication reads only `root/dataset/published.json` and deduplicates that root's segments. No cross-run publication reuse/import exists in the accepted continuation. Both PDFs remain pending original identities and must run again for the 10K's own publication. Run only after recovery owners, workers, claims and model work are cleared. Then independent canonical commits/publications are correct for each run; they are not duplicate publication within the 10K. Tests demonstrate identical documents independently published into two disposable roots and same-root repeated publish remaining idempotent. No original state is marked complete on the strength of validation results. Cost: repeat full extraction and any required models; historical 1717 Docling conversion alone took 17,899 seconds (about five hours), so substantial additional CPU time is expected, not a measured duration prediction for the other PDFs.

Historical 1717 decision is BLOCKED in `evidence/1717-clearance-review.json`: natural strict completion, worker process cleanup, memory reduction and compatible protected modules are documented, but historical overall controller cleanup/lease clearance was inconclusive. That limitation is preserved. No new passed certificate or rerun was produced.

The single scheduler snapshot at 2026-11-04 19:04 UTC failed with database connection refused. Copied progress files last reported RUNNING/unpublished at approximately 19:03 UTC. These do not establish current live scheduler state. The launcher fails closed on this error. No recovery polling, new supervisor, cancellation or second idle GPU fleet was introduced.
