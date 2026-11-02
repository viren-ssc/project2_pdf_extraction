# PDF extraction modules

The production entry point is `warc_pipeline.py`; bounded resubmittable lanes
use `pipeline_refill.py`. See the repository [README](../../../../README.md),
[Slurm usage](../../../../slurm/README.md) and
[storage layout](../../../../docs/storage-layout.md) for operation.

`pipeline.py` handles one document's extraction. PyMuPDF inspection and Docling
layout/OCR/table/form processing route eligible page tasks to Chandra OCR 2
and picture crops to Granite Vision. `document_assembly.py` combines durable
outputs into CanonicalDocument and training text. Exact PDF and retained-image
identities, provenance, routing policy and quality rules are preserved across
CPU scheduling and unit compaction.

Tables retain canonical structured data and original CSV; VLM table correction
is not part of the production policy. Form handling is conservative. Content
retention and coverage are described in the existing
[policy](../../../../docs/pdf-content-retention-policy.md) and
[coverage documentation](../../../../docs/content-coverage.md).

CPU slots use persistent extractor children and request another admitted PDF
when free, including from later units. Units remain fixed membership and
publication containers. Model/commit/publication/retry use the same durable
claims and journals; the CPU candidate order never authorizes execution.

Run the permanent regression suite from this directory:

```bash
umask 0077
/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python -m unittest discover -p 'test_*.py'
```

Scale harnesses, forensic traces and generated acceptance reports belong in
external evidence roots, outside the production repository.

### Preemptible model services

`model_services.py reconcile --root /external/services --project /path/to/project2_pdf_extraction`
maintains six Chandra and two Granite independent one-GPU Slurm jobs. It uses
`gpsc7/gpu_a100`, `ssc_dsai__gpu_a100`, 8 requested CPUs, 64 GiB RAM, 18 hours,
and explicit `--requeue`. The scheduler may allocate more CPUs to satisfy its
memory-per-CPU limits. Placement is not pinned. `--spread-job` concerns placement
within a multi-node job; it does not distribute these independent one-node jobs.

The reconciler needs an existing supervised/resubmittable control allocation.
Restarting it against the same service root adopts the durable owned slots.
RUNNING/PENDING/requeued allocations represent requested capacity; only confirmed
terminal allocations are replaced. Scheduler calls run once per minute, never
per model request. Lost submission acknowledgements are reconciled by a unique
submission name; an unresolved acknowledgement is quarantined, never blindly
resubmitted. Submission failures back off from 60 seconds to at most 30 minutes.
No reconciler operation cancels or modifies another job.

Pass `MODEL_SERVICES_ROOT=/external/services` to **all** existing S1 refill roles.
Keep one model-client array lane per logical replica (Chandra 0–5, Granite 0–1).
Each lane discovers its replica anew each pass; remaining healthy lanes claim
unowned work through the existing document arbitration. A per-root/logical-slot
lock enforces client concurrency 1, independently of server max-num-seqs=16.
Legacy explicit endpoints remain supported for fixed-service callers.

`state.json` per replica contains schema, kind, logical_service, replica,
deployment, job_id, restart_count, generation, host, port, model_id, revision,
STARTING/READY/STOPPING/LOST state, started_at, ready_at and last_health_at.
Each startup has a new restart-count/UUID incarnation and holds a lifetime slot
lock. Atomic state publication, a 45-second health freshness limit, and a current
owned RUNNING scheduler record on the same host with the same Slurm restart
count gate dispatch. Scheduler records
expire after 90 seconds. Fresh generations bypass old connection-failure cooldowns.
Compatibility `endpoint.ready` markers are not authoritative for dynamic clients.
Health checks use `/v1/models`, never inference. Readiness is published only after
the child is alive and the expected model identity is served. Generation loss
interrupts the client's wait; only network IO runs in its disposable thread,
which cannot persist output. The existing 900s Chandra / 300s Granite HTTP
request timeouts and all model decoding settings remain unchanged.

Confirmed infrastructure loss writes a nonfinal `infrastructure_retry` under
the existing document claim and task key. It does not spend a Chandra semantic
attempt. Each returned semantic response is checkpointed in accounted scratch
before another request; recovery replays at most two persisted responses without
resending them. Only the active task's bounded checkpoint is retained; it is
removed after authoritative final append. A crash after server execution but
before durable client receipt may execute a request again (at-least-once), while
existing claims and fresh final checks preserve one authoritative final. No live
claim is forcibly stolen. Existing finite HTTP waits release claims on service
loss; process death is recovered through existing owner liveness, including a
PID-namespace-qualified local PID check even when the parent Slurm allocation
is still running. Hostname equality alone never authorizes a local PID check
for a Slurm owner: separate job containers can share a host but not PID visibility.
Legacy Slurm identities without a namespace retain conservative scheduler-only
liveness.
Corrupt checkpoints and result-persistence failures remain resource/durability
faults, not semantic OCR failures.

New document admission uses the existing admission ledger and safety envelopes.
`Admission.bind_model_services(root, ...)` enables pressure and accepts configurable
`throttle_minutes=10`, `pause_minutes=30`, `pause_resume_minutes=15`,
`resume_minutes=5`. Rates use bounded 10-second terminal-count bins over 5 minutes,
refreshed every 15 seconds; fewer than 5 finals or less than 60 seconds uses
provisional per-root/per-endpoint rates of 2 Chandra / 8 Granite tasks per minute
for a four-root deployment. Recent rates scale down immediately with READY
capacity. Backlog minutes are pending tasks / terminal tasks per minute.
Zero capacity explicitly produces undefined backlog minutes and PAUSED, never
division by zero. THROTTLED halves the existing active-document admission cap;
PAUSED admits no new documents. Existing admitted CPU work, model work and commit
continue. Resume occurs automatically as capacity/backlog recover. A stale
pressure control signal pauses new admissions after 75 seconds; it does not
cancel workers or lose task authority. All original byte/entry/artifact floors
remain in force. Bootstrap rates and minute thresholds are conservative provisional
fault-test settings, not certified production throughput estimates.

Production startup may release CPU at one healthy endpoint per model family;
subsequent capacity may be zero without global shutdown. Fault tests deliberately
start with all six plus two READY to exercise losses after work begins. Optional
capacity/events telemetry is bounded and separate from service control records;
GPU sampler disappearance must not be used by an external supervisor to cancel
CPU roots. Fatal archive, accounting, journal and authoritative-result failures
retain their existing handling. No durable slim CPU-to-GPU handoff is introduced.

## Elastic execution (24-worker lanes)

Fixed commissioning remains available through the existing deterministic
commissioning harnesses and their frozen packages. Elastic execution uses
`elastic_runtime.py` and a separate durable controller directory. It does not
change routing, extraction, model, retry, or output semantics.

Each extraction lane requests 40 CPUs and `144000M`, with exactly 24 workers.
The memory supervisor pauses admissions at 85 decimal GB, resumes after at
least five continuous seconds at or below 78 GB, and retains the 109/132 GB
hard/emergency limits. A bounded EWMA memory-growth predictor adds an early
pause. Cgroup charged memory remains primary, then PSS, then RSS fallback.

Run the elastic controller against existing canonical, planned roots and the
resolved retained service registry. Without `--apply` it only observes:

```sh
python elastic_runtime.py --directory /nfs/evidence/run/controller \
  --services /gpfs/run/services-shared --root /gpfs/run/P0 \
  --root /gpfs/run/P1 --root /gpfs/run/P2 --root /gpfs/run/P3 \
  --policy /nfs/evidence/run/scaling-policy.json --budget-seconds 1200
```

`--apply` authorizes owned Slurm consumer/downstream jobs, bounded extraction
lane submissions, and desired GPU-fleet updates. The service reconciler must
use this source version to follow dynamic registered desired counts. Preserve
serving GPU jobs when handing off an older fixed reconciler; run only one
reconciler and one elastic controller for the deployment.

The default live-validation caps are 16 GPUs and 40 extraction lanes. Global
configuration caps remain 48 GPUs and 104 lanes. Caps are never targets.
Controller, lane, and submission state are fsynced atomically. Deployment
ownership is held by a cross-host POSIX process-lifetime lock. A stale
controller stops new CPU admission, and uncertain sbatch delivery is recovered
by unique scheduler identity rather than resubmitted blindly.

The fast loop runs every five seconds. READY recovery requires 90 seconds of
stability and 180 seconds of healthy conditions before admission ramps by two
lanes per 30-second step. Resource snapshots are cached for five minutes;
per-node free CPU and unallocated Slurm memory both constrain placement.
Queues use sustained normalized growth plus length and oldest-age limits.
Finished roots do not gate unfinished roots or receive new extraction lanes.

A `DRAIN` marker in the controller directory stops new extraction allocations
and retires CPU lanes after safe current work. Model/downstream consumers keep
finishing and committing existing work. Normal controller shutdown requests
this same lane drain and preserves GPU services. `health-mask.json` is a
commissioning-only, reduction-only input: a UTC epoch `timestamp` and optional
`chandra`/`granite` counts can suppress READY inputs for at most 300 seconds.
It cannot invent capacity or cancel endpoints. Remove it to observe recovery.

Compact controller telemetry, structured incidents, resource history, owned
job intents, and lane generations are stored under the evidence directory.
Run `test_elastic_capacity`, `test_elastic_runtime`, and the existing memory,
model-service, admission, preparation-recovery and refill regression suites
in the established OCR Python environment before live execution.

Capacity learning requires sustained loaded observations and actual busy
replicas; sparse traffic and a serial multi-page PDF keep conservative
24-worker bootstrap service rates. Per-task final timestamps, rather than
PDF-batch completion times, feed service telemetry. Additional GPU requests
require sustained model pressure with usable PDF parallelism or high measured
utilization. Ambiguous submission recovery uses durable query backoff and
quarantines unresolved ownership instead of blindly resubmitting.
