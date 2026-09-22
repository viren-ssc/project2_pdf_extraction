
# SLURM Jobs

Run all submission commands from the repository root on the configured SSC
cluster. The scripts contain cluster-specific accounts, container images,
paths, and Conda interpreters. Source `$HOME/shared_cache_env.sh` before manual
Docling or Granite commands; Docling requires `DOCLING_ARTIFACTS_PATH`.

## Active jobs

- `final/` runs one PDF through CPU inspection/extraction, conditional Granite
  picture processing, optional enabled Chandra processing, and finalization.
- `warc-pilot/` runs validated PDF manifests as corresponding SLURM arrays.
- `benchmarks/` contains CPU-allocation experiments.
- `evaluation/` submits the controlled legacy regression workflow.
- `unified/` supports the earlier implementation and remains because the
  evaluator still consumes `outputs/unified/eval_*`.

Use `slurm/final/submit_final_pipeline.sh` for the active single-PDF pipeline
and `slurm/warc-pilot/submit_warc_pilot_arrays.sh` for the validated pilot.

## Single-PDF GPU targets

The single-PDF submitter keeps CPU extraction, GPU processing, and finalization
on one cluster and connects them with `afterok` dependencies. V100 on GPSC5 is
the default:

```bash
bash slurm/final/submit_final_pipeline.sh /path/to/document.pdf run_name
```

Select A100 on GPSC7 explicitly:

```bash
GPU_TARGET=a100 \
bash slurm/final/submit_final_pipeline.sh \
  /path/to/chart-bearing.pdf \
  a100_chart_test
```

The submitter prints the CPU, Granite, and finalization job IDs and, when
Chandra routing is enabled, the additional Chandra job ID. It also prints an
exact `sacct` command for timing.
A successful final run contains `source.pdf`, `combined_result.md`,
`document_result.json`, and `run_summary.json` with `pipeline_complete` set to
true.

## GPSC7 A100 environment test

Create the ignored log folder before submitting because SLURM opens the output
files before the job script starts:

```bash
mkdir -p logs/final
sbatch -M gpsc7 slurm/final/test_a100_environment.sh
```

After the job finishes, inspect the matching output and error files under
`logs/final/`. A successful run reports the driver, PyTorch, Transformers,
CUDA runtime, A100 device details, and a passed CUDA tensor calculation.

## Four-cluster 100-record experiment

The historical `picture_scale_100_v2` batch contained 100 source records. One
payload lacked a PDF signature, so validation submitted 99 PDFs. Reconstruct
the ordered valid portion without modifying the historical outputs:

```bash
MANIFEST_ROOT="$PWD/outputs/reconstructed-manifests"
OUTPUT_ROOT="/gpfs/fs7/ssc/ssc_dsai/.cache/project2-final-outputs"
mkdir -m 700 -p "$MANIFEST_ROOT"

for index in $(seq -f '%06g' 1 99)
do
  manifest=$(find "$OUTPUT_ROOT" -maxdepth 3 \
    -path "*/picture_scale_100_v2_${index}_*/routing_manifest.json" \
    -print -quit)
  test -n "$manifest"
  jq -r '.source_pdf | split("/")[-1]' "$manifest"
done > "$MANIFEST_ROOT/picture_scale_100_v2_records.txt"
```

Append the exact historical invalid filename as record 100. Do not substitute
a different valid PDF because the validation exclusion is part of the test:

```bash
INVALID_PDF_NAME="replace-with-the-historical-invalid-filename.pdf"
  test -f "/gpfs/fs7/ssc/ssc_dsai/.cache/project2-warc-pdfs-20k/pdfs/$INVALID_PDF_NAME"
printf '%s\n' "$INVALID_PDF_NAME" \
  >> "$MANIFEST_ROOT/picture_scale_100_v2_records.txt"
```

The active submission path requests 8 persistent A100 services by default, split
evenly between Chandra and Granite Vision, then submits the 1,000-PDF workload
directly. Set `VISION_GPU_COUNT` from 2 through 16 to change the request. Chandra
receives the extra service for odd counts. The controller starts once
`VISION_STARTUP_MIN_GPUS` healthy services include both models, and later
allocations join through a new recorded queue binding. CPU array concurrency
defaults to unlimited eligibility on each of the four clusters, while SLURM
account, QOS, and hardware limits still control the number that run concurrently:

```bash
SCALE_PDF_LIST=/path/to/scale-list.txt \
SCALE_PDF_ROOT=/path/to/scale-pdfs \
CPU_CONCURRENCY=unlimited \
CHANDRA_ROUTING_MODE=enabled \
CHANDRA_CLIENT_CONCURRENCY=16 \
GRANITE_CLIENT_CONCURRENCY=16 \
VISION_GPU_MEMORY_UTILIZATION=0.90 \
VISION_MAX_NUM_SEQS=16 \
VISION_GPU_COUNT=8 \
VISION_STARTUP_MIN_GPUS=2 \
REBALANCING_MODE=enabled \
GPU_IDLE_RELEASE_SECONDS=900 \
CHANDRA_MAX_SOURCE_PIXELS=100000000 \
CHANDRA_MAX_INPUT_PIXELS=6291456 \
CHANDRA_MAX_INPUT_EDGE=4096 \
RUN_FAMILY=direct_1000_run_name \
bash slurm/scale-experiment/submit_chandra_streaming_pipeline.sh
```

Each service can run 1 through 32 independent queue callers against its local
vLLM endpoint. Chandra and Granite are configured separately and default to 16.
Every caller keeps its own claim, lease, result, retry, and provenance record.
The selected values are stored in `resource_configuration.json`.

Streaming runs default to unlimited CPU array eligibility, enabled Chandra
routing, and enabled dynamic GPU rebalancing. Set the corresponding environment
variables explicitly to override these defaults for controlled comparisons.

When CPU producers remain open but the GPU queue has been idle for 15 minutes,
the controller releases all requested GPU jobs. CPU producers continue publishing
durable tasks without workers. When new GPU work appears, the controller
reacquires the services, preserves the latest model layout, publishes a new
queue binding, and drains the work. Set
`GPU_IDLE_RELEASE_SECONDS=0` to disable this long-tail resource policy.

The Chandra limits bound original decoded pixels and the post-preparation image
sent to vLLM. Resizing preserves aspect ratio, and both original and input
dimensions and byte counts are retained in queue provenance. Request telemetry
also separates queue wait, preprocessing, inference, validation, and output
writing. vLLM request-ID headers are enabled so queue task attempts can be
correlated with service requests.

The configured caller count and `max_num_seqs` are upper bounds. Use observed
request concurrency and the deduplicated logical-task and attempt metrics when
evaluating a canary. Do not interpret a lower observed peak as a safety limit.

Dynamic two-way reassignment is available for controlled canaries and remains
disabled by default. Enable it with `REBALANCING_MODE=enabled`. The controller
samples every 60 seconds, estimates remaining Chandra and Granite work in
seconds, and requires five consecutive samples before requesting one slot
switch. While CPU producers remain open, each model keeps at least one slot.
The predicted saving must exceed twice the configured model-switch cost, and a
slot must remain on its assignment for 30 minutes. These defaults can be
recorded explicitly with `REBALANCE_POLL_SECONDS`,
`REBALANCE_PERSISTENCE_SAMPLES`, `REBALANCE_MIN_DWELL_SECONDS`,
`REBALANCE_BENEFIT_MULTIPLIER`, and `REBALANCE_SWITCH_COST_SECONDS`.

A selected service stops its queue callers, returns unfinished claims through
lease recovery, unloads vLLM, verifies GPU memory release, loads and tests the
new model, and publishes a new service generation. A failed load rolls back to
the previous model. Two failed switches freeze that slot from further
selection. Switch requests, snapshots, outcomes, active layouts, model
revisions, GPU UUIDs, and service generations remain in the service session.

Cross-cluster SLURM dependencies are not assumed. CPU, GPU, and finalization
workers coordinate through atomic files under the experiment root. Each CPU
task publishes its model-routed work into one shared queue immediately after
that document finishes extraction. GPU services claim only their owned task
types while later CPU tasks continue running.

The direct `submit_multicluster_experiment.sh` worker-pool interface below is
historical and should not be used for the active split-service run:

```bash
V100_WORKERS=2 \
A100_WORKERS=4 \
GPU_TASK_MAX_ATTEMPTS=3 \
GPU_WORKER_REPLACEMENT_LIMIT=3 \
GPU_CLAIM_LEASE_SECONDS=900 \
GPU_WORKER_IDLE_SECONDS=30 \
GPU_WORKER_MAX_TASKS=1000 \
CPU_MAX_ATTEMPTS=12 \
CPU_MEMORY=7G \
CPU_WALLTIME=01:00:00 \
CPU_MEMORY_TIERS=7G,14G,28G,56G \
CPU_WALLTIME_TIERS=01:00:00,02:00:00,04:00:00,08:00:00 \
CPU_RETRY_BACKOFF_SECONDS=120,600,1800 \
FINALIZATION_BATCH_SIZE=100 \
FINALIZATION_MAX_ATTEMPTS=3 \
FINALIZATION_CLAIM_LEASE_SECONDS=900 \
PROJECT2_STORAGE_ROOT="/gpfs/fs7/ssc/ssc_dsai/.cache" \
SOURCE_PDF_LIST="$MANIFEST_ROOT/picture_scale_100_v2_records.txt" \
RUN_PREFIX="multicluster_100_shared_queue_v1" \
bash slurm/scale-experiment/submit_multicluster_experiment.sh
```

`V100_WORKERS=0` or `A100_WORKERS=0` disables that pool for a one-cluster
drain test. At least one pool must be requested. Worker count is independent
of task count. Each allocated worker loads Granite once and claims up to
`GPU_WORKER_MAX_TASKS` during its allocation.

The queue uses atomic claim directories, renewable leases, bounded attempts,
and task-specific publication locks. A crashed or preempted worker leaves a
claim that another worker can recover after its lease expires. Results are
written to temporary directories beneath each run's `charts/` folder and
renamed into place only after validation. The terminal success marker is
written last. A valid published success takes precedence over an expired
claim.

Worker submission, replacement, and capacity-continuation limits are tracked
separately for Granite and Chandra. If one model family exhausts its recovery
budget, only that family's remaining task types become terminal failures. A
healthy Granite pool cannot hide stranded Chandra work, and a Chandra worker
does not prevent Granite chart or photograph recovery.

Input preparation seals `source_audit.jsonl` and `documents.jsonl` before the
CPU, GPU, and finalization expected counts are initialized. Invalid source
records are reported and are not replaced. Direct PDFs and recovered ZIP
payloads are copied into content-addressed storage under the ignored
experiment root, so later corpus changes cannot alter a sealed experiment.
The initial `CPU_MEMORY` and `CPU_WALLTIME` must match the first configured
retry tiers, preventing an OOM or timeout retry from requesting fewer
resources than the failed allocation.

The coordinator owns `cpu-attempt-ledger/`. It reconciles only job IDs recorded
in the experiment, submits retries in cluster and resource-tier batches, and
keeps partial failed run folders in the ledger archive. OOM retries use 7, 14,
and 28 GB. Timeout retries use one, two, and four hours. Infrastructure retries
rotate through GPSC5, GPSC6, GPSC7, and GPSC8. The coordinator checkpoints and
requeues itself before its allocation ends instead of creating generic failure
markers for unfinished work.

Use the scoped status command instead of a user-wide monitoring loop:

```bash
python scripts/text-extraction/document-routing/final/experiment_status.py \
  --experiment-root "/gpfs/fs7/ssc/ssc_dsai/.cache/project2-scale-manifests/$RUN_PREFIX" \
  --query-slurm
```

The report separates input reconciliation, processing completion, strict
pipeline success, and whether the requested sample size was actually met. It
also separates Granite charts, Granite photographs, explicit Chandra work,
automatic shadow selections, and Chandra failure fallback work.

Archive safety defaults are 512 MiB per member, 1 GiB total uncompressed
content, 1,000 members, and a 100:1 compression ratio. Override the matching
`MAX_ARCHIVE_*` settings only for a separately reviewed experiment. Chandra
failure fallback remains disabled until its calibration gate passes. After
that gate, enable only the failure path with
`CHANDRA_FAILURE_FALLBACK=enabled`; this does not enable automatic Chandra
routing. Supply the calibrated service list through `CHANDRA_ENDPOINT_FILE`.

Queue state is divided into bounded document batches:

```text
/gpfs/fs7/ssc/ssc_dsai/.cache/project2-scale-manifests/<run-prefix>/gpu-queue/
  ready-batches/
    chandra/batch-000000.ready/
    granite/batch-000000.ready/
  retired-batches/
    chandra/
    granite/
  batches/batch-000000/
    tasks/
    pending/
    claims/
    attempts/
    terminal/
```

The model-specific ready indexes contain lightweight task markers, while the
canonical task state remains under `batches/`. Chandra workers scan only the
Chandra index and Granite workers scan only the Granite index. After every
producer in a batch closes and that model has no pending or claimed work, the
empty active index is replaced by a retirement record. Queue schema 1.1 runs
remain readable through their shared `ready-batches/batch-*.ready` markers;
new queues use schema 1.2 and the partitioned indexes.

Workers do not interpret an initially empty queue as completion. They stop
only after `cpu_production_complete.json` exists and every published task is
terminal, or after the coordinator writes a stop marker. Once the queue is
terminal, the coordinator cancels only the exact GPU pool job IDs recorded in
`job_ids.tsv` and waits for those jobs to leave `squeue`. Coordinator-requested
cleanup is reported separately from unexpected worker failure.

Finalization does not wait for the global GPU queue. The coordinator
continuously reconciles each committed CPU publication. A zero-picture
document becomes ready immediately. A document with picture work becomes
ready when all of its own tasks are terminal, including explicit terminal
failures that permit partial finalization. Ready documents enter a second
sharded queue:

```text
/gpfs/fs7/ssc/ssc_dsai/.cache/project2-scale-manifests/<run-prefix>/finalize-queue/
  submissions/
  submission-attempts/
  batches/batch-000000/
    tasks/
    pending/
    submission-claims/
    claims/
    attempts/
    terminal/
```

The coordinator reserves newly ready documents in bounded batches and submits
arrays across GPSC5 through GPSC8. Finalization claims are atomic and leased.
A crashed task can be retried after lease recovery, while a successful
terminal result prevents stale work from running again.

The GPU deadline does not end finalization. After open GPU tasks receive
terminal failure records, the coordinator continues reconciling and submitting
ready documents until the separate finalization cutoff. Submitted reservations
remain active while their exact recorded SLURM job is pending or running. When
that job leaves `squeue`, only its unfinished document reservations are
released for retry. On normal completion, finalization arrays settle without
cancellation so their status and timing sidecars remain authoritative.
At the finalization cutoff, open documents receive cutoff terminals only after
the exact recorded finalization jobs are confirmed absent from `squeue`. If
settlement cannot be confirmed, live claims are preserved and the coordinator
does not publish a report that could race active workers. The final failure TSV
comes from queue terminal records, so CPU producer failures, finalization
command failures, and coordinator cutoffs remain distinct.

Open GPU tasks receive deadline failure terminals only after every exact GPU
worker job is confirmed absent from `squeue`. Failed settlement checks are
retried. If the workers cannot be confirmed stopped before the coordinator
buffer ends, their claims are preserved and no potentially racing final report
is written.

If one GPU pool submission fails, the other pool can drain the complete
queue. If both submissions fail, or the queue reaches the coordinator
deadline, open tasks receive explicit terminal failure metadata and the
report is marked partial. Finalization still runs for successful CPU outputs
so `finalize_successes` remains distinct from `pipeline_complete`.

The coordinator uses one 28-hour deadline within its 30-hour allocation. At
the deadline, missing markers are recorded as failures and a partial report is
still produced. Submission failures are also recorded; if the coordinator
itself cannot be submitted, the submitter prints exact commands for cancelling
only the CPU jobs accepted by that invocation.

The completed experiment writes:

```text
/gpfs/fs7/ssc/ssc_dsai/.cache/project2-scale-manifests/<run-prefix>/multicluster_documents.csv
/gpfs/fs7/ssc/ssc_dsai/.cache/project2-scale-manifests/<run-prefix>/multicluster_summary.json
```

The summary separates original, valid, excluded, failed, finalization-command
success, and pipeline-complete document counts. Per-document records include
CPU completion, GPU readiness, finalization readiness, submission, queue wait,
start, end, attempts, stale recovery, and terminal GPU failures. Aggregate
metrics report documents finalized before global GPU completion, zero-picture
documents finalized before GPU allocation, expected worker cleanup, retries,
allocation lifetime, model loading, inference, makespan, and throughput.
Existing `picture_scale_100_v2_*` outputs are never reused or overwritten.

## Stage 1 CPU benchmark

Test corpus:       24 PDFs
Configurations:    2, 3, 4 CPUs/PDF
Memory:            7 GB/PDF
Output logic:      unchanged

Selected active allocation: 2 CPUs and 7 GB per PDF.

This configuration had the highest projected throughput under the fixed
24-core benchmark budget, the lowest CPU-core cost per PDF, and completed all
24 samples. Peak observed memory was approximately 5.2 GiB.

The earlier 16 GB request effectively allocated five CPUs because memory is
coupled to CPU allocation on the SSC `standard` partition. The current setting
is benchmark-derived, not a guarantee for unusually large documents. The
multicluster coordinator now sends memory outliers through configurable 7, 14,
and 28 GB retry tiers while preserving the first-attempt failure record.
