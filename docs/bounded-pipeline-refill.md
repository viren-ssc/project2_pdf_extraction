# Bounded pipeline refill

`pipeline_refill.py` repeatedly calls the existing `warc_pipeline.py` CLI.
It adds no work database, permanent service, job submission, or GPU server.
Run CPU lanes, one model lane per resident endpoint, and a downstream lane
concurrently. Each allocation has a fixed time/pass budget and can be
resubmitted against the same compatible run root. Preserve canceled or forensic runs separately.

The original resident server launchers retain their ports, model settings,
readiness files and ownership checks. Start those servers once, then run
reconnecting client lanes. Readiness is checked by the production `/v1/models`
verification each model pass; loss/missing readiness is a nonzero stage error.
New orchestration does not reload or kill externally owned servers.

Source `$HOME/shared_cache_env.sh`, use umask 0077, and write Slurm stdout/stderr
to a separate commissioning log directory. `slurm/s1/run_s1_refill.sh` is a
supported bounded allocation wrapper. Required environment:

- `S1_ROOT`: compatible managed run root outside the source archives.
- `REFILL_ROLE`: `cpu`, `models`, or `downstream`.
- `REFILL_BUDGET_SECONDS`: shorter than allocation wall time; the command
  reserves an additional 30-second shutdown margin.
- CPU: `EXTRACT_WORKERS` and optional `UNITS_FILE` to restrict the logical units
  eligible for this allocation. Resource caps remain authoritative.
- Models: `MODEL_KIND`, existing `SERVICE_ROOT`, and `MODEL_REPLICA` or array
  task index. For six Chandra endpoints use a bounded 0-5 client array; for two
  Granite endpoints use 0-1. Set `CHANDRA_ENDPOINT_CONCURRENCY` and
  `GRANITE_ENDPOINT_CONCURRENCY` independently (integer 1..32, default 1).
  Each slot holds one document claim and runs its requests/retries serially. Servers and
  clients keep independent allocations/lifetimes.

Direct equivalents, in the appropriate existing Python environment:

```bash
python pipeline_refill.py --root "$S1_ROOT" --role cpu \
  --workers 11 --budget-seconds 7000 --interval 1
python pipeline_refill.py --root "$S1_ROOT" --role models --kind chandra \
  --endpoint "$SERVICE_ROOT/replica-0/endpoint.ready" \
  --model-id datalab-to/chandra-ocr-2 --budget-seconds 2200 --interval 1
python pipeline_refill.py --root "$S1_ROOT" --role downstream \
  --budget-seconds 7000 --interval 1
```

The downstream lane invokes commit, publish --flush, then compact. This drains
small terminal units so staging/publication ownership cannot prevent rolling
admission. Those commands retain their existing transactions and semantics.
The flush can produce smaller shards; it changes no schema or identity rule.

Every invocation, status, stage argv, return code, wait and exit reason is emitted
as JSONL to stdout alongside the production stage records. Preserve the Slurm
logs. There is no additional scheduler state to reconstruct after a restart.

Exit 0 means terminal, no further work for this lane, or its bounded wall/pass
budget was reached; the explicit final `refill_exit.reason` distinguishes them.
Capacity exit 3 triggers a bounded wait/refill; a downstream capacity stall
without live owners returns 3 for operator review. Production accounting,
oversized-artifact and cleanup faults return 4, which refill propagates.
Other stage errors propagate unchanged. SIGTERM/SIGINT and deadline stop the
entire child process group, including extractors, before exiting; interrupted
claims/allowances are recovered under existing ownership rules on resubmission.
An external SIGKILL relies on Slurm process cleanup and durable state recovery.

`refill_status.models` reports total task backlog separately from independently
runnable document count and owned documents. `model_claims` identifies endpoint,
owner, model kind and claim timestamp. Task-result journals record endpoint,
owner, start/end, attempt, runtime and wait since task creation (unknown for
legacy tasks). These are operational journal fields, not dataset schema changes.
Do not describe GPU server load time or a PDF owned by another client as a
runnable independent backlog. The endpoint pool refreshes the selected materialized window while requests
run, so a slow PDF does not block free slots from using later units, including
units materialized after the pass began. Retired-unit counts stream to stdout;
advisory state remains bounded by the current window and draining requests. At most the configured
number of document Futures exist; completions are handled as they finish.
Direct refill uses `--chandra-concurrency` / `--granite-concurrency`; direct
`warc_pipeline.py models` uses `--concurrency`. Use one client lane per endpoint
to make this its endpoint cap; independent lanes must not target the same ready
file. No cross-process endpoint semaphore or new task authority is added.
Defaults remain 1 until controlled per-model GPU benchmarks justify a change.
Normal return drains the pool; interrupted allocations use existing dead-owner
claim recovery and durable final checks.

No lane submits successor jobs. Resubmit a bounded allocation set when its time
budget ends. Future commissioning automation may submit a finite reviewed set,
but unbounded resubmission is intentionally absent.

## CPU selection and lane identity

Free CPU slots search eligible materialized units before admitting future work.
A slow PDF does not prevent free slots from processing later-unit PDFs. Logical
membership, journals, model grouping and publication boundaries do not change.
Only `Admission.claim` authorizes execution; advisory selection can lose a race.

Lane preference resolves from an explicit API hint, then `S1_CPU_LANE_HINT`,
`SLURM_ARRAY_TASK_ID`, `SLURM_PROCID`, or zero. Use a nonnegative integer.
Separate arrays may set distinct `S1_CPU_LANE_HINT` values when their task
ordinals overlap. Hints rotate unit preference and give each physical stage a
deterministic document order/cursor. Every lane retains full fallback access;
hints are not exclusive partitions and need no configured lane count.

Advisory memory is bounded by the existing physical/open window and is retired
with each stage. Idle/capacity waits retain condition-variable backoff. A
compacted stage may retire normally only after fresh durable authority confirms
compaction; live ownership failures remain visible.
