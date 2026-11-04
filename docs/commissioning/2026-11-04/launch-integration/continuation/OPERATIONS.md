# Executable continuation and GPU procedures

This package is a separate validated adapter. It references its own byte-identical copy of accepted source `r31-estale-final-931411607d70aa7e` (114 frozen files). No acceptance files or production sources were edited. It never runs the obsolete supervisor, preparation script, observer or finalizer.

The controller must keep its original directory, run ID, deployment, services registry and root bindings. `operator-config.json` pins those original paths, the accepted source copy, original cohort/provenance hashes and the four-publication baseline. Session reports go to this package's separate `operator-session` directory. Do not change controller paths, rewrite original source_manifest, regenerate plans, clear historical STOP/final-result, reset counters, or adopt the unrelated expired warm-fleet registry.

## Read-only inspection and output validation

```bash
W=/home/vib000/canai_projects
E="$W/outputs/continuation-implementation-20261104"
PY=/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python
"$PY" -B "$E/continuation.py" inspect --config "$E/operator-config.json" > "$E/inspection-next.json"
"$PY" -B "$E/continuation.py" gpu-health --config "$E/operator-config.json" > "$E/health-next.json"
```

A nonready GPU health check exits 2. Discovery checks the accepted registry, exact job/user/name/node/restart/generation records and freshness, then HTTP `/v1/models`, pinned model revisions and distinct replicas 0..5/0..1. Client budget must equal the approved `aggregate_endpoint_concurrency: 8` per endpoint shared across roots; it is not a total fleet request limit. No registry refresh or scheduler mutation occurs in `gpu-health`.

`inspect` is advisory if producers are running. Its private copy of the accepted compact query resolver uses SQLite mode=ro/query_only and refuses rollback/WAL recovery journals. It does not monkeypatch the live controller's state resolver. Run final audits against consistent stopped state. Inspection does not acquire deployment ownership, take claims or write original state.

For an authoritative stopped export into isolated reports:

```bash
"$PY" -B "$E/continuation.py" export --config "$E/operator-config.json"
"$PY" -B "$W/outputs/commissioning-readiness-20261104/audit_outputs.py" \
  --run "$E/operator-session" \
  --mapping "$W/outputs/source-rediscovery-20261026/authoritative-source-mapping.json.gz" \
  > "$E/operator-session/durable-audit.json"
"$PY" -B "$W/outputs/commissioning-readiness-20261104/analyze.py" \
  --workspace "$W" --run "$E/operator-session" \
  > "$E/operator-session/read-only-analysis.json"
```

Export writes only the configured separate session directory. It supplies current-accounting.json from accepted sparse/legacy/retry authority, original membership, correct accepted source pointers, current publication summary and output snapshot. It intentionally does not invent attempted counts, model timings, memory samples or sustained throughput. The existing analyzer explicitly reports missing measurements. Original controller telemetry.jsonl, capacity-decisions.jsonl, reconciliation.json and resource-history.jsonl remain the live accepted metrics; do not present the historical November 3 report as the resumed result. Keep continuation-active elapsed time separate from the old launch timestamp and stopped wall-clock gap. The accepted canonical semantic/content validator remains required in addition to the structural durable auditor.

## Restore GPUs only when the authorized work is ready

The original deployment registry still requests 6 Chandra + 2 Granite; all eight old allocations are positively terminal in current scheduler evidence. The separate warm-fleet manager's 12-hour expiry remains untouched. Its manager holds the same deployment lease an elastic controller needs, so restarting that independent manager is the wrong restoration path for continuation.

When later authorized, use the original deployment's accepted reconciler through the adapter:

```bash
"$PY" -B "$E/continuation.py" gpu-start --config "$E/operator-config.json" \
  --execute --warm-seconds 3600
```

This command was NOT executed against real resources in this task. It takes the original supervisor lock and accepted deployment lease, requires positively terminal old CPU/support/long jobs and certain ownership, and calls accepted `model_services.reconcile_once`. It warms for at most 3,600 seconds with 30-second reconciliation and releases ownership when ready or at the deadline. Exit 2 means not ready; rerun safely after examining diagnostics. Pending or unknown submissions are retained, never blindly replaced. A lost sbatch acknowledgement remains quarantined until the accepted exact-name scheduler recovery finds one allocation. Missing accounting is uncertainty, not proof a job died.

Each service retains approved Slurm settings: gpsc7/gpu_a100, ssc_dsai__gpu_a100, 1 GPU, 8 CPUs, 64G, 18h, requeue, TERM@120. Eight services therefore request eight GPUs, 64 CPUs and 512G aggregate Slurm memory. Models remain Chandra `datalab-to/chandra-ocr-2` revision `af93b47dba1b47b6640c86ccf487ed2260ab9a09` and Granite `ibm-granite/granite-vision-4.1-4b` revision `37d591f06319e8f1638b5adcf58bdf50e0f84f7a`. Wrappers retain bf16, GPU memory utilization .85, max sequences default 16; Chandra context 18,000. Pinned caches and interpreters are present/readable (gpu-local-dependencies.json). These checks do not load weights, prove GPU VRAM fit anew, reserve scheduler capacity or exercise live inference. The accepted wrappers perform their normal model/cache contract checks at actual allocation startup.

A warm-only adapter exits without cancelling those owned services. Once the controller starts, its guarded supervision thread continues accepted reconciliation every 30 seconds under the controller's deployment ownership. Do not run another manager concurrently. CPU/GPU scaling settings remain the unchanged original scaling-policy.json. A later restart preserves a policy-approved durable desired fleet above 6+2 when registry and controller agree; it does not reset it to baseline. A half-persisted registry/controller disagreement stays blocked for authoritative reconciliation.

## Release gates before controller execution

`release-gates.json` deliberately remains false. Provide hash-bound reviewed certificates for exactly these retained IDs:

| Pages | Document SHA256 |
|---|---|
| 1717 | 09ad333650185a5b367e4730ae9b085cd1abe23e5074eea5f84e693e494b44af |
| 1745 | 0d56fc8d5535d6da16f7c856991761de9438add53f3cdd5796e9bdbca030bd96 |
| 1753 | 031c9aa6bae7803e5c9fa8242e83ee5089d08ba84491a0674ca00f76b9539ad7 |

The recovery owner supplies the actual gate review; this adapter does not run long PDFs or declare their safety from a submitted job. Retain/review the existing 1717 success rather than relaunching it. Each reviewed certificate has `passed: true`, `pages`, `document_id`, `source_inventory_sha256` equal to the approved freeze, and references the owner's actual extraction, terminal/publication, memory/cleanup and source-compatibility evidence. The certificate is an explicit operator review artifact, not a replacement for that evidence. `release-gates.json` binds each certificate path and SHA256:

```json
{
  "source_inventory_sha256": "931411607d70aa7e4acaa2a67ad1efc97be2c2ee503bb06590d3d019e2020d61",
  "long_recovery_passed": true,
  "long_evidence": {
    "1717": {"path": "/absolute/reviewed-1717-clearance.json", "sha256": "..."},
    "1745": {"path": "/absolute/reviewed-1745-clearance.json", "sha256": "..."},
    "1753": {"path": "/absolute/reviewed-1753-clearance.json", "sha256": "..."}
  },
  "historical_exhausted_dispositions": {}
}
```

There is also an existing three-allocation cap for `002576bf19c0e7a3685019513239f470a503fe8eae4babf20728572809851a24` (the first launcher-failed routed document). Historical state has attempt/generation 3 and no v2 extraction-attempt accounting. The adapter refuses to erase or relabel that history or automatically grant a fourth allocation. If the accepted decision is to retain exhaustion, add an `historical_exhausted_dispositions[document_id]` entry with `action: "retain_exhausted"` and hash-bound `evidence: {path, sha256}`. That evidence must contain the same document_id, action and accepted source_inventory_sha256. This permits the accepted runtime's existing exhausted disposition, not another processing attempt; it must be reported as infrastructure exhaustion and cannot count as strict completion. An authorized retry instead needs an existing accepted recovery path that preserves the historical budget, or an explicit source change with integration/regression testing and renewed acceptance. Do not invent a retry unit or change attempt_accounting_version here.

## Launch entrypoint — not executed

All source hashes and accepted test totals are verified before any operational mutation. The adapter acquires the original supervisor lock and wraps the accepted deployment lease without bypassing it. Under that lease it rechecks root bindings and scheduler terminality, preserves existing output hashes/identities, checks unchanged startup storage floors, writes a durable attempt intent, preserves historical DRAIN contents, and removes only the operational DRAIN marker. Historical STOP and final-result.json remain intact. Under all original commit fences it clears the stopped marker while observed_at remains zero; only the accepted controller can subsequently open admissions through fresh policy/ownership state.

The accepted runtime then runs with the original controller directory/roots/policy and the new immutable source path. It preserves lane/support/long generations, plans, compact authority, failed attempts, claims, assets and publication state. Claim replacement and retry selection remain production APIs, not adapter rewrites. A failed or ambiguous scheduler query blocks startup. The launcher refuses a still-live original job even when its heartbeat is stale.

The executable `supervisor.py` is the new entrypoint. It can be run under the accepted shell wrapper and historical supervisor allocation settings after explicit launch authorization:

```bash
# DO NOT RUN until release gates, GPU readiness, exhaustion disposition and authorization are complete.
# The following submits a real commissioning controller.
sbatch --parsable --clusters=gpsc5 --partition=standard --account=ssc_dsai --qos=low \
  --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=16G --time=48:00:00 --no-requeue \
  --signal=B:TERM@600 --job-name=continuation-80c5599ce1e8 \
  --comment=image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu24.04 \
  --output="$E/continuation-%j.out" --error="$E/continuation-%j.err" \
  --export="ALL,SUPERVISOR_RUN_DIRECTORY=$E" \
  "$E/accepted-source/slurm/s1/run_commissioning_supervisor.sh"
```

This runs the separate adapter, not the obsolete stopped supervisor. It must be launched from a normal supervisor environment, not inside a document worker. The 47-hour controller budget and all original policy limits are retained. Keep the controller's 48-hour allocation and model-service walltime distinct. Record the actual sbatch acknowledgement; a second accidental supervisor cannot obtain the same locks/lease or start another controller. Do not delete stable lock files.

## Stop, quiesce, restart

Request a stop only in the separate session:

```bash
"$PY" -B "$E/continuation.py" request-stop --config "$E/operator-config.json"
```

The supervising thread signals the accepted controller. Accepted fenced shutdown persists observed_at=0/stopped state and drains admissions; the adapter restores DRAIN and records the isolated session result. It does not blindly kill workers or cancel unrelated resources. Completion is not inferred from submitted jobs; use the exported authority/durable audit and request stop when the commissioning decision is established. Normal budget expiry also stops the controller. If monitoring or reconciliation fails, the controller is signalled and the fault is retained.

After the controller releases its lease, positively quiesce any remaining deployment CPU/support/long jobs using the explicit cleanup command (a later operational action):

```bash
"$PY" -B "$E/continuation.py" stop-jobs --config "$E/operator-config.json" --execute
```

It reacquires both ownership locks, persists the accepted fenced stop barrier before cancellation, validates the whole live-job census against registered exact IDs/names/users, requeries each identity immediately before cancellation, and checks independent terminal accounting afterwards. Nonzero cancellation, unknown ownership, delayed cancellation or unavailable accounting stays BLOCKED with stopped state preserved; rerun after resolving the evidence. GPUs are retained, never matched by this CPU cleanup. No claims, retries or historical journals are cleared. Durable stopped persistence failure aborts before cancellation.

For a new attempt use a new session directory in operator-config.json; retain `initial_output_baseline` and all previous reports. The old session STOP must remain historical evidence. Confirm terminal old jobs and valid gates, then restart the same controller binding through the same adapter. Previously completed output bytes and commit epochs must remain unchanged. Abrupt startup death leaves admissions closed; lease/terminal-job checks run again. Uncertain submissions/ownership are quarantined instead of reset.

No 100K command is included. The existing commissioning release criteria still require complete 10K accounting, strict/quality separation, semantic/output integrity, recovery proof and sustained end-to-end publication with both model queues measured.
