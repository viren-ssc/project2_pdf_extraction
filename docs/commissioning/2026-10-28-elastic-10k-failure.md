# FINAL ELASTIC 10K COMMISSIONING FAILED

Run: elastic-10k-final-20261028T141348Z-telemetry-ready. User terminated the stalled experiment and explicitly requested release of every CPU and GPU resource. This is a failed commissioning experiment, not a successful or inconclusive throughput result.

## Shutdown and final observed result

All 26 still-allocated jobs were cancelled: 12 CPU lanes, four consumer/downstream support jobs, one controller, one retained-services reconciler, six Chandra GPU jobs and two Granite GPU jobs. Scheduler accounting confirms every targeted job CANCELLED. Scheduler queues for this user were empty on gpsc5, gpsc6, gpsc7 and gpsc8 after shutdown. Eight GPUs and 711 allocated CPUs across these jobs were released (480 lane + 76 support + 10 controller + 1 reconciler + 144 GPU-service CPUs). Five other CPU lanes had already retired before shutdown. No replacement controller or reconciler remains running. Cancellation was issued to controllers/reconciler first, then workers/services.

Last durable monitor snapshot before cancellation: 10,000 selected; 2,016 extraction successes; 2,015 canonical/model-terminal commits (20.15%); 1,826 strict-complete quality commits; 1,594 published PDFs; six recorded terminal input/extraction failures; 7,979 nonterminal documents. There were 421 canonical commits not yet published and 189 canonical results outside the strict-complete category. These are distinct measurements, not interchangeable completion counts. Final counts are the last observed snapshot, not a post-cancellation full integrity certification.

The controller remained fresh but admitted no new work, recorded no productive lanes, and had zero rolling five-minute canonical and publication throughput. Its final target and desired allocation were both zero, even though work_remaining=true, all four roots had CPU supply, eight GPUs were ready, and scheduler capacity remained available. Four lanes were locally memory-throttled, eight were draining and five had retired. The aggregate warning count of eight includes draining lanes; do not add it to those state counts. Heartbeats reported 14 in-flight claims across lane records, including retired records; the independent long-PDF census found 13 active claims, all over 30 minutes.

Raw shutdown evidence: shutdown-inventory.json, shutdown-actions.json, shutdown-verification.json. Pre-stop evidence: controller-state-at-stop.json and live-status-at-stop.json. Preserve partial output and interrupted claims as failed-run evidence; no claim that cancellation gracefully completed those PDFs. No protected source archives were modified by this shutdown, no production code was changed for this diagnosis, and no commit or push was made.

## Primary initiating cause: the learned capacity estimator produced zero CPU capacity

The decisive admission collapse occurred at 15:11:18 UTC (10:11:18 America/Winnipeg), about 49.9 minutes after CPU-GO. At that instant, nine healthy productive lanes still existed, 17 lanes were allocated, 1,834 canonical PDFs were already complete, and the controller reported reason=healthy. Admission nevertheless dropped to zero.

elastic_capacity.py:model_limit computes:

    floor(0.85 * min(ready_replicas * service_per_replica / arrivals_per_lane))

The frozen estimates were:

- Chandra: 6 replicas * 19.1666667 / 53.3103289 * 0.85 = 1.8336 lanes.
- Granite: 2 replicas * 54 / 92.8203640 * 0.85 = 0.9890 lanes.
- Taking the minimum and flooring gives ZERO.

This is directly confirmed by controller-state-at-stop.json: active_target=0, desired_allocated=0. A fractional estimate just below one therefore closed the entire fleet despite remaining work and functioning model services. The later CPU_productivity_unproven message did not initiate this collapse; it obscured the earlier estimator failure after productive work disappeared.

## Why the estimator became misleading and could not recover

1. The demand estimator divides aggregate inferred model arrivals by the previous count of ACTIVE admission lanes. ACTIVE measures permission to start new PDFs, not the CPU lanes that produced delayed model tasks or the lanes with existing in-flight PDFs. Paused, throttled and draining lanes can continue producing model work. Aggregate finals also arrive after CPU work. Dividing delayed fleet output by a shrinking admission count inflates apparent demand per lane. This denominator/time attribution mismatch is confirmed in update_rates; the exact contribution of every PDF to the EWMA is not instrumented.
2. Arrivals are inferred from finals_per_min plus queue change, rather than directly attributed newly created tasks per producer lane. The runtime reuses a slow reconciliation snapshot across fast controller ticks, so rates and queue changes have different sampling horizons. This is an additional estimator-quality limitation; the evidence proves the zero result, not a numerical decomposition of this bias.
3. Demand updates require a positive ACTIVE lane count and positive arrivals. Once admission becomes zero, arrival_lane stops updating. Service capacity updates require every ready replica busy and queue at least the replica count in consecutive observations. Underfeeding empties queues, preventing capacity recalibration. Both kinds retained only about 180 seconds of accumulated qualifying service observations while the older demand estimates remained frozen.
4. There is no nonzero, safety-conditional recovery probe after an estimator-induced zero target. The nominal bootstrap cap of one is only an upper bound: min(zero_model_target, 1) remains zero. Raising resource ceilings or adding GPUs indiscriminately would not repair the estimator or this missing recovery path.

## Controller feedback and drain behavior amplified the collapse

The desired allocation is derived from the already reduced admission target. With target=0, allocation_target also becomes zero. After deficit dwell the slow loop drains lanes in batches, rather than preserving a small healthy probe population. First drains occurred at 15:12:38 UTC (P0-L12 and P2-L6), followed at 15:15:38, 15:18:38, 15:21:38 and 15:24:38. Thirteen scale-down events occurred; five lanes fully retired before manual shutdown. DRAINING is excluded from future admission eligibility and is not automatically reversed for an otherwise healthy generation.

The five-minute productivity signal then aged out. Effective supply and healthy productive supply reached zero. The policy both reports insufficient_productivity and caps target based on current admission, but has no mechanism to rebuild evidence with the model target stuck at zero. Its final healthy_capacity_deficit=0 and provisioning_deficit=0 were consequences of target=0, not proof the workload had sufficient capacity. The final cpu_scale_decision=capacity_sufficient is misleading in a run with 7,979 unfinished PDFs.

Blocker reporting is also incomplete: the gates list does not explicitly expose model_limit rounding to zero, estimator age, or the reason desired allocation became zero. Earlier status updates accurately reported displayed gates, but those labels did not reveal the initiating cause. CPU_productivity_unproven was a downstream symptom; the initial reason=healthy during zero admission is a separate observability defect.

## Sustained lane memory warnings reduced useful CPU supply

Eight lanes entered prolonged warning states, with recorded warning residence roughly 69–93 minutes by their last heartbeat. Several remained around 79–94 GB and could not satisfy the <=78 GB recovery threshold continuously for five seconds. This correctly prevented their admission under unchanged 85/78/109/132 GB safety rules. One zero-inflight lane still held about 84.7 GB; another warning lane was around 80.4 GB. Warning hysteresis can therefore remain active after current charge falls below 85 GB.

Warnings were lane-local: no systemic_memory_throttle event occurred in this run, and no lane heartbeat recorded a hard stop. There were zero startup failures. Sixty-one transitions into isolated TELEMETRY_STALE occurred and recovered; persistent broad telemetry loss was not the terminal cause. Thus the previous global warning/startup veto bugs do not explain this final stall.

The source of retained charged memory is unresolved. Whole-job cgroup current includes more than process heap; the stored telemetry does not break it into anonymous memory, file cache or kernel components. A leak, retained worker state, expensive PDFs and cache retention must not be presented as proven alternatives. Future diagnosis needs memory.stat and process PSS snapshots around warning/recovery. The policy also lacks a demonstrated recovery/replacement strategy for a permanently warning lane while preserving healthy bounded supply. It eventually retained 12 allocations with zero effective supply.

## Long-running CPU work and coarse productivity measurements

The final independent claim census contained 13 claims older than 30 minutes (12 CPU-processing, one model-running). CPU claim ages were approximately 70–92 minutes; PDFs ranged from 123 to 1,753 pages, including 1,717-, 1,745- and 1,753-page files. One model-running claim was about 47 minutes old. A claim's age alone does not prove a hung worker or live HTTP request. No task-killing timeout was introduced.

A five-minute completion-based productivity window cannot distinguish a legitimate long PDF from a stuck pipeline or blocked resource. Long tails prevented unit sealing/publication and kept some draining allocations alive. At stop, there were 16 open units, 50 sealed units and 421 canonical-but-unpublished PDFs; oldest staged unpublished age was about 92 minutes. Publication therefore also failed to finish, even after extraction admission stopped. The monitor does not establish the exact blocking prerequisite for each unpublished document; this is an unfinished publication tail, not proof of output corruption.

## Secondary interruptions and six document failures

There were 63 consumer_health_throttle events, 26 model_backlog_throttle events, five telemetry samples labeled control_plane_health_unproven (about 25 seconds), and one infrastructure_query_failure: OSError(116, 'Stale file handle'). Event counts and sample counts differ because observation and event collection have different cadence. Consumer liveness requires fresh ownership-matched role heartbeats, so these are actual reported gate interruptions, but the retained evidence does not identify each individual missed role/heartbeat cause. Model backlog pressure was transient; both queues were empty at the final stall. Storage had about 39.5 TB free and 1.49 million free inodes; scheduler CPU capacity, storage and inode limits were not the binding terminal constraint.

Six recorded terminal document failures comprised:

- Two invalid inspection page schema errors.
- One malformed PDF error: FzErrorFormat code=7, object is not a stream.
- Two decoded-image size-limit errors (>20,971,520 bytes).
- One StandardPdfPipeline RuntimeError (underlying cause not specified in the durable terminal journal).

Exact document IDs, roots, messages and durations are in failure-diagnostic-evidence.json. These failures reduce yield but do not account for 7,979 unfinished documents or fleet-wide zero admission. Slurm stderr also contains OCR orientation/low-character/resolution warnings; those messages are not equivalent to terminal PDF failures.

## GPU elasticity and commissioning requirements were not demonstrated

All six Chandra and two Granite services remained ready until requested shutdown; no GPU scale-up occurred. CPU underfeeding and then zero admission removed the sustained queue/utilization evidence required to add GPUs. This does not prove that more GPUs were unavailable or necessary. Ready service count is not proof of throughput. Endpoint client concurrency eight is an aggregate ceiling, not a guaranteed utilized count; the final queues were empty and transport activity near zero. No evidence establishes client-budget exhaustion as the initiating cause.

The experiment reached at most 17 allocated CPU lanes and 11 simultaneously admitting lanes. Neither the 104-CPU-lane ceiling nor 48-GPU ceiling was approached. There is no valid full-10K throughput result or trustworthy 7.5-million-PDF extrapolation. The 639 full and 146 focused checks passed before launch, but did not establish closed-loop liveness across learned-rate collapse, zero admission, memory warnings, long PDF tails and irreversible drains. This is a validation gap in the combined controller, not evidence that a passing test gate guaranteed commissioning success.

## Integrity limits and recommended next work

Twenty-four sampled integrity audits made 2,596 document checks (not necessarily unique documents), with zero premature commits and no reported sample issues. There was no observed integrity-triggered stop. Full-population output, claim cleanup, archive/provenance and publication validation was not completed after manual cancellation; this report does not certify corruption-free output or zero orphan claims.

Before another expensive run: replay the recorded rate/queue/admission timeline; fix demand attribution and observation horizons; expose estimator values/age and zero-target cause; preserve bounded safety-conditional recovery supply; prevent an estimator rounding boundary from permanently starving unfinished work; distinguish completion silence from long-PDF progress; make drain/replacement behavior recoverable; measure retained cgroup memory; identify per-unit publication blockers; and add combined controller liveness tests covering these exact conditions. Diagnose the six input/extraction failures separately. None of these changes or a new run has been authorized/executed by this shutdown/report task.
