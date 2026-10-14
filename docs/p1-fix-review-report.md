# P1 fix review: accounting, model distribution and bounded refill

**Recommendation: READY FOR FRESH 10K, pending the fix approval required by the
request. No fresh 10k has started. Attempt 3 has not been resumed.**

Reviewed baseline: `e40b4c7777cfb5a949592393e3eead4b48e44ad4` on
`fix/admission-lock-contention`; initially clean. Q3B `7cf01e8`, Q3C `dd9002c`,
Q3D `f0f98ff`, admission `70a7cb1` and the POSIX lock correction are ancestors.
Work is uncommitted on `fix/resource-accounting-model-distribution`.
No commit, push, merge, model prompt/validation change or safety-limit increase.

Evidence root:
`/gpfs/fs7/ssc/ssc_dsai/.cache/project2-p1-validation-20261014T1925Z`.
Machine-readable aggregate: `review-validation-summary.json` there. Historical
attempt root remains the original read-only evidence, not this validation root.

## A. Resource accounting

Three distinct accounting gaps were measured and fixed. They are not a generic
reservation-size multiplier:

1. **Granite final rename reserved no capacity.** Production writes three
   outputs into `.page_NNN_photograph_NN.attempt`, then renames that directory.
   GPFS can expand the existing parent during rename even though entry count
   and logical bytes do not change. Pre-fix, the actual pattern failed at task
   56: charts-tree allocation rose from **7,559,168 to 7,566,848 bytes**, a
   **7,680-byte delta**, with **229 entries and 387,600 logical bytes unchanged**.
   The parent itself changed from **512 to 8,192 allocated bytes**. A zero-byte
   deletion/mutation allowance was incorrect for this operation.
2. **Stream settlement preceded GPFS allocation.** A production `ChargedFile`
   wrote a 4,096-byte segment, then settled with zero allocated file bytes.
   `fsync()` subsequently allocated **131,072 bytes**. A unit mutation spanning
   that fsync reproduced `allocation_allowance_exceeded`: staging grew from
   **512 to 131,584 allocated bytes**. Streaming callbacks now register dirty
   descriptors, fsync them once per outer artifact/row group, and only then
   reconcile. A failed flush retains capacity and raises the resource pause
   `durability_incomplete`; it cannot become a swallowed model-quality retry.
3. **New SQLite DB plus rollback journal needed two entries.** During the real
   initializer commit, physical staging had **4 entries** (two directories,
   DB and journal) against **3 charged entries**. Initializer reservation now
   includes both files. Existing-DB transactions retain their one journal
   entry allowance. Q3C index architecture did not change.

The audit additionally identified the pool boundary: creating `segments` can
allocate metadata in its **processing** unit parent while the new directory
belongs to **staging**. Missing directories and existing-parent metadata now
charge their actual pools. Each affected existing parent gets one unchanged
allocation quantum. The [operation audit](p1-accounting-distribution-audit.md)
lists production callers, formulas, files, directories, temporary companions,
rounding, physical census, release, materialization and cleanup ownership.

The protocol remains: scope ownership → brief global reservation/persistence →
release global ownership → I/O/durability → scope-only census → atomic settle.
Dirty descriptor duplicates allow nested encoders to close their own handles;
row-group callbacks batch to one durability boundary. Recovery takes the dead
writer's scope lock, fsyncs that scope, then trusts GPFS allocated-byte counts.
No global active-tree scan, age-based ownership theft, skipped reconciliation,
or ignored allowance violation was introduced. Detailed future violations now
include operation path, upper allowance and measured usage.

### All five attempt-3 reports

These are collector observation times on October 14, **Winnipeg/CDT**; exact UTC
records and full provenance are in `five-historical-allowance-failures.json`.

| Observation | Unit / document | Reported stage | Retained outcome |
|---|---|---|---|
| 10:23:09 | g0001-u00001; document unreported | commit, job 6352828 | unit later progressed; still nonterminal in retained state |
| 10:28:38 | g0001-u00001; document unreported | Chandra, job 6352838_1 | same unit later progressed; exact failed operation not recorded |
| 10:28:38 | g0001-u00000; 00bf732454707… | Granite, job 6352839_0 | document later complete; scratch removed |
| 10:30:53 | g0003-u00001; document unreported | commit, job 6352851 | unit subsequently has authoritative compact control state |
| 10:34:00 | g0001-u00001; 01214efb717d… | Granite, job 6352858_0 | still running/extracted in retained journal; scratch retained |

Exact document identities:

- `00bf73245470735d56a7d1eefe4a85d771157ae80000649188cc12a8d04c673a`
- `01214efb717dcff83278005f0eca8adae3147d9562cc8c442500b338054fd62d`

The original reports preserve post-census usage, not the pre-operation
allowance, before census, operation name, added filenames or write outcome.
The retained instrumentation source contains a debug hook, but no emitted
`COMMISSION_ALLOWANCE_PAUSE` event exists. Those missing fields are explicitly
null in the export. They cannot be reconstructed honestly. The last Granite
example retains page_011_photograph_01 final files but no final task row;
11 earlier Granite tasks have successful final rows. Directory rename growth
is consistent with that evidence and independently reproduces; it is **not
claimed as a proven attribution for each historical report**. Unit pool and
stream timing gaps likewise reproduce independently. Historical scope totals
are fully tabulated in the audit.

### GPFS before/after and cross-host safety

Pre-fix reproductions:

- `project2-p1-rename-pattern-fdy_wams`: actual Granite three-file pattern, fail
  at rename 56. Initial shorter one-file probes did not reproduce; retained.
- `project2-p1-deferred-repro-hg4ifexk`: actual `ChargedFile`/unit mutation,
  fsync-delayed segment allocation failure.

Both reproducers were rerun against the frozen baseline source snapshot in
`baseline-source/` without changing the working checkout. Logs:
`baseline-rename-reproduction.log`, `baseline-deferred-reproduction.log` and
`fixed-deferred-reproduction.log` (the fixed stream no longer pauses).

Final two-host job **6353044;gpsc5**, **COMPLETED 0:0**:

- A: `ib12be-036.science.gc.ca`; B: `ib12be-037.science.gc.ca`.
- At approximately **2:52:44–2:52:50 p.m. CDT**, both writers entered independent
  scopes concurrently. Status on B returned in **0.002285 s** while A was
  still inside its artifact operation.
- **70 Granite renames succeeded**, including task 56's exact parent growth
  **512 → 8,192 bytes**. No allowance exception.
- A 4 KiB segment was charged **131,584 staging bytes** after write/settlement,
  matching the physical file plus directory, before later explicit durable().
- Global wait maximum **0.003517 s**; scope census maximum **0.004781 s**;
  artifact operation maximum **0.161866 s** in this small fixture.
- Peak persisted charged capacity: **291 entries / 42,716,048 bytes**.
  Post-operation physical sampled peaks: **290 entries / 9,425,920 bytes**.
  Every persisted reservation was checked against its then-current envelope.
- A later deliberately tight test phase lowered the byte cap to **29,495,808**.
  The killed writer retained **29,494,784 charged bytes**; B could not spend
  that headroom either before or after SIGKILL. Scope recovery reclaimed it,
  after which B wrote successfully. Final physical/charged allocation:
  **4,337,152 / 12,725,248 bytes**, below that reduced cap. Earlier overall
  peaks belong to the preceding larger-envelope phase.
- Owner-dead event: 2:52:49.839520; B recovery/completion: 2:52:50.015439 CDT
  (**0.176 s**, including coordination and successful competing write).

Physical peaks are samples after artifact operations, not claims of continuous
filesystem peak measurement; persisted conservative reservations cover the
transient writes. Raw events, per-process maxima and Slurm logs are retained
under `cross-host-final/`. Earlier successful job 6352943 is also preserved.

## B. Model distribution

Previously an endpoint held a whole unit/model-kind lease for the entire pass,
then a local pool claimed documents. Other endpoints of the same kind could not
share that unit, even with independent PDFs pending. Tasks inside a PDF remain
serial, and the document claim excludes CPU/model/commit overlap on that PDF.

Now the endpoint directly obtains an existing **document claim**, processes its
serial tasks, durably appends results, then releases the claim. Other endpoints
can process other PDFs from the same unit. The unit remains the bookkeeping
boundary. Chandra and Granite can share a unit but still serialize on the same
PDF. Distributed refill uses one PDF per endpoint; explicit higher concurrency
remains supported for single-endpoint deployments.

Current durable results are read before selecting more work and re-read **after
claim acquisition**. A stale client cannot re-finalize a peer's completed task.
Existing task key, attempt, retry_base, partial-output validation and commit
requirements are preserved. Append I/O is serialized through the unit artifact
scope. Liveness remains the existing host/PID/Slurm ownership check; no arbitrary
lease timeout or stealing was added. Advisory live-claim checks avoid repeated
contention and perform liveness queries outside global admission ownership.

Controlled test: six Chandra clients and two Granite clients share one uneven
unit. A/X stay slow; other documents finish; later G/Z are claimed while A/X
remain owned. An initial activation barrier keeps tiny synthetic tasks active
until all clients can start. This removes OS thread-start order as a false
failure; it changes no production scheduling. Exactly six distinct Chandra
endpoints and two Granite endpoints receive the initial independent PDFs.
Zero duplicate final rows. Separate tests cover stale snapshots, retry ownership,
live-owner exclusion and SIGKILL recovery. Endpoint reclaim plus successful
completion measured **0.035654 s** locally, with no lease-age wait.

`fake-distribution-final-metrics.json` records every endpoint's tasks, PDFs,
busy fraction, claim wait/duration, throughput and every idle interval with
unclaimed independent backlog. In its **1.045 s** deliberately tiny window:

| Metric | Chandra | Granite |
|---|---:|---:|
| Endpoints | 6 | 2 |
| Tasks | 12 | 6 |
| Task throughput / s | 11.484 | 5.742 |
| Initial pool activation | 0.634 s | 0.212 s |
| Startup idle with independent backlog, aggregate endpoint-seconds | 2.262 | 0.240 |
| After activation idle with independent backlog, aggregate endpoint-seconds | 0.731 | 0.219 |

These are fake-runner/scheduling intervals, **not measured GPU inference
utilization or steady-state corpus throughput**. Short control/claim/refill gaps
are visible rather than hidden. Later idle time when only owned A/X remain is
legitimate and excluded from the independent-backlog metric. The full 10k run
must establish continuous steady-state utilization; no zero-idle claim is made.

### Actual A100 validation

Job **10381699;gpsc7**, two A100 allocations on `ib14gpu-002`, both
**COMPLETED 0:0**, runtime **2:01 / 2:25**. Distinct ports **27010 / 26990** and
separate readiness paths retained endpoint isolation. Both endpoints claimed
independent PDFs in the same unit **0.084 s apart**, then performed overlapping
real Chandra inference with unchanged prompts, routing decisions, model and
validation. Both tasks succeeded on attempt 1; **two unique final task rows,
zero duplicates**. Task wall times **52.418 / 76.366 s** include client startup,
preprocessing, inference and durable output, not inference alone.

Real input SHAs:

- `01214efb717dcff83278005f0eca8adae3147d9562cc8c442500b338054fd62d`
- `004ed0e3c8af755bc2afc81ae86b59dca752920c42ab1db4532eddd22b07014f`

The harness copied retained PDF/image inputs into `model-work/`, verified exact
PDF SHA, and changed only input/output paths in task copies. Original WARC
provenance and task definitions are retained in `model-input-provenance.json`.
This is a small independent validation, not a resumed commissioning workload.

Initial GPU job 10381109 was canceled after its eight-minute readiness harness
expired during cold GPFS import/compilation. Logs remain intact. One bounded
retry reused completed compilation caches, allowed startup within the same
15-minute allocation ceiling, and succeeded. No eight-GPU synthetic allocation
was used. All validation GPU allocations are released.

## C. Supported orchestration

Previously the operator had to notice completed client/commit passes and submit
another pass. New `pipeline_refill.py`, the Slurm wrapper and
[execution documentation](bounded-pipeline-refill.md) provide bounded CPU,
model-per-endpoint and downstream lanes using existing CLI/state exclusively.

- CPU invokes rolling admission/extraction; model lanes reconnect to resident
  servers and refill new independent work; downstream runs commit, publish
  --flush and compact. No new scheduler DB, job-submission loop or permanent
  daemon. Small flushed terminal units may produce smaller shards.
- Each invocation has a wall-time margin and maximum pass count. Every status,
  invocation, argv, return code, wait and exit reason is logged to stdout/Slurm.
- Capacity exit 3 causes bounded waits; a stalled downstream capacity condition
  without owners returns 3 for review. Accounting/durability/oversize/cleanup
  faults return 4; real stage and compaction failures propagate.
- TERM/INT or budget expiry stops the stage process group, including extractors.
  SIGKILL/preemption relies on Slurm cleanup and durable claims/allowances.
  Resubmitting the same bounded lane set resumes existing production state.
- Empty/terminal/unclaimable backlog exits cleanly; live upstream or owned work
  can trigger bounded waits. Status separates total tasks, independently
  runnable PDFs, owned PDFs and endpoint claims. It does not load a corpus-wide
  publication-membership set or perform a physical active-tree census.
- Resident GPU service launchers keep their model settings, unique port and
  readiness ownership checks. The new client lanes do not reload models or
  terminate externally owned servers. Missing/lost endpoints fail via existing
  endpoint verification rather than silently reaching another model.

## D. Regressions and scope

Baseline **317 tests passed**. Final full suite **339 tests passed**, with
**22 added tests**: 7 accounting, 4 distribution and 11 refill. The final full
suite passed in **131.056 s**; its raw log is `full-tests.log` in the evidence root.

| Explicit group | Tests |
|---|---:|
| Q3B admission + rolling ownership/cleanup/freeze-resume | 41 |
| Q3C exact indexes, bounded/streaming publication and recovery | 22 |
| Q3D compaction + lazy generation materialization | 53 |
| work-admission-3 accounting, overlap, abandonment, census/schema | 13 |
| POSIX acquisition/deadlock correction | 3 |
| New model distribution | 4 |
| New bounded orchestration | 11 |

Groups are named module totals, not an additive partition of all 339 tests.
Existing quality/assembly/coverage regressions are included in the full suite.
The independent two-host and real A100 validations supplement unit tests.
All **13 accounting tests also passed on actual GPFS** in **6.257 s**, job
**6353045;gpsc5**, host `ib12be-005.science.gc.ca` (COMPLETED 0:0).

The existing Q3C and Q3D two-host harnesses additionally passed together in job
**6353047;gpsc5** on `ib12be-036` / `ib12be-037` (COMPLETED 0:0). Q3C verifies
single-publisher ownership, committed index visibility, killed-owner takeover,
rollback of uncommitted records, exactly one published shard, SQLite integrity
and retained image references. Q3D verifies compactor and control-DB ownership,
SIGKILL rollback recovery, unchanged final bytes, two sparse exceptions, removed
legacy directories and SQLite integrity. Raw signals and logs are retained in
`q3c-cross-host/`, `q3d-cross-host/` and the aggregate summary.

`git diff --check` passed; all **13 modified/new Python files compiled** and
both modified/new shell scripts passed `bash -n`. New files also passed a
trailing-whitespace check. Change size: **19 files, +1901/-121 lines**, including the
audit, review report, operational documentation, regression tests and validation
harnesses. Exact per-file additions/deletions are in `changed_files` in the JSON
summary; production changes are resource accounting/admission, model runner,
CLI exit handling, lazy-plan rename, one SQLite reservation call, and bounded
refill. No files are staged or committed.

Production safety defaults are **identical ASTs** to baseline, including:
100 active PDFs; 200 open units; 200,000 temporary entries; 100,000,000,000
allocated temporary bytes; 50,000 staging entries; 20,000,000,000 staging bytes;
1,000 uncompacted units. Allocation quantum and per-artifact ceiling are unchanged.
Two tight synthetic test envelopes include the newly explicit parent quantum;
that is not a production-limit change.

CanonicalDocument, training_text, table/form extraction, OCR routing, Chandra
and Granite models/prompts/quality validation, coverage, PDF/image identity,
deduplication, output schemas and compaction semantics are untouched. Attempt-3
quality failures and the Docling/wall-time cases remain evidence for the later
quality sprint. New journal fields are operational telemetry only.

## E. Fresh commissioning decision and next gate

**READY FOR FRESH 10K after fix review/approval.** This is permission to test the
fixes at commissioning scale once approved, not a claim of 10k completion,
steady-state throughput, full production readiness or readiness for 100k.

The historical operation-level evidence gap is explicit above; no invented
before/after measurements were substituted. All measured escape mechanisms
have direct regressions, and the corrected production I/O pattern passed GPFS,
concurrency, crash and real-endpoint checks. Performance implications of the
additional durability boundaries and one-document endpoint policy need the
fresh run's measurements. Any unexplained allowance violation or sustained
idle-with-independent-backlog interval remains a stop/investigate condition.

After approval only: create an entirely fresh attempt-4 root, rebuild the same
deterministic workload, and compare the selected SHA set against attempt 3
before submitting CPU/model work. Preserved definition remains exactly:
10,278 selected occurrences − 264 same-generation repeats − 14 earlier-owned
identities = 10,000 unique extractions; 314 logical units; 987 ZIP-backed selected
occurrences. The retained selected-ID file has 10,000 unique lines. Sorted SHA
set fingerprint (newline-terminated SHA strings):

`70b030b4485d63633d1ae40883e4d980d40ed91afb5370f6fb82bebcc835e6a3`

Preserve the 108-worker CPU shape, six Chandra/two Granite A100s and every safety
cap. Verify identities before launch; stop on any mismatch. Keep the requested
startup/10/25/50/75/90/100% checkpoints and monitor through terminal completion,
publication flush, compaction and final integrity checks. No completed-10k or
8M-corpus projection has been fabricated from these small validations.
