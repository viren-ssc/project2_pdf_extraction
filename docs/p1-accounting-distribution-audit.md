# P1 accounting and model ownership audit

Baseline: e40b4c7777cfb5a949592393e3eead4b48e44ad4, clean
fix/admission-lock-contention. Q3B 7cf01e8, Q3C dd9002c, Q3D f0f98ff,
admission 70a7cb1 and lock e40b4c7 are ancestors. Baseline: 317 tests,
130.642 s, OK; git diff --check passed. Fix branch:
fix/resource-accounting-model-distribution. No commit/push authorized.

Attempt 3 is read-only evidence. No run has been resumed. Scope excludes
extraction quality, identities, schemas, routing, compaction and safety limits.

## Accounting before changes

`Admission._check_reservations` charges shared unit/system usage plus each
active document's maximum of its baseline reservation and measured/in-flight
usage. `resource_accounting.operation` owns a hashed scope stripe, measures
only that scope, reserves under admission ownership, atomically fsyncs the
ledger, releases admission, runs I/O, measures the scope, and settles under
admission ownership. Scope stripes are permanent, capped at 256. A dead writer
leaves `write_in_progress`; only the next scope owner can measure and reclaim.
`Admission.release` requires durable segment/journal and scratch removal.
`mutation` uses the same protocol but reserves zero entries/bytes.

Let L = supplied logical bytes; E = supplied entry allowance; M = missing
parents; Q = unchanged allocation_quantum (8 MiB here). The old write formula
is E+M entries and L+(E+M)Q allocated bytes in **one** pool. Deletion/mutation
reserves zero. Atomic replacement needs one additional live file, not two:
the temporary name becomes the target; an old target is already in baseline.
Existing parent-directory growth and fsync-delayed allocation need ownership
and reservations too. Entry allowances do not imply allocation is durable.

| Operation | Caller | Scope/pool | Old reservation | Actual files | Dirs | Temporary companions | Expected allocated growth | Observed GPFS | Allowance escape |
|---|---|---|---|---|---|---|---|---|---|
| Secure atomic output | common.write_bytes_secure; work_units.write_atomic | document, unit, system by path | L+(1+M)Q; 1+M entries | 1 replacement/new target | M | .partial/.tmp; fsynced before rename | file rounding + new and existing parent metadata | small inline file 512; 4096-byte file 131072 | existing parent metadata; unit processing parent of staging path |
| JSONL append | work_units.append_jsonl: CPU tasks, model results, journal | unit processing (or document scratch) | payload+(1+M)Q; 1+M entries | one growing file | M | torn tail truncated under scope ownership | appended data + block rounding + parent | retained unit files rounded to 131072 | no separate long-lived writer allowed outside scope |
| mkdir | resource_admission.mkdir; write_segment; model output setup | scope by path; segments staging | (1+M)Q; 1+M entries | 0 | target + M | none | directory allocation plus existing parent growth | dirs 512 inline or 8192 | staging target can grow processing parent |
| Streaming write | ChargedFile.write: Parquet/TAR/gzip/plan | unit staging or system | buffer+(1+M)Q | existing stream | 0 normally | Arrow row-group outer allowance | data durable before settlement | 4096 write: 0; after fsync: 131072 | fsync/durable outside allowance; settled too early |
| Row group | dataset_output._write_row_group | unit/system staging | 2*table.nbytes + columns*65536 + Q | one stream | 0 | nested encoder callbacks | bounded encoder output + rounding | GPFS delayed allocation reproduced | must flush before outer settlement, batch nested callbacks |
| Source materialization | unit_runner._materialize_and_inspect; warc_sources | document processing | payload limit * (2 if ZIP else 1) + (3+M)Q; 3+M entries | PDF, bounded ZIP spool | M | source temporary / ZIP payload | actual bounded payloads + rounding | not re-extracted for this audit | parent metadata; existing source safeguards preserved |
| Chandra results | _run_chandra_task -> chandra_worker.write_result | document processing | each exact encoded output + (1+M)Q | result.json/raw.html/page.md/layout_blocks.json/equations.json | output dir as needed | secure atomic temp per file | file rounding and dirs | retained files 512 or 131072 | directory metadata; no prompt/validation changes |
| Granite results | _run_granite_task -> vision/common writers | document processing | per-file exact output + (1+M)Q | raw summaries, summary/CSV/metadata | .output.attempt | atomic per-file temps | each exact file + directory metadata | three-file real-pattern fixture reproduced | final rename uses zero-byte mutation |
| Granite finalization | _run_granite_task: cleanup(output), mutation + rename | document processing | ZERO | unchanged file count after rename | same moved dir | .page_NNN_photograph_NN.attempt -> final | parent can grow despite unchanged entries/logical bytes | step 56: +7680 allocated bytes; 0 entry/logical delta | zero allowance for rename is invalid |
| Unit lease | UnitLease._create/release | unit processing | create 4096+Q; release ZERO | lease.json / lease-kind.json | parent if absent | takeover stale name | inode and parent metadata | retained 86-byte lease: 512 | parent can grow; old age-based lease not reused for model claims |
| Exact index/locator | ExactHashIndex; generation_plan | system staging | 65536 or batch estimate + Q | SQLite DB | M | rollback journal (-journal; WAL/SHM recognized by census) | DB + journal + metadata | architecture untouched | companion count must be explicit; physical census still authoritative |
| Lazy materialization | generation_plan.materialize_unit | system locator + admitted unit | charged compressed buffers + marker writes | plan pack member, marker | bounded admitted unit | .plan.jsonl.gz.tmp; locator journal | compressed bytes and metadata | preserved lazy architecture | final rename must remain inside accounted scope |
| Publish | dataset_output + warc_pipeline | system staging, unit segment deletion | bounded streaming buffers | Parquet/TAR/provenance/index/manifest | dataset parents | partial outputs, SQLite journal | bounded groups and metadata | existing tests verify publication/crash ownership | fsync boundary; no whole-tree census |
| Scratch cleanup/release | cleanup/_cleanup; Admission.release | document; exclusive unit terminal cleanup | ZERO | removals only | removals | no new data files | removal may affect directory metadata | rename is not deletion | must not use deletion API for allocating rename |

## Reproductions established before code edits

1. `/gpfs/fs7/ssc/ssc_dsai/.cache/project2-p1-rename-pattern-fdy_wams`:
   production secure writers create 400-byte raw/summary + 6000-byte metadata
   in a Granite .attempt directory; production mutation + rename + parent
   fsync fails at task 56. Parent census before: 229 entries, 387600 logical,
   7559168 allocated. After: 229 entries, 387600 logical, 7566848 allocated.
   Document scope has one additional anchor directory. This is GPFS directory
   allocation growth, not payload or entry growth. No huge allowance needed.
2. `/gpfs/fs7/ssc/ssc_dsai/.cache/project2-p1-deferred-repro-hg4ifexk`:
   production ChargedFile writes 4096-byte segment. Ledger staging charge is
   512 (directory only). fsync within a unit mutation increases staging to
   131584, triggering the exact exception. A direct timing probe independently
   confirms write=0, fsync=131072 allocated bytes for the file.
3. Initial shorter/simpler probes did not reproduce rename growth; those
   negative results are retained. Compute-host probe job 6352935;gpsc5,
   ib12be-005, also did not reproduce with one tiny output per directory.
   A GPFS run of 41 existing tests exposed two filesystem-specific fixture
   assumptions (100000-byte budget below 8 MiB quantum; empty file 512 bytes),
   not allowance fixes. Default documented local baseline remains 317/317.

## Historical five reports

Source: attempt3/commissioning/failures.jsonl, matching events.jsonl and Slurm
stdout. Timestamps are **collector observation times UTC**, not operation start.

| Observation | Unit | Document | Stage | Measured processing / staging (entries, logical, allocated) |
|---|---|---|---|---|
| 15:23:09.922721 | g0001-u00001 | not reported | commit c001, job 6352828 | (5,6981,8528896) / (1,0,512) |
| 15:28:38.115244 | g0001-u00001 | not reported | Chandra m002, job 6352838_1 | (11,156553,9054208) / (7,1713213,2228736) |
| 15:28:38.115244 | g0001-u00000 | 00bf73245470735d56a7d1eefe4a85d771157ae80000649188cc12a8d04c673a | Granite m002, job 6352839_0 | (104,18011801,22452224) document scope |
| 15:30:53.351083 | g0003-u00001 | not reported | commit c003, job 6352851 | (8,11928,8660992) / (1,0,512) |
| 15:34:00.354802 | g0001-u00001 | 01214efb717dcff83278005f0eca8adae3147d9562cc8c442500b338054fd62d | Granite m004, job 6352858_0 | (273,148861672,162873856) document scope |

The retained instrumentation source contains a debug hook, but **zero** emitted
COMMISSION_ALLOWANCE_PAUSE records exist in the evidence. Thus exact operation,
upper allowance, before census, deltas, filenames and write outcome cannot be
reconstructed for each original report. Do not invent those values or present
later snapshots as before/after. The second Granite document retains final
page_011_photograph_01 files but no corresponding final result; prior 11 tasks
have success results. Its charts parent is 8192 allocated bytes. The first
Granite document was subsequently committed and scratch removed. Whole-run
238 commits/96 published are not proof that all five scopes recovered.

## Ownership diagram before implementation

```mermaid
flowchart TD
    Endpoint[Endpoint client] --> Lease[Whole unit + model-kind lease, entire pass]
    Lease --> Pool[Client-local thread pool of documents]
    Pool --> Claim[Admission document claim, exclusive across CPU/models/commit]
    Claim --> Serial[Tasks of one PDF run serially]
    Serial --> Files[Scratch results then append durable task result]
    Files --> Release[Release document claim]
```

Different model kinds can lease the same unit, but cannot own the same PDF.
Two endpoints of the same kind cannot share a unit. Client-local concurrency
can monopolize a small independent backlog. A pass refills later CPU tasks only
while its own requests remain active. Once a pass exits it never returns.

Pending = task row without final result. Claimed/running = active admission
claim with owner host:pid:Slurm job/cluster, plus sequential processing. Completed
or terminal failed = final result row; retryable = nonfinal row and attempts
below existing max/retry_base. There is no separate durable distinction between
claimed and currently in HTTP request. Dead owners are reclaimable using the
existing owner_is_alive check (remote Slurm/same-host PID); unknown liveness is
conservative. Do not add arbitrary time-based theft.

Required new ownership: endpoint -> document claim -> serial tasks -> fsynced
result append under unit artifact stripe. Re-read final results **after claim**;
otherwise stale client snapshots can repeat a task after another owner finishes.
Keep existing task identities, attempts, retry_base and partial-result semantics.
Supported multi-endpoint refill should use one concurrent PDF per endpoint to
avoid one client preclaiming all independent PDFs; explicit legacy concurrency
remains available for single-endpoint deployments and existing overlap tests.
No unit/model lease and no second scheduler database are needed.

## Additional measured transient-entry gap

Before changing `ExactHashIndex.__init__`, a real SQLite connection observed its
new DB plus live rollback journal immediately before commit. Physical staging
had **4 entries** (two directories + DB + journal), but the in-flight charge was
**3 entries**. The file-allocation byte allowance was sufficient; entry allowance
was not. The initializer now requests exactly two file entries instead of one.
Existing-DB transactions still reserve one journal entry. A connection subclass
regression checks physical entry/byte usage while the actual journal exists.
This adjusts the artifact reservation only; Q3C index architecture is unchanged.

## Final implementation boundaries

Normal I/O now batches dirty streaming descriptors per outer artifact, fsyncs
outside global admission, then measures/settles. A flush error retains the
allowance and raises `durability_incomplete`, a resource pause (CLI exit 4),
rather than becoming a model-quality failure. A scope owner fsyncs abandoned
scope files before trusting GPFS allocated-byte counts. Recovery never walks
other document scopes and never uses age to steal ownership.

Missing directories are charged to their own pools. Existing parent-directory
allocation gets one unchanged quantum in its actual pool. `rename()` reserves
metadata before Granite finalization and lazy-plan rename. No safety default
changed; an AST comparison against HEAD confirms equality. Two intentionally
tiny test budgets now include the newly explicit existing-parent quantum.

Model scheduling owns documents through the existing admission claim, reads
current durable results after claim, and refreshes results before selecting
more work. An advisory live-owner check avoids repeatedly trying the first
busy PDF; its liveness queries run outside global admission ownership. Atomic
claim acquisition remains final authority. No endpoint registry or new DB was
introduced. Single-endpoint explicit concurrency remains supported; distributed
refill uses one PDF per endpoint.
