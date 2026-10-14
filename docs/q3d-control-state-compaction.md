# Q3D control-state compaction review

Recommendation: **ready to commit after the requested review**. No commit, push,
or merge has been performed. Branch: `q3d-control-state-compaction`; HEAD,
local production `master`, and `origin/master` are all
`b9318548c209617da5a312f4d29d453714d203b4`, containing Q3C
`dd9002cad86673b3d5762af2665ee61f8716eaa0`.

This session resumed existing uncommitted Q3D work with explicit user authorization.
The pristine production source was independently extracted with `git archive master`
and passed all **255 baseline tests in 49.498 seconds**. The first attempt had two
owner-only output permission failures because `shared_cache_env.sh` resets umask;
setting `umask 0077` **after** sourcing it fixed the environment, without changing
baseline code. A competing local agent was stopped at the user's request; its
validation jobs were retained and have all completed. Validation date: October 13,
2026; displayed event times below use America/Winnipeg.

## 1. Production audit and measured legacy footprint

The complete artifact-by-artifact writer/reader, retry, authority and reclamation
matrix is in [q3d-production-audit.md](q3d-production-audit.md). It traces actual
production owners, including `work_units._plan_generation`, `WorkUnit.states`,
`UnitLease`, `Admission`, `unit_runner._write_commit`, `run_models`,
`warc_pipeline.command_retry`, `_command_publish`, `_publish`,
`sync_pdf_index`, `sync_image_index`, and publication recovery.

The legacy roots were remeasured read-only after takeover. Directories include
each completed unit's own directory; bytes are logical bookkeeping bytes unless
specified otherwise. Staged Parquet/TAR data is excluded from the control column.

| Existing root under shared cache | Completed units | Control files | Unit directories and subdirectories | Control bytes | Files/unit | Directories/unit | Control bytes/unit |
|---|---:|---:|---:|---:|---:|---:|---:|
| project2-s1/scale1 | 22 | 156 | 50 | 27,425,638 | 7.09 | 2.27 | 1,246,620 |
| project2-s1/c2parity | 1 | 8 | 3 | 75,919 | 8.00 | 3.00 | 75,919 |
| project2-q3b-rolling-validation/final-code-smoke | 3 | 22 | 9 | 13,415 | 7.33 | 3.00 | 4,472 |
| project2-q3b-rolling-validation/unit-gated-benchmark-final | 3 | 28 | 9 | 33,086 | 9.33 | 3.00 | 11,029 |
| project2-q3c-validation/followup/cross-host-final/normal | 1 | 7 | 2 | 4,895 | 7.00 | 2.00 | 4,895 |

S1 scale1 retains **22 plans, 22 journals, 26 commits including four previous
commits, 78 model files and eight segment manifests**: 206 entries, or 9.36 per
unit. At 80,000 units this projects to **approximately 749,091 entries**.
C2parity's control-only layout projects to **880,000 entries**. Its three staged
data files account for another 783,994 bytes; these are deliberately excluded
from permanent bookkeeping projections. The audit's original all-files counts
remain useful for distinguishing staged data from safely reclaimable history.

Plans, journals, batched model tasks/results, commit/previous-commit records,
retirement markers and segment metadata are reclaimed together only after their
information has a durable replacement. Scratch, stage leases, pending segments,
incomplete planning and ambiguous publication are refusal conditions, not cleanup
targets. Generation manifests/IDs/hash deltas/rejections, discovery checkpoints,
exact indexes and published output remain with their existing production owners.

## 2. Compact-state architecture and authority

`control_state.py` owns schema version **1**, compatibility resolution and the
control database. `unit_compaction.py` owns eligibility, staging, reclamation and
historical retry construction. Production state uses three persistent entries:
`control/state.sqlite`, `control/.state.lock`, and `control/.compact.lock`.
Rollback-journal files are temporary; there is no WAL or per-unit tombstone.

| Table | Durable meaning and key |
|---|---|
| units | One summary per original/retry unit: generation, state counts/default, publication relationships, completion time, aggregated journal events/failure attempts, authority, cleanup progress/error and kind; primary key unit |
| exceptions | Only state differing from the unit default: latest operational entry, bounded plan membership excluding source arrays, retry target; primary key unit/document |
| sources | Ordered individual source occurrences for failures/unpublished retry candidates; primary key unit/document/ordinal |
| attempts | Sparse model key/attempt counters, including a retained retry-unit owner when needed; primary key unit/document/kind/key |
| backlog | Open/terminal reclamation tickets and visible failures; primary key unit |
| metadata | Schema-adjacent operational metadata: legacy census and verified generation-delta fingerprint receipts |

Indexes cover pending cleanup and exception retry targets; primary keys use
`WITHOUT ROWID` B-trees. Access uses an **8 MiB SQLite cache, mmap disabled,
FILE temporary storage, DELETE rollback journals and synchronous=FULL**.
Initialization DDL and schema version are one transaction. Unknown future or
unversioned populated databases are rejected. An empty database left by interrupted
initialization falls back to legacy state for readers; the next writer initializes
it transactionally. This cold-start recovery is covered by the final full suite.

All database access, including read-side hot-journal recovery, takes the POSIX
record state lock. One compactor/retry/publication owner holds the outer compactor
lock; brief admission/state transactions allow unrelated CPU/model work to
continue. Lock order is **compactor → dataset → plan → admission → state**.
Thread mutexes and reentrant ownership avoid process-scoped record-lock misuse.
No new lock uses `flock`. Persistent lock inodes are never unlinked.

A fully successful unit needs **one summary and zero per-success-document rows**.
An all-duplicate unit also uses its default without document rows. Mixed units
retain sparse non-default exceptions, including duplicate state where necessary
to distinguish the unit's membership. Successful provenance, training text,
assets and model-quality evidence remain authoritative in published Parquet/TAR,
rather than being copied into control state. Exception source rows retain every
ordered archive/offset/URL/record/member/SHA locator supplied by the original plan.

`HistoricalUnitState` is the compatibility authority: committed compact state
wins over leftover files; otherwise legacy state remains authoritative. It backs
summary, committed/workable decisions, status and PDF-status resolution. `list_units`
hides authoritative compact remnants and unfinished retry construction. Legacy
pre-Q3D and mixed roots are readable without compulsory migration. Original
successful PDF membership remains supplied by Q3C's exact first-owner index;
the unit default does not assert membership for arbitrary unknown hashes.

## 3. Eligibility and deletion safety

Eligibility is checked twice under publisher/planner/admission ownership. The
initial unit filesystem identity and final membership/latest journal state must
also agree before authority changes. Compaction requires all of the following:

- A valid durable commit whose unit, document count and state counts match the
  plan and journal. Every member is terminal or has exhausted the existing
  retryable attempt policy.
- No scratch or pending scratch cleanup, active reservation/document claim,
  CPU/commit lease, Chandra/Granite lease, or incomplete planning marker.
- Only the recognized unit layout; no symlinks, unusual files, staged Parquet/TAR,
  orphan partials or unrecognized nested directories.
- For original units, a durable generation manifest and a safe, checksum-verified
  Q3C hash delta; its exact PDF import and every document's first-owner membership
  must agree. Pre-Q3C generations without reconstructible deltas are skipped.
- All commit segment keys visible in the final publication manifest; admission's
  publication cursor agrees with that manifest.
- Referenced final Parquet, provenance, TAR and asset-index files exist safely;
  recorded sizes and reopened Parquet footer row counts agree. Q3C's exact image
  group import is complete. Successful and duplicate IDs match verified segment
  membership/provenance evidence.
- Model task results are final and their document ownership agrees; sparse model
  attempt counters are retained without copying output/quality payloads.

Generation delta validation runs under plan ownership outside admission. A durable
receipt records delta/manifest identity and checksum, avoiding repeated full
8M-record delta scans; changed identity forces revalidation. Ambiguous conditions
skip with a visible reason. A completion marker alone never authorizes deletion.

Deletion accepts only a validated unit ID below an explicitly supplied managed
run root. Empty/root-like paths, protected archive roots, managed-parent symlinks,
unit symlinks, nested symlinks and malformed database locators are refused.
SQLite database/journal/WAL/SHM symlink companions are also refused. Cleanup
uses `dir_fd`, `O_NOFOLLOW`, regular-entry checks and directory fsyncs; no unchecked
wildcard removal or final-dataset deletion is used. These checks are exercised
against protected sentinels and external symlink targets.

## 4. Retry/reopen behavior

The existing `retry --states ... --reopen --reason ...` command and state policy
remain the entry point; `--document` can select one PDF in either representation.
For compact history, the command streams the selected exception's sources into
one new bounded retry unit, reserves/claims that PDF before writing work files,
retains prior failure counts and model `attempt`/`retry_base`, then publishes a
ready marker. An interrupted construction remains hidden and can resume.
The historical unit directory and successful peers are not recreated.

The origin exception resolves its live retry target for status and PDF-state
queries. When that retry is published and compacted, its outcome updates the
original unit summary transactionally. Successful retries shed obsolete source
and attempt rows; failed retries retain the original ordered sources and the
latest model-attempt owner. Redundant rows are reclaimed in bounded transactions
only after authority commits, with progress represented in compact state.

Tests cover normal reopen, selected documents, admission refusal, no-reopen,
default terminal-invalid refusal, multisource/ZIP provenance, prior failures,
model retry bases, two successive failed retries, and a successful republish.
Terminal invalid remains terminal under normal/default retry; explicit state
selection continues to follow the existing CLI's allowed policy. No model or OCR
execution was required to prove transitions; intentional failures are not reported
as successful extraction.

## 5. Crash ordering and housekeeping failure

The sequence is: lock → eligibility → bounded unauthoritative staging → recheck →
FULL authoritative transaction → directory/state durability → legacy cleanup →
cleanup-complete transaction. Source writes and redundant-row reclamation are
bounded by **256 records and a 4 MiB batch-byte target**, never a document-wide
source-array blob. A changed plan, journal, attempt evidence or filesystem identity
during staging keeps legacy authority and causes refusal.

Before authority commit, legacy files remain necessary and untouched. After
commit, compact state is authoritative even if all or some old files remain.
Cleanup-pending survives process death, directory-removal failure and interruption
of sparse-row reclamation. Restart reconciles admission and resumes idempotently;
no per-unit tombstone is created. Staged leftovers may be replaced in bounded
batches while legacy authority survives.

Compaction errors never roll back final publication. They leave an error/backlog
record, preserve a recoverable representation and can be retried through
maintenance. Repeated housekeeping failure retains capacity pressure, preventing
unlimited completed-state growth.

## 6. Automatic reclamation and bounded backlog

Publication takes outer compactor ownership before existing dataset ownership.
After each shard's durable manifest, image-index import, admission cursor and
segment-data cleanup, `_publish` invokes incremental automatic compaction. A final
`command_publish` pass also retires/compacts eligible units. No end-of-corpus-only
cleanup assumption or new service is introduced. Busy/nonterminal units are skipped;
unit deletion runs outside admission/state transactions, and unrelated active
CPU/model reservations can continue. Maintenance is available independently:

```bash
source "$HOME/shared_cache_env.sh"
umask 0077
PY=/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python
CLI=scripts/text-extraction/document-routing/final/warc_pipeline.py
$PY $CLI --root "$RUN_ROOT" compact --limit 512
$PY $CLI --root "$RUN_ROOT" admission --set max_uncompacted_units=1000
$PY $CLI --root "$RUN_ROOT" status
```

The commissioning high-water is **1,000 open/unreclaimed unit tickets**. Tickets
are reserved before active work, include terminal and cleanup-pending state, and
are released only after reclamation. This prevents in-flight work from overshooting
a frozen compactor. Existing document reservations may drain at high-water; new
units receive `control_state_high_water`. Abandoned pre-admission intents are
reconciled safely, and rejected reservations do not leak tickets. A first bounded
legacy census conservatively counts existing terminal history.

Observed 9–14 entries/unit implies roughly 9k–14k terminal entries at that limit,
about 4.5–7% of the existing 200k temporary-entry envelope, above approximately
250 units for one 25k shard at 100 PDFs/unit. The existing 200-open-unit emergency
limit, active-document window and staging entry/byte limits remain independent.
This is a configurable commissioning setting, not an inferred filesystem quota.

Status reports compacted/original/committed counts, current document counts,
terminal legacy units, DB bytes, sparse exceptions, backlog, cleanup-pending,
errors/skips and last progress alongside existing admission telemetry. Aggregate
compact counts and retry adjustments share state ownership; readers do not dump
historical rows or retain 80k summaries in Python.

## 7. 80,000-unit scale result on GPFS

CPU Slurm task **6352228_0**, host **ib12be-014.science.gc.ca**, completed successfully.
The synthetic database represents eight generations and eight million equivalent
PDFs, with duplicate-default units and 253 sparse exceptions,
each with two source occurrences. It generated no PDF corpus or inference work.

| Measurement | Result |
|---|---:|
| Historical summaries | 80,000 |
| Successful-document control rows | 0 |
| DB bytes | 44,359,680 (42.30 MiB) |
| Persistent test files | 2 (database + state lock) |
| Peak process RSS | 21.84 MiB |
| Build time | 474.935 s |
| Insert throughput | 168.44 units/s |
| Indexed lookup throughput | 17,677/s |
| Aggregate status query | 0.295 s |
| Reopen/point lookup | 0.002486 s |

Production maintenance adds its one persistent compactor lock, giving three
control files rather than two. File count stays constant as historical rows grow.
SQLite integrity and aggregate eight-million-document counts were checked. An
older simpler-summary timing run is retained but is not substituted for these
more conservative measurements.

## 8. Physical inode reclamation

CPU GPFS task **6352228_1**, host **ib12be-014.science.gc.ca**, used 1,000 fresh
terminal unit directories with plans, journals, commit/retirement records, two
model task/result pairs and segment metadata. Q3C sealed actual fixture Parquet/TAR
through its production publisher. No original real validation copy was compacted.

| GPFS whole validation root | Before | After |
|---|---:|---:|
| Files | 9,012 | 16 |
| Directories | 3,009 | 10 |
| Total entries | 12,021 | 26 |
| Logical bytes | 2,683,600 | 1,244,211 |
| Allocated bytes | 7,656,448 | 2,044,928 |

Entry reduction: **99.7837%**. All 1,000 historical
unit directories disappeared; backlog and cleanup-pending ended at zero. The
remaining entries include final dataset and exact-index/generation files, not a
per-unit forest. Dataset, manifest and PDF/image index bytes remained identical.
This layout removes approximately **959,600 entries at 80,000 equivalent units**.
GPFS compaction took 1156.332 seconds, with 127.56
MiB peak RSS; total fixture-build/test time was 1448.317 seconds.

The inherited GPFS sweep began before the final status/path/retry hardening.
An independent **hardened-implementation** 1,000-unit local sweep gave the same **12,021 → 26**
entries and **99.7837%** reduction, final/index byte parity, zero remaining backlog,
40.356 seconds compaction and 119.02
MiB RSS. Its compact DB was 847,872 bytes, reflecting
current summary fields; the GPFS sweep's DB was 487,424
bytes. Filesystem allocation and timing differ across local and GPFS runs and are
reported separately rather than presented as a universal production rate.

## 9. Continuous compaction and freeze/resume on GPFS

CPU task **6352228_2**, host **ib12be-005.science.gc.ca**, completed 120
units while reclaiming every four completions, deliberately froze reclamation,
then resumed and drained. The saved series has 157 observations.

| Measurement | Result |
|---|---:|
| Configured test high-water | 20 |
| Peak uncompacted/open tickets | 20 |
| Peak whole-root filesystem entries | 246 |
| Frozen backlog | 20 |
| Final backlog | 0 |
| Peak RSS | 114.30 MiB |
| Wall time | 608.025 s |

Repeated admissions at the frozen high-water were refused without materializing
more files; measured filesystem state stayed identical. Resuming compaction
released capacity and subsequent work completed. Entries repeatedly returned
toward a plateau during flow, rather than only shrinking at final cleanup.
The low test limit makes saturation observable; production defaults remain 1,000.

## 10. Million-occurrence sparse failure and retry

CPU task **6352228_4**, host **ib12be-005.science.gc.ca**, compacted one intentionally
failed document with **1,000,000 ordered source occurrences**,
then ran the same production `retry --reopen --document` command. All locators
were retained and the new retry plan reproduced all occurrences. Neither
compaction nor retry construction loaded the source array into Python.

GPFS compaction: **346.466 s**; retry construction:
**15.431 s**; peak RSS:
**38.91 MiB**. There are 13 files and
7 directories including the active retry item, irrespective
of occurrence count. Required exceptional provenance occupies approximately
332.19 MiB; bytes scale with information while
inodes and memory do not scale per occurrence.

The local duplicate test of the hardened implementation also passed at **21.00
MiB RSS**, 68.025 seconds compaction and
13.313 seconds retry construction.
No invalid underlying PDF was falsely declared successfully reprocessed.

## 11. Real S1/Q2/Q3 parity

CPU task **6352228_3**, host **ib12be-005.science.gc.ca**, copied preserved Q3C
publication outputs containing **73 real rows / 70
unique PDF identities** and constructed fresh Q3C control plans from their source
locators. All **7** reconstructed units compacted.
Representative content includes **479 tables, 38 forms,
1054 visuals** across the retained unique templates, and
**356 retained image members**. The 73-row/70-identity distinction
preserves existing repeated-publication behavior rather than silently deduplicating
or rewriting real output.

Hashes before/after cover documents/provenance Parquet, TAR, asset indexes,
publication manifest and exact PDF/image indexes. All were unchanged. Real rows
still decode to CanonicalDocument; training text, coverage/model evidence, asset
references and complete provenance are therefore byte-identical. Every retained
asset's exact SHA and TAR integrity were rechecked. A later generation resolved
all 70 unique identities as duplicates of their original first owners after those
original unit plans were removed. Peak RSS: 206.00 MiB.

These were fresh control reconstructions and output copies, not destructive
migration of the only S1/Q2 outputs. Failure/retry cases used explicit controlled
fixtures; no new Chandra, Granite, OCR or GPU inference was performed.

## 12. Crash injection, ownership and active-pipeline concurrency

The focused suite sends **SIGKILL** at: before staging, during the staging
transaction, during the final authority transaction, after authority commit,
during directory cleanup, and after cleanup before final housekeeping. Every
case retains correct authority, converges on restart and repeated cleanup,
preserves complete/failed/invalid state, and leaves final/index bytes unchanged.
Injected SQLite initialization/transaction failure and partial deletion failure
also recover. Path refusal tests preserve protected and external sentinels.

Separate processes test normal owner release and SIGKILL while a contender waits.
A thread test holds compaction at a checkpoint while an unrelated Q3B document is
admitted and status is read. Active reservations/claims, CPU/model/commit leases,
unpublished data, missing/unsafe final files, unfinished exact imports and changed
state all cause refusal. Concurrent compact status/retry adjustment is serialized
without an all-pipeline stop.

Final GPFS cross-host acceptance job **6352233**, CPU hosts
**ib12be-023.science.gc.ca (A)** and **ib12be-024.science.gc.ca (B)**, completed:

| Event | America/Winnipeg timestamp | Evidence |
|---|---|---|
| A owns compaction | 2026-10-13T14:43:38.578-05:00 | B on a distinct actual compute host |
| A releases compaction | 2026-10-13T14:43:47.813-05:00 | B could not mutate before release |
| B acquires compaction | 2026-10-13T14:43:47.856-05:00 | 9.174 s wait |
| A releases state lock | 2026-10-13T14:43:49.042-05:00 | B's direct DB mutation was excluded |
| B acquires state lock | 2026-10-13T14:43:49.089-05:00 | 0.948 s wait; serialized mutation |
| A is SIGKILLed in transaction | 2026-10-13T14:43:56.267-05:00 | Hot rollback journal existed |
| B acquires after kernel release | 2026-10-13T14:43:56.414-05:00 | 1.045 s wait |
| B finishes recovery | 2026-10-13T14:44:08.040-05:00 | integrity_check=ok; two sparse exceptions; final/index bytes unchanged |

Acquisition timestamps follow release/kill timestamps; the test also checks that
B cannot acquire during A's ownership. Both normal and death paths remove the
legacy directory and end with cleanup-pending false. Earlier cross-host jobs
6352213 and 6352227 are retained corroborating evidence; the final-code job is the
acceptance result. All allocations were CPU-only.

## 13. Archive safety and verification

No source archive tree was modified, indexed beside, renamed, deleted, chmodded
or intentionally retimestamped. No sudo was used. Validation used synthetic
locators, local fixtures and copied/freshly reconstructed existing output. It did
not require new access to the real WARC/ARC payloads. Production protected-root
checks remain in place; explicit deletion-safety tests cover the same boundary.
All new state is confined to managed run/validation roots.

Final full suite: **294 tests passed in 107.072 seconds**, including:

- **39 focused Q3D tests** (with multi-stage crash and locking subcases).
- **41 Q3B regressions**: 26 resource-admission and 15 rolling-admission tests.
- **22 Q3C regressions** covering exact indexes, planning, publication and ownership.
- All remaining canonical, table/form, coverage, text-quality, S1 and I/O tests.

Every changed/new Python file compiled successfully with bytecode directed to a
fresh temporary directory. `git diff --check` passed. No shell implementation was
changed. Tests source the shared-cache environment, then set owner-only umask.
All scheduled validation jobs have completed; no competing agent remains running.

## 14. Changed files, reproducibility and limitations

Changed-file/LOC details are listed below. Source and evidence SHA-256 records,
full test logs and the local validation results are preserved under the shared
validation root's `review/` directory. Main GPFS result JSON files are:
`scale-review-result.json`, `reclamation-review-result.json`,
`continuous-review-result.json`, `real_parity-review-result.json`, and
`provenance-review-result.json`; `continuous-review-series.json` holds the freeze
history. Cross-host records and Slurm output are in `cross-host-takeover/`.

Remaining limits are explicit:

- The original completed-history implementation left Q3C's eager future-plan
  directories outside its bound. The pre-commit follow-up closes that gap for
  newly planned generations with a compact generation pack/index and admitted
  lazy materialization. See [follow-up evidence](q3d-lazy-unit-materialization.md).
  Existing eager generations remain readable and are not migrated automatically.
- Generation/discovery history, exact indexes and final shard counts legitimately
  grow with corpus/output size. Required failure provenance can grow as database
  rows/bytes; a million-source exception is retained rather than discarded.
- Pre-Q3C units lacking reconstructible hash deltas, old manifests without explicit
  segment publication evidence, and ambiguous/stale leases are refused. Operators
  must resolve the relevant original owner/recovery condition; Q3D does not guess.
- GPFS timings are commissioning measurements under the observed load. Backpressure
  makes slow or repeatedly failing compaction safe; it is not a guarantee of a
  particular multi-month extraction rate. No GPUs or quality-model reruns were
  needed to establish byte parity.
- A normal status operation preserves existing legacy/admission behavior. Successful
  membership queries must still originate from the exact index; sparse `states()`
  is not an enumeration of all successful compacted PDFs.

The acceptance properties are demonstrated: completed directories reclaimed,
80k summaries with constant control-file count and bounded RSS, sparse failure
history, online reclamation, a frozen-backlog bound, unchanged retry/restart and
published bytes, protected archives, and all Q3B/Q3C regressions passing.
**Ready to commit after user review; do not commit or push yet.**

### Original approved implementation: file and LOC inventory

This snapshot predates the lazy planning follow-up; its report contains the final inventory.

| File | Added lines | Removed lines |
|---|---:|---:|
| `README.md` | 11 | 3 |
| `docs/q3d-control-state-compaction.md` | 463 | 0 |
| `docs/q3d-production-audit.md` | 63 | 0 |
| `docs/storage-layout.md` | 15 | 3 |
| `scripts/text-extraction/document-routing/final/control_state.py` | 465 | 0 |
| `scripts/text-extraction/document-routing/final/q3d_cross_host_validate.py` | 119 | 0 |
| `scripts/text-extraction/document-routing/final/q3d_validate.py` | 303 | 0 |
| `scripts/text-extraction/document-routing/final/resource_admission.py` | 32 | 2 |
| `scripts/text-extraction/document-routing/final/test_unit_compaction.py` | 624 | 0 |
| `scripts/text-extraction/document-routing/final/unit_compaction.py` | 583 | 0 |
| `scripts/text-extraction/document-routing/final/unit_runner.py` | 2 | 0 |
| `scripts/text-extraction/document-routing/final/warc_pipeline.py` | 63 | 13 |
| `scripts/text-extraction/document-routing/final/work_units.py` | 40 | 6 |
| `slurm/README.md` | 18 | 0 |
