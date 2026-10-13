# Q3C publication optimization and cross-host validation

The approved index/planner/publisher architecture is preserved. This follow-up
batches only private compact asset/reference metadata and corrects the kernel
lock primitive after a real cross-host failure. No planner cache, OCR/GPU
inference, Q3D compaction, commit, or push.

All evidence is under
`/gpfs/fs7/ssc/ssc_dsai/.cache/project2-q3c-validation/followup/`.
The previous approved Python sources are preserved in `approved-source/` for
an exact before/after comparison.

## Publication root cause and exact change

`cProfile` on the preserved actual S1/Q2 fixture (20 S1 + 53 Q2 documents,
356 unique images, 70,398,613 encoded asset bytes) confirmed one durable private
SQLite insertion per new asset. Before batching:

- 357 private transactions: table/group setup plus 356 asset insertions;
- 3.684 seconds in those transaction scopes, including admission work;
- 359 SQLite commits overall consumed 3.110 seconds;
- TAR phase 5.167 seconds out of 7.286 seconds total.

`exact_hash_index.py:PublicationAssetIndex` now has two compact metadata
buffers, one for new assets and one for historical reference records. Each is
bounded at **256 records or 4 MiB**, flushing when either limit is reached.
One oversized metadata record can exceed the byte threshold before flush.
No image payload enters either buffer. SHA lookup checks pending metadata as
well as SQLite, preserving first-owner and suffix-independent exact reuse
within/across batches. Serialized metadata is decoded only for a lookup.

`flush_assets` uses the existing charged SQLite batch insertion;
`flush_references` performs a bounded charged metadata transaction. The
admission lock is held only for metadata flushes, not across TAR payload
streaming. Asset records flush before writing the shard's asset-index Parquet;
reference records flush before verification. Normal context exit drains any
remaining metadata; an exceptional exit discards pending private buffers.
The CLI discards the entire pre-manifest private workspace after a crash.

Both private and durable historical databases retain **`synchronous=FULL`**.
The final profiling run had **3 private transactions taking 0.043 seconds**,
versus 357 taking 3.684 seconds. Historical image imports, first-owner rules,
manifest visibility, TAR streaming, row groups and recovery ordering did not
change. Source: `before-profile/` and `after-profile-final/`, with binary and
text profiles retained.

## Same-fixture before/after measurements

The main comparison ran fresh Python processes consecutively on the same CPU
compute node `ib12be-014`, Slurm job **6351683**, with one CPU and 2 GiB memory.
It used identical preserved input segments and fresh output roots. No GPU TRES.

| Metric | Approved Q3C before | Final Q3C after |
|---|---:|---:|
| Publication wall seconds | 7.626 | 1.896 |
| TAR phase seconds | 2.348 | 0.493 |
| TAR unique payload MB/s (decimal) | 29.99 | 142.68 |
| Process peak RSS MiB | 301.21 | 318.59 |
| Documents / unique retained assets | 73 / 356 | 73 / 356 |

This is a 4.0-fold total speed improvement, 4.8-fold TAR throughput improvement,
and a 5.8% RSS increase. Cold imports, filesystem cache, Arrow and shared-cluster
load affect the total, including the Parquet phase (4.401 -> 0.941 seconds);
those unrelated savings are not attributed to metadata batching. The direct
transaction profiling isolates the eliminated durability cost.

A login-node profiling pair also improved TAR throughput 13.63 -> 49.45 MB/s,
transaction scopes 3.684 -> 0.043 seconds, and RSS 300.25 -> 301.29 MiB.
A separate login baseline encountered long GPFS fsync waits and took 233.30
seconds; its final counterpart took 2.917 seconds. Those timings are retained
in `before-final/after-final` but excluded from the main speedup claim.
The original milestone's production publisher time was 1.562 seconds; it is
historical context, not a controlled same-node benchmark in this follow-up.

All 73 output rows, all provenance rows, and asset integrity were compared
before/after for both compute and login runs. Canonical JSON, training text,
tables/forms/visuals, coverage, source provenance and exact image references
match. Evidence: `semantic-verification.json`.

## Cross-host publisher ownership

The first real two-host run, **6351680**, failed: `flock` on this GPFS mount
allowed both hosts into the same dataset mutation, producing a private staging
collision. A same-host test could not detect that defect.

`dataset_lock` now uses **POSIX record locks (`fcntl.lockf`)**, matching the
existing Q3B admission lock's GPFS strategy. The persistent lock inode,
reentrancy, thread mutex, single owner and death release are unchanged. No
lease/service/index architecture was introduced. This is a filesystem
portability correction to the existing ownership model.

Final test **6351684**, gpsc5 `standard`, completed successfully from
2026-10-13 15:40:05 to 15:40:28 UTC (23 seconds). Allocation: two nodes,
one CPU and 2 GiB per node, no GPU resources.

| Role | Host | Slurm step |
|---|---|---|
| Owner A | `ib12be-016.science.gc.ca` | `6351684.0` |
| Waiter / recovery owner B | `ib12be-017.science.gc.ca` | `6351684.1` |

The normal run explicitly recorded B attempting and acquiring the lock. B
waited **13.442 seconds**, acquired it about 4 ms after A's recorded release,
and then found the already published shard. A asserted B had not acquired
while A held ownership. Both publishers exited successfully. Exactly one
final document shard, one TAR and one exact image membership remained; three
document references resolved correctly.

A second fresh dataset tested owner death. An A subprocess held publisher and
plan ownership, had written a private TAR, and was killed with SIGKILL while a
PDF-index transaction had dirty pages and a rollback journal. B stayed blocked
until the kill, acquired ownership about **10 ms after the kill event**
(total wait 0.760 seconds), discarded incomplete private outputs, and published
exactly one shard with three documents and one image. Recovery including
verification took 1.577 seconds from B's attempt. All final references resolve,
and the publication manifest and image database are valid.

A preliminary corrected-lock run **6351681** also completed successfully in
8 seconds on the same two hosts. The final run adds an explicit normal lock
acquisition event. Raw event JSON, stdout/stderr and `slurm-accounting.txt`
include hostnames, PIDs, timestamps, job IDs and allocated TRES. An initial
`standard_testing` submission was rejected by its QOS CPU limit; authorized
`standard` CPU jobs were used instead.

## Cross-host SQLite/index validation

The same job uses the actual `ExactHashIndex` under production plan ownership:

1. A inserts and commits 2,048 binary PDF hashes under the plan lock.
2. B opens the committed index from another node while A retains ownership
   but has no active write transaction. Present/absent probes and
   `PRAGMA integrity_check` pass.
3. A's subprocess owns both locks and writes 2,001 additional entries in an
   uncommitted transaction. A one-page SQLite cache forces dirty-page writes;
   the test verifies that the rollback journal exists before SIGKILL.
4. B waits for ownership, opens the database and triggers hot-journal recovery.
   Committed samples remain present; uncommitted sentinel/last records are
   absent. It then commits one bounded recovery update and verifies present /
   absent lookups and `PRAGMA integrity_check = 'ok'` again.

Only one data writer owns the index at a time. This does not introduce or test
arbitrary concurrent writers. Both PDF and historical image index checks assert
`PRAGMA synchronous = 2` (`FULL`). `q3c_cross_host_validate.py` provides the
reproducible preparation, A/B roles, process death and reference/integrity checks;
`tooling/cross-host.sbatch` launches the roles on distinct allocated CPU nodes.

## Acceptance preserved

Fresh post-change scale runs completed using the original Q3C harness:

| Workload | Peak RSS MiB | Result |
|---|---:|---|
| 8M historical PDF hashes | 25.0 | 887,820,288 bytes, one DB, integrity/probes pass |
| 1M historical image hashes | 22.0 | 165,752,832 bytes, one DB, integrity/probes pass |
| 1M distributed planning candidates | 48.0 | 800k IDs, 750k new, 50k earlier, all 1M occurrences |
| 25k logical document publication | 318.96 | 25k document/provenance rows, 481 row groups, min/max 31/101 |

The 25k peak remains close to the approved 314.16 MiB. All 25k rows match their
input semantics; the 11 unique retained assets pass TAR integrity and durable
historical-index import. Wall time was 302.287 seconds with overlapping scale
workers and login-client fsync stalls; this run validates memory/correctness,
not a controlled publication performance comparison. Its Parquet phase was
224.374 seconds. The image-index and PDF-index build wall times were 288.750
and 487.792 seconds, respectively, also affected by those waits. Disk layouts
and file counts match the approved results.

Real S1 (21 documents, three units) and Q2 (53 documents, eight units) plans,
full provenance and generation-two duplicate ownership match production and
preserved Q3C plans exactly. The original Q2 discovery/plan root is unavailable
in this session, so the rerun reconstructs discovery occurrences from the
preserved immutable validation plans. This changes only fixture preparation.
Evidence: `planning-parity-preserved/result.json`.

**255 full tests passed in 68.783 seconds**, including all 41 Q3B rolling
admission/resource tests, 22 Q3C tests, and publication/index crash recovery.
Three new tests cover bounded compact asset/reference batches with first-owner
behavior and six commits for two 600-record streams, the metadata byte limit,
and exceptional private-buffer discard. `git diff --check` passes.

No protected WARC/ARC was opened or modified by this follow-up, and no index
was written beside source archives. Existing protected-archive byte-safety
tests passed. The prior 12-archive metadata-match evidence is retained in
`measurements/archive-safety.json`; its original Q2 guard file is now unavailable,
so that corpus metadata comparison could not be repeated. Historical S1/Q1/Q2
outputs were not rewritten. All follow-up artifacts live in fresh validation
roots or this repository; no OCR/model inference or sudo was used.

## Review scope and recommendation

Follow-up code changes relative to `approved-source`:

| File | Added / removed lines | Purpose |
|---|---:|---|
| `exact_hash_index.py` | 76 / 17 | Bounded private metadata batching and POSIX ownership primitive |
| `test_q3c_bounded.py` | 57 / 1 | Three metadata batching/failure regressions |
| `q3c_cross_host_validate.py` | 251 / 0 | Reproducible two-node publisher/index crash test |

Documentation changes are this report and updates linking/correcting the main
Q3C report. Complete production diff/LOC and the exact follow-up patch are
recorded in `review/summary.json` and the review patches under the follow-up
root. The approved planner's 3.7-fold slowdown remains accepted and untouched.

Recommendation: **Q3C is ready to commit after review**. The measurable private
transaction cost is reduced with bounded metadata, the cross-host ownership
bug is fixed and proven on actual GPFS compute nodes, and correctness/resource
acceptance is preserved. No commit or push was performed.
