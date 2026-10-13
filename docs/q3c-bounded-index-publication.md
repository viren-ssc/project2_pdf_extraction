# Q3C: bounded exact indexes and streaming publication

Review state: implementation and validation on `q3c-bounded-index-publisher`,
based on production `a61ad3e224f969a5793855f9e13e951fd5d6687a` (Q3B
`7cf01e8968f573867bcec73f32f54587b153805b`). No commit, push, or merge.
All measurements are CPU-only; no OCR or GPU/model inference was run.
The approved architecture has a narrow [publication/GPFS follow-up](q3c-publication-followup.md)
with bounded metadata batching, cross-host lock validation and final acceptance results.

## Production audit and scope

The audit used the actual Q3B tree, also extracted immutably into the validation
root as `baseline-source`. The following functions own the relevant behavior;
paths below are relative to `scripts/text-extraction/document-routing/final/`.

| Behavior | Production owner and observation |
|---|---|
| PDF/ZIP discovery and exact identity | `warc_sources.py`: `iter_archive_candidates`, `_hash_stream`, `_zip_candidates`, `directory_candidates`; PDF/member bytes determine SHA, not enclosing ZIP bytes. Unchanged. |
| Discovery restart | `warc_sources.py:discover_into_shard`; whole JSONL restart reads became streaming `read_jsonl` plus bounded torn-line truncation. Plain-file CLI discovery also stopped collecting all candidates. |
| Historical PDF ownership | `work_units.py:previously_planned`; previously reconstructed all earlier unit-plan IDs into a Python dictionary. |
| Generation IDs, dedup, provenance and plans | `work_units.py:plan_generation`, `source_key`, `provenance`; previously retained generation-wide nested SHA/source dictionaries and sorted collections. |
| Retry and document state | `WorkUnit.states`, `workable`, `unit_runner.py`; these production policies remain authoritative. |
| Retained asset collection/SHA | `dataset_output.py:retained_visual_assets`, `attach_assets`, `sha256_bytes`; exact retained encoded bytes remain authoritative. |
| Segment creation and document release | `unit_runner.py:run_commit`, `dataset_output.py:write_segment`; segment input remains bounded by the Q3B commit envelope. `unit_runner.py` is unchanged. |
| Global publication metadata | `warc_pipeline.py:command_publish`, `_publish`; previously loaded/rewrote `published.json.assets` as a historical image dictionary. |
| Final shard publication | `dataset_output.py:publish_shard`; previously collected complete rows, provenance and image payloads. |
| Output writing | `dataset_output.py:write_tar`, `write_parquet`; previously used whole-output buffering. |
| Verification and references | `verify_documents`, `verify_tar`, `read_asset`; final publication now uses streaming verification and on-disk reference membership. |

These confirm the four Q3A corpus/shard memory concerns in the Q3B baseline.
OCR, routing, table/form extraction, training text, CanonicalDocument schemas,
model quality and historical unit compaction are outside this change.

## Exact index design

`exact_hash_index.py` isolates `contains`, `lookup`, `iterate_bucket`,
`merge_generation_delta`, planner joins, compact image locators, and ownership.

The chosen alternative to 256 hand-managed bucket files is one SQLite
`WITHOUT ROWID` B-tree with a **32-byte binary SHA primary key**, group owner,
and compact JSON locator/status metadata. A byte-prefix query is an ordered
range scan. SQLite provides external ordering and transactional pages without
implementing another storage engine. Each connection has an 8 MiB page cache,
file-backed temporary storage, and memory mapping disabled. Durable indexes
use `synchronous=FULL` and a rollback journal beside the index.

The version is `exact-hash-index-1`. Permanent paths are
`plan/pdf-exact.sqlite` and `dataset/indexes/image-exact.sqlite`. Neither is
placed beside source archives. Index batches are at most 1,024 records or
4 MiB of encoded metadata, with a largest-record floor. Imports commit bounded
batches, but their group stays invisible until a final completion transaction.
Only durable generation/publication manifests authorize imports. First image
owner wins. PDF ownership preserves the earliest generation, including when
generations are planned out of numeric order.

PDF entries contain a unit locator and planned membership. **Membership does
not claim extraction success.** `work_units.py:pdf_status` resolves the unit
journal on demand into planned, committed, retryable/reopenable, terminal
invalid, or duplicate-reference. The existing retry command and original unit
still handle failed PDFs; new discovery does not invent a retry policy or
permanently suppress reopening a failed original. Journal compaction is Q3D.

Images resolve exact retained-byte SHA to TAR shard, member, offset and size.
Normal `images/<sha><suffix>` names store only the suffix; unusual legacy names
are preserved verbatim. Equal bytes with different suffix metadata reuse the
first published member. Consumers receive that actual member in both typed
asset references and visual JSON. This preserves the old publisher's SHA-first
reuse rule, without renaming/repacking historical TARs. Segment collection
remains compatible with its existing member-based representation.

## Bounded current-generation planning

Discovery records stream into a rebuildable SQLite provenance spool under
`q3c-staging/plan-N`. Its binary key is `(digest, archive, offset, ZIP member)`;
upserts preserve production's last-occurrence rule for the same source key.
Distinct source occurrences and ZIP metadata are retained. Source ordering,
binary digest ordering (identical to hex ordering), new-before-duplicate units,
unit sizes and assignments match production.

The spool has an 8 MiB cache and bounded 1,024-record/4 MiB insertion batches.
It uses file temporary storage and disables journaling only for this disposable
spool. Historical joins run against a stable disk snapshot, with no historical
Python set. One source occurrence is emitted at a time into charged gzip unit
plans, even for one PDF with a million provenance records. Rejected candidates
also stream into gzip.

The original `.ids` output remains. A checksummed binary `.hashes` generation
delta adds an 8-byte header plus 36 bytes per new document: digest and unit
ordinal. Imports validate header, record size, count, unit locator and SHA
checksum before making membership visible. This avoids rereading giant source
objects in new plans. Legacy plans use a streaming JSON scanner that skips
source arrays when importing membership.

## Publisher ownership and output streaming

`command_publish` holds a persistent-inode kernel POSIX record lock (`lockf`) throughout reading
metadata, publishing, advancing the manifest/index and source cleanup. There
is no TTL that lets a slow writer lose ownership. Locks are reentrant within a
thread, serialize threads/processes, and release on process death; the inode
is never unlinked. Coherent POSIX filesystem locking is required. The follow-up corrected a
node-local `flock` defect and verified ownership and process-death takeover
on two distinct GPFS compute hosts.

`publication-layout-2` keeps counts, shard/segment descriptors and index format
in `published.json`, with no global asset map. `publication_manifest.py` reads
old manifests while scanning past the historical asset object without decoding
it. New index imports derive membership from manifest-authorized asset-index
Parquet files. Legacy schema/layout readers remain supported; unknown layout
versions are rejected. Historical S1/Q1/Q2 output is not rewritten.

Final publication queues segment locators, opens one segment's metadata at a
time, and uses a private disk asset/reference index under `q3c-staging`. New
assets stream from source TAR offsets into the output TAR. `tarfile` copies
16 KiB chunks (reader cap 64 KiB), and its growing member list is cleared.
Historical references are recorded once on disk and verified before publication.
SHA, size, member/header and offset are checked by streaming asset bodies;
legacy PAX/Unicode names are supported. Missing or corrupt references abort.

Parquet uses one `ParquetWriter` per output file with ZSTD. Defaults are
**128 rows and 32 MiB estimated JSON row bytes** per row group, independent of
the final shard target. CLI overrides are `--row-batch-size` and
`--row-batch-bytes`. Source/verification decoding uses serial Arrow batches
(document read default 8 rows). Provenance and asset-index rows also stream.
Verification compares count and a rolling ordered document-ID digest, schema,
canonical validity and asset integrity without collecting the output rows.

Arrow's allocator retained released buffers in this environment until
`memory_pool.release_unused()` was called after each group. That best-effort
allocator operation and serial decoding yielded the final stable RSS below.
A single unusually large row/asset-index record or source segment still sets an
intrinsic memory floor; the byte target is checked after adding a row and can
overshoot by one row. It is not a strict process-RSS limit. Future deployment
allocators should be measured again.

## Transactions, recovery and Q3B accounting

Planning writes charged staging plans/delta, verifies and fsyncs them, records
a commit intent, renames marked unit directories, and atomically fsyncs the
generation manifest. Readers hide partial marked units. Before the manifest,
restart discards marker-owned incomplete outputs and rebuilds. After it,
restart finishes index import and removes residual markers/staging. Partial
multi-batch index imports remain invisible and replay idempotently.

Publication writes and verifies partial TAR/document/provenance/index files,
fsyncs them, and renames each file with directory fsync. The atomic fsynced
publication manifest is the visibility boundary. Only afterwards is image
membership imported/completed, the admission publication cursor advanced, and
source segment data removed. Readers must use the manifest, not directory
existence. Before-manifest crashes discard private indexes, partial files and
unpublished final files for the current shard before allocating replacements.
After-manifest crashes finish index import and cleanup without republishing.
The low-level writer returns a prepared shard; the CLI owns the durable manifest
transaction and its full lock scope.

`resource_admission.py` counts the Q3C staging tree, renamed-but-unmanifested
plans, current shard files, partial files and rollback journals. `ChargedFile`
reserves compressed/output writes and enforces the total artifact ceiling.
SQLite transactions reserve bounded growth/journal space. Row-group writes
amortize Q3B census under one reservation rather than census per column buffer.
There is no separate unaccounted merge workspace. Permanent sealed metadata
and indexes grow on disk; rollback/temporary work remains in the resource
envelope. All rolling-document Q3B regression checks pass, with no changes to
`unit_runner.py` or document-level processing/release policy.

## Scale results

Measurements use fresh processes and process peak RSS (`ru_maxrss`, MiB).
Binary synthetic hashes avoid generating actual PDFs/images. Files below are
under `/gpfs/fs7/ssc/ssc_dsai/.cache/project2-q3c-validation/measurements`.
Timings are practical single runs on shared GPFS, not a controlled benchmark.

| Index | Records | Disk bytes after small update | Permanent files | Build seconds | Build records/s | Lookups/s | Peak MiB | Update records/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PDF | 100,000 | 11,198,464 | 1 | 2.138 | 46,773 | 10,552 | 23 | 33,315 |
| PDF | 1,000,000 | 111,730,688 | 1 | 20.036 | 49,911 | 9,147 | 25 | 36,100 |
| PDF | 8,000,000 | 887,820,288 | 1 | 172.525 | 46,370 | 9,766 | 22 | 59,649 |
| Compact image | 1,000,000 | 165,752,832 | 1 | 29.046 | 34,428 | 9,978 | 25 | 6,653 |

Every run checks present/absent probes, duplicates, six prefix boundaries,
multiple imports, disabled mmap and SQLite integrity. Lookup rate includes
10,000 present and 10,000 absent probes. Image update generation includes
looking up old metadata. Evidence: `index-pdf-*.json` and
`compact-image/index-image-1000000.json`.

At 8M PDFs the synthetic index is about 0.89 GB and one permanent DB; RAM did
not grow with corpus cardinality. Linear image projection at measured locator
sizes is about **3.3–6.6 GB for 20–40M records**, still one DB, plus bounded
transient journals and one persistent lock inode per owner root. These are
projections, not actual 20M tests. PDF generations retain one new delta file
beside existing plan metadata; this does not create one index file per PDF.

| Planner workload | Seconds | Candidates/s | Peak MiB | Logical result |
|---|---:|---:|---:|---|
| Final 100k old/new comparison: old | 4.581 | 21,831 | 115.0 | 80k IDs, 75k new, 5k earlier |
| Final 100k old/new comparison: Q3C | 17.023 | 5,874 | 39.0 | Full plan/provenance/unit parity |
| Final 1M distributed candidates | 145.921 | 6,853 | 49.0 | 800k IDs, 750k new, 50k earlier, all 1M occurrences |
| 1M occurrences of one PDF | 23.393 | 42,748 | 32.0 | One ID, all 1M provenance records streamed |

The distributed 1M run includes ZIP sources, repeated occurrences and historical
ownership. It produced 461,346,975 bytes across 808 files (mostly unchanged
work-unit layout), including a 27,000,008-byte binary delta. Evidence:
`planner-comparison/result.json`, `binary-delta-final/planning-1000000.json`,
`single-document/planning-1000000.json`. An 8M *planning* run was not necessary
to establish this milestone; the required 8M historical index was exercised.

**Performance tradeoff:** planner wall time is about 3.7 times production on
the identical 100k subset. External provenance ordering, durable index writes
and Q3B accounting buy bounded RAM at a substantial throughput cost. This is
flagged for review, without an unbounded cache to conceal it.

## Real parity and large publication

Real discovery metadata: S1 dev1 has 21 PDFs (3 units at size 8), Q2 has 53
(8 units at size 7). Old/new plans match IDs, provenance, duplicate ownership
and work-unit assignments, including a repeated-discovery generation with ZIP
metadata. Evidence: `parity-1.json` and corresponding old/new plan roots.

Actual document publication: 20 S1 scale1 rows and all 53 Q2 rows preserve all
normalized row fields, training text, source provenance and canonical JSON.
The fixture contains 481 tables, 38 forms, 1,055 visuals and 53 Q2 coverage
objects, plus 356 unique retained assets. Every output asset resolves with
matching encoded-byte SHA and size. Legacy S1's absent optional columns are
compared as null, as both writers' schema requires. Evidence:
`actual-row-parity/result.json`. The new run took 7.640 seconds vs 1.562 old;
in that pre-optimization run, 356 per-asset durable insertions dominate its 5.259-second TAR phase
(70,398,613 payload bytes, about 13.4 MB/s). Fixture preparation RSS is excluded
from boundedness claims for this small heterogeneous check.

The large logical test clones representative valid S1/Q2 rows with distinct
synthetic IDs while retaining their original canonical content and exact real
assets. It is not 25k independently extracted PDFs. Two templates contain
338,385 and 971,677 JSON bytes, respectively; the 11 unique assets total
4,785,450 encoded bytes. Source segments contain 100 documents each.

| Final publisher | Source segments | Rows/provenance | Row groups | Group min/max | Peak MiB | Wall seconds |
|---|---:|---:|---:|---:|---:|---:|
| 1k logical rows | 10 | 1,000 / 1,000 | 20 | 8 / 101 | 284.68 | 8.215 |
| 25k logical rows | 250 | 25,000 / 25,000 | 481 | 31 / 101 | 314.16 | 177.948 |

A 25-fold row increase raises RSS by about 10%, rather than 25-fold. The 25k
TAR is 4,802,560 bytes and document Parquet 64,647,013 bytes. Its measured
Parquet phase is 162.327 seconds (154 rows/s), provenance 0.909 seconds, TAR
0.352 seconds (13.6 MB/s unique payload). Total publication is 140 rows/s.
All final rows were compared back to their input; TAR/index integrity was
verified. Re-publication of the same logical input produced zero new assets
in the preceding segmented runs; mixed new/historical cases are also tested.
Evidence: `segmented-final/publication-{1000,25000}/trimmed-result.json`.

On the practical 1k subset, production took 4.315 seconds and peaked at
4,214.99 MiB; final Q3C took 8.215 seconds and 284.68 MiB. This is about 1.9
times the wall time and 14.8 times less RSS. The old test used two larger
segments rather than ten 100-row segments, so treat timings as indicative.
Intermediate experimental runs retained larger Arrow heaps; only the
`trimmed-result.json` runs above describe the final allocator behavior.

The actual GPFS two-publisher run produced exactly one shard, three documents
and one exact image; the second writer waited while the first held ownership,
then exited cleanly. Manifest/index/reference checks passed. Evidence:
`concurrent-publishers/result.json`.

## Tests, safety, reproduction and recommendation

Focused tests cover exact index insert/lookup/absence/buckets/conflicts/imports,
process death during batch/metadata advance, planner death around all five
commit stages, deterministic ZIP provenance, failed-original reopening,
streaming legacy manifests/plans, corrupt deltas, bounded batches/TAR reads,
new/reused/mixed assets, suffix reuse, PAX names, missing/corrupt references,
publication partial-output failures, pre/post manifest crashes, image-import
failures and competing publishers. Final follow-up full suite: **255 tests passed in 68.783 seconds**, comprising
the 233 production tests and 22 focused Q3C tests. All 41 Q3B tests in
`test_resource_admission.py` and `test_rolling_admission.py` passed. The immutable
baseline independently passed all 233 tests in 22.713 seconds.

Source roots were read only. No indexes were created beside archives, no sudo,
no inference, and no historical dataset rewrites. Protected test archives are
byte-checked by the existing discovery tests. `measurements/archive-safety.json`
records all 12 protected archives matching the existing Q2 guard;
this is metadata verification, not a full corpus rehash.

Reproduce CPU synthetic tests from the final code directory with the
`canai-rag` interpreter and `umask 077`:

```bash
python -m unittest discover
python q3c_validate.py index --root /authorized/fresh-root --kind pdf --count 8000000
python q3c_validate.py index --root /authorized/fresh-root --kind image --count 1000000
python q3c_validate.py planning --root /authorized/fresh-root --count 1000000
python q3c_validate.py planning --root /authorized/another-root --count 1000000 --single-document
python q3c_validate.py parity --root /authorized/fresh-root --count 1
```

`q3c_validate.py publication --prepare-only` prepares real template fixtures;
large final measurements then partition them into 100-row segments and measure
a separate publisher process. The exact helper scripts, final logs and review
patch are preserved under the validation root's `tooling` and `review` folders.
Helpers record the local evidence paths; use fresh destination paths to rerun.

Q3D remains deferred: unit directories, journals, tasks/results, segment
manifests and commit history remain intact. Coarse generation/unit/shard
metadata and queues still scale with unit/shard count, as in production.
Per-document processing outside Q3C still has its existing unit memory floor.
No claim is made for constant RAM across arbitrary oversized individual rows,
new allocators, filesystems beyond the tested GPFS nodes, or actual
20–40M image builds.

Recommendation: **ready for code review**, with the planner and small-asset
publication throughput regressions explicitly reviewed before commit/merge.
Correctness, bounded index memory and 25k streaming publication are demonstrated.
No commit or push is authorized before review.
