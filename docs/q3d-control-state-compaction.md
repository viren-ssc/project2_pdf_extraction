# Historical unit authority and compaction

`control_state.py` resolves legacy and compact historical state.
`unit_compaction.py` reclaims physical unit files only after their replacement
is durable. Published documents, provenance, assets, generation manifests,
exact indexes and discovery checkpoints remain with their original owners.

## Durable representation

`control/state.sqlite` uses schema 1, an 8 MiB SQLite cache, mmap disabled,
file-backed temporary storage, DELETE journals and FULL synchronous commits.
Unknown populated schemas are rejected. Interrupted empty initialization is
read as legacy state until a writer initializes the database transactionally.

| Table | Purpose |
|---|---|
| units | One original/retry-unit summary, state counts, publication relationships and cleanup status |
| exceptions | Sparse non-default document state, bounded membership and retry target |
| sources | Ordered individual source occurrences needed for failures/retry |
| attempts | Sparse model attempt counters and retry ownership |
| backlog | Open/terminal reclamation tickets and visible cleanup failures |
| metadata | Schema metadata and verified generation-delta fingerprint receipts |

A successful unit needs one summary and no per-success-document control rows.
Published Parquet/TAR remains authoritative for successful content and
provenance. Exact membership comes from the PDF index, not a unit default
applied to arbitrary hashes.

`HistoricalUnitState` always prefers durable compact authority to leftover
physical files. Readers copy bounded physical values inside `read()` and
release ownership before extraction, model calls or other work. Stale unit
enumeration does not authorize reopening a compacted unit. `commit()` returns
a logical receipt after physical deletion; retired documents are not runnable.

## Eligibility and authority commit

Compaction requires a matching durable terminal commit, no scratch/pending
cleanup, no active reservations or claims, no stage leases or artifact writers,
and no unfinished materialization intent. It refuses symlinks, unrecognized
files, staged segment data, incomplete planning and ambiguous publication.

Original units require reconstructible, checksum-verified generation membership.
All referenced final Parquet/TAR/provenance/index files and published segment
relationships must agree. Model results must be final and document ownership
must agree. A completion marker alone never permits deletion.

The outer compactor lock excludes publication, retry and competing maintenance.
Expensive checksum/Parquet/proof preparation and staging run outside broad
plan/dataset/admission ownership. Fingerprints bracket the proof. The final
transaction acquires dataset -> plan -> admission -> state, revalidates input
identities, publication cursor and exclusion guards, then commits compact
authority. Changed evidence causes refusal and leaves legacy authority intact.

Physical readers take plan -> state only, never admission or inference while
holding their read context. Materializers publish durable intent before private
preparation; the admission guard excludes compaction until visibility and
cleanup are settled. See [materialization](q3d-lazy-unit-materialization.md).

## Cleanup and restart

Before authority commit, legacy files remain necessary and untouched. After
commit, compact state wins even if old files remain. Pending cleanup survives
process death and resumes idempotently. Removal uses checked managed paths,
file descriptors, O_NOFOLLOW and directory fsync; it does not delete final
shards or follow an external symlink. Permanent lock inodes remain.

Cleanup failure does not undo publication. It records a visible error/backlog
and retains capacity pressure until maintenance succeeds. Redundant sparse
rows are reclaimed in bounded batches after authority commit.

Publication automatically attempts incremental compaction after durable shard
publication, index/cursor advancement and segment-data cleanup. Independent
maintenance uses the same protocol:

```bash
$PY $CLI --root "$RUN_ROOT" compact --limit 512
$PY $CLI --root "$RUN_ROOT" status
```

The configured uncompacted-unit high-water bounds completed control history.
Busy/nonterminal units are skipped. No end-of-corpus cleanup assumption or
per-unit tombstone is required.

## Retry

`retry --states ... --reopen --reason ...` retains the existing policy;
`--document` can select one PDF. Compact retries stream retained sources into
one bounded retry unit, reserve and claim the PDF before creating work, and
retain failure/model attempt counters. Interrupted construction stays hidden
until its ready marker. Original successful peers are never recreated.

The origin exception follows its live retry target. After retry publication
and compaction, the outcome updates the original summary transactionally.
Successful retries shed obsolete source/attempt rows; failed retries preserve
ordered source locators and the latest attempt owner. Normal retry does not
silently reopen terminal invalid input.
