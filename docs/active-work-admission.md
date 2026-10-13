# Rolling active work

Deterministic work units remain planning/provenance/journal/model-grouping and
segment-numbering containers. Processing admission belongs to individual PDFs.
`admission.json` (`work-admission-2`) is authoritative, independent of Slurm.
Schema 1 is intentionally rejected; use a fresh root, never an old Q3B root.

A worker reserves and claims a PDF before materialization. Its persistent Docling
process receives one PDF at a time, then asks for another. CPU exit and model
finality retain the reservation. Verified segment + durable complete journal +
successful, synced document cleanup releases that PDF immediately, even while
other PDFs in the same unit wait for models. Segment staging remains charged.

## Limits and accounting

Commissioning defaults: 100 active PDFs; 200,000 charged filesystem entries;
100,000,000,000 allocated bytes; independently capped unpublished staging at
20,000,000,000 allocated bytes / 50,000 entries. Estimates per PDF are 1,200
entries / 300,000,000 bytes; normal writes cannot consume the 32-entry / 128-MiB
safety reserve. These are configurable startup values, not established production
capacity. An emergency 200-open-unit ceiling (twice the default document window)
bounds bookkeeping overhead; it does not gate processing on a single unit. An
open unit owns active documents and/or shared state/staging, not a full-unit
processing reservation. Staging-only units also count toward that emergency cap.

```bash
$PY $CLI --root "$ROOT" admission
$PY $CLI --root "$ROOT" admission --set max_active_documents=100 max_temp_entries=200000 max_temp_bytes=100000000000 max_staging_bytes=20000000000 max_staging_entries=50000
$PY $CLI --root "$ROOT" cpu --workers 6 --capacity-wait 5
$PY $CLI --root "$ROOT" retry --unit "$UNIT" --document "$PDF_SHA" --reopen
```

The compact ledger contains `active` keyed by PDF SHA, each with `unit_id`, phase,
reserved bytes/entries, observed pages/tasks, admission time and optional live
claim/pause. `units` contains only charged open unit IDs/timestamps. Integer
release/retirement counts and a publication cursor avoid historical per-PDF lists
or permanent per-document status files. Planning/journals remain existing durable
unit files. An optional bulk `admit(unit)` supports bounded fixture/import setup;
production CPU/model/commit/retry claims always identify one document.

Physical census is authoritative. Each admission and artifact check charges the
greater of estimated reservation and measured document scratch, plus all shared
open-unit state, all segment staging, interrupted/renamed unpublished shards, and
safety. File and directory entries count; allocated bytes use `st_blocks * 512`.
Processing telemetry includes document scratch and shared unit files. Staging has
separate telemetry/caps and is also included in the global envelope. A full
staging pool stops new admission even when document slots are free.

## Writers, locks and overlap

A run-wide POSIX record lock and thread mutex serialize brief ledger/journal
mutations, cleanup and capacity-checked GPFS writes. Deletes share the lock so
physical census cannot race document/staging reclamation. Encoded image/CSV/Parquet/TAR bytes are
capped before writing (default max artifact 512 MiB). Streaming sources reserve
bounded capacity before writing. Allocation allowance is at least twice the
filesystem allocation block (8 MiB on measured GPFS). Post-write census detects
unexpected allocator excess and pauses further work; this is not an external-writer
filesystem quota. Active-tree census per operation is conservative but potentially
expensive; historical index/publisher costs remain Q3C work.

Document claims live only in the bounded ledger, with owner/role/token. Live
process/Slurm ownership prevents competing CPU/model/commit/retry operations on
the same PDF. Dead owners can be recovered without a new reservation; a live
owner is not stolen on an elapsed-time guess. No per-corpus-document lease forest.
CPU holds no whole-unit lease. Models retain their existing per-kind lease, and
claim each document group and discover newly CPU-ready groups while existing
requests run; Chandra/Granite can run on different documents while
CPU and commit operate on unrelated PDFs in the same unit. Current task execution
is parallel across document groups, serial within each group; this conservative
claim tradeoff may reduce throughput for one PDF with many model tasks.

Commit/retry retain a unit lease for segment numbering/commit-marker changes,
plus document claims for selected scratch. Final unit commit rechecks terminal
state/claims under the resource lock, closing the finalization/new-claim race.
Document cleanup failure reports `cleanup_incomplete` and keeps its reservation;
reconciliation verifies the segment, retries cleanup and releases once. Terminal
failures have provenance in a durable unit commit before their scratch/charge is
released. Capacity rejection consumes no quality/failure attempt.

## Worker exit, recovery and oversized PDFs

CLI CPU waits at most `--capacity-wait` (default 5 seconds; allowed 0–60) for the
invocation, then returns capacity-blocked/exit 3. A blocked retry writes no scratch
or journal entries. Admission is attempted again when a worker asks for its next
PDF or a CLI/Slurm job is rerun; no new resident admission service is installed.
Existing array wrappers remain thin; `CAPACITY_WAIT_SECONDS` sets their wait.
A CPU exit 3 still permits the wrapper's following commit pass, then the wrapper
returns 3 for clear backpressure. It does not sleep for hours or automatically
resubmit itself. Running CPU and model/commit allocations must overlap, or use
existing explicit reruns as downstream opens slots; queue latency remains external.

Phases are admitted → materializing → CPU processing → waiting models / ready to
commit → model running → ready to commit → committing → verified segment and
scratch removed → processing entry removed. Journal/manifest proof carries durable
completion; phases are observational, not independent quality verdicts. Resource
pauses retain a single PDF's capacity, checkpoints and provenance. Giant valid
PDFs use an explicit manual oversized reservation/run; they are not invalidated
by resource backpressure. Source-PDF lifetime and routing/quality remain unchanged.

## Staging, publication and scope

Unpublished segment data/manifests remain charged independently after processing
release. Renamed final shards are charged until `published.json` is durable;
interrupted final files remain visible to census. Unit retirement is later
housekeeping: durable terminal unit, zero processing entries/scratch/live stage
leases, all segments durably published and staging data gone. Retirement evidence
remains in the existing unit folder; repeat publication/release is idempotent.

The unchanged publisher waits for a whole unit's terminal commit. A slow PDF can
therefore retain staging from its cleaned siblings, but cannot retain their
processing slots. Full staging/global/emergency-unit budgets safely stop more
admission. The unchanged 25,000-document shard target may require explicit
`publish --flush` for commissioning. Streaming publisher redesign is Q3C.

The bound covers managed scratch, shared open-unit state, staged segments and
unpublished shard files. It excludes immutable inputs, discovery/planning,
finalized dataset/historical state, model/runtime caches, service/Slurm logs,
node-local runtime temporary files and other actors. GPFS cooperative locks and
the tested allocation allowance are prerequisites. This is bounded active work,
not readiness to launch eight million PDFs or a global RAM/storage quota.
