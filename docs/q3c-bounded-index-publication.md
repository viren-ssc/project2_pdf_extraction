# Bounded exact indexes and publication

`exact_hash_index.py` maintains exact PDF and retained-image membership on disk.
PDF identity is SHA-256 of the PDF bytes, including PDFs recovered from ZIPs;
image identity is SHA-256 of the retained encoded bytes. Membership does not
assert extraction success. `HistoricalUnitState` resolves processing outcomes.

## Planning and identity

`plan/pdf-exact.sqlite` and `dataset/indexes/images.sqlite` use binary SHA keys
and compact owner/locator metadata. Connections have an 8 MiB page cache,
file-backed temporary storage, mmap disabled and FULL synchronous commits.
Generation/publication manifests authorize index imports; incomplete imports
remain invisible and replay idempotently. Earliest PDF generation ownership
and first published image ownership are preserved.

Discovery streams into a disposable SQLite provenance spool. It preserves
ordered source occurrences and ZIP locators without a corpus-sized Python
set. Index insertion batches are bounded by record count and encoded bytes.
The permanent generation delta contains a header and digest/unit-ordinal
records; imports verify its count, unit locator and checksum. Legacy plans
remain readable through streaming scanners.

Future unit plans live in a packed generation file and locator index. See
[lazy materialization](q3d-lazy-unit-materialization.md) for visibility,
reservation and recovery rules.

## Publication transaction

`warc_pipeline.command_publish` takes compactor ownership, then persistent
cross-host publisher ownership. POSIX record locks serialize threads and
processes, release on process death, and never expire by age. Lock inodes
must not be unlinked. The shared filesystem must provide coherent POSIX locks.

Publication queues segment locators and reads bounded metadata batches. A
private disk index tracks asset/reference membership. Asset bodies stream from
TAR offsets rather than accumulating in memory. References are checked for
SHA, size, member/header and offset integrity; missing or corrupt data aborts.

Parquet output uses ZSTD and bounded row groups: default 128 rows or 32 MiB of
estimated JSON row bytes. `publish --row-batch-size` and `--row-batch-bytes`
set those targets independently of the shard document target. A single large
row or asset record remains an intrinsic memory floor; these targets are not
a process-RSS quota. Verification streams rows and asset bodies.

The writer prepares and verifies partial document/provenance/asset/index
files, fsyncs them, then renames with directory fsync. Atomically replacing
`dataset/published.json` is the visibility boundary. Only then may the CLI
complete image-index import, advance the admission publication cursor, remove
source segment data and compact eligible units.

Before-manifest recovery discards unpublished partial/current-shard files
before allocating replacements. After-manifest recovery completes import and
cleanup without republishing. Consumers use the manifest, never directory
existence alone. `publication-layout-2` stores counts and shard/segment
relationships without a historical in-memory asset map. Legacy manifests are
read without decoding their global asset object; unknown versions are rejected.

## Resource ownership

Artifact reservations account for unpublished files, staging, SQLite journals
and in-flight writes. Bounded metadata operations batch their accounting under
one reservation. Finalized dataset/index files are permanent; temporary work
remains within the configured staging envelope. See
[active work](active-work-admission.md) and [storage layout](storage-layout.md).
