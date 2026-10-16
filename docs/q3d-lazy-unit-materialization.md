# Lazy unit materialization

Planning fixes document-to-unit membership without creating future unit
directories. `generation_plan.py` stores each unit as a seekable gzip member
in `plan/generation-NNNN.plans.gz`, with offset, length, count, checksum and
phase in the locator SQLite index. The generation manifest records a numbered
unit range rather than a generation-wide runnable array.

`warc_pipeline.py units --generation N` streams logical IDs. `WorkUnit.documents`
can inspect one logical unit without admitting it. Compressed member decoding
runs outside broad plan ownership after capturing its immutable locator.
Historical compact authority supplies no retired runnable documents.

## Ownership and visibility

`materialize_unit` is the production entry point. It must start outside
artifact/dataset/plan ownership. A permanent materializer stripe under
`control/.materialize-NNN.lock` excludes duplicate owners and permits takeover
only after OS ownership is released. There are 256 fixed stripes; collisions
may serialize unrelated units. No age timeout steals a live materializer.

The lifecycle is:

1. Under brief plan ownership, capture and validate generation/locator identity.
2. Outside broad ownership, reserve open/control capacity and persist a durable
   admission `materialization` intent, token and locator-write allowance.
3. Advance the locator to materializing under brief plan ownership.
4. Prepare and fsync a charged private unit plan outside broad ownership.
5. Revalidate immutable identities/token, install the plan durably, and commit
   locator visibility with FULL SQLite durability.
6. Remove the planning marker and settle the intent/allowance.

Admission and compaction reject unfinished materialization. A physical plan
alone does not authorize a document claim while an intent remains. The marker,
locator and durable ledger govern visibility together. `list_units` and
`materialization_ready` hide unfinished work.

Locator journals have an independent durable staging allowance. An unrelated
system census cannot reconcile it away; a monotonic materialization epoch
forces revalidation if a ticket changes during a detached census. Limits are
unchanged by materialization or scheduling preferences.

## Crash recovery

A new holder validates the stored identity/token and existing plan checksum,
then resumes from durable state. It may reuse a complete installed plan rather
than rewrite it. Locator commit, marker cleanup and reservation settlement are
idempotent. A failed settlement retains the intent for retry; process death
never releases charged capacity on an elapsed-time guess.

Compact authority wins before any new unit directory or intent is created.
Explicit attempts to materialize a retired original return None and do not
resurrect its files. Legacy eager manifests remain readable.

## Scheduling and operation

`next_planned_unit` performs an indexed future lookup. CPU dispatch first searches
eligible materialized work; a busy nonblocking materializer can be skipped.
The dispatcher does not cache a corpus-wide ready list or change logical unit
membership. See [bounded refill](bounded-pipeline-refill.md).

Open-unit, active-document, staging and uncompacted-control limits can all
stop further materialization. Downstream commit/publication/compaction must run
alongside CPU/model lanes to release capacity. Reusing a run requires the same
compatible production writer version; legacy incompatible admission schemas
must not be silently migrated or mixed.
