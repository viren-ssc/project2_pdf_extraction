# Q3D follow-up: lazy unit materialization

The remaining future-unit inode gap is closed for newly planned generations.
Completed-history `ControlState` and its compaction/retry architecture remain
unchanged. No commit or push was performed. Branch: `q3d-control-state-compaction`;
production HEAD remains `b9318548c209617da5a312f4d29d453714d203b4`.

The final recommendation and complete inventory appear below. This report
supplements the [approved Q3D review](q3d-control-state-compaction.md), whose
completed-history evidence and original LOC inventory remain preserved.

## Previous eager behavior: traced and measured

The pristine Q3C `work_units._plan_generation` builds a bounded SQLite provenance
spool and streams documents in two ordered passes: new PDFs, then earlier-generation
duplicates. At each unit boundary it opens **a separate staging gzip file**. After
all candidates are classified it writes `plan-commit.json`, creates every future
`units/U/` directory, writes `.q3c-planning.json`, and renames each gzip into
`units/U/plan.jsonl.gz`. It installs generation files, advances the manifest, removes
all markers and drops the spool. Workers create journals/model/segment/commit files
later; the planner creates **none** of those placeholders.

CPU audit used the unmodified Q3C module extracted from production HEAD, with
1,000 units / 100,000 synthetic discovery candidates / 100 PDFs per unit. No PDF
payloads or inference were generated. Discovery shards and source archives were
never modified by the audit. Job **6352255_0** (`6352256` inside the container),
`ib12be-005`, completed; elapsed application time **13.928 s**.

| Artifact | Measured at 1,000 units | Projection at 80,000 units / 8M PDFs |
|---|---:|---:|
| Future unit directories | 1,000 | 80,000 |
| Future unit gzip plan files | 1,000 | 80,000 |
| Permanent entries attributable to future units | 2,000 | **160,000** |
| Planning markers, simultaneously present at manifest commit | 1,000 | 80,000 transient entries |
| Unit plan logical bytes | 5,698,461 | 455,876,880, from measured bytes × 80 |
| Unit plan allocated bytes on this GPFS fixture | 131,072,000 | 10,485,760,000, from measured allocation × 80 |
| Unit directory allocated bytes | 512,000 | 40,960,000, from measured allocation × 80 |
| Generation `.ids` files | 1 | **1**, containing 520,000,000 bytes |
| Generation binary hash deltas | 1 / 3,600,008 bytes | **1** / 288,000,008 bytes |
| Generation manifest | 18,583 bytes | 1,440,587 bytes, calculated with the original JSON serializer |
| Model/task/control placeholders | 0 | 0 |

Generation-only permanent files are manifest, `.ids`, `.hashes`, and one optional
rejections gzip. The exact PDF database and plan/admission lock inodes are shared
across generations. They are separate from the one-directory/one-file future-unit
forest. `.ids` has never been a per-unit file.

Measured complete root after planning: **1,007 files, 1,005 directories, 2,012
entries**, 51,696,684 logical bytes and 179,361,792 allocated bytes, including the
24,767,184-byte discovery shard. During the manifest checkpoint: **2,010 files,
1,006 directories, 3,016 entries**, including markers and remaining private spool.
For 80,000 units the structural totals are 160,012 permanent root entries and
240,016 entries at the same checkpoint, for this one-shard, no-rejection layout.
Discovery shard count adds its own entries.

The observed PDF index is 11,112,448 bytes at 100,000 PDFs. Linear extrapolation
of that observation gives 888,995,840 bytes at 8M; together with measured plan
compression and exact IDs/delta/manifest serialization this projects
**2,154,313,315 logical bytes** of durable planning control state, excluding discovery.
Compression and B-tree occupancy depend on input, so these two byte projections
are estimates tied to this measured fixture. The entry counts and IDs/delta sizes
are exact consequences of the traced code. Per-file GPFS rounding alone projects
9.77 GiB for the 80,000 old gzip files.

Evidence: `lazy-20261013/audit-result.json` records every file size/allocation and
checkpoint; `audit-projection.json` records the projection calculations.

## Compact durable generation representation

The existing Q3C source spool, candidate join, binary digest order, provenance
ordering/last-occurrence replacement, new-before-duplicate assignment and binary
hash delta are unchanged. The unit output sink now writes independent deterministic
gzip members into **one generation pack**, with byte locators inside **one SQLite
index**. A locator stores unit number, offset, compressed length, document count,
compressed-member SHA-256, and phase. It contains no source array or Python cache.

The generation manifest uses `{format: numbered-range-1, count: N}` for `units`
and an explicit `packed-gzip-units-1` pack/index descriptor. `unit_ids(manifest)`
provides constant-memory iteration, indexed access and membership for the original
`gNNNN-uNNNNN` names. Legacy manifests containing unit arrays remain readable.
The exact membership index, hash delta format and first-owner unit locators are
unchanged. Both the pack and locators are fsynced before the manifest becomes
visible. Before that boundary an interrupted planning transaction is discarded
using the existing Q3C staging/manifest recovery rule.

SQLite uses an **8 MiB page cache**, `mmap_size=0` and disk-backed temporaries.
Rebuild-only locator staging uses the existing spool policy; before installation
it switches to DELETE journaling. Mutable locator updates use synchronous FULL
transactions under the existing cross-host POSIX plan lock, including recovery of
a hot rollback journal. The lock inode persists. There is no per-unit DB/file,
external service, queue, or generation-sized Python list.

Generation aggregate packs can exceed the per-document artifact ceiling. Their
64 KiB compressed writes still go through Q3B staging byte/entry admission when
that ledger exists, as with the Q3C spool. Materialized unit plans retain the
existing artifact ceiling; PDF/model artifact limits are unchanged.

## Materialization and admission lifecycle

```mermaid
flowchart LR
  P[Durable generation pack and locators] --> A[Q3B and Q3D capacity check]
  A --> M[Materialize one admitted unit]
  M --> R[Existing rolling PDF processing]
  R --> U[Q3C publication]
  U --> C[Q3D compact-state commit]
  C --> D[Remove unit directory]
  D --> A
```

`next_planned_unit` makes two indexed `(phase,number)` probes per generation,
including interrupted materialization intents. It does not decode the generation
pack, rescan discovery objects, sort remaining units, or build a corpus map.

`materialize_unit` checks Q3D authoritative history, then uses Q3B to reserve the
open unit and Q3D backlog ticket **before creating a directory**. New admission
checks open-unit, active-document, staging and aggregate budgets. It reserves no
whole unit of PDF resources; document claims remain rolling. Previously admitted
intents can recover while the window is full.

A FULL transaction marks `materializing`. The writer creates a bounded planning
marker and temporary plan, seeks directly to the gzip member, copies in 64 KiB
blocks while verifying its SHA, fsyncs and renames the plan, then commits
`materialized` and removes the marker. An interrupted intent is hidden from worker
selection until its locator commits. Direct journal mutation and unit leases also
materialize logical units through this admission path, preventing an API bypass.
Unsafe pack/index/companion/unit/temp symlinks are refused.

CPU selection admits units incrementally; it reports the existing capacity exit
code 3 when admission stops. Model, commit and publication selection sees only
physical units. Explicit existing Slurm unit selectors still work: `cpu --unit ID`
admits that logical unit. The new `units --generation N` command streams logical
IDs into one optional selector file. `ls units` now describes the physical window.

```bash
$PY $CLI --root "$ROOT" units --generation 1 > units.txt
$PY $CLI --root "$ROOT" cpu --unit g0001-u00000
$PY $CLI --root "$ROOT" status
```

The Q3D compactor only needed to accept `unit_ids` for generation membership; its
eligibility, sparse exceptions, retries, authority commit and reclamation protocol
are unchanged. Locator phases never reset after compaction. Completed/compacted
truth continues to come from the existing journal/commit or Q3D `ControlState`.
Together these durable records distinguish logical, materializing, materialized,
processed and compacted work. An absent materialized plan without compact authority
is reported as inconsistent rather than silently recreated.

Newly planned generation roots therefore have physical unit directories bounded
by the existing control/open windows: active work, unpublished units, unreclaimed
terminal units and admitted recovery intents. The default Q3D ticket ceiling
remains 1,000 and Q3B open-unit ceiling remains 200. Publication shards and required
exception rows have their existing storage bounds/retention policy.

## 80K logical-unit planning

Fresh CPU jobs use the production `PlanBuilder` after synthetic membership
classification. They write **actual 100-document plan entries for every unit**,
all provenance JSON, independently compressed members, locator rows, and the
real generation `.ids`/binary delta files. They do not generate PDFs. This isolates
future-plan inode behavior; it does **not** rerun the 8M candidate join or import
8M rows into the separate exact PDF database. Full discovery/classification/import
behavior is covered by the production planner in the rolling/restart/parity tests.

| Metric | Small corrected build | Large corrected build |
|---|---:|---:|
| Logical units / actual plan documents | 1,000 / 100,000 | 80,000 / 8,000,000 |
| Files | 8 | 8 |
| Directories, including root | 2 | 2 |
| Total entries | **10** | **10** |
| Physical unit directories | **0** | **0** |
| Locator DB bytes | 126,976 | 9,236,480 |
| Generation pack bytes | 5,559,392 | 444,906,417 |
| Total logical bytes, including IDs/delta | 15,787,612 | 1,262,144,146 |
| Allocated bytes | 15,992,832 | 1,262,487,552 |
| Peak process RSS | 32.00 MiB | **40.73 MiB** |
| Build and verification seconds | 4.911 | 373.638 |
| Three indexed unit reads | 0.01176 s | 0.01160 s |

Jobs **6352267_0** (container `6352268`) and **6352267_1** (container
`6352267`) completed on `ib12be-005`. Evidence: `scale-small-verified-result.json`
and `scale-verified-result.json`. These measurements include the persistent plan
lock and generation/admission files; neither build creates a `units/` directory.

Three widely separated unit plans are read by offset after each build, with no
new files or directories. Locator integrity and unit/document counts are verified.
The unit count increases 80-fold while filesystem entry count stays constant.
Shared exact-index bytes, discovery shards and optional rejection files would add
the same existing generation/shard-level entries in a complete production run.

The first scale harness finished the 8M payload build but failed its constant-entry
assertion because it omitted the production wrapper's persistent plan-lock inode.
A small follow-up harness initially attempted to recreate the lock-created root.
Both harness errors were fixed. Original failed logs are retained; the accepted
results above are from fresh corrected builds, including the plan lock from the
start. No product change was required by either harness failure.

## Rolling plateau, freeze and resume

Job **6352255_2** (container job `6352258`), `ib12be-010`, ran the full production
planner for **1,000 logical units**, with one synthetic document per unit and
limits `max_open_units=3`, `max_uncompacted_units=5`. It continuously materialized,
recorded terminal invalid-input simulations, called the existing commit path,
compacted through the real Q3D eligibility/authority path and reclaimed.

The physical directory peak was **5**, with **2,988 recorded samples**; it never
approached 1,000. The open-work freeze stopped at three physical/open units with
`active_work_budget/open_units`. Processing and retiring those units allowed two
more to reach the Q3D backlog ceiling. Freezing compaction stopped the sixth with
`control_state_high_water` at five. Ten repeated blocked admissions left files,
directories and bytes unchanged. Reclamation resumed progress through all units.
Final physical unit count was zero; compact authority contained all 1,000 units.
Final root: **14 files, 7 directories, 21 entries**, 2,347,481 logical bytes;
peak RSS **58.81 MiB**, elapsed **209.795 s**. The invalid-input simulations retain
required exception provenance in database rows; they do not simulate OCR quality.

Evidence: `rolling-result.json` and `rolling-series.json`. Focused tests separately
prove active-document capacity blocks new directories, without reserving an entire
unit's documents, and direct journal/lease callers cannot bypass that limit.

## Restart and SIGKILL

Clean CPU job **6352261_3** (container `6352262`), `ib12be-005`, planned **10,000
units** through the production discovery planner. It compacted the first three,
left unit 3 running with its journal intact, and SIGKILLed a spawned materializer
for unit 4 **after plan rename and before locator commit**. It then removed the
synthetic discovery shard and restarted from durable generation state.

- Completed units 0–2 were not recreated.
- Unit 3's running state and extracted-stage evidence survived.
- The next assignment remained unit 4 with exactly the expected ordered plan.
- Its interrupted marker/intent recovered through existing resource ownership.
- **9,995 future units remained logical**, with just **two physical directories**.
- Restart required **0.0635 s**, without source discovery or a generation-wide map.
- Parent peak RSS was **56.98 MiB**.

The regression suite also SIGKILLs every materialization boundary: admission
reservation, locator intent, plan rename and locator advance. It checks exact
membership/visibility and deterministic continuation after each restart.
Evidence: `restart-verified-result.json`; earlier successful corroboration remains.

## S1 / Q2 / Q3 parity

Clean CPU job **6352261_4** (container `6352261`), `ib12be-010`, compared the pristine
eager Q3C module with the full lazy planner. Input fixtures were read only:

| Fixture | Generations and logical documents | Result |
|---|---|---|
| S1 dev1 real WARC/ZIP discovery | 21 PDFs | Exact IDs, assignments, ordering, sources, plan gzip bytes and delta |
| Q3 S1 scale1 multigeneration discovery | 1,416; 378; 125, including 104 earlier-generation duplicates in generation 3 | Exact new/duplicate first ownership and generation deltas |
| Q2 preserved CanonicalDocument provenance | 70 unique identities from 73 real publication rows | Exact sources, assignment and member bytes |

The comparison also applied identical failure and pending-retry journal transitions
and required exact state/attempt equality. Existing compact retry tests continue
to cover reopening, sparse ordered provenance, retry chains and model counters.
No OCR, model request, CanonicalDocument schema, training-text policy, publication
policy or exact-index algorithm changed.

The unchanged Q3C publisher sealed identical real Q2 rows with the parity-proven
unit IDs in eager and lazy variants. **Documents/provenance/asset-index Parquet and
asset TAR hashes all match exactly.** CanonicalDocument and training text remain
identical; all 73 real rows and source/image bytes were retained. RSS **334.21 MiB**,
elapsed **9.277 s**, including publication and its real fixture data.
Evidence: `parity-verified-result.json` records the four final artifact SHA-256s.
An earlier parity harness omitted the provenance descriptor; only the test fixture
was corrected. The successful clean run supersedes that failed attempt.

## Verification, changed files and limitations

**308 tests passed in 116.350 s**: 255 production regressions, 39 approved Q3D tests
and 14 lazy-plan tests. All affected planner/visibility checks now distinguish
logical inspection from admitted physical work while preserving their semantic
assertions. Final `git diff --check` passed. All 13 affected Python files compiled
with outputs directed to `/tmp`; existing CPU/model launchers passed `bash -n`.
No new model invocation or source-archive write was part of this follow-up.

The follow-up touched **19 files** compared with the approved source hashes:
six production modules plus documentation, tests and validation scripts.
`control_state.py` is byte-for-byte unchanged. Because the approved Q3D work
is still uncommitted, the table below inventories the **entire 21-file Q3D
diff against production HEAD**, including that earlier implementation.

| File | Added lines | Removed lines |
|---|---:|---:|
| `README.md` | 17 | 4 |
| `docs/q3d-control-state-compaction.md` | 465 | 0 |
| `docs/q3d-lazy-unit-materialization.md` | 335 | 0 |
| `docs/q3d-production-audit.md` | 63 | 0 |
| `docs/storage-layout.md` | 24 | 3 |
| `scripts/text-extraction/document-routing/final/control_state.py` | 465 | 0 |
| `scripts/text-extraction/document-routing/final/generation_plan.py` | 317 | 0 |
| `scripts/text-extraction/document-routing/final/q3c_validate.py` | 5 | 5 |
| `scripts/text-extraction/document-routing/final/q3d_cross_host_validate.py` | 119 | 0 |
| `scripts/text-extraction/document-routing/final/q3d_lazy_validate.py` | 283 | 0 |
| `scripts/text-extraction/document-routing/final/q3d_validate.py` | 305 | 0 |
| `scripts/text-extraction/document-routing/final/resource_admission.py` | 41 | 9 |
| `scripts/text-extraction/document-routing/final/test_generation_plan.py` | 213 | 0 |
| `scripts/text-extraction/document-routing/final/test_q3c_bounded.py` | 11 | 19 |
| `scripts/text-extraction/document-routing/final/test_s1_pipeline.py` | 3 | 3 |
| `scripts/text-extraction/document-routing/final/test_unit_compaction.py` | 625 | 0 |
| `scripts/text-extraction/document-routing/final/unit_compaction.py` | 583 | 0 |
| `scripts/text-extraction/document-routing/final/unit_runner.py` | 7 | 0 |
| `scripts/text-extraction/document-routing/final/warc_pipeline.py` | 114 | 22 |
| `scripts/text-extraction/document-routing/final/work_units.py` | 103 | 48 |
| `slurm/README.md` | 29 | 1 |

Total: **4,127 added / 114 removed lines**.

Remaining limits:

- Existing eager generations are supported but are not automatically migrated;
  their already-created future directories still exist until processed/reclaimed.
  The bounded future-plan guarantee applies to new packed generations.
- Packed plan payloads, generation deltas, discovery and exact-index **bytes** grow
  with the corpus. This fix bounds entries, not retained provenance bytes. Packs
  retain successful historical membership/source data; they are not vacuumed per
  completed unit.
- Initial planning still performs Q3C's full disk-backed discovery classification.
  Once its manifest is durable, admission/restart uses indexed member locators.
- Public manifest consumers must use `unit_ids` or the CLI `units` command rather
  than treating the new compact range descriptor as a JSON array. Legacy arrays
  remain supported. The Slurm instructions and existing Q3C validator are updated.
- Partial/corrupt materialization is an admitted recovery item. It consumes the
  existing bounded window until repaired/retried; later work is not admitted past
  resource/control limits to hide that error.
- GPFS must retain the coherent cross-host POSIX locking validated in Q3C/Q3D.
  New locator mutations use that same plan ownership; there is no new lock type.

All evidence is under the fresh authorized root
`/gpfs/fs7/ssc/ssc_dsai/.cache/project2-q3d-validation/lazy-20261013/`.

**Recommendation: Q3D is ready to commit after review.** The completed-history
architecture is preserved and the remaining future-unit inode gap is closed for
new generations. All requested acceptance checks passed. No commit or push was
performed; this recommendation does not initiate either action.
