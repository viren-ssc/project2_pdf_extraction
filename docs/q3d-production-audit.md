# Q3D production state audit

Baseline: production master b9318548c209617da5a312f4d29d453714d203b4 contains
Q3C dd9002cad86673b3d5762af2665ee61f8716eaa0. Clean before tests and branch
creation; 255 tests pass in 79.474 seconds using canai-rag, shared_cache_env.sh,
and umask 0077. canai-docling lacks pyarrow; the first rag attempt used an
incompatible umask and failed two owner-only output tests. No code fixes were
needed. Branch: q3d-control-state-compaction. No commit or push authorized.

The table records actual readers/writers in final/, rather than inferred
artifact names. 'Published' means all required segments have crossed the
manifest, final-file, exact-index and admission boundaries, with no active
reservations, leases or scratch. Useful exception state is moved, not discarded.

| Artifact | Writer/owner | Readers and purpose | Active/retry need | After durable publication | Replacement and safe condition |
|---|---|---|---|---|---|
| units/U/plan.jsonl.gz | work_units._plan_generation, DurableGzip | WorkUnit.documents/workable/summary; unit_runner CPU/model/commit; command_retry; sync_pdf_index legacy reconstruction | Membership and every ordered source occurrence, duplicate owner | Successful/duplicate provenance is in dataset provenance/CanonicalDocument; failures still need all locators | Compact summary defaults, sparse exceptions and streamed source rows. Q3C generation hash delta must exist for original units before deleting the plan; otherwise skip |
| units/U/.q3c-planning.json | _plan_generation before rename | list_units visibility; discard_incomplete_plan; planning restart | Incomplete plan visibility | Not needed after manifest/index import and marker removal | Require no incomplete marker; preserve generation manifest/hash delta |
| units/U/journal.jsonl | WorkUnit.record_many/event, CPU/model/commit/retry | WorkUnit.states computes latest entries AND accumulated failure counts; pdf_status; all stage decisions; status | Exact attempts, failure classification/reason, retry_base evidence | Successful completion default; operational exceptions retained. Model quality evidence already appears in Q2 coverage | Compact unit state counts + sparse latest exception with failure count; published output remains success evidence |
| scratch/U/D inspection, source PDF, control/output files | _materialize_and_inspect, extract_worker, model task runners | CPU resume, append_model_tasks, assemble_document | Required until verified segment or terminal commit cleanup | Q3B already deletes per document after verified segment; _write_commit deletes terminal scratch | Q3D refuses ANY remaining scratch; never deletes it to manufacture eligibility |
| models/chandra.tasks.jsonl, granite.tasks.jsonl | append_model_tasks | run_models, run_commit readiness; _reopen_model_tasks; Admission.snapshot | Pending model task grouping | Complete docs skip model resurrection. Failed docs restart CPU after scratch deletion, regenerating tasks | Refuse unresolved tasks for successful docs; preserve retry attempt counters for exception tasks without image/quality payloads; fresh bounded retry item regenerates tasks |
| models/*.results.jsonl | run_models, _reopen_model_tasks | _model_results; run_commit finality/assembly; status task telemetry | final flag, attempts/retry_base, assembly quality | Coverage/CanonicalDocument carries successful quality evidence; exception attempt policy must survive | Sparse exception task-attempt metadata; no duplicate quality/output payload |
| lease.json, lease-chandra.json, lease-granite.json | UnitLease._create, heartbeat | UnitLease.acquire/release; owner_is_alive; Admission._retirable | Unit commit/retry/model ownership | Normally deleted on release | Refuse any extant lease, including ambiguous/stale ownership; do not guess based on complete marker |
| segments/seg-N.json | write_segment then run_commit duplicate_ids update | _reconcile_segments; run_commit numbering; command_publish; segment_metadata; Admission.release/retire | Segment verification and restart; numbering across reopen | Redundant for successful unit after every segment published, data removed and exact image import sealed | Compact coarse summary of publication shard/segment locators. Published manifest retains visibility; new bounded retry unit has its own segment namespace |
| segments/seg-N.parquet, .provenance.parquet, .tar | write_segment | publish_shard; reconciliation before journal | Unpublished data | command_publish/_delete_segment_data removes after manifest/index/cursor durability | Q3D refuses any remaining staged data or unexpected/partial entries; never removes unpublished data |
| commit.json | unit_runner._write_commit | is_committed; command_publish; Admission._retirable/release_terminal; retry | Terminal boundary, segment list, failure provenance | Latest counts and exception states still operationally useful | Compact summary + sparse exception/provenance; skip commit failure sources while reading because plan sources are canonical |
| commit.prev.json | command_retry os.replace | _first_commit legacy manifest conversion; run_commit numbering | Reopen historical numbering | Published manifest segment keys remain authoritative | Compact coarse publication relationships; require manifest has explicit segments before reclaim |
| admission-retired.json | Admission.retire | No production reader; evidence for debugging | None | Redundant retirement evidence | Compact cleanup progress + admission aggregate retirement count; no tombstone file |
| admission.json, .admission.lock | Admission.locked/_atomic | All Q3B writers, claims, census/status | Bounded active reservations, ownership, publication cursor | Run-level control, not a per-unit forest | Keep. Remove unit entry only after authoritative compact transaction; no active reservation allowed |
| plan/generation-N.json, .ids, .hashes, rejected.jsonl.gz | _plan_generation | generation restart/visibility; sync_pdf_index, pdf_delta_records; shard-reuse check | Discovery/planning/index reconstruction | Required immutable generation evidence | Keep ALL generation-level files. Validate hash delta/import before reclaiming original unit plans |
| plan/pdf-exact.sqlite, plan/.publisher.lock | sync_pdf_index, ExactHashIndex, dataset_lock | planner historical membership; pdf_status resolution | First-owner semantics, planned vs processing status | Still required | Keep unchanged; source of successful original-document membership |
| dataset/published.json | _publish | load_publication_manifest; publisher recovery; admission cursor; image imports | Output visibility | Authoritative final publication | Keep byte-identical during maintenance compaction |
| dataset/indexes/images.sqlite, dataset/.publisher.lock | sync_image_index, publish_shard, dataset_lock | asset exact membership, publisher ownership/recovery | Exact SHA first owner | Required historical image reuse | Keep unchanged (actual production filename is images.sqlite, not proposed image-exact.sqlite) |
| dataset documents/provenance Parquet, TAR + asset-index Parquet | _publish_shard | dataset consumers, image reconstruction, provenance and canonical rows | Final dataset | Authoritative successful document/quality/provenance | Never delete or rewrite |
| q3c-staging/plan-*, publish-* | Q3C planner/publisher | recover/discard_incomplete_plan, _command_publish, admission census | Interrupted private transactions | Existing owners delete after durable publication | Keep Q3C cleanup architecture; Q3D skips ambiguous publication/index state |
| discovery shards + archive_done | discover_into_shard | discovery restart; plan_generation | Immutable candidate history, source occurrence ordering | Generation-level provenance/discovery | Keep; never touch source archives or create sidecars |

Measured read-only completed-unit footprint (staged data may remain in some older
validation runs, so these are observed layouts, not all reclaimable units):

| Root | Completed units | Files | Directories | Logical bytes | Allocated file bytes |
|---|---:|---:|---:|---:|---:|
| project2-s1/scale1 | 22 | 156 | 50 | 27,425,638 | 38,541,824 |
| project2-s1/c2parity | 1 | 11 | 3 | 859,913 | 1,574,912 |
| project2-q3b-rolling-validation/final-code-smoke | 3 | 22 | 9 | 13,415 | 11,264 |
| project2-q3b-rolling-validation/unit-gated-benchmark-final | 3 | 28 | 9 | 33,086 | 144,896 |
| project2-q3c-validation/followup/cross-host-final/normal | 1 | 7 | 2 | 4,895 | 3,584 |

S1 scale1 categories: 22 plans, 22 journals, 22 commits, 78 batched model files,
8 segment files, 4 previous commits. 206 entries/22 units = 9.36 entries/unit;
80k equivalent = about 749k entries. The 14-entry c2parity example projects to
1.12M; actual staged-vs-final differences prevent claiming one universal ratio.
Q3B final-code-smoke is 10.33 entries/unit; unit-gated-benchmark-final is 12.33.

Commissioning default: 1,000 uncompacted/open control tickets, versus the existing
200-open-unit emergency ceiling and 200k temporary-entry budget. At measured
9–14 entries/unit this is 9k–14k terminal entries (roughly 5–7% of that budget),
with room above a 25k shard's ~250 100-PDF units. Tickets include open units and
cleanup-pending compact records, preventing in-flight work from overshooting the
limit after a compactor freeze. This is a configurable commissioning limit,
not a claim about a separately established filesystem quota. Unprocessed Q3C
plans, discovery, generations, logs, final shards and exact indexes are outside
this completed-history bound. The [lazy planning follow-up](q3d-lazy-unit-materialization.md) extends the bound to future units in newly planned generations.
