# Project 2 storage layout

Inputs, dataset roots, and caches live on GPFS, never below the repository in
HOME. The source repository and small Slurm logs stay under HOME.

* Source archives (read-only): `/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_*`
* Dataset roots: one directory per run, e.g.
  `/gpfs/fs7/ssc/ssc_dsai/.cache/project2-dataset/<run>`
* Environments and model caches: `/gpfs/fs7/ssc/ssc_dsai/.cache/{envs,huggingface,docling,vllm}`

## Dataset root

```text
<root>/
  admission.json                          bounded claims, open units, materialization intents, durable progress
  .admission.lock                        cross-node POSIX resource lock
  control/state.sqlite                    durable compact summaries + sparse exceptions/sources/attempts
  control/.{compact,state}.lock           persistent cross-host POSIX record-lock inodes
  control/.materialize-NNN.lock           256 fixed materializer ownership stripes
  control/.artifact-NNN.lock              256 fixed artifact ownership stripes
  discovery/<label>/<archive dir>.jsonl     candidates + archive_done lines (append-only)
  plan/generation-NNNN.{json,ids,hashes,rejected.jsonl.gz}
  plan/generation-NNNN.plans.gz            immutable packed gzip unit plans
  plan/generation-NNNN.locators.sqlite     bounded-cache byte offsets and visibility phases
  plan/pdf-exact.sqlite                   rebuildable exact PDF membership
  plan/.publisher.lock                   cross-host planning/index ownership
  units/gNNNN-uNNNNN/
    plan.jsonl.gz                           documents and all their sources
    journal.jsonl                           append-only per-document states
    lease.json, lease-<model>.json          present only while a worker owns it
    models/{chandra,granite}.{tasks,results}.jsonl
    segments/seg-NNNNN.json                 active history; reclaimed with unit after safe compaction
    commit.json                             written once every document is terminal
  scratch/<unit>/<document_id>/             temporary run folder, deleted after commit
  services/<model>-<job>/                   vLLM logs and endpoint.ready
  dataset/
    documents/part-NNNNN.parquet            one row per PDF
    provenance/part-NNNNN.parquet           one row per source occurrence
    assets/part-NNNNN.{tar,index.parquet}   content-addressed images
    published.json
    indexes/images.sqlite                 exact image membership
    .publisher.lock                       cross-host publication/index ownership
```

Scratch is shared GPFS because CPU, model and commit stages run in different
jobs. Temporary density varies greatly with pages/tasks; the historical 160–210
entries/PDF heuristic is not an upper bound. Persistent admission and guarded
artifact writes now bound the active working set through verified publication
and cleanup. See [active-work-admission.md](active-work-admission.md).

Fully published, terminal units are compacted automatically during publication.
Their unit directories disappear only after compact state is authoritative.
Successful PDF provenance and quality remain in the dataset; exceptions retain
ordered source rows and retry counters in compact state. Generation deltas,
publication manifests, exact indexes and final shards remain permanent.
See [compaction and maintenance](q3d-control-state-compaction.md).

Future units remain logical rows inside the generation locator index; planning
creates no future unit directories. Q3B reserves open/control capacity before
materializing one gzip member into `units/U/plan.jsonl.gz`. The existing rolling
PDF, publication and Q3D reclamation lifecycle then applies. The manifest stores
a numbered unit range, preserving every unit ID without a generation-wide array.
See [lazy generation planning](q3d-lazy-unit-materialization.md).

Materialization intents and locator-write reservations live in admission.json
until visibility and marker cleanup settle. `heartbeat` reads one durable
ledger version without worker locks or physical census; `status` adds bounded
unit/task observations. See [active work](active-work-admission.md).
