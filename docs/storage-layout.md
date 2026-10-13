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
  admission.json                          bounded document reservations, open-unit/staging ownership, telemetry
  .admission.lock                        cross-node POSIX resource lock
  publish.lease.json                     exclusive publisher (while active)
  discovery/<label>/<archive dir>.jsonl     candidates + archive_done lines (append-only)
  plan/generation-NNNN.{json,ids,rejected.jsonl.gz}
  units/gNNNN-uNNNNN/
    plan.jsonl.gz                           documents and all their sources
    journal.jsonl                           append-only per-document states
    lease.json, lease-<model>.json          present only while a worker owns it
    models/{chandra,granite}.{tasks,results}.jsonl
    segments/seg-NNNNN.json                 kept; data files deleted after publish
    commit.json                             written once every document is terminal
  scratch/<unit>/<document_id>/             temporary run folder, deleted after commit
  services/<model>-<job>/                   vLLM logs and endpoint.ready
  dataset/
    documents/part-NNNNN.parquet            one row per PDF
    provenance/part-NNNNN.parquet           one row per source occurrence
    assets/part-NNNNN.{tar,index.parquet}   content-addressed images
    published.json
```

Scratch is shared GPFS because CPU, model and commit stages run in different
jobs. Temporary density varies greatly with pages/tasks; the historical 160–210
entries/PDF heuristic is not an upper bound. Persistent admission and guarded
artifact writes now bound the active working set through verified publication
and cleanup. See [active-work-admission.md](active-work-admission.md).
