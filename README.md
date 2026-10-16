# Project 2: PDF Extraction and Document Routing

This repository extracts training-quality content from Government of Canada
PDFs recovered from WARC/ARC web archives. It handles born-digital text,
image-only scans, tables, interactive and flattened forms, charts,
photographs, maps, formulas, and files mislabelled as PDFs, in English and
French.

Project 2 is the PDF-extraction component of the larger CanAI workflow.
Corpus-wide archive cataloguing belongs to Project 1; the documents produced
here feed Project 3 (RAG versus long-context question answering).

## Production architecture

```text
immutable WARC/ARC archives (opened O_RDONLY, never written)
  -> discovery: byte-sniffed PDF and ZIP payloads, exact SHA-256 per PDF
  -> planning: exact deduplication + full provenance, deterministic work units
  -> CPU stage: PyMuPDF inspection, Docling extraction, OCR/table/form routing
  -> model stage: batched Chandra OCR 2 pages and Granite Vision pictures (vLLM)
  -> commit: CanonicalDocument assembly + validation
             -> Parquet document segment + TAR asset segment, verified
             -> journal "complete" -> scratch deleted
  -> publish: ~25k-document Parquet/TAR dataset shards
  -> compact: durable unit summaries and sparse exceptions; reclaim legacy control files
```

* One Parquet row per PDF (`document_id` = SHA-256 of the exact PDF bytes),
  holding the full CanonicalDocument, its training text, tiered coverage, legacy completion status,
  and every source occurrence (archive, offset, record ID, URL, ZIP member).
* Retained photographs, charts, and maps are stored once in TAR shards as
  content-addressed `images/<sha256>.<ext>` members.
* Work-unit state is a compressed plan, an append-only fsync'd journal, leases
  with dead-owner takeover, batched model task/result JSONL, segment
  manifests, and a commit record. There are no per-PDF marker files and no
  per-successful-document control database rows. Fully terminal, durably
  published units move into `control/state.sqlite`; failures retain ordered
  source locators and retry counters. Automatic compaction and a configurable
  backlog high-water bound completed history (see [compaction operations](docs/q3d-control-state-compaction.md)).
  Exact PDF/image membership uses bounded SQLite
  indexes under the run/dataset root; final publication streams independent
  row groups and TAR buffers (see [index/publication operations](docs/q3c-bounded-index-publication.md)).

## Code

`scripts/text-extraction/document-routing/final/`:

| Module | Role |
|---|---|
| `warc_pipeline.py` | CLI: `discover`, `plan`, `cpu`, `models`, `commit`, `publish`, `compact`, `retry`, `status`, `heartbeat`, `admission`, `units` |
| `pipeline_refill.py` | Bounded, resubmittable CPU/model/downstream lanes using the production CLI |
| `warc_sources.py` | Read-only archive scanning, payload sniffing, safe ZIP members, materialization |
| `work_units.py`, `generation_plan.py` | Disk-backed deterministic planning, admitted lazy unit plans, journal, leases |
| `control_state.py`, `unit_compaction.py` | Legacy/compact historical state, sparse retry provenance, safe reclamation |
| `resource_admission.py`, `resource_accounting.py`, `posix_locks.py` | Durable claims/capacity, scoped artifact reservations and cross-host ownership |
| `exact_hash_index.py` | Binary exact-hash indexes and publisher ownership |
| `publication_manifest.py` | Streaming legacy/current publication metadata |
| `unit_runner.py`, `cpu_scheduler.py` | Persistent CPU slots across units; model/commit stages and per-document claim authority |
| `dataset_output.py` | Parquet/TAR schemas, segment writing/verification, shard publishing |
| `inspection.py`, `pipeline.py`, `ocr_routing.py`, `forms.py`, `text_quality.py` | Per-document extraction and routing |
| `chandra_worker.py`, `vision.py` | Chandra and Granite endpoint clients and output validation |
| `document_assembly.py`, `canonical_document.py`, `canonical_training.py` | CanonicalDocument assembly, validation, training text |
| `common.py` | Shared file, language, and schema helpers |

Slurm launchers are in `slurm/` (see `slurm/README.md`). Extraction module notes are in the `final/README.md`; content policy is in
`docs/pdf-content-retention-policy.md`; storage roots are in
`docs/storage-layout.md`.

## Environments

Pre-built Conda environments under `/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000`:

* `canai-rag`: CLI, discovery, planning, inspection, commit, publish, tests.
* `canai-docling`: Docling extraction worker subprocesses.
* `canai-chandra-ocr2`: Chandra vLLM server and client.
* `canai-qwen3-vl`: Granite client (the Granite vLLM server uses its own launcher).

Source `$HOME/shared_cache_env.sh` first; `DOCLING_ARTIFACTS_PATH` is required.

## Tests

```bash
source "$HOME/shared_cache_env.sh"
umask 0077
cd scripts/text-extraction/document-routing/final
/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python -m unittest test_s1_pipeline
/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python -m unittest discover -p 'test_*.py'
```

## Known limitations and deferred work

* Unreadable PDFs are reported as `extraction_failure` rather than `invalid_input`.
* `models --retry-failed` retries content failures as well as infrastructure failures.
* Work units are sized by document count; a slow member can delay whole-unit
  publication and retain staging after its siblings release processing slots.
* Bounded CPU/model/downstream refill is supported; see `docs/bounded-pipeline-refill.md`.
* Small shards produced by reopened units are not compacted.
* Legacy assembly marks a chart with rejected CSV as `missing`. Q2 separately
  preserves validated descriptions, structured-data outcomes and conservative
  core coverage; see [content coverage](docs/content-coverage.md).
* Page-selective OCR for mixed digital/scanned documents, degraded scans,
  handwriting, and borderless multi-page tables remain difficult.

New generation plans retain future units in a compact generation pack/index.
`warc_pipeline.py units --generation N` streams logical IDs; CPU workers create
unit directories only after admission. See the
[lazy materialization operations](docs/q3d-lazy-unit-materialization.md).
