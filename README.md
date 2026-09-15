# Project 2: PDF Extraction and Document Routing

This repository develops and evaluates a bilingual English/French pipeline for extracting useful content from heterogeneous Government of Canada PDFs recovered from WARC archives. It handles born-digital text, image-only scans, tables, interactive and flattened forms, charts, mixed-layout pages, and files incorrectly labelled as PDFs. Misleading text layers are included in evaluation but are not yet detected reliably in every document.

The active implementation is `scripts/text-extraction/document-routing/final/pipeline.py` (pipeline version `final-2.2`). The longer experiment record and operational notes are in `scripts/text-extraction/document-routing/final/README.md`.

Project 2 is the PDF-extraction component of a larger CanAI workflow. General archive cataloguing, deduplication, and corpus-wide WARC curation belong to Project 1. This repository performs only the targeted WARC retrieval and payload validation needed to develop and evaluate PDF extraction. Its cleaned, provenance-preserving documents are intended to feed Project 3, which compares RAG with long-context question answering. Do not modify shared curation outputs in place.

## How the pipeline works

The pipeline is deliberately split across environments because its dependencies conflict and informative-picture processing requires a GPU:

1. **Inspect - PyMuPDF (`canai-rag`)**: saves native page text, detects scan candidates, and reads exact interactive form widgets.
2. **Extract - Docling (`canai-docling`)**: runs OCR when needed, exports document Markdown/JSON and canonical table CSVs, detects form-like structure, classifies pictures, and queues informative crops. Explicit logo and icon crops are not persisted.
3. **Pictures - Granite Vision (`canai-granite-v100`)**: processes chart-classified crops into source-language CSV and summaries, and photograph- and map-classified crops into grounded factual summaries. Map summaries preserve visible places, boundaries, symbols, legends, scales, orientation, and spatial relationships without inferring missing geography. Explicit logo and icon placeholders are removed, while unknown or unsupported pictures are retained for review.
4. **Selective page fallback - Chandra OCR 2 (`canai-chandra-ocr2`)**: records quality-based page selections in shadow mode by default. In enabled mode, it processes flattened scan forms, formula and handwriting pages, manual exceptions, failed Docling extractions, and ordinary pages rejected by a production Tesseract policy through a persistent vLLM service.
5. **Finalize - standard CPU environment**: merges stage outputs, renders CSV tables as stable embedded HTML, inserts reconstructed forms, charts, and photograph summaries near their source positions, and records completion and runtime metadata.

```text
PDF/WARC payload
  -> signature validation
  -> PyMuPDF inspection
  -> Docling OCR/layout/tables/forms/pictures
  -> Granite Vision for detected charts, photographs, and geographic maps
  -> optional Chandra fallback for selected difficult pages
  -> JSON + Markdown + CSV/HTML + provenance
```

Routing is evidence-based. Native widgets go to PyMuPDF; scanned pages use Tesseract through Docling; tables use TableFormer; and flattened forms use conservative schema-free generic parsing. A form is automatically prioritized by the selective Chandra router only when its page is also a scan candidate and it has no interactive widgets. Granite receives only Docling picture crops classified as charts, informative photographs, or geographic maps; it does not receive whole form pages. Uncertain content is preserved rather than guessed.

PyMuPDF is intentionally a fast inspector and special-case extractor, while Docling remains the primary layout-aware document representation. The project values reading order, headings, tables, and structure, not text presence alone.

Inspection records scan candidacy per page using the default threshold of 20 non-whitespace native characters. The document-level `document_is_scanned_candidate` flag becomes true only when every page is a candidate; that flag controls whether Docling/Tesseract forces full-page OCR. Per-page evidence remains in the routing manifest, but the active pipeline does not yet force OCR only on selected scanned pages within an otherwise digital document. This is why mixed digital/scanned PDFs remain an explicit improvement area.

Picture crops are produced by Docling rather than by custom bounding-box code. With page/picture image generation and picture classification enabled at `images_scale=2.0`, `picture.get_image(document)` returns the detected picture region. Charts, photographs, and maps are written to `picture_tasks.jsonl`; logos and icons are excluded. `chart_tasks.jsonl` remains as a chart-only compatibility file.

## Repository layout

- `scripts/text-extraction/document-routing/final/`: active consolidated pipeline and PDF-manifest validator.
- `scripts/text-extraction/document-routing/unified/`: earlier multi-script MVP retained for evaluation and history.
- `experiments/tesseract-hybrid/`: earlier PyMuPDF/Tesseract baseline retained for comparison.
- `scripts/evaluation/`: standard-library evaluator and ten-document controlled manifest.
- `scripts/warc-extraction/`: WARC scanning, PDF extraction, deduplication, and sample categorization.
- `slurm/`: single-PDF, array, benchmark, evaluation, and model-download jobs for the SSC cluster.
- `data/`: synthetic PDFs, UTF-8 truth text, routing fixtures, expected structured content, and WARC manifests.
- `samples/warc_pdf_samples/`: curated real archive samples grouped by document characteristic.

The root README is the project entry point. The README under `final/` contains
the detailed experiment record and cluster operating instructions. READMEs in
`unified/` and `experiments/` describe retained historical implementations and
must not be read as the current production workflow.

The [PDF content retention policy](docs/pdf-content-retention-policy.md)
defines which document elements should be kept, simplified, conditionally
retained, or discarded for downstream LLM training.

Generated `outputs/`, `logs/`, model caches, and benchmark results are intentionally not source artifacts.

## Requirements

The checked-in scripts assume the SSC SLURM filesystem and pre-existing Conda environments stored under `/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000`:

- `canai-rag`: PyMuPDF, Tesseract-related tooling, WARC dependencies.
- `canai-docling`: Docling 2.x, layout models, TableFormer, and Tesseract CLI integration.
- `canai-granite-v100`: PyTorch, Transformers, Pillow, and Granite Vision on a V100 GPU.
- `canai-qwen3-vl`: Qwen3-VL benchmark dependencies.
- `canai-chandra-ocr2`: Chandra OCR 2 benchmark dependencies.

Before using these environments, source `$HOME/shared_cache_env.sh`; `DOCLING_ARTIFACTS_PATH` is mandatory for Docling. Generated outputs and SLURM logs remain under this repository, while environments and model caches use GPFS to avoid the smaller VNAS user quota. Cluster account names, container images, absolute project paths, and Python locations are currently embedded in the SLURM scripts and must be adapted for another environment. There is no lockfile or automated installer in this repository.

When submitting any SLURM job, request a realistic walltime based on measured
runtimes from comparable jobs. Include model loading, server startup, warmup,
inference, and finalization in the estimate. Avoid excessive padding because
accurate requests can improve scheduling, but do not underestimate: SLURM can
terminate a job that reaches its time limit. Record the estimate and compare it
with the actual elapsed time after the job finishes.

## Run the active pipeline

From the repository root on the configured cluster:

```bash
bash slurm/final/submit_final_pipeline.sh path/to/input.pdf run_name
```

The submitter creates an `afterok` chain of CPU extraction, conditional GPU picture processing, and finalization. To inspect the stage interfaces without loading their heavy dependencies:

```bash
python scripts/text-extraction/document-routing/final/pipeline.py --help
python scripts/text-extraction/document-routing/final/pipeline.py inspect --help
python scripts/text-extraction/document-routing/final/pipeline.py extract --help
```

The Python entry point also exposes `granite-service`, which processes the same
validated picture tasks through an already-running OpenAI-compatible vLLM
endpoint. It is an execution variant of the Granite stage, not a separate
content route.

For a validated WARC sample batch:

```bash
bash slurm/warc-pilot/submit_warc_pilot_arrays.sh
```

The wrapper checks each payload for the literal `%PDF-` signature before submitting bounded CPU, GPU, and finalize arrays. The current benchmark-selected CPU allocation is 2 CPUs and 7 GB per PDF.

That allocation came from a controlled 24-PDF comparison at a fixed 24-core budget. Two CPUs per PDF produced the best projected throughput (about 134 PDFs/hour in that test) even though four CPUs reduced individual-document latency. On the SSC `standard` partition, memory is coupled to CPU allocation (`DefMemPerCPU=3604` MB); the former 16 GB request silently allocated five CPUs. Seven GB keeps the job at two CPUs and covered the observed sample peak of about 5.2 GiB. The multicluster recovery workflow now retries memory outliers through configurable 7, 14, and 28 GB tiers rather than raising the allocation for every PDF.

## Outputs

Each active run is written to `outputs/final/<run-name>/`. Important files are:

- `pymupdf_inspection.json`: native text, images, scan signals, widgets, and inspection timing.
- `document.md` / `document.json`: raw Docling exports retained for audit and evaluation.
- `routing_manifest.json`: per-page routes, languages, tables, pictures, and queued informative images.
- `routing_decisions.jsonl`: one auditable selective Chandra decision per page.
- `chandra_tasks.jsonl`: submitted Chandra page tasks; automatic and manually forced selections remain empty in shadow mode and are published only in enabled mode.
- `tables/*.csv`: authoritative table data; `tables/*.html` is the display representation.
- `forms/`: structured fields and readable form reconstructions.
- `charts/`: Granite data, summaries, and metadata for charts, photographs, and maps.
- `picture_tasks.jsonl`: typed chart, photograph, and map tasks for Granite.
- `combined_result.md`: user-facing document with inline tables, forms, charts, and photograph summaries.
- `training_text.md`: downstream-cleaned Markdown for LLM training preparation.
- `document_result.json`: complete machine-readable merged result.
- `run_summary.json`: counts, runtimes, placement statistics, and `pipeline_complete`.

`pipeline_complete: true` means required stages produced their expected artifacts; it is not a guarantee that every extracted value is correct.

## Evaluation and development checks

The repository does not use pytest or enforce a coverage threshold. Its main regression suite is a controlled ten-PDF routing sample covering digital/scanned text, tables, forms, charts, and mixed documents:

```bash
bash slurm/evaluation/submit_synthetic_evaluation.sh
sbatch slurm/evaluation/run_evaluation_summary.sh
```

The evaluator reports routing accuracy, word/character similarity, table cell accuracy, form-field accuracy, chart detection/data accuracy, and component runtimes. It currently evaluates the earlier `outputs/unified/eval_*` workflow, so do not assume it targets `outputs/final/` without adjusting its paths and manifest.

Evaluation should use three complementary tiers:

1. Controlled synthetic PDFs with exact ground truth for repeatable accuracy tests.
2. A smaller human-reviewed set of real WARC/GC PDFs for realistic layout and archive failure modes.
3. A larger unlabeled scale sample for throughput, memory, failure, and empty-output rates.

Preserve three distinct text representations when adding cleanup: exact `raw_extracted_text`, neutrally normalized evaluation text, and stronger downstream-cleaned text. Never improve the raw output before scoring it. Useful metrics include CER/WER or word/character similarity, completeness, reading order, structured table/form/chart accuracy, seconds per page, pages per hour, peak memory, failure rate, and downstream QA usefulness.

Useful lightweight checks are:

```bash
python -m compileall scripts experiments/tesseract-hybrid/scripts
python scripts/text-extraction/document-routing/final/validate_pdf_manifest.py --help
```

Never use ground-truth text as extraction input. Preserve raw outputs before cleanup, keep CSV as the canonical table format, and retain source WARC URI, record identifiers, hashes, archive-member names, errors, and routing decisions when extending production ingestion.

## Large-scale active workflow

The active workflow runs a 1,000-PDF experiment directly. It keeps eight
persistent A100 jobs: slots 0 through 3 run Chandra for page OCR, while slots 4
through 7 run Granite Vision for chart, photograph, and map crops. The controller
requires eight healthy services on distinct GPUs and seals their identities into
the queue binding before document work can use them.

```bash
SCALE_PDF_LIST=/path/to/scale-list.txt \
SCALE_PDF_ROOT=/path/to/scale-pdfs \
CPU_CONCURRENCY=unlimited \
RUN_FAMILY=direct_1000_run_name \
bash slurm/scale-experiment/submit_chandra_streaming_pipeline.sh
```

Use a new `RUN_FAMILY` for every experiment because service sessions, sealed
manifests, queues, and run folders are intentionally not overwritten. CPU attempts, GPU claims,
and finalization claims have bounded retries and durable status records. Node
failures rotate to another cluster, memory failures advance through configured
memory tiers, and timeouts advance through configured walltime tiers. One
terminal document failure does not block successful documents, but aggregate
success remains false unless every recoverable document completes its required
work. The final summary reports observed PDF and page throughput, CPU and
end-to-end latency percentiles, scheduler and GPU wait time, GPU service time,
finalization time, total makespan, and an 8,000,000-PDF projection. The
projection describes this workload and allocation only; it is not a general
production guarantee.

`submit_multicluster_experiment.sh` remains an internal phase submitter and a
historical direct worker-pool entry point. Do not use it directly for the active
split-service scale run.

## Current limitations

The system has controlled-test and small real-pilot evidence, not production-scale validation. Difficult cases remain: degraded or rotated scans, borderless and multi-page tables, handwriting, stamps, unusual bilingual forms, reliable page-selective OCR for mixed digital/scanned documents, plausible but incorrect hidden text, and archives containing multiple or extensionless PDFs. Form, chart, and photograph placement in Markdown is heuristic because flattened Markdown cannot preserve the PDF's full two-dimensional geometry.

The anticipated corpus may approach two million PDFs, so optimization work should measure whole-cluster throughput rather than isolated latency. The active scale workflow already has page-quality routing, persistent shared GPU queues, bounded task attempts, leased-claim recovery, per-document finalization, and higher-memory CPU retries. Remaining work includes calibrating Chandra before enabling automatic routing, improving page-selective OCR for mixed documents, reducing filesystem pressure, and obtaining a clean throughput benchmark without cluster failures or GPU-maintenance delays.

Surya remains a future research candidate. Chandra OCR 2 is now integrated as a selective page fallback, but automatic quality-gate decisions remain in shadow mode by default until calibration is complete. On selected pages, Chandra prose and equations are primary while block reconciliation reinserts authoritative Docling tables and picture anchors plus PyMuPDF widget values. Uncertain reconciliation is marked partial instead of silently discarding either source.
