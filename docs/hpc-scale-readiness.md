# HPC scale readiness runbook

Run all commands from the repository root on HPC after the approved branch is
committed, pushed, and pulled. Source the shared cache environment first:

```bash
source "$HOME/shared_cache_env.sh"
```

Do not reuse a `RUN_FAMILY`, experiment root, service session, or output folder.
Runs process every unique valid PDF that input preparation recovers from the
manifest; there is no document count to set. A launch stops only when input
preparation finds no valid PDFs.

## Canary

```bash
EXPERIMENT_PHASE=canary \
SCALE_PDF_LIST="$HOME/canai_projects/project2_pdf_extraction/data/evaluation/warc_pdfs_100_seed_202609.txt" \
SCALE_PDF_ROOT="$HOME/canai_projects/project2_pdf_extraction/local-data/warc-pdfs-20k/pdfs" \
RUN_FAMILY="final_canary_100_$(date +%Y%m%d_%H%M%S)" \
bash slurm/scale-experiment/submit_chandra_streaming_pipeline.sh
```

After the coordinator completes, generate the normal multicluster summary, then
run the independent canary gate:

```bash
python scripts/text-extraction/document-routing/final/scale_readiness_gate.py \
  canary \
  --experiment-root "$CANARY_EXPERIMENT_ROOT" \
  --output "$CANARY_EXPERIMENT_ROOT/canary_readiness.json"
```

Continue only when the command exits zero and `passed` is `true`.
The streaming controller also runs this gate automatically after a canary
coordinator completes.

## Persistent Docling experiment

Create an immutable JSONL job file with absolute `pdf` and `inspection_json`
paths. Run the same jobs in separate output roots under the `canai-docling`
environment:

```bash
python scripts/text-extraction/document-routing/final/docling_worker_experiment.py \
  --jobs-jsonl "$DOCLING_JOBS" --mode cold \
  --output-root "$EXPERIMENT_ROOT/docling-cold" \
  --report "$EXPERIMENT_ROOT/docling-cold.json"

python scripts/text-extraction/document-routing/final/docling_worker_experiment.py \
  --jobs-jsonl "$DOCLING_JOBS" --mode persistent \
  --output-root "$EXPERIMENT_ROOT/docling-persistent" \
  --report "$EXPERIMENT_ROOT/docling-persistent.json"
```

Compare successful documents and per-document runtime before enabling any
cross-document worker design in production. Persistent mode initializes at
most one digital and one forced-OCR converter in a sequential worker process.

## Matched baseline and optimized runs

Use the same immutable source manifest and PDF root for both runs. The baseline
must use commit `70b2348`, before initial resource grouping, node cooldowns,
duration-aware ordering, and converter reuse. Record `git rev-parse HEAD` with
each run. Use `REBALANCING_MODE=disabled` for both runs so the comparison changes
only the CPU scheduling and Docling behavior.

Baseline launch from commit `70b2348`:

```bash
SCALE_PDF_LIST="$SCALE_MANIFEST" \
SCALE_PDF_ROOT="$SCALE_PDF_ROOT" \
RUN_FAMILY="final_baseline_$(date +%Y%m%d_%H%M%S)" \
REBALANCING_MODE=disabled \
bash slurm/scale-experiment/submit_chandra_streaming_pipeline.sh
```

Optimized launch from the approved feature commit:

```bash
EXPERIMENT_PHASE=optimized \
SCALE_PDF_LIST="$SCALE_MANIFEST" \
SCALE_PDF_ROOT="$SCALE_PDF_ROOT" \
RUN_FAMILY="final_optimized_$(date +%Y%m%d_%H%M%S)" \
REBALANCING_MODE=disabled \
bash slurm/scale-experiment/submit_chandra_streaming_pipeline.sh
```

The comparison gate requires both runs to process the same number of valid PDFs,
which follows from using the same manifest and PDF root.

Failed PDFs are retried as soon as Slurm confirms their attempt ended; they do
not wait for the rest of the run. Memory, timeout, and extraction failures retry
immediately with their adjusted resources. Node, environment, and submission
failures wait 2, 10, then 30 minutes (`CPU_RETRY_BACKOFF_SECONDS`).

Run the existing controlled synthetic evaluation against both output sets. Keep
raw extraction, neutrally normalized evaluation, and downstream-cleaned text
separate. Pass the resulting `evaluation_results.json` files to the comparison:

```bash
python scripts/text-extraction/document-routing/final/scale_readiness_gate.py \
  compare \
  --baseline-root "$BASELINE_EXPERIMENT_ROOT" \
  --optimized-root "$OPTIMIZED_EXPERIMENT_ROOT" \
  --baseline-quality "$BASELINE_QUALITY/evaluation_results.json" \
  --optimized-quality "$OPTIMIZED_QUALITY/evaluation_results.json" \
  --output "$OPTIMIZED_EXPERIMENT_ROOT/scale_readiness.json"
```

The comparison requires identical `documents.jsonl` bytes, the same number of
valid documents in each run, complete queue accounting, no provenance violations, no
material success or quality regression, at least 95 percent of baseline
throughput, and CPU/GPU hours per completed PDF within 110 percent of baseline.
Only a zero exit status with `passed: true` authorizes a larger workload.

## Evidence to retain

- `resource_configuration.json` and the preparation manifests
- `multicluster_summary.json` and `multicluster_documents.csv`
- CPU attempt ledger, retry batches, node health snapshots, and scheduling scores
- GPU queue terminal records, worker records, and service telemetry
- controlled evaluation JSON and both readiness gate JSON files
- exact commits, model IDs, prompts, SLURM job IDs, clusters, and run roots

Do not commit generated outputs, model caches, or raw cluster logs.