
# SLURM Jobs

Run all submission commands from the repository root on the configured SSC
cluster. The scripts contain cluster-specific accounts, container images,
paths, and Conda interpreters. Source `$HOME/shared_cache_env.sh` before manual
Docling or Granite commands; Docling requires `DOCLING_ARTIFACTS_PATH`.

## Active jobs

- `final/` runs one PDF through CPU inspection/extraction, conditional GPU
  chart processing, and finalization.
- `warc-pilot/` runs validated PDF manifests as corresponding SLURM arrays.
- `benchmarks/` contains CPU-allocation experiments.
- `evaluation/` submits the controlled legacy regression workflow.
- `unified/` supports the earlier implementation and remains because the
  evaluator still consumes `outputs/unified/eval_*`.

Use `slurm/final/submit_final_pipeline.sh` for the active single-PDF pipeline
and `slurm/warc-pilot/submit_warc_pilot_arrays.sh` for the validated pilot.

## Single-PDF GPU targets

The single-PDF submitter keeps CPU extraction, GPU processing, and finalization
on one cluster and connects them with `afterok` dependencies. V100 on GPSC5 is
the default:

```bash
bash slurm/final/submit_final_pipeline.sh /path/to/document.pdf run_name
```

Select A100 on GPSC7 explicitly:

```bash
GPU_TARGET=a100 \
bash slurm/final/submit_final_pipeline.sh \
  /path/to/chart-bearing.pdf \
  a100_chart_test
```

The submitter prints the three job IDs and an exact `sacct` command for timing.
A successful final run contains `source.pdf`, `combined_result.md`,
`document_result.json`, and `run_summary.json` with `pipeline_complete` set to
true.

## GPSC7 A100 environment test

Create the ignored log folder before submitting because SLURM opens the output
files before the job script starts:

```bash
mkdir -p logs/final
sbatch -M gpsc7 slurm/final/test_a100_environment.sh
```

After the job finishes, inspect the matching output and error files under
`logs/final/`. A successful run reports the driver, PyTorch, Transformers,
CUDA runtime, A100 device details, and a passed CUDA tensor calculation.

## Four-cluster 100-record experiment

The historical `picture_scale_100_v2` batch contained 100 source records. One
payload lacked a PDF signature, so validation submitted 99 PDFs. Reconstruct
the ordered valid portion without modifying the historical outputs:

```bash
MANIFEST_ROOT="$PWD/outputs/reconstructed-manifests"
mkdir -m 700 -p "$MANIFEST_ROOT"

for index in $(seq -f '%06g' 1 99)
do
  manifest=$(find outputs/final -maxdepth 2 \
    -path "*/picture_scale_100_v2_${index}_*/routing_manifest.json" \
    -print -quit)
  test -n "$manifest"
  jq -r '.source_pdf | split("/")[-1]' "$manifest"
done > "$MANIFEST_ROOT/picture_scale_100_v2_records.txt"
```

Append the exact historical invalid filename as record 100. Do not substitute
a different valid PDF because the validation exclusion is part of the test:

```bash
INVALID_PDF_NAME="replace-with-the-historical-invalid-filename.pdf"
test -f "$PWD/local-data/warc-pdfs-20k/pdfs/$INVALID_PDF_NAME"
printf '%s\n' "$INVALID_PDF_NAME" \
  >> "$MANIFEST_ROOT/picture_scale_100_v2_records.txt"
```

Submit with a new prefix. The submitter validates all 100 records, distributes
the 99 valid PDFs round-robin across GPSC5 through GPSC8, and starts a GPSC5
coordinator:

```bash
PDF_ROOT="$PWD/local-data/warc-pdfs-20k/pdfs" \
SOURCE_PDF_LIST="$MANIFEST_ROOT/picture_scale_100_v2_records.txt" \
RUN_PREFIX="multicluster_100_v1_20260820" \
bash slurm/scale-experiment/submit_multicluster_experiment.sh
```

Cross-cluster SLURM dependencies are not assumed. CPU, GPU, and finalization
workers write atomic status files under the experiment root. The coordinator
waits for those markers, sends Granite shards to GPSC5 V100 and GPSC7 A100
workers in the 12:48 hardware ratio, then distributes finalization across all
four CPU clusters.

The coordinator uses one 28-hour deadline within its 30-hour allocation. At
the deadline, missing markers are recorded as failures and a partial report is
still produced. Submission failures are also recorded; if the coordinator
itself cannot be submitted, the submitter prints exact commands for cancelling
only the CPU jobs accepted by that invocation.

The completed experiment writes:

```text
outputs/scale-manifests/<run-prefix>/multicluster_documents.csv
outputs/scale-manifests/<run-prefix>/multicluster_summary.json
```

The summary separates original, valid, excluded, failed, and complete counts.
It also reports cluster distribution, makespan, PDFs per hour, median runtime,
and p95 runtime. Existing `picture_scale_100_v2_*` outputs are never reused or
overwritten.

## Stage 1 CPU benchmark

Test corpus:       24 PDFs
Configurations:    2, 3, 4 CPUs/PDF
Memory:            7 GB/PDF
Output logic:      unchanged

Selected active allocation: 2 CPUs and 7 GB per PDF.

This configuration had the highest projected throughput under the fixed
24-core benchmark budget, the lowest CPU-core cost per PDF, and completed all
24 samples. Peak observed memory was approximately 5.2 GiB.

The earlier 16 GB request effectively allocated five CPUs because memory is
coupled to CPU allocation on the SSC `standard` partition. The current setting
is benchmark-derived, not a guarantee for unusually large documents; a
higher-memory retry route is still needed.
