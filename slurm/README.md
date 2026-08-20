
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
