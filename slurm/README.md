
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
