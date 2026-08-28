# Qwen, Chandra, and Granite Vision benchmark

Before changing or submitting a worker, read
[`README_vllm_server_operations.md`](README_vllm_server_operations.md). Its
shared-cache, proxy-bypass, readiness, failure-preservation, and diagnostic
requirements apply to all three jobs.

This experiment has two tracks. They must not be combined into one speed
ranking.

## Common full-page transcription track

Qwen3-VL-8B, Chandra OCR 2, and Granite Vision 4.1 4B receive:

- the same manifest and PDF page;
- the same 200 DPI PyMuPDF render;
- the same client image resized to a 1,300,000-pixel budget;
- the same faithful-transcription prompt;
- a 4,096-token output limit;
- temperature zero;
- one request attempt with no model or HTTP retries;
- one request at a time on one A100 40 GB GPU;
- one excluded warm-up request.

The report validates the prepared image dimensions and SHA-256 value for every
page. It rejects a comparison when these values, page selections, prompt,
token limit, retry policy, manifest hash, expected model ID, or checkpoint
provenance differ. Every model must record a resolved checkpoint revision, and
Chandra must use the pinned revision declared by its benchmark runner.

The three models still use their compatible vLLM and native vision-processor
versions. This is recorded as a remaining runtime difference rather than
hidden. Qwen and Granite use the Qwen environment, whose vLLM version supports
Granite Vision. Chandra retains its dedicated environment because its pinned
stack is not compatible with the Qwen environment.

The official Granite model card identifies Granite Vision 4.1 4B as a compact
structured-document model for charts, tables, key-value extraction, and image
description. It documents native vLLM support beginning with vLLM 0.21 and a
4,096-token inference example:

```text
https://huggingface.co/ibm-granite/granite-vision-4.1-4b
```

## Granite-native chart track

The controlled chart and mixed pages also receive these Granite task tags:

```text
<chart2csv>
<chart2summary>
```

Those requests are recorded separately. A short chart summary must never make
Granite appear faster than a model that transcribed a complete page.
Native chart calls retain the production 1,024-token ceiling, while Granite's
common full-page transcription calls use the shared 4,096-token ceiling.

The controlled chart inputs are full pages, not Docling-detected crops. The
production pipeline continues to send only Docling's detected crop at
`images_scale=2.0`. Therefore, this experiment evaluates Granite's native task
behavior on known content but does not replace a production crop benchmark.

The runner also supports an `image_summary` native task for future labeled
photograph crops. The current controlled corpus has no human-reviewed
photograph fixture, so this run makes no photograph-quality claim.

## Quality evaluation

The ten controlled fixtures cover digital and scanned text, tables, forms,
charts, and mixed pages. The expected content file is read only by the offline
comparison after every model has finished. It is never passed to Qwen,
Chandra, Granite, a prompt, or a model server. The submission script passes its
path as a non-exported Granite-wrapper argument. The worker removes any
inherited `GROUND_TRUTH` environment variable before model preparation and
uses the saved argument only after inference has ended.

The automated report includes:

- expected visible-token recall;
- numeric-value recall;
- sequence similarity for the two controlled text pages;
- Granite chart-value and chart-summary proxies;
- truncation and conservative exact-line repetition;
- page-level pairwise model agreement.

The report records selected, quality-scored, and unscored request counts. A
missing or ambiguous ground-truth entry makes comparison validation fail.
Granite-native operational throughput still counts every request, including a
request that cannot be quality-scored.

Agreement and neutral recall metrics do not replace human review. Inspect
reading order, accents, proper nouns, table cells, form states, chart labels,
invented content, and summary grounding before choosing a model.

## Environments

Source the shared cache configuration before submission:

```bash
source "$HOME/shared_cache_env.sh"
```

The workers default to:

```text
/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-qwen3-vl/bin/python
/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2/bin/python
```

Granite uses the Qwen environment for vLLM serving. Confirm the required
packages before the first submission:

```bash
QWEN_PYTHON=/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-qwen3-vl/bin/python
CHANDRA_PYTHON=/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2/bin/python

"$QWEN_PYTHON" -c \
  'import fitz, openai, transformers, vllm; print(transformers.__version__, vllm.__version__)'

"$CHANDRA_PYTHON" -c \
  'import chandra, fitz, openai, vllm; print(vllm.__version__)'
```

The Granite model is resolved into the shared Hugging Face cache and its exact
checkpoint revision is written to `model_metadata.json` before offline mode is
enabled. No new Conda environment is created under the VNAS account.

## Controlled quality run

Run from the repository root on the HPC login node:

```bash
source "$HOME/shared_cache_env.sh"

export MAX_PAGES=10

bash slurm/benchmarks/submit_three_vision_model_benchmark.sh \
  data/evaluation/three_vision_models_controlled_pages.json \
  three_models_controlled_01 \
  data/evaluation/granite_native_tasks_controlled.json \
  data/document_routing_sample/ground_truth/expected_content.json
```

Ten-page runs request 30 minutes per model job unless `VISION_JOB_TIME` is set.
Qwen and Chandra are submitted independently. Granite starts after both finish
and then publishes the comparison report.

## Ninety-nine-page throughput run

Use the existing scale manifest. Do not pass a native task file or ground truth
for this unlabeled throughput run:

```bash
source "$HOME/shared_cache_env.sh"

export MAX_PAGES=99

bash slurm/benchmarks/submit_three_vision_model_benchmark.sh \
  outputs/qwen3-vl-manifests/scale_99_first_pages.json \
  three_models_scale_99_01
```

Runs larger than ten pages request one hour per model job by default. This is
based on the earlier 99-page Qwen and first-attempt Chandra measurements. Use
`VISION_JOB_TIME` only when pilot evidence supports a different estimate.

## Monitoring

The submission script prints all three job IDs. Monitor them together:

```bash
squeue -M gpsc7 -j QWEN_JOB,CHANDRA_JOB,GRANITE_JOB \
  -o "%.18i %.25j %.2t %.10M %.10l %.30R"
```

After completion, inspect allocation metrics:

```bash
sacct -M gpsc7 -j QWEN_JOB,CHANDRA_JOB,GRANITE_JOB \
  --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS,AllocTRES
```

If the Granite job is pending because one dependency is still active, inspect
the two OCR jobs first. The dependency uses `afterany`, so Granite still runs
and preserves its output even if one earlier model fails. In that case the
comparison exits nonzero and does not publish a valid three-model report. The
Granite wrapper then rewrites `run_metadata.json` with the comparison failure
exit code so its JSON status agrees with SLURM.

## Outputs

Generated results remain under the ignored output root:

```text
outputs/three-vision-models/<run-name>/
  vllm/
    model_metadata.json
    raw_results.jsonl
    run_metadata.json
    gpu_memory_samples_mib.txt
    vllm_server.log
  chandra_vllm/
    model_metadata.json
    raw_results.jsonl
    run_metadata.json
    gpu_memory_samples_mib.txt
    vllm_server.log
  granite_vllm/
    model_metadata.json
    raw_results.jsonl
    run_metadata.json
    gpu_memory_samples_mib.txt
    vllm_server.log
  comparison/
    summary.json
    report.md
```

Each Granite JSONL record identifies `faithful_transcription`, `chart_csv`, or
`chart_summary`. The comparison includes only `faithful_transcription` in the
common throughput table.
