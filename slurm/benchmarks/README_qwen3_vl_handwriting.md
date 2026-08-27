# Qwen3-VL Handwriting Pilot

Before creating, changing, or submitting the vLLM worker, read
[`README_vllm_server_operations.md`](README_vllm_server_operations.md). Its
proxy, shared-cache, readiness, failure-preservation, and diagnostic rules are
required for this benchmark.

This isolated pilot compares direct Transformers inference with requests to
one persistent vLLM server. It does not change the production extraction
pipeline and never passes ground truth or existing extraction text to the
model.

The scripts default to cluster name `gpsc7`. If
the scheduler uses a different spelling, set `QWEN_CLUSTER` when submitting.
The jobs record the actual cluster, GPU model, VRAM, driver, and CUDA runtime.

## Environment

The default interpreter is:

```text
/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-qwen3-vl/bin/python
```

Create or update that environment outside this repository. It needs Python,
PyTorch with CUDA, PyMuPDF, Pillow, Transformers 4.57.0 or newer, vLLM,
`qwen-vl-utils` 0.0.14 or newer, `huggingface_hub`, and the OpenAI Python
client. Use a vLLM release that supports Qwen3-VL and per-request multimodal
processor arguments. Both workers source `$HOME/shared_cache_env.sh`. The
Transformers worker resolves the shared Hugging Face snapshot and downloads it
only when absent. The vLLM worker reuses that exact snapshot instead of
resolving the model repository a second time.

The vLLM worker bypasses cluster HTTP proxies for `127.0.0.1` and `localhost`.
Without that bypass, Squid returns 503 while the local server remains healthy.
vLLM compile artifacts default to the shared per-user cache:

```text
/gpfs/fs7/ssc/ssc_dsai/.cache/vllm/vib000
```

You can use another shared interpreter without editing the scripts:

```bash
export QWEN_PYTHON=/path/to/qwen-environment/bin/python
```

## Select pages

Copy `data/evaluation/qwen3_vl_handwriting_pages.example.json` to a new local
manifest and replace every placeholder. Relative PDF paths resolve from the
manifest's folder. Page numbers are one-based.

Select 10 to 20 pages across all three categories:

- `complete_handwritten`
- `handwritten_form`
- `negative_control`

Larger throughput runs may instead use only the `unlabeled_scale` category.
Do not mix that category with the three curated pilot categories. An unlabeled
scale run measures performance and robustness, not handwriting quality.

Use `en`, `fr`, `bilingual`, or `unknown` for language. Include both English
and French wherever the available sample corpus permits it. Keep selection
notes factual because they are copied into the raw result provenance.

Validate without starting a GPU job:

```bash
$QWEN_PYTHON \
  scripts/benchmarks/qwen3_vl_handwriting_benchmark.py \
  validate-manifest \
  --manifest /path/to/qwen3-vl-handwriting-pages.json
```

## Submit

Run from the repository root on the submission host:

```bash
QWEN_CLUSTER=gpsc7 \
bash slurm/benchmarks/submit_qwen3_vl_handwriting_benchmark.sh \
  /path/to/qwen3-vl-handwriting-pages.json \
  qwen3_vl_handwriting_01
```

The submitter validates the manifest first. It submits the Transformers job,
then submits the vLLM job with an `afterany` dependency. Sequential execution
avoids benchmark contention on the same GPU pool. The vLLM worker starts one
server on a job-derived local port with a job-specific API key. It verifies the
server process and expected model identity, runs the warm-up and all measured
requests, and stops the server only after the page set completes.

Optional settings are inherited from the submission shell:

```bash
export MODEL_REVISION=replace-with-an-exact-commit
export PIXEL_BUDGETS=1300000,2600000
export MAX_NEW_TOKENS=4096
export RENDER_DPI=200
export OUTPUT_ROOT=/path/to/ignored/output-root
```

Keep the default 4,096 output-token limit and both pixel budgets for the
planned comparison. Supplying `MODEL_REVISION` makes repeat runs independent
of later changes to the model repository.

The validated 99-PDF scale sample can be run as one first-page request per PDF
after generating an `unlabeled_scale` manifest under ignored `outputs/`. This
explicitly raises the page limit and worker time without changing pilot
defaults:

```bash
export MAX_PAGES=99
export QWEN_JOB_TIME=12:00:00
export QWEN_CLUSTER=gpsc7

bash slurm/benchmarks/submit_qwen3_vl_handwriting_benchmark.sh \
  outputs/qwen3-vl-manifests/scale_99_first_pages.json \
  qwen3_vl_scale_99_first_pages_01
```

## Outputs

Generated results remain under the ignored output root:

```text
outputs/qwen3-vl-handwriting/<run-name>/
  transformers/
    model_metadata.json
    raw_results.jsonl
    run_metadata.json
    gpu_memory_samples_mib.txt
  vllm/
    model_metadata.json
    raw_results.jsonl
    run_metadata.json
    gpu_memory_samples_mib.txt
    vllm_server.log
  summary.json
  report.md
```

Each backend runs one warm-up request. Its raw record has `is_warmup: true`
and remains available for inspection, but it is excluded from latency,
throughput, failure, and truncation statistics.

The raw JSONL records the prompt and unmodified transcription, provenance,
render and preprocessing time, client-observed inference time, token counts,
termination reason, truncation, dimensions, pixel budget, errors, and direct
Transformers VRAM allocation. Each prepared image also has a SHA-256 hash so
the final report can prove that both backends received the same rendered
pixels. Transformers does not expose time to first token through the
non-streaming `generate` call, so that field is null. The vLLM client uses
streaming and records time to the first non-empty content chunk.
For Transformers, `image_preprocess_seconds` includes Qwen processor work. For
vLLM, it includes client resizing and PNG encoding; server-side multimodal
preprocessing is part of the request and first-token interval because the HTTP
API does not expose it as a separate per-request duration.

Run metadata records checkpoint resolution and cache status, cold model load
or server startup, package versions, GPU and driver information, benchmark
process CPU RAM, sampled total GPU memory, and SLURM MaxRSS when `sstat` makes
it available inside the allocation. The Transformers process includes the
model, while the vLLM benchmark process is only the HTTP client. Use SLURM
MaxRSS and the `sacct` command printed by the submitter for the comparable
allocation-level CPU-memory check.

## Review

The Markdown report compares median, p90, and maximum page latency, successful
pages/hour, output tokens/second, failures, truncation, cold start, and peak
memory. Failed-attempt time remains in the throughput denominator. The overall
rate is labeled successful request configurations/hour because each PDF page
is run once per pixel budget. Per-budget rows report successful pages/hour.

The combined report is written only after both successful backends pass strict
comparison checks for checkpoint, manifest, prompt, generation settings,
software versions, GPU characteristics, page/configuration keys, input
dimensions, and prepared-image hashes. A failed or partial run does not create
a valid-looking comparison. Either worker may finish first during a manual
retry. That worker records its own success and leaves report creation to the
last successful worker instead of turning the pending comparison into a job
failure. Wrapper-finalized metadata prevents publication before GPU, SLURM,
and server-log checks finish. An atomic lock prevents simultaneous manual
retries from writing the shared report together. For diagnosis only,
explicitly create a report labeled incomplete:

```bash
$QWEN_PYTHON \
  scripts/benchmarks/qwen3_vl_handwriting_benchmark.py \
  report \
  --run-dir outputs/qwen3-vl-handwriting/<run-name> \
  --allow-partial
```

Request failures are preserved in raw JSONL, set `benchmark_status` to
`completed_with_failures`, leave `completed` false, and make the worker exit
nonzero. Startup and model-load failures also retain available GPU, SLURM, and
OOM evidence through worker finalization. Failure paths create the same
explicitly incomplete diagnostic report when enough metadata is available.

Acceptance is reported separately for every backend and pixel budget. An
incomplete run, request failure, comparison mismatch, or OOM makes that setting
ineligible. The automated acceptance section covers measurable thresholds
only. Manually inspect corresponding raw transcriptions for:

- Faithfulness versus plausible correction.
- Missing handwritten fields.
- Confusion between printed and handwritten text.
- French accents and proper nouns.
- Reading order.
- Repeated or invented passages.
- Improvement in small handwriting at the higher pixel budget.
- Material improvement over the existing extraction output.

Qwen remains a production candidate only after the manual quality checks and
the available A100 memory headroom are acceptable in addition to the reported
latency, failure, and truncation thresholds.
