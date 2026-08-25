# Qwen3-VL Handwriting Pilot

This isolated pilot compares direct Transformers inference with requests to
one persistent vLLM server. It does not change the production extraction
pipeline and never passes ground truth or existing extraction text to the
model.

The scripts default to cluster name `gscp7`, as specified for this pilot. If
the scheduler uses a different spelling, set `QWEN_CLUSTER` when submitting.
The jobs record the actual cluster, GPU model, VRAM, driver, and CUDA runtime.

## Environment

The default interpreter is:

```text
/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-qwen3-vl/bin/python
```

Create or update that environment outside this repository. It needs Python,
PyTorch with CUDA, PyMuPDF, Pillow, Transformers 4.57.0 or newer, vLLM,
`qwen-vl-utils` 0.0.14 or newer, `huggingface_hub`, and the OpenAI Python
client. Both workers source `$HOME/shared_cache_env.sh`. Model weights resolve
through the existing shared Hugging Face cache and are downloaded only when
the requested snapshot is absent.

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
QWEN_CLUSTER=gscp7 \
bash slurm/benchmarks/submit_qwen3_vl_handwriting_benchmark.sh \
  /path/to/qwen3-vl-handwriting-pages.json \
  qwen3_vl_handwriting_01
```

The submitter validates the manifest first. It submits the Transformers job,
then submits the vLLM job with an `afterany` dependency. Sequential execution
avoids benchmark contention on the same GPU pool. The vLLM worker starts one
server, waits for readiness, runs the warm-up and all measured requests, and
stops the server only after the page set completes.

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
Transformers VRAM allocation. Transformers does not expose time to first token
through the non-streaming `generate` call, so that field is null. The vLLM
client uses streaming and records time to the first non-empty content chunk.
For Transformers, `image_preprocess_seconds` includes Qwen processor work. For
vLLM, it includes client resizing and PNG encoding; server-side multimodal
preprocessing is part of the request and first-token interval because the HTTP
API does not expose it as a separate per-request duration.

Run metadata records checkpoint resolution and cache status, cold model load
or server startup, package versions, GPU and driver information, process CPU
RAM, sampled total GPU memory, and SLURM MaxRSS when `sstat` makes it available
inside the allocation. Use the `sacct` command printed by the submitter as the
authoritative post-job allocation check.

## Review

The Markdown report compares median, p90, and maximum page latency,
pages/hour, output tokens/second, failures, truncation, cold start, and peak
memory. It also separates both pixel budgets for each backend.

The automated acceptance section covers measurable thresholds only. Manually
inspect corresponding raw transcriptions for:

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
