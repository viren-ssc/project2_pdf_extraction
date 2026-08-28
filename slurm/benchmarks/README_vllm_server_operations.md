# vLLM Server Operations on SSC

Read this runbook before creating, changing, or submitting any vLLM worker in
this repository. It records failures observed during the Qwen3-VL and Chandra
OCR 2 benchmarks and the fixes required on the SSC cluster.

## Required preflight

Run from the repository root on the submission host:

```bash
source "$HOME/shared_cache_env.sh"

printf 'CONDA_ENVS_PATH=%s\n' "$CONDA_ENVS_PATH"
printf 'HF_HOME=%s\n' "$HF_HOME"
printf 'VLLM_CACHE_ROOT=%s\n' \
  "${VLLM_CACHE_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache/vllm/vib000}"
```

The confirmed shared environment paths are:

```text
RAG:      /gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag
Docling:  /gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-docling
Granite:  /gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-granite-v100
Qwen:     /gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-qwen3-vl
Chandra:  /gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2
```

Generated benchmark outputs and SLURM logs remain under the repository. Only
environments, model files, package caches, and compilation caches use GPFS.

Confirm the requested interpreter before submission:

```bash
test -x "$QWEN_PYTHON"       # For a Qwen run
test -x "$CHANDRA_PYTHON"   # For a Chandra run
realpath "$QWEN_PYTHON"      # Run only for the selected model
realpath "$CHANDRA_PYTHON"  # Run only for the selected model
```

Also verify that the run name is new, the manifest exists, every referenced PDF
is readable, and comparison inputs contain their expected metadata and raw
results.

## Walltime estimates

Before submitting a SLURM script, estimate walltime from measured runtimes of
comparable jobs. Include model download or snapshot preparation, vLLM startup,
Torch compilation and warmup, all inference requests, comparison, and final
metadata publication. Accurate requests can improve scheduler placement and
reduce avoidable queue delays. Do not add excessive padding, but leave enough
margin for normal filesystem and scheduler variation; underestimating can cause
SLURM to terminate the job at the time limit. Record the requested walltime and
compare it with the actual elapsed time after completion so future estimates
improve.

## Shared storage rules

### Conda environments

The private VNAS quota is too small for modern vLLM environments. A failed
Chandra installation exhausted that quota while writing packages under:

```text
/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-chandra-ocr2
```

Use named environments after sourcing the cache configuration:

```bash
source "$HOME/shared_cache_env.sh"

test "$CONDA_ENVS_PATH" = \
  "/gpfs/fs7/ssc/ssc_dsai/.cache/envs/$USER"

conda create -y -n canai-chandra-ocr2 python=3.11 pip
```

Do not pass a VNAS path through `conda create --prefix`. An explicit prefix
overrides `CONDA_ENVS_PATH` and can exhaust the private quota.

The persistent cache configuration should include per-user package and pip
caches:

```bash
export CONDA_ENVS_PATH="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/$USER"
export CONDA_PKGS_DIRS="/gpfs/fs7/ssc/ssc_dsai/.cache/conda-pkgs/$USER"
export PIP_CACHE_DIR="/gpfs/fs7/ssc/ssc_dsai/.cache/pip/$USER"
export XDG_CACHE_HOME="/gpfs/fs7/ssc/ssc_dsai/.cache/user/$USER"
export TRITON_CACHE_DIR="/gpfs/fs7/ssc/ssc_dsai/.cache/tmp/$USER"
export TLDEXTRACT_CACHE="/gpfs/fs7/ssc/ssc_dsai/.cache/tmp/$USER"
```

### Hugging Face and Torch

The existing shared configuration uses:

```text
HF_HOME=/gpfs/fs7/ssc/ssc_dsai/.cache/huggingface
HF_HUB_CACHE=/gpfs/fs7/ssc/ssc_dsai/.cache/huggingface/hub
TORCH_HOME=/gpfs/fs7/ssc/ssc_dsai/.cache/torch
```

Workers resolve and pin model snapshots before enabling offline mode. Never
replace an exact checkpoint revision with a moving branch during a comparison.

### vLLM compile cache

vLLM 0.17 defaults `VLLM_CACHE_ROOT` to `~/.cache/vllm`. During the first
Chandra attempt, Torch compilation was written under `/home/vib000/.cache/vllm`,
which risks exhausting the home quota.

Both maintained vLLM workers now default to:

```text
/gpfs/fs7/ssc/ssc_dsai/.cache/vllm/vib000
```

The worker creates this directory before server startup. Override it only with
another approved GPFS path:

```bash
export VLLM_CACHE_ROOT=/gpfs/fs7/ssc/ssc_dsai/.cache/vllm/vib000
```

Do not delete a vLLM cache while a job is using it.

## FlashInfer sampler failure without nvcc

### Symptom

Qwen and Granite can stop before readiness with a FlashInfer traceback ending
in:

```text
RuntimeError: Could not find nvcc and defaultcuda_home='/usr/local/cuda' doesn't exist
```

The allowed generic Ubuntu container exposes the NVIDIA driver and GPU but may
not include a CUDA compiler toolkit. Repeated direct `curl: (7)` connection
failures are a consequence of the vLLM engine stopping, not the root cause.

### Required fix

The Qwen and Granite workers default to the PyTorch-native vLLM sampler:

```bash
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
```

This avoids FlashInfer's runtime compilation requirement. The selected value is
recorded in each run's generation settings. Override it only after confirming
that `nvcc` and the matching CUDA toolkit are available inside the actual job
container. Apply the same sampler setting to every model using the shared Qwen
environment when comparing throughput.

## Localhost proxy failure

### Symptom

The Qwen and first Chandra attempts repeatedly printed:

```text
curl: (22) The requested URL returned error: 503
```

The vLLM log showed successful model loading and `Application startup
complete`, but no benchmark metadata or inference requests appeared.

### Root cause

Cluster proxy variables sent `http://127.0.0.1:<port>` through Squid. The
response contained evidence such as:

```text
server: squid
x-squid-error: ERR_CONNECT_FAIL 111
via: squid
```

The 503 came from the proxy, not vLLM. The API server and EngineCore processes
were healthy on the compute node.

### Required fix

Every vLLM worker that uses a job-local HTTP server must set both cases because
HTTP clients vary in which variable they honor:

```bash
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
```

Readiness checks must also force a direct connection:

```bash
curl --noproxy '*' -fsS \
  -H "Authorization: Bearer $VLLM_API_KEY" \
  "http://127.0.0.1:${VLLM_PORT}/v1/models"
```

This protects both `curl` readiness checks and OpenAI-compatible inference
requests. Do not remove the proxy bypass when refactoring a worker.

## Understanding startup 503 responses

A direct vLLM endpoint may be temporarily unavailable while weights, KV cache,
Torch compilation, and CUDA graphs initialize. This is different from a Squid
503.

Inspect response headers before deciding:

```bash
curl --noproxy '*' -sS -D - \
  -H "Authorization: Bearer $VLLM_API_KEY" \
  "http://127.0.0.1:${VLLM_PORT}/health"
```

- Squid headers mean the proxy bypass is missing or ineffective.
- A direct connection refusal before the server binds can be normal briefly.
- A direct vLLM 503 during engine initialization can be normal briefly.
- `Application startup complete` followed by HTTP 200 means readiness passed.
- A traceback, EngineDeadError, OOM, or stopped server process is a real
  startup failure.

Workers must bound every readiness request with connection and response
timeouts, and must also enforce an overall startup timeout.

## Runtime investigation order

### 1. Check SLURM state

```bash
squeue -M gpsc7 -j JOB_ID \
  -o "%.18i %.2t %.10M %.20R"
```

Common pending reasons:

- `Priority`: the job is waiting behind higher-priority work.
- `QOSGrpGRES`: the account or QOS group is at its GPU limit.

Neither reason indicates a worker failure.

### 2. Check the server log

```bash
tail -n 150 RUN_DIR/vllm_server.log

grep -Ei \
  'error|exception|traceback|failed|unsupported|out of memory|oom|architecture' \
  RUN_DIR/vllm_server.log |
  tail -n 100
```

Healthy startup evidence includes resolved architecture, loaded weights,
available KV cache memory, finished CUDA graph capture, and application startup
completion.

### 3. Check wrapper logs

```bash
tail -n 100 logs/LOG_FOLDER/JOB_NAME-JOB_ID.out
tail -n 100 logs/LOG_FOLDER/JOB_NAME-JOB_ID.err
```

The cluster may replace a requested container image with an allowed generic
image. Record the actual image and driver from the logs. A replacement warning
is not by itself a failure.

### 4. Check processes inside the allocation

```bash
srun -M gpsc7 \
  --jobid=JOB_ID \
  --overlap \
  --nodes=1 \
  --ntasks=1 \
  bash -lc '
    ps -ef | grep -E "api_server|EngineCore" | grep -v grep
  '
```

### 5. Query endpoints directly

Use the job-specific port and API key printed in the process list or worker
configuration:

```bash
srun -M gpsc7 \
  --jobid=JOB_ID \
  --overlap \
  --nodes=1 \
  --ntasks=1 \
  bash -lc '
    curl --noproxy "*" -sS -D - \
      -H "Authorization: Bearer API_KEY" \
      http://127.0.0.1:PORT/v1/models
  '
```

Always use `--noproxy '*'` during diagnosis. Otherwise the diagnostic can
reproduce the proxy error instead of testing the local server.

## Output timing

Generated output does not exist while a job is pending. After the server is
ready, the benchmark writes `run_metadata.json` before inference. The raw JSONL
file is created only when the first warm-up result is appended.

Therefore:

- No run directory while `PD` is normal.
- Server logs without `run_metadata.json` mean the client has not started.
- `run_metadata.json` without raw JSONL usually means warm-up is still active.
- Raw JSONL line 1 is warm-up.
- For a 99-page run, line 100 is warm-up plus all measured pages.

Monitor without printing full transcriptions:

```bash
watch -n 15 "wc -l RUN_DIR/raw_results.jsonl 2>/dev/null || echo waiting"

tail -n 1 RUN_DIR/raw_results.jsonl |
  jq '{page_id,is_warmup,total_page_seconds,output_tokens,retry_count,truncated,error}'
```

## Version compatibility

Do not upgrade Transformers independently inside a working vLLM environment.
For example, Chandra's Hugging Face inference extra requires a newer
Transformers release, while vLLM 0.17 installed Transformers 4.57.6 for the
tested server environment. This benchmark uses vLLM, not the Hugging Face
inference path.

Record exact versions before submission:

```bash
"$MODEL_PYTHON" -c \
  'import transformers, vllm; print(transformers.__version__, vllm.__version__)'
```

Pin model revisions and record package versions in run metadata. A successful
import does not prove the server supports the model architecture, so retain the
server's resolved-architecture line.

## Failure preservation and reruns

Workers must preserve model metadata, GPU samples, server logs, structured
failure metadata, and available raw results. Do not overwrite a failed run
directory.

Cancel a stuck allocation only after collecting enough evidence:

```bash
scancel -M gpsc7 JOB_ID
```

Use a new run name for a corrected retry, for example `_02` after `_01`. Keep
the failed directory for comparison until the incident is understood and the
corrected run succeeds.

## Qwen report-publication lesson

The earlier Qwen comparison report was generated before the peer backend had
finished, causing incomplete counts and a misleading wrapper failure. Shared
reports must be published only after every required backend wrapper has
finalized GPU, SLURM, and server-log checks. Publication must be serialized so
manual retries cannot write the same report concurrently.

A successful extraction benchmark and successful report publication are
separate states. Preserve both statuses and never relabel successful extraction
as failed solely because later comparison validation failed.

## Checklist for a new vLLM worker

Before committing or submitting a new worker, confirm all items:

- The environment is under the approved GPFS environment root.
- Hugging Face, Torch, pip, Conda packages, Triton, and vLLM caches avoid home
  and private VNAS quotas.
- The model revision is exact and recorded.
- `NO_PROXY` and `no_proxy` contain `127.0.0.1,localhost`.
- Every localhost `curl` includes `--noproxy '*'`.
- Readiness requests have per-call and overall timeouts.
- The server PID is checked throughout readiness.
- The readiness response verifies the expected served model ID.
- The API key and port are job-specific.
- GPU-memory sampling starts before server launch and is finalized on failure.
- Startup, OOM, interruption, request failure, and comparison failure produce
  truthful structured metadata.
- Warm-up records are preserved but excluded from measured statistics.
- Failed runs are not overwritten, and corrected retries use new names.
- Shell syntax, focused tests, Python compilation, and diff checks pass.

If any item is missing, do not submit the benchmark.
