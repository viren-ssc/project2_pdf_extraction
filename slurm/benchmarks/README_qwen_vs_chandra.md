# Qwen3-VL versus Chandra OCR 2

Before creating, changing, or submitting the vLLM worker, read
[`README_vllm_server_operations.md`](README_vllm_server_operations.md). Its
proxy, shared-cache, readiness, failure-preservation, and diagnostic rules are
required for this benchmark.

This benchmark runs Chandra OCR 2 on the same 99 first pages used by the
existing Qwen3-VL scale experiment. It compares Chandra with the provisional
Qwen vLLM configuration at a 1.3M visual-pixel budget. It does not modify the
production extraction pipeline and never passes ground truth or prior OCR text
to either model.

## Comparison design

Both backends use the same manifest, PDF page, and 200 DPI source render. Model
preprocessing remains native:

- Qwen resizes each render to its 1.3M visual-pixel budget.
- Chandra uses `scale_to_fit` from the installed `chandra-ocr` package and the
  package's `ocr_layout` prompt.

Chandra uses its official 12,384-token limit and up to six repetition retries.
Qwen retains the existing 4,096-token limit. Reports label this as a comparison
of recommended operating points, not identical generation constraints. Every
Chandra attempt is preserved so retries do not hide reliability or compute
cost.

The model revision is pinned by default:

```text
datalab-to/chandra-ocr-2
af93b47dba1b47b6640c86ccf487ed2260ab9a09
```

## Environment

Create the environment on the cluster from a separate terminal. Codex must not
SSH into the cluster. The scripts default to:

```text
/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2/bin/python
```

Chandra OCR 2 requires Transformers 5.2 or newer. Its official server settings
use vLLM 0.17.0. Install the Chandra package and vLLM in a dedicated environment
rather than changing the existing Qwen environment. Confirm the installed
versions before submission:

```bash
source "$HOME/shared_cache_env.sh"

test "$CONDA_ENVS_PATH" = "/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000"

conda create -y -n canai-chandra-ocr2 python=3.11 pip

export CHANDRA_PYTHON="$CONDA_ENVS_PATH/canai-chandra-ocr2/bin/python"

"$CHANDRA_PYTHON" -m pip install --upgrade pip
"$CHANDRA_PYTHON" -m pip install \
  "chandra-ocr==0.2.0" \
  "vllm==0.17.0" \
  PyMuPDF

$CHANDRA_PYTHON -c \
  'import chandra, transformers, vllm; print(transformers.__version__, vllm.__version__)'
```

Do not pass a VNAS path with `conda create --prefix`; an explicit prefix
overrides `CONDA_ENVS_PATH`. The shared cache configuration should contain:

```bash
export CONDA_ENVS_PATH="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/$USER"
export CONDA_PKGS_DIRS="/gpfs/fs7/ssc/ssc_dsai/.cache/conda-pkgs/$USER"
export PIP_CACHE_DIR="/gpfs/fs7/ssc/ssc_dsai/.cache/pip/$USER"
export XDG_CACHE_HOME="/gpfs/fs7/ssc/ssc_dsai/.cache/user/$USER"
export TRITON_CACHE_DIR="/gpfs/fs7/ssc/ssc_dsai/.cache/tmp/$USER"
export TLDEXTRACT_CACHE="/gpfs/fs7/ssc/ssc_dsai/.cache/tmp/$USER"
```

Create those directories once before installing packages:

```bash
mkdir -p \
  "$CONDA_ENVS_PATH" \
  "$CONDA_PKGS_DIRS" \
  "$PIP_CACHE_DIR" \
  "$TRITON_CACHE_DIR"
```

The worker sources `$HOME/shared_cache_env.sh`, resolves the pinned Hugging Face
snapshot before enabling offline mode, and launches vLLM directly inside the
SLURM allocation. It does not use Chandra's Docker-based `chandra_vllm` helper.
It explicitly bypasses cluster HTTP proxies for `127.0.0.1` and `localhost` so
readiness and inference requests reach the job-local vLLM server. vLLM compile
artifacts are stored under:

```text
/gpfs/fs7/ssc/ssc_dsai/.cache/vllm/vib000
```

The cache can be overridden with `VLLM_CACHE_ROOT` before submission.

## Submit

Run from the repository root. The third argument is the completed Qwen vLLM
directory containing `raw_results.jsonl` and `run_metadata.json`:

```bash
export MAX_PAGES=99
export CHANDRA_JOB_TIME=12:00:00
export CHANDRA_CLUSTER=gpsc7

bash slurm/benchmarks/submit_chandra_ocr2_benchmark.sh \
  outputs/qwen3-vl-manifests/scale_99_first_pages.json \
  chandra_ocr2_scale_99_first_pages_01 \
  outputs/qwen3-vl-handwriting/qwen3_vl_scale_99_first_pages_02/vllm
```

The input manifest must select exactly the same page IDs and source pages as the
Qwen run. The comparison rejects differences in page ID, PDF manifest value,
page number, render DPI, or rendered dimensions.

## Outputs

Generated artifacts remain under the ignored output root:

```text
outputs/chandra-ocr2/<run-name>/
  chandra_vllm/
    model_metadata.json
    raw_results.jsonl
    run_metadata.json
    gpu_memory_samples_mib.txt
    vllm_server.log
  comparison/
    summary.json
    report.md
```

Each raw Chandra record contains the unmodified model output, parsed Markdown,
source and prepared image hashes, timings, token counts, finish reason,
repetition decision, and all retry attempts. The comparison reports failures,
truncation, repetition, retries, latency, throughput, output length, and
page-level normalized sequence agreement.

Historical Qwen records do not contain PDF SHA-256 values. The comparison can
validate the manifest hash, page selections, render DPI, and rendered
dimensions, but it reports PDF byte identity as unverifiable. It never labels
that limitation as a full shared-source pass.

The existing Qwen scale run predates wrapper-finalization metadata and retains
the known report-publication exit code of 1. It is accepted only when its parent
`summary.json` independently confirms a complete comparison, zero vLLM
failures, full measurement eligibility, and a complete run. New Qwen runs must
have finalized wrapper metadata and exit code 0.

If Chandra records a page failure, the worker still writes a diagnostic
comparison and then exits nonzero. Model download, server startup, interruption,
benchmark, and comparison failures are retained in structured run metadata.

Agreement between two OCR systems is not accuracy. Review transcriptions
against human-reviewed pages or ground truth only after extraction. Check
handwritten fields, French accents and proper nouns, forms, reading order,
invented content, and repeated passages before selecting a production model.
