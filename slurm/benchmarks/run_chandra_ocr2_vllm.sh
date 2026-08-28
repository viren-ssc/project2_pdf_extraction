#!/bin/bash -l

#SBATCH --job-name=chandra2-vllm
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/chandra-ocr2/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/chandra-ocr2/%x-%j.err
#SBATCH --partition=gpu_a100
#SBATCH --account=ssc_dsai__gpu_a100
#SBATCH --clusters=gpsc7
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu24.04"

set -euo pipefail

: "${MANIFEST_PATH:?MANIFEST_PATH was not supplied}"
: "${RUN_NAME:?RUN_NAME was not supplied}"
PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
BENCHMARK_SCRIPT="$PROJECT_ROOT/scripts/benchmarks/chandra_ocr2_benchmark.py"
COMPARISON_SCRIPT="$PROJECT_ROOT/scripts/benchmarks/compare_qwen_chandra.py"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/chandra-ocr2}"
CHANDRA_PYTHON="${CHANDRA_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2/bin/python}"
MODEL_ID="${MODEL_ID:-datalab-to/chandra-ocr-2}"
MODEL_REVISION="${MODEL_REVISION:-af93b47dba1b47b6640c86ccf487ed2260ab9a09}"
MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-12384}"
MAX_RETRIES="${MAX_RETRIES:-6}"
RENDER_DPI="${RENDER_DPI:-200}"
MAX_PAGES="${MAX_PAGES:-99}"
PROMPT_TYPE="${PROMPT_TYPE:-ocr_layout}"
PIXEL_BUDGET="${PIXEL_BUDGET:-}"
SKIP_LEGACY_COMPARISON="${SKIP_LEGACY_COMPARISON:-0}"
VLLM_PORT="${VLLM_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"
VLLM_API_KEY="${VLLM_API_KEY:-chandra2-${SLURM_JOB_ID}}"
VLLM_STARTUP_TIMEOUT_SECONDS="${VLLM_STARTUP_TIMEOUT_SECONDS:-1800}"

OUTPUT_ROOT="$(realpath -m -- "$OUTPUT_ROOT")"
RUN_DIR="$(realpath -m -- "$OUTPUT_ROOT/$RUN_NAME")"
case "$RUN_DIR" in
    "$OUTPUT_ROOT"/*) ;;
    *)
        echo "Run directory escapes the expected output root: $RUN_DIR" >&2
        exit 2
        ;;
esac

BACKEND_DIR="$RUN_DIR/chandra_vllm"
MODEL_METADATA="$BACKEND_DIR/model_metadata.json"
GPU_SAMPLES="$BACKEND_DIR/gpu_memory_samples_mib.txt"
SERVER_LOG="$BACKEND_DIR/vllm_server.log"

source "$HOME/shared_cache_env.sh"

export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
# Cluster proxy settings must never intercept requests to the job-local server.
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache/vllm/vib000}"
export OMP_NUM_THREADS=1
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TMPDIR="/fs/vnas_Hssc/dsai/vib000/.tmp/chandra-ocr2-${SLURM_JOB_ID}"
umask 0077
mkdir -m 700 -p "$TMPDIR" "$BACKEND_DIR" "$VLLM_CACHE_ROOT"

for required_file in \
    "$MANIFEST_PATH" \
    "$BENCHMARK_SCRIPT" \
    "$COMPARISON_SCRIPT"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done
if [[ "$SKIP_LEGACY_COMPARISON" != "1" ]]; then
    : "${QWEN_VLLM_DIR:?QWEN_VLLM_DIR was not supplied}"
    for required_file in \
        "$QWEN_VLLM_DIR/raw_results.jsonl" \
        "$QWEN_VLLM_DIR/run_metadata.json"
    do
        if [[ ! -f "$required_file" ]]; then
            echo "Required comparison file not found: $required_file" >&2
            exit 1
        fi
    done
fi
if [[ ! -x "$CHANDRA_PYTHON" ]]; then
    echo "Chandra Python was not found: $CHANDRA_PYTHON" >&2
    exit 1
fi
if [[ -e "$BACKEND_DIR/raw_results.jsonl" || \
      -e "$BACKEND_DIR/run_metadata.json" ]]; then
    echo "Chandra output already exists: $BACKEND_DIR" >&2
    exit 1
fi

SERVER_PID=""
MONITOR_PID=""
FINALIZED=0
cleanup() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    if [[ -n "$MONITOR_PID" ]] && kill -0 "$MONITOR_PID" 2>/dev/null; then
        kill "$MONITOR_PID" 2>/dev/null || true
        wait "$MONITOR_PID" 2>/dev/null || true
    fi
    SERVER_PID=""
    MONITOR_PID=""
}
finalize_job() {
    local job_exit_code="$1"
    local comparison_exit_code="${2:-}"
    local slurm_max_rss=""
    local metrics_arguments=()

    if (( FINALIZED )); then
        return
    fi
    cleanup
    slurm_max_rss="$(
        sstat \
            --jobs="${SLURM_JOB_ID}.batch" \
            --format=MaxRSS \
            --noheader \
            --parsable2 2>/dev/null | awk -F'|' 'NF {print $1; exit}'
    )" || slurm_max_rss=""
    if [[ -n "$comparison_exit_code" ]]; then
        metrics_arguments=(--comparison-exit-code "$comparison_exit_code")
    fi
    "$CHANDRA_PYTHON" "$BENCHMARK_SCRIPT" record-job-metrics \
        --backend-dir "$BACKEND_DIR" \
        --slurm-max-rss "$slurm_max_rss" \
        --gpu-samples "$GPU_SAMPLES" \
        --server-log "$SERVER_LOG" \
        --job-exit-code "$job_exit_code" \
        "${metrics_arguments[@]}" || true
}
trap 'status=$?; finalize_job "$status"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

MODEL_PATH="$(
    "$CHANDRA_PYTHON" "$BENCHMARK_SCRIPT" prepare-model \
        --model "$MODEL_ID" \
        --revision "$MODEL_REVISION" \
        --output "$MODEL_METADATA"
)"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

nvidia-smi
GPU_QUERY_ID="${CUDA_VISIBLE_DEVICES:-0}"
GPU_QUERY_ID="${GPU_QUERY_ID%%,*}"
(
    while true
    do
        nvidia-smi \
            --query-gpu=memory.used \
            --format=csv,noheader,nounits \
            --id="$GPU_QUERY_ID"
        sleep 1
    done
) > "$GPU_SAMPLES" &
MONITOR_PID=$!

SECONDS=0
"$CHANDRA_PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "$MODEL_ID" \
    --host 127.0.0.1 \
    --port "$VLLM_PORT" \
    --api-key "$VLLM_API_KEY" \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 18000 \
    --max-num-seqs 1 \
    --max-num-batched-tokens 4096 \
    --enable-prefix-caching \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' \
    --mm-processor-kwargs '{"min_pixels": 3136, "max_pixels": 6291456}' \
    > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

MODELS_RESPONSE=""
while true
do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "vLLM server stopped before becoming ready" >&2
        tail -n 100 "$SERVER_LOG" >&2 || true
        exit 1
    fi
    if MODELS_RESPONSE="$(
        curl -fsS \
            --noproxy '*' \
            --connect-timeout 5 \
            --max-time 15 \
            -H "Authorization: Bearer $VLLM_API_KEY" \
            "http://127.0.0.1:${VLLM_PORT}/v1/models"
    )"; then
        break
    fi
    if (( SECONDS >= VLLM_STARTUP_TIMEOUT_SECONDS )); then
        echo "vLLM server readiness timed out" >&2
        tail -n 100 "$SERVER_LOG" >&2 || true
        exit 1
    fi
    sleep 5
done
if ! printf '%s' "$MODELS_RESPONSE" | \
    "$CHANDRA_PYTHON" -c \
    'import json, sys; value = json.load(sys.stdin); expected = sys.argv[1]; ids = {item.get("id") for item in value.get("data", [])}; raise SystemExit(0 if expected in ids else 1)' \
    "$MODEL_ID"
then
    echo "vLLM readiness response did not identify the expected model" >&2
    exit 1
fi
export VLLM_SERVER_STARTUP_SECONDS="$SECONDS"

set +e
comparison_arguments=()
if [[ -n "$PIXEL_BUDGET" ]]; then
    comparison_arguments+=(--pixel-budget "$PIXEL_BUDGET")
fi
"$CHANDRA_PYTHON" "$BENCHMARK_SCRIPT" vllm \
    --manifest "$MANIFEST_PATH" \
    --output-dir "$BACKEND_DIR" \
    --model-metadata "$MODEL_METADATA" \
    --base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
    --api-key "$VLLM_API_KEY" \
    --model-id "$MODEL_ID" \
    --max-output-tokens "$MAX_OUTPUT_TOKENS" \
    --max-retries "$MAX_RETRIES" \
    --render-dpi "$RENDER_DPI" \
    --prompt-type "$PROMPT_TYPE" \
    "${comparison_arguments[@]}" \
    --max-pages "$MAX_PAGES"
BENCHMARK_EXIT_CODE=$?
set -e

finalize_job "$BENCHMARK_EXIT_CODE"

if [[ "$SKIP_LEGACY_COMPARISON" == "1" ]]; then
    FINALIZED=1
    if (( BENCHMARK_EXIT_CODE != 0 )); then
        exit "$BENCHMARK_EXIT_CODE"
    fi
    echo "Standalone Chandra benchmark complete: $BACKEND_DIR"
    exit 0
fi

set +e
"$CHANDRA_PYTHON" "$COMPARISON_SCRIPT" \
    --qwen-dir "$QWEN_VLLM_DIR" \
    --chandra-dir "$BACKEND_DIR" \
    --output-dir "$RUN_DIR/comparison"
COMPARISON_EXIT_CODE=$?
set -e

FINAL_EXIT_CODE="$BENCHMARK_EXIT_CODE"
if (( FINAL_EXIT_CODE == 0 && COMPARISON_EXIT_CODE != 0 )); then
    FINAL_EXIT_CODE="$COMPARISON_EXIT_CODE"
fi
finalize_job "$FINAL_EXIT_CODE" "$COMPARISON_EXIT_CODE"
FINALIZED=1
if (( FINAL_EXIT_CODE != 0 )); then
    echo "Chandra benchmark or comparison failed with status $FINAL_EXIT_CODE" >&2
    exit "$FINAL_EXIT_CODE"
fi

echo "Chandra benchmark complete: $BACKEND_DIR"
echo "Comparison report: $RUN_DIR/comparison/report.md"
