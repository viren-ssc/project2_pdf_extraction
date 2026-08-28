#!/bin/bash -l

#SBATCH --job-name=granite-vllm
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/granite-vision/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/granite-vision/%x-%j.err
#SBATCH --partition=gpu_a100
#SBATCH --account=ssc_dsai__gpu_a100
#SBATCH --clusters=gpsc7
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu24.04"

set -euo pipefail

if (( $# > 1 )); then
    echo "Usage: $0 [post-extraction-ground-truth.json]" >&2
    exit 2
fi

: "${MANIFEST_PATH:?MANIFEST_PATH was not supplied}"
: "${RUN_NAME:?RUN_NAME was not supplied}"

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
BENCHMARK_SCRIPT="$PROJECT_ROOT/scripts/benchmarks/granite_vision_benchmark.py"
COMPARISON_SCRIPT="$PROJECT_ROOT/scripts/benchmarks/compare_three_vision_models.py"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/three-vision-models}"
GRANITE_PYTHON="${GRANITE_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-qwen3-vl/bin/python}"
MODEL_ID="${GRANITE_MODEL_ID:-ibm-granite/granite-vision-4.1-4b}"
MODEL_REVISION="${GRANITE_MODEL_REVISION:-}"
PIXEL_BUDGET="${PIXEL_BUDGET:-1300000}"
MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-4096}"
NATIVE_MAX_OUTPUT_TOKENS="${NATIVE_MAX_OUTPUT_TOKENS:-1024}"
RENDER_DPI="${RENDER_DPI:-200}"
MAX_PAGES="${MAX_PAGES:-99}"
NATIVE_TASKS="${NATIVE_TASKS:-}"
COMPARISON_GROUND_TRUTH="${1:-}"
unset GROUND_TRUTH
export -n COMPARISON_GROUND_TRUTH 2>/dev/null || true
QWEN_VLLM_DIR="${QWEN_VLLM_DIR:-}"
CHANDRA_VLLM_DIR="${CHANDRA_VLLM_DIR:-}"
VLLM_PORT="${VLLM_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"
VLLM_API_KEY="${VLLM_API_KEY:-granite-${SLURM_JOB_ID}}"
VLLM_STARTUP_TIMEOUT_SECONDS="${VLLM_STARTUP_TIMEOUT_SECONDS:-1200}"

OUTPUT_ROOT="$(realpath -m -- "$OUTPUT_ROOT")"
RUN_DIR="$(realpath -m -- "$OUTPUT_ROOT/$RUN_NAME")"
case "$RUN_DIR" in
    "$OUTPUT_ROOT"/*) ;;
    *)
        echo "Run directory escapes the expected output root: $RUN_DIR" >&2
        exit 2
        ;;
esac

BACKEND_DIR="$RUN_DIR/granite_vllm"
MODEL_METADATA="$BACKEND_DIR/model_metadata.json"
GPU_SAMPLES="$BACKEND_DIR/gpu_memory_samples_mib.txt"
SERVER_LOG="$BACKEND_DIR/vllm_server.log"

source "$HOME/shared_cache_env.sh"

export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache/vllm/vib000}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export OMP_NUM_THREADS=1
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TMPDIR="${TLDEXTRACT_CACHE:-/gpfs/fs7/ssc/ssc_dsai/.cache/tmp/vib000}/granite-${SLURM_JOB_ID}"
umask 0077
mkdir -m 700 -p "$TMPDIR" "$BACKEND_DIR" "$VLLM_CACHE_ROOT"

for required_file in "$MANIFEST_PATH" "$BENCHMARK_SCRIPT" "$COMPARISON_SCRIPT"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done
if [[ -n "$NATIVE_TASKS" && ! -f "$NATIVE_TASKS" ]]; then
    echo "Native task file not found: $NATIVE_TASKS" >&2
    exit 1
fi
if [[ ! -x "$GRANITE_PYTHON" ]]; then
    echo "Granite benchmark Python was not found: $GRANITE_PYTHON" >&2
    exit 1
fi
if [[ -e "$BACKEND_DIR/raw_results.jsonl" || \
      -e "$BACKEND_DIR/run_metadata.json" ]]; then
    echo "Granite output already exists: $BACKEND_DIR" >&2
    exit 1
fi

revision_arguments=()
if [[ -n "$MODEL_REVISION" ]]; then
    revision_arguments=(--revision "$MODEL_REVISION")
fi
native_arguments=()
if [[ -n "$NATIVE_TASKS" ]]; then
    native_arguments=(--native-tasks "$NATIVE_TASKS")
fi

MODEL_PATH="$(
    "$GRANITE_PYTHON" "$BENCHMARK_SCRIPT" prepare-model \
        --model "$MODEL_ID" \
        "${revision_arguments[@]}" \
        --output "$MODEL_METADATA"
)"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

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
record_job_metrics() {
    local job_exit_code="$1"
    local slurm_max_rss=""

    slurm_max_rss="$(
        sstat \
            --jobs="${SLURM_JOB_ID}.batch" \
            --format=MaxRSS \
            --noheader \
            --parsable2 2>/dev/null | awk -F'|' 'NF {print $1; exit}'
    )" || slurm_max_rss=""
    "$GRANITE_PYTHON" "$BENCHMARK_SCRIPT" record-job-metrics \
        --backend-dir "$BACKEND_DIR" \
        --slurm-max-rss "$slurm_max_rss" \
        --gpu-samples "$GPU_SAMPLES" \
        --server-log "$SERVER_LOG" \
        --job-exit-code "$job_exit_code" || true
}
finalize_job() {
    local job_exit_code="$1"

    if (( FINALIZED )); then
        return
    fi
    cleanup
    record_job_metrics "$job_exit_code"
    FINALIZED=1
}
trap 'status=$?; finalize_job "$status"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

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
"$GRANITE_PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "$MODEL_ID" \
    --host 127.0.0.1 \
    --port "$VLLM_PORT" \
    --api-key "$VLLM_API_KEY" \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 16384 \
    --max-num-seqs 1 \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' \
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
if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "vLLM server stopped after its readiness response" >&2
    tail -n 100 "$SERVER_LOG" >&2 || true
    exit 1
fi
if ! printf '%s' "$MODELS_RESPONSE" | \
    "$GRANITE_PYTHON" -c \
    'import json, sys; value = json.load(sys.stdin); expected = sys.argv[1]; ids = {item.get("id") for item in value.get("data", [])}; raise SystemExit(0 if expected in ids else 1)' \
    "$MODEL_ID"
then
    echo "vLLM readiness response did not identify the expected model" >&2
    exit 1
fi
export VLLM_SERVER_STARTUP_SECONDS="$SECONDS"

set +e
"$GRANITE_PYTHON" "$BENCHMARK_SCRIPT" vllm \
    --manifest "$MANIFEST_PATH" \
    "${native_arguments[@]}" \
    --output-dir "$BACKEND_DIR" \
    --model-metadata "$MODEL_METADATA" \
    --base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
    --api-key "$VLLM_API_KEY" \
    --model-id "$MODEL_ID" \
    --pixel-budget "$PIXEL_BUDGET" \
    --max-output-tokens "$MAX_OUTPUT_TOKENS" \
    --native-max-output-tokens "$NATIVE_MAX_OUTPUT_TOKENS" \
    --render-dpi "$RENDER_DPI" \
    --max-pages "$MAX_PAGES"
BENCHMARK_EXIT_CODE=$?
set -e

cleanup
record_job_metrics "$BENCHMARK_EXIT_CODE"
if (( BENCHMARK_EXIT_CODE != 0 )); then
    FINALIZED=1
    exit "$BENCHMARK_EXIT_CODE"
fi

if [[ -z "$QWEN_VLLM_DIR" || -z "$CHANDRA_VLLM_DIR" ]]; then
    echo "Comparison directories were not supplied; Granite benchmark is complete."
    FINALIZED=1
    exit 0
fi

comparison_arguments=()
if [[ -n "$COMPARISON_GROUND_TRUTH" ]]; then
    if [[ ! -f "$COMPARISON_GROUND_TRUTH" ]]; then
        echo "Ground truth file not found for post-extraction evaluation: $COMPARISON_GROUND_TRUTH" >&2
        exit 1
    fi
    comparison_arguments=(--ground-truth "$COMPARISON_GROUND_TRUTH")
fi
set +e
"$GRANITE_PYTHON" "$COMPARISON_SCRIPT" \
    --qwen-dir "$QWEN_VLLM_DIR" \
    --chandra-dir "$CHANDRA_VLLM_DIR" \
    --granite-dir "$BACKEND_DIR" \
    --output-dir "$RUN_DIR/comparison" \
    "${comparison_arguments[@]}"
COMPARISON_EXIT_CODE=$?
set -e
if (( COMPARISON_EXIT_CODE != 0 )); then
    record_job_metrics "$COMPARISON_EXIT_CODE"
    FINALIZED=1
    exit "$COMPARISON_EXIT_CODE"
fi

echo "Granite benchmark complete: $BACKEND_DIR"
echo "Three-model report: $RUN_DIR/comparison/report.md"
FINALIZED=1
