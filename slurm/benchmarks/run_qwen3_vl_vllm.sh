#!/bin/bash -l

#SBATCH --job-name=qwen3vl-vllm
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/qwen3-vl/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/qwen3-vl/%x-%j.err
#SBATCH --partition=gpu_a100
#SBATCH --account=ssc_dsai__gpu_a100
#SBATCH --clusters=gpsc7
#SBATCH --time=03:00:00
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
BENCHMARK_SCRIPT="$PROJECT_ROOT/scripts/benchmarks/qwen3_vl_handwriting_benchmark.py"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/qwen3-vl-handwriting}"
QWEN_PYTHON="${QWEN_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-qwen3-vl/bin/python}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-VL-8B-Instruct}"
MODEL_REVISION="${MODEL_REVISION:-}"
PIXEL_BUDGETS="${PIXEL_BUDGETS:-1300000,2600000}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
RENDER_DPI="${RENDER_DPI:-200}"
MAX_PAGES="${MAX_PAGES:-20}"
VLLM_PORT="${VLLM_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"
VLLM_API_KEY="${VLLM_API_KEY:-qwen3vl-${SLURM_JOB_ID}}"
VLLM_STARTUP_TIMEOUT_SECONDS="${VLLM_STARTUP_TIMEOUT_SECONDS:-1200}"
STANDALONE_BENCHMARK="${STANDALONE_BENCHMARK:-0}"

if [[ "$RUN_NAME" == "." || "$RUN_NAME" == ".." || \
      ! "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: $RUN_NAME" >&2
    exit 2
fi

OUTPUT_ROOT="$(realpath -m -- "$OUTPUT_ROOT")"
RUN_DIR="$(realpath -m -- "$OUTPUT_ROOT/$RUN_NAME")"
case "$RUN_DIR" in
    "$OUTPUT_ROOT"/*) ;;
    *)
        echo "Run directory escapes the expected output root: $RUN_DIR" >&2
        exit 2
        ;;
esac

BACKEND_DIR="$RUN_DIR/vllm"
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
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
# vLLM recommends one preprocessing thread when serving Qwen3-VL.
export OMP_NUM_THREADS=1
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TMPDIR="/fs/vnas_Hssc/dsai/vib000/.tmp/qwen3-vl-${SLURM_JOB_ID}"
umask 0077
mkdir -m 700 -p "$TMPDIR" "$BACKEND_DIR" "$VLLM_CACHE_ROOT"

for required_file in "$MANIFEST_PATH" "$BENCHMARK_SCRIPT"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done
if [[ ! -x "$QWEN_PYTHON" ]]; then
    echo "Qwen Python was not found: $QWEN_PYTHON" >&2
    exit 1
fi
if [[ -e "$BACKEND_DIR/raw_results.jsonl" || \
      -e "$BACKEND_DIR/run_metadata.json" ]]; then
    echo "vLLM output already exists: $BACKEND_DIR" >&2
    exit 1
fi

revision_arguments=()
if [[ -n "$MODEL_REVISION" ]]; then
    revision_arguments=(--revision "$MODEL_REVISION")
fi

TRANSFORMERS_MODEL_METADATA="$RUN_DIR/transformers/model_metadata.json"
if [[ -f "$TRANSFORMERS_MODEL_METADATA" ]]; then
    MODEL_PATH="$(
        "$QWEN_PYTHON" "$BENCHMARK_SCRIPT" reuse-model \
            --source "$TRANSFORMERS_MODEL_METADATA" \
            --output "$MODEL_METADATA" \
            --model "$MODEL_ID"
    )"
else
    MODEL_PATH="$(
        "$QWEN_PYTHON" "$BENCHMARK_SCRIPT" prepare-model \
            --model "$MODEL_ID" \
            "${revision_arguments[@]}" \
            --output "$MODEL_METADATA"
    )"
fi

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
finalize_job() {
    local job_exit_code="$1"
    local slurm_max_rss=""

    if (( FINALIZED )); then
        return
    fi
    FINALIZED=1
    cleanup
    slurm_max_rss="$(
        sstat \
            --jobs="${SLURM_JOB_ID}.batch" \
            --format=MaxRSS \
            --noheader \
            --parsable2 2>/dev/null | awk -F'|' 'NF {print $1; exit}'
    )" || slurm_max_rss=""
    if [[ -f "$MODEL_METADATA" ]]; then
        "$QWEN_PYTHON" "$BENCHMARK_SCRIPT" record-job-metrics \
            --backend-dir "$BACKEND_DIR" \
            --slurm-max-rss "$slurm_max_rss" \
            --gpu-samples "$GPU_SAMPLES" \
            --server-log "$SERVER_LOG" \
            --job-exit-code "$job_exit_code" || true
        if (( job_exit_code != 0 )); then
            "$QWEN_PYTHON" "$BENCHMARK_SCRIPT" report \
                --run-dir "$RUN_DIR" \
                --allow-partial || true
        fi
    fi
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
"$QWEN_PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "$MODEL_ID" \
    --host 127.0.0.1 \
    --port "$VLLM_PORT" \
    --api-key "$VLLM_API_KEY" \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.90 \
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
    "$QWEN_PYTHON" -c \
    'import json, sys; value = json.load(sys.stdin); expected = sys.argv[1]; ids = {item.get("id") for item in value.get("data", [])}; raise SystemExit(0 if expected in ids else 1)' \
    "$MODEL_ID"
then
    echo "vLLM readiness response did not identify the expected model" >&2
    exit 1
fi
export VLLM_SERVER_STARTUP_SECONDS="$SECONDS"

"$QWEN_PYTHON" "$BENCHMARK_SCRIPT" vllm \
    --manifest "$MANIFEST_PATH" \
    --output-dir "$BACKEND_DIR" \
    --model-path "$MODEL_PATH" \
    --model-id "$MODEL_ID" \
    --model-metadata "$MODEL_METADATA" \
    --pixel-budgets "$PIXEL_BUDGETS" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --render-dpi "$RENDER_DPI" \
    --max-pages "$MAX_PAGES" \
    --base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
    --api-key "$VLLM_API_KEY"

finalize_job 0
if [[ "$STANDALONE_BENCHMARK" == "1" ]]; then
    echo "Standalone vLLM benchmark complete: $BACKEND_DIR"
    exit 0
fi
if ! "$QWEN_PYTHON" "$BENCHMARK_SCRIPT" publish-report --run-dir "$RUN_DIR"
then
    "$QWEN_PYTHON" "$BENCHMARK_SCRIPT" record-job-metrics \
        --backend-dir "$BACKEND_DIR" \
        --gpu-samples "$GPU_SAMPLES" \
        --server-log "$SERVER_LOG" \
        --job-exit-code 1 || true
    "$QWEN_PYTHON" "$BENCHMARK_SCRIPT" report \
        --run-dir "$RUN_DIR" \
        --allow-partial || true
    exit 1
fi

echo "vLLM benchmark complete: $BACKEND_DIR"
