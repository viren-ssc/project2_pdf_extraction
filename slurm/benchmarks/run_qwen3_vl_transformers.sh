#!/bin/bash -l

#SBATCH --job-name=qwen3vl-transformers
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
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04_nvidia_580"

set -euo pipefail

: "${MANIFEST_PATH:?MANIFEST_PATH was not supplied}"
: "${RUN_NAME:?RUN_NAME was not supplied}"

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
BENCHMARK_SCRIPT="$PROJECT_ROOT/scripts/benchmarks/qwen3_vl_handwriting_benchmark.py"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/qwen3-vl-handwriting}"
QWEN_PYTHON="${QWEN_PYTHON:-/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-qwen3-vl/bin/python}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-VL-8B-Instruct}"
MODEL_REVISION="${MODEL_REVISION:-}"
PIXEL_BUDGETS="${PIXEL_BUDGETS:-1300000,2600000}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
RENDER_DPI="${RENDER_DPI:-200}"
MAX_PAGES="${MAX_PAGES:-20}"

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

BACKEND_DIR="$RUN_DIR/transformers"
MODEL_METADATA="$BACKEND_DIR/model_metadata.json"
GPU_SAMPLES="$BACKEND_DIR/gpu_memory_samples_mib.txt"

source "$HOME/shared_cache_env.sh"

export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TMPDIR="/fs/vnas_Hssc/dsai/vib000/.tmp/qwen3-vl-${SLURM_JOB_ID}"
umask 0077
mkdir -m 700 -p "$TMPDIR" "$BACKEND_DIR"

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
    echo "Transformers output already exists: $BACKEND_DIR" >&2
    exit 1
fi

revision_arguments=()
if [[ -n "$MODEL_REVISION" ]]; then
    revision_arguments=(--revision "$MODEL_REVISION")
fi

MODEL_PATH="$(
    "$QWEN_PYTHON" "$BENCHMARK_SCRIPT" prepare-model \
        --model "$MODEL_ID" \
        "${revision_arguments[@]}" \
        --output "$MODEL_METADATA"
)"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

MONITOR_PID=""
FINALIZED=0
stop_monitor() {
    if [[ -n "$MONITOR_PID" ]] && kill -0 "$MONITOR_PID" 2>/dev/null; then
        kill "$MONITOR_PID" 2>/dev/null || true
        wait "$MONITOR_PID" 2>/dev/null || true
    fi
    MONITOR_PID=""
}
finalize_job() {
    local job_exit_code="$1"
    local slurm_max_rss=""

    if (( FINALIZED )); then
        return
    fi
    FINALIZED=1
    stop_monitor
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
            --job-exit-code "$job_exit_code" || true
        if (( job_exit_code != 0 )); then
            "$QWEN_PYTHON" "$BENCHMARK_SCRIPT" report \
                --run-dir "$RUN_DIR" \
                --allow-partial || true
        fi
    fi
}
other_backend_succeeded() {
    local metadata_path="$RUN_DIR/vllm/run_metadata.json"

    [[ -f "$metadata_path" ]] && \
        "$QWEN_PYTHON" -c \
        'import json, sys; value = json.load(open(sys.argv[1], encoding="utf-8")); raise SystemExit(0 if value.get("completed") is True and value.get("benchmark_status") == "success" else 1)' \
        "$metadata_path"
}
write_combined_report_if_ready() {
    if ! other_backend_succeeded; then
        echo "Combined report pending: vLLM has not completed successfully."
        return
    fi
    "$QWEN_PYTHON" "$BENCHMARK_SCRIPT" report --run-dir "$RUN_DIR"
    echo "Combined report: $RUN_DIR/report.md"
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

"$QWEN_PYTHON" "$BENCHMARK_SCRIPT" transformers \
    --manifest "$MANIFEST_PATH" \
    --output-dir "$BACKEND_DIR" \
    --model-path "$MODEL_PATH" \
    --model-id "$MODEL_ID" \
    --model-metadata "$MODEL_METADATA" \
    --pixel-budgets "$PIXEL_BUDGETS" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --render-dpi "$RENDER_DPI" \
    --max-pages "$MAX_PAGES"

finalize_job 0
write_combined_report_if_ready

echo "Transformers benchmark complete: $BACKEND_DIR"
