#!/bin/bash -l

#SBATCH --job-name=pdf-final-gpu
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/final/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/final/%x-%j.err
#SBATCH --partition=gpu_v100
#SBATCH --account=ssc_dsai__gpu_v100
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04_nvidia_580"

set -euo pipefail

: "${RUN_NAME:?RUN_NAME was not supplied}"

PROJECT_ROOT="${PROJECT_ROOT:-/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction}"
PROJECT2_OUTPUT_ROOT="${PROJECT2_OUTPUT_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache/project2-final-outputs}"
OUTPUT_ROOT="$(realpath -m -- "$PROJECT2_OUTPUT_ROOT")"

if [[ "$RUN_NAME" == "." || "$RUN_NAME" == ".." || \
      ! "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: $RUN_NAME" >&2
    exit 2
fi

OUTPUT_FOLDER="$(realpath -m -- "$OUTPUT_ROOT/${RUN_GROUP:+$RUN_GROUP/}$RUN_NAME")"

case "$OUTPUT_FOLDER" in
    "$OUTPUT_ROOT"/*) ;;
    *)
        echo "Output folder escapes the expected root: $OUTPUT_FOLDER" >&2
        exit 2
        ;;
esac

TASKS_FILE="$OUTPUT_FOLDER/picture_tasks.jsonl"

if [[ ! -f "$TASKS_FILE" ]]; then
    TASKS_FILE="$OUTPUT_FOLDER/chart_tasks.jsonl"
fi
PIPELINE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/pipeline.py"
GRANITE_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-granite-v100/bin/python"

source "$HOME/shared_cache_env.sh"

if [[ -n "${GRANITE_MODEL_ENDPOINT:-}" ]]; then
    MODEL_HOST="${GRANITE_MODEL_ENDPOINT%%:*}"
    export NO_PROXY="${NO_PROXY:+$NO_PROXY,}$MODEL_HOST,127.0.0.1,localhost"
    export no_proxy="$NO_PROXY"
    unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
fi

if [[ ! -x "$GRANITE_PYTHON" ]]; then
    echo "Shared Granite Python is missing or not executable: $GRANITE_PYTHON" >&2
    exit 1
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TMPDIR="/fs/vnas_Hssc/dsai/vib000/.tmp/granite-runtime"
umask 0077
mkdir -m 700 -p "$TMPDIR"

for required_file in "$TASKS_FILE" "$PIPELINE_SCRIPT"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done

# The GPU job exits quickly when Docling found no informative pictures.
if [[ ! -s "$TASKS_FILE" ]]; then
    echo "No informative picture tasks detected. Granite processing skipped."
    exit 0
fi

nvidia-smi

if [[ -n "${GRANITE_MODEL_ENDPOINT:-}" ]]; then
    "$GRANITE_PYTHON" "$PIPELINE_SCRIPT" granite-service \
        --tasks-jsonl "$TASKS_FILE" \
        --trusted-output-root "$OUTPUT_ROOT" \
        --endpoint "http://$GRANITE_MODEL_ENDPOINT/v1/chat/completions"
else
    "$GRANITE_PYTHON" "$PIPELINE_SCRIPT" charts \
        --tasks-jsonl "$TASKS_FILE" \
        --trusted-output-root "$OUTPUT_ROOT"
fi
