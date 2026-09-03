#!/bin/bash -l

#SBATCH --job-name=pdf-scale-gpu
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%A_%a.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%A_%a.err
#SBATCH --partition=gpu_v100
#SBATCH --account=ssc_dsai__gpu_v100
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04_nvidia_580"

set -euo pipefail

PROJECT2_OUTPUT_ROOT="${PROJECT2_OUTPUT_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache/project2-final-outputs}"

: "${PROJECT_ROOT:?PROJECT_ROOT was not supplied}"
: "${SHARD_FOLDER:?SHARD_FOLDER was not supplied}"
: "${RUN_FOLDER_LIST:?RUN_FOLDER_LIST was not supplied}"

START_EPOCH="$(date +%s)"
status_value="failed"

write_gpu_status() {
    if [[ -z "${GPU_STATUS_FOLDER:-}" || -z "${GPU_TIMING_FOLDER:-}" ]]; then
        return
    fi

    end_epoch="$(date +%s)"
    status_file="$(printf '%s/%03d.status' "$GPU_STATUS_FOLDER" "$SLURM_ARRAY_TASK_ID")"
    timing_file="$(printf '%s/%03d.tsv' "$GPU_TIMING_FOLDER" "$SLURM_ARRAY_TASK_ID")"
    temporary_status="${status_file}.tmp.${SLURM_JOB_ID}"
    temporary_timing="${timing_file}.tmp.${SLURM_JOB_ID}"
    printf '%s\n' "$status_value" > "$temporary_status"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$SLURM_ARRAY_TASK_ID" "${SLURM_CLUSTER_NAME:-unknown}" \
        "${HOSTNAME:-unknown}" "$SLURM_JOB_ID" "$START_EPOCH" \
        "$end_epoch" "$status_value" > "$temporary_timing"
    mv -- "$temporary_timing" "$timing_file"
    # Publish status last so it means the timing record is complete.
    mv -- "$temporary_status" "$status_file"
}

trap write_gpu_status EXIT

TASKS_FILE="$(printf '%s/picture_tasks_%03d.jsonl' "$SHARD_FOLDER" "$SLURM_ARRAY_TASK_ID")"
PIPELINE="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/pipeline.py"
GRANITE_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-granite-v100/bin/python"

source "$HOME/shared_cache_env.sh"

if [[ ! -x "$GRANITE_PYTHON" ]]; then
    echo "Shared Granite Python is missing or not executable: $GRANITE_PYTHON" >&2
    exit 1
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export TMPDIR="/fs/vnas_Hssc/dsai/vib000/.tmp/granite-runtime"
umask 0077
mkdir -m 700 -p "$TMPDIR"

if [[ ! -s "$TASKS_FILE" ]]; then
    echo "Task shard is missing or empty: $TASKS_FILE" >&2
    exit 1
fi

nvidia-smi
"$GRANITE_PYTHON" "$PIPELINE" charts \
    --tasks-jsonl "$TASKS_FILE" \
    --trusted-output-root "$PROJECT2_OUTPUT_ROOT" \
    --allowed-run-list "$RUN_FOLDER_LIST"

status_value="success"
