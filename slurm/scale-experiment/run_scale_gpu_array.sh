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

: "${PROJECT_ROOT:?PROJECT_ROOT was not supplied}"
: "${SHARD_FOLDER:?SHARD_FOLDER was not supplied}"
: "${RUN_FOLDER_LIST:?RUN_FOLDER_LIST was not supplied}"

TASKS_FILE="$(printf '%s/picture_tasks_%03d.jsonl' "$SHARD_FOLDER" "$SLURM_ARRAY_TASK_ID")"
PIPELINE="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/pipeline.py"
GRANITE_PYTHON="/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-granite-v100/bin/python"

source "$HOME/shared_cache_env.sh"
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
    --trusted-output-root "$PROJECT_ROOT/outputs/final" \
    --allowed-run-list "$RUN_FOLDER_LIST"
