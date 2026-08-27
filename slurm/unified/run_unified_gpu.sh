#!/bin/bash -l

#SBATCH --job-name=unified-gpu
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/unified/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/unified/%x-%j.err
#SBATCH --partition=gpu_v100
#SBATCH --account=ssc_dsai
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

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
OUTPUT_FOLDER="$PROJECT_ROOT/outputs/unified/$RUN_NAME"
TASKS="$OUTPUT_FOLDER/chart_tasks.jsonl"

PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-granite-v100/bin/python"
SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/unified/process_charts.py"

source "$HOME/shared_cache_env.sh"

if [[ ! -x "$PYTHON" ]]; then
    echo "Shared Granite Python is missing or not executable: $PYTHON" >&2
    exit 1
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TMPDIR="/fs/vnas_Hssc/dsai/vib000/.tmp/granite-runtime"
mkdir -p "$TMPDIR"
umask 0002

for required_file in "$TASKS" "$SCRIPT"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done

if [[ ! -s "$TASKS" ]]; then
    echo "No chart tasks detected. GPU processing skipped."
    exit 0
fi

nvidia-smi

"$PYTHON" "$SCRIPT" \
    --tasks-jsonl "$TASKS"
