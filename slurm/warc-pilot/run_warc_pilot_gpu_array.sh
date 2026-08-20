#!/bin/bash -l

#SBATCH --job-name=warc-pilot-gpu
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/warc-pilot/%x-%A_%a.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/warc-pilot/%x-%A_%a.err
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

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
PDF_LIST="${PDF_LIST:-$PROJECT_ROOT/data/warc_pilot/pdf_list.txt}"
RUN_PREFIX="${RUN_PREFIX:-warc_pilot}"

SAMPLE_NUMBER=$((SLURM_ARRAY_TASK_ID + 1))

PDF_NAME="$(
    sed -n "${SAMPLE_NUMBER}p" "$PDF_LIST"
)"

if [[ -z "$PDF_NAME" ]]; then
    echo "No PDF was found for array task $SLURM_ARRAY_TASK_ID" >&2
    exit 1
fi

PDF_STEM="${PDF_NAME%.*}"

SAFE_STEM="$(
    printf '%s' "$PDF_STEM" \
      | tr -cs '[:alnum:]_-' '_' \
      | sed 's/^_*//; s/_*$//'
)"

if [[ -z "$SAFE_STEM" ]]; then
    SAFE_STEM="pdf"
fi

RUN_NAME="$(
    printf '%s_%03d_%s' \
      "$RUN_PREFIX" \
      "$SAMPLE_NUMBER" \
      "$SAFE_STEM"
)"

export RUN_NAME

echo "Array task:   $SLURM_ARRAY_TASK_ID"
echo "Sample:       $SAMPLE_NUMBER"
echo "PDF:          $PDF_NAME"
echo "Run name:     $RUN_NAME"

# This exits quickly when chart_tasks.jsonl is empty.
bash "$PROJECT_ROOT/slurm/final/run_final_gpu.sh"
