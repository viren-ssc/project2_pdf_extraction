#!/bin/bash -l

#SBATCH --job-name=pdf-scale-final
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%A_%a.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%A_%a.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail

: "${PROJECT_ROOT:?PROJECT_ROOT was not supplied}"
: "${PDF_LIST:?PDF_LIST was not supplied}"
: "${RUN_PREFIX:?RUN_PREFIX was not supplied}"
: "${ARRAY_OFFSET:?ARRAY_OFFSET was not supplied}"

GLOBAL_INDEX=$((ARRAY_OFFSET + SLURM_ARRAY_TASK_ID))
SAMPLE_NUMBER=$((GLOBAL_INDEX + 1))
PDF_NAME="$(sed -n "${SAMPLE_NUMBER}p" "$PDF_LIST")"

if [[ -z "$PDF_NAME" || "$PDF_NAME" == */* || "$PDF_NAME" == *\\* ]]; then
    echo "Missing or unsafe PDF entry at line $SAMPLE_NUMBER: $PDF_NAME" >&2
    exit 1
fi

PDF_STEM="${PDF_NAME%.*}"
SAFE_STEM="$(printf '%s' "$PDF_STEM" | tr -cs '[:alnum:]_-' '_' | sed 's/^_*//; s/_*$//')"
SAFE_STEM="${SAFE_STEM:-pdf}"
RUN_NAME="$(printf '%s_%06d_%s' "$RUN_PREFIX" "$SAMPLE_NUMBER" "$SAFE_STEM")"
export RUN_NAME

bash "$PROJECT_ROOT/slurm/final/run_final_finalize.sh"
