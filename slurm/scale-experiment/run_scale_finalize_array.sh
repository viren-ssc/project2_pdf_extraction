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
umask 0077

: "${PROJECT_ROOT:?PROJECT_ROOT was not supplied}"
: "${RUN_FOLDER_LIST:?RUN_FOLDER_LIST was not supplied}"
: "${ARRAY_OFFSET:?ARRAY_OFFSET was not supplied}"

GLOBAL_INDEX=$((ARRAY_OFFSET + SLURM_ARRAY_TASK_ID))
LIST_INDEX=$((GLOBAL_INDEX + 1))
RUN_FOLDER="$(sed -n "${LIST_INDEX}p" "$RUN_FOLDER_LIST")"

if [[ -z "$RUN_FOLDER" ]]; then
    echo "Missing run folder at line $LIST_INDEX" >&2
    exit 1
fi

RUN_NAME="$(basename -- "$RUN_FOLDER")"
export RUN_NAME

bash "$PROJECT_ROOT/slurm/final/run_final_finalize.sh"
