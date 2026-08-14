#!/bin/bash -l

#SBATCH --job-name=pdf-scale-cpu
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%A_%a.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%A_%a.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=7G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail

: "${PROJECT_ROOT:?PROJECT_ROOT was not supplied}"
: "${PDF_ROOT:?PDF_ROOT was not supplied}"
: "${PDF_LIST:?PDF_LIST was not supplied}"
: "${RUN_PREFIX:?RUN_PREFIX was not supplied}"
: "${ARRAY_OFFSET:?ARRAY_OFFSET was not supplied}"

THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"

GLOBAL_INDEX=$((ARRAY_OFFSET + SLURM_ARRAY_TASK_ID))
SAMPLE_NUMBER=$((GLOBAL_INDEX + 1))
PDF_NAME="$(sed -n "${SAMPLE_NUMBER}p" "$PDF_LIST")"

if [[ -z "$PDF_NAME" || "$PDF_NAME" == */* || "$PDF_NAME" == *\\* ]]; then
    echo "Missing or unsafe PDF entry at line $SAMPLE_NUMBER: $PDF_NAME" >&2
    exit 1
fi

PDF_ROOT="$(realpath -e -- "$PDF_ROOT")"
PDF_PATH="$(realpath -e -- "$PDF_ROOT/$PDF_NAME")"

case "$PDF_PATH" in
    "$PDF_ROOT"/*) ;;
    *) echo "PDF path escapes the expected root: $PDF_PATH" >&2; exit 1 ;;
esac

PDF_STEM="${PDF_NAME%.*}"
SAFE_STEM="$(printf '%s' "$PDF_STEM" | tr -cs '[:alnum:]_-' '_' | sed 's/^_*//; s/_*$//')"
SAFE_STEM="${SAFE_STEM:-pdf}"
RUN_NAME="$(printf '%s_%06d_%s' "$RUN_PREFIX" "$SAMPLE_NUMBER" "$SAFE_STEM")"

export PDF_PATH RUN_NAME
unset FORM_SCHEMA_PATH

echo "Global index: $GLOBAL_INDEX"
echo "PDF:          $PDF_NAME"
echo "Run name:     $RUN_NAME"
bash "$PROJECT_ROOT/slurm/final/run_final_cpu.sh"
