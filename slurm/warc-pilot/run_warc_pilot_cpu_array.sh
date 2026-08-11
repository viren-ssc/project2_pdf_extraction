#!/bin/bash -l

#SBATCH --job-name=warc-pilot-cpu
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/warc-pilot/%x-%A_%a.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/warc-pilot/%x-%A_%a.err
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

THREADS="${SLURM_CPUS_PER_TASK:-1}"

export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"


PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
PDF_ROOT="$(realpath -e -- "$PROJECT_ROOT/samples/warc_pdf_samples/all")"
PDF_LIST="${PDF_LIST:-$PROJECT_ROOT/data/warc_pilot/pdf_list.txt}"

# SLURM array indexes start at zero, while sed line numbers start at one.
SAMPLE_NUMBER=$((SLURM_ARRAY_TASK_ID + 1))

PDF_NAME="$(
    sed -n "${SAMPLE_NUMBER}p" "$PDF_LIST"
)"

if [[ -z "$PDF_NAME" ]]; then
    echo "No PDF was found for array task $SLURM_ARRAY_TASK_ID" >&2
    exit 1
fi

if [[ "$PDF_NAME" == "." || "$PDF_NAME" == ".." || \
      "$PDF_NAME" == */* || "$PDF_NAME" == *\\* ]]; then
    echo "Unsafe PDF manifest entry: $PDF_NAME" >&2
    exit 1
fi

PDF_PATH="$(realpath -e -- "$PDF_ROOT/$PDF_NAME")"

case "$PDF_PATH" in
    "$PDF_ROOT"/*) ;;
    *)
        echo "PDF path escapes the expected root: $PDF_PATH" >&2
        exit 1
        ;;
esac

if [[ ! -f "$PDF_PATH" ]]; then
    echo "PDF not found: $PDF_PATH" >&2
    exit 1
fi

# Remove the extension and replace unsafe filename characters.
PDF_STEM="${PDF_NAME%.*}"

SAFE_STEM="$(
    printf '%s' "$PDF_STEM" \
      | tr -cs '[:alnum:]_-' '_' \
      | sed 's/^_*//; s/_*$//'
)"

if [[ -z "$SAFE_STEM" ]]; then
    SAFE_STEM="pdf"
fi

RUN_PREFIX="${RUN_PREFIX:-warc_pilot}"

RUN_NAME="$(
    printf '%s_%03d_%s' \
        "$RUN_PREFIX" \
      "$SAMPLE_NUMBER" \
      "$SAFE_STEM"
)"

export PDF_PATH
export RUN_NAME

# No synthetic form schema is used for unknown WARC documents.
unset FORM_SCHEMA_PATH

echo "Array task:   $SLURM_ARRAY_TASK_ID"
echo "Sample:       $SAMPLE_NUMBER"
echo "PDF:          $PDF_NAME"
echo "Run name:     $RUN_NAME"

bash "$PROJECT_ROOT/slurm/final/run_final_cpu.sh"
