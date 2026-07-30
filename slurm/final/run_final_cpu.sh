#!/bin/bash -l

#SBATCH --job-name=pdf-final-cpu
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/final/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/final/%x-%j.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail

: "${PDF_PATH:?PDF_PATH was not supplied}"
: "${RUN_NAME:?RUN_NAME was not supplied}"

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
OUTPUT_FOLDER="$PROJECT_ROOT/outputs/final/$RUN_NAME"
PIPELINE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/pipeline.py"

RAG_PYTHON="/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-rag/bin/python"
DOCLING_PYTHON="/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-docling/bin/python"

source "$HOME/shared_cache_env.sh"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"
umask 0002

for required_file in "$PDF_PATH" "$PIPELINE_SCRIPT"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done

# A fresh output folder prevents old files from being mistaken for new results.
rm -rf "$OUTPUT_FOLDER"
mkdir -p "$OUTPUT_FOLDER"

echo "Source PDF: $PDF_PATH"
echo "Output folder: $OUTPUT_FOLDER"

# PyMuPDF lives in canai-rag.
"$RAG_PYTHON" "$PIPELINE_SCRIPT" inspect \
    --pdf "$PDF_PATH" \
    --output-folder "$OUTPUT_FOLDER"

# Build the Docling command as an array so the optional schema path is handled
# safely even when a folder name contains spaces.
EXTRACT_COMMAND=(
    "$DOCLING_PYTHON"
    "$PIPELINE_SCRIPT"
    extract
    --pdf "$PDF_PATH"
    --output-folder "$OUTPUT_FOLDER"
    --inspection-json "$OUTPUT_FOLDER/pymupdf_inspection.json"
    --languages eng fra
)

# A form schema is optional. Use it only for a known form template.
if [[ -n "${FORM_SCHEMA_PATH:-}" ]]; then
    if [[ ! -f "$FORM_SCHEMA_PATH" ]]; then
        echo "Form schema not found: $FORM_SCHEMA_PATH" >&2
        exit 1
    fi

    EXTRACT_COMMAND+=(--form-schema "$FORM_SCHEMA_PATH")
fi

"${EXTRACT_COMMAND[@]}"
