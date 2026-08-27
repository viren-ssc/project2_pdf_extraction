#!/bin/bash -l

#SBATCH --job-name=unified-cpu
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/unified/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/unified/%x-%j.err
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
OUTPUT_ROOT="$(realpath -m -- "$PROJECT_ROOT/outputs/unified")"

# Validate environment input before it reaches the recursive cleanup below.
if [[ "$RUN_NAME" == "." || "$RUN_NAME" == ".." || \
      ! "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: $RUN_NAME" >&2
    exit 2
fi

OUTPUT_FOLDER="$(realpath -m -- "$OUTPUT_ROOT/$RUN_NAME")"

case "$OUTPUT_FOLDER" in
    "$OUTPUT_ROOT"/*) ;;
    *)
        echo "Output folder escapes the expected root: $OUTPUT_FOLDER" >&2
        exit 2
        ;;
esac

RAG_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python"
DOCLING_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-docling/bin/python"

UNIFIED_ROOT="$PROJECT_ROOT/scripts/text-extraction/document-routing/unified"

INSPECT_SCRIPT="$UNIFIED_ROOT/inspect_pdf.py"
DOCLING_SCRIPT="$UNIFIED_ROOT/process_docling.py"
FORM_SCRIPT="$UNIFIED_ROOT/process_forms.py"
READABLE_SCRIPT="$UNIFIED_ROOT/reconstruct_readable_forms.py"
FORM_SCHEMA="$UNIFIED_ROOT/form_schema.json"

source "$HOME/shared_cache_env.sh"

for python_path in "$RAG_PYTHON" "$DOCLING_PYTHON"
do
    if [[ ! -x "$python_path" ]]; then
        echo "Shared Python is missing or not executable: $python_path" >&2
        exit 1
    fi
done

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"

umask 0002

for required_file in \
    "$PDF_PATH" \
    "$INSPECT_SCRIPT" \
    "$DOCLING_SCRIPT" \
    "$FORM_SCRIPT" \
    "$READABLE_SCRIPT" \
    "$FORM_SCHEMA"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done

rm -rf -- "$OUTPUT_FOLDER"
mkdir -p "$OUTPUT_FOLDER"

echo "Source PDF: $PDF_PATH"
echo "Output: $OUTPUT_FOLDER"

"$RAG_PYTHON" "$INSPECT_SCRIPT" \
    --pdf "$PDF_PATH" \
    --output-folder "$OUTPUT_FOLDER"

"$DOCLING_PYTHON" "$DOCLING_SCRIPT" \
    --pdf "$PDF_PATH" \
    --output-folder "$OUTPUT_FOLDER" \
    --inspection-json "$OUTPUT_FOLDER/pymupdf_inspection.json" \
    --languages eng fra

"$DOCLING_PYTHON" "$FORM_SCRIPT" \
    --output-folder "$OUTPUT_FOLDER" \
    --schema "$FORM_SCHEMA"

"$DOCLING_PYTHON" "$READABLE_SCRIPT" \
    --output-folder "$OUTPUT_FOLDER" \
    --schema "$FORM_SCHEMA"
