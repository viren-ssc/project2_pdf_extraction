#!/bin/bash -l

#SBATCH --job-name=unified-final
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/unified/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/unified/%x-%j.err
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

: "${RUN_NAME:?RUN_NAME was not supplied}"

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
OUTPUT_FOLDER="$PROJECT_ROOT/outputs/unified/$RUN_NAME"

PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-docling/bin/python"
UNIFIED_ROOT="$PROJECT_ROOT/scripts/text-extraction/document-routing/unified"

if [[ ! -x "$PYTHON" ]]; then
    echo "Shared Docling Python is missing or not executable: $PYTHON" >&2
    exit 1
fi

FINALIZE_SCRIPT="$UNIFIED_ROOT/finalize_output.py"
APPEND_SCRIPT="$UNIFIED_ROOT/append_readable_forms.py"

for required_file in \
    "$FINALIZE_SCRIPT" \
    "$APPEND_SCRIPT"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done

"$PYTHON" "$FINALIZE_SCRIPT" \
    --output-folder "$OUTPUT_FOLDER"

"$PYTHON" "$APPEND_SCRIPT" \
    --output-folder "$OUTPUT_FOLDER"
