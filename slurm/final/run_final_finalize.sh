#!/bin/bash -l

#SBATCH --job-name=pdf-finalize
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/final/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/final/%x-%j.err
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

: "${RUN_NAME:?RUN_NAME was not supplied}"

PROJECT_ROOT="${PROJECT_ROOT:-/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction}"
PROJECT2_OUTPUT_ROOT="${PROJECT2_OUTPUT_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache/project2-final-outputs}"
OUTPUT_ROOT="$(realpath -e -- "$PROJECT2_OUTPUT_ROOT")"

if [[ "$RUN_NAME" == "." || "$RUN_NAME" == ".." || \
      ! "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: $RUN_NAME" >&2
    exit 2
fi

OUTPUT_FOLDER="$(realpath -e -- "$OUTPUT_ROOT/${RUN_GROUP:+$RUN_GROUP/}$RUN_NAME")"
case "$OUTPUT_FOLDER" in
    "$OUTPUT_ROOT"/*) ;;
    *) echo "Output folder escapes the expected root: $OUTPUT_FOLDER" >&2; exit 2 ;;
esac
PIPELINE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/pipeline.py"
PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-docling/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    echo "Shared Docling Python is missing or not executable: $PYTHON" >&2
    exit 1
fi

if [[ ! -f "$PIPELINE_SCRIPT" ]]; then
    echo "Pipeline script not found: $PIPELINE_SCRIPT" >&2
    exit 1
fi

"$PYTHON" "$PIPELINE_SCRIPT" finalize \
    --output-folder "$OUTPUT_FOLDER" \
    --trusted-output-root "$OUTPUT_ROOT"
