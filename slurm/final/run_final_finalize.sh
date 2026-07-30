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

: "${RUN_NAME:?RUN_NAME was not supplied}"

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
OUTPUT_FOLDER="$PROJECT_ROOT/outputs/final/$RUN_NAME"
PIPELINE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/pipeline.py"
PYTHON="/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-docling/bin/python"

if [[ ! -f "$PIPELINE_SCRIPT" ]]; then
    echo "Pipeline script not found: $PIPELINE_SCRIPT" >&2
    exit 1
fi

"$PYTHON" "$PIPELINE_SCRIPT" finalize \
    --output-folder "$OUTPUT_FOLDER"
