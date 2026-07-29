#!/bin/bash -l

#SBATCH --job-name=form-widget-test
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/docling/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/docling/%x-%j.err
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

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"

DIGITAL_PDF="$PROJECT_ROOT/data/document_routing_sample/pdfs/03_digital_form.pdf"

SCANNED_MARKDOWN="$PROJECT_ROOT/outputs/document-routing/docling-forms/scanned/document.md"

GROUND_TRUTH="$PROJECT_ROOT/data/document_routing_sample/ground_truth/expected_content.json"

OUTPUT_FOLDER="$PROJECT_ROOT/outputs/document-routing/form-widget-comparison"

PYTHON_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/compare_form_widgets.py"

PYTHON="/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-rag/bin/python"


for required_file in \
    "$DIGITAL_PDF" \
    "$SCANNED_MARKDOWN" \
    "$GROUND_TRUTH" \
    "$PYTHON_SCRIPT"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done


if [[ ! -x "$PYTHON" ]]; then
    echo "Python interpreter not found: $PYTHON" >&2
    exit 1
fi


rm -rf "$OUTPUT_FOLDER"


"$PYTHON" "$PYTHON_SCRIPT" \
    --digital-pdf "$DIGITAL_PDF" \
    --scanned-markdown "$SCANNED_MARKDOWN" \
    --ground-truth-json "$GROUND_TRUTH" \
    --output-folder "$OUTPUT_FOLDER"
