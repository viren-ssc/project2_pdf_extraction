#!/bin/bash

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/canai_projects/project2_pdf_extraction}"
PDF_ROOT="$PROJECT_ROOT/data/document_routing_sample/pdfs"
SUBMIT_SCRIPT="$PROJECT_ROOT/slurm/unified/submit_unified_pipeline.sh"
LOG_FOLDER="$PROJECT_ROOT/logs/evaluation"
SUBMISSION_LOG="$LOG_FOLDER/synthetic_submission_$(date +%Y%m%d_%H%M%S).log"

PDFS=(
    "01_digital_text.pdf"
    "01_scanned_text.pdf"
    "02_digital_table.pdf"
    "02_scanned_table.pdf"
    "03_digital_form.pdf"
    "03_scanned_form.pdf"
    "04_digital_chart.pdf"
    "04_scanned_chart.pdf"
    "05_digital_mixed.pdf"
    "05_scanned_mixed.pdf"
)

mkdir -p "$LOG_FOLDER"

if [[ ! -x "$SUBMIT_SCRIPT" ]]; then
    echo "Unified submit script is missing or not executable: $SUBMIT_SCRIPT" >&2
    exit 1
fi

echo "Synthetic evaluation submission" | tee "$SUBMISSION_LOG"
echo "Started: $(date --iso-8601=seconds)" | tee -a "$SUBMISSION_LOG"
echo | tee -a "$SUBMISSION_LOG"

for pdf_name in "${PDFS[@]}"
do
    pdf_path="$PDF_ROOT/$pdf_name"
    run_stem="${pdf_name%.pdf}"
    run_name="eval_${run_stem}"

    if [[ ! -f "$pdf_path" ]]; then
        echo "Missing PDF: $pdf_path" | tee -a "$SUBMISSION_LOG" >&2
        exit 1
    fi

    echo "========================================" | tee -a "$SUBMISSION_LOG"
    echo "PDF: $pdf_name" | tee -a "$SUBMISSION_LOG"
    echo "Run: $run_name" | tee -a "$SUBMISSION_LOG"

    bash "$SUBMIT_SCRIPT" \
        "$pdf_path" \
        "$run_name" \
        2>&1 | tee -a "$SUBMISSION_LOG"

    echo | tee -a "$SUBMISSION_LOG"
done

echo "All ten pipelines were submitted." | tee -a "$SUBMISSION_LOG"
echo "Submission log: $SUBMISSION_LOG" | tee -a "$SUBMISSION_LOG"
echo
echo "Wait until all finalization jobs complete, then submit:"
echo
echo "  sbatch $PROJECT_ROOT/slurm/evaluation/run_evaluation_summary.sh"
