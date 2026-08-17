#!/bin/bash

set -euo pipefail
umask 0077

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
OUTPUT_ROOT="$PROJECT_ROOT/local-data/warc-pdfs-20k"
WORKER="$PROJECT_ROOT/slurm/warc-extraction/run_balanced_pdf_collection.sh"

if [[ ! -f "$WORKER" ]]; then
    echo "Collection worker not found: $WORKER" >&2
    exit 1
fi

mkdir -p \
    "$OUTPUT_ROOT/pdfs" \
    "$OUTPUT_ROOT/manifests" \
    "$OUTPUT_ROOT/collection-logs"

JOB_ID="$(sbatch --parsable "$WORKER")"

echo "Balanced WARC PDF collection submitted."
echo "Job ID: $JOB_ID"
echo "Target PDFs: 20000"
echo "Output: $OUTPUT_ROOT"
echo "Manifest: $OUTPUT_ROOT/manifests/pdf_corpus.jsonl"
