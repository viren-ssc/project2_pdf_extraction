#!/usr/bin/env bash

set -euo pipefail


PROJECT_ROOT="${PROJECT_ROOT:-$HOME/canai_projects/project2_pdf_extraction}"
PROJECT2_STORAGE_ROOT="${PROJECT2_STORAGE_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache}"
PROJECT2_OUTPUT_ROOT="${PROJECT2_OUTPUT_ROOT:-$PROJECT2_STORAGE_ROOT/project2-final-outputs}"

PDF_ROOT="${PDF_ROOT:-$PROJECT_ROOT/samples/warc_pdf_samples/all}"

SOURCE_PDF_LIST="${SOURCE_PDF_LIST:-$PROJECT_ROOT/data/warc_pilot/pdf_list.txt}"
VALID_PDF_LIST="${VALID_PDF_LIST:-$PROJECT_ROOT/data/warc_pilot/valid_pdf_list.txt}"
INVALID_PDF_REPORT="${INVALID_PDF_REPORT:-$PROJECT_ROOT/data/warc_pilot/invalid_payloads.tsv}"

VALIDATOR="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/validate_pdf_manifest.py"

CPU_SCRIPT="$PROJECT_ROOT/slurm/warc-pilot/run_warc_pilot_cpu_array.sh"

GPU_SCRIPT="$PROJECT_ROOT/slurm/warc-pilot/run_warc_pilot_gpu_array.sh"

FINAL_SCRIPT="$PROJECT_ROOT/slurm/warc-pilot/run_warc_pilot_finalize_array.sh"

RUN_PREFIX="${RUN_PREFIX:-warc_pilot}"

CPU_CONCURRENCY="${CPU_CONCURRENCY:-16}"
GPU_CONCURRENCY="${GPU_CONCURRENCY:-2}"
FINAL_CONCURRENCY="${FINAL_CONCURRENCY:-16}"


echo "============================================================"
echo "Validating WARC payloads"
echo "============================================================"
echo "PDF root:       $PDF_ROOT"
echo "Source list:    $SOURCE_PDF_LIST"
echo "Valid list:     $VALID_PDF_LIST"
echo "Invalid report: $INVALID_PDF_REPORT"
echo


python3 "$VALIDATOR" \
    --input-list "$SOURCE_PDF_LIST" \
    --pdf-root "$PDF_ROOT" \
    --valid-list "$VALID_PDF_LIST" \
    --invalid-report "$INVALID_PDF_REPORT"


NUM_PDFS="$(
    awk '
        NF {
            count += 1
        }

        END {
            print count + 0
        }
    ' "$VALID_PDF_LIST"
)"


if (( NUM_PDFS == 0 )); then
    echo "No valid PDFs are available."
    echo "No Slurm jobs were submitted."
    exit 2
fi


LAST_INDEX=$((NUM_PDFS - 1))


echo
echo "============================================================"
echo "Submitting arrays for $NUM_PDFS valid PDFs"
echo "============================================================"
echo "Array range: 0-$LAST_INDEX"
echo


COMMON_EXPORT="ALL,RUN_GROUP=,PROJECT_ROOT=$PROJECT_ROOT,PROJECT2_OUTPUT_ROOT=$PROJECT2_OUTPUT_ROOT,PDF_ROOT=$PDF_ROOT,PDF_LIST=$VALID_PDF_LIST,RUN_PREFIX=$RUN_PREFIX"


CPU_JOB="$(
    sbatch \
        --parsable \
        --array="0-${LAST_INDEX}%${CPU_CONCURRENCY}" \
        --export="$COMMON_EXPORT" \
        "$CPU_SCRIPT"
)"


GPU_JOB="$(
    sbatch \
        --parsable \
        --array="0-${LAST_INDEX}%${GPU_CONCURRENCY}" \
        --dependency="aftercorr:$CPU_JOB" \
        --export="$COMMON_EXPORT" \
        "$GPU_SCRIPT"
)"


FINAL_JOB="$(
    sbatch \
        --parsable \
        --array="0-${LAST_INDEX}%${FINAL_CONCURRENCY}" \
        --dependency="aftercorr:$GPU_JOB" \
        --export="$COMMON_EXPORT" \
        "$FINAL_SCRIPT"
)"


echo "CPU array:      $CPU_JOB"
echo "GPU array:      $GPU_JOB"
echo "Finalize array: $FINAL_JOB"

echo
echo "Pipeline:"
echo "  CPU task N -> GPU task N -> finalize task N"

echo
echo "Invalid payloads were excluded before sbatch."
