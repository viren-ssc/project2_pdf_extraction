#!/bin/bash

set -euo pipefail

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"

PDF_LIST="$PROJECT_ROOT/data/warc_pilot/pdf_list.txt"

CPU_SCRIPT="$PROJECT_ROOT/slurm/warc-pilot/run_warc_pilot_cpu_array.sh"
GPU_SCRIPT="$PROJECT_ROOT/slurm/warc-pilot/run_warc_pilot_gpu_array.sh"
FINAL_SCRIPT="$PROJECT_ROOT/slurm/warc-pilot/run_warc_pilot_finalize_array.sh"

LOG_FOLDER="$PROJECT_ROOT/logs/warc-pilot"

# These can be overridden when the submission script is run.
CPU_CONCURRENCY="${CPU_CONCURRENCY:-16}"
GPU_CONCURRENCY="${GPU_CONCURRENCY:-2}"
FINAL_CONCURRENCY="${FINAL_CONCURRENCY:-16}"

mkdir -p "$LOG_FOLDER"

for required_file in \
    "$PDF_LIST" \
    "$CPU_SCRIPT" \
    "$GPU_SCRIPT" \
    "$FINAL_SCRIPT"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done

PDF_COUNT="$(
    grep -cve '^[[:space:]]*$' "$PDF_LIST"
)"

if [[ "$PDF_COUNT" -eq 0 ]]; then
    echo "The PDF list is empty: $PDF_LIST" >&2
    exit 1
fi

LAST_INDEX=$((PDF_COUNT - 1))

echo "Submitting WARC pilot arrays"
echo "PDF count:             $PDF_COUNT"
echo "CPU concurrency:       $CPU_CONCURRENCY"
echo "GPU concurrency:       $GPU_CONCURRENCY"
echo "Finalize concurrency:  $FINAL_CONCURRENCY"
echo

CPU_JOB="$(
    sbatch --parsable \
        --array="0-${LAST_INDEX}%${CPU_CONCURRENCY}" \
        --export="ALL,PDF_LIST=$PDF_LIST" \
        "$CPU_SCRIPT"
)"

GPU_JOB="$(
    sbatch --parsable \
        --array="0-${LAST_INDEX}%${GPU_CONCURRENCY}" \
        --dependency="aftercorr:$CPU_JOB" \
        --export="ALL,PDF_LIST=$PDF_LIST" \
        "$GPU_SCRIPT"
)"

FINAL_JOB="$(
    sbatch --parsable \
        --array="0-${LAST_INDEX}%${FINAL_CONCURRENCY}" \
        --dependency="aftercorr:$GPU_JOB" \
        --export="ALL,PDF_LIST=$PDF_LIST" \
        "$FINAL_SCRIPT"
)"

SUBMISSION_RECORD="$LOG_FOLDER/submission_$(date +%Y%m%d_%H%M%S).txt"

{
    echo "PDF count: $PDF_COUNT"
    echo "CPU array job: $CPU_JOB"
    echo "GPU array job: $GPU_JOB"
    echo "Finalize array job: $FINAL_JOB"
    echo "CPU concurrency: $CPU_CONCURRENCY"
    echo "GPU concurrency: $GPU_CONCURRENCY"
    echo "Finalize concurrency: $FINAL_CONCURRENCY"
} > "$SUBMISSION_RECORD"

echo "WARC pilot submitted."
echo "CPU array job:      $CPU_JOB"
echo "GPU array job:      $GPU_JOB"
echo "Finalize array job: $FINAL_JOB"
echo "Submission record:  $SUBMISSION_RECORD"
