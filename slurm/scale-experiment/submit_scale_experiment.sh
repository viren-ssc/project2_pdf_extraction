#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/canai_projects/project2_pdf_extraction}"
PDF_ROOT="${PDF_ROOT:?Set PDF_ROOT to the directory containing the PDFs}"
SOURCE_PDF_LIST="${SOURCE_PDF_LIST:?Set SOURCE_PDF_LIST to the input manifest}"
VALID_PDF_LIST="${VALID_PDF_LIST:-$PROJECT_ROOT/outputs/scale-manifests/valid_pdf_list.txt}"
INVALID_REPORT="${INVALID_REPORT:-$PROJECT_ROOT/outputs/scale-manifests/invalid_payloads.tsv}"
RUN_PREFIX="${RUN_PREFIX:-scale_20k}"
CPU_CONCURRENCY="${CPU_CONCURRENCY:-16}"
GPU_WORKERS="${GPU_WORKERS:-32}"
GPU_CONCURRENCY="${GPU_CONCURRENCY:-2}"
FINAL_CONCURRENCY="${FINAL_CONCURRENCY:-16}"
ARRAY_CHUNK_SIZE="${ARRAY_CHUNK_SIZE:-1000}"

if [[ ! "$RUN_PREFIX" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
    echo "RUN_PREFIX must contain only letters, numbers, underscores, and hyphens." >&2
    exit 2
fi

for setting in CPU_CONCURRENCY GPU_WORKERS GPU_CONCURRENCY \
    FINAL_CONCURRENCY ARRAY_CHUNK_SIZE
do
    value="${!setting}"

    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "$setting must be a positive integer: $value" >&2
        exit 2
    fi
done

VALIDATOR="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/validate_pdf_manifest.py"
CPU_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_scale_cpu_array.sh"
COORDINATOR="$PROJECT_ROOT/slurm/scale-experiment/run_scale_coordinator.sh"

mkdir -p "$PROJECT_ROOT/logs/scale-experiment"
mkdir -p "$(dirname "$VALID_PDF_LIST")" "$(dirname "$INVALID_REPORT")"

python3 "$VALIDATOR" \
    --input-list "$SOURCE_PDF_LIST" \
    --pdf-root "$PDF_ROOT" \
    --valid-list "$VALID_PDF_LIST" \
    --invalid-report "$INVALID_REPORT"

NUM_PDFS="$(awk 'NF {count += 1} END {print count + 0}' "$VALID_PDF_LIST")"

if (( NUM_PDFS == 0 )); then
    echo "No valid PDFs are available." >&2
    exit 2
fi

COMMON_EXPORT="ALL,PROJECT_ROOT=$PROJECT_ROOT,PDF_ROOT=$PDF_ROOT,PDF_LIST=$VALID_PDF_LIST,RUN_PREFIX=$RUN_PREFIX"
CPU_JOB_IDS=()

for ((offset=0; offset<NUM_PDFS; offset+=ARRAY_CHUNK_SIZE)); do
    remaining=$((NUM_PDFS - offset))
    count=$((remaining < ARRAY_CHUNK_SIZE ? remaining : ARRAY_CHUNK_SIZE))
    job_id="$(sbatch --parsable \
        --array="0-$((count - 1))%${CPU_CONCURRENCY}" \
        --export="$COMMON_EXPORT,ARRAY_OFFSET=$offset" \
        "$CPU_SCRIPT")"
    CPU_JOB_IDS+=("$job_id")
    echo "CPU chunk offset $offset: $job_id"
done

dependency="afterok:$(IFS=:; echo "${CPU_JOB_IDS[*]}")"
coordinator_job="$(sbatch --parsable \
    --dependency="$dependency" \
    --export="ALL,PROJECT_ROOT=$PROJECT_ROOT,PDF_LIST=$VALID_PDF_LIST,RUN_PREFIX=$RUN_PREFIX,NUM_PDFS=$NUM_PDFS,GPU_WORKERS=$GPU_WORKERS,GPU_CONCURRENCY=$GPU_CONCURRENCY,FINAL_CONCURRENCY=$FINAL_CONCURRENCY,ARRAY_CHUNK_SIZE=$ARRAY_CHUNK_SIZE" \
    "$COORDINATOR")"

echo "Coordinator job: $coordinator_job"
echo "Validated PDFs:  $NUM_PDFS"
echo "GPU workers:     $GPU_WORKERS"
echo "GPU concurrency: $GPU_CONCURRENCY"
