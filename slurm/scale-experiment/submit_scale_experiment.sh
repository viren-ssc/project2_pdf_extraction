#!/usr/bin/env bash

set -euo pipefail
umask 0077

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/canai_projects/project2_pdf_extraction}"
PROJECT2_STORAGE_ROOT="${PROJECT2_STORAGE_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache}"
PROJECT2_PDF_ROOT="${PROJECT2_PDF_ROOT:-$PROJECT2_STORAGE_ROOT/project2-warc-pdfs-20k/pdfs}"
PROJECT2_OUTPUT_ROOT="${PROJECT2_OUTPUT_ROOT:-$PROJECT2_STORAGE_ROOT/project2-final-outputs}"
PROJECT2_STATE_ROOT="${PROJECT2_STATE_ROOT:-$PROJECT2_STORAGE_ROOT/project2-scale-manifests}"
PDF_ROOT="${PDF_ROOT:-$PROJECT2_PDF_ROOT}"
SOURCE_PDF_LIST="${SOURCE_PDF_LIST:?Set SOURCE_PDF_LIST to the input manifest}"
RUN_PREFIX="${RUN_PREFIX:-scale_20k}"
RUN_GROUP="${RUN_GROUP:-$RUN_PREFIX}"
CPU_CONCURRENCY="${CPU_CONCURRENCY:-16}"
GPU_WORKERS="${GPU_WORKERS:-32}"
GPU_CONCURRENCY="${GPU_CONCURRENCY:-2}"
FINAL_CONCURRENCY="${FINAL_CONCURRENCY:-16}"
ARRAY_CHUNK_SIZE="${ARRAY_CHUNK_SIZE:-1000}"
EXPERIMENT_ROOT="$(realpath -m -- "$PROJECT2_STATE_ROOT/$RUN_PREFIX")"
PROJECT2_OUTPUT_ROOT="$(realpath -m -- "$PROJECT2_OUTPUT_ROOT")"
RUN_OUTPUT_ROOT="$(realpath -m -- "$PROJECT2_OUTPUT_ROOT/$RUN_GROUP")"
VALID_PDF_LIST="$EXPERIMENT_ROOT/valid_pdf_list.txt"
INVALID_REPORT="$EXPERIMENT_ROOT/invalid_payloads.tsv"
IMMUTABLE_SOURCE_LIST="$EXPERIMENT_ROOT/source_pdf_list.txt"
RUN_FOLDER_LIST="$EXPERIMENT_ROOT/run_folders.txt"
STATUS_FOLDER="$EXPERIMENT_ROOT/cpu-status"

if [[ ! "$RUN_PREFIX" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
    echo "RUN_PREFIX must contain only letters, numbers, underscores, and hyphens." >&2
    exit 2
fi

if [[ ! "$RUN_GROUP" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
    echo "RUN_GROUP must contain only letters, numbers, underscores, and hyphens." >&2
    exit 2
fi

if [[ "$(dirname -- "$RUN_OUTPUT_ROOT")" != "$PROJECT2_OUTPUT_ROOT" || \
      "$(basename -- "$RUN_OUTPUT_ROOT")" != "$RUN_GROUP" ]]; then
    echo "RUN_GROUP must resolve to a direct child of PROJECT2_OUTPUT_ROOT." >&2
    exit 2
fi

if [[ "$RUN_OUTPUT_ROOT" == "$EXPERIMENT_ROOT" || \
      "$RUN_OUTPUT_ROOT" == "$EXPERIMENT_ROOT/"* || \
      "$EXPERIMENT_ROOT" == "$RUN_OUTPUT_ROOT/"* ]]; then
    echo "Experiment state and document outputs must use disjoint directory trees." >&2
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

mkdir -m 700 -p "$PROJECT_ROOT/logs/scale-experiment"
chmod 700 "$PROJECT_ROOT/logs/scale-experiment"
mkdir -m 700 -p "$(dirname "$EXPERIMENT_ROOT")"
chmod 700 "$(dirname "$EXPERIMENT_ROOT")"

if [[ -e "$EXPERIMENT_ROOT" ]]; then
    echo "Experiment exists; choose a new RUN_PREFIX: $EXPERIMENT_ROOT" >&2
    exit 2
fi

if [[ -e "$RUN_OUTPUT_ROOT" ]]; then
    echo "Run output group exists; choose a new RUN_PREFIX or RUN_GROUP: $RUN_OUTPUT_ROOT" >&2
    exit 2
fi
mkdir -m 700 -p "$PROJECT2_OUTPUT_ROOT"
if ! mkdir -m 700 "$EXPERIMENT_ROOT"; then
    echo "Could not claim experiment directory: $EXPERIMENT_ROOT" >&2
    exit 2
fi
if ! mkdir -m 700 "$RUN_OUTPUT_ROOT"; then
    rmdir -- "$EXPERIMENT_ROOT" || \
        echo "Could not remove empty experiment claim: $EXPERIMENT_ROOT" >&2
    echo "Could not claim run output group: $RUN_OUTPUT_ROOT" >&2
    exit 2
fi
mkdir -m 700 "$STATUS_FOLDER"

cp -- "$SOURCE_PDF_LIST" "$IMMUTABLE_SOURCE_LIST"

python3 "$VALIDATOR" \
    --input-list "$IMMUTABLE_SOURCE_LIST" \
    --pdf-root "$PDF_ROOT" \
    --valid-list "$VALID_PDF_LIST" \
    --invalid-report "$INVALID_REPORT"

NUM_PDFS="$(awk 'NF {count += 1} END {print count + 0}' "$VALID_PDF_LIST")"

if (( NUM_PDFS == 0 )); then
    echo "No valid PDFs are available." >&2
    exit 2
fi

SAMPLE_NUMBER=0

while IFS= read -r PDF_NAME
do
    [[ -n "$PDF_NAME" ]] || continue
    SAMPLE_NUMBER=$((SAMPLE_NUMBER + 1))
    PDF_STEM="${PDF_NAME%.*}"
    SAFE_STEM="$(printf '%s' "$PDF_STEM" | tr -cs '[:alnum:]_-' '_' | sed 's/^_*//; s/_*$//')"
    SAFE_STEM="${SAFE_STEM:-pdf}"
    RUN_NAME="$(printf '%s_%06d_%s' "$RUN_PREFIX" "$SAMPLE_NUMBER" "$SAFE_STEM")"
    RUN_FOLDER="$RUN_OUTPUT_ROOT/$RUN_NAME"

    if [[ -e "$RUN_FOLDER" ]]; then
        echo "Refusing to overwrite existing output: $RUN_FOLDER" >&2
        exit 2
    fi

    printf '%s\n' "$RUN_FOLDER" >> "$RUN_FOLDER_LIST"
done < "$VALID_PDF_LIST"

# Queued jobs consume these experiment-scoped snapshots without modifying them.
chmod 0400 "$IMMUTABLE_SOURCE_LIST" "$VALID_PDF_LIST" \
    "$INVALID_REPORT" "$RUN_FOLDER_LIST"

for export_value in "$PROJECT_ROOT" "$PDF_ROOT" "$VALID_PDF_LIST" \
    "$RUN_PREFIX" "$EXPERIMENT_ROOT" "$RUN_FOLDER_LIST" "$HOME" "$PATH"
do
    if [[ "$export_value" == *','* || "$export_value" == *$'\n'* ]]; then
        echo "SLURM export values cannot contain commas or newlines." >&2
        exit 2
    fi
done

COMMON_EXPORT="PROJECT_ROOT=$PROJECT_ROOT,PROJECT2_OUTPUT_ROOT=$PROJECT2_OUTPUT_ROOT,RUN_GROUP=$RUN_GROUP,PDF_ROOT=$PDF_ROOT,PDF_LIST=$VALID_PDF_LIST,RUN_PREFIX=$RUN_PREFIX,EXPERIMENT_ROOT=$EXPERIMENT_ROOT,HOME=$HOME,PATH=$PATH"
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

dependency="afterany:$(IFS=:; echo "${CPU_JOB_IDS[*]}")"
coordinator_job="$(sbatch --parsable \
    --dependency="$dependency" \
    --export="PROJECT_ROOT=$PROJECT_ROOT,PROJECT2_OUTPUT_ROOT=$PROJECT2_OUTPUT_ROOT,PROJECT2_STATE_ROOT=$PROJECT2_STATE_ROOT,RUN_GROUP=$RUN_GROUP,PDF_LIST=$VALID_PDF_LIST,RUN_PREFIX=$RUN_PREFIX,NUM_PDFS=$NUM_PDFS,GPU_WORKERS=$GPU_WORKERS,GPU_CONCURRENCY=$GPU_CONCURRENCY,FINAL_CONCURRENCY=$FINAL_CONCURRENCY,ARRAY_CHUNK_SIZE=$ARRAY_CHUNK_SIZE,EXPERIMENT_ROOT=$EXPERIMENT_ROOT,RUN_FOLDER_LIST=$RUN_FOLDER_LIST,HOME=$HOME,PATH=$PATH" \
    "$COORDINATOR")"

echo "Coordinator job: $coordinator_job"
echo "Validated PDFs:  $NUM_PDFS"
echo "GPU workers:     $GPU_WORKERS"
echo "GPU concurrency: $GPU_CONCURRENCY"
