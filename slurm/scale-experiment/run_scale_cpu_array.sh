#!/bin/bash -l

#SBATCH --job-name=pdf-scale-cpu
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%A_%a.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%A_%a.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=7G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail
umask 0077

: "${PROJECT_ROOT:?PROJECT_ROOT was not supplied}"
: "${DOCUMENT_MANIFEST:?DOCUMENT_MANIFEST was not supplied}"
: "${RUN_PREFIX:?RUN_PREFIX was not supplied}"
: "${ARRAY_OFFSET:?ARRAY_OFFSET was not supplied}"
: "${EXPERIMENT_ROOT:?EXPERIMENT_ROOT was not supplied}"
: "${RUN_FOLDER_LIST:?RUN_FOLDER_LIST was not supplied}"
: "${GPU_QUEUE_ROOT:?GPU_QUEUE_ROOT was not supplied}"
: "${CPU_ATTEMPT_LEDGER_ROOT:?CPU_ATTEMPT_LEDGER_ROOT was not supplied}"

START_EPOCH="$(date +%s)"

THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"

if [[ -n "${INDEX_LIST:-}" ]]; then
    GLOBAL_INDEX="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$INDEX_LIST")"

    if [[ ! "$GLOBAL_INDEX" =~ ^[0-9]+$ ]]; then
        echo "Missing global index for array task $SLURM_ARRAY_TASK_ID" >&2
        exit 1
    fi
else
    GLOBAL_INDEX=$((ARRAY_OFFSET + SLURM_ARRAY_TASK_ID))
fi
SAMPLE_NUMBER=$((GLOBAL_INDEX + 1))
DOCUMENT_JSON="$(sed -n "${SAMPLE_NUMBER}p" "$DOCUMENT_MANIFEST")"

if [[ -z "$DOCUMENT_JSON" ]]; then
    echo "Missing normalized document at line $SAMPLE_NUMBER" >&2
    exit 1
fi
mapfile -t document_values < <(python3 - "$DOCUMENT_JSON" <<'PY'
import json
import sys

document = json.loads(sys.argv[1])
print(document["document_id"])
print(document["effective_path"])
PY
)
DOCUMENT_ID="${document_values[0]:-}"
PDF_PATH="${document_values[1]:-}"
RUN_FOLDER="$(sed -n "${SAMPLE_NUMBER}p" "$RUN_FOLDER_LIST")"

if [[ ! "$DOCUMENT_ID" =~ ^[A-Za-z0-9_-]+$ || ! -f "$PDF_PATH" || \
      -z "$RUN_FOLDER" ]]; then
    echo "Invalid normalized document at line $SAMPLE_NUMBER" >&2
    exit 1
fi
RUN_NAME="$(basename -- "$RUN_FOLDER")"

export PDF_PATH RUN_NAME
export FAIL_IF_OUTPUT_EXISTS=1
export PAGE_CHECKPOINT_ROOT="${PAGE_CHECKPOINT_ROOT:-$EXPERIMENT_ROOT/page-checkpoints}"
export PAGE_CHECKPOINT_SCHEMA_VERSION="${PAGE_CHECKPOINT_SCHEMA_VERSION:-page-checkpoint-1.0}"

echo "Global index: $GLOBAL_INDEX"
echo "Document ID:  $DOCUMENT_ID"
echo "PDF:          $PDF_PATH"
echo "Run name:     $RUN_NAME"

QUEUE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/gpu_task_queue.py"
PRODUCER_ID="${SLURM_CLUSTER_NAME:-unknown}-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
export DOCUMENT_INDEX="$SAMPLE_NUMBER"
export PRODUCER_CLUSTER="${SLURM_CLUSTER_NAME:-unknown}"
export PRODUCER_JOB_ID="$SLURM_JOB_ID"
export PRODUCER_WORKER_ID="$PRODUCER_ID"
export RUN_FOLDER_LIST

LEDGER_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/cpu_attempt_ledger.py"
python3 "$LEDGER_SCRIPT" \
    begin \
    --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
    --document-id "$DOCUMENT_ID" \
    --cluster "${SLURM_CLUSTER_NAME:-unknown}" \
    --slurm-job-id "$SLURM_JOB_ID" \
    --array-index "$SLURM_ARRAY_TASK_ID" \
    --node "${HOSTNAME:-unknown}" > /dev/null

set +e
bash "$PROJECT_ROOT/slurm/final/run_final_cpu.sh"
cpu_status=$?
set -e

if (( cpu_status == 0 )); then
    set +e
    python3 "$QUEUE_SCRIPT" close-producer \
        --queue-root "$GPU_QUEUE_ROOT" \
        --document-index "$SAMPLE_NUMBER" \
        --page-count "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["page_count"])' "$RUN_FOLDER/pymupdf_inspection.json")"
    queue_status=$?
    set -e

    if (( queue_status != 0 )); then
        echo "GPU task publication failed with status $queue_status." >&2
        echo "The coordinator will retry publication from the durable CPU output." >&2
        cpu_status=$queue_status
    fi
fi

status_value="success"
MAX_RSS="$(sstat -M "${SLURM_CLUSTER_NAME:-}" \
    -j "${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.batch" \
    --noheader --parsable2 --format=MaxRSS 2>/dev/null | \
    awk -F '|' 'NF && $1 {print $1; exit}' || true)"
STDOUT_LOG="$PROJECT_ROOT/logs/scale-experiment/${SLURM_JOB_NAME}-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
STDERR_LOG="$PROJECT_ROOT/logs/scale-experiment/${SLURM_JOB_NAME}-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
ledger_arguments=(
    complete
    --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT"
    --document-id "$DOCUMENT_ID"
    --status success
    --state COMPLETED
    --exit-code 0:0
    --stdout-log "$STDOUT_LOG"
    --stderr-log "$STDERR_LOG"
)

if [[ -n "$MAX_RSS" ]]; then
    ledger_arguments+=(--max-rss "$MAX_RSS")
fi

if (( cpu_status != 0 )); then
    status_value="failed"
    failure_cause="extraction_error"
    error_excerpt="$(tail -n 200 "$STDOUT_LOG" "$STDERR_LOG" 2>/dev/null || true)"
    if grep -Eqi 'missing page (numbers?|images?)|stuck ocr[- ]thread' <<< "$error_excerpt" && \
       grep -Eqi 'timed out|timeout|stuck ocr[- ]thread' <<< "$error_excerpt"; then
        failure_cause="docling_timeout_with_missing_page_images"
    elif grep -Eqi 'out of memory|oom-kill|cuda out of memory' <<< "$error_excerpt"; then
        failure_cause="out_of_memory"
    elif grep -Eqi 'stale file handle|input/output error|container|prolog|module not found|dependency preflight' <<< "$error_excerpt"; then
        failure_cause="transient_environment"
    elif grep -Eqi 'invalid pdf|encrypted pdf|unsafe input' <<< "$error_excerpt"; then
        failure_cause="invalid_input"
    fi
    ledger_arguments=(
        complete
        --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT"
        --document-id "$DOCUMENT_ID"
        --status failed
        --state FAILED
        --exit-code "$cpu_status:0"
        --error "CPU extraction or queue publication failed with status $cpu_status"
        --failure-cause "$failure_cause"
        --stdout-log "$STDOUT_LOG"
        --stderr-log "$STDERR_LOG"
    )
    if [[ -n "$MAX_RSS" ]]; then
        ledger_arguments+=(--max-rss "$MAX_RSS")
    fi
fi

ledger_result="${SLURM_TMPDIR:-/tmp}/cpu-ledger-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}.json"
python3 "$LEDGER_SCRIPT" "${ledger_arguments[@]}" > "$ledger_result"
mapfile -t terminal_values < <(python3 - "$ledger_result" <<'PY'
import json
import sys

result = json.load(open(sys.argv[1], encoding="utf-8"))
document = result["document"]
print("true" if document["terminal"] else "false")
print(document["status"])
PY
)
is_terminal="${terminal_values[0]}"
document_status="${terminal_values[1]}"

if [[ "$document_status" == "success" ]]; then
    status_value="success"
else
    status_value="failed"
fi

if [[ "$is_terminal" == "true" && "$document_status" == "failed" ]]; then
    PRODUCER_FAILURE_COMMAND=(
        python3
        "$QUEUE_SCRIPT"
        producer-failed
        --queue-root "$GPU_QUEUE_ROOT"
        --document-index "$SAMPLE_NUMBER"
        --error "CPU retry policy exhausted after status $cpu_status"
        --cluster "${SLURM_CLUSTER_NAME:-unknown}"
        --slurm-job-id "$SLURM_JOB_ID"
        --worker-id "$PRODUCER_ID"
    )
    if [[ -d "$RUN_FOLDER" ]]; then
        PRODUCER_FAILURE_COMMAND+=(--run-folder "$RUN_FOLDER")
    fi
    "${PRODUCER_FAILURE_COMMAND[@]}" || \
        echo "Could not publish the terminal CPU producer failure." >&2
fi

if [[ "$is_terminal" != "true" ]]; then
    echo "CPU attempt ended with $document_status; coordinator will schedule the retry."
    exit 0
fi

status_file="$(printf '%s/cpu-status/%06d.status' "$EXPERIMENT_ROOT" "$SAMPLE_NUMBER")"
temporary_status="${status_file}.tmp.${SLURM_JOB_ID}.${SLURM_ARRAY_TASK_ID}"
printf '%s\n' "$status_value" > "$temporary_status"

if [[ -n "${CPU_TIMING_FOLDER:-}" ]]; then
    END_EPOCH="$(date +%s)"
    timing_file="$(printf '%s/%06d.tsv' "$CPU_TIMING_FOLDER" "$SAMPLE_NUMBER")"
    temporary_timing="${timing_file}.tmp.${SLURM_JOB_ID}.${SLURM_ARRAY_TASK_ID}"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$SAMPLE_NUMBER" "${SLURM_CLUSTER_NAME:-unknown}" "${HOSTNAME:-unknown}" \
        "$SLURM_JOB_ID" "$START_EPOCH" "$END_EPOCH" "$status_value" \
        > "$temporary_timing"
    mv -- "$temporary_timing" "$timing_file"
fi

# Publish status last so it means any requested timing record is complete.
mv -- "$temporary_status" "$status_file"

if (( cpu_status != 0 )); then
    echo "CPU extraction or queue publication failed with status $cpu_status; coordination will continue." >&2
fi
