#!/bin/bash -l

#SBATCH --job-name=pdf-scale-final
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%A_%a.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%A_%a.err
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

: "${PROJECT_ROOT:?PROJECT_ROOT was not supplied}"
: "${RUN_FOLDER_LIST:?RUN_FOLDER_LIST was not supplied}"
: "${FINALIZATION_QUEUE_ROOT:?FINALIZATION_QUEUE_ROOT was not supplied}"
: "${INDEX_LIST:?INDEX_LIST was not supplied}"
: "${RESERVATION_ID:?RESERVATION_ID was not supplied}"
: "${FINAL_STATUS_FOLDER:?FINAL_STATUS_FOLDER was not supplied}"
: "${FINAL_TIMING_FOLDER:?FINAL_TIMING_FOLDER was not supplied}"

START_EPOCH="$(date +%s)"
DOCUMENT_INDEX="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$INDEX_LIST")"

if [[ ! "$DOCUMENT_INDEX" =~ ^[1-9][0-9]*$ ]]; then
    echo "Missing document index for array task $SLURM_ARRAY_TASK_ID" >&2
    exit 1
fi

RUN_FOLDER="$(sed -n "${DOCUMENT_INDEX}p" "$RUN_FOLDER_LIST")"

if [[ -z "$RUN_FOLDER" ]]; then
    echo "Missing run folder at line $DOCUMENT_INDEX" >&2
    exit 1
fi

RUN_NAME="$(basename -- "$RUN_FOLDER")"
export RUN_NAME

QUEUE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/finalization_queue.py"
WORKER_ID="${SLURM_CLUSTER_NAME:-unknown}-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
CLAIM_FOLDER="${SLURM_TMPDIR:-/tmp}/pdf-finalization-claims"
CLAIM_FILE="$CLAIM_FOLDER/$WORKER_ID.json"
OUTCOME_FILE="$CLAIM_FOLDER/$WORKER_ID.outcome"
mkdir -m 700 -p "$CLAIM_FOLDER"

set +e
python3 "$QUEUE_SCRIPT" claim \
    --queue-root "$FINALIZATION_QUEUE_ROOT" \
    --document-index "$DOCUMENT_INDEX" \
    --cluster "${SLURM_CLUSTER_NAME:-unknown}" \
    --slurm-job-id "$SLURM_JOB_ID" \
    --worker-id "$WORKER_ID" \
    --claim-file "$CLAIM_FILE"
claim_status=$?
set -e

if (( claim_status == 3 )); then
    echo "Document $DOCUMENT_INDEX is already claimed or terminal."
    exit 0
fi

if (( claim_status != 0 )); then
    echo "Could not claim document $DOCUMENT_INDEX." >&2
    exit "$claim_status"
fi

heartbeat_failure="$CLAIM_FOLDER/$WORKER_ID.heartbeat-failed"
heartbeat_seconds="${FINALIZATION_HEARTBEAT_SECONDS:-60}"
(
    while sleep "$heartbeat_seconds"
    do
        if ! python3 "$QUEUE_SCRIPT" heartbeat \
            --queue-root "$FINALIZATION_QUEUE_ROOT" \
            --claim-file "$CLAIM_FILE" > /dev/null
        then
            printf 'lease_refresh_failed\n' > "$heartbeat_failure"
            exit 1
        fi
    done
) &
heartbeat_pid=$!

set +e
bash "$PROJECT_ROOT/slurm/final/run_final_finalize.sh"
final_status=$?
set -e
kill "$heartbeat_pid" 2>/dev/null || true
wait "$heartbeat_pid" 2>/dev/null || true

if [[ -f "$heartbeat_failure" ]]; then
    python3 "$QUEUE_SCRIPT" abandon \
        --queue-root "$FINALIZATION_QUEUE_ROOT" \
        --claim-file "$CLAIM_FILE" \
        --reason "Finalization lease heartbeat failed" > /dev/null
    echo "Finalization infrastructure failed; command attempt was not consumed." >&2
    exit 0
fi

status_value="failed"
pipeline_complete="unknown"

if (( final_status == 0 )); then
    status_value="success"

    if grep -Eq '"pipeline_complete"[[:space:]]*:[[:space:]]*true' \
        "$RUN_FOLDER/run_summary.json"; then
        pipeline_complete="true"
    else
        pipeline_complete="false"
        status_value="failed"
    fi
fi

completion_command=(
    python3
    "$QUEUE_SCRIPT"
    complete
    --queue-root "$FINALIZATION_QUEUE_ROOT"
    --claim-file "$CLAIM_FILE"
    --status "$status_value"
    --pipeline-complete "$pipeline_complete"
    --outcome-file "$OUTCOME_FILE"
)

if (( final_status != 0 )); then
    completion_command+=(--error "Finalization command exited with status $final_status")
fi

"${completion_command[@]}" > /dev/null
outcome="$(<"$OUTCOME_FILE")"

if [[ "$outcome" == "success" ]]; then
    status_value="success"
else
    status_value="failed"
fi

if [[ "$outcome" != "retry_pending" ]]; then
    END_EPOCH="$(date +%s)"
    status_file="$(printf '%s/%06d.status' "$FINAL_STATUS_FOLDER" "$DOCUMENT_INDEX")"
    timing_file="$(printf '%s/%06d.tsv' "$FINAL_TIMING_FOLDER" "$DOCUMENT_INDEX")"
    temporary_status="${status_file}.tmp.${SLURM_JOB_ID}.${SLURM_ARRAY_TASK_ID}"
    temporary_timing="${timing_file}.tmp.${SLURM_JOB_ID}.${SLURM_ARRAY_TASK_ID}"
    printf '%s\n' "$status_value" > "$temporary_status"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$DOCUMENT_INDEX" "${SLURM_CLUSTER_NAME:-unknown}" \
        "${HOSTNAME:-unknown}" "$SLURM_JOB_ID" "$START_EPOCH" \
        "$END_EPOCH" "$status_value" > "$temporary_timing"
    mv -- "$temporary_timing" "$timing_file"
    # Publish status last so it means the timing record is complete.
    mv -- "$temporary_status" "$status_file"
fi

exit "$final_status"
