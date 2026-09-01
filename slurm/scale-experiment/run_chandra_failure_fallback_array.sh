#!/bin/bash -l

#SBATCH --job-name=pdf-chandra-failure-fallback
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

for name in PROJECT_ROOT DOCUMENT_MANIFEST RUN_FOLDER_LIST INDEX_LIST \
    CPU_ATTEMPT_LEDGER_ROOT GPU_QUEUE_ROOT
do
    if [[ -z "${!name:-}" ]]; then
        echo "$name was not supplied" >&2
        exit 2
    fi
done

GLOBAL_INDEX="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$INDEX_LIST")"
if [[ ! "$GLOBAL_INDEX" =~ ^[0-9]+$ ]]; then
    echo "Invalid fallback document index: $GLOBAL_INDEX" >&2
    exit 2
fi
DOCUMENT_NUMBER=$((GLOBAL_INDEX + 1))
DOCUMENT_JSON="$(sed -n "${DOCUMENT_NUMBER}p" "$DOCUMENT_MANIFEST")"
RUN_FOLDER="$(sed -n "${DOCUMENT_NUMBER}p" "$RUN_FOLDER_LIST")"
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
LEDGER_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/cpu_attempt_ledger.py"
QUEUE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/gpu_task_queue.py"
PREPARER="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/prepare_chandra_failure_fallback.py"
RAG_PYTHON="${RAG_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python}"

source "$HOME/shared_cache_env.sh"
"$RAG_PYTHON" "$LEDGER_SCRIPT" begin \
    --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
    --document-id "$DOCUMENT_ID" \
    --cluster "${SLURM_CLUSTER_NAME:-unknown}" \
    --slurm-job-id "$SLURM_JOB_ID" \
    --array-index "$SLURM_ARRAY_TASK_ID" \
    --node "${HOSTNAME:-unknown}" > /dev/null

status=0
"$RAG_PYTHON" "$PREPARER" \
    --pdf "$PDF_PATH" \
    --run-folder "$RUN_FOLDER" \
    --document-id "$DOCUMENT_ID" || status=$?

if (( status == 0 )); then
    "$RAG_PYTHON" "$QUEUE_SCRIPT" publish-document \
        --queue-root "$GPU_QUEUE_ROOT" \
        --document-index "$DOCUMENT_NUMBER" \
        --run-folder "$RUN_FOLDER" \
        --run-folder-list "$RUN_FOLDER_LIST" \
        --cluster "${SLURM_CLUSTER_NAME:-unknown}" \
        --slurm-job-id "$SLURM_JOB_ID" \
        --worker-id "chandra-fallback-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}" || status=$?
fi

if (( status == 0 )); then
    "$RAG_PYTHON" "$LEDGER_SCRIPT" complete-fallback \
        --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
        --document-id "$DOCUMENT_ID" \
        --status success > /dev/null
else
    "$RAG_PYTHON" "$LEDGER_SCRIPT" complete-fallback \
        --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
        --document-id "$DOCUMENT_ID" \
        --status failed \
        --error "Fallback preparation or queue publication failed with status $status" \
        > /dev/null
fi

exit "$status"
