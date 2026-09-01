#!/usr/bin/env bash

set -euo pipefail
umask 0077

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/canai_projects/project2_pdf_extraction}"
PDF_ROOT="${PDF_ROOT:?Set PDF_ROOT to the directory containing the PDFs}"
SOURCE_PDF_LIST="${SOURCE_PDF_LIST:?Set SOURCE_PDF_LIST to the 100-record manifest}"
RUN_PREFIX="${RUN_PREFIX:-multicluster_100_v1}"
CPU_CONCURRENCY="${CPU_CONCURRENCY:-25}"
CPU_CPUS_PER_TASK="${CPU_CPUS_PER_TASK:-2}"
CPU_MEMORY="${CPU_MEMORY:-7G}"
FINAL_CONCURRENCY="${FINAL_CONCURRENCY:-25}"
FINALIZATION_BATCH_SIZE="${FINALIZATION_BATCH_SIZE:-100}"
FINALIZATION_MAX_ATTEMPTS="${FINALIZATION_MAX_ATTEMPTS:-3}"
FINALIZATION_CLAIM_LEASE_SECONDS="${FINALIZATION_CLAIM_LEASE_SECONDS:-900}"
FINALIZATION_SUBMISSION_LEASE_SECONDS="${FINALIZATION_SUBMISSION_LEASE_SECONDS:-3600}"
V100_WORKERS="${V100_WORKERS:-12}"
A100_WORKERS="${A100_WORKERS:-48}"
GPU_TASK_MAX_ATTEMPTS="${GPU_TASK_MAX_ATTEMPTS:-3}"
GPU_CLAIM_LEASE_SECONDS="${GPU_CLAIM_LEASE_SECONDS:-900}"
GPU_WORKER_IDLE_SECONDS="${GPU_WORKER_IDLE_SECONDS:-30}"
GPU_WORKER_MAX_TASKS="${GPU_WORKER_MAX_TASKS:-1000}"
POLL_SECONDS="${POLL_SECONDS:-30}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-100800}"
CHANDRA_ROUTING_MODE="${CHANDRA_ROUTING_MODE:-shadow}"
CHANDRA_ENDPOINT_FILE="${CHANDRA_ENDPOINT_FILE:-}"

if [[ "$CHANDRA_ROUTING_MODE" == "enabled" && \
      ! -f "$CHANDRA_ENDPOINT_FILE" ]]; then
    echo "Enabled routing requires a readable CHANDRA_ENDPOINT_FILE." >&2
    exit 2
fi

if [[ ! "$RUN_PREFIX" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
    echo "RUN_PREFIX must contain only letters, numbers, underscores, and hyphens." >&2
    exit 2
fi

for setting in CPU_CONCURRENCY CPU_CPUS_PER_TASK FINAL_CONCURRENCY \
    GPU_TASK_MAX_ATTEMPTS \
    GPU_CLAIM_LEASE_SECONDS GPU_WORKER_IDLE_SECONDS GPU_WORKER_MAX_TASKS \
    FINALIZATION_BATCH_SIZE FINALIZATION_MAX_ATTEMPTS \
    FINALIZATION_CLAIM_LEASE_SECONDS FINALIZATION_SUBMISSION_LEASE_SECONDS \
    POLL_SECONDS TIMEOUT_SECONDS
do
    value="${!setting}"

    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "$setting must be a positive integer: $value" >&2
        exit 2
    fi
done

if [[ ! "$CPU_MEMORY" =~ ^[1-9][0-9]*[KMGT]$ ]]; then
    echo "CPU_MEMORY must be a positive SLURM memory value such as 7G." >&2
    exit 2
fi

for setting in V100_WORKERS A100_WORKERS
do
    value="${!setting}"

    if [[ ! "$value" =~ ^[0-9]+$ ]]; then
        echo "$setting must be a nonnegative integer: $value" >&2
        exit 2
    fi
done

if (( V100_WORKERS + A100_WORKERS == 0 )); then
    echo "At least one V100 or A100 worker must be requested." >&2
    exit 2
fi

if (( TIMEOUT_SECONDS > 100800 )); then
    echo "TIMEOUT_SECONDS cannot exceed 100800 for the 30-hour coordinator." >&2
    exit 2
fi

EXPERIMENT_ROOT="$PROJECT_ROOT/outputs/scale-manifests/$RUN_PREFIX"
VALID_PDF_LIST="$EXPERIMENT_ROOT/valid_pdf_list.txt"
INVALID_REPORT="$EXPERIMENT_ROOT/invalid_payloads.tsv"
IMMUTABLE_SOURCE_LIST="$EXPERIMENT_ROOT/source_pdf_list.txt"
RUN_FOLDER_LIST="$EXPERIMENT_ROOT/run_folders.txt"
INDEX_FOLDER="$EXPERIMENT_ROOT/indices"
CPU_STATUS_FOLDER="$EXPERIMENT_ROOT/cpu-status"
CPU_TIMING_FOLDER="$EXPERIMENT_ROOT/cpu-timing"
GPU_QUEUE_ROOT="$EXPERIMENT_ROOT/gpu-queue"
FINALIZATION_QUEUE_ROOT="$EXPERIMENT_ROOT/finalize-queue"
FINAL_STATUS_FOLDER="$EXPERIMENT_ROOT/final-status"
FINAL_TIMING_FOLDER="$EXPERIMENT_ROOT/final-timing"
VALIDATOR="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/validate_pdf_manifest.py"
QUEUE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/gpu_task_queue.py"
FINALIZATION_QUEUE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/finalization_queue.py"
CPU_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_scale_cpu_array.sh"
COORDINATOR="$PROJECT_ROOT/slurm/scale-experiment/run_multicluster_coordinator.sh"
CLUSTERS=(gpsc5 gpsc6 gpsc7 gpsc8)

mkdir -m 700 -p "$PROJECT_ROOT/logs/scale-experiment"
chmod 700 "$PROJECT_ROOT/logs/scale-experiment"
mkdir -m 700 -p "$(dirname "$EXPERIMENT_ROOT")"

if ! mkdir -m 700 "$EXPERIMENT_ROOT"; then
    echo "Experiment exists; choose a new RUN_PREFIX: $EXPERIMENT_ROOT" >&2
    exit 2
fi

mkdir -m 700 "$INDEX_FOLDER" "$CPU_STATUS_FOLDER" "$CPU_TIMING_FOLDER" \
    "$FINAL_STATUS_FOLDER" "$FINAL_TIMING_FOLDER"

python3 - "$EXPERIMENT_ROOT/resource_configuration.json" \
    "$CPU_CPUS_PER_TASK" "$CPU_MEMORY" "$CPU_CONCURRENCY" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
configuration = {
    "cpu_cpus_per_pdf": int(sys.argv[2]),
    "cpu_memory_per_pdf": sys.argv[3],
    "cpu_array_concurrency_per_cluster": int(sys.argv[4]),
}
path.write_text(
    json.dumps(configuration, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
PY
chmod 0400 "$EXPERIMENT_ROOT/resource_configuration.json"

cp -- "$SOURCE_PDF_LIST" "$IMMUTABLE_SOURCE_LIST"

python3 "$VALIDATOR" \
    --input-list "$IMMUTABLE_SOURCE_LIST" \
    --pdf-root "$PDF_ROOT" \
    --valid-list "$VALID_PDF_LIST" \
    --invalid-report "$INVALID_REPORT"

ORIGINAL_RECORDS="$(awk 'NF {count += 1} END {print count + 0}' "$IMMUTABLE_SOURCE_LIST")"
NUM_PDFS="$(awk 'NF {count += 1} END {print count + 0}' "$VALID_PDF_LIST")"

if (( NUM_PDFS == 0 )); then
    echo "No valid PDFs are available." >&2
    exit 2
fi

for cluster in "${CLUSTERS[@]}"
do
    : > "$INDEX_FOLDER/$cluster.txt"
done

sample_number=0
while IFS= read -r pdf_name
do
    [[ -n "$pdf_name" ]] || continue
    sample_number=$((sample_number + 1))
    pdf_stem="${pdf_name%.*}"
    safe_stem="$(printf '%s' "$pdf_stem" | tr -cs '[:alnum:]_-' '_' | sed 's/^_*//; s/_*$//')"
    safe_stem="${safe_stem:-pdf}"
    run_name="$(printf '%s_%06d_%s' "$RUN_PREFIX" "$sample_number" "$safe_stem")"
    run_folder="$PROJECT_ROOT/outputs/final/$run_name"

    if [[ -e "$run_folder" ]]; then
        echo "Refusing to overwrite existing output: $run_folder" >&2
        exit 2
    fi

    printf '%s\n' "$run_folder" >> "$RUN_FOLDER_LIST"
    cluster="${CLUSTERS[$(((sample_number - 1) % ${#CLUSTERS[@]}))]}"
    printf '%s\n' "$((sample_number - 1))" >> "$INDEX_FOLDER/$cluster.txt"
done < "$VALID_PDF_LIST"

chmod 0400 "$IMMUTABLE_SOURCE_LIST" "$VALID_PDF_LIST" "$INVALID_REPORT" \
    "$RUN_FOLDER_LIST" "$INDEX_FOLDER"/*.txt

python3 "$QUEUE_SCRIPT" initialize \
    --queue-root "$GPU_QUEUE_ROOT" \
    --experiment-root "$EXPERIMENT_ROOT" \
    --trusted-output-root "$PROJECT_ROOT/outputs/final" \
    --run-prefix "$RUN_PREFIX" \
    --expected-producers "$NUM_PDFS" \
    --max-attempts "$GPU_TASK_MAX_ATTEMPTS" \
    --lease-seconds "$GPU_CLAIM_LEASE_SECONDS"

python3 "$FINALIZATION_QUEUE_SCRIPT" initialize \
    --queue-root "$FINALIZATION_QUEUE_ROOT" \
    --gpu-queue-root "$GPU_QUEUE_ROOT" \
    --run-folder-list "$RUN_FOLDER_LIST" \
    --expected-documents "$NUM_PDFS" \
    --max-attempts "$FINALIZATION_MAX_ATTEMPTS" \
    --lease-seconds "$FINALIZATION_CLAIM_LEASE_SECONDS" \
    --submission-lease-seconds "$FINALIZATION_SUBMISSION_LEASE_SECONDS"

for export_value in "$PROJECT_ROOT" "$PDF_ROOT" "$VALID_PDF_LIST" \
    "$RUN_PREFIX" "$EXPERIMENT_ROOT" "$RUN_FOLDER_LIST" \
    "$CPU_TIMING_FOLDER" "$GPU_QUEUE_ROOT" "$FINALIZATION_QUEUE_ROOT" \
    "$HOME" "$PATH"
do
    if [[ "$export_value" == *','* || "$export_value" == *$'\n'* ]]; then
        echo "SLURM export values cannot contain commas or newlines." >&2
        exit 2
    fi
done

COMMON_EXPORT="PROJECT_ROOT=$PROJECT_ROOT,PDF_ROOT=$PDF_ROOT,PDF_LIST=$VALID_PDF_LIST,RUN_PREFIX=$RUN_PREFIX,EXPERIMENT_ROOT=$EXPERIMENT_ROOT,RUN_FOLDER_LIST=$RUN_FOLDER_LIST,CPU_TIMING_FOLDER=$CPU_TIMING_FOLDER,GPU_QUEUE_ROOT=$GPU_QUEUE_ROOT,CHANDRA_ROUTING_MODE=$CHANDRA_ROUTING_MODE,HOME=$HOME,PATH=$PATH"
JOB_FILE="$EXPERIMENT_ROOT/job_ids.tsv"
SUBMITTED_EPOCH="$(date +%s)"
printf 'stage\tcluster\tjob_id\n' > "$JOB_FILE"

for cluster in "${CLUSTERS[@]}"
do
    index_list="$INDEX_FOLDER/$cluster.txt"
    task_count="$(awk 'NF {count += 1} END {print count + 0}' "$index_list")"
    (( task_count > 0 )) || continue
    if submission="$(sbatch --parsable \
        --clusters="$cluster" \
        --job-name="pdf-scale-cpu-$cluster" \
        --output="$PROJECT_ROOT/logs/scale-experiment/pdf-scale-cpu-$cluster-%A_%a.out" \
        --error="$PROJECT_ROOT/logs/scale-experiment/pdf-scale-cpu-$cluster-%A_%a.err" \
        --array="0-$((task_count - 1))%${CPU_CONCURRENCY}" \
        --cpus-per-task="$CPU_CPUS_PER_TASK" \
        --mem="$CPU_MEMORY" \
        --export="$COMMON_EXPORT,ARRAY_OFFSET=0,INDEX_LIST=$index_list" \
        "$CPU_SCRIPT")"; then
        job_id="${submission%%;*}"

        if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
            echo "Unexpected CPU job ID: $submission" >&2
            exit 1
        fi

        printf 'cpu\t%s\t%s\n' "$cluster" "$job_id" >> "$JOB_FILE"
        echo "CPU array on $cluster: $job_id ($task_count PDFs)"
    else
        echo "CPU submission failed on $cluster; marking its PDFs failed." >&2
        printf 'cpu_submit_failed\t%s\t-\n' "$cluster" >> "$JOB_FILE"

        while IFS= read -r global_index
        do
            printf 'failed\n' > "$(printf '%s/%06d.status' \
                "$CPU_STATUS_FOLDER" "$((global_index + 1))")"
        done < "$index_list"
    fi
done

COORDINATOR_EXPORT="PROJECT_ROOT=$PROJECT_ROOT,RUN_PREFIX=$RUN_PREFIX,NUM_PDFS=$NUM_PDFS,ORIGINAL_RECORDS=$ORIGINAL_RECORDS,EXPERIMENT_ROOT=$EXPERIMENT_ROOT,RUN_FOLDER_LIST=$RUN_FOLDER_LIST,INDEX_FOLDER=$INDEX_FOLDER,GPU_QUEUE_ROOT=$GPU_QUEUE_ROOT,FINALIZATION_QUEUE_ROOT=$FINALIZATION_QUEUE_ROOT,FINAL_STATUS_FOLDER=$FINAL_STATUS_FOLDER,FINAL_TIMING_FOLDER=$FINAL_TIMING_FOLDER,V100_WORKERS=$V100_WORKERS,A100_WORKERS=$A100_WORKERS,GPU_WORKER_IDLE_SECONDS=$GPU_WORKER_IDLE_SECONDS,GPU_WORKER_MAX_TASKS=$GPU_WORKER_MAX_TASKS,FINAL_CONCURRENCY=$FINAL_CONCURRENCY,FINALIZATION_BATCH_SIZE=$FINALIZATION_BATCH_SIZE,POLL_SECONDS=$POLL_SECONDS,TIMEOUT_SECONDS=$TIMEOUT_SECONDS,SUBMITTED_EPOCH=$SUBMITTED_EPOCH,JOB_FILE=$JOB_FILE,CHANDRA_ROUTING_MODE=$CHANDRA_ROUTING_MODE,CHANDRA_ENDPOINT_FILE=$CHANDRA_ENDPOINT_FILE,HOME=$HOME,PATH=$PATH"
if ! coordinator_submission="$(sbatch --parsable \
    --clusters=gpsc5 \
    --export="$COORDINATOR_EXPORT" \
    "$COORDINATOR")"; then
    chmod 0400 "$JOB_FILE"
    echo "Coordinator submission failed. Accepted CPU jobs remain recorded in:" >&2
    echo "  $JOB_FILE" >&2
    echo "Cancel only those accepted jobs with:" >&2
    awk -F '\t' 'NR > 1 && $3 ~ /^[0-9]+$/ {
        printf "  scancel -M %s %s\n", $2, $3
    }' "$JOB_FILE" >&2
    exit 1
fi
coordinator_job="${coordinator_submission%%;*}"

if [[ ! "$coordinator_job" =~ ^[0-9]+$ ]]; then
    echo "Unexpected coordinator job ID: $coordinator_submission" >&2
    exit 1
fi

printf 'coordinator\tgpsc5\t%s\n' "$coordinator_job" >> "$JOB_FILE"
chmod 0400 "$JOB_FILE"
job_file_ready="$EXPERIMENT_ROOT/job_ids_ready.tmp.$BASHPID"
printf '%s\n' "$(date +%s)" > "$job_file_ready"
mv -- "$job_file_ready" "$EXPERIMENT_ROOT/job_ids_ready"

echo "Multi-cluster experiment submitted."
echo "Original records: $ORIGINAL_RECORDS"
echo "Valid PDFs:      $NUM_PDFS"
echo "Coordinator:     $coordinator_job on gpsc5"
echo "GPU workers:     $V100_WORKERS V100, $A100_WORKERS A100"
echo "CPU per PDF:     $CPU_CPUS_PER_TASK CPU, $CPU_MEMORY memory"
echo "CPU concurrency: $CPU_CONCURRENCY eligible tasks per cluster"
echo "GPU task retries: $GPU_TASK_MAX_ATTEMPTS attempts, ${GPU_CLAIM_LEASE_SECONDS}s lease"
echo "Experiment root: $EXPERIMENT_ROOT"
