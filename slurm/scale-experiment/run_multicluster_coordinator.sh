#!/bin/bash -l

#SBATCH --job-name=pdf-multicluster-coordinate
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%j.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=30:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail
umask 0077

for name in PROJECT_ROOT RUN_PREFIX NUM_PDFS ORIGINAL_RECORDS EXPERIMENT_ROOT \
    RUN_FOLDER_LIST INDEX_FOLDER GPU_QUEUE_ROOT FINAL_STATUS_FOLDER \
    FINAL_TIMING_FOLDER V100_WORKERS A100_WORKERS GPU_WORKER_IDLE_SECONDS \
    GPU_WORKER_MAX_TASKS FINAL_CONCURRENCY POLL_SECONDS TIMEOUT_SECONDS \
    SUBMITTED_EPOCH JOB_FILE
do
    if [[ -z "${!name:-}" ]]; then
        echo "$name was not supplied" >&2
        exit 2
    fi
done

CPU_STATUS_FOLDER="$EXPERIMENT_ROOT/cpu-status"
SUCCESSFUL_RUN_LIST="$EXPERIMENT_ROOT/successful_run_folders.txt"
CPU_FAILURE_REPORT="$EXPERIMENT_ROOT/cpu_failures.tsv"
FINAL_FAILURE_REPORT="$EXPERIMENT_ROOT/final_failures.tsv"
SUMMARIZER="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/summarize_multicluster_experiment.py"
QUEUE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/gpu_task_queue.py"
GPU_WORKER_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_shared_gpu_worker.sh"
GPU_SUBMISSION_REPORT="$EXPERIMENT_ROOT/gpu_worker_submissions.tsv"
FINAL_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_scale_finalize_array.sh"
CLUSTERS=(gpsc5 gpsc6 gpsc7 gpsc8)
COORDINATOR_STARTED="$(date +%s)"
DEADLINE_EPOCH=$((COORDINATOR_STARTED + TIMEOUT_SECONDS))
SETTLE_DEADLINE_EPOCH=$((COORDINATOR_STARTED + 107400))

count_markers() {
    find "$1" -maxdepth 1 -type f -name '*.status' -printf '.' | wc -c
}

wait_for_markers() {
    folder="$1"
    expected="$2"
    label="$3"
    deadline="${4:-$DEADLINE_EPOCH}"
    while (( $(count_markers "$folder") < expected )); do
        now="$(date +%s)"

        if (( now >= deadline )); then
            echo "Timed out waiting for $label markers in $folder" >&2
            return 1
        fi

        echo "Waiting for $label: $(count_markers "$folder") of $expected"
        sleep "$POLL_SECONDS"
    done
}

mark_missing_range_failed() {
    folder="$1"
    first="$2"
    last="$3"
    width="$4"

    for ((index=first; index<=last; index++)); do
        status_file="$(printf "%s/%0${width}d.status" "$folder" "$index")"

        if [[ ! -f "$status_file" ]]; then
            temporary_status="${status_file}.tmp.${SLURM_JOB_ID}"
            printf 'failed\n' > "$temporary_status"
            mv -- "$temporary_status" "$status_file"
        fi
    done
}

record_job() {
    stage="$1"
    cluster="$2"
    submission="$3"
    job_id="${submission%%;*}"

    if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
        echo "Unexpected $stage job ID: $submission" >&2
        exit 1
    fi

    chmod 0600 "$JOB_FILE"
    printf '%s\t%s\t%s\n' "$stage" "$cluster" "$job_id" >> "$JOB_FILE"
    chmod 0400 "$JOB_FILE"
    printf '%s' "$job_id"
}

cancel_and_settle_jobs() {
    stage_pattern="$1"
    jobs=()

    while IFS=$'\t' read -r stage cluster job_id
    do
        if [[ "$stage" =~ $stage_pattern && "$job_id" =~ ^[0-9]+$ ]]; then
            jobs+=("$cluster:$job_id")
            scancel -M "$cluster" "$job_id" || true
        fi
    done < "$JOB_FILE"

    for item in "${jobs[@]}"
    do
        cluster="${item%%:*}"
        job_id="${item##*:}"

        while true; do
            if ! queue_output="$(squeue -h -M "$cluster" -j "$job_id")"; then
                echo "Could not confirm job state: $job_id on $cluster" >&2
                return 1
            fi

            if [[ -z "$queue_output" ]]; then
                break
            fi

            if (( $(date +%s) >= SETTLE_DEADLINE_EPOCH )); then
                echo "Job did not settle before the coordinator buffer ended: " \
                    "$job_id on $cluster" >&2
                return 1
            fi

            sleep 5
        done
    done
}

write_summary() {
    partial_args=()

    if [[ "${PARTIAL_REPORT:-0}" == "1" ]]; then
        partial_args+=(--partial)
    fi

    python3 "$SUMMARIZER" \
        --experiment-root "$EXPERIMENT_ROOT" \
        --run-folder-list "$RUN_FOLDER_LIST" \
        --original-records "$ORIGINAL_RECORDS" \
        --submitted-epoch "$SUBMITTED_EPOCH" \
        "${partial_args[@]}"
}

submit_gpu_pool() {
    cluster="$1"
    gpu_target="$2"
    workers="$3"
    partition="$4"
    account="$5"
    container_comment="$6"

    (( workers > 0 )) || return 0

    worker_export="PROJECT_ROOT=$PROJECT_ROOT,GPU_QUEUE_ROOT=$GPU_QUEUE_ROOT,GPU_TARGET=$gpu_target,WORKER_CLUSTER=$cluster,GPU_WORKER_IDLE_SECONDS=$GPU_WORKER_IDLE_SECONDS,GPU_WORKER_MAX_TASKS=$GPU_WORKER_MAX_TASKS,HOME=$HOME,PATH=$PATH"
    submission_epoch="$(date +%s)"
    submit_command=(
        sbatch
        --parsable
        "--clusters=$cluster"
        "--partition=$partition"
        "--account=$account"
        "--job-name=pdf-shared-gpu-$cluster"
        "--output=$PROJECT_ROOT/logs/scale-experiment/pdf-shared-gpu-$cluster-%A_%a.out"
        "--error=$PROJECT_ROOT/logs/scale-experiment/pdf-shared-gpu-$cluster-%A_%a.err"
        "--array=0-$((workers - 1))%${workers}"
        "--export=$worker_export"
    )

    if [[ -n "$container_comment" ]]; then
        submit_command+=("--comment=$container_comment")
    fi

    submit_command+=("$GPU_WORKER_SCRIPT")

    if submission="$("${submit_command[@]}")"; then
        job_id="$(record_job "gpu_worker_$gpu_target" "$cluster" "$submission")"
        printf 'gpu_worker_%s\t%s\t%s\t%s\t%s\t%s\tsuccess\t\n' \
            "$gpu_target" "$cluster" "$gpu_target" "$job_id" \
            "$workers" "$submission_epoch" >> "$GPU_SUBMISSION_REPORT"
        GPU_POOL_SUBMISSIONS=$((GPU_POOL_SUBMISSIONS + 1))
        echo "Shared $gpu_target worker pool on $cluster: $job_id ($workers workers)"
    else
        printf 'gpu_worker_%s\t%s\t%s\t-\t%s\t%s\tfailed\tsbatch_failed\n' \
            "$gpu_target" "$cluster" "$gpu_target" \
            "$workers" "$submission_epoch" >> "$GPU_SUBMISSION_REPORT"
        GPU_SUBMISSION_FAILURES=$((GPU_SUBMISSION_FAILURES + 1))
        echo "Shared $gpu_target worker submission failed on $cluster." >&2
    fi
}

for export_value in "$PROJECT_ROOT" "$GPU_QUEUE_ROOT" "$HOME" "$PATH"
do
    if [[ "$export_value" == *','* || "$export_value" == *$'\n'* ]]; then
        echo "GPU worker export values cannot contain commas or newlines." >&2
        exit 2
    fi
done

JOB_FILE_READY="$EXPERIMENT_ROOT/job_ids_ready"
JOB_FILE_READY_DEADLINE=$((COORDINATOR_STARTED + 300))

while [[ ! -f "$JOB_FILE_READY" ]]
do
    if (( $(date +%s) >= JOB_FILE_READY_DEADLINE )); then
        echo "Timed out waiting for the submitter to finish job_ids.tsv." >&2
        exit 1
    fi

    sleep 1
done

printf 'stage\tcluster\tgpu_target\tjob_id\trequested_workers\tsubmitted_epoch\tstatus\terror\n' \
    > "$GPU_SUBMISSION_REPORT"
GPU_POOL_SUBMISSIONS=0
GPU_SUBMISSION_FAILURES=0

submit_gpu_pool \
    gpsc5 \
    v100 \
    "$V100_WORKERS" \
    gpu_v100 \
    ssc_dsai__gpu_v100 \
    ""
submit_gpu_pool \
    gpsc7 \
    a100 \
    "$A100_WORKERS" \
    gpu_a100 \
    ssc_dsai__gpu_a100 \
    "image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu24.04"
chmod 0400 "$GPU_SUBMISSION_REPORT"

CPU_TIMED_OUT=0
if ! wait_for_markers "$CPU_STATUS_FOLDER" "$NUM_PDFS" "CPU"; then
    cancel_and_settle_jobs '^cpu$'
    mark_missing_range_failed "$CPU_STATUS_FOLDER" 1 "$NUM_PDFS" 6
    CPU_TIMED_OUT=1
fi

: > "$SUCCESSFUL_RUN_LIST"
: > "$CPU_FAILURE_REPORT"
line_number=0
while IFS= read -r run_folder
do
    [[ -n "$run_folder" ]] || continue
    line_number=$((line_number + 1))
    status_file="$(printf '%s/%06d.status' "$CPU_STATUS_FOLDER" "$line_number")"
    status="$(<"$status_file")"

    if [[ "$status" == "success" && -f "$run_folder/routing_manifest.json" && \
          -f "$run_folder/document.md" ]]; then
        printf '%s\n' "$run_folder" >> "$SUCCESSFUL_RUN_LIST"
    else
        printf '%06d\t%s\t%s\n' "$line_number" "$status" "$run_folder" \
            >> "$CPU_FAILURE_REPORT"
    fi
done < "$RUN_FOLDER_LIST"

chmod 0400 "$SUCCESSFUL_RUN_LIST" "$CPU_FAILURE_REPORT"
SUCCESSFUL_RUNS="$(awk 'NF {count += 1} END {print count + 0}' "$SUCCESSFUL_RUN_LIST")"

if (( CPU_TIMED_OUT == 1 )); then
    PARTIAL_REPORT=1
    production_reason="cpu_deadline_missing_producer_status"
else
    production_reason="missing_producer_status"
fi

python3 "$QUEUE_SCRIPT" production-complete \
    --queue-root "$GPU_QUEUE_ROOT" \
    --missing-reason "$production_reason"

GPU_TIMED_OUT=0

if (( GPU_POOL_SUBMISSIONS == 0 )); then
    PARTIAL_REPORT=1
    python3 "$QUEUE_SCRIPT" stop \
        --queue-root "$GPU_QUEUE_ROOT" \
        --reason "all_gpu_worker_submissions_failed"
    python3 "$QUEUE_SCRIPT" fail-open-tasks \
        --queue-root "$GPU_QUEUE_ROOT" \
        --reason "No GPU worker pool was submitted successfully"
else
    while ! python3 "$QUEUE_SCRIPT" status \
        --queue-root "$GPU_QUEUE_ROOT" \
        --complete-only
    do
        if (( $(date +%s) >= DEADLINE_EPOCH )); then
            GPU_TIMED_OUT=1
            PARTIAL_REPORT=1
            python3 "$QUEUE_SCRIPT" stop \
                --queue-root "$GPU_QUEUE_ROOT" \
                --reason "coordinator_gpu_deadline"

            GPU_WORKERS_SETTLED=1

            if ! cancel_and_settle_jobs '^gpu_worker_'; then
                GPU_WORKERS_SETTLED=0
                echo "One or more GPU worker jobs could not be settled." >&2
            fi

            if (( GPU_WORKERS_SETTLED == 1 )); then
                python3 "$QUEUE_SCRIPT" fail-open-tasks \
                    --queue-root "$GPU_QUEUE_ROOT" \
                    --reason "GPU queue did not finish before the coordinator deadline"
            fi
            break
        fi

        echo "Waiting for shared GPU queue: $(python3 "$QUEUE_SCRIPT" status \
            --queue-root "$GPU_QUEUE_ROOT" --summary-line)"
        sleep "$POLL_SECONDS"
    done

    if (( GPU_TIMED_OUT == 0 )); then
        python3 "$QUEUE_SCRIPT" stop \
            --queue-root "$GPU_QUEUE_ROOT" \
            --reason "queue_complete"

        if ! cancel_and_settle_jobs '^gpu_worker_'; then
            PARTIAL_REPORT=1
            echo "One or more completed GPU worker jobs could not be settled." >&2
        fi
    fi
fi

GPU_QUEUE_COMPLETE=1

if ! python3 "$QUEUE_SCRIPT" status \
    --queue-root "$GPU_QUEUE_ROOT" \
    --complete-only
then
    GPU_QUEUE_COMPLETE=0
    PARTIAL_REPORT=1
    echo "GPU queue still has nonterminal tasks after worker shutdown." >&2
fi

if (( GPU_QUEUE_COMPLETE == 0 )); then
    write_summary
    echo "Finalization was not submitted because the GPU queue is nonterminal." >&2
    exit 0
fi

for cluster in "${CLUSTERS[@]}"
do
    : > "$INDEX_FOLDER/final-$cluster.txt"
done

for ((index=0; index<SUCCESSFUL_RUNS; index++)); do
    cluster="${CLUSTERS[$((index % ${#CLUSTERS[@]}))]}"
    printf '%s\n' "$index" >> "$INDEX_FOLDER/final-$cluster.txt"
done

FINAL_COMMON="PROJECT_ROOT=$PROJECT_ROOT,RUN_FOLDER_LIST=$SUCCESSFUL_RUN_LIST,ARRAY_OFFSET=0,FINAL_STATUS_FOLDER=$FINAL_STATUS_FOLDER,FINAL_TIMING_FOLDER=$FINAL_TIMING_FOLDER,HOME=$HOME,PATH=$PATH"
for cluster in "${CLUSTERS[@]}"
do
    index_list="$INDEX_FOLDER/final-$cluster.txt"
    task_count="$(awk 'NF {count += 1} END {print count + 0}' "$index_list")"
    (( task_count > 0 )) || continue
    if submission="$(sbatch --parsable --clusters="$cluster" \
        --job-name="pdf-scale-final-$cluster" \
        --output="$PROJECT_ROOT/logs/scale-experiment/pdf-scale-final-$cluster-%A_%a.out" \
        --error="$PROJECT_ROOT/logs/scale-experiment/pdf-scale-final-$cluster-%A_%a.err" \
        --array="0-$((task_count - 1))%${FINAL_CONCURRENCY}" \
        --export="$FINAL_COMMON,INDEX_LIST=$index_list" "$FINAL_SCRIPT")"; then
        record_job finalize "$cluster" "$submission" > /dev/null
    else
        echo "Finalize submission failed on $cluster; marking tasks failed." >&2

        while IFS= read -r global_index
        do
            mark_missing_range_failed "$FINAL_STATUS_FOLDER" \
                "$((global_index + 1))" "$((global_index + 1))" 6
        done < "$index_list"
    fi
done

if (( SUCCESSFUL_RUNS > 0 )); then
    if ! wait_for_markers "$FINAL_STATUS_FOLDER" "$SUCCESSFUL_RUNS" \
        "finalize" "$SETTLE_DEADLINE_EPOCH"; then
        cancel_and_settle_jobs '^finalize$'
        mark_missing_range_failed "$FINAL_STATUS_FOLDER" 1 \
            "$SUCCESSFUL_RUNS" 6
        PARTIAL_REPORT=1
    fi
fi

: > "$FINAL_FAILURE_REPORT"
for status_file in "$FINAL_STATUS_FOLDER"/*.status
do
    [[ -f "$status_file" ]] || continue
    status="$(<"$status_file")"
    [[ "$status" == "success" ]] || printf '%s\t%s\n' \
        "$(basename "$status_file")" "$status" >> "$FINAL_FAILURE_REPORT"
done
chmod 0400 "$FINAL_FAILURE_REPORT"

write_summary

echo "Multi-cluster experiment complete: $EXPERIMENT_ROOT"
