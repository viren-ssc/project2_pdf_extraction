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
    FINALIZATION_QUEUE_ROOT FINAL_TIMING_FOLDER V100_WORKERS A100_WORKERS \
    GPU_WORKER_IDLE_SECONDS GPU_WORKER_MAX_TASKS FINAL_CONCURRENCY \
    FINALIZATION_BATCH_SIZE POLL_SECONDS TIMEOUT_SECONDS SUBMITTED_EPOCH JOB_FILE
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
FINALIZATION_QUEUE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/finalization_queue.py"
GPU_WORKER_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_shared_gpu_worker.sh"
MODEL_QUEUE_WORKER_SCRIPT="$PROJECT_ROOT/slurm/final/run_model_queue_worker.sh"
GPU_SUBMISSION_REPORT="$EXPERIMENT_ROOT/gpu_worker_submissions.tsv"
FINAL_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_scale_finalize_array.sh"
CLUSTERS=(gpsc5 gpsc6 gpsc7 gpsc8)
COORDINATOR_STARTED="$(date +%s)"
DEADLINE_EPOCH=$((COORDINATOR_STARTED + TIMEOUT_SECONDS))
SETTLE_DEADLINE_EPOCH=$((COORDINATOR_STARTED + 107400))
FINALIZATION_DEADLINE_EPOCH=$((SETTLE_DEADLINE_EPOCH - 600))
FINAL_SUBMISSION_RECHECK_SECONDS=120
SETTLE_RETRY_SECONDS=60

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
    settle_deadline="${2:-$SETTLE_DEADLINE_EPOCH}"
    jobs=()

    while IFS=$'\t' read -r stage cluster job_id
    do
        if [[ "$stage" =~ $stage_pattern && "$job_id" =~ ^[0-9]+$ ]]; then
            jobs+=("$cluster:$job_id")

            if [[ "$stage" == gpu_worker_* ]]; then
                cleanup_folder="$GPU_QUEUE_ROOT/expected-cleanup"
                mkdir -m 700 -p "$cleanup_folder"
                cleanup_file="$cleanup_folder/$job_id"
                temporary_cleanup="${cleanup_file}.tmp.${SLURM_JOB_ID}"
                printf '%s\n' "$(date +%s)" > "$temporary_cleanup"
                mv -- "$temporary_cleanup" "$cleanup_file"
            fi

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

            if (( $(date +%s) >= settle_deadline )); then
                echo "Job did not settle before the coordinator buffer ended: " \
                    "$job_id on $cluster" >&2
                return 1
            fi

            sleep 5
        done
    done
}

settle_recorded_jobs() {
    stage_pattern="$1"
    settle_deadline="${2:-$SETTLE_DEADLINE_EPOCH}"

    while IFS=$'\t' read -r stage cluster job_id
    do
        [[ "$stage" =~ $stage_pattern && "$job_id" =~ ^[0-9]+$ ]] || continue

        while true
        do
            if ! queue_output="$(squeue -h -M "$cluster" -j "$job_id")"; then
                echo "Could not confirm job state: $job_id on $cluster" >&2
                return 1
            fi

            [[ -n "$queue_output" ]] || break

            if (( $(date +%s) >= settle_deadline )); then
                echo "Job did not settle before the coordinator buffer ended: " \
                    "$job_id on $cluster" >&2
                return 1
            fi

            sleep 5
        done
    done < "$JOB_FILE"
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

if [[ "${CHANDRA_ROUTING_MODE:-shadow}" == "enabled" ]]; then
    if [[ ! -f "${CHANDRA_ENDPOINT_FILE:-}" ]]; then
        echo "Enabled Chandra routing requires CHANDRA_ENDPOINT_FILE." >&2
        exit 2
    fi
    chandra_workers="$(awk 'NF {count += 1} END {print count + 0}' \
        "$CHANDRA_ENDPOINT_FILE")"
    if (( chandra_workers < 1 )); then
        echo "No healthy Chandra endpoints were listed." >&2
        exit 2
    fi
    chandra_export="PROJECT_ROOT=$PROJECT_ROOT,GPU_QUEUE_ROOT=$GPU_QUEUE_ROOT,MODEL_KIND=chandra,MODEL_ENDPOINT_FILE=$CHANDRA_ENDPOINT_FILE,WORKER_CLUSTER=gpsc7,GPU_WORKER_IDLE_SECONDS=$GPU_WORKER_IDLE_SECONDS,GPU_WORKER_MAX_TASKS=$GPU_WORKER_MAX_TASKS,HOME=$HOME,PATH=$PATH"
    if submission="$(sbatch --parsable \
        --clusters=gpsc7 \
        --partition=standard \
        --account=ssc_dsai \
        --time=24:00:00 \
        --cpus-per-task=2 \
        --mem=8G \
        --job-name=pdf-shared-chandra-gpsc7 \
        --output="$PROJECT_ROOT/logs/scale-experiment/pdf-shared-chandra-gpsc7-%A_%a.out" \
        --error="$PROJECT_ROOT/logs/scale-experiment/pdf-shared-chandra-gpsc7-%A_%a.err" \
        --array="0-$((chandra_workers - 1))" \
        --export="$chandra_export" \
        "$MODEL_QUEUE_WORKER_SCRIPT")"; then
        job_id="$(record_job chandra_worker gpsc7 "$submission")"
        printf 'chandra_worker\tgpsc7\ta100\t%s\t%s\t%s\tsuccess\t\n' \
            "$job_id" "$chandra_workers" "$(date +%s)" \
            >> "$GPU_SUBMISSION_REPORT"
        GPU_POOL_SUBMISSIONS=$((GPU_POOL_SUBMISSIONS + 1))
    else
        echo "Shared Chandra worker submission failed." >&2
        GPU_SUBMISSION_FAILURES=$((GPU_SUBMISSION_FAILURES + 1))
    fi
fi
chmod 0400 "$GPU_SUBMISSION_REPORT"

FINAL_SUBMISSION_REPORT="$EXPERIMENT_ROOT/finalization_submissions.tsv"
printf 'reservation_id\tcluster\tjob_id\ttask_count\tsubmitted_epoch\tstatus\terror\n' \
    > "$FINAL_SUBMISSION_REPORT"
FINAL_CLUSTER_CURSOR=0
FINALIZATION_CUTOFF_STARTED=0
FINAL_SUBMISSION_SETTLED_FOLDER="$EXPERIMENT_ROOT/finalization-submission-settled"
mkdir -m 700 "$FINAL_SUBMISSION_SETTLED_FOLDER"

submit_ready_batches() {
    submitted=0

    for ((cluster_offset=0; cluster_offset<${#CLUSTERS[@]}; cluster_offset++))
    do
        cluster_index=$(((FINAL_CLUSTER_CURSOR + cluster_offset) % ${#CLUSTERS[@]}))
        cluster="${CLUSTERS[$cluster_index]}"
        plan_output="$(python3 "$FINALIZATION_QUEUE_SCRIPT" plan-batch \
            --queue-root "$FINALIZATION_QUEUE_ROOT" \
            --cluster "$cluster" \
            --limit "$FINALIZATION_BATCH_SIZE" \
            --summary-line)"

        [[ -n "$plan_output" ]] || continue
        IFS=$'\t' read -r reservation_id index_list task_count <<< "$plan_output"

        if [[ ! "$reservation_id" =~ ^batch-[A-Za-z0-9_-]+$ || \
              ! "$task_count" =~ ^[1-9][0-9]*$ || ! -f "$index_list" ]]; then
            echo "Invalid finalization batch plan: $plan_output" >&2
            PARTIAL_REPORT=1
            continue
        fi

        final_export="PROJECT_ROOT=$PROJECT_ROOT,RUN_FOLDER_LIST=$RUN_FOLDER_LIST,FINALIZATION_QUEUE_ROOT=$FINALIZATION_QUEUE_ROOT,FINAL_STATUS_FOLDER=$FINAL_STATUS_FOLDER,FINAL_TIMING_FOLDER=$FINAL_TIMING_FOLDER,INDEX_LIST=$index_list,RESERVATION_ID=$reservation_id,HOME=$HOME,PATH=$PATH"
        submission_epoch="$(date +%s)"

        if submission="$(sbatch --parsable --clusters="$cluster" \
            --job-name="pdf-scale-final-$cluster" \
            --output="$PROJECT_ROOT/logs/scale-experiment/pdf-scale-final-$cluster-%A_%a.out" \
            --error="$PROJECT_ROOT/logs/scale-experiment/pdf-scale-final-$cluster-%A_%a.err" \
            --array="0-$((task_count - 1))%${FINAL_CONCURRENCY}" \
            --export="$final_export" "$FINAL_SCRIPT")"; then
            job_id="$(record_job "finalize_batch_$reservation_id" "$cluster" "$submission")"
            python3 "$FINALIZATION_QUEUE_SCRIPT" record-submission \
                --queue-root "$FINALIZATION_QUEUE_ROOT" \
                --reservation-id "$reservation_id" \
                --status success \
                --job-id "$job_id" > /dev/null
            printf '%s\t%s\t%s\t%s\t%s\tsuccess\t\n' \
                "$reservation_id" "$cluster" "$job_id" "$task_count" \
                "$submission_epoch" >> "$FINAL_SUBMISSION_REPORT"
            submitted=$((submitted + 1))
        else
            python3 "$FINALIZATION_QUEUE_SCRIPT" record-submission \
                --queue-root "$FINALIZATION_QUEUE_ROOT" \
                --reservation-id "$reservation_id" \
                --status failed \
                --error sbatch_failed > /dev/null
            printf '%s\t%s\t-\t%s\t%s\tfailed\tsbatch_failed\n' \
                "$reservation_id" "$cluster" "$task_count" \
                "$submission_epoch" >> "$FINAL_SUBMISSION_REPORT"
            PARTIAL_REPORT=1
        fi
    done

    FINAL_CLUSTER_CURSOR=$(((FINAL_CLUSTER_CURSOR + 1) % ${#CLUSTERS[@]}))
    return 0
}

release_finished_finalization_submissions() {
    now_epoch="$(date +%s)"

    while IFS=$'\t' read -r reservation_id cluster job_id task_count \
        submitted_epoch status error
    do
        [[ "$reservation_id" != "reservation_id" ]] || continue
        [[ "$status" == "success" && "$job_id" =~ ^[0-9]+$ ]] || continue
        settled_marker="$FINAL_SUBMISSION_SETTLED_FOLDER/$reservation_id"
        [[ ! -f "$settled_marker" ]] || continue

        if (( now_epoch - submitted_epoch < FINAL_SUBMISSION_RECHECK_SECONDS )); then
            continue
        fi

        if ! queue_output="$(squeue -h -M "$cluster" -j "$job_id")"; then
            echo "Could not inspect finalization job $job_id on $cluster." >&2
            continue
        fi

        [[ -z "$queue_output" ]] || continue
        python3 "$FINALIZATION_QUEUE_SCRIPT" release-submission \
            --queue-root "$FINALIZATION_QUEUE_ROOT" \
            --reservation-id "$reservation_id" \
            --reason "recorded_slurm_job_ended" > /dev/null
        temporary_marker="${settled_marker}.tmp.${SLURM_JOB_ID}"
        printf '%s\n' "$now_epoch" > "$temporary_marker"
        mv -- "$temporary_marker" "$settled_marker"
    done < "$FINAL_SUBMISSION_REPORT"
}

CPU_CLOSED=0
GPU_WORKERS_STOPPED=0
DEADLINE_HANDLED=0

while true
do
    now="$(date +%s)"

    if (( CPU_CLOSED == 0 )) && \
       (( $(count_markers "$CPU_STATUS_FOLDER") >= NUM_PDFS )); then
        python3 "$QUEUE_SCRIPT" production-complete \
            --queue-root "$GPU_QUEUE_ROOT" \
            --missing-reason missing_producer_status > /dev/null
        CPU_CLOSED=1
    fi

    if (( now >= DEADLINE_EPOCH && DEADLINE_HANDLED == 0 )); then
        PARTIAL_REPORT=1
        DEADLINE_HANDLED=1

        if (( CPU_CLOSED == 0 )); then
            cancel_and_settle_jobs '^cpu$'
            mark_missing_range_failed "$CPU_STATUS_FOLDER" 1 "$NUM_PDFS" 6
            python3 "$QUEUE_SCRIPT" production-complete \
                --queue-root "$GPU_QUEUE_ROOT" \
                --missing-reason cpu_deadline_missing_producer_status > /dev/null
            CPU_CLOSED=1
        fi

        python3 "$QUEUE_SCRIPT" stop \
            --queue-root "$GPU_QUEUE_ROOT" \
            --reason coordinator_gpu_deadline > /dev/null
    fi

    if (( DEADLINE_HANDLED == 1 && GPU_WORKERS_STOPPED == 0 )); then
        gpu_settle_attempt_deadline=$((now + SETTLE_RETRY_SECONDS))

        if (( gpu_settle_attempt_deadline > SETTLE_DEADLINE_EPOCH )); then
            gpu_settle_attempt_deadline=$SETTLE_DEADLINE_EPOCH
        fi

        if cancel_and_settle_jobs \
            '^gpu_worker_' "$gpu_settle_attempt_deadline"; then
            GPU_WORKERS_STOPPED=1
            python3 "$QUEUE_SCRIPT" fail-open-tasks \
                --queue-root "$GPU_QUEUE_ROOT" \
                --reason "GPU queue did not finish before the coordinator deadline" \
                > /dev/null
        elif (( $(date +%s) >= SETTLE_DEADLINE_EPOCH )); then
            echo "GPU workers could not be confirmed settled; preserving " \
                "claims and skipping the final report." >&2
            exit 1
        fi
    fi

    if (( CPU_CLOSED == 1 && GPU_POOL_SUBMISSIONS == 0 && GPU_WORKERS_STOPPED == 0 )); then
        PARTIAL_REPORT=1
        python3 "$QUEUE_SCRIPT" stop \
            --queue-root "$GPU_QUEUE_ROOT" \
            --reason all_gpu_worker_submissions_failed > /dev/null
        python3 "$QUEUE_SCRIPT" fail-open-tasks \
            --queue-root "$GPU_QUEUE_ROOT" \
            --reason "No GPU worker pool was submitted successfully" > /dev/null
        GPU_WORKERS_STOPPED=1
    fi

    if (( now >= FINALIZATION_DEADLINE_EPOCH )); then
        FINALIZATION_CUTOFF_STARTED=1
    fi

    python3 "$FINALIZATION_QUEUE_SCRIPT" reconcile \
        --queue-root "$FINALIZATION_QUEUE_ROOT" > /dev/null
    release_finished_finalization_submissions
    if (( FINALIZATION_CUTOFF_STARTED == 0 )); then
        submit_ready_batches
    fi

    if (( CPU_CLOSED == 1 && GPU_WORKERS_STOPPED == 0 )) && \
       python3 "$QUEUE_SCRIPT" status \
           --queue-root "$GPU_QUEUE_ROOT" --complete-only; then
        python3 "$QUEUE_SCRIPT" stop \
            --queue-root "$GPU_QUEUE_ROOT" --reason queue_complete > /dev/null

        if cancel_and_settle_jobs '^gpu_worker_'; then
            GPU_WORKERS_STOPPED=1
        else
            PARTIAL_REPORT=1
        fi
    fi

    python3 "$FINALIZATION_QUEUE_SCRIPT" reconcile \
        --queue-root "$FINALIZATION_QUEUE_ROOT" > /dev/null

    if (( CPU_CLOSED == 1 )) && \
       python3 "$QUEUE_SCRIPT" status \
           --queue-root "$GPU_QUEUE_ROOT" --complete-only && \
       python3 "$FINALIZATION_QUEUE_SCRIPT" status \
           --queue-root "$FINALIZATION_QUEUE_ROOT" --complete-only; then
        settle_attempt_deadline=$((now + SETTLE_RETRY_SECONDS))

        if settle_recorded_jobs '^finalize_batch_' "$settle_attempt_deadline"; then
            break
        fi
    fi

    if (( now >= FINALIZATION_DEADLINE_EPOCH && GPU_WORKERS_STOPPED == 1 )); then
        PARTIAL_REPORT=1
        FINALIZATION_CUTOFF_STARTED=1
        settle_attempt_deadline=$((now + SETTLE_RETRY_SECONDS))

        if (( settle_attempt_deadline > SETTLE_DEADLINE_EPOCH )); then
            settle_attempt_deadline=$SETTLE_DEADLINE_EPOCH
        fi

        if cancel_and_settle_jobs \
            '^finalize_batch_' "$settle_attempt_deadline"; then
            release_finished_finalization_submissions
            python3 "$FINALIZATION_QUEUE_SCRIPT" fail-open-documents \
                --queue-root "$FINALIZATION_QUEUE_ROOT" \
                --reason "Finalization did not finish before the coordinator cutoff" \
                > /dev/null
            break
        fi

        if (( $(date +%s) >= SETTLE_DEADLINE_EPOCH )); then
            echo "Finalization workers could not be confirmed settled; " \
                "preserving live claims and skipping the final report." >&2
            exit 1
        fi
    fi

    echo "GPU: $(python3 "$QUEUE_SCRIPT" status \
        --queue-root "$GPU_QUEUE_ROOT" --summary-line)"
    echo "Finalization: $(python3 "$FINALIZATION_QUEUE_SCRIPT" status \
        --queue-root "$FINALIZATION_QUEUE_ROOT" --summary-line)"
    sleep "$POLL_SECONDS"
done

: > "$SUCCESSFUL_RUN_LIST"
: > "$CPU_FAILURE_REPORT"
line_number=0
while IFS= read -r run_folder
do
    [[ -n "$run_folder" ]] || continue
    line_number=$((line_number + 1))
    status_file="$(printf '%s/%06d.status' "$CPU_STATUS_FOLDER" "$line_number")"
    status="missing"
    [[ -f "$status_file" ]] && status="$(<"$status_file")"

    if [[ "$status" == "success" && -f "$run_folder/routing_manifest.json" && \
          -f "$run_folder/document.md" ]]; then
        printf '%s\n' "$run_folder" >> "$SUCCESSFUL_RUN_LIST"
    else
        printf '%06d\t%s\t%s\n' "$line_number" "$status" "$run_folder" \
            >> "$CPU_FAILURE_REPORT"
    fi
done < "$RUN_FOLDER_LIST"
chmod 0400 "$SUCCESSFUL_RUN_LIST" "$CPU_FAILURE_REPORT" \
    "$FINAL_SUBMISSION_REPORT"

python3 "$FINALIZATION_QUEUE_SCRIPT" write-failure-report \
    --queue-root "$FINALIZATION_QUEUE_ROOT" \
    --output "$FINAL_FAILURE_REPORT" > /dev/null
chmod 0400 "$FINAL_FAILURE_REPORT"

write_summary

echo "Multi-cluster experiment complete: $EXPERIMENT_ROOT"
