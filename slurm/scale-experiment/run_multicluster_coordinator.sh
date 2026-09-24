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
#SBATCH --requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail
umask 0077

array_spec() {
    local last_index="$1"
    local concurrency="$2"
    if [[ "$concurrency" == "unlimited" ]]; then
        printf '0-%s' "$last_index"
    else
        printf '0-%s%%%s' "$last_index" "$concurrency"
    fi
}

PROJECT2_OUTPUT_ROOT="${PROJECT2_OUTPUT_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache/project2-final-outputs}"
RUN_GROUP="${RUN_GROUP:-${RUN_PREFIX:-}}"

for name in PROJECT_ROOT RUN_PREFIX NUM_PDFS ORIGINAL_RECORDS EXPERIMENT_ROOT \
    DOCUMENT_MANIFEST RUN_FOLDER_LIST INDEX_FOLDER GPU_QUEUE_ROOT FINAL_STATUS_FOLDER \
    CPU_ATTEMPT_LEDGER_ROOT CPU_TIMING_FOLDER CPU_CONCURRENCY \
    FINALIZATION_QUEUE_ROOT FINAL_TIMING_FOLDER V100_WORKERS A100_WORKERS \
    GPU_WORKER_IDLE_SECONDS GPU_WORKER_MAX_TASKS FINAL_CONCURRENCY \
    CHANDRA_CLIENT_CONCURRENCY GRANITE_CLIENT_CONCURRENCY \
    VISION_GPU_COUNT VISION_STARTUP_MIN_GPUS \
    GPU_WORKER_REPLACEMENT_LIMIT FINALIZATION_BATCH_SIZE POLL_SECONDS \
    QUEUE_SNAPSHOT_SECONDS TIMEOUT_SECONDS SUBMITTED_EPOCH JOB_FILE
do
    if [[ -z "${!name:-}" ]]; then
        echo "$name was not supplied" >&2
        exit 2
    fi
done

verify_project_checkout() {
    [[ "$(git -C "$PROJECT_ROOT" rev-parse HEAD)" == "${PROJECT_COMMIT:-}" ]] || {
        echo "Project commit changed while the coordinator was active" >&2
        return 1
    }
    [[ -z "$(git -C "$PROJECT_ROOT" status --porcelain --untracked-files=normal)" ]] || {
        echo "Project checkout became dirty while the coordinator was active" >&2
        return 1
    }
}

verify_project_checkout

CPU_STATUS_FOLDER="$EXPERIMENT_ROOT/cpu-status"
SUCCESSFUL_RUN_LIST="$EXPERIMENT_ROOT/successful_run_folders.txt"
CPU_FAILURE_REPORT="$EXPERIMENT_ROOT/cpu_failures.tsv"
FINAL_FAILURE_REPORT="$EXPERIMENT_ROOT/final_failures.tsv"
SUMMARIZER="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/summarize_multicluster_experiment.py"
EXPERIMENT_STATUS="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/experiment_status.py"
QUEUE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/gpu_task_queue.py"
FINALIZATION_QUEUE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/finalization_queue.py"
CPU_LEDGER_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/cpu_attempt_ledger.py"
CPU_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_scale_cpu_array.sh"
FALLBACK_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_chandra_failure_fallback_array.sh"
GPU_WORKER_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_shared_gpu_worker.sh"
MODEL_QUEUE_WORKER_SCRIPT="$PROJECT_ROOT/slurm/final/run_model_queue_worker.sh"
GPU_SUBMISSION_REPORT="$EXPERIMENT_ROOT/gpu_worker_submissions.tsv"
RESERVED_MODE=0
[[ -n "${RESERVED_ALLOCATION_ID:-}" ]] && RESERVED_MODE=1
EXTERNAL_CHANDRA_SERVICES="${EXTERNAL_CHANDRA_SERVICES:-0}"
if (( RESERVED_MODE == 1 )); then
    echo "Reserved parent-allocation mode is historical and cannot be resumed." >&2
    exit 2
fi
RESERVED_SUPERVISOR_PID=""
FINAL_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_scale_finalize_array.sh"
CLUSTERS=(gpsc5 gpsc6 gpsc7 gpsc8)
COORDINATOR_STARTED="$(date +%s)"
SACCT_STARTTIME="$(date -d "@$SUBMITTED_EPOCH" '+%Y-%m-%dT%H:%M:%S')"
SESSION_SECONDS="$TIMEOUT_SECONDS"
if (( SESSION_SECONDS > 104400 )); then
    SESSION_SECONDS=104400
fi
REQUEUE_EPOCH=$((COORDINATOR_STARTED + SESSION_SECONDS))
SETTLE_DEADLINE_EPOCH="$REQUEUE_EPOCH"
FINAL_SUBMISSION_RECHECK_SECONDS=120
SETTLE_RETRY_SECONDS=60
COORDINATOR_LEASE="$EXPERIMENT_ROOT/coordinator-lease"
COORDINATOR_STATE="$EXPERIMENT_ROOT/coordinator_checkpoint.json"
COORDINATOR_JOB_ID="${SLURM_JOB_ID:-manual-${BASHPID}}"
COORDINATOR_OWNER="${COORDINATOR_JOB_ID}-${SLURM_RESTART_COUNT:-0}-${BASHPID}-$(date +%s%N)"
COORDINATOR_REQUEUE_REQUESTED=0
INTERRUPTED_MARKER="$EXPERIMENT_ROOT/coordinator_interrupted.json"
QUEUE_SNAPSHOT_FILE="$EXPERIMENT_ROOT/queue_snapshots.jsonl"
LAST_QUEUE_SNAPSHOT_EPOCH=0

record_queue_snapshot() {
    local now_epoch="$1"
    local force="${2:-0}"
    if (( force == 0 && now_epoch - LAST_QUEUE_SNAPSHOT_EPOCH < QUEUE_SNAPSHOT_SECONDS )); then
        return 0
    fi
    if python3 "$EXPERIMENT_STATUS" \
        --experiment-root "$EXPERIMENT_ROOT" \
        --append-snapshot "$QUEUE_SNAPSHOT_FILE" > /dev/null; then
        LAST_QUEUE_SNAPSHOT_EPOCH="$now_epoch"
    else
        echo "Queue telemetry snapshot failed; extraction will continue." >&2
    fi
}

acquire_coordinator_lease() {
    if mkdir -m 700 "$COORDINATOR_LEASE" 2>/dev/null; then
        :
    elif [[ -f "$COORDINATOR_LEASE/job_id" && \
            "$(<"$COORDINATOR_LEASE/job_id")" == "$COORDINATOR_JOB_ID" ]]; then
        # A Slurm requeue keeps its job ID. Fence the prior incarnation now
        # instead of waiting for its heartbeat to become stale.
        stale_folder="$EXPERIMENT_ROOT/coordinator-stale-leases"
        mkdir -m 700 -p "$stale_folder"
        mv -- "$COORDINATOR_LEASE" \
            "$stale_folder/lease-$(date +%s)-${COORDINATOR_OWNER}"
        mkdir -m 700 "$COORDINATOR_LEASE"
    elif [[ -f "$COORDINATOR_LEASE/heartbeat_epoch" ]] && \
         (( $(date +%s) - $(<"$COORDINATOR_LEASE/heartbeat_epoch") > 300 )); then
        stale_folder="$EXPERIMENT_ROOT/coordinator-stale-leases"
        mkdir -m 700 -p "$stale_folder"
        mv -- "$COORDINATOR_LEASE" \
            "$stale_folder/lease-$(date +%s)-${COORDINATOR_OWNER}"
        mkdir -m 700 "$COORDINATOR_LEASE"
    else
        echo "Another coordinator owns $COORDINATOR_LEASE" >&2
        exit 1
    fi
    printf '%s\n' "$COORDINATOR_JOB_ID" > "$COORDINATOR_LEASE/job_id"
    printf '%s\n' "$COORDINATOR_OWNER" > "$COORDINATOR_LEASE/owner"
    date +%s > "$COORDINATOR_LEASE/heartbeat_epoch"
}

assert_coordinator_ownership() {
    if [[ ! -f "$COORDINATOR_LEASE/owner" || \
          "$(<"$COORDINATOR_LEASE/owner")" != "$COORDINATOR_OWNER" ]]; then
        echo "Coordinator lease ownership was lost." >&2
        exit 75
    fi
}

heartbeat_coordinator_lease() {
    assert_coordinator_ownership
    temporary="$COORDINATOR_LEASE/heartbeat_epoch.tmp.${SLURM_JOB_ID:-manual}"
    date +%s > "$temporary"
    mv -- "$temporary" "$COORDINATOR_LEASE/heartbeat_epoch"
}

release_coordinator_lease() {
    if [[ -f "$COORDINATOR_LEASE/owner" && \
          "$(<"$COORDINATOR_LEASE/owner")" == "$COORDINATOR_OWNER" ]]; then
        rm -f -- "$COORDINATOR_LEASE/job_id" \
            "$COORDINATOR_LEASE/owner" \
            "$COORDINATOR_LEASE/heartbeat_epoch"
        rmdir -- "$COORDINATOR_LEASE" 2>/dev/null || true
    fi
}

mark_coordinator_interrupted() {
    signal_name="$1"
    (( COORDINATOR_REQUEUE_REQUESTED == 0 )) || return 0
    temporary="$INTERRUPTED_MARKER.tmp.${SLURM_JOB_ID:-manual}"
    printf '{"schema_version":"scale-coordinator-interruption-1.0",' \
        > "$temporary"
    printf '"signal":"%s","interrupted_epoch":%s}\n' \
        "$signal_name" "$(date +%s)" >> "$temporary"
    mv -- "$temporary" "$INTERRUPTED_MARKER"
}

checkpoint_and_requeue() {
    assert_coordinator_ownership
    temporary="$COORDINATOR_STATE.tmp.${SLURM_JOB_ID}"
    printf '{"schema_version":"scale-coordinator-checkpoint-1.0",' > "$temporary"
    printf '"job_id":"%s","checkpoint_epoch":%s}\n' \
        "$SLURM_JOB_ID" "$(date +%s)" >> "$temporary"
    mv -- "$temporary" "$COORDINATOR_STATE"
    COORDINATOR_REQUEUE_REQUESTED=1
    if ! scontrol requeue "$SLURM_JOB_ID"; then
        COORDINATOR_REQUEUE_REQUESTED=0
        mark_coordinator_interrupted REQUEUE_FAILED
        return 1
    fi
    release_coordinator_lease
    exit 0
}

acquire_coordinator_lease
trap release_coordinator_lease EXIT
trap 'mark_coordinator_interrupted TERM; exit 143' TERM
trap 'mark_coordinator_interrupted INT; exit 130' INT

if [[ -f "$INTERRUPTED_MARKER" ]]; then
    interruption_history="$EXPERIMENT_ROOT/coordinator-interruption-history"
    mkdir -m 700 -p "$interruption_history"
    mv -- "$INTERRUPTED_MARKER" \
        "$interruption_history/interruption-$(date +%s)-${COORDINATOR_OWNER}.json"
fi

record_job() {
    assert_coordinator_ownership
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
    if (( EXTERNAL_CHANDRA_SERVICES == 1 )) && \
       [[ -f "$SERVICE_SESSION_ROOT/abort" ]]; then
        echo "Phase abort requested after recording $stage job $job_id" >&2
        exit 143
    fi
    printf '%s' "$job_id"
}

DYNAMIC_SUBMISSION_RESERVATIONS="$EXPERIMENT_ROOT/coordinator_submission_reservations.tsv"
if [[ ! -f "$DYNAMIC_SUBMISSION_RESERVATIONS" ]]; then
    printf 'stage\tcluster\tjob_name\tstatus\tjob_id\n' > "$DYNAMIC_SUBMISSION_RESERVATIONS"
fi

reserve_dynamic_submission() {
    printf '%s\t%s\t%s\tsubmitting\t-\n' "$1" "$2" "$3" \
        >> "$DYNAMIC_SUBMISSION_RESERVATIONS"
}

settle_dynamic_submission() {
    printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" \
        >> "$DYNAMIC_SUBMISSION_RESERVATIONS"
}

cancel_and_settle_jobs() {
    assert_coordinator_ownership
    stage_pattern="$1"
    settle_deadline="${2:-$SETTLE_DEADLINE_EPOCH}"
    jobs=()

    while IFS=$'\t' read -r stage cluster job_id
    do
        assert_coordinator_ownership
        heartbeat_coordinator_lease
        if [[ "$stage" =~ $stage_pattern && "$job_id" =~ ^[0-9]+$ ]]; then
            jobs+=("$cluster:$job_id")

            if [[ "$stage" == gpu_worker_* || "$stage" == "chandra_worker" ]]; then
                cleanup_folder="$GPU_QUEUE_ROOT/expected-cleanup"
                mkdir -m 700 -p "$cleanup_folder"
                cleanup_file="$cleanup_folder/$job_id"
                temporary_cleanup="${cleanup_file}.tmp.${SLURM_JOB_ID}"
                printf '%s\n' "$(date +%s)" > "$temporary_cleanup"
                mv -- "$temporary_cleanup" "$cleanup_file"
            fi

            assert_coordinator_ownership
            scancel -M "$cluster" "$job_id" || true
        fi
    done < "$JOB_FILE"

    for item in "${jobs[@]}"
    do
        cluster="${item%%:*}"
        job_id="${item##*:}"

        while true; do
            assert_coordinator_ownership
            heartbeat_coordinator_lease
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
            assert_coordinator_ownership
            heartbeat_coordinator_lease
            if ! queue_output="$(squeue -h -M "$cluster" -j "$job_id" 2>&1)"; then
                if [[ "$queue_output" == *"Invalid job id specified"* ]]; then
                    queue_output=""
                else
                    echo "Could not confirm job state: $job_id on $cluster: $queue_output" >&2
                    return 1
                fi
            fi

            if [[ -z "$queue_output" ]]; then
                if ! accounting="$(sacct -M "$cluster" -X -j "$job_id" \
                    -n -P -o State 2>&1)"; then
                    echo "Could not confirm job accounting: $job_id on $cluster: $accounting" >&2
                    return 1
                fi
                if python3 - "$accounting" <<'PY'
import sys

terminal = {
    "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
    "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED",
}
states = [
    line.split("|", 1)[0].split("+", 1)[0].split()[0]
    for line in sys.argv[1].splitlines()
    if line.split("|", 1)[0].split()
]
raise SystemExit(0 if states and all(state in terminal for state in states) else 1)
PY
                then
                    break
                fi
            fi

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
    assert_coordinator_ownership
    cluster="$1"
    gpu_target="$2"
    workers="$3"
    partition="$4"
    account="$5"
    container_comment="$6"

    (( workers > 0 )) || return 0
    GPU_LAST_SUBMISSION_STATUS="failed"

    worker_export="PROJECT_ROOT=$PROJECT_ROOT,PROJECT2_OUTPUT_ROOT=$PROJECT2_OUTPUT_ROOT,RUN_GROUP=$RUN_GROUP,GPU_QUEUE_ROOT=$GPU_QUEUE_ROOT,GPU_TARGET=$gpu_target,WORKER_CLUSTER=$cluster,GPU_WORKER_IDLE_SECONDS=$GPU_WORKER_IDLE_SECONDS,GPU_WORKER_MAX_TASKS=$GPU_WORKER_MAX_TASKS,HOME=$HOME,PATH=$PATH"
    submission_epoch="$(date +%s)"
    dynamic_job_name="p2-gpu-${submission_epoch}-${gpu_target}-${cluster}"
    submit_command=(
        sbatch
        --parsable
        "--clusters=$cluster"
        "--partition=$partition"
        "--account=$account"
        "--job-name=$dynamic_job_name"
        "--output=$PROJECT_ROOT/logs/scale-experiment/pdf-shared-gpu-$cluster-%A_%a.out"
        "--error=$PROJECT_ROOT/logs/scale-experiment/pdf-shared-gpu-$cluster-%A_%a.err"
        "--array=0-$((workers - 1))%${workers}"
        "--export=$worker_export"
    )

    if [[ -n "$container_comment" ]]; then
        submit_command+=("--comment=$container_comment")
    fi

    submit_command+=("$GPU_WORKER_SCRIPT")

    reserve_dynamic_submission "gpu_worker_$gpu_target" "$cluster" "$dynamic_job_name"
    if submission="$("${submit_command[@]}")"; then
        job_id="$(record_job "gpu_worker_$gpu_target" "$cluster" "$submission")"
        settle_dynamic_submission "gpu_worker_$gpu_target" "$cluster" "$dynamic_job_name" accepted "$job_id"
        printf 'gpu_worker_%s\t%s\t%s\t%s\t%s\t%s\tsuccess\t\n' \
            "$gpu_target" "$cluster" "$gpu_target" "$job_id" \
            "$workers" "$submission_epoch" >> "$GPU_SUBMISSION_REPORT"
        GPU_POOL_SUBMISSIONS=$((GPU_POOL_SUBMISSIONS + 1))
        GPU_LAST_SUBMISSION_STATUS="success"
        echo "Shared $gpu_target worker pool on $cluster: $job_id ($workers workers)"
    else
        settle_dynamic_submission "gpu_worker_$gpu_target" "$cluster" "$dynamic_job_name" failed -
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

if [[ ! -f "$GPU_SUBMISSION_REPORT" ]]; then
    printf 'stage\tcluster\tgpu_target\tjob_id\trequested_workers\tsubmitted_epoch\tstatus\terror\n' \
        > "$GPU_SUBMISSION_REPORT"
fi
GPU_POOL_SUBMISSIONS="$(awk -F '\t' 'NR > 1 && $7 == "success" {count++} END {print count + 0}' \
    "$GPU_SUBMISSION_REPORT")"
GPU_SUBMISSION_FAILURES="$(awk -F '\t' 'NR > 1 && $7 == "failed" {count++} END {print count + 0}' \
    "$GPU_SUBMISSION_REPORT")"

if (( RESERVED_MODE == 0 && EXTERNAL_CHANDRA_SERVICES == 0 )) && ! awk -F '\t' '$1 == "gpu_worker_v100" && $7 == "success" {found=1} END {exit !found}' \
    "$GPU_SUBMISSION_REPORT"; then
    submit_gpu_pool \
        gpsc5 v100 "$V100_WORKERS" gpu_v100 ssc_dsai__gpu_v100 ""
fi
if (( RESERVED_MODE == 0 && EXTERNAL_CHANDRA_SERVICES == 0 )) && ! awk -F '\t' '$1 == "gpu_worker_a100" && $7 == "success" {found=1} END {exit !found}' \
    "$GPU_SUBMISSION_REPORT"; then
    submit_gpu_pool \
        gpsc7 a100 "$A100_WORKERS" gpu_a100 ssc_dsai__gpu_a100 \
        "image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu24.04"
fi

if (( RESERVED_MODE == 0 && EXTERNAL_CHANDRA_SERVICES == 0 )) && [[ "${CHANDRA_ROUTING_MODE:-enabled}" == "enabled" || \
      "${CHANDRA_FAILURE_FALLBACK:-disabled}" == "enabled" ]]; then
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
fi

if (( RESERVED_MODE == 1 )); then
    if (( V100_WORKERS != 0 || A100_WORKERS != 0 )); then
        echo "Reserved mode rejects separately submitted GPU workers." >&2
        exit 2
    fi
    SERVICE_SESSION_ROOT="${SERVICE_SESSION_ROOT:?SERVICE_SESSION_ROOT was not supplied}"
    RESERVED_ALLOCATION_ID="${RESERVED_ALLOCATION_ID:?RESERVED_ALLOCATION_ID was not supplied}"
    bash "$PROJECT_ROOT/slurm/scale-experiment/run_reserved_vllm_supervisor.sh" &
    RESERVED_SUPERVISOR_PID="$!"
    GPU_POOL_SUBMISSIONS=1
    printf 'reserved_services\tgpsc7\ta100\t%s\t4\t%s\tsuccess\t\n' \
        "$RESERVED_ALLOCATION_ID" "$(date +%s)" >> "$GPU_SUBMISSION_REPORT"
fi
if (( EXTERNAL_CHANDRA_SERVICES == 1 )); then
    SERVICE_SESSION_ROOT="${SERVICE_SESSION_ROOT:?SERVICE_SESSION_ROOT was not supplied}"
    GPU_POOL_SUBMISSIONS=1
    printf 'vision_services\tgpsc7\ta100\texternal\t%s\t%s\tsuccess\t\n' \
        "$VISION_GPU_COUNT" \
        "$(date +%s)" >> "$GPU_SUBMISSION_REPORT"
fi
chmod 0600 "$GPU_SUBMISSION_REPORT"

FINAL_SUBMISSION_REPORT="$EXPERIMENT_ROOT/finalization_submissions.tsv"
if [[ ! -f "$FINAL_SUBMISSION_REPORT" ]]; then
    printf 'reservation_id\tcluster\tjob_id\ttask_count\tsubmitted_epoch\tstatus\terror\n' \
        > "$FINAL_SUBMISSION_REPORT"
fi
FINAL_CLUSTER_CURSOR=0
FINAL_SUBMISSION_SETTLED_FOLDER="$EXPERIMENT_ROOT/finalization-submission-settled"
mkdir -m 700 -p "$FINAL_SUBMISSION_SETTLED_FOLDER"

submit_ready_batches() {
    assert_coordinator_ownership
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

        final_export="PROJECT_ROOT=$PROJECT_ROOT,PROJECT2_OUTPUT_ROOT=$PROJECT2_OUTPUT_ROOT,RUN_GROUP=$RUN_GROUP,RUN_FOLDER_LIST=$RUN_FOLDER_LIST,FINALIZATION_QUEUE_ROOT=$FINALIZATION_QUEUE_ROOT,FINAL_STATUS_FOLDER=$FINAL_STATUS_FOLDER,FINAL_TIMING_FOLDER=$FINAL_TIMING_FOLDER,INDEX_LIST=$index_list,RESERVATION_ID=$reservation_id,HOME=$HOME,PATH=$PATH"
        submission_epoch="$(date +%s)"
        final_job_name="p2-final-${reservation_id}"

        reserve_dynamic_submission "finalize_batch_$reservation_id" "$cluster" "$final_job_name"
        if submission="$(sbatch --parsable --clusters="$cluster" \
            --job-name="$final_job_name" \
            --output="$PROJECT_ROOT/logs/scale-experiment/pdf-scale-final-$cluster-%A_%a.out" \
            --error="$PROJECT_ROOT/logs/scale-experiment/pdf-scale-final-$cluster-%A_%a.err" \
            --array="$(array_spec "$((task_count - 1))" "$FINAL_CONCURRENCY")" \
            --export="$final_export" "$FINAL_SCRIPT")"; then
            job_id="$(record_job "finalize_batch_$reservation_id" "$cluster" "$submission")"
            settle_dynamic_submission "finalize_batch_$reservation_id" "$cluster" "$final_job_name" accepted "$job_id"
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
            settle_dynamic_submission "finalize_batch_$reservation_id" "$cluster" "$final_job_name" failed -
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
    assert_coordinator_ownership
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

        if ! queue_output="$(squeue -h -r -M "$cluster" -j "$job_id" 2>&1)"; then
            if [[ "$queue_output" == *"Invalid job id specified"* ]]; then
                # A completed job can disappear from squeue before sacct has
                # settled. Treat that response as absent and consult accounting.
                queue_output=""
            else
                echo "Could not inspect finalization job $job_id on $cluster: $queue_output" >&2
                continue
            fi
        fi

        [[ -z "$queue_output" ]] || continue
        accounting="$(sacct -M "$cluster" -X -j "$job_id" --array -n -P \
            -o JobIDRaw,State,End 2>/dev/null || true)"
        if ! python3 - "$job_id" "$task_count" "$accounting" <<'PY'
import sys
parent, expected_count, text = sys.argv[1], int(sys.argv[2]), sys.argv[3]
terminal = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}
seen = set()
for line in text.splitlines():
    fields = line.split("|")
    if len(fields) < 2 or "." in fields[0] or "_" not in fields[0]:
        continue
    raw_parent, index = fields[0].rsplit("_", 1)
    state = fields[1].split("+", 1)[0].split()[0]
    if raw_parent == parent and index.isdigit() and state in terminal:
        seen.add(int(index))
raise SystemExit(0 if seen == set(range(expected_count)) else 1)
PY
        then
            if (( now_epoch - submitted_epoch < FINAL_SUBMISSION_RECHECK_SECONDS + 600 )); then
                continue
            fi
            python3 "$FINALIZATION_QUEUE_SCRIPT" release-submission \
                --queue-root "$FINALIZATION_QUEUE_ROOT" \
                --reservation-id "$reservation_id" \
                --reason "slurm_accounting_settlement_timeout" > /dev/null
            printf '%s\n' "$now_epoch" > "${settled_marker}.tmp.${SLURM_JOB_ID}"
            mv -- "${settled_marker}.tmp.${SLURM_JOB_ID}" "$settled_marker"
            # Queue terminal records are authoritative for completed
            # finalization. Preserve the SLURM accounting timeout in the
            # submission record without rejecting an otherwise complete run.
            continue
        fi
        python3 "$FINALIZATION_QUEUE_SCRIPT" release-submission \
            --queue-root "$FINALIZATION_QUEUE_ROOT" \
            --reservation-id "$reservation_id" \
            --reason "recorded_slurm_job_ended" > /dev/null
        temporary_marker="${settled_marker}.tmp.${SLURM_JOB_ID}"
        printf '%s\n' "$now_epoch" > "$temporary_marker"
        mv -- "$temporary_marker" "$settled_marker"
    done < "$FINAL_SUBMISSION_REPORT"
}

submit_chandra_pool() {
    assert_coordinator_ownership
    workers="$1"
    selected_endpoint="${2:-}"
    (( workers > 0 )) || return 0
    GPU_LAST_SUBMISSION_STATUS="failed"
    endpoint_export="MODEL_ENDPOINT_FILE=$CHANDRA_ENDPOINT_FILE"
    if [[ -n "$selected_endpoint" ]]; then
        if [[ "$selected_endpoint" == *','* || \
              "$selected_endpoint" == *$'\n'* || workers -ne 1 ]]; then
            echo "Invalid endpoint-specific Chandra replacement." >&2
            return 1
        fi
        endpoint_export="MODEL_ENDPOINT=$selected_endpoint"
    fi
    chandra_export="PROJECT_ROOT=$PROJECT_ROOT,GPU_QUEUE_ROOT=$GPU_QUEUE_ROOT,MODEL_KIND=chandra,$endpoint_export,WORKER_CLUSTER=gpsc7,GPU_WORKER_IDLE_SECONDS=$GPU_WORKER_IDLE_SECONDS,GPU_WORKER_MAX_TASKS=$GPU_WORKER_MAX_TASKS,MODEL_CLIENT_CONCURRENCY=$CHANDRA_CLIENT_CONCURRENCY,HOME=$HOME,PATH=$PATH"
    chandra_job_name="p2-chandra-$(date +%s)-${workers}"
    reserve_dynamic_submission chandra_worker gpsc7 "$chandra_job_name"
    if submission="$(sbatch --parsable \
        --clusters=gpsc7 \
        --partition=standard \
        --account=ssc_dsai \
        --time=24:00:00 \
        --cpus-per-task=2 \
        --mem=8G \
        --job-name="$chandra_job_name" \
        --output="$PROJECT_ROOT/logs/scale-experiment/pdf-shared-chandra-gpsc7-%A_%a.out" \
        --error="$PROJECT_ROOT/logs/scale-experiment/pdf-shared-chandra-gpsc7-%A_%a.err" \
        --array="0-$((workers - 1))" \
        --export="$chandra_export" \
        "$MODEL_QUEUE_WORKER_SCRIPT")"; then
        job_id="$(record_job chandra_worker gpsc7 "$submission")"
        settle_dynamic_submission chandra_worker gpsc7 "$chandra_job_name" accepted "$job_id"
        printf 'chandra_worker\tgpsc7\ta100\t%s\t%s\t%s\tsuccess\t\n' \
            "$job_id" "$workers" "$(date +%s)" >> "$GPU_SUBMISSION_REPORT"
        GPU_POOL_SUBMISSIONS=$((GPU_POOL_SUBMISSIONS + 1))
        GPU_LAST_SUBMISSION_STATUS="success"
    else
        settle_dynamic_submission chandra_worker gpsc7 "$chandra_job_name" failed -
        printf 'chandra_worker\tgpsc7\ta100\t-\t%s\t%s\tfailed\tsbatch_failed\n' \
            "$workers" "$(date +%s)" >> "$GPU_SUBMISSION_REPORT"
        GPU_SUBMISSION_FAILURES=$((GPU_SUBMISSION_FAILURES + 1))
    fi
}

if (( RESERVED_MODE == 0 && ${chandra_workers:-0} > 0 )) && \
   ! awk -F '\t' '$1 == "chandra_worker" && $7 == "success" {found=1} END {exit !found}' \
       "$GPU_SUBMISSION_REPORT"; then
    submit_chandra_pool "$chandra_workers"
fi

reconcile_cpu_allocations() {
    assert_coordinator_ownership
    local settled_folder="$CPU_ATTEMPT_LEDGER_ROOT/settled-arrays" reconcile_output
    mkdir -m 700 -p "$settled_folder"
    while IFS=$'\t' read -r stage cluster job_id
    do
        [[ "$job_id" =~ ^[0-9]+$ ]] || continue
        # Finished arrays cannot change outcomes; skipping them keeps each poll short.
        [[ ! -f "$settled_folder/$cluster-$job_id" ]] || continue
        index_list=""
        if [[ "$stage" =~ ^cpu_initial_m([0-9]+)_t([0-9]+)$ ]]; then
            index_list="$INDEX_FOLDER/cpu-initial-${cluster}-m${BASH_REMATCH[1]}-t${BASH_REMATCH[2]}.txt"
        elif [[ "$stage" == cpu_retry_* ]]; then
            reservation_id="${stage#cpu_retry_}"
            index_list="$CPU_ATTEMPT_LEDGER_ROOT/retry-batches/$reservation_id/document_indices.txt"
        elif [[ "$stage" == cpu_fallback_* ]]; then
            reservation_id="${stage#cpu_fallback_}"
            index_list="$CPU_ATTEMPT_LEDGER_ROOT/fallback-batches/$reservation_id/document_indices.txt"
        else
            continue
        fi
        [[ -f "$index_list" ]] || continue
        if reconcile_output="$(python3 "$CPU_LEDGER_SCRIPT" reconcile-slurm \
            --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
            --cluster "$cluster" \
            --job-id "$job_id" \
            --index-list "$index_list")"; then
            if grep -q '"settled": true' <<< "$reconcile_output"; then
                : > "$settled_folder/$cluster-$job_id"
            fi
        else
            echo "CPU allocation reconciliation deferred for $job_id on $cluster." >&2
        fi
    done < "$JOB_FILE"
}

recover_reserved_job_id() {
    cluster="$1"
    job_name="$2"
    squeue_ok=0
    sacct_ok=0
    squeue_output=""
    sacct_output=""
    if squeue_output="$(squeue -h -M "$cluster" -n "$job_name" \
        -o '%A|%j' 2>/dev/null)"; then
        squeue_ok=1
    fi
    if sacct_output="$(sacct -M "$cluster" -X --starttime="$SACCT_STARTTIME" \
        --name "$job_name" -n -P \
        --format=JobID,JobIDRaw,JobName 2>/dev/null)"; then
        sacct_ok=1
    fi
    recovered_job_id="$(printf '%s\n%s\n' "$squeue_output" "$sacct_output" | \
        awk -F '|' -v expected="$job_name" '
        $2 == expected && $1 ~ /^[0-9]+$/ {print $1; exit}
        $3 == expected {
            split($1, parts, "_")
            if (parts[1] ~ /^[0-9]+$/) print parts[1]
            else if ($2 ~ /^[0-9]+$/) print $2
            exit
        }
    ')"
    if [[ "$recovered_job_id" =~ ^[0-9]+$ ]]; then
        printf 'found\t%s\n' "$recovered_job_id"
    elif (( squeue_ok == 1 && sacct_ok == 1 )); then
        printf 'confirmed_absent\t\n'
    else
        printf 'unavailable\t\n'
    fi
}

record_recovered_job() {
    stage="$1"
    cluster="$2"
    job_id="$3"
    if ! awk -F '\t' -v expected_stage="$stage" -v expected_job="$job_id" \
        '$1 == expected_stage && $3 == expected_job {found=1} END {exit !found}' \
        "$JOB_FILE"; then
        record_job "$stage" "$cluster" "$job_id" > /dev/null
    fi
}

submit_chandra_fallback_batch() {
    assert_coordinator_ownership
    [[ "${CHANDRA_FAILURE_FALLBACK:-disabled}" == "enabled" ]] || return 0
    plan_output="$(python3 "$CPU_LEDGER_SCRIPT" plan-fallback \
        --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" --summary-line)"
    [[ -n "$plan_output" ]] || return 0
    IFS=$'\t' read -r reservation_id cluster index_list batch_status \
        submission_job_name submission_lease_expires <<< "$plan_output"
    task_count="$(awk 'NF {count++} END {print count + 0}' "$index_list")"
    job_name="${submission_job_name:-pdf-fallback-${reservation_id}}"
    if [[ "$batch_status" == "submitting" ]]; then
        IFS=$'\t' read -r recovery_status recovered_job_id <<< \
            "$(recover_reserved_job_id "$cluster" "$job_name")"
        if [[ "$recovery_status" == "found" && "$recovered_job_id" =~ ^[0-9]+$ ]]; then
            record_recovered_job "cpu_fallback_$reservation_id" \
                "$cluster" "$recovered_job_id"
            python3 "$CPU_LEDGER_SCRIPT" record-fallback-submission \
                --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
                --reservation-id "$reservation_id" --status success \
                --job-id "$recovered_job_id" > /dev/null
            return 0
        fi
        [[ "$recovery_status" != "unavailable" ]] || return 0
        if (( $(date +%s) < submission_lease_expires )); then
            return 0
        fi
    fi
    python3 "$CPU_LEDGER_SCRIPT" start-submission \
        --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" --batch-kind fallback \
        --reservation-id "$reservation_id" --job-name "$job_name" > /dev/null
    fallback_export="PROJECT_ROOT=$PROJECT_ROOT,DOCUMENT_MANIFEST=$DOCUMENT_MANIFEST,RUN_FOLDER_LIST=$RUN_FOLDER_LIST,INDEX_LIST=$index_list,CPU_ATTEMPT_LEDGER_ROOT=$CPU_ATTEMPT_LEDGER_ROOT,GPU_QUEUE_ROOT=$GPU_QUEUE_ROOT,HOME=$HOME,PATH=$PATH"
    reserve_dynamic_submission "cpu_fallback_$reservation_id" "$cluster" "$job_name"
    if submission="$(sbatch --parsable \
        --clusters="$cluster" \
        --job-name="$job_name" \
        --output="$PROJECT_ROOT/logs/scale-experiment/pdf-chandra-fallback-$cluster-%A_%a.out" \
        --error="$PROJECT_ROOT/logs/scale-experiment/pdf-chandra-fallback-$cluster-%A_%a.err" \
        --array="$(array_spec "$((task_count - 1))" "$CPU_CONCURRENCY")" \
        --export="$fallback_export" \
        "$FALLBACK_SCRIPT")"; then
        job_id="$(record_job "cpu_fallback_$reservation_id" "$cluster" "$submission")"
        settle_dynamic_submission "cpu_fallback_$reservation_id" "$cluster" "$job_name" accepted "$job_id"
        python3 "$CPU_LEDGER_SCRIPT" record-fallback-submission \
            --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
            --reservation-id "$reservation_id" \
            --status success \
            --job-id "$job_id" > /dev/null
    else
        settle_dynamic_submission "cpu_fallback_$reservation_id" "$cluster" "$job_name" failed -
        python3 "$CPU_LEDGER_SCRIPT" record-fallback-submission \
            --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
            --reservation-id "$reservation_id" \
            --status failed \
            --error "Fallback array submission failed" > /dev/null
    fi
}

submit_cpu_retry_batches() {
    while IFS=$'\t' read -r reservation_id cluster memory_gb walltime \
        index_list dependency_preflight batch_status submission_job_name \
        submission_lease_expires excluded_nodes
    do
        assert_coordinator_ownership
        [[ -n "$reservation_id" ]] || continue
        task_count="$(awk 'NF {count++} END {print count + 0}' "$index_list")"
        (( task_count > 0 )) || continue
        preflight=0
        [[ "$dependency_preflight" == "True" ]] && preflight=1
        job_name="${submission_job_name:-pdf-retry-${reservation_id}}"
        if [[ "$batch_status" == "submitting" ]]; then
            IFS=$'\t' read -r recovery_status recovered_job_id <<< \
                "$(recover_reserved_job_id "$cluster" "$job_name")"
            if [[ "$recovery_status" == "found" && "$recovered_job_id" =~ ^[0-9]+$ ]]; then
                record_recovered_job "cpu_retry_$reservation_id" \
                    "$cluster" "$recovered_job_id"
                python3 "$CPU_LEDGER_SCRIPT" record-retry-submission \
                    --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
                    --reservation-id "$reservation_id" --status success \
                    --job-id "$recovered_job_id" > /dev/null
                continue
            fi
            [[ "$recovery_status" != "unavailable" ]] || continue
            if (( $(date +%s) < submission_lease_expires )); then
                continue
            fi
        fi
        python3 "$CPU_LEDGER_SCRIPT" start-submission \
            --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" --batch-kind retry \
            --reservation-id "$reservation_id" --job-name "$job_name" > /dev/null
        case "$walltime" in
            01:00:00) docling_timeout=600 ;;
            02:00:00) docling_timeout=1200 ;;
            04:00:00) docling_timeout=2400 ;;
            08:00:00) docling_timeout=2400 ;;
            *) echo "Unsupported extraction walltime profile: $walltime" >&2; continue ;;
        esac
        retry_export="PROJECT_ROOT=$PROJECT_ROOT,PROJECT2_OUTPUT_ROOT=$PROJECT2_OUTPUT_ROOT,RUN_GROUP=$RUN_GROUP,DOCUMENT_MANIFEST=$DOCUMENT_MANIFEST,RUN_PREFIX=$RUN_PREFIX,EXPERIMENT_ROOT=$EXPERIMENT_ROOT,RUN_FOLDER_LIST=$RUN_FOLDER_LIST,CPU_TIMING_FOLDER=$CPU_TIMING_FOLDER,CPU_ATTEMPT_LEDGER_ROOT=$CPU_ATTEMPT_LEDGER_ROOT,GPU_QUEUE_ROOT=$GPU_QUEUE_ROOT,CHANDRA_ROUTING_MODE=${CHANDRA_ROUTING_MODE:-enabled},CHANDRA_FAILURE_FALLBACK=${CHANDRA_FAILURE_FALLBACK:-disabled},DOCLING_TIMEOUT_SECONDS=$docling_timeout,DEPENDENCY_PREFLIGHT=$preflight,PAGE_CHECKPOINT_SCHEMA_VERSION=${PAGE_CHECKPOINT_SCHEMA_VERSION:-page-checkpoint-1.1},PROJECT_COMMIT=$PROJECT_COMMIT,ARRAY_OFFSET=0,INDEX_LIST=$index_list,HOME=$HOME,PATH=$PATH"
        reserve_dynamic_submission "cpu_retry_$reservation_id" "$cluster" "$job_name"
        exclude_arguments=()
        if [[ -n "$excluded_nodes" ]]; then
            [[ "$excluded_nodes" =~ ^[A-Za-z0-9._,-]+$ ]] || {
                echo "Invalid retry node exclusion list: $excluded_nodes" >&2
                continue
            }
            [[ -z "$excluded_nodes" ]] || exclude_arguments=(--exclude="$excluded_nodes")
        fi
        if submission="$(sbatch --parsable \
            --clusters="$cluster" \
            --job-name="$job_name" \
            --output="$PROJECT_ROOT/logs/scale-experiment/pdf-scale-retry-$cluster-%A_%a.out" \
            --error="$PROJECT_ROOT/logs/scale-experiment/pdf-scale-retry-$cluster-%A_%a.err" \
            --array="$(array_spec "$((task_count - 1))" "$CPU_CONCURRENCY")" \
            --cpus-per-task=1 \
            --mem="${memory_gb}G" \
            --time="$walltime" \
            "${exclude_arguments[@]}" \
            --export="$retry_export" \
            "$CPU_SCRIPT")"; then
            job_id="$(record_job "cpu_retry_$reservation_id" "$cluster" "$submission")"
            settle_dynamic_submission "cpu_retry_$reservation_id" "$cluster" "$job_name" accepted "$job_id"
            python3 "$CPU_LEDGER_SCRIPT" record-retry-submission \
                --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
                --reservation-id "$reservation_id" \
                --status success \
                --job-id "$job_id" > /dev/null
        else
            settle_dynamic_submission "cpu_retry_$reservation_id" "$cluster" "$job_name" failed -
            python3 "$CPU_LEDGER_SCRIPT" record-retry-submission \
                --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
                --reservation-id "$reservation_id" \
                --status failed \
                --error "Retry array submission failed" > /dev/null
        fi
    done < <(python3 "$CPU_LEDGER_SCRIPT" plan-retries \
        --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" --summary-lines)
}

sync_cpu_producers() {
    assert_coordinator_ownership
    python3 "$CPU_LEDGER_SCRIPT" sync-producers \
        --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
        --queue-root "$GPU_QUEUE_ROOT" \
        --run-folder-list "$RUN_FOLDER_LIST" \
        --status-folder "$CPU_STATUS_FOLDER" \
        --complete-only > /dev/null
}

GPU_REPLACEMENT_FOLDER="$EXPERIMENT_ROOT/gpu-worker-replacements"
mkdir -m 700 -p "$GPU_REPLACEMENT_FOLDER"

submit_failed_gpu_replacements() {
    assert_coordinator_ownership
    while IFS=$'\t' read -r stage cluster job_id
    do
        [[ ( "$stage" == gpu_worker_* || "$stage" == "chandra_worker" ) && \
           "$job_id" =~ ^[0-9]+$ ]] || continue
        [[ ! -f "$GPU_QUEUE_ROOT/expected-cleanup/$job_id" ]] || continue
        gpu_target="${stage#gpu_worker_}"
        [[ "$stage" == "chandra_worker" ]] && gpu_target="chandra"
        model_kind="granite"
        [[ "$gpu_target" == "chandra" ]] && model_kind="chandra"
        replacements="$(find "$GPU_REPLACEMENT_FOLDER" -maxdepth 1 -type f \
            -name "${model_kind}-*.replacement" -printf '.' | wc -c)"
        while IFS='|' read -r job_id_display allocation_id job_name state reason exit_code
        do
            array_task_id="${job_id_display##*_}"
            [[ "$array_task_id" =~ ^[0-9]+$ ]] || continue
            (( array_task_id != 4294967294 )) || continue
            state="${state%%+*}"
            case "$state" in
                BOOT_FAIL|CANCELLED|DEADLINE|FAILED|NODE_FAIL|OUT_OF_MEMORY|\
                    PREEMPTED|REVOKED|TIMEOUT) ;;
                *) continue ;;
            esac
            marker="$GPU_REPLACEMENT_FOLDER/${model_kind}-${cluster}-${allocation_id}.replacement"
            [[ ! -f "$marker" ]] || continue
            if (( replacements >= GPU_WORKER_REPLACEMENT_LIMIT )); then
                exhausted="$GPU_REPLACEMENT_FOLDER/${model_kind}.exhausted"
                if [[ ! -f "$exhausted" ]]; then
                    temporary="$exhausted.tmp.${SLURM_JOB_ID}"
                    printf '%s\t%s\t%s\n' \
                        "$allocation_id" "$state" "$(date +%s)" > "$temporary"
                    mv -- "$temporary" "$exhausted"
                fi
                continue
            fi
            if [[ "$gpu_target" == "v100" ]]; then
                submit_gpu_pool gpsc5 v100 1 gpu_v100 ssc_dsai__gpu_v100 ""
            elif [[ "$gpu_target" == "a100" ]]; then
                submit_gpu_pool gpsc7 a100 1 gpu_a100 ssc_dsai__gpu_a100 \
                    "image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu24.04"
            else
                endpoint_count="$(awk 'NF {count++} END {print count + 0}' \
                    "$CHANDRA_ENDPOINT_FILE")"
                endpoint_line=$(((array_task_id + replacements + 1) % endpoint_count + 1))
                replacement_endpoint="$(sed -n "${endpoint_line}p" \
                    "$CHANDRA_ENDPOINT_FILE" | awk '{print $1}')"
                submit_chandra_pool 1 "$replacement_endpoint"
            fi
            if [[ "${GPU_LAST_SUBMISSION_STATUS:-failed}" != "success" ]]; then
                marker="$GPU_REPLACEMENT_FOLDER/${model_kind}-${cluster}-${allocation_id}-submission-$replacements.replacement"
            fi
            temporary="$marker.tmp.${SLURM_JOB_ID}"
            printf '%s\t%s\t%s\t%s\t%s\n' \
                "$allocation_id" "$state" "$reason" "$exit_code" "$(date +%s)" \
                > "$temporary"
            mv -- "$temporary" "$marker"
            replacements=$((replacements + 1))
        done < <(sacct -M "$cluster" -X -j "$job_id" --array -n -P \
            --format=JobID,JobIDRaw,JobName,State,Reason,ExitCode \
            2>/dev/null || true)
    done < "$JOB_FILE"
}

GPU_CONTINUATION_FOLDER="$EXPERIMENT_ROOT/gpu-worker-continuations"
mkdir -m 700 -p "$GPU_CONTINUATION_FOLDER"

worker_ended_at_capacity() {
    allocation_id="$1"

    for worker_record in "$GPU_QUEUE_ROOT"/workers/*.json
    do
        [[ -f "$worker_record" ]] || continue
        if grep -Fq "\"slurm_job_id\": \"$allocation_id\"" "$worker_record" && \
           grep -Eq '"exit_reason": "(max_tasks|worker_deadline)"' \
               "$worker_record"; then
            return 0
        fi
    done
    return 1
}

submit_completed_gpu_continuations() {
    assert_coordinator_ownership
    python3 "$QUEUE_SCRIPT" status \
        --queue-root "$GPU_QUEUE_ROOT" --complete-only && return 0

    while IFS=$'\t' read -r stage cluster job_id
    do
        [[ ( "$stage" == gpu_worker_* || "$stage" == "chandra_worker" ) && \
           "$job_id" =~ ^[0-9]+$ ]] || continue
        gpu_target="${stage#gpu_worker_}"
        [[ "$stage" == "chandra_worker" ]] && gpu_target="chandra"
        model_kind="granite"
        [[ "$gpu_target" == "chandra" ]] && model_kind="chandra"
        while IFS='|' read -r job_id_display allocation_id job_name state
        do
            array_task_id="${job_id_display##*_}"
            [[ "$array_task_id" =~ ^[0-9]+$ ]] || continue
            (( array_task_id != 4294967294 )) || continue
            [[ "${state%%+*}" == "COMPLETED" ]] || continue
            worker_ended_at_capacity "$allocation_id" || continue

            marker="$GPU_CONTINUATION_FOLDER/${model_kind}-${cluster}-${allocation_id}.continuation"
            [[ ! -f "$marker" ]] || continue
            failures="$(find "$GPU_CONTINUATION_FOLDER" -maxdepth 1 -type f \
                -name "${model_kind}-${cluster}-${allocation_id}-*.continuation-failure" \
                -printf '.' | wc -c)"
            if (( failures >= GPU_WORKER_REPLACEMENT_LIMIT )); then
                exhausted="$GPU_CONTINUATION_FOLDER/${model_kind}-${cluster}-${allocation_id}.exhausted"
                if [[ ! -f "$exhausted" ]]; then
                    temporary="$exhausted.tmp.${SLURM_JOB_ID}"
                    printf '%s\n' "$(date +%s)" > "$temporary"
                    mv -- "$temporary" "$exhausted"
                fi
                continue
            fi

            if [[ "$gpu_target" == "v100" ]]; then
                submit_gpu_pool gpsc5 v100 1 gpu_v100 ssc_dsai__gpu_v100 ""
            elif [[ "$gpu_target" == "a100" ]]; then
                submit_gpu_pool gpsc7 a100 1 gpu_a100 ssc_dsai__gpu_a100 \
                    "image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu24.04"
            else
                endpoint_count="$(awk 'NF {count++} END {print count + 0}' \
                    "$CHANDRA_ENDPOINT_FILE")"
                endpoint_line=$(((array_task_id + failures + 1) % endpoint_count + 1))
                continuation_endpoint="$(sed -n "${endpoint_line}p" \
                    "$CHANDRA_ENDPOINT_FILE" | awk '{print $1}')"
                submit_chandra_pool 1 "$continuation_endpoint"
            fi

            if [[ "${GPU_LAST_SUBMISSION_STATUS:-failed}" == "success" ]]; then
                temporary="$marker.tmp.${SLURM_JOB_ID}"
                printf '%s\t%s\t%s\n' \
                    "$allocation_id" "$state" "$(date +%s)" > "$temporary"
                mv -- "$temporary" "$marker"
            else
                failure_marker="$GPU_CONTINUATION_FOLDER/${model_kind}-${cluster}-${allocation_id}-$((failures + 1)).continuation-failure"
                temporary="$failure_marker.tmp.${SLURM_JOB_ID}"
                printf '%s\n' "$(date +%s)" > "$temporary"
                mv -- "$temporary" "$failure_marker"
            fi
        done < <(sacct -M "$cluster" -X -j "$job_id" --array -n -P \
            --format=JobID,JobIDRaw,JobName,State 2>/dev/null || true)
    done < "$JOB_FILE"
}

gpu_jobs_are_live() {
    local requested_kind="${1:-all}"
    local stage cluster job_id model_kind
    while IFS=$'\t' read -r stage cluster job_id
    do
        [[ ( "$stage" == gpu_worker_* || "$stage" == "chandra_worker" ) && \
           "$job_id" =~ ^[0-9]+$ ]] || continue
        model_kind="granite"
        [[ "$stage" == "chandra_worker" ]] && model_kind="chandra"
        [[ "$requested_kind" == "all" || "$requested_kind" == "$model_kind" ]] \
            || continue
        if [[ -n "$(squeue -h -M "$cluster" -j "$job_id" 2>/dev/null || true)" ]]; then
            return 0
        fi
    done < "$JOB_FILE"
    return 1
}

model_has_nonterminal_tasks() {
    local model_kind="$1"

    if [[ "$model_kind" == "granite" ]]; then
        python3 "$QUEUE_SCRIPT" status --queue-root "$GPU_QUEUE_ROOT" \
            --nonterminal-task-type chart > /dev/null 2>&1 || \
        python3 "$QUEUE_SCRIPT" status --queue-root "$GPU_QUEUE_ROOT" \
            --nonterminal-task-type photograph > /dev/null 2>&1
    else
        python3 "$QUEUE_SCRIPT" status --queue-root "$GPU_QUEUE_ROOT" \
            --nonterminal-task-type chandra_ocr > /dev/null 2>&1
    fi
}

record_gpu_exhaustion() {
    assert_coordinator_ownership
    local model_kind="$1"
    local reason="$2"
    local exhausted="$GPU_REPLACEMENT_FOLDER/${model_kind}-${reason}.exhausted"
    local temporary
    [[ -f "$exhausted" ]] && return 0
    temporary="$exhausted.tmp.${SLURM_JOB_ID}"
    printf '%s\n' "$(date +%s)" > "$temporary"
    mv -- "$temporary" "$exhausted"
}

gpu_exhaustion_recorded() {
    local model_kind="$1"
    find "$GPU_REPLACEMENT_FOLDER" -maxdepth 1 -type f \
        -name "${model_kind}*.exhausted" -print -quit | grep -q . && return 0
    find "$GPU_CONTINUATION_FOLDER" -maxdepth 1 -type f \
        -name "${model_kind}-*.exhausted" -print -quit | grep -q .
}

fail_exhausted_model_tasks() {
    assert_coordinator_ownership
    local model_kind="$1"
    local reason="$2"
    model_has_nonterminal_tasks "$model_kind" || return 0
    gpu_jobs_are_live "$model_kind" && return 0

    PARTIAL_REPORT=1
    if [[ "$model_kind" == "granite" ]]; then
        python3 "$QUEUE_SCRIPT" fail-open-tasks \
            --queue-root "$GPU_QUEUE_ROOT" \
            --task-type chart --task-type photograph \
            --reason "$reason" > /dev/null
    else
        python3 "$QUEUE_SCRIPT" fail-open-tasks \
            --queue-root "$GPU_QUEUE_ROOT" \
            --task-type chandra_ocr \
            --reason "$reason" > /dev/null
    fi
}

retry_failed_gpu_pool_submissions() {
    assert_coordinator_ownership
    targets=(v100 a100)
    if [[ "${CHANDRA_ROUTING_MODE:-enabled}" == "enabled" || \
          "${CHANDRA_FAILURE_FALLBACK:-disabled}" == "enabled" ]]; then
        targets+=(chandra)
    fi
    for gpu_target in "${targets[@]}"
    do
        report_stage="gpu_worker_$gpu_target"
        [[ "$gpu_target" == "chandra" ]] && report_stage="chandra_worker"
        if awk -F '\t' -v target="$report_stage" \
            '$1 == target && $7 == "success" {found=1} END {exit !found}' \
            "$GPU_SUBMISSION_REPORT"; then
            continue
        fi
        attempts="$(awk -F '\t' -v target="$report_stage" \
            '$1 == target {count++} END {print count + 0}' \
            "$GPU_SUBMISSION_REPORT")"
        (( attempts <= GPU_WORKER_REPLACEMENT_LIMIT )) || continue
        if [[ "$gpu_target" == "v100" ]]; then
            submit_gpu_pool gpsc5 v100 "$V100_WORKERS" \
                gpu_v100 ssc_dsai__gpu_v100 ""
        elif [[ "$gpu_target" == "a100" ]]; then
            submit_gpu_pool gpsc7 a100 "$A100_WORKERS" \
                gpu_a100 ssc_dsai__gpu_a100 \
                "image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu24.04"
        else
            chandra_workers="$(awk 'NF {count++} END {print count + 0}' \
                "$CHANDRA_ENDPOINT_FILE")"
            submit_chandra_pool "$chandra_workers"
        fi
    done

    if ! awk -F '\t' \
        '$1 ~ /^gpu_worker_(v100|a100)$/ && $7 == "success" \
            {found=1} END {exit !found}' "$GPU_SUBMISSION_REPORT"; then
        v100_attempts="$(awk -F '\t' '$1 == "gpu_worker_v100" {count++} \
            END {print count + 0}' "$GPU_SUBMISSION_REPORT")"
        a100_attempts="$(awk -F '\t' '$1 == "gpu_worker_a100" {count++} \
            END {print count + 0}' "$GPU_SUBMISSION_REPORT")"
        if (( v100_attempts > GPU_WORKER_REPLACEMENT_LIMIT && \
              a100_attempts > GPU_WORKER_REPLACEMENT_LIMIT )); then
            record_gpu_exhaustion granite initial-submission
        fi
    fi

    if [[ "${CHANDRA_ROUTING_MODE:-enabled}" == "enabled" || \
          "${CHANDRA_FAILURE_FALLBACK:-disabled}" == "enabled" ]] && \
       ! awk -F '\t' '$1 == "chandra_worker" && $7 == "success" \
            {found=1} END {exit !found}' "$GPU_SUBMISSION_REPORT"; then
        chandra_attempts="$(awk -F '\t' '$1 == "chandra_worker" {count++} \
            END {print count + 0}' "$GPU_SUBMISSION_REPORT")"
        if (( chandra_attempts > GPU_WORKER_REPLACEMENT_LIMIT )); then
            record_gpu_exhaustion chandra initial-submission
        fi
    fi
}

CPU_CLOSED=0
GPU_WORKERS_STOPPED=0

while true
do
    if (( EXTERNAL_CHANDRA_SERVICES == 1 )) && \
       [[ -f "$SERVICE_SESSION_ROOT/abort" ]]; then
        echo "Phase abort requested; coordinator will stop submitting work." >&2
        exit 143
    fi
    now="$(date +%s)"
    heartbeat_coordinator_lease
    verify_project_checkout
    reconcile_cpu_allocations
    submit_cpu_retry_batches
    submit_chandra_fallback_batch
    python3 "$CPU_LEDGER_SCRIPT" reconcile-fallbacks \
        --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
        --queue-root "$GPU_QUEUE_ROOT" > /dev/null
    sync_cpu_producers || true
    if (( RESERVED_MODE == 0 && EXTERNAL_CHANDRA_SERVICES == 0 )); then
        retry_failed_gpu_pool_submissions
        submit_failed_gpu_replacements
        submit_completed_gpu_continuations
    elif [[ -n "$RESERVED_SUPERVISOR_PID" ]] && \
         ! kill -0 "$RESERVED_SUPERVISOR_PID" 2>/dev/null; then
        if [[ -f "$SERVICE_SESSION_ROOT/supervisor.success" ]]; then
            GPU_WORKERS_STOPPED=1
        else
            PARTIAL_REPORT=1
            python3 "$QUEUE_SCRIPT" stop --queue-root "$GPU_QUEUE_ROOT" \
                --reason reserved_service_supervisor_failed > /dev/null
            python3 "$QUEUE_SCRIPT" fail-open-tasks \
                --queue-root "$GPU_QUEUE_ROOT" \
                --reason "Reserved service supervisor failed" > /dev/null
            GPU_WORKERS_STOPPED=1
        fi
    fi

    if (( CPU_CLOSED == 0 )) && \
       python3 "$CPU_LEDGER_SCRIPT" status \
           --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" --complete-only && \
       sync_cpu_producers; then
        python3 "$QUEUE_SCRIPT" production-complete \
            --queue-root "$GPU_QUEUE_ROOT" \
            --missing-reason missing_producer_status > /dev/null
        CPU_CLOSED=1
    fi

    if (( now >= REQUEUE_EPOCH )); then
        checkpoint_and_requeue
    fi

    if (( CPU_CLOSED == 1 && EXTERNAL_CHANDRA_SERVICES == 0 && \
          GPU_POOL_SUBMISSIONS == 0 && GPU_WORKERS_STOPPED == 0 )); then
        PARTIAL_REPORT=1
        python3 "$QUEUE_SCRIPT" stop \
            --queue-root "$GPU_QUEUE_ROOT" \
            --reason all_gpu_worker_submissions_failed > /dev/null
        python3 "$QUEUE_SCRIPT" fail-open-tasks \
            --queue-root "$GPU_QUEUE_ROOT" \
            --reason "No GPU worker pool was submitted successfully" > /dev/null
        GPU_WORKERS_STOPPED=1
    fi

    if (( CPU_CLOSED == 1 && GPU_WORKERS_STOPPED == 0 )); then
        for model_kind in granite chandra
        do
            if gpu_exhaustion_recorded "$model_kind"; then
                fail_exhausted_model_tasks "$model_kind" \
                    "${model_kind^} GPU worker recovery limit exhausted"
            fi
        done
    fi

    python3 "$FINALIZATION_QUEUE_SCRIPT" reconcile \
        --queue-root "$FINALIZATION_QUEUE_ROOT" > /dev/null
    release_finished_finalization_submissions
    submit_ready_batches

    if (( CPU_CLOSED == 1 && GPU_WORKERS_STOPPED == 0 )) && \
       python3 "$QUEUE_SCRIPT" status \
           --queue-root "$GPU_QUEUE_ROOT" --complete-only; then
        python3 "$QUEUE_SCRIPT" stop \
            --queue-root "$GPU_QUEUE_ROOT" --reason queue_complete > /dev/null

        if (( EXTERNAL_CHANDRA_SERVICES == 1 )); then
            GPU_WORKERS_STOPPED=1
        elif (( RESERVED_MODE == 1 )); then
            if [[ -f "$SERVICE_SESSION_ROOT/supervisor.success" ]]; then
                if wait "$RESERVED_SUPERVISOR_PID"; then
                    GPU_WORKERS_STOPPED=1
                else
                    PARTIAL_REPORT=1
                fi
            elif [[ -f "$SERVICE_SESSION_ROOT/supervisor.failed" ]]; then
                PARTIAL_REPORT=1
                GPU_WORKERS_STOPPED=1
            fi
        elif cancel_and_settle_jobs '^(gpu_worker_|chandra_worker$)'; then
            GPU_WORKERS_STOPPED=1
        else
            PARTIAL_REPORT=1
        fi
    fi

    python3 "$FINALIZATION_QUEUE_SCRIPT" reconcile \
        --queue-root "$FINALIZATION_QUEUE_ROOT" > /dev/null

    record_queue_snapshot "$now"

    if (( CPU_CLOSED == 1 && GPU_WORKERS_STOPPED == 1 )) && \
       python3 "$QUEUE_SCRIPT" status \
           --queue-root "$GPU_QUEUE_ROOT" --complete-only && \
       python3 "$FINALIZATION_QUEUE_SCRIPT" status \
           --queue-root "$FINALIZATION_QUEUE_ROOT" --complete-only; then
        settle_attempt_deadline=$((now + SETTLE_RETRY_SECONDS))

        if settle_recorded_jobs '^finalize_batch_' "$settle_attempt_deadline"; then
            record_queue_snapshot "$(date +%s)" 1
            break
        fi
    fi

    echo "CPU: $(python3 "$CPU_LEDGER_SCRIPT" status \
        --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" --summary-line)"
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
    "$FINAL_SUBMISSION_REPORT" "$GPU_SUBMISSION_REPORT"

python3 "$FINALIZATION_QUEUE_SCRIPT" write-failure-report \
    --queue-root "$FINALIZATION_QUEUE_ROOT" \
    --output "$FINAL_FAILURE_REPORT" > /dev/null
chmod 0400 "$FINAL_FAILURE_REPORT"

write_summary

echo "Multi-cluster experiment complete: $EXPERIMENT_ROOT"
