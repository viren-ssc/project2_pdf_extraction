#!/bin/bash -l

#SBATCH --job-name=chandra-stream-controller
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%j.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=7-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@180
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail
umask 0077

for name in PROJECT_ROOT PROJECT2_STATE_ROOT SCALE_PDF_LIST \
    SCALE_PDF_ROOT RUN_FAMILY \
    SERVICE_SESSION_ROOT EXPECTED_PROJECT_COMMIT CHANDRA_MODEL_ID \
    GRANITE_MODEL_ID CHANDRA_CLIENT_CONCURRENCY GRANITE_CLIENT_CONCURRENCY \
    VISION_GPU_MEMORY_UTILIZATION VISION_MAX_NUM_SEQS \
    VISION_GPU_COUNT VISION_STARTUP_MIN_GPUS \
    EXPERIMENT_PHASE
do
    [[ -n "${!name:-}" ]] || { echo "$name was not supplied" >&2; exit 2; }
done
# Only recovery supplies a count; fresh runs size themselves from input preparation.
export EXPECTED_DOCUMENTS="${EXPECTED_DOCUMENTS:-auto}"

session_tool="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/service_session.py"
submitter="$PROJECT_ROOT/slurm/scale-experiment/submit_multicluster_experiment.sh"
project_commit="$(git -C "$PROJECT_ROOT" rev-parse HEAD)"
controller_user="$(id -un)"
[[ "$project_commit" == "$EXPECTED_PROJECT_COMMIT" ]] || { echo "Project commit changed" >&2; exit 2; }
[[ -z "$(git -C "$PROJECT_ROOT" status --porcelain --untracked-files=normal)" ]] || { echo "Project checkout is dirty" >&2; exit 2; }
ACTIVE_EXPERIMENT_ROOT=""
ACTIVE_PHASE=""
PHASE_ABORT_HANDLED=0
SIGNAL_CLEANUP_SECONDS=90
SIGNAL_CLEANUP_DEADLINE=0
ACTIVE_COMMAND_TIMEOUT_SECONDS=60
SCHEDULER_QUERY_ATTEMPTS=5
SCHEDULER_QUERY_RETRY_SECONDS=5
SERVICE_STARTUP_TIMEOUT_SECONDS=3600
SERVICE_STARTUP_POLL_SECONDS=10
SERVICE_RESERVATIONS="$SERVICE_SESSION_ROOT/service_submission_reservations.tsv"
ACTIVE_SUBMITTER_PID=""
REBALANCING_MODE="${REBALANCING_MODE:-enabled}"
REBALANCE_POLL_SECONDS="${REBALANCE_POLL_SECONDS:-60}"
REBALANCE_PERSISTENCE_SAMPLES="${REBALANCE_PERSISTENCE_SAMPLES:-5}"
REBALANCE_MIN_DWELL_SECONDS="${REBALANCE_MIN_DWELL_SECONDS:-1800}"
REBALANCE_BENEFIT_MULTIPLIER="${REBALANCE_BENEFIT_MULTIPLIER:-2.0}"
REBALANCE_SWITCH_COST_SECONDS="${REBALANCE_SWITCH_COST_SECONDS:-300}"
REBALANCE_MAX_SWITCH_FAILURES="${REBALANCE_MAX_SWITCH_FAILURES:-2}"
GPU_IDLE_RELEASE_SECONDS="${GPU_IDLE_RELEASE_SECONDS:-900}"
VISION_SERVICE_MAX_REPLACEMENTS="${VISION_SERVICE_MAX_REPLACEMENTS:-$VISION_GPU_COUNT}"
SERVICE_REPLACEMENTS=0
SUBMITTED_SERVICE_JOB=""
CHANDRA_MAX_SOURCE_PIXELS="${CHANDRA_MAX_SOURCE_PIXELS:-100000000}"
CHANDRA_MAX_INPUT_PIXELS="${CHANDRA_MAX_INPUT_PIXELS:-6291456}"
CHANDRA_MAX_INPUT_EDGE="${CHANDRA_MAX_INPUT_EDGE:-4096}"
rebalancer="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/dynamic_gpu_rebalancer.py"
queue_tool="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/gpu_task_queue.py"
recovery_tool="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/resume_streaming_experiment.py"
recovery_submitter="$PROJECT_ROOT/slurm/scale-experiment/submit_resumed_coordinator.sh"

if [[ -n "${RECOVERY_PLAN:-}" ]]; then
    [[ "$(sha256sum "$RECOVERY_PLAN" | awk '{print $1}')" == \
        "${RECOVERY_PLAN_SHA256:-}" ]] || {
        echo "Recovery plan hash differs" >&2
        exit 2
    }
    timeout --signal=KILL "${ACTIVE_COMMAND_TIMEOUT_SECONDS:-60}s" \
        python3 "$recovery_tool" verify --plan "$RECOVERY_PLAN" > /dev/null
fi

handle_signal() {
    local status="$1"
    SIGNAL_CLEANUP_DEADLINE=$(($(date +%s) + SIGNAL_CLEANUP_SECONDS))
    if [[ "$ACTIVE_SUBMITTER_PID" =~ ^[0-9]+$ ]]; then
        kill -TERM -- "-$ACTIVE_SUBMITTER_PID" 2>/dev/null || true
        sleep 2
        kill -KILL -- "-$ACTIVE_SUBMITTER_PID" 2>/dev/null || true
        wait "$ACTIVE_SUBMITTER_PID" 2>/dev/null || true
        ACTIVE_SUBMITTER_PID=""
    fi
    exit "$status"
}

run_with_cleanup_deadline() {
    local remaining
    if (( SIGNAL_CLEANUP_DEADLINE == 0 )); then
        timeout --signal=KILL "${ACTIVE_COMMAND_TIMEOUT_SECONDS}s" "$@"
        return
    fi
    remaining=$((SIGNAL_CLEANUP_DEADLINE - $(date +%s)))
    (( remaining > 0 )) || return 124
    (( remaining <= 3 )) || remaining=3
    timeout --signal=KILL "${remaining}s" "$@"
}

sleep_with_cleanup_deadline() {
    local requested="$1" remaining
    if (( SIGNAL_CLEANUP_DEADLINE == 0 )); then
        sleep "$requested"
        return
    fi
    remaining=$((SIGNAL_CLEANUP_DEADLINE - $(date +%s)))
    (( remaining > 0 )) || return 124
    (( requested < remaining )) || requested="$remaining"
    sleep "$requested"
}

scheduler_query() {
    local attempt output error_output status=1
    local error_file
    error_file="$(mktemp)"
    for attempt in $(seq 1 "$SCHEDULER_QUERY_ATTEMPTS"); do
        if output="$(timeout --signal=KILL \
            "${ACTIVE_COMMAND_TIMEOUT_SECONDS}s" "$@" 2>"$error_file")"; then
            if [[ -s "$error_file" ]]; then
                cat "$error_file" >&2
            fi
            rm -f "$error_file"
            printf '%s\n' "$output"
            return 0
        else
            status=$?
        fi
        error_output="$(<"$error_file")"
        # squeue -j errors for jobs that already left the queue; that means "not queued", not an outage.
        if [[ "$1" == "squeue" && "$error_output" == *"Invalid job id specified"* ]]; then
            rm -f "$error_file"
            return 0
        fi
        echo "Scheduler query attempt $attempt/$SCHEDULER_QUERY_ATTEMPTS failed: $error_output" >&2
        if (( attempt < SCHEDULER_QUERY_ATTEMPTS )); then
            if ! sleep_with_cleanup_deadline "$SCHEDULER_QUERY_RETRY_SECONDS"; then
                rm -f "$error_file"
                return 1
            fi
        fi
    done
    rm -f "$error_file"
    return "$status"
}

cleanup() {
    status=$?
    trap - EXIT INT TERM
    set +e
    if (( status == 0 )); then
        run_with_cleanup_deadline touch "$SERVICE_SESSION_ROOT/stop" || \
            echo "Could not write the service stop marker" >&2
    else
        run_with_cleanup_deadline touch "$SERVICE_SESSION_ROOT/abort" || \
            echo "Could not write the service abort marker" >&2
        if [[ -n "$ACTIVE_EXPERIMENT_ROOT" && "$PHASE_ABORT_HANDLED" == 0 ]]; then
            if ! abort_phase "$ACTIVE_EXPERIMENT_ROOT" "$ACTIVE_PHASE" \
                "streaming controller exited with status $status" \
                "$SIGNAL_CLEANUP_DEADLINE"; then
                echo "Controller exit cleanup did not settle every phase job" >&2
                if (( SIGNAL_CLEANUP_DEADLINE == 0 )); then
                    status=2
                fi
            fi
        fi
        if declare -F cancel_reserved_jobs > /dev/null; then
            cancel_reserved_jobs "$SERVICE_RESERVATIONS" || \
                echo "Could not cancel every reserved vision service" >&2
        fi
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'handle_signal 130' INT
trap 'handle_signal 143' TERM

manifest_sha() {
    timeout --signal=KILL "${ACTIVE_COMMAND_TIMEOUT_SECONDS}s" \
        sha256sum "$1" | awk '{print $1}'
}
validate_service_jobs() {
    local minimum="${1:-$VISION_GPU_COUNT}"
    local running=0 slot job state
    while IFS=$'\t' read -r slot job
    do
        [[ "$job" =~ ^[0-9]+$ ]] || return 1
        state="$(scheduler_query squeue -h -M gpsc7 -j "$job" -o '%T' |
            awk 'NF {print; exit}')" || return 1
        if [[ "$state" == "RUNNING" ]]; then
            running=$((running + 1))
        fi
    done < "$SERVICE_SESSION_ROOT/service_jobs.tsv"
    (( running >= minimum ))
}
wait_for_services() {
    local deadline service_status
    deadline=$(($(date +%s) + SERVICE_STARTUP_TIMEOUT_SECONDS))
    while (( $(date +%s) < deadline )); do
        if validate_service_jobs "$VISION_STARTUP_MIN_GPUS" && \
           timeout --signal=KILL "${ACTIVE_COMMAND_TIMEOUT_SECONDS}s" \
               python3 "$session_tool" verify-live \
               --root "$SERVICE_SESSION_ROOT" \
               --minimum-services "$VISION_STARTUP_MIN_GPUS" \
               --require-both-models 2>/dev/null; then
            echo "At least $VISION_STARTUP_MIN_GPUS of $VISION_GPU_COUNT requested vision services are healthy."
            return 0
        fi
        if service_failure; then
            echo "A vision service terminated during startup." >&2
            return 1
        else
            service_status=$?
            if (( service_status == 2 )); then
                echo "Vision service accounting query failed during startup." >&2
                return 1
            fi
        fi
        sleep "$SERVICE_STARTUP_POLL_SECONDS"
    done
    echo "The minimum vision service set did not become healthy within ${SERVICE_STARTUP_TIMEOUT_SECONDS} seconds." >&2
    return 1
}
service_failure() {
    local slot job live_state state
    while IFS=$'\t' read -r slot job
    do
        if ! live_state="$(scheduler_query squeue -h -M gpsc7 -j "$job" -o '%T' |
            awk 'NF {print; exit}')"; then
            echo "Could not query live vision service slot $slot job $job" >&2
            return 2
        fi
        if [[ -n "$live_state" ]]; then
            continue
        fi
        if ! state="$(scheduler_query sacct -M gpsc7 -X -j "$job" -n -P -o State |
            awk -F '|' 'NF {print $1; exit}')"; then
            echo "Could not query vision service slot $slot job $job" >&2
            return 2
        fi
        if [[ -z "$state" ]]; then
            echo "No accounting state for vision service slot $slot job $job" >&2
            return 2
        fi
        case "$state" in
            COMPLETED*|FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*|BOOT_FAIL*|PREEMPTED*|DEADLINE*|REVOKED*)
                if ! live_state="$(scheduler_query squeue -h -M gpsc7 -j "$job" -o '%T' |
                    awk 'NF {print; exit}')"; then
                    echo "Could not confirm vision service slot $slot job $job termination" >&2
                    return 2
                fi
                [[ -z "$live_state" ]] || continue
                echo "Vision service slot $slot job $job terminated: $state" >&2
                replace_service_slot "$slot" "$job" "$state" && continue
                return 0
                ;;
        esac
    done < "$SERVICE_SESSION_ROOT/service_jobs.tsv"
    return 1
}
recover_initial_submissions() {
    local experiment_root="$1" settle_deadline="${2:-0}" reservation_file job_file
    local stage cluster job_name live_ids job_id
    reservation_file="$experiment_root/initial_submission_reservations.tsv"
    job_file="$experiment_root/job_ids.tsv"
    [[ -f "$reservation_file" && -f "$job_file" ]] || return 0
    while IFS=$'\t' read -r stage cluster job_name
    do
        [[ -n "$job_name" ]] || continue
        live_ids=""
        for _ in $(seq 1 5); do
            (( settle_deadline == 0 || $(date +%s) < settle_deadline )) || return 1
            if ! live_ids="$(run_with_cleanup_deadline squeue \
                -h -M "$cluster" -r -u "$controller_user" \
                -n "$job_name" -o '%A')"; then
                echo "Could not recover initial reservation $job_name on $cluster" >&2
                return 1
            fi
            [[ -n "$live_ids" ]] && break
            sleep_with_cleanup_deadline 2 || return 1
        done
        live_ids="$(printf '%s\n' "$live_ids" | awk 'NF && !seen[$1]++ {print $1}')"
        [[ -n "$live_ids" ]] || continue
        [[ "$(printf '%s\n' "$live_ids" | awk 'NF {count++} END {print count + 0}')" == 1 ]] || {
            echo "Initial reservation $job_name matched multiple live jobs" >&2
            return 1
        }
        job_id="$live_ids"
        [[ "$job_id" =~ ^[0-9]+$ ]] || return 1
        if ! awk -F '\t' -v id="$job_id" '$3 == id {found=1} END {exit !found}' \
            "$job_file"; then
            chmod 0600 "$job_file"
            printf '%s\t%s\t%s\n' "$stage" "$cluster" "$job_id" >> "$job_file"
            chmod 0400 "$job_file"
        fi
    done < <(awk -F '\t' '
        NR > 1 {latest[$3]=$4; stage[$3]=$1; cluster[$3]=$2}
        END {for (name in latest) if (latest[name] == "submitting" || latest[name] == "failed")
            print stage[name] "\t" cluster[name] "\t" name}
    ' "$reservation_file")
}
cancel_phase_jobs() {
    local job_file="$1" phase_name="$2" coordinator="$3"
    local settle_deadline="${4:-0}"
    local stage cluster job live_jobs remaining query_failed
    [[ -f "$job_file" ]] || {
        echo "Missing $phase_name job manifest: $job_file" >&2
        return 1
    }

    # Give the coordinator time to observe the abort marker after recording any
    # accepted submission. Force cancellation only if cooperative exit stalls.
    for _ in $(seq 1 30); do
        (( settle_deadline == 0 || $(date +%s) < settle_deadline )) || break
        if ! live_jobs="$(run_with_cleanup_deadline squeue \
            -h -M gpsc5 -r -u "$controller_user" -o '%A')"; then
            echo "Could not query gpsc5 while stopping the $phase_name coordinator" >&2
            (( settle_deadline == 0 )) || return 1
            sleep 2
            continue
        fi
        if ! grep -Fqx "$coordinator" <<< "$live_jobs"; then
            break
        fi
        sleep_with_cleanup_deadline 2 || return 1
    done
    if ! live_jobs="$(run_with_cleanup_deadline squeue \
        -h -M gpsc5 -r -u "$controller_user" -o '%A')"; then
        echo "Could not verify the $phase_name coordinator stopped" >&2
        return 1
    fi
    if grep -Fqx "$coordinator" <<< "$live_jobs"; then
        run_with_cleanup_deadline scancel -M gpsc5 "$coordinator" || return 1
        for _ in $(seq 1 30); do
            (( settle_deadline == 0 || $(date +%s) < settle_deadline )) || break
            if ! live_jobs="$(run_with_cleanup_deadline squeue \
                -h -M gpsc5 -r -u "$controller_user" -o '%A')"; then
                echo "Could not query gpsc5 after canceling the $phase_name coordinator" >&2
                (( settle_deadline == 0 )) || return 1
                sleep 2
                continue
            fi
            grep -Fqx "$coordinator" <<< "$live_jobs" || break
            sleep_with_cleanup_deadline 2 || return 1
        done
        if grep -Fqx "$coordinator" <<< "$live_jobs"; then
            echo "$phase_name coordinator did not settle after cancellation" >&2
            return 1
        fi
    fi

    for _ in $(seq 1 30); do
        (( settle_deadline == 0 || $(date +%s) < settle_deadline )) || break
        remaining=0
        query_failed=0
        while IFS=$'\t' read -r stage cluster job
        do
            [[ "$job" =~ ^[0-9]+$ ]] || continue
            if ! live_jobs="$(run_with_cleanup_deadline squeue \
                -h -M "$cluster" -r -u "$controller_user" -o '%A')"; then
                echo "Could not query $cluster while canceling $phase_name" >&2
                query_failed=1
                continue
            fi
            if grep -Fqx "$job" <<< "$live_jobs"; then
                remaining=1
                run_with_cleanup_deadline scancel \
                    -M "$cluster" "$job" || query_failed=1
            fi
        done < "$job_file"
        (( remaining == 0 && query_failed == 0 )) && return 0
        sleep_with_cleanup_deadline 2 || return 1
    done
    echo "Some canceled $phase_name allocations did not settle within 60 seconds" >&2
    return 1
}
recover_initial_coordinator() {
    local experiment_root="$1" reservation_file job_file record job_name reservation_status job_id
    local live_ids="" consecutive_empty=0
    reservation_file="$experiment_root/initial_submission_reservations.tsv"
    job_file="$experiment_root/job_ids.tsv"
    [[ -f "$reservation_file" && -f "$job_file" ]] || return 0
    record="$(awk -F '\t' '
        NR > 1 && $1 == "coordinator" {name=$3; status=$4; job=$5}
        END {if (name) print name "\t" status "\t" job}
    ' "$reservation_file")"
    IFS=$'\t' read -r job_name reservation_status job_id <<< "$record"
    [[ -n "$job_name" ]] || return 0
    if [[ "$reservation_status" == "accepted" && "$job_id" =~ ^[0-9]+$ ]]; then
        live_ids="$job_id"
    else
        while (( consecutive_empty < 5 )); do
            if ! live_ids="$(run_with_cleanup_deadline squeue -h -M gpsc5 -r \
                -u "$controller_user" -n "$job_name" -o '%A')"; then
                consecutive_empty=0
                sleep_with_cleanup_deadline 2 || return 1
                continue
            fi
            [[ -n "$live_ids" ]] && break
            consecutive_empty=$((consecutive_empty + 1))
            (( consecutive_empty == 5 )) || sleep_with_cleanup_deadline 2 || return 1
        done
    fi
    job_id="$(printf '%s\n' "$live_ids" | awk 'NF {print $1; exit}')"
    if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
        (( consecutive_empty == 5 )) && return 0
        return 1
    fi
    if ! awk -F '\t' -v id="$job_id" '$1 == "coordinator" && $3 == id {found=1} END {exit !found}' "$job_file"; then
        chmod 0600 "$job_file"
        printf 'coordinator\tgpsc5\t%s\n' "$job_id" >> "$job_file"
        chmod 0400 "$job_file"
    fi
}

cancel_known_phase_jobs() {
    local job_file="$1" coordinator live_jobs cluster status=0
    local cooperative_deadline fence_deadline coordinator_stopped=0
    local -a job_ids=()
    [[ -f "$job_file" ]] || return 1
    # Fence the coordinator first so it cannot submit retries while the
    # controller is canceling the phase's recorded worker allocations.
    coordinator="$(awk -F '\t' \
        '$1 == "coordinator" && $3 ~ /^[0-9]+$/ {job=$3} END {print job}' \
        "$job_file")"
    if [[ "$coordinator" =~ ^[0-9]+$ ]]; then
        # Let an in-flight coordinator submission return and be recorded before
        # forcing termination. Keep the final 20 seconds for worker cleanup.
        cooperative_deadline=$(($(date +%s) + 35))
        while (( $(date +%s) < cooperative_deadline )); do
            if ! live_jobs="$(run_with_cleanup_deadline squeue -h -M gpsc5 -r \
                -u "$controller_user" -o '%A')"; then
                status=1
                sleep_with_cleanup_deadline 1 || break
                continue
            fi
            if ! grep -Fqx "$coordinator" <<< "$live_jobs"; then
                coordinator_stopped=1
                break
            fi
            sleep_with_cleanup_deadline 1 || { status=1; break; }
        done
        if (( coordinator_stopped == 0 )); then
            run_with_cleanup_deadline scancel -M gpsc5 "$coordinator" || status=1
            fence_deadline=$((SIGNAL_CLEANUP_DEADLINE - 20))
            while (( $(date +%s) < fence_deadline )); do
                if ! live_jobs="$(run_with_cleanup_deadline squeue -h -M gpsc5 -r \
                    -u "$controller_user" -o '%A')"; then
                    status=1
                    sleep_with_cleanup_deadline 1 || break
                    continue
                fi
                if ! grep -Fqx "$coordinator" <<< "$live_jobs"; then
                    coordinator_stopped=1
                    break
                fi
                sleep_with_cleanup_deadline 1 || break
            done
        fi
        if (( coordinator_stopped == 0 )); then
            echo "Coordinator $coordinator did not stop before phase cancellation" >&2
            return 1
        fi
    fi
    # The coordinator is fenced. Reread the stable manifest and cancel all
    # exact allocations with one scheduler request per cluster.
    for cluster in gpsc5 gpsc6 gpsc7 gpsc8; do
        mapfile -t job_ids < <(awk -F '\t' -v target="$cluster" \
            '$2 == target && $1 != "coordinator" && $3 ~ /^[0-9]+$/ {print $3}' "$job_file")
        (( ${#job_ids[@]} > 0 )) || continue
        run_with_cleanup_deadline scancel -M "$cluster" "${job_ids[@]}" || status=1
    done
    return "$status"
}

cancel_reserved_jobs() {
    local reservation_file="$1" stage cluster job_name reservation_status job_id
    local live_ids status=0
    [[ -f "$reservation_file" ]] || return 0
    while IFS=$'\t' read -r stage cluster job_name reservation_status job_id
    do
        [[ -n "$job_name" ]] || continue
        if [[ "$reservation_status" == "accepted" && "$job_id" =~ ^[0-9]+$ ]]; then
            run_with_cleanup_deadline scancel -M "$cluster" "$job_id" || status=1
            continue
        fi
        [[ "$reservation_status" == "submitting" || "$reservation_status" == "failed" || \
            "$reservation_status" == "accepted" ]] || continue
        live_ids=""
        for _ in $(seq 1 5); do
            if ! live_ids="$(run_with_cleanup_deadline squeue -h -M "$cluster" -r \
                -u "$controller_user" -n "$job_name" -o '%A')"; then
                status=1
                continue
            fi
            [[ -n "$live_ids" ]] && break
            sleep_with_cleanup_deadline 2 || break
        done
        while IFS= read -r job_id
        do
            [[ "$job_id" =~ ^[0-9]+$ ]] || continue
            run_with_cleanup_deadline scancel -M "$cluster" "$job_id" || status=1
        done <<< "$live_ids"
    done < <(awk -F '\t' '
        NR > 1 {latest[$3]=$4; stage[$3]=$1; cluster[$3]=$2; job[$3]=$5}
        END {for (name in latest) print stage[name] "\t" cluster[name] "\t" name "\t" latest[name] "\t" job[name]}
    ' "$reservation_file")
    return "$status"
}

cancel_signal_phase() {
    local experiment_root="$1" status=0
    if ! recover_initial_coordinator "$experiment_root"; then
        echo "Could not establish the initial coordinator fence" >&2
        return 1
    fi
    cancel_known_phase_jobs "$experiment_root/job_ids.tsv" || status=1
    cancel_reserved_jobs "$experiment_root/coordinator_submission_reservations.tsv" || status=1
    cancel_reserved_jobs "$experiment_root/initial_submission_reservations.tsv" || status=1
    return "$status"
}
abort_phase() {
    local experiment_root="$1" phase_name="$2" reason="$3"
    local settle_deadline="${4:-0}" coordinator status recovery_status=0
    run_with_cleanup_deadline touch "$SERVICE_SESSION_ROOT/abort" || return 1
    if (( settle_deadline != 0 )); then
        echo "$phase_name aborted: $reason" >&2
        if cancel_signal_phase "$experiment_root"; then
            PHASE_ABORT_HANDLED=1
            return 0
        fi
        return 1
    else
        recover_initial_submissions "$experiment_root" "$settle_deadline" || \
            recovery_status=1
    fi
    coordinator="$(run_with_cleanup_deadline awk -F '\t' \
        '$1 == "coordinator" {job=$3} END {print job}' \
        "$experiment_root/job_ids.tsv" 2>/dev/null || true)"
    echo "$phase_name aborted: $reason" >&2
    if [[ "$coordinator" =~ ^[0-9]+$ ]]; then
        if cancel_phase_jobs \
            "$experiment_root/job_ids.tsv" "$phase_name" "$coordinator" \
            "$settle_deadline"; then
            status=0
        else
            status=$?
        fi
    else
        if cancel_phase_jobs "$experiment_root/job_ids.tsv" "$phase_name" "0" \
            "$settle_deadline"; then
            status=0
        else
            status=$?
        fi
    fi
    (( status == 0 && recovery_status == 0 )) && PHASE_ABORT_HANDLED=1
    (( recovery_status == 0 )) || status=1
    return "$status"
}
scale_sha="$(manifest_sha "$SCALE_PDF_LIST")"
timeout --signal=KILL "${ACTIVE_COMMAND_TIMEOUT_SECONDS}s" \
    python3 "$session_tool" init --root "$SERVICE_SESSION_ROOT" \
    --chandra-model-id "$CHANDRA_MODEL_ID" \
    --granite-model-id "$GRANITE_MODEL_ID" \
    --project-commit "$project_commit" \
    --service-count "$VISION_GPU_COUNT"
timeout --signal=KILL "${ACTIVE_COMMAND_TIMEOUT_SECONDS}s" \
    python3 - "$SERVICE_SESSION_ROOT/manifests.json" \
    "$SCALE_PDF_LIST" "$scale_sha" <<'PY'
import json, os, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    os.environ["EXPERIMENT_PHASE"]: {
        "path": sys.argv[2],
        "sha256": sys.argv[3],
        "expected": (
            None if os.environ["EXPECTED_DOCUMENTS"] == "auto"
            else int(os.environ["EXPECTED_DOCUMENTS"])
        ),
    },
}, indent=2) + "\n", encoding="utf-8")
PY

service_tag="$(printf '%s' "$RUN_FAMILY" | sha256sum | cut -c1-12)"
printf 'stage\tcluster\tjob_name\tstatus\tjob_id\n' > "$SERVICE_RESERVATIONS"

submit_service_slot() {
    local slot="$1" service_model_kind service_export service_job_name job
    local chandra_service_count=$(((VISION_GPU_COUNT + 1) / 2))
    if (( slot < chandra_service_count )); then
        service_model_kind="chandra"
    else
        service_model_kind="granite"
    fi
    service_model_kind="$(python3 - "$SERVICE_SESSION_ROOT" "$slot" \
        "$service_model_kind" <<'PY'
import json, re, sys
from pathlib import Path
root, slot, fallback = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
pattern = re.compile(rf"slot-{slot}-generation-(\d{{4}})\.json")
records = [(int(match.group(1)), path) for path in (root / "accepted").glob(
    f"slot-{slot}-generation-*.json") if (match := pattern.fullmatch(path.name))]
print(json.loads(max(records)[1].read_text())["model_kind"] if records else fallback)
PY
    )"
    service_export="PROJECT_ROOT=$PROJECT_ROOT,SERVICE_SESSION_ROOT=$SERVICE_SESSION_ROOT,SERVICE_SLOT=$slot,SERVICE_MODEL_KIND=$service_model_kind,PROJECT_COMMIT=$project_commit,CHANDRA_MODEL_ID=$CHANDRA_MODEL_ID,GRANITE_MODEL_ID=$GRANITE_MODEL_ID,CHANDRA_CLIENT_CONCURRENCY=$CHANDRA_CLIENT_CONCURRENCY,GRANITE_CLIENT_CONCURRENCY=$GRANITE_CLIENT_CONCURRENCY,VISION_GPU_MEMORY_UTILIZATION=$VISION_GPU_MEMORY_UTILIZATION,VISION_MAX_NUM_SEQS=$VISION_MAX_NUM_SEQS,CHANDRA_MAX_SOURCE_PIXELS=$CHANDRA_MAX_SOURCE_PIXELS,CHANDRA_MAX_INPUT_PIXELS=$CHANDRA_MAX_INPUT_PIXELS,CHANDRA_MAX_INPUT_EDGE=$CHANDRA_MAX_INPUT_EDGE,HOME=$HOME,PATH=$PATH"
    service_job_name="p2-${service_tag}-${service_model_kind}-${slot}"
    printf 'vision_service\tgpsc7\t%s\tsubmitting\t-\n' \
        "$service_job_name" >> "$SERVICE_RESERVATIONS"
    job="$(timeout --signal=KILL "${ACTIVE_COMMAND_TIMEOUT_SECONDS}s" \
        sbatch --parsable --clusters=gpsc7 --job-name="$service_job_name" \
        --export="$service_export" \
        "$PROJECT_ROOT/slurm/scale-experiment/run_chandra_service.sh")"
    job="${job%%;*}"
    if [[ ! "$job" =~ ^[0-9]+$ ]]; then
        printf 'vision_service\tgpsc7\t%s\tfailed\t-\n' \
            "$service_job_name" >> "$SERVICE_RESERVATIONS"
        echo "Unexpected vision service job ID: $job" >&2
        return 1
    fi
    printf 'vision_service\tgpsc7\t%s\taccepted\t%s\n' \
        "$service_job_name" "$job" >> "$SERVICE_RESERVATIONS"
    SUBMITTED_SERVICE_JOB="$job"
}

submit_service_jobs() {
    local slot
    : > "$SERVICE_SESSION_ROOT/service_jobs.tsv"
    for ((slot = 0; slot < VISION_GPU_COUNT; slot += 1))
    do
        submit_service_slot "$slot" || return 1
        printf '%s\t%s\n' "$slot" "$SUBMITTED_SERVICE_JOB" \
            >> "$SERVICE_SESSION_ROOT/service_jobs.tsv"
    done
}

replace_service_slot() {
    local slot="$1" old_job="$2" state="$3" updated
    if (( SERVICE_REPLACEMENTS >= VISION_SERVICE_MAX_REPLACEMENTS )); then
        echo "Vision service replacement limit ($VISION_SERVICE_MAX_REPLACEMENTS) reached" >&2
        return 1
    fi
    # Callers read service_jobs.tsv on stdin, so keep sbatch and python off it.
    submit_service_slot "$slot" < /dev/null || return 1
    SERVICE_REPLACEMENTS=$((SERVICE_REPLACEMENTS + 1))
    updated="$SERVICE_SESSION_ROOT/service_jobs.tsv.tmp.$$"
    awk -F '\t' -v OFS='\t' -v slot="$slot" -v job="$SUBMITTED_SERVICE_JOB" \
        '$1 == slot {$2 = job} {print}' \
        "$SERVICE_SESSION_ROOT/service_jobs.tsv" > "$updated"
    mv -- "$updated" "$SERVICE_SESSION_ROOT/service_jobs.tsv"
    printf '%s\treplaced\tslot-%s\t%s-%s-to-%s\n' "$(date +%s)" "$slot" \
        "$old_job" "$state" "$SUBMITTED_SERVICE_JOB" \
        >> "$SERVICE_SESSION_ROOT/gpu-lifecycle.tsv"
    echo "Replaced vision service slot $slot job $old_job ($state) with job $SUBMITTED_SERVICE_JOB ($SERVICE_REPLACEMENTS of $VISION_SERVICE_MAX_REPLACEMENTS replacements used)" >&2
}

stop_service_jobs() {
    local job live_jobs deadline still_running
    local -a service_job_ids=()
    mapfile -t service_job_ids < <(awk -F '\t' '$2 ~ /^[0-9]+$/ {print $2}' \
        "$SERVICE_SESSION_ROOT/service_jobs.tsv")
    (( ${#service_job_ids[@]} > 0 )) || return 0
    timeout --signal=KILL "${ACTIVE_COMMAND_TIMEOUT_SECONDS}s" \
        scancel -M gpsc7 "${service_job_ids[@]}"
    deadline=$(($(date +%s) + 120))
    while (( $(date +%s) < deadline )); do
        live_jobs="$(scheduler_query squeue -h -M gpsc7 -r -u \
            "$controller_user" -o '%A')" || return 1
        still_running=0
        for job in "${service_job_ids[@]}"; do
            grep -Fqx "$job" <<< "$live_jobs" && still_running=1
        done
        if (( still_running == 0 )); then
            return 0
        fi
        sleep 2
    done
    echo "Vision services did not settle after idle release" >&2
    return 1
}

submit_service_jobs

wait_for_services

submit_phase() {
    local phase="$1" list="$2" pdf_root="$3" size="$4" generation="$5"
    local prefix="${RUN_FAMILY}_${phase}"
    local experiment_root="$PROJECT2_STATE_ROOT/$prefix" coordinator="" live_jobs state
    local binding_phase="scale"
    local routing_mode="${CHANDRA_ROUTING_MODE:-enabled}"
    local services_active=1 idle_since=0 binding_generation="$generation"
    local bound_service_count=0 unbound_service_count=0
    local queue_values production_complete pending_tasks active_claims
    validate_service_jobs "$VISION_STARTUP_MIN_GPUS" || { echo "The minimum vision service set must be running before phase submission" >&2; return 1; }
    ACTIVE_EXPERIMENT_ROOT="$experiment_root"
    ACTIVE_PHASE="$phase"
    PHASE_ABORT_HANDLED=0
    if [[ -n "${RECOVERY_PLAN:-}" ]]; then
        [[ "$experiment_root" == "${RECOVERY_EXPERIMENT_ROOT:-}" ]] || {
            echo "Recovery experiment root differs from controller identity" >&2
            return 1
        }
        if ! coordinator="$(bash "$recovery_submitter")"; then
            abort_phase "$experiment_root" "$phase" \
                "recovery coordinator submission failed" || return 2
            return 1
        fi
    else
        env \
            PROJECT_ROOT="$PROJECT_ROOT" SOURCE_PDF_LIST="$list" PDF_ROOT="$pdf_root" RUN_PREFIX="$prefix" \
            RUN_GROUP="$prefix" EXPERIMENT_PHASE="$phase" V100_WORKERS=0 A100_WORKERS=0 \
            EXTERNAL_CHANDRA_SERVICES=1 SERVICE_SESSION_ROOT="$SERVICE_SESSION_ROOT" \
            CHANDRA_ROUTING_MODE="$routing_mode" CHANDRA_FAILURE_FALLBACK=enabled \
            CHANDRA_CLIENT_CONCURRENCY="$CHANDRA_CLIENT_CONCURRENCY" \
            GRANITE_CLIENT_CONCURRENCY="$GRANITE_CLIENT_CONCURRENCY" \
            VISION_GPU_MEMORY_UTILIZATION="$VISION_GPU_MEMORY_UTILIZATION" \
            VISION_MAX_NUM_SEQS="$VISION_MAX_NUM_SEQS" \
            VISION_GPU_COUNT="$VISION_GPU_COUNT" \
            VISION_STARTUP_MIN_GPUS="$VISION_STARTUP_MIN_GPUS" \
            REBALANCING_MODE="$REBALANCING_MODE" \
            REBALANCE_POLL_SECONDS="$REBALANCE_POLL_SECONDS" \
            REBALANCE_PERSISTENCE_SAMPLES="$REBALANCE_PERSISTENCE_SAMPLES" \
            REBALANCE_MIN_DWELL_SECONDS="$REBALANCE_MIN_DWELL_SECONDS" \
            REBALANCE_BENEFIT_MULTIPLIER="$REBALANCE_BENEFIT_MULTIPLIER" \
            REBALANCE_SWITCH_COST_SECONDS="$REBALANCE_SWITCH_COST_SECONDS" \
            REBALANCE_MAX_SWITCH_FAILURES="$REBALANCE_MAX_SWITCH_FAILURES" \
            GPU_IDLE_RELEASE_SECONDS="$GPU_IDLE_RELEASE_SECONDS" \
            CHANDRA_MAX_SOURCE_PIXELS="$CHANDRA_MAX_SOURCE_PIXELS" \
            CHANDRA_MAX_INPUT_PIXELS="$CHANDRA_MAX_INPUT_PIXELS" \
            CHANDRA_MAX_INPUT_EDGE="$CHANDRA_MAX_INPUT_EDGE" \
            CPU_MAX_ATTEMPTS=8 CPU_MEMORY_TIERS=7G,14G,28G,56G \
            CPU_WALLTIME_TIERS=01:00:00,02:00:00,04:00:00,08:00:00 \
            setsid bash "$submitter" &
        ACTIVE_SUBMITTER_PID=$!
        if ! wait "$ACTIVE_SUBMITTER_PID"; then
            ACTIVE_SUBMITTER_PID=""
            if [[ -f "$experiment_root/job_ids.tsv" ]]; then
                abort_phase "$experiment_root" "$phase" \
                    "phase submission failed after accepting jobs" || return 2
            fi
            return 1
        fi
        ACTIVE_SUBMITTER_PID=""
    fi
    if [[ "$size" == "auto" ]]; then
        size="$(python3 - "$experiment_root/resource_configuration.json" <<'PY'
import json, sys
print(int(json.load(open(sys.argv[1], encoding="utf-8"))["unique_recoverable_documents"]))
PY
        )"
    fi
    if ! validate_service_jobs "$VISION_STARTUP_MIN_GPUS"; then
        abort_phase "$experiment_root" "$phase" \
            "a vision service stopped before phase binding" || return 2
        return 1
    fi
    if ! timeout --signal=KILL "${ACTIVE_COMMAND_TIMEOUT_SECONDS}s" \
        python3 "$session_tool" bind --root "$SERVICE_SESSION_ROOT" \
        --generation "$generation" --phase "$binding_phase" \
        --experiment-root "$experiment_root" --queue-root "$experiment_root/gpu-queue" \
        --producer-count "$size" --project-commit "$project_commit" \
        --configuration "$experiment_root/resource_configuration.json" \
        --minimum-services "$VISION_STARTUP_MIN_GPUS"; then
        abort_phase "$experiment_root" "$phase" \
            "service queue binding failed" || return 2
        return 1
    fi
    bound_service_count="$(python3 "$session_tool" live-count \
        --root "$SERVICE_SESSION_ROOT")"
    if [[ -z "$coordinator" ]]; then
        coordinator="$(awk -F '\t' '$1 == "coordinator" {job=$3} END {print job}' \
            "$experiment_root/job_ids.tsv")"
    fi
    last_rebalance_epoch=0
    while true; do
        if ! live_jobs="$(scheduler_query squeue \
            -h -M gpsc5 -r -u "$controller_user" -o '%A')"; then
            abort_phase "$experiment_root" "$phase" \
                "coordinator status query failed" || return 2
            return 1
        fi
        grep -Fqx "$coordinator" <<< "$live_jobs" || break
        if (( services_active == 1 )); then
            if service_failure; then
                abort_phase "$experiment_root" "$phase" \
                    "a vision service terminated" || return 2
                return 1
            else
                service_status=$?
                if (( service_status == 2 )); then
                    abort_phase "$experiment_root" "$phase" \
                        "Vision service accounting query failed" || return 2
                    return 1
                fi
            fi
        fi
        now_epoch="$(date +%s)"
        queue_values="$(python3 "$queue_tool" status \
            --queue-root "$experiment_root/gpu-queue" | python3 -c \
            'import json,sys; v=json.load(sys.stdin); print(int(bool(v["production_complete"])), v["pending_tasks"], v["active_claims"])')" || {
                abort_phase "$experiment_root" "$phase" \
                    "GPU queue status query failed" || return 2
                return 1
            }
        read -r production_complete pending_tasks active_claims <<< "$queue_values"
        if (( services_active == 1 )); then
            # Late joiners and replacements both appear as healthy services the binding does not name.
            unbound_service_count="$(python3 "$session_tool" unbound-count \
                --root "$SERVICE_SESSION_ROOT" 2>/dev/null || printf '0')"
            if (( unbound_service_count > 0 )); then
                binding_generation=$((binding_generation + 1))
                if timeout --signal=KILL "${ACTIVE_COMMAND_TIMEOUT_SECONDS}s" \
                    python3 "$session_tool" bind --root "$SERVICE_SESSION_ROOT" \
                    --generation "$binding_generation" --phase "$binding_phase" \
                    --experiment-root "$experiment_root" \
                    --queue-root "$experiment_root/gpu-queue" \
                    --producer-count "$size" --project-commit "$project_commit" \
                    --configuration "$experiment_root/resource_configuration.json" \
                    --minimum-services "$VISION_STARTUP_MIN_GPUS"; then
                    bound_service_count="$(python3 "$session_tool" live-count \
                        --root "$SERVICE_SESSION_ROOT" 2>/dev/null || printf '0')"
                    printf '%s\texpanded\tbinding-%s\t%s-services\n' \
                        "$now_epoch" "$binding_generation" "$bound_service_count" \
                        >> "$SERVICE_SESSION_ROOT/gpu-lifecycle.tsv"
                else
                    echo "Late vision services could not join the active binding" >&2
                fi
            fi
        fi
        if (( services_active == 1 && production_complete == 0 && \
              pending_tasks == 0 && active_claims == 0 && \
              GPU_IDLE_RELEASE_SECONDS > 0 )); then
            (( idle_since > 0 )) || idle_since="$now_epoch"
            if (( now_epoch - idle_since >= GPU_IDLE_RELEASE_SECONDS )); then
                stop_service_jobs || {
                    abort_phase "$experiment_root" "$phase" \
                        "idle vision services could not be released" || return 2
                    return 1
                }
                services_active=0
                printf '%s\treleased\n' "$now_epoch" \
                    >> "$SERVICE_SESSION_ROOT/gpu-lifecycle.tsv"
            fi
        elif (( services_active == 1 )); then
            idle_since=0
        fi
        if (( services_active == 0 && pending_tasks > 0 )); then
            submit_service_jobs && wait_for_services || {
                abort_phase "$experiment_root" "$phase" \
                    "vision services could not resume after idle release" || return 2
                return 1
            }
            binding_generation=$((binding_generation + 1))
            timeout --signal=KILL "${ACTIVE_COMMAND_TIMEOUT_SECONDS}s" \
                python3 "$session_tool" bind --root "$SERVICE_SESSION_ROOT" \
                --generation "$binding_generation" --phase "$binding_phase" \
                --experiment-root "$experiment_root" \
                --queue-root "$experiment_root/gpu-queue" \
                --producer-count "$size" --project-commit "$project_commit" \
                --configuration "$experiment_root/resource_configuration.json" \
                --minimum-services "$VISION_STARTUP_MIN_GPUS" || {
                    abort_phase "$experiment_root" "$phase" \
                        "resumed service queue binding failed" || return 2
                    return 1
                }
            services_active=1
            idle_since=0
            printf '%s\tresumed\tbinding-%s\n' "$(date +%s)" \
                "$binding_generation" >> "$SERVICE_SESSION_ROOT/gpu-lifecycle.tsv"
        fi
        if (( services_active == 1 )) && \
           [[ "$REBALANCING_MODE" == "enabled" && \
              $((now_epoch - last_rebalance_epoch)) -ge "$REBALANCE_POLL_SECONDS" ]]; then
            if ! python3 "$rebalancer" \
                --queue-root "$experiment_root/gpu-queue" \
                --session-root "$SERVICE_SESSION_ROOT" \
                --persistence-samples "$REBALANCE_PERSISTENCE_SAMPLES" \
                --minimum-dwell-seconds "$REBALANCE_MIN_DWELL_SECONDS" \
                --benefit-multiplier "$REBALANCE_BENEFIT_MULTIPLIER" \
                --switch-cost-seconds "$REBALANCE_SWITCH_COST_SECONDS" \
                --maximum-switch-failures "$REBALANCE_MAX_SWITCH_FAILURES"; then
                echo "Dynamic GPU rebalance observation failed" >&2
            fi
            last_rebalance_epoch="$now_epoch"
        fi
        sleep 30
    done
    if ! state="$(scheduler_query sacct \
        -M gpsc5 -X -j "$coordinator" -n -P -o State |
        awk -F '|' 'NF {print $1; exit}')"; then
        abort_phase "$experiment_root" "$phase" \
            "coordinator accounting query failed" || return 2
        return 1
    fi
    if [[ "$state" != COMPLETED* ]]; then
        abort_phase "$experiment_root" "$phase" \
            "coordinator failed with state $state" || return 2
        return 1
    fi
    if [[ "$phase" == "canary" ]]; then
        if ! python3 \
            "$PROJECT_ROOT/scripts/text-extraction/document-routing/final/scale_readiness_gate.py" \
            canary --experiment-root "$experiment_root" \
            --output "$experiment_root/canary_readiness.json"; then
            echo "Canary readiness gate failed; larger runs are not authorized." >&2
            ACTIVE_EXPERIMENT_ROOT=""
            ACTIVE_PHASE=""
            return 1
        fi
    fi
    ACTIVE_EXPERIMENT_ROOT=""
    ACTIVE_PHASE=""
}

submit_phase "$EXPERIMENT_PHASE" "$SCALE_PDF_LIST" "$SCALE_PDF_ROOT" \
    "$EXPECTED_DOCUMENTS" 1
