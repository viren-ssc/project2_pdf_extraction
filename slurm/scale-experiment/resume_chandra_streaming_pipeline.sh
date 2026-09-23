#!/usr/bin/env bash

set -euo pipefail
umask 0077

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/canai_projects/project2_pdf_extraction}"
action="${1:-}"
plan_tool="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/resume_streaming_experiment.py"

require_setting() {
    local name="$1"
    [[ -n "${!name:-}" ]] || { echo "$name was not supplied" >&2; exit 2; }
}

check_no_live_experiment_jobs() {
    local experiment_root="$1" stage cluster job_id live
    local -A queried=()
    local -A live_jobs=()
    while IFS=$'\t' read -r stage cluster job_id
    do
        [[ "$job_id" =~ ^[0-9]+$ ]] || continue
        if [[ -z "${queried[$cluster]:-}" ]]; then
            if ! live_jobs[$cluster]="$(squeue -h -M "$cluster" -r \
                -u "$(id -un)" -o '%A')"; then
                echo "Could not query active jobs on $cluster" >&2
                return 1
            fi
            queried[$cluster]=1
        fi
        live="${live_jobs[$cluster]}"
        if grep -Fqx "$job_id" <<< "$live"; then
            echo "Experiment job is still active: $stage $cluster $job_id" >&2
            return 1
        fi
    done < "$experiment_root/job_ids.tsv"

    if [[ -f "$experiment_root/coordinator-lease/heartbeat_epoch" ]]; then
        heartbeat="$(<"$experiment_root/coordinator-lease/heartbeat_epoch")"
        if [[ "$heartbeat" =~ ^[0-9]+$ ]] && \
           (( $(date +%s) - heartbeat <= 300 )); then
            echo "The experiment has a current coordinator lease" >&2
            return 1
        fi
    fi
}

case "$action" in
    plan)
        for name in EXPERIMENT_ROOT OUTPUT_ROOT RUN_FAMILY \
            RECOVERY_SERVICE_SESSION_ROOT EXPECTED_PROJECT_COMMIT RECOVERY_ID \
            RECOVERY_PLAN
        do
            require_setting "$name"
        done
        check_no_live_experiment_jobs "$EXPERIMENT_ROOT"
        python3 "$plan_tool" plan \
            --project-root "$PROJECT_ROOT" \
            --experiment-root "$EXPERIMENT_ROOT" \
            --output-root "$OUTPUT_ROOT" \
            --run-family "$RUN_FAMILY" \
            --service-session-root "$RECOVERY_SERVICE_SESSION_ROOT" \
            --expected-project-commit "$EXPECTED_PROJECT_COMMIT" \
            --recovery-id "$RECOVERY_ID" \
            --output "$RECOVERY_PLAN" > /dev/null
        echo "Recovery plan: $RECOVERY_PLAN"
        ;;
    submit)
        require_setting RECOVERY_PLAN
        python3 "$plan_tool" verify --plan "$RECOVERY_PLAN" > /dev/null
        mapfile -t values < <(
            python3 "$plan_tool" controller-values --plan "$RECOVERY_PLAN"
        )
        (( ${#values[@]} == 35 )) || {
            echo "Recovery plan returned incomplete controller settings" >&2
            exit 2
        }
        project_root="${values[0]}"
        experiment_root="${values[1]}"
        project_output_root="${values[2]}"
        run_family="${values[3]}"
        run_prefix="${values[4]}"
        run_group="${values[5]}"
        session_root="${values[6]}"
        expected_commit="${values[7]}"
        expected_documents="${values[8]}"
        original_records="${values[9]}"
        submitted_epoch="${values[10]}"
        check_no_live_experiment_jobs "$experiment_root"
        for value in "${values[@]}" "$RECOVERY_PLAN"
        do
            if [[ "$value" == *','* || "$value" == *$'\n'* ]]; then
                echo "SLURM export values cannot contain commas or newlines" >&2
                exit 2
            fi
        done
        mkdir -m 700 -p "$project_root/logs/scale-experiment"
        recovery_root="$(dirname -- "$RECOVERY_PLAN")"
        plan_sha256="$(sha256sum "$RECOVERY_PLAN" | awk '{print $1}')"
        reservation="$recovery_root/controller_submission.tsv"
        [[ ! -e "$reservation" ]] || {
            echo "Recovery plan has already been submitted" >&2
            exit 2
        }
        printf 'stage\tcluster\tjob_name\tstatus\tjob_id\n' > "$reservation"
        job_name="p2-recover-$(printf '%s' "$run_prefix" | sha256sum | cut -c1-12)"
        printf 'controller\tgpsc5\t%s\tsubmitting\t-\n' "$job_name" >> "$reservation"
        printf '%s  %s\n' "$plan_sha256" "$RECOVERY_PLAN" > "$recovery_root/plan.sha256"
        export_values="PROJECT_ROOT=$project_root,PROJECT2_STATE_ROOT=$(dirname -- "$experiment_root"),SCALE_PDF_LIST=$experiment_root/source_pdf_list.txt,SCALE_PDF_ROOT=/,RUN_FAMILY=$run_family,SERVICE_SESSION_ROOT=$session_root,EXPECTED_PROJECT_COMMIT=$expected_commit,CHANDRA_MODEL_ID=${values[11]},GRANITE_MODEL_ID=${values[12]},CHANDRA_ROUTING_MODE=${values[31]},CPU_CONCURRENCY=unlimited,CHANDRA_CLIENT_CONCURRENCY=${values[13]},GRANITE_CLIENT_CONCURRENCY=${values[14]},VISION_GPU_MEMORY_UTILIZATION=${values[15]},VISION_MAX_NUM_SEQS=${values[16]},VISION_GPU_COUNT=${values[33]},VISION_STARTUP_MIN_GPUS=${values[34]},REBALANCING_MODE=${values[17]},REBALANCE_POLL_SECONDS=${values[18]},REBALANCE_PERSISTENCE_SAMPLES=${values[19]},REBALANCE_MIN_DWELL_SECONDS=${values[20]},REBALANCE_BENEFIT_MULTIPLIER=${values[21]},REBALANCE_SWITCH_COST_SECONDS=${values[22]},REBALANCE_MAX_SWITCH_FAILURES=${values[23]},GPU_IDLE_RELEASE_SECONDS=${values[24]},CHANDRA_MAX_SOURCE_PIXELS=${values[25]},CHANDRA_MAX_INPUT_PIXELS=${values[26]},CHANDRA_MAX_INPUT_EDGE=${values[27]},EXPERIMENT_PHASE=${values[32]},EXPECTED_DOCUMENTS=$expected_documents,RECOVERY_PLAN=$RECOVERY_PLAN,RECOVERY_PLAN_SHA256=$plan_sha256,RECOVERY_EXPERIMENT_ROOT=$experiment_root,RECOVERY_OUTPUT_ROOT=$project_output_root,RECOVERY_RUN_PREFIX=$run_prefix,RECOVERY_RUN_GROUP=$run_group,RECOVERY_ORIGINAL_RECORDS=$original_records,RECOVERY_SUBMITTED_EPOCH=$submitted_epoch,HOME=$HOME,PATH=$PATH"
        if submission="$(sbatch --parsable --clusters=gpsc5 \
            --job-name="$job_name" --export="$export_values" \
            "$project_root/slurm/scale-experiment/run_chandra_streaming_controller.sh")"; then
            job_id="${submission%%;*}"
            [[ "$job_id" =~ ^[0-9]+$ ]] || {
                echo "Unexpected recovery controller job ID: $submission" >&2
                exit 1
            }
            printf 'controller\tgpsc5\t%s\taccepted\t%s\n' \
                "$job_name" "$job_id" >> "$reservation"
            echo "Recovery controller: $job_id on gpsc5"
            echo "Recovery service session: $session_root"
        else
            printf 'controller\tgpsc5\t%s\tfailed\t-\n' "$job_name" >> "$reservation"
            exit 1
        fi
        ;;
    *)
        echo "Usage: $0 plan|submit" >&2
        exit 2
        ;;
esac
