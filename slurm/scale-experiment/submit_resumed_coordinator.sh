#!/usr/bin/env bash

set -euo pipefail
umask 0077

for name in PROJECT_ROOT RECOVERY_PLAN RECOVERY_EXPERIMENT_ROOT \
    RECOVERY_OUTPUT_ROOT RECOVERY_RUN_PREFIX RECOVERY_RUN_GROUP \
    RECOVERY_ORIGINAL_RECORDS RECOVERY_SUBMITTED_EPOCH SERVICE_SESSION_ROOT \
    EXPECTED_PROJECT_COMMIT EXPECTED_DOCUMENTS RECOVERY_PLAN_SHA256
do
    [[ -n "${!name:-}" ]] || { echo "$name was not supplied" >&2; exit 2; }
done

plan_tool="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/resume_streaming_experiment.py"
python3 "$plan_tool" verify --plan "$RECOVERY_PLAN" \
    --allow-existing-session > /dev/null
[[ "$(sha256sum "$RECOVERY_PLAN" | awk '{print $1}')" == \
    "$RECOVERY_PLAN_SHA256" ]] || { echo "Recovery plan hash differs" >&2; exit 2; }
[[ "$(git -C "$PROJECT_ROOT" rev-parse HEAD)" == "$EXPECTED_PROJECT_COMMIT" ]] || {
    echo "Project commit changed before coordinator submission" >&2
    exit 2
}
[[ -z "$(git -C "$PROJECT_ROOT" status --porcelain --untracked-files=normal)" ]] || {
    echo "Project checkout became dirty before coordinator submission" >&2
    exit 2
}

configuration="$RECOVERY_EXPERIMENT_ROOT/resource_configuration.json"
mapfile -t settings < <(python3 - "$configuration" <<'PY'
import json, sys
value = json.load(open(sys.argv[1], encoding="utf-8"))
cpu, gpu = value["cpu"], value["gpu"]
final, coordinator = value["finalization"], value["coordinator"]
print(cpu["array_concurrency_mode"])
print(gpu["worker_idle_seconds"] if "worker_idle_seconds" in gpu else 30)
print(gpu["worker_max_tasks"] if "worker_max_tasks" in gpu else 1000)
print(gpu["worker_replacement_limit"])
print(final["array_concurrency_mode"])
print(final["batch_size"])
print(coordinator["poll_seconds"])
print(coordinator["queue_snapshot_seconds"])
print(coordinator["timeout_seconds"])
print(value["chandra_routing_mode"])
print(value["chandra_failure_fallback"])
print(cpu["page_checkpointing"]["schema_version"])
print(gpu["client_concurrency"]["chandra"])
print(gpu["client_concurrency"]["granite"])
print(gpu["granite_model_id"])
print(gpu["chandra_model_id"])
print(gpu["requested_service_count"])
print(gpu["startup_minimum_services"])
PY
)
(( ${#settings[@]} == 18 )) || { echo "Incomplete persisted settings" >&2; exit 2; }

experiment_root="$RECOVERY_EXPERIMENT_ROOT"
job_file="$experiment_root/job_ids.tsv"
submission_tag="$(printf '%s' "$RECOVERY_RUN_PREFIX" | sha256sum | cut -c1-12)"
recovery_id="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["recovery_id"])' "$RECOVERY_PLAN")"
job_name="p2-${submission_tag}-recover-${recovery_id}"
reservation="$(dirname -- "$RECOVERY_PLAN")/coordinator_job_submission.tsv"
[[ ! -e "$reservation" ]] || { echo "Recovery coordinator was already submitted" >&2; exit 2; }
printf 'stage\tcluster\tjob_name\tstatus\tjob_id\n' > "$reservation"
printf 'coordinator\tgpsc5\t%s\tsubmitting\t-\n' "$job_name" >> "$reservation"

export_values="PROJECT_ROOT=$PROJECT_ROOT,PROJECT2_OUTPUT_ROOT=$RECOVERY_OUTPUT_ROOT,RUN_GROUP=$RECOVERY_RUN_GROUP,RUN_PREFIX=$RECOVERY_RUN_PREFIX,NUM_PDFS=$EXPECTED_DOCUMENTS,ORIGINAL_RECORDS=$RECOVERY_ORIGINAL_RECORDS,EXPERIMENT_ROOT=$experiment_root,DOCUMENT_MANIFEST=$experiment_root/documents.jsonl,RUN_FOLDER_LIST=$experiment_root/run_folders.txt,INDEX_FOLDER=$experiment_root/indices,CPU_ATTEMPT_LEDGER_ROOT=$experiment_root/cpu-attempt-ledger,CPU_TIMING_FOLDER=$experiment_root/cpu-timing,CPU_CONCURRENCY=${settings[0]},GPU_QUEUE_ROOT=$experiment_root/gpu-queue,FINALIZATION_QUEUE_ROOT=$experiment_root/finalize-queue,FINAL_STATUS_FOLDER=$experiment_root/final-status,FINAL_TIMING_FOLDER=$experiment_root/final-timing,V100_WORKERS=0,A100_WORKERS=0,GPU_WORKER_IDLE_SECONDS=${settings[1]},GPU_WORKER_MAX_TASKS=${settings[2]},GPU_WORKER_REPLACEMENT_LIMIT=${settings[3]},CHANDRA_CLIENT_CONCURRENCY=${settings[12]},GRANITE_CLIENT_CONCURRENCY=${settings[13]},VISION_GPU_COUNT=${settings[16]},VISION_STARTUP_MIN_GPUS=${settings[17]},FINAL_CONCURRENCY=${settings[4]},FINALIZATION_BATCH_SIZE=${settings[5]},POLL_SECONDS=${settings[6]},QUEUE_SNAPSHOT_SECONDS=${settings[7]},TIMEOUT_SECONDS=${settings[8]},SUBMITTED_EPOCH=$RECOVERY_SUBMITTED_EPOCH,JOB_FILE=$job_file,CHANDRA_ROUTING_MODE=${settings[9]},CHANDRA_FAILURE_FALLBACK=${settings[10]},CHANDRA_ENDPOINT_FILE=,EXTERNAL_CHANDRA_SERVICES=1,RESERVED_ALLOCATION_ID=,RESERVED_ALLOCATION_CLUSTER=gpsc7,SERVICE_SESSION_ROOT=$SERVICE_SESSION_ROOT,PROJECT_COMMIT=$EXPECTED_PROJECT_COMMIT,PAGE_CHECKPOINT_SCHEMA_VERSION=${settings[11]},GRANITE_MODEL_ID=${settings[14]},CHANDRA_MODEL_ID=${settings[15]},HOME=$HOME,PATH=$PATH"

if submission="$(sbatch --parsable --clusters=gpsc5 --job-name="$job_name" \
    --export="$export_values" \
    "$PROJECT_ROOT/slurm/scale-experiment/run_multicluster_coordinator.sh")"; then
    job_id="${submission%%;*}"
    [[ "$job_id" =~ ^[0-9]+$ ]] || { echo "Unexpected coordinator job ID" >&2; exit 1; }
    chmod 0600 "$job_file"
    printf 'coordinator\tgpsc5\t%s\n' "$job_id" >> "$job_file"
    chmod 0400 "$job_file"
    printf 'coordinator\tgpsc5\t%s\taccepted\t%s\n' "$job_name" "$job_id" >> "$reservation"
    printf '%s\n' "$job_id"
else
    printf 'coordinator\tgpsc5\t%s\tfailed\t-\n' "$job_name" >> "$reservation"
    exit 1
fi
