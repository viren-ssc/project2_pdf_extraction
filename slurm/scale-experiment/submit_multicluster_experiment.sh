#!/usr/bin/env bash

set -euo pipefail
umask 0077

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/canai_projects/project2_pdf_extraction}"
PROJECT2_STORAGE_ROOT="${PROJECT2_STORAGE_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache}"
PROJECT2_PDF_ROOT="${PROJECT2_PDF_ROOT:-$PROJECT2_STORAGE_ROOT/project2-warc-pdfs-20k/pdfs}"
PROJECT2_OUTPUT_ROOT="${PROJECT2_OUTPUT_ROOT:-$PROJECT2_STORAGE_ROOT/project2-final-outputs}"
PROJECT2_STATE_ROOT="${PROJECT2_STATE_ROOT:-$PROJECT2_STORAGE_ROOT/project2-scale-manifests}"
PDF_ROOT="${PDF_ROOT:-$PROJECT2_PDF_ROOT}"
SOURCE_PDF_LIST="${SOURCE_PDF_LIST:?Set SOURCE_PDF_LIST to the 100-record manifest}"
RUN_PREFIX="${RUN_PREFIX:-multicluster_100_v1}"
RUN_GROUP="${RUN_GROUP:-$RUN_PREFIX}"
CPU_CONCURRENCY="${CPU_CONCURRENCY:-unlimited}"
CPU_CPUS_PER_TASK="${CPU_CPUS_PER_TASK:-1}"
CPU_MEMORY="${CPU_MEMORY:-7G}"
CPU_WALLTIME="${CPU_WALLTIME:-01:00:00}"
FINAL_CONCURRENCY="${FINAL_CONCURRENCY:-25}"
FINALIZATION_BATCH_SIZE="${FINALIZATION_BATCH_SIZE:-100}"
FINALIZATION_MAX_ATTEMPTS="${FINALIZATION_MAX_ATTEMPTS:-3}"
FINALIZATION_CLAIM_LEASE_SECONDS="${FINALIZATION_CLAIM_LEASE_SECONDS:-900}"
FINALIZATION_SUBMISSION_LEASE_SECONDS="${FINALIZATION_SUBMISSION_LEASE_SECONDS:-3600}"
V100_WORKERS="${V100_WORKERS:-2}"
A100_WORKERS="${A100_WORKERS:-4}"
GPU_TASK_MAX_ATTEMPTS="${GPU_TASK_MAX_ATTEMPTS:-3}"
GPU_WORKER_REPLACEMENT_LIMIT="${GPU_WORKER_REPLACEMENT_LIMIT:-3}"
GPU_CLAIM_LEASE_SECONDS="${GPU_CLAIM_LEASE_SECONDS:-900}"
GPU_WORKER_IDLE_SECONDS="${GPU_WORKER_IDLE_SECONDS:-30}"
GPU_WORKER_MAX_TASKS="${GPU_WORKER_MAX_TASKS:-1000}"
CHANDRA_CLIENT_CONCURRENCY="${CHANDRA_CLIENT_CONCURRENCY:-1}"
GRANITE_CLIENT_CONCURRENCY="${GRANITE_CLIENT_CONCURRENCY:-1}"
VISION_GPU_MEMORY_UTILIZATION="${VISION_GPU_MEMORY_UTILIZATION:-0.90}"
VISION_MAX_NUM_SEQS="${VISION_MAX_NUM_SEQS:-16}"
VISION_GPU_COUNT="${VISION_GPU_COUNT:-8}"
VISION_STARTUP_MIN_GPUS="${VISION_STARTUP_MIN_GPUS:-2}"
POLL_SECONDS="${POLL_SECONDS:-30}"
QUEUE_SNAPSHOT_SECONDS="${QUEUE_SNAPSHOT_SECONDS:-60}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-100800}"
CHANDRA_ROUTING_MODE="${CHANDRA_ROUTING_MODE:-enabled}"
CHANDRA_FAILURE_FALLBACK="${CHANDRA_FAILURE_FALLBACK:-enabled}"
CHANDRA_ENDPOINT_FILE="${CHANDRA_ENDPOINT_FILE:-}"
EXTERNAL_CHANDRA_SERVICES="${EXTERNAL_CHANDRA_SERVICES:-0}"
RESERVED_ALLOCATION_ID="${RESERVED_ALLOCATION_ID:-}"
RESERVED_ALLOCATION_CLUSTER="${RESERVED_ALLOCATION_CLUSTER:-gpsc7}"
SERVICE_SESSION_ROOT="${SERVICE_SESSION_ROOT:-$PROJECT2_STATE_ROOT/service-sessions/$RUN_PREFIX}"
RESERVED_INITIAL_LAYOUT="${RESERVED_INITIAL_LAYOUT:-4+4}"
REBALANCING_MODE="${REBALANCING_MODE:-enabled}"
REBALANCE_POLL_SECONDS="${REBALANCE_POLL_SECONDS:-60}"
REBALANCE_PERSISTENCE_SAMPLES="${REBALANCE_PERSISTENCE_SAMPLES:-5}"
REBALANCE_MIN_DWELL_SECONDS="${REBALANCE_MIN_DWELL_SECONDS:-1800}"
REBALANCE_BENEFIT_MULTIPLIER="${REBALANCE_BENEFIT_MULTIPLIER:-2.0}"
REBALANCE_SWITCH_COST_SECONDS="${REBALANCE_SWITCH_COST_SECONDS:-300}"
REBALANCE_MAX_SWITCH_FAILURES="${REBALANCE_MAX_SWITCH_FAILURES:-2}"
GPU_IDLE_RELEASE_SECONDS="${GPU_IDLE_RELEASE_SECONDS:-900}"
CHANDRA_MAX_SOURCE_PIXELS="${CHANDRA_MAX_SOURCE_PIXELS:-100000000}"
CHANDRA_MAX_INPUT_PIXELS="${CHANDRA_MAX_INPUT_PIXELS:-6291456}"
CHANDRA_MAX_INPUT_EDGE="${CHANDRA_MAX_INPUT_EDGE:-4096}"
GRANITE_MODEL_ID="${GRANITE_MODEL_ID:-ibm-granite/granite-vision-4.1-4b}"
CHANDRA_MODEL_ID="${CHANDRA_MODEL_ID:-datalab-to/chandra-ocr-2}"
CPU_MAX_ATTEMPTS="${CPU_MAX_ATTEMPTS:-8}"
CPU_MEMORY_TIERS="${CPU_MEMORY_TIERS:-7G,14G,28G,56G}"
CPU_WALLTIME_TIERS="${CPU_WALLTIME_TIERS:-01:00:00,02:00:00,04:00:00,08:00:00}"
CPU_RETRY_BACKOFF_SECONDS="${CPU_RETRY_BACKOFF_SECONDS:-120,600,1800}"
PAGE_CHECKPOINT_SCHEMA_VERSION="${PAGE_CHECKPOINT_SCHEMA_VERSION:-page-checkpoint-1.0}"
MAX_ARCHIVE_MEMBER_BYTES="${MAX_ARCHIVE_MEMBER_BYTES:-536870912}"
MAX_ARCHIVE_TOTAL_BYTES="${MAX_ARCHIVE_TOTAL_BYTES:-1073741824}"
MAX_ARCHIVE_MEMBERS="${MAX_ARCHIVE_MEMBERS:-1000}"
MAX_ARCHIVE_COMPRESSION_RATIO="${MAX_ARCHIVE_COMPRESSION_RATIO:-100}"
REQUESTED_SAMPLE_SIZE="${REQUESTED_SAMPLE_SIZE:-1000}"
EXPERIMENT_PHASE="${EXPERIMENT_PHASE:-optimized}"
PROJECT_COMMIT="$(git -C "$PROJECT_ROOT" rev-parse HEAD)"

if [[ "$EXPERIMENT_PHASE" != "canary" && "$EXPERIMENT_PHASE" != "baseline" && \
            "$EXPERIMENT_PHASE" != "optimized" ]]; then
        echo "EXPERIMENT_PHASE must be canary, baseline, or optimized." >&2
        exit 2
fi

if [[ -n "$RESERVED_ALLOCATION_ID" ]]; then
    echo "Reserved parent-allocation mode is historical and no longer launchable." >&2
    echo "Use submit_chandra_streaming_pipeline.sh." >&2
    exit 2
fi

if [[ -n "$(git -C "$PROJECT_ROOT" status --porcelain --untracked-files=normal)" ]]; then
    echo "Experiment submission requires a clean project checkout." >&2
    exit 2
fi

if [[ "$EXTERNAL_CHANDRA_SERVICES" == "0" && -z "$RESERVED_ALLOCATION_ID" && ( "$CHANDRA_ROUTING_MODE" == "enabled" || \
        "$CHANDRA_FAILURE_FALLBACK" == "enabled" ) && \
      ! -f "$CHANDRA_ENDPOINT_FILE" ]]; then
    echo "Enabled Chandra work requires a readable CHANDRA_ENDPOINT_FILE." >&2
    exit 2
fi

if [[ ! "$RUN_PREFIX" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
    echo "RUN_PREFIX must contain only letters, numbers, underscores, and hyphens." >&2
    exit 2
fi

for setting in CPU_CPUS_PER_TASK \
    GPU_TASK_MAX_ATTEMPTS GPU_WORKER_REPLACEMENT_LIMIT CPU_MAX_ATTEMPTS \
    GPU_CLAIM_LEASE_SECONDS GPU_WORKER_IDLE_SECONDS GPU_WORKER_MAX_TASKS \
    FINALIZATION_BATCH_SIZE FINALIZATION_MAX_ATTEMPTS \
    FINALIZATION_CLAIM_LEASE_SECONDS FINALIZATION_SUBMISSION_LEASE_SECONDS \
    POLL_SECONDS QUEUE_SNAPSHOT_SECONDS TIMEOUT_SECONDS MAX_ARCHIVE_MEMBER_BYTES \
    MAX_ARCHIVE_TOTAL_BYTES MAX_ARCHIVE_MEMBERS
do
    value="${!setting}"

    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "$setting must be a positive integer: $value" >&2
        exit 2
    fi
done

[[ "$REQUESTED_SAMPLE_SIZE" == "auto" || \
   "$REQUESTED_SAMPLE_SIZE" =~ ^[1-9][0-9]*$ ]] || {
    echo "REQUESTED_SAMPLE_SIZE must be auto or a positive integer" >&2
    exit 2
}

for setting in CPU_CONCURRENCY FINAL_CONCURRENCY
do
    value="${!setting}"
    if [[ "$value" != "unlimited" && ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "$setting must be a positive integer or unlimited: $value" >&2
        exit 2
    fi
done

array_spec() {
    local last_index="$1"
    local concurrency="$2"
    if [[ "$concurrency" == "unlimited" ]]; then
        printf '0-%s' "$last_index"
    else
        printf '0-%s%%%s' "$last_index" "$concurrency"
    fi
}

if [[ ! "$CPU_MEMORY" =~ ^[1-9][0-9]*G$ ]]; then
    echo "CPU_MEMORY must be a positive SLURM memory value such as 7G." >&2
    exit 2
fi

if [[ ! "$RUN_GROUP" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
    echo "RUN_GROUP must contain only letters, numbers, underscores, and hyphens." >&2
    exit 2
fi

IFS=',' read -r -a cpu_memory_tiers <<< "$CPU_MEMORY_TIERS"
for memory_tier in "${cpu_memory_tiers[@]}"
do
    if [[ ! "$memory_tier" =~ ^[1-9][0-9]*G$ ]]; then
        echo "Every CPU_MEMORY_TIERS value must use whole gigabytes, such as 14G." >&2
        exit 2
    fi
done

IFS=',' read -r -a cpu_walltime_tiers <<< "$CPU_WALLTIME_TIERS"
for walltime_tier in "${cpu_walltime_tiers[@]}"
do
    if [[ ! "$walltime_tier" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]]; then
        echo "Every CPU_WALLTIME_TIERS value must use HH:MM:SS." >&2
        exit 2
    fi
done

if [[ "${cpu_memory_tiers[*]}" != "7G 14G 28G 56G" || \
      "${cpu_walltime_tiers[*]}" != "01:00:00 02:00:00 04:00:00 08:00:00" ]]; then
    echo "Scale extraction requires profiles 7G/1h, 14G/2h, 28G/4h, and 56G/8h." >&2
    exit 2
fi

if [[ ! "$CPU_WALLTIME" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]]; then
    echo "CPU_WALLTIME must use HH:MM:SS." >&2
    exit 2
fi

if [[ "${CPU_MEMORY_TIERS%%,*}" != "$CPU_MEMORY" ]]; then
    echo "CPU_MEMORY must equal the first CPU_MEMORY_TIERS value." >&2
    exit 2
fi

if [[ "${CPU_WALLTIME_TIERS%%,*}" != "$CPU_WALLTIME" ]]; then
    echo "CPU_WALLTIME must equal the first CPU_WALLTIME_TIERS value." >&2
    exit 2
fi

if (( CPU_CPUS_PER_TASK != 1 )); then
    echo "CPU_CPUS_PER_TASK must remain 1 for the configured retry profiles." >&2
    exit 2
fi

if [[ ! "$MAX_ARCHIVE_COMPRESSION_RATIO" =~ ^[1-9][0-9]*([.][0-9]+)?$ ]]; then
    echo "MAX_ARCHIVE_COMPRESSION_RATIO must be positive." >&2
    exit 2
fi

if [[ "$CHANDRA_FAILURE_FALLBACK" != "disabled" && \
      "$CHANDRA_FAILURE_FALLBACK" != "enabled" ]]; then
    echo "CHANDRA_FAILURE_FALLBACK must be disabled or enabled." >&2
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

for setting in CHANDRA_CLIENT_CONCURRENCY GRANITE_CLIENT_CONCURRENCY
do
    value="${!setting}"
    [[ "$value" =~ ^([1-9]|[12][0-9]|3[0-2])$ ]] || {
        echo "$setting must be from 1 to 32: $value" >&2
        exit 2
    }
done
[[ "$VISION_GPU_MEMORY_UTILIZATION" =~ ^0[.][0-9]+$ ]] || {
    echo "VISION_GPU_MEMORY_UTILIZATION must be between 0 and 1" >&2
    exit 2
}
if ! python3 - "$VISION_GPU_MEMORY_UTILIZATION" <<'PY'
import sys
value = float(sys.argv[1])
raise SystemExit(0 if 0.5 <= value < 1.0 else 1)
PY
then
    echo "VISION_GPU_MEMORY_UTILIZATION must be at least 0.5 and below 1" >&2
    exit 2
fi
[[ "$VISION_MAX_NUM_SEQS" =~ ^([1-9]|[12][0-9]|3[0-2])$ ]] || {
    echo "VISION_MAX_NUM_SEQS must be from 1 to 32" >&2
    exit 2
}

[[ "$REBALANCING_MODE" == "disabled" || "$REBALANCING_MODE" == "enabled" ]] || {
    echo "REBALANCING_MODE must be disabled or enabled." >&2
    exit 2
}
if [[ "$REBALANCING_MODE" == "enabled" && "$EXTERNAL_CHANDRA_SERVICES" != "1" ]]; then
    echo "Dynamic rebalancing requires the eight persistent vision services." >&2
    exit 2
fi
for setting in REBALANCE_POLL_SECONDS REBALANCE_PERSISTENCE_SAMPLES \
    REBALANCE_MAX_SWITCH_FAILURES
do
    value="${!setting}"
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || {
        echo "$setting must be a positive integer: $value" >&2
        exit 2
    }
done
for setting in REBALANCE_MIN_DWELL_SECONDS REBALANCE_SWITCH_COST_SECONDS \
    GPU_IDLE_RELEASE_SECONDS
do
    value="${!setting}"
    [[ "$value" =~ ^[0-9]+$ ]] || {
        echo "$setting must be a nonnegative integer: $value" >&2
        exit 2
    }
done
for setting in CHANDRA_MAX_SOURCE_PIXELS CHANDRA_MAX_INPUT_PIXELS \
    CHANDRA_MAX_INPUT_EDGE
do
    value="${!setting}"
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || {
        echo "$setting must be a positive integer: $value" >&2
        exit 2
    }
done
[[ "$REBALANCE_BENEFIT_MULTIPLIER" =~ ^[0-9]+([.][0-9]+)?$ ]] || {
    echo "REBALANCE_BENEFIT_MULTIPLIER must be nonnegative." >&2
    exit 2
}

if [[ "$EXTERNAL_CHANDRA_SERVICES" == "0" && \
      "$GRANITE_CLIENT_CONCURRENCY" != "1" ]]; then
    echo "Granite concurrency above 1 requires split external services." >&2
    exit 2
fi

if [[ "$EXTERNAL_CHANDRA_SERVICES" == "0" && -z "$RESERVED_ALLOCATION_ID" ]] && (( V100_WORKERS + A100_WORKERS == 0 )); then
    echo "At least one V100 or A100 worker must be requested." >&2
    exit 2
fi

if (( TIMEOUT_SECONDS > 100800 )); then
    echo "TIMEOUT_SECONDS cannot exceed 100800 for the 30-hour coordinator." >&2
    exit 2
fi

EXPERIMENT_ROOT="$(realpath -m -- "$PROJECT2_STATE_ROOT/$RUN_PREFIX")"
PROJECT2_OUTPUT_ROOT="$(realpath -m -- "$PROJECT2_OUTPUT_ROOT")"
RUN_OUTPUT_ROOT="$(realpath -m -- "$PROJECT2_OUTPUT_ROOT/$RUN_GROUP")"

if [[ "$(dirname -- "$RUN_OUTPUT_ROOT")" != "$PROJECT2_OUTPUT_ROOT" || \
      "$(basename -- "$RUN_OUTPUT_ROOT")" != "$RUN_GROUP" ]]; then
    echo "RUN_GROUP must resolve to a direct child of PROJECT2_OUTPUT_ROOT." >&2
    exit 2
fi

if [[ "$RUN_OUTPUT_ROOT" == "$EXPERIMENT_ROOT" || \
      "$RUN_OUTPUT_ROOT" == "$EXPERIMENT_ROOT/"* || \
      "$EXPERIMENT_ROOT" == "$RUN_OUTPUT_ROOT/"* ]]; then
    echo "Experiment state and document outputs must use disjoint directory trees." >&2
    exit 2
fi
IMMUTABLE_SOURCE_LIST="$EXPERIMENT_ROOT/source_pdf_list.txt"
SOURCE_AUDIT="$EXPERIMENT_ROOT/source_audit.jsonl"
DOCUMENT_MANIFEST="$EXPERIMENT_ROOT/documents.jsonl"
RUN_FOLDER_LIST="$EXPERIMENT_ROOT/run_folders.txt"
INDEX_FOLDER="$EXPERIMENT_ROOT/indices"
CPU_STATUS_FOLDER="$EXPERIMENT_ROOT/cpu-status"
CPU_TIMING_FOLDER="$EXPERIMENT_ROOT/cpu-timing"
CPU_ATTEMPT_LEDGER_ROOT="$EXPERIMENT_ROOT/cpu-attempt-ledger"
GPU_QUEUE_ROOT="$EXPERIMENT_ROOT/gpu-queue"
FINALIZATION_QUEUE_ROOT="$EXPERIMENT_ROOT/finalize-queue"
FINAL_STATUS_FOLDER="$EXPERIMENT_ROOT/final-status"
FINAL_TIMING_FOLDER="$EXPERIMENT_ROOT/final-timing"
PREPARATION_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_prepare_pdf_inputs.sh"
QUEUE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/gpu_task_queue.py"
CPU_LEDGER_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/cpu_attempt_ledger.py"
FINALIZATION_QUEUE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/finalization_queue.py"
CPU_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_scale_cpu_array.sh"
COORDINATOR="$PROJECT_ROOT/slurm/scale-experiment/run_multicluster_coordinator.sh"
CLUSTERS=(gpsc5 gpsc6 gpsc7 gpsc8)

for export_value in "$PROJECT_ROOT" "$SOURCE_PDF_LIST" "$PDF_ROOT" \
    "$PROJECT2_OUTPUT_ROOT" "$RUN_GROUP" "$EXPERIMENT_ROOT" \
    "$IMMUTABLE_SOURCE_LIST" "$CHANDRA_ENDPOINT_FILE" \
    "$SERVICE_SESSION_ROOT" \
    "$GRANITE_MODEL_ID" "$CHANDRA_MODEL_ID" \
    "$HOME" "$PATH"
do
    if [[ "$export_value" == *','* || "$export_value" == *$'\n'* ]]; then
        echo "SLURM export values cannot contain commas or newlines: $export_value" >&2
        exit 2
    fi
done

mkdir -m 700 -p "$PROJECT_ROOT/logs/scale-experiment"
chmod 700 "$PROJECT_ROOT/logs/scale-experiment"
mkdir -m 700 -p "$(dirname "$EXPERIMENT_ROOT")"
mkdir -m 700 -p "$PROJECT2_OUTPUT_ROOT"

if [[ -e "$EXPERIMENT_ROOT" ]]; then
    echo "Experiment exists; choose a new RUN_PREFIX: $EXPERIMENT_ROOT" >&2
    exit 2
fi
if [[ -e "$RUN_OUTPUT_ROOT" ]]; then
    echo "Run output group exists; choose a new RUN_PREFIX or RUN_GROUP: $RUN_OUTPUT_ROOT" >&2
    exit 2
fi
if ! mkdir -m 700 "$EXPERIMENT_ROOT"; then
    echo "Could not claim experiment directory: $EXPERIMENT_ROOT" >&2
    exit 2
fi
if ! mkdir -m 700 "$RUN_OUTPUT_ROOT"; then
    rmdir -- "$EXPERIMENT_ROOT" || \
        echo "Could not remove empty experiment claim: $EXPERIMENT_ROOT" >&2
    echo "Could not claim run output group: $RUN_OUTPUT_ROOT" >&2
    exit 2
fi

mkdir -m 700 "$INDEX_FOLDER" "$CPU_STATUS_FOLDER" "$CPU_TIMING_FOLDER" \
    "$FINAL_STATUS_FOLDER" "$FINAL_TIMING_FOLDER"

cp -- "$SOURCE_PDF_LIST" "$IMMUTABLE_SOURCE_LIST"
ORIGINAL_RECORDS="$(awk 'END {print NR + 0}' "$IMMUTABLE_SOURCE_LIST")"

JOB_FILE="$EXPERIMENT_ROOT/job_ids.tsv"
SUBMISSION_RESERVATIONS="$EXPERIMENT_ROOT/initial_submission_reservations.tsv"
submission_tag="$(printf '%s' "$RUN_PREFIX" | sha256sum | cut -c1-12)"
printf 'stage\tcluster\tjob_id\n' > "$JOB_FILE"
printf 'stage\tcluster\tjob_name\tstatus\tjob_id\n' > "$SUBMISSION_RESERVATIONS"

preparation_export="PROJECT_ROOT=$PROJECT_ROOT,SOURCE_PDF_LIST=$IMMUTABLE_SOURCE_LIST,PDF_ROOT=$PDF_ROOT,EXPERIMENT_ROOT=$EXPERIMENT_ROOT,MAX_ARCHIVE_MEMBER_BYTES=$MAX_ARCHIVE_MEMBER_BYTES,MAX_ARCHIVE_TOTAL_BYTES=$MAX_ARCHIVE_TOTAL_BYTES,MAX_ARCHIVE_MEMBERS=$MAX_ARCHIVE_MEMBERS,MAX_ARCHIVE_COMPRESSION_RATIO=$MAX_ARCHIVE_COMPRESSION_RATIO,HOME=$HOME,PATH=$PATH"
preparation_job_name="p2-${submission_tag}-prepare"
printf 'input_preparation\tgpsc5\t%s\tsubmitting\t-\n' \
    "$preparation_job_name" >> "$SUBMISSION_RESERVATIONS"
if ! preparation_submission="$(sbatch --parsable --wait \
    --clusters=gpsc5 \
    --job-name="$preparation_job_name" \
    --export="$preparation_export" \
    "$PREPARATION_SCRIPT")"; then
    printf 'input_preparation\tgpsc5\t%s\tfailed\t-\n' \
        "$preparation_job_name" >> "$SUBMISSION_RESERVATIONS"
    echo "Input preparation failed; no processing jobs were submitted." >&2
    exit 1
fi
preparation_job="${preparation_submission%%;*}"
printf 'input_preparation\tgpsc5\t%s\n' "$preparation_job" >> "$JOB_FILE"
printf 'input_preparation\tgpsc5\t%s\taccepted\t%s\n' \
    "$preparation_job_name" "$preparation_job" >> "$SUBMISSION_RESERVATIONS"

if [[ ! -f "$EXPERIMENT_ROOT/input_preparation_sealed" ]]; then
    echo "Input preparation ended without sealing its manifests." >&2
    exit 1
fi

NUM_PDFS="$(awk 'NF {count += 1} END {print count + 0}' "$DOCUMENT_MANIFEST")"

if [[ "$REQUESTED_SAMPLE_SIZE" == "auto" ]]; then
    REQUESTED_SAMPLE_SIZE="$NUM_PDFS"
elif (( NUM_PDFS != REQUESTED_SAMPLE_SIZE )); then
    echo "Exact-sample gate failed: expected $REQUESTED_SAMPLE_SIZE unique recoverable PDFs, found $NUM_PDFS. No CPU jobs were submitted." >&2
    exit 2
fi
if [[ -n "$RESERVED_ALLOCATION_ID" && -e "$SERVICE_SESSION_ROOT" ]]; then
    echo "Service session exists; choose a new RUN_PREFIX: $SERVICE_SESSION_ROOT" >&2
    exit 2
fi

if [[ -n "$RESERVED_ALLOCATION_ID" ]]; then
    [[ "$RESERVED_ALLOCATION_ID" =~ ^[0-9]+$ ]] || { echo "RESERVED_ALLOCATION_ID must be numeric." >&2; exit 2; }
    if (( V100_WORKERS != 0 || A100_WORKERS != 0 )); then
        echo "Reserved mode requires V100_WORKERS=0 and A100_WORKERS=0." >&2
        exit 2
    fi
    CHANDRA_ROUTING_MODE=enabled
    [[ "$REBALANCING_MODE" == "disabled" ]] || {
        echo "Live rebalancing is not launch-approved; use REBALANCING_MODE=disabled." >&2
        exit 2
    }
    [[ "$RESERVED_INITIAL_LAYOUT" == "3+1" ]] || {
        echo "The launch-approved reserved layout is 3+1." >&2; exit 2;
    }
    [[ "$RESERVED_ALLOCATION_CLUSTER" == "gpsc7" ]] || {
        echo "Reserved A100 allocation must use gpsc7." >&2; exit 2;
    }
    allocation_line="$(squeue -h -M "$RESERVED_ALLOCATION_CLUSTER" \
        -j "$RESERVED_ALLOCATION_ID" -o '%T|%N' | awk 'NF {print; exit}')"
    [[ "$allocation_line" == RUNNING\|* && "$allocation_line" != *'|(null)' ]] || {
        echo "Reserved allocation is not RUNNING on gpsc7." >&2; exit 2;
    }
    allocation_details="$(scontrol -M "$RESERVED_ALLOCATION_CLUSTER" show job "$RESERVED_ALLOCATION_ID")"
    python3 - "$allocation_details" <<'PY'
import re, sys
details = sys.argv[1]
if "NumNodes=1" not in details:
    raise SystemExit("Reserved allocation must use exactly one node")
match = re.search(r"AllocTRES=([^\s]+)", details)
if not match:
    raise SystemExit("Reserved allocation has no AllocTRES")
tres = match.group(1)
cpu = re.search(r"(?:^|,)cpu=(\d+)", tres)
memory = re.search(r"(?:^|,)mem=(\d+)([MGT])", tres)
gpu = re.search(r"(?:^|,)gres/gpu(?::a100)?=(\d+)", tres)
if not cpu or int(cpu.group(1)) < 32:
    raise SystemExit("Reserved allocation needs at least 32 CPUs")
if not memory:
    raise SystemExit("Reserved allocation memory is unavailable")
memory_gb = int(memory.group(1)) * {"M": 1 / 1024, "G": 1, "T": 1024}[memory.group(2)]
if memory_gb < 256:
    raise SystemExit("Reserved allocation needs at least 256 GB")
if not gpu or int(gpu.group(1)) != 4:
    raise SystemExit("Reserved allocation needs exactly four A100 GPUs")
PY
fi

sample_number=0
while IFS= read -r document_json
do
    [[ -n "$document_json" ]] || continue
    sample_number=$((sample_number + 1))
    document_id="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["document_id"])' "$document_json")"
    run_name="$(printf '%s_%06d_%s' "$RUN_PREFIX" "$sample_number" "${document_id:0:16}")"
    run_folder="$RUN_OUTPUT_ROOT/$run_name"

    if [[ -e "$run_folder" ]]; then
        echo "Refusing to overwrite existing output: $run_folder" >&2
        exit 2
    fi

    printf '%s\n' "$run_folder" >> "$RUN_FOLDER_LIST"
    cluster="${CLUSTERS[$(((sample_number - 1) % ${#CLUSTERS[@]}))]}"
    IFS=$'\t' read -r memory_gb walltime_seconds < <(python3 - "$document_json" <<'PY'
import json, sys
record = json.loads(sys.argv[1])
profile = record.get("resource_recommendation", {}).get("recommended_profile", {})
print(f"{int(profile.get('memory_gb', 7))}\t{int(profile.get('walltime_seconds', 3600))}")
PY
    )
    if [[ ",$CPU_MEMORY_TIERS," != *",${memory_gb}G,"* ]] || \
       ! python3 - "$walltime_seconds" "$CPU_WALLTIME_TIERS" <<'PY'
import datetime
import sys

seconds = int(sys.argv[1])
configured = {
    sum(value * factor for value, factor in zip(
        map(int, item.split(":")), (3600, 60, 1), strict=True
    ))
    for item in sys.argv[2].split(",")
}
raise SystemExit(0 if seconds in configured else 1)
PY
    then
        echo "Prepared resource recommendation is outside configured tiers." >&2
        exit 2
    fi
    profile_key="m${memory_gb}-t${walltime_seconds}"
    printf '%s\n' "$((sample_number - 1))" >> \
        "$INDEX_FOLDER/cpu-initial-${cluster}-${profile_key}.txt"
done < "$DOCUMENT_MANIFEST"

chmod 0400 "$IMMUTABLE_SOURCE_LIST" "$SOURCE_AUDIT" "$DOCUMENT_MANIFEST" \
    "$RUN_FOLDER_LIST" "$INDEX_FOLDER"/*.txt

python3 - "$EXPERIMENT_ROOT/resource_configuration.json" <<PY
import json
from pathlib import Path

configuration = {
    "schema_version": "scale-recovery-1.0",
    "requested_sample_size": $REQUESTED_SAMPLE_SIZE,
    "original_source_records": $ORIGINAL_RECORDS,
    "unique_recoverable_documents": $NUM_PDFS,
    "requested_sample_size_met": $NUM_PDFS == $REQUESTED_SAMPLE_SIZE,
    "experiment_phase": "$EXPERIMENT_PHASE",
    "storage": {
        "pdf_root": "$PDF_ROOT",
        "output_root": "$PROJECT2_OUTPUT_ROOT",
        "run_group": "$RUN_GROUP",
        "run_output_root": "$RUN_OUTPUT_ROOT",
        "experiment_root": "$EXPERIMENT_ROOT",
    },
    "input_limits": {
        "max_member_bytes": $MAX_ARCHIVE_MEMBER_BYTES,
        "max_total_uncompressed_bytes": $MAX_ARCHIVE_TOTAL_BYTES,
        "max_members": $MAX_ARCHIVE_MEMBERS,
        "max_compression_ratio": float("$MAX_ARCHIVE_COMPRESSION_RATIO"),
    },
    "cpu": {
        "cpus_per_pdf": $CPU_CPUS_PER_TASK,
        "initial_memory": "$CPU_MEMORY",
        "initial_walltime": "$CPU_WALLTIME",
        "initial_resource_prediction": {
            "enabled": True,
            "inspection_version": "bounded-pymupdf-1.0",
            "policy_version": "inspection-thresholds-1.0",
            "maximum_sampled_pages": 32,
        },
        "memory_tiers": "$CPU_MEMORY_TIERS".split(","),
        "walltime_tiers": "$CPU_WALLTIME_TIERS".split(","),
        "retry_backoff_seconds": [int(value) for value in "$CPU_RETRY_BACKOFF_SECONDS".split(",")],
        "max_attempts": $CPU_MAX_ATTEMPTS,
        "page_checkpointing": {
            "enabled": True,
            "root": "$EXPERIMENT_ROOT/page-checkpoints",
            "schema_version": "$PAGE_CHECKPOINT_SCHEMA_VERSION",
            "resume_unit": "page",
        },
        "array_concurrency_per_cluster": None if "$CPU_CONCURRENCY" == "unlimited" else int("$CPU_CONCURRENCY"),
        "array_concurrency_mode": "$CPU_CONCURRENCY",
    },
    "gpu": {
        "v100_workers": $V100_WORKERS,
        "a100_workers": $A100_WORKERS,
        "task_max_attempts": $GPU_TASK_MAX_ATTEMPTS,
        "worker_replacement_limit": $GPU_WORKER_REPLACEMENT_LIMIT,
        "claim_lease_seconds": $GPU_CLAIM_LEASE_SECONDS,
        "worker_idle_seconds": $GPU_WORKER_IDLE_SECONDS,
        "worker_max_tasks": $GPU_WORKER_MAX_TASKS,
        "client_concurrency": {
            "chandra": $CHANDRA_CLIENT_CONCURRENCY,
            "granite": $GRANITE_CLIENT_CONCURRENCY,
        },
        "requested_service_count": int("$VISION_GPU_COUNT"),
        "startup_minimum_services": int("$VISION_STARTUP_MIN_GPUS"),
        "requested_initial_model_counts": {
            "chandra": (int("$VISION_GPU_COUNT") + 1) // 2,
            "granite": int("$VISION_GPU_COUNT") // 2,
        },
        "mode": "persistent_split_vision_services" if "$EXTERNAL_CHANDRA_SERVICES" == "1" else ("reserved" if "$RESERVED_ALLOCATION_ID" else "submitted_workers"),
        "reserved_allocation_id": "$RESERVED_ALLOCATION_ID" or None,
        "reserved_allocation_cluster": "$RESERVED_ALLOCATION_CLUSTER" if "$RESERVED_ALLOCATION_ID" else None,
        "service_session_root": "$SERVICE_SESSION_ROOT" if ("$RESERVED_ALLOCATION_ID" or "$EXTERNAL_CHANDRA_SERVICES" == "1") else None,
        "initial_layout": "$RESERVED_INITIAL_LAYOUT",
        "rebalancing_mode": "$REBALANCING_MODE",
        "rebalancing_poll_seconds": int("$REBALANCE_POLL_SECONDS"),
        "rebalancing_persistence_samples": int("$REBALANCE_PERSISTENCE_SAMPLES"),
        "rebalancing_min_dwell_seconds": int("$REBALANCE_MIN_DWELL_SECONDS"),
        "rebalancing_benefit_multiplier": float("$REBALANCE_BENEFIT_MULTIPLIER"),
        "rebalancing_switch_cost_seconds": float("$REBALANCE_SWITCH_COST_SECONDS"),
        "rebalancing_max_switch_failures": int("$REBALANCE_MAX_SWITCH_FAILURES"),
        "idle_release_seconds": int("$GPU_IDLE_RELEASE_SECONDS"),
        "chandra_max_source_pixels": int("$CHANDRA_MAX_SOURCE_PIXELS"),
        "chandra_max_input_pixels": int("$CHANDRA_MAX_INPUT_PIXELS"),
        "chandra_max_input_edge": int("$CHANDRA_MAX_INPUT_EDGE"),
        "granite_model_id": "$GRANITE_MODEL_ID",
        "chandra_model_id": "$CHANDRA_MODEL_ID",
        "service_layout": {
            f"slot_{slot}": (
                "chandra"
                if slot < (int("$VISION_GPU_COUNT") + 1) // 2
                else "granite"
            )
            for slot in range(int("$VISION_GPU_COUNT"))
        },
        "max_num_seqs": {"chandra": $VISION_MAX_NUM_SEQS, "granite": $VISION_MAX_NUM_SEQS},
        "max_model_length": {"chandra": 18000, "granite": 16384},
        "chandra_max_num_batched_tokens": 4096,
        "gpu_memory_utilization": $VISION_GPU_MEMORY_UTILIZATION,
        "chandra_multimodal_pixel_bounds": {"min": 3136, "max": 6291456},
        "port_assignment": "job_id_seeded_available_loopback_port",
    },
    "finalization": {
        "max_command_attempts": $FINALIZATION_MAX_ATTEMPTS,
        "array_concurrency": None if "$FINAL_CONCURRENCY" == "unlimited" else int("$FINAL_CONCURRENCY"),
        "array_concurrency_mode": "$FINAL_CONCURRENCY",
        "batch_size": $FINALIZATION_BATCH_SIZE,
        "claim_lease_seconds": $FINALIZATION_CLAIM_LEASE_SECONDS,
        "submission_lease_seconds": $FINALIZATION_SUBMISSION_LEASE_SECONDS,
    },
    "coordinator": {
        "poll_seconds": $POLL_SECONDS,
        "queue_snapshot_seconds": $QUEUE_SNAPSHOT_SECONDS,
        "timeout_seconds": $TIMEOUT_SECONDS,
    },
    "chandra_routing_mode": "$CHANDRA_ROUTING_MODE",
    "chandra_failure_fallback": "$CHANDRA_FAILURE_FALLBACK",
}
Path("$EXPERIMENT_ROOT/resource_configuration.json").write_text(
    json.dumps(configuration, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
PY
chmod 0400 "$EXPERIMENT_ROOT/resource_configuration.json"

python3 "$CPU_LEDGER_SCRIPT" initialize \
    --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
    --documents-jsonl "$DOCUMENT_MANIFEST" \
    --run-folder-list "$RUN_FOLDER_LIST" \
    --max-attempts "$CPU_MAX_ATTEMPTS" \
    --memory-tiers "$CPU_MEMORY_TIERS" \
    --walltime-tiers "$CPU_WALLTIME_TIERS" \
    --backoffs "$CPU_RETRY_BACKOFF_SECONDS" \
    --chandra-failure-fallback "$CHANDRA_FAILURE_FALLBACK" > /dev/null

python3 "$QUEUE_SCRIPT" initialize \
    --queue-root "$GPU_QUEUE_ROOT" \
    --experiment-root "$EXPERIMENT_ROOT" \
    --trusted-output-root "$PROJECT2_OUTPUT_ROOT" \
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

for export_value in "$PROJECT_ROOT" "$DOCUMENT_MANIFEST" \
    "$RUN_PREFIX" "$EXPERIMENT_ROOT" "$RUN_FOLDER_LIST" \
    "$CPU_TIMING_FOLDER" "$GPU_QUEUE_ROOT" "$FINALIZATION_QUEUE_ROOT" \
    "$CPU_ATTEMPT_LEDGER_ROOT" \
    "$HOME" "$PATH"
do
    if [[ "$export_value" == *','* || "$export_value" == *$'\n'* ]]; then
        echo "SLURM export values cannot contain commas or newlines." >&2
        exit 2
    fi
done

COMMON_EXPORT="PROJECT_ROOT=$PROJECT_ROOT,PROJECT2_OUTPUT_ROOT=$PROJECT2_OUTPUT_ROOT,RUN_GROUP=$RUN_GROUP,DOCUMENT_MANIFEST=$DOCUMENT_MANIFEST,RUN_PREFIX=$RUN_PREFIX,EXPERIMENT_ROOT=$EXPERIMENT_ROOT,RUN_FOLDER_LIST=$RUN_FOLDER_LIST,CPU_TIMING_FOLDER=$CPU_TIMING_FOLDER,CPU_ATTEMPT_LEDGER_ROOT=$CPU_ATTEMPT_LEDGER_ROOT,GPU_QUEUE_ROOT=$GPU_QUEUE_ROOT,CHANDRA_ROUTING_MODE=$CHANDRA_ROUTING_MODE,CHANDRA_FAILURE_FALLBACK=$CHANDRA_FAILURE_FALLBACK,DOCLING_TIMEOUT_SECONDS=600,PAGE_CHECKPOINT_SCHEMA_VERSION=$PAGE_CHECKPOINT_SCHEMA_VERSION,PROJECT_COMMIT=$PROJECT_COMMIT,HOME=$HOME,PATH=$PATH"
SUBMITTED_EPOCH="$(date +%s)"

for index_list in "$INDEX_FOLDER"/cpu-initial-*.txt
do
    [[ -f "$index_list" ]] || continue
    profile_name="$(basename "$index_list" .txt)"
    if [[ ! "$profile_name" =~ ^cpu-initial-(gpsc[5678])-m([0-9]+)-t([0-9]+)$ ]]; then
        echo "Unexpected initial CPU profile file: $index_list" >&2
        exit 2
    fi
    cluster="${BASH_REMATCH[1]}"
    memory_gb="${BASH_REMATCH[2]}"
    walltime_seconds="${BASH_REMATCH[3]}"
    walltime="$(printf '%02d:%02d:%02d' \
        "$((walltime_seconds / 3600))" \
        "$(((walltime_seconds % 3600) / 60))" \
        "$((walltime_seconds % 60))")"
    stage="cpu_initial_m${memory_gb}_t${walltime_seconds}"
    task_count="$(awk 'NF {count += 1} END {print count + 0}' "$index_list")"
    (( task_count > 0 )) || continue
    cpu_job_name="p2-${submission_tag}-cpu-${cluster}-m${memory_gb}-t${walltime_seconds}"
    python3 "$CPU_LEDGER_SCRIPT" record-initial-submission \
        --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
        --index-list "$index_list" \
        --cluster "$cluster" \
        --job-id submission-pending > /dev/null
    printf '%s\t%s\t%s\tsubmitting\t-\n' \
        "$stage" "$cluster" "$cpu_job_name" >> "$SUBMISSION_RESERVATIONS"
    if submission="$(sbatch --parsable \
        --clusters="$cluster" \
        --job-name="$cpu_job_name" \
        --output="$PROJECT_ROOT/logs/scale-experiment/pdf-scale-cpu-$cluster-%A_%a.out" \
        --error="$PROJECT_ROOT/logs/scale-experiment/pdf-scale-cpu-$cluster-%A_%a.err" \
        --array="$(array_spec "$((task_count - 1))" "$CPU_CONCURRENCY")" \
        --cpus-per-task="$CPU_CPUS_PER_TASK" \
        --mem="${memory_gb}G" \
        --time="$walltime" \
        --export="$COMMON_EXPORT,ARRAY_OFFSET=0,INDEX_LIST=$index_list" \
        "$CPU_SCRIPT")"; then
        job_id="${submission%%;*}"

        if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
            echo "Unexpected CPU job ID: $submission" >&2
            exit 1
        fi

        printf '%s\t%s\t%s\n' "$stage" "$cluster" "$job_id" >> "$JOB_FILE"
        printf '%s\t%s\t%s\taccepted\t%s\n' \
            "$stage" "$cluster" "$cpu_job_name" "$job_id" >> "$SUBMISSION_RESERVATIONS"
        python3 "$CPU_LEDGER_SCRIPT" record-initial-submission \
            --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
            --index-list "$index_list" \
            --cluster "$cluster" \
            --job-id "$job_id" > /dev/null
        echo "CPU array on $cluster: $job_id ($task_count PDFs)"
    else
        printf '%s\t%s\t%s\tfailed\t-\n' \
            "$stage" "$cluster" "$cpu_job_name" >> "$SUBMISSION_RESERVATIONS"
        echo "CPU submission failed on $cluster; recording retryable attempts." >&2
        printf 'cpu_submit_failed\t%s\t-\n' "$cluster" >> "$JOB_FILE"
        python3 "$CPU_LEDGER_SCRIPT" record-submission-failure \
            --ledger-root "$CPU_ATTEMPT_LEDGER_ROOT" \
            --index-list "$index_list" \
            --cluster "$cluster" \
            --error "Initial CPU array submission failed"
    fi
done

COORDINATOR_EXPORT="PROJECT_ROOT=$PROJECT_ROOT,PROJECT2_OUTPUT_ROOT=$PROJECT2_OUTPUT_ROOT,RUN_GROUP=$RUN_GROUP,RUN_PREFIX=$RUN_PREFIX,NUM_PDFS=$NUM_PDFS,ORIGINAL_RECORDS=$ORIGINAL_RECORDS,EXPERIMENT_ROOT=$EXPERIMENT_ROOT,DOCUMENT_MANIFEST=$DOCUMENT_MANIFEST,RUN_FOLDER_LIST=$RUN_FOLDER_LIST,INDEX_FOLDER=$INDEX_FOLDER,CPU_ATTEMPT_LEDGER_ROOT=$CPU_ATTEMPT_LEDGER_ROOT,CPU_TIMING_FOLDER=$CPU_TIMING_FOLDER,CPU_CONCURRENCY=$CPU_CONCURRENCY,GPU_QUEUE_ROOT=$GPU_QUEUE_ROOT,FINALIZATION_QUEUE_ROOT=$FINALIZATION_QUEUE_ROOT,FINAL_STATUS_FOLDER=$FINAL_STATUS_FOLDER,FINAL_TIMING_FOLDER=$FINAL_TIMING_FOLDER,V100_WORKERS=$V100_WORKERS,A100_WORKERS=$A100_WORKERS,GPU_WORKER_IDLE_SECONDS=$GPU_WORKER_IDLE_SECONDS,GPU_WORKER_MAX_TASKS=$GPU_WORKER_MAX_TASKS,GPU_WORKER_REPLACEMENT_LIMIT=$GPU_WORKER_REPLACEMENT_LIMIT,CHANDRA_CLIENT_CONCURRENCY=$CHANDRA_CLIENT_CONCURRENCY,GRANITE_CLIENT_CONCURRENCY=$GRANITE_CLIENT_CONCURRENCY,VISION_GPU_COUNT=$VISION_GPU_COUNT,VISION_STARTUP_MIN_GPUS=$VISION_STARTUP_MIN_GPUS,FINAL_CONCURRENCY=$FINAL_CONCURRENCY,FINALIZATION_BATCH_SIZE=$FINALIZATION_BATCH_SIZE,POLL_SECONDS=$POLL_SECONDS,QUEUE_SNAPSHOT_SECONDS=$QUEUE_SNAPSHOT_SECONDS,TIMEOUT_SECONDS=$TIMEOUT_SECONDS,SUBMITTED_EPOCH=$SUBMITTED_EPOCH,JOB_FILE=$JOB_FILE,CHANDRA_ROUTING_MODE=$CHANDRA_ROUTING_MODE,CHANDRA_FAILURE_FALLBACK=$CHANDRA_FAILURE_FALLBACK,CHANDRA_ENDPOINT_FILE=$CHANDRA_ENDPOINT_FILE,EXTERNAL_CHANDRA_SERVICES=$EXTERNAL_CHANDRA_SERVICES,RESERVED_ALLOCATION_ID=$RESERVED_ALLOCATION_ID,RESERVED_ALLOCATION_CLUSTER=$RESERVED_ALLOCATION_CLUSTER,SERVICE_SESSION_ROOT=$SERVICE_SESSION_ROOT,PROJECT_COMMIT=$PROJECT_COMMIT,PAGE_CHECKPOINT_SCHEMA_VERSION=$PAGE_CHECKPOINT_SCHEMA_VERSION,GRANITE_MODEL_ID=$GRANITE_MODEL_ID,CHANDRA_MODEL_ID=$CHANDRA_MODEL_ID,HOME=$HOME,PATH=$PATH"
coordinator_job_name="p2-${submission_tag}-coordinator"
printf 'coordinator\tgpsc5\t%s\tsubmitting\t-\n' \
    "$coordinator_job_name" >> "$SUBMISSION_RESERVATIONS"
if ! coordinator_submission="$(sbatch --parsable \
    --clusters=gpsc5 \
    --job-name="$coordinator_job_name" \
    --export="$COORDINATOR_EXPORT" \
    "$COORDINATOR")"; then
    printf 'coordinator\tgpsc5\t%s\tfailed\t-\n' \
        "$coordinator_job_name" >> "$SUBMISSION_RESERVATIONS"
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
printf 'coordinator\tgpsc5\t%s\taccepted\t%s\n' \
    "$coordinator_job_name" "$coordinator_job" >> "$SUBMISSION_RESERVATIONS"
chmod 0400 "$JOB_FILE"
job_file_ready="$EXPERIMENT_ROOT/job_ids_ready.tmp.$BASHPID"
printf '%s\n' "$(date +%s)" > "$job_file_ready"
mv -- "$job_file_ready" "$EXPERIMENT_ROOT/job_ids_ready"

echo "Multi-cluster experiment submitted."
echo "Original records: $ORIGINAL_RECORDS"
echo "Recoverable PDFs: $NUM_PDFS"
echo "Requested sample met: $([[ $NUM_PDFS -eq $REQUESTED_SAMPLE_SIZE ]] && echo true || echo false)"
echo "Coordinator:     $coordinator_job on gpsc5"
echo "GPU workers:     $V100_WORKERS V100, $A100_WORKERS A100"
echo "CPU per PDF:     $CPU_CPUS_PER_TASK CPU, $CPU_MEMORY, $CPU_WALLTIME"
echo "CPU concurrency: $CPU_CONCURRENCY eligible tasks per cluster"
echo "GPU task retries: $GPU_TASK_MAX_ATTEMPTS attempts, ${GPU_CLAIM_LEASE_SECONDS}s lease"
echo "Experiment root: $EXPERIMENT_ROOT"
echo "Run outputs:     $RUN_OUTPUT_ROOT"
