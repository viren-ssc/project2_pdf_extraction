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
    RUN_FOLDER_LIST INDEX_FOLDER GPU_STATUS_FOLDER GPU_TIMING_FOLDER \
    FINAL_STATUS_FOLDER FINAL_TIMING_FOLDER V100_WORKERS A100_WORKERS \
    FINAL_CONCURRENCY POLL_SECONDS TIMEOUT_SECONDS SUBMITTED_EPOCH JOB_FILE
do
    if [[ -z "${!name:-}" ]]; then
        echo "$name was not supplied" >&2
        exit 2
    fi
done

CPU_STATUS_FOLDER="$EXPERIMENT_ROOT/cpu-status"
SHARD_FOLDER="$EXPERIMENT_ROOT/shards"
SUCCESSFUL_RUN_LIST="$EXPERIMENT_ROOT/successful_run_folders.txt"
CPU_FAILURE_REPORT="$EXPERIMENT_ROOT/cpu_failures.tsv"
GPU_FAILURE_REPORT="$EXPERIMENT_ROOT/gpu_failures.tsv"
FINAL_FAILURE_REPORT="$EXPERIMENT_ROOT/final_failures.tsv"
BUILDER="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/build_picture_task_shards.py"
SUMMARIZER="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/summarize_multicluster_experiment.py"
GPU_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_scale_gpu_array.sh"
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
    while (( $(count_markers "$folder") < expected )); do
        now="$(date +%s)"

        if (( now >= DEADLINE_EPOCH )); then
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
TOTAL_GPU_WORKERS=$((V100_WORKERS + A100_WORKERS))

if (( CPU_TIMED_OUT == 1 )); then
    PARTIAL_REPORT=1
    write_summary
    echo "CPU deadline reached; downstream stages were not submitted." >&2
    exit 0
fi

python3 "$BUILDER" \
    --output-root "$PROJECT_ROOT/outputs/final" \
    --run-prefix "$RUN_PREFIX" \
    --run-folder-list "$SUCCESSFUL_RUN_LIST" \
    --experiment-root "$EXPERIMENT_ROOT" \
    --shard-folder "$SHARD_FOLDER" \
    --workers "$TOTAL_GPU_WORKERS"

SHARD_COUNT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["shard_count"])' "$SHARD_FOLDER/shard_manifest.json")"
GPU_COMMON="PROJECT_ROOT=$PROJECT_ROOT,SHARD_FOLDER=$SHARD_FOLDER,RUN_FOLDER_LIST=$SUCCESSFUL_RUN_LIST,GPU_STATUS_FOLDER=$GPU_STATUS_FOLDER,GPU_TIMING_FOLDER=$GPU_TIMING_FOLDER,HOME=$HOME,PATH=$PATH"

for export_value in "$PROJECT_ROOT" "$SHARD_FOLDER" "$SUCCESSFUL_RUN_LIST" \
    "$GPU_STATUS_FOLDER" "$GPU_TIMING_FOLDER" "$FINAL_STATUS_FOLDER" \
    "$FINAL_TIMING_FOLDER" "$HOME" "$PATH"
do
    if [[ "$export_value" == *','* || "$export_value" == *$'\n'* ]]; then
        echo "SLURM export values cannot contain commas or newlines." >&2
        exit 2
    fi
done

if (( SHARD_COUNT > 0 )); then
    v100_shards=$(((SHARD_COUNT * V100_WORKERS + TOTAL_GPU_WORKERS - 1) / TOTAL_GPU_WORKERS))
    (( v100_shards < SHARD_COUNT || SHARD_COUNT == 1 )) || v100_shards=$((SHARD_COUNT - 1))

    if (( v100_shards > 0 )); then
        if submission="$(sbatch --parsable --clusters=gpsc5 \
            --partition=gpu_v100 --account=ssc_dsai__gpu_v100 \
            --job-name=pdf-scale-gpu-gpsc5 \
            --output="$PROJECT_ROOT/logs/scale-experiment/pdf-scale-gpu-gpsc5-%A_%a.out" \
            --error="$PROJECT_ROOT/logs/scale-experiment/pdf-scale-gpu-gpsc5-%A_%a.err" \
            --array="0-$((v100_shards - 1))%${V100_WORKERS}" \
            --export="$GPU_COMMON" "$GPU_SCRIPT")"; then
            record_job gpu_v100 gpsc5 "$submission" > /dev/null
        else
            echo "V100 submission failed; marking its shards failed." >&2
            mark_missing_range_failed "$GPU_STATUS_FOLDER" 0 \
                "$((v100_shards - 1))" 3
        fi
    fi

    if (( v100_shards < SHARD_COUNT )); then
        if submission="$(sbatch --parsable --clusters=gpsc7 \
            --partition=gpu_a100 --account=ssc_dsai__gpu_a100 \
            --job-name=pdf-scale-gpu-gpsc7 \
            --output="$PROJECT_ROOT/logs/scale-experiment/pdf-scale-gpu-gpsc7-%A_%a.out" \
            --error="$PROJECT_ROOT/logs/scale-experiment/pdf-scale-gpu-gpsc7-%A_%a.err" \
            --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu24.04" \
            --array="$v100_shards-$((SHARD_COUNT - 1))%${A100_WORKERS}" \
            --export="$GPU_COMMON" "$GPU_SCRIPT")"; then
            record_job gpu_a100 gpsc7 "$submission" > /dev/null
        else
            echo "A100 submission failed; marking its shards failed." >&2
            mark_missing_range_failed "$GPU_STATUS_FOLDER" "$v100_shards" \
                "$((SHARD_COUNT - 1))" 3
        fi
    fi

    GPU_TIMED_OUT=0
    if ! wait_for_markers "$GPU_STATUS_FOLDER" "$SHARD_COUNT" "GPU"; then
        cancel_and_settle_jobs '^gpu_'
        mark_missing_range_failed "$GPU_STATUS_FOLDER" 0 \
            "$((SHARD_COUNT - 1))" 3
        GPU_TIMED_OUT=1
    fi
else
    GPU_TIMED_OUT=0
fi

: > "$GPU_FAILURE_REPORT"
for status_file in "$GPU_STATUS_FOLDER"/*.status
do
    [[ -f "$status_file" ]] || continue
    status="$(<"$status_file")"
    [[ "$status" == "success" ]] || printf '%s\t%s\n' \
        "$(basename "$status_file")" "$status" >> "$GPU_FAILURE_REPORT"
done
chmod 0400 "$GPU_FAILURE_REPORT"

if (( GPU_TIMED_OUT == 1 )); then
    PARTIAL_REPORT=1
    write_summary
    echo "GPU deadline reached; finalization was not submitted." >&2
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
    if ! wait_for_markers "$FINAL_STATUS_FOLDER" "$SUCCESSFUL_RUNS" "finalize"; then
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
