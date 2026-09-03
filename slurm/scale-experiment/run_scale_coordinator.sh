#!/bin/bash -l

#SBATCH --job-name=pdf-scale-coordinate
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%j.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail
umask 0077

: "${PROJECT_ROOT:?PROJECT_ROOT was not supplied}"
: "${PDF_LIST:?PDF_LIST was not supplied}"
: "${RUN_PREFIX:?RUN_PREFIX was not supplied}"
: "${NUM_PDFS:?NUM_PDFS was not supplied}"
: "${GPU_WORKERS:?GPU_WORKERS was not supplied}"
: "${GPU_CONCURRENCY:?GPU_CONCURRENCY was not supplied}"
: "${FINAL_CONCURRENCY:?FINAL_CONCURRENCY was not supplied}"
: "${ARRAY_CHUNK_SIZE:?ARRAY_CHUNK_SIZE was not supplied}"
: "${EXPERIMENT_ROOT:?EXPERIMENT_ROOT was not supplied}"
: "${RUN_FOLDER_LIST:?RUN_FOLDER_LIST was not supplied}"
: "${PROJECT2_OUTPUT_ROOT:?PROJECT2_OUTPUT_ROOT was not supplied}"
: "${PROJECT2_STATE_ROOT:?PROJECT2_STATE_ROOT was not supplied}"
: "${RUN_GROUP:?RUN_GROUP was not supplied}"

if [[ ! "$RUN_PREFIX" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
    echo "Unsafe RUN_PREFIX: $RUN_PREFIX" >&2
    exit 2
fi

for value in "$NUM_PDFS" "$GPU_WORKERS" "$GPU_CONCURRENCY" \
    "$FINAL_CONCURRENCY" "$ARRAY_CHUNK_SIZE"
do
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "Scale settings must be positive integers: $value" >&2
        exit 2
    fi
done

SHARD_FOLDER="$EXPERIMENT_ROOT/shards"
SUCCESSFUL_RUN_LIST="$EXPERIMENT_ROOT/successful_run_folders.txt"
CPU_FAILURE_REPORT="$EXPERIMENT_ROOT/cpu_failures.tsv"
BUILDER="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/build_picture_task_shards.py"
GPU_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_scale_gpu_array.sh"
FINAL_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_scale_finalize_array.sh"

EXPECTED_EXPERIMENT_ROOT="$(realpath -e -- "$PROJECT2_STATE_ROOT/$RUN_PREFIX")"
if [[ "$(realpath -e -- "$EXPERIMENT_ROOT")" != "$EXPECTED_EXPERIMENT_ROOT" ]]; then
    echo "Experiment root does not match the run prefix" >&2
    exit 2
fi

: > "$SUCCESSFUL_RUN_LIST"
: > "$CPU_FAILURE_REPORT"
chmod 600 "$SUCCESSFUL_RUN_LIST" "$CPU_FAILURE_REPORT"

line_number=0
while IFS= read -r run_folder
do
    [[ -n "$run_folder" ]] || continue
    line_number=$((line_number + 1))
    status_file="$(printf '%s/cpu-status/%06d.status' "$EXPERIMENT_ROOT" "$line_number")"
    status="missing"

    if [[ -f "$status_file" ]]; then
        status="$(<"$status_file")"
    fi

    if [[ "$status" == "success" && \
          -f "$run_folder/routing_manifest.json" && \
          -f "$run_folder/document.md" ]]; then
        printf '%s\n' "$run_folder" >> "$SUCCESSFUL_RUN_LIST"
    else
        printf '%06d\t%s\t%s\n' "$line_number" "$status" "$run_folder" \
            >> "$CPU_FAILURE_REPORT"
    fi
done < "$RUN_FOLDER_LIST"

chmod 400 "$SUCCESSFUL_RUN_LIST" "$CPU_FAILURE_REPORT"
SUCCESSFUL_RUNS="$(awk 'NF {count += 1} END {print count + 0}' "$SUCCESSFUL_RUN_LIST")"
echo "CPU runs ready for continuation: $SUCCESSFUL_RUNS of $NUM_PDFS"

python3 "$BUILDER" \
    --output-root "$PROJECT2_OUTPUT_ROOT" \
    --run-prefix "$RUN_PREFIX" \
    --run-folder-list "$SUCCESSFUL_RUN_LIST" \
    --experiment-root "$EXPERIMENT_ROOT" \
    --shard-folder "$SHARD_FOLDER" \
    --workers "$GPU_WORKERS"

SHARD_COUNT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["shard_count"])' "$SHARD_FOLDER/shard_manifest.json")"
COMMON_EXPORT="PROJECT_ROOT=$PROJECT_ROOT,PROJECT2_OUTPUT_ROOT=$PROJECT2_OUTPUT_ROOT,RUN_GROUP=$RUN_GROUP,RUN_FOLDER_LIST=$SUCCESSFUL_RUN_LIST,HOME=$HOME,PATH=$PATH"
GPU_JOB=""

if (( SHARD_COUNT > 0 )); then
    GPU_JOB="$(sbatch --parsable \
        --array="0-$((SHARD_COUNT - 1))%${GPU_CONCURRENCY}" \
        --export="PROJECT_ROOT=$PROJECT_ROOT,PROJECT2_OUTPUT_ROOT=$PROJECT2_OUTPUT_ROOT,RUN_GROUP=$RUN_GROUP,SHARD_FOLDER=$SHARD_FOLDER,RUN_FOLDER_LIST=$SUCCESSFUL_RUN_LIST,HOME=$HOME,PATH=$PATH" \
        "$GPU_SCRIPT")"
    echo "GPU worker array: $GPU_JOB"
else
    echo "No informative pictures were queued. GPU array skipped."
fi

for ((offset=0; offset<SUCCESSFUL_RUNS; offset+=ARRAY_CHUNK_SIZE)); do
    remaining=$((SUCCESSFUL_RUNS - offset))
    count=$((remaining < ARRAY_CHUNK_SIZE ? remaining : ARRAY_CHUNK_SIZE))
    dependency=()

    if [[ -n "$GPU_JOB" ]]; then
        dependency=(--dependency="afterok:$GPU_JOB")
    fi

    final_job="$(sbatch --parsable \
        --array="0-$((count - 1))%${FINAL_CONCURRENCY}" \
        "${dependency[@]}" \
        --export="$COMMON_EXPORT,ARRAY_OFFSET=$offset" \
        "$FINAL_SCRIPT")"
    echo "Finalize chunk offset $offset: $final_job"
done
