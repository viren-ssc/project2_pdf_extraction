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

: "${PROJECT_ROOT:?PROJECT_ROOT was not supplied}"
: "${PDF_LIST:?PDF_LIST was not supplied}"
: "${RUN_PREFIX:?RUN_PREFIX was not supplied}"
: "${NUM_PDFS:?NUM_PDFS was not supplied}"
: "${GPU_WORKERS:?GPU_WORKERS was not supplied}"
: "${GPU_CONCURRENCY:?GPU_CONCURRENCY was not supplied}"
: "${FINAL_CONCURRENCY:?FINAL_CONCURRENCY was not supplied}"
: "${ARRAY_CHUNK_SIZE:?ARRAY_CHUNK_SIZE was not supplied}"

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

SHARD_FOLDER="$PROJECT_ROOT/outputs/scale-manifests/$RUN_PREFIX"
BUILDER="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/build_picture_task_shards.py"
GPU_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_scale_gpu_array.sh"
FINAL_SCRIPT="$PROJECT_ROOT/slurm/scale-experiment/run_scale_finalize_array.sh"

python3 "$BUILDER" \
    --output-root "$PROJECT_ROOT/outputs/final" \
    --run-prefix "$RUN_PREFIX" \
    --shard-folder "$SHARD_FOLDER" \
    --workers "$GPU_WORKERS"

SHARD_COUNT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["shard_count"])' "$SHARD_FOLDER/shard_manifest.json")"
COMMON_EXPORT="ALL,PROJECT_ROOT=$PROJECT_ROOT,PDF_LIST=$PDF_LIST,RUN_PREFIX=$RUN_PREFIX"
GPU_JOB=""

if (( SHARD_COUNT > 0 )); then
    GPU_JOB="$(sbatch --parsable \
        --array="0-$((SHARD_COUNT - 1))%${GPU_CONCURRENCY}" \
        --export="ALL,PROJECT_ROOT=$PROJECT_ROOT,SHARD_FOLDER=$SHARD_FOLDER" \
        "$GPU_SCRIPT")"
    echo "GPU worker array: $GPU_JOB"
else
    echo "No informative pictures were queued. GPU array skipped."
fi

for ((offset=0; offset<NUM_PDFS; offset+=ARRAY_CHUNK_SIZE)); do
    remaining=$((NUM_PDFS - offset))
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
