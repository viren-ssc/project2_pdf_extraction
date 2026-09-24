#!/bin/bash

set -euo pipefail
umask 0077

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 PDF_PATH [RUN_NAME]" >&2
    exit 2
fi

PROJECT_ROOT="${PROJECT_ROOT:-/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction}"
PROJECT2_STORAGE_ROOT="${PROJECT2_STORAGE_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache}"
PROJECT2_OUTPUT_ROOT="${PROJECT2_OUTPUT_ROOT:-$PROJECT2_STORAGE_ROOT/project2-final-outputs}"
PDF_PATH="$(realpath "$1")"
RUN_NAME="${2:-$(basename "${PDF_PATH%.pdf}")}"
GPU_TARGET="${GPU_TARGET:-a100}"
CHANDRA_ROUTING_MODE="${CHANDRA_ROUTING_MODE:-enabled}"
CPU_PARTITION="standard"
CPU_ACCOUNT="ssc_dsai"

case "$GPU_TARGET" in
    v100)
        TARGET_CLUSTER="gpsc5"
        GPU_PARTITION="gpu_v100"
        GPU_ACCOUNT="ssc_dsai__gpu_v100"
        GPU_IMAGE="registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04_nvidia_580"
        ;;
    a100)
        TARGET_CLUSTER="gpsc7"
        GPU_PARTITION="gpu_a100"
        GPU_ACCOUNT="ssc_dsai__gpu_a100"
        GPU_IMAGE="registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu24.04"
        ;;
    *)
        echo "Unsupported GPU target: $GPU_TARGET" >&2
        echo "Supported targets are v100 and a100." >&2
        exit 2
        ;;
esac

if [[ "$RUN_NAME" == "." || "$RUN_NAME" == ".." || \
      ! "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: $RUN_NAME" >&2
    echo "Use only letters, numbers, periods, underscores, and hyphens." >&2
    exit 2
fi

if [[ ! -f "$PDF_PATH" ]]; then
    echo "PDF not found: $PDF_PATH" >&2
    exit 1
fi

mkdir -m 700 -p "$PROJECT_ROOT/logs/final"
chmod 700 "$PROJECT_ROOT/logs/final"

if [[ "$CHANDRA_ROUTING_MODE" == "enabled" && \
      -z "${CHANDRA_MODEL_ENDPOINT:-}" ]]; then
    echo "Enabled Chandra routing requires CHANDRA_MODEL_ENDPOINT." >&2
    exit 2
fi
if [[ "$CHANDRA_ROUTING_MODE" == "enabled" && "$GPU_TARGET" != "a100" ]]; then
    echo "Enabled Chandra routing requires GPU_TARGET=a100 on gpsc7." >&2
    exit 2
fi

CPU_EXPORTS="ALL,RUN_GROUP=,PROJECT_ROOT=$PROJECT_ROOT,PROJECT2_OUTPUT_ROOT=$PROJECT2_OUTPUT_ROOT,PDF_PATH=$PDF_PATH,RUN_NAME=$RUN_NAME,CHANDRA_ROUTING_MODE=$CHANDRA_ROUTING_MODE"

CPU_JOB="$(
    sbatch --parsable \
        --clusters="$TARGET_CLUSTER" \
        --partition="$CPU_PARTITION" \
        --account="$CPU_ACCOUNT" \
        --export="$CPU_EXPORTS" \
        "$PROJECT_ROOT/slurm/final/run_final_cpu.sh"
)"
CPU_JOB="${CPU_JOB%%;*}"

GPU_JOB="$(
    sbatch --parsable \
        --clusters="$TARGET_CLUSTER" \
        --partition="$GPU_PARTITION" \
        --account="$GPU_ACCOUNT" \
        --comment="image=$GPU_IMAGE" \
        --dependency="afterok:$CPU_JOB" \
        --export=ALL,RUN_GROUP=,PROJECT_ROOT="$PROJECT_ROOT",PROJECT2_OUTPUT_ROOT="$PROJECT2_OUTPUT_ROOT",RUN_NAME="$RUN_NAME" \
        "$PROJECT_ROOT/slurm/final/run_final_gpu.sh"
)"
GPU_JOB="${GPU_JOB%%;*}"

CHANDRA_JOB=""
if [[ "$CHANDRA_ROUTING_MODE" == "enabled" ]]; then
    RUN_FOLDER="$PROJECT2_OUTPUT_ROOT/$RUN_NAME"
    CHANDRA_JOB="$(
        sbatch --parsable \
            --clusters="$TARGET_CLUSTER" \
            --partition="$CPU_PARTITION" \
            --account="$CPU_ACCOUNT" \
            --dependency="afterok:$CPU_JOB" \
            --cpus-per-task=2 \
            --mem=8G \
            --time=02:00:00 \
            --export=ALL,MODEL_KIND=chandra,TASKS_JSONL="$RUN_FOLDER/chandra_tasks.jsonl",RUN_FOLDER="$RUN_FOLDER",MODEL_ENDPOINT="$CHANDRA_MODEL_ENDPOINT" \
            "$PROJECT_ROOT/slurm/final/run_model_queue_worker.sh"
    )"
    CHANDRA_JOB="${CHANDRA_JOB%%;*}"
fi

FINAL_DEPENDENCY="afterok:$GPU_JOB"
if [[ -n "$CHANDRA_JOB" ]]; then
    FINAL_DEPENDENCY="afterok:$GPU_JOB:$CHANDRA_JOB"
fi

FINAL_JOB="$(
    sbatch --parsable \
        --clusters="$TARGET_CLUSTER" \
        --partition="$CPU_PARTITION" \
        --account="$CPU_ACCOUNT" \
        --dependency="$FINAL_DEPENDENCY" \
        --export=ALL,RUN_GROUP=,PROJECT_ROOT="$PROJECT_ROOT",PROJECT2_OUTPUT_ROOT="$PROJECT2_OUTPUT_ROOT",RUN_NAME="$RUN_NAME" \
        "$PROJECT_ROOT/slurm/final/run_final_finalize.sh"
)"
FINAL_JOB="${FINAL_JOB%%;*}"

job_ids=("$CPU_JOB" "$GPU_JOB" "$FINAL_JOB")
if [[ -n "$CHANDRA_JOB" ]]; then
    job_ids+=("$CHANDRA_JOB")
fi
for job_id in "${job_ids[@]}"
do
    if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
        echo "Unexpected SLURM job ID: $job_id" >&2
        exit 1
    fi
done

echo "Final PDF pipeline submitted."
echo "Cluster:      $TARGET_CLUSTER"
echo "GPU target:   $GPU_TARGET"
echo "CPU job:      $CPU_JOB"
echo "GPU job:      $GPU_JOB"
if [[ -n "$CHANDRA_JOB" ]]; then
    echo "Chandra job:  $CHANDRA_JOB"
fi
echo "Finalize job: $FINAL_JOB"
echo "Run name:     $RUN_NAME"
echo "Output:       $PROJECT2_OUTPUT_ROOT/$RUN_NAME"
echo
echo "Timing after completion:"
echo "  sacct -M $TARGET_CLUSTER -j $CPU_JOB,$GPU_JOB,$FINAL_JOB --format=JobID,JobName%24,State,ExitCode,Elapsed,Start,End,NodeList"
