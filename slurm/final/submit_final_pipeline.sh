#!/bin/bash

set -euo pipefail
umask 0077

if [[ $# -lt 1 || $# -gt 3 ]]; then
    echo "Usage: $0 PDF_PATH [RUN_NAME] [FORM_SCHEMA_PATH]" >&2
    exit 2
fi

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
PDF_PATH="$(realpath "$1")"
RUN_NAME="${2:-$(basename "${PDF_PATH%.pdf}")}"
FORM_SCHEMA_PATH=""
GPU_TARGET="${GPU_TARGET:-v100}"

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

if [[ $# -eq 3 ]]; then
    FORM_SCHEMA_PATH="$(realpath "$3")"
fi

if [[ ! -f "$PDF_PATH" ]]; then
    echo "PDF not found: $PDF_PATH" >&2
    exit 1
fi

if [[ -n "$FORM_SCHEMA_PATH" && ! -f "$FORM_SCHEMA_PATH" ]]; then
    echo "Form schema not found: $FORM_SCHEMA_PATH" >&2
    exit 1
fi

mkdir -m 700 -p "$PROJECT_ROOT/logs/final"
chmod 700 "$PROJECT_ROOT/logs/final"

CPU_EXPORTS="ALL,PDF_PATH=$PDF_PATH,RUN_NAME=$RUN_NAME"

if [[ -n "$FORM_SCHEMA_PATH" ]]; then
    CPU_EXPORTS+=",FORM_SCHEMA_PATH=$FORM_SCHEMA_PATH"
fi

CPU_JOB="$(
    sbatch --parsable \
        --clusters="$TARGET_CLUSTER" \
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
        --export=ALL,RUN_NAME="$RUN_NAME" \
        "$PROJECT_ROOT/slurm/final/run_final_gpu.sh"
)"
GPU_JOB="${GPU_JOB%%;*}"

FINAL_JOB="$(
    sbatch --parsable \
        --clusters="$TARGET_CLUSTER" \
        --dependency="afterok:$GPU_JOB" \
        --export=ALL,RUN_NAME="$RUN_NAME" \
        "$PROJECT_ROOT/slurm/final/run_final_finalize.sh"
)"
FINAL_JOB="${FINAL_JOB%%;*}"

for job_id in "$CPU_JOB" "$GPU_JOB" "$FINAL_JOB"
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
echo "Finalize job: $FINAL_JOB"
echo "Run name:     $RUN_NAME"
echo "Form schema:  ${FORM_SCHEMA_PATH:-not supplied}"
echo "Output:       $PROJECT_ROOT/outputs/final/$RUN_NAME"
echo
echo "Timing after completion:"
echo "  sacct -M $TARGET_CLUSTER -j $CPU_JOB,$GPU_JOB,$FINAL_JOB --format=JobID,JobName%24,State,ExitCode,Elapsed,Start,End,NodeList"
