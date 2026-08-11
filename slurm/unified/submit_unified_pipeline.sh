#!/bin/bash

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 PDF_PATH [RUN_NAME]" >&2
    exit 2
fi

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
PDF_PATH="$(realpath "$1")"
RUN_NAME="${2:-$(basename "${PDF_PATH%.pdf}")}"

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

mkdir -p "$PROJECT_ROOT/logs/unified"

CPU_JOB="$(
    sbatch --parsable \
        --export=ALL,PDF_PATH="$PDF_PATH",RUN_NAME="$RUN_NAME" \
        "$PROJECT_ROOT/slurm/unified/run_unified_cpu.sh"
)"

GPU_JOB="$(
    sbatch --parsable \
        --dependency="afterok:$CPU_JOB" \
        --export=ALL,RUN_NAME="$RUN_NAME" \
        "$PROJECT_ROOT/slurm/unified/run_unified_gpu.sh"
)"

FINAL_JOB="$(
    sbatch --parsable \
        --dependency="afterok:$GPU_JOB" \
        --export=ALL,RUN_NAME="$RUN_NAME" \
        "$PROJECT_ROOT/slurm/unified/run_unified_finalize.sh"
)"

echo "Unified pipeline submitted."
echo "CPU job:      $CPU_JOB"
echo "GPU job:      $GPU_JOB"
echo "Finalize job: $FINAL_JOB"
echo "Run name:     $RUN_NAME"
echo "Output:       $PROJECT_ROOT/outputs/unified/$RUN_NAME"
