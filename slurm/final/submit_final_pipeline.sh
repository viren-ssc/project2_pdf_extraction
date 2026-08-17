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
        --export="$CPU_EXPORTS" \
        "$PROJECT_ROOT/slurm/final/run_final_cpu.sh"
)"

GPU_JOB="$(
    sbatch --parsable \
        --dependency="afterok:$CPU_JOB" \
        --export=ALL,RUN_NAME="$RUN_NAME" \
        "$PROJECT_ROOT/slurm/final/run_final_gpu.sh"
)"

FINAL_JOB="$(
    sbatch --parsable \
        --dependency="afterok:$GPU_JOB" \
        --export=ALL,RUN_NAME="$RUN_NAME" \
        "$PROJECT_ROOT/slurm/final/run_final_finalize.sh"
)"

echo "Final PDF pipeline submitted."
echo "CPU job:      $CPU_JOB"
echo "GPU job:      $GPU_JOB"
echo "Finalize job: $FINAL_JOB"
echo "Run name:     $RUN_NAME"
echo "Form schema:  ${FORM_SCHEMA_PATH:-not supplied}"
echo "Output:       $PROJECT_ROOT/outputs/final/$RUN_NAME"
