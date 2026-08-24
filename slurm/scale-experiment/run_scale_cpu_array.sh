#!/bin/bash -l

#SBATCH --job-name=pdf-scale-cpu
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%A_%a.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%A_%a.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=7G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail

: "${PROJECT_ROOT:?PROJECT_ROOT was not supplied}"
: "${PDF_ROOT:?PDF_ROOT was not supplied}"
: "${PDF_LIST:?PDF_LIST was not supplied}"
: "${RUN_PREFIX:?RUN_PREFIX was not supplied}"
: "${ARRAY_OFFSET:?ARRAY_OFFSET was not supplied}"
: "${EXPERIMENT_ROOT:?EXPERIMENT_ROOT was not supplied}"
: "${RUN_FOLDER_LIST:?RUN_FOLDER_LIST was not supplied}"
: "${GPU_QUEUE_ROOT:?GPU_QUEUE_ROOT was not supplied}"

START_EPOCH="$(date +%s)"

THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"

if [[ -n "${INDEX_LIST:-}" ]]; then
    GLOBAL_INDEX="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$INDEX_LIST")"

    if [[ ! "$GLOBAL_INDEX" =~ ^[0-9]+$ ]]; then
        echo "Missing global index for array task $SLURM_ARRAY_TASK_ID" >&2
        exit 1
    fi
else
    GLOBAL_INDEX=$((ARRAY_OFFSET + SLURM_ARRAY_TASK_ID))
fi
SAMPLE_NUMBER=$((GLOBAL_INDEX + 1))
PDF_NAME="$(sed -n "${SAMPLE_NUMBER}p" "$PDF_LIST")"

if [[ -z "$PDF_NAME" || "$PDF_NAME" == */* || "$PDF_NAME" == *\\* ]]; then
    echo "Missing or unsafe PDF entry at line $SAMPLE_NUMBER: $PDF_NAME" >&2
    exit 1
fi

PDF_ROOT="$(realpath -e -- "$PDF_ROOT")"
PDF_PATH="$(realpath -e -- "$PDF_ROOT/$PDF_NAME")"

case "$PDF_PATH" in
    "$PDF_ROOT"/*) ;;
    *) echo "PDF path escapes the expected root: $PDF_PATH" >&2; exit 1 ;;
esac

PDF_STEM="${PDF_NAME%.*}"
SAFE_STEM="$(printf '%s' "$PDF_STEM" | tr -cs '[:alnum:]_-' '_' | sed 's/^_*//; s/_*$//')"
SAFE_STEM="${SAFE_STEM:-pdf}"
RUN_NAME="$(printf '%s_%06d_%s' "$RUN_PREFIX" "$SAMPLE_NUMBER" "$SAFE_STEM")"

export PDF_PATH RUN_NAME
export FAIL_IF_OUTPUT_EXISTS=1
unset FORM_SCHEMA_PATH

echo "Global index: $GLOBAL_INDEX"
echo "PDF:          $PDF_NAME"
echo "Run name:     $RUN_NAME"
set +e
bash "$PROJECT_ROOT/slurm/final/run_final_cpu.sh"
cpu_status=$?
set -e

QUEUE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/gpu_task_queue.py"
RUN_FOLDER="$PROJECT_ROOT/outputs/final/$RUN_NAME"
PRODUCER_ID="${SLURM_CLUSTER_NAME:-unknown}-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"

if (( cpu_status == 0 )); then
    set +e
    python3 "$QUEUE_SCRIPT" publish-document \
        --queue-root "$GPU_QUEUE_ROOT" \
        --document-index "$SAMPLE_NUMBER" \
        --run-folder "$RUN_FOLDER" \
        --run-folder-list "$RUN_FOLDER_LIST" \
        --cluster "${SLURM_CLUSTER_NAME:-unknown}" \
        --slurm-job-id "$SLURM_JOB_ID" \
        --worker-id "$PRODUCER_ID"
    queue_status=$?
    set -e

    if (( queue_status != 0 )); then
        echo "GPU task publication failed with status $queue_status." >&2
        cpu_status=$queue_status
    fi
else
    PRODUCER_FAILURE_COMMAND=(
        python3
        "$QUEUE_SCRIPT"
        producer-failed
        --queue-root "$GPU_QUEUE_ROOT"
        --document-index "$SAMPLE_NUMBER"
        --error "CPU extraction failed with status $cpu_status"
        --cluster "${SLURM_CLUSTER_NAME:-unknown}"
        --slurm-job-id "$SLURM_JOB_ID"
        --worker-id "$PRODUCER_ID"
    )

    if [[ -d "$RUN_FOLDER" ]]; then
        PRODUCER_FAILURE_COMMAND+=(--run-folder "$RUN_FOLDER")
    fi

    "${PRODUCER_FAILURE_COMMAND[@]}" || \
        echo "Could not publish the CPU producer failure marker." >&2
fi

status_value="failed"

if (( cpu_status == 0 )); then
    status_value="success"
fi

status_file="$(printf '%s/cpu-status/%06d.status' "$EXPERIMENT_ROOT" "$SAMPLE_NUMBER")"
temporary_status="${status_file}.tmp.${SLURM_JOB_ID}.${SLURM_ARRAY_TASK_ID}"
printf '%s\n' "$status_value" > "$temporary_status"

if [[ -n "${CPU_TIMING_FOLDER:-}" ]]; then
    END_EPOCH="$(date +%s)"
    timing_file="$(printf '%s/%06d.tsv' "$CPU_TIMING_FOLDER" "$SAMPLE_NUMBER")"
    temporary_timing="${timing_file}.tmp.${SLURM_JOB_ID}.${SLURM_ARRAY_TASK_ID}"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$SAMPLE_NUMBER" "${SLURM_CLUSTER_NAME:-unknown}" "${HOSTNAME:-unknown}" \
        "$SLURM_JOB_ID" "$START_EPOCH" "$END_EPOCH" "$status_value" \
        > "$temporary_timing"
    mv -- "$temporary_timing" "$timing_file"
fi

# Publish status last so it means any requested timing record is complete.
mv -- "$temporary_status" "$status_file"

if (( cpu_status != 0 )); then
    echo "CPU extraction or queue publication failed with status $cpu_status; coordination will continue." >&2
fi
