#!/bin/bash -l

#SBATCH --job-name=pdf-scale-final
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%A_%a.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%A_%a.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail
umask 0077

: "${PROJECT_ROOT:?PROJECT_ROOT was not supplied}"
: "${RUN_FOLDER_LIST:?RUN_FOLDER_LIST was not supplied}"
: "${ARRAY_OFFSET:?ARRAY_OFFSET was not supplied}"

START_EPOCH="$(date +%s)"

if [[ -n "${INDEX_LIST:-}" ]]; then
    GLOBAL_INDEX="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$INDEX_LIST")"

    if [[ ! "$GLOBAL_INDEX" =~ ^[0-9]+$ ]]; then
        echo "Missing global index for array task $SLURM_ARRAY_TASK_ID" >&2
        exit 1
    fi
else
    GLOBAL_INDEX=$((ARRAY_OFFSET + SLURM_ARRAY_TASK_ID))
fi
LIST_INDEX=$((GLOBAL_INDEX + 1))
RUN_FOLDER="$(sed -n "${LIST_INDEX}p" "$RUN_FOLDER_LIST")"

if [[ -z "$RUN_FOLDER" ]]; then
    echo "Missing run folder at line $LIST_INDEX" >&2
    exit 1
fi

RUN_NAME="$(basename -- "$RUN_FOLDER")"
export RUN_NAME

set +e
bash "$PROJECT_ROOT/slurm/final/run_final_finalize.sh"
final_status=$?
set -e

status_value="failed"

if (( final_status == 0 )); then
    status_value="success"
fi

if [[ -n "${FINAL_STATUS_FOLDER:-}" && -n "${FINAL_TIMING_FOLDER:-}" ]]; then
    END_EPOCH="$(date +%s)"
    status_file="$(printf '%s/%06d.status' "$FINAL_STATUS_FOLDER" "$LIST_INDEX")"
    timing_file="$(printf '%s/%06d.tsv' "$FINAL_TIMING_FOLDER" "$LIST_INDEX")"
    temporary_status="${status_file}.tmp.${SLURM_JOB_ID}.${SLURM_ARRAY_TASK_ID}"
    temporary_timing="${timing_file}.tmp.${SLURM_JOB_ID}.${SLURM_ARRAY_TASK_ID}"
    printf '%s\n' "$status_value" > "$temporary_status"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$LIST_INDEX" "${SLURM_CLUSTER_NAME:-unknown}" "${HOSTNAME:-unknown}" \
        "$SLURM_JOB_ID" "$START_EPOCH" "$END_EPOCH" "$status_value" \
        > "$temporary_timing"
    mv -- "$temporary_timing" "$timing_file"
    # Publish status last so it means the timing record is complete.
    mv -- "$temporary_status" "$status_file"
fi

exit "$final_status"
