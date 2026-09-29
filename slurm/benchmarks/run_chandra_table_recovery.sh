#!/bin/bash -l

#SBATCH --job-name=chandra-table-recovery
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/chandra-table-recovery-%j.out
#SBATCH --error=logs/chandra-table-recovery-%j.err

set -euo pipefail

: "${PROJECT_ROOT:?PROJECT_ROOT was not supplied}"
: "${BENCHMARK_ROOT:?BENCHMARK_ROOT was not supplied}"
: "${CHANDRA_ENDPOINT_FILE:?CHANDRA_ENDPOINT_FILE was not supplied}"

endpoint="$(awk 'NR == 1 {print $1}' "$CHANDRA_ENDPOINT_FILE")"
[[ -n "$endpoint" ]] || { echo "Chandra endpoint file is empty." >&2; exit 1; }

export TASKS_JSONL="$BENCHMARK_ROOT/chandra_table_recovery_tasks.jsonl"
export RUN_FOLDER="$BENCHMARK_ROOT"
export MODEL_KIND=chandra
export MODEL_ENDPOINT="$endpoint"
export CHANDRA_PYTHON="${CHANDRA_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2/bin/python}"

bash "$PROJECT_ROOT/slurm/final/run_model_queue_worker.sh"
