#!/bin/bash -l

#SBATCH --job-name=pdf-shared-gpu-worker
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%A_%a.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%A_%a.err
#SBATCH --partition=gpu_v100
#SBATCH --account=ssc_dsai__gpu_v100
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04_nvidia_580"

set -euo pipefail
umask 0077

: "${PROJECT_ROOT:?PROJECT_ROOT was not supplied}"
: "${GPU_QUEUE_ROOT:?GPU_QUEUE_ROOT was not supplied}"
: "${GPU_TARGET:?GPU_TARGET was not supplied}"
: "${WORKER_CLUSTER:?WORKER_CLUSTER was not supplied}"
: "${GPU_WORKER_MAX_TASKS:?GPU_WORKER_MAX_TASKS was not supplied}"
: "${GPU_WORKER_IDLE_SECONDS:?GPU_WORKER_IDLE_SECONDS was not supplied}"

if [[ "$GPU_TARGET" != "v100" && "$GPU_TARGET" != "a100" ]]; then
    echo "Unsupported GPU target: $GPU_TARGET" >&2
    exit 2
fi

for value in "$GPU_WORKER_MAX_TASKS" "$GPU_WORKER_IDLE_SECONDS"
do
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "Worker limits must be positive integers: $value" >&2
        exit 2
    fi
done

START_EPOCH="$(date +%s)"
WORKER_LIFETIME_SECONDS="${GPU_WORKER_LIFETIME_SECONDS:-85800}"

if [[ ! "$WORKER_LIFETIME_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
    echo "GPU_WORKER_LIFETIME_SECONDS must be a positive integer." >&2
    exit 2
fi

ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
WORKER_ID="${WORKER_CLUSTER}-${GPU_TARGET}-${SLURM_JOB_ID}-${ARRAY_TASK_ID}"
WORKER_DEADLINE_EPOCH=$((START_EPOCH + WORKER_LIFETIME_SECONDS))
SHELL_STATUS_FOLDER="$GPU_QUEUE_ROOT/worker-shell-status"
status_value="failed"
mkdir -m 700 -p "$SHELL_STATUS_FOLDER"

write_shell_status() {
    original_exit_code="$?"
    trap - EXIT
    set +e
    end_epoch="$(date +%s)"

    if [[ -f "$GPU_QUEUE_ROOT/expected-cleanup/$SLURM_JOB_ID" ]]; then
        status_value="expected_cleanup"
    fi

    status_file="$SHELL_STATUS_FOLDER/$WORKER_ID.tsv"
    temporary_status="${status_file}.tmp.${SLURM_JOB_ID}.${ARRAY_TASK_ID}"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$WORKER_ID" "$WORKER_CLUSTER" "$GPU_TARGET" "$SLURM_JOB_ID" \
        "$ARRAY_TASK_ID" "${HOSTNAME:-unknown}" "$START_EPOCH" \
        "$end_epoch" "$status_value" "$original_exit_code" > "$temporary_status"
    mv -- "$temporary_status" "$status_file"
    exit "$original_exit_code"
}

trap write_shell_status EXIT

QUEUE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/gpu_task_queue.py"
GRANITE_PYTHON="${GRANITE_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-granite-v100/bin/python}"

source "$HOME/shared_cache_env.sh"

if [[ ! -x "$GRANITE_PYTHON" ]]; then
    echo "Shared Granite Python is missing or not executable: $GRANITE_PYTHON" >&2
    exit 1
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export TMPDIR="${SLURM_TMPDIR:-/fs/vnas_Hssc/dsai/vib000/.tmp/granite-runtime/$WORKER_ID}"
mkdir -m 700 -p "$TMPDIR"

for required_file in "$QUEUE_SCRIPT" "$GPU_QUEUE_ROOT/queue_metadata.json"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required queue file not found: $required_file" >&2
        exit 1
    fi
done

nvidia-smi

"$GRANITE_PYTHON" "$QUEUE_SCRIPT" worker \
    --queue-root "$GPU_QUEUE_ROOT" \
    --cluster "$WORKER_CLUSTER" \
    --gpu-target "$GPU_TARGET" \
    --slurm-job-id "$SLURM_JOB_ID" \
    --slurm-array-task-id "$ARRAY_TASK_ID" \
    --worker-id "$WORKER_ID" \
    --max-tasks "$GPU_WORKER_MAX_TASKS" \
    --idle-seconds "$GPU_WORKER_IDLE_SECONDS" \
    --worker-deadline-epoch "$WORKER_DEADLINE_EPOCH"

status_value="success"
