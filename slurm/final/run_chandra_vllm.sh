#!/bin/bash -l

#SBATCH --job-name=chandra-persistent
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/final/%x-%A_%a.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/final/%x-%A_%a.err
#SBATCH --partition=gpu_a100
#SBATCH --account=ssc_dsai__gpu_a100
#SBATCH --clusters=gpsc7
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu24.04"

set -euo pipefail

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
CHANDRA_PYTHON="${CHANDRA_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2/bin/python}"
MODEL_ID="${CHANDRA_MODEL_ID:-datalab-to/chandra-ocr-2}"
PORT="${VLLM_PORT:-8000}"
REPLICA="${SLURM_ARRAY_TASK_ID:-0}"
SERVICE_ROOT="${SERVICE_ROOT:-$PROJECT_ROOT/outputs/final-services/chandra}"
SERVICE_FOLDER="$SERVICE_ROOT/replica-$REPLICA"

source "$HOME/shared_cache_env.sh"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export TMPDIR="/fs/vnas_Hssc/dsai/vib000/.tmp/chandra-service-${SLURM_JOB_ID}-${REPLICA}"
umask 0077
mkdir -m 700 -p "$TMPDIR" "$SERVICE_FOLDER"

if [[ ! -x "$CHANDRA_PYTHON" ]]; then
    echo "Chandra Python is missing: $CHANDRA_PYTHON" >&2
    exit 1
fi

nvidia-smi
"$CHANDRA_PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_ID" \
    --served-model-name "$MODEL_ID" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 18000 \
    --max-num-seqs "${MAX_NUM_SEQS:-4}" \
    --enable-prefix-caching \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' \
    > "$SERVICE_FOLDER/server.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT INT TERM

for _ in $(seq 1 360)
do
    if curl -fsS --noproxy '*' "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
        printf '%s\n' "${HOSTNAME}:$PORT" > "$SERVICE_FOLDER/endpoint.ready.tmp"
        mv -- "$SERVICE_FOLDER/endpoint.ready.tmp" "$SERVICE_FOLDER/endpoint.ready"
        wait "$server_pid"
        exit $?
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "Chandra vLLM exited before readiness." >&2
        exit 1
    fi
    sleep 5
done
echo "Chandra vLLM readiness timed out." >&2
exit 1
