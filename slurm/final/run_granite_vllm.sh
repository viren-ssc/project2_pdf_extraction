#!/bin/bash -l

#SBATCH --job-name=granite-persistent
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
GRANITE_PYTHON="${GRANITE_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-qwen3-vl/bin/python}"
MODEL_ID="${GRANITE_MODEL_ID:-ibm-granite/granite-vision-4.1-4b}"
PORT="${VLLM_PORT:-8000}"
REPLICA="${SLURM_ARRAY_TASK_ID:-0}"
SERVICE_ROOT="${SERVICE_ROOT:-$PROJECT_ROOT/outputs/final-services/granite}"
SERVICE_FOLDER="$SERVICE_ROOT/replica-$REPLICA"

source "$HOME/shared_cache_env.sh"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export OMP_NUM_THREADS=1
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export TMPDIR="/fs/vnas_Hssc/dsai/vib000/.tmp/granite-service-${SLURM_JOB_ID}-${REPLICA}"
umask 0077
mkdir -m 700 -p "$TMPDIR" "$SERVICE_FOLDER"
READY_FILE="$SERVICE_FOLDER/endpoint.ready"
if [[ -f "$READY_FILE" ]]; then
    marker_job_id="$(awk 'NR == 1 {print $2}' "$READY_FILE")"
    if [[ "$marker_job_id" =~ ^[0-9]+$ ]] && \
       [[ -n "$(squeue --noheader --jobs="$marker_job_id" 2>/dev/null)" ]]; then
        echo "Replica $REPLICA is owned by active job $marker_job_id." >&2
        exit 2
    fi
    rm -f -- "$READY_FILE"
fi
rm -f -- "$SERVICE_FOLDER/endpoint.ready.tmp"

if [[ ! -x "$GRANITE_PYTHON" ]]; then
    echo "Granite Python is missing: $GRANITE_PYTHON" >&2
    exit 1
fi

nvidia-smi
"$GRANITE_PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_ID" \
    --served-model-name "$MODEL_ID" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.85 \
    --max-num-seqs "${MAX_NUM_SEQS:-4}" \
    --enable-prefix-caching \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' \
    > "$SERVICE_FOLDER/server.log" 2>&1 &
server_pid=$!
cleanup() {
    if [[ -f "$READY_FILE" ]] && \
       [[ "$(awk 'NR == 1 {print $2}' "$READY_FILE")" == "$SLURM_JOB_ID" ]]; then
        rm -f -- "$READY_FILE"
    fi
    rm -f -- "$SERVICE_FOLDER/endpoint.ready.tmp"
    kill "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 240)
do
    if curl -fsS --noproxy '*' "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
        printf '%s\t%s\n' "${HOSTNAME}:$PORT" "$SLURM_JOB_ID" \
            > "$SERVICE_FOLDER/endpoint.ready.tmp"
        mv -- "$SERVICE_FOLDER/endpoint.ready.tmp" "$READY_FILE"
        wait "$server_pid"
        exit $?
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "Granite vLLM exited before readiness." >&2
        exit 1
    fi
    sleep 5
done
echo "Granite vLLM readiness timed out." >&2
exit 1
