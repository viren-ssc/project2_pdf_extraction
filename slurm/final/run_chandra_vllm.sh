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
MODEL_REVISION="${CHANDRA_MODEL_REVISION:-af93b47dba1b47b6640c86ccf487ed2260ab9a09}"
PORT="${VLLM_PORT:-8000}"
REPLICA="${SLURM_ARRAY_TASK_ID:-0}"
SERVICE_ROOT="${SERVICE_ROOT:-$PROJECT_ROOT/outputs/final-services/chandra}"
SERVICE_FOLDER="$SERVICE_ROOT/replica-$REPLICA"

source "$HOME/shared_cache_env.sh"
MODEL_CACHE="${HF_HUB_CACHE:-${HF_HOME:?HF_HOME is unavailable}/hub}"
MODEL_REPO_CACHE="models--${MODEL_ID//\//--}"
MODEL_PATH="${CHANDRA_MODEL_PATH:-$MODEL_CACHE/$MODEL_REPO_CACHE/snapshots/$MODEL_REVISION}"
if [[ ! -f "$MODEL_PATH/config.json" ]]; then
    echo "Chandra model snapshot is missing: $MODEL_PATH" >&2
    exit 1
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache/vllm/vib000/jobs/$SLURM_JOB_ID}"
export OMP_NUM_THREADS=1
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export TMPDIR="/fs/vnas_Hssc/dsai/vib000/.tmp/chandra-service-${SLURM_JOB_ID}-${REPLICA}"
umask 0077
mkdir -m 700 -p "$TMPDIR" "$SERVICE_FOLDER" "$VLLM_CACHE_ROOT"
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

if [[ ! -x "$CHANDRA_PYTHON" ]]; then
    echo "Chandra Python is missing: $CHANDRA_PYTHON" >&2
    exit 1
fi

nvidia-smi
"$CHANDRA_PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "$MODEL_ID" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 18000 \
    --max-num-seqs "${MAX_NUM_SEQS:-1}" \
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-4096}" \
    --enable-prefix-caching \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' \
    --mm-processor-kwargs '{"min_pixels": 3136, "max_pixels": 6291456}' \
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

for _ in $(seq 1 360)
do
    if curl -fsS --noproxy '*' "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
        printf '%s\t%s\n' "${HOSTNAME}:$PORT" "$SLURM_JOB_ID" \
            > "$SERVICE_FOLDER/endpoint.ready.tmp"
        mv -- "$SERVICE_FOLDER/endpoint.ready.tmp" "$READY_FILE"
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
