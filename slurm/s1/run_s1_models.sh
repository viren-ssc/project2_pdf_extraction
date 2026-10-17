#!/bin/bash -l
#SBATCH --job-name=s1-models
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/s1/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/s1/%x-%j.err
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

# Start one local vLLM service (MODEL_KIND=chandra|granite) with the existing
# service script, then process the batched tasks of every listed unit.

set -euo pipefail
umask 0077
: "${S1_ROOT:?S1_ROOT was not supplied}"
: "${UNITS_FILE:?UNITS_FILE was not supplied}"
: "${MODEL_KIND:?MODEL_KIND must be chandra or granite}"
PROJECT_ROOT="${PROJECT_ROOT:-/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction}"
CLI="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/warc_pipeline.py"
export SERVICE_ROOT="$S1_ROOT/services/$MODEL_KIND-$SLURM_JOB_ID"
case "$MODEL_KIND" in
    chandra)
        SERVICE_SCRIPT="$PROJECT_ROOT/slurm/final/run_chandra_vllm.sh"
        CLIENT_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2/bin/python"
        MODEL_ID="${CHANDRA_MODEL_ID:-datalab-to/chandra-ocr-2}"
        endpoint_concurrency="${CHANDRA_ENDPOINT_CONCURRENCY:-${CLIENT_CONCURRENCY:-1}}" ;;
    granite)
        SERVICE_SCRIPT="$PROJECT_ROOT/slurm/final/run_granite_vllm.sh"
        CLIENT_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-qwen3-vl/bin/python"
        MODEL_ID="${GRANITE_MODEL_ID:-ibm-granite/granite-vision-4.1-4b}"
        endpoint_concurrency="${GRANITE_ENDPOINT_CONCURRENCY:-${CLIENT_CONCURRENCY:-1}}" ;;
    *) echo "MODEL_KIND must be chandra or granite" >&2; exit 2 ;;
esac

export MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
# Several model jobs can share one GPU node; a fixed port would let a client
# reach another job's server. vLLM also binds nearby ports, so space them.
export VLLM_PORT="${VLLM_PORT:-$((20000 + (SLURM_JOB_ID % 4000) * 10))}"
bash "$SERVICE_SCRIPT" &
service_pid=$!
trap 'kill "$service_pid" 2>/dev/null || true; wait "$service_pid" 2>/dev/null || true' EXIT

ready="$SERVICE_ROOT/replica-0/endpoint.ready"
for _ in $(seq 1 720)
do
    [[ -f "$ready" ]] && break
    kill -0 "$service_pid" 2>/dev/null || { echo "Model service exited before readiness" >&2; exit 1; }
    sleep 5
done
[[ -f "$ready" ]] || { echo "Model service readiness timed out" >&2; exit 1; }

export PYTHONDONTWRITEBYTECODE=1 NO_PROXY="127.0.0.1,localhost,${HOSTNAME}" no_proxy="127.0.0.1,localhost,${HOSTNAME}"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
mapfile -t units < "$UNITS_FILE"
"$CLIENT_PYTHON" "$CLI" --root "$S1_ROOT" models --kind "$MODEL_KIND" --unit "${units[@]}" \
    --endpoint "$ready" --model-id "$MODEL_ID" --concurrency "$endpoint_concurrency" ${MODEL_ARGS:-}
