#!/bin/bash -l
#SBATCH --job-name=s1-refill
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

# One bounded, resubmittable lane. Submit existing GPU servers separately;
# model lanes reconnect to them and never start/reload/stop those servers.
set -euo pipefail
source "$HOME/shared_cache_env.sh"
umask 0077
: "${S1_ROOT:?S1_ROOT is required}"
: "${REFILL_ROLE:?REFILL_ROLE must be cpu, models or downstream}"
: "${REFILL_BUDGET_SECONDS:?Supply a budget shorter than the Slurm allocation}"
PROJECT_ROOT="${PROJECT_ROOT:-/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction}"
RAG_PYTHON=/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python
REFILL="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/pipeline_refill.py"
args=(--root "$S1_ROOT" --role "$REFILL_ROLE" --budget-seconds "$REFILL_BUDGET_SECONDS"
      --interval "${REFILL_INTERVAL_SECONDS:-1}" --max-passes "${REFILL_MAX_PASSES:-1000}")
if [[ -n "${MODEL_SERVICES_ROOT:-}" ]]; then
    args+=(--service-root "$MODEL_SERVICES_ROOT")
fi
client_python="$RAG_PYTHON"
case "$REFILL_ROLE" in
    cpu) args+=(--workers "${EXTRACT_WORKERS:-24}") ;;
    downstream) ;;
    models)
        : "${MODEL_KIND:?MODEL_KIND must be chandra or granite}"
        : "${SERVICE_ROOT:?Supply the existing resident service root}"
        replica="${MODEL_REPLICA:-${SLURM_ARRAY_TASK_ID:-0}}"
        args+=(--kind "$MODEL_KIND")
        if [[ -n "${MODEL_SERVICES_ROOT:-}" ]]; then
            args+=(--replica "$replica")
        else
            args+=(--endpoint "$SERVICE_ROOT/replica-$replica/endpoint.ready")
        fi
        case "$MODEL_KIND" in
            chandra)
                client_python=/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2/bin/python
                args+=(--model-id "${CHANDRA_MODEL_ID:-datalab-to/chandra-ocr-2}"
                        --chandra-concurrency "${CHANDRA_ENDPOINT_CONCURRENCY:-1}") ;;
            granite)
                client_python=/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-qwen3-vl/bin/python
                args+=(--model-id "${GRANITE_MODEL_ID:-ibm-granite/granite-vision-4.1-4b}"
                        --granite-concurrency "${GRANITE_ENDPOINT_CONCURRENCY:-1}") ;;
            *) echo 'MODEL_KIND must be chandra or granite' >&2; exit 2 ;;
        esac
        export NO_PROXY='*' no_proxy='*'
        unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
        ;;
    *) echo 'Unknown REFILL_ROLE' >&2; exit 2 ;;
esac
if [[ -n "${UNITS_FILE:-}" ]]; then
    mapfile -t units < "$UNITS_FILE"
    ((${#units[@]})) || { echo 'UNITS_FILE is empty' >&2; exit 2; }
    args+=(--unit "${units[@]}")
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
exec "$client_python" "$REFILL" "${args[@]}"
