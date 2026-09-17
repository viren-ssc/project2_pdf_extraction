#!/bin/bash -l

set -euo pipefail

: "${MODEL_KIND:?MODEL_KIND must be chandra or granite}"

if [[ -n "${MODEL_ENDPOINT_FILE:-}" ]]; then
    MODEL_ENDPOINT="$(sed -n "$(( ${SLURM_ARRAY_TASK_ID:-0} + 1 ))p" \
        "$MODEL_ENDPOINT_FILE" | awk '{print $1}')"
fi
: "${MODEL_ENDPOINT:?MODEL_ENDPOINT or MODEL_ENDPOINT_FILE was not supplied}"

PROJECT_ROOT="${PROJECT_ROOT:-/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction}"
PIPELINE_FOLDER="$PROJECT_ROOT/scripts/text-extraction/document-routing/final"
MODEL_HOST="${MODEL_ENDPOINT%%:*}"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}$MODEL_HOST,127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
# vLLM endpoints are cluster-local. Proxying these requests produces HTTP
# tunnel failures and can send image payloads outside the compute fabric.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

if [[ ",${NO_PROXY}," != *",${MODEL_HOST},"* || \
      ",${NO_PROXY}," != *",127.0.0.1,"* || \
      ",${NO_PROXY}," != *",localhost,"* ]]; then
    echo "NO_PROXY does not cover the model endpoint and local health paths." >&2
    exit 1
fi

if ! curl --fail --silent --show-error --noproxy '*' --max-time 15 \
    "http://$MODEL_ENDPOINT/health" > /dev/null; then
    echo "Model endpoint health check failed: $MODEL_ENDPOINT" >&2
    exit 1
fi

if [[ -n "${GPU_QUEUE_ROOT:-}" ]]; then
    : "${WORKER_CLUSTER:?WORKER_CLUSTER was not supplied}"
    : "${GPU_WORKER_MAX_TASKS:?GPU_WORKER_MAX_TASKS was not supplied}"
    : "${GPU_WORKER_IDLE_SECONDS:?GPU_WORKER_IDLE_SECONDS was not supplied}"
    MODEL_CLIENT_CONCURRENCY="${MODEL_CLIENT_CONCURRENCY:-1}"
    [[ "$MODEL_CLIENT_CONCURRENCY" =~ ^([1-9]|[12][0-9]|3[0-2])$ ]] || {
        echo "MODEL_CLIENT_CONCURRENCY must be from 1 to 32." >&2
        exit 2
    }
    ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
    WORKER_ID="${WORKER_ID:-${WORKER_CLUSTER}-${MODEL_KIND}-${SLURM_JOB_ID}-${ARRAY_TASK_ID}}"
    DEADLINE="${GPU_WORKER_DEADLINE_EPOCH:-$(( $(date +%s) + ${GPU_WORKER_LIFETIME_SECONDS:-85800} ))}"
    worker_arguments=(
        --queue-root "$GPU_QUEUE_ROOT"
        --cluster "$WORKER_CLUSTER"
        --gpu-target a100
        --slurm-job-id "$SLURM_JOB_ID"
        --slurm-array-task-id "$ARRAY_TASK_ID"
        --max-tasks "$GPU_WORKER_MAX_TASKS"
        --idle-seconds "$GPU_WORKER_IDLE_SECONDS"
        --worker-deadline-epoch "$DEADLINE"
        --model-kind "$MODEL_KIND"
    )
    if [[ -n "${SERVICE_IDENTITY:-}" ]]; then
        worker_arguments+=(--service-identity "$SERVICE_IDENTITY")
    fi
    if [[ -n "${SERVICE_MODEL_REVISION:-}" ]]; then
        worker_arguments+=(--model-revision "$SERVICE_MODEL_REVISION")
    fi
    if [[ -n "${SERVICE_GPU_UUID:-}" ]]; then
        worker_arguments+=(--gpu-uuid "$SERVICE_GPU_UUID")
    fi
    if [[ -n "${SERVICE_GENERATION:-}" ]]; then
        worker_arguments+=(--service-generation "$SERVICE_GENERATION")
    fi
    if [[ -n "${SERVICE_LAYOUT:-}" ]]; then
        worker_arguments+=(--service-layout "$SERVICE_LAYOUT")
    fi
    if [[ "$MODEL_KIND" == "chandra" ]]; then
        worker_arguments+=(
            --model-id "${CHANDRA_MODEL_ID:-datalab-to/chandra-ocr-2}"
            --model-endpoint "http://$MODEL_ENDPOINT/v1/chat/completions"
        )
        MODEL_PYTHON="${CHANDRA_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2/bin/python}"
    else
        MODEL_PYTHON="${GRANITE_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-granite-v100/bin/python}"
        worker_arguments+=(
            --model-id "${GRANITE_MODEL_ID:-ibm-granite/granite-vision-4.1-4b}"
            --model-endpoint "http://$MODEL_ENDPOINT/v1/chat/completions"
        )
    fi
    active_pids=()
    stop_callers() {
        local caller_pid
        trap - EXIT INT TERM
        for caller_pid in "${active_pids[@]}"; do
            kill "$caller_pid" 2>/dev/null || true
        done
        for caller_pid in "${active_pids[@]}"; do
            wait "$caller_pid" 2>/dev/null || true
        done
    }
    trap 'stop_callers; exit 130' INT
    trap 'stop_callers; exit 143' TERM
    trap stop_callers EXIT
    for (( caller_index=0; caller_index<MODEL_CLIENT_CONCURRENCY; caller_index++ ))
    do
        "$MODEL_PYTHON" "$PIPELINE_FOLDER/gpu_task_queue.py" worker \
            "${worker_arguments[@]}" \
            --worker-id "$WORKER_ID-caller-$caller_index" \
            --client-concurrency "$MODEL_CLIENT_CONCURRENCY" \
            --caller-index "$caller_index" &
        active_pids+=("$!")
    done
    caller_status=0
    while (( ${#active_pids[@]} > 0 )); do
        finished_pid=""
        if wait -n -p finished_pid "${active_pids[@]}"; then
            caller_status=0
        else
            caller_status=$?
        fi
        remaining_pids=()
        for caller_pid in "${active_pids[@]}"; do
            if [[ "$caller_pid" != "$finished_pid" ]]; then
                remaining_pids+=("$caller_pid")
            fi
        done
        active_pids=("${remaining_pids[@]}")
        if (( caller_status != 0 )); then
            stop_callers
            exit "$caller_status"
        fi
    done
    trap - EXIT INT TERM
    exit "$caller_status"
fi

: "${TASKS_JSONL:?TASKS_JSONL was not supplied}"
: "${RUN_FOLDER:?RUN_FOLDER was not supplied}"

case "$MODEL_KIND" in
    chandra)
        MODEL_PYTHON="${CHANDRA_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2/bin/python}"
        MODEL_ID="${CHANDRA_MODEL_ID:-datalab-to/chandra-ocr-2}"
        "$MODEL_PYTHON" "$PIPELINE_FOLDER/chandra_worker.py" \
            --tasks-jsonl "$TASKS_JSONL" \
            --trusted-run "$RUN_FOLDER" \
            --endpoint "http://$MODEL_ENDPOINT/v1/chat/completions" \
            --model-id "$MODEL_ID"
        ;;
    granite)
        MODEL_PYTHON="${GRANITE_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-qwen3-vl/bin/python}"
        MODEL_ID="${GRANITE_MODEL_ID:-ibm-granite/granite-vision-4.1-4b}"
        "$MODEL_PYTHON" "$PIPELINE_FOLDER/pipeline.py" granite-service \
            --tasks-jsonl "$TASKS_JSONL" \
            --trusted-output-root "$(dirname -- "$RUN_FOLDER")" \
            --endpoint "http://$MODEL_ENDPOINT/v1/chat/completions" \
            --model-id "$MODEL_ID"
        ;;
    *)
        echo "Unsupported model kind: $MODEL_KIND" >&2
        exit 2
        ;;
esac
