#!/bin/bash -l

set -euo pipefail

: "${MODEL_KIND:?MODEL_KIND must be chandra or granite}"
: "${MODEL_ENDPOINT:?MODEL_ENDPOINT was not supplied}"

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
PIPELINE_FOLDER="$PROJECT_ROOT/scripts/text-extraction/document-routing/final"

if [[ -n "${GPU_QUEUE_ROOT:-}" ]]; then
    : "${WORKER_CLUSTER:?WORKER_CLUSTER was not supplied}"
    : "${GPU_WORKER_MAX_TASKS:?GPU_WORKER_MAX_TASKS was not supplied}"
    : "${GPU_WORKER_IDLE_SECONDS:?GPU_WORKER_IDLE_SECONDS was not supplied}"
    ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
    WORKER_ID="${WORKER_CLUSTER}-${MODEL_KIND}-${SLURM_JOB_ID}-${ARRAY_TASK_ID}"
    DEADLINE="$(( $(date +%s) + ${GPU_WORKER_LIFETIME_SECONDS:-85800} ))"
    worker_arguments=(
        --queue-root "$GPU_QUEUE_ROOT"
        --cluster "$WORKER_CLUSTER"
        --gpu-target a100
        --slurm-job-id "$SLURM_JOB_ID"
        --slurm-array-task-id "$ARRAY_TASK_ID"
        --worker-id "$WORKER_ID"
        --max-tasks "$GPU_WORKER_MAX_TASKS"
        --idle-seconds "$GPU_WORKER_IDLE_SECONDS"
        --worker-deadline-epoch "$DEADLINE"
        --model-kind "$MODEL_KIND"
    )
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
    "$MODEL_PYTHON" "$PIPELINE_FOLDER/gpu_task_queue.py" worker \
        "${worker_arguments[@]}"
    exit 0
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
