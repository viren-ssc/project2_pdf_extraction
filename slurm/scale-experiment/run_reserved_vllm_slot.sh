#!/bin/bash -l

set -euo pipefail
umask 0077

for name in PROJECT_ROOT GPU_QUEUE_ROOT SERVICE_SESSION_ROOT RESERVED_ALLOCATION_ID \
    SERVICE_SLOT MODEL_KIND MODEL_PORT SERVICE_GENERATION
do
    [[ -n "${!name:-}" ]] || { echo "$name was not supplied" >&2; exit 2; }
done

if [[ "$MODEL_KIND" != granite && "$MODEL_KIND" != chandra ]]; then
    echo "MODEL_KIND must be granite or chandra." >&2
    exit 2
fi

source "$HOME/shared_cache_env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT="${SLURM_CPUS_PER_TASK:-8}"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}${HOSTNAME},127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

slot_root="$SERVICE_SESSION_ROOT/slots/$SERVICE_SLOT"
generation_root="$slot_root/generations/$SERVICE_GENERATION"
ready_file="$slot_root/endpoint.ready.json"
mkdir -m 700 -p "$generation_root" "$SERVICE_SESSION_ROOT/telemetry"
export TMPDIR="${SLURM_TMPDIR:-/gpfs/fs7/ssc/ssc_dsai/.cache/tmp}/reserved-vllm-$RESERVED_ALLOCATION_ID-$SERVICE_SLOT-$SERVICE_GENERATION"
mkdir -m 700 -p "$TMPDIR"

gpu_uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n '1p')"
[[ "$gpu_uuid" == GPU-* ]] || { echo "No visible NVIDIA GPU UUID." >&2; exit 1; }
host="${HOSTNAME:?HOSTNAME is unavailable}"
step_id="${SLURM_STEP_ID:-unknown}"
replica="${SERVICE_REPLICA:-0}"
identity="$RESERVED_ALLOCATION_ID:$SERVICE_SLOT:$MODEL_KIND:$replica:$SERVICE_GENERATION:$host:$MODEL_PORT:$step_id"

if [[ "$MODEL_KIND" == granite ]]; then
    model_id="${GRANITE_MODEL_ID:-ibm-granite/granite-vision-4.1-4b}"
    model_python="${GRANITE_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-qwen3-vl/bin/python}"
    model_extra=(--limit-mm-per-prompt '{"image": 1, "video": 0}')
else
    model_id="${CHANDRA_MODEL_ID:-datalab-to/chandra-ocr-2}"
    model_python="${CHANDRA_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2/bin/python}"
    model_extra=(--max-model-len 18000 --limit-mm-per-prompt '{"image": 1, "video": 0}')
fi
[[ -x "$model_python" ]] || { echo "Model Python is missing: $model_python" >&2; exit 1; }

cleanup() {
    original_exit="$?"
    trap - EXIT INT TERM
    set +e
    if [[ -f "$ready_file" ]] && grep -Fq "\"generation\": \"$SERVICE_GENERATION\"" "$ready_file"; then
        rm -f -- "$ready_file"
    fi
    kill "${worker_pid:-}" "${metrics_pid:-}" "${prometheus_pid:-}" \
        "${server_pid:-}" 2>/dev/null
    wait "${worker_pid:-}" "${metrics_pid:-}" "${prometheus_pid:-}" \
        "${server_pid:-}" 2>/dev/null
    exit "$original_exit"
}
trap cleanup EXIT INT TERM

"$model_python" -m vllm.entrypoints.openai.api_server \
    --model "$model_id" --served-model-name "$model_id" --host 0.0.0.0 \
    --port "$MODEL_PORT" --dtype bfloat16 --gpu-memory-utilization 0.85 \
    --max-num-seqs 4 --enable-prefix-caching "${model_extra[@]}" \
    > "$generation_root/server.log" 2>&1 &
server_pid=$!

for _ in $(seq 1 360)
do
    models="$(curl --fail --silent --show-error --noproxy '*' --max-time 15 \
        "http://127.0.0.1:$MODEL_PORT/v1/models" || true)"
    if [[ "$models" == *"$model_id"* ]]; then break; fi
    kill -0 "$server_pid" 2>/dev/null || { echo "vLLM exited before readiness." >&2; exit 1; }
    sleep 5
done
[[ "$models" == *"$model_id"* ]] || { echo "vLLM readiness timed out." >&2; exit 1; }

"$model_python" - "$MODEL_PORT" "$model_id" \
    "$generation_root/smoke_request.json" <<'PY'
import base64, io, json, sys, time, urllib.request
from pathlib import Path
from PIL import Image

buffer = io.BytesIO()
Image.new("RGB", (64, 64), "white").save(buffer, format="PNG")
payload = {
    "model": sys.argv[2],
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Briefly identify this blank test image."},
        {"type": "image_url", "image_url": {"url":
            "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}},
    ]}],
    "temperature": 0,
    "max_tokens": 32,
}
started = time.time()
request = urllib.request.Request(
    f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
    request, timeout=300
) as response:
    result = json.loads(response.read().decode())
content = result["choices"][0]["message"]["content"]
if not str(content).strip():
    raise RuntimeError("Smoke request returned empty content")
Path(sys.argv[3]).write_text(json.dumps({
    "status": "success", "model_id": sys.argv[2],
    "started_epoch": started, "ended_epoch": time.time(),
    "finish_reason": result["choices"][0].get("finish_reason"),
    "usage": result.get("usage", {}),
}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY

marker_tmp="$slot_root/endpoint.ready.json.tmp.$SERVICE_GENERATION"
python3 - "$marker_tmp" <<PY
import json
from pathlib import Path
Path("$marker_tmp").write_text(json.dumps({
    "allocation_id": "$RESERVED_ALLOCATION_ID", "slot": "$SERVICE_SLOT",
    "model": "$MODEL_KIND", "model_id": "$model_id", "replica": $replica,
    "generation": "$SERVICE_GENERATION", "host": "$host", "port": $MODEL_PORT,
    "step_id": "$step_id", "gpu_uuid": "$gpu_uuid", "identity": "$identity",
}) + "\n", encoding="utf-8")
PY
mv -- "$marker_tmp" "$ready_file"

accept_file="$SERVICE_SESSION_ROOT/services.accepted"
while [[ ! -f "$accept_file" ]]
do
    kill -0 "$server_pid" 2>/dev/null || exit 1
    sleep 1
done

(
    while kill -0 "$server_pid" 2>/dev/null
    do
        timestamp="$(date +%s)"
        nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
            --format=csv,noheader,nounits | sed "s/^/$timestamp,$identity,/" \
            >> "$SERVICE_SESSION_ROOT/telemetry/gpu-$SERVICE_SLOT.csv"
        sleep 10
    done
) & metrics_pid=$!
(
    while kill -0 "$server_pid" 2>/dev/null
    do
        curl --fail --silent --noproxy '*' --max-time 10 \
            "http://127.0.0.1:$MODEL_PORT/metrics" \
            | awk -v sampled_epoch="$(date +%s)" \
                '!/^#/ {print sampled_epoch " " $0}' \
            >> "$SERVICE_SESSION_ROOT/telemetry/vllm-$SERVICE_SLOT.prom.tsv"
        sleep 15
    done
) & prometheus_pid=$!

MODEL_KIND="$MODEL_KIND" MODEL_ENDPOINT="$host:$MODEL_PORT" \
WORKER_CLUSTER=gpsc7 SLURM_JOB_ID="$RESERVED_ALLOCATION_ID" \
SLURM_ARRAY_TASK_ID="$SERVICE_SLOT" GPU_WORKER_MAX_TASKS=1000000 \
GPU_WORKER_IDLE_SECONDS=30 GPU_WORKER_LIFETIME_SECONDS=2147483647 \
SERVICE_IDENTITY="$identity" \
    bash "$PROJECT_ROOT/slurm/final/run_model_queue_worker.sh" &
worker_pid=$!
wait "$worker_pid"
kill -0 "$metrics_pid" 2>/dev/null || {
    echo "GPU telemetry sampler stopped unexpectedly." >&2; exit 1;
}
kill -0 "$prometheus_pid" 2>/dev/null || {
    echo "vLLM telemetry sampler stopped unexpectedly." >&2; exit 1;
}
