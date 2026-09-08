#!/bin/bash -l

#SBATCH --job-name=chandra-service
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%j.err
#SBATCH --partition=gpu_a100
#SBATCH --account=ssc_dsai__gpu_a100
#SBATCH --time=7-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04_nvidia_580"

set -euo pipefail
umask 0077

for name in PROJECT_ROOT SERVICE_SESSION_ROOT SERVICE_SLOT PROJECT_COMMIT
do
    [[ -n "${!name:-}" ]] || { echo "$name was not supplied" >&2; exit 2; }
done
[[ "$SERVICE_SLOT" =~ ^[0-3]$ ]] || { echo "SERVICE_SLOT must be 0 through 3" >&2; exit 2; }

source "$HOME/shared_cache_env.sh"
model_id="${CHANDRA_MODEL_ID:-datalab-to/chandra-ocr-2}"
model_python="${CHANDRA_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2/bin/python}"
port=$((8000 + SERVICE_SLOT))
session_tool="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/service_session.py"
queue_tool="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/gpu_task_queue.py"
generation=0
server_restarts=0
active_binding=0
server_started_epoch=0
gpu_uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n '1p')"
host="${HOSTNAME:?HOSTNAME is unavailable}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT="${SLURM_CPUS_PER_TASK:-8}"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}$host,127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

write_record() {
    local path="$1" status="$2" detail="$3"
    python3 - "$path" "$status" "$detail" <<'PY'
import json, os, sys, time
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "status": sys.argv[2], "detail": sys.argv[3],
    "job_id": os.environ["SLURM_JOB_ID"], "host": os.environ["HOSTNAME"],
    "gpu_uuid": os.environ["SERVICE_GPU_UUID"],
    "port": int(os.environ["SERVICE_PORT"]),
    "model_id": os.environ["CHANDRA_SERVICE_MODEL"],
    "server_pid": int(os.environ.get("SERVER_PID", "0")),
    "server_started_epoch": int(os.environ.get("SERVER_STARTED_EPOCH", "0")),
    "binding_generation": int(os.environ.get("ACTIVE_BINDING", "0")),
    "recorded_epoch": int(time.time()),
}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
}

export SERVICE_GPU_UUID="$gpu_uuid" SERVICE_PORT="$port" CHANDRA_SERVICE_MODEL="$model_id"
export SERVICE_SLOT
mkdir -m 700 -p "$SERVICE_SESSION_ROOT/slots/$SERVICE_SLOT"

cleanup() {
    status=$?
    trap - EXIT INT TERM
    set +e
    export SERVER_PID="${server_pid:-0}" SERVER_STARTED_EPOCH="$server_started_epoch" ACTIVE_BINDING="$active_binding"
    record="${SLURM_TMPDIR:-/tmp}/chandra-exit-$SLURM_JOB_ID.json"
    write_record "$record" "$([[ $status -eq 0 ]] && echo stopped || echo failed)" "service_exit_$status"
    python3 "$session_tool" exit --root "$SERVICE_SESSION_ROOT" --slot "$SERVICE_SLOT" --generation "$generation" --record "$record"
    kill "${worker_pid:-}" "${metrics_pid:-}" "${server_pid:-}" 2>/dev/null
    wait "${worker_pid:-}" "${metrics_pid:-}" "${server_pid:-}" 2>/dev/null
    exit "$status"
}
trap cleanup EXIT INT TERM

start_server() {
    generation=$((generation + 1))
    generation_root="$SERVICE_SESSION_ROOT/slots/$SERVICE_SLOT/generations/$(printf '%04d' "$generation")"
    mkdir -m 700 -p "$generation_root"
    "$model_python" -m vllm.entrypoints.openai.api_server \
        --model "$model_id" --served-model-name "$model_id" --host 0.0.0.0 \
        --port "$port" --dtype bfloat16 --gpu-memory-utilization 0.85 \
        --max-model-len 18000 --max-num-seqs 4 --enable-prefix-caching \
        --limit-mm-per-prompt '{"image": 1, "video": 0}' \
        > "$generation_root/server.log" 2>&1 &
    server_pid=$!
    server_started_epoch="$(date +%s)"
    for _ in $(seq 1 360); do
        models="$(curl --fail --silent --noproxy '*' --max-time 15 "http://127.0.0.1:$port/v1/models" || true)"
        [[ "$models" == *"$model_id"* ]] && break
        kill -0 "$server_pid" 2>/dev/null || return 1
        sleep 5
    done
    [[ "${models:-}" == *"$model_id"* ]] || return 1
    "$model_python" - "$port" "$model_id" "$generation_root/smoke.json" <<'PY'
import base64, io, json, sys, urllib.request
from pathlib import Path
from PIL import Image
image = io.BytesIO(); Image.new("RGB", (64, 64), "white").save(image, "PNG")
payload = {"model": sys.argv[2], "messages": [{"role": "system", "content": "Read only visible evidence."}, {"role": "user", "content": [{"type": "text", "text": "Describe this test image."}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(image.getvalue()).decode()}}]}], "temperature": 0, "max_tokens": 32}
request = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=300) as response: result = json.loads(response.read())
if not str(result["choices"][0]["message"]["content"]).strip(): raise RuntimeError("empty smoke response")
Path(sys.argv[3]).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
PY
    export SERVER_PID="$server_pid" SERVER_STARTED_EPOCH="$server_started_epoch" ACTIVE_BINDING="$active_binding"
    record="$generation_root/accepted.json"
    write_record "$record" accepted "readiness_and_multimodal_smoke_passed"
    python3 "$session_tool" accept --root "$SERVICE_SESSION_ROOT" --slot "$SERVICE_SLOT" --generation "$generation" --record "$record"
}

while ! start_server; do
    (( server_restarts += 1 ))
    (( server_restarts <= 2 )) || exit 1
done

(
    while kill -0 "$server_pid" 2>/dev/null
    do
        health_tmp="$SERVICE_SESSION_ROOT/health/.slot-$SERVICE_SLOT.json.tmp.$SLURM_JOB_ID"
        gpu_sample="$(nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | sed -n '1p')"
        metrics_ok=false
        curl --fail --silent --noproxy '*' --max-time 10 \
            "http://127.0.0.1:$port/metrics" > /dev/null && metrics_ok=true
        python3 - "$health_tmp" "$gpu_sample" "$metrics_ok" "$generation" <<'PY'
import json, os, sys, time
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "slot": int(os.environ["SERVICE_SLOT"]), "sampled_epoch": int(time.time()),
    "gpu": sys.argv[2], "vllm_metrics_ok": sys.argv[3] == "true",
    "service_generation": int(sys.argv[4]),
}, indent=2) + "\n", encoding="utf-8")
PY
        mv -- "$health_tmp" "$SERVICE_SESSION_ROOT/health/slot-$SERVICE_SLOT.json"
        sleep 15
    done
) & metrics_pid=$!

while [[ ! -f "$SERVICE_SESSION_ROOT/stop" && ! -f "$SERVICE_SESSION_ROOT/abort" ]]
do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        (( server_restarts += 1 ))
        (( server_restarts <= 2 )) || exit 1
        start_server || continue
    fi
    binding="$SERVICE_SESSION_ROOT/active-binding.json"
    if [[ -f "$binding" ]]; then
        mapfile -t values < <(python3 - "$binding" <<'PY'
import json, sys
v=json.load(open(sys.argv[1], encoding="utf-8")); print(v["binding_generation"]); print(v["gpu_queue_root"])
PY
)
        binding_generation="${values[0]}" queue_root="${values[1]}"
        if (( binding_generation > active_binding )); then
            active_binding="$binding_generation"
            deadline=$(( $(date +%s) + 604000 ))
            python3 "$queue_tool" worker --queue-root "$queue_root" --cluster gpsc7 \
                --gpu-target a100 --slurm-job-id "$SLURM_JOB_ID" \
                --slurm-array-task-id "$SERVICE_SLOT" \
                --worker-id "chandra-slot-$SERVICE_SLOT-binding-$active_binding" \
                --max-tasks 1000000 --idle-seconds 30 --worker-deadline-epoch "$deadline" \
                --model-id "$model_id" --model-kind chandra \
                --model-endpoint "http://127.0.0.1:$port/v1/chat/completions" \
                --service-identity "$SLURM_JOB_ID:$SERVICE_SLOT:$generation:$gpu_uuid"
            export SERVER_PID="$server_pid" SERVER_STARTED_EPOCH="$server_started_epoch" ACTIVE_BINDING="$active_binding"
            record="${SLURM_TMPDIR:-/tmp}/chandra-detach-$SLURM_JOB_ID-$active_binding.json"
            write_record "$record" detached "queue_complete"
            python3 "$session_tool" detach --root "$SERVICE_SESSION_ROOT" --slot "$SERVICE_SLOT" --generation "$active_binding" --record "$record"
        fi
    fi
    sleep 5
done
