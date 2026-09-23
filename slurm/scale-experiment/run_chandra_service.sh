#!/bin/bash -l

#SBATCH --job-name=vision-service
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%j.err
#SBATCH --partition=gpu_a100
#SBATCH --account=ssc_dsai__gpu_a100
#SBATCH --time=7-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu24.04"

set -euo pipefail
umask 0077

for name in PROJECT_ROOT SERVICE_SESSION_ROOT SERVICE_SLOT SERVICE_MODEL_KIND \
    PROJECT_COMMIT SLURM_JOB_ID CHANDRA_CLIENT_CONCURRENCY \
    GRANITE_CLIENT_CONCURRENCY VISION_GPU_MEMORY_UTILIZATION \
    VISION_MAX_NUM_SEQS
do
    [[ -n "${!name:-}" ]] || { echo "$name was not supplied" >&2; exit 2; }
done
[[ "$SERVICE_SLOT" =~ ^[0-7]$ ]] || { echo "SERVICE_SLOT must be from 0 to 7" >&2; exit 2; }

source "$HOME/shared_cache_env.sh"
model_cache="${HF_HUB_CACHE:-${HF_HOME:?HF_HOME is unavailable}/hub}"
configure_model() {
    SERVICE_MODEL_KIND="$1"
    if [[ "$SERVICE_MODEL_KIND" == "chandra" ]]; then
        model_id="${CHANDRA_MODEL_ID:-datalab-to/chandra-ocr-2}"
        model_revision="${CHANDRA_MODEL_REVISION:-af93b47dba1b47b6640c86ccf487ed2260ab9a09}"
        model_python="${CHANDRA_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2/bin/python}"
        client_concurrency="$CHANDRA_CLIENT_CONCURRENCY"
    elif [[ "$SERVICE_MODEL_KIND" == "granite" ]]; then
        model_id="${GRANITE_MODEL_ID:-ibm-granite/granite-vision-4.1-4b}"
        model_revision="${GRANITE_MODEL_REVISION:-}"
        model_python="${GRANITE_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-qwen3-vl/bin/python}"
        client_concurrency="$GRANITE_CLIENT_CONCURRENCY"
    else
        echo "Unsupported service model kind: $SERVICE_MODEL_KIND" >&2
        return 1
    fi
    [[ "$client_concurrency" =~ ^([1-9]|[12][0-9]|3[0-2])$ ]] || {
        echo "Client concurrency must be from 1 to 32" >&2
        return 1
    }
    [[ -x "$model_python" ]] || {
        echo "Vision model Python is missing: $model_python" >&2
        return 1
    }
    model_repo_cache="models--${model_id//\//--}"
    if [[ -n "$model_revision" ]]; then
        model_path="$model_cache/$model_repo_cache/snapshots/$model_revision"
    else
        model_path="$("$model_python" - "$model_id" <<'PY'
import sys
from huggingface_hub import snapshot_download

print(snapshot_download(repo_id=sys.argv[1], local_files_only=True))
PY
)"
        model_revision="$(basename -- "$model_path")"
    fi
    [[ -f "$model_path/config.json" ]] || {
        echo "Vision model snapshot is missing: $model_path" >&2
        return 1
    }
    export SERVICE_MODEL_KIND SERVICE_MODEL_ID="$model_id"
    export SERVICE_MODEL_REVISION="$model_revision" SERVICE_MODEL_PATH="$model_path"
}
configure_model "$SERVICE_MODEL_KIND"
session_tool="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/service_session.py"
model_queue_worker="$PROJECT_ROOT/slurm/final/run_model_queue_worker.sh"
generation="$(python3 - "$SERVICE_SESSION_ROOT" "$SERVICE_SLOT" <<'PY'
import re
import sys
from pathlib import Path

root = Path(sys.argv[1]) / "accepted"
slot = int(sys.argv[2])
pattern = re.compile(rf"slot-{slot}-generation-(\d{{4}})\.json")
generations = [
    int(match.group(1))
    for path in root.glob(f"slot-{slot}-generation-*.json")
    if (match := pattern.fullmatch(path.name))
]
print(max(generations, default=0))
PY
)"
accepted_generation=0
accepted_server_pid=0
accepted_server_started_epoch=0
server_restarts=0
active_binding=0
server_started_epoch=0
gpu_uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n '1p')"
host="${HOSTNAME:?HOSTNAME is unavailable}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export HF_HUB_DISABLE_TELEMETRY=1
export VLLM_USE_FLASHINFER_SAMPLER=0
# Concurrent services must not write the same torch.compile cache entries.
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache/vllm/vib000/jobs/$SLURM_JOB_ID}"
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TMPDIR="${SLURM_TMPDIR:-/fs/vnas_Hssc/dsai/vib000/.tmp/vision-service-$SLURM_JOB_ID}"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}$host,127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
mkdir -m 700 -p "$VLLM_CACHE_ROOT" "$TMPDIR"

select_service_port() {
    # Fixed ports collide when independent one-GPU jobs share an A100 node.
    # Seed the search by the Slurm job ID and verify availability before launch.
    "$model_python" - "$SLURM_JOB_ID" <<'PY'
import socket
import sys

first = 10_000 + int(sys.argv[1]) % 20_000
for offset in range(200):
    port = 10_000 + (first - 10_000 + offset) % 20_000
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as candidate:
        try:
            candidate.bind(("127.0.0.1", port))
        except OSError:
            continue
    print(port)
    raise SystemExit(0)
raise SystemExit("No available vision service port in the bounded search range")
PY
}

port="$(select_service_port)"
[[ "$port" =~ ^[0-9]+$ ]] || {
    echo "Could not select a vision service port" >&2
    exit 1
}
echo "Vision service kind=$SERVICE_MODEL_KIND slot=$SERVICE_SLOT job=$SLURM_JOB_ID host=$host gpu=$gpu_uuid port=$port"

response_has_model() {
    local response="$1"
    printf '%s' "$response" | "$model_python" -c \
        'import json,sys; value=json.load(sys.stdin); expected=sys.argv[1]; ids={item.get("id") for item in value.get("data", [])}; raise SystemExit(0 if expected in ids else 1)' \
        "$model_id"
}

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
    "model_kind": os.environ["SERVICE_MODEL_KIND"],
    "model_id": os.environ["SERVICE_MODEL_ID"],
    "model_revision": os.environ["SERVICE_MODEL_REVISION"],
    "model_path": os.environ["SERVICE_MODEL_PATH"],
    "client_concurrency": int(os.environ["SERVICE_CLIENT_CONCURRENCY"]),
    "gpu_memory_utilization": float(os.environ["VISION_GPU_MEMORY_UTILIZATION"]),
    "max_num_seqs": int(os.environ["VISION_MAX_NUM_SEQS"]),
    "server_pid": int(os.environ.get("SERVER_PID", "0")),
    "server_started_epoch": int(os.environ.get("SERVER_STARTED_EPOCH", "0")),
    "binding_generation": int(os.environ.get("ACTIVE_BINDING", "0")),
    "recorded_epoch": int(time.time()),
}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
}

export SERVICE_GPU_UUID="$gpu_uuid" SERVICE_PORT="$port"
export SERVICE_CLIENT_CONCURRENCY="$client_concurrency"
export SERVICE_SLOT SERVICE_MODEL_KIND
mkdir -m 700 -p "$SERVICE_SESSION_ROOT/slots/$SERVICE_SLOT"

terminate_process() {
    local pid="${1:-}" group="${2:-0}" grace_seconds="${3:-10}"
    local deadline target
    [[ "$pid" =~ ^[1-9][0-9]*$ ]] || return 0
    target="$pid"
    [[ "$group" == "1" ]] && target="-$pid"
    kill -0 -- "$target" 2>/dev/null || {
        wait "$pid" 2>/dev/null || true
        return 0
    }
    if [[ "$group" == "1" ]]; then
        kill -TERM -- "-$pid" 2>/dev/null || \
            kill -TERM "$pid" 2>/dev/null || true
    else
        kill -TERM "$pid" 2>/dev/null || true
    fi
    deadline=$(( $(date +%s) + grace_seconds ))
    while kill -0 -- "$target" 2>/dev/null && (( $(date +%s) < deadline )); do
        sleep 1
    done
    if kill -0 -- "$target" 2>/dev/null; then
        if [[ "$group" == "1" ]]; then
            kill -KILL -- "-$pid" 2>/dev/null || \
                kill -KILL "$pid" 2>/dev/null || true
        else
            kill -KILL "$pid" 2>/dev/null || true
        fi
    fi
    wait "$pid" 2>/dev/null || true
}

report_server_failure() {
    local reason="$1"
    echo "$SERVICE_MODEL_KIND vLLM generation $generation failed: $reason" >&2
    if [[ -f "$generation_root/server.log" ]]; then
        tail -n 100 "$generation_root/server.log" >&2 || true
    fi
}

cleanup() {
    status=$?
    trap - EXIT INT TERM
    set +e
    export SERVER_PID="$accepted_server_pid"
    export SERVER_STARTED_EPOCH="$accepted_server_started_epoch"
    export ACTIVE_BINDING="$active_binding"
    record="${SLURM_TMPDIR:-/tmp}/vision-exit-$SLURM_JOB_ID.json"
    write_record "$record" "$([[ $status -eq 0 ]] && echo stopped || echo failed)" "service_exit_$status"
    if (( accepted_generation > 0 )); then
        python3 "$session_tool" exit --root "$SERVICE_SESSION_ROOT" \
            --slot "$SERVICE_SLOT" --generation "$accepted_generation" \
            --record "$record"
    fi
    terminate_process "${worker_pid:-}" 1 10
    terminate_process "${metrics_pid:-}" 0 5
    terminate_process "${server_pid:-}" 1 20
    exit "$status"
}
handle_signal() {
    exit $((128 + $1))
}
trap cleanup EXIT
trap 'handle_signal 2' INT
trap 'handle_signal 15' TERM

validate_task_dependencies() {
    # The queue worker uses this same interpreter. Check task-side imports and
    # transformations before paying the cost of initializing vLLM on the GPU.
    if [[ "$SERVICE_MODEL_KIND" == "chandra" ]]; then
        if "$model_python" - <<'PY'
from PIL import Image
from chandra.model.util import scale_to_fit
from chandra.output import parse_markdown
from chandra.prompts import PROMPT_MAPPING

prompt = str(PROMPT_MAPPING["ocr_layout"])
prepared = scale_to_fit(Image.new("RGB", (64, 64), "white"))
smoke_html = '<div data-bbox="0 0 1000 1000" data-label="Text">smoke</div>'
parsed = str(parse_markdown(smoke_html) or "").strip()
if not prompt.strip() or prepared.width < 1 or prepared.height < 1 or not parsed:
    raise RuntimeError("Chandra task-side import smoke test failed")
PY
        then
            return 0
        fi
    elif "$model_python" - "$PROJECT_ROOT/scripts/text-extraction/document-routing/final/pipeline.py" <<'PY'
import importlib.util
import sys
from pathlib import Path
from PIL import Image

path = Path(sys.argv[1])
# Loading a module by file path does not make its sibling modules importable.
# Pipeline imports text_quality.py, so expose the maintained final directory.
sys.path.insert(0, str(path.parent))
spec = importlib.util.spec_from_file_location("final_pipeline", path)
if spec is None or spec.loader is None:
    raise ImportError(f"Cannot load pipeline module: {path}")
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)
if not pipeline.chart_prompts("en") or not pipeline.photograph_prompt("fr"):
    raise RuntimeError("Granite task-side prompt smoke test failed")
if Image.new("RGB", (8, 8), "white").width != 8:
    raise RuntimeError("Granite task-side image smoke test failed")
PY
    then
        return 0
    fi
    echo "$SERVICE_MODEL_KIND task-side dependencies are unavailable in $model_python" >&2
    return 1
}

start_server() {
    local allow_fenced_start="${1:-0}"
    generation=$((generation + 1))
    generation_root="$SERVICE_SESSION_ROOT/slots/$SERVICE_SLOT/generations/$(printf '%04d' "$generation")"
    mkdir -m 700 -p "$generation_root"
    if [[ -f "$SERVICE_SESSION_ROOT/scale-fence" && "$allow_fenced_start" != "1" ]]; then
        echo "Scale fence prohibits starting vision service generation $generation." >&2
        return 1
    fi
    server_arguments=(
        --max-num-seqs "$VISION_MAX_NUM_SEQS"
        --limit-mm-per-prompt '{"image": 1, "video": 0}'
        --enable-request-id-headers
    )
    if [[ "$SERVICE_MODEL_KIND" == "chandra" ]]; then
        server_arguments+=(
            --max-model-len 18000
            --max-num-batched-tokens 4096
            --enable-prefix-caching
            --mm-processor-kwargs '{"min_pixels": 3136, "max_pixels": 6291456}'
        )
    else
        server_arguments+=(--max-model-len 16384)
    fi
    setsid "$model_python" -m vllm.entrypoints.openai.api_server \
        --model "$model_path" --served-model-name "$model_id" --host 127.0.0.1 \
        --port "$port" --dtype bfloat16 \
        --gpu-memory-utilization "$VISION_GPU_MEMORY_UTILIZATION" \
        "${server_arguments[@]}" \
        > "$generation_root/server.log" 2>&1 &
    server_pid=$!
    server_started_epoch="$(date +%s)"
    for _ in $(seq 1 360); do
        models="$(curl --fail --silent --noproxy '*' --max-time 15 \
            "http://127.0.0.1:$port/v1/models" || true)"
        response_has_model "$models" 2>/dev/null && break
        kill -0 "$server_pid" 2>/dev/null || {
            report_server_failure "server exited before readiness"
            terminate_process "$server_pid" 1 20
            return 1
        }
        sleep 5
    done
    if ! response_has_model "${models:-}" 2>/dev/null; then
        report_server_failure "readiness timed out"
        terminate_process "$server_pid" 1 20
        return 1
    fi
    if ! "$model_python" - "$port" "$model_id" "$generation_root/smoke.json" \
        "$generation_root/health_request.json" <<'PY'
import base64, io, json, sys, urllib.request
from pathlib import Path
from PIL import Image, ImageDraw
test_image = Image.new("RGB", (256, 128), "white")
ImageDraw.Draw(test_image).text((32, 48), "HEALTH CHECK", fill="black")
image = io.BytesIO(); test_image.save(image, "PNG")
payload = {"model": sys.argv[2], "messages": [{"role": "system", "content": "Read only visible evidence."}, {"role": "user", "content": [{"type": "text", "text": "Read the visible text. If it is unclear, reply OK."}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(image.getvalue()).decode()}}]}], "temperature": 0, "max_tokens": 32}
health_payload = {**payload, "max_tokens": 16}
Path(sys.argv[4]).write_text(json.dumps(health_payload), encoding="utf-8")
request = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=300) as response: result = json.loads(response.read())
if not str(result["choices"][0]["message"]["content"]).strip(): raise RuntimeError("empty smoke response")
Path(sys.argv[3]).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
PY
    then
        report_server_failure "multimodal smoke request failed"
        terminate_process "$server_pid" 1 20
        return 1
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        report_server_failure "server exited after the smoke request"
        terminate_process "$server_pid" 1 20
        return 1
    fi
    if [[ -f "$SERVICE_SESSION_ROOT/scale-fence" && "$allow_fenced_start" != "1" ]]; then
        report_server_failure "scale fence appeared during startup"
        terminate_process "$server_pid" 1 20
        return 1
    fi
    export SERVER_PID="$server_pid" SERVER_STARTED_EPOCH="$server_started_epoch" ACTIVE_BINDING="$active_binding"
    record="$generation_root/accepted.json"
    write_record "$record" accepted "readiness_task_imports_and_multimodal_smoke_passed"
    if ! python3 "$session_tool" accept --root "$SERVICE_SESSION_ROOT" \
        --slot "$SERVICE_SLOT" --generation "$generation" --record "$record"
    then
        report_server_failure "acceptance record could not be published"
        terminate_process "$server_pid" 1 20
        return 1
    fi
    if [[ -f "$SERVICE_SESSION_ROOT/scale-fence" && "$allow_fenced_start" != "1" ]]; then
        report_server_failure "scale fence appeared during acceptance"
        terminate_process "$server_pid" 1 20
        return 1
    fi
    accepted_generation="$generation"
    accepted_server_pid="$server_pid"
    accepted_server_started_epoch="$server_started_epoch"
}

start_health_sampler() {
    (
        while kill -0 "$server_pid" 2>/dev/null
        do
            health_tmp="$SERVICE_SESSION_ROOT/health/.slot-$SERVICE_SLOT.json.tmp.$SLURM_JOB_ID"
            gpu_sample="$(nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>&1 | sed -n '1p' || true)"
            metrics_ok=false
            curl --fail --silent --noproxy '*' --max-time 10 \
                "http://127.0.0.1:$port/metrics" > /dev/null && metrics_ok=true
            if ! python3 - "$health_tmp" "$gpu_sample" "$metrics_ok" \
                "$generation" "$port" "$server_pid" "$SERVICE_MODEL_KIND" \
                "$SERVICE_SESSION_ROOT/telemetry/gpu-$SERVICE_SLOT.jsonl" <<'PY'
import json, os, sys, time
from pathlib import Path
sampled_epoch = int(time.time())
health = {
    "slot": int(os.environ["SERVICE_SLOT"]), "sampled_epoch": int(time.time()),
    "gpu": sys.argv[2], "vllm_metrics_ok": sys.argv[3] == "true",
    "service_generation": int(sys.argv[4]),
    "port": int(sys.argv[5]), "server_pid": int(sys.argv[6]),
    "model_kind": sys.argv[7],
}
Path(sys.argv[1]).write_text(json.dumps(health, indent=2) + "\n", encoding="utf-8")
fields = [field.strip() for field in sys.argv[2].split(",")]
telemetry = {
    "sampled_epoch": sampled_epoch,
    "slot": int(os.environ["SERVICE_SLOT"]),
    "service_generation": int(sys.argv[4]),
    "model_kind": sys.argv[7],
    "model_id": os.environ["SERVICE_MODEL_ID"],
    "gpu_uuid": fields[0] if fields else None,
    "utilization_percent": float(fields[1]) if len(fields) > 1 and fields[1].replace(".", "", 1).isdigit() else None,
    "memory_used_mib": float(fields[2]) if len(fields) > 2 and fields[2].replace(".", "", 1).isdigit() else None,
    "memory_total_mib": float(fields[3]) if len(fields) > 3 and fields[3].replace(".", "", 1).isdigit() else None,
    "vllm_metrics_ok": sys.argv[3] == "true",
}
telemetry_path = Path(sys.argv[8])
telemetry_path.parent.mkdir(parents=True, exist_ok=True)
with telemetry_path.open("a", encoding="utf-8") as output:
    output.write(json.dumps(telemetry, ensure_ascii=False, separators=(",", ":")) + "\n")
    output.flush()
    os.fsync(output.fileno())
PY
            then
                echo "Could not write the vision health sample for slot $SERVICE_SLOT" >&2
                sleep 5
                continue
            fi
            if ! mv -- "$health_tmp" "$SERVICE_SESSION_ROOT/health/slot-$SERVICE_SLOT.json"; then
                echo "Could not publish the vision health sample for slot $SERVICE_SLOT" >&2
            fi
            sleep 15
        done
    ) & metrics_pid=$!
}

ensure_health_sampler() {
    if [[ "${metrics_pid:-}" =~ ^[1-9][0-9]*$ ]] && \
       kill -0 "$metrics_pid" 2>/dev/null; then
        return 0
    fi
    wait "${metrics_pid:-}" 2>/dev/null || true
    echo "Restarting the vision health sampler for slot $SERVICE_SLOT" >&2
    start_health_sampler
}

restart_server() {
    if (( active_binding >= 1 )); then
        echo "A bound scale service cannot restart without changing its identity." >&2
        exit 1
    fi
    terminate_process "${metrics_pid:-}" 0 5
    terminate_process "${server_pid:-}" 1 20
    (( server_restarts += 1 ))
    (( server_restarts <= 2 )) || return 1
    start_server || return 1
    start_health_sampler
}

server_healthy() {
    response="$(curl --fail --silent --noproxy '*' --max-time 10 \
        "http://127.0.0.1:$port/v1/models" 2>/dev/null || true)"
    response_has_model "$response" 2>/dev/null
}

inference_healthy() {
    response="$(curl --fail --silent --noproxy '*' --max-time 60 \
        -H 'Content-Type: application/json' \
        --data-binary "@$generation_root/health_request.json" \
        "http://127.0.0.1:$port/v1/chat/completions" 2>/dev/null || true)"
    "$model_python" -c \
        'import json,sys; value=json.loads(sys.argv[1]); assert str(value["choices"][0]["message"]["content"]).strip()' \
        "$response" >/dev/null 2>&1
}

ensure_healthy_server() {
    local failed_probes=0
    while ! server_healthy
    do
        failed_probes=$((failed_probes + 1))
        (( failed_probes < 3 )) || {
            while ! restart_server; do
                (( server_restarts < 2 )) || return 1
            done
            return 0
        }
        sleep 5
    done
}

probe_inference_if_due() {
    local now
    now="$(date +%s)"
    if (( now - last_inference_probe_epoch < 30 )); then
        return 0
    fi
    last_inference_probe_epoch="$now"
    if inference_healthy; then
        inference_probe_failures=0
        return 0
    fi
    inference_probe_failures=$((inference_probe_failures + 1))
    (( inference_probe_failures < 3 ))
}

launch_queue_worker() {
    local worker_suffix="${1:-}"
    local worker_name="$SERVICE_MODEL_KIND-slot-$SERVICE_SLOT-binding-$active_binding$worker_suffix"
    local service_identity="$SLURM_JOB_ID:$SERVICE_SLOT:$generation:$SERVICE_MODEL_KIND:$gpu_uuid"
    local service_layout
    service_layout="$(python3 - "$SERVICE_SESSION_ROOT/accepted" <<'PY'
import json, re, sys
from collections import Counter
from pathlib import Path
root = Path(sys.argv[1])
latest = {}
pattern = re.compile(r"slot-(\d+)-generation-(\d+)\.json")
for path in root.glob("slot-*-generation-*.json"):
    match = pattern.fullmatch(path.name)
    if match and int(match.group(2)) > latest.get(int(match.group(1)), (0, None))[0]:
        latest[int(match.group(1))] = (int(match.group(2)), path)
counts = Counter(json.loads(item[1].read_text())["model_kind"] for item in latest.values())
print(f"chandra={counts['chandra']},granite={counts['granite']}")
PY
)"
    MODEL_KIND="$SERVICE_MODEL_KIND" \
    MODEL_ENDPOINT="127.0.0.1:$port" \
    GPU_QUEUE_ROOT="$queue_root" \
    WORKER_CLUSTER=gpsc7 \
    GPU_WORKER_MAX_TASKS=1000000 \
    GPU_WORKER_IDLE_SECONDS=30 \
    GPU_WORKER_DEADLINE_EPOCH="$deadline" \
    MODEL_CLIENT_CONCURRENCY="$client_concurrency" \
    SERVICE_IDENTITY="$service_identity" \
    SERVICE_MODEL_REVISION="$model_revision" \
    SERVICE_GPU_UUID="$gpu_uuid" \
    SERVICE_GENERATION="$generation" \
    SERVICE_LAYOUT="$service_layout" \
    SERVICE_REQUEST_LOG="$generation_root/request-telemetry.jsonl" \
    WORKER_ID="$worker_name" \
    SLURM_ARRAY_TASK_ID="$SERVICE_SLOT" \
    CHANDRA_MODEL_ID="$model_id" \
    GRANITE_MODEL_ID="$model_id" \
        setsid bash "$model_queue_worker" &
    worker_pid=$!
}

record_switch_outcome() {
    local request_path="$1" status="$2" reason="$3" source_model="$4"
    local target_model="$5" started_epoch="$6" completed_epoch="$7"
    python3 - "$request_path" "$SERVICE_SESSION_ROOT/model-switch-events" \
        "$status" "$reason" "$source_model" "$target_model" \
        "$started_epoch" "$completed_epoch" "$generation" "$model_id" \
        "$model_revision" "$gpu_uuid" <<'PY'
import json, os, sys, tempfile
from pathlib import Path

request_path, event_root = Path(sys.argv[1]), Path(sys.argv[2])
request = json.loads(request_path.read_text(encoding="utf-8"))
event = {
    **request,
    "status": sys.argv[3],
    "reason": sys.argv[4],
    "source_model": sys.argv[5],
    "target_model": sys.argv[6],
    "started_epoch": int(sys.argv[7]),
    "completed_epoch": int(sys.argv[8]),
    "switch_seconds": int(sys.argv[8]) - int(sys.argv[7]),
    "result_generation": int(sys.argv[9]),
    "result_model_id": sys.argv[10],
    "result_model_revision": sys.argv[11],
    "gpu_uuid": sys.argv[12],
}
event_root.mkdir(parents=True, exist_ok=True)
event_path = event_root / (
    f"{int(sys.argv[8])}-slot-{request['slot']}-"
    f"generation-{int(sys.argv[9]):04d}.json"
)
for path, value in ((event_path, event), (request_path, event)):
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(descriptor, "w", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(name, path)
PY
}

perform_requested_switch() {
    local request_path="$SERVICE_SESSION_ROOT/switch-requests/slot-$SERVICE_SLOT.json"
    local source_model target_model requested_generation started_epoch memory_used
    local switch_output switch_parse_status
    [[ -f "$request_path" ]] || return 2
    if switch_output="$(python3 - "$request_path" "$SERVICE_SLOT" \
        "$SERVICE_MODEL_KIND" "$accepted_generation" "$gpu_uuid" <<'PY'
import json, sys
value = json.load(open(sys.argv[1], encoding="utf-8"))
if value.get("status") != "requested": raise SystemExit(2)
if int(value.get("slot", -1)) != int(sys.argv[2]): raise SystemExit("slot mismatch")
if value.get("source_model") != sys.argv[3]: raise SystemExit("source model mismatch")
if int(value.get("source_generation", -1)) != int(sys.argv[4]): raise SystemExit("generation mismatch")
if value.get("gpu_uuid") != sys.argv[5]: raise SystemExit("GPU UUID mismatch")
print(value["source_model"]); print(value["target_model"])
print(value["target_generation"])
PY
    )"; then
        mapfile -t switch_values <<< "$switch_output"
    else
        switch_parse_status=$?
        return "$switch_parse_status"
    fi
    (( ${#switch_values[@]} == 3 )) || return 2
    source_model="${switch_values[0]}"
    target_model="${switch_values[1]}"
    requested_generation="${switch_values[2]}"
    started_epoch="$(date +%s)"
    echo "Switching slot $SERVICE_SLOT from $source_model to $target_model"
    terminate_process "${worker_pid:-}" 1 30
    terminate_process "${metrics_pid:-}" 0 5
    terminate_process "${server_pid:-}" 1 60
    for _ in $(seq 1 60); do
        memory_used="$(nvidia-smi --query-gpu=memory.used \
            --format=csv,noheader,nounits | awk 'NR == 1 {print int($1)}')"
        [[ "$memory_used" =~ ^[0-9]+$ ]] || memory_used=999999
        (( memory_used < 2048 )) && break
        sleep 2
    done
    if (( memory_used >= 2048 )); then
        configure_model "$source_model"
        start_server 1 && start_health_sampler && launch_queue_worker "-rollback-$generation"
        record_switch_outcome "$request_path" rolled_back \
            "gpu_memory_not_released" "$source_model" "$target_model" \
            "$started_epoch" "$(date +%s)"
        return 1
    fi
    if configure_model "$target_model" && validate_task_dependencies && \
       start_server 1 && (( accepted_generation == requested_generation )); then
        start_health_sampler
        launch_queue_worker "-switch-$generation"
        record_switch_outcome "$request_path" success "model_switch_completed" \
            "$source_model" "$target_model" "$started_epoch" "$(date +%s)"
        return 0
    fi
    terminate_process "${metrics_pid:-}" 0 5
    terminate_process "${server_pid:-}" 1 60
    configure_model "$source_model"
    if validate_task_dependencies && start_server 1; then
        start_health_sampler
        launch_queue_worker "-rollback-$generation"
        record_switch_outcome "$request_path" rolled_back \
            "target_model_start_failed" "$source_model" "$target_model" \
            "$started_epoch" "$(date +%s)"
        return 1
    fi
    record_switch_outcome "$request_path" failed "rollback_failed" \
        "$source_model" "$target_model" "$started_epoch" "$(date +%s)"
    return 1
}

validate_task_dependencies || exit 1
while ! start_server; do
    (( server_restarts += 1 ))
    (( server_restarts <= 2 )) || exit 1
done
start_health_sampler
last_inference_probe_epoch=0
inference_probe_failures=0

while [[ ! -f "$SERVICE_SESSION_ROOT/stop" && ! -f "$SERVICE_SESSION_ROOT/abort" ]]
do
    if [[ -f "$SERVICE_SESSION_ROOT/scale-fence" ]]; then
        fence_ack="$SERVICE_SESSION_ROOT/scale-fence-acks/slot-$SERVICE_SLOT-generation-$(printf '%04d' "$accepted_generation").json"
        if [[ ! -f "$fence_ack" ]]; then
            export SERVER_PID="$accepted_server_pid"
            export SERVER_STARTED_EPOCH="$accepted_server_started_epoch"
            export ACTIVE_BINDING="$active_binding"
            record="${SLURM_TMPDIR:-/tmp}/vision-scale-fence-$SLURM_JOB_ID.json"
            write_record "$record" fenced "automatic_restart_disabled"
            python3 "$session_tool" fence --root "$SERVICE_SESSION_ROOT" \
                --slot "$SERVICE_SLOT" --generation "$accepted_generation" \
                --record "$record"
        fi
    fi
    ensure_healthy_server || exit 1
    ensure_health_sampler
    if ! probe_inference_if_due; then
        while ! restart_server; do
            (( server_restarts < 2 )) || exit 1
        done
        last_inference_probe_epoch=0
        inference_probe_failures=0
    fi
    binding="$SERVICE_SESSION_ROOT/active-binding.json"
    if [[ -f "$binding" ]]; then
        mapfile -t values < <(python3 - "$binding" "$PROJECT_COMMIT" \
            "$SLURM_JOB_ID" "$SERVICE_SLOT" "$generation" "$gpu_uuid" <<'PY'
import json, sys
v=json.load(open(sys.argv[1], encoding="utf-8"))
if v["project_commit"] != sys.argv[2]: raise SystemExit("binding commit differs")
if int(v["binding_generation"]) < 1 or v["phase"] != "scale":
    raise SystemExit("binding phase differs")
slot = int(sys.argv[4])
matches = [item for item in v.get("expected_services", []) if item.get("slot") == slot]
identity = f"{sys.argv[3]}:{slot}:{sys.argv[5]}"
if not matches:
    print("WAIT")
    raise SystemExit(0)
if len(matches) == 1 and str(matches[0].get("identity", "")).split(":")[0] != sys.argv[3]:
    # The binding still names the failed job this replacement took over from.
    print("WAIT")
    raise SystemExit(0)
if len(matches) != 1 or matches[0].get("identity") != identity or matches[0].get("gpu_uuid") != sys.argv[6]:
    raise SystemExit("service identity was not authorized by the controller")
print("BOUND")
print(v["binding_generation"]); print(v["gpu_queue_root"]); print(v["expected_producer_count"])
print(v["experiment_root"]); print(v["configuration_sha256"])
PY
)
        if [[ "${values[0]:-}" == "WAIT" ]]; then
            sleep 5
            continue
        fi
        [[ "${values[0]:-}" == "BOUND" ]] || exit 1
        binding_generation="${values[1]}" queue_root="${values[2]}" expected_producers="${values[3]}"
        experiment_root="${values[4]}" configuration_sha="${values[5]}"
        python3 - "$queue_root" "$experiment_root" "$expected_producers" "$configuration_sha" <<'PY'
import hashlib, json, sys
from pathlib import Path
queue, experiment = Path(sys.argv[1]), Path(sys.argv[2])
metadata = json.loads((queue / "queue_metadata.json").read_text(encoding="utf-8"))
if metadata["experiment_root"] != str(experiment.resolve()): raise SystemExit("queue experiment differs")
if metadata["expected_producers"] != int(sys.argv[3]): raise SystemExit("producer count differs")
actual = hashlib.sha256((experiment / "resource_configuration.json").read_bytes()).hexdigest()
if actual != sys.argv[4]: raise SystemExit("configuration fingerprint differs")
PY
        if (( binding_generation > active_binding )); then
            active_binding="$binding_generation"
            deadline=$(( $(date +%s) + 604000 ))
            launch_queue_worker
            failed_probes=0
            while kill -0 "$worker_pid" 2>/dev/null
            do
                switch_status=2
                perform_requested_switch || switch_status=$?
                if (( switch_status < 2 )); then
                    failed_probes=0
                    inference_probe_failures=0
                    last_inference_probe_epoch=0
                    server_healthy || exit 1
                fi
                if ! server_healthy; then
                    failed_probes=$((failed_probes + 1))
                elif ! probe_inference_if_due; then
                    failed_probes=3
                else
                    failed_probes=0
                fi
                if (( failed_probes >= 3 )); then
                    terminate_process "$worker_pid" 1 10
                    while ! restart_server; do
                        (( server_restarts < 2 )) || exit 1
                    done
                    launch_queue_worker "-restart-$generation"
                    failed_probes=0
                    inference_probe_failures=0
                    last_inference_probe_epoch=0
                fi
                sleep 5
            done
            if ! wait "$worker_pid"; then
                echo "$SERVICE_MODEL_KIND queue worker failed while its service remained healthy." >&2
                exit 1
            fi
            export SERVER_PID="$server_pid" SERVER_STARTED_EPOCH="$server_started_epoch" ACTIVE_BINDING="$active_binding"
            record="${SLURM_TMPDIR:-/tmp}/vision-detach-$SLURM_JOB_ID-$active_binding.json"
            write_record "$record" detached "queue_complete"
            python3 "$session_tool" detach --root "$SERVICE_SESSION_ROOT" --slot "$SERVICE_SLOT" --generation "$accepted_generation" --record "$record"
        fi
    fi
    sleep 5
done
