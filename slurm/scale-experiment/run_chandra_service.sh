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
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu24.04"

set -euo pipefail
umask 0077

for name in PROJECT_ROOT SERVICE_SESSION_ROOT SERVICE_SLOT PROJECT_COMMIT
do
    [[ -n "${!name:-}" ]] || { echo "$name was not supplied" >&2; exit 2; }
done
[[ "$SERVICE_SLOT" =~ ^[0-1]$ ]] || { echo "SERVICE_SLOT must be 0 or 1" >&2; exit 2; }

source "$HOME/shared_cache_env.sh"
model_id="${CHANDRA_MODEL_ID:-datalab-to/chandra-ocr-2}"
model_revision="${CHANDRA_MODEL_REVISION:-af93b47dba1b47b6640c86ccf487ed2260ab9a09}"
model_python="${CHANDRA_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2/bin/python}"
model_cache="${HF_HUB_CACHE:-${HF_HOME:?HF_HOME is unavailable}/hub}"
model_repo_cache="models--${model_id//\//--}"
model_path="$model_cache/$model_repo_cache/snapshots/$model_revision"
port=$((8000 + SERVICE_SLOT))
session_tool="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/service_session.py"
queue_tool="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/gpu_task_queue.py"
generation=0
accepted_generation=0
accepted_server_pid=0
accepted_server_started_epoch=0
server_restarts=0
active_binding=0
server_started_epoch=0
gpu_uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n '1p')"
host="${HOSTNAME:?HOSTNAME is unavailable}"
[[ -x "$model_python" ]] || { echo "Chandra Python is missing: $model_python" >&2; exit 1; }
[[ -f "$model_path/config.json" ]] || {
    echo "Pinned Chandra snapshot is missing: $model_path" >&2
    exit 1
}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache/vllm/vib000}"
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT="${SLURM_CPUS_PER_TASK:-8}"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}$host,127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
mkdir -m 700 -p "$VLLM_CACHE_ROOT"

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
    "model_revision": os.environ["CHANDRA_SERVICE_REVISION"],
    "model_path": os.environ["CHANDRA_SERVICE_MODEL_PATH"],
    "server_pid": int(os.environ.get("SERVER_PID", "0")),
    "server_started_epoch": int(os.environ.get("SERVER_STARTED_EPOCH", "0")),
    "binding_generation": int(os.environ.get("ACTIVE_BINDING", "0")),
    "recorded_epoch": int(time.time()),
}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
}

export SERVICE_GPU_UUID="$gpu_uuid" SERVICE_PORT="$port" CHANDRA_SERVICE_MODEL="$model_id"
export CHANDRA_SERVICE_REVISION="$model_revision" CHANDRA_SERVICE_MODEL_PATH="$model_path"
export SERVICE_SLOT
mkdir -m 700 -p "$SERVICE_SESSION_ROOT/slots/$SERVICE_SLOT"

cleanup() {
    status=$?
    trap - EXIT INT TERM
    set +e
    export SERVER_PID="$accepted_server_pid"
    export SERVER_STARTED_EPOCH="$accepted_server_started_epoch"
    export ACTIVE_BINDING="$active_binding"
    record="${SLURM_TMPDIR:-/tmp}/chandra-exit-$SLURM_JOB_ID.json"
    write_record "$record" "$([[ $status -eq 0 ]] && echo stopped || echo failed)" "service_exit_$status"
    if (( accepted_generation > 0 )); then
        python3 "$session_tool" exit --root "$SERVICE_SESSION_ROOT" \
            --slot "$SERVICE_SLOT" --generation "$accepted_generation" \
            --record "$record"
    fi
    kill "${worker_pid:-}" "${metrics_pid:-}" "${server_pid:-}" 2>/dev/null
    wait "${worker_pid:-}" "${metrics_pid:-}" "${server_pid:-}" 2>/dev/null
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
    if ! "$model_python" - <<'PY'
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
        echo "Chandra task-side dependencies are unavailable in $model_python" >&2
        return 1
    fi
}

start_server() {
    generation=$((generation + 1))
    generation_root="$SERVICE_SESSION_ROOT/slots/$SERVICE_SLOT/generations/$(printf '%04d' "$generation")"
    mkdir -m 700 -p "$generation_root"
    "$model_python" -m vllm.entrypoints.openai.api_server \
        --model "$model_path" --served-model-name "$model_id" --host 0.0.0.0 \
        --port "$port" --dtype bfloat16 --gpu-memory-utilization 0.85 \
        --max-model-len 18000 --max-num-seqs 4 --enable-prefix-caching \
        --limit-mm-per-prompt '{"image": 1, "video": 0}' \
        > "$generation_root/server.log" 2>&1 &
    server_pid=$!
    server_started_epoch="$(date +%s)"
    for _ in $(seq 1 360); do
        models="$(curl --fail --silent --noproxy '*' --max-time 15 "http://127.0.0.1:$port/v1/models" || true)"
        [[ "$models" == *"$model_id"* ]] && break
        kill -0 "$server_pid" 2>/dev/null || {
            wait "$server_pid" 2>/dev/null || true
            return 1
        }
        sleep 5
    done
    if [[ "${models:-}" != *"$model_id"* ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
        return 1
    fi
    if ! "$model_python" - "$port" "$model_id" "$generation_root/smoke.json" \
        "$generation_root/health_request.json" <<'PY'
import base64, io, json, sys, urllib.request
from pathlib import Path
from PIL import Image
image = io.BytesIO(); Image.new("RGB", (64, 64), "white").save(image, "PNG")
payload = {"model": sys.argv[2], "messages": [{"role": "system", "content": "Read only visible evidence."}, {"role": "user", "content": [{"type": "text", "text": "Describe this test image."}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(image.getvalue()).decode()}}]}], "temperature": 0, "max_tokens": 32}
health_payload = {**payload, "max_tokens": 1}
Path(sys.argv[4]).write_text(json.dumps(health_payload), encoding="utf-8")
request = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=300) as response: result = json.loads(response.read())
if not str(result["choices"][0]["message"]["content"]).strip(): raise RuntimeError("empty smoke response")
Path(sys.argv[3]).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
PY
    then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
        return 1
    fi
    export SERVER_PID="$server_pid" SERVER_STARTED_EPOCH="$server_started_epoch" ACTIVE_BINDING="$active_binding"
    record="$generation_root/accepted.json"
    write_record "$record" accepted "readiness_task_imports_and_multimodal_smoke_passed"
    if ! python3 "$session_tool" accept --root "$SERVICE_SESSION_ROOT" \
        --slot "$SERVICE_SLOT" --generation "$generation" --record "$record"
    then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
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
}

restart_server() {
    kill "${metrics_pid:-}" "${server_pid:-}" 2>/dev/null || true
    wait "${metrics_pid:-}" "${server_pid:-}" 2>/dev/null || true
    (( server_restarts += 1 ))
    (( server_restarts <= 2 )) || return 1
    start_server || return 1
    start_health_sampler
}

server_healthy() {
    response="$(curl --fail --silent --noproxy '*' --max-time 10 \
        "http://127.0.0.1:$port/v1/models" 2>/dev/null || true)"
    [[ "$response" == *"$model_id"* ]]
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
    ensure_healthy_server || exit 1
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
expected = {1: "preflight", 2: "scale"}
if expected.get(v["binding_generation"]) != v["phase"]: raise SystemExit("binding phase differs")
if v["binding_generation"] == 2:
    slot = int(sys.argv[4])
    matches = [item for item in v.get("expected_services", []) if item.get("slot") == slot]
    identity = f"{sys.argv[3]}:{slot}:{sys.argv[5]}"
    if len(matches) != 1 or matches[0].get("identity") != identity or matches[0].get("gpu_uuid") != sys.argv[6]:
        raise SystemExit("service identity was not authorized by preflight")
print(v["binding_generation"]); print(v["gpu_queue_root"]); print(v["expected_producer_count"])
print(v["experiment_root"]); print(v["configuration_sha256"])
PY
)
        binding_generation="${values[0]}" queue_root="${values[1]}" expected_producers="${values[2]}"
        experiment_root="${values[3]}" configuration_sha="${values[4]}"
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
            "$model_python" "$queue_tool" worker --queue-root "$queue_root" --cluster gpsc7 \
                --gpu-target a100 --slurm-job-id "$SLURM_JOB_ID" \
                --slurm-array-task-id "$SERVICE_SLOT" \
                --worker-id "chandra-slot-$SERVICE_SLOT-binding-$active_binding" \
                --max-tasks 1000000 --idle-seconds 30 --worker-deadline-epoch "$deadline" \
                --model-id "$model_id" --model-kind chandra \
                --model-endpoint "http://127.0.0.1:$port/v1/chat/completions" \
                --service-identity "$SLURM_JOB_ID:$SERVICE_SLOT:$generation:$gpu_uuid" &
            worker_pid=$!
            failed_probes=0
            while kill -0 "$worker_pid" 2>/dev/null
            do
                if ! server_healthy; then
                    failed_probes=$((failed_probes + 1))
                elif ! probe_inference_if_due; then
                    failed_probes=3
                else
                    failed_probes=0
                fi
                if (( failed_probes >= 3 )); then
                    kill "$worker_pid" 2>/dev/null || true
                    wait "$worker_pid" 2>/dev/null || true
                    while ! restart_server; do
                        (( server_restarts < 2 )) || exit 1
                    done
                    "$model_python" "$queue_tool" worker --queue-root "$queue_root" --cluster gpsc7 \
                        --gpu-target a100 --slurm-job-id "$SLURM_JOB_ID" \
                        --slurm-array-task-id "$SERVICE_SLOT" \
                        --worker-id "chandra-slot-$SERVICE_SLOT-binding-$active_binding-restart-$generation" \
                        --max-tasks 1000000 --idle-seconds 30 --worker-deadline-epoch "$deadline" \
                        --model-id "$model_id" --model-kind chandra \
                        --model-endpoint "http://127.0.0.1:$port/v1/chat/completions" \
                        --service-identity "$SLURM_JOB_ID:$SERVICE_SLOT:$generation:$gpu_uuid" &
                    worker_pid=$!
                    failed_probes=0
                    inference_probe_failures=0
                    last_inference_probe_epoch=0
                fi
                sleep 5
            done
            if ! wait "$worker_pid"; then
                echo "Chandra queue worker failed while its service remained healthy." >&2
                exit 1
            fi
            export SERVER_PID="$server_pid" SERVER_STARTED_EPOCH="$server_started_epoch" ACTIVE_BINDING="$active_binding"
            record="${SLURM_TMPDIR:-/tmp}/chandra-detach-$SLURM_JOB_ID-$active_binding.json"
            write_record "$record" detached "queue_complete"
            python3 "$session_tool" detach --root "$SERVICE_SESSION_ROOT" --slot "$SERVICE_SLOT" --generation "$active_binding" --record "$record"
        fi
    fi
    sleep 5
done
