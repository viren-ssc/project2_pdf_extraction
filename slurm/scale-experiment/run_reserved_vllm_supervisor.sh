#!/bin/bash -l

set -euo pipefail
umask 0077

: "${RESERVED_ALLOCATION_ID:=8570850}"
: "${PROJECT_ROOT:?PROJECT_ROOT was not supplied}"
: "${GPU_QUEUE_ROOT:?GPU_QUEUE_ROOT was not supplied}"
: "${SERVICE_SESSION_ROOT:?SERVICE_SESSION_ROOT was not supplied}"

[[ "$RESERVED_ALLOCATION_ID" =~ ^[0-9]+$ ]] || { echo "Invalid allocation ID." >&2; exit 2; }
mkdir -m 700 -p "$SERVICE_SESSION_ROOT/slots" "$SERVICE_SESSION_ROOT/events"

allocation_node="$(squeue -h -j "$RESERVED_ALLOCATION_ID" -o '%N' | awk 'NF {print; exit}')"
[[ -n "$allocation_node" && "$allocation_node" != '(null)' ]] || {
    echo "Reserved allocation $RESERVED_ALLOCATION_ID is not running." >&2; exit 1;
}

declare -a step_pids=()
launch_slot() {
    local slot="$1" model="$2" replica="$3" port="$4"
    local generation="$(date +%s)-$slot-$RANDOM"
    srun --jobid="$RESERVED_ALLOCATION_ID" --exclusive --nodes=1 --ntasks=1 \
        --cpus-per-task=8 --mem=64G --gres=gpu:1 \
        --export="ALL,PROJECT_ROOT=$PROJECT_ROOT,GPU_QUEUE_ROOT=$GPU_QUEUE_ROOT,SERVICE_SESSION_ROOT=$SERVICE_SESSION_ROOT,RESERVED_ALLOCATION_ID=$RESERVED_ALLOCATION_ID,SERVICE_SLOT=$slot,MODEL_KIND=$model,SERVICE_REPLICA=$replica,MODEL_PORT=$port,SERVICE_GENERATION=$generation" \
        "$PROJECT_ROOT/slurm/scale-experiment/run_reserved_vllm_slot.sh" &
    step_pids+=("$!")
}

cleanup() {
    original_exit="$?"
    trap - EXIT INT TERM
    set +e
    kill "${step_pids[@]}" 2>/dev/null
    wait "${step_pids[@]}" 2>/dev/null
    exit "$original_exit"
}
trap cleanup EXIT INT TERM

# Initial stable layout. The queue itself load-balances claims across replicas.
launch_slot 0 granite 0 8010
launch_slot 1 granite 1 8011
launch_slot 2 granite 2 8012
launch_slot 3 chandra 0 8000

for _ in $(seq 1 120)
do
    ready_count="$(find "$SERVICE_SESSION_ROOT/slots" -name endpoint.ready.json -type f | wc -l)"
    (( ready_count == 4 )) && break
    sleep 5
done
(( ready_count == 4 )) || { echo "Four services did not become ready." >&2; exit 1; }

python3 - "$SERVICE_SESSION_ROOT/slots" "$allocation_node" "$RESERVED_ALLOCATION_ID" <<'PY'
import json, sys
from pathlib import Path
records = [json.loads(path.read_text()) for path in Path(sys.argv[1]).glob("*/endpoint.ready.json")]
if len(records) != 4: raise SystemExit("expected four endpoint markers")
if {item["allocation_id"] for item in records} != {sys.argv[3]}:
    raise SystemExit("invalid allocation attribution")
if {item["host"] for item in records} != {sys.argv[2]}: raise SystemExit("endpoint host differs from allocation node")
if len({item["port"] for item in records}) != 4: raise SystemExit("ports are not distinct")
if len({item["gpu_uuid"] for item in records}) != 4: raise SystemExit("GPU UUIDs are not distinct")
if sorted(item["model"] for item in records) != ["chandra", "granite", "granite", "granite"]:
    raise SystemExit("unexpected initial model layout")
PY

wait -n "${step_pids[@]}"
echo "A reserved service step ended unexpectedly; stopping new claims." >&2
python3 "$PROJECT_ROOT/scripts/text-extraction/document-routing/final/gpu_task_queue.py" stop \
    --queue-root "$GPU_QUEUE_ROOT" --reason reserved_service_step_failed >/dev/null
exit 1
