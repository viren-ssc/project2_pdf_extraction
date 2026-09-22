#!/usr/bin/env bash

set -euo pipefail
umask 0077

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/canai_projects/project2_pdf_extraction}"
SCALE_PDF_LIST="${SCALE_PDF_LIST:?Set SCALE_PDF_LIST to the 1,000-PDF manifest}"
SCALE_PDF_ROOT="${SCALE_PDF_ROOT:?Set SCALE_PDF_ROOT to the scale PDF directory}"
EXPERIMENT_PHASE="${EXPERIMENT_PHASE:-optimized}"
EXPECTED_DOCUMENTS="${EXPECTED_DOCUMENTS:-}"
RUN_FAMILY="${RUN_FAMILY:-chandra_streaming_$(date +%Y%m%d_%H%M%S)}"
PROJECT2_STATE_ROOT="${PROJECT2_STATE_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache/project2-scale-manifests}"
CHANDRA_MODEL_ID="${CHANDRA_MODEL_ID:-datalab-to/chandra-ocr-2}"
GRANITE_MODEL_ID="${GRANITE_MODEL_ID:-ibm-granite/granite-vision-4.1-4b}"
CHANDRA_ROUTING_MODE="${CHANDRA_ROUTING_MODE:-enabled}"
CPU_CONCURRENCY="${CPU_CONCURRENCY:-unlimited}"
CHANDRA_CLIENT_CONCURRENCY="${CHANDRA_CLIENT_CONCURRENCY:-16}"
GRANITE_CLIENT_CONCURRENCY="${GRANITE_CLIENT_CONCURRENCY:-16}"
VISION_GPU_MEMORY_UTILIZATION="${VISION_GPU_MEMORY_UTILIZATION:-0.90}"
VISION_MAX_NUM_SEQS="${VISION_MAX_NUM_SEQS:-16}"
VISION_GPU_COUNT="${VISION_GPU_COUNT:-8}"
VISION_STARTUP_MIN_GPUS="${VISION_STARTUP_MIN_GPUS:-2}"
REBALANCING_MODE="${REBALANCING_MODE:-enabled}"
REBALANCE_POLL_SECONDS="${REBALANCE_POLL_SECONDS:-60}"
REBALANCE_PERSISTENCE_SAMPLES="${REBALANCE_PERSISTENCE_SAMPLES:-5}"
REBALANCE_MIN_DWELL_SECONDS="${REBALANCE_MIN_DWELL_SECONDS:-1800}"
REBALANCE_BENEFIT_MULTIPLIER="${REBALANCE_BENEFIT_MULTIPLIER:-2.0}"
REBALANCE_SWITCH_COST_SECONDS="${REBALANCE_SWITCH_COST_SECONDS:-300}"
REBALANCE_MAX_SWITCH_FAILURES="${REBALANCE_MAX_SWITCH_FAILURES:-2}"
GPU_IDLE_RELEASE_SECONDS="${GPU_IDLE_RELEASE_SECONDS:-900}"
CHANDRA_MAX_SOURCE_PIXELS="${CHANDRA_MAX_SOURCE_PIXELS:-100000000}"
CHANDRA_MAX_INPUT_PIXELS="${CHANDRA_MAX_INPUT_PIXELS:-6291456}"
CHANDRA_MAX_INPUT_EDGE="${CHANDRA_MAX_INPUT_EDGE:-4096}"

case "$EXPERIMENT_PHASE" in
    canary) EXPECTED_DOCUMENTS="${EXPECTED_DOCUMENTS:-100}" ;;
    baseline|optimized) EXPECTED_DOCUMENTS="${EXPECTED_DOCUMENTS:-auto}" ;;
    *) echo "EXPERIMENT_PHASE must be canary, baseline, or optimized" >&2; exit 2 ;;
esac
[[ "$EXPECTED_DOCUMENTS" == "auto" || "$EXPECTED_DOCUMENTS" =~ ^[1-9][0-9]*$ ]] || {
    echo "EXPECTED_DOCUMENTS must be auto or a positive integer." >&2
    exit 2
}
if [[ "$EXPERIMENT_PHASE" == "canary" && "$EXPECTED_DOCUMENTS" != "100" ]]; then
    echo "Canary requires exactly 100 documents." >&2
    exit 2
fi

[[ "$RUN_FAMILY" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || {
    echo "RUN_FAMILY contains unsafe characters" >&2; exit 2;
}
[[ -d "$SCALE_PDF_ROOT" && -r "$SCALE_PDF_ROOT" ]] || {
    echo "PDF root is not a readable directory: $SCALE_PDF_ROOT" >&2; exit 2;
}
[[ -z "$(git -C "$PROJECT_ROOT" status --porcelain --untracked-files=normal)" ]] || {
    echo "Submission requires a clean checkout" >&2; exit 2;
}
project_commit="$(git -C "$PROJECT_ROOT" rev-parse HEAD)"
session_root="$PROJECT2_STATE_ROOT/service-sessions/$RUN_FAMILY"
[[ ! -e "$session_root" ]] || { echo "Service session already exists: $session_root" >&2; exit 2; }
for export_value in "$PROJECT_ROOT" "$PROJECT2_STATE_ROOT" \
    "$SCALE_PDF_LIST" "$SCALE_PDF_ROOT" "$RUN_FAMILY" \
    "$session_root" "$project_commit" "$CHANDRA_MODEL_ID" \
    "$GRANITE_MODEL_ID" "$CHANDRA_ROUTING_MODE" "$CPU_CONCURRENCY" \
    "$CHANDRA_CLIENT_CONCURRENCY" "$GRANITE_CLIENT_CONCURRENCY" \
    "$VISION_GPU_MEMORY_UTILIZATION" "$VISION_MAX_NUM_SEQS" \
    "$VISION_GPU_COUNT" "$VISION_STARTUP_MIN_GPUS" \
    "$REBALANCING_MODE" "$REBALANCE_POLL_SECONDS" \
    "$REBALANCE_PERSISTENCE_SAMPLES" "$REBALANCE_MIN_DWELL_SECONDS" \
    "$REBALANCE_BENEFIT_MULTIPLIER" "$REBALANCE_SWITCH_COST_SECONDS" \
    "$REBALANCE_MAX_SWITCH_FAILURES" \
    "$GPU_IDLE_RELEASE_SECONDS" \
    "$CHANDRA_MAX_SOURCE_PIXELS" "$CHANDRA_MAX_INPUT_PIXELS" \
    "$CHANDRA_MAX_INPUT_EDGE" \
    "$EXPERIMENT_PHASE" "$EXPECTED_DOCUMENTS" \
    "$HOME" "$PATH"
do
    if [[ "$export_value" == *','* || "$export_value" == *$'\n'* ]]; then
        echo "SLURM export values cannot contain commas or newlines." >&2
        exit 2
    fi
done
if [[ "$CPU_CONCURRENCY" != "unlimited" && ! "$CPU_CONCURRENCY" =~ ^[1-9][0-9]*$ ]]; then
    echo "CPU_CONCURRENCY must be a positive integer or unlimited" >&2
    exit 2
fi
for setting in CHANDRA_CLIENT_CONCURRENCY GRANITE_CLIENT_CONCURRENCY
do
    value="${!setting}"
    [[ "$value" =~ ^([1-9]|[12][0-9]|3[0-2])$ ]] || {
        echo "$setting must be from 1 to 32" >&2
        exit 2
    }
done
[[ "$VISION_GPU_MEMORY_UTILIZATION" =~ ^0[.][0-9]+$ ]] || {
    echo "VISION_GPU_MEMORY_UTILIZATION must be between 0 and 1" >&2; exit 2;
}
if ! python3 - "$VISION_GPU_MEMORY_UTILIZATION" <<'PY'
import sys
value = float(sys.argv[1])
raise SystemExit(0 if 0.5 <= value < 1.0 else 1)
PY
then
    echo "VISION_GPU_MEMORY_UTILIZATION must be at least 0.5 and below 1" >&2
    exit 2
fi
[[ "$VISION_MAX_NUM_SEQS" =~ ^([1-9]|[12][0-9]|3[0-2])$ ]] || {
    echo "VISION_MAX_NUM_SEQS must be from 1 to 32" >&2; exit 2;
}
[[ "$VISION_GPU_COUNT" =~ ^([2-9]|1[0-6])$ ]] || {
    echo "VISION_GPU_COUNT must be from 2 to 16" >&2; exit 2;
}
[[ "$VISION_STARTUP_MIN_GPUS" =~ ^([2-9]|1[0-6])$ ]] || {
    echo "VISION_STARTUP_MIN_GPUS must be from 2 to 16" >&2; exit 2;
}
(( VISION_STARTUP_MIN_GPUS <= VISION_GPU_COUNT )) || {
    echo "VISION_STARTUP_MIN_GPUS cannot exceed VISION_GPU_COUNT" >&2; exit 2;
}
[[ "$REBALANCING_MODE" == "disabled" || "$REBALANCING_MODE" == "enabled" ]] || {
    echo "REBALANCING_MODE must be disabled or enabled" >&2
    exit 2
}
for setting in REBALANCE_POLL_SECONDS REBALANCE_PERSISTENCE_SAMPLES \
    REBALANCE_MAX_SWITCH_FAILURES
do
    value="${!setting}"
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || {
        echo "$setting must be a positive integer" >&2
        exit 2
    }
done
for setting in REBALANCE_MIN_DWELL_SECONDS REBALANCE_SWITCH_COST_SECONDS \
    GPU_IDLE_RELEASE_SECONDS
do
    value="${!setting}"
    [[ "$value" =~ ^[0-9]+$ ]] || {
        echo "$setting must be a nonnegative integer" >&2
        exit 2
    }
done
for setting in CHANDRA_MAX_SOURCE_PIXELS CHANDRA_MAX_INPUT_PIXELS \
    CHANDRA_MAX_INPUT_EDGE
do
    value="${!setting}"
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || {
        echo "$setting must be a positive integer" >&2
        exit 2
    }
done
[[ "$REBALANCE_BENEFIT_MULTIPLIER" =~ ^[0-9]+([.][0-9]+)?$ ]] || {
    echo "REBALANCE_BENEFIT_MULTIPLIER must be nonnegative" >&2
    exit 2
}
mkdir -m 700 -p "$PROJECT_ROOT/logs/scale-experiment"

submission="$(sbatch --parsable --clusters=gpsc5 \
    --export="PROJECT_ROOT=$PROJECT_ROOT,PROJECT2_STATE_ROOT=$PROJECT2_STATE_ROOT,SCALE_PDF_LIST=$SCALE_PDF_LIST,SCALE_PDF_ROOT=$SCALE_PDF_ROOT,RUN_FAMILY=$RUN_FAMILY,SERVICE_SESSION_ROOT=$session_root,EXPECTED_PROJECT_COMMIT=$project_commit,CHANDRA_MODEL_ID=$CHANDRA_MODEL_ID,GRANITE_MODEL_ID=$GRANITE_MODEL_ID,CHANDRA_ROUTING_MODE=$CHANDRA_ROUTING_MODE,CPU_CONCURRENCY=$CPU_CONCURRENCY,CHANDRA_CLIENT_CONCURRENCY=$CHANDRA_CLIENT_CONCURRENCY,GRANITE_CLIENT_CONCURRENCY=$GRANITE_CLIENT_CONCURRENCY,VISION_GPU_MEMORY_UTILIZATION=$VISION_GPU_MEMORY_UTILIZATION,VISION_MAX_NUM_SEQS=$VISION_MAX_NUM_SEQS,VISION_GPU_COUNT=$VISION_GPU_COUNT,VISION_STARTUP_MIN_GPUS=$VISION_STARTUP_MIN_GPUS,REBALANCING_MODE=$REBALANCING_MODE,REBALANCE_POLL_SECONDS=$REBALANCE_POLL_SECONDS,REBALANCE_PERSISTENCE_SAMPLES=$REBALANCE_PERSISTENCE_SAMPLES,REBALANCE_MIN_DWELL_SECONDS=$REBALANCE_MIN_DWELL_SECONDS,REBALANCE_BENEFIT_MULTIPLIER=$REBALANCE_BENEFIT_MULTIPLIER,REBALANCE_SWITCH_COST_SECONDS=$REBALANCE_SWITCH_COST_SECONDS,REBALANCE_MAX_SWITCH_FAILURES=$REBALANCE_MAX_SWITCH_FAILURES,GPU_IDLE_RELEASE_SECONDS=$GPU_IDLE_RELEASE_SECONDS,CHANDRA_MAX_SOURCE_PIXELS=$CHANDRA_MAX_SOURCE_PIXELS,CHANDRA_MAX_INPUT_PIXELS=$CHANDRA_MAX_INPUT_PIXELS,CHANDRA_MAX_INPUT_EDGE=$CHANDRA_MAX_INPUT_EDGE,EXPERIMENT_PHASE=$EXPERIMENT_PHASE,EXPECTED_DOCUMENTS=$EXPECTED_DOCUMENTS,HOME=$HOME,PATH=$PATH" \
    "$PROJECT_ROOT/slurm/scale-experiment/run_chandra_streaming_controller.sh")"
echo "Vision streaming controller: ${submission%%;*} on gpsc5"
echo "Service session: $session_root"
