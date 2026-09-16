#!/usr/bin/env bash

set -euo pipefail
umask 0077

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/canai_projects/project2_pdf_extraction}"
SCALE_PDF_LIST="${SCALE_PDF_LIST:?Set SCALE_PDF_LIST to the 1,000-PDF manifest}"
SCALE_PDF_ROOT="${SCALE_PDF_ROOT:?Set SCALE_PDF_ROOT to the scale PDF directory}"
RUN_FAMILY="${RUN_FAMILY:-chandra_streaming_$(date +%Y%m%d_%H%M%S)}"
PROJECT2_STATE_ROOT="${PROJECT2_STATE_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache/project2-scale-manifests}"
CHANDRA_MODEL_ID="${CHANDRA_MODEL_ID:-datalab-to/chandra-ocr-2}"
GRANITE_MODEL_ID="${GRANITE_MODEL_ID:-ibm-granite/granite-vision-4.1-4b}"
CHANDRA_ROUTING_MODE="${CHANDRA_ROUTING_MODE:-shadow}"
CPU_CONCURRENCY="${CPU_CONCURRENCY:-unlimited}"
CHANDRA_CLIENT_CONCURRENCY="${CHANDRA_CLIENT_CONCURRENCY:-1}"
GRANITE_CLIENT_CONCURRENCY="${GRANITE_CLIENT_CONCURRENCY:-1}"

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
    [[ "$value" =~ ^[1-3]$ ]] || {
        echo "$setting must be 1, 2, or 3" >&2
        exit 2
    }
done
mkdir -m 700 -p "$PROJECT_ROOT/logs/scale-experiment"

submission="$(sbatch --parsable --clusters=gpsc5 \
    --export="PROJECT_ROOT=$PROJECT_ROOT,PROJECT2_STATE_ROOT=$PROJECT2_STATE_ROOT,SCALE_PDF_LIST=$SCALE_PDF_LIST,SCALE_PDF_ROOT=$SCALE_PDF_ROOT,RUN_FAMILY=$RUN_FAMILY,SERVICE_SESSION_ROOT=$session_root,EXPECTED_PROJECT_COMMIT=$project_commit,CHANDRA_MODEL_ID=$CHANDRA_MODEL_ID,GRANITE_MODEL_ID=$GRANITE_MODEL_ID,CHANDRA_ROUTING_MODE=$CHANDRA_ROUTING_MODE,CPU_CONCURRENCY=$CPU_CONCURRENCY,CHANDRA_CLIENT_CONCURRENCY=$CHANDRA_CLIENT_CONCURRENCY,GRANITE_CLIENT_CONCURRENCY=$GRANITE_CLIENT_CONCURRENCY,HOME=$HOME,PATH=$PATH" \
    "$PROJECT_ROOT/slurm/scale-experiment/run_chandra_streaming_controller.sh")"
echo "Vision streaming controller: ${submission%%;*} on gpsc5"
echo "Service session: $session_root"
