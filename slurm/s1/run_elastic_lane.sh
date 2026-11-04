#!/bin/bash
set -euo pipefail
source "$HOME/shared_cache_env.sh"
umask 0077
: "${PROJECT_ROOT:?}" "${OCR_CONTROLLER:?}" "${OCR_LANE_ID:?}" "${OCR_LANE_GENERATION:?}" "${S1_ROOT:?}" "${MODEL_SERVICES_ROOT:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
# Identity is opaque. Only the legacy normal-lane spelling has a compatibility
# adapter; the controller supplies OCR_LANE_HINT explicitly for new normal lanes.
if [[ -n "${OCR_LANE_HINT:-}" ]]; then
    export S1_CPU_LANE_HINT="$OCR_LANE_HINT"
elif [[ -n "${S1_CPU_LANE_HINT:-}" ]]; then
    export OCR_LANE_HINT="$S1_CPU_LANE_HINT"
elif [[ "${OCR_EXECUTION_CLASS:-normal}" != long && "$OCR_LANE_ID" =~ ^(P[0-9]+-)?L?([0-9]+)$ ]]; then
    export OCR_LANE_HINT="${BASH_REMATCH[2]}"
    export S1_CPU_LANE_HINT="$OCR_LANE_HINT"
else
    unset OCR_LANE_HINT S1_CPU_LANE_HINT
fi
exec /gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python -B "$PROJECT_ROOT/scripts/text-extraction/document-routing/final/elastic_lane.py"
