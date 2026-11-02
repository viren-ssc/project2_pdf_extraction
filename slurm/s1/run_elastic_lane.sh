#!/bin/bash
set -euo pipefail
source "$HOME/shared_cache_env.sh"
umask 0077
: "${PROJECT_ROOT:?}" "${OCR_CONTROLLER:?}" "${OCR_LANE_ID:?}" "${OCR_LANE_GENERATION:?}" "${S1_ROOT:?}" "${MODEL_SERVICES_ROOT:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export S1_CPU_LANE_HINT="${OCR_LANE_ID##*L}"
exec /gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python -B "$PROJECT_ROOT/scripts/text-extraction/document-routing/final/elastic_lane.py"
