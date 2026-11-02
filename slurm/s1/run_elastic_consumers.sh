#!/bin/bash
set -euo pipefail
source "$HOME/shared_cache_env.sh"
umask 0077
: "${PROJECT_ROOT:?}" "${OCR_CONTROLLER:?}" "${S1_ROOT:?}" "${MODEL_SERVICES_ROOT:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
exec /gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python -B "$PROJECT_ROOT/scripts/text-extraction/document-routing/final/elastic_consumers.py"
