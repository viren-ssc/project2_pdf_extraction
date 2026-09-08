#!/usr/bin/env bash

set -euo pipefail
umask 0077

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/canai_projects/project2_pdf_extraction}"
PREFLIGHT_PDF_LIST="${PREFLIGHT_PDF_LIST:?Set PREFLIGHT_PDF_LIST to the 25-PDF manifest}"
SCALE_PDF_LIST="${SCALE_PDF_LIST:?Set SCALE_PDF_LIST to the 1,000-PDF manifest}"
RUN_FAMILY="${RUN_FAMILY:-chandra_streaming_$(date +%Y%m%d_%H%M%S)}"
PROJECT2_STATE_ROOT="${PROJECT2_STATE_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache/project2-scale-manifests}"

[[ "$RUN_FAMILY" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || {
    echo "RUN_FAMILY contains unsafe characters" >&2; exit 2;
}
[[ -z "$(git -C "$PROJECT_ROOT" status --porcelain --untracked-files=normal)" ]] || {
    echo "Submission requires a clean checkout" >&2; exit 2;
}
project_commit="$(git -C "$PROJECT_ROOT" rev-parse HEAD)"
session_root="$PROJECT2_STATE_ROOT/service-sessions/$RUN_FAMILY"
[[ ! -e "$session_root" ]] || { echo "Service session already exists: $session_root" >&2; exit 2; }
for export_value in "$PROJECT_ROOT" "$PROJECT2_STATE_ROOT" \
    "$PREFLIGHT_PDF_LIST" "$SCALE_PDF_LIST" "$RUN_FAMILY" \
    "$session_root" "$project_commit" "$HOME" "$PATH"
do
    if [[ "$export_value" == *','* || "$export_value" == *$'\n'* ]]; then
        echo "SLURM export values cannot contain commas or newlines." >&2
        exit 2
    fi
done
mkdir -m 700 -p "$PROJECT_ROOT/logs/scale-experiment"

submission="$(sbatch --parsable --clusters=gpsc5 \
    --export="PROJECT_ROOT=$PROJECT_ROOT,PROJECT2_STATE_ROOT=$PROJECT2_STATE_ROOT,PREFLIGHT_PDF_LIST=$PREFLIGHT_PDF_LIST,SCALE_PDF_LIST=$SCALE_PDF_LIST,RUN_FAMILY=$RUN_FAMILY,SERVICE_SESSION_ROOT=$session_root,EXPECTED_PROJECT_COMMIT=$project_commit,HOME=$HOME,PATH=$PATH" \
    "$PROJECT_ROOT/slurm/scale-experiment/run_chandra_streaming_controller.sh")"
echo "Chandra streaming controller: ${submission%%;*} on gpsc5"
echo "Service session: $session_root"
