#!/bin/bash -l

#SBATCH --job-name=warc-html-final
#SBATCH --account=ssc_dsai
#SBATCH --partition=standard
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/warc-pilot/warc-html-final-%j.out
#SBATCH --error=logs/warc-pilot/warc-html-final-%j.err

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/canai_projects/project2_pdf_extraction}"
PROJECT2_STORAGE_ROOT="${PROJECT2_STORAGE_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache}"
PROJECT2_OUTPUT_ROOT="${PROJECT2_OUTPUT_ROOT:-$PROJECT2_STORAGE_ROOT/project2-final-outputs}"

DOCLING_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-docling/bin/python"

PIPELINE="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/pipeline.py"

cd "$PROJECT_ROOT"

if [[ ! -x "$DOCLING_PYTHON" ]]; then
    echo "Docling Python was not found:"
    echo "$DOCLING_PYTHON"
    exit 1
fi

if [[ ! -f "$PIPELINE" ]]; then
    echo "Pipeline was not found:"
    echo "$PIPELINE"
    exit 1
fi

echo "Project root:     $PROJECT_ROOT"
echo "Pipeline:         $PIPELINE"
echo "Pipeline version:"

grep 'PIPELINE_VERSION' "$PIPELINE" | head -n 1

echo

completed=0
skipped=0
failed=0

while IFS= read -r -d '' run_folder
do
    manifest="$run_folder/routing_manifest.json"
    document="$run_folder/document.md"

    if [[ ! -s "$manifest" || ! -s "$document" ]]; then
        echo "[SKIP] Incomplete output: $run_folder"
        skipped=$((skipped + 1))
        continue
    fi

    echo
    echo "============================================================"
    echo "[RUN] $run_folder"
    echo "============================================================"

    if "$DOCLING_PYTHON" "$PIPELINE" \
        finalize \
        --output-folder "$run_folder" \
        --trusted-output-root "$PROJECT2_OUTPUT_ROOT"
    then
        echo "[DONE] $run_folder"
        completed=$((completed + 1))
    else
        echo "[FAILED] $run_folder" >&2
        failed=$((failed + 1))
    fi

done < <(
    find "$PROJECT2_OUTPUT_ROOT" \
      -mindepth 1 \
      -maxdepth 1 \
      -type d \
      -name 'warc_pilot_*' \
      -print0 \
      | sort -z
)

echo
echo "============================================================"
echo "Re-finalization summary"
echo "============================================================"
echo "Completed: $completed"
echo "Skipped:   $skipped"
echo "Failed:    $failed"

if (( failed > 0 )); then
    exit 1
fi
