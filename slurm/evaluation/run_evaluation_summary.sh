#!/bin/bash -l

#SBATCH --job-name=synthetic-eval
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/evaluation/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/evaluation/%x-%j.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-docling/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    echo "Shared Docling Python is missing or not executable: $PYTHON" >&2
    exit 1
fi

EVALUATOR="$PROJECT_ROOT/scripts/evaluation/evaluate_unified_outputs.py"
MANIFEST="$PROJECT_ROOT/scripts/evaluation/evaluation_manifest.json"
GROUND_TRUTH="$PROJECT_ROOT/data/document_routing_sample/ground_truth/expected_content.json"
PAGE_LABELS="$PROJECT_ROOT/data/document_routing_sample/ground_truth/page_labels.csv"
RUNS_ROOT="$PROJECT_ROOT/outputs/unified"
OUTPUT_FOLDER="$PROJECT_ROOT/outputs/evaluation"

mkdir -p "$PROJECT_ROOT/logs/evaluation"
mkdir -p "$OUTPUT_FOLDER"

for required_file in \
    "$EVALUATOR" \
    "$MANIFEST" \
    "$GROUND_TRUTH" \
    "$PAGE_LABELS"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done

"$PYTHON" "$EVALUATOR" \
    --project-root "$PROJECT_ROOT" \
    --manifest "$MANIFEST" \
    --ground-truth "$GROUND_TRUTH" \
    --page-labels "$PAGE_LABELS" \
    --runs-root "$RUNS_ROOT" \
    --output-folder "$OUTPUT_FOLDER"
