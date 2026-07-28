#!/bin/bash -l

#SBATCH --job-name=docling-charts
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/docling/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/docling/%x-%j.err

#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=00:30:00

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"

DIGITAL_PDF="$PROJECT_ROOT/data/document_routing_sample/pdfs/04_digital_chart.pdf"
SCANNED_PDF="$PROJECT_ROOT/data/document_routing_sample/pdfs/04_scanned_chart.pdf"

GROUND_TRUTH="$PROJECT_ROOT/data/document_routing_sample/ground_truth/expected_content.json"

OUTPUT_ROOT="$PROJECT_ROOT/outputs/document-routing/docling-charts"

PYTHON_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/test_docling_charts.py"

DOCLING_PYTHON="/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-docling/bin/python"


source /fs/ssm/main/opt/anaconda/anaconda3_2023.09/anaconda_2023.09_all/x/etc/profile.d/conda.sh

conda activate canai-docling

source "$HOME/shared_cache_env.sh"


export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"

umask 0002


for required_file in \
    "$DIGITAL_PDF" \
    "$SCANNED_PDF" \
    "$GROUND_TRUTH" \
    "$PYTHON_SCRIPT"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done


if [[ ! -x "$DOCLING_PYTHON" ]]; then
    echo "Docling Python not found: $DOCLING_PYTHON" >&2
    exit 1
fi


if ! command -v tesseract >/dev/null; then
    echo "Tesseract was not found on PATH." >&2
    exit 1
fi


echo "Python interpreter: $DOCLING_PYTHON"
echo "Tesseract: $(command -v tesseract)"
tesseract --version | head -n 1


"$DOCLING_PYTHON" - <<'PY'
from importlib.metadata import version
import docling

print("Docling version:", version("docling"))
print("Docling import inside SLURM: successful")
PY


rm -rf "$OUTPUT_ROOT"


"$DOCLING_PYTHON" "$PYTHON_SCRIPT" \
    --digital-pdf "$DIGITAL_PDF" \
    --scanned-pdf "$SCANNED_PDF" \
    --ground-truth-json "$GROUND_TRUTH" \
    --output-root "$OUTPUT_ROOT" \
    --languages eng fra
