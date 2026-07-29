#!/bin/bash -l

#SBATCH --job-name=docling-scanned
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/docling/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/docling/%x-%j.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
PDF_PATH="$PROJECT_ROOT/data/document_routing_sample/pdfs/02_scanned_table.pdf"
REFERENCE_CSV="$PROJECT_ROOT/outputs/document-routing/docling-digital-table/table_1.csv"
OUTPUT_FOLDER="$PROJECT_ROOT/outputs/document-routing/docling-scanned-table"
PYTHON_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/test_docling_scanned.py"
DOCLING_PYTHON="/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-docling/bin/python"

source /fs/ssm/main/opt/anaconda/anaconda3_2023.09/anaconda_2023.09_all/x/etc/profile.d/conda.sh
conda activate canai-docling
source "$HOME/shared_cache_env.sh"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"
umask 0002

test -x "$DOCLING_PYTHON" || {
    echo "Docling Python was not found: $DOCLING_PYTHON" >&2
    exit 1
}

test -f "$PDF_PATH" || {
    echo "Scanned PDF was not found: $PDF_PATH" >&2
    exit 1
}

test -f "$REFERENCE_CSV" || {
    echo "Reference CSV was not found: $REFERENCE_CSV" >&2
    exit 1
}

command -v tesseract >/dev/null || {
    echo "Tesseract was not found on PATH." >&2
    exit 1
}

echo "Python interpreter: $DOCLING_PYTHON"
echo "Tesseract: $(command -v tesseract)"
tesseract --version | head -n 1

echo "Installed OCR languages:"
tesseract --list-langs

"$DOCLING_PYTHON" - <<'PY'
from importlib.metadata import version
import docling

print("Docling version:", version("docling"))
print("Docling import inside SLURM: successful")
PY

"$DOCLING_PYTHON" "$PYTHON_SCRIPT"   --pdf "$PDF_PATH"   --output-folder "$OUTPUT_FOLDER"   --reference-csv "$REFERENCE_CSV"   --languages eng fra
