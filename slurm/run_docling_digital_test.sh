#!/bin/bash -l

#SBATCH --job-name=docling-digital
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

PDF_PATH="$PROJECT_ROOT/data/document_routing_sample/pdfs/02_digital_table.pdf"

OUTPUT_FOLDER="$PROJECT_ROOT/outputs/document-routing/docling-digital-table"

PYTHON_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/test_docling_digital.py"


source /fs/ssm/main/opt/anaconda/anaconda3_2023.09/anaconda_2023.09_all/x/etc/profile.d/conda.sh

conda activate canai-docling

source "$HOME/shared_cache_env.sh"


export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"

umask 0002

DOCLING_PYTHON="/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-docling/bin/python"

if [[ ! -x "$DOCLING_PYTHON" ]]; then
    echo "Docling Python was not found: $DOCLING_PYTHON" >&2
    exit 1
fi

echo "Python interpreter: $DOCLING_PYTHON"

"$DOCLING_PYTHON" - <<'PY'
from importlib.metadata import version
import docling

print("Docling version:", version("docling"))
print("Docling import inside SLURM: successful")
PY

"$DOCLING_PYTHON" "$PYTHON_SCRIPT" \
  --pdf "$PDF_PATH" \
  --output-folder "$OUTPUT_FOLDER"

