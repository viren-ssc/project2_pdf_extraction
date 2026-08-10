#!/bin/bash -l

#SBATCH --job-name=granite-chart

#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/docling/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/docling/%x-%j.err

#SBATCH --partition=gpu_v100
#SBATCH --account=ssc_dsai
#SBATCH --time=00:30:00

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:tesla_v100-sxm2-16gb:1

#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"

IMAGE="$PROJECT_ROOT/outputs/document-routing/docling-charts/scanned/picture_1.png"

OUTPUT_FOLDER="$PROJECT_ROOT/outputs/document-routing/granite-charts/scanned"

PYTHON_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/test_granite_chart.py"

PYTHON="/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-granite-v100/bin/python"


source /fs/ssm/main/opt/anaconda/anaconda3_2023.09/anaconda_2023.09_all/x/etc/profile.d/conda.sh

conda activate canai-granite-v100
source "$HOME/shared_cache_env.sh"


# Force the job to use only cached model files.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

umask 0002


echo "Node: $(hostname)"
echo "Python: $PYTHON"

nvidia-smi

"$PYTHON" - <<'PY'
import torch
from importlib.metadata import version

print("PyTorch:", version("torch"))
print("Transformers:", version("transformers"))
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY


"$PYTHON" "$PYTHON_SCRIPT" \
  --image "$IMAGE" \
  --output-folder "$OUTPUT_FOLDER"