#!/bin/bash -l

#SBATCH --job-name=pdf-a100-test
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/final/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/final/%x-%j.err
#SBATCH --partition=gpu_a100
#SBATCH --account=ssc_dsai__gpu_a100
#SBATCH --clusters=gpsc7
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=7G
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04_nvidia_580"

set -euo pipefail

GRANITE_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-granite-v100/bin/python"

source "$HOME/shared_cache_env.sh"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"

if [[ ! -x "$GRANITE_PYTHON" ]]; then
    echo "Granite Python was not found: $GRANITE_PYTHON" >&2
    exit 1
fi

nvidia-smi

"$GRANITE_PYTHON" - <<'PY'
import torch
import transformers


if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available in the Granite environment")

device = torch.cuda.current_device()
properties = torch.cuda.get_device_properties(device)
capability = torch.cuda.get_device_capability(device)

print(f"PyTorch: {torch.__version__}")
print(f"Transformers: {transformers.__version__}")
print(f"CUDA runtime: {torch.version.cuda}")
print(f"GPU: {properties.name}")
print(f"GPU memory bytes: {properties.total_memory}")
print(f"Compute capability: {capability[0]}.{capability[1]}")

if "A100" not in properties.name.upper():
    raise RuntimeError(f"Expected an A100 GPU, found {properties.name}")

if capability != (8, 0):
    raise RuntimeError(
        f"Expected A100 compute capability 8.0, found {capability}"
    )

values = torch.tensor([1, 2, 3], device="cuda")
result = int((values * 2).sum().item())
torch.cuda.synchronize()

if result != 12:
    raise RuntimeError(f"Unexpected CUDA calculation result: {result}")

print("A100 environment test passed.")
PY
