#!/bin/bash -l

#SBATCH --job-name=docling-models

#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/docling/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/docling/%x-%j.err

#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=01:00:00

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail


# Load shared environment and model-cache paths before activating Conda.
source "$HOME/shared_cache_env.sh"
source /fs/ssm/main/opt/anaconda/anaconda3_2023.09/anaconda_2023.09_all/x/etc/profile.d/conda.sh
conda activate /gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag


# Proxy settings used for external package and model downloads.
export http_proxy="http://webproxy.science.gc.ca:8888/"
export https_proxy="http://webproxy.science.gc.ca:8888/"
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$https_proxy"


# Prevent libraries from using more CPU threads than SLURM assigned.
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"

umask 0002

mkdir -p "$DOCLING_ARTIFACTS_PATH"


echo "Downloading Docling models"
echo "Node: $(hostname)"
echo "Python: $(which python)"
echo "Docling artifacts: $DOCLING_ARTIFACTS_PATH"
echo "Hugging Face cache: $HF_HUB_CACHE"


# Download only the models needed for the first Docling experiment.
docling-tools models download \
    layout \
    tableformer \
    picture_classifier \
    --output-dir "$DOCLING_ARTIFACTS_PATH"


echo
echo "Download completed."
echo "Model folder size:"
du -sh "$DOCLING_ARTIFACTS_PATH"
