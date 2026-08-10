#!/bin/bash -l

#SBATCH --job-name=granite-download
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/docling/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/docling/%x-%j.err

#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=02:00:00

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"

PYTHON_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/download_granite.py"

PYTHON="/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-docling/bin/python"


source /fs/ssm/main/opt/anaconda/anaconda3_2023.09/anaconda_2023.09_all/x/etc/profile.d/conda.sh

conda activate canai-docling
source "$HOME/shared_cache_env.sh"


export http_proxy="http://webproxy.science.gc.ca:8888/"
export https_proxy="http://webproxy.science.gc.ca:8888/"
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$https_proxy"

umask 0002


echo "Python: $PYTHON"
echo "Hugging Face cache: $HF_HUB_CACHE"

"$PYTHON" "$PYTHON_SCRIPT"