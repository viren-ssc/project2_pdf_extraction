#!/bin/bash -l

# ---------------------------------------------------------
# SLURM resource settings
# ---------------------------------------------------------

# Start the job with a controlled environment.
#SBATCH --export=USER,LOGNAME,HOME,MAIL,PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

#SBATCH --job-name=hybrid-pdf-extraction

# %x = job name
# %A = main array job ID
# %a = individual array task ID
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/tesseract/%x-%A_%a.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/tesseract/%x-%A_%a.err

# Tesseract runs on CPUs, so use the standard CPU partition.
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai

# Maximum runtime allowed for each individual PDF task.
#SBATCH --time=01:00:00

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4000M

# Do not automatically restart a failed task.
#SBATCH --no-requeue

# Container used by the compute node.
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"


# Stop immediately if:
# - a command fails,
# - an undefined variable is used,
# - or one command in a pipeline fails.
set -euo pipefail


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"

# This file contains one absolute PDF path per line.
PDF_LIST="$PROJECT_ROOT/experiments/tesseract-hybrid/scripts/hybrid_pdf_list.txt"

# Python worker that processes one PDF.
PYTHON_SCRIPT="$PROJECT_ROOT/experiments/tesseract-hybrid/scripts/process_one_pdf.py"

# All tasks in the same array write under the same run folder.
RUN_OUTPUT="$PROJECT_ROOT/experiments/tesseract-hybrid/outputs/run_${SLURM_ARRAY_JOB_ID}"


# ---------------------------------------------------------
# Optional arguments
# ---------------------------------------------------------

# Arguments supplied after the .sh filename:
#
# $1 = Tesseract language
# $2 = rendering DPI
# $3 = optional maximum number of pages
#
# For all pages, do not provide the third argument.

OCR_LANGUAGE="${1:-eng+fra}"
OCR_DPI="${2:-300}"
MAX_PAGES="${3:-}"


# ---------------------------------------------------------
# Validate required files and folders
# ---------------------------------------------------------

if [[ ! -f "$PDF_LIST" ]]; then
    echo "PDF list does not exist: $PDF_LIST"
    exit 1
fi

if [[ ! -f "$PYTHON_SCRIPT" ]]; then
    echo "Python script does not exist: $PYTHON_SCRIPT"
    exit 1
fi

mkdir -p "$RUN_OUTPUT"


# ---------------------------------------------------------
# Activate the Conda environment
# ---------------------------------------------------------

source "$HOME/shared_cache_env.sh"
source /fs/ssm/main/opt/anaconda/anaconda3_2023.09/anaconda_2023.09_all/x/etc/profile.d/conda.sh
conda activate /gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag


# Prevent Tesseract from using more CPU threads than SLURM
# assigned to this task.
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"


# ---------------------------------------------------------
# Select the PDF for this array task
# ---------------------------------------------------------

# Array task IDs start at 0.
# File line numbers start at 1.
PDF_LINE_NUMBER=$((SLURM_ARRAY_TASK_ID + 1))

PDF_PATH=$(sed -n "${PDF_LINE_NUMBER}p" "$PDF_LIST")


if [[ -z "$PDF_PATH" ]]; then
    echo "No PDF path found on line $PDF_LINE_NUMBER"
    echo "Array task ID: $SLURM_ARRAY_TASK_ID"
    exit 1
fi

if [[ ! -f "$PDF_PATH" ]]; then
    echo "PDF does not exist: $PDF_PATH"
    exit 1
fi


# ---------------------------------------------------------
# Print job information to the log
# ---------------------------------------------------------

echo "================================================"
echo "Hybrid PDF extraction task"
echo "================================================"
echo "Array job ID: $SLURM_ARRAY_JOB_ID"
echo "Array task ID: $SLURM_ARRAY_TASK_ID"
echo "SLURM job ID: $SLURM_JOB_ID"
echo "Compute node: $(hostname)"
echo "PDF list line: $PDF_LINE_NUMBER"
echo "PDF: $PDF_PATH"
echo "Language: $OCR_LANGUAGE"
echo "DPI: $OCR_DPI"
echo "Maximum pages: ${MAX_PAGES:-all}"
echo "Output folder: $RUN_OUTPUT"

echo
echo "Python:"
which python
python --version

echo
echo "Tesseract:"
which tesseract
tesseract --version


# ---------------------------------------------------------
# Build the Python command
# ---------------------------------------------------------

COMMAND=(
    python
    "$PYTHON_SCRIPT"
    --pdf "$PDF_PATH"
    --output-root "$RUN_OUTPUT"
    --language "$OCR_LANGUAGE"
    --dpi "$OCR_DPI"
    --psm 3
    --min-text-characters 20
)


# Add the page limit only when one was provided.
# For the full run, this section does nothing.
if [[ -n "$MAX_PAGES" ]]; then
    COMMAND+=(
        --max-pages "$MAX_PAGES"
    )
fi


# ---------------------------------------------------------
# Run the hybrid extraction
# ---------------------------------------------------------

echo
echo "Starting extraction..."
echo

"${COMMAND[@]}"

echo
echo "Array task finished successfully."
