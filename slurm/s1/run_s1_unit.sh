#!/bin/bash -l
#SBATCH --job-name=s1-unit
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/s1/%x-%A_%a.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/s1/%x-%A_%a.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

# One array task selects one bookkeeping work unit (UNITS_FILE line = task index + 1):
# CPU extraction, then commit of every document whose model results are ready.
# Rerunning the same array is safe and continues unfinished work.

set -euo pipefail
umask 0077
: "${S1_ROOT:?S1_ROOT was not supplied}"
: "${UNITS_FILE:?UNITS_FILE was not supplied}"
PROJECT_ROOT="${PROJECT_ROOT:-/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction}"
RAG_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python"
CLI="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/warc_pipeline.py"
STAGES="${STAGES:-cpu commit}"

unit="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$UNITS_FILE")"
[[ -n "$unit" ]] || { echo "No unit for task $SLURM_ARRAY_TASK_ID" >&2; exit 2; }

source "$HOME/shared_cache_env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
capacity_blocked=0
for stage in $STAGES
do
    case "$stage" in
        cpu)
            if "$RAG_PYTHON" "$CLI" --root "$S1_ROOT" cpu --unit "$unit" --workers "${EXTRACT_WORKERS:-4}" --capacity-wait "${CAPACITY_WAIT_SECONDS:-5}"; then
                :
            else
                stage_status=$?
                [[ "$stage_status" == 3 ]] || exit "$stage_status"
                capacity_blocked=3
            fi
            ;;
        commit) "$RAG_PYTHON" "$CLI" --root "$S1_ROOT" commit --unit "$unit" ;;
        *) echo "Unknown stage $stage" >&2; exit 2 ;;
    esac
done
exit "$capacity_blocked"
