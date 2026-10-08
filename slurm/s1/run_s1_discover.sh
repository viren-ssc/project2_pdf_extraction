#!/bin/bash -l
#SBATCH --job-name=s1-discover
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/s1/%x-%A_%a.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/s1/%x-%A_%a.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

# One array task scans one archive directory (read-only) into one shard.
# INPUTS_FILE lines: <label><TAB><archive directory>[<TAB><max archives>]

set -euo pipefail
umask 0077
: "${S1_ROOT:?S1_ROOT was not supplied}"
: "${INPUTS_FILE:?INPUTS_FILE was not supplied}"
PROJECT_ROOT="${PROJECT_ROOT:-/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction}"
RAG_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python"

line="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$INPUTS_FILE")"
[[ -n "$line" ]] || { echo "No input line for task $SLURM_ARRAY_TASK_ID" >&2; exit 2; }
IFS=$'\t' read -r label directory limit <<< "$line"

export PYTHONDONTWRITEBYTECODE=1
"$RAG_PYTHON" "$PROJECT_ROOT/scripts/text-extraction/document-routing/final/warc_pipeline.py" \
    --root "$S1_ROOT" discover --label "$label" --input "$directory" --limit "${limit:-0}"
