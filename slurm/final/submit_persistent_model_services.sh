#!/bin/bash

set -euo pipefail

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
CHANDRA_SCRIPT="$PROJECT_ROOT/slurm/final/run_chandra_vllm.sh"
GRANITE_SCRIPT="$PROJECT_ROOT/slurm/final/run_granite_vllm.sh"

for required_file in "$CHANDRA_SCRIPT" "$GRANITE_SCRIPT"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required service script is missing: $required_file" >&2
        exit 1
    fi
done

# Each array element owns one 40 GB A100 and loads one complete model replica.
chandra_job="$(sbatch --parsable --array=0-3 "$CHANDRA_SCRIPT")"
granite_job="$(sbatch --parsable --array=0-3 "$GRANITE_SCRIPT")"
printf 'Chandra service array: %s\n' "$chandra_job"
printf 'Granite service array: %s\n' "$granite_job"
