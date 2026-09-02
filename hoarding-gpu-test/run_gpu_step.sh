#!/bin/bash

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <allocation-job-id> [command ...]" >&2
    exit 2
fi

ALLOCATION_JOB_ID="$1"
shift

if [[ ! "$ALLOCATION_JOB_ID" =~ ^[0-9]+$ ]]; then
    echo "Allocation job ID must contain digits only: $ALLOCATION_JOB_ID" >&2
    exit 2
fi

STEP_CPUS="${STEP_CPUS:-2}"
STEP_MEMORY="${STEP_MEMORY:-8G}"
STEP_GPUS="${STEP_GPUS:-1}"
SLURM_CLUSTER="${SLURM_CLUSTER:-gpsc7}"

JOB_DETAILS=$(squeue \
    --clusters="$SLURM_CLUSTER" \
    --jobs="$ALLOCATION_JOB_ID" \
    --noheader \
    --format='%T|%u' | head -n 1)

if [[ -z "$JOB_DETAILS" ]]; then
    echo "Allocation $ALLOCATION_JOB_ID was not found on $SLURM_CLUSTER." >&2
    exit 1
fi

IFS='|' read -r JOB_STATE JOB_USER <<< "$JOB_DETAILS"

if [[ "$JOB_USER" != "$USER" ]]; then
    echo "Allocation $ALLOCATION_JOB_ID belongs to $JOB_USER, not $USER." >&2
    exit 1
fi

if [[ "$JOB_STATE" != "RUNNING" ]]; then
    echo "Allocation $ALLOCATION_JOB_ID is $JOB_STATE, not RUNNING." >&2
    exit 1
fi

if [[ $# -eq 0 ]]; then
    set -- nvidia-smi
fi

echo "Starting a $STEP_GPUS GPU step in allocation $ALLOCATION_JOB_ID."

srun \
    --clusters="$SLURM_CLUSTER" \
    --jobid="$ALLOCATION_JOB_ID" \
    --exclusive \
    --exact \
    --ntasks=1 \
    --cpus-per-task="$STEP_CPUS" \
    --mem="$STEP_MEMORY" \
    --gres="gpu:$STEP_GPUS" \
    "$@"
