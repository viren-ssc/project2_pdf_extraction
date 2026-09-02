#!/bin/bash -l

#SBATCH --job-name=reusable-gpu-test
#SBATCH --output=logs/hoarding-gpu-test/%x-%j.out
#SBATCH --error=logs/hoarding-gpu-test/%x-%j.err
#SBATCH --partition=gpu_a100
#SBATCH --account=ssc_dsai__gpu_a100
#SBATCH --clusters=gpsc7
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:2
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu24.04"

set -euo pipefail

# Keep the parent allocation alive without creating an srun step. Separate
# run_gpu_step.sh invocations divide its GPUs, CPUs, and memory into job steps.
echo "Allocation $SLURM_JOB_ID is ready on $SLURM_JOB_NODELIST."
echo "Launch work with: bash hoarding-gpu-test/run_gpu_step.sh $SLURM_JOB_ID <command>"

while true; do
    sleep 60
done
