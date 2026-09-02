# Reusing a GPU allocation on Slurm

I tested this on the GPSC7 A100 partition. The idea is to submit one small job
that keeps a GPU allocation open, then run our actual programs inside it with
`srun`. This means we do not request a new GPU allocation for every program.

## Read this before submitting

- Start with the two-GPU, 30-minute test described below.
- Confirm how many GPUs, CPU cores, and how much memory the real programs need.
- Make sure all simultaneous programs fit within the holding job's resources.
- Confirm that the requested wall time is allowed on the partition.
- Use `srun` for work inside the allocation. Using `sbatch` creates a new job
  that returns to the normal queue.
- Save results regularly because Slurm stops every program when the holding
  job reaches its time limit.
- Release the allocation as soon as the work is complete.

## How the holding job works

The holding job is basically a loop like this:

```python
import time

while True:
    time.sleep(60)
```

The loop does not use the GPUs. It only keeps the parent Slurm job running.
The real programs are started separately inside that job.

## Step 1: Submit the test holder

Run these commands from the project folder on the HPC login node:

```bash
mkdir -p logs/hoarding-gpu-test
sbatch -M gpsc7 hoarding-gpu-test/hold_gpu_allocation.sh
```

The test holder requests two A100 GPUs, eight CPU cores, 64 GB of memory, and
30 minutes. Slurm prints a job number similar to this:

```text
Submitted batch job 123456 on cluster gpsc7
```

Save the number printed for your job:

```bash
allocation_id=123456
```

Check its status:

```bash
squeue -M gpsc7 -j "$allocation_id"
```

Wait until the state says `RUNNING`. If it says `PENDING`, Slurm has not
assigned the GPUs yet.

## Step 2: Test one GPU

Run this exact command:

```bash
bash hoarding-gpu-test/run_gpu_step.sh "$allocation_id"
```

This runs `nvidia-smi` on one reserved GPU. If the GPU information appears,
the reusable allocation is working.

## Step 3: Run the actual program

For a Python file named `actualwork.py`, run:

```bash
STEP_CPUS=4 STEP_MEMORY=24G STEP_GPUS=1 \
  bash hoarding-gpu-test/run_gpu_step.sh "$allocation_id" \
  bash -lc 'source "$HOME/shared_cache_env.sh"; python actualwork.py'
```

Replace `actualwork.py` with the real script name. The settings mean:

- `STEP_CPUS=4` gives this program four CPU cores.
- `STEP_MEMORY=24G` gives this program 24 GB of regular RAM.
- `STEP_GPUS=1` gives this program one GPU.

These settings do not request new resources. They divide the resources that
already belong to the holding job.

The test holder has two GPUs, so two programs can run at the same time when
each asks for one GPU. To run a program in the background and save its output:

```bash
STEP_CPUS=4 STEP_MEMORY=24G STEP_GPUS=1 \
  bash hoarding-gpu-test/run_gpu_step.sh "$allocation_id" \
  bash -lc 'source "$HOME/shared_cache_env.sh"; python actualwork.py' \
  > logs/hoarding-gpu-test/actualwork.log 2>&1 &
```

Check all programs running inside the holder:

```bash
squeue -M gpsc7 --steps -j "$allocation_id"
```

The combined resources cannot exceed what the holder owns. In this test, two
programs can each use four CPU cores, 24 GB of RAM, and one GPU. A third GPU
program waits until one of the first two finishes.

## Common problems

- `No such file or directory` usually means the Python filename or environment
  is wrong. Do not copy a placeholder such as `/path/to/python`.
- If the allocation cannot be found, check the job number and make sure it was
  submitted to GPSC7.
- If a new step waits, the existing steps may already be using all the GPUs,
  CPU cores, or memory.
- Different programs may both show their assigned GPU as GPU 0. This is normal.
  Slurm gives each program a private view of its assigned GPU.
- Python imports can take a while. Check `squeue` before pressing Ctrl+C because
  Ctrl+C may interrupt the current `srun` command.

## Step 4: Release the GPUs

Cancel the holding job as soon as the work is complete:

```bash
scancel -M gpsc7 "$allocation_id"
```

Confirm that the job is gone:

```bash
squeue -M gpsc7 -j "$allocation_id"
```

For a larger run, the GPU count and time can be changed during submission. Do
that only after confirming the cluster limit and having enough real work ready
to use the requested resources.
