# Reusable GPU allocation test

This experiment checks whether GPSC7 permits multiple `srun` job steps inside
one existing A100 allocation. Confirm the requested duration and GPU count with
the cluster administrators before extending the test. Reserved idle GPUs are
still charged to the project and are unavailable to other queued work.

Run all commands from the repository root on the HPC login node. First create
the log directory because Slurm opens log files before starting the script:

```bash
mkdir -p logs/hoarding-gpu-test
sbatch -M gpsc7 hoarding-gpu-test/hold_gpu_allocation.sh
```

The test defaults to two A100 GPUs for 30 minutes. Wait for the allocation to
reach `RUNNING`, replacing `123456` with the ID printed by `sbatch`:

```bash
squeue -M gpsc7 -j 123456
```

Check one GPU with the default `nvidia-smi` command:

```bash
bash hoarding-gpu-test/run_gpu_step.sh 123456
```

Run two independent one-GPU steps concurrently:

```bash
bash hoarding-gpu-test/run_gpu_step.sh 123456 \
  bash -lc 'echo "$CUDA_VISIBLE_DEVICES"; nvidia-smi; sleep 60' \
  > logs/hoarding-gpu-test/step-1.log 2>&1 &
step_one_pid=$!

bash hoarding-gpu-test/run_gpu_step.sh 123456 \
  bash -lc 'echo "$CUDA_VISIBLE_DEVICES"; nvidia-smi; sleep 60' \
  > logs/hoarding-gpu-test/step-2.log 2>&1 &
step_two_pid=$!

wait "$step_one_pid" "$step_two_pid"
```

`--exclusive --exact` lets Slurm assign disjoint resources to concurrent
steps. Do not use `--overlap` for independent GPU programs because it permits
resource sharing between steps.

The step request can be adjusted without editing the script:

```bash
STEP_CPUS=4 STEP_MEMORY=24G STEP_GPUS=1 \
  bash hoarding-gpu-test/run_gpu_step.sh 123456 python my_gpu_program.py
```

An authorized larger allocation can be requested by overriding the `#SBATCH`
defaults on submission. The parent allocation must contain enough CPUs and
memory for all simultaneous steps:

```bash
sbatch -M gpsc7 \
  --gres=gpu:4 \
  --cpus-per-task=16 \
  --mem=128G \
  --time=7-00:00:00 \
  hoarding-gpu-test/hold_gpu_allocation.sh
```

The cluster may reject the one-week wall time because partition and quality of
service limits take precedence. Stop the allocation as soon as the work ends:

```bash
scancel -M gpsc7 123456
```
