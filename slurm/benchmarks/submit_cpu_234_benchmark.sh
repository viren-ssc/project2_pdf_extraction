#!/bin/bash -l

set -euo pipefail

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"

PDF_LIST="$PROJECT_ROOT/data/cpu_benchmark/benchmark_24_pdf_list.txt"

WORKER="$PROJECT_ROOT/slurm/warc-pilot/run_warc_pilot_cpu_array.sh"

RESULT_DIR="$PROJECT_ROOT/results/cpu_benchmark_234"

mkdir -p "$RESULT_DIR"

NUM_PDFS="$(
    awk 'NF {n++} END {print n+0}' "$PDF_LIST"
)"

if (( NUM_PDFS != 24 )); then
    echo "Expected 24 PDFs, found $NUM_PDFS."
    exit 1
fi

LAST_INDEX=$((NUM_PDFS - 1))

echo "Running CPU throughput benchmark"
echo "PDFs:       $NUM_PDFS"
echo "CPU budget: 24 cores"
echo "Memory/PDF: 7G"
echo


# ============================================================
# Test A
# 2 CPUs/PDF × 12 simultaneous = 24 CPUs
# ============================================================

JOB_2="$(
    sbatch \
        --parsable \
        --job-name="bench-2cpu" \
        --array="0-${LAST_INDEX}%12" \
        --cpus-per-task=2 \
        --mem=7G \
        --export="ALL,PDF_LIST=$PDF_LIST,RUN_PREFIX=cpu_bench_2c" \
        "$WORKER"
)"

echo "2 CPU/PDF job: $JOB_2"


# ============================================================
# Test B
# 3 CPUs/PDF × 8 simultaneous = 24 CPUs
# Runs only after Test A completes.
# ============================================================

JOB_3="$(
    sbatch \
        --parsable \
        --job-name="bench-3cpu" \
        --dependency="afterany:$JOB_2" \
        --array="0-${LAST_INDEX}%8" \
        --cpus-per-task=3 \
        --mem=7G \
        --export="ALL,PDF_LIST=$PDF_LIST,RUN_PREFIX=cpu_bench_3c" \
        "$WORKER"
)"

echo "3 CPU/PDF job: $JOB_3"


# ============================================================
# Test C
# 4 CPUs/PDF × 6 simultaneous = 24 CPUs
# Runs only after Test B completes.
# ============================================================

JOB_4="$(
    sbatch \
        --parsable \
        --job-name="bench-4cpu" \
        --dependency="afterany:$JOB_3" \
        --array="0-${LAST_INDEX}%6" \
        --cpus-per-task=4 \
        --mem=7G \
        --export="ALL,PDF_LIST=$PDF_LIST,RUN_PREFIX=cpu_bench_4c" \
        "$WORKER"
)"

echo "4 CPU/PDF job: $JOB_4"


cat > "$RESULT_DIR/job_ids.env" <<EOF
CPU2_JOB=$JOB_2
CPU3_JOB=$JOB_3
CPU4_JOB=$JOB_4
EOF

echo
echo "Job IDs saved to:"
echo "$RESULT_DIR/job_ids.env"
