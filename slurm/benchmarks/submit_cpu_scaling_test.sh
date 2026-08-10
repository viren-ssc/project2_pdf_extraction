#!/bin/bash -l

set -euo pipefail

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"

PDF_LIST="$PROJECT_ROOT/data/cpu_benchmark/benchmark_pdf_list.txt"

WORKER="$PROJECT_ROOT/slurm/warc-pilot/run_warc_pilot_cpu_array.sh"

RESULT_DIR="$PROJECT_ROOT/results/cpu_benchmark"

mkdir -p "$RESULT_DIR"

NUM_PDFS="$(
    awk 'NF {n++} END {print n+0}' "$PDF_LIST"
)"

if (( NUM_PDFS == 0 )); then
    echo "Benchmark list is empty."
    exit 1
fi

LAST_INDEX=$((NUM_PDFS - 1))

echo "Benchmark PDFs: $NUM_PDFS"
echo "CPU budget:     8 cores"
echo

# ------------------------------------------------------------
# 1 CPU per PDF
#
# 8 simultaneous PDFs × 1 CPU = max 8 CPUs
# ------------------------------------------------------------

JOB_1="$(
    sbatch \
        --parsable \
        --job-name="cpu-bench-1c" \
        --array="0-${LAST_INDEX}%8" \
        --cpus-per-task=1 \
        --mem=16G \
        --export="ALL,PDF_LIST=$PDF_LIST,RUN_PREFIX=cpu_bench_1c" \
        "$WORKER"
)"

echo "1 CPU/PDF:  $JOB_1"


# ------------------------------------------------------------
# 2 CPUs per PDF
#
# 4 simultaneous PDFs × 2 CPUs = max 8 CPUs
#
# Wait for test 1 to finish so tests do not compete.
# ------------------------------------------------------------

JOB_2="$(
    sbatch \
        --parsable \
        --job-name="cpu-bench-2c" \
        --dependency="afterany:$JOB_1" \
        --array="0-${LAST_INDEX}%4" \
        --cpus-per-task=2 \
        --mem=16G \
        --export="ALL,PDF_LIST=$PDF_LIST,RUN_PREFIX=cpu_bench_2c" \
        "$WORKER"
)"

echo "2 CPUs/PDF: $JOB_2"


# ------------------------------------------------------------
# 4 CPUs per PDF
#
# 2 simultaneous PDFs × 4 CPUs = max 8 CPUs
# ------------------------------------------------------------

JOB_4="$(
    sbatch \
        --parsable \
        --job-name="cpu-bench-4c" \
        --dependency="afterany:$JOB_2" \
        --array="0-${LAST_INDEX}%2" \
        --cpus-per-task=4 \
        --mem=16G \
        --export="ALL,PDF_LIST=$PDF_LIST,RUN_PREFIX=cpu_bench_4c" \
        "$WORKER"
)"

echo "4 CPUs/PDF: $JOB_4"


cat > "$RESULT_DIR/job_ids.env" <<EOF
CPU1_JOB=$JOB_1
CPU2_JOB=$JOB_2
CPU4_JOB=$JOB_4
EOF

echo
echo "Job IDs saved to:"
echo "$RESULT_DIR/job_ids.env"
echo
echo "Tests run sequentially:"
echo "1 CPU/PDF -> 2 CPUs/PDF -> 4 CPUs/PDF"
