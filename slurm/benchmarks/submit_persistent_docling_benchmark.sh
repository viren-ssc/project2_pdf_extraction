#!/bin/bash -l

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction}"
PDF_ROOT="${PDF_ROOT:-$PROJECT_ROOT/samples/warc_pdf_samples/all}"
PDF_LIST="${PDF_LIST:-$PROJECT_ROOT/data/warc_pilot/valid_pdf_list.txt}"
SHARD_SIZE="${SHARD_SIZE:-20}"
CPU_CONCURRENCY="${CPU_CONCURRENCY:-12}"
WORKER="$PROJECT_ROOT/slurm/benchmarks/run_persistent_docling_worker.sh"
BASELINE_WORKER="$PROJECT_ROOT/slurm/warc-pilot/run_warc_pilot_cpu_array.sh"

if (( SHARD_SIZE < 10 || SHARD_SIZE > 50 )); then
    echo "SHARD_SIZE must be between 10 and 50." >&2
    exit 2
fi

for required_file in "$PDF_LIST" "$WORKER" "$BASELINE_WORKER"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done

NUM_PDFS="$(awk 'NF {count += 1} END {print count + 0}' "$PDF_LIST")"

if (( NUM_PDFS == 0 )); then
    echo "Benchmark PDF list is empty." >&2
    exit 2
fi

LAST_PDF_INDEX=$((NUM_PDFS - 1))
NUM_SHARDS=$(((NUM_PDFS + SHARD_SIZE - 1) / SHARD_SIZE))
LAST_SHARD_INDEX=$((NUM_SHARDS - 1))

mkdir -p "$PROJECT_ROOT/logs/benchmarks"
mkdir -p "$PROJECT_ROOT/logs/warc-pilot"

echo "Persistent Docling benchmark"
echo "PDFs:             $NUM_PDFS"
echo "Shard size:       $SHARD_SIZE"
echo "Worker shards:    $NUM_SHARDS"
echo "CPU concurrency:  $CPU_CONCURRENCY"

if (( NUM_SHARDS < CPU_CONCURRENCY )); then
    echo "Warning: the persistent test cannot use the full CPU budget."
    echo "Use at least $((SHARD_SIZE * CPU_CONCURRENCY)) PDFs for a throughput test."
fi

# Run the current one-process-per-PDF implementation first. The persistent
# workers start after it completes so the two measurements do not contend.
BASELINE_JOB="$(
    sbatch \
        --parsable \
        --job-name="docling-baseline" \
        --array="0-${LAST_PDF_INDEX}%${CPU_CONCURRENCY}" \
        --cpus-per-task=2 \
        --mem=7G \
        --export="ALL,PDF_LIST=$PDF_LIST,RUN_PREFIX=docling_baseline" \
        "$BASELINE_WORKER"
)"

PERSISTENT_JOB="$(
    sbatch \
        --parsable \
        --dependency="afterany:$BASELINE_JOB" \
        --array="0-${LAST_SHARD_INDEX}%${CPU_CONCURRENCY}" \
        --export="ALL,PROJECT_ROOT=$PROJECT_ROOT,PDF_ROOT=$PDF_ROOT,PDF_LIST=$PDF_LIST,SHARD_SIZE=$SHARD_SIZE,RUN_PREFIX=docling_persistent" \
        "$WORKER"
)"

echo "Baseline array:   $BASELINE_JOB"
echo "Persistent array: $PERSISTENT_JOB"
echo "The persistent test starts after all baseline tasks finish."
