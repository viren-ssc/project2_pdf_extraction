#!/bin/bash -l

set -euo pipefail

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
PDF_ROOT="$PROJECT_ROOT/samples/warc_pdf_samples/all"
PDF_LIST="${PDF_LIST:-$PROJECT_ROOT/data/warc_pilot/valid_pdf_list.txt}"
SHARD_SIZE="${SHARD_SIZE:-20}"
CPU_CONCURRENCY="${CPU_CONCURRENCY:-12}"
MAX_DOCUMENTS_PER_CONVERTER="${MAX_DOCUMENTS_PER_CONVERTER:-$SHARD_SIZE}"
MAX_PAGES_PER_CONVERTER="${MAX_PAGES_PER_CONVERTER:-500}"
BENCHMARK_RUN_ID="${BENCHMARK_RUN_ID:-}"
MAX_FILE_SIZE="${MAX_FILE_SIZE:-104857600}"
MAX_NUM_PAGES="${MAX_NUM_PAGES:-500}"
WORKER="$PROJECT_ROOT/slurm/benchmarks/run_persistent_docling_worker.sh"
BASELINE_WORKER="$PROJECT_ROOT/slurm/warc-pilot/run_warc_pilot_cpu_array.sh"
VALIDATOR="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/validate_benchmark_manifest.py"
RAG_PYTHON="/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-rag/bin/python"

if [[ "$BENCHMARK_RUN_ID" == "." || "$BENCHMARK_RUN_ID" == ".." || \
      ! "$BENCHMARK_RUN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "BENCHMARK_RUN_ID is required." >&2
    echo "Use only letters, numbers, periods, underscores, and hyphens." >&2
    exit 2
fi

if ! [[ "$SHARD_SIZE" =~ ^[0-9]+$ ]]; then
    echo "SHARD_SIZE must be a decimal integer." >&2
    exit 2
fi

if ! [[ "$CPU_CONCURRENCY" =~ ^[0-9]+$ ]]; then
    echo "CPU_CONCURRENCY must be a decimal integer." >&2
    exit 2
fi

if ! [[ "$MAX_DOCUMENTS_PER_CONVERTER" =~ ^[0-9]+$ ]]; then
    echo "MAX_DOCUMENTS_PER_CONVERTER must be a decimal integer." >&2
    exit 2
fi

if ! [[ "$MAX_PAGES_PER_CONVERTER" =~ ^[0-9]+$ ]]; then
    echo "MAX_PAGES_PER_CONVERTER must be a decimal integer." >&2
    exit 2
fi

if ! [[ "$MAX_FILE_SIZE" =~ ^[0-9]+$ ]]; then
    echo "MAX_FILE_SIZE must be a decimal integer." >&2
    exit 2
fi

if ! [[ "$MAX_NUM_PAGES" =~ ^[0-9]+$ ]]; then
    echo "MAX_NUM_PAGES must be a decimal integer." >&2
    exit 2
fi

SHARD_SIZE=$((10#$SHARD_SIZE))
CPU_CONCURRENCY=$((10#$CPU_CONCURRENCY))
MAX_DOCUMENTS_PER_CONVERTER=$((10#$MAX_DOCUMENTS_PER_CONVERTER))
MAX_PAGES_PER_CONVERTER=$((10#$MAX_PAGES_PER_CONVERTER))
MAX_FILE_SIZE=$((10#$MAX_FILE_SIZE))
MAX_NUM_PAGES=$((10#$MAX_NUM_PAGES))

if (( SHARD_SIZE < 1 || SHARD_SIZE > 50 )); then
    echo "SHARD_SIZE must be between 1 and 50." >&2
    exit 2
fi

if (( CPU_CONCURRENCY < 1 )); then
    echo "CPU_CONCURRENCY must be at least one." >&2
    exit 2
fi

if (( MAX_DOCUMENTS_PER_CONVERTER < 1 )); then
    echo "MAX_DOCUMENTS_PER_CONVERTER must be at least one." >&2
    exit 2
fi

if (( MAX_DOCUMENTS_PER_CONVERTER > SHARD_SIZE )); then
    echo "MAX_DOCUMENTS_PER_CONVERTER cannot exceed SHARD_SIZE." >&2
    exit 2
fi

if (( MAX_PAGES_PER_CONVERTER < 1 )); then
    echo "MAX_PAGES_PER_CONVERTER must be at least one." >&2
    exit 2
fi

if (( MAX_FILE_SIZE < 1 || MAX_NUM_PAGES < 1 )); then
    echo "MAX_FILE_SIZE and MAX_NUM_PAGES must be at least one." >&2
    exit 2
fi

for required_file in \
    "$PDF_LIST" \
    "$WORKER" \
    "$BASELINE_WORKER" \
    "$VALIDATOR" \
    "$RAG_PYTHON"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done

timeout --signal=TERM 15m \
    "$RAG_PYTHON" "$VALIDATOR" \
    --pdf-list "$PDF_LIST" \
    --pdf-root "$PDF_ROOT" \
    --max-file-size "$MAX_FILE_SIZE" \
    --max-num-pages "$MAX_NUM_PAGES"

NUM_PDFS="$(awk 'NF {count += 1} END {print count + 0}' "$PDF_LIST")"

if (( NUM_PDFS == 0 )); then
    echo "Benchmark PDF list is empty." >&2
    exit 2
fi

LAST_PDF_INDEX=$((NUM_PDFS - 1))
NUM_SHARDS=$(((NUM_PDFS + SHARD_SIZE - 1) / SHARD_SIZE))
LAST_SHARD_INDEX=$((NUM_SHARDS - 1))
BASELINE_PREFIX="docling_baseline_${BENCHMARK_RUN_ID}"
PERSISTENT_PREFIX="docling_persistent_${BENCHMARK_RUN_ID}"

SAMPLE_NUMBER=0

while IFS= read -r PDF_NAME || [[ -n "$PDF_NAME" ]]
do
    SAMPLE_NUMBER=$((SAMPLE_NUMBER + 1))
    PDF_STEM="${PDF_NAME%.*}"
    SAFE_STEM="$(
        LC_ALL=C printf '%s' "$PDF_STEM" \
          | tr -cs '[:alnum:]_-' '_' \
          | sed 's/^_*//; s/_*$//'
    )"

    if [[ -z "$SAFE_STEM" ]]; then
        SAFE_STEM="pdf"
    fi

    BASELINE_FOLDER="$(
        printf '%s/%s_%03d_%s' \
            "$PROJECT_ROOT/outputs/final" \
            "$BASELINE_PREFIX" \
            "$SAMPLE_NUMBER" \
            "$SAFE_STEM"
    )"
    PERSISTENT_FOLDER="$(
        printf '%s/%s_%06d_%s' \
            "$PROJECT_ROOT/outputs/final" \
            "$PERSISTENT_PREFIX" \
            "$SAMPLE_NUMBER" \
            "$SAFE_STEM"
    )"

    if [[ -e "$BASELINE_FOLDER" || -e "$PERSISTENT_FOLDER" ]]; then
        echo "Benchmark output already exists for run $BENCHMARK_RUN_ID:" >&2
        echo "  $BASELINE_FOLDER" >&2
        echo "  $PERSISTENT_FOLDER" >&2
        echo "Choose a new BENCHMARK_RUN_ID before submitting." >&2
        exit 2
    fi
done < "$PDF_LIST"

mkdir -p "$PROJECT_ROOT/logs/benchmarks"
mkdir -p "$PROJECT_ROOT/logs/warc-pilot"

echo "Persistent Docling benchmark"
echo "PDFs:             $NUM_PDFS"
echo "Shard size:       $SHARD_SIZE"
echo "Worker shards:    $NUM_SHARDS"
echo "CPU concurrency:  $CPU_CONCURRENCY"
echo "Documents/load:   $MAX_DOCUMENTS_PER_CONVERTER"
echo "Pages/load:       $MAX_PAGES_PER_CONVERTER"
echo "Benchmark run ID: $BENCHMARK_RUN_ID"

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
        --export="ALL,PDF_LIST=$PDF_LIST,RUN_PREFIX=$BASELINE_PREFIX" \
        "$BASELINE_WORKER"
)"

PERSISTENT_JOB="$(
    sbatch \
        --parsable \
        --dependency="afterany:$BASELINE_JOB" \
        --array="0-${LAST_SHARD_INDEX}%${CPU_CONCURRENCY}" \
        --export="ALL,PROJECT_ROOT=$PROJECT_ROOT,PDF_ROOT=$PDF_ROOT,PDF_LIST=$PDF_LIST,SHARD_SIZE=$SHARD_SIZE,RUN_PREFIX=$PERSISTENT_PREFIX,MAX_DOCUMENTS_PER_CONVERTER=$MAX_DOCUMENTS_PER_CONVERTER,MAX_PAGES_PER_CONVERTER=$MAX_PAGES_PER_CONVERTER,MAX_FILE_SIZE=$MAX_FILE_SIZE,MAX_NUM_PAGES=$MAX_NUM_PAGES" \
        "$WORKER"
)"

echo "Baseline array:   $BASELINE_JOB"
echo "Persistent array: $PERSISTENT_JOB"
echo "The persistent test starts after all baseline tasks finish."
