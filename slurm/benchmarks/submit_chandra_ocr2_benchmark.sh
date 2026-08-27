#!/bin/bash -l

set -euo pipefail

if (( $# != 3 )); then
    echo "Usage: bash $0 <manifest.json> <run-name> <qwen-vllm-result-dir>" >&2
    exit 2
fi

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
BENCHMARK_SCRIPT="$PROJECT_ROOT/scripts/benchmarks/chandra_ocr2_benchmark.py"
WORKER="$PROJECT_ROOT/slurm/benchmarks/run_chandra_ocr2_vllm.sh"
CHANDRA_PYTHON="${CHANDRA_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/vib000/.conda/envs/canai-chandra-ocr2/bin/python}"
CHANDRA_CLUSTER="${CHANDRA_CLUSTER:-gpsc7}"
CHANDRA_JOB_TIME="${CHANDRA_JOB_TIME:-12:00:00}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/chandra-ocr2}"
MAX_PAGES="${MAX_PAGES:-99}"
MANIFEST_PATH="$(realpath -- "$1")"
RUN_NAME="$2"
QWEN_VLLM_DIR="$(realpath -- "$3")"

if [[ "$RUN_NAME" == "." || "$RUN_NAME" == ".." || \
      ! "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: $RUN_NAME" >&2
    exit 2
fi
if [[ ! -x "$CHANDRA_PYTHON" ]]; then
    echo "Chandra Python was not found: $CHANDRA_PYTHON" >&2
    exit 1
fi
if [[ ! "$MAX_PAGES" =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_PAGES must be a positive integer: $MAX_PAGES" >&2
    exit 2
fi
for required_file in \
    "$MANIFEST_PATH" \
    "$QWEN_VLLM_DIR/raw_results.jsonl" \
    "$QWEN_VLLM_DIR/run_metadata.json" \
    "$BENCHMARK_SCRIPT" \
    "$WORKER"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done

OUTPUT_ROOT="$(realpath -m -- "$OUTPUT_ROOT")"
RUN_DIR="$(realpath -m -- "$OUTPUT_ROOT/$RUN_NAME")"
case "$RUN_DIR" in
    "$OUTPUT_ROOT"/*) ;;
    *)
        echo "Run directory escapes the expected output root: $RUN_DIR" >&2
        exit 2
        ;;
esac
if [[ -e "$RUN_DIR" ]]; then
    echo "Run directory already exists: $RUN_DIR" >&2
    exit 1
fi

"$CHANDRA_PYTHON" "$BENCHMARK_SCRIPT" validate-manifest \
    --manifest "$MANIFEST_PATH" \
    --max-pages "$MAX_PAGES"

mkdir -p "$PROJECT_ROOT/logs/chandra-ocr2"
common_export="ALL,MANIFEST_PATH=$MANIFEST_PATH,RUN_NAME=$RUN_NAME,OUTPUT_ROOT=$OUTPUT_ROOT,CHANDRA_PYTHON=$CHANDRA_PYTHON,MAX_PAGES=$MAX_PAGES,QWEN_VLLM_DIR=$QWEN_VLLM_DIR"

SUBMISSION="$(
    sbatch \
        --parsable \
        --clusters="$CHANDRA_CLUSTER" \
        --time="$CHANDRA_JOB_TIME" \
        --export="$common_export" \
        "$WORKER"
)"
JOB_ID="${SUBMISSION%%;*}"
if [[ ! "$JOB_ID" =~ ^[0-9]+$ ]]; then
    echo "Invalid SLURM submission response: $SUBMISSION" >&2
    exit 1
fi

echo "Chandra OCR 2 benchmark submitted on $CHANDRA_CLUSTER."
echo "Job:              $JOB_ID"
echo "Run directory:    $RUN_DIR"
echo "Qwen comparison:  $QWEN_VLLM_DIR"
echo
echo "Monitor job:"
echo "squeue -M $CHANDRA_CLUSTER -j $JOB_ID"
