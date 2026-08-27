#!/bin/bash -l

set -euo pipefail

if (( $# != 2 )); then
    echo "Usage: bash $0 <manifest.json> <run-name>" >&2
    exit 2
fi

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
BENCHMARK_SCRIPT="$PROJECT_ROOT/scripts/benchmarks/qwen3_vl_handwriting_benchmark.py"
TRANSFORMERS_WORKER="$PROJECT_ROOT/slurm/benchmarks/run_qwen3_vl_transformers.sh"
VLLM_WORKER="$PROJECT_ROOT/slurm/benchmarks/run_qwen3_vl_vllm.sh"
QWEN_PYTHON="${QWEN_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-qwen3-vl/bin/python}"
QWEN_CLUSTER="${QWEN_CLUSTER:-gpsc7}"
QWEN_JOB_TIME="${QWEN_JOB_TIME:-03:00:00}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/qwen3-vl-handwriting}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-VL-8B-Instruct}"
MODEL_REVISION="${MODEL_REVISION:-}"
MAX_PAGES="${MAX_PAGES:-20}"
MANIFEST_PATH="$(realpath -- "$1")"
RUN_NAME="$2"

if [[ "$RUN_NAME" == "." || "$RUN_NAME" == ".." || \
      ! "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: $RUN_NAME" >&2
    exit 2
fi
if [[ ! -x "$QWEN_PYTHON" ]]; then
    echo "Qwen Python was not found: $QWEN_PYTHON" >&2
    exit 1
fi
if [[ ! "$MAX_PAGES" =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_PAGES must be a positive integer: $MAX_PAGES" >&2
    exit 2
fi
for required_file in \
    "$MANIFEST_PATH" \
    "$BENCHMARK_SCRIPT" \
    "$TRANSFORMERS_WORKER" \
    "$VLLM_WORKER"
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

"$QWEN_PYTHON" "$BENCHMARK_SCRIPT" validate-manifest \
    --manifest "$MANIFEST_PATH" \
    --max-pages "$MAX_PAGES"

mkdir -p "$PROJECT_ROOT/logs/qwen3-vl"

common_export="ALL,MANIFEST_PATH=$MANIFEST_PATH,RUN_NAME=$RUN_NAME,OUTPUT_ROOT=$OUTPUT_ROOT,QWEN_PYTHON=$QWEN_PYTHON,MODEL_ID=$MODEL_ID,MODEL_REVISION=$MODEL_REVISION,MAX_PAGES=$MAX_PAGES"

parse_job_id() {
    local raw_submission="$1"
    local job_id="${raw_submission%%;*}"

    if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
        echo "Invalid SLURM submission response: $raw_submission" >&2
        return 1
    fi
    printf '%s\n' "$job_id"
}

TRANSFORMERS_SUBMISSION="$(
    sbatch \
        --parsable \
        --clusters="$QWEN_CLUSTER" \
        --time="$QWEN_JOB_TIME" \
        --export="$common_export" \
        "$TRANSFORMERS_WORKER"
)"
TRANSFORMERS_JOB="$(parse_job_id "$TRANSFORMERS_SUBMISSION")"

VLLM_SUBMISSION="$(
    sbatch \
        --parsable \
        --clusters="$QWEN_CLUSTER" \
        --time="$QWEN_JOB_TIME" \
        --dependency="afterany:$TRANSFORMERS_JOB" \
        --export="$common_export" \
        "$VLLM_WORKER"
)"
VLLM_JOB="$(parse_job_id "$VLLM_SUBMISSION")"

echo "Qwen3-VL handwriting pilot submitted sequentially on $QWEN_CLUSTER."
echo "Transformers job: $TRANSFORMERS_JOB"
echo "vLLM job:         $VLLM_JOB"
echo "Run directory:    $RUN_DIR"
echo
echo "Monitor jobs:"
echo "squeue -M $QWEN_CLUSTER -j $TRANSFORMERS_JOB,$VLLM_JOB"
echo
echo "Inspect completed allocation metrics:"
echo "sacct -M $QWEN_CLUSTER -j $TRANSFORMERS_JOB,$VLLM_JOB --format=JobID,JobName,State,Elapsed,MaxRSS,AllocTRES"
