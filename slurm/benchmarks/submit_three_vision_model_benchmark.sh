#!/bin/bash -l

set -euo pipefail

if (( $# < 2 || $# > 4 )); then
    echo "Usage: bash $0 <manifest.json> <run-name> [native-tasks.json] [ground-truth.json]" >&2
    exit 2
fi

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
QWEN_WORKER="$PROJECT_ROOT/slurm/benchmarks/run_qwen3_vl_vllm.sh"
CHANDRA_WORKER="$PROJECT_ROOT/slurm/benchmarks/run_chandra_ocr2_vllm.sh"
GRANITE_WORKER="$PROJECT_ROOT/slurm/benchmarks/run_granite_vision_vllm.sh"
GRANITE_SCRIPT="$PROJECT_ROOT/scripts/benchmarks/granite_vision_benchmark.py"
QWEN_PYTHON="${QWEN_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-qwen3-vl/bin/python}"
CHANDRA_PYTHON="${CHANDRA_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-chandra-ocr2/bin/python}"
GRANITE_PYTHON="${GRANITE_PYTHON:-$QWEN_PYTHON}"
VISION_CLUSTER="${VISION_CLUSTER:-gpsc7}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/three-vision-models}"
MAX_PAGES="${MAX_PAGES:-99}"
MANIFEST_PATH="$(realpath -- "$1")"
RUN_NAME="$2"
NATIVE_TASKS=""
comparison_ground_truth=""
unset GROUND_TRUTH
export -n comparison_ground_truth 2>/dev/null || true

if (( $# >= 3 )); then
    NATIVE_TASKS="$(realpath -- "$3")"
fi
if (( $# == 4 )); then
    comparison_ground_truth="$(realpath -- "$4")"
fi
if [[ "$RUN_NAME" == "." || "$RUN_NAME" == ".." || \
      ! "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: $RUN_NAME" >&2
    exit 2
fi
if [[ ! "$MAX_PAGES" =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_PAGES must be a positive integer: $MAX_PAGES" >&2
    exit 2
fi

for required_file in \
    "$MANIFEST_PATH" \
    "$QWEN_WORKER" \
    "$CHANDRA_WORKER" \
    "$GRANITE_WORKER" \
    "$GRANITE_SCRIPT"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done
for python_path in "$QWEN_PYTHON" "$CHANDRA_PYTHON" "$GRANITE_PYTHON"
do
    if [[ ! -x "$python_path" ]]; then
        echo "Benchmark Python was not found: $python_path" >&2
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

validation_arguments=()
if [[ -n "$NATIVE_TASKS" ]]; then
    validation_arguments=(--native-tasks "$NATIVE_TASKS")
fi
"$GRANITE_PYTHON" "$GRANITE_SCRIPT" validate-manifest \
    --manifest "$MANIFEST_PATH" \
    --max-pages "$MAX_PAGES" \
    "${validation_arguments[@]}"

if [[ -n "${VISION_JOB_TIME:-}" ]]; then
    JOB_TIME="$VISION_JOB_TIME"
elif (( MAX_PAGES <= 10 )); then
    JOB_TIME="00:30:00"
else
    JOB_TIME="01:00:00"
fi

mkdir -p \
    "$PROJECT_ROOT/logs/qwen3-vl" \
    "$PROJECT_ROOT/logs/chandra-ocr2" \
    "$PROJECT_ROOT/logs/granite-vision"

parse_job_id() {
    local raw_submission="$1"
    local job_id="${raw_submission%%;*}"
    if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
        echo "Invalid SLURM submission response: $raw_submission" >&2
        return 1
    fi
    printf '%s\n' "$job_id"
}

common_settings="MANIFEST_PATH=$MANIFEST_PATH,RUN_NAME=$RUN_NAME,OUTPUT_ROOT=$OUTPUT_ROOT,MAX_PAGES=$MAX_PAGES,RENDER_DPI=200"
QWEN_SUBMISSION="$(
    sbatch \
        --parsable \
        --clusters="$VISION_CLUSTER" \
        --time="$JOB_TIME" \
        --export="ALL,$common_settings,QWEN_PYTHON=$QWEN_PYTHON,PIXEL_BUDGETS=1300000,MAX_NEW_TOKENS=4096,STANDALONE_BENCHMARK=1" \
        "$QWEN_WORKER"
)"
QWEN_JOB="$(parse_job_id "$QWEN_SUBMISSION")"

CHANDRA_SUBMISSION="$(
    sbatch \
        --parsable \
        --clusters="$VISION_CLUSTER" \
        --time="$JOB_TIME" \
        --export="ALL,$common_settings,CHANDRA_PYTHON=$CHANDRA_PYTHON,MAX_OUTPUT_TOKENS=4096,MAX_RETRIES=0,PROMPT_TYPE=faithful_transcription,PIXEL_BUDGET=1300000,SKIP_LEGACY_COMPARISON=1" \
        "$CHANDRA_WORKER"
)"
CHANDRA_JOB="$(parse_job_id "$CHANDRA_SUBMISSION")"

GRANITE_SUBMISSION="$(
    sbatch \
        --parsable \
        --clusters="$VISION_CLUSTER" \
        --time="$JOB_TIME" \
        --dependency="afterany:$QWEN_JOB:$CHANDRA_JOB" \
        --export="ALL,$common_settings,GRANITE_PYTHON=$GRANITE_PYTHON,PIXEL_BUDGET=1300000,MAX_OUTPUT_TOKENS=4096,NATIVE_MAX_OUTPUT_TOKENS=1024,NATIVE_TASKS=$NATIVE_TASKS,QWEN_VLLM_DIR=$RUN_DIR/vllm,CHANDRA_VLLM_DIR=$RUN_DIR/chandra_vllm" \
        "$GRANITE_WORKER" \
        "$comparison_ground_truth"
)"
GRANITE_JOB="$(parse_job_id "$GRANITE_SUBMISSION")"

echo "Three-model benchmark submitted on $VISION_CLUSTER."
echo "Qwen job:    $QWEN_JOB"
echo "Chandra job: $CHANDRA_JOB"
echo "Granite job: $GRANITE_JOB (runs after both OCR jobs finish)"
echo "Walltime per job: $JOB_TIME"
echo "Run directory: $RUN_DIR"
echo
echo "Monitor all jobs:"
echo "squeue -M $VISION_CLUSTER -j $QWEN_JOB,$CHANDRA_JOB,$GRANITE_JOB -o \"%.18i %.25j %.2t %.10M %.10l %.30R\""
echo
echo "Final report: $RUN_DIR/comparison/report.md"
