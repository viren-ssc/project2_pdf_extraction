#!/bin/bash -l

#SBATCH --job-name=pdf-final-cpu
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/final/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/final/%x-%j.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=7G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail
umask 0077

: "${PDF_PATH:?PDF_PATH was not supplied}"
: "${RUN_NAME:?RUN_NAME was not supplied}"

PROJECT_ROOT="${PROJECT_ROOT:-/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction}"
PROJECT2_OUTPUT_ROOT="${PROJECT2_OUTPUT_ROOT:-/gpfs/fs7/ssc/ssc_dsai/.cache/project2-final-outputs}"
OUTPUT_ROOT="$(realpath -m -- "$PROJECT2_OUTPUT_ROOT")"
mkdir -m 700 -p -- "$OUTPUT_ROOT"
chmod 700 -- "$OUTPUT_ROOT"
PIPELINE_SCRIPT="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/pipeline.py"

# RUN_NAME crosses the SLURM environment boundary, so validate it again before
# using it in the output path or the cleanup command.
if [[ "$RUN_NAME" == "." || "$RUN_NAME" == ".." || \
      ! "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: $RUN_NAME" >&2
    exit 2
fi

OUTPUT_CANDIDATE="$OUTPUT_ROOT/${RUN_GROUP:+$RUN_GROUP/}$RUN_NAME"
OUTPUT_FOLDER="$(realpath -m -- "$OUTPUT_CANDIDATE")"

case "$OUTPUT_FOLDER" in
    "$OUTPUT_ROOT"/*) ;;
    *)
        echo "Output folder escapes the expected root: $OUTPUT_FOLDER" >&2
        exit 2
        ;;
esac

RAG_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python"
DOCLING_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-docling/bin/python"

source "$HOME/shared_cache_env.sh"

for python_path in "$RAG_PYTHON" "$DOCLING_PYTHON"
do
    if [[ ! -x "$python_path" ]]; then
        echo "Shared Python is missing or not executable: $python_path" >&2
        exit 1
    fi
done

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"

for required_file in "$PDF_PATH" "$PIPELINE_SCRIPT"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done

if [[ "${DEPENDENCY_PREFLIGHT:-0}" == "1" ]]; then
    "$RAG_PYTHON" -c 'import pymupdf'
    "$DOCLING_PYTHON" -c 'import docling, pytesseract'
fi

# Scale runs atomically claim a new path and never remove an existing entry.
if [[ "${FAIL_IF_OUTPUT_EXISTS:-0}" == "1" ]]; then
    if [[ -e "$OUTPUT_CANDIDATE" || -L "$OUTPUT_CANDIDATE" ]] || \
       ! mkdir -m 700 -- "$OUTPUT_CANDIDATE"; then
        echo "Output path already exists: $OUTPUT_CANDIDATE" >&2
        exit 1
    fi
    OUTPUT_FOLDER="$(realpath -e -- "$OUTPUT_CANDIDATE")"
    chmod 700 -- "$OUTPUT_FOLDER"
else
    rm -rf -- "$OUTPUT_FOLDER"
    mkdir -m 700 -p "$OUTPUT_FOLDER"
    chmod 700 -- "$OUTPUT_FOLDER"
fi

echo "Source PDF: $PDF_PATH"
echo "Output folder: $OUTPUT_FOLDER"

# Keep the exact input beside its extraction outputs so each run remains
# independently auditable after the source batch is moved or reorganized.
cp -- "$PDF_PATH" "$OUTPUT_FOLDER/source.pdf"

# PyMuPDF lives in canai-rag.
INSPECT_COMMAND=(
    "$RAG_PYTHON"
    "$PIPELINE_SCRIPT"
    inspect
    --pdf "$PDF_PATH"
    --output-folder "$OUTPUT_FOLDER"
    --trusted-output-root "$OUTPUT_ROOT"
)

if [[ -n "${PAGE_CHECKPOINT_ROOT:-}" ]]; then
    INSPECT_COMMAND+=(--page-checkpoint-root "$PAGE_CHECKPOINT_ROOT")
fi

"${INSPECT_COMMAND[@]}"

EXTRACT_COMMAND=(
    "$DOCLING_PYTHON"
    "$PIPELINE_SCRIPT"
    extract
    --pdf "$PDF_PATH"
    --output-folder "$OUTPUT_FOLDER"
    --trusted-output-root "$OUTPUT_ROOT"
    --inspection-json "$OUTPUT_FOLDER/pymupdf_inspection.json"
    --languages eng fra
    --chandra-routing-mode "${CHANDRA_ROUTING_MODE:-enabled}"
    --table-recovery-mode "${TABLE_RECOVERY_MODE:-off}"
    --table-recovery-crop-strategy "${TABLE_RECOVERY_CROP_STRATEGY:-expanded}"
    --table-recovery-margin-points "${TABLE_RECOVERY_MARGIN_POINTS:-12}"
    --docling-timeout-seconds "${DOCLING_TIMEOUT_SECONDS:-600}"
)

if [[ -n "${PAGE_CHECKPOINT_ROOT:-}" ]]; then
    EXTRACT_COMMAND+=(
        --page-checkpoint-root "$PAGE_CHECKPOINT_ROOT"
        --page-checkpoint-schema-version
        "${PAGE_CHECKPOINT_SCHEMA_VERSION:-page-checkpoint-1.1}"
    )
fi

if [[ -n "${GPU_QUEUE_ROOT:-}" ]]; then
    : "${DOCUMENT_INDEX:?DOCUMENT_INDEX is required for streaming publication}"
    : "${RUN_FOLDER_LIST:?RUN_FOLDER_LIST is required for streaming publication}"
    : "${PRODUCER_CLUSTER:?PRODUCER_CLUSTER is required for streaming publication}"
    : "${PRODUCER_JOB_ID:?PRODUCER_JOB_ID is required for streaming publication}"
    : "${PRODUCER_WORKER_ID:?PRODUCER_WORKER_ID is required for streaming publication}"
    EXTRACT_COMMAND+=(
        --gpu-queue-root "$GPU_QUEUE_ROOT"
        --document-index "$DOCUMENT_INDEX"
        --run-folder-list "$RUN_FOLDER_LIST"
        --producer-cluster "$PRODUCER_CLUSTER"
        --producer-job-id "$PRODUCER_JOB_ID"
        --producer-worker-id "$PRODUCER_WORKER_ID"
    )
fi

"${EXTRACT_COMMAND[@]}"
