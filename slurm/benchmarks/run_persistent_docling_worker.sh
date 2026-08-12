#!/bin/bash -l

#SBATCH --job-name=persistent-docling
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/benchmarks/%x-%A_%a.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/benchmarks/%x-%A_%a.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=7G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail

: "${PDF_LIST:?PDF_LIST was not supplied}"
: "${SHARD_SIZE:?SHARD_SIZE was not supplied}"

PROJECT_ROOT="${PROJECT_ROOT:-/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction}"
PDF_ROOT="${PDF_ROOT:-$PROJECT_ROOT/samples/warc_pdf_samples/all}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/final}"
RUN_PREFIX="${RUN_PREFIX:-persistent_docling}"
MAX_DOCUMENTS_PER_CONVERTER="${MAX_DOCUMENTS_PER_CONVERTER:-25}"
MAX_PAGES_PER_CONVERTER="${MAX_PAGES_PER_CONVERTER:-500}"
MAX_FILE_SIZE="${MAX_FILE_SIZE:-104857600}"
MAX_NUM_PAGES="${MAX_NUM_PAGES:-500}"
RSS_WARNING_MB="${RSS_WARNING_MB:-6500}"
INSPECTION_TIMEOUT_SECONDS="${INSPECTION_TIMEOUT_SECONDS:-600}"

WORKER="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/process_pdf_shard.py"
RAG_PYTHON="/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-rag/bin/python"
DOCLING_PYTHON="/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-docling/bin/python"

source "$HOME/shared_cache_env.sh"

THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$THREADS"
export OMP_THREAD_LIMIT="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"
umask 0002

for required_file in "$PDF_LIST" "$WORKER" "$RAG_PYTHON" "$DOCLING_PYTHON"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done

echo "Shard index:               $SLURM_ARRAY_TASK_ID"
echo "Shard size:                $SHARD_SIZE"
echo "Maximum documents/load:    $MAX_DOCUMENTS_PER_CONVERTER"
echo "Maximum pages/load:        $MAX_PAGES_PER_CONVERTER"
echo "Maximum PDF pages:         $MAX_NUM_PAGES"
echo "Maximum PDF bytes:         $MAX_FILE_SIZE"

"$DOCLING_PYTHON" "$WORKER" \
    --pdf-list "$PDF_LIST" \
    --pdf-root "$PDF_ROOT" \
    --output-root "$OUTPUT_ROOT" \
    --rag-python "$RAG_PYTHON" \
    --shard-index "$SLURM_ARRAY_TASK_ID" \
    --shard-size "$SHARD_SIZE" \
    --run-prefix "$RUN_PREFIX" \
    --max-documents-per-converter "$MAX_DOCUMENTS_PER_CONVERTER" \
    --max-pages-per-converter "$MAX_PAGES_PER_CONVERTER" \
    --max-file-size "$MAX_FILE_SIZE" \
    --max-num-pages "$MAX_NUM_PAGES" \
    --rss-warning-mb "$RSS_WARNING_MB" \
    --inspection-timeout-seconds "$INSPECTION_TIMEOUT_SECONDS"
