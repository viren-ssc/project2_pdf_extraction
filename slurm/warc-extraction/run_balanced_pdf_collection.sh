#!/bin/bash -l

#SBATCH --job-name=warc-pdf-collect
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/local-data/warc-pdfs-20k/collection-logs/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/local-data/warc-pdfs-20k/collection-logs/%x-%j.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail

PROJECT_ROOT="/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction"
OUTPUT_ROOT="$PROJECT_ROOT/local-data/warc-pdfs-20k"
COLLECTOR="$PROJECT_ROOT/scripts/warc-extraction/collect_balanced_pdf_corpus.py"
RAG_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python"

WARC_ROOT_10408="/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_10408"
WARC_ROOT_7084="/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_7084"
WARC_ROOT_3935="/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_3935"

export OMP_NUM_THREADS=1
export OMP_THREAD_LIMIT=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
umask 0077

if [[ ! -x "$RAG_PYTHON" ]]; then
    echo "Python interpreter is not executable: $RAG_PYTHON" >&2
    exit 1
fi

for required_path in \
    "$COLLECTOR" \
    "$WARC_ROOT_10408" \
    "$WARC_ROOT_7084" \
    "$WARC_ROOT_3935"
do
    if [[ ! -e "$required_path" ]]; then
        echo "Required path not found: $required_path" >&2
        exit 1
    fi
done

mkdir -p \
    "$OUTPUT_ROOT/pdfs" \
    "$OUTPUT_ROOT/manifests" \
    "$OUTPUT_ROOT/collection-logs"

"$RAG_PYTHON" "$COLLECTOR" \
    --output-root "$OUTPUT_ROOT" \
    --archive 10408 "$WARC_ROOT_10408" 6667 \
    --archive 7084 "$WARC_ROOT_7084" 6667 \
    --archive 3935 "$WARC_ROOT_3935" 6666
