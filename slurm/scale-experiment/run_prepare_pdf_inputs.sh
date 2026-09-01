#!/bin/bash -l

#SBATCH --job-name=pdf-input-prepare
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%j.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail
umask 0077

for name in PROJECT_ROOT SOURCE_PDF_LIST PDF_ROOT EXPERIMENT_ROOT \
    MAX_ARCHIVE_MEMBER_BYTES MAX_ARCHIVE_TOTAL_BYTES MAX_ARCHIVE_MEMBERS \
    MAX_ARCHIVE_COMPRESSION_RATIO
do
    if [[ -z "${!name:-}" ]]; then
        echo "$name was not supplied" >&2
        exit 2
    fi
done

PREPARER="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/prepare_pdf_inputs.py"
SOURCE_AUDIT="$EXPERIMENT_ROOT/source_audit.jsonl"
DOCUMENT_MANIFEST="$EXPERIMENT_ROOT/documents.jsonl"
RECOVERED_ROOT="$EXPERIMENT_ROOT/recovered-pdfs"
TIMING_FILE="$EXPERIMENT_ROOT/input_preparation_timing.json"
started_epoch="$(date +%s)"
RAG_PYTHON="${RAG_PYTHON:-/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python}"

source "$HOME/shared_cache_env.sh"
if [[ ! -x "$RAG_PYTHON" ]]; then
    echo "Shared PyMuPDF Python is missing or not executable: $RAG_PYTHON" >&2
    exit 1
fi

"$RAG_PYTHON" "$PREPARER" \
    --input-list "$SOURCE_PDF_LIST" \
    --source-root "$PDF_ROOT" \
    --source-audit "$SOURCE_AUDIT" \
    --documents-jsonl "$DOCUMENT_MANIFEST" \
    --recovered-root "$RECOVERED_ROOT" \
    --max-member-bytes "$MAX_ARCHIVE_MEMBER_BYTES" \
    --max-total-bytes "$MAX_ARCHIVE_TOTAL_BYTES" \
    --max-members "$MAX_ARCHIVE_MEMBERS" \
    --max-compression-ratio "$MAX_ARCHIVE_COMPRESSION_RATIO"

ended_epoch="$(date +%s)"
temporary_timing="${TIMING_FILE}.tmp.${SLURM_JOB_ID}"
python3 - "$temporary_timing" "$started_epoch" "$ended_epoch" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
started = int(sys.argv[2])
ended = int(sys.argv[3])
path.write_text(
    json.dumps({
        "started_epoch": started,
        "ended_epoch": ended,
        "runtime_seconds": max(0, ended - started),
    }, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
PY
mv -- "$temporary_timing" "$TIMING_FILE"
chmod 0400 "$SOURCE_AUDIT" "$DOCUMENT_MANIFEST" "$TIMING_FILE"
printf '%s\n' "$ended_epoch" > "$EXPERIMENT_ROOT/input_preparation_sealed"
chmod 0400 "$EXPERIMENT_ROOT/input_preparation_sealed"
