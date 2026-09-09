#!/bin/bash -l

#SBATCH --job-name=chandra-stream-controller
#SBATCH --output=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%j.out
#SBATCH --error=/fs/vnas_Hssc/dsai/vib000/canai_projects/project2_pdf_extraction/logs/scale-experiment/%x-%j.err
#SBATCH --partition=standard
#SBATCH --account=ssc_dsai
#SBATCH --time=7-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --no-requeue
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail
umask 0077

for name in PROJECT_ROOT PROJECT2_STATE_ROOT PREFLIGHT_PDF_LIST SCALE_PDF_LIST \
    PREFLIGHT_PDF_ROOT SCALE_PDF_ROOT RUN_FAMILY \
    SERVICE_SESSION_ROOT EXPECTED_PROJECT_COMMIT
do
    [[ -n "${!name:-}" ]] || { echo "$name was not supplied" >&2; exit 2; }
done

session_tool="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/service_session.py"
submitter="$PROJECT_ROOT/slurm/scale-experiment/submit_multicluster_experiment.sh"
project_commit="$(git -C "$PROJECT_ROOT" rev-parse HEAD)"
[[ "$project_commit" == "$EXPECTED_PROJECT_COMMIT" ]] || { echo "Project commit changed" >&2; exit 2; }
[[ -z "$(git -C "$PROJECT_ROOT" status --porcelain --untracked-files=normal)" ]] || { echo "Project checkout is dirty" >&2; exit 2; }

cleanup() {
    status=$?
    trap - EXIT INT TERM
    if (( status == 0 )); then
        touch "$SERVICE_SESSION_ROOT/stop"
    else
        touch "$SERVICE_SESSION_ROOT/abort"
    fi
    exit "$status"
}
trap cleanup EXIT INT TERM

manifest_sha() { sha256sum "$1" | awk '{print $1}'; }
validate_service_jobs() {
    local running=0 slot job state
    while IFS=$'\t' read -r slot job
    do
        [[ "$job" =~ ^[0-9]+$ ]] || return 1
        state="$(squeue -h -M gpsc7 -j "$job" -o '%T' | awk 'NF {print; exit}')"
        [[ "$state" == "RUNNING" ]] || return 1
        running=$((running + 1))
    done < "$SERVICE_SESSION_ROOT/service_jobs.tsv"
    (( running == 4 ))
}
service_failure() {
    local slot job state
    while IFS=$'\t' read -r slot job
    do
        state="$(sacct -M gpsc7 -X -j "$job" -n -P -o State 2>/dev/null |
            awk -F '|' 'NF {print $1; exit}')"
        case "$state" in
            COMPLETED*|FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*|BOOT_FAIL*|PREEMPTED*|DEADLINE*|REVOKED*)
                echo "Chandra service slot $slot job $job terminated: $state" >&2
                return 0
                ;;
        esac
    done < "$SERVICE_SESSION_ROOT/service_jobs.tsv"
    return 1
}
preflight_sha="$(manifest_sha "$PREFLIGHT_PDF_LIST")"
scale_sha="$(manifest_sha "$SCALE_PDF_LIST")"
python3 "$session_tool" init --root "$SERVICE_SESSION_ROOT" \
    --model-id datalab-to/chandra-ocr-2 --project-commit "$project_commit"
python3 - "$SERVICE_SESSION_ROOT/manifests.json" \
    "$PREFLIGHT_PDF_LIST" "$preflight_sha" "$SCALE_PDF_LIST" "$scale_sha" <<'PY'
import json, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "preflight": {"path": sys.argv[2], "sha256": sys.argv[3], "expected": 25},
    "scale": {"path": sys.argv[4], "sha256": sys.argv[5], "expected": 1000},
}, indent=2) + "\n", encoding="utf-8")
PY

for slot in 0 1 2 3
do
    service_export="PROJECT_ROOT=$PROJECT_ROOT,SERVICE_SESSION_ROOT=$SERVICE_SESSION_ROOT,SERVICE_SLOT=$slot,PROJECT_COMMIT=$project_commit,HOME=$HOME,PATH=$PATH"
    job="$(sbatch --parsable --clusters=gpsc7 --export="$service_export" \
        "$PROJECT_ROOT/slurm/scale-experiment/run_chandra_service.sh")"
    printf '%s\t%s\n' "$slot" "${job%%;*}" >> "$SERVICE_SESSION_ROOT/service_jobs.tsv"
done

submit_phase() {
    local phase="$1" list="$2" pdf_root="$3" size="$4" generation="$5"
    local prefix="${RUN_FAMILY}_${phase}"
    if [[ "$phase" == "scale" ]]; then
        validate_service_jobs || { echo "Four Chandra services must be running before scale submission" >&2; return 1; }
    fi
    PROJECT_ROOT="$PROJECT_ROOT" SOURCE_PDF_LIST="$list" PDF_ROOT="$pdf_root" RUN_PREFIX="$prefix" \
        RUN_GROUP="$prefix" REQUESTED_SAMPLE_SIZE="$size" V100_WORKERS=0 A100_WORKERS=0 \
        EXTERNAL_CHANDRA_SERVICES=1 SERVICE_SESSION_ROOT="$SERVICE_SESSION_ROOT" \
        CHANDRA_ROUTING_MODE=enabled CHANDRA_FAILURE_FALLBACK=disabled \
        CPU_MAX_ATTEMPTS=3 CPU_MEMORY_TIERS=7G,14G,28G \
        CPU_WALLTIME_TIERS=01:00:00,02:00:00,04:00:00 \
        PREFLIGHT_SUCCESS_FILE="$SERVICE_SESSION_ROOT/preflight_success.json" \
        bash "$submitter"
    experiment_root="$PROJECT2_STATE_ROOT/$prefix"
    if [[ "$phase" == "scale" ]]; then
        validate_service_jobs || { echo "A Chandra service stopped before scale binding" >&2; return 1; }
    fi
    python3 "$session_tool" bind --root "$SERVICE_SESSION_ROOT" \
        --generation "$generation" --phase "$phase" \
        --experiment-root "$experiment_root" --queue-root "$experiment_root/gpu-queue" \
        --producer-count "$size" --project-commit "$project_commit" \
        --configuration "$experiment_root/resource_configuration.json"
    coordinator="$(awk -F '\t' '$1 == "coordinator" {print $3}' "$experiment_root/job_ids.tsv")"
    while squeue -h -M gpsc5 -j "$coordinator" | grep -q .; do
        if service_failure; then
            touch "$SERVICE_SESSION_ROOT/abort"
            scancel -M gpsc5 "$coordinator" || true
            echo "$phase aborted because a Chandra service terminated" >&2
            return 1
        fi
        sleep 30
    done
    state="$(sacct -M gpsc5 -X -j "$coordinator" -n -P -o State | awk -F '|' 'NF {print $1; exit}')"
    [[ "$state" == COMPLETED* ]] || { echo "$phase coordinator failed: $state" >&2; return 1; }
}

submit_phase preflight "$PREFLIGHT_PDF_LIST" "$PREFLIGHT_PDF_ROOT" 25 1
python3 "$PROJECT_ROOT/scripts/text-extraction/document-routing/final/preflight_gate.py" verify \
    --artifact "$SERVICE_SESSION_ROOT/preflight_success.json" \
    --service-session-root "$SERVICE_SESSION_ROOT" --project-commit "$project_commit" \
    --configuration "$PROJECT2_STATE_ROOT/${RUN_FAMILY}_preflight/resource_configuration.json"
submit_phase scale "$SCALE_PDF_LIST" "$SCALE_PDF_ROOT" 1000 2
