#!/usr/bin/env python3

"""Create and verify launch authorization from a successful 25-PDF preflight."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from service_session import (
    PREFLIGHT_SCHEMA_VERSION,
    SLOTS,
    canonical_service,
    validate_detached_services,
    validate_live_services,
)

PREFLIGHT_DOCUMENTS = 25
MIN_CPU_SUCCESSES = 20
MIN_PIPELINE_COMPLETE = 15
MIN_GPU_SUCCESS_RATE = 0.75


def refusal_detected(text: str) -> bool:
    """Detect common model refusals in artifacts at the independent gate."""

    normalized = re.sub(r"\s+", " ", text.casefold()).strip()
    if len(normalized) > 600:
        return False
    return any(normalized.startswith(phrase) for phrase in (
        "i cannot inspect this image", "i can't inspect this image",
        "i cannot view the image", "i cannot analyze the image",
        "i cannot analyze this document", "i cannot analyze this chart",
        "unable to inspect the image", "unable to extract chart data",
        "unable to extract text from the image", "no image was provided",
        "as an ai, i cannot", "je ne peux pas analyser cette image",
        "je ne peux pas analyser ce document",
        "je ne peux pas analyser ce graphique",
        "impossible d'analyser l'image",
        "impossible d'analyser le document",
    ))


def validate_photo_description(description: str, output: Path) -> None:
    """Independently enforce the photograph artifact output contract."""

    if len(description) > 2_000:
        raise ValueError(f"Photograph description exceeds 2000 characters: {output}")
    if re.search(
        r"```|</?[A-Za-z][^>]*>|^\s*(?:#|[-*]\s)",
        description,
        re.MULTILINE,
    ):
        raise ValueError(f"Photograph description is not plain text: {output}")


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def launch_profile_fingerprint(configuration: dict[str, Any]) -> str:
    """Hash only settings that must match between preflight and scale runs."""

    gpu = dict(configuration.get("gpu", {}))
    gpu.pop("service_session_root", None)
    profile = {
        "cpu": configuration.get("cpu", {}),
        "gpu": gpu,
        "finalization": configuration.get("finalization", {}),
        "coordinator": configuration.get("coordinator", {}),
        "chandra_failure_fallback": configuration.get("chandra_failure_fallback"),
    }
    canonical = json.dumps(
        profile, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def validate_task_artifact(
    record: dict[str, Any], service: dict[str, Any]
) -> None:
    """Recheck each published vision-model result at the launch gate."""

    output = Path(str(record.get("output_folder", "")))
    task_type = record.get("task_type")
    model_kind = "chandra" if task_type == "chandra_ocr" else "granite"
    expected_identity = (
        f"{service.get('job_id')}:{service.get('slot')}:"
        f"{service.get('generation')}:{model_kind}:{service.get('gpu_uuid')}"
    )
    expected_provenance = {
        "task_type": task_type,
        "model_kind": model_kind,
        "model_id": service.get("model_id"),
        "slurm_job_id": str(service.get("job_id")),
        "service_identity": expected_identity,
    }
    if service.get("model_kind") != model_kind:
        raise ValueError(f"Unexpected service ownership for {task_type}: {output}")
    for key, expected_value in expected_provenance.items():
        if record.get(key) != expected_value:
            raise ValueError(
                f"Unexpected terminal {key} provenance for {task_type}: {output}"
            )
    metadata_name = "result.json" if task_type == "chandra_ocr" else "granite_metadata.json"
    metadata = read_object(output / metadata_name)
    if metadata.get("status") != "success":
        raise ValueError(f"Unsuccessful {task_type} metadata: {output}")
    for key, expected_value in expected_provenance.items():
        if metadata.get(key) != expected_value:
            raise ValueError(
                f"Unexpected metadata {key} provenance for {task_type}: {output}"
            )
    if task_type == "chart":
        with (output / "chart_data.csv").open(encoding="utf-8") as csv_file:
            rows = list(csv.reader(csv_file, strict=True))
        if len(rows) < 2 or len(rows[0]) < 2 or not any(
            cell.strip() for cell in rows[0]
        ):
            raise ValueError(f"Chart has no CSV header: {output}")
        if any(len(row) != len(rows[0]) for row in rows):
            raise ValueError(f"Chart CSV is ragged: {output}")
        if not any(cell.strip() for row in rows[1:] for cell in row[1:]):
            raise ValueError(f"Chart CSV has no extracted data values: {output}")
        summary = (output / "chart_summary.txt").read_text(encoding="utf-8").strip()
        if not summary:
            raise ValueError(f"Chart has no summary: {output}")
        if refusal_detected(summary):
            raise ValueError(f"Chart summary is a refusal: {output}")
        if set(metadata.get("prompt_versions", [])) != {
            "granite-chart-csv-1", "granite-chart-summary-2"
        }:
            raise ValueError(f"Chart prompt versions differ: {output}")
    elif task_type == "photograph":
        description = (output / "picture_summary.txt").read_text(encoding="utf-8").strip()
        if not description:
            raise ValueError(f"Photograph has no description: {output}")
        if refusal_detected(description):
            raise ValueError(f"Photograph description is a refusal: {output}")
        validate_photo_description(description, output)
        if metadata.get("prompt_versions") != ["granite-photograph-2"]:
            raise ValueError(f"Photograph prompt version differs: {output}")
    elif task_type == "map":
        description = (output / "picture_summary.txt").read_text(encoding="utf-8").strip()
        if not description:
            raise ValueError(f"Map has no description: {output}")
        if refusal_detected(description):
            raise ValueError(f"Map description is a refusal: {output}")
        validate_photo_description(description, output)
        if metadata.get("prompt_versions") != ["granite-map-1"]:
            raise ValueError(f"Map prompt version differs: {output}")
    elif task_type == "chandra_ocr":
        parsed_markdown = str(metadata.get("parsed_markdown") or "").strip()
        if not parsed_markdown:
            raise ValueError(f"OCR result has no parsed content: {output}")
        if refusal_detected(parsed_markdown):
            raise ValueError(f"OCR result is a refusal: {output}")
        validation = metadata.get("output_validation", {})
        if not all(validation.get(key) is True for key in (
            "nonempty", "nonrepetitive", "nontruncated"
        )):
            raise ValueError(f"OCR result failed validation: {output}")
        if (
            validation.get("formula_expected") is True
            and validation.get("formula_regions_satisfied") is not True
        ):
            raise ValueError(f"OCR formula result failed validation: {output}")
        if metadata.get("prompt_version") != "chandra-packaged-ocr-layout-1":
            raise ValueError(f"OCR prompt version differs: {output}")
        if metadata.get("generation_settings", {}).get("max_tokens") != 12_384:
            raise ValueError(f"OCR token budget differs: {output}")


def validate_completion_thresholds(
    summary: dict[str, Any], terminals: list[dict[str, Any]]
) -> dict[str, Any]:
    """Require a representative successful sample without demanding perfection."""

    valid_pdfs = int(summary.get("valid_pdfs", 0) or 0)
    cpu_successes = int(summary.get("cpu_successes", 0) or 0)
    completed_pdfs = int(summary.get("pipeline_complete", 0) or 0)
    successful_tasks = sum(record.get("status") == "success" for record in terminals)
    failed_tasks = sum(record.get("status") == "failed" for record in terminals)
    terminal_tasks = successful_tasks + failed_tasks
    gpu_success_rate = successful_tasks / terminal_tasks if terminal_tasks else 0.0

    if valid_pdfs != PREFLIGHT_DOCUMENTS or summary.get("partial_report"):
        raise ValueError("Preflight input or accounting is incomplete")
    if (
        not summary.get("gpu_queue_complete")
        or int(summary.get("gpu_tasks_published", 0) or 0) != terminal_tasks
        or terminal_tasks != len(terminals)
    ):
        raise ValueError("Preflight GPU accounting is incomplete")
    if cpu_successes < MIN_CPU_SUCCESSES:
        raise ValueError("Preflight CPU success threshold was not met")
    if completed_pdfs < MIN_PIPELINE_COMPLETE:
        raise ValueError("Preflight document success threshold was not met")
    if gpu_success_rate < MIN_GPU_SUCCESS_RATE:
        raise ValueError("Preflight GPU task success threshold was not met")

    return {
        "valid_pdfs": valid_pdfs,
        "cpu_successes": cpu_successes,
        "completed_pdfs": completed_pdfs,
        "gpu_queue_complete": True,
        "gpu_tasks_published": terminal_tasks,
        "terminal_gpu_tasks": terminal_tasks,
        "successful_gpu_tasks": successful_tasks,
        "failed_gpu_tasks": failed_tasks,
        "gpu_success_rate": round(gpu_success_rate, 4),
    }


def create_artifact(
    experiment_root: Path,
    artifact: Path,
    service_session_root: Path,
    project_commit: str,
) -> dict[str, Any]:
    """Validate all preflight invariants and atomically publish authorization."""

    summary = read_object(experiment_root / "multicluster_summary.json")
    session = read_object(service_session_root / "session.json")
    model_ids = {
        str(key): str(value)
        for key, value in dict(session.get("models", {})).items()
    }
    if set(model_ids) != {"chandra", "granite"} or not all(model_ids.values()):
        raise ValueError("Service session does not define both vision models")
    services = validate_live_services(service_session_root)
    if session.get("project_commit") != project_commit:
        raise ValueError("Service session uses a different project commit")
    services_by_identity = {
        (
            f"{item.get('job_id')}:{item.get('slot')}:"
            f"{item.get('generation')}:{item.get('model_kind')}:"
            f"{item.get('gpu_uuid')}"
        ): item
        for item in services
    }
    queue_root = experiment_root / "gpu-queue"
    terminals = [
        read_object(path)
        for path in queue_root.glob("batches/batch-*/terminal/*.json")
    ]
    completion = validate_completion_thresholds(summary, terminals)
    successful_terminals = [
        record for record in terminals if record.get("status") == "success"
    ]
    for terminal in successful_terminals:
        service_identity = str(terminal.get("service_identity", ""))
        if service_identity not in services_by_identity:
            raise ValueError("GPU task provenance does not match a live service")
        validate_task_artifact(terminal, services_by_identity[service_identity])
    successful_types = {
        str(record.get("task_type")) for record in successful_terminals
    }
    if not {"chart", "photograph", "chandra_ocr"}.issubset(successful_types):
        raise ValueError("Preflight did not exercise every vision task type")
    if any(queue_root.glob("batches/batch-*/pending/*.pending")):
        raise ValueError("Preflight has pending GPU tasks")
    if any(queue_root.glob("batches/batch-*/claims/*.claim")):
        raise ValueError("Preflight has active GPU claims")

    identities = {
        f"{item.get('job_id')}:{item.get('slot')}:{item.get('generation')}"
        for item in services
    }
    if len(services) != len(SLOTS) or len(identities) != len(SLOTS):
        raise ValueError("Preflight requires four distinct validated services")
    if len({item.get("gpu_uuid") for item in services}) != len(SLOTS):
        raise ValueError("Preflight requires four distinct GPU UUIDs")
    accepted_models = {
        str(item.get("model_kind")): str(item.get("model_id"))
        for item in services
    }
    if accepted_models != model_ids:
        raise ValueError("Accepted services use unexpected vision models")
    canonical_services = [
        canonical_service(item)
        for item in sorted(services, key=lambda item: int(item["slot"]))
    ]
    validate_detached_services(service_session_root, canonical_services, 1)

    value = {
        "schema_version": PREFLIGHT_SCHEMA_VERSION,
        "created_epoch": int(time.time()),
        "service_session_root": str(service_session_root.resolve()),
        "project_commit": project_commit,
        "preflight_experiment_root": str(experiment_root.resolve()),
        **completion,
        "thresholds": {
            "minimum_cpu_successes": MIN_CPU_SUCCESSES,
            "minimum_completed_pdfs": MIN_PIPELINE_COMPLETE,
            "minimum_gpu_success_rate": MIN_GPU_SUCCESS_RATE,
        },
        "successful_task_types": sorted(successful_types),
        "service_identities": sorted(identities),
        "gpu_uuids": sorted(item["gpu_uuid"] for item in services),
        "services": canonical_services,
        "launch_profile_sha256": launch_profile_fingerprint(
            summary.get("requested_resources", {})
        ),
        "passed": True,
    }
    artifact.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=artifact.parent, prefix=f".{artifact.name}.", suffix=".partial"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(value, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, artifact)
    finally:
        temporary.unlink(missing_ok=True)
    return value


def verify_artifact(
    artifact: Path,
    service_session_root: Path,
    project_commit: str,
    configuration: Path,
) -> None:
    value = read_object(artifact)
    if value.get("schema_version") != PREFLIGHT_SCHEMA_VERSION:
        raise ValueError("Unsupported preflight artifact schema")
    expected = {
        "passed": True,
        "service_session_root": str(service_session_root.resolve()),
        "project_commit": project_commit,
    }
    for key, expected_value in expected.items():
        if value.get(key) != expected_value:
            raise ValueError(f"Preflight artifact mismatch for {key}")
    thresholds = value.get("thresholds", {})
    if (
        int(value.get("valid_pdfs", 0) or 0) != PREFLIGHT_DOCUMENTS
        or int(value.get("cpu_successes", 0) or 0) < MIN_CPU_SUCCESSES
        or int(value.get("completed_pdfs", 0) or 0) < MIN_PIPELINE_COMPLETE
        or thresholds != {
            "minimum_cpu_successes": MIN_CPU_SUCCESSES,
            "minimum_completed_pdfs": MIN_PIPELINE_COMPLETE,
            "minimum_gpu_success_rate": MIN_GPU_SUCCESS_RATE,
        }
    ):
        raise ValueError("Preflight artifact no longer meets launch thresholds")
    successful_gpu_tasks = int(value.get("successful_gpu_tasks", 0) or 0)
    failed_gpu_tasks = int(value.get("failed_gpu_tasks", 0) or 0)
    terminal_gpu_tasks = successful_gpu_tasks + failed_gpu_tasks
    published_gpu_tasks = int(value.get("gpu_tasks_published", 0) or 0)
    stored_success_rate = float(value.get("gpu_success_rate", 0.0) or 0.0)
    computed_success_rate = (
        successful_gpu_tasks / terminal_gpu_tasks if terminal_gpu_tasks else 0.0
    )
    if (
        value.get("gpu_queue_complete") is not True
        or int(value.get("terminal_gpu_tasks", 0) or 0) != terminal_gpu_tasks
        or published_gpu_tasks != terminal_gpu_tasks
        or abs(stored_success_rate - round(computed_success_rate, 4)) > 0.00005
        or computed_success_rate < MIN_GPU_SUCCESS_RATE
    ):
        raise ValueError("Preflight artifact GPU accounting is inconsistent")
    task_types = set(value.get("successful_task_types", []))
    if not {"chart", "photograph", "chandra_ocr"}.issubset(task_types):
        raise ValueError("Preflight artifact lacks a vision task type")
    if len(set(value.get("service_identities", []))) != len(SLOTS):
        raise ValueError("Preflight artifact lacks four service identities")
    services = validate_live_services(service_session_root)
    current_identities = {
        f"{item.get('job_id')}:{item.get('slot')}:{item.get('generation')}"
        for item in services
    }
    canonical_services = [canonical_service(item) for item in services]
    if value.get("services") != canonical_services:
        raise ValueError("Preflight canonical service records are inconsistent")
    if current_identities != set(value.get("service_identities", [])):
        raise ValueError("Preflight service identities are no longer current")
    if {item.get("gpu_uuid") for item in services} != set(value.get("gpu_uuids", [])):
        raise ValueError("Preflight GPU identities are no longer current")
    expected_fingerprint = launch_profile_fingerprint(read_object(configuration))
    if value.get("launch_profile_sha256") != expected_fingerprint:
        raise ValueError("Preflight launch profile differs from this run")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("create", "verify"):
        child = subparsers.add_parser(command)
        child.add_argument("--artifact", type=Path, required=True)
        child.add_argument("--service-session-root", type=Path, required=True)
        child.add_argument("--project-commit", required=True)
        if command == "create":
            child.add_argument("--experiment-root", type=Path, required=True)
        else:
            child.add_argument("--configuration", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "create":
        create_artifact(
            args.experiment_root, args.artifact, args.service_session_root,
            args.project_commit,
        )
    else:
        verify_artifact(
            args.artifact, args.service_session_root, args.project_commit,
            args.configuration,
        )


if __name__ == "__main__":
    main()
