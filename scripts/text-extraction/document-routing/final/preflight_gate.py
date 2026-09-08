#!/usr/bin/env python3

"""Create and verify launch authorization from a successful 25-PDF preflight."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any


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
        "chandra_routing_mode": configuration.get("chandra_routing_mode"),
        "chandra_failure_fallback": configuration.get("chandra_failure_fallback"),
    }
    canonical = json.dumps(
        profile, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def validate_task_artifact(record: dict[str, Any]) -> None:
    """Recheck each published Chandra result at the launch gate."""

    output = Path(str(record.get("output_folder", "")))
    task_type = record.get("task_type")
    metadata_name = "result.json" if task_type == "chandra_ocr" else "granite_metadata.json"
    metadata = read_object(output / metadata_name)
    if metadata.get("status") != "success":
        raise ValueError(f"Unsuccessful {task_type} metadata: {output}")
    if task_type == "chart":
        rows = list(csv.reader((output / "chart_data.csv").open(encoding="utf-8")))
        if not rows or not rows[0] or not any(cell.strip() for cell in rows[0]):
            raise ValueError(f"Chart has no CSV header: {output}")
        if any(len(row) != len(rows[0]) for row in rows):
            raise ValueError(f"Chart CSV is ragged: {output}")
        if not (output / "chart_summary.txt").read_text(encoding="utf-8").strip():
            raise ValueError(f"Chart has no summary: {output}")
    elif task_type == "photograph":
        if not (output / "picture_summary.txt").read_text(encoding="utf-8").strip():
            raise ValueError(f"Photograph has no description: {output}")
    elif task_type == "chandra_ocr":
        if not str(metadata.get("parsed_markdown") or "").strip():
            raise ValueError(f"OCR result has no parsed content: {output}")
        if not all(metadata.get("output_validation", {}).values()):
            raise ValueError(f"OCR result failed validation: {output}")


def create_artifact(
    experiment_root: Path,
    artifact: Path,
    service_session_root: Path,
    project_commit: str,
) -> dict[str, Any]:
    """Validate all preflight invariants and atomically publish authorization."""

    summary = read_object(experiment_root / "multicluster_summary.json")
    if (
        summary.get("valid_pdfs") != 25
        or summary.get("pipeline_complete") != 25
        or not summary.get("pipeline_success")
        or summary.get("partial_report")
    ):
        raise ValueError("Preflight requires exactly 25 successful PDFs")
    expected_slots = {"0", "1", "2", "3"}
    queue_root = experiment_root / "gpu-queue"
    terminals = [
        read_object(path)
        for path in queue_root.glob("batches/batch-*/terminal/*.json")
    ]
    if any(record.get("status") != "success" for record in terminals):
        raise ValueError("Preflight contains terminal GPU failures")
    for terminal in terminals:
        validate_task_artifact(terminal)
    successful_types = {str(record.get("task_type")) for record in terminals}
    if not {"chart", "photograph", "chandra_ocr"}.issubset(successful_types):
        raise ValueError("Preflight did not exercise every Chandra task type")
    if any(queue_root.glob("batches/batch-*/pending/*.pending")):
        raise ValueError("Preflight has pending GPU tasks")
    if any(queue_root.glob("batches/batch-*/claims/*.claim")):
        raise ValueError("Preflight has active GPU claims")

    services = []
    session = read_object(service_session_root / "session.json")
    if session.get("project_commit") != project_commit:
        raise ValueError("Service session uses a different project commit")
    for slot in sorted(expected_slots):
        records = sorted((service_session_root / "accepted").glob(
            f"slot-{slot}-generation-*.json"
        ))
        if not records:
            raise ValueError(f"Chandra slot {slot} was not accepted")
        services.append(read_object(records[-1]))
        health_path = service_session_root / "health" / f"slot-{slot}.json"
        if not health_path.is_file():
            raise ValueError(f"Chandra slot {slot} lacks health telemetry")
        if not read_object(health_path).get("vllm_metrics_ok"):
            raise ValueError(f"Chandra slot {slot} failed vLLM health sampling")
    identities = {
        f"{item.get('job_id')}:{item.get('slot')}:{item.get('generation')}"
        for item in services
    }
    if len(services) != 4 or len(identities) != 4:
        raise ValueError("Preflight requires four distinct validated services")
    if len({item.get("gpu_uuid") for item in services}) != 4:
        raise ValueError("Preflight requires four distinct GPU UUIDs")
    if {item.get("model_id") for item in services} != {session.get("model_id")}:
        raise ValueError("Accepted services use an unexpected model")

    value = {
        "schema_version": "chandra-streaming-preflight-1.0",
        "created_epoch": int(time.time()),
        "service_session_root": str(service_session_root.resolve()),
        "project_commit": project_commit,
        "preflight_experiment_root": str(experiment_root.resolve()),
        "completed_pdfs": 25,
        "successful_task_types": sorted(successful_types),
        "service_identities": sorted(identities),
        "gpu_uuids": sorted(item["gpu_uuid"] for item in services),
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
    expected = {
        "passed": True,
        "service_session_root": str(service_session_root.resolve()),
        "project_commit": project_commit,
        "completed_pdfs": 25,
    }
    for key, expected_value in expected.items():
        if value.get(key) != expected_value:
            raise ValueError(f"Preflight artifact mismatch for {key}")
    task_types = set(value.get("successful_task_types", []))
    if not {"chart", "photograph", "chandra_ocr"}.issubset(task_types):
        raise ValueError("Preflight artifact lacks a Chandra task type")
    if len(set(value.get("service_identities", []))) != 4:
        raise ValueError("Preflight artifact lacks four service identities")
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
