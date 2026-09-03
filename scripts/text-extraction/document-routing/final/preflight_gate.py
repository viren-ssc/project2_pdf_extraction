#!/usr/bin/env python3

"""Create and verify launch authorization from a successful 25-PDF preflight."""

from __future__ import annotations

import argparse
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


def create_artifact(
    experiment_root: Path,
    artifact: Path,
    allocation_id: str,
    allocation_cluster: str,
    project_commit: str,
) -> dict[str, Any]:
    """Validate all preflight invariants and atomically publish authorization."""

    summary = read_object(experiment_root / "multicluster_summary.json")
    if (
        summary.get("valid_pdfs") != 25
        or not summary.get("pipeline_success")
        or summary.get("partial_report")
    ):
        raise ValueError("Preflight requires exactly 25 successful PDFs")
    telemetry = summary.get("reserved_service_telemetry", {})
    expected_slots = {"0", "1", "2", "3"}
    gpu_by_slot = telemetry.get("gpu_samples_by_slot", {})
    vllm_by_slot = telemetry.get("vllm_metric_samples_by_slot", {})
    if set(gpu_by_slot) != expected_slots or any(
        int(gpu_by_slot[slot]) < 1 for slot in expected_slots
    ):
        raise ValueError("Preflight lacks GPU telemetry from all services")
    if set(vllm_by_slot) != expected_slots or any(
        int(vllm_by_slot[slot]) < 1 for slot in expected_slots
    ):
        raise ValueError("Preflight lacks vLLM telemetry from all services")
    request_models = telemetry.get("request_count_by_model", {})
    if int(request_models.get("granite", 0)) < 1 or int(
        request_models.get("chandra", 0)
    ) < 1:
        raise ValueError("Preflight lacks request telemetry for both models")
    queue_root = experiment_root / "gpu-queue"
    terminals = [
        read_object(path)
        for path in queue_root.glob("batches/batch-*/terminal/*.json")
    ]
    if any(record.get("status") != "success" for record in terminals):
        raise ValueError("Preflight contains terminal GPU failures")
    successful_types = {str(record.get("task_type")) for record in terminals}
    if not successful_types.intersection({"chart", "photograph"}):
        raise ValueError("Preflight did not exercise Granite")
    if "chandra_ocr" not in successful_types:
        raise ValueError("Preflight did not exercise Chandra")
    if any(queue_root.glob("batches/batch-*/pending/*.pending")):
        raise ValueError("Preflight has pending GPU tasks")
    if any(queue_root.glob("batches/batch-*/claims/*.claim")):
        raise ValueError("Preflight has active GPU claims")

    service_root = Path(str(
        summary.get("requested_resources", {}).get("gpu", {}).get(
            "service_session_root", ""
        )
    ))
    validated = read_object(service_root / "validated_services.json")
    if not (service_root / "supervisor.success").is_file():
        raise ValueError("Reserved supervisor did not shut down cleanly")
    services = validated.get("services", [])
    if len(services) != 4 or len({item.get("identity") for item in services}) != 4:
        raise ValueError("Preflight requires four distinct validated services")
    if len({item.get("gpu_uuid") for item in services}) != 4:
        raise ValueError("Preflight requires four distinct GPU UUIDs")
    if {item.get("allocation_id") for item in services} != {allocation_id}:
        raise ValueError("Validated services use a different allocation")

    value = {
        "schema_version": "reserved-preflight-1.0",
        "created_epoch": int(time.time()),
        "allocation_id": allocation_id,
        "allocation_cluster": allocation_cluster,
        "project_commit": project_commit,
        "preflight_experiment_root": str(experiment_root.resolve()),
        "completed_pdfs": 25,
        "successful_task_types": sorted(successful_types),
        "service_identities": [item["identity"] for item in services],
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
    allocation_id: str,
    allocation_cluster: str,
    project_commit: str,
    configuration: Path,
) -> None:
    value = read_object(artifact)
    expected = {
        "passed": True,
        "allocation_id": allocation_id,
        "allocation_cluster": allocation_cluster,
        "project_commit": project_commit,
        "completed_pdfs": 25,
    }
    for key, expected_value in expected.items():
        if value.get(key) != expected_value:
            raise ValueError(f"Preflight artifact mismatch for {key}")
    task_types = set(value.get("successful_task_types", []))
    if "chandra_ocr" not in task_types or not task_types.intersection(
        {"chart", "photograph"}
    ):
        raise ValueError("Preflight artifact lacks both model families")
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
        child.add_argument("--allocation-id", required=True)
        child.add_argument("--allocation-cluster", required=True)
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
            args.experiment_root, args.artifact, args.allocation_id,
            args.allocation_cluster, args.project_commit,
        )
    else:
        verify_artifact(
            args.artifact, args.allocation_id, args.allocation_cluster,
            args.project_commit, args.configuration,
        )


if __name__ == "__main__":
    main()
