#!/usr/bin/env python3

"""Manage atomic queue bindings for persistent vision service jobs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "vision-service-session-1.0"
PREFLIGHT_SCHEMA_VERSION = "chandra-streaming-preflight-1.1"
SLOTS = tuple(range(4))
SLOT_MODEL_KINDS = {
    0: "chandra",
    1: "chandra",
    2: "granite",
    3: "granite",
}
HEALTH_MAX_AGE_SECONDS = 60


def validate_binding_identity(generation: int, phase: str) -> None:
    if (generation, phase) not in {(1, "preflight"), (2, "scale")}:
        raise ValueError("Bindings are generation 1 preflight or generation 2 scale")


def service_is_current(
    accepted: dict[str, Any], health: dict[str, Any], now_epoch: int,
    exit_exists: bool,
) -> bool:
    generation = int(accepted.get("generation", 0))
    return (
        generation > 0
        and accepted.get("status") == "accepted"
        and accepted.get("model_kind") == health.get("model_kind")
        and int(health.get("service_generation", -1)) == generation
        and int(health.get("port", -1)) == int(accepted.get("port", -2))
        and int(health.get("server_pid", -1))
        == int(accepted.get("server_pid", -2))
        and 0 <= now_epoch - int(health.get("sampled_epoch", 0)) <= HEALTH_MAX_AGE_SECONDS
        and health.get("vllm_metrics_ok") is True
        and not exit_exists
    )


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def write_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".partial"
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(value, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def configuration_fingerprint(configuration: Path) -> str:
    return hashlib.sha256(configuration.read_bytes()).hexdigest()


def latest_accepted(root: Path, slot: int) -> dict[str, Any]:
    records = sorted((root / "accepted").glob(
        f"slot-{slot}-generation-*.json"
    ))
    if not records:
        raise ValueError(f"Vision service slot {slot} has no accepted generation")
    return read_object(records[-1])


def service_identity(service: dict[str, Any]) -> str:
    return (
        f"{service.get('job_id')}:{service.get('slot')}:"
        f"{service.get('generation')}"
    )


def canonical_service(service: dict[str, Any]) -> dict[str, Any]:
    """Return the service fields sealed into preflight authorization."""

    return {
        "slot": int(service["slot"]),
        "identity": service_identity(service),
        "gpu_uuid": service["gpu_uuid"],
        "model_kind": service["model_kind"],
        "model_id": service["model_id"],
    }


def validate_detached_services(
    root: Path,
    expected_services: list[dict[str, Any]],
    binding_generation: int,
) -> None:
    """Require each sealed model generation to have detached from its queue."""

    for expected in expected_services:
        identity_parts = str(expected.get("identity", "")).split(":")
        if len(identity_parts) != 3 or not identity_parts[2].isdigit():
            raise ValueError("Preflight service identity is malformed")
        generation = int(identity_parts[2])
        slot = int(expected["slot"])
        detached = read_object(
            root / "detached" /
            f"slot-{slot}-generation-{generation:04d}.json"
        )
        if detached.get("status") != "detached":
            raise ValueError("Preflight service did not detach successfully")
        if int(detached.get("binding_generation", 0)) != binding_generation:
            raise ValueError("Service detached from an unexpected queue binding")
        if canonical_service(detached) != expected:
            raise ValueError("Detached service differs from preflight provenance")


def validate_live_services(root: Path, now_epoch: int | None = None) -> list[dict[str, Any]]:
    """Require four fresh, generation-matched services with no exit record."""

    now_epoch = now_epoch or int(time.time())
    services = []
    for slot in SLOTS:
        accepted = latest_accepted(root, slot)
        generation = int(accepted.get("generation", 0))
        health = read_object(root / "health" / f"slot-{slot}.json")
        exit_path = root / "exits" / f"slot-{slot}-generation-{generation:04d}.json"
        if not service_is_current(
            accepted, health, now_epoch, exit_path.is_file()
        ):
            raise ValueError(f"Vision service slot {slot} is not currently healthy")
        services.append(accepted)
    if len({item.get("gpu_uuid") for item in services}) != len(SLOTS):
        raise ValueError("Vision services do not use four distinct GPUs")
    if {
        int(item.get("slot", -1)): item.get("model_kind") for item in services
    } != SLOT_MODEL_KINDS:
        raise ValueError("Vision services do not provide the required model split")
    session = read_object(root / "session.json")
    expected_models = {
        str(key): str(value)
        for key, value in dict(session.get("models", {})).items()
    }
    accepted_models = {
        str(item.get("model_kind")): str(item.get("model_id"))
        for item in services
    }
    if accepted_models != expected_models:
        raise ValueError("Vision services do not use the session model IDs")
    return services


def initialize(
    root: Path,
    chandra_model_id: str,
    granite_model_id: str,
    project_commit: str,
) -> None:
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"Service session must be new and empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    for name in (
        "accepted", "detached", "exits", "health", "queue-bindings",
        "scale-fence-acks",
    ):
        (root / name).mkdir()
    write_atomic(root / "session.json", {
        "schema_version": SCHEMA_VERSION,
        "created_epoch": int(time.time()),
        "models": {
            "chandra": chandra_model_id,
            "granite": granite_model_id,
        },
        "project_commit": project_commit,
        "slots": [
            {
                "slot": slot,
                "model_kind": SLOT_MODEL_KINDS[slot],
                "port_assignment": "job_id_seeded_available_loopback_port",
                "gpu_count": 1,
            }
            for slot in SLOTS
        ],
    })


def validate_scale_fence(root: Path, now_epoch: int | None = None) -> None:
    """Require all current services to acknowledge the durable scale fence."""

    if not (root / "scale-fence").is_file():
        raise ValueError("Scale fence has not been published")
    for service in validate_live_services(root, now_epoch):
        slot = int(service["slot"])
        generation = int(service["generation"])
        acknowledgement = read_object(
            root / "scale-fence-acks" /
            f"slot-{slot}-generation-{generation:04d}.json"
        )
        if acknowledgement.get("status") != "fenced":
            raise ValueError("Vision service did not acknowledge the scale fence")
        if canonical_service(acknowledgement) != canonical_service(service):
            raise ValueError("Scale fence acknowledgement has stale provenance")


def validate_preflight_detached(root: Path) -> None:
    """Require current services to have detached from preflight binding one."""

    services = validate_live_services(root)
    validate_detached_services(
        root,
        [canonical_service(service) for service in services],
        1,
    )


def publish_binding(
    root: Path, generation: int, phase: str, experiment_root: Path,
    queue_root: Path, producer_count: int, project_commit: str,
    configuration: Path,
) -> Path:
    validate_binding_identity(generation, phase)
    if generation == 2:
        gate = root / "preflight_success.json"
        if not gate.is_file():
            raise ValueError("A verified preflight artifact is required for scale")
        artifact = read_object(gate)
        if (
            artifact.get("schema_version") != PREFLIGHT_SCHEMA_VERSION
            or not artifact.get("passed")
        ):
            raise ValueError("A verified preflight artifact is required for scale")
        expected_services = artifact.get("services")
        if not isinstance(expected_services, list):
            raise ValueError("Preflight artifact has no canonical services")
        validate_detached_services(root, expected_services, 1)
        live_services = validate_live_services(root)
        current_services = [canonical_service(item) for item in live_services]
        if expected_services != current_services:
            raise ValueError("Live vision services differ from the preflight artifact")
    else:
        expected_services = []
    binding = {
        "schema_version": SCHEMA_VERSION,
        "binding_generation": generation,
        "phase": phase,
        "experiment_root": str(experiment_root.resolve()),
        "gpu_queue_root": str(queue_root.resolve()),
        "expected_producer_count": producer_count,
        "activation_epoch": int(time.time()),
        "project_commit": project_commit,
        "configuration_sha256": configuration_fingerprint(configuration),
        "expected_services": expected_services,
    }
    path = root / "queue-bindings" / f"{generation:04d}-{phase}.json"
    write_atomic(path, binding)
    write_atomic(root / "active-binding.json", binding)
    return path


def record(root: Path, category: str, slot: int, generation: int,
           value: dict[str, Any]) -> None:
    if slot not in SLOTS or generation < 1:
        raise ValueError("Invalid service slot or generation")
    value = {**value, "schema_version": SCHEMA_VERSION, "slot": slot,
             "generation": generation}
    write_atomic(root / category / f"slot-{slot}-generation-{generation:04d}.json", value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init")
    init.add_argument("--root", type=Path, required=True)
    init.add_argument("--chandra-model-id", required=True)
    init.add_argument("--granite-model-id", required=True)
    init.add_argument("--project-commit", required=True)
    bind = commands.add_parser("bind")
    bind.add_argument("--root", type=Path, required=True)
    bind.add_argument("--generation", type=int, required=True)
    bind.add_argument("--phase", required=True)
    bind.add_argument("--experiment-root", type=Path, required=True)
    bind.add_argument("--queue-root", type=Path, required=True)
    bind.add_argument("--producer-count", type=int, required=True)
    bind.add_argument("--project-commit", required=True)
    bind.add_argument("--configuration", type=Path, required=True)
    verify_fence = commands.add_parser("verify-scale-fence")
    verify_fence.add_argument("--root", type=Path, required=True)
    verify_detached = commands.add_parser("verify-preflight-detached")
    verify_detached.add_argument("--root", type=Path, required=True)
    for command in ("accept", "detach", "exit", "fence"):
        child = commands.add_parser(command)
        child.add_argument("--root", type=Path, required=True)
        child.add_argument("--slot", type=int, required=True)
        child.add_argument("--generation", type=int, required=True)
        child.add_argument("--record", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "init":
        initialize(
            args.root,
            args.chandra_model_id,
            args.granite_model_id,
            args.project_commit,
        )
    elif args.command == "bind":
        publish_binding(args.root, args.generation, args.phase,
                        args.experiment_root, args.queue_root,
                        args.producer_count, args.project_commit,
                        args.configuration)
    elif args.command == "verify-scale-fence":
        validate_scale_fence(args.root)
    elif args.command == "verify-preflight-detached":
        validate_preflight_detached(args.root)
    else:
        category = {
            "accept": "accepted",
            "detach": "detached",
            "exit": "exits",
            "fence": "scale-fence-acks",
        }[args.command]
        record(args.root, category, args.slot, args.generation,
               read_object(args.record))


if __name__ == "__main__":
    main()
