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


SCHEMA_VERSION = "vision-service-session-1.1"
PREFLIGHT_SCHEMA_VERSION = "chandra-streaming-preflight-1.1"
DEFAULT_SERVICE_COUNT = 8
MINIMUM_SERVICE_COUNT = 2
MAXIMUM_SERVICE_COUNT = 16
SLOTS = tuple(range(DEFAULT_SERVICE_COUNT))
SLOT_MODEL_KINDS = {
    0: "chandra",
    1: "chandra",
    2: "chandra",
    3: "chandra",
    4: "granite",
    5: "granite",
    6: "granite",
    7: "granite",
}
HEALTH_MAX_AGE_SECONDS = 60


def validate_binding_identity(generation: int, phase: str) -> None:
    if generation < 1 or phase != "scale":
        raise ValueError("Scale bindings require a positive generation")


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


def configured_slot_model_kinds(root: Path) -> dict[int, str]:
    """Return the immutable slot-to-model assignment for one session."""

    session = read_object(root / "session.json")
    return {
        int(item["slot"]): str(item["initial_model_kind"])
        for item in session.get("slots", [])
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


def validate_live_services(
    root: Path,
    now_epoch: int | None = None,
    minimum_services: int | None = None,
    require_both_models: bool = False,
) -> list[dict[str, Any]]:
    """Return fresh services, optionally allowing a healthy session subset."""

    now_epoch = now_epoch or int(time.time())
    slot_model_kinds = configured_slot_model_kinds(root)
    required = len(slot_model_kinds) if minimum_services is None else minimum_services
    if required < 1 or required > len(slot_model_kinds):
        raise ValueError("Minimum live service count is outside the session size")
    services = []
    for slot in slot_model_kinds:
        try:
            accepted = latest_accepted(root, slot)
        except ValueError:
            if minimum_services is None:
                raise
            continue
        generation = int(accepted.get("generation", 0))
        try:
            health = read_object(root / "health" / f"slot-{slot}.json")
        except FileNotFoundError:
            if minimum_services is None:
                raise
            continue
        exit_path = root / "exits" / f"slot-{slot}-generation-{generation:04d}.json"
        if not service_is_current(
            accepted, health, now_epoch, exit_path.is_file()
        ):
            if minimum_services is None:
                raise ValueError(
                    f"Vision service slot {slot} is not currently healthy"
                )
            continue
        services.append(accepted)
    if len(services) < required:
        raise ValueError(
            f"Only {len(services)} of {required} required vision services are healthy"
        )
    if len({item.get("gpu_uuid") for item in services}) != len(services):
        raise ValueError("Vision services do not use distinct GPUs")
    if any(
        item.get("model_kind") not in {"chandra", "granite"}
        for item in services
    ):
        raise ValueError("Vision services contain an unsupported model assignment")
    if require_both_models and {
        str(item.get("model_kind")) for item in services
    } != {"chandra", "granite"}:
        raise ValueError("Healthy services must include Chandra and Granite")
    for item in services:
        slot = int(item.get("slot", -1))
        if (
            int(item.get("generation", 0)) == 1
            and item.get("model_kind") != slot_model_kinds.get(slot)
        ):
            raise ValueError("Initial vision service has the wrong model assignment")
    session = read_object(root / "session.json")
    expected_models = {
        str(key): str(value)
        for key, value in dict(session.get("models", {})).items()
    }
    if any(
        str(item.get("model_id"))
        != expected_models.get(str(item.get("model_kind")))
        for item in services
    ):
        raise ValueError("Vision services do not use the session model IDs")
    return services


def initialize(
    root: Path,
    chandra_model_id: str,
    granite_model_id: str,
    project_commit: str,
    service_count: int = DEFAULT_SERVICE_COUNT,
) -> None:
    if not MINIMUM_SERVICE_COUNT <= service_count <= MAXIMUM_SERVICE_COUNT:
        raise ValueError(
            f"Service count must be from {MINIMUM_SERVICE_COUNT} "
            f"to {MAXIMUM_SERVICE_COUNT}"
        )
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"Service session must be new and empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    for name in (
        "accepted", "detached", "exits", "health", "queue-bindings",
        "scale-fence-acks", "telemetry", "switch-requests",
        "model-switch-events", "rebalance-snapshots",
    ):
        (root / name).mkdir()
    chandra_services = (service_count + 1) // 2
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
                "initial_model_kind": model_kind,
                "port_assignment": "job_id_seeded_available_loopback_port",
                "gpu_count": 1,
            }
            for slot in range(service_count)
            for model_kind in (
                "chandra" if slot < chandra_services else "granite",
            )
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
    configuration: Path, minimum_services: int | None = None,
) -> Path:
    validate_binding_identity(generation, phase)
    active_path = root / "active-binding.json"
    if active_path.is_file():
        active = read_object(active_path)
        if generation <= int(active.get("binding_generation", 0)):
            raise ValueError("Scale binding generation must increase")
    live_services = validate_live_services(
        root, minimum_services=minimum_services
    )
    expected_services = [canonical_service(item) for item in live_services]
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
    write_atomic(active_path, binding)
    return path


def unbound_live_service_count(root: Path) -> int:
    """Count healthy services that the active queue binding does not name."""

    try:
        active = read_object(root / "active-binding.json")
        live = validate_live_services(root, minimum_services=1)
    except (FileNotFoundError, ValueError):
        return 0
    bound = {
        str(item.get("identity")) for item in active.get("expected_services", [])
    }
    return sum(service_identity(item) not in bound for item in live)


def record(root: Path, category: str, slot: int, generation: int,
           value: dict[str, Any]) -> None:
    configured_slots = (
        configured_slot_model_kinds(root)
        if (root / "session.json").is_file()
        else {slot: "unknown" for slot in SLOTS}
    )
    if slot not in configured_slots or generation < 1:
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
    init.add_argument("--service-count", type=int, default=DEFAULT_SERVICE_COUNT)
    bind = commands.add_parser("bind")
    bind.add_argument("--root", type=Path, required=True)
    bind.add_argument("--generation", type=int, required=True)
    bind.add_argument("--phase", required=True)
    bind.add_argument("--experiment-root", type=Path, required=True)
    bind.add_argument("--queue-root", type=Path, required=True)
    bind.add_argument("--producer-count", type=int, required=True)
    bind.add_argument("--project-commit", required=True)
    bind.add_argument("--configuration", type=Path, required=True)
    bind.add_argument("--minimum-services", type=int)
    verify_fence = commands.add_parser("verify-scale-fence")
    verify_fence.add_argument("--root", type=Path, required=True)
    verify_detached = commands.add_parser("verify-preflight-detached")
    verify_detached.add_argument("--root", type=Path, required=True)
    verify_live = commands.add_parser("verify-live")
    verify_live.add_argument("--root", type=Path, required=True)
    verify_live.add_argument("--minimum-services", type=int)
    verify_live.add_argument("--require-both-models", action="store_true")
    live_count = commands.add_parser("live-count")
    live_count.add_argument("--root", type=Path, required=True)
    unbound_count = commands.add_parser("unbound-count")
    unbound_count.add_argument("--root", type=Path, required=True)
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
            args.service_count,
        )
    elif args.command == "bind":
        publish_binding(args.root, args.generation, args.phase,
                        args.experiment_root, args.queue_root,
                        args.producer_count, args.project_commit,
                        args.configuration, args.minimum_services)
    elif args.command == "verify-scale-fence":
        validate_scale_fence(args.root)
    elif args.command == "verify-preflight-detached":
        validate_preflight_detached(args.root)
    elif args.command == "verify-live":
        validate_live_services(
            args.root,
            minimum_services=args.minimum_services,
            require_both_models=args.require_both_models,
        )
    elif args.command == "live-count":
        print(len(validate_live_services(args.root, minimum_services=1)))
    elif args.command == "unbound-count":
        print(unbound_live_service_count(args.root))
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
