#!/usr/bin/env python3

"""Manage atomic queue bindings for persistent Chandra service jobs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "chandra-service-session-1.1"
SLOTS = tuple(range(2))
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
        raise ValueError(f"Chandra slot {slot} has no accepted generation")
    return read_object(records[-1])


def service_identity(service: dict[str, Any]) -> str:
    return (
        f"{service.get('job_id')}:{service.get('slot')}:"
        f"{service.get('generation')}"
    )


def validate_live_services(root: Path, now_epoch: int | None = None) -> list[dict[str, Any]]:
    """Require two fresh, generation-matched services with no exit record."""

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
            raise ValueError(f"Chandra slot {slot} is not currently healthy")
        services.append(accepted)
    if len({item.get("gpu_uuid") for item in services}) != len(SLOTS):
        raise ValueError("Chandra services do not use two distinct GPUs")
    return services


def initialize(root: Path, model_id: str, project_commit: str) -> None:
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"Service session must be new and empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    for name in ("accepted", "detached", "exits", "health", "queue-bindings"):
        (root / name).mkdir()
    write_atomic(root / "session.json", {
        "schema_version": SCHEMA_VERSION,
        "created_epoch": int(time.time()),
        "model_id": model_id,
        "project_commit": project_commit,
        "slots": [
            {
                "slot": slot,
                "port_assignment": "job_id_seeded_available_loopback_port",
                "gpu_count": 1,
            }
            for slot in SLOTS
        ],
    })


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
            artifact.get("schema_version") != "chandra-streaming-preflight-1.0"
            or not artifact.get("passed")
        ):
            raise ValueError("A verified preflight artifact is required for scale")
        if any(not (root / "detached" / f"slot-{slot}-generation-0001.json").is_file()
               for slot in SLOTS):
            raise ValueError("Every service must detach from the sealed preflight")
        live_services = validate_live_services(root)
        expected_services = artifact.get("services")
        current_services = [
            {
                "slot": int(item["slot"]),
                "identity": service_identity(item),
                "gpu_uuid": item["gpu_uuid"],
            }
            for item in live_services
        ]
        if expected_services != current_services:
            raise ValueError("Live Chandra services differ from the preflight artifact")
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
    init.add_argument("--model-id", required=True)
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
    for command in ("accept", "detach", "exit"):
        child = commands.add_parser(command)
        child.add_argument("--root", type=Path, required=True)
        child.add_argument("--slot", type=int, required=True)
        child.add_argument("--generation", type=int, required=True)
        child.add_argument("--record", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "init":
        initialize(args.root, args.model_id, args.project_commit)
    elif args.command == "bind":
        publish_binding(args.root, args.generation, args.phase,
                        args.experiment_root, args.queue_root,
                        args.producer_count, args.project_commit,
                        args.configuration)
    else:
        category = {"accept": "accepted", "detach": "detached", "exit": "exits"}[args.command]
        record(args.root, category, args.slot, args.generation,
               read_object(args.record))


if __name__ == "__main__":
    main()
