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


SCHEMA_VERSION = "chandra-service-session-1.0"
SLOTS = tuple(range(4))
PORTS = (8000, 8001, 8002, 8003)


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
            {"slot": slot, "port": PORTS[slot], "gpu_count": 1}
            for slot in SLOTS
        ],
    })


def publish_binding(
    root: Path, generation: int, phase: str, experiment_root: Path,
    queue_root: Path, producer_count: int, project_commit: str,
    configuration: Path,
) -> Path:
    if phase not in {"preflight", "scale"} or generation not in {1, 2}:
        raise ValueError("Bindings are generation 1 preflight or generation 2 scale")
    if generation == 2:
        gate = root / "preflight_success.json"
        if not gate.is_file() or not read_object(gate).get("passed"):
            raise ValueError("A verified preflight artifact is required for scale")
        if any(not (root / "detached" / f"slot-{slot}-generation-0001.json").is_file()
               for slot in SLOTS):
            raise ValueError("Every service must detach from the sealed preflight")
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
    }
    path = root / "queue-bindings" / f"{generation:04d}-{phase}.json"
    write_atomic(path, binding)
    write_atomic(root / "active-binding.json", binding)
    return path


def record(root: Path, category: str, slot: int, generation: int,
           value: dict[str, Any]) -> None:
    if slot not in SLOTS or generation < 1:
        raise ValueError("Invalid service slot or generation")
    value = {"schema_version": SCHEMA_VERSION, "slot": slot,
             "generation": generation, **value}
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
