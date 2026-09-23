#!/usr/bin/env python3

"""Validate and seal recovery plans for interrupted streaming experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


PLAN_SCHEMA_VERSION = "streaming-recovery-plan-1.0"
CPU_LEDGER_SCHEMA_VERSION = "cpu-attempt-ledger-1.0"
GPU_QUEUE_SCHEMA_VERSIONS = {"1.1", "1.2", "1.3"}
FINALIZATION_QUEUE_SCHEMA_VERSION = "1.1-finalization-heartbeats"
SERVICE_SESSION_SCHEMA_VERSION = "vision-service-session-1.1"
SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
REQUIRED_PATHS = (
    "resource_configuration.json",
    "source_pdf_list.txt",
    "documents.jsonl",
    "run_folders.txt",
    "job_ids.tsv",
    "cpu-attempt-ledger/ledger_metadata.json",
    "gpu-queue/queue_metadata.json",
    "finalize-queue/queue_metadata.json",
)


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def nonempty_lines(path: Path) -> int:
    return sum(bool(line.strip()) for line in path.read_text(encoding="utf-8").splitlines())


def current_commit(project_root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(project_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def checkout_is_clean(project_root: Path) -> bool:
    result = subprocess.run(
        [
            "git", "-C", str(project_root), "status", "--porcelain",
            "--untracked-files=normal",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return not result.stdout.strip()


def command_json(script: Path, *arguments: str) -> dict[str, Any]:
    result = subprocess.run(
        [sys.executable, str(script), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    value = json.loads(result.stdout)
    if not isinstance(value, dict):
        raise ValueError(f"Status command did not return an object: {script}")
    return value


def validate_plan_inputs(
    project_root: Path,
    experiment_root: Path,
    output_root: Path,
    run_family: str,
    service_session_root: Path,
    expected_commit: str,
    allow_existing_session: bool = False,
) -> dict[str, Any]:
    """Return canonical persisted metadata after fail-closed validation."""

    project_root = project_root.resolve(strict=True)
    experiment_root = experiment_root.resolve(strict=True)
    output_root = output_root.resolve(strict=True)
    service_session_root = service_session_root.resolve(strict=False)

    if not SAFE_IDENTIFIER.fullmatch(run_family):
        raise ValueError("Run family contains unsafe characters")
    if current_commit(project_root) != expected_commit:
        raise ValueError("Project checkout does not match the expected commit")
    if not checkout_is_clean(project_root):
        raise ValueError("Project checkout is dirty")
    session: dict[str, Any] | None = None
    if service_session_root.exists() and not allow_existing_session:
        raise ValueError("Recovery service session must not already exist")
    if allow_existing_session:
        session = read_object(service_session_root / "session.json")
        if session.get("schema_version") != SERVICE_SESSION_SCHEMA_VERSION:
            raise ValueError("Unsupported recovery service session schema")
        if session.get("project_commit") != expected_commit:
            raise ValueError("Recovery service session uses a different commit")
    if service_session_root == experiment_root or experiment_root in service_session_root.parents:
        raise ValueError("Recovery service session must be outside the experiment")
    expected_session_parent = experiment_root.parent / "service-sessions"
    if service_session_root.parent != expected_session_parent:
        raise ValueError("Recovery service session is outside the state session root")

    for relative in REQUIRED_PATHS:
        path = experiment_root / relative
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Required recovery input is missing or unsafe: {path}")

    configuration_path = experiment_root / "resource_configuration.json"
    configuration = read_object(configuration_path)
    if configuration.get("schema_version") != "scale-recovery-1.0":
        raise ValueError("Unsupported resource configuration schema")
    storage = dict(configuration.get("storage", {}))
    if session is not None:
        expected_models = {
            "chandra": configuration["gpu"]["chandra_model_id"],
            "granite": configuration["gpu"]["granite_model_id"],
        }
        if session.get("models") != expected_models:
            raise ValueError("Recovery service session uses different models")
    configured_experiment = Path(str(storage.get("experiment_root", ""))).resolve()
    configured_output = Path(str(storage.get("output_root", ""))).resolve()
    run_output_root = Path(str(storage.get("run_output_root", ""))).resolve()
    run_group = str(storage.get("run_group", ""))
    if configured_experiment != experiment_root:
        raise ValueError("Resource configuration experiment root differs")
    expected_prefix = f"{run_family}_{configuration.get('experiment_phase')}"
    if run_output_root != output_root:
        raise ValueError("Resource configuration run output root differs")
    if run_group != expected_prefix or run_output_root != configured_output / run_group:
        raise ValueError("Run family or run output root differs")

    gpu_metadata = read_object(experiment_root / "gpu-queue/queue_metadata.json")
    ledger_metadata = read_object(
        experiment_root / "cpu-attempt-ledger/ledger_metadata.json"
    )
    final_metadata = read_object(
        experiment_root / "finalize-queue/queue_metadata.json"
    )
    if ledger_metadata.get("schema_version") != CPU_LEDGER_SCHEMA_VERSION:
        raise ValueError("Unsupported CPU ledger schema version")
    if gpu_metadata.get("schema_version") not in GPU_QUEUE_SCHEMA_VERSIONS:
        raise ValueError("Unsupported GPU queue schema version")
    if final_metadata.get("schema_version") != FINALIZATION_QUEUE_SCHEMA_VERSION:
        raise ValueError("Unsupported finalization queue schema version")
    expected = int(gpu_metadata.get("expected_producers", 0))
    counts = {
        "documents": nonempty_lines(experiment_root / "documents.jsonl"),
        "run_folders": nonempty_lines(experiment_root / "run_folders.txt"),
        "cpu_ledger": int(ledger_metadata.get("expected_documents", 0)),
        "gpu_queue": expected,
        "finalization_queue": int(final_metadata.get("expected_documents", 0)),
    }
    if expected < 1 or set(counts.values()) != {expected}:
        raise ValueError(f"Experiment document counts differ: {counts}")
    run_folders = [
        Path(line.strip()).resolve()
        for line in (experiment_root / "run_folders.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    if len(set(run_folders)) != expected or any(
        path.parent != output_root or not path.name.startswith(f"{expected_prefix}_")
        for path in run_folders
    ):
        raise ValueError("Run-folder list is outside the persisted output group")
    if gpu_metadata.get("run_prefix") != expected_prefix:
        raise ValueError("GPU queue run prefix differs from persisted run identity")
    if Path(str(gpu_metadata.get("experiment_root", ""))).resolve() != experiment_root:
        raise ValueError("GPU queue experiment root differs")
    if Path(str(gpu_metadata.get("trusted_output_root", ""))).resolve() != configured_output:
        raise ValueError("GPU queue trusted output root differs")
    if Path(str(final_metadata.get("gpu_queue_root", ""))).resolve() != experiment_root / "gpu-queue":
        raise ValueError("Finalization queue points at a different GPU queue")
    if Path(str(final_metadata.get("run_folder_list", ""))).resolve() != experiment_root / "run_folders.txt":
        raise ValueError("Finalization queue points at a different run-folder list")
    if (experiment_root / "gpu-queue/stop.json").exists():
        raise ValueError("Stopped GPU queues cannot be resumed automatically")

    immutable_paths = {
        relative: sha256(experiment_root / relative) for relative in REQUIRED_PATHS
        if relative != "job_ids.tsv"
    }
    created_epochs = [
        int(gpu_metadata.get("initialized_epoch", 0)),
        int(ledger_metadata.get("created_epoch", 0)),
        int(final_metadata.get("created_epoch", 0)),
    ]
    original_epoch = min(value for value in created_epochs if value > 0)
    final_scripts = project_root / "scripts/text-extraction/document-routing/final"
    status = {
        "cpu": command_json(
            final_scripts / "cpu_attempt_ledger.py", "status",
            "--ledger-root", str(experiment_root / "cpu-attempt-ledger"),
        ),
        "gpu": command_json(
            final_scripts / "gpu_task_queue.py", "status",
            "--queue-root", str(experiment_root / "gpu-queue"),
        ),
        "finalization": command_json(
            final_scripts / "finalization_queue.py", "status",
            "--queue-root", str(experiment_root / "finalize-queue"),
        ),
    }
    if int(status["gpu"].get("active_claims", 0)) > 0:
        raise ValueError("GPU queue still has unexpired active claims")
    if int(status["finalization"].get("active_claims", 0)) > 0:
        raise ValueError("Finalization queue still has unexpired active claims")
    return {
        "project_root": str(project_root),
        "experiment_root": str(experiment_root),
        "output_root": str(output_root),
        "project_output_root": str(configured_output),
        "run_family": run_family,
        "run_prefix": str(gpu_metadata["run_prefix"]),
        "run_group": run_group,
        "service_session_root": str(service_session_root),
        "expected_project_commit": expected_commit,
        "expected_documents": expected,
        "original_records": nonempty_lines(experiment_root / "source_pdf_list.txt"),
        "original_submitted_epoch": original_epoch,
        "configuration": configuration,
        "counts": counts,
        "status": status,
        "immutable_sha256": immutable_paths,
    }


def create_plan(args: argparse.Namespace) -> dict[str, Any]:
    if not SAFE_IDENTIFIER.fullmatch(args.recovery_id):
        raise ValueError("Recovery ID contains unsafe characters")
    expected_output = (
        args.experiment_root.resolve(strict=True)
        / "recoveries" / args.recovery_id / "plan.json"
    )
    if args.output.resolve(strict=False) != expected_output:
        raise ValueError(f"Recovery plan must use the canonical path: {expected_output}")
    validated = validate_plan_inputs(
        args.project_root,
        args.experiment_root,
        args.output_root,
        args.run_family,
        args.service_session_root,
        args.expected_project_commit,
    )
    plan = {
        "schema_version": PLAN_SCHEMA_VERSION,
        "recovery_id": args.recovery_id,
        "created_epoch": int(time.time()),
        **validated,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Recovery plan already exists: {args.output}")
    args.output.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return plan


def verify_plan(
    path: Path, allow_existing_session: bool = False
) -> dict[str, Any]:
    plan = read_object(path.resolve(strict=True))
    if plan.get("schema_version") != PLAN_SCHEMA_VERSION:
        raise ValueError("Unsupported recovery plan schema")
    validated = validate_plan_inputs(
        Path(str(plan["project_root"])),
        Path(str(plan["experiment_root"])),
        Path(str(plan["output_root"])),
        str(plan["run_family"]),
        Path(str(plan["service_session_root"])),
        str(plan["expected_project_commit"]),
        allow_existing_session,
    )
    for key in (
        "project_root", "experiment_root", "output_root", "project_output_root", "run_family",
        "run_prefix", "run_group", "service_session_root",
        "expected_project_commit", "expected_documents", "original_records",
        "original_submitted_epoch", "counts", "immutable_sha256",
    ):
        if plan.get(key) != validated.get(key):
            raise ValueError(f"Recovery plan no longer matches persisted state: {key}")
    return plan


def controller_values(plan: dict[str, Any]) -> list[str]:
    gpu = dict(plan["configuration"]["gpu"])
    coordinator = dict(plan["configuration"]["coordinator"])
    return [
        str(plan["project_root"]), str(plan["experiment_root"]),
        str(plan["project_output_root"]), str(plan["run_family"]),
        str(plan["run_prefix"]), str(plan["run_group"]),
        str(plan["service_session_root"]), str(plan["expected_project_commit"]),
        str(plan["expected_documents"]), str(plan["original_records"]),
        str(plan["original_submitted_epoch"]),
        str(gpu["chandra_model_id"]), str(gpu["granite_model_id"]),
        str(gpu["client_concurrency"]["chandra"]),
        str(gpu["client_concurrency"]["granite"]),
        str(gpu["gpu_memory_utilization"]),
        str(gpu["max_num_seqs"]["chandra"]),
        str(gpu["rebalancing_mode"]), str(gpu["rebalancing_poll_seconds"]),
        str(gpu["rebalancing_persistence_samples"]),
        str(gpu["rebalancing_min_dwell_seconds"]),
        str(gpu["rebalancing_benefit_multiplier"]),
        str(gpu["rebalancing_switch_cost_seconds"]),
        str(gpu["rebalancing_max_switch_failures"]),
        str(gpu["idle_release_seconds"]),
        str(gpu["chandra_max_source_pixels"]),
        str(gpu["chandra_max_input_pixels"]),
        str(gpu["chandra_max_input_edge"]),
        str(coordinator["poll_seconds"]), str(coordinator["queue_snapshot_seconds"]),
        str(coordinator["timeout_seconds"]),
        str(plan["configuration"]["chandra_routing_mode"]),
        str(plan["configuration"]["experiment_phase"]),
        str(gpu["requested_service_count"]),
        str(gpu["startup_minimum_services"]),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--project-root", type=Path, required=True)
    plan.add_argument("--experiment-root", type=Path, required=True)
    plan.add_argument("--output-root", type=Path, required=True)
    plan.add_argument("--run-family", required=True)
    plan.add_argument("--service-session-root", type=Path, required=True)
    plan.add_argument("--expected-project-commit", required=True)
    plan.add_argument("--recovery-id", required=True)
    plan.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--plan", type=Path, required=True)
    verify.add_argument("--allow-existing-session", action="store_true")
    values = commands.add_parser("controller-values")
    values.add_argument("--plan", type=Path, required=True)
    values.add_argument("--allow-existing-session", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "plan":
        result = create_plan(args)
        print(json.dumps(result, ensure_ascii=False))
    else:
        result = verify_plan(args.plan, args.allow_existing_session)
        if args.command == "controller-values":
            print("\n".join(controller_values(result)))
        else:
            print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
