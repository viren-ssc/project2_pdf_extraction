#!/usr/bin/env python3

"""Coordinate durable, single-slot Granite and Chandra model switches."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from gpu_task_queue import GpuTaskQueue, read_json_object
from reserved_rebalancing import (
    MODEL_KINDS,
    QueueEstimate,
    RebalanceDecision,
    RebalancePolicy,
    RebalanceSettings,
)
from service_session import latest_accepted, write_atomic


STATE_SCHEMA_VERSION = "dynamic-gpu-rebalancer-1.0"
DEFAULT_SERVICE_SECONDS = {"chandra": 90.0, "granite": 30.0}


def optional_object(path: Path) -> dict[str, Any]:
    """Read a JSON object, returning an empty object when it is absent."""

    try:
        return read_json_object(path)
    except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError):
        return {}


def active_services(
    session_root: Path,
    now_epoch: int | None = None,
) -> list[dict[str, Any]]:
    """Return current healthy generation records for all available slots."""

    now_epoch = now_epoch or int(time.time())
    services = []
    for health_path in sorted((session_root / "health").glob("slot-*.json")):
        health = optional_object(health_path)
        try:
            slot = int(health["slot"])
            accepted = latest_accepted(session_root, slot)
        except (KeyError, OSError, ValueError):
            continue
        if (
            int(health.get("service_generation", -1))
            != int(accepted.get("generation", -2))
            or health.get("model_kind") != accepted.get("model_kind")
            or health.get("vllm_metrics_ok") is not True
            or int(health.get("port", -1)) != int(accepted.get("port", -2))
            or int(health.get("server_pid", -1))
            != int(accepted.get("server_pid", -2))
            or not 0 <= now_epoch - int(health.get("sampled_epoch", 0)) <= 60
        ):
            continue
        services.append(accepted)
    return services


def task_duration_samples(queue: GpuTaskQueue) -> dict[str, list[float]]:
    """Collect successful inference durations from canonical terminal records."""

    samples = {kind: [] for kind in MODEL_KINDS}
    for path in queue._iter_terminal_markers():
        record = optional_object(path)
        model_kind = str(record.get("model_kind") or "")
        duration = record.get("inference_seconds")
        if model_kind in samples and isinstance(duration, (int, float)) and duration > 0:
            samples[model_kind].append(float(duration))
    return samples


def rolling_mean(values: list[float], fallback: float, limit: int = 100) -> float:
    """Return a bounded rolling mean with an explicit cold-start fallback."""

    selected = values[-limit:]
    return sum(selected) / len(selected) if selected else fallback


def queue_estimates(queue: GpuTaskQueue, status: dict[str, Any]) -> dict[str, QueueEstimate]:
    """Estimate remaining service time, including producer and retry forecasts."""

    samples = task_duration_samples(queue)
    producer_count = len(list((queue.root / "producers").glob("*.json")))
    unfinished = max(0, queue.configuration.expected_producers - producer_count)
    total_tasks = status.get("task_count", 0)
    attempts = len(list(
        (queue.root / "batches").glob("batch-*/attempts/*/attempt-*.json")
    ))
    retry_rate = max(0.0, attempts / max(1, int(total_tasks)) - 1.0)
    estimates = {}
    for model_kind in MODEL_KINDS:
        model_tasks = int(status.get("task_count_by_model", {}).get(model_kind, 0))
        tasks_per_producer = model_tasks / max(1, producer_count)
        estimates[model_kind] = QueueEstimate(
            pending=int(status.get("pending_tasks_by_model", {}).get(model_kind, 0)),
            active=int(status.get("active_claims_by_model", {}).get(model_kind, 0)),
            service_seconds=rolling_mean(
                samples[model_kind], DEFAULT_SERVICE_SECONDS[model_kind]
            ),
            expected_arrivals=(
                0.0 if status.get("production_complete")
                else unfinished * tasks_per_producer
            ),
            retry_rate=retry_rate,
        )
    return estimates


def policy_from_state(
    settings: RebalanceSettings,
    services: list[dict[str, Any]],
    state: dict[str, Any],
) -> RebalancePolicy:
    """Restore policy hysteresis and failure state from durable JSON."""

    layout = {
        kind: sum(item.get("model_kind") == kind for item in services)
        for kind in MODEL_KINDS
    }
    policy = RebalancePolicy(settings=settings, layout=layout)
    policy.last_transition_by_slot = {
        int(key): float(value)
        for key, value in dict(state.get("last_transition_by_slot", {})).items()
    }
    policy.failed_switches_by_slot = {
        int(key): int(value)
        for key, value in dict(state.get("failed_switches_by_slot", {})).items()
    }
    candidate = state.get("candidate_layout")
    if isinstance(candidate, dict):
        policy.candidate_layout = {
            kind: int(candidate[kind]) for kind in MODEL_KINDS
        }
    policy.candidate_observations = int(state.get("candidate_observations", 0))
    return policy


def persist_state(
    path: Path,
    policy: RebalancePolicy,
    observed_epoch: int,
    processed_switch_events: list[str] | None = None,
) -> None:
    """Persist policy history so controller restarts preserve safeguards."""

    write_atomic(path, {
        "schema_version": STATE_SCHEMA_VERSION,
        "observed_epoch": observed_epoch,
        "layout": policy.layout,
        "candidate_layout": policy.candidate_layout,
        "candidate_observations": policy.candidate_observations,
        "last_transition_by_slot": policy.last_transition_by_slot,
        "failed_switches_by_slot": policy.failed_switches_by_slot,
        "processed_switch_events": processed_switch_events or [],
    })


def apply_switch_events(
    session_root: Path,
    policy: RebalancePolicy,
    state: dict[str, Any],
) -> list[str]:
    """Apply each completed switch event once to dwell and failure state."""

    processed = {str(value) for value in state.get("processed_switch_events", [])}
    for path in sorted((session_root / "model-switch-events").glob("*.json")):
        if path.name in processed:
            continue
        event = optional_object(path)
        try:
            slot = int(event["slot"])
        except (KeyError, TypeError, ValueError):
            continue
        if event.get("status") == "success":
            policy.last_transition_by_slot[slot] = float(
                event.get("completed_epoch", 0)
            )
            policy.failed_switches_by_slot[slot] = 0
        elif event.get("status") in {"failed", "rolled_back"}:
            policy.record_failure(slot)
        policy.candidate_layout = None
        policy.candidate_observations = 0
        processed.add(path.name)
    return sorted(processed)


def select_slot(
    services: list[dict[str, Any]],
    decision: RebalanceDecision,
    policy: RebalancePolicy,
    now_epoch: int,
) -> int:
    """Choose the longest-dwelling healthy source slot."""

    candidates = [
        int(item["slot"])
        for item in services
        if item.get("model_kind") == decision.source_model
        and policy.failed_switches_by_slot.get(int(item["slot"]), 0)
        < policy.settings.maximum_switch_failures
        and now_epoch - policy.last_transition_by_slot.get(int(item["slot"]), 0)
        >= policy.settings.minimum_dwell_seconds
    ]
    if not candidates:
        raise ValueError("No eligible source slot remains")
    return min(candidates, key=lambda slot: policy.last_transition_by_slot.get(slot, 0))


def publish_request(
    session_root: Path,
    service: dict[str, Any],
    decision: RebalanceDecision,
    now_epoch: int,
) -> Path:
    """Publish one idempotent request for the next service generation."""

    slot = int(service["slot"])
    current_generation = int(service["generation"])
    path = session_root / "switch-requests" / f"slot-{slot}.json"
    existing = optional_object(path)
    if existing.get("status") == "requested":
        return path
    write_atomic(path, {
        "schema_version": STATE_SCHEMA_VERSION,
        "status": "requested",
        "requested_epoch": now_epoch,
        "slot": slot,
        "source_model": decision.source_model,
        "target_model": decision.target_model,
        "source_generation": current_generation,
        "target_generation": current_generation + 1,
        "source_identity": (
            f"{service.get('job_id')}:{slot}:{current_generation}"
        ),
        "gpu_uuid": service.get("gpu_uuid"),
        "old_layout": decision.old_layout,
        "new_layout": decision.new_layout,
        "desired_layout": decision.desired_layout,
        "predicted_seconds_saved": decision.predicted_seconds_saved,
        "required_seconds_saved": decision.required_seconds_saved,
    })
    return path


def sample_once(
    queue_root: Path,
    session_root: Path,
    settings: RebalanceSettings,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    """Observe current work and publish at most one slot-switch request."""

    now_epoch = now_epoch or int(time.time())
    measured_switch_seconds = [
        float(record["switch_seconds"])
        for path in sorted((session_root / "model-switch-events").glob("*.json"))
        if (record := optional_object(path)).get("status") == "success"
        and isinstance(record.get("switch_seconds"), (int, float))
        and float(record["switch_seconds"]) > 0
    ]
    if measured_switch_seconds:
        settings = replace(
            settings,
            switch_cost_seconds=rolling_mean(
                measured_switch_seconds, settings.switch_cost_seconds, limit=10
            ),
        )
    queue = GpuTaskQueue.open(queue_root)
    status = queue.status(now_epoch)
    services = active_services(session_root, now_epoch)
    if len(services) != settings.total_slots:
        raise ValueError("Rebalancing requires every configured service slot to be healthy")
    state_path = session_root / "rebalance-state.json"
    state = optional_object(state_path)
    policy = policy_from_state(settings, services, state)
    processed_events = apply_switch_events(session_root, policy, state)
    estimates = queue_estimates(queue, status)
    eligible = {
        kind: [int(item["slot"]) for item in services if item.get("model_kind") == kind]
        for kind in MODEL_KINDS
    }
    outstanding = [
        path for path in (session_root / "switch-requests").glob("slot-*.json")
        if optional_object(path).get("status") == "requested"
    ]
    decision = None if outstanding else policy.observe(
        estimates, now_epoch,
        production_complete=bool(status.get("production_complete")),
        eligible_source_slots=eligible,
    )
    request_path = None
    if decision is not None:
        slot = select_slot(services, decision, policy, now_epoch)
        service = next(item for item in services if int(item["slot"]) == slot)
        request_path = publish_request(session_root, service, decision, now_epoch)
    persist_state(state_path, policy, now_epoch, processed_events)
    snapshot = {
        "schema_version": STATE_SCHEMA_VERSION,
        "observed_epoch": now_epoch,
        "production_complete": status.get("production_complete"),
        "layout": policy.layout,
        "switch_cost_seconds": settings.switch_cost_seconds,
        "estimates": {kind: asdict(value) | {"task_seconds": value.task_seconds}
                      for kind, value in estimates.items()},
        "decision": asdict(decision) if decision else None,
        "request": str(request_path) if request_path else None,
    }
    write_atomic(
        session_root / "rebalance-snapshots" / f"{now_epoch}.json",
        snapshot,
    )
    return snapshot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue-root", type=Path, required=True)
    parser.add_argument("--session-root", type=Path, required=True)
    parser.add_argument("--persistence-samples", type=int, default=5)
    parser.add_argument("--minimum-dwell-seconds", type=int, default=1800)
    parser.add_argument("--benefit-multiplier", type=float, default=2.0)
    parser.add_argument("--switch-cost-seconds", type=float, default=300.0)
    parser.add_argument("--maximum-switch-failures", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = RebalanceSettings(
        persistence_samples=args.persistence_samples,
        minimum_dwell_seconds=args.minimum_dwell_seconds,
        benefit_multiplier=args.benefit_multiplier,
        switch_cost_seconds=args.switch_cost_seconds,
        maximum_switch_failures=args.maximum_switch_failures,
    )
    print(json.dumps(sample_once(
        args.queue_root, args.session_root, settings
    ), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
