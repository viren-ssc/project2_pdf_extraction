"""Summarize one shared-marker multi-cluster extraction experiment."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    """Parse report inputs."""

    parser = argparse.ArgumentParser(
        description="Create per-document and aggregate multi-cluster reports."
    )
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--run-folder-list", type=Path, required=True)
    parser.add_argument("--original-records", type=int, required=True)
    parser.add_argument("--submitted-epoch", type=int, required=True)
    parser.add_argument("--partial", action="store_true")
    return parser.parse_args()


def read_timing_folder(folder: Path) -> dict[int, dict[str, Any]]:
    """Read seven-column atomic timing records keyed by one-based index."""

    records: dict[int, dict[str, Any]] = {}

    if not folder.is_dir():
        return records

    for path in sorted(folder.glob("*.tsv")):
        fields = path.read_text(encoding="utf-8").strip().split("\t")

        if len(fields) != 7:
            continue

        index, cluster, node, job_id, started, ended, status = fields
        records[int(index)] = {
            "cluster": cluster,
            "node": node,
            "job_id": job_id,
            "started_epoch": int(started),
            "ended_epoch": int(ended),
            "runtime_seconds": int(ended) - int(started),
            "status": status,
        }

    return records


def read_status_folder(folder: Path) -> dict[int, str]:
    """Read atomic status markers keyed by their numeric filename."""

    if not folder.is_dir():
        return {}

    return {
        int(path.stem): path.read_text(encoding="utf-8").strip()
        for path in sorted(folder.glob("*.status"))
        if path.stem.isdigit()
    }


def percentile(values: list[float], fraction: float) -> float | None:
    """Return a nearest-rank percentile for a small experiment."""

    if not values:
        return None

    ordered = sorted(values)
    index = max(
        0,
        min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1),
    )
    return round(ordered[index], 4)


def optional_json(path: Path) -> dict[str, Any]:
    """Read an optional JSON object."""

    if not path.is_file():
        return {}

    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def summarize(args: argparse.Namespace) -> dict[str, Any]:
    """Write per-document CSV and aggregate JSON reports."""

    experiment_root = args.experiment_root.expanduser().resolve(strict=True)
    run_folder_list = args.run_folder_list.expanduser().resolve(strict=True)
    run_folders = [
        Path(line).expanduser().resolve()
        for line in run_folder_list.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    successful_list = experiment_root / "successful_run_folders.txt"
    successful_folders = [
        Path(line).expanduser().resolve()
        for line in successful_list.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    successful_positions = {
        folder: index for index, folder in enumerate(successful_folders, start=1)
    }
    cpu_timings = read_timing_folder(experiment_root / "cpu-timing")
    final_timings = read_timing_folder(experiment_root / "final-timing")
    gpu_timings = read_timing_folder(experiment_root / "gpu-timing")
    cpu_statuses = read_status_folder(experiment_root / "cpu-status")
    final_statuses = read_status_folder(experiment_root / "final-status")
    gpu_statuses = read_status_folder(experiment_root / "gpu-status")
    rows: list[dict[str, Any]] = []

    for index, run_folder in enumerate(run_folders, start=1):
        manifest = optional_json(run_folder / "routing_manifest.json")
        run_summary = optional_json(run_folder / "run_summary.json")
        cpu = cpu_timings.get(index, {})
        final_index = successful_positions.get(run_folder)
        final = final_timings.get(final_index or -1, {})
        final_end = final.get("ended_epoch")
        rows.append({
            "document_index": index,
            "run_name": run_folder.name,
            "source_pdf": manifest.get("source_pdf", ""),
            "pages": run_summary.get("pages", manifest.get("page_count", "")),
            "cpu_cluster": cpu.get("cluster", ""),
            "cpu_node": cpu.get("node", ""),
            "cpu_job_id": cpu.get("job_id", ""),
            "cpu_status": cpu_statuses.get(index, cpu.get("status", "missing")),
            "cpu_runtime_seconds": cpu.get("runtime_seconds", ""),
            "final_cluster": final.get("cluster", ""),
            "final_node": final.get("node", ""),
            "final_job_id": final.get("job_id", ""),
            "final_status": final_statuses.get(
                final_index or -1, final.get("status", "missing")
            ),
            "final_runtime_seconds": final.get("runtime_seconds", ""),
            "end_to_end_seconds": (
                int(final_end) - args.submitted_epoch if final_end else ""
            ),
            "charts_detected": run_summary.get("charts_detected", ""),
            "charts_completed": run_summary.get("charts_completed", ""),
            "photographs_detected": run_summary.get(
                "photographs_detected", ""
            ),
            "photographs_completed": run_summary.get(
                "photographs_completed", ""
            ),
            "granite_model_load_seconds": run_summary.get(
                "granite_model_load_seconds", ""
            ),
            "granite_inference_seconds": run_summary.get(
                "granite_inference_seconds", ""
            ),
            "known_component_runtime_seconds": run_summary.get(
                "known_component_runtime_seconds", ""
            ),
            "pipeline_complete": bool(run_summary.get("pipeline_complete", False)),
        })

    csv_path = experiment_root / "multicluster_documents.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]) if rows else [])

        if rows:
            writer.writeheader()
            writer.writerows(rows)

    cpu_runtimes = [
        float(row["cpu_runtime_seconds"])
        for row in rows
        if row["cpu_runtime_seconds"] != ""
    ]
    end_to_end = [
        float(row["end_to_end_seconds"])
        for row in rows
        if row["end_to_end_seconds"] != ""
    ]
    completed = sum(bool(row["pipeline_complete"]) for row in rows)
    all_timings = [
        *cpu_timings.values(),
        *gpu_timings.values(),
        *final_timings.values(),
    ]
    report_created_epoch = int(time.time())
    timing_ends = [record["ended_epoch"] for record in all_timings]
    if args.partial or not timing_ends:
        timing_ends.append(report_created_epoch)
    last_end = max(timing_ends)
    makespan_seconds = max(0, last_end - args.submitted_epoch)
    summary = {
        "original_records": args.original_records,
        "valid_pdfs": len(rows),
        "excluded_records": max(0, args.original_records - len(rows)),
        "cpu_successes": sum(row["cpu_status"] == "success" for row in rows),
        "finalize_successes": sum(
            row["final_status"] == "success" for row in rows
        ),
        "pipeline_complete": completed,
        "pipeline_incomplete": len(rows) - completed,
        "cpu_cluster_counts": dict(Counter(
            row["cpu_cluster"] for row in rows if row["cpu_cluster"]
        )),
        "final_cluster_counts": dict(Counter(
            row["final_cluster"] for row in rows if row["final_cluster"]
        )),
        "gpu_shard_cluster_counts": dict(Counter(
            record["cluster"] for record in gpu_timings.values()
        )),
        "gpu_shard_failures": sum(
            status != "success" for status in gpu_statuses.values()
        ),
        "makespan_seconds": makespan_seconds,
        "report_created_epoch": report_created_epoch,
        "partial_report": args.partial,
        "completed_pdfs_per_hour": round(
            completed / (makespan_seconds / 3600), 4
        ) if makespan_seconds else None,
        "cpu_runtime_median_seconds": (
            round(statistics.median(cpu_runtimes), 4) if cpu_runtimes else None
        ),
        "cpu_runtime_p95_seconds": percentile(cpu_runtimes, 0.95),
        "end_to_end_median_seconds": (
            round(statistics.median(end_to_end), 4) if end_to_end else None
        ),
        "end_to_end_p95_seconds": percentile(end_to_end, 0.95),
        "document_report": csv_path.name,
    }
    summary_path = experiment_root / "multicluster_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    """Run the report generator."""

    summary = summarize(parse_args())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
