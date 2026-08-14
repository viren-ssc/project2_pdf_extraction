"""Build compact Granite task shards from completed CPU extraction runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    """Parse shard-builder arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Collect nonempty informative-picture tasks and distribute them "
            "across persistent GPU workers."
        )
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--shard-folder", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    return parser.parse_args()


def read_tasks(run_folder: Path) -> list[dict[str, Any]]:
    """Read typed tasks, with chart-only compatibility for older runs."""

    tasks_path = run_folder / "picture_tasks.jsonl"

    if not tasks_path.is_file():
        tasks_path = run_folder / "chart_tasks.jsonl"

    if not tasks_path.is_file():
        return []

    tasks: list[dict[str, Any]] = []

    for line_number, line in enumerate(
        tasks_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        task = json.loads(line)

        if not isinstance(task, dict):
            raise ValueError(f"Invalid task at {tasks_path}:{line_number}")

        task.setdefault("task_type", "chart")
        task["source_run_folder"] = str(run_folder.resolve())
        tasks.append(task)

    return tasks


def build_shards(
    output_root: Path,
    run_prefix: str,
    shard_folder: Path,
    workers: int,
) -> dict[str, Any]:
    """Collect tasks and write balanced round-robin JSONL shards."""

    if workers < 1:
        raise ValueError("workers must be at least 1")

    output_root = output_root.expanduser().resolve()
    shard_folder = shard_folder.expanduser().resolve()

    if shard_folder.exists() and any(shard_folder.iterdir()):
        raise FileExistsError(
            f"Shard folder must be empty for a new run: {shard_folder}"
        )

    tasks: list[dict[str, Any]] = []
    run_folders = sorted(
        folder
        for folder in output_root.glob(f"{run_prefix}_*")
        if folder.is_dir()
    )

    for run_folder in run_folders:
        tasks.extend(read_tasks(run_folder))

    shard_count = min(workers, len(tasks))
    shards: list[list[dict[str, Any]]] = [
        [] for _ in range(shard_count)
    ]

    for index, task in enumerate(tasks):
        shards[index % shard_count].append(task)

    shard_folder.mkdir(parents=True, exist_ok=True)

    for index, shard in enumerate(shards):
        path = shard_folder / f"picture_tasks_{index:03d}.jsonl"
        path.write_text(
            "".join(
                json.dumps(task, ensure_ascii=False) + "\n"
                for task in shard
            ),
            encoding="utf-8",
        )

    task_type_counts: dict[str, int] = {}

    for task in tasks:
        task_type = str(task.get("task_type") or "chart")
        task_type_counts[task_type] = task_type_counts.get(task_type, 0) + 1

    metadata = {
        "output_root": str(output_root),
        "run_prefix": run_prefix,
        "run_folders_scanned": len(run_folders),
        "task_count": len(tasks),
        "task_type_counts": task_type_counts,
        "requested_workers": workers,
        "shard_count": shard_count,
        "tasks_per_shard": [len(shard) for shard in shards],
    }
    (shard_folder / "shard_manifest.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    """Build task shards and print their manifest."""

    args = parse_args()
    metadata = build_shards(
        args.output_root,
        args.run_prefix,
        args.shard_folder,
        args.workers,
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
