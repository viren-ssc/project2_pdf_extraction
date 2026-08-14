"""Build compact Granite task shards from completed CPU extraction runs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


MAX_TASK_FILE_BYTES = 100_000_000
MAX_TASKS = 100_000
MAX_AGGREGATE_TASK_BYTES = 500_000_000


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
    parser.add_argument("--run-folder-list", type=Path, required=True)
    parser.add_argument("--shard-folder", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    return parser.parse_args()


def read_tasks(
    run_folder: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Read typed tasks, with chart-only compatibility for older runs."""

    tasks_path = run_folder / "picture_tasks.jsonl"

    if not tasks_path.is_file():
        tasks_path = run_folder / "chart_tasks.jsonl"

    if not tasks_path.is_file():
        return [], [], 0

    task_file_bytes = tasks_path.stat().st_size

    if task_file_bytes > MAX_TASK_FILE_BYTES:
        return [], [{
            "run_folder": str(run_folder),
            "error": f"Task file exceeds byte limit: {tasks_path}",
        }], task_file_bytes

    tasks: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    task_lines = tasks_path.read_text(encoding="utf-8").splitlines()

    for line_number, line in enumerate(task_lines, start=1):
        if not line.strip():
            continue

        try:
            task = json.loads(line)

            if not isinstance(task, dict):
                raise ValueError("Task must be a JSON object")

            task.setdefault("task_type", "chart")
            task.setdefault("source_run_folder", str(run_folder.resolve()))
            required = {
                "task_type",
                "source_run_folder",
                "page_number",
                "picture_number",
                "classification",
                "image",
                "output_folder",
            }
            optional = {
                "classification_confidence",
                "output_language",
                "language_detection",
            }

            if set(task) - required - optional or required - set(task):
                raise ValueError("Task fields do not match the schema")

            if type(task["page_number"]) is not int or task["page_number"] < 1:
                raise ValueError("page_number must be a positive integer")

            if type(task["picture_number"]) is not int or task["picture_number"] < 1:
                raise ValueError("picture_number must be a positive integer")

            if not isinstance(task["classification"], str):
                raise ValueError("classification must be text")

            for field in (
                "task_type",
                "source_run_folder",
                "image",
                "output_folder",
            ):
                if not isinstance(task[field], str) or not task[field]:
                    raise ValueError(f"{field} must be nonempty text")

            confidence = task.get("classification_confidence")

            if confidence is not None and (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
            ):
                raise ValueError("classification_confidence must be numeric")

            output_language = task.get("output_language")

            if output_language is not None and output_language not in {"en", "fr"}:
                raise ValueError("output_language must be en or fr")

            language_detection = task.get("language_detection")

            if language_detection is not None and not isinstance(
                language_detection, dict
            ):
                raise ValueError("language_detection must be an object")

            resolved_run = run_folder.resolve()
            declared_run = Path(str(task["source_run_folder"])).expanduser().resolve()

            if declared_run != resolved_run:
                raise ValueError("source_run_folder does not match its manifest")

            image = Path(str(task["image"])).expanduser().resolve(strict=False)
            output = Path(str(task["output_folder"])).expanduser().resolve()
            image.relative_to((resolved_run / "assets").resolve())
            output.relative_to((resolved_run / "charts").resolve())

            task_type = str(task["task_type"]).lower()

            if task_type not in {"chart", "photograph"}:
                raise ValueError("Unsupported task type")

            if image.suffix.lower() != ".png":
                raise ValueError("Picture crop must be PNG")

            task["task_type"] = task_type
            task["source_run_folder"] = str(resolved_run)
            task["image"] = str(image)
            task["output_folder"] = str(output)
            tasks.append(task)
        except Exception as error:
            failures.append({
                "run_folder": str(run_folder),
                "task_file": str(tasks_path),
                "line_number": line_number,
                "error_type": type(error).__name__,
                "error": str(error),
            })

        if len(tasks) + len(failures) >= MAX_TASKS:
            if any(item.strip() for item in task_lines[line_number:]):
                failures.append({
                    "run_folder": str(run_folder),
                    "error": f"Task count limit reached: {MAX_TASKS}",
                })
            break

    return tasks, failures, task_file_bytes


def build_shards(
    output_root: Path,
    run_prefix: str,
    run_folder_list: Path,
    shard_folder: Path,
    workers: int,
) -> dict[str, Any]:
    """Collect tasks and write weighted, balanced JSONL shards."""

    if workers < 1:
        raise ValueError("workers must be at least 1")

    output_root = output_root.expanduser().resolve()
    shard_folder = shard_folder.expanduser().resolve()

    if shard_folder.exists() and any(shard_folder.iterdir()):
        raise FileExistsError(
            f"Shard folder must be empty for a new run: {shard_folder}"
        )

    run_folder_list = run_folder_list.expanduser().resolve(strict=True)
    tasks: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    aggregate_task_bytes = 0
    processed_run_folders = 0
    run_folders: list[Path] = []

    for line in run_folder_list.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        folder = Path(line.strip()).expanduser().resolve(strict=True)

        try:
            folder.relative_to(output_root)
        except ValueError as error:
            raise ValueError(f"Run folder escapes output root: {folder}") from error

        if not folder.is_dir() or not folder.name.startswith(f"{run_prefix}_"):
            raise ValueError(f"Invalid run folder: {folder}")

        run_folders.append(folder)

    for run_index, run_folder in enumerate(run_folders):
        run_tasks, run_failures, task_file_bytes = read_tasks(run_folder)
        processed_run_folders += 1
        aggregate_task_bytes += task_file_bytes

        if aggregate_task_bytes > MAX_AGGREGATE_TASK_BYTES:
            failures.append({
                "run_folder": str(run_folder),
                "error": "Aggregate task-file byte limit exceeded",
            })
            break

        remaining_capacity = MAX_TASKS - len(tasks)

        if len(run_tasks) > remaining_capacity:
            failures.append({
                "run_folder": str(run_folder),
                "error": "Aggregate Granite task count limit exceeded",
            })
            run_tasks = run_tasks[:remaining_capacity]

        tasks.extend(run_tasks)
        failures.extend(run_failures)

        if len(tasks) >= MAX_TASKS:
            remaining_folders = len(run_folders) - run_index - 1

            if remaining_folders:
                failures.append({
                    "error": (
                        "Aggregate Granite task count limit omitted "
                        f"{remaining_folders} later run folders"
                    ),
                })
            break

    output_targets = [str(task["output_folder"]) for task in tasks]

    output_counts = Counter(output_targets)
    duplicate_targets = {
        target for target, count in output_counts.items() if count > 1
    }

    if duplicate_targets:
        failures.extend({
            "output_folder": target,
            "error": "Duplicate picture-task output folder",
        } for target in sorted(duplicate_targets))
        tasks = [
            task for task in tasks
            if task["output_folder"] not in duplicate_targets
        ]

    shard_count = min(workers, len(tasks))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(shard_count)]
    shard_weights = [0 for _ in range(shard_count)]
    weighted_tasks = sorted(
        enumerate(tasks),
        key=lambda item: (
            -(2 if item[1]["task_type"] == "chart" else 1),
            item[0],
        ),
    )

    for _, task in weighted_tasks:
        shard_index = min(
            range(shard_count),
            key=lambda index: (shard_weights[index], index),
        )
        weight = 2 if task["task_type"] == "chart" else 1
        shards[shard_index].append(task)
        shard_weights[shard_index] += weight

    shard_folder.mkdir(parents=True, exist_ok=True)
    (shard_folder / "task_failures.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in failures),
        encoding="utf-8",
    )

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
        "run_folders_listed": len(run_folders),
        "run_folders_scanned": processed_run_folders,
        "task_count": len(tasks),
        "failed_task_count": len(failures),
        "aggregate_task_file_bytes": aggregate_task_bytes,
        "task_type_counts": task_type_counts,
        "requested_workers": workers,
        "shard_count": shard_count,
        "tasks_per_shard": [len(shard) for shard in shards],
        "weights_per_shard": shard_weights,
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
        args.run_folder_list,
        args.shard_folder,
        args.workers,
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
