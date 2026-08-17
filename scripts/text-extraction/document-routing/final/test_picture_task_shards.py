"""Focused tests for compact informative-picture GPU task shards."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).with_name("build_picture_task_shards.py")
SPEC = importlib.util.spec_from_file_location("picture_shards", SCRIPT_PATH)

if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load shard builder: {SCRIPT_PATH}")

SHARDS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SHARDS)


class PictureTaskShardTests(unittest.TestCase):
    """Verify compact routing and chart-only backward compatibility."""

    def test_builds_balanced_typed_shards(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder)
            output_root = root / "outputs"
            shard_folder = root / "shards"
            first = output_root / "scale_000001_first"
            second = output_root / "scale_000002_second"
            first.mkdir(parents=True)
            second.mkdir(parents=True)
            (first / "assets").mkdir()
            (first / "charts").mkdir()
            (second / "assets").mkdir()
            (second / "charts").mkdir()
            run_list = root / "run_folders.txt"
            run_list.write_text(
                f"{first}\n{second}\n",
                encoding="utf-8",
            )
            image_paths = [
                first / "assets" / "chart.png",
                first / "assets" / "photo.png",
                first / "assets" / "photo2.png",
                second / "assets" / "legacy.png",
            ]

            for image_path in image_paths:
                image_path.write_bytes(b"image")

            tasks = [
                {
                    "task_type": "chart",
                    "page_number": 1,
                    "picture_number": 1,
                    "classification": "bar_chart",
                    "classification_confidence": 0.95,
                    "image": str(image_paths[0]),
                    "output_folder": str(first / "charts" / "chart"),
                    "output_language": "en",
                    "language_detection": {"language": "en"},
                },
                {
                    "task_type": "photograph",
                    "page_number": 1,
                    "picture_number": 2,
                    "classification": "photograph",
                    "image": str(image_paths[1]),
                    "output_folder": str(first / "charts" / "photo"),
                },
                {
                    "task_type": "photograph",
                    "page_number": 1,
                    "picture_number": 3,
                    "classification": "photograph",
                    "image": str(image_paths[2]),
                    "output_folder": str(first / "charts" / "photo2"),
                },
            ]
            (first / "picture_tasks.jsonl").write_text(
                "".join(json.dumps(task) + "\n" for task in tasks),
                encoding="utf-8",
            )
            (second / "chart_tasks.jsonl").write_text(
                json.dumps({
                    "page_number": 1,
                    "picture_number": 1,
                    "classification": "line_chart",
                    "image": str(image_paths[3]),
                    "output_folder": str(second / "charts" / "legacy"),
                }) + "\n",
                encoding="utf-8",
            )

            metadata = SHARDS.build_shards(
                output_root,
                "scale",
                run_list,
                root,
                shard_folder,
                workers=3,
            )

            self.assertEqual(metadata["task_count"], 4)
            self.assertEqual(metadata["shard_count"], 3)
            self.assertEqual(sum(metadata["tasks_per_shard"]), 4)
            self.assertLessEqual(
                max(metadata["weights_per_shard"])
                - min(metadata["weights_per_shard"]),
                1,
            )
            self.assertEqual(metadata["task_type_counts"]["chart"], 2)
            self.assertEqual(metadata["task_type_counts"]["photograph"], 2)

    def test_refuses_nonempty_shard_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder)
            output_root = root / "outputs"
            output_root.mkdir()
            run_list = root / "run_folders.txt"
            run_list.write_text("", encoding="utf-8")
            shard_folder = root / "shards"
            shard_folder.mkdir()
            (shard_folder / "old.jsonl").write_text("old\n", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                SHARDS.build_shards(
                    output_root,
                    "scale",
                    run_list,
                    root,
                    shard_folder,
                    workers=2,
                )

    def test_records_bad_task_and_keeps_missing_crop_task(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder)
            output_root = root / "outputs"
            run = output_root / "scale_000001_first"
            (run / "assets").mkdir(parents=True)
            (run / "charts").mkdir()
            run_list = root / "run_folders.txt"
            run_list.write_text(f"{run}\n", encoding="utf-8")
            missing_task = {
                "task_type": "photograph",
                "page_number": 1,
                "picture_number": 1,
                "classification": "photograph",
                "image": str(run / "assets" / "missing.png"),
                "output_folder": str(run / "charts" / "photo"),
            }
            (run / "picture_tasks.jsonl").write_text(
                "not json\n" + json.dumps(missing_task) + "\n",
                encoding="utf-8",
            )
            shard_folder = root / "shards"

            metadata = SHARDS.build_shards(
                output_root, "scale", run_list, root, shard_folder, workers=2
            )

            self.assertEqual(metadata["task_count"], 1)
            self.assertEqual(metadata["failed_task_count"], 1)
            self.assertTrue((shard_folder / "task_failures.jsonl").is_file())

    def test_scale_scripts_preserve_partial_cpu_successes(self) -> None:
        repository_root = SCRIPT_PATH.parents[4]
        submit_script = (
            repository_root
            / "slurm"
            / "scale-experiment"
            / "submit_scale_experiment.sh"
        ).read_text(encoding="utf-8")
        coordinator_script = (
            repository_root
            / "slurm"
            / "scale-experiment"
            / "run_scale_coordinator.sh"
        ).read_text(encoding="utf-8")
        cpu_script = (
            repository_root
            / "slurm"
            / "scale-experiment"
            / "run_scale_cpu_array.sh"
        ).read_text(encoding="utf-8")
        final_cpu_script = (
            repository_root / "slurm" / "final" / "run_final_cpu.sh"
        ).read_text(encoding="utf-8")

        self.assertIn("afterany:", submit_script)
        self.assertIn("cpu-status", cpu_script)
        self.assertIn("successful_run_folders.txt", coordinator_script)
        self.assertIn("cpu_failures.tsv", coordinator_script)
        self.assertIn('mkdir -m 700 -p "$OUTPUT_FOLDER"', final_cpu_script)

    def test_exact_aggregate_limit_reports_unprocessed_runs(self) -> None:
        original_limit = SHARDS.MAX_TASKS
        SHARDS.MAX_TASKS = 1

        try:
            with tempfile.TemporaryDirectory() as temporary_folder:
                root = Path(temporary_folder)
                output_root = root / "outputs"
                runs = [
                    output_root / "scale_000001_first",
                    output_root / "scale_000002_second",
                ]

                for index, run in enumerate(runs, start=1):
                    (run / "assets").mkdir(parents=True)
                    (run / "charts").mkdir()
                    task = {
                        "task_type": "chart",
                        "page_number": 1,
                        "picture_number": 1,
                        "classification": "bar_chart",
                        "image": str(run / "assets" / f"chart_{index}.png"),
                        "output_folder": str(run / "charts" / "chart"),
                    }
                    (run / "picture_tasks.jsonl").write_text(
                        json.dumps(task) + "\n", encoding="utf-8"
                    )

                exact_tasks, exact_failures, _ = SHARDS.read_tasks(runs[0])
                self.assertEqual(len(exact_tasks), 1)
                self.assertEqual(exact_failures, [])

                run_list = root / "run_folders.txt"
                run_list.write_text(
                    "".join(f"{run}\n" for run in runs), encoding="utf-8"
                )
                metadata = SHARDS.build_shards(
                    output_root,
                    "scale",
                    run_list,
                    root,
                    root / "shards",
                    workers=1,
                )

                self.assertEqual(metadata["run_folders_listed"], 2)
                self.assertEqual(metadata["run_folders_scanned"], 1)
                self.assertEqual(metadata["task_count"], 1)
                self.assertEqual(metadata["failed_task_count"], 1)
        finally:
            SHARDS.MAX_TASKS = original_limit


if __name__ == "__main__":
    unittest.main()
