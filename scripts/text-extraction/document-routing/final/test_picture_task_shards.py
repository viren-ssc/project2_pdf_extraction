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
            tasks = [
                {"task_type": "chart", "image": "chart.png"},
                {"task_type": "photograph", "image": "photo.png"},
                {"task_type": "photograph", "image": "photo2.png"},
            ]
            (first / "picture_tasks.jsonl").write_text(
                "".join(json.dumps(task) + "\n" for task in tasks),
                encoding="utf-8",
            )
            (second / "chart_tasks.jsonl").write_text(
                json.dumps({"image": "legacy.png"}) + "\n",
                encoding="utf-8",
            )

            metadata = SHARDS.build_shards(
                output_root,
                "scale",
                shard_folder,
                workers=3,
            )

            self.assertEqual(metadata["task_count"], 4)
            self.assertEqual(metadata["shard_count"], 3)
            self.assertEqual(metadata["tasks_per_shard"], [2, 1, 1])
            self.assertEqual(metadata["task_type_counts"]["chart"], 2)
            self.assertEqual(metadata["task_type_counts"]["photograph"], 2)

    def test_refuses_nonempty_shard_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder)
            output_root = root / "outputs"
            output_root.mkdir()
            shard_folder = root / "shards"
            shard_folder.mkdir()
            (shard_folder / "old.jsonl").write_text("old\n", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                SHARDS.build_shards(
                    output_root,
                    "scale",
                    shard_folder,
                    workers=2,
                )


if __name__ == "__main__":
    unittest.main()
