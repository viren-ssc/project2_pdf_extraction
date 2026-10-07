"""Standard-library tests for pipeline file safety and picture task handling."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path


PIPELINE_PATH = Path(__file__).with_name("pipeline.py")
SPEC = importlib.util.spec_from_file_location("final_pipeline", PIPELINE_PATH)

if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load pipeline module: {PIPELINE_PATH}")

PIPELINE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PIPELINE)


class PipelineIoTests(unittest.TestCase):
    def test_secure_text_write_replaces_regular_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            target = Path(temporary_folder) / "result.txt"
            PIPELINE.write_text_secure(target, "first")
            PIPELINE.write_text_secure(target, "second")

            self.assertEqual(target.read_text(encoding="utf-8"), "second")
            if os.name != "nt":
                self.assertEqual(target.stat().st_mode & 0o777, 0o600)

    def test_atomic_picture_write_preserves_png_format(self) -> None:
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is not installed")

        with tempfile.TemporaryDirectory() as temporary_folder:
            target = Path(temporary_folder) / "picture.png"
            image = Image.new("RGB", (2, 2), "white")
            PIPELINE.replace_output_file(target, image.save)

            with Image.open(target) as saved:
                self.assertEqual(saved.format, "PNG")

    @unittest.skipIf(os.name == "nt", "Reliable symlink tests require POSIX")
    def test_validate_output_tree_rejects_symlinked_entry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder) / "run"
            root.mkdir()
            outside = Path(temporary_folder) / "outside.txt"
            outside.write_text("outside", encoding="utf-8")
            (root / "result.txt").symlink_to(outside)

            with self.assertRaises(ValueError):
                PIPELINE.validate_output_tree(root, Path(temporary_folder))

    @unittest.skipIf(os.name == "nt", "Path aliases require POSIX symlinks")
    def test_validate_output_tree_accepts_trusted_root_alias(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            physical_root = Path(temporary_folder) / "physical"
            physical_root.mkdir()
            alias_parent = Path(temporary_folder) / "alias-parent"
            alias_parent.symlink_to(physical_root.parent, target_is_directory=True)
            alias_root = alias_parent / "physical"
            run = physical_root / "run"
            run.mkdir()

            self.assertEqual(
                PIPELINE.validate_output_tree(run, alias_root),
                run.resolve(),
            )

    def test_picture_classification_routes_photos_and_excludes_logos(self) -> None:
        class Picture:
            def __init__(self, class_name: str) -> None:
                self.annotations = [{
                    "predicted_classes": [{
                        "class_name": class_name,
                        "confidence": 0.99,
                    }],
                }]

        photograph = PIPELINE.picture_classification(Picture("photograph"))
        map_picture = PIPELINE.picture_classification(Picture("map"))
        geographical_map = PIPELINE.picture_classification(
            Picture("geographical_map")
        )
        topographical_map = PIPELINE.picture_classification(
            Picture("topographical_map")
        )
        logo = PIPELINE.picture_classification(Picture("logo"))
        chart = PIPELINE.picture_classification(Picture("bar_chart"))
        flow_chart = PIPELINE.picture_classification(Picture("flow_chart"))

        self.assertEqual(photograph["granite_task_type"], "photograph")
        self.assertTrue(photograph["is_photograph"])
        self.assertEqual(map_picture["granite_task_type"], "map")
        self.assertTrue(map_picture["is_map"])
        self.assertEqual(geographical_map["granite_task_type"], "map")
        self.assertTrue(geographical_map["is_map"])
        self.assertEqual(topographical_map["granite_task_type"], "map")
        self.assertTrue(topographical_map["is_map"])
        self.assertTrue(logo["is_excluded"])
        self.assertIsNone(logo["granite_task_type"])
        self.assertEqual(chart["granite_task_type"], "chart")
        self.assertEqual(flow_chart["granite_task_type"], "chart")

    def test_manifest_map_rejects_legacy_photograph_result(self) -> None:
        metadata = {
            "schema_version": "picture-result-2.0",
            "status": "success",
            "task_type": "photograph",
            "output_language": "en",
            "prompt_versions": ["granite-photograph-2"],
        }

        self.assertFalse(PIPELINE.granite_result_is_compatible(metadata, "map"))

    def test_granite_task_rejects_cross_run_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder)
            run = root / "run"
            (run / "assets").mkdir(parents=True)
            (run / "charts").mkdir()
            outside_image = root / "outside.png"
            outside_image.write_bytes(b"image")
            task = {
                "schema_version": PIPELINE.PICTURE_TASK_SCHEMA_VERSION,
                "task_type": "photograph",
                "source_run_folder": str(run),
                "page_number": 1,
                "picture_number": 1,
                "classification": "photograph",
                "image": str(outside_image),
                "output_folder": str(run / "charts" / "photo"),
                "expected_output_language": "unknown",
                "language_detection": {"language": "unknown"},
            }

            with self.assertRaises(ValueError):
                PIPELINE.validate_granite_task(task)

    def test_task_failure_does_not_stop_later_picture(self) -> None:
        tasks = [{"picture_number": 1}, {"picture_number": 2}]

        def process(task: dict[str, int]) -> str:
            if task["picture_number"] == 1:
                raise ValueError("corrupt picture")

            return "success"

        results = list(PIPELINE.isolated_task_results(tasks, process))

        self.assertIsInstance(results[0][2], ValueError)
        self.assertEqual(results[1][1], "success")
        self.assertIsNone(results[1][2])

    def test_missing_picture_is_validated_then_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            run = Path(temporary_folder) / "run"
            (run / "assets").mkdir(parents=True)
            (run / "charts").mkdir()
            missing = run / "assets" / "missing.png"
            task = {
                "schema_version": PIPELINE.PICTURE_TASK_SCHEMA_VERSION,
                "task_type": "photograph",
                "source_run_folder": str(run),
                "page_number": 1,
                "picture_number": 1,
                "classification": "photograph",
                "image": str(missing),
                "output_folder": str(run / "charts" / "photo"),
                "expected_output_language": "unknown",
                "language_detection": {"language": "unknown"},
            }
            validated = PIPELINE.validate_granite_task(task, {run.resolve()})
            results = list(
                PIPELINE.isolated_task_results(
                    [validated],
                    lambda item: PIPELINE.require_files(Path(item["image"])),
                )
            )

            self.assertIsInstance(results[0][2], FileNotFoundError)

    def test_generated_picture_task_matches_gpu_schema(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            run = Path(temporary_folder) / "run"
            (run / "assets").mkdir(parents=True)
            (run / "charts").mkdir()
            image = run / "assets" / "picture.png"
            image.write_bytes(b"image")
            generated_task = {
                "schema_version": PIPELINE.PICTURE_TASK_SCHEMA_VERSION,
                "task_type": "photograph",
                "source_run_folder": str(run),
                "page_number": 2,
                "picture_number": 1,
                "classification": "photograph",
                "classification_confidence": 0.91,
                "image": str(image),
                "output_folder": str(run / "charts" / "photo"),
                "expected_output_language": "fr",
                "language_detection": {
                    "language": "fr",
                    "source": "page_text",
                },
            }

            validated = PIPELINE.validate_granite_task(
                generated_task, {run.resolve()}
            )

            self.assertEqual(validated["expected_output_language"], "fr")
            self.assertIsInstance(validated["language_detection"], dict)

    def test_legacy_chart_task_receives_safe_defaults(self) -> None:
        run = Path("run").resolve()
        legacy = {"page_number": 1}

        normalized = PIPELINE.normalize_legacy_granite_task(legacy, run)

        self.assertEqual(normalized["task_type"], "chart")
        self.assertEqual(normalized["source_run_folder"], str(run))
        self.assertEqual(normalized["expected_output_language"], "unknown")

    def test_unavailable_informative_crop_is_a_failure(self) -> None:
        picture = {
            "image_file": None,
            "image_error": "picture_crop_unavailable",
            "classification": {"granite_task_type": "photograph"},
        }

        self.assertTrue(PIPELINE.informative_picture_crop_failed(picture))

    def test_suppressed_informative_crop_is_not_a_failure(self) -> None:
        picture = {
            "image_file": "assets/page_017_picture_08.png",
            "classification": {"granite_task_type": "chart"},
            "granite_candidate": True,
            "granite_eligible": False,
            "granite_suppression_reasons": [
                "GRANITE_SUPPRESSED_CHANDRA_PAGE"
            ],
        }

        self.assertFalse(PIPELINE.informative_picture_crop_failed(picture))


if __name__ == "__main__":
    unittest.main()
