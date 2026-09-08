"""Tests for selective, explainable Chandra OCR routing."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_FOLDER = Path(__file__).resolve().parent
if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

import ocr_routing as ROUTING  # noqa: E402
import pipeline as PIPELINE  # noqa: E402


class OcrRoutingTests(unittest.TestCase):
    def test_clean_digital_page_does_not_route(self) -> None:
        text = "This is a clean Government of Canada report with useful text."
        features = ROUTING.compute_quality_features(text, text)
        decision = ROUTING.route_page(
            features, mode="enabled", is_scan_candidate=False
        )
        self.assertFalse(decision["selected"])
        self.assertFalse(decision["submit"])

    def test_blank_and_photograph_only_pages_are_excluded(self) -> None:
        features = ROUTING.compute_quality_features("")
        for exclusion in ("is_blank", "is_photograph_only"):
            decision = ROUTING.route_page(
                features,
                mode="enabled",
                is_scan_candidate=True,
                **{exclusion: True},
            )
            self.assertFalse(decision["selected"])

    def test_flattened_form_routes_but_interactive_values_remain_authoritative(self) -> None:
        features = ROUTING.compute_quality_features("Name: ____")
        decision = ROUTING.route_page(
            features,
            mode="enabled",
            is_scan_candidate=True,
            is_flattened_form=True,
            has_interactive_widgets=True,
        )
        self.assertTrue(decision["submit"])
        self.assertTrue(decision["interactive_widgets_authoritative"])

    def test_shadow_records_selection_without_submission(self) -> None:
        features = ROUTING.compute_quality_features("")
        decision = ROUTING.route_page(
            features,
            mode="shadow",
            is_scan_candidate=True,
            extraction_failed=True,
        )
        self.assertTrue(decision["selected"])
        self.assertFalse(decision["submit"])
        self.assertEqual(decision["decision"], "shadow_route")

    def test_off_mode_disables_selection(self) -> None:
        decision = ROUTING.route_page(
            ROUTING.compute_quality_features(""),
            mode="off",
            is_scan_candidate=True,
            extraction_failed=True,
        )
        self.assertFalse(decision["selected"])
        self.assertEqual(decision["decision"], "do_not_route")

    def test_low_yield_and_corruption_route(self) -> None:
        features = ROUTING.compute_quality_features("A\ufffd @@@")
        decision = ROUTING.route_page(
            features, mode="enabled", is_scan_candidate=True
        )
        self.assertTrue(decision["submit"])

    def test_routing_decision_preserves_scan_candidate_input(self) -> None:
        decision = ROUTING.route_page(
            ROUTING.compute_quality_features("short"),
            mode="shadow",
            is_scan_candidate=True,
        )
        self.assertTrue(decision["is_scan_candidate"])
        self.assertEqual(decision["schema_version"], "chandra-routing-1.1")

    def test_clipped_coverage_is_page_local(self) -> None:
        first_page_boxes = [
            {"left": -10, "top": 10, "right": 60, "bottom": 60}
        ]
        second_page_boxes = [
            {"left": 0, "top": 0, "right": 100, "bottom": 100}
        ]

        first = PIPELINE.clipped_box_coverage(first_page_boxes, 100, 100)
        second = PIPELINE.clipped_box_coverage(second_page_boxes, 100, 100)

        self.assertEqual(first, 0.3)
        self.assertEqual(second, 1.0)
        self.assertNotEqual(first, second)

    def test_coverage_accepts_bottom_left_docling_coordinates(self) -> None:
        coverage = PIPELINE.clipped_box_coverage(
            [{"left": 10, "top": 90, "right": 60, "bottom": 40}],
            100,
            100,
        )
        self.assertEqual(coverage, 0.25)

    def test_task_validation_rejects_path_escape(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            run = root / "run"
            run.mkdir()
            (run / "source.pdf").write_bytes(b"pdf")
            image = run / "page.png"
            image.write_bytes(b"png")
            task = {
                "schema_version": ROUTING.CHANDRA_TASK_SCHEMA_VERSION,
                "task_type": "chandra_ocr",
                "source_run_folder": str(run),
                "source_pdf": str(run / "source.pdf"),
                "page_number": 1,
                "image": str(image),
                "output_folder": str(root / "escaped"),
                "prompt_name": "ocr_layout",
                "prompt_version": "chandra-packaged-ocr-layout-1",
                "dpi": 200,
                "max_tokens": 12_384,
                "temperature": 0,
                "top_p": 0.1,
                "priority": "quality_fallback",
            }
            with self.assertRaisesRegex(ValueError, "escapes source run"):
                ROUTING.validate_chandra_task(task, {run})

    def test_granite_prompts_preserve_tags_and_token_limits(self) -> None:
        csv_prompt, summary_prompt = PIPELINE.chart_prompts("en")
        photograph = PIPELINE.photograph_prompt("fr")
        self.assertEqual(csv_prompt["user"], "Extract the visible chart data as CSV.")
        self.assertEqual(csv_prompt["max_tokens"], 4096)
        self.assertEqual(summary_prompt["max_tokens"], 300)
        self.assertEqual(photograph["max_tokens"], 300)
        self.assertEqual(csv_prompt["prompt_version"], "chandra-chart-csv-1")
        self.assertIn("Never guess identity", photograph["system"])

    def test_page_replacement_preserves_unaffected_structure(self) -> None:
        original = (
            "<!-- page-boundary:start:1 -->\n"
            "# Heading\n| A | B |\n<!-- image -->\nName: ____\n"
            "<!-- page-boundary:end:1 -->\n"
            "<!-- page-boundary:start:2 -->\nOld OCR\n"
            "<!-- page-boundary:end:2 -->\n"
        )
        rendered, replaced = PIPELINE.replace_page_boundary_markdown(
            original, 2, "Corrected handwriting"
        )
        self.assertTrue(replaced)
        self.assertIn("# Heading", rendered)
        self.assertIn("| A | B |", rendered)
        self.assertIn("<!-- image -->", rendered)
        self.assertIn("Name: ____", rendered)
        self.assertNotIn("Old OCR", rendered)

    def test_selected_page_with_authoritative_structure_is_guarded(self) -> None:
        reasons = PIPELINE.page_requires_docling_preservation({
            "tables": [{"csv_file": "table.csv"}],
            "pictures": [{"granite_task_type": "chart"}],
            "widgets": [{"field_name": "Name"}],
            "form_candidate": True,
        })
        self.assertEqual(
            reasons,
            [
                "docling_tables",
                "granite_picture_placeholders",
                "authoritative_pdf_widgets",
                "docling_form_structure",
            ],
        )

    def test_enabled_submission_waits_for_chandra_job(self) -> None:
        repository_root = SCRIPT_FOLDER.parents[3]
        submit_script = (
            repository_root / "slurm" / "final" / "submit_final_pipeline.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("CHANDRA_MODEL_ENDPOINT", submit_script)
        self.assertIn('FINAL_DEPENDENCY="afterok:$GPU_JOB:$CHANDRA_JOB"', submit_script)
        self.assertIn("run_model_queue_worker.sh", submit_script)

    def test_model_workers_bypass_http_proxies(self) -> None:
        repository_root = SCRIPT_FOLDER.parents[3]
        worker_script = (
            repository_root / "slurm" / "final" / "run_model_queue_worker.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("MODEL_HOST", worker_script)
        self.assertIn("unset HTTP_PROXY HTTPS_PROXY ALL_PROXY", worker_script)

    def test_cpu_resource_overrides_are_scoped_to_cpu_arrays(self) -> None:
        repository_root = SCRIPT_FOLDER.parents[3]
        submit_script = (
            repository_root
            / "slurm"
            / "scale-experiment"
            / "submit_multicluster_experiment.sh"
        ).read_text(encoding="utf-8")
        self.assertIn('CPU_CPUS_PER_TASK="${CPU_CPUS_PER_TASK:-1}"', submit_script)
        self.assertIn('CPU_MEMORY="${CPU_MEMORY:-7G}"', submit_script)
        self.assertIn('CPU_WALLTIME="${CPU_WALLTIME:-01:00:00}"', submit_script)
        self.assertIn('--time="$CPU_WALLTIME"', submit_script)
        self.assertIn(
            "CPU_MEMORY must equal the first CPU_MEMORY_TIERS value",
            submit_script,
        )
        self.assertIn(
            "Every CPU_MEMORY_TIERS value must use whole gigabytes",
            submit_script,
        )
        self.assertNotIn("[KMGT]$", submit_script)
        self.assertEqual(submit_script.count('--cpus-per-task="$CPU_CPUS_PER_TASK"'), 1)
        self.assertEqual(submit_script.count('--mem="$CPU_MEMORY"'), 1)

    def test_scale_storage_defaults_group_document_outputs(self) -> None:
        """Scale runs use GPFS defaults and one output folder per experiment."""

        repository_root = SCRIPT_FOLDER.parents[3]
        submit_script = (
            repository_root
            / "slurm"
            / "scale-experiment"
            / "submit_multicluster_experiment.sh"
        ).read_text(encoding="utf-8")
        cpu_script = (
            repository_root / "slurm" / "final" / "run_final_cpu.sh"
        ).read_text(encoding="utf-8")
        gpu_script = (
            repository_root / "slurm" / "final" / "run_final_gpu.sh"
        ).read_text(encoding="utf-8")
        finalize_script = (
            repository_root / "slurm" / "final" / "run_final_finalize.sh"
        ).read_text(encoding="utf-8")
        single_submitter = (
            repository_root / "slurm" / "final" / "submit_final_pipeline.sh"
        ).read_text(encoding="utf-8")
        legacy_submitter = (
            repository_root
            / "slurm"
            / "scale-experiment"
            / "submit_scale_experiment.sh"
        ).read_text(encoding="utf-8")
        pilot_submitters = [
            (repository_root / "slurm" / "warc-pilot" / filename).read_text(
                encoding="utf-8"
            )
            for filename in (
                "submit_warc_pilot_arrays.sh",
                "submit_warc_pilot_arrays_validated.sh",
            )
        ]

        self.assertIn(
            "project2-warc-pdfs-20k/pdfs", submit_script
        )
        self.assertIn(
            "project2-final-outputs", submit_script
        )
        self.assertIn(
            'RUN_OUTPUT_ROOT="$(realpath -m -- "$PROJECT2_OUTPUT_ROOT/$RUN_GROUP")"',
            submit_script,
        )
        self.assertIn('run_folder="$RUN_OUTPUT_ROOT/$run_name"', submit_script)
        for stage_script in (cpu_script, gpu_script, finalize_script):
            self.assertIn("PROJECT2_OUTPUT_ROOT", stage_script)
            self.assertIn('${RUN_GROUP:+$RUN_GROUP/}$RUN_NAME', stage_script)
        self.assertIn("PROJECT2_STORAGE_ROOT", single_submitter)
        self.assertGreaterEqual(single_submitter.count("RUN_GROUP="), 3)
        self.assertIn(
            "RUN_GROUP must contain only letters, numbers, underscores, and hyphens.",
            legacy_submitter,
        )
        self.assertIn(
            "RUN_GROUP must resolve to a direct child of PROJECT2_OUTPUT_ROOT.",
            legacy_submitter,
        )
        self.assertIn(
            "Experiment state and document outputs must use disjoint directory trees.",
            legacy_submitter,
        )
        self.assertIn(
            '"$RUN_OUTPUT_ROOT" == "$EXPERIMENT_ROOT/"*', legacy_submitter
        )
        self.assertIn(
            '"$EXPERIMENT_ROOT" == "$RUN_OUTPUT_ROOT/"*', legacy_submitter
        )
        self.assertIn(
            "Experiment state and document outputs must use disjoint directory trees.",
            submit_script,
        )
        self.assertIn('rmdir -- "$EXPERIMENT_ROOT"', legacy_submitter)
        for pilot_submitter in pilot_submitters:
            self.assertIn("PROJECT2_STORAGE_ROOT", pilot_submitter)
            self.assertIn("PROJECT2_OUTPUT_ROOT", pilot_submitter)
            self.assertIn("RUN_GROUP=", pilot_submitter)
        self.assertIn("resource_configuration.json", submit_script)
        self.assertIn(
            'chmod 0400 "$EXPERIMENT_ROOT/resource_configuration.json"',
            submit_script,
        )


if __name__ == "__main__":
    unittest.main()
