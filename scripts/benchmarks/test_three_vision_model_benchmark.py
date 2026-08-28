"""Tests for Granite inference and the fair three-model comparison."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


SCRIPT_DIR = Path(__file__).parent
REPOSITORY_ROOT = SCRIPT_DIR.parent.parent
GRANITE_WORKER = (
    REPOSITORY_ROOT / "slurm" / "benchmarks" / "run_granite_vision_vllm.sh"
)
SUBMIT_SCRIPT = (
    REPOSITORY_ROOT
    / "slurm"
    / "benchmarks"
    / "submit_three_vision_model_benchmark.sh"
)
sys.path.insert(0, str(SCRIPT_DIR))


def load_script(name: str):
    """Load one benchmark module without requiring package installation."""

    path = SCRIPT_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GRANITE = load_script("granite_vision_benchmark")
COMPARE = load_script("compare_three_vision_models")


def common_record(model: str, page_id: str = "page-01") -> dict[str, object]:
    """Return one successful common-task record with identical source fields."""

    record: dict[str, object] = {
        "page_id": page_id,
        "pdf_manifest_value": "01_digital_text.pdf",
        "page_number": 1,
        "is_warmup": False,
        "render_dpi": 200,
        "input_width": 800,
        "input_height": 1600,
        "actual_input_pixels": 1_280_000,
        "input_image_sha256": "shared-image",
        "visual_pixel_budget": 1_300_000,
        "total_page_seconds": 2.0,
        "inference_seconds": 1.8,
        "output_tokens": 20,
        "output_tokens_per_second": 11.1,
        "truncated": False,
        "error": None,
    }
    if model == "qwen":
        record.update({
            "backend": "vllm",
            "raw_transcription": "Expected visible text 2026",
            "max_new_tokens": 4096,
        })
    elif model == "chandra":
        record.update({
            "backend": "chandra_vllm",
            "raw_output": "Expected visible text 2026",
            "max_output_tokens": 4096,
            "retry_count": 0,
        })
    else:
        record.update({
            "backend": "granite_vllm",
            "task_type": "faithful_transcription",
            "raw_output": "Expected visible text 2026",
            "max_output_tokens": 4096,
            "retry_count": 0,
        })
    return record


def metadata(model: str) -> dict[str, object]:
    """Return finalized metadata for one common comparison backend."""

    base: dict[str, object] = {
        "benchmark_status": "success",
        "completed": True,
        "wrapper_finalized": True,
        "wrapper_exit_code": 0,
        "manifest_sha256": "manifest-hash",
        "render_dpi": 200,
        "prompt": COMPARE.PROMPT,
        "model": {
            "model_id": COMPARE.EXPECTED_MODEL_IDS[model],
            "checkpoint_revision": (
                COMPARE.CHANDRA_MODEL_REVISION
                if model == "chandra"
                else "revision"
            ),
        },
        "server_startup_seconds": 12.5,
        "sampled_peak_gpu_memory_mib": 12345,
        "slurm_max_rss": "1G",
    }
    if model == "qwen":
        base.update({
            "backend": "vllm",
            "pixel_budgets": [1_300_000],
            "max_new_tokens": 4096,
            "generation_settings": {"openai_sdk_max_retries": 0},
        })
    elif model == "chandra":
        base.update({
            "backend": "chandra_vllm",
            "visual_pixel_budget": 1_300_000,
            "max_output_tokens": 4096,
            "max_retries": 0,
            "prompt_type": "faithful_transcription",
        })
    else:
        base.update({
            "backend": "granite_vllm",
            "visual_pixel_budget": 1_300_000,
            "max_output_tokens": 4096,
            "generation_settings": {"openai_sdk_max_retries": 0},
        })
    return base


class GraniteBenchmarkTests(unittest.TestCase):
    """Verify native task isolation and raw vLLM result capture."""

    def test_worker_uses_hardened_local_server_settings(self) -> None:
        """Granite inherits the proxy bypass and shared-cache requirements."""

        worker = GRANITE_WORKER.read_text(encoding="utf-8")

        self.assertIn("--noproxy '*'", worker)
        self.assertIn('export no_proxy="$NO_PROXY"', worker)
        self.assertIn("/gpfs/fs7/ssc/ssc_dsai/.cache/vllm/vib000", worker)
        self.assertIn("--max-num-seqs 1", worker)
        self.assertIn(
            'VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"',
            worker,
        )

    def test_ground_truth_is_not_exported_to_extraction_processes(self) -> None:
        """Only the post-extraction comparison receives the truth path."""

        worker = GRANITE_WORKER.read_text(encoding="utf-8")
        submit = SUBMIT_SCRIPT.read_text(encoding="utf-8")

        self.assertNotIn(",GROUND_TRUTH=", submit)
        self.assertIn("unset GROUND_TRUTH", submit)
        self.assertIn('COMPARISON_GROUND_TRUTH="${1:-}"', worker)
        self.assertIn("unset GROUND_TRUTH", worker)
        self.assertIn("export -n COMPARISON_GROUND_TRUTH", worker)

    def test_comparison_failure_updates_wrapper_metadata(self) -> None:
        """A failed report cannot leave Granite marked as wrapper-successful."""

        worker = GRANITE_WORKER.read_text(encoding="utf-8")

        self.assertIn('record_job_metrics "$COMPARISON_EXIT_CODE"', worker)
        self.assertIn('exit "$COMPARISON_EXIT_CODE"', worker)

    def test_native_tasks_reject_unknown_pages_and_duplicates(self) -> None:
        """Task routing cannot silently add or repeat a model request."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            path = Path(temporary_folder) / "tasks.json"
            path.write_text(
                json.dumps({"tasks": [
                    {"page_id": "missing", "task_type": "chart_csv"}
                ]}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "not in the manifest"):
                GRANITE.load_native_tasks(path, {"page-01"})

            path.write_text(
                json.dumps({"tasks": [
                    {"page_id": "page-01", "task_type": "chart_csv"},
                    {"page_id": "page-01", "task_type": "chart_csv"},
                ]}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate native task"):
                GRANITE.load_native_tasks(path, {"page-01"})

    def test_streaming_request_preserves_raw_output_and_usage(self) -> None:
        """One deterministic Granite request records server text and tokens."""

        chunks = [
            SimpleNamespace(
                choices=[SimpleNamespace(
                    delta=SimpleNamespace(content="visible "),
                    finish_reason=None,
                )],
                usage=None,
            ),
            SimpleNamespace(
                choices=[SimpleNamespace(
                    delta=SimpleNamespace(content="text"),
                    finish_reason="stop",
                )],
                usage=SimpleNamespace(completion_tokens=2, prompt_tokens=100),
            ),
        ]
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=mock.Mock(return_value=chunks))
            )
        )
        source_image = SimpleNamespace(size=(1000, 2000))
        prepared_image = SimpleNamespace(size=(640, 1280), width=640, height=1280)
        page = {
            "id": "page-01",
            "pdf_path": Path("sample.pdf"),
            "pdf_manifest_value": "sample.pdf",
            "page_number": 1,
            "category": "unlabeled_scale",
            "language": "en",
            "notes": "",
        }
        with mock.patch.object(
            GRANITE, "render_pdf_page", return_value=source_image
        ), mock.patch.object(
            GRANITE, "resize_for_budget", return_value=prepared_image
        ), mock.patch.object(
            GRANITE, "image_content_sha256", return_value="image-hash"
        ), mock.patch.object(
            GRANITE, "image_to_data_url", return_value="data:image/png;base64,x"
        ), mock.patch.object(
            GRANITE, "file_sha256", return_value="pdf-hash"
        ):
            record = GRANITE.run_page(
                client,
                {"model_id": GRANITE.MODEL_ID, "checkpoint_revision": "rev"},
                page,
                "faithful_transcription",
                "prompt",
                1_300_000,
                4096,
                200,
                False,
            )

        self.assertEqual(record["raw_output"], "visible text")
        self.assertEqual(record["output_tokens"], 2)
        self.assertEqual(record["input_tokens"], 100)
        self.assertEqual(record["termination_reason"], "stop")
        self.assertFalse(record["truncated"])


class ThreeModelComparisonTests(unittest.TestCase):
    """Verify fairness gates and post-extraction quality proxies."""

    def test_metadata_accepts_only_the_shared_configuration(self) -> None:
        """All three finalized runs pass when their common controls match."""

        values = {
            "qwen": metadata("qwen"),
            "chandra": metadata("chandra"),
            "granite": metadata("granite"),
        }

        self.assertEqual(COMPARE.validate_metadata(values), [])

        values["chandra"]["max_retries"] = 1
        self.assertIn(
            "Chandra retries are not disabled",
            COMPARE.validate_metadata(values),
        )

        values["chandra"]["max_retries"] = 0
        values["qwen"]["generation_settings"]["openai_sdk_max_retries"] = 2
        self.assertIn(
            "Qwen OpenAI SDK retries are not disabled",
            COMPARE.validate_metadata(values),
        )

        values["qwen"]["generation_settings"]["openai_sdk_max_retries"] = 0
        values["granite"]["model"]["model_id"] = "wrong/model"
        self.assertIn(
            "Granite Vision 4.1 4B model ID is not the expected model",
            COMPARE.validate_metadata(values),
        )

        values["granite"]["model"]["model_id"] = (
            COMPARE.EXPECTED_MODEL_IDS["granite"]
        )
        values["qwen"]["model"]["checkpoint_revision"] = ""
        self.assertIn(
            "Qwen3-VL-8B checkpoint revision is missing",
            COMPARE.validate_metadata(values),
        )

        values["qwen"]["model"]["checkpoint_revision"] = "revision"
        values["chandra"]["model"]["checkpoint_revision"] = "wrong"
        self.assertIn(
            "Chandra checkpoint revision is not pinned",
            COMPARE.validate_metadata(values),
        )

    def test_input_hash_difference_invalidates_comparison(self) -> None:
        """Matching labels cannot hide a different client image."""

        records = {
            "qwen": [common_record("qwen")],
            "chandra": [common_record("chandra")],
            "granite": [common_record("granite")],
        }
        records["granite"][0]["input_image_sha256"] = "different"

        errors = COMPARE.validate_records(records)

        self.assertIn(
            "page-01: input_image_sha256 differs between models", errors
        )

    def test_ground_truth_recall_is_neutral_and_post_extraction(self) -> None:
        """Formatting and accents do not change expected-content recall."""

        self.assertEqual(
            COMPARE.token_recall("Montréal 2026", "MONTREAL\n2026"), 1.0
        )
        self.assertEqual(COMPARE.numeric_recall("2025 2026", "value 2026"), 0.5)
        self.assertEqual(COMPARE.numeric_recall("1,720", "value 1720"), 1.0)

    def test_severe_repetition_requires_a_dominant_exact_line(self) -> None:
        """Ordinary duplicate headings are not treated as generation loops."""

        self.assertFalse(COMPARE.severe_line_repetition("A\nA\nB\nC"))
        self.assertTrue(
            COMPARE.severe_line_repetition("\n".join(["loop"] * 10))
        )

    def test_native_chart_metrics_are_separate_from_common_throughput(self) -> None:
        """Short chart summaries cannot inflate full-page OCR speed."""

        faithful = common_record("granite")
        native = common_record("granite", "chart-page")
        native.update({
            "pdf_manifest_value": "04_digital_chart.pdf",
            "task_type": "chart_summary",
            "raw_output": "Q4 2026 is highest at 1720 requests",
        })
        truth = {
            "04_digital_chart.pdf": {
                "chart": {
                    "title": "Requests",
                    "series": {"2026": {"Q4": 1720}},
                },
                "semantic_summary": "Q4 2026 is highest at 1,720 requests.",
            }
        }

        result = COMPARE.evaluate_granite_native_tasks(
            [faithful, native], truth
        )

        self.assertEqual(result["requests"], 1)
        self.assertEqual(result["successes"], 1)
        self.assertEqual(result["quality_scored_requests"], 1)
        self.assertEqual(result["pages"][0]["task_type"], "chart_summary")

    def test_quality_coverage_rejects_missing_truth_without_hiding_requests(self) -> None:
        """Missing truth fails validation but native throughput remains complete."""

        records = {
            "qwen": [common_record("qwen")],
            "chandra": [common_record("chandra")],
            "granite": [common_record("granite")],
        }
        native = common_record("granite", "image-page")
        native.update({
            "pdf_manifest_value": "photo.pdf",
            "task_type": "image_summary",
            "raw_output": "A photograph",
        })
        records["granite"].append(native)

        errors = COMPARE.validate_ground_truth_coverage(records, {})
        native_result = COMPARE.evaluate_granite_native_tasks(
            records["granite"], {}
        )

        self.assertIn(
            "Ground truth is missing for common page 01_digital_text.pdf",
            errors,
        )
        self.assertIn(
            "Ground truth is missing for native task page photo.pdf",
            errors,
        )
        self.assertEqual(native_result["requests"], 1)
        self.assertEqual(native_result["quality_scored_requests"], 0)
        self.assertEqual(native_result["quality_unscored_requests"], 1)

    def test_quality_coverage_rejects_ambiguous_basenames(self) -> None:
        """Two source paths cannot share one basename-keyed truth entry."""

        first = common_record("qwen", "page-01")
        second = common_record("qwen", "page-02")
        first["pdf_manifest_value"] = "folder-a/shared.pdf"
        second["pdf_manifest_value"] = "folder-b/shared.pdf"
        records = {
            "qwen": [first, second],
            "chandra": [],
            "granite": [],
        }
        truth = {"shared.pdf": {"expected_text": "Visible content"}}

        self.assertIn(
            "Ground truth basename is ambiguous for common page shared.pdf",
            COMPARE.validate_ground_truth_coverage(records, truth),
        )

    def test_controlled_corpus_has_complete_quality_truth(self) -> None:
        """Every committed controlled request has the required evaluator truth."""

        evaluation_root = REPOSITORY_ROOT / "data" / "evaluation"
        truth_path = (
            REPOSITORY_ROOT
            / "data"
            / "document_routing_sample"
            / "ground_truth"
            / "expected_content.json"
        )
        manifest = json.loads(
            (evaluation_root / "three_vision_models_controlled_pages.json").read_text(
                encoding="utf-8"
            )
        )
        native_tasks = json.loads(
            (evaluation_root / "granite_native_tasks_controlled.json").read_text(
                encoding="utf-8"
            )
        )
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        pages_by_id = {page["id"]: page for page in manifest["pages"]}
        qwen_records = []
        granite_records = []
        for page in manifest["pages"]:
            for model, destination in (
                ("qwen", qwen_records),
                ("granite", granite_records),
            ):
                record = common_record(model, page["id"])
                record["pdf_manifest_value"] = page["pdf"]
                destination.append(record)
        for task in native_tasks["tasks"]:
            page = pages_by_id[task["page_id"]]
            record = common_record("granite", task["page_id"])
            record["pdf_manifest_value"] = page["pdf"]
            record["task_type"] = task["task_type"]
            granite_records.append(record)

        errors = COMPARE.validate_ground_truth_coverage(
            {
                "qwen": qwen_records,
                "chandra": [],
                "granite": granite_records,
            },
            truth,
        )

        self.assertEqual(errors, [])

    def test_complete_comparison_writes_valid_report(self) -> None:
        """The three finalized schemas produce one post-extraction report."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder)
            directories = {
                "qwen": root / "vllm",
                "chandra": root / "chandra_vllm",
                "granite": root / "granite_vllm",
            }
            for model, directory in directories.items():
                directory.mkdir()
                (directory / "raw_results.jsonl").write_text(
                    json.dumps(common_record(model)) + "\n",
                    encoding="utf-8",
                )
                (directory / "run_metadata.json").write_text(
                    json.dumps(metadata(model)),
                    encoding="utf-8",
                )
            truth = root / "truth.json"
            truth.write_text(
                json.dumps({
                    "01_digital_text.pdf": {
                        "document_type": "normal_text",
                        "expected_text": "Expected visible text 2026",
                        "semantic_summary": "Evaluator-only summary",
                    }
                }),
                encoding="utf-8",
            )

            summary = COMPARE.compare(
                directories["qwen"],
                directories["chandra"],
                directories["granite"],
                root / "comparison",
                truth,
            )

            self.assertEqual(summary["validation_errors"], [])
            self.assertEqual(
                summary["ground_truth_quality"]["granite"]["mean_token_recall"],
                1.0,
            )
            self.assertEqual(
                summary["ground_truth_quality"]["qwen"]["selected_requests"],
                1,
            )
            self.assertEqual(
                summary["ground_truth_quality"]["qwen"][
                    "quality_unscored_requests"
                ],
                0,
            )
            self.assertEqual(
                summary["backends"]["granite"]["peak_gpu_memory_used_mib"],
                12345,
            )
            self.assertTrue((root / "comparison" / "summary.json").is_file())
            self.assertIn(
                "Comparison validation: **PASS**",
                (root / "comparison" / "report.md").read_text(encoding="utf-8"),
            )


if __name__ == "__main__":
    unittest.main()
