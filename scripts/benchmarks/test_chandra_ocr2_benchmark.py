"""Tests for the Chandra OCR 2 runner and Qwen comparison helpers."""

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
CHANDRA_WORKER_PATH = (
    SCRIPT_DIR.parent.parent / "slurm" / "benchmarks" / "run_chandra_ocr2_vllm.sh"
)
sys.path.insert(0, str(SCRIPT_DIR))


def load_script(name: str):
    """Load one sibling benchmark script without installing it as a package."""

    path = SCRIPT_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHANDRA = load_script("chandra_ocr2_benchmark")
COMPARE = load_script("compare_qwen_chandra")
THREE_MODEL_COMPARE = load_script("compare_three_vision_models")


def qwen_record(page_id: str = "page-01") -> dict[str, object]:
    """Return one measured Qwen record at the selected operating point."""

    return {
        "backend": "vllm",
        "page_id": page_id,
        "is_warmup": False,
        "visual_pixel_budget": 1_300_000,
        "pdf_manifest_value": "sample.pdf",
        "page_number": 1,
        "render_dpi": 200,
        "rendered_width": 1654,
        "rendered_height": 2339,
        "raw_transcription": "Name\nName\nValue",
        "prompt": "Qwen prompt",
        "max_new_tokens": 4096,
        "output_tokens": 10,
        "total_page_seconds": 2.0,
        "truncated": False,
        "error": None,
    }


def chandra_record(page_id: str = "page-01") -> dict[str, object]:
    """Return one measured Chandra record for the same source render."""

    return {
        "backend": "chandra_vllm",
        "page_id": page_id,
        "is_warmup": False,
        "pdf_manifest_value": "sample.pdf",
        "page_number": 1,
        "render_dpi": 200,
        "source_width": 1654,
        "source_height": 2339,
        "markdown": "Name\nValue",
        "prompt": "Chandra prompt",
        "prompt_type": "ocr_layout",
        "max_output_tokens": 12_384,
        "output_tokens": 8,
        "total_page_seconds": 1.0,
        "retry_count": 0,
        "truncated": False,
        "repetition_detected": False,
        "error": None,
    }


def qwen_metadata() -> dict[str, object]:
    """Return metadata for one finalized successful Qwen vLLM run."""

    return {
        "backend": "vllm",
        "benchmark_status": "success",
        "completed": True,
        "wrapper_finalized": True,
        "wrapper_exit_code": 0,
        "model": {
            "model_id": COMPARE.QWEN_MODEL_ID,
            "checkpoint_revision": "qwen-revision",
        },
        "manifest_sha256": "manifest-hash",
        "render_dpi": 200,
        "pixel_budgets": [1_300_000, 2_600_000],
        "max_new_tokens": 4096,
        "selected_pages": 1,
        "prompt": "Qwen prompt",
    }


def chandra_metadata() -> dict[str, object]:
    """Return metadata for one finalized successful Chandra run."""

    return {
        "backend": "chandra_vllm",
        "benchmark_status": "success",
        "completed": True,
        "wrapper_finalized": True,
        "wrapper_exit_code": 0,
        "model": {
            "model_id": COMPARE.CHANDRA_MODEL_ID,
            "checkpoint_revision": COMPARE.CHANDRA_MODEL_REVISION,
        },
        "manifest_sha256": "manifest-hash",
        "render_dpi": 200,
        "max_output_tokens": 12_384,
        "prompt_type": "ocr_layout",
        "measured_requests": 1,
        "prompt": "Chandra prompt",
    }


def legacy_qwen_attestation() -> dict[str, object]:
    """Return the corrected parent summary for the known wrapper bug."""

    return {
        "comparison": {"complete": True, "issues": []},
        "backends": {
            "vllm": {
                "benchmark_status": "success",
                "attempted_pages": 198,
                "successful_pages": 198,
                "failed_pages": 0,
            }
        },
        "acceptance_checks": {
            "vllm": {"comparison_eligible": True, "run_complete": True}
        },
    }


class ChandraBenchmarkTests(unittest.TestCase):
    """Verify fixed model provenance and generation-attempt capture."""

    def test_model_revision_is_pinned(self) -> None:
        """The benchmark does not silently follow later weight changes."""

        self.assertEqual(len(CHANDRA.MODEL_REVISION), 40)
        self.assertEqual(CHANDRA.DEFAULT_MAX_OUTPUT_TOKENS, 12_384)

    def test_worker_bypasses_proxy_and_uses_shared_vllm_cache(self) -> None:
        """Local readiness and inference cannot leak through the cluster proxy."""

        worker = CHANDRA_WORKER_PATH.read_text(encoding="utf-8")

        self.assertIn('export no_proxy="$NO_PROXY"', worker)
        self.assertIn("--noproxy '*'", worker)
        self.assertIn(
            "/gpfs/fs7/ssc/ssc_dsai/.cache/vllm/vib000",
            worker,
        )

    def test_worker_exposes_fair_comparison_controls(self) -> None:
        """The shared benchmark can disable retries and native preprocessing."""

        worker = CHANDRA_WORKER_PATH.read_text(encoding="utf-8")

        self.assertIn('PROMPT_TYPE="${PROMPT_TYPE:-ocr_layout}"', worker)
        self.assertIn('PIXEL_BUDGET="${PIXEL_BUDGET:-}"', worker)
        self.assertIn('SKIP_LEGACY_COMPARISON="${SKIP_LEGACY_COMPARISON:-0}"', worker)

    def test_faithful_mode_uses_shared_pixels_and_preserves_raw_text(self) -> None:
        """Common mode bypasses layout parsing without changing model output."""

        source_image = SimpleNamespace(width=1000, height=2000, size=(1000, 2000))
        prepared_image = SimpleNamespace(width=640, height=1280, size=(640, 1280))
        final_attempt = {
            "raw_output": "faithful text",
            "output_tokens": 3,
            "inference_seconds": 1.0,
            "finish_reason": "stop",
            "repetition_detected": False,
            "temperature": 0.0,
            "top_p": 0.1,
            "error": None,
            "attempt": 1,
        }
        fake_util = SimpleNamespace(scale_to_fit=mock.Mock())
        fake_output = SimpleNamespace(parse_markdown=mock.Mock())
        page = {
            "id": "page-01",
            "pdf_path": Path("sample.pdf"),
            "pdf_manifest_value": "sample.pdf",
            "page_number": 1,
            "category": "unlabeled_scale",
            "language": "en",
            "notes": "",
        }
        with mock.patch.dict(
            sys.modules,
            {
                "chandra": SimpleNamespace(model=SimpleNamespace(util=fake_util)),
                "chandra.model": SimpleNamespace(util=fake_util),
                "chandra.model.util": fake_util,
                "chandra.output": fake_output,
            },
        ), mock.patch.object(
            CHANDRA, "render_pdf_page", return_value=source_image
        ), mock.patch.object(
            CHANDRA, "resize_for_budget", return_value=prepared_image
        ) as resize, mock.patch.object(
            CHANDRA, "image_content_sha256", return_value="image-hash"
        ), mock.patch.object(
            CHANDRA, "file_sha256", return_value="pdf-hash"
        ), mock.patch.object(
            CHANDRA, "run_generation_attempts", return_value=[final_attempt]
        ):
            record = CHANDRA.run_page(
                object(),
                "model",
                page,
                "prompt",
                CHANDRA.FAITHFUL_TRANSCRIPTION_PROMPT_TYPE,
                4096,
                0,
                200,
                1_300_000,
                False,
            )

        resize.assert_called_once_with(source_image, 1_300_000)
        fake_util.scale_to_fit.assert_not_called()
        fake_output.parse_markdown.assert_not_called()
        self.assertEqual(record["markdown"], "faithful text")
        self.assertEqual(record["visual_pixel_budget"], 1_300_000)
        self.assertEqual(record["retry_count"], 0)
        self.assertEqual(record["output_tokens_per_second"], 3.0)
        summary = THREE_MODEL_COMPARE.summarize_backend("chandra", [record])
        self.assertEqual(summary["median_output_tokens_per_second"], 3.0)

    def test_generate_attempt_preserves_finish_reason_and_raw_output(self) -> None:
        """One request retains server output before Markdown parsing."""

        completion = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content="raw response"),
                finish_reason="length",
            )],
            usage=SimpleNamespace(completion_tokens=22),
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=mock.Mock(return_value=completion))
            )
        )
        fake_vllm = SimpleNamespace(image_to_base64=lambda image: "encoded")
        fake_model = SimpleNamespace(vllm=fake_vllm)
        fake_chandra = SimpleNamespace(model=fake_model)
        with mock.patch.dict(
            sys.modules,
            {
                "chandra": fake_chandra,
                "chandra.model": fake_model,
                "chandra.model.vllm": fake_vllm,
            },
        ), mock.patch.object(CHANDRA, "repeated_output", return_value=True):
            result = CHANDRA.generate_attempt(
                client, "model", object(), "prompt", 100, 0.0, 0.1
            )

        self.assertEqual(result["raw_output"], "raw response")
        self.assertEqual(result["finish_reason"], "length")
        self.assertEqual(result["output_tokens"], 22)
        self.assertTrue(result["repetition_detected"])

    def test_failed_attempt_preserves_elapsed_time(self) -> None:
        """A request exception retains time spent and disables false output data."""

        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=mock.Mock(side_effect=RuntimeError("request failed"))
                )
            )
        )
        fake_vllm = SimpleNamespace(image_to_base64=lambda image: "encoded")
        fake_model = SimpleNamespace(vllm=fake_vllm)
        with mock.patch.dict(
            sys.modules,
            {
                "chandra": SimpleNamespace(model=fake_model),
                "chandra.model": fake_model,
                "chandra.model.vllm": fake_vllm,
            },
        ), mock.patch.object(
            CHANDRA.time, "perf_counter", side_effect=[10.0, 12.5]
        ):
            result = CHANDRA.generate_attempt(
                client, "model", object(), "prompt", 100, 0.0, 0.1
            )

        self.assertEqual(result["inference_seconds"], 2.5)
        self.assertEqual(result["finish_reason"], "error")
        self.assertEqual(result["error"]["type"], "RuntimeError")

    def test_retry_exhaustion_is_bounded_and_counted(self) -> None:
        """Persistent request failures stop after the configured retry count."""

        failed_attempt = {
            "raw_output": "",
            "output_tokens": 0,
            "inference_seconds": 1.0,
            "finish_reason": "error",
            "repetition_detected": False,
            "temperature": 0.0,
            "top_p": 0.1,
            "error": {"type": "RuntimeError"},
        }
        with mock.patch.object(
            CHANDRA, "generate_attempt", return_value=failed_attempt.copy()
        ) as generate, mock.patch.object(CHANDRA.time, "sleep") as sleep:
            attempts = CHANDRA.run_generation_attempts(
                object(), "model", object(), "prompt", 100, 2
            )

        self.assertEqual(len(attempts), 3)
        self.assertEqual(generate.call_count, 3)
        self.assertEqual(sleep.call_args_list, [mock.call(2), mock.call(4)])

    def test_openai_client_disables_hidden_retries(self) -> None:
        """Recorded attempts correspond one-to-one with HTTP client attempts."""

        constructor = mock.Mock(return_value=object())
        fake_openai = SimpleNamespace(OpenAI=constructor)
        with mock.patch.dict(sys.modules, {"openai": fake_openai}):
            CHANDRA.create_openai_client("http://localhost/v1", "key", 30.0)

        constructor.assert_called_once_with(
            api_key="key",
            base_url="http://localhost/v1",
            max_retries=0,
            timeout=30.0,
        )

    def test_partial_run_cannot_be_finalized_as_success(self) -> None:
        """Actual record counts govern completion instead of manifest size."""

        metadata = {"benchmark_status": "running", "completed": False}

        CHANDRA.finalize_run_metadata(metadata, 99, 12, 1, 0, 0, False)

        self.assertEqual(metadata["benchmark_status"], "incomplete")
        self.assertFalse(metadata["completed"])
        self.assertEqual(metadata["measured_requests"], 12)

    def test_interrupted_status_is_not_overwritten(self) -> None:
        """Final count recording preserves an interruption classification."""

        metadata = {"benchmark_status": "interrupted", "completed": False}

        CHANDRA.finalize_run_metadata(metadata, 99, 0, 0, 0, 0, False)

        self.assertEqual(metadata["benchmark_status"], "interrupted")
        self.assertFalse(metadata["completed"])

    def test_numeric_runtime_parameters_are_bounded(self) -> None:
        """Invalid token, retry, and DPI inputs fail before output creation."""

        for value in ("0", "-1"):
            with self.assertRaises(Exception):
                CHANDRA.positive_int(value)
        with self.assertRaises(Exception):
            CHANDRA.nonnegative_int("-1")
        self.assertEqual(CHANDRA.nonnegative_int("0"), 0)

    def test_startup_failure_creates_structured_metadata(self) -> None:
        """A wrapper failure before client startup still leaves JSON provenance."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            backend_dir = Path(temporary_folder) / "chandra_vllm"
            backend_dir.mkdir()
            arguments = SimpleNamespace(
                backend_dir=backend_dir,
                slurm_max_rss=None,
                gpu_samples=None,
                server_log=None,
                job_exit_code=1,
                comparison_exit_code=None,
            )

            CHANDRA.record_job_metrics(arguments)
            metadata = json.loads(
                (backend_dir / "run_metadata.json").read_text(encoding="utf-8")
            )

        self.assertEqual(metadata["benchmark_status"], "worker_startup_failure")
        self.assertFalse(metadata["completed"])
        self.assertTrue(metadata["wrapper_finalized"])

    def test_comparison_failure_preserves_successful_benchmark(self) -> None:
        """Report validation failure does not relabel successful extraction."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            backend_dir = Path(temporary_folder) / "chandra_vllm"
            backend_dir.mkdir()
            (backend_dir / "run_metadata.json").write_text(
                json.dumps({
                    "benchmark_status": "success",
                    "completed": True,
                }),
                encoding="utf-8",
            )
            arguments = SimpleNamespace(
                backend_dir=backend_dir,
                slurm_max_rss=None,
                gpu_samples=None,
                server_log=None,
                job_exit_code=1,
                comparison_exit_code=1,
            )

            CHANDRA.record_job_metrics(arguments)
            metadata = json.loads(
                (backend_dir / "run_metadata.json").read_text(encoding="utf-8")
            )

        self.assertEqual(metadata["benchmark_status"], "success")
        self.assertTrue(metadata["completed"])
        self.assertEqual(metadata["wrapper_status"], "comparison_failure")
        self.assertEqual(metadata["comparison_exit_code"], 1)


class ComparisonTests(unittest.TestCase):
    """Verify pairing, source checks, and neutral diagnostics."""

    def test_repetition_ratio_counts_duplicate_lines(self) -> None:
        """Repeated non-empty lines are measured without text correction."""

        self.assertAlmostEqual(
            COMPARE.repetition_ratio("A\nA\nB\n"), 1 / 3, places=6
        )

    def test_source_validation_accepts_native_model_resizing(self) -> None:
        """Only the common source render must match between model pipelines."""

        errors = COMPARE.validate_inputs([qwen_record()], [chandra_record()])

        self.assertEqual(errors, [])

    def test_source_validation_rejects_different_render_dimensions(self) -> None:
        """A source-image mismatch prevents a valid comparison report."""

        chandra = chandra_record()
        chandra["source_width"] = 1200

        errors = COMPARE.validate_inputs([qwen_record()], [chandra])

        self.assertIn("page-01: rendered width differs", errors)

    def test_qwen_selection_excludes_higher_pixel_budget(self) -> None:
        """The report uses only the provisional 1.3M Qwen configuration."""

        higher = qwen_record("page-02")
        higher["visual_pixel_budget"] = 2_600_000

        selected = COMPARE.select_qwen_records([qwen_record(), higher])

        self.assertEqual([record["page_id"] for record in selected], ["page-01"])

    def test_metadata_validation_rejects_wrong_or_incomplete_backend(self) -> None:
        """A Transformers or unfinished run cannot be labeled Qwen vLLM."""

        qwen = qwen_metadata()
        qwen["backend"] = "transformers"
        qwen["completed"] = False

        errors = COMPARE.validate_metadata(qwen, chandra_metadata())

        self.assertIn("Qwen metadata backend must be vllm", errors)
        self.assertIn("Qwen benchmark is not complete and successful", errors)

    def test_corrected_summary_attests_known_qwen_wrapper_bug(self) -> None:
        """The documented legacy exit code is accepted only with strict evidence."""

        qwen = qwen_metadata()
        qwen["wrapper_finalized"] = False
        qwen["wrapper_exit_code"] = 1

        errors = COMPARE.validate_metadata(
            qwen, chandra_metadata(), legacy_qwen_attestation()
        )

        self.assertNotIn("Qwen wrapper finalization is not valid", errors)

    def test_invalid_qwen_wrapper_provenance_is_explicit(self) -> None:
        """Failed wrapper evidence cannot be labeled as finalized metadata."""

        qwen = qwen_metadata()
        qwen["wrapper_finalized"] = False
        qwen["wrapper_exit_code"] = 1

        provenance = COMPARE.qwen_wrapper_provenance(qwen, False)

        self.assertEqual(provenance, "invalid_or_unattested_wrapper_metadata")

    def test_duplicate_page_records_are_rejected(self) -> None:
        """Dictionary indexing cannot silently hide repeated measurements."""

        errors = COMPARE.validate_inputs(
            [qwen_record(), qwen_record()], [chandra_record()]
        )

        self.assertIn("Qwen has duplicate measured page IDs: page-01", errors)

    def test_record_configuration_must_match_metadata(self) -> None:
        """A changed prompt or token limit invalidates the comparison."""

        qwen = qwen_record()
        qwen["max_new_tokens"] = 8192
        qwen["prompt"] = "different prompt"

        errors = COMPARE.validate_record_configuration(
            [qwen], qwen_metadata(), "Qwen"
        )

        self.assertIn("Qwen record prompts differ from metadata", errors)
        self.assertIn("Qwen record output-token limits differ from metadata", errors)

    def test_historical_qwen_pdf_identity_is_unverifiable(self) -> None:
        """Missing historical hashes are disclosed instead of labeled a pass."""

        identity = COMPARE.source_identity_summary(
            [qwen_record()], [chandra_record()]
        )

        self.assertEqual(identity["status"], "unverifiable")
        self.assertIn("do not contain PDF SHA-256", identity["reason"])

    def test_empty_or_failed_outputs_have_no_similarity_score(self) -> None:
        """Two empty failures are not reported as perfect model agreement."""

        qwen = qwen_record()
        qwen["raw_transcription"] = ""
        qwen["error"] = {"type": "RuntimeError"}
        chandra = chandra_record()
        chandra["markdown"] = ""
        chandra["error"] = {"type": "RuntimeError"}

        row = COMPARE.paired_rows([qwen], [chandra])[0]

        self.assertIsNone(row["normalized_sequence_similarity"])
        self.assertTrue(row["qwen_failed"])
        self.assertTrue(row["chandra_failed"])

    def test_similarity_is_labeled_as_agreement_not_accuracy(self) -> None:
        """The report warns that matching model outputs are not ground truth."""

        summary = {
            "validation_errors": [],
            "backends": {
                "qwen_vllm_1.3m": {},
                "chandra_vllm": {},
            },
            "source_identity": {
                "status": "unverifiable",
                "reason": "Historical hashes are unavailable",
            },
            "qwen_wrapper_provenance": "corrected_parent_summary_attestation",
        }

        report = COMPARE.markdown_report(summary)

        self.assertIn("agreement only", report)
        self.assertIn("does not establish", report)


if __name__ == "__main__":
    unittest.main()
