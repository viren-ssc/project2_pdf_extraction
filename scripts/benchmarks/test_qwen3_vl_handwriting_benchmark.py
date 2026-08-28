"""Tests for the Qwen3-VL handwriting benchmark helpers."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


SCRIPT_PATH = Path(__file__).with_name("qwen3_vl_handwriting_benchmark.py")
QWEN_VLLM_WORKER_PATH = (
    SCRIPT_PATH.parent.parent.parent
    / "slurm"
    / "benchmarks"
    / "run_qwen3_vl_vllm.sh"
)
SPEC = importlib.util.spec_from_file_location("qwen3_vl_benchmark", SCRIPT_PATH)
assert SPEC and SPEC.loader
BENCHMARK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCHMARK)


def manifest_pages() -> list[dict[str, object]]:
    """Return ten valid page selections spanning every pilot category."""

    categories = [
        "complete_handwritten",
        "handwritten_form",
        "negative_control",
    ]
    return [
        {
            "id": f"page-{index:02d}",
            "pdf": "sample.pdf",
            "page_number": index,
            "category": categories[(index - 1) % len(categories)],
            "language": "fr" if index % 2 == 0 else "en",
        }
        for index in range(1, 11)
    ]


def successful_record(
    backend: str,
    budget: int,
    latency: float,
    is_warmup: bool = False,
) -> dict[str, object]:
    """Create one small successful record for summary tests."""

    return {
        "backend": backend,
        "visual_pixel_budget": budget,
        "is_warmup": is_warmup,
        "error": None,
        "truncated": False,
        "total_page_seconds": latency,
        "inference_seconds": latency - 0.2,
        "time_to_first_token_seconds": 0.5 if backend == "vllm" else None,
        "output_tokens_per_second": 20.0,
        "peak_allocated_vram_mib": 100.0 if backend == "transformers" else None,
        "peak_reserved_vram_mib": 120.0 if backend == "transformers" else None,
    }


def comparable_metadata(backend: str) -> dict[str, object]:
    """Create metadata containing every enforced comparison invariant."""

    return {
        "backend": backend,
        "benchmark_status": "success",
        "completed": True,
        "model": {
            "model_id": BENCHMARK.MODEL_ID,
            "checkpoint_revision": "abc123",
        },
        "manifest_sha256": "manifest-hash",
        "prompt": BENCHMARK.PROMPT,
        "render_dpi": 200,
        "pixel_budgets": [1_300_000],
        "max_new_tokens": 4096,
        "generation_settings": {
            "strategy": "greedy",
            "do_sample": False,
            "temperature": 0.0,
            "max_new_tokens": 4096,
        },
        "environment": {
            "nvidia_smi_gpu_query": "NVIDIA A100, 81920, 580.1",
            "versions": {
                "python": "3.11.0",
                "pytorch": "2.8.0",
                "transformers": "4.57.0",
                "qwen_vl_utils": "0.0.14",
            },
        },
    }


def comparable_record(backend: str, image_hash: str = "image-hash") -> dict[str, object]:
    """Create one measured record with matching backend inputs."""

    return {
        **successful_record(backend, 1_300_000, 5.0),
        "page_id": "page-01",
        "page_number": 1,
        "pdf_manifest_value": "sample.pdf",
        "category": "complete_handwritten",
        "language": "en",
        "prompt": BENCHMARK.PROMPT,
        "render_dpi": 200,
        "max_new_tokens": 4096,
        "input_width": 928,
        "input_height": 1376,
        "actual_input_pixels": 1_276_928,
        "input_image_sha256": image_hash,
        "input_tokens": 1200,
    }


class QwenBenchmarkTests(unittest.TestCase):
    """Verify manifest validation, sizing, and summary behavior."""

    def test_vllm_worker_bypasses_proxy_and_uses_shared_cache(self) -> None:
        """The local API and compile cache stay off Squid and home storage."""

        worker = QWEN_VLLM_WORKER_PATH.read_text(encoding="utf-8")

        self.assertIn('export no_proxy="$NO_PROXY"', worker)
        self.assertIn("--noproxy '*'", worker)
        self.assertIn(
            "/gpfs/fs7/ssc/ssc_dsai/.cache/vllm/vib000",
            worker,
        )
        self.assertIn(
            'VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"',
            worker,
        )

    def test_fit_dimensions_stays_within_budget_and_factor(self) -> None:
        """Preprocessing dimensions honor the Qwen patch alignment."""

        width, height = BENCHMARK.fit_dimensions(1654, 2339, 1_300_000)

        self.assertLessEqual(width * height, 1_300_000)
        self.assertEqual(width % BENCHMARK.IMAGE_FACTOR, 0)
        self.assertEqual(height % BENCHMARK.IMAGE_FACTOR, 0)
        self.assertLess(abs((width / height) - (1654 / 2339)), 0.03)

    def test_fit_dimensions_does_not_enlarge_small_image(self) -> None:
        """A source below the budget retains aligned source-scale dimensions."""

        width, height = BENCHMARK.fit_dimensions(640, 960, 2_600_000)

        self.assertEqual((width, height), (640, 960))

    def test_pixel_budget_rejects_less_than_one_image_factor(self) -> None:
        """An impossible budget fails before a worker requests a GPU."""

        with self.assertRaisesRegex(Exception, "at least 1024"):
            BENCHMARK.parse_pixel_budgets("1023")

    def test_manifest_resolves_paths_relative_to_manifest(self) -> None:
        """Relative PDF paths are portable with the manifest file."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder)
            manifest_path = root / "pages.json"
            manifest_path.write_text(
                json.dumps({"pages": manifest_pages()}), encoding="utf-8"
            )

            result = BENCHMARK.load_manifest(manifest_path, check_files=False)

            self.assertEqual(len(result["pages"]), 10)
            self.assertEqual(result["pages"][0]["pdf_path"], root / "sample.pdf")

    def test_manifest_requires_every_pilot_category(self) -> None:
        """A pilot cannot accidentally omit its negative controls."""

        pages = manifest_pages()
        for page in pages:
            page["category"] = "complete_handwritten"
        with tempfile.TemporaryDirectory() as temporary_folder:
            manifest_path = Path(temporary_folder) / "pages.json"
            manifest_path.write_text(
                json.dumps({"pages": pages}), encoding="utf-8"
            )

            with self.assertRaisesRegex(ValueError, "missing"):
                BENCHMARK.load_manifest(manifest_path, check_files=False)

    def test_manifest_accepts_explicit_unlabeled_scale_run(self) -> None:
        """A larger scale run preserves its lack of manual page labels."""

        pages = [
            {
                "id": f"scale-{index:03d}",
                "pdf": f"sample-{index:03d}.pdf",
                "page_number": 1,
                "category": "unlabeled_scale",
                "language": "unknown",
            }
            for index in range(1, 100)
        ]
        with tempfile.TemporaryDirectory() as temporary_folder:
            manifest_path = Path(temporary_folder) / "scale-pages.json"
            manifest_path.write_text(
                json.dumps({"pages": pages}), encoding="utf-8"
            )

            result = BENCHMARK.load_manifest(
                manifest_path,
                max_pages=99,
                check_files=False,
            )

            self.assertEqual(len(result["pages"]), 99)
            self.assertEqual(result["pages"][0]["category"], "unlabeled_scale")

    def test_manifest_rejects_mixed_scale_and_pilot_categories(self) -> None:
        """Unreviewed pages cannot inherit the curated pilot interpretation."""

        pages = manifest_pages()
        pages[0]["category"] = "unlabeled_scale"
        with tempfile.TemporaryDirectory() as temporary_folder:
            manifest_path = Path(temporary_folder) / "mixed-pages.json"
            manifest_path.write_text(
                json.dumps({"pages": pages}), encoding="utf-8"
            )

            with self.assertRaisesRegex(ValueError, "cannot be mixed"):
                BENCHMARK.load_manifest(manifest_path, check_files=False)

    def test_manifest_rejects_duplicate_pdf_page(self) -> None:
        """Different IDs cannot cause one page to bias the small pilot."""

        pages = manifest_pages()
        pages[1]["pdf"] = pages[0]["pdf"]
        pages[1]["page_number"] = pages[0]["page_number"]
        with tempfile.TemporaryDirectory() as temporary_folder:
            manifest_path = Path(temporary_folder) / "pages.json"
            manifest_path.write_text(
                json.dumps({"pages": pages}), encoding="utf-8"
            )

            with self.assertRaisesRegex(ValueError, "Duplicate PDF page"):
                BENCHMARK.load_manifest(manifest_path, check_files=False)

    def test_summary_excludes_warmup_and_reports_p90(self) -> None:
        """Warm-up latency is retained in raw data but excluded from metrics."""

        records = [successful_record("vllm", 1_300_000, 99.0, is_warmup=True)]
        records.extend(
            successful_record("vllm", 1_300_000, float(value))
            for value in range(1, 11)
        )

        summary = BENCHMARK.summarize_records(records)

        self.assertEqual(summary["attempted_pages"], 10)
        self.assertEqual(summary["total_page_latency_seconds"]["median"], 5.5)
        self.assertEqual(summary["total_page_latency_seconds"]["p90"], 9.0)
        self.assertEqual(summary["total_page_latency_seconds"]["maximum"], 10.0)

    def test_summary_counts_failure_and_truncation_rates(self) -> None:
        """Failures and length-limited output remain visible in acceptance data."""

        records = [
            successful_record("transformers", 2_600_000, 4.0),
            successful_record("transformers", 2_600_000, 6.0),
            {
                **successful_record("transformers", 2_600_000, 8.0),
                "truncated": True,
            },
            {
                **successful_record("transformers", 2_600_000, 1.0),
                "error": {"out_of_memory": True},
            },
        ]

        summary = BENCHMARK.summarize_records(records)

        self.assertEqual(summary["failed_pages"], 1)
        self.assertEqual(summary["out_of_memory_failures"], 1)
        self.assertEqual(summary["failure_rate"], 0.25)
        self.assertEqual(summary["truncation_rate"], 0.333333)

    def test_throughput_includes_failed_attempt_time(self) -> None:
        """Slow failures reduce achieved successful-page throughput."""

        success = successful_record("transformers", 1_300_000, 1.0)
        failure = {
            **successful_record("transformers", 1_300_000, 100.0),
            "error": {"out_of_memory": False},
        }

        summary = BENCHMARK.summarize_records([success, failure])

        self.assertEqual(summary["measured_attempt_seconds"], 101.0)
        self.assertEqual(summary["successful_requests_per_hour"], 35.6436)

    def test_combined_report_contains_both_backends(self) -> None:
        """The Markdown report exposes a direct backend comparison."""

        records = {
            "transformers": [successful_record("transformers", 1_300_000, 5.0)],
            "vllm": [successful_record("vllm", 1_300_000, 4.0)],
        }
        metadata = {
            "transformers": {"model_load_seconds": 12.0},
            "vllm": {"server_startup_seconds": 18.0},
        }

        summary = BENCHMARK.build_summary(records, metadata)
        markdown = BENCHMARK.create_markdown_report(summary)

        self.assertIn("| transformers |", markdown)
        self.assertIn("| vllm |", markdown)
        self.assertIn("Manual review checklist", markdown)
        self.assertIn("quality review: REVIEW", markdown)

    def test_vllm_request_preserves_stream_and_disables_second_resize(self) -> None:
        """The HTTP path records raw chunks and sends the prepared dimensions."""

        text_chunk = SimpleNamespace(
            choices=[SimpleNamespace(
                delta=SimpleNamespace(content="texte manuscrit"),
                finish_reason=None,
            )],
            usage=None,
            model_extra={},
        )
        stop_chunk = SimpleNamespace(
            choices=[SimpleNamespace(
                delta=SimpleNamespace(content=None),
                finish_reason="stop",
            )],
            usage=None,
            model_extra={},
        )
        usage_chunk = SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(prompt_tokens=1200, completion_tokens=8),
            model_extra={"metrics": {"time_to_first_token_ms": 10.0}},
        )
        client = mock.Mock()
        client.chat.completions.create.return_value = [
            text_chunk,
            stop_chunk,
            usage_chunk,
        ]
        page = {
            "id": "fr-form-01",
            "pdf_path": Path("unused.pdf"),
            "pdf_manifest_value": "unused.pdf",
            "page_number": 1,
            "category": "handwritten_form",
            "language": "fr",
            "notes": "",
        }
        record = BENCHMARK.create_base_record(
            "run-id",
            "vllm",
            {"model_id": BENCHMARK.MODEL_ID, "checkpoint_revision": "revision"},
            page,
            1_300_000,
            200,
            4096,
            False,
        )
        image = SimpleNamespace(
            size=(928, 1376),
            width=928,
            height=1376,
            mode="RGB",
            tobytes=lambda: b"prepared pixels",
        )

        with (
            mock.patch.object(BENCHMARK, "render_pdf_page", return_value=image),
            mock.patch.object(BENCHMARK, "resize_for_budget", return_value=image),
            mock.patch.object(
                BENCHMARK, "image_to_data_url", return_value="data:image/png;base64,abc"
            ),
        ):
            result = BENCHMARK.run_one_vllm_request(client, page, record)

        self.assertEqual(result["raw_transcription"], "texte manuscrit")
        self.assertEqual(result["termination_reason"], "stop")
        self.assertEqual(result["input_tokens"], 1200)
        self.assertEqual(result["output_tokens"], 8)
        self.assertFalse(result["truncated"])
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(
            request["extra_body"], {"mm_processor_kwargs": {"do_resize": False}}
        )

    def test_job_metrics_detect_server_out_of_memory(self) -> None:
        """A vLLM engine OOM remains visible when the client sees disconnection."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            backend_dir = Path(temporary_folder)
            (backend_dir / "run_metadata.json").write_text(
                "{}\n", encoding="utf-8"
            )
            gpu_samples = backend_dir / "gpu.txt"
            gpu_samples.write_text("100\n250\n", encoding="utf-8")
            server_log = backend_dir / "server.log"
            server_log.write_text(
                "torch.cuda.OutOfMemoryError: CUDA out of memory\n",
                encoding="utf-8",
            )

            BENCHMARK.record_job_metrics(
                backend_dir,
                "1234M",
                gpu_samples,
                server_log,
                1,
            )
            result = json.loads(
                (backend_dir / "run_metadata.json").read_text(encoding="utf-8")
            )

        self.assertEqual(result["slurm_max_rss"], "1234M")
        self.assertEqual(result["peak_gpu_memory_used_mib"], 250.0)
        self.assertTrue(result["server_out_of_memory"])
        self.assertEqual(result["wrapper_exit_code"], 1)

    def test_job_metrics_create_startup_failure_metadata(self) -> None:
        """A server failure before client startup still produces metadata."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            backend_dir = Path(temporary_folder) / "vllm"
            backend_dir.mkdir()
            (backend_dir / "model_metadata.json").write_text(
                json.dumps({
                    "model_id": BENCHMARK.MODEL_ID,
                    "checkpoint_revision": "abc123",
                }),
                encoding="utf-8",
            )
            server_log = backend_dir / "server.log"
            server_log.write_text(
                "torch.cuda.OutOfMemoryError\n", encoding="utf-8"
            )

            BENCHMARK.record_job_metrics(
                backend_dir,
                "2G",
                None,
                server_log,
                1,
            )
            result = json.loads(
                (backend_dir / "run_metadata.json").read_text(encoding="utf-8")
            )
            partial = BENCHMARK.write_reports(
                backend_dir.parent, allow_partial=True
            )

        self.assertFalse(result["completed"])
        self.assertEqual(result["benchmark_status"], "worker_startup_failure")
        self.assertTrue(result["fatal_error"]["out_of_memory"])
        self.assertEqual(
            partial["backends"]["vllm"]["benchmark_status"],
            "worker_startup_failure",
        )

    def test_job_metrics_make_running_signal_terminal(self) -> None:
        """An interrupted client cannot leave ambiguous running metadata."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            backend_dir = Path(temporary_folder)
            (backend_dir / "run_metadata.json").write_text(
                json.dumps({
                    "benchmark_status": "running",
                    "completed": False,
                    "fatal_error": None,
                }),
                encoding="utf-8",
            )

            BENCHMARK.record_job_metrics(
                backend_dir,
                None,
                None,
                None,
                143,
            )
            result = json.loads(
                (backend_dir / "run_metadata.json").read_text(encoding="utf-8")
            )

        self.assertEqual(result["benchmark_status"], "interrupted")
        self.assertEqual(result["fatal_error"]["wrapper_exit_code"], 143)

    def test_reuse_model_snapshot_preserves_revision(self) -> None:
        """The second backend receives the first backend's exact checkpoint."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder)
            snapshot = root / "abc123"
            snapshot.mkdir()
            source = root / "source.json"
            output = root / "reused.json"
            source.write_text(
                json.dumps({
                    "model_id": BENCHMARK.MODEL_ID,
                    "checkpoint_revision": "abc123",
                    "snapshot_path": str(snapshot),
                }),
                encoding="utf-8",
            )

            result = BENCHMARK.reuse_model_snapshot(
                source, output, BENCHMARK.MODEL_ID
            )

        self.assertEqual(result["checkpoint_revision"], "abc123")
        self.assertEqual(
            result["model_download_status"], "reused_transformers_snapshot"
        )

    def test_comparison_rejects_different_prepared_image(self) -> None:
        """Matching page labels cannot hide different rendered inputs."""

        records = {
            "transformers": [comparable_record("transformers", "first")],
            "vllm": [comparable_record("vllm", "second")],
        }
        metadata = {
            backend: comparable_metadata(backend)
            for backend in records
        }

        issues = BENCHMARK.validate_comparison(records, metadata)

        self.assertIn(
            "record ('page-01', 1, 1300000) differs in input_image_sha256",
            issues,
        )

    def test_comparable_runs_receive_per_budget_acceptance(self) -> None:
        """Acceptance is evaluated for one quality setting at a time."""

        records = {
            "transformers": [comparable_record("transformers")],
            "vllm": [comparable_record("vllm")],
        }
        metadata = {
            backend: comparable_metadata(backend)
            for backend in records
        }

        issues = BENCHMARK.validate_comparison(records, metadata)
        summary = BENCHMARK.build_summary(records, metadata, issues)
        checks = summary["acceptance_checks"]["vllm"]["by_pixel_budget"][
            "1300000"
        ]

        self.assertEqual(issues, [])
        self.assertTrue(checks["measurement_eligible"])
        self.assertTrue(checks["automated_thresholds_pass"])

    def test_comparison_rejects_two_unknown_gpu_values(self) -> None:
        """Two missing hardware signatures do not count as equal hardware."""

        records = {
            "transformers": [comparable_record("transformers")],
            "vllm": [comparable_record("vllm")],
        }
        metadata = {
            backend: comparable_metadata(backend)
            for backend in records
        }
        for value in metadata.values():
            value["environment"]["nvidia_smi_gpu_query"] = None

        issues = BENCHMARK.validate_comparison(records, metadata)

        self.assertIn("backend GPU and driver value is unavailable", issues)

    def test_report_requires_both_backends_by_default(self) -> None:
        """A partial backend result cannot become a valid comparison report."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            run_dir = Path(temporary_folder)
            backend_dir = run_dir / "transformers"
            backend_dir.mkdir()
            (backend_dir / "raw_results.jsonl").write_text(
                json.dumps(comparable_record("transformers")) + "\n",
                encoding="utf-8",
            )
            (backend_dir / "run_metadata.json").write_text(
                json.dumps(comparable_metadata("transformers")),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "missing raw results"):
                BENCHMARK.write_reports(run_dir)

            partial = BENCHMARK.write_reports(run_dir, allow_partial=True)

        self.assertFalse(partial["comparison"]["complete"])

    def test_report_publication_waits_for_wrapper_finalization(self) -> None:
        """Backend completion alone cannot publish the shared report."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            run_dir = Path(temporary_folder)
            for backend in ("transformers", "vllm"):
                backend_dir = run_dir / backend
                backend_dir.mkdir()
                (backend_dir / "run_metadata.json").write_text(
                    json.dumps(comparable_metadata(backend)), encoding="utf-8"
                )

            published = BENCHMARK.publish_report_if_ready(run_dir)

        self.assertFalse(published)

    def test_report_publication_requires_and_locks_finalized_backends(self) -> None:
        """Final wrappers publish once and a concurrent publisher waits."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            run_dir = Path(temporary_folder)
            for backend in ("transformers", "vllm"):
                backend_dir = run_dir / backend
                backend_dir.mkdir()
                metadata_value = comparable_metadata(backend)
                metadata_value.update({
                    "wrapper_finalized": True,
                    "wrapper_exit_code": 0,
                })
                (backend_dir / "run_metadata.json").write_text(
                    json.dumps(metadata_value), encoding="utf-8"
                )
                (backend_dir / "raw_results.jsonl").write_text(
                    json.dumps(comparable_record(backend)) + "\n", encoding="utf-8"
                )

            (run_dir / ".report.lock").write_text("busy\n", encoding="utf-8")
            self.assertFalse(BENCHMARK.publish_report_if_ready(run_dir))
            (run_dir / ".report.lock").unlink()

            published = BENCHMARK.publish_report_if_ready(run_dir)

            self.assertTrue(published)
            self.assertTrue((run_dir / "summary.json").is_file())
            self.assertFalse((run_dir / ".report.lock").exists())

    def test_run_benchmark_marks_request_failures_and_exits_nonzero(self) -> None:
        """Preserved request errors produce a terminal unsuccessful run."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder)
            manifest_path = root / "manifest.json"
            manifest_path.write_text("{}\n", encoding="utf-8")
            model_metadata = root / "model.json"
            model_metadata.write_text(
                json.dumps({
                    "model_id": BENCHMARK.MODEL_ID,
                    "checkpoint_revision": "abc123",
                }),
                encoding="utf-8",
            )
            page = {
                "id": "page-01",
                "pdf_path": root / "unused.pdf",
                "pdf_manifest_value": "unused.pdf",
                "page_number": 1,
                "category": "complete_handwritten",
                "language": "en",
                "notes": "",
            }
            manifest = {
                "benchmark_name": "failure-test",
                "manifest_path": manifest_path,
                "pages": [page],
            }
            args = argparse.Namespace(
                command="vllm",
                manifest=manifest_path,
                output_dir=root / "vllm",
                model_path=root / "model",
                model_id=BENCHMARK.MODEL_ID,
                model_metadata=model_metadata,
                pixel_budgets=(1_300_000,),
                max_new_tokens=4096,
                render_dpi=200,
                min_pages=1,
                max_pages=1,
                base_url="http://127.0.0.1:9999/v1",
                api_key="test-key",
            )

            def failed_request(client, selected_page, record):
                record["error"] = {
                    "type": "ConnectionError",
                    "message": "server unavailable",
                    "out_of_memory": False,
                }
                record["total_page_seconds"] = 2.0
                return record

            openai_arguments = {}

            def create_openai_client(**kwargs):
                openai_arguments.update(kwargs)
                return object()

            fake_openai = SimpleNamespace(OpenAI=create_openai_client)
            with (
                mock.patch.object(BENCHMARK, "load_manifest", return_value=manifest),
                mock.patch.object(BENCHMARK, "validate_pdf_pages"),
                mock.patch.object(BENCHMARK, "collect_environment", return_value={}),
                mock.patch.object(
                    BENCHMARK,
                    "run_one_vllm_request",
                    side_effect=failed_request,
                ),
                mock.patch.dict(
                    BENCHMARK.os.environ,
                    {"VLLM_USE_FLASHINFER_SAMPLER": "0"},
                ),
                mock.patch.dict(sys.modules, {"openai": fake_openai}),
                self.assertRaisesRegex(RuntimeError, "measured failures"),
            ):
                BENCHMARK.run_benchmark(args)

            result = json.loads(
                (root / "vllm" / "run_metadata.json").read_text(encoding="utf-8")
            )

        self.assertEqual(result["benchmark_status"], "completed_with_failures")
        self.assertFalse(result["completed"])
        self.assertEqual(result["failed_measured_requests"], 1)
        self.assertEqual(openai_arguments["max_retries"], 0)
        self.assertEqual(
            result["generation_settings"]["openai_sdk_max_retries"], 0
        )
        self.assertEqual(
            result["generation_settings"]["vllm_use_flashinfer_sampler"],
            "0",
        )


if __name__ == "__main__":
    unittest.main()
