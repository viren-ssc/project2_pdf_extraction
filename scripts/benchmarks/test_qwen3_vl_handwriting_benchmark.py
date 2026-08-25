"""Tests for the Qwen3-VL handwriting benchmark helpers."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


SCRIPT_PATH = Path(__file__).with_name("qwen3_vl_handwriting_benchmark.py")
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


class QwenBenchmarkTests(unittest.TestCase):
    """Verify manifest validation, sizing, and summary behavior."""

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
        self.assertEqual(summary["truncation_rate"], 0.25)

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
        image = SimpleNamespace(size=(928, 1376), width=928, height=1376)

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
            )
            result = json.loads(
                (backend_dir / "run_metadata.json").read_text(encoding="utf-8")
            )

        self.assertEqual(result["slurm_max_rss"], "1234M")
        self.assertEqual(result["peak_gpu_memory_used_mib"], 250.0)
        self.assertTrue(result["server_out_of_memory"])


if __name__ == "__main__":
    unittest.main()
