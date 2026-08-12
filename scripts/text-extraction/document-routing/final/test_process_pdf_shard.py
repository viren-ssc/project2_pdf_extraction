"""Focused standard-library tests for the persistent Docling worker."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from process_pdf_shard import (
    PdfWorkItem,
    bounded_batches,
    conversion_outcome,
    load_shard,
    normalized_conversion_status,
    record_failure,
    save_conversion_result,
    validate_limits,
)
from validate_benchmark_manifest import manifest_entries


class PersistentWorkerTests(unittest.TestCase):
    def test_submitter_propagates_converter_limits(self) -> None:
        repository_root = Path(__file__).resolve().parents[4]
        submitter = repository_root / (
            "slurm/benchmarks/submit_persistent_docling_benchmark.sh"
        )
        worker = repository_root / (
            "slurm/benchmarks/run_persistent_docling_worker.sh"
        )
        submitter_text = submitter.read_text(encoding="utf-8")
        worker_text = worker.read_text(encoding="utf-8")

        for variable in (
            "MAX_DOCUMENTS_PER_CONVERTER",
            "MAX_PAGES_PER_CONVERTER",
        ):
            self.assertIn(f"{variable}=${variable}", submitter_text)
            self.assertIn(f'"${variable}"', worker_text)

        self.assertIn("SHARD_SIZE < 1 || SHARD_SIZE > 50", submitter_text)

    def test_batches_respect_document_and_page_limits(self) -> None:
        items = [
            PdfWorkItem(
                list_index=index,
                pdf_path=Path(f"{index}.pdf"),
                output_folder=Path(f"output-{index}"),
                inspection={"page_count": page_count},
            )
            for index, page_count in enumerate([4, 6, 8, 2])
        ]

        batches = list(bounded_batches(items, max_documents=3, max_pages=10))

        self.assertEqual(
            [[item.page_count for item in batch] for batch in batches],
            [[4, 6], [8, 2]],
        )

    def test_load_shard_uses_nonempty_manifest_entries(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            manifest = Path(temporary_directory) / "pdf-list.txt"
            manifest.write_text("one.pdf\n\ntwo.pdf\nthree.pdf\n", encoding="utf-8")
            args = argparse.Namespace(
                pdf_list=manifest,
                shard_index=1,
                shard_size=2,
            )

            self.assertEqual(load_shard(args), [(2, "three.pdf")])

    def test_conversion_status_preserves_partial_success(self) -> None:
        result = SimpleNamespace(
            status="ConversionStatus.PARTIAL_SUCCESS",
            document=object(),
        )

        self.assertEqual(
            normalized_conversion_status(result),
            "partial_success",
        )
        self.assertEqual(conversion_outcome(result), "partial_success")

    def test_conversion_without_document_is_failure(self) -> None:
        result = SimpleNamespace(status="success", document=None)
        self.assertEqual(conversion_outcome(result), "failure")

    def test_invalid_limits_are_rejected(self) -> None:
        args = argparse.Namespace(
            run_prefix="valid-run",
            max_documents_per_converter=0,
            max_pages_per_converter=1,
            max_file_size=1,
            max_num_pages=1,
            rss_warning_mb=0,
            inspection_timeout_seconds=1,
        )

        with self.assertRaisesRegex(ValueError, "max-documents"):
            validate_limits(args)

    def test_failure_record_is_written_per_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_folder = Path(temporary_directory) / "one-output"
            output_folder.mkdir()
            item = PdfWorkItem(
                list_index=0,
                pdf_path=Path("one.pdf"),
                output_folder=output_folder,
                inspection={"page_count": 1},
            )
            results: list[dict[str, object]] = []

            record_failure(item, "test error", "test", results)

            saved = json.loads(
                (output_folder / "worker_result.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(saved["status"], "failure")
            self.assertEqual(saved["failed_stage"], "test")
            self.assertEqual(len(results), 1)

    def test_manifest_rejects_crlf_and_surrounding_whitespace(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            manifest = Path(temporary_directory) / "pdf-list.txt"
            manifest.write_bytes(b"one.pdf\r\ntwo.pdf\r\n")

            with self.assertRaisesRegex(ValueError, "CRLF"):
                manifest_entries(manifest)

            manifest.write_bytes(b"one.pdf\n two.pdf\n")

            with self.assertRaisesRegex(ValueError, "surrounding whitespace"):
                manifest_entries(manifest)

    def test_partial_result_is_saved_without_benchmark_finalization(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_folder = Path(temporary_directory) / "partial-output"
            output_folder.mkdir()
            (output_folder / "chart_tasks.jsonl").write_text(
                "",
                encoding="utf-8",
            )
            item = PdfWorkItem(
                list_index=0,
                pdf_path=Path("one.pdf"),
                output_folder=output_folder,
                inspection={"page_count": 1},
            )
            result = SimpleNamespace(
                status="ConversionStatus.PARTIAL_SUCCESS",
                document=object(),
                errors=[{"message": "partial"}],
            )
            args = argparse.Namespace(finalize_chartless=False)
            worker_results: list[dict[str, object]] = []

            with (
                patch("process_pdf_shard.pipeline.save_docling_conversion_result"),
                patch("process_pdf_shard.pipeline.run_form_processing"),
                patch("process_pdf_shard.pipeline.run_finalize") as finalize,
            ):
                save_conversion_result(
                    item,
                    result,
                    conversion_seconds=1.5,
                    outcome="partial_success",
                    args=args,
                    worker_results=worker_results,
                )

            finalize.assert_not_called()
            saved = json.loads(
                (output_folder / "worker_result.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(saved["status"], "partial_success")
            self.assertEqual(saved["conversion_errors"], result.errors)


if __name__ == "__main__":
    unittest.main()
