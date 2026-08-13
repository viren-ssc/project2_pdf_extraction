"""Focused tests for balanced WARC corpus safety and resume behavior."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


MODULE_PATH = Path(__file__).with_name("collect_balanced_pdf_corpus.py")
SPEC = importlib.util.spec_from_file_location("balanced_collector", MODULE_PATH)
assert SPEC and SPEC.loader
collector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collector)


class BalancedCollectorTests(unittest.TestCase):
    """Exercise state handling without reading production WARC archives."""

    def test_output_cannot_overlap_archive(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_root = root / "archive"
            archive_root.mkdir()

            with self.assertRaises(ValueError):
                collector.prepare_output_root(
                    archive_root / "generated",
                    [archive_root.resolve()],
                )

    def test_checkpoint_verifies_hash_and_unique_counts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            pdf_folder = root / "pdfs"
            pdf_folder.mkdir()
            payload = b"%PDF-1.4\ncontrolled fixture"
            digest = hashlib.sha256(payload).hexdigest()
            (pdf_folder / f"{digest}.pdf").write_bytes(payload)
            manifest_path = root / "manifest.jsonl"
            entry = {
                "archive_label": "one",
                "warc_path": "/read-only/archive/example.warc.gz",
                "sha256": digest,
            }
            manifest_path.write_text(
                json.dumps(entry) + "\n" + json.dumps(entry) + "\n",
                encoding="utf-8",
            )

            hashes, archive_counts, warc_counts = collector.load_checkpoint(
                manifest_path,
                pdf_folder,
                {"one"},
            )

            self.assertEqual(hashes, {digest})
            self.assertEqual(archive_counts, {"one": 1})
            self.assertEqual(
                warc_counts,
                {"/read-only/archive/example.warc.gz": 1},
            )

    def test_checkpoint_rejects_modified_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            pdf_folder = root / "pdfs"
            pdf_folder.mkdir()
            original = b"%PDF-1.4\noriginal"
            digest = hashlib.sha256(original).hexdigest()
            (pdf_folder / f"{digest}.pdf").write_bytes(b"modified")
            manifest_path = root / "manifest.jsonl"
            manifest_path.write_text(
                json.dumps(
                    {
                        "archive_label": "one",
                        "warc_path": "/archive/example.warc.gz",
                        "sha256": digest,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                collector.load_checkpoint(
                    manifest_path,
                    pdf_folder,
                    {"one"},
                )

    def test_candidate_reader_enforces_size_limit(self) -> None:
        class Headers:
            def get_header(self, name: str) -> str:
                values = {
                    "WARC-Target-URI": "https://example.test/report.pdf",
                    "WARC-Identified-Payload-Type": "application/pdf",
                }
                return values.get(name, "")

        class Record:
            rec_headers = Headers()
            http_headers = None

            def content_stream(self) -> io.BytesIO:
                return io.BytesIO(b"%PDF-1.4\n" + (b"x" * 100))

        payload, status = collector.read_pdf_candidate(Record(), 20)

        self.assertIsNone(payload)
        self.assertEqual(status, "payload_too_large")

    def test_source_read_error_has_dedicated_type(self) -> None:
        warc_path = Path("missing.warc.gz")

        with mock.patch.object(
            Path,
            "open",
            side_effect=OSError("controlled read failure"),
        ):
            with self.assertRaises(collector.WarcReadError):
                list(
                    collector.iter_warc_records(
                        warc_path,
                        archive_iterator_factory=lambda stream: (),
                    )
                )

    def test_payload_read_error_has_dedicated_type(self) -> None:
        class BrokenStream:
            def read(self, size: int) -> bytes:
                raise OSError("controlled payload failure")

        class Record:
            def content_stream(self) -> BrokenStream:
                return BrokenStream()

        with self.assertRaises(collector.WarcReadError):
            collector.read_pdf_candidate(Record(), 1024)

    def test_output_error_is_not_treated_as_warc_read_error(self) -> None:
        class Headers:
            def get_header(self, name: str) -> str:
                values = {
                    "WARC-Target-URI": "https://example.test/report.pdf",
                    "WARC-Record-ID": "<urn:uuid:controlled>",
                    "WARC-Identified-Payload-Type": "application/pdf",
                }
                return values.get(name, "")

        class Record:
            rec_type = "response"
            rec_headers = Headers()
            http_headers = None

            def content_stream(self) -> io.BytesIO:
                return io.BytesIO(b"%PDF-1.4\ncontrolled")

        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_folder = Path(temporary_directory)
            with (
                mock.patch.object(
                    collector,
                    "iter_warc_records",
                    return_value=iter([Record()]),
                ),
                mock.patch.object(
                    collector,
                    "valid_pdf",
                    return_value=(True, 1, ""),
                ),
                mock.patch.object(
                    collector,
                    "save_pdf_atomically",
                    side_effect=OSError("controlled output failure"),
                ),
            ):
                with self.assertRaises(OSError):
                    collector.collect_from_warc(
                        warc_path=Path("source.warc.gz"),
                        archive_label="one",
                        quota=1,
                        max_per_warc=1,
                        maximum_bytes=1024,
                        pdf_folder=pdf_folder,
                        manifest=io.BytesIO(),
                        hashes=set(),
                        archive_counts={},
                        warc_counts={},
                    )


if __name__ == "__main__":
    unittest.main()
