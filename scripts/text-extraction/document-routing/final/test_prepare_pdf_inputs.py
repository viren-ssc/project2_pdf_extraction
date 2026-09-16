"""Tests for direct-PDF auditing and safe ZIP recovery."""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import unittest
import uuid
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest import mock


SCRIPT_FOLDER = Path(__file__).resolve().parent
if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

import prepare_pdf_inputs as PREPARE  # noqa: E402


@contextmanager
def writable_temporary_directory():
    """Create a Windows-sandbox-compatible temporary test directory."""

    root = SCRIPT_FOLDER / f".prepare-inputs-test-{uuid.uuid4().hex}"
    root.mkdir()
    try:
        yield str(root)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def pdf_bytes(text: str = "test") -> bytes:
    import pymupdf

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    value = document.tobytes()
    document.close()
    return value


def scanned_pdf_bytes(page_count: int) -> bytes:
    import pymupdf

    document = pymupdf.open()
    for _ in range(page_count):
        document.new_page()
    value = document.tobytes()
    document.close()
    return value


class PreparePdfInputsTests(unittest.TestCase):
    def prepare(
        self,
        root: Path,
        records: list[str],
        limits: PREPARE.SafetyLimits | None = None,
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        manifest = root / "source.txt"
        manifest.write_text("\n".join(records) + "\n", encoding="utf-8")
        return PREPARE.prepare_inputs(
            manifest,
            root,
            root / "experiment" / "source_audit.jsonl",
            root / "experiment" / "documents.jsonl",
            root / "experiment" / "recovered",
            limits,
        )

    def test_direct_pdfs_accept_case_and_leading_bytes_and_deduplicate(self) -> None:
        with writable_temporary_directory() as folder:
            root = Path(folder)
            value = pdf_bytes("same content")
            (root / "UPPER.PDF").write_bytes(value)
            (root / "extensionless").write_bytes(b"leading\n" + value)
            (root / "duplicate.bin").write_bytes(value)

            audits, documents = self.prepare(
                root, ["UPPER.PDF", "extensionless", "duplicate.bin"]
            )

            self.assertEqual([item["classification"] for item in audits], [
                "direct_pdf", "direct_pdf", "direct_pdf"
            ])
            self.assertEqual(len(documents), 2)
            duplicate = next(
                item for item in documents if len(item["source_indices"]) == 2
            )
            self.assertEqual(duplicate["source_indices"], [0, 2])
            self.assertEqual(audits[1]["pdf_header_offset"], 8)
            recovered_root = (root / "experiment" / "recovered").resolve()
            for document in documents:
                effective = Path(str(document["effective_path"]))
                self.assertEqual(effective.parent, recovered_root)
                self.assertEqual(effective.name, f"{document['sha256']}.pdf")

            (root / "UPPER.PDF").write_bytes(pdf_bytes("changed later"))
            self.assertEqual(Path(duplicate["effective_path"]).read_bytes(), value)

    def test_direct_pdf_identity_comes_from_staged_bytes(self) -> None:
        with writable_temporary_directory() as folder:
            root = Path(folder)
            original = pdf_bytes("original")
            changed = pdf_bytes("changed while staging")
            (root / "source.pdf").write_bytes(original)

            def changing_copy(_source: Path, destination: Path) -> None:
                Path(destination).write_bytes(changed)

            with mock.patch.object(PREPARE.shutil, "copyfile", changing_copy):
                audits, documents = self.prepare(root, ["source.pdf"])

            self.assertEqual(audits[0]["classification"], "direct_pdf")
            self.assertEqual(len(documents), 1)
            recovered = Path(str(documents[0]["effective_path"]))
            self.assertEqual(recovered.read_bytes(), changed)
            self.assertEqual(documents[0]["sha256"], PREPARE.sha256_file(recovered))

    def test_bounded_resource_inspection_predicts_large_scanned_pdf(self) -> None:
        with writable_temporary_directory() as folder:
            root = Path(folder)
            (root / "scanned.pdf").write_bytes(scanned_pdf_bytes(120))

            _, documents = self.prepare(root, ["scanned.pdf"])

            inspection = documents[0]["resource_inspection"]
            recommendation = documents[0]["resource_recommendation"]
            self.assertEqual(inspection["page_count"], 120)
            self.assertEqual(inspection["sampled_page_count"], 32)
            self.assertEqual(inspection["estimated_scanned_page_count"], 120)
            self.assertEqual(recommendation["recommended_profile"]["memory_gb"], 28)
            self.assertEqual(
                recommendation["recommended_profile"]["walltime_seconds"], 7200
            )

    def test_resource_inspection_failure_keeps_document_at_baseline(self) -> None:
        with writable_temporary_directory() as folder:
            root = Path(folder)
            (root / "one.pdf").write_bytes(pdf_bytes())

            with mock.patch.object(
                PREPARE,
                "inspect_resource_features",
                side_effect=RuntimeError("inspection failed"),
            ):
                _, documents = self.prepare(root, ["one.pdf"])

            self.assertEqual(documents[0]["resource_inspection"]["status"], "failed")
            self.assertIn(
                "RuntimeError: inspection failed",
                documents[0]["resource_inspection"]["error"],
            )
            self.assertEqual(
                documents[0]["resource_recommendation"]["recommended_profile"],
                {"cpus": 1, "memory_gb": 7, "walltime_seconds": 3600},
            )

    def test_zip_recovers_all_pdf_members_and_preserves_relationships(self) -> None:
        with writable_temporary_directory() as folder:
            root = Path(folder)
            first = pdf_bytes("first")
            second = pdf_bytes("second")
            with zipfile.ZipFile(root / "payload.dat", "w") as archive:
                archive.writestr("first.PDF", first)
                archive.writestr("folder/extensionless", second)
                archive.writestr("duplicate.pdf", first)
                archive.writestr("notes.txt", "not a pdf")

            audits, documents = self.prepare(root, ["payload.dat"])

            self.assertEqual(audits[0]["classification"], "zip_container")
            self.assertEqual(len(documents), 2)
            self.assertEqual(
                sum(member["classification"] == "pdf" for member in audits[0]["members"]),
                3,
            )
            duplicate = next(
                item for item in documents if len(item["archive_member_names"]) == 2
            )
            self.assertEqual(
                duplicate["archive_member_names"],
                ["first.PDF", "duplicate.pdf"],
            )
            for item in documents:
                self.assertTrue(Path(str(item["effective_path"])).is_file())
                self.assertEqual(Path(str(item["effective_path"])).suffix, ".pdf")

    def test_zip_rejects_nested_links_directories_and_unsafe_paths(self) -> None:
        with writable_temporary_directory() as folder:
            root = Path(folder)
            nested_buffer = root / "nested.zip"
            with zipfile.ZipFile(nested_buffer, "w") as nested:
                nested.writestr("inside.pdf", pdf_bytes())
            link = zipfile.ZipInfo("link.pdf")
            link.create_system = 3
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            with zipfile.ZipFile(root / "unsafe.zip", "w") as archive:
                archive.writestr("folder/", b"")
                archive.writestr("../escape.pdf", pdf_bytes())
                archive.writestr(link, "target.pdf")
                archive.writestr("nested.bin", nested_buffer.read_bytes())

            audits, documents = self.prepare(root, ["unsafe.zip"])
            reasons = {member["reason"] for member in audits[0]["members"]}

            self.assertEqual(documents, [])
            self.assertEqual(
                reasons,
                {"directory", "unsafe_member_path", "link", "nested_archive"},
            )
            self.assertEqual(audits[0]["reason"], "zip_without_valid_pdfs")

    def test_zip_rejects_non_regular_unix_members(self) -> None:
        with writable_temporary_directory() as folder:
            root = Path(folder)
            fifo = zipfile.ZipInfo("pipe")
            fifo.create_system = 3
            fifo.external_attr = (stat.S_IFIFO | 0o600) << 16
            with zipfile.ZipFile(root / "special.zip", "w") as archive:
                archive.writestr(fifo, b"not a regular file")

            audits, documents = self.prepare(root, ["special.zip"])

            self.assertEqual(documents, [])
            self.assertEqual(
                audits[0]["members"][0]["reason"], "non_regular_member"
            )

    def test_archive_safety_limits_are_checked_before_expansion(self) -> None:
        with writable_temporary_directory() as folder:
            root = Path(folder)
            with zipfile.ZipFile(
                root / "bomb.zip", "w", compression=zipfile.ZIP_DEFLATED
            ) as archive:
                archive.writestr("bomb.bin", b"A" * 20_000)
            limits = PREPARE.SafetyLimits(
                max_member_bytes=50_000,
                max_total_bytes=50_000,
                max_members=10,
                max_compression_ratio=2.0,
            )
            audits, documents = self.prepare(root, ["bomb.zip"], limits)

            self.assertEqual(documents, [])
            self.assertEqual(
                audits[0]["members"][0]["reason"], "compression_ratio_limit"
            )

        with writable_temporary_directory() as folder:
            root = Path(folder)
            with zipfile.ZipFile(root / "large.zip", "w") as archive:
                archive.writestr("large.pdf", pdf_bytes())
            audits, _ = self.prepare(
                root,
                ["large.zip"],
                PREPARE.SafetyLimits(
                    max_member_bytes=10,
                    max_total_bytes=100_000,
                    max_members=10,
                    max_compression_ratio=1000.0,
                ),
            )
            self.assertEqual(audits[0]["members"][0]["reason"], "member_size_limit")

    def test_member_and_total_count_limits_reject_whole_archive(self) -> None:
        with writable_temporary_directory() as folder:
            root = Path(folder)
            with zipfile.ZipFile(root / "many.zip", "w") as archive:
                archive.writestr("one", "1")
                archive.writestr("two", "2")
            audits, _ = self.prepare(
                root,
                ["many.zip"],
                PREPARE.SafetyLimits(max_members=1),
            )
            self.assertEqual(audits[0]["reason"], "zip_member_limit")

        with writable_temporary_directory() as folder:
            root = Path(folder)
            with zipfile.ZipFile(root / "total.zip", "w") as archive:
                archive.writestr("one", b"1" * 20)
            audits, _ = self.prepare(
                root,
                ["total.zip"],
                PREPARE.SafetyLimits(max_total_bytes=10),
            )
            self.assertEqual(audits[0]["reason"], "zip_total_uncompressed_limit")

    def test_missing_corrupt_and_archive_without_pdfs_are_audited(self) -> None:
        with writable_temporary_directory() as folder:
            root = Path(folder)
            (root / "corrupt.zip").write_bytes(b"PK\x03\x04broken")
            with zipfile.ZipFile(root / "empty-content.zip", "w") as archive:
                archive.writestr("readme.txt", "hello")
            (root / "not-pdf.dat").write_text("text", encoding="utf-8")

            audits, documents = self.prepare(
                root,
                ["missing.pdf", "corrupt.zip", "empty-content.zip", "not-pdf.dat"],
            )

            self.assertEqual(documents, [])
            self.assertEqual(
                [item["reason"] for item in audits],
                [
                    "missing_file",
                    "corrupt_zip:BadZipFile",
                    "zip_without_valid_pdfs",
                    "unsupported_payload_signature",
                ],
            )

    def test_blank_source_record_is_not_dropped(self) -> None:
        with writable_temporary_directory() as folder:
            root = Path(folder)

            audits, documents = self.prepare(root, [""])

            self.assertEqual(documents, [])
            self.assertEqual(len(audits), 1)
            self.assertEqual(audits[0]["reason"], "empty_source_record")

    def test_encrypted_member_is_rejected_without_reading(self) -> None:
        with writable_temporary_directory() as folder:
            root = Path(folder)
            archive_path = root / "encrypted.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("secret.pdf", pdf_bytes())

            value = bytearray(archive_path.read_bytes())
            local = value.find(b"PK\x03\x04")
            central = value.find(b"PK\x01\x02")
            self.assertGreaterEqual(local, 0)
            self.assertGreaterEqual(central, 0)
            for offset in (local + 6, central + 8):
                flags = int.from_bytes(value[offset:offset + 2], "little") | 1
                value[offset:offset + 2] = flags.to_bytes(2, "little")
            archive_path.write_bytes(value)

            audits, documents = self.prepare(root, ["encrypted.zip"])

            self.assertEqual(documents, [])
            self.assertEqual(audits[0]["members"][0]["reason"], "encrypted_member")

    def test_published_manifests_are_jsonl_and_cannot_be_overwritten(self) -> None:
        with writable_temporary_directory() as folder:
            root = Path(folder)
            (root / "one.pdf").write_bytes(pdf_bytes())
            audits, documents = self.prepare(root, ["one.pdf"])
            audit_path = root / "experiment" / "source_audit.jsonl"
            document_path = root / "experiment" / "documents.jsonl"

            self.assertEqual(json.loads(audit_path.read_text(encoding="utf-8")), audits[0])
            self.assertEqual(
                json.loads(document_path.read_text(encoding="utf-8")), documents[0]
            )
            with self.assertRaises(FileExistsError):
                self.prepare(root, ["one.pdf"])


if __name__ == "__main__":
    unittest.main()
