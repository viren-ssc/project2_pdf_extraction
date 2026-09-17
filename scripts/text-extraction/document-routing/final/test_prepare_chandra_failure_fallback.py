"""Tests for the explicit Chandra fallback run preparer."""

from __future__ import annotations

import json
import os
import shutil
import sys
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path


SCRIPT_FOLDER = Path(__file__).resolve().parent
if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

import ocr_routing as ROUTING  # noqa: E402
import prepare_chandra_failure_fallback as FALLBACK  # noqa: E402


@contextmanager
def test_directory():
    root = SCRIPT_FOLDER / f".fallback-preparer-test-{uuid.uuid4().hex}"
    root.mkdir()
    try:
        yield root.resolve()
    finally:
        shutil.rmtree(root, ignore_errors=True)


class ChandraFailureFallbackTests(unittest.TestCase):
    def test_nonblank_pages_become_tasks_and_blank_pages_remain_audited(self) -> None:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz

        with test_directory() as root:
            pdf_path = root / "input.pdf"
            document = fitz.open()
            page = document.new_page()
            page.insert_text((72, 72), "Government of Canada")
            document.new_page()
            document.save(pdf_path)
            document.close()

            run = root / "fallback-run"
            result = FALLBACK.prepare_fallback(pdf_path, run, "doc-1")
            manifest = json.loads(
                (run / "routing_manifest.json").read_text(encoding="utf-8")
            )
            tasks = [
                json.loads(line)
                for line in (run / "chandra_tasks.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line
            ]

            self.assertEqual(result, {"document_id": "doc-1", "page_count": 2, "task_count": 1})
            self.assertEqual(manifest["fallback_type"], "chandra_failure")
            if os.name == "posix":
                self.assertEqual(run.stat().st_mode & 0o777, 0o700)
            self.assertEqual(manifest["pages"][1]["routes"], ["chandra_failure_fallback_blank"])
            self.assertEqual(len(tasks), 1)
            ROUTING.validate_chandra_task(tasks[0], {run})
            self.assertEqual(list((run / "tables").glob("*.csv")), [])


if __name__ == "__main__":
    unittest.main()
