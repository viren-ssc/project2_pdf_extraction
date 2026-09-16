"""Tests for persistent Docling converter experiment behavior."""

from __future__ import annotations

import json
import shutil
import sys
import unittest
import uuid
from pathlib import Path


SCRIPT_FOLDER = Path(__file__).resolve().parent
if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

import docling_worker_experiment as EXPERIMENT  # noqa: E402


class DoclingWorkerExperimentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = SCRIPT_FOLDER / f".docling-worker-test-{uuid.uuid4().hex}"
        self.root.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def jobs(self) -> list[dict[str, str]]:
        jobs = []
        for index, scanned in enumerate((False, False, True), 1):
            pdf = self.root / f"{index}.pdf"
            pdf.write_bytes(b"%PDF-test")
            inspection = self.root / f"{index}.json"
            inspection.write_text(
                json.dumps({"document_is_scanned_candidate": scanned}),
                encoding="utf-8",
            )
            jobs.append({"pdf": str(pdf), "inspection_json": str(inspection)})
        return jobs

    def test_persistent_mode_caches_one_converter_per_scan_mode(self) -> None:
        created = []
        extracted = []

        def factory(_languages, scan_mode, _timeout):
            converter = object()
            created.append((scan_mode, converter))
            return converter

        result = EXPERIMENT.run_experiment(
            self.jobs(),
            self.root / "persistent",
            "persistent",
            ["eng", "fra"],
            600,
            converter_factory=factory,
            extractor=lambda **values: extracted.append(values["converter"]),
        )

        self.assertEqual(result["converter_initializations"], 2)
        self.assertIs(extracted[0], extracted[1])
        self.assertIsNot(extracted[1], extracted[2])

    def test_cold_mode_initializes_every_document(self) -> None:
        result = EXPERIMENT.run_experiment(
            self.jobs(),
            self.root / "cold",
            "cold",
            ["eng", "fra"],
            600,
            converter_factory=lambda *_: object(),
            extractor=lambda **_: None,
        )

        self.assertEqual(result["converter_initializations"], 3)
        self.assertTrue(all(not item["converter_reused"] for item in result["results"]))


if __name__ == "__main__":
    unittest.main()