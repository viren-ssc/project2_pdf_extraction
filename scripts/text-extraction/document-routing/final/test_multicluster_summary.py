"""Tests for multi-cluster experiment reporting."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock


SCRIPT_PATH = Path(__file__).with_name("summarize_multicluster_experiment.py")
SPEC = importlib.util.spec_from_file_location("multicluster_summary", SCRIPT_PATH)
assert SPEC and SPEC.loader
SUMMARY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUMMARY)


class MulticlusterSummaryTests(unittest.TestCase):
    """Verify partial and sparse experiment summaries."""

    def make_experiment(self, root: Path, run_count: int) -> tuple[Path, list[Path]]:
        """Create the minimum shared-marker report structure."""

        experiment = root / "experiment"
        experiment.mkdir()
        for folder in (
            "cpu-status",
            "cpu-timing",
            "gpu-status",
            "gpu-timing",
            "final-status",
            "final-timing",
        ):
            (experiment / folder).mkdir()

        run_folders = []
        for index in range(1, run_count + 1):
            run_folder = root / f"run_{index}"
            run_folder.mkdir()
            run_folders.append(run_folder)

        (experiment / "run_folders.txt").write_text(
            "".join(f"{folder}\n" for folder in run_folders),
            encoding="utf-8",
        )
        return experiment, run_folders

    def test_all_cpu_failed_uses_cpu_makespan(self) -> None:
        """An all-failed run must not report a zero-second experiment."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder)
            experiment, _ = self.make_experiment(root, 2)
            (experiment / "successful_run_folders.txt").write_text(
                "", encoding="utf-8"
            )

            for index, ended in ((1, 110), (2, 120)):
                (experiment / "cpu-status" / f"{index:06d}.status").write_text(
                    "failed\n", encoding="utf-8"
                )
                (experiment / "cpu-timing" / f"{index:06d}.tsv").write_text(
                    f"{index}\tgpsc5\tnode\tjob\t100\t{ended}\tfailed\n",
                    encoding="utf-8",
                )

            with mock.patch.object(SUMMARY.time, "time", return_value=200):
                result = SUMMARY.summarize(argparse.Namespace(
                    experiment_root=experiment,
                    run_folder_list=experiment / "run_folders.txt",
                    original_records=3,
                    submitted_epoch=100,
                    partial=True,
                ))

            self.assertEqual(result["valid_pdfs"], 2)
            self.assertEqual(result["excluded_records"], 1)
            self.assertEqual(result["cpu_successes"], 0)
            self.assertEqual(result["makespan_seconds"], 100)
            self.assertTrue(result["partial_report"])

    def test_sparse_success_maps_finalize_timing(self) -> None:
        """Finalize positions follow the compact successful-run list."""

        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder)
            experiment, runs = self.make_experiment(root, 2)
            (experiment / "successful_run_folders.txt").write_text(
                f"{runs[1]}\n", encoding="utf-8"
            )
            (experiment / "cpu-status" / "000001.status").write_text(
                "failed\n", encoding="utf-8"
            )
            (experiment / "cpu-status" / "000002.status").write_text(
                "success\n", encoding="utf-8"
            )
            (experiment / "final-status" / "000001.status").write_text(
                "success\n", encoding="utf-8"
            )
            (experiment / "final-timing" / "000001.tsv").write_text(
                "1\tgpsc8\tnode8\t88\t130\t140\tsuccess\n",
                encoding="utf-8",
            )
            (runs[1] / "run_summary.json").write_text(
                json.dumps({"pipeline_complete": True, "pages": 4}),
                encoding="utf-8",
            )

            SUMMARY.summarize(argparse.Namespace(
                experiment_root=experiment,
                run_folder_list=experiment / "run_folders.txt",
                original_records=2,
                submitted_epoch=100,
                partial=False,
            ))
            with (experiment / "multicluster_documents.csv").open(
                encoding="utf-8", newline=""
            ) as source:
                rows = list(csv.DictReader(source))

            self.assertEqual(rows[0]["final_status"], "missing")
            self.assertEqual(rows[1]["final_status"], "success")
            self.assertEqual(rows[1]["final_cluster"], "gpsc8")
            self.assertEqual(rows[1]["end_to_end_seconds"], "40")


if __name__ == "__main__":
    unittest.main()
