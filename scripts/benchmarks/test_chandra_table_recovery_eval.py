"""Tests for the expanded Chandra table-recovery evaluation tooling."""

from __future__ import annotations

import importlib.util
import json
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock


SCRIPT = Path(__file__).with_name("chandra_table_recovery_eval.py")
SPEC = importlib.util.spec_from_file_location("chandra_table_recovery_eval", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load evaluation module: {SCRIPT}")
EVAL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVAL)


def record(index: int, *, status: str = "poor", document: int | None = None,
           family: str | None = None, template: str | None = None,
           tags: tuple[str, ...] = (), content: str | None = None) -> dict:
    document = index if document is None else document
    return {
        "identity_sha256": f"id{index:04d}", "document_sha256": f"doc{document:04d}",
        "run": f"/runs/{document}", "table_id": f"t{index}", "page_number": 1,
        "page_table_number": 1, "status": status, "shape": [3, 3],
        "tags": sorted({f"quality:{status}", *tags}),
        "family": family or f"doc:{document}", "template": template,
        "content": content or f"c{index}",
    }


def synthetic_inventory() -> list[dict]:
    records = []
    for index in range(300):
        status = ("poor", "uncertain", "accept", "accept")[index % 4]
        records.append(record(
            index, status=status, document=index // 3, family=f"fam{index // 9}",
            template=f"tpl{index % 40}" if index % 5 else None,
            tags=tuple(tag for tag, every in (
                ("scan:scanned", 7), ("rotation:rotated", 11), ("page:multi_table", 5),
                ("page:form_adjacent", 13), ("struct:money_percent", 6),
                ("reason:overlapping_cell_position", 8), ("struct:long_text_first_column", 9),
                ("struct:numeric_heavy", 3), ("struct:spans", 4),
            ) if index % every == 0),
        ))
    return records


class SelectionTests(unittest.TestCase):
    def test_selection_is_deterministic(self) -> None:
        first = EVAL.build_selection(synthetic_inventory(), "seed")
        second = EVAL.build_selection(list(reversed(synthetic_inventory())), "seed")
        self.assertEqual(first["cases"], second["cases"])
        self.assertNotEqual(
            [case["identity_sha256"] for case in first["cases"]],
            [case["identity_sha256"] for case in EVAL.build_selection(synthetic_inventory(), "other")["cases"]],
        )

    def test_caps_hold_across_all_sets(self) -> None:
        cases = EVAL.build_selection(synthetic_inventory(), "seed")["cases"]
        self.assertLessEqual(max(Counter(case["document_sha256"] for case in cases).values()), EVAL.MAX_PER_DOCUMENT)
        self.assertLessEqual(max(Counter(case["family"] for case in cases).values()), EVAL.MAX_PER_FAMILY)
        templates = Counter(case["template"] for case in cases if case["template"])
        self.assertLessEqual(max(templates.values()), EVAL.MAX_PER_TEMPLATE)
        self.assertEqual(len({case["identity_sha256"] for case in cases}), len(cases))

    def test_documents_are_used_once_before_a_second_table(self) -> None:
        pool = [record(index, document=index // 2) for index in range(20)]
        chosen = EVAL.select_set(pool, EVAL.DiversityLedger(), size=10, coverage_tags=(), coverage_target=0, seed="s")
        self.assertEqual(len({case["document_sha256"] for case in chosen}), 10)
        more = EVAL.select_set(pool, EVAL.DiversityLedger(), size=12, coverage_tags=(), coverage_target=0, seed="s")
        self.assertTrue(any("second_table_in_document" in case["selection_reason"] for case in more))

    def test_sets_are_drawn_from_the_right_quality(self) -> None:
        cases = EVAL.build_selection(synthetic_inventory(), "seed")["cases"]
        for case in cases:
            expected = {"accept"} if case["set"] == "control" else {"uncertain", "poor"}
            self.assertIn(case["status"], expected)

    def test_identical_content_is_deduplicated(self) -> None:
        pool = [record(1, content="same"), record(2, content="same"), record(3)]
        kept, dropped = EVAL.deduplicate(pool, "s")
        self.assertEqual(len(kept), 2)
        self.assertEqual(dropped, {"identical_content": 1})

    def test_coverage_prefers_under_represented_tags(self) -> None:
        pool = [record(index) for index in range(10)] + [record(99, tags=("rotation:rotated",))]
        chosen = EVAL.select_set(pool, EVAL.DiversityLedger(), size=1, coverage_tags=("rotation:rotated",), coverage_target=5, seed="s")
        self.assertEqual(chosen[0]["identity_sha256"], "id0099")
        self.assertTrue(chosen[0]["selection_reason"].startswith("coverage:rotation:rotated"))

    def test_every_case_has_a_descriptive_comparator_free_profile(self) -> None:
        cases = EVAL.build_selection(synthetic_inventory(), "seed")["cases"]
        for case in cases:
            profile = case["selection_profile"]
            self.assertTrue(profile.startswith(("poor", "uncertain", "accepted control")))
            self.assertNotIn("chandra", profile.casefold())
        pool = [record(1, tags=("scan:scanned", "struct:spans"))]
        chosen = EVAL.select_set(pool, EVAL.DiversityLedger(), size=1, coverage_tags=(), coverage_target=0, seed="s")
        self.assertEqual(chosen[0]["selection_profile"], "poor + scanned + spans; unique document and family")

    def test_selection_never_calls_the_comparator(self) -> None:
        import table_recovery

        with mock.patch.object(table_recovery.TableRecoveryComparator, "compare", side_effect=AssertionError("comparator used")):
            selection = EVAL.build_selection(synthetic_inventory(), "seed")
        self.assertFalse(selection["selection_uses_comparator"])


class FeatureTests(unittest.TestCase):
    def test_features_and_border_class(self) -> None:
        table = {
            "row_count": 3, "column_count": 2,
            "quality": {"status": "poor", "reasons": ["no_data_cells"], "signals": {}},
            "cells": [
                {"text": "Code", "row_start": 0, "column_start": 0, "is_column_header": True},
                {"text": "Cost", "row_start": 0, "column_start": 1, "is_column_header": True},
                {"text": "AB12", "row_start": 1, "column_start": 0},
                {"text": "$5", "row_start": 1, "column_start": 1},
            ],
        }
        tags = EVAL.table_features(table, {"rotation": 90, "widget_count": 2}, page_table_count=2, border="border:bordered")
        for tag in ("reason:no_data_cells", "rotation:rotated", "page:form_adjacent", "page:multi_table",
                    "struct:money_percent", "struct:identifier_heavy", "struct:small", "border:bordered"):
            self.assertIn(tag, tags)
        lines = [
            {"kind": "ruling", "orientation": "horizontal", "box": [0, y, 100, y]} for y in (0, 50, 100)
        ]
        self.assertEqual(EVAL.border_class(lines, [0, 0, 100, 100]), "border:rules_only")
        verticals = [{"kind": "ruling", "orientation": "vertical", "box": [x, 0, x, 100]} for x in (0, 100)]
        self.assertEqual(EVAL.border_class(lines + verticals, [0, 0, 100, 100]), "border:bordered")
        self.assertEqual(EVAL.border_class([], [0, 0, 100, 100]), "border:borderless")
        self.assertEqual(EVAL.border_class(None, [0, 0, 1, 1]), "border:unknown")


class InventoryWriteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.run_root = self.tmp / "runs"
        for name in ("r1", "r2", "r3"):
            (self.run_root / name).mkdir(parents=True)
            (self.run_root / name / "document.json").write_text("{}")
        self.eval_root = self.tmp / "eval"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp)

    def run_inventory(self, side_effect) -> None:
        args = mock.Mock(run_root=self.run_root, eval_root=self.eval_root)
        with mock.patch.object(EVAL, "inventory_run", side_effect=side_effect):
            EVAL.inventory(args)

    @staticmethod
    def fake_run(run: Path) -> list[dict]:
        index = int(run.name[1:])
        return [{**record(index, document=index), "run": str(run)}]

    def test_complete_scan_is_published_and_loadable(self) -> None:
        self.run_inventory(self.fake_run)
        records = EVAL.load_inventory(self.eval_root)
        self.assertEqual(len(records), 3)
        completion = json.loads((self.eval_root / "inventory_complete.json").read_text())
        self.assertEqual(completion["record_count"], 3)
        self.assertEqual(list(self.eval_root.glob(".inventory.jsonl.partial-*")), [])

    def test_interrupted_scan_keeps_known_good_inventory(self) -> None:
        self.run_inventory(self.fake_run)
        good = (self.eval_root / "inventory.jsonl").read_bytes()

        def interrupted(run: Path) -> list[dict]:
            if run.name == "r3":
                raise KeyboardInterrupt
            return self.fake_run(run)

        with self.assertRaises(KeyboardInterrupt):
            self.run_inventory(interrupted)
        self.assertEqual((self.eval_root / "inventory.jsonl").read_bytes(), good)
        self.assertEqual(len(EVAL.load_inventory(self.eval_root)), 3)
        self.assertEqual(list(self.eval_root.glob(".inventory.jsonl.partial-*")), [])

    def test_interrupted_first_scan_leaves_nothing_loadable(self) -> None:
        with self.assertRaises(KeyboardInterrupt):
            self.run_inventory(mock.Mock(side_effect=KeyboardInterrupt))
        self.assertFalse((self.eval_root / "inventory.jsonl").exists())
        with self.assertRaises(ValueError):
            EVAL.load_inventory(self.eval_root)

    def test_partial_file_without_completion_is_rejected(self) -> None:
        self.eval_root.mkdir()
        (self.eval_root / "inventory.jsonl").write_text(json.dumps(record(1)) + "\n")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            EVAL.load_inventory(self.eval_root)

    def test_truncated_inventory_fails_validation(self) -> None:
        self.run_inventory(self.fake_run)
        path = self.eval_root / "inventory.jsonl"
        path.write_text(path.read_text().splitlines()[0] + "\n")
        with self.assertRaisesRegex(ValueError, "completion says 3"):
            EVAL.load_inventory(self.eval_root)

    def test_empty_scan_is_not_published(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            self.run_inventory(lambda run: [])
        self.assertFalse((self.eval_root / "inventory.jsonl").exists())

    def test_failed_runs_are_recorded(self) -> None:
        def flaky(run: Path) -> list[dict]:
            if run.name == "r2":
                raise OSError("unreadable")
            return self.fake_run(run)

        self.run_inventory(flaky)
        completion = json.loads((self.eval_root / "inventory_complete.json").read_text())
        self.assertEqual(len(completion["failures"]), 1)
        self.assertEqual(completion["record_count"], 2)


class InferencePlanTests(unittest.TestCase):
    def test_reuse_is_matched_by_identity_and_requires_raw_output(self) -> None:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        prior = []
        for identity, has_raw in (("id0001", True), ("id0002", False), ("id9999", True)):
            folder = root / identity
            folder.mkdir()
            (folder / "result.json").write_text("{}")
            if has_raw:
                (folder / "raw.html").write_text("<table></table>")
            prior.append({"task": {"source_identity": {"identity_sha256": identity}, "output_folder": str(folder)}})
        (root / "cases.json").write_text(json.dumps({"cases": prior}))
        cases = [{**record(1), "set": "weak"}, {**record(2), "set": "weak"}, {**record(3), "set": "control"}]
        reusable = EVAL.reusable_outputs(cases, [root, root / "missing"])
        self.assertEqual(set(reusable), {"id0001"})
        plan = EVAL.inference_plan(cases, reusable)
        self.assertEqual(plan["need_new_chandra_inference"], 2)
        self.assertEqual(plan["new_by_set"], {"weak": 1, "control": 1})
        self.assertEqual(plan["minimum_expected_calls"], 2)
        self.assertEqual(plan["maximum_calls_single_queue_attempt"], 2 * plan["worker_max_attempts_per_task"])
        self.assertEqual(
            plan["maximum_calls_if_queue_retries"],
            2 * plan["worker_max_attempts_per_task"] * EVAL.QUEUE_MAX_ATTEMPTS,
        )


def table(text: str) -> dict:
    return {"row_count": 1, "column_count": 1, "cells": [{"text": text, "row_start": 0, "column_start": 0}]}


class BlindReviewTests(unittest.TestCase):
    def test_assignment_is_stable_and_balanced(self) -> None:
        key = b"k" * 32
        assignments = [EVAL.blind_assignment(key, f"id{index}") for index in range(400)]
        self.assertEqual(assignments[3], EVAL.blind_assignment(key, "id3"))
        share = sum(item["A"] == "chandra" for item in assignments) / len(assignments)
        self.assertTrue(0.4 < share < 0.6)

    def test_blind_case_does_not_leak_source_or_recommendation(self) -> None:
        markup = EVAL.render_blind_case("tok", b"png", table("left"), table("right")).casefold()
        for leak in ("chandra", "original", "tableformer", "recommend", "geometry", "id0"):
            self.assertNotIn(leak, markup)
        self.assertIn("candidate a", markup)
        self.assertEqual(EVAL.render_table_html(table("x")).count("<td"), 1)

    def test_single_and_multi_table_candidates_use_identical_part_labels(self) -> None:
        single = EVAL.render_candidate(table("x"))
        multi = EVAL.render_candidate([table("x"), table("y")])
        self.assertIn("<p class=part>Table 1</p>", single)
        self.assertTrue(multi.startswith(single))

    def test_cases_without_a_candidate_are_not_blind_reviewed(self) -> None:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        image = root / "crop.png"
        image.write_bytes(b"png")

        def case(identity: str) -> dict:
            return {"set": "weak", "task": {"image": str(image), "source_identity": {"identity_sha256": identity}}}

        (root / "cases.json").write_text(json.dumps({"cases": [case("good"), case("bad")]}))

        def replay(item: dict) -> dict:
            good = item["task"]["source_identity"]["identity_sha256"] == "good"
            return {
                "replay": {
                    "original": table("orig"),
                    "inference": {"inference_status": "success"},
                    "replayed": {"table_parse": {"status": "single_table" if good else "no_table_output"}},
                },
                "chandra_view": table("cand") if good else None,
            }

        with mock.patch.object(EVAL, "replay_candidates", side_effect=replay):
            EVAL.review_bundle(mock.Mock(eval_root=root, batch_size=25))
        pages = "".join(page.read_text() for page in (root / "review" / "blind").glob("*.html"))
        self.assertNotIn("[no table produced]", pages)
        self.assertEqual(pages.count("<section data-token"), 1)
        mapping = json.loads((root / "private" / "blinding_map.json").read_text())
        self.assertEqual([entry["identity_sha256"] for entry in mapping.values()], ["good"])
        skipped = json.loads((root / "review" / "not_reviewable.json").read_text())["cases"]
        self.assertEqual(skipped, [{"identity_sha256": "bad", "set": "weak", "reason": "parser:no_table_output"}])

    def test_import_maps_blind_choice_to_source(self) -> None:
        mapping = {"tok": {"identity_sha256": "id1", "set": "weak", "A": "chandra", "B": "original", "candidate_sha256": "h"}}
        labels = {"labels": {}}
        EVAL.import_judgments(labels, [{"token": "tok", "choice": "A_better"}], mapping)
        self.assertEqual(labels["labels"]["id1"]["human_preference"], "chandra_better")
        EVAL.import_judgments(labels, [{"token": "tok", "choice": "B_better"}], mapping)
        self.assertEqual(labels["labels"]["id1"]["human_preference"], "original_better")
        with self.assertRaises(ValueError):
            EVAL.import_judgments(labels, [{"token": "tok", "choice": "chandra"}], mapping)

    def test_attribution_requires_prior_blind_judgment(self) -> None:
        with self.assertRaises(ValueError):
            EVAL.import_attribution({"labels": {}}, [{"identity_sha256": "id1", "raw_model_quality": "good", "downstream_failure_stage": "none"}])


class MetricTests(unittest.TestCase):
    def test_decisions(self) -> None:
        self.assertEqual(EVAL.decision("chandra", "chandra_better"), "true_accept")
        for human in ("original_better", "equivalent", "both_wrong", "not_a_table"):
            self.assertEqual(EVAL.decision("chandra", human), "false_accept")
            self.assertEqual(EVAL.decision("original", human), "true_reject")
        self.assertEqual(EVAL.decision("original", "chandra_better"), "false_reject")
        self.assertIsNone(EVAL.decision("chandra", "cannot_determine"))
        self.assertIsNone(EVAL.decision("chandra", None))

    def test_group_metrics_and_safety_gate(self) -> None:
        def row(identity, group, geometry):
            return {"identity_sha256": identity, "set": group, "tags": ["scan:digital"],
                    "inference_status": "success", "table_parse": "single_table",
                    "default": {"recommendation": "original"}, "geometry": {"recommendation": geometry}}
        rows = [row("a", "weak", "chandra"), row("b", "weak", "original"), row("c", "weak", "chandra"), row("d", "control", "original")]
        labels = {"a": {"human_preference": "chandra_better"}, "b": {"human_preference": "chandra_better"},
                  "c": {"human_preference": "equivalent"}}
        result = EVAL.compute_metrics(rows, labels)
        weak = result["geometry"]["weak"]
        self.assertEqual((weak["true_accepts"], weak["false_accepts"], weak["false_rejects"]), (1, 1, 1))
        self.assertEqual(weak["recovery_precision"], 0.5)
        self.assertEqual(result["geometry"]["control"]["excluded_unlabeled_or_undetermined"], 1)
        self.assertFalse(result["safety_gate_zero_false_accepts"])
        self.assertTrue(result["geometry_breakdown"]["weak"]["scan:digital"]["small_sample"])


if __name__ == "__main__":
    unittest.main()
