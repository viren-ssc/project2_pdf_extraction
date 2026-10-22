"""Tests for bounded Chandra service requests and result preservation."""

from __future__ import annotations

import sys
import shutil
import types
import unittest
import urllib.error
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from PIL import Image


SCRIPT_FOLDER = Path(__file__).resolve().parent
if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

import chandra_worker as WORKER  # noqa: E402
import ocr_routing as ROUTING  # noqa: E402


@contextmanager
def test_directory():
    root = SCRIPT_FOLDER / f".chandra-worker-test-{uuid.uuid4().hex}"
    root.mkdir()
    try:
        yield root.resolve()
    finally:
        shutil.rmtree(root, ignore_errors=True)


class ChandraWorkerTests(unittest.TestCase):
    def test_http_retryability_distinguishes_client_and_server_errors(self) -> None:
        client_error = urllib.error.HTTPError(
            "http://localhost", 400, "bad request", {}, None
        )
        server_error = urllib.error.HTTPError(
            "http://localhost", 503, "unavailable", {}, None
        )
        self.assertFalse(WORKER.request_failure_is_retryable(client_error))
        self.assertTrue(WORKER.request_failure_is_retryable(server_error))

    def make_task(self, run: Path) -> dict[str, object]:
        (run / "source.pdf").write_bytes(b"pdf")
        image = run / "page.png"
        image.write_bytes(b"png")
        return {
            "schema_version": ROUTING.CHANDRA_TASK_SCHEMA_VERSION,
            "task_type": "chandra_ocr",
            "source_run_folder": str(run),
            "source_pdf": str(run / "source.pdf"),
            "page_number": 1,
            "image": str(image),
            "output_folder": str(run / "chandra" / "page_001"),
            "prompt_name": "ocr_layout",
            "prompt_version": WORKER.CHANDRA_PROMPT_VERSION,
            "dpi": 200,
            "max_tokens": 12_384,
            "temperature": 0,
            "top_p": 0.1,
            "priority": "hard_failure",
            "route_class": "printed_scan",
            "expected_language": "unknown",
            "formula_region_hints": [],
        }

    def test_prepare_image_bounds_pixels_and_records_provenance(self) -> None:
        with test_directory() as run:
            task = self.make_task(run)
            Image.new("RGB", (200, 100), "white").save(task["image"])
            fake_util = types.SimpleNamespace(scale_to_fit=lambda image: image)
            with mock.patch.dict(
                sys.modules, {"chandra.model.util": fake_util}
            ), mock.patch.object(
                WORKER, "CHANDRA_MAX_INPUT_PIXELS", 5_000
            ), mock.patch.object(
                WORKER, "CHANDRA_MAX_INPUT_EDGE", 1_000
            ):
                image_bytes, provenance = WORKER.prepare_image(task)

            self.assertGreater(len(image_bytes), 0)
            self.assertEqual(provenance["source_decoded_pixels"], 20_000)
            self.assertLessEqual(provenance["input_decoded_pixels"], 5_000)
            self.assertTrue(provenance["image_resized"])
            self.assertTrue(
                provenance["resize_policy"]["preserve_aspect_ratio"]
            )

    def test_prepare_image_rejects_source_above_hard_pixel_limit(self) -> None:
        with test_directory() as run:
            task = self.make_task(run)
            Image.new("RGB", (20, 20), "white").save(task["image"])
            fake_util = types.SimpleNamespace(scale_to_fit=lambda image: image)
            with mock.patch.dict(
                sys.modules, {"chandra.model.util": fake_util}
            ), mock.patch.object(
                WORKER, "CHANDRA_MAX_SOURCE_PIXELS", 399
            ):
                with self.assertRaisesRegex(ValueError, "pixel limit"):
                    WORKER.prepare_image(task)

    def test_math_and_layout_records_preserve_latex(self) -> None:
        raw = (
            '<div data-label="Equation-Block" data-bbox="55,72,237,87">'
            '<span>Energy</span><br>'
            '<math display="block">\\frac{é}{\\alpha_1}</math></div>'
        )
        dimensions = {"source_width": 1700, "source_height": 2200}
        blocks = WORKER.parse_layout_blocks(
            raw, dimensions
        )
        equations = WORKER.extract_equations(raw, 2, "chandra-2", "raw.html")
        WORKER.attach_equation_bounding_boxes(equations, blocks, dimensions)
        markdown = WORKER.ensure_equations_in_markdown("Text", equations)
        self.assertIn(
            [0.055, 0.072, 0.237, 0.087],
            [block["bounding_box"] for block in blocks],
        )
        self.assertEqual(equations[0]["latex"], r"\frac{é}{\alpha_1}")
        self.assertEqual(
            equations[0]["bounding_box"],
            [0.055, 0.072, 0.237, 0.087],
        )
        self.assertIn(r"\[ \frac{é}{\alpha_1} \]", markdown)

    def test_duplicate_equations_require_duplicate_canonical_segments(self) -> None:
        equations = [
            {"latex": "x+1", "inline_or_display": "inline"},
            {"latex": "x+1", "inline_or_display": "inline"},
        ]
        rendered = WORKER.ensure_equations_in_markdown(
            "Plain x+1 and one equation \\( x+1 \\).",
            equations,
        )
        self.assertEqual(rendered.count("\\( x+1 \\)"), 2)

    def test_formula_task_without_math_retains_readable_text(self) -> None:
        with test_directory() as run:
            task = self.make_task(run)
            task["route_class"] = "formula_page"
            task["formula_region_hints"] = [{"bounding_box": [0, 0, 1, 1]}]

            with mock.patch.object(
                WORKER,
                "load_packaged_ocr_layout_prompt",
                return_value="packaged prompt",
            ), mock.patch.object(
                WORKER,
                "prepare_image",
                return_value=(b"png", {"input_width": 1, "input_height": 1}),
            ), mock.patch.dict(
                sys.modules,
                {"chandra.output": types.SimpleNamespace(parse_markdown=lambda value: value)},
            ):
                result = WORKER.process_task(
                    task,
                    {run},
                    endpoint="http://localhost/v1/chat/completions",
                    model_id="chandra",
                    sender=lambda *args: {
                        "choices": [{
                            "message": {"content": "Prose without math."},
                            "finish_reason": "stop",
                        }],
                    },
                )

            self.assertEqual(result["status"], "success")
            self.assertFalse(result["retryable"])
            self.assertEqual(result["parsed_markdown"], "Prose without math.")
            self.assertFalse(result["output_validation"]["formula_regions_satisfied"])
            self.assertEqual(
                result["output_validation"]["formula_capture_status"],
                "not_detected",
            )
            self.assertEqual(len(result["attempts"]), 1)
            self.assertTrue(all(attempt["raw_response"] for attempt in result["attempts"]))

    def test_formula_task_with_whitespace_math_retains_readable_text(self) -> None:
        with test_directory() as run:
            task = self.make_task(run)
            task["route_class"] = "formula_page"

            with mock.patch.object(
                WORKER,
                "load_packaged_ocr_layout_prompt",
                return_value="packaged prompt",
            ), mock.patch.object(
                WORKER,
                "prepare_image",
                return_value=(b"png", {"input_width": 1, "input_height": 1}),
            ), mock.patch.dict(
                sys.modules,
                {"chandra.output": types.SimpleNamespace(parse_markdown=lambda value: value)},
            ):
                result = WORKER.process_task(
                    task,
                    {run},
                    endpoint="http://localhost/v1/chat/completions",
                    model_id="chandra",
                    sender=lambda *args: {
                        "choices": [{
                            "message": {"content": "<p>Prose</p><math> \n </math>"},
                            "finish_reason": "stop",
                        }],
                    },
                )

            self.assertEqual(result["status"], "success")
            self.assertFalse(result["retryable"])
            self.assertEqual(result["output_validation"]["equation_count"], 0)
            self.assertTrue(result["output_validation"]["formula_regions_satisfied"])
            self.assertEqual(
                result["output_validation"]["formula_capture_status"],
                "not_detected",
            )

    def test_generation_contract_and_success_metadata(self) -> None:
        with test_directory() as run:
            task = self.make_task(run)
            captured: list[dict[str, object]] = []

            def sender(
                url: str, payload: dict[str, object], timeout: float
            ) -> dict[str, object]:
                captured.append(payload)
                return {"choices": [{
                    "message": {"content": "# Name\nValue"},
                    "finish_reason": "stop",
                }]}

            with mock.patch.object(
                WORKER,
                "load_packaged_ocr_layout_prompt",
                return_value="packaged prompt",
            ), mock.patch.object(
                WORKER,
                "prepare_image",
                return_value=(b"png", {"input_width": 1, "input_height": 1}),
            ), mock.patch.dict(
                sys.modules,
                {"chandra.output": types.SimpleNamespace(parse_markdown=lambda value: value)},
            ):
                result = WORKER.process_task(
                    task,
                    {run},
                    endpoint="http://localhost/v1/chat/completions",
                    model_id="chandra",
                    sender=sender,
                )
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["prompt"], "packaged prompt")
            self.assertEqual(captured[0]["temperature"], 0)
            self.assertEqual(captured[0]["top_p"], 0.1)
            self.assertEqual(captured[0]["max_tokens"], 12_384)
            self.assertGreaterEqual(result["inference_seconds"], 0.0)
            self.assertGreaterEqual(result["validation_seconds"], 0.0)
            self.assertIn("request_started_epoch", result["attempts"][0])
            self.assertIn("request_ended_epoch", result["attempts"][0])

    def test_missing_chandra_package_fails_before_request(self) -> None:
        with test_directory() as run:
            task = self.make_task(run)
            sender = mock.Mock()
            with mock.patch.object(
                WORKER,
                "load_packaged_ocr_layout_prompt",
                side_effect=ModuleNotFoundError("No module named 'chandra'"),
            ):
                with self.assertRaisesRegex(ModuleNotFoundError, "chandra"):
                    WORKER.process_task(
                        task,
                        {run},
                        endpoint="http://localhost/v1/chat/completions",
                        model_id="chandra",
                        sender=sender,
                    )
            sender.assert_not_called()

    def test_repetition_stops_at_two_and_retains_best_failed_text(self) -> None:
        with test_directory() as run:
            task = self.make_task(run)
            repeated = "\n".join(["Repeated pathological line"] * 8)
            responses = [repeated, repeated, "Recovered text"]

            def sender(*args: object) -> dict[str, object]:
                return {"choices": [{
                    "message": {"content": responses.pop(0)},
                    "finish_reason": "stop",
                }]}

            with mock.patch.object(
                WORKER,
                "load_packaged_ocr_layout_prompt",
                return_value="packaged prompt",
            ), mock.patch.object(
                WORKER,
                "prepare_image",
                return_value=(b"png", {"input_width": 1, "input_height": 1}),
            ), mock.patch.dict(
                sys.modules,
                {"chandra.output": types.SimpleNamespace(parse_markdown=lambda value: value)},
            ):
                result = WORKER.process_task(
                    task,
                    {run},
                    endpoint="http://localhost/v1/chat/completions",
                    model_id="chandra",
                    sender=sender,
                )
            self.assertEqual(result["status"], "failed")
            self.assertEqual(len(result["attempts"]), 2)
            self.assertEqual(result["parsed_markdown"], repeated)
            self.assertTrue(result["best_effort"])
            self.assertEqual(result["selected_attempt"], 1)
            self.assertEqual(responses, ["Recovered text"])

    def test_best_failed_attempt_can_precede_the_last_response(self):
        with test_directory() as run:
            task = self.make_task(run)
            responses = iter([
                ("Readable partial OCR with useful content", "length"),
                ("\n".join(["Repeated pathological line"] * 8), "stop"),
            ])
            sender = mock.Mock(side_effect=lambda *_: {"choices": [{
                "message": {"content": (value := next(responses))[0]},
                "finish_reason": value[1],
            }]})
            with mock.patch.object(WORKER, "load_packaged_ocr_layout_prompt", return_value="prompt"), \
                 mock.patch.object(WORKER, "prepare_image", return_value=(b"png", {"input_width": 1, "input_height": 1})), \
                 mock.patch.dict(sys.modules, {"chandra.output": types.SimpleNamespace(parse_markdown=lambda value: value)}):
                result = WORKER.process_task(task, {run}, endpoint="http://x", model_id="m", sender=sender)
            self.assertEqual(sender.call_count, 2)
            self.assertEqual(result["selected_attempt"], 1)
            self.assertEqual(result["parsed_markdown"], "Readable partial OCR with useful content")
            self.assertEqual(result["raw_html"], result["parsed_markdown"])
            self.assertEqual(result["status"], "failed")
            self.assertFalse(result["retryable"])
            self.assertTrue(result["best_effort"])

    def test_repetition_allows_repeated_cells_in_large_html_table(self) -> None:
        table = "\n".join(
            ["| Condition | Value |", *("| --- | --- |" for _ in range(6))]
            + [f"| Condition {index} | {index} |" for index in range(12)]
        )

        self.assertFalse(WORKER.repetition_detected(table))

    def test_empty_response_is_never_successful(self) -> None:
        with test_directory() as run:
            task = self.make_task(run)
            with mock.patch.object(
                WORKER, "load_packaged_ocr_layout_prompt", return_value="prompt"
            ), mock.patch.object(
                WORKER,
                "prepare_image",
                return_value=(b"png", {"input_width": 1, "input_height": 1}),
            ), mock.patch.dict(
                sys.modules,
                {"chandra.output": types.SimpleNamespace(parse_markdown=lambda value: value)},
            ):
                result = WORKER.process_task(
                    task,
                    {run},
                    endpoint="http://localhost/v1/chat/completions",
                    model_id="chandra",
                    sender=lambda *args: {
                        "choices": [{
                            "message": {"content": ""},
                            "finish_reason": "stop",
                        }]
                    },
                    max_attempts=1,
                )
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["parsed_markdown"], "")

    def test_length_finish_reason_is_rejected_as_truncated(self) -> None:
        with test_directory() as run:
            task = self.make_task(run)
            with mock.patch.object(
                WORKER, "load_packaged_ocr_layout_prompt", return_value="prompt"
            ), mock.patch.object(
                WORKER,
                "prepare_image",
                return_value=(b"png", {"input_width": 1, "input_height": 1}),
            ), mock.patch.dict(
                sys.modules,
                {"chandra.output": types.SimpleNamespace(parse_markdown=lambda value: value)},
            ):
                result = WORKER.process_task(
                    task,
                    {run},
                    endpoint="http://localhost/v1/chat/completions",
                    model_id="chandra",
                    sender=lambda *args: {
                        "choices": [{
                            "message": {"content": "Incomplete output"},
                            "finish_reason": "length",
                        }]
                    },
                    max_attempts=1,
                )
            self.assertEqual(result["status"], "failed")
            self.assertFalse(result["retryable"])
            self.assertFalse(result["output_validation"]["nontruncated"])

    def test_readable_form_text_survives_missing_field_structure(self) -> None:
        with test_directory() as run:
            task = self.make_task(run)
            task["routing_reasons"] = ["scanned_or_flattened_form"]
            with mock.patch.object(
                WORKER, "load_packaged_ocr_layout_prompt", return_value="prompt"
            ), mock.patch.object(
                WORKER,
                "prepare_image",
                return_value=(b"png", {"input_width": 1, "input_height": 1}),
            ), mock.patch.dict(
                sys.modules,
                {"chandra.output": types.SimpleNamespace(parse_markdown=lambda value: value)},
            ):
                result = WORKER.process_task(
                    task,
                    {run},
                    endpoint="http://localhost/v1/chat/completions",
                    model_id="chandra",
                    sender=lambda *args: {
                        "choices": [{
                            "message": {"content": "Readable unstructured form text"},
                            "finish_reason": "stop",
                        }]
                    },
                    max_attempts=1,
                )

            self.assertEqual(result["status"], "success")
            self.assertEqual(result["output_quality"], "partial")
            self.assertFalse(result["output_validation"]["form_structure_detected"])
            self.assertEqual(
                result["output_warnings"][0]["code"],
                "form_structure_not_detected",
            )

    def test_transport_failure_is_final_for_queue_owner(self) -> None:
        with test_directory() as run:
            task = self.make_task(run)
            with mock.patch.object(
                WORKER, "load_packaged_ocr_layout_prompt", return_value="prompt"
            ), mock.patch.object(
                WORKER,
                "prepare_image",
                return_value=(b"png", {"input_width": 1, "input_height": 1}),
            ), mock.patch.dict(
                sys.modules,
                {"chandra.output": types.SimpleNamespace(parse_markdown=lambda value: value)},
            ):
                result = WORKER.process_task(
                    task,
                    {run},
                    endpoint="http://localhost/v1/chat/completions",
                    model_id="chandra",
                    sender=lambda *args: (_ for _ in ()).throw(
                        urllib.error.URLError("temporary connection failure")
                    ),
                    max_attempts=1,
                )
            self.assertEqual(result["status"], "failed")
            self.assertFalse(result["retryable"])
            self.assertTrue(result["attempts"][0]["retryable"])


    def test_compact_result_persistence_preserves_all_attempt_outcomes(self):
        import json
        repeated = "\n".join(["Repeated pathological line"] * 8)
        for replies, status, attempts, best in [
            (["Useful OCR text"], "success", 1, False),
            ([repeated, "Useful recovered text"], "success", 2, False),
            ([repeated, repeated], "failed", 2, True),
            ([None, None], "failed", 2, False),
        ]:
            with self.subTest(status=status, attempts=attempts, best=best), test_directory() as run:
                task = self.make_task(run)
                responses = iter(replies)
                def sender(*args):
                    text = next(responses)
                    if text is None:
                        raise urllib.error.URLError("offline transport fixture")
                    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
                with mock.patch.object(WORKER, "load_packaged_ocr_layout_prompt", return_value="prompt"), \
                     mock.patch.object(WORKER, "prepare_image", return_value=(b"png", {"input_width":1,"input_height":1})), \
                     mock.patch.dict(sys.modules, {"chandra.output": types.SimpleNamespace(parse_markdown=lambda value:value)}):
                    result = WORKER.process_task(task, {run}, endpoint="http://fixture", model_id="chandra", sender=sender)
                WORKER.write_result(task, result)
                folder = Path(task["output_folder"])
                self.assertEqual({p.name for p in folder.iterdir()}, {"result.json", "page.md"})
                self.assertEqual(json.loads((folder / "result.json").read_text()), result)
                self.assertEqual((folder / "page.md").read_text(), result["parsed_markdown"])
                self.assertEqual(result["status"], status)
                self.assertEqual(len(result["attempts"]), attempts)
                self.assertEqual(result["best_effort"], best)

    def test_result_bundle_uses_one_durable_batch_and_preserves_all_bytes(self):
        import gzip, hashlib, json, tempfile
        from resource_admission import Admission, mkdir, _atomic
        from work_units import WorkUnit, write_atomic
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            admission = Admission(root)
            admission.configure({})
            unit = WorkUnit(root, 'g0001-u00000')
            doc = hashlib.sha256(b'chandra-bundle').hexdigest()
            write_atomic(unit.folder/'plan.jsonl.gz', gzip.compress(
                (json.dumps({'document_id':doc, 'sources':[]})+'\n').encode()))
            admission.admit(unit)
            folder = unit.scratch/doc/'chandra/page_001'
            result = dict(status='success', raw_html='<p>é ∑</p>', parsed_markdown='é ∑',
                          layout_blocks=[{'text':'é'}], equations=['∑'])
            expected = {'result.json':json.dumps(result,ensure_ascii=False,indent=2)+'\n',
                        'page.md':'é ∑'}
            for _ in range(2):
                with mock.patch('resource_admission._atomic', wraps=_atomic) as atomic:
                    WORKER.write_result({'output_folder':str(folder)}, result)
                self.assertEqual(atomic.call_count, 2)
                self.assertEqual({p.name:p.read_bytes() for p in folder.iterdir()},
                                 {name:text.encode('utf-8') for name,text in expected.items()})
            from resource_admission import census
            item = json.loads(admission.path.read_text())['active'][doc]
            self.assertEqual(item['usage'], census([unit.scratch/doc]))
            self.assertNotIn('write_in_progress', item)


if __name__ == "__main__":
    unittest.main()
