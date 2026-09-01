"""Tests for bounded Chandra service requests and result preservation."""

from __future__ import annotations

import sys
import shutil
import types
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest import mock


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
        }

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

    def test_repetition_uses_two_bounded_retries(self) -> None:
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
            self.assertEqual(result["status"], "success")
            self.assertEqual(len(result["attempts"]), 3)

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
            self.assertFalse(result["output_validation"]["nontruncated"])


if __name__ == "__main__":
    unittest.main()
