"""Chandra OCR request helpers for persistent OpenAI-compatible vLLM services."""

from __future__ import annotations

import argparse
import base64
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from ocr_routing import validate_chandra_task


CHANDRA_PROMPT_VERSION = "chandra-packaged-ocr-layout-1"
MAX_ATTEMPTS = 3


def load_packaged_ocr_layout_prompt() -> str:
    """Load Chandra's installed packaged prompt without copying or modifying it."""

    from chandra.prompts import PROMPT_MAPPING

    return str(PROMPT_MAPPING["ocr_layout"])


def repetition_detected(text: str) -> bool:
    """Detect pathological repeated blocks while tolerating normal form labels."""

    lines = [re.sub(r"\s+", " ", line.strip()) for line in text.splitlines()]
    lines = [line for line in lines if len(line) >= 12]
    if len(lines) < 8:
        return False
    counts: dict[str, int] = {}
    for line in lines:
        counts[line] = counts.get(line, 0) + 1
    return max(counts.values(), default=0) >= 6


def build_request(task: dict[str, Any], prompt: str, model_id: str) -> dict[str, Any]:
    image_bytes = Path(task["image"]).read_bytes()
    image_url = "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii")
    return {
        "model": model_id,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        }],
        "temperature": task["temperature"],
        "top_p": task["top_p"],
        "max_tokens": task["max_tokens"],
    }


def post_json(url: str, payload: dict[str, Any], timeout_seconds: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        return json.loads(response.read().decode("utf-8"))


def extract_response_text(response: dict[str, Any]) -> str:
    try:
        return str(response["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Chandra response has no assistant content") from error


def process_task(
    task: dict[str, Any],
    trusted_run_roots: set[Path],
    *,
    endpoint: str,
    model_id: str,
    sender: Callable[[str, dict[str, Any], float], dict[str, Any]] = post_json,
    timeout_seconds: float = 900.0,
) -> dict[str, Any]:
    """Process one page with two bounded retries and retain every attempt."""

    task = validate_chandra_task(task, trusted_run_roots)
    prompt = load_packaged_ocr_layout_prompt()
    attempts: list[dict[str, Any]] = []
    started = time.perf_counter()
    final_text = ""
    status = "failed"
    for attempt_number in range(1, MAX_ATTEMPTS + 1):
        attempt_started = time.perf_counter()
        try:
            response = sender(endpoint, build_request(task, prompt, model_id), timeout_seconds)
            final_text = extract_response_text(response)
            repeated = repetition_detected(final_text)
            attempts.append({
                "attempt": attempt_number,
                "status": "repetition" if repeated else "success",
                "runtime_seconds": round(time.perf_counter() - attempt_started, 4),
                "raw_response": response,
            })
            if not repeated:
                status = "success"
                break
        except (OSError, ValueError, urllib.error.URLError) as error:
            attempts.append({
                "attempt": attempt_number,
                "status": "request_failure",
                "runtime_seconds": round(time.perf_counter() - attempt_started, 4),
                "error": f"{type(error).__name__}: {error}",
            })
    return {
        "status": status,
        "page_number": task["page_number"],
        "prompt_name": "ocr_layout",
        "prompt_version": task["prompt_version"],
        "prompt": prompt,
        "generation_settings": {
            "temperature": task["temperature"],
            "top_p": task["top_p"],
            "max_tokens": task["max_tokens"],
            "dpi": task["dpi"],
            "scale_to_fit": "chandra_native",
        },
        "raw_html": final_text,
        "parsed_markdown": final_text,
        "layout_blocks": [],
        "attempts": attempts,
        "runtime_seconds": round(time.perf_counter() - started, 4),
    }


def write_result(task: dict[str, Any], result: dict[str, Any]) -> None:
    """Write a compact result shard inside the validated run folder."""

    output_folder = Path(task["output_folder"])
    output_folder.mkdir(parents=True, exist_ok=True)
    temporary = output_folder / ".result.json.tmp"
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output_folder / "result.json")
    (output_folder / "raw.html").write_text(
        str(result.get("raw_html") or ""), encoding="utf-8"
    )
    (output_folder / "page.md").write_text(
        str(result.get("parsed_markdown") or ""), encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Process Chandra OCR task files.")
    parser.add_argument("--tasks-jsonl", type=Path, required=True)
    parser.add_argument("--trusted-run", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model-id", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    trusted_run = args.trusted_run.expanduser().resolve(strict=True)
    for line_number, line in enumerate(
        args.tasks_jsonl.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            task = validate_chandra_task(json.loads(line), {trusted_run})
            result = process_task(
                task,
                {trusted_run},
                endpoint=args.endpoint,
                model_id=args.model_id,
            )
            write_result(task, result)
        except Exception as error:
            raise RuntimeError(
                f"Chandra task failed at line {line_number}: {error}"
            ) from error


if __name__ == "__main__":
    main()
