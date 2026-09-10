"""Chandra OCR request helpers for persistent OpenAI-compatible vLLM services."""

from __future__ import annotations

import argparse
import base64
import io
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


def request_failure_is_retryable(error: BaseException) -> bool:
    """Retry transient HTTP and transport failures only."""

    if isinstance(error, urllib.error.HTTPError):
        return error.code in {408, 429} or error.code >= 500
    return isinstance(error, (OSError, urllib.error.URLError))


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
    repeated_count = max(counts.values(), default=0)
    return repeated_count >= 6 and repeated_count * 2 >= len(lines)


def form_structure_detected(text: str) -> bool:
    """Require visible field, table, or checkbox structure for form routes."""

    return bool(re.search(r"(?m)(^\s*[-*]?\s*\[[ xX]\]|\|.+\||^[^\n:]{1,80}:(?:\s*\S.*)?$)", text))


def refusal_detected(text: str) -> bool:
    """Detect common English and French model refusals."""

    normalized = re.sub(r"\s+", " ", text.casefold()).strip()
    if len(normalized) > 600:
        return False
    return any(normalized.startswith(phrase) for phrase in (
        "i cannot inspect this image", "i can't inspect this image",
        "i cannot view the image", "i cannot analyze the image",
        "i cannot analyze this document", "i cannot analyze this chart",
        "unable to inspect the image", "unable to extract chart data",
        "unable to extract text from the image", "no image was provided",
        "as an ai, i cannot", "je ne peux pas analyser cette image",
        "je ne peux pas analyser ce document",
        "je ne peux pas analyser ce graphique",
        "impossible d'analyser l'image",
        "impossible d'analyser le document",
    ))


def prepare_image(task: dict[str, Any]) -> tuple[bytes, dict[str, int]]:
    """Apply Chandra's packaged image preprocessing before inference."""

    from chandra.model.util import scale_to_fit
    from PIL import Image

    with Image.open(task["image"]) as source:
        source_image = source.convert("RGB")
        prepared_image = scale_to_fit(source_image)
        buffer = io.BytesIO()
        prepared_image.save(buffer, format="PNG")
        dimensions = {
            "source_width": source_image.width,
            "source_height": source_image.height,
            "input_width": prepared_image.width,
            "input_height": prepared_image.height,
        }
    return buffer.getvalue(), dimensions


def build_request(
    task: dict[str, Any],
    prompt: str,
    model_id: str,
    image_bytes: bytes,
) -> dict[str, Any]:
    image_url = "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii")
    return {
        "model": model_id,
        "messages": [{
            "role": "system",
            "content": task.get("system_prompt") or (
                "Perform faithful layout-preserving OCR in reading order. "
                "Do not invent missing content."
            ),
        }, {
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
    # Cluster-local vLLM traffic must never use login-node HTTP proxies.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout_seconds) as response:
        return json.loads(response.read().decode("utf-8"))


def extract_response_text(response: dict[str, Any]) -> str:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Chandra response has no assistant content") from error
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Chandra response content is empty")
    return content


def response_finish_reason(response: dict[str, Any]) -> str:
    """Return the server finish reason used to reject truncated generations."""

    try:
        return str(response["choices"][0].get("finish_reason") or "unknown")
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Chandra response has no finish reason") from error


def process_task(
    task: dict[str, Any],
    trusted_run_roots: set[Path],
    *,
    endpoint: str,
    model_id: str,
    sender: Callable[[str, dict[str, Any], float], dict[str, Any]] = post_json,
    timeout_seconds: float = 900.0,
    max_attempts: int = MAX_ATTEMPTS,
) -> dict[str, Any]:
    """Process one page with two bounded retries and retain every attempt."""

    task = validate_chandra_task(task, trusted_run_roots)
    prompt = load_packaged_ocr_layout_prompt()
    from chandra.output import parse_markdown

    image_bytes, image_dimensions = prepare_image(task)
    attempts: list[dict[str, Any]] = []
    started = time.perf_counter()
    final_text = ""
    status = "failed"
    if max_attempts < 1 or max_attempts > MAX_ATTEMPTS:
        raise ValueError(f"max_attempts must be from 1 to {MAX_ATTEMPTS}")
    parsed_markdown = ""
    for attempt_number in range(1, max_attempts + 1):
        attempt_started = time.perf_counter()
        request_started_epoch = int(time.time() * 1000) / 1000
        payload = build_request(task, prompt, model_id, image_bytes)
        try:
            response = sender(
                endpoint,
                payload,
                timeout_seconds,
            )
            final_text = extract_response_text(response)
            finish_reason = response_finish_reason(response)
            if finish_reason not in {"stop", "eos_token"}:
                raise ValueError(
                    f"Chandra generation may be truncated: {finish_reason}"
                )
            parsed_markdown = str(parse_markdown(final_text) or "").strip()
            if not parsed_markdown:
                raise ValueError("Chandra parsed Markdown is empty")
            if refusal_detected(parsed_markdown):
                raise ValueError("Chandra OCR response is a refusal")
            if (
                "scanned_or_flattened_form" in task.get("routing_reasons", [])
                and not form_structure_detected(parsed_markdown)
            ):
                raise ValueError("Chandra form output has no field structure")
            repeated = repetition_detected(parsed_markdown)
            attempts.append({
                "attempt": attempt_number,
                "status": "repetition" if repeated else "success",
                "runtime_seconds": round(time.perf_counter() - attempt_started, 4),
                "request_started_epoch": request_started_epoch,
                "request_ended_epoch": int(time.time() * 1000) / 1000,
                "http_outcome": "success",
                "payload_bytes": len(json.dumps(payload).encode("utf-8")),
                "raw_response": response,
                "finish_reason": finish_reason,
                "prompt_tokens": response.get("usage", {}).get("prompt_tokens"),
                "completion_tokens": response.get("usage", {}).get("completion_tokens"),
            })
            if not repeated:
                status = "success"
                break
        except (OSError, ValueError, urllib.error.URLError) as error:
            attempts.append({
                "attempt": attempt_number,
                "status": "request_failure",
                "runtime_seconds": round(time.perf_counter() - attempt_started, 4),
                "request_started_epoch": request_started_epoch,
                "request_ended_epoch": int(time.time() * 1000) / 1000,
                "http_outcome": "failure",
                "payload_bytes": len(json.dumps(payload).encode("utf-8")),
                "error": f"{type(error).__name__}: {error}",
                "retryable": request_failure_is_retryable(error),
            })
    retryable = bool(attempts) and (
        attempts[-1].get("retryable", False)
        or attempts[-1].get("status") == "repetition"
    )
    return {
        "status": status,
        "model_id": model_id,
        "page_number": task["page_number"],
        "prompt_name": "ocr_layout",
        "prompt_version": task["prompt_version"],
        "prompt": prompt,
        "system_prompt": task.get("system_prompt"),
        "routing_reasons": task.get("routing_reasons", []),
        "generation_settings": {
            "temperature": task["temperature"],
            "top_p": task["top_p"],
            "max_tokens": task["max_tokens"],
            "dpi": task["dpi"],
            "scale_to_fit": "chandra_native",
            **image_dimensions,
        },
        "raw_html": final_text,
        "parsed_markdown": parsed_markdown if status == "success" else "",
        "layout_blocks": [],
        "output_validation": {
            "nonempty": bool(parsed_markdown) and status == "success",
            "nonrepetitive": status == "success",
            "nontruncated": status == "success",
        },
        "attempts": attempts,
        "retryable": retryable if status == "failed" else False,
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
