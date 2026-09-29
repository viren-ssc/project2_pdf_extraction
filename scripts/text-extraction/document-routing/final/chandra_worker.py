"""Chandra OCR request helpers for persistent OpenAI-compatible vLLM services."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

from ocr_routing import validate_chandra_task
from table_recovery import (
    PARSED_TABLE_STATUSES,
    RESULT_SCHEMA_VERSION as TABLE_RECOVERY_RESULT_SCHEMA_VERSION,
    table_recovery_result_fields,
    validate_task as validate_table_recovery_task,
)


CHANDRA_PROMPT_VERSION = "chandra-packaged-ocr-layout-1"
CHANDRA_RESULT_SCHEMA_VERSION = "chandra-result-2.0"
MAX_ATTEMPTS = 3
CHANDRA_BBOX_SCALE = 1000.0
CHANDRA_MAX_SOURCE_PIXELS = int(
    os.environ.get("CHANDRA_MAX_SOURCE_PIXELS", "100000000")
)
CHANDRA_MAX_INPUT_PIXELS = int(
    os.environ.get("CHANDRA_MAX_INPUT_PIXELS", "6291456")
)
CHANDRA_MAX_INPUT_EDGE = int(
    os.environ.get("CHANDRA_MAX_INPUT_EDGE", "4096")
)
HTML_VOID_ELEMENTS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
}


class RetryableOutputValidationError(ValueError):
    """A model-output defect that may be corrected by one queue retry."""


class ImagePolicyError(ValueError):
    """A deterministic image bound violation with retained provenance."""

    def __init__(self, message: str, provenance: dict[str, Any]) -> None:
        super().__init__(message)
        self.task_telemetry = {"image_provenance": provenance}


def validate_task(
    task: Any, trusted_run_roots: set[Path]
) -> dict[str, Any]:
    """Dispatch validation without weakening either immutable task schema."""

    if (
        isinstance(task, dict)
        and task.get("task_type") == "chandra_table_recovery"
    ):
        return validate_table_recovery_task(task, trusted_run_roots)
    return validate_chandra_task(task, trusted_run_roots)


class _LayoutParser(HTMLParser):
    """Collect Chandra layout elements without changing their text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: list[dict[str, Any]] = []
        self.blocks: list[dict[str, Any]] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        tag = tag.casefold()
        if tag in HTML_VOID_ELEMENTS:
            if self.stack and tag in {"br", "hr"}:
                self.stack[-1]["parts"].append("\n")
            return
        attributes = {key: value for key, value in attrs}
        label = attributes.get("data-label") or attributes.get("label")
        bbox = attributes.get("data-bbox") or attributes.get("bbox")
        record = {
            "tag": tag,
            "label": label or ("Equation-Block" if tag == "math" else tag),
            "bbox_raw": bbox,
            "attributes": attributes,
            "parts": [],
        }
        self.stack.append(record)

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        """Record a self-closing labeled block without leaving it open."""

        self.handle_starttag(tag, attrs)
        if tag.casefold() not in HTML_VOID_ELEMENTS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if not self.stack:
            return
        record = self.stack.pop()
        record["text"] = "".join(record.pop("parts")).strip()
        if record.get("bbox_raw") or tag == "math" or record.get("label") in {
            "Equation-Block", "Table", "Picture", "Text", "Heading"
        }:
            self.blocks.append(record)
        if self.stack:
            self.stack[-1]["parts"].append(record["text"])

    def handle_data(self, data: str) -> None:
        if self.stack:
            self.stack[-1]["parts"].append(data)


def normalized_bbox(value: Any, width: int, height: int) -> list[float] | None:
    """Normalize Chandra's documented 0-1000 box coordinate space."""

    if isinstance(value, str):
        numbers = re.findall(r"-?\d+(?:\.\d+)?", value)
        value = [float(number) for number in numbers]
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    coordinates = [float(number) for number in value]
    if max(abs(number) for number in coordinates) <= 1.0:
        return [round(max(0.0, min(number, 1.0)), 6) for number in coordinates]
    # Width and height remain in the signature for result-schema compatibility.
    # Chandra boxes are independent of the source image pixel dimensions.
    _ = width, height
    return [
        round(max(0.0, min(number / CHANDRA_BBOX_SCALE, 1.0)), 6)
        for number in coordinates
    ]


def parse_layout_blocks(
    raw_html: str, image_dimensions: dict[str, int]
) -> list[dict[str, Any]]:
    """Parse labeled Chandra chunks and normalize any bounding boxes."""

    parser = _LayoutParser()
    parser.feed(raw_html)
    width = int(image_dimensions.get("source_width") or image_dimensions.get("input_width") or 0)
    height = int(image_dimensions.get("source_height") or image_dimensions.get("input_height") or 0)
    blocks = []
    for index, block in enumerate(parser.blocks, start=1):
        blocks.append({
            "block_number": index,
            "label": str(block.get("label") or block.get("tag") or "unknown"),
            "bounding_box": normalized_bbox(block.get("bbox_raw"), width, height),
            "text": str(block.get("text") or ""),
            "source": "chandra_raw_html",
        })
    return blocks


def extract_equations(
    raw_html: str,
    page_number: int,
    model_id: str,
    source_artifact: str,
) -> list[dict[str, Any]]:
    """Retain unmodified LaTeX from every Chandra math element."""

    equations: list[dict[str, Any]] = []
    pattern = re.compile(
        r"<math\b(?P<attrs>[^>]*)>(?P<latex>.*?)</math>",
        re.DOTALL | re.IGNORECASE,
    )
    for index, match in enumerate(pattern.finditer(raw_html), start=1):
        attrs = match.group("attrs")
        bbox_match = re.search(
            r"(?:data-bbox|bbox)\s*=\s*['\"](?P<bbox>[^'\"]+)['\"]",
            attrs,
            re.IGNORECASE,
        )
        display = bool(re.search(
            r"(?:display|type)\s*=\s*['\"](?:block|display)['\"]",
            attrs,
            re.IGNORECASE,
        ))
        latex = match.group("latex")
        balanced_braces = latex.count("{") == latex.count("}")
        equations.append({
            "equation_number": index,
            "page_number": page_number,
            "bounding_box_raw": bbox_match.group("bbox") if bbox_match else None,
            "inline_or_display": "display" if display or "\n" in latex else "inline",
            "latex": latex,
            "route_reason": "formula_page_always_chandra",
            "model_version": model_id,
            "source_artifact": source_artifact,
            "validation_status": (
                "retained_verbatim"
                if balanced_braces
                else "uncertain_malformed_retained"
            ),
        })
    return equations


def attach_equation_bounding_boxes(
    equations: list[dict[str, Any]],
    layout_blocks: list[dict[str, Any]],
    image_dimensions: dict[str, int],
) -> None:
    """Attach direct or enclosing Chandra equation boxes in reading order."""

    equation_blocks = [
        block for block in layout_blocks
        if str(block.get("label") or "").casefold()
        in {"equation-block", "equation", "formula", "math"}
        and block.get("bounding_box") is not None
    ]
    source_width = int(
        image_dimensions.get("source_width")
        or image_dimensions.get("input_width")
        or 0
    )
    source_height = int(
        image_dimensions.get("source_height")
        or image_dimensions.get("input_height")
        or 0
    )
    for equation_index, equation in enumerate(equations):
        equation["bounding_box"] = normalized_bbox(
            equation.get("bounding_box_raw"),
            source_width,
            source_height,
        ) or (
            equation_blocks[equation_index].get("bounding_box")
            if equation_index < len(equation_blocks)
            else None
        )


def canonicalize_math_markdown(markdown: str) -> str:
    """Convert retained math elements to canonical delimiters only."""

    pattern = re.compile(
        r"<math\b(?P<attrs>[^>]*)>(?P<latex>.*?)</math>",
        re.DOTALL | re.IGNORECASE,
    )

    def replacement(match: re.Match[str]) -> str:
        attrs = match.group("attrs")
        latex = match.group("latex")
        display = bool(re.search(
            r"(?:display|type)\s*=\s*['\"](?:block|display)['\"]",
            attrs,
            re.IGNORECASE,
        ))
        return f"\\[ {latex} \\]" if display or "\n" in latex else f"\\( {latex} \\)"
    return pattern.sub(replacement, markdown)


def ensure_equations_in_markdown(
    markdown: str, equations: list[dict[str, Any]]
) -> str:
    """Append only equations that Chandra's Markdown parser omitted."""

    rendered = canonicalize_math_markdown(markdown)
    math_segments = re.findall(
        r"\\\[.*?\\\]|\\\(.*?\\\)", rendered, flags=re.DOTALL
    )
    available = Counter(math_segments)
    missing = []
    for equation in equations:
        latex = str(equation["latex"])
        canonical = (
            f"\\[ {latex} \\]"
            if equation["inline_or_display"] == "display"
            else f"\\( {latex} \\)"
        )
        if available[canonical]:
            available[canonical] -= 1
        else:
            missing.append(equation)
    if not missing:
        return rendered
    blocks = []
    for equation in missing:
        latex = str(equation["latex"])
        blocks.append(
            f"\\[ {latex} \\]"
            if equation["inline_or_display"] == "display"
            else f"\\( {latex} \\)"
        )
    return rendered.rstrip() + "\n\n" + "\n\n".join(blocks)


def request_failure_is_retryable(error: BaseException) -> bool:
    """Retry transient transport and selected model-output failures."""

    if isinstance(error, urllib.error.HTTPError):
        return error.code in {408, 429} or error.code >= 500
    return isinstance(
        error,
        (OSError, RetryableOutputValidationError, urllib.error.URLError),
    )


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


def prepare_image(task: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
    """Apply Chandra preprocessing with explicit source and input bounds."""

    from chandra.model.util import scale_to_fit
    from PIL import Image

    image_path = Path(str(task["image"]))
    encoded_source_bytes = image_path.stat().st_size
    with Image.open(image_path) as source:
        source_width, source_height = source.size
        source_pixels = source_width * source_height
        if source_pixels > CHANDRA_MAX_SOURCE_PIXELS:
            raise ImagePolicyError(
                "Chandra source image exceeds pixel limit: "
                f"{source_pixels}>{CHANDRA_MAX_SOURCE_PIXELS}",
                {
                    "source_width": source_width,
                    "source_height": source_height,
                    "source_encoded_bytes": encoded_source_bytes,
                    "source_decoded_pixels": source_pixels,
                    "image_resized": False,
                    "rejected_by_policy": True,
                    "maximum_source_pixels": CHANDRA_MAX_SOURCE_PIXELS,
                },
            )
        source_image = source.convert("RGB")
        prepared_image = scale_to_fit(source_image)
        prepared_pixels = prepared_image.width * prepared_image.height
        scale = min(
            1.0,
            CHANDRA_MAX_INPUT_EDGE / max(prepared_image.width, 1),
            CHANDRA_MAX_INPUT_EDGE / max(prepared_image.height, 1),
            math.sqrt(CHANDRA_MAX_INPUT_PIXELS / max(prepared_pixels, 1)),
        )
        if scale < 1.0:
            bounded_size = (
                max(1, int(prepared_image.width * scale)),
                max(1, int(prepared_image.height * scale)),
            )
            prepared_image = prepared_image.resize(
                bounded_size, Image.Resampling.LANCZOS
            )
        buffer = io.BytesIO()
        prepared_image.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()
        dimensions = {
            "source_width": source_width,
            "source_height": source_height,
            "source_encoded_bytes": encoded_source_bytes,
            "source_decoded_pixels": source_pixels,
            "input_width": prepared_image.width,
            "input_height": prepared_image.height,
            "input_encoded_bytes": len(image_bytes),
            "input_decoded_pixels": prepared_image.width * prepared_image.height,
            "image_resized": (
                (source_width, source_height)
                != (prepared_image.width, prepared_image.height)
            ),
            "resize_policy": {
                "preserve_aspect_ratio": True,
                "maximum_source_pixels": CHANDRA_MAX_SOURCE_PIXELS,
                "maximum_input_pixels": CHANDRA_MAX_INPUT_PIXELS,
                "maximum_input_edge": CHANDRA_MAX_INPUT_EDGE,
            },
        }
    return image_bytes, dimensions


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


def post_json(
    url: str,
    payload: dict[str, Any],
    timeout_seconds: float,
    request_id: str | None = None,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if request_id:
        headers["X-Request-Id"] = request_id
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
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
    request_id_prefix: str | None = None,
) -> dict[str, Any]:
    """Process one page with two bounded retries and retain every attempt."""

    task = validate_task(task, trusted_run_roots)
    is_table_recovery = task["task_type"] == "chandra_table_recovery"
    prompt = load_packaged_ocr_layout_prompt()
    from chandra.output import parse_markdown

    preprocessing_started = time.perf_counter()
    image_bytes, image_dimensions = prepare_image(task)
    preprocessing_seconds = time.perf_counter() - preprocessing_started
    attempts: list[dict[str, Any]] = []
    started = time.perf_counter()
    final_text = ""
    status = "failed"
    if max_attempts < 1 or max_attempts > MAX_ATTEMPTS:
        raise ValueError(f"max_attempts must be from 1 to {MAX_ATTEMPTS}")
    parsed_markdown = ""
    layout_blocks: list[dict[str, Any]] = []
    equations: list[dict[str, Any]] = []
    output_warnings: list[dict[str, str]] = []
    for attempt_number in range(1, max_attempts + 1):
        attempt_started = time.perf_counter()
        request_started_epoch = int(time.time() * 1000) / 1000
        request_id = (
            f"{request_id_prefix}-request-{attempt_number}"
            if request_id_prefix
            else None
        )
        payload = build_request(task, prompt, model_id, image_bytes)
        response: dict[str, Any] | None = None
        inference_seconds = 0.0
        validation_seconds = 0.0
        validation_started: float | None = None
        try:
            inference_started = time.perf_counter()
            if sender is post_json:
                response = sender(
                    endpoint, payload, timeout_seconds, request_id=request_id
                )
            else:
                response = sender(endpoint, payload, timeout_seconds)
            inference_seconds = time.perf_counter() - inference_started
            validation_started = time.perf_counter()
            final_text = extract_response_text(response)
            finish_reason = response_finish_reason(response)
            if finish_reason not in {"stop", "eos_token"}:
                raise RetryableOutputValidationError(
                    f"Chandra generation may be truncated: {finish_reason}"
                )
            parsed_markdown = str(parse_markdown(final_text) or "").strip()
            layout_blocks = parse_layout_blocks(final_text, image_dimensions)
            equations = extract_equations(
                final_text,
                int(task["page_number"]),
                model_id,
                "raw.html",
            )
            attach_equation_bounding_boxes(
                equations, layout_blocks, image_dimensions
            )
            parsed_markdown = ensure_equations_in_markdown(
                parsed_markdown, equations
            ).strip()
            if not parsed_markdown:
                raise ValueError("Chandra parsed Markdown is empty")
            if refusal_detected(parsed_markdown):
                raise ValueError("Chandra OCR response is a refusal")
            if (
                "scanned_or_flattened_form" in task.get("routing_reasons", [])
                and not form_structure_detected(parsed_markdown)
            ):
                output_warnings.append({
                    "code": "form_structure_not_detected",
                    "detail": (
                        "Readable OCR was preserved without inferred form fields"
                    ),
                })
            repeated = repetition_detected(parsed_markdown)
            validation_seconds = time.perf_counter() - validation_started
            attempts.append({
                "attempt": attempt_number,
                "status": "repetition" if repeated else "success",
                "runtime_seconds": round(time.perf_counter() - attempt_started, 4),
                "request_started_epoch": request_started_epoch,
                "request_ended_epoch": int(time.time() * 1000) / 1000,
                "request_id": request_id,
                "response_id": response.get("id"),
                "inference_seconds": round(inference_seconds, 4),
                "validation_seconds": round(validation_seconds, 4),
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
            if inference_seconds == 0.0:
                inference_seconds = time.perf_counter() - inference_started
            elif validation_started is not None:
                validation_seconds = time.perf_counter() - validation_started
            attempts.append({
                "attempt": attempt_number,
                "status": "request_failure",
                "runtime_seconds": round(time.perf_counter() - attempt_started, 4),
                "request_started_epoch": request_started_epoch,
                "request_ended_epoch": int(time.time() * 1000) / 1000,
                "request_id": request_id,
                "response_id": response.get("id") if response else None,
                "inference_seconds": round(inference_seconds, 4),
                "validation_seconds": round(validation_seconds, 4),
                "http_outcome": "failure",
                "payload_bytes": len(json.dumps(payload).encode("utf-8")),
                "error": f"{type(error).__name__}: {error}",
                "retryable": request_failure_is_retryable(error),
                "raw_response": response,
            })
    retryable = bool(attempts) and (
        attempts[-1].get("retryable", False)
        or attempts[-1].get("status") == "repetition"
    )
    inference_status = status
    inference_ok = inference_status == "success"
    table_fields: dict[str, Any] = {}
    failure_detail = None
    if is_table_recovery and status == "success":
        # Parsing is deterministic, so a rejected output is never re-requested.
        table_fields = table_recovery_result_fields(final_text)
        table_parse = table_fields["table_parse"]
        if table_parse["status"] not in PARSED_TABLE_STATUSES:
            status = "failed"
            retryable = False
            failure_detail = (
                f"TableRecoveryParseError: {table_parse['status']}: "
                f"{table_parse['error']}"
            )
    result = {
        "schema_version": (
            TABLE_RECOVERY_RESULT_SCHEMA_VERSION
            if is_table_recovery else CHANDRA_RESULT_SCHEMA_VERSION
        ),
        "status": status,
        "model_id": model_id,
        "page_number": task["page_number"],
        "prompt_name": "ocr_layout",
        "prompt_version": task["prompt_version"],
        "prompt": prompt,
        "system_prompt": task.get("system_prompt"),
        "routing_reasons": task.get("routing_reasons", []),
        "route_class": task["route_class"],
        "expected_language": task["expected_language"],
        "formula_region_hints": task["formula_region_hints"],
        "generation_settings": {
            "temperature": task["temperature"],
            "top_p": task["top_p"],
            "max_tokens": task["max_tokens"],
            "dpi": task["dpi"],
            "scale_to_fit": "chandra_native",
            **image_dimensions,
        },
        "raw_html": final_text,
        "parsed_markdown": parsed_markdown if inference_ok else "",
        "layout_blocks": layout_blocks if inference_ok else [],
        "equations": equations if inference_ok else [],
        "output_validation": {
            "nonempty": bool(parsed_markdown) and inference_ok,
            "nonrepetitive": inference_ok,
            "nontruncated": inference_ok,
            "form_structure_detected": (
                form_structure_detected(parsed_markdown)
                if inference_ok
                else False
            ),
            "formula_hint_count": len(task["formula_region_hints"]),
            "formula_expected": (
                task["route_class"] == "formula_page"
                or bool(task["formula_region_hints"])
            ),
            "equation_count": len([
                equation for equation in equations
                if str(equation.get("latex") or "").strip()
            ]) if inference_ok else 0,
            "formula_regions_satisfied": (
                not task["formula_region_hints"] or any(
                    str(equation.get("latex") or "").strip()
                    for equation in equations
                )
            ) if inference_ok else False,
            "formula_capture_status": (
                "not_expected"
                if not (
                    task["route_class"] == "formula_page"
                    or bool(task["formula_region_hints"])
                )
                else "captured"
                if any(
                    str(equation.get("latex") or "").strip()
                    for equation in equations
                )
                else "not_detected"
            ) if inference_ok else "processing_failed",
        },
        "output_quality": "partial" if output_warnings else "complete",
        "output_warnings": output_warnings,
        "attempts": attempts,
        "image_provenance": image_dimensions,
        "preprocessing_seconds": round(preprocessing_seconds, 4),
        "inference_seconds": round(sum(
            float(attempt.get("inference_seconds", 0.0) or 0.0)
            for attempt in attempts
        ), 4),
        "validation_seconds": round(sum(
            float(attempt.get("validation_seconds", 0.0) or 0.0)
            for attempt in attempts
        ), 4),
        "retryable": retryable if status == "failed" else False,
        "runtime_seconds": round(time.perf_counter() - started, 4),
    }
    if is_table_recovery:
        parsed_ok = status == "success"
        result.update({
            "task_type": "chandra_table_recovery",
            "source_identity": task["source_identity"],
            "inference_status": inference_status,
            "failure_stage": (
                None if parsed_ok
                else "parser" if inference_status == "success"
                else "inference"
            ),
            "failure_detail": failure_detail,
            "table_parse": table_fields.get("table_parse"),
            "table": table_fields.get("table") if parsed_ok else None,
            "table_html": table_fields.get("table_html", "") if parsed_ok else "",
            "table_blocks": table_fields.get("table_blocks", []) if parsed_ok else [],
            "context_blocks": table_fields.get("context_blocks", []),
            "other_blocks": table_fields.get("other_blocks", []),
            "crop": task["crop"],
            "evidence_file": task["evidence_file"],
            "benchmark_only": task["benchmark_only"],
        })
    return result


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
    if task.get("task_type") == "chandra_table_recovery":
        (output_folder / "table.html").write_text(
            str(result.get("table_html") or ""), encoding="utf-8"
        )
        return
    (output_folder / "page.md").write_text(
        str(result.get("parsed_markdown") or ""), encoding="utf-8"
    )
    (output_folder / "layout_blocks.json").write_text(
        json.dumps(result.get("layout_blocks") or [], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_folder / "equations.json").write_text(
        json.dumps(result.get("equations") or [], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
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
            task = validate_task(json.loads(line), {trusted_run})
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
