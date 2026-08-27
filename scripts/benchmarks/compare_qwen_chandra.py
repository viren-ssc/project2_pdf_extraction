"""Compare existing Qwen vLLM results with a Chandra OCR 2 run."""

from __future__ import annotations

import argparse
import json
import statistics
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from qwen3_vl_handwriting_benchmark import read_json_object, read_jsonl, write_json


def parse_args() -> argparse.Namespace:
    """Parse result locations for one offline comparison."""

    parser = argparse.ArgumentParser(description="Compare Qwen and Chandra OCR.")
    parser.add_argument("--qwen-dir", type=Path, required=True)
    parser.add_argument("--chandra-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def normalized_text(text: str) -> str:
    """Apply neutral whitespace normalization without correcting content."""

    return " ".join(text.split())


def repetition_ratio(text: str) -> float:
    """Return the share of normalized lines beyond their first occurrence."""

    lines = [" ".join(line.split()) for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return 0.0
    return round((len(lines) - len(set(lines))) / len(lines), 6)


def median(values: list[float]) -> float | None:
    """Return a rounded median or null for an empty measurement."""

    return round(statistics.median(values), 6) if values else None


def measured(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Exclude warm-up records from comparison metrics."""

    return [record for record in records if not record.get("is_warmup")]


def summarize(records: list[dict[str, Any]], output_field: str) -> dict[str, Any]:
    """Summarize one backend without hiding failed or retried work."""

    selected = measured(records)
    successes = [record for record in selected if not record.get("error")]
    total_seconds = sum(float(record.get("total_page_seconds") or 0) for record in selected)
    return {
        "requests": len(selected),
        "successes": len(successes),
        "failures": len(selected) - len(successes),
        "truncated": sum(bool(record.get("truncated")) for record in selected),
        "repetition_detected": sum(
            bool(record.get("repetition_detected")) for record in selected
        ),
        "median_latency_seconds": median([
            float(record["total_page_seconds"])
            for record in successes
            if record.get("total_page_seconds") is not None
        ]),
        "successful_pages_per_hour": (
            round(len(successes) * 3600 / total_seconds, 3) if total_seconds else None
        ),
        "median_output_tokens": median([
            float(record["output_tokens"])
            for record in successes
            if record.get("output_tokens") is not None
        ]),
        "median_repetition_ratio": median([
            repetition_ratio(str(record.get(output_field) or ""))
            for record in successes
        ]),
        "retried_pages": sum(int(record.get("retry_count") or 0) > 0 for record in selected),
        "total_retry_attempts": sum(int(record.get("retry_count") or 0) for record in selected),
    }


def select_qwen_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select the provisional 1.3M-pixel Qwen vLLM configuration."""

    return [
        record for record in records
        if int(record.get("visual_pixel_budget") or 0) == 1_300_000
    ]


def validate_inputs(
    qwen_records: list[dict[str, Any]], chandra_records: list[dict[str, Any]]
) -> list[str]:
    """Validate shared source-page invariants while allowing native resizing."""

    errors = []
    qwen = {record["page_id"]: record for record in measured(qwen_records)}
    chandra = {record["page_id"]: record for record in measured(chandra_records)}
    if set(qwen) != set(chandra):
        errors.append("Measured page IDs differ between backends")
        return errors
    for page_id in sorted(qwen):
        left = qwen[page_id]
        right = chandra[page_id]
        for field in ("pdf_manifest_value", "page_number", "render_dpi"):
            if left.get(field) != right.get(field):
                errors.append(f"{page_id}: {field} differs")
        if left.get("rendered_width") != right.get("source_width"):
            errors.append(f"{page_id}: rendered width differs")
        if left.get("rendered_height") != right.get("source_height"):
            errors.append(f"{page_id}: rendered height differs")
        if left.get("pdf_sha256") and right.get("pdf_sha256"):
            if left["pdf_sha256"] != right["pdf_sha256"]:
                errors.append(f"{page_id}: PDF SHA-256 differs")
    return errors


def paired_rows(
    qwen_records: list[dict[str, Any]], chandra_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Build page-level diagnostics without treating agreement as accuracy."""

    qwen = {record["page_id"]: record for record in measured(qwen_records)}
    chandra = {record["page_id"]: record for record in measured(chandra_records)}
    rows = []
    for page_id in sorted(set(qwen) & set(chandra)):
        qwen_text = str(qwen[page_id].get("raw_transcription") or "")
        chandra_text = str(chandra[page_id].get("markdown") or "")
        rows.append({
            "page_id": page_id,
            "qwen_characters": len(qwen_text),
            "chandra_characters": len(chandra_text),
            "qwen_repetition_ratio": repetition_ratio(qwen_text),
            "chandra_repetition_ratio": repetition_ratio(chandra_text),
            "normalized_sequence_similarity": round(
                SequenceMatcher(
                    None, normalized_text(qwen_text), normalized_text(chandra_text)
                ).ratio(),
                6,
            ),
            "qwen_truncated": bool(qwen[page_id].get("truncated")),
            "chandra_truncated": bool(chandra[page_id].get("truncated")),
            "chandra_retry_count": int(chandra[page_id].get("retry_count") or 0),
        })
    return rows


def markdown_report(summary: dict[str, Any]) -> str:
    """Render a compact report with explicit interpretation limits."""

    qwen = summary["backends"]["qwen_vllm_1.3m"]
    chandra = summary["backends"]["chandra_vllm"]
    validation = "PASS" if not summary["validation_errors"] else "FAIL"
    lines = [
        "# Qwen3-VL versus Chandra OCR 2",
        "",
        f"Shared source validation: **{validation}**",
        "",
        "Both models received the same PDF pages rendered at the same DPI. Each model "
        "then used its native image resizing. Qwen used a 1.3M visual-pixel budget and "
        "4,096 output tokens. Chandra used its official preprocessing, 12,384 output "
        "tokens, and repetition retries. These are model-native operating points, not "
        "identical generation constraints.",
        "",
        "| Metric | Qwen vLLM 1.3M | Chandra vLLM |",
        "|---|---:|---:|",
    ]
    labels = [
        ("Successful requests", "successes"),
        ("Failures", "failures"),
        ("Truncated", "truncated"),
        ("Median latency (s)", "median_latency_seconds"),
        ("Successful pages/hour", "successful_pages_per_hour"),
        ("Median output tokens", "median_output_tokens"),
        ("Median repeated-line ratio", "median_repetition_ratio"),
        ("Pages retried", "retried_pages"),
    ]
    for label, key in labels:
        lines.append(f"| {label} | {qwen.get(key)} | {chandra.get(key)} |")
    lines.extend([
        "",
        "Sequence similarity measures agreement only. It does not establish that either "
        "transcription is correct. Production quality still requires ground-truth or "
        "human review performed after extraction.",
    ])
    if summary["validation_errors"]:
        lines.extend(["", "## Validation errors", ""])
        lines.extend(f"- {error}" for error in summary["validation_errors"])
    return "\n".join(lines) + "\n"


def compare(qwen_dir: Path, chandra_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Validate, summarize, and write one comparison report."""

    qwen_records = select_qwen_records(read_jsonl(qwen_dir / "raw_results.jsonl"))
    chandra_records = read_jsonl(chandra_dir / "raw_results.jsonl")
    qwen_metadata = read_json_object(qwen_dir / "run_metadata.json")
    chandra_metadata = read_json_object(chandra_dir / "run_metadata.json")
    validation_errors = validate_inputs(qwen_records, chandra_records)
    summary = {
        "comparison": "qwen3-vl-8b-vllm-1.3m-vs-chandra-ocr-2-vllm",
        "validation_errors": validation_errors,
        "backends": {
            "qwen_vllm_1.3m": summarize(qwen_records, "raw_transcription"),
            "chandra_vllm": summarize(chandra_records, "markdown"),
        },
        "model_metadata": {
            "qwen": qwen_metadata.get("model"),
            "chandra": chandra_metadata.get("model"),
        },
        "paired_pages": paired_rows(qwen_records, chandra_records),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "summary.json", summary)
    (output_dir / "report.md").write_text(markdown_report(summary), encoding="utf-8")
    return summary


def main() -> None:
    """Run the offline comparison."""

    args = parse_args()
    summary = compare(
        args.qwen_dir.expanduser().resolve(),
        args.chandra_dir.expanduser().resolve(),
        args.output_dir.expanduser().resolve(),
    )
    if summary["validation_errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
