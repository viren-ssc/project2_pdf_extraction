"""Compare existing Qwen vLLM results with a Chandra OCR 2 run."""

from __future__ import annotations

import argparse
import statistics
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from qwen3_vl_handwriting_benchmark import read_json_object, read_jsonl, write_json


QWEN_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
CHANDRA_MODEL_ID = "datalab-to/chandra-ocr-2"
CHANDRA_MODEL_REVISION = "af93b47dba1b47b6640c86ccf487ed2260ab9a09"
QWEN_PIXEL_BUDGET = 1_300_000
QWEN_MAX_NEW_TOKENS = 4096
CHANDRA_MAX_OUTPUT_TOKENS = 12_384
RENDER_DPI = 200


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
        if int(record.get("visual_pixel_budget") or 0) == QWEN_PIXEL_BUDGET
    ]


def duplicate_page_ids(records: list[dict[str, Any]]) -> list[str]:
    """Return measured page IDs that appear more than once."""

    counts = Counter(str(record.get("page_id")) for record in measured(records))
    return sorted(page_id for page_id, count in counts.items() if count > 1)


def valid_legacy_qwen_attestation(summary: dict[str, Any] | None) -> bool:
    """Recognize the corrected report for the documented legacy wrapper bug."""

    if not summary:
        return False
    comparison = summary.get("comparison") or {}
    backend = (summary.get("backends") or {}).get("vllm") or {}
    acceptance = (summary.get("acceptance_checks") or {}).get("vllm") or {}
    return bool(
        comparison.get("complete")
        and not comparison.get("issues")
        and backend.get("benchmark_status") == "success"
        and backend.get("attempted_pages") == backend.get("successful_pages")
        and backend.get("failed_pages") == 0
        and acceptance.get("comparison_eligible")
        and acceptance.get("run_complete")
    )


def validate_metadata(
    qwen: dict[str, Any],
    chandra: dict[str, Any],
    qwen_attestation: dict[str, Any] | None = None,
) -> list[str]:
    """Validate completed runs and their fixed comparison configurations."""

    errors = []
    expected = (
        ("Qwen", qwen, "vllm", QWEN_MODEL_ID),
        ("Chandra", chandra, "chandra_vllm", CHANDRA_MODEL_ID),
    )
    for label, metadata, backend, model_id in expected:
        if metadata.get("backend") != backend:
            errors.append(f"{label} metadata backend must be {backend}")
        if metadata.get("benchmark_status") != "success" or not metadata.get(
            "completed"
        ):
            errors.append(f"{label} benchmark is not complete and successful")
        wrapper_valid = (
            metadata.get("wrapper_finalized")
            and metadata.get("wrapper_exit_code") == 0
        )
        legacy_attested = label == "Qwen" and valid_legacy_qwen_attestation(
            qwen_attestation
        )
        if not wrapper_valid and not legacy_attested:
            errors.append(f"{label} wrapper finalization is not valid")
        model = metadata.get("model") or {}
        if model.get("model_id") != model_id:
            errors.append(f"{label} model ID differs from the expected checkpoint")
        if not model.get("checkpoint_revision"):
            errors.append(f"{label} checkpoint revision is missing")
        if metadata.get("render_dpi") != RENDER_DPI:
            errors.append(f"{label} render DPI must be {RENDER_DPI}")

    if QWEN_PIXEL_BUDGET not in (qwen.get("pixel_budgets") or []):
        errors.append("Qwen metadata does not include the 1.3M pixel budget")
    if qwen.get("max_new_tokens") != QWEN_MAX_NEW_TOKENS:
        errors.append("Qwen output-token limit must be 4096")
    if chandra.get("max_output_tokens") != CHANDRA_MAX_OUTPUT_TOKENS:
        errors.append("Chandra output-token limit must be 12384")
    chandra_model = chandra.get("model") or {}
    if chandra_model.get("checkpoint_revision") != CHANDRA_MODEL_REVISION:
        errors.append("Chandra checkpoint revision differs from the pinned revision")
    if chandra.get("prompt_type") != "ocr_layout":
        errors.append("Chandra prompt type must be ocr_layout")
    if qwen.get("manifest_sha256") != chandra.get("manifest_sha256"):
        errors.append("Manifest SHA-256 differs between backends")
    return errors


def validate_inputs(
    qwen_records: list[dict[str, Any]], chandra_records: list[dict[str, Any]]
) -> list[str]:
    """Validate shared source-page invariants while allowing native resizing."""

    errors = []
    for label, records, backend in (
        ("Qwen", qwen_records, "vllm"),
        ("Chandra", chandra_records, "chandra_vllm"),
    ):
        duplicates = duplicate_page_ids(records)
        if duplicates:
            errors.append(
                f"{label} has duplicate measured page IDs: {', '.join(duplicates)}"
            )
        wrong_backends = sorted({
            str(record.get("backend"))
            for record in records
            if record.get("backend") != backend
        })
        if wrong_backends:
            errors.append(f"{label} records contain the wrong backend")
    if errors:
        return errors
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
        if left.get("visual_pixel_budget") != QWEN_PIXEL_BUDGET:
            errors.append(f"{page_id}: Qwen pixel budget differs")
    return errors


def validate_record_configuration(
    records: list[dict[str, Any]],
    metadata: dict[str, Any],
    label: str,
) -> list[str]:
    """Ensure measured records agree with their declared run configuration."""

    errors = []
    selected = measured(records)
    expected_prompt = metadata.get("prompt")
    if not expected_prompt:
        errors.append(f"{label} metadata prompt is missing")
    elif any(record.get("prompt") != expected_prompt for record in selected):
        errors.append(f"{label} record prompts differ from metadata")
    if label == "Qwen":
        if any(
            record.get("max_new_tokens") != QWEN_MAX_NEW_TOKENS
            for record in selected
        ):
            errors.append("Qwen record output-token limits differ from metadata")
    else:
        if any(
            record.get("max_output_tokens") != CHANDRA_MAX_OUTPUT_TOKENS
            for record in selected
        ):
            errors.append("Chandra record output-token limits differ from metadata")
        if any(record.get("prompt_type") != "ocr_layout" for record in selected):
            errors.append("Chandra record prompt types differ from metadata")
    return errors


def source_identity_summary(
    qwen_records: list[dict[str, Any]], chandra_records: list[dict[str, Any]]
) -> dict[str, str]:
    """Describe whether PDF bytes can be proven identical across historical runs."""

    qwen = measured(qwen_records)
    chandra = measured(chandra_records)
    if not qwen or not chandra:
        return {
            "status": "unverifiable",
            "reason": "One or both backends have no measured records",
        }
    if not all(record.get("pdf_sha256") for record in qwen):
        return {
            "status": "unverifiable",
            "reason": (
                "Historical Qwen records do not contain PDF SHA-256 values. "
                "Manifest, page, DPI, and render dimensions are checked instead."
            ),
        }
    qwen_hashes = {record["page_id"]: record["pdf_sha256"] for record in qwen}
    chandra_hashes = {record["page_id"]: record.get("pdf_sha256") for record in chandra}
    if qwen_hashes == chandra_hashes:
        return {"status": "verified", "reason": "PDF SHA-256 values match"}
    return {"status": "failed", "reason": "PDF SHA-256 values differ"}


def qwen_wrapper_provenance(
    metadata: dict[str, Any], legacy_attested: bool
) -> str:
    """Label valid finalized, valid legacy, and invalid wrapper evidence."""

    if metadata.get("wrapper_finalized") and metadata.get("wrapper_exit_code") == 0:
        return "finalized_wrapper_metadata"
    if legacy_attested:
        return "corrected_parent_summary_attestation"
    return "invalid_or_unattested_wrapper_metadata"


def paired_rows(
    qwen_records: list[dict[str, Any]], chandra_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Build page-level diagnostics without treating agreement as accuracy."""

    qwen = {record["page_id"]: record for record in measured(qwen_records)}
    chandra = {record["page_id"]: record for record in measured(chandra_records)}
    rows = []
    for page_id in sorted(set(qwen) & set(chandra)):
        qwen_record = qwen[page_id]
        chandra_record = chandra[page_id]
        qwen_text = str(qwen_record.get("raw_transcription") or "")
        chandra_text = str(chandra_record.get("markdown") or "")
        qwen_failed = bool(qwen_record.get("error"))
        chandra_failed = bool(chandra_record.get("error"))
        normalized_qwen = normalized_text(qwen_text)
        normalized_chandra = normalized_text(chandra_text)
        similarity = None
        if not qwen_failed and not chandra_failed and normalized_qwen and normalized_chandra:
            similarity = round(
                SequenceMatcher(None, normalized_qwen, normalized_chandra).ratio(),
                6,
            )
        rows.append({
            "page_id": page_id,
            "qwen_failed": qwen_failed,
            "chandra_failed": chandra_failed,
            "qwen_characters": len(qwen_text),
            "chandra_characters": len(chandra_text),
            "qwen_repetition_ratio": repetition_ratio(qwen_text),
            "chandra_repetition_ratio": repetition_ratio(chandra_text),
            "normalized_sequence_similarity": similarity,
            "qwen_truncated": bool(qwen_record.get("truncated")),
            "chandra_truncated": bool(chandra_record.get("truncated")),
            "chandra_retry_count": int(chandra_record.get("retry_count") or 0),
        })
    return rows


def markdown_report(summary: dict[str, Any]) -> str:
    """Render a compact report with explicit interpretation limits."""

    qwen = summary["backends"]["qwen_vllm_1.3m"]
    chandra = summary["backends"]["chandra_vllm"]
    validation = "PASS" if not summary["validation_errors"] else "FAIL"
    source_identity = summary["source_identity"]
    lines = [
        "# Qwen3-VL versus Chandra OCR 2",
        "",
        f"Comparison validation: **{validation}**",
        "",
        f"PDF byte identity: **{source_identity['status'].upper()}**. "
        f"{source_identity['reason']}",
        "",
        "Qwen wrapper provenance: " + summary["qwen_wrapper_provenance"] + ".",
        "",
        "The records identify the same manifest paths, page numbers, render DPI, and "
        "render dimensions; historical PDF-byte identity remains subject to the status "
        "above. Each model then used its native image resizing. Qwen used a 1.3M "
        "visual-pixel budget and 4,096 output tokens. Chandra used its official "
        "preprocessing, 12,384 output tokens, and repetition retries. These are "
        "model-native operating points, not identical generation constraints.",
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
    qwen_summary_path = qwen_dir.parent / "summary.json"
    qwen_attestation = (
        read_json_object(qwen_summary_path) if qwen_summary_path.is_file() else None
    )
    legacy_qwen_attested = valid_legacy_qwen_attestation(qwen_attestation)
    validation_errors = validate_metadata(
        qwen_metadata, chandra_metadata, qwen_attestation
    )
    validation_errors.extend(validate_inputs(qwen_records, chandra_records))
    validation_errors.extend(
        validate_record_configuration(qwen_records, qwen_metadata, "Qwen")
    )
    validation_errors.extend(
        validate_record_configuration(chandra_records, chandra_metadata, "Chandra")
    )
    expected_pages = qwen_metadata.get("selected_pages")
    if expected_pages is not None and len(measured(qwen_records)) != expected_pages:
        validation_errors.append("Qwen measured record count differs from metadata")
    expected_chandra_pages = chandra_metadata.get("measured_requests")
    if (
        expected_chandra_pages is not None
        and len(measured(chandra_records)) != expected_chandra_pages
    ):
        validation_errors.append("Chandra measured record count differs from metadata")
    source_identity = source_identity_summary(qwen_records, chandra_records)
    if source_identity["status"] == "failed":
        validation_errors.append(source_identity["reason"])
    summary = {
        "comparison": "qwen3-vl-8b-vllm-1.3m-vs-chandra-ocr-2-vllm",
        "validation_errors": validation_errors,
        "source_identity": source_identity,
        "qwen_wrapper_provenance": qwen_wrapper_provenance(
            qwen_metadata, legacy_qwen_attested
        ),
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
