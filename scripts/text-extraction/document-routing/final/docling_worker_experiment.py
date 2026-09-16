#!/usr/bin/env python3

"""Compare cold and persistent Docling converters over an immutable job list."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable

from pipeline import create_docling_converter, read_json, run_docling_extraction


SCHEMA_VERSION = "docling-worker-experiment-1.0"


def read_jobs(path: Path) -> list[dict[str, Any]]:
    jobs = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"Expected object at {path}:{line_number}")
        jobs.append(value)
    return jobs


def run_experiment(
    jobs: list[dict[str, Any]],
    output_root: Path,
    mode: str,
    languages: list[str],
    timeout_seconds: int,
    *,
    converter_factory: Callable[[list[str], bool, int], Any] = create_docling_converter,
    extractor: Callable[..., None] = run_docling_extraction,
) -> dict[str, Any]:
    """Run jobs sequentially and retain converter initialization telemetry."""

    if mode not in {"cold", "persistent"}:
        raise ValueError("Mode must be cold or persistent")
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=False)
    converters: dict[bool, Any] = {}
    results = []
    initialization_count = 0
    for index, job in enumerate(jobs, 1):
        pdf = Path(str(job["pdf"])).expanduser().resolve(strict=True)
        inspection_path = Path(str(job["inspection_json"])).expanduser().resolve(
            strict=True
        )
        inspection = read_json(inspection_path)
        scan_mode = bool(inspection.get("document_is_scanned_candidate"))
        if mode == "persistent" and scan_mode in converters:
            converter = converters[scan_mode]
            reused = True
        else:
            converter = converter_factory(languages, scan_mode, timeout_seconds)
            initialization_count += 1
            reused = False
            if mode == "persistent":
                converters[scan_mode] = converter
        output_folder = output_root / f"document-{index:06d}"
        started = time.perf_counter()
        status = "success"
        error = None
        try:
            extractor(
                pdf_path=pdf,
                output_folder=output_folder,
                inspection_path=inspection_path,
                languages=languages,
                chandra_routing_mode="shadow",
                force_chandra_pages=set(),
                docling_timeout_seconds=timeout_seconds,
                converter=converter,
            )
        except Exception as exception:
            status = "failed"
            error = f"{type(exception).__name__}: {exception}"
        results.append({
            "document_index": index,
            "pdf": str(pdf),
            "scan_mode": scan_mode,
            "converter_reused": reused,
            "runtime_seconds": round(time.perf_counter() - started, 6),
            "status": status,
            "error": error,
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "documents": len(jobs),
        "converter_initializations": initialization_count,
        "successes": sum(result["status"] == "success" for result in results),
        "results": results,
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs-jsonl", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("cold", "persistent"), required=True)
    parser.add_argument("--languages", nargs="+", default=["eng", "fra"])
    parser.add_argument("--timeout-seconds", type=int, default=600)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    result = run_experiment(
        read_jobs(args.jobs_jsonl),
        args.output_root,
        args.mode,
        args.languages,
        args.timeout_seconds,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0 if result["successes"] == result["documents"] else 1


if __name__ == "__main__":
    raise SystemExit(main())