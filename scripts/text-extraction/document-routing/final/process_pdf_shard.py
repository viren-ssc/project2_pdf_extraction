"""Process a bounded PDF shard while reusing Docling model instances."""

from __future__ import annotations

import argparse
import gc
import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import pipeline

try:
    import resource
except ImportError:
    resource = None


@dataclass
class PdfWorkItem:
    """One independently tracked PDF in a persistent worker shard."""

    list_index: int
    pdf_path: Path
    output_folder: Path
    inspection: dict[str, Any]

    @property
    def page_count(self) -> int:
        return int(self.inspection.get("page_count", 0) or 0)

    @property
    def force_full_page_ocr(self) -> bool:
        return bool(
            self.inspection.get("document_is_scanned_candidate", False)
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Process one PDF-list shard with persistent Docling workers."
    )
    parser.add_argument("--pdf-list", type=Path, required=True)
    parser.add_argument("--pdf-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--rag-python", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-size", type=int, default=20)
    parser.add_argument("--run-prefix", default="persistent_docling")
    parser.add_argument("--languages", nargs="+", default=["eng", "fra"])
    parser.add_argument("--max-documents-per-converter", type=int, default=25)
    parser.add_argument("--max-pages-per-converter", type=int, default=500)
    parser.add_argument("--max-file-size", type=int, default=100 * 1024 * 1024)
    parser.add_argument("--max-num-pages", type=int, default=500)
    parser.add_argument("--rss-warning-mb", type=int, default=6500)
    parser.add_argument("--inspection-timeout-seconds", type=int, default=600)
    parser.add_argument("--finalize-chartless", action="store_true")
    return parser


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def safe_stem(pdf_name: str) -> str:
    stem = Path(pdf_name).stem
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return cleaned or "pdf"


def load_shard(args: argparse.Namespace) -> list[tuple[int, str]]:
    if args.shard_index < 0:
        raise ValueError("--shard-index must be zero or greater.")

    if args.shard_size < 1:
        raise ValueError("--shard-size must be at least one.")

    entries = [
        line.strip()
        for line in args.pdf_list.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    start = args.shard_index * args.shard_size
    return list(enumerate(entries[start:start + args.shard_size], start=start))


def validate_limits(args: argparse.Namespace) -> None:
    if (
        args.run_prefix in {".", ".."}
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run_prefix)
    ):
        raise ValueError(
            "--run-prefix may contain only letters, numbers, periods, "
            "underscores, and hyphens."
        )

    positive_limits = {
        "--max-documents-per-converter": args.max_documents_per_converter,
        "--max-pages-per-converter": args.max_pages_per_converter,
        "--max-file-size": args.max_file_size,
        "--max-num-pages": args.max_num_pages,
    }

    for option, value in positive_limits.items():
        if value < 1:
            raise ValueError(f"{option} must be at least one.")

    if args.rss_warning_mb < 0:
        raise ValueError("--rss-warning-mb cannot be negative.")

    if args.inspection_timeout_seconds < 1:
        raise ValueError("--inspection-timeout-seconds must be at least one.")


def resolve_pdf(pdf_root: Path, entry: str) -> Path:
    if entry in {".", ".."} or "/" in entry or "\\" in entry:
        raise ValueError(f"Unsafe PDF manifest entry: {entry}")

    pdf_path = (pdf_root / entry).resolve(strict=True)

    if pdf_path.parent != pdf_root:
        raise ValueError(f"PDF path escapes the expected root: {pdf_path}")

    return pdf_path


def inspect_pdf(
    item_index: int,
    entry: str,
    args: argparse.Namespace,
    pdf_root: Path,
    output_root: Path,
) -> PdfWorkItem:
    pdf_path = resolve_pdf(pdf_root, entry)

    if pdf_path.stat().st_size > args.max_file_size:
        raise RuntimeError(
            f"PDF exceeds the {args.max_file_size}-byte file-size limit."
        )

    run_name = f"{args.run_prefix}_{item_index + 1:06d}_{safe_stem(entry)}"
    output_folder = (output_root / run_name).resolve()

    if output_folder.parent != output_root:
        raise ValueError(f"Output path escapes the expected root: {output_folder}")

    if output_folder.exists():
        raise FileExistsError(
            f"Output folder already exists: {output_folder}. "
            "Use a new run prefix or move the previous benchmark output."
        )

    output_folder.mkdir(parents=True)
    command = [
        str(args.rag_python),
        str(Path(pipeline.__file__).resolve()),
        "inspect",
        "--pdf",
        str(pdf_path),
        "--output-folder",
        str(output_folder),
        "--max-pages",
        str(args.max_num_pages),
    ]

    try:
        subprocess.run(
            command,
            check=True,
            timeout=args.inspection_timeout_seconds,
        )
        inspection_path = output_folder / "pymupdf_inspection.json"
        inspection = pipeline.read_json(inspection_path)
    except Exception as error:
        write_json(
            output_folder / "worker_result.json",
            {
                "list_index": item_index,
                "manifest_entry": entry,
                "status": "failure",
                "failed_stage": "inspection",
                "error": str(error),
            },
        )
        raise

    return PdfWorkItem(item_index, pdf_path, output_folder, inspection)


def bounded_batches(
    items: list[PdfWorkItem],
    max_documents: int,
    max_pages: int,
) -> Iterator[list[PdfWorkItem]]:
    batch: list[PdfWorkItem] = []
    pages = 0

    for item in items:
        would_exceed = batch and (
            len(batch) >= max_documents
            or pages + item.page_count > max_pages
        )

        if would_exceed:
            yield batch
            batch = []
            pages = 0

        batch.append(item)
        pages += item.page_count

    if batch:
        yield batch


def peak_rss_mb() -> float:
    # Linux reports ru_maxrss in KiB. The benchmark runs only on the SSC Linux
    # cluster, so retaining this direct measurement avoids an extra dependency.
    if resource is None:
        return 0.0

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def normalized_conversion_status(result: Any) -> str:
    status = getattr(result, "status", "")
    value = getattr(status, "value", status)
    normalized = str(value).strip().lower().replace(" ", "_")
    return normalized.rsplit(".", maxsplit=1)[-1]


def conversion_outcome(result: Any) -> str:
    status = normalized_conversion_status(result)

    if status == "success" and getattr(result, "document", None) is not None:
        return "success"

    if (
        status == "partial_success"
        and getattr(result, "document", None) is not None
    ):
        return "partial_success"

    return "failure"


def record_failure(
    item: PdfWorkItem,
    error: str,
    stage: str,
    worker_results: list[dict[str, Any]],
) -> None:
    result = {
        "list_index": item.list_index,
        "source_pdf": str(item.pdf_path),
        "output_folder": str(item.output_folder),
        "status": "failure",
        "failed_stage": stage,
        "error": error,
    }
    write_json(item.output_folder / "worker_result.json", result)
    worker_results.append(result)


def save_conversion_result(
    item: PdfWorkItem,
    conversion_result: Any,
    conversion_seconds: float,
    outcome: str,
    args: argparse.Namespace,
    worker_results: list[dict[str, Any]],
) -> None:
    pipeline.save_docling_conversion_result(
        pdf_path=item.pdf_path,
        output_folder=item.output_folder,
        inspection=item.inspection,
        conversion_result=conversion_result,
        docling_runtime=conversion_seconds,
    )
    pipeline.run_form_processing(item.output_folder, schema_path=None)
    chart_tasks_path = item.output_folder / "chart_tasks.jsonl"
    chartless = not chart_tasks_path.read_text(
        encoding="utf-8"
    ).strip()
    chartless_finalized = chartless and args.finalize_chartless

    if chartless_finalized:
        pipeline.run_finalize(
            argparse.Namespace(output_folder=item.output_folder)
        )

    result = {
        "list_index": item.list_index,
        "source_pdf": str(item.pdf_path),
        "output_folder": str(item.output_folder),
        "status": outcome,
        "conversion_status": normalized_conversion_status(conversion_result),
        "conversion_errors": pipeline.serialize_docling_value(
            getattr(conversion_result, "errors", [])
        ),
        "pages": item.page_count,
        "force_full_page_ocr": item.force_full_page_ocr,
        "docling_conversion_seconds": round(conversion_seconds, 4),
        "chartless_finalized": chartless_finalized,
    }
    write_json(item.output_folder / "worker_result.json", result)
    worker_results.append(result)


def process_batch(
    batch: list[PdfWorkItem],
    args: argparse.Namespace,
    worker_results: list[dict[str, Any]],
) -> dict[str, Any]:
    force_full_page_ocr = batch[0].force_full_page_ocr
    converter_started = time.perf_counter()
    converter = pipeline.create_docling_converter(
        languages=args.languages,
        force_full_page_ocr=force_full_page_ocr,
    )
    converter_initialization_seconds = time.perf_counter() - converter_started
    batch_started = time.perf_counter()
    iterator = iter(
        converter.convert_all(
            [item.pdf_path for item in batch],
            raises_on_error=False,
            max_num_pages=args.max_num_pages,
            max_file_size=args.max_file_size,
        )
    )

    for position, item in enumerate(batch):
        conversion_started = time.perf_counter()

        try:
            conversion_result = next(iterator)
            conversion_seconds = time.perf_counter() - conversion_started

            outcome = conversion_outcome(conversion_result)

            if outcome == "failure":
                errors = pipeline.serialize_docling_value(
                    getattr(conversion_result, "errors", [])
                )
                raise RuntimeError(f"Docling conversion failed: {errors}")

            save_conversion_result(
                item,
                conversion_result,
                conversion_seconds,
                outcome,
                args,
                worker_results,
            )
        except StopIteration:
            record_failure(
                item,
                "Docling returned fewer results than inputs.",
                "docling_convert_all",
                worker_results,
            )

            for remaining in batch[position + 1:]:
                record_failure(
                    remaining,
                    "Docling returned fewer results than inputs.",
                    "docling_convert_all",
                    worker_results,
                )
            break
        except Exception as error:
            record_failure(
                item,
                str(error),
                "docling_or_output",
                worker_results,
            )

    batch_result = {
        "documents": len(batch),
        "pages": sum(item.page_count for item in batch),
        "force_full_page_ocr": force_full_page_ocr,
        "converter_initialization_seconds": round(
            converter_initialization_seconds,
            4,
        ),
        "elapsed_seconds": round(time.perf_counter() - batch_started, 4),
        "peak_rss_mb": round(peak_rss_mb(), 2),
        "rss_warning_exceeded": bool(
            args.rss_warning_mb and peak_rss_mb() >= args.rss_warning_mb
        ),
    }
    del iterator, converter
    gc.collect()
    return batch_result


def main() -> None:
    args = build_parser().parse_args()
    pdf_list = args.pdf_list.expanduser().resolve(strict=True)
    pdf_root = args.pdf_root.expanduser().resolve(strict=True)
    output_root = args.output_root.expanduser().resolve()
    args.rag_python = args.rag_python.expanduser().resolve(strict=True)
    args.pdf_list = pdf_list
    output_root.mkdir(parents=True, exist_ok=True)
    validate_limits(args)

    shard_entries = load_shard(args)

    if not shard_entries:
        raise RuntimeError(f"Shard {args.shard_index} is empty.")

    worker_started = time.perf_counter()
    worker_results: list[dict[str, Any]] = []
    ready_items: list[PdfWorkItem] = []

    for item_index, entry in shard_entries:
        try:
            ready_items.append(
                inspect_pdf(
                    item_index,
                    entry,
                    args,
                    pdf_root,
                    output_root,
                )
            )
        except Exception as error:
            worker_results.append(
                {
                    "list_index": item_index,
                    "manifest_entry": entry,
                    "status": "failure",
                    "failed_stage": "inspection",
                    "error": str(error),
                }
            )

    batches: list[dict[str, Any]] = []

    for ocr_mode in (False, True):
        mode_items = [
            item for item in ready_items
            if item.force_full_page_ocr is ocr_mode
        ]

        for batch in bounded_batches(
            mode_items,
            args.max_documents_per_converter,
            args.max_pages_per_converter,
        ):
            try:
                batches.append(process_batch(batch, args, worker_results))
            except Exception as error:
                for item in batch:
                    if not any(
                        result.get("list_index") == item.list_index
                        for result in worker_results
                    ):
                        record_failure(
                            item,
                            str(error),
                            "converter_batch",
                            worker_results,
                        )

    success_count = sum(
        result.get("status") == "success" for result in worker_results
    )
    partial_count = sum(
        result.get("status") == "partial_success"
        for result in worker_results
    )
    summary = {
        "shard_index": args.shard_index,
        "shard_size": len(shard_entries),
        "configured_shard_size": args.shard_size,
        "max_documents_per_converter": args.max_documents_per_converter,
        "max_pages_per_converter": args.max_pages_per_converter,
        "max_file_size": args.max_file_size,
        "max_num_pages": args.max_num_pages,
        "rss_warning_mb": args.rss_warning_mb,
        "successful_pdfs": success_count,
        "partial_pdfs": partial_count,
        "failed_pdfs": len(worker_results) - success_count - partial_count,
        "elapsed_seconds": round(time.perf_counter() - worker_started, 4),
        "peak_rss_mb": round(peak_rss_mb(), 2),
        "converter_batches": batches,
        "results": worker_results,
    }
    summary_path = output_root / "worker-summaries" / (
        f"{args.run_prefix}_shard_{args.shard_index:04d}.json"
    )
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
