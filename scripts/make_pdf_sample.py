#!/usr/bin/env python3
"""Create a reproducible stratified pilot sample from PDF JSONL.GZ outputs."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

STRATA = (
    "empty_or_near_empty",
    "very_low_text_ratio",
    "table_like",
    "long_document",
    "short_normal",
    "medium_normal",
    "high_text_normal",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a PDF extraction manifest and stratified pilot sample."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path,
                        help="Root containing */pdf/*.jsonl.gz files.")
    source.add_argument("--file-list", type=Path,
                        help="Text file with one .jsonl.gz path per line.")
    parser.add_argument("--manifest", type=Path,
                        default=Path("outputs/pdf_sampling_manifest.csv"))
    parser.add_argument("--sample-csv", type=Path,
                        default=Path("samples/project2_pilot_sample.csv"))
    parser.add_argument("--sample-jsonl", type=Path,
                        default=Path("samples/project2_pilot_sample.jsonl"))
    parser.add_argument("--max-shards", type=int, default=300,
                        help="Maximum shards to inspect; 0 means all.")
    parser.add_argument("--max-records", type=int, default=20000,
                        help="Maximum unique records; 0 means all.")
    parser.add_argument("--per-stratum", type=int, default=8,
                        help="Target documents selected from each stratum.")
    parser.add_argument("--max-per-domain", type=int, default=3,
                        help="Maximum selected documents from one URL domain.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def safe_int(value: Any) -> int | None:
    try:
        return None if value in (None, "") else int(float(value))
    except (TypeError, ValueError):
        return None


def safe_float(value: Any) -> float | None:
    try:
        return None if value in (None, "") else float(value)
    except (TypeError, ValueError):
        return None


def domain_from_url(url: str) -> str:
    try:
        return urlparse(url).netloc.lower() or "unknown"
    except Exception:
        return "unknown"


def archive_from_path(path: str) -> str:
    match = re.search(r"(lac_warc_archive_\d+)", path)
    return match.group(1) if match else "unknown"


def text_features(text: str) -> dict[str, Any]:
    length = len(text)
    lines = text.splitlines()
    nonempty = [line for line in lines if line.strip()]
    digits = sum(ch.isdigit() for ch in text)
    alnum = sum(ch.isalnum() for ch in text)
    replacements = text.count("\ufffd")
    br_count = text.lower().count("<br")
    tab_count = text.count("\t")
    pipe_count = text.count("|")
    aligned_lines = sum(
        1 for line in nonempty if len(re.findall(r"\s{3,}", line)) >= 2
    )
    short_lines = sum(1 for line in nonempty if 0 < len(line.strip()) <= 3)

    table_like = (
        br_count >= 5
        or tab_count >= 5
        or pipe_count >= 10
        or aligned_lines >= 5
        or (
            len(nonempty) >= 20
            and digits / max(length, 1) >= 0.15
            and short_lines / max(len(nonempty), 1) >= 0.20
        )
    )
    suspicious = (
        replacements >= 3
        or (length >= 100 and alnum / max(length, 1) < 0.45)
    )
    return {
        "text_char_count": length,
        "line_count": len(lines),
        "digit_ratio": round(digits / max(length, 1), 5),
        "replacement_char_count": replacements,
        "table_like": table_like,
        "suspicious_text": suspicious,
    }


def classify_stratum(
    page_count: int | None,
    token_count: int | None,
    text_ratio: float | None,
    text_char_count: int,
    table_like: bool,
    suspicious_text: bool,
) -> str:
    if text_char_count < 100 or (token_count is not None and token_count < 20):
        return "empty_or_near_empty"
    if text_ratio is not None and text_ratio < 0.05:
        return "very_low_text_ratio"
    if table_like or suspicious_text:
        return "table_like"
    if page_count is not None and page_count >= 30:
        return "long_document"
    if text_ratio is not None and text_ratio >= 0.75 and text_char_count >= 1000:
        return "high_text_normal"
    if page_count is not None and page_count <= 5:
        return "short_normal"
    return "medium_normal"


def collect_shards(args: argparse.Namespace) -> list[Path]:
    if args.file_list:
        with args.file_list.open("r", encoding="utf-8") as handle:
            paths = [Path(line.strip()) for line in handle if line.strip()]
    else:
        paths = list(args.root.glob("*/pdf/*.jsonl.gz"))

    paths = sorted({path.resolve() for path in paths})
    rng = random.Random(args.seed)
    rng.shuffle(paths)
    if args.max_shards > 0:
        paths = paths[:args.max_shards]
    if not paths:
        raise FileNotFoundError("No PDF .jsonl.gz output files were found.")
    return paths


def record_key(record: dict[str, Any], shard: Path, line_no: int) -> str:
    record_id = str(record.get("id") or "").strip()
    if record_id:
        return f"id:{record_id}"
    url = str(record.get("url") or "").strip()
    date = str(record.get("date") or "").strip()
    if url:
        return f"url:{url}|date:{date}"
    return f"source:{shard}|line:{line_no}"


def build_manifest(shards: list[Path], max_records: int):
    rows: list[dict[str, Any]] = []
    raw_by_key: dict[str, dict[str, Any]] = {}
    stats: Counter = Counter()
    seen: set[str] = set()

    for shard_index, shard in enumerate(shards, start=1):
        try:
            with gzip.open(shard, "rt", encoding="utf-8", errors="replace") as handle:
                for line_no, line in enumerate(handle, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    stats["lines_seen"] += 1
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        stats["bad_json_lines"] += 1
                        continue
                    if not isinstance(record, dict):
                        stats["non_object_records"] += 1
                        continue

                    key = record_key(record, shard, line_no)
                    if key in seen:
                        stats["duplicates_skipped"] += 1
                        continue
                    seen.add(key)

                    text = str(record.get("text") or "")
                    page_count = safe_int(record.get("page_count"))
                    token_count = safe_int(record.get("token_count"))
                    text_ratio = safe_float(record.get("text_ratio"))
                    features = text_features(text)
                    url = str(record.get("url") or "")
                    warc_path = str(record.get("file_path") or "")
                    stratum = classify_stratum(
                        page_count,
                        token_count,
                        text_ratio,
                        features["text_char_count"],
                        features["table_like"],
                        features["suspicious_text"],
                    )

                    row = {
                        "sample_key": key,
                        "source_jsonl_gz": str(shard),
                        "source_line_number": line_no,
                        "archive": archive_from_path(warc_path or str(shard)),
                        "id": record.get("id", ""),
                        "url": url,
                        "domain": domain_from_url(url),
                        "date": record.get("date", ""),
                        "content_type": record.get("content_type", ""),
                        "mime_type": record.get("mime_type", ""),
                        "source_warc_path": warc_path,
                        "page_count": page_count if page_count is not None else "",
                        "text_ratio": text_ratio if text_ratio is not None else "",
                        "extraction_method": record.get("extraction_method", ""),
                        "edu_score": record.get("edu_score", ""),
                        "edu_int_score": record.get("edu_int_score", ""),
                        "token_count": token_count if token_count is not None else "",
                        "text_char_count": features["text_char_count"],
                        "line_count": features["line_count"],
                        "digit_ratio": features["digit_ratio"],
                        "replacement_char_count": features["replacement_char_count"],
                        "table_like": features["table_like"],
                        "suspicious_text": features["suspicious_text"],
                        "stratum": stratum,
                        "text_preview": re.sub(r"\s+", " ", text[:500]).strip(),
                    }
                    rows.append(row)
                    raw_by_key[key] = record
                    stats[f"stratum_{stratum}"] += 1
                    stats["unique_records"] += 1
                    if max_records > 0 and len(rows) >= max_records:
                        return rows, raw_by_key, stats
        except (OSError, EOFError) as exc:
            stats["unreadable_shards"] += 1
            print(f"WARNING: Could not read {shard}: {exc}", file=sys.stderr)

        if shard_index % 25 == 0:
            print(
                f"Scanned {shard_index}/{len(shards)} shards; "
                f"{len(rows)} unique records collected.",
                file=sys.stderr,
            )

    return rows, raw_by_key, stats


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows available for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def stratified_sample(rows, per_stratum: int, max_per_domain: int, seed: int):
    rng = random.Random(seed)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["stratum"])].append(row)
    for group in grouped.values():
        rng.shuffle(group)

    selected = []
    selected_keys = set()
    domain_counts: Counter = Counter()

    for stratum in STRATA:
        count = 0
        for row in grouped.get(stratum, []):
            key = str(row["sample_key"])
            domain = str(row["domain"])
            if key in selected_keys or domain_counts[domain] >= max_per_domain:
                continue
            chosen = dict(row)
            chosen["selection_reason"] = f"stratified:{stratum}"
            selected.append(chosen)
            selected_keys.add(key)
            domain_counts[domain] += 1
            count += 1
            if count >= per_stratum:
                break

    counts = Counter(row["stratum"] for row in selected)
    for stratum in STRATA:
        needed = per_stratum - counts[stratum]
        if needed <= 0:
            continue
        for row in grouped.get(stratum, []):
            key = str(row["sample_key"])
            if key in selected_keys:
                continue
            chosen = dict(row)
            chosen["selection_reason"] = (
                f"stratified:{stratum};domain_cap_relaxed"
            )
            selected.append(chosen)
            selected_keys.add(key)
            needed -= 1
            if needed <= 0:
                break
    return selected


def write_sample_jsonl(path: Path, selected, raw_by_key) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in selected:
            key = str(row["sample_key"])
            output = {
                "sampling_metadata": {
                    "sample_key": key,
                    "stratum": row["stratum"],
                    "selection_reason": row["selection_reason"],
                    "source_jsonl_gz": row["source_jsonl_gz"],
                    "source_line_number": row["source_line_number"],
                },
                "record": raw_by_key[key],
            }
            handle.write(json.dumps(output, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    shards = collect_shards(args)
    print(f"Inspecting {len(shards)} JSONL.GZ shards.", file=sys.stderr)
    rows, raw_by_key, stats = build_manifest(shards, args.max_records)
    if not rows:
        print("ERROR: No valid records were collected.", file=sys.stderr)
        return 1

    write_csv(args.manifest, rows)
    selected = stratified_sample(
        rows, args.per_stratum, args.max_per_domain, args.seed
    )
    write_csv(args.sample_csv, selected)
    write_sample_jsonl(args.sample_jsonl, selected, raw_by_key)

    print("\nSampling summary")
    print("----------------")
    print(f"Shards inspected:       {len(shards)}")
    print(f"Unique records scanned: {len(rows)}")
    print(f"Pilot records selected: {len(selected)}")
    print(f"Manifest:               {args.manifest}")
    print(f"Sample CSV:             {args.sample_csv}")
    print(f"Sample JSONL:           {args.sample_jsonl}")

    print("\nAvailable records by stratum")
    for stratum in STRATA:
        print(f"  {stratum:24s} {stats[f'stratum_{stratum}']}")

    selected_counts = Counter(row["stratum"] for row in selected)
    print("\nSelected records by stratum")
    for stratum in STRATA:
        print(f"  {stratum:24s} {selected_counts[stratum]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
