"""Losslessly serialize final Markdown through ordinary UTF-8 JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "markdown-jsonl-1.0"


def markdown_to_jsonl(markdown: str, metadata: dict[str, Any] | None = None) -> str:
    """Serialize Markdown with normal JSON escaping and no text rewriting."""

    record = {
        "schema_version": SCHEMA_VERSION,
        "metadata": metadata or {},
        "markdown": markdown,
    }
    return json.dumps(record, ensure_ascii=False) + "\n"


def jsonl_to_markdown(jsonl_text: str) -> str:
    """Restore the exact Markdown string from one strict JSONL record."""

    lines = [line for line in jsonl_text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError("Markdown JSONL must contain exactly one record")
    record = json.loads(lines[0])
    if not isinstance(record, dict) or set(record) != {
        "schema_version", "metadata", "markdown"
    }:
        raise ValueError("Markdown JSONL fields differ from the supported schema")
    if record["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported Markdown JSONL schema")
    if not isinstance(record["metadata"], dict) or not isinstance(record["markdown"], str):
        raise ValueError("Markdown JSONL field types are invalid")
    return record["markdown"]


def build_parser() -> argparse.ArgumentParser:
    """Build the strict one-record converter interface."""

    parser = argparse.ArgumentParser(description="Losslessly convert Markdown and JSONL.")
    parser.add_argument("mode", choices=("encode", "decode"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    """Convert one local file without altering the Markdown payload."""

    args = build_parser().parse_args()
    source = args.input.read_text(encoding="utf-8")
    rendered = (
        markdown_to_jsonl(source, {"source": str(args.input)})
        if args.mode == "encode"
        else jsonl_to_markdown(source)
    )
    args.output.write_text(rendered, encoding="utf-8", newline="")


if __name__ == "__main__":
    main()
