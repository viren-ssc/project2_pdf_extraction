"""Bounded top-level JSON scanning for legacy publication and plan metadata.

Skipped values are scanned in 64 KiB blocks without building their object graph.
The publication reader keeps coarse shard metadata and discards legacy assets.
The plan reader keeps identity/owner fields and discards source occurrence lists.
"""

from __future__ import annotations
import json
from pathlib import Path


def iter_top_level_objects(handle, *, keep=None, skip=()):
    def characters():
        while block := handle.read(65536):
            yield from block

    chars = iter(characters())

    def nonspace(required=True):
        for char in chars:
            if not char.isspace():
                return char
        if required:
            raise ValueError("Truncated JSON object")
        return None

    while (char := nonspace(False)) is not None:
        if char != "{":
            raise ValueError("Expected a top-level JSON object")
        result = {}
        char = nonspace()
        while char != "}":
            if char != '"':
                raise ValueError("Invalid JSON object key")
            key_chars = ['"']
            escaped = False
            for char in chars:
                key_chars.append(char)
                if char == '"' and not escaped:
                    break
                escaped = char == "\\" and not escaped
            else:
                raise ValueError("Truncated JSON object key")
            key = json.loads("".join(key_chars))
            retained = key not in skip and (keep is None or key in keep)
            if nonspace() != ":":
                raise ValueError("Invalid JSON object delimiter")
            value = []
            depth = 0
            quoted = escaped = False
            for char in chars:
                if not quoted and depth == 0 and char in ",}":
                    break
                if retained:
                    value.append(char)
                if quoted:
                    if char == '"' and not escaped:
                        quoted = False
                    escaped = char == "\\" and not escaped
                elif char == '"':
                    quoted = True
                    escaped = False
                elif char in "[{":
                    depth += 1
                elif char in "]}":
                    depth -= 1
                    if depth < 0:
                        raise ValueError("Invalid JSON object nesting")
            else:
                raise ValueError("Truncated JSON object value")
            if retained:
                result[key] = json.loads("".join(value))
            if char == ",":
                char = nonspace()
                if char == "}":
                    raise ValueError("Trailing JSON object comma")
        yield result


def load_publication_manifest(path: Path) -> dict:
    if not path.exists():
        return {"shards": []}
    with path.open(encoding="utf-8") as handle:
        objects = iter_top_level_objects(handle, skip={"assets"})
        result = next(objects, None)
        if result is None or next(objects, None) is not None:
            raise ValueError("Expected one publication manifest")
    if not isinstance(result.get("shards"), list):
        raise ValueError("Publication manifest lacks shards")
    if result.get("publication_layout") not in {None, "publication-layout-2"}:
        raise ValueError("Unsupported publication layout")
    return result
