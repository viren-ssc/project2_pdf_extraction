"""Parquet rows, TAR visual assets, verification and shard publication.

One Parquet row holds one CanonicalDocument. Scalar fields that are useful
for filtering are typed columns; the heterogeneous structured parts are JSON
columns, so ``row_to_document`` reconstructs the exact document dictionary.
Retained visual assets are content-addressed TAR members
(``images/<sha256><suffix>``); a visual references its member and TAR shard.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from resource_admission import mkdir as resource_mkdir
from common import CHART_CLASSES, MAP_CLASSES, PHOTOGRAPH_CLASSES

ROW_SCHEMA_VERSION = "s1-canonical-row-1.2"
COVERAGE_JSON_ROW_SCHEMA_VERSION = "s1-canonical-row-1.1"
LEGACY_ROW_SCHEMA_VERSION = "s1-canonical-row-1.0"
RETAINED_VISUAL_CLASSES = CHART_CLASSES | MAP_CLASSES | PHOTOGRAPH_CLASSES
JSON_FIELDS = (
    "document_language", "assembly", "pages", "elements", "tables",
    "forms", "visuals", "training_text_metadata", "source_occurrences", "coverage",
)
COVERAGE_COLUMNS = {
    "coverage_version": "version",
    "structural_status": "structural_status",
    "core_content_status": "core_content_status",
    "visual_description_status": "visual_description_status",
    "structured_data_status": "structured_data_status",
    "model_execution_status": "model_execution_status",
}
SOURCE_TYPE = pa.struct([
    ("archive", pa.string()), ("record_offset", pa.int64()), ("record_id", pa.string()),
    ("url", pa.string()), ("content_type", pa.string()), ("record_date", pa.string()),
    ("filename", pa.string()), ("zip_member", pa.string()), ("size_bytes", pa.int64()),
    ("sha256", pa.string()),
])
ASSET_TYPE = pa.struct([
    ("visual_id", pa.string()), ("tar_shard", pa.string()), ("tar_member", pa.string()),
    ("sha256", pa.string()), ("size_bytes", pa.int64()), ("classification", pa.string()),
])
DOCUMENT_SCHEMA = pa.schema(
    [
        ("document_id", pa.string()),
        ("row_schema_version", pa.string()),
        ("schema_version", pa.string()),
        ("processing_profile_sha256", pa.string()),
        ("assembly_status", pa.string()),
        ("assembly_complete", pa.bool_()),
        ("page_count", pa.int32()),
        ("training_text", pa.large_string()),
        ("training_characters", pa.int64()),
        ("quality_flags", pa.list_(pa.string())),
        ("sources", pa.list_(SOURCE_TYPE)),
        ("assets", pa.list_(ASSET_TYPE)),
        ("work_unit", pa.string()),
        ("committed_epoch", pa.int64()),
    ]
    + [(name, pa.string()) for name in COVERAGE_COLUMNS]
    + [(f"{name}_json", pa.large_string()) for name in JSON_FIELDS]
)
PROVENANCE_SCHEMA = pa.schema([("document_id", pa.string()), ("work_unit", pa.string()),
                               ("duplicate", pa.bool_())] + [(field.name, field.type) for field in SOURCE_TYPE])
ASSET_INDEX_SCHEMA = pa.schema([("sha256", pa.string()), ("tar_member", pa.string()),
                                ("offset_data", pa.int64()), ("size_bytes", pa.int64())])
REQUIRED_COLUMNS = {"document_id", "training_text", "elements_json", "assembly_json", "sources"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def retained_visual_assets(document: dict[str, Any], run_folder: Path) -> list[tuple[dict[str, Any], Path]]:
    """Return approved, non-excluded Docling visuals whose crop exists."""

    retained = []
    for visual in document["visuals"]:
        image = visual.get("image_file")
        if visual.get("source") != "docling" or visual.get("excluded") or not image:
            continue
        if str(visual.get("classification") or "").casefold() not in RETAINED_VISUAL_CLASSES:
            continue
        path = Path(image)
        if not path.is_absolute():
            path = run_folder / path
        if path.is_file():
            retained.append((visual, path))
    return retained


def attach_assets(document: dict[str, Any], run_folder: Path, tar_shard: str,
                  members: dict[str, bytes]) -> list[dict[str, Any]]:
    """Replace scratch image paths by TAR references; collect member bytes."""

    assets = []
    retained = {id(visual): path for visual, path in retained_visual_assets(document, run_folder)}
    for visual in document["visuals"]:
        path = retained.get(id(visual))
        visual.pop("image_file", None)
        if "representation" in visual:
            # Availability in a durable row means a retained TAR asset, not a
            # crop that disappeared with scratch cleanup.
            visual["image_available"] = path is not None
            visual["representation"]["image_available"] = path is not None
        if path is None:
            continue
        data = path.read_bytes()
        digest = sha256_bytes(data)
        member = f"images/{digest}{path.suffix.lower() or '.bin'}"
        members.setdefault(member, data)
        visual["asset"] = {"tar_shard": tar_shard, "tar_member": member, "sha256": digest, "size_bytes": len(data)}
        assets.append({"visual_id": visual["visual_id"], "classification": visual.get("classification"),
                       **visual["asset"]})
    return assets


def document_row(document: dict[str, Any], sources: list[dict[str, Any]], assets: list[dict[str, Any]],
                 work_unit: str) -> dict[str, Any]:
    assembly = document["assembly"]
    row = {
        "document_id": document["document_id"],
        "row_schema_version": ROW_SCHEMA_VERSION,
        "schema_version": document["schema_version"],
        "processing_profile_sha256": document.get("processing_profile_sha256"),
        "assembly_status": assembly["status"],
        "assembly_complete": bool(assembly["complete"]),
        "page_count": int(document["page_count"]),
        "training_text": document["training_text"],
        "training_characters": len(document["training_text"]),
        "quality_flags": list(document["training_text_metadata"].get("flags") or []),
        "sources": [{field.name: source.get(field.name) for field in SOURCE_TYPE} for source in sources],
        "assets": assets,
        "work_unit": work_unit,
        "committed_epoch": int(time.time()),
    }
    coverage = document.get("coverage") or {}
    if document["schema_version"] == "canonical-document-2.1":
        from content_coverage import validate_coverage
        errors = validate_coverage(document)
        if errors:
            raise ValueError("Invalid canonical coverage: " + "; ".join(errors))
    for column, key in COVERAGE_COLUMNS.items():
        row[column] = coverage.get(key)
    for name in JSON_FIELDS:
        row[f"{name}_json"] = json.dumps(document.get(name), ensure_ascii=False, sort_keys=True)
    return row


def row_to_document(row: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct the CanonicalDocument stored in one row."""

    version = row.get("row_schema_version")
    if version not in {ROW_SCHEMA_VERSION, COVERAGE_JSON_ROW_SCHEMA_VERSION, LEGACY_ROW_SCHEMA_VERSION}:
        raise ValueError(f"Unsupported canonical row version: {version!r}")
    if row["schema_version"] not in {"canonical-document-2.0", "canonical-document-2.1"}:
        raise ValueError(f"Unsupported CanonicalDocument version: {row['schema_version']!r}")
    if version == LEGACY_ROW_SCHEMA_VERSION and row["schema_version"] != "canonical-document-2.0":
        raise ValueError("Legacy row version cannot carry Q2 canonical semantics")
    if row["schema_version"] == "canonical-document-2.1" and not row.get("coverage_json"):
        raise ValueError("Q2 row lacks coverage evidence")
    document = {
        "schema_version": row["schema_version"],
        "document_id": row["document_id"],
        "processing_profile_sha256": row["processing_profile_sha256"],
        "page_count": row["page_count"],
        "training_text": row["training_text"],
    }
    for name in JSON_FIELDS:
        if name == "coverage" and row["schema_version"] == "canonical-document-2.0":
            # Missing historical evidence must never be synthesized as measured Q2 coverage.
            continue
        document[name] = json.loads(row[f"{name}_json"])
    if document["schema_version"] == "canonical-document-2.1" and not isinstance(document.get("coverage"), dict):
        raise ValueError("Q2 canonical row lacks a coverage object")
    if version == ROW_SCHEMA_VERSION:
        coverage = document.get("coverage") or {}
        for column, key in COVERAGE_COLUMNS.items():
            if column not in row or row[column] != coverage.get(key):
                raise ValueError(f"Scalar coverage {column} disagrees with canonical coverage")
            if coverage and not isinstance(row[column], str):
                raise ValueError(f"Invalid scalar coverage {column}")
    return document


# ---------------------------------------------------------------------------
# Writing and verification
# ---------------------------------------------------------------------------


def write_parquet(path: Path, rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    from common import write_bytes_secure
    from resource_admission import BoundedBuffer
    with BoundedBuffer(path) as output:
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), output, compression="zstd")
        write_bytes_secure(path, output.getvalue())


def write_tar(path: Path, members: dict[str, bytes]) -> list[dict[str, Any]]:
    from common import write_bytes_secure
    from resource_admission import BoundedBuffer
    with BoundedBuffer(path) as output:
        with tarfile.open(fileobj=output, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for name in sorted(members):
                data = members[name]
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mtime = 0
                info.mode = 0o600
                archive.addfile(info, io.BytesIO(data))
        data = output.getvalue()
        index = []
        with tarfile.open(fileobj=io.BytesIO(data), mode="r") as archive:
            for info in archive.getmembers():
                index.append({"sha256": Path(info.name).stem, "tar_member": info.name,
                              "offset_data": info.offset_data, "size_bytes": info.size})
        write_bytes_secure(path, data)
        return index


def verify_documents(path: Path, expected_ids: list[str]) -> None:
    """Reopen a document Parquet file and check schema, rows, IDs and fields."""

    table = pq.read_table(path)
    if not table.schema.equals(DOCUMENT_SCHEMA, check_metadata=False):
        raise ValueError(f"Unexpected Parquet schema: {path}")
    if table.num_rows != len(expected_ids):
        raise ValueError(f"Parquet row count {table.num_rows} != {len(expected_ids)}: {path}")
    if sorted(table.column("document_id").to_pylist()) != sorted(expected_ids):
        raise ValueError(f"Parquet document IDs differ: {path}")
    for column in REQUIRED_COLUMNS:
        if table.column(column).null_count:
            raise ValueError(f"Required column has nulls: {column} in {path}")
    for row in table.slice(0, min(table.num_rows, 5)).to_pylist():
        document = row_to_document(row)
        if document["document_id"] != row["document_id"] or not isinstance(document["elements"], list):
            raise ValueError(f"Row does not reconstruct a CanonicalDocument: {path}")


def verify_tar(path: Path, index: list[dict[str, Any]]) -> None:
    """Check every indexed member by offset and SHA-256."""

    with path.open("rb") as handle:
        for item in index:
            handle.seek(item["offset_data"])
            if sha256_bytes(handle.read(item["size_bytes"])) != item["sha256"]:
                raise ValueError(f"TAR member digest mismatch: {item['tar_member']} in {path}")


def read_asset(tar_path: Path, member: str) -> bytes:
    with tarfile.open(tar_path, "r") as archive:
        extracted = archive.extractfile(member)
        if extracted is None:
            raise KeyError(member)
        return extracted.read()


def write_segment(folder: Path, name: str, rows: list[dict[str, Any]], members: dict[str, bytes],
                  provenance_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Write, reopen and verify one segment; return its manifest."""

    resource_mkdir(folder, parents=True, exist_ok=True)
    documents = folder / f"{name}.parquet"
    provenance = folder / f"{name}.provenance.parquet"
    tar_path = folder / f"{name}.tar"
    if rows:
        write_parquet(documents, rows, DOCUMENT_SCHEMA)
        verify_documents(documents, [row["document_id"] for row in rows])
    index = []
    if members:
        index = write_tar(tar_path, members)
        verify_tar(tar_path, index)
    write_parquet(provenance, provenance_rows, PROVENANCE_SCHEMA)
    if pq.read_table(provenance).num_rows != len(provenance_rows):
        raise ValueError(f"Provenance row count mismatch: {provenance}")
    return {
        "segment": name,
        "document_ids": [row["document_id"] for row in rows],
        "documents_file": documents.name if rows else None,
        "tar_file": tar_path.name if members else None,
        "provenance_file": provenance.name,
        "asset_index": index,
        "provenance_rows": len(provenance_rows),
    }


# ---------------------------------------------------------------------------
# Publication into large shards
# ---------------------------------------------------------------------------


def publish_shard(dataset: Path, shard_name: str, unit_segments: list[tuple[str, Path, dict[str, Any]]],
                  known_assets: dict[str, str]) -> dict[str, Any]:
    """Compact unit segments into one document/provenance/asset shard.

    ``known_assets`` maps image members already published by earlier shards;
    those are referenced, not copied again.
    """

    rows: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    members: dict[str, bytes] = {}
    for _unit_id, folder, segment in unit_segments:
        if segment["documents_file"]:
            rows.extend(pq.read_table(folder / segment["documents_file"]).to_pylist())
        provenance_rows.extend(pq.read_table(folder / segment["provenance_file"]).to_pylist())
        if segment["tar_file"]:
            with (folder / segment["tar_file"]).open("rb") as handle:
                for item in segment["asset_index"]:
                    if item["tar_member"] in known_assets or item["tar_member"] in members:
                        continue
                    handle.seek(item["offset_data"])
                    members[item["tar_member"]] = handle.read(item["size_bytes"])
    tar_name = f"{shard_name}.tar"
    for row in rows:
        visuals = json.loads(row["visuals_json"])
        for visual in visuals:
            if visual.get("asset"):
                visual["asset"]["tar_shard"] = known_assets.get(visual["asset"]["tar_member"], tar_name)
        row["visuals_json"] = json.dumps(visuals, ensure_ascii=False, sort_keys=True)
        for asset in row["assets"]:
            asset["tar_shard"] = known_assets.get(asset["tar_member"], tar_name)
    for folder in ("documents", "provenance", "assets"):
        resource_mkdir(dataset / folder, parents=True, exist_ok=True)
    write_parquet(dataset / "documents" / f"{shard_name}.parquet", rows, DOCUMENT_SCHEMA)
    verify_documents(dataset / "documents" / f"{shard_name}.parquet", [row["document_id"] for row in rows])
    write_parquet(dataset / "provenance" / f"{shard_name}.parquet", provenance_rows, PROVENANCE_SCHEMA)
    index = []
    if members:
        index = write_tar(dataset / "assets" / tar_name, members)
        verify_tar(dataset / "assets" / tar_name, index)
        write_parquet(dataset / "assets" / f"{shard_name}.index.parquet", index, ASSET_INDEX_SCHEMA)
        for item in index:
            known_assets[item["tar_member"]] = tar_name
    return {
        "shard": shard_name,
        "documents": len(rows),
        "provenance_rows": len(provenance_rows),
        "assets": len(index),
        "units": sorted({unit_id for unit_id, _, _ in unit_segments}),
        "document_bytes": (dataset / "documents" / f"{shard_name}.parquet").stat().st_size,
        "tar_bytes": (dataset / "assets" / tar_name).stat().st_size if members else 0,
    }
