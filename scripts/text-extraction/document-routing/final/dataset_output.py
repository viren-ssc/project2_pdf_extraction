"""Parquet rows, TAR visual assets, verification and shard publication.

One Parquet row holds one CanonicalDocument. Scalar fields that are useful
for filtering are typed columns; the heterogeneous structured parts are JSON
columns, so ``row_to_document`` reconstructs the exact document dictionary.
Retained visual assets are content-addressed TAR members
(``images/<sha256><suffix>``); a visual references its member and TAR shard.
"""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
import hashlib
import io
import json
import os
import tarfile
import time
from pathlib import Path
from publication_manifest import load_publication_manifest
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


ROW_BATCH_SIZE = 128
READ_BATCH_SIZE = 8
ROW_BATCH_BYTES = 32 * 1024 * 1024
COPY_BUFFER_BYTES = 64 * 1024
PUBLICATION_LAYOUT = 'publication-layout-2'


from resource_admission import ChargedFile, artifact, artifact_limit


def parquet_rows(path, batch_size=ROW_BATCH_SIZE):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, use_threads=False):
        yield from batch.to_pylist()


def write_parquet(path: Path, rows, schema: pa.Schema, batch_size=ROW_BATCH_SIZE, batch_bytes=ROW_BATCH_BYTES) -> int:
    """Independent row/byte batch limits; never serialize the whole shard."""
    if batch_size <= 0 or batch_bytes <= 0:
        raise ValueError('batch_size and batch_bytes must be positive')
    count = 0
    buffer = []
    size = 0
    with ChargedFile(path) as output:
        # PythonFile prevents Arrow from bypassing the charged write method.
        sink = pa.PythonFile(output, mode='w')
        with pq.ParquetWriter(sink, schema, compression='zstd') as writer:
            for row in rows:
                buffer.append(row)
                size += len(json.dumps(row, ensure_ascii=False).encode('utf-8'))
                count += 1
                if len(buffer) >= batch_size or size >= batch_bytes:
                    _write_row_group(writer, path, buffer, schema)
                    buffer.clear(); size = 0
            if buffer:
                _write_row_group(writer, path, buffer, schema)
        output.durable()
    from resource_admission import fsync_directory
    fsync_directory(path.parent)
    return count


def _write_row_group(writer, path, rows, schema):
    from resource_admission import artifact
    table = pa.Table.from_pylist(rows, schema=schema)
    # Reserve a bounded group once. Encoder callbacks stay inside the same
    # scoped reservation; accounting need not be repeated for every column buffer.
    reserve = 2 * table.nbytes + len(schema) * 65536
    with artifact(path, reserve):
        writer.write_table(table)
    del table
    # Arrow's allocator may otherwise retain freed large buffers across groups.
    # Returning unused pages keeps the resident working set tied to this batch.
    pa.default_memory_pool().release_unused()


def write_tar(path: Path, members: dict[str, bytes]) -> list[dict[str, Any]]:
    # Segment member bytes are bounded by document commit size (Q3B); final
    # publication below uses source offsets and never constructs this map.
    index = []
    # Admit the complete capped stream before opening/truncating the file.
    # ChargedFile still checks the cumulative artifact limit on every write.
    with artifact(path, artifact_limit(path) or 0), ChargedFile(path) as output:
        with tarfile.open(fileobj=output, mode='w', format=tarfile.PAX_FORMAT) as archive:
            for name in sorted(members):
                data = members[name]
                info = tarfile.TarInfo(name)
                info.size = len(data); info.mtime = 0; info.mode = 0o600
                archive.addfile(info, io.BytesIO(data))
                archive.members.clear()
                index.append({'sha256': Path(name).stem, 'tar_member': name,
                              'offset_data': archive.offset - ((len(data)+511)//512)*512,
                              'size_bytes': len(data)})
        output.durable()
    from resource_admission import fsync_directory
    fsync_directory(path.parent)
    return index


def verify_documents(path: Path, expected_ids: list[str]) -> None:
    """Reopen a document Parquet file and check schema, rows, IDs and fields."""

    parquet = pq.ParquetFile(path)
    if not parquet.schema_arrow.equals(DOCUMENT_SCHEMA, check_metadata=False):
        raise ValueError(f'Unexpected Parquet schema: {path}')
    found = []
    for batch in parquet.iter_batches(batch_size=READ_BATCH_SIZE, use_threads=False):
        for column in REQUIRED_COLUMNS:
            if batch.column(batch.schema.get_field_index(column)).null_count:
                raise ValueError(f'Required column has nulls: {column} in {path}')
        for row in batch.to_pylist():
            found.append(row['document_id'])
            if len(found) <= 5:
                document = row_to_document(row)
                if not isinstance(document['elements'], list):
                    raise ValueError(f'Invalid canonical row: {path}')
    if sorted(found) != sorted(expected_ids):
        raise ValueError(f'Parquet document IDs differ: {path}')


def verify_tar(path: Path, index: list[dict[str, Any]]) -> None:
    """Check every indexed member by offset and SHA-256."""

    with path.open("rb") as handle:
        for item in index:
            handle.seek(item['offset_data'] - 512)
            header = tarfile.TarInfo.frombuf(handle.read(512), 'utf-8', 'surrogateescape')
            if header.name != item['tar_member'] or header.size != item['size_bytes']:
                # PAX paths/sizes require their extension header. Iterate header
                # metadata with seekable input, clearing TarFile's member list.
                handle.seek(0)
                resolved = None
                with tarfile.open(fileobj=handle, mode='r:') as archive:
                    for info in archive:
                        archive.members.clear()
                        if info.offset_data == item['offset_data']:
                            resolved = info
                            break
                        if info.offset_data > item['offset_data']:
                            break
                header = resolved
            if (header is None or not header.isfile() or header.name != item['tar_member']
                    or header.size != item['size_bytes']):
                raise ValueError(f'TAR member locator mismatch: {path}')
            handle.seek(item["offset_data"])
            digest = hashlib.sha256()
            remaining = item['size_bytes']
            while remaining:
                data = handle.read(min(remaining, COPY_BUFFER_BYTES))
                if not data:
                    raise ValueError(f'Truncated TAR: {path}')
                digest.update(data); remaining -= len(data)
            if digest.hexdigest() != item['sha256']:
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


def segment_metadata(folder, segment):
    if segment.get('manifest_file'):
        return json.loads((folder / segment['manifest_file']).read_text())
    return segment


def sync_image_index(dataset, manifest):
    """Only manifest-authorized shards enter historical image membership.

    Old roots remain readable. Migration on an explicitly published root reads
    existing per-shard asset indexes, without using its legacy global asset map.
    Old member-keyed suffix variants remain on disk; first published SHA wins.
    """
    from exact_hash_index import ImageHashIndex
    index = ImageHashIndex(dataset / 'indexes' / 'images.sqlite')
    try:
        for shard in manifest['shards']:
            name = shard['shard']
            if index.complete(name):
                continue
            def records():
                path = dataset / 'assets' / f'{name}.index.parquet'
                if path.exists():
                    parquet = pq.ParquetFile(path)
                    if not parquet.schema_arrow.equals(ASSET_INDEX_SCHEMA, check_metadata=False):
                        raise ValueError(f'Unexpected historical asset index schema: {path}')
                    if parquet.metadata.num_rows != shard['assets']:
                        raise ValueError(f'Historical asset count mismatch: {path}')
                    for item in parquet_rows(path):
                        yield item['sha256'], {**item, 'tar_shard': f'{name}.tar'}
                elif shard.get('assets', 0):
                    raise ValueError(f'Missing historical asset index: {path}')
            index.merge_generation_delta(name, records())
        return index
    except BaseException:
        index.close()
        raise


class HashingReader:
    def __init__(self, handle, size):
        self.handle = handle
        self.remaining = size
        self.digest = hashlib.sha256()
    def read(self, size):
        data = self.handle.read(min(size, self.remaining, COPY_BUFFER_BYTES))
        self.remaining -= len(data)
        self.digest.update(data)
        return data


def publish_shard(dataset: Path, shard_name: str, unit_segments,
                  known_assets=None, batch_size=ROW_BATCH_SIZE, checkpoint=lambda stage: None, batch_bytes=ROW_BATCH_BYTES):
    from exact_hash_index import dataset_lock
    with dataset_lock(dataset):
        from resource_admission import Admission
        with Admission(Path(dataset).parent).locked():
            pass
        manifest_path = Path(dataset) / 'published.json'
        if manifest_path.exists() and any(s['shard'] == shard_name for s in load_publication_manifest(manifest_path)['shards']):
            raise ValueError(f'Shard already published: {shard_name}')
        return _publish_shard(dataset, shard_name, unit_segments, known_assets, batch_size, checkpoint, batch_bytes)


@contextmanager
def _publication_tar(path):
    # Metadata SQLite transactions share this scope. Keep them outside TAR
    # batches so their independent byte/journal allowances are still admitted.
    reserve = artifact_limit(path) or 0
    with ExitStack() as streams:
        with artifact(path, reserve):
            output = streams.enter_context(ChargedFile(path))
            archive = tarfile.open(fileobj=output, mode='w', format=tarfile.PAX_FORMAT)
        try:
            yield archive
        finally:
            with artifact(path, reserve):
                archive.close()  # EOF blocks and record padding are charged too.
                output.durable()


def _publish_shard(dataset: Path, shard_name: str, unit_segments,
                  known_assets=None, batch_size=ROW_BATCH_SIZE, checkpoint=lambda stage: None, batch_bytes=ROW_BATCH_BYTES):
    """Stream one logical shard. Caller owns dataset_lock through manifest commit.

    Old dictionary argument is accepted for API compatibility, but is no longer
    the historical database. Historical lookup uses only durable shard indexes.
    Current-transaction SHA membership is a disk index in charged staging.
    """
    from exact_hash_index import PublicationAssetIndex
    from resource_admission import cleanup, fsync_directory
    dataset = Path(dataset)
    manifest_path = dataset / 'published.json'
    manifest = load_publication_manifest(manifest_path)
    if known_assets and not manifest['shards']:
        raise ValueError('Legacy known_assets requires a durable publication manifest')
    staging = dataset.parent / 'q3c-staging' / f'publish-{dataset.name}-{shard_name}'
    if staging.exists():
        cleanup(staging)
    resource_mkdir(staging, parents=True, exist_ok=True)
    tar_name = f'{shard_name}.tar'
    tar_path = dataset / 'assets' / f'{tar_name}.partial'
    docs_path = dataset / 'documents' / f'{shard_name}.parquet.partial'
    prov_path = dataset / 'provenance' / f'{shard_name}.parquet.partial'
    asset_path = dataset / 'assets' / f'{shard_name}.index.parquet.partial'
    count_assets = 0
    tar_input_bytes = 0
    timings = {}
    try:
        with sync_image_index(dataset, manifest) as history, PublicationAssetIndex(staging / 'assets.sqlite') as current:
            history.begin_read_snapshot()  # Stable snapshot under publisher ownership.
            stage_start = time.monotonic()
            with _publication_tar(tar_path) as archive:
                for _, folder, descriptor in unit_segments:
                    segment = segment_metadata(folder, descriptor)
                    if not segment.get('tar_file'):
                        continue
                    with (folder / segment['tar_file']).open('rb') as source:
                        index = segment['asset_index']
                        for start in range(0, len(index), ROW_BATCH_SIZE):
                            pending = {}
                            with artifact(tar_path, artifact_limit(tar_path) or 0):
                                for item in index[start:start + ROW_BATCH_SIZE]:
                                    digest = item['sha256']
                                    existing = pending.get(digest) or history.lookup(digest) or current.lookup(digest)
                                    if existing:
                                        if existing['size_bytes'] != item['size_bytes']:
                                            raise ValueError('Same SHA has inconsistent asset size')
                                        continue
                                    source.seek(item['offset_data'])
                                    info = tarfile.TarInfo(item['tar_member'])
                                    info.size = item['size_bytes']; info.mtime = 0; info.mode = 0o600
                                    reader = HashingReader(source, info.size)
                                    # All encoder buffers stay in this bounded batch.
                                    archive.addfile(info, reader)
                                    archive.members.clear()
                                    if reader.remaining or reader.digest.hexdigest() != digest:
                                        raise ValueError('Source asset SHA mismatch')
                                    pending[digest] = {**item, 'tar_shard': tar_name,
                                        'offset_data': archive.offset - ((info.size+511)//512)*512}
                            for digest, value in pending.items():
                                current.add(digest, value)
                                count_assets += 1
                                tar_input_bytes += value['size_bytes']
                                checkpoint('tar_asset_written')
            timings['tar_seconds'] = time.monotonic() - stage_start
            checkpoint('tar_complete')
            def lookup(asset):
                value = current.resolve(asset['sha256'], history)
                if value is None or value['size_bytes'] != asset['size_bytes']:
                    raise ValueError('Canonical asset reference does not resolve')
                asset.update({k: value[k] for k in ('tar_shard', 'tar_member', 'sha256', 'size_bytes')})
                return value
            ids_digest = hashlib.sha256()
            def rows():
                for _, folder, descriptor in unit_segments:
                    segment = segment_metadata(folder, descriptor)
                    if not segment.get('documents_file'):
                        continue
                    for row in parquet_rows(folder / segment['documents_file'], min(batch_size, READ_BATCH_SIZE)):
                        visuals = json.loads(row['visuals_json'])
                        for visual in visuals:
                            if visual.get('asset'):
                                lookup(visual['asset'])
                        row['visuals_json'] = json.dumps(visuals, ensure_ascii=False, sort_keys=True)
                        for asset in row['assets']:
                            lookup(asset)
                        ids_digest.update(row['document_id'].encode() + b'\n')
                        yield row
            stage_start = time.monotonic()
            documents = write_parquet(docs_path, rows(), DOCUMENT_SCHEMA, batch_size, batch_bytes)
            timings['parquet_seconds'] = time.monotonic() - stage_start
            checkpoint('parquet_complete')
            def provenance():
                for _, folder, descriptor in unit_segments:
                    segment = segment_metadata(folder, descriptor)
                    yield from parquet_rows(folder / segment['provenance_file'], batch_size)
            stage_start = time.monotonic()
            provenance_count = write_parquet(prov_path, provenance(), PROVENANCE_SCHEMA, batch_size)
            timings['provenance_seconds'] = time.monotonic() - stage_start
            # Stream the transaction asset index and integrity check from disk.
            assets = current.records
            write_parquet(asset_path, assets(), ASSET_INDEX_SCHEMA, batch_size)
            verify_tar(tar_path, assets())
            verified_ids = hashlib.sha256()
            verified_count = 0
            for batch in pq.ParquetFile(docs_path).iter_batches(batch_size=min(batch_size, READ_BATCH_SIZE), use_threads=False):
                if not batch.schema.equals(DOCUMENT_SCHEMA, check_metadata=False):
                    raise ValueError('Published schema mismatch')
                for column in REQUIRED_COLUMNS:
                    if batch.column(batch.schema.get_field_index(column)).null_count:
                        raise ValueError('Published required column is null')
                for row in batch.to_pylist():
                    if verified_count < 5:
                        row_to_document(row)
                    verified_ids.update(row['document_id'].encode() + b'\n')
                    verified_count += 1
            if verified_count != documents or verified_ids.digest() != ids_digest.digest():
                raise ValueError('Published document integrity mismatch')
            if pq.ParquetFile(prov_path).metadata.num_rows != provenance_count:
                raise ValueError('Published provenance integrity mismatch')
            # Historical references are independently checked before durability.
            # DISTINCT SHA rows are external-ordered, with bounded cache.
            for item in current.references():
                verify_tar(dataset / 'assets' / item['tar_shard'], [item])
            checkpoint('outputs_verified')
            for partial in (docs_path, prov_path, asset_path, tar_path):
                final = partial.with_suffix('')
                os.replace(partial, final)
                fsync_directory(final.parent)
            checkpoint('outputs_renamed')
        return {'shard': shard_name, 'documents': documents, 'provenance_rows': provenance_count,
                'assets': count_assets, 'units': sorted({unit for unit, _, _ in unit_segments}),
                'document_bytes': docs_path.with_suffix('').stat().st_size,
                'tar_bytes': tar_path.with_suffix('').stat().st_size,
                'publication_layout': PUBLICATION_LAYOUT, 'row_batch_size': batch_size, 'row_batch_bytes': batch_bytes,
                'timings': timings, 'tar_input_bytes': tar_input_bytes}
    finally:
        cleanup(staging)
