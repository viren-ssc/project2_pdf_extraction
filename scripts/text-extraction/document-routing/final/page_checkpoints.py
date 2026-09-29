"""Durable one-page checkpoints for resumable CPU PDF extraction."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


DEFAULT_SCHEMA_VERSION = "page-checkpoint-1.1"
INSPECTION_SCHEMA_VERSION = "inspection-checkpoint-1.0"
DOCLING_COLLECTIONS = (
    "groups",
    "texts",
    "pictures",
    "tables",
    "key_value_items",
    "form_items",
)
DOCLING_REFERENCE_PATTERN = re.compile(
    r"^#/(groups|texts|pictures|tables|key_value_items|form_items)/(\d+)$"
)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of one file."""

    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: dict[str, Any]) -> str:
    """Hash a JSON-compatible configuration deterministically."""

    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    """Publish JSON with an atomic same-directory replacement."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".partial"
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(value, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_text_atomic(path: Path, value: str) -> None:
    """Publish UTF-8 text with an atomic same-directory replacement."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            output.write(value)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_object(path: Path) -> dict[str, Any]:
    """Read one JSON object."""

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def publish_directory(temporary: Path, final: Path) -> None:
    """Rename a completed directory, tolerating brief filesystem contention."""

    for attempt in range(5):
        try:
            os.replace(temporary, final)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))


def peak_rss_mb() -> float | None:
    """Return process peak resident memory when the platform exposes it."""

    try:
        import resource
    except ImportError:
        return None
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        value /= 1024 * 1024
    else:
        value /= 1024
    return round(value, 3)


@dataclass(frozen=True)
class CheckpointConfiguration:
    """Immutable inputs that decide whether a page can be reused."""

    schema_version: str
    source_sha256: str
    page_count: int
    configuration: dict[str, Any]
    configuration_sha256: str


class PageCheckpointStore:
    """Validate, commit, and merge immutable page generations."""

    def __init__(
        self,
        root: Path,
        source_pdf: Path,
        page_count: int,
        configuration: dict[str, Any],
        schema_version: str = DEFAULT_SCHEMA_VERSION,
    ) -> None:
        source_sha256 = sha256_file(source_pdf)
        self.configuration = CheckpointConfiguration(
            schema_version=schema_version,
            source_sha256=source_sha256,
            page_count=page_count,
            configuration=configuration,
            configuration_sha256=canonical_hash(configuration),
        )
        self.root = root.expanduser().resolve() / source_sha256
        self.root.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.root / "source.json", {
            "schema_version": schema_version,
            "source_pdf": str(source_pdf.resolve()),
            "source_sha256": source_sha256,
            "page_count": page_count,
        })

    def page_root(self, page_number: int) -> Path:
        # Short names keep deeply nested artifacts below the legacy Windows
        # MAX_PATH limit while the hash and page number retain stable identity.
        return self.root / f"p{page_number:06d}"

    def generations(self, page_number: int) -> list[Path]:
        """Return completed generations, excluding partial directories."""

        page_root = self.page_root(page_number)
        return sorted(
            path
            for path in page_root.glob("g*")
            if path.is_dir() and not path.name.endswith(".tmp")
        )

    def validate_generation(
        self, page_number: int, generation: Path
    ) -> dict[str, Any] | None:
        """Return a valid checkpoint record or retain and reject it."""

        try:
            record = read_object(generation / "checkpoint.json")
            if record.get("status") != "complete":
                return None
            expected = self.configuration
            if (
                record.get("schema_version") != expected.schema_version
                or record.get("source_sha256") != expected.source_sha256
                or int(record.get("page_number", 0)) != page_number
                or int(record.get("page_count", 0)) != expected.page_count
                or record.get("configuration_sha256")
                != expected.configuration_sha256
            ):
                return None
            artifacts = record.get("artifacts")
            if not isinstance(artifacts, list) or not artifacts:
                return None
            for artifact in artifacts:
                relative = Path(str(artifact["relative_path"]))
                if relative.is_absolute() or ".." in relative.parts:
                    return None
                path = generation / relative
                if not path.is_file() or sha256_file(path) != artifact["sha256"]:
                    return None
            return record
        except (FileNotFoundError, OSError, ValueError, KeyError, json.JSONDecodeError):
            return None

    def reusable_generation(
        self, page_number: int
    ) -> tuple[Path, dict[str, Any]] | None:
        """Select the newest valid completed generation."""

        for generation in reversed(self.generations(page_number)):
            record = self.validate_generation(page_number, generation)
            if record is not None:
                return generation, record
        return None

    def next_generation_number(self, page_number: int) -> int:
        numbers = []
        for path in self.page_root(page_number).glob("g*"):
            value = path.name.removeprefix("g").split(".", 1)[0]
            if value.isdigit():
                numbers.append(int(value))
        return max(numbers, default=0) + 1

    def commit_page(
        self,
        page_number: int,
        extractor: Callable[[Path, int], None],
    ) -> tuple[Path, dict[str, Any]]:
        """Run and atomically publish one page generation."""

        page_root = self.page_root(page_number)
        page_root.mkdir(parents=True, exist_ok=True)
        generation_number = self.next_generation_number(page_number)
        final = page_root / f"g{generation_number:04d}"
        temporary = page_root / f"g{generation_number:04d}.tmp"
        temporary.mkdir()
        started_epoch = int(time.time())
        started = time.perf_counter()
        try:
            extractor(temporary, page_number)
        except Exception as error:
            write_json_atomic(temporary / "failure.json", {
                "schema_version": self.configuration.schema_version,
                "status": "failed",
                "source_sha256": self.configuration.source_sha256,
                "page_number": page_number,
                "page_count": self.configuration.page_count,
                "configuration_sha256": self.configuration.configuration_sha256,
                "started_epoch": started_epoch,
                "failed_epoch": int(time.time()),
                "runtime_seconds": round(time.perf_counter() - started, 4),
                "peak_rss_mb": peak_rss_mb(),
                "error_type": type(error).__name__,
                "error": str(error),
            })
            raise
        runtime_seconds = time.perf_counter() - started
        required = (
            temporary / "routing_manifest.json",
            temporary / "document.json",
            temporary / "document_pages.md",
            temporary / "picture_tasks.jsonl",
            temporary / "chandra_tasks.jsonl",
        )
        if not all(path.is_file() for path in required):
            raise RuntimeError(f"Page {page_number} did not produce required artifacts")
        artifacts = []
        for path in sorted(temporary.rglob("*")):
            if path.is_file() and path.name != "checkpoint.json":
                artifacts.append({
                    "relative_path": path.relative_to(temporary).as_posix(),
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                })
        record = {
            "schema_version": self.configuration.schema_version,
            "status": "complete",
            "source_sha256": self.configuration.source_sha256,
            "page_number": page_number,
            "page_count": self.configuration.page_count,
            "configuration": self.configuration.configuration,
            "configuration_sha256": self.configuration.configuration_sha256,
            "generation": generation_number,
            "started_epoch": started_epoch,
            "completed_epoch": int(time.time()),
            "runtime_seconds": round(runtime_seconds, 4),
            "peak_rss_mb": peak_rss_mb(),
            "artifacts": artifacts,
        }
        write_json_atomic(temporary / "checkpoint.json", record)
        publish_directory(temporary, final)
        write_json_atomic(page_root / "current.json", {
            "schema_version": self.configuration.schema_version,
            "generation": generation_number,
            "path": str(final),
            "checkpoint_sha256": sha256_file(final / "checkpoint.json"),
        })
        return final, record


def rewrite_paths(value: Any, source_root: Path, output_root: Path) -> Any:
    """Rewrite checkpoint-local absolute paths into the final run folder."""

    if isinstance(value, dict):
        return {
            key: rewrite_paths(item, source_root, output_root)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [rewrite_paths(item, source_root, output_root) for item in value]
    if isinstance(value, str):
        source = str(source_root)
        # Extractors run inside gNNNN.tmp before the checkpoint is atomically
        # renamed to gNNNN. Persisted task manifests therefore contain the
        # temporary prefix even though callers receive the committed path.
        for candidate in (source, source + ".tmp"):
            if value == candidate or value.startswith(candidate + os.sep):
                return str(output_root) + value[len(candidate):]
    return value


def jsonl_objects(path: Path) -> list[dict[str, Any]]:
    """Read JSON objects from an optional JSON Lines file."""

    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    data = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records)
    write_text_atomic(path, data)


def copy_page_artifacts(source: Path, output: Path) -> None:
    """Copy non-aggregate page artifacts without changing checkpoints."""

    for folder_name in ("tables", "pages", "charts", "chandra"):
        folder = source / folder_name
        if folder.is_dir():
            shutil.copytree(folder, output / folder_name, dirs_exist_ok=True)
    assets = source / "assets"
    if assets.is_dir():
        for path in assets.rglob("*"):
            if not path.is_file() or path.name == "manifest.json":
                continue
            target = output / "assets" / path.relative_to(assets)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def rebase_docling_references(value: Any, offsets: dict[str, int]) -> Any:
    """Rebase collection indexes in a serialized Docling value."""

    if isinstance(value, dict):
        return {
            key: rebase_docling_references(item, offsets)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [rebase_docling_references(item, offsets) for item in value]
    if isinstance(value, str):
        match = DOCLING_REFERENCE_PATTERN.fullmatch(value)
        if match:
            collection, index = match.groups()
            return f"#/{collection}/{int(index) + offsets[collection]}"
    return value


def merge_docling_page_documents(
    page_documents: list[dict[str, Any]],
) -> dict[str, Any]:
    """Merge page exports while retaining the DoclingDocument JSON contract."""

    if not page_documents:
        raise ValueError("At least one Docling page document is required")
    first = page_documents[0]
    if first.get("schema_name") != "DoclingDocument":
        raise ValueError("Page export is not a DoclingDocument")

    merged = {
        key: value
        for key, value in first.items()
        if key not in {*DOCLING_COLLECTIONS, "furniture", "body", "pages"}
    }
    merged.update({collection: [] for collection in DOCLING_COLLECTIONS})
    merged["furniture"] = {**first.get("furniture", {}), "children": []}
    merged["body"] = {**first.get("body", {}), "children": []}
    merged["pages"] = {}

    for document in page_documents:
        if (
            document.get("schema_name") != first.get("schema_name")
            or document.get("version") != first.get("version")
        ):
            raise ValueError("Docling page documents use incompatible schemas")
        offsets = {
            collection: len(merged[collection])
            for collection in DOCLING_COLLECTIONS
        }
        rebased = rebase_docling_references(document, offsets)
        for collection in DOCLING_COLLECTIONS:
            values = rebased.get(collection, [])
            if not isinstance(values, list):
                raise ValueError(f"Docling field {collection} must be a list")
            merged[collection].extend(values)
        for root_name in ("furniture", "body"):
            children = rebased.get(root_name, {}).get("children", [])
            merged[root_name]["children"].extend(children)
        pages = rebased.get("pages", {})
        if not isinstance(pages, dict):
            raise ValueError("Docling field pages must be an object")
        duplicate_pages = set(merged["pages"]).intersection(pages)
        if duplicate_pages:
            raise ValueError(
                f"Duplicate Docling source pages: {sorted(duplicate_pages)}"
            )
        merged["pages"].update(pages)

    return merged


def inspection_checkpoint_root(
    root: Path, source_pdf: Path, configuration: dict[str, Any]
) -> Path:
    """Return the immutable inspection generation root for one input."""

    return (
        root.expanduser().resolve()
        / sha256_file(source_pdf)
        / "inspection"
        / canonical_hash(configuration)[:16]
    )


def restore_inspection_checkpoint(
    root: Path,
    source_pdf: Path,
    output_folder: Path,
    configuration: dict[str, Any],
) -> bool:
    """Restore the newest valid PyMuPDF inspection generation."""

    checkpoint_root = inspection_checkpoint_root(root, source_pdf, configuration)
    for generation in reversed(sorted(checkpoint_root.glob("g*"))):
        if not generation.is_dir() or generation.name.endswith(".tmp"):
            continue
        try:
            record = read_object(generation / "checkpoint.json")
            if (
                record.get("schema_version") != INSPECTION_SCHEMA_VERSION
                or record.get("status") != "complete"
                or record.get("source_sha256") != sha256_file(source_pdf)
                or record.get("configuration_sha256") != canonical_hash(configuration)
            ):
                continue
            artifacts = record.get("artifacts", [])
            if not artifacts:
                continue
            relative_paths = [Path(str(item["relative_path"])) for item in artifacts]
            if any(path.is_absolute() or ".." in path.parts for path in relative_paths):
                continue
            if any(
                not (generation / relative).is_file()
                or sha256_file(generation / relative) != item["sha256"]
                for item, relative in zip(artifacts, relative_paths)
            ):
                continue
            for relative in relative_paths:
                target = output_folder / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(generation / relative, target)
            inspection_path = output_folder / "pymupdf_inspection.json"
            inspection = rewrite_paths(read_object(inspection_path), generation, output_folder)
            inspection["checkpoint_reused"] = True
            write_json_atomic(inspection_path, inspection)
            return True
        except (FileNotFoundError, OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
    return False


def commit_inspection_checkpoint(
    root: Path,
    source_pdf: Path,
    output_folder: Path,
    configuration: dict[str, Any],
) -> Path:
    """Atomically commit PyMuPDF inspection outputs for later retries."""

    checkpoint_root = inspection_checkpoint_root(root, source_pdf, configuration)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    numbers = [
        int(path.name[1:])
        for path in checkpoint_root.glob("g[0-9]*")
        if path.name[1:].isdigit()
    ]
    number = max(numbers, default=0) + 1
    final = checkpoint_root / f"g{number:04d}"
    temporary = checkpoint_root / f"g{number:04d}.tmp"
    temporary.mkdir()
    relative_paths = [Path("pymupdf_inspection.json")]
    for folder_name in ("pages/native-text", "forms"):
        folder = output_folder / folder_name
        if folder.is_dir():
            relative_paths.extend(
                path.relative_to(output_folder)
                for path in folder.rglob("*")
                if path.is_file()
            )
    for relative in relative_paths:
        target = temporary / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output_folder / relative, target)
    inspection_path = temporary / "pymupdf_inspection.json"
    # Store paths against the final generation name so the atomic rename does
    # not leave references to the temporary directory.
    inspection = rewrite_paths(read_object(inspection_path), output_folder, final)
    write_json_atomic(inspection_path, inspection)
    artifacts = [
        {
            "relative_path": path.relative_to(temporary).as_posix(),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for path in sorted(temporary.rglob("*"))
        if path.is_file() and path.name != "checkpoint.json"
    ]
    write_json_atomic(temporary / "checkpoint.json", {
        "schema_version": INSPECTION_SCHEMA_VERSION,
        "status": "complete",
        "source_sha256": sha256_file(source_pdf),
        "configuration": configuration,
        "configuration_sha256": canonical_hash(configuration),
        "generation": number,
        "completed_epoch": int(time.time()),
        "artifacts": artifacts,
    })
    publish_directory(temporary, final)
    return final


def merge_page_generations(
    output_folder: Path,
    page_generations: list[tuple[Path, dict[str, Any]]],
    source_pdf: Path,
    inspection: dict[str, Any],
) -> dict[str, Any]:
    """Merge valid page generations in source order into current contracts."""

    manifests = []
    page_documents = []
    pages = []
    markdown = []
    routing = []
    chandra_tasks = []
    picture_tasks = []
    assets = []
    for generation, _record in page_generations:
        copy_page_artifacts(generation, output_folder)
        manifest = rewrite_paths(
            read_object(generation / "routing_manifest.json"),
            generation,
            output_folder,
        )
        manifests.append(manifest)
        pages.extend(manifest.get("pages", []))
        markdown.append(
            (generation / "document_pages.md").read_text(encoding="utf-8").strip()
        )
        routing.extend(rewrite_paths(
            jsonl_objects(generation / "routing_decisions.jsonl"),
            generation,
            output_folder,
        ))
        generation_chandra_tasks = rewrite_paths(
            jsonl_objects(generation / "chandra_tasks.jsonl"),
            generation,
            output_folder,
        )
        table_offset = sum(
            len(document.get("tables", []))
            for _page_number, document in page_documents
        )
        from table_recovery import rebase_task_identity
        for task in generation_chandra_tasks:
            rebase_task_identity(task, table_offset)
        chandra_tasks.extend(generation_chandra_tasks)
        picture_tasks.extend(rewrite_paths(
            jsonl_objects(generation / "picture_tasks.jsonl"),
            generation,
            output_folder,
        ))
        page_documents.append((
            int(manifest["source_page_numbers"][0]),
            read_object(generation / "document.json"),
        ))
        asset_manifest = read_object(generation / "assets" / "manifest.json")
        assets.extend(rewrite_paths(
            asset_manifest.get("assets", []), generation, output_folder
        ))

    pages.sort(key=lambda item: int(item["page_number"]))
    page_documents.sort(key=lambda item: item[0])
    chandra_tasks.sort(key=lambda item: int(item["page_number"]))
    picture_tasks.sort(key=lambda item: (
        int(item["page_number"]), int(item.get("picture_number", 0))
    ))
    first = manifests[0]
    page_count = len(page_generations)
    document_language = first.get("document_language", {})
    merged_manifest = {
        **first,
        "source_pdf": str(source_pdf),
        "output_folder": str(output_folder),
        "page_count": page_count,
        "source_page_numbers": list(range(1, page_count + 1)),
        "docling_runtime_seconds": round(sum(
            float(record.get("runtime_seconds", 0.0))
            for _generation, record in page_generations
        ), 4),
        "table_count": sum(int(item.get("table_count", 0)) for item in manifests),
        "picture_count": sum(int(item.get("picture_count", 0)) for item in manifests),
        "chart_task_count": sum(task.get("task_type") == "chart" for task in picture_tasks),
        "photograph_task_count": sum(
            task.get("task_type") == "photograph" for task in picture_tasks
        ),
        "map_task_count": sum(task.get("task_type") == "map" for task in picture_tasks),
        "informative_picture_task_count": len(picture_tasks),
        "picture_crop_failure_count": sum(
            int(item.get("picture_crop_failure_count", 0)) for item in manifests
        ),
        "widget_count": len(inspection.get("widgets", [])),
        "chandra_selected_page_count": sum(
            bool(item.get("selected")) for item in routing
        ),
        "chandra_task_count": sum(
            task.get("task_type") == "chandra_ocr" for task in chandra_tasks
        ),
        "pages": pages,
        "document_language": document_language,
        "source_pdf_copy": "source.pdf",
        "page_checkpointing": {
            "schema_version": page_generations[0][1]["schema_version"],
            "pages_reused": sum(
                bool(record.get("reused")) for _generation, record in page_generations
            ),
            "pages_reprocessed": sum(
                not bool(record.get("reused"))
                for _generation, record in page_generations
            ),
        },
    }
    if any(
        task.get("task_type") == "chandra_table_recovery"
        for task in chandra_tasks
    ):
        merged_manifest.update({
            "table_recovery_mode": "shadow",
            "table_recovery_task_count": sum(
                task.get("task_type") == "chandra_table_recovery"
                for task in chandra_tasks
            ),
        })
    write_json_atomic(output_folder / "routing_manifest.json", merged_manifest)
    merged_markdown = "\n".join(markdown).strip() + "\n"
    write_text_atomic(output_folder / "document_pages.md", merged_markdown)
    write_text_atomic(output_folder / "document.md", merged_markdown)
    write_json_atomic(
        output_folder / "document.json",
        merge_docling_page_documents([
            document for _page_number, document in page_documents
        ]),
    )
    write_jsonl(output_folder / "routing_decisions.jsonl", routing)
    write_jsonl(output_folder / "chandra_tasks.jsonl", chandra_tasks)
    write_jsonl(output_folder / "picture_tasks.jsonl", picture_tasks)
    write_jsonl(
        output_folder / "chart_tasks.jsonl",
        [item for item in picture_tasks if item.get("task_type") == "chart"],
    )
    write_json_atomic(output_folder / "assets" / "manifest.json", {
        "schema_version": "asset-manifest-1.0",
        "assets": assets,
    })
    return merged_manifest
