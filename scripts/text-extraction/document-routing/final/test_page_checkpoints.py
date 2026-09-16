"""Tests for durable page extraction checkpoints."""

from __future__ import annotations

import json
import shutil
import sys
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


FINAL = Path(__file__).parent
sys.path.insert(0, str(FINAL))
from page_checkpoints import (
    PageCheckpointStore,
    commit_inspection_checkpoint,
    merge_docling_page_documents,
    merge_page_generations,
    restore_inspection_checkpoint,
)
from pipeline import run_docling_extraction


@contextmanager
def test_directory():
    root = Path("outputs/test-temp") / f"checkpoint-{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True)
    try:
        yield root.resolve()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def page_extractor(fail_page: int | None = None):
    def extract(output: Path, page_number: int) -> None:
        if page_number == fail_page:
            raise RuntimeError(f"injected failure on page {page_number}")
        for folder in (
            output / "assets", output / "tables", output / "pages" / "markdown"
        ):
            folder.mkdir(parents=True, exist_ok=True)
        markdown = (
            f"<!-- page-boundary:start:{page_number} -->\n"
            f"Page {page_number}\n"
            f"<!-- page-boundary:end:{page_number} -->\n"
        )
        (output / "document_pages.md").write_text(markdown, encoding="utf-8")
        (output / "document.md").write_text(markdown, encoding="utf-8")
        write_json(output / "document.json", {
            "schema_name": "DoclingDocument",
            "version": "1.10.0",
            "name": "checkpoint-test",
            "furniture": {
                "self_ref": "#/furniture", "children": [],
            },
            "body": {
                "self_ref": "#/body",
                "children": [{"$ref": "#/texts/0"}],
            },
            "groups": [],
            "texts": [{
                "self_ref": "#/texts/0",
                "parent": {"$ref": "#/body"},
                "text": f"Page {page_number}",
                "prov": [{"page_no": page_number}],
            }],
            "pictures": [],
            "tables": [],
            "key_value_items": [],
            "form_items": [],
            "pages": {
                str(page_number): {"page_no": page_number},
            },
        })
        page_markdown = output / "pages" / "markdown" / f"page_{page_number:03d}.md"
        page_markdown.write_text(markdown, encoding="utf-8")
        table = output / "tables" / f"page_{page_number:03d}_table_01.csv"
        table.write_text("value\n1\n", encoding="utf-8")
        page = {
            "page_number": page_number,
            "docling_markdown_file": str(page_markdown),
            "tables": [{"csv_file": str(table)}],
            "pictures": [],
        }
        write_json(output / "routing_manifest.json", {
            "schema_version": "routing-manifest-2.0",
            "pipeline_version": "test",
            "source_pdf": "source.pdf",
            "output_folder": str(output),
            "document_language": {"language": "en"},
            "document_is_scanned_candidate": False,
            "inspection_runtime_seconds": 1,
            "docling_runtime_seconds": 1,
            "page_count": 1,
            "source_page_numbers": [page_number],
            "table_count": 1,
            "picture_count": 0,
            "chart_task_count": 0,
            "photograph_task_count": 0,
            "map_task_count": 0,
            "informative_picture_task_count": 0,
            "picture_crop_failure_count": 0,
            "widget_count": 0,
            "chandra_routing_mode": "shadow",
            "chandra_routing_policy_version": "test",
            "routing_policy": {},
            "chandra_selected_page_count": 0,
            "chandra_task_count": 0,
            "pages": [page],
        })
        decision = {"page_number": page_number, "selected": False}
        (output / "routing_decisions.jsonl").write_text(
            json.dumps(decision) + "\n", encoding="utf-8"
        )
        (output / "chandra_tasks.jsonl").write_text("", encoding="utf-8")
        (output / "picture_tasks.jsonl").write_text("", encoding="utf-8")
        (output / "chart_tasks.jsonl").write_text("", encoding="utf-8")
        write_json(output / "assets" / "manifest.json", {
            "schema_version": "asset-manifest-1.0", "assets": []
        })

    return extract


class PageCheckpointTests(unittest.TestCase):
    def make_store(self, root: Path, configuration: dict | None = None):
        source = root / "source.pdf"
        source.write_bytes(b"synthetic pdf")
        store = PageCheckpointStore(
            root / "checkpoints",
            source,
            3,
            configuration or {"pipeline": "test", "languages": ["eng", "fra"]},
        )
        return store, source

    def test_late_failure_preserves_prior_pages_and_resumes(self) -> None:
        with test_directory() as root:
            store, _source = self.make_store(root)
            first, _ = store.commit_page(1, page_extractor())
            second, _ = store.commit_page(2, page_extractor())
            first_mtime = (first / "document_pages.md").stat().st_mtime_ns
            with self.assertRaisesRegex(RuntimeError, "page 3"):
                store.commit_page(3, page_extractor(fail_page=3))
            self.assertIsNotNone(store.reusable_generation(1))
            self.assertIsNotNone(store.reusable_generation(2))
            self.assertEqual(
                (first / "document_pages.md").stat().st_mtime_ns,
                first_mtime,
            )
            third, _ = store.commit_page(3, page_extractor())
            self.assertTrue((third / "checkpoint.json").is_file())
            self.assertEqual(second.name, "g0001")
            failures = list(store.page_root(3).glob("*.tmp/failure.json"))
            self.assertEqual(len(failures), 1)

    def test_corrupt_and_configuration_mismatched_pages_are_rejected(self) -> None:
        with test_directory() as root:
            store, source = self.make_store(root)
            generation, _ = store.commit_page(1, page_extractor())
            (generation / "document_pages.md").write_text("corrupt", encoding="utf-8")
            self.assertIsNone(store.reusable_generation(1))
            changed = PageCheckpointStore(
                root / "checkpoints", source, 3, {"pipeline": "changed"}
            )
            self.assertIsNone(changed.reusable_generation(1))
            self.assertTrue(generation.is_dir())

    def test_merge_preserves_page_order_boundaries_and_tables(self) -> None:
        with test_directory() as root:
            store, source = self.make_store(root)
            generations = []
            for page_number in (1, 2, 3):
                generation, record = store.commit_page(
                    page_number, page_extractor()
                )
                generations.append((generation, {**record, "reused": page_number < 3}))
            output = root / "output"
            output.mkdir()
            shutil.copy2(source, output / "source.pdf")
            manifest = merge_page_generations(
                output, generations, source, {"widgets": []}
            )
            self.assertEqual(
                [item["page_number"] for item in manifest["pages"]],
                [1, 2, 3],
            )
            markdown = (output / "document_pages.md").read_text(encoding="utf-8")
            self.assertLess(markdown.index("Page 1"), markdown.index("Page 3"))
            self.assertEqual(len(list((output / "tables").glob("*.csv"))), 3)
            self.assertEqual(manifest["page_checkpointing"]["pages_reused"], 2)
            document = json.loads(
                (output / "document.json").read_text(encoding="utf-8")
            )
            self.assertEqual(document["schema_name"], "DoclingDocument")
            self.assertEqual(list(document["pages"]), ["1", "2", "3"])
            self.assertEqual(
                document["body"]["children"],
                [
                    {"$ref": "#/texts/0"},
                    {"$ref": "#/texts/1"},
                    {"$ref": "#/texts/2"},
                ],
            )
            self.assertEqual(
                [item["self_ref"] for item in document["texts"]],
                ["#/texts/0", "#/texts/1", "#/texts/2"],
            )

    def test_real_docling_fixture_matches_merged_document_contract(self) -> None:
        fixture_path = (
            FINAL.parents[3]
            / "data" / "fixtures" / "docling"
            / "cross_page_paragraph.json"
        )
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        merged = merge_docling_page_documents([fixture])

        self.assertEqual(merged, fixture)
        self.assertEqual(merged["schema_name"], "DoclingDocument")
        self.assertIsInstance(merged["pages"], dict)
        self.assertIsInstance(merged["texts"], list)

    def test_inspection_checkpoint_restores_files_and_rewrites_paths(self) -> None:
        with test_directory() as root:
            source = root / "source.pdf"
            source.write_bytes(b"synthetic pdf")
            original = root / "attempt-one"
            native_text = original / "pages" / "native-text" / "page_001.txt"
            native_text.parent.mkdir(parents=True)
            native_text.write_text("native text", encoding="utf-8")
            write_json(original / "forms" / "native_widgets.json", {"widgets": []})
            write_json(original / "pymupdf_inspection.json", {
                "page_count": 1,
                "pages": [{"native_text_file": str(native_text.resolve())}],
            })
            configuration = {"pipeline_version": "test", "threshold": 20}
            checkpoint = commit_inspection_checkpoint(
                root / "checkpoints", source, original, configuration
            )
            restored = root / "attempt-two"
            self.assertTrue(restore_inspection_checkpoint(
                root / "checkpoints", source, restored, configuration
            ))
            inspection = json.loads(
                (restored / "pymupdf_inspection.json").read_text(encoding="utf-8")
            )
            self.assertTrue(inspection["checkpoint_reused"])
            self.assertEqual(
                Path(inspection["pages"][0]["native_text_file"]),
                restored.resolve() / "pages" / "native-text" / "page_001.txt",
            )
            (checkpoint / "pages" / "native-text" / "page_001.txt").write_text(
                "corrupt", encoding="utf-8"
            )
            self.assertFalse(restore_inspection_checkpoint(
                root / "checkpoints", source, root / "attempt-three", configuration
            ))


class DoclingPageRangeTests(unittest.TestCase):
    def test_requested_source_page_number_is_preserved(self) -> None:
        with test_directory() as root:
            source = root / "source.pdf"
            source.write_bytes(b"synthetic pdf")
            inspection = root / "inspection.json"
            write_json(inspection, {
                "document_is_scanned_candidate": False,
                "inspection_runtime_seconds": 0.1,
                "widgets": [],
                "pages": [{
                    "page_number": 7,
                    "width": 612,
                    "height": 792,
                    "native_text_characters": 0,
                    "image_count": 0,
                    "is_scanned_candidate": False,
                }],
            })
            output = root / "output"
            captured_arguments = {}

            class FakeOptions:
                def __init__(self, **values):
                    self.__dict__.update(values)

            class FakeDocument:
                texts = []
                tables = []
                pictures = []
                pages = {7: SimpleNamespace(image=None)}

                def export_to_markdown(self, page_no=None):
                    return "Source page 7" if page_no == 7 else "Document"

                def export_to_dict(self):
                    return {
                        "schema_name": "DoclingDocument",
                        "version": "1.10.0",
                        "name": "page-range-test",
                        "furniture": {"self_ref": "#/furniture", "children": []},
                        "body": {"self_ref": "#/body", "children": []},
                        "groups": [],
                        "texts": [],
                        "pictures": [],
                        "tables": [],
                        "key_value_items": [],
                        "form_items": [],
                        "pages": {"7": {"page_no": 7}},
                    }

            class FakeConverter:
                def __init__(self, **_values):
                    pass

                def convert(self, _source, **values):
                    captured_arguments.update(values)
                    return SimpleNamespace(document=FakeDocument())

            base_models = ModuleType("docling.datamodel.base_models")
            base_models.InputFormat = SimpleNamespace(PDF="pdf")
            pipeline_options = ModuleType("docling.datamodel.pipeline_options")
            pipeline_options.PdfPipelineOptions = FakeOptions
            pipeline_options.TableStructureOptions = FakeOptions
            pipeline_options.TesseractCliOcrOptions = FakeOptions
            document_converter = ModuleType("docling.document_converter")
            document_converter.DocumentConverter = FakeConverter
            document_converter.PdfFormatOption = FakeOptions

            with (
                patch.dict(sys.modules, {
                    "docling": ModuleType("docling"),
                    "docling.datamodel": ModuleType("docling.datamodel"),
                    "docling.datamodel.base_models": base_models,
                    "docling.datamodel.pipeline_options": pipeline_options,
                    "docling.document_converter": document_converter,
                }),
                patch.dict("os.environ", {"DOCLING_ARTIFACTS_PATH": str(root)}),
            ):
                run_docling_extraction(
                    source,
                    output,
                    inspection,
                    ["eng", "fra"],
                    "shadow",
                    set(),
                    page_range=(7, 7),
                )

            self.assertEqual(captured_arguments["page_range"], (7, 7))
            manifest = json.loads(
                (output / "routing_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["source_page_numbers"], [7])
            self.assertEqual(manifest["pages"][0]["page_number"], 7)
            self.assertTrue(
                (output / "pages" / "markdown" / "page_007.md").is_file()
            )


if __name__ == "__main__":
    unittest.main()
