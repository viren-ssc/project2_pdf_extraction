"""Standard-library tests for pipeline file safety and picture task handling."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path


PIPELINE_PATH = Path(__file__).with_name("pipeline.py")
sys.path.insert(0, str(PIPELINE_PATH.parent))
import common as COMMON  # noqa: E402
import vision as VISION  # noqa: E402

SPEC = importlib.util.spec_from_file_location("final_pipeline", PIPELINE_PATH)

if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load pipeline module: {PIPELINE_PATH}")

PIPELINE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PIPELINE)


def artifact_fixture(run, *, tables=False, formula=False, chart=False):
    """Deterministic live-Docling stand-in; inference is outside this fixture."""
    import copy
    import json
    from types import SimpleNamespace
    from PIL import Image
    from test_table_serialization import cell

    text = "The report presents the annual results for Canada and the public."
    box = {"l": 10, "t": 10, "r": 90, "b": 40, "coord_origin": "TOPLEFT"}
    variants = [
        [cell("Name", 0, 0, column_header=True), cell("Value", 0, 1, column_header=True), cell("Canada", 1, 0), cell("10", 1, 1)],
        [cell("Revenue", 0, 0, column_end=2, column_header=True), cell("2025", 1, 0, column_header=True), cell("2026", 1, 1, column_header=True), cell("10", 2, 0), cell("20", 2, 1)],
        [cell("Region", 0, 0, column_header=True), cell("Total", 0, 1, column_header=True), cell("Canada", 1, 0, row_header=True), cell("10", 1, 1)],
        [cell("Section", 0, 0, column_end=2, row_section=True), cell("North", 1, 0), cell("12", 1, 1)],
    ] if tables else []
    exported = {"body": {"children": []}, "groups": [], "texts": [], "tables": [], "pictures": [],
                "pages": {str(n): {"size": {"width": 100, "height": 100}} for n in (1, 2)}}
    class Item(SimpleNamespace):
        def model_dump(self, **kwargs):
            return {k: v for k, v in vars(self).items() if k != "model_dump"}
    def live(record):
        return Item(**{**record, "prov": [Item(**p) for p in record["prov"]]})
    texts = []
    for n in (1, 2):
        r = {"self_ref": f"#/texts/{n-1}", "text": text, "label": "text", "prov": [{"page_no": n, "bbox": box}]}
        texts.append(live(r));exported["texts"].append(r);exported["body"]["children"].append({"$ref":r["self_ref"]})
    table_items = []
    for i, cells in enumerate(variants):
        converted = [{"text": c["text"], "start_row_offset_idx": c["row_start"], "end_row_offset_idx": c["row_end"],
                      "start_col_offset_idx": c["column_start"], "end_col_offset_idx": c["column_end"],
                      "row_span": c["row_span"], "col_span": c["column_span"], "column_header": c["is_column_header"],
                      "row_header": c["is_row_header"], "row_section": c["is_row_section"], "bbox": box} for c in cells]
        r = {"self_ref": f"#/tables/{i}", "label": "table", "prov": [{"page_no": 1+i%2, "bbox": box}],
             "data": {"num_rows": max(c["row_end"] for c in cells), "num_cols": 2, "table_cells": converted}}
        item = live(r)
        def dataframe(cells=cells):
            import pandas as pd
            return pd.DataFrame([[c["text"], c["row_start"], c["column_start"]] for c in cells])
        item.export_to_dataframe = dataframe
        table_items.append(item);exported["tables"].append(r);exported["body"]["children"].append({"$ref":r["self_ref"]})
    pictures = []
    if chart:
        r = {"self_ref": "#/pictures/0", "label": "picture", "prov": [{"page_no": 2, "bbox": {**box, "t": 60, "b": 90}}]}
        item = live(r);item.annotations = [{"predicted_classes": [{"class_name": "bar_chart", "confidence": 0.99}]}]
        item.get_image = lambda doc: Image.new("RGB", (32, 32), "white")
        pictures.append(item);exported["pictures"].append(r);exported["body"]["children"].append({"$ref":r["self_ref"]})
    document = SimpleNamespace(texts=texts, tables=table_items, pictures=pictures,
        pages={n: SimpleNamespace(image=SimpleNamespace(pil_image=Image.new("RGB", (100,100), "white"))) for n in (1,2)},
        num_pages=lambda: 2, export_to_markdown=lambda: text, export_to_dict=lambda: copy.deepcopy(exported),
        iterate_items=lambda: iter((x, 0) for x in [*texts, *table_items, *pictures]))
    (run / "source.pdf").write_bytes(b"%PDF-1.4\nartifact fixture\n")
    pages = []
    for n in (1,2):
        path = run / f"native-{n}.txt";path.write_text(text)
        pages.append({"page_number": n, "width": 100, "height": 100, "native_text_file": str(path),
                      "native_text_characters": len(text), "is_scanned_candidate": False,
                      "formula_evidence": {"is_formula_page": formula and n == 1, "signals": [], "regions": [{"bounding_box": [10, 10, 30, 20]}] if formula and n == 1 else []}})
    COMMON.write_json(run / "pymupdf_inspection.json", {"pages": pages, "widgets": []})
    return document, exported


class PipelineIoTests(unittest.TestCase):
    def test_cpu_outputs_keep_structured_tables_and_complete_routing_authority(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        from document_assembly import assemble_document
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "run";run.mkdir()
            document, exported = artifact_fixture(run, tables=True, formula=True, chart=True)
            for table in document.tables:
                table.export_to_dataframe = lambda: self.fail("derived DataFrame export must not run")
            PIPELINE.run_docling_extraction(run / "source.pdf", run, run / "pymupdf_inspection.json",
                ["eng", "fra"], "enabled", set(), converter=SimpleNamespace(convert=lambda p: SimpleNamespace(document=document)))
            self.assertFalse((run / "tables").exists())
            self.assertFalse((run / "routing_decisions.jsonl").exists())
            manifest = json.loads((run / "routing_manifest.json").read_text())
            for page in manifest["pages"]:
                decision = page["chandra_routing"]
                for field in ("selected_text_source", "decision", "submit", "page_class", "reasons", "features",
                              "policy_version", "policy_deployment_status", "manual_force", "is_scan_candidate"):
                    self.assertIn(field, decision)
                self.assertTrue(all("csv_file" not in t for t in page["tables"]))
            self.assertEqual(manifest["chandra_task_count"], 0)
            formula_page = manifest["pages"][0]
            self.assertTrue(formula_page["formula_evidence"]["is_formula_page"])
            self.assertTrue(formula_page["formula_evidence"]["regions"])
            self.assertEqual(formula_page["selected_text_source"], "native")
            self.assertEqual(len((run / "picture_tasks.jsonl").read_text().splitlines()), 1)
            before = assemble_document(run)
            self.assertTrue(before["pages"][0]["has_formula"])
            self.assertEqual(before["pages"][0]["formula_evidence"], formula_page["formula_evidence"])
            self.assertEqual(before["pages"][0]["final_text_source"], "native")
            # Historical, non-authoritative sidecars cannot change assembly.
            (run / "routing_decisions.jsonl").write_text("not authoritative")
            (run / "tables").mkdir();(run / "tables/old.csv").write_text("incorrect table")
            self.assertEqual(assemble_document(run), before)
            self.assertEqual(len(before["tables"]), 4)
            self.assertEqual(json.loads((run / "document.json").read_text()), exported)

    def test_probe_quotes_atomic_write_failure_and_restart(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from test_ocr_routing import integrity_tsv
        tsv=integrity_tsv().replace("\tgovernment\n", '\t"government\n')
        completed=SimpleNamespace(returncode=0,stdout=tsv,stderr="diagnostic only")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);image=root/"page.png";image.write_bytes(b"fixture")
            with patch.object(PIPELINE.subprocess,"run",return_value=completed) as sender:
                quality,invocation=PIPELINE.run_tesseract_tsv_probe(image,["eng","fra"],root,1)
                self.assertEqual(sender.call_count,1)
                self.assertIn('"government', (root/"page_001.txt").read_text())
                self.assertNotIn("\t", (root/"page_001.txt").read_text())
                self.assertEqual((root/"page_001.tsv").read_text(),tsv)
                self.assertEqual(invocation["stderr"],"diagnostic only")
                original=PIPELINE.write_text_secure
                for suffix in (".tsv",".txt"):
                    def interrupted(path,text,suffix=suffix):
                        if path.name=="page_001"+suffix:raise OSError("interrupted atomic output")
                        return original(path,text)
                    with patch.object(PIPELINE,"write_text_secure",side_effect=interrupted):
                        failed,_=PIPELINE.run_tesseract_tsv_probe(image,["eng","fra"],root,1)
                    self.assertFalse(failed["execution_succeeded"])
                    self.assertEqual(failed["text"],"")
                    recovered,_=PIPELINE.run_tesseract_tsv_probe(image,["eng","fra"],root,1)
                    self.assertEqual(recovered["text"],quality["text"])
                    self.assertEqual(recovered["repeated_token_fraction"],quality["repeated_token_fraction"])
                with patch("ocr_routing.parse_tesseract_tsv",side_effect=ValueError("interrupted validation")):
                    failed,_=PIPELINE.run_tesseract_tsv_probe(image,["eng","fra"],root,1)
                self.assertFalse(failed["execution_succeeded"])
                self.assertFalse((root/"routing_manifest.json").exists())

    def test_routing_manifest_interruption_preserves_deterministic_ocr_selection(self):
        import json
        from unittest.mock import patch
        from types import SimpleNamespace
        from test_ocr_routing import TSV_HEADER
        from document_assembly import assemble_document
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/"run";run.mkdir();document,_=artifact_fixture(run)
            inspection=json.loads((run/"pymupdf_inspection.json").read_text())
            inspection["pages"][0]["is_scanned_candidate"]=True
            inspection["pages"][0]["native_text_characters"]=0
            Path(inspection["pages"][0]["native_text_file"]).write_text("")
            COMMON.write_json(run/"pymupdf_inspection.json",inspection)
            text='The "report presents the annual results for Canada and the public.'
            tsv=TSV_HEADER+"1\t1\t0\t0\t0\t0\t0\t0\t1000\t1000\t-1\t\n"+"".join(
                f"5\t1\t1\t1\t1\t{i}\t10\t20\t80\t20\t95\t{word}\n"
                for i,word in enumerate(text.split(),1))
            completed=SimpleNamespace(returncode=0,stdout=tsv,stderr="")
            converter=SimpleNamespace(convert=lambda p:SimpleNamespace(document=document))
            original=PIPELINE.write_json
            def interrupted(path,value):
                if path.name=="routing_manifest.json":raise OSError("interrupted manifest")
                return original(path,value)
            with patch.object(PIPELINE.subprocess,"run",return_value=completed) as sender, \
                 patch.object(PIPELINE,"render_pdf_page_at_dpi",return_value={"width":1000,"height":1000,"dpi":300}), \
                 patch("ocr_routing.compute_image_quality",return_value={}):
                with patch.object(PIPELINE,"write_json",side_effect=interrupted):
                    with self.assertRaisesRegex(OSError,"interrupted manifest"):
                        PIPELINE.run_docling_extraction(run/"source.pdf",run,run/"pymupdf_inspection.json",["eng","fra"],"enabled",set(),converter=converter)
                first=(run/"pages/tesseract/page_001.txt").read_bytes()
                self.assertEqual(sender.call_count,1)
                PIPELINE.run_docling_extraction(run/"source.pdf",run,run/"pymupdf_inspection.json",["eng","fra"],"enabled",set(),converter=converter)
                self.assertEqual(sender.call_count,2)  # One per extraction attempt, none for validation.
            self.assertEqual((run/"pages/tesseract/page_001.txt").read_bytes(),first)
            page=json.loads((run/"routing_manifest.json").read_text())["pages"][0]
            self.assertEqual(page["selected_text_source"],"tesseract")
            canonical=assemble_document(run)
            self.assertIn(text,canonical["training_text"])
            self.assertNotIn("5\t1\t",canonical["training_text"])

    def test_secure_text_write_replaces_regular_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            target = Path(temporary_folder) / "result.txt"
            COMMON.write_text_secure(target, "first")
            COMMON.write_text_secure(target, "second")

            self.assertEqual(target.read_text(encoding="utf-8"), "second")
            if os.name != "nt":
                self.assertEqual(target.stat().st_mode & 0o777, 0o600)

    def test_atomic_picture_write_preserves_png_format(self) -> None:
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is not installed")

        with tempfile.TemporaryDirectory() as temporary_folder:
            target = Path(temporary_folder) / "picture.png"
            image = Image.new("RGB", (2, 2), "white")
            COMMON.replace_output_file(target, image.save)

            with Image.open(target) as saved:
                self.assertEqual(saved.format, "PNG")

    @unittest.skipIf(os.name == "nt", "Reliable symlink tests require POSIX")
    def test_validate_output_tree_rejects_symlinked_entry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder) / "run"
            root.mkdir()
            outside = Path(temporary_folder) / "outside.txt"
            outside.write_text("outside", encoding="utf-8")
            (root / "result.txt").symlink_to(outside)

            with self.assertRaises(ValueError):
                COMMON.validate_output_tree(root, Path(temporary_folder))

    @unittest.skipIf(os.name == "nt", "Path aliases require POSIX symlinks")
    def test_validate_output_tree_accepts_trusted_root_alias(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            physical_root = Path(temporary_folder) / "physical"
            physical_root.mkdir()
            alias_parent = Path(temporary_folder) / "alias-parent"
            alias_parent.symlink_to(physical_root.parent, target_is_directory=True)
            alias_root = alias_parent / "physical"
            run = physical_root / "run"
            run.mkdir()

            self.assertEqual(
                COMMON.validate_output_tree(run, alias_root),
                run.resolve(),
            )

    def test_picture_classification_routes_photos_and_excludes_logos(self) -> None:
        class Picture:
            def __init__(self, class_name: str) -> None:
                self.annotations = [{
                    "predicted_classes": [{
                        "class_name": class_name,
                        "confidence": 0.99,
                    }],
                }]

        photograph = PIPELINE.picture_classification(Picture("photograph"))
        map_picture = PIPELINE.picture_classification(Picture("map"))
        geographical_map = PIPELINE.picture_classification(
            Picture("geographical_map")
        )
        topographical_map = PIPELINE.picture_classification(
            Picture("topographical_map")
        )
        logo = PIPELINE.picture_classification(Picture("logo"))
        chart = PIPELINE.picture_classification(Picture("bar_chart"))
        flow_chart = PIPELINE.picture_classification(Picture("flow_chart"))

        self.assertEqual(photograph["granite_task_type"], "photograph")
        self.assertTrue(photograph["is_photograph"])
        self.assertEqual(map_picture["granite_task_type"], "map")
        self.assertTrue(map_picture["is_map"])
        self.assertEqual(geographical_map["granite_task_type"], "map")
        self.assertTrue(geographical_map["is_map"])
        self.assertEqual(topographical_map["granite_task_type"], "map")
        self.assertTrue(topographical_map["is_map"])
        self.assertTrue(logo["is_excluded"])
        self.assertIsNone(logo["granite_task_type"])
        self.assertEqual(chart["granite_task_type"], "chart")
        self.assertEqual(flow_chart["granite_task_type"], "chart")

    def test_granite_task_rejects_cross_run_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            root = Path(temporary_folder)
            run = root / "run"
            (run / "assets").mkdir(parents=True)
            (run / "charts").mkdir()
            outside_image = root / "outside.png"
            outside_image.write_bytes(b"image")
            task = {
                "schema_version": PIPELINE.PICTURE_TASK_SCHEMA_VERSION,
                "task_type": "photograph",
                "source_run_folder": str(run),
                "page_number": 1,
                "picture_number": 1,
                "classification": "photograph",
                "image": str(outside_image),
                "output_folder": str(run / "charts" / "photo"),
                "expected_output_language": "unknown",
                "language_detection": {"language": "unknown"},
            }

            with self.assertRaises(ValueError):
                VISION.validate_granite_task(task)

    def test_generated_picture_task_matches_gpu_schema(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_folder:
            run = Path(temporary_folder) / "run"
            (run / "assets").mkdir(parents=True)
            (run / "charts").mkdir()
            image = run / "assets" / "picture.png"
            image.write_bytes(b"image")
            generated_task = {
                "schema_version": PIPELINE.PICTURE_TASK_SCHEMA_VERSION,
                "task_type": "photograph",
                "source_run_folder": str(run),
                "page_number": 2,
                "picture_number": 1,
                "classification": "photograph",
                "classification_confidence": 0.91,
                "image": str(image),
                "output_folder": str(run / "charts" / "photo"),
                "expected_output_language": "fr",
                "language_detection": {
                    "language": "fr",
                    "source": "page_text",
                },
            }

            validated = VISION.validate_granite_task(
                generated_task, {run.resolve()}
            )

            self.assertEqual(validated["expected_output_language"], "fr")
            self.assertIsInstance(validated["language_detection"], dict)

    def test_unavailable_informative_crop_is_a_failure(self) -> None:
        picture = {
            "image_file": None,
            "image_error": "picture_crop_unavailable",
            "classification": {"granite_task_type": "photograph"},
        }

        self.assertTrue(PIPELINE.informative_picture_crop_failed(picture))

    def test_suppressed_informative_crop_is_not_a_failure(self) -> None:
        picture = {
            "image_file": "assets/page_017_picture_08.png",
            "classification": {"granite_task_type": "chart"},
            "granite_candidate": True,
            "granite_eligible": False,
            "granite_suppression_reasons": [
                "GRANITE_SUPPRESSED_CHANDRA_PAGE"
            ],
        }

        self.assertFalse(PIPELINE.informative_picture_crop_failed(picture))


if __name__ == "__main__":
    unittest.main()
