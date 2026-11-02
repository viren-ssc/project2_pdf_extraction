"""Tests for selective, explainable Chandra OCR routing."""

from __future__ import annotations

import shutil
import sys
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest import mock


SCRIPT_FOLDER = Path(__file__).resolve().parent
if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

import common as COMMON  # noqa: E402
import ocr_routing as ROUTING  # noqa: E402
import pipeline as PIPELINE  # noqa: E402
import vision as VISION  # noqa: E402


@contextmanager
def test_directory():
    """Provide a run-local directory for path-containment tests."""

    root = SCRIPT_FOLDER / f".ocr-routing-test-{uuid.uuid4().hex}"
    root.mkdir()
    try:
        yield root.resolve()
    finally:
        shutil.rmtree(root, ignore_errors=True)


TSV_HEADER = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"


def integrity_tsv():
    words = ['The', 'government', 'of', 'Canada', 'reports', 'the', 'results', 'of',
             'the', 'review', 'and', 'the', 'findings', 'in', 'this', 'report',
             'are', 'clear', 'for', 'everyone']
    return TSV_HEADER + "1\t1\t0\t0\t0\t0\t0\t0\t1000\t1000\t-1\t\n" + "".join(
        f"5\t1\t1\t1\t1\t{i}\t10\t20\t30\t40\t95\t{w}\n"
        for i, w in enumerate(words, 1))


class TesseractIntegrityTests(unittest.TestCase):
    def test_literal_quotes_cannot_consume_following_records(self):
        tsv = integrity_tsv().replace("\tgovernment\n", '\t"government\n')
        result = ROUTING.parse_tesseract_tsv(tsv)
        self.assertIn('"government', result["text"])
        self.assertNotIn("\t", result["text"])
        self.assertEqual(result["word_count"], 20)

    def test_corrupt_plain_text_reconstructs_and_records_warning(self):
        tsv = integrity_tsv();plain = "Normal OCR prose\n" + "\n".join(tsv.splitlines()[2:])
        result = ROUTING.parse_tesseract_tsv(tsv, plain)
        self.assertEqual(result["text"], ROUTING.parse_tesseract_tsv(tsv)["text"])
        self.assertNotIn("\t", result["text"])
        self.assertIn("tesseract_plain_text_invalid_reconstructed_from_tsv", result["warnings"])
        self.assertEqual(result["word_count"], 20)
        self.assertEqual(result["mean_confidence"], 95)
        self.assertEqual(result["lexicality"], ROUTING.parse_tesseract_tsv(tsv)["lexicality"])
        features = ROUTING.compute_quality_features(result["text"],tesseract_quality=result)
        self.assertEqual(features["tesseract_quality"]["text"], result["text"])
        self.assertEqual(ROUTING.parse_tesseract_tsv(tsv,plain),result)
        self.assertEqual(ROUTING.route_page(features,mode="enabled",is_scan_candidate=True),
                         ROUTING.route_page(features,mode="enabled",is_scan_candidate=True))

    def test_tables_numbered_clauses_and_single_schema_line_are_retained(self):
        tsv = integrity_tsv()
        for plain in ("1. Legal clause\n2. Another clause", "year\ttotal\n2020\t50\n2021\t60",
                      "Normal prose\n" + tsv.splitlines()[2],
                      "\n".join("\t".join(str(i+j) for j in range(12)) for i in range(10,30))):
            with self.subTest(plain=plain):
                result=ROUTING.parse_tesseract_tsv(tsv,plain)
                self.assertEqual(result["text"],plain)
                self.assertFalse(result["text_integrity"]["invalid"])

    def test_empty_and_valid_plain_text_keep_existing_selection(self):
        tsv=integrity_tsv()
        self.assertTrue(ROUTING.parse_tesseract_tsv(tsv)["text"])
        valid=ROUTING.parse_tesseract_tsv(tsv,"Valid OCR text")
        self.assertEqual(valid["text"],"Valid OCR text")
        self.assertEqual(valid["word_count"],3)
        self.assertEqual(valid["tsv_word_count"],20)

    def test_corrupt_plain_without_tsv_is_explicit_failure(self):
        plain="OCR prefix\n" + "\n".join(integrity_tsv().splitlines()[2:])
        result=ROUTING.parse_tesseract_tsv("",plain)
        self.assertEqual(result["text"],"")
        self.assertFalse(result["execution_succeeded"])
        self.assertIn("tesseract_plain_text_invalid_no_usable_tsv",result["warnings"])


class RepetitionCandidateBTests(unittest.TestCase):
    def route_text(self, text):
        quality = ROUTING.parse_tesseract_tsv(integrity_tsv(), text)
        features = ROUTING.compute_quality_features(text, tesseract_quality=quality,
                                                   docling_uses_tesseract=True)
        return ROUTING.route_page(features, mode="enabled", is_scan_candidate=True)

    def test_english_and_french_connectors_are_telemetry_not_failures(self):
        fixtures = [
            " ".join(f"the finding{i} of value{i} and report{i} in section{i} to item{i}" for i in range(100)),
            " ".join(f"de la le les des et observation{i} mesure{i} rapport{i}" for i in range(100)),
        ]
        for text in fixtures:
            with self.subTest(text=text[:30]):
                decision = self.route_text(text)
                acceptance = decision["tesseract_acceptance"]
                self.assertGreater(acceptance["legacy_repeated_token_fraction"], 0.12)
                self.assertFalse(acceptance["repetition_v2_candidate_b"])
                self.assertTrue(acceptance["accepted"])
                self.assertEqual(decision["selected_text_source"], "tesseract")
                self.assertFalse(decision["submit"])
                self.assertNotIn("tesseract_repeated_tokens", decision["reasons"])
                self.assertNotIn("tesseract_repetition_loop", decision["reasons"])

    def test_true_loop_families_route_with_specific_provenance(self):
        import random
        rng = random.Random(7)
        collapsed = " ".join("signal " + rng.choice(
            ["matrix", "stack", "rotor", "drive", "phase", "flux", "coil", "field", "shaft", "load"])
            for _ in range(200))
        fixtures = [
            ("total " * 80, "R"),
            ("alpha beta gamma delta epsilon zeta theta lambda " * 20, "P"),
            ("alpha beta gamma delta epsilon\n" * 20, "L_AND_NGRAM3"),
            (collapsed, "D_AND_NGRAM2"),
        ]
        for text, trigger in fixtures:
            with self.subTest(trigger=trigger):
                evidence = ROUTING.repetition_v2_features(text)
                self.assertTrue(evidence["repetition_v2_candidate_b"])
                self.assertIn(trigger, evidence["candidate_b_trigger_reasons"])
                decision = self.route_text(text)
                self.assertTrue(decision["submit"])
                self.assertIn("tesseract_repetition_loop", decision["reasons"])
                self.assertNotIn("tesseract_repeated_tokens", decision["reasons"])

    def test_table_numeric_legal_and_short_edges(self):
        fixtures = [
            "total " * 39,
            "\n".join(f"Total category{i} value{i} report{i} item{i}" for i in range(100)),
            " ".join(f"The patent claim{i} provides method{i} for embodiment{i} and apparatus{i}" for i in range(100)),
            "\n".join(f"year{i} 2020 100 0.5 value{i}" for i in range(100)),
        ]
        for text in fixtures:
            with self.subTest(text=text[:30]):
                self.assertFalse(ROUTING.repetition_v2_features(text)["repetition_v2_candidate_b"])

    def test_recovery_repairs_before_features_and_cache_tracks_selected_text(self):
        tsv = integrity_tsv()
        raw = "Normal OCR prose\n" + "\n".join(tsv.splitlines()[2:])
        with test_directory() as root:
            path = root / "page.tsv"; path.write_text(tsv)
            quality = ROUTING.validated_tesseract_quality({"text": raw,
                "raw_tsv_file": str(path), "repeated_token_fraction": 0.99})
            self.assertNotIn("\t", quality["text"])
            self.assertEqual(quality["original_repeated_token_fraction"], 0.99)
            self.assertFalse(quality["repetition_v2"]["repetition_v2_candidate_b"])
            self.assertEqual(path.read_text(), tsv)
            changed = ROUTING.validated_tesseract_quality({**quality, "text": "total " * 80})
            self.assertTrue(changed["repetition_v2"]["repetition_v2_candidate_b"])
            self.assertNotEqual(changed["repetition_v2"]["selected_text_sha256"],
                                quality["repetition_v2"]["selected_text_sha256"])


class OcrRoutingTests(unittest.TestCase):
    def test_clean_digital_page_does_not_route(self) -> None:
        text = "This is a clean Government of Canada report with useful text."
        features = ROUTING.compute_quality_features(text, text)
        decision = ROUTING.route_page(
            features, mode="enabled", is_scan_candidate=False
        )
        self.assertFalse(decision["selected"])
        self.assertFalse(decision["submit"])

    def test_blank_and_photograph_only_pages_are_excluded(self) -> None:
        features = ROUTING.compute_quality_features("")
        for exclusion in ("is_blank", "is_photograph_only"):
            decision = ROUTING.route_page(
                features,
                mode="enabled",
                is_scan_candidate=True,
                **{exclusion: True},
            )
            self.assertFalse(decision["selected"])

    def test_flattened_form_routes_but_interactive_values_remain_authoritative(self) -> None:
        features = ROUTING.compute_quality_features("Name: ____")
        decision = ROUTING.route_page(
            features,
            mode="enabled",
            is_scan_candidate=True,
            is_flattened_form=True,
            has_interactive_widgets=True,
        )
        self.assertTrue(decision["submit"])
        self.assertTrue(decision["interactive_widgets_authoritative"])

    def test_shadow_records_selection_without_submission(self) -> None:
        features = ROUTING.compute_quality_features("")
        decision = ROUTING.route_page(
            features,
            mode="shadow",
            is_scan_candidate=True,
            extraction_failed=True,
        )
        self.assertTrue(decision["selected"])
        self.assertFalse(decision["submit"])
        self.assertEqual(decision["decision"], "shadow_route")

    def test_off_mode_disables_selection(self) -> None:
        decision = ROUTING.route_page(
            ROUTING.compute_quality_features(""),
            mode="off",
            is_scan_candidate=True,
            extraction_failed=True,
        )
        self.assertFalse(decision["selected"])
        self.assertEqual(decision["decision"], "do_not_route")

    def test_low_yield_and_corruption_route(self) -> None:
        features = ROUTING.compute_quality_features("A\ufffd @@@")
        decision = ROUTING.route_page(
            features, mode="enabled", is_scan_candidate=True
        )
        self.assertTrue(decision["selected"])
        self.assertTrue(decision["submit"])
        self.assertEqual(decision["policy_deployment_status"], "production")

        shadow_policy = {
            **ROUTING.load_routing_policy(),
            "deployment_status": "shadow",
        }
        not_deployable = ROUTING.route_page(
            features,
            mode="enabled",
            is_scan_candidate=True,
            policy=shadow_policy,
        )
        self.assertFalse(not_deployable["submit"])
        self.assertIn("shadow_policy_not_deployable", not_deployable["reasons"])

    def test_catastrophic_quality_failure_uses_existing_retry_route(self) -> None:
        decision = ROUTING.route_page(
            ROUTING.compute_quality_features("xqqzz 11lll //// @@@"),
            mode="enabled",
            is_scan_candidate=True,
            extraction_partial=True,
        )
        self.assertTrue(decision["submit"])
        self.assertEqual(decision["selected_text_source"], "chandra")
        self.assertIn("docling_extraction_failure", decision["reasons"])

    def test_routing_decision_preserves_scan_candidate_input(self) -> None:
        decision = ROUTING.route_page(
            ROUTING.compute_quality_features("short"),
            mode="shadow",
            is_scan_candidate=True,
        )
        self.assertTrue(decision["is_scan_candidate"])
        self.assertEqual(decision["schema_version"], "ocr-routing-3.0")

    def test_clipped_coverage_is_page_local(self) -> None:
        first_page_boxes = [
            {"left": -10, "top": 10, "right": 60, "bottom": 60}
        ]
        second_page_boxes = [
            {"left": 0, "top": 0, "right": 100, "bottom": 100}
        ]

        first = PIPELINE.clipped_box_coverage(first_page_boxes, 100, 100)
        second = PIPELINE.clipped_box_coverage(second_page_boxes, 100, 100)

        self.assertEqual(first, 0.3)
        self.assertEqual(second, 1.0)
        self.assertNotEqual(first, second)

    def test_coverage_accepts_bottom_left_docling_coordinates(self) -> None:
        coverage = PIPELINE.clipped_box_coverage(
            [{"left": 10, "top": 90, "right": 60, "bottom": 40}],
            100,
            100,
        )
        self.assertEqual(coverage, 0.25)

    def test_task_validation_rejects_path_escape(self) -> None:
        with test_directory() as root:
            run = root / "run"
            run.mkdir()
            (run / "source.pdf").write_bytes(b"pdf")
            image = run / "page.png"
            image.write_bytes(b"png")
            task = {
                "schema_version": ROUTING.CHANDRA_TASK_SCHEMA_VERSION,
                "task_type": "chandra_ocr",
                "source_run_folder": str(run),
                "source_pdf": str(run / "source.pdf"),
                "page_number": 1,
                "image": str(image),
                "output_folder": str(root / "escaped"),
                "prompt_name": "ocr_layout",
                "prompt_version": "chandra-packaged-ocr-layout-1",
                "dpi": 200,
                "max_tokens": 12_384,
                "temperature": 0,
                "top_p": 0.1,
                "priority": "quality_fallback",
                "route_class": "printed_scan",
                "expected_language": "unknown",
                "formula_region_hints": [],
            }
            with self.assertRaisesRegex(ValueError, "escapes source run"):
                ROUTING.validate_chandra_task(task, {run})

    def test_granite_prompts_preserve_tags_and_token_limits(self) -> None:
        csv_prompt, summary_prompt = VISION.chart_prompts("en")
        photograph = VISION.photograph_prompt("fr")
        map_summary = VISION.map_prompt("en")
        self.assertEqual(csv_prompt["user"], "<chart2csv>")
        self.assertEqual(csv_prompt["max_tokens"], 1024)
        self.assertEqual(summary_prompt["max_tokens"], 384)
        self.assertEqual(photograph["max_tokens"], 192)
        self.assertIn("Ne devinez jamais", photograph["system"])
        self.assertEqual(map_summary["prompt_version"], "granite-map-1")
        self.assertIn("Never infer", map_summary["system"])

    def test_tesseract_tsv_confidence_and_quality_gate(self) -> None:
        header = (
            "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\t"
            "left\ttop\twidth\theight\tconf\ttext\n"
        )
        rows = [f"1\t1\t0\t0\t0\t0\t0\t0\t1000\t1000\t-1\t\n"] + [
            f"5\t1\t1\t1\t{1 if index <= 4 else 2}\t{index}\t"
            f"10\t10\t80\t20\t95\t{word}\n"
            for index, word in enumerate(
                ["The", "Government", "of", "Canada", "report", "is", "clear", "today"],
                start=1,
            )
        ]
        quality = ROUTING.parse_tesseract_tsv(header + "".join(rows))
        features = ROUTING.compute_quality_features(
            quality["text"], "", tesseract_quality=quality
        )
        decision = ROUTING.route_page(
            features,
            mode="enabled",
            page_class="printed_scan",
            is_scan_candidate=True,
        )
        self.assertEqual(quality["median_confidence"], 95.0)
        self.assertIn("\n", quality["text"])
        self.assertEqual(decision["selected_text_source"], "tesseract")
        self.assertFalse(decision["submit"])

    def test_tesseract_acceptance_fails_when_one_check_fails(self) -> None:
        quality = {
            "execution_succeeded": True,
            "text": "The Government of Canada report is clear today",
            "word_count": 8,
            "mean_confidence": 71.0,
            "median_confidence": 95.0,
            "low_confidence_fraction": 0.0,
            "empty_line_rate": 0.0,
            "recognized_text_coverage": 0.02,
            "lexicality": 0.5,
            "repeated_token_fraction": 0.0,
            "suspicious_output": False,
        }
        features = ROUTING.compute_quality_features(
            quality["text"], tesseract_quality=quality
        )
        decision = ROUTING.route_page(
            features,
            mode="shadow",
            page_class="printed_scan",
            is_scan_candidate=True,
        )
        acceptance = decision["tesseract_acceptance"]
        self.assertFalse(acceptance["accepted"])
        self.assertEqual(acceptance["maximum_failed_checks"], 0)
        self.assertIn("tesseract_low_mean_confidence", acceptance["failed_checks"])
        self.assertEqual(len(acceptance["checks"]), 12)

    def test_docling_tesseract_similarity_is_not_independent(self) -> None:
        quality = {
            "execution_succeeded": True,
            "text": "The Government of Canada report is clear today",
            "word_count": 8,
            "mean_confidence": 95.0,
            "median_confidence": 95.0,
            "low_confidence_fraction": 0.0,
            "empty_line_rate": 0.0,
            "recognized_text_coverage": 0.02,
            "lexicality": 0.5,
            "repeated_token_fraction": 0.0,
            "suspicious_output": False,
        }
        features = ROUTING.compute_quality_features(
            quality["text"],
            tesseract_quality=quality,
            docling_uses_tesseract=True,
        )
        decision = ROUTING.route_page(
            features,
            mode="shadow",
            page_class="printed_scan",
            is_scan_candidate=True,
        )
        similarity_check = next(
            check for check in decision["tesseract_acceptance"]["checks"]
            if check["name"] == "minimum_independent_similarity"
        )
        self.assertEqual(similarity_check["status"], "not_applicable")
        self.assertTrue(decision["tesseract_acceptance"]["accepted"])

    def test_complex_scan_routes_before_tesseract_acceptance(self) -> None:
        quality = {
            "execution_succeeded": True,
            "text": "The Government of Canada report is clear today",
            "word_count": 8,
            "mean_confidence": 95.0,
            "median_confidence": 95.0,
            "low_confidence_fraction": 0.0,
            "empty_line_rate": 0.0,
            "recognized_text_coverage": 0.02,
            "lexicality": 0.5,
            "repeated_token_fraction": 0.0,
            "suspicious_output": False,
        }
        features = ROUTING.compute_quality_features(
            quality["text"],
            tesseract_quality=quality,
            docling_uses_tesseract=True,
            table_coverage=0.25,
            picture_coverage=0.4,
        )
        decision = ROUTING.route_page(
            features,
            mode="shadow",
            page_class="printed_scan",
            is_scan_candidate=True,
        )
        self.assertGreaterEqual(decision["complexity"]["score"], 2)
        self.assertEqual(decision["shadow_selected_text_source"], "chandra")
        self.assertIn("COMPLEX_SCAN", decision["reasons"])

    def test_picture_routing_suppresses_handwriting_and_allows_distinct_chart(self) -> None:
        policy = ROUTING.load_routing_policy()
        picture = {
            "image_file": "crop.png",
            "bounding_box": {"left": 0, "top": 0, "right": 40, "bottom": 40},
            "classification": {
                "granite_task_type": "chart",
                "is_chart": True,
                "top_confidence": 0.98,
            },
        }
        handwriting = PIPELINE.picture_routing_decision(
            picture,
            {
                "shadow_selected_text_source": "chandra",
                "selected_text_source": "docling",
                "tesseract_acceptance": {
                    "critical_failures": ["tesseract_suspicious_output"]
                },
            },
            policy,
            page_width=100,
            page_height=100,
            page_class="handwriting_or_flattened_form",
            form_candidate=False,
            table_boxes=[],
        )
        distinct = PIPELINE.picture_routing_decision(
            picture,
            {
                "shadow_selected_text_source": "chandra",
                "selected_text_source": "docling",
                "tesseract_acceptance": {"critical_failures": []},
            },
            policy,
            page_width=100,
            page_height=100,
            page_class="printed_scan",
            form_candidate=False,
            table_boxes=[],
        )
        self.assertFalse(handwriting["granite_eligible"])
        self.assertIn(
            "POSSIBLE_HANDWRITING_CHART_CONFUSION",
            handwriting["granite_suppression_reasons"],
        )
        self.assertTrue(distinct["granite_eligible"])
        self.assertIn(
            "DISTINCT_CHART_AND_CHANDRA_PAGE",
            distinct["granite_routing_reasons"],
        )

    def test_page_sized_chart_is_suppressed_on_chandra_page(self) -> None:
        policy = ROUTING.load_routing_policy()
        result = PIPELINE.picture_routing_decision(
            {
                "image_file": "crop.png",
                "bounding_box": {"left": 0, "top": 0, "right": 90, "bottom": 90},
                "classification": {
                    "granite_task_type": "chart",
                    "is_chart": True,
                    "top_confidence": 0.99,
                },
            },
            {
                "shadow_selected_text_source": "chandra",
                "tesseract_acceptance": {"critical_failures": []},
            },
            policy,
            page_width=100,
            page_height=100,
            page_class="printed_scan",
            form_candidate=False,
            table_boxes=[],
        )
        self.assertFalse(result["granite_eligible"])
        self.assertIn(
            "GRANITE_SUPPRESSED_CHANDRA_PAGE",
            result["granite_suppression_reasons"],
        )

    def test_formula_metadata_and_neutral_digital_routing(self) -> None:
        no_formula = ROUTING.math_span_evidence([
            {"text": "Total = 5", "font": "Arial", "bbox": [0, 0, 1, 1]}
        ])
        formula = ROUTING.math_span_evidence([
            {"text": "∫ f(x) dx", "font": "STIXMath", "bbox": [0, 0, 1, 1]}
        ])
        fraction = ROUTING.math_span_evidence([
            {"text": "E = a/b", "font": "Arial", "bbox": [0, 0, 1, 1]}
        ])
        self.assertFalse(no_formula["is_formula_page"])
        self.assertTrue(formula["is_formula_page"])
        self.assertTrue(fraction["is_formula_page"])
        page_class, _ = ROUTING.classify_page(
            native_text="clean text",
            is_scan_candidate=False,
            is_blank=False,
            is_photograph_only=False,
            has_formula=True,
            is_flattened_form=False,
        )
        decision = ROUTING.route_page(
            ROUTING.compute_quality_features("clean text", "clean text"),
            mode="enabled",
            page_class=page_class,
            has_formula=True,
        )
        self.assertEqual(page_class, "digital_text")
        self.assertFalse(decision["submit"])
        self.assertEqual(decision["selected_text_source"], "native")

    def test_formula_scan_quality_and_complexity_remain_authoritative(self):
        quality = dict(execution_succeeded=True, text="The Government of Canada report is clear today",
                       word_count=8, mean_confidence=95, median_confidence=95,
                       low_confidence_fraction=0, empty_line_rate=0,
                       recognized_text_coverage=0.02, lexicality=0.5,
                       repeated_token_fraction=0, suspicious_output=False)
        for bad, complex_page in ((False, False), (True, False), (False, True)):
            with self.subTest(bad=bad, complexity=complex_page):
                q = {**quality, "suspicious_output": bad}
                features = ROUTING.compute_quality_features(q["text"], tesseract_quality=q,
                    docling_uses_tesseract=True, table_coverage=0.25 if complex_page else 0,
                    picture_coverage=0.4 if complex_page else 0)
                page_class, _ = ROUTING.classify_page(native_text="", is_scan_candidate=True,
                    is_blank=False, is_photograph_only=False, has_formula=True, is_flattened_form=False)
                self.assertEqual(page_class, "printed_scan")
                decision = ROUTING.route_page(features, mode="enabled", page_class=page_class,
                                              is_scan_candidate=True, has_formula=True)
                self.assertEqual(decision["submit"], bad or complex_page)
                self.assertNotIn("formula_page_always_chandra", decision["reasons"])
                if complex_page:
                    self.assertIn("COMPLEX_SCAN", decision["reasons"])
                elif bad:
                    self.assertIn("tesseract_suspicious_output", decision["reasons"])
                else:
                    self.assertEqual(decision["selected_text_source"], "tesseract")

    def test_survey_formula_false_positive_cannot_escalate(self):
        text = "ORG block = 2\nORG_END\nORG_C1B\nORG_Q1"
        for legacy_class in (None, "formula_page"):
            decision = ROUTING.route_page(ROUTING.compute_quality_features(text, text),
                mode="enabled", has_formula=True, page_class=legacy_class)
            self.assertFalse(decision["submit"])
            self.assertEqual(decision["selected_text_source"], "native")

    def test_raster_dominated_native_layer_is_probed(self) -> None:
        page_class, reasons = ROUTING.classify_page(
            native_text="Plausible but unverified hidden text layer",
            is_scan_candidate=False,
            is_blank=False,
            is_photograph_only=False,
            has_formula=False,
            is_flattened_form=False,
            raster_coverage=0.95,
        )
        self.assertEqual(page_class, "degraded_text_layer")
        self.assertIn("raster_dominated_native_text_layer", reasons)

    def test_unknown_language_does_not_default_to_english(self) -> None:
        resolved = COMMON.preferred_language(
            COMMON.detect_english_french_language("123"),
            COMMON.detect_english_french_language("456"),
        )
        self.assertEqual(resolved["language"], "unknown")

    def test_tied_and_weak_document_language_remain_unknown(self) -> None:
        tied = COMMON.detect_english_french_language("the et")
        self.assertEqual(tied["language"], "unknown")
        resolved = COMMON.preferred_language(
            COMMON.detect_english_french_language("123"),
            {
                "language": "en",
                "confidence": 0.0,
                "english_score": 5.0,
                "french_score": 5.0,
                "token_count": 100,
            },
        )
        self.assertEqual(resolved["language"], "unknown")

    def test_confident_language_mismatch_is_not_publishable(self) -> None:
        validation = VISION.response_language_validation(
            "The chart shows the total amount for the year.", "fr"
        )
        short = VISION.response_language_validation("12 %", "fr")
        self.assertTrue(validation["confident_mismatch"])
        self.assertFalse(validation["publishable"])
        self.assertTrue(short["publishable"])

    def test_picture_summary_validation_rejects_refusal_and_repetition(self) -> None:
        with self.assertRaisesRegex(ValueError, "refusal"):
            VISION.validate_photo_description(
                "I cannot analyze this chart because no image was provided."
            )
        with self.assertRaisesRegex(ValueError, "pathological repetition"):
            VISION.validate_photo_description("Repeated line\n" * 8)

    def test_endpoint_chart_retries_language_and_localizes_generic_headers(self) -> None:
        with test_directory() as run:
            output = run / "charts" / "page_001_picture_01"
            task = {
                "task_type": "chart",
                "source_run_folder": str(run),
                "page_number": 1,
                "picture_number": 1,
                "classification": "chart",
                "classification_confidence": 1.0,
                "image": str(run / "assets" / "chart.png"),
                "output_folder": str(output),
                "expected_output_language": "fr",
                "language_detection": {
                    "language": "fr",
                    "confidence": 1.0,
                    "source": "test",
                },
            }
            responses = [
                "label,value\nA,1",
                "The chart shows the total amount for the year.",
                "Le graphique présente le montant total pour l'année.",
            ]

            def request(*args: object) -> tuple[str, dict[str, object]]:
                return responses.pop(0), {
                    "finish_reason": "stop",
                    "prompt_version": "test",
                }

            with mock.patch.object(
                VISION,
                "granite_service_request_record",
                side_effect=request,
            ):
                metadata = VISION.process_granite_endpoint_task(
                    task,
                    run / "picture_tasks.jsonl",
                    "auto",
                    task["language_detection"],
                    "http://localhost/v1/chat/completions",
                    "granite",
                )

            self.assertEqual(metadata["status"], "success")
            self.assertFalse((output / "chart_data.txt").exists())
            self.assertEqual(
                metadata["response_language_retry_outcome"],
                "language_corrected",
            )
            self.assertEqual(metadata["published_language"], "fr")
            self.assertEqual(len(metadata["model_requests"]), 3)
            self.assertEqual(
                (output / "chart_data.csv").read_text(encoding="utf-8").strip(),
                "Libellé,Valeur\nA,1",
            )
            self.assertTrue((output / "raw_summary_attempt_1.txt").is_file())
            self.assertTrue((output / "raw_summary_attempt_2.txt").is_file())

    def test_truncated_service_generation_is_retryable(self) -> None:
        with self.assertRaises(VISION.RetryableVisionOutputError) as raised:
            VISION.validate_service_generation(
                "partial response",
                {"finish_reason": "length"},
            )

        self.assertTrue(raised.exception.retryable)

    def test_readable_truncated_generation_can_be_retained(self) -> None:
        VISION.validate_service_generation(
            "The photograph shows a government building.",
            {"finish_reason": "length"},
            allow_truncated=True,
        )

    def test_chart_summary_survives_malformed_csv(self) -> None:
        with test_directory() as run:
            output = run / "charts" / "page_001_picture_01"
            task = {
                "task_type": "chart",
                "source_run_folder": str(run),
                "page_number": 1,
                "picture_number": 1,
                "classification": "chart",
                "image": str(run / "assets" / "chart.png"),
                "output_folder": str(output),
                "expected_output_language": "en",
                "language_detection": {
                    "language": "en", "confidence": 1.0, "source": "test"
                },
            }
            responses = iter((
                "not valid chart data",
                "The chart visibly compares two categories.",
            ))

            def request(*args: object) -> tuple[str, dict[str, object]]:
                return next(responses), {
                    "finish_reason": "stop",
                    "prompt_version": "test",
                }

            with mock.patch.object(
                VISION,
                "granite_service_request_record",
                side_effect=request,
            ):
                metadata = VISION.process_granite_endpoint_task(
                    task,
                    run / "picture_tasks.jsonl",
                    "auto",
                    task["language_detection"],
                    "http://localhost/v1/chat/completions",
                    "granite",
                )

            self.assertEqual(metadata["status"], "success")
            self.assertFalse((output / "chart_data.txt").exists())
            self.assertEqual(metadata["output_quality"], "partial")
            self.assertEqual(
                metadata["output_warnings"][0]["code"], "chart_csv_rejected"
            )
            self.assertTrue((output / "chart_summary.txt").is_file())
            self.assertTrue((output / "raw_chart_data.txt").is_file())
            self.assertFalse((output / "chart_data.csv").exists())
            self.assertFalse((output / "chart_data.txt").exists())

    def test_endpoint_retries_truncated_generation_with_larger_budget(self) -> None:
        with test_directory() as run:
            output = run / "charts" / "page_001_picture_01"
            task = {
                "task_type": "photograph",
                "source_run_folder": str(run),
                "page_number": 1,
                "picture_number": 1,
                "classification": "photograph",
                "image": str(run / "assets" / "photo.png"),
                "output_folder": str(output),
                "expected_output_language": "en",
                "language_detection": {
                    "language": "en", "confidence": 1.0, "source": "test"
                },
            }
            responses = [
                ("The photograph shows", "length"),
                ("The photograph shows a completed government building.", "stop"),
            ]
            observed_prompts: list[dict[str, object]] = []

            def request(
                endpoint: str,
                model_id: str,
                image: Path,
                prompt: dict[str, object],
            ) -> tuple[str, dict[str, object]]:
                observed_prompts.append(prompt)
                content, finish_reason = responses.pop(0)
                return content, {
                    "finish_reason": finish_reason,
                    "prompt_version": prompt["prompt_version"],
                }

            with mock.patch.object(
                VISION,
                "granite_service_request_record",
                side_effect=request,
            ):
                metadata = VISION.process_granite_endpoint_task(
                    task,
                    run / "picture_tasks.jsonl",
                    "auto",
                    task["language_detection"],
                    "http://localhost/v1/chat/completions",
                    "granite",
                )

            self.assertEqual(metadata["status"], "success")
            self.assertFalse((output / "chart_data.txt").exists())
            self.assertEqual(len(metadata["model_requests"]), 2)
            self.assertGreater(
                int(observed_prompts[1]["max_tokens"]),
                int(observed_prompts[0]["max_tokens"]),
            )
            self.assertTrue(
                str(observed_prompts[1]["prompt_version"]).endswith(
                    "-length-retry"
                )
            )
            self.assertIn(
                "completed government building",
                (output / "picture_summary.txt").read_text(encoding="utf-8"),
            )

    def test_endpoint_map_generates_grounded_picture_summary(self) -> None:
        with test_directory() as run:
            output = run / "charts" / "page_001_map_01"
            task = {
                "task_type": "map",
                "source_run_folder": str(run),
                "page_number": 1,
                "picture_number": 1,
                "classification": "map",
                "classification_confidence": 0.99,
                "image": str(run / "assets" / "map.png"),
                "output_folder": str(output),
                "expected_output_language": "en",
                "language_detection": {
                    "language": "en",
                    "confidence": 1.0,
                    "source": "test",
                },
            }
            response = (
                "The map shows protected areas along the Ottawa River, with "
                "municipal boundaries and a north arrow."
            )

            with mock.patch.object(
                VISION,
                "granite_service_request_record",
                return_value=(response, {
                    "finish_reason": "stop",
                    "prompt_version": "granite-map-1",
                }),
            ):
                metadata = VISION.process_granite_endpoint_task(
                    task,
                    run / "picture_tasks.jsonl",
                    "auto",
                    task["language_detection"],
                    "http://localhost/v1/chat/completions",
                    "granite",
                )

            self.assertEqual(metadata["status"], "success")
            self.assertFalse((output / "chart_data.txt").exists())
            self.assertEqual(metadata["task_type"], "map")
            self.assertEqual(metadata["prompt_versions"], ["granite-map-1"])
            self.assertEqual(
                (output / "picture_summary.txt").read_text(encoding="utf-8").strip(),
                response,
            )

    def test_map_task_requires_current_picture_schema(self) -> None:
        with test_directory() as run:
            (run / "assets").mkdir()
            (run / "charts").mkdir()
            image = run / "assets" / "map.png"
            image.write_bytes(b"png")
            task = {
                "schema_version": COMMON.PICTURE_TASK_SCHEMA_VERSION,
                "task_type": "map",
                "source_run_folder": str(run),
                "page_number": 1,
                "picture_number": 1,
                "classification": "map",
                "image": str(image),
                "output_folder": str(run / "charts" / "map"),
                "expected_output_language": "en",
                "language_detection": {"language": "en"},
            }

            validated = VISION.validate_granite_task(task, {run})
            self.assertEqual(validated["task_type"], "map")
            task["schema_version"] = "picture-task-2.0"
            with self.assertRaisesRegex(ValueError, "Unsupported Granite picture task schema"):
                VISION.validate_granite_task(task, {run})

    def test_map_result_requires_current_schema_and_prompt(self) -> None:
        legacy_chart = {
            "schema_version": "picture-result-2.0",
            "task_type": "chart",
        }
        legacy_map = {
            "schema_version": "picture-result-2.0",
            "task_type": "map",
            "prompt_versions": ["granite-map-1"],
        }
        current_map = {
            "schema_version": COMMON.PICTURE_RESULT_SCHEMA_VERSION,
            "task_type": "map",
            "prompt_versions": ["granite-map-1"],
        }

        self.assertFalse(
            VISION.granite_result_is_compatible(legacy_chart, "chart")
        )
        self.assertFalse(
            VISION.granite_result_is_compatible(legacy_map, "map")
        )
        self.assertTrue(
            VISION.granite_result_is_compatible(current_map, "map")
        )
        current_map["prompt_versions"] = ["granite-photograph-2"]
        self.assertFalse(
            VISION.granite_result_is_compatible(current_map, "map")
        )
        current_map.pop("task_type")
        self.assertFalse(
            VISION.granite_result_is_compatible(current_map, "map")
        )
        current_chart = {
            "schema_version": COMMON.PICTURE_RESULT_SCHEMA_VERSION,
            "task_type": "chart",
            "prompt_versions": ["granite-photograph-2"],
        }
        current_photograph = {
            "schema_version": COMMON.PICTURE_RESULT_SCHEMA_VERSION,
            "task_type": "photograph",
            "prompt_versions": ["granite-map-1"],
        }
        self.assertFalse(
            VISION.granite_result_is_compatible(current_chart, "chart")
        )
        self.assertFalse(
            VISION.granite_result_is_compatible(
                current_photograph, "photograph"
            )
        )

    def test_endpoint_chart_accepts_persistent_language_mismatch(self) -> None:
        with test_directory() as run:
            output = run / "charts" / "page_001_picture_01"
            task = {
                "task_type": "chart",
                "source_run_folder": str(run),
                "page_number": 1,
                "picture_number": 1,
                "classification": "chart",
                "image": str(run / "assets" / "chart.png"),
                "output_folder": str(output),
                "expected_output_language": "fr",
                "language_detection": {
                    "language": "fr",
                    "confidence": 1.0,
                    "source": "test",
                },
            }
            responses = [
                "label,value\nA,1",
                "The chart shows the total amount for the year.",
                "The chart still describes the total amount in English.",
            ]

            with mock.patch.object(
                VISION,
                "granite_service_request_record",
                side_effect=lambda *args: (
                    responses.pop(0),
                    {"finish_reason": "stop", "prompt_version": "test"},
                ),
            ):
                metadata = VISION.process_granite_endpoint_task(
                    task,
                    run / "picture_tasks.jsonl",
                    "auto",
                    task["language_detection"],
                    "http://localhost/v1/chat/completions",
                    "granite",
                )

            self.assertEqual(metadata["status"], "success")
            self.assertFalse((output / "chart_data.txt").exists())
            self.assertEqual(
                metadata["response_language_retry_outcome"],
                "language_mismatch_accepted",
            )
            self.assertEqual(metadata["published_language"], "en")
            self.assertTrue((output / "chart_summary.txt").is_file())
            self.assertTrue((output / "raw_summary_attempt_1.txt").is_file())
            self.assertTrue((output / "raw_summary_attempt_2.txt").is_file())

    def test_endpoint_retry_failure_preserves_first_summary_and_telemetry(self) -> None:
        with test_directory() as run:
            output = run / "charts" / "page_001_picture_01"
            task = {
                "task_type": "chart",
                "source_run_folder": str(run),
                "page_number": 1,
                "picture_number": 1,
                "classification": "chart",
                "image": str(run / "assets" / "chart.png"),
                "output_folder": str(output),
                "expected_output_language": "fr",
                "language_detection": {
                    "language": "fr", "confidence": 1.0, "source": "test"
                },
            }
            responses: list[object] = [
                "label,value\nA,1",
                "The chart shows the total amount for the year.",
                OSError("retry service unavailable"),
            ]

            def request(*args: object) -> tuple[str, dict[str, object]]:
                response = responses.pop(0)
                if isinstance(response, BaseException):
                    raise response
                return str(response), {
                    "finish_reason": "stop", "prompt_version": "test"
                }

            with mock.patch.object(
                VISION, "granite_service_request_record", side_effect=request
            ), self.assertRaises(OSError) as raised:
                VISION.process_granite_endpoint_task(
                    task,
                    run / "picture_tasks.jsonl",
                    "auto",
                    task["language_detection"],
                    "http://localhost/v1/chat/completions",
                    "granite",
                )

            self.assertTrue((output / "raw_summary_attempt_1.txt").is_file())
            self.assertEqual(len(raised.exception.model_requests), 3)
            self.assertEqual(len(raised.exception.raw_summary_attempts), 1)
            self.assertEqual(
                len(raised.exception.task_telemetry["model_requests"]), 3
            )
            self.assertIn(
                "validation_seconds", raised.exception.task_telemetry
            )

    def test_endpoint_retry_validation_failure_preserves_both_raw_photos(self) -> None:
        with test_directory() as run:
            output = run / "charts" / "page_001_picture_01"
            task = {
                "task_type": "photograph",
                "source_run_folder": str(run),
                "page_number": 1,
                "picture_number": 1,
                "classification": "photograph",
                "image": str(run / "assets" / "photo.png"),
                "output_folder": str(output),
                "expected_output_language": "fr",
                "language_detection": {
                    "language": "fr", "confidence": 1.0, "source": "test"
                },
            }
            responses = [
                "The photograph shows a government building in winter.",
                "Another English description of the same government building.",
            ]

            with mock.patch.object(
                VISION,
                "granite_service_request_record",
                side_effect=lambda *args: (
                    responses.pop(0),
                    {"finish_reason": "stop", "prompt_version": "test"},
                ),
            ), mock.patch.object(
                VISION,
                "validate_photo_description",
                side_effect=[None, ValueError("invalid retry description")],
            ), self.assertRaises(ValueError) as raised:
                VISION.process_granite_endpoint_task(
                    task,
                    run / "picture_tasks.jsonl",
                    "auto",
                    task["language_detection"],
                    "http://localhost/v1/chat/completions",
                    "granite",
                )

            self.assertEqual(len(raised.exception.model_requests), 2)
            self.assertEqual(len(raised.exception.raw_summary_attempts), 2)
            self.assertEqual(
                len(raised.exception.task_telemetry["model_requests"]), 2
            )
            self.assertTrue((output / "raw_summary_attempt_1.txt").is_file())
            self.assertTrue((output / "raw_summary_attempt_2.txt").is_file())

    def test_final_language_evidence_updates_all_model_tasks(self) -> None:
        french = {"language": "fr", "confidence": 0.9, "source": "page"}
        unknown = {"language": "unknown", "confidence": 0.0, "source": "document"}
        chandra_tasks = [{"page_number": 1, "expected_language": "unknown"}]
        picture_tasks = [{
            "page_number": 1,
            "expected_output_language": "unknown",
            "language_detection": unknown,
        }]

        PIPELINE.apply_final_task_languages(
            chandra_tasks, picture_tasks, {1: french}, unknown
        )

        self.assertEqual(chandra_tasks[0]["expected_language"], "fr")
        self.assertEqual(picture_tasks[0]["expected_output_language"], "fr")
        self.assertEqual(picture_tasks[0]["language_detection"], french)







if __name__ == "__main__":
    unittest.main()
