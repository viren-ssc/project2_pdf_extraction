"""Tests for selective, explainable Chandra OCR routing."""

from __future__ import annotations

import json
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

import ocr_routing as ROUTING  # noqa: E402
import pipeline as PIPELINE  # noqa: E402


@contextmanager
def test_directory():
    """Provide a run-local directory for path-containment tests."""

    root = SCRIPT_FOLDER / f".ocr-routing-test-{uuid.uuid4().hex}"
    root.mkdir()
    try:
        yield root.resolve()
    finally:
        shutil.rmtree(root, ignore_errors=True)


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

    def test_active_defaults_enable_production_routing(self) -> None:
        policy = ROUTING.load_routing_policy()
        self.assertEqual(policy["deployment_status"], "production")
        self.assertEqual(
            policy["policy_version"],
            "ocr-routing-policy-2.0-conservative-enabled",
        )

        parser = PIPELINE.build_parser()
        args = parser.parse_args([
            "extract",
            "--pdf", "source.pdf",
            "--output-folder", "output",
            "--trusted-output-root", ".",
            "--inspection-json", "inspection.json",
        ])
        self.assertEqual(args.chandra_routing_mode, "enabled")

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
        csv_prompt, summary_prompt = PIPELINE.chart_prompts("en")
        photograph = PIPELINE.photograph_prompt("fr")
        map_summary = PIPELINE.map_prompt("en")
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

    def test_formula_precedence_and_common_symbol_guard(self) -> None:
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
        self.assertEqual(page_class, "formula_page")
        self.assertTrue(decision["submit"])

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
        resolved = PIPELINE.preferred_language(
            PIPELINE.detect_english_french_language("123"),
            PIPELINE.detect_english_french_language("456"),
        )
        self.assertEqual(resolved["language"], "unknown")

    def test_tied_and_weak_document_language_remain_unknown(self) -> None:
        tied = PIPELINE.detect_english_french_language("the et")
        self.assertEqual(tied["language"], "unknown")
        resolved = PIPELINE.preferred_language(
            PIPELINE.detect_english_french_language("123"),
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
        validation = PIPELINE.response_language_validation(
            "The chart shows the total amount for the year.", "fr"
        )
        short = PIPELINE.response_language_validation("12 %", "fr")
        self.assertTrue(validation["confident_mismatch"])
        self.assertFalse(validation["publishable"])
        self.assertTrue(short["publishable"])

    def test_picture_summary_validation_rejects_refusal_and_repetition(self) -> None:
        with self.assertRaisesRegex(ValueError, "refusal"):
            PIPELINE.validate_photo_description(
                "I cannot analyze this chart because no image was provided."
            )
        with self.assertRaisesRegex(ValueError, "pathological repetition"):
            PIPELINE.validate_photo_description("Repeated line\n" * 8)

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
                PIPELINE,
                "granite_service_request_record",
                side_effect=request,
            ):
                metadata = PIPELINE.process_granite_endpoint_task(
                    task,
                    run / "picture_tasks.jsonl",
                    "auto",
                    task["language_detection"],
                    "http://localhost/v1/chat/completions",
                    "granite",
                )

            self.assertEqual(metadata["status"], "success")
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
        with self.assertRaises(PIPELINE.RetryableVisionOutputError) as raised:
            PIPELINE.validate_service_generation(
                "partial response",
                {"finish_reason": "length"},
            )

        self.assertTrue(raised.exception.retryable)

    def test_readable_truncated_generation_can_be_retained(self) -> None:
        PIPELINE.validate_service_generation(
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
                PIPELINE,
                "granite_service_request_record",
                side_effect=request,
            ):
                metadata = PIPELINE.process_granite_endpoint_task(
                    task,
                    run / "picture_tasks.jsonl",
                    "auto",
                    task["language_detection"],
                    "http://localhost/v1/chat/completions",
                    "granite",
                )

            self.assertEqual(metadata["status"], "success")
            self.assertEqual(metadata["output_quality"], "partial")
            self.assertEqual(
                metadata["output_warnings"][0]["code"], "chart_csv_rejected"
            )
            self.assertTrue((output / "chart_summary.txt").is_file())
            self.assertTrue((output / "raw_chart_data.txt").is_file())
            self.assertFalse((output / "chart_data.csv").exists())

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
                PIPELINE,
                "granite_service_request_record",
                side_effect=request,
            ):
                metadata = PIPELINE.process_granite_endpoint_task(
                    task,
                    run / "picture_tasks.jsonl",
                    "auto",
                    task["language_detection"],
                    "http://localhost/v1/chat/completions",
                    "granite",
                )

            self.assertEqual(metadata["status"], "success")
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
                PIPELINE,
                "granite_service_request_record",
                return_value=(response, {
                    "finish_reason": "stop",
                    "prompt_version": "granite-map-1",
                }),
            ):
                metadata = PIPELINE.process_granite_endpoint_task(
                    task,
                    run / "picture_tasks.jsonl",
                    "auto",
                    task["language_detection"],
                    "http://localhost/v1/chat/completions",
                    "granite",
                )

            self.assertEqual(metadata["status"], "success")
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
                "schema_version": PIPELINE.PICTURE_TASK_SCHEMA_VERSION,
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

            validated = PIPELINE.validate_granite_task(task, {run})
            self.assertEqual(validated["task_type"], "map")
            task["schema_version"] = PIPELINE.LEGACY_PICTURE_TASK_SCHEMA_VERSION
            with self.assertRaisesRegex(ValueError, "picture-task-2.1"):
                PIPELINE.validate_granite_task(task, {run})

    def test_local_map_processing_records_actual_prompt(self) -> None:
        with test_directory() as run:
            (run / "assets").mkdir()
            (run / "charts").mkdir()
            image_path = run / "assets" / "map.png"
            image_path.write_bytes(b"png")
            task = {
                "task_type": "map",
                "source_run_folder": str(run),
                "page_number": 1,
                "picture_number": 1,
                "classification": "map",
                "image": str(image_path),
                "output_folder": str(run / "charts" / "map"),
                "expected_output_language": "en",
                "language_detection": {"language": "en"},
            }
            source_image = mock.MagicMock()
            source_image.format = "PNG"
            source_image.size = (100, 100)
            source_image.convert.return_value = object()
            image_context = mock.MagicMock()
            image_context.__enter__.return_value = source_image
            image_module = mock.Mock()
            image_module.open.return_value = image_context
            torch_module = mock.Mock()
            torch_module.cuda.get_device_name.return_value = "test-gpu"

            with mock.patch.object(
                PIPELINE,
                "run_granite_task",
                return_value="The map shows Ottawa beside the Ottawa River.",
            ):
                metadata = PIPELINE.process_granite_picture_task(
                    task,
                    run / "picture_tasks.jsonl",
                    "auto",
                    task["language_detection"],
                    object(),
                    object(),
                    torch_module,
                    image_module,
                    "granite",
                    "/models/granite",
                    0.0,
                )

            self.assertEqual(
                metadata["prompts"]["map"]["prompt_version"],
                "granite-map-1",
            )
            self.assertEqual(metadata["prompt_versions"], ["granite-map-1"])
            self.assertNotIn("photograph", metadata["prompts"])

    def test_map_result_requires_current_schema_and_prompt(self) -> None:
        legacy_chart = {
            "schema_version": PIPELINE.LEGACY_PICTURE_RESULT_SCHEMA_VERSION,
            "task_type": "chart",
        }
        legacy_map = {
            "schema_version": PIPELINE.LEGACY_PICTURE_RESULT_SCHEMA_VERSION,
            "task_type": "map",
            "prompt_versions": ["granite-map-1"],
        }
        current_map = {
            "schema_version": PIPELINE.PICTURE_RESULT_SCHEMA_VERSION,
            "task_type": "map",
            "prompt_versions": ["granite-map-1"],
        }

        self.assertTrue(
            PIPELINE.granite_result_is_compatible(legacy_chart, "chart")
        )
        self.assertFalse(
            PIPELINE.granite_result_is_compatible(legacy_map, "map")
        )
        self.assertTrue(
            PIPELINE.granite_result_is_compatible(current_map, "map")
        )
        current_map["prompt_versions"] = ["granite-photograph-2"]
        self.assertFalse(
            PIPELINE.granite_result_is_compatible(current_map, "map")
        )
        current_map.pop("task_type")
        self.assertFalse(
            PIPELINE.granite_result_is_compatible(current_map, "map")
        )
        current_chart = {
            "schema_version": PIPELINE.PICTURE_RESULT_SCHEMA_VERSION,
            "task_type": "chart",
            "prompt_versions": ["granite-photograph-2"],
        }
        current_photograph = {
            "schema_version": PIPELINE.PICTURE_RESULT_SCHEMA_VERSION,
            "task_type": "photograph",
            "prompt_versions": ["granite-map-1"],
        }
        self.assertFalse(
            PIPELINE.granite_result_is_compatible(current_chart, "chart")
        )
        self.assertFalse(
            PIPELINE.granite_result_is_compatible(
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
                PIPELINE,
                "granite_service_request_record",
                side_effect=lambda *args: (
                    responses.pop(0),
                    {"finish_reason": "stop", "prompt_version": "test"},
                ),
            ):
                metadata = PIPELINE.process_granite_endpoint_task(
                    task,
                    run / "picture_tasks.jsonl",
                    "auto",
                    task["language_detection"],
                    "http://localhost/v1/chat/completions",
                    "granite",
                )

            self.assertEqual(metadata["status"], "success")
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
                PIPELINE, "granite_service_request_record", side_effect=request
            ), self.assertRaises(OSError) as raised:
                PIPELINE.process_granite_endpoint_task(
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
                PIPELINE,
                "granite_service_request_record",
                side_effect=lambda *args: (
                    responses.pop(0),
                    {"finish_reason": "stop", "prompt_version": "test"},
                ),
            ), mock.patch.object(
                PIPELINE,
                "validate_photo_description",
                side_effect=[None, ValueError("invalid retry description")],
            ), self.assertRaises(ValueError) as raised:
                PIPELINE.process_granite_endpoint_task(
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

    def test_evaluation_normalization_preserves_latex(self) -> None:
        latex = r"\[ \frac{énergie_1}{\alpha + 2} \]"
        normalized = PIPELINE.normalize_evaluation_markdown(
            "Heading   text\n\n\n" + latex
        )
        self.assertIn(latex, normalized)

    def test_training_cleanup_does_not_change_math_content(self) -> None:
        latex = "\\[ a  +  b\n\n\n= c \\]"
        cleaned, _ = PIPELINE.build_training_markdown(
            "Text   here\n\n\n" + latex
        )
        self.assertIn(latex, cleaned)

    def test_block_reconciliation_retains_picture_anchor_and_chandra_text(self) -> None:
        page = {
            "page_number": 1,
            "routing_provenance": {"page_width": 100, "page_height": 100},
            "tables": [],
            "pictures": [{
                "granite_task_type": "chart",
                "page_picture_number": 1,
                "anchor_id": "page_001_picture_01",
                "anchor_status": "exact",
                "bounding_box": {"left": 10, "top": 20, "right": 90, "bottom": 60},
                "image_file": "chart.png",
            }],
        }
        result = {
            "parsed_markdown": "Introductory text.\n\nChandra prose remains.",
            "layout_blocks": [
                {
                    "block_number": 1,
                    "label": "Text",
                    "bounding_box": [0.1, 0.0, 0.9, 0.15],
                    "text": "Introductory text.",
                },
                {
                    "block_number": 2,
                    "label": "Picture",
                    "bounding_box": [0.1, 0.2, 0.9, 0.6],
                    "text": "",
                },
                {
                    "block_number": 3,
                    "label": "Text",
                    "bounding_box": [0.1, 0.7, 0.9, 0.9],
                    "text": "Chandra prose remains.",
                },
            ],
        }
        markdown, metadata = PIPELINE.reconcile_chandra_page_blocks(
            page, result
        )
        self.assertIn("Chandra prose remains.", markdown)
        self.assertIn("<!-- picture-anchor:page_001_picture_01 -->", markdown)
        self.assertEqual(metadata["status"], "merged")
        self.assertEqual(metadata["matched_chandra_block_count"], 1)

    def test_block_reconciliation_converts_docling_bottomleft_box(self) -> None:
        page = {
            "page_number": 1,
            "routing_provenance": {"page_width": 100, "page_height": 100},
            "tables": [],
            "pictures": [{
                "page_picture_number": 1,
                "anchor_id": "page_001_picture_01",
                "anchor_status": "exact",
                "bounding_box": {
                    "left": 10,
                    "top": 80,
                    "right": 90,
                    "bottom": 40,
                    "coord_origin": "BOTTOMLEFT",
                },
                "image_file": "chart.png",
            }],
        }
        result = {
            "parsed_markdown": "Top text.\n\nBottom text.",
            "layout_blocks": [
                {
                    "block_number": 1,
                    "label": "Text",
                    "bounding_box": [0.1, 0.0, 0.9, 0.1],
                    "text": "Top text.",
                },
                {
                    "block_number": 2,
                    "label": "Picture",
                    "bounding_box": [0.1, 0.2, 0.9, 0.6],
                    "text": "",
                },
                {
                    "block_number": 3,
                    "label": "Text",
                    "bounding_box": [0.1, 0.7, 0.9, 0.9],
                    "text": "Bottom text.",
                },
            ],
        }

        markdown, metadata = PIPELINE.reconcile_chandra_page_blocks(page, result)

        self.assertEqual(metadata["status"], "merged")
        self.assertEqual(metadata["matched_chandra_block_count"], 1)
        self.assertLess(
            markdown.index("<!-- picture-anchor:page_001_picture_01 -->"),
            markdown.index("Bottom text."),
        )

    def test_block_reconciliation_marks_zero_overlap_partial(self) -> None:
        page = {
            "routing_provenance": {"page_width": 100, "page_height": 100},
            "tables": [],
            "pictures": [{
                "bounding_box": {"left": 0, "top": 0, "right": 20, "bottom": 20},
                "image_file": "chart.png",
            }],
        }
        result = {
            "parsed_markdown": "Chandra prose.",
            "layout_blocks": [{
                "block_number": 1,
                "label": "Picture",
                "bounding_box": [0.8, 0.8, 1.0, 1.0],
            }],
        }

        _, metadata = PIPELINE.reconcile_chandra_page_blocks(page, result)

        self.assertEqual(metadata["status"], "merge_partial")
        self.assertIn("authoritative_block_unmatched", metadata["partial_reasons"])

    def test_block_reconciliation_does_not_reuse_chandra_block(self) -> None:
        page = {
            "routing_provenance": {"page_width": 100, "page_height": 100},
            "tables": [],
            "pictures": [
                {
                    "bounding_box": {"left": 10, "top": 20, "right": 90, "bottom": 60},
                    "image_file": "first.png",
                },
                {
                    "bounding_box": {"left": 10, "top": 20, "right": 90, "bottom": 60},
                    "image_file": "second.png",
                },
            ],
        }
        result = {
            "parsed_markdown": "Chandra prose.",
            "layout_blocks": [{
                "block_number": 1,
                "label": "Picture",
                "bounding_box": [0.1, 0.2, 0.9, 0.6],
            }],
        }

        _, metadata = PIPELINE.reconcile_chandra_page_blocks(page, result)

        self.assertEqual(metadata["status"], "merge_partial")
        self.assertEqual(metadata["matched_chandra_block_count"], 1)
        self.assertIn("authoritative_block_unmatched", metadata["partial_reasons"])

    def test_block_reconciliation_embeds_csv_table_once(self) -> None:
        csv_html = "<table><tr><td>Authoritative CSV</td></tr></table>"
        page = {
            "routing_provenance": {"page_width": 100, "page_height": 100},
            "tables": [{
                "csv_file": "table.csv",
                "bounding_box": {
                    "left": 10,
                    "top": 20,
                    "right": 90,
                    "bottom": 60,
                },
            }],
            "pictures": [],
        }
        result = {
            "parsed_markdown": (
                "Chandra prose.\n\n"
                "| Model | Table |\n"
                "| --- | --- |\n"
                "| Wrong | value |"
            ),
            "layout_blocks": [{
                "block_number": 2,
                "label": "Table",
                "bounding_box": [0.1, 0.2, 0.9, 0.6],
            }],
        }

        with mock.patch.object(
            PIPELINE,
            "csv_to_embedded_html_table",
            return_value=csv_html,
        ):
            markdown, merge_metadata = PIPELINE.reconcile_chandra_page_blocks(
                page, result
            )
            with mock.patch.object(PIPELINE, "write_text_secure"):
                rendered, table_metadata = (
                    PIPELINE.replace_markdown_tables_with_html(
                        markdown,
                        [Path("table.csv")],
                        "en",
                    )
                )

        self.assertIn("Chandra prose.", rendered)
        self.assertNotIn("Wrong", rendered)
        self.assertEqual(rendered.count(csv_html), 1)
        self.assertEqual(merge_metadata["status"], "merged")
        self.assertEqual(table_metadata["html_tables_already_embedded"], 1)
        self.assertEqual(table_metadata["html_tables_appended_as_fallback"], 0)

    def test_page_replacement_preserves_unaffected_structure(self) -> None:
        original = (
            "<!-- page-boundary:start:1 -->\n"
            "# Heading\n| A | B |\n<!-- image -->\nName: ____\n"
            "<!-- page-boundary:end:1 -->\n"
            "<!-- page-boundary:start:2 -->\nOld OCR\n"
            "<!-- page-boundary:end:2 -->\n"
        )
        rendered, replaced = PIPELINE.replace_page_boundary_markdown(
            original, 2, "Corrected handwriting"
        )
        self.assertTrue(replaced)
        self.assertIn("# Heading", rendered)
        self.assertIn("| A | B |", rendered)
        self.assertIn("<!-- image -->", rendered)
        self.assertIn("Name: ____", rendered)
        self.assertNotIn("Old OCR", rendered)

    def test_page_replacement_preserves_backslash_content_literal(self) -> None:
        original = (
            "<!-- page-boundary:start:1 -->\n"
            "Old OCR\n"
            "<!-- page-boundary:end:1 -->\n"
        )
        replacement = "Formula: \\p{Latin} and notes"
        rendered, replaced = PIPELINE.replace_page_boundary_markdown(
            original, 1, replacement
        )
        self.assertTrue(replaced)
        self.assertIn("Formula: \\p{Latin} and notes", rendered)
        self.assertNotIn("Old OCR", rendered)

    def test_selected_page_with_authoritative_structure_is_guarded(self) -> None:
        reasons = PIPELINE.page_requires_docling_preservation({
            "tables": [{"csv_file": "table.csv"}],
            "pictures": [{"granite_task_type": "chart"}],
            "widgets": [{"field_name": "Name"}],
            "form_candidate": True,
        })
        self.assertEqual(
            reasons,
            [
                "docling_tables",
                "granite_picture_placeholders",
                "authoritative_pdf_widgets",
                "docling_form_structure",
            ],
        )

    def test_enabled_submission_waits_for_chandra_job(self) -> None:
        repository_root = SCRIPT_FOLDER.parents[3]
        submit_script = (
            repository_root / "slurm" / "final" / "submit_final_pipeline.sh"
        ).read_text(encoding="utf-8")
        cpu_script = (
            repository_root / "slurm" / "final" / "run_final_cpu.sh"
        ).read_text(encoding="utf-8")
        self.assertIn('GPU_TARGET="${GPU_TARGET:-a100}"', submit_script)
        self.assertIn(
            'CHANDRA_ROUTING_MODE="${CHANDRA_ROUTING_MODE:-enabled}"',
            submit_script,
        )
        self.assertIn(
            '--chandra-routing-mode "${CHANDRA_ROUTING_MODE:-enabled}"',
            cpu_script,
        )
        self.assertIn("CHANDRA_MODEL_ENDPOINT", submit_script)
        self.assertIn('FINAL_DEPENDENCY="afterok:$GPU_JOB:$CHANDRA_JOB"', submit_script)
        self.assertIn("run_model_queue_worker.sh", submit_script)

    def test_single_pdf_submitter_uses_valid_cpu_and_gpu_accounts(self) -> None:
        repository_root = SCRIPT_FOLDER.parents[3]
        submit_script = (
            repository_root / "slurm" / "final" / "submit_final_pipeline.sh"
        ).read_text(encoding="utf-8")
        self.assertIn('CPU_PARTITION="standard"', submit_script)
        self.assertIn('CPU_ACCOUNT="ssc_dsai"', submit_script)
        self.assertEqual(submit_script.count('--partition="$CPU_PARTITION"'), 3)
        self.assertEqual(submit_script.count('--account="$CPU_ACCOUNT"'), 3)
        self.assertEqual(submit_script.count('--partition="$GPU_PARTITION"'), 1)
        self.assertEqual(submit_script.count('--account="$GPU_ACCOUNT"'), 1)

    def test_model_workers_bypass_http_proxies(self) -> None:
        repository_root = SCRIPT_FOLDER.parents[3]
        worker_script = (
            repository_root / "slurm" / "final" / "run_model_queue_worker.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("MODEL_HOST", worker_script)
        self.assertIn("unset HTTP_PROXY HTTPS_PROXY ALL_PROXY", worker_script)

    def test_cpu_resource_overrides_are_scoped_to_cpu_arrays(self) -> None:
        repository_root = SCRIPT_FOLDER.parents[3]
        submit_script = (
            repository_root
            / "slurm"
            / "scale-experiment"
            / "submit_multicluster_experiment.sh"
        ).read_text(encoding="utf-8")
        self.assertIn('CPU_CPUS_PER_TASK="${CPU_CPUS_PER_TASK:-1}"', submit_script)
        self.assertIn('CPU_MEMORY="${CPU_MEMORY:-7G}"', submit_script)
        self.assertIn('CPU_WALLTIME="${CPU_WALLTIME:-01:00:00}"', submit_script)
        self.assertIn('--time="$CPU_WALLTIME"', submit_script)
        self.assertIn(
            "CPU_MEMORY must equal the first CPU_MEMORY_TIERS value",
            submit_script,
        )
        self.assertIn(
            "Every CPU_MEMORY_TIERS value must use whole gigabytes",
            submit_script,
        )
        self.assertNotIn("[KMGT]$", submit_script)
        self.assertEqual(submit_script.count('--cpus-per-task="$CPU_CPUS_PER_TASK"'), 1)
        self.assertEqual(submit_script.count('--mem="$CPU_MEMORY"'), 1)

    def test_scale_storage_defaults_group_document_outputs(self) -> None:
        """Scale runs use GPFS defaults and one output folder per experiment."""

        repository_root = SCRIPT_FOLDER.parents[3]
        submit_script = (
            repository_root
            / "slurm"
            / "scale-experiment"
            / "submit_multicluster_experiment.sh"
        ).read_text(encoding="utf-8")
        cpu_script = (
            repository_root / "slurm" / "final" / "run_final_cpu.sh"
        ).read_text(encoding="utf-8")
        gpu_script = (
            repository_root / "slurm" / "final" / "run_final_gpu.sh"
        ).read_text(encoding="utf-8")
        finalize_script = (
            repository_root / "slurm" / "final" / "run_final_finalize.sh"
        ).read_text(encoding="utf-8")
        single_submitter = (
            repository_root / "slurm" / "final" / "submit_final_pipeline.sh"
        ).read_text(encoding="utf-8")
        legacy_submitter = (
            repository_root
            / "slurm"
            / "scale-experiment"
            / "submit_scale_experiment.sh"
        ).read_text(encoding="utf-8")
        pilot_submitters = [
            (repository_root / "slurm" / "warc-pilot" / filename).read_text(
                encoding="utf-8"
            )
            for filename in (
                "submit_warc_pilot_arrays.sh",
                "submit_warc_pilot_arrays_validated.sh",
            )
        ]

        self.assertIn(
            "project2-warc-pdfs-20k/pdfs", submit_script
        )
        self.assertIn(
            "project2-final-outputs", submit_script
        )
        self.assertIn(
            'RUN_OUTPUT_ROOT="$(realpath -m -- "$PROJECT2_OUTPUT_ROOT/$RUN_GROUP")"',
            submit_script,
        )
        self.assertIn('run_folder="$RUN_OUTPUT_ROOT/$run_name"', submit_script)
        for stage_script in (cpu_script, gpu_script, finalize_script):
            self.assertIn("PROJECT2_OUTPUT_ROOT", stage_script)
            self.assertIn('${RUN_GROUP:+$RUN_GROUP/}$RUN_NAME', stage_script)
        self.assertIn("PROJECT2_STORAGE_ROOT", single_submitter)
        self.assertGreaterEqual(single_submitter.count("RUN_GROUP="), 3)
        self.assertIn(
            "RUN_GROUP must contain only letters, numbers, underscores, and hyphens.",
            legacy_submitter,
        )
        self.assertIn(
            "RUN_GROUP must resolve to a direct child of PROJECT2_OUTPUT_ROOT.",
            legacy_submitter,
        )
        self.assertIn(
            "Experiment state and document outputs must use disjoint directory trees.",
            legacy_submitter,
        )
        self.assertIn(
            '"$RUN_OUTPUT_ROOT" == "$EXPERIMENT_ROOT/"*', legacy_submitter
        )
        self.assertIn(
            '"$EXPERIMENT_ROOT" == "$RUN_OUTPUT_ROOT/"*', legacy_submitter
        )
        self.assertIn(
            "Experiment state and document outputs must use disjoint directory trees.",
            submit_script,
        )
        self.assertIn('rmdir -- "$EXPERIMENT_ROOT"', legacy_submitter)
        for pilot_submitter in pilot_submitters:
            self.assertIn("PROJECT2_STORAGE_ROOT", pilot_submitter)
            self.assertIn("PROJECT2_OUTPUT_ROOT", pilot_submitter)
            self.assertIn("RUN_GROUP=", pilot_submitter)
        self.assertIn("resource_configuration.json", submit_script)
        self.assertIn(
            'chmod 0400 "$EXPERIMENT_ROOT/resource_configuration.json"',
            submit_script,
        )


if __name__ == "__main__":
    unittest.main()
