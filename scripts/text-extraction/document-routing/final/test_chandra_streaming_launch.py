"""Static checks for the independently scheduled Chandra service pool."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[4]
FINAL = Path(__file__).parent
sys.path.insert(0, str(FINAL))


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SESSION = load("service_session", FINAL / "service_session.py")
PIPELINE = load("pipeline", FINAL / "pipeline.py")
CHANDRA = load("chandra_worker", FINAL / "chandra_worker.py")


class ChandraStreamingLaunchTests(unittest.TestCase):
    def test_two_scalar_services_and_no_parent_gpu_allocation(self) -> None:
        controller = (ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh").read_text()
        service = (ROOT / "slurm/scale-experiment/run_chandra_service.sh").read_text()
        self.assertIn("for slot in 0 1", controller)
        self.assertNotIn("--array", service)
        self.assertIn("#SBATCH --partition=gpu_a100", service)
        self.assertIn("#SBATCH --gres=gpu:1", service)
        self.assertIn("generic-job:ubuntu24.04", service)
        self.assertIn("#SBATCH --cpus-per-task=8", service)
        self.assertIn("#SBATCH --mem=64G", service)
        self.assertEqual(SESSION.SLOTS, (0, 1))
        for port in (8000, 8001):
            self.assertIn(port, SESSION.PORTS)

    def test_preflight_and_scale_use_separate_pdf_roots(self) -> None:
        submitter = (ROOT / "slurm/scale-experiment/submit_chandra_streaming_pipeline.sh").read_text()
        controller = (ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh").read_text()
        self.assertIn("PREFLIGHT_PDF_ROOT", submitter)
        self.assertIn("SCALE_PDF_ROOT", submitter)
        self.assertIn("PREFLIGHT_PDF_ROOT=$PREFLIGHT_PDF_ROOT", submitter)
        self.assertIn("SCALE_PDF_ROOT=$SCALE_PDF_ROOT", submitter)
        self.assertIn('[[ -d "$pdf_root" && -r "$pdf_root" ]]', submitter)
        self.assertIn('PDF_ROOT="$pdf_root"', controller)
        self.assertIn('"$PREFLIGHT_PDF_ROOT" 25 1', controller)
        self.assertIn('"$SCALE_PDF_ROOT" 1000 2', controller)

    def test_picture_contracts_and_ocr_budget(self) -> None:
        csv_prompt, summary_prompt = PIPELINE.chandra_picture_prompts("chart", "fr")
        photo_prompt = PIPELINE.chandra_picture_prompts("photograph", "en")[0]
        self.assertEqual(csv_prompt["max_tokens"], 4096)
        self.assertEqual(summary_prompt["max_tokens"], 300)
        self.assertEqual(photo_prompt["max_tokens"], 300)
        self.assertNotEqual(csv_prompt["max_tokens"], 300)
        PIPELINE.validate_chart_csv("label,value\nA,1\nB,\n")
        PIPELINE.validate_chart_csv(",2025,2026\nSeries A,1,2\n")
        with self.assertRaises(ValueError):
            PIPELINE.validate_chart_csv("label,value\nA,1,extra\n")
        with self.assertRaises(ValueError):
            PIPELINE.validate_chart_csv("Unable to extract chart data")
        with self.assertRaises(ValueError):
            PIPELINE.validate_chart_csv('label,value\n"unterminated,1')
        with self.assertRaises(ValueError):
            PIPELINE.validate_chart_csv("label,value\nA,\n")
        self.assertTrue(PIPELINE.refusal_detected("I cannot inspect this image."))
        self.assertTrue(CHANDRA.refusal_detected("Je ne peux pas analyser cette image."))
        source_text = "The witness wrote: Je ne peux pas attend any longer. The form continues."
        self.assertFalse(PIPELINE.refusal_detected(source_text))
        self.assertFalse(CHANDRA.refusal_detected(source_text))
        leading_source = "Je ne peux pas assister à la réunion. Cette déclaration figure dans le formulaire."
        self.assertFalse(PIPELINE.refusal_detected(leading_source))
        self.assertFalse(CHANDRA.refusal_detected(leading_source))

        granite_csv, granite_summary = PIPELINE.chart_prompts("en")
        self.assertEqual(granite_csv["user"], "<chart2csv>")
        self.assertEqual(granite_summary["user"], "<chart2summary>")
        self.assertTrue(CHANDRA.form_structure_detected("Name:\nAddress:"))

    def test_service_supervisor_probes_inference_and_restarts_worker(self) -> None:
        service = (ROOT / "slurm/scale-experiment/run_chandra_service.sh").read_text()
        self.assertIn("/v1/chat/completions", service)
        self.assertIn("probe_inference_if_due", service)
        self.assertIn("inference_probe_failures", service)
        restart_block = service[service.index("if (( failed_probes >= 3 ))"):]
        self.assertLess(restart_block.index('kill "$worker_pid"'), restart_block.index("restart_server"))
        post_restart = restart_block[restart_block.index("restart_server"):]
        self.assertIn("inference_probe_failures=0", post_restart)
        self.assertIn("last_inference_probe_epoch=0", post_restart)

    def test_service_uses_pinned_local_snapshot(self) -> None:
        service = (ROOT / "slurm/scale-experiment/run_chandra_service.sh").read_text()
        self.assertIn("CHANDRA_MODEL_REVISION", service)
        self.assertIn("af93b47dba1b47b6640c86ccf487ed2260ab9a09", service)
        self.assertIn('[[ -f "$model_path/config.json" ]]', service)
        self.assertIn('--model "$model_path"', service)
        self.assertIn("VLLM_CACHE_ROOT", service)
        self.assertIn('"model_revision": os.environ["CHANDRA_SERVICE_REVISION"]', service)
        self.assertIn('"model_path": os.environ["CHANDRA_SERVICE_MODEL_PATH"]', service)

    def test_controller_fails_fast_when_external_service_dies(self) -> None:
        controller = (ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh").read_text()
        self.assertIn("service_failure()", controller)
        for state in (
            "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
            "NODE_FAIL", "DEADLINE", "REVOKED",
        ):
            self.assertIn(state, controller)
        self.assertIn('touch "$SERVICE_SESSION_ROOT/abort"', controller)
        self.assertIn('scancel -M gpsc5 "$coordinator"', controller)

    def test_scale_binding_has_strict_preflight_checks(self) -> None:
        SESSION.validate_binding_identity(1, "preflight")
        SESSION.validate_binding_identity(2, "scale")
        for generation, phase in ((1, "scale"), (2, "preflight")):
            with self.assertRaises(ValueError):
                SESSION.validate_binding_identity(generation, phase)

    def test_service_health_is_fresh_and_generation_matched(self) -> None:
        accepted = {"generation": 2}
        healthy = {"service_generation": 2, "sampled_epoch": 100, "vllm_metrics_ok": True}
        self.assertTrue(SESSION.service_is_current(accepted, healthy, 150, False))
        self.assertFalse(SESSION.service_is_current(accepted, healthy, 161, False))
        self.assertFalse(SESSION.service_is_current(accepted, healthy, 150, True))
        self.assertFalse(SESSION.service_is_current(accepted, {**healthy, "service_generation": 1}, 150, False))

    @mock.patch.object(SESSION, "write_atomic")
    def test_service_record_envelope_cannot_be_overridden(
        self, write: mock.Mock
    ) -> None:
        SESSION.record(
            Path("session"), "accepted", 1, 3,
            {"slot": 0, "generation": 99, "schema_version": "wrong"},
        )
        value = write.call_args.args[1]
        self.assertEqual(value["slot"], 1)
        self.assertEqual(value["generation"], 3)
        self.assertEqual(value["schema_version"], SESSION.SCHEMA_VERSION)


if __name__ == "__main__":
    unittest.main()
