"""Static checks for the independently scheduled Chandra service pool."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
FINAL = Path(__file__).parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SESSION = load("service_session", FINAL / "service_session.py")
PIPELINE = load("pipeline", FINAL / "pipeline.py")


class ChandraStreamingLaunchTests(unittest.TestCase):
    def test_four_scalar_services_and_no_parent_gpu_allocation(self) -> None:
        controller = (ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh").read_text()
        service = (ROOT / "slurm/scale-experiment/run_chandra_service.sh").read_text()
        self.assertIn("for slot in 0 1 2 3", controller)
        self.assertNotIn("--array", service)
        self.assertIn("#SBATCH --gres=gpu:a100:1", service)
        self.assertIn("#SBATCH --cpus-per-task=8", service)
        self.assertIn("#SBATCH --mem=64G", service)
        for port in (8000, 8001, 8002, 8003):
            self.assertIn(port, SESSION.PORTS)

    def test_picture_contracts_and_ocr_budget(self) -> None:
        csv_prompt, summary_prompt = PIPELINE.chart_prompts("fr")
        photo_prompt = PIPELINE.photograph_prompt("en")
        self.assertEqual(csv_prompt["max_tokens"], 4096)
        self.assertEqual(summary_prompt["max_tokens"], 300)
        self.assertEqual(photo_prompt["max_tokens"], 300)
        self.assertNotEqual(csv_prompt["max_tokens"], 300)
        PIPELINE.validate_chart_csv("label,value\nA,1\nB,\n")
        with self.assertRaises(ValueError):
            PIPELINE.validate_chart_csv("label,value\nA,1,extra\n")

    def test_scale_binding_has_strict_preflight_checks(self) -> None:
        source = (FINAL / "service_session.py").read_text()
        self.assertIn('if not gate.is_file() or not read_object(gate).get("passed")', source)
        self.assertIn("Every service must detach from the sealed preflight", source)
        self.assertIn('phase not in {"preflight", "scale"}', source)


if __name__ == "__main__":
    unittest.main()
