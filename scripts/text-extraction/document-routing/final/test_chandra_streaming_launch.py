"""Checks for the independently scheduled split vision service pool."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import unittest
import uuid
from contextlib import contextmanager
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
PREFLIGHT = load("preflight_gate", FINAL / "preflight_gate.py")


@contextmanager
def test_directory():
    root = FINAL / f".chandra-streaming-test-{uuid.uuid4().hex}"
    root.mkdir()
    try:
        yield root.resolve()
    finally:
        shutil.rmtree(root, ignore_errors=True)


class ChandraStreamingLaunchTests(unittest.TestCase):
    def test_cpu_workers_enforce_owner_only_run_directories(self) -> None:
        """Every cluster must create runs with the finalizer's required mode."""

        cpu_worker = (
            ROOT / "slurm/scale-experiment/run_scale_cpu_array.sh"
        ).read_text()
        pipeline = (FINAL / "pipeline.py").read_text(encoding="utf-8")
        self.assertIn("umask 0077", cpu_worker)
        self.assertIn(
            "output_folder.mkdir(parents=True, exist_ok=True, mode=0o700)",
            pipeline,
        )
        self.assertIn("os.chmod(output_folder, 0o700)", pipeline)

    def test_gpu_queue_loads_pipeline_with_sibling_imports(self) -> None:
        """Reproduce the isolated file-based import used on GPU workers."""

        queue_path = FINAL / "gpu_task_queue.py"
        command = f"""
import importlib.util
import sys
from pathlib import Path

path = Path({str(queue_path)!r})
spec = importlib.util.spec_from_file_location("isolated_gpu_queue", path)
if spec is None or spec.loader is None:
    raise ImportError(f"Cannot load GPU queue: {{path}}")
queue = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = queue
spec.loader.exec_module(queue)
pipeline = queue.load_pipeline_module()
assert pipeline.load_config
"""
        result = subprocess.run(
            [sys.executable, "-I", "-c", command],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_granite_preflight_exposes_pipeline_siblings(self) -> None:
        service_script = (
            ROOT / "slurm" / "scale-experiment" / "run_chandra_service.sh"
        ).read_text(encoding="utf-8")
        self.assertIn('sys.path.insert(0, str(path.parent))', service_script)

    def test_session_records_four_services_for_each_model(self) -> None:
        with test_directory() as root:
            SESSION.initialize(root, "chandra-id", "granite-id", "commit")
            session = json.loads((root / "session.json").read_text())
            self.assertEqual(
                session["models"],
                {"chandra": "chandra-id", "granite": "granite-id"},
            )
            self.assertEqual(
                [item["initial_model_kind"] for item in session["slots"]],
                [
                    "chandra", "chandra", "chandra", "chandra",
                    "granite", "granite", "granite", "granite",
                ],
            )
            self.assertTrue((root / "telemetry").is_dir())

    def test_odd_service_count_assigns_extra_gpu_to_chandra(self) -> None:
        with test_directory() as root:
            SESSION.initialize(
                root, "chandra-id", "granite-id", "commit", service_count=5
            )
            session = SESSION.read_object(root / "session.json")
            self.assertEqual(
                [item["initial_model_kind"] for item in session["slots"]],
                ["chandra", "chandra", "chandra", "granite", "granite"],
            )

        for invalid_count in (1, 17):
            with test_directory() as root:
                with self.assertRaisesRegex(ValueError, "from 2 to 16"):
                    SESSION.initialize(
                        root, "chandra-id", "granite-id", "commit",
                        service_count=invalid_count,
                    )

    def test_preflight_accepts_granite_picture_artifacts(self) -> None:
        with test_directory() as root:
            service = {
                "job_id": "101",
                "slot": 1,
                "generation": 1,
                "gpu_uuid": "gpu-granite",
                "model_kind": "granite",
                "model_id": "granite",
            }
            service_identity = "101:1:1:granite:gpu-granite"

            def provenance(task_type: str) -> dict[str, str]:
                return {
                    "task_type": task_type,
                    "model_kind": "granite",
                    "model_id": "granite",
                    "slurm_job_id": "101",
                    "service_identity": service_identity,
                }

            chart = root / "chart"
            chart.mkdir()
            (chart / "chart_data.csv").write_text(
                "label,value\nA,1\n", encoding="utf-8"
            )
            (chart / "chart_summary.txt").write_text(
                "Series A has value 1.\n", encoding="utf-8"
            )
            (chart / "granite_metadata.json").write_text(json.dumps({
                "status": "success",
                **provenance("chart"),
                "prompt_versions": [
                    "granite-chart-csv-1", "granite-chart-summary-2"
                ],
            }), encoding="utf-8")
            PREFLIGHT.validate_task_artifact(
                {
                    **provenance("chart"),
                    "output_folder": str(chart),
                },
                service,
            )

            photo = root / "photo"
            photo.mkdir()
            (photo / "picture_summary.txt").write_text(
                "A person stands beside a sign.\n", encoding="utf-8"
            )
            (photo / "granite_metadata.json").write_text(json.dumps({
                "status": "success",
                **provenance("photograph"),
                "prompt_versions": ["granite-photograph-2"],
            }), encoding="utf-8")
            record = {
                **provenance("photograph"),
                "output_folder": str(photo),
            }
            PREFLIGHT.validate_task_artifact(record, service)
            forged = {**record, "service_identity": "forged"}
            with self.assertRaisesRegex(ValueError, "terminal service_identity"):
                PREFLIGHT.validate_task_artifact(forged, service)
            (photo / "picture_summary.txt").write_text(
                "<p>A person stands beside a sign.</p>\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "plain text"):
                PREFLIGHT.validate_task_artifact(record, service)
            (photo / "picture_summary.txt").write_text(
                "x" * 2_001, encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "exceeds"):
                PREFLIGHT.validate_task_artifact(record, service)

    def test_preflight_allows_bounded_model_and_document_failures(self) -> None:
        summary = {
            "valid_pdfs": 25,
            "cpu_successes": 24,
            "pipeline_complete": 16,
            "partial_report": False,
            "gpu_queue_complete": True,
            "gpu_tasks_published": 75,
        }
        terminals = [
            {"status": "success"} for _ in range(65)
        ] + [{"status": "failed"} for _ in range(10)]

        result = PREFLIGHT.validate_completion_thresholds(summary, terminals)

        self.assertEqual(result["completed_pdfs"], 16)
        self.assertEqual(result["failed_gpu_tasks"], 10)
        self.assertGreater(result["gpu_success_rate"], 0.8)
        with self.assertRaisesRegex(ValueError, "GPU task success"):
            PREFLIGHT.validate_completion_thresholds(
                {**summary, "gpu_tasks_published": 10},
                [{"status": "success"} for _ in range(5)]
                + [{"status": "failed"} for _ in range(5)],
            )

    def test_configurable_scalar_services_and_no_parent_gpu_allocation(self) -> None:
        controller = (ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh").read_text()
        service = (ROOT / "slurm/scale-experiment/run_chandra_service.sh").read_text()
        self.assertIn("slot < VISION_GPU_COUNT", controller)
        self.assertIn("(VISION_GPU_COUNT + 1) / 2", controller)
        self.assertNotIn("--array", service)
        self.assertIn("#SBATCH --partition=gpu_a100", service)
        self.assertIn("#SBATCH --gres=gpu:1", service)
        self.assertIn("generic-job:ubuntu24.04", service)
        self.assertIn("#SBATCH --cpus-per-task=8", service)
        self.assertIn("#SBATCH --mem=64G", service)
        self.assertIn("#SBATCH --requeue", service)
        self.assertNotIn("#SBATCH --no-requeue", service)
        self.assertIn('root = Path(sys.argv[1]) / "accepted"', service)
        self.assertIn("print(max(generations, default=0))", service)
        self.assertIn('telemetry/gpu-$SERVICE_SLOT.jsonl', service)
        self.assertIn('"utilization_percent"', service)
        self.assertEqual(SESSION.SLOTS, tuple(range(8)))
        self.assertEqual(
            SESSION.SLOT_MODEL_KINDS,
            {
                0: "chandra", 1: "chandra", 2: "chandra", 3: "chandra",
                4: "granite", 5: "granite", 6: "granite", 7: "granite",
            },
        )
        self.assertIn("SERVICE_MODEL_KIND=$service_model_kind", controller)
        self.assertIn(
            'service_job_name="p2-${service_tag}-${service_model_kind}-${slot}"',
            controller,
        )
        self.assertIn('port="$(select_service_port)"', service)
        self.assertNotIn("port=$((8000 + SERVICE_SLOT))", service)
        self.assertIn('"SLURM_JOB_ID"', service)
        self.assertNotIn("PORTS =", (FINAL / "service_session.py").read_text())

    def test_persistent_service_uses_pinned_offline_model_snapshot(self) -> None:
        service = (ROOT / "slurm/final/run_chandra_vllm.sh").read_text()
        self.assertIn("af93b47dba1b47b6640c86ccf487ed2260ab9a09", service)
        self.assertIn('--model "$MODEL_PATH"', service)
        self.assertIn('--served-model-name "$MODEL_ID"', service)
        self.assertIn("VLLM_USE_FLASHINFER_SAMPLER=0", service)
        self.assertIn("VLLM_CACHE_ROOT", service)
        self.assertIn('--max-num-seqs "${MAX_NUM_SEQS:-4}"', service)

    def test_service_uses_bounded_proven_vllm_launch_settings(self) -> None:
        service = (
            ROOT / "slurm/scale-experiment/run_chandra_service.sh"
        ).read_text()
        submitter = (
            ROOT / "slurm/scale-experiment/submit_multicluster_experiment.sh"
        ).read_text()
        coordinator = (
            ROOT / "slurm/scale-experiment/run_multicluster_coordinator.sh"
        ).read_text()
        self.assertIn("--host 127.0.0.1", service)
        self.assertIn('--max-num-seqs "$VISION_MAX_NUM_SEQS"', service)
        self.assertIn(
            '--gpu-memory-utilization "$VISION_GPU_MEMORY_UTILIZATION"',
            service,
        )
        self.assertIn("--max-num-batched-tokens 4096", service)
        self.assertIn(
            "--mm-processor-kwargs '{\"min_pixels\": 3136, "
            "\"max_pixels\": 6291456}'",
            service,
        )
        self.assertIn(
            '"max_num_seqs": {"chandra": $VISION_MAX_NUM_SEQS, '
            '"granite": $VISION_MAX_NUM_SEQS}',
            submitter,
        )
        self.assertIn('"chandra_max_num_batched_tokens": 4096', submitter)
        self.assertIn('"chandra_multimodal_pixel_bounds"', submitter)
        self.assertIn('"queue_snapshot_seconds"', submitter)
        self.assertIn(
            "QUEUE_SNAPSHOT_SECONDS=$QUEUE_SNAPSHOT_SECONDS", submitter
        )
        self.assertIn(
            "vision_services\\tgpsc7\\ta100\\texternal\\t%s\\t%s", coordinator
        )
        self.assertNotIn(
            "chandra_services\\tgpsc7\\ta100\\texternal\\t4", coordinator
        )

    def test_model_services_use_independent_bounded_client_concurrency(
        self,
    ) -> None:
        """Each service supervises distinct queue callers for its model."""

        outer_submitter = (
            ROOT / "slurm/scale-experiment/submit_chandra_streaming_pipeline.sh"
        ).read_text()
        controller = (
            ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh"
        ).read_text()
        inner_submitter = (
            ROOT / "slurm/scale-experiment/submit_multicluster_experiment.sh"
        ).read_text()
        service = (
            ROOT / "slurm/scale-experiment/run_chandra_service.sh"
        ).read_text()
        wrapper = (
            ROOT / "slurm/final/run_model_queue_worker.sh"
        ).read_text()

        self.assertIn(
            'CHANDRA_CLIENT_CONCURRENCY="${CHANDRA_CLIENT_CONCURRENCY:-16}"',
            outer_submitter,
        )
        self.assertIn(
            'GRANITE_CLIENT_CONCURRENCY="${GRANITE_CLIENT_CONCURRENCY:-16}"',
            outer_submitter,
        )
        self.assertIn(
            'VISION_GPU_MEMORY_UTILIZATION="${VISION_GPU_MEMORY_UTILIZATION:-0.90}"',
            outer_submitter,
        )
        self.assertIn(
            'VISION_MAX_NUM_SEQS="${VISION_MAX_NUM_SEQS:-16}"',
            outer_submitter,
        )
        self.assertIn(
            "CHANDRA_CLIENT_CONCURRENCY=$CHANDRA_CLIENT_CONCURRENCY",
            controller,
        )
        self.assertIn(
            "GRANITE_CLIENT_CONCURRENCY=$GRANITE_CLIENT_CONCURRENCY",
            controller,
        )
        self.assertIn(
            "VISION_GPU_MEMORY_UTILIZATION=$VISION_GPU_MEMORY_UTILIZATION",
            controller,
        )
        self.assertIn("VISION_MAX_NUM_SEQS=$VISION_MAX_NUM_SEQS", controller)
        self.assertIn('"client_concurrency": {', inner_submitter)
        self.assertIn('"chandra": $CHANDRA_CLIENT_CONCURRENCY', inner_submitter)
        self.assertIn('"granite": $GRANITE_CLIENT_CONCURRENCY', inner_submitter)
        self.assertIn(
            'client_concurrency="$CHANDRA_CLIENT_CONCURRENCY"', service
        )
        self.assertIn(
            'client_concurrency="$GRANITE_CLIENT_CONCURRENCY"', service
        )
        self.assertIn('launch_queue_worker()', service)
        self.assertIn('setsid bash "$model_queue_worker"', service)
        self.assertIn('MODEL_CLIENT_CONCURRENCY="$client_concurrency"', service)
        self.assertIn(
            'MODEL_CLIENT_CONCURRENCY="${MODEL_CLIENT_CONCURRENCY:-1}"',
            wrapper,
        )
        self.assertIn(
            "caller_index<MODEL_CLIENT_CONCURRENCY",
            wrapper,
        )
        self.assertIn('--worker-id "$WORKER_ID-caller-$caller_index"', wrapper)
        self.assertIn(
            '--client-concurrency "$MODEL_CLIENT_CONCURRENCY"', wrapper
        )
        self.assertIn('--caller-index "$caller_index"', wrapper)

    def test_direct_scale_uses_the_requested_pdf_count(self) -> None:
        submitter = (ROOT / "slurm/scale-experiment/submit_chandra_streaming_pipeline.sh").read_text()
        inner_submitter = (
            ROOT / "slurm/scale-experiment/submit_multicluster_experiment.sh"
        ).read_text()
        controller = (ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh").read_text()
        self.assertIn("SCALE_PDF_ROOT", submitter)
        self.assertIn("SCALE_PDF_ROOT=$SCALE_PDF_ROOT", submitter)
        self.assertNotIn("PREFLIGHT_PDF_ROOT", submitter)
        self.assertNotIn("PREFLIGHT_PDF_LIST", submitter)
        self.assertIn('PDF_ROOT="$pdf_root"', controller)
        self.assertIn('EXPERIMENT_PHASE="${EXPERIMENT_PHASE:-optimized}"', submitter)
        self.assertNotIn("EXPECTED_DOCUMENTS", submitter)
        self.assertNotIn("Canary requires exactly 100", submitter)
        self.assertIn('export EXPECTED_DOCUMENTS="${EXPECTED_DOCUMENTS:-auto}"', controller)
        self.assertIn('"$EXPECTED_DOCUMENTS" 1', controller)
        self.assertIn('if [[ "$size" == "auto" ]]', controller)
        self.assertNotIn("REQUESTED_SAMPLE_SIZE", controller)
        self.assertNotIn("REQUESTED_SAMPLE_SIZE", inner_submitter)
        self.assertNotIn("Exact-sample gate failed", inner_submitter)
        self.assertIn("if (( NUM_PDFS == 0 )); then", inner_submitter)
        self.assertIn('EXPERIMENT_PHASE="$phase"', controller)
        self.assertIn('canary_readiness.json', controller)
        self.assertIn('Canary readiness gate failed', controller)
        self.assertNotIn("submit_phase preflight", controller)
        self.assertNotIn('preflight_gate.py" verify', controller)

    def test_initial_submissions_are_reserved_before_sbatch(self) -> None:
        submitter = (ROOT / "slurm/scale-experiment/submit_multicluster_experiment.sh").read_text()
        controller = (ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh").read_text()
        service = (ROOT / "slurm/scale-experiment/run_chandra_service.sh").read_text()
        coordinator = (ROOT / "slurm/scale-experiment/run_multicluster_coordinator.sh").read_text()
        self.assertIn("initial_submission_reservations.tsv", submitter)
        preparation_reservation = "printf 'input_preparation\\tgpsc5\\t%s\\tsubmitting\\t-\\n'"
        self.assertLess(
            submitter.index(preparation_reservation),
            submitter.index('if ! preparation_submission="$(sbatch'),
        )
        cpu_reservation = "printf '%s\\t%s\\t%s\\tsubmitting\\t-\\n'"
        self.assertLess(submitter.index(cpu_reservation), submitter.index('if submission="$(sbatch'))
        self.assertIn('stage="cpu_initial_m${memory_gb}_t${walltime_seconds}"', submitter)
        self.assertIn('cpu-initial-${cluster}-${profile_key}.txt', submitter)
        self.assertIn(
            '^cpu-initial-(gpsc[5678])-m([0-9]+)-t([0-9]+)$',
            submitter,
        )
        self.assertIn('--mem="${memory_gb}G"', submitter)
        self.assertIn('--time="$walltime"', submitter)
        self.assertIn('^cpu_initial_m([0-9]+)_t([0-9]+)$', coordinator)
        self.assertIn(
            'cpu-initial-${cluster}-m${BASH_REMATCH[1]}-t${BASH_REMATCH[2]}.txt',
            coordinator,
        )
        self.assertIn('"initial_resource_prediction": {', submitter)
        coordinator_reservation = "printf 'coordinator\\tgpsc5\\t%s\\tsubmitting\\t-\\n'"
        self.assertLess(
            submitter.index(coordinator_reservation),
            submitter.index('if ! coordinator_submission="$(sbatch'),
        )
        self.assertIn("recover_initial_submissions()", controller)
        self.assertIn("recover_initial_coordinator()", controller)
        self.assertIn('-n "$job_name"', controller)
        self.assertIn('ACTIVE_EXPERIMENT_ROOT=""', controller)
        self.assertIn('ACTIVE_EXPERIMENT_ROOT="$experiment_root"', controller)
        cleanup_block = controller[controller.index("cleanup()") : controller.index("manifest_sha()")]
        self.assertIn('abort_phase "$ACTIVE_EXPERIMENT_ROOT" "$ACTIVE_PHASE"', cleanup_block)
        self.assertIn("#SBATCH --signal=B:TERM@180", controller)
        self.assertIn("trap cleanup EXIT", cleanup_block)
        self.assertIn("trap 'handle_signal 130' INT", cleanup_block)
        self.assertIn("trap 'handle_signal 143' TERM", cleanup_block)
        self.assertNotIn("trap cleanup EXIT INT TERM", cleanup_block)
        self.assertIn("SIGNAL_CLEANUP_SECONDS=90", controller)
        self.assertIn("ACTIVE_COMMAND_TIMEOUT_SECONDS=60", controller)
        self.assertIn('"$SIGNAL_CLEANUP_DEADLINE"', cleanup_block)
        self.assertIn("if (( SIGNAL_CLEANUP_DEADLINE == 0 ));", cleanup_block)
        self.assertIn("set +e", cleanup_block)
        self.assertIn('run_with_cleanup_deadline touch "$SERVICE_SESSION_ROOT/abort" ||', cleanup_block)
        self.assertIn("run_with_cleanup_deadline()", controller)
        self.assertIn('timeout --signal=KILL "${remaining}s" "$@"', controller)
        self.assertIn("remaining=3", controller)
        self.assertIn('timeout --signal=KILL "${ACTIVE_COMMAND_TIMEOUT_SECONDS}s" "$@"', controller)
        self.assertIn('sha256sum "$1"', controller)
        self.assertIn('squeue -h -M gpsc7 -j "$job"', controller)
        self.assertIn('python3 "$session_tool" init', controller)
        self.assertIn('sbatch --parsable --clusters=gpsc7', controller)
        self.assertIn("SERVICE_STARTUP_TIMEOUT_SECONDS=3600", controller)
        self.assertIn("wait_for_services()", controller)
        self.assertIn('python3 "$session_tool" verify-live', controller)
        self.assertLess(
            controller.index("wait_for_services\n"),
            controller.index('submit_phase "$EXPERIMENT_PHASE"'),
        )
        self.assertIn("At least $VISION_STARTUP_MIN_GPUS of $VISION_GPU_COUNT", controller)
        self.assertIn('--require-both-models', controller)
        self.assertIn('expanded\\tbinding-%s\\t%s-services', controller)
        self.assertIn('print("WAIT")', service)
        self.assertIn('int(v["binding_generation"]) < 1', service)
        self.assertIn("service_submission_reservations.tsv", controller)
        service_reservation = "printf 'vision_service\\tgpsc7\\t%s\\tsubmitting\\t-\\n'"
        self.assertLess(
            controller.index(service_reservation),
            controller.index('sbatch --parsable --clusters=gpsc7'),
        )
        self.assertNotIn('preflight_gate.py" verify', controller)
        self.assertIn('PHASE_ABORT_HANDLED=0', controller)
        recovery_block = controller[
            controller.index("recover_initial_submissions()") :
            controller.index("cancel_phase_jobs()")
        ]
        self.assertIn("for _ in $(seq 1 5)", recovery_block)
        self.assertIn('latest[name] == "failed"', recovery_block)
        self.assertIn("settle_deadline", recovery_block)
        self.assertIn("run_with_cleanup_deadline squeue", recovery_block)
        self.assertIn("sleep_with_cleanup_deadline 2", recovery_block)
        abort_block = controller[controller.index("abort_phase()") : controller.index("scale_sha=")]
        self.assertIn("if (( settle_deadline != 0 ));", abort_block)
        self.assertIn('cancel_signal_phase "$experiment_root"', abort_block)
        self.assertIn("coordinator_submission_reservations.tsv", controller)
        self.assertIn('recover_initial_coordinator "$experiment_root"', controller)
        self.assertIn("consecutive_empty < 5", controller)
        self.assertIn("consecutive_empty == 5", controller)
        signal_cancel_block = controller[
            controller.index("cancel_signal_phase()") : controller.index("abort_phase()")
        ]
        self.assertIn('if ! recover_initial_coordinator "$experiment_root"', signal_cancel_block)
        self.assertLess(signal_cancel_block.index("return 1"), signal_cancel_block.index("cancel_known_phase_jobs"))
        self.assertIn("recovery_status=1", abort_block)
        self.assertIn("run_with_cleanup_deadline awk", abort_block)
        self.assertLess(abort_block.index("recover_initial_submissions"), abort_block.index("cancel_phase_jobs"))

    def test_picture_contracts_and_ocr_budget(self) -> None:
        csv_prompt, summary_prompt = PIPELINE.chandra_picture_prompts("chart", "fr")
        photo_prompt = PIPELINE.chandra_picture_prompts("photograph", "en")[0]
        self.assertEqual(csv_prompt["max_tokens"], 4096)
        self.assertEqual(summary_prompt["max_tokens"], 300)
        self.assertEqual(photo_prompt["max_tokens"], 1024)
        self.assertNotEqual(csv_prompt["max_tokens"], 300)
        self.assertIn("nonempty CSV header", csv_prompt["system"])
        PIPELINE.validate_chart_csv("label,value\nA,1\nB,\n")
        PIPELINE.validate_chart_csv(",2025,2026\nSeries A,1,2\n")
        repaired = PIPELINE.validate_chart_csv(
            "Category,Percentage\nPlastics, Rubber Prod.,5\n"
        )
        self.assertEqual(repaired[1], ["Plastics, Rubber Prod.", "5"])
        self.assertEqual(
            PIPELINE.normalize_chart_csv(
                "Category,Percentage\nPlastics, Rubber Prod.,5\n"
            ),
            'Category,Percentage\n"Plastics, Rubber Prod.",5',
        )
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
        self.assertEqual(
            granite_csv["prompt_version"], "granite-chart-csv-1"
        )
        self.assertEqual(
            granite_summary["prompt_version"], "granite-chart-summary-2"
        )
        self.assertEqual(granite_summary["max_tokens"], 384)
        self.assertEqual(
            PIPELINE.photograph_prompt("en")["prompt_version"],
            "granite-photograph-2",
        )
        self.assertTrue(CHANDRA.form_structure_detected("Name:\nAddress:"))
        with self.assertRaisesRegex(ValueError, "truncated"):
            PIPELINE.validate_service_generation(
                "Incomplete photograph description",
                {"finish_reason": "length", "raw_response": {"choices": []}},
            )
        PIPELINE.validate_photo_description("A person stands beside a sign.")
        with self.assertRaisesRegex(ValueError, "exceeds"):
            PIPELINE.validate_photo_description("x" * 2_001)
        with self.assertRaisesRegex(ValueError, "plain text"):
            PIPELINE.validate_photo_description("<p>A photograph.</p>")

    def test_granite_photo_protocol_wrapper_is_removed_narrowly(self) -> None:
        wrapped = (
            "<start of description>\n"
            "A person stands beside a sign.\n"
            "<end of description>"
        )

        normalized = PIPELINE.normalize_granite_photo_description(wrapped)

        self.assertEqual(normalized, "A person stands beside a sign.")
        PIPELINE.validate_photo_description(normalized)
        for observed_wrapper in (
            "<start of description>\nA photograph.",
            "<start of description>\nA photograph.\n<end of description",
        ):
            self.assertEqual(
                PIPELINE.normalize_granite_photo_description(observed_wrapper),
                "A photograph.",
            )
        invalid_descriptions = (
            "<p>A photograph.</p>",
            "<START OF DESCRIPTION>\nA photograph.\n<END OF DESCRIPTION>",
            "A photograph.\n<end of description>",
        )
        for description in invalid_descriptions:
            with self.subTest(description=description):
                with self.assertRaisesRegex(ValueError, "plain text"):
                    PIPELINE.validate_photo_description(
                        PIPELINE.normalize_granite_photo_description(description)
                    )
        for description in (
            "   ",
            "<start of description>\n<end of description>",
        ):
            with self.subTest(description=description):
                with self.assertRaisesRegex(ValueError, "empty"):
                    PIPELINE.validate_photo_description(
                        PIPELINE.normalize_granite_photo_description(description)
                    )

    def test_service_supervisor_probes_inference_and_restarts_worker(self) -> None:
        service = (ROOT / "slurm/scale-experiment/run_chandra_service.sh").read_text()
        self.assertIn("/v1/chat/completions", service)
        self.assertIn("probe_inference_if_due", service)
        self.assertIn("inference_probe_failures", service)
        restart_block = service[service.index("if (( failed_probes >= 3 ))"):]
        self.assertLess(
            restart_block.index('terminate_process "$worker_pid" 1 10'),
            restart_block.index("restart_server"),
        )
        restart_function = service[
            service.index("restart_server()") : service.index("server_healthy()")
        ]
        fence_condition = 'if (( active_binding >= 1 )); then'
        self.assertIn(fence_condition, restart_function)
        self.assertLess(
            restart_function.index(fence_condition),
            restart_function.index('terminate_process "${server_pid:-}" 1 20'),
        )
        self.assertIn(
            "cannot restart without changing its identity", restart_function
        )
        post_restart = restart_block[restart_block.index("restart_server"):]
        self.assertIn("inference_probe_failures=0", post_restart)
        self.assertIn("last_inference_probe_epoch=0", post_restart)
        self.assertIn('local allow_fenced_start="${1:-0}"', service)
        self.assertGreaterEqual(service.count('start_server 1'), 3)

    def test_preflight_detachment_matches_model_generation(self) -> None:
        with test_directory() as root:
            SESSION.initialize(root, "chandra-id", "granite-id", "commit")
            expected = {
                "slot": 0,
                "identity": "101:0:3",
                "gpu_uuid": "gpu-0",
                "model_kind": "chandra",
                "model_id": "chandra-id",
            }
            SESSION.record(root, "detached", 0, 3, {
                "status": "detached",
                "job_id": "101",
                "gpu_uuid": "gpu-0",
                "model_kind": "chandra",
                "model_id": "chandra-id",
                "binding_generation": 1,
            })
            SESSION.validate_detached_services(root, [expected], 1)
            with self.assertRaisesRegex(ValueError, "queue binding"):
                SESSION.validate_detached_services(root, [expected], 2)

    def test_scale_fence_requires_current_service_acknowledgements(self) -> None:
        with test_directory() as root:
            SESSION.initialize(root, "chandra-id", "granite-id", "commit")
            (root / "scale-fence").touch()
            for slot, model_kind in SESSION.SLOT_MODEL_KINDS.items():
                model_id = f"{model_kind}-id"
                accepted = {
                    "status": "accepted",
                    "job_id": str(100 + slot),
                    "gpu_uuid": f"gpu-{slot}",
                    "port": 20_000 + slot,
                    "server_pid": 200 + slot,
                    "model_kind": model_kind,
                    "model_id": model_id,
                }
                SESSION.record(root, "accepted", slot, 3, accepted)
                SESSION.write_atomic(
                    root / "health" / f"slot-{slot}.json",
                    {
                        "service_generation": 3,
                        "sampled_epoch": 100,
                        "vllm_metrics_ok": True,
                        "port": 20_000 + slot,
                        "server_pid": 200 + slot,
                        "model_kind": model_kind,
                    },
                )
                SESSION.record(root, "scale-fence-acks", slot, 3, {
                    **accepted,
                    "status": "fenced",
                })

            SESSION.validate_scale_fence(root, now_epoch=120)
            acknowledgement = (
                root / "scale-fence-acks" /
                "slot-3-generation-0003.json"
            )
            value = SESSION.read_object(acknowledgement)
            value["model_id"] = "stale-model"
            SESSION.write_atomic(acknowledgement, value)
            with self.assertRaisesRegex(ValueError, "stale provenance"):
                SESSION.validate_scale_fence(root, now_epoch=120)

    def test_service_acceptance_exercises_task_side_chandra_imports(self) -> None:
        service = (ROOT / "slurm/scale-experiment/run_chandra_service.sh").read_text()
        self.assertIn("from chandra.prompts import PROMPT_MAPPING", service)
        self.assertIn("from chandra.model.util import scale_to_fit", service)
        self.assertIn("from chandra.output import parse_markdown", service)
        self.assertIn(
            "readiness_task_imports_and_multimodal_smoke_passed", service
        )
        self.assertIn(
            "smoke_html = '<div data-bbox=\"0 0 1000 1000\" "
            "data-label=\"Text\">smoke</div>'",
            service,
        )
        self.assertIn("parse_markdown(smoke_html)", service)
        self.assertIn("or not parsed:", service)
        self.assertNotIn(
            'parse_markdown("<p>Chandra task import smoke test</p>")', service
        )
        self.assertIn('setsid bash "$model_queue_worker"', service)
        self.assertNotIn('python3 "$queue_tool" worker', service)
        self.assertLess(
            service.index("from chandra.prompts import PROMPT_MAPPING"),
            service.index('setsid "$model_python" -m vllm.entrypoints.openai.api_server'),
        )

    def test_split_services_claim_only_their_owned_task_types(self) -> None:
        service = (
            ROOT / "slurm/scale-experiment/run_chandra_service.sh"
        ).read_text()
        queue = (FINAL / "gpu_task_queue.py").read_text()
        controller = (
            ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh"
        ).read_text()
        wrapper = (
            ROOT / "slurm/final/run_model_queue_worker.sh"
        ).read_text()
        self.assertIn(
            '[[ "$SERVICE_SLOT" =~ ^[0-7]$ ]]',
            service,
        )
        self.assertIn('configure_model "$target_model"', service)
        self.assertIn('perform_requested_switch', service)
        self.assertIn('GRANITE_PYTHON', service)
        self.assertIn('ibm-granite/granite-vision-4.1-4b', service)
        self.assertIn('MODEL_KIND="$SERVICE_MODEL_KIND"', service)
        self.assertIn('--model-kind "$MODEL_KIND"', wrapper)
        self.assertIn('{"chandra_ocr"}', queue)
        self.assertIn('return {"chart", "photograph", "map"}', queue)
        self.assertIn('if model_kind != "granite":', queue)
        self.assertIn('pipeline.process_granite_endpoint_task(', queue)
        self.assertIn('--chandra-model-id "$CHANDRA_MODEL_ID"', controller)
        self.assertIn('--granite-model-id "$GRANITE_MODEL_ID"', controller)

    def test_dynamic_switching_is_guarded_and_recoverable(self) -> None:
        service = (
            ROOT / "slurm/scale-experiment/run_chandra_service.sh"
        ).read_text()
        controller = (
            ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh"
        ).read_text()
        submitter = (
            ROOT / "slurm/scale-experiment/submit_chandra_streaming_pipeline.sh"
        ).read_text()
        self.assertIn('REBALANCING_MODE="${REBALANCING_MODE:-enabled}"', submitter)
        self.assertIn('REBALANCE_PERSISTENCE_SAMPLES="${REBALANCE_PERSISTENCE_SAMPLES:-5}"', submitter)
        self.assertIn('REBALANCE_POLL_SECONDS="${REBALANCE_POLL_SECONDS:-60}"', controller)
        self.assertIn('--maximum-switch-failures', controller)
        self.assertIn('terminate_process "${worker_pid:-}" 1 30', service)
        self.assertIn('--query-gpu=memory.used', service)
        self.assertIn('configure_model "$source_model"', service)
        self.assertIn('record_switch_outcome "$request_path" rolled_back', service)
        self.assertIn('record_switch_outcome "$request_path" success', service)

    def test_completed_finalization_jobs_fall_through_to_accounting(self) -> None:
        coordinator = (
            ROOT / "slurm/scale-experiment/run_multicluster_coordinator.sh"
        ).read_text()
        block = coordinator[
            coordinator.index("release_finished_finalization_submissions()") :
            coordinator.index("submit_chandra_pool()")
        ]
        self.assertIn('squeue -h -r -M "$cluster" -j "$job_id" 2>&1', block)
        self.assertIn('"Invalid job id specified"', block)
        self.assertIn('queue_output=""', block)
        self.assertLess(block.index('queue_output=""'), block.index('sacct -M "$cluster"'))
        timeout_start = block.index(
            '--reason "slurm_accounting_settlement_timeout"'
        )
        timeout_end = block.index("continue", timeout_start)
        timeout_block = block[timeout_start:timeout_end]
        self.assertNotIn("PARTIAL_REPORT=1", timeout_block)
        settlement = coordinator[
            coordinator.index("settle_recorded_jobs()") :
            coordinator.index("write_summary()")
        ]
        self.assertIn('"Invalid job id specified"', settlement)
        self.assertIn('sacct -M "$cluster" -X -j "$job_id"', settlement)
        self.assertIn("all(state in terminal for state in states)", settlement)
        parser_start = settlement.index("import sys")
        parser_end = settlement.index("\nPY", parser_start)
        parser = settlement[parser_start:parser_end]
        for accounting in (
            "CANCELLED by 1234|\n",
            "OUT_OF_MEMORY|\nCOMPLETED+|\n",
        ):
            result = subprocess.run(
                [sys.executable, "-c", parser, accounting], check=False
            )
            self.assertEqual(result.returncode, 0)
        for accounting in ("", "COMPLETED|\nRUNNING|\n"):
            result = subprocess.run(
                [sys.executable, "-c", parser, accounting], check=False
            )
            self.assertNotEqual(result.returncode, 0)

    def test_direct_scale_completion_stops_external_workers(self) -> None:
        coordinator = (
            ROOT / "slurm/scale-experiment/run_multicluster_coordinator.sh"
        ).read_text()
        queue_complete = coordinator.index("--reason queue_complete")
        completion = coordinator[
            coordinator.rindex(
                "if (( CPU_CLOSED == 1 && GPU_WORKERS_STOPPED == 0 ))",
                0,
                queue_complete,
            ) : coordinator.index(
                "python3 \"$FINALIZATION_QUEUE_SCRIPT\" reconcile",
                queue_complete,
            )
        ]
        self.assertIn("GPU_WORKERS_STOPPED=1", completion)
        self.assertNotIn("verify-preflight-detached", completion)

    def test_cleanup_skips_unregistered_service_generation(self) -> None:
        service = (ROOT / "slurm/scale-experiment/run_chandra_service.sh").read_text()
        cleanup = service[service.index("cleanup() {") : service.index("handle_signal()")]
        guarded_exit = cleanup[
            cleanup.index("if (( accepted_generation > 0 )); then") :
            cleanup.index("    fi", cleanup.index("if (( accepted_generation > 0 )); then"))
        ]
        self.assertIn('python3 "$session_tool" exit', guarded_exit)
        self.assertIn('--generation "$accepted_generation"', guarded_exit)
        self.assertNotIn('--generation "$generation"', cleanup)
        self.assertIn('export SERVER_PID="$accepted_server_pid"', cleanup)
        self.assertIn(
            'export SERVER_STARTED_EPOCH="$accepted_server_started_epoch"',
            cleanup,
        )
        accept = service[service.index('if ! python3 "$session_tool" accept') :]
        guarded_accept = accept[:accept.index('accepted_generation="$generation"')]
        self.assertIn('if ! python3 "$session_tool" accept', guarded_accept)
        self.assertIn('terminate_process "$server_pid" 1 20', guarded_accept)
        self.assertIn("return 1", guarded_accept)
        self.assertIn('accepted_server_pid="$server_pid"', accept)
        self.assertIn(
            'accepted_server_started_epoch="$server_started_epoch"', accept
        )

    def test_service_uses_pinned_local_snapshot(self) -> None:
        service = (ROOT / "slurm/scale-experiment/run_chandra_service.sh").read_text()
        self.assertIn("CHANDRA_MODEL_REVISION", service)
        self.assertIn("af93b47dba1b47b6640c86ccf487ed2260ab9a09", service)
        self.assertIn('[[ -f "$model_path/config.json" ]]', service)
        self.assertIn('--model "$model_path"', service)
        self.assertIn("VLLM_CACHE_ROOT", service)
        self.assertIn('"model_revision": os.environ["SERVICE_MODEL_REVISION"]', service)
        self.assertIn('"model_path": os.environ["SERVICE_MODEL_PATH"]', service)

    def test_controller_fails_fast_when_external_service_dies(self) -> None:
        controller = (ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh").read_text()
        self.assertIn("service_failure()", controller)
        service_failure_block = controller[
            controller.index("service_failure()") :
            controller.index("recover_initial_submissions()")
        ]
        self.assertIn("squeue -h -M gpsc7", service_failure_block)
        self.assertLess(
            service_failure_block.index("squeue -h -M gpsc7"),
            service_failure_block.index("sacct -M gpsc7"),
        )
        self.assertEqual(service_failure_block.count("squeue -h -M gpsc7"), 2)
        self.assertIn("Could not confirm vision service slot", service_failure_block)
        self.assertIn('if [[ -n "$live_state" ]]', service_failure_block)
        self.assertIn('if ! state="$(scheduler_query sacct', service_failure_block)
        self.assertIn('sacct -M gpsc7', service_failure_block)
        self.assertIn("return 2", service_failure_block)
        self.assertIn('if [[ -z "$state" ]]', service_failure_block)
        self.assertIn("service_status=$?", controller)
        self.assertIn("service_status == 2", controller)
        self.assertIn("Vision service accounting query failed", controller)
        self.assertIn("SCHEDULER_QUERY_ATTEMPTS=5", controller)
        self.assertIn("SCHEDULER_QUERY_RETRY_SECONDS=5", controller)
        self.assertIn("scheduler_query()", controller)
        scheduler_query_block = controller[
            controller.index("scheduler_query()") :
            controller.index("validate_service_jobs()")
        ]
        self.assertIn('2>"$error_file"', scheduler_query_block)
        self.assertNotIn("2>&1", scheduler_query_block)
        self.assertLess(
            scheduler_query_block.index('rm -f "$error_file"'),
            scheduler_query_block.index("return 0"),
        )
        self.assertIn(
            'live_jobs="$(scheduler_query squeue',
            controller,
        )
        self.assertIn(
            'state="$(scheduler_query sacct',
            controller,
        )
        submit_phase_block = controller[controller.index("submit_phase()"):]
        self.assertNotIn('timeout --signal=KILL "${ACTIVE_COMMAND_TIMEOUT_SECONDS}s" env', submit_phase_block)
        self.assertIn('setsid bash "$submitter" &', submit_phase_block)
        self.assertIn('local routing_mode="${CHANDRA_ROUTING_MODE:-enabled}"', submit_phase_block)
        self.assertIn('local binding_phase="scale"', submit_phase_block)
        self.assertNotIn('if [[ "$phase" == "preflight" ]]', submit_phase_block)
        self.assertIn('CHANDRA_ROUTING_MODE="$routing_mode"', submit_phase_block)
        self.assertIn('ACTIVE_SUBMITTER_PID=$!', submit_phase_block)
        self.assertIn('wait "$ACTIVE_SUBMITTER_PID"', submit_phase_block)
        signal_block = controller[controller.index("handle_signal()") : controller.index("run_with_cleanup_deadline()")]
        self.assertIn('kill -TERM -- "-$ACTIVE_SUBMITTER_PID"', signal_block)
        self.assertIn('kill -KILL -- "-$ACTIVE_SUBMITTER_PID"', signal_block)
        self.assertIn('timeout --signal=KILL "${ACTIVE_COMMAND_TIMEOUT_SECONDS}s"', submit_phase_block)
        self.assertIn('python3 "$session_tool" bind', submit_phase_block)
        self.assertIn('--generation "$generation" --phase "$binding_phase"', submit_phase_block)
        self.assertIn('scheduler_query squeue', submit_phase_block)
        self.assertIn('scheduler_query sacct', submit_phase_block)

        for state in (
            "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
            "NODE_FAIL", "DEADLINE", "REVOKED",
        ):
            self.assertIn(state, controller)
        self.assertIn('touch "$SERVICE_SESSION_ROOT/abort"', controller)
        self.assertIn("cancel_phase_jobs()", controller)
        self.assertIn("abort_phase()", controller)
        self.assertIn('scancel -M gpsc5 "$coordinator" || return 1', controller)
        cancel_block = controller[controller.index("cancel_phase_jobs()"):]
        self.assertLess(
            cancel_block.index('scancel -M gpsc5 "$coordinator"'),
            cancel_block.index('while IFS=$\'\\t\' read -r stage cluster job'),
        )
        self.assertIn('run_with_cleanup_deadline scancel', controller)
        self.assertIn('cooperative_deadline=$(($(date +%s) + 35))', controller)
        self.assertIn('fence_deadline=$((SIGNAL_CLEANUP_DEADLINE - 20))', controller)
        self.assertIn('coordinator_stopped=1', controller)
        self.assertIn('reservation_status" == "failed"', controller)
        self.assertIn('reservation_status" == "accepted"', controller)
        self.assertIn('-M "$cluster" "$job" || query_failed=1', controller)
        self.assertIn("service queue binding failed", controller)
        self.assertIn("a vision service stopped before phase binding", controller)
        self.assertNotIn("cancel_phase_jobs \"$experiment_root/job_ids.tsv\" \"$phase\" || true", controller)

    def test_queue_archives_granite_failure_attempt_metadata(self) -> None:
        queue = (FINAL / "gpu_task_queue.py").read_text(encoding="utf-8")
        self.assertIn('getattr(error, "model_requests", None)', queue)
        self.assertIn('getattr(error, "raw_summary_attempts", None)', queue)

    def test_direct_scale_binding_has_strict_identity(self) -> None:
        SESSION.validate_binding_identity(1, "scale")
        SESSION.validate_binding_identity(2, "scale")
        for generation, phase in ((0, "scale"), (1, "preflight"), (2, "preflight")):
            with self.assertRaises(ValueError):
                SESSION.validate_binding_identity(generation, phase)

    def test_direct_scale_binding_seals_live_services(self) -> None:
        with test_directory() as root:
            configuration = root / "configuration.json"
            configuration.write_text("{}", encoding="utf-8")
            services = [
                {
                    "slot": index,
                    "job_id": str(100 + index),
                    "generation": 1,
                    "gpu_uuid": f"GPU-{index}",
                    "model_kind": model_kind,
                    "model_id": model_id,
                }
                for index, model_kind in SESSION.SLOT_MODEL_KINDS.items()
                for model_id in (f"{model_kind}-id",)
            ]
            with mock.patch.object(
                SESSION, "validate_live_services", return_value=services
            ):
                binding = SESSION.publish_binding(
                    root,
                    1,
                    "scale",
                    root / "experiment",
                    root / "queue",
                    4,
                    "abc123",
                    configuration,
                )
            self.assertTrue(binding.is_file())
            value = SESSION.read_object(binding)
            self.assertEqual(
                value["expected_services"],
                [SESSION.canonical_service(item) for item in services],
            )
            with self.assertRaisesRegex(ValueError, "must increase"):
                SESSION.publish_binding(
                    root,
                    1,
                    "scale",
                    root / "experiment",
                    root / "queue",
                    4,
                    "abc123",
                    configuration,
                )
            with mock.patch.object(
                SESSION, "validate_live_services", return_value=services
            ):
                second = SESSION.publish_binding(
                    root,
                    2,
                    "scale",
                    root / "experiment",
                    root / "queue",
                    4,
                    "abc123",
                    configuration,
                )
            self.assertEqual(SESSION.read_object(second)["binding_generation"], 2)

    def test_replacement_service_is_counted_as_unbound(self) -> None:
        with test_directory() as root:
            configuration = root / "configuration.json"
            configuration.write_text("{}", encoding="utf-8")
            original = [
                {
                    "slot": slot,
                    "job_id": str(100 + slot),
                    "generation": 1,
                    "gpu_uuid": f"GPU-{slot}",
                    "model_kind": "granite",
                    "model_id": "granite-id",
                }
                for slot in range(2)
            ]
            self.assertEqual(SESSION.unbound_live_service_count(root), 0)
            with mock.patch.object(
                SESSION, "validate_live_services", return_value=original
            ):
                SESSION.publish_binding(
                    root, 1, "scale", root / "experiment", root / "queue",
                    4, "abc123", configuration,
                )
                self.assertEqual(SESSION.unbound_live_service_count(root), 0)
            replacement = {**original[1], "job_id": "205", "gpu_uuid": "GPU-9"}
            with mock.patch.object(
                SESSION, "validate_live_services",
                return_value=[original[0], replacement],
            ):
                self.assertEqual(SESSION.unbound_live_service_count(root), 1)
            with mock.patch.object(
                SESSION, "validate_live_services",
                side_effect=ValueError("no healthy services"),
            ):
                self.assertEqual(SESSION.unbound_live_service_count(root), 0)

    def test_controller_replaces_failed_services_before_aborting(self) -> None:
        controller = (
            ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh"
        ).read_text(encoding="utf-8")
        service = (
            ROOT / "slurm/scale-experiment/run_chandra_service.sh"
        ).read_text(encoding="utf-8")
        failure_block = controller[
            controller.index("service_failure()") :
            controller.index("recover_initial_submissions()")
        ]
        self.assertLess(
            failure_block.index('replace_service_slot "$slot" "$job" "$state" && continue'),
            failure_block.index("return 0"),
        )
        self.assertIn(
            'VISION_SERVICE_MAX_REPLACEMENTS="${VISION_SERVICE_MAX_REPLACEMENTS:-$VISION_GPU_COUNT}"',
            controller,
        )
        self.assertIn("SERVICE_REPLACEMENTS >= VISION_SERVICE_MAX_REPLACEMENTS", controller)
        self.assertIn('submit_service_slot "$slot" < /dev/null', controller)
        self.assertIn("replaced\\tslot-%s", controller)
        self.assertIn('python3 "$session_tool" unbound-count', controller)
        self.assertNotIn("bound_service_count < VISION_GPU_COUNT", controller)
        self.assertIn('split(":")[0] != sys.argv[3]', service)

    def test_controller_python_reads_only_exported_variables(self) -> None:
        controller = (
            ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh"
        ).read_text(encoding="utf-8")
        supplied_block = controller.split("for name in ", 1)[1].split("\ndo", 1)[0]
        supplied = set(supplied_block.replace("\\", " ").split())
        for name in set(re.findall(r'os\.environ\["([A-Z_]+)"\]', controller)):
            with self.subTest(name=name):
                self.assertTrue(
                    name in supplied or f"export {name}=" in controller,
                    f"{name} is read by embedded Python but never exported",
                )

    def test_scheduler_query_treats_departed_squeue_job_as_empty(self) -> None:
        controller = (
            ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh"
        ).read_text(encoding="utf-8")
        block = controller[
            controller.index("scheduler_query() {") :
            controller.index("cleanup() {")
        ]
        git_bash = Path("C:/Program Files/Git/bin/bash.exe")
        bash = str(git_bash) if git_bash.is_file() else shutil.which("bash")
        if bash is None:
            self.skipTest("bash is unavailable")
        with test_directory() as root:
            fake_bin = root / "bin"
            fake_bin.mkdir()
            for name, message in (
                ("squeue", "slurm_load_jobs error: Invalid job id specified"),
                ("sacct", "sacct unavailable"),
            ):
                command = fake_bin / name
                command.write_text(
                    f"#!/usr/bin/env bash\necho '{message}' >&2\nexit 1\n",
                    encoding="utf-8",
                    newline="\n",
                )
                command.chmod(0o755)
            script = (
                "set -euo pipefail\n"
                f"export PATH=\"$(cd '{fake_bin.as_posix()}' && pwd):$PATH\"\n"
                "SCHEDULER_QUERY_ATTEMPTS=5 SCHEDULER_QUERY_RETRY_SECONDS=0\n"
                "ACTIVE_COMMAND_TIMEOUT_SECONDS=10 SIGNAL_CLEANUP_DEADLINE=0\n"
                "sleep_with_cleanup_deadline() { :; }\n"
                + block
                + "result=\"$(scheduler_query squeue -h -j 1)\"; echo \"squeue=[$result]\"\n"
                "if scheduler_query sacct -j 1; then echo sacct=ok; else echo sacct=failed; fi\n"
            )
            completed = subprocess.run(
                [bash, "-c", script], capture_output=True, text=True, timeout=60
            )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("squeue=[]", completed.stdout)
        self.assertIn("sacct=failed", completed.stdout)
        self.assertNotIn("attempt 1/5 failed: slurm_load_jobs", completed.stderr)

    def test_coordinator_skips_settled_cpu_arrays(self) -> None:
        coordinator = (
            ROOT / "slurm/scale-experiment/run_multicluster_coordinator.sh"
        ).read_text(encoding="utf-8")
        block = coordinator[
            coordinator.index("reconcile_cpu_allocations()") :
            coordinator.index("recover_reserved_job_id()")
        ]
        self.assertLess(
            block.index('[[ ! -f "$settled_folder/$cluster-$job_id" ]] || continue'),
            block.index("reconcile-slurm"),
        )
        self.assertIn("grep -q '\"settled\": true'", block)

    def test_idle_gpu_release_is_bounded_and_rebinds_on_new_work(self) -> None:
        submitter = (
            ROOT / "slurm" / "scale-experiment" /
            "submit_chandra_streaming_pipeline.sh"
        ).read_text(encoding="utf-8")
        controller = (
            ROOT / "slurm" / "scale-experiment" /
            "run_chandra_streaming_controller.sh"
        ).read_text(encoding="utf-8")

        self.assertIn(
            'GPU_IDLE_RELEASE_SECONDS="${GPU_IDLE_RELEASE_SECONDS:-900}"',
            submitter,
        )
        self.assertIn("stop_service_jobs", controller)
        self.assertIn("production_complete == 0", controller)
        self.assertIn("pending_tasks == 0 && active_claims == 0", controller)
        self.assertIn("services_active == 0 && pending_tasks > 0", controller)
        self.assertIn("binding_generation=$((binding_generation + 1))", controller)
        self.assertIn("gpu-lifecycle.tsv", controller)
        self.assertIn("CHANDRA_MAX_SOURCE_PIXELS", submitter)
        self.assertIn("CHANDRA_MAX_INPUT_PIXELS", submitter)
        self.assertIn("CHANDRA_MAX_INPUT_EDGE", submitter)

        service = (
            ROOT / "slurm" / "scale-experiment" / "run_chandra_service.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("--enable-request-id-headers", service)

    def test_service_health_is_fresh_and_generation_matched(self) -> None:
        accepted = {
            "generation": 2,
            "status": "accepted",
            "port": 20_001,
            "server_pid": 123,
            "model_kind": "chandra",
        }
        healthy = {
            "service_generation": 2,
            "sampled_epoch": 100,
            "vllm_metrics_ok": True,
            "port": 20_001,
            "server_pid": 123,
            "model_kind": "chandra",
        }
        self.assertTrue(SESSION.service_is_current(accepted, healthy, 150, False))
        self.assertFalse(SESSION.service_is_current(accepted, healthy, 161, False))
        self.assertFalse(SESSION.service_is_current(accepted, healthy, 150, True))
        self.assertFalse(SESSION.service_is_current(accepted, {**healthy, "service_generation": 1}, 150, False))
        self.assertFalse(SESSION.service_is_current(accepted, {**healthy, "port": 20_002}, 150, False))
        self.assertFalse(SESSION.service_is_current(accepted, {**healthy, "server_pid": 124}, 150, False))
        self.assertFalse(SESSION.service_is_current(
            accepted, {**healthy, "model_kind": "granite"}, 150, False
        ))
        self.assertFalse(SESSION.service_is_current(
            {**accepted, "status": "failed"}, healthy, 150, False
        ))

    def test_live_services_match_session_model_ids(self) -> None:
        with test_directory() as root:
            SESSION.initialize(root, "chandra-id", "granite-id", "commit")
            for slot, model_kind in SESSION.SLOT_MODEL_KINDS.items():
                model_id = f"{model_kind}-id"
                accepted = {
                    "generation": 1,
                    "status": "accepted",
                    "slot": slot,
                    "job_id": str(100 + slot),
                    "gpu_uuid": f"gpu-{slot}",
                    "port": 20_000 + slot,
                    "server_pid": 200 + slot,
                    "model_kind": model_kind,
                    "model_id": model_id,
                }
                health = {
                    "service_generation": 1,
                    "sampled_epoch": 100,
                    "vllm_metrics_ok": True,
                    "port": 20_000 + slot,
                    "server_pid": 200 + slot,
                    "model_kind": model_kind,
                }
                SESSION.write_atomic(
                    root / "accepted" / f"slot-{slot}-generation-0001.json",
                    accepted,
                )
                SESSION.write_atomic(
                    root / "health" / f"slot-{slot}.json", health
                )

            self.assertEqual(len(SESSION.validate_live_services(root, 120)), 8)
            switched_path = root / "accepted" / "slot-0-generation-0002.json"
            switched = {
                **SESSION.read_object(
                    root / "accepted" / "slot-0-generation-0001.json"
                ),
                "generation": 2,
                "model_kind": "granite",
                "model_id": "granite-id",
                "server_pid": 300,
            }
            SESSION.write_atomic(switched_path, switched)
            SESSION.write_atomic(root / "health" / "slot-0.json", {
                "service_generation": 2,
                "sampled_epoch": 121,
                "vllm_metrics_ok": True,
                "port": 20_000,
                "server_pid": 300,
                "model_kind": "granite",
            })
            self.assertEqual(len(SESSION.validate_live_services(root, 125)), 8)
            granite_path = root / "accepted" / "slot-7-generation-0001.json"
            granite = SESSION.read_object(granite_path)
            granite["model_id"] = "wrong-granite-id"
            SESSION.write_atomic(granite_path, granite)
            with self.assertRaisesRegex(ValueError, "session model IDs"):
                SESSION.validate_live_services(root, 125)

    def test_health_sampler_and_shutdown_are_recoverable(self) -> None:
        service = (ROOT / "slurm/scale-experiment/run_chandra_service.sh").read_text()
        self.assertIn("ensure_health_sampler()", service)
        self.assertIn("ensure_health_sampler\n", service)
        self.assertIn('terminate_process "$worker_pid" 1 10', service)
        self.assertIn('kill -KILL -- "-$pid"', service)
        self.assertIn('health_payload = {**payload, "max_tokens": 16}', service)
        self.assertIn('"port": int(sys.argv[5])', service)
        self.assertIn('"server_pid": int(sys.argv[6])', service)
        self.assertIn('"model_kind": sys.argv[7]', service)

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
