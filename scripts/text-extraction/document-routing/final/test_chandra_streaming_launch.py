"""Static checks for the independently scheduled Chandra service pool."""

from __future__ import annotations

import importlib.util
import json
import shutil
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
    def test_preflight_accepts_v2_picture_artifacts(self) -> None:
        with test_directory() as root:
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
                "model_id": "chandra",
                "prompt_versions": [
                    "chandra-chart-csv-2", "chandra-chart-summary-1"
                ],
            }), encoding="utf-8")
            PREFLIGHT.validate_task_artifact(
                {"task_type": "chart", "output_folder": str(chart)},
                "chandra",
            )

            photo = root / "photo"
            photo.mkdir()
            (photo / "picture_summary.txt").write_text(
                "A person stands beside a sign.\n", encoding="utf-8"
            )
            (photo / "granite_metadata.json").write_text(json.dumps({
                "status": "success",
                "model_id": "chandra",
                "prompt_versions": ["chandra-photograph-2"],
            }), encoding="utf-8")
            record = {"task_type": "photograph", "output_folder": str(photo)}
            PREFLIGHT.validate_task_artifact(record, "chandra")
            (photo / "picture_summary.txt").write_text(
                "<p>A person stands beside a sign.</p>\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "plain text"):
                PREFLIGHT.validate_task_artifact(record, "chandra")
            (photo / "picture_summary.txt").write_text(
                "x" * 2_001, encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "exceeds"):
                PREFLIGHT.validate_task_artifact(record, "chandra")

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
        self.assertIn('port="$(select_service_port)"', service)
        self.assertNotIn("port=$((8000 + SERVICE_SLOT))", service)
        self.assertIn('"SLURM_JOB_ID"', service)
        self.assertNotIn("PORTS =", (FINAL / "service_session.py").read_text())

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
        self.assertIn("--max-num-seqs 2", service)
        self.assertIn("--max-num-batched-tokens 4096", service)
        self.assertIn(
            "--mm-processor-kwargs '{\"min_pixels\": 3136, "
            "\"max_pixels\": 6291456}'",
            service,
        )
        self.assertIn('"max_num_seqs": 2', submitter)
        self.assertIn('"max_num_batched_tokens": 4096', submitter)
        self.assertIn('"multimodal_pixel_bounds"', submitter)
        self.assertIn(
            "chandra_services\\tgpsc7\\ta100\\texternal\\t2", coordinator
        )
        self.assertNotIn(
            "chandra_services\\tgpsc7\\ta100\\texternal\\t4", coordinator
        )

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

    def test_initial_submissions_are_reserved_before_sbatch(self) -> None:
        submitter = (ROOT / "slurm/scale-experiment/submit_multicluster_experiment.sh").read_text()
        controller = (ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh").read_text()
        self.assertIn("initial_submission_reservations.tsv", submitter)
        preparation_reservation = "printf 'input_preparation\\tgpsc5\\t%s\\tsubmitting\\t-\\n'"
        self.assertLess(
            submitter.index(preparation_reservation),
            submitter.index('if ! preparation_submission="$(sbatch'),
        )
        cpu_reservation = "printf 'cpu\\t%s\\t%s\\tsubmitting\\t-\\n'"
        self.assertLess(submitter.index(cpu_reservation), submitter.index('if submission="$(sbatch'))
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
        self.assertIn("service_submission_reservations.tsv", controller)
        service_reservation = "printf 'chandra_service\\tgpsc7\\t%s\\tsubmitting\\t-\\n'"
        self.assertLess(
            controller.index(service_reservation),
            controller.index('sbatch --parsable --clusters=gpsc7'),
        )
        self.assertIn('preflight_gate.py" verify', controller)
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
        abort_block = controller[controller.index("abort_phase()") : controller.index("preflight_sha=")]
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
        post_restart = restart_block[restart_block.index("restart_server"):]
        self.assertIn("inference_probe_failures=0", post_restart)
        self.assertIn("last_inference_probe_epoch=0", post_restart)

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
        self.assertIn('setsid "$model_python" "$queue_tool" worker', service)
        self.assertNotIn('python3 "$queue_tool" worker', service)
        self.assertLess(
            service.index("from chandra.prompts import PROMPT_MAPPING"),
            service.index('setsid "$model_python" -m vllm.entrypoints.openai.api_server'),
        )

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
        self.assertIn('"model_revision": os.environ["CHANDRA_SERVICE_REVISION"]', service)
        self.assertIn('"model_path": os.environ["CHANDRA_SERVICE_MODEL_PATH"]', service)

    def test_controller_fails_fast_when_external_service_dies(self) -> None:
        controller = (ROOT / "slurm/scale-experiment/run_chandra_streaming_controller.sh").read_text()
        self.assertIn("service_failure()", controller)
        service_failure_block = controller[
            controller.index("service_failure()") :
            controller.index("recover_initial_submissions()")
        ]
        self.assertIn('if ! state="$(timeout --signal=KILL', service_failure_block)
        self.assertIn('sacct -M gpsc7', service_failure_block)
        self.assertIn("return 2", service_failure_block)
        self.assertIn('if [[ -z "$state" ]]', service_failure_block)
        self.assertIn("service_status=$?", controller)
        self.assertIn("service_status == 2", controller)
        self.assertIn("Chandra service accounting query failed", controller)
        submit_phase_block = controller[controller.index("submit_phase()"):]
        self.assertNotIn('timeout --signal=KILL "${ACTIVE_COMMAND_TIMEOUT_SECONDS}s" env', submit_phase_block)
        self.assertIn('setsid bash "$submitter" &', submit_phase_block)
        self.assertIn('ACTIVE_SUBMITTER_PID=$!', submit_phase_block)
        self.assertIn('wait "$ACTIVE_SUBMITTER_PID"', submit_phase_block)
        signal_block = controller[controller.index("handle_signal()") : controller.index("run_with_cleanup_deadline()")]
        self.assertIn('kill -TERM -- "-$ACTIVE_SUBMITTER_PID"', signal_block)
        self.assertIn('kill -KILL -- "-$ACTIVE_SUBMITTER_PID"', signal_block)
        self.assertIn('timeout --signal=KILL "${ACTIVE_COMMAND_TIMEOUT_SECONDS}s"', submit_phase_block)
        self.assertIn('python3 "$session_tool" bind', submit_phase_block)
        self.assertIn('"${ACTIVE_COMMAND_TIMEOUT_SECONDS}s" squeue', submit_phase_block)
        self.assertIn('sacct -M gpsc5', submit_phase_block)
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
        self.assertIn("a Chandra service stopped before scale binding", controller)
        self.assertNotIn("cancel_phase_jobs \"$experiment_root/job_ids.tsv\" \"$phase\" || true", controller)

    def test_scale_binding_has_strict_preflight_checks(self) -> None:
        SESSION.validate_binding_identity(1, "preflight")
        SESSION.validate_binding_identity(2, "scale")
        for generation, phase in ((1, "scale"), (2, "preflight")):
            with self.assertRaises(ValueError):
                SESSION.validate_binding_identity(generation, phase)

    def test_service_health_is_fresh_and_generation_matched(self) -> None:
        accepted = {
            "generation": 2,
            "status": "accepted",
            "port": 20_001,
            "server_pid": 123,
        }
        healthy = {
            "service_generation": 2,
            "sampled_epoch": 100,
            "vllm_metrics_ok": True,
            "port": 20_001,
            "server_pid": 123,
        }
        self.assertTrue(SESSION.service_is_current(accepted, healthy, 150, False))
        self.assertFalse(SESSION.service_is_current(accepted, healthy, 161, False))
        self.assertFalse(SESSION.service_is_current(accepted, healthy, 150, True))
        self.assertFalse(SESSION.service_is_current(accepted, {**healthy, "service_generation": 1}, 150, False))
        self.assertFalse(SESSION.service_is_current(accepted, {**healthy, "port": 20_002}, 150, False))
        self.assertFalse(SESSION.service_is_current(accepted, {**healthy, "server_pid": 124}, 150, False))
        self.assertFalse(SESSION.service_is_current(
            {**accepted, "status": "failed"}, healthy, 150, False
        ))

    def test_health_sampler_and_shutdown_are_recoverable(self) -> None:
        service = (ROOT / "slurm/scale-experiment/run_chandra_service.sh").read_text()
        self.assertIn("ensure_health_sampler()", service)
        self.assertIn("ensure_health_sampler\n", service)
        self.assertIn('terminate_process "$worker_pid" 1 10', service)
        self.assertIn('kill -KILL -- "-$pid"', service)
        self.assertIn('health_payload = {**payload, "max_tokens": 16}', service)
        self.assertIn('"port": int(sys.argv[5])', service)
        self.assertIn('"server_pid": int(sys.argv[6])', service)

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
