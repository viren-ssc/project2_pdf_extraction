"""Work-unit stages: CPU extraction, batched model inference, durable commit.

Each stage is idempotent and resumes from the unit journal:

* ``run_cpu``     materialize -> inspect -> extract -> append model task batch
* ``run_models``  process one model kind's batched tasks against an endpoint
* ``run_commit``  assemble -> validate -> Parquet/TAR segment -> verify ->
                  journal ``complete`` -> delete scratch; ``commit.json`` once
                  every document is terminal

The existing pipeline still expects one run folder per document, so the
document scratch folder is that folder; it is deleted after durable commit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
from worker_progress import update as progress_update, file_size
from execution_safety import PipelineContractError
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from typing import Any

from resource_admission import (Admission, AdmissionBlocked, ResourcePaused, artifact, artifact_limit, cleanup,
                                controlled_stage, fsync_directory, mutation, rename, mkdir as resource_mkdir)

from work_units import (
    DEFAULT_MAX_ATTEMPTS,
    LEASE_SECONDS,
    UnitLease,
    LeaseHeld,
    WorkUnit,
    append_jsonl,
    default_owner,
    read_jsonl,
    write_json,
)

FINAL = Path(__file__).resolve().parent
MAX_ENDPOINT_CONCURRENCY = 32
MODEL_KINDS = {"chandra": "chandra_tasks.jsonl", "granite": "picture_tasks.jsonl"}
DOCLING_PYTHON = os.environ.get(
    "S1_DOCLING_PYTHON", "/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-docling/bin/python"
)


def source_uri(source: dict[str, Any]) -> str:
    uri = f"{source['archive']}#offset={source['record_offset']}"
    return f"{uri}!{source['zip_member']}" if source.get("zip_member") else uri


def task_key(document_id: str, kind: str, task: dict[str, Any]) -> str:
    return f"{document_id}:{kind}:{task['page_number']}:{task.get('picture_number', 0)}"


def document_stage(entry: dict[str, Any] | None) -> str:
    return (entry or {}).get("stage", "") if (entry or {}).get("state") == "running" else ""


# ---------------------------------------------------------------------------
# CPU stage
# ---------------------------------------------------------------------------


def _materialize_and_inspect(unit: WorkUnit, document: dict[str, Any], protected: list[Path]) -> None:
    from inspection import run_inspection
    from warc_sources import SourceLimits, ensure_outside, materialize, materialize_file

    folder = unit.scratch / document["document_id"]
    ensure_outside(folder, protected)
    # Replay overwrites only preparation outputs; retain unrelated document state.
    resource_mkdir(folder, mode=0o700, parents=True, exist_ok=True)
    source = document["sources"][0]
    is_archive = source["archive"].endswith((".warc.gz", ".warc", ".arc.gz", ".arc"))
    limit = min(SourceLimits().max_payload_bytes, artifact_limit(folder / "source.pdf"))
    if int(source.get('size_bytes') or 0) > limit:
        raise ResourcePaused('oversized_document', document=document['document_id'], source_bytes=source['size_bytes'], limit=limit)
    with artifact(folder / 'source.pdf', limit * (2 if source.get('zip_member') else 1), entries=3):
        (materialize if is_archive else materialize_file)(source, folder / "source.pdf", SourceLimits(max_payload_bytes=limit))
    with (folder / "source.pdf").open("rb") as source_file:
        os.fsync(source_file.fileno())
    fsync_directory(folder)
    progress_update("inspecting")
    run_inspection(folder / "source.pdf", folder, unit.scratch)



def preparation_manifest(folder: Path, document_id: str) -> dict[str, Any]:
    """Validate prerequisites and bind their exact bytes to journal authority.

    Empty native text and an empty widgets list are valid. JSON objects/lists,
    page identities, and referenced native text must match the inspection schema.
    All paths must belong to this document, including historical references.
    """
    paths = [folder/'source.pdf', folder/'pymupdf_inspection.json',
             folder/'forms/native_widgets.json']
    details = json.loads(paths[1].read_text())
    widgets = json.loads(paths[2].read_text())
    if not isinstance(details, dict):
        raise PipelineContractError('inspection must be an object')
    count = details.get('page_count')
    pages = details.get('pages')
    if type(count) is not int or count < 1 or not isinstance(pages, list) or len(pages) != count:
        raise PipelineContractError('invalid inspection page schema')
    if type(details.get('document_is_scanned_candidate')) is not bool:
        raise PipelineContractError('invalid scanned flag')
    if not isinstance(widgets, list) or any(not isinstance(w, dict) for w in widgets):
        raise PipelineContractError('native widgets must be a list of objects')
    for widget in widgets:
        if type(widget.get('page_number')) is not int or not 1 <= widget['page_number'] <= count:
            raise PipelineContractError('invalid widget page number')
        if not isinstance(widget.get('bbox'), list) or len(widget['bbox']) != 4 or any(type(v) not in (int,float) for v in widget['bbox']):
            raise PipelineContractError('invalid widget bounding box')
    if details.get('widgets') != widgets or details.get('total_widgets') != len(widgets):
        raise PipelineContractError('inspection/widgets mismatch')
    for number, page in enumerate(pages, 1):
        if not isinstance(page, dict) or type(page.get('page_number')) is not int or page['page_number'] != number:
            raise PipelineContractError('invalid inspection page identity')
        expected = folder/'pages/native-text'/f'page_{number:03d}.txt'
        if not isinstance(page.get('native_text_file'), str) or Path(page['native_text_file']).resolve() != expected.resolve():
            raise PipelineContractError('invalid native text reference')
        expected.read_text(encoding='utf-8')
        paths.append(expected)
    hashes = {}
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()):
            raise PipelineContractError('preparation path escapes document')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        hashes[str(path.relative_to(folder))] = digest.hexdigest()
    if hashes['source.pdf'] != document_id:
        raise ValueError('source_hash_mismatch')
    return dict(version=1, document_id=document_id, files=hashes)


def reusable_preparation(entry: dict[str, Any] | None, folder: Path, doc: str) -> bool:
    # Historical running/inspected is durable only after run_inspection returned.
    # A newer preparing record invalidates that evidence before any replay write.
    if document_stage(entry) != 'inspected':
        return False
    try:
        manifest = preparation_manifest(folder, doc)
    except (OSError, ValueError, TypeError, KeyError):
        return False
    authority = entry.get('preparation')
    return authority == manifest if 'preparation' in entry else True

def _classify_cpu_error(error: BaseException, stage: str) -> str:
    if isinstance(error, PipelineContractError):
        return "resource_failure"
    if isinstance(error, MemoryError):
        return "resource_failure"
    if stage == "materialize":
        return "invalid_input" if "source_hash_mismatch" in str(error) or isinstance(error, (KeyError, ValueError)) else "transient_failure"
    if stage == "inspect":
        return "invalid_input"
    return "extraction_failure"


RESULT_PREFIX = "S1RESULT "
DOCLING_MIN_TIMEOUT = 600
DOCLING_SECONDS_PER_PAGE = 60


def _extract_jobs(next_job, workers: int, *, unit_jobs=True) -> None:
    """Independent slots; risky initialization/conversion has a disposable boundary."""
    from execution_safety import (HeavyGate, ExecutionDeferred, execution_plan, cost_class,
                                  run_isolated, enable_subreaper)
    from worker_progress import close as progress_close, dispatched_stage
    if workers < 1:raise ValueError('workers must be positive')
    enable_subreaper();gate=HeavyGate()

    def drive():
        previous_pid=None
        while True:
            job=next_job()
            if job is None:
                from resource_admission import _local
                process=getattr(_local,'legacy_extractor',None)
                if process is not None:
                    from execution_safety import terminate_forest
                    from worker_progress import process_sample
                    try:
                        process.stdin.close();process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        live=process_sample(process.pid);terminate_forest([(process.pid,live['process_start'])]);process.wait(timeout=3)
                    finally:
                        if process.stdout:process.stdout.close()
                        _local.legacy_extractor=None
                return
            unit,document_id,prepare,on_result,release=job
            try:
                with ExitStack() as ownership:
                    if prepare is not None and not prepare(document_id,ownership):continue
                    from resource_admission import _local
                    from lane_telemetry import observe
                    claim_token=getattr(_local,'claims',{}).get(document_id)
                    folder=unit.scratch/document_id
                    try:
                        if not unit_jobs and claim_token is None:
                            # Preserve the historical claimless helper protocol;
                            # every production dispatch has a claim token.
                            from execution_safety import legacy_result,allocation_deadline,terminate_forest
                            process=getattr(_local,'legacy_extractor',None)
                            if process is None or process.poll() is not None:
                                process=subprocess.Popen([DOCLING_PYTHON,str(Path(__file__).resolve()),'extract-worker','--scratch',str(unit.scratch)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,start_new_session=True)
                                _local.legacy_extractor=process
                            on_result(legacy_result(process,document_id,max(.01,allocation_deadline()[0]-time.time())))
                            continue
                        details=json.loads((folder/'pymupdf_inspection.json').read_text())
                        prior=unit.states().get(document_id,{})
                        plan=execution_plan(details,prior)
                        kind=cost_class(details,file_size(folder/'source.pdf'))
                        # Gate waiting owns only this document's claim, never a
                        # shared root/artifact/dataset lock.
                        def waiting(**fields):progress_update('waiting_for_heavy_capacity',**fields)
                        with gate.enter(kind,plan['deadline_epoch']-plan['required_seconds'],waiting) as entry:
                            # Recheck remaining allocation after queueing.
                            plan=execution_plan(details,prior)
                            progress_close();generation=uuid.uuid4().hex
                            process=subprocess.Popen(
                                [DOCLING_PYTHON,str(Path(__file__).resolve()),'extract-worker','--scratch',str(unit.scratch)],
                                stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,start_new_session=True,
                                env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OCR_DOCUMENT_GENERATION':generation})
                            gate.bind(entry['ticket'],process.pid)
                            observe('assignment',document_id,worker_pid=process.pid,worker_generation=generation)
                            payload=json.dumps(dict(doc=document_id,scratch=str(unit.scratch),claim_token=claim_token,
                                worker_generation=generation,effective_timeout=plan['effective_timeout'],
                                deadline_epoch=min(plan['deadline_epoch'],time.time()+plan['effective_timeout'])))
                            result=run_isolated(process,document_id,payload,plan['effective_timeout'],generation,on_cleanup_failure=gate.abort)
                            result['isolation']['replaces_pid']=previous_pid
                            previous_pid=process.pid
                            result['execution']=dict(plan,heavy_class=kind,heavy_wait_seconds=entry['wait_seconds'],
                                heavy_estimated_cost=entry['estimated_cost'],heavy_peak_active=gate.peak_active)
                            try:
                                local=os.environ.get('OCR_LOCAL_TELEMETRY')
                                row=json.loads((Path(local)/('worker-'+claim_token+'.json')).read_text()) if local and claim_token else {}
                                gate.observe_peak(kind,row.get('worker_peak_pss'))
                            except (OSError,ValueError,TypeError):pass
                        # Heavy resources are released before durable result I/O;
                        # an unrelated slow result cannot strand healthy slots.
                        dispatched_stage(claim_token,'model_task_creation' if result.get('ok') else 'result_persistence',process.pid,generation)
                        on_result(result)
                        dispatched_stage(claim_token,'finalizing',process.pid,generation)
                    except PipelineContractError as error:
                        on_result(dict(doc=document_id,ok=False,state='resource_failure',failure_category='PIPELINE_BUG',error=str(error),trace=traceback.format_exc()[-8000:]))
                    except ExecutionDeferred as error:
                        count=int(unit.states().get(document_id,{}).get('defer_count',0))+1
                        detail=dict(error.detail);detail['defer_count']=max(count,detail.get('defer_count',0))
                        detail['deferred_job']=os.environ.get('SLURM_JOB_ID','local')
                        unit.record(document_id,'execution_exhausted' if detail.get('execution_route')=='exhausted' else 'running',
                            stage='deferred_execution',**detail)
                        if detail.get('execution_route')=='long':
                            from long_execution import record_route
                            record_route(unit,document_id,detail)
            finally:release()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures=[executor.submit(drive) for _ in range(workers)]
        for future in futures:future.result()


def _extract(unit: WorkUnit, document_ids: list[str], workers: int,
             on_result: Any, prepare: Any = None) -> None:
    """Single-unit compatibility wrapper around the same persistent CPU slots."""
    if workers < 1:
        raise ValueError('workers must be positive')
    queue = iter(document_ids)
    lock = threading.Lock()
    def next_job():
        with lock:
            doc = next(queue, None)
        return None if doc is None else (unit, doc, prepare, on_result, lambda: None)
    if document_ids:
        _extract_jobs(next_job, min(workers, len(document_ids)), unit_jobs=False)


def extract_worker(scratch: Path) -> None:
    """Docling-env worker: extract each document ID read from stdin."""

    from pipeline import create_docling_converter, read_json, run_docling_extraction
    from forms import run_form_processing

    converters: dict[tuple[bool, int], Any] = {}
    documents_processed = 0
    for line in sys.stdin:
        value = line.strip()
        if not value:
            continue
        # Legacy single-unit callers may still send a bare document ID.
        job = json.loads(value) if value.startswith('{') else dict(doc=value, scratch=str(scratch))
        document_id = job['doc']
        from resource_admission import _local
        _local.claims = {document_id:job['claim_token']} if job.get('claim_token') else {}
        folder = Path(job['scratch']) / document_id
        started = time.perf_counter()
        from worker_progress import start as progress_start, close as progress_close
        progress_start(document_id, job.get('claim_token'), job.get('worker_generation'), sample=True)
        try:
            inspection = folder / "pymupdf_inspection.json"
            details = read_json(inspection)
            scanned = bool(details.get("document_is_scanned_candidate"))
            # Docling's timeout covers the whole document and silently drops
            # the remaining pages, so the budget must grow with page count.
            budget = DOCLING_MIN_TIMEOUT
            while budget < DOCLING_SECONDS_PER_PAGE * int(details.get("page_count") or 0):
                budget *= 2
            progress_update('docling_initializing',total_pages=details.get('page_count'),
                            scanned=scanned,source_bytes=file_size(folder/'source.pdf'),
                            docling_timeout_seconds=budget)
            if job.get('effective_timeout') is not None:
                remaining=job['deadline_epoch']-time.time()
                if remaining<=0:raise TimeoutError('document allocation deadline exhausted')
                budget=min(budget,max(1,int(job['effective_timeout'])),max(1,int(remaining)))
            if os.environ.get('OCR_EXECUTION_CLASS')=='long':
                from long_execution import record_execution_start
                scratch_path=Path(job['scratch'])
                record_execution_start(scratch_path.parent.parent,scratch_path.name,document_id,
                                       job.get('worker_generation') or str(os.getpid()))
            if (scanned, budget) not in converters:
                converters[(scanned, budget)] = create_docling_converter(["eng", "fra"], scanned, budget)
            progress_update(converter_cache_entries=len(converters),
                converter_cache_keys=[list(k) for k in sorted(converters)])
            run_docling_extraction(
                pdf_path=folder / "source.pdf", output_folder=folder, inspection_path=inspection,
                languages=["eng", "fra"], chandra_routing_mode="enabled", force_chandra_pages=set(),
                converter=converters[(scanned, budget)],
            )
            progress_update('form_extraction')
            run_form_processing(output_folder=folder)
            result = {"doc": document_id, "ok": True}
        except ResourcePaused as error:
            result = {"doc": document_id, "ok": False, "state": "resource_paused", "detail": error.detail}
        except MemoryError as error:
            result = {"doc": document_id, "ok": False, "state": "resource_failure", "failure_category":"RESOURCE_CONTENT_LIMIT", "execution_route":"long", "error": repr(error)}
        except Exception as error:
            from failure_policy import classify_failure
            result = dict(doc=document_id,ok=False,**classify_failure(error,'extraction'),trace=traceback.format_exc()[-8000:])
        result["seconds"] = round(time.perf_counter() - started, 3)
        documents_processed += 1
        progress_update('extraction_finished',worker_documents_processed=documents_processed,outcome=result.get('state','ok'))
        progress_close()
        print(RESULT_PREFIX + json.dumps(result), flush=True)


def append_model_tasks(unit: WorkUnit, document_ids: list[str]) -> dict[str, int]:
    """Copy each document's model tasks into one batch file per model kind."""

    counts = {}
    for kind, filename in MODEL_KINDS.items():
        batch = unit.folder / "models" / f"{kind}.tasks.jsonl"
        known = {entry["key"] for entry in read_jsonl(batch)}
        new = []
        for document_id in document_ids:
            for task in read_jsonl(unit.scratch / document_id / filename):
                key = task_key(document_id, kind, task)
                if key not in known:
                    new.append({"key": key, "doc": document_id, "task": task, "created_epoch": time.time()})
        append_jsonl(batch, new)
        if new:
            from capacity_observations import record as record_capacity
            record_capacity(unit.root,unit.unit_id,{kind:dict(tasks=new,results=[])})
        counts[kind] = len(new)
    return counts


def _cpu_stage(unit: WorkUnit, protected: list[Path], capacity_wait: float = 0):
    """The existing per-unit CPU behavior, shared by both dispatchers."""
    from types import SimpleNamespace
    if capacity_wait < 0 or capacity_wait > 60:
        raise ValueError('capacity_wait must be between 0 and 60 seconds')
    started = time.time(); controller = Admission(unit.root)
    from control_state import HistoricalUnitState
    with HistoricalUnitState(unit.root, unit.unit_id).read() as logical:
        plan = {} if logical.compact else {d['document_id']:d for d in unit.workable()}
    counts = {'extracted':0,'failed':0,'paused':0,'busy':0,'blocked':0}
    task_counts = {kind:0 for kind in MODEL_KINDS}
    summary_lock = threading.Lock()
    blocked_detail = []
    paused_detail = []
    dispatch_blocked = set()
    # One bounded wait budget for the whole invocation, not per pending PDF.
    wait_deadline = [None]
    started_event = [False]

    def pipeline_fault(doc,failure):
        detail=dict(state='resource_paused',reason='pipeline_integrity_fault',document=doc,unit=unit.unit_id,error=failure.get('error'))
        with controller.locked() as ledger:
            ledger['pipeline_fault']=dict(detail,category='PIPELINE_BUG',timestamp=time.time())
            from resource_admission import _atomic
            _atomic(controller.path,ledger)
        with summary_lock:paused_detail.append(detail)

    def prepare(doc, ownership):
        dispatch_blocked.discard(doc)
        document = plan[doc]
        if document.get('duplicate_of_unit'):
            unit.record(doc,'duplicate',duplicate_of_unit=document['duplicate_of_unit'])
            return False
        with HistoricalUnitState(unit.root, unit.unit_id).read() as logical:
            if logical.compact:
                return False
            current = unit.states().get(doc)
            if document_stage(current) == 'extracted':
                return False
        while True:
            try:
                ownership.enter_context(controller.claim(unit,document,'cpu_processing'))
                break
            except AdmissionBlocked as error:
                with summary_lock:
                    if wait_deadline[0] is None:
                        wait_deadline[0] = time.monotonic()+capacity_wait
                    deadline = wait_deadline[0]
                if time.monotonic() < deadline:
                    time.sleep(max(0,min(.25, deadline-time.monotonic()))); continue
                with summary_lock:
                    counts['blocked'] += 1; blocked_detail[:] = [error.detail]; dispatch_blocked.add(doc)
                return False
            except LeaseHeld:
                with summary_lock: counts['busy'] += 1
                return False
        with summary_lock:
            if not started_event[0]:
                unit.event('cpu_start',owner=os.environ.get('SLURM_JOB_ID'))
                started_event[0] = True
        # Recheck after ownership: another process may have completed CPU.
        current = unit.states().get(doc)
        if document_stage(current) == 'extracted' or current and current['state']=='complete':
            return False
        folder = unit.scratch/doc
        execution_history={key:current[key] for key in ('execution_route','defer_count','required_seconds','deferred_job','observed_stage_seconds','isolation','long_attempts') if current and key in current}
        try:
            if not reusable_preparation(current, folder, doc):
                progress_update('materializing')
                controller.transition(unit,doc,'materializing')
                unit.record(doc,'running',stage='preparing',preparation_version=1,**execution_history)
                _materialize_and_inspect(unit,document,protected)
                manifest = preparation_manifest(folder, doc)
                # Existing fsync-backed journal is the sole completion authority.
                unit.record(doc,'running',stage='inspected',preparation=manifest,**execution_history)
            controller.transition(unit,doc,'cpu_processing')
            return True
        except ResourcePaused as error:
            controller.pause(unit,{**error.detail,'document':doc})
            with summary_lock:
                counts['paused'] += 1; paused_detail.append(error.detail)
            return False
        except Exception as error:
            from failure_policy import classify_failure
            failure=classify_failure(error,'inspection')
            unit.record(doc,failure['state'],stage='inspect',error=failure['error'],failure_category=failure['failure_category'],trace=traceback.format_exc()[-8000:],failure_causes=failure.get('cause_chain'))
            if failure['failure_category']=='PIPELINE_BUG':pipeline_fault(doc,failure)
            with summary_lock: counts['failed'] += 1
            return False

    def on_result(result):
        doc = result['doc']
        if result.get('state') == 'resource_paused':
            controller.pause(unit,{**result['detail'],'document':doc})
            try: unit.record(doc,'resource_paused',stage='extract',detail=result['detail'])
            except ResourcePaused: pass
            with summary_lock:
                counts['paused'] += 1; paused_detail.append(result['detail'])
            return
        if not result['ok']:
            previous=unit.states().get(doc,{})
            route=result.get('execution_route') or ('long' if os.environ.get('OCR_EXECUTION_CLASS')=='long' else previous.get('execution_route'))
            result['execution_route']=route
            unit.record(doc,result['state'],stage='extract',error=result.get('error'),seconds=result.get('seconds'),
                        failure_category=result.get('failure_category'),failure_causes=result.get('cause_chain'),trace=result.get('trace'),execution_route=result.get('execution_route'),
                        isolation=result.get('isolation'),execution=result.get('execution'),
                        retry_exhausted=previous.get('failures',0)+1>=DEFAULT_MAX_ATTEMPTS,required_seconds=previous.get('required_seconds'),defer_count=previous.get('defer_count',0))
            if route=='long' and previous.get('failures',0)+1<DEFAULT_MAX_ATTEMPTS:
                from long_execution import record_route
                record_route(unit,doc,dict(execution_route='long',required_seconds=previous.get('required_seconds')))
            if result.get('failure_category')=='PIPELINE_BUG':pipeline_fault(doc,result)
            with summary_lock: counts['failed'] += 1
            return
        progress_update('model_task_creation')
        if unit.states().get(doc,{}).get('execution_route')=='long':
            from long_execution import remove_route
            remove_route(unit,doc)
        added_tasks = append_model_tasks(unit,[doc])
        with summary_lock:
            for kind,added in added_tasks.items(): task_counts[kind] += added
        unit.record(doc,'running',stage='extracted',seconds=result.get('seconds'),execution=result.get('execution'),isolation=result.get('isolation'))
        controller.transition(unit,doc,'waiting_models' if any(added_tasks.values()) else 'ready_to_commit')
        with summary_lock: counts['extracted'] += 1

    def finish():
        if started_event[0]:
            unit.event('cpu_done',**counts,model_tasks=task_counts,seconds=round(time.time()-started,1))
        result = {**counts,'model_tasks':task_counts}
        if blocked_detail: result.update(blocked_detail[-1])
        if paused_detail:
            detail = next((d for d in paused_detail if d.get('reason') not in
                           ('inflight_high_water','active_work_budget')), paused_detail[-1])
            result.update(detail)
        return result
    return SimpleNamespace(unit=unit, plan=plan, prepare=prepare, on_result=on_result,
                           finish=finish, counts=counts, blocked_detail=blocked_detail,
                           paused_detail=paused_detail, dispatch_blocked=dispatch_blocked)


@controlled_stage
def run_cpu(unit: WorkUnit, protected: list[Path], workers: int = 4,
            capacity_wait: float = 0) -> dict[str, Any]:
    """Single-unit entry point; claim and content semantics are shared unchanged."""
    if capacity_wait < 0 or capacity_wait > 60:
        raise ValueError('capacity_wait must be between 0 and 60 seconds')
    from generation_plan import materialize_unit
    try:
        materialize_unit(unit.root, unit.unit_id)
    except (AdmissionBlocked, ResourcePaused) as error:
        return error.detail
    stage = _cpu_stage(unit, protected, capacity_wait)
    _extract(unit, list(stage.plan), workers, stage.on_result, stage.prepare)
    return stage.finish()


# ---------------------------------------------------------------------------
# Model stage (runs in the model client environment)
# ---------------------------------------------------------------------------


def _model_results(unit: WorkUnit, kind: str) -> dict[str, dict[str, Any]]:
    latest = {}
    for entry in read_jsonl(unit.folder / "models" / f"{kind}.results.jsonl"):
        latest[entry["key"]] = entry
    return latest


def _run_chandra_task(item: dict[str, Any], endpoint: str, model_id: str) -> dict[str, Any]:
    import chandra_worker

    task = item["task"]
    run_folder = Path(task["source_run_folder"]).resolve()
    result = chandra_worker.process_task(task, {run_folder}, endpoint=endpoint, model_id=model_id,
                                         request_id_prefix=item["key"], previous_attempts=item.get("semantic_attempts"),
                                         on_attempt=item.get("on_semantic_attempt"))
    chandra_worker.write_result(task, result)
    from content_coverage import compact_model_evidence
    return {"status": result.get("status"), "error": result.get("error"),
            "evidence": compact_model_evidence(result, "chandra")}


def _run_granite_task(item: dict[str, Any], endpoint: str, model_id: str) -> dict[str, Any]:
    from common import detect_english_french_language, read_optional_text, write_json as write_run_json
    from vision import process_granite_endpoint_task, validate_granite_task

    task = validate_granite_task(item["task"], {Path(item["task"]["source_run_folder"]).resolve()})
    run_folder = Path(task["source_run_folder"])
    output = Path(task["output_folder"])
    detection = detect_english_french_language(read_optional_text(run_folder / "document.md") or "")
    metadata: dict[str, Any] = {}
    worker_attempts = []
    for attempt in range(1, DEFAULT_MAX_ATTEMPTS + 1):
        temporary = output.with_name(f".{output.name}.attempt")
        cleanup(temporary)
        try:
            metadata = process_granite_endpoint_task(
                {**task, "output_folder": str(temporary)}, run_folder / "picture_tasks.jsonl",
                "auto", detection, endpoint, model_id, temporary, request_id_prefix=f"{item['key']}:{attempt}",
            )
        except ValueError as error:
            metadata = {"status": "failed", "error": f"{type(error).__name__}: {error}",
                        **getattr(error, "component_evidence", {}),
                        "model_requests": getattr(error, "model_requests", []),
                        "output_warnings": getattr(error, "output_warnings", [])}
            raw_summaries = getattr(error, "raw_summary_attempts", [])
            metadata["description_failure_reason"] = metadata["error"]
            if raw_summaries:
                metadata["description_status"] = "invalid"
                metadata["rejected_description_excerpt"] = str(raw_summaries[-1])[:2000]
                metadata["rejected_description_characters"] = len(str(raw_summaries[-1]))
        from content_coverage import compact_model_evidence
        current_evidence = compact_model_evidence(metadata, "granite")
        worker_attempts.append({key: current_evidence.get(key) for key in (
            "execution_status", "error", "error_category", "request_count", "warnings")})
        if metadata.get("status") == "success" or attempt == DEFAULT_MAX_ATTEMPTS:
            break
    metadata["worker_attempt_count"] = len(worker_attempts)
    metadata["worker_attempts"] = worker_attempts
    resource_mkdir(temporary, parents=True, exist_ok=True)
    write_run_json(temporary / "granite_metadata.json", metadata)
    cleanup(output)
    rename(temporary, output)
    from content_coverage import compact_model_evidence
    return {"status": metadata.get("status"), "error": metadata.get("error"),
            "evidence": compact_model_evidence(metadata, "granite")}


@controlled_stage
def _model_stage(unit: WorkUnit, kind: str, endpoint: str, model_id: str,
                 retry_failed: bool = False):
    """Prepare advisory candidates; document claims still authorize execution."""

    retry_failed = retry_failed and kind != "chandra"
    runner = _run_chandra_task if kind == "chandra" else _run_granite_task
    from control_state import HistoricalUnitState
    logical = HistoricalUnitState(unit.root, unit.unit_id)
    with logical.read():
        if logical.compact:
            return {'processed':0,'failed':0,'transient':0}
        known = _model_results(unit,kind)
        done = _model_results(unit, kind)
        documents = {d['document_id']:d for d in unit.documents()}

    def unresolved(key: str, results) -> bool:
        result = results.get(key, {})
        return result.get("final") is not True or (retry_failed and result.get("status") != "success")

    results_path = unit.folder / "models" / f"{kind}.results.jsonl"
    lock = threading.Lock()
    lost = threading.Event()
    telemetry_last=[0.];telemetry_tasks={};telemetry_results={}
    telemetry_lock=threading.Lock()
    def flush_telemetry(force=False):
        with telemetry_lock:
            if not telemetry_tasks or not (force or time.time()-telemetry_last[0]>=15 or len(telemetry_tasks)>=64):return
            batch=dict(tasks=list(telemetry_tasks.values()),results=list(telemetry_results.values()))
            telemetry_tasks.clear();telemetry_results.clear();telemetry_last[0]=time.time()
        from capacity_observations import record as record_capacity
        record_capacity(unit.root,unit.unit_id,{kind:batch})
    counts = {"processed": 0, "failed": 0, "transient": 0}

    def process(item: dict[str, Any]) -> None:
        started = time.perf_counter()
        previous = done.get(item["key"], {})
        attempt = int(previous.get("attempt", 0)) + 1
        from model_services import ServiceLost, Endpoint
        import hashlib
        progress_path = unit.scratch/item['doc']/'model_progress'/(hashlib.sha256(item['key'].encode()).hexdigest()+'.json')
        def progress(attempts):
            entry = dict(key=item['key'], doc=item['doc'], attempt=attempt,
                         status='semantic_progress', final=False, semantic_progress_file=str(progress_path),
                         semantic_model_attempts=len(attempts), endpoint=str(endpoint),
                         endpoint_generation=getattr(endpoint, 'record', {}).get('generation'),
                         finished_epoch=time.time())
            try:
                write_json(progress_path, attempts)
                with lock:
                    append_jsonl(results_path, [entry]); done[item['key']] = entry
            except OSError as error:
                raise ResourcePaused('model_progress_durability', error=str(error)) from error
        try:
            if isinstance(endpoint, Endpoint) and not endpoint.valid():
                raise ServiceLost('Endpoint unavailable before task dispatch')
            try:
                semantic_attempts = (json.loads(progress_path.read_text()) if progress_path.exists()
                                     else previous.get('semantic_attempts', [])) if isinstance(endpoint, Endpoint) else []
                if not isinstance(semantic_attempts, list) or len(semantic_attempts) > 2 or any(not isinstance(a, dict) for a in semantic_attempts):
                    raise ValueError('Invalid durable semantic-attempt checkpoint')
            except (OSError, ValueError) as error:
                raise ResourcePaused('semantic_progress_corrupt', error=str(error)) from error
            work = dict(item, semantic_attempts=semantic_attempts,
                        on_semantic_attempt=progress) if isinstance(endpoint, Endpoint) else item
            outcome = runner(work, endpoint, model_id)
            final = True
        except ServiceLost as error:
            partial = done.get(item['key'], previous)
            outcome = dict(status='infrastructure_retry', error=str(error),
                           semantic_progress_file=str(progress_path),
                           semantic_model_attempts=partial.get('semantic_model_attempts', 0),
                           transport_failures=previous.get('transport_failures', 0)+1,
                           endpoint_generation=getattr(endpoint, 'record', {}).get('generation'))
            attempt = int(previous.get('attempt', 0))
            final = False
            lost.set()
            counts['infrastructure_retries'] = counts.get('infrastructure_retries', 0)+1
            if isinstance(endpoint, Endpoint): Admission(unit.root).endpoint_lost(endpoint)
        except Exception as error:
            from content_coverage import compact_model_evidence
            outcome = {"status": "failed" if kind == "chandra" else "transient_failure",
                       "error": f"{type(error).__name__}: {error}"}
            outcome["evidence"] = compact_model_evidence({**outcome,
                "model_requests": getattr(error, "model_requests", []),
                "output_warnings": getattr(error, "output_warnings", []),
                **getattr(error, "component_evidence", {})}, kind)
            final = kind == "chandra" or attempt - int(previous.get("retry_base", 0)) >= DEFAULT_MAX_ATTEMPTS
        entry = {"key": item["key"], "doc": item["doc"], "attempt": attempt, "final": final,
                 "seconds": round(time.perf_counter() - started, 3),
                 "endpoint": endpoint, "owner": default_owner(),
                 "started_epoch": time.time() - (time.perf_counter() - started),
                 "finished_epoch": time.time(),
                 "task_wait_seconds": (round(time.time()-float(item["created_epoch"])-(time.perf_counter()-started),3)
                                       if item.get("created_epoch") else None), **outcome}
        if isinstance(endpoint, Endpoint):
            entry['endpoint_generation'] = endpoint.record['generation']
            entry.setdefault('transport_failures', previous.get('transport_failures', 0))
            if final and kind == 'chandra':
                entry['semantic_model_attempts'] = outcome.get('evidence', {}).get('attempt_count', 0)
        if previous.get("final") is True:
            entry["retry_base"] = attempt - 1
        elif "retry_base" in previous:
            entry["retry_base"] = previous["retry_base"]
        with lock:
            append_jsonl(results_path, [entry])
            done[item["key"]] = entry
            counts["processed"] += 1
            counts["failed"] += outcome.get("status") not in ("success", "infrastructure_retry")
            counts["transient"] += not final
        # Advisory batching must not reacquire another task's durable-write
        # lock: a blocked result must not delay a peer's claim transition.
        with telemetry_lock:
            telemetry_tasks[item['key']]=item;telemetry_results[item['key']]=entry
        flush_telemetry()
        if final and isinstance(endpoint, Endpoint) and progress_path.exists():
            with mutation(progress_path):
                progress_path.unlink(missing_ok=True)
                fsync_directory(progress_path.parent)
        if isinstance(endpoint, Endpoint):
            from model_services import event
            event(endpoint.folder.parent.parent, 'task_model_result', kind=kind, key=item['key'],
                  final=final, status=entry['status'], generation=endpoint.record['generation'],
                  semantic_model_attempts=entry.get('semantic_model_attempts'),
                  transport_failures=entry.get('transport_failures', 0))

    @controlled_stage
    def process_document(unit, pair):
        doc, batch = pair
        # Completed/released documents never resurrect from historical tasks.
        with HistoricalUnitState(unit.root, unit.unit_id).read() as current_unit:
            if current_unit.compact or unit.states().get(doc,{}).get('state') == 'complete':
                return True
        try:
            with Admission(unit.root).claim(unit,documents[doc],'model_running',
                                            model_kind=kind,endpoint=endpoint):
                # The claim, not the initial task snapshot, is final-result
                # authority. Another endpoint may have completed this PDF while
                # we were choosing it. Never repeat an already final task.
                claim_started = time.time()
                current = _model_results(unit, kind)
                for item in batch:
                    previous = current.get(item['key'], {})
                    if previous.get('final') is True:
                        original = known.get(item['key'], {})
                        if (not retry_failed or previous.get('status') == 'success' or
                                previous.get('attempt') != original.get('attempt')):
                            continue
                    done[item['key']] = previous
                    if lost.is_set(): break
                    process(item)
                    current[item['key']] = done[item['key']]

                flush_telemetry(force=True)
                all_final = all(
                    _model_results(unit,k).get(task['key'],{}).get('final') is True
                    for k in MODEL_KINDS for task in read_jsonl(unit.folder/'models'/f'{k}.tasks.jsonl')
                    if task['doc']==doc)
                phase = 'ready_to_commit' if all_final else 'waiting_models'
                from model_services import Endpoint
                if isinstance(endpoint, Endpoint):
                    Admission(unit.root).transition(unit, doc, phase, model_kind=kind,
                        model_finals=sum(done.get(t['key'], {}).get('final') is True and
                                         done.get(t['key'], {}).get('finished_epoch', 0) >= claim_started for t in batch))
                else:
                    Admission(unit.root).transition(unit, doc, phase)
            return True
        except AdmissionBlocked as error:
            if error.detail.get('reason') == 'unit_compacted':
                return True
            raise
        except LeaseHeld:
            return False
    seen = set()

    def candidates():
        if lost.is_set(): return {}
        # Advisory skip avoids repeatedly contending for the first owned
        # PDF. Liveness queries stay outside global admission ownership;
        # claim() still arbitrates every race and is final authority.
        from work_units import owner_is_alive
        active = json.loads((unit.root/'admission.json').read_text())['active']
        owners = {}
        busy = set()
        for doc, state in active.items():
            holder = state.get('claim')
            if state['unit_id'] != unit.unit_id or not holder:
                continue
            owner = holder['owner']
            if owner not in owners:
                owners[owner] = owner_is_alive(owner)
            if owners[owner]:
                busy.add(doc)
        with HistoricalUnitState(unit.root, unit.unit_id).read() as current_unit:
            if current_unit.compact:
                return {}
            latest = _model_results(unit, kind)
            groups = {}
            for item in read_jsonl(unit.folder/'models'/f'{kind}.tasks.jsonl'):
                if item['doc'] not in busy and item['key'] not in seen and unresolved(item['key'], latest):
                    groups.setdefault(item['doc'],[]).append(item)
        return groups

    return counts, candidates, process_document, seen


def run_model_pool(units, kind: str, endpoint: str, model_id: str, concurrency: int = 1,
                   retry_failed: bool = False, *, on_result=None):
    """Bounded endpoint pool across a fixed or refreshed materialized window.

    A callable selector refreshes eligible physical units while requests run.
    Its result callback streams retired-unit counts, so advisory state stays
    bounded by the current window plus at most N draining document Futures.
    Claims and fresh durable-final checks remain the execution authority.
    """
    if kind not in MODEL_KINDS or not 1 <= concurrency <= MAX_ENDPOINT_CONCURRENCY:
        raise ValueError(f'Expected a supported model kind and concurrency 1..{MAX_ENDPOINT_CONCURRENCY}')
    dynamic = callable(units)
    if dynamic and on_result is None:
        raise ValueError('A refreshed model window requires a result callback')
    fixed = None if dynamic else tuple(units)
    select = units if dynamic else lambda: fixed
    stages = {}
    results = {}
    running = {}
    halt = False

    def fault(result):
        return (result.get('state') == 'resource_paused' and
                result.get('reason') not in ('inflight_high_water', 'active_work_budget'))

    def refresh():
        nonlocal halt
        window = {(unit.root, unit.unit_id): unit for unit in select()}
        owned = {key for key, _, _ in running.values()}
        for key in list(results):
            if key not in window and key not in owned:
                unit, counts = results.pop(key)
                stages.pop(key, None)
                on_result(unit, counts)
        for key, unit in window.items():
            if key in results or halt:
                continue
            stage = _model_stage(unit, kind, endpoint, model_id, retry_failed)
            if isinstance(stage, dict):
                results[key] = unit, stage
                halt |= fault(stage)
            else:
                counts, candidates, process_document, seen = stage
                stages[key] = dict(unit=unit, counts=counts, candidates=candidates,
                                   process=process_document, seen=seen, stopped=False)
                results[key] = unit, counts

    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix='model-endpoint') as executor:
        while True:
            from model_services import Endpoint
            if isinstance(endpoint, Endpoint) and not endpoint.valid(): halt = True
            if not halt and len(running) < concurrency:
                refresh()
            for key, stage in stages.items():
                if halt or len(running) >= concurrency:
                    break
                if stage['stopped']:
                    continue
                for doc, batch in stage['candidates']().items():
                    if len(running) >= concurrency:
                        break
                    if any(active == key and active_doc == doc
                           for active, _, active_doc in running.values()):
                        continue
                    keys = {item['key'] for item in batch}
                    stage['seen'].update(keys)
                    future = executor.submit(stage['process'], stage['unit'], (doc, batch))
                    running[future] = key, keys, doc
            if not running:
                break
            finished, _ = wait(running, timeout=.1, return_when=FIRST_COMPLETED)
            for future in finished:
                key, keys, _ = running.pop(future)
                stage = stages[key]
                processed = future.result()
                if isinstance(processed, dict):
                    stage['counts'].update(processed)
                    stage['stopped'] = True
                    halt |= fault(processed)
                elif not processed and running:
                    stage['seen'].difference_update(keys)
    if on_result is not None:
        for unit, counts in results.values():
            on_result(unit, counts)
    return list(results.values())


def run_models(unit: WorkUnit, kind: str, endpoint: str, model_id: str, concurrency: int = 1,
               retry_failed: bool = False) -> dict[str, int]:
    """Single-unit API using the same endpoint pool and durable authorities."""
    return run_model_pool([unit], kind, endpoint, model_id, concurrency, retry_failed)[0][1]


# ---------------------------------------------------------------------------
# Commit stage
# ---------------------------------------------------------------------------


def _ready_for_commit(document_id: str, tasks: dict[str, set[str]],
                      results: dict[str, dict[str, Any]]) -> bool:
    return all(results.get(key, {}).get("final") is True for key in tasks.get(document_id, ()))


def _reconcile_segments(unit: WorkUnit, states: dict[str, dict[str, Any]]) -> set[str]:
    """Journal documents that are in a verified segment but not yet complete."""

    from dataset_output import verify_documents

    recorded: set[str] = set()
    controller = Admission(unit.root)
    plan = {d['document_id']:d for d in unit.documents()}
    # A vanished scratch tree may still need its interrupted deletion settled.
    unfinished = {doc for doc, item in controller.read_state()['active'].items()
                  if item.get('write_in_progress')}
    for manifest_path in sorted((unit.folder/'segments').glob('seg-*.json')):
        manifest = json.loads(manifest_path.read_text())
        recorded.update(manifest.get('duplicate_ids',[]))
        for doc in manifest['document_ids']:
            # Published historical segments may no longer have data files.
            if (states.get(doc,{}).get('state')=='complete' and
                    not (unit.scratch/doc).exists() and doc not in unfinished):
                controller.release(unit,doc)
                continue
            try:
                with controller.claim(unit,plan[doc],'committing'):
                    verify_documents(unit.folder/'segments'/manifest['documents_file'],manifest['document_ids'])
                    if states.get(doc,{}).get('state')!='complete':
                        unit.record(doc,'complete',segment=manifest['segment'],recovered=True)
                    cleanup(unit.scratch/doc)
                    controller.release(unit,doc)
            except LeaseHeld:
                continue
    return recorded


@controlled_stage
def run_commit(unit: WorkUnit, segment_size: int = 100) -> dict[str, Any]:
    """Durably commit every document whose extraction and model results are ready."""

    from document_assembly import assemble_document, validate_document
    from dataset_output import attach_assets, document_row, write_segment

    started = time.time()
    with unit.lease():
        plan = {document["document_id"]: document for document in unit.documents()}
        states = unit.states()
        provenance_done = _reconcile_segments(unit, states)
        states = unit.states()
        tasks: dict[str, set[str]] = {}
        results: dict[str, dict[str, Any]] = {}
        for kind in MODEL_KINDS:
            for item in read_jsonl(unit.folder / "models" / f"{kind}.tasks.jsonl"):
                tasks.setdefault(item["doc"], set()).add(item["key"])
            results.update(_model_results(unit, kind))
        ready = [doc for doc, entry in states.items()
                 if document_stage(entry) == "extracted" and _ready_for_commit(doc, tasks, results)]
        duplicates = [doc for doc, entry in states.items()
                      if entry["state"] == "duplicate" and doc not in provenance_done]
        # Numbers must never repeat: published segments keep their manifests,
        # and a reopened unit remembers its earlier commit in commit.prev.json.
        used = [int(path.stem.split("-")[1]) for path in (unit.folder / "segments").glob("seg-*.json")]
        previous = unit.folder / "commit.prev.json"
        if previous.exists():
            used += [int(s["segment"].split("-")[1]) for s in json.loads(previous.read_text())["segments"]]
        segment_number = max(used, default=-1) + 1
        committed = failed = 0
        batches = [ready[index:index + segment_size] for index in range(0, len(ready), segment_size)] or ([[]] if duplicates else [])
        for batch_index, batch in enumerate(batches):
            with ExitStack() as ownership:
                name = f"seg-{segment_number:05d}"
                rows, members, provenance_rows, ok_ids = [], {}, [], []
                for document_id in batch:
                    try:
                        ownership.enter_context(Admission(unit.root).claim(unit,plan[document_id],'committing'))
                    except LeaseHeld:
                        continue
                    folder = unit.scratch / document_id
                    sources = plan[document_id]["sources"]
                    try:
                        document = assemble_document(folder, source_occurrence_path=source_uri(sources[0]),
                                                     model_results={key: results[key] for key in tasks.get(document_id, set())})
                        validate_document(document)
                        if document["document_id"] != document_id:
                            raise ValueError(f"document_id {document['document_id']} differs from planned hash")
                        if document["assembly"]["status"] == "failed":
                            raise ValueError("assembly failed: " + ", ".join(document["assembly"]["fatal_errors"]))
                        document["source_occurrences"] = [{"path": source_uri(source)} for source in sources]
                        assets = attach_assets(document, folder, f"{unit.unit_id}/{name}.tar", members)
                    except Exception as error:
                        unit.record(document_id, "validation_failure", stage="commit", error=f"{type(error).__name__}: {error}",
                                    trace=traceback.format_exc()[-2000:])
                        failed += 1
                        continue
                    rows.append(document_row(document, sources, assets, unit.unit_id))
                    provenance_rows.extend({"document_id": document_id, "work_unit": unit.unit_id, "duplicate": False,
                                            **source} for source in sources)
                    ok_ids.append(document_id)
                segment_duplicates = duplicates if batch_index == 0 else []
                for document_id in segment_duplicates:
                    provenance_rows.extend({"document_id": document_id, "work_unit": unit.unit_id, "duplicate": True,
                                            **source} for source in plan[document_id]["sources"])
                if not ok_ids and not segment_duplicates:
                    continue
                manifest = write_segment(unit.folder / "segments", name, rows, members, provenance_rows)
                manifest["duplicate_ids"] = segment_duplicates
                write_json(unit.folder / "segments" / f"{name}.json", manifest)
                unit.record_many((doc, "complete", {"segment": name, "assembly_status": row["assembly_status"]})
                                 for doc, row in zip(ok_ids, rows))
                for document_id in ok_ids:
                    cleanup(unit.scratch / document_id)
                    Admission(unit.root).release(unit,document_id)
                committed += len(ok_ids)
                segment_number += 1
        summary = unit.summary()
        nonterminal = {state: count for state, count in summary.items()
                       if state in ("pending", "running", "resource_paused", "transient_failure", "resource_failure")}
        if not unit.workable() and not unit.is_committed() and not Admission(unit.root).has_claims(unit):
            _write_commit(unit, plan)
        unit.event("commit_pass", committed=committed, failed=failed, seconds=round(time.time() - started, 1),
                   nonterminal=nonterminal)
    return {"committed": committed, "validation_failures": failed, "summary": summary}


def _write_commit(unit: WorkUnit, plan: dict[str, dict[str, Any]]) -> None:
    states = unit.states()
    segments = [json.loads(path.read_text()) for path in sorted((unit.folder / "segments").glob("seg-*.json"))]
    failures = [{"document_id": doc, "state": entry["state"], "error": entry.get("error"),
                 "sources": plan[doc]["sources"]}
                for doc, entry in sorted(states.items()) if entry["state"] not in ("complete", "duplicate")]
    commit = {
        "unit": unit.unit_id,
        "documents": len(plan),
        "states": unit.summary(),
        "segments": [{key: segment[key] for key in ("segment", "documents_file", "tar_file", "provenance_file",
                                                     "document_ids", "duplicate_ids", "asset_index")}
                     for segment in segments],
        "failures": failures,
        "committed_epoch": int(time.time()),
    }
    payload = (json.dumps(commit,indent=1,ensure_ascii=False)+'\n').encode()
    # The run lock closes the finalization/new-document-claim race. The outer
    # artifact reserves the exact commit bytes before nested atomic writing.
    with artifact(unit.folder/'commit.json',len(payload),exclusive=True):
        state = json.loads((unit.root/'admission.json').read_text())
        if unit.workable() or any(x['unit_id']==unit.unit_id and (x.get('claim') or x.get('write_in_progress')) for x in state['active'].values()):
            return
        write_json(unit.folder/'commit.json',commit)
        cleanup(unit.scratch)
    Admission(unit.root).release_terminal(unit)
    from control_state import ControlState
    ControlState(unit.root).mark_terminal(unit.unit_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    worker = sub.add_parser("extract-worker")
    worker.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "extract-worker":
        extract_worker(args.scratch)


if __name__ == "__main__":
    main()
