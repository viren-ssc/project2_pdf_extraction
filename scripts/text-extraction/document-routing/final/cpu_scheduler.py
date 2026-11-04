"""Work-conserving CPU dispatch over existing bounded durable authorities.

Local candidates are advisory. Only Admission.claim authorizes execution; P2
alone installs units. No new persistent state or document ownership is created.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time

from control_state import HistoricalUnitState
from lane_contract import numeric_lane_hint
from generation_plan import materialize_unit, next_planned_unit
from resource_admission import Admission, AdmissionBlocked, ResourcePaused
from unit_runner import _cpu_stage, _extract_jobs, document_stage
from work_units import LeaseHeld, list_units, owner_is_alive


class CPUScheduler:
    def __init__(self, root, protected, capacity_wait=0, units=None, emit=None, *, lane_hint=None):
        if not 0 <= capacity_wait <= 60:
            raise ValueError('capacity_wait must be between 0 and 60 seconds')
        self.root, self.protected = root, protected
        self.controller = Admission(root)
        self.capacity_wait = capacity_wait
        self.units = tuple(dict.fromkeys(units or ()))
        # Advisory only. Array allocations each have task rank zero, so prefer
        # their array ordinal. Separate arrays may supply an explicit ordinal.
        self.lane_identity = os.environ.get('OCR_LANE_ID')
        self.lane_hint = numeric_lane_hint(lane_hint)
        self.emit = emit or (lambda row: print(json.dumps(row), flush=True))
        self.lock = threading.Condition()
        self.stages = {}
        self.orders = {}
        self.cursors = {}
        self.attempted = {}
        self.assigned = set()
        self.deferred = set()
        self.producing = False
        self.detail = {}
        self.deadline = None
        self.totals = dict(extracted=0, failed=0, paused=0, busy=0, blocked=0)
        self.fatal = False

    def _selected(self, unit):
        if not self.units or unit.unit_id in self.units:
            return True
        marker = unit.folder/'.q3d-retry.json'
        return marker.exists() and json.loads(marker.read_text())['unit'] in self.units

    def _finish(self, name):
        stage = self.stages.pop(name)
        self.attempted.pop(name)
        self.orders.pop(name)
        self.cursors.pop(name)
        try:
            row = stage.finish()
        except (AdmissionBlocked, LeaseHeld):
            # cpu_done is advisory. Q3D may retire the unit before this local
            # pass ends; only durable compact authority permits omitting it.
            if not HistoricalUnitState(self.root, name).compact:
                raise
            row = dict(stage.counts)
        self.emit(dict(row, unit=name))
        for key in self.totals:
            self.totals[key] += row.get(key, 0)

    def _candidate(self, state):
        """Inspect only physical Q3D/open-window state, never logical history."""
        units = list_units(self.root)
        if units:
            start = self.lane_hint % len(units)
            units = units[start:] + units[:start]
        present = {unit.unit_id for unit in units}
        for name in list(self.stages):
            if name not in present and not any(n == name for n, _ in self.assigned):
                self._finish(name)
        visible = set()
        owners = {}
        for unit in units:
            name = unit.unit_id
            with HistoricalUnitState(self.root, name).read() as logical:
                if logical.compact or logical.committed() or not self._selected(unit):
                    continue
                visible.add(name)
                if name not in self.stages:
                    self.stages[name] = _cpu_stage(unit, self.protected, 0)
                    self.attempted[name] = set()
                    order = tuple(self.stages[name].plan)
                    if self.lane_hint:
                        order = tuple(sorted(order, key=lambda doc: hashlib.sha256(
                            f'{self.lane_hint}:{doc}'.encode()).digest()))
                    self.orders[name] = order
                    self.cursors[name] = 0
                stage = self.stages[name]
                states = unit.states()
            order = self.orders[name]
            for step in range(len(order)):
                index = (self.cursors[name] + step) % len(order)
                doc = order[index]
                if doc in self.attempted[name] or (name, doc) in self.assigned or (name, doc) in self.deferred:
                    continue
                current = states.get(doc, {})
                only=os.environ.get('OCR_ONLY_DOCUMENT')
                if only and doc!=only:continue
                route=os.environ.get('OCR_EXECUTION_CLASS','normal')
                if route!='long' and current.get('execution_route')=='long':continue
                if current.get('stage')=='deferred_execution' and os.environ.get('SLURM_JOB_ID') and current.get('deferred_job')==os.environ['SLURM_JOB_ID']:continue

                if document_stage(current) == 'extracted' or current.get('state') == 'complete':
                    self.attempted[name].add(doc)
                    continue
                claim = state['active'].get(doc, {}).get('claim')
                if claim:
                    owner = claim['owner']
                    if owner not in owners:
                        owners[owner] = owner_is_alive(owner)
                    if owners[owner]:
                        continue
                if doc not in state['active'] and len(state['active']) >= self.controller.cpu_admission_limit(state):
                    continue
                self.assigned.add((name, doc))
                # Advance on selection, including a subsequent lost claim race.
                # This changes preference, never authority or fallback access.
                self.cursors[name] = (index + 1) % len(order)
                return stage, doc
        # Retire advisory memory as the existing authorities retire physical work.
        # A live local job always retains its stage until its claim is released.
        for name in list(self.stages):
            if name not in visible and not any(n == name for n, _ in self.assigned):
                self._finish(name)
        return None

    def _release(self, stage, doc):
        with self.lock:
            name = stage.unit.unit_id
            self.assigned.remove((name, doc))
            # Capacity refusals remain eligible after downstream frees capacity;
            # extraction/inspection failures get only the existing one try/pass.
            if doc not in stage.dispatch_blocked:
                self.attempted[name].add(doc)
            else:
                self.deferred.add((name, doc))
            if stage.paused_detail:
                self.detail = stage.paused_detail[-1]
                self.fatal = self.detail.get('reason') not in ('inflight_high_water', 'active_work_budget')
            if doc not in stage.dispatch_blocked:
                self.lock.notify_all()

    def next_job(self):
        while True:
            with self.lock:
                if self.fatal:
                    return None
                state = self.controller.read_state()
                try:
                    self.controller.check_memory(state)
                except AdmissionBlocked as error:
                    self.detail = error.detail
                    if error.detail['reason'] in ('pipeline_integrity_fault','elastic_draining','elastic_generation_mismatch','elastic_ownership_mismatch'):
                        return None
                    self.deadline = None
                    self.lock.wait(timeout=.25)
                    self.deferred.clear()
                    continue
                candidate = self._candidate(state)
                if candidate:
                    stage, doc = candidate
                    self.detail = {}
                    return (stage.unit, doc, stage.prepare, stage.on_result,
                            lambda: self._release(stage, doc))
                # Selected documents may still be preparing their authoritative
                # claims outside this condition. Pace materialization against
                # those pending slots too; Admission remains the final authority.
                pending = sum(doc not in state['active'] for _, doc in self.assigned)
                free = len(state['active'])+pending < self.controller.cpu_admission_limit(state)
                # One producer per process. M/P2 and Q3B arbitrate other hosts.
                if free and not self.producing:
                    self.producing = True
                    produce = True
                else:
                    produce = False
                if not free:
                    self.detail = dict(state='admission_blocked', reason='active_work_budget',
                                       counter='active_documents', limit=state['limits']['max_active_documents'])
                if not produce:
                    if not self._wait():
                        return None
                    continue
            # No process-local selection lock across slow P2 preparation.
            unit = None
            try:
                unit = self._materialize_next(state)
            except (AdmissionBlocked, ResourcePaused) as error:
                unit = None
                with self.lock:
                    self.detail = error.detail
                    self.fatal = (isinstance(error, ResourcePaused) and
                                  error.detail.get('reason') not in ('inflight_high_water', 'active_work_budget'))
            finally:
                with self.lock:
                    self.producing = False
                    if unit is not None:
                        self.lock.notify_all()
            if unit is not None:
                continue
            with self.lock:
                if not self._wait():
                    return None

    def _materialize_next(self, state):
        # Skip only bounded contended candidates, not arbitrary generation history.
        skipped = set()
        window = state['limits']['max_open_units']
        for _ in range(window+1):
            if self.units:
                name = next((n for n in self.units if n not in skipped and
                             not HistoricalUnitState(self.root, n).compact and
                             not (self.root/'units'/n/'plan.jsonl.gz').exists()), None)
                # Pending intents may already have an installed plan after death.
                if name is None:
                    name = next((n for n in self.units if n not in skipped and
                                 state['units'].get(n, {}).get('materialization')), None)
            else:
                name = next_planned_unit(self.root, exclude=skipped)
                if name is None:
                    name = next((n for n, item in sorted(state['units'].items()) if
                                 n not in skipped and item.get('materialization')), None)
            if name is None:
                return None
            try:
                unit = materialize_unit(self.root, name, blocking=False)
                if unit is not None:
                    return unit
            except BlockingIOError:
                pass
            skipped.add(name)
        return None

    def _wait(self):
        if self.fatal:
            return False
        if self.deadline is None:
            self.deadline = time.monotonic()+self.capacity_wait
        if not self.assigned and not self.producing and time.monotonic() >= self.deadline:
            return False
        # Existing refill deadline owns process lifetime. While local CPU work is
        # alive, keep free slots ready for downstream releases with bounded sleep.
        timeout = 1 if self.assigned or self.producing else min(1, max(0, self.deadline-time.monotonic()))
        self.lock.wait(timeout=timeout)
        self.deferred.clear()
        return True

    def finish(self):
        for name in list(self.stages):
            self._finish(name)
        return dict(**self.totals, **self.detail)


def run_cpu_pool(root, protected, workers=4, capacity_wait=0, units=None, emit=None, *, lane_hint=None):
    from warc_sources import ensure_outside
    ensure_outside(root, protected)
    if workers < 1:
        raise ValueError('workers must be positive')
    scheduler = CPUScheduler(root, protected, capacity_wait, units, emit, lane_hint=lane_hint)
    _extract_jobs(scheduler.next_job, workers)
    return scheduler.finish()
