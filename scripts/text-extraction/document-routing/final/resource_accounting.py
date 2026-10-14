"""Bounded, durable accounting for concurrent artifact writers.

Lock order is scope -> admission -> control state. A scope is one PDF's
scratch, one unit's shared files/segments, or planning/publication staging.
256 permanent lock stripes bound inode/mutex growth independently of corpus
size. Collisions serialize only those scopes; never unlink a lock inode.

Under admission ownership, reserve an upper bound and fsync it BEFORE I/O.
Perform I/O and a scope-only physical census without admission ownership.
Then transfer the reservation to measured usage under admission ownership.
A killed writer leaves its upper bound charged. Only a subsequent holder of
the same scope lock may reconcile it; elapsed time never revokes ownership.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

KEYS = ('entries', 'logical_bytes', 'allocated_bytes')


def zero():
    return dict.fromkeys(KEYS, 0)


def pair():
    return {'processing': zero(), 'staging': zero()}


def scope_for(root, path):
    parts = path.absolute().relative_to(root).parts
    if parts[0] == 'scratch' and len(parts) >= 3:
        return ('document', parts[1], parts[2])
    if parts[0] in ('units', 'scratch') and len(parts) >= 2:
        return ('unit', parts[1])
    return ('system',)


def scope_lock(controller, scope):
    from control_state import record_lock
    stripe = int.from_bytes(hashlib.sha256(':'.join(scope).encode()).digest()[:2], 'big') % 256
    return record_lock(controller.root, f'.artifact-{stripe:03d}.lock')


def check_nested(path):
    from resource_admission import _local
    if getattr(_local, 'exclusive', False):
        return
    root, scope = _local.root, _local.scope
    candidate = scope_for(root, path)
    if candidate == scope:
        return
    # mkdir may create a document's shared parent. Its allocation is already
    # charged once per unit, plus the outer operation's missing-parent allowance.
    anchor = root/'scratch'/scope[1]/scope[2] if scope[0] == 'document' else None
    if anchor is not None and path.absolute() in anchor.parents:
        return
    raise ValueError('Nested artifact escapes its reserved accounting scope')


def measure(controller, state, scope):
    from resource_admission import census
    kind = scope[0]
    if kind == 'document':
        return census([controller.root/'scratch'/scope[1]/scope[2]])
    usage = pair()
    if kind == 'system':
        usage['staging'] = controller._system_staging(state)
    else:
        folder = controller.root/'units'/scope[1]
        usage['processing'] = census([folder])
        usage['staging'] = census([folder/'segments'])
        for key in KEYS:
            usage['processing'][key] -= usage['staging'][key]
        # The shared scratch parent can be created by any document writer.
        # Reserve its entry/allocation once per open unit, even before creation.
        usage['processing']['entries'] += 1
        usage['processing']['allocated_bytes'] += state['limits']['allocation_quantum']
    return usage


def record(controller, state, scope):
    from resource_admission import ResourcePaused
    if scope[0] == 'document':
        result = state['active'].get(scope[2])
        if result is None or result['unit_id'] != scope[1]:
            raise ResourcePaused('document_not_admitted', unit=scope[1], document=scope[2])
    elif scope[0] == 'unit':
        result = state['units'].get(scope[1])
        if result is None:
            raise ResourcePaused('unit_not_open', unit=scope[1])
    else:
        result = state.setdefault('accounting', {}).setdefault('system', {})
    if 'usage' not in result:
        result['usage'] = measure(controller, state, scope)
    return result


def pools(controller, state):
    usage = pair()
    scopes = [('system',)] + [('unit', unit) for unit in state['units']]
    for scope in scopes:
        measured = record(controller, state, scope)['usage']
        for pool in usage:
            for key in KEYS:
                usage[pool][key] += measured[pool][key]
    for doc, item in state['active'].items():
        measured = record(controller, state, ('document', item['unit_id'], doc))['usage']
        for key in KEYS:
            usage['processing'][key] += measured[key]
    return usage['processing'], usage['staging']


def _pool(scope, path, root):
    if scope[0] == 'system' or 'segments' in path.relative_to(root).parts:
        return 'staging'
    return 'processing'


def _guard(controller, scope):
    if scope[0] != 'system':
        from control_state import ControlState
        from work_units import LeaseHeld
        if ControlState(controller.root).get(scope[1]):
            raise LeaseHeld('Unit control state is compacted; use compact retry')


@contextmanager
def operation(controller, path, logical_bytes=0, entries=0, *, deleting=False, exclusive=False):
    from resource_admission import (_atomic, _local, AdmissionBlocked, ResourcePaused)
    scope = scope_for(controller.root, path)
    with scope_lock(controller, scope):
        # A prior operation may have died after persisting its reservation.
        # Scope ownership excludes its writer before any reservation is reduced.
        view = json.loads(controller.path.read_text())
        actual = measure(controller, view, scope)
        with controller.locked() as state:
            _guard(controller, scope)
            item = record(controller, state, scope)
            item['usage'] = actual
            item.pop('write_in_progress', None)
            limits = state['limits']
            if not deleting and logical_bytes > limits['max_artifact_bytes'] * max(entries, 1):
                raise ResourcePaused('oversized_artifact', bytes=logical_bytes, limit=limits['max_artifact_bytes'])
            missing = sum(not p.exists() for p in [path.parent, *path.parent.parents]
                          if p != controller.root and controller.root in p.parents)
            reserve_entries = 0 if deleting else entries + missing
            reserve_bytes = 0 if deleting else logical_bytes + reserve_entries * limits['allocation_quantum']
            pool = _pool(scope, path, controller.root)
            charged = item['usage'] if scope[0] == 'document' else item['usage'][pool]
            charged['entries'] += reserve_entries
            charged['allocated_bytes'] += reserve_bytes
            charged['logical_bytes'] += logical_bytes if not deleting else 0
            if not deleting:
                try:
                    controller._check_reservations(state, new_document=False)
                except AdmissionBlocked as error:
                    raise ResourcePaused('inflight_high_water', **{k:v for k,v in error.detail.items()
                                                               if k not in ('state', 'reason')}) from error
            item['write_in_progress'] = {'scope':list(scope), 'bytes':reserve_bytes, 'entries':reserve_entries}
            _atomic(controller.path, state)
        # The global lock has been released. The persisted upper bound covers
        # every byte/entry this operation may create, including atomic temps.
        def finish(state, measured):
            item = record(controller, state, scope)
            upper = item['usage']
            over = (any(measured[k] > upper[k] for k in ('entries','allocated_bytes'))
                    if scope[0] == 'document' else
                    any(measured[p][k] > upper[p][k] for p in upper for k in ('entries','allocated_bytes')))
            item['usage'] = measured
            item.pop('write_in_progress', None)
            if scope[0] == 'unit' and exclusive:
                # Whole-unit scratch deletion occurs only at terminal commit,
                # with admission ownership excluding new claims/writers.
                for doc, active in state['active'].items():
                    if active['unit_id'] == scope[1]:
                        active['usage'] = measure(controller, state, ('document', scope[1], doc))
            _atomic(controller.path, state)
            if over:
                raise ResourcePaused('allocation_allowance_exceeded', scope=list(scope), usage=measured)
        try:
            if exclusive:
                with controller.locked() as state:
                    _local.root, _local.limits = controller.root, limits
                    _local.scope, _local.exclusive = scope, True
                    try:
                        yield
                    finally:
                        _local.root = _local.limits = None
                        finish(state, measure(controller, state, scope))
            else:
                _local.root, _local.limits = controller.root, limits
                _local.scope, _local.exclusive = scope, False
                try:
                    yield
                finally:
                    _local.root = _local.limits = None
                    view = json.loads(controller.path.read_text())
                    measured = measure(controller, view, scope)
                    with controller.locked() as state:
                        finish(state, measured)
        finally:
            _local.root = _local.limits = None
            _local.scope = None
            _local.exclusive = False
