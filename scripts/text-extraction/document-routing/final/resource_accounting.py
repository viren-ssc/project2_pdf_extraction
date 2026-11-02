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
import os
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


def unit_usage(folder):
    """Partition each observed entry once; never subtract separately timed scans.

    GPFS st_blocks can change without a logical-size change (preallocation and
    release). Two complete/subtree censuses therefore do not form one snapshot.
    A staging allocation decrease must never become phantom processing usage.
    The existing scope lock, physical byte checks and durable bounds still apply.
    """
    import stat
    usage = pair()
    pending = [(Path(folder), 'processing')]
    while pending:
        path, pool = pending.pop()
        try:
            info = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode):
            raise ValueError(f'Charged tree is a symlink: {path}')
        counts = usage[pool]
        counts['entries'] += 1
        counts['allocated_bytes'] += info.st_blocks * 512
        if stat.S_ISREG(info.st_mode):
            counts['logical_bytes'] += info.st_size
        elif stat.S_ISDIR(info.st_mode):
            with os.scandir(path) as children:
                for child in children:
                    target = 'staging' if pool == 'staging' or Path(child.path) == Path(folder)/'segments' else 'processing'
                    pending.append((Path(child.path), target))
    return usage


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
        usage = unit_usage(folder)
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
    # Independent durable locator tickets must survive every system census.
    # A ticket is retired only by its materializer after SQLite commit/cleanup.
    for item in state['units'].values():
        reserved = item.get('materialization', {}).get('locator_reservation', {})
        for key in KEYS:
            usage['staging'][key] += reserved.get(key, 0)
    for doc, item in state['active'].items():
        measured = record(controller, state, ('document', item['unit_id'], doc))['usage']
        for key in KEYS:
            usage['processing'][key] += measured[key]
    return usage['processing'], usage['staging']


def _pool(scope, path, root):
    if scope[0] == 'system' or 'segments' in path.relative_to(root).parts:
        return 'staging'
    return 'processing'


def _guard(controller, scope, state):
    # Caller owns admission. Compaction cannot seal a unit with any active
    # document reservation, and admission refuses already compacted units.
    # This coherent reservation is therefore sufficient authority for its
    # document or shared-unit writer; do not wait under admission on unrelated
    # control-state readers. Scopes without that reservation still check
    # historical authority, including a crash after the compact DB commit.
    if ((scope[0] == 'document' and
            state['active'].get(scope[2], {}).get('unit_id') == scope[1]) or
            (scope[0] == 'unit' and any(item['unit_id'] == scope[1]
                                      for item in state['active'].values()))):
        return
    if scope[0] != 'system':
        from control_state import ControlState
        from work_units import LeaseHeld
        if ControlState(controller.root).get(scope[1]):
            raise LeaseHeld('Unit control state is compacted; use compact retry')


def dirty_file(handle):
    """Keep stream capacity charged until GPFS allocation is durable.

    A nested encoder can close its own handle before outer reconciliation.
    Duplicate once per inode, batching nested row-group encoder callbacks.
    """
    from resource_admission import _local
    dirty = getattr(_local, 'dirty_files', None)
    if dirty is not None:
        info = os.fstat(handle.fileno())
        key = info.st_dev, info.st_ino
        if key not in dirty:
            dirty[key] = os.dup(handle.fileno())


def sync_dirty_files():
    from resource_admission import _local
    dirty = getattr(_local, 'dirty_files', {})
    try:
        for fd in dirty.values():
            os.fsync(fd)
    except OSError as error:
        from resource_admission import ResourcePaused
        raise ResourcePaused('durability_incomplete', scope=list(_local.scope),
                             error=str(error)) from error
    finally:
        for fd in dirty.values():
            os.close(fd)
        _local.dirty_files = {}


def recover_pending(controller, view, scope):
    """Flush a dead writer's scope before trusting st_blocks on GPFS.

    Scope ownership, never elapsed time, proves the writer cannot still run.
    This rare recovery walk is bounded to the abandoned scope, outside global
    ownership. Normal operations and status do not perform this walk.
    """
    if scope[0] == 'document':
        item = view['active'].get(scope[2], {})
        paths = [controller.root/'scratch'/scope[1]/scope[2]]
    elif scope[0] == 'unit':
        item = view['units'].get(scope[1], {})
        paths = [controller.root/'units'/scope[1]]
    else:
        item = view.get('accounting', {}).get('system', {})
        paths = [controller.root/'q3c-staging', *controller._publication_files(view)]
        pending = controller.root/'q3c-staging'
        for marker in pending.glob('*/plan-commit.json'):
            transaction = json.loads(marker.read_text())
            generation = transaction['generation']
            if not (controller.root/'plan'/f'generation-{generation:04d}.json').exists():
                paths.extend(controller.root/'plan'/f'generation-{generation:04d}.{suffix}'
                             for suffix in ('ids','hashes','rejected.jsonl.gz','plans.gz','locators.sqlite'))
                if not transaction.get('unit_plan'):
                    paths.extend(controller.root/'units'/unit for unit in transaction['units'])
    if not item.get('write_in_progress') and not item.get('document_envelope'):
        return
    def flush(path):
        if path.is_symlink():
            raise ValueError(f'Charged entry is a symlink: {path}')
        if not path.exists():
            return
        if path.is_dir():
            with os.scandir(path) as children:
                for child in children:
                    flush(Path(child.path))
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    try:
        for path in paths:
            flush(path)
    except OSError as error:
        from resource_admission import ResourcePaused
        raise ResourcePaused('durability_incomplete', scope=list(scope),
                             error=str(error)) from error


def envelope_budget(controller, view, scope, path, logical_bytes, entries, deleting):
    """Spend an already durable document envelope; the scope lock is held.

    A token is an optimization credential, never a replacement claim authority.
    Root state validates it on every outer operation. Its full upper bound stays
    charged until the claim owner reconciles under this same scope lock.
    """
    from resource_admission import _local, ResourcePaused
    if scope[0] != 'document':
        return None
    item = view['active'].get(scope[2], {})
    token = getattr(_local, 'claims', {}).get(scope[2])
    if token and item.get('claim',{}).get('token')!=token:
        raise ResourcePaused('claim_generation_mismatch',document=scope[2])
    if deleting:
        return None
    if (not token or item.get('unit_id')!=scope[1] or
            item.get('document_envelope')!=token or item.get('claim',{}).get('token')!=token or
            item.get('write_in_progress')):
        return None
    limits = view['limits']
    if not deleting and logical_bytes > limits['max_artifact_bytes']*max(entries,1):
        raise ResourcePaused('oversized_artifact',bytes=logical_bytes,limit=limits['max_artifact_bytes'])
    # All participants for one claim are on one node. A replacement claim uses
    # a new token and starts with a physical census; no timeout trusts a cache.
    cache_root = Path('/dev/shm')/f'ocr-accounting-{os.getuid()}'
    cache_root.mkdir(mode=0o700,exist_ok=True)
    info=cache_root.lstat()
    import stat
    if not stat.S_ISDIR(info.st_mode) or info.st_uid!=os.getuid() or info.st_mode & 0o077:
        raise ValueError('Unsafe node-local accounting directory')
    key=hashlib.sha256((str(controller.root)+':'+scope[2]+':'+token).encode()).hexdigest()
    cache=cache_root/(key+'.json')
    try:
        budget=json.loads(cache.read_text())
    except (FileNotFoundError, ValueError):
        budget=dict(usage=measure(controller,view,scope),operations=0)
    anchor=controller.root/'scratch'/scope[1]/scope[2]
    missing=sum(1 for parent in [path.parent,*path.parent.parents]
                if (parent==anchor or anchor in parent.parents) and not parent.exists())
    growth=zero()
    if not deleting:
        growth.update(entries=entries+missing,logical_bytes=logical_bytes,
                      allocated_bytes=logical_bytes+(entries+missing+1)*limits['allocation_quantum'])
    def upper():
        return {k:budget['usage'][k]+growth[k] for k in KEYS}
    def fits(proposed):
        return all(proposed[k]<=item['usage'][k] for k in ('entries','allocated_bytes'))
    # Bounded batch census, never once per emitted file or under the root lock.
    if budget['operations']>=16 or not fits(upper()):
        budget=dict(usage=measure(controller,view,scope),operations=0)
    proposed=upper()
    if not fits(proposed):
        return None  # Existing durable expansion protocol handles oversized PDFs.
    budget.update(usage=proposed,operations=budget['operations']+1,pending=True)
    temporary=cache.with_suffix('.tmp')
    temporary.write_text(json.dumps(budget));os.replace(temporary,cache)
    return limits,cache


def envelope_pending(controller,doc,token):
    key=hashlib.sha256((str(controller.root)+':'+doc+':'+token).encode()).hexdigest()
    cache=Path('/dev/shm')/f'ocr-accounting-{os.getuid()}'/(key+'.json')
    try:return json.loads(cache.read_text()).get('pending',True)
    except FileNotFoundError:return False
    except (OSError,ValueError):return True


def forget_envelope(controller,doc,token):
    key=hashlib.sha256((str(controller.root)+':'+doc+':'+token).encode()).hexdigest()
    cache=Path('/dev/shm')/f'ocr-accounting-{os.getuid()}'/(key+'.json')
    try:cache.unlink(missing_ok=True)
    except OSError:pass


@contextmanager
def envelope_io(controller, scope, reservation):
    limits,cache=reservation
    from resource_admission import _local
    _local.root,_local.limits=controller.root,limits
    _local.scope,_local.exclusive=scope,False
    _local.dirty_files={}
    try:
        yield
        sync_dirty_files()
        budget=json.loads(cache.read_text());budget['pending']=False
        temporary=cache.with_suffix('.tmp');temporary.write_text(json.dumps(budget));os.replace(temporary,cache)
    finally:
        try:
            sync_dirty_files()
        finally:
            _local.root=_local.limits=_local.scope=None
            _local.exclusive=False;_local.dirty_files=None


@contextmanager
def operation(controller, path, logical_bytes=0, entries=0, *, deleting=False, exclusive=False):
    from resource_admission import (_atomic, _local, AdmissionBlocked, ResourcePaused)
    scope = scope_for(controller.root, path)
    with scope_lock(controller, scope):
        # A prior operation may have died after persisting its reservation.
        # Scope ownership excludes its writer before any reservation is reduced.
        view = json.loads(controller.path.read_text())
        limits = None if exclusive else envelope_budget(controller,view,scope,path,logical_bytes,entries,deleting)
        if limits is not None:
            with envelope_io(controller,scope,limits):
                yield
            return
        if scope[0]=='document':
            token=getattr(_local,'claims',{}).get(scope[2])
            if token:forget_envelope(controller,scope[2],token)
        recover_pending(controller, view, scope)
        actual = measure(controller, view, scope)
        with controller.locked() as state:
            _guard(controller, scope, state)
            # A locator ticket may have appeared/disappeared while the detached
            # system census ran. Recheck under admission only on that overlap;
            # the monotonic epoch detects even a create+finish ABA interval.
            if scope[0] == 'system' and state.get('materialization_epoch', 0) != view.get('materialization_epoch', 0):
                actual = measure(controller, state, scope)
            item = record(controller, state, scope)
            item.pop('document_envelope',None)
            item['usage'] = actual
            item.pop('write_in_progress', None)
            limits = state['limits']
            if not deleting and logical_bytes > limits['max_artifact_bytes'] * max(entries, 1):
                raise ResourcePaused('oversized_artifact', bytes=logical_bytes, limit=limits['max_artifact_bytes'])
            missing = [p for p in [path.parent, *path.parent.parents]
                       if p != controller.root and controller.root in p.parents and not p.exists()]
            allowance = pair()
            pool = _pool(scope, path, controller.root)
            if not deleting:
                allowance[pool]['entries'] += entries
                allowance[pool]['logical_bytes'] += logical_bytes
                allowance[pool]['allocated_bytes'] += logical_bytes + entries * limits['allocation_quantum']
                for parent in missing:
                    target = allowance[_pool(scope, parent, controller.root)]
                    target['entries'] += 1
                    target['allocated_bytes'] += limits['allocation_quantum']
                # Existing parent metadata can grow too. A segments directory
                # is staging, but its unit parent belongs to processing.
                parent_pool = _pool(scope, path.parent, controller.root)
                allowance[parent_pool]['allocated_bytes'] += limits['allocation_quantum']
            reserve_entries = sum(a['entries'] for a in allowance.values())
            reserve_bytes = sum(a['allocated_bytes'] for a in allowance.values())
            if scope[0] == 'document':
                for key in KEYS:
                    item['usage'][key] += sum(a[key] for a in allowance.values())
            else:
                for name in allowance:
                    for key in KEYS:
                        item['usage'][name][key] += allowance[name][key]
            if not deleting:
                try:
                    controller._check_reservations(state, new_document=False)
                except AdmissionBlocked as error:
                    raise ResourcePaused('inflight_high_water', **{k:v for k,v in error.detail.items()
                                                               if k not in ('state', 'reason')}) from error
            item['write_in_progress'] = {'scope':list(scope), 'bytes':reserve_bytes, 'entries':reserve_entries,
                                         'path':str(path), 'logical_bytes':logical_bytes,
                                         'upper':json.loads(json.dumps(item['usage']))}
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
            if scope[0]=='document' and not deleting and not over:
                token=getattr(_local,'claims',{}).get(scope[2])
                if token and item.get('claim',{}).get('token')==token:
                    # A large *upper bound* (not a large actual artifact) may
                    # use the expansion path, e.g. source materialization.
                    # Restore the already charged envelope for later writes.
                    item['document_envelope']=token
                    item['usage']['entries']=max(measured['entries'],item['reserved_entries'])
                    item['usage']['allocated_bytes']=max(measured['allocated_bytes'],item['reserved_bytes'])
            if scope[0] == 'unit' and exclusive:
                # Whole-unit scratch deletion occurs only at terminal commit,
                # with admission ownership excluding new claims/writers.
                for doc, active in state['active'].items():
                    if active['unit_id'] == scope[1]:
                        active['usage'] = measure(controller, state, ('document', scope[1], doc))
            if not over and not deleting and path.name in (
                    'journal.jsonl', 'commit.json', 'pymupdf_inspection.json',
                    'chandra.results.jsonl', 'granite.results.jsonl'):
                import time
                previous = state.get('durable_progress', {})
                state['durable_progress'] = dict(sequence=previous.get('sequence', 0)+1,
                    epoch=time.time(), artifact=path.name, scope=list(scope))
            _atomic(controller.path, state)
            if over:
                raise ResourcePaused('allocation_allowance_exceeded', scope=list(scope),
                                     path=str(path), upper=upper, usage=measured)
        try:
            if exclusive:
                with controller.locked() as state:
                    _local.root, _local.limits = controller.root, limits
                    _local.scope, _local.exclusive = scope, True
                    _local.dirty_files = {}
                    try:
                        yield
                    finally:
                        sync_dirty_files()
                        _local.root = _local.limits = None
                        finish(state, measure(controller, state, scope))
            else:
                _local.root, _local.limits = controller.root, limits
                _local.scope, _local.exclusive = scope, False
                _local.dirty_files = {}
                try:
                    yield
                finally:
                    sync_dirty_files()
                    _local.root = _local.limits = None
                    view = json.loads(controller.path.read_text())
                    measured = measure(controller, view, scope)
                    with controller.locked() as state:
                        if scope[0] == 'system' and state.get('materialization_epoch', 0) != view.get('materialization_epoch', 0):
                            measured = measure(controller, state, scope)
                        finish(state, measured)
        finally:
            _local.root = _local.limits = None
            _local.scope = None
            _local.exclusive = False
            _local.dirty_files = None


class PreparedWrites:
    """Buffer only encoded same-document bytes; lock only during short writes.

    Preparation/inference happens before add(). Large single files keep the
    individual path. A flush reuses the durable upper bound/crash protocol,
    never a guessed whole-document allowance or a lease expiration.
    """
    def __init__(self):
        self.pending = []
        self.bytes = 0

    def add(self, path, data):
        if not isinstance(data, bytes):
            raise TypeError('Prepared writes require encoded bytes')
        if '..' in Path(path).parts:
            raise ValueError('Prepared writes require direct document paths')
        if self.pending and Path(path).parent != self.pending[0][0].parent:
            from resource_admission import charged_path
            found = charged_path(self.pending[0][0])
            if found and scope_for(found[0].root, Path(path)) != scope_for(found[0].root, self.pending[0][0]):
                raise ValueError('Prepared writes escape their document scope')
        if self.pending and (Path(path).parent != self.pending[0][0].parent or
                             len(self.pending) >= 32 or self.bytes + len(data) > 8*1024*1024):
            self.flush()
        self.pending.append((Path(path), data))
        self.bytes += len(data)
        if self.bytes >= 8*1024*1024:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        from common import write_bytes_secure
        from resource_admission import charged_path, artifact_limit, ResourcePaused, _local
        files = self.pending
        found = charged_path(files[0][0])
        if found is None:
            for path, data in files:
                write_bytes_secure(path, data)
        else:
            controller = found[0]
            scope = scope_for(controller.root, files[0][0])
            if scope[0] != 'document' or getattr(_local, 'root', None) is not None:
                raise ValueError('Prepared writes require an independent document scope')
            missing, parents = set(), set()
            for path, data in files:
                if '..' in path.parts or any(p.is_symlink() for p in [path, *path.parents]
                                             if controller.root in p.parents):
                    raise ValueError('Prepared writes require direct document paths')
                if scope_for(controller.root, path) != scope:
                    raise ValueError('Prepared writes escape their document scope')
                limit = artifact_limit(path)
                if limit is not None and len(data) > limit:
                    raise ResourcePaused('oversized_artifact', path=str(path), bytes=len(data), limit=limit)
                parents.add(path.parent)
                missing.update(p for p in [path.parent, *path.parent.parents]
                               if p != controller.root and controller.root in p.parents and not p.exists())
            # Final entries plus one sequential atomic temp, missing directories,
            # and one quantum per touched parent cover metadata growth.
            # Reuse operation's entries*quantum allocation allowance. Its own
            # missing-parent allowance can conservatively charge some twice.
            entries = len(files) + 1 + len(missing) + len(parents)
            with operation(controller, files[0][0], self.bytes, entries):
                for path, data in files:
                    write_bytes_secure(path, data)
        self.pending = []
        self.bytes = 0
