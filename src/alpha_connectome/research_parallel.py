"""Cooperative admission for the two explicitly selected follow-up sessions.

Before starting Python, run ``scripts/parallel_worker_gate.ps1`` in a shell with
host process visibility. The loaded legacy L08 guard cannot be hot-switched.
Resource leases NEVER authorize scientific fit: validate the frozen recipe,
membership, comparison binding and run authorization separately first.

Usage (one WorkerPool per interpreter, import LightGBM before PyArrow on Windows)::

    pool = WorkerPool('configs/parallel_workers_v1.json')
    with pool.acquire('shared', 'A06') as lease:
        lease.check()  # at each chunk/callback; telemetry refreshed every <=5 s
        # frozen scientific operation, no recipe changes on resource pressure
        lease.check(phase='recovery')  # only the same failed scientific operation
        lease.check(phase='completion')  # sealing, not another fit
    with pool.document_lock('model_results'):
        # reread docs/model_results.md, update only own rows, atomic replace
        pass

``WorkerBusy`` means wait outside Python for admission, never kill other work.
``WorkerBudgetExceeded`` preserves cumulative expenses and requires repair,
never a completed negative-quality result. Time budgets are planning-only when
``enforce_time_budgets=false`` (the current user-selected policy): no scientific
operation is stopped for CPU/GPU/wall time. All attempts,
including failed ones, accumulate per worker/stage and globally. CPU includes
short-lived children through Windows Job accounting. GPU seconds are the wall
duration of a CUDA lease, not measured device utilization. Limits are checked
cooperatively; the Job also bounds private committed memory. No claim of GPU,
CPU-time, disk or scientific sandbox enforcement is made.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import uuid


_HOST_VISIBILITY_CONFIRMED = False
_NATIVE_JOBS = {}


class WorkerBusy(RuntimeError):
    """Admission is unavailable; existing workers are not interrupted."""


class WorkerBudgetExceeded(RuntimeError):
    pass


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _last_record(path):
    """Bounded tail read; an incomplete append requires explicit owned repair."""
    with Path(path).open('rb') as stream:
        length = stream.seek(0, 2)
        if not length:
            raise ValueError('empty resource journal')
        size = min(length, 4096)
        while True:
            stream.seek(length - size)
            data = stream.read(size)
            if not data.endswith(b'\n'):
                raise ValueError('incomplete resource journal append; preserve and repair')
            body = data[:-1]
            boundary = body.rfind(b'\n')
            if boundary >= 0 or size == length:
                return json.loads(body[boundary + 1:])
            size = min(length, size * 2)


def verify_resource_journal(path):
    """Full append-only chain/monotone expense audit, for final evidence sealing."""
    previous, sequence, expenses = '0' * 64, 0, {}
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            checksum = record.pop('sha256')
            if (record['sequence'] != sequence + 1 or record['previous'] != previous
                    or _digest(record) != checksum):
                raise ValueError('resource accounting journal chain mismatch')
            current = record['state']['expenses']
            for key, old in expenses.items():
                if key not in current or any(current[key][field] < value for field, value in old.items()):
                    raise ValueError('resource expenses regressed')
            previous, sequence, expenses = checksum, sequence + 1, current
    return {'records': sequence, 'head_sha256': previous, 'expenses': expenses}


def _owned_path(root, relative):
    root = Path(root).resolve()
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts:
        raise ValueError('expected a repository-relative owned path')
    path = root / relative
    for parent in (path, *path.parents):
        if parent == root:
            break
        if parent.is_symlink() or (hasattr(parent, 'is_junction') and parent.is_junction()):
            raise ValueError('linked coordination/output path')
    if not path.resolve().is_relative_to(root):
        raise ValueError('path escaped repository')
    return path


def _disk_bytes(path):
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob('*'):
        if item.is_symlink() or (hasattr(item, 'is_junction') and item.is_junction()):
            raise ValueError('linked owned artifact')
        if item.is_file():
            total += item.stat().st_size
    return total


def _allocated_file_bytes(path):
    """Credit only existing, exclusively linked file allocation."""
    import msvcrt
    import stat
    from ctypes import wintypes as w

    attributes = path.stat().st_file_attributes
    if attributes & (stat.FILE_ATTRIBUTE_SPARSE_FILE | stat.FILE_ATTRIBUTE_COMPRESSED
                     | stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError('disk reuse requires non-sparse, uncompressed owned files')

    class FileStandardInfo(ctypes.Structure):
        _fields_ = [('allocation', ctypes.c_int64), ('length', ctypes.c_int64),
                    ('links', w.DWORD), ('deleting', ctypes.c_ubyte),
                    ('directory', ctypes.c_ubyte)]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    query = kernel.GetFileInformationByHandleEx
    query.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    query.restype = w.BOOL
    info = FileStandardInfo()
    with path.open('rb') as stream:
        if not query(msvcrt.get_osfhandle(stream.fileno()), 1, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
    if info.links != 1 or info.deleting or info.directory:
        raise ValueError('disk reuse requires an exclusively linked regular file')
    return max(0, min(info.allocation, info.length))


@contextmanager
def _file_lock(path, timeout):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a+b')
    acquired = False
    try:
        if stream.seek(0, 2) == 0:
            stream.write(b'\0')
            stream.flush()
        started = time.monotonic()
        while True:
            stream.seek(0)
            try:
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if time.monotonic() - started >= timeout:
                    raise WorkerBusy('coordination lock is busy')
                time.sleep(.02)
        yield
    finally:
        if acquired:
            stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def _process_details(pid):
    from ctypes import wintypes as w

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
    kernel.OpenProcess.restype = w.HANDLE
    kernel.CloseHandle.argtypes = [w.HANDLE]
    kernel.GetProcessTimes.argtypes = [w.HANDLE] + [ctypes.POINTER(w.FILETIME)] * 4
    kernel.GetProcessTimes.restype = w.BOOL
    handle = kernel.OpenProcess(0x1000 | 0x10, False, pid)
    if not handle:
        raise OSError(f'process telemetry unavailable: {pid}')
    try:
        created, exited, cpu_kernel, cpu_user = (w.FILETIME() for _ in range(4))
        if not kernel.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited),
                                      ctypes.byref(cpu_kernel), ctypes.byref(cpu_user)):
            raise ctypes.WinError(ctypes.get_last_error())
        ticks = lambda value: (value.dwHighDateTime << 32) | value.dwLowDateTime
        class Memory(ctypes.Structure):
            _fields_ = [('size', w.DWORD), ('faults', w.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('peak_ws', 'ws', 'peak_paged', 'paged',
                                                    'peak_nonpaged', 'nonpaged', 'pagefile',
                                                    'peak_pagefile', 'private')]
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.POINTER(Memory), w.DWORD]
        psapi.GetProcessMemoryInfo.restype = w.BOOL
        memory = Memory()
        memory.size = ctypes.sizeof(memory)
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(memory), memory.size):
            raise ctypes.WinError(ctypes.get_last_error())
        return {'created': str(ticks(created)), 'rss_bytes': int(memory.ws),
                'cpu_seconds': (ticks(cpu_kernel) + ticks(cpu_user)) / 1e7}
    finally:
        kernel.CloseHandle(handle)


class _WindowsJob:
    """Owned process-tree CPU accounting, including exited children, and RAM cap."""
    def __init__(self, ram_bytes):
        from ctypes import wintypes as w

        if os.name != 'nt':
            raise OSError('Windows Job accounting required for real workers')
        class Basic(ctypes.Structure):
            _fields_ = [('process_time', ctypes.c_int64), ('job_time', ctypes.c_int64),
                        ('flags', w.DWORD), ('min_ws', ctypes.c_size_t),
                        ('max_ws', ctypes.c_size_t), ('processes', w.DWORD),
                        ('affinity', ctypes.c_size_t), ('priority', w.DWORD),
                        ('scheduling', w.DWORD)]
        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in
                        ('read_ops', 'write_ops', 'other_ops', 'read_bytes', 'write_bytes', 'other_bytes')]
        class Extended(ctypes.Structure):
            _fields_ = [('basic', Basic), ('io', IO), ('process_memory', ctypes.c_size_t),
                        ('job_memory', ctypes.c_size_t), ('peak_process', ctypes.c_size_t),
                        ('peak_job', ctypes.c_size_t)]
        class Accounting(ctypes.Structure):
            _fields_ = [(name, ctypes.c_int64) for name in ('user', 'kernel', 'period_user', 'period_kernel')]
            _fields_ += [(name, w.DWORD) for name in ('faults', 'total', 'active', 'terminated')]
        self.Extended, self.Accounting = Extended, Accounting
        self.kernel = kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
        kernel.CreateJobObjectW.restype = w.HANDLE
        kernel.GetCurrentProcess.restype = w.HANDLE
        kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        kernel.AssignProcessToJobObject.restype = w.BOOL
        kernel.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
        kernel.SetInformationJobObject.restype = w.BOOL
        kernel.QueryInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                    w.DWORD, ctypes.POINTER(w.DWORD)]
        kernel.QueryInformationJobObject.restype = w.BOOL
        kernel.CloseHandle.argtypes = [w.HANDLE]
        self.handle = kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limit = Extended()
        limit.basic.flags, limit.job_memory = 0x200, ram_bytes  # JOB_OBJECT_LIMIT_JOB_MEMORY
        if (not kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(limit), ctypes.sizeof(limit))
                or not kernel.AssignProcessToJobObject(self.handle, kernel.GetCurrentProcess())):
            error = ctypes.get_last_error()
            kernel.CloseHandle(self.handle)
            raise ctypes.WinError(error)

    def usage(self):
        accounting, extended = self.Accounting(), self.Extended()
        for kind, value in ((1, accounting), (9, extended)):
            if not self.kernel.QueryInformationJobObject(self.handle, kind, ctypes.byref(value),
                                                        ctypes.sizeof(value), None):
                raise ctypes.WinError(ctypes.get_last_error())
        return {'cpu_seconds': (accounting.user + accounting.kernel) / 1e7,
                'peak_ram_bytes': int(extended.peak_job), 'active_processes': int(accounting.active)}


def system_snapshot(directory, *, allow_incomplete_details=False):
    """Read host health; no dataset read, model import or CUDA allocation.

    CIM visibility is mandatory: sandbox-local Get-Process may falsely report no
    legacy Python. Run the shell gate and real workers with host visibility.
    """
    if os.name != 'nt':
        raise OSError('Windows host telemetry required')
    global _HOST_VISIBILITY_CONFIRMED
    if not _HOST_VISIBILITY_CONFIRMED:
        subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
                        "$ErrorActionPreference='Stop'; $o=Get-CimInstance Win32_OperatingSystem; "
                        "if(-not $o.TotalVisibleMemorySize){throw 'host visibility missing'}"],
                       check=True, capture_output=True, timeout=10,
                       creationflags=subprocess.CREATE_NO_WINDOW)
        _HOST_VISIBILITY_CONFIRMED = True
    # Reuse native Windows enumeration and health rules; never instantiate its
    # legacy single-worker guard. Callers keep LightGBM-before-PyArrow import order.
    from .research_scale_resources import windows_health_snapshot, _windows_processes

    health = windows_health_snapshot(directory)
    processes = _windows_processes()
    tracked = set()
    for process in processes:
        if process['name'].lower() in ('python.exe', 'pythonw.exe'):
            tracked |= _descendants(processes, process['pid'])
    visible = []
    for process in processes:
        if process['pid'] in tracked:
            try:
                process.update(_process_details(process['pid']))
            except OSError:
                # Process enumeration and detail collection are not atomic.  A
                # short-lived foreign process may exit between the two without
                # invalidating telemetry for the live worker.  A terminating
                # process can also remain listed for several snapshots while
                # OpenProcess is already unavailable, so use a bounded retry.
                # Stage requests can keep an opaque live PID in the inventory.
                # Legacy Job accounting still requires full details.
                for _ in range(3):
                    if process['pid'] not in {
                            item['pid'] for item in _windows_processes()}:
                        break
                    try:
                        process.update(_process_details(process['pid']))
                        break
                    except OSError:
                        continue
                else:
                    if not allow_incomplete_details:
                        raise
                    visible.append({**process, 'telemetry_unavailable': True})
                    continue
                if 'created' not in process:
                    continue
        visible.append(process)
    health['processes'] = visible
    health['host_visibility_confirmed'] = True
    health['logical_cpus'] = os.cpu_count()
    return health


def _descendants(processes, pid):
    children = {pid}
    for _ in range(len(processes) + 1):
        expanded = children | {p['pid'] for p in processes if p['parent_pid'] in children}
        if expanded == children:
            break
        children = expanded
    return children


def _cluster(processes, pid):
    """Descendants plus Python launcher ancestors; names are not identities."""
    by_pid = {p['pid']: p for p in processes}
    children, parents = _descendants(processes, pid), set()
    cursor = by_pid.get(pid)
    while cursor and cursor.get('parent_pid') in by_pid:
        cursor = by_pid[cursor['parent_pid']]
        if cursor['pid'] in parents or cursor['pid'] == pid:
            break
        parents.add(cursor['pid'])
    return children | {p for p in parents if by_pid[p]['name'].lower() in ('python.exe', 'pythonw.exe')}


def _matches(processes, entry):
    return any(p['pid'] == entry['pid'] and p.get('created') == entry['created'] for p in processes)


class WorkerPool:
    def __init__(self, policy_path, *, snapshot=None, clock=None, job_factory=None):
        self.policy_path = Path(policy_path).resolve()
        self.root = self.policy_path.parent.parent
        self.policy = _json(self.policy_path)
        self.policy_sha256 = _digest(self.policy)
        self.snapshot = snapshot or (lambda: system_snapshot(
            self.root, allow_incomplete_details=self.policy['schema'] == 'parallel_stage_requests_v1',
        ))
        self.clock = clock or time.monotonic
        self.job_factory = job_factory or _WindowsJob
        self.native_job = job_factory is None
        self.job, self.worker_id = None, None
        self._validate()
        self.directory = _owned_path(self.root, self.policy['registry_directory'])
        self.state_path = self.directory / 'state.json'
        self.journal_path = self.directory / 'accounting.jsonl'

    def _validate(self):
        p = self.policy
        if p.get('schema') == 'parallel_stage_requests_v1':
            self._validate_stage_requests()
            return
        if p.get('schema') != 'parallel_workers_v1':
            raise ValueError('unsupported worker policy')
        limits = p['limits']
        if not all(_finite(v) and v > 0 for v in limits.values()):
            raise ValueError('invalid resource limit')
        roots = []
        for worker in p['workers'].values():
            for field in ('cpu_threads', 'max_ram_bytes', 'max_vram_bytes', 'max_disk_bytes'):
                if type(worker[field]) is not int or worker[field] < 0:
                    raise ValueError('invalid worker resource')
            if not all(worker[key] > 0 for key in ('cpu_threads', 'max_ram_bytes', 'max_disk_bytes')):
                raise ValueError('empty worker reservation')
            if any(worker[key] > limits[key] for key in
                   ('max_ram_bytes', 'max_vram_bytes')):
                raise ValueError('worker reservation exceeds pool')
            output = _owned_path(self.root, worker['output_directory'])
            if output == self.root or any(output.is_relative_to(r) or r.is_relative_to(output) for r in roots):
                raise ValueError('overlapping worker outputs')
            roots.append(output)
            for budget in worker['stages'].values():
                if not all(_finite(v) for v in budget.values()):
                    raise ValueError('invalid stage budget')
                if budget['max_cpu_seconds'] < budget['reserve_cpu_seconds'] + budget['protected_completion_cpu_seconds']:
                    raise ValueError('completion reserve absent')
                if budget['max_gpu_seconds'] < budget['reserve_gpu_seconds']:
                    raise ValueError('GPU reserve exceeds hard budget')
                if budget['protected_completion_cpu_seconds'] < 3600:
                    raise ValueError('protected completion requires 3600 CPU seconds')
                for resource in ('cpu', 'gpu'):
                    if budget['reserve_' + resource + '_seconds'] < .5 * budget['expected_' + resource + '_seconds']:
                        raise ValueError('recovery reserve below 50 percent of expected expense')
        keys = p['cumulative_budget'].keys()
        for key in keys:
            actual = sum(s[key] for w in p['workers'].values() for s in w['stages'].values())
            if not _finite(p['cumulative_budget'][key]) or actual != p['cumulative_budget'][key]:
                raise ValueError('global budget differs from stage sum')

    def _state(self):
        if self.journal_path.exists():
            record = _last_record(self.journal_path)
            checksum = record.pop('sha256')
            if _digest(record) != checksum:
                raise ValueError('resource journal checksum mismatch')
            state = record['state']
            state['_journal'] = {'sequence': record['sequence'], 'sha256': checksum}
        elif not self.state_path.exists():
            return {'schema': 'parallel_state_v1', 'policy_sha256': self.policy_sha256,
                    'leases': {}, 'expenses': {}, 'events': []}
        else:
            raise ValueError('resource state without its journal; preserve and reconcile')
        if state.get('policy_sha256') != self.policy_sha256 or state.get('schema') != 'parallel_state_v1':
            raise ValueError('coordination policy changed; reconcile before continuing')
        return state

    @contextmanager
    def _locked(self):
        with _file_lock(self.directory / 'admission.lock', self.policy['limits']['lock_timeout_seconds']):
            state = self._state()
            try:
                yield state
            finally:
                prior = state.pop('_journal', {'sequence': 0, 'sha256': '0' * 64})
                record = {'sequence': prior['sequence'] + 1, 'previous': prior['sha256'], 'state': state}
                checksum = _digest(record)
                with self.journal_path.open('a', encoding='utf-8', newline='\n') as stream:
                    stream.write(json.dumps({**record, 'sha256': checksum}, sort_keys=True,
                                            separators=(',', ':'), allow_nan=False) + '\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                # Journal is authoritative if a crash interrupts the mirror replace.
                state['_journal'] = {'sequence': record['sequence'], 'sha256': checksum}
                _atomic_json(self.state_path, state)

    @contextmanager
    def document_lock(self, name='model_results'):
        if name != 'model_results':
            raise ValueError('unrecognized shared document')
        with _file_lock(self.directory / (name + '.lock'), self.policy['limits']['lock_timeout_seconds']):
            yield

    def _health(self, snapshot):
        if snapshot.get('host_visibility_confirmed') is not True:
            raise WorkerBusy('host process visibility unconfirmed')
        for key in ('ram_available_bytes', 'disk_free_bytes', 'gpu_free_bytes', 'gpu_total_bytes', 'logical_cpus'):
            if not _finite(snapshot.get(key)) or not snapshot[key]:
                raise WorkerBusy('missing resource telemetry: ' + key)
        if not isinstance(snapshot.get('processes'), list) or snapshot.get('gpu_available') is not True:
            raise WorkerBusy('missing process/GPU inventory')

    def _charge(self, state, entry, cpu, wall, *, reason):
        if cpu < entry['last_cpu'] or wall < entry['last_wall']:
            raise ValueError('regressed resource counters')
        key = entry['worker_id'] + ':' + entry['stage']
        used = state['expenses'].setdefault(key, {'cpu_seconds': 0., 'wall_seconds': 0., 'gpu_seconds': 0.})
        used['cpu_seconds'] += cpu - entry['last_cpu']
        used['wall_seconds'] += wall - entry['last_wall']
        used['gpu_seconds'] += (wall - entry['last_wall']) if entry['gpu'] else 0.
        entry.update(last_cpu=cpu, last_wall=wall, heartbeat=self.clock())
        if reason != 'sample':
            state['events'].append({'event': reason, 'lease': entry['id'], 'cpu': cpu, 'wall': wall})

    def _reap(self, state, snapshot):
        opaque_pids = {p['pid'] for p in snapshot['processes'] if p.get('telemetry_unavailable')}
        for entry in state['leases'].values():
            if entry['closed'] or entry['pid'] in opaque_pids or _matches(snapshot['processes'], entry):
                continue  # Never evict a live worker because of heartbeat age.
            observed_children = entry.get('children', [])
            if any(child['pid'] in opaque_pids or _matches(snapshot['processes'], child)
                   for child in observed_children):
                raise WorkerBusy('orphan worker child still alive')
            elapsed = max(0., self.clock() - entry['heartbeat'])
            # Exited Job counters cannot always be queried. Charge the entire
            # unsampled interval at machine CPU capacity; never silently lose it.
            self._charge(state, entry, entry['last_cpu'] + elapsed * snapshot['logical_cpus'],
                         entry['last_wall'] + elapsed, reason='dead_worker_conservative_charge')
            entry['closed'], entry['status'] = True, 'abandoned_accounted'

    def _budget(self, state, worker_id, stage, phase):
        if phase not in ('work', 'recovery', 'completion'):
            raise ValueError('invalid budget phase')
        if self.policy.get('enforce_time_budgets') is not True:
            return
        used = state['expenses'].get(worker_id + ':' + stage, {})
        budget = self.policy['workers'][worker_id]['stages'][stage]
        cpu_limit = budget['max_cpu_seconds']
        gpu_limit = budget['max_gpu_seconds']
        if phase != 'completion':
            cpu_limit -= budget['protected_completion_cpu_seconds']
        if phase == 'work':
            cpu_limit -= budget['reserve_cpu_seconds']
            gpu_limit -= budget['reserve_gpu_seconds']
        for field, limit in (('cpu_seconds', cpu_limit), ('wall_seconds', budget['max_wall_seconds']),
                             ('gpu_seconds', gpu_limit)):
            # A CPU-only stage has exactly zero allowed and zero consumed GPU.
            if used.get(field, 0) > limit:
                raise WorkerBudgetExceeded(f'{worker_id}/{stage}: {field} budget/reserve')
        totals = {k: sum(e[k] for e in state['expenses'].values()) for k in
                  ('cpu_seconds', 'wall_seconds', 'gpu_seconds')}
        for key, value in totals.items():
            if value > self.policy['cumulative_budget']['max_' + key]:
                raise WorkerBudgetExceeded('global ' + key)

    def acquire(self, worker_id, stage, *, phase='work', cuda=None, reuse_disk_paths=(),
                stage_request=None):
        if self.policy.get('schema') == 'parallel_stage_requests_v1':
            return self._acquire_stage_request(worker_id, stage, cuda=cuda,
                                               reuse_disk_paths=reuse_disk_paths,
                                               stage_request=stage_request)
        if stage_request is not None:
            raise ValueError('smaller reservations require stage admission')
        if reuse_disk_paths:
            raise ValueError('disk reuse is only supported by stage requests')
        if (self.policy.get('execution_enabled') is not True
                or not str(self.policy.get('validation_status', '')).startswith('passed')):
            raise WorkerBusy('policy disabled: legacy exit and synthetic validation required')
        worker = self.policy['workers'][worker_id]
        if stage not in worker['stages']:
            raise ValueError('stage outside approved scope')
        if self.worker_id is not None and self.worker_id != worker_id:
            raise ValueError('one worker identity per interpreter/Job')
        gpu = worker['stages'][stage]['max_gpu_seconds'] > 0 if cuda is None else cuda
        if type(gpu) is not bool or (gpu and (not worker['max_vram_bytes']
                                             or not worker['stages'][stage]['max_gpu_seconds'])):
            raise ValueError('CUDA outside approved worker/stage')
        requested_vram = worker['max_vram_bytes'] if gpu else 0
        with self._locked() as state:
            # Refresh AFTER acquiring the admission lock: a pre-lock inventory
            # could miss a worker admitted while this process waited and would
            # incorrectly reap its still-live reservation.
            health = self.snapshot()
            self._health(health)
            own = next((p for p in health['processes'] if p['pid'] == os.getpid()), None)
            if own is None or not own.get('created'):
                raise WorkerBusy('own process identity unavailable')
            self._reap(state, health)
            active = [e for e in state['leases'].values() if not e['closed']]
            if any(e['worker_id'] == worker_id or e['pid'] == own['pid'] for e in active):
                raise WorkerBusy('worker already admitted')
            # Foreign Python is telemetry, not an admission veto. Capacity
            # checks below include actual available host RAM/VRAM/disk.
            limits = self.policy['limits']
            resources = [('cpu_threads', 'cpu_threads'), ('max_ram_bytes', 'ram_limit'),
                         ('max_vram_bytes', 'vram_limit')]
            if len(active) >= limits['max_workers']:
                raise WorkerBusy('worker slots full')
            if worker['cpu_threads'] + sum(e['cpu_threads'] for e in active) > health['logical_cpus']:
                raise WorkerBusy('host CPU capacity')
            for field, recorded in resources:
                global_key = 'max_cpu_threads' if field == 'cpu_threads' else field
                requested = requested_vram if field == 'max_vram_bytes' else worker[field]
                if requested + sum(e[recorded] for e in active) > limits[global_key]:
                    raise WorkerBusy('reserved ' + field)
            if gpu and sum(e['gpu'] for e in active) >= limits['max_gpu_workers']:
                raise WorkerBusy('CUDA slot full')
            def resident(pid):
                members = _descendants(health['processes'], pid)
                return sum(p.get('rss_bytes', 0) for p in health['processes'] if p['pid'] in members)
            remaining_ram = sum(max(0, e['ram_limit'] - resident(e['pid'])) for e in active)
            requested_ram = max(0, worker['max_ram_bytes'] - resident(own['pid']))
            if health['ram_available_bytes'] < limits['minimum_available_ram_bytes'] + remaining_ram + requested_ram:
                raise WorkerBusy('available RAM cannot cover reservations')
            previous_gpu = [e for e in state['leases'].values() if e['gpu']
                            and e['pid'] == own['pid'] and e['created'] == own['created']]
            baseline = (min(e['gpu_baseline_bytes'] for e in previous_gpu) if previous_gpu
                        else health['gpu_total_bytes'] - health['gpu_free_bytes'])
            # A later stage in the SAME live interpreter retains its CUDA context.
            # Reserve only its not-yet-resident allowance, without counting that
            # context twice. PID+creation identity is required for this credit.
            retained_gpu = max(0, health['gpu_total_bytes'] - health['gpu_free_bytes'] - baseline) if previous_gpu else 0
            if gpu and health['gpu_free_bytes'] < max(0, requested_vram - retained_gpu) + limits['minimum_free_vram_bytes']:
                raise WorkerBusy('available VRAM cannot cover reservation')
            disk = {key: _disk_bytes(_owned_path(self.root, w['output_directory']))
                    for key, w in self.policy['workers'].items()}
            pending = sum(max(0, e['disk_limit'] - disk[e['worker_id']]) for e in active)
            request = max(0, worker['max_disk_bytes'] - disk[worker_id])
            if (sum(disk.values()) + _disk_bytes(self.directory) + pending + request > limits['max_owned_disk_bytes']
                    or health['disk_free_bytes'] < pending + request + limits['minimum_free_disk_bytes']):
                raise WorkerBusy('available owned/free disk cannot cover reservations')
            self._budget(state, worker_id, stage, phase)
            if self.job is None:
                job_key = (own['pid'], own['created'], worker_id, self.policy_sha256)
                self.job = _NATIVE_JOBS.get(job_key) if self.native_job else None
                if self.job is None:
                    self.job = self.job_factory(worker['max_ram_bytes'])
                    if self.native_job:
                        _NATIVE_JOBS[job_key] = self.job
                self.worker_id = worker_id
            usage = self.job.usage()
            token, started = uuid.uuid4().hex, self.clock()
            entry = {'id': token, 'worker_id': worker_id, 'stage': stage, 'pid': own['pid'],
                     'created': own['created'], 'gpu': gpu, 'cpu_threads': worker['cpu_threads'],
                     'ram_limit': worker['max_ram_bytes'], 'vram_limit': requested_vram,
                     'disk_limit': worker['max_disk_bytes'], 'started': started, 'heartbeat': started,
                     'last_cpu': 0., 'last_wall': 0., 'closed': False, 'status': 'running',
                     'peak_ram_bytes': usage['peak_ram_bytes'], 'children': [],
                     'gpu_baseline_bytes': baseline}
            state['leases'][token] = entry
            state['events'].append({'event': 'admitted', 'lease': token, 'worker': worker_id, 'stage': stage})
        return WorkerLease(self, token, usage['cpu_seconds'], phase, entry)

    def _validate_stage_requests(self):
        """Open-budget successor: requests are reservations, never hard caps.

        Reuse the existing atomic lock/journal and process identity checks.
        The legacy policy schema and its enforcement remain unchanged.
        """
        p = self.policy
        if p.get('budget') != 'open' or p.get('no_future_stage_reservations') is not True:
            raise ValueError('stage policy must have open budget and current-stage scope')
        if set(p['limits']) != {'lock_timeout_seconds', 'health_poll_seconds'}:
            raise ValueError('stage policy must not introduce worker/time/resource caps')
        if any(not _finite(v) or v <= 0 for v in p['limits'].values()):
            raise ValueError('invalid coordination timing')
        fields = {'cpu_threads', 'ram_bytes', 'vram_bytes', 'disk_bytes'}
        reserve = p['host_reserve']
        if set(reserve) != fields or any(type(v) is not int or v < 0 for v in reserve.values()):
            raise ValueError('invalid host reserve')
        for worker in p['workers'].values():
            _owned_path(self.root, worker['output_directory'])
            if not worker.get('task_id') or type(worker['cpu_threads']) is not int or worker['cpu_threads'] <= 0:
                raise ValueError('missing worker task/CPU request')
            for stage in worker['stages'].values():
                request = stage['request']
                if set(request) != fields or any(type(v) is not int or v < 0 for v in request.values()):
                    raise ValueError('invalid current-stage resource request')
                if request['cpu_threads'] != worker['cpu_threads'] or request['ram_bytes'] <= 0:
                    raise ValueError('worker/stage CPU or RAM request mismatch')
                if type(stage['gpu']) is not bool or bool(request['vram_bytes']) != stage['gpu']:
                    raise ValueError('GPU request differs from stage device')
                if stage['kind'] in ('fit', 'inference', 'learned_blend') and not stage['gpu']:
                    raise ValueError('all model fit and research inference require GPU')
                if stage['kind'] not in ('fit', 'inference', 'learned_blend', 'preparation', 'scoring', 'sealing'):
                    raise ValueError('unknown stage kind')

    def _stage_health(self, health, *, gpu):
        if health.get('host_visibility_confirmed') is not True or not isinstance(health.get('processes'), list):
            raise WorkerBusy('host process visibility unconfirmed')
        for key in ('logical_cpus', 'ram_available_bytes', 'disk_free_bytes'):
            if not _finite(health.get(key)) or health[key] <= 0:
                raise WorkerBusy('missing resource telemetry: ' + key)
        if gpu and (health.get('gpu_available') is not True
                    or not _finite(health.get('gpu_free_bytes'))):
            raise WorkerBusy('GPU unavailable; return READY without a lease')

    def _acquire_stage_request(self, worker_id, stage, *, cuda=None, reuse_disk_paths=(),
                               stage_request=None):
        p = self.policy
        if p.get('execution_enabled') is not True or not str(p.get('validation_status', '')).startswith('passed'):
            raise WorkerBusy('stage admission policy not enabled/reviewed')
        worker = p['workers'][worker_id]
        spec = worker['stages'][stage]
        gpu = spec['gpu']
        if cuda is not None and (type(cuda) is not bool or cuda != gpu):
            raise ValueError('device differs from frozen stage request')
        request = spec['request']
        if stage_request is not None:
            if (set(stage_request) != set(request)
                    or any(type(value) is not int or not 0 <= value <= request[key]
                           for key, value in stage_request.items())
                    or min(stage_request['cpu_threads'], stage_request['ram_bytes']) == 0
                    or bool(stage_request['vram_bytes']) != gpu):
                raise ValueError('smaller reservation must preserve the worker and GPU contract')
            request = dict(stage_request)
        with self._locked() as state:
            # Live telemetry must be collected under the same lock as admission.
            health = self.snapshot()
            self._stage_health(health, gpu=gpu)
            own = next((x for x in health['processes'] if x['pid'] == os.getpid()), None)
            if own is None or not own.get('created'):
                raise WorkerBusy('own process identity unavailable')
            self._reap(state, health)
            active = [x for x in state['leases'].values() if not x['closed']]
            if any(x['pid'] == own['pid'] or x['task_id'] == worker['task_id'] for x in active):
                raise WorkerBusy('task already has an active stage; close before reacquiring')
            reserve = p['host_reserve']
            disk_credit = 0
            if reuse_disk_paths:
                if spec['kind'] != 'preparation' or gpu:
                    raise ValueError('disk reuse is only supported by CPU preparation')
                owned = _owned_path(self.root, worker['output_directory']).resolve()
                paths = [_owned_path(self.root, path).resolve() for path in reuse_disk_paths]
                if len(set(paths)) != len(paths) or any(not path.is_relative_to(owned) for path in paths):
                    raise ValueError('disk reuse paths must be distinct and worker-owned')
                if not any(x['worker_id'] == worker_id and x['stage'] == stage
                           and x['closed'] and x['status'] == 'failed' for x in state['leases'].values()):
                    raise PermissionError('disk reuse requires a failed lease for the same stage')
                disk_credit = sum(_allocated_file_bytes(path) for path in paths)
                if disk_credit > request['disk_bytes']:
                    raise ValueError('disk reuse exceeds the frozen stage request')
            disk_request = request['disk_bytes'] - disk_credit
            fields = {'cpu_threads': 'cpu_threads', 'ram_bytes': 'ram_limit',
                      'vram_bytes': 'vram_limit', 'disk_bytes': 'disk_limit'}
            available = {'cpu_threads': health['logical_cpus'], 'ram_bytes': health['ram_available_bytes'],
                         'vram_bytes': health.get('gpu_free_bytes', 0) if gpu else 0,
                         'disk_bytes': health['disk_free_bytes']}
            for field, recorded in fields.items():
                if field == 'vram_bytes' and not gpu:
                    continue  # CPU preparation remains admissible without CUDA.
                if field == 'ram_bytes':
                    def resident(pid):
                        members = _descendants(health['processes'], pid)
                        return sum(x.get('rss_bytes', 0) for x in health['processes'] if x['pid'] in members)
                    pending = sum(max(0, x[recorded] - resident(x['pid'])) for x in active)
                    additional = max(0, request[field] - resident(own['pid']))
                else:
                    # WDDM cannot attribute VRAM reliably per process. Count
                    # full reservations rather than credit foreign allocations.
                    pending = sum(x[recorded] for x in active)
                    additional = disk_request if field == 'disk_bytes' else request[field]
                needed = additional + reserve[field] + pending
                if needed >= available[field]:
                    raise WorkerBusy('current-stage capacity unavailable: ' + field)
            now, token = self.clock(), uuid.uuid4().hex
            entry = {'id': token, 'worker_id': worker_id, 'task_id': worker['task_id'],
                     'stage': stage, 'pid': own['pid'], 'created': own['created'], 'gpu': gpu,
                     'cpu_threads': request['cpu_threads'], 'ram_limit': request['ram_bytes'],
                     'vram_limit': request['vram_bytes'], 'disk_limit': disk_request,
                     'started': now, 'heartbeat': now, 'last_cpu': 0., 'last_wall': 0.,
                     'cpu_baseline': own.get('cpu_seconds', 0.), 'closed': False, 'status': 'running',
                     'children': [], 'reservation_only': True, 'hard_limits_enforced': False,
                     'future_resources_reserved': False}
            state['leases'][token] = entry
            state['events'].append({'event': 'admitted', 'lease': token, 'worker': worker_id,
                                    'stage': stage, 'request': request, 'disk_credit_bytes': disk_credit,
                                    'telemetry': health})
        return StageRequestLease(self, token, entry)


class StageRequestLease:
    """Cooperative stage reservation with no Job, process kill or scientific caps."""
    def __init__(self, pool, token, entry):
        self.pool, self.token, self.entry = pool, token, entry
        self.closed, self.last_probe, self.last_health = False, None, None

    def __enter__(self):
        return self

    def _owned_entry(self, state):
        entry = state['leases'][self.token]
        if self.closed or entry['closed']:
            raise ValueError('stage lease is already closed')
        if entry['pid'] != os.getpid():
            raise PermissionError('only the owning process can change a stage lease')
        return entry

    def check(self, *, force=False, phase=None):
        if self.closed:
            raise ValueError('stage lease is already closed')
        now = self.pool.clock()
        if not force and self.last_probe is not None and now - self.last_probe < self.pool.policy['limits']['health_poll_seconds']:
            return dict(self.last_health)
        with self.pool._locked() as state:
            entry = self._owned_entry(state)
            health = self.pool.snapshot()
            self.pool._stage_health(health, gpu=entry['gpu'])
            own = next((x for x in health['processes'] if x['pid'] == entry['pid'] and x.get('created') == entry['created']), None)
            if own is None:
                raise WorkerBusy('own process creation identity changed')
            cluster = _descendants(health['processes'], entry['pid'])
            known_children = {child['pid']: child for child in entry.get('children', [])}
            children = [dict(pid=x['pid'], created=x['created']) for x in health['processes']
                        if x['pid'] in cluster and x['pid'] != entry['pid'] and x.get('created')]
            children.extend(known_children[x['pid']] for x in health['processes']
                            if x.get('telemetry_unavailable') and x['pid'] in known_children)
            entry['children'] = children
            self.pool._charge(state, entry, max(entry['last_cpu'], own.get('cpu_seconds', 0.) - entry['cpu_baseline']),
                              now - entry['started'], reason='sample')
            self.entry = dict(entry)
            self.last_health, self.last_probe = health, now
        return dict(health)

    def health_snapshot(self):
        return self.check(force=True)

    def resize(self, *, cpu_threads=None, ram_limit=None, vram_limit=None, disk_limit=None):
        changes = {k: v for k, v in {'cpu_threads': cpu_threads, 'ram_limit': ram_limit,
                                   'vram_limit': vram_limit, 'disk_limit': disk_limit}.items() if v is not None}
        with self.pool._locked() as state:
            entry = self._owned_entry(state)
            if any(type(v) is not int or v < 0 or v > entry[k] for k, v in changes.items()):
                raise ValueError('stage expansion requires close/reacquire')
            if entry['gpu'] and changes.get('vram_limit') == 0:
                raise ValueError('use yield_gpu after quiescing CUDA')
            entry.update(changes)
            state['events'].append({'event': 'lease_resized', 'lease': self.token, 'after': changes})
            self.entry = dict(entry)

    def yield_gpu(self, *, quiesced=False):
        if quiesced is not True:
            raise ValueError('CUDA must be quiesced before releasing its reservation')
        with self.pool._locked() as state:
            entry = self._owned_entry(state)
            entry.update(gpu=False, vram_limit=0)
            state['events'].append({'event': 'lease_gpu_yielded', 'lease': self.token})
            self.entry = dict(entry)

    def close(self, *, status='completed'):
        if self.closed:
            return
        # A failing telemetry probe must not pin resources after the owner has
        # unwound its stage. Sampled live children still prevent early release.
        with self.pool._locked() as state:
            entry = self._owned_entry(state)
            try:
                health = self.pool.snapshot()
            except (OSError, RuntimeError, subprocess.SubprocessError):
                health = None
            if health is not None:
                live = _descendants(health['processes'], entry['pid']) - {entry['pid']}
                if live:
                    raise WorkerBusy('join owned children before releasing the stage')
            elif entry['children']:
                raise WorkerBusy('cannot confirm sampled children have exited')
            elapsed = self.pool.clock() - entry['started']
            own = next((x for x in (health or {}).get('processes', [])
                        if x['pid'] == entry['pid'] and x.get('created') == entry['created']), None)
            cpu = max(entry['last_cpu'], own.get('cpu_seconds', 0.) - entry['cpu_baseline']) if own else entry['last_cpu']
            self.pool._charge(state, entry, cpu, elapsed, reason='released')
            entry.update(closed=True, status=status)
            state['events'].append({'event': 'resources_released', 'lease': self.token,
                                    'stage': entry['stage'], 'status': status})
            self.entry = dict(entry)
        self.closed = True

    def __exit__(self, error_type, error, traceback):
        self.close(status='failed' if error_type else 'completed')
        return False


class WorkerLease:
    def __init__(self, pool, token, cpu_baseline, phase, entry):
        self.pool, self.token, self.cpu_baseline, self.phase = pool, token, cpu_baseline, phase
        self.closed, self.last_probe, self.last_health = False, float('-inf'), None
        self.entry, self.expenses = dict(entry), None

    def __enter__(self):
        return self

    def resize(self, *, cpu_threads=None, ram_limit=None, vram_limit=None,
               disk_limit=None):
        """Shrink this live reservation; expansion requires close/reacquire.

        The owner must first apply any matching thread-pool/runtime change.  A
        smaller reservation is an enforceable ceiling, not permission for the
        process to keep consuming the old allowance.
        """
        if self.closed:
            raise ValueError('resource lease already closed')
        requested = {
            'cpu_threads': cpu_threads,
            'ram_limit': ram_limit,
            'vram_limit': vram_limit,
            'disk_limit': disk_limit,
        }
        if all(value is None for value in requested.values()):
            raise ValueError('resize requires at least one resource')
        pool, usage = self.pool, self.pool.job.usage()
        health, now = pool.snapshot(), pool.clock()
        pool._health(health)
        own = next((p for p in health['processes'] if p['pid'] == os.getpid()), None)
        if own is None or not own.get('created') or own['created'] != self.entry['created']:
            raise WorkerBusy('lease resize requires the owning process identity')
        with pool._locked() as state:
            entry = state['leases'][self.token]
            if entry['closed']:
                raise ValueError('registry lease already closed')
            if entry['pid'] != own['pid'] or entry['created'] != own['created']:
                raise PermissionError('only the lease owner may resize it')
            targets = {key: entry[key] if value is None else value
                       for key, value in requested.items()}
            for key, value in targets.items():
                minimum = 0 if key == 'vram_limit' else 1
                if type(value) is not int or value < minimum:
                    raise ValueError('invalid resized ' + key)
                if value > entry[key]:
                    raise ValueError('lease expansion requires close/reacquire')
            if entry['gpu'] and targets['vram_limit'] == 0:
                raise ValueError('use yield_gpu to release the CUDA slot')
            cpu = usage['cpu_seconds'] - self.cpu_baseline
            wall = now - entry['started']
            pool._charge(state, entry, cpu, wall, reason='sample')
            members = _descendants(health['processes'], entry['pid'])
            resident = sum(p.get('rss_bytes', 0) for p in health['processes']
                           if p['pid'] in members)
            entry['peak_ram_bytes'] = max(entry['peak_ram_bytes'],
                                          usage['peak_ram_bytes'], resident)
            owned_disk = _disk_bytes(_owned_path(
                pool.root, pool.policy['workers'][entry['worker_id']]['output_directory']))
            if entry['peak_ram_bytes'] > targets['ram_limit']:
                raise WorkerBusy('resized RAM below observed peak')
            if owned_disk > targets['disk_limit']:
                raise WorkerBusy('resized disk below owned bytes')
            if entry['gpu'] and targets['vram_limit'] < entry['vram_limit']:
                used_vram = health['gpu_total_bytes'] - health['gpu_free_bytes']
                if used_vram > entry['gpu_baseline_bytes'] + targets['vram_limit']:
                    raise WorkerBusy('resized VRAM below observed device use')
            before = {key: entry[key] for key in targets}
            entry.update(targets)
            state['events'].append({
                'event': 'lease_resized', 'lease': entry['id'],
                'worker': entry['worker_id'], 'stage': entry['stage'],
                'before': before, 'after': dict(targets),
            })
            self.entry = dict(entry)
            self.expenses = {key: dict(value) for key, value in state['expenses'].items()}
        return {key: self.entry[key] for key in targets}

    def yield_gpu(self, *, quiesced=False):
        """Permanently release this lease's CUDA slot after owner quiescence."""
        if quiesced is not True:
            raise PermissionError('GPU yield requires an explicit quiesced=True assertion')
        if self.closed:
            raise ValueError('resource lease already closed')
        pool, usage = self.pool, self.pool.job.usage()
        health, now = pool.snapshot(), pool.clock()
        pool._health(health)
        own = next((p for p in health['processes'] if p['pid'] == os.getpid()), None)
        if own is None or not own.get('created') or own['created'] != self.entry['created']:
            raise WorkerBusy('GPU yield requires the owning process identity')
        with pool._locked() as state:
            entry = state['leases'][self.token]
            if entry['closed']:
                raise ValueError('registry lease already closed')
            if entry['pid'] != own['pid'] or entry['created'] != own['created']:
                raise PermissionError('only the lease owner may yield GPU')
            if not entry['gpu']:
                return {'gpu': False, 'vram_limit': 0}
            pool._charge(state, entry, usage['cpu_seconds'] - self.cpu_baseline,
                         now - entry['started'], reason='sample')
            before = {'gpu': entry['gpu'], 'vram_limit': entry['vram_limit']}
            entry['gpu'], entry['vram_limit'] = False, 0
            state['events'].append({
                'event': 'lease_gpu_yielded', 'lease': entry['id'],
                'worker': entry['worker_id'], 'stage': entry['stage'],
                'before': before, 'after': {'gpu': False, 'vram_limit': 0},
                'owner_asserted_quiesced': True,
            })
            self.entry = dict(entry)
            self.expenses = {key: dict(value) for key, value in state['expenses'].items()}
        return {'gpu': False, 'vram_limit': 0}

    def check(self, *, phase=None, force=False):
        if self.closed:
            raise ValueError('resource lease already closed')
        if phase is not None:
            if phase not in ('work', 'recovery', 'completion'):
                raise ValueError('invalid budget phase')
            self.phase = phase
        pool, usage = self.pool, self.pool.job.usage()
        now = pool.clock()
        if not all(_finite(usage.get(k)) for k in ('cpu_seconds', 'peak_ram_bytes', 'active_processes')):
            raise ValueError('invalid Job telemetry')
        if (not force and self.expenses is not None
                and now - self.last_probe < pool.policy['limits']['health_poll_seconds']):
            # No disk scan, JSON/fsync, process enumeration or nvidia-smi in the
            # hot chunk loop. Bound checks use the last persisted global sample.
            cpu, wall = usage['cpu_seconds'] - self.cpu_baseline, now - self.entry['started']
            if cpu < self.entry['last_cpu'] or wall < self.entry['last_wall']:
                raise ValueError('regressed resource counters')
            key = self.entry['worker_id'] + ':' + self.entry['stage']
            old = self.expenses.get(key, {'cpu_seconds': 0., 'wall_seconds': 0., 'gpu_seconds': 0.})
            used = dict(old)
            used['cpu_seconds'] += cpu - self.entry['last_cpu']
            used['wall_seconds'] += wall - self.entry['last_wall']
            used['gpu_seconds'] += (wall - self.entry['last_wall']) if self.entry['gpu'] else 0.
            try:
                pool._budget({'expenses': {**self.expenses, key: used}},
                             self.entry['worker_id'], self.entry['stage'], self.phase)
                if usage['peak_ram_bytes'] > self.entry['ram_limit']:
                    raise WorkerBudgetExceeded('worker process-tree RAM')
            except WorkerBudgetExceeded:
                return self.check(force=True)  # persist the exact expense before raising
            return {'cpu_seconds': cpu, 'wall_seconds': wall, 'peak_ram_bytes': usage['peak_ram_bytes']}
        self.last_health, self.last_probe = pool.snapshot(), now
        pool._health(self.last_health)
        problem = None
        with pool._locked() as state:
            entry = state['leases'][self.token]
            if entry['closed']:
                raise ValueError('registry lease already closed')
            pool._charge(state, entry, usage['cpu_seconds'] - self.cpu_baseline,
                         now - entry['started'], reason='sample')
            members = _descendants(self.last_health['processes'], entry['pid'])
            resident_ram = sum(p.get('rss_bytes', 0) for p in self.last_health['processes'] if p['pid'] in members)
            entry['peak_ram_bytes'] = max(entry['peak_ram_bytes'], usage['peak_ram_bytes'], resident_ram)
            # Preserve sampled descendant identities for orphan detection.
            cluster = _descendants(self.last_health['processes'], entry['pid'])
            entry['children'] = [dict(pid=p['pid'], created=p['created']) for p in self.last_health['processes']
                                 if p['pid'] in cluster and p['pid'] != entry['pid'] and p.get('created')]
            try:
                pool._budget(state, entry['worker_id'], entry['stage'], self.phase)
                limits, health = pool.policy['limits'], self.last_health
                if entry['peak_ram_bytes'] > entry['ram_limit']:
                    raise WorkerBudgetExceeded('worker process-tree RAM')
                disk = {key: _disk_bytes(_owned_path(pool.root, w['output_directory']))
                        for key, w in pool.policy['workers'].items()}
                if (disk[entry['worker_id']] > entry['disk_limit']
                        or sum(disk.values()) + _disk_bytes(pool.directory) > limits['max_owned_disk_bytes']
                        or health['disk_free_bytes'] < limits['minimum_free_disk_bytes']):
                    raise WorkerBudgetExceeded('owned/free disk')
                if entry['gpu'] and (health['gpu_free_bytes'] < limits['minimum_free_vram_bytes']
                        or health['gpu_total_bytes'] - health['gpu_free_bytes']
                        > entry['gpu_baseline_bytes'] + entry['vram_limit']):
                    raise WorkerBudgetExceeded('device VRAM/reserve')
                if health['ram_available_bytes'] < limits['minimum_available_ram_bytes']:
                    raise WorkerBudgetExceeded('system RAM reserve')
            except WorkerBudgetExceeded as error:
                problem = error  # Persist counters before raising; never reset on retry.
            self.entry = dict(entry)
            self.expenses = {key: dict(value) for key, value in state['expenses'].items()}
        if problem:
            raise problem
        return {'cpu_seconds': usage['cpu_seconds'] - self.cpu_baseline,
                'wall_seconds': now - entry['started'], 'peak_ram_bytes': usage['peak_ram_bytes']}

    def health_snapshot(self):
        self.check(force=True)
        return dict(self.last_health)

    def close(self, *, status='completed'):
        if self.closed:
            return
        error = None
        try:
            self.check(force=True)
        except (WorkerBudgetExceeded, WorkerBusy, OSError) as failure:
            error, status = failure, 'failed'
        # CPU/elapsed are still collected if a health probe failed.
        pool, usage = self.pool, self.pool.job.usage()
        if usage['active_processes'] > 1:
            raise WorkerBusy('join owned children before releasing their reservation')
        with pool._locked() as state:
            entry = state['leases'][self.token]
            pool._charge(state, entry, usage['cpu_seconds'] - self.cpu_baseline,
                         pool.clock() - entry['started'], reason='released')
            entry['closed'], entry['status'] = True, status
        self.closed = True
        if error:
            raise error

    def __exit__(self, error_type, error, traceback):
        try:
            self.close(status='failed' if error_type else 'completed')
        except (WorkerBudgetExceeded, WorkerBusy, OSError):
            if error_type is None:
                raise
        return False
