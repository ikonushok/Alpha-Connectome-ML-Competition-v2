"""Synthetic concurrency/admission contracts; no external data or scientific fit."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from alpha_connectome import research_parallel as parallel


GIB = 1024**3
POLICY = Path(__file__).resolve().parents[1] / 'configs/parallel_workers_v1.json'


def child_environment():
    env = dict(os.environ)
    env['PYTHONPATH'] = str(POLICY.parent.parent / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    return env


class FakeJob:
    def __init__(self, ram):
        self.cpu, self.memory, self.active = 0., 1024**2, 1

    def usage(self):
        return {'cpu_seconds': self.cpu, 'peak_ram_bytes': self.memory,
                'active_processes': self.active}


@pytest.fixture
def harness(tmp_path, monkeypatch):
    policy = json.loads(POLICY.read_text(encoding='utf-8'))
    policy['execution_enabled'] = True
    policy['validation_status'] = 'passed_synthetic_fixture'
    config = tmp_path / 'configs/policy.json'
    config.parent.mkdir()
    config.write_text(json.dumps(policy), encoding='utf-8')
    env = {'time': 0., 'pid': 1001, 'probes': 0}
    health = {'host_visibility_confirmed': True, 'gpu_available': True,
              'gpu_total_bytes': 16 * GIB, 'gpu_free_bytes': 15 * GIB,
              'ram_available_bytes': 64 * GIB, 'disk_free_bytes': 200 * GIB,
              'logical_cpus': 20, 'processes': []}

    def process(pid, created=None, parent=0):
        return {'pid': pid, 'created': created or str(pid), 'parent_pid': parent,
                'name': 'python.exe', 'rss_bytes': GIB}

    health['processes'] = [process(1001)]

    def snapshot():
        env['probes'] += 1
        return copy.deepcopy(health)

    monkeypatch.setattr(parallel.os, 'getpid', lambda: env['pid'])

    def pool(pid=1001):
        env['pid'] = pid
        return parallel.WorkerPool(config, snapshot=snapshot, clock=lambda: env['time'], job_factory=FakeJob)

    return config, policy, health, env, process, pool


def read_state(pool):
    return json.loads(pool.state_path.read_text(encoding='utf-8'))


def test_foreign_python_is_telemetry_but_visibility_is_required(harness):
    config, policy, health, env, process, make_pool = harness
    pool = make_pool()
    health['processes'].append(process(9000))
    with pool.acquire('shared', 'A06'):
        pass
    health['processes'].pop()
    health['host_visibility_confirmed'] = False
    with pytest.raises(parallel.WorkerBusy, match='visibility'):
        pool.acquire('shared', 'A06')


def test_system_snapshot_retries_transient_process_detail_race(tmp_path, monkeypatch):
    from alpha_connectome import research_scale_resources as resources

    processes = [
        {'pid': 1001, 'parent_pid': 0, 'name': 'python.exe'},
        {'pid': 3004, 'parent_pid': 1001, 'name': 'python.exe'},
    ]
    health = {'ram_available_bytes': 64 * GIB, 'disk_free_bytes': 200 * GIB}
    calls = {1001: 0, 3004: 0}

    def details(pid):
        calls[pid] += 1
        if pid == 3004 and calls[pid] == 1:
            raise OSError('process telemetry unavailable: 3004')
        return {'created': str(pid), 'rss_bytes': GIB, 'cpu_seconds': 0.0}

    monkeypatch.setattr(parallel, '_HOST_VISIBILITY_CONFIRMED', True)
    monkeypatch.setattr(resources, 'windows_health_snapshot', lambda directory: dict(health))
    monkeypatch.setattr(resources, '_windows_processes', lambda: copy.deepcopy(processes))
    monkeypatch.setattr(parallel, '_process_details', details)

    snapshot = parallel.system_snapshot(tmp_path)

    assert calls[3004] == 2
    assert next(item for item in snapshot['processes'] if item['pid'] == 3004)['created'] == '3004'

    def persistent_failure(pid):
        if pid == 3004:
            raise OSError('persistent process telemetry failure: 3004')
        return {'created': str(pid), 'rss_bytes': GIB, 'cpu_seconds': 0.0}

    monkeypatch.setattr(parallel, '_process_details', persistent_failure)
    with pytest.raises(OSError, match='persistent process telemetry failure: 3004'):
        parallel.system_snapshot(tmp_path)


def test_system_snapshot_tolerates_lingering_exited_process(tmp_path, monkeypatch):
    from alpha_connectome import research_scale_resources as resources

    processes = [
        {'pid': 1001, 'parent_pid': 0, 'name': 'python.exe'},
        {'pid': 3004, 'parent_pid': 1001, 'name': 'python.exe'},
    ]
    health = {'ram_available_bytes': 64 * GIB, 'disk_free_bytes': 200 * GIB}
    inventories = {'count': 0}

    def inventory():
        inventories['count'] += 1
        if inventories['count'] <= 3:
            return copy.deepcopy(processes)
        return [copy.deepcopy(processes[0])]

    def details(pid):
        if pid == 3004:
            raise OSError('process telemetry unavailable: 3004')
        return {'created': str(pid), 'rss_bytes': GIB, 'cpu_seconds': 0.0}

    monkeypatch.setattr(parallel, '_HOST_VISIBILITY_CONFIRMED', True)
    monkeypatch.setattr(resources, 'windows_health_snapshot', lambda directory: dict(health))
    monkeypatch.setattr(resources, '_windows_processes', inventory)
    monkeypatch.setattr(parallel, '_process_details', details)

    snapshot = parallel.system_snapshot(tmp_path)

    assert inventories['count'] == 4
    assert {item['pid'] for item in snapshot['processes']} == {1001}


def test_disabled_policy_does_not_create_coordination_or_evidence(harness):
    config, policy, health, env, process, make_pool = harness
    policy['execution_enabled'] = False
    config.write_text(json.dumps(policy), encoding='utf-8')
    pool = make_pool()
    with pytest.raises(parallel.WorkerBusy, match='disabled'):
        pool.acquire('shared', 'A06')
    assert not pool.directory.exists()
    assert not (pool.root / policy['workers']['shared']['output_directory']).exists()


def test_cpu_and_gpu_workers_share_resources_without_eviction(harness):
    config, policy, health, env, process, make_pool = harness
    first = make_pool()
    gpu = first.acquire('shared', 'A06')
    gpu.check()
    health['processes'].append(process(1002))
    second = make_pool(1002)
    health['ram_available_bytes'] = 18 * GIB
    with pytest.raises(parallel.WorkerBusy, match='RAM'):
        second.acquire('residual_lgb', 'A10L')
    assert not read_state(first)['leases'][gpu.token]['closed']
    health['ram_available_bytes'] = 64 * GIB
    cpu = second.acquire('residual_lgb', 'A10L')
    assert sum(not e['closed'] for e in read_state(first)['leases'].values()) == 2
    with pytest.raises(parallel.WorkerBusy, match='already admitted'):
        second.acquire('residual_lgb', 'A10L')
    cpu.close()
    env['pid'] = 1001
    gpu.close()


def test_cpu_only_preparation_does_not_consume_gpu_budget(harness):
    config, policy, health, env, process, make_pool = harness
    pool = make_pool()
    lease = pool.acquire('shared', 'preparation')
    env['time'] = 5
    pool.job.cpu = 1
    lease.check(force=True)
    assert read_state(pool)['expenses']['shared:preparation']['gpu_seconds'] == 0
    lease.close()
    with pytest.raises(ValueError, match='CUDA'):
        make_pool().acquire('residual_lgb', 'A10L', cuda=True)


def test_owner_can_shrink_live_reservation_append_only(harness):
    config, policy, health, env, process, make_pool = harness
    worker = policy['workers']['shared']
    pool = make_pool()
    lease = pool.acquire('shared', 'A06')
    resized = lease.resize(
        cpu_threads=max(1, worker['cpu_threads'] // 2),
        ram_limit=worker['max_ram_bytes'] // 2,
        vram_limit=worker['max_vram_bytes'] // 2,
        disk_limit=worker['max_disk_bytes'] // 2,
    )
    state = read_state(pool)
    entry = state['leases'][lease.token]
    assert {key: entry[key] for key in resized} == resized
    assert state['events'][-1]['event'] == 'lease_resized'
    assert state['events'][-1]['before']['cpu_threads'] == worker['cpu_threads']
    with pytest.raises(ValueError, match='expansion'):
        lease.resize(cpu_threads=worker['cpu_threads'])
    lease.close()


def test_resize_rejects_limit_below_observed_usage(harness):
    config, policy, health, env, process, make_pool = harness
    pool = make_pool()
    lease = pool.acquire('shared', 'A06')
    pool.job.memory = 9 * GIB
    with pytest.raises(parallel.WorkerBusy, match='observed peak'):
        lease.resize(ram_limit=8 * GIB)
    assert read_state(pool)['leases'][lease.token]['ram_limit'] == (
        policy['workers']['shared']['max_ram_bytes'])
    lease.close()


def test_owner_can_terminally_yield_gpu_slot(harness):
    config, policy, health, env, process, make_pool = harness
    pool = make_pool()
    lease = pool.acquire('shared', 'A06')
    with pytest.raises(PermissionError, match='quiesced'):
        lease.yield_gpu()
    assert lease.yield_gpu(quiesced=True) == {'gpu': False, 'vram_limit': 0}
    state = read_state(pool)
    assert state['leases'][lease.token]['gpu'] is False
    assert state['leases'][lease.token]['vram_limit'] == 0
    assert state['events'][-1]['event'] == 'lease_gpu_yielded'
    lease.check(force=True)
    lease.close()


def test_resized_reservation_is_used_by_next_admission(harness):
    config, policy, health, env, process, make_pool = harness
    first = make_pool()
    lease = first.acquire('lgb_a11', 'A11L_meta')
    health['processes'].append(process(1002))
    second = make_pool(1002)
    with pytest.raises(parallel.WorkerBusy, match='reserved cpu_threads'):
        second.acquire('cat_a11_a12', 'preparation')
    env['pid'] = 1001
    lease.resize(cpu_threads=4, ram_limit=16 * GIB, disk_limit=47 * GIB)
    admitted = make_pool(1002).acquire('cat_a11_a12', 'preparation')
    admitted.close()
    env['pid'] = 1001
    lease.close()


def test_non_owner_cannot_resize_or_yield_lease(harness):
    config, policy, health, env, process, make_pool = harness
    pool = make_pool()
    lease = pool.acquire('shared', 'A06')
    health['processes'].append(process(1002))
    env['pid'] = 1002
    with pytest.raises(parallel.WorkerBusy, match='owning process'):
        lease.resize(cpu_threads=1)
    with pytest.raises(parallel.WorkerBusy, match='owning process'):
        lease.yield_gpu(quiesced=True)
    env['pid'] = 1001
    lease.close()


def test_cat_specialists_parallel_profile_fits_exact_host_floors(harness):
    config, policy, health, env, process, make_pool = harness
    worker = policy['workers']['cat_a11_a12']
    assert worker['max_ram_bytes'] == 32 * GIB
    assert worker['max_disk_bytes'] == 64 * GIB
    assert policy['limits']['minimum_available_ram_bytes'] == 8 * GIB
    assert policy['limits']['minimum_free_disk_bytes'] == 32 * GIB
    # The synthetic owner already has 1 GiB resident, so only 31 GiB of the
    # 32 GiB worker cap remains to reserve on top of the 8 GiB host floor.
    health['ram_available_bytes'] = 39 * GIB
    health['disk_free_bytes'] = 96 * GIB
    lease = make_pool().acquire('cat_a11_a12', 'preparation')
    lease.close()
    health['ram_available_bytes'] = 39 * GIB - 1
    with pytest.raises(parallel.WorkerBusy, match='RAM'):
        make_pool().acquire('cat_a11_a12', 'preparation')


def test_known_launcher_is_not_a_second_experiment(harness):
    config, policy, health, env, process, make_pool = harness
    health['processes'] = [process(900), process(1001, parent=900)]
    pool = make_pool()
    with pool.acquire('shared', 'A06'):
        assert len(read_state(pool)['leases']) == 1


def test_live_worker_is_not_expired_by_heartbeat_age(harness):
    config, policy, health, env, process, make_pool = harness
    first = make_pool()
    lease = first.acquire('shared', 'A06')
    env['time'] = 1000
    with pytest.raises(parallel.WorkerBusy, match='already admitted'):
        first.acquire('shared', 'A06')
    assert not read_state(first)['leases'][lease.token]['closed']
    lease.close()


def test_pid_reuse_does_not_authorize_new_process_and_crash_is_charged(harness):
    config, policy, health, env, process, make_pool = harness
    first = make_pool()
    lease = first.acquire('shared', 'A06')
    env['time'] = 5
    health['processes'] = [process(1001, created='replacement'), process(1002)]
    second = make_pool(1002)
    new_lease = second.acquire('residual_lgb', 'A10L')
    state = read_state(first)
    assert state['leases'][lease.token]['closed']
    assert state['expenses']['shared:A06']['cpu_seconds'] == 100
    assert state['expenses']['shared:A06']['gpu_seconds'] == 5
    assert any(e['event'] == 'dead_worker_conservative_charge' for e in state['events'])
    new_lease.close()


def test_failed_attempts_accumulate_and_reserve_is_not_reset(harness):
    config, policy, health, env, process, make_pool = harness
    policy['enforce_time_budgets'] = True  # Explicit opt-in only, never the actual default.
    b = policy['workers']['shared']['stages']['preparation']
    old = dict(b)
    b.update(expected_cpu_seconds=3600, max_cpu_seconds=10800, reserve_cpu_seconds=3600,
             protected_completion_cpu_seconds=3600)
    for key, value in b.items():
        policy['cumulative_budget'][key] += value - old[key]
    config.write_text(json.dumps(policy), encoding='utf-8')
    pool = make_pool()
    first = pool.acquire('shared', 'preparation')
    pool.job.cpu = 2000
    first.close(status='failed')
    second = pool.acquire('shared', 'preparation')
    pool.job.cpu = 4000
    with pytest.raises(parallel.WorkerBudgetExceeded, match='budget/reserve'):
        second.check(force=True)
    assert read_state(pool)['expenses']['shared:preparation']['cpu_seconds'] == 4000
    second.check(phase='recovery', force=True)
    second.close(status='failed')
    with pytest.raises(parallel.WorkerBudgetExceeded):
        pool.acquire('shared', 'preparation')
    assert read_state(pool)['expenses']['shared:preparation']['cpu_seconds'] == 4000


def test_planning_time_estimates_never_stop_current_policy(harness):
    config, policy, health, env, process, make_pool = harness
    assert policy['enforce_time_budgets'] is False
    pool = make_pool()
    lease = pool.acquire('shared', 'A06')
    env['time'] = policy['cumulative_budget']['max_wall_seconds'] + 1
    pool.job.cpu = policy['cumulative_budget']['max_cpu_seconds'] + 1
    lease.check(force=True)
    lease.close()
    assert read_state(pool)['expenses']['shared:A06']['cpu_seconds'] == pool.job.cpu


def test_hot_checks_do_not_spawn_probes_or_write_per_chunk(harness):
    config, policy, health, env, process, make_pool = harness
    pool = make_pool()
    lease = pool.acquire('shared', 'A06')
    lease.check()
    probes, events = env['probes'], len(read_state(pool)['events'])
    for _ in range(500):
        pool.job.cpu += .001
        lease.check()
    assert env['probes'] == probes
    assert len(read_state(pool)['events']) == events
    lease.close()
    assert read_state(pool)['expenses']['shared:A06']['cpu_seconds'] == pytest.approx(.5)
    audit = parallel.verify_resource_journal(pool.journal_path)
    assert audit['expenses']['shared:A06']['cpu_seconds'] == pytest.approx(.5)


def test_crash_between_journal_and_state_mirror_does_not_lose_expense(harness, monkeypatch):
    config, policy, health, env, process, make_pool = harness
    pool = make_pool()
    lease = pool.acquire('shared', 'A06')
    pool.job.cpu = 3
    original = parallel._atomic_json
    monkeypatch.setattr(parallel, '_atomic_json', lambda *args: (_ for _ in ()).throw(OSError('mirror failure')))
    with pytest.raises(OSError, match='mirror failure'):
        lease.check(force=True)
    monkeypatch.setattr(parallel, '_atomic_json', original)
    lease.check(force=True)
    assert read_state(pool)['expenses']['shared:A06']['cpu_seconds'] == 3
    assert parallel.verify_resource_journal(pool.journal_path)['expenses']['shared:A06']['cpu_seconds'] == 3
    lease.close()


def test_later_stage_credits_only_same_live_cuda_context(harness):
    config, policy, health, env, process, make_pool = harness
    pool = make_pool()
    with pool.acquire('shared', 'A06'):
        pass
    health['gpu_free_bytes'] = 12 * GIB  # cached CUDA allocations persist between stages
    with pool.acquire('shared', 'A07'):
        pass
    health['processes'] = [process(1002)]
    with pytest.raises(parallel.WorkerBusy, match='VRAM'):
        make_pool(1002).acquire('shared', 'A07')


def test_owned_outputs_still_count_after_worker_exit(harness, monkeypatch):
    config, policy, health, env, process, make_pool = harness
    occupied = (policy['limits']['max_owned_disk_bytes']
                - policy['workers']['residual_lgb']['max_disk_bytes'] + GIB)
    monkeypatch.setattr(
        parallel, '_disk_bytes', lambda path: occupied if 'shared_' in str(path) else 0)
    with pytest.raises(parallel.WorkerBusy, match='disk'):
        make_pool().acquire('residual_lgb', 'A10L')


def test_no_release_while_owned_child_is_alive(harness):
    config, policy, health, env, process, make_pool = harness
    pool = make_pool()
    lease = pool.acquire('shared', 'A06')
    pool.job.active = 2
    with pytest.raises(parallel.WorkerBusy, match='children'):
        lease.close()
    assert not read_state(pool)['leases'][lease.token]['closed']
    pool.job.active = 1
    lease.close()


def test_bad_owned_path_and_changed_policy_are_rejected(harness):
    config, policy, health, env, process, make_pool = harness
    pool = make_pool()
    with pool.acquire('shared', 'A06'):
        pass
    policy['workers']['shared']['output_directory'] = '../outside'
    config.write_text(json.dumps(policy), encoding='utf-8')
    with pytest.raises(ValueError, match='owned path'):
        make_pool()
    policy['workers']['shared']['output_directory'] = 'artifacts/runs/other_owned'
    config.write_text(json.dumps(policy), encoding='utf-8')
    with pytest.raises(ValueError, match='policy changed'):
        make_pool().acquire('shared', 'A06')


def test_document_lock_serializes_two_real_processes(tmp_path):
    config = tmp_path / 'configs/policy.json'
    config.parent.mkdir()
    config.write_text(POLICY.read_text(encoding='utf-8'), encoding='utf-8')
    counter = tmp_path / 'counter.txt'
    counter.write_text('0', encoding='utf-8')
    code = '''import sys,time
from pathlib import Path
from alpha_connectome.research_parallel import WorkerPool
p=WorkerPool(sys.argv[1]); target=Path(sys.argv[2])
for _ in range(8):
    with p.document_lock():
        value=int(target.read_text()); time.sleep(.015); target.write_text(str(value+1))
'''
    children = [subprocess.Popen([sys.executable, '-c', code, str(config), str(counter)],
                                 env=child_environment()) for _ in range(2)]
    try:
        assert [child.wait(timeout=20) for child in children] == [0, 0]
        assert counter.read_text(encoding='utf-8') == '16'
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)


@pytest.mark.skipif(os.name != 'nt', reason='Windows Job accounting')
def test_native_job_accounts_exited_child_cpu():
    code = r'''import subprocess,sys,time,json
from alpha_connectome.research_parallel import _WindowsJob
job=_WindowsJob(2**30)
before=job.usage()['cpu_seconds']; own=time.process_time()
subprocess.run([sys.executable,'-c','import time; end=time.process_time()+.15\nwhile time.process_time()<end: pass'],check=True)
elapsed_own=time.process_time()-own
after=job.usage()
print(json.dumps({'tree':after['cpu_seconds']-before,'own':elapsed_own,'active':after['active_processes'],'ram':after['peak_ram_bytes']}))
'''
    result = subprocess.run([sys.executable, '-c', code], text=True, capture_output=True,
                            timeout=20, env=child_environment())
    assert result.returncode == 0, result.stderr
    usage = json.loads(result.stdout)
    assert usage['tree'] - usage['own'] >= .1
    assert usage['active'] == 1
    assert usage['ram'] > 0


def test_two_real_processes_cannot_reserve_same_gpu_worker(tmp_path):
    config = tmp_path / 'configs/policy.json'
    config.parent.mkdir()
    policy = json.loads(POLICY.read_text(encoding='utf-8'))
    policy['execution_enabled'] = True
    policy['validation_status'] = 'passed_synthetic_fixture'
    config.write_text(json.dumps(policy), encoding='utf-8')
    code = '''import sys,os,time,json
from pathlib import Path
from alpha_connectome.research_parallel import WorkerPool,WorkerBusy
root=Path(sys.argv[1]); config=Path(sys.argv[2]); index=sys.argv[3]
(root/('ready'+index)).write_text(str(os.getpid()))
deadline=time.monotonic()+15
while not (root/'go').exists():
    if time.monotonic()>deadline: raise RuntimeError('barrier timeout')
    time.sleep(.01)
class Job:
    def __init__(self,ram): pass
    def usage(self): return {'cpu_seconds':0.,'peak_ram_bytes':1024,'active_processes':1}
def snapshot():
    pids=[int(p.read_text()) for p in root.glob('ready*')]
    return {'host_visibility_confirmed':True,'gpu_available':True,'gpu_total_bytes':16*2**30,
            'gpu_free_bytes':15*2**30,'ram_available_bytes':64*2**30,'disk_free_bytes':200*2**30,
            'logical_cpus':20,'processes':[{'pid':p,'created':str(p),'name':'worker.exe','parent_pid':0} for p in pids]}
pool=WorkerPool(config,snapshot=snapshot,job_factory=Job)
try:
    with pool.acquire('shared','A06'):
        (root/('out'+index)).write_text('admitted')
        while not (root/'release').exists():
            if time.monotonic()>deadline: raise RuntimeError('release timeout')
            time.sleep(.01)
except WorkerBusy:
    (root/('out'+index)).write_text('busy')
'''
    children = [subprocess.Popen([sys.executable, '-c', code, str(tmp_path), str(config), str(i)],
                                 env=child_environment()) for i in range(2)]
    deadline = time.monotonic() + 15
    try:
        while len(list(tmp_path.glob('ready*'))) < 2:
            assert time.monotonic() < deadline
            time.sleep(.01)
        (tmp_path / 'go').write_text('go', encoding='utf-8')
        while len(list(tmp_path.glob('out*'))) < 2:
            assert time.monotonic() < deadline
            time.sleep(.01)
        assert sorted(p.read_text() for p in tmp_path.glob('out*')) == ['admitted', 'busy']
        (tmp_path / 'release').write_text('release', encoding='utf-8')
        assert [child.wait(timeout=10) for child in children] == [0, 0]
        journal = tmp_path / policy['registry_directory'] / 'accounting.jsonl'
        assert parallel.verify_resource_journal(journal)['records'] >= 3
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)
