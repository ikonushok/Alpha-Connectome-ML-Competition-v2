"""Synthetic stage reservations; no data, model fit, CUDA allocation or host pool."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from alpha_connectome import research_parallel as parallel


GIB = 2**30


@pytest.fixture
def stage_pool(tmp_path, monkeypatch):
    policy = {
        'schema': 'parallel_stage_requests_v1', 'budget': 'open',
        'execution_enabled': True, 'validation_status': 'passed_synthetic',
        'no_future_stage_reservations': True,
        'registry_directory': 'artifacts/coordination/research_v2_queue_v3',
        'limits': {'lock_timeout_seconds': 10, 'health_poll_seconds': 5},
        'host_reserve': dict(cpu_threads=0, ram_bytes=8*GIB, vram_bytes=2*GIB, disk_bytes=4*GIB),
        'workers': {},
    }
    for name, gpu in [('a', True), ('b', True), ('c', False)]:
        request = dict(cpu_threads=2, ram_bytes=4*GIB, vram_bytes=6*GIB if gpu else 0, disk_bytes=GIB)
        policy['workers'][name] = {
            'task_id': name, 'cpu_threads': 2, 'output_directory': 'artifacts/runs/'+name,
            'stages': {'stage': {'gpu': gpu, 'kind': 'inference' if gpu else 'preparation', 'request': request}},
        }
    path = tmp_path/'configs/policy.json'
    path.parent.mkdir()
    path.write_text(json.dumps(policy), encoding='utf-8')
    env = {'pid': 1001, 'time': 0., 'snapshot_fails': False}
    health = dict(host_visibility_confirmed=True, gpu_available=True, logical_cpus=20,
                  ram_available_bytes=48*GIB, disk_free_bytes=120*GIB,
                  gpu_free_bytes=15*GIB, gpu_total_bytes=16*GIB,
                  processes=[dict(pid=p, created=str(p), parent_pid=0, cpu_seconds=0., rss_bytes=GIB)
                             for p in [1001, 1002, 1003, 9000]])
    monkeypatch.setattr(parallel.os, 'getpid', lambda: env['pid'])
    def snapshot():
        if env['snapshot_fails']:
            raise OSError('synthetic probe failure')
        return deepcopy(health)
    def pool(pid):
        env['pid'] = pid
        return parallel.WorkerPool(path, snapshot=snapshot, clock=lambda: env['time'],
                                   job_factory=lambda _: pytest.fail('hard-cap Job must not be created'))
    return policy, path, env, health, pool


def test_two_gpu_stages_can_share_capacity_without_slot_limits(stage_pool):
    _, _, env, health, make = stage_pool
    a = make(1001).acquire('a', 'stage', cuda=True)
    b = make(1002).acquire('b', 'stage', cuda=True)
    assert a.entry['reservation_only'] and not a.entry['hard_limits_enforced']
    b.close()
    env['pid'] = 1001
    a.close()
    assert all(e['closed'] for e in json.loads(a.pool.state_path.read_text())['leases'].values())


def test_pending_vram_blocks_second_gpu_but_allows_cpu_backfill(stage_pool):
    _, _, env, health, make = stage_pool
    health['gpu_free_bytes'] = 13*GIB
    a = make(1001).acquire('a', 'stage')
    with pytest.raises(parallel.WorkerBusy, match='vram_bytes'):
        make(1002).acquire('b', 'stage')
    c = make(1003).acquire('c', 'stage', cuda=False)
    c.close()
    env['pid'] = 1001
    a.close()


def test_missing_gpu_creates_no_lease_and_cpu_can_start(stage_pool):
    _, _, env, health, make = stage_pool
    health['gpu_available'] = False
    with pytest.raises(parallel.WorkerBusy, match='GPU unavailable'):
        make(1001).acquire('a', 'stage')
    c = make(1003).acquire('c', 'stage', cuda=False)
    assert len(json.loads(c.pool.state_path.read_text())['leases']) == 1
    c.close()


def test_resident_ram_is_not_reserved_twice(stage_pool):
    _, _, env, health, make = stage_pool
    a = make(1001).acquire('a', 'stage')
    health['processes'][0]['rss_bytes'] = 4*GIB
    health['ram_available_bytes'] = 12*GIB
    c = make(1003).acquire('c', 'stage', cuda=False)
    c.close()
    env['pid'] = 1001
    a.close()


def test_reservations_release_on_exception_and_probe_failure(stage_pool):
    _, _, env, _, make = stage_pool
    pool = make(1001)
    with pytest.raises(RuntimeError, match='stage failed'):
        with pool.acquire('a', 'stage'):
            env['snapshot_fails'] = True
            raise RuntimeError('stage failed')
    state = json.loads(pool.state_path.read_text())
    assert all(x['closed'] and x['status'] == 'failed' for x in state['leases'].values())
    assert state['events'][-1]['event'] == 'resources_released'


def test_open_budget_has_no_cpu_or_wall_timeout_and_can_only_shrink(stage_pool):
    _, _, env, _, make = stage_pool
    lease = make(1001).acquire('a', 'stage')
    env['time'] = 10**8
    lease.check(force=True)
    lease.resize(ram_limit=GIB, cpu_threads=1)
    with pytest.raises(ValueError, match='expansion'):
        lease.resize(ram_limit=2*GIB)
    with pytest.raises(ValueError, match='quiesced'):
        lease.yield_gpu()
    lease.yield_gpu(quiesced=True)
    assert lease.entry['vram_limit'] == 0 and lease.entry['gpu'] is False
    lease.close()


def test_task_does_not_reserve_future_stage_or_whole_machine(stage_pool):
    policy, path, env, health, make = stage_pool
    policy['workers']['b']['task_id'] = 'a'
    path.write_text(json.dumps(policy))
    a = make(1001).acquire('a', 'stage')
    with pytest.raises(parallel.WorkerBusy, match='active stage'):
        make(1002).acquire('b', 'stage')
    env['pid'] = 1001
    a.close()
    health['logical_cpus'] = 2
    with pytest.raises(parallel.WorkerBusy, match='cpu_threads'):
        make(1001).acquire('a', 'stage')


def test_cpu_model_fit_and_added_budget_caps_are_rejected(stage_pool):
    policy, path, _, _, make = stage_pool
    policy['workers']['c']['stages']['stage']['kind'] = 'fit'
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match='require GPU'):
        make(1001)
    policy['workers']['c']['stages']['stage']['kind'] = 'preparation'
    policy['limits']['max_workers'] = 1
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match='caps'):
        make(1001)


def test_atomic_admission_across_real_processes_uses_only_synthetic_inventory(stage_pool):
    policy, path, _, _, _ = stage_pool
    policy['workers']['d'] = deepcopy(policy['workers']['b'])
    policy['workers']['d']['task_id'] = 'd'
    path.write_text(json.dumps(policy))
    directory = path.parent.parent
    script = directory/'synthetic_stage_worker.py'
    script.write_text('''
import json, os, pathlib, sys, time
from alpha_connectome.research_parallel import WorkerPool, WorkerBusy
config, worker = pathlib.Path(sys.argv[1]), sys.argv[2]
root = config.parent.parent
deadline = time.monotonic() + 20
(root/(worker+'.pid')).write_text(str(os.getpid()))
while not (root/'pids.json').exists():
    if time.monotonic() > deadline: raise RuntimeError('PID barrier timeout')
    time.sleep(.01)
def snapshot():
    pids = json.loads((root/'pids.json').read_text())
    return dict(host_visibility_confirmed=True, gpu_available=True, logical_cpus=20,
                ram_available_bytes=48*2**30, disk_free_bytes=120*2**30,
                gpu_free_bytes=15*2**30, gpu_total_bytes=16*2**30,
                processes=[dict(pid=p, created=str(p), parent_pid=0, cpu_seconds=0.,
                                rss_bytes=2**30) for p in pids])
pool = WorkerPool(config, snapshot=snapshot)
try:
    with pool.acquire(worker, 'stage', cuda=True):
        (root/(worker+'.result')).write_text('admitted')
        while not (root/'release').exists():
            if time.monotonic() > deadline: raise RuntimeError('release barrier timeout')
            time.sleep(.01)
except WorkerBusy:
    (root/(worker+'.result')).write_text('blocked')
''', encoding='utf-8')
    env = dict(os.environ)
    env['PYTHONPATH'] = str(Path(parallel.__file__).resolve().parents[1])
    children = [subprocess.Popen([sys.executable, str(script), str(path), name], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                for name in ('a', 'b', 'd')]
    try:
        deadline = time.monotonic() + 20
        while not all((directory/(name+'.pid')).exists() for name in ('a', 'b', 'd')):
            if time.monotonic() > deadline:
                pytest.fail('synthetic workers did not report their process identity')
            time.sleep(.01)
        (directory/'pids.json').write_text(json.dumps([
            int((directory/(name+'.pid')).read_text()) for name in ('a', 'b', 'd')]))
        while not all((directory/(name+'.result')).exists() for name in ('a', 'b', 'd')):
            if time.monotonic() > deadline:
                pytest.fail('synthetic workers did not report admission')
            time.sleep(.01)
        decisions = [(directory/(name+'.result')).read_text() for name in ('a', 'b', 'd')]
        assert sorted(decisions) == ['admitted', 'admitted', 'blocked']
    finally:
        (directory/'release').write_text('release owned synthetic stages')
        for child in children:
            out, err = child.communicate(timeout=25)
            assert child.returncode == 0, (out, err)
    state_path = directory/policy['registry_directory']/'state.json'
    state = json.loads(state_path.read_text())
    assert len(state['leases']) == 2
    assert all(entry['closed'] for entry in state['leases'].values())
