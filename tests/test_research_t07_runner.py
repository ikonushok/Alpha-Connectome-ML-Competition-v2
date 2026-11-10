"""Synthetic T07 barriers/statistics; real CUDA probe is separately leased."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from alpha_connectome import research_t07_runner as t07


def test_moments_clip_float32_and_pool_rows_without_fitting():
    a = np.array([[9, 9], [4, -.25], [-1, .75]], np.float64)
    m = np.array([[9, 9], [.5, .25], [1, -.5]], np.float32)
    y = np.array([[100, 100], [4, 1], [-.5, -2]], np.float32)
    mask = np.array([False, True, True])
    gram, linear, weight = t07.sequence_moments(a, m, y, mask)
    expected_g, expected_b, expected_w = np.zeros((2, 2, 2)), np.zeros((2, 2)), np.zeros(2)
    for row in (1, 2):
        for target in range(2):
            yt = float(np.clip(np.float32(y[row, target]), -2, 2))
            p = np.clip(np.array([a[row, target], m[row, target]], np.float32), -2, 2).astype(float)
            expected_g[target] += abs(yt)*np.outer(p, p)
            expected_b[target] += abs(yt)*yt*p
            expected_w[target] += abs(yt)
    np.testing.assert_array_equal(gram, expected_g)
    np.testing.assert_array_equal(linear, expected_b)
    np.testing.assert_array_equal(weight, expected_w)
    one = t07.sequence_moments(a[:2], m[:2], y[:2], mask[:2])
    two = t07.sequence_moments(a[2:], m[2:], y[2:], mask[2:])
    for total, x, z in zip((gram, linear, weight), one, two):
        np.testing.assert_array_equal(total, x+z)


def test_nonfinite_values_cannot_enter_moments():
    values = np.ones((3, 2), np.float32)
    y = values.copy()
    y[0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        t07.sequence_moments(values, values, y, np.array([False, True, True]))


@pytest.mark.parametrize("change", ["warmup", "missing", "dtype"])
def test_mask_contract_rejects_missing_rows(change):
    mask = np.arange(20000) >= 99
    if change == "warmup": mask[98] = True
    if change == "missing": mask[100] = False
    if change == "dtype": mask = mask.astype(int)
    with pytest.raises(ValueError, match="exactly"):
        t07.check_mask(mask)


def metrics():
    result = {name: dict(wp_t0=.4, wp_t1=.5, wp=.45, rows=2905546, undefined_targets=[])
              for name in t07.NAMES}
    result["candidate"].update(wp_t0=.41, wp_t1=.51, wp=.46)
    return result


@pytest.mark.parametrize("control", t07.NAMES[:-1])
def test_gate_requires_strict_win_over_every_control(control):
    result = metrics()
    assert t07.evaluation_gate(result)
    result[control]["wp"] = result["candidate"]["wp"]
    assert not t07.evaluation_gate(result)


@pytest.mark.parametrize("control,target", [(c, t) for c in ("a16", "mg14") for t in ("wp_t0", "wp_t1")])
def test_gate_rejects_target_regression_despite_mean_win(control, target):
    result = metrics()
    result["candidate"][target] = result[control][target] - 1e-8
    assert not t07.evaluation_gate(result)


def test_undefined_or_nonfinite_metrics_close_gate():
    result = metrics()
    result["candidate"]["undefined_targets"] = ["t0"]
    assert not t07.evaluation_gate(result)
    result = metrics()
    result["a16"]["wp"] = float("nan")
    assert not t07.evaluation_gate(result)


def authorization():
    return {"schema": "research_v2_t07_authorization_v1", "freeze_sha256": "a"*64,
            "status": "authorized", "user_command": "explicit exact SHA command",
            "stages": list(t07.INITIAL_STAGES), "permissions": {
                "selection_targets": True, "selection_moments": True, "gpu_fit": True,
                "gpu_inference": True, "evaluation_targets": True, "evaluation_scoring": True}}


def seal(output, stage, freeze_sha, outputs):
    value = {"freeze_sha256": freeze_sha, "stage": stage, "outputs": outputs}
    t07.ledger(output, "stage_outputs_sealed", seal=value)
    t07.write(output / f"{stage}.complete.json", value)


@pytest.mark.parametrize("change", ["sha", "stage", "command", "permission", "status"])
def test_authorization_fail_closed(change):
    auth = authorization()
    if change == "sha": auth["freeze_sha256"] = "b"*64
    if change == "stage": auth["stages"] = []
    if change == "command": auth["user_command"] = ""
    if change == "permission": auth["permissions"]["gpu_fit"] = False
    if change == "status": auth["status"] = "proposed"
    with pytest.raises(PermissionError):
        t07.authority({}, "a"*64, auth, "selection_solve_seal")


def test_initial_permission_cannot_open_u512():
    auth = authorization()
    with pytest.raises(PermissionError):
        t07.authority({}, "a"*64, auth, "u512_apply")
    auth["stages"] += list(t07.U512_STAGES)
    auth["permissions"]["u512"] = True
    with pytest.raises(PermissionError, match="separate exact"):
        t07.authority({"contract": {"comparison": {}}}, "a"*64, auth, "u512_apply")


def test_stage_barrier_rejects_unsealed_previous_stage(tmp_path):
    with pytest.raises(PermissionError, match="previous stage"):
        t07.prerequisite(tmp_path, "evaluation_apply", "a"*64)


def test_negative_eval_never_opens_u512(tmp_path, monkeypatch):
    monkeypatch.setattr(t07, "ROOT", tmp_path)
    t07.write(tmp_path / "result.json", {"gate_pass": False})
    seal(tmp_path, "evaluation_score_seal", "a"*64, {"result": t07.ref(tmp_path / "result.json")})
    with pytest.raises(PermissionError, match="negative Evaluation"):
        t07.prerequisite(tmp_path, "u512_apply", "a"*64)


def test_seal_detects_modified_outputs_and_wrong_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(t07, "ROOT", tmp_path)
    target = tmp_path / "weights.json"
    t07.write(target, {"weights": [0.5, 0.5]})
    seal(tmp_path, "selection_solve_seal", "a"*64, {"selection": t07.ref(target)})
    assert t07.completed(tmp_path, "selection_solve_seal", "a"*64)
    with pytest.raises(ValueError, match="freeze"):
        t07.completed(tmp_path, "selection_solve_seal", "b"*64)
    target.write_text("modified", encoding="utf-8")
    with pytest.raises(ValueError, match="binding changed"):
        t07.completed(tmp_path, "selection_solve_seal", "a"*64)


def test_open_only_requested_role_and_no_targets_for_inference(tmp_path, monkeypatch):
    monkeypatch.setattr(t07, "ROOT", tmp_path)
    path = tmp_path / "prediction.npy"
    np.save(path, np.ones((1, 20000, 2), np.float32))
    contract = {"memberships": {"evaluation146": [1]}, "inputs": {"evaluation146": {
        "a16": t07.ref(path), "targets": {"path": "MUST_NOT_OPEN.npy", "sha256": "0"*64}}}}
    with t07.arrays(contract, "evaluation146", ("a16",)) as values:
        assert list(values) == ["a16"]
        assert values["a16"].shape == (1, 20000, 2)
    assert not (tmp_path / "MUST_NOT_OPEN.npy").exists()


def test_cpu_tensors_rejected_by_solver_and_inference():
    import torch
    with pytest.raises(ValueError, match="CUDA"):
        t07.solve_simplex_cuda(torch.eye(2).double().repeat(2, 1, 1), torch.ones((2, 2)).double())
    with pytest.raises(ValueError, match="CUDA"):
        t07.blend_cuda(torch.ones((3, 2)), torch.ones((3, 2)), torch.ones((2, 2)))


def test_ledger_is_append_only_and_tamper_evident(tmp_path):
    t07.ledger(tmp_path, "stage_admitted", stage="synthetic")
    t07.ledger(tmp_path, "technical_failure", stage="synthetic")
    path = tmp_path / "ledger.jsonl"
    lines = path.read_text().splitlines()
    assert json.loads(lines[1])["previous"] == json.loads(lines[0])["sha256"]
    first = json.loads(lines[0])
    first["event"] = "modified"
    path.write_text(json.dumps(first)+"\n"+lines[1]+"\n")
    with pytest.raises(ValueError, match="ledger chain"):
        t07.ledger(tmp_path, "stage_completed")


def test_stale_weights_cannot_be_used(tmp_path, monkeypatch):
    monkeypatch.setattr(t07, "ROOT", tmp_path)
    w = np.array([[.3, .7], [.1, .9]], np.float32)
    path = tmp_path / "selection.json"
    t07.write(path, {"weights_target_source_float32": w.tolist(),
        "recipe_sha256": t07.canonical_hash(t07.recipe()),
        "weights_bytes_sha256": hashlib.sha256(w.tobytes()).hexdigest()})
    seal(tmp_path, "selection_solve_seal", "a"*64, {"selection": t07.ref(path)})
    actual, _ = t07.selected_weights(tmp_path, "a"*64)
    np.testing.assert_array_equal(actual, w)


def test_malformed_authority_cannot_create_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(t07, "ROOT", tmp_path)
    t07.write(tmp_path / "freeze.json", {"contract": {}})
    t07.write(tmp_path / "auth.json", authorization())
    with pytest.raises(PermissionError):
        t07.run("selection_moments", "freeze.json", "auth.json")
    assert not (tmp_path / t07.OUTPUT).exists()


def test_completed_stage_is_not_rerun(tmp_path, monkeypatch):
    monkeypatch.setattr(t07, "ROOT", tmp_path)
    freeze = {"contract": {}}
    t07.write(tmp_path / "freeze.json", freeze)
    sha = t07.file_hash(tmp_path / "freeze.json")
    auth = authorization()
    auth["freeze_sha256"] = sha
    t07.write(tmp_path / "auth.json", auth)
    output = tmp_path / t07.OUTPUT
    output.mkdir(parents=True)
    seal(output, "selection_moments", sha, {})
    class Pool:
        def acquire(self, *args, **kwargs):
            pytest.fail("completed stage must not acquire resources")
    monkeypatch.setattr(t07, "inspect_freeze", lambda _: (freeze, Pool()))
    assert t07.run("selection_moments", "freeze.json", "auth.json")["status"] == "ALREADY_COMPLETE"


def test_crash_after_journal_seal_does_not_require_refit(tmp_path):
    value = {"freeze_sha256": "a"*64, "stage": "selection_solve_seal", "outputs": {}}
    t07.ledger(tmp_path, "stage_outputs_sealed", seal=value)
    assert not (tmp_path / "selection_solve_seal.complete.json").exists()
    assert t07.completed(tmp_path, "selection_solve_seal", "a"*64) == value


def test_completion_marker_cannot_rebind_weights(tmp_path):
    seal(tmp_path, "selection_solve_seal", "a"*64, {})
    marker = tmp_path / "selection_solve_seal.complete.json"
    value = t07.read(marker)
    value["outputs"] = {"weights": {"path": "other", "sha256": "0"*64}}
    marker.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="append-only ledger"):
        t07.completed(tmp_path, "selection_solve_seal", "a"*64)


@pytest.fixture
def transition_pool(tmp_path, monkeypatch):
    from alpha_connectome import research_parallel as parallel
    monkeypatch.setattr(t07, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    p = {"schema": "parallel_stage_requests_v1", "budget": "open",
        "execution_enabled": True, "validation_status": "passed_synthetic",
        "no_future_stage_reservations": True, "registry_directory": t07.REGISTRY,
        "limits": {"lock_timeout_seconds": 10, "health_poll_seconds": 5},
        "host_reserve": dict(cpu_threads=0, ram_bytes=0, vram_bytes=0, disk_bytes=0),
        "workers": {}}
    old_path, new_path = tmp_path / "configs/old.json", tmp_path / "configs/new.json"
    t07.write(old_path, p)
    old = parallel.WorkerPool(old_path)
    with old._locked() as state:
        state["events"].append({"event": "synthetic_predecessor"})
    p["predecessor"] = {**t07.ref(old_path), "canonical_sha256": old.policy_sha256}
    t07.write(new_path, p)
    new = parallel.WorkerPool(new_path)
    monkeypatch.setattr(t07, "validate_policy", lambda: new)
    t07.write(tmp_path / t07.POLICY_REVIEW, {"synthetic": True})
    return old, new


def test_transition_preserves_journal_and_is_idempotent(transition_pool):
    old, new = transition_pool
    previous = old.journal_path.read_bytes()
    assert t07.reconcile_policy()["status"] == "RECONCILED_IDLE"
    assert old.journal_path.read_bytes().startswith(previous)
    assert new._state()["policy_sha256"] == new.policy_sha256
    assert t07.reconcile_policy()["status"] == "ALREADY_CURRENT"
    with pytest.raises(ValueError, match="policy changed"):
        old._state()


def test_transition_never_evicts_open_lease(transition_pool):
    from alpha_connectome.research_parallel import WorkerBusy
    old, _ = transition_pool
    with old._locked() as state:
        state["leases"]["active"] = {"closed": False}
    with pytest.raises(WorkerBusy, match="all common leases closed"):
        t07.reconcile_policy()
    assert old._state()["leases"]["active"]["closed"] is False


def test_opaque_live_process_and_child_are_never_reaped(tmp_path):
    from alpha_connectome.research_parallel import WorkerPool, WorkerBusy
    pool = object.__new__(WorkerPool)
    pool.clock = lambda: 100
    entry = dict(id="x", pid=13, created="13", closed=False, children=[])
    state = {"leases": {"x": entry}}
    pool._reap(state, {"processes": [{"pid": 13, "telemetry_unavailable": True}]})
    assert not entry["closed"]
    entry["children"] = [{"pid": 14, "created": "14"}]
    with pytest.raises(WorkerBusy, match="child still alive"):
        pool._reap(state, {"processes": [{"pid": 14, "telemetry_unavailable": True}]})


@pytest.mark.skipif(not os.environ.get("T07_SYNTHETIC_CUDA_LEASE"), reason="requires a real shared preflight lease")
def test_synthetic_cuda_stage_pipeline(tmp_path, monkeypatch):
    """Four actual numerical stages, exclusively artificial full sequences."""
    state = t07.read(t07.owned(t07.REGISTRY) / "state.json")
    entry = state["leases"][os.environ["T07_SYNTHETIC_CUDA_LEASE"]]
    assert entry["pid"] == os.getpid() and entry["gpu"] and not entry["closed"]
    assert entry["worker_id"] == "T07_preflight"
    monkeypatch.setattr(t07, "ROOT", tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    c = {"memberships": {"selection122": [1, 2], "evaluation146": [3, 4]},
         "inputs": {}, "recipe": t07.recipe(), "comparison": {"synthetic": True}}
    rng = np.random.default_rng(17)
    for role in c["memberships"]:
        y = rng.normal(size=(2, 20000, 2)).astype(np.float32)
        a = y + rng.normal(scale=.3, size=y.shape).astype(np.float32)
        m = y + rng.normal(scale=.2, size=y.shape).astype(np.float32)
        mask = np.tile(np.arange(20000) >= 99, (2, 1))
        old = np.clip(m*np.array([.7, .9], np.float32)
                      + a*np.array([1-.7, 1-.9], np.float32), -2, 2)
        c["inputs"][role] = {}
        for name, value in dict(a16=a, mg14=m, targets=y, mask=mask, t01_blend=old).items():
            path = tmp_path / f"{role}.{name}.npy"
            np.save(path, value)
            c["inputs"][role][name] = t07.ref(path)
    class Lease:
        def check(self): pass
    lease = Lease()
    for stage in t07.INITIAL_STAGES:
        attempt = output / stage
        attempt.mkdir()
        if stage == "selection_moments":
            outputs = t07.selection_moments(c, attempt, lease)
        elif stage == "selection_solve_seal":
            outputs = t07.selection_solve(c, output, attempt, lease, "a"*64)
        elif stage == "evaluation_apply":
            outputs = t07.apply(c, output, attempt, lease, "a"*64, "evaluation146")
        else:
            outputs = t07.score(c, output, attempt, lease, "a"*64, "evaluation146")
        seal(output, stage, "a"*64, outputs)
    result = t07.read(t07.verify_ref(outputs["result"]))
    assert result["metrics"]["candidate"]["rows"] == 39802
    assert not result["metrics"]["candidate"]["undefined_targets"]
    assert result["gate_pass"] == t07.evaluation_gate(result["metrics"])
    assert len(result["paired_ci95"]) == 4 and not result["u512_opened"]
    # Independently replay pooled canonical score, not a mean of sequence scores.
    from alpha_connectome.metric import global_weighted_pearson
    y = np.load(t07.verify_ref(c["inputs"]["evaluation146"]["targets"]))
    mask = np.load(t07.verify_ref(c["inputs"]["evaluation146"]["mask"]))
    apply_seal = t07.completed(output, "evaluation_apply", "a"*64)
    p = np.load(t07.verify_ref(apply_seal["outputs"]["candidate"]))
    reference = global_weighted_pearson(y.reshape(-1, 2), p.reshape(-1, 2), mask.reshape(-1))
    np.testing.assert_allclose([result["metrics"]["candidate"][k] for k in ("wp_t0", "wp_t1", "wp")],
                              [reference[k] for k in ("wp_t0", "wp_t1", "wp")], rtol=0, atol=1e-12)
