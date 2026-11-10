"""Synthetic check of the immutable T01-R r2 arithmetic contract."""

import numpy as np
import pytest
import torch
import json

from alpha_connectome.research_t01_legacy import mg14_dag, mg14_dag_cuda


def test_mg14_dag_matches_frozen_double_accumulation_at_every_node():
    # research_v2_t01_refit_v2.freeze.json mixing.semantics requires sequential
    # double additions, followed by clipping and float32 rounding at each node.
    leaves = [
        np.tile(np.asarray([(index + 1) / 10, -(index + 1) / 10], np.float32), (4, 1))
        for index in range(8)
    ]

    def frozen_mix(parts, counts):
        accumulated = np.zeros(parts[0].shape, np.float64)
        for part, count in zip(parts, counts, strict=True):
            for _ in range(count):
                accumulated += part.astype(np.float64)
        return np.clip(accumulated / sum(counts), -2.0, 2.0).astype(np.float32)

    forest, e10_17, e10_19, mingru, e12_17, e12_19, order2_17, order2_19 = leaves
    seed17 = frozen_mix([e10_17, order2_17], [1, 1])
    seed19 = frozen_mix([e10_19, order2_19], [1, 1])
    early_gru = frozen_mix([seed17, seed19], [1, 1])
    early = np.column_stack([
        frozen_mix([forest[:, 0], early_gru[:, 0], mingru[:, 0]], [0, 19, 1]),
        frozen_mix([forest[:, 1], early_gru[:, 1], mingru[:, 1]], [3, 13, 4]),
    ])
    late_gru = frozen_mix([e12_17, e12_19], [1, 1])
    late = frozen_mix([forest, late_gru, mingru], [5, 9, 6])
    expected = early.copy()
    expected[:, 0] = frozen_mix([early[:, 0], late[:, 0]], [7, 3])

    np.testing.assert_array_equal(mg14_dag(leaves), expected)


def test_blend_selection_fails_closed_without_cuda(tmp_path, monkeypatch):
    from alpha_connectome import research_t01_refit_runner as runner

    target = np.asarray([
        [[-.9, .2], [-.2, -.4], [.4, .6], [1.1, -.8]],
        [[.7, -.1], [-.6, .9], [.2, -.7], [-1.0, .3]],
    ], np.float32)
    mask = np.ones(target.shape[:-1], dtype=np.bool_)
    for name, values in {
        "targets": target,
        "mask": mask,
        "mg14": target * np.float32(.8),
        "a16": target * np.float32(.6) + np.float32(.1),
    }.items():
        np.save(tmp_path / f"selection122.{name}.npy", values)
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: False)

    # A learned blend is model fit; the current GPU-only policy has no fallback.
    with pytest.raises(RuntimeError, match="CUDA|GPU|cuda|gpu"):
        runner._select_and_score({"selection122": [10, 20]}, tmp_path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backend check")
def test_cuda_mg14_matches_frozen_reference_exactly():
    rng = np.random.default_rng(179)
    leaves = [np.clip(rng.normal(size=(3, 17, 2)), -2, 2).astype(np.float32) for _ in range(8)]
    tensors = [torch.tensor(value, device="cuda") for value in leaves]
    actual = mg14_dag_cuda(tensors)
    assert actual.device.type == "cuda" and actual.dtype == torch.float32
    np.testing.assert_array_equal(actual.cpu().numpy(), mg14_dag(leaves))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backend check")
@pytest.mark.parametrize("tie", [False, True])
def test_cuda_blend_uses_selection_only_and_frozen_tie_break(tmp_path, tie):
    from alpha_connectome import research_t01_refit_runner as runner

    rng = np.random.default_rng(238)
    if tie:
        target = np.tile(np.asarray([[.5, -.25], [-1.0, .5], [.25, 1.0], [-.5, -.5]], np.float32), (2, 1, 1))
        mg14 = target.copy(); a16 = target.copy(); expected = [0.0, 0.0]
    else:
        target = rng.uniform(-1, 1, size=(2, 8, 2)).astype(np.float32)
        noise = rng.uniform(-.4, .4, size=target.shape).astype(np.float32)
        mg14 = target.copy(); mg14[..., 1] += noise[..., 1]
        a16 = target.copy(); a16[..., 0] += noise[..., 0]; expected = [1.0, 0.0]
    for role, labels in (("selection122", target), ("evaluation146", -target)):
        for name, values in {"targets": labels, "mask": np.ones(target.shape[:-1], np.bool_),
                             "mg14": mg14, "a16": a16}.items():
            np.save(tmp_path / f"{role}.{name}.npy", values)
    result = runner._select_and_score({"selection122": [10, 20], "evaluation146": [30, 40]}, tmp_path)
    assert result["selected_alpha"] == expected
    assert result["roles"]["selection122"]["T01-R"]["wp"] == pytest.approx(1.0, abs=1e-12)
    assert result["roles"]["evaluation146"]["T01-R"]["wp"] == pytest.approx(-1.0, abs=1e-12)


def test_stage_plan_preserves_all_fixed_epochs_and_keeps_u512_closed():
    from alpha_connectome import research_t01_refit_runner as runner

    stages = runner.stage_plan()
    fits = [stage for stage in stages if stage["request"] == "neural_fit"]
    assert len(fits) == 52
    assert len({stage["id"] for stage in stages}) == len(stages)
    assert not any("u512" in json.dumps(stage).lower() for stage in stages)
    for folder, expected in {"gru_order1_s17": 12, "gru_order1_s19": 12,
                             "gru_order2_s17": 10, "gru_order2_s19": 10, "mingru": 8}.items():
        assert [stage["epoch"] for stage in fits if stage["folder"] == folder] == list(range(1, expected + 1))
    ids = [stage["id"] for stage in stages]
    assert ids.index("selection_fit") < ids.index("evaluation_predict")


def test_reader_rejects_ungranted_role_before_any_external_path(monkeypatch):
    from alpha_connectome import research_t01_refit_runner as runner

    with pytest.raises(PermissionError, match="stage data roles"):
        runner.AuthorizedReader({"authorized_data_roles": ["fit8485"]}, allowed_roles=["u512"])


@pytest.mark.parametrize("outcome", ["denied", "complete", "failure"])
def test_stage_admission_precedes_work_and_releases_after_checkpoint_or_error(tmp_path, monkeypatch, outcome):
    from alpha_connectome import research_parallel, research_t01_refit_runner as runner

    events = []
    evidence = tmp_path / "evidence"
    amendment = tmp_path / "amendment.json"
    amendment.write_text(json.dumps({"execution_source_sha256": {}}))
    frozen = tmp_path / "freeze.json"; frozen.write_text("{}")
    split = tmp_path / "split.json"; split.write_text("{}")
    authorization = tmp_path / "authorization.json"; authorization.write_text("{}")
    for key, value in {"ROOT": tmp_path, "EVIDENCE": evidence, "FREEZE": frozen,
                       "SPLIT": split, "AUTHORIZATION": authorization}.items():
        monkeypatch.setattr(runner, key, value)
    auth = {"numerical_execution_enabled": True, "authorized_stage_ids": ["synthetic_epoch"],
            "fit_permission": True, "source_amendment": "amendment.json", "stage_admission": {
        "policy": "shared-policy.json", "bindings": {"neural_fit": {"worker": "t01", "stage": "fit"}}}}
    monkeypatch.setattr(runner, "inspect_authorization", lambda: auth)
    monkeypatch.setattr(runner, "_next_stage", lambda amendment: {"id": "synthetic_epoch", "request": "neural_fit"})
    monkeypatch.setattr(runner, "_configure_backend", lambda freeze: events.append("configure") or {})
    monkeypatch.setattr(runner.torch, "set_num_threads", lambda count: None)
    monkeypatch.setattr(runner.torch.cuda, "synchronize", lambda: events.append("synchronize"))
    monkeypatch.setattr(runner.torch.cuda, "empty_cache", lambda: events.append("empty_cache"))

    class Lease:
        token = "synthetic-stage-lease"
        def __enter__(self): events.append("admitted"); return self
        def health_snapshot(self): return {"synthetic": True}
        def check(self): return {"synthetic": True}
        def yield_gpu(self, *, quiesced):
            assert quiesced is True
            if outcome == "complete": assert (evidence / "stages/synthetic_epoch.complete.json").is_file()
            events.append("yield_gpu")
        def __exit__(self, error_type, error, traceback):
            assert (error_type is None) == (outcome == "complete")
            events.append("released")

    class Pool:
        policy = {"schema": "parallel_stage_requests_v1", "workers": {"t01": {
            "stages": {"fit": {"gpu": True, "request": {"cpu_threads": 1}}}}}}
        def __init__(self, policy): pass
        def acquire(self, worker, stage, *, cuda):
            assert not evidence.exists()
            assert cuda is True
            events.append("admission")
            if outcome == "denied": raise research_parallel.WorkerBusy("synthetic capacity unavailable")
            return Lease()

    def execute(stage, authority, lease):
        assert "admitted" in events
        events.append("work")
        if outcome == "failure": raise RuntimeError("synthetic stage error")
        checkpoint = evidence / "checkpoint.bin"; checkpoint.write_bytes(b"synthetic checkpoint")
        return [checkpoint]

    monkeypatch.setattr(research_parallel, "WorkerPool", Pool)
    monkeypatch.setattr(runner, "_execute_stage", execute)
    if outcome == "complete":
        assert runner.run()["lease_released"] is True
    else:
        with pytest.raises(RuntimeError, match="synthetic"):
            runner.run()
    if outcome == "denied":
        assert events == ["admission"] and not evidence.exists()
    else:
        assert events.index("admitted") < events.index("work")
        assert events[-3:] == ["empty_cache", "yield_gpu", "released"]


def test_preparation_dispatch_cannot_acquire_a_real_lease(monkeypatch):
    from alpha_connectome import research_parallel, research_t01_refit_runner as runner

    monkeypatch.setattr(runner, "inspect_authorization", lambda: {"numerical_execution_enabled": False})
    def forbidden_pool(*args, **kwargs):
        pytest.fail("preparation-only dispatch must not construct a live resource pool")
    monkeypatch.setattr(research_parallel, "WorkerPool", forbidden_pool)
    with pytest.raises(PermissionError, match="preparation-only"):
        runner.run()


@pytest.mark.parametrize("allowed", [None, ["t168_prepare"]])
def test_first_stage_capability_cannot_acquire_following_fit(tmp_path, monkeypatch, allowed):
    from alpha_connectome import research_parallel, research_t01_refit_runner as runner

    amendment = tmp_path / "amendment.json"; amendment.write_text("{}")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    auth = {"numerical_execution_enabled": True, "source_amendment": "amendment.json",
            "authorized_stage_ids": allowed}
    selected_path = tmp_path / "execution.json"
    def inspect(path):
        assert path == selected_path
        return auth
    monkeypatch.setattr(runner, "inspect_authorization", inspect)
    monkeypatch.setattr(runner, "_next_stage", lambda amendment: {"id": "t168_fit_t0", "request": "t168_fit"})
    def forbidden_pool(*args, **kwargs):
        pytest.fail("stage capability must be checked before any live resource pool")
    monkeypatch.setattr(research_parallel, "WorkerPool", forbidden_pool)
    with pytest.raises(PermissionError, match="outside this execution authorization"):
        runner.run(authorization_path=selected_path)


def test_preparation_capability_grants_only_data_access():
    from alpha_connectome import research_t01_refit_runner as runner

    auth = {"authorized_stage_ids": ["t168_prepare"], "data_access_permission": True,
            "fit_permission": False, "selection_scoring_permission": False, "evaluation_scoring_permission": False}
    runner._authorize_stage(auth, {"id": "t168_prepare", "request": "t168_prepare"})
    auth["authorized_stage_ids"] = ["t168_fit_t0"]
    with pytest.raises(PermissionError, match="permissions are incomplete"):
        runner._authorize_stage(auth, {"id": "t168_fit_t0", "request": "t168_fit"})


def test_sealed_prediction_is_verified_before_selection(tmp_path, monkeypatch):
    from alpha_connectome import research_t01_refit_runner as runner

    monkeypatch.setattr(runner, "EVIDENCE", tmp_path)
    predictions = tmp_path / "predictions"; predictions.mkdir()
    source = predictions / "selection122.mg14.npy"
    np.save(source, np.ones((2, 4, 2), np.float32))
    (predictions / "selection122.json").write_text(json.dumps({
        "seq_ix": [10, 20], "files_sha256": {"mg14": runner._sha(source)}}))
    runner._verify_prediction_role("selection122", [10, 20], lambda: None)
    np.save(source, np.zeros((2, 4, 2), np.float32))
    with pytest.raises(ValueError, match="sealed prediction"):
        runner._verify_prediction_role("selection122", [10, 20], lambda: None)


def test_cache_seal_hash_detects_content_change_even_with_same_file_stat(tmp_path):
    import os
    from alpha_connectome import research_t01_refit_runner as runner

    for name in ("x", "y"): np.save(tmp_path / f"{name}.npy", np.ones((2, 3), np.float32))
    ready = {"file_stat": runner._cache_stats(tmp_path),
             **{f"{name}_sha256": runner._sha(tmp_path / f"{name}.npy") for name in ("x", "y")}}
    (tmp_path / "ready.json").write_text(json.dumps(ready))
    runner._verify_cache(tmp_path, full_hash=True)
    path = tmp_path / "x.npy"; stat = path.stat()
    np.save(path, np.zeros((2, 3), np.float32))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ValueError, match="cache content"):
        runner._verify_cache(tmp_path, full_hash=True)
