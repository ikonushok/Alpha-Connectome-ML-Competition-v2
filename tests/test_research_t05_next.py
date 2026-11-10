import json
from copy import deepcopy
import sys
from types import SimpleNamespace

import pytest

from alpha_connectome import research_t05_next as module


def test_candidate_stops_before_inspection_authorization_or_data(tmp_path, monkeypatch):
    freeze = tmp_path / "candidate.json"
    freeze.write_text(json.dumps({"status": "CANDIDATE"}), encoding="utf-8")
    monkeypatch.setattr(module, "inspect", lambda *_: pytest.fail("must not inspect execution sources"))
    with pytest.raises(PermissionError, match="candidate freeze"):
        module.authority(freeze, tmp_path / "absent-auth.json", "selection122_a16")


def test_gpu_blend_rejects_cpu_before_arithmetic():
    class CpuValue:
        is_cuda = False
    with pytest.raises(ValueError, match="CUDA"):
        module.gpu_blend(CpuValue(), CpuValue(), [0.5, 0.5])


def test_gate_requires_incremental_gain_and_protects_both_targets():
    scores = {"a16": {"wp": .4, "wp_t0": .4, "wp_t1": .4},
              "optimized_x1": {"wp": .401, "wp_t0": .401, "wp_t1": .401},
              "optimized_rolling": {"wp": .402, "wp_t0": .404, "wp_t1": .4}}
    assert module.gate(scores)
    scores["optimized_rolling"].update(wp_t1=.399)
    assert not module.gate(scores)
    scores["optimized_rolling"].update(wp=.401, wp_t0=.402, wp_t1=.4)
    assert not module.gate(scores)


def test_unknown_stage_and_path_escape_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="unknown"):
        module.authority(tmp_path / "missing", tmp_path / "missing", "u512")
    with pytest.raises(ValueError, match="repository"):
        module.owned("../other-project/file")


def test_selection_seal_rejects_changed_inputs(tmp_path):
    path = tmp_path / "predictions.npy"
    path.write_bytes(b"original")
    module.write_json(tmp_path / "selection.json", {
        "recipe_sha256": module.canonical_hash(module.recipe()),
        "input_sha256": {"predictions.npy": module.file_hash(path)},
    })
    module.write_json(tmp_path / "selection.seal.json", {
        "selection_sha256": module.file_hash(tmp_path / "selection.json"),
    })
    module.selection_seal(tmp_path)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="input changed"):
        module.selection_seal(tmp_path)


def test_inspection_rejects_a16_training_sequences(monkeypatch):
    cohorts = {"manifest": "split.json", "a16_split": "a16.json", "t05_split": "wave.json",
               "u512_manifest": "u512.json"}
    split = {"memberships": {}, "row_groups": {}}
    for role, seq in zip(module.ROLES, [5, 6]):
        split["memberships"][role] = [seq]
        split["row_groups"][role] = [seq - 1]
        cohorts[role] = {"count": 1, "membership_sha256": module.canonical_hash([seq]),
                         "row_groups_sha256": module.canonical_hash([seq - 1])}
    documents = {
        "freeze.json": {"file_sha256": {}, "cohorts": cohorts},
        "split.json": split,
        "a16.json": {"memberships": {"base": [5], "meta": [], "screen": []}},
        "wave.json": {"memberships": {role: [] for role in ("fit", "tune", "compare", "confirm")}},
        "u512.json": {"ordered_seq_ix": []},
    }
    monkeypatch.setattr(module, "read_json", lambda path: documents[module.Path(path).name])
    with pytest.raises(ValueError, match="ineligible cohort: selection122"):
        module.inspect(module.ROOT / "freeze.json")


@pytest.fixture
def admission_fixture(tmp_path, monkeypatch):
    """Real WorkerPool logic, temporary journal, synthetic host, no CUDA/model."""
    from alpha_connectome import research_parallel as parallel

    runtime_source = module.Path(parallel.__file__).read_bytes()
    policy = {
        "schema": "parallel_stage_requests_v1", "budget": "open",
        "no_future_stage_reservations": True, "execution_enabled": True,
        "validation_status": "passed_synthetic", "registry_directory": module.SHARED_REGISTRY,
        "limits": {"lock_timeout_seconds": 10, "health_poll_seconds": 5},
        "host_reserve": {"cpu_threads": 0, "ram_bytes": 8 * 2**30,
                         "vram_bytes": 2 * 2**30, "disk_bytes": 4 * 2**30},
        "scientific_permissions": {"fit": False, "inference": False, "data_read": False},
        "implementation_path": "src/alpha_connectome/research_parallel.py",
        "workers": {}, "stage_workers": dict(module.STAGE_WORKERS),
    }
    output = "artifacts/runs/research_v2/T05/synthetic"
    for stage, worker in module.STAGE_WORKERS.items():
        policy["workers"][worker] = {
            "task_id": "T05_NEXT", "cpu_threads": 2, "output_directory": output,
            "stages": {stage: {"gpu": True, "kind": "learned_blend" if stage == "select" else "inference",
                "request": {"cpu_threads": 2, "ram_bytes": 4 * 2**30,
                            "vram_bytes": 2 * 2**30, "disk_bytes": 2**30}}},
        }
    runtime = tmp_path / policy["implementation_path"]
    runtime.parent.mkdir(parents=True)
    runtime.write_bytes(runtime_source)
    policy["implementation_sha256"] = module.file_hash(runtime)
    freeze = {
        "status": "CANDIDATE", "output_root": output,
        "file_sha256": {policy["implementation_path"]: policy["implementation_sha256"]},
        "shared_admission": {
            "status": "PASS", "policy": "configs/policy.json", "review": "configs/review.json",
            "registry_directory": module.SHARED_REGISTRY, "stage_workers": dict(module.STAGE_WORKERS),
        },
    }
    (tmp_path / "configs").mkdir()
    monkeypatch.setattr(module, "ROOT", tmp_path)

    def seal(*, review_verdict="PASS", review_policy_sha=None, review_changes=None):
        path = tmp_path / freeze["shared_admission"]["policy"]
        path.write_text(json.dumps(policy), encoding="utf-8")
        policy_sha = module.file_hash(path)
        review_path = tmp_path / freeze["shared_admission"]["review"]
        review = {"schema": "research_v2_stage_admission_review_v1", "verdict": review_verdict,
                  "policy_sha256": review_policy_sha or policy_sha,
                  "policy_path": freeze["shared_admission"]["policy"],
                  "implementation_sha256": policy["implementation_sha256"], "grants_run_permission": False,
                  "consumer_contracts": {"T05_NEXT": {"stages": 8, "policy_json_pointer": "#/stage_workers"}}}
        review.update(review_changes or {})
        review_path.write_text(json.dumps(review), encoding="utf-8")
        freeze["shared_admission"].update(policy_sha256=policy_sha, review_sha256=module.file_hash(review_path))
        return freeze

    seal()
    env = {"pid": 1001, "time": 0., "fail_snapshot": False}
    health = {"host_visibility_confirmed": True, "gpu_available": True, "logical_cpus": 20,
              "ram_available_bytes": 48 * 2**30, "disk_free_bytes": 120 * 2**30,
              "gpu_free_bytes": 15 * 2**30, "gpu_total_bytes": 16 * 2**30,
              "processes": [{"pid": pid, "created": str(pid), "parent_pid": 0,
                             "cpu_seconds": 0., "rss_bytes": 2**30} for pid in [1001, 1002, 9000]]}
    monkeypatch.setattr(parallel.os, "getpid", lambda: env["pid"])
    original_pool = parallel.WorkerPool
    pools = []

    def snapshot():
        if env["fail_snapshot"]:
            raise OSError("synthetic telemetry unavailable")
        return deepcopy(health)

    def pool_factory(path):
        pool = original_pool(path, snapshot=snapshot, clock=lambda: env["time"],
                             job_factory=lambda _: pytest.fail("no hard-cap Windows Job"))
        pools.append(pool)
        return pool

    monkeypatch.setattr(parallel, "WorkerPool", pool_factory)
    return freeze, policy, seal, env, health, pools, parallel


def test_exact_t05_lease_uses_shared_worker_and_releases_on_failure(admission_fixture):
    freeze, _, _, _, _, pools, _ = admission_fixture
    with pytest.raises(RuntimeError, match="synthetic stage failure"):
        with module.stage_lease(freeze, "selection122_a16") as (lease, threads):
            assert threads == 2
            assert lease.entry["worker_id"] == "T05_NEXT_selection122_a16"
            assert lease.entry["task_id"] == "T05_NEXT"
            assert lease.entry["reservation_only"]
            assert not lease.entry["hard_limits_enforced"]
            assert not lease.entry["future_resources_reserved"]
            raise RuntimeError("synthetic stage failure")
    state = json.loads(pools[0].state_path.read_text())
    assert all(item["closed"] and item["status"] == "failed" for item in state["leases"].values())
    assert state["events"][-1]["event"] == "resources_released"
    assert not module.owned(freeze["output_root"]).exists()


@pytest.mark.parametrize("change,pattern", [
    ("worker_map", "mapping"), ("registry", "common registry"),
    ("output", "identity/output/stage"), ("task_id", "identity/output/stage"),
    ("stage", "identity/output/stage"), ("cpu", "GPU-only"),
    ("caps", "caps or scientific"), ("permissions", "caps or scientific"),
    ("implementation", "implementation binding"),
])
def test_wrong_bound_resource_contract_rejected_before_registry(admission_fixture, change, pattern):
    freeze, policy, seal, _, _, pools, _ = admission_fixture
    stage = "selection122_a16"
    worker = policy["workers"][module.STAGE_WORKERS[stage]]
    if change == "worker_map":
        freeze["shared_admission"]["stage_workers"][stage] = "T01_OTHER"
    elif change == "registry":
        policy["registry_directory"] = "artifacts/coordination/private_t05"
    elif change == "output":
        worker["output_directory"] = "artifacts/runs/research_v2/T01/synthetic"
    elif change == "task_id":
        worker["task_id"] = "T01"
    elif change == "stage":
        worker["stages"]["unapproved"] = deepcopy(worker["stages"][stage])
    elif change == "cpu":
        worker["stages"][stage]["gpu"] = False
    elif change == "caps":
        policy["limits"]["max_workers"] = 1
    elif change == "permissions":
        policy["scientific_permissions"]["fit"] = True
    else:
        policy["implementation_sha256"] = "0" * 64
    seal()
    with pytest.raises((ValueError, PermissionError), match=pattern):
        with module.stage_lease(freeze, stage):
            pytest.fail("ineligible resource contract admitted")
    assert not pools
    assert not module.owned(module.SHARED_REGISTRY).exists()


@pytest.mark.parametrize("case", ["policy_sha", "review_sha", "review_policy", "review_verdict", "disabled",
                                  "review_scope", "review_implementation"])
def test_policy_and_review_binding_fail_closed(admission_fixture, case):
    freeze, policy, seal, _, _, pools, _ = admission_fixture
    if case == "policy_sha":
        module.owned(freeze["shared_admission"]["policy"]).write_text("{}")
    elif case == "review_sha":
        module.owned(freeze["shared_admission"]["review"]).write_text("{}")
    elif case == "review_policy":
        seal(review_policy_sha="0" * 64)
    elif case == "review_verdict":
        seal(review_verdict="HOLD")
    elif case == "review_scope":
        seal(review_changes={"grants_run_permission": True})
    elif case == "review_implementation":
        seal(review_changes={"implementation_sha256": "0" * 64})
    else:
        policy["execution_enabled"] = False
        seal()
        # Metadata review is possible while admission itself remains disabled.
        assert module.validate_admission_contract(freeze)["execution_enabled"] is False
    with pytest.raises((ValueError, PermissionError)):
        with module.stage_lease(freeze, "select"):
            pytest.fail("unreviewed or disabled admission accepted")
    assert not pools


def test_gpu_unavailable_does_not_create_lease_or_model_output(admission_fixture):
    freeze, _, _, _, health, pools, parallel = admission_fixture
    health["gpu_available"] = False
    with pytest.raises(parallel.WorkerBusy, match="GPU unavailable"):
        with module.stage_lease(freeze, "select"):
            pytest.fail("GPU stage admitted without GPU")
    assert not json.loads(pools[0].state_path.read_text())["leases"]
    assert not module.owned(freeze["output_root"]).exists()


def test_same_task_cannot_hold_two_stages_then_can_reacquire(admission_fixture):
    freeze, _, _, env, _, pools, parallel = admission_fixture
    with module.stage_lease(freeze, "selection122_a16"):
        env["pid"] = 1002
        with pytest.raises(parallel.WorkerBusy, match="active stage"):
            with module.stage_lease(freeze, "selection122_rolling"):
                pytest.fail("future stage reserved by same task")
        env["pid"] = 1001
    env["pid"] = 1002
    with module.stage_lease(freeze, "selection122_rolling") as (lease, _):
        lease.yield_gpu(quiesced=True)
        lease.resize(cpu_threads=1)
        assert not lease.entry["gpu"] and lease.entry["vram_limit"] == 0
    state = json.loads(pools[-1].state_path.read_text())
    assert all(item["closed"] for item in state["leases"].values())


def test_admission_inspection_is_resource_only(admission_fixture, monkeypatch, capsys):
    freeze, _, _, _, _, pools, _ = admission_fixture
    path = module.ROOT / "configs/candidate.json"
    module.write_json(path, freeze)
    monkeypatch.setattr(module, "inspect", lambda _: (freeze, {}))
    module.main(["inspect-admission", "--freeze", str(path)])
    result = json.loads(capsys.readouterr().out)
    assert result["admission_contract"] == "PASS"
    assert result["scientific_run_authorized"] is False
    assert result["lease_acquired"] is False
    assert not pools
    with pytest.raises(PermissionError, match="candidate freeze"):
        module.authority(path, module.ROOT / "absent-authorization.json", "selection122_a16")


@pytest.mark.parametrize("mismatch", ["allowed", "row_groups"])
def test_reader_receives_only_current_role_and_stage_heartbeat(tmp_path, monkeypatch, mismatch):
    calls = {}
    lease = SimpleNamespace(check=lambda: None)

    class Reader:
        def __init__(self, auth, *, allowed_roles, heartbeat):
            calls.update(auth=auth, roles=allowed_roles, heartbeat=heartbeat)
            self.allowed = frozenset([11, 12] if mismatch == "allowed" else [11])
            self.groups = {11: 999}

        def close(self):
            calls["closed"] = True

    def forbidden(*args, **kwargs):
        pytest.fail("no model creation/inference before reader capability check")

    monkeypatch.setitem(sys.modules, "alpha_connectome.research_t01_refit_runner", SimpleNamespace(AuthorizedReader=Reader))
    monkeypatch.setitem(sys.modules, "alpha_connectome.research_t01_gpu", SimpleNamespace(A16CudaPredictor=forbidden))
    monkeypatch.setitem(sys.modules, "alpha_connectome.research_t05_gpu", SimpleNamespace(_load_models=forbidden, _predict_pair=forbidden))
    split = {"memberships": {"selection122": [11]}, "row_groups": {"selection122": [0]}}
    with pytest.raises(ValueError, match="reader"):
        module.infer({"data": {"train_path": "synthetic-not-opened"}}, split, tmp_path,
                     "selection122", "a16", lease, 2)
    assert calls["roles"] == ("selection122",)
    assert calls["auth"]["authorized_data_roles"] == ["selection122"]
    assert calls["heartbeat"] is lease.check
    assert calls["closed"]
    assert not (tmp_path / "selection122/a16.npy").exists()
