import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from alpha_connectome import research_lgb_specialists as experiment
from alpha_connectome.data import SEQUENCE_LENGTH, WARMUP_STEPS


class _View:
    def get(self, seq_ix, representation):
        assert representation == "X1"
        x = np.zeros((SEQUENCE_LENGTH, experiment.INPUT_SIZE), np.float32)
        x[:, 0] = np.arange(SEQUENCE_LENGTH, dtype=np.float32)
        y = np.column_stack((x[:, 0] / 1000, -x[:, 0] / 1000)).astype(np.float32)
        mask = experiment.s4_loss_mask(seq_ix, np.arange(SEQUENCE_LENGTH) >= WARMUP_STEPS)
        return x, y, mask


def test_recipe_is_exact_fixed_l():
    params, rounds = experiment.lightgbm_parameters()
    assert rounds == 300
    assert params["num_threads"] == 8
    assert params["num_leaves"] == 31
    assert params["max_depth"] == 8
    assert params["max_bin"] == 63
    assert params["deterministic"] is True
    assert params["force_col_wise"] is True
    config = experiment.load_config()
    assert config["resources"]["active_recipes"] == ["A12L"]
    assert config["resources"]["deferred_recipes"] == []
    assert config["resources"]["stages"] == [
        "A12L_base", "A12L_meta", "A12L_oof",
        "A12L_final", "A12L_native", "A12L_benchmark",
    ]
    assert config["scope"]["u512_scoring_permission"] is True
    assert config["scope"]["benchmark_permission"] is True
    assert config["scope"]["authorized_stages"] == config["resources"]["stages"]


def test_bounded_spool_contains_only_s4_rows_and_reopens(tmp_path):
    spool = experiment.materialize_s4(_View(), [7], tmp_path / "spool")
    expected = int(experiment.s4_loss_mask(7, np.arange(SEQUENCE_LENGTH) >= WARMUP_STEPS).sum())
    assert spool.rows == expected
    assert spool.features.stat().st_size == expected * experiment.INPUT_SIZE * 4
    reopened = experiment.load_spool(spool.directory, [7])
    assert reopened.manifest_sha256 == spool.manifest_sha256
    values = np.memmap(spool.targets, np.float32, "r", shape=(expected, 2))
    try:
        assert np.max(np.abs(values)) <= 2
    finally:
        values._mmap.close()


def test_spool_rejects_membership_or_byte_change(tmp_path):
    spool = experiment.materialize_s4(_View(), [9], tmp_path / "spool")
    with pytest.raises(ValueError, match="manifest contract"):
        experiment.load_spool(spool.directory, [10])
    with spool.features.open("r+b") as stream:
        stream.seek(0); stream.write(b"\x01")
    with pytest.raises(ValueError, match="spool file changed"):
        experiment.load_spool(spool.directory, [9])


class _Gate:
    def route(self, raw):
        return 2


class _Pair:
    def __init__(self, value):
        self.value = value
    def predict_sequence(self, x):
        return np.full((len(x), 2), self.value, np.float32)


def test_tree_route_uses_predicted_specialist_and_zero_warmup():
    raw = np.zeros((SEQUENCE_LENGTH, 112), np.float32)
    x1 = np.zeros((SEQUENCE_LENGTH, experiment.INPUT_SIZE), np.float32)
    route, prediction = experiment.routed_tree_predictions(
        raw, x1, _Gate(), [_Pair(1), _Pair(2), _Pair(3), _Pair(4)],
    )
    assert route == 2
    assert not prediction[:WARMUP_STEPS].any()
    assert np.all(prediction[WARMUP_STEPS:] == 3)


def test_native_fast_route_rejects_noncompleted_pair():
    with pytest.raises(ValueError, match="exact completed"):
        experiment.native_fast_pair(object())


def test_a11_noe_is_exact_a09s_reuse_but_a12_owns_noe():
    a11 = experiment._prediction_directories("A11L")
    a12 = experiment._prediction_directories("A12L")
    assert a11["noE"] == experiment.A09_EVIDENCE / "A09S/meta_predictions/noE"
    assert a12["noE"] == experiment.EVIDENCE / "A12L/meta_predictions/noE"


def test_a12_activation_preserves_base_policy_identity_and_live_peer_contract():
    from alpha_connectome import research_parallel as parallel

    config = experiment.load_config()
    pool = parallel.WorkerPool(experiment._local(config["resources"]["policy"]))
    original_sha = pool.policy_sha256
    original_cat = json.loads(json.dumps(pool.policy["workers"]["cat_a11_a12"]))
    _, profile = experiment._load_activation_profile(config)
    activated = experiment._apply_a12_activation(pool, profile)

    assert activated.policy_sha256 == original_sha == profile["base_policy_sha256"]
    assert activated.policy["workers"]["cat_a11_a12"] == original_cat
    worker = activated.policy["workers"]["lgb_a11"]
    assert worker["max_disk_bytes"] == 64 * 2**30
    assert {"A12L", "A12L-NOE"} <= set(worker["allowed_experiments"])
    assert set(profile["stages"]) <= set(worker["stages"])


def test_residual_config_maps_frozen_neural_profile_to_optimizer_contract():
    config = experiment.load_config()
    residual = experiment._residual_config(config)
    assert residual["neural_training"] == {
        "learning_rate": 0.001,
        "betas": [0.9, 0.999],
        "epsilon": 1e-8,
        "weight_decay": 0.0001,
        "amsgrad": False,
        "foreach": False,
        "fused": False,
    }
    assert residual["linear_control"] == {"ridge_lambda": 0.001}


def test_completed_ancestors_and_worker_are_ready_for_a12l_freeze(tmp_path, monkeypatch):
    inspected = experiment.inspect_candidate()
    assert inspected["training_u512_overlap"] == 0
    marker = json.loads(
        (experiment.A09_EVIDENCE / "stages/A09S_benchmark.complete.json").read_text(
            encoding="utf-8"
        )
    )
    assert marker["status"] == "complete"
    assert marker["stage"] == "A09S_benchmark"
    assert marker["recipe"] == "A09S"
    assert all(
        (experiment.A09_EVIDENCE / name).is_file()
        and experiment.file_hash(experiment.A09_EVIDENCE / name) == digest
        for name, digest in marker["files_sha256"].items()
    )
    assert inspected["ancestor_status"] == "complete_and_bound"
    assert inspected["a11_ancestor_status"] == "complete_and_bound"
    assert inspected["max_a11l_spool_bytes"] == 23_801_421_424
    assert inspected["max_a12l_spool_bytes"] == 55_266_822_864
    assert inspected["worker_status"] == "registered"
    frozen = experiment.freeze_candidate(tmp_path / "freeze.json")
    assert frozen["recipes"] == ["A12L"]
    assert frozen["deferred_recipes"] == []
    assert frozen["run_permission"] is False


def test_review_requires_an_immutable_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "FREEZE", tmp_path / "missing.json")
    with pytest.raises(PermissionError, match="immutable freeze"):
        experiment.write_review(tmp_path / "review.json", kind="validation",
                                verdict="PASS", evidence={"tests": "5 passed"})


def test_authorization_requires_exact_post_freeze_user_command():
    parameter = inspect.signature(experiment.write_authorization).parameters.get(
        "user_command"
    )
    assert parameter is not None
    assert parameter.default is inspect.Parameter.empty


def test_freeze_binds_split_folds_labels_and_comparison_files(tmp_path):
    frozen = experiment.freeze_candidate(tmp_path / "freeze.json")
    config = experiment.load_config()
    required = {
        config["sources"][name]
        for name in ("split", "folds", "labels", "comparison")
    }
    assert required <= set(frozen["source_sha256"])
    marker = experiment._local(config["sources"]["a09s_complete_marker"])
    assert frozen["ancestor_complete_sha256"] == experiment.file_hash(marker)


def test_freeze_binds_reused_a09s_and_u512_control_artifacts(tmp_path):
    frozen = experiment.freeze_candidate(tmp_path / "freeze.json")
    required = {
        "artifacts/runs/x1_a09_a09s_20261103/A09S/base/G/complete.json",
        "artifacts/runs/x1_a09_a09s_20261103/A09S/meta_predictions/noE/manifest.json",
        "artifacts/runs/x1_a09_a09s_20261103/A09S/oof/noE/result.json",
        "artifacts/runs/x1_a09_a09s_20261103/A09S/final/noE/pair_complete.json",
        "artifacts/runs/x1_a09_a09s_20261103/shared_scaler/complete.json",
        "artifacts/runs/global_scale_specialists_residual_20261101/base_meta/scaler.npz",
        "artifacts/runs/global_scale_specialists_residual_20261101/gate/model.npz",
        "configs/universal_compare_u512.json",
        "artifacts/runs/residual_ensemble_a14r11_20261104/u512/BLEND-RAW/metrics.json",
        "artifacts/runs/residual_ensemble_a14r11_20261104/u512/BLEND-RAW/predictions.npy",
        "artifacts/runs/residual_ensemble_a14r11_20261104/u512/BLEND-RAW/moments.npz",
        "artifacts/runs/residual_ensemble_a14r11_20261104/u512/result.json",
        "artifacts/runs/residual_ensemble_a14r11_20261104/u512/complete.json",
    }
    assert required <= set(frozen["source_sha256"])


def test_a12l_freeze_authorizes_only_a12l_stages(tmp_path):
    frozen = experiment.freeze_candidate(tmp_path / "freeze.json")
    assert frozen["recipes"] == ["A12L"]
    assert frozen["deferred_recipes"] == []
    assert frozen["stages"] == [
        "A12L_base", "A12L_meta", "A12L_oof",
        "A12L_final", "A12L_native", "A12L_benchmark",
    ]
    assert frozen["deferred_stages"] == []
    assert frozen["control_binding"]["recipe"] == "A14-ENS: BLEND-RAW"
    assert set(frozen["a11_ancestor_complete_sha256"]) == {
        "preparation", "A11L_base", "A11L_meta", "A11L_oof",
        "A11L_final", "A11L_native", "A11L_benchmark",
    }


def test_result_control_binding_uses_frozen_a14_identity_not_membership_legacy_label():
    candidate = experiment.inspect_candidate()
    control = experiment._local(candidate["config"]["comparison"]["control_directory"])
    metrics = json.loads((control / "metrics.json").read_text(encoding="utf-8"))
    binding = experiment._control_result_binding(candidate, metrics)
    assert binding["recipe"] == "A14-ENS: BLEND-RAW"
    assert binding["directory"] == candidate["config"]["comparison"]["control_directory"]
    assert binding["metrics"] == metrics
    assert binding["recipe"] != candidate["comparison"]["control"]["recipe"]


def test_publisher_rejects_control_row_mean_that_differs_from_frozen_a14():
    row = ("| [A14-ENS: BLEND-RAW](metrics.json) | U512 | 0,416254 | 0,427713 | "
           "**0,421983** | **0,000000** |  | control |")
    assert experiment._validated_displayed_control_mean([row]) == 0.421983
    with pytest.raises(ValueError, match="displayed control mean"):
        experiment._validated_displayed_control_mean([row.replace("0,421983", "0,421984")])


def test_benchmark_stage_publishes_before_writing_completion_marker(monkeypatch):
    calls = []
    result = {"status": "complete"}
    monkeypatch.setattr(experiment, "_completed_stage", lambda stage: None)
    monkeypatch.setattr(
        experiment, "_run_u512",
        lambda candidate, lease, recipe: calls.append("score") or result,
    )
    monkeypatch.setattr(
        experiment, "_publish_u512",
        lambda value, lease, recipe: calls.append("publish") or {"status": "published"},
    )
    monkeypatch.setattr(
        experiment, "_write_stage_marker",
        lambda stage, files, **details: calls.append("complete") or {
            "stage": stage, "files": list(files), **details,
        },
    )

    lease = type("Lease", (), {"health_snapshot": lambda self: {}})()
    marker = experiment._stage_benchmark({}, lease, recipe="A12L")

    assert calls == ["score", "publish", "complete"]
    assert marker["publication"] == "published"
    assert [path.name for path in marker["files"]] == ["result.json", "publication.json"]


def test_benchmark_narrow_request_coexists_with_live_catboost(tmp_path, monkeypatch):
    import copy
    from alpha_connectome import research_parallel as parallel

    policy_path = experiment.ROOT / "configs/parallel_workers_v1.json"
    original = policy_path.read_bytes()
    config = tmp_path / "configs/policy.json"
    config.parent.mkdir()
    config.write_bytes(original)
    gib = 2**30
    health = {"host_visibility_confirmed": True, "gpu_available": True,
              "gpu_total_bytes": 16 * gib, "gpu_free_bytes": 15 * gib,
              "ram_available_bytes": 64 * gib, "disk_free_bytes": 200 * gib,
              "logical_cpus": 20, "processes": [
                  {"pid": pid, "created": str(pid), "parent_pid": 0,
                   "name": "python.exe", "rss_bytes": gib} for pid in (101, 102)]}

    class Job:
        def __init__(self, ram):
            self.ram = ram

        def usage(self):
            return {"cpu_seconds": 1., "peak_ram_bytes": gib, "active_processes": 1}

    make_pool = lambda: parallel.WorkerPool(
        config, snapshot=lambda: copy.deepcopy(health), clock=lambda: 10., job_factory=Job)
    monkeypatch.setattr(parallel.os, "getpid", lambda: 101)
    cat = make_pool()
    cat_lease = cat.acquire("cat_a11_a12", "A11C_base", cuda=False)
    try:
        monkeypatch.setattr(parallel.os, "getpid", lambda: 102)
        activation_profile = experiment._load_activation_profile(experiment.load_config())[1]
        benchmark_profile = experiment.load_config()["resources"]["benchmark_request"]
        full = experiment._apply_a12_activation(make_pool(), activation_profile)
        with pytest.raises(parallel.WorkerBusy, match="reserved cpu_threads"):
            full.acquire("lgb_a11", "A12L_benchmark", cuda=False)
        health["ram_available_bytes"] = int(31.5 * gib)
        health["processes"][0]["rss_bytes"] = 9 * gib
        narrowed = experiment._apply_benchmark_request(
            experiment._apply_a12_activation(make_pool(), activation_profile),
            "A12L_benchmark", benchmark_profile,
        )
        assert narrowed.policy_sha256 == cat.policy_sha256
        assert narrowed.policy["limits"]["minimum_available_ram_bytes"] == 4 * gib
        assert cat.policy["limits"]["minimum_available_ram_bytes"] == 8 * gib
        with narrowed.acquire("lgb_a11", "A12L_benchmark", cuda=False) as lease:
            assert lease.entry["cpu_threads"] == 4
            assert lease.entry["ram_limit"] == 4 * gib
            assert lease.entry["disk_limit"] == 6 * gib
            assert narrowed.job.ram == 4 * gib
            # The already loaded peer must still read/check the same journal.
            cat_lease.check(force=True)
            assert len([e for e in cat._state()["leases"].values() if not e["closed"]]) == 2
        assert config.read_bytes() == original
        assert policy_path.read_bytes() == original
        with pytest.raises(PermissionError):
            experiment._apply_benchmark_request(make_pool(), "A12L_base",
                                                benchmark_profile)
        with pytest.raises(PermissionError):
            experiment._apply_benchmark_request(make_pool(), "A12L_benchmark",
                                                {**benchmark_profile, "cpu_threads": 9})
    finally:
        cat_lease.close()

