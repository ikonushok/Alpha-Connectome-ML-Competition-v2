from __future__ import annotations

from contextlib import nullcontext
import hashlib
import importlib.util
import json
import subprocess
import sys
import textwrap
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

import alpha_connectome.research_catboost_specialists as cat_experiment
from alpha_connectome.research_catboost_specialists import (
    EVIDENCE,
    STAGES,
    TrainingSpool,
    _residual_config,
    branch_plan,
    fit_pair,
    inspect_candidate,
    layout_estimate,
    load_config,
    load_pair,
    load_training_spool,
    materialize_s4_training,
    orchestrate_branch,
    require_execution_gates,
    routed_tree_predictions,
    s4_rows,
)
from alpha_connectome.research_x1_specialists import s4_loss_mask


def _activation_module():
    path = cat_experiment.ROOT / "scripts/activate_catboost_branch_parallel.py"
    spec = importlib.util.spec_from_file_location("activate_catboost_branch_parallel", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _a12c_amendment_module():
    path = cat_experiment.ROOT / "scripts/run_a12c_parallel_amended.py"
    spec = importlib.util.spec_from_file_location("run_a12c_parallel_amended", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _sequence(seq_ix: int):
    raw = np.zeros((20_000, 112), np.float32)
    raw[:, 0] = np.arange(20_000, dtype=np.float32) / np.float32(20_000)
    target = np.column_stack((
        np.full(20_000, 0.5 + seq_ix / 100.0, np.float32),
        np.full(20_000, -1.0, np.float32),
    ))
    mask = np.arange(20_000) >= 99
    return raw, target, mask


def test_exact_recipe_split_and_u512_are_static_only():
    candidate = inspect_candidate()
    assert candidate["training_u512_overlap"] == 0
    assert candidate["data_opened"] is False and candidate["fit_run"] is False
    assert candidate["counts"] == {
        "G": {"sequences": 6144, "s4_rows": 30567933},
        "E1": {"sequences": 771, "s4_rows": 3835919},
        "E2": {"sequences": 719, "s4_rows": 3577206},
        "E3": {"sequences": 2008, "s4_rows": 9990305},
        "E4": {"sequences": 2646, "s4_rows": 13164503},
    }
    config = load_config()
    assert config["catboost"]["iterations"] == 300
    assert config["catboost"]["bootstrap_type"] == "No"
    assert config["scope"]["fit_permission"] is False


def test_global_layout_separates_file_size_from_unmeasured_peak_ram():
    estimate = layout_estimate(30_567_933)
    assert estimate["mmap_file_bytes"] == 54_777_735_936
    assert estimate["quantized_one_byte_payload_bytes"] == 13_694_433_984
    assert estimate["full_copy_reservation_scenario_bytes"] == 128_033_960_080
    assert estimate["mmap_file_bytes_are_peak_ram"] is False
    assert estimate["peak_ram_status"] == "pending full-scale measurement"


def test_direct_f_order_spool_uses_exact_s4_rows_and_common_mu(tmp_path):
    ids = [17, 7]
    sequences = {seq: _sequence(seq) for seq in ids}
    mean, scale = np.zeros(448, np.float32), np.ones(448, np.float32)
    mu = np.array([0.25, 2.0], np.float32)
    spool = materialize_s4_training(
        sequences.__getitem__, ids, tmp_path / "spool", (mean, scale), mu,
    )
    assert spool.rows == s4_rows(ids)
    assert spool.weight_mean == (0.25, 2.0)
    features = np.load(spool.features, mmap_mode="r", allow_pickle=False)
    try:
        assert features.flags.f_contiguous and not features.flags.c_contiguous
        assert features.shape == (spool.rows, 448)
    finally:
        features._mmap.close()
    w0 = np.memmap(spool.weights[0], dtype=np.float32, mode="r", shape=(spool.rows,))
    w1 = np.memmap(spool.weights[1], dtype=np.float32, mode="r", shape=(spool.rows,))
    try:
        assert np.allclose(w0[:32], np.float32((0.5 + 0.17) / 0.25))
        assert np.array_equal(w1[:32], np.full(32, 0.5, np.float32))
    finally:
        w0._mmap.close(); w1._mmap.close()
    assert not (spool.directory / "features.c.float32").exists()
    assert load_training_spool(spool.directory, ids).manifest_sha256 == spool.manifest_sha256


def test_global_spool_reopens_feature_mmap_between_bounded_batches(
        tmp_path, monkeypatch):
    ids = [17, 7]
    sequences = {seq: _sequence(seq) for seq in ids}
    mean, scale = np.zeros(448, np.float32), np.ones(448, np.float32)
    mu = np.array([0.25, 2.0], np.float32)
    modes = []
    original = cat_experiment.np.lib.format.open_memmap

    def tracking_open_memmap(*args, **kwargs):
        modes.append(kwargs.get("mode", args[1] if len(args) > 1 else "r+"))
        return original(*args, **kwargs)

    monkeypatch.setattr(
        cat_experiment.np.lib.format, "open_memmap", tracking_open_memmap)
    spool = materialize_s4_training(
        sequences.__getitem__, ids, tmp_path / "spool", (mean, scale), mu,
        batch_sequences=1,
    )
    assert spool.rows == s4_rows(ids)
    assert modes[:2] == ["w+", "r+"]
    assert modes.count("r+") == 1


def test_s4_is_loss_selection_not_history_truncation():
    mask = np.arange(20_000) >= 99
    selected = s4_loss_mask(17, mask)
    assert int(selected.sum()) == 4976
    assert selected[99] and selected[103]
    assert not selected[100]
    assert hashlib.sha256(np.packbits(selected).tobytes()).hexdigest() == (
        "1c8860da7e49f4aaa324f1878608df6a3b77f7518e53ca833c822ee5514c7383"
    )


def test_tree_routing_uses_prefix_gate_and_keeps_e_warmup_zero():
    class Gate:
        def route(self, raw):
            assert raw.shape == (20_000, 112)
            return 2

    class Pair:
        def __init__(self, value):
            self.value = np.float32(value)
            self.calls = []

        def predict(self, values):
            self.calls.append(values.shape)
            return np.full((len(values), 2), self.value, np.float32)

    raw = np.zeros((20_000, 112), np.float32)
    x1 = np.zeros((20_000, 448), np.float32)
    specialists = [Pair(value) for value in range(4)]
    route, global_prediction, specialist = routed_tree_predictions(
        raw, x1, Gate(), lambda values: np.ones((len(values), 2), np.float32), specialists,
    )
    assert route == 2
    assert np.array_equal(global_prediction, np.ones((20_000, 2), np.float32))
    assert np.array_equal(specialist[:99], np.zeros((99, 2), np.float32))
    assert np.array_equal(specialist[99:], np.full((19_901, 2), 2, np.float32))
    assert [pair.calls for pair in specialists] == [[], [], [(19_901, 448)], []]


def test_branch_plans_keep_ancestor_order_and_mandatory_tail():
    candidate = inspect_candidate()
    a11 = branch_plan("A11C", candidate)
    a12 = branch_plan("A12C", candidate)
    assert a11["models"] == ["E1", "E2", "E3", "E4"]
    assert a12["models"] == ["G"]
    assert a11["stages"] == a12["stages"] == list(STAGES)
    assert a11["mandatory_after_negative_meta"] == ["final", "lin", "native", "u512"]
    assert not any("64 GiB" in blocker for blocker in a11["blockers"] + a12["blockers"])
    assert any("feasibility remains pending" in note for note in a12["resource_notes"])
    a11c_base_complete = (EVIDENCE / "stages/A11C_base.complete.json").is_file()
    assert any("A11C specialists" in blocker for blocker in a12["blockers"]) is not a11c_base_complete
    assert not a11["fit_allowed"] and not a12["fit_allowed"]


def test_runtime_bindings_match_a09s_layout_and_authorized_gates_are_metadata_only():
    config = load_config()
    ancestor = config["ancestor_a09s"]
    assert ancestor["scaler"].endswith("/shared_scaler")
    assert ancestor["meta_predictions"].endswith("/A09S/meta_predictions/full")
    assert ancestor["noe_meta_predictions"].endswith("/A09S/meta_predictions/noE")
    assert ancestor["noe_oof"].endswith("/A09S/oof/noE")
    assert ancestor["noe_final"].endswith("/A09S/final/noE")
    assert config["resources"]["stages"] == [
        "preparation",
        "A11C_base", "A11C_meta", "A11C_oof", "A11C_final", "A11C_native", "A11C_u512",
        "A12C_base", "A12C_meta", "A12C_oof", "A12C_final", "A12C_native", "A12C_u512",
    ]
    candidate = require_execution_gates()
    assert candidate["training_u512_overlap"] == 0
    assert candidate["data_opened"] is False
    assert candidate["fit_run"] is False


def test_residual_config_maps_frozen_neural_profile_to_optimizer_contract():
    residual = _residual_config(load_config())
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


def test_inspect_allows_explicit_revision_before_new_freeze_exists(
        tmp_path, monkeypatch):
    monkeypatch.setattr(cat_experiment, "FREEZE", tmp_path / "revision.freeze.json")
    candidate = cat_experiment.inspect_candidate()
    assert candidate["admission_status"] == "incompatible"
    assert "parent worker cat_a11_a12 is not admitted" in candidate["blockers"]


def test_scientific_freeze_precedes_revision_parallel_admission(
        tmp_path, monkeypatch):
    freeze = tmp_path / "revision.freeze.json"
    monkeypatch.setattr(cat_experiment, "FREEZE", freeze)
    frozen = cat_experiment.freeze_candidate(freeze)
    assert frozen["status"] == "frozen_pending_independent_reviews_and_authorization"
    assert freeze.is_file()


def test_scientific_source_binding_excludes_post_freeze_admission():
    candidate = cat_experiment.inspect_candidate()
    admission = cat_experiment.PARALLEL_ADMISSION.relative_to(
        cat_experiment.ROOT).as_posix()
    assert admission not in candidate["source_sha256"]


def test_parallel_admission_can_precede_revision_authorization(
        tmp_path, monkeypatch):
    config = load_config()
    policy_path = cat_experiment._local(config["resources"]["policy"])
    policy = cat_experiment._read_json(policy_path)
    worker = policy["workers"][config["resources"]["worker_id"]]
    freeze = tmp_path / "revision.freeze.json"
    freeze.write_text('{"status":"frozen"}\n', encoding="utf-8")
    admission = tmp_path / "revision.parallel_admission.json"
    admission.write_text(json.dumps({
        "status": "validated",
        "scientific_protocol_unchanged": True,
        "scientific_freeze_sha256": cat_experiment.file_hash(freeze),
        "resource_profile": {
            "worker_id": "cat_a11_a12",
            "cpu_threads": 8,
            "max_ram_bytes": 32 * cat_experiment.GIB,
            "max_vram_bytes": 12 * cat_experiment.GIB,
            "max_owned_disk_bytes": 64 * cat_experiment.GIB,
            "minimum_available_ram_bytes": 8 * cat_experiment.GIB,
            "minimum_free_vram_bytes": 2 * cat_experiment.GIB,
            "minimum_free_disk_bytes": 32 * cat_experiment.GIB,
        },
        "policy_binding": {
            "path": policy_path.relative_to(cat_experiment.ROOT).as_posix(),
            "file_sha256": cat_experiment.file_hash(policy_path),
            "canonical_sha256": cat_experiment.canonical_hash(policy),
        },
    }), encoding="utf-8")
    monkeypatch.setattr(cat_experiment, "FREEZE", freeze)
    monkeypatch.setattr(cat_experiment, "PARALLEL_ADMISSION", admission)
    monkeypatch.setattr(cat_experiment, "AUTHORIZATION", tmp_path / "missing.authorization.json")
    assert cat_experiment._parallel_admission_valid(policy_path, policy, worker)


def test_concurrent_a11c_profile_is_exact_narrow_and_keeps_policy_identity():
    policy = cat_experiment._read_json(
        cat_experiment.ROOT / "configs/parallel_workers_v1.json")
    canonical = cat_experiment.canonical_hash(policy)
    registry_sha = "bd802f9e23af725ab514774053bc30666883560ad52696af29b40ff337fa7e01"
    pool = SimpleNamespace(policy=deepcopy(policy), policy_sha256=registry_sha)
    amendment = {
        "policy_binding": {
            "canonical_sha256": canonical,
            "registry_policy_sha256": registry_sha,
        },
        "concurrent_override": {
            "enabled": True,
            "user_command": cat_experiment.CONCURRENT_A11C_COMMAND,
            "stages": list(cat_experiment.CONCURRENT_A11C_STAGES),
            "max_cpu_threads": 16,
            "max_gpu_workers": 2,
            "worker_cpu_threads": 8,
            "worker_max_ram_bytes": 8 * cat_experiment.GIB,
            "worker_max_vram_bytes": 4 * cat_experiment.GIB,
            "worker_max_owned_disk_bytes": 8 * cat_experiment.GIB,
            "scientific_protocol_unchanged": True,
            "screen_permission": False,
            "confirm_permission": False,
            "submission_permission": False,
        },
    }
    assert cat_experiment._apply_concurrent_a11c_profile(
        pool, "A11C_oof", amendment)
    assert pool.policy_sha256 == registry_sha
    assert pool.policy["limits"]["max_cpu_threads"] == 16
    assert pool.policy["limits"]["max_gpu_workers"] == 2
    worker = pool.policy["workers"]["cat_a11_a12"]
    assert worker["max_ram_bytes"] == 8 * cat_experiment.GIB
    assert worker["max_vram_bytes"] == 4 * cat_experiment.GIB
    assert worker["max_disk_bytes"] == 8 * cat_experiment.GIB
    assert not cat_experiment._apply_concurrent_a11c_profile(
        pool, "A12C_oof", amendment)
    changed = deepcopy(amendment)
    changed["concurrent_override"]["max_gpu_workers"] = 3
    with pytest.raises(PermissionError, match="unreviewed"):
        cat_experiment._apply_concurrent_a11c_profile(
            pool, "A11C_oof", changed)


def test_publish_accepts_current_canonical_delta_header(tmp_path, monkeypatch):
    evidence = tmp_path / "artifacts/runs/catboost_specialists_a11c_a12c_20261103"
    benchmark = evidence / "A11C/benchmark"
    benchmark.mkdir(parents=True)
    (benchmark / "result.json").write_text("{}\n", encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()
    labels = (
        "A11C: GX1-S4 + E CatBoost",
        "A11C-NOE: GX1-S4 + R-STD, без E (A11C)",
    )
    header = (
        "| Модель / рецепт | Этап · выборка | WP t0 | WP t1 | Средний WP | "
        "Δ к A14-ENS | Submissions | Итог |"
    )
    separator = "|---|---|---:|---:|---:|---:|---|---|"
    planned = [
        f"| {label} | U512 · план | — | — | — | — |  | Запланирован |"
        for label in labels
    ]
    document = docs / "model_results.md"
    control = (
        "| [A14-ENS: BLEND-RAW](control/metrics.json) | U512 | 0,416254 | "
        "0,427713 | **0,421983** | **0,000000** |  | Контроль |"
    )
    document.write_text("\n".join((header, separator, control, *planned, "")),
                        encoding="utf-8")

    class Pool:
        def document_lock(self, name):
            assert name == "model_results"
            return nullcontext()

    class Lease:
        pool = Pool()

    membership = "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
    result = {
        "status": "complete",
        "branch": "A11C",
        "membership_sha256": membership,
        "metrics": {
            name: {"wp_t0": .39, "wp_t1": .41, "wp": .40}
            for name in ("A11C", "A11C-NOE")
        },
        "deltas": {
            name: {"wp": -.02} for name in ("A11C", "A11C-NOE")
        },
        "paired_bootstrap": {
            name: {"ci95_delta_mean": [-.03, -.01]}
            for name in ("A11C", "A11C-NOE")
        },
    }
    monkeypatch.setattr(cat_experiment, "ROOT", tmp_path)
    monkeypatch.setattr(cat_experiment, "EVIDENCE", evidence)
    monkeypatch.setattr(
        cat_experiment, "load_config",
        lambda: {"sources": {"comparison_membership_sha256": membership}},
    )
    marker = cat_experiment._publish_u512(result, Lease(), branch="A11C")
    assert marker["status"] == "published"
    updated = document.read_text(encoding="utf-8")
    assert "U512 · план" not in updated
    assert all(f"[{label}]" in updated for label in labels)


def test_a11c_u512_reuse_is_exact_and_rejects_metric_tampering(tmp_path, monkeypatch):
    root = tmp_path
    result_path = root / (
        "artifacts/runs/catboost_specialists_a11c_a12c_20261103/"
        "A11C/benchmark/result.json"
    )
    result_path.parent.mkdir(parents=True)
    old_freeze = root / "configs/experiment_catboost_specialists_v1.r4.freeze.json"
    old_authorization = root / (
        "configs/experiment_catboost_specialists_v1.r4.authorization.json"
    )
    old_freeze.parent.mkdir(parents=True)
    old_freeze.write_text('{"status":"frozen"}\n', encoding="utf-8")
    old_authorization.write_text('{"run_permission":true}\n', encoding="utf-8")
    membership = "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
    metrics = {
        name: {"wp_t0": .39, "wp_t1": .41, "wp": .40}
        for name in cat_experiment.BENCHMARK_VARIANTS["A11C"]
    }
    metric_hashes = {}
    for name, value in metrics.items():
        path = result_path.parent / "variants" / name / "metrics.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(value) + "\n", encoding="utf-8")
        metric_hashes[name] = cat_experiment.file_hash(path)
    result = {
        "status": "complete", "branch": "A11C",
        "membership_sha256": membership, "metrics": metrics,
        "freeze_sha256": cat_experiment.file_hash(old_freeze),
        "authorization_sha256": cat_experiment.file_hash(old_authorization),
    }
    result_path.write_text(json.dumps(result) + "\n", encoding="utf-8")
    reuse = root / "configs/experiment_catboost_specialists_v1.r6.result_reuse.json"
    reuse.write_text(json.dumps({
        "schema": "catboost_specialists_a11c_u512_result_reuse_v1",
        "status": "authorized_for_publication_only",
        "branch": "A11C",
        "result": {
            "path": result_path.relative_to(root).as_posix(),
            "sha256": cat_experiment.file_hash(result_path),
            "membership_sha256": membership,
        },
        "origin": {
            "freeze_path": old_freeze.relative_to(root).as_posix(),
            "freeze_sha256": cat_experiment.file_hash(old_freeze),
            "authorization_path": old_authorization.relative_to(root).as_posix(),
            "authorization_sha256": cat_experiment.file_hash(old_authorization),
        },
        "variant_metrics_sha256": metric_hashes,
        "permissions": {
            "publication": True, "stage_marker": True, "rescore": False,
            "screen": False, "confirm": False, "submission": False,
        },
        "scientific_protocol_unchanged": True,
    }) + "\n", encoding="utf-8")
    authorization = {
        "a11c_u512_result_reuse_sha256": cat_experiment.file_hash(reuse),
        "a11c_u512_rescore_permission": False,
    }
    monkeypatch.setattr(cat_experiment, "ROOT", root)
    monkeypatch.setattr(cat_experiment, "RESULT_REUSE", reuse)
    loaded = cat_experiment._load_bound_a11c_u512_reuse(
        result_path, authorization, membership)
    assert loaded == result
    tampered = result_path.parent / "variants/A11C/metrics.json"
    tampered.write_text('{"wp":0.0}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="metric binding changed: A11C"):
        cat_experiment._load_bound_a11c_u512_reuse(
            result_path, authorization, membership)


def test_publish_uses_current_zero_delta_control_not_frozen_result_delta(
        tmp_path, monkeypatch):
    evidence = tmp_path / "artifacts/runs/catboost_specialists_a11c_a12c_20261103"
    benchmark = evidence / "A11C/benchmark"
    benchmark.mkdir(parents=True)
    (benchmark / "result.json").write_text("{}\n", encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()
    labels = (
        "A11C: GX1-S4 + E CatBoost",
        "A11C-NOE: GX1-S4 + R-STD, без E (A11C)",
    )
    document = docs / "model_results.md"
    document.write_text("\n".join((
        "| Модель / рецепт | Этап · выборка | WP t0 | WP t1 | Средний WP | "
        "Δ к A14-ENS | Submissions | Итог |",
        "|---|---|---:|---:|---:|---:|---|---|",
        "| [A14-ENS: BLEND-RAW](control/metrics.json) | U512 | 0,416254 | "
        "0,427713 | **0,421983** | **0,000000** |  | Контроль |",
        *(f"| {label} | U512 · план | — | — | — | — |  | Запланирован |"
          for label in labels),
        "",
    )), encoding="utf-8")

    class Pool:
        def document_lock(self, name):
            assert name == "model_results"
            return nullcontext()

    class Lease:
        pool = Pool()

    membership = "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
    result = {
        "status": "complete", "branch": "A11C",
        "membership_sha256": membership,
        "metrics": {
            name: {"wp_t0": .39, "wp_t1": .41, "wp": .40}
            for name in ("A11C", "A11C-NOE")
        },
        # Frozen benchmark evidence is relative to the former control and must
        # not be copied into a table whose zero-delta control is now A14-ENS.
        "deltas": {name: {"wp": -.02} for name in ("A11C", "A11C-NOE")},
        "paired_bootstrap": {
            name: {"ci95_delta_mean": [-.03, -.01]}
            for name in ("A11C", "A11C-NOE")
        },
    }
    monkeypatch.setattr(cat_experiment, "ROOT", tmp_path)
    monkeypatch.setattr(cat_experiment, "EVIDENCE", evidence)
    monkeypatch.setattr(
        cat_experiment, "load_config",
        lambda: {"sources": {"comparison_membership_sha256": membership}},
    )

    cat_experiment._publish_u512(result, Lease(), branch="A11C")
    updated = document.read_text(encoding="utf-8")
    assert updated.count("**−0,021983**") == 2
    assert updated.count("CI к A14-ENS не рассчитывался") == 2
    assert "−0,030000" not in updated and "−0,010000" not in updated


def test_branch_parallel_policy_partitions_worker_without_changing_budgets(tmp_path):
    activation = _activation_module()
    original = cat_experiment._read_json(
        cat_experiment.ROOT / "configs/parallel_workers_v1.json")
    target = activation.build_branch_policy(original)
    assert "cat_a11_a12" not in target["workers"]
    assert target["workers"]["cat_a11"]["cpu_threads"] == 8
    assert target["workers"]["cat_a11"]["max_ram_bytes"] == 8 * cat_experiment.GIB
    assert target["workers"]["cat_a12"]["max_ram_bytes"] == 24 * cat_experiment.GIB
    assert target["workers"]["cat_a11"]["max_vram_bytes"] == 4 * cat_experiment.GIB
    assert target["workers"]["cat_a12"]["max_vram_bytes"] == 8 * cat_experiment.GIB
    assert target["limits"]["max_cpu_threads"] == 16
    for key, value in target["cumulative_budget"].items():
        assert value == sum(stage[key] for worker in target["workers"].values()
                            for stage in worker["stages"].values())
    path = tmp_path / "parallel_workers_v1.json"
    path.write_text(json.dumps(target), encoding="utf-8")
    from alpha_connectome.research_parallel import WorkerPool
    WorkerPool(path, snapshot=lambda: {}, job_factory=lambda _: None)


def test_branch_parallel_admission_and_acquire_select_exact_branch_worker(
        tmp_path, monkeypatch):
    activation = _activation_module()
    original = cat_experiment._read_json(
        cat_experiment.ROOT / "configs/parallel_workers_v1.json")
    target = activation.build_branch_policy(original)
    policy_path = tmp_path / "parallel_workers_v1.json"
    policy_path.write_text(json.dumps(target), encoding="utf-8")
    freeze = tmp_path / "freeze.json"
    freeze.write_text('{"status":"frozen"}\n', encoding="utf-8")
    admission = tmp_path / "admission.json"
    admission.write_text(json.dumps({
        "status": "validated",
        "scientific_protocol_unchanged": True,
        "scientific_freeze_sha256": cat_experiment.file_hash(freeze),
        "branch_parallel": {"enabled": True,
                            "user_command": cat_experiment.BRANCH_PARALLEL_COMMAND},
        "policy_binding": {
            "path": policy_path.relative_to(cat_experiment.ROOT).as_posix(),
            "file_sha256": cat_experiment.file_hash(policy_path),
            "canonical_sha256": cat_experiment.canonical_hash(target),
        },
    }), encoding="utf-8")
    monkeypatch.setattr(cat_experiment, "FREEZE", freeze)
    monkeypatch.setattr(cat_experiment, "PARALLEL_ADMISSION", admission)
    assert cat_experiment._branch_parallel_admission_valid(policy_path, target)

    acquired = []
    class Pool:
        def __init__(self, path):
            self.policy = target
        def acquire(self, worker, stage, *, cuda):
            acquired.append((worker, stage, cuda))
            return object()

    import alpha_connectome.research_parallel as parallel
    monkeypatch.setattr(parallel, "WorkerPool", Pool)
    monkeypatch.setattr(cat_experiment, "require_execution_gates", lambda: {
        "policy_path": policy_path,
        "config": {"resources": {"stages": ["A11C_oof", "A12C_base"],
                                   "worker_id": "cat_a11_a12"}},
    })
    cat_experiment.acquire_stage("A11C_oof")
    cat_experiment.acquire_stage("A12C_base")
    assert acquired == [("cat_a11", "A11C_oof", True),
                        ("cat_a12", "A12C_base", False)]


def test_a12c_runtime_amendment_keeps_identity_and_bounds_base_resources():
    amended = _a12c_amendment_module()
    amendment = amended.load_amendment()
    from alpha_connectome.research_parallel import WorkerPool
    policy = cat_experiment.ROOT / "configs/parallel_workers_v1.json"
    pool = WorkerPool(policy, snapshot=lambda: {}, job_factory=lambda _: None)
    identity = pool.policy_sha256
    calls = []
    experiment = SimpleNamespace(
        _apply_concurrent_a11c_profile=lambda pool, stage, admission: calls.append(stage) or False)
    amended.install_parallel_overlay(experiment, amendment)

    assert experiment._apply_concurrent_a11c_profile(pool, "A12C_base", {}) is True
    assert calls == []
    assert pool.policy_sha256 == identity
    assert pool.policy["limits"]["minimum_available_ram_bytes"] == 4 * cat_experiment.GIB
    assert pool.policy["limits"]["minimum_free_disk_bytes"] == 28 * cat_experiment.GIB
    assert pool.policy["workers"]["cat_a11_a12"]["cpu_threads"] == 4
    assert pool.policy["workers"]["cat_a11_a12"]["max_ram_bytes"] == 45 * cat_experiment.GIB
    assert pool.policy["workers"]["cat_a11_a12"]["max_disk_bytes"] == 68 * cat_experiment.GIB
    pool = WorkerPool(policy, snapshot=lambda: {}, job_factory=lambda _: None)
    assert experiment._apply_concurrent_a11c_profile(pool, "A12C_oof", {}) is True
    assert pool.policy_sha256 == identity == amendment["base_policy_sha256"]
    assert pool.policy["limits"]["max_gpu_workers"] == 2
    assert pool.policy["limits"]["max_cpu_threads"] == 20
    worker = pool.policy["workers"]["cat_a11_a12"]
    assert worker["cpu_threads"] == 4
    assert worker["max_ram_bytes"] == 8 * cat_experiment.GIB
    assert worker["max_vram_bytes"] == 4 * cat_experiment.GIB
    assert worker["max_disk_bytes"] == 12 * cat_experiment.GIB


def test_orchestrator_retains_failure_and_resumes_completed_prefix(tmp_path):
    calls = []
    fail_once = {"meta": True}

    def handler(stage):
        def run():
            calls.append(stage)
            if stage == "meta" and fail_once.pop("meta", False):
                raise RuntimeError("synthetic stop")
            return {"status": "complete", "stage_payload": stage}
        return run

    handlers = {stage: handler(stage) for stage in STAGES}
    with pytest.raises(RuntimeError, match="synthetic stop"):
        orchestrate_branch("A11C", tmp_path / "run", handlers)
    assert calls == ["base", "meta"]
    assert (tmp_path / "run/meta/attempts/attempt_001/failure.json").is_file()
    result = orchestrate_branch("A11C", tmp_path / "run", handlers)
    assert result["status"] == "complete"
    assert calls.count("base") == 1
    assert calls.count("meta") == 2
    assert (tmp_path / "run/meta/attempts/attempt_001/failure.json").is_file()
    assert (tmp_path / "run/meta/attempts/attempt_002/result.json").is_file()


def test_completed_stage_sha_change_is_fail_closed(tmp_path):
    handlers = {stage: (lambda stage=stage: {"status": "complete", "value": stage})
                for stage in STAGES}
    orchestrate_branch("A11C", tmp_path / "run", handlers)
    result = tmp_path / "run/base/attempts/attempt_001/result.json"
    result.write_text(json.dumps({"status": "complete", "value": "changed"}), encoding="utf-8")
    with pytest.raises(ValueError, match="completed stage artifact changed"):
        orchestrate_branch("A11C", tmp_path / "run", handlers)


def test_fit_pair_quantizes_two_targets_and_reloads_exact_iteration300(tmp_path):
    import catboost as cb

    rng = np.random.default_rng(17)
    rows = 96
    feature_path = tmp_path / "features.f.npy"
    features = np.lib.format.open_memmap(
        feature_path, mode="w+", dtype=np.float32, shape=(rows, 448), fortran_order=True)
    features[:] = rng.standard_normal(features.shape).astype(np.float32)
    features.flush(); features._mmap.close()
    labels, weights = [], []
    for kind in ("label", "weight"):
        paths = labels if kind == "label" else weights
        for target in (0, 1):
            path = tmp_path / f"{kind}{target}.float32"
            values = np.memmap(path, dtype=np.float32, mode="w+", shape=(rows,))
            values[:] = (rng.standard_normal(rows).astype(np.float32) if kind == "label"
                         else np.ones(rows, np.float32))
            values.flush(); values._mmap.close(); paths.append(path)
    spool = TrainingSpool(
        tmp_path, feature_path, tuple(labels), tuple(weights), rows, (17,),
        (1.0, 1.0), "synthetic-manifest-sha",
    )
    output = tmp_path / "fit"
    pair = fit_pair(cb, spool, output, "G", load_config(), cleanup_quantized=True)
    reloaded = load_pair(cb, output, "G")
    sample = rng.standard_normal((32, 448)).astype(np.float32)
    assert all(model.tree_count_ == 300 for model in pair.boosters)
    assert np.array_equal(pair.predict(sample), reloaded.predict(sample))
    assert not list(output.glob("*.quantized"))
    assert all(record["quantized_retained"] is False
               for record in json.loads((output / "complete.json").read_text())["targets"])


def test_fit_pair_direct_quantized_keeps_label_mmap_alive_during_fit(tmp_path, monkeypatch):
    import catboost as cb

    rng = np.random.default_rng(17)
    rows = 96
    feature_path = tmp_path / "features.f.npy"
    features = np.lib.format.open_memmap(
        feature_path, mode="w+", dtype=np.float32, shape=(rows, 448), fortran_order=True)
    features[:] = rng.standard_normal(features.shape).astype(np.float32)
    features.flush(); features._mmap.close()
    labels, weights = [], []
    for kind in ("label", "weight"):
        paths = labels if kind == "label" else weights
        for target in (0, 1):
            path = tmp_path / f"{kind}{target}.float32"
            values = np.memmap(path, dtype=np.float32, mode="w+", shape=(rows,))
            values[:] = (rng.standard_normal(rows).astype(np.float32) if kind == "label"
                         else np.ones(rows, np.float32))
            values.flush(); values._mmap.close(); paths.append(path)
    spool = TrainingSpool(
        tmp_path, feature_path, tuple(labels), tuple(weights), rows, (17,),
        (1.0, 1.0), "synthetic-manifest-sha",
    )

    mappings = []
    original_load = cat_experiment.np.load
    original_memmap = cat_experiment.np.memmap

    def tracking_load(*args, **kwargs):
        mapping = original_load(*args, **kwargs)
        mappings.append(mapping)
        return mapping

    def tracking_memmap(*args, **kwargs):
        mapping = original_memmap(*args, **kwargs)
        mappings.append(mapping)
        return mapping

    monkeypatch.setattr(cat_experiment.np, "load", tracking_load)
    monkeypatch.setattr(cat_experiment.np, "memmap", tracking_memmap)

    class InspectingRegressor:
        tree_count_ = 300

        def __init__(self, **_kwargs):
            pass

        def fit(self, training_pool, **_kwargs):
            assert training_pool.is_quantized()
            features, label, weight = mappings[-3:]
            assert features._mmap.closed
            assert not label._mmap.closed
            assert weight._mmap.closed

        def save_model(self, path, *, format):
            assert format == "cbm"
            cat_experiment.Path(path).write_bytes(b"synthetic-cbm")

    fake_cb = SimpleNamespace(Pool=cb.Pool, CatBoostRegressor=InspectingRegressor)
    pair = fit_pair(
        fake_cb, spool, tmp_path / "fit", "G", load_config(),
        persist_quantized=False,
    )
    assert all(model.tree_count_ == 300 for model in pair.boosters)
    assert all(mapping._mmap.closed for mapping in mappings)


@pytest.mark.parametrize(
    ("closed_mappings", "expected_success"),
    [
        ("none", True),
        ("features", True),
        ("label", False),
        ("weight", True),
        ("all", False),
    ],
)
def test_quantized_pool_keeps_label_mmap_alive_until_fit_finishes(
        tmp_path, closed_mappings, expected_success):
    script = textwrap.dedent(
        """
        import sys
        from pathlib import Path

        import catboost as cb
        import numpy as np

        root, closed = Path(sys.argv[1]), sys.argv[2]
        rows, width = 4096, 448
        feature_path = root / "features.f.npy"
        features = np.lib.format.open_memmap(
            feature_path, mode="w+", dtype=np.float32,
            shape=(rows, width), fortran_order=True,
        )
        features[:] = np.random.default_rng(17).standard_normal(features.shape)
        features.flush()
        label = np.memmap(root / "label.float32", mode="w+", dtype=np.float32, shape=(rows,))
        weight = np.memmap(root / "weight.float32", mode="w+", dtype=np.float32, shape=(rows,))
        label[:] = np.random.default_rng(18).standard_normal(rows)
        weight[:] = np.abs(label) + np.float32(0.01)
        label.flush(); weight.flush()
        pool = cb.Pool(features, label=label, weight=weight)
        pool.quantize(
            border_count=63, feature_border_type="GreedyLogSum", nan_mode="Forbidden",
            random_seed=17, task_type="CPU",
        )
        if closed in ("features", "all"):
            features._mmap.close()
        if closed in ("label", "all"):
            label._mmap.close()
        if closed in ("weight", "all"):
            weight._mmap.close()
        model = cb.CatBoostRegressor(
            iterations=1, depth=6, loss_function="RMSE", random_seed=17,
            thread_count=4, allow_writing_files=False,
        )
        model.fit(pool, verbose=False)
        """
    )
    work = tmp_path / closed_mappings
    work.mkdir()
    completed = subprocess.run(
        [sys.executable, "-c", script, str(work), closed_mappings],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert (completed.returncode == 0) is expected_success, completed.stderr


def test_catboost_score_block_and_threads_preserve_numeric_rmse_model():
    import catboost as cb

    rng = np.random.default_rng(17)
    features = rng.standard_normal((4096, 448)).astype(np.float32)
    label = rng.standard_normal(4096).astype(np.float32)
    weight = np.abs(label).astype(np.float32)
    pool = cb.Pool(features, label=label, weight=weight)
    pool.quantize(
        border_count=63, feature_border_type="GreedyLogSum", nan_mode="Forbidden",
        random_seed=17, task_type="CPU",
    )
    baseline_parameters = cat_experiment.catboost_parameters(load_config())
    baseline_parameters["iterations"] = 20
    candidate_parameters = dict(baseline_parameters)
    candidate_parameters.update(
        thread_count=4,
        dev_score_calc_obj_block_size=256,
    )

    baseline = cb.CatBoostRegressor(**baseline_parameters)
    candidate = cb.CatBoostRegressor(**candidate_parameters)
    baseline.fit(pool, verbose=False)
    candidate.fit(pool, verbose=False)

    assert np.array_equal(baseline.get_tree_leaf_counts(), candidate.get_tree_leaf_counts())
    assert np.array_equal(baseline.get_leaf_values(), candidate.get_leaf_values())
    assert np.array_equal(baseline.predict(pool), candidate.predict(pool))


