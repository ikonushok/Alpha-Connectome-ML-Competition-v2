import json
from pathlib import Path

import numpy as np
import pytest
import catboost as cb

from alpha_connectome.research_q_normalized import (
    LatticeIndexCensus,
    ReconstructedTargetMetric,
    T03_MODEL,
    _GPUQGateV2,
    _resume_attempt_names,
    _catboost_recipe,
    _load_models,
    _predict_pair,
    build_freeze_candidate,
    build_override_freeze,
    build_split_candidate,
    inspect_candidate,
    load_memberships,
    normalize_targets,
    official_training_weights,
    reconstruct_predictions,
    reconstruct_soft_predictions,
    resource_projection,
    validate_run_authority,
)
from alpha_connectome.research_scale import Q_VALUES
from alpha_connectome.research_q_gate_v2 import load_q_gate_v2
from alpha_connectome.research import file_hash
from alpha_connectome.features import FEATURE_NAMES


def test_true_q_normalization_round_trip_matches_clipped_target():
    target = np.array(
        [[-3.0, -1.25], [-0.2, 0.0], [0.75, 2.75]], dtype=np.float32
    )
    expected = np.clip(target, -2.0, 2.0).astype(np.float32)
    for q_class in range(4):
        normalized = normalize_targets(target, q_class)
        np.testing.assert_allclose(
            normalized,
            target / np.float32(Q_VALUES[q_class]),
            rtol=0.0,
            atol=2e-6,
        )
        reconstructed = reconstruct_predictions(normalized, q_class)
        np.testing.assert_allclose(reconstructed, expected, rtol=0.0, atol=2e-7)


def test_official_training_weights_clip_without_renormalizing():
    target = np.array([[-3.0, -1.25], [-0.2, 0.0], [0.75, 2.75]], dtype=np.float32)
    np.testing.assert_array_equal(
        official_training_weights(target),
        np.array([[2.0, 1.25], [0.2, 0.0], [0.75, 2.0]], dtype=np.float32),
    )


def test_predicted_q_route_controls_reconstruction_per_row():
    normalized = np.ones((4, 2), dtype=np.float32)
    routes = np.arange(4, dtype=np.int8)
    reconstructed = reconstruct_predictions(normalized, routes)
    expected = np.repeat(np.asarray(Q_VALUES, dtype=np.float32)[:, None], 2, axis=1)
    np.testing.assert_array_equal(reconstructed, expected)
    assert np.all(np.diff(reconstructed[:, 0]) > 0)


def test_soft_q_reconstruction_is_posterior_average_of_clipped_routes():
    normalized = np.array([[1.0, 4.0], [-2.0, 0.5]], dtype=np.float32)
    posterior = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    observed = reconstruct_soft_predictions(normalized, posterior)
    expected = sum(
        posterior[q] * reconstruct_predictions(normalized, q).astype(np.float64)
        for q in range(4)
    ).astype(np.float32)
    np.testing.assert_allclose(observed, expected, rtol=0.0, atol=2e-7)
    for q_class in range(4):
        one_hot = np.eye(4, dtype=np.float64)[q_class]
        np.testing.assert_array_equal(
            reconstruct_soft_predictions(normalized, one_hot),
            reconstruct_predictions(normalized, q_class),
        )


def test_lattice_index_census_uses_raw_y_and_defers_ordinal_recipe():
    census = LatticeIndexCensus()
    for q_class in range(4):
        q = np.float32(Q_VALUES[q_class])
        target = q * np.array([[-3.0, 0.0], [1.0, 4.0], [2.0, -1.0]], dtype=np.float32)
        census.update(target.astype(np.float32), q_class, np.ones(3, dtype=bool))
    result = census.result()
    assert result["status"] == "eligible_for_separate_ordinal_freeze"
    assert result["rows"] == 12 and result["sequences"] == 4
    assert result["q_class_sequence_counts"] == [1, 1, 1, 1]
    assert result["q_class_row_counts"] == [3, 3, 3, 3]
    assert result["ordinal_recipe_frozen"] is False
    assert result["supports"][0]["histogram"] == {"-3": 4, "1": 4, "2": 4}
    assert result["supports"][1]["histogram"] == {"-1": 4, "0": 4, "4": 4}
    assert result["supports"][1]["outside_metric_clip_values"] > 0


def test_custom_metric_scores_in_raw_space_for_both_formulations():
    target = np.linspace(-1.75, 1.75, 128, dtype=np.float32)
    raw_metric = ReconstructedTargetMetric(target, None)
    _, raw_score, raw_higher = raw_metric(target.copy(), None)

    routes = np.arange(len(target), dtype=np.int8) % 4
    scales = np.asarray(Q_VALUES, dtype=np.float32)[routes]
    normalized = (target / scales).astype(np.float32)
    normalized_metric = ReconstructedTargetMetric(target, routes)
    _, normalized_score, normalized_higher = normalized_metric(normalized, None)

    assert raw_higher is True and normalized_higher is True
    assert raw_score == pytest.approx(1.0, abs=2e-7)
    assert normalized_score == pytest.approx(1.0, abs=2e-7)


def test_split_candidate_binds_disjoint_existing_memberships_without_u512():
    split = build_split_candidate()
    memberships = load_memberships(split)
    assert split["counts"] == {"fit": 512, "tune": 128, "evaluation": 2048}
    assert split["q_class_counts_q1_q4"] == {
        "fit": [67, 50, 186, 209],
        "tune": [13, 21, 41, 53],
        "evaluation": [256, 246, 671, 875],
    }
    assert split["roles_disjoint"] is True
    assert split["fit_tune_are_t03_base_subsets"] is True
    assert split["evaluation_is_exact_t03_meta"] is True
    assert split["u512_overlap_count"] == 0
    assert not (set(memberships["fit"]) & set(memberships["evaluation"]))


def test_static_inspection_passes_t03_and_closes_on_negative_t02_gate():
    candidate = inspect_candidate()
    assert candidate["status"] == "candidate_closed_negative_dependency"
    assert candidate["blocked_dependencies"] == ["T02.gate_negative"]
    assert candidate["dependencies"]["T02"]["status"] == "fail"
    assert candidate["dependencies"]["T02"]["escalate_to_t04"] is False
    assert candidate["dependencies"]["T02"]["best_predicted_variant"] == "predicted_shrink_025"
    assert candidate["dependencies"]["T02"]["best_predicted_delta_wp"] == pytest.approx(
        -0.0013528881220058464
    )
    assert candidate["dependencies"]["T03"]["status"] == "pass"
    assert candidate["external_data_read"] is False
    assert candidate["run_permission"] is False


def test_resource_projection_is_bounded_and_exact():
    projection = resource_projection()
    assert projection == {
        "features": 112,
        "fit_tune_scored_rows": 12_736_640,
        "evaluation_processed_rows": 40_960_000,
        "evaluation_scored_rows": 40_757_248,
        "scratch_feature_spool_bytes": 5_706_014_720,
        "estimated_quantized_bytes": 1_925_779_968,
        "durable_prediction_bytes": 1_310_720_000,
        "variants": ["raw_control", "predicted_q_hard", "predicted_q_soft", "oracle_q"],
        "models": 4,
    }


def test_candidate_freeze_cannot_authorize_a_run(tmp_path: Path):
    freeze_path = tmp_path / "freeze.json"
    authorization_path = tmp_path / "authorization.json"
    freeze_path.write_text(
        json.dumps(build_freeze_candidate(), ensure_ascii=False), encoding="utf-8"
    )
    authorization_path.write_text(
        json.dumps({
            "schema": "research_v2_t04_q_normalized_gpu_authorization_v2",
            "run_permission": True,
        }),
        encoding="utf-8",
    )
    with pytest.raises(PermissionError, match="final T04 freeze"):
        validate_run_authority(freeze_path, authorization_path)


def test_candidate_freeze_binds_gpu_only_and_u512_closed_contracts():
    freeze = build_freeze_candidate()
    assert freeze["resources"]["cpu_threads_cap"] == 2
    assert freeze["resources"]["ram_bytes_cap"] == 20 * 1024**3
    assert freeze["resources"]["gpu_requested"] is True
    assert freeze["resources"]["gpu_index"] == 0
    assert freeze["preparation_preflight"]["does_not_authorize_run"] is True
    assert all(
        stage["cpu_threads"] <= 2 and stage["ram_bytes"] <= 20 * 1024**3
        for stage in freeze["resources"]["stages"].values()
    )
    assert freeze["resources"]["stages"]["fit_tree_pilot"]["gpu_required"] is True
    assert freeze["resources"]["stages"]["evaluate_predicted_q"]["gpu_required"] is True
    assert freeze["recipe"]["catboost"]["task_type"] == "GPU"
    assert freeze["recipe"]["catboost"]["cpu_fallback"] is False
    assert freeze["comparison_binding"]["cpu_research_inference_allowed"] is False
    comparison = freeze["u512_comparison_binding"]
    assert comparison["membership_sha256"] == (
        "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
    )
    assert comparison["candidate_membership_overlap"] == 0
    assert comparison["scoring_owned_by_t04"] is False
    assert comparison["control_binding_complete"] is False


def test_explicit_override_freezes_negative_t02_without_changing_its_result():
    command = (
        "запусти U512 - мне нужна заполненная таблица; "
        "но результат на U512 все равно надо добавить в таблицу"
    )
    freeze = build_override_freeze(command)
    assert freeze["status"] == "frozen"
    assert freeze["blocked_dependencies"] == []
    assert freeze["dependencies"]["T02"]["status"] == "fail"
    assert freeze["dependencies"]["T02"]["escalate_to_t04"] is False
    assert freeze["override"]["does_not_change_T02_result"] is True
    assert freeze["override"]["u512_runs_after_technical_completion_regardless_of_meta_sign"] is True
    assert freeze["artifacts"]["output_root"].endswith("catboost_gpu_v2_20261106")
    assert freeze["u512_comparison_binding"]["control_binding_complete"] is True
    assert freeze["u512_comparison_binding"]["control_id"] == "A16-ENS"


def test_catboost_recipe_forbids_cpu_training_and_cpu_research_inference():
    candidate = inspect_candidate()
    recipe, params = _catboost_recipe(candidate["config"], threads=2)
    assert params["task_type"] == "GPU"
    assert params["devices"] == "0"
    assert params["thread_count"] == 2
    assert params["use_best_model"] is False
    assert recipe["iterations"] == 300
    assert recipe["research_prediction_task_type"] == "GPU"


def test_research_prediction_calls_catboost_gpu_without_cpu_fallback():
    calls = []

    class FakeModel:
        def predict(self, values, **kwargs):
            calls.append(kwargs)
            return np.zeros(len(values), dtype=np.float32)

    models = {
        ("raw_y", target): (FakeModel(), 300, 2)
        for target in range(2)
    }
    observed = _predict_pair(models, "raw_y", np.zeros((3, 112), dtype=np.float32))
    np.testing.assert_array_equal(observed, np.zeros((3, 2), dtype=np.float32))
    assert calls == [
        {"ntree_end": 300, "task_type": "GPU", "thread_count": 2},
        {"ntree_end": 300, "task_type": "GPU", "thread_count": 2},
    ]


def test_frozen_t03_gate_gpu_inference_matches_reference_without_fallback():
    reference = load_q_gate_v2(T03_MODEL)
    features = np.stack((reference.mean, reference.mean + 0.5 * reference.scale))
    expected = reference.probabilities_from_features(features)
    gate = _GPUQGateV2(T03_MODEL)
    observed = gate.probabilities_from_features(features)
    assert gate.metadata["backend"] == "torch_cuda"
    assert gate.metadata["device"] == "cuda:0"
    assert gate.metadata["cpu_fallback"] is False
    np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1e-12)


def test_catboost_saved_model_reload_preserves_112_feature_contract(tmp_path: Path):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    features = np.arange(64 * 112, dtype=np.float32).reshape(64, 112)
    targets = np.sin(np.arange(64, dtype=np.float32))
    model = cb.CatBoostRegressor(
        iterations=2,
        depth=4,
        task_type="GPU",
        devices="0",
        random_seed=17,
        bootstrap_type="No",
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(cb.Pool(features, label=targets, feature_names=list(FEATURE_NAMES)))
    model_path = model_dir / "raw_y_t0.cbm"
    model.save_model(str(model_path), format="cbm")
    fit = {
        "models": [{
            "formulation": "raw_y",
            "target": "t0",
            "best_iteration": 2,
            "model_file": model_path.name,
            "model_sha256": file_hash(model_path),
        }]
    }
    loaded = _load_models({
        "output": tmp_path,
        "authorization": {"resources": {"cpu_threads": 2}},
    }, fit)
    assert len(loaded[("raw_y", 0)][0].feature_names_) == 112


@pytest.mark.parametrize(
    "script_name",
    ("prepare_q_normalized.py", "run_t04_u512.py"),
)
def test_gpu_cli_preloads_torch_before_catboost(script_name: str):
    script = Path(__file__).resolve().parents[1] / "scripts" / script_name
    source = script.read_text(encoding="utf-8")
    torch_import = source.find("import torch")
    catboost_import = source.find("import catboost")
    assert torch_import >= 0, f"{script_name} must preload torch for Windows CUDA DLLs"
    assert catboost_import >= 0, f"{script_name} must preload catboost"
    assert torch_import < catboost_import, (
        f"{script_name} must import torch before catboost: the reverse order "
        "reproduces WinError 1114 while loading torch/lib/c10.dll"
    )


def test_second_resume_uses_distinct_evidence_names():
    assert _resume_attempt_names({"attempt_id": "resume2"}) == (
        "resume2_evaluate_predicted_q",
        "resume2_protocol.json",
        "resume2_authorization.json",
    )
