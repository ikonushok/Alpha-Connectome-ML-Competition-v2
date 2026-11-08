import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from alpha_connectome.research import canonical_hash, file_hash
from alpha_connectome.research_t06 import (
    CANDIDATE_LAYOUT,
    CONTROL_LAYOUT,
    K_NEIGHBORS,
    PREFIX_ROWS,
    RETRIEVAL_DIMENSIONS,
    PrefixRetrievalIndex,
    build_split_document,
    cross_fitted_retrieval_features,
    layout_feature_count,
    layout_feature_names,
    prefix_embedding,
    resource_projection,
    transform_with_retrieval,
    validate_candidate,
    validate_split_document,
)
from alpha_connectome import research_t06_runner as runner


ROOT = Path(__file__).resolve().parents[1]


def _synthetic(sequences=16, rows=128, seed=606):
    rng = np.random.default_rng(seed)
    raw = rng.normal(0, 0.3, size=(sequences, rows, 112)).astype(np.float32)
    q_labels = np.arange(sequences, dtype=np.int64) % 4
    for number, label in enumerate(q_labels):
        raw[number, :PREFIX_ROWS] += np.float32(label * 0.4 + number * 0.01)
    steps = np.arange(rows, dtype=np.float32)
    targets = np.empty((sequences, rows, 2), dtype=np.float32)
    for number in range(sequences):
        targets[number, :, 0] = 0.01 * number + 0.001 * steps
        targets[number, :, 1] = -0.02 * number + 0.002 * steps
    seq_ix = [10_000 + number * 17 for number in range(sequences)]
    folds = [seq_ix[start : start + 4] for start in range(0, sequences, 4)]
    return seq_ix, raw, targets, q_labels, folds


def _index_and_query():
    seq_ix, raw, targets, labels, _folds = _synthetic()
    index = PrefixRetrievalIndex.fit(
        seq_ix[:12],
        np.stack([prefix_embedding(values) for values in raw[:12]]),
        labels[:12],
        targets[:12],
        k=K_NEIGHBORS,
    )
    return index, raw[15], targets


def test_layout_is_exact_x1_plus_one_unique_retrieval_block():
    assert layout_feature_count(CONTROL_LAYOUT) == 448
    assert layout_feature_count(CANDIDATE_LAYOUT) == 463
    control = layout_feature_names(CONTROL_LAYOUT)
    candidate = layout_feature_names(CANDIDATE_LAYOUT)
    assert candidate[: len(control)] == control
    assert len(candidate) == len(set(candidate))
    assert len(candidate) - len(control) == RETRIEVAL_DIMENSIONS == 15


def test_prefix_embedding_and_retrieval_ignore_all_query_future_rows():
    index, query, _targets = _index_and_query()
    changed = query.copy()
    changed[PREFIX_ROWS:] = np.random.default_rng(77).normal(
        size=changed[PREFIX_ROWS:].shape
    ).astype(np.float32)
    np.testing.assert_array_equal(prefix_embedding(query), prefix_embedding(changed))
    original = index.transform_sequence(query, query_seq_ix=999_001)
    perturbed = index.transform_sequence(changed, query_seq_ix=999_001)
    np.testing.assert_array_equal(original, perturbed)


def test_retrieval_warmup_is_zero_and_first_scored_row_uses_current_template_step():
    index, query, targets = _index_and_query()
    output = index.transform_sequence(query, query_seq_ix=999_002)
    np.testing.assert_array_equal(
        output[:PREFIX_ROWS], np.zeros((PREFIX_ROWS, RETRIEVAL_DIMENSIONS), np.float32)
    )
    neighbors, _distances, weights = index._neighbors(
        prefix_embedding(query), query_seq_ix=999_002
    )
    expected_mean = np.tensordot(
        weights, targets[neighbors, PREFIX_ROWS], axes=(0, 0)
    ).astype(np.float32)
    np.testing.assert_allclose(output[PREFIX_ROWS, -4:-2], expected_mean, rtol=2e-6)
    assert output[PREFIX_ROWS, 3:7].sum() == pytest.approx(1.0, abs=2e-6)
    assert np.all(output[PREFIX_ROWS, :11] >= 0)


def test_candidate_is_causal_at_arbitrary_future_cut_and_resets_per_sequence():
    index, query, _targets = _index_and_query()
    changed = query.copy()
    cut = 113
    changed[cut:] = np.random.default_rng(88).normal(size=changed[cut:].shape).astype(
        np.float32
    )
    baseline = transform_with_retrieval(query, index, query_seq_ix=999_003)
    repeated = transform_with_retrieval(query, index, query_seq_ix=999_003)
    perturbed = transform_with_retrieval(changed, index, query_seq_ix=999_003)
    np.testing.assert_array_equal(baseline, repeated)
    np.testing.assert_array_equal(baseline[:cut], perturbed[:cut])
    np.testing.assert_array_equal(baseline[:, -RETRIEVAL_DIMENSIONS:], perturbed[:, -RETRIEVAL_DIMENSIONS:])


def test_query_sequence_must_not_be_present_in_its_index():
    seq_ix, raw, targets, labels, _folds = _synthetic()
    index = PrefixRetrievalIndex.fit(
        seq_ix[:12],
        np.stack([prefix_embedding(values) for values in raw[:12]]),
        labels[:12],
        targets[:12],
    )
    with pytest.raises(ValueError, match="present in its retrieval index"):
        index.transform_sequence(raw[0], query_seq_ix=seq_ix[0])


def test_cross_fit_excludes_held_targets_from_their_own_features():
    seq_ix, raw, targets, labels, folds = _synthetic()
    baseline = cross_fitted_retrieval_features(
        seq_ix, raw, targets, labels, folds, k=12
    )
    changed_targets = targets.copy()
    held_positions = [seq_ix.index(value) for value in folds[0]]
    changed_targets[held_positions, PREFIX_ROWS:] += np.float32(10.0)
    changed = cross_fitted_retrieval_features(
        seq_ix, raw, changed_targets, labels, folds, k=12
    )
    np.testing.assert_array_equal(baseline[held_positions], changed[held_positions])
    other_positions = [position for position in range(len(seq_ix)) if position not in held_positions]
    assert np.any(baseline[other_positions, PREFIX_ROWS:, -4:] != changed[other_positions, PREFIX_ROWS:, -4:])


def test_cross_fit_rejects_nonpartition_and_each_fold_train_needs_all_q_classes():
    seq_ix, raw, targets, labels, folds = _synthetic()
    with pytest.raises(ValueError, match="partition"):
        cross_fitted_retrieval_features(seq_ix, raw, targets, labels, folds[:-1])

    bad_labels = labels.copy()
    bad_labels[bad_labels == 3] = 2
    with pytest.raises(ValueError, match="every q class"):
        cross_fitted_retrieval_features(seq_ix, raw, targets, bad_labels, folds)


def test_equal_distance_ties_keep_frozen_membership_order_not_numeric_seq_ix():
    seq_ix, raw, targets, labels, _folds = _synthetic()
    embeddings = np.zeros((12, 224), dtype=np.float32)
    identifiers = list(reversed(seq_ix[:12]))
    index = PrefixRetrievalIndex.fit(
        identifiers, embeddings, labels[:12], targets[:12], k=8
    )
    query = np.zeros(224, dtype=np.float32)
    neighbors, distances, _weights = index._neighbors(query, query_seq_ix=999_004)
    assert list(index.seq_ix[neighbors]) == identifiers[:8]
    np.testing.assert_array_equal(distances, np.zeros(8))


def test_exact_repository_split_is_four_fold_u512_clean_and_reproducible():
    expected = build_split_document(ROOT)
    actual = json.loads(
        (ROOT / "configs/research_v2_t06_prefix_retrieval_v1.split.json").read_text(
            encoding="utf-8"
        )
    )
    assert actual == expected
    summary = validate_split_document(actual, ROOT)
    assert summary["counts"] == {"fit": 512, "tune": 128, "compare": 256}
    assert summary["fold_counts"] == [128, 128, 128, 128]
    assert summary["u512_overlap"] == {"fit": 0, "tune": 0, "compare": 0}
    assert summary["fold_q_distribution"] == [
        [17, 13, 46, 52],
        [17, 12, 47, 52],
        [17, 12, 47, 52],
        [16, 13, 46, 53],
    ]


def test_resource_projection_fits_cpu_ram_cap_and_declares_no_gpu():
    candidate = resource_projection(CANDIDATE_LAYOUT)
    assert candidate["features"] == 463
    assert candidate["scratch_spool_bytes"] == 23_588_257_280
    assert candidate["target_template_cache_bytes"] == 81_920_000
    assert candidate["estimated_peak_ram_upper_bytes"] < 12 * 1024**3
    assert candidate["gpu_or_vram"] == 0


def test_static_candidate_binds_a16_but_preserves_t00_lineage_hold():
    result = validate_candidate(ROOT)
    assert result["status"] == "candidate_valid_hold_t00_and_run_permission"
    assert result["split"]["u512_overlap"] == {"fit": 0, "tune": 0, "compare": 0}
    assert result["control"]["id"] == "A16-ENS"
    assert result["control"]["wp_mean_exact"] == pytest.approx(0.429949358224216)
    assert result["a18_observed"]["wp_mean_exact"] > result["control"]["wp_mean_exact"]
    assert result["a18_observed"]["is_current_control"] is False
    assert result["external_data_read"] is False
    assert result["fit_started"] is False
    assert result["u512_opened"] is False
    assert any("T00" in blocker for blocker in result["blockers"])


def test_read_only_cli_does_not_need_freeze_or_authorization(capsys):
    runner.main(["--root", str(ROOT), "validate-candidate"])
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "candidate_valid_hold_t00_and_run_permission"
    assert result["external_data_read"] is False
    assert result["fit_started"] is False


@pytest.mark.skipif(os.name != "nt", reason="Windows MSVC runtime import-order regression")
def test_runner_does_not_load_pyarrow_before_lightgbm_in_fresh_process():
    code = r'''
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from alpha_connectome import research_t06_runner  # noqa: F401
assert "pyarrow" not in sys.modules, "T06 runner loaded PyArrow before stage authorization"
import lightgbm as lgb
from alpha_connectome.research_lgb import _native_runtime_binding
binding = _native_runtime_binding(lgb)
assert Path(binding["msvcp140_path"]).name.lower() == "msvcp140.dll"
print("T06 runner preserved the LightGBM-first runtime boundary")
'''
    completed = subprocess.run(
        [sys.executable, "-B", "-c", code, str(ROOT / "src")],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _synthetic_u512_authority(tmp_path: Path, *, gate_passed: bool) -> dict:
    output = tmp_path / "artifacts/runs/research_v2/T06/attempt"
    output.mkdir(parents=True)
    config_path = tmp_path / "recipe.toml"
    membership_path = tmp_path / "u512.json"
    split_path = tmp_path / "split.json"
    source_path = tmp_path / "source.json"
    ordered = list(range(10_000, 10_512))
    membership_path.write_text(
        json.dumps({"ordered_seq_ix": ordered}), encoding="utf-8"
    )
    config_path.write_text(
        "\n".join(
            [
                "[comparison]",
                'membership_config = "u512.json"',
                f'membership_sha256 = "{canonical_hash(ordered)}"',
                f'membership_config_sha256 = "{file_hash(membership_path)}"',
            ]
        ),
        encoding="utf-8",
    )
    source_path.write_text(
        json.dumps(
            {
                "memberships": {
                    "fit": list(range(512)),
                    "tune": list(range(512, 640)),
                    "compare": list(range(640, 896)),
                }
            }
        ),
        encoding="utf-8",
    )
    split_path.write_text(
        json.dumps({"source_manifest": source_path.name}), encoding="utf-8"
    )
    (output / "models/retrieval").mkdir(parents=True)
    for name in ("fit_seal.json", "models/retrieval/model.json"):
        (output / name).write_text("{}", encoding="utf-8")
    (output / "models/retrieval/index_arrays.npz").write_bytes(b"index")
    (output / "models/retrieval/target_templates.npy").write_bytes(b"targets")
    summary = {
        "status": "compare_complete_u512_closed",
        "freeze_sha256": "1" * 64,
        "u512_opened": False,
        "gate": {"passed_for_t07_proposal": gate_passed},
    }
    (output / "compare256_summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    for layout in (CONTROL_LAYOUT, CANDIDATE_LAYOUT):
        directory = output / "models" / layout
        directory.mkdir(parents=True)
        targets = []
        for target in range(2):
            model_file = f"t{target}.txt"
            (directory / model_file).write_text(f"{layout}-{target}", encoding="utf-8")
            targets.append({"model_file": model_file})
        (directory / "model.json").write_text(
            json.dumps({"targets": targets}), encoding="utf-8"
        )
    return {
        "root": tmp_path,
        "output_root": output,
        "config_path": config_path,
        "split_path": split_path,
        "freeze_sha256": "1" * 64,
        "authorization_sha256": "2" * 64,
        "authorization": {"user_command": "да и проверка на U512"},
        "freeze": {
            "comparison_binding": {
                "control_artifact_sha256": "3" * 64,
                "a18_observed_artifact_sha256": "4" * 64,
            }
        },
        "ram_bytes_cap": 12 * 1024**3,
    }


def test_u512_transaction_freezes_both_layouts_only_after_positive_gate(
    tmp_path, monkeypatch
):
    authority = _synthetic_u512_authority(tmp_path, gate_passed=True)
    monkeypatch.setattr(runner, "_admit_stage", lambda *args, **kwargs: {"admitted": True})
    receipt = runner.freeze_u512_transaction(authority)
    assert receipt["raw_data_read"] is False
    assert receipt["u512_opened"] is False
    ordered, freeze = runner._validate_u512_transaction(authority)
    assert len(ordered) == 512
    assert freeze["selection"]["layouts"] == [CONTROL_LAYOUT, CANDIDATE_LAYOUT]
    assert freeze["selection"]["no_post_u512_selection"] is True
    assert freeze["common_table_claim_allowed"] is False


def test_u512_transaction_fails_closed_when_compare_gate_is_negative(
    tmp_path, monkeypatch
):
    authority = _synthetic_u512_authority(tmp_path, gate_passed=False)
    monkeypatch.setattr(runner, "_admit_stage", lambda *args, **kwargs: {"admitted": True})
    with pytest.raises(PermissionError, match="positive Compare256 gate"):
        runner.freeze_u512_transaction(authority)
    assert not (authority["output_root"] / "u512").exists()
