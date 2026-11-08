"""Focused reproduction for the r4 LightGBM-to-nvForest parity failure."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from alpha_connectome.metric import GlobalWeightedPearson
from alpha_connectome.research_t05_runner import T05SequenceStore
from alpha_connectome.research_t06 import CONTROL_LAYOUT, transform_t05_sequence
from alpha_connectome.research_t06_gpu_backend import GPUForestServer
from alpha_connectome.research_t06_runner import validate_run_authority


ROOT = Path(__file__).resolve().parents[1]
FREEZE = Path(
    "configs/exact_u512_transaction_coordinator_20261106/t06.r4.gpu.freeze.json"
)
AUTHORIZATION = Path(
    "configs/exact_u512_transaction_coordinator_20261106/t06.r4.gpu.authorization.json"
)
MODEL_DIR = ROOT / (
    "artifacts/runs/research_v2/T06/"
    "t06_prefix_retrieval_lgb_gpu_v1_r4_20261106/models/X1"
)


def test_r4_x1_nvforest_matches_lightgbm_on_exact_compare_sequence(tmp_path):
    # Import LightGBM before the first PyArrow path on Windows. CPU prediction is
    # used only as a parity-test oracle, never for research selection or scoring.
    import lightgbm as lgb

    authority = validate_run_authority(ROOT, FREEZE, AUTHORIZATION, "evaluate")
    store = T05SequenceStore(authority)
    seq_ix = store.ids("compare")[0]
    raw, _targets, _mask = store._raw_sequence(seq_ix)
    features = transform_t05_sequence(raw, CONTROL_LAYOUT)

    manifest = json.loads((MODEL_DIR / "model.json").read_text(encoding="utf-8"))
    reference = np.column_stack(
        [
            lgb.Booster(model_file=str(MODEL_DIR / entry["model_file"])).predict(
                features,
                num_iteration=int(entry["best_iteration"]),
                num_threads=2,
            )
            for entry in manifest["targets"]
        ]
    ).astype(np.float32)
    with GPUForestServer(ROOT, MODEL_DIR, tmp_path, features.shape[1]) as server:
        actual = server.predict(features)

    np.testing.assert_allclose(actual, reference, rtol=2e-6, atol=2e-6)


def test_saved_r4_x1_reproduces_recorded_tune_wp():
    import lightgbm as lgb

    authority = validate_run_authority(ROOT, FREEZE, AUTHORIZATION, "evaluate")
    store = T05SequenceStore(authority)
    manifest = json.loads((MODEL_DIR / "model.json").read_text(encoding="utf-8"))
    boosters = [
        lgb.Booster(model_file=str(MODEL_DIR / entry["model_file"]))
        for entry in manifest["targets"]
    ]
    scorer = GlobalWeightedPearson()
    for seq_ix in store.ids("tune"):
        raw, targets, mask = store._raw_sequence(seq_ix)
        features = transform_t05_sequence(raw, CONTROL_LAYOUT)[mask]
        predictions = np.column_stack(
            [
                booster.predict(
                    features,
                    num_iteration=int(entry["best_iteration"]),
                    num_threads=2,
                )
                for booster, entry in zip(boosters, manifest["targets"])
            ]
        ).astype(np.float32)
        scorer.update(targets[mask], predictions, np.ones(mask.sum(), dtype=bool))

    result = scorer.result()
    recorded = [entry["best_tune_wp"] for entry in manifest["targets"]]
    np.testing.assert_allclose(
        [result["wp_t0"], result["wp_t1"]], recorded, rtol=0.0, atol=2e-7
    )
