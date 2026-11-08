"""Synthetic proof that the pinned T06 runtime trains and predicts on the GPU."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cupy as cp
import lightgbm as lgb
import numpy as np
import nvforest


def main() -> None:
    rng = np.random.default_rng(17)
    features = rng.normal(size=(4096, 32)).astype(np.float32)
    targets = (
        0.7 * features[:, 0]
        - 0.2 * features[:, 3]
        + 0.1 * features[:, 7] * features[:, 8]
    ).astype(np.float32)
    dataset = lgb.Dataset(features, label=targets, free_raw_data=True)
    params = {
        "objective": "regression",
        "metric": "l2",
        "device_type": "cuda",
        "gpu_device_id": 0,
        "num_threads": 2,
        "max_bin": 63,
        "min_data_in_leaf": 16,
        "learning_rate": 0.1,
        "num_leaves": 31,
        "seed": 17,
        "data_random_seed": 17,
        "feature_fraction_seed": 17,
        "bagging_seed": 17,
        "verbosity": 1,
    }
    booster = lgb.train(params, dataset, num_boost_round=12)
    if booster.params.get("device_type") != "cuda":
        raise RuntimeError("LightGBM did not retain device_type=cuda")

    with tempfile.TemporaryDirectory(prefix="t06-gpu-smoke-") as directory:
        model_path = Path(directory) / "smoke.txt"
        booster.save_model(model_path)
        forest = nvforest.load_model(
            model_path,
            model_type="lightgbm",
            device="gpu",
            device_id=0,
            precision="double",
        )
        gpu_features = cp.asarray(features)
        predictions = forest.predict(gpu_features)
        cp.cuda.Stream.null.synchronize()
        if not type(forest).__name__.startswith("GPUForestInference"):
            raise RuntimeError(f"nvForest selected a non-GPU model: {type(forest).__name__}")
        if not isinstance(predictions, cp.ndarray):
            raise RuntimeError(f"nvForest returned non-GPU output: {type(predictions).__name__}")
        if predictions.size != len(features) or not bool(cp.isfinite(predictions).all()):
            raise RuntimeError(
                f"nvForest produced invalid predictions: shape={predictions.shape}"
            )

    print(
        json.dumps(
            {
                "status": "PASS",
                "lightgbm": lgb.__version__,
                "lightgbm_device_type": booster.params["device_type"],
                "nvforest": nvforest.__version__,
                "nvforest_class": type(forest).__name__,
                "nvforest_device_id": forest.device_id,
                "prediction_module": type(predictions).__module__,
                "prediction_shape": list(predictions.shape),
                "rows": len(features),
                "features": features.shape[1],
                "trees": booster.num_trees(),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
