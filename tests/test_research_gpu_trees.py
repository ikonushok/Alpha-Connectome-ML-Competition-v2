from __future__ import annotations

import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-only research backend")


from alpha_connectome.research_gpu_trees import (  # noqa: E402
    CudaCatBoostRegressor, CudaLightGBMRegressor,
)


class _FakeLightGBM:
    def dump_model(self):
        def split(feature, threshold, left, right):
            return {
                "split_feature": feature, "threshold": threshold,
                "decision_type": "<=", "missing_type": "None",
                "left_child": {"leaf_value": left},
                "right_child": {"leaf_value": right},
            }

        return {
            "num_class": 1, "num_tree_per_iteration": 1,
            "objective": "regression", "average_output": False,
            "max_feature_idx": 1,
            "tree_info": [
                {"tree_structure": split(0, 0.0, 1.0, 2.0)},
                {"tree_structure": split(1, 1.0, 10.0, 20.0)},
            ],
        }


def test_lightgbm_split_and_accumulation_are_cuda_only():
    model = CudaLightGBMRegressor(_FakeLightGBM())
    values = np.asarray([[-1.0, 0.0], [1.0, 2.0]], dtype=np.float32)
    prediction = model.predict_tensor(values)
    assert prediction.device.type == "cuda"
    np.testing.assert_array_equal(prediction.cpu().numpy(), [11.0, 22.0])
    assert model.binding.backend == "torch_cuda_lightgbm_tree"


def test_catboost_oblivious_leaf_index_scale_and_bias_are_cuda_only():
    description = {
        "features_info": {"float_features": [
            {"flat_feature_index": 0}, {"flat_feature_index": 1},
        ]},
        "scale_and_bias": [2.0, [0.5]],
        "oblivious_trees": [
            {
                "splits": [
                    {"split_type": "FloatFeature", "float_feature_index": 0, "border": 0.0},
                    {"split_type": "FloatFeature", "float_feature_index": 1, "border": 1.0},
                ],
                "leaf_values": [1.0, 2.0, 3.0, 4.0],
            },
            {
                "splits": [
                    {"split_type": "FloatFeature", "float_feature_index": 0, "border": -1.0},
                ],
                "leaf_values": [10.0, 20.0],
            },
        ],
    }
    model = CudaCatBoostRegressor(description)
    values = np.asarray([[-2.0, 0.0], [1.0, 2.0]], dtype=np.float32)
    prediction = model.predict_tensor(values)
    assert prediction.device.type == "cuda"
    np.testing.assert_array_equal(prediction.cpu().numpy(), [22.5, 48.5])
    assert model.binding.backend == "torch_cuda_catboost_oblivious_tree"


def test_cpu_device_is_rejected_without_fallback():
    with pytest.raises(RuntimeError, match="requires an available CUDA"):
        CudaLightGBMRegressor(_FakeLightGBM(), device="cpu")
