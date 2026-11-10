"""CUDA-only evaluation of frozen LightGBM and CatBoost regression trees.

The training libraries do not expose GPU prediction for already fitted models.
This module converts their immutable model descriptions to tensors and performs
all split decisions, leaf lookup, accumulation, scale and bias operations on a
CUDA device.  Loading or converting a model is orchestration, not inference.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
from typing import Any, Mapping


def _torch():
    import torch
    return torch


def _cuda_device(device: str | Any = "cuda"):
    torch = _torch()
    result = torch.device(device)
    if result.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("research tree inference requires an available CUDA device")
    return result


@dataclass(frozen=True)
class CudaRuntimeBinding:
    backend: str
    device_type: str
    device_name: str
    torch_version: str
    cuda_version: str
    input_dtype: str
    accumulator_dtype: str


def runtime_binding(*, backend: str, input_dtype: str, device: str | Any = "cuda") -> CudaRuntimeBinding:
    torch = _torch()
    selected = _cuda_device(device)
    return CudaRuntimeBinding(
        backend=backend,
        device_type="cuda",
        device_name=torch.cuda.get_device_name(selected),
        torch_version=torch.__version__,
        cuda_version=str(torch.version.cuda),
        input_dtype=input_dtype,
        accumulator_dtype="float64",
    )


def _flatten_lgb_tree(root: Mapping) -> tuple[list[int], list[float], list[int], list[int], list[float], int]:
    nodes: list[Mapping] = []
    depths: list[int] = []

    def visit(node: Mapping, depth: int) -> int:
        index = len(nodes)
        nodes.append(node)
        depths.append(depth)
        if "leaf_value" not in node:
            visit(node["left_child"], depth + 1)
            visit(node["right_child"], depth + 1)
        return index

    visit(root, 0)
    identity = {id(node): index for index, node in enumerate(nodes)}
    feature, threshold, left, right, leaf = [], [], [], [], []
    for index, node in enumerate(nodes):
        if "leaf_value" in node:
            feature.append(0); threshold.append(0.0)
            left.append(index); right.append(index); leaf.append(float(node["leaf_value"]))
            continue
        if node.get("decision_type") != "<=" or node.get("missing_type") not in ("None", None):
            raise ValueError("only finite numerical LightGBM splits are supported")
        feature.append(int(node["split_feature"])); threshold.append(float(node["threshold"]))
        left.append(identity[id(node["left_child"])]); right.append(identity[id(node["right_child"])])
        leaf.append(0.0)
    return feature, threshold, left, right, leaf, max(depths)


class CudaLightGBMRegressor:
    """Tensorized numerical LightGBM regression ensemble."""

    def __init__(self, model: Any, *, device: str | Any = "cuda"):
        torch = _torch()
        self.device = _cuda_device(device)
        description = model.dump_model()
        if (description.get("num_class") != 1 or description.get("num_tree_per_iteration") != 1
                or description.get("objective", "").split()[0] not in ("regression", "regression_l2")
                or description.get("average_output") is not False):
            raise ValueError("unsupported LightGBM model contract")
        trees = [_flatten_lgb_tree(value["tree_structure"]) for value in description["tree_info"]]
        width = max(len(value[0]) for value in trees)
        count = len(trees)
        feature = torch.zeros((count, width), dtype=torch.int64, device=self.device)
        threshold = torch.zeros((count, width), dtype=torch.float64, device=self.device)
        left = torch.zeros((count, width), dtype=torch.int64, device=self.device)
        right = torch.zeros((count, width), dtype=torch.int64, device=self.device)
        leaf = torch.zeros((count, width), dtype=torch.float64, device=self.device)
        for tree, values in enumerate(trees):
            size = len(values[0])
            feature[tree, :size] = torch.tensor(values[0], dtype=torch.int64, device=self.device)
            threshold[tree, :size] = torch.tensor(values[1], dtype=torch.float64, device=self.device)
            left[tree, :size] = torch.tensor(values[2], dtype=torch.int64, device=self.device)
            right[tree, :size] = torch.tensor(values[3], dtype=torch.int64, device=self.device)
            leaf[tree, :size] = torch.tensor(values[4], dtype=torch.float64, device=self.device)
        self.feature, self.threshold = feature, threshold
        self.left, self.right, self.leaf = left, right, leaf
        self.max_depth = max(value[5] for value in trees)
        self.feature_count = int(description["max_feature_idx"]) + 1
        self.binding = runtime_binding(backend="torch_cuda_lightgbm_tree", input_dtype="float64", device=self.device)

    @classmethod
    def from_file(cls, path: Path | str, *, device: str | Any = "cuda"):
        import lightgbm as lgb
        return cls(lgb.Booster(model_file=str(path)), device=device)

    def predict_tensor(self, values):
        torch = _torch()
        x = torch.as_tensor(values, dtype=torch.float64, device=self.device)
        if x.ndim != 2 or x.shape[1] != self.feature_count or not torch.isfinite(x).all():
            raise ValueError("finite LightGBM rows with the frozen feature count are required")
        trees, rows = self.feature.shape[0], x.shape[0]
        state = torch.zeros((trees, rows), dtype=torch.int64, device=self.device)
        for _ in range(self.max_depth):
            feature = self.feature.gather(1, state)
            threshold = self.threshold.gather(1, state)
            observed = x.gather(1, feature.T).T
            state = torch.where(
                observed <= threshold,
                self.left.gather(1, state),
                self.right.gather(1, state),
            )
        return self.leaf.gather(1, state).sum(dim=0)


class CudaCatBoostRegressor:
    """Tensorized CatBoost oblivious-tree regression ensemble."""

    def __init__(self, description: Mapping, *, device: str | Any = "cuda"):
        torch = _torch()
        self.device = _cuda_device(device)
        trees = description.get("oblivious_trees", ())
        if not trees:
            raise ValueError("CatBoost model has no oblivious trees")
        depths = [len(tree["splits"]) for tree in trees]
        max_depth, count = max(depths), len(trees)
        features = torch.zeros((count, max_depth), dtype=torch.int64, device=self.device)
        borders = torch.zeros((count, max_depth), dtype=torch.float32, device=self.device)
        active = torch.zeros((count, max_depth), dtype=torch.bool, device=self.device)
        max_leaves = 1 << max_depth
        leaves = torch.zeros((count, max_leaves), dtype=torch.float64, device=self.device)
        for tree_index, tree in enumerate(trees):
            depth = depths[tree_index]
            for split_index, split in enumerate(tree["splits"]):
                if split.get("split_type") != "FloatFeature":
                    raise ValueError("only CatBoost FloatFeature splits are supported")
                features[tree_index, split_index] = int(split["float_feature_index"])
                borders[tree_index, split_index] = float(split["border"])
                active[tree_index, split_index] = True
            expected = 1 << depth
            if len(tree["leaf_values"]) != expected:
                raise ValueError("multi-output or malformed CatBoost tree is unsupported")
            leaves[tree_index, :expected] = torch.tensor(
                tree["leaf_values"], dtype=torch.float64, device=self.device,
            )
        scale_and_bias = description.get("scale_and_bias")
        if (not isinstance(scale_and_bias, list) or len(scale_and_bias) != 2
                or not isinstance(scale_and_bias[1], list) or len(scale_and_bias[1]) != 1):
            raise ValueError("unsupported CatBoost scale_and_bias")
        float_features = description.get("features_info", {}).get("float_features", ())
        self.feature_count = 1 + max(int(value["flat_feature_index"]) for value in float_features)
        self.features, self.borders, self.active, self.leaves = features, borders, active, leaves
        self.max_depth = max_depth
        self.scale = float(scale_and_bias[0]); self.bias = float(scale_and_bias[1][0])
        self.binding = runtime_binding(backend="torch_cuda_catboost_oblivious_tree", input_dtype="float32", device=self.device)

    @classmethod
    def from_file(cls, path: Path | str, *, device: str | Any = "cuda"):
        import catboost as cb
        model = cb.CatBoostRegressor()
        model.load_model(str(path))
        temporary = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        temporary.close()
        json_path = Path(temporary.name)
        try:
            model.save_model(str(json_path), format="json")
            description = json.loads(json_path.read_text(encoding="utf-8"))
        finally:
            json_path.unlink(missing_ok=True)
        return cls(description, device=device)

    def predict_tensor(self, values):
        torch = _torch()
        x = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        if x.ndim != 2 or x.shape[1] != self.feature_count or not torch.isfinite(x).all():
            raise ValueError("finite CatBoost rows with the frozen feature count are required")
        trees, rows = self.features.shape[0], x.shape[0]
        leaf_index = torch.zeros((trees, rows), dtype=torch.int64, device=self.device)
        for depth in range(self.max_depth):
            feature = self.features[:, depth]
            observed = x.gather(1, feature.expand(rows, trees)).T
            decision = (observed > self.borders[:, depth, None]) & self.active[:, depth, None]
            leaf_index += decision.to(torch.int64) << depth
        raw = self.leaves.gather(1, leaf_index).sum(dim=0)
        return raw.mul(self.scale).add(self.bias)


class CudaRegressorPair:
    """Two aligned single-output CUDA regressors with a float32 result."""

    def __init__(self, left, right):
        if left.feature_count != right.feature_count or left.device != right.device:
            raise ValueError("paired CUDA regressors must share features and device")
        self.models = (left, right)
        self.feature_count = left.feature_count
        self.device = left.device

    def predict_tensor(self, values):
        torch = _torch()
        result = torch.stack([model.predict_tensor(values) for model in self.models], dim=1)
        if not torch.isfinite(result).all():
            raise FloatingPointError("nonfinite CUDA tree prediction")
        return result.to(torch.float32)
