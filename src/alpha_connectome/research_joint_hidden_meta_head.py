"""Guarded Meta2048 OOF runner for the frozen FAST/E10 hidden-state ridge head.

Importing this module performs no data access and starts no model work.  Real
Meta feature generation and fitting require a separately hashed authorization.
"""
from __future__ import annotations

from copy import copy
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from .data import SEQUENCE_LENGTH, WARMUP_STEPS
from .research import MOMENT_NAMES, bootstrap_scores, canonical_hash as project_hash, file_hash, write_json


ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / "configs/experiment_joint_hidden_meta_head_v1.r4.freeze.json"
EVIDENCE = ROOT / "artifacts/runs/research_v2/joint_hidden_meta_head_20261109"
FEATURES = 195
MOMENT_DIM = FEATURES + 1
PACKED = MOMENT_DIM * (MOMENT_DIM + 1) // 2
RIDGE_LAMBDA = 0.001
AUTH_PERMISSIONS = {
    "external_train_data_read": True,
    "meta_feature_generation": True,
    "model_fit": True,
    "final_fit_after_gate": True,
    "u512_read_or_score": False,
    "screen_confirm_submission": False,
    "docs_or_git_publication": False,
}


def _read(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _payload_hash(value) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def verify_recipe() -> dict:
    """Verify the no-run r4 freeze and every statically bound source."""
    recipe = _read(FREEZE)
    payload = dict(recipe)
    expected = payload.pop("payload_sha256", None)
    if (recipe.get("schema") != "joint_hidden_meta_head_recipe_v1"
            or recipe.get("status") != "recipe_r4_frozen_run_closed"
            or _payload_hash(payload) != expected
            or recipe.get("permissions", {}).get("model_fit") is not False
            or recipe.get("permissions", {}).get("u512_read_or_score") is not False):
        raise ValueError("joint hidden-head r4 recipe changed")
    for name, binding in recipe["source_bindings"].items():
        path = ROOT / name
        if path.stat().st_size != binding["bytes"] or file_hash(path) != binding["sha256"]:
            raise ValueError(f"frozen source changed: {name}")
    if (len(recipe["split"]["ordered_seq_ix"]) != 2048
            or recipe["split"]["fold_counts"] != [512] * 4
            or recipe["feature_contract"]["predictors_per_target"] != FEATURES
            or recipe["model"]["ridge_lambda"] != RIDGE_LAMBDA
            or recipe["upstream_oof_contract"]["membership_validation"]["status"] != "PASS"):
        raise ValueError("scientific recipe dimensions changed")
    return recipe


def verify_authorization(path: Path | str | None) -> tuple[dict, dict]:
    """Require a future user-owned execution authorization before data access."""
    if path is None:
        raise PermissionError("separate Meta feature-generation and fit authorization required")
    if not Path(path).is_file():
        raise PermissionError("authorization file is required and must already exist")
    recipe = verify_recipe()
    authorization = _read(path)
    if (authorization.get("schema") != "joint_hidden_meta_head_execution_authorization_v1"
            or authorization.get("recipe_sha256") != file_hash(FREEZE)
            or authorization.get("permissions") != AUTH_PERMISSIONS
            or authorization.get("attempt") != 1
            or not isinstance(authorization.get("user_command"), str)
            or not authorization["user_command"].strip()):
        raise PermissionError("authorization does not bind exact r4 recipe and Meta-only scope")
    return recipe, authorization


def crop_lightgbm_pair(pair, count: int):
    """Return a prefix-only CUDA pair without mutating the frozen source pair."""
    from .research_gpu_trees import CudaRegressorPair
    cropped = []
    for model in pair.models:
        trees = int(model.feature.shape[0])
        if not 0 < count <= trees:
            raise ValueError("invalid LightGBM prefix")
        clone = copy(model)
        for name in ("feature", "threshold", "left", "right", "leaf"):
            setattr(clone, name, getattr(model, name)[:count])
        cropped.append(clone)
    return CudaRegressorPair(*cropped)


def _finite_float32(value, shape=None) -> np.ndarray:
    result = np.asarray(value)
    if result.dtype != np.float32 or (shape is not None and result.shape != shape) or not np.isfinite(result).all():
        raise ValueError("finite float32 array with frozen shape required")
    return result


def build_head_features(fast, e10, upper, lower, *, warmup: int = WARMUP_STEPS):
    """Build the exact two target-wise 195-column predictor matrices."""
    fast = _finite_float32(fast)
    if fast.ndim != 2 or fast.shape[1] != 2:
        raise ValueError("FAST must be float32 [rows,2]")
    rows = len(fast)
    e10 = _finite_float32(e10, (rows, 2))
    upper = _finite_float32(upper, (rows, 64)).copy()
    lower = _finite_float32(lower, (rows, 64)).copy()
    if not 0 <= warmup <= rows:
        raise ValueError("invalid warmup")
    upper[:warmup] = 0
    lower[:warmup] = 0
    square = np.square(upper, dtype=np.float32)
    common = np.column_stack((e10, upper, lower, square)).astype(np.float32, copy=False)
    result = tuple(np.column_stack((fast[:, target], common)).astype(np.float32, copy=False)
                   for target in (0, 1))
    if any(value.shape != (rows, FEATURES) for value in result):
        raise AssertionError("hidden-head feature order changed")
    return result


def pack_symmetric(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, np.float64)
    if matrix.shape != (MOMENT_DIM, MOMENT_DIM):
        raise ValueError("invalid moment matrix")
    return matrix[np.triu_indices(MOMENT_DIM)]


def unpack_symmetric(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, np.float64)
    if values.shape != (PACKED,):
        raise ValueError("invalid packed moments")
    indices = np.triu_indices(MOMENT_DIM)
    result = np.zeros((MOMENT_DIM, MOMENT_DIM), np.float64)
    result[indices] = values
    result[(indices[1], indices[0])] = values
    return result


def sequence_feature_moments(targets, features, mask) -> dict:
    """Accumulate target+feature weighted centered moments for one sequence."""
    y = np.asarray(targets)
    mask = np.asarray(mask)
    if (y.ndim != 2 or y.shape[1] != 2 or y.dtype != np.float32
            or mask.shape != (len(y),) or mask.dtype != np.bool_
            or len(features) != 2):
        raise ValueError("invalid target/mask/head feature inputs")
    weight = np.empty(2, np.float64)
    mean = np.empty((2, MOMENT_DIM), np.float64)
    packed = np.empty((2, PACKED), np.float64)
    for target in (0, 1):
        x = _finite_float32(features[target], (len(y), FEATURES))[mask].astype(np.float64)
        observed = np.clip(y[mask, target], -2, 2).astype(np.float64)
        if not np.isfinite(observed).all():
            raise ValueError("nonfinite scored target")
        weights = np.abs(observed)
        total = float(weights.sum(dtype=np.float64))
        if total <= 1e-8:
            raise ValueError("undefined target weight")
        values = np.column_stack((observed, x))
        center = (weights[:, None] * values).sum(axis=0, dtype=np.float64) / total
        delta = values - center
        scatter = (delta * weights[:, None]).T @ delta
        weight[target], mean[target], packed[target] = total, center, pack_symmetric(scatter)
    return {"rows": int(mask.sum()), "weight": weight, "mean": mean, "packed_scatter": packed}


def merge_feature_moments(states: Iterable[Mapping]) -> dict:
    """Merge sequence moments exactly by weighted parallel-variance algebra."""
    states = list(states)
    if not states:
        raise ValueError("at least one moment state required")
    weight = np.stack([np.asarray(state["weight"], np.float64) for state in states])
    mean = np.stack([np.asarray(state["mean"], np.float64) for state in states])
    if weight.shape[1:] != (2,) or mean.shape[1:] != (2, MOMENT_DIM):
        raise ValueError("moment state dimensions changed")
    total = weight.sum(axis=0)
    if np.any(total <= 1e-8):
        raise ValueError("undefined merged weight")
    merged_mean = (weight[:, :, None] * mean).sum(axis=0) / total[:, None]
    scatter = np.zeros((2, MOMENT_DIM, MOMENT_DIM), np.float64)
    for index, state in enumerate(states):
        for target in (0, 1):
            delta = mean[index, target] - merged_mean[target]
            scatter[target] += (unpack_symmetric(state["packed_scatter"][target])
                                + weight[index, target] * np.outer(delta, delta))
    return {"weight": total, "mean": merged_mean,
            "packed_scatter": np.stack([pack_symmetric(value) for value in scatter])}


def fit_ridge_gpu(state: Mapping, *, ridge_lambda: float = RIDGE_LAMBDA, device="cuda") -> dict:
    """Fit the frozen standardized affine ridge heads on CUDA float64."""
    import torch
    selected = torch.device(device)
    if selected.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("ridge fit requires CUDA; CPU fallback is forbidden")
    if ridge_lambda != RIDGE_LAMBDA:
        raise ValueError("ridge lambda differs from frozen recipe")
    weight = np.asarray(state["weight"], np.float64)
    mean = np.asarray(state["mean"], np.float64)
    packed = np.asarray(state["packed_scatter"], np.float64)
    if weight.shape != (2,) or mean.shape != (2, MOMENT_DIM) or packed.shape != (2, PACKED):
        raise ValueError("invalid merged ridge moments")
    coefficients = np.zeros((2, FEATURES), np.float64)
    intercept = np.zeros(2, np.float64)
    active_masks = np.zeros((2, FEATURES), np.bool_)
    audits = []
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    for target in (0, 1):
        covariance = unpack_symmetric(packed[target]) / weight[target]
        variance = np.diag(covariance)[1:]
        active = np.isfinite(variance) & (variance > 1e-24)
        if not active.any():
            raise ValueError("all ridge features are inactive")
        scale = np.sqrt(variance[active])
        xx = covariance[1:, 1:][np.ix_(active, active)] / np.outer(scale, scale)
        xy = covariance[1:, 0][active] / scale
        matrix = torch.as_tensor(xx, dtype=torch.float64, device=selected)
        matrix.diagonal().add_(ridge_lambda)
        right = torch.as_tensor(xy, dtype=torch.float64, device=selected)
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            raise RuntimeError("ridge Cholesky failed; no fallback is permitted")
        standardized = torch.cholesky_solve(right[:, None], factor)[:, 0]
        residual = torch.max(torch.abs(matrix @ standardized - right)).item()
        beta = standardized.cpu().numpy() / scale
        coefficients[target, active] = beta
        intercept[target] = mean[target, 0] - mean[target, 1:] @ coefficients[target]
        active_masks[target] = active
        audits.append({"target": target, "active_features": int(active.sum()),
                       "normal_equation_max_abs_residual": float(residual)})
    if not np.isfinite(coefficients).all() or not np.isfinite(intercept).all():
        raise FloatingPointError("nonfinite ridge solution")
    return {"coefficients": coefficients, "intercept": intercept,
            "active": active_masks, "device": str(selected), "dtype": "torch.float64",
            "ridge_lambda": ridge_lambda, "audit": audits}


def predict_head_gpu(features, model: Mapping, *, device="cuda") -> np.ndarray:
    """Apply both frozen heads on CUDA and return clipped float32 predictions."""
    import torch
    selected = torch.device(device)
    if selected.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("head inference requires CUDA")
    if len(features) != 2:
        raise ValueError("two target feature matrices required")
    coefficients = torch.as_tensor(model["coefficients"], dtype=torch.float64, device=selected)
    intercept = torch.as_tensor(model["intercept"], dtype=torch.float64, device=selected)
    rows = len(features[0])
    output = torch.empty((rows, 2), dtype=torch.float32, device=selected)
    with torch.inference_mode():
        for target in (0, 1):
            x = torch.as_tensor(_finite_float32(features[target], (rows, FEATURES)),
                                dtype=torch.float64, device=selected)
            output[:, target] = (x @ coefficients[target] + intercept[target]).to(torch.float32).clamp(-2, 2)
    return output.cpu().numpy()


def metric_moments(targets, prediction, mask):
    from .metric import GlobalWeightedPearson
    metric = GlobalWeightedPearson()
    metric.update(targets, prediction, mask)
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES]), metric.rows


def gate_decision(candidate: Mapping, control: Mapping, bootstrap_delta: np.ndarray) -> dict:
    delta = {key: float(candidate[key] - control[key]) for key in ("wp_t0", "wp_t1", "wp")}
    values = np.asarray(bootstrap_delta, np.float64)
    if values.ndim != 1 or len(values) != 2000 or not np.isfinite(values).all():
        raise ValueError("exact 2000 paired mean bootstrap deltas required")
    ci = np.quantile(values, [0.025, 0.975]).tolist()
    gates = {
        "candidate_mean_strictly_above_control": delta["wp"] > 0,
        "both_target_deltas_strictly_above_zero": delta["wp_t0"] > 0 and delta["wp_t1"] > 0,
        "paired95_mean_delta_lower_strictly_above_zero": ci[0] > 0,
    }
    return {"decision": "GO_FINAL_FIT" if all(gates.values()) else "STOP",
            "delta": delta, "paired95_mean_delta": ci, "gates": gates}


class E10StateExtractor:
    """Frozen Base6144 E10 inference with both GRU layer outputs exposed."""
    def __init__(self, *, device="cuda"):
        import torch
        from .research_t01_legacy import LegacyGRU
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("E10 state inference requires CUDA")
        directory = ROOT / "artifacts/runs/research_v2/T01/e10_s17_base6144"
        saved = torch.load(directory / "epoch-010.pt", map_location="cpu", weights_only=True)
        self.model = LegacyGRU(17)
        self.model.load_state_dict(saved["model"], strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        with np.load(directory / "scaler.npz", allow_pickle=False) as scaler:
            self.mean, self.scale = scaler["mean"].copy(), scaler["scale"].copy()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            self.lower = torch.nn.GRU(112, 64, num_layers=1, batch_first=True)
            self.upper = torch.nn.GRU(64, 64, num_layers=1, batch_first=True)
        source = self.model.gru.state_dict()
        for layer, module in enumerate((self.lower, self.upper)):
            module.load_state_dict({name: source[name.replace("_l0", f"_l{layer}")]
                                    for name in module.state_dict()}, strict=True)
            module.to(self.device).eval().requires_grad_(False)

    def extract(self, raw):
        import torch
        from .research_e10_s17 import normalize_inputs
        raw = _finite_float32(raw)
        if raw.ndim != 2 or raw.shape[1] != 112:
            raise ValueError("E10 requires float32 [rows,112]")
        scaled = normalize_inputs(raw, self.mean, self.scale)
        with torch.inference_mode():
            values = torch.as_tensor(scaled, dtype=torch.float32, device=self.device)[None]
            initial = self.model.initial_state(1, device=self.device, dtype=torch.float32)
            upper, terminal = self.model.gru(values, initial)
            prediction = self.model.head(upper)
            lower, lower_last = self.lower(values, initial[:1].contiguous())
            rebuilt, upper_last = self.upper(lower, initial[1:].contiguous())
            torch.testing.assert_close(rebuilt, upper, rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(lower_last, terminal[:1], rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(upper_last, terminal[1:], rtol=2e-5, atol=2e-6)
            arrays = [value[0].cpu().numpy() for value in (lower, upper, prediction)]
        return arrays[0], arrays[1], np.clip(arrays[2], -2, 2).astype(np.float32, copy=False)


class FoldFastPredictor:
    """Exact fold-matched FAST 160/80/112 graph; all fitted inference is CUDA."""
    def __init__(self, fold: int, recipe: Mapping, *, device="cuda"):
        import lightgbm  # Preserve the proven Windows DLL load order.
        import torch
        import catboost
        del lightgbm, catboost
        from .research_gru import ResearchGRU
        from .research_residual import ResidualGRU
        from .research_t01_gpu import (
            CudaLinearResidual, CudaScaleGate, _attempt_cat_pair, _attempt_lgb_pair,
            _completed_lgb_pair,
        )
        from .research_x1_specialists import (
            load_base_model, load_scale_gate, load_shared_x1_scaler, load_x0_scaler,
        )
        if fold not in range(4):
            raise ValueError("fold must be 0..3")
        self.fold, self.device = fold, torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("fold FAST inference requires CUDA")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        scale_root = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta"
        self.scale_models = {}
        for name in ("G", "E1", "E2", "E3", "E4"):
            checkpoint = torch.load(scale_root / f"{name}.pt", map_location="cpu", weights_only=True)
            model = ResearchGRU(17)
            model.load_state_dict(checkpoint["model"], strict=True)
            self.scale_models[name] = model.to(self.device).eval().requires_grad_(False)
        self.x0_scaler = load_x0_scaler()
        self.gate = CudaScaleGate(load_scale_gate(), device=self.device)
        self.cat_pair = _attempt_cat_pair(
            ROOT / f"artifacts/runs/residual_catboost_a10c_20261102/oof/fold{fold}/A10C",
            device=self.device,
        )
        self.lgb_pair = crop_lightgbm_pair(_attempt_lgb_pair(
            ROOT / f"artifacts/runs/residual_lgb_a10l_20261102_r2/oof/fold{fold}/A10L",
            device=self.device,
        ), 160)
        self.a14_linear = CudaLinearResidual(scale_root / f"oof/fold{fold}/LIN.npz", device=self.device)
        a09 = ROOT / "artifacts/runs/x1_a09_a09s_20261103"
        specialists = ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103"
        self.x1_scaler, _, _ = load_shared_x1_scaler(a09 / "shared_scaler", recipe="A09S")
        self.a11_global = load_base_model(a09 / "A09S/base/G", recipe="A09S",
                                          model_name="G", device=self.device)
        self.a11_specialists = [crop_lightgbm_pair(
            _completed_lgb_pair(specialists / f"A11L/base/E{route}", device=self.device), 80)
            for route in range(1, 5)]
        fold_models = specialists / f"A11L/oof/full/fold{fold}/models"
        self.a11_linear = CudaLinearResidual(fold_models / "LIN.npz", device=self.device)
        self.a12_global = crop_lightgbm_pair(
            _completed_lgb_pair(specialists / "A12L/base/G", device=self.device), 112)
        self.a12_heads = []
        a12_fold = specialists / f"A12L/oof/full/fold{fold}/models"
        for target in (0, 1):
            model = ResidualGRU(target, 17)
            model.load_state_dict(torch.load(a12_fold / f"R{target}.pt", map_location="cpu",
                                             weights_only=True)["model"], strict=True)
            self.a12_heads.append(model.to(self.device).eval().requires_grad_(False))
        weights = recipe["upstream_oof_contract"]["fold_blend_weights"]
        self.k1 = torch.as_tensor([[weights["K1_target_fold_route_source"][target][fold][route]
                                    for route in range(4)] for target in (0, 1)],
                                  dtype=torch.float32, device=self.device)
        self.k3 = torch.as_tensor([weights["K3_target_fold_source"][target][fold]
                                   for target in (0, 1)], dtype=torch.float32, device=self.device)

    def _scale_predictions(self, raw, scaled):
        import torch
        values = torch.as_tensor(scaled, dtype=torch.float32, device=self.device)[None]
        global_prediction, _ = self.scale_models["G"].forward_chunk(values)
        route = self.gate.route(raw)
        states = [self.scale_models[f"E{index}"].forward_chunk(values[:, :WARMUP_STEPS])[1]
                  for index in range(1, 5)]
        tail, _ = self.scale_models[f"E{route + 1}"].forward_chunk(
            values[:, WARMUP_STEPS:], states[route])
        specialist = torch.zeros((SEQUENCE_LENGTH, 2), dtype=torch.float32, device=self.device)
        specialist[WARMUP_STEPS:] = tail[0]
        return route, global_prediction[0], specialist

    def predict(self, raw, e10) -> np.ndarray:
        import torch
        from .research import expanded_features
        from .research_t01_gpu import _residual_features
        raw = _finite_float32(raw, (SEQUENCE_LENGTH, 112))
        e10 = _finite_float32(e10, (SEQUENCE_LENGTH, 2))
        scaled = np.ascontiguousarray((raw - self.x0_scaler[0]) / self.x0_scaler[1], dtype=np.float32)
        with torch.inference_mode():
            route, global_prediction, scale_specialist = self._scale_predictions(raw, scaled)
            a14 = torch.as_tensor(_residual_features(scaled, route, global_prediction, scale_specialist),
                                  dtype=torch.float32, device=self.device)
            base = a14[:, 116:118].clamp(-2, 2)
            a10c = (base + self.cat_pair.predict_tensor(a14)).clamp(-2, 2)
            a10l = (base + self.lgb_pair.predict_tensor(a14)).clamp(-2, 2)
            linear = self.a14_linear.predict_tensor(a14)
            k1 = (torch.stack((a10c, a10l, linear), dim=2)
                  * self.k1[:, route][None]).sum(dim=2).clamp(-2, 2)
            x1 = np.ascontiguousarray((expanded_features(raw, "X1") - self.x1_scaler[0])
                                      / self.x1_scaler[1], dtype=np.float32)
            x1_cuda = torch.as_tensor(x1, dtype=torch.float32, device=self.device)
            a11_global, _ = self.a11_global.forward_chunk(x1_cuda[None])
            selected = torch.zeros_like(base)
            selected[WARMUP_STEPS:] = self.a11_specialists[route].predict_tensor(x1_cuda[WARMUP_STEPS:])
            a11 = self.a11_linear.predict_tensor(
                _residual_features(scaled, route, a11_global[0], selected))
            a12_global = self.a12_global.predict_tensor(x1_cuda)
            a12_features = torch.as_tensor(
                _residual_features(scaled, route, a12_global, selected),
                dtype=torch.float32, device=self.device)
            correction = torch.cat([head.forward_chunk(a12_features[None])[0][0]
                                    for head in self.a12_heads], dim=1)
            a12 = (a12_features[:, 116:118] + correction).clamp(-2, 2)
            a18 = (torch.stack((k1, a11, a12), dim=2) * self.k3[None]).sum(dim=2).clamp(-2, 2)
            fast = (a18 * 0.5 + torch.as_tensor(e10, dtype=torch.float32,
                                                device=self.device) * 0.5).clamp(-2, 2)
        return fast.cpu().numpy().astype(np.float32, copy=False)

    def close(self):
        import torch
        self.scale_models.clear(); self.a11_specialists.clear(); self.a12_heads.clear()
        torch.cuda.empty_cache()


def _state_from_arrays(weight, mean, packed, index) -> dict:
    return {"weight": np.asarray(weight[index]), "mean": np.asarray(mean[index]),
            "packed_scatter": np.asarray(packed[index])}


def run_meta(authorization_path: Path | str | None) -> dict:
    """Execute Meta OOF only after a future exact authorization (never U512)."""
    recipe, authorization = verify_authorization(authorization_path)
    import torch
    from .metric import GlobalWeightedPearson
    from .research_scale_compare import ExactReader
    from .research_scale_io import Ledger
    attempt = EVIDENCE / "attempt_001"
    if attempt.exists():
        raise FileExistsError("attempt_001 already exists; evidence is immutable")
    attempt.mkdir(parents=True)
    code = [Path(__file__), ROOT / "scripts/run_joint_hidden_meta_head.py",
            ROOT / "src/alpha_connectome/research_gpu_trees.py",
            ROOT / "src/alpha_connectome/research_t01_gpu.py",
            ROOT / "src/alpha_connectome/research_t01_legacy.py",
            ROOT / "src/alpha_connectome/metric.py"]
    execution = {"schema": "joint_hidden_meta_head_execution_v1", "status": "frozen_before_data",
                 "recipe_sha256": file_hash(FREEZE), "authorization_sha256": file_hash(authorization_path),
                 "code_sha256": {path.relative_to(ROOT).as_posix(): file_hash(path) for path in code},
                 "permissions": authorization["permissions"]}
    execution["payload_sha256"] = project_hash(execution)
    write_json(attempt / "execution.freeze.json", execution, exclusive=True)
    ledger = Ledger(attempt)
    reader = None
    weight = mean = packed = None
    try:
        ledger.append("execution_started", execution_sha256=file_hash(attempt / "execution.freeze.json"))
        meta = recipe["split"]["ordered_seq_ix"]
        folds = recipe["split"]["fold_index"]
        joint = _read(ROOT / "artifacts/runs/research_v2/joint_lower_square_e10_fast_20261109/protocol.r2.freeze.json")
        reader = ExactReader({"source_binding": joint["source_binding"],
                              "evaluation": {"seq_ix": meta}}, [])
        extractor = E10StateExtractor(device="cuda:0")
        weight = np.lib.format.open_memmap(attempt / "feature_weight.npy", mode="w+", dtype=np.float64,
                                           shape=(2048, 2))
        mean = np.lib.format.open_memmap(attempt / "feature_mean.npy", mode="w+", dtype=np.float64,
                                         shape=(2048, 2, MOMENT_DIM))
        packed = np.lib.format.open_memmap(attempt / "feature_scatter_upper.npy", mode="w+", dtype=np.float64,
                                           shape=(2048, 2, PACKED))
        try:
            for fold in range(4):
                predictor = FoldFastPredictor(fold, recipe, device="cuda:0")
                try:
                    for position, (seq_ix, owner) in enumerate(zip(meta, folds, strict=True)):
                        if owner != fold:
                            continue
                        raw, targets, mask = reader(seq_ix)
                        lower, upper, e10 = extractor.extract(raw)
                        fast = predictor.predict(raw, e10)
                        features = build_head_features(fast, e10, upper, lower)
                        state = sequence_feature_moments(targets, features, mask)
                        weight[position], mean[position], packed[position] = (
                            state["weight"], state["mean"], state["packed_scatter"])
                    weight.flush(); mean.flush(); packed.flush()
                    ledger.append("feature_fold_complete", fold=fold)
                finally:
                    predictor.close()
            fold_states = []
            for fold in range(4):
                fold_states.append(merge_feature_moments(
                    _state_from_arrays(weight, mean, packed, index)
                    for index, owner in enumerate(folds) if owner == fold))
            fold_models = [fit_ridge_gpu(merge_feature_moments(
                state for index, state in enumerate(fold_states) if index != held), device="cuda:0")
                           for held in range(4)]
            np.savez(attempt / "fold_models.npz",
                     coefficients=np.stack([model["coefficients"] for model in fold_models]),
                     intercept=np.stack([model["intercept"] for model in fold_models]),
                     active=np.stack([model["active"] for model in fold_models]))
            ledger.append("fold_models_complete", models_sha256=file_hash(attempt / "fold_models.npz"))
            candidate_total, control_total = GlobalWeightedPearson(), GlobalWeightedPearson()
            candidate_moments = np.empty((2048, 6, 2), np.float64)
            control_moments = np.empty_like(candidate_moments)
            rows = np.empty(2048, np.int64)
            for fold in range(4):
                predictor = FoldFastPredictor(fold, recipe, device="cuda:0")
                try:
                    for position, (seq_ix, owner) in enumerate(zip(meta, folds, strict=True)):
                        if owner != fold:
                            continue
                        raw, targets, mask = reader(seq_ix)
                        lower, upper, e10 = extractor.extract(raw)
                        fast = predictor.predict(raw, e10)
                        features = build_head_features(fast, e10, upper, lower)
                        candidate = predict_head_gpu(features, fold_models[fold], device="cuda:0")
                        candidate_total.update(targets, candidate, mask)
                        control_total.update(targets, fast, mask)
                        candidate_moments[position], rows[position] = metric_moments(targets, candidate, mask)
                        control_moments[position], _ = metric_moments(targets, fast, mask)
                    ledger.append("score_fold_complete", fold=fold)
                finally:
                    predictor.close()
            rng = np.random.default_rng(20261109)
            indices = rng.integers(0, 2048, size=(2000, 2048))
            candidate_boot = bootstrap_scores(candidate_moments, indices).mean(axis=1)
            control_boot = bootstrap_scores(control_moments, indices).mean(axis=1)
            candidate_metrics, control_metrics = candidate_total.result(), control_total.result()
            gate = gate_decision(candidate_metrics, control_metrics, candidate_boot - control_boot)
            np.savez(attempt / "oof_score_moments.npz", seq_ix=np.asarray(meta, np.int64),
                     candidate=candidate_moments, control=control_moments, rows=rows,
                     bootstrap_indices=indices)
            final_model = None
            if gate["decision"] == "GO_FINAL_FIT":
                final_model = fit_ridge_gpu(merge_feature_moments(fold_states), device="cuda:0")
                np.savez(attempt / "final_model.npz", coefficients=final_model["coefficients"],
                         intercept=final_model["intercept"], active=final_model["active"])
                ledger.append("final_fit_complete", model_sha256=file_hash(attempt / "final_model.npz"))
            result = {"schema": "joint_hidden_meta_head_meta_result_v1", "status": "complete",
                      "candidate": candidate_metrics, "control": control_metrics, "gate": gate,
                      "final_fit": final_model is not None, "u512_opened": False,
                      "development_only": True}
            write_json(attempt / "result.json", result, exclusive=True)
            ledger.append("execution_complete", result_sha256=file_hash(attempt / "result.json"),
                          decision=gate["decision"])
            return result
        finally:
            reader.close()
            reader = None
            for mapping in (weight, mean, packed):
                mapping.flush()
    except BaseException as error:
        ledger.append("execution_failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if reader is not None:
            reader.close()
        for mapping in (weight, mean, packed):
            if mapping is not None:
                mapping.flush()
        ledger.close()
        torch.cuda.empty_cache()
