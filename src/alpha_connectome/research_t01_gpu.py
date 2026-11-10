"""GPU-only research replay of the frozen A16 control.

Feature construction and artifact I/O remain on CPU.  Every fitted component
(GRU, scale gate, linear model, LightGBM and CatBoost trees) is evaluated on
CUDA.  The class intentionally exposes no CPU fallback.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .features import FEATURE_NAMES
from .research_gpu_trees import (
    CudaCatBoostRegressor, CudaLightGBMRegressor, CudaRegressorPair,
)


ROOT = Path(__file__).resolve().parents[2]
SEQUENCE_LENGTH = 20_000
WARMUP_STEPS = 99


def _read(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _sha(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _completed_attempt(directory: Path) -> Path:
    marker = _read(directory / "complete.json")
    attempt = directory / marker.get("attempt", "")
    if marker.get("status") != "complete" or not attempt.is_dir():
        raise ValueError(f"completed attempt unavailable: {directory}")
    hashes = marker.get("models_sha256", ())
    model_paths = []
    for target in (0, 1):
        candidates = [path for path in attempt.glob(f"t{target}.*")
                      if path.suffix in (".cbm", ".txt")]
        if len(candidates) != 1:
            raise ValueError(f"frozen target inventory changed: {attempt}/t{target}")
        model_paths.append(candidates[0])
    if len(model_paths) != 2 or len(hashes) != 2:
        raise ValueError(f"frozen pair inventory changed: {attempt}")
    for path, digest in zip(model_paths, hashes):
        if _sha(path) != digest:
            raise ValueError(f"frozen model changed: {path}")
    return attempt


def _completed_lgb_pair(directory: Path, *, device) -> CudaRegressorPair:
    marker = _read(directory / "complete.json")
    if marker.get("status") != "complete":
        raise ValueError(f"incomplete LightGBM pair: {directory}")
    paths = (directory / "t0.txt", directory / "t1.txt")
    for path in paths:
        expected = marker.get("files_sha256", {}).get(path.name)
        if expected is not None and _sha(path) != expected:
            raise ValueError(f"frozen LightGBM model changed: {path}")
    return CudaRegressorPair(*(
        CudaLightGBMRegressor.from_file(path, device=device) for path in paths
    ))


def _attempt_lgb_pair(directory: Path, *, device) -> CudaRegressorPair:
    attempt = _completed_attempt(directory)
    return CudaRegressorPair(*(
        CudaLightGBMRegressor.from_file(attempt / f"t{target}.txt", device=device)
        for target in (0, 1)
    ))


def _attempt_cat_pair(directory: Path, *, device) -> CudaRegressorPair:
    attempt = _completed_attempt(directory)
    return CudaRegressorPair(*(
        CudaCatBoostRegressor.from_file(attempt / f"t{target}.cbm", device=device)
        for target in (0, 1)
    ))


class CudaLinearResidual:
    def __init__(self, path: Path | str, *, device):
        import torch
        with np.load(path, allow_pickle=False) as saved:
            values = {name: saved[name].copy() for name in
                      ("mean", "scale", "coefficients", "intercept")}
        if (values["mean"].shape != (8,) or values["scale"].shape != (8,)
                or values["coefficients"].shape != (8, 2)
                or values["intercept"].shape != (2,) or np.any(values["scale"] <= 0)
                or not all(np.isfinite(value).all() for value in values.values())):
            raise ValueError("invalid frozen linear residual")
        self.device = device
        self.mean = torch.as_tensor(values["mean"], dtype=torch.float32, device=device)
        self.scale = torch.as_tensor(values["scale"], dtype=torch.float32, device=device)
        self.coefficients = torch.as_tensor(values["coefficients"], dtype=torch.float32, device=device)
        self.intercept = torch.as_tensor(values["intercept"], dtype=torch.float32, device=device)

    def predict_tensor(self, residual_features):
        import torch
        values = torch.as_tensor(residual_features, dtype=torch.float32, device=self.device)
        correction = ((values[:, 112:] - self.mean) / self.scale) @ self.coefficients + self.intercept
        return torch.clamp(values[:, 116:118] + correction, -2.0, 2.0)


class CudaScaleGate:
    def __init__(self, gate, *, device):
        import torch
        self.device = device
        self.mean = torch.as_tensor(gate.mean, dtype=torch.float64, device=device)
        self.scale = torch.as_tensor(gate.scale, dtype=torch.float64, device=device)
        self.coefficients = torch.as_tensor(gate.coefficients, dtype=torch.float64, device=device)
        self.intercept = torch.as_tensor(gate.intercept, dtype=torch.float64, device=device)

    def route(self, raw: np.ndarray) -> int:
        import torch
        from .research_scale import prefix_statistics
        statistics = torch.as_tensor(prefix_statistics(raw), dtype=torch.float64, device=self.device)
        standardized = torch.clamp((statistics - self.mean) / self.scale, -8.0, 8.0)
        return int(torch.argmax(standardized @ self.coefficients + self.intercept).item())


def _residual_features(scaled_raw, route, global_prediction, specialist_prediction):
    from .research_residual import residual_features
    return residual_features(
        scaled_raw,
        route,
        global_prediction.detach().to("cpu", dtype=__import__("torch").float32).numpy(),
        specialist_prediction.detach().to("cpu", dtype=__import__("torch").float32).numpy(),
    )


class A16CudaPredictor:
    """Exact A16 graph with all fitted operations executed on CUDA."""

    def __init__(self, *, device: str = "cuda"):
        import lightgbm  # Load the proven Windows DLL order before torch/catboost.
        import torch
        import catboost
        del lightgbm, catboost
        if not torch.cuda.is_available() or torch.device(device).type != "cuda":
            raise RuntimeError("A16 research inference requires CUDA; CPU fallback is forbidden")
        self.device = torch.device(device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        from .research_gru import ResearchGRU
        from .research_shared import _load_linear
        from .research_x1_specialists import (
            load_base_model, load_scale_gate, load_shared_x1_scaler, load_x0_scaler,
        )

        scale_root = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta"
        self.scale_models = {}
        for name in ("G", "E1", "E2", "E3", "E4"):
            checkpoint = torch.load(scale_root / f"{name}.pt", map_location="cpu", weights_only=True)
            model = ResearchGRU(17)
            model.load_state_dict(checkpoint["model"], strict=True)
            self.scale_models[name] = model.to(self.device).eval()
        self.x0_scaler = load_x0_scaler()
        self.gate = CudaScaleGate(load_scale_gate(), device=self.device)

        a10c = ROOT / "artifacts/runs/residual_catboost_a10c_20261102/final/A10C"
        a10l = ROOT / "artifacts/runs/residual_lgb_a10l_20261102_r2/final/A10L"
        self.cat_pair = _attempt_cat_pair(a10c, device=self.device)
        self.lgb_pair = _attempt_lgb_pair(a10l, device=self.device)
        self.a14_linear = CudaLinearResidual(
            ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/comparable_confirm_v4/LIN.npz",
            device=self.device,
        )
        leaders = _read(ROOT / "artifacts/runs/residual_ensemble_a14r11_20261104/meta_selection/leaders.json")
        leader = [entry for entry in leaders["leaders"] if entry["family"] == "BLEND-RAW"]
        if len(leader) != 1:
            raise ValueError("frozen A14 BLEND-RAW leader missing")
        self.a14_weights = torch.as_tensor(
            leader[0]["coefficients"]["weights"], dtype=torch.float32, device=self.device,
        )

        a09 = ROOT / "artifacts/runs/x1_a09_a09s_20261103"
        a11 = ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103"
        self.x1_scaler, _, _ = load_shared_x1_scaler(a09 / "shared_scaler", recipe="A09S")
        self.a11_global = load_base_model(
            a09 / "A09S/base/G", recipe="A09S", model_name="G", device=self.device,
        )
        self.a11_specialists = [
            _completed_lgb_pair(a11 / "A11L/base" / name, device=self.device)
            for name in ("E1", "E2", "E3", "E4")
        ]
        self.a11_linear = CudaLinearResidual(a11 / "A11L/final/full/LIN.npz", device=self.device)
        selection = _read(
            ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/meta/selection.json"
        )
        self.a16_weights = torch.as_tensor(
            selection["final_weights"], dtype=torch.float32, device=self.device,
        )
        # Read once here so malformed files fail before any prediction.
        _load_linear(a11 / "A11L/final/full/LIN.npz")

    def _scale_predictions(self, raw: np.ndarray, scaled: np.ndarray):
        import torch
        values = torch.as_tensor(scaled, dtype=torch.float32, device=self.device)[None]
        global_prediction, _ = self.scale_models["G"].forward_chunk(values)
        route = self.gate.route(raw)
        states = []
        for name in ("E1", "E2", "E3", "E4"):
            _, state = self.scale_models[name].forward_chunk(values[:, :WARMUP_STEPS])
            states.append(state)
        tail, _ = self.scale_models[f"E{route + 1}"].forward_chunk(
            values[:, WARMUP_STEPS:], states[route],
        )
        specialist = torch.zeros((SEQUENCE_LENGTH, 2), dtype=torch.float32, device=self.device)
        specialist[WARMUP_STEPS:] = tail[0]
        return route, global_prediction[0], specialist

    def predict_components(self, raw: np.ndarray):
        import torch
        from .research import expanded_features

        values = np.asarray(raw)
        if (values.shape != (SEQUENCE_LENGTH, len(FEATURE_NAMES)) or values.dtype != np.float32
                or not np.isfinite(values).all()):
            raise ValueError("A16 requires one finite float32 complete sequence")
        scaled = np.ascontiguousarray(
            (values - self.x0_scaler[0]) / self.x0_scaler[1], dtype=np.float32,
        )
        with torch.inference_mode():
            route, global_prediction, specialist = self._scale_predictions(values, scaled)
            a14_features = _residual_features(scaled, route, global_prediction, specialist)
            features_cuda = torch.as_tensor(a14_features, dtype=torch.float32, device=self.device)
            base = torch.clamp(features_cuda[:, 116:118], -2.0, 2.0)
            raw_c = torch.clamp(base + self.cat_pair.predict_tensor(a14_features), -2.0, 2.0)
            raw_l = torch.clamp(base + self.lgb_pair.predict_tensor(a14_features), -2.0, 2.0)
            linear = self.a14_linear.predict_tensor(features_cuda)
            sources = torch.stack((raw_c, raw_l, linear), dim=2).clamp(-2.0, 2.0)
            a14 = (sources * self.a14_weights[None]).sum(dim=2).clamp(-2.0, 2.0)

            x1 = np.ascontiguousarray(
                (expanded_features(values, "X1") - self.x1_scaler[0]) / self.x1_scaler[1],
                dtype=np.float32,
            )
            x1_cuda = torch.as_tensor(x1, dtype=torch.float32, device=self.device)[None]
            a11_global, _ = self.a11_global.forward_chunk(x1_cuda)
            a11_selected = torch.zeros((SEQUENCE_LENGTH, 2), dtype=torch.float32, device=self.device)
            a11_selected[WARMUP_STEPS:] = self.a11_specialists[route].predict_tensor(
                x1[WARMUP_STEPS:]
            )
            a11_features = _residual_features(scaled, route, a11_global[0], a11_selected)
            a11 = self.a11_linear.predict_tensor(a11_features)
            a16 = ((torch.ones(2, device=self.device) - self.a16_weights) * a14
                   + self.a16_weights * a11).clamp(-2.0, 2.0)
            return tuple(value.to("cpu", dtype=torch.float32).numpy() for value in (a14, a11, a16))

    def predict(self, raw: np.ndarray) -> np.ndarray:
        return self.predict_components(raw)[2]

    def close(self) -> None:
        import torch
        self.scale_models.clear()
        self.a11_specialists.clear()
        torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
