"""R4 MLP X1: the X0 MLP recipe with 448 causal expanded inputs.

``research.expanded_features(raw, "X1")`` owns expansion before the shared
Fit-only X1 scaler. This module accepts already scaled X1; it neither expands
chunks independently nor reads data. History lives in preprocessing, so the
MLP itself has context_steps=0 and state=None. Raw outputs go to the shared
loss/scorer; no output clipping is performed here.

The original research_mlp intentionally fixes width 112 in its constructor,
forward and predictor. Leave that historical source unchanged; this explicit
backend preserves its layers, activation and private-generator initialization
policy. Different fan-in and RNG consumption do not imply identical weights.
Bind this source, features.py, research.py, research_neural.py, the X1 scaler
and the R4 protocol. The runner must pass representation="X1" to training and
evaluation, never label an X1 store as X0. No fit CLI or production claim.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from .features import FEATURE_NAMES, TARGET_NAMES

INPUT_SIZE = 4 * len(FEATURE_NAMES)
PARAMETER_COUNT = 74_242
PARITY_ATOL = 1e-5
PARITY_RTOL = 1e-5

# Pre-data design for the coordinator to incorporate into the SHA-bound recipe.
SPEC = {
    "recipe_id": "R4-MLP-X1-S17",
    "stage": "R4",
    "status": "design; pending common freeze/review and resource admission",
    "seed": 17,
    "representation": "X1",
    "input_size": INPUT_SIZE,
    "feature_blocks": ["raw112", "difference_lag1_112", "ema16_112", "ema128_112"],
    "preprocessing": "research.expanded_features(raw, 'X1') before Fit-only X1 scaling",
    "scaler": "shared Fit512 X1 mean/std; bind scaler_X1.npz SHA; no refit",
    "layer_dimensions": [INPUT_SIZE, 128, 128, len(TARGET_NAMES)],
    "hidden_activation": "ReLU",
    "output_activation": "identity; raw float32 [t0,t1]",
    "bias": True,
    "normalization": "none after shared scaler",
    "dropout": 0.0,
    "context_steps": 0,
    "temporal_state": "MLP None; causal history belongs to X1 preprocessing",
    "initialization": {
        "device": "CPU float32",
        "rng": "private torch.Generator manual_seed(17); preserve global CPU RNG",
        "order": ["hidden1.weight", "hidden2.weight", "head.weight"],
        "hidden": "Kaiming uniform a=0, fan_in, nonlinearity=relu",
        "head": "Xavier uniform gain=1",
        "biases": "zero",
    },
    "training": {
        "implementation": "shared research_neural with explicit X1 representation",
        "loss": "weighted_mse; shared Fit weight means, clipped targets, raw predictions",
        "epochs": 10,
        "checkpoint_epochs": [1, 3, 6, 10],
        "batch_sequences": 8,
        "chunk_steps": 256,
        "optimizer": "AdamW",
        "learning_rate": 0.001,
        "betas": [0.9, 0.999],
        "epsilon": 1e-8,
        "weight_decay": 0.0001,
        "decay_parameters": "ndim >= 2; no bias decay",
        "amsgrad": False,
        "foreach": False,
        "fused": False,
        "scheduler": "none; constant learning rate",
        "gradient_norm_clip": 1.0,
        "dtype": "float32; no AMP or TF32; deterministic algorithms",
        "selection": "Tune global mean WP; earliest epoch on ties",
    },
    "control": "historical P2 MLP X0 only after complete recipe/provenance match",
    "blend": "fixed 50/50 with same LightGBM, versus existing LightGBM/GRU 50/50",
    "compare_gate": "all R4 checkpoints locked first; Compare is reused development",
    "confirm": "closed",
    "parameters": PARAMETER_COUNT,
    "control_parameters": 31_234,
    "linear_macs_per_row": 73_984,
    "control_linear_macs_per_row": 30_976,
    "limitations": "single seed; input expansion also increases first-layer capacity/cost; research only",
}


class ResearchMLPX1(nn.Module):
    representation = "X1"
    input_size = INPUT_SIZE
    context_steps = 0

    def __init__(self, seed: int = 17) -> None:
        super().__init__()
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.random.fork_rng(devices=[]):
            self.hidden1 = nn.Linear(INPUT_SIZE, 128, device="cpu", dtype=torch.float32)
            self.hidden2 = nn.Linear(128, 128, device="cpu", dtype=torch.float32)
            self.head = nn.Linear(128, len(TARGET_NAMES), device="cpu", dtype=torch.float32)
            for layer in (self.hidden1, self.hidden2):
                nn.init.kaiming_uniform_(
                    layer.weight, a=0, mode="fan_in", nonlinearity="relu",
                    generator=generator,
                )
                nn.init.zeros_(layer.bias)
            nn.init.xavier_uniform_(self.head.weight, gain=1, generator=generator)
            nn.init.zeros_(self.head.bias)
        self.initialization_seed = seed

    def initial_state(self, batch: int, device: torch.device | str) -> None:
        return None

    def forward_chunk(self, x: torch.Tensor, state=None):
        if state is not None:
            raise ValueError("MLP X1 has no temporal model state")
        if x.ndim != 3 or x.shape[-1] != INPUT_SIZE or x.dtype != torch.float32:
            raise ValueError("MLP X1 inputs must be scaled float32 [batch,time,448]")
        hidden = torch.relu(self.hidden1(x))
        hidden = torch.relu(self.hidden2(hidden))
        return self.head(hidden), None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_chunk(x)[0]


def build_model(seed: int = 17) -> ResearchMLPX1:
    """Build on CPU; no data access, device choice or mutation of global RNG."""
    return ResearchMLPX1(seed=seed)


def make_predictor(
    model: ResearchMLPX1, device: torch.device | str,
) -> Callable[[np.ndarray], np.ndarray]:
    """Full sequence of scaled X1 -> raw outputs, with fresh state per call.

    Like X0, this borrows the fixed model; do not run concurrently with updates.
    Copy chunks to support read-only memmaps and restore the original train mode.
    """
    device = torch.device(device)
    parameter_device = next(model.parameters()).device
    if parameter_device.type != device.type or (
        device.index is not None and parameter_device.index != device.index
    ):
        raise ValueError("predictor device differs from the model device")

    def predict_sequence(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != INPUT_SIZE:
            raise ValueError("scaled X1 inputs must be float32 [time,448]")
        if not np.isfinite(x).all():
            raise ValueError("inputs contain NaN or Inf")
        was_training = model.training
        model.eval()
        prediction = np.empty((len(x), len(TARGET_NAMES)), dtype=np.float32)
        try:
            with torch.inference_mode():
                state = model.initial_state(1, device)
                for start in range(0, len(x), 256):
                    chunk = torch.tensor(x[start:start + 256], device=device)
                    output, state = model.forward_chunk(chunk.unsqueeze(0), state)
                    prediction[start:start + len(chunk)] = output[0].cpu().numpy()
        finally:
            model.train(was_training)
        if not np.isfinite(prediction).all():
            raise FloatingPointError("MLP X1 prediction contains NaN or Inf")
        return prediction

    return predict_sequence


@torch.inference_mode()
def check_synthetic_parity(model: ResearchMLPX1, *, steps: int = 20_000) -> dict:
    """One bounded synthetic scenario: feature math, full/chunk/row, reset/causality.

    Independent row recursion checks the shared X1 expansion. Synthetic fixed
    mean/scale exercise transform order without fitting anything. No datasets,
    files, optimizer steps or CUDA selection; caller controls device and threads.
    """
    from .research import expanded_features

    if type(steps) is not int or steps < 258:
        raise ValueError("parity requires at least 258 rows for warmup/chunk boundaries")
    rng = np.random.default_rng(104729)
    raw = rng.normal(0, 1, (steps, len(FEATURE_NAMES))).astype(np.float32)
    raw[::257] *= np.float32(3)
    expanded = expanded_features(raw, "X1")
    oracle = np.empty_like(expanded)
    previous = raw[0]
    slow = raw[0].copy()
    fast = raw[0].copy()
    a16, a128 = np.float32(2 / 17), np.float32(2 / 129)
    b16, b128 = np.float32(1) - a16, np.float32(1) - a128
    for index, row in enumerate(raw):
        if index:
            fast = a16 * row + b16 * fast
            slow = a128 * row + b128 * slow
        oracle[index] = np.concatenate((row, row - previous, fast, slow))
        previous = row
    np.testing.assert_allclose(expanded, oracle, atol=1e-6, rtol=1e-6)
    if expanded.shape != (steps, INPUT_SIZE) or expanded.dtype != np.float32:
        raise AssertionError("wrong expanded representation shape/dtype")
    mean = np.linspace(-0.2, 0.2, INPUT_SIZE, dtype=np.float32)
    scale = np.linspace(0.5, 1.5, INPUT_SIZE, dtype=np.float32)
    x = (expanded - mean) / scale
    device = next(model.parameters()).device
    tensor = torch.tensor(x[None], device=device)
    full, state = model.forward_chunk(tensor, model.initial_state(1, device))
    if state is not None or full.dtype != torch.float32 or full.shape != (1, steps, 2):
        raise AssertionError("wrong full output/state contract")
    full = full[0].cpu().numpy()
    chunked, rowwise = np.empty_like(full), np.empty_like(full)
    cuts = sorted({0, 1, 98, 99, 100, 255, 256, 257, *range(0, steps, 173), steps})
    state = model.initial_state(1, device)
    for left, right in zip(cuts[:-1], cuts[1:]):
        output, state = model.forward_chunk(tensor[:, left:right], state)
        if state is not None:
            raise AssertionError("MLP must not retain temporal state")
        chunked[left:right] = output[0].cpu().numpy()
    for index in range(steps):
        output, state = model.forward_chunk(tensor[:, index:index + 1], state)
        if state is not None:
            raise AssertionError("rowwise MLP must not retain temporal state")
        rowwise[index] = output[0, 0].cpu().numpy()
    predictor = make_predictor(model, device)
    predicted = predictor(x)
    for actual in (chunked, rowwise, predicted):
        np.testing.assert_allclose(actual, full, atol=PARITY_ATOL, rtol=PARITY_RTOL)

    cutoff = steps // 2
    changed = raw.copy()
    changed[cutoff:] += np.float32(11)
    changed_features = expanded_features(changed, "X1")
    np.testing.assert_array_equal(changed_features[:cutoff], expanded[:cutoff])
    altered = predictor((changed_features - mean) / scale)
    np.testing.assert_array_equal(altered[:cutoff], predicted[:cutoff])
    np.testing.assert_allclose(predictor(x[:99]), full[:99], atol=PARITY_ATOL, rtol=PARITY_RTOL)

    # A distinct sequence must restart diff/EMA at its own first raw observation.
    other_raw = np.full((100, len(FEATURE_NAMES)), 7, np.float32)
    other = expanded_features(other_raw, "X1")
    np.testing.assert_array_equal(other[:, 112:224], np.zeros_like(other_raw))
    for block in (0, 2, 3):
        np.testing.assert_allclose(other[:, block * 112:(block + 1) * 112], other_raw,
                                   atol=1e-6, rtol=1e-6)
    predictor((other - mean) / scale)
    np.testing.assert_array_equal(predictor(x), predicted)
    if sum(parameter.numel() for parameter in model.parameters()) != PARAMETER_COUNT:
        raise AssertionError("parameter count differs from the fixed design")
    return {
        "kind": "synthetic_X1_math_and_MLP_full_chunk_row_state_reset_causality",
        "steps": steps, "representation": "X1", "input_size": INPUT_SIZE,
        "device": str(device), "dtype": "float32", "parameters": PARAMETER_COUNT,
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "atol": PARITY_ATOL, "rtol": PARITY_RTOL,
        "feature_max_abs_error": float(np.max(np.abs(expanded - oracle))),
        "chunk_max_abs_error": float(np.max(np.abs(chunked - full))),
        "row_max_abs_error": float(np.max(np.abs(rowwise - full))),
        "predictor_max_abs_error": float(np.max(np.abs(predicted - full))),
        "future_prefix_max_abs_error": float(np.max(np.abs(altered[:cutoff] - predicted[:cutoff]))),
        "state": "None throughout", "reset_exact": True, "warmup_checked": True,
        "scope": "synthetic only; no data, fit, quality, GPU or production validation",
    }
