"""Two separate causal GRU correction heads for the 5+2 experiment.

This is a training/evaluation model.  A positive experiment still requires the
same transition to be added to the single native GRU runtime before production.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .data import WARMUP_STEPS
from .features import FEATURE_NAMES


RAW_FEATURES = len(FEATURE_NAMES)
SCALE_FEATURES = 4
BASE_PREDICTIONS = 4
INPUT_SIZE = RAW_FEATURES + SCALE_FEATURES + BASE_PREDICTIONS
HIDDEN_SIZE = 32
NUM_LAYERS = 2
LIN_INPUT_SIZE = SCALE_FEATURES + BASE_PREDICTIONS
LIN_GRU_HIDDEN_SIZE = 8
LIN_GRU_NUM_LAYERS = 1


def residual_features(
    scaled_raw: np.ndarray,
    route: int,
    global_predictions: np.ndarray,
    specialist_predictions: np.ndarray,
) -> np.ndarray:
    """Compose raw112 + one-hot q + G(2) + selected E(2), causally."""
    raw = np.asarray(scaled_raw)
    global_predictions = np.asarray(global_predictions)
    specialist_predictions = np.asarray(specialist_predictions)
    if raw.ndim != 2 or raw.shape[1] != RAW_FEATURES or raw.dtype != np.float32:
        raise ValueError("scaled raw inputs must be float32 [steps,112]")
    if global_predictions.shape != (len(raw), 2) or specialist_predictions.shape != (len(raw), 2):
        raise ValueError("base predictions must be matching [steps,2] arrays")
    if global_predictions.dtype != np.float32 or specialist_predictions.dtype != np.float32:
        raise ValueError("base predictions must be float32")
    if not 0 <= route < SCALE_FEATURES:
        raise ValueError("route must be q1..q4 encoded as 0..3")
    if not (np.isfinite(raw).all() and np.isfinite(global_predictions).all()
            and np.isfinite(specialist_predictions).all()):
        raise ValueError("residual inputs must be finite")
    result = np.zeros((len(raw), INPUT_SIZE), dtype=np.float32)
    result[:, :RAW_FEATURES] = raw
    result[WARMUP_STEPS:, RAW_FEATURES + route] = 1.0
    result[:, RAW_FEATURES + SCALE_FEATURES:RAW_FEATURES + SCALE_FEATURES + 2] = np.clip(
        global_predictions, -2.0, 2.0
    )
    result[WARMUP_STEPS:, -2:] = np.clip(specialist_predictions[WARMUP_STEPS:], -2.0, 2.0)
    return result


def residual_target(targets: np.ndarray, global_predictions: np.ndarray, target_index: int) -> np.ndarray:
    targets = np.asarray(targets)
    global_predictions = np.asarray(global_predictions)
    if targets.ndim != 2 or targets.shape[1] != 2 or targets.dtype != np.float32:
        raise ValueError("targets must be float32 [steps,2]")
    if global_predictions.shape != targets.shape or global_predictions.dtype != np.float32:
        raise ValueError("global predictions must match targets")
    if target_index not in (0, 1):
        raise ValueError("target_index must be 0 or 1")
    return (
        np.clip(targets[:, target_index], -2.0, 2.0)
        - np.clip(global_predictions[:, target_index], -2.0, 2.0)
    ).astype(np.float32, copy=False)


def corrected_prediction(global_prediction: np.ndarray, correction: np.ndarray, target_index: int) -> np.ndarray:
    baseline = np.asarray(global_prediction, dtype=np.float32)
    correction = np.asarray(correction, dtype=np.float32)
    if baseline.ndim != 2 or baseline.shape[1] != 2 or correction.shape not in ((len(baseline),), (len(baseline), 1)):
        raise ValueError("invalid baseline/correction shape")
    if target_index not in (0, 1):
        raise ValueError("target_index must be 0 or 1")
    result = baseline.copy()
    result[:, target_index] = np.clip(
        np.clip(baseline[:, target_index], -2.0, 2.0) + correction.reshape(-1), -2.0, 2.0
    )
    return result


class ResidualGRU(nn.Module):
    """One correction model; instantiate independently for R0 and R1."""

    context_steps = 0
    input_size = INPUT_SIZE
    representation = "R5"

    def __init__(self, target_index: int, seed: int = 17):
        super().__init__()
        if target_index not in (0, 1):
            raise ValueError("target_index must be 0 or 1")
        self.target_index = target_index
        with torch.random.fork_rng(devices=[]):
            self.gru = nn.GRU(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, batch_first=True,
                              bias=True, dropout=0.0, bidirectional=False,
                              device="cpu", dtype=torch.float32)
            self.head = nn.Linear(HIDDEN_SIZE, 1, bias=True, device="cpu", dtype=torch.float32)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        bound = HIDDEN_SIZE ** -0.5
        with torch.no_grad():
            for layer in range(NUM_LAYERS):
                for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                    getattr(self.gru, f"{name}_l{layer}").uniform_(-bound, bound, generator=generator)
            nn.init.xavier_uniform_(self.head.weight, gain=1.0, generator=generator)
            self.head.bias.zero_()

    def initial_state(self, batch: int, device=None):
        if batch <= 0:
            raise ValueError("batch must be positive")
        return torch.zeros(NUM_LAYERS, batch, HIDDEN_SIZE, dtype=torch.float32,
                           device=device if device is not None else self.head.weight.device)

    def forward_chunk(self, x: torch.Tensor, state=None):
        if x.ndim != 3 or x.shape[2] != INPUT_SIZE or x.dtype != torch.float32:
            raise ValueError("x must be float32 [batch,steps,120]")
        if state is None:
            state = self.initial_state(x.shape[0], x.device)
        if state.shape != (NUM_LAYERS, x.shape[0], HIDDEN_SIZE):
            raise ValueError("state must have shape [2,batch,32]")
        if not x.shape[1]:
            return x.new_empty((x.shape[0], 0, 1)), state
        output, state = self.gru(x, state)
        return self.head(output), state

    def forward(self, x: torch.Tensor, state=None):
        return self.forward_chunk(x, state)


class LinearResidualGRU(nn.Module):
    """Small causal correction on the exact standardized LIN inputs."""

    context_steps = 0
    input_size = LIN_INPUT_SIZE
    representation = "LIN_R8"

    def __init__(self, target_index: int, seed: int = 17):
        super().__init__()
        if target_index not in (0, 1):
            raise ValueError("target_index must be 0 or 1")
        self.target_index = target_index
        with torch.random.fork_rng(devices=[]):
            self.gru = nn.GRU(
                LIN_INPUT_SIZE,
                LIN_GRU_HIDDEN_SIZE,
                LIN_GRU_NUM_LAYERS,
                batch_first=True,
                bias=True,
                dropout=0.0,
                bidirectional=False,
                device="cpu",
                dtype=torch.float32,
            )
            self.head = nn.Linear(
                LIN_GRU_HIDDEN_SIZE, 1, bias=True, device="cpu", dtype=torch.float32
            )
        generator = torch.Generator(device="cpu").manual_seed(seed)
        bound = LIN_GRU_HIDDEN_SIZE ** -0.5
        with torch.no_grad():
            for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                getattr(self.gru, f"{name}_l0").uniform_(-bound, bound, generator=generator)
            self.head.weight.zero_()
            self.head.bias.zero_()

    def initial_state(self, batch: int, device=None):
        if batch <= 0:
            raise ValueError("batch must be positive")
        return torch.zeros(
            LIN_GRU_NUM_LAYERS,
            batch,
            LIN_GRU_HIDDEN_SIZE,
            dtype=torch.float32,
            device=device if device is not None else self.head.weight.device,
        )

    def forward_chunk(self, x: torch.Tensor, state=None):
        if x.ndim != 3 or x.shape[2] != LIN_INPUT_SIZE or x.dtype != torch.float32:
            raise ValueError("x must be float32 [batch,steps,8]")
        if state is None:
            state = self.initial_state(x.shape[0], x.device)
        if state.shape != (LIN_GRU_NUM_LAYERS, x.shape[0], LIN_GRU_HIDDEN_SIZE):
            raise ValueError("state must have shape [1,batch,8]")
        if not x.shape[1]:
            return x.new_empty((x.shape[0], 0, 1)), state
        output, state = self.gru(x, state)
        return self.head(output), state

    def forward(self, x: torch.Tensor, state=None):
        return self.forward_chunk(x, state)


def residual_loss(prediction, targets, baseline, mask, weight_mean, target_index):
    """One head: original-target weights, unclipped residual in [-4,4]."""
    if target_index not in (0, 1):
        raise ValueError("invalid residual head")
    if (prediction.shape != (*mask.shape, 1) or targets.shape != (*mask.shape, 2)
            or baseline.shape != targets.shape or mask.dtype != torch.bool
            or any(a.dtype != torch.float32 for a in (prediction, targets, baseline))):
        raise ValueError("invalid float32 residual batch")
    mean = torch.as_tensor(weight_mean, dtype=torch.float32, device=prediction.device)
    if mean.shape != (2,) or not torch.isfinite(mean).all() or not (mean > 0).all():
        raise ValueError("positive training-fold weight means required")
    if not mask.any():
        return None
    y = targets[mask][:, target_index].clamp(-2, 2)
    g = baseline[mask][:, target_index].clamp(-2, 2)
    p = prediction[mask][:, 0]
    if not all(torch.isfinite(a).all() for a in (y, g, p)):
        raise FloatingPointError("nonfinite residual loss input")
    loss = ((y.abs() / mean[target_index]) * (p - (y - g)).square()).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite residual loss")
    return loss


def train_residual_epoch(store, model, optimizer, ordered_ids, *, device,
                         batch_sequences=8, chunk_steps=256, expected_steps=20_000):
    """TBPTT over complete sequences, reusing the common optimizer/state rules.

    store.get returns (R5 float32 inputs, ORIGINAL targets, boolean mask).
    G is embedded in R5 columns 116:118. No validation rows enter this function.
    """
    from .research_neural import detach_state

    if not ordered_ids or len(set(ordered_ids)) != len(ordered_ids):
        raise ValueError("training membership must be nonempty and unique")
    if batch_sequences <= 0 or chunk_steps <= 0:
        raise ValueError("positive batch and chunk sizes required")
    model.train()
    rows = scored = updates = empty = 0
    loss_sum = 0.0
    for offset in range(0, len(ordered_ids), batch_sequences):
        batch = [tuple(np.asarray(a) for a in store.get(seq))
                 for seq in ordered_ids[offset:offset + batch_sequences]]
        for x, y, mask in batch:
            if (x.shape != (expected_steps, INPUT_SIZE) or x.dtype != np.float32
                    or y.shape != (expected_steps, 2) or y.dtype != np.float32
                    or mask.shape != (expected_steps,) or mask.dtype != np.bool_
                    or mask[:WARMUP_STEPS].any() or not np.isfinite(x).all()
                    or not np.isfinite(y[mask]).all()):
                raise ValueError("invalid complete residual training sequence")
        x, y, mask = (np.stack([item[i] for item in batch]) for i in range(3))
        state = model.initial_state(len(batch), device)
        for start in range(0, expected_steps, chunk_steps):
            stop = min(start + chunk_steps, expected_steps)
            inputs = torch.tensor(x[:, start:stop], device=device)
            targets = torch.tensor(y[:, start:stop], device=device)
            selected = torch.tensor(mask[:, start:stop], device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(bool(selected.any())):
                prediction, next_state = model.forward_chunk(inputs, state)
                loss = residual_loss(prediction, targets, inputs[:, :, 116:118],
                                     selected, store.weight_mean, model.target_index)
            state = detach_state(next_state)
            count = int(selected.sum())
            rows += len(batch) * (stop - start)
            scored += count
            if loss is None:
                empty += 1
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, norm_type=2.0,
                                     error_if_nonfinite=True, foreach=False)
            optimizer.step()
            updates += 1
            loss_sum += float(loss.detach()) * count
    return {"rows": rows, "scored_rows": scored, "optimizer_steps": updates,
            "empty_chunks": empty, "weighted_mse": loss_sum / scored if scored else None}


def predict_residual(model, values, *, chunk_steps=256):
    """Offline evaluation through the training model; no production runtime."""
    x = np.asarray(values)
    if (x.ndim != 2 or x.shape[1] != INPUT_SIZE or x.dtype != np.float32
            or not len(x) or not np.isfinite(x).all() or chunk_steps <= 0):
        raise ValueError("finite nonempty float32 R5 sequence required")
    model.eval()
    device = next(model.parameters()).device
    state = None  # Every call starts a new whole sequence.
    result = np.empty(len(x), np.float32)
    with torch.inference_mode():
        for start in range(0, len(x), chunk_steps):
            stop = min(start + chunk_steps, len(x))
            output, state = model.forward_chunk(torch.tensor(x[None, start:stop], device=device), state)
            result[start:stop] = output[0, :, 0].cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite residual prediction")
    return result


def fit_linear_residual(store, ids, *, ridge_lambda):
    """Existing centered weighted ridge, two independent heads on R5[:,112:]."""
    from .research import PopulationMoments
    from .research_meta import ExplicitWeightedMoments

    if not ids or len(ids) != len(set(ids)):
        raise ValueError("unique nonempty LIN training membership required")
    scaler = PopulationMoments(8)
    for seq in ids:
        x, _, _ = store.get(seq)
        scaler.update(x[:, 112:])
    mean, scale = scaler.scaler()
    moments = ExplicitWeightedMoments(8)
    for seq in ids:
        x, y, mask = store.get(seq)
        baseline = x[:, 116:118]
        response = np.column_stack([residual_target(y, baseline, k) for k in (0, 1)])
        values = (x[:, 112:] - mean) / scale
        weights = np.abs(np.clip(y, -2, 2))
        for start in range(0, len(x), 4096):
            part = slice(start, start + 4096)
            moments.update(values[part], response[part], weights[part], mask[part])
    coefficients, intercept = moments.solve(ridge_lambda)
    return {"mean": mean, "scale": scale, "coefficients": coefficients.astype(np.float32),
            "intercept": intercept.astype(np.float32)}


def predict_linear_residual(parameters, values):
    correction = ((values[:, 112:] - parameters["mean"]) / parameters["scale"]
                  @ parameters["coefficients"] + parameters["intercept"])
    return np.clip(values[:, 116:118] + correction, -2, 2).astype(np.float32)


def linear_residual_from_eight(parameters, values):
    """Transform q4/G2/E2 and return the exact LIN prediction."""
    values = np.asarray(values)
    mean = np.asarray(parameters["mean"])
    scale = np.asarray(parameters["scale"])
    coefficients = np.asarray(parameters["coefficients"])
    intercept = np.asarray(parameters["intercept"])
    if (values.ndim != 2 or values.shape[1] != LIN_INPUT_SIZE or values.dtype != np.float32
            or mean.shape != (LIN_INPUT_SIZE,) or scale.shape != (LIN_INPUT_SIZE,)
            or coefficients.shape != (LIN_INPUT_SIZE, 2) or intercept.shape != (2,)
            or not np.isfinite(values).all() or not np.isfinite(mean).all()
            or not np.isfinite(scale).all() or not np.isfinite(coefficients).all()
            or not np.isfinite(intercept).all() or np.any(scale <= 0)):
        raise ValueError("invalid finite LIN parameters or compact inputs")
    standardized = ((values - mean) / scale).astype(np.float32, copy=False)
    if not np.isfinite(standardized).all():
        raise FloatingPointError("nonfinite standardized LIN inputs")
    correction = standardized @ coefficients + intercept
    baseline = np.clip(values[:, 4:6] + correction, -2, 2).astype(np.float32)
    return standardized, baseline


def linear_residual_features(parameters, values):
    """Return the exact eight standardized LIN inputs and its prediction."""
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != INPUT_SIZE or values.dtype != np.float32:
        raise ValueError("LIN residual inputs must be float32 [steps,120]")
    return linear_residual_from_eight(parameters, values[:, RAW_FEATURES:])


def train_linear_residual_epoch(
    store,
    model,
    optimizer,
    ordered_ids,
    *,
    linear_parameters,
    device,
    batch_sequences=8,
    chunk_steps=256,
    expected_steps=20_000,
):
    """TBPTT for an eight-input GRU that learns only the residual to LIN."""
    from .research_neural import detach_state

    if not ordered_ids or len(set(ordered_ids)) != len(ordered_ids):
        raise ValueError("training membership must be nonempty and unique")
    if batch_sequences <= 0 or chunk_steps <= 0:
        raise ValueError("positive batch and chunk sizes required")
    model.train()
    rows = scored = updates = empty = 0
    loss_sum = 0.0
    for offset in range(0, len(ordered_ids), batch_sequences):
        batch = []
        for seq in ordered_ids[offset:offset + batch_sequences]:
            if hasattr(store, "get_linear"):
                features, baseline, targets, mask = (
                    np.asarray(a) for a in store.get_linear(seq, linear_parameters)
                )
            else:
                values, targets, mask = (np.asarray(a) for a in store.get(seq))
                if values.shape != (expected_steps, INPUT_SIZE) or values.dtype != np.float32:
                    raise ValueError("invalid complete LIN-residual training sequence")
                features, baseline = linear_residual_features(linear_parameters, values)
            if (features.shape != (expected_steps, LIN_INPUT_SIZE)
                    or features.dtype != np.float32
                    or baseline.shape != (expected_steps, 2) or baseline.dtype != np.float32
                    or targets.shape != (expected_steps, 2) or targets.dtype != np.float32
                    or mask.shape != (expected_steps,) or mask.dtype != np.bool_
                    or mask[:WARMUP_STEPS].any() or not np.isfinite(features).all()
                    or not np.isfinite(baseline).all()
                    or not np.isfinite(targets[mask]).all()):
                raise ValueError("invalid complete LIN-residual training sequence")
            batch.append((features, baseline, targets, mask))
        features, baseline, targets, mask = (
            np.stack([item[i] for item in batch]) for i in range(4)
        )
        state = model.initial_state(len(batch), device)
        for start in range(0, expected_steps, chunk_steps):
            stop = min(start + chunk_steps, expected_steps)
            inputs = torch.tensor(features[:, start:stop], device=device)
            base = torch.tensor(baseline[:, start:stop], device=device)
            y = torch.tensor(targets[:, start:stop], device=device)
            selected = torch.tensor(mask[:, start:stop], device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(bool(selected.any())):
                prediction, next_state = model.forward_chunk(inputs, state)
                loss = residual_loss(
                    prediction, y, base, selected, store.weight_mean, model.target_index
                )
            state = detach_state(next_state)
            count = int(selected.sum())
            rows += len(batch) * (stop - start)
            scored += count
            if loss is None:
                empty += 1
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, norm_type=2.0, error_if_nonfinite=True, foreach=False
            )
            optimizer.step()
            updates += 1
            loss_sum += float(loss.detach()) * count
    return {
        "rows": rows,
        "scored_rows": scored,
        "optimizer_steps": updates,
        "empty_chunks": empty,
        "weighted_mse": loss_sum / scored if scored else None,
    }


def predict_linear_residual_correction(model, linear_parameters, values, *, chunk_steps=256):
    """Predict the temporal correction to LIN for one complete sequence."""
    features, _ = linear_residual_features(linear_parameters, values)
    if not len(features) or chunk_steps <= 0:
        raise ValueError("finite nonempty LIN-residual sequence required")
    model.eval()
    device = next(model.parameters()).device
    state = None
    result = np.empty(len(features), np.float32)
    with torch.inference_mode():
        for start in range(0, len(features), chunk_steps):
            stop = min(start + chunk_steps, len(features))
            output, state = model.forward_chunk(
                torch.tensor(features[None, start:stop], device=device), state
            )
            result[start:stop] = output[0, :, 0].cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite LIN-residual prediction")
    return result
